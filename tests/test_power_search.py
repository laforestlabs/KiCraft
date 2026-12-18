"""End-to-end owned DC deliveries. Tests do not need a project, supplier or model."""
from copy import deepcopy

import pytest

from kicraft.design.engineering_ir import engineering_ir
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.stage_semantics import diagnose_stage
from kicraft.design.topology_solver import ConstraintFailure, solve
from kicraft.server.composition import fabrication_holds
from kicraft.server.resolution import resolve_topology
from kicraft.server.reviewed_filter import _construct


def _power(*outputs, vin=12, ceiling=None, named=(), shared=False):
    obligations, services = [], []

    def device(owner, function, component='screw-terminal', **scope):
        obligations.append(dict(kind='physical', original_obligation_id=owner, component_class=component))
        services.append(dict(owner=owner, function=function, **scope))

    def limit(key, subject, value, unit, relation='equal'):
        obligations.append(dict(kind='quantitative', original_obligation_id=key, quantity=subject,
                                value=value, unit=unit, relation=relation))

    device('inlet', 'dc_entry')
    limit('source', 'input voltage', vin, 'V')
    if ceiling is not None:
        limit('available', 'input current', ceiling, 'A', 'maximum')
    if shared:
        device('shared', 'regulation', 'voltage-regulator')
    for n, (volts, ma) in enumerate(outputs):
        limit(f'volts{n}', 'output voltage', volts, 'V')
        limit(f'load{n}', 'output current', ma, 'mA', 'minimum')
        device(f'outlet{n}', 'dc_delivery', voltage_id=f'volts{n}', current_id=f'load{n}',
               regulator_id='shared' if shared else None)
    return IntentSlot(goal='Regulated screw terminal outputs with common return.', named_parts=named,
                      obligations=obligations, services=services)


def _compile(source, tmp_path):
    selection = resolve_topology(source, source.goal, {}, autonomous=True)
    assert selection.synthesized and selection.complete
    arch, bom = _construct(source, tmp_path, selection.draft)
    assert any('thermal' in hold for hold in fabrication_holds(Architecture.model_validate(arch)))
    return arch, bom


def _owned(arch, identifier):
    result, = [row for row in arch['requirements'] if identifier in {
        claim['original_obligation_id'] for claim in row.get('obligations', [])}]
    return result['ports']


def _errors(source, arch):
    return [finding.message for finding in diagnose_stage(
        'architecture', upstream_state={'intent': source.model_dump()}, candidate=arch, brief=source.goal,
    ) if finding.code == 'architecture_scoped_delivery_invalid']


def test_simultaneous_mixed_outputs_actual_contacts_and_order_invariance(tmp_path):
    source = _power((3.3, 200), (5, 300), ceiling=0.3)
    arch, bom = _compile(source, tmp_path)
    assert not _errors(source, arch)
    assert len(bom.recipe_ownership) == 2
    for n, voltage in enumerate((3.3, 5.0)):
        outlet = _owned(arch, f'outlet{n}')
        reg = _owned(arch, f'load{n}')
        assert outlet['positive'] == reg['output']
        assert arch['rail_voltages'][reg['output']] == voltage
        assert reg['gnd'] == outlet['negative'] == _owned(arch, 'inlet')['negative']
    reverse = source.model_copy(update={'services': source.services[::-1], 'obligations': source.obligations[::-1]})
    assert _raw(source) == _raw(reverse)
    mutated = deepcopy(arch)
    _owned(mutated, 'outlet0')['positive'] = _owned(mutated, 'outlet1')['positive']
    assert _errors(source, mutated)
    _owned(arch, 'outlet1')['negative'] = 'OTHER_RETURN'
    assert _errors(source, arch)


def _raw(source):
    return solve(source, engineering_ir(source, {r.original_obligation_id for r in source.obligations}), lambda raw: raw)


def test_cascade_feeds_mandated_ldo_without_changing_the_terminal_voltage(tmp_path):
    source = _power((3.3, 40), named=['MCP1700T-3302E/TT'])
    arch, bom = _compile(source, tmp_path)
    final = _owned(arch, 'load0')
    assert arch['rail_voltages'][final['input']] == 5
    assert final['output'] == _owned(arch, 'outlet0')['positive']
    assert 'MCP1700T-3302E/TT' in {p.mpn for p in bom.parts}
    assert len(bom.recipe_ownership) == 2
    assert not _errors(source, arch)
    final['input'] = _owned(arch, 'inlet')['positive']
    assert _errors(source, arch)


def test_source_limit_reconsiders_linear_choice_and_rejects_impossible_total(tmp_path):
    source = _power((3.3, 200), vin=5, ceiling=.18)
    arch, _ = _compile(source, tmp_path)
    assert all(row['recipe'] != 'ams1117-3v3@3' for row in arch['recipe_resolution'])
    source.obligations[2].value = .1
    assert _errors(source, arch)
    with pytest.raises(ConstraintFailure, match='source ceiling'):
        _raw(_power((3.3, 200), (5, 300), ceiling=.18))


def test_shared_regulator_adds_loads_but_separate_owners_stay_distinct(tmp_path):
    source = _power((3.3, 300), (3.3, 400), shared=True)
    arch, bom = _compile(source, tmp_path)
    assert len(bom.recipe_ownership) == 1
    assert _owned(arch, 'outlet0')['positive'] == _owned(arch, 'outlet1')['positive']
    assert _errors(_power((3.3, 300), (3.3, 800), shared=True), arch)
    with pytest.raises(ConstraintFailure, match='no reviewed path'):
        _raw(_power((3.3, 600), (3.3, 600), shared=True))
    with pytest.raises(ConstraintFailure, match='conflicting setpoints'):
        _raw(_power((3.3, 10), (5, 10), shared=True))
    split, _ = _compile(_power((3.3, 600), (3.3, 600)), tmp_path)
    assert _owned(split, 'outlet0')['positive'] != _owned(split, 'outlet1')['positive']
    a, b = _owned(split, 'outlet0'), _owned(split, 'outlet1')
    a['positive'], b['positive'] = b['positive'], a['positive']
    assert _errors(_power((3.3, 600), (3.3, 600)), split)


def test_named_fixed_ldo_preserves_local_circuit_limit_across_shared_consumers(tmp_path):
    profile = dict(vin=5, shared=True, named=['MCP1700T-3302E/TT'])
    source = _power((3.3, 20), (3.3, 30), **profile)
    arch, bom = _compile(source, tmp_path)
    assert {m.recipe for m in bom.recipe_ownership} == {'mcp1700-3v3@4'}
    assert _owned(arch, 'shared')['output'] == _owned(arch, 'outlet1')['positive']
    # 80 mA is below the device headline but above the installed recipe's derating.
    with pytest.raises(ConstraintFailure, match='MCP1700'):
        _raw(_power((3.3, 40), (3.3, 40), **profile))


def test_interpreted_scopes_reach_real_output_pins_and_protect_conversion_direction(tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    from kicraft.eval.composition_witness import _Contacts
    from test_owned_delivery_intent import _BRIEF, _decoded_draft

    source = canonicalize_intent(IntentSlot.model_validate(_decoded_draft()), _BRIEF)
    arch, bom = _compile(source, tmp_path)
    board = _Contacts(bom.model_dump())
    for role, order in [('sensor', 'AP63203WU-7'), ('fan', 'AP63205WU-7')]:
        ref, = board.orders[order]
        positive, enable, supply, ground, switch, bootstrap = board.contacts(ref, 1, 2, 3, 4, 5, 6)
        assert positive == _owned(arch, role + '_outlet')['positive']
        assert enable == supply == _owned(arch, 'inlet')['positive']
        assert ground == _owned(arch, role + '_outlet')['negative']
        assert len({positive, supply, switch, bootstrap, ground}) == 5
        assert any(board.across(board.orders['FXL0630-4R7-M'], switch, positive))
        assert any(board.contacts(j, 1, 2) == [positive, ground]
                   for j in board.orders['WJ126V-5.0-02P-14-00A'])
    next(o for o in source.obligations if o.kind == 'conversion').behavior = 'step up'
    with pytest.raises(ConstraintFailure, match='direction'):
        _raw(source)


def test_one_mandated_order_can_select_a_different_qualified_feedback_network(tmp_path):
    source = _power((12, 400), vin=18, named=['TPS54331DDAR'])
    arch, bom = _compile(source, tmp_path)
    assert _owned(arch, 'load0')['output'] == _owned(arch, 'outlet0')['positive']
    assert {m.recipe for m in bom.recipe_ownership} == {'tps54331-12v-1a@3'}
    assert any(p.mpn == 'TPS54331DDAR' and p.recipe_role == 'converter' for p in bom.parts)


def test_crossover_is_not_treated_as_boost_only():
    from kicraft.design.power_search import paths

    path, = paths((4.75, 5, 5.25), 5, 1.0, {'tps552892-5v-2a@2'})
    assert path[0].input_a > 1.0 and path[0].holds


def test_exposure_of_missing_evidence_and_bounded_search():
    source = _power((3.3, 100))
    source.obligations[1] = source.obligations[1].model_copy(update={
        'relation': 'range', 'minimum': 11, 'maximum': 13, 'value': None})
    with pytest.raises(ConstraintFailure, match='whole-path qualification') as failure:
        _raw(source)
    assert 'Thermal' in str(failure.value) and 'Transient' in str(failure.value)
    with pytest.raises(ConstraintFailure, match='UNKNOWN-ORDER'):
        _raw(_power(*[(3.3, 40)] * 7, named=['UNKNOWN-ORDER']))

    def unavailable(_):
        raise ValueError('Required local support has no stock')

    source = _power((3.3, 40), vin=5, named=['MCP1700T-3302E/TT'])
    with pytest.raises(ConstraintFailure, match='no stock'):
        solve(source, engineering_ir(source, {o.original_obligation_id for o in source.obligations}), unavailable)
    source = _power(*[(3.3, 40)] * 7)
    with pytest.raises(ConstraintFailure, match='inconclusive'):
        solve(source, engineering_ir(source, {o.original_obligation_id for o in source.obligations}), unavailable)
