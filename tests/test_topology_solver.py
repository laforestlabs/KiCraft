import json
from pathlib import Path

import pytest

from kicraft.design.models import IntentSlot
from kicraft.design.engineering_ir import engineering_ir
from kicraft.design.topology_solver import ConstraintFailure, solve
from kicraft.server.resolution import resolve_topology
from kicraft.server.reviewed_filter import normalized_draft
from test_inventory import _catalog, _reading, frozen  # noqa: F401


def test_requirements_only_session_pins_computed_passive_and_replays(tmp_path, frozen):
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.parts_library import jlcparts, lcsc_retail
    from kicraft.server.session import run_session
    from test_mixed_session import _ScriptedClient

    rows = [
        (4211, '0603WAF3001T5E', '0603', 'UNI ROYAL Uniroyal Elec', 1000,
         '100mW 3kΩ 75V Thick Film Resistor ±1% 0603 Chip Resistor', 2),
        (8404, 'WJ126V-5.0-02P-14-00A', 'Plugin,P=5mm', 'Ningbo Kangnex Elec', 1000, 'Screw Terminal Blocks', 2),
        (125094, 'LTST-C190KGKT', '0603', 'Lite-On', 1000, '20mA 2V Yellow Green LED', 2),
    ]
    _catalog(jlcparts.db_path(), rows, frozen - 120)
    lcsc_retail.cache_path().write_text(json.dumps({
        f'C{code}': _reading(f'C{code}', mpn, maker, frozen - 20)
        for (code, mpn, *_), maker in zip(rows, ('UNI-ROYAL', 'KANGNEX', 'LITEON'), strict=True)
    }))
    brief = 'Provide a screw terminal 5 V input and three 0603 power indicator LEDs.'
    payload = intent(('power_indicator', 'led-0603', 3)).model_dump(exclude_none=True)
    payload.update(goal=brief, project_stem='STATUS', constraints=[brief])
    workspace = tmp_path / 'project'
    result = run_session(workspace, brief, DESIGN_STAGES, auto_default_questions=True,
                         client=_ScriptedClient(('intent', payload)))
    assert result['status'] == 'ok', result
    state = json.loads(Path(result['state_path']).read_bytes())
    plan = state['electrical_plan']
    assert set(plan['proposals']) == {'assignment'}
    assert [p['lcsc'] for p in state['bom']['parts']].count('C4211') == 3
    replay = run_session(workspace, brief, ['wiring'], auto_default_questions=True,
                         client_factory=lambda: pytest.fail('unexpected provider call'))
    assert replay['status'] == 'ok' and replay['receipt']['graph'] == plan['graph']
    with pytest.raises(ValueError, match='Saved selection'):
        resolve_topology(IntentSlot.model_validate(state['intent']), brief, {'assignment': {'digest': 'stale'}})


def intent(*devices, vin=5, out=None, named=()):
    rows = [dict(kind='quantitative', original_obligation_id='volts', quantity='input voltage',
                 relation='equal', value=vin, unit='V')]
    if out:
        rows.append(dict(kind='quantitative', original_obligation_id='target', quantity='output voltage',
                         relation='equal', value=out, unit='V'))
    services = []
    for i, (role, component, count) in enumerate([('dc_entry', 'screw-terminal', 1), *devices]):
        owner = f'device_{i}'
        rows.append(dict(kind='physical', original_obligation_id=owner, component_class=component))
        services.append(dict(owner=owner, function=role))
        if count > 1:
            rows.append(dict(kind='quantity', original_obligation_id=f'count_{i}', subject=component, minimum=count))
    return IntentSlot(goal=f'{vin} V input screw terminal with ' + ', '.join(f'{n} {role}' for role, _, n in devices),
                      named_parts=named, services=services, obligations=rows)


def discover(source):
    proposals = {}
    result = resolve_topology(source, source.goal, proposals, autonomous=True)
    assert result.synthesized and result.complete and not proposals
    return normalized_draft(source, result.draft)['architecture']


def test_indicator_bank_uses_independent_current_limiters():
    source = intent(('power_indicator', 'led-0603', 3))
    state = discover(source)
    loads = [r for r in state['requirements'] if any(o['original_obligation_id'] == 'device_1' for o in r['obligations'])]
    assert len(loads) == 3
    assert all(r['ports']['drive'] == 'VIN' and r['parameters']['target_current_ma'] == 1 for r in loads)
    with pytest.raises(ValueError, match='overlaps synthesized'):
        resolve_topology(source, source.goal, {'topology': {}})


def test_input_and_output_banks_receive_distinct_controller_pads():
    source = intent(('controller', 'microcontroller', 1), ('digital_input', 'push-button', 2),
                    ('logic_indicator', 'led-0603', 3))
    state = discover(source)
    cpu, = [r for r in state['requirements'] if r['role'] == 'mcu_core']
    pins = [v for k,v in cpu['ports'].items() if k.startswith(('input_', 'output_'))]
    assert len(set(pins)) == 5
    assert {r['ports'].get('drive') or r['ports'].get('signal') for r in state['requirements']
            if r['role'] in {'user_io', 'driver'}} == set(pins)


def test_regulated_delivery_and_local_indicator():
    source = intent(('regulation', 'voltage-regulator', 1), ('dc_delivery', 'screw-terminal', 1),
                    ('power_indicator', 'led-0603', 1), out=3.3)
    state = discover(source)
    by_role = {r['role']: r['ports'] for r in state['requirements']}
    assert by_role['regulator']['input'] == 'VIN'
    assert by_role['regulator']['output'] == by_role['connector']['positive'] == by_role['driver']['drive'] == 'VOUT'


def _branch_bank():
    source = intent(('regulation', 'voltage-regulator', 3), ('dc_delivery', 'screw-terminal', 3),
                    vin=12, out=3.3)
    return source.model_copy(update={
        'goal': '12 V input via a screw terminal; three separate 3.3 V buck converters; '
                'three 3.3 V output screw terminals, one per branch.',
    })


def _discover_branch_bank(source):
    ir = engineering_ir(source, [o.original_obligation_id for o in source.obligations])
    return solve(source, ir, lambda raw: raw)


def test_independent_branch_bank_constructs_one_delivery_per_converter(tmp_path):
    from kicraft.server.reviewed_filter import _construct

    source = _branch_bank()
    selection = resolve_topology(source, source.goal, {}, autonomous=True)
    arch, bom = _construct(source, tmp_path, selection.draft)
    converters = [r for r in arch['requirements'] if r['role'] == 'regulator']
    outlets = [r for r in arch['requirements'] if r['role'] == 'connector']
    rails = {r['ports']['output'] for r in converters}
    assert len(converters) == len(outlets) == len(rails) == 3
    assert all(r['ports']['input'] == 'VIN' and r['ports']['gnd'] == 'GND' for r in converters)
    assert {r['ports']['positive'] for r in outlets} == rails
    assert all(r['ports']['negative'] == 'GND' for r in outlets)
    assert all({o['original_obligation_id'] for o in r['obligations']} >= {'device_1', 'target'} for r in converters)
    assert all({o['original_obligation_id'] for o in r['obligations']} >= {'device_2'} for r in outlets)
    assert {o['original_obligation_id'] for o in arch['obligations']} == {
        o.original_obligation_id for o in source.obligations}
    assert len(bom.recipe_ownership) == 3
    reordered = source.model_copy(update={
        'obligations': source.obligations[::-1],
        'services': source.services[::-1],
    })
    assert _discover_branch_bank(source) == _discover_branch_bank(reordered)


@pytest.mark.parametrize('original,replacement', [
    ('three separate', 'three'),
    ('buck converters', 'buck converters, paralleled'),
    ('output screw terminals, one per branch', 'screw terminals'),
    ('three 3.3 V output', 'two 3.3 V output'),
    ('a screw terminal', 'a screw terminal; three input screw terminals'),
    ('a screw terminal', 'a screw terminal; three screw terminals for input'),
    ('one per branch', 'all on the same converter'),
])
def test_branch_bank_needs_explicit_unambiguous_structure(original, replacement):
    source = _branch_bank()
    source.goal = source.goal.replace(original, replacement)
    assert _discover_branch_bank(source) is None


@pytest.mark.parametrize('technology', ['linear', 'boost', 'step-up'])
def test_branch_bank_does_not_substitute_a_different_converter_technology(technology):
    source = _branch_bank().model_copy(update={'named_parts': ['AP63203WU-7']})
    source.goal = source.goal.replace('buck converters', f'{technology} converters using AP63203WU-7')
    assert _discover_branch_bank(source) is None


@pytest.mark.parametrize('count_mode', ['missing', 'wrong class', 'exact contacts', 'closed competing owner'])
def test_branch_bank_requires_owned_endpoint_quantity(count_mode):
    from kicraft.design.models import PhysicalObligation, QuantitativeObligation

    source = _branch_bank()
    if count_mode == 'missing':
        source.obligations.pop()
    elif count_mode == 'wrong class':
        source.obligations[-1].subject = 'pin-header'
    elif count_mode == 'exact contacts':
        source.obligations[-1] = QuantitativeObligation(
            kind='quantitative', original_obligation_id='count_2',
            quantity='screw terminal', value=3, relation='equal', unit='items',
        )
    open_ids = [o.original_obligation_id for o in source.obligations]
    if count_mode == 'closed competing owner':
        source.obligations.append(PhysicalObligation(
            kind='physical', original_obligation_id='test_connector', component_class='screw-terminal',
        ))
    ir = engineering_ir(source, open_ids)
    assert solve(source, ir, lambda _: pytest.fail('no proven outlet quantity')) is None


@pytest.mark.parametrize('extra,reason', [
    ('current', 'Assign external current'),
    ('current in goal', 'Assign external current'),
    ('local indicator', 'local loads'),
    ('layout', 'requires proven placement'),
    ('layout in goal', 'requires proven placement'),
    ('different setpoint', 'contradicts the required output voltage'),
])
def test_branch_bank_does_not_discard_other_demands(extra, reason):
    from kicraft.design.models import ElectricalService, PhysicalObligation, QuantitativeObligation

    source = _branch_bank()
    if extra == 'current':
        source.obligations.append(QuantitativeObligation(
            kind='quantitative', original_obligation_id='amps',
            quantity='output current', value=.9, relation='minimum', unit='A',
        ))
    elif extra == 'current in goal':
        source.goal += ' The total output current is at least 900 mA.'
    elif extra == 'local indicator':
        source.obligations.append(PhysicalObligation(
            kind='physical', original_obligation_id='indicator', component_class='led-0603',
        ))
        source.services.append(ElectricalService(owner='indicator', function='power_indicator'))
    elif extra == 'layout':
        source.constraints = ['Put only the output terminals on the right PCB edge with 3 mm wiring approach.']
    elif extra == 'layout in goal':
        source.goal += ' Put the outputs on the right edge.'
    else:
        source.goal = source.goal.replace('3.3 V', '5 V')
    with pytest.raises(ConstraintFailure, match=reason):
        _discover_branch_bank(source)


def test_public_independent_branches_pass_the_physical_contact_witness(tmp_path):
    from kicraft.eval.composition_benchmark import construct
    from kicraft.eval.composition_controls import public_cases

    cases = {case['id']: case for case in public_cases()}
    result = construct(cases['P4'], tmp_path)
    assert result['route'] == 'solver_assignment' and result['verified'], result
    converters = result['witness']['devices']['converters']
    assert len({row['pins'][0] for row in converters}) == len({row['outlet'] for row in converters}) == 2
    result = construct(cases['P10'], tmp_path)
    assert not result['verified'] and 'requires proven placement' in result['reason']


def test_converter_and_support_are_discovered_without_a_regulator_demand(tmp_path):
    from kicraft.server.reviewed_filter import _construct

    source = intent(('dc_delivery', 'screw-terminal', 1), out=3.3)
    selection = resolve_topology(source, source.goal, {}, autonomous=True)
    state, bom = _construct(source, tmp_path, selection.draft)
    assert any(r['role'] == 'regulator' and r['ports']['output'] == 'VOUT' for r in state['requirements'])
    assert len(bom.parts) >= 5 and bom.recipe_ownership


def test_pin_exhaustion_is_terminal_not_model_work():
    source = intent(('controller', 'microcontroller', 1), ('digital_input', 'push-button', 100))
    with pytest.raises(ConstraintFailure, match='no compatible controller'):
        discover(source)


def test_replay_cannot_cross_a_discovered_boundary():
    from test_mixed_session import _fragment
    from kicraft.design.models import ElectricalService, PhysicalObligation

    source = intent(('power_indicator', 'led-0603', 1))
    source.obligations.append(PhysicalObligation(kind='physical', original_obligation_id='coupon',
                                               component_class='test-point'))
    source.services.append(ElectricalService(owner='coupon', function='independent'))
    proposal = _fragment()
    result = resolve_topology(source, source.goal, {'topology': proposal})
    assert result.synthesized and result.complete and len(result.protected) == 2
    proposal['requirements'][0]['ties'] = {'probe': 'VIN'}
    with pytest.raises(ValueError, match='protected interface'):
        resolve_topology(source, source.goal, {'topology': proposal})


def test_bus_target_is_bound_without_authored_contacts(tmp_path):
    from kicraft.server.reviewed_filter import _construct

    source = intent(('controller', 'microcontroller', 1), ('i2c_peripheral', 'i2c-eeprom-256k', 1))
    selection = resolve_topology(source, source.goal, {})
    state, bom = _construct(source, tmp_path, selection.draft)
    target, = [r for r in state['requirements'] if r['family'] == 'i2c-eeprom-256k']
    assert target['ports']['sda'] != target['ports']['scl']
    assert len(bom.recipe_ownership) == 2


def test_conflict_reconsiders_controller_and_retains_other_choices():
    from kicraft.server.stage_contracts import StageSchemaError

    source = intent(('controller', 'microcontroller', 1), ('digital_input', 'push-button', 2))
    ir = engineering_ir(source, [o.original_obligation_id for o in source.obligations])
    attempts = []

    def validate(graph):
        entry, core, switches = graph['requirements']
        attempts.append((entry, core, switches))
        if len(attempts) == 1:
            raise StageSchemaError('unsatisfied controller reservation', diagnostic={'requirement_id': core['id']})
        return graph

    solve(source, ir, validate)
    first, second = attempts
    assert first[0] == second[0] and first[2] == second[2] and first[1]['family'] != second[1]['family']


def test_case_designator_is_not_a_piece_count():
    from kicraft.design.requirements import canonicalize_intent

    source = intent(('power_indicator', 'led-0603', 3))
    brief = '5 V input screw terminal and three separate 0603 LEDs.'
    source = canonicalize_intent(source.model_copy(update={'goal': brief}), brief)
    ir = engineering_ir(source, [o.original_obligation_id for o in source.obligations])
    assert ir.demands[1].count == 3
    assert not any(603 in q.values for q in ir.quantities)


def test_registered_family_is_not_rewritten_as_less_specific_feature():
    from kicraft.design.stage_semantics import complete_class_spellings, diagnose_stage

    source = intent(('controller', 'microcontroller', 1), ('i2c_peripheral', 'i2c-eeprom-256k', 1))
    data = complete_class_spellings(source.model_dump())
    assert data['obligations'][-1]['component_class'] == 'i2c-eeprom-256k'
    findings = diagnose_stage('intent', brief=source.goal, upstream_state={}, candidate=data)
    assert not any(f.code == 'intent_obligation_class_unrealizable' for f in findings)


def test_terminal_counts_allocate_positions_not_duplicate_housings():
    from kicraft.design.models import QuantityObligation

    source = intent(('power_indicator', 'led-0603', 1))
    source.obligations.append(QuantityObligation(kind='quantity', original_obligation_id='contacts',
                                                subject='screw-terminal', minimum=2))
    state = discover(source)
    entry, = [r for r in state['requirements'] if r['role'] == 'power_input']
    assert entry['ports'] == {'positive': 'VIN', 'negative': 'GND'}


def test_contact_dimension_must_belong_to_the_exact_selected_order():
    from kicraft.design.models import QuantitativeObligation
    from kicraft.server.composition import _bind_dimensions, _contact_dimensions, Fragment, bind_fragment, Composition

    source = intent()
    owner = source.obligations[1]
    width = QuantitativeObligation(kind='quantitative', original_obligation_id='width',
                                   quantity='screw terminal contacts', relation='equal', value=2, unit='contacts')
    source.obligations.append(width)
    fragment = Fragment.model_validate(dict(
        blocks=[dict(name='INPUT', category='power', purpose='Entry', obligation_ids=['device_0'])],
        requirements=[dict(id='input', sheet='INPUT', role='power_input', family='screw-terminal',
                           exact_part='WJ126V-5.0-02P-14-00A', functional_blocks=['INPUT'], obligation_ids=['device_0'])]))
    source.obligations = [owner, width]
    core = source.model_copy(update={'obligations': [owner]})
    draft = bind_fragment(core, Composition(None, ('device_0',)), fragment).draft
    assert _contact_dimensions(source) == [(width, owner)]
    restored = _bind_dimensions(draft, source, _contact_dimensions(source))
    assert restored.architecture.requirements[0].obligation_ids == ['device_0', 'width']
    assert restored.spec.blocks[0].obligation_ids == ['device_0', 'width']
    width.quantity = 'input contacts'
    assert _bind_dimensions(draft, source, _contact_dimensions(source)).spec.blocks[0].obligation_ids == ['device_0', 'width']
    width.quantity = 'power input contacts'
    assert _bind_dimensions(draft, source, _contact_dimensions(source)).spec.blocks[0].obligation_ids == ['device_0', 'width']
    first = draft.architecture.requirements[0]
    other = first.model_copy(update={'id': 'other', 'exact_part': 'WJ126V-5.0-03P-14-00A'})
    draft.architecture.requirements.append(other)
    assert _bind_dimensions(draft, source, _contact_dimensions(source)) is None
    draft.architecture.requirements.pop()
    width.quantity = 'unknown contacts'
    assert _bind_dimensions(draft, source, _contact_dimensions(source)) is None
    width.quantity = 'screw terminal contacts'
    width.value = 3
    with pytest.raises(ValueError, match='has 2 contacts'):
        _bind_dimensions(draft, source, _contact_dimensions(source))


def test_compiler_derives_required_signal_and_contact_banks():
    from kicraft.server.composition import Fragment

    raw = dict(blocks=[dict(name='Source', category='interface', purpose='Digital output bank'),
                       dict(name='Load', category='interface', purpose='Breakout contacts')],
               requirements=[dict(id='bank', family='pca9685-servo-bank@2', role='driver',
                                  sheet='DRIVERS', functional_blocks=['Source']),
                             dict(id='connector', family='screw-terminal', role='connector',
                                  instances=2, sheet='ACCESS', functional_blocks=['Load'])],
               links=[dict(id='OUTPUT', signal_type='digital',
                           source=dict(owner='bank', capability='required_outputs'),
                           targets=[dict(owner='connector', capability='contacts')])])
    fragment = Fragment.model_validate(raw)
    assert [(s.from_ref, s.peers()) for s in fragment.signals] == [
        (f'bank.io{i}', [f'connector{i // 8 + 1}.pin{i % 8 + 1}']) for i in range(16)]
    raw['requirements'][1]['instances'] = 3
    with pytest.raises(ValueError, match='cannot be divided'):
        Fragment.model_validate(raw)


def test_novel_extension_cannot_change_forced_principal_order():
    from kicraft.design.topology_solver import forced_constructors
    from kicraft.server.resolution import _complete_constructors

    source = intent(('controller', 'microcontroller', 1), named=['ATTINY412-SSN'])
    ir = engineering_ir(source, [o.original_obligation_id for o in source.obligations])
    fixed = forced_constructors(ir)
    proposal = {'requirements': [{'id': 'host', 'obligation_ids': ['device_1']}]}
    complete = _complete_constructors(proposal, fixed)
    assert complete['requirements'][0]['family'] == 'attiny412-updi-minimal@2'
    assert 'family' not in proposal['requirements'][0]
    proposal['requirements'][0]['family'] = 'invented'
    with pytest.raises(ValueError, match='cannot replace'):
        _complete_constructors(proposal, fixed)


def test_collision_with_source_operand_retains_both_constraints():
    from kicraft.server.stage_contracts import _project_operands

    operands = {'q4': {'row': dict(kind='quantitative', quantity='switch', relation='equal', value=3, unit='items')}}
    rows = [dict(kind='source', original_obligation_id='devices', ref='q4'),
            dict(kind='quantity', original_obligation_id='devices', subject='switch', minimum=4),
            dict(kind='physical', original_obligation_id='operand_q4', component_class='switch')]
    result = list(_project_operands(rows, operands))
    assert len({r['original_obligation_id'] for r in result}) == 3
    assert result[0]['value'] == 3 and result[1:] == rows[1:]
    assert list(_project_operands(rows[::-1], operands)) == result[::-1]
    with pytest.raises(ValueError, match='repeated brief operand'):
        list(_project_operands(rows + [rows[0]], operands))


def test_reject_contradiction_before_candidate_or_model():
    source = intent(('power_indicator', 'led-0603', 1))
    source.obligations.append(source.obligations[0].model_copy(update={'original_obligation_id': 'other', 'value': 12}))
    with pytest.raises(ConstraintFailure, match='Conflicting'):
        discover(source)


def test_unavailable_order_or_missing_power_domain_is_not_synthesized():
    source = intent(('power_indicator', 'led-0603', 1), named=['CUSTOM-1'])
    for variant in (source, source.model_copy(update={'named_parts': [], 'obligations': source.obligations[1:]})):
        ir = engineering_ir(variant, [o.original_obligation_id for o in variant.obligations])
        assert solve(variant, ir, lambda _: pytest.fail('unsupported assumption')) is None
