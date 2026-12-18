"""No proposed wiring, identity or authority crosses the allocation boundary."""
import json

import pytest

from kicraft.design.models import IntentSlot
from kicraft.design.topology_solver import ConstraintFailure
from kicraft.eval.composition_arrangements import SavedArrangement
from kicraft.eval.composition_controls import _case, public_cases
from kicraft.eval.composition_witness import witness
from kicraft.server.proposal_runtime import ProposalFailure
from kicraft.server.resolution import resolve_topology
from kicraft.server.reviewed_filter import _construct
from test_proposal_runtime import _Provider, _runtime


_CHOICE = dict(strategy='tca9548a-i2c-switch@1', segments=[2, 2])


def _sensor(case_id='E2'):
    return IntentSlot.model_validate(next(c['input'] for c in public_cases() if c['id'] == case_id))


def test_metered_scope_can_suggest_grouping_not_a_graph(tmp_path):
    source = _sensor()
    provider = _Provider(json.dumps(dict(_CHOICE, segments=[1, 2, 1])))
    runtime = _runtime(tmp_path, lambda: provider)
    proposals = {}
    original = resolve_topology(source, source.goal, proposals, runtime, arrangement_policy='proposal')
    call, = provider.calls
    assert call['meta_ctx']['proposal_scope'] == 'i2c_arrangement'
    assert runtime.measurements('architecture')['cost_usd'] == 0.004
    prompt = call['messages'][-1]['content']
    assert 'Design a sensor carrier' not in prompt and 'TOPOLOGY REFERENCE' not in prompt
    context = json.loads(prompt.split('PROPOSAL CONTEXT (JSON):\n')[1])
    assert context['conflict'] == 'i2c_address_exhausted'
    assert context['targets'] == [dict(owner='environment', count=4, order='BME280', addresses=[118, 119])]
    assert 'segments' not in context and 'expected' not in context
    assert proposals['assignment']['arrangement']['origin'] == 'proposal'
    restored = resolve_topology(source, source.goal, proposals)
    assert restored.draft.architecture == original.draft.architecture
    proposals['assignment']['arrangement']['choice']['segments'] = [2, 2]
    with pytest.raises(ValueError, match='Saved selection'):
        resolve_topology(source, source.goal, proposals, runtime)


@pytest.mark.parametrize('change', [dict(segments=[3, 1]), dict(segments=[True, 1, 2]),
    dict(segments=[2, 1]), dict(segments=[2, 2, 1]), dict(segments=[1] * 9),
    dict(segments='22'), dict(protocol='spi'), dict(order='BMP280'), dict(approved=True),
    dict(stock=True), dict(rating=5), dict(strategy='tca9548a-i2c-switch@2')])
def test_bad_suggestion_never_becomes_an_assignment(change):
    source = _sensor()
    proposals = {}
    replay = SavedArrangement(dict(_CHOICE, **change))
    with pytest.raises((ConstraintFailure, ProposalFailure)) as stop:
        resolve_topology(source, source.goal, proposals, replay, arrangement_policy='proposal')
    if 'strategy' in change:
        assert stop.value.failure_kind == 'qualification_required'
    assert replay.requested and not proposals


@pytest.mark.parametrize('condition', ['No multiplexers.', 'Keep all sensors on one bus.',
    'Simultaneous access required.', 'Use SPI.', 'Run at 400 kHz.', 'No switching.'])
def test_incompatible_brief_stops_before_proposal(condition):
    source = _sensor()
    replay = SavedArrangement(_CHOICE)
    with pytest.raises(ConstraintFailure, match='non-overlapping'):
        resolve_topology(source, source.goal + ' ' + condition, {}, replay, arrangement_policy='proposal')
    assert not replay.requested


def test_proposer_cannot_grant_permission_or_replace_a_direct_solution():
    source = _sensor()
    replay = SavedArrangement(_CHOICE)
    with pytest.raises(ConstraintFailure):
        resolve_topology(source, 'Read four BME280 sensors using I2C.', {}, replay, arrangement_policy='proposal')
    one = _sensor('E3')
    result = resolve_topology(one, one.goal, {}, replay, arrangement_policy='proposal')
    assert result.complete and not replay.requested


@pytest.mark.parametrize(('controller', 'sensors', 'memories'), [
    ('ATTINY412-SSN', 3, 0), ('ATTINY1614-SSNR', 3, 1), ('ATTINY1614-SSNR', 16, 0),
])
def test_deterministic_transfer_preserves_exact_targets(tmp_path, controller, sensors, memories):
    case = _case('transfer', 'sensor array', controls=controller, bmes=sensors, eeproms=memories)
    source = IntentSlot.model_validate(case['input'])
    replay = SavedArrangement(_CHOICE)
    selection = resolve_topology(source, source.goal, {}, replay, autonomous=True)
    assert not replay.requested
    arch, bom = _construct(source, tmp_path, selection.draft)
    devices = witness(case, arch, bom.model_dump(exclude_none=True))['devices']
    assert len({(s['segment'], s['address']) for s in devices['sensors']}) == sensors
    assert len(devices.get('eeproms', [])) == memories


def test_ninth_required_channel_is_not_a_retry():
    source = IntentSlot.model_validate(_case('large', 'sensor array', controls='ATTINY1614-SSNR', bmes=17)['input'])
    replay = SavedArrangement(_CHOICE)
    with pytest.raises(ConstraintFailure, match='non-overlapping'):
        resolve_topology(source, source.goal, {}, replay, arrangement_policy='proposal')
    assert not replay.requested
