"""Exercise the public controls without opening a provider or supplier connection."""

from hashlib import sha256
import json
import os
import subprocess
import sys

import pytest

from kicraft.eval.composition_controls import public_cases
from kicraft.eval.composition_session import passed, run_case
from kicraft.eval.electrical_baseline import digest
from kicraft.parts_library import jlcparts, lcsc_retail
import test_inventory

_frozen = test_inventory.frozen


def _case(case_id):
    return next(case for case in public_cases() if case['id'] == case_id)


def _observed(case, response):
    return dict(brief_sha256=sha256(case['input']['goal'].encode()).hexdigest(),
                stages={'intent': json.dumps(response)})


def _isolated(tmp_path, case, lane, observed=None):
    root = tmp_path / 'project'
    root.mkdir()
    home = tmp_path / 'home'
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if key in {
        'PATH', 'KICRAFT_INVENTORY_AS_OF', 'KICRAFT_JLCPARTS_DB', 'KICRAFT_LCSC_RETAIL_CACHE',
        'KICRAFT_BOM_RETAIL_STOCK_FLOOR', 'KICRAFT_BOM_STOCK_FLOOR',
    }}
    env.update(HOME=str(home), OPENBLAS_NUM_THREADS='1')
    script = '''
import json
from pathlib import Path
import sys
from kicraft.eval.electrical_offline import isolate
isolate()
profile = sys.getprofile()
from kicraft.eval.composition_session import run_case
from kicraft.server import stage_runtime
provider_boundary = stage_runtime.call_stage_provider
case, lane, observed = json.load(sys.stdin)
print(json.dumps(run_case(case, Path(sys.argv[1]), lane=lane, observed=observed)))
assert sys.getprofile() is profile and stage_runtime.call_stage_provider is provider_boundary
'''
    flags = ['-S'] if sys.flags.no_site else []
    proc = subprocess.run([sys.executable, '-B', *flags, '-c', script, str(root)],
                          input=json.dumps([case, lane, observed]), text=True,
                          capture_output=True, env=env, timeout=45)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout), root


def _terminal_stock(frozen):
    order = 'WJ126V-5.0-02P-14-00A'
    test_inventory._catalog(jlcparts.db_path(), [
        (8404, order, 'Plugin,P=5mm', 'Ningbo Kangnex Elec', 1000, 'Screw Terminal Blocks', 2),
    ], frozen - 120)
    lcsc_retail.cache_path().write_text(json.dumps({
        'C8404': test_inventory._reading('C8404', order, 'KANGNEX', frozen - 20),
    }))


@pytest.mark.parametrize('lane', ['reviewed', 'original'])
def test_direct_delivery_has_independent_wiring_and_sourcing_proof(tmp_path, _frozen, lane):
    _terminal_stock(_frozen)
    case = _case('D1')
    observed = None
    if lane == 'original':
        observed = _observed(case, {**case['input'], 'project_stem': 'DIRECT_DELIVERY'})
        # Autonomous replay must not depend on or inherit this reviewed decision.
        case['reviewed_profile'] = 'No operating profile was reviewed in this lane.'
    row, root = _isolated(tmp_path, case, lane, observed)
    assert (row['outcome'], row['route'], row['boundary']) == ('construct', 'solver_assignment', 'wiring'), row
    assert row['passed'] and row['verified']
    assert row['assisted'] is (lane == 'reviewed')
    assert row['orders'] == {'C8404': 'WJ126V-5.0-02P-14-00A'}
    state = json.loads((root / '.kicraft' / 'state.json').read_bytes())
    plan = state['electrical_plan']
    assert row['wiring_committed'] and row['receipt_sha256'] == digest(plan)
    assert row['graph_sha256'] == plan['graph']
    assert len({endpoint['ref'] for net in state['bom']['connections'] for endpoint in net['endpoints']}) == 2
    decision, = plan['decisions']
    assert (decision.get('source') == 'autonomous') is (lane == 'original')
    assert not state['intent_answers']


def test_independent_witness_can_reject_committed_wiring(tmp_path, _frozen):
    _terminal_stock(_frozen)
    case = _case('D1')
    case['witness_inputs']['vin'] = 12
    row, root = _isolated(tmp_path, case, 'reviewed')
    assert (row['boundary'], row['outcome'], row['failure_kind']) == ('witness', 'unverified', 'witness_invalid')
    assert row['wiring_committed'] and not row['verified'] and not row['passed']
    assert row['receipt_sha256'] is None
    assert json.loads((root / '.kicraft' / 'state.json').read_bytes())['wiring_complete'] is True


def test_reviewed_profile_must_match_before_consent(tmp_path, _frozen):
    _terminal_stock(_frozen)
    case = _case('D1')
    case['reviewed_profile'] = 'VIN: 12 V from node_0_.positive'
    row, root = _isolated(tmp_path, case, 'reviewed')
    assert (row['outcome'], row['route'], row['boundary']) == ('clarify', 'solver_assignment', 'architecture'), row
    assert 'VIN: 5 V' in row['reason'] and not row['assisted'] and not row['passed']
    assert row['wiring_committed'] is False and row['receipt_sha256'] is None
    assert not json.loads((root / '.kicraft' / 'state.json').read_bytes()).get('wiring_complete')


def test_original_records_dropped_service_and_refuses_topology_proposal(tmp_path, _frozen):
    case = _case('D1')
    submitted = {**case['input'], 'project_stem': 'DIRECT_DELIVERY'}
    submitted['services'] = [s for s in submitted['services'] if s['function'] != 'dc_delivery']
    row, _ = _isolated(tmp_path, case, 'original', _observed(case, submitted))
    assert (row['boundary'], row['route'], row['outcome']) == ('intent', 'proposal', 'proposal_required'), row
    assert row['failure_kind'] == 'offline_proposal_required'
    lost, = row['interpretation_divergence']['missing_services']
    assert lost['function'] == 'dc_delivery'
    assert not row['verified'] and not row['assisted'] and not row['passed']


@pytest.mark.parametrize(('flags', 'expected'), [({}, 'unavailable'), ({'material': True}, 'unsupported')])
def test_original_runs_question_policy_without_approved_answers(tmp_path, flags, expected):
    case = _case('E4')
    question = 'What is the maximum sensor cable length and capacitance?'
    observed = _observed(case, {'questions': [{
        'text': question, 'stage': 'intent', 'blocking': True, 'topics': ['other'], **flags,
        'options': ['Measure the cable', 'Specify a maximum length and capacitance'],
    }]})
    row, root = _isolated(tmp_path, case, 'original', observed)
    assert row['boundary'] == 'intent' and row['route'] is None
    assert row['outcome'] == expected and question in row['reason'], row
    assert not row['verified'] and not row['assisted'] and not row['passed']
    state = json.loads((root / '.kicraft' / 'state.json').read_bytes())
    assert not state.get('intent') and not state.get('intent_answers')


def test_reviewed_scores_specific_controller_rejection(tmp_path, _frozen):
    case = _case('G8')
    row, _ = _isolated(tmp_path, case, 'reviewed')
    assert row['outcome'] == 'reject' and row['passed'], row
    assert case['stop'] in row['reason'] and not row['verified']
    assert not passed({**case, 'stop': 'rail overload'}, row['outcome'], row['reason'])


def test_original_requires_bound_intent_only(tmp_path):
    case = _case('D1')
    unavailable = run_case(case, tmp_path, lane='original')
    assert unavailable['outcome'] == 'unavailable' and not unavailable['passed']
    observed = _observed(case, {**case['input'], 'project_stem': 'DIRECT_DELIVERY'})
    with pytest.raises(ValueError, match='bound to this brief'):
        run_case(case, tmp_path, lane='original', observed={**observed, 'brief_sha256': '0' * 64})
    observed['stages']['architecture'] = '{}'
    with pytest.raises(ValueError, match='no circuit proposals'):
        run_case(case, tmp_path, lane='original', observed=observed)
