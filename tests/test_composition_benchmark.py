from copy import deepcopy

import pytest

from kicraft.eval import composition_benchmark as benchmark
from kicraft.eval.composition_benchmark import _check_orders, check_replay, execute
from kicraft.eval.composition_cohorts import curate, freeze
from kicraft.eval.composition_controls import public_cases
from kicraft.eval.electrical_baseline import digest


def test_undeclared_substitution_cannot_claim_snapshot_coverage():
    row = dict(verified=True, passed=True, outcome='construct', orders={'C123': 'OTHER-ORDER'})
    _check_orders(row, {'C123': {'mpn': 'REVIEWED'}})
    assert not row['verified'] and not row['passed']
    assert row['outcome'] == 'inconclusive' and row['missing_orders'] == ['C123']
    assert row['failure_kind'] == 'inventory_coverage'


def _manifest(case, *lanes):
    settings = dict(lanes=list(lanes), timeout_s=30)
    draft = curate(dict(visibility='public', cases=[case], settings=settings,
                        stopping_rules={'attempts': 1, 'timeout_s': 30}))
    return freeze(draft, baseline_revision='1' * 40, candidate_revision='1' * 40)


def test_execute_keeps_frozen_metadata_and_witness_on_predicate_failure():
    case = next(case for case in public_cases() if case['id'] == 'D1')
    case['predicates'] = [dict(path=['rails', 'input', 1], equals=12)]
    manifest = _manifest(case, 'construction', 'original')
    construction, unavailable = execute(
        manifest, manifest['revisions']['baseline'], {}, inventory_as_of=1000,
    )['cases']

    assert construction['witness']['rails']['input'][1] == 5
    assert (construction['boundary'], construction['outcome'], construction['failure_kind']) == (
        'witness', 'unverified', 'witness_predicate_failed',
    )
    assert not construction['verified'] and not construction['passed']
    assert construction['attempts'] == 1
    assert construction['inventory_as_of'] is None
    assert construction['wiring_committed'] is False and construction['assisted'] is False
    assert unavailable['outcome'] == 'unavailable' and unavailable['attempts'] == 0
    assert unavailable['inventory_as_of'] == 1000
    index = manifest['case_index']['D1']
    for row in (construction, unavailable):
        assert row['set'] == 'known' and row['novelty'] is None
        assert row['case_sha256'] == index['case_sha256']
        assert row['predicates_sha256'] == index['predicates_sha256']
        assert row['witness_sha256'] == digest(row['witness'])
        assert row['receipt_sha256'] is None
        assert row['downstream'] == dict.fromkeys((
            'synthesis', 'erc', 'placement', 'routing', 'drc', 'promotion',
            'export', 'authenticated_delivery', 'bench',
        ), 'unattempted')


def test_execute_retains_timeout_as_unobserved(monkeypatch):
    case = next(case for case in public_cases() if case['id'] == 'D1')
    case['predicates'] = [dict(path=['rails', 'input', 1], equals=5)]
    manifest = _manifest(case, 'construction')

    def stop(*_):
        raise benchmark._Deadline

    monkeypatch.setattr(benchmark, 'construct', stop)
    row, = execute(manifest, manifest['revisions']['baseline'], {})['cases']
    assert (row['boundary'], row['outcome'], row['failure_kind']) == ('budget', 'timeout', 'timeout')
    assert row['attempts'] == 1 and row['witness_sha256'] == digest({})
    assert row['assisted'] is None and row['wiring_committed'] is None


@pytest.mark.parametrize('field,value', [
    ('graph_sha256', 'different'), ('boundary', 'wiring'), ('route', 'reviewed_assembly'),
    ('interpretation_divergence', {'missing': ['rail']}), ('passed', False), ('assisted', True),
])
def test_repeatability_is_not_just_an_aggregate(field, value):
    row = dict(id='drive', lane='original', graph_sha256='graph', boundary='witness',
               route='solver_assignment', interpretation_divergence={}, passed=True,
               assisted=False, elapsed_s=1.0)
    report = dict(source_revision='revision', source_sha256='source', manifest_sha256='frozen',
                  settings={}, pairs={}, summary={}, cases=[row])
    other = deepcopy(report)
    other['cases'][0]['elapsed_s'] = 2.0
    check_replay(report, other)
    other['cases'][0][field] = value
    with pytest.raises(ValueError, match='original/drive/' + field):
        check_replay(report, other)


def test_replay_accepts_legacy_construction_but_compares_new_evidence():
    row = dict(id='drive', lane='construction', outcome='construct')
    historical = dict(source_revision='revision', source_sha256='source', manifest_sha256='frozen',
                      settings={}, pairs={}, summary={}, cases=[row])
    current = {**historical, 'cases': [{**row, 'assisted': False, 'witness_sha256': digest({'rails': 5})}]}
    check_replay(historical, current)
    changed = deepcopy(current)
    changed['cases'][0]['witness_sha256'] = digest({'rails': 12})
    with pytest.raises(ValueError, match='construction/drive/witness_sha256'):
        check_replay(current, changed)
