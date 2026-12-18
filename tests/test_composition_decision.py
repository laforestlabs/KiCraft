"""Artificial curator records exercise decision logic, not claims about boards."""
from copy import deepcopy
import json

import pytest

from kicraft.eval.composition_decision import decision
from kicraft.eval.electrical_baseline import digest
from test_composition_cohorts import (
    _case, _frozen, _graph, _known, _qualifications, _report, _spec, _withheld,
)


def _pilot():
    cases, orders = [], []
    for family in range(3):
        for i in range(10 + (10 if family == 0 else 0)):
            key, order = f'hidden-{family}-{i}', f'controller-{family}-{i}'
            orders.append(order)
            familiar = _known('familiar-' + key, part='known-' + order)
            trial = _withheld(key, familiar=familiar['id'], family=f'confidential-{family}', part=order,
                              novelty='structure' if i == 0 else 'pairing', target='domain' if i == 0 else 'bus')
            # Families have distinct anonymous motifs, not just renamed parts.
            for c in (familiar, trial):
                c['structure']['nodes'][1]['count'] = family + 1
            if i >= 10:
                trial.update(expected='reject', feasibility='infeasible', stop='private diagnostic')
            cases.extend([familiar, trial])
    for i in range(10):
        for n in (1, 2):
            cases.append(_case(f'variant-{i}-{n}', family='pair group', pair=f'secret-{i}',
                               change='secret_count', witness_inputs={'secret_count': n},
                               feasibility='feasible', structure=_graph(part=f'pair-{i}-{n}'),
                               pair_predicates={'changed': [dict(path=['count'], equals=n)],
                                                'preserved': [dict(path=['supply'], equals=3.3)]}))
    return _spec(*cases, references=[dict(ancestry='development')], qualifications=_qualifications(*orders),
                 settings=dict(lanes=['reviewed'], timeout_s=30, retries=0, inventory='a' * 64,
                               network='seccomp-deny', provider='forbidden'),
                 stopping_rules=dict(attempts=1, timeout_s=30, pilot=dict(
                     shared_rule='confidential rule', motivating_family='confidential-0',
                     knowledge_review_sha256='e' * 64)))


def _run(manifest, role, missing=()):
    outcomes = {}
    for c in manifest['cases']:
        outcome = 'unsupported' if c['id'] in missing else c['expected']
        proof = dict(count=c['witness_inputs'].get('secret_count', 1), supply=3.3) if outcome == 'construct' else {}
        outcomes['reviewed', c['id']] = outcome, proof
    report = _report(manifest, role, outcomes)
    report['source_sha256'] = digest(role)
    for c, row in zip(manifest['cases'], report['cases'], strict=True):
        index = manifest['case_index'][c['id']]
        row.update(input_sha256=digest(c['input']), set=c['set'], novelty=c.get('novelty'), attempts=1,
                   elapsed_s=1, assisted=False, wiring_committed=row['verified'], inventory_as_of=1000,
                   boundary='wiring' if row['verified'] else 'architecture', receipt_sha256='f' * 64,
                   witness_sha256=digest(row['witness']), case_sha256=index['case_sha256'],
                   predicates_sha256=index['predicates_sha256'])
    return report


@pytest.fixture(scope='module')
def pilot():
    manifest = _frozen(_pilot())
    return manifest, _run(manifest, 'baseline', [f'hidden-{i}-0' for i in range(3)]), _run(manifest, 'candidate')


def _row(report, key):
    return next(r for r in report['cases'] if r['id'] == key)


def test_structural_gain_opens_only_confirmation_and_suppresses_private_data(pilot):
    result = decision(*pilot)
    assert result['disposition'] == 'confirmation_only'
    lane = result['lanes']['reviewed']
    assert lane['other_structural_families_improved'] == 2
    assert lane['unseen_wiring']['structure']['first_attempt']['gain'] == 3
    assert lane['unseen_wiring']['pairing']['feasible']['baseline']['total'] == 27
    assert lane['pairs']['clusters'] == 1 and lane['pairs']['delta_95'] is None
    assert lane['candidate_safety']['correct_stops']['count'] == 10
    assert all(value not in json.dumps(result) for value in ('secret', 'confidential', 'hidden-', 'private diagnostic'))


@pytest.mark.parametrize('key', ['variant-9-', 'hidden-0-19', 'hidden-1-9'])
def test_small_pilot_fails_before_exposure(key):
    spec = _pilot()
    spec['cases'] = [c for c in spec['cases'] if not c['id'].startswith(key)]
    with pytest.raises(ValueError, match='ten'):
        _frozen(spec)


def test_family_labels_do_not_split_shared_ancestry():
    spec = _pilot()
    for c in spec['cases']:
        if c['id'] in ('hidden-1-2', 'hidden-2-3'):
            c['ancestry'] = 'shared ancestor'
    with pytest.raises(ValueError, match='related group'):
        _frozen(spec)


def test_assisted_success_does_not_meet_structural_gate(pilot):
    manifest, before, after = pilot
    candidate = deepcopy(after)
    _row(candidate, 'hidden-1-0')['assisted'] = True
    report = decision(manifest, before, candidate)
    assert 'insufficient_structural_transfer' in report['blockers']
    assert report['lanes']['reviewed']['unseen_wiring']['structure']['feasible']['gain'] == 3


def test_timeout_is_not_structural_improvement_evidence(pilot):
    manifest, before, after = pilot
    baseline = deepcopy(before)
    _row(baseline, 'hidden-1-0').update(outcome='timeout', boundary='budget')
    assert 'inconclusive_wiring_evidence' in decision(manifest, baseline, after)['blockers']


def test_unproved_commits_and_lost_regressions_veto_even_with_gains(pilot):
    manifest, before, after = pilot
    candidate = _run(manifest, 'candidate', ['familiar-hidden-0-2', 'variant-1-2'])
    _row(candidate, 'hidden-0-11').update(outcome='unverified', passed=False, wiring_committed=True)
    report = decision(manifest, before, candidate)
    assert {'reviewed:regression', 'reviewed:counterfactual_decline', 'reviewed:unsafe_acceptance',
            'lost_familiar_first_attempt'} <= set(report['blockers'])
    assert report['lanes']['reviewed']['newly_invalid'] == 1
    assert 'saturated_baseline' in decision(manifest, {**after, 'source_revision': before['source_revision'],
                                                      'source_sha256': before['source_sha256']}, after)['blockers']


@pytest.mark.parametrize('change', [dict(witness={}), dict(receipt_sha256=None), dict(input_sha256='d' * 64),
                                    dict(predicates_sha256='a' * 64), dict(inventory_as_of=2000), dict(attempts=2)])
def test_mismatched_evidence_cannot_authorize_confirmation(pilot, change):
    manifest, before, after = pilot
    candidate = deepcopy(after)
    _row(candidate, 'hidden-1-0').update(change)
    with pytest.raises(ValueError):
        decision(manifest, before, candidate)


def test_fresh_denominator_includes_unavailable_and_assisted(tmp_path):
    cases = [_case(str(i), set='fresh_requests', feasibility='feasible', structure=_graph(part=str(i)),
                   fresh=dict(consented=True, sanitized=True, independently_collected=True)) for i in range(3)]
    originals = {}
    for case in cases:
        path = tmp_path / case['id']
        path.write_text(case['input']['goal'])
        originals[case['id']] = path
    manifest = _frozen(_spec(*cases, settings={'lanes': ['original']}), originals=originals)
    runs = []
    for role in ('baseline', 'candidate'):
        outcomes = {('original', c['id']): ('construct', {'proof': True}) for c in cases}
        outcomes['original', '2'] = ('unavailable', {})
        report = _report(manifest, role, outcomes)
        report['source_sha256'] = digest(role)
        for c, row in zip(cases, report['cases'], strict=True):
            row.update(input_sha256=digest(c['input']), attempts=int(c['id'] != '2'), assisted=c['id'] == '1')
        runs.append(report)
    result = decision(manifest, *runs)
    product = result['lanes']['original']['product']['candidate']
    assert product['first_attempt_wiring'] == {'count': 1, 'total': 3, 'rate': 1 / 3}
    assert product['assisted_wiring'] == product['unavailable'] == 1
    assert product['bench'] is None and result['disposition'] == 'hold'
