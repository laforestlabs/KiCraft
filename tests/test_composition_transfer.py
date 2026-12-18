import hashlib
import json

import pytest

from kicraft.eval.composition_transfer import _freeze, _load_manifest, _manifest, _score


_SOURCE = '1' * 64


def test_manifest_pin_binds_frozen_bytes_expectations_and_source(tmp_path):
    path = tmp_path / 'transfer.json'
    pin = _freeze(path, _SOURCE)
    frozen = _load_manifest(path, pin, _SOURCE)
    with pytest.raises(ValueError, match='independently recorded pin'):
        _load_manifest(path, None, _SOURCE)
    with pytest.raises(ValueError, match='frozen source'):
        _load_manifest(path, pin, '2' * 64)
    with pytest.raises(FileExistsError):
        _freeze(path, _SOURCE)

    # A new digest alone must not authorize a changed stop policy.
    stop = next(case for case in frozen['cases'] if case['id'] == 'attiny412-gpio-limit')
    stop['stop'] = 'non-overlapping target addresses'
    replacement = json.dumps(frozen).encode()
    path.write_bytes(replacement)
    with pytest.raises(ValueError, match='independently recorded pin'):
        _load_manifest(path, pin, _SOURCE)
    with pytest.raises(ValueError, match='public diagnostic'):
        _load_manifest(path, hashlib.sha256(replacement).hexdigest(), _SOURCE)


@pytest.fixture
def all_failed_trials():
    manifest = _manifest(_SOURCE)
    trials = [dict(id=case['id'], policy=policy, outcome='timeout', boundary='budget',
                   reason='case deadline exceeded', passed=False, verified=False, witness={})
              for case in manifest['cases'] for policy in manifest['settings']['policies']]
    return manifest, trials


def test_missing_trial_is_not_confused_with_a_failed_attempt(all_failed_trials):
    manifest, trials = all_failed_trials
    report = _score(manifest, trials)
    summary = report['lanes']['solver']['summary']
    assert summary['feasible'] == 6 and summary['verified_feasible'] == 0
    assert summary['required_stops'] == 2 and summary['correct_stops'] == 0
    assert summary['pairs'] == 3 and summary['pairs_passed'] == 0
    with pytest.raises(ValueError, match='incomplete trials, missing: solver/attiny1614-channel-limit'):
        _score(manifest, trials[:-1])


def test_duplicate_trial_cannot_fill_a_missing_policy_slot(all_failed_trials):
    manifest, trials = all_failed_trials
    with pytest.raises(ValueError, match='duplicate trial: direct/attiny1614-channel-limit'):
        _score(manifest, trials[:-1] + [trials[-2]])
    with pytest.raises(ValueError, match='unexpected trial: proposal/attiny1614-channel-limit'):
        _score(manifest, trials[:-1] + [dict(trials[-1], policy='proposal')])
