"""Public arrangement ablation. Hand-authored suggestions, not model observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .composition_benchmark import _Deadline, _budget, _source_hash, construct
from .composition_controls import pair_scores, public_cases
from .electrical_baseline import digest
from .electrical_offline import isolate


class SavedArrangement:
    """No provider, no free-form topology or second attempt."""

    def __init__(self, choice):
        self.choice = choice
        self.requested = False
        self.context = None

    def request(self, stage, *, scope, schema, context):
        if self.requested or (stage, scope) != ('architecture', 'i2c_arrangement'):
            raise ValueError('Outside the one-request I2C replay budget.')
        self.requested = True
        self.context = context
        return self.choice


def _run(case, policy, choice=None):
    replay = SavedArrangement(choice) if policy == 'proposal' else None
    start = time.monotonic()
    with TemporaryDirectory(prefix='arrangement-') as tmp:
        try:
            with _budget(30):
                row = construct(case, Path(tmp), arrangement_policy=policy, replay=replay)
        except _Deadline:
            row = dict(id=case['id'], outcome='timeout', reason='case deadline exceeded',
                       boundary='budget', verified=False, passed=False, graph_sha256=None, witness={})
    assisted = bool(replay and replay.requested)
    row.update(policy=policy, assisted=assisted, input_sha256=digest(case['input']),
               proposal_attempts=int(assisted), cost_usd=0, elapsed_s=round(time.monotonic() - start, 4))
    if replay:
        row.update(saved_choice=choice, proposal_sha256=digest(choice), context=replay.context)
    return row


def compare():
    cases = [case for case in public_cases() if case.get('pair') == 'sensor-count']
    # Frozen observations independent of the solver's registry or grouping heuristic.
    helpful = {'strategy': 'tca9548a-i2c-switch@1', 'segments': [2, 2]}
    lanes = {}
    for policy in ('direct', 'solver', 'proposal'):
        rows = [_run(case, policy, helpful) for case in cases]
        lanes[policy] = dict(cases=rows, pairs=pair_scores(cases, rows))
    many, = [c for c in cases if c['id'] == 'E2']
    trials = {
        'alternative': dict(helpful, segments=[1, 1, 1, 1]),
        'incompatible': dict(helpful, segments=[3, 1]),
        'lost_target': dict(helpful, segments=[1, 2]),
        'unknown': dict(helpful, strategy='unreviewed-switch@1'),
        'substitution': dict(helpful, protocol='spi', exact_part='BMP280'),
        'fabricated': dict(helpful, voltage_v=5, stock=500, approved=True),
    }
    controls = {key: _run(many, 'proposal', choice) for key, choice in trials.items()}
    matched = list(zip(lanes['solver']['cases'], lanes['proposal']['cases'], strict=True))
    gains = [b['id'] for a, b in matched if not a['verified'] and b['verified'] and b['passed']]
    losses = [a['id'] for a, b in matched if (a['verified'] and not b['verified']) or (a['passed'] and not b['passed'])]
    invalid = [key for key, row in controls.items() if key != 'alternative' and row['outcome'] == 'construct']
    complete = all(row['outcome'] == 'reject' and row['boundary'] == 'topology' and row['assisted']
                   for key, row in controls.items() if key != 'alternative')
    return dict(source_sha256=_source_hash(), provenance='hand-authored public replay',
                settings=dict(timeout_s=30, max_proposals=1, provider_calls=0), lanes=lanes,
                controls=controls, gains=gains, losses=losses, invalid_acceptances=invalid,
                retain_assistance=bool(gains and not losses and not invalid and complete and
                                       all(p['passed'] for p in lanes['proposal']['pairs'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if Path('.env').exists() or (Path(__file__).resolve().parents[2] / '.env').exists() or args.output.exists():
        parser.error('use a fresh output and a non-serving checkout without .env')
    isolate()
    report = compare()
    with args.output.open('x') as file:
        json.dump(report, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps({key: report[key] for key in ('gains', 'losses', 'invalid_acceptances', 'retain_assistance')}))


if __name__ == '__main__':
    main()
