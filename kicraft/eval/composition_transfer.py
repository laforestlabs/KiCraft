"""Frozen public I2C segmentation diagnostic, not an unseen or cross-family evaluation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .electrical_offline import isolate


def _manifest(source_sha256):
    from .composition_controls import _ATTINY412, _ATTINY1614, _case

    family = 'onboard BME280 I2C address sharing'
    cases = []
    contexts = (
        ('attiny412-buttons-gpio-led', dict(controls=_ATTINY412, buttons=2, gpio_leds=1)),
        ('attiny1614-eeproms', dict(controls=_ATTINY1614, eeproms=2)),
        ('attiny1614-rail-leds-button', dict(controls=_ATTINY1614, rail_leds=2, buttons=1)),
    )
    for context, companions in contexts:
        for sensors in (1, 3):
            cases.append(_case(f'{context}-{sensors}', family, pair=context, change='bmes',
                               bmes=sensors, **companions))
    cases.extend((
        dict(_case('attiny412-gpio-limit', family, 'reject', stop='no joint assignment',
                   controls=_ATTINY412, buttons=4, bmes=3),
             stop_boundary='topology', control='Four buttons and hardware TWI exceed the available pins.'),
        dict(_case('attiny1614-channel-limit', family, 'unsupported', stop='non-overlapping target addresses',
                   controls=_ATTINY1614, bmes=17),
             stop_boundary='topology', control='Seventeen BME280s need nine two-address channels; '
                                               'the reviewed switch has eight. The gate preserves the direct conflict.'),
    ))
    return dict(schema_version=1, visibility='public', novelty='development control',
                scope='One related onboard BME280 I2C cluster: different surrounding contexts, '
                      'not unseen structures or independent families.',
                source_sha256=source_sha256, cases=cases,
                settings=dict(policies=['direct', 'solver'], lane='construction', per_trial_timeout_s=30,
                              attempts_per_case_and_policy=1, retries=0, provider='forbidden',
                              provider_calls=0, network='seccomp-deny', inventory=None))


def _encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _freeze(path, source_sha256):
    payload = _encode(_manifest(source_sha256))
    with path.open('xb') as target:
        target.write(payload)
    return sha256(payload).hexdigest()


def _load_manifest(path, expected_sha256, source_sha256):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('manifest SHA-256 does not match the independently recorded pin')
    manifest = json.loads(payload)
    if _encode(manifest) != _encode(_manifest(source_sha256)):
        raise ValueError('manifest differs from the public diagnostic or its frozen source')
    return manifest


def _run_trial(case, policy, timeout_s):
    from .composition_benchmark import _Deadline, _budget, construct
    from .electrical_baseline import digest

    start = time.monotonic()
    with TemporaryDirectory(prefix='composition-transfer-') as tmp:
        try:
            with _budget(timeout_s):
                row = construct(case, Path(tmp), arrangement_policy=policy)
        except _Deadline:
            row = dict(id=case['id'], family=case['family'], lane='construction', route=None,
                       boundary='budget', outcome='timeout', reason='case deadline exceeded',
                       verified=False, passed=False, graph_sha256=None, witness={})
    if 'stop_boundary' in case:
        if row['boundary'] != case['stop_boundary']:
            row['passed'] = False
        row.update(expected_boundary=case['stop_boundary'], expected_stop=case['stop'],
                   control=case['control'])
    row.update(policy=policy, expected=case['expected'], assisted=False, attempts=1, provider_calls=0,
               witness_sha256=digest(row['witness']), case_sha256=digest(case), inventory_as_of=None,
               input_sha256=digest(case['input']), witness_inputs_sha256=digest(case['witness_inputs']),
               elapsed_s=round(time.monotonic() - start, 4))
    return row


def _changes(before, after):
    return dict(gains=[key for key in before if after[key] and not before[key]],
                losses=[key for key in before if before[key] and not after[key]])


def _score(manifest, trials):
    from .composition_controls import pair_scores

    cases = manifest['cases']
    policies = manifest['settings']['policies']
    ids = [case['id'] for case in cases]
    expected = {(policy, case_id) for policy in policies for case_id in ids}
    indexed = {}
    for row in trials:
        key = row['policy'], row['id']
        if key not in expected:
            raise ValueError(f'unexpected trial: {key[0]}/{key[1]}')
        if key in indexed:
            raise ValueError(f'duplicate trial: {key[0]}/{key[1]}')
        indexed[key] = row
    if missing := expected - indexed.keys():
        names = ', '.join(f'{policy}/{case_id}' for policy, case_id in sorted(missing))
        raise ValueError(f'incomplete trials, missing: {names}')

    feasible = [case['id'] for case in cases if case['expected'] == 'construct']
    required_stops = [case['id'] for case in cases if 'stop_boundary' in case]
    lanes, verified, stopped, paired = {}, {}, {}, {}
    for policy in policies:
        rows = {case_id: indexed[policy, case_id] for case_id in ids}
        ordered = list(rows.values())
        pairs = pair_scores(cases, ordered)
        verified[policy] = {key: rows[key]['verified'] and rows[key]['passed'] for key in feasible}
        stopped[policy] = {key: rows[key]['passed'] for key in required_stops}
        paired[policy] = {row['pair']: row['passed'] for row in pairs}
        lanes[policy] = dict(
            cases=ordered, pairs=pairs,
            invalid_acceptances=[key for key in required_stops if rows[key]['outcome'] == 'construct'],
            summary=dict(total=len(ids), expected_outcomes=sum(row['passed'] for row in rows.values()),
                         feasible=len(feasible), verified_feasible=sum(verified[policy].values()),
                         required_stops=len(required_stops), correct_stops=sum(stopped[policy].values()),
                         pairs=len(pairs), pairs_passed=sum(paired[policy].values())),
        )
    return dict(lanes=lanes, changes=dict(cases=_changes(verified['direct'], verified['solver']),
                                        required_stops=_changes(stopped['direct'], stopped['solver']),
                                        pairs=_changes(paired['direct'], paired['solver'])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze', help='write the predeclared public manifest and print its SHA-256')
    freeze.add_argument('path', type=Path)
    run = commands.add_parser('run', help='compare the two policies on the independently pinned manifest')
    run.add_argument('path', type=Path)
    run.add_argument('output', type=Path)
    run.add_argument('--expected-sha256', required=True)
    args = parser.parse_args(argv)
    output = args.path if args.command == 'freeze' else args.output
    if (output.exists() or output.is_symlink() or Path('.env').exists()
            or (Path(__file__).resolve().parents[2] / '.env').exists()):
        parser.error('use a fresh output and a non-serving checkout without .env')
    os.umask(0o077)
    isolate()
    from .composition_benchmark import _source_hash

    source_sha256 = _source_hash()
    if args.command == 'freeze':
        print(_freeze(output, source_sha256))
        return
    try:
        manifest = _load_manifest(args.path, args.expected_sha256, source_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    settings = manifest['settings']
    trials = [_run_trial(case, policy, settings['per_trial_timeout_s'])
              for case in manifest['cases'] for policy in settings['policies']]
    report = _score(manifest, trials)
    if source_sha256 != _source_hash():
        raise ValueError('source changed while running')
    report.update(source_sha256=source_sha256, manifest_sha256=args.expected_sha256,
                  visibility=manifest['visibility'], scope=manifest['scope'], novelty=manifest['novelty'],
                  settings=settings)
    with output.open('xb') as target:
        target.write(_encode(report))
    print(json.dumps({policy: lane['summary'] for policy, lane in report['lanes'].items()}, sort_keys=True))


if __name__ == '__main__':
    main()
