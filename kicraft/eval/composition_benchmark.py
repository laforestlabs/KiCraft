"""Offline Phase B runner. Construction evidence never substitutes for a session receipt."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time

from .electrical_baseline import checkout_revision, digest
from .electrical_offline import isolate


_DOWNSTREAM_STAGES = (
    'synthesis', 'erc', 'placement', 'routing', 'drc', 'promotion',
    'export', 'authenticated_delivery', 'bench',
)


class _Deadline(BaseException):
    """Product exception handlers must not turn a budget stop into a design rejection."""


@contextmanager
def _budget(seconds):
    def stop(*_):
        raise _Deadline()

    previous = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def construct(case, root, *, arrangement_policy='solver', replay=None):
    """Run real construction without stock, fresh model proposals or stage writes."""
    from kicraft.design.models import IntentSlot
    from kicraft.design.topology_solver import ConstraintFailure
    from kicraft.server.composition import resolve_composition
    from kicraft.server.electrical_session import graph_digest
    from kicraft.server.resolution import resolve_topology
    from kicraft.server.reviewed_filter import _construct
    from .composition_session import passed
    from .composition_witness import witness

    source = IntentSlot.model_validate(case['input'])
    row = dict(id=case['id'], family=case['family'], lane='construction', route=None,
               boundary='composition', verified=False, graph_sha256=None, witness={},
               wiring_committed=False, receipt_sha256=None, failure_kind=None)
    try:
        selection = resolve_composition(source)
        row['route'] = 'reviewed_assembly' if selection.complete else 'solver_assignment'
        row['boundary'] = 'topology'
        proposals = {}
        selection = resolve_topology(source, source.goal, proposals, replay, selection=selection,
                                     autonomous=True, arrangement_policy=arrangement_policy)
        if arrangement := proposals.get('assignment', {}).get('arrangement'):
            row['arrangement'] = arrangement
            if arrangement['origin'] == 'proposal':
                row['route'] = 'proposal'
        row['boundary'] = 'construction'
        arch, bom = _construct(source, root, selection.draft)
        row['boundary'] = 'witness'
        graph = bom.model_dump(exclude_none=True)
        row['graph_sha256'] = graph_digest(graph)
        row['witness'] = witness(case, arch, graph)
    except ValueError as exc:
        reason = str(exc)
        row['failure_kind'] = getattr(exc, 'failure_kind', None)
        if replay is not None and replay.requested:
            row['route'] = 'proposal'
            row['failure_kind'] = row['failure_kind'] or 'rejected_by_compiler'
        if row['boundary'] == 'witness':
            outcome = 'unverified'
            row['failure_kind'] = row['failure_kind'] or 'witness_invalid'
        elif reason == 'unresolved proposal boundary':
            row['route'] = 'proposal'
            outcome = 'unsupported'
        elif 'inconclusive' in reason.casefold():
            outcome = 'inconclusive'
        elif isinstance(exc, ConstraintFailure) and 'requires proven' in reason:
            outcome = 'unsupported'
        else:
            outcome = 'reject'
        row.update(outcome=outcome, reason=reason, passed=passed(case, outcome, reason))
    else:
        row.update(outcome='construct', reason='', verified=True,
                   passed=passed(case, 'construct', ''))
    row['assisted'] = replay is not None and replay.requested
    return row


def _check_orders(row, orders):
    """An unexpected order is a preflight coverage gap, not a sourcing failure."""
    if not row['verified']:
        return
    selected = row['orders']
    missing = sorted(code for code, mpn in selected.items()
                     if code not in orders or orders[code]['mpn'].casefold() != mpn.casefold())
    if not selected or missing:
        row.update(verified=False, passed=False, boundary='inventory_coverage', outcome='inconclusive',
                   failure_kind='inventory_coverage',
                   reason='selected orders outside declared preflight', missing_orders=missing)


def execute(manifest, revision, observations, *, orders=None, inventory_as_of=None):
    from .composition_cohorts import predicates_pass, score_pairs
    from .composition_session import run_case

    cases = manifest['cases']
    case_index = manifest['case_index']
    settings = manifest['settings']
    if set(observations) - {case['id'] for case in cases}:
        raise ValueError('saved interpretations outside cohort')
    results, summaries, pairs = [], {}, {}
    for lane in settings['lanes']:
        rows = []
        for case in cases:
            start = time.monotonic()
            with TemporaryDirectory(prefix='composition-') as tmp:
                try:
                    with _budget(settings['timeout_s']):
                        if lane == 'construction':
                            row = construct(case, Path(tmp))
                        else:
                            row = run_case(case, Path(tmp), lane=lane,
                                           observed=observations.get(case['id']) if lane == 'original' else None)
                            _check_orders(row, orders)
                except _Deadline:
                    row = dict(id=case['id'], family=case['family'], lane=lane, route=None,
                               boundary='budget', outcome='timeout', reason='case deadline exceeded',
                               graph_sha256=None, verified=False, passed=False, witness={},
                               failure_kind='timeout', assisted=None, wiring_committed=None, receipt_sha256=None)
            if not predicates_pass(case, row['witness']):
                row.update(verified=False, passed=False, predicates_failed=True)
                if row['outcome'] == 'construct':
                    row.update(boundary='witness', outcome='unverified', failure_kind='witness_predicate_failed',
                               reason='missing frozen witness predicate')
            index = case_index[case['id']]
            row.update(
                set=case['set'], novelty=case.get('novelty'), case_sha256=index['case_sha256'],
                predicates_sha256=index['predicates_sha256'], attempts=int(row['outcome'] != 'unavailable'),
                inventory_as_of=inventory_as_of if lane != 'construction' else None,
                elapsed_s=round(time.monotonic() - start, 4), input_sha256=digest(case['input']),
                witness_sha256=digest(row['witness']), downstream=dict.fromkeys(_DOWNSTREAM_STAGES, 'unattempted'),
            )
            rows.append(row)
        pairs[lane] = score_pairs(cases, rows)
        summaries[lane] = dict(total=len(rows), outcomes=dict(Counter(r['outcome'] for r in rows)),
                               routes=dict(Counter(r['route'] or 'not_reached' for r in rows)),
                               verified=sum(r['verified'] for r in rows),
                               expected=sum(r['passed'] for r in rows),
                               pairs=len(pairs[lane]), pairs_passed=sum(r['passed'] for r in pairs[lane]))
        results.extend(rows)
    return dict(source_revision=revision, manifest_sha256=manifest['manifest_sha256'],
                settings=settings, cases=results, pairs=pairs, summary=summaries)


def check_replay(previous, current):
    """Same-source repeatability, not a comparison between two different revisions."""
    for key in ('source_revision', 'source_sha256', 'manifest_sha256', 'settings', 'pairs', 'summary'):
        if previous[key] != current[key]:
            raise ValueError(f'replay changed {key}')
    for a, b in zip(previous['cases'], current['cases'], strict=True):
        prefix = f"replay changed {b['lane']}/{b['id']}"
        for field in ('id', 'lane', 'input_sha256', 'route', 'boundary', 'outcome', 'verified',
                      'passed', 'graph_sha256', 'interpretation_divergence', 'orders'):
            if a.get(field) != b.get(field):
                raise ValueError(f'{prefix}/{field}')
        # Historical construction rows omitted assistance even though no proposal was supplied.
        default_assistance = False if a['lane'] == 'construction' and a.get('outcome') != 'timeout' else None
        if a.get('assisted', default_assistance) != b.get('assisted', default_assistance):
            raise ValueError(f'{prefix}/assisted')
        for field in ('set', 'novelty', 'case_sha256', 'predicates_sha256', 'attempts',
                      'inventory_as_of', 'witness_sha256', 'downstream', 'wiring_committed',
                      'receipt_sha256', 'failure_kind'):
            if field in a and (field not in b or a[field] != b[field]):
                raise ValueError(f'{prefix}/{field}')


def _source_hash():
    from .self_eval import _source_fingerprint

    fingerprint = _source_fingerprint()
    if fingerprint == 'unknown':
        raise ValueError('cannot identify evaluation checkout')
    return fingerprint.removeprefix('sha256:')


def _public_manifest(args, settings, revision):
    from .composition_cohorts import curate, freeze, load_public_manifest
    from .composition_controls import public_cases

    if args.manifest:
        return load_public_manifest(args.manifest, expected_sha256=args.expected_sha256)
    draft = curate(dict(visibility='public', cases=public_cases(), settings=settings,
                        stopping_rules={'attempts': 1, 'timeout_s': settings['timeout_s']}))
    return freeze(draft, baseline_revision=revision, candidate_revision=revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lane', action='append', choices=['construction', 'reviewed', 'original'])
    parser.add_argument('--timeout', type=int, default=30, help='per case and lane, seconds')
    for key in ('manifest', 'observations', 'catalog', 'retail', 'inventory', 'compare', 'permit'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--role', choices=['baseline', 'candidate'])
    parser.add_argument('--permit-sha256')
    args = parser.parse_args()
    lanes = args.lane or ['construction']
    if args.timeout < 1 or len(set(lanes)) != len(lanes):
        parser.error('positive budget and distinct lanes required')
    files = (args.inventory, args.catalog, args.retail)
    if (set(lanes) != {'construction'} and not all(files)) or (lanes == ['construction'] and any(files)):
        parser.error('session lanes require --inventory, --catalog and --retail; construction alone takes none')
    if args.observations and 'original' not in lanes:
        parser.error('observations are only accepted in the original lane')
    if bool(args.manifest) != bool(args.expected_sha256):
        parser.error('a manifest must have an independently pinned --expected-sha256')
    if any((args.role, args.permit, args.permit_sha256)):
        if not all((args.role, args.manifest, args.permit, args.permit_sha256)) or args.compare:
            parser.error('private runs require a role, manifest and pinned permit; never replay')
        from .composition_cohorts import _private_path

        for path in (args.output, args.observations, args.inventory):
            if path:
                _private_path(path)
        checkout = Path(__file__).resolve().parents[2]
        if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=checkout):
            parser.error('private comparisons require a clean pinned checkout')
    if (args.output.exists() or Path('.env').exists()
            or (Path(__file__).resolve().parents[2] / '.env').exists()):
        parser.error('use a new output and a non-serving checkout without .env')
    os.umask(0o077)
    if args.role:
        # Keep native stderr and interpreter tracebacks in curator custody too.
        with args.output.with_name(args.output.name + '.log').open('x') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
    isolate()
    from .composition_inventory import checked_snapshot

    revision = checkout_revision()
    source_hash = _source_hash()
    receipt = json.loads(args.inventory.read_bytes()) if args.inventory else None
    context = checked_snapshot(args.catalog, args.retail, receipt) if args.inventory else nullcontext()
    with context:
        # Authorize exposure before reading any retained private answers.
        private = None
        if args.role:
            from .composition_cohorts import open_private_manifest
            private = open_private_manifest(args.manifest, expected_sha256=args.expected_sha256,
                                            authorization_path=args.permit,
                                            authorization_sha256=args.permit_sha256,
                                            role=args.role, source_revision=revision)
        observations = json.loads(args.observations.read_bytes()) if args.observations else {}
        if not isinstance(observations, dict):
            parser.error('expected a map of case IDs to retained responses')
        settings = dict(lanes=lanes, timeout_s=args.timeout, network='seccomp-deny', provider='forbidden',
                        retries=0, inventory=digest(receipt) if receipt is not None else None,
                        observations_sha256=digest(observations) if args.observations else None)
        manifest = private or _public_manifest(args, settings, revision)
        if manifest['settings'] != settings or revision not in manifest['revisions'].values():
            raise ValueError('runner settings or revision differ from frozen manifest')
        report = execute(manifest, revision, observations, orders=receipt['orders'] if receipt else None,
                         inventory_as_of=receipt['as_of'] if receipt else None)
    if source_hash != _source_hash() or revision != checkout_revision():
        raise ValueError('source changed while running')
    report['source_sha256'] = source_hash
    with args.output.open('x') as file:
        json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
    if args.compare:
        check_replay(json.loads(args.compare.read_bytes()), report)
    if not args.role:
        print(json.dumps(report['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
