"""Public physical replay. No private input, model, stock refresh or fabrication dispatch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .electrical_offline import isolate
from .physical_archive_evidence import certify_archive_geometry
from .physical_contract_evidence import audit_physical_board, freeze_physical_contract, layout_binding_errors


_BASELINE = 'e4038c1b6103a209992befe50a8c59fe0d4270d0'
_PLANS = Path(__file__).resolve().parents[2] / 'docs/plans'
_PINS = {
    'phase-b-2026-12-18/session-manifest.json': '1279942bc85b85dc123e7bfe604ff1a7524224493657c9bb07e9613bcc341681',
    'phase-b-2026-12-18/inventory.json': '81ed2a4a6f302cf88ab60112224670de93252f29c73b05ecb113f8be2b2e159a',
    'phase-e-2026-12-18/sessions.json': 'b78b03d607f14b6e7742540a1b411c6f5a3a94f0aef2a18b7bfd3d93c5774b6f',
}
_BUILD_SECONDS = 180


def _inputs():
    from hashlib import sha256

    for name, expected in _PINS.items():
        data = (_PLANS / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'public evidence changed: {name}')
        yield json.loads(data)


def _same_graph(before, after):
    return (before['verified'] is True and after['verified'] is True
            and after['passed'] is True and after['wiring_committed'] is True
            and all(before[key] == after[key] for key in (
                'id', 'lane', 'assisted', 'graph_sha256', 'witness', 'orders')))


def _child_environment():
    if os.environ.get('KICRAFT_LLM_MODE') != 'offline':
        raise RuntimeError('native replay requires the offline evaluator')
    paths = (str(Path(__file__).with_name('offline_child')), os.environ.get('PYTHONPATH'))
    return {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, paths))}


def _launch(root):
    cmd = [sys.executable, '-B', '-m', 'kicraft.design.cli_app', 'build',
           str(root / '.kicraft/state.json'), str(root / 'generated'), '--quality', 'fast', '--no-archive']
    with (root / 'native.log').open('xb') as log:
        with subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                              env=_child_environment(), start_new_session=True) as child:
            try:
                return child.wait(timeout=_BUILD_SECONDS)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                return 'timeout'


def _audit(root, row, contract):
    from .artifact_evidence import extract_artifact_facts
    from .electrical_candidate import sha
    from .product_acceptance import _certify_drc, _certify_fabrication_archives
    from kicraft.server.electrical_session import graph_digest

    stages = row['downstream']
    facts, artifacts = extract_artifact_facts(root)
    check = facts.get('synthesis_check', {})
    gate = facts.get('build_gate', {})
    row['native_reasons'] = gate.get('reasons', [])
    stages['synthesis'] = 'pass' if check.get('status') == 'ok' else 'unverified'
    stages['erc'] = facts['gates'].get('erc', 'unverified')
    state = json.loads((root / '.kicraft/state.json').read_bytes())
    row['graph_unchanged'] = graph_digest(state['bom']) == row['graph_sha256'] == state['electrical_plan']['graph']
    if not row['graph_unchanged'] or not facts['board_loaded'] or not state['artifacts'].get('routed_pcb'):
        return
    board = root / facts['delivered_board_path']
    row['board_sha256'] = sha(board)
    if gate.get('board_sha256') != row['board_sha256']:
        row['audit_error'] = 'build gate is not bound to the delivered board'
        return
    native_ok = gate.get('physical_ok') is True
    stages['promotion'] = 'pass' if native_ok else 'fail'
    row['audit_errors'] = errors = _certify_drc(root, facts, artifacts, timeout_s=30)
    row['drc'] = facts.get('drc_certification')
    stages['drc'] = row['drc']['status'] if row['drc'] else 'unverified'

    binding_errors = layout_binding_errors(board.with_name(f'{board.stem}_autoplacer.json'), contract)
    if freeze_physical_contract(state, row['witness']) != contract:
        binding_errors.append('approved physical contract changed during the native build')
    row['physical_binding_errors'] = binding_errors
    row['inspection'] = inspection = audit_physical_board(board, contract)
    for stage, violations in (
        ('placement', inspection['placement_errors']), ('routing', inspection['routing_errors']),
    ):
        stages[stage] = 'fail' if violations else 'pass' if native_ok and not binding_errors else 'unverified'

    if row['build_rc'] == 0 and gate.get('ok') is True and gate.get('fab_acceptable') is True:
        export_errors = _certify_fabrication_archives(root, facts, artifacts)
        errors.extend(export_errors)
        row['archive'] = facts.get('fabrication_archive_certification')
        if export_errors:
            stages['export'] = 'fail'
        else:
            row['archive_geometry'] = geometry = certify_archive_geometry(root, board, row['archive'])
            stages['export'] = geometry['status']
    if sha(board) != row['board_sha256']:
        row['audit_error'] = 'delivered board changed during the independent audit'
        return
    row['fulfilled'] = all(stages[key] == 'pass' for key in (
        'synthesis', 'erc', 'placement', 'routing', 'drc', 'promotion', 'export'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('catalog', 'retail', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    if (Path.cwd() / '.env').exists() or (_PLANS.parents[1] / '.env').exists():
        parser.error('use a non-serving checkout without .env')
    os.umask(0o077)
    isolate()
    from .composition_benchmark import _budget, _Deadline, _DOWNSTREAM_STAGES, _check_orders
    from .composition_cohorts import predicates_pass
    from .composition_inventory import checked_snapshot
    from .composition_session import run_case
    from .electrical_baseline import checkout_revision
    from .electrical_candidate import sha

    manifest, inventory, frozen = _inputs()
    out = args.output.resolve()
    out.mkdir()
    previous = {r['id']: r for r in frozen['cases'] if r['lane'] == 'reviewed'}
    rows = []
    report = dict(scope='public reviewed diagnostic', baseline=_BASELINE, candidate=checkout_revision(),
                  pins=_PINS, eligible=[k for k, v in previous.items() if v['verified']],
                  inventory_as_of=inventory['as_of'], build_seconds=_BUILD_SECONDS, quality='fast', cases=rows)
    with checked_snapshot(args.catalog, args.retail, inventory):
        for case in manifest['cases']:
            root = out / case['id']
            root.mkdir()
            old = previous[case['id']]
            start = time.monotonic()
            try:
                with _budget(manifest['settings']['timeout_s']):
                    row = run_case(case, root, lane='reviewed')
                    _check_orders(row, inventory['orders'])
                    if not predicates_pass(case, row['witness']):
                        row.update(verified=False, passed=False, reason='frozen predicate failed')
            except _Deadline:
                row = dict(id=case['id'], verified=False, passed=False, outcome='timeout', boundary='budget')
            row.update(elapsed_s=round(time.monotonic() - start, 3), previous_outcome=old['outcome'],
                       downstream=dict.fromkeys(_DOWNSTREAM_STAGES, 'unattempted'), fulfilled=False,
                       approved_replay=_same_graph(old, row))
            (root / 'electrical.json').write_text(json.dumps(row, indent=2))
            rows.append(row)
        for row in rows:
            if not row['approved_replay']:
                continue
            root = out / row['id']
            try:
                state = json.loads((root / '.kicraft/state.json').read_bytes())
                contract = row['physical_contract'] = freeze_physical_contract(state, row['witness'])
                start = time.monotonic()
                row['build_rc'] = _launch(root)
                row['build_elapsed_s'] = round(time.monotonic() - start, 3)
                row['log_sha256'] = sha(root / 'native.log')
                _audit(root, row, contract)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                row['audit_error'] = str(exc)
            (root / 'physical.json').write_text(json.dumps(row, indent=2))
    fulfilled = sum(row['fulfilled'] for row in rows)
    report['conversion'] = {
        'fulfilled': fulfilled, 'approved_replays': sum(row['approved_replay'] for row in rows),
        'frozen_approved': len(report['eligible']), 'original_reviewed_cases': len(rows),
    }
    (out / 'results.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({r['id']: [r['outcome'], r.get('build_rc'), r['fulfilled']] for r in rows}))


if __name__ == '__main__':
    main()
