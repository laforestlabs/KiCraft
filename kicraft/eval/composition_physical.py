"""Phase F public replay. No private input, model, stock refresh or fabrication dispatch."""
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


def _mouth(box, position, angle, others):
    # Reviewed front-side WJ126V 2P wire entry is at local (-3.80, 0) mm.
    # Use the mouth, not the nearest point of an arbitrary footprint box.
    left, top, right, bottom = box
    x, y = position
    edge, gap, corridor = {
        0: ('left', x - 3.8 - left, (left - 3, y - 5, x - 3.8, y + 5)),
        90: ('bottom', bottom - y - 3.8, (x - 5, y + 3.8, x + 5, bottom + 3)),
        180: ('right', right - x - 3.8, (x + 3.8, y - 5, right + 3, y + 5)),
        270: ('top', y - 3.8 - top, (x - 5, top - 3, x + 5, y - 3.8)),
    }[angle % 360]
    from .geometry_artifact_evidence import _EDGE_TOUCH_TOL_MM, _rect_hits

    clear = not any(_rect_hits(other, corridor) for other in others)
    return dict(edge=edge, gap_mm=round(gap, 4), clear=clear, ok=clear and abs(gap) <= _EDGE_TOUCH_TOL_MM)


def _inspect(board_path, witness):
    import pcbnew
    from .geometry_artifact_evidence import _box, _closed_outline_geometry

    board = pcbnew.LoadBoard(str(board_path))
    geometry = _closed_outline_geometry(board)
    if not geometry:
        raise ValueError('unverified outline')
    box, vertices = geometry
    if {(p.x, p.y) for p in vertices} != {(x, y) for x in box[::2] for y in box[1::2]}:
        raise ValueError('wire approach qualified only for rectangular outlines')
    devices = witness['devices']
    expected = {devices['inlet'], *devices['delivery']}
    footprints = list(board.GetFootprints())
    if len(footprints) != len(expected) or {fp.GetReferenceAsString() for fp in footprints} != expected:
        raise ValueError('unexpected delivered footprint population')
    nets = {'1': witness['rails']['input'][0], '2': witness['rails']['ground']}
    observations = {}
    for fp in footprints:
        ref = fp.GetReferenceAsString()
        if fp.IsFlipped() or str(fp.GetFPID().GetLibItemName()) != 'CONN-TH_WJ126V-5.0-2P':
            raise ValueError(f'{ref}: unqualified terminal or mounting side')
        pads = list(fp.Pads())
        actual = {str(p.GetNumber()): str(p.GetNetname()) for p in pads}
        mapped = (len(pads) == 2 and actual == nets and all(p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for p in pads))
        pos = fp.GetPosition()
        others = [_box(other, include_text=False) for other in footprints if other is not fp]
        access = _mouth(box, (pcbnew.ToMM(pos.x), pcbnew.ToMM(pos.y)), fp.GetOrientationDegrees(), others)
        observations[ref] = dict(pads=actual, mapped=mapped, access=access)
    return dict(bounds_mm=box, terminals=observations,
                ok=all(o['mapped'] and o['access']['ok'] for o in observations.values()))


def _audit(root, row):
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
    if gate.get('board_sha256') != row['board_sha256'] or gate.get('physical_ok') is not True:
        return
    stages.update(placement='pass', routing='pass', promotion='pass')
    errors = _certify_drc(root, facts, artifacts, timeout_s=30)
    stages['drc'] = 'fail' if errors else 'pass'
    row['drc'] = facts.get('drc_certification')
    if row['build_rc'] == 0 and gate.get('ok') is True and gate.get('fab_acceptable') is True:
        export_errors = _certify_fabrication_archives(root, facts, artifacts)
        errors.extend(export_errors)
        row['archive'] = facts.get('fabrication_archive_certification')
        stages['export'] = 'fail' if export_errors else 'pass'
    row['audit_errors'] = errors
    row['inspection'] = _inspect(board, row['witness'])
    row['fulfilled'] = row['inspection']['ok'] and all(stages[key] == 'pass' for key in (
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
            start = time.monotonic()
            row['build_rc'] = _launch(root)
            row['build_elapsed_s'] = round(time.monotonic() - start, 3)
            row['log_sha256'] = sha(root / 'native.log')
            try:
                _audit(root, row)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                row['audit_error'] = str(exc)
            (root / 'physical.json').write_text(json.dumps(row, indent=2))
    (out / 'results.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({r['id']: [r['outcome'], r.get('build_rc'), r['fulfilled']] for r in rows}))


if __name__ == '__main__':
    main()
