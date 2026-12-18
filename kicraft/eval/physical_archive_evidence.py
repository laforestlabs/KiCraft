"""Compare fabrication geometry to a fresh KiCad plot of the audited board."""
from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


# Normalize only the generated timestamps, not units, offsets, tool tables,
# apertures, position records, layer functions or material stackup.
_PLOT_DATES = re.compile(
    rb'(?m)^(?:%TF\.CreationDate,[^\r\n]+\*%|G04 Created by KiCad \(PCBNEW [^\r\n]+\) date '
    rb'[0-9T :+\-]+\*|; DRILL file \{KiCad [^\r\n]+\} date [0-9T :+\-]+|'
    rb'; #@! TF\.CreationDate,[^\r\n]+)\r?\n'
)
_TOOLING = re.compile(r'(?:\.(?:gbrjob|gbr|g[bt][olsp]|gm?\d+|drl|xln)|-pos\.csv)$', re.IGNORECASE)


def _digest(path):
    with path.open('rb') as stream:
        return 'sha256:' + file_digest(stream, 'sha256').hexdigest()


def _plot_content(name, content):
    if name.endswith('.gbrjob'):
        result = json.loads(content)
        result['Header'].pop('CreationDate', None)
        return result
    return _PLOT_DATES.sub(b'', content)


def certify_archive_geometry(root, board, certification, *, timeout_s=15):
    """Replot without the archive exporter or using the archive to select layers.

    Requires comparable KiCad plot output; mismatched tool versions/options are
    not accepted as equivalent. Existing receipt/structure checks run first.
    """
    from kicraft.design.synthesis.fab_export import fab_stack_layers

    evidence = dict(board_sha256=certification['board_sha256'], archives=[], status='unverified')
    try:
        if _digest(board) != certification['board_sha256'] or not certification['archives']:
            raise ValueError('native board or certified archives unavailable for replot')
        with TemporaryDirectory(prefix='kicraft-geometry-plot-') as tmp:
            plot_dir = Path(tmp)
            cpl = f'{board.stem}-pos.csv'
            for args in (
                ['gerbers', '-o', tmp + '/', '-l', fab_stack_layers(str(board))],
                ['drill', '-o', tmp + '/', '--format', 'excellon', '--excellon-separate-th'],
                ['pos', '-o', str(plot_dir / cpl), '--format', 'csv', '--units', 'mm'],
            ):
                run = subprocess.run(['kicad-cli', 'pcb', 'export', *args, str(board)],
                                     capture_output=True, text=True, timeout=timeout_s)
                if run.returncode:
                    raise ValueError(f'fresh {args[0]} failed (rc {run.returncode}): {run.stderr.strip()}')
            job_name = f'{board.stem}-job.gbrjob'
            job = _plot_content(job_name, (plot_dir / job_name).read_bytes())
            gerbers = {row['Path'] for row in job['FilesAttributes']}
            drills = {path.name for path in plot_dir.glob('*.drl')}
            if not gerbers or not drills:
                raise ValueError('fresh plot lacks Gerbers or drill output')
            expected = {name: _plot_content(name, (plot_dir / name).read_bytes())
                        for name in sorted(gerbers | drills | {job_name, cpl})}
            for receipt in certification['archives']:
                path = root / receipt['path']
                if _digest(path) != receipt['sha256']:
                    raise ValueError(f'{receipt["path"]}: archive changed after structural certification')
                with ZipFile(path) as zipped:
                    names = [info.filename for info in zipped.infolist() if not info.is_dir()]
                    if len(set(map(str.casefold, names))) != len(names):
                        raise ValueError(f'{receipt["path"]}: ambiguous duplicate archive members')
                    # An extra manufacturing file can be just as ambiguous as a
                    # missing one. Drill maps and other reports are not tooling.
                    actual_outputs = {name for name in names if name in expected or _TOOLING.search(name)}
                    missing = sorted(expected.keys() - actual_outputs)
                    extra = sorted(actual_outputs - expected.keys())
                    changed = [name for name in expected if name in actual_outputs
                               and _plot_content(name, zipped.read(name)) != expected[name]]
                    evidence['archives'].append(dict(path=receipt['path'], sha256=receipt['sha256'],
                                                     compared=len(expected), missing=missing,
                                                     extra=extra, changed=changed))
        if _digest(board) != certification['board_sha256']:
            raise ValueError('native board changed during archive replot')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile, subprocess.TimeoutExpired) as exc:
        evidence['error'] = str(exc)
        return evidence
    evidence['status'] = 'fail' if any(
        row['missing'] or row['changed'] or row['extra'] for row in evidence['archives']
    ) else 'pass'
    return evidence
