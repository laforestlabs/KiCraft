"""Build or recheck standalone recipe references, never using customer projects."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from kicraft.server.circuit_catalog import (
    BOARD, MANIFEST, RULES, Circuit, circuit_catalog, file_hashes, get_circuit,
    power_nets, project_files, reference_bom, validate_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
BRIDGES = {'ch340c-usb-uart@2', 'cp2102n-usb-uart@2'}


def seed(circuit: Circuit, directory: Path, fill: float | None = None) -> dict:
    from kicraft.autoplacer.fab_profile import requires_two_ounce, require_two_ounce_project_rules
    from kicraft.design.models import Architecture, Sheet
    from kicraft.design.synthesis.autoplacer import usb_routing_contracts, write_autoplacer_json
    from kicraft.design.synthesis.kicad_pcb_stub import write_empty_pcb
    from kicraft.design.synthesis.kicad_pro import write_kicad_pro
    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE, set_two_ounce_outer_stackup

    arch = Architecture(sheets=[Sheet(name='BLOCK', stem='BLOCK', function=circuit.title)],
                        recipe_selections=[circuit.expansion.selection],
                        power_nets=sorted(power_nets(circuit)), inter_sheet_nets=[])
    bom = reference_bom(circuit.expansion)
    contracts = ()
    if circuit.recipe in BRIDGES:
        contracts = usb_routing_contracts(arch, bom)
        if not contracts:
            raise ValueError('missing bridge routing contract')
    profile = USB_FOUR_LAYER_PROFILE if contracts else None
    path = write_autoplacer_json(directory, 'reference', arch, bom, usb_contracts=contracts,
                                 usb_stack_profile=profile)
    cfg = json.loads(path.read_text())
    if fill is not None:
        cfg['leaf_canvas_fill_target'] = fill
        path.write_text(json.dumps(cfg, indent=2))
    pro = write_kicad_pro(directory, 'reference', arch, set(cfg['power_nets']), fab_config=cfg)
    board = write_empty_pcb(directory, 'reference', bom, copper_layers=4 if contracts else 2,
                            usb_stack_profile=profile, project_root=directory)
    if requires_two_ounce(cfg):
        set_two_ounce_outer_stackup(board)
        require_two_ounce_project_rules(pro, cfg)
    if contracts:
        from kicraft.design.cli_app import _configure_usb_geometry_mode
        cfg = _configure_usb_geometry_mode(directory, 'reference', cfg, engineering_review=True)
    return cfg


def verify(circuit: Circuit, bundle: Path, directory: Path, cfg: dict) -> None:
    from scripts import circuit_board_gate, circuit_schematic

    assets = validate_bundle(circuit, bundle)
    if (bundle / RULES).read_bytes() != (directory / RULES).read_bytes():
        raise ValueError('project rules differ from canonical rules')
    for name in project_files(circuit) - {RULES}:
        shutil.copyfile(bundle / name, directory / name)
    circuit_schematic.validate(circuit, directory)
    facts = circuit_board_gate.validate(circuit, directory, cfg)
    if any(getattr(assets, k) != facts[k] for k in ('width_mm', 'height_mm', 'copper_layers')):
        raise ValueError('board facts differ from manifest')


def publish(circuit: Circuit, directory: Path, target: Path, facts: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent.parent) as tmp:
        staging = Path(tmp) / circuit.recipe
        staging.mkdir()
        for name in project_files(circuit):
            src = directory / name
            if any(token in src.read_bytes() for token in (b'/home/', b'/tmp/', b'/root/', b'/usr/share/')):
                raise ValueError(f'absolute path in {name}')
            shutil.copyfile(src, staging / name)
        manifest = dict(recipe=circuit.recipe, example_sha256=circuit.fingerprint,
                        files=file_hashes(circuit, staging), **facts)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        validate_bundle(circuit, staging)
        if target.exists():
            raise ValueError(f'destination already exists: {target}; use a fresh staging directory')
        staging.rename(target)


def finish_labels(path: Path) -> None:
    """Keep off-board fabrication fields out of the outline-fitted viewer."""
    import pcbnew

    native = pcbnew.LoadBoard(str(path))
    outline = native.GetBoardEdgesBoundingBox()
    changed = False
    for fp in native.GetFootprints():
        for field in (fp.Reference(), fp.Value()):
            if (field.IsVisible() and field.GetLayer() in (pcbnew.F_Fab, pcbnew.B_Fab)
                    and not outline.Contains(field.GetBoundingBox())):
                field.SetVisible(False)
                changed = True
    if changed and not pcbnew.SaveBoard(str(path), native):
        raise ValueError('could not save board label visibility')


def attempt(circuit: Circuit, target: Path, board: Path | None, check: bool, number: int) -> None:
    from scripts import circuit_board_gate, circuit_schematic
    from kicraft.leaf_library.qualification import _dependencies

    directory = Path.cwd()
    _dependencies(circuit.expansion.parts, directory)
    cfg = seed(circuit, directory, (None, 0.22, 0.17)[number])
    if check or (target.exists() and board is None):
        verify(circuit, target, directory, cfg)
        return
    rules = (directory / RULES).read_bytes()
    circuit_schematic.emit(circuit, directory)
    circuit_schematic.validate(circuit, directory)

    def gate(path: Path) -> dict:
        if (path / RULES).read_bytes() != rules:
            raise ValueError('project rules changed during solve')
        if board is None:
            finish_labels(path / BOARD)
        return circuit_board_gate.validate(circuit, path, cfg)

    if board is not None:
        shutil.copyfile(board, directory / BOARD)
        facts = gate(directory)
    else:
        from scripts.circuit_route import route
        facts = route(directory, number, 6 if number else 3, gate)
    publish(circuit, directory, target, facts)


def preflight() -> None:
    import pcbnew
    from kicraft.autoplacer.kicad_routing_tools import preflight_kicad_routing_tools, _require_krt_strict_coupled
    if not pcbnew.GetBuildVersion().startswith('9.') or not subprocess.check_output(
            ['kicad-cli', 'version'], text=True).startswith('9.'):
        raise ValueError('KiCad 9 CLI and pcbnew required')
    _require_krt_strict_coupled(preflight_kicad_routing_tools(), 30, bounded_launches=True, front_only=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recipe', action='append')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--board', type=Path)
    parser.add_argument('--attempt', type=int, choices=range(3), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.board and (args.check or len(args.recipe or []) != 1):
        parser.error('--board requires one --recipe and cannot be combined with --check')
    ids = list(dict.fromkeys(args.recipe or [c.recipe for c in circuit_catalog()]))
    for recipe in ids:
        if not get_circuit(recipe):
            parser.error(f'unknown production recipe: {recipe}')
    output = args.output.absolute()
    if output.is_symlink():
        parser.error('output must not be a symlink')
    if not args.check:
        output.parent.mkdir(parents=True, exist_ok=True)
    if args.attempt is not None:
        recipe, = ids
        attempt(get_circuit(recipe), output / recipe, args.board, args.check, args.attempt)
        return 0
    preflight()
    failed = []
    for recipe in ids:
        target = output / recipe
        if target.is_symlink() or (args.check and not target.is_dir()):
            print(f'{recipe}: missing or linked reference directory', file=sys.stderr)
            failed.append(recipe)
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), '--output', str(output), '--recipe', recipe]
        if args.check:
            cmd.append('--check')
        if args.board:
            cmd.extend(['--board', str(args.board.absolute())])
        tries = 1 if args.check or args.board or target.exists() else 3
        for number in range(tries):
            print(f'{recipe}: attempt {number}', flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                (home / 'leaves').mkdir()
                work = home / 'project'
                work.mkdir()
                env = dict(os.environ, HOME=tmp, KICRAFT_LEAF_LIB=str(home / 'leaves'),
                           PYTHONPATH=os.pathsep.join([str(ROOT), '/usr/lib/python3/dist-packages']),
                           XDG_CACHE_HOME=str(home / 'cache'), XDG_CONFIG_HOME=str(home / 'config'))
                env.pop('KICRAFT_EXTRA_PARTS_DIRS', None)
                result = subprocess.run([*cmd, '--attempt', str(number)], env=env, cwd=work)
                if result.returncode:
                    diagnostic = Path(tempfile.mkdtemp(prefix=f'{recipe}-{number}-', dir=None if args.check else output.parent))
                    print(f'{recipe}: diagnostics at {diagnostic}', flush=True)
                    for item in work.rglob('*'):
                        if item.is_file() and item.suffix in {'.log', '.kicad_pcb', '.json', '.kicad_pro'}:
                            dest = diagnostic / item.relative_to(work)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(item, dest)
            if result.returncode == 0:
                print(f'{recipe}: verified', flush=True)
                break
        else:
            failed.append(recipe)
    extra = {p.name for p in output.iterdir()} - set(ids) if not args.recipe and output.is_dir() else set()
    print(f'{len(ids)-len(failed)}/{len(ids)} verified; failed: {failed}; unexpected: {sorted(extra)}')
    return int(bool(failed or extra))


if __name__ == '__main__':
    sys.exit(main())
