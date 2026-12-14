"""Native, read-only release checks for a standalone circuit PCB."""
from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from kicraft.design.models import BomPart
from kicraft.server.circuit_catalog import Circuit, reference_bom

_SEVERITIES = {"error", "warning", "exclusion"}
_BLOCKING_TYPES = {
    "shorting_items", "tracks_crossing", "track_dangling", "via_dangling",
    "holes_co_located", "hole_to_hole", "isolated_copper",
    "silk_edge_clearance", "silk_over_copper", "silk_overlap", "text_height", "text_thickness",
}


def _load_board(pcbnew, pcb: Path):
    board = pcbnew.LoadBoard(str(pcb))
    if board is None:
        raise ValueError(f"pcbnew could not load {pcb.name}")
    return board


def _pad_set(footprint) -> Counter:
    # Pad dimensions alone miss an unmateable row pitch or swapped contacts.
    # Compare in footprint coordinates, independent of board side and rotation.
    result = Counter()
    y_sign = -1 if footprint.IsFlipped() else 1
    for p in footprint.Pads():
        pos = p.GetFPRelativePosition()
        size, drill = p.GetSize(), p.GetDrillSize()
        result[(p.GetNumber(), p.GetAttribute(), p.GetShape(), size.x, size.y,
                drill.x, drill.y, round(pos.x / 1000), y_sign * round(pos.y / 1000))] += 1
    return result


def _check_inventory(board, parts: dict[str, BomPart], expected: dict[tuple[str, str], str],
                     pad_sets: dict[str, Counter]) -> None:
    refs, pads = set(), set()
    errors = []
    for fp in board.GetFootprints():
        ref = fp.GetReferenceAsString()
        if ref in refs:
            errors.append(f"duplicate footprint {ref}")
        refs.add(ref)
        part = parts.get(ref)
        if part is None:
            errors.append(f"unexpected footprint {ref}")
            continue
        value = fp.GetValue()
        if value != part.value:
            errors.append(f"{ref}: value {value!r}, expected {part.value!r}")
        library, item = part.footprint.split(":", 1)
        fpid = fp.GetFPID()
        nickname = str(fpid.GetLibNickname())
        name = str(fpid.GetLibItemName())
        if name != item or (nickname and nickname != library):
            actual = f"{nickname}:{name}" if nickname else name
            errors.append(f"{ref}: footprint {actual!r}, expected {part.footprint!r}")
        if _pad_set(fp) != pad_sets[part.footprint]:
            errors.append(f"{ref}: pad inventory differs from {part.footprint}")
        for pad in fp.Pads():
            number = pad.GetNumber()
            key = ref, number
            pads.add(key)
            want = expected.get(key, "")
            got = pad.GetNetname()
            label = f"{ref}.{number or '<unnumbered>'}"
            # Check every occurrence, including split or repeated pad numbers.
            if got != want or bool(pad.GetNetCode()) != bool(want):
                errors.append(f"{label}: net {got or '(none)'!r}, expected {want or '(none)'!r}")
            elif want and not pad.IsOnCopperLayer():
                errors.append(f"{label}: net {want!r} has no copper pad")
    errors.extend(f"missing footprint {ref}" for ref in sorted(parts.keys() - refs))
    errors.extend(f"missing pad {ref}.{pin}" for ref, pin in sorted(expected.keys() - pads))
    if errors:
        raise ValueError("PCB differs from the reference BOM: " + "; ".join(errors))


def _check_drc(pcb: Path, board, phase: str) -> None:
    report = pcb.parent / f"{phase}-drc.json"
    completed = subprocess.run(
        ["kicad-cli", "pcb", "drc", "--format", "json", "--severity-all",
         "--all-track-errors", "--output", str(report), pcb.name],
        cwd=pcb.parent, capture_output=True, text=True, timeout=60,
    )
    if completed.returncode or not report.is_file():
        detail = (completed.stderr.strip() or completed.stdout.strip())[-1000:]
        raise ValueError(f"{phase} native DRC did not complete (exit {completed.returncode}): {detail}")
    evidence = json.loads(report.read_text(encoding="utf-8"))
    if (not isinstance(evidence, dict)
            or evidence.get("source") != pcb.name
            or not str(evidence.get("kicad_version", "")).startswith("9.")
            or not isinstance(evidence.get("included_severities"), list)
            or sorted(evidence["included_severities"]) != sorted(_SEVERITIES)
            or not isinstance(evidence.get("violations"), list)
            or not isinstance(evidence.get("unconnected_items"), list)):
        raise ValueError(f"{phase} native KiCad 9 DRC report is incomplete")
    blocking = []
    for row in evidence["violations"]:
        if (not isinstance(row, dict) or row.get("severity") not in _SEVERITIES
                or not isinstance(row.get("type"), str)):
            raise ValueError(f"{phase} native DRC report has a malformed violation")
        if row["severity"] != "warning" or row["type"] in _BLOCKING_TYPES:
            blocking.append(row)
    opens = evidence["unconnected_items"]
    # The native ratsnest measures continuity through actual pad/trace/zone
    # copper, including repetitions of a numbered pad. A single external pad
    # doesn't create a ratsnest edge and needs no dangling witness trace.
    native_opens = board.GetConnectivity().GetUnconnectedCount(False)
    if opens or native_opens or blocking:
        counts = Counter((r["type"], r["severity"]) for r in blocking)
        rules = ", ".join(f"{rule} ({severity}): {n}" for (rule, severity), n in sorted(counts.items()))
        details = []
        for row in (opens + blocking)[:8]:
            if not isinstance(row, dict):
                raise ValueError(f"{phase} native DRC report has a malformed finding")
            items = ", ".join(item["description"] for item in row.get("items", [])[:3])
            details.append(row["description"] + (f" [{items}]" if items else ""))
        raise ValueError(
            f"{phase} native DRC failed: {len(opens)} unconnected items "
            f"({native_opens} in pcbnew), {len(blocking)} blocking violations"
            + (f" ({rules})" if rules else "")
            + ("; " + "; ".join(details) if details else "")
        )


def _check_copper(pcb: Path, board, physical_cfg: dict) -> None:
    if specs := physical_cfg.get("local_bypasses"):
        from kicraft.autoplacer.hardware.local_contract import audit_local_copper

        if errors := audit_local_copper(board, specs):
            raise ValueError("local copper: " + "; ".join(errors))
    if thermal := physical_cfg.get("thermal_requirements"):
        from kicraft.autoplacer.brain.gnd_pour import audit_thermal_ground

        receipt = audit_thermal_ground(str(pcb), thermal, physical_cfg.get("gnd_zone_net", "GND"))
        if not receipt["pads"]:
            raise ValueError("thermal ground audit did not prove any required pad")


def _check_physical(pcb: Path, physical_cfg: dict) -> None:
    from kicraft.autoplacer.brain.connector_edge_gap import connector_edge_gaps, stranded
    from kicraft.autoplacer.config import DEFAULT_CONFIG
    from kicraft.autoplacer.brain.placement_solver import local_contract_violations
    from kicraft.autoplacer.hardware.adapter import KiCadAdapter
    from kicraft.autoplacer.fab_profile import fab_floors, require_two_ounce_project_rules, requires_two_ounce
    from kicraft.autoplacer.routing_board import require_copper_min_width, require_two_ounce_holes
    from kicraft.design.cli_app import _verify_routed_board
    from kicraft.pcb_layers import has_two_ounce_outer_stackup

    if specs := physical_cfg.get("local_bypasses"):
        state = KiCadAdapter(str(pcb), physical_cfg).load()
        if placement := local_contract_violations(state, specs):
            raise ValueError("; ".join(placement))
    zones = physical_cfg.get("component_zones", physical_cfg.get("zones"))
    if zones:
        # Use the canonical zones directly, never compose-time demotions.
        gaps = connector_edge_gaps(str(pcb), zones, inboard_tol_mm=float(
            DEFAULT_CONFIG.get("connector_edge_inboard_tol_mm", 1.0)))
        if failures := stranded(gaps):
            raise ValueError("connector edge gap: " + ", ".join(
                f"{g.ref}@{g.gap_mm:.2f} mm ({g.edge})" for g in failures
            ))
    required = physical_cfg.get("required_same_edge_connectors")
    if required is not None:
        pcb.with_name("reference_autoplacer.json").write_text(json.dumps({
            "component_zones": zones,
            "required_same_edge_connectors": required,
        }), encoding="utf-8")
    gate = _verify_routed_board(pcb, physical_config=physical_cfg)
    if gate["physical_ok"] is not True or gate["reasons"]:
        raise ValueError("routed physical gate: " + "; ".join(gate["reasons"] or [
            f"{gate['shorts']} shorts, {gate['unconnected']} opens, {gate['keepout']} keepout violations"
        ]))

    heavy = has_two_ounce_outer_stackup(pcb)
    if requires_two_ounce(physical_cfg) and not heavy:
        raise ValueError("required 2 oz outer copper stackup is absent")
    if heavy:
        fab = {"thermal_requirements": [{"outer_copper_oz": 2.0}]}
        require_two_ounce_project_rules(pcb.with_suffix(".kicad_pro"), fab)
        require_copper_min_width(pcb, fab_floors(fab)["track_mm"])
        require_two_ounce_holes(pcb)


def validate(circuit: Circuit, directory: Path, physical_cfg: dict) -> dict:
    """Prove native connectivity, DRC and physical contracts without changing the bundle."""
    try:
        import pcbnew
        from kicraft.design.synthesis.footprint_library import load_footprint

        if not pcbnew.Version().startswith("9."):
            raise ValueError(f"pcbnew 9 is required, found {pcbnew.Version()}")
        bom = reference_bom(circuit.expansion)
        parts = {p.ref: p for p in bom.parts}
        pad_sets = {}
        for identifier in {p.footprint for p in bom.parts}:
            footprint, _ = load_footprint(pcbnew, *identifier.split(":", 1), project_root=directory)
            pad_sets[identifier] = _pad_set(footprint)
        expected = {(e.ref, e.pin): c.net_name for c in bom.connections for e in c.endpoints}
        expected.update(((e.ref, e.pin), "") for e in bom.no_connect_pins)
        with TemporaryDirectory(prefix="kicraft-circuit-pcb-") as staging:
            # The physical gate emits sidecars. Run every proof on a private,
            # byte-identical copy beside its released rules (no solver artifacts).
            root = Path(staging)
            pcb = root / "reference.kicad_pcb"
            pro = pcb.with_suffix(".kicad_pro")
            for path in (pcb, pro):
                shutil.copyfile(directory / path.name, path)
            settings = json.loads(pro.read_text(encoding="utf-8"))
            rules = settings["board"]["design_settings"]["rules"]
            classes = settings["net_settings"]["classes"]
            if not isinstance(rules, dict) or not rules or not isinstance(classes, list) or not classes:
                raise ValueError("reference.kicad_pro does not contain native board rules and net classes")

            board = _load_board(pcbnew, pcb)
            _check_inventory(board, parts, expected, pad_sets)
            bounds = board.GetBoardEdgesBoundingBox()
            width_mm = pcbnew.ToMM(bounds.GetWidth())
            height_mm = pcbnew.ToMM(bounds.GetHeight())
            copper_layers = board.GetCopperLayerCount()
            if width_mm <= 0 or height_mm <= 0:
                raise ValueError(f"invalid Edge.Cuts dimensions: {width_mm:g} × {height_mm:g} mm")
            if copper_layers < 2:
                raise ValueError(f"invalid native copper layer count: {copper_layers}")

            _check_drc(pcb, board, "saved")
            _check_physical(pcb, physical_cfg)
            _check_copper(pcb, board, physical_cfg)
            zones = board.Zones()
            if zones:
                for zone in zones:
                    if not zone.GetIsRuleArea():
                        zone.UnFill()
                if not pcbnew.ZONE_FILLER(board).Fill(zones) or not pcbnew.SaveBoard(str(pcb), board):
                    raise ValueError("could not refill and save an independent native zone copy")
                board = _load_board(pcbnew, pcb)
                _check_inventory(board, parts, expected, pad_sets)
                _check_drc(pcb, board, "refilled")
                _check_physical(pcb, physical_cfg)
                _check_copper(pcb, board, physical_cfg)
            return {"width_mm": width_mm, "height_mm": height_mm, "copper_layers": copper_layers}
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        raise ValueError(f"{circuit.recipe}: PCB release gate: {exc}") from exc
