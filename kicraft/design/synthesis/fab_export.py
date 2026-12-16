"""Fab-output export: Gerbers + drill + placement (CPL) + BOM, zipped.

Wraps ``kicad-cli pcb export {gerbers,drill,pos}`` to turn a routed ``.kicad_pcb``
into a JLCPCB/OSHPark-ready package:

* Gerber X2 for the standard fab layer stack (copper, mask, silk, paste, edge),
* Excellon drill files (+ a drill map, PTH/NPTH separated),
* a CSV placement / CPL file,
* a BOM CSV derived from the BOM slot, and
* best-effort 3D outputs: a STEP model and a rendered PNG of the assembled
  board (``kicad-cli pcb export step`` / ``pcb render``; never fail the build),

all collected under ``<out_dir>/fab/`` and zipped to
``<out_dir>/<stem>_fab_<UTCdate>.zip``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kicraft.pcb_layers import declared_copper_layers, has_two_ounce_outer_stackup
from .models3d import collect_step_coverage

_KICAD_CLI = "kicad-cli"
# Standard 2-layer fab stack. KiCad-9 untranslated layer names.
_FAB_LAYERS = "F.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts"
# The non-copper half of a fab stack: every board plots the same mask/silk/paste/edge set.
_FAB_NON_COPPER_LAYERS = "F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts"


def fab_stack_layers(pcb_path: str) -> str:
    """The fab layer list for this board: every copper layer it declares, then the standard
    mask/silk/paste/edge set.

    Falls back to the two-layer stack when the layer block cannot be read, which keeps a
    malformed or unreadable board exporting what it did before rather than plotting nothing.
    """
    copper = declared_copper_layers(pcb_path)
    if not copper:
        return _FAB_LAYERS
    return ",".join([*copper, *_FAB_NON_COPPER_LAYERS.split(",")])


_LCSC_RE = re.compile(r"\bC\d{4,}\b")
# Chip R/C/L imperial size codes that LOOK like C-numbers when prefixed with
# 'C' in prose ("100nF X7R, package C0603") -- never LCSC pins. Real LCSC
# part numbers also never lead with 0, which excludes C0201/C0402/... and
# C01005 by shape alone; this set catches the nonzero-led sizes too.
_PACKAGE_SIZE_CODES = frozenset(
    {
        "1008",
        "1111",
        "1206",
        "1210",
        "1218",
        "1812",
        "1825",
        "2010",
        "2220",
        "2225",
        "2512",
        "2920",
    }
)


def extract_lcsc_pin(text: str) -> str | None:
    """The explicit LCSC C-number pinned in prose, or None.

    Used by BOM sourcing validation and to reject a conflicting exported
    selection. It is never used to select a catalog identity during export.
    Package-size tokens (C0603, C1206, ...) are excluded.
    """
    for m in _LCSC_RE.finditer(text or ""):
        digits = m.group(0)[1:]
        if digits.startswith("0"):
            continue
        if digits in _PACKAGE_SIZE_CODES:
            # Ambiguous token: C1812 is BOTH a chip size code and a real,
            # in-stock LCSC part (3.6pF C0G 0805). An explicit "LCSC" right
            # before the token disambiguates in favor of a pin
            # ("LCSC C1812"); bare prose ("package C1812") stays excluded
            # (2026-07-19 review §4.7).
            prefix = (text or "")[max(0, m.start() - 16) : m.start()].lower()
            if "lcsc" not in prefix:
                continue
        return m.group(0)
    return None


def _run(cmd: list[str], timeout: float | None = None) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd[:5])} ... failed (rc={r.returncode}): "
            f"{(r.stderr or r.stdout).strip()[:400]}"
        )


def _write_bom_csv(path: Path, parts: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref", "value", "footprint", "mpn", "lcsc", "sheet"])
        for p in parts:
            if p.get("assembly", True) is False:
                continue
            selected = p.get("lcsc") or ""
            pinned = extract_lcsc_pin(p.get("sourcing_note") or "")
            if selected and pinned and selected != pinned:
                raise ValueError(f"{p.get('ref', '')}: conflicting LCSC identities")
            w.writerow(
                [
                    p.get("ref", ""),
                    p.get("value", ""),
                    p.get("footprint", ""),
                    p.get("mpn") or "",
                    selected,
                    p.get("sheet", ""),
                ]
            )

def _write_accessories_csv(path: Path, parts: list[dict[str, Any]]) -> bool:
    """List hand-fitted purchases separately from the PCB assembly BOM and CPL."""
    rows = [
        (f"{part.get('ref', '')}:A{index}", part.get("ref", ""), item["quantity"],
         item["mpn"], item["lcsc"], item.get("datasheet") or "")
        for part in parts for index, item in enumerate(part.get("accessories", ()), 1)
    ]
    if not rows:
        return False
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["accessory_id", "owner_ref", "quantity", "mpn", "lcsc", "datasheet"])
        writer.writerows(rows)
    return True


def _write_operating_sheet(path: Path, state: Any, project_root: Path | None,
                           coverage: dict[str, Any]) -> None:
    """Render only owner-reviewed interface claims and committed wiring."""
    from .interface_facts import reviewed_interface_facts

    facts = reviewed_interface_facts(state, project_root=project_root)
    data = state.model_dump() if hasattr(state, "model_dump") else state
    intent = data.get("intent") or {}
    architecture = data.get("architecture") or {}
    bom = data.get("bom") or {}
    lines = [
        "Operating and interface information",
        "Design information only; operation and ratings have not been bench verified.",
        "",
        "Source requirements",
        str(intent.get("goal") or "No source goal recorded."),
    ]
    lines.extend(f"- {item}" for item in intent.get("constraints", []))
    lines.extend("- " + json.dumps(item, sort_keys=True) for item in intent.get("obligations", []))
    lines.extend(f"Assumption: {item}" for item in intent.get("assumptions", []))
    for name, topology in (architecture.get("topologies") or {}).items():
        lines.append(f"Topology {name}: {topology}")
    lines += ["", "Selected interface topology and instructions"]
    for fact in facts:
        lines.append(f"\n{fact['ref']} — {fact['title']} ({fact['kind']})")
        lines.extend(f"  {text}" for text in fact.get("lines", []))
        if fact["kind"] == "speaker" and "estimated_low_frequency_output_w" not in fact:
            lines.append("  Audio output estimate unavailable: source and signal chain not fully reviewed.")
        lines.extend(f"  {text}" for text in fact.get("notes", []))
        for pin in fact.get("pins", []):
            lines.append(f"  Pin {pin['pin']}: {pin['text']} — net {pin['net']}")
        source = fact.get("source") or {}
        lines.append("  Source: " + json.dumps(source, sort_keys=True))
    kinds = {fact["kind"] for fact in facts}
    if {"usb_programming", "boot", "reset"} <= kinds:
        lines += ["", "Programming sequence: supply the board from its specified power input; "
                  "hold BOOT, press and release RESET, then release BOOT. "
                  "Connect the programming/data USB port to the host. "
                  "Firmware and programming have not been demonstrated."]
    lines += ["", "Committed pin/net map (includes MCU GPIO endpoints)"]
    from .electrical_review import _pin_names
    pin_names = {part["ref"]: _pin_names(part["symbol"], project_root)
                 for part in bom.get("parts", []) if part.get("symbol")}
    for net in bom.get("connections", []):
        endpoints = ", ".join(
            f"{p['ref']}.{p['pin']}({pin_names.get(p['ref'], {}).get(str(p['pin']), 'unresolved')})"
            for p in net.get("endpoints", [])
        )
        lines.append(f"  {net.get('net_name', '')}: {endpoints}")
    for selection in architecture.get("recipe_selections", []):
        for allocation in selection.get("pin_allocations", []):
            lines.append(f"  {selection.get('instance', '')}: pin {allocation.get('pin', '')} "
                         f"({allocation.get('capability', '')}) — net {allocation.get('net', '')}")
    for pin in bom.get("no_connect_pins", []):
        lines.append(f"  {pin['ref']}.{pin['pin']}: no connect")
    lines += [
        "", "Unverified: panel model, scan and refresh compatibility; firmware; "
        "bench performance and power sequencing; radio performance; ESD/EMC and "
        "USB shield termination decision. CAD output is not hardware qualification.",
        "STEP model coverage is not geometry or render qualification.",
    ]
    missing = coverage.get("missing_refs")
    lines.append("Missing 3D model references: " +
                 (", ".join(missing) if missing else "none observed" if missing == [] else "unknown"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def _export_fab(
    pcb_path: str,
    out_dir: str,
    stem: str,
    *,
    bom_parts: list[dict[str, Any]] | None = None,
    fab_layers: str = _FAB_LAYERS,
    include_3d: bool = True,
    state: Any | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Export Gerbers/drill/CPL/BOM from a routed PCB and zip them.

    With ``include_3d`` (the default) also exports a STEP model
    (``<stem>.step``, models substituted from the footprints' WRL refs) and
    a rendered PNG of the assembled board (``board_3d.png``); both land in
    the zip. The 3D outputs are best-effort: the gerbers are the
    deliverable, so a STEP/render failure warns and continues.

    Returns {fab_dir, zip, files, bom_csv, step, board_3d_png}. Raises
    RuntimeError if any non-3D kicad-cli step fails.
    """
    pcb_path = str(pcb_path)
    pcb_sha256 = hashlib.sha256(Path(pcb_path).read_bytes()).hexdigest()
    out = Path(out_dir)
    fab = out / "fab"
    fab.mkdir(parents=True, exist_ok=True)
    heavy_copper = has_two_ounce_outer_stackup(pcb_path)
    if heavy_copper:
        from kicraft.autoplacer.fab_profile import fab_floors, require_two_ounce_project_rules
        from kicraft.autoplacer.routing_board import (
            require_copper_min_width, require_two_ounce_holes, run_kicad_cli_drc,
        )

        cfg = {"thermal_requirements": [{"outer_copper_oz": 2.0}]}
        require_two_ounce_project_rules(Path(pcb_path).with_suffix(".kicad_pro"), cfg)
        require_copper_min_width(pcb_path, fab_floors(cfg)["track_mm"])
        require_two_ounce_holes(pcb_path)
        drc = run_kicad_cli_drc(pcb_path)
        if (not drc.get("ran") or drc.get("timed_out") or drc.get("missing_cli")
                or drc.get("returncode") != 0 or not drc.get("report_text", "").strip()
                or drc.get("track_width", 0) or drc.get("clearance", 0)):
            raise RuntimeError(
                "2 oz fabrication requires fresh native width and clearance DRC: "
                f"track_width={drc.get('track_width')}, clearance={drc.get('clearance')}, "
                f"ran={drc.get('ran')}, returncode={drc.get('returncode')}"
            )


    # Gerbers (X2) for the standard fab stack.
    _run(
        [
            _KICAD_CLI,
            "pcb",
            "export",
            "gerbers",
            "-o",
            str(fab) + "/",
            "-l",
            fab_layers,
            pcb_path,
        ]
    )
    if heavy_copper:
        jobs = list(fab.glob("*.gbrjob"))
        if len(jobs) != 1:
            raise RuntimeError("2 oz board requires exactly one Gerber job manifest")
        job = json.loads(jobs[0].read_text(encoding="utf-8"))
        copper = {
            row.get("Name"): row.get("Thickness")
            for row in job.get("MaterialStackup", [])
            if row.get("Type") == "Copper"
        }
        if any(abs(float(copper.get(layer, 0)) - 0.07) > 1e-6
               for layer in ("F.Cu", "B.Cu")):
            raise RuntimeError(f"Gerber job does not declare 0.070 mm outer copper: {copper}")
        (fab / "fabrication_instructions.txt").write_text(
            "Fabricate with 2 oz (0.070 mm finished) copper on both outer layers.\n"
            "Minimum finished copper trace width and clearance: 0.170 mm.\n"
            "Minimum component plated-through-hole annular ring: 0.254 mm.\n"
            "Minimum hole-to-hole edge gap: 0.200 mm.\n"
            "Follow the supplied Gerber job stackup and drill files.\n"
            "Any via in an SMD land requires resin fill, copper capping and planarization; "
            "confirm the via-in-pad process with the fabricator and assembler.\n"
            "Copper spreading is a CAD design assumption, not a measured thermal rating.\n",
            encoding="utf-8",
        )
    # Excellon drill + map, PTH/NPTH separated.
    _run(
        [
            _KICAD_CLI,
            "pcb",
            "export",
            "drill",
            "-o",
            str(fab) + "/",
            "--format",
            "excellon",
            "--excellon-separate-th",
            "--generate-map",
            pcb_path,
        ]
    )
    # Placement / CPL (both sides, mm, CSV).
    _run(
        [
            _KICAD_CLI,
            "pcb",
            "export",
            "pos",
            "-o",
            str(fab / f"{stem}-pos.csv"),
            "--format",
            "csv",
            "--units",
            "mm",
            pcb_path,
        ]
    )

    bom_csv: Path | None = None
    if bom_parts:
        bom_csv = fab / "bom.csv"
        _write_bom_csv(bom_csv, bom_parts)
    accessories_csv: Path | None = None
    if bom_parts and _write_accessories_csv(fab / "accessories.csv", bom_parts):
        accessories_csv = fab / "accessories.csv"

    step_path: Path | None = None
    render_path: Path | None = None
    if include_3d:
        step_candidate = fab / f"{stem}.step"
        try:
            _run(
                [
                    _KICAD_CLI,
                    "pcb",
                    "export",
                    "step",
                    "--subst-models",
                    "--force",
                    "-o",
                    str(step_candidate),
                    pcb_path,
                ],
                timeout=300,
            )
            step_path = step_candidate
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            step_candidate.unlink(missing_ok=True)
            print(f"fab: STEP export failed, continuing without: {exc}", file=sys.stderr)

        render_candidate = fab / "board_3d.png"
        # Never let a failed re-render resurrect a stale image into the zip.
        render_candidate.unlink(missing_ok=True)
        render_cmd = [
            _KICAD_CLI,
            "pcb",
            "render",
            "-o",
            str(render_candidate),
            "--quality",
            "basic",
            "--background",
            "opaque",
            "--rotate",
            "-30,0,30",
            "--zoom",
            "0.9",
            "-w",
            "1600",
            "-h",
            "1200",
            pcb_path,
        ]
        try:
            try:
                _run(render_cmd, timeout=300)
            except (RuntimeError, subprocess.TimeoutExpired):
                render_candidate.unlink(missing_ok=True)
                # Headless boxes have no GL context; xvfb-run provides one.
                if not shutil.which("xvfb-run"):
                    raise
                _run(["xvfb-run", "-a", *render_cmd], timeout=300)
            render_path = render_candidate
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            render_candidate.unlink(missing_ok=True)
            print(f"fab: 3D render failed, continuing without: {exc}", file=sys.stderr)

    step_coverage = {"status": "unknown", "observed_refs": None, "missing_refs": None}
    assembly_refs = [
        str(part["ref"]) for part in (bom_parts or [])
        if part.get("assembly", True) and part.get("ref")
    ]
    if step_path is not None and assembly_refs:
        step_coverage = collect_step_coverage(step_path, assembly_refs)
    if include_3d:
        (fab / "step_model_coverage.json").write_text(
            json.dumps({
                "schema_version": 1,
                "step": step_path.name if step_path else None,
                "scope": "Top-level STEP assembly references; not geometry or render qualification.",
                **step_coverage,
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if state is not None:
        _write_operating_sheet(fab / "operating_interfaces.txt", state, project_root, step_coverage)


    ts = datetime.now(timezone.utc).strftime("%Y%m%d")
    zip_path = out / f"{stem}_fab_{ts}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(fab.iterdir()):
            if f.is_file():
                zf.write(f, f.name)

    files = [f.name for f in sorted(fab.iterdir()) if f.is_file()]
    if hashlib.sha256(Path(pcb_path).read_bytes()).hexdigest() != pcb_sha256:
        raise RuntimeError("PCB changed during fabrication export; package is not certified")
    receipt = {
        "schema_version": 1,
        "board": Path(pcb_path).name,
        "board_sha256": pcb_sha256,
        "archive": zip_path.name,
        "archive_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        "layers": fab_layers.split(","),
        "files": {
            name: hashlib.sha256((fab / name).read_bytes()).hexdigest()
            for name in files
        },
    }
    receipt_path = zip_path.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "fab_dir": str(fab),
        "zip": str(zip_path),
        "archive_sha256": receipt["archive_sha256"],
        "files": files,
        "bom_csv": str(bom_csv) if bom_csv else None,
        "accessories_csv": str(accessories_csv) if accessories_csv else None,
        "step": str(step_path) if step_path else None,
        "board_3d_png": str(render_path) if render_path else None,
        "step_model_coverage": step_coverage,
    }


def export_fab(
    pcb_path: str,
    out_dir: str,
    stem: str,
    *,
    bom_parts: list[dict[str, Any]] | None = None,
    fab_layers: str | None = None,
    include_3d: bool = True,
    state: Any | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Publish a fresh package; never certify stale files from an earlier export.

    ``fab_layers`` defaults to the stack the board file itself declares, so a four-layer
    board plots four copper gerbers without the caller having to say so.
    """
    architecture = ((state or {}).get("architecture") if isinstance(state, dict)
                    else getattr(state, "architecture", None))
    bench_scope = (architecture.get("bench_power_contract") if isinstance(architecture, dict)
                   else getattr(architecture, "bench_power_contract", None))
    if bench_scope is not None:
        raise ValueError("the bounded bench power circuit is engineering-review only")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fab-export-", dir=out) as temporary:
        staging = Path(temporary)
        result = _export_fab(
            pcb_path, str(staging), stem, bom_parts=bom_parts,
            fab_layers=fab_layers or fab_stack_layers(pcb_path), include_3d=include_3d,
            state=state, project_root=project_root,
        )
        # This is generated output, not an input tree. Replace it only after all
        # required exports succeeded, so old drills/images cannot reappear.
        if (out / "fab").exists():
            shutil.rmtree(out / "fab")
        (staging / "fab").replace(out / "fab")
        for source in sorted(staging.iterdir()):
            if source.is_file():
                source.replace(out / source.relative_to(staging))
        for key in ("fab_dir", "zip", "bom_csv", "accessories_csv", "step", "board_3d_png"):
            if result[key] is not None:
                result[key] = str(out / Path(result[key]).relative_to(staging))
        return result
