"""Stamp a parent composition onto a pcbnew board (subprocess) + pre-route DRC.

Split out of ``compose_subcircuits.py`` (Lever 2.5); re-exported there.
"""

from __future__ import annotations

import shutil
import sys
from typing import TYPE_CHECKING, Any

from kicraft.cli._compose_validate import _fit_requested_shape
from kicraft.cli._compose_validate import _repair_parent_outline
from kicraft.cli._compose_validate import _validate_parent_geometry
from pathlib import Path

if TYPE_CHECKING:
    from kicraft.cli._compose_state import ParentCompositionState


def _stamp_parent_board(
    state: ParentCompositionState,
    pcb_path: Path,
    project_dir: Path,
    cfg: dict[str, Any],
    output_pcb_path: Path | None = None,
) -> Path:
    """Stamp the parent composition onto a real .kicad_pcb file.

    Uses a subprocess to run pcbnew operations so the main process does not
    need pcbnew installed.  The subprocess:
    1. Loads the copied board
    2. Moves footprints to their composed positions
    3. Clears existing tracks/zones
    4. Recreates traces/vias from the merged child copper
    5. Rebuilds connectivity and saves

    If ``output_pcb_path`` is provided, the stamped board is written there
    instead of the canonical ``<artifact_dir>/parent_placed.kicad_pcb``.
    The candidate-search loop uses this to stamp each trial to a distinct
    file under ``<artifact_dir>/_search/``.

    Returns the stamped board path.
    """
    import json as _json
    import os
    import tempfile

    from kicraft.autoplacer.brain.subcircuit_artifacts import slugify_subcircuit_id
    from kicraft.autoplacer.brain.types import Layer
    from kicraft.autoplacer.routing_board import run_pcbnew_script_file
    from kicraft.autoplacer.brain.subcircuit_artifacts import (
        serialize_components, serialize_traces, serialize_vias,
    )
    from kicraft.pcb_layers import preserve_usb_review_stamp

    composition = state.composition
    if composition is None:
        raise RuntimeError("ParentCompositionState has no composition object")

    parent_id = composition.hierarchy_state.subcircuit.id
    slug = slugify_subcircuit_id(parent_id)
    artifact_dir = project_dir / ".experiments" / "subcircuits" / slug
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if output_pcb_path is not None:
        output_pcb = Path(output_pcb_path)
        output_pcb.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_pcb = artifact_dir / "parent_placed.kicad_pcb"
    shutil.copy2(str(pcb_path), str(output_pcb))

    # Serialize board state for the subprocess
    board_state = composition.board_state
    components_json = []
    for ref, comp in (board_state.components or {}).items():
        components_json.append(
            {
                "ref": ref,
                "x": comp.pos.x,
                "y": comp.pos.y,
                "rotation": comp.rotation,
                "layer": 0 if comp.layer == Layer.FRONT else 1,
            }
        )

    traces_json = []
    for trace in board_state.traces or []:
        traces_json.append(
            {
                "start_x": trace.start.x,
                "start_y": trace.start.y,
                "end_x": trace.end.x,
                "end_y": trace.end.y,
                "width": trace.width_mm,
                "layer": "F.Cu" if trace.layer == Layer.FRONT else "B.Cu",
                "net_name": trace.net or "",
                "escape_ownership": trace.escape_ownership,
            }
        )

    vias_json = []
    for via in board_state.vias or []:
        vias_json.append(
            {
                "x": via.pos.x,
                "y": via.pos.y,
                "size": via.size_mm,
                "drill": via.drill_mm,
                "net_name": via.net or "",
                "escape_ownership": via.escape_ownership,
            }
        )

    silkscreen_json = []
    for elem in board_state.silkscreen or []:
        if elem.kind == "poly":
            silkscreen_json.append(
                {
                    "kind": "poly",
                    "layer": elem.layer,
                    "points": [{"x": p.x, "y": p.y} for p in elem.points],
                    "stroke_width": elem.stroke_width,
                }
            )
        elif elem.kind == "text":
            silkscreen_json.append(
                {
                    "kind": "text",
                    "layer": elem.layer,
                    "text": elem.text,
                    "pos": {"x": elem.pos.x, "y": elem.pos.y},
                    "font_height": elem.font_height,
                    "font_width": elem.font_width,
                    "font_thickness": elem.font_thickness,
                }
            )

    # Grow the parent outline to enclose all placed geometry BEFORE deriving
    # Edge.Cuts and validating. The constraint-aware outline can snap smaller
    # than the placed-content bbox (edge-anchored sides snap to their anchor),
    # leaving a few footprints/pads/traces outside Edge.Cuts. That fails geometry
    # validation, which gates routing -- so every candidate goes un-routed and
    # the parent is rejected as illegal_routed_geometry. Repairing here (grow
    # only) makes geometry valid for every candidate, so the search judges
    # placements on quality (overlap/packing/net-distance) rather than on
    # overflowing a too-small outline, and KiCad Routing Tools gets a valid board.
    # MUTATING again since batch 20260716T011056Z: the Phase-3A verify-only
    # experiment assumed _compute_final_outline's bbox-level clamp covered all
    # geometry, but the clamp sees only child bboxes (no pads/traces/parent-
    # local bodies) and skips connector-zoned sides entirely -- stamped leaf
    # tracks ended at 0.0mm from Edge.Cuts and EVERY candidate was rejected
    # for six straight rounds (run_15 buck-3a rc6, run_22). Authoritative
    # outlines (manual / form-factor) are still never grown (early return).
    _repair_parent_outline(state)

    # Circumscribe a brief-requested non-rect shape around the grown AABB (auto
    # path; no-op for manual layouts and rectangular boards). Sets
    # state.manual_outline so the polyline stamp + shape-aware geometry
    # validation below consume the true shape.
    _shape_fit = _fit_requested_shape(state)
    state.shape_fit = _shape_fit
    if _shape_fit.get("rejected_shape"):
        # An oversized fit is refused at the source so a 592x563 mm 'fab-ready'
        # star can never ship; the board keeps its sane rectangular AABB. Make
        # the refusal loud in the build log (WS8).
        print(
            f"warning: {_shape_fit.get('reason')} -- keeping rectangular outline "
            f"(requested shape {_shape_fit['rejected_shape']!r} not applied; "
            f"would have been {_shape_fit.get('fitted_size_mm')} mm)",
            file=sys.stderr,
        )
    # Leaf composition is rigid, but fabrication primitives are parent-board
    # features: their final pad centers must be re-applied to the final Edge.Cuts
    # before DRC and parent routing. The castellated leaf has no internal copper,
    # so moving these terminals here cannot tear a child route.
    if not state.manual_outline or state.manual_outline.get("shape", "rect") == "rect":
        from kicraft.autoplacer.brain.leaf_routing import (
            _place_fabricated_edge_interfaces,
        )

        state.fabricated_edge_refs = frozenset(
            str(ref)
            for interface in cfg.get("edge_interfaces", []) or []
            for ref in interface.get("refs", []) or []
        )
        cfg["ignorable_footprint_refs"] = sorted(
            set(cfg.get("ignorable_footprint_refs", []) or []) | set(state.fabricated_edge_refs)
        )
        _place_fabricated_edge_interfaces(board_state, cfg)
        by_ref = {row["ref"]: row for row in components_json}
        for ref, component in board_state.components.items():
            row = by_ref.get(ref)
            if row is not None:
                row["x"] = component.pos.x
                row["y"] = component.pos.y

    # Compute the board outline from the composition
    outline = board_state.board_outline
    outline_data = None
    if outline and len(outline) >= 2:
        outline_data = {
            "tl_x": outline[0].x,
            "tl_y": outline[0].y,
            "br_x": outline[1].x,
            "br_y": outline[1].y,
        }
        # Non-rect manual shapes stamp Edge.Cuts as the shape's closed
        # polyline instead of a 4-segment rectangle. Generated from the
        # board_state outline AABB (not the spec's own min/max) so the
        # stamped shape always brackets exactly the validated outline.
        if state.manual_outline is not None and state.manual_outline.get("shape", "rect") != "rect":
            from kicraft.layout_editor.outline import OutlineSpec as _OutlineSpec

            _spec = _OutlineSpec.from_dict(
                {
                    **state.manual_outline,
                    "min": {"x": outline[0].x, "y": outline[0].y},
                    "max": {"x": outline[1].x, "y": outline[1].y},
                }
            )
            outline_data["polyline"] = [[p.x, p.y] for p in _spec.polyline()]
        elif state.fitted_polygon:
            # Named / compound auto outline (hexagon, snowman, ...): stamp the
            # resolved polygon ring straight to Edge.Cuts. Already in the
            # parent-local frame, shifted alongside components downstream.
            outline_data["polyline"] = [[float(x), float(y)] for x, y in state.fitted_polygon]

    geometry_validation = _validate_parent_geometry(state)
    if not geometry_validation.get("accepted", False):
        # Don't raise -- the caller wants to stamp + render even on
        # geometry rejection so the user has a diagnostic image showing
        # where components ended up. The outer code's geometry_accepted
        # flag still gates routing, so we won't attempt to route an
        # off-board layout. Just surface a warning so the failure is
        # visible in the log.
        print(
            "warning: parent composition geometry is invalid before "
            "stamping (continuing to stamp for diagnostic render): "
            f"outside_components={geometry_validation.get('outside_component_count', 0)} "
            f"outside_pads={geometry_validation.get('outside_pad_count', 0)} "
            f"outside_traces={geometry_validation.get('outside_trace_count', 0)} "
            f"outside_vias={geometry_validation.get('outside_via_count', 0)}",
            file=sys.stderr,
        )

    keepout_json = [
        {
            "tl_x": rect[0].x,
            "tl_y": rect[0].y,
            "br_x": rect[1].x,
            "br_y": rect[1].y,
        }
        for rect in (state.parent_local_keep_in_rects or [])
    ]

    synthesize_json = [dict(e) for e in (state.synthesized_footprints or [])]

    # Center the assembly on a standard A4 drawing sheet (297 x 210 mm)
    # so the PCB opens centered in the title block rather than crammed
    # against the top-left corner. The composer's native origin is the
    # parent search-space's top-left, which lands at (0, 0) on the
    # sheet and looks lopsided in the schematic / board editor.
    _PAGE_W_MM = float(cfg.get("parent_page_width_mm", 297.0))
    _PAGE_H_MM = float(cfg.get("parent_page_height_mm", 210.0))
    _dx = _dy = 0.0
    if outline_data:
        _board_w = outline_data["br_x"] - outline_data["tl_x"]
        _board_h = outline_data["br_y"] - outline_data["tl_y"]
        _dx = (_PAGE_W_MM - _board_w) / 2.0 - outline_data["tl_x"]
        _dy = (_PAGE_H_MM - _board_h) / 2.0 - outline_data["tl_y"]
        if abs(_dx) > 1e-6 or abs(_dy) > 1e-6:
            for _c in components_json:
                _c["x"] += _dx
                _c["y"] += _dy
            for _t in traces_json:
                _t["start_x"] += _dx
                _t["start_y"] += _dy
                _t["end_x"] += _dx
                _t["end_y"] += _dy
            for _v in vias_json:
                _v["x"] += _dx
                _v["y"] += _dy
            for _s in silkscreen_json:
                if _s.get("kind") == "poly":
                    for _pt in _s.get("points", []):
                        _pt["x"] += _dx
                        _pt["y"] += _dy
                elif _s.get("kind") == "text":
                    _s["pos"]["x"] += _dx
                    _s["pos"]["y"] += _dy
            for _k in keepout_json:
                _k["tl_x"] += _dx
                _k["tl_y"] += _dy
                _k["br_x"] += _dx
                _k["br_y"] += _dy
            for _sf in synthesize_json:
                _sf["x"] += _dx
                _sf["y"] += _dy
            outline_data["tl_x"] += _dx
            outline_data["tl_y"] += _dy
            outline_data["br_x"] += _dx
            outline_data["br_y"] += _dy
            for _pt in outline_data.get("polyline") or []:
                _pt[0] += _dx
                _pt[1] += _dy

    qualified = {entry.instance_path: entry.qualified_reuse for entry in state.entries if entry.qualified_reuse}
    state.qualified_geometry = [
        {
            "instance_path": child.instance_path,
            "entry": qualified[child.instance_path]["entry"],
            "identity": qualified[child.instance_path]["identity"],
            "content_hash": qualified[child.instance_path]["content_hash"],
            "internal_nets": qualified[child.instance_path]["internal_nets"],
            "page_offset": [_dx, _dy],
            "layout": {
                "components": serialize_components(child.transformed.transformed_components),
                "traces": serialize_traces(child.transformed.transformed_traces),
                "vias": serialize_vias(child.transformed.transformed_vias),
            },
        }
        for child in composition.composed_children if child.instance_path in qualified
    ]
    if len(state.qualified_geometry) != len(qualified):
        raise RuntimeError("qualified block missing from the composed geometry")

    payload = {
        "pcb_path": str(output_pcb),
        "output_path": str(output_pcb),
        "components": components_json,
        "traces": traces_json,
        "vias": vias_json,
        "silkscreen": silkscreen_json,
        "outline": outline_data,
        "keepouts": keepout_json,
        "synthesize_footprints": synthesize_json,
    }

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json", prefix="stamp_parent_")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            _json.dump(payload, f)

        with preserve_usb_review_stamp(pcb_path, output_pcb, cfg):
            run_pcbnew_script_file(_PARENT_STAMP_SCRIPT_PATH, tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    # board.Save() can emit a default project sidecar. Restore the authoritative
    # source project so KRT and post-route DRC use the real netclass rules.
    try:
        src_pro = Path(pcb_path).with_suffix(".kicad_pro")
        if not src_pro.is_file():
            src_pro = next(iter(sorted(project_dir.glob("*.kicad_pro"))), None)
        sibling_pro = output_pcb.with_suffix(".kicad_pro")
        if src_pro and src_pro.is_file() and src_pro.resolve() != sibling_pro.resolve():
            shutil.copy2(str(src_pro), str(sibling_pro))
    except OSError:
        pass

    if state.qualified_geometry:
        from kicraft.leaf_library.qualification import check_composed_geometry

        preservation = check_composed_geometry(output_pcb, state.qualified_geometry)
        state.geometry_validation["qualified_block_preservation"] = preservation
        if not preservation["accepted"]:
            raise RuntimeError(f"parent stamp invalidated qualified block geometry: {preservation['instances']}")

    print(f"Parent board stamped to {output_pcb} (subprocess)")
    return output_pcb


# ---------------------------------------------------------------------------
# Self-contained pcbnew script executed in a subprocess by
# _stamp_parent_board(). Lifted to its own file (_parent_stamp_subprocess.py)
# so import-time errors fire when the file is parsed and so linters / IDEs
# see the pcbnew API calls.
# ---------------------------------------------------------------------------
_PARENT_STAMP_SCRIPT_PATH = str(Path(__file__).parent / "_parent_stamp_subprocess.py")
