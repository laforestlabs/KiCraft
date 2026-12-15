#!/usr/bin/env python3
"""Solve leaf subcircuits with local placement search.

This CLI is an early execution entrypoint for the subcircuits redesign.

It performs the following steps:

1. Parse the true-sheet schematic hierarchy from a top-level `.kicad_sch`
2. Load the full project `.kicad_pcb`
3. Extract each leaf sheet into a local synthetic board state
4. Run local placement search for each leaf subcircuit
5. Save JSON metadata/debug artifacts for each solved leaf
6. Print a human-readable or JSON summary

Current scope:
- leaf-only solving
- placement search with optional the autorouter-based routing
- routing is handled exclusively by the autorouter (see leaf_routing.py)
- parent/composite composition is handled by compose_subcircuits.py

The goal is a stable bottom-up local solve loop extended with:
- frozen subcircuit layout artifacts
- parent-level rigid composition (compose_subcircuits.py)
- final top-level assembly via the autorouter

Usage:
    python3 solve_subcircuits.py LLUPS.kicad_sch
    python3 solve_subcircuits.py LLUPS.kicad_sch --pcb LLUPS.kicad_pcb
    python3 solve_subcircuits.py LLUPS.kicad_sch --rounds 8
    python3 solve_subcircuits.py LLUPS.kicad_sch --json
    python3 solve_subcircuits.py LLUPS.kicad_sch --only CHARGER
    python3 solve_subcircuits.py LLUPS.kicad_sch --route
    python3 solve_subcircuits.py LLUPS.kicad_sch --route --fast-smoke
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import shutil
import site
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from kicraft.cli._round_scheduler import LEAF_PHASE_DEADLINE_ENV
from kicraft.layout_history import HistoryDescriptor


def _round_index(r: dict, default: int = -1) -> int:
    """``r['round_index']`` as an int, defaulting only for missing/None/junk.

    NOT ``int(r.get("round_index", -1) or -1)``: that idiom collapses a
    legitimate round 0 (falsy) to -1, which broke the base_offset that keeps
    leaf round numbering monotonic across parent rounds whenever the only
    prior round was round 0 (single-round smoke/fast configs)."""
    v = r.get("round_index")
    if v is None:
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _ensure_kicad_python_path() -> None:
    """Ensure KiCad Python bindings are importable."""
    try:
        import pcbnew  # noqa: F401

        return
    except Exception:
        pass

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        f"/usr/lib/python{ver}/site-packages",
        f"/usr/lib64/python{ver}/site-packages",
        "/usr/lib/python3/dist-packages",
        "/usr/lib64/python3/dist-packages",
    ]

    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        candidates.append(site.getusersitepackages())
    except Exception:
        pass

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        pcbnew_py = Path(path) / "pcbnew.py"
        pcbnew_pkg = Path(path) / "pcbnew"
        if pcbnew_py.exists() or pcbnew_pkg.exists():
            if path not in sys.path:
                sys.path.append(path)

    try:
        import pcbnew  # noqa: F401
    except Exception as exc:
        raise ModuleNotFoundError(
            "KiCad Python module 'pcbnew' not found. "
            "Install KiCad bindings or set PYTHONPATH to KiCad site-packages."
        ) from exc


_ensure_kicad_python_path()

from kicraft.autoplacer.brain.hierarchy_parser import (
    HierarchyGraph,
    HierarchyNode,
    parse_hierarchy,
)
from kicraft.autoplacer.brain.leaf_acceptance import (
    acceptance_config_from_dict,
    evaluate_leaf_acceptance,
)
from kicraft.autoplacer.brain.leaf_tidiness import (
    DEFAULT_PLANE_NETS,
    parts_from_components,
    pin_distances_mm,
)
from kicraft.autoplacer.brain.placement_solver import (
    LocalBypassPlacementError,
    PlacementSolver,
)
from kicraft.autoplacer.brain.leaf_routing import route_local_subcircuit
from kicraft.autoplacer.brain.subcircuit_render_diagnostics import (
    trim_losing_round_diagnostics,
)
from kicraft.autoplacer.brain.leaf_size_reduction import (
    attempt_leaf_size_reduction,
    leaf_placement_clearance_mm,
    local_solver_config,
)
from kicraft.autoplacer.brain.leaf_geometry import (
    repair_leaf_placement_legality,
    score_local_components,
)
from kicraft.autoplacer.brain.placement_utils import board_utilization_metrics
from kicraft.autoplacer.brain.subcircuit_extractor import (
    ExtractedSubcircuitBoard,
    derive_content_canvas,
    extract_leaf_board_state,
    extraction_debug_dict,
    set_extraction_canvas,
    summarize_extraction,
)
from kicraft.autoplacer.brain.subcircuit_artifacts import (
    build_anchor_validation,
    build_artifact_metadata,
    build_leaf_extraction,
    build_solved_layout_artifact,
    resolve_artifact_paths,
    save_artifact_metadata,
    save_debug_payload,
    save_solved_layout_artifact,
    serialize_components,
)
from kicraft.autoplacer.brain.types import (
    BoardState,
    Component,
    PlacementScore,
    Point,
    SolveRoundResult,
    SubCircuitLayout,
)
from kicraft.autoplacer.config import DEFAULT_CONFIG, load_project_config
from kicraft.autoplacer.hardware.adapter import KiCadAdapter, StampSubprocessError
from kicraft.autoplacer.kicad_routing_tools import (
    KicadRoutingToolsTimeoutError,
    KicadRoutingToolsUnavailableError,
)
from kicraft.cli._leaf_replication import (
    LeafGroup, materialize_qualified_leaf, materialize_sibling, plan_leaf_replication,
)
from kicraft.fsutil import atomic_write_text
from kicraft.leaf_library import LeafLibrary
from kicraft.leaf_library.qualification import discover, qualify_and_publish, read_requests, validate_entry


# Minimum outline-origin offset (mm) that counts as a genuine A4 page-centering when
# re-basing a routed leaf back to its own origin in `round_to_layout`. Real centering
# shifts content by tens of mm; anything smaller is sub-grid Edge.Cuts rounding noise
# that must NOT move components off the positions acceptance DRC validated (WS3).
_LEAF_REBASE_MIN_MM = 0.5


@dataclass(slots=True)
class SolvedLeafSubcircuit:
    """Solved local placement result for one leaf subcircuit."""

    node: HierarchyNode
    extraction: ExtractedSubcircuitBoard
    best_round: SolveRoundResult
    all_rounds: list[SolveRoundResult] = field(default_factory=list)
    size_reduction: dict[str, Any] = field(default_factory=dict)
    scheduling_metadata: dict[str, Any] = field(default_factory=dict)
    failure_summary: dict[str, Any] = field(default_factory=dict)
    experiment_round: int = 0
    prior_rounds: list[dict[str, Any]] = field(default_factory=list)
    history_descriptor: HistoryDescriptor | None = None
    round_history_scopes: dict[int, str] = field(default_factory=dict)

    @property
    def sheet_name(self) -> str:
        return self.node.id.sheet_name

    @property
    def instance_path(self) -> str:
        return self.node.id.instance_path

    def round_to_layout(
        self,
        round_result: SolveRoundResult,
        cfg: dict[str, Any] | None = None,
        *,
        routed_board_path_override: str | Path | None = None,
    ):
        """Build a SubCircuitLayout from any solver round, not just the winner.

        Used both to materialize the canonical layout (winner) and to
        snapshot every accepted attempt as a pinnable candidate.

        ``round_result.routing["routed_board_path"]`` always points to the
        canonical ``leaf_routed.kicad_pcb`` (every route_local_subcircuit
        call overwrites that one path). When this method is called for the
        WINNING round just after solve, that's correct -- the canonical is
        in the winner's state. When it's called LATER for a per-round
        snapshot (so each ``round_NNNN_solved_layout.json`` describes its
        own attempt), the canonical has already been overwritten by other
        rounds and dereferencing it returns the wrong components.

        Pass ``routed_board_path_override`` (typically a
        ``round_NNNN_leaf_routed.kicad_pcb`` path) to read components from
        the per-round PCB snapshot instead. The per-round JSON layout then
        agrees with the per-round PCB snapshot it pairs with -- pinning a
        non-winning round no longer mismatches its own PCB.
        """
        from kicraft.autoplacer.brain.subcircuit_solver import (
            infer_interface_anchors,
            _build_leaf_silkscreen,
            _compute_component_bbox,
        )

        if routed_board_path_override is not None:
            routed_board_path: str | None = str(routed_board_path_override)
        else:
            routed_board_path = round_result.routing.get("routed_board_path")
        if routed_board_path:
            routed_state = _load_board_state(Path(routed_board_path), cfg or {})
            solved_components = copy.deepcopy(routed_state.components)
            routed_traces = copy.deepcopy(routed_state.traces)
            routed_vias = copy.deepcopy(routed_state.vias)
            receipt = round_result.routing.get("validation", {}).get("signal_escape_geometry_receipt")
            if receipt:
                import hashlib

                from kicraft.autoplacer.brain.copper_accounting import attach_stamped_escape_ownership

                if receipt["board_sha256"] != hashlib.sha256(Path(routed_board_path).read_bytes()).hexdigest():
                    raise ValueError("signal escape ownership receipt does not bind the selected leaf round")
                ownership = attach_stamped_escape_ownership(
                    {"traces": routed_traces, "vias": routed_vias}, receipt,
                )
                if ownership["unresolved_source_uuids"]:
                    raise ValueError("selected leaf round lost signal escape copper ownership")
            antenna_edge_intents = copy.deepcopy(routed_state.antenna_edge_intents)
            # The standalone leaf board is centered on its A4 page for viewing
            # (leaf_routing._center_on_leaf_page). Re-base its geometry back to its own
            # outline origin (top-left -> (0,0)) before serializing solved_layout.json,
            # so the parent composer -- which rotates each leaf around (0,0) and only
            # then translates by the placement origin -- is invariant to where the leaf
            # sits on its page. Using the board's own Edge.Cuts outline makes this the
            # exact inverse of the centering: a no-op for a leaf already at (0,0) (so
            # existing solved_layout.json / composes are byte-for-byte unchanged), and
            # an exact un-center for a page-centered leaf.
            #
            # Only re-base for a GENUINE page-centering. A4 centering always shifts the
            # content box by tens of mm; an Edge.Cuts outline that merely rounds a hair
            # past origin (e.g. -0.025 mm from line-width / grid snapping) is NOT a
            # centering, and re-basing on it would move every component off the exact
            # positions acceptance DRC validated on this routed board -- desyncing the
            # promoted leaf from the board that passed the gate (WS3). The 1e-6 guard
            # was too tight and fired on that sub-grid noise; _LEAF_REBASE_MIN_MM keeps
            # the leaf's routed geometry verbatim unless it is really page-centered.
            _otl, _ = routed_state.board_outline
            if abs(_otl.x) > _LEAF_REBASE_MIN_MM or abs(_otl.y) > _LEAF_REBASE_MIN_MM:
                from kicraft.autoplacer.brain.leaf_geometry import (
                    copy_components_with_translation,
                    copy_traces_with_translation,
                    copy_vias_with_translation,
                )
                _rebase = Point(-_otl.x, -_otl.y)
                solved_components = copy_components_with_translation(
                    solved_components, _rebase
                )
                routed_traces = copy_traces_with_translation(routed_traces, _rebase)
                routed_vias = copy_vias_with_translation(routed_vias, _rebase)
            bounding_box = (
                routed_state.board_width,
                routed_state.board_height,
            )
        else:
            solved_components = copy.deepcopy(round_result.components)
            routed_traces = [
                copy.deepcopy(trace)
                for trace in round_result.routing.get("_trace_segments", [])
            ]
            routed_vias = [
                copy.deepcopy(via)
                for via in round_result.routing.get("_via_objects", [])
            ]
            bounding_box = (
                self.extraction.local_state.board_width,
                self.extraction.local_state.board_height,
            )
            antenna_edge_intents = copy.deepcopy(
                self.extraction.local_state.antenna_edge_intents
            )

        anchors = infer_interface_anchors(
            self.extraction.interface_ports,
            solved_components,
        )

        silkscreen = []
        if cfg:
            bbox = _compute_component_bbox(
                solved_components,
                traces=routed_traces,
                vias=routed_vias,
            )
            silkscreen = _build_leaf_silkscreen(
                solved_components, bbox, self.extraction, cfg
            )

        return SubCircuitLayout(
            subcircuit_id=self.node.definition.id,
            components=solved_components,
            traces=routed_traces,
            vias=routed_vias,
            silkscreen=silkscreen,
            bounding_box=bounding_box,
            ports=[copy.deepcopy(port) for port in self.extraction.interface_ports],
            interface_anchors=anchors,
            score=round_result.score,
            artifact_paths={},
            antenna_edge_intents=antenna_edge_intents,
            frozen=True,
        )

    def best_round_to_layout(self, cfg: dict[str, Any] | None = None):
        # Prefer the winner's own per-round snapshot over the shared canonical
        # leaf_routed.kicad_pcb: the canonical is overwritten by EVERY
        # route_local_subcircuit call, so by materialization time it can hold
        # a later round's (or a rejected size-reduction candidate's) geometry
        # -- placement the acceptance gates never validated (KC-FGRSQF).
        override = None
        snapshot = (self.best_round.routing or {}).get("round_board_routed")
        if snapshot and Path(snapshot).is_file():
            override = snapshot
        return self.round_to_layout(
            self.best_round, cfg=cfg, routed_board_path_override=override
        )

    def canonical_layout_artifact(self, cfg: dict[str, Any]) -> dict[str, Any]:
        layout = self.best_round_to_layout(cfg=cfg)
        project_dir = Path(self.extraction.subcircuit.schematic_path).parent
        return build_solved_layout_artifact(
            layout,
            project_dir=project_dir,
            source_hash=self.extraction.subcircuit.id.instance_path,
            config_hash=json.dumps(cfg, sort_keys=True, default=str),
            solver_version="subcircuits-m3-placement",
            notes=[
                f"round_index={self.best_round.round_index}",
                f"seed={self.best_round.seed}",
                f"routing={json.dumps({key: value for key, value in self.best_round.routing.items() if not key.startswith('_')}, sort_keys=True)}",
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_name": self.sheet_name,
            "instance_path": self.instance_path,
            "summary": summarize_extraction(self.extraction),
            "best_round": self.best_round.to_dict(),
            "rounds": [round_result.to_dict() for round_result in self.all_rounds],
            "extraction": extraction_debug_dict(self.extraction),
            "scheduling_metadata": dict(self.scheduling_metadata),
            "failure_summary": dict(self.failure_summary),
        }


def _iter_children(node: HierarchyNode):
    for child in node.children:
        yield child
        yield from _iter_children(child)


def _iter_non_root_nodes(graph: HierarchyGraph):
    for child in graph.root.children:
        yield child
        yield from _iter_children(child)


def _default_pcb_path(top_schematic: Path) -> Path:
    return top_schematic.with_suffix(".kicad_pcb")


def _load_config(
    config_path: str | None, project_dir: Path | None = None
) -> dict[str, Any]:
    cfg: dict[str, Any] = {**DEFAULT_CONFIG}

    # Auto-discover project-specific config if no explicit path given
    if not config_path and project_dir:
        from kicraft.autoplacer.config import discover_project_config

        discovered = discover_project_config(project_dir)
        if discovered:
            config_path = str(discovered)

    if config_path:
        cfg.update(load_project_config(config_path))
    return cfg


def _load_board_state(pcb_path: Path, config: dict[str, Any]) -> BoardState:
    adapter = KiCadAdapter(str(pcb_path), config=config)
    return adapter.load()


def _leaf_nodes(
    graph: HierarchyGraph,
    only: list[str] | None = None,
    preferred_order: list[str] | None = None,
) -> list[HierarchyNode]:
    selected = []
    only_set = {item.strip().lower() for item in (only or []) if item.strip()}
    for node in _iter_non_root_nodes(graph):
        if not node.is_leaf:
            continue
        if only_set:
            name_match = node.id.sheet_name.lower() in only_set
            path_match = node.id.instance_path.lower() in only_set
            file_match = node.id.sheet_file.lower() in only_set
            if not (name_match or path_match or file_match):
                continue
        selected.append(node)

    preferred_rank: dict[str, int] = {}
    for index, item in enumerate(preferred_order or []):
        key = item.strip().lower()
        if key and key not in preferred_rank:
            preferred_rank[key] = index

    if preferred_rank:
        selected.sort(
            key=lambda node: (
                preferred_rank.get(node.id.sheet_name.lower(), len(preferred_rank)),
                preferred_rank.get(node.id.instance_path.lower(), len(preferred_rank)),
                preferred_rank.get(node.id.sheet_file.lower(), len(preferred_rank)),
                node.id.sheet_name.lower(),
                node.id.instance_path.lower(),
            )
        )

    return selected


def _local_solver_config(
    base_cfg: dict[str, Any], extraction: ExtractedSubcircuitBoard
) -> dict[str, Any]:
    return local_solver_config(base_cfg, extraction)


def _attempt_leaf_size_reduction(
    extraction: ExtractedSubcircuitBoard,
    best_round: SolveRoundResult,
    cfg: dict[str, Any],
    *,
    history=None,
) -> tuple[ExtractedSubcircuitBoard, SolveRoundResult, dict[str, Any]]:
    if cfg.get("fixed_board"):
        return extraction, best_round, {"attempted": False, "reason": "reviewed fixed board"}
    return attempt_leaf_size_reduction(extraction, best_round, cfg, **({"history": history} if history else {}))


def _score_local_components(
    local_state: BoardState,
    components: dict[str, Component],
    cfg: dict[str, Any],
) -> PlacementScore:
    return score_local_components(local_state, components, cfg)


def _repair_leaf_placement_legality(
    extraction: ExtractedSubcircuitBoard,
    solved_components: dict[str, Component],
    cfg: dict[str, Any],
) -> tuple[dict[str, Component], dict[str, Any]]:
    return repair_leaf_placement_legality(extraction, solved_components, cfg)


def _leaf_route_budget(cfg: dict[str, Any]) -> dict[str, Any]:
    deadline = os.environ.get(LEAF_PHASE_DEADLINE_ENV)
    if deadline is None:
        return cfg
    remaining = float(deadline) - time.monotonic()
    if remaining <= 0:
        raise KicadRoutingToolsTimeoutError("leaf phase deadline expired before routing")
    return {**cfg, "kicad_routing_tools_timeout_s":
            min(float(cfg.get("kicad_routing_tools_timeout_s", 120)), remaining)}


def _route_local_subcircuit(
    extraction: ExtractedSubcircuitBoard,
    solved_components: dict[str, Component],
    cfg: dict[str, Any],
    *,
    generate_diagnostics: bool = True,
    round_index: int | None = None,
    history=None,
) -> tuple[dict[str, Any], dict[str, float]]:
    return route_local_subcircuit(
        extraction,
        solved_components,
        cfg,
        generate_diagnostics=generate_diagnostics,
        round_index=round_index,
        **({"history": history} if history else {}),
    )


# Round-failure reasons that mean "the placement handed the router hauls it
# could not close", i.e. the class the place-quality gate and the seed-bbox
# suppression are about. Any OTHER failure (a short, a courtyard overlap, a
# routing exception) is worth re-rolling and re-routing at full budget.
_ADJACENCY_FAILURE_REASONS = ("no_unconnected", "place_quality_gate")


def _only_adjacency_failures(failure_reasons: list[str]) -> bool:
    return all(r in _ADJACENCY_FAILURE_REASONS for r in failure_reasons)


def _placement_diagnostics(
    solver: PlacementSolver,
    components: dict[str, Component],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Pin-adjacency evidence for one placed round.

    ``median_pin_mm`` / ``max_pin_mm`` are the honest millimetres the router is
    about to be handed (worst pad of each passive to its nearest same-net anchor
    pad; a poured pad is via-reachable so it contributes 0). ``grid`` carries the
    slot provisioning and the accept-if-better verdict. All three were invisible
    before -- the dense-SoC leaf burned 12 rounds on 30 mm decap hauls with no
    round record ever saying so.
    """
    plane_nets = set(DEFAULT_PLANE_NETS)
    if cfg.get("gnd_zone_net"):
        plane_nets.add(str(cfg["gnd_zone_net"]))
    if cfg.get("power_plane_enabled"):
        plane_nets.update(str(n) for n in (cfg.get("power_plane_nets") or []))
    rows = pin_distances_mm(
        parts_from_components(components), plane_nets=frozenset(plane_nets)
    )
    diag: dict[str, Any] = {"grid": dict(getattr(solver, "last_grid_stats", {}) or {})}
    antenna_conflicts = list(getattr(solver, "antenna_edge_conflicts", []) or [])
    if antenna_conflicts:
        diag["antenna_edge_conflicts"] = antenna_conflicts
    if rows:
        dists = sorted(d for _ref, d in rows)
        mid = len(dists) // 2
        diag["scored_passives"] = len(dists)
        diag["median_pin_mm"] = round(
            dists[mid] if len(dists) % 2 else (dists[mid - 1] + dists[mid]) / 2.0, 2
        )
        diag["max_pin_mm"] = round(dists[-1], 2)
        diag["worst_pins"] = [
            {"ref": ref, "pin_mm": round(d, 2)} for ref, d in rows[:5]
        ]
    return diag


def _solve_one_round(
    extraction: ExtractedSubcircuitBoard,
    cfg: dict[str, Any],
    seed: int,
    round_index: int,
    route: bool,
    place_quality_best_mm: float | None = None,
    *,
    history=None,
) -> SolveRoundResult:
    round_timing: dict[str, float] = {}
    round_total_start = time.monotonic()

    local_state = copy.deepcopy(extraction.local_state)

    placement_start = time.monotonic()
    solver = PlacementSolver(local_state, cfg, seed=seed, **({"history": history} if history else {}))
    # Reviewed poses are already set on the extraction. Keep legality repair,
    # owned pad-locality checks, route stamping and native DRC unchanged.
    solved_components = local_state.components if cfg.get("fixed_board") else solver.solve()
    round_timing["placement_solve_s"] = round(
        max(0.0, time.monotonic() - placement_start), 3
    )

    ordering_legality_start = time.monotonic()
    repaired_components, ordering_legality = _repair_leaf_placement_legality(
        extraction,
        solved_components,
        cfg,
    )
    if history:
        history.placement(repaired_components, phase="legality_repair")
    # Adaptive retry: if the first pass used its full budget without
    # converging, retry once with double the pass limit. Empirically this
    # recovers a majority of "illegal_unrepaired_leaf_placement" failures on
    # dense leaves, at the cost of one extra repair pass per leaf in the
    # worst case.
    if not ordering_legality.get("resolved", False):
        base_passes = int(cfg.get("leaf_legality_repair_passes", 24) or 24)
        retry_cfg = dict(cfg)
        retry_cfg["leaf_legality_repair_passes"] = base_passes * 2
        retry_components, retry_legality = _repair_leaf_placement_legality(
            extraction,
            solved_components,
            retry_cfg,
        )
        if history:
            history.placement(retry_components, phase="legality_repair_retry")
        round_timing["legality_repair_retry"] = True
        if retry_legality.get("resolved", False):
            repaired_components = retry_components
            ordering_legality = retry_legality
    round_timing["post_ordering_legality_repair_s"] = round(
        max(0.0, time.monotonic() - ordering_legality_start), 3
    )

    if ordering_legality.get("resolved", False):
        solved_components = repaired_components
    if history:
        history.placement(solved_components, phase="legality_repair_retained")

    # Keep ordinary parts behind their edge connector's pads (KC-S8PC37 R8).
    # Compose stamps this leaf rigidly, so a companion fixed behind the pads
    # here stays behind them on the parent. After passive-ordering + legality
    # repair (which re-place companions), before routing/size-reduction.
    companion_clear = float(cfg.get("connector_edge_companion_clearance_mm", 0.5))
    if companion_clear > 0.0 and getattr(solver, "_edge_pinned_groups", None):
        for _ in range(3):
            if solver._clamp_companions_inboard_of_connectors(
                solved_components, companion_clear
            ) == 0:
                break
            solver._resolve_overlaps(solved_components)
            solver._restore_pinned_positions(solved_components)
        solver._clamp_companions_inboard_of_connectors(solved_components, companion_clear)
        if history:
            history.placement(solved_components, phase="connector_clamp")

    # Post-solve legalization and connector repair can move a bypass again.
    # Re-establish the mandatory owned pair before scoring and stamping.
    solver._place_local_bypasses(solved_components)
    if history:
        history.placement(solved_components, phase="local_bypass")

    placement_score_start = time.monotonic()
    placement = _score_local_components(local_state, solved_components, cfg)
    round_timing["placement_scoring_s"] = round(
        max(0.0, time.monotonic() - placement_score_start), 3
    )

    diagnostics = _placement_diagnostics(solver, solved_components, cfg)
    antenna_conflicts = diagnostics.get("antenna_edge_conflicts") or []
    if antenna_conflicts:
        reason = str(antenna_conflicts[0])
        if history:
            history.decision("skip", phase="route", reason=reason)
        round_timing["route_local_subcircuit_total_s"] = 0.0
        round_timing["solve_one_round_total_s"] = round(
            max(0.0, time.monotonic() - round_total_start), 3
        )
        return SolveRoundResult(
            round_index=round_index,
            seed=seed,
            score=float("-inf"),
            placement=placement,
            components=solved_components,
            routing={
                "enabled": bool(route),
                "skipped": True,
                "reason": reason,
                "router": "kicad-routing-tools",
                "traces": 0,
                "vias": 0,
                "total_length_mm": 0.0,
                "round_board_illegal_pre_stamp": "",
                "round_board_pre_route": "",
                "round_board_routed": "",
                "routed_internal_nets": [],
                "failed_internal_nets": list(sorted(extraction.internal_net_names)),
                "_trace_segments": [],
                "_via_objects": [],
                "validation": {
                    "accepted": False,
                    "rejected": True,
                    "rejection_stage": "antenna_edge_placement",
                    "rejection_reasons": antenna_conflicts,
                },
                "failed": True,
            },
            routed=False,
            timing_breakdown=round_timing,
            placement_diagnostics=diagnostics,
        )

    # Place-quality gate: routing a placement whose decaps sit tens of mm from
    # the pins they bridge burns 30-100 s to learn what the geometry already
    # said. When the caller has another round coming, skip routing and re-place
    # instead (dense-soc-leaf-unconnected-plan P2.8).
    #
    # A round that is the BEST placement seen so far always routes, however far
    # off the target it is: on a leaf whose geometry simply cannot reach the
    # threshold, an absolute gate alone would spend every round re-placing and
    # leave exactly one routing attempt at the end.
    gate_threshold = float(cfg.get("leaf_place_quality_max_pin_mm", 4.0))
    median_pin = diagnostics.get("median_pin_mm")
    if (
        route
        and place_quality_best_mm is not None
        and gate_threshold > 0
        and median_pin is not None
        and median_pin > gate_threshold
        and median_pin >= place_quality_best_mm
    ):
        print(
            f"  place-quality gate: median pad->pin {median_pin:.1f}mm > "
            f"{gate_threshold:.1f}mm and no better than the best round so far "
            f"({place_quality_best_mm:.1f}mm) -- skipping routing for round "
            f"{round_index} and re-placing"
        )
        diagnostics["place_quality_gate"] = "skipped_route"
        if history:
            history.decision("skip", phase="route", reason="place_quality_gate",
                             median_pin_mm=median_pin, threshold_mm=gate_threshold)
        round_timing["route_local_subcircuit_total_s"] = 0.0
        round_timing["solve_one_round_total_s"] = round(
            max(0.0, time.monotonic() - round_total_start), 3
        )
        return SolveRoundResult(
            round_index=round_index,
            seed=seed,
            score=float("-inf"),
            placement=placement,
            components=solved_components,
            routing={
                "enabled": True,
                "skipped": True,
                "reason": "place_quality_gate",
                "router": "kicad-routing-tools",
                "traces": 0,
                "vias": 0,
                "total_length_mm": 0.0,
                "round_board_illegal_pre_stamp": "",
                "round_board_pre_route": "",
                "round_board_routed": "",
                "routed_internal_nets": [],
                "failed_internal_nets": list(sorted(extraction.internal_net_names)),
                "_trace_segments": [],
                "_via_objects": [],
                "validation": {
                    "accepted": False,
                    "rejected": True,
                    "rejection_stage": "place_quality_gate",
                    "rejection_reasons": ["place_quality_gate"],
                },
                "failed": True,
            },
            routed=False,
            timing_breakdown=round_timing,
            placement_diagnostics=diagnostics,
        )

    if route:
        try:
            routing, route_timing = _route_local_subcircuit(
                extraction,
                solved_components,
                _leaf_route_budget(cfg),
                # Headless build/worker runs set subcircuit_render_intermediate
                # False to skip per-round diagnostic renders; the winning round's
                # canonical renders are produced downstream and are unaffected.
                generate_diagnostics=cfg.get("subcircuit_render_intermediate", True),
                round_index=round_index,
                **({"history": history} if history else {}),
            )
            round_timing.update(route_timing)
        except StampSubprocessError:
            # Stamp subprocess crashed -- the leaf .kicad_pcb on disk
            # is now stale relative to this round's intent. Re-raise
            # so autoexperiment surfaces it as a hard run failure
            # instead of degrading to routing_exception (which would
            # let cached on-disk leaves keep masquerading as accepted).
            raise
        except KicadRoutingToolsUnavailableError:
            # Missing KRT is a host misconfiguration, not a per-leaf failure.
            # Surface one clear hard failure instead of masking every leaf.
            raise
        except KicadRoutingToolsTimeoutError as exc:
            # The router was killed at its wall-clock deadline. That is a
            # budget statement, not a verdict on the board: keep it loud and
            # distinct so the round record names the real cause and the outer
            # search does not read a slow leaf as structurally unroutable.
            print(f"  WARNING: router deadline in round {round_index}: {exc}")
            routing = {
                "enabled": True,
                "skipped": True,
                "reason": "routing_timeout",
                "router": "kicad-routing-tools",
                "traces": 0,
                "vias": 0,
                "total_length_mm": 0.0,
                "round_board_illegal_pre_stamp": "",
                "round_board_pre_route": "",
                "round_board_routed": "",
                "routed_internal_nets": [],
                "failed_internal_nets": list(sorted(extraction.internal_net_names)),
                "_trace_segments": [],
                "_via_objects": [],
                "validation": {
                    "accepted": False,
                    "rejected": True,
                    "rejection_stage": "routing_timeout",
                    "rejection_reasons": [str(exc)],
                },
                "failed": True,
            }
            round_timing["route_local_subcircuit_total_s"] = 0.0
        except Exception as exc:
            print(f"  WARNING: unexpected routing error in round {round_index}: {exc}")
            routing = {
                "enabled": True,
                "skipped": True,
                "reason": "routing_exception",
                "router": "kicad-routing-tools",
                "traces": 0,
                "vias": 0,
                "total_length_mm": 0.0,
                "round_board_illegal_pre_stamp": "",
                "round_board_pre_route": "",
                "round_board_routed": "",
                "routed_internal_nets": [],
                "failed_internal_nets": list(sorted(extraction.internal_net_names)),
                "_trace_segments": [],
                "_via_objects": [],
                "validation": {
                    "accepted": False,
                    "rejected": True,
                    "rejection_stage": "routing_exception",
                    "rejection_reasons": [str(exc)],
                },
                "failed": True,
            }
            round_timing["route_local_subcircuit_total_s"] = 0.0
    else:
        routing = {
            "enabled": False,
            "skipped": True,
            "reason": "routing_disabled",
            "router": "disabled",
            "traces": 0,
            "vias": 0,
            "total_length_mm": 0.0,
            "round_board_illegal_pre_stamp": "",
            "round_board_pre_route": "",
            "round_board_routed": "",
            "routed_internal_nets": [],
            "failed_internal_nets": [],
            "_trace_segments": [],
            "_via_objects": [],
            "failed": False,
        }
        round_timing["route_local_subcircuit_total_s"] = 0.0

    round_timing["solve_one_round_total_s"] = round(
        max(0.0, time.monotonic() - round_total_start), 3
    )

    if route and routing.get("failed", False):
        return SolveRoundResult(
            round_index=round_index,
            seed=seed,
            score=float("-inf"),
            placement=placement,
            components=solved_components,
            routing=routing,
            routed=False,
            timing_breakdown=round_timing,
            placement_diagnostics=diagnostics,
        )
    # Combine placement quality with routing success so an unrouted or shorted
    # leaf can never out-score a cleanly routed one. Placement contributes up to
    # half (0-50, from the now 0-100-normalized placement total); the other half
    # is full routing credit eroded by each unconnected net (-10) and each short
    # (-25). Clamped to [0, 100]; reaching 100 requires a perfect placement AND a
    # defect-free route, so it is effectively unreachable. When routing is
    # disabled, fall back to the placement score alone.
    if route and not routing.get("failed", False):
        _val = routing.get("validation", {}) or {}
        _drc = _val.get("drc", {}) or {}
        _shorts = int(_drc.get("shorts", _val.get("shorts", 0)) or 0)
        _unconnected = int(_drc.get("unconnected", _val.get("unconnected", 0)) or 0)
        _placement_part = 0.5 * max(0.0, min(100.0, placement.total))
        _routing_part = 50.0 - 10.0 * _unconnected - 25.0 * _shorts
        round_score = max(0.0, min(100.0, _placement_part + _routing_part))
    else:
        round_score = max(0.0, min(100.0, placement.total))
    return SolveRoundResult(
        round_index=round_index,
        seed=seed,
        score=round_score,
        placement=placement,
        components=solved_components,
        routing=routing,
        routed=bool(route and not routing.get("failed", False)),
        timing_breakdown=round_timing,
        placement_diagnostics=diagnostics,
    )


def _round_yielded_routed_board(result: SolveRoundResult) -> bool:
    """Whether a round produced a usable routed board.

    True for a cleanly routed round (``result.routed``) AND for a
    routing-"failed" partial route that still stamped a ``routed_board_path``
    on disk -- the latter is a legitimate best-effort fallback: its residual
    unconnected nets close at parent route/pour. Only a genuine infrastructure
    failure (routing produced no board) is excluded.

    Gating ``best_routed`` on ``result.routed`` alone (which is ``False`` for any
    round routing flagged ``failed``) was the rc=1 "board-only leaf" bug: a
    leaf whose board routed but was gate-rejected had no ``best_routed``, so the
    no-accepted-round recovery never fired, nothing serialized, and the auto-pin
    safety net refused to compose -- dropping the whole block off-board.
    """
    if getattr(result, "routed", False):
        return True
    board = result.routing.get("routed_board_path")
    return bool(board) and Path(str(board)).exists()


def _solve_leaf_subcircuit(
    node: HierarchyNode,
    full_state: BoardState,
    cfg: dict[str, Any],
    rounds: int,
    base_seed: int,
    route: bool,
    experiment_round: int = 0,
    history_descriptor: HistoryDescriptor | None = None,
) -> SolvedLeafSubcircuit:
    leaf_total_start = time.monotonic()
    history_descriptor = history_descriptor or HistoryDescriptor.from_env()
    history = (history_descriptor.writer(
        "leaf", node.definition.id.instance_path,
        {"instance_path": node.definition.id.instance_path,
         "experiment_round": experiment_round, "seed": base_seed},
    ) if history_descriptor else None)
    round_scopes = {}

    # -- Canvas plan (PCB area-compaction plan, Phase 1) -------------------
    # In "content" mode the leaf solves on a canvas sized from its component
    # area instead of the synthesis seed-scatter bbox. When no round is
    # accepted at the fill target, a grow-on-failure ladder re-extracts at
    # each looser fill, ending at the seed-bbox envelope (the historical
    # canvas) so fab-ready rate cannot regress. Array leaves are exempt:
    # their grid is placed deterministically (skips force/SA) and the
    # size-reduction pass already crops the outline to the grid.
    from kicraft.autoplacer.brain.fixed_board import FixedBoard

    fixed_board = FixedBoard.from_config(cfg)
    canvas_mode = str(cfg.get("leaf_canvas_mode", "content"))
    _array_refs = {
        str(ref)
        for spec in (cfg.get("arrays") or [])
        for ref in (spec.get("refs") or [])
    }
    is_array_leaf = bool(_array_refs & set(node.definition.component_refs))
    canvas_fills: list[float | None]
    if not fixed_board and canvas_mode == "content" and not is_array_leaf:
        _fill_target = float(cfg.get("leaf_canvas_fill_target", 0.28))
        _ladder = [float(f) for f in (cfg.get("leaf_canvas_fill_ladder") or [])]
        canvas_fills = [_fill_target, *_ladder, None]
    else:
        canvas_fills = [None]

    def _build_extraction(fill: float | None) -> ExtractedSubcircuitBoard:
        extraction = extract_leaf_board_state(
            subcircuit=node.definition,
            full_state=full_state,
            margin_mm=float(cfg.get("subcircuit_margin_mm", 0.0)),
            include_power_externals=bool(
                cfg.get("subcircuit_include_power_externals", True)
            ),
            ignored_nets=set(cfg.get("subcircuit_ignored_nets", [])),
        )
        if fixed_board:
            fixed_board.apply(extraction.local_state)
            set_extraction_canvas(extraction, extraction.local_state.board_width,
                                  extraction.local_state.board_height, note="reviewed fixed board")
        elif fill is not None:
            width_mm, height_mm = derive_content_canvas(
                extraction.local_state.components,
                fill_target=fill,
                # Same clearance policy the solve uses (leaf_placement_clearance_mm),
                # so an anchor-less passive array gets a canvas sized for its tight
                # clearance instead of a loose one it then can't pack into.
                placement_clearance_mm=leaf_placement_clearance_mm(
                    cfg, extraction.local_state.components
                ),
                component_zones=cfg.get("component_zones") or {},
                edge_interfaces=cfg.get("edge_interfaces") or [],
            )
            set_extraction_canvas(
                extraction,
                width_mm,
                height_mm,
                note=(
                    f"content_canvas fill_target={fill:.2f} "
                    f"size={width_mm:.1f}x{height_mm:.1f}mm"
                ),
            )
        return extraction

    rng = random.Random(base_seed)

    round_results: list[SolveRoundResult] = []
    best: SolveRoundResult | None = None
    # The extraction (canvas) the best round was solved against -- size
    # reduction and persistence must use the SAME canvas the round used.
    best_extraction: ExtractedSubcircuitBoard | None = None
    # Best ROUTED round regardless of acceptance. If no round passes the gate,
    # the leaf is composed best-effort from this round rather than dropped --
    # which would strand all its components off the parent board.
    best_routed: SolveRoundResult | None = None
    best_routed_extraction: ExtractedSubcircuitBoard | None = None

    # Within a single autoexperiment run, a leaf may be solved across
    # multiple parent rounds (one invocation per parent round). Each
    # invocation appends its rounds to the leaf's debug.json so the monitor
    # can show, filter, and pin from any parent round's leaf solves.
    # Cross-run leakage is prevented separately by the run-start cleanup
    # in experiment_runner._purge_prior_run_artifacts, which wipes
    # debug.json + round_NNNN_* snapshots before a new invocation
    # begins. To keep round_index monotonic across parent rounds (so
    # snapshot filenames don't collide), we offset this invocation's
    # indices by max(prior_round_index) + 1.
    base_offset = 0
    prior_all_rounds: list[dict[str, Any]] = []
    schematic_path = getattr(node.definition, "schematic_path", None)
    if schematic_path:
        try:
            paths = resolve_artifact_paths(
                project_dir=Path(schematic_path).parent,
                subcircuit_id=node.definition.id,
            )
            debug_path = Path(paths.debug_json)
            if debug_path.exists():
                prior_payload = json.loads(debug_path.read_text(encoding="utf-8"))
                prior_extra = prior_payload.get("extra", {}) if isinstance(prior_payload, dict) else {}
                raw_prior = prior_extra.get("all_rounds", []) if isinstance(prior_extra, dict) else []
                if isinstance(raw_prior, list):
                    # Drop legacy rounds that predate experiment_round
                    # instrumentation; they confuse the monitor's round filter.
                    prior_all_rounds = [
                        r for r in raw_prior
                        if isinstance(r, dict)
                        and r.get("experiment_round") is not None
                        and int(r.get("experiment_round", 0) or 0) > 0
                    ]
                    if prior_all_rounds:
                        max_idx = max(
                            _round_index(r) for r in prior_all_rounds
                        )
                        if max_idx >= 0:
                            base_offset = max_idx + 1
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            prior_all_rounds = []
            base_offset = 0

    effective_rounds = rounds
    if route:
        if bool(cfg.get("subcircuit_fast_smoke_mode", False)):
            effective_rounds = max(
                1,
                int(cfg.get("leaf_fast_smoke_route_rounds", rounds)),
            )
        else:
            # Honor the user-configured round count. A legacy floor of
            # `leaf_min_route_rounds` (default 8) used to silently raise the
            # effective count; it is only applied now if explicitly set in the
            # config, so CLI/monitor values are authoritative by default.
            configured_floor = cfg.get("leaf_min_route_rounds")
            if configured_floor is not None:
                effective_rounds = max(rounds, int(configured_floor))

    fast_smoke_mode = bool(cfg.get("subcircuit_fast_smoke_mode", False))

    failure_reasons: list[str] = []
    failure_rows: list[dict[str, Any]] = []
    accepted_round_count = 0
    failed_round_count = 0
    acceptance_cfg = acceptance_config_from_dict(cfg)

    # Per-leaf wall deadline: a pathological leaf can burn the WHOLE build inside
    # its own ladder (12 rounds x 4 canvases, each up to a the autorouter timeout),
    # so the outer autoexperiment never reaches a round boundary and the harness
    # watchdog SIGKILLs with zero artifacts. When the deadline trips on a
    # compaction rung, the ladder JUMPS straight to the terminal seed-bbox
    # attempt (N1) -- the pure historical solve that makes "fab-ready rate can't
    # regress" hold by construction -- instead of abandoning the leaf. A slice
    # of the budget is reserved for that rung, and it always gets >= 1 round
    # even when a compaction round overshot the whole budget (rounds are not
    # interruptible). A deadline expiry is a slowness signal, never a
    # structural-unroutable one (see autoexperiment._STRUCTURAL_UNROUTABLE_REASONS).
    leaf_solve_max_wall_s = float(
        cfg.get("leaf_solve_max_wall_s")
        or os.environ.get("KICRAFT_LEAF_SOLVE_MAX_WALL_S")
        or 0.0
    )
    _seed_bbox_reserve_frac = float(
        cfg.get("leaf_solve_seed_bbox_reserve_frac", 0.25)
    )
    _compaction_deadline_s = leaf_solve_max_wall_s * (
        1.0 - max(0.0, min(0.9, _seed_bbox_reserve_frac))
    )
    _deadline_hit = False
    phase_deadline = float(os.environ.get(LEAF_PHASE_DEADLINE_ENV, "inf"))

    # Best median pad->pin distance any round has produced so far; the
    # place-quality gate never skips a round that beats it.
    _place_quality_best = float("inf")

    canvas_attempts_run: list[str] = []
    for attempt_index, canvas_fill in enumerate(canvas_fills):
        if time.monotonic() >= phase_deadline:
            failure_reasons.append("leaf_solve_deadline")
            break
        if _deadline_hit and canvas_fill is not None:
            # Deadline tripped on an earlier rung: skip the remaining
            # compaction rungs and go straight to the seed-bbox fallback.
            if history:
                history.decision("skip", phase="canvas", reason="leaf_solve_deadline",
                                 canvas_index=attempt_index, fill=canvas_fill)
            continue
        if history:
            history.decision("accept", phase="canvas_start", canvas_index=attempt_index,
                             fill=canvas_fill)
        extraction_start = time.monotonic()
        extraction = _build_extraction(canvas_fill)
        extraction_elapsed_s = round(max(0.0, time.monotonic() - extraction_start), 3)

        local_cfg_start = time.monotonic()
        local_cfg = _local_solver_config(cfg, extraction)
        # A seed-bbox canvas attempt (terminal ladder fallback, seed-bbox
        # mode, array exemption) runs the pure historical solve -- no
        # compaction squeeze -- unless the project config forces it. This is
        # what makes "fab-ready rate can't regress" hold by construction.
        if canvas_fill is None and cfg.get("leaf_compaction_pass") is None:
            local_cfg["leaf_compaction_pass"] = False
        local_cfg_elapsed_s = round(max(0.0, time.monotonic() - local_cfg_start), 3)

        canvas_attempts_run.append(
            "seed-bbox" if canvas_fill is None else f"{canvas_fill:.2f}"
        )
        if attempt_index > 0:
            print(
                f"  canvas ladder: no accepted round for "
                f"{node.definition.id.instance_path} at the previous canvas; "
                f"retrying at "
                + ("the seed-bbox envelope" if canvas_fill is None else f"fill={canvas_fill:.2f}")
                + f" ({extraction.local_state.board_width:.1f}x"
                f"{extraction.local_state.board_height:.1f}mm)"
            )

        for local_round_index in range(effective_rounds):
            _elapsed_s = time.monotonic() - leaf_total_start
            if leaf_total_start + _elapsed_s >= phase_deadline:
                _deadline_hit = True
                failure_reasons.append("leaf_solve_deadline")
                break
            if (
                leaf_solve_max_wall_s > 0
                and canvas_fill is not None
                and _elapsed_s > _compaction_deadline_s
            ):
                # Compaction rung ran into the reserved seed-bbox slice: jump
                # the ladder to the terminal fallback instead of grinding on.
                _deadline_hit = True
                failure_reasons.append("leaf_solve_deadline")
                print(
                    f"  leaf-solve deadline: {node.definition.id.instance_path} "
                    f"exceeded {_compaction_deadline_s:.0f}s of "
                    f"{leaf_solve_max_wall_s:.0f}s wall after "
                    f"{len(round_results)} round(s); jumping to the seed-bbox "
                    f"fallback (reserved {_seed_bbox_reserve_frac:.0%})"
                )
                break
            if (
                leaf_solve_max_wall_s > 0
                and canvas_fill is None
                and local_round_index > 0
                and _elapsed_s > leaf_solve_max_wall_s
            ):
                # The seed-bbox rung is guaranteed its first round (the
                # can't-regress fallback must RUN, even over budget); further
                # rounds stop once the full wall budget is spent.
                _deadline_hit = True
                failure_reasons.append("leaf_solve_deadline")
                print(
                    f"  leaf-solve deadline: {node.definition.id.instance_path} "
                    f"exceeded {leaf_solve_max_wall_s:.0f}s wall after "
                    f"{len(round_results)} round(s); stopping ladder "
                    f"(keeps best-so-far)"
                )
                break
            round_index = base_offset + len(round_results)
            seed = rng.randint(0, 2**31 - 1)
            round_cfg = dict(local_cfg)
            if (route or cfg.get("placement_route_variants", False)) and not fast_smoke_mode:
                if local_round_index % 3 == 1:
                    round_cfg["randomize_group_layout"] = True
                    round_cfg["orderedness"] = max(
                        0.15,
                        float(round_cfg.get("orderedness", 0.25)) - 0.10,
                    )
                elif local_round_index % 3 == 2:
                    round_cfg["randomize_group_layout"] = True
                    round_cfg["scatter_mode"] = "random"
                    round_cfg["orderedness"] = max(
                        0.10,
                        float(round_cfg.get("orderedness", 0.25)) - 0.15,
                    )
            # The place-quality gate may skip routing and re-place -- but
            # only while another round is provably coming, so a leaf always ends
            # with at least one real routing attempt to compose best-effort from.
            # Once the deadline has fired the ladder is on its guaranteed
            # seed-bbox round: that one always routes.
            _rounds_left = (effective_rounds - 1 - local_round_index) + (
                len(canvas_fills) - 1 - attempt_index
            )
            _gate_allowed = (
                _rounds_left > 0
                and not _deadline_hit
                # Only for the failure class this is about: a leaf failing on
                # shorts or courtyards deserves its full routing budget.
                and _only_adjacency_failures(failure_reasons)
            )
            round_history = (history.child(
                "placement", f"round {round_index}",
                {"instance_path": node.definition.id.instance_path,
                 "experiment_round": experiment_round, "canvas_index": attempt_index,
                 "canvas_fill": canvas_fill, "round_index": round_index, "seed": seed},
            ) if history else None)
            if round_history:
                round_scopes[round_index] = round_history.scope_id
            try:
                result = _solve_one_round(
                    extraction, round_cfg, seed, round_index, route,
                    place_quality_best_mm=(
                        _place_quality_best if _gate_allowed else None
                    ),
                    **({"history": round_history} if round_history else {}),
                )
            except LocalBypassPlacementError as exc:
                # Capacity rejection must reach the existing bounded canvas
                # ladder, not abort before its larger geometry is attempted.
                # Malformed ownership/pad/net errors remain hard failures.
                result = SolveRoundResult(
                    round_index=round_index,
                    seed=seed,
                    score=0.0,
                    placement=PlacementScore(),
                    components=extraction.local_state.components,
                    routed=False,
                    routing={
                        "enabled": route,
                        "skipped": True,
                        "failed": True,
                        "reason": "local_bypass_capacity",
                        "validation": {
                            "accepted": False,
                            "rejection_stage": "placement_locality",
                            "rejection_message": str(exc),
                        },
                    },
                    placement_diagnostics={"placement_completed": False},
                )
                print(f"  placement capacity rejection: {exc}")
            except Exception:
                if round_history:
                    round_history.end("failed")
                if history:
                    history.end("failed", reason="round_exception")
                raise
            if round_history:
                round_history.end("completed" if result.placement_diagnostics.get("placement_completed", True) else "rejected")
            _round_median = result.placement_diagnostics.get("median_pin_mm")
            if _round_median is not None:
                _place_quality_best = min(_place_quality_best, float(_round_median))
            result.timing_breakdown["leaf_extraction_s"] = extraction_elapsed_s
            result.timing_breakdown["local_solver_config_s"] = local_cfg_elapsed_s
            round_results.append(result)

            routing = result.routing or {}
            validation = routing.get("validation", {}) or {}

            # -- Structured round acceptance via leaf_acceptance gates --
            if validation.get("rejection_stage") == "placement_locality":
                accepted = False
                round_acceptance = None
            elif not route:
                # No routing requested -- placement-only round is always accepted
                accepted = True
                round_acceptance = None
            elif routing.get("failed", False):
                # Clear routing infrastructure failure -- reject without gate eval
                accepted = False
                round_acceptance = None
            else:
                # Normal routed result -- evaluate through structured acceptance
                # gates.  Anchor validation is deferred to persist time; pass
                # empty dict here so anchor gates are skipped for per-round eval.
                round_acceptance = evaluate_leaf_acceptance(
                    validation=validation,
                    anchor_validation={},
                    config=acceptance_cfg,
                )
                accepted = round_acceptance.accepted

            # Stash the structured acceptance result on the routing dict for
            # downstream persistence and debugging.
            result.routing["_round_acceptance"] = (
                {
                    "accepted": round_acceptance.accepted,
                    "rejection_reasons": list(round_acceptance.rejection_reasons),
                    "gate_results": dict(round_acceptance.gate_results),
                    "drc_summary": dict(round_acceptance.drc_summary),
                    "notes": list(round_acceptance.notes),
                }
                if round_acceptance is not None
                else {
                    "accepted": accepted,
                    "rejection_reasons": [],
                    "gate_results": {},
                    "drc_summary": {},
                    "notes": [],
                }
            )
            if history:
                history.decision(
                    "accept" if accepted else "reject", phase="round_verdict",
                    reason=None if accepted else str(validation.get("rejection_stage") or routing.get("reason") or "acceptance_gate"),
                    round_index=round_index, scope_id=round_scopes.get(round_index),
                    rejection_reasons=(list(round_acceptance.rejection_reasons) if round_acceptance else []),
                )

            # A routed round is a best-effort fallback (used when no round is
            # accepted) -- including one routing marked "failed" for residual
            # opens, as long as it stamped a board on disk. See
            # _round_yielded_routed_board.
            if _round_yielded_routed_board(result) and (
                best_routed is None or result.score > best_routed.score
            ):
                best_routed = result
                best_routed_extraction = extraction

            if accepted:
                accepted_round_count += 1
            else:
                failed_round_count += 1
                if round_acceptance is not None:
                    reason = (
                        ",".join(round_acceptance.rejection_reasons)
                        or "unknown_gate_failure"
                    )
                else:
                    reason = (
                        validation.get("rejection_stage")
                        or validation.get("rejection_message")
                        or routing.get("reason")
                        or "unknown_leaf_failure"
                    )
                failure_reasons.append(str(reason))
                failure_rows.append(
                    {
                        "round_index": result.round_index,
                        "seed": result.seed,
                        "reason": str(reason),
                        "message": str(validation.get("rejection_message") or ""),
                        "router": str(routing.get("router", "") or ""),
                        "failed": bool(routing.get("failed", False)),
                        "failed_internal_nets": list(
                            routing.get("failed_internal_nets", []) or []
                        ),
                        "timing_breakdown": dict(result.timing_breakdown),
                        "acceptance_gate_results": (
                            dict(round_acceptance.gate_results)
                            if round_acceptance
                            else {}
                        ),
                    }
                )
                continue

            if best is None or result.score > best.score:
                best = result
                best_extraction = extraction

        # Grow-on-failure ladder: an accepted round at this canvas ends the
        # search; otherwise the next (looser) canvas gets its own full set of
        # rounds. Single-entry canvas plans (seed-bbox mode, array leaves)
        # run exactly one pass -- the historical behavior. A deadline on a
        # compaction rung does NOT end the ladder here: the loop skips ahead
        # to the seed-bbox fallback (N1); a deadline on the fallback itself
        # ends it (keeps best-so-far).
        if best is not None or (_deadline_hit and canvas_fill is None):
            break

        # ... with one exception: the ladder grows the canvas to buy ROOM, and a
        # rung that failed purely on `no_unconnected` did not run out of room --
        # it ran out of routing. A bigger board makes every haul longer, so the
        # terminal seed-bbox rung is a guaranteed-slower repeat of the same
        # failure (KC-69TGAP: 12 rounds across two canvases, the 0.28-utilization
        # one failing identically to the seed-bbox one). Skip it and compose
        # best-effort from the routed round we already have
        # (dense-soc-leaf-unconnected-plan P2.9).
        _next_is_seed_bbox = (
            attempt_index + 1 < len(canvas_fills)
            and canvas_fills[attempt_index + 1] is None
        )
        if (
            _next_is_seed_bbox
            and best_routed is not None
            and failure_reasons
            and cfg.get("leaf_canvas_skip_seedbbox_on_unconnected", True)
            and _only_adjacency_failures(failure_reasons)
        ):
            print(
                f"  canvas ladder: every failed round for "
                f"{node.definition.id.instance_path} failed on no_unconnected "
                f"(not on room); skipping the seed-bbox rung, which would only "
                f"lengthen the hauls"
            )
            if history:
                history.decision("skip", phase="canvas", reason="unconnected_only_seed_bbox",
                                 canvas_index=attempt_index + 1)
            break

    if best is None and best_routed is not None:
        # No round passed acceptance, but at least one routed. Compose the leaf
        # best-effort from its best routed round -- its residual unconnected nets
        # are left for the parent route/pour to close -- rather than dropping the
        # whole leaf and stranding its components off-board. The acceptance
        # verdict (accepted=False) is still recorded downstream for quality.
        best = best_routed
        best_extraction = best_routed_extraction
        if history:
            history.decision("select", phase="best_routed_fallback",
                             round_index=best.round_index, scope_id=round_scopes.get(best.round_index))
        print(
            f"  WARNING: no accepted round for "
            f"{node.definition.id.instance_path}; composing best-effort from "
            f"routed R{best.round_index} (score={best.score:.2f}) -- residual "
            f"unconnected nets remain (closed at parent route/pour)"
        )

    if best is None:
        # Append the failed rounds to debug.json before raising. Without
        # this, the monitor's per-leaf timeline silently drops every attempt
        # in this parent-round (it filters by debug.json entries with
        # matching experiment_round). For a leaf that succeeded in an
        # earlier parent-round and then failed every retry, the user
        # would otherwise see only the original exp_round's solves and
        # the timeline would look 1/3 the expected length on a 3x3
        # recipe.
        if schematic_path:
            try:
                _append_failed_rounds_to_debug(
                    schematic_path=Path(schematic_path),
                    subcircuit_id=node.definition.id,
                    new_round_results=round_results,
                    experiment_round=experiment_round,
                    prior_all_rounds=prior_all_rounds,
                )
            except Exception:
                # Don't mask the underlying RuntimeError with a
                # debug-write failure -- the user needs to see the
                # actual leaf-failure reason.
                pass
        unique_reasons = sorted(set(failure_reasons))
        if history:
            history.end("failed", reason="no_accepted_leaf")
        raise RuntimeError(
            "No accepted routed leaf artifact produced for "
            f"{node.definition.id.instance_path} after {len(round_results)} round(s) "
            f"across {len(canvas_attempts_run)} canvas attempt(s) "
            f"({', '.join(canvas_attempts_run)}): "
            + ",".join(unique_reasons or ["unknown_leaf_failure"])
        )

    # From here on, everything (size reduction, artifacts, metadata) must use
    # the canvas the winning round was actually solved against.
    extraction = best_extraction if best_extraction is not None else extraction
    if history:
        history.decision("select", phase="leaf_winner", round_index=best.round_index,
                         scope_id=round_scopes.get(best.round_index))

    # Later rounds overwrite the shared boards. Materialize the selected
    # round before reduction measures/preserves them or metadata points at
    # them, including when the selected result is an honest rejected preview.
    for snapshot_key, canonical_key in (
        ("round_board_routed", "routed_board_path"),
        ("round_board_pre_route", "leaf_placed_board"),
    ):
        snapshot = best.routing.get(snapshot_key)
        canonical = best.routing.get(canonical_key)
        if snapshot and canonical and Path(snapshot).is_file():
            shutil.copy2(snapshot, canonical)

    size_reduction_start = time.monotonic()
    reduced_extraction, reduced_best, size_reduction = _attempt_leaf_size_reduction(
        extraction,
        best,
        cfg,
        **({"history": history} if history else {}),
    )
    # Reduction reroutes overwrite the winning round's PCB snapshot. Keep its
    # per-round layout and verdict paired with those exact reduced bytes.
    if reduced_best is not best:
        for index, round_result in enumerate(round_results):
            if round_result is best:
                round_results[index] = reduced_best
                break
    size_reduction_elapsed_s = round(
        max(0.0, time.monotonic() - size_reduction_start), 3
    )
    leaf_total_elapsed_s = round(max(0.0, time.monotonic() - leaf_total_start), 3)

    for round_result in round_results:
        round_result.timing_breakdown["leaf_size_reduction_s"] = (
            size_reduction_elapsed_s
        )
        round_result.timing_breakdown["leaf_total_s"] = leaf_total_elapsed_s

    scheduling_metadata = {
        "sheet_name": node.definition.id.sheet_name,
        "instance_path": node.definition.id.instance_path,
        "internal_net_count": len(extraction.internal_net_names),
        "external_net_count": len(extraction.external_net_names),
        "historically_trivial_candidate": len(extraction.internal_net_names) == 0,
        "trace_count": len(extraction.internal_traces),
        "via_count": len(extraction.internal_vias),
        "effective_rounds": effective_rounds,
        "fast_smoke_mode": fast_smoke_mode,
        "canvas_mode": "seed-bbox" if is_array_leaf else canvas_mode,
        "canvas_array_leaf_exempt": is_array_leaf,
        "canvas_attempts": list(canvas_attempts_run),
        "best_round_index": reduced_best.round_index,
        "best_score": reduced_best.score,
        "leaf_total_s": leaf_total_elapsed_s,
        "route_total_s": float(
            reduced_best.timing_breakdown.get("route_local_subcircuit_total_s", 0.0)
            or 0.0
        ),
        "routing_s": float(
            reduced_best.timing_breakdown.get("routing_s", 0.0) or 0.0
        ),
        "accepted_round_count": accepted_round_count,
        "failed_round_count": failed_round_count,
    }

    failure_summary = {
        "had_failures": bool(failure_rows),
        "failure_count": len(failure_rows),
        "accepted_round_count": accepted_round_count,
        "failed_round_count": failed_round_count,
        "unique_reasons": sorted(set(failure_reasons)),
        "failures": failure_rows,
    }
    if history:
        history.end("completed", selected_round=reduced_best.round_index)

    return SolvedLeafSubcircuit(
        node=node,
        extraction=reduced_extraction,
        best_round=reduced_best,
        all_rounds=round_results,
        size_reduction=size_reduction,
        scheduling_metadata=scheduling_metadata,
        failure_summary=failure_summary,
        experiment_round=experiment_round,
        prior_rounds=prior_all_rounds,
        history_descriptor=history_descriptor,
        round_history_scopes=round_scopes,
    )


def _append_failed_rounds_to_debug(
    *,
    schematic_path: Path,
    subcircuit_id: Any,
    new_round_results: list[SolveRoundResult],
    experiment_round: int,
    prior_all_rounds: list[dict[str, Any]],
) -> None:
    """Merge an exp_round of failed rounds into the leaf's debug.json.

    ``_solve_leaf_subcircuit`` only reaches ``_persist_solution`` when at
    least one round was accepted. When every round fails (parameter
    sweep that strands a particular leaf, routing timeout on a dense
    leaf, etc.), the function raises and ``_persist_solution`` never
    runs -- so the prior debug.json (from earlier exp_rounds in this
    same run) is left untouched and the monitor has no record this exp_
    round even tried. Append the new failed rounds here so the per-leaf
    timeline reflects every attempt the runner made.

    Skip silently when no prior debug.json exists: rebuilding one from
    scratch would require the LeafExtraction + ArtifactMetadata chain
    that ``_persist_solution`` builds, which is too much scaffolding for
    a failure path. In that case the leaf has only ever failed in this
    run, and the autoexperiment failure summary already records that.
    """
    paths = resolve_artifact_paths(
        project_dir=schematic_path.parent,
        subcircuit_id=subcircuit_id,
    )
    debug_path = Path(paths.debug_json)
    if not debug_path.is_file():
        return
    try:
        payload = json.loads(debug_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    extra = payload.get("extra")
    if not isinstance(extra, dict):
        extra = {}
        payload["extra"] = extra

    new_dicts: list[dict[str, Any]] = []
    for r in new_round_results:
        rec = r.to_dict()
        rec["experiment_round"] = int(experiment_round or 0)
        new_dicts.append(rec)
    new_indices = {_round_index(r) for r in new_dicts}
    merged = [
        r
        for r in prior_all_rounds
        if _round_index(r) not in new_indices
    ]
    merged.extend(new_dicts)
    merged.sort(key=lambda r: int(r.get("round_index", 0) or 0))
    extra["all_rounds"] = merged

    tmp = debug_path.with_suffix(debug_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(debug_path)


def _solved_local_outline(extraction: ExtractedSubcircuitBoard) -> dict[str, float]:
    tl, br = extraction.local_state.board_outline
    return {
        "top_left_x": tl.x,
        "top_left_y": tl.y,
        "bottom_right_x": br.x,
        "bottom_right_y": br.y,
        "width_mm": extraction.local_state.board_width,
        "height_mm": extraction.local_state.board_height,
    }


def _solved_local_translation(extraction: ExtractedSubcircuitBoard) -> dict[str, float]:
    return {
        "x": extraction.translation.x,
        "y": extraction.translation.y,
    }


def _record_layout_source(solved, layout, round_index):
    """Capture the rebased layout consumed by composition in its own frame."""
    descriptor = solved.history_descriptor
    if descriptor is None:
        return None
    writer = descriptor.writer("leaf", "persisted leaf placement model", {
        "instance_path": solved.instance_path, "round_index": round_index,
    })
    writer.placement(layout.components, phase="persisted_layout")
    scene_seq = writer.seq
    source_scope = solved.round_history_scopes.get(round_index)
    writer.decision("reuse", phase="persisted_layout", geometry_source="placement_model",
                    **({"source_scope_id": source_scope} if source_scope else {}))
    writer.end("completed")
    return {"capture_id": descriptor.capture_id, "scope_id": writer.scope_id, "seq": scene_seq}


def _persist_solution(
    solved: SolvedLeafSubcircuit,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    persist_start = time.monotonic()
    solved_layout = solved.best_round_to_layout(cfg=cfg)
    solved_geometry = serialize_components(solved.best_round.components)
    anchor_validation = build_anchor_validation(
        solved_layout.ports,
        solved_layout.interface_anchors,
    )
    # Warn about incomplete anchors
    if not anchor_validation.get("all_required_ports_anchored", True):
        missing = anchor_validation.get("missing_required_ports", [])
        print(
            f"  WARNING: leaf {solved.node.definition.id.sheet_name} has "
            f"{len(missing)} unanchored required port(s): {missing}"
        )
    routing_validation = dict(solved.best_round.routing.get("validation", {}))

    size_reduction = dict(solved.size_reduction or {})
    # The post-route silk re-stamp in leaf_routing._outline_around_geometry
    # shrinks Edge.Cuts to hug the actual placed/routed geometry, so the
    # size-reduction-time `reduced_outline` is stale once the routed board
    # is saved. Re-read the on-disk outline so `local_board_outline` (read
    # by the parent composer via subcircuit_instances._composer_outline)
    # matches what's actually on the leaf board.
    reduced_outline: dict[str, float] | None = None
    routed_board_path = solved.best_round.routing.get("routed_board_path")
    if routed_board_path and Path(routed_board_path).exists():
        try:
            _disk_state = _load_board_state(Path(routed_board_path), cfg or {})
            _disk_tl, _disk_br = _disk_state.board_outline
            reduced_outline = {
                "top_left_x": _disk_tl.x,
                "top_left_y": _disk_tl.y,
                "bottom_right_x": _disk_br.x,
                "bottom_right_y": _disk_br.y,
                "width_mm": _disk_state.board_width,
                "height_mm": _disk_state.board_height,
            }
        except Exception:
            reduced_outline = None
    if reduced_outline is None:
        reduced_outline = dict(
            size_reduction.get("reduced_outline", _solved_local_outline(solved.extraction))
        )
    original_outline = dict(size_reduction.get("original_outline", reduced_outline))

    # Area-waste visibility (PCB area-compaction plan, Phase 0): utilization /
    # aspect metrics for the final on-disk leaf outline. Injected into
    # scheduling_metadata BEFORE solved.to_dict() so the numbers ride inside
    # debug.json's solve_summary, and into routing_validation BEFORE the
    # acceptance evaluation so the (warning-only) area_utilization gate sees
    # them (Phase 4).
    board_metrics = board_utilization_metrics(
        solved.best_round.components,
        float(reduced_outline.get("width_mm", 0.0) or 0.0),
        float(reduced_outline.get("height_mm", 0.0) or 0.0),
    )
    board_metrics["component_count"] = len(solved.best_round.components)
    solved.scheduling_metadata["board_metrics"] = dict(board_metrics)
    routing_validation["board_metrics"] = dict(board_metrics)
    print(
        f"  leaf board metrics: util={board_metrics['area_utilization'] * 100:.1f}% "
        f"aspect={board_metrics['aspect_ratio']:.2f} "
        f"bbox_util={board_metrics['bbox_utilization'] * 100:.1f}%"
    )

    # -- Full acceptance evaluation with anchor validation --
    persist_acceptance_cfg = acceptance_config_from_dict(cfg)
    full_acceptance = evaluate_leaf_acceptance(
        validation=routing_validation,
        anchor_validation=anchor_validation,
        config=persist_acceptance_cfg,
    )
    routing_validation["leaf_acceptance_result"] = {
        "accepted": full_acceptance.accepted,
        "rejection_reasons": list(full_acceptance.rejection_reasons),
        "gate_results": dict(full_acceptance.gate_results),
        "drc_summary": dict(full_acceptance.drc_summary),
        "anchor_summary": dict(full_acceptance.anchor_summary),
        "notes": list(full_acceptance.notes),
    }
    # Propagate final acceptance verdict to top-level validation field
    routing_validation["accepted"] = full_acceptance.accepted
    for note in full_acceptance.notes:
        if note.startswith("AREA WARNING"):
            print(f"  {note}")

    canonical_layout = solved.canonical_layout_artifact(cfg)
    canonical_layout["validation"] = routing_validation
    canonical_layout["scheduling_metadata"] = dict(solved.scheduling_metadata or {})
    canonical_layout["failure_summary"] = dict(solved.failure_summary or {})
    extraction = build_leaf_extraction(
        subcircuit=solved.node.definition,
        project_dir=solved.extraction.subcircuit.schematic_path
        and Path(solved.extraction.subcircuit.schematic_path).parent
        or ".",
        internal_nets=solved.extraction.internal_net_names,
        external_nets=solved.extraction.external_net_names,
        local_board_outline=reduced_outline,
        local_translation=_solved_local_translation(solved.extraction),
        internal_trace_count=len(solved.extraction.internal_traces),
        internal_via_count=len(solved.extraction.internal_vias),
        notes=[
            "solved by solve_subcircuits.py",
            f"best_round={solved.best_round.round_index}",
            f"best_seed={solved.best_round.seed}",
            f"best_score={solved.best_round.score:.3f}",
            f"rounds={len(solved.all_rounds)}",
            f"solved_component_count={len(solved.best_round.components)}",
            f"canonical_layout_schema={canonical_layout['schema_version']}",
            f"router={solved.best_round.routing.get('router', 'unknown')}",
            f"accepted={routing_validation.get('accepted', False)}",
            f"failed_round_count={int(solved.failure_summary.get('failed_round_count', 0) or 0)}",
            f"failure_reasons={','.join(solved.failure_summary.get('unique_reasons', []) or ['none'])}",
            f"historically_trivial_candidate={bool(solved.scheduling_metadata.get('historically_trivial_candidate', False))}",
            f"leaf_total_s={float(solved.scheduling_metadata.get('leaf_total_s', 0.0) or 0.0):.3f}",
            f"route_total_s={float(solved.scheduling_metadata.get('route_total_s', 0.0) or 0.0):.3f}",
            f"routing_s={float(solved.scheduling_metadata.get('routing_s', 0.0) or 0.0):.3f}",
            f"size_reduction_attempted={size_reduction.get('attempted', False)}",
            f"size_reduction_passes={size_reduction.get('passes', 0)}",
            f"original_outline_width_mm={original_outline.get('width_mm', solved.extraction.local_state.board_width):.3f}",
            f"original_outline_height_mm={original_outline.get('height_mm', solved.extraction.local_state.board_height):.3f}",
            f"reduced_outline_width_mm={reduced_outline.get('width_mm', solved.extraction.local_state.board_width):.3f}",
            f"reduced_outline_height_mm={reduced_outline.get('height_mm', solved.extraction.local_state.board_height):.3f}",
        ]
        + list(solved.extraction.notes),
    )

    metadata = build_artifact_metadata(
        extraction=extraction,
        config=cfg,
        solver_version="subcircuits-m4-kicad-routing-tools",
    )

    routed_board_path = solved.best_round.routing.get("routed_board_path")
    if routed_board_path:
        metadata.artifact_paths["mini_pcb"] = routed_board_path
    elif solved.best_round.routing.get("reason") == "no_internal_nets":
        # Leaves with no internal nets have no routed board -- use the layout.kicad_pcb instead
        layout_pcb = Path(metadata.artifact_paths.get("layout_pcb", ""))
        if layout_pcb.exists():
            metadata.artifact_paths["mini_pcb"] = str(layout_pcb)
    elif not full_acceptance.accepted:
        # Rejected leaf -- no routed board expected, skip solved_layout persistence below
        pass
    else:
        raise RuntimeError(
            f"Accepted leaf artifact for {solved.instance_path} is missing routed_board_path"
        )

    canonical_layout["original_outline"] = original_outline
    canonical_layout["reduced_outline"] = reduced_outline
    canonical_layout["size_reduction"] = size_reduction
    source_scene = _record_layout_source(solved, solved_layout, solved.best_round.round_index)
    if source_scene:
        canonical_layout["layout_history_source"] = source_scene

    solved_layout_json: str | None = None
    # Persist the canonical solved_layout.json for any leaf with a routed board,
    # not just an accepted one. A best-effort leaf (routed but gate-rejected for
    # residual unconnected) must still serialize so it is discoverable, pinnable
    # and composed -- otherwise the whole leaf is silently dropped and its
    # components stranded off-board. The accepted=False verdict stays recorded in
    # the validation block above.
    has_routed_board = bool(
        solved.best_round.routing.get("routed_board_path")
    ) or solved.best_round.routing.get("reason") == "no_internal_nets"
    if full_acceptance.accepted or has_routed_board:
        solved_layout_json = save_solved_layout_artifact(canonical_layout)
        metadata.artifact_paths["solved_layout_json"] = solved_layout_json

    save_artifact_metadata(metadata)
    metadata.notes = list(metadata.notes) + [
        f"size_reduction_attempted={size_reduction.get('attempted', False)}",
        f"size_reduction_passes={size_reduction.get('passes', 0)}",
        f"outline_reduction_width_mm={size_reduction.get('outline_reduction_mm', {}).get('width_mm', 0.0):.3f}",
        f"outline_reduction_height_mm={size_reduction.get('outline_reduction_mm', {}).get('height_mm', 0.0):.3f}",
        f"outline_reduction_area_mm2={size_reduction.get('outline_reduction_mm', {}).get('area_mm2', 0.0):.3f}",
    ]
    save_artifact_metadata(metadata)

    persist_elapsed_s = round(max(0.0, time.monotonic() - persist_start), 3)
    solved.best_round.timing_breakdown["persist_solution_s"] = persist_elapsed_s

    # Stamp each new round record with the experiment_round it belongs
    # to so the monitor can filter per-parent-round within this run, then
    # merge with any prior rounds carried on solved.prior_rounds (rounds
    # written by earlier parent-round invocations of the same leaf in
    # this run). Cross-run leakage is prevented by the run-start cleanup
    # in experiment_runner._purge_prior_run_artifacts, which wipes prior
    # debug.json before a new invocation begins.
    new_round_dicts: list[dict[str, Any]] = []
    for round_result in solved.all_rounds:
        rec = round_result.to_dict()
        rec["experiment_round"] = int(solved.experiment_round or 0)
        new_round_dicts.append(rec)

    new_indices = {_round_index(r) for r in new_round_dicts}
    merged_rounds = [
        r
        for r in solved.prior_rounds
        if _round_index(r) not in new_indices
    ]
    merged_rounds.extend(new_round_dicts)
    merged_rounds.sort(key=lambda r: int(r.get("round_index", 0) or 0))

    save_debug_payload(
        extraction=extraction,
        metadata=metadata,
        extra={
            "solve_summary": solved.to_dict(),
            "best_round": solved.best_round.to_dict(),
            "all_rounds": merged_rounds,
            "leaf_board_state": extraction_debug_dict(solved.extraction),
            "solved_placement_summary": {
                "component_count": len(solved.best_round.components),
                "components": solved_geometry,
            },
            "best_round_routing": {
                key: value
                for key, value in solved.best_round.routing.items()
                if not key.startswith("_")
            },
            "leaf_acceptance": routing_validation,
            "leaf_acceptance_structured": routing_validation.get("leaf_acceptance_result", {}),
            "round_acceptance": solved.best_round.routing.get("_round_acceptance", {}),
            "leaf_render_diagnostics": solved.best_round.routing.get(
                "render_diagnostics", {}
            ),
            "interface_anchor_validation": anchor_validation,
            "size_reduction": size_reduction,
            "original_outline": original_outline,
            "reduced_outline": reduced_outline,
            "board_metrics": dict(board_metrics),
            "size_reduction_validation": size_reduction.get("validation", {}),
            "canonical_solved_layout": canonical_layout,
            "canonical_solved_layout_path": str(solved_layout_json or ""),
            "timing_breakdown": dict(solved.best_round.timing_breakdown),
            "scheduling_metadata": dict(solved.scheduling_metadata or {}),
            "failure_summary": dict(solved.failure_summary or {}),
        },
    )

    # Snapshot every accepted placement attempt as a pinnable candidate.
    # leaf_routing already wrote round_NNNN_leaf_routed.kicad_pcb per
    # attempt (using the inner round_index, monotonic across experiment
    # rounds). Here we add the matching round_NNNN_solved_layout.json and
    # round_NNNN_metadata.json so pins.list_available_rounds can offer
    # every attempt the user might want to choose -- not just the winner.
    metadata_path = Path(metadata.artifact_paths["metadata_json"])
    artifact_dir = metadata_path.parent
    project_dir_for_layout = Path(extraction.subcircuit.schematic_path).parent
    for round_result in solved.all_rounds:
        round_idx = getattr(round_result, "round_index", None)
        if round_idx is None:
            continue
        # Only snapshot attempts that produced a routed PCB on disk;
        # leaf_routing skips the .kicad_pcb copy when routing failed,
        # so a metadata/layout snapshot without a matching PCB would
        # be useless to the pin picker.
        round_pcb = artifact_dir / f"round_{int(round_idx):04d}_leaf_routed.kicad_pcb"
        if not round_pcb.exists():
            continue
        round_prefix = f"round_{int(round_idx):04d}"

        # Per-attempt solved_layout: re-derive from THIS round's PCB
        # snapshot so the pin operation gets the actual placement of THIS
        # attempt, not whatever state the canonical leaf_routed.kicad_pcb
        # ended up in after subsequent rounds. Without the override,
        # round_to_layout would dereference round_result.routing
        # ["routed_board_path"], which always points to the canonical and
        # has been overwritten by later rounds by the time this loop runs.
        try:
            layout = solved.round_to_layout(
                round_result,
                cfg=cfg,
                routed_board_path_override=round_pcb,
            )
            layout_artifact = build_solved_layout_artifact(
                layout,
                project_dir=project_dir_for_layout,
                source_hash=extraction.subcircuit.id.instance_path,
                config_hash=json.dumps(cfg, sort_keys=True, default=str),
                solver_version="subcircuits-m3-placement",
                notes=[
                    f"round_index={round_idx}",
                    f"seed={getattr(round_result, 'seed', 0)}",
                    f"score={getattr(round_result, 'score', 0.0):.3f}",
                ],
            )
            # A pin may later promote this non-winning board.  Persist the
            # same per-round gate verdict beside the exact board/layout
            # snapshot so diagnostic consumers never have to borrow a later
            # invocation's canonical acceptance record.
            round_validation = dict(round_result.routing.get("validation", {}))
            round_acceptance = round_result.routing.get("_round_acceptance")
            if (
                isinstance(round_acceptance, dict)
                and isinstance(round_acceptance.get("accepted"), bool)
            ):
                # Per-round search omits the winner-level anchor check.
                # A pinnable snapshot must carry both verdicts, not promote
                # a round accepted only by the reduced search-time gate.
                snapshot_acceptance = evaluate_leaf_acceptance(
                    validation=round_validation,
                    anchor_validation=build_anchor_validation(
                        layout.ports, layout.interface_anchors
                    ),
                    config=persist_acceptance_cfg,
                )
                snapshot_verdict = copy.deepcopy(round_acceptance)
                if not snapshot_acceptance.accepted:
                    snapshot_verdict["accepted"] = False
                    snapshot_verdict["rejection_reasons"] = list(
                        snapshot_acceptance.rejection_reasons
                    )
                    snapshot_verdict["gate_results"] = dict(
                        snapshot_acceptance.gate_results
                    )
                    snapshot_verdict["anchor_summary"] = dict(
                        snapshot_acceptance.anchor_summary
                    )
                round_validation["leaf_acceptance_result"] = snapshot_verdict
                round_validation["accepted"] = snapshot_verdict["accepted"]
            else:
                # A snapshot without its contemporaneous gate verdict is not
                # eligible to claim acceptance when manually pinned.
                round_validation["leaf_acceptance_result"] = {
                    "accepted": False,
                    "rejection_reasons": ["round_acceptance_unavailable"],
                    "gate_results": {},
                    "drc_summary": {},
                    "notes": ["round acceptance record unavailable"],
                }
                round_validation["accepted"] = False
            layout_artifact["validation"] = round_validation
            source_scene = _record_layout_source(solved, layout, round_idx)
            if source_scene:
                layout_artifact["layout_history_source"] = source_scene
            (artifact_dir / f"{round_prefix}_solved_layout.json").write_text(
                json.dumps(layout_artifact, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as exc:
            # Per-attempt snapshot is non-critical; don't block the
            # canonical save if one attempt's layout build fails.
            print(
                f"  WARNING: per-attempt layout snapshot failed for "
                f"round_index={round_idx}: {exc}"
            )
            continue

        # metadata.json is essentially per-leaf (interface ports, paths,
        # notes -- doesn't vary per attempt), but the pin operation
        # requires a file at the round_NNNN prefix to consider the
        # snapshot complete. Copy the canonical metadata under each
        # accepted round_index.
        canonical_metadata = artifact_dir / "metadata.json"
        if canonical_metadata.exists():
            shutil.copy2(
                canonical_metadata, artifact_dir / f"{round_prefix}_metadata.json"
            )

    # Trim losing rounds' heavy diagnostic artifacts (per-round render
    # PNGs, DRC JSON/reports) to shrink .experiments/. Keeps every round's
    # .kicad_pcb (the manual-pin path in pins.py reads losing rounds'
    # boards) and small metadata JSON. Gated off by
    # keep_all_round_artifacts for debug runs that want everything.
    _trim_summary = trim_losing_round_diagnostics(
        artifact_dir,
        solved.best_round.round_index,
        cfg,
    )
    if _trim_summary.get("trimmed"):
        print(
            f"  trimmed {_trim_summary['trimmed']} losing-round "
            f"diagnostic files (kept {_trim_summary['kept']})"
        )

    return metadata.to_dict()


def _persisted_results(
    results: list[SolvedLeafSubcircuit], persisted: list[dict[str, Any]]
) -> list[tuple[SolvedLeafSubcircuit, dict[str, Any]]]:
    """Pair persisted artifacts with the leaf that produced each one."""
    by_path = {item["instance_path"]: item for item in persisted}
    return [
        (solved, by_path[solved.instance_path])
        for solved in results
        if solved.instance_path in by_path
    ]


def _print_human_summary(
    results: list[SolvedLeafSubcircuit], persisted: list[dict[str, Any]]
) -> None:
    print("=== Leaf Subcircuit Solve ===")
    pairs = _persisted_results(results, persisted)
    print(f"leaf_subcircuits : {len(pairs)}")
    print()

    for solved, metadata in pairs:
        best = solved.best_round
        print(f"- {solved.sheet_name} [{solved.instance_path}]")
        print(f"  best_score    : {best.score:.2f}")
        print(f"  best_round    : {best.round_index}")
        print(f"  best_seed     : {best.seed}")
        print(
            f"  local_size_mm : "
            f"{solved.extraction.local_state.board_width:.1f} x "
            f"{solved.extraction.local_state.board_height:.1f}"
        )
        print(f"  internal_nets : {len(solved.extraction.internal_net_names)}")
        print(f"  external_nets : {len(solved.extraction.external_net_names)}")
        print(f"  traces        : {len(solved.extraction.internal_traces)}")
        print(f"  vias          : {len(solved.extraction.internal_vias)}")
        print(f"  routed        : {best.routed}")
        print(f"  route_traces  : {best.routing.get('traces', 0)}")
        print(f"  route_vias    : {best.routing.get('vias', 0)}")
        print(f"  metadata_json : {metadata['artifact_paths']['metadata_json']}")
        print(f"  debug_json    : {metadata['artifact_paths']['debug_json']}")
        print()


def _json_summary(
    results: list[SolvedLeafSubcircuit],
    persisted: list[dict[str, Any]],
    imported: list[dict[str, Any]] | None = None,
    decisions: dict[str, Any] | None = None,
    catalogue: list[dict] | None = None,
) -> dict[str, Any]:
    pairs = _persisted_results(results, persisted)
    return {
        "leaf_subcircuits": len(pairs) + len(imported or []),
        "results": [
            {
                "solved": solved.to_dict(),
                "artifact_metadata": metadata,
            }
            for solved, metadata in pairs
        ] + [
            {
                "solved": {
                    "sheet_name": metadata["sheet_name"], "instance_path": metadata["instance_path"],
                    "rounds": [], "qualified_reuse": metadata["qualified_reuse"],
                },
                "artifact_metadata": metadata,
            }
            for metadata in imported or []
        ],
        "qualified_reuse": decisions or {},
        "qualified_catalogue": catalogue or [],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve leaf subcircuits with local placement search"
    )
    parser.add_argument(
        "schematic",
        help="Top-level .kicad_sch file",
    )
    parser.add_argument(
        "--pcb",
        help="Optional .kicad_pcb file (defaults to schematic stem with .kicad_pcb)",
    )
    parser.add_argument(
        "--config",
        help="Optional JSON config file to merge on top of default/project config",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=6,
        help="Placement-search rounds per leaf subcircuit (default: 6)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base RNG seed for leaf solve search (default: 0)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Restrict solving to a specific leaf by sheet name, sheet file, or instance path",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary instead of human-readable text",
    )
    parser.add_argument(
        "--route",
        action="store_true",
        help="Run the autorouter after placement to route internal leaf nets",
    )
    parser.add_argument(
        "--placement-route-variants",
        action="store_true",
        help="Use routed-search placement round variants without enabling routing",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel workers for solving independent leaf subcircuits at the same hierarchy level (0 = auto-select)",
    )
    parser.add_argument(
        "--leaf-order",
        action="append",
        default=[],
        help="Preferred leaf solve order by sheet name, sheet file, or instance path; may be repeated",
    )
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Reduce nonessential render diagnostics for faster smoke-test verification while preserving canonical board artifacts",
    )
    parser.add_argument(
        "--experiment-round",
        type=int,
        default=0,
        help="Autoexperiment parent round this solve run belongs to. Stamped onto each leaf round record so the monitor can filter per-parent-round. 0 = standalone/unknown.",
    )
    return parser.parse_args(argv)


def _solve_leaf_worker(
    args: tuple,
) -> tuple[str, SolvedLeafSubcircuit | None, dict[str, Any] | None]:
    node, full_state, cfg, rounds, base_seed, route, experiment_round, history_descriptor = args
    try:
        solved = _solve_leaf_subcircuit(
            node=node,
            full_state=full_state,
            cfg=cfg,
            rounds=rounds,
            base_seed=base_seed,
            route=route,
            experiment_round=experiment_round,
            history_descriptor=history_descriptor,
        )
        return (node.id.instance_path, solved, None)
    except Exception as exc:
        return (
            node.id.instance_path,
            None,
            {
                "sheet_name": node.id.sheet_name,
                "instance_path": node.id.instance_path,
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    top_schematic = Path(args.schematic).resolve()

    if not top_schematic.exists():
        print(f"error: schematic not found: {top_schematic}", file=sys.stderr)
        return 2
    if top_schematic.suffix != ".kicad_sch":
        print(
            f"error: expected a .kicad_sch file, got: {top_schematic}",
            file=sys.stderr,
        )
        return 2

    pcb_path = (
        Path(args.pcb).resolve() if args.pcb else _default_pcb_path(top_schematic)
    )
    if not pcb_path.exists():
        print(f"error: pcb not found: {pcb_path}", file=sys.stderr)
        return 2

    try:
        cfg = _load_config(args.config, project_dir=top_schematic.parent)
        cfg["pcb_path"] = str(pcb_path)
        if args.placement_route_variants:
            cfg["placement_route_variants"] = True
        if args.fast_smoke:
            cfg["subcircuit_fast_smoke_mode"] = True
            cfg["subcircuit_render_pre_route_board_views"] = False
            cfg["subcircuit_render_routed_board_views"] = False
            cfg["subcircuit_render_pre_route_drc_overlay"] = False
            cfg["subcircuit_render_routed_drc_overlay"] = False
            cfg["subcircuit_write_pre_route_drc_json"] = False
            cfg["subcircuit_write_routed_drc_json"] = False
            cfg["subcircuit_write_pre_route_drc_report"] = False
            cfg["subcircuit_write_routed_drc_report"] = True
            cfg["subcircuit_build_comparison_contact_sheet"] = False
            cfg["leaf_fast_smoke_route_rounds"] = 1
        graph = parse_hierarchy(
            project_dir=top_schematic.parent,
            top_schematic=top_schematic,
        )
        board_state = _load_board_state(pcb_path, cfg)
        leaves = _leaf_nodes(graph, args.only, args.leaf_order)
        if not leaves:
            print("error: no matching leaf subcircuits found", file=sys.stderr)
            return 1

        project_dir = top_schematic.parent
        library = LeafLibrary.from_env()
        from kicraft.autoplacer.brain.pins import read_pins, unpin_leaf

        experiments = project_dir / ".experiments"
        old_pins = read_pins(experiments)["pinned_leaves"]
        requests, request_error = read_requests(project_dir, pcb_path, top_schematic)
        if not args.route:
            requests, request_error = {}, "independent routing not requested"
        entries, catalogue = discover(library, requests)
        if catalogue:
            for item in catalogue:
                print(f"[qualified-leaf] {item['status']} {item['entry']}: {item['reason']}")
        imported = []
        pending = []
        decisions = {}
        for node in leaves:
            path = node.id.instance_path
            request = requests.get(path, {})
            decision = {"status": "not_eligible", "reason": request.get("reason") or request_error or
                        "no checked block contract for this leaf", "local_solve_performed": False}
            decisions[path] = decision
            if "contract" in request:
                decision.update(status="miss", reason="no compatible qualified entry", identity=request["identity"])
                for leaf, entry in entries.get(request["identity"], ()):
                    try:
                        metadata = materialize_qualified_leaf(leaf, entry, request, node, board_state, project_dir, cfg)
                    except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError) as exc:
                        reason = f"instance could not preserve qualified layout: {exc}"
                        catalogue.append({"status": "rejected_instance", "entry": leaf.slug, "reason": reason})
                        decision["reason"] = reason
                        continue
                    imported.append(metadata)
                    decisions[path] = metadata["qualified_reuse"]
                    break
            if decisions[path]["status"] != "reused":
                pending.append(node)
                leaf_key = Path(resolve_artifact_paths(project_dir, node.id).artifact_dir).name
                if str(old_pins.get(leaf_key, {}).get("source", "")).startswith("qualified:"):
                    unpin_leaf(experiments, leaf_key)
            print(f"[qualified-leaf] {node.id.sheet_name}: {decisions[path]['status']} "
                  f"{decisions[path].get('entry') or decisions[path].get('reason', '')}")

        # Identical-leaf reuse (docs/plans/identical-leaf-reuse-plan.md): group
        # structurally-identical leaves (repeated channels) so the search runs
        # ONCE per class; each sibling reuses the representative's geometry
        # verbatim (its own refs/nets). Only representatives are solved below;
        # siblings are materialized from the representative's artifacts after
        # persistence. Kill switch: cfg['leaf_replication'].
        # Independently qualify every eligible miss. An identical leaf in this
        # run may have very different electrical/fab constraints from its sibling;
        # keep ordinary within-project replication for the remaining blocks.
        qualified_misses = [n for n in pending if "contract" in requests.get(n.id.instance_path, {})]
        ordinary = [n for n in pending if "contract" not in requests.get(n.id.instance_path, {})]
        leaf_groups = [LeafGroup(n) for n in qualified_misses] + plan_leaf_replication(ordinary, board_state, cfg)
        pending_order = {node.id.instance_path: i for i, node in enumerate(pending)}
        leaf_groups.sort(key=lambda group: pending_order[group.representative.id.instance_path])
        representatives = [group.representative for group in leaf_groups]
        _sibling_total = sum(len(group.members) for group in leaf_groups)
        if _sibling_total:
            _class_count = sum(1 for group in leaf_groups if group.members)
            print(
                f"[leaf-replication] {_sibling_total} identical leaf(s) across "
                f"{_class_count} class(es) reuse a representative; solving "
                f"{len(representatives)} of {len(leaves)} leaves"
            )

        solved_results: list[SolvedLeafSubcircuit] = []
        persisted: list[dict[str, Any]] = []
        failed_by_path: dict[str, dict[str, Any]] = {}

        requested_workers = int(args.workers or 0)
        available_cpus = max(1, int(os.cpu_count() or 1))
        if requested_workers > 0:
            worker_count = max(1, requested_workers)
        else:
            worker_count = min(len(representatives), max(1, available_cpus - 1))
        rounds = max(1, args.rounds)

        experiment_round = int(getattr(args, "experiment_round", 0) or 0)
        history_descriptor = HistoryDescriptor.from_env()

        if worker_count == 1 or len(representatives) <= 1:
            for index, node in enumerate(representatives):
                try:
                    solved = _solve_leaf_subcircuit(
                        node=node,
                        full_state=board_state,
                        cfg=cfg,
                        rounds=rounds,
                        base_seed=args.seed + index * 1009,
                        route=args.route,
                        experiment_round=experiment_round,
                        history_descriptor=history_descriptor,
                    )
                    solved_results.append(solved)
                except Exception as exc:
                    failed_by_path[node.id.instance_path] = {
                        "sheet_name": node.id.sheet_name,
                        "instance_path": node.id.instance_path,
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    }
                    print(
                        f"warning: leaf solve failed for {node.id.instance_path}: {exc}",
                        file=sys.stderr,
                    )
        else:
            ctx = mp.get_context("spawn")
            worker_args = [
                (
                    node,
                    board_state,
                    cfg,
                    rounds,
                    args.seed + index * 1009,
                    args.route,
                    experiment_round,
                    history_descriptor,
                )
                for index, node in enumerate(representatives)
            ]
            solved_by_path: dict[str, SolvedLeafSubcircuit] = {}
            infrastructure_failure: Exception | None = None
            try:
                with ProcessPoolExecutor(
                    max_workers=min(worker_count, len(worker_args)),
                    mp_context=ctx,
                ) as pool:
                    future_map = {
                        pool.submit(_solve_leaf_worker, item): item[0].id.instance_path
                        for item in worker_args
                    }
                    for future in as_completed(future_map):
                        instance_path = future_map[future]
                        try:
                            solved_path, solved, failure = future.result()
                        except Exception as exc:
                            infrastructure_failure = exc
                            print(
                                "warning: parallel leaf worker infrastructure failure: "
                                f"{instance_path}: {exc}",
                                file=sys.stderr,
                            )
                            continue
                        if failure is not None:
                            failed_by_path[solved_path] = dict(failure)
                            print(
                                "warning: parallel leaf solve failed for "
                                f"{solved_path}: {failure.get('error', 'unknown_error')}",
                                file=sys.stderr,
                            )
                            continue
                        if solved is not None:
                            solved_by_path[solved.instance_path] = solved
            except Exception as exc:
                infrastructure_failure = exc
                print(
                    "warning: parallel leaf solve infrastructure failed; preserving completed results where possible: "
                    f"{exc}",
                    file=sys.stderr,
                )

            if infrastructure_failure is not None:
                for index, node in enumerate(representatives):
                    if node.id.instance_path in solved_by_path:
                        continue
                    try:
                        solved = _solve_leaf_subcircuit(
                            node=node,
                            full_state=board_state,
                            cfg=cfg,
                            rounds=rounds,
                            base_seed=args.seed + index * 1009,
                            route=args.route,
                            experiment_round=experiment_round,
                            history_descriptor=history_descriptor,
                        )
                        solved_by_path[solved.instance_path] = solved
                    except Exception as exc:
                        failed_by_path[node.id.instance_path] = {
                            "sheet_name": node.id.sheet_name,
                            "instance_path": node.id.instance_path,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "recovery_mode": "serial_after_parallel_infrastructure_failure",
                        }

            solved_results = [
                solved_by_path[node.id.instance_path]
                for node in representatives
                if node.id.instance_path in solved_by_path
            ]

        # Replication fallback: if a class's representative failed to solve, its
        # siblings have no geometry to reuse -- solve them independently this
        # invocation (identical circuits usually fail identically, but a fresh
        # seed may differ, and this preserves today's partial-round resilience).
        _solved_ips = {solved.instance_path for solved in solved_results}
        _fallback_nodes = [
            member
            for group in leaf_groups
            if group.members
            and group.representative.id.instance_path not in _solved_ips
            for (member, _rm, _nm) in group.members
        ]
        for offset, node in enumerate(_fallback_nodes):
            try:
                solved_results.append(
                    _solve_leaf_subcircuit(
                        node=node,
                        full_state=board_state,
                        cfg=cfg,
                        rounds=rounds,
                        base_seed=args.seed + (len(representatives) + offset) * 1009,
                        route=args.route,
                        experiment_round=experiment_round,
                    )
                )
            except Exception as exc:
                failed_by_path[node.id.instance_path] = {
                    "sheet_name": node.id.sheet_name,
                    "instance_path": node.id.instance_path,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "recovery_mode": "independent_solve_after_representative_failure",
                }
                print(
                    f"warning: replication fallback solve failed for "
                    f"{node.id.instance_path}: {exc}",
                    file=sys.stderr,
                )

        # Persist every leaf that completed, even when the round as a whole
        # will be reported as failed. The Monitor tab needs per-leaf data to
        # show which leaves succeeded vs. which failed; without this,
        # partially-failed rounds appear as completely empty in the UI.
        for solved in solved_results:
            try:
                metadata = _persist_solution(solved, cfg)
                path = solved.instance_path
                decision = decisions[path]
                decision["local_solve_performed"] = True
                request = requests.get(path, {})
                if "contract" in request:
                    try:
                        publication = qualify_and_publish(library, request, metadata, solved.best_round.round_index)
                    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
                        decision.update(status="qualification_failed", reason=str(exc))
                    else:
                        # Compose the exact published board even for its first
                        # project, not the pre-normalization search snapshot.
                        leaf = library.find(publication["entry"])
                        if leaf is None:
                            raise RuntimeError("qualified leaf became undiscoverable before its first installation")
                        metadata = materialize_qualified_leaf(
                            leaf, validate_entry(leaf), request, solved.node, board_state, project_dir, cfg,
                            publication=publication,
                        )
                        decision = decisions[path] = metadata["qualified_reuse"]
                        print(f"[qualified-leaf] {solved.sheet_name}: {decision['status']} {decision['entry']}")
                        persisted.append(metadata)
                        continue
                    print(f"[qualified-leaf] {solved.sheet_name}: {decision['status']} "
                          f"{decision.get('entry') or decision.get('reason', '')}")
                metadata["qualified_reuse"] = decision
                metadata_path = Path(metadata["artifact_paths"]["metadata_json"])
                atomic_write_text(metadata_path, json.dumps(metadata, indent=2, sort_keys=True) + "\n")
                for snapshot in metadata_path.parent.glob("round_[0-9]*_metadata.json"):
                    old = json.loads(snapshot.read_text(encoding="utf-8"))
                    old["qualified_reuse"] = decision
                    atomic_write_text(snapshot, json.dumps(old, indent=2, sort_keys=True) + "\n")
                persisted.append(metadata)
            except Exception as exc:
                failed_by_path[solved.instance_path] = {
                    "sheet_name": solved.sheet_name,
                    "instance_path": solved.instance_path,
                    "error": f"persist failed: {exc}",
                    "error_type": type(exc).__name__,
                }
                print(
                    f"warning: leaf persist failed for {solved.instance_path}: {exc}",
                    file=sys.stderr,
                )

        # Materialize each identical sibling from its representative's persisted
        # geometry (refs/nets remapped, layout verbatim). Only reps whose class
        # solved+persisted here get replicated; a failed rep's members were
        # solved independently in the fallback above (so they're not members of
        # any group we reach here with a live rep).
        import dataclasses as _dataclasses

        _rep_meta_by_ip = {
            str(meta.get("instance_path", "")): meta for meta in persisted
        }
        _rep_solved_by_ip = {solved.instance_path: solved for solved in solved_results}
        for group in leaf_groups:
            if not group.members:
                continue
            rep_ip = group.representative.id.instance_path
            rep_meta = _rep_meta_by_ip.get(rep_ip)
            rep_solved = _rep_solved_by_ip.get(rep_ip)
            if rep_meta is None or rep_solved is None:
                continue  # representative failed -> members handled by fallback
            for sib_node, ref_map, net_map in group.members:
                try:
                    sib_meta = materialize_sibling(
                        rep_meta, sib_node, ref_map, net_map
                    )
                    sib_decision = decisions[sib_node.id.instance_path]
                    sib_decision.update(status="replicated_within_project", local_solve_performed=False)
                    sib_meta["qualified_reuse"] = sib_decision
                    atomic_write_text(Path(sib_meta["artifact_paths"]["metadata_json"]),
                                      json.dumps(sib_meta, indent=2, sort_keys=True) + "\n")
                    persisted.append(sib_meta)
                    solved_results.append(
                        _dataclasses.replace(rep_solved, node=sib_node)
                    )
                    print(
                        f"  [leaf-replication] {sib_node.id.sheet_name} reuses "
                        f"{group.representative.id.sheet_name} geometry "
                        f"({len(ref_map)} refs remapped)"
                    )
                except Exception as exc:
                    failed_by_path[sib_node.id.instance_path] = {
                        "sheet_name": sib_node.id.sheet_name,
                        "instance_path": sib_node.id.instance_path,
                        "error": f"replication failed: {exc}",
                        "error_type": type(exc).__name__,
                    }
                    print(
                        f"warning: leaf replication failed for "
                        f"{sib_node.id.instance_path}: {exc}",
                        file=sys.stderr,
                    )

    except Exception as exc:
        print(f"error: failed to solve subcircuits: {exc}", file=sys.stderr)
        return 1

    if failed_by_path:
        for path, failure in failed_by_path.items():
            if path in decisions:
                decisions[path].update(status="local_solve_failed", reason=failure["error"], local_solve_performed=True)
        failure_lines = [
            f"{item.get('instance_path', path)}:{item.get('error', 'unknown_error')}"
            for path, item in sorted(failed_by_path.items())
        ]
        print(
            "error: leaf solve failures (successful leaves persisted): "
            + "; ".join(failure_lines),
            file=sys.stderr,
        )
        # Still emit JSON summary so autoexperiment can ingest partial results.
        if args.json:
            payload = json.dumps(
                _json_summary(solved_results, persisted, imported, decisions, catalogue), indent=2, default=str
            )
            print("===SOLVE_SUBCIRCUITS_JSON_START===")
            print(payload)
            print("===SOLVE_SUBCIRCUITS_JSON_END===")
        return 1

    if args.json:
        payload = json.dumps(
            _json_summary(solved_results, persisted, imported, decisions, catalogue), indent=2, default=str
        )
        print("===SOLVE_SUBCIRCUITS_JSON_START===")
        print(payload)
        print("===SOLVE_SUBCIRCUITS_JSON_END===")
        return 0

    _print_human_summary(solved_results, persisted)
    for metadata in imported:
        print(f"- {metadata['sheet_name']}: reused {metadata['qualified_reuse']['entry']} (local solve bypassed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
