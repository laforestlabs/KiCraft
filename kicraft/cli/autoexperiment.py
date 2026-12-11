#!/usr/bin/env python3
"""Hierarchical autoexperiment orchestrator for the subcircuit pipeline.

This replaces the legacy whole-board mutate/place/route experiment loop with a
clean bottom-up hierarchical runner.

Design goals:
- no legacy whole-board routing path
- no fallback to the old flat pipeline
- drive only the subcircuit leaf-first flow
- emit machine-readable progress for the Experiment Manager GUI
- preserve visual artifacts for both leaf and top-level progression
- keep the CLI simple and stable

High-level flow per round:
1. solve routed leaf subcircuits with `solve_subcircuits.py`
2. inspect accepted leaf artifacts under `.experiments/subcircuits/`
3. compose and route the parent/top-level board with `compose_subcircuits.py`
4. score the round from accepted artifact quality and hierarchy coverage
5. keep the best round and publish live status / JSONL events / frame metadata

This file intentionally drives only the hierarchical subcircuit
leaf-first composition and routing pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE
from kicraft.proc_tree import kill_tree
from kicraft.autoplacer.config import (
    CONFIG_SEARCH_SPACE,
    DEFAULT_CONFIG,
    discover_project_config,
    enforce_param_constraints,
    jsonable_config_value,
    load_project_config,
    normalize_bounds,
)
from kicraft.cli._round_scheduler import (  # noqa: F401 (streaks re-exported for tests)
    Finalize,
    LEAF_PHASE_DEADLINE_ENV,
    RoundPlan,
    RoundScheduler,
    _RC_LEAF_FAILURE,
    _update_quality_streak,
    _update_terminal_failure_streak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
# Repo root: this file is <repo>/kicraft/cli/autoexperiment.py, so the repo is
# SCRIPT_DIR.parents[1]. Used ONLY to auto-detect default project files for the
# standalone autoexperiment CLI (the tuner imports functions from this module and
# never relies on these defaults). The old parents[4] assumed a deep install path
# and raised IndexError at import on a shallow checkout like /data/KiCraft (the
# tuning container) -- and even on a deep path it resolved to "/", finding nothing.
# parents[1] exists at any depth and yields the same empty default on real installs.
PROJECT_DIR = SCRIPT_DIR.parents[1]

def _detect_project_files(project_dir):
    """Auto-detect KiCad project files from directory."""
    pro_files = list(project_dir.glob("*.kicad_pro"))
    if pro_files:
        stem = pro_files[0].stem
        return project_dir / f"{stem}.kicad_sch", project_dir / f"{stem}.kicad_pcb"
    return None, None


DEFAULT_SCHEMATIC, DEFAULT_PCB = _detect_project_files(PROJECT_DIR)
_RC_LEAF_PHASE_TIMEOUT = 124


@dataclass
class HierarchyRound:
    round_num: int
    seed: int
    mode: str
    score: float
    kept: bool
    duration_s: float
    leaf_total: int = 0
    leaf_accepted: int = 0
    parent_composed: bool = False
    parent_routed: bool = False
    accepted_trace_count: int = 0
    accepted_via_count: int = 0
    latest_stage: str = ""
    details: str = ""
    artifact_root: str = ""
    parent_output_json: str = ""
    leaf_names: list[str] = field(default_factory=list)
    accepted_leaf_names: list[str] = field(default_factory=list)
    score_breakdown: dict[str, float] = field(default_factory=dict)
    score_notes: list[str] = field(default_factory=list)
    # Functional tier produced by _score_round:
    #   "partial_leaves" | "not_routed" | "functional"
    tier: str = ""
    improvement_vs_best: float = 0.0
    timing_breakdown: dict[str, float] = field(default_factory=dict)
    leaf_timing_summary: dict[str, Any] = field(default_factory=dict)
    # Per-round leaf score summary (avg/min/max + per-leaf scores). The
    # GUI parent-score chart falls back to plotting avg leaf score when
    # parent_routed is uniformly False (e.g. --leaves-only mode), since
    # the parent score is a meaningless 20.0 fallback in that case.
    leaf_score_summary: dict[str, Any] = field(default_factory=dict)
    routed_tradeoff: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=False)


def _check_stop_request(work_dir: Path) -> bool:
    return (work_dir / "stop.now").exists()


def _request_stop(work_dir: Path) -> None:
    (work_dir / "stop.now").touch()


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


def _format_mmss(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    # Atomic write: tmp + os.replace. The GUI polls status JSON during long
    # subprocesses and previously caught partial/truncated writes mid-flush,
    # which surfaced as stuck or toggling clock counters when the frontend
    # re-anchored against a stale read.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _timing_now() -> float:
    return time.monotonic()


def _record_timing(
    timing_breakdown: dict[str, float],
    key: str,
    start_ts: float,
) -> float:
    elapsed_s = round(max(0.0, time.monotonic() - start_ts), 3)
    timing_breakdown[key] = elapsed_s
    return elapsed_s


def _format_timing_breakdown(timing_breakdown: dict[str, float]) -> str:
    if not timing_breakdown:
        return "timing=unavailable"
    ordered_items = sorted(timing_breakdown.items())
    return "timing=" + ", ".join(f"{key}={value:.3f}s" for key, value in ordered_items)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


# Preserve the bounded abort policy for genuine router exceptions and failed
# pre-route legality repair. Neither an exception nor an exhausted deadline
# establishes geometric infeasibility; retain the actual cause rather than
# claiming it.
_TERMINAL_LEAF_FAILURE_REASONS = frozenset({
    "routing_exception", "leaf_pre_stamp_legality_repair",
    # NOT here: "routing_timeout". A router KILLED AT ITS DEADLINE is the same
    # "merely SLOW" signal as "leaf_solve_deadline" (solve_subcircuits raises
    # the two apart since self-eval 2026-09-15): twelve consecutive 120 s
    # deadlines used to arrive as "routing_exception", match this set, and
    # abort the run as an engine failure (rc6) before the verify gate could
    # report what the board actually was (run_10 r1).
    # NOT here: "leaf_solve_deadline". A deadline expiry means the leaf was
    # merely SLOW, never that it is structurally unroutable -- the ladder jumps
    # to the reserved seed-bbox fallback on deadline (N1) and a later outer
    # round with mutated params may still accept the leaf. Classifying it
    # structural aborted whole builds that were fab-ready in baseline
    # (run_01 rc-lowpass-bnc, self-eval 2026-07-11 plan N1).
})
_LEAF_UNROUTABLE_RE = re.compile(
    r"No accepted routed leaf artifact produced for (\S+) after .*?: "
    r"([a-z_,]+)\s*$"
)
def _terminal_leaf_failures(solve_stderr: str) -> dict[str, list[str]]:
    """Terminal execution/legality failures, {leaf_path: observed reasons}.

    Parses solve_subcircuits' terminal "No accepted routed leaf artifact
    produced for <path> after N round(s) across M canvas attempt(s) (...):
    <reasons>" lines and keeps only those whose reason set intersects
    :data:`_TERMINAL_LEAF_FAILURE_REASONS`.
    """
    out: dict[str, list[str]] = {}
    for line in solve_stderr.splitlines():
        m = _LEAF_UNROUTABLE_RE.search(line)
        if not m:
            continue
        reasons = [r for r in m.group(2).split(",") if r]
        if any(r in _TERMINAL_LEAF_FAILURE_REASONS for r in reasons):
            out[m.group(1)] = reasons
    return out


def _quality_rejected_leaves(solve_stderr: str) -> dict[str, list[str]]:
    """Leaves whose routed result failed a bounded-retry gate --
    illegal_routed_geometry, routed_drc_rejection, unconnected>0, or a router
    deadline (``routing_timeout``: a deadline is retried, never aborted --
    see :data:`_TERMINAL_LEAF_FAILURE_REASONS`).
    ``{leaf_path: sorted_reasons}``. Execution/legality failures abort separately;
    CAN improve across rounds, so they only stop after a non-improving streak.
    """
    out: dict[str, list[str]] = {}
    for line in solve_stderr.splitlines():
        m = _LEAF_UNROUTABLE_RE.search(line)
        if not m:
            continue
        reasons = sorted(r for r in m.group(2).split(",") if r)
        if reasons and not any(r in _TERMINAL_LEAF_FAILURE_REASONS for r in reasons):
            out[m.group(1)] = reasons
    return out


def _run_command(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_s: float | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    if timeout_s is None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
        return proc.returncode, proc.stdout, proc.stderr
    if timeout_s <= 0:
        return _RC_LEAF_PHASE_TIMEOUT, "", "warning: leaf phase wall budget expired before launch"
    with subprocess.Popen(
        cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # A router or pool worker may have detached into a different
            # process group. Kill the owned tree, not just the Python driver.
            kill_tree(proc.pid)
            stdout, stderr = proc.communicate()
            return _RC_LEAF_PHASE_TIMEOUT, stdout, stderr + "\nwarning: leaf phase wall budget expired"
        return proc.returncode, stdout, stderr


def _discover_artifact_dirs(project_dir: Path) -> list[Path]:
    root = project_dir / ".experiments" / "subcircuits"
    if not root.exists():
        return []
    result: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "metadata.json").exists() and (
            child / "solved_layout.json"
        ).exists():
            result.append(child)
    return result


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _leaf_acceptance_config_for(solved_layout: dict[str, Any]):
    """The leaf's own acceptance thresholds, recovered from its artifact.

    ``solved_layout.json`` embeds the solve config as JSON in ``config_hash``
    (the same recovery ``_auto_pin_best_leaves`` uses), so the gate can be
    re-evaluated with exactly the thresholds the solve ran under. With no
    recoverable config the project defaults apply -- which keep the strict
    ``leaf_acceptance_max_unconnected = 0``; the dataclass bare default is
    ``None`` (gate skipped), and a missing artifact field must not silently
    disable the gate.
    """
    from kicraft.autoplacer.brain.leaf_acceptance import acceptance_config_from_dict

    raw = solved_layout.get("config_hash")
    if isinstance(raw, str) and raw.strip():
        try:
            cfg = json.loads(raw)
        except ValueError:
            cfg = None
        if isinstance(cfg, dict):
            return acceptance_config_from_dict(cfg)
    from kicraft.autoplacer.config import DEFAULT_CONFIG

    return acceptance_config_from_dict(DEFAULT_CONFIG)


def _leaf_gate_accepted(
    validation: dict[str, Any], solved_layout: dict[str, Any] | None = None
) -> bool:
    """The leaf acceptance gate's verdict for a persisted validation block.

    ``solved_layout.json``'s ``validation.accepted`` was historically only
    ``validate_routed_board``'s geometry verdict, which deliberately does not
    judge unconnected nets. ``solve_subcircuits._persist_solution`` now stores
    the contemporaneous per-round gate verdict in every pinnable layout
    snapshot; ``pins.pin_leaf`` carries it into canonical diagnostics.

    Re-deriving remains a fail-safe for retained snapshots created before that
    custody record existed. It is correct for freshly persisted leaves and
    avoids treating raw routing validation as a fabrication gate pass.
    """
    persisted = validation.get("leaf_acceptance_result")
    if isinstance(persisted, dict) and "accepted" in persisted:
        return bool(persisted.get("accepted"))
    try:
        from kicraft.autoplacer.brain.leaf_acceptance import (
            evaluate_leaf_acceptance,
        )

        anchor = validation.get("anchor_summary")
        config = _leaf_acceptance_config_for(solved_layout or {})
        return bool(
            evaluate_leaf_acceptance(
                validation, anchor if isinstance(anchor, dict) else {}, config
            ).accepted
        )
    except Exception:
        # A malformed block must not crash the search; fall back to the
        # persisted verdict (the pre-existing behaviour).
        return validation.get("accepted") is True


def _accepted_leaf_artifacts(project_dir: Path) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    for artifact_dir in _discover_artifact_dirs(project_dir):
        solved_layout_path = artifact_dir / "solved_layout.json"
        metadata_path = artifact_dir / "metadata.json"
        try:
            solved_layout = _load_json(solved_layout_path)
            metadata = _load_json(metadata_path)
        except Exception:
            continue

        validation = solved_layout.get("validation", {})
        reuse = metadata.get("qualified_reuse") or {}
        if reuse.get("status") in {"reused", "published", "already_published"}:
            from kicraft.leaf_library.qualification import verify_installed_instance

            try:
                verify_installed_instance(artifact_dir, reuse)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"  rejected qualified leaf: {artifact_dir.name} ({exc})")
                continue
        if _leaf_gate_accepted(validation, solved_layout):
            accepted.append(
                {
                    "artifact_dir": str(artifact_dir),
                    "sheet_name": solved_layout.get(
                        "sheet_name", metadata.get("sheet_name", "")
                    ),
                    "instance_path": solved_layout.get("instance_path", ""),
                    "trace_count": len(solved_layout.get("traces", [])),
                    "via_count": len(solved_layout.get("vias", [])),
                    "validation": validation,
                    "metadata": metadata,
                    "solved_layout": solved_layout,
                }
            )
    return accepted

def _convergence_inputs(project_dir: Path, config_path: str | None) -> str:
    """Fingerprint source and project inputs, never generated experiment outputs."""
    digest = hashlib.sha256()
    source_root = PROJECT_DIR / "kicraft"
    paths = {
        path for path in source_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and path.suffix in {".py", ".json", ".yaml", ".yml", ".kicad_mod", ".kicad_sym"}
    }
    project_suffixes = {".kicad_sch", ".kicad_pcb", ".kicad_pro", ".kicad_dru", ".kicad_mod", ".kicad_sym"}
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [name for name in dirs if name != ".experiments"]
        paths.update(Path(root) / name for name in files if Path(name).suffix in project_suffixes)
    if config_path:
        paths.add(Path(config_path))
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(b"\0")
        try:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            return ""
    return digest.hexdigest()


def _convergence_unit(artifact: dict[str, Any], round_index: int) -> tuple[str, ...] | None:
    """Bind a selected accepted PCB/layout/metadata to their exact snapshots."""
    directory = Path(artifact["artifact_dir"])
    token = f"round_{round_index:04d}_"
    try:
        validation = artifact["solved_layout"]["validation"]
        verdict = validation["leaf_acceptance_result"]
        if verdict.get("accepted") is not True:
            return None
        hashes = []
        for filename in ("leaf_routed.kicad_pcb", "metadata.json", "solved_layout.json"):
            canonical = (directory / filename).read_bytes()
            snapshot = (directory / (token + filename)).read_bytes()
            if canonical != snapshot:
                return None
            hashes.append(hashlib.sha256(canonical).hexdigest())
        return (str(directory), str(round_index), *hashes)
    except (OSError, KeyError, TypeError, AttributeError):
        return None


def _reusable_leaf_paths(
    project_dir: Path, units: dict[str, tuple[str, ...]]
) -> set[str]:
    """Revalidate in-memory units; incomplete or changed custody never reuses."""
    from kicraft.autoplacer.brain.pins import read_pins

    pins = read_pins(project_dir / ".experiments")["pinned_leaves"]
    accepted = {a["instance_path"]: a for a in _accepted_leaf_artifacts(project_dir)}
    reusable = set()
    for path, unit in units.items():
        artifact = accepted.get(path)
        if artifact is None:
            continue
        pin = pins.get(Path(unit[0]).name, {})
        if pin.get("round") != int(unit[1]):
            continue
        if _convergence_unit(artifact, int(unit[1])) == unit:
            reusable.add(path)
    return reusable


def _remember_solved_units(
    project_dir: Path, payload: dict[str, Any], units: dict[str, tuple[str, ...]],
    *, prior_snapshots: set[Path] | None = None,
) -> None:
    """Remember only a current subprocess's selected, accepted complete units."""
    from kicraft.autoplacer.brain.pins import read_pins

    pins = read_pins(project_dir / ".experiments")["pinned_leaves"]
    accepted = {a["instance_path"]: a for a in _accepted_leaf_artifacts(project_dir)}
    for result in payload.get("results", []):
        solved = result.get("solved", {}) if isinstance(result, dict) else {}
        path = solved.get("instance_path")
        artifact = accepted.get(path)
        if artifact is None:
            continue
        pin = pins.get(Path(artifact["artifact_dir"]).name, {})
        index = pin.get("round")
        if not isinstance(index, int) or not any(
            isinstance(r, dict) and r.get("round_index") == index
            for r in solved.get("rounds", [])
        ):
            continue
        directory = Path(artifact["artifact_dir"])
        # A clock comparison is not a custody proof: filesystem mtimes can
        # lag time.time_ns() at sub-tick resolution. Require all three
        # snapshot names to be absent before this subprocess instead.
        if any(
            directory / f"round_{index:04d}_{name}" in (prior_snapshots or set())
            for name in ("leaf_routed.kicad_pcb", "metadata.json", "solved_layout.json")
        ):
            continue
        unit = _convergence_unit(artifact, index)
        if unit is not None:
            units[path] = unit


def _convergence_selectors(
    planned: set[str], reused: set[str], rescue: list[str]
) -> tuple[list[str], bool]:
    unresolved = planned - reused
    if not unresolved:
        return [], bool(planned)
    selected = unresolved & set(rescue) if rescue else unresolved
    # An empty --only list means ALL leaves to the child, not none.
    return sorted(selected or unresolved), False


def _unpinned_leaf_selectors(
    rounds_dir: Path, round_num: int, project_dir: Path
) -> list[str]:
    """Instance paths of leaves with NO accepted artifact on disk (N2a).

    The full leaf set comes from the previous round's payload (every round
    records ``all_leaf_artifacts``); acceptance is judged from DISK via
    :func:`_accepted_leaf_artifacts`, so a leaf accepted in ANY earlier round
    counts as pinned even if its latest re-solve was rejected.
    """
    prev = rounds_dir / f"round_{round_num - 1:04d}.json"
    try:
        payload = _load_json(prev)
    except Exception:
        return []
    leaves = payload.get("all_leaf_artifacts") if isinstance(payload, dict) else None
    if not isinstance(leaves, list):
        return []
    accepted_paths = {
        str(a.get("instance_path") or "")
        for a in _accepted_leaf_artifacts(project_dir)
    }
    out = {
        str(leaf.get("instance_path") or "")
        for leaf in leaves
        if isinstance(leaf, dict) and str(leaf.get("instance_path") or "")
        and str(leaf.get("instance_path") or "") not in accepted_paths
    }
    return sorted(out)


def _board_only_leaf_dirs(project_dir: Path) -> list[Path]:
    """Leaf dirs that routed round boards but never serialized a result.

    A leaf solve can die after routing its rounds but before writing its
    ``metadata.json`` / ``solved_layout.json`` (e.g. legality repair fails
    partway). Such a dir is invisible to :func:`_all_leaf_artifacts`, so without
    recovery auto-pin never pins it and the parent compose silently DROPS the
    leaf -- stranding its components off-board. This finds those dirs so the
    best routed round can be pinned straight from disk instead.
    """
    root = project_dir / ".experiments" / "subcircuits"
    if not root.exists():
        return []
    out: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "metadata.json").exists() and (
            child / "solved_layout.json"
        ).exists():
            continue  # serialized -> handled by the normal scored path
        if any(child.glob("round_*_leaf_routed.kicad_pcb")):
            out.append(child)
    return out


def _auto_pin_best_leaves(project_dir: Path, *, allow_incomplete: bool = False) -> None:
    """Pin each leaf to its best ACCEPTANCE-PASSING round of THIS run.

    Called after ``--leaves-only`` and before each parent compose in a full
    hierarchical run. The run-start purge wipes each leaf's
    ``round_NNNN_*`` snapshot files and ``debug.json``, which leaves stale pin
    entries pointing at round numbers that no longer exist on disk. The GUI's
    pin-status check then incorrectly reports leaves as "pinned" when their
    snapshots are gone, and parent-only fails to load the pinned state.
    Replacing the pin with the best round of the just-finished leaf work gives
    the user an immediately usable parent compose.

    Selection applies the SAME leaf-acceptance gates the solver used to
    choose its winner. A bare ``(routed, score)`` key used to pin
    gate-REJECTED rounds over the validated winner -- KC-FGRSQF pinned a
    round whose own validation recorded ``drc.courtyard=3`` (three gross
    same-edge connector overlaps) because it scored highest, and that
    geometry surfaced only as a parent-level ``courtyards_overlap`` rc7.

    For each leaf:
      * Read ``debug.json`` -> ``extra.all_rounds`` for per-round scores
        and stored validation dicts.
      * Re-evaluate leaf acceptance per round (validation graded against
        the round's OWN snapshot board, since the shared canonical path
        gets clobbered by later rounds).
      * Pick by ``(accepted, routed, score)``; when NO round passes the
        gates, fall back to ``(routed, score)`` with a loud warning so a
        board still ships for inspection (the terminal fab gate keeps it
        from being called fab-ready).
      * Call ``pin_leaf`` with ``source="auto-leaves-only"``.
      * If no scoreable rounds exist (trivial leaf, or every round
        failed), clear any stale pin so pins.json doesn't carry a
        broken reference.
    """
    from kicraft.autoplacer.brain import pins as pins_module
    from kicraft.autoplacer.brain.leaf_acceptance import (
        acceptance_config_from_dict,
        evaluate_leaf_acceptance,
    )

    def _leaf_acceptance_cfg(artifact_dir: Path):
        """Recover the final solve's config for this leaf (the reference
        acceptance thresholds). ``solved_layout.json`` embeds the full cfg
        dump in ``config_hash``; fall back to gate defaults when absent."""
        try:
            payload = _load_json(artifact_dir / "solved_layout.json")
            cfg = json.loads(payload.get("config_hash", ""))
            if isinstance(cfg, dict):
                return acceptance_config_from_dict(cfg)
        except Exception:  # noqa: BLE001 -- defaults mirror the solve gates
            pass
        return acceptance_config_from_dict({})

    def _round_accepted(r: dict, artifact_dir: Path, config) -> bool:
        """Re-run the leaf-acceptance gates against this round's snapshot."""
        validation = (r.get("routing") or {}).get("validation")
        if not isinstance(validation, dict):
            return False
        idx = r.get("round_index")
        if not isinstance(idx, int):
            return False
        snapshot = artifact_dir / f"round_{idx:04d}_leaf_routed.kicad_pcb"
        try:
            layout = _load_json(artifact_dir / f"round_{idx:04d}_solved_layout.json")
            verdict = layout["validation"].get("leaf_acceptance_result")
            if not isinstance(verdict, dict):
                verdict = (r.get("routing") or {}).get("_round_acceptance", {})
            if verdict.get("accepted") is not True or not snapshot.is_file():
                return False
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
        graded = dict(validation)
        graded["board_path"] = str(snapshot)
        # anchor_validation={} mirrors the solver's per-round gating; the
        # anchors gate is a winner-level concern.
        return bool(
            evaluate_leaf_acceptance(graded, {}, config=config).accepted
        )

    experiments_dir = project_dir / ".experiments"
    current_pins = pins_module.read_pins(experiments_dir)["pinned_leaves"]
    artifacts = _all_leaf_artifacts(project_dir)

    pinned = 0
    cleared = 0
    skipped = 0

    for art in artifacts:
        artifact_dir = Path(art["artifact_dir"])
        leaf_key = artifact_dir.name
        existing_pin = current_pins.get(leaf_key, {})
        if str(existing_pin.get("source", "")).startswith("qualified:"):
            # The independently checked import is not a local search round.
            # Preserve its exact immutable snapshot; never reinterpret it
            # as an empty round or as a solver pass with a synthetic score.
            from kicraft.leaf_library.qualification import verify_installed_instance

            try:
                snapshot = pins_module._round_snapshot_files(artifact_dir, existing_pin.get("round", ""))
                if not snapshot:
                    raise ValueError("qualified snapshot is incomplete")
                reuse = _load_json(snapshot["metadata.json"])["qualified_reuse"]
                if (reuse["status"] not in {"reused", "published", "already_published"}
                    or existing_pin["source"] != f"qualified:{reuse['entry']}"):
                    raise ValueError("qualified pin and snapshot identities differ")
                verify_installed_instance(artifact_dir, reuse, snapshot_id=existing_pin["round"])
                verify_installed_instance(artifact_dir, reuse)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if pins_module.unpin_leaf(experiments_dir, leaf_key):
                    cleared += 1
                print(f"  cleared obsolete or invalid qualified pin: {leaf_key} ({exc})")
            else:
                pinned += 1
                continue

        # Some leaves may finish without debug.json -- e.g. when
        # legality repair fails partway and the per-round trace is
        # never serialized. Treat that as "no scored rounds" and clear
        # any stale pin, rather than crashing the whole run.
        debug_path = artifact_dir / "debug.json"
        if not debug_path.exists():
            if pins_module.unpin_leaf(experiments_dir, leaf_key):
                cleared += 1
                print(f"  cleared stale pin: {leaf_key} (no debug.json)")
            else:
                skipped += 1
            continue

        debug = _load_json(debug_path)
        extra = debug.get("extra", {}) if isinstance(debug, dict) else {}
        all_rounds = extra.get("all_rounds") if isinstance(extra, dict) else None

        acceptance_cfg = _leaf_acceptance_cfg(artifact_dir)
        best: tuple[tuple[int, int, float], int, float, bool] | None = None
        if isinstance(all_rounds, list):
            for r in all_rounds:
                if not isinstance(r, dict):
                    continue
                score = r.get("score")
                if not isinstance(score, (int, float)):
                    continue
                if score == float("-inf"):
                    continue
                idx = r.get("round_index")
                if not isinstance(idx, int):
                    continue
                routed = bool(r.get("routed", False))
                accepted = _round_accepted(r, artifact_dir, acceptance_cfg)
                key = (1 if accepted else 0, 1 if routed else 0, float(score))
                if best is None or key > best[0]:
                    best = (key, idx, float(score), routed)

        if best is None:
            if pins_module.unpin_leaf(experiments_dir, leaf_key):
                cleared += 1
                print(f"  cleared stale pin: {leaf_key} (no scored rounds)")
            else:
                skipped += 1
            continue

        (best_accepted, _, _), best_idx, best_score, best_routed = best
        if not best_accepted:
            print(
                f"  WARNING: {leaf_key}: NO round passed leaf acceptance; "
                f"pinning best-scoring routed round R{best_idx} anyway for "
                f"inspection (the fab gate will not call this board ready)"
            )
        try:
            pins_module.pin_leaf(
                experiments_dir, leaf_key, best_idx, source="auto-leaves-only"
            )
            pinned += 1
            tag = "routed" if best_routed else "pre-route"
            gate = "accepted" if best_accepted else "UNACCEPTED"
            print(
                f"  pinned {leaf_key} -> R{best_idx} "
                f"({tag}, {gate}, score={best_score:.2f})"
            )
        except FileNotFoundError as exc:
            print(f"  pin failed for {leaf_key}: {exc}")
            skipped += 1

    # Safety net: a leaf that routed boards but serialized no result
    # (metadata/solved_layout) is invisible to _all_leaf_artifacts and would be
    # silently dropped by the parent compose -- stranding its components
    # off-board (a board missing, e.g., its whole power-regulator block). The
    # solver now persists a best-effort result for every leaf that routed, so
    # this should never happen; fail loudly if it does rather than ship a board
    # silently missing a leaf.
    dropped = [d.name for d in _board_only_leaf_dirs(project_dir)]
    if dropped and not allow_incomplete:
        # Historically blamed on "solver serialization"; both real incidents
        # (2026-06-10, KC-V8YWN8 2026-07-02) were leaves whose solve FAILED
        # every round (routing_exception / all-rounds rejection), so nothing
        # was ever persisted. Point the reader at the per-leaf solve errors
        # echoed above instead of asserting a cause.
        raise RuntimeError(
            "leaf(s) produced round boards but never persisted a result "
            "(metadata.json/solved_layout.json), so the parent compose would "
            "silently drop them: "
            + ", ".join(dropped)
            + " -- usually the leaf's solve failed every round (see the "
            "'[solve]' error lines earlier in this log for the per-leaf "
            "reason); refusing to compose an incomplete board"
        )

    print(f"Auto-pin summary: {pinned} pinned, {cleared} cleared, {skipped} skipped")


_PARENT_SNAPSHOT_FILES = (
    "parent_routed.kicad_pcb", "parent_routed.kicad_pro",
    "parent_routed.kicad_prl", "parent_routed.kicad_dru",
    "parent_routed.kicad_pcb.escape_ownership.json",
    "debug.json", "metadata.json", "solved_layout.json",
)


def _snapshot_best_parent(parent_dir: Path, best_dir: Path, round_num: int, run_id: str) -> bool:
    """Capture a round's board and contemporaneous diagnostics as one custody unit."""
    required = ("parent_routed.kicad_pcb", "debug.json", "metadata.json")
    manifest_path = best_dir / "parent_custody.json"
    _safe_unlink(manifest_path)
    if not all((parent_dir / name).is_file() for name in required):
        return False
    files = {}
    for name in _PARENT_SNAPSHOT_FILES:
        source = parent_dir / name
        target = best_dir / name
        if source.is_file():
            _copy_if_exists(source, target)
            files[name] = hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            _safe_unlink(target)
    _write_json(manifest_path, {
        "run_id": run_id, "round_num": round_num,
        "parent_dir": parent_dir.name, "files": files,
    })
    return True


def _routed_parent_metrics(board_path: Path) -> dict[str, float | int | None]:
    """Measure the entire routed board, never the pre-route child inventory."""
    from kicraft.autoplacer.routing_board import _kicad_subprocess_env

    unknown = {"board_area_mm2": None, "via_count": None, "copper_length_mm": None}
    script = """
import json, pcbnew, sys
board = pcbnew.LoadBoard(sys.argv[1])
poly = pcbnew.SHAPE_POLY_SET()
area = None
if board.GetBoardPolygonOutlines(poly) and poly.OutlineCount():
    area = abs(poly.Area()) / float(pcbnew.FromMM(1)) ** 2
tracks = list(board.GetTracks())
vias = sum(isinstance(t, pcbnew.PCB_VIA) for t in tracks)
length = sum(t.GetLength() for t in tracks if not isinstance(t, pcbnew.PCB_VIA))
print(json.dumps(dict(board_area_mm2=area, via_count=vias,
                      copper_length_mm=pcbnew.ToMM(length))))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(board_path)],
            capture_output=True, text=True, env=_kicad_subprocess_env(), timeout=60,
        )
        if result.returncode:
            return unknown
        data = json.loads(result.stdout)
        for key in unknown:
            value = data.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                data[key] = None
        if data["board_area_mm2"] == 0:
            data["board_area_mm2"] = None
        return {key: data[key] for key in unknown}
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
        return unknown


def _routed_pareto_choice(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the best-scoring non-dominated accepted parent and its receipt.

    Incomplete measurements are incomparable, not zero or a guessed estimate.
    """
    keys = ("board_area_mm2", "via_count", "copper_length_mm")
    receipt = []
    frontier = []
    for candidate in candidates:
        metrics = candidate["metrics"]
        dominators = []
        if all(metrics.get(key) is not None for key in keys):
            for other in candidates:
                if other is candidate:
                    continue
                theirs = other["metrics"]
                if (all(theirs.get(key) is not None for key in keys)
                        and all(theirs[key] <= metrics[key] for key in keys)
                        and any(theirs[key] < metrics[key] for key in keys)):
                    dominators.append(other["round"].round_num)
        if not dominators:
            frontier.append(candidate)
        receipt.append({
            "round_num": candidate["round"].round_num,
            "score": candidate["round"].score,
            "metrics": dict(metrics),
            "dominated_by": dominators,
            "reason": ("dominated" if dominators else
                       "non_dominated" if all(metrics.get(k) is not None for k in keys)
                       else "incomparable_missing_measurement"),
        })
    winner = max(frontier, key=lambda item: item["round"].score)
    return winner, receipt


def _pin_best_parent(project_dir: Path, best_dir: Path, best_round, run_id: str) -> bool:
    """Restore only a custody-bound selected board and its own diagnostics."""
    if best_round is None or not best_round.parent_routed:
        return False
    try:
        custody = _load_json(best_dir / "parent_custody.json")
        files = custody["files"]
        if (custody["run_id"] != run_id or custody["round_num"] != best_round.round_num
                or not isinstance(files, dict)
                or not {"parent_routed.kicad_pcb", "debug.json", "metadata.json"} <= files.keys()
                or not set(files) <= set(_PARENT_SNAPSHOT_FILES)):
            return False
        if any(hashlib.sha256((best_dir / name).read_bytes()).hexdigest() != digest
               for name, digest in files.items()):
            return False
        parent_dir = project_dir / ".experiments" / "subcircuits" / custody["parent_dir"]
        if parent_dir.parent != project_dir / ".experiments" / "subcircuits" or not parent_dir.is_dir():
            return False
        for name in _PARENT_SNAPSHOT_FILES:
            if name in files:
                _copy_if_exists(best_dir / name, parent_dir / name)
            else:
                _safe_unlink(parent_dir / name)
        _copy_if_exists(best_dir / "parent_custody.json", parent_dir / "parent_custody.json")
    except (OSError, ValueError, KeyError, TypeError):
        return False
    from kicraft.layout_history import history_from_env
    history = history_from_env("parent_candidate", "pinned parent", {"round": best_round.round_num})
    if history:
        history.decision("reuse", phase="pin_parent", source_round=best_round.round_num,
                         source_files=sorted(files), source_sha256=files)
        history.end("completed")
    return True




def _all_leaf_artifacts(project_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for artifact_dir in _discover_artifact_dirs(project_dir):
        solved_layout_path = artifact_dir / "solved_layout.json"
        metadata_path = artifact_dir / "metadata.json"
        try:
            solved_layout = _load_json(solved_layout_path)
            metadata = _load_json(metadata_path)
        except Exception:
            continue
        # Skip parent-composition artifacts -- they write the same pair of
        # JSON files as leaves but are the assembled parent, not a leaf.
        # Without this skip, from R2 onward the parent dir gets counted as
        # a 7th leaf and reports as not-accepted.
        if (
            isinstance(metadata, dict)
            and (
                metadata.get("parent_composition") is True
                or metadata.get("schema_version") == "parent-compose-v1"
            )
        ):
            continue
        if (
            isinstance(solved_layout, dict)
            and (
                solved_layout.get("parent_composition") is True
                or solved_layout.get("schema_version") == "parent-compose-v1"
            )
        ):
            continue
        artifacts.append(
            {
                "artifact_dir": str(artifact_dir),
                "sheet_name": solved_layout.get(
                    "sheet_name", metadata.get("sheet_name", "")
                ),
                "instance_path": solved_layout.get("instance_path", ""),
                "trace_count": len(solved_layout.get("traces", [])),
                "via_count": len(solved_layout.get("vias", [])),
                "validation": solved_layout.get("validation", {}),
                "metadata": metadata,
                "solved_layout": solved_layout,
            }
        )
    return artifacts

def _planned_leaf_paths(schematic: Path, parent_selector: str = "/") -> set[str]:
    """Physical leaf instances below the selected composition parent."""
    from kicraft.autoplacer.brain.hierarchy_parser import parse_hierarchy

    graph = parse_hierarchy(project_dir=schematic.parent, top_schematic=schematic)
    selector = parent_selector.strip().lower()
    parent = next(
        (
            node for node in [graph.root, *graph.non_leaf_nodes()]
            if selector in {
                node.id.sheet_name.lower(),
                node.id.sheet_file.lower(),
                node.id.instance_path.lower(),
            }
        ),
        None,
    )
    if parent is None:
        raise ValueError(f"Unknown parent subcircuit: {parent_selector}")
    planned = set()
    pending = list(parent.children)
    while pending:
        node = pending.pop()
        if node.is_leaf:
            planned.add(node.id.instance_path)
        else:
            pending.extend(node.children)
    return planned


def _leaf_progress_counts(
    planned_paths: set[str],
    accepted_leafs: list[dict[str, Any]],
) -> tuple[int, int]:
    """Count planned physical instances, independently of artifact discovery."""
    accepted_paths = {
        item.get("instance_path") or item.get("metadata", {}).get("instance_path")
        for item in accepted_leafs
    }
    return len(planned_paths), len(planned_paths & accepted_paths)

def _read_composer_quality_score(
    parent_output_json: Path,
) -> tuple[float, dict[str, float]]:
    """Read the composer's 0-100 quality score and per-axis breakdown.

    The composer already scores anchor_coverage, area_utilization,
    child_layout_quality, and interconnect_compactness and applies a DRC
    penalty after routing. That single number is the right quality signal
    for a routed parent -- autoexperiment doesn't need a second weighted
    scheme on top of it. Returns (0.0, {}) if the pipeline JSON is missing
    or unparseable.
    """
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return 0.0, {}
    state = payload.get("state", {}) if isinstance(payload, dict) else {}
    if not isinstance(state, dict):
        return 0.0, {}
    total = state.get("score_total")
    breakdown_raw = state.get("score_breakdown") or {}
    try:
        total_f = float(total) if total is not None else 0.0
    except (TypeError, ValueError):
        total_f = 0.0
    breakdown: dict[str, float] = {}
    if isinstance(breakdown_raw, dict):
        for key, value in breakdown_raw.items():
            try:
                breakdown[str(key)] = round(float(value), 3)
            except (TypeError, ValueError):
                continue
    return max(0.0, min(100.0, total_f)), breakdown


def _read_stamp_drc(parent_output_json: Path) -> tuple[int, int]:
    """Read stamp-time DRC counts (shorts, clearance) from the parent pipeline JSON.

    Returns (0, 0) when the file is missing or stamp_drc is absent. Used to
    grade not_routed-tier rounds so the search has a gradient: a layout
    with 3 shorts ranks above one with 30, and the harness can converge
    toward fewer pre-route violations even before any round routes
    successfully.
    """
    try:
        data = json.loads(parent_output_json.read_text())
    except Exception:
        return (0, 0)
    sd = data.get("state", {}).get("stamp_drc", {})
    if not isinstance(sd, dict):
        return (0, 0)
    try:
        return (int(sd.get("shorts", 0) or 0), int(sd.get("clearance", 0) or 0))
    except (TypeError, ValueError):
        return (0, 0)


def _parent_snapshot_composition(parent_output_json: Path) -> dict[str, Any]:
    """The composer's composition block, or {} when it never composed.

    ``parent_composed`` must answer "did the leaves compose into a parent
    board", which is a different question from "did the parent route". The
    compose subprocess writes the snapshot only after composing, and its
    ``state.entry_count`` is the number of child leaves it packed; the
    composition summary is populated at the same time. A killed or rejected
    compose leaves both empty. Reading them (rather than aliasing
    ``parent_routed``, which a route failure sets False even though the parent
    board exists on disk) is what keeps the round record honest.
    """
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    state = payload.get("state")
    composition = payload.get("composition")
    entry_count = 0
    if isinstance(state, dict):
        try:
            entry_count = int(state.get("entry_count", 0) or 0)
        except (TypeError, ValueError):
            entry_count = 0
    summary = ""
    if isinstance(composition, dict):
        summary = str(composition.get("summary") or "")
    if entry_count <= 0 and not summary:
        return {}
    return {"entry_count": entry_count, "summary": summary}


def _parent_was_composed(parent_output_json: Path) -> bool:
    return bool(_parent_snapshot_composition(parent_output_json))


def _routed_dirty_score(
    parent_output_json: Path,
    rdrc: dict[str, Any],
    routed_traces: int,
) -> tuple[float, dict[str, float], list[str]]:
    """Score an electrically-complete but not-accepted parent (~25-70).

    Shared by both routed_dirty entry points: a compose that exited non-zero
    on soft DRC, and a compose that exited 0 but whose validation says
    ``accepted: False`` (promoted-for-inspection strand/courtyard boards).
    Banded above not_routed (20) and below any accepted composer score, graded
    by remaining DRC so the search descends toward a clean board.
    """
    composer_score, composer_breakdown = _read_composer_quality_score(
        parent_output_json
    )
    drc_total = int(rdrc.get("total", 0) or 0)
    drc_penalty = min(15.0, drc_total * 0.2)
    score = round(
        min(70.0, max(25.0, 40.0 + 0.20 * composer_score - drc_penalty)), 3
    )
    breakdown = {
        "routed_dirty_base": 40.0,
        "composer_component": round(0.20 * composer_score, 3),
        "drc_penalty": -drc_penalty,
        "drc_total": drc_total,
    }
    breakdown.update(composer_breakdown)
    notes = [
        "tier=routed_dirty",
        f"routed_traces={routed_traces}",
        "shorts=0",
        "unconnected=0",
        f"drc_total={drc_total}",
        f"composer_score={composer_score:.3f}",
    ]
    return score, breakdown, notes


def _score_round(
    *,
    leaf_accepted: int,
    leaf_total: int,
    parent_routed: bool,
    parent_output_json: Path,
    parent_routed_validation: dict[str, Any] | None = None,
    timing_breakdown: dict[str, float] | None = None,
) -> tuple[float, dict[str, float], list[str], str]:
    """Absolute score 0-100 with three functional tiers.

    Single source of truth for quality is the composer's score_total, which
    already combines anchor coverage, area utilization, child layout quality,
    and interconnect compactness (and is DRC-penalized post-route).

    Tiers:
      - "partial_leaves": some leaves failed. Score = leaf_ratio * 15 (0-15).
      - "not_routed": all leaves ok but the parent produced no usable route
            (no traces, or shorts/unconnected). Score = 20 - stamp penalties.
      - "routed_dirty": parent is electrically complete (traces present, 0
            shorts, 0 unconnected) but was rejected on soft DRC (clearance/
            dangling). Score = 40 + composer slice - DRC penalty, banded ~25-70:
            above not_routed and graded by remaining DRC so the search descends
            toward a clean board instead of seeing a cliff for a 99%-routed one.
      - "functional": routed AND accepted. Score = composer_score (~50-90).

    Returns (score, breakdown, notes, tier).
    """
    leaf_ratio = (leaf_accepted / leaf_total) if leaf_total > 0 else 0.0

    if leaf_ratio < 1.0:
        score = round(leaf_ratio * 15.0, 3)
        breakdown = {"leaf_partial_credit": score}
        notes = [
            "tier=partial_leaves",
            f"leaf_accepted={leaf_accepted}/{leaf_total}",
            f"leaf_ratio={leaf_ratio:.3f}",
        ]
        tier = "partial_leaves"
    elif not parent_routed:
        # parent_routed is False because the compose subprocess exited non-zero
        # -- usually validate_routed_board rejecting the parent. But it may have
        # ROUTED electrically (traces present, 0 shorts, 0 unconnected) and failed
        # acceptance only on soft DRC (clearance/dangling). Grade that case well
        # above a true no-route, and by remaining DRC, so the optimizer keeps and
        # descends toward the cleanest near-complete parent -- no scoring cliff
        # for a 99%-routed board.
        rv = parent_routed_validation or {}
        rdrc = rv.get("drc", {}) or {}
        rts = rv.get("track_summary", {}) or {}
        routed_traces = int(rts.get("traces", 0) or 0)
        routed_shorts = int(rdrc.get("shorts", 0) or 0)
        routed_unconnected = int(rdrc.get("unconnected", 0) or 0)
        if routed_traces > 0 and routed_shorts == 0 and routed_unconnected == 0:
            score, breakdown, notes = _routed_dirty_score(
                parent_output_json, rdrc, routed_traces
            )
            tier = "routed_dirty"
        else:
            stamp_shorts, stamp_clearance = _read_stamp_drc(parent_output_json)
            short_penalty = min(15.0, stamp_shorts * 0.5)
            clearance_penalty = min(5.0, stamp_clearance * 0.1)
            base = 20.0
            score = round(max(0.0, base - short_penalty - clearance_penalty), 3)
            breakdown = {
                "not_routed_base": base,
                "stamp_short_penalty": -short_penalty,
                "stamp_clearance_penalty": -clearance_penalty,
            }
            notes = [
                "tier=not_routed",
                f"leaf_accepted={leaf_accepted}/{leaf_total}",
                "parent_routed=False",
                f"stamp_shorts={stamp_shorts}",
                f"stamp_clearance={stamp_clearance}",
            ]
            tier = "not_routed"
    else:
        # parent_routed=True means the compose subprocess exited 0 -- which it
        # also does for a promoted-but-REJECTED parent (stranded connector,
        # courtyard overlap: compose ships an inspectable board on purpose).
        # "functional" must mean routed AND accepted (as this docstring always
        # claimed); a rejected board scored as functional gets kept/pinned and
        # biases the search toward its own defect (2026-07-19 review,
        # replay-confirmed: all four triage boards promoted a parent the
        # terminal verify rejected). Grade those routed_dirty instead so any
        # genuinely accepted round outranks them.
        rv = parent_routed_validation or {}
        rdrc = rv.get("drc", {}) or {}
        rts = rv.get("track_summary", {}) or {}
        if rv and rv.get("accepted") is False:
            score, breakdown, notes = _routed_dirty_score(
                parent_output_json, rdrc, int(rts.get("traces", 0) or 0)
            )
            reasons = rv.get("rejection_reasons", []) or []
            notes.append(f"rejected={','.join(map(str, reasons)) or 'unknown'}")
            tier = "routed_dirty"
        else:
            composer_score, composer_breakdown = _read_composer_quality_score(
                parent_output_json
            )
            score = round(composer_score, 3)
            breakdown = dict(composer_breakdown)
            breakdown["composer_score_total"] = score
            notes = [
                "tier=functional",
                f"leaf_accepted={leaf_accepted}/{leaf_total}",
                f"composer_score_total={composer_score:.3f}",
            ]
            for key, value in sorted(composer_breakdown.items()):
                notes.append(f"composer_{key}={value:.3f}")
            tier = "functional"

    if timing_breakdown:
        notes.append(_format_timing_breakdown(timing_breakdown))

    return score, breakdown, notes, tier


def _extract_leaf_timing_summary(solve_payload: dict[str, Any]) -> dict[str, Any]:
    results = solve_payload.get("results", [])
    if not isinstance(results, list):
        results = []

    leaf_rows: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        solved = item.get("solved", {})
        if not isinstance(solved, dict):
            solved = {}
        best_round = solved.get("best_round", {})
        if not isinstance(best_round, dict):
            best_round = {}
        rounds_payload = solved.get("rounds", [])
        if not isinstance(rounds_payload, list):
            rounds_payload = []
        timing = {}
        for round_payload in rounds_payload:
            if not isinstance(round_payload, dict):
                continue
            round_timing = round_payload.get("timing_breakdown", {})
            if not isinstance(round_timing, dict):
                continue
            candidate_leaf_total = float(round_timing.get("leaf_total_s", 0.0) or 0.0)
            current_leaf_total = float(timing.get("leaf_total_s", 0.0) or 0.0)
            if candidate_leaf_total >= current_leaf_total:
                timing = dict(round_timing)
        if not timing:
            timing = best_round.get("timing_breakdown", {})
            if not isinstance(timing, dict):
                timing = {}

        scheduling_metadata = solved.get("scheduling_metadata", {})
        if not isinstance(scheduling_metadata, dict):
            scheduling_metadata = {}
        failure_summary = solved.get("failure_summary", {})
        if not isinstance(failure_summary, dict):
            failure_summary = {}

        sheet_name = str(solved.get("sheet_name", "") or "")
        instance_path = str(solved.get("instance_path", "") or "")
        leaf_total_s = float(timing.get("leaf_total_s", 0.0) or 0.0)
        route_total_s = float(timing.get("route_local_subcircuit_total_s", 0.0) or 0.0)
        routing_s = float(timing.get("routing_s", 0.0) or 0.0)
        render_total_s = float(
            (timing.get("pre_route_render_diagnostics_s", 0.0) or 0.0)
            + (timing.get("routed_render_diagnostics_s", 0.0) or 0.0)
        )
        placement_total_s = float(
            (timing.get("placement_solve_s", 0.0) or 0.0)
            + (timing.get("passive_ordering_s", 0.0) or 0.0)
            + (timing.get("post_ordering_legality_repair_s", 0.0) or 0.0)
            + (timing.get("placement_scoring_s", 0.0) or 0.0)
        )
        trace_count = int(
            scheduling_metadata.get("trace_count", item.get("trace_count", 0)) or 0
        )
        via_count = int(
            scheduling_metadata.get("via_count", item.get("via_count", 0)) or 0
        )
        internal_net_count = int(scheduling_metadata.get("internal_net_count", 0) or 0)
        failed_round_count = int(failure_summary.get("failed_round_count", 0) or 0)
        accepted_round_count = int(failure_summary.get("accepted_round_count", 0) or 0)
        had_failures = bool(failure_summary.get("had_failures", False))
        historically_trivial_candidate = bool(
            scheduling_metadata.get("historically_trivial_candidate", False)
        )
        unique_failure_reasons = list(failure_summary.get("unique_reasons", []) or [])
        long_pole_candidate = leaf_total_s > 0.0

        leaf_rows.append(
            {
                "sheet_name": sheet_name,
                "instance_path": instance_path,
                "leaf_total_s": round(leaf_total_s, 3),
                "route_total_s": round(route_total_s, 3),
                "routing_s": round(routing_s, 3),
                "render_total_s": round(render_total_s, 3),
                "placement_total_s": round(placement_total_s, 3),
                "trace_count": trace_count,
                "via_count": via_count,
                "internal_net_count": internal_net_count,
                "failed_round_count": failed_round_count,
                "accepted_round_count": accepted_round_count,
                "had_failures": had_failures,
                "historically_trivial_candidate": historically_trivial_candidate,
                "long_pole_candidate": long_pole_candidate,
                "unique_failure_reasons": unique_failure_reasons,
                "timing_breakdown": dict(timing),
                "scheduling_metadata": dict(scheduling_metadata),
                "failure_summary": dict(failure_summary),
            }
        )

    sorted_by_total = sorted(
        leaf_rows,
        key=lambda row: float(row.get("leaf_total_s", 0.0) or 0.0),
        reverse=True,
    )
    long_poles = sorted_by_total[:3]
    long_pole_paths = {
        str(row.get("instance_path", "") or "")
        for row in long_poles
        if str(row.get("instance_path", "") or "")
    }
    for row in leaf_rows:
        row["long_pole_candidate"] = (
            str(row.get("instance_path", "") or "") in long_pole_paths
        )

    total_leaf_time = round(
        sum(float(row.get("leaf_total_s", 0.0) or 0.0) for row in leaf_rows),
        3,
    )
    max_leaf_time = round(
        max([float(row.get("leaf_total_s", 0.0) or 0.0) for row in leaf_rows] or [0.0]),
        3,
    )
    avg_leaf_time = round(
        total_leaf_time / max(1, len(leaf_rows)),
        3,
    )
    imbalance_ratio = round(
        max_leaf_time / max(avg_leaf_time, 0.001),
        3,
    )

    return {
        "leaf_count": len(leaf_rows),
        "total_leaf_time_s": total_leaf_time,
        "avg_leaf_time_s": avg_leaf_time,
        "max_leaf_time_s": max_leaf_time,
        "imbalance_ratio": imbalance_ratio,
        "long_pole_leafs": long_poles,
        "leafs": leaf_rows,
    }


def _extract_leaf_score_summary(solve_payload: dict[str, Any]) -> dict[str, Any]:
    """Pull per-leaf best-round scores out of the solve payload.

    Used by the GUI chart so a leaves-only run can plot something
    meaningful instead of the flat 20.0 not_routed_penalty.
    """
    results = solve_payload.get("results", [])
    if not isinstance(results, list):
        return {}
    leaf_scores: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        solved = item.get("solved", {})
        if not isinstance(solved, dict):
            continue
        best_round = solved.get("best_round", {})
        if not isinstance(best_round, dict):
            continue
        score_val = best_round.get("score")
        if score_val is None:
            continue
        try:
            score = float(score_val)
        except (TypeError, ValueError):
            continue
        leaf_scores.append({
            "sheet_name": str(solved.get("sheet_name", "") or ""),
            "instance_path": str(solved.get("instance_path", "") or ""),
            "score": score,
        })
    if not leaf_scores:
        return {}
    score_values = [row["score"] for row in leaf_scores]
    return {
        "leafs": leaf_scores,
        "avg_score": round(sum(score_values) / len(score_values), 3),
        "min_score": round(min(score_values), 3),
        "max_score": round(max(score_values), 3),
        "leaf_count": len(leaf_scores),
    }


def _extract_solve_json_payload(stdout_text: str) -> dict[str, Any]:
    text = str(stdout_text or "").strip()
    if not text:
        return {}

    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        pass

    marker_patterns = [
        r"===SOLVE_SUBCIRCUITS_JSON_START===\s*(\{[\s\S]*?\})\s*===SOLVE_SUBCIRCUITS_JSON_END===",
        r"---SOLVE_SUBCIRCUITS_JSON_START---\s*(\{[\s\S]*?\})\s*---SOLVE_SUBCIRCUITS_JSON_END---",
    ]
    for pattern in marker_patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload, dict):
                return payload
        except Exception:
            continue

    decoder = json.JSONDecoder()
    last_payload: dict[str, Any] = {}
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            payload, end = decoder.raw_decode(text[start:])
        except Exception:
            continue
        if isinstance(payload, dict) and isinstance(end, int) and end > 0:
            if "leaf_subcircuits" in payload or "results" in payload:
                return payload
            last_payload = payload

    if last_payload:
        return last_payload

    match = re.search(r"(\{[\s\S]*\})\s*$", text)
    if not match:
        return {}

    try:
        payload = json.loads(match.group(1))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _leaf_schedule_order(
    leaf_artifacts: list[dict[str, Any]],
    leaf_timing_summary: dict[str, Any] | None,
) -> list[str]:
    timing = dict(leaf_timing_summary or {})
    timed_leafs = timing.get("leafs", [])
    if not isinstance(timed_leafs, list):
        timed_leafs = []

    metrics_by_name: dict[str, dict[str, Any]] = {}
    metrics_by_path: dict[str, dict[str, Any]] = {}

    def _merge_metrics(target: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        merged = dict(target)
        merged["leaf_total_s"] = max(
            float(merged.get("leaf_total_s", 0.0) or 0.0),
            float(row.get("leaf_total_s", 0.0) or 0.0),
        )
        merged["route_total_s"] = max(
            float(merged.get("route_total_s", 0.0) or 0.0),
            float(row.get("route_total_s", 0.0) or 0.0),
        )
        merged["routing_s"] = max(
            float(merged.get("routing_s", 0.0) or 0.0),
            float(row.get("routing_s", 0.0) or 0.0),
        )
        merged["trace_count"] = max(
            int(merged.get("trace_count", 0) or 0),
            int(row.get("trace_count", 0) or 0),
        )
        merged["via_count"] = max(
            int(merged.get("via_count", 0) or 0),
            int(row.get("via_count", 0) or 0),
        )
        merged["internal_net_count"] = max(
            int(merged.get("internal_net_count", 0) or 0),
            int(row.get("internal_net_count", 0) or 0),
        )
        merged["failed_round_count"] = max(
            int(merged.get("failed_round_count", 0) or 0),
            int(row.get("failed_round_count", 0) or 0),
        )
        merged["accepted_round_count"] = max(
            int(merged.get("accepted_round_count", 0) or 0),
            int(row.get("accepted_round_count", 0) or 0),
        )
        merged["had_failures"] = bool(
            merged.get("had_failures", False) or row.get("had_failures", False)
        )
        merged["historically_trivial_candidate"] = bool(
            merged.get("historically_trivial_candidate", False)
            or row.get("historically_trivial_candidate", False)
        )
        merged["long_pole_candidate"] = bool(
            merged.get("long_pole_candidate", False)
            or row.get("long_pole_candidate", False)
        )
        return merged

    for row in timed_leafs:
        if not isinstance(row, dict):
            continue
        sheet_name = str(row.get("sheet_name", "") or "")
        instance_path = str(row.get("instance_path", "") or "")
        if sheet_name:
            metrics_by_name[sheet_name] = _merge_metrics(
                metrics_by_name.get(sheet_name, {}),
                row,
            )
        if instance_path:
            metrics_by_path[instance_path] = _merge_metrics(
                metrics_by_path.get(instance_path, {}),
                row,
            )

    scheduling_rows: list[dict[str, Any]] = []
    for item in leaf_artifacts:
        if not isinstance(item, dict):
            continue
        sheet_name = str(item.get("sheet_name", "") or "")
        instance_path = str(item.get("instance_path", "") or "")
        metrics = {}
        if sheet_name:
            metrics = _merge_metrics(metrics, metrics_by_name.get(sheet_name, {}))
        if instance_path:
            metrics = _merge_metrics(metrics, metrics_by_path.get(instance_path, {}))

        trace_count = max(
            int(item.get("trace_count", 0) or 0),
            int(metrics.get("trace_count", 0) or 0),
        )
        via_count = max(
            int(item.get("via_count", 0) or 0),
            int(metrics.get("via_count", 0) or 0),
        )
        internal_net_count = int(metrics.get("internal_net_count", 0) or 0)
        leaf_total_s = float(metrics.get("leaf_total_s", 0.0) or 0.0)
        route_total_s = float(metrics.get("route_total_s", 0.0) or 0.0)
        routing_s = float(metrics.get("routing_s", 0.0) or 0.0)
        failed_round_count = int(metrics.get("failed_round_count", 0) or 0)
        accepted_round_count = int(metrics.get("accepted_round_count", 0) or 0)
        had_failures = bool(metrics.get("had_failures", False))
        historically_trivial_candidate = bool(
            metrics.get("historically_trivial_candidate", False)
        )
        long_pole_candidate = bool(metrics.get("long_pole_candidate", False))

        failure_pressure = 0.0
        if had_failures:
            failure_pressure += 40.0
        failure_pressure += min(25.0, failed_round_count * 8.0)
        if accepted_round_count <= 0 and had_failures:
            failure_pressure += 15.0

        routing_pressure = (
            leaf_total_s * 1.0 + route_total_s * 1.35 + routing_s * 1.75
        )
        topology_pressure = (
            trace_count * 0.35 + via_count * 0.8 + internal_net_count * 1.5
        )
        long_pole_bonus = 18.0 if long_pole_candidate else 0.0
        trivial_penalty = (
            30.0 if historically_trivial_candidate or internal_net_count <= 0 else 0.0
        )

        scheduling_score = round(
            routing_pressure
            + topology_pressure
            + failure_pressure
            + long_pole_bonus
            - trivial_penalty,
            3,
        )

        scheduling_rows.append(
            {
                "sheet_name": sheet_name,
                "instance_path": instance_path,
                "trace_count": trace_count,
                "via_count": via_count,
                "internal_net_count": internal_net_count,
                "leaf_total_s": round(leaf_total_s, 3),
                "route_total_s": round(route_total_s, 3),
                "routing_s": round(routing_s, 3),
                "failed_round_count": failed_round_count,
                "accepted_round_count": accepted_round_count,
                "had_failures": had_failures,
                "historically_trivial_candidate": historically_trivial_candidate,
                "long_pole_candidate": long_pole_candidate,
                "scheduling_score": scheduling_score,
            }
        )

    ordered = sorted(
        scheduling_rows,
        key=lambda item: (
            -float(item.get("scheduling_score", 0.0) or 0.0),
            -float(item.get("routing_s", 0.0) or 0.0),
            -float(item.get("route_total_s", 0.0) or 0.0),
            -float(item.get("leaf_total_s", 0.0) or 0.0),
            -int(item.get("trace_count", 0) or 0),
            -int(item.get("via_count", 0) or 0),
            str(item.get("sheet_name", "") or ""),
        ),
    )
    return [str(item.get("sheet_name", "") or "") for item in ordered]


def _extract_parent_copper_accounting(project_dir: Path) -> dict[str, int]:
    def _normalize_copper_accounting(payload: dict[str, Any]) -> dict[str, int]:
        return {
            "expected_preserved_child_trace_count": int(
                payload.get("expected_preserved_child_trace_count", 0) or 0
            ),
            "expected_preserved_child_via_count": int(
                payload.get("expected_preserved_child_via_count", 0) or 0
            ),
            "preserved_child_trace_count": int(
                payload.get("preserved_child_trace_count", 0) or 0
            ),
            "preserved_child_via_count": int(
                payload.get("preserved_child_via_count", 0) or 0
            ),
            "routed_total_trace_count": int(
                payload.get("routed_total_trace_count", 0) or 0
            ),
            "routed_total_via_count": int(
                payload.get("routed_total_via_count", 0) or 0
            ),
            "added_parent_trace_count": int(
                payload.get("added_parent_trace_count", 0) or 0
            ),
            "added_parent_via_count": int(
                payload.get("added_parent_via_count", 0) or 0
            ),
        }

    candidate_paths = [
        project_dir
        / ".experiments"
        / "subcircuits"
        / "subcircuit__8a5edab282"
        / "debug.json",
        project_dir
        / ".experiments"
        / "subcircuits"
        / "subcircuit__8a5edab282"
        / "metadata.json",
        project_dir / ".experiments" / "hierarchical_pipeline" / "parent_pipeline.json",
    ]

    for candidate in candidate_paths:
        try:
            payload = _load_json(candidate)
        except Exception:
            continue

        if candidate.name == "debug.json":
            routing_result = payload.get("routing_result", {})
            if isinstance(routing_result, dict):
                copper = routing_result.get("copper_accounting", {})
                if isinstance(copper, dict) and any(
                    int(copper.get(k, 0) or 0) for k in copper
                ):
                    return _normalize_copper_accounting(copper)

        elif candidate.name == "metadata.json":
            normalized = _normalize_copper_accounting(payload)
            if any(normalized.values()):
                return normalized

        elif candidate.name == "parent_pipeline.json":
            state = payload.get("state", {})
            if isinstance(state, dict):
                normalized = _normalize_copper_accounting(state)
                if any(normalized.values()):
                    return normalized

    return {}


def _extract_parent_board_metrics(parent_output_json: Path) -> dict[str, float]:
    """Parent-level utilization/aspect metrics from parent_pipeline.json.

    Reads ``state.packing_metadata.board_metrics`` (stamped by
    compose_subcircuits; PCB area-compaction plan Phase 0). Returns {} when
    the file is missing or predates the metric.
    """
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return {}
    state = payload.get("state", {})
    if not isinstance(state, dict):
        return {}
    packing = state.get("packing_metadata", {})
    if not isinstance(packing, dict):
        return {}
    metrics = packing.get("board_metrics", {})
    return dict(metrics) if isinstance(metrics, dict) else {}


def _extract_parent_board_dimensions(
    parent_output_json: Path,
) -> tuple[float, float]:
    """Return (width_mm, height_mm) of the parent board from pipeline JSON.

    Falls back to (0.0, 0.0) if the file is missing or malformed.
    """
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return (0.0, 0.0)
    state = payload.get("state", {})
    if not isinstance(state, dict):
        return (0.0, 0.0)
    bbox = state.get("bounding_box", {})
    if not isinstance(bbox, dict):
        return (0.0, 0.0)
    try:
        w = float(bbox.get("width_mm", 0.0) or 0.0)
        h = float(bbox.get("height_mm", 0.0) or 0.0)
    except (ValueError, TypeError):
        return (0.0, 0.0)
    return (max(0.0, w), max(0.0, h))


def _extract_parent_routed_validation(
    parent_output_json: Path,
) -> dict[str, Any]:
    """Return the compact post-route DRC/acceptance summary, if present.

    Empty dict when the stamp+route stage never ran or failed before
    writing it.
    """
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return {}
    state = payload.get("state", {})
    if not isinstance(state, dict):
        return {}
    validation = state.get("routed_validation", {})
    if not isinstance(validation, dict):
        return {}
    return validation


def _parent_rejected_refit_winner(parent_output_json: Path) -> bool:
    """True when this round's routed parent was REJECTED by validation and the
    candidate-search winner was the pass-2 re-fit candidate -- the signal that
    the re-fit traded fab success for compactness on this design, feeding the
    scheduler's re-fit backoff (self-eval 2026-07-17 T3)."""
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return False
    state = payload.get("state", {})
    if not isinstance(state, dict):
        return False
    validation = state.get("routed_validation")
    search = state.get("candidate_search")
    if not isinstance(validation, dict) or not isinstance(search, dict):
        return False
    return validation.get("accepted") is False and bool(search.get("winner_refit"))


def _parent_rejected_unconnected(parent_output_json: Path) -> bool:
    """True when this round's routed parent was rejected with an unconnected
    *parent-interconnect* net -- the only unconnected signal the scheduler's
    seed-overhead growth valve can actually relieve (a cramped placement needs
    room, not another identical try).

    An unconnected net whose endpoints are all inside a single leaf is a
    *leaf-internal* routing failure -- more parent seed area cannot connect it,
    so growing the board just bloats it (92%-empty boards, copper-edge
    ``illegal_routed_geometry``) while the leaf net stays open. Those must NOT
    trip the valve. We gate on the composer's persisted ``interconnect_net_names``
    (nets that cross a leaf boundary): the valve fires only when at least one
    unconnected net is in that set. When the names are absent (older artifact),
    fall back to the historical any-unconnected behavior so nothing regresses."""
    try:
        payload = _load_json(parent_output_json)
    except Exception:
        return False
    state = payload.get("state", {})
    if not isinstance(state, dict):
        return False
    validation = state.get("routed_validation")
    if not isinstance(validation, dict) or validation.get("accepted") is not False:
        return False
    drc = validation.get("drc")
    if not isinstance(drc, dict) or (drc.get("unconnected") or 0) <= 0:
        return False
    interconnect_names = state.get("interconnect_net_names")
    if not isinstance(interconnect_names, list) or not interconnect_names:
        # No interconnect-net membership to classify against -- older artifact
        # (missing), or a flat/single-leaf board (genuinely empty). Either way
        # we cannot prove the unconnected nets are leaf-internal, so keep the
        # historical behavior (any unconnected net grows the seed) rather than
        # silently disabling the valve. The narrowing below applies only when we
        # can POSITIVELY identify a cross-leaf net set to exclude against.
        return True
    unconnected_nets = drc.get("unconnected_nets")
    if not isinstance(unconnected_nets, list) or not unconnected_nets:
        # Count > 0 but no net names available: can't classify, so keep the
        # historical grow-on-any behavior.
        return True
    interconnect_set = {str(n) for n in interconnect_names}
    return any(str(net) in interconnect_set for net in unconnected_nets)


def _discover_latest_parent_artifact_dir(project_dir: Path) -> Path | None:
    root = project_dir / ".experiments" / "subcircuits"
    if not root.exists():
        return None

    candidates: list[tuple[float, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        debug_path = child / "debug.json"
        metadata_path = child / "metadata.json"
        if not debug_path.exists() and not metadata_path.exists():
            continue

        payload = {}
        try:
            if debug_path.exists():
                payload = _load_json(debug_path)
            elif metadata_path.exists():
                payload = _load_json(metadata_path)
        except Exception:
            payload = {}

        if not isinstance(payload, dict):
            payload = {}

        if not (
            payload.get("parent_composition") is True
            or payload.get("schema_version") == "parent-compose-v1"
        ):
            continue

        try:
            mtime = max(
                debug_path.stat().st_mtime if debug_path.exists() else 0.0,
                metadata_path.stat().st_mtime if metadata_path.exists() else 0.0,
            )
        except OSError:
            mtime = 0.0
        candidates.append((mtime, child))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _discover_live_preview_paths(
    project_dir: Path,
    *,
    mtime_floor: float | None = None,
) -> dict[str, str]:
    """Resolve canonical preview paths for the GUI to display.

    When ``mtime_floor`` is provided, any candidate file with mtime below
    the floor is treated as stale (i.e. left over from a prior round or
    a prior run) and dropped from the result. This is the ONLY way to
    prevent the canonical-render path from carrying yesterday's image
    into today's failed round: the file path doesn't change with the
    round number, so identifying "is this artifact fresh for THIS round"
    has to be done by mtime. The freshness gate on the per-round COPY
    side already exists, but consumers reading ``preview_paths`` from
    the round JSON or live-status JSON go directly to the canonical
    path -- they need the same gate, applied at discover time.

    Pass ``round_wall_started_at`` as the floor inside the round loop;
    leave None outside the loop (e.g. final summary, where we want the
    latest successful artifact regardless of when it was produced).
    """
    previews: dict[str, str] = {}

    def _ok(path: Path) -> bool:
        if not path.exists():
            return False
        if mtime_floor is None:
            return True
        try:
            return path.stat().st_mtime >= mtime_floor
        except OSError:
            return False

    latest_parent_dir = _discover_latest_parent_artifact_dir(project_dir)
    if latest_parent_dir is not None:
        renders_dir = latest_parent_dir / "renders"
        stamped_candidates = [
            renders_dir / "parent_stamped.png",
            renders_dir / "front_all.png",
            renders_dir / "board.png",
        ]
        routed_candidates = [
            renders_dir / "parent_routed.png",
            renders_dir / "routed.png",
            renders_dir / "board_routed.png",
        ]
        stamped_board_candidates = [
            latest_parent_dir / "parent_placed.kicad_pcb",
            latest_parent_dir / "parent_stamped.kicad_pcb",
        ]
        routed_board_candidates = [
            latest_parent_dir / "parent_routed.kicad_pcb",
        ]
        for candidate in stamped_candidates:
            if _ok(candidate):
                previews["parent_stamped_preview"] = str(candidate)
                break
        for candidate in routed_candidates:
            if _ok(candidate):
                previews["parent_routed_preview"] = str(candidate)
                break
        for candidate in stamped_board_candidates:
            if _ok(candidate):
                previews["parent_placed_board"] = str(candidate)
                break
        for candidate in routed_board_candidates:
            if _ok(candidate):
                previews["parent_routed_board"] = str(candidate)
                break
        previews["parent_artifact_dir"] = str(latest_parent_dir)

    sub_root = project_dir / ".experiments" / "subcircuits"
    latest_leaf: tuple[float, Path] | None = None
    latest_leaf_payload: dict[str, Any] = {}
    if sub_root.exists():
        for child in sub_root.iterdir():
            if not child.is_dir():
                continue
            solved_path = child / "solved_layout.json"
            metadata_path = child / "metadata.json"
            debug_path = child / "debug.json"
            if not solved_path.exists():
                continue
            try:
                payload = _load_json(metadata_path) if metadata_path.exists() else {}
            except Exception:
                payload = {}
            if isinstance(payload, dict) and payload.get("parent_composition") is True:
                continue
            try:
                debug_payload = _load_json(debug_path) if debug_path.exists() else {}
            except Exception:
                debug_payload = {}
            try:
                mtime = solved_path.stat().st_mtime
            except OSError:
                continue
            if latest_leaf is None or mtime > latest_leaf[0]:
                latest_leaf = (mtime, child)
                latest_leaf_payload = (
                    debug_payload if isinstance(debug_payload, dict) else {}
                )

    if latest_leaf is not None:
        leaf_dir = latest_leaf[1]
        renders_dir = leaf_dir / "renders"
        leaf_candidates = [
            renders_dir / "routed_front_all.png",
            renders_dir / "pre_route_front_all.png",
            renders_dir / "routed_copper_both.png",
        ]
        for candidate in leaf_candidates:
            if candidate.exists():
                previews["leaf_preview"] = str(candidate)
                break

        latest_round = {}
        extra = latest_leaf_payload.get("extra", {})
        if isinstance(extra, dict):
            all_rounds = extra.get("all_rounds", [])
            if isinstance(all_rounds, list) and all_rounds:
                latest_round = (
                    all_rounds[-1] if isinstance(all_rounds[-1], dict) else {}
                )

        preview_paths = latest_round.get("preview_paths", {})
        if isinstance(preview_paths, dict):
            for source_key, target_key in [
                ("pre_route_front", "leaf_round_pre_route_preview"),
                ("routed_front", "leaf_round_routed_preview"),
                ("routed_copper", "leaf_round_routed_copper_preview"),
            ]:
                value = preview_paths.get(source_key)
                if value:
                    previews[target_key] = str(value)

        board_paths = latest_round.get("board_paths", {})
        if isinstance(board_paths, dict):
            for source_key, target_key in [
                ("illegal_pre_stamp", "leaf_round_illegal_board"),
                ("pre_route", "leaf_round_pre_route_board"),
                ("routed", "leaf_round_routed_board"),
            ]:
                value = board_paths.get(source_key)
                if value:
                    previews[target_key] = str(value)

        previews["leaf_artifact_dir"] = str(leaf_dir)

    return previews


def _write_live_status(
    status_json_path: Path,
    status_txt_path: Path,
    *,
    phase: str,
    rounds_total: int,
    round_num: int,
    best_score: float,
    kept_count: int,
    latest_score: float | None,
    latest_marker: str | None,
    start_ts: float,
    current_stage: str,
    leaf_total: int,
    leaf_accepted: int,
    parent_routed: bool,
    leaf_worker_count: int = 1,
    leaf_workers_active: int = 0,
    leaf_workers_queued: int = 0,
    leaf_workers_completed: int | None = None,
    current_node: str | None = None,
    current_leaf: str | None = None,
    current_parent: str | None = None,
    top_level_status: str | None = None,
    composition_status: str | None = None,
    copper_accounting: dict[str, int] | None = None,
    board_metrics: dict[str, float] | None = None,
    current_action: str | None = None,
    current_command: str | None = None,
    preview_paths: dict[str, str] | None = None,
    leaf_timing_summary: dict[str, Any] | None = None,
) -> None:
    now = time.monotonic()
    elapsed_s = now - start_ts
    normalized_leaf_worker_count = max(1, leaf_worker_count)
    normalized_leaf_workers_active = max(
        0, min(normalized_leaf_worker_count, int(leaf_workers_active or 0))
    )
    normalized_leaf_workers_queued = max(0, int(leaf_workers_queued or 0))
    normalized_leaf_workers_completed = max(
        0,
        int(
            leaf_accepted if leaf_workers_completed is None else leaf_workers_completed
        ),
    )
    progress_pct = (round_num / rounds_total * 100.0) if rounds_total > 0 else 100.0
    copper = dict(copper_accounting or {})
    hierarchy_top_level_status = (
        top_level_status
        if top_level_status is not None
        else ("ready" if parent_routed else "not_ready")
    )
    hierarchy_composition_status = (
        composition_status if composition_status is not None else current_stage
    )

    payload = {
        "phase": phase,
        "pipeline": "hierarchical_subcircuits",
        "round": round_num,
        "total_rounds": rounds_total,
        "progress_percent": round(progress_pct, 2),
        "best_score": round(best_score, 3),
        "latest_score": None if latest_score is None else round(latest_score, 3),
        "latest_marker": latest_marker,
        "kept_count": kept_count,
        "elapsed_s": round(elapsed_s, 1),
        "eta_s": 0.0,
        "current_node": current_node,
        "current_leaf": current_leaf,
        "current_parent": current_parent,
        "current_action": current_action,
        "current_command": current_command,
        "preview_paths": dict(preview_paths or {}),
        "top_level_status": hierarchy_top_level_status,
        "composition_status": hierarchy_composition_status,
        "workers": {
            "total": 1,
            "in_flight": 0 if phase != "running" else 1,
            "idle": 0 if phase == "running" else 1,
            "leaf_workers": normalized_leaf_worker_count,
        },
        "maybe_stuck": False,
        "hierarchy": {
            "current_stage": current_stage,
            "leaf_total": leaf_total,
            "leaf_accepted": leaf_accepted,
            "parent_routed": parent_routed,
            "leaf_parallelism_enabled": normalized_leaf_worker_count > 1,
            "leaf_worker_count": normalized_leaf_worker_count,
            "leaf_workers": {
                "total": normalized_leaf_worker_count,
                "active": normalized_leaf_workers_active,
                "idle": max(
                    0, normalized_leaf_worker_count - normalized_leaf_workers_active
                ),
                "queued": normalized_leaf_workers_queued,
                "completed": normalized_leaf_workers_completed,
            },
            "current_node": current_node,
            "current_leaf": current_leaf,
            "current_parent": current_parent,
            "current_action": current_action,
            "current_command": current_command,
            "preview_paths": dict(preview_paths or {}),
            "top_level_status": hierarchy_top_level_status,
            "composition_status": hierarchy_composition_status,
            "copper_accounting": copper,
            "board_metrics": dict(board_metrics or {}),
            "leaf_timing_summary": dict(leaf_timing_summary or {}),
        },
        "timestamp_epoch_s": time.time(),
    }
    _write_json(status_json_path, payload)

    lines = [
        "=== Hierarchical Autoexperiment Live Status ===",
        f"phase: {phase}",
        "pipeline: hierarchical_subcircuits",
        f"progress: {round_num}/{rounds_total} ({progress_pct:.1f}%)",
        f"best_score: {best_score:.2f}",
        f"latest_score: {'n/a' if latest_score is None else f'{latest_score:.2f}'}",
        f"latest_event: {latest_marker or 'n/a'}",
        f"kept_count: {kept_count}",
        f"elapsed: {_format_mmss(elapsed_s)}",
        f"current_stage: {current_stage}",
        f"current_action: {current_action or 'n/a'}",
        f"current_node: {current_node or 'n/a'}",
        f"current_leaf: {current_leaf or 'n/a'}",
        f"current_parent: {current_parent or 'n/a'}",
        f"current_command: {current_command or 'n/a'}",
        f"leafs: accepted={leaf_accepted} total={leaf_total}",
        (
            "leaf_workers: "
            f"active={normalized_leaf_workers_active}/"
            f"{normalized_leaf_worker_count} "
            f"queued={normalized_leaf_workers_queued} "
            f"completed={normalized_leaf_workers_completed}"
        ),
        f"composition_status: {hierarchy_composition_status}",
        f"top_level_status: {hierarchy_top_level_status}",
        f"parent_routed: {parent_routed}",
    ]
    if copper:
        lines.extend(
            [
                "copper_accounting:",
                (
                    "  preserved_child_traces: "
                    f"{copper.get('preserved_child_trace_count', 0)}/"
                    f"{copper.get('expected_preserved_child_trace_count', 0)}"
                ),
                (
                    "  preserved_child_vias: "
                    f"{copper.get('preserved_child_via_count', 0)}/"
                    f"{copper.get('expected_preserved_child_via_count', 0)}"
                ),
                (f"  routed_total_traces: {copper.get('routed_total_trace_count', 0)}"),
                (f"  routed_total_vias: {copper.get('routed_total_via_count', 0)}"),
                (f"  added_parent_traces: {copper.get('added_parent_trace_count', 0)}"),
                (f"  added_parent_vias: {copper.get('added_parent_via_count', 0)}"),
            ]
        )
    if board_metrics:
        lines.append(
            "board_metrics: "
            f"util={float(board_metrics.get('area_utilization', 0.0)) * 100:.1f}% "
            f"aspect={float(board_metrics.get('aspect_ratio', 0.0)):.2f} "
            f"bbox_util={float(board_metrics.get('bbox_utilization', 0.0)) * 100:.1f}%"
        )
    if preview_paths:
        lines.append("preview_paths:")
        for key, value in sorted(preview_paths.items()):
            lines.append(f"  {key}: {value}")

        board_path_keys = [
            "leaf_round_illegal_board",
            "leaf_round_pre_route_board",
            "leaf_round_routed_board",
            "parent_placed_board",
            "parent_routed_board",
        ]
        board_path_items = [
            (key, preview_paths.get(key, ""))
            for key in board_path_keys
            if preview_paths.get(key)
        ]
        if board_path_items:
            lines.append("kicad_board_paths:")
            for key, value in board_path_items:
                lines.append(f"  {key}: {value}")
    status_txt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_status_txt = status_txt_path.with_suffix(status_txt_path.suffix + ".tmp")
    with open(tmp_status_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp_status_txt, status_txt_path)


def _write_leaf_failure_status(
    project_dir: Path,
    status_json_path: Path,
    reason: str,
    *,
    start_ts: float,
    planned_leaf_paths: set[str],
) -> None:
    """Settle the current leaf-phase status without exposing a previous parent."""
    status = _load_json(status_json_path)
    hierarchy = status["hierarchy"]
    leaf_total, leaf_accepted = _leaf_progress_counts(
        planned_leaf_paths, _accepted_leaf_artifacts(project_dir),
    )
    _write_live_status(
        status_json_path, project_dir / ".experiments" / "run_status.txt",
        phase="failed", rounds_total=status["total_rounds"], round_num=status["round"],
        best_score=status["best_score"], kept_count=status["kept_count"], latest_score=None,
        latest_marker=reason, start_ts=start_ts, current_stage="solve_leafs",
        leaf_total=leaf_total, leaf_accepted=leaf_accepted, parent_routed=False,
        leaf_worker_count=hierarchy["leaf_worker_count"], current_node=status["current_node"],
        current_parent=status["current_parent"], composition_status="leaf_failed",
        current_action=f"{leaf_accepted} of {leaf_total} circuit blocks accepted",
        preview_paths={
            key: value for key, value in _discover_live_preview_paths(project_dir).items()
            if key.startswith("leaf_")
        },
    )


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _archive_run(work_dir: Path, run_id: str, summary: dict[str, Any]) -> Path:
    """Snapshot the current run's artifacts into ``.experiments/runs/<run_id>/``.

    The live ``.experiments/`` files (rounds/, experiments.jsonl, etc.) are
    overwritten on every run. The archive preserves a per-run record so the
    GUI's analysis page can browse history without an SQL layer. We copy the
    JSON-only artifacts (rounds, jsonl, summary, frames metadata) and leave
    the heavy renders/PCBs in ``.experiments/subcircuits/`` and
    ``.experiments/hierarchical_autoexperiment/`` -- those are typically
    only useful for the most recent run.
    """
    archive_root = work_dir / "runs" / run_id
    archive_root.mkdir(parents=True, exist_ok=True)
    _write_json(archive_root / "summary.json", summary)

    jsonl_src = work_dir / "experiments.jsonl"
    if jsonl_src.exists():
        shutil.copy2(str(jsonl_src), str(archive_root / "experiments.jsonl"))

    rounds_src = work_dir / "rounds"
    if rounds_src.exists():
        rounds_dst = archive_root / "rounds"
        rounds_dst.mkdir(exist_ok=True)
        for f in sorted(rounds_src.iterdir()):
            if f.is_file() and f.suffix == ".json":
                shutil.copy2(str(f), str(rounds_dst / f.name))

    return archive_root


def _leaf_summary(leaf: dict[str, Any]) -> dict[str, Any]:
    """Lean per-leaf record for round JSON.

    Strip the full `solved_layout` blob (which can be hundreds of KB per
    leaf and is written to `.experiments/subcircuits/<slug>/solved_layout.json`
    anyway). Retain the identifying bits a human needs to locate the artifact
    on disk and a handful of counts for quick grep.
    """
    solved = leaf.get("solved_layout") or {}
    validation = leaf.get("validation") or (
        solved.get("validation") if isinstance(solved, dict) else {}
    )
    accepted = False
    if isinstance(validation, dict):
        accepted = bool(validation.get("accepted"))
    return {
        "sheet_name": leaf.get("sheet_name", ""),
        "instance_path": leaf.get("instance_path", ""),
        "artifact_dir": leaf.get("artifact_dir", ""),
        "trace_count": int(leaf.get("trace_count", 0) or 0),
        "via_count": int(leaf.get("via_count", 0) or 0),
        "accepted": accepted,
    }


def _write_round_detail(
    rounds_dir: Path,
    round_result: HierarchyRound,
    *,
    accepted_leafs: list[dict[str, Any]],
    all_leafs: list[dict[str, Any]],
    solve_exit_code: int,
    parent_route_exit_code: int | None,
    solve_stdout: str,
    solve_stderr: str,
    parent_route_stdout: str,
    parent_route_stderr: str,
    parent_copper_accounting: dict[str, int] | None = None,
    parent_routed_validation: dict[str, Any] | None = None,
    preview_paths: dict[str, str] | None = None,
) -> None:
    payload = {
        "round": round_result.round_num,
        "round_num": round_result.round_num,
        "seed": round_result.seed,
        "mode": round_result.mode,
        "score": round_result.score,
        "kept": round_result.kept,
        "duration_s": round_result.duration_s,
        "latest_stage": round_result.latest_stage,
        "timing_breakdown": dict(round_result.timing_breakdown),
        "leaf_timing_summary": dict(round_result.leaf_timing_summary),
        "hierarchy": {
            "leaf_total": round_result.leaf_total,
            "leaf_accepted": round_result.leaf_accepted,
            "parent_composed": round_result.parent_composed,
            "parent_routed": round_result.parent_routed,
            "accepted_trace_count": round_result.accepted_trace_count,
            "accepted_via_count": round_result.accepted_via_count,
            "leaf_names": round_result.leaf_names,
            "accepted_leaf_names": round_result.accepted_leaf_names,
            "score_breakdown": dict(round_result.score_breakdown),
            "score_notes": list(round_result.score_notes),
            "tier": round_result.tier,
            "improvement_vs_best": round_result.improvement_vs_best,
            "timing_breakdown": dict(round_result.timing_breakdown),
            "leaf_timing_summary": dict(round_result.leaf_timing_summary),
        },
        "artifacts": {
            "artifact_root": round_result.artifact_root,
            "parent_output_json": round_result.parent_output_json,
            "parent_copper_accounting": dict(parent_copper_accounting or {}),
            "parent_routed_validation": dict(parent_routed_validation or {}),
            "parent_board_paths": {
                "parent_placed_board": str(
                    (preview_paths or {}).get("parent_placed_board", "") or ""
                ),
                "parent_routed_board": str(
                    (preview_paths or {}).get("parent_routed_board", "") or ""
                ),
            },
            "preview_paths": dict(preview_paths or {}),
        },
        "commands": {
            "solve_exit_code": solve_exit_code,
            "parent_route_exit_code": parent_route_exit_code,
        },
        # Lean per-leaf summary -- the full solved_layout dict lives on disk
        # at each artifact_dir/solved_layout.json. Dumping it here inflated
        # round JSON to ~2.4 MB with no consumer reading it from inside the
        # round file.
        "accepted_leaf_artifacts": [_leaf_summary(leaf) for leaf in accepted_leafs],
        "all_leaf_artifacts": [_leaf_summary(leaf) for leaf in all_leafs],
        "logs": {
            "solve_stdout_tail": solve_stdout[-12000:],
            "solve_stderr_tail": solve_stderr[-12000:],
            "parent_route_stdout_tail": parent_route_stdout[-12000:],
            "parent_route_stderr_tail": parent_route_stderr[-12000:],
        },
    }
    _write_json(rounds_dir / f"round_{round_result.round_num:04d}.json", payload)


def _write_frame_metadata(
    frames_dir: Path,
    round_result: HierarchyRound,
) -> None:
    payload = {
        "round_num": round_result.round_num,
        "kept": round_result.kept,
        "accepted": round_result.kept,
        "score": round_result.score,
        "mode": round_result.mode,
        "stage": round_result.latest_stage,
        "latest_stage": round_result.latest_stage,
        "leaf_total": round_result.leaf_total,
        "leaf_accepted": round_result.leaf_accepted,
        "parent_routed": round_result.parent_routed,
        "parent_composed": round_result.parent_composed,
        "accepted_trace_count": round_result.accepted_trace_count,
        "accepted_via_count": round_result.accepted_via_count,
        "score_breakdown": dict(round_result.score_breakdown),
        "score_notes": list(round_result.score_notes),
        "tier": round_result.tier,
        "improvement_vs_best": round_result.improvement_vs_best,
        "timing_breakdown": dict(round_result.timing_breakdown),
        "leaf_timing_summary": dict(round_result.leaf_timing_summary),
        "sheet_name": ", ".join(round_result.accepted_leaf_names[:3])
        if round_result.accepted_leaf_names
        else "",
        "instance_path": round_result.parent_output_json,
        "artifact_root": round_result.artifact_root,
        "parent_output_json": round_result.parent_output_json,
        "details": round_result.details,
    }
    _write_json(frames_dir / f"frame_{round_result.round_num:04d}.json", payload)


def _leaf_feasible_min_board(
    leaf_artifacts: list[dict[str, Any]] | None,
    spacing_mm: float = 4.0,
    edge_margin_mm: float = 4.0,
) -> tuple[float, float] | None:
    """Return (min_width, min_height) the parent board needs to hold its leaves.

    Loose lower bound: each single leaf must fit inside the board (max
    dimension wins), and there's enough total area for ~half the leaves
    per side (two-layer stacking is typical). Returns None when no leaf
    data is available so the caller can skip clamping on round 1.
    """
    if not leaf_artifacts:
        return None
    max_w = 0.0
    max_h = 0.0
    total_area = 0.0
    count = 0
    for leaf in leaf_artifacts:
        sl = leaf.get("solved_layout", {}) if isinstance(leaf, dict) else {}
        bb = sl.get("bounding_box", {}) if isinstance(sl, dict) else {}
        try:
            w = float(bb.get("width_mm") or 0.0)
            h = float(bb.get("height_mm") or 0.0)
        except (TypeError, ValueError):
            continue
        if w <= 0.0 or h <= 0.0:
            continue
        max_w = max(max_w, w)
        max_h = max(max_h, h)
        total_area += w * h
        count += 1
    if count == 0 or total_area <= 0.0:
        return None
    # Area budget assumes ~50% two-layer stacking and 10% packing overhead.
    per_side_area = total_area * 0.55
    slack = max(spacing_mm, 2.0) + max(edge_margin_mm, 1.0)
    area_derived_w = math.sqrt(per_side_area)
    min_w = max(max_w, area_derived_w) + 2 * slack
    min_h = max(max_h, per_side_area / max(min_w, 1.0)) + 2 * slack
    return (round(min_w, 2), round(min_h, 2))


def _random_sample_config(
    search_space: Mapping[str, Mapping[str, Any]],
    rng: random.Random,
    enable_board_size: bool = False,
    min_board_wh: tuple[float, float] | None = None,
) -> dict[str, int | float]:
    """Uniform random sample across the full search space.

    Drop-in alternative to _mutate_config for parameter sweeps. Every param
    in search_space is sampled uniformly from [min, max] (after optional
    --param-ranges narrowing). Integer params are rounded.

    Used by --random-search to give each param coverage independent of any
    incumbent best config -- needed when the goal is per-param sensitivity
    analysis rather than greedy hill climbing.
    """
    sampled: dict[str, int | float] = {}
    for key, spec in search_space.items():
        spec_min = float(spec["min"])
        spec_max = float(spec["max"])
        spec_type = str(spec["type"])
        if not enable_board_size and key in {"board_width_mm", "board_height_mm"}:
            continue
        if min_board_wh is not None:
            if key == "board_width_mm":
                spec_min = max(spec_min, float(min_board_wh[0]))
                if spec_min > spec_max:
                    spec_min = spec_max
            elif key == "board_height_mm":
                spec_min = max(spec_min, float(min_board_wh[1]))
                if spec_min > spec_max:
                    spec_min = spec_max
        if spec_min >= spec_max:
            new_val = spec_min
        else:
            new_val = rng.uniform(spec_min, spec_max)
        if spec_type == "int":
            new_val = int(round(new_val))
        else:
            new_val = round(new_val, 4)
        sampled[key] = new_val
    return sampled


def _mutate_config(
    base_config: dict[str, Any],
    search_space: Mapping[str, Mapping[str, Any]],
    rng: random.Random,
    mutation_rate: float = 0.3,
    enable_board_size: bool = False,
    min_board_wh: tuple[float, float] | None = None,
) -> dict[str, int | float]:
    """Mutate numeric config parameters using Gaussian perturbation.

    Each parameter in search_space has a mutation_rate chance of being
    perturbed. Perturbation is Gaussian with the configured sigma, clamped
    to [min, max]. Integer params are rounded after perturbation.

    When `min_board_wh` is provided, board_width_mm / board_height_mm are
    clamped to at least that floor so the mutator can't produce a board
    too small to hold the currently-solved leaves.

    Returns a new dict with only the mutated keys (sparse overlay suitable
    for writing as a JSON config file that merges with DEFAULT_CONFIG).
    """
    mutated = {}
    for key, spec in search_space.items():
        spec_min = float(spec["min"])
        spec_max = float(spec["max"])
        spec_sigma = float(spec["sigma"])
        spec_type = str(spec["type"])
        if not enable_board_size and key in {"board_width_mm", "board_height_mm"}:
            continue
        if min_board_wh is not None:
            if key == "board_width_mm":
                spec_min = max(spec_min, float(min_board_wh[0]))
                if spec_min > spec_max:
                    spec_min = spec_max
            elif key == "board_height_mm":
                spec_min = max(spec_min, float(min_board_wh[1]))
                if spec_min > spec_max:
                    spec_min = spec_max
        if rng.random() > mutation_rate:
            continue
        current = base_config.get(
            key,
            spec.get("default", (spec_min + spec_max) / 2),
        )
        if isinstance(current, set):
            continue
        current = float(current)
        delta = rng.gauss(0.0, spec_sigma)
        new_val = current + delta
        new_val = max(spec_min, min(spec_max, new_val))
        if spec_type == "int":
            new_val = int(round(new_val))
        else:
            new_val = round(new_val, 4)
        mutated[key] = new_val
    return mutated



def _config_overlay_from_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    overlay: dict[str, Any] = {}
    for key, value in config.items():
        if key not in DEFAULT_CONFIG or DEFAULT_CONFIG[key] != value:
            overlay[key] = value
    return overlay


def _build_solve_cmd(
    *,
    schematic: Path,
    pcb: Path,
    rounds: int,
    seed: int,
    config: str | None,
    only: list[str],
    workers: int,
    fast_smoke: bool = False,
    leaf_order: list[str] | None = None,
    experiment_round: int = 0,
) -> list[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "solve_subcircuits.py"),
        str(schematic),
        "--pcb",
        str(pcb),
        "--rounds",
        str(max(1, rounds)),
        "--seed",
        str(seed),
        "--route",
        "--json",
        "--workers",
        str(max(1, workers)),
        "--experiment-round",
        str(int(experiment_round)),
    ]
    if fast_smoke:
        cmd.append("--fast-smoke")
    if config:
        cmd.extend(["--config", config])
    for selector in only:
        cmd.extend(["--only", selector])
    for selector in leaf_order or []:
        cmd.extend(["--leaf-order", selector])
    return cmd


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hierarchical subcircuit autoexperiment orchestrator"
    )
    parser.add_argument(
        "pcb",
        nargs="?",
        default=str(DEFAULT_PCB) if DEFAULT_PCB else None,
        help="Top-level PCB path (auto-detected from *.kicad_pro)",
    )
    parser.add_argument(
        "--schematic",
        default=str(DEFAULT_SCHEMATIC) if DEFAULT_SCHEMATIC else None,
        help="Top-level schematic path (auto-detected from *.kicad_pro)",
    )
    parser.add_argument(
        "--rounds",
        "-n",
        type=int,
        default=3,
        help="Number of hierarchical experiment rounds (default 3; 3x3 leaf attempts with --leaf-rounds)",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=0,
        help="Leaf solve worker count (0 = auto-select based on leaf count and CPU availability)",
    )
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Pass through fast smoke mode to leaf solving for faster routed verification rounds",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master RNG seed",
    )
    parser.add_argument(
        "--config",
        help="Optional project config path passed through to child commands",
    )
    parser.add_argument(
        "--param-ranges",
        help="JSON file with parameter min/max bounds to constrain mutation search space",
    )
    parser.add_argument(
        "--parent",
        default="/",
        help="Parent selector for hierarchical parent composition and routing",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Restrict to specific leaf selectors",
    )
    parser.add_argument(
        "--leaf-rounds",
        type=int,
        default=3,
        help="Leaf solve rounds per experiment round (default 3; 3 rounds x 3 leaf-rounds = 9 leaf attempts)",
    )
    parser.add_argument(
        "--unroutable-abort-rounds",
        type=int,
        default=1,
        help=(
            "Abort the search after a leaf fails STRUCTURALLY (router throw or "
            "unrepairable illegal placement) this many consecutive rounds "
            "(default 1). Each round already exhausts the leaf's full internal "
            "ladder (12 rounds x 4 canvas fills), so retrying a structurally "
            "unroutable leaf only marches the build into the watchdog wall "
            "(rc=-9, no board, no log); aborting surfaces a fast route failure "
            "naming the leaf. 0 disables (retry to --rounds)."
        ),
    )

    parser.add_argument(
        "--max-wall-s",
        type=float,
        default=0.0,
        help=(
            "Soft wall-clock budget (seconds) for the whole outer search. Before "
            "launching a round, if the elapsed time plus the running estimate of a "
            "round's duration would exceed this budget, finalize the best-so-far "
            "board instead of starting a round that can't finish. Prevents the "
            "harness watchdog from SIGKILLing the build with ZERO artifacts (worse "
            "than an honest rc=6/7 partial). 0 disables (run to --rounds)."
        ),
    )
    parser.add_argument(
        "--status-file",
        default="run_status.json",
        help="Status JSON filename inside .experiments/",
    )
    parser.add_argument(
        "--log",
        default="experiments.jsonl",
        help="JSONL log filename inside .experiments/",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output best top-level artifact directory marker file",
    )
    parser.add_argument(
        "--random-search",
        action="store_true",
        help=(
            "Sample each parameter uniformly from its search-space [min, max] "
            "every round, instead of Gaussian mutation around the current best. "
            "Required for per-parameter sensitivity analysis (avoids the "
            "greedy hill-climb bias)."
        ),
    )
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--leaves-only",
        action="store_true",
        help=(
            "Only solve leaves (skip parent compose/route). Use when "
            "exploring leaf candidates before manually pinning leaves and "
            "running parent compose separately."
        ),
    )
    phase_group.add_argument(
        "--parents-only",
        action="store_true",
        help=(
            "Only run the parent compose/route phase, skipping leaf solve. "
            "Uses whatever leaf state is on disk (typically pinned via "
            "pins.json). Each round still varies parent-side knobs."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, history=None) -> int:
    args = parse_args(argv or sys.argv[1:])

    project_dir = Path(args.pcb).resolve().parent
    pcb = Path(args.pcb).resolve()
    schematic = Path(args.schematic).resolve()

    if not pcb.exists():
        print(f"error: pcb not found: {pcb}", file=sys.stderr)
        return 2
    if not schematic.exists():
        print(f"error: schematic not found: {schematic}", file=sys.stderr)
        return 2

    planned_leaf_paths = _planned_leaf_paths(schematic, args.parent)
    planned_leaf_total = len(planned_leaf_paths)

    work_dir = project_dir / ".experiments"
    work_dir.mkdir(parents=True, exist_ok=True)
    rounds_dir = work_dir / "rounds"
    frames_dir = work_dir / "frames"
    best_dir = work_dir / "best"
    hierarchy_dir = work_dir / "hierarchical_autoexperiment"

    for path in (rounds_dir, frames_dir, best_dir, hierarchy_dir):
        path.mkdir(parents=True, exist_ok=True)

    log_path = work_dir / args.log
    status_json_path = work_dir / args.status_file
    status_txt_path = work_dir / "run_status.txt"

    _safe_unlink(log_path)
    _safe_unlink(status_json_path)
    _safe_unlink(status_txt_path)
    _safe_unlink(work_dir / "stop.now")

    def _sigterm_handler(signum: int, frame: Any) -> None:
        _request_stop(work_dir)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    master_seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
    rng = random.Random(master_seed)
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
    # Run identity for the on-disk archive: timestamp-master_seed. Stable
    # for resume scenarios (same seed → same archive dir), unique across
    # different runs since timestamps tick second-by-second.
    run_id = f"{start_iso.replace(':', '').replace('-', '')}-{master_seed}"

    requested_workers = int(args.workers or 0)
    available_cpus = max(1, int(os.cpu_count() or 1))
    if requested_workers > 0:
        effective_workers = max(1, requested_workers)
    else:
        effective_workers = min(available_cpus, 6)
    effective_workers = max(1, effective_workers)

    print("=== Hierarchical Autoexperiment Starting ===")
    print(f"Project:      {project_dir}")
    print(f"Schematic:    {schematic}")
    print(f"PCB:          {pcb}")
    print(f"Rounds:       {args.rounds}")
    print(f"Leaf rounds:  {args.leaf_rounds}")
    print(f"Parent:       {args.parent}")
    print(f"Master seed:  {master_seed}")
    print(f"Workers:      {effective_workers} (requested={requested_workers})")
    print(f"Fast smoke:   {args.fast_smoke}")
    print(f"Search:       {'random uniform' if args.random_search else 'greedy mutation around best'}")
    print("Mode:         subcircuit leaf bottom-up only")
    print()

    start_ts = time.monotonic()
    best_round: HierarchyRound | None = None
    routed_candidates: list[dict[str, Any]] = []
    # The final status must not collapse to 0/0 just because no round was ever
    # KEPT (a kept round requires a routed parent, so a routing wall zeroes the
    # reported leaf counts). Keep the last round's record as the fallback so the
    # completion status still reports the leaves that were accepted.
    last_round: HierarchyRound | None = None
    resolved_config_path = args.config
    if not resolved_config_path:
        discovered_config_path = discover_project_config(project_dir)
        if discovered_config_path is not None:
            resolved_config_path = str(discovered_config_path)
    _base_project_config = load_project_config(resolved_config_path) if resolved_config_path else {}
    _initial_config = {**DEFAULT_CONFIG, **_base_project_config}
    _best_config = dict(_initial_config)

    # Bring the project's DRC floors down to the fab capability before anything
    # loads a board -- see _run_layout, which does the same for the fast engine.
    from kicraft.autoplacer.fab_profile import stamp_fab_floors_for_project

    stamp_fab_floors_for_project(project_dir, _initial_config)
    # Units live only in this invocation: prior runs cannot seed the cache.
    convergence_units: dict[str, tuple[str, ...]] = {}
    convergence_input = _convergence_inputs(project_dir, resolved_config_path)
    leaf_config_path: str | None = None
    leaf_config_digest = ""

    effective_search_space = dict(CONFIG_SEARCH_SPACE)
    param_ranges_path = args.param_ranges
    if param_ranges_path:
        try:
            with open(param_ranges_path, "r", encoding="utf-8") as f:
                user_ranges = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"  [param-ranges] ERROR: failed to load {param_ranges_path}: {exc}",
                file=sys.stderr,
            )
            user_ranges = {}
        if not isinstance(user_ranges, dict):
            print(
                f"  [param-ranges] ERROR: expected JSON object at root, got {type(user_ranges).__name__}",
                file=sys.stderr,
            )
            user_ranges = {}
        applied_count = 0
        skipped_keys: list[str] = []
        for key, bounds in user_ranges.items():
            if not isinstance(bounds, list) or len(bounds) < 2:
                continue
            if key not in effective_search_space:
                skipped_keys.append(key)
                continue
            try:
                lo, hi = float(bounds[0]), float(bounds[1])
            except (TypeError, ValueError):
                continue
            result = normalize_bounds(key, lo, hi, effective_search_space[key])
            if result is None:
                print(
                    f"  [param-ranges] WARNING: {key} range is empty after "
                    f"normalization, skipping",
                    file=sys.stderr,
                )
                continue
            norm_lo, norm_hi = result
            effective_search_space[key] = {
                **effective_search_space[key],
                "min": norm_lo,
                "max": norm_hi,
            }
            applied_count += 1
        if applied_count:
            print(f"  [param-ranges] {applied_count} search-space bounds applied from {param_ranges_path}")
        if skipped_keys:
            print(
                f"  [param-ranges] NOTE: {len(skipped_keys)} key(s) not in search space: "
                f"{', '.join(skipped_keys[:5])}",
                file=sys.stderr,
            )
        if not applied_count and not skipped_keys:
            print(
                f"  [param-ranges] WARNING: 0 bounds applied from {param_ranges_path} "
                f"(keys may not match CONFIG_SEARCH_SPACE)",
                file=sys.stderr,
            )

    _write_live_status(
        status_json_path,
        status_txt_path,
        phase="running",
        rounds_total=args.rounds,
        round_num=0,
        best_score=0.0,
        kept_count=0,
        latest_score=None,
        latest_marker="starting hierarchical run",
        start_ts=start_ts,
        current_stage="startup",
        leaf_total=planned_leaf_total,
        leaf_accepted=0,
        parent_routed=False,
        leaf_worker_count=effective_workers,
        leaf_workers_active=0,
        leaf_workers_queued=0,
        leaf_workers_completed=0,
        current_node=args.parent,
        current_parent=args.parent,
        top_level_status="pending",
        composition_status="startup",
        copper_accounting={},
    )

    # Every WHETHER-to-run-another-round policy -- stop, round count, wall
    # budget (+ the one-shot rescue round for unpinned leaves), streak aborts,
    # parent cap-out, keep/best -- lives in the scheduler; the loop body below
    # is mechanism only. See docs/plans/autoexperiment-round-scheduler.md.
    scheduler = RoundScheduler(
        rounds=args.rounds,
        max_wall_s=float(getattr(args, "max_wall_s", 0.0) or 0.0),
        unroutable_abort_rounds=args.unroutable_abort_rounds,
        quality_abort_rounds=int(getattr(args, "quality_abort_rounds", 2) or 0),
        rescue_enabled=not (args.only or args.parents_only),
        unpinned_leaves=lambda rn: _unpinned_leaf_selectors(
            rounds_dir, rn, project_dir
        ),
    )

    leaf_phase_timed_out = False
    while True:
        elapsed_s = time.monotonic() - start_ts
        decision = scheduler.plan_next(
            elapsed_s=elapsed_s,
            stop_requested=_check_stop_request(work_dir),
        )
        if isinstance(decision, Finalize):
            if decision.announce:
                print(decision.reason)
            leaf_phase_timed_out = (
                decision.announce and last_round is None and not args.parents_only
                and scheduler.max_wall_s > 0 and elapsed_s >= scheduler.max_wall_s
            )
            break
        plan = decision
        round_num = plan.round_num
        if plan.note:
            print(plan.note)

        _round_mono_start = time.monotonic()
        round_seed = rng.randint(0, 2**31 - 1)
        round_mutated: dict[str, int | float] = {}
        round_dir = hierarchy_dir / f"round_{round_num:04d}"
        parent_output_json = round_dir / "parent_pipeline.json"
        round_dir.mkdir(parents=True, exist_ok=True)
        # Scrub stale outputs from any prior run that left files in this
        # round_dir (e.g. a killed orphan, or a run whose
        # _purge_prior_run_artifacts was bypassed). The directory must
        # reflect ONLY this round's output -- otherwise the GUI shows a
        # round_NNNN preview that's actually from a different run, and
        # users debug from garbage. Belt-and-suspenders alongside the
        # mtime-freshness gate at the copy site below.
        for _stale_name in (
            "parent_routed.png",
            "parent_stamped.png",
            "parent_pipeline.json",
        ):
            _stale_path = round_dir / _stale_name
            if _stale_path.exists():
                try:
                    _stale_path.unlink()
                except OSError:
                    pass
        # Wall-clock timestamp at round start, used to gate the per-round
        # render-snapshot copy below: any source render with mtime < this
        # is from a prior round (or prior run) and must NOT be copied
        # into this round's directory. time.time() not _timing_now()
        # because file mtimes are wall-clock, not monotonic.
        round_wall_started_at = time.time()

        def _fresh_for_this_round(p: Path) -> bool:
            try:
                return p.stat().st_mtime >= round_wall_started_at
            except OSError:
                return False

        round_candidate_config = dict(_best_config)
        current_round_config = resolved_config_path

        # Compute a feasible lower bound for board dimensions based on the
        # most-recent accepted leaves so board-size mutation can't shrink
        # the board below what the current leaves require. Round 1 has no
        # prior leaves on disk, so the floor falls back to the search-space
        # minimum.
        min_board_wh = _leaf_feasible_min_board(
            _accepted_leaf_artifacts(project_dir),
            spacing_mm=float(_best_config.get("parent_spacing_mm", 4.0) or 4.0),
            edge_margin_mm=float(_best_config.get("edge_margin_mm", 4.0) or 4.0),
        )

        if args.random_search:
            round_mutated = _random_sample_config(
                effective_search_space,
                rng,
                enable_board_size=bool(_best_config.get("enable_board_size_search", False)),
                min_board_wh=min_board_wh,
            )
        else:
            round_mutated = _mutate_config(
                _best_config,
                effective_search_space,
                rng,
                enable_board_size=bool(_best_config.get("enable_board_size_search", False)),
                min_board_wh=min_board_wh,
            )
        round_candidate_config.update(round_mutated)
        enforce_param_constraints(round_candidate_config)

        # Scheduler re-fit backoff (self-eval 2026-07-17 T3): after a round
        # whose routed parent was rejected with the re-fit candidate as
        # winner, force the compose to run pass-1 candidates only.
        if plan.parent_refit is False:
            _pp = dict(round_candidate_config.get("parent_placement") or {})
            _cs = dict(_pp.get("candidate_search") or {})
            _cs["parent_refit"] = False
            _pp["candidate_search"] = _cs
            round_candidate_config["parent_placement"] = _pp
        # Ordinary open counts drive congestion growth, but they say nothing
        # about a four-layer draft's return corridor or rated copper paths.
        # Keep that profile's bounded placement search independent of the
        # ordinary-only backoff; native acceptance ranks the candidates.
        if (plan.seed_overhead_scale > 1.0
                and round_candidate_config.get("usb_stack_profile") != USB_FOUR_LAYER_PROFILE):
            _base_overhead = float(
                round_candidate_config.get("parent_seed_area_overhead", 2.5)
            )
            # Clamp the product to the search-space ceiling: the base may
            # already sit at the mutated max (3.5), and scaling it up to 7.0
            # buys an oversized seed the search space deliberately excludes
            # (2026-07-19 review §2.7).
            _overhead_cap = float(
                CONFIG_SEARCH_SPACE.get("parent_seed_area_overhead", {}).get(
                    "max", 3.5
                )
            )
            round_candidate_config["parent_seed_area_overhead"] = min(
                _base_overhead * plan.seed_overhead_scale, _overhead_cap
            )
            print(
                f"[congestion-growth] round {round_num}: "
                f"parent_seed_area_overhead {_base_overhead:.2f} -> "
                f"{round_candidate_config['parent_seed_area_overhead']:.2f} "
                f"(x{plan.seed_overhead_scale:.1f} after rejected-unconnected "
                f"round(s), cap {_overhead_cap:.1f})"
            )

        # Also enforce the feasibility floor on the base (non-mutated) config
        # so a too-small seed value isn't silently carried over when the
        # parameter isn't selected for mutation this round.
        if min_board_wh is not None:
            bw = float(round_candidate_config.get("board_width_mm", 0.0) or 0.0)
            bh = float(round_candidate_config.get("board_height_mm", 0.0) or 0.0)
            if bw > 0 and bw < min_board_wh[0]:
                round_candidate_config["board_width_mm"] = min_board_wh[0]
            if bh > 0 and bh < min_board_wh[1]:
                round_candidate_config["board_height_mm"] = min_board_wh[1]
        if round_candidate_config != _initial_config:
            round_config_file = round_dir / "round_config.json"
            round_config_overlay = _config_overlay_from_defaults(round_candidate_config)
            serializable = jsonable_config_value(round_config_overlay)
            with open(round_config_file, "w", encoding="utf-8") as f:
                json.dump(serializable, f, indent=2)
                f.write("\n")
            current_round_config = str(round_config_file)
        if round_mutated:
            print(
                f"  [mutate] {len(round_mutated)} params: "
                f"{', '.join(f'{k}={v}' for k, v in sorted(round_mutated.items())[:5])}"
            )

        _write_live_status(
            status_json_path,
            status_txt_path,
            phase="running",
            rounds_total=args.rounds,
            round_num=round_num,
            best_score=max(scheduler.best_score, 0.0),
            kept_count=scheduler.kept_count,
            latest_score=None,
            latest_marker=f"round {round_num} started",
            start_ts=start_ts,
            current_stage="solve_leafs",
            leaf_total=planned_leaf_total,
            leaf_accepted=0,
            parent_routed=False,
            leaf_worker_count=effective_workers,
            leaf_workers_active=min(effective_workers, 1),
            leaf_workers_queued=0,
            leaf_workers_completed=0,
            current_node=args.parent,
            current_parent=args.parent,
            top_level_status="pending",
            composition_status="solving_leafs",
            copper_accounting={},
            current_action="starting leaf solve round",
            current_command=" ".join(
                _build_solve_cmd(
                    schematic=schematic,
                    pcb=pcb,
                    rounds=args.leaf_rounds,
                    seed=round_seed,
                    config=current_round_config,
                    only=list(plan.only) or args.only,
                    workers=effective_workers,
                    fast_smoke=args.fast_smoke,
                    leaf_order=[],
                    experiment_round=round_num,
                )
            ),
            preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
            leaf_timing_summary={},
        )

        t0 = time.monotonic()

        previous_round_path = rounds_dir / f"round_{round_num - 1:04d}.json"
        previous_leaf_order: list[str] = []
        if previous_round_path.exists():
            try:
                previous_payload = _load_json(previous_round_path)
            except Exception:
                previous_payload = {}
            if isinstance(previous_payload, dict):
                previous_leaf_timing = previous_payload.get("leaf_timing_summary", {})
                if not isinstance(previous_leaf_timing, dict):
                    previous_leaf_timing = {}
                previous_all_leafs = previous_payload.get("all_leaf_artifacts", [])
                if not isinstance(previous_all_leafs, list):
                    previous_all_leafs = []
                previous_leaf_order = _leaf_schedule_order(
                    previous_all_leafs,
                    previous_leaf_timing,
                )

        # Freeze the leaf solve configuration for this invocation. Parent
        # search still receives its independently mutated round configuration.
        # A changed input invalidates every unit and starts a new leaf config.
        reuse_enabled = not (args.only or args.parents_only)
        current_input = _convergence_inputs(project_dir, resolved_config_path) if reuse_enabled else ""
        if reuse_enabled and current_input != convergence_input:
            convergence_units.clear()
            convergence_input = current_input
            leaf_config_path = None
        if leaf_config_path:
            try:
                config_digest = hashlib.sha256(Path(leaf_config_path).read_bytes()).hexdigest()
            except OSError:
                config_digest = ""
            if config_digest != leaf_config_digest:
                convergence_units.clear()
                leaf_config_path = None
        if reuse_enabled and leaf_config_path is None:
            leaf_config_file = work_dir / "leaf_convergence_config.json"
            _write_json(leaf_config_file, jsonable_config_value(
                _config_overlay_from_defaults(round_candidate_config)
            ))
            leaf_config_path = str(leaf_config_file)
            leaf_config_digest = hashlib.sha256(leaf_config_file.read_bytes()).hexdigest()
        reused = _reusable_leaf_paths(project_dir, convergence_units) if current_input else set()
        solve_selectors = list(plan.only) or args.only
        skip_converged_solve = False
        if reuse_enabled and reused:
            solve_selectors, skip_converged_solve = _convergence_selectors(
                planned_leaf_paths, reused, list(plan.only)
            )
            print(f"[leaf-convergence] reused {len(reused)} accepted leaf(s); "
                  f"resolving {len(solve_selectors)} unresolved: {', '.join(solve_selectors)}")

        solve_cmd = _build_solve_cmd(
            schematic=schematic,
            pcb=pcb,
            rounds=args.leaf_rounds,
            seed=round_seed,
            config=leaf_config_path if reuse_enabled else current_round_config,
            only=solve_selectors,
            workers=effective_workers,
            fast_smoke=args.fast_smoke,
            leaf_order=previous_leaf_order,
            experiment_round=round_num,
        )
        leaf_timing_summary: dict[str, Any] = {}
        _write_live_status(
            status_json_path,
            status_txt_path,
            phase="running",
            rounds_total=args.rounds,
            round_num=round_num,
            best_score=max(scheduler.best_score, 0.0),
            kept_count=scheduler.kept_count,
            latest_score=None,
            latest_marker=f"round {round_num} leaf solve launched",
            start_ts=start_ts,
            current_stage="solve_leafs",
            leaf_total=planned_leaf_total,
            leaf_accepted=0,
            parent_routed=False,
            leaf_worker_count=effective_workers,
            leaf_workers_active=min(effective_workers, 1),
            leaf_workers_queued=0,
            leaf_workers_completed=0,
            current_node=args.parent,
            current_parent=args.parent,
            top_level_status="pending",
            composition_status="solving_leafs",
            copper_accounting={},
            current_action="running solve_subcircuits",
            current_command=" ".join(solve_cmd),
            preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
            leaf_timing_summary=leaf_timing_summary,
        )
        round_timing_breakdown: dict[str, float] = {}
        solve_rc: int = 0
        solve_stdout: str = ""
        solve_stderr: str = ""
        prior_snapshots: set[Path] = set()
        if args.parents_only or skip_converged_solve:
            # Skip the leaf solve subprocess entirely. The composer will
            # use whatever leaf state is already on disk (typically a
            # pinned-leaf set from a prior --leaves-only run).
            print(
                f"[round {round_num}] "
                f"{'all leaves accepted' if skip_converged_solve else '--parents-only'}: "
                f"skipping leaf solve, using existing leaf artifacts on disk"
            )
        else:
            solve_env: dict[str, str] | None = None
            phase_deadline = start_ts + scheduler.max_wall_s if scheduler.max_wall_s > 0 else None
            if phase_deadline is not None:
                solve_env = dict(os.environ)
                # Let cooperative workers return and persist their results
                # before the subprocess deadline enforces the hard boundary.
                reserve = min(5.0, scheduler.max_wall_s * 0.05)
                solve_env[LEAF_PHASE_DEADLINE_ENV] = str(phase_deadline - reserve)
            if plan.leaf_deadline_s is not None:
                # Rescue round: clamp the solve's per-leaf deadline to its
                # budget slice -- the inherited KICRAFT_LEAF_SOLVE_MAX_WALL_S
                # was sized for a full round and may exceed what is left.
                if solve_env is None:
                    solve_env = dict(os.environ)
                solve_env["KICRAFT_LEAF_SOLVE_MAX_WALL_S"] = (
                    f"{plan.leaf_deadline_s:.0f}"
                )
            if history:
                solve_env = history.child_env(solve_env)
            if reuse_enabled:
                prior_snapshots = set(
                    (project_dir / ".experiments" / "subcircuits").glob(
                        "*/round_*"
                    )
                )
            solve_start_ts = _timing_now()
            solve_rc, solve_stdout, solve_stderr = _run_command(
                solve_cmd,
                cwd=project_dir,
                env=solve_env,
                timeout_s=phase_deadline - time.monotonic() if phase_deadline is not None else None,
            )
            terminal_failures = _terminal_leaf_failures(solve_stderr)
            solve_evidence_path = round_dir / "solve_execution.json"
            _write_json(solve_evidence_path, {
                "schema_version": 1,
                "stage": "leaf_solve",
                "exit_code": solve_rc,
                "command": solve_cmd,
                "terminal_failures": terminal_failures,
                "stdout": solve_stdout,
                "stderr": solve_stderr,
            })
            solve_elapsed_s = _record_timing(
                round_timing_breakdown,
                "solve_subcircuits_total",
                solve_start_ts,
            )
            print(
                f"[timing] round {round_num} solve_subcircuits_total={solve_elapsed_s:.3f}s"
            )
            if solve_rc != 0:
                # Save both complete streams before any early-abort path.
                # The actual router exception is often on stdout, while stderr
                # contains only the terminal leaf summary.
                failure_lines = [
                    line for stream in (solve_stdout, solve_stderr)
                    for line in stream.splitlines()
                    if line.lstrip().startswith(("warning:", "error:", "WARNING:"))
                ]
                print(f"[round {round_num}] solve_subcircuits rc={solve_rc}:")
                print(f"  [solve] complete execution evidence: {solve_evidence_path}")
                for line in failure_lines[-20:] or solve_stderr.splitlines()[-5:]:
                    print(f"  [solve] {line}")

            leaf_phase_timed_out = solve_rc == _RC_LEAF_PHASE_TIMEOUT
            if not leaf_phase_timed_out:
                # Keep the existing bounded abort and quality-streak policies.
                solve_verdict = scheduler.observe_solve(
                    terminal_fail=terminal_failures,
                    quality_fail=_quality_rejected_leaves(solve_stderr),
                )
                if solve_verdict is not None:
                    print(solve_verdict.reason)
                    if solve_verdict.rc_hint is not None:
                        _write_leaf_failure_status(
                            project_dir, status_json_path, solve_verdict.reason, start_ts=start_ts,
                            planned_leaf_paths=planned_leaf_paths,
                        )
                        return solve_verdict.rc_hint
                    break

        if reuse_enabled:
            try:
                unchanged_config = (
                    leaf_config_path is not None
                    and hashlib.sha256(Path(leaf_config_path).read_bytes()).hexdigest()
                    == leaf_config_digest
                )
            except OSError:
                unchanged_config = False
            if (
                not current_input
                or _convergence_inputs(project_dir, resolved_config_path) != current_input
                or not unchanged_config
            ):
                print("error: leaf source, project inputs or solve config changed during "
                      "the cohort; refusing to reuse its artifacts", file=sys.stderr)
                return _RC_LEAF_FAILURE

        # Pin after each cohort, including --leaves-only: reuse and parent
        # composition must both consume the selected snapshot, not whichever
        # board the most recent attempt happened to leave at the shared path.
        # --parents-only retains its existing pins unchanged.
        if (not args.parents_only and not leaf_phase_timed_out
                and (reuse_enabled or not args.leaves_only)):
            _auto_pin_best_leaves(project_dir, allow_incomplete=reuse_enabled)
            from kicraft.cli._leaf_replication import finalize_leaf_replication

            finalize_leaf_replication(project_dir)

        solve_payload = _extract_solve_json_payload(solve_stdout)
        if reuse_enabled and current_input and not skip_converged_solve:
            _remember_solved_units(
                project_dir, solve_payload, convergence_units,
                prior_snapshots=prior_snapshots,
            )
        leaf_timing_summary = _extract_leaf_timing_summary(solve_payload)
        reuse_decisions = solve_payload.get("qualified_reuse", {})
        if reuse_decisions:
            leaf_timing_summary["qualified_reuse"] = reuse_decisions
            for result in solve_payload.get("results", []):
                solved = result.get("solved", {})
                decision = reuse_decisions.get(solved.get("instance_path"), {})
                if decision:
                    print(f"  [qualified-leaf] {solved.get('sheet_name')}: {decision['status']} "
                          f"{decision.get('entry') or decision.get('reason', '')}")
        if solve_payload.get("qualified_catalogue"):
            leaf_timing_summary["qualified_catalogue"] = solve_payload["qualified_catalogue"]

        all_leafs = _all_leaf_artifacts(project_dir)
        accepted_leafs = _accepted_leaf_artifacts(project_dir)
        leaf_total, leaf_accepted = _leaf_progress_counts(
            planned_leaf_paths, accepted_leafs
        )

        leaf_names = [item.get("sheet_name", "") for item in all_leafs]
        accepted_leaf_names = [item.get("sheet_name", "") for item in accepted_leafs]
        scheduled_leaf_names = _leaf_schedule_order(all_leafs, leaf_timing_summary)

        scheduled_leaf_rows: list[dict[str, Any]] = []
        scheduled_leaf_lookup: dict[str, dict[str, Any]] = {}
        timed_leaf_rows = leaf_timing_summary.get("leafs", [])
        if not isinstance(timed_leaf_rows, list):
            timed_leaf_rows = []
        for row in timed_leaf_rows:
            if not isinstance(row, dict):
                continue
            instance_path = str(row.get("instance_path", "") or "")
            sheet_name = str(row.get("sheet_name", "") or "")
            if instance_path:
                scheduled_leaf_lookup[instance_path] = dict(row)
            if sheet_name and sheet_name not in scheduled_leaf_lookup:
                scheduled_leaf_lookup[sheet_name] = dict(row)

        for position, selector in enumerate(scheduled_leaf_names, start=1):
            row = dict(scheduled_leaf_lookup.get(selector, {}))
            if not row:
                for candidate in timed_leaf_rows:
                    if not isinstance(candidate, dict):
                        continue
                    if str(candidate.get("sheet_name", "") or "") == selector:
                        row = dict(candidate)
                        break
            row["scheduled_position"] = position
            row["scheduled_selector"] = selector
            scheduled_leaf_rows.append(row)

        leaf_timing_summary["scheduled_leafs"] = scheduled_leaf_rows
        leaf_timing_summary["schedule_recommendation"] = list(scheduled_leaf_names)

        # The --stamp --route invocation below is the sole composition step.
        # A previous generation ran compose twice per round (once dry-run
        # without --pcb, once with --stamp --route); the dry-run saw no
        # parent-local components and produced a different layout than the
        # routed one -- pure waste.

        parent_route_rc: int | None = None
        parent_route_stdout = ""
        parent_route_stderr = ""
        parent_route_elapsed_s = 0.0
        parent_routed = False
        parent_composed = False
        parent_copper_accounting: dict[str, int] = {}
        # Initialize the validation dict here so the --leaves-only branch
        # (which never enters the parent compose block) doesn't trigger an
        # UnboundLocalError when _write_round_detail consumes it below.
        parent_routed_validation: dict[str, Any] = {}

        if args.leaves_only:
            print(
                f"[round {round_num}] --leaves-only: skipping parent compose; "
                f"pin leaves and rerun with --parents-only to compose"
            )
        incomplete_leafs = bool(
            reuse_enabled and (
                leaf_accepted < leaf_total or _board_only_leaf_dirs(project_dir)
            )
        )
        if incomplete_leafs:
            print(f"[round {round_num}] parent deferred: leaf qualification incomplete")
        if not (args.leaves_only or incomplete_leafs or leaf_phase_timed_out):
            _write_live_status(
                status_json_path,
                status_txt_path,
                phase="running",
                rounds_total=args.rounds,
                round_num=round_num,
                best_score=max(scheduler.best_score, 0.0),
                kept_count=scheduler.kept_count,
                latest_score=None,
                latest_marker=f"round {round_num} parent composed",
                start_ts=start_ts,
                current_stage="route_parent",
                leaf_total=leaf_total,
                leaf_accepted=leaf_accepted,
                parent_routed=False,
                leaf_worker_count=effective_workers,
                leaf_workers_active=0,
                leaf_workers_queued=0,
                leaf_workers_completed=leaf_accepted,
                current_node=args.parent,
                current_parent=args.parent,
                current_leaf=", ".join(accepted_leaf_names[:3])
                if accepted_leaf_names
                else None,
                top_level_status="routing_top_level",
                composition_status="routing_parent",
                copper_accounting={},
                current_action="parent snapshot complete; preparing parent routing run",
                preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
                leaf_timing_summary=leaf_timing_summary,
            )

            parent_route_cmd = [
                sys.executable,
                str(SCRIPT_DIR / "compose_subcircuits.py"),
                "--project",
                str(project_dir),
                "--parent",
                args.parent,
                "--spacing-mm",
                str(round_candidate_config.get("parent_spacing_mm", 2.0)),
                "--pcb",
                str(pcb),
                "--route",
                "--output",
                str(parent_output_json),
                "--seed",
                str(round_seed),
            ]
            if current_round_config:
                parent_route_cmd.extend(["--config", current_round_config])
            for selector in args.only:
                parent_route_cmd.extend(["--only", selector])

            _write_live_status(
                status_json_path,
                status_txt_path,
                phase="running",
                rounds_total=args.rounds,
                round_num=round_num,
                best_score=max(scheduler.best_score, 0.0),
                kept_count=scheduler.kept_count,
                latest_score=None,
                latest_marker=f"round {round_num} parent routing launched",
                start_ts=start_ts,
                current_stage="route_parent",
                leaf_total=leaf_total,
                leaf_accepted=leaf_accepted,
                parent_routed=False,
                leaf_worker_count=effective_workers,
                leaf_workers_active=0,
                leaf_workers_queued=0,
                leaf_workers_completed=leaf_accepted,
                current_node=args.parent,
                current_parent=args.parent,
                current_leaf=", ".join(accepted_leaf_names[:3])
                if accepted_leaf_names
                else None,
                top_level_status="routing_top_level",
                composition_status="routing_parent",
                copper_accounting={},
                current_action="running unified parent stamping/routing pipeline",
                current_command=" ".join(parent_route_cmd),
                preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
                leaf_timing_summary=leaf_timing_summary,
            )
            parent_route_start_ts = _timing_now()
            parent_route_rc, parent_route_stdout, parent_route_stderr = _run_command(
                parent_route_cmd,
                cwd=project_dir,
                **({"env": history.child_env()} if history else {}),
            )
            parent_execution = round_dir / "parent_execution.json"
            _write_json(parent_execution, {
                "schema_version": 1,
                "stage": "parent_compose_route",
                "exit_code": parent_route_rc,
                "command": parent_route_cmd,
                "stdout": parent_route_stdout,
                "stderr": parent_route_stderr,
            })
            if parent_route_rc != 0:
                detail = parent_route_stderr.strip().splitlines() or parent_route_stdout.strip().splitlines()
                print(f"  [parent] failed (rc={parent_route_rc}); complete evidence: {parent_execution}")
                if detail:
                    print(f"  [parent] {detail[-1]}")
            parent_route_elapsed_s = _record_timing(
                round_timing_breakdown,
                "parent_route_total",
                parent_route_start_ts,
            )
            print(
                f"[timing] round {round_num} parent_route_total={parent_route_elapsed_s:.3f}s"
            )
            # Merge per-phase timings published by compose_subcircuits so
            # the round-level breakdown distinguishes layout (place_solve)
            # from routing (routing). Lets the harness see whether a
            # round is layout-bound or route-bound without re-instrumenting.
            try:
                if parent_output_json and Path(parent_output_json).exists():
                    with open(parent_output_json, "r") as _pf:
                        _ppl = json.load(_pf)
                    _phase = (_ppl.get("state") or {}).get("phase_timings") or {}
                    for _key, _val_ms in _phase.items():
                        round_timing_breakdown[f"compose_{_key}"] = float(_val_ms) / 1000.0
            except Exception:
                pass
            parent_routed = parent_route_rc == 0
            if parent_routed:
                parent_dir = _discover_latest_parent_artifact_dir(project_dir)
                routed_board = parent_dir / "parent_routed.kicad_pcb" if parent_dir else None
                if routed_board is None or not routed_board.is_file() or not _fresh_for_this_round(routed_board):
                    parent_route_rc = 1
                    parent_routed = False
                    parent_route_stderr += "\nerror: parent compose succeeded without a fresh routed board"
            # Composed ≠ routed: the snapshot proves the leaves packed into a
            # parent board even when the route (and therefore rc) failed.
            parent_composed = _parent_was_composed(parent_output_json)
            parent_copper_accounting = _extract_parent_copper_accounting(project_dir)
            parent_board_metrics = _extract_parent_board_metrics(parent_output_json)
            parent_routed_validation = _extract_parent_routed_validation(
                parent_output_json
            )

            scheduler.observe_parent(
                rejected_refit_winner=_parent_rejected_refit_winner(
                    parent_output_json
                ),
                rejected_unconnected=_parent_rejected_unconnected(
                    parent_output_json
                ),
            )
            _write_live_status(
                status_json_path,
                status_txt_path,
                phase="running",
                rounds_total=args.rounds,
                round_num=round_num,
                best_score=max(scheduler.best_score, 0.0),
                kept_count=scheduler.kept_count,
                latest_score=None,
                latest_marker=f"round {round_num} parent routing complete",
                start_ts=start_ts,
                current_stage="score_round",
                leaf_total=leaf_total,
                leaf_accepted=leaf_accepted,
                parent_routed=parent_routed,
                leaf_worker_count=effective_workers,
                leaf_workers_active=0,
                leaf_workers_queued=0,
                leaf_workers_completed=leaf_accepted,
                current_node=args.parent,
                current_parent=args.parent,
                current_leaf=", ".join(accepted_leaf_names[:3])
                if accepted_leaf_names
                else None,
                top_level_status="ready" if parent_routed else "not_ready",
                composition_status="parent_routed"
                if parent_routed
                else "parent_failed",
                copper_accounting=parent_copper_accounting,
                board_metrics=parent_board_metrics,
                current_action="parent routing complete; scoring round",
                preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
                leaf_timing_summary=leaf_timing_summary,
            )

        # Snapshot the parent render(s) into the round directory so the
        # monitor can show per-round parent renders after the shared
        # artifacts are overwritten by the next round.
        # _discover_live_preview_paths only populates parent previews
        # when the metadata/debug JSON exists, which can be missing when
        # the parent is rejected by an acceptance gate. Fall back to
        # probing the shared render dirs directly so we still capture
        # whatever render this round produced.
        #
        # CRITICAL: every candidate source render is freshness-gated
        # against round_wall_started_at. The shared render dirs hold
        # the canonical (= latest *successful*) parent artifact; a
        # round that didn't successfully compose/stamp/route would
        # otherwise inherit a prior round's render or even an orphan
        # earlier-run's render and present it as if it were this
        # round's output. The mtime check is the only correct way to
        # tell "this render came from THIS round" because the file
        # path is the same regardless of which round wrote it.
        # The same round-scoped predicate also guards route selection above.

        round_previews = _discover_live_preview_paths(project_dir)
        sub_root = project_dir / ".experiments" / "subcircuits"
        for key, fname in (
            ("parent_routed_preview", "parent_routed.png"),
            ("parent_stamped_preview", "parent_stamped.png"),
        ):
            src_path = round_previews.get(key)
            if not src_path:
                if sub_root.exists():
                    for child in sub_root.iterdir():
                        candidate = child / "renders" / fname
                        if candidate.exists():
                            src_path = str(candidate)
                            break
            if src_path:
                src = Path(src_path)
                if _fresh_for_this_round(src):
                    _copy_if_exists(src, round_dir / fname)

        # Snapshot the parent .kicad_pcb files into the parent artifact dir
        # using the same round_NNNN_ naming convention as leaf snapshots
        # (see leaf_routing._copy_round_board). Without this, only the
        # latest round's parent PCB survives -- everything else is
        # overwritten on the next compose. Mirroring the leaf naming makes
        # the pin layer treat parents and leaves uniformly. Skip when
        # --leaves-only since there's no fresh parent to snapshot (we'd
        # otherwise pin stale data from a prior compose).
        #
        # Each canonical source PCB is freshness-gated against
        # round_wall_started_at: if compose for this round didn't
        # produce an updated parent_placed / parent_routed,
        # the canonical files still carry a prior round's contents
        # and must NOT be tagged with this round's number. Otherwise
        # a failed round would pin its number onto someone else's
        # board and the pin layer / score gallery present garbage as
        # if it were this round's output.
        if not (args.leaves_only or leaf_phase_timed_out):
            parent_artifact_dir = _discover_latest_parent_artifact_dir(project_dir)
            if parent_artifact_dir is not None:
                round_prefix = f"round_{round_num:04d}"
                for canonical in ("parent_placed", "parent_routed"):
                    src = parent_artifact_dir / f"{canonical}.kicad_pcb"
                    if src.exists() and _fresh_for_this_round(src):
                        dst = parent_artifact_dir / f"{round_prefix}_{canonical}.kicad_pcb"
                        _copy_if_exists(src, dst)

        score_round_start_ts = _timing_now()

        score, score_breakdown, score_notes, tier = _score_round(
            leaf_accepted=leaf_accepted,
            leaf_total=leaf_total,
            parent_routed=parent_routed,
            parent_output_json=parent_output_json,
            parent_routed_validation=parent_routed_validation,
            timing_breakdown=dict(round_timing_breakdown),
        )
        score_round_elapsed_s = _record_timing(
            round_timing_breakdown,
            "score_round_total",
            score_round_start_ts,
        )
        print(
            f"[timing] round {round_num} score_round_total={score_round_elapsed_s:.3f}s"
        )
        duration_s = round(time.monotonic() - t0, 2)
        round_timing_breakdown["round_total"] = round(duration_s, 3)

        # Keep/best is scheduler policy; capture the improvement BEFORE
        # observing so it is measured against the previous best. The
        # subprocess gate stays here -- only the mechanism knows which
        # subprocesses this round actually ran (--parents-only skips the
        # solve, --leaves-only skips the compose); without it a crashed
        # round whose stale-cache score clears the threshold would be
        # wrongly promoted to best.
        improvement_vs_best = scheduler.improvement_vs_best(score)
        subprocesses_ok = (args.parents_only or solve_rc == 0) and (
            args.leaves_only or parent_route_rc == 0
        )
        # A routed inspection artifact rejected by its own gate is never a
        # contender for the accepted-parent winner.
        if not args.leaves_only:
            subprocesses_ok = (
                subprocesses_ok and tier == "functional"
                and parent_routed_validation.get("accepted") is True
            )
        is_meaningful_improvement = scheduler.observe_round_end(
            score=score, subprocesses_ok=subprocesses_ok
        )

        long_pole_leafs = leaf_timing_summary.get("long_pole_leafs", [])
        if not isinstance(long_pole_leafs, list):
            long_pole_leafs = []
        long_pole_notes = [
            (
                f"{str(item.get('sheet_name', '') or '')}:"
                f"{float(item.get('leaf_total_s', 0.0) or 0.0):.3f}s"
            )
            for item in long_pole_leafs[:3]
            if isinstance(item, dict)
        ]
        scheduled_leafs = leaf_timing_summary.get("scheduled_leafs", [])
        if not isinstance(scheduled_leafs, list):
            scheduled_leafs = []
        scheduled_leaf_notes = [
            (
                f"{int(item.get('scheduled_position', 0) or 0)}:"
                f"{str(item.get('sheet_name', item.get('scheduled_selector', '')) or '')}"
                f"@{float(item.get('scheduling_score', 0.0) or 0.0):.3f}"
            )
            for item in scheduled_leafs[:5]
            if isinstance(item, dict)
        ]

        round_result = HierarchyRound(
            round_num=round_num,
            seed=round_seed,
            mode="hierarchical",
            score=score,
            kept=is_meaningful_improvement,
            duration_s=duration_s,
            leaf_total=leaf_total,
            leaf_accepted=leaf_accepted,
            parent_composed=parent_composed,
            parent_routed=parent_routed,
            accepted_trace_count=sum(
                item.get("trace_count", 0) for item in accepted_leafs
            ),
            accepted_via_count=sum(item.get("via_count", 0) for item in accepted_leafs),
            latest_stage="solve_leafs" if leaf_phase_timed_out else "done",
            details=(
                f"tier={tier}; "
                f"leafs {leaf_accepted}/{leaf_total} accepted; "
                f"parent_composed={'yes' if parent_composed else 'no'}; "
                f"parent_route={'ok' if parent_routed else 'fail'}; "
                f"score={score:.2f}; "
                f"improvement_vs_best={improvement_vs_best:+.2f}; "
                f"leaf_imbalance={float(leaf_timing_summary.get('imbalance_ratio', 0.0) or 0.0):.2f}; "
                f"{_format_timing_breakdown(round_timing_breakdown)}"
            ),
            artifact_root=str(project_dir / ".experiments" / "subcircuits"),
            parent_output_json=str(parent_output_json),
            leaf_names=leaf_names,
            accepted_leaf_names=accepted_leaf_names,
            score_breakdown=score_breakdown,
            score_notes=score_notes
            + [
                f"keep_threshold={scheduler.keep_threshold:.2f}",
                f"meaningful_improvement={is_meaningful_improvement}",
                f"leaf_timing_total_s={float(leaf_timing_summary.get('total_leaf_time_s', 0.0) or 0.0):.3f}",
                f"leaf_timing_avg_s={float(leaf_timing_summary.get('avg_leaf_time_s', 0.0) or 0.0):.3f}",
                f"leaf_timing_max_s={float(leaf_timing_summary.get('max_leaf_time_s', 0.0) or 0.0):.3f}",
                f"leaf_timing_imbalance_ratio={float(leaf_timing_summary.get('imbalance_ratio', 0.0) or 0.0):.3f}",
                f"leaf_schedule_recommendation={','.join(scheduled_leaf_names)}",
                f"leaf_schedule_top5={','.join(scheduled_leaf_notes) if scheduled_leaf_notes else 'none'}",
                f"leaf_long_poles={','.join(long_pole_notes) if long_pole_notes else 'none'}",
            ],
            tier=tier,
            improvement_vs_best=improvement_vs_best,
            leaf_timing_summary=leaf_timing_summary,
            leaf_score_summary=_extract_leaf_score_summary(solve_payload),
        )
        last_round = round_result
        if not args.leaves_only and subprocesses_ok:
            parent_dir = _discover_latest_parent_artifact_dir(project_dir)
            candidate_dir = round_dir / "routed_candidate"
            candidate_dir.mkdir(parents=True, exist_ok=True)
            if parent_dir is not None and _snapshot_best_parent(
                parent_dir, candidate_dir, round_num, run_id
            ):
                metrics = _routed_parent_metrics(candidate_dir / "parent_routed.kicad_pcb")
                round_result.routed_tradeoff = {"metrics": metrics, "eligible": True}
                routed_candidates.append({
                    "round": round_result, "metrics": metrics, "directory": candidate_dir,
                })
            else:
                round_result.routed_tradeoff = {
                    "eligible": False, "reason": "incomplete_parent_custody",
                }

        if round_result.kept:
            # (scheduler already folded score into best_score/kept_count)
            best_round = round_result
            _best_config = dict(round_candidate_config)

            best_summary = {
                "round_num": round_num,
                "seed": round_seed,
                "score": score,
                "tier": tier,
                "details": round_result.details,
                "parent_output_json": str(parent_output_json),
            }
            _write_json(best_dir / "best_hierarchical_round.json", best_summary)

            live_previews = _discover_live_preview_paths(project_dir)
            preview = None
            parent_routed_preview = live_previews.get("parent_routed_preview")
            parent_stamped_preview = live_previews.get("parent_stamped_preview")
            leaf_preview = live_previews.get("leaf_preview")
            if parent_routed_preview:
                preview = Path(parent_routed_preview)
            elif parent_stamped_preview:
                preview = Path(parent_stamped_preview)
            elif leaf_preview:
                preview = Path(leaf_preview)
            if preview is not None:
                _copy_if_exists(preview, work_dir / "best_preview.png")
                _copy_if_exists(preview, frames_dir / f"frame_{round_num:04d}.png")
                _copy_if_exists(preview, frames_dir / "frame_latest.png")

            # Keep the routed board and the diagnostics from this exact round
            # together; later compositions overwrite all canonical artifacts.
            best_parent_dir = _discover_latest_parent_artifact_dir(project_dir)
            if (round_result.parent_routed and best_parent_dir is not None
                    and _snapshot_best_parent(best_parent_dir, best_dir, round_num, run_id)):
                _copy_if_exists(
                    best_parent_dir / "parent_routed.kicad_pcb",
                    project_dir / f"{project_dir.name}_best.kicad_pcb",
                )
            else:
                _safe_unlink(best_dir / "parent_custody.json")

        _append_jsonl(log_path, asdict(round_result))
        _write_round_detail(
            rounds_dir,
            round_result,
            accepted_leafs=accepted_leafs,
            all_leafs=all_leafs,
            solve_exit_code=solve_rc,
            parent_route_exit_code=parent_route_rc,
            solve_stdout=solve_stdout,
            solve_stderr=solve_stderr,
            parent_route_stdout=parent_route_stdout,
            parent_route_stderr=parent_route_stderr,
            parent_copper_accounting=parent_copper_accounting,
            parent_routed_validation=parent_routed_validation,
            preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
        )
        _write_frame_metadata(frames_dir, round_result)

        if leaf_phase_timed_out:
            break

        _write_live_status(
            status_json_path,
            status_txt_path,
            phase="running",
            rounds_total=args.rounds,
            round_num=round_num,
            best_score=max(scheduler.best_score, score),
            kept_count=scheduler.kept_count,
            latest_score=score,
            latest_marker=f"round {round_num} {'kept' if round_result.kept else 'discarded'}",
            start_ts=start_ts,
            current_stage="done",
            leaf_total=leaf_total,
            leaf_accepted=leaf_accepted,
            parent_routed=parent_routed,
            leaf_worker_count=effective_workers,
            leaf_workers_active=0,
            leaf_workers_queued=0,
            leaf_workers_completed=leaf_accepted,
            current_node=args.parent,
            current_parent=args.parent,
            current_leaf=", ".join(accepted_leaf_names[:3])
            if accepted_leaf_names
            else None,
            top_level_status="ready" if parent_routed else "not_ready",
            composition_status="complete" if parent_routed else "parent_failed",
            copper_accounting=parent_copper_accounting,
            current_action="round complete",
            preview_paths=_discover_live_preview_paths(project_dir, mtime_floor=round_wall_started_at),
            leaf_timing_summary=leaf_timing_summary,
        )

        print(
            f"Round {round_num:3d}/{args.rounds} "
            f"score={score:6.2f} "
            f"tier={tier:14s} "
            f"leafs={leaf_accepted}/{leaf_total} "
            f"parent_route={'ok' if parent_routed else 'fail'} "
            f"[{'KEPT' if round_result.kept else 'discard'}]"
        )

        scheduler.observe_duration(
            max(0.0, time.monotonic() - _round_mono_start)
        )
        if (
            args.leaves_only and reuse_enabled and current_input
            and planned_leaf_paths
            and planned_leaf_paths <= _reusable_leaf_paths(project_dir, convergence_units)
        ):
            print("[leaf-convergence] all required leaves accepted; stopping leaf cohorts")
            break

    phase = "failed" if leaf_phase_timed_out else "done"
    terminal_marker = "leaf phase wall budget expired" if leaf_phase_timed_out else "run complete"
    if _check_stop_request(work_dir):
        _safe_unlink(work_dir / "stop.now")
    # A failed round can leave a fresh but rejected router output at the
    # canonical path. Only the selected successful round may be promoted.
    if not (args.leaves_only or leaf_phase_timed_out):
        if routed_candidates:
            winner, tradeoffs = _routed_pareto_choice(routed_candidates)
            best_round = winner["round"]
            best_round.kept = True
            scheduler.best_score = best_round.score
            best_round.routed_tradeoff = {
                "eligible": True,
                "metrics": winner["metrics"],
                "selection_reason": "highest_score_among_non_dominated",
                "candidates": tradeoffs,
            }
            selected_dir = winner["directory"]
            for name in (*_PARENT_SNAPSHOT_FILES, "parent_custody.json"):
                source = selected_dir / name
                if source.is_file():
                    _copy_if_exists(source, best_dir / name)
                else:
                    _safe_unlink(best_dir / name)
            _copy_if_exists(
                selected_dir / "parent_routed.kicad_pcb",
                project_dir / f"{project_dir.name}_best.kicad_pcb",
            )
            _write_json(best_dir / "best_hierarchical_round.json", {
                "round_num": best_round.round_num,
                "seed": best_round.seed,
                "score": best_round.score,
                "tier": best_round.tier,
                "details": best_round.details,
                "parent_output_json": best_round.parent_output_json,
                "routed_tradeoff": best_round.routed_tradeoff,
            })
        else:
            best_round = None
            _safe_unlink(best_dir / "parent_custody.json")
    parent_selected = not (args.leaves_only or leaf_phase_timed_out) and _pin_best_parent(
        project_dir, best_dir, best_round, run_id,
    )

    final_payload = {
        "pipeline": "hierarchical_subcircuits",
        "status": phase,
        "master_seed": master_seed,
        "rounds_requested": args.rounds,
        "best_score": max(scheduler.best_score, 0.0),
        "kept_count": scheduler.kept_count,
        "best_round": asdict(best_round) if best_round else None,
        "parent_selected": parent_selected,
        "started_at": start_iso,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_id": run_id,
        "pcb_file": str(pcb),
    }
    _write_json(work_dir / "hierarchical_summary.json", final_payload)
    _archive_run(work_dir, run_id, final_payload)

    if not leaf_phase_timed_out:
        # A routing wall can leave kept_count at 0 without hiding the accepted
        # leaves or composed parent from the last round that actually ran.
        reported = best_round or last_round
        _write_live_status(
            status_json_path,
            status_txt_path,
            phase=phase,
            rounds_total=args.rounds,
            round_num=reported.round_num if reported else 0,
            best_score=max(scheduler.best_score, 0.0),
            kept_count=scheduler.kept_count,
            latest_score=max(scheduler.best_score, 0.0) if best_round else None,
            latest_marker=terminal_marker,
            start_ts=start_ts,
            current_stage="complete",
            leaf_total=reported.leaf_total if reported else 0,
            leaf_accepted=reported.leaf_accepted if reported else 0,
            parent_routed=parent_selected,
            leaf_worker_count=effective_workers,
            current_node=args.parent,
            current_parent=args.parent,
            current_leaf=", ".join(reported.accepted_leaf_names[:3]) if reported else None,
            composition_status=(
                "complete" if not reported or reported.parent_composed else "parent_failed"
            ),
            copper_accounting=_extract_parent_copper_accounting(project_dir),
            current_action=terminal_marker,
            preview_paths=_discover_live_preview_paths(project_dir),
        )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2)
            f.write("\n")

    if args.leaves_only:
        print()
        print("=== Auto-pinning best round of each leaf ===")
        _auto_pin_best_leaves(project_dir, allow_incomplete=leaf_phase_timed_out)
        # Refresh replicated siblings from their representative's now-PINNED
        # geometry, so identical leaves ship byte-identical (not whatever round
        # last wrote them). See docs/plans/identical-leaf-reuse-plan.md.
        from kicraft.cli._leaf_replication import finalize_leaf_replication

        _refreshed = finalize_leaf_replication(project_dir)
        if _refreshed:
            print(
                f"    refreshed {_refreshed} replicated sibling leaf(s) from "
                f"their pinned representatives"
            )

    if leaf_phase_timed_out:
        _write_leaf_failure_status(
            project_dir, status_json_path, terminal_marker, start_ts=start_ts,
            planned_leaf_paths=planned_leaf_paths,
        )
        print(f"error: {terminal_marker}; refusing parent composition", file=sys.stderr)
        return _RC_LEAF_FAILURE
    if not args.leaves_only and not parent_selected:
        print("error: no selected routed parent could be pinned", file=sys.stderr)
        return 6

    print()
    print("=== Hierarchical Autoexperiment Complete ===")
    print(f"Best score: {max(scheduler.best_score, 0.0):.2f}")
    if best_round:
        print(f"Best round: {best_round.round_num}")
        print(
            f"Leafs:      {best_round.leaf_accepted}/{best_round.leaf_total} accepted"
        )
        print(f"Parent:     {'routed' if best_round.parent_routed else 'not routed'}")
    print(f"Log:        {log_path}")
    print(f"Status:     {status_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
