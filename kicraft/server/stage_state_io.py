"""Durable stage state and argv-only design CLI boundaries."""

from __future__ import annotations

import datetime as dt
import json
import re
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from kicraft.fsutil import atomic_write_text
from kicraft.local_work import COMMIT_PROGRESS_ENV, parse_commit_progress

# The repo venv has no `kicraft` console script; cli_app.py has a __main__ guard.
KICRAFT = [sys.executable, "-m", "kicraft.design.cli_app"]


def run_design_cli(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    # Tag part-query telemetry from the web path so part-query-report can split
    # hosted vs offline usage (query_log reads $KICRAFT_CALLER). Honors an
    # explicit override if the environment already set one.
    env = {**os.environ, "KICRAFT_CALLER": os.environ.get("KICRAFT_CALLER", "web")}
    return subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=(str(cwd) if cwd else None)
    )


def prepare_stage(stage: str, state_path, workspace: Path) -> subprocess.CompletedProcess:
    return run_design_cli(KICRAFT + ["stage-prep", stage, str(state_path)], workspace)


def _fallback_stem(brief: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", brief.upper())[:3]
    return ("_".join(words)[:32]) or "PROJECT"


def commit_stage(
    stage,
    slot,
    state_path,
    brief,
    project_stem=None,
    workspace=None,
    *,
    invalidate_downstream: bool = False,
    history_message: str | None = None,
    progress: Callable[[dict], None] | None = None,
) -> tuple[bool, dict]:
    # Positionals (stage, state) BEFORE options: Python 3.12's argparse won't bind a
    # trailing optional positional that follows an option (e.g. --slot-file).
    env = {**os.environ, "KICRAFT_CALLER": os.environ.get("KICRAFT_CALLER", "web")}
    stream_progress = stage == "bom" and progress is not None
    if stream_progress:
        env[COMMIT_PROGRESS_ENV] = "1"
    else:
        env.pop(COMMIT_PROGRESS_ENV, None)
    stderr = []
    active_steps: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="kicraft-stage-commit-") as tmp:
        slot_path = Path(tmp) / "slot.json"
        with slot_path.open("w", encoding="utf-8") as slot_file:
            json.dump(slot, slot_file)
        cmd = KICRAFT + ["stage-commit", stage, str(state_path), "--slot-file",
                         str(slot_path), "--no-archive"]
        if stage == "intent":
            cmd += ["--project-stem", project_stem or _fallback_stem(brief)]
        if invalidate_downstream:
            cmd.append("--invalidate-downstream")
        if history_message:
            cmd += ["--history-message", history_message]
        # Stdout is one final JSON object. Spool it so a large result cannot
        # block the child while the driver is reading progress from stderr.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stdout_file:
            with subprocess.Popen(
                cmd, stdout=stdout_file, stderr=subprocess.PIPE,
                env=env, cwd=workspace or None, encoding="utf-8", errors="replace",
            ) as proc:
                assert proc.stderr is not None
                try:
                    for line in proc.stderr:
                        event = parse_commit_progress(line) if stream_progress else None
                        if event is not None:
                            step = event["step"]
                            if event["phase"] == "start" and step not in active_steps:
                                active_steps.add(step)
                                progress(event)
                                continue
                            if event["phase"] != "start" and step in active_steps:
                                active_steps.remove(step)
                                progress(event)
                                continue
                        stderr.append(line)
                    returncode = proc.wait()
                except BaseException:
                    proc.kill()
                    raise
            stdout_file.seek(0)
            stdout = stdout_file.read()
    try:
        out = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        out = None
    valid = isinstance(out, dict) and isinstance(out.get("ok"), bool)
    if valid and returncode == 0 and out["ok"]:
        return True, out
    process_stderr = "".join(stderr).strip()
    if not valid:
        detail = (stdout.strip() or process_stderr or "no subprocess output")[:1200]
        out = {
            "ok": False,
            "process_failure": True,
            "failure_kind": "commit_process_failed",
            "returncode": returncode,
            "errors": [f"stage-commit returned invalid process output: {detail}"],
        }
    if process_stderr:
        out["process_stderr"] = process_stderr
    return False, out


def _read_state_for_update(state_path) -> dict:
    """Refuse to overwrite an existing state that cannot be read as an object."""
    p = Path(state_path)
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"state.json unreadable at {p}; cannot update it") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"state.json is not an object at {p}; cannot update it")
    return state


def stamp_stage_status(
    state_path,
    stage: str,
    ok: bool,
    *,
    cost_usd=None,
    attempts=None,
    rounds=None,
    tool_calls=None,
    wall_s=None,
    cpu_s=None,
    error=None,
    failure_kind=None,
    provider_ok=None,
    stage_drive_id=None,
    drafts=None,
    repair_attempts=None,
    audit_calls=None,
    reconciliation_calls=None,
    first_draft_accepted=None,
    execution_source=None,
    reader_contract_clean=None,
    uncertain_exposure_usd=None,
    schema_ok=None,
    semantic_clean=None,
    repair_required=False,
    fab_safe=None,
    repair_attempted=False,
    repair_adopted=False,
    diagnostics=None,
    work_units=None,
    reused_work_units=None,
    aggregate_repair_rounds=None,
) -> None:
    """Atomically record the durable operational and semantic stage outcome."""
    p = Path(state_path)
    sj = _read_state_for_update(p)
    entry: dict = {
        "ok": bool(ok),
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repair_required": bool(repair_required),
        "repair_attempted": bool(repair_attempted),
        "repair_adopted": bool(repair_adopted),
        "diagnostics": list(diagnostics or []),
    }
    for key, value in (
        ("provider_ok", provider_ok),
        ("schema_ok", schema_ok),
        ("semantic_clean", semantic_clean),
        ("fab_safe", fab_safe),
    ):
        if value is not None:
            entry[key] = bool(value)
    if cost_usd is not None:
        entry["cost_usd"] = float(cost_usd)
    if attempts is not None:
        entry["attempts"] = int(attempts)
    if stage_drive_id is not None:
        entry.update(
            stage_drive_id=stage_drive_id,
            drafts=drafts,
            repair_attempts=repair_attempts,
            audit_calls=audit_calls,
            reconciliation_calls=reconciliation_calls,
            provider_ok=provider_ok,
            first_draft_accepted=first_draft_accepted,
            execution_source=execution_source,
            reader_contract_clean=reader_contract_clean,
            uncertain_exposure_usd=uncertain_exposure_usd,
        )
    if wall_s is not None:
        entry["wall_s"] = round(float(wall_s), 3)
    if cpu_s is not None:
        entry["cpu_s"] = round(float(cpu_s), 3)
    if rounds is not None:
        entry["rounds"] = int(rounds)
    if tool_calls is not None:
        entry["tool_calls"] = int(tool_calls)
    if work_units is not None:
        entry["work_units"] = int(work_units)
    if reused_work_units is not None:
        entry["reused_work_units"] = int(reused_work_units)
    if aggregate_repair_rounds is not None:
        entry["aggregate_repair_rounds"] = int(aggregate_repair_rounds)
    if error is not None:
        entry["error"] = str(error)
    if failure_kind is not None:
        entry["failure_kind"] = str(failure_kind)
    block = sj.get("stage_status") or {}
    block[stage] = entry
    sj["stage_status"] = block
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps(sj, indent=2) + "\n")


def committed_bom_refs(state_path) -> list[str]:
    """Refs the committed BOM already contains -- the only refs wiring may use."""
    try:
        sj = json.loads(Path(state_path).read_text(encoding="utf-8"))
        parts = (sj.get("bom") or {}).get("parts") or []
        return sorted(str(p.get("ref")) for p in parts if isinstance(p, dict) and p.get("ref"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return []


def attach_questions(
    state_path, stage: str, questions: list[dict], *, partial_intent: dict | None = None
) -> None:
    """Replace a stage's open questions and its uncommitted interpretation together."""
    sj = _read_state_for_update(state_path)
    kept = [q for q in (sj.get("open_questions") or []) if q.get("stage") != stage]
    sj["open_questions"] = kept + questions
    if stage == "intent":
        if partial_intent is None:
            sj.pop("partial_intent", None)
        else:
            sj["partial_intent"] = partial_intent
    Path(state_path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(state_path, json.dumps(sj, indent=2) + "\n")
