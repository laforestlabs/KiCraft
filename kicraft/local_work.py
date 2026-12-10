"""Local pipeline work events shared by the design CLI and its driver."""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager

COMMIT_PROGRESS_ENV = "KICRAFT_STAGE_COMMIT_PROGRESS"
COMMIT_PROGRESS_PREFIX = "KICRAFT_LOCAL_WORK "
BOM_COMMIT_STEPS = frozenset({"bom_identity", "bom_sourcing", "bom_persist"})


def _noop() -> None:
    pass


@contextmanager
def local_work(progress, stage: str, step: str, *, unit_id: str | None = None):
    """Bracket actual work. Call the yielded function for a non-exception refusal."""
    if progress is None:
        yield _noop
        return
    event = {"kind": "local_work", "stage": stage, "step": step}
    if unit_id is not None:
        event["unit_id"] = unit_id
    progress({**event, "phase": "start"})
    started = time.monotonic()
    failed = False

    def mark_failed() -> None:
        nonlocal failed
        failed = True

    try:
        yield mark_failed
    except BaseException:
        failed = True
        raise
    finally:
        progress({**event, "phase": "failed" if failed else "done",
                  "elapsed_s": time.monotonic() - started})


def emit_commit_progress(event: dict) -> None:
    print(COMMIT_PROGRESS_PREFIX + json.dumps(event, separators=(",", ":")),
          file=sys.stderr, flush=True)


def parse_commit_progress(line: str) -> dict | None:
    """Accept only the fixed BOM subprocess protocol, not arbitrary child events."""
    if len(line) > 512 or not line.startswith(COMMIT_PROGRESS_PREFIX):
        return None
    try:
        event = json.loads(line[len(COMMIT_PROGRESS_PREFIX):])
    except ValueError:
        return None
    if not isinstance(event, dict) or event.get("kind") != "local_work" or event.get("stage") != "bom":
        return None
    step = event.get("step")
    if not isinstance(step, str) or step not in BOM_COMMIT_STEPS:
        return None
    keys = {"kind", "stage", "step", "phase"}
    phase = event.get("phase")
    if phase == "start":
        return event if event.keys() == keys else None
    if phase not in ("done", "failed") or event.keys() != keys | {"elapsed_s"}:
        return None
    elapsed = event["elapsed_s"]
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= sys.float_info.max:
        return None
    return event
