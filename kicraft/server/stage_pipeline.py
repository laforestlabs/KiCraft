"""Budgeted CLI adapters for design sessions, build recovery, and replay."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from kicraft.design.stage_state import DESIGN_STAGES, stage_done

from .client import CappedOpenRouterClient, make_client
from .config import Settings
from .spend_guard import BudgetExceeded, SpendGuard
from .stage_state_io import KICRAFT, run_design_cli
from .storage import _state_path


class _BudgetGuard:
    """Add an explicit per-run ceiling to the persistent global/project guard."""

    def __init__(self, base: SpendGuard, budget_usd: float):
        self._base = base
        self._budget = float(budget_usd)
        active_exposure = getattr(base, "active_exposure", None)
        self._start = base.spent_total() + (active_exposure() if callable(active_exposure) else 0.0)

    def _delta(self) -> float:
        active_exposure = getattr(self._base, "active_exposure", None)
        return (
            self._base.spent_total()
            + (active_exposure() if callable(active_exposure) else 0.0)
            - self._start
        )

    def preflight(
        self,
        call_ceiling_usd: float = 0.0,
        run_id: str | None = None,
    ) -> None:
        reserve = max(0.0, float(call_ceiling_usd or 0.0))
        self._base.preflight(reserve, run_id)
        if self._delta() + reserve > self._budget:
            raise BudgetExceeded(
                f"run remaining budget cannot cover next call ceiling ${reserve:.4f} "
                f"(spent ${self._delta():.4f} of ${self._budget:.2f})"
            )

    def reserve(self, call_ceiling_usd: float, run_id: str | None = None) -> str:
        return self._base.reserve(
            call_ceiling_usd, run_id, additional_total_limit=self._start + self._budget
        )

    def __getattr__(self, name):
        return getattr(self._base, name)


def make_budget_client(budget_usd: float = 0.25):
    """A client whose guard additionally refuses once THIS run spends
    ``budget_usd`` (on top of the global daily/total ceilings). Mock/replay
    mode spends $0 and returns the plain mock client (no budget needed)."""
    if os.environ.get("KICRAFT_LLM_MODE", "live").strip().lower() in ("mock", "replay"):
        return make_client()
    settings = Settings.from_env()
    guard = SpendGuard(settings)
    if budget_usd and budget_usd > 0:
        guard = _BudgetGuard(guard, budget_usd)
    return CappedOpenRouterClient(settings, guard=guard)


def assumption_review(state: dict, *, intent_draft: dict | None = None) -> dict:
    """Separate assumptions and automatic decisions from any user approvals."""
    intent = intent_draft if intent_draft is not None else state.get("intent")
    decisions = (state.get("electrical_plan") or {}).get("decisions") or ()
    return {
        "assumptions": (intent or {}).get("assumptions") or [],
        "autonomous_decisions": [
            decision for decision in decisions if decision.get("source") == "autonomous"
        ],
    }


def run_pipeline(
    brief,
    workspace,
    stages=DESIGN_STAGES,
    budget_usd=0.25,
    max_tokens=4096,
    max_retries=2,
    build=True,
    quality="good",
    progress=None,
    core_defaults=None,
    client=None,
    on_stage=None,
    *,
    auto_default_questions: bool | None = None,
) -> dict:
    """Drive the requested milestones, building only a complete durable design."""
    from .session import read_state, remaining_stages, run_build_recovery, run_session

    ws = Path(workspace).resolve()
    stages = tuple(stages)

    def capped_client():
        nonlocal client
        if client is None:
            client = make_budget_client(budget_usd)
        return client

    outcome = run_session(
        ws,
        brief,
        stages,
        client_factory=capped_client,
        max_tokens=max_tokens,
        max_retries=max_retries,
        client=client,
        progress=progress,
        core_defaults=core_defaults,
        on_stage=on_stage,
        auto_default_questions=auto_default_questions,
    )
    state = read_state(ws)
    all_committed = outcome["status"] == "ok" and all(stage_done(s, state) for s in stages)
    build_rc = None
    recovery = None
    if build and all_committed and not remaining_stages(state):

        def _build() -> int:
            return run_design_cli(
                KICRAFT
                + ["build", ".kicraft/state.json", "generated", "--no-archive", "--quality", quality],
                cwd=ws,
            ).returncode

        recovery = run_build_recovery(
            ws,
            brief,
            _build,
            progress=progress,
            client=client,
            core_defaults=core_defaults,
            client_factory=capped_client,
            max_tokens=max_tokens,
            max_retries=max_retries,
            on_stage=on_stage,
            auto_default_questions=auto_default_questions,
        )
        build_rc = recovery["rc"]
    recovery_summary = None
    if recovery is not None:
        recovery_summary = {key: recovery.get(key) for key in (
            "status", "attempts", "max_attempts", "failure_kind"
        )}
        if auto_default_questions and build_rc != 0:
            events = recovery.get("events") or ()
            recovery_summary.update({
                "message": recovery.get("message") or (events[-1].get("reason") if events else None),
                "last_stage": recovery.get("last_stage"),
                "retry_action": recovery.get("retry_action"),
                "questions": recovery.get("questions"),
            })
    guard = outcome.get("guard")
    if recovery is not None and getattr(client, "guard", None) is not None:
        guard = client.guard.status()
    return {
        **{key: outcome.get(key) for key in (
            "status", "questions", "last_stage", "failure_kind", "message", "retry_action"
        )},
        "stages": outcome["results"],
        "all_committed": all_committed,
        "guard": guard,
        "state_path": str(outcome.get("state_path") or _state_path(ws)),
        "build_rc": build_rc,
        "build_recovery": recovery_summary,
        **(assumption_review(read_state(ws) if recovery is not None else state)
           if auto_default_questions else {}),
    }


def drive_replay(
    state_path,
    stage,
    budget_usd=0.25,
    max_retries=2,
    progress=None,
    core_defaults=None,
    client=None,
    attempt_observer=None,
    instruction=None,
    on_stage=None,
    *,
    auto_default_questions: bool | None = None,
) -> dict:
    """Replay a milestone against a private copy of state and its original brief."""
    from .session import read_state, run_session

    src = Path(state_path).expanduser().resolve()
    try:
        snapshot = src.read_bytes()
        state = json.loads(snapshot)
    except FileNotFoundError:
        return {"error": f"state.json not found: {src}"}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {"error": f"could not read {src}: {exc}"}
    if not isinstance(state, dict):
        return {"error": f"state.json must contain a design object: {src}"}
    if stage not in DESIGN_STAGES:
        return {"error": f"unsupported stage {stage!r}; supported: {list(DESIGN_STAGES)}"}

    root = src.parent.parent if src.parent.name == ".kicraft" else src.parent
    brief_path = root / "brief.txt"
    try:
        original = brief_path.read_bytes()
        brief = original.decode("utf-8")
    except FileNotFoundError:
        # Detached historical snapshots may lack the original brief.
        original = None
        brief = (state.get("intent") or {}).get("goal") or ""
    except (OSError, UnicodeError) as exc:
        return {"error": f"could not read {brief_path}: {exc}"}
    if not brief.strip():
        return {"error": f"no brief recoverable from {src} (brief.txt or intent.goal)"}

    tmp = Path(tempfile.mkdtemp(prefix="kc-replay-"))
    replay_state = _state_path(tmp)
    replay_state.parent.mkdir()
    replay_state.write_bytes(snapshot)
    if original is not None:
        (tmp / "brief.txt").write_bytes(original)

    outcome = run_session(
        tmp,
        brief,
        [stage],
        max_retries=max_retries,
        client=client,
        client_factory=lambda: make_budget_client(budget_usd),
        progress=progress,
        core_defaults=core_defaults,
        attempt_observer=attempt_observer,
        instruction=instruction,
        on_stage=on_stage,
        auto_default_questions=auto_default_questions,
    )
    ok = outcome["status"] == "ok"
    state = read_state(tmp) if ok or auto_default_questions else None
    return {
        "brief": brief,
        "brief_source": "brief.txt" if original is not None else "intent.goal",
        "workspace": str(tmp),
        "state_path": str(replay_state),
        "stage": next((r for r in reversed(outcome["results"]) if r.get("stage") == stage), None),
        "guard": outcome.get("guard"),
        "status": outcome["status"],
        "questions": outcome.get("questions"),
        "message": outcome.get("message"),
        "failure_kind": outcome.get("failure_kind"),
        "last_stage": outcome.get("last_stage"),
        "retry_action": outcome.get("retry_action"),
        "all_committed": ok and stage_done(stage, state),
        **(assumption_review(state) if auto_default_questions else {}),
    }
