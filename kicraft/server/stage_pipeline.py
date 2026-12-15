"""Stage-chain, replay, budget-client, and full-pipeline sequencing."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from kicraft.design.stage_state import DESIGN_STAGES

from .client import CappedOpenRouterClient, make_client
from .config import Settings
from .spend_guard import BudgetExceeded, SpendGuard
from .stage_runtime import (
    NONINTERACTIVE_DEFAULTS_INSTRUCTION,
    _stage_max_retries,
    _stage_max_tokens,
    drive_stage,
)
from .stage_state_io import KICRAFT, run_design_cli
from .storage import _state_path

SUPPORTED_STAGES = DESIGN_STAGES


def drive_chain(
    stages,
    brief,
    workspace,
    max_tokens=4096,
    max_retries=2,
    on_stage=None,
    progress=None,
    client=None,
    answers=None,
    instruction=None,
    run_id=None,
    core_defaults=None,
    attempt_observer=None,
    auto_default_questions: bool | None = None,
):
    ws = Path(workspace).resolve()
    (ws / ".kicraft").mkdir(parents=True, exist_ok=True)
    state_path = ws / ".kicraft" / "state.json"
    if client is None:
        # make_client() builds Settings.from_env() itself for the live client, and
        # skips it entirely for the mock (which needs no OPENROUTER_API_KEY).
        client = make_client()
    base_ctx = {"run_id": run_id} if run_id else {}
    results = []
    noninteractive_defaults = instruction == NONINTERACTIVE_DEFAULTS_INSTRUCTION
    for i, stage in enumerate(stages):
        # User answers/instructions belong only to the stage being resumed or
        # edited. The internal self-eval policy applies to every stage so the
        # fixed corpus cannot park for input.
        stage_instruction = instruction if i == 0 or noninteractive_defaults else None
        r = drive_stage(
            client,
            stage,
            brief,
            state_path,
            ws,
            _stage_max_tokens(stage, max_tokens),
            _stage_max_retries(stage, max_retries),
            progress=progress,
            answers=(answers if i == 0 else None),
            instruction=stage_instruction,
            meta_ctx=base_ctx,
            core_defaults=core_defaults,
            attempt_observer=attempt_observer,
            auto_default_questions=auto_default_questions,
        )
        results.append(r)
        if on_stage:
            on_stage(r)
        cost = r.get("cost_usd")
        cstr = f"${cost:.6f}" if isinstance(cost, (int, float)) else "n/a"
        tag = "ok  " if r.get("commit_ok") else "FAIL"
        extra = f" rounds={r['rounds']}" if r.get("rounds") else ""
        if r.get("tool_calls") is not None:
            extra += f" tools={r['tool_calls']}"
        if r.get("drafts") is not None:
            usage = (
                f"{r['execution_source']} drafts={r['drafts']} repairs={r['repair_attempts']} "
                f"audits={r['audit_calls']} reconciliations={r['reconciliation_calls']}"
            )
        else:
            usage = f"legacy attempts={r['attempts']}" if r.get("attempts") is not None else ""
        line = f"  [{tag}] {stage:<16} cost={cstr}{'  ' + usage if usage else ''}{extra}"
        if not r.get("commit_ok"):
            line += f"\n         -> {r.get('error') or r.get('commit')}"
            if r.get("reply_head"):
                line += f"\n         reply_head: {r['reply_head']!r}"
        if r.get("needs_input"):
            line += "\n         -> parked: awaiting a clarifying answer from the user"
        print(line)
        if not r.get("commit_ok") or r.get("needs_input"):
            break
    return results, client.guard.status(), str(state_path)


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
) -> dict:
    """Full end-to-end run: drive the LLM design stages (budget-capped), then —
    if every stage committed — run the deterministic build. This is the harness
    for testing LLM-prompt / guardrail changes against a real board."""
    stages = tuple(stages)

    def capped_client():
        nonlocal client
        if client is None:
            client = make_budget_client(budget_usd)
        return client

    session_fields = {}
    if stages == DESIGN_STAGES:
        # The full run owns the same interpretation/consent boundary as the web.
        # Import locally because session builds on drive_chain.
        from .session import read_state, remaining_stages, run_session

        ws = Path(workspace).resolve()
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
        )
        results, guard = outcome["results"], outcome.get("guard")
        state_path = outcome.get("state_path") or _state_path(ws)
        all_committed = outcome["status"] == "ok" and not remaining_stages(read_state(ws))
        session_fields = {
            key: outcome.get(key) for key in (
                "status", "questions", "last_stage", "failure_kind", "message"
            )
        }
    else:
        results, guard, state_path = drive_chain(
            list(stages),
            brief,
            workspace,
            max_tokens=max_tokens,
            max_retries=max_retries,
            client=capped_client(),
            progress=progress,
            core_defaults=core_defaults,
        )
        all_committed = len(results) == len(stages) and all(r.get("commit_ok") for r in results)
    build_rc = None
    recovery = None
    if build and all_committed:
        # Same shared build-to-design policy as the web worker and the batch
        # driver: the deterministic build returns evidence; this session owner
        # decides whether to revise the design and rebuild. Imported here
        # because kicraft.server.session builds on this module.
        from .session import run_build_recovery

        def _build() -> int:
            return run_design_cli(
                KICRAFT
                + ["build", ".kicraft/state.json", "generated", "--no-archive", "--quality", quality],
                cwd=Path(workspace),
            ).returncode

        def _redrive(stage_list, instruction: str):
            rows, _guard, _path = drive_chain(
                list(stage_list),
                brief,
                workspace,
                max_tokens=max_tokens,
                max_retries=max_retries,
                client=client,
                progress=progress,
                instruction=instruction,
                core_defaults=core_defaults,
            )
            ok = bool(rows) and all(row.get("commit_ok") for row in rows)
            return {"status": "ok" if ok else "failed", "results": rows}

        recovery = run_build_recovery(
            workspace,
            brief,
            _build,
            progress=progress,
            client=client,
            core_defaults=core_defaults,
            redrive=_redrive,
        )
        build_rc = recovery.get("rc")
    return {
        **session_fields,
        "stages": results,
        "all_committed": all_committed,
        "guard": guard,
        "state_path": str(state_path),
        "build_rc": build_rc,
        "build_recovery": (
            {
                "status": recovery.get("status"),
                "attempts": recovery.get("attempts"),
                "max_attempts": recovery.get("max_attempts"),
                "failure_kind": recovery.get("failure_kind"),
            }
            if recovery is not None
            else None
        ),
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
) -> dict:
    """Re-run ONE design stage from a frozen, already-committed state.json — the
    LLM-side repro harness for prompt/guardrail changes (mirrors ``cli_app
    replay`` for the deterministic place/route stages). Copies the state into a
    temp workspace (the source is never mutated), reads the brief from it, and
    drives ``stage`` with a budget-capped client.

    ``instruction`` is the caller's instruction for the driven stage; the
    non-interactive defaults instruction is how an unattended driver states that
    no user is present to answer a question."""
    src = Path(state_path).expanduser().resolve()
    if not src.is_file():
        return {"error": f"state.json not found: {src}"}
    try:
        state = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return {"error": f"could not read {src}: {e}"}
    brief = ((state.get("intent") or {}).get("goal") or "").strip()
    if not brief:
        brief_txt = src.parent.parent / "brief.txt"
        if brief_txt.is_file():
            brief = brief_txt.read_text(encoding="utf-8").strip()
    if not brief:
        return {"error": f"no brief recoverable from {src} (intent.goal or brief.txt)"}
    if stage not in SUPPORTED_STAGES:
        return {"error": f"unsupported stage {stage!r}; supported: {list(SUPPORTED_STAGES)}"}

    tmp = Path(tempfile.mkdtemp(prefix="kc-replay-"))
    (tmp / ".kicraft").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, tmp / ".kicraft" / "state.json")

    client = client or make_budget_client(budget_usd)
    results, guard, spath = drive_chain(
        [stage],
        brief,
        tmp,
        max_retries=max_retries,
        client=client,
        progress=progress,
        core_defaults=core_defaults,
        attempt_observer=attempt_observer,
        instruction=instruction,
    )
    return {
        "brief": brief,
        "workspace": str(tmp),
        "state_path": str(spath),
        "stage": results[0] if results else None,
        "guard": guard,
        "all_committed": bool(results) and results[0].get("commit_ok"),
    }
