"""Resumable design session over the (already re-entrant) stage driver.

The web worker used to be fire-and-forget: one tempdir, run every stage, persist,
exit. This module owns the electrical transaction so a design can be:

- resumed from a partial state.json (run the stages whose slots are still empty),
- re-driven from an edited stage (run that stage's downstream),
- parked on a blocking clarifying question and continued later with the answer.

It owns only the LLM-driven schematic stages (DESIGN_STAGES). The deterministic
build (synth/place/route/fab) stays in the caller, which runs it once a session
reports status "ok".
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory


from kicraft.build_outcome import REVIEW_REQUIRED_RC
from kicraft.design.models import StageDiagnostic
from kicraft.design.stage_state import (
    downstream_stages as _downstream_stages,
    invalidate_downstream,
    legacy_recipe_resume_stage,
    stage_done,
)
from kicraft.fsutil import atomic_write_text

from kicraft.design.stage_state import DESIGN_STAGES
from .spend_guard import BudgetExceeded, KillSwitchEngaged
from .stage_runtime import NONINTERACTIVE_DEFAULTS_INSTRUCTION, drive_stage, _stage_max_tokens, _stage_max_retries
from .storage import _state_path

# The deterministic build sub-phases, in pipeline order after DESIGN_STAGES.
# Their status is always derived from artifacts (sheets / board / fab zip), never
# persisted: artifacts cannot go stale against themselves.
BUILD_PHASES = ("synthesize", "place_route", "electrical_review", "fab")


def remaining_stages(state: dict) -> list[str]:
    """DESIGN_STAGES from the first incomplete stage onward (a hole re-runs the
    tail). Empty when every schematic stage is satisfied."""
    stages = list(DESIGN_STAGES)
    for i, stage in enumerate(stages):
        if not stage_done(stage, state):
            return stages[i:]
    return []


def derive_stage_statuses(
    state: dict,
    *,
    project_status: str | None = None,
    sheets_exist: bool = False,
    synth_checks_failed: bool = False,
    pcb_ready: bool = False,
    zip_ok: bool = False,
) -> dict[str, str]:
    """Restore ``pending|parked|done|warning|failed`` pipeline statuses.

    A committed candidate advances even with semantic diagnostics. Legacy
    committed entries lacking semantic fields remain ``done``.
    """
    ss = state.get("stage_status") or {}
    legacy_stage = legacy_recipe_resume_stage(state)
    out: dict[str, str] = {}
    for s in DESIGN_STAGES:
        e = ss.get(s)
        if legacy_stage is not None and DESIGN_STAGES.index(s) >= DESIGN_STAGES.index(legacy_stage):
            out[s] = "pending"
            continue
        if (
            s == "wiring"
            and state.get("wiring_complete") is not None
            and not stage_done(s, state)
            and not (isinstance(e, dict) and e.get("ok") is False)
        ):
            out[s] = "pending"
            continue
        if isinstance(e, dict) and e.get("ok") is True:
            diagnostics = e.get("diagnostics") or []
            out[s] = (
                "warning"
                if (
                    e.get("semantic_clean") is False
                    or e.get("repair_required") is True
                    or bool(diagnostics)
                )
                else "done"
            )
        elif isinstance(e, dict) and e.get("ok") is False:
            out[s] = "failed"
        elif stage_done(s, state):
            out[s] = "done"  # legacy project predating stage_status
        else:
            out[s] = "pending"
    pending_review = (state.get("electrical_plan") or {}).get("pending_requirements")
    for q in state.get("open_questions") or []:
        s = q.get("stage")
        if not q.get("answer") and s in DESIGN_STAGES and (
            out[s] not in ("done", "warning") or (pending_review and q.get("blocking"))
        ):
            out[s] = "parked"

    design_complete = all(out[s] in {"done", "warning"} for s in DESIGN_STAGES)
    failed = project_status == "failed"
    fab_gated = any(
        isinstance(entry, dict)
        and (
            entry.get("fab_safe") is False
            or any(
                isinstance(diagnostic, dict) and diagnostic.get("severity") == "fab_gate"
                for diagnostic in entry.get("diagnostics") or []
            )
        )
        for entry in ss.values()
    )
    artifacts = state.get("artifacts") or {}
    pcb_errors = artifacts.get("pcb_errors") or []
    route_error = any(
        isinstance(error, dict) and error.get("stage") == "place_route" for error in pcb_errors
    )
    verify_error = any(
        isinstance(error, dict) and error.get("stage") == "verify" for error in pcb_errors
    )
    synth_ok = design_complete and sheets_exist and not synth_checks_failed
    out["synthesize"] = (
        "done" if synth_ok else "failed" if design_complete and failed else "pending"
    )
    # A produced board means place/route succeeded unless the durable payload
    # explicitly records a place/route terminal error. A verify-only error keeps
    # the produced candidate inspectable as done/warning here.
    has_warnings = bool(artifacts.get("build_warnings"))
    out["place_route"] = (
        "failed"
        if design_complete and route_error
        else "warning"
        if design_complete and pcb_ready and has_warnings
        else "done"
        if design_complete and pcb_ready
        else "failed"
        if synth_ok and failed
        else "pending"
    )
    # failed-with-a-board outranks zip_ok: after a failed (re)build the board
    # on disk is the failed candidate, so any surviving zip is stale. Either
    # terminal PCB error invalidates the fab package.
    out["fab"] = (
        "failed"
        if design_complete and fab_gated
        else "failed"
        if design_complete and pcb_ready and (failed or route_error or verify_error)
        else "warning"
        if design_complete and pcb_ready and project_status == "review_required"
        else "warning"
        if design_complete and pcb_ready and zip_ok and has_warnings
        else "done"
        if design_complete and pcb_ready and zip_ok
        else "pending"
    )
    # Electrical review: the post-wiring review writes its durable outcome to
    # stage_status (like the design stages) and its findings to the top-level
    # review_findings slot (artifacts.review_findings on legacy projects). A
    # blocker the re-drive did not clear reads as a yellow 'warning' (the run
    # proceeded; the gap is recorded), never a red failure. No stage_status
    # entry (review skipped / pre-R3 project) stays 'pending'.
    er = ss.get("electrical_review")
    findings = (
        state.get("review_findings") or (state.get("artifacts") or {}).get("review_findings") or []
    )
    has_blocker = any(isinstance(f, dict) and f.get("severity") == "blocker" for f in findings)
    if isinstance(er, dict) and er.get("ok") is True:
        out["electrical_review"] = "warning" if has_blocker else "done"
    elif isinstance(er, dict) and er.get("ok") is False:
        out["electrical_review"] = "failed"
    elif findings:
        # Legacy build-tail review: persisted findings but no stage_status.
        out["electrical_review"] = "warning" if has_blocker else "done"
    elif design_complete and pcb_ready and zip_ok and not failed and state.get("electrical_plan") is None:
        # Legacy successful build with no recorded review outcome: the
        # (build-tail) review gate passed or was disabled — either way it did
        # not block, so a finished project's review tab must not sit gray.
        out["electrical_review"] = "done"
    else:
        out["electrical_review"] = "pending"
    return out


def downstream_stages(stage: str) -> list[str]:
    """The stages after `stage` (what editing `stage` invalidates and must re-run)."""
    return list(_downstream_stages(stage))


def read_state(ws) -> dict:
    """Best-effort load of the canonical ``<ws>/.kicraft/state.json``."""
    p = _state_path(Path(ws))
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def commit_slot(ws, stage: str, slot: dict, brief: str = "", project_stem=None):
    """Commit an edited slot to the workspace state.json via the deterministic CLI
    (which re-validates it). Returns (ok, out); out carries `errors` on rejection."""
    from .stage_meter import StageMeter
    from .stage_state_io import commit_stage, stamp_stage_status

    state_path = Path(ws) / ".kicraft" / "state.json"
    ok, out = commit_stage(stage, dict(slot), state_path, brief, project_stem, Path(ws))
    if ok:  # a manual edit is a zero-cost commit; the stage is (re)done
        snapshot = StageMeter().snapshot(execution_source="manual")
        stamp_stage_status(state_path, stage, True, **snapshot)
        out.update(snapshot)
    return ok, out


def _read_state_for_update(ws) -> dict | None:
    """read_state for read-modify-write callers: returns None (refuse) when
    state.json exists but cannot be parsed, instead of the {} read_state
    hands to render paths -- writing that {} back would wipe every committed
    slot with no error surfaced anywhere."""
    p = _state_path(Path(ws))
    if not p.exists():
        return {}
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return state if isinstance(state, dict) else None


def record_answers(ws, stage: str, answers: list[dict]) -> None:
    """Stamp the user's answers onto the stage's open_questions in state.json (for
    the record; the answers are also injected into the re-run prompt)."""
    state_path = Path(ws) / ".kicraft" / "state.json"
    sj = _read_state_for_update(ws)
    if sj is None:  # unreadable state: skip the stamp, never write {} over it
        return
    by_text = {a.get("text"): a.get("answer") for a in (answers or [])}
    for q in sj.get("open_questions") or []:
        if q.get("stage") == stage and q.get("text") in by_text:
            q["answer"] = by_text[q["text"]]
    atomic_write_text(state_path, json.dumps(sj, indent=2) + "\n")


def null_downstream(ws, stage: str) -> list[str]:
    """Null the slots downstream of `stage` (and drop their open_questions) so an
    edit cannot leave stale authored data behind; the caller then re-drives them.
    Wiring lives in the BOM: accepting a BOM keeps only its compiler-published
    pin graph, which the normal commit gates must still validate.
    Returns the stages cleared."""
    state_path = Path(ws) / ".kicraft" / "state.json"
    sj = _read_state_for_update(ws)
    if sj is None:
        # Unreadable committed state: fail LOUD rather than write {} back
        # (which would wipe every slot) or silently skip the clear (which
        # would leave stale downstream data behind an edit).
        raise RuntimeError(f"state.json unreadable in {ws}; cannot edit stages")
    cleared = list(invalidate_downstream(sj, stage))
    atomic_write_text(state_path, json.dumps(sj, indent=2) + "\n")
    return cleared


def run_session(
    ws,
    brief: str,
    stages,
    answers=None,
    instruction=None,
    client=None,
    progress=None,
    run_id=None,
    core_defaults=None,
    auto_default_questions: bool | None = None,
    *,
    max_tokens=4096,
    max_retries=2,
    client_factory=None,
    attempt_observer=None,
    on_stage=None,
    review_before_commit=False,
    recovery=None,
) -> dict:
    """Run the compiler to a validated milestone with one lazy spend guard."""
    from .client import make_client
    from .electrical_session import _stop, compile_plan, reviewed_user_questions, digest
    from .proposal_runtime import ProposalRuntime
    from .stage_meter import StageMeter

    stages = list(stages)
    root = Path(ws).resolve()
    path = _state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = _read_state_for_update(root)
    if state is None:
        raise RuntimeError(f'state.json unreadable in {root}; cannot resume stages')
    if not stages:
        return dict(status='ok', last_stage=None, questions=None, guard=None, results=[], state_path=str(path))
    if any(stage not in DESIGN_STAGES for stage in stages):
        raise ValueError('unknown design milestone')
    target = stages[-1]
    autonomous = auto_default_questions is True and not review_before_commit
    edit = None if instruction == NONINTERACTIVE_DEFAULTS_INSTRUCTION else instruction
    pending = reviewed_user_questions(state)
    plan = state.get('electrical_plan') or {}
    bound = root / 'brief.txt'
    if not brief and bound.exists():
        brief = bound.read_bytes().decode()
    if not brief and state.get('intent'):
        brief = state['intent'].get('goal', '')
    if not state.get('intent'):
        with (path.parent / 'electrical.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not bound.exists():
                atomic_write_text(bound, brief)
    if (bound.exists() and bound.read_bytes() != brief.encode()) or (
        answers and plan.get('brief', digest(brief)) != digest(brief)
    ):
        return _stop(path, 'conflict', 'This project is bound to a different brief.', progress,
                     stage='intent', retry_action='new_from_brief')

    def acquire():
        nonlocal client
        if client is None:
            client = (client_factory or make_client)()
        return client

    def finish(outcome):
        outcome['state_path'] = str(path)
        outcome['guard'] = client.guard.status() if client is not None and hasattr(client, 'guard') else None
        outcome['reconcile_passes'] = 0
        if on_stage:
            for row in outcome['results']:
                on_stage(row)
        return outcome

    results = []
    original = state
    if (pending and not state.get('intent') and not answers and not edit and not autonomous
            and pending[0]['stage'] == 'intent'):
        return finish(dict(status='awaiting_input', results=[], last_stage='intent',
                           questions=[q for q in pending if q['stage'] == 'intent'],
                           partial_intent=state.get('partial_intent'), reviewed=any(q.get('material') for q in pending)))
    answer_intent = answers and pending and pending[0]['stage'] == 'intent'
    required = []
    if answer_intent:
        required = pending[:1] if state.get('intent') else [q for q in pending if q['stage'] == 'intent']
        if len(answers) != len(required) or any(
            answer.get('text') != q['text'] or not str(answer.get('answer') or '').strip()
            or answer.get('decision_id', q.get('decision_id')) != q.get('decision_id')
            for q, answer in zip(required, answers)
        ):
            return _stop(path, 'conflict', 'Reopen the current question before answering.', progress, stage='intent')
    if edit and plan:
        return _stop(path, 'conflict', 'Review changed requirements in a new design.', progress,
                     stage='intent', retry_action='new_from_brief')
    if migration := legacy_recipe_resume_stage(state):
        state = json.loads(json.dumps(original))
        invalidate_downstream(state, 'functional_spec' if migration == 'architecture' else 'architecture')
    if not state.get('intent') or answer_intent or (stages[0] == 'intent' and edit):
        # Stage any reinterpretation privately: stale answers and failed revisions
        # cannot destroy a graph, mutate its authority, or overwrite siblings.
        with TemporaryDirectory(dir=root, prefix='.interpret-') as tmp:
            shadow = Path(tmp) if state.get('intent') or answer_intent else root
            history = [*state.get('intent_answers', []), *(
                {**q, 'answer': a['answer']} for q, a in zip(required, answers or [])
            )]
            remaining = [q for q in state.get('open_questions', []) if q not in required]
            staged = _state_path(shadow)
            if shadow != root:
                staged.parent.mkdir()
                staged.write_text(json.dumps({
                    'intent': state.get('intent'), 'project_stem': state.get('project_stem'),
                    'partial_intent': state.get('partial_intent'), 'open_questions': required,
                    'intent_answers': state.get('intent_answers', []),
                }))
            row = drive_stage(acquire(), 'intent', brief, staged, shadow,
                _stage_max_tokens('intent', max_tokens), _stage_max_retries('intent', max_retries),
                progress=progress, answers=history if answer_intent else answers, instruction=instruction,
                meta_ctx={'run_id': run_id} if run_id else {}, core_defaults=core_defaults,
                attempt_observer=attempt_observer, review_before_commit=review_before_commit,
                auto_default_questions=auto_default_questions)
            results.append(row)
            if row.get('needs_input') or not row.get('commit_ok') or target == 'intent':
                questions = row.get('questions') or []
                if shadow != root and not review_before_commit and (questions or row.get('commit_ok')):
                    with (path.parent / 'electrical.lock').open('a') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        if _read_state_for_update(root) != original:
                            return finish({**_stop(path, 'conflict', 'Project changed.', progress), 'results': results})
                        if questions:
                            updated = {**state, 'open_questions': [*questions, *remaining],
                                       'intent_answers': history, 'partial_intent': row.get('partial_intent')}
                        elif plan.get('graph'):
                            return finish({**_stop(path, 'conflict', 'Cannot truncate a published design.', progress), 'results': results})
                        else:
                            updated = json.loads(staged.read_bytes())
                            updated['intent_answers'] = history
                            updated['open_questions'] = remaining
                        atomic_write_text(path, json.dumps(updated, indent=2) + '\n')
                retryable = row.get('failure_kind') == 'provider_rate_limited'
                if row.get("failure_kind") == "electrical_refusal":
                    return finish(dict(status="failed", results=results, last_stage="intent", questions=None,
                                       failure_kind="electrical_refusal", message=row["error"],
                                       retryable=False, retry_action="new_from_brief"))
                return finish(dict(status='awaiting_input' if row.get('needs_input') else
                                   'ok' if row.get('commit_ok') else 'failed',
                    results=results, questions=(questions[:1] if state.get('intent') else questions) or None, last_stage='intent',
                    partial_intent=row.get('partial_intent'),
                    reviewed=any(q.get('material') for q in questions), failure_kind=row.get('failure_kind'),
                    retryable=retryable, retry_action='retry_stage' if retryable else None))
            parsed = json.loads(staged.read_bytes())
            if shadow == root:
                original = parsed
                state = parsed
            else:
                state = {**state, 'intent': parsed['intent'], 'open_questions': remaining,
                         'intent_answers': history, 'partial_intent': None,
                         'project_stem': parsed.get('project_stem'),
                         'stage_status': {**state.get('stage_status', {}), 'intent': parsed['stage_status']['intent']}}
        answers = edit = None
    runtime = ProposalRuntime(acquire, root, brief, progress=progress, run_id=run_id,
        max_tokens=max_tokens, max_retries=max_retries, attempt_observer=attempt_observer,
        core_defaults=core_defaults)
    outcome = None
    try:
        outcome = compile_plan(root, brief, state, answers, edit, progress, original_state=original,
                               runtime=runtime, target=target, recovery=recovery, autonomous=autonomous)
    finally:
        for stage in runtime.stages:
            runtime.finish(stage, bool(outcome and outcome['status'] == 'ok'),
                           outcome.get('failure_kind') if outcome else 'interrupted')
    for row in outcome['results']:
        stage = row['stage']
        if results and stage == 'intent':
            continue
        if 'stage_drive_id' not in row:
            row.update(runtime.measurements(stage) if stage in runtime.stages else
                       StageMeter().snapshot(execution_source='deterministic'))
        if stage not in runtime.stages and row.get('execution_source') in {'mixed', 'provider'}:
            # The persisted milestone retains the original dispatch ledger.
            # A resumed transaction must not book that spend a second time.
            row = {**row, **StageMeter().snapshot(execution_source='reused')}
        results.append(row)
    if outcome['status'] == 'failed' or (runtime.stages and outcome['status'] != 'ok'):
        stage = outcome['last_stage']
        attempted = list(runtime.stages)
        if stage not in attempted:
            attempted.append(stage)
        for key in attempted:
            results.append(dict(stage=key, commit_ok=False, error=outcome.get('message'),
                failure_kind=outcome.get('failure_kind'), needs_input=outcome['status'] == 'awaiting_input',
                questions=outcome.get('questions'), diagnostics=outcome.get('diagnostics', []) if key == stage else [],
                fab_safe=False if key == stage and outcome.get('diagnostics') else None,
                **(runtime.measurements(key) if key in runtime.stages else
                StageMeter().snapshot(execution_source='deterministic'))))
    return finish({**outcome, 'results': results})

# --------------------------------------------------------------------------- #
# Shared build-to-design recovery (phase D)
#
# Web, headless generation, and batch self-evaluation previously differed here:
# web had a single ERC-only wiring retry, the other two had none. The build
# worker still only runs the deterministic build and returns its exit code plus
# durable evidence; THIS module owns the design revision decision and cannot be
# a second autonomous designer.
#
# The recovery budget lives in ``stage_status["build_recovery"]`` (see
# ``models.BuildRecoveryEvent``): a resumed or re-entered run reads the same
# durable counter, so a cap can never reset by re-entry.
# --------------------------------------------------------------------------- #
BUILD_RECOVERY_STATUS_KEY = "build_recovery"
# Total design-revision actions (model re-drives) one project state may spend on
# build feedback. Enough for a
# genuine chain, cut short by the unchanged/repeated/oscillating checks below.
BUILD_RECOVERY_MAX_ATTEMPTS = 3
# Bound the persisted history so a pathological project cannot grow state.json
# without limit; the newest rows are the ones the policy reads.
_BUILD_RECOVERY_MAX_EVENTS = 12

# Build exit codes (kicraft.design.cli_app): 5 = synthesis gate (ERC and the
# other deterministic checks), 6 = place/route or tooling abort, 7 = verify/DRC
# rejection with a produced board. 0 is a completed build. Everything else is a
# setup/tooling/process failure with no attributable design evidence.
_INFRA_BUILD_RCS = frozenset({1, 2, 3, 4, 8})

# Gate code -> owning choice. Codes are the stable ``§9.x`` ids carried in the
# deterministic check name; the choice that can actually change the failing fact
# belongs to the stage named here. Wiring owns nets/connections/no-connects and
# their electrical coverage; BOM owns parts, footprints, support circuits,
# quantities, sourcing; architecture owns sheets, ownership, realization
# topology, and reviewed recipe selection; "compiler" means a reviewed
# deterministic implementation owns the fact and the model may not re-author it.
_BUILD_OWNER_BY_GATE = {
    "9.9": "wiring",
    "9.10": "wiring",
    "9.11": "wiring",
    "9.12": "wiring",
    "9.14": "wiring",
    "9.15": "wiring",
    "9.16": "wiring",
    "9.17": "wiring",
    "9.18": "wiring",
    "9.19": "wiring",
    "9.20": "wiring",
    "9.31": "wiring",
    "9.36": "wiring",
    "9.2": "bom",
    "9.6": "bom",
    "9.13": "bom",
    "9.21": "bom",
    "9.23": "bom",
    "9.25": "bom",
    "9.26": "bom",
    "9.27": "bom",
    "9.28": "bom",
    "9.29": "bom",
    "9.32": "bom",
    "9.33": "bom",
    "9.34": "bom",
    "9.35": "bom",
    "9.3": "architecture",
    "9.4": "architecture",
    "9.7": "architecture",
    "9.8": "architecture",
    "9.22": "architecture",
    "9.24": "architecture",
    "9.42": "architecture",
    # §9.43/§9.44 both read a datum the architecture stage declares: the address
    # strap a requirement demands for its converter, and the voltage a typed
    # rail puts on an analog input. The owning repair is that assignment, not
    # the reviewed part that honestly reports its limit.
    "9.43": "architecture",
    "9.44": "architecture",
    "9.37": "compiler",
    "9.38": "compiler",
    "9.39": "compiler",
    "9.40": "compiler",
    "9.41": "compiler",
}
# Checks that validate a REVIEWED implementation's own construction. A failure
# whose named refs are recipe/lowerer-owned is a protected compiler defect: the
# model may not be asked to re-author the recipe's pins or parts.
_COMPILER_OWNED_GATES = frozenset({"9.37", "9.38", "9.39", "9.40", "9.41"})
# Checks whose failure means the REQUIRED implementation is not constructible
# within the allowed envelope (part availability, footprint reality, physical
# realization, unsurfaced substitution). Those may justify a permitted reviewed
# alternative -- and nothing at all when the user fixed the part/limit.
_AVAILABILITY_GATES = frozenset({"9.13", "9.23", "9.26", "9.28", "9.33", "9.34", "9.35", "9.42"})
# Built-in PCB error codes that name deterministic design defects we can act on
# by revising an allowed choice (never by relaxing DRC or rewriting geometry).
_LAYOUT_DESIGN_CODES = frozenset(
    {
        "unconnected",
        "shorts",
        "courtyards_overlap",
        "keepout_intrusion",
        "missing_refs",
        "malformed_board_geometry",
        "empty_board",
        "layout_failure",
        "verification_failed",
    }
)
# Tooling/transport failures: never a reason to change the circuit.
_LAYOUT_INFRA_CODES = frozenset(
    {"drc_timeout", "drc_unavailable", "drc_failed", "board_missing"}
)

_BUILD_GATE_RE = re.compile(r"^§?\s*(\d+\.\d+)\b")
_PIN_TOKEN_RE = re.compile(r"\b([A-Z]{1,4}\d{1,4})\s*[.\s]\s*(?:pin\s*)?(\d{1,3}[A-Za-z0-9_]*)\b")
_BUILD_CONTACT_RE = re.compile(r"\b([A-Z]{1,4}\d{1,4})(?:\.\s*|\s+pin\s+)([A-Za-z]*\d[A-Za-z0-9_]*)\b")
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]")

# Recovery actions, and the choice invalidation each one requires. The second
# element is the LAST stage kept: ``null_downstream`` clears everything after it,
# so intent and functional_spec always survive and wiring-only repair keeps the
# committed BOM parts (its own connections are cleared).
_RECOVERY_PLAN = {
    "repair_wiring": ("bom", ("wiring",)),
    "backtrack_bom": ("bom", ("bom", "wiring")),
    "backtrack_architecture": ("functional_spec", ("architecture", "bom", "wiring")),
    "try_reviewed_alternative": ("bom", ("bom", "wiring")),
}
_ARCHITECTURE_ALTERNATIVE = ("functional_spec", ("architecture", "bom", "wiring"))


@dataclass(frozen=True)
class BuildFailure:
    """Attributable evidence from one failed deterministic build."""

    kind: str  # design_defect | physical_defect | compiler_defect | capability_gap | infrastructure | unattributable
    action: str  # repair_wiring | backtrack_bom | backtrack_architecture | try_reviewed_alternative | rebuild | none
    owner_stage: str | None
    fingerprint: str
    reason: str
    evidence: tuple[str, ...] = ()
    gate_codes: tuple[str, ...] = ()
    requirement_ids: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    diagnostics: tuple[dict, ...] = ()
    user_required: bool = False
    stage: str | None = None
    diagnostic: dict | None = None
    pins: tuple[tuple[str, str], ...] = ()

    def cause(self) -> dict | None:
        if self.diagnostic is None:
            return None
        return {
            "kind": self.kind, "stage": self.stage, "owner_stage": self.owner_stage,
            "message": self.reason, "diagnostic": self.diagnostic,
            "retryable": False, "retry_action": None,
        }


@dataclass
class BuildRecoveryState:
    """Durable, re-entry-proof recovery budget and history."""

    ok: bool | None = None
    failure_kind: str | None = None
    run_id: str | None = None
    attempts: int = 0
    max_attempts: int = BUILD_RECOVERY_MAX_ATTEMPTS
    # False when no durable record exists yet, so the caller's explicit
    # ``max_attempts`` still applies to a fresh project state.
    present: bool = False
    choice_fingerprints: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    @property
    def failure_fingerprints(self) -> set[str]:
        return {
            str(event.get("failure_fingerprint"))
            for event in self.events
            if event.get("failure_fingerprint")
        }


def build_recovery_state_path(ws) -> Path:
    return _state_path(Path(ws))


def read_build_recovery(ws) -> BuildRecoveryState:
    """Load the durable recovery budget from ``stage_status[build_recovery]``."""
    try:
        state = json.loads(build_recovery_state_path(ws).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return BuildRecoveryState()
    entry = (state.get("stage_status") or {}).get(BUILD_RECOVERY_STATUS_KEY)
    if not isinstance(entry, dict):
        return BuildRecoveryState()
    events = [event for event in (entry.get("recovery_events") or []) if isinstance(event, dict)]
    choices = [fp for fp in (entry.get("recovery_choice_fingerprints") or []) if isinstance(fp, str)]
    max_attempts = entry.get("recovery_max_attempts")
    return BuildRecoveryState(
        ok=entry.get("ok"),
        failure_kind=entry.get("failure_kind"),
        run_id=entry.get("recovery_run_id"),
        attempts=int(entry.get("recovery_attempts") or 0),
        max_attempts=(
            int(max_attempts) if isinstance(max_attempts, int) else BUILD_RECOVERY_MAX_ATTEMPTS
        ),
        present=True,
        choice_fingerprints=choices,
        events=events,
    )


def write_build_recovery(
    ws,
    *,
    ok: bool,
    failure_kind: str | None = None,
    run_id: str | None = None,
    attempts: int | None = None,
    max_attempts: int | None = None,
    choice_fingerprints: list[str] | None = None,
    events: list[dict] | None = None,
    diagnostics: list[dict] | None = None,
) -> dict:
    """Persist the recovery record under the existing durable status carrier.

    Read-modify-write over the raw state.json so a concurrent writer of another
    stage_status key is preserved and the record round-trips through
    ``models.StageStatus`` (the typed fields live there, not in a side database).
    """
    state_path = build_recovery_state_path(ws)
    state = _read_state_for_update(ws)
    if state is None:
        raise RuntimeError(f"state.json unreadable in {ws}; cannot record build recovery")
    block = state.get("stage_status")
    if not isinstance(block, dict):
        block = {}
    prior = block.get(BUILD_RECOVERY_STATUS_KEY)
    prior = prior if isinstance(prior, dict) else {}
    merged_attempts = int(prior.get("recovery_attempts") or 0) if attempts is None else attempts
    merged_max = (
        int(prior.get("recovery_max_attempts") or BUILD_RECOVERY_MAX_ATTEMPTS)
        if max_attempts is None
        else max_attempts
    )
    merged_choices = (
        list(prior.get("recovery_choice_fingerprints") or [])
        if choice_fingerprints is None
        else list(choice_fingerprints)
    )
    merged_events = (
        list(prior.get("recovery_events") or []) if events is None else list(events)
    )[-_BUILD_RECOVERY_MAX_EVENTS:]
    entry: dict = {
        "ok": bool(ok),
        "finished_at": _utc_now(),
        "repair_required": not ok,
        "repair_attempted": bool(merged_attempts),
        "repair_adopted": bool(merged_attempts) and bool(ok),
        "diagnostics": list(diagnostics or []),
        "recovery_attempts": merged_attempts,
        "recovery_max_attempts": merged_max,
        "recovery_choice_fingerprints": merged_choices,
        "recovery_events": merged_events,
    }
    if run_id:
        entry["recovery_run_id"] = run_id
    elif prior.get("recovery_run_id"):
        entry["recovery_run_id"] = prior["recovery_run_id"]
    if failure_kind:
        entry["failure_kind"] = failure_kind
    block[BUILD_RECOVERY_STATUS_KEY] = entry
    state["stage_status"] = block
    state_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(state_path, json.dumps(state, indent=2) + "\n")
    return entry


def _utc_now() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).isoformat()


def _synthesis_check_identity(ws: Path) -> tuple[int, int, int, int] | None:
    try:
        observed = (ws / ".kicraft" / "synthesis_check.json").stat()
    except OSError:
        return None
    return observed.st_dev, observed.st_ino, observed.st_mtime_ns, observed.st_ctime_ns


def read_build_evidence(ws, *, synthesis_current: bool = True) -> tuple[list[dict], list[dict]]:
    """Deterministic build failure evidence: (synthesis diagnostics, pcb errors).

    Synthesis rows are normalized StageDiagnostic dicts whose ``gate_codes``
    carry the stable ``§9.x`` id. PCB rows are the durable
    ``artifacts.pcb_errors`` payload. Both are the carriers build already writes;
    recovery invents no parallel exception hierarchy.
    """
    ws = Path(ws)
    diagnostics: list[dict] = []
    checks_path = ws / ".kicraft" / "synthesis_check.json"
    summary = None
    if synthesis_current:
        try:
            summary = json.loads(checks_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    if isinstance(summary, dict):
        for check in summary.get("checks") or []:
            if not isinstance(check, dict) or check.get("ok"):
                continue
            name = str(check.get("name") or "")
            offenders = [str(o) for o in (check.get("offenders") or []) if str(o).strip()]
            code = _gate_code(name)
            if isinstance(check.get("diagnostic"), dict):
                try:
                    diagnostic = StageDiagnostic.model_validate(check["diagnostic"])
                except ValueError:
                    pass
                else:
                    row = diagnostic.model_dump(exclude_none=True)
                    if code and code not in row["gate_codes"]:
                        row["gate_codes"].append(code)
                    diagnostics.append(row)
                    continue
            diagnostics.append(
                {
                    "code": f"build_gate_{(code or 'unknown').replace('.', '_')}",
                    "severity": "repair_required",
                    "message": (str(check.get("message") or "").strip() or name)[:400],
                    "evidence": offenders[:20],
                    "gate_codes": [code] if code else [],
                }
            )
    pcb_errors: list[dict] = []
    try:
        state = json.loads(build_recovery_state_path(ws).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}
    artifacts = state.get("artifacts") if isinstance(state, dict) else None
    if isinstance(artifacts, dict):
        for error in artifacts.get("pcb_errors") or []:
            if isinstance(error, dict):
                pcb_errors.append(error)
    return diagnostics, pcb_errors


def _gate_code(name: str) -> str | None:
    match = _BUILD_GATE_RE.match(name.strip())
    return match.group(1) if match else None


_REF_TOKEN_RE = re.compile(r"\b[A-Z]{1,4}\d{1,4}\b")


def _evidence_tokens(*texts) -> tuple[str, ...]:
    tokens: set[str] = set()
    for text in texts:
        for chunk in text if isinstance(text, (list, tuple)) else [text]:
            value = str(chunk or "")
            tokens.update(match.group(0) for match in _REF_TOKEN_RE.finditer(value))
            tokens.update(
                f"{m.group(1)}.{m.group(2)}" for m in _PIN_TOKEN_RE.finditer(value)
            )
            code = _gate_code(value)
            if code:
                tokens.add(code)
    return tuple(sorted(tokens))


def _failure_fingerprint(gate_codes, refs, texts) -> str:
    """Stable identity of a build failure: gate id + named ref/pin tokens.

    Deliberately NOT raw prose: a reworded report of the same unresolved defect
    must still read as unchanged, while a genuinely different defect (different
    gate or different named parts/pins) reads as new.
    """
    payload = json.dumps(
        {
            "gates": sorted(set(gate_codes)),
            "refs": sorted(set(refs)),
            "tokens": sorted(set(_evidence_tokens(*texts))),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalized(text: str) -> str:
    return _NON_ALNUM_RE.sub("", str(text or "").upper())


def user_required_parts(state: dict) -> set[str]:
    """Normalized tokens of the parts the user named explicitly.

    ``intent.named_parts`` is the stage that records every exact MPN/IC/module
    the brief named; those may never be silently swapped for an easier
    implementation.
    """
    intent = state.get("intent") if isinstance(state, dict) else None
    named = (intent or {}).get("named_parts") or []
    return {token for token in (_normalized(p) for p in named) if len(token) >= 3}


def user_required_requirement_ids(state: dict) -> set[str]:
    """Original obligation ids the user stated, plus protected identities."""
    if not isinstance(state, dict):
        return set()
    ids: set[str] = set()
    for slot in ("intent", "functional_spec"):
        payload = state.get(slot) or {}
        for row in payload.get("obligations") or []:
            if isinstance(row, dict) and row.get("original_obligation_id"):
                ids.add(str(row["original_obligation_id"]))
    architecture = state.get("architecture") or {}
    ids.update(str(item) for item in architecture.get("protected_identities") or [])
    return ids


def _part_ownership(state: dict) -> dict[str, str]:
    """ref -> resolution_source ("recipe"/"lowerer"/"llm"/"reuse"/"")."""
    bom = (state.get("bom") or {}) if isinstance(state, dict) else {}
    out: dict[str, str] = {}
    for part in bom.get("parts") or []:
        if isinstance(part, dict) and part.get("ref"):
            out[str(part["ref"])] = str(part.get("resolution_source") or "")
    return out


def _part_values(state: dict) -> dict[str, str]:
    """ref -> committed part value/MPN, for matching user-named parts."""
    bom = (state.get("bom") or {}) if isinstance(state, dict) else {}
    out: dict[str, str] = {}
    for part in bom.get("parts") or []:
        if isinstance(part, dict) and part.get("ref"):
            out[str(part["ref"])] = " ".join(
                str(part.get(key) or "") for key in ("value", "mpn")
            ).strip()
    return out


def classify_build_failure(ws, *, rc: int | None = None, synthesis_current: bool = True) -> BuildFailure:
    """Attribute one failed build to the smallest choice that can change it."""
    ws = Path(ws)
    diagnostics, pcb_errors = read_build_evidence(ws, synthesis_current=synthesis_current)
    for code, kind, owner, action in (
        ("usb_contract_compiler_invariant", "compiler_defect", "compiler", "none"),
        ("usb_contract_rebuild_required", "architecture_rebuild_required", "architecture", "none"),
        ("usb_contract_binding_mismatch", "design_defect", "architecture", "backtrack_architecture"),
        ("incomplete_usb_edge", "design_defect", "architecture", "backtrack_architecture"),
    ):
        diagnostic = next((row for row in diagnostics if row["code"] == code), None)
        if diagnostic is None:
            continue
        coordinates = diagnostic.get("usb_context") or {}
        endpoints = sorted((ep["ref"], ep["pin"]) for ep in coordinates.get("endpoints") or ())
        fingerprint = hashlib.sha256(json.dumps([
            code, coordinates.get("instance"), coordinates.get("peer_instance"),
            coordinates.get("positive_net"), coordinates.get("negative_net"),
            coordinates.get("segment"), endpoints,
        ]).encode()).hexdigest()
        requirement = diagnostic.get("requirement_id")
        return BuildFailure(
            kind=kind, action=action, owner_stage=owner, fingerprint=fingerprint,
            reason=diagnostic["message"], evidence=tuple(diagnostic["evidence"]),
            gate_codes=tuple(diagnostic["gate_codes"]),
            requirement_ids=(requirement,) if requirement else (),
            refs=tuple(sorted({ref for ref, _ in endpoints})), diagnostics=tuple(diagnostics),
            stage="synthesize", diagnostic=diagnostic,
        )
    try:
        state = json.loads(build_recovery_state_path(ws).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}
    if not isinstance(state, dict):
        state = {}

    gate_codes = [
        code for diag in diagnostics for code in (diag.get("gate_codes") or []) if code
    ]
    texts = [str(diag.get("message") or "") for diag in diagnostics]
    texts += [str(item) for diag in diagnostics for item in (diag.get("evidence") or [])]
    pcb_codes = [str(error.get("code") or "") for error in pcb_errors]
    texts += [str(error.get("title") or "") + " " + str(error.get("explanation") or "")
              for error in pcb_errors]
    texts += [str(item) for error in pcb_errors for item in (error.get("details") or [])]
    refs = _evidence_tokens(*texts)
    refs = tuple(token for token in refs if not _gate_code(token))

    fingerprint = _failure_fingerprint(gate_codes or pcb_codes, refs, texts)
    if not diagnostics and not pcb_errors:
        kind = "infrastructure" if rc in _INFRA_BUILD_RCS else "unattributable"
        return BuildFailure(
            kind=kind,
            action="none",
            owner_stage=None,
            fingerprint=fingerprint,
            reason=(
                "the build failed without attributable deterministic evidence"
                + (f" (exit {rc})" if rc is not None else "")
            ),
            diagnostics=tuple(diagnostics),
            refs=refs,
        )

    ownership = _part_ownership(state)
    named = user_required_parts(state)
    required_ids = user_required_requirement_ids(state)
    evidence_refs = tuple(ref for ref in refs if ref in ownership)
    # The requirement is user-required when the evidence names a user-supplied
    # part (by the part's committed value, or by literal text) or when the
    # failure scope intersects the user's obligations / protected identities.
    values = _part_values(state)
    user_pinned = any(_normalized(values.get(ref, "")) in named for ref in evidence_refs)
    if not user_pinned:
        user_pinned = any(token in _normalized(text) for token in named for text in texts)
    if not user_pinned and required_ids:
        diag_ids = {
            str(diag["requirement_id"]) for diag in diagnostics if diag.get("requirement_id")
        }
        user_pinned = bool(diag_ids & required_ids)

    gate_owners = {_BUILD_OWNER_BY_GATE[code] for code in gate_codes if code in _BUILD_OWNER_BY_GATE}
    owner = next(iter(gate_owners)) if len(gate_owners) == 1 else None
    if not gate_owners and pcb_errors:
        owner = "bom"
    # Only committed designators and typed coordinates affect scope. A bare
    # number after a designator (e.g. C1 10uF) is not an explicit contact.
    typed_owners = tuple(sorted({row["requirement_id"] for row in diagnostics if row.get("requirement_id")}))
    endpoints = {
        (endpoint["ref"], endpoint["pin"]) for row in diagnostics
        for endpoint in (row.get("usb_context") or {}).get("endpoints") or ()
    }
    scoped_refs = tuple(sorted(set(evidence_refs) | {ref for ref, _ in endpoints}))
    if owner == "wiring":
        endpoints.update(
            (match[1], match[2]) for text in texts for match in _BUILD_CONTACT_RE.finditer(text)
            if match[1] in scoped_refs
        )

    # (1) A reviewed implementation failing its own construction check is a
    # protected compiler defect when the named refs are recipe/lowerer-owned.
    compiler_owned = any(
        ownership.get(ref) in ("recipe", "lowerer") for ref in evidence_refs
    )
    if compiler_owned and (
        set(gate_codes) & _COMPILER_OWNED_GATES
        or (owner == "compiler")
    ):
        return BuildFailure(
            kind="compiler_defect",
            action="none",
            owner_stage="compiler",
            fingerprint=fingerprint,
            reason=(
                "a reviewed deterministic implementation failed its own construction "
                f"check ({', '.join(sorted(set(gate_codes))) or 'reviewed invariant'})"
            ),
            evidence=tuple(texts[:20]),
            gate_codes=tuple(gate_codes),
            refs=refs,
            diagnostics=tuple(diagnostics),
            user_required=user_pinned,
        )

    # (2) An immutable user-required part/limit with no safe constructible
    # implementation is a capability gap: state it, never loop on it.
    if user_pinned and (set(gate_codes) & _AVAILABILITY_GATES):
        return BuildFailure(
            kind="capability_gap",
            action="none",
            owner_stage=None,
            fingerprint=fingerprint,
            reason=(
                "a user-required part/limit has no constructible implementation within "
                "the allowed envelope"
            ),
            evidence=tuple(texts[:20]),
            gate_codes=tuple(gate_codes),
            refs=refs,
            requirement_ids=tuple(sorted(required_ids))[:20],
            diagnostics=tuple(diagnostics),
            user_required=True,
        )
    if user_pinned and all(code in _LAYOUT_INFRA_CODES for code in pcb_codes) and pcb_codes:
        return BuildFailure(
            kind="infrastructure",
            action="none",
            owner_stage=None,
            fingerprint=fingerprint,
            reason="the place/route or verification tooling failed; not a circuit change",
            evidence=tuple(texts[:20]),
            refs=refs,
            diagnostics=tuple(diagnostics),
        )

    # (3) A physical violation does not authorize a different circuit or DRC gate.
    if pcb_errors and not gate_codes:
        if all(code in _LAYOUT_INFRA_CODES for code in pcb_codes):
            return BuildFailure(
                kind="infrastructure",
                action="none",
                owner_stage=None,
                fingerprint=fingerprint,
                reason="the place/route or verification tooling failed; not a circuit change",
                evidence=tuple(texts[:20]),
                refs=refs,
                diagnostics=tuple(diagnostics),
            )
        physical_refs = set(scoped_refs)
        for error in pcb_errors:
            physical_refs.update(ref for ref in error.get("footprint_refs") or () if ref in ownership)
        compiler_owned = bool(physical_refs) and all(
            ownership.get(ref) in ("recipe", "lowerer") for ref in physical_refs
        )
        physical = tuple({
            "code": error["code"],
            "severity": "repair_required",
            "message": str(error.get("explanation") or error.get("title") or "Physical build failed"),
            "evidence": [
                *(str(detail) for detail in (error.get("details") or ())[:12]),
                *(f"{key}: {value}" for key, value in sorted((error.get("counts") or {}).items())),
                *(f"footprint: {ref}" for ref in (error.get("footprint_refs") or ())[:20]),
                *(f"net: {net}" for net in (error.get("nets") or ())[:20]),
            ],
        } for error in pcb_errors if error.get("code") in _LAYOUT_DESIGN_CODES)
        return BuildFailure(
            kind="capability_gap" if user_pinned else "compiler_defect" if compiler_owned else "physical_defect",
            action="none",
            owner_stage="compiler" if compiler_owned and not user_pinned else None,
            fingerprint=fingerprint,
            reason="review the affected layout without changing the accepted electrical design",
            evidence=tuple(texts[:20]),
            refs=tuple(sorted(physical_refs)),
            diagnostics=physical,
            stage=pcb_errors[0].get("stage"),
            user_required=user_pinned,
        )

    # (4) Ordinary design defect: repair the smallest owning choice.
    if owner == "compiler":
        return BuildFailure(
            kind="compiler_defect",
            action="none",
            owner_stage="compiler",
            fingerprint=fingerprint,
            reason="a reviewed deterministic invariant failed; not model-repairable",
            evidence=tuple(texts[:20]),
            gate_codes=tuple(gate_codes),
            refs=refs,
            diagnostics=tuple(diagnostics),
        )
    if owner is None:
        return BuildFailure(
            kind="unattributable",
            action="none",
            owner_stage=None,
            fingerprint=fingerprint,
            reason=("the failing checks name different owning stages" if gate_owners
                    else "the failing check has no owning stage mapping"),
            evidence=tuple(texts[:20]),
            gate_codes=tuple(gate_codes),
            requirement_ids=typed_owners,
            refs=scoped_refs,
            diagnostics=tuple(diagnostics),
        )
    if set(gate_codes) & _AVAILABILITY_GATES:
        return BuildFailure(
            kind="design_defect",
            action="try_reviewed_alternative",
            owner_stage="architecture" if owner == "architecture" else "bom",
            fingerprint=fingerprint,
            reason=(
                "the selected implementation is not constructible; a permitted reviewed "
                f"alternative must be resolved ({', '.join(sorted(set(gate_codes) & _AVAILABILITY_GATES))})"
            ),
            evidence=tuple(texts[:20]),
            gate_codes=tuple(gate_codes),
            requirement_ids=typed_owners,
            refs=scoped_refs,
            diagnostics=tuple(diagnostics),
        )
    action = {
        "wiring": "repair_wiring",
        "bom": "backtrack_bom",
        "architecture": "backtrack_architecture",
    }[owner]
    return BuildFailure(
        kind="design_defect",
        action=action,
        owner_stage=owner,
        fingerprint=fingerprint,
        reason=f"{owner}-owned deterministic constraint ({', '.join(sorted(set(gate_codes)))})",
        evidence=tuple(texts[:20]),
        gate_codes=tuple(gate_codes),
        requirement_ids=typed_owners,
        refs=scoped_refs,
        diagnostics=tuple(diagnostics),
        pins=tuple(sorted(endpoints)) if owner == "wiring" else (),
    )


def _owner_choice_fingerprint(ws, owner: str | None) -> str | None:
    """Identity of the owning CHOICE, for the unchanged/oscillation guards.

    Only the stages that own a *choice* (the BOM's parts and the architecture's
    requirements/recipe selections) have one. Wiring is the derived connection
    set of a choice, not a choice itself: its identity legitimately changes when
    the repair invalidates and re-derives it, so an unchanged-wiring check would
    be meaningless. A repeated wiring failure is instead caught by the identical
    failure fingerprint.
    """
    if owner not in ("bom", "architecture"):
        return None
    try:
        state = json.loads(build_recovery_state_path(ws).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if owner == "bom":
        bom = state.get("bom") or {}
        payload = {
            "parts": sorted(
                f"{p.get('ref')}|{p.get('symbol')}|{p.get('footprint')}|{p.get('value')}"
                for p in (bom.get("parts") or [])
                if isinstance(p, dict)
            ),
            "ic_groups": bom.get("ic_groups") or {},
        }
    else:
        architecture = state.get("architecture") or {}
        payload = {
            "requirements": {
                str(r.get("id")): {
                    key: r.get(key) for key in ("sheet", "family", "exact_part", "ports", "parameters")
                }
                for r in architecture.get("requirements") or [] if isinstance(r, dict)
            },
            "recipes": {
                str(s.get("instance")): {
                    key: s.get(key) for key in ("recipe", "sheets", "port_bindings", "parameters")
                }
                for s in architecture.get("recipe_selections") or [] if isinstance(s, dict)
            },
            "sheets": sorted(
                str(s.get("name")) for s in (architecture.get("sheets") or []) if isinstance(s, dict)
            ),
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _snapshot_state(ws) -> bytes | None:
    """Bytes of the current accepted state.json, for an adopt-or-restore probe."""
    try:
        return build_recovery_state_path(ws).read_bytes()
    except OSError:
        return None


def _restore_state(ws, snapshot: bytes | None) -> None:
    """Put the last accepted state back after a revision that did not commit."""
    if snapshot is None:
        return
    try:
        atomic_write_text(build_recovery_state_path(ws), snapshot.decode("utf-8"))
    except (OSError, UnicodeDecodeError):
        pass


def _budget_allows_recovery(client) -> bool:
    """Whether the shared ceilings leave room for one more design revision.

    Reads the SAME persistent guard the calls themselves consult; a mock/replay
    client without a guard imposes no ceiling (it spends nothing).
    """
    guard = getattr(client, "guard", None)
    if guard is None or not hasattr(guard, "status"):
        return True
    try:
        status = guard.status() or {}
    except Exception:  # noqa: BLE001 - a guard hiccup must not fake a refusal
        return True
    if status.get("kill_switch"):
        return False
    # A ceiling of 0/None means that scope is UNCONFIGURED (the mock/replay
    # guard reports all-zero ceilings and spends nothing) -- not exhausted.
    for remaining_key, ceiling_key in (
        ("daily_remaining_usd", "daily_ceiling_usd"),
        ("total_remaining_usd", "total_ceiling_usd"),
    ):
        ceiling = status.get(ceiling_key)
        remaining = status.get(remaining_key)
        if not isinstance(ceiling, (int, float)) or ceiling <= 0:
            continue
        if isinstance(remaining, (int, float)) and remaining <= 0.0:
            return False
    return True


def _recovery_instruction(failure: BuildFailure) -> str:
    """Concrete, constraint-scoped instruction naming the evidence and owner."""
    lines = [f"- {line}" for line in list(failure.evidence)[:12]]
    body = "\n".join(lines) or f"- {failure.reason}"
    scope = {
        "repair_wiring": "Fix ONLY the connections/no-connect pins that violate these constraints",
        "backtrack_bom": "Fix ONLY the parts these constraints name",
        "backtrack_architecture": "Revise ONLY the architecture choice these constraints name",
        "try_reviewed_alternative": (
            "Resolve a different COMPATIBLE reviewed implementation for the named choice"
        ),
    }.get(failure.action, "Resolve the constraints")
    return (
        f"The deterministic build failed with these concrete constraints:\n{body}\n"
        f"{scope}; keep every other requirement, net, and part unchanged. "
        "Do NOT drop required parts, do NOT relax any electrical or fabrication limit, "
        "and do NOT ask the user."
    )


def _emit_recovery_event(progress, *, action: str, reason: str, outcome: str,
                         requirement_ids=(), evidence=(), failure: BuildFailure | None = None) -> None:
    if progress is None:
        return
    progress(
        {
            "kind": "recovery_action",
            "action": action,
            "reason": reason,
            "requirement_ids": list(requirement_ids),
            "evidence": list(evidence)[:20],
            "outcome": outcome,
            "failure_kind": failure.kind if failure is not None else None,
            "owner_stage": failure.owner_stage if failure is not None else None,
            "stage": failure.stage if failure else None,
            "diagnostic": failure.diagnostic if failure else None,
            **({"retryable": False, "retry_action": None}
               if failure and failure.diagnostic and outcome in ("blocked", "exhausted") else {}),
        }
    )
    if not (failure and failure.diagnostic and outcome in ("blocked", "exhausted")):
        progress({"kind": "build_log", "text": f"[recover] {action}: {reason}"[:500]})


def _record_recovery_event(
    ws,
    *,
    failure: BuildFailure,
    action: str,
    outcome: str,
    choice_fingerprint: str | None,
    run_id: str | None,
    ok: bool,
    failure_kind: str | None,
    attempts: int,
    state: BuildRecoveryState,
    choice_fingerprints: list[str] | None = None,
    proposal_recovery: dict | None = None,
) -> BuildRecoveryState:
    diagnostics = list(failure.diagnostics)
    if proposal_recovery is not None:
        # Reuse the typed durable diagnostic carrier rather than a second store.
        diagnostics.append({
            "code": "proposal_recovery_receipt",
            "message": "Scoped electrical recovery attempt and accounting",
            "evidence": [json.dumps(proposal_recovery, sort_keys=True, separators=(",", ":"))],
        })
    event = {
        "action": action,
        "reason": failure.reason,
        "outcome": outcome,
        "failure_fingerprint": failure.fingerprint,
        "requirement_ids": list(failure.requirement_ids),
        "evidence": list(failure.evidence)[:20],
        "diagnostics": diagnostics,
        "stage": failure.stage,
        "owner_stage": failure.owner_stage,
    }
    if choice_fingerprint:
        event["choice_fingerprint"] = choice_fingerprint
    events = [*state.events, event]
    # The policy list is the set of choices already tried as a repair starting
    # point; the event's own choice_fingerprint is provenance and must not be
    # folded into it, or a re-entry would refuse its own starting choice.
    choices = list(state.choice_fingerprints if choice_fingerprints is None else choice_fingerprints)
    write_build_recovery(
        ws,
        ok=ok,
        failure_kind=failure_kind,
        run_id=run_id,
        attempts=attempts,
        max_attempts=state.max_attempts,
        choice_fingerprints=choices,
        events=events,
        diagnostics=list(failure.diagnostics),
    )
    return BuildRecoveryState(
        ok=ok,
        failure_kind=failure_kind,
        run_id=run_id or state.run_id,
        attempts=attempts,
        max_attempts=state.max_attempts,
        choice_fingerprints=choices,
        events=events,
    )


def run_build_recovery(
    ws,
    brief: str,
    build,
    *,
    progress=None,
    run_id: str | None = None,
    client=None,
    client_factory=None,
    max_tokens=4096,
    max_retries=2,
    on_stage=None,
    core_defaults=None,
    auto_default_questions: bool | None = None,
    redrive=None,
    max_attempts: int = BUILD_RECOVERY_MAX_ATTEMPTS,
) -> dict:
    """Build once, then apply the shared bounded build-to-design policy.

    ``build`` is the caller's deterministic build worker (web build queue or the
    batch runner); it returns the build exit code and writes the durable
    evidence. This function owns the design revision: it may re-drive the
    smallest owning stage through ``run_session`` (or the caller's ``redrive``),
    invalidating only that stage's downstream, and rebuilds. It never edits
    geometry, never relaxes a gate, and never restarts the budget.

    Returns ``{rc, attempts, max_attempts, status, failure_kind, events,
    needs_input, questions}`` where status is ``ok`` (a fab-ready build),
    ``recovered`` (a revision rebuilt successfully), ``review_required``
    (a physically valid draft), ``blocked``, ``exhausted``, or ``awaiting_input``.
    """
    ws = Path(ws)
    state = read_build_recovery(ws)
    max_attempts = int(state.max_attempts) if state.present else int(max_attempts)
    attempts = state.attempts
    seen_failures = state.failure_fingerprints
    seen_choices = set(state.choice_fingerprints)

    def build_once():
        before = _synthesis_check_identity(ws)
        result = build()
        after = _synthesis_check_identity(ws)
        return result, after is not None and after != before

    binding = read_state(ws).get("electrical_plan")
    rc, synthesis_current = build_once()
    if rc in (0, REVIEW_REQUIRED_RC):
        write_build_recovery(
            ws,
            ok=True,
            run_id=run_id,
            attempts=attempts,
            max_attempts=max_attempts,
            choice_fingerprints=list(seen_choices),
            events=state.events,
        )
        return {
            "rc": rc,
            "attempts": attempts,
            "max_attempts": max_attempts,
            "status": ("review_required" if rc == REVIEW_REQUIRED_RC
                       else "ok" if attempts == 0 else "recovered"),
            "failure_kind": None,
            "events": state.events,
            "needs_input": False,
            "questions": [],
        }

    while True:
        failure = classify_build_failure(ws, rc=rc, synthesis_current=synthesis_current)
        if failure.kind in ("infrastructure", "unattributable"):
            state = _record_recovery_event(
                ws, failure=failure, action="none", outcome="blocked",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind=failure.kind, attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action="none", reason=failure.reason, outcome="blocked", failure=failure
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "blocked", "failure_kind": failure.kind,
                "events": state.events, "needs_input": False, "questions": [],
            }
        saved = read_state(ws)
        changed = binding != saved.get('electrical_plan')
        # Sealed graphs, changed bindings and stale receipts cannot grant a
        # repair capability. A mixed receipt allows only its own proposal units.
        sealed = binding is not None and not (
            binding.get('schema_version') == 2 and (binding.get('proposals') or {}).get('units')
            and failure.owner_stage in {'bom', 'wiring'} and redrive is None
        )
        if (failure.kind in ("compiler_defect", "capability_gap", "architecture_rebuild_required", "physical_defect")
                or changed or sealed):
            # A failed physical build cannot authorize invalidation of an
            # approved graph or a model-driven revision of the user's choices.
            state = _record_recovery_event(
                ws, failure=failure, action="none", outcome="exhausted",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind=failure.kind, attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action="none", reason=failure.reason, outcome="exhausted",
                requirement_ids=failure.requirement_ids, evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": failure.kind,
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }
        if attempts >= max_attempts:
            reason = f"recovery budget exhausted ({attempts}/{max_attempts})"
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="exhausted",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind="recovery_exhausted", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=reason, outcome="exhausted",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": "recovery_exhausted",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }
        if failure.fingerprint in seen_failures:
            reason = "the same build failure repeated; no identical request is re-issued"
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="exhausted",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind="recovery_repeated", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=reason, outcome="exhausted",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": "recovery_repeated",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }
        if not _budget_allows_recovery(client):
            reason = "remaining project/global budget cannot cover another design revision"
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="exhausted",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind="budget_refused", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=reason, outcome="exhausted",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": "budget_refused",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }

        owner = failure.owner_stage
        invalidate_from, stages = _RECOVERY_PLAN.get(failure.action, (None, ()))
        if failure.action == "try_reviewed_alternative" and owner == "architecture":
            invalidate_from, stages = _ARCHITECTURE_ALTERNATIVE
        if not stages:
            state = _record_recovery_event(
                ws, failure=failure, action="none", outcome="blocked",
                choice_fingerprint=None, run_id=run_id, ok=False,
                failure_kind="unattributable", attempts=attempts, state=state,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "blocked", "failure_kind": "unattributable",
                "events": state.events, "needs_input": False, "questions": [],
            }

        choice_before = _owner_choice_fingerprint(ws, owner)
        if choice_before is not None and choice_before in seen_choices:
            reason = (
                "this choice was already tried and did not resolve the failure "
                "(oscillation); terminating instead of repeating it"
            )
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="exhausted",
                choice_fingerprint=choice_before, run_id=run_id, ok=False,
                failure_kind="recovery_oscillation", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=reason, outcome="exhausted",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": "recovery_oscillation",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }
        # The choice we are about to leave is recorded as tried-and-insufficient,
        # so returning to it later (A -> B -> A) is refused rather than repeated.
        if choice_before is not None:
            seen_choices.add(choice_before)

        # The last accepted design stays on disk until a revision validates: the
        # revision is probed in place (the stage driver only commits a candidate
        # that passed its gates), and any non-committing outcome restores the
        # snapshot. Reuses the existing state.json commit mechanism -- no second
        # transaction store.
        snapshot = _snapshot_state(ws) if redrive is not None else None
        try:
            if _read_state_for_update(ws) is None:
                raise RuntimeError("unreadable project state")
        except RuntimeError as exc:
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="blocked",
                choice_fingerprint=choice_before, run_id=run_id, ok=False,
                failure_kind="state_unreadable", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=str(exc), outcome="blocked",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "blocked", "failure_kind": "state_unreadable",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }

        instruction = _recovery_instruction(failure)
        _emit_recovery_event(
            progress, action=failure.action, reason=failure.reason, outcome="applied",
            requirement_ids=failure.requirement_ids, evidence=failure.evidence, failure=failure,
        )
        attempts += 1
        try:
            if redrive is not None:
                result = redrive(list(stages), instruction)
            else:
                result = run_session(
                    ws,
                    brief,
                    list(stages),
                    recovery=failure,
                    client=client,
                    client_factory=client_factory,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                    on_stage=on_stage,
                    progress=progress,
                    run_id=run_id,
                    core_defaults=core_defaults,
                    auto_default_questions=auto_default_questions,
                )
        except (BudgetExceeded, KillSwitchEngaged) as exc:
            if redrive is not None:
                _restore_state(ws, snapshot)
            _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="blocked",
                choice_fingerprint=choice_before, run_id=run_id, ok=False,
                failure_kind="budget_refused", attempts=attempts, state=state,
                choice_fingerprints=list(seen_choices),
                proposal_recovery=getattr(exc, "proposal_recovery", None),
            )
            raise
        result = result or {}
        status = result.get("status")
        proposal_recovery = result.get("proposal_recovery")
        if status == "awaiting_input":
            if redrive is not None:
                _restore_state(ws, snapshot)
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="blocked",
                choice_fingerprint=choice_before, run_id=run_id, ok=False,
                failure_kind="awaiting_input", attempts=attempts, state=state,
                choice_fingerprints=list(seen_choices), proposal_recovery=proposal_recovery,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "awaiting_input", "failure_kind": "awaiting_input",
                "events": state.events, "needs_input": True,
                "questions": result.get("questions") or [],
                **({"proposal_recovery": proposal_recovery} if proposal_recovery is not None else {}),
            }
        if status != "ok":
            if redrive is not None:
                _restore_state(ws, snapshot)
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="blocked",
                choice_fingerprint=choice_before, run_id=run_id, ok=False,
                failure_kind=result.get("failure_kind") or "redrive_failed",
                attempts=attempts, state=state, choice_fingerprints=list(seen_choices),
                proposal_recovery=proposal_recovery,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "blocked",
                "failure_kind": result.get("failure_kind") or "redrive_failed",
                **{key: result[key] for key in ("message", "last_stage", "retry_action", "proposal_recovery")
                   if key in result},
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }

        binding = read_state(ws).get("electrical_plan")
        choice_after = _owner_choice_fingerprint(ws, owner)
        seen_failures.add(failure.fingerprint)
        state = _record_recovery_event(
            ws, failure=failure, action=failure.action, outcome="applied",
            choice_fingerprint=choice_after, run_id=run_id, ok=False,
            failure_kind=None, attempts=attempts, state=state,
            choice_fingerprints=list(seen_choices), proposal_recovery=proposal_recovery,
        )
        if choice_after is not None and choice_after == choice_before:
            reason = (
                "the owning choice did not change after the repair; "
                "stopping instead of rebuilding an unchanged candidate"
            )
            state = _record_recovery_event(
                ws, failure=failure, action=failure.action, outcome="exhausted",
                choice_fingerprint=choice_after, run_id=run_id, ok=False,
                failure_kind="recovery_stalled", attempts=attempts, state=state,
            )
            _emit_recovery_event(
                progress, action=failure.action, reason=reason, outcome="exhausted",
                evidence=failure.evidence, failure=failure,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "exhausted", "failure_kind": "recovery_stalled",
                "cause": failure.cause(),
                "events": state.events, "needs_input": False, "questions": [],
            }
        rc, synthesis_current = build_once()
        if rc in (0, REVIEW_REQUIRED_RC):
            write_build_recovery(
                ws, ok=True, run_id=run_id, attempts=attempts,
                max_attempts=max_attempts, choice_fingerprints=list(seen_choices),
                events=state.events,
            )
            _emit_recovery_event(
                progress, action=failure.action,
                reason=f"recovered: {failure.reason}", outcome="applied",
                requirement_ids=failure.requirement_ids,
            )
            return {
                "rc": rc, "attempts": attempts, "max_attempts": max_attempts,
                "status": "review_required" if rc == REVIEW_REQUIRED_RC else "recovered",
                "failure_kind": None,
                "events": state.events, "needs_input": False, "questions": [],
                **({"proposal_recovery": proposal_recovery} if proposal_recovery is not None else {}),
            }

