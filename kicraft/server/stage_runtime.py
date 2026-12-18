"""Intent interpretation and shared stage provider transport and diagnostics."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import resource
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Callable, Literal

import requests

from kicraft.design import models
from kicraft.design.requirements import canonicalize_intent
from kicraft.design.stage_semantics import (
    DETECTOR_VERSION,
    complete_class_spellings,
    complete_intent_classification,
    complete_over_rated_supply,
    complete_unavailable_part_classes,
    complete_unstated_power_input,
    diagnose_stage,
    normalize_project_stem,
    remove_board_feature_blocks,
    remove_mislabeled_architecture_defaults,
    remove_mislabeled_functional_defaults,
)
from kicraft.local_work import local_work

from .config import (
    CONTRACT_LADDER_MODES,
    DESIGN_PROFILES,
    STAGE_COLLECTION_BOUNDS,
    STAGE_SERIALIZATION_MAX_TOKENS,
    CollectionBound,
    StageResponsePolicy,
)
from .client import classify_provider_exception
from .question_policy import autonomous_assumptions, autonomous_cell_mate, design_assumption, normalize_question_options, preference_default
from .stage_contracts import (
    StageResponseContract,
    StageSchemaError,
    _extract_json,
    _normalize_stage_response,
    build_stage_response_contract,
)
from .stage_prompts import (
    _bom_part_hints,
    _collection_bounds_sentence,
    build_system,
)
from .stage_work_units import StageWorkUnit
from .stage_meter import StageMeter, current_drive_id, current_stage_meter
from .stage_state_io import (
    attach_questions,
    commit_stage,
    prepare_stage,
    stamp_stage_status,
)

# Provider/transport failure families that survive the client's own bounded
# transport retries and surface here as terminal stage failures. JSON recovery
# never sees them, and BudgetExceeded / KillSwitchEngaged (budget failures
# owned by SpendGuard) are deliberately NOT caught — they propagate to the
# guard/caller path.
_TRANSPORT_FAILURE_EXC = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
)
_PROVIDER_FAILURE_EXC = (requests.exceptions.HTTPError,)
NONINTERACTIVE_DEFAULTS_INSTRUCTION = (
    "This is a non-interactive evaluation. Preserve every explicit requirement, "
    "including requested voltages, features, quantities and named parts. Keep "
    "unspecified electrical and physical facts unknown, not defaulted. Return "
    "the interpretation of every known fact, with a material question for each "
    "unresolved decision that needs user input."
)


def _child_cpu_s() -> float:
    """User+system CPU seconds consumed by this process's child subprocesses
    (the stage-prep/commit calls and BOM tool lookups). RUSAGE_CHILDREN accumulates
    over the whole process, so the driver snapshots a before/after delta per stage.
    On non-POSIX this reports 0 (resource.RUSAGE_CHILDREN is unavailable); the
    ledger column then stays null.

    CAVEAT — reliable only single-flight: RUSAGE_CHILDREN is per-PROCESS, not
    per-thread. The web app runs designs in concurrent _run_design threads in one
    process, so when two designs are in flight the stage windows overlap and each
    one's cpu_s delta absorbs the other's subprocess CPU. wall_s (a monotonic
    delta) stays correct under concurrency; cpu_s does not. Trust cpu_s only for
    serial measurement (one design at a time, e.g. a single self-eval), and read
    the aggregate cpu/wall ratio as a rough latency-vs-CPU signal, not an exact
    per-stage figure. A future fix could tag each stage_runs row as
    cpu-contended when other stages overlapped its window."""
    try:
        u = resource.getrusage(resource.RUSAGE_CHILDREN)
    except (AttributeError, ValueError):
        return 0.0
    return float(u.ru_utime + u.ru_stime)


def _record_stage_ledger(client, *, run_id, stage, **kw) -> None:
    """Best-effort write to the spend ledger's ``stage_runs`` table. Real clients
    carry a ``guard`` (SpendGuard) that owns ``record_stage``; the mock/replay
    client's guard does not, so this is a silent no-op there."""
    guard = getattr(client, "guard", None)
    if guard is None or not hasattr(guard, "record_stage"):
        return
    try:
        guard.record_stage(run_id=run_id, stage=stage, **kw)
    except Exception:  # ledger trouble must never fail a design run
        pass


def _record_stage_attempt(client, *, run_id, stage, **kw) -> None:
    guard = getattr(client, "guard", None)
    if guard is None or not hasattr(guard, "record_stage_attempt"):
        return
    try:
        if (drive_id := current_drive_id()) is not None:
            kw["stage_drive_id"] = drive_id
        guard.record_stage_attempt(run_id=run_id, stage=stage, **kw)
    except Exception:
        pass


def _record_attempt_facts(
    client,
    *,
    run_id,
    stage,
    attempt,
    call_mode,
    outcome,
    facts=None,
    error_facts=None,
    diagnostic_codes=(),
    unit_id=None,
    unit_attempt=None,
    aggregate_round=None,
    commit_result=None,
    candidate_retained: bool | None = None,
    fallback_reason: str | None = None,
    schema_error: str | None = None,
) -> None:
    if call_mode == "native":
        return
    usage = (facts.usage or {}) if facts is not None else {}
    errors = error_facts or {}
    _record_stage_attempt(
        client,
        run_id=run_id,
        stage=stage,
        attempt=attempt,
        call_mode=call_mode,
        model=_client_model(client),
        provider=facts.provider if facts is not None else None,
        finish_reason=facts.finish if facts is not None else None,
        outcome=outcome,
        wall_s=facts.wall_s if facts is not None else None,
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        cost_usd=(
            (facts.settled_post_cost_usd if facts is not None else errors.get("settled_cost_usd"))
            if current_stage_meter() is not None else
            ((facts.attempt_cost_usd if facts.attempt_cost_usd is not None else facts.cost_usd)
             if facts is not None else 0.0)
        ),
        provider_profile=getattr(getattr(client, "s", None), "design_profile", None),
        fallback_reason=fallback_reason,
        reasoning_failure_kind=_reasoning_failure_kind(facts),
        schema_error=schema_error,
        failure_detail=_redacted_schema_error(
            json.dumps(facts.collection_limit, sort_keys=True, default=str)
            if facts is not None and facts.finish == "collection_limit" and facts.collection_limit
            else errors.get("message")
        ),
        response_chars=len(facts.raw) if facts is not None else None,
        response_format_mode=(
            facts.response_format_mode if facts is not None else errors.get("response_format_mode")
        ),
        diagnostic_codes=diagnostic_codes,
        unit_id=unit_id,
        unit_attempt=unit_attempt,
        aggregate_round=aggregate_round,
        **_redacted_rejection_facts(
            commit_result,
            candidate_retained=candidate_retained,
        ),
        http_status=errors.get("http_status") if errors else (facts.http_status if facts is not None else None),
        stream_error_code=errors.get("stream_error_code"),
        reasoning_mode=errors.get("reasoning_mode"),
        error_code=errors.get("error_code"),
        request_id=errors.get("request_id") if errors else (facts.request_id if facts is not None else None),
    )


def _work_unit_attempt_event(
    client,
    *,
    stage: str,
    unit,
    provider_attempt: int,
    unit_attempt: int,
    call_mode: str,
    outcome: str,
    facts=None,
    error_facts=None,
    aggregate_round: int | None = None,
    commit_result: dict | None = None,
    candidate_retained: bool | None = None,
    fallback_reason: str | None = None,
    schema_error: str | None = None,
) -> dict:
    """Build the redacted user-visible counterpart of one ledger attempt row."""
    usage = (facts.usage or {}) if facts is not None else {}
    rejection = _redacted_rejection_facts(
        commit_result,
        candidate_retained=candidate_retained,
    )
    errors = error_facts or {}
    return {
        "kind": "work_unit_attempt",
        "version": 1,
        "stage": stage,
        "unit_id": unit.unit_id,
        "unit_sheet": unit.sheet,
        "source": "llm",
        "provider_attempt": provider_attempt,
        "unit_attempt": unit_attempt,
        "call_mode": call_mode,
        "outcome": outcome,
        "model": _client_model(client),
        "provider": facts.provider if facts is not None else None,
        "finish_reason": facts.finish if facts is not None else None,
        "wall_s": facts.wall_s if facts is not None else None,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "cost_usd": facts.cost_usd if facts is not None else 0.0,
        "http_status": errors.get("http_status"),
        "error_code": errors.get("error_code"),
        "request_id": errors.get("request_id"),
        "aggregate_round": aggregate_round,
        "fallback_reason": fallback_reason,
        "schema_error": schema_error,
        **({"collection_limit": facts.collection_limit}
           if facts is not None and isinstance(facts.collection_limit, dict) else {}),
        "response_chars": len(facts.raw) if facts is not None else None,
        "response_format_mode": (
            facts.response_format_mode if facts is not None else errors.get("response_format_mode")
        ),
        "failure_detail": _redacted_schema_error(errors.get("message")),
        **rejection,
    }


# Per-stage self-correction budget. Wiring must satisfy whole-board net coverage
# (§9.11) in a single slot; on a complex board the model needs more correction
# passes than the simpler, smaller-slot stages, so they floor higher (BOM must
# also resolve every symbol/footprint to a real library entry within its budget).
_STAGE_MIN_RETRIES = {"architecture": 3, "wiring": 7, "bom": 4}

# In-stream reasoning-loop breakout budget: when the client aborts a completion
# (finish_reason="reasoning_loop"), retry once with reasoning disabled + higher
# temperature to escape the deterministic cycle. A second loop in a row means the
# model cannot serialize even without reasoning -- fail with an explicit
# "reasoning_loop" label rather than "no JSON in reply".
_MAX_LOOP_RETRIES = 1


def _stage_max_retries(stage: str, default: int) -> int:
    return max(default, _STAGE_MIN_RETRIES.get(stage, 0))


# One optional batched lookup round followed by one schema-bound final response.
# The stage-prep parts block and verified generic defaults should let most work
# units finish on the first response; a model may spend the second only when a
# genuinely missing part needs resolution.
_BOM_MAX_ROUNDS = 2


# Per-stage output token budget. Wiring emits the whole-board netlist in one
# slot; BOM for a large array (200 LEDs + 200 decoupling caps = 401 parts)
# emits every part in one JSON object. Both overflow the default cap and
# truncate into invalid JSON ("no JSON in reply"), so they floor higher.
# Architecture is comparably large (sheets, inter-sheet nets, and requirement
# rows for a multi-IC board) and truncated at the 4096 default on RP2040-class
# boards, so it floors at the same cap as BOM.
_STAGE_MIN_TOKENS = {"architecture": 16384, "wiring": 8192, "bom": 16384}


def _stage_max_tokens(stage: str, default: int) -> int:
    return max(default, _STAGE_MIN_TOKENS.get(stage, 0))


def _retry_feedback(
    out: dict
) -> str:
    """Build correction feedback for a complete same-schema replacement.

    The model always returns the stage's ordinary response shape. There is no
    correction-only patch language or alternate response contract.
    """
    msg = f"stage-commit rejected that with errors: {json.dumps(out.get('errors'))}"
    if out.get("offenders"):
        msg += f"  offenders: {json.dumps(out.get('offenders'))}"
        shown = len(out.get("offenders") or [])
        total = int(out.get("offenders_total") or 0)
        if total > shown:
            # Without the total, the model fixed the visible slice, got
            # bounced with a DIFFERENT slice, and burned the retry budget
            # chasing a moving target (2026-07-19 review §5.5).
            msg += (
                f"  NOTE: only {shown} of {total} offenders are shown -- "
                "fix ALL instances of this defect class across the whole "
                "slot, not just the ones listed."
            )
    msg += (
        ". Return the COMPLETE corrected slot JSON, preserving every entry that was "
        "already valid and changing only the rejected items. Use compact JSON and output only "
        "the slot object."
    )
    return msg


def _offender_identity(raw: object) -> str:
    text = re.sub(r"\s+", " ", str(raw)).strip()
    pins = {
        f"{match.group(1).upper()}.{match.group(2).upper()}"
        for match in re.finditer(
            r"\b([A-Za-z]+[0-9]+[A-Za-z0-9_-]*)(?:\.|\s+pin\s+)([A-Za-z0-9~_+-]+)\b",
            text,
        )
    }
    if pins:
        return "|".join(sorted(pins))
    refs = set(re.findall(r"\b[A-Z]+[0-9]+[A-Z0-9_-]*\b", text))
    if refs:
        return "|".join(sorted(refs))
    quoted = {
        item.strip() for item in re.findall(r"['\"]([^'\"]{1,64})['\"]", text) if item.strip()
    }
    return "|".join(sorted(quoted)) if quoted else text


def _commit_rejection_signature(out: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Stable ordered gate IDs plus offender identities."""
    errors = [re.sub(r"\s+", " ", str(item)).strip() for item in (out.get("errors") or [])]
    gate_ids: list[str] = []
    for error in errors:
        for gate_id in re.findall(r"(?:§\s*)?(9\.\d+)", error):
            if gate_id not in gate_ids:
                gate_ids.append(gate_id)
    if not gate_ids:
        gate_ids = errors
    offenders = tuple(sorted(_offender_identity(item) for item in (out.get("offenders") or [])))
    return tuple(gate_ids), offenders


_COMMIT_GATE_PATTERNS = (
    ("footprint(s) do not resolve", "bom_footprint_unresolved"),
    ("symbol(s) do not resolve", "bom_symbol_unresolved"),
    ("symbol pin numbers do not match", "9.27"),
    ("bom part(s) not orderable", "9.26"),
    ("multi-element arrays", "9.28"),
    ("net coverage", "9.11"),
    ("dangling signal", "9.15"),
    ("inter-sheet", "architecture_inter_sheet_contract"),
    ("slot validation failed", "stage_schema"),
    ("library validation failed", "architecture_library"),
)


def _stable_commit_gate_codes(gate_ids: tuple[str, ...]) -> list[str]:
    stable: list[str] = []
    for gate in gate_ids:
        text = str(gate)
        match = re.fullmatch(r"9\.\d+", text)
        if match:
            code = match.group(0)
        else:
            lowered = text.lower()
            code = next(
                (candidate for fragment, candidate in _COMMIT_GATE_PATTERNS if fragment in lowered),
                None,
            )
            if code is None:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
                code = f"unclassified_{digest}"
        if code not in stable:
            stable.append(code)
    return stable


# --------------------------------------------------------------------------- #
# Correction-ladder arms (docs/plans/architecture-contract-correction-ladder.md)
# --------------------------------------------------------------------------- #
def _contract_ladder_modes(client) -> frozenset[str]:
    """The correction-ladder arms this drive runs (default: ``stock``)."""
    raw = str(getattr(getattr(client, "s", None), "contract_ladder", "stock") or "stock")
    modes = frozenset(part.strip().lower() for part in raw.split(",") if part.strip())
    return (modes & CONTRACT_LADDER_MODES) or frozenset({"stock"})


def _declared_identities(payload: dict) -> set[str]:
    """The declared content a revision must preserve (O5).

    ``inter_sheet_nets[*].name`` plus every non-empty ``requirements[*].ports``
    value, each tagged by kind so a dropped net declaration is distinguishable
    from a dropped port binding of the same name.
    """
    identities: set[str] = set()
    for net in payload.get("inter_sheet_nets") or []:
        if isinstance(net, dict) and net.get("name"):
            identities.add(f"net:{net['name']}")
    for requirement in payload.get("requirements") or []:
        if not isinstance(requirement, dict):
            continue
        for value in (requirement.get("ports") or {}).values():
            if value:
                identities.add(f"port:{value}")
    return identities


def _identity_name(identity: str) -> str:
    return identity.split(":", 1)[1]


def _diagnostic_member_rows(row: dict | None) -> list[dict]:
    """One diagnostic's own row plus every member row it nests, outer first.

    An aggregate (``multiple_intent_contracts``) carries its members as typed `findings`; the
    artifacts written before that field existed carry the same rows in `evidence` as bare dicts.
    Both shapes are read here, so the signature, the counting and the correction feedback keep
    seeing the leaf codes whichever writer produced the row.
    """
    if not isinstance(row, dict):
        return []
    members = [row]
    for source in (row.get("findings") or [], row.get("evidence") or []):
        for item in source:
            if isinstance(item, dict) and item.get("code"):
                members.extend(_diagnostic_member_rows(item))
    return members


def _diagnostic_codes(row: dict | None) -> list[str]:
    """Every blocking code one rejection named, directly or in its member rows."""
    return [str(member["code"]) for member in _diagnostic_member_rows(row)]


def _terminal_usb_failure(stage: str, *rows: dict | None) -> dict | None:
    """Do not send compiler-owned, stale or upstream-owned USB faults to a model."""
    upstream = None
    for row in rows:
        for finding in _diagnostic_member_rows(row):
            code = finding.get("code")
            if code in {"usb_contract_compiler_invariant", "usb_contract_rebuild_required"}:
                return {
                    "failure_kind": code,
                    "error": finding["message"],
                    "diagnostic": finding,
                    "diagnostics": [row for row in rows if row is not None],
                }
            if upstream is None and stage == "wiring" and code in {
                "usb_contract_binding_mismatch", "incomplete_usb_edge",
            }:
                upstream = finding
    if upstream is None:
        return None
    return {
        "failure_kind": "architecture_reconciliation_required",
        "reconcile_target": "architecture",
        "error": upstream["message"],
        "diagnostic": upstream,
        "diagnostics": [row for row in rows if row is not None],
    }


def _exception_diagnostic(exc: object) -> dict | None:
    row = getattr(exc, "diagnostic", None)
    if isinstance(row, models.StageDiagnostic):
        return row.model_dump(exclude_none=True)
    return row if isinstance(row, dict) else None


def stage_telemetry(
    *,
    defect_codes: tuple[str, ...],
    outcome: dict,
    contract_rejections: int | None = None,
    semantic_repair_rounds: int | None = None,
) -> dict:
    """Architecture outcome diagnostics, separate from provider measurements."""
    codes = sorted({str(code) for code in defect_codes if code})
    slot = outcome.get("slot") if isinstance(outcome, dict) else None
    declared = slot.get("declared_interfaces") if isinstance(slot, dict) else None
    telemetry = {
        "defect_codes": codes,
        "declared_interfaces": len(declared or []),
        "unknown_part_refused": codes.count("unknown_part_refused"),
    }
    if contract_rejections is not None:
        telemetry["contract_rejections"] = contract_rejections
    if semantic_repair_rounds is not None:
        telemetry["semantic_repair_rounds"] = semantic_repair_rounds
    return telemetry


def _raw_declared_identities(raw: str) -> set[str] | None:
    """Declared identities of ONE raw reply, or None when it is not one object."""
    if not raw:
        return None
    try:
        payload = _extract_json(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return _declared_identities(payload) if isinstance(payload, dict) else None


def _schema_rejection_signature(
    failure_kind: str | None,
    diagnostic: dict | None,
) -> tuple | None:
    """Stable identity of one schema/contract rejection (the O3 comparison).

    The schema path carries no signature today: ``contract_rejected``'s error
    string is a constant whatever the defect, so the identity is built from the
    blocking diagnostic codes (the outer code plus any the evidence carries) and
    the names the diagnostic quotes — the same shape as
    ``_commit_rejection_signature`` (ordered codes + offender identity), never a
    second stall detector. Returns None when the rejection carries no diagnostic:
    a parse failure has no identity to compare, so it stays terminal exactly as
    before.
    """
    row = diagnostic if isinstance(diagnostic, dict) else {}
    if row.get("code") in {"invalid_json", "invalid_schema", "collection_limit"}:
        return None
    if not row.get("code"):
        return None
    members = _diagnostic_member_rows(row)
    codes: set[str] = {str(member["code"]) for member in members}
    texts: list[str] = [str(row.get("message") or "")]
    for member in members:
        if member is not row:
            if member.get("message"):
                texts.append(str(member["message"]))
            texts.extend(str(extra) for extra in member.get("evidence") or [])
    for item in row.get("evidence") or []:
        if not isinstance(item, dict):
            texts.append(str(item))
    names = set(re.findall(r"'([^']{1,64})'", " ".join(texts)))
    return (str(failure_kind or ""), tuple(sorted(codes)), tuple(sorted(names)))


def _rejection_text(*parts: object) -> str:
    """Everything a rejection told the model, for the O5 suppression check."""
    return " ".join(
        json.dumps(part, separators=(",", ":")) if isinstance(part, (dict, list)) else str(part)
        for part in parts
        if part is not None
    )


def _redacted_schema_error(detail: object) -> str | None:
    if not detail:
        return None
    lines = []
    for raw_line in str(detail).splitlines():
        line = re.sub(r"input_value=.*", "input_value=<redacted>", raw_line).strip()
        if line:
            lines.append(line)
        if len(lines) >= 8:
            break
    return "\n".join(lines)[:1200] or None


def _redacted_rejection_facts(
    commit_result: dict | None,
    *,
    candidate_retained: bool | None,
) -> dict:
    """Ledger-safe deterministic rejection attribution."""
    if not isinstance(commit_result, dict):
        return {"candidate_retained": candidate_retained}
    gate_ids, offenders = _commit_rejection_signature(commit_result)
    stable_gates = _stable_commit_gate_codes(gate_ids)
    if commit_result.get("failure_kind") == "commit_process_failed":
        stable_gates = ["commit_process_failed"]
    signature_payload = json.dumps(
        [stable_gates, list(offenders)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return {
        "commit_gate_codes": stable_gates,
        "offender_count": len(commit_result.get("offenders") or []),
        "rejection_signature": hashlib.sha256(signature_payload.encode("utf-8")).hexdigest(),
        "candidate_retained": candidate_retained,
    }


def _commit_rejection_diagnostics(commit_result: object) -> list[dict]:
    """A rejected deterministic commit's own reasons, as diagnostics rows.

    A commit gate names its offenders on the transient ``retry`` event and in the ledger
    signature, but the stage status recorded only the *semantic* diagnostics. A BOM whose
    commit was refused for six unproven realization contracts plus a fabrication gate
    therefore reported the fabrication row alone, and the six reasons a reader needs had to
    be recovered from the event stream — the same shape as a contract refusal's empty
    ``diagnostics``. What the stage refused the candidate for is durable evidence: record
    it, with the gate codes, and let the status name every reason.
    """
    if not isinstance(commit_result, dict):
        return []
    if commit_result.get("failure_kind") == "commit_process_failed":
        return []
    diagnostics = [
        row for row in commit_result.get("diagnostics") or []
        if isinstance(row, dict) and row.get("code")
    ]
    gate_codes, _offenders = _commit_rejection_signature(commit_result)
    errors = [re.sub(r"\s+", " ", str(item)).strip() for item in (commit_result.get("errors") or [])]
    offenders = [str(item)[:600] for item in (commit_result.get("offenders") or [])]
    if not errors and not offenders:
        return diagnostics
    return [
        *diagnostics,
        {
            "code": "commit_gate_rejected",
            "severity": "fab_gate",
            "message": errors[0]
            if errors
            else "the deterministic commit gate refused the candidate",
            "evidence": [*errors[1:8], *offenders[:24]],
            "gate_codes": list(gate_codes),
            # Required by StageDiagnostic: a row without it makes the saved state
            # unloadable, so `replay` cannot reopen the run it was written for.
            "detector_version": DETECTOR_VERSION,
        }
    ]


def _reasoning_failure_kind(facts) -> str | None:
    if facts is None:
        return None
    if facts.loop_abort_reason == "wall_stall":
        return "provider_wall_stall"
    if facts.loop_abort_reason == "repetition":
        return "repeated_reasoning"
    if facts.loop_abort_reason == "hard_ceiling":
        return "reasoning_token_exhaustion"
    if facts.finish == "length" and not facts.had_content:
        return "output_token_exhaustion"
    return None


_AUTO_DEFAULT_QUESTION_STAGES = frozenset({"intent", "functional_spec", "architecture", "bom"})

def _normalize_questions(raw_list, stage: str) -> list[dict]:
    """Return bounded, actionable questions safe to expose to a user.

    Ordinary questions have already passed the stage response contract. Preserve
    their option order—the first option is the provider's recommendation—while
    retaining the state bounds and only allowing the internal BOM reconcile route.
    """
    out = []
    for q in raw_list:
        if not isinstance(q, dict):
            continue
        text = str(q.get("text", "")).strip()
        if not text:
            continue
        target = q.get("reconcile_target")
        reconcile_target = target if target in ("bom",) else None
        blocking = bool(q.get("blocking", False))
        if reconcile_target is None:
            try:
                options = normalize_question_options(q.get("options"))
            except ValueError:
                options = []
                blocking = False
        else:
            options = []
            for raw_option in q.get("options") or []:
                option = str(raw_option).strip()[:200]
                if option and option not in options:
                    options.append(option)
                if len(options) == 4:
                    break
        out.append(
            {
                "text": text[:500],
                "stage": stage,
                "blocking": blocking,
                **({"material": bool(q["material"])} if "material" in q else {}),
                **({"topics": q["topics"]} if q.get("topics") else {}),
                "options": options,
                "answer": None,
                "reconcile_target": reconcile_target,
            }
        )
    return out if stage == "intent" else out[:3]


def _auto_default_questions_enabled(
    stage: str,
    *,
    review_before_commit: bool,
    auto_default_questions: bool | None,
) -> bool:
    """Whether the driver may resolve an ordinary question without parking."""
    if auto_default_questions is None:
        auto_default_questions = not review_before_commit
        return bool(auto_default_questions) and stage in _AUTO_DEFAULT_QUESTION_STAGES
    return auto_default_questions


def _questions_need_input(
    questions: list[dict],
    stage: str,
    *,
    auto_default: bool,
    answers,
    instruction,
    auto_default_questions: bool | None = None,
) -> bool:
    """Only ordinary questions are eligible for automatic defaults."""
    if any(question.get("material") is True for question in questions):
        return True
    # BOM reconciliation is pipeline control, never an ordinary user decision.
    if any(question.get("reconcile_target") for question in questions):
        return True
    if auto_default_questions is True:
        return False
    if auto_default_questions is False:
        return True
    if not any(question["blocking"] for question in questions):
        return False
    # Prior answers and redrive instructions do not answer a new question.
    return not auto_default


def _client_model(client) -> str | None:
    """Best-effort display name of the model a client will call (shown in the UI)."""
    return getattr(getattr(client, "s", None), "model", None)


def _trace_candidate(stage: str, candidate: dict | None) -> dict | None:
    """Return only the normalized design slot; never provider request/response data."""
    if candidate is None:
        return None
    if stage == "wiring":
        return {
            key: candidate[key]
            for key in ("connections", "no_connect_pins", "questions")
            if key in candidate
        }
    return candidate


def _observe_attempt(
    observer: Callable[[dict], None] | None,
    *,
    client,
    stage: str,
    provider_attempt: int,
    call_mode: str,
    outcome: str,
    facts: ProviderFacts | None = None,
    candidate: dict | None = None,
    commit_result: dict | None = None,
    rejection_signature: tuple | None = None,
    clean_slate_armed: bool = False,
    clean_slate_used: bool = False,
    escalated: bool = False,
    provider_fallback: bool = False,
    unit_id: str | None = None,
    unit_attempt: int | None = None,
    unit_index: int | None = None,
    unit_total: int | None = None,
    aggregate_round: int | None = None,
) -> None:
    """Emit one sanitized, normalized attempt record to an opt-in observer."""
    if observer is None or call_mode == "native":
        return
    settings = getattr(client, "s", None)
    signature = rejection_signature
    observer(
        {
            "version": 2,
            "stage": stage,
            "provider_attempt": provider_attempt,
            "call_mode": call_mode,
            "outcome": outcome,
            "model": _client_model(client),
            "design_profile": getattr(settings, "design_profile", None),
            "provider": facts.provider if facts is not None else None,
            "provider_order": list(getattr(settings, "provider_order", ()) or ()),
            "candidate": _trace_candidate(stage, candidate),
            "commit_result": commit_result,
            "rejection_signature": (
                [list(signature[0]), list(signature[1])] if signature is not None else None
            ),
            "clean_slate_armed": clean_slate_armed,
            "clean_slate_used": clean_slate_used,
            "escalated": escalated,
            "provider_fallback": provider_fallback,
            "unit_id": unit_id,
            "unit_attempt": unit_attempt,
            "unit_index": unit_index,
            "unit_total": unit_total,
            "aggregate_round": aggregate_round,
        }
    )


def _design_temperature(client) -> float:
    """Sampling temperature for the design stages, from settings (default 0.2 when
    a client carries no settings, e.g. the mock). Lowering it toward 0 cuts the
    run-to-run variance that makes self-eval regressions hard to read."""
    return float(getattr(getattr(client, "s", None), "design_temperature", 0.2))


def _design_reasoning(client, stage: str) -> dict | None:
    """OpenRouter reasoning control for a design stage, from the client settings.
    A mock (or a settings object without the policy method) yields None = no
    reasoning control, which is also safe."""
    fn = getattr(getattr(client, "s", None), "design_reasoning", None)
    return fn(stage) if callable(fn) else None


# A reasoning model can burn its whole output budget re-deriving one decision and
# emit NO content (finish_reason="length" with empty text). That is not a truncated
# JSON answer; it is a stuck reasoning loop. Doubling max_tokens only feeds the loop,
# and greedy decoding (design_temperature=0.0) reproduces it identically next attempt.
# Detect the signature and break it instead: keep the budget, raise temperature to
# escape the deterministic cycle, tell the model to commit. (KC-B7MB7P: architecture
# looped for thousands of tokens on the GND-sheet question.)
_REASONING_LOOP_RETRY_MSG = (
    "You spent your entire output budget reconsidering the same decision and "
    "produced no JSON at all. Stop re-deriving it: commit to your first choice, "
    "record any default in 'assumptions' ending '(defaulted)', and output ONLY the "
    "slot JSON now."
)


def _classify_parse_failure(finish, had_content) -> str:
    """Classify a failed JSON parse into a ``failure_kind`` (no recovery decision).

    ``finish="length"`` with NO answer content is provider reasoning/output
    exhaustion, not a truncated JSON answer: it follows the reasoning-recovery
    path (KC-B7MB7P) and is labeled ``reasoning_loop``, never ``invalid_json``.
    ``finish="length"`` with content is a genuinely truncated answer
    (``truncated_json``). Any other malformed/empty normal stop is
    ``invalid_json``.
    """
    if finish == "length" and not had_content:
        return "reasoning_loop"
    if finish == "length":
        return "truncated_json"
    return "invalid_json"


def _guard_failure_kind(limit: dict | None) -> str:
    scope = (limit or {}).get("limit_scope")
    if scope == "syntax":
        return "invalid_json"
    if scope in {"property", "duplicate"}:
        return "invalid_schema"
    return "collection_limit"


def _guard_diagnostic(limit: dict | None) -> dict:
    limit = limit or {}
    kind = _guard_failure_kind(limit)
    scope = limit.get("limit_scope")
    if scope == "syntax":
        message = "The generated response was not valid JSON"
        if limit.get("syntax_error"):
            message += f": {limit['syntax_error']}"
    elif scope == "property":
        message = f"The generated response included a forbidden property: {limit.get('property', 'unknown')}"
    elif scope == "duplicate":
        message = f"The generated response repeated an identity in {limit.get('field', 'a collection')}"
    elif limit.get("observed_count") is not None and limit.get("configured_total") is not None:
        message = (f"The generated response exceeded the {limit.get('field', 'collection')} limit "
                   f"({limit['observed_count']} items; maximum {limit['configured_total']})")
    else:
        message = "The generated response was stopped by the streaming guard; the original reason was not recorded"
    evidence = [
        f"{key}={json.dumps(value, ensure_ascii=True, default=str)}"
        for key, value in limit.items()
    ]
    return {
        "code": kind,
        "message": _redacted_schema_error(message),
        "evidence": [_redacted_schema_error(item) for item in evidence],
    }




# Human-readable error strings DERIVED from the durable failure_kind (UI
# compatibility); the classification itself is never free-form. commit_rejected
# carries no error string — the `commit` dict names the gate errors.
_FAILURE_KIND_ERROR = {
    "reasoning_loop": "reasoning_loop",
    "collection_limit": "collection_limit",
    "truncated_json": "truncated JSON at the output token limit",
    "invalid_json": "no JSON in reply",
    "invalid_schema": "provider response did not satisfy the required JSON schema",
    "contract_rejected": "The generated circuit failed a design check.",
    "provider_error": "provider error",
    "provider_rate_limited": "provider temporarily rate limited the request",
    "provider_upstream_5xx": "provider service was temporarily unavailable",
    "provider_auth": "provider authentication failed",
    "provider_request_rejected": "provider rejected the request",
    "provider_context_limit": "provider context limit exceeded",
    "provider_call_budget_exhausted": "architecture provider call budget exhausted before a required decision",
    "provider_response_format_rejected": "provider rejected the response format",
    "provider_capability_rejected": "provider does not support a required capability",
    "provider_unknown": "provider request failed",
    "transport_timeout": "provider request timed out",
    "transport_connection": "provider connection failed",
    "transport_stream_interrupted": "provider response stream was interrupted",
}

# A well-formed intent invalidated by a contract is not malformed provider JSON.
_SCHEMA_REJECTION_KINDS = frozenset({"invalid_schema", "contract_rejected"})


# Serialization recovery instruction: rebuild the pristine stage task/state and
# demand ONE compact slot object, no tools, no markdown, no prose. The reply is
# bounded by the stage's fixed serialization cap (never doubled dynamically).
_SERIALIZATION_RETRY_MSG = (
    "Your previous reply was not a single complete JSON object (the prior reply "
    "was about {prior_chars} characters and was truncated or malformed), so "
    "nothing was committed. {bounds_sentence}Do NOT call any tools. Re-emit the "
    "complete slot as ONE compact JSON object now: no markdown fences, no prose, "
    "no explanations. Omit null fields and keep every item on a single line so "
    "the whole slot fits the output budget."
)

_CONTRACT_RETRY_MSG = (
    "Your previous intent was valid JSON but failed a requirement check. "
    "Nothing was committed. Correct every diagnostic below and return a complete "
    "replacement matching the same schema. Preserve every explicit requirement "
    "and keep unspecified facts unresolved. {bounds_sentence}"
)

_SCHEMA_RETRY_MSG = (
    "Your previous reply was valid JSON but failed KiCraft's local slot validation, "
    "so nothing was committed. Validation error: {schema_error}. "
    "{bounds_sentence}Do NOT call any tools. Re-emit the complete corrected slot as "
    "ONE compact JSON object now: no markdown fences, no prose, no explanations. "
    "Preserve valid entries, correct the reported field, and omit null fields."
)

_COLLECTION_LIMIT_RETRY_MSG = (
    "Your previous reply was stopped at observed item {observed_count} of the "
    "top-level `{field}` collection because its configured {limit_scope} limit is "
    "{configured_total}; {emitted_content_chars} content characters were emitted "
    "and nothing was committed. {bounds_sentence}Do NOT call any "
    "tools. Start again from the project state and emit ONE compact slot JSON "
    "within those canonical limits. Do not continue or salvage the stopped draft."
)

_DUPLICATE_IDENTITY_RETRY_MSG = (
    "Your previous reply was stopped because `{field}` repeats identity values "
    "{duplicate_values} for unique keys {unique_keys}; "
    "{emitted_content_chars} content characters were emitted and nothing was "
    "committed. This is a duplicate-identity error, not a collection-size error. "
    "{bounds_sentence}Emit exactly one entry per logical identity. "
    "Do NOT call tools. Start again from the binding project state and emit ONE "
    "complete compact slot JSON. Do not continue or salvage the stopped draft."
)

_PROPERTY_LIMIT_RETRY_MSG = (
    "Your previous reply was stopped at object `{field}` because property "
    "`{property}` is forbidden by the response schema; {emitted_content_chars} "
    "content characters were emitted and nothing was committed. "
    "{bounds_sentence}Use only the declared fields at that object. Do NOT call "
    "tools. Start again from the binding project state and emit ONE complete "
    "compact slot JSON. Do not continue or salvage the stopped draft."
)

_SYNTAX_LIMIT_RETRY_MSG = (
    "Your previous reply was stopped because its JSON syntax became invalid at "
    "character offset {character_offset} (zero-based), line {line}, column {column}, "
    "at `{field}`: {syntax_error}. {emitted_content_chars} content characters were "
    "emitted and nothing was committed. {bounds_sentence}Do NOT call tools. "
    "Start again from the binding project state and emit ONE complete compact "
    "JSON object with unique object keys and correct delimiters and escapes. "
    "Do not continue or salvage the stopped draft."
)


def _stage_recovery_message(
    kind: str | None,
    raw: str,
    bounds_sentence: str,
    *,
    schema_error: str | None = None,
    diagnostic: dict | None = None,
    collection_limit: dict | None = None,
) -> str:
    limit = collection_limit or {}
    if limit.get("limit_scope") == "syntax":
        template = _SYNTAX_LIMIT_RETRY_MSG
    elif limit.get("limit_scope") == "property":
        template = _PROPERTY_LIMIT_RETRY_MSG
    elif limit.get("limit_scope") == "duplicate":
        template = _DUPLICATE_IDENTITY_RETRY_MSG
    elif kind == "collection_limit":
        template = _COLLECTION_LIMIT_RETRY_MSG
    elif kind == "contract_rejected":
        template = _CONTRACT_RETRY_MSG
    elif kind == "invalid_schema":
        template = _SCHEMA_RETRY_MSG
    else:
        template = _SERIALIZATION_RETRY_MSG
    message = template.format(
        prior_chars=len(raw),
        bounds_sentence=(bounds_sentence + " ") if bounds_sentence else "",
        field=limit.get("field", "unknown"),
        property=limit.get("property", "unknown"),
        observed_count=limit.get("observed_count", "unknown"),
        configured_total=limit.get("configured_total", "unknown"),
        limit_scope=limit.get("limit_scope", "total"),
        emitted_content_chars=limit.get("emitted_content_chars", len(raw)),
        duplicate_values=(
            json.dumps(limit.get("duplicate_values") or [])
            if template is _DUPLICATE_IDENTITY_RETRY_MSG
            else ""
        ),
        unique_keys=(
            json.dumps(limit.get("unique_keys") or [])
            if template is _DUPLICATE_IDENTITY_RETRY_MSG
            else ""
        ),
        schema_error=(schema_error or "unspecified schema violation")[:1200],
        syntax_error=str(limit.get("syntax_error", "invalid JSON syntax"))[:1200],
        character_offset=limit.get("character_offset", "unknown"),
        line=limit.get("line", "unknown"),
        column=limit.get("column", "unknown"),
    )
    if diagnostic:
        message += "\nConcrete diagnostic:\n" + json.dumps(diagnostic, separators=(",", ":"))
    return message


_SEMANTIC_REPAIR_MSG = (
    "The candidate is schema-valid but deterministic semantic checks found the "
    "following high-confidence defects: {diagnostics}. Preserve all valid content, "
    "correct only these defects, add no new assumptions, and return one complete "
    "JSON object matching the same schema. No tools, markdown, or prose."
)
_MAX_SEMANTIC_REPAIR_ROUNDS = 1

# A bounded follow-up may correct a changed intent contract defect.
_MAX_DESIGN_CONTRACT_REPAIR_ROUNDS = 2


def _semantic_repair_message(diagnostics: list[models.StageDiagnostic]) -> str:
    message = _SEMANTIC_REPAIR_MSG.format(
        diagnostics=json.dumps(
            [{"code": d.code, "message": d.message, "evidence": d.evidence} for d in diagnostics],
            separators=(",", ":"),
        )
    )
    message += (
        " Re-read the original brief: constraints must classify every explicit voltage, "
        "interface, inclusion or exclusion, and mechanical requirement; named_parts "
        "must contain every exact part or family named by the user. Keep facts that "
        "the brief does not establish unresolved."
    )
    if any(d.code == "intent_obligation_class_unrealizable" for d in diagnostics):
        message += (
            " Fix each flagged physical obligation by its evidence: when the evidence "
            "names a reviewed class, use that spelling; when it says 'not a part class', "
            "move the fact out of `obligations` into `constraints`, or record it as a "
            "`fabrication`/`negative` row. NEVER rename a demand to an unrelated reviewed "
            "class. A part category the reviewed library does not cover yet (a GPS module, "
            "a new sensor class) is legitimate — keep the user's own class name and let the "
            "parts stage resolve the real part."
        )
    if any(d.code == "intent_quantity_subject_unbound" for d in diagnostics):
        message += (
            " Fix each flagged `quantity` row: it counts a part class that this slot does not "
            "record, so add that class's obligation row (`kind` `physical`, `component_class` "
            "spelled as the evidence shows) or delete the count if it described a property of "
            "one part. A count of a property (pins on a header, contacts in a connector, "
            "channels of one driver) is a `quantitative` row, never a `quantity` row."
        )
    if any(d.code == "intent_prototyping_area_omitted" for d in diagnostics):
        message += (
            " The brief asks for a prototyping area (a pad field the user solders into). "
            "Record it as an obligation row with kind `fabrication` and feature "
            "`prototyping-area` — no size, no unit, and no component class: it is a "
            "property of the board itself, so it owns no requirement. Keep the brief's "
            "own wording in constraints too."
        )
    return message


def _semantic_defect_score(diagnostics: list[models.StageDiagnostic]) -> int:
    """Count concrete offenders so a repair that shrinks one diagnostic can progress."""
    return sum(max(1, len(diagnostic.evidence)) for diagnostic in diagnostics)


def _bind_intent_evidence(candidate: dict, brief: str) -> dict:
    # The session supplies the original bound brief, not the model's goal summary.
    intent = canonicalize_intent(models.IntentSlot.model_validate(candidate), brief)
    return {
        **intent.model_dump(mode="json", exclude_none=True),
        "project_stem": normalize_project_stem(candidate["project_stem"]),
    }


def _normalize_candidate_for_diagnostics(
    stage: str, candidate: dict, brief: str, semantic_state: dict,
) -> dict:
    """Reproduce the pre-diagnosis normalization of historical stage artifacts.

    Live intent interpretation does not default an input or rewrite obligation
    classes: the compiler resolves material questions against the bound brief.
    """
    if stage == "intent":
        candidate = complete_intent_classification(brief, candidate)
        candidate = complete_unstated_power_input(brief, candidate)
        # A class the writer spelled longer than the reviewed name is renamed here, before the
        # historical checks: the reviewed spelling is what the parts stage could resolve, and
        # the rename is recorded as a defaulted assumption.
        candidate = complete_class_spellings(candidate)
        candidate["project_stem"] = normalize_project_stem(candidate.get("project_stem", ""))
    elif stage == "functional_spec":
        # A board-feature block cannot be wired (it owns no net), so it is removed
        # deterministically here: the pad field survives as the intent's fabrication
        # row, and the stage still reports the block through its diagnostic.
        candidate = remove_board_feature_blocks(
            remove_mislabeled_functional_defaults(brief, semantic_state, candidate)
        )
    elif stage == "architecture":
        # A demanded part class the library cannot answer is researched and added HERE, before
        # the audit and the option blocks read it: the audit's "no carrier in the catalogue" then
        # describes a real dead end instead of the pipeline's own blind spot.
        candidate = complete_unavailable_part_classes(stage, candidate, semantic_state)
        # A load part whose reviewed supply limit is below the rail it is on has no reviewed
        # alternative to fall back on (checked inside), so the rail it needs is added here --
        # before diagnosis, so what the checker sees is a design the pipeline can build.
        candidate = complete_over_rated_supply(candidate)
        candidate = remove_mislabeled_architecture_defaults(semantic_state, candidate)
    elif stage == "bom":
        # The parts stage meets the same demand from the committed architecture's obligations.
        candidate = complete_unavailable_part_classes(stage, candidate, semantic_state)
    return candidate


def _response_policy(client, stage: str, normal_max_tokens: int) -> StageResponsePolicy:
    """The stage's immutable response policy: normal cap + reasoning, plus the
    fixed serialization cap and retry budget (see Settings.design_stage_policy).
    Clients whose settings expose the policy method get it; mocks and legacy
    settings fall back to safe defaults: the floored normal cap, the existing
    design_reasoning payload, the fixed serialization cap, one serialization
    retry."""
    fn = getattr(getattr(client, "s", None), "design_stage_policy", None)
    if callable(fn):
        pol = fn(stage, int(normal_max_tokens))
        if isinstance(pol, StageResponsePolicy):
            return pol
    return StageResponsePolicy(
        normal_max_tokens=_stage_max_tokens(stage, normal_max_tokens),
        normal_reasoning=_design_reasoning(client, stage),
        serialization_max_tokens=STAGE_SERIALIZATION_MAX_TOKENS.get(stage, 8192),
        serialization_retries=1,
        collection_bounds=STAGE_COLLECTION_BOUNDS.get(stage, ()),
        reasoning_guard=None,
    )


@dataclass(frozen=True)
class PreparedStage:
    stage: str
    prompt_state: dict
    extras: dict
    base_messages: tuple[dict, ...]
    contract: StageResponseContract
    policy: StageResponsePolicy
    tools: list[dict] | None
    executor: object | None


@dataclass(frozen=True)
class AttemptOutcome:
    kind: Literal["candidate", "questions", "recoverable_failure", "terminal_failure"]
    payload: dict


@dataclass(frozen=True)
class ProviderFacts:
    raw: str
    finish: str | None
    rounds: int | None
    tool_calls: int | None
    cost_usd: float
    had_content: bool
    loop_detected: bool
    collection_limit: dict | None
    loop_abort_reason: str | None
    collection_counts: dict
    provider: str | None = None
    usage: dict | None = None
    wall_s: float | None = None
    response_format_mode: str | None = None
    attempt_cost_usd: float | None = None
    http_status: int | None = None
    request_id: str | None = None
    draft_ordinal: int | None = None
    settled_post_cost_usd: float | None = None


def _scoped_draft(perform, *args, meta_ctx, default_purpose="normal", **kwargs):
    meter = current_stage_meter()
    scope = meter.draft_scope(meta_ctx.get("draft_purpose", default_purpose)) if meter else nullcontext()
    with scope as draft:
        result = perform(*args, meta_ctx=meta_ctx, **kwargs)
    return result, draft.ordinal if draft else None


def call_stage_provider(
    client,
    prepared: PreparedStage,
    *,
    messages: list[dict],
    response_format: dict | None,
    max_tokens: int,
    temperature: float,
    reasoning: dict | None,
    reasoning_guard,
    progress,
    meta_ctx: dict,
) -> ProviderFacts:
    """Make exactly one normal or tool-enabled provider call."""
    call_t0 = time.monotonic()
    if prepared.tools:
        result, ordinal = _scoped_draft(
            client.chat_with_tools,
            messages,
            prepared.tools,
            prepared.executor,
            max_tokens=max_tokens,
            temperature=temperature,
            max_rounds=_BOM_MAX_ROUNDS,
            progress=progress,
            meta_ctx=meta_ctx,
            reasoning=reasoning,
            reasoning_guard=reasoning_guard,
            collection_bounds=prepared.policy.collection_bounds,
            response_format=response_format,
        )
        content = result["text"]
        rounds = result.get("rounds")
        tool_calls = result.get("tool_calls")
    else:
        result, ordinal = _scoped_draft(
            client.chat,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            progress=progress,
            meta_ctx=meta_ctx,
            reasoning=reasoning,
            reasoning_guard=reasoning_guard,
            collection_bounds=prepared.policy.collection_bounds,
            response_format=response_format,
        )
        content = result.get("text") or ""
        rounds = None
        tool_calls = None
    return ProviderFacts(
        raw=content or result.get("reasoning") or "",
        finish=result.get("finish_reason"),
        rounds=rounds,
        tool_calls=tool_calls,
        cost_usd=result["cost_usd"],
        had_content=bool(content),
        loop_detected=bool(result.get("loop_detected")),
        collection_limit=result.get("collection_limit"),
        loop_abort_reason=result.get("loop_abort_reason"),
        collection_counts=result.get("collection_counts") or {},
        provider=result.get("provider"),
        usage=result.get("usage") or {},
        wall_s=round(time.monotonic() - call_t0, 3),
        response_format_mode=result.get("response_format_mode") or ("json_schema" if response_format is not None else "none"),
        attempt_cost_usd=result.get("last_call_cost_usd"),
        http_status=result.get("http_status"),
        request_id=result.get("request_id"),
        draft_ordinal=ordinal,
        settled_post_cost_usd=result.get("last_call_settled_cost_usd"),
    )


def run_serialization_recovery(
    client,
    prepared: PreparedStage,
    *,
    messages: list[dict],
    response_format: dict | None,
    temperature: float,
    reasoning_guard,
    progress,
    meta_ctx: dict,
) -> ProviderFacts:
    """Make the one tool-free recovery call with the prepared full-slot contract."""
    call_t0 = time.monotonic()
    result, ordinal = _scoped_draft(
        client.chat,
        messages,
        default_purpose="corrective" if meta_ctx.get("semantic_repair") else "serialization",
        max_tokens=int(prepared.policy.serialization_max_tokens),
        temperature=temperature,
        progress=progress,
        meta_ctx=meta_ctx,
        reasoning={"enabled": False},
        reasoning_guard=reasoning_guard,
        collection_bounds=prepared.policy.collection_bounds,
        response_format=response_format,
    )
    content = result.get("text") or ""
    return ProviderFacts(
        raw=content or result.get("reasoning") or "",
        finish=result.get("finish_reason"),
        rounds=None,
        tool_calls=None,
        cost_usd=result["cost_usd"],
        had_content=bool(content),
        loop_detected=bool(result.get("loop_detected")),
        collection_limit=result.get("collection_limit"),
        loop_abort_reason=result.get("loop_abort_reason"),
        collection_counts=result.get("collection_counts") or {},
        provider=result.get("provider"),
        usage=result.get("usage") or {},
        wall_s=round(time.monotonic() - call_t0, 3),
        response_format_mode=result.get("response_format_mode") or ("json_schema" if response_format is not None else "none"),
        http_status=result.get("http_status"),
        request_id=result.get("request_id"),
        draft_ordinal=ordinal,
        settled_post_cost_usd=result.get("last_call_settled_cost_usd"),
    )


def decode_stage_response(
    prepared: PreparedStage,
    facts: ProviderFacts,
) -> AttemptOutcome:
    """Parse and normalize one response without mutating durable state."""
    try:
        if facts.finish == "collection_limit":
            raise ValueError("stream collection limit")
        parsed = _extract_json(facts.raw)
        # Preserve the provider's representation for the audit after construction.
        candidate, expanded = _normalize_stage_response(
            prepared.stage,
            copy.deepcopy(parsed) if prepared.stage == "architecture" else parsed,
            prepared.prompt_state,
        )
        kind = "candidate"
        if "questions" in candidate:
            kind = "questions"
            candidate["questions"] = _normalize_questions(candidate["questions"], prepared.stage)
        payload = {
            "candidate": candidate,
            "expanded_component_count": expanded,
            "parsed": parsed,
        }
        return AttemptOutcome(kind, payload)
    except StageSchemaError as exc:
        diagnostic = _exception_diagnostic(exc)
        # A StageSchemaError that carries a diagnostic is a semantic/recipe
        # contract refusing a schema-clean candidate, not malformed provider
        # output. Label it separately so the failure_kind, the ledger and the
        # investigation all name the cause instead of "this was JSON".
        return AttemptOutcome(
            "recoverable_failure",
            {
                "failure_kind": "contract_rejected" if diagnostic else "invalid_schema",
                "schema_error": str(exc),
                "diagnostic": diagnostic,
            },
        )
    except (json.JSONDecodeError, ValueError):
        kind = (
            _guard_failure_kind(facts.collection_limit)
            if facts.finish == "collection_limit"
            else (
                "reasoning_loop"
                if facts.loop_detected
                else _classify_parse_failure(facts.finish, facts.had_content)
            )
        )
        diagnostic = _guard_diagnostic(facts.collection_limit) if facts.finish == "collection_limit" else None
        return AttemptOutcome(
            "recoverable_failure",
            {
                "failure_kind": kind,
                "schema_error": diagnostic["message"] if diagnostic else None,
                "diagnostic": diagnostic,
                "collection_limit": facts.collection_limit if diagnostic else None,
            },
        )


def commit_candidate(prepared: PreparedStage, candidate: dict, state_path, brief, workspace):
    """Commit one candidate exactly once."""
    slot = dict(candidate)
    project_stem = slot.pop("project_stem", None)
    ok, result = commit_stage(
        prepared.stage, dict(slot), state_path, brief, project_stem, workspace
    )
    return ok, result, slot


def _diagnose_stage_locally(progress, stage: str, **kwargs):
    with local_work(progress, stage, "semantic_validation") as mark_failed:
        diagnostics = diagnose_stage(stage, **kwargs)
        if progress is not None and any(
            row.severity in {"repair_required", "fab_gate"} for row in diagnostics
        ):
            mark_failed()
        return diagnostics


def finalize_stage(
    client,
    *,
    run_id,
    stage: str,
    state_path,
    progress,
    ok: bool,
    t0: float,
    cpu0: float,
    cost_usd: float,
    attempts: int,
    rounds,
    tool_calls,
    emitted_collection_count: int,
    expanded_component_count: int,
    outcome: dict,
    defect_codes: tuple[str, ...] = (),
    contract_rejections: int | None = None,
    semantic_repair_rounds: int | None = None,
    whole_slot: bool = False,
    reader_contract_clean: bool | None = None,
) -> dict:
    """Persist status and ledger once, then build the caller-visible result."""
    wall_s = round(time.monotonic() - t0, 3)
    cpu_s = round(_child_cpu_s() - cpu0, 3)
    meter = current_stage_meter()
    publication = {}
    provider_ok = outcome.get("provider_ok")
    if meter is not None:
        source = outcome.get("execution_source")
        measurement = meter.snapshot()
        if source is None and not measurement["drafts"] and ok:
            source = "mixed" if measurement["audit_calls"] or measurement["reconciliation_calls"] else "deterministic"
        eligible = whole_slot and measurement["provider_ok"] is True
        publication = meter.snapshot(
            execution_source=source,
            first_draft_accepted=(ok and measurement["drafts"] == 1) if eligible else None,
            reader_contract_clean=reader_contract_clean,
        )
        cost_usd = publication.pop("cost_usd")
        provider_ok = publication.pop("provider_ok")
    legacy = {"attempts": attempts} if meter is None else {}
    # A refusal raised by a deterministic contract is not a draft defect, so it
    # carries a bare `diagnostic` rather than a `StageDiagnostic` row. Surface it
    # as this stage's one diagnostics row: the status, the event stream and every
    # later investigation read `diagnostics`, and an empty list there is why a
    # refusal's reason had to be recovered by hand (a replayed contract refusal
    # printed "see the diagnostic" and nothing else).
    diagnostics = list(outcome.get("diagnostics") or [])
    if not diagnostics:
        refusal = outcome.get("diagnostic")
        if isinstance(refusal, dict) and refusal:
            diagnostics = [refusal]
    stamp_stage_status(
        state_path,
        stage,
        ok,
        cost_usd=cost_usd,
        **legacy,
        rounds=rounds,
        tool_calls=tool_calls,
        wall_s=wall_s,
        cpu_s=cpu_s,
        provider_ok=provider_ok,
        schema_ok=outcome.get("schema_ok"),
        semantic_clean=outcome.get("semantic_clean"),
        repair_required=outcome.get("repair_required", False),
        fab_safe=outcome.get("fab_safe"),
        repair_attempted=outcome.get("repair_attempted", False),
        repair_adopted=outcome.get("repair_adopted", False),
        diagnostics=diagnostics,
        error=outcome.get("error"),
        failure_kind=outcome.get("failure_kind"),
        work_units=outcome.get("work_units"),
        reused_work_units=outcome.get("reused_work_units"),
        aggregate_repair_rounds=outcome.get("aggregate_repair_rounds"),
        **publication,
    )
    _record_stage_ledger(
        client,
        run_id=run_id,
        stage=stage,
        ok=ok,
        **legacy,
        rounds=rounds,
        tool_calls=tool_calls,
        wall_s=wall_s,
        cpu_s=cpu_s,
        cost_usd=cost_usd,
        failure_kind=outcome.get("failure_kind"),
        emitted_collection_count=emitted_collection_count,
        expanded_component_count=expanded_component_count,
        work_units=outcome.get("work_units"),
        reused_work_units=outcome.get("reused_work_units"),
        aggregate_repair_rounds=outcome.get("aggregate_repair_rounds"),
        provider_ok=provider_ok,
        **publication,
    )
    if progress:
        for diagnostic in outcome.get("diagnostics") or []:
            progress({"kind": "stage_diagnostic", "stage": stage, **diagnostic})
        progress(
            {
                "kind": "stage_done",
                "stage": stage,
                "ok": ok,
                "cost": cost_usd,
                **legacy,
                **publication,
                "provider_ok": provider_ok,
                "warning": bool(outcome.get("diagnostics")),
                "semantic_clean": outcome.get("semantic_clean"),
                "fab_safe": outcome.get("fab_safe"),
                "failure_kind": outcome.get("failure_kind"),
                "error": outcome.get("error"),
                "schema_error": outcome.get("schema_error"),
                "diagnostic": outcome.get("diagnostic"),
                **({"collection_limit": outcome["collection_limit"]}
                   if isinstance(outcome.get("collection_limit"), dict) else {}),
                "work_units": outcome.get("work_units"),
                "reused_work_units": outcome.get("reused_work_units"),
                "aggregate_repair_rounds": outcome.get("aggregate_repair_rounds"),
                "retryable": outcome.get("failure_kind") == "provider_rate_limited",
                "retry_action": (
                    "retry_stage"
                    if outcome.get("failure_kind") == "provider_rate_limited"
                    else None
                ),
                **stage_telemetry(
                    defect_codes=defect_codes,
                    outcome=outcome,
                    contract_rejections=contract_rejections,
                    semantic_repair_rounds=semantic_repair_rounds,
                ),
            }
        )
    return {
        "stage": stage,
        "commit_ok": ok,
        "cost_usd": cost_usd,
        **legacy,
        "rounds": rounds,
        "tool_calls": tool_calls,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "emitted_collection_count": emitted_collection_count,
        "expanded_component_count": expanded_component_count,
        **outcome,
        **publication,
        "provider_ok": provider_ok,
    }


WORK_UNIT_MIN_REPAIR_ROUNDS = 1
WORK_UNIT_MAX_REPAIR_ROUNDS = 3


def _work_unit_instructions(
    unit: StageWorkUnit,
    unit_index: int,
    unit_total: int,
    prompt_state: dict,
) -> str:
    boundary = {
        "unit_id": unit.unit_id,
        "unit_index": unit_index,
        "unit_total": unit_total,
        "target_sheet": unit.sheet,
        "excluded_refs": list(unit.excluded_refs),
        "excluded_pins": [{"ref": ref, "pin": pin} for ref, pin in unit.excluded_pins],
        "planned_resolution_source": unit.planned_resolution_source,
        "recipe_ids": list(unit.recipe_ids),
        "lowerer_ids": list(unit.lowerer_ids),
    }
    if unit.requirement_ids:
        boundary["scope"] = "owned_requirements"
        boundary["requirement_ids"] = list(unit.requirement_ids)
        boundary["owned_roles"] = list(unit.owned_roles)
        boundary["owned_requirements"] = [
            requirement
            for requirement in (prompt_state.get("architecture") or {}).get("requirements") or []
            if isinstance(requirement, dict) and str(requirement.get("id")) in unit.requirement_ids
        ]
    else:
        # Empty requirement_ids means the architecture did not decompose this
        # sheet, not that the model owns nothing.
        boundary["scope"] = "complete_sheet"
    if unit.stage == "bom":
        architecture_sheets = (prompt_state.get("architecture") or {}).get("sheets") or []
        target = next(
            (
                sheet
                for sheet in architecture_sheets
                if isinstance(sheet, dict) and sheet.get("name") == unit.sheet
            ),
            {},
        )

        def topology_key(value: object) -> str:
            return re.sub(r"[^a-z0-9]", "", str(value).lower())

        target_tokens = {
            topology_key(unit.sheet),
            topology_key(target.get("stem") or ""),
        }
        topologies = (prompt_state.get("architecture") or {}).get("topologies") or {}
        target_topology = next(
            (value for key, value in topologies.items() if topology_key(key) in target_tokens),
            None,
        )
        boundary["target_topology"] = target_topology
        boundary["target_function"] = target.get("function")
        boundary["excluded_sheets"] = [
            sheet.get("name")
            for sheet in architecture_sheets
            if isinstance(sheet, dict) and sheet.get("name") != unit.sheet
        ]
        declared = set((prompt_state.get("architecture") or {}).get("declared_interfaces") or [])
        owned_declared = [
            requirement_id for requirement_id in unit.requirement_ids if requirement_id in declared
        ]
        boundary["owned_output"] = (
            "Only components physically installed in target_sheet to implement "
            "the owned_requirements, or target_function and target_topology when "
            "scope is complete_sheet. Stage-wide programming and decoupling rules "
            "apply only to ICs owned by this unit, never to a sibling or recipe IC. "
            "Emit at least one group unless a locked circuit recipe already populates "
            "this sheet. Never recreate the whole-board BOM, another requirement's "
            "parts, read_only_exclusions, or PRIOR ACCEPTED WORK UNITS."
        )
        if owned_declared:
            # `docs/plans/architecture-constructive-slot-2026-09-14.md` §4.2: this part has
            # no curated recipe, so its pin functions are a model claim, not verified data.
            boundary["declared_interfaces"] = owned_declared
            boundary["owned_output"] += (
                " DECLARED INTERFACES: " + ", ".join(owned_declared) + " have no curated "
                "recipe — their pin functions are a claim. Source a real orderable part, and "
                "check each claimed function against it rather than assuming the assignment."
            )
    else:
        boundary["owned_refs"] = list(unit.refs)
        boundary["owned_pins"] = [{"ref": ref, "pin": pin} for ref, pin in unit.expected_pins]
    return json.dumps(boundary, separators=(",", ":"))


def _work_unit_extras(unit: StageWorkUnit, extras: dict) -> dict:
    if unit.stage == "bom":
        return {key: value for key, value in extras.items() if not str(key).startswith("_")}
    refs = set(unit.refs)
    pinouts = extras.get("symbol_pinouts") or {}
    filtered = {ref: info for ref, info in pinouts.items() if ref in refs}
    if not filtered:
        filtered = dict(pinouts)
    result = {"symbol_pinouts": filtered}
    for key in ("locked_pin_assignments", "locked_no_connect_pins", "recipe_locked_pins"):
        if key in extras:
            result[key] = [
                row
                for row in extras.get(key) or []
                if isinstance(row, dict) and str(row.get("ref")) in refs
            ]
    return result


def _work_unit_prompt_state(unit: StageWorkUnit, prompt_state: dict) -> dict:
    if unit.stage not in {"bom", "wiring"}:
        return prompt_state
    refs = set(unit.refs)
    architecture = dict(prompt_state.get("architecture") or {})
    relevant_nets = [
        net
        for net in architecture.get("inter_sheet_nets") or []
        if isinstance(net, dict)
        and any(
            isinstance(endpoint, dict) and endpoint.get("sheet") == unit.sheet
            for endpoint in net.get("endpoints") or []
        )
    ]
    relevant_sheets = {
        str(endpoint.get("sheet"))
        for net in relevant_nets
        for endpoint in net.get("endpoints") or []
        if isinstance(endpoint, dict) and endpoint.get("sheet")
    } | {unit.sheet}
    if unit.stage == "bom":
        # The sheet enum already constrains every emitted group to this sheet.
        # Showing sibling functions here causes whole-board parts to be moved
        # into that sheet rather than limiting the model to its actual owner.
        relevant_sheets = {unit.sheet}
    architecture["sheets"] = [
        sheet
        for sheet in architecture.get("sheets") or []
        if isinstance(sheet, dict) and str(sheet.get("name")) in relevant_sheets
    ]
    architecture["inter_sheet_nets"] = relevant_nets
    architecture["requirements"] = [
        requirement
        for requirement in architecture.get("requirements") or []
        if isinstance(requirement, dict)
        and requirement.get("sheet") == unit.sheet
        and (
            unit.stage != "bom"
            or not unit.requirement_ids
            or str(requirement.get("id")) in unit.requirement_ids
        )
    ]
    architecture["recipe_selections"] = [
        selection
        for selection in architecture.get("recipe_selections") or []
        if isinstance(selection, dict)
        and unit.sheet in {str(sheet) for sheet in (selection.get("sheets") or {}).values()}
    ]
    architecture["recipe_resolution"] = [
        record
        for record in architecture.get("recipe_resolution") or []
        if isinstance(record, dict)
        and str(record.get("requirement_id")) in set(unit.requirement_ids)
    ]
    architecture["unresolved_requirement_ids"] = [
        requirement_id
        for requirement_id in architecture.get("unresolved_requirement_ids") or []
        if str(requirement_id) in set(unit.requirement_ids)
    ]
    if unit.stage == "bom":
        target_tokens = {
            re.sub(r"[^a-z0-9]", "", str(value).lower())
            for sheet in architecture["sheets"]
            for value in (sheet.get("name"), sheet.get("stem"))
            if value
        }
        architecture["topologies"] = {
            key: value
            for key, value in (architecture.get("topologies") or {}).items()
            if re.sub(r"[^a-z0-9]", "", str(key).lower()) in target_tokens
        }
        upstream = prompt_state.get("architecture") or {}
        owned_ids = {str(row.get("id")) for row in architecture["requirements"]}
        exclusions = {
            "requirements": [
                {
                    key: row[key]
                    for key in ("id", "sheet", "role", "family", "exact_part")
                    if key in row
                }
                for row in upstream.get("requirements") or []
                if isinstance(row, dict) and str(row.get("id")) not in owned_ids
            ],
            "recipes": [
                {
                    key: row[key]
                    for key in ("recipe", "instance", "sheets", "requirement_ids")
                    if key in row
                }
                for row in upstream.get("recipe_selections") or []
                if isinstance(row, dict)
            ],
        }
        # Intent remains complete: explicit part choices, assembly/mechanical
        # constraints and expertise still govern sourcing. Full upstream state
        # is independently retained for validation, normalization and commit.
        return {
            "intent": prompt_state.get("intent"),
            "architecture": architecture,
            "read_only_exclusions": exclusions,
        }
    bom = dict(prompt_state.get("bom") or {})
    bom["parts"] = [
        part
        for part in bom.get("parts") or []
        if isinstance(part, dict) and str(part.get("ref")) in refs
    ]
    bom["connections"] = [
        connection
        for connection in bom.get("connections") or []
        if isinstance(connection, dict)
        and (connection.get("endpoints") or [])
        and all(
            isinstance(endpoint, dict) and str(endpoint.get("ref")) in refs
            for endpoint in connection.get("endpoints") or []
        )
    ]
    bom["no_connect_pins"] = [
        endpoint
        for endpoint in bom.get("no_connect_pins") or []
        if isinstance(endpoint, dict) and str(endpoint.get("ref")) in refs
    ]
    return {"architecture": architecture, "bom": bom}


def _work_unit_user_prompt(
    *,
    stage: str,
    brief: str,
    prompt_state: dict,
    extras: dict,
    unit: StageWorkUnit,
    accepted_summary: list[dict],
    answers,
    instruction,
    feedback: dict | str | None,
) -> str:
    visible_state = _work_unit_prompt_state(unit, prompt_state)
    visible_accepted_summary = [] if stage == "wiring" else accepted_summary
    user = (
        f"PROJECT BRIEF:\n{brief}\n\n"
        f"CURRENT DESIGN STATE (JSON):\n{json.dumps(visible_state, separators=(',', ':'))}\n\n"
        "WORK-UNIT REFERENCE DATA (complete, not truncated):\n"
        f"{json.dumps(_work_unit_extras(unit, extras), separators=(',', ':'))}\n\n"
        "PRIOR ACCEPTED WORK UNITS (read-only):\n"
        f"{json.dumps(visible_accepted_summary, separators=(',', ':'))}"
    )
    if stage == "bom":
        user += (
            "\n\nThe project brief, global architecture facts and sourcing reference "
            "data are constraints, not a request to emit the whole board. Implement "
            "only the WORK UNIT's owned requirements (or its complete target sheet "
            "when no requirement decomposition exists). All read_only_exclusions "
            "and prior accepted groups are already owned elsewhere."
        )
    if answers:
        qa = "\n".join(
            f"Q: {answer.get('text', '')}\nA: {answer.get('answer', '')}" for answer in answers
        )
        user += f"\n\nThe user answered earlier clarifying questions:\n{qa}"
    if instruction:
        user += f"\n\nUser change request for {stage}: {instruction}"
    if stage == "bom":
        user += _bom_part_hints(
            brief,
            instruction or "",
            *(str(answer.get("answer", "")) for answer in (answers or [])),
        )
    if feedback is not None:
        rendered = feedback if isinstance(feedback, str) else json.dumps(feedback, default=str)
        user += (
            "\n\nAGGREGATE OR LOCAL DEFECTS TO REPAIR:\n"
            f"{rendered}\nReturn a complete replacement for only this work unit."
        )
    return user + f"\n\nProduce the {stage} work-unit JSON now."


def drive_stage(
    client,
    stage,
    brief,
    state_path,
    workspace,
    max_tokens=4096,
    max_retries=2,
    progress=None,
    answers=None,
    instruction=None,
    meta_ctx=None,
    core_defaults=None,
    *,
    review_before_commit: bool = False,
    auto_default_questions: bool | None = None,
    attempt_observer: Callable[[dict], None] | None = None,
) -> dict:
    """Interpret intent; downstream slots belong to the design compiler."""
    if stage != "intent":
        raise ValueError(f"Standalone stage generation is only available for intent, not {stage!r}.")
    from .spend_guard import BudgetExceeded, KillSwitchEngaged

    meter = StageMeter(
        on_dispatch=(lambda row: progress({"kind": "provider_dispatch", "stage": stage, **row}))
        if progress else None,
    )
    meta_ctx = dict(meta_ctx or {}, stage_drive_id=meter.stage_drive_id)
    notify = (lambda row: progress({"stage_drive_id": meter.stage_drive_id, **row})) if progress else None
    t0 = time.monotonic()
    cpu0 = _child_cpu_s()

    def record_nonterminal(result, reason):
        measurement = meter.snapshot(execution_source=result.get("execution_source"),
                                     reader_contract_clean=result.get("reader_contract_clean"))
        result.pop("attempts", None)
        result.update(measurement)
        _record_stage_ledger(
            client, run_id=meta_ctx.get("run_id"), stage=stage, ok=None,
            rounds=result.get("rounds"), tool_calls=result.get("tool_calls"),
            wall_s=result.get("wall_s", round(time.monotonic() - t0, 3)),
            cpu_s=result.get("cpu_s", round(_child_cpu_s() - cpu0, 3)),
            failure_kind=reason, work_units=result.get("work_units"),
            reused_work_units=result.get("reused_work_units"),
            aggregate_repair_rounds=result.get("aggregate_repair_rounds"), **measurement,
        )
        if notify:
            notify({"kind": "stage_usage", "stage": stage, "status": reason, **measurement})

    with meter.bind():
        try:
            result = _drive_intent(
                client, brief, state_path, workspace, max_tokens, max_retries, notify,
                answers, instruction, meta_ctx, review_before_commit=review_before_commit,
                auto_default_questions=auto_default_questions, attempt_observer=attempt_observer,
            )
        except (BudgetExceeded, KillSwitchEngaged):
            record_nonterminal({}, "budget_refused")
            raise
        if "stage_drive_id" not in result:
            reason = ("awaiting_input" if result.get("needs_input") else "awaiting_review"
                      if result.get("needs_review") else result.get("failure_kind") or "debug")
            record_nonterminal(result, reason)
        return result


def _drive_intent(
    client, brief, state_path, workspace, max_tokens, max_retries, progress, answers,
    instruction, meta_ctx, *, review_before_commit, auto_default_questions,
    attempt_observer,
) -> dict:
    stage = "intent"
    run_id = (meta_ctx or {}).get("run_id")
    active_client = client
    t0 = time.monotonic()
    cpu0 = _child_cpu_s()
    autonomous = auto_default_questions is True and not review_before_commit
    auto_default = _auto_default_questions_enabled(
        stage,
        review_before_commit=review_before_commit,
        auto_default_questions=auto_default_questions,
    )
    if progress:
        progress({"kind": "stage_start", "stage": stage, "model": _client_model(client)})

    def operational_failure(failure_kind: str, error: str) -> dict:
        outcome = {"error": error, "failure_kind": failure_kind}
        if review_before_commit:
            return {"stage": stage, "commit_ok": False, **outcome}
        return finalize_stage(
            client, run_id=run_id, stage=stage, state_path=state_path, progress=progress,
            ok=False, t0=t0, cpu0=cpu0, cost_usd=0.0, attempts=0, rounds=None, tool_calls=None,
            emitted_collection_count=0, expanded_component_count=0, outcome=outcome,
        )

    prep = prepare_stage(stage, state_path, workspace)
    if prep.returncode != 0:
        err = (prep.stderr.strip() or prep.stdout.strip() or "no subprocess output")[:600]
        return operational_failure("stage_prep_failed", f"stage-prep failed: {err}")
    try:
        prep_json = json.loads(prep.stdout)
        if not isinstance(prep_json, dict) or not isinstance(prep_json.get("state"), dict):
            raise ValueError("stage-prep output is missing the state object")
        raw_extras = prep_json.get("extras")
        if raw_extras is not None and not isinstance(raw_extras, dict):
            raise ValueError("stage-prep extras must be an object")
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return operational_failure(
            "stage_prep_failed",
            f"stage-prep returned invalid process output: {exc}",
        )
    extras = prep_json.get("extras") or {}

    # Bookkeeping the model has no use for stays out of its prompt.
    prompt_state = dict(prep_json["state"])
    prompt_state.pop("stage_status", None)
    from kicraft.design.requirements import source_operands
    prompt_state["_source_operands"] = source_operands(brief)

    user = f"PROJECT BRIEF:\n{brief}\n\nCURRENT DESIGN STATE (JSON):\n{json.dumps(prompt_state)}"
    if extras:
        # Reference contracts must remain complete JSON: slicing can hide a
        # selected device's GPIO restrictions or the lowerer port contracts.
        user += "\n\nSTAGE EXTRAS (reference data from stage-prep):\n" + json.dumps(
            extras, separators=(",", ":")
        )
    if answers:
        qa = "\n".join(f"Q: {a.get('text', '')}\nA: {a.get('answer', '')}" for a in answers)
        user += f"\n\nThe user answered your earlier clarifying question(s):\n{qa}"
    semantic_state = {
        **prompt_state,
        "_stage_answers": list(answers or []),
        "_stage_extras": extras,
    }
    if instruction:
        user += (
            f"\n\nThe user requests this change to the {stage}: {instruction}\n"
            "Re-draft the slot to honor it, keeping everything else consistent."
        )
    user += f"\n\nProduce the {stage} slot JSON now."

    # Automatic defaults must not prevent reporting a material decision.
    try:
        contract = build_stage_response_contract(stage, prompt_state)
    except ValueError as exc:
        return operational_failure(
            "stage_contract_failed",
            f"stage contract failed: {exc}",
        )
    policy = _response_policy(client, stage, max_tokens)

    messages = [
        {
            "role": "system",
            "content": build_system(contract, policy.collection_bounds, autonomous=autonomous)
            + "\nInterpret the stated requirements only. Leave unspecified electrical and "
            "physical facts unknown. Do not choose a supply, connection, class or part "
            "that the user did not specify.",
        },
        {"role": "user", "content": user},
    ]
    if autonomous:
        messages[0]["content"] += (
            "\nAutonomous design mode. Options are conditional proposals only, never requirements. "
            "No waiver, substitution, verified equipment fact or safety approval. Keep conflicts explicit. "
            "Represent a connector once by its physical class and applicable counts, not as a second "
            "protocol unless the brief specifies bus behavior. Use typed adjustment mechanisms, "
            "quantities and conversions rather than encoding multiple constraints in one description. "
            "Use short canonical noun phrases, not sentences or component narratives. Keep numbers "
            "out of quantity names: put values in value/unit and use positive or negative output "
            "voltage for signed rails. Count the same class you declare. Do not turn an adjustable "
            "function into a fitted switch, a supplied battery into an assembled part, a named "
            "connector standard into a generic header, or an IC order into a component class. "
            "Keep part names in named_parts, channel counts and operating values in "
            "quantitative rows, not repeated in the operation. An adjustable or switchable property "
            "does not imply a physical switch or even a particular actuator. When the mechanism is "
            "unspecified say 'selectable; mechanism unspecified'. A driver FOR a load does not imply "
            "the load is assembled on the PCB: preserve the load and count in output and quantitative "
            "rows unless onboard placement is stated. Do not translate a verb "
            "into an extra IC or logic family when a stated component performs that function. "
            "Do not add an onboard part for an external load. Do not multiply plural nouns into "
            "unstated quantities. For items in each of N locations the implied minimum is N unless "
            "a larger count is stated. For missing operating points offer "
            "concrete bounded targets, not instructions to specify or confirm a value."
        )
    response_format = contract.response_format

    # Rebuild corrections from the original prompt, not an accumulated transcript.
    base_messages = messages
    ladder_modes = _contract_ladder_modes(active_client)
    prepared = PreparedStage(
        stage=stage,
        prompt_state=prompt_state,
        extras=extras,
        base_messages=tuple(base_messages),
        contract=contract,
        policy=policy,
        tools=None,
        executor=None,
    )

    def _debug_context(raw_response: str) -> dict:
        return {
            "prompt_state": prompt_state,
            "extras": extras,
            "base_messages": base_messages,
            "response_schema": contract.schema,
            "response_format": response_format,
            "raw_response": raw_response,
            "response_policy": {
                **asdict(policy),
                "design_temperature": _design_temperature(active_client),
                "serialization_escape_temperature": float(
                    getattr(
                        getattr(active_client, "s", None),
                        "serialization_escape_temperature",
                        0.4,
                    )
                ),
                "stage_semantics": getattr(
                    getattr(active_client, "s", None), "stage_semantics", "observe"
                ),
                "max_retries": max_retries,
            },
        }

    defaults = {}
    deferred = {}
    refusal = None
    retained = (prompt_state.get("partial_intent") or {}).get("assumptions", []) if answers else []

    def decode_intent(facts):
        """Resolve proposals before normal validation, including repair and serialization."""
        nonlocal refusal
        outcome = decode_stage_response(prepared, facts)
        if outcome.kind not in {"questions", "candidate"}:
            return outcome
        candidate = outcome.payload["candidate"]
        questions = candidate.get("questions", [])
        if auto_default_questions is False:
            for q in questions:
                q["blocking"] = True
            return outcome
        if not auto_default or any(q.get("reconcile_target") for q in questions):
            return outcome
        if autonomous and "goal" not in candidate:
            return outcome
        # Re-evaluate deferred topics on every replacement draft. A repair
        # that loses the reviewed profile must reopen them, not inherit it.
        pending = dict(deferred)
        for q in questions:
            choice = preference_default(q)
            if choice and q["text"] not in pending:
                defaults.setdefault(q["text"], choice)
            else:
                if auto_default_questions is True:
                    q["material"] = True
                pending[q["text"]] = q
        if autonomous and "goal" in candidate:
            deferred.update(pending)
            source = canonicalize_intent(models.IntentSlot.model_validate(candidate), brief)
            try:
                source, decisions = autonomous_cell_mate(source, brief)
                if decisions:
                    candidate["obligations"] = [row.model_dump(mode="json", exclude_none=True) for row in source.obligations]
                decisions.extend(autonomous_assumptions(source, list(pending.values()), brief=brief))
            except ValueError as exc:
                refusal = str(exc)
                return AttemptOutcome("questions", {**outcome.payload, "candidate": {
                    **candidate, "questions": [{"text": refusal, "blocking": True, "material": True}],
                }})
            if decisions:
                candidate["assumptions"] = list(dict.fromkeys([*candidate.get("assumptions", []), *decisions]))
            pending.clear()
        if pending:
            candidate["questions"] = list(pending.values())
            outcome = AttemptOutcome("questions", outcome.payload)
        elif "goal" in candidate and questions:
            candidate.pop("questions")
            outcome = AttemptOutcome("candidate", outcome.payload)
        if "goal" not in candidate:
            return outcome
        if defaults or retained:
            assumptions = candidate.setdefault("assumptions", [])
            for line in retained:
                if line.endswith(" (defaulted)") and " → " in line and line not in assumptions:
                    assumptions.append(line)
            for text, choice in defaults.items():
                line = (design_assumption(text, choice, "recommended cosmetic preference",
                                         "affects presentation only") if autonomous
                        else f"{text} → {choice} (defaulted)")
                if line not in assumptions:
                    assumptions.append(line)
        return outcome

    def park_for_questions(candidate: dict, raw_response: str, *, include_debug: bool) -> dict:
        questions = candidate["questions"]
        if autonomous:
            reason = refusal or "No complete typed interpretation for: " + "; ".join(q["text"] for q in questions)
            return finalize_stage(
                client, run_id=run_id, stage=stage, state_path=state_path, progress=progress,
                ok=False, t0=t0, cpu0=cpu0, cost_usd=total_cost, attempts=attempts, rounds=rounds,
                tool_calls=tool_calls_ct, emitted_collection_count=0, expanded_component_count=0,
                outcome={"failure_kind": "electrical_refusal",
                         "error": f"{reason} Revise the brief to resolve this requirement."},
            )
        partial_intent = (
            _bind_intent_evidence({k: v for k, v in candidate.items() if k != "questions"}, brief)
            if "goal" in candidate
            else None
        )
        # Classification hints are useful only during selection. Never let
        # them become user evidence. Show proven conflicts before asking
        # for operating values that depend on the conflicting specification.
        questions = [{k: v for k, v in q.items() if k != "topics"} for q in questions]
        evidence = (partial_intent or {}).get("evidence") or {}
        conflicts = [
            models.Question(stage=stage, decision_id=item["decision_id"], text=item["text"],
                            blocking=True).model_dump()
            for item in evidence.get("contradictions", [])
            if not any(q["text"] == item["text"] for q in questions)
        ]
        questions = conflicts + questions
        if not review_before_commit:
            attach_questions(state_path, stage, questions, partial_intent=partial_intent)
        if progress:
            progress({"kind": "question", "stage": stage, "questions": questions})
        result = {
            "stage": stage,
            "commit_ok": False,
            "needs_input": True,
            "questions": questions,
            "cost_usd": total_cost,
            "attempts": attempts,
        }
        if partial_intent is not None:
            result["partial_intent"] = partial_intent
        if include_debug:
            result.update(
                rounds=rounds,
                tool_calls=tool_calls_ct,
                wall_s=round(time.monotonic() - t0, 3),
                cpu_s=round(_child_cpu_s() - cpu0, 3),
                provider_ok=provider_ok,
                schema_ok=schema_ok,
                debug_context=_debug_context(raw_response),
            )
        return result

    def _lean_retry(assistant_text: str | None, user_msg: str) -> list[dict]:
        msgs = list(base_messages)
        if assistant_text:
            msgs.append({"role": "assistant", "content": assistant_text})
        msgs.append({"role": "user", "content": user_msg})
        return msgs

    total_cost = 0.0
    last: dict = {}
    # Policy was resolved before prompt construction so the first attempt and
    # serialization retry consume the same immutable collection bounds.
    normal_cap = int(policy.normal_max_tokens)
    serialization_budget = max(0, int(policy.serialization_retries))
    if "no_serialization" in ladder_modes:
        # O1: no dedicated serialization rung. Contract rejections spend every
        # remaining call on ordinary preserving corrections; because the
        # clean-slate escape is armed only from inside the serialization
        # sub-path, it is unreachable in this arm.
        serialization_budget = 0
    # O5 compares each revision's declared identities against the previous one;
    # O7 accumulates every blocking diagnostic this drive has been shown.
    ladder_previous_identities: set[str] | None = None
    ladder_diagnostics: dict[str, str] = {}

    def ladder_suffix(
        raw_text: str,
        rejection_text: str,
        *,
        diagnostic: dict | None = None,
        commit_out: dict | None = None,
    ) -> str:
        """Extra text for the next correction: O5 dropped content + O7 history."""
        nonlocal ladder_previous_identities
        parts: list[str] = []
        if "dropped_gate" in ladder_modes:
            current = _raw_declared_identities(raw_text)
            if current is not None:
                if ladder_previous_identities is not None:
                    lost = sorted(
                        _identity_name(item)
                        for item in ladder_previous_identities - current
                        # A diagnostic that already names the item owns its fix.
                        if _identity_name(item) not in rejection_text
                    )
                    if lost:
                        parts.append(
                            "\nREGRESSION FIX: the previous revision declared "
                            + ", ".join(repr(name) for name in lost)
                            + " and this revision dropped it. Restore every one "
                            "unless a diagnostic above asks for its removal."
                        )
                ladder_previous_identities = current
        if "full_feedback" in ladder_modes:
            # Every member row, whichever shape it was written in: the aggregate carries them in
            # `findings` now and in `evidence` in older artifacts, and this arm's whole point is
            # re-sending every blocking defect the stage has reported.
            for entry in _diagnostic_member_rows(diagnostic if isinstance(diagnostic, dict) else None):
                ladder_diagnostics[str(entry["code"])] = str(entry.get("message") or "")[:280]
            for error in (commit_out or {}).get("errors") or []:
                label = " ".join(str(error).split())[:60]
                ladder_diagnostics.setdefault(f"commit:{label}", str(error)[:280])
            if ladder_diagnostics:
                parts.append(
                    "\nALL BLOCKING DEFECTS THIS STAGE HAS REPORTED (fix every one; "
                    "do not trade one for another):\n"
                    + "\n".join(
                        f"- {code}: {message}" for code, message in ladder_diagnostics.items()
                    )
                )
        return "".join(parts)

    def ladder_identities(raw_text: str, candidate: dict | None = None) -> list[str]:
        """The rung's declared identities — what the O5 arm is measured on.

        Recorded on the correction event so an operator can diff consecutive
        rungs (which declared net or port binding a revision lost) without the
        raw reply ever leaving the process.
        """
        if isinstance(candidate, dict):
            return sorted(_declared_identities(candidate))
        return sorted(_raw_declared_identities(raw_text) or [])

    temperature = _design_temperature(active_client)
    reasoning = policy.normal_reasoning
    reasoning_guard = policy.reasoning_guard
    escape_temperature = float(
        getattr(getattr(active_client, "s", None), "serialization_escape_temperature", 0.4)
    )
    loop_retries = 0
    prior_rejection_signature = None
    clean_slate_next = False
    # KC-VKUT5H A3: the pristine escape may be armed exactly once. ``spent``
    # is set when the escape is armed (so the clean-slate response itself is
    # classified through the post-escape rules), and ``armed`` remembers the
    # signature that triggered it — a clean-slate response repeating that
    # signature is no progress and stays terminal, while a different one may
    # continue with ordinary preserving corrections (never a second escape).
    clean_slate_spent = False
    design_repair_rounds = 0
    clean_slate_armed_signature: tuple | None = None
    serialization_calls = 0
    attempts = 0
    # Blocking defect classes this drive's drafts were rejected for (plan §6).
    defect_codes: list[str] = []
    reader_contract_clean = None
    contract_rejections = 0
    rounds = None
    tool_calls_ct = None
    expanded_component_count = 0
    emitted_collection_count = 0
    provider_call_budget = max_retries + 1
    provider_ok = False
    schema_ok = False
    semantic_repair_attempted = False
    semantic_repair_adopted = False
    semantic_repair_rounds = 0
    adopted_repair_facts: ProviderFacts | None = None
    semantic_mode = getattr(getattr(active_client, "s", None), "stage_semantics", "observe")
    current_facts = None
    current_call_mode = "normal"
    current_attempt_number = 0
    fallback_reason = None


    def emit_candidate_decoded(
        decoded: AttemptOutcome,
        *,
        provider_attempt: int,
        serialization_recovery: bool,
        clean_slate: bool,
    ) -> None:
        if not progress or decoded.kind not in {"candidate", "questions"}:
            return
        progress(
            {
                "kind": "candidate_decoded",
                "stage": stage,
                "attempt": provider_attempt,
                "serialization_recovery": serialization_recovery,
                "clean_slate": clean_slate,
                "expanded_component_count": int(decoded.payload["expanded_component_count"]),
                "unknown_sheet_references": [],
            }
        )

    def record_terminal_semantic_diagnostic(
        rows: list[models.StageDiagnostic], *, number: int, mode: str, facts: ProviderFacts
    ) -> dict | None:
        failure = _terminal_usb_failure(stage, *(d.model_dump(exclude_none=True) for d in rows))
        if failure:
            codes = [d.code for d in rows]
            defect_codes.extend(codes)
            _record_attempt_facts(
                active_client, run_id=run_id, stage=stage, attempt=number, call_mode=mode,
                outcome="contract_rejected", facts=facts, diagnostic_codes=codes,
            )
        return failure

    for attempt in range(max_retries + 1 + _MAX_DESIGN_CONTRACT_REPAIR_ROUNDS):
        if attempts >= provider_call_budget:
            break
        ctx = {
            **(meta_ctx or {}),
            "stage": stage,
            "attempt": attempt,
            "call_mode": "clean_slate" if clean_slate_next else "normal",
        }
        tool_calls_ct = None
        raw = ""
        finish = None
        had_content = False
        loop_detected = False
        collection_limit = None
        loop_abort_reason = None
        was_clean_slate = clean_slate_next
        clean_slate_next = False
        call_messages = messages
        call_response_format = response_format
        transport_terminal = False
        corrective = bool(attempt > 0 and messages is not base_messages)
        while True:
            if attempts >= provider_call_budget:
                transport_terminal = True
                break
            attempts += 1  # a call IS attempted even when it raises below
            current_attempt_number = attempts
            ctx["attempt"] = current_attempt_number
            ctx["draft_purpose"] = ("corrective" if corrective or was_clean_slate else
                                    "fallback" if fallback_reason else "normal")
            try:
                facts = call_stage_provider(
                    active_client,
                    prepared,
                    messages=call_messages,
                    response_format=call_response_format,
                    max_tokens=(
                        int(policy.serialization_max_tokens) if was_clean_slate else normal_cap
                    ),
                    temperature=temperature,
                    reasoning=reasoning,
                    reasoning_guard=reasoning_guard,
                    progress=progress,
                    meta_ctx=ctx,
                )
                raw = facts.raw
                finish = facts.finish
                rounds = facts.rounds
                tool_calls_ct = facts.tool_calls
                had_content = facts.had_content
                loop_detected = facts.loop_detected
                collection_limit = facts.collection_limit
                loop_abort_reason = facts.loop_abort_reason
                emitted_collection_count = max(
                    emitted_collection_count,
                    max(facts.collection_counts.values(), default=0),
                )
                total_cost += facts.cost_usd
                provider_ok = True
                current_facts = facts
                current_call_mode = "clean_slate" if was_clean_slate else "normal"
                break
            except (*_TRANSPORT_FAILURE_EXC, *_PROVIDER_FAILURE_EXC) as exc:
                failure = classify_provider_exception(exc)
                kind = failure["failure_kind"]
                last = {
                    **failure,
                    "error": _FAILURE_KIND_ERROR[kind],
                    "reply_head": "",
                    "rounds": rounds,
                    "tool_calls": tool_calls_ct,
                    "provider_ok": provider_ok,
                    "schema_ok": schema_ok,
                    **({}),
                }
                _observe_attempt(
                    attempt_observer,
                    client=active_client,
                    stage=stage,
                    provider_attempt=attempts,
                    call_mode="clean_slate" if was_clean_slate else "normal",
                    outcome=kind,
                    clean_slate_used=was_clean_slate,
                    provider_fallback=bool(fallback_reason),
                )
                _record_attempt_facts(
                    active_client,
                    run_id=run_id,
                    stage=stage,
                    attempt=attempts,
                    call_mode="clean_slate" if was_clean_slate else "normal",
                    outcome=kind,
                    error_facts={k: v for k, v in failure.items() if k != "failure_kind"},
                    fallback_reason=fallback_reason,
                )
                fallback_trigger = kind if kind == "provider_rate_limited" else None
                if (
                    _client_model(active_client) == DESIGN_PROFILES["luna"]["model"]
                    and failure.get("stream_error_code") == 400
                    and failure.get("error_code") == "unsupported_reasoning"
                ):
                    fallback_trigger = "unsupported_reasoning"
                fallback_profile = getattr(
                    getattr(active_client, "s", None),
                    "provider_fallback_profile",
                    "",
                )
                switch_profile = getattr(active_client, "with_design_profile", None)
                can_fallback = (
                    fallback_trigger is not None
                    and fallback_reason is None
                    and attempts < provider_call_budget
                    and fallback_profile
                    and fallback_profile
                    != getattr(getattr(active_client, "s", None), "design_profile", None)
                    and callable(switch_profile)
                )
                if not can_fallback:
                    transport_terminal = True
                    break
                prior_model = _client_model(active_client)
                prior_profile = getattr(getattr(active_client, "s", None), "design_profile", None)
                prior_providers = list(
                    getattr(getattr(active_client, "s", None), "provider_order", ())
                )
                active_client = switch_profile(fallback_profile)
                fallback_reason = fallback_trigger
                if progress:
                    progress(
                        {
                            "kind": "retry",
                            "stage": stage,
                            "errors": [last["error"]],
                            "failure_kind": kind,
                            "model": prior_model,
                        }
                    )
                    progress(
                        {
                            "kind": "provider_fallback",
                            "stage": stage,
                            "from": prior_model,
                            "to": _client_model(active_client),
                            "from_profile": prior_profile,
                            "to_profile": fallback_profile,
                            "from_providers": prior_providers,
                            "to_providers": list(
                                getattr(
                                    getattr(active_client, "s", None),
                                    "provider_order",
                                    (),
                                )
                            ),
                            "attempt": attempts + 1,
                            "reason": fallback_reason,
                        }
                    )
        if transport_terminal:
            break

        # Reasoning recovery: the in-stream loop detector aborted, the client
        # reported finish_reason="reasoning_loop", OR an empty length completion
        # (reasoning/output exhaustion with no answer text — that is NOT a
        # truncated JSON answer and must never be labeled invalid_json). Retry
        # once with reasoning disabled + a higher temperature to escape the
        # deterministic cycle, then fail honestly as reasoning_loop.
        if loop_detected or finish == "reasoning_loop" or (finish == "length" and not had_content):
            last = {
                "error": "reasoning_loop",
                "failure_kind": "reasoning_loop",
                "reply_head": (raw or "")[:200],
                "rounds": rounds,
                "tool_calls": tool_calls_ct,
                "loop_abort_reason": loop_abort_reason,
            }
            _observe_attempt(
                attempt_observer,
                client=active_client,
                stage=stage,
                provider_attempt=attempts,
                call_mode="clean_slate" if was_clean_slate else "normal",
                outcome="reasoning_loop",
                facts=facts,
                clean_slate_used=was_clean_slate,
                provider_fallback=bool(fallback_reason),
            )
            _record_attempt_facts(
                active_client,
                run_id=run_id,
                stage=stage,
                attempt=attempts,
                call_mode="clean_slate" if was_clean_slate else "normal",
                outcome="reasoning_loop",
                facts=facts,
                fallback_reason=fallback_reason,
            )
            reasoning_was_enabled = not (
                isinstance(reasoning, dict) and reasoning.get("enabled") is False
            )
            if (
                not reasoning_was_enabled
                or loop_retries >= _MAX_LOOP_RETRIES
                or attempts >= provider_call_budget
            ):
                break
            if progress:
                progress(
                    {
                        "kind": "retry",
                        "stage": stage,
                        "errors": [
                            "reasoning loop detected"
                            + (f" ({loop_abort_reason})" if loop_abort_reason else "")
                            + " — retrying once with reasoning disabled"
                        ],
                        "call_mode": current_call_mode,
                        "model": _client_model(active_client),
                    }
                )
            loop_retries += 1
            reasoning = {"enabled": False}
            temperature = max(temperature + 0.4, 0.4)
            messages = _lean_retry(None, _REASONING_LOOP_RETRY_MSG)
            continue

        outcome = decode_intent(facts)
        if facts.draft_ordinal == 1 and facts.finish not in {"reasoning_loop", "collection_limit"}:
            reader_contract_clean = outcome.kind in {"candidate", "questions"}
        emit_candidate_decoded(
            outcome,
            provider_attempt=current_attempt_number,
            serialization_recovery=False,
            clean_slate=was_clean_slate,
        )
        schema_error = outcome.payload.get("failure_kind") in _SCHEMA_REJECTION_KINDS
        schema_error_detail = outcome.payload.get("schema_error")
        kind = outcome.payload.get("failure_kind")
        terminal_usb = _terminal_usb_failure(stage, outcome.payload.get("diagnostic"))
        if outcome.kind in {"candidate", "questions"}:
            obj = outcome.payload["candidate"]
            expanded_component_count = outcome.payload["expanded_component_count"]
            schema_ok = True
        if outcome.kind == "questions":
            _record_attempt_facts(
                active_client,
                run_id=run_id,
                stage=stage,
                attempt=current_attempt_number,
                call_mode="clean_slate" if was_clean_slate else "normal",
                outcome="question",
                facts=facts,
            )
        if outcome.kind == "recoverable_failure":
            _observe_attempt(
                attempt_observer,
                client=active_client,
                stage=stage,
                provider_attempt=current_attempt_number,
                call_mode="clean_slate" if was_clean_slate else "normal",
                outcome=kind or "invalid_schema",
                facts=facts,
                clean_slate_used=was_clean_slate,
                provider_fallback=bool(fallback_reason),
            )
        if schema_error or kind in {"collection_limit", "truncated_json", "invalid_json"}:
            last = {
                "failure_kind": kind,
                "reply_head": (raw or "")[:200],
                "rounds": rounds,
                "tool_calls": tool_calls_ct,
                "error": _FAILURE_KIND_ERROR.get(kind, kind),
                "schema_error": schema_error_detail,
                "diagnostic": outcome.payload.get("diagnostic"),
                "collection_limit": collection_limit,
            }
            rejection_codes = _diagnostic_codes(last.get("diagnostic"))
            defect_codes.extend(rejection_codes)
            if rejection_codes and kind == "contract_rejected":
                contract_rejections += 1
            _record_attempt_facts(
                active_client,
                run_id=run_id,
                stage=stage,
                attempt=current_attempt_number,
                call_mode="clean_slate" if was_clean_slate else "normal",
                outcome=kind,
                facts=facts,
                schema_error=_redacted_schema_error(schema_error_detail),
                diagnostic_codes=rejection_codes,
            )
            if terminal_usb:
                last.update(terminal_usb)
                break
            if progress:
                progress(
                    {
                        "kind": "retry",
                        "stage": stage,
                        "errors": [last["error"]],
                        "failure_kind": kind,
                        # Which rung of the correction ladder this attempt took:
                        # normal | clean_slate | serialization. A reader needs it
                        # because a rejected clean-slate escape is terminal by
                        # policy, whatever the nominal budget still allows.
                        "call_mode": current_call_mode,
                        "schema_error": _redacted_schema_error(schema_error_detail),
                        "diagnostic": outcome.payload.get("diagnostic"),
                        **({"collection_limit": collection_limit}
                           if isinstance(collection_limit, dict) else {}),
                        "declared_identities": ladder_identities(raw),
                        "model": _client_model(active_client),
                    }
                )
            if was_clean_slate:
                # O3: like the commit path, a rejected clean-slate is terminal
                # only when the rejection identity is unchanged. A different
                # defect set is progress and earns ordinary preserving
                # corrections (never a second escape: clean_slate_spent stays).
                # A rejection with no identity to compare (a parse failure)
                # keeps the stock terminal behaviour.
                #
                # A design-contract refusal earns the same treatment by default, without the
                # ladder flag: it is a design defect with an itemized fix, and a single rewrite
                # fixes one defect while breaking another (four live architecture drafts). Two
                # such rounds, then the stock terminal behaviour returns.
                rejection_identity = _schema_rejection_signature(kind, last.get("diagnostic"))
                earned_by_ladder = "signature" in ladder_modes
                earned_by_design = (
                    not earned_by_ladder
                    and kind == "contract_rejected"
                    and rejection_identity is not None
                    and design_repair_rounds < _MAX_DESIGN_CONTRACT_REPAIR_ROUNDS
                )
                if (
                    not (earned_by_ladder or earned_by_design)
                    or clean_slate_armed_signature is None
                    or rejection_identity is None
                    or rejection_identity == clean_slate_armed_signature
                ):
                    break
                if earned_by_design:
                    # Each granted round sanctions its own call: the budget carries them, so no
                    # other lane's ceiling moves (an unchanged defect set still stops at stock).
                    design_repair_rounds += 1
                    clean_slate_armed_signature = rejection_identity
                    provider_call_budget += 1
            elif (
                clean_slate_spent
                and kind == "contract_rejected"
                and "signature" not in ladder_modes
            ):
                # The escape is spent, so a later design-contract refusal is judged on its own
                # identity: a changed defect set earns the second round (and its call), while an
                # unchanged one stays terminal exactly as before.
                rejection_identity = _schema_rejection_signature(kind, last.get("diagnostic"))
                if (
                    rejection_identity is None
                    or rejection_identity == clean_slate_armed_signature
                    or design_repair_rounds >= _MAX_DESIGN_CONTRACT_REPAIR_ROUNDS
                ):
                    break
                design_repair_rounds += 1
                clean_slate_armed_signature = rejection_identity
                provider_call_budget += 1
            if attempts >= provider_call_budget:
                break
            if serialization_calls >= serialization_budget:
                messages = _lean_retry(
                    raw if schema_error else None,
                    _stage_recovery_message(
                        kind,
                        raw or "",
                        _collection_bounds_sentence(policy.collection_bounds),
                        schema_error=schema_error_detail,
                        diagnostic=last.get("diagnostic"),
                        collection_limit=collection_limit,
                    )
                    + ladder_suffix(
                        raw,
                        _rejection_text(last.get("schema_error"), last.get("diagnostic")),
                        diagnostic=last.get("diagnostic"),
                    ),
                )
                reasoning = {"enabled": False}
                temperature = max(escape_temperature, 0.0)
                continue
            # Use at most one dedicated plain, tool-free serialization call.
            # Any remaining bounded attempts may still correct its failure.
            serialization_calls += 1
            attempts += 1  # the serialization completion is a provider call too
            current_attempt_number = attempts
            sctx = {**ctx, "attempt": current_attempt_number, "serialization": True, "call_mode": "serialization"}
            smessages = list(call_messages)
            bounds_sentence = _collection_bounds_sentence(policy.collection_bounds)
            retry_message = _stage_recovery_message(
                kind,
                raw or "",
                bounds_sentence,
                schema_error=schema_error_detail,
                diagnostic=last.get("diagnostic"),
                collection_limit=collection_limit,
            ) + ladder_suffix(
                raw,
                _rejection_text(last.get("schema_error"), last.get("diagnostic")),
                diagnostic=last.get("diagnostic"),
            )
            if schema_error and raw:
                smessages.append({"role": "assistant", "content": raw})
            smessages.append({"role": "user", "content": retry_message})

            if progress:
                progress(
                    {
                        "kind": "serialization_recovery",
                        "stage": stage,
                        "failure_kind": kind,
                        **({"collection_limit": collection_limit}
                           if isinstance(collection_limit, dict) else {}),
                    }
                )
            try:
                sfacts = run_serialization_recovery(
                    active_client,
                    prepared,
                    messages=smessages,
                    response_format=call_response_format,
                    temperature=max(escape_temperature, 0.0),
                    reasoning_guard=reasoning_guard,
                    progress=progress,
                    meta_ctx=sctx,
                )
                total_cost += sfacts.cost_usd
            except (*_TRANSPORT_FAILURE_EXC, *_PROVIDER_FAILURE_EXC) as exc:
                failure = classify_provider_exception(exc)
                skind = failure["failure_kind"]
                last = {
                    **failure,
                    "error": _FAILURE_KIND_ERROR[skind],
                    "reply_head": "",
                    "rounds": rounds,
                    "tool_calls": tool_calls_ct,
                    "provider_ok": provider_ok,
                    **({}),
                    "schema_ok": schema_ok,
                }
                _observe_attempt(
                    attempt_observer,
                    client=active_client,
                    stage=stage,
                    provider_attempt=attempts,
                    call_mode="serialization",
                    outcome=skind,
                    clean_slate_used=was_clean_slate,
                    provider_fallback=bool(fallback_reason),
                )
                _record_attempt_facts(
                    active_client,
                    run_id=run_id,
                    stage=stage,
                    attempt=attempts,
                    call_mode="serialization",
                    outcome=skind,
                    error_facts={k: v for k, v in failure.items() if k != "failure_kind"},
                )
                break
            sraw = sfacts.raw
            scollection_limit = sfacts.collection_limit
            serialization_outcome = decode_intent(sfacts)
            emit_candidate_decoded(
                serialization_outcome,
                provider_attempt=current_attempt_number,
                serialization_recovery=True,
                clean_slate=was_clean_slate,
            )
            schema_error = (
                serialization_outcome.payload.get("failure_kind") in _SCHEMA_REJECTION_KINDS
            )
            schema_error_detail = serialization_outcome.payload.get("schema_error")
            skind = serialization_outcome.payload.get("failure_kind")
            if serialization_outcome.kind in {"candidate", "questions"}:
                obj = serialization_outcome.payload["candidate"]
                expanded_component_count = serialization_outcome.payload["expanded_component_count"]
                schema_ok = True
            if serialization_outcome.kind != "candidate":
                _record_attempt_facts(
                    active_client,
                    run_id=run_id,
                    stage=stage,
                    attempt=current_attempt_number,
                    call_mode="serialization",
                    outcome=(
                        "question"
                        if serialization_outcome.kind == "questions"
                        else skind or "invalid_schema"
                    ),
                    facts=sfacts,
                    schema_error=_redacted_schema_error(schema_error_detail),
                    diagnostic_codes=_diagnostic_codes(serialization_outcome.payload.get("diagnostic")),
                )
                _observe_attempt(
                    attempt_observer,
                    client=active_client,
                    stage=stage,
                    provider_attempt=current_attempt_number,
                    call_mode="serialization",
                    outcome=(
                        "question"
                        if serialization_outcome.kind == "questions"
                        else skind or "invalid_schema"
                    ),
                    facts=sfacts,
                    candidate=(
                        serialization_outcome.payload.get("candidate")
                        if serialization_outcome.kind == "questions"
                        else None
                    ),
                    clean_slate_used=was_clean_slate,
                    provider_fallback=bool(fallback_reason),
                )
            if schema_error or skind in {
                "collection_limit",
                "reasoning_loop",
                "truncated_json",
                "invalid_json",
            }:
                last = {
                    "failure_kind": skind,
                    "error": _FAILURE_KIND_ERROR.get(skind, skind),
                    "reply_head": (sraw or "")[:200],
                    "rounds": rounds,
                    "tool_calls": tool_calls_ct,
                    "collection_limit": scollection_limit,
                    "schema_error": schema_error_detail,
                    "diagnostic": serialization_outcome.payload.get("diagnostic"),
                }
                if terminal_usb := _terminal_usb_failure(stage, last["diagnostic"]):
                    last.update(terminal_usb)
                    break
                if attempts >= provider_call_budget or clean_slate_spent:
                    break
                clean_slate_spent = True
                clean_slate_next = True
                clean_slate_armed_signature = _schema_rejection_signature(
                    skind, last.get("diagnostic")
                )
                # O4: the escape stays a single bounded call, but a preserving
                # one — the candidate that was already closest to committing
                # travels with it instead of a from-scratch slot.
                preserve = "preserving" in ladder_modes
                messages = _lean_retry(
                    (sraw or None) if preserve else None,
                    _stage_recovery_message(
                        skind,
                        sraw if preserve else "",
                        _collection_bounds_sentence(policy.collection_bounds),
                        schema_error=schema_error_detail,
                        diagnostic=last.get("diagnostic"),
                        collection_limit=scollection_limit,
                    )
                    + (
                        " Preserve every already-valid requirement and source fact; "
                        "change only the reported defect and emit one "
                        "complete compact JSON object."
                        if preserve
                        else " Start from the binding state; emit one fresh compact JSON object."
                    )
                    + ladder_suffix(
                        sraw,
                        _rejection_text(last.get("schema_error"), last.get("diagnostic")),
                        diagnostic=last.get("diagnostic"),
                    ),
                )
                reasoning = {"enabled": False}
                temperature = max(escape_temperature, 0.0)
                continue
            # Parseable serialization output: the commit path owns it from here.
            # A commit rejection may still use remaining commit-correction
            # attempts at the normal stage/tool policy.
            raw = sraw
            current_facts = sfacts
            current_call_mode = "serialization"
            outcome = serialization_outcome

        # Questions may accompany a typed draft, but that draft never commits.
        # Only ordinary questions are eligible for the bounded retry.
        if outcome.kind == "questions":
            qs = obj["questions"]
            if current_call_mode != "serialization":
                _observe_attempt(
                    attempt_observer,
                    client=active_client,
                    stage=stage,
                    provider_attempt=current_attempt_number,
                    call_mode=current_call_mode,
                    outcome="question",
                    facts=current_facts,
                    candidate=obj,
                    clean_slate_used=was_clean_slate,
                    provider_fallback=bool(fallback_reason),
                )
            if _questions_need_input(
                qs,
                stage,
                auto_default=auto_default,
                answers=answers,
                instruction=instruction,
                auto_default_questions=auto_default_questions,
            ):
                return park_for_questions(obj, raw, include_debug=review_before_commit)
            messages = _lean_retry(
                json.dumps(obj) if "goal" in obj else None,
                "Selected preferences (not user requirements or consent): "
                + json.dumps(defaults, ensure_ascii=False)
                + ". Do not ask more ordinary questions. Preserve stated requirements from the "
                "brief and the previous interpretation. Keep unspecified electrical and "
                "physical facts unknown rather than inferring values or parts. Still flag "
                "missing material user constraints. Output only the intent JSON now.",
            )
            continue

        obj = _bind_intent_evidence(obj, brief)
        original_obj = obj
        diagnostics = _diagnose_stage_locally(
            progress, stage, brief=brief, upstream_state=semantic_state, candidate=obj
        )
        if terminal_usb := record_terminal_semantic_diagnostic(
            diagnostics, number=current_attempt_number, mode=current_call_mode, facts=current_facts,
        ):
            last = terminal_usb
            break
        provider_diagnostic_codes = [diagnostic.code for diagnostic in diagnostics]
        defect_codes.extend(provider_diagnostic_codes)
        if progress:
            for diagnostic in diagnostics:
                progress(
                    {
                        "kind": "stage_diagnostic",
                        "stage": stage,
                        "attempt": current_attempt_number,
                        **diagnostic.model_dump(exclude_none=True),
                    }
                )
        severe = [d for d in diagnostics if d.severity in {"repair_required", "fab_gate"}]
        # A part the brief names by its own order code that cannot be bought today is the owner's
        # decision, not the pipeline's (owner's rule, 2026-09-26): a person watching is asked
        # whether to build with it anyway or change it; an unattended run keeps it and records the
        # shortfall. Either way the part is never an offender -- §9.26 keeps the board buildable.
        # Interactive and legacy callers may clarify missing external current;
        # explicit automatic policy instead proceeds to bounded semantic repair.
        repair_source_raw = raw
        original_attempt_number = current_attempt_number
        original_attempt_recorded = False
        if (severe and semantic_mode in {"repair", "enforce"}
                and semantic_repair_rounds < _MAX_SEMANTIC_REPAIR_ROUNDS
                and attempts < provider_call_budget):
            _record_attempt_facts(
                active_client, run_id=run_id, stage=stage,
                attempt=current_attempt_number, call_mode=current_call_mode,
                outcome="candidate", facts=current_facts,
                diagnostic_codes=[d.code for d in diagnostics],
            )
            original_attempt_recorded = True
        while (
            severe
            and semantic_mode in {"repair", "enforce"}
            and semantic_repair_rounds < _MAX_SEMANTIC_REPAIR_ROUNDS
            and attempts < provider_call_budget
        ):
            semantic_repair_attempted = True
            semantic_repair_rounds += 1
            attempts += 1
            repair_attempt_number = attempts
            repair_message = _semantic_repair_message(severe)
            repair_messages = _lean_retry(repair_source_raw, repair_message)
            try:
                repair_facts = run_serialization_recovery(
                    active_client,
                    prepared,
                    messages=repair_messages,
                    response_format=response_format,
                    temperature=max(escape_temperature, 0.0),
                    reasoning_guard=reasoning_guard,
                    progress=progress,
                    meta_ctx={
                        **(meta_ctx or {}),
                        "stage": stage,
                        "attempt": attempts,
                        "call_mode": "semantic_repair",
                        "semantic_repair": True,
                    },
                )
                total_cost += repair_facts.cost_usd
                repair_outcome = decode_intent(repair_facts)
                if repair_outcome.kind == "candidate":
                    repaired = _bind_intent_evidence(repair_outcome.payload["candidate"], brief)
                    repaired_diagnostics = _diagnose_stage_locally(
                        progress, stage, brief=brief, upstream_state=semantic_state, candidate=repaired
                    )
                    if terminal_usb := record_terminal_semantic_diagnostic(
                        repaired_diagnostics, number=repair_attempt_number, mode="semantic_repair",
                        facts=repair_facts,
                    ):
                        break
                    repaired_severe = [
                        d
                        for d in repaired_diagnostics
                        if d.severity in {"repair_required", "fab_gate"}
                    ]
                    if (_semantic_defect_score(repaired_severe) >= _semantic_defect_score(severe)):
                        _record_attempt_facts(
                            active_client, run_id=run_id, stage=stage,
                            attempt=repair_attempt_number, call_mode="semantic_repair",
                            outcome="candidate", facts=repair_facts,
                            diagnostic_codes=[d.code for d in repaired_diagnostics],
                        )
                        break
                    obj = repaired
                    diagnostics = repaired_diagnostics
                    severe = repaired_severe
                    semantic_repair_adopted = True
                    adopted_repair_facts = repair_facts
                    repair_source_raw = repair_facts.raw
                    # The adopted candidate is THIS call's, not the first attempt's. The
                    # review row and the candidate_review event below read the current_*
                    # context, and leaving it stale attributed the reviewed candidate to the
                    # superseded call (debug walkthrough 2026-09-24, seed 37: attempts=2 but
                    # candidate_review attempt=1 and a review row carrying call 1's facts).
                    current_attempt_number = repair_attempt_number
                    current_facts = repair_facts
                    current_call_mode = "semantic_repair"
                    continue

                if repair_outcome.kind == "questions":
                    repair_draft = repair_outcome.payload["candidate"]
                    if _questions_need_input(
                        repair_draft["questions"],
                        stage,
                        auto_default=auto_default,
                        answers=answers,
                        instruction=instruction,
                        auto_default_questions=auto_default_questions,
                    ):
                        _record_attempt_facts(
                            active_client, run_id=run_id, stage=stage, attempt=repair_attempt_number,
                            call_mode="semantic_repair", outcome="question", facts=repair_facts,
                        )
                        return park_for_questions(repair_draft, repair_facts.raw, include_debug=True)

                repair_kind = repair_outcome.payload.get("failure_kind") or repair_outcome.kind
                _record_attempt_facts(
                    active_client,
                    run_id=run_id,
                    stage=stage,
                    attempt=repair_attempt_number,
                    call_mode="semantic_repair",
                    outcome=repair_kind,
                    facts=repair_facts,
                    schema_error=_redacted_schema_error(repair_outcome.payload.get("schema_error")),
                    diagnostic_codes=_diagnostic_codes(repair_outcome.payload.get("diagnostic")),
                )
                if terminal_usb := _terminal_usb_failure(
                    stage, repair_outcome.payload.get("diagnostic")
                ):
                    terminal_usb["schema_error"] = repair_outcome.payload.get("schema_error")
                    break
                break
            except (*_TRANSPORT_FAILURE_EXC, *_PROVIDER_FAILURE_EXC) as exc:
                failure = classify_provider_exception(exc)
                _record_attempt_facts(
                    active_client,
                    run_id=run_id,
                    stage=stage,
                    attempt=attempts,
                    call_mode="semantic_repair",
                    outcome=failure["failure_kind"],
                    diagnostic_codes=[d.code for d in diagnostics],
                    error_facts={k: v for k, v in failure.items() if k != "failure_kind"},
                )
                break

        if terminal_usb:
            last = terminal_usb
            break
        if transport_terminal:
            break

        diagnostic_rows = [d.model_dump(exclude_none=True) for d in diagnostics]
        if review_before_commit:
            if not original_attempt_recorded or current_attempt_number != original_attempt_number:
                _record_attempt_facts(
                    active_client, run_id=run_id, stage=stage,
                    attempt=current_attempt_number, call_mode=current_call_mode,
                    outcome="candidate_review", facts=current_facts,
                    diagnostic_codes=provider_diagnostic_codes,
                )
            fab_safe = not any(d.severity == "fab_gate" for d in diagnostics)
            wall_s = round(time.monotonic() - t0, 3)
            cpu_s = round(_child_cpu_s() - cpu0, 3)
            if progress:
                for diagnostic in diagnostic_rows:
                    progress({"kind": "stage_diagnostic", "stage": stage, **diagnostic})
                progress(
                    {
                        "kind": "candidate_review",
                        "stage": stage,
                        "attempt": current_attempt_number,
                    }
                )
            return {
                "stage": stage,
                "needs_review": True,
                "commit_ok": False,
                "slot": obj,
                "diagnostics": diagnostic_rows,
                "cost_usd": total_cost,
                "attempts": attempts,
                "rounds": rounds,
                "tool_calls": tool_calls_ct,
                "wall_s": wall_s,
                "cpu_s": cpu_s,
                "provider_ok": provider_ok,
                "reader_contract_clean": reader_contract_clean,
                **({}),
                "schema_ok": schema_ok,
                "semantic_clean": not diagnostics,
                "repair_required": bool(severe),
                "repair_attempted": semantic_repair_attempted,
                "repair_adopted": semantic_repair_adopted,
                "fab_safe": fab_safe,
                "debug_context": _debug_context(
                    adopted_repair_facts.raw if adopted_repair_facts is not None else raw
                ),
            }
        ok, out, obj = commit_candidate(prepared, obj, state_path, brief, workspace)
        commit_rows = [] if ok else _commit_rejection_diagnostics(out)
        terminal_usb = _terminal_usb_failure(stage, *commit_rows)
        if (
            not ok and out.get('failure_kind') != 'commit_process_failed' and semantic_repair_adopted and (terminal_usb is None)
        ):
            semantic_repair_adopted = False
            obj = original_obj
            diagnostics = _diagnose_stage_locally(
                progress, stage, brief=brief, upstream_state=semantic_state, candidate=obj
            )
            severe = [d for d in diagnostics if d.severity in {"repair_required", "fab_gate"}]
            diagnostic_rows = [d.model_dump(exclude_none=True) for d in diagnostics]
            ok, out, obj = commit_candidate(prepared, obj, state_path, brief, workspace)
            commit_rows = [] if ok else _commit_rejection_diagnostics(out)
            terminal_usb = _terminal_usb_failure(stage, *commit_rows)
        if not ok and out.get("failure_kind") == "commit_process_failed":
            if not original_attempt_recorded or current_attempt_number != original_attempt_number:
                _record_attempt_facts(
                    active_client, run_id=run_id, stage=stage,
                    attempt=current_attempt_number, call_mode=current_call_mode,
                    outcome="commit_process_failed", facts=current_facts,
                    commit_result=out, candidate_retained=True,
                    fallback_reason=fallback_reason,
                )
            last = {
                "failure_kind": "commit_process_failed",
                "error": (out.get("errors") or ["stage-commit process failed"])[0],
                "commit": out,
                "provider_ok": provider_ok,
                "schema_ok": schema_ok,
                "diagnostics": diagnostic_rows,
            }
            break
        if not original_attempt_recorded or current_attempt_number != original_attempt_number:
            _record_attempt_facts(
                active_client, run_id=run_id, stage=stage,
                attempt=current_attempt_number, call_mode=current_call_mode,
                outcome="candidate" if ok else "commit_rejected", facts=current_facts,
                diagnostic_codes=(
                    [*provider_diagnostic_codes, *_diagnostic_codes(terminal_usb["diagnostic"])]
                    if terminal_usb else provider_diagnostic_codes
                ),
                commit_result=out if not ok else None,
                candidate_retained=True,
                fallback_reason=fallback_reason,
            )
        if ok:
            _observe_attempt(
                attempt_observer,
                client=active_client,
                stage=stage,
                provider_attempt=current_attempt_number,
                call_mode=current_call_mode,
                outcome="committed",
                facts=current_facts,
                candidate=obj,
                commit_result=out,
                clean_slate_used=was_clean_slate,
                provider_fallback=bool(fallback_reason),
            )
            fab_safe = not any(d.severity == "fab_gate" for d in diagnostics)
            return finalize_stage(
                active_client,
                run_id=run_id,
                stage=stage,
                state_path=state_path,
                progress=progress,
                ok=True,
                t0=t0,
                cpu0=cpu0,
                cost_usd=total_cost,
                attempts=attempts,
                rounds=rounds,
                tool_calls=tool_calls_ct,
                emitted_collection_count=emitted_collection_count,
                expanded_component_count=expanded_component_count,
                defect_codes=tuple(defect_codes),
                contract_rejections=contract_rejections,
                whole_slot=True,
                reader_contract_clean=reader_contract_clean,
                semantic_repair_rounds=semantic_repair_rounds,
                outcome={
                    "commit": out,
                    "slot": obj,
                    "provider_ok": provider_ok,
                    "schema_ok": schema_ok,
                    "semantic_clean": not diagnostics,
                    "repair_required": bool(severe),
                    "fab_safe": fab_safe,
                    "repair_attempted": semantic_repair_attempted,
                    "repair_adopted": semantic_repair_adopted,
                    "diagnostics": diagnostic_rows,
                },
            )
        last = {
            "commit": out,
            "provider_ok": provider_ok,
            "schema_ok": schema_ok,
            "repair_attempted": semantic_repair_attempted,
            "repair_adopted": semantic_repair_adopted,
            **(terminal_usb or {}),
            "diagnostics": diagnostic_rows + commit_rows,
        }
        if progress and not terminal_usb:
            progress(
                {
                    "kind": "retry",
                    "stage": stage,
                    "errors": out.get("errors"),
                    "offenders": out.get("offenders"),
                    "call_mode": current_call_mode,
                    "declared_identities": ladder_identities(raw, obj),
                    "model": _client_model(active_client),
                }
            )
        signature = _commit_rejection_signature(out)
        _observe_attempt(
            attempt_observer,
            client=active_client,
            stage=stage,
            provider_attempt=current_attempt_number,
            call_mode=current_call_mode,
            outcome="commit_rejected",
            facts=current_facts,
            candidate=obj,
            commit_result=out,
            rejection_signature=signature,
            clean_slate_used=was_clean_slate,
            provider_fallback=bool(fallback_reason),
        )
        if terminal_usb or signature == prior_rejection_signature:
            break
        prior_rejection_signature = signature
        # Bounded continuation: a post-escape response with a NEW signature
        # (or a first-seen signature) gets the ordinary preserving correction
        # feedback; it cannot re-arm the escape (clean_slate_spent stays True).
        messages = _lean_retry(
            raw,
            _retry_feedback(out)
            + ladder_suffix(
                raw,
                _rejection_text(out.get("errors"), out.get("offenders")),
                commit_out=out,
            ),
        )

    # Terminal failure: a stage whose JSON parsed but every commit gate
    # rejected it classifies as commit_rejected (never mislabeled a parse
    # failure); every other terminal path already carries its failure_kind.
    if "failure_kind" not in last and last.get("commit") is not None:
        last["failure_kind"] = "commit_rejected"
    last.setdefault("provider_ok", provider_ok)
    last.setdefault("schema_ok", schema_ok)
    if review_before_commit:
        return {
            "stage": stage,
            "commit_ok": False,
            "cost_usd": total_cost,
            "attempts": attempts,
            "rounds": rounds,
            "tool_calls": tool_calls_ct,
            "wall_s": round(time.monotonic() - t0, 3),
            "cpu_s": round(_child_cpu_s() - cpu0, 3),
            **last,
            "debug_context": _debug_context(raw),
        }
    return finalize_stage(
        active_client,
        run_id=run_id,
        stage=stage,
        state_path=state_path,
        progress=progress,
        ok=False,
        t0=t0,
        cpu0=cpu0,
        cost_usd=total_cost,
        attempts=attempts,
        rounds=rounds,
        tool_calls=tool_calls_ct,
        emitted_collection_count=emitted_collection_count,
        expanded_component_count=expanded_component_count,
        defect_codes=tuple(defect_codes),
        contract_rejections=contract_rejections,
        whole_slot=True,
        reader_contract_clean=reader_contract_clean,
        semantic_repair_rounds=semantic_repair_rounds,
        outcome=last,
    )
