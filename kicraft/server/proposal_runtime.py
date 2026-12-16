"""Provider transport for compiler-owned proposals; no stage commits or retries."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from . import stage_runtime
from .client import classify_provider_exception
from .config import CollectionBound, StageResponsePolicy
from .spend_guard import BudgetExceeded, KillSwitchEngaged
from .stage_bom_tools import BOM_TOOLS, build_bom_executor
from .stage_contracts import (
    StageResponseContract,
    _extract_json,
    apply_collection_bounds,
    build_stage_response_contract,
)
from .stage_meter import StageMeter
from .stage_prompts import _format_core_defaults_block, build_system
from .stage_state_io import KICRAFT, run_design_cli
from .stage_work_units import StageWorkUnit


class ProposalFailure(ValueError):
    """A terminal proposal failure, distinct from a compiler validation error."""

    def __init__(self, failure_kind: str, message: str | None = None):
        super().__init__(message or stage_runtime._FAILURE_KIND_ERROR.get(failure_kind, failure_kind))
        self.failure_kind = failure_kind


@dataclass
class _Scope:
    attempts: int = 0
    proposals: set[bytes] = field(default_factory=set)


@dataclass
class _Stage:
    meter: StageMeter
    started: float = field(default_factory=time.monotonic)
    cpu_started: float = field(default_factory=stage_runtime._child_cpu_s)
    attempts: int = 0
    scopes: dict[tuple[str, str | None], _Scope] = field(default_factory=dict)
    unit_indices: dict[str, int] = field(default_factory=dict)
    rounds: int = 0
    tool_calls: int = 0
    finished: tuple[float, float] | None = None

    def elapsed(self) -> tuple[float, float]:
        if self.finished is not None:
            return self.finished
        return (
            round(time.monotonic() - self.started, 3),
            round(stage_runtime._child_cpu_s() - self.cpu_started, 3),
        )


def _unit_policy(
    policy: StageResponsePolicy, unit: StageWorkUnit, unit_count: int,
) -> StageResponsePolicy:
    if unit.stage == "wiring":
        return replace(policy, collection_bounds=(CollectionBound(
            field="pins", total=max(1, len(unit.expected_pins)),
        ),))
    bounds = []
    for bound in policy.collection_bounds:
        total = max(1, bound.total // unit_count)
        bounds.append(replace(
            bound, total=total,
            per_group=min(total, bound.per_group) if bound.per_group is not None else None,
        ))
    # The existing stage runtime caps each BOM fragment at 2K output tokens.
    return replace(policy, normal_max_tokens=min(policy.normal_max_tokens, 2048),
                   collection_bounds=tuple(bounds))


class ProposalRuntime:
    """Use the existing stage provider and meter for independent scoped calls.

    The compiler supplies a typed contract or a planned BOM/wiring unit, owns
    validation and correction decisions, and reports the terminal stage outcome.
    """

    def __init__(
        self, client_factory: Callable, root, brief: str, *, progress, run_id,
        max_tokens: int, max_retries: int, attempt_observer, core_defaults,
    ):
        self._client_factory = client_factory
        self._root = Path(root)
        self._brief = brief
        self._progress = progress
        self._run_id = run_id
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._observer = attempt_observer
        self._core_defaults = core_defaults
        self._stages: dict[str, _Stage] = {}

    @cached_property
    def _client(self):
        return self._client_factory()

    @cached_property
    def _bom_executor(self):
        return build_bom_executor(self._root, run_design_cli, KICRAFT)

    @cached_property
    def _core_defaults_block(self) -> str | None:
        return _format_core_defaults_block(self._core_defaults)

    def _notify(self, stage: str, data: _Stage, row: dict) -> None:
        if self._progress is not None:
            self._progress({"stage": stage, "stage_drive_id": data.meter.stage_drive_id, **row})

    def _stage(self, stage: str) -> _Stage:
        data = self._stages.get(stage)
        if data is None:
            data = _Stage(StageMeter(
                on_dispatch=lambda row: self._notify(stage, data, {"kind": "provider_dispatch", **row}),
            ))
            self._stages[stage] = data
        return data

    @property
    def stages(self) -> tuple[str, ...]:
        """Stages for which a provider call was attempted, in session order."""
        return tuple(stage for stage, data in self._stages.items() if data.attempts)

    def measurements(self, stage: str) -> dict:
        """Return stage-status fields and settled spend, not estimates or reservations."""
        data = self._stage(stage)
        wall_s, cpu_s = data.elapsed()
        return {
            **data.meter.snapshot(), "wall_s": wall_s, "cpu_s": cpu_s,
            "rounds": data.rounds if stage == "bom" else None,
            "tool_calls": data.tool_calls if stage == "bom" else None,
        }

    def finish(self, stage: str, ok: bool | None, failure_kind: str | None = None) -> None:
        """Record the stage ledger once. State and outcome events belong to the caller."""
        data = self._stage(stage)
        if data.finished is not None:
            return
        data.finished = data.elapsed()
        stage_runtime._record_stage_ledger(
            self.__dict__.get("_client"), run_id=self._run_id, stage=stage, ok=ok,
            failure_kind=failure_kind, **self.measurements(stage),
        )

    def _check_limits(self, stage: str, data: _Stage, scope: _Scope,
                      unit: StageWorkUnit | None, unit_count: int) -> None:
        if unit is not None:
            repairs = min(stage_runtime.WORK_UNIT_MAX_REPAIR_ROUNDS,
                          max(stage_runtime.WORK_UNIT_MIN_REPAIR_ROUNDS, self._max_retries))
            stage_cap = min(64, (repairs + 3) * unit_count + 6)
            scope_cap = repairs + (4 if stage == "bom" else 2)
            if scope.attempts >= scope_cap:
                raise ProposalFailure("unit_repair_exhausted", "Work-unit proposal limit reached.")
        else:
            stage_cap = 4 if stage == "architecture" else self._max_retries + 1
        if data.attempts >= stage_cap:
            raise ProposalFailure("provider_call_budget_exhausted")

    def request(
        self, stage: str, *, scope: str, schema: dict, context: dict,
        feedback: dict | None = None, unit: StageWorkUnit | None = None,
        prompt_state: dict | None = None, extras: dict | None = None, unit_count: int = 1,
    ) -> dict:
        """Request one raw object; never repair, validate or normalize it here."""
        if unit is not None and (unit.stage != stage or stage not in {"bom", "wiring"}):
            raise ProposalFailure("stage_contract_failed", "Work unit does not belong to this stage.")
        if stage in {"bom", "wiring"} and unit is None:
            raise ProposalFailure("stage_contract_failed", "A planned work unit is required.")
        data = self._stage(stage)
        if data.finished is not None:
            raise ProposalFailure("stage_contract_failed", "This proposal stage is already finished.")
        scope_key = (scope, unit.unit_id if unit else None)
        scope_data = data.scopes.get(scope_key)
        if scope_data is None:
            data.scopes[scope_key] = scope_data = _Scope()
        unit_count = max(1, unit_count)
        self._check_limits(stage, data, scope_data, unit, unit_count)
        unit_attempt = scope_data.attempts + 1
        client = self._client
        policy = stage_runtime._response_policy(client, stage, self._max_tokens)
        prompt_state = prompt_state or {}
        extras = extras or {}
        unit_index = None
        if unit is None:
            contract_name = "topology" if stage == "architecture" else stage
            contract = StageResponseContract(stage, schema, f"kicraft_{contract_name}_proposal_v1")
            system = (
                "Propose only the requested design fragment for KiCraft. Return exactly one JSON "
                "object matching the schema. The compiler owns the rest of the design; do not "
                "emit a full stage slot or revise facts and accepted work outside this scope.\n\n"
                f"RESPONSE SCHEMA (JSON):\n{json.dumps(schema, separators=(',', ':'))}"
            )
            user = f"PROJECT BRIEF:\n{self._brief}"
            if stage == "architecture" and self._core_defaults_block:
                user += (
                    "\n\nTOPOLOGY REFERENCE DATA (JSON):\n"
                    + json.dumps({"core_defaults_block": self._core_defaults_block})
                )
        else:
            unit_index = data.unit_indices.setdefault(unit.unit_id, len(data.unit_indices) + 1)
            policy = _unit_policy(policy, unit, unit_count)
            try:
                contract = build_stage_response_contract(
                    stage, prompt_state,
                    bom_sheet=unit.sheet if stage == "bom" else None,
                    wiring_refs=unit.refs if stage == "wiring" else None,
                )
            except ValueError as exc:
                raise ProposalFailure("stage_contract_failed", str(exc)) from exc
            apply_collection_bounds(contract.schema, policy.collection_bounds)
            system = build_system(
                contract, policy.collection_bounds,
                work_unit_instructions=stage_runtime._work_unit_instructions(
                    unit, unit_index, unit_count, prompt_state,
                ),
            )
            if stage == "bom" and self._core_defaults_block:
                extras = {**extras, "core_defaults_block": self._core_defaults_block}
            user = stage_runtime._work_unit_user_prompt(
                stage=stage, brief=self._brief, prompt_state=prompt_state, extras=extras, unit=unit,
                accepted_summary=[], answers=None, instruction=None, feedback=feedback,
            )
            if stage == "bom" or unit_attempt > 1:
                profile = getattr(getattr(client, "s", None), "escalation_profile", "")
                switch = getattr(client, "with_design_profile", None)
                if profile and callable(switch):
                    client = switch(profile)
        user += (f"\n\nPROPOSAL SCOPE:\n{scope}\n\nPROPOSAL CONTEXT (JSON):\n"
                 + json.dumps(context, separators=(",", ":")))
        if unit is None and feedback is not None:
            user += ("\n\nDEFECTS TO REPAIR IN THIS PROPOSAL (JSON):\n"
                     + json.dumps(feedback, separators=(",", ":")))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prepared = stage_runtime.PreparedStage(
            stage=stage, prompt_state=prompt_state, extras=extras, base_messages=tuple(messages),
            contract=contract, policy=policy,
            tools=BOM_TOOLS if stage == "bom" else None,
            executor=self._bom_executor if stage == "bom" else None,
        )
        response_format = contract.response_format
        scope_data.attempts = unit_attempt
        data.attempts += 1
        ctx = {
            "stage": stage, "run_id": self._run_id, "stage_drive_id": data.meter.stage_drive_id,
            "proposal_scope": scope, "attempt": data.attempts, "call_mode": "normal",
            "draft_purpose": "corrective" if feedback is not None else "normal",
        }
        if unit is not None:
            ctx.update(unit_id=unit.unit_id, unit_sheet=unit.sheet, unit_refs=list(unit.refs),
                       expected_pins=[list(pin) for pin in unit.expected_pins], unit_attempt=unit_attempt)

        def record(outcome: str, *, facts=None, error_facts=None, schema_error=None) -> None:
            stage_runtime._record_attempt_facts(
                client, run_id=self._run_id, stage=stage, attempt=data.attempts,
                call_mode="normal", outcome=outcome, facts=facts, error_facts=error_facts,
                unit_id=unit.unit_id if unit else None, unit_attempt=unit_attempt if unit else None,
                schema_error=schema_error,
            )
            stage_runtime._observe_attempt(
                self._observer, client=client, stage=stage, provider_attempt=data.attempts,
                call_mode="normal", outcome=outcome, facts=facts,
                unit_id=unit.unit_id if unit else None, unit_attempt=unit_attempt if unit else None,
                unit_index=unit_index, unit_total=unit_count if unit else None,
            )
            if unit is not None and self._progress is not None:
                self._notify(stage, data, stage_runtime._work_unit_attempt_event(
                    client, stage=stage, unit=unit, provider_attempt=data.attempts,
                    unit_attempt=unit_attempt, call_mode="normal", outcome=outcome, facts=facts,
                    error_facts=error_facts, schema_error=schema_error,
                ))

        with data.meter.bind():
            try:
                facts = stage_runtime.call_stage_provider(
                    client, prepared, messages=messages, response_format=response_format,
                    max_tokens=int(policy.normal_max_tokens),
                    temperature=stage_runtime._design_temperature(client),
                    reasoning=policy.normal_reasoning, reasoning_guard=policy.reasoning_guard,
                    progress=(lambda row: self._notify(stage, data, row)) if self._progress else None,
                    meta_ctx=ctx,
                )
            except (BudgetExceeded, KillSwitchEngaged):
                self.finish(stage, None, "budget_refused")
                self._notify(stage, data, {
                    "kind": "stage_usage", "status": "budget_refused", **self.measurements(stage),
                })
                raise
            except (*stage_runtime._TRANSPORT_FAILURE_EXC, *stage_runtime._PROVIDER_FAILURE_EXC) as exc:
                error = classify_provider_exception(exc)
                kind = error.pop("failure_kind")
                record(kind, error_facts={**error, "response_format_mode": "json_schema"})
                raise ProposalFailure(kind) from exc

            if stage == "bom":
                data.rounds += facts.rounds or 0
                data.tool_calls += facts.tool_calls or 0
            if facts.finish == "collection_limit":
                diagnostic = stage_runtime._guard_diagnostic(facts.collection_limit)
                record(diagnostic["code"], facts=facts, schema_error=diagnostic["message"])
                raise ProposalFailure(diagnostic["code"], diagnostic["message"])
            if facts.loop_detected or facts.finish == "reasoning_loop":
                record("reasoning_loop", facts=facts)
                raise ProposalFailure("reasoning_loop")
            try:
                # The transport can retain reasoning for diagnostics. It cannot
                # stand in for a proposal when the provider sent no answer.
                proposal = _extract_json(facts.raw if facts.had_content else "")
            except ValueError as exc:
                kind = stage_runtime._classify_parse_failure(facts.finish, facts.had_content)
                record(kind, facts=facts)
                raise ProposalFailure(kind) from exc

            # A correction that returns an equivalent object did not address
            # its feedback. Ignore whitespace/member order and detect cycles.
            identity = hashlib.sha256(json.dumps(proposal, sort_keys=True).encode()).digest()
            if feedback is not None and identity in scope_data.proposals:
                record("proposal_no_progress", facts=facts)
                raise ProposalFailure("proposal_no_progress", "The proposal repeated an earlier draft.")
            scope_data.proposals.add(identity)
            questions = proposal.get("questions")
            record("question" if isinstance(questions, list) and questions else "candidate", facts=facts)
            return proposal
