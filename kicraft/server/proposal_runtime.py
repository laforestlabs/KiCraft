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
    """A failed request; only a supplied correction allows another scoped request."""

    def __init__(self, failure_kind: str, message: str | None = None, *,
                 correction: dict | None = None, feedback: dict | None = None):
        if not message and failure_kind == "reasoning_loop":
            message = ("The provider did not finish a design proposal within the reasoning limit. "
                       "Specify the intended interfaces and operating points or narrow the open circuit.")
        if not message and failure_kind == "truncated_json":
            message = ("The design proposal exceeded the output limit before it was complete. "
                       "Specify a circuit topology or reduce the number of independent functions.")
        message = message or stage_runtime._FAILURE_KIND_ERROR.get(failure_kind, failure_kind)
        if feedback:
            reason = _feedback_reason(feedback)
            if reason:
                message = f"{message.rstrip('.')} Last rejected proposal: {reason}"
        super().__init__(message)
        self.failure_kind = failure_kind
        self.correction = correction


def _feedback_reason(feedback: dict) -> str:
    if findings := feedback.get("findings"):
        return "; ".join(filter(None, map(_feedback_reason, findings)))[:1200]
    message = feedback.get("message") or feedback.get("code", "").replace("_", " ")
    owner = feedback.get("requirement_id") or feedback.get("unit_id")
    evidence = feedback.get("evidence") or ()
    if not isinstance(evidence, (tuple, list)):
        evidence = (evidence,)
    rendered = (item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, sort_keys=True)
                for item in evidence)
    detail = "; ".join(item for item in rendered if item not in message)
    prefix = f"{owner}: " if owner and owner not in message else ""
    return (prefix + message + (f" — {detail}" if detail else ""))[:1200]


_TOPOLOGY_INSTRUCTIONS = (
    "Never repeat protected work. Set sheet on each requirement using uppercase letters, digits "
    "and spaces. Omit sheets; the compiler builds them. Never make a board-only sheet. "
    "Use the original obligation IDs: assign each open fact to the relevant functional block and "
    "every must_bind_to_requirement ID to its actual implementing requirements' obligation_ids. "
    "For external analog sources include the signal connector as owner. Every block needs an "
    "implementing requirement in functional_blocks; logical grouping alone is not a circuit. "
    "Use the reviewed external_interface_protocols of a physically wired part, not a matching label. "
    "Board-level fabrication facts do not require invented electrical components. The compiler "
    "constructs nets and functional connections from links and supply bindings. Never output signals "
    "or connections. Assign each linked requirement to one functional block.\n"
    "Put a versioned recipe ID or a single-family lowerer ID in family. The compiler binds "
    "its published identity, not a guessed MPN. Omit exact_part unless a specific order must "
    "be preserved. Never recreate the constructor's internal parts. For other hardware "
    "select the registered family and its exact_part selector when required; a recipe selector "
    "may identify a whole circuit, not a purchasing code. For each selected contract, supply every "
    "required_parameter_key as a JSON scalar from parameter_choices or its stated constraints. "
    "required_parameter_example shows the required inputs with a single allowed value, not a complete "
    "requirement. A list of choices is not a default; use parameter_defaults only where compatible with "
    "retained intent. Do not add guessed parameter names. Use exact endpoint keys from port_directions "
    "or a published port_patterns regex, not a component's colloquial pin name. "
    "Check required_port_keys are actually bound; declaring a port or naming a logical connection "
    "does not bind it. A port_defaults tie applies only if not explicitly bound. "
    "Only a recipe with allocatable_capabilities accepts the shared allocatable_application_ports; "
    "use gpioN only for a retained physical GPIO from allocatable_gpios, and keep each interface "
    "within published capacity. "
    "For numbered contacts, "
    "check retained count, rows and pitch against that contract and any selected exact part's "
    "published contact count before numbering. Never treat a retained total as a per-row count, "
    "substitute an exact order code or split a required single housing. `count` on a functional "
    "block is not a requirement field; use a count parameter only if its contract publishes one.\n"
    "Keep JSON compact enough to close the object within the output limit: omit optional fields you "
    "do not use and do not repeat published pinout entries in declared_ports. For uncurated devices "
    "declare only ports used by the design, with a short function and the actual pin selector from "
    "the part's pinout when known. Use links for relationships between interfaces. Each end names "
    "one local requirement ID and an ordered list of ports. For identical devices use one requirement "
    "with instances equal to the total device count. The compiler expands it once, in order. "
    "Never repeat an instance separately. No placeholders, expanded member lists or "
    "net endpoints. Parallel mode pairs equal-width banks in member then port order, e.g. "
    "{\"id\":\"CHANNEL\",\"signal_type\":\"analog\",\"source\":{\"owner\":\"bank\",\"ports\":[\"pin1..pin8\"]},"
    "\"targets\":[{\"owner\":\"loads\",\"ports\":[\"input\"]}]} for eight loads. "
    "For a free numbered connector bank use capability contacts, no ports; the compiler assigns "
    "consecutive pins from 1 to match the opposite bank. On a registered recipe use required_inputs "
    "or required_outputs for its complete mandatory directional signal bank in declaration order. "
    "Use these only for unconstrained assignments; preserve explicit contact mapping. "
    "Shared mode distributes one source's ordered ports to every target member on the SAME nets; "
    "use only for intentional fanout. For a shared bus list the source's keys once and omit target "
    "ports when identical. Include all peers on the same link. Never short distinct outputs. "
    "For an allocatable MCU prefer capability instead of ports. Choose output or pwm at a digital "
    "source, input at a digital target, adc at an analog target. Specify the other end's ports; "
    "the compiler computes channel count and allocates compatible pads. For a shared I2C bus use "
    "one bus link with mode shared, source capability i2c_controller, and all devices as targets "
    "in SDA,SCL order. Keep explicitly requested pad assignments. "
    "Power and ground are not signal links.\n"
    "One contact carries one net. Put the physical source contact in power.rails.<rail>.from; "
    "use supply for a single conventional load input or supply_bindings for named or multiple "
    "load inputs. For a separate reference domain declare its 0 V rail and bind the published "
    "return with reference_bindings; ordinary ground is GND. A tie names an existing signal or rail "
    "or GND, never a sibling port. Do not also emit a signal connecting a contact already bound to "
    "a supply or return. Source each distinct supply from its own physical contact. "
    "Only new operating limits belong in operating_conditions, not a restatement of user facts, "
    "exact parts or the compiler's assumptions. Do not emit any approval."
)

def _repair_fragment(base, edit):
    """Apply complete local row edits without replacing unrelated graph edges."""
    trial = {**base, **edit}
    for field, key, remove in (
        ("requirements", "id", "remove_requirement_ids"),
        ("links", "id", "remove_link_ids"),
        ("signals", "name", "remove_signal_names"),
    ):
        removed = trial.pop(remove, [])
        if field not in edit and removed == []:
            continue
        original = base.get(field, ())
        original_keys = {row[key] for row in original}
        if (not isinstance(removed, list)
                or any(not isinstance(name, str) or name not in original_keys for name in removed)
                or len(removed) != len(set(removed))):
            raise ValueError(f"{remove} must list unique existing open {field} by {key}.")
        changed = edit.get(field, [])
        if not isinstance(changed, list) or (field in edit and not changed):
            raise ValueError(f"Supply complete changed {field} or omit {field}.")
        deleted, replacements = set(removed), {}
        for row in changed:
            if not isinstance(row, dict) or not isinstance(name := row.get(key), str) or name in deleted:
                raise ValueError(f"Each edited {field} row needs a {key} not marked for removal.")
            if field != "signals" and name in replacements:
                raise ValueError(f"Each edited {field[:-1]} must have a unique ID.")
            replacements.setdefault(name, []).append(row)
        # Multiple authored range rows may use the same signal template name.
        # Replace all rows for an explicitly edited name, not just the last.
        rows = []
        for row in original:
            name = row[key]
            if name in deleted:
                continue
            if name in replacements:
                rows.extend(replacements.pop(name))
                deleted.add(name)
            else:
                rows.append(row)
        for remaining in replacements.values():
            rows.extend(remaining)
        trial[field] = rows
    return trial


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
                      unit: StageWorkUnit | None, unit_count: int, feedback: dict | None) -> None:
        if unit is not None:
            repairs = min(stage_runtime.WORK_UNIT_MAX_REPAIR_ROUNDS,
                          max(stage_runtime.WORK_UNIT_MIN_REPAIR_ROUNDS, self._max_retries))
            stage_cap = min(64, (repairs + 3) * unit_count + 6)
            scope_cap = repairs + (4 if stage == "bom" else 2)
            if scope.attempts >= scope_cap:
                raise ProposalFailure("unit_repair_exhausted", f"{unit.unit_id}: work-unit proposal limit reached.",
                                      feedback=feedback)
        else:
            stage_cap = 4 if stage == "architecture" else self._max_retries + 1
        if data.attempts >= stage_cap:
            raise ProposalFailure("provider_call_budget_exhausted", f"{stage} provider call budget exhausted.",
                                  feedback=feedback)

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
        self._check_limits(stage, data, scope_data, unit, unit_count, feedback)
        unit_attempt = scope_data.attempts + 1
        client = self._client
        policy = stage_runtime._response_policy(client, stage, self._max_tokens)
        prompt_state = prompt_state or {}
        extras = extras or {}
        unit_index = None
        if unit is None:
            arrangement = stage == "architecture" and scope == "i2c_arrangement"
            contract_name = "i2c_arrangement" if arrangement else "topology" if stage == "architecture" else stage
            contract = StageResponseContract(stage, schema, f"kicraft_{contract_name}_proposal_v1")
            system = (
                "Propose only the requested design fragment for KiCraft. Return exactly one JSON "
                "object matching the schema. The compiler owns the rest of the design; do not "
                "emit a full stage slot or revise facts and accepted work outside this scope."
            )
            if arrangement:
                system += (
                    "\nPropose segment sizes for the ordered targets, preserving each instance exactly once. "
                    "Use only eligible primitives. Never provide a circuit, ratings, sourcing or approvals."
                )
            elif stage == "architecture":
                if "rejected_fragment" in context:
                    system += (
                        "\nRepair rejected_fragment by returning only changed top-level fields. "
                        "Return complete changed requirements and links by id; omitted rows stay. "
                        "Delete standalone requirements or links with remove_requirement_ids or "
                        "remove_link_ids. If changing an ID, remove the old row explicitly. "
                        "Other fields replace their entire value; "
                        "retain unaffected entries in those sections. repair_graph shows selected "
                        "port contracts and authored bindings; use owner_path to edit the originating "
                        "requirement or template, not an expanded member. Repair all reported defects."
                    )
                else:
                    system += (
                        "\nReturn the entire open fragment. Use external_interface_options to find "
                        "direct registered implementations of the exact open interface obligations. "
                        "A reviewed composite may instead satisfy the obligation through its wiring."
                    )
                system += f"\n\n{_TOPOLOGY_INSTRUCTIONS}"
            system += f"\n\nRESPONSE SCHEMA (JSON):\n{json.dumps(schema, separators=(',', ':'))}"
            user = "" if arrangement else f"PROJECT BRIEF:\n{self._brief}"
            if stage == "architecture" and not arrangement and self._core_defaults_block:
                user += (
                    "\n\nTOPOLOGY REFERENCE DATA (JSON):\n"
                    + json.dumps({"core_defaults_block": self._core_defaults_block})
                )
        else:
            unit_index = data.unit_indices.setdefault(unit.unit_id, len(data.unit_indices) + 1)
            policy = _unit_policy(policy, unit, unit_count)
            try:
                contract = build_stage_response_contract(
                    stage, prompt_state, allow_questions=False,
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
                limit = facts.collection_limit or {}
                if limit.get("limit_scope") == "property":
                    path = ".".join(filter(None, (limit.get("field"), limit.get("property"))))
                    if path:
                        diagnostic["message"] += f" at {path}; use only fields declared at that path"
                record(diagnostic["code"], facts=facts, schema_error=diagnostic["message"])
                raise ProposalFailure(diagnostic["code"], diagnostic["message"],
                                      correction=diagnostic if limit.get("limit_scope") else None)
            if facts.loop_detected or facts.finish == "reasoning_loop":
                record("reasoning_loop", facts=facts)
                raise ProposalFailure("reasoning_loop", feedback=feedback)
            try:
                # The transport can retain reasoning for diagnostics. It cannot
                # stand in for a proposal when the provider sent no answer.
                proposal = _extract_json(facts.raw if facts.had_content else "")
            except ValueError as exc:
                kind = stage_runtime._classify_parse_failure(facts.finish, facts.had_content)
                record(kind, facts=facts)
                if kind == "reasoning_loop":
                    raise ProposalFailure(kind, feedback=feedback) from exc
                message = stage_runtime._FAILURE_KIND_ERROR[kind]
                guidance = (
                    "Return a compact object for this request: omit unused optional fields "
                    "(or unchanged sections when repairing); preserve all required rows and close the JSON object."
                    if kind == "truncated_json" else
                    "Return one complete JSON object, with no prose or extra objects."
                )
                raise ProposalFailure(kind, correction={"code": kind, "message": f"{message}. {guidance}"}) from exc

            if unit is not None and proposal.get("questions") == []:
                # Empty transport metadata is not a BOM group or a wiring pin.
                # Non-empty questions remain invalid at this sealed boundary.
                del proposal["questions"]
            # A correction that returns an equivalent object did not address
            # its feedback. Ignore whitespace/member order and detect cycles.
            if stage == "architecture" and "rejected_fragment" in context:
                # Compare and validate complete trials, not edits: identical
                # edits can mean different things against different drafts.
                try:
                    proposal = _repair_fragment(context["rejected_fragment"], proposal)
                except ValueError as exc:
                    record("invalid_schema", facts=facts)
                    raise ProposalFailure("invalid_schema", correction={
                        "code": "invalid_row_edit", "message": str(exc),
                    }) from exc
            identity = hashlib.sha256(json.dumps(proposal, sort_keys=True).encode()).digest()
            if feedback is not None and identity in scope_data.proposals:
                record("proposal_no_progress", facts=facts)
                raise ProposalFailure("proposal_no_progress", "The proposal repeated an earlier draft.",
                                      feedback=feedback)
            scope_data.proposals.add(identity)
            questions = proposal.get("questions")
            record("question" if isinstance(questions, list) and questions else "candidate", facts=facts)
            return proposal
