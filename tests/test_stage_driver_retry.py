"""Tests for the stage driver's self-correction feedback and per-stage retries.

Pure functions, no OpenRouter / network: exercises the retry-message construction
and the per-stage retry budget that help the wiring stage converge.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import requests

from kicraft.design.models import StageDiagnostic
from kicraft.server import stage_runtime as stage_driver_mod
from kicraft.server.config import DESIGN_PROFILES, Settings
from kicraft.server.stage_contracts import (
    _extract_json,
    _normalize_bom_stage_response,
    _normalize_wiring_stage_response,
    build_stage_response_contract,
)
from kicraft.server.stage_prompts import build_system as _build_system
from kicraft.server.stage_runtime import (
    _classify_parse_failure,
    _commit_rejection_signature,
    _design_reasoning,
    _normalize_questions,
    _redacted_rejection_facts,
    _retry_feedback,
    _stage_max_retries,
    _stage_max_tokens,
)
from kicraft.server.stage_state_io import attach_questions as _attach_questions
from kicraft.server.stage_work_units import StageWorkUnit
from kicraft.server.session import run_session


def test_wiring_prompt_state_exposes_only_owned_bom_refs_and_local_contracts():
    state = {
        "architecture": {
            "sheets": [{"name": "A"}, {"name": "B"}, {"name": "C"}],
            "requirements": [
                {"id": "local", "sheet": "A"},
                {"id": "remote", "sheet": "C"},
            ],
            "inter_sheet_nets": [
                {
                    "name": "A_TO_B",
                    "endpoints": [{"sheet": "A"}, {"sheet": "B"}],
                },
                {
                    "name": "C_ONLY",
                    "endpoints": [{"sheet": "C"}],
                },
            ],
            "recipe_selections": [
                {"recipe": "local@1", "sheets": {"main": "A"}},
                {"recipe": "remote@1", "sheets": {"main": "C"}},
            ],
            "recipe_resolution": [
                {"requirement_id": "local", "recipe": "local@1"},
                {"requirement_id": "remote", "recipe": "remote@1"},
            ],
            "unresolved_requirement_ids": ["local", "remote"],
        },
        "bom": {
            "parts": [{"ref": "R1"}, {"ref": "U1"}],
            "connections": [
                {"endpoints": [{"ref": "R1"}, {"ref": "R1"}]},
                {"endpoints": [{"ref": "R1"}, {"ref": "U1"}]},
            ],
            "no_connect_pins": [{"ref": "R1"}, {"ref": "U1"}],
        },
    }
    unit = StageWorkUnit(
        "wiring-u000",
        "wiring",
        "A",
        refs=("R1",),
        requirement_ids=("local",),
    )

    visible = stage_driver_mod._work_unit_prompt_state(unit, state)

    assert [part["ref"] for part in visible["bom"]["parts"]] == ["R1"]
    assert len(visible["bom"]["connections"]) == 1
    assert visible["bom"]["no_connect_pins"] == [{"ref": "R1"}]
    assert [sheet["name"] for sheet in visible["architecture"]["sheets"]] == ["A", "B"]
    assert [net["name"] for net in visible["architecture"]["inter_sheet_nets"]] == ["A_TO_B"]
    assert [row["id"] for row in visible["architecture"]["requirements"]] == ["local"]
    assert [row["recipe"] for row in visible["architecture"]["recipe_selections"]] == ["local@1"]
    assert [row["requirement_id"] for row in visible["architecture"]["recipe_resolution"]] == [
        "local"
    ]
    assert visible["architecture"]["unresolved_requirement_ids"] == ["local"]


def test_bom_prompt_keeps_owned_contract_and_read_only_exact_part_exclusions():
    owned = {
        "id": "button",
        "sheet": "USER IO",
        "role": "user_io",
        "family": "button",
        "parameters": {"active_low": True},
        "ports": {"out": "BOOT0"},
        "interfaces": [{"kind": "digital", "voltage": 3.3}],
    }
    sibling = {
        "id": "mcu",
        "sheet": "USER IO",
        "role": "mcu",
        "exact_part": "STM32F103C8T6",
    }
    recipe = {
        "recipe": "stm32f103c8t6-minimal@2",
        "instance": "mcu",
        "sheets": {"mcu": "USER IO"},
        "requirement_ids": ["mcu"],
    }
    state = {
        "intent": {
            "named_parts": ["STM32F103C8T6"],
            "constraints": ["hand solderable"],
            "inferred_expertise": "expert",
        },
        "functional_spec": {"blocks": [{"name": "USB"}, {"name": "MCU"}]},
        "architecture": {
            "sheets": [
                {"name": "USER IO", "stem": "USER_IO", "function": "MCU and button"},
                {"name": "USB", "function": "USB receptacle"},
            ],
            "topologies": {"USER_IO": "MCU with button", "USB": "USB device"},
            "requirements": [owned, sibling],
            "recipe_selections": [recipe],
            "recipe_resolution": [{"requirement_id": "mcu", "recipe": recipe["recipe"]}],
            "unresolved_requirement_ids": ["button"],
            "protected_identities": ["stm32f103c8t6"],
            "rail_voltages": {"+3V3": 3.3},
            "power_nets": ["+3V3", "GND"],
            "inter_sheet_nets": [
                {"name": "BOOT0", "endpoints": [{"sheet": "USER IO"}, {"sheet": "USB"}]},
                {"name": "VBUS", "endpoints": [{"sheet": "USB"}]},
            ],
        },
    }
    original = json.loads(json.dumps(state))
    unit = StageWorkUnit(
        "bom-s000", "bom", "USER IO", requirement_ids=("button",), owned_roles=("user_io",)
    )

    visible = stage_driver_mod._work_unit_prompt_state(unit, state)
    boundary = json.loads(stage_driver_mod._work_unit_instructions(unit, 1, 2, state))

    assert visible["intent"] == state["intent"]
    assert visible["architecture"]["requirements"] == [owned]
    assert [sheet["name"] for sheet in visible["architecture"]["sheets"]] == ["USER IO"]
    assert visible["architecture"]["topologies"] == {"USER_IO": "MCU with button"}
    assert visible["architecture"]["inter_sheet_nets"] == [
        state["architecture"]["inter_sheet_nets"][0]
    ]
    assert visible["architecture"]["rail_voltages"] == {"+3V3": 3.3}
    assert visible["architecture"]["protected_identities"] == ["stm32f103c8t6"]
    assert visible["read_only_exclusions"] == {"requirements": [sibling], "recipes": [recipe]}
    assert boundary["owned_requirements"] == [owned]
    assert state == original


def build_system(stage: str, collection_bounds=None) -> str:
    state = {"architecture": {"sheets": [{"name": "POWER"}]}} if stage == "bom" else {}
    contract = build_stage_response_contract(stage, state)
    return _build_system(contract, collection_bounds)


def _group_payload(**overrides):
    payload = {
        "id": "capacitors",
        "reference_prefix": "C",
        "quantity": 2,
        "value": "100nF",
        "symbol": "Device:C",
        "footprint": "Capacitor_SMD:C_0603_1608Metric",
        "sheet": "MAIN",
    }
    payload.update(overrides)
    return payload


def test_group_bom_expands_large_array_to_canonical_parts():
    payload = {
        "groups": [
            _group_payload(
                id="leds",
                reference_prefix="D",
                quantity=400,
                value="LED",
                symbol="Device:LED",
                footprint="LED_SMD:LED_0805_2012Metric",
            )
        ],
        "arrays": [{"group_id": "leds", "pattern": "grid", "rows": 20, "cols": 20}],
    }
    canonical, expanded = _normalize_bom_stage_response(payload)
    assert expanded == 400
    assert [part["ref"] for part in canonical["parts"][:2]] == ["D1", "D2"]
    assert canonical["parts"][-1]["ref"] == "D400"
    assert canonical["arrays"][0]["refs"] == [f"D{number}" for number in range(1, 401)]
    assert "groups" not in canonical


def test_group_bom_allocates_repeated_prefixes_in_response_order():
    canonical, _ = _normalize_bom_stage_response(
        {
            "groups": [
                _group_payload(id="input_caps", quantity=2),
                _group_payload(id="output_cap", quantity=1, value="1uF"),
            ]
        }
    )
    assert [part["ref"] for part in canonical["parts"]] == ["C1", "C2", "C3"]


def test_group_bom_accepts_installed_phoenix_footprint_with_comma():
    footprint = (
        "TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-3-5.08_1x03_P5.08mm_Horizontal"
    )
    canonical, total = _normalize_bom_stage_response(
        {
            "groups": [
                _group_payload(
                    id="output_terminal",
                    reference_prefix="J",
                    quantity=1,
                    value="3-pin terminal block",
                    symbol="Connector_Generic:Conn_01x03",
                    footprint=footprint,
                    sheet="POWER",
                )
            ]
        }
    )
    assert total == 1
    assert canonical["parts"][0]["footprint"] == footprint


@pytest.mark.parametrize(
    "payload",
    [
        {
            "groups": [
                _group_payload(quantity=300),
                _group_payload(id="resistors", reference_prefix="R", quantity=201),
            ]
        },
        {"groups": [_group_payload(quantity=450), _group_payload(id="extra", quantity=1)]},
        {"groups": [_group_payload(), _group_payload()]},
        {"groups": [_group_payload()], "arrays": [{"group_id": "missing", "rows": 1, "cols": 2}]},
        {"parts": []},
        {"part_runs": []},
    ],
)
def test_group_bom_rejects_limits_duplicates_unknown_arrays_and_legacy_shapes(payload):
    with pytest.raises(ValueError):
        _normalize_bom_stage_response(payload)


def _wiring_prompt_state():
    return {
        "bom": {
            "parts": [
                {"ref": "U1", "sheet": "CONTROL"},
                {"ref": "R1", "sheet": "CONTROL"},
                {"ref": "J1", "sheet": "IO"},
            ]
        }
    }


def test_final_pin_assignments_derive_canonical_connections_and_sheets():
    canonical = _normalize_wiring_stage_response(
        {
            "pins": [
                {"ref": "U1", "pin": "1", "net": "SIG"},
                {"ref": "R1", "pin": "1", "net": "SIG"},
                {"ref": "J1", "pin": "1", "net": "SIG"},
                {"ref": "U1", "pin": "2", "no_connect": True},
            ]
        },
        _wiring_prompt_state(),
    )
    assert canonical == {
        "connections": [
            {
                "net_name": "SIG",
                "endpoints": [
                    {"ref": "U1", "pin": "1"},
                    {"ref": "R1", "pin": "1"},
                ],
                "sheet": "CONTROL",
            },
            {
                "net_name": "SIG",
                "endpoints": [{"ref": "J1", "pin": "1"}],
                "sheet": "IO",
            },
        ],
        "no_connect_pins": [{"ref": "U1", "pin": "2"}],
    }


@pytest.mark.parametrize(
    "pins",
    [
        [
            {"ref": "U1", "pin": "1", "net": "A"},
            {"ref": "U1", "pin": "1", "net": "B"},
        ],
        [{"ref": "X9", "pin": "1", "net": "A"}],
        [{"ref": "U1", "pin": "1", "net": "A", "no_connect": True}],
        [{"ref": "U1", "pin": "1"}],
    ],
)
def test_final_pin_assignments_reject_ambiguous_and_unknown_endpoints(pins):
    with pytest.raises(ValueError):
        _normalize_wiring_stage_response({"pins": pins}, _wiring_prompt_state())


def test_retry_feedback_includes_errors_and_offenders():
    out = {
        "ok": False,
        "errors": ["9.11 net coverage: uncovered pin(s)"],
        "offenders": ["U2.4 ('EN', unspecified) not in connections or no_connect_pins"],
    }
    msg = _retry_feedback(out)
    assert "9.11 net coverage" in msg  # the rule that failed
    assert "U2.4" in msg  # the exact pin the model must fix


def test_retry_feedback_without_offenders_omits_that_line():
    msg = _retry_feedback({"ok": False, "errors": ["some other error"]})
    assert "some other error" in msg
    assert "offenders" not in msg  # no offenders line when none present


def test_parse_failure_classification_distinguishes_the_three_kinds():
    # finish=length with NO content is provider exhaustion (reasoning_loop),
    # finish=length WITH content is a truncated answer, any normal stop is
    # invalid_json — the durable taxonomy, never collapsed into one label.
    assert _classify_parse_failure("length", had_content=False) == "reasoning_loop"
    assert _classify_parse_failure("length", had_content=True) == "truncated_json"
    assert _classify_parse_failure("stop", had_content=True) == "invalid_json"
    assert _classify_parse_failure("stop", had_content=False) == "invalid_json"
    assert _classify_parse_failure(None, had_content=True) == "invalid_json"


def test_extract_json_rejects_trailing_prose_and_second_object():
    # A complete object followed by non-whitespace is invalid_json, not a
    # silent success that drops content (bom-stage-json-gaps plan).
    with pytest.raises(ValueError):
        _extract_json('{"a": 1} some prose')
    with pytest.raises(ValueError):
        _extract_json('{"a": 1} {"b": 2}')
    # fences and a leading preamble are still tolerated; braces inside strings
    # and nested objects parse correctly
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('here is the slot: {"a": 1}') == {"a": 1}
    assert _extract_json('{"a": "}", "b": {"c": 1}}') == {"a": "}", "b": {"c": 1}}


def test_caller_default_wins_when_higher_than_the_floor():
    assert _stage_max_retries("wiring", 8) == 8
    assert _stage_max_retries("intent", 8) == 8


def test_wiring_gets_a_larger_token_budget():
    assert _stage_max_tokens("wiring", 4096) >= 8192  # wiring floors higher
    assert _stage_max_tokens("intent", 4096) == 4096  # simple stages keep default
    assert _stage_max_tokens("wiring", 16000) == 16000  # a higher caller default wins


# ---- clarifying questions -------------------------------------------------


def test_normalize_questions_preserves_recommended_choices_and_drops_junk():
    qs = _normalize_questions(
        [
            {"text": "Battery chemistry?", "options": ["LiPo", "18650"], "blocking": True},
            {"text": "   ", "blocking": True},  # dropped: blank text
            {"nope": 1},
        ],  # dropped: not a question
        "intent",
    )
    assert len(qs) == 1
    q = qs[0]
    assert q["stage"] == "intent" and q["blocking"] is True
    assert q["options"] == ["LiPo", "18650"] and q["answer"] is None
    normalized = _normalize_questions(
        [
            {"text": "Supply voltage?", "blocking": True},
            {
                "text": "Choose an op amp. (Default: rail-to-rail.)",
                "options": ["Rail-to-rail", "Dual supply"],
                "blocking": True,
            },
        ],
        "architecture",
    )
    assert [question["blocking"] for question in normalized] == [False, True]
    from kicraft.server.stage_runtime import _questions_need_input

    assert _questions_need_input(
        [normalized[1]],
        "architecture",
        auto_default=False,
        answers=None,
        instruction=None,
        auto_default_questions=False,
    )
    capped = _normalize_questions(
        [
            {
                "text": "Choose a sourced part?",
                "options": ["A", "B", "C", "D", "E", "F"],
                "blocking": True,
            }
        ],
        "bom",
    )
    assert capped[0]["options"] == ["A", "B", "C", "D"]


def test_normalize_questions_carries_and_whitelists_reconcile_target():
    # A "bom" target is preserved (the pipeline can self-repair it); an unknown
    # target is dropped to None so a park can't route to an arbitrary/looping
    # stage, and an untagged question stays a plain user question.
    qs = _normalize_questions(
        [
            {
                "text": "Add 3 more 100nF for U1 DEC pins",
                "blocking": True,
                "reconcile_target": "bom",
            },
            {"text": "Active-high or active-low button?", "blocking": True},
            {"text": "route to nowhere", "blocking": True, "reconcile_target": "wiring"},
        ],
        "wiring",
    )
    assert [q["reconcile_target"] for q in qs] == ["bom", None, None]
    assert [q["blocking"] for q in qs] == [True, False, False]
    # the normalized dicts still validate as Question (schema-safe for state.json)
    from kicraft.design.models import Question

    for q in qs:
        Question.model_validate(q)


def test_explicit_question_policy_overrides_legacy_stage_and_answer_rules():
    """The persisted bool, unlike legacy None, controls all ordinary questions."""
    from kicraft.server.stage_runtime import (
        _auto_default_questions_enabled as auto_enabled,
        _questions_need_input as parks,
    )

    blocking = [{"text": "Which LoRa band?", "blocking": True}]

    # Legacy callers retain production's early-stage-only defaulting behavior.
    assert not parks(
        blocking,
        "architecture",
        auto_default=auto_enabled(
            "architecture", review_before_commit=False, auto_default_questions=None
        ),
        answers=None,
        instruction=None,
    )
    assert parks(
        blocking,
        "wiring",
        auto_default=auto_enabled("wiring", review_before_commit=False, auto_default_questions=None),
        answers=None,
        instruction=None,
    )

    # Explicit settings apply to every stage and do not lose False after a resume.
    assert not parks(
        blocking,
        "wiring",
        auto_default=True,
        answers=[{"text": "prior", "answer": "yes"}],
        instruction="Re-drive this stage.",
        auto_default_questions=True,
    )
    assert parks(
        blocking,
        "intent",
        auto_default=False,
        answers=[{"text": "prior", "answer": "yes"}],
        instruction="Re-drive this stage.",
        auto_default_questions=False,
    )

    # Reconciliation is internal pipeline control and always wins over either
    # ordinary-question policy.
    assert parks(
        [{"text": "add caps", "blocking": True, "reconcile_target": "bom"}],
        "architecture",
        auto_default=True,
        answers=None,
        instruction=None,
        auto_default_questions=True,
    )


def test_repeated_bom_deficit_does_not_overwrite_accepted_sibling(tmp_path, monkeypatch):
    from kicraft.server import resolution
    from kicraft.server.stage_work_units import StageWorkUnit, UnitResolution

    bom = StageWorkUnit("bom:mcu", "bom", "MCU", requirement_ids=("mcu",))
    sibling = StageWorkUnit("bom:power", "bom", "POWER", requirement_ids=("supply",))
    original = {"groups": [{"id": "fixed", "value": "100nF", "quantity": 1}]}
    proposals = {"units": {sibling.unit_id: original}}
    deficit = StageDiagnostic(
        code="missing_supporting_parts",
        severity="repair_required",
        message="MCU requires one 100nF capacitor at each of DEC3–DEC5",
        evidence=["U1.DEC3", "U1.DEC4", "U1.DEC5"],
        unit_id=bom.unit_id,
    )
    requests = []

    def check(*_, proposals, **kwargs):
        return UnitResolution(
            "bom", {}, {}, (bom, sibling), (bom,),
            {sibling.unit_id: proposals[sibling.unit_id]}, {sibling.unit_id: "llm"},
            (deficit,) if bom.unit_id in proposals else (),
        )

    class Runtime:
        def request(self, stage, *, context, feedback, **kwargs):
            requests.append((stage, context, feedback))
            # Different names do not correct the actual missing parts.
            return {"groups": [{"id": f"trial_{len(requests)}", "value": "100nF", "quantity": 2}]}

    monkeypatch.setattr(resolution, "normalized_draft", lambda *_: {})
    monkeypatch.setattr(resolution, "resolve_units", check)
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="repeated equivalent rejected proposal"):
        resolution.resolve_proposals(None, SimpleNamespace(draft=None), tmp_path, proposals, Runtime())
    assert len(requests) == 2
    assert requests[1][2]["evidence"] == ["U1.DEC3", "U1.DEC4", "U1.DEC5"]
    assert all(stage == "bom" and ctx["immutable_siblings"] == [sibling.unit_id]
               for stage, ctx, _ in requests)
    assert proposals == {"units": {sibling.unit_id: original}}


def test_attach_questions_writes_open_questions(tmp_path):
    sp = tmp_path / ".kicraft" / "state.json"  # not yet created (a first-stage question)
    qs = _normalize_questions([{"text": "Q1", "blocking": True}], "intent")
    _attach_questions(sp, "intent", qs)
    sj = json.loads(sp.read_text())
    assert sj["open_questions"][0]["text"] == "Q1"
    assert sj["open_questions"][0]["stage"] == "intent"


def test_attach_questions_replaces_only_that_stage(tmp_path):
    sp = tmp_path / ".kicraft" / "state.json"
    sp.parent.mkdir(parents=True)
    sp.write_text(
        json.dumps(
            {
                "open_questions": [
                    {"text": "old-intent", "stage": "intent"},
                    {"text": "keep-arch", "stage": "architecture"},
                ]
            }
        )
    )
    _attach_questions(sp, "intent", _normalize_questions([{"text": "new-intent"}], "intent"))
    texts = {q["text"] for q in json.loads(sp.read_text())["open_questions"]}
    assert texts == {"new-intent", "keep-arch"}  # intent replaced, architecture kept


def test_bom_part_hints_extracts_pasted_lcsc_ids():
    from kicraft.server.stage_prompts import _bom_part_hints

    brief = (
        "ToF breakout with the sensor at "
        "https://www.lcsc.com/product-detail/C7386355.html and an LDO C6186"
    )
    hint = _bom_part_hints(brief, "also use c2924337 please")
    assert "C7386355" in hint and "C6186" in hint and "C2924337" in hint
    assert "add_part_from_lcsc" in hint


def test_bom_part_hints_ignores_refdes_and_embedded_runs():
    from kicraft.server.stage_prompts import _bom_part_hints

    # C1/C104 are refdes/values, C8051F320 is an MPN — none are LCSC ids.
    assert _bom_part_hints("decouple C1 with 100nF, C104 pattern, MCU C8051F320") == ""
    assert _bom_part_hints("", None) == ""


# ---- in-stream reasoning-loop breakout (KC-VWW5X7) -------------------------


class _LoopGuard:
    def status(self):
        return {"spent_total_usd": 0.0}


class _LoopClient:
    """First N chat replies are a reasoning-loop abort; the next is a valid
    intent slot. Records the `reasoning` policy each call received."""

    def __init__(self, loop_replies, ok_json):
        self.loop_replies = loop_replies
        self.ok_json = ok_json
        self.reasoning_seen = []
        self.guard = _LoopGuard()
        self._n = 0

    def chat(
        self,
        messages,
        max_tokens=4096,
        temperature=0.2,
        progress=None,
        meta_ctx=None,
        reasoning=None,
        reasoning_guard=None,
        collection_bounds=(),
        response_format=None,
    ):
        self.reasoning_seen.append(reasoning)
        self._n += 1
        if self._n <= self.loop_replies:
            return {
                "text": "",
                "reasoning": "x" * 600,
                "finish_reason": "reasoning_loop",
                "loop_detected": True,
                "cost_usd": 0.0,
            }
        return {
            "text": self.ok_json,
            "reasoning": "",
            "finish_reason": "stop",
            "loop_detected": False,
            "cost_usd": 0.0,
        }


_OK_INTENT = json.dumps(
    {
        "goal": "a USB-powered LED",
        "constraints": [],
        "named_parts": [],
        "inferred_expertise": "intermediate",
        "assumptions": [],
        "project_stem": "USB_LED",
    }
)


def test_loop_detected_retries_reasoning_disabled_then_commits(tmp_path):
    client = _LoopClient(loop_replies=1, ok_json=_OK_INTENT)
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "ok"
    assert len(client.reasoning_seen) == 2
    assert client.reasoning_seen[1] == {"enabled": False}  # loop retry drops reasoning


def test_second_loop_fails_with_reasoning_loop_label(tmp_path):
    client = _LoopClient(loop_replies=99, ok_json=_OK_INTENT)
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert last.get("error") == "reasoning_loop"
    assert len(client.reasoning_seen) == 2  # one initial + one anti-loop retry, then give up


def test_design_reasoning_policy_selection():
    class _S:
        def design_reasoning(self, stage):
            if stage in ("intent", "functional_spec"):
                return {"enabled": False}
            return {"max_tokens": 2048}

    class _C:
        s = _S()

    assert _design_reasoning(_C(), "intent") == {"enabled": False}
    assert _design_reasoning(_C(), "functional_spec") == {"enabled": False}
    assert _design_reasoning(_C(), "architecture") == {"max_tokens": 2048}
    assert _design_reasoning(object(), "intent") is None  # mock: no .s policy


# ---- serialization recovery (bom-stage-programming-and-json-gaps) ---------


class _ScriptedClient:
    """Replies in order, one dict per completion; records (max_tokens,
    reasoning, serialization-flag) per call so the tests can assert the exact
    recovery contract: one plain tool-free call at the fixed cap."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

        class _G:
            def status(self):
                return {"spent_total_usd": 0.0}

        self.guard = _G()

    def with_design_profile(self, profile_name):
        profile = DESIGN_PROFILES[profile_name]
        clone = object.__new__(type(self))
        clone.replies = self.replies
        clone.calls = self.calls
        clone.guard = self.guard
        clone.s = replace(
            self.s,
            model=str(profile["model"]),
            design_profile=profile_name,
            provider_order=list(profile["provider_order"]),
            max_price_prompt=float(profile["max_price_prompt"]),
            max_price_completion=float(profile["max_price_completion"]),
        )
        return clone

    def _next_reply(self):
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return dict(reply)

    def chat(
        self,
        messages,
        max_tokens=4096,
        temperature=0.2,
        progress=None,
        meta_ctx=None,
        reasoning=None,
        reasoning_guard=None,
        collection_bounds=(),
        response_format=None,
    ):
        self.calls.append(
            {
                "temperature": temperature,
                "collection_bounds": collection_bounds,
                "max_tokens": max_tokens,
                "reasoning": reasoning,
                "serialization": bool((meta_ctx or {}).get("serialization")),
                "messages": list(messages),
                "response_format": response_format,
                "model": getattr(getattr(self, "s", None), "model", None),
                "guard": self.guard,
            }
        )
        return self._next_reply()

    def chat_with_tools(
        self,
        messages,
        tools,
        executor,
        max_tokens=4096,
        temperature=0.2,
        max_rounds=6,
        progress=None,
        meta_ctx=None,
        reasoning=None,
        reasoning_guard=None,
        collection_bounds=(),
        response_format=None,
    ):
        self.calls.append(
            {
                "temperature": temperature,
                "collection_bounds": collection_bounds,
                "max_tokens": max_tokens,
                "reasoning": reasoning,
                "serialization": bool((meta_ctx or {}).get("serialization")),
                "messages": list(messages),
                "response_format": response_format,
                "model": getattr(getattr(self, "s", None), "model", None),
                "guard": self.guard,
            }
        )
        r = self._next_reply()
        r.setdefault("rounds", 1)
        r.setdefault("tool_calls", 0)
        return r


def _ok_intent_reply():
    return {"text": _OK_INTENT, "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0}


def test_commit_rejection_rows_validate_as_durable_diagnostics():
    """The row ``_commit_rejection_diagnostics`` writes must reload.

    ``StageDiagnostic`` forbids extra keys and needs a detector version; a row that fails it makes
    the saved state unloadable, so ``replay`` cannot reopen the very run the row was written for
    (the block-sheet mapping failure reproduced on the beacon brief did exactly that).
    """
    rows = stage_driver_mod._commit_rejection_diagnostics(
        {
            "errors": ["9.11 net coverage: unconnected net USB_D+"],
            "offenders": ["net USB_D+ has 1 pin(s)"],
        }
    )
    assert len(rows) == 1
    diag = StageDiagnostic.model_validate(rows[0])
    assert diag.code == "commit_gate_rejected"
    assert diag.severity == "fab_gate"
    assert diag.gate_codes == ["9.11"]
    assert diag.detector_version == stage_driver_mod.DETECTOR_VERSION


@pytest.mark.parametrize("review", [False, True])
def test_intent_repair_uses_the_repaired_call_and_preserves_exact_part(tmp_path, review):
    """An unsupported interpretation is corrected without changing stated facts."""
    brief = (
        "An ESP32-C3 module controller board powered from a 24 V DC screw terminal, "
        "with the input reverse-polarity protected."
    )
    flagged = {
        "goal": brief,
        "constraints": ["Power input: 24 V DC", "Input reverse-polarity protection required"],
        "named_parts": ["ESP32-C3"],
        "inferred_expertise": "intermediate",
        "assumptions": [],
        "obligations": [
            {
                "kind": "physical",
                "original_obligation_id": "coin-cell",
                "component_class": "coin-cell-battery",
            },
            {
                "kind": "physical",
                "original_obligation_id": "power-terminal",
                "component_class": "screw-terminal",
            },
        ],
        "project_stem": "ESP32C3_CONTROLLER",
    }
    # Drop the unsupported source obligation without touching the stated order.
    repaired = {
        **flagged,
        "obligations": [flagged["obligations"][1]],
    }

    def reply(payload):
        return {
            "text": json.dumps(payload),
            "reasoning": "",
            "finish_reason": "stop",
            "cost_usd": 0.0,
        }

    client = _ScriptedClient([reply(flagged), reply(repaired)])
    client.s = Settings(api_key="test")

    if review:
        events = []
        state_path = tmp_path / "state.json"
        stage = stage_driver_mod.drive_stage(
            client, "intent", brief, state_path, tmp_path, progress=events.append,
            review_before_commit=True,
        )
        assert stage["needs_review"] and not state_path.exists()
        assert [event["attempt"] for event in events if event["kind"] == "candidate_review"] == [2]
    else:
        result = run_session(tmp_path, brief, ["intent"], client=client)
        assert result["status"] == "ok"
        stage = result["results"][0]
    assert stage["repair_attempted"] is True
    assert stage["repair_adopted"] is True
    assert stage["repair_required"] is False
    assert stage["diagnostics"] == []
    classes = [
        row.get("component_class")
        for row in stage["slot"]["obligations"]
        if row.get("kind") == "physical"
    ]
    assert "coin-cell-battery" not in classes
    assert "screw-terminal" in classes


def test_rate_limit_falls_back_once_with_shared_guard_and_pristine_messages(tmp_path):
    events = []
    client = _ScriptedClient(
        [
            requests.exceptions.HTTPError("429 Too Many Requests"),
            _ok_intent_reply(),
        ]
    )
    client.s = Settings(
        api_key="test",
        design_profile="deepseek",
        model=str(DESIGN_PROFILES["deepseek"]["model"]),
        provider_order=list(DESIGN_PROFILES["deepseek"]["provider_order"]),
        provider_fallback_profile="luna",
        escalation_profile="",
    )
    result = run_session(
        tmp_path,
        "a USB-powered LED",
        ["intent"],
        client=client,
        progress=events.append,
    )
    assert result["status"] == "ok"
    assert [call["model"] for call in client.calls] == [
        DESIGN_PROFILES["deepseek"]["model"],
        DESIGN_PROFILES["luna"]["model"],
    ]
    assert all(call["guard"] is client.guard for call in client.calls)
    assert client.calls[1]["messages"] == client.calls[0]["messages"]
    assert [
        event["kind"] for event in events if event["kind"] in {"retry", "provider_fallback"}
    ] == [
        "retry",
        "provider_fallback",
    ]
    fallback = next(event for event in events if event["kind"] == "provider_fallback")
    assert fallback == {
        "kind": "provider_fallback",
        "stage": "intent",
        "from": DESIGN_PROFILES["deepseek"]["model"],
        "to": DESIGN_PROFILES["luna"]["model"],
        "from_profile": "deepseek",
        "to_profile": "luna",
        "from_providers": DESIGN_PROFILES["deepseek"]["provider_order"],
        "to_providers": DESIGN_PROFILES["luna"]["provider_order"],
        "attempt": 2,
        "reason": "provider_rate_limited",
        "stage_drive_id": result["results"][0]["stage_drive_id"],
    }


def test_provider_fallback_is_one_shot_and_only_for_rate_limits(tmp_path):
    rate_limited = _ScriptedClient(
        [
            requests.exceptions.HTTPError("429 Too Many Requests"),
            requests.exceptions.HTTPError("429 Too Many Requests"),
            _ok_intent_reply(),
        ]
    )
    rate_limited.s = Settings(
        api_key="test",
        design_profile="deepseek",
        model=str(DESIGN_PROFILES["deepseek"]["model"]),
        provider_fallback_profile="luna",
    )
    result = run_session(
        tmp_path / "rate-limited",
        "a USB-powered LED",
        ["intent"],
        client=rate_limited,
    )
    assert result["status"] == "failed"
    assert len(rate_limited.calls) == 2

    upstream = _ScriptedClient(
        [
            requests.exceptions.HTTPError("500 Upstream"),
            _ok_intent_reply(),
        ]
    )
    upstream.s = Settings(
        api_key="test",
        design_profile="deepseek",
        model=str(DESIGN_PROFILES["deepseek"]["model"]),
        provider_fallback_profile="luna",
    )
    result = run_session(
        tmp_path / "upstream",
        "a USB-powered LED",
        ["intent"],
        client=upstream,
    )
    assert result["status"] == "failed"
    assert len(upstream.calls) == 1


def test_empty_provider_fallback_profile_preserves_terminal_rate_limit(tmp_path):
    client = _ScriptedClient(
        [
            requests.exceptions.HTTPError("429 Too Many Requests"),
            _ok_intent_reply(),
        ]
    )
    client.s = Settings(
        api_key="test",
        design_profile="deepseek",
        model=str(DESIGN_PROFILES["deepseek"]["model"]),
        provider_fallback_profile="",
    )
    result = run_session(
        tmp_path,
        "a USB-powered LED",
        ["intent"],
        client=client,
    )
    assert result["status"] == "failed"
    assert len(client.calls) == 1
    assert result["failure_kind"] == "provider_rate_limited"
    assert result["retryable"] is True
    assert result["retry_action"] == "retry_stage"


def test_provider_fallback_budget_refusal_does_not_return_to_initial_route(tmp_path):
    from kicraft.server.spend_guard import BudgetExceeded

    class RefusingFallbackClient(_ScriptedClient):
        def chat(self, *args, **kwargs):
            if self.s.design_profile == "luna":
                self.calls.append(
                    {
                        "model": self.s.model,
                        "guard": self.guard,
                        "messages": list(args[0]),
                    }
                )
                raise BudgetExceeded("run budget exhausted")
            return super().chat(*args, **kwargs)

    client = RefusingFallbackClient([requests.exceptions.HTTPError("429 Too Many Requests")])
    client.s = Settings(
        api_key="test",
        design_profile="deepseek",
        model=str(DESIGN_PROFILES["deepseek"]["model"]),
        provider_fallback_profile="luna",
    )
    with pytest.raises(BudgetExceeded):
        run_session(
            tmp_path,
            "a USB-powered LED",
            ["intent"],
            client=client,
        )
    assert [call["model"] for call in client.calls] == [
        DESIGN_PROFILES["deepseek"]["model"],
        DESIGN_PROFILES["luna"]["model"],
    ]
    assert all(call["guard"] is client.guard for call in client.calls)


def test_truncated_json_triggers_one_plain_tool_free_serialization_call(tmp_path):
    # finish=length WITH content -> truncated_json -> exactly ONE serialization
    # call: tool-free (plain chat), reasoning disabled, FIXED cap (never the
    # old cap-doubling), then the parseable result commits.
    client = _ScriptedClient(
        [
            {
                "text": '{"goal": "x", truncated',
                "reasoning": "",
                "finish_reason": "length",
                "cost_usd": 0.0,
            },
            _ok_intent_reply(),
        ]
    )
    events = []
    res = run_session(
        tmp_path,
        "a USB-powered LED",
        ["intent"],
        client=client,
        progress=events.append,
    )
    assert res["status"] == "ok"
    assert len(client.calls) == 2
    first, serial = client.calls
    assert first["serialization"] is False
    assert serial["serialization"] is True
    assert serial["reasoning"] == {"enabled": False}
    assert serial["max_tokens"] == 8192  # fixed serialization cap for intent
    assert serial["max_tokens"] == 2 * first["max_tokens"]  # ... which is 2x the 4096 normal
    # the cap is the policy's fixed value, never doubled AGAIN: a truncated
    # serialization result would go terminal, not raise to 16384.
    recovery = next(event for event in events if event["kind"] == "serialization_recovery")
    assert recovery == {
        "kind": "serialization_recovery",
        "stage": "intent",
        "failure_kind": "truncated_json",
        "stage_drive_id": res["results"][-1]["stage_drive_id"],
    }
    decoded = next(event for event in events if event["kind"] == "candidate_decoded")
    assert decoded["attempt"] == 2
    assert decoded["serialization_recovery"] is True
    assert decoded["clean_slate"] is False
    assert decoded["expanded_component_count"] == 0
    assert decoded["unknown_sheet_references"] == []


def test_repeated_truncated_replies_use_the_full_bounded_budget(tmp_path):
    client = _ScriptedClient(
        [
            {
                "text": '{"goal": "x", truncated',
                "reasoning": "",
                "finish_reason": "length",
                "cost_usd": 0.0,
            },
            {
                "text": '{"goal": "y", still',
                "reasoning": "",
                "finish_reason": "length",
                "cost_usd": 0.0,
            },
            {
                "text": '{"goal": "z", still',
                "reasoning": "",
                "finish_reason": "length",
                "cost_usd": 0.0,
            },
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert len(client.calls) == 3
    assert sum(1 for call in client.calls if call["serialization"]) == 1
    assert last["failure_kind"] == "truncated_json"


def test_repeated_invalid_json_uses_the_full_bounded_budget(tmp_path):
    client = _ScriptedClient(
        [
            {"text": "not json at all", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
            {"text": "still not json", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
            {"text": "still not json", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert len(client.calls) == 3
    assert last["failure_kind"] == "invalid_json"


def test_serialization_schema_failure_gets_final_normal_correction(tmp_path):
    client = _ScriptedClient(
        [
            {
                "text": '{"goal": "x", truncated',
                "reasoning": "",
                "finish_reason": "length",
                "cost_usd": 0.0,
            },
            {"text": "{}", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
            _ok_intent_reply(),
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "ok"
    assert len(client.calls) == 3
    assert sum(1 for call in client.calls if call["serialization"]) == 1
    assert client.calls[2]["serialization"] is False


def test_typed_bom_lowerer_constructs_wiring_without_a_proposal():
    state = {
        "architecture": {
            "topologies": {"INPUT": "9-pin header"},
            "rail_voltages": {},
            "sheets": [
                {
                    "name": "INPUT",
                    "stem": "INPUT",
                    "function": "Eight digital inputs",
                }
            ],
            "power_nets": ["GND"],
            "inter_sheet_nets": [],
            "recipe_selections": [],
            "requirements": [
                {
                    "id": "input_header",
                    "sheet": "INPUT",
                    "role": "connector",
                    "family": "pin-header",
                    "parameters": {"rows": 1},
                    "ports": {
                        **{f"pin{index + 1}": f"D{index}" for index in range(8)},
                        "pin9": "GND",
                    },
                }
            ],
        }
    }
    from kicraft.server.stage_work_units import resolve_units

    resolved = resolve_units(state, project_root=None)
    assert resolved.graph is not None and not resolved.remaining
    assert set(resolved.unit_sources.values()) == {"lowerer"}
    assert {connection["net_name"] for connection in resolved.graph["connections"]} == {
        *(f"D{index}" for index in range(8)), "GND",
    }


def test_recipe_complete_mcu_compiles_graph_without_a_proposal():
    fixture = Path(__file__).parent / "fixtures" / "recipe_coverage" / "mcu_only_architecture.json"
    state = {
        "intent": {"named_parts": ["ESP32-S3-MINI-1-N8"]},
        "architecture": json.loads(fixture.read_text(encoding="utf-8")),
    }
    from kicraft.server.stage_work_units import resolve_units

    resolved = resolve_units(state, project_root=None)
    assert resolved.graph is not None and not resolved.remaining
    assert {part["recipe_id"] for part in resolved.graph["parts"]} == {
        "esp32-s3-mini-1-minimal@2", "usb-c-usb2-device@2",
    }
    assert resolved.graph["recipe_ownership"][0]["pins"]
    assert resolved.graph["connections"]
    assert resolved.graph["no_connect_pins"]


def test_mixed_recipe_sheet_requests_only_the_novel_role():
    fixture = Path(__file__).parent / "fixtures" / "recipe_coverage" / "mixed_architecture.json"
    state = {
        "intent": {"named_parts": ["ESP32-S3-MINI-1-N8"]},
        "architecture": json.loads(fixture.read_text(encoding="utf-8")),
    }
    from kicraft.server.stage_work_units import resolve_units

    frontier = resolve_units(state, project_root=None)
    assert frontier.stage == "bom"
    unit, = frontier.remaining
    assert unit.sheet == "MCU"
    resolved = resolve_units(state, project_root=None, proposals={unit.unit_id: {"groups": [{
        "id": "threshold_resistor", "reference_prefix": "R", "quantity": 1, "value": "100k",
        "symbol": "Device:R", "footprint": "Resistor_SMD:R_0603_1608Metric", "sheet": "MCU",
    }]}})
    assert resolved.stage == "wiring" and not resolved.diagnostics, resolved
    parts = resolved.prompt_state["bom"]["parts"]
    assert any(part.get("recipe_id") for part in parts)
    assert [part["resolution_source"] for part in parts if not part.get("recipe_id")] == ["llm"]


@pytest.mark.parametrize("stage", ["functional_spec", "architecture", "bom", "wiring"])
def test_standalone_driver_refuses_downstream_generation(tmp_path, stage):
    path = tmp_path / "state.json"
    with pytest.raises(ValueError, match="only available for intent"):
        stage_driver_mod.drive_stage(object(), stage, "eight digital inputs", path, tmp_path)
    assert not path.exists()


def test_empty_architecture_has_no_bom_proposal_frontier():
    from kicraft.server.stage_work_units import resolve_units

    with pytest.raises(ValueError, match="nonempty architecture.sheets"):
        resolve_units({"architecture": {"sheets": []}}, project_root=None)


def test_empty_length_takes_reasoning_recovery_not_invalid_json(tmp_path):
    # finish=length with NO content is provider exhaustion (even without the
    # client loop detector firing): reasoning is disabled for the retry, and
    # the failure is NEVER mislabeled invalid_json.
    client = _ScriptedClient(
        [
            {"text": "", "reasoning": "x" * 600, "finish_reason": "length", "cost_usd": 0.0},
            _ok_intent_reply(),
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "ok"
    assert client.calls[0]["serialization"] is False
    assert client.calls[1]["reasoning"] == {"enabled": False}  # reasoning-disabled retry
    assert sum(1 for c in client.calls if c["serialization"]) == 0  # no serialization call


def test_empty_length_twice_fails_as_reasoning_loop(tmp_path):
    client = _ScriptedClient(
        [
            {"text": "", "reasoning": "x" * 600, "finish_reason": "length", "cost_usd": 0.0},
            {"text": "", "reasoning": "y" * 600, "finish_reason": "length", "cost_usd": 0.0},
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert last["failure_kind"] == "reasoning_loop"  # never invalid_json
    assert last["error"] == "reasoning_loop"
    assert len(client.calls) == 2


def test_failure_kind_reaches_stage_status(tmp_path):
    client = _ScriptedClient(
        [
            {"text": "not json", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
            {"text": "not json either", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
            {"text": "still not json", "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0},
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    last = res["results"][-1]
    sp = tmp_path / ".kicraft" / "state.json"
    sj = json.loads(sp.read_text(encoding="utf-8"))
    entry = sj["stage_status"]["intent"]
    assert entry["failure_kind"] == "invalid_json"
    assert len(client.calls) == 3
    assert entry["stage_drive_id"] == last["stage_drive_id"] and "attempts" not in entry


# ---- provider/transport failures never enter JSON recovery -----------------


def test_collection_limit_uses_one_escape_serialization_call(tmp_path):
    client = _ScriptedClient(
        [
            {
                "text": '{"goal":',
                "finish_reason": "collection_limit",
                "collection_limit": {
                    "field": "parts",
                    "observed_count": 501,
                    "configured_total": 500,
                    "emitted_content_chars": 82000,
                },
                "cost_usd": 0.01,
            },
            _ok_intent_reply(),
        ]
    )
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "ok"
    assert len(client.calls) == 2
    assert client.calls[1]["temperature"] == 0.4
    retry = client.calls[1]["messages"][-1]["content"]
    assert "item 501" in retry and "configured total limit is 500" in retry
    assert "82000 content characters" in retry


def test_repeated_collection_limit_uses_the_full_bounded_budget(tmp_path):
    overflow = {
        "text": '{"goal":',
        "finish_reason": "collection_limit",
        "collection_limit": {
            "field": "parts",
            "observed_count": 501,
            "configured_total": 500,
            "emitted_content_chars": 82000,
        },
        "cost_usd": 0.01,
    }
    client = _ScriptedClient([overflow, overflow, overflow])
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    last = res["results"][-1]
    assert last["failure_kind"] == "collection_limit"
    assert len(client.calls) == 3


@pytest.mark.parametrize("recovers", [False, True])
def test_syntax_stopped_stream_uses_truthful_feedback_and_existing_retry_ceiling(
    tmp_path, recovers
):
    syntax_error = "Expected ',' or ']' after a value"
    stopped = {
        # Even a parseable saved prefix is not a candidate after a syntax abort.
        "text": _OK_INTENT,
        "finish_reason": "collection_limit",
        "collection_limit": {
            "limit_scope": "syntax",
            "syntax_error": syntax_error,
            "field": "$.inter_sheet_nets",
            "character_offset": 3034,
            "line": 51,
            "column": 129,
            "emitted_content_chars": 3034,
        },
        "cost_usd": 0.01,
    }
    client = _ScriptedClient([stopped, _ok_intent_reply()] if recovers else [stopped] * 3)
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert result["status"] == ("ok" if recovers else "failed")
    assert len(client.calls) == (2 if recovers else 3)
    if not recovers:
        assert result["results"][-1]["failure_kind"] == "invalid_json"
        assert result["results"][-1]["collection_limit"] == stopped["collection_limit"]
        assert syntax_error in result["results"][-1]["schema_error"]



@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        ({"limit_scope": "syntax", "syntax_error": "trailing content", "character_offset": 10}, "invalid_json"),
        ({"limit_scope": "property", "field": "$", "property": "bad"}, "invalid_schema"),
        ({"limit_scope": "duplicate", "field": "connections", "duplicate_values": ["A"]}, "invalid_schema"),
        ({"limit_scope": "group", "field": "parts", "observed_count": 65, "configured_total": 64}, "collection_limit"),
        (None, "collection_limit"),
    ],
)
def test_guard_abort_preserves_diagnostic_and_never_commits_prefix(tmp_path, limit, expected):
    stopped = {
        "text": _OK_INTENT,
        "finish_reason": "collection_limit",
        "collection_limit": limit,
        "cost_usd": 0.0,
    }
    client = _ScriptedClient([stopped] * 3)
    recorded = []
    client.guard.record_stage_attempt = lambda **row: recorded.append(row)
    events = []
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client, progress=events.append)
    failure = result["results"][-1]
    assert not failure["commit_ok"]
    assert failure["failure_kind"] == expected
    assert failure["schema_error"] == failure["diagnostic"]["message"]
    assert failure["collection_limit"] == limit
    assert len(client.calls) == 3
    assert next(e for e in events if e["kind"] == "retry").get("collection_limit") == limit
    done = next(e for e in events if e["kind"] == "stage_done")
    assert done["diagnostic"]["code"] == expected
    assert done.get("collection_limit") == limit
    if limit:
        assert json.loads(recorded[0]["failure_detail"]) == limit


def test_captured_intent_guard_accepts_chunks_and_rejects_trailing_content():
    from kicraft.server.client import _StreamingCollectionGuard
    from kicraft.server.config import STAGE_COLLECTION_BOUNDS
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/stage_reliability/kc_mva3xh_failures.json").read_text()
    )
    for suffix in (" ", "{}", " trailing prose"):
        guard = _StreamingCollectionGuard(
            STAGE_COLLECTION_BOUNDS["intent"],
            build_stage_response_contract("intent", {}).response_format,
        )
        for chunk in fixture["intent_answer_chunks"]:
            assert guard.consume(chunk) == (chunk, None)
        _, limit = guard.consume(suffix)
        if suffix == " ":
            assert limit is None
        else:
            assert limit["limit_scope"] == "syntax"
            expected_offset = len("".join(fixture["intent_answer_chunks"])) + int(suffix.startswith(" "))
            assert limit["character_offset"] == expected_offset
            assert stage_driver_mod._guard_failure_kind(limit) == "invalid_json"


def test_intent_constraint_overflow_classifies_as_collection_limit():
    from kicraft.server.client import _StreamingCollectionGuard
    from kicraft.server.config import STAGE_COLLECTION_BOUNDS
    guard = _StreamingCollectionGuard(STAGE_COLLECTION_BOUNDS["intent"])
    _, limit = guard.consume(json.dumps({"constraints": [f"constraint {i}" for i in range(65)]}))
    assert limit["observed_count"] == 65
    assert limit["configured_total"] == 64
    assert stage_driver_mod._guard_failure_kind(limit) == "collection_limit"


@pytest.mark.parametrize("scope", ["property", "duplicate"])
def test_stream_guard_schema_violations_classify_at_decode_boundary(scope):
    from types import SimpleNamespace
    from kicraft.server.client import _StreamingCollectionGuard
    from kicraft.server.config import CollectionBound

    if scope == "property":
        schema = {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {}, "additionalProperties": False,
        }}}
        guard = _StreamingCollectionGuard((), schema)
        _, limit = guard.consume('{"unexpected":1}')
    else:
        guard = _StreamingCollectionGuard((CollectionBound(field="groups", total=5, unique_keys=("id",)),))
        _, limit = guard.consume('{"groups":[{"id":"a"},{"id":"a"}]}')
    assert limit["limit_scope"] == scope
    facts = stage_driver_mod.ProviderFacts(
        raw=_OK_INTENT, finish="collection_limit", rounds=None, tool_calls=None,
        cost_usd=0.0, had_content=True, loop_detected=False, collection_limit=limit,
        loop_abort_reason=None, collection_counts={},
    )
    outcome = stage_driver_mod.decode_stage_response(
        SimpleNamespace(stage="intent", prompt_state={}), facts
    )
    assert outcome.kind == "recoverable_failure"
    assert outcome.payload["failure_kind"] == "invalid_schema"
    assert outcome.payload["diagnostic"]["code"] == "invalid_schema"
    assert outcome.payload["collection_limit"] == limit

def test_triage_groups_current_and_historical_contract_fallbacks():
    from kicraft.cli.triage import _SIG_ALIAS
    current = stage_driver_mod._FAILURE_KIND_ERROR["contract_rejected"]
    historical = (
        "the reply was schema-valid but a deterministic design contract refused it "
        "(see the diagnostic)"
    )
    assert _SIG_ALIAS[current] == _SIG_ALIAS[historical]


def test_commit_rejection_signature_normalizes_gate_ids_and_offenders():
    first = {
        "errors": ["§9.15  multi-net pin short", "9.17 dangling net"],
        "offenders": [" U1.2   on A/B ", "R1.1"],
    }
    second = {
        "errors": ["9.15 changed explanation", "9.17 another explanation"],
        "offenders": ["R1.1 remains shorted", "pin U1.2 still appears on two nets"],
    }
    assert _commit_rejection_signature(first) == _commit_rejection_signature(second)


def test_commit_rejection_facts_keep_gates_and_hash_part_identifiers():
    facts = _redacted_rejection_facts(
        {
            "ok": False,
            "errors": ["9.14 inter-sheet net missing", "9.29 programming path absent"],
            "offenders": ["U7.12 on CUSTOMER_NET", "J4.3"],
        },
        candidate_retained=True,
    )
    assert facts["commit_gate_codes"] == ["9.14", "9.29"]
    assert facts["offender_count"] == 2
    assert len(facts["rejection_signature"]) == 64
    assert "U7" not in facts["rejection_signature"]


def test_repeated_commit_rejection_stops_without_pristine_escape(tmp_path, monkeypatch):
    rejected = {
        "ok": False,
        "errors": ["9.15 multi-net pin short"],
        "offenders": ["R1.1 on SIG_A and SIG_B"],
    }
    monkeypatch.setattr(stage_driver_mod, "commit_stage", lambda *args, **kwargs: (False, rejected))
    client = _ScriptedClient([_ok_intent_reply(), _ok_intent_reply(), _ok_intent_reply()])
    client.s = Settings(api_key="test")
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    last = res["results"][-1]
    assert last["failure_kind"] == "commit_rejected"
    assert len(client.calls) == 2
    assert {call["model"] for call in client.calls} == {client.s.model}


def test_a1_enriched_915_offender_keeps_legacy_commit_signature(monkeypatch):
    """Cross-module contract (validation.py owns the formatting rule): the
    REAL enriched §9.15 offender must signature-match the lead-only offender,
    so clean-slate arming/terminating logic is unaffected by A1."""
    import kicraft.design.synthesis.symbol_pinout as sp
    from kicraft.design.models import (
        BOM,
        Architecture,
        BomPart,
        InterSheetNet,
        NetConnection,
        PinEndpoint,
        Sheet,
        SheetPin,
    )
    from kicraft.design.synthesis.validation import check_no_dangling_signal_nets

    pinmap = {
        "A:R": [("1", "1", "passive"), ("2", "2", "passive")],
        "A:IC": [("5", "OUT", "output")],
    }

    def _lookup(lib_id, *a, **k):
        if lib_id not in pinmap:
            raise sp.SymbolNotFoundError(lib_id)
        return {
            "symbol": lib_id,
            "unit_count": 1,
            "pins": [{"number": n, "name": m, "electrical_type": t} for n, m, t in pinmap[lib_id]],
        }

    monkeypatch.setattr(sp, "lookup_pins", _lookup)
    arch = Architecture(
        sheets=[
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="IO", stem="IO", function="io"),
        ],
        power_nets=[],
        inter_sheet_nets=[
            InterSheetNet(
                name="X_NET",
                endpoints=[
                    SheetPin(sheet="MCU", direction="output"),
                    SheetPin(sheet="IO", direction="input"),
                ],
            )
        ],
    )
    bom = BOM(
        parts=[
            BomPart(ref="R3", value="1k", symbol="A:R", footprint="F:F", sheet="MCU"),
            BomPart(ref="U1", value="x", symbol="A:IC", footprint="F:F", sheet="MCU"),
        ],
        connections=[
            NetConnection(
                net_name="SIG_IN",
                sheet="MCU",
                endpoints=[
                    PinEndpoint(ref="U1", pin="5"),
                    PinEndpoint(ref="R3", pin="1"),
                ],
            ),
            NetConnection(
                net_name="SIG_OUT", sheet="MCU", endpoints=[PinEndpoint(ref="R3", pin="2")]
            ),
        ],
    )
    offenders = check_no_dangling_signal_nets(arch, bom).offenders
    assert len(offenders) == 1
    enriched = offenders[0]
    assert " -- " in enriched  # the topology context really fired
    lead = enriched.split(" -- ")[0]
    errors = ["9.15 no dangling signal nets: 1 signal net(s) wire a single pin"]
    legacy = _commit_rejection_signature({"errors": errors, "offenders": [lead]})
    modern = _commit_rejection_signature({"errors": errors, "offenders": [enriched]})
    assert legacy == modern


# ---------- KC-VKUT5H A3: one-clean-slate bounded-continuation state machine ----------


class _RaisingClient:
    """Raises the configured exception on every completion call."""

    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

        class _G:
            def status(self):
                return {"spent_total_usd": 0.0}

        self.guard = _G()

    def chat(
        self,
        messages,
        max_tokens=4096,
        temperature=0.2,
        progress=None,
        meta_ctx=None,
        reasoning=None,
        reasoning_guard=None,
        collection_bounds=(),
        response_format=None,
    ):
        self.calls += 1
        raise self.exc


def test_provider_failure_is_terminal_and_not_sent_through_json_recovery(tmp_path):
    client = _RaisingClient(requests.exceptions.HTTPError("402 Payment Required"))
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert last["failure_kind"] == "provider_request_rejected"
    assert client.calls == 1  # terminal: NO serialization retry, NO re-parse


def test_transport_failure_is_terminal_and_not_sent_through_json_recovery(tmp_path):
    client = _RaisingClient(requests.exceptions.ConnectionError("connection reset"))
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "failed"
    last = res["results"][-1]
    assert last["failure_kind"] == "transport_connection"
    assert client.calls == 1


def test_budget_exceeded_propagates_and_is_not_classified(tmp_path):
    from kicraft.server.spend_guard import BudgetExceeded

    class _BrokeClient(_RaisingClient):
        def __init__(self):
            super().__init__(BudgetExceeded("run budget exhausted"))

    with pytest.raises(BudgetExceeded):
        run_session(tmp_path, "a USB-powered LED", ["intent"], client=_BrokeClient())


def test_response_policy_falls_back_for_mock_clients():
    from kicraft.server.config import StageResponsePolicy
    from kicraft.server.stage_runtime import _response_policy

    # a settings-less mock client: floored normal cap, no reasoning control
    # (no design_reasoning), the fixed serialization cap, one serialization retry
    pol = _response_policy(object(), "bom", 4096)
    assert isinstance(pol, StageResponsePolicy)
    assert pol.normal_max_tokens == 16384  # caller 4096 floored up for bom
    assert pol.normal_reasoning is None  # no .s -> no reasoning control
    assert pol.serialization_max_tokens == 32768
    assert pol.serialization_retries == 1
    assert [bound.field for bound in pol.collection_bounds] == [
        "groups",
        "arrays",
        "assumptions",
        "substitutions",
    ]
    assert pol.collection_bounds[0].total == 64
    assert pol.collection_bounds[0].per_group == 64
    assert [bound.total for bound in pol.collection_bounds[1:]] == [100, 32, 32]
    # a HIGHER caller cap is preserved (never floored down)
    assert _response_policy(object(), "bom", 20000).normal_max_tokens == 20000

    # a settings object WITH the policy method drives the values
    class _S:
        def design_stage_policy(self, stage, normal_max_tokens):
            return StageResponsePolicy(normal_max_tokens, {"enabled": False}, 12345, 1)

    class _C:
        s = _S()

    pol2 = _response_policy(_C(), "bom", 4096)
    assert pol2.serialization_max_tokens == 12345
    assert pol2.normal_reasoning == {"enabled": False}


def test_review_candidate_captures_forensics_without_committing(tmp_path):
    state_path = tmp_path / ".kicraft" / "state.json"
    events = []
    result = stage_driver_mod.drive_stage(
        _ScriptedClient([_ok_intent_reply()]),
        "intent",
        "a USB-powered LED",
        state_path,
        tmp_path,
        progress=events.append,
        review_before_commit=True,
    )

    assert result["needs_review"] is True
    assert result["commit_ok"] is False
    assert result["slot"]["project_stem"] == "USB_LED"
    assert result["debug_context"]["raw_response"] == _OK_INTENT
    assert result["debug_context"]["base_messages"][1]["role"] == "user"
    assert result["debug_context"]["response_schema"]
    assert result["debug_context"]["response_format"]
    assert events[-2]["kind"] == "candidate_review"
    assert events[-1]["kind"] == "stage_usage"
    assert events[-1]["status"] == "awaiting_review"
    assert events[-1]["stage_drive_id"] == result["stage_drive_id"]
    assert events[-1]["first_draft_accepted"] is None
    assert not state_path.exists()


def test_early_design_question_defaults_without_parking(tmp_path):
    question = {
        "text": json.dumps(
            {
                "questions": [
                    {
                        "text": "Which op amp?",
                        "stage": "intent",
                        "options": ["Rail-to-rail", "Dual supply"],
                        "blocking": True,
                    }
                ]
            }
        ),
        "reasoning": "",
        "finish_reason": "stop",
        "cost_usd": 0.0,
    }
    client = _ScriptedClient([question, _ok_intent_reply()])

    result = run_session(tmp_path, "an op-amp board", ["intent"], client=client)

    assert result["status"] == "ok"
    assert len(client.calls) == 2
    assert not json.loads((tmp_path / ".kicraft" / "state.json").read_text())["open_questions"]


def test_explicit_false_parks_an_early_stage_despite_a_redrive_instruction(tmp_path):
    question = {
        "text": json.dumps(
            {
                "questions": [
                    {
                        "text": "Which op amp?",
                        "stage": "intent",
                        "options": ["Rail-to-rail", "Dual supply"],
                        "blocking": True,
                    }
                ]
            }
        ),
        "reasoning": "",
        "finish_reason": "stop",
        "cost_usd": 0.0,
    }
    client = _ScriptedClient([question])

    result = run_session(
        tmp_path,
        "an op-amp board",
        ["intent"],
        client=client,
        answers=[{"text": "Earlier decision", "answer": "retained"}],
        instruction="Re-drive the stage.",
        auto_default_questions=False,
    )

    assert result["status"] == "awaiting_input"
    assert result["questions"][0]["text"] == "Which op amp?"
    assert len(client.calls) == 1


def test_complete_instruction_suppresses_repeated_blocking_question(tmp_path):
    question = {
        "text": json.dumps(
            {
                "questions": [
                    {
                        "text": "Which input contract?",
                        "stage": "intent",
                        "options": ["15 V / 3 A", "20 V / 5 A"],
                        "blocking": True,
                    }
                ]
            }
        ),
        "reasoning": "",
        "finish_reason": "stop",
        "cost_usd": 0.0,
    }
    client = _ScriptedClient([question, _ok_intent_reply()])
    result = run_session(
        tmp_path,
        "USB-PD input",
        ["intent"],
        client=client,
        instruction="Use a 15 V / 3 A USB-PD input contract.",
    )
    assert result["status"] == "ok"
    assert len(client.calls) == 2


def test_review_question_does_not_persist_open_questions(tmp_path):
    state_path = tmp_path / ".kicraft" / "state.json"
    raw = json.dumps(
        {
            "questions": [
                {
                    "text": "Which supply voltage?",
                    "stage": "intent",
                    "blocking": True,
                    "material": True,
                    "options": ["3.3 V", "5 V"],
                }
            ]
        }
    )
    result = stage_driver_mod.drive_stage(
        _ScriptedClient([{"text": raw, "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0}]),
        "intent",
        "an LED board",
        state_path,
        tmp_path,
        review_before_commit=True,
    )

    assert result["needs_input"] is True
    assert result["questions"][0]["text"] == "Which supply voltage?"
    assert result["debug_context"]["raw_response"] == raw
    assert not state_path.exists()


@pytest.mark.parametrize("route", ["normal", "serialization", "repair", "review"])
def test_material_questions_park_the_typed_intent(tmp_path, monkeypatch, route):
    brief = "Read an external analog sensor over a BNC jack; no microcontroller on this board."
    obligation = {"kind": "external_analog_source", "original_obligation_id": "sensor-output"}
    questions = [
        {
            "text": f"What {parameter} should the board support?",
            "stage": "intent",
            "blocking": True,
            "material": True,
            "options": options,
        }
        for parameter, options in [
            ("sensor voltage", ["0–5 V", "0–10 V"]),
            ("source impedance", ["100 Ω", "10 kΩ"]),
            ("sample rate", ["100 Hz", "1 kHz"]),
            ("measurement error", ["1 mV", "10 mV"]),
            ("power sequencing", ["Sensor can stay on", "Sensor and board power off together"]),
        ]
    ]
    draft = {
        "goal": brief,
        "project_stem": "BNC_SENSOR",
        "constraints": ["BNC jack", "No microcontroller"],
        "obligations": [obligation],
        "questions": questions,
    }
    replies = []
    if route == "serialization":
        replies.append(_bad_reply('{"goal":', finish_reason="length"))
    elif route == "repair":
        replies.append(_ok_intent_reply())
        monkeypatch.setattr(
            stage_driver_mod,
            "diagnose_stage",
            lambda *args, **kwargs: [
                StageDiagnostic(
                    code="intent_named_part_omitted",
                    severity="repair_required",
                    message="The interpretation omitted the BNC jack.",
                    evidence=["BNC jack"],
                    detector_version=1,
                )
            ],
        )
    client = _ScriptedClient([*replies, _bad_reply(json.dumps(draft))])
    if route == "repair":
        client.s = Settings(api_key="test", stage_semantics="repair")
    state_path = tmp_path / ".kicraft" / "state.json"

    result = stage_driver_mod.drive_stage(
        client, "intent", brief, state_path, tmp_path,
        auto_default_questions=False, review_before_commit=route == "review",
    )

    assert result["needs_input"] and not result["commit_ok"] and "slot" not in result
    partial = result["partial_intent"]
    assert partial["project_stem"] == "BNC_SENSOR"
    assert partial["constraints"] == ["BNC jack", "No microcontroller"]
    assert partial["obligations"][0] == obligation
    assert "questions" not in partial
    assert [q["text"] for q in result["questions"]] == [q["text"] for q in questions]
    assert all(q["answer"] is None for q in result["questions"])
    if route == "review":
        assert not state_path.exists()
    else:
        saved = json.loads(state_path.read_text())
        assert not saved.get("intent") and not saved.get("project_stem")
        assert saved["partial_intent"] == partial
        assert saved["open_questions"] == result["questions"]


@pytest.mark.parametrize("replacement", ["questions-only", "commit"])
def test_next_intent_outcome_clears_the_parked_draft(tmp_path, replacement):
    brief = "a USB-powered LED"
    state_path = tmp_path / ".kicraft" / "state.json"
    question = {
        "text": "What current must the USB input support?",
        "stage": "intent",
        "material": True,
        "blocking": True,
        "options": ["100 mA", "500 mA"],
        "answer": None,
    }
    parked = {**json.loads(_OK_INTENT), "goal": "A parked USB LED interpretation"}
    _attach_questions(state_path, "intent", [question], partial_intent=parked)

    if replacement == "questions-only":
        new_question = {**question, "text": "What maximum USB current may this board draw?"}
        reply = _bad_reply(json.dumps({"questions": [new_question]}))
    else:
        reply = _ok_intent_reply()
    result = stage_driver_mod.drive_stage(
        _ScriptedClient([reply]), "intent", brief, state_path, tmp_path,
        answers=[{"text": question["text"], "answer": "100 mA"}],
    )

    saved = json.loads(state_path.read_text())
    assert not saved.get("partial_intent")
    if replacement == "questions-only":
        assert result["needs_input"] and "partial_intent" not in result
        pending, = saved["open_questions"]
        assert pending["text"] == new_question["text"] and pending["answer"] is None
        assert not saved.get("intent")
    else:
        assert result["commit_ok"] and saved["intent"]["goal"] == brief
        assert not saved["open_questions"]


@pytest.mark.parametrize(
    "review,answers,instruction,reconcile,needs_input",
    [
        pytest.param(False, None, None, False, False, id="noninteractive-default"),
        pytest.param(
            True,
            [{"text": "Which supply voltage?", "answer": "5 V"}],
            None,
            False,
            True,
            id="answered-review",
        ),
        pytest.param(
            True, None, "Use 5 V; do not ask again.", False, True, id="instructed-review"
        ),
        pytest.param(True, None, None, False, True, id="interactive-clarification"),
        pytest.param(
            False,
            [{"text": "Which supply voltage?", "answer": "5 V"}],
            "Use the supplied answers.",
            True,
            True,
            id="reconcile-after-answer",
        ),
        pytest.param(True, None, "Use defaults.", True, True, id="reconcile-review"),
    ],
)
def test_semantic_repair_questions_follow_primary_disposition(
    tmp_path, monkeypatch, review, answers, instruction, reconcile, needs_input
):
    # Isolate the question transition from individual semantic detectors: a valid
    # candidate needs repair, and the repair provider asks rather than repairing.
    monkeypatch.setattr(
        stage_driver_mod,
        "diagnose_stage",
        lambda *args, **kwargs: [
            StageDiagnostic(
                code="intent_named_part_omitted",
                severity="repair_required",
                message="An explicit part needs clarification.",
                evidence=["LED"],
                detector_version=1,
            )
        ],
    )
    question = {
        "text": "Which supply voltage?",
        "stage": "intent",
        "blocking": True,
        "options": ["3.3 V", "5 V"],
    }
    if reconcile:
        question["reconcile_target"] = "bom"
    client = _ScriptedClient(
        [
            _ok_intent_reply(),
            {
                "text": json.dumps({"questions": [question]}),
                "reasoning": "",
                "finish_reason": "stop",
                "cost_usd": 0.0,
            },
        ]
    )
    client.s = Settings(api_key="test", stage_semantics="repair")
    state_path = tmp_path / ".kicraft" / "state.json"
    events = []
    result = stage_driver_mod.drive_stage(
        client,
        "intent",
        "a USB-powered LED",
        state_path,
        tmp_path,
        answers=answers,
        instruction=instruction,
        review_before_commit=review,
        progress=events.append,
    )

    assert result.get("needs_input", False) is needs_input
    assert bool([event for event in events if event["kind"] == "question"]) is needs_input
    if needs_input:
        assert result["questions"][0]["text"] == question["text"]
        assert result["questions"][0]["reconcile_target"] == ("bom" if reconcile else None)
        assert result["commit_ok"] is False
    else:
        # The recoverable question is not a replacement slot or an extra repair.
        assert "questions" not in result["slot"]
        assert result["commit_ok"] is (not review)
    if review:
        assert not state_path.exists()
    elif not needs_input:
        state = json.loads(state_path.read_text())
        assert not state.get("open_questions")


def test_deterministic_endpoint_assertion_ignores_sheets_without_pins():
    from kicraft.server.stage_work_units import _assert_deterministic_endpoints

    prompt_state = {
        "bom": {
            "parts": [
                {"ref": "H1", "sheet": "MOUNTING STRUCTURE"},
                {"ref": "U1", "sheet": "MAIN"},
            ]
        },
        "architecture": {
            "inter_sheet_nets": [
                {
                    "name": "GND",
                    "endpoints": [{"sheet": "MOUNTING STRUCTURE", "direction": "passive"}],
                },
                {"name": "SIG", "endpoints": [{"sheet": "MAIN", "direction": "output"}]},
            ]
        },
    }
    # A pinless mechanical sheet cannot carry an assignment, so its endpoint is
    # ignored; a sheet with wireable pins and no assignment still fails.
    with pytest.raises(ValueError, match="MAIN:SIG") as excinfo:
        _assert_deterministic_endpoints((), prompt_state, {}, {"H1": (), "U1": ("1",)})
    assert "MOUNTING STRUCTURE" not in str(excinfo.value)


def test_endpoint_assertion_ignores_power_nets():
    from kicraft.server.stage_work_units import _assert_deterministic_endpoints

    prompt_state = {
        "bom": {"parts": [{"ref": "U1", "sheet": "MAIN"}]},
        "architecture": {
            "inter_sheet_nets": [
                {"name": "VCC_5V", "endpoints": [{"sheet": "MAIN", "direction": "output"}]},
                {"name": "SIG", "endpoints": [{"sheet": "MAIN", "direction": "output"}]},
            ]
        },
    }
    # Power crosses via global symbols, not a wiring assignment (§9.14 exempts it
    # too); a signal net with no carrying assignment still fails.
    with pytest.raises(ValueError, match="MAIN:SIG") as excinfo:
        _assert_deterministic_endpoints((), prompt_state, {}, {"U1": ("1",)})
    assert "VCC_5V" not in str(excinfo.value)


def test_work_unit_capability_refusal_never_drops_schema(tmp_path):
    from kicraft.server.proposal_runtime import ProposalFailure, ProposalRuntime

    state = {"architecture": {"sheets": [{"name": "A"}]}}
    client = _ScriptedClient([requests.exceptions.HTTPError("400 response_format unsupported")])
    runtime = ProposalRuntime(lambda: client, tmp_path, "passive board", progress=None,
                              run_id=None, max_tokens=4096, max_retries=2,
                              attempt_observer=None, core_defaults=None)
    unit = StageWorkUnit("bom-s000", "bom", "A")
    with pytest.raises(ProposalFailure) as caught:
        runtime.request("bom", scope=unit.unit_id, schema={}, context={}, unit=unit, prompt_state=state)
    assert caught.value.failure_kind == "provider_response_format_rejected"
    call, = client.calls
    assert call["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("bad_fields", [
    {"options": []},
    {"text": "  "},
    {"answer": "12 V"},
    {"default_applied": "12 V"},
    {"decision_id": "battery-voltage"},
])
def test_decode_does_not_demote_malformed_blocking_question(bad_fields):
    from types import SimpleNamespace

    facts = stage_driver_mod.ProviderFacts(
        raw=json.dumps({"questions": [{
            "text": "Battery voltage?", "stage": "intent", "blocking": True,
            "options": ["5 V", "12 V"], **bad_fields,
        }]}),
        finish="stop", rounds=None, tool_calls=None, cost_usd=0.0, had_content=True,
        loop_detected=False, collection_limit=None, loop_abort_reason=None, collection_counts={},
    )
    outcome = stage_driver_mod.decode_stage_response(
        SimpleNamespace(stage="intent", prompt_state={}), facts
    )
    assert outcome.kind == "recoverable_failure"
    assert outcome.payload["failure_kind"] == "invalid_schema"


@pytest.mark.parametrize("diagnostic,expected", [
    ({"code": "unsupported_recipe_endpoint"}, "contract_rejected"),
    (None, "invalid_schema"),
])
def test_decode_splits_contract_rejections_from_bad_provider_json(
    monkeypatch, diagnostic, expected
):
    """The label split is exactly 'did a contract attach a diagnostic'.

    A recipe/semantic contract refusing a schema-clean candidate is not the
    provider failing to produce JSON, and the durable failure_kind must say so.
    """
    from types import SimpleNamespace

    from kicraft.server.stage_contracts import StageSchemaError

    def boom(*_args, **_kwargs):
        raise StageSchemaError("unsupported_recipe_endpoint: no compatible port",
                               diagnostic=diagnostic)

    monkeypatch.setattr(stage_driver_mod, "_normalize_stage_response", boom)
    facts = stage_driver_mod.ProviderFacts(
        raw='{"sheets": []}', finish="stop", rounds=None, tool_calls=None,
        cost_usd=0.0, had_content=True, loop_detected=False,
        collection_limit=None, loop_abort_reason=None, collection_counts={},
    )
    outcome = stage_driver_mod.decode_stage_response(
        SimpleNamespace(stage="architecture", prompt_state={}), facts
    )
    assert outcome.payload["failure_kind"] == expected
    assert outcome.payload["schema_error"].startswith("unsupported_recipe_endpoint")


# --------------------------------------------------------------------------- #
# Correction-ladder arms (docs/plans/architecture-contract-correction-ladder.md)
# --------------------------------------------------------------------------- #
def _ladder_client(replies, **overrides):
    """A scripted client whose settings carry one KICRAFT_CONTRACT_LADDER arm."""
    client = _ScriptedClient(replies)
    client.s = Settings(api_key="test", **overrides)
    return client


def _bad_reply(text, finish_reason="stop"):
    return {"text": text, "reasoning": "", "finish_reason": finish_reason, "cost_usd": 0.0}


def _rungs(client):
    """The call modes the drive actually spent, in order."""
    return ["serialization" if call["serialization"] else "normal" for call in client.calls]


def test_ladder_stock_spends_serialization_then_one_terminal_clean_slate(tmp_path):
    client = _ladder_client([_bad_reply("not json at all")] * 4)
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    # 3 calls: draft, dedicated serialization, one clean-slate escape whose
    # rejection is terminal by policy whatever the nominal budget allows.
    assert _rungs(client) == ["normal", "serialization", "normal"]
    assert result["results"][-1]["failure_kind"] == "invalid_json"


def test_ladder_no_serialization_spends_only_preserving_corrections(tmp_path):
    client = _ladder_client([_bad_reply("not json at all")] * 4, contract_ladder="no_serialization")
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert _rungs(client) == ["normal", "normal", "normal"]
    assert all(call["reasoning"] == {"enabled": False} for call in client.calls[1:])
    assert result["results"][-1]["failure_kind"] == "invalid_json"


def _contract_rejecting_normalizer(codes):
    """Patch the normalizer to reject each reply with the next diagnostic code."""
    from kicraft.server.stage_contracts import StageSchemaError

    seen = {"n": 0}

    def boom(*_args, **_kwargs):
        code = codes[min(seen["n"], len(codes) - 1)]
        seen["n"] += 1
        raise StageSchemaError(
            f"{code}: deterministic contract refused the candidate",
            diagnostic={"code": code, "message": f"{code} at rung {seen['n']}", "evidence": []},
        )

    return boom


def test_ladder_signature_continues_when_the_contract_defect_changed(tmp_path, monkeypatch):
    replies = [_bad_reply("{}")] * 5

    stock = _ladder_client(replies)
    monkeypatch.setattr(
        stage_driver_mod, "_normalize_stage_response", _contract_rejecting_normalizer(["a", "b", "c"])
    )
    run_session(tmp_path / "stock", "a USB-powered LED", ["intent"],
                max_retries=3, client=stock)
    # A design-contract refusal whose defect set changed now earns preserving corrections on its
    # own: this replay changes once (a -> c) and then repeats c, so it earns one round and stops —
    # 4 calls where it used to stop at 3. Every other failure lane keeps its stock ceiling.
    assert _rungs(stock) == ["normal", "serialization", "normal", "normal"]
    assert len(stock.calls) == 4

    monkeypatch.setattr(
        stage_driver_mod,
        "_normalize_stage_response",
        _contract_rejecting_normalizer(["a", "b", "c", "d"]),
    )
    signature = _ladder_client(replies, contract_ladder="signature")
    result = run_session(
        tmp_path / "sig", "a USB-powered LED", ["intent"], max_retries=3, client=signature
    )
    # A clean-slate response that failed on a different diagnostic is progress:
    # the drive keeps correcting (never a second escape), to the call budget.
    assert _rungs(signature) == ["normal", "serialization", "normal", "normal"]
    assert result["failure_kind"] == "contract_rejected"


def test_ladder_signature_keeps_a_repeated_contract_defect_terminal(tmp_path, monkeypatch):
    client = _ladder_client([_bad_reply("{}")] * 5, contract_ladder="signature")
    monkeypatch.setattr(
        stage_driver_mod, "_normalize_stage_response", _contract_rejecting_normalizer(["a", "b", "b"])
    )
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert len(client.calls) == 3
    assert result["results"][-1]["failure_kind"] == "contract_rejected"


def test_ladder_signature_never_rescues_a_diagnostic_free_parse_failure(tmp_path):
    # invalid_json/truncated_json carry no diagnostic identity, so the escape
    # stays terminal whatever the modality.
    client = _ladder_client([_bad_reply("not json at all")] * 4, contract_ladder="signature")
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert len(client.calls) == 3
    assert result["results"][-1]["failure_kind"] == "invalid_json"


def test_ladder_full_feedback_repeats_every_diagnostic_from_the_drive(tmp_path, monkeypatch):
    replies = [_ok_intent_reply(), _ok_intent_reply(), _ok_intent_reply()]
    client = _ladder_client(replies, contract_ladder="full_feedback")
    calls = {"n": 0}

    def fake_commit(stage, slot, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return False, {"errors": ["§9.15 dangling signal nets"], "offenders": []}
        if calls["n"] == 2:
            return False, {"errors": ["§9.17 two-terminal self-short"], "offenders": []}
        return True, {"ok": True}

    monkeypatch.setattr(stage_driver_mod, "commit_stage", fake_commit)
    result = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert result["status"] == "ok"



def test_an_aggregate_refusal_is_identified_by_its_member_defects():
    """A refusal naming several defects compares by its members, whichever shape wrote them.

    `_derive_intent_payload` stores an aggregate's members under `findings`; artifacts written
    before that field existed carry the same rows in `evidence` as bare dicts. The rejection
    signature, the per-class counts and the ``full_feedback`` text all read through
    `_diagnostic_member_rows`, so the two shapes must give one identity -- otherwise a *changed*
    defect set looks like a repeated one and the `signature` arm stops correcting exactly when
    the draft is making progress (live runs KC-HPD3YF, KC-P4E2PH).
    """
    from kicraft.server.stage_runtime import (
        _diagnostic_codes,
        _diagnostic_member_rows,
        _schema_rejection_signature,
    )

    members = [
        {"code": "unknown_part_refused", "message": "requirement 'jack' (dc005) declares no interface"},
        {"code": "unsupported_lowerer_contract", "message": "led does not implement 'LTST-C190KGKT'"},
    ]
    written_now = {
        "code": "multiple_intent_contracts",
        "severity": "repair_required",
        "message": "two defects",
        "evidence": [f"{m['code']}: {m['message']}" for m in members],
        "findings": members,
    }
    written_before = {
        "code": "multiple_intent_contracts",
        "message": "two defects",
        "evidence": members,
    }
    for row in (written_now, written_before):
        assert _diagnostic_codes(row) == [
            "multiple_intent_contracts",
            "unknown_part_refused",
            "unsupported_lowerer_contract",
        ]
    assert _schema_rejection_signature("contract_rejected", written_now) == (
        _schema_rejection_signature("contract_rejected", written_before)
    )

    # One defect traded for another is progress, and the identity has to say so.
    changed = {
        "code": "multiple_intent_contracts",
        "severity": "repair_required",
        "message": "one defect",
        "findings": [
            {"code": "conflicting_port_binding", "message": "port 'gnd' of 'reg' already bound"},
        ],
    }
    assert _schema_rejection_signature("contract_rejected", changed) != (
        _schema_rejection_signature("contract_rejected", written_now)
    )
    assert len(_diagnostic_member_rows(written_now)) == 3


def test_unstated_dc_input_does_not_invent_a_screw_terminal(tmp_path):
    brief = (
        "An ESP32-C3 module actuator driver: a DRV8833 dual H-bridge, an 18 V DC input, "
        "two JST-XH connectors, and a secondary status LED."
    )
    intent = {
        "goal": brief,
        "constraints": ["18 V DC input", "two JST-XH connectors"],
        "named_parts": ["ESP32-C3", "DRV8833", "JST-XH"],
        "inferred_expertise": "intermediate",
        "assumptions": [],
        "obligations": [
            {
                "kind": "physical",
                "original_obligation_id": "mcu",
                "component_class": "microcontroller",
            },
            {
                "kind": "physical",
                "original_obligation_id": "jst",
                "component_class": "jst-xh-connector",
            },
            {
                "kind": "quantity",
                "original_obligation_id": "jst_count",
                "subject": "JST-XH connectors",
                "minimum": 2,
            },
            {
                "kind": "quantitative",
                "original_obligation_id": "vin",
                "quantity": "input voltage",
                "relation": "equal",
                "value": 18.0,
                "unit": "V DC",
            },
        ],
        "project_stem": "ESP32_ACTUATOR_DRIVER",
    }
    client = _ScriptedClient(
        [{"text": json.dumps(intent), "reasoning": "", "finish_reason": "stop", "cost_usd": 0.0}]
    )
    client.s = Settings(api_key="test")

    result = run_session(tmp_path, brief, ["intent"], client=client)

    assert result["status"] == "ok"
    slot = json.loads((tmp_path / ".kicraft" / "state.json").read_text())["intent"]
    assert {row["component_class"] for row in slot["obligations"] if row["kind"] == "physical"} == {
        "microcontroller", "jst-xh-connector",
    }
    assert not slot["assumptions"]
    supply, = [row for row in slot["evidence"]["quantities"]
               if row["subject"] == "input-voltage" and row["strength"] == "required"]
    assert supply["values"] == [18.0]
    span = supply["source"]
    assert brief[span["start"]:span["end"]] == span["text"]
    assert len(client.calls) == 1



def test_decision_budget_counts_only_dispatchable_calls(tmp_path, monkeypatch):
    from kicraft.server import decision_layer
    from kicraft.server.spend_guard import SpendGuard

    question = decision_layer.Question(key="q", prompt="Question?", kind="noul")
    reserved = []
    reserve_call = lambda: reserved.append(True) or True
    monkeypatch.setattr(decision_layer, "_api_key", lambda: "")
    with pytest.raises(decision_layer.DecisionUnavailable):
        decision_layer.decide({}, [question], reserve_call=reserve_call)
    monkeypatch.setattr(decision_layer, "_api_key", lambda: "test")
    with pytest.raises(decision_layer.DecisionUnavailable):
        decision_layer.decide({}, [question], guard=object(), reserve_call=reserve_call)
    assert not reserved

    guard = SpendGuard(Settings(api_key="test", ledger_path=tmp_path / "decisions.db"))
    posts = []

    class Session:
        def post(self, *args, **kwargs):
            posts.append(True)
            return type("Response", (), {
                "status_code": 200,
                "json": lambda self: {"answers": {}, "usage": {"cost": 0.001}},
            })()

    decision_layer.decide({}, [question], guard=guard, session=Session(), reserve_call=reserve_call)
    assert len(reserved) == len(posts) == 1
    with pytest.raises(decision_layer.DecisionUnavailable, match="budget exhausted"):
        decision_layer.decide({}, [question], guard=guard, session=Session(), reserve_call=lambda: False)
    assert len(posts) == 1
    assert guard.status()["reserved_exposure_usd"] == 0


def _current_sense_inputs():
    brief = (
        "A single-channel current-sense board using TLV9062, a 12 V DC barrel jack, "
        "a 4-pin JST connector, a power LED and a reset button."
    )
    intent = {
        "goal": brief,
        "named_parts": ["TLV9062", "JST"],
        "obligations": [
            {"kind": "physical", "original_obligation_id": name, "component_class": kind}
            for name, kind in (("jack", "barrel-jack"), ("jst", "jst-connector"),
                               ("led", "led"), ("button", "push-button"), ("amp", "op-amp"))
        ] + [
            {"kind": "quantitative", "original_obligation_id": "pin-count",
             "quantity": "connector pins", "relation": "equal", "value": 4, "unit": "pins"},
            {"kind": "quantitative", "original_obligation_id": "input",
             "quantity": "dc input voltage", "relation": "equal", "value": 12, "unit": "V"},
        ],
    }
    return brief, intent


def test_current_sense_reuses_reviewed_blocks_after_obligation_renaming(tmp_path):
    from kicraft.server.stage_work_units import probe_architecture_construction

    brief, intent = _current_sense_inputs()
    results = []
    for rename in ("", "variant-"):
        state = {"intent": {**intent, "obligations": [
            {**row, "original_obligation_id": rename + row["original_obligation_id"]}
            for row in intent["obligations"]
        ]}}
        if rename:
            rows = state["intent"]["obligations"]
            index = next(i for i, row in enumerate(rows) if row["original_obligation_id"] == "variant-amp")
            rows[index] = {
                "kind": "conversion", "original_obligation_id": "variant-signal-conditioning",
                "input_kind": "current-sense signal", "output_kind": "conditioned current-sense signal",
                "behavior": "Condition the current-sense signal for downstream use.",
            }
            rows.reverse()
        from kicraft.design.supported_architecture import supported_architecture_intent, supported_functional_spec
        from kicraft.server.stage_contracts import _normalize_stage_response

        raw_spec = supported_functional_spec(state["intent"], brief=brief)
        assert raw_spec is not None
        state["functional_spec"], _ = _normalize_stage_response("functional_spec", raw_spec, state)
        raw_architecture = supported_architecture_intent(state["intent"], state["functional_spec"], brief=brief)
        assert raw_architecture is not None
        state["architecture"], _ = _normalize_stage_response("architecture", raw_architecture, state)
        obligation_ids = {row["original_obligation_id"] for row in state["intent"]["obligations"]}
        assert {row["original_obligation_id"] for row in state["architecture"]["obligations"]} == obligation_ids
        bom = probe_architecture_construction(state, project_root=tmp_path)
        parts = {p["ref"]: p for p in bom["parts"]}
        assert [p.get("mpn") for p in parts.values()].count("AP63205WU-7") == 1
        amp = next(p for p in parts.values() if p.get("mpn") == "TLV9062IDR")
        reset_switch = next(p for p in parts.values() if p.get("mpn") == "TPS22948DCKR")
        button = next(p for p in parts.values() if p.get("mpn") == "KMR232NGULCLFS")
        nets = {}
        for net in bom["connections"]:
            nets.setdefault(net["net_name"], set()).update(
                (e["ref"], e["pin"]) for e in net["endpoints"]
            )
        assert {(reset_switch["ref"], "6"), (amp["ref"], "8")} <= nets["VDD_ANALOG"]
        assert any({(button["ref"], "1"), (reset_switch["ref"], "3")} <= pins for pins in nets.values())
        results.append((nets, {p["ref"]: (p.get("mpn"), p["footprint"]) for p in parts.values()}))
    assert results[0] == results[1]


@pytest.mark.parametrize("extra", ["Use two channels.", "Use a 2.0 kHz bandwidth.",
                                   "No reset button.", "Use JST PH."])
def test_current_sense_does_not_reuse_for_unreviewed_original_brief(extra):
    from kicraft.design.supported_architecture import supported_functional_spec

    brief, intent = _current_sense_inputs()
    # Even if the Intent stage lost the extra requirement, it is in the original brief.
    assert supported_functional_spec(intent, brief=f"{brief} {extra}") is None


def test_nested_usb_compiler_diagnostic_stops_before_another_call(tmp_path, monkeypatch):
    from kicraft.server.stage_contracts import StageSchemaError

    finding = {
        "code": "usb_contract_compiler_invariant",
        "message": "Owned contact U1.24 does not match USB_DP",
        "usb_context": {
            "instance": "core", "positive_net": "USB_DP",
            "endpoints": [{"ref": "U1", "pin": "24"}],
        },
    }
    nested = {
        "code": "constructed_circuit_invalid",
        "message": "Constructed circuit did not match",
        "findings": [finding],
    }

    def refuse(*_args, **_kwargs):
        raise StageSchemaError(nested["message"], diagnostic=nested)

    monkeypatch.setattr(stage_driver_mod, "_normalize_stage_response", refuse)
    client = _ladder_client([_bad_reply("{}")], enable_name_reconciliation=False)
    result = stage_driver_mod.drive_stage(
        client, "intent", "USB device", tmp_path / "state.json", tmp_path,
    )
    assert len(client.calls) == 1
    assert not result["commit_ok"]
    assert result["failure_kind"] == finding["code"]
    state = json.loads((tmp_path / "state.json").read_text())
    status = state["stage_status"]["intent"]
    members = [member for row in status["diagnostics"]
               for member in stage_driver_mod._diagnostic_member_rows(row)]
    assert any(row.get("usb_context") == finding["usb_context"] for row in members)


@pytest.fixture
def ezbqfy():
    path = Path(__file__).parent / "fixtures/stage_reliability/kc_ezbqfy_architecture.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _ezbqfy_drafts(fixture):
    from copy import deepcopy

    first = fixture["architecture_draft"]
    drafts = [deepcopy(first)]
    for delta in fixture["draft_deltas"]:
        draft = deepcopy(first)
        amplifier = draft["requirements"][2]
        amplifier["id"] = delta["conditioner_id"]
        amplifier["exact_part"] = delta["conditioner_exact_part"]
        draft["signals"][0]["from"] = f"{amplifier['id']}.analog_out_1"
        draft["requirements"][3]["ties"].update(delta["added_header_ties"])
        drafts.append(draft)
    return drafts


def _ezbqfy_buck(draft):
    from copy import deepcopy

    corrected = deepcopy(draft)
    regulator = next(row for row in corrected["requirements"] if row["id"] == "regulator")
    regulator.update(family="ap63205-5v", exact_part="AP63205WU-7")
    del regulator["declared_ports"]
    corrected["topologies"]["POWER"] = "Reviewed 24 V DC to fixed 5 V buck conversion"
    corrected["assumptions"] = [
        next(row for row in corrected["assumptions"] if "pin 1" in row),
        "The 24 V input feeds the AP63205WU-7 5 V buck (defaulted)",
    ]
    return corrected


def test_ezbqfy_historical_drafts_cannot_compile(ezbqfy):
    from kicraft.server.stage_contracts import StageSchemaError, _normalize_stage_response

    upstream = {key: ezbqfy[key] for key in ("intent", "functional_spec")}
    drafts = _ezbqfy_drafts(ezbqfy)
    for index, draft in enumerate(drafts):
        with pytest.raises(StageSchemaError) as rejected:
            _normalize_stage_response("architecture", draft, upstream)
        expected = "unsupported_lowerer_contract" if index == 2 else "architecture_supply_exceeds_part_rating"
        assert expected in stage_driver_mod._diagnostic_codes(rejected.value.diagnostic)

    # Power-only correction passes construction, but still cannot satisfy the directed spec.
    from kicraft.design.models import Architecture, FunctionalSpec
    from kicraft.design.synthesis.validation import check_fs_connections_mapped

    slot, _ = _normalize_stage_response("architecture", _ezbqfy_buck(drafts[0]), upstream)
    check = check_fs_connections_mapped(
        FunctionalSpec.model_validate(upstream["functional_spec"]), Architecture.model_validate(slot),
    )
    assert not check.ok
    assert any(
        "HEADER_INTERFACE" in offender and "AMBIENT_LIGHT_AMPLIFIER" in offender
        and "has no reviewed external analog ingress" in offender
        for offender in check.offenders
    )


def _assert_ezbqfy_pin_topology(bom, project_root):
    from math import hypot

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint

    def part(mpn):
        group, = [row for row in bom.parts if (row.mpn or "").casefold() == mpn.casefold()]
        return group

    def lowered(role):
        group, = [row for row in bom.parts if row.lowering_role == role]
        return group

    terminal = part("WJ126V-5.0-02P-14-00A")
    buck = part("AP63205WU-7")
    amplifier = part("MCP6002-I/SN")
    sensor = part("TEMT6000X01")
    trim = part("3296W-1-103LF")
    header = part("PM254V-11-08-H85")
    inductor, = [row for row in bom.parts if row.recipe_role == "inductor"]
    net_of = {
        (endpoint.ref, endpoint.pin): net.net_name
        for net in bom.connections for endpoint in net.endpoints
    }

    def pin(group, number):
        return net_of[group.ref, str(number)]

    assert {pad for ref, pad in net_of if ref == terminal.ref} == {"1", "2"}
    assert pin(terminal, 1) == pin(buck, 2) == pin(buck, 3) == "+24V"
    assert pin(terminal, 2) == pin(buck, 4) == pin(amplifier, 4) == pin(header, 3) == "GND"
    assert pin(buck, 5) == pin(inductor, 1)
    assert pin(buck, 5) not in {"+24V", "+5V", "GND"}
    assert pin(inductor, 2) == pin(buck, 1) == pin(amplifier, 8) == pin(header, 2) == "+5V"
    assert "+24V" not in {net for (ref, _), net in net_of.items()
                          if ref in {amplifier.ref, header.ref}}
    assert pin(sensor, 1) == "+5V"
    load, top, bottom = (lowered(role) for role in ("emitter_load", "divider_top", "divider_bottom"))
    assert pin(sensor, 2) == pin(load, 1) == pin(top, 1)
    assert pin(load, 2) == pin(trim, 1) != "GND"
    assert pin(trim, 2) == pin(trim, 3) == pin(bottom, 2) == "GND"
    assert pin(top, 2) == pin(bottom, 1) == pin(amplifier, 3)
    assert pin(amplifier, 1) == pin(amplifier, 2) == pin(header, 1) == "AMPLIFIED_LIGHT"
    assert pin(amplifier, 5) == "GND"
    assert pin(amplifier, 6) == pin(amplifier, 7)
    assert pin(amplifier, 7) not in {"+24V", "+5V", "GND", "AMPLIFIED_LIGHT"}
    assert {pad for ref, pad in net_of if ref == header.ref} == {"1", "2", "3"}
    assert sorted(nc.pin for nc in bom.no_connect_pins if nc.ref == header.ref) == list("45678")
    footprint, _ = load_footprint(pcbnew, *header.footprint.split(":"), project_root=project_root)
    pads = sorted(footprint.Pads(), key=lambda pad: int(pad.GetNumber()))
    assert [pad.GetNumber() for pad in pads] == list("12345678")
    positions = [pad.GetPosition() for pad in pads]
    assert sorted((len({pos.x for pos in positions}), len({pos.y for pos in positions}))) == [1, 8]
    spacing = [hypot(pcbnew.ToMM(b.x - a.x), pcbnew.ToMM(b.y - a.y))
               for a, b in zip(positions, positions[1:])]
    assert spacing == pytest.approx([2.54] * 7)


def test_ezbqfy_corrected_upstream_compiles_the_reviewed_circuit(ezbqfy, tmp_path):
    from copy import deepcopy

    from kicraft.design.models import Architecture, BOM
    from kicraft.design.synthesis.validation import check_composed_wiring
    from kicraft.server.stage_work_units import probe_architecture_construction

    spec = deepcopy(ezbqfy["functional_spec"])
    header, = [block for block in spec["blocks"] if block["name"] == "HEADER_INTERFACE"]
    header["purpose"] = "Expose the conditioned output through the eight-contact 0.1 inch header."
    ingress, = [row for row in spec["connections"]
                if (row["from_block"], row["to_block"]) == ("HEADER_INTERFACE", "AMBIENT_LIGHT_AMPLIFIER")]
    spec["connections"].remove(ingress)
    default, = [index for index, value in enumerate(spec["assumptions"]) if value.startswith("The header")]
    spec["assumptions"][default] = "One on-board light sensor feeds the amplifier (defaulted)"
    from kicraft.server.stage_contracts import _normalize_stage_response

    fixed = _ezbqfy_buck(_ezbqfy_drafts(ezbqfy)[0])
    upstream = {"intent": ezbqfy["intent"], "functional_spec": spec}
    slot, _ = _normalize_stage_response("architecture", fixed, upstream)
    architecture = Architecture.model_validate(slot)
    expected = {row["original_obligation_id"]: row for row in ezbqfy["intent"]["obligations"]}
    assert {row.original_obligation_id: row.model_dump(exclude_none=True)
            for row in architecture.obligations} == expected
    assert architecture.rail_voltages["+24V"] == 24
    assert architecture.rail_voltages["+5V"] == 5
    assert [selection.recipe for selection in architecture.recipe_selections] == ["ap63205-5v@3"]
    construction = probe_architecture_construction({**upstream, "architecture": slot})
    assert construction is not None
    bom = BOM.model_validate(construction)
    assert not [check for check in check_composed_wiring(architecture, bom) if not check.ok]
    _assert_ezbqfy_pin_topology(bom, tmp_path)
