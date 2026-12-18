"""Tests for the resumable-session helpers: stage math and state.json edits.

Pure functions + local state.json file ops (no OpenRouter, no pcbnew), so fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


from kicraft.server.session import (
    commit_slot,
    downstream_stages,
    null_downstream,
    read_state,
    record_answers,
    remaining_stages,
    run_session,
)


def _write_state(ws: Path, data: dict) -> None:
    (ws / ".kicraft").mkdir(parents=True, exist_ok=True)
    (ws / ".kicraft" / "state.json").write_text(json.dumps(data), encoding="utf-8")


def test_commit_slot_stamps_manual_zero_provider_snapshot(tmp_path):
    ok, result = commit_slot(tmp_path, "intent", {"goal": "Status LED board"})
    assert ok, result
    status = read_state(tmp_path)["stage_status"]["intent"]
    assert status["ok"] and status["execution_source"] == "manual"
    assert status["stage_drive_id"] == result["stage_drive_id"]
    assert status["drafts"] == status["repair_attempts"] == status["audit_calls"] == 0
    assert status["cost_usd"] == status["uncertain_exposure_usd"] == 0
    assert status["provider_ok"] is None and status["first_draft_accepted"] is None
    assert "attempts" not in status


# ---- remaining_stages (resume math) ---------------------------------------


@pytest.mark.parametrize("warnings", [[], ["Check pin choices"]])
def test_old_zip_cannot_restore_missing_board_or_unperformed_review(warnings):
    from kicraft.server.session import DESIGN_STAGES, derive_stage_statuses

    state = {"stage_status": {s: {"ok": True} for s in DESIGN_STAGES},
             "electrical_plan": {"profile": "approved"}, "artifacts": {"warnings": warnings}}
    statuses = derive_stage_statuses(state, sheets_exist=True, zip_ok=True)
    assert statuses["fab"] == "pending"
    built = derive_stage_statuses(state, sheets_exist=True, pcb_ready=True, zip_ok=True)
    assert built["electrical_review"] == "pending"
    state["electrical_plan"]["pending_requirements"] = "changed"
    state["open_questions"] = [{"stage": "architecture", "blocking": True}]
    pending = derive_stage_statuses(state, sheets_exist=True, pcb_ready=True, zip_ok=True)
    assert pending["architecture"] == "parked" and pending["fab"] == "pending"


def test_remaining_stages_from_scratch():
    assert remaining_stages({}) == ["intent", "functional_spec", "architecture", "bom", "wiring"]


def test_remaining_stages_after_intent():
    assert remaining_stages({"intent": {"goal": "x"}}) == [
        "functional_spec",
        "architecture",
        "bom",
        "wiring",
    ]


def test_remaining_stages_wiring_only_when_bom_has_no_connections():
    st = {"intent": {}, "functional_spec": {}, "architecture": {}, "bom": {"parts": [{}]}}
    assert remaining_stages(st) == ["wiring"]  # bom present but wiring not done


def test_remaining_stages_complete_when_bom_wired():
    st = {
        "intent": {},
        "functional_spec": {},
        "architecture": {},
        "bom": {"parts": [{}], "connections": [{"net_name": "VBUS"}]},
    }
    assert remaining_stages(st) == []


def test_remaining_stages_hole_reruns_the_tail():
    st = {"intent": {}, "functional_spec": {}, "bom": {"parts": []}}  # architecture missing
    assert remaining_stages(st) == ["architecture", "bom", "wiring"]


# ---- downstream_stages (edit invalidation) --------------------------------


def test_downstream_stages():
    assert downstream_stages("architecture") == ["bom", "wiring"]
    assert downstream_stages("intent") == ["functional_spec", "architecture", "bom", "wiring"]
    assert downstream_stages("wiring") == []
    assert downstream_stages("nope") == []


# ---- null_downstream (edit-and-rerun consistency) -------------------------


def test_null_downstream_clears_slots_and_questions(tmp_path):
    _write_state(
        tmp_path,
        {
            "intent": {"goal": "x"},
            "functional_spec": {"blocks": []},
            "architecture": {"sheets": []},
            "bom": {"parts": [{"ref": "R1"}]},
            "open_questions": [{"text": "q", "stage": "bom"}, {"text": "k", "stage": "intent"}],
        },
    )
    cleared = null_downstream(tmp_path, "functional_spec")
    assert cleared == ["architecture", "bom", "wiring"]
    sj = read_state(tmp_path)
    assert sj["architecture"] is None and sj["bom"] is None  # downstream nulled
    assert sj["intent"] == {"goal": "x"}  # upstream untouched
    assert [q["stage"] for q in sj["open_questions"]] == ["intent"]  # downstream qs dropped


def test_null_downstream_of_bom_clears_only_wiring(tmp_path):
    _write_state(
        tmp_path,
        {
            "bom": {
                "parts": [{"ref": "R1"}],
                "connections": [{"net_name": "N"}],
                "no_connect_pins": [{"ref": "R1", "pin": "1"}],
            }
        },
    )
    assert null_downstream(tmp_path, "bom") == ["wiring"]
    sj = read_state(tmp_path)
    assert sj["bom"]["parts"] == [{"ref": "R1"}]  # bom parts kept
    assert sj["bom"]["connections"] == []  # wiring data cleared
    assert sj["bom"]["no_connect_pins"] == []


def test_bom_invalidation_preserves_compiler_wires_but_requires_wiring(tmp_path):
    state = {
        "intent": {}, "functional_spec": {}, "architecture": {},
        "bom": {
            "parts": [{"ref": "U1"}, {"ref": "R1"}],
            "connections": [
                {"net_name": "VCC", "endpoints": [
                    {"ref": "U1", "pin": "1"}, {"ref": "R1", "pin": "1"}
                ]},
            ],
            "lowerer_ownership": [{"ref": "U1", "pin": "1", "net": "VCC"}],
        },
        "stage_status": {"wiring": {"ok": True}},
    }
    _write_state(tmp_path, state)
    assert null_downstream(tmp_path, "bom") == ["wiring"]
    saved = read_state(tmp_path)
    assert saved["bom"]["connections"] == [
        {"net_name": "VCC", "endpoints": [{"ref": "U1", "pin": "1"}]}
    ]
    assert saved["wiring_complete"] is False
    assert remaining_stages(saved) == ["wiring"]
    assert derive_stage_statuses(saved)["wiring"] == "pending"
    assert derive_stage_statuses(saved, sheets_exist=True, pcb_ready=True, zip_ok=True)["fab"] == "pending"


def test_legacy_and_explicit_wiring_completion():
    state = {
        "intent": {}, "functional_spec": {}, "architecture": {},
        "bom": {"connections": [{"net_name": "VCC", "endpoints": [{"ref": "U1", "pin": "1"}]}]},
    }
    # Legacy projects without a marker or status retain their historical meaning.
    assert remaining_stages(state) == []
    assert derive_stage_statuses(state)["wiring"] == "done"
    state["wiring_complete"] = False
    state["stage_status"] = {"wiring": {"ok": True}}
    assert remaining_stages(state) == ["wiring"]
    assert derive_stage_statuses(state)["wiring"] == "pending"
    state["wiring_complete"] = True
    assert remaining_stages(state) == []
    assert derive_stage_statuses(state)["wiring"] == "done"
    state["stage_status"]["wiring"] = {"ok": False}
    assert remaining_stages(state) == ["wiring"]
    assert derive_stage_statuses(state)["wiring"] == "failed"


def test_legacy_compiler_only_graph_needs_committed_wiring_status():
    state = {
        "intent": {}, "functional_spec": {}, "architecture": {},
        "bom": {
            "parts": [{"ref": "U1"}, {"ref": "R1"}],
            "connections": [{"net_name": "VCC", "endpoints": [{"ref": "U1", "pin": "1"}]}],
            "lowerer_ownership": [{"ref": "U1", "pin": "1", "net": "VCC"}],
        },
    }
    assert remaining_stages(state) == ["wiring"]
    assert derive_stage_statuses(state)["wiring"] == "pending"
    # The same compiler-only graph may be complete; only its durable historical
    # commit status distinguishes it from a partial graph in a legacy file.
    state["stage_status"] = {"wiring": {"ok": True}}
    assert remaining_stages(state) == []
    assert derive_stage_statuses(state)["wiring"] == "done"


@pytest.mark.parametrize("recipe", [
    "rp2040-minimal@1", "rp2040-minimal@2", "rp2040-minimal@3",
    "drv8833-dual-motor@1", "drv8833-dual-motor@2", "drv8833-dual-motor@3",
    "esp32-c3-mini-1-minimal@1", "esp32-c3-mini-1-h4x-minimal@1",
    "tps54331-adjustable@1", "tps54331-12v-1a@1",
])
@pytest.mark.parametrize("ownership", ["manifest", "part"])
def test_legacy_recipe_bom_requires_regeneration(recipe, ownership):
    bom = {"parts": [{"ref": "U1"}], "connections": [{"net_name": "V"}]}
    if ownership == "manifest":
        bom["recipe_ownership"] = [{"recipe": recipe}]
    else:
        bom["parts"][0]["recipe_id"] = recipe
    state = {
        "intent": {}, "functional_spec": {}, "architecture": {}, "bom": bom,
        "wiring_complete": True, "stage_status": {"bom": {"ok": True}, "wiring": {"ok": True}},
    }
    # Only the adjustable variant retains the host contract in this set.
    needs_architecture = recipe != "tps54331-adjustable@1"
    assert remaining_stages(state) == (
        ["architecture", "bom", "wiring"] if needs_architecture else ["bom", "wiring"]
    )
    statuses = derive_stage_statuses(state, sheets_exist=True, pcb_ready=True, zip_ok=True)
    assert statuses["architecture"] == ("pending" if needs_architecture else "done")
    assert statuses["bom"] == statuses["wiring"] == statuses["fab"] == "pending"


@pytest.mark.parametrize("ambiguous", [False, True])
def test_resume_discards_legacy_derived_state_before_driver(tmp_path, monkeypatch, ambiguous):

    selection = {
        "recipe": "rp2040-minimal@2", "instance": "core", "sheets": {},
        "parameters": {} if ambiguous else {"native_usb": True},
    }
    original = {
        "intent": {"goal": "keep"}, "functional_spec": {"blocks": []},
        "architecture": {"recipe_selections": [selection]},
        "bom": {"parts": [{"ref": "U1", "recipe_id": "rp2040-minimal@2"}]},
        "wiring_complete": True,
        "stage_status": {"architecture": {"ok": True}, "bom": {"ok": True}, "wiring": {"ok": True}},
    }
    _write_state(tmp_path, original)
    expected = ["architecture", "bom", "wiring"]
    assert remaining_stages(original) == expected
    def stop_at_compiler(root, brief, state, *args, **kwargs):
        assert state['architecture'] is None and state['bom'] is None
        assert state['wiring_complete'] is False
        assert state['functional_spec'] == original['functional_spec']
        return dict(status='failed', results=[], last_stage='architecture', failure_kind='refused')

    from kicraft.server import electrical_session
    monkeypatch.setattr(electrical_session, 'compile_plan', stop_at_compiler)
    result = run_session(tmp_path, '', ['wiring'])
    assert result['failure_kind'] == 'refused'
    assert read_state(tmp_path) == original


@pytest.mark.parametrize("contents", ["{broken", "[]"])
@pytest.mark.parametrize("update", ["status", "questions"])
def test_state_updates_refuse_to_overwrite_unreadable_existing_state(tmp_path, contents, update):
    from kicraft.server.stage_state_io import attach_questions, stamp_stage_status

    path = tmp_path / "state.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(RuntimeError):
        if update == "status":
            stamp_stage_status(path, "bom", False)
        else:
            attach_questions(path, "bom", [{"stage": "bom", "text": "Question?"}])
    assert path.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize("contents", ["{broken", "[]"])
def test_build_recovery_refuses_to_overwrite_unreadable_state(tmp_path, contents):
    from kicraft.server.session import write_build_recovery

    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(RuntimeError):
        write_build_recovery(tmp_path, ok=False)
    assert path.read_text(encoding="utf-8") == contents

# ---- record_answers + read_state ------------------------------------------


def test_record_answers_stamps_matching_stage(tmp_path):
    _write_state(
        tmp_path,
        {
            "open_questions": [
                {"text": "Battery?", "stage": "intent", "answer": None},
                {"text": "Other", "stage": "architecture", "answer": None},
            ]
        },
    )
    record_answers(tmp_path, "intent", [{"text": "Battery?", "answer": "LiPo 1S"}])
    qs = {q["text"]: q.get("answer") for q in read_state(tmp_path)["open_questions"]}
    assert qs["Battery?"] == "LiPo 1S"  # stamped
    assert qs["Other"] is None  # different stage untouched


def test_read_state_missing_is_empty(tmp_path):
    assert read_state(tmp_path) == {}


# ---- park -> answer -> resume, end to end with a fake LLM (no network) ------
#
# Drives the real stage-prep / stage-commit CLI subprocesses (offline,
# deterministic) but swaps the OpenRouter client for a canned-reply fake, so the
# whole question-park-and-resume loop is exercised without spending tokens.


class _FakeGuard:
    def status(self):
        return {"spent_total_usd": 0.0, "daily_remaining_usd": 5.0, "daily_ceiling_usd": 5.0}


class _FakeClient:
    def __init__(self, replies):
        self._replies = list(replies)
        self.guard = _FakeGuard()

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
        return {
            "text": self._replies.pop(0),
            "cost_usd": 0.0,
            "reasoning": "",
            "finish_reason": "stop",
        }


@pytest.mark.parametrize("relative", [False, True])
def test_run_session_defaults_direct_question_without_parking(tmp_path, monkeypatch, relative):
    brief = "a USB-powered LED"
    workspace = tmp_path / "board"
    if relative:
        monkeypatch.chdir(tmp_path)
        workspace = Path("board")
    question = json.dumps(
        {
            "questions": [
                {
                    "text": "Which battery chemistry?",
                    "stage": "intent",
                    "options": ["LiPo", "Alkaline"],
                    "blocking": True,
                }
            ]
        }
    )
    intent_slot = json.dumps(
        {
            "goal": "a USB-powered LED",
            "constraints": [],
            "named_parts": [],
            "inferred_expertise": "intermediate",
            "assumptions": ["Alkaline battery selected (defaulted)"],
            "project_stem": "USB_LED",
        }
    )
    client = _FakeClient([question, intent_slot])

    result = run_session(workspace, brief, ["intent"], client=client)

    assert result["status"] == "ok"
    state = read_state(workspace)
    assert state["intent"]["goal"] == brief
    assert state["open_questions"] == []
    assert state["stage_status"]["intent"]["ok"] is True


@pytest.mark.parametrize("blocking", [False, True])
def test_question_without_typed_draft_is_not_a_user_answer(tmp_path, blocking):
    from kicraft.server.stage_runtime import NONINTERACTIVE_DEFAULTS_INSTRUCTION
    from kicraft.design.stage_state import DESIGN_STAGES

    question = {"text": "Which voltage?", "options": ["5 V", "12 V"],
                "stage": "intent", "blocking": blocking, "material": True}
    client = _FakeClient([json.dumps({"questions": [question]})])
    result = run_session(tmp_path, "Power input", DESIGN_STAGES, client=client,
                         instruction=NONINTERACTIVE_DEFAULTS_INSTRUCTION,
                         auto_default_questions=True)
    assert result["status"] == "failed" and result["failure_kind"] == "electrical_refusal"
    assert "Which voltage?" in result["message"]
    saved = read_state(tmp_path)
    assert not saved.get("open_questions") and not saved.get("intent_answers")


@pytest.mark.parametrize("opted_in", [False, True])
def test_earlier_answer_reinterprets_only_intent_then_requests_consent(tmp_path, opted_in):
    from kicraft.design.models import ConversationState, IntentSlot, Question
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server.electrical_session import CONFIRM, digest

    _, brief, facts, _, _ = next(inventory())
    intent = IntentSlot(goal=brief, **{k: facts[k] for k in ("constraints", "named_parts", "obligations")})
    question = Question(stage="intent", blocking=True, text="What signal should be filtered?")
    state = ConversationState(intent=intent, open_questions=[question],
                              electrical_plan={"brief": digest(brief)} if opted_in else None)
    _write_state(tmp_path, state.model_dump(mode="json"))
    path = tmp_path / ".kicraft/state.json"
    before = path.read_bytes()
    client = _FakeClient([json.dumps({**intent.model_dump(mode="json"), "project_stem": "FILTER"})])
    stale = run_session(tmp_path, brief, DESIGN_STAGES, client=client,
                        answers=[{"text": "An old question", "answer": CONFIRM}])
    assert stale["failure_kind"] == "electrical_conflict" and path.read_bytes() == before
    follow_up = [
        {"text": text, "stage": "intent", "material": True, "blocking": True, "options": ["Yes", "No"]}
        for text in ("Is the source low impedance?", "Is the load high impedance?")
    ]
    parked = run_session(tmp_path, brief, DESIGN_STAGES,
                         client=_FakeClient([json.dumps({"questions": follow_up})]),
                         answers=[{"text": question.text, "answer": "Analog signal"}])
    assert parked["status"] == "awaiting_input" and len(parked["questions"]) == 1
    assert [q["text"] for q in read_state(tmp_path)["open_questions"]] == [q["text"] for q in follow_up]
    path.write_bytes(before)
    result = run_session(tmp_path, brief, DESIGN_STAGES, client=client,
                         answers=[{"text": question.text, "answer": "Analog signal"}])
    assert result["reviewed"] and result["status"] == "awaiting_input"
    assert [r["stage"] for r in result["results"]] == ["intent"]
    approval, = result["questions"]
    assert approval["text"] != question.text and CONFIRM in approval["options"]
    assert not approval["answer"]
    assert read_state(tmp_path)["open_questions"] == [approval]


@pytest.mark.parametrize("unattended", [False, True])
def test_full_session_parks_after_interpretation_before_any_circuit_draft(tmp_path, unattended):
    from kicraft.server.stage_runtime import NONINTERACTIVE_DEFAULTS_INSTRUCTION
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server.electrical_session import CONFIRM, PROFILE
    from kicraft.design.stage_state import DESIGN_STAGES

    _, brief, facts, _, _ = next(inventory())
    intent = {k: facts[k] for k in ("constraints", "named_parts", "obligations")}
    intent.update(goal="A tunable passive filter", project_stem="FILTER")
    client = _FakeClient([json.dumps(intent)])
    policy = NONINTERACTIVE_DEFAULTS_INSTRUCTION if unattended else None
    result = run_session(tmp_path, brief, DESIGN_STAGES, client=client,
                         auto_default_questions=False, instruction=policy)
    assert result["status"] == "awaiting_input" and result["reviewed"]
    question, = result["questions"]
    assert question["blocking"] and PROFILE in question["text"]
    assert not question["default_applied"] and CONFIRM in question["options"]
    state = read_state(tmp_path)
    assert not state.get("architecture") and not state.get("bom")
    assert state["open_questions"] == [question]
    reopened = run_session(tmp_path, brief, DESIGN_STAGES[1:], instruction=policy)
    assert reopened["questions"] == [question]
    assert read_state(tmp_path) == state
    answers = [{"text": question["text"], "answer": CONFIRM}]
    changed = run_session(tmp_path, brief + " at 50 ohms", ["architecture"], answers=answers)
    assert changed["failure_kind"] == "electrical_conflict"
    assert read_state(tmp_path) == state


@pytest.mark.parametrize("enabled", [True, False])
def test_automatic_preference_keeps_choice_without_claiming_user_approval(tmp_path, enabled):
    question = dict(text="Which legend style?", stage="intent", material=False,
                    blocking=False, options=["Compact", "Verbose"])
    draft = dict(goal="Indicator", project_stem="INDICATOR", questions=[question])
    result = run_session(tmp_path, draft["goal"], ["intent"], auto_default_questions=enabled,
                         client=_FakeClient([json.dumps(draft)]))
    state = read_state(tmp_path)
    if enabled:
        assert result["status"] == "ok"
        assert "Which legend style? → Compact" in state["intent"]["assumptions"][0]
        assert "affects presentation only" in state["intent"]["assumptions"][0]
        assert not state["open_questions"] and not state.get("intent_answers")
    else:
        assert result["status"] == "awaiting_input"
        reopened = run_session(tmp_path, draft["goal"], ["intent"], auto_default_questions=False,
                               client_factory=lambda: pytest.fail("unexpected provider call"))
        assert reopened["questions"][0]["text"] == question["text"]
        assert not state.get("intent")


def test_proven_conflict_precedes_dependent_question_and_tags_are_not_authority(tmp_path):
    draft = dict(goal="Converter", project_stem="POWER", named_parts=["TPS5430"], questions=[
        dict(text="Available current?", stage="intent", material=True,
             topics=["supply"], options=["1 A", "2 A"]),
    ])
    result = run_session(tmp_path, "5 V to 3.3 V converter using TPS5430", ["intent"],
                         auto_default_questions=True, client=_FakeClient([json.dumps(draft)]))
    assert result["status"] == "failed" and "TPS5430" in result["message"]
    assert "Available current?" not in result["message"]
    assert not read_state(tmp_path).get("intent")
    result = run_session(tmp_path, "5 V to 3.3 V converter using TPS5430", ["intent"],
                         auto_default_questions=False, client=_FakeClient([json.dumps(draft)]))
    conflict, current = result["questions"]
    assert conflict["decision_id"] == "intent.regulator-input-voltage" and not conflict["answer"]
    assert current["text"] == "Available current?" and "topics" not in current


@pytest.mark.parametrize("topics", [["cutoff", "filter-loading"], ["cutoff", "other"], ["supply"]])
def test_tagged_decisions_do_not_expand_a_reviewed_operating_envelope(tmp_path, topics):
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.design.stage_state import DESIGN_STAGES

    _, brief, facts, _, _ = next(inventory())
    slot = {k: facts[k] for k in ("constraints", "named_parts", "obligations")}
    question = dict(stage="intent", text="Which operating envelope should apply?", topics=topics,
                    options=["Use a proposed envelope", "Provide specifications"], material=True)
    slot.update(goal=brief, project_stem="FILTER", questions=[question])
    result = run_session(tmp_path, brief, DESIGN_STAGES[:3], auto_default_questions=True,
                         client=_FakeClient([json.dumps(slot)]))
    assert result["status"] == "ok", result
    state = read_state(tmp_path)
    assert state["architecture"] and not state.get("intent_answers")
    note = next(a for a in state["intent"]["assumptions"] if question["text"] in a)
    assert "reviewed operating profile" in note and "no additional performance" in note
    assert "Use a proposed envelope" not in note


def test_provider_cannot_mark_a_supply_decision_cosmetic(tmp_path):
    draft = dict(goal="A panel", project_stem="PANEL", questions=[
        dict(text="What supply voltage goes on the legend?", stage="intent",
             material=False, blocking=False, options=["5 V", "12 V"]),
    ])
    result = run_session(tmp_path, draft["goal"], ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps(draft)]))
    assert result["status"] == "ok"
    intent = read_state(tmp_path)["intent"]
    assert "verify equipment compatibility" in intent["assumptions"][0]
    assert not intent["evidence"]["quantities"]


def test_mixed_preferences_preserve_conditional_host_target_without_fabricating_evidence(tmp_path):
    draft = dict(goal="A sensor", project_stem="SENSOR")
    questions = [
        dict(text="Which legend style?", stage="intent", material=False, options=["Compact", "Verbose"]),
        dict(text="Host voltage?", stage="intent", material=True, options=["3 V", "5 V"]),
    ]
    result = run_session(tmp_path, draft["goal"], ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps({**draft, "questions": questions})]))
    state = read_state(tmp_path)
    assert result["status"] == "ok"
    notes = state["intent"]["assumptions"]
    assert any("Host voltage? → 3 V" in line for line in notes)
    assert any("Which legend style? → Compact" in line for line in notes)
    assert all("Reason:" in line and "Limit:" in line for line in notes)
    assert not state.get("intent_answers") and not state["intent"]["evidence"]["quantities"]


@pytest.mark.parametrize("enabled,extra", [(True, False), (False, False), (True, True)])
def test_checked_mode_selects_profile_not_provider_menu(tmp_path, enabled, extra):
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server.electrical_session import CONFIRM, PROFILE
    from kicraft.design.stage_state import DESIGN_STAGES

    _, brief, facts, _, _ = next(inventory())
    slot = {k: facts[k] for k in ("constraints", "named_parts", "obligations")}
    questions = [dict(stage="intent", text="What cutoff-frequency range is required?",
                      options=["1 Hz to 10 Hz", "Other"], blocking=True, material=True)]
    if extra:
        questions.append(dict(stage="intent", text="What connector pinout is required?",
                              options=["A", "B"], blocking=True, material=True))
    slot.update(goal=brief, project_stem="NETWORK", questions=questions)
    result = run_session(tmp_path, brief, DESIGN_STAGES[:3], auto_default_questions=enabled,
                         client=_FakeClient([json.dumps(slot)]))
    state = read_state(tmp_path)
    assert not state.get("intent_answers")
    if not enabled:
        assert result["status"] == "awaiting_input"
        assert [q["text"] for q in result["questions"]] == [q["text"] for q in questions]
        assert not state.get("intent")
        return
    assert result["status"] == "ok", result
    decision, = state["electrical_plan"]["decisions"]
    assert decision["source"] == "autonomous" and decision["answer"] == PROFILE != CONFIRM
    assert "1 Hz to 10 Hz" not in json.dumps(state["intent"])
    assert not state.get("open_questions")


def test_missing_load_design_target_is_recorded_but_never_an_external_fact(tmp_path):
    brief = "Two-way passive speaker crossover"
    draft = dict(goal=brief, project_stem="XOVER")
    result = run_session(tmp_path, brief, ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps(draft)]))
    assert result["status"] == "ok", result
    intent = read_state(tmp_path)["intent"]
    assert any("8 ohm nominal" in a for a in intent["assumptions"])
    assert any("2 kHz" in a for a in intent["assumptions"])
    assert not intent["evidence"]["quantities"]
    assert {q["subject"] for q in intent["evidence"]["unknowns"]} == {
        "crossover-frequency", "speaker-impedance",
    }


def test_broad_topic_cannot_replace_a_bounded_operating_point(tmp_path):
    brief = "High-side load switch"
    draft = dict(goal=brief, project_stem="SWITCH", questions=[
        dict(text="Which load voltage?", stage="intent", topics=["supply", "load-voltage"],
             options=["5 V DC", "9 V DC"], material=True),
    ])
    result = run_session(tmp_path, brief, ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps(draft)]))
    assert result["status"] == "ok", result
    notes = read_state(tmp_path)["intent"]["assumptions"]
    assert any("Which load voltage? → 12 V" in line for line in notes)
    assert not any("5 V DC" in line for line in notes)


@pytest.mark.parametrize("existing", [False, True])
def test_header_choice_does_not_claim_existing_mate_compatibility(tmp_path, existing):
    brief = "Expose UART on a header." + (" Must fit the existing cable." if existing else "")
    draft = dict(goal=brief, project_stem="BREAKOUT",
                 obligations=[dict(kind="external_interface", original_obligation_id="serial", protocol="uart")],
                 questions=[dict(text="Which header pinout?", stage="intent", material=True,
                                 options=["1x4, 2.54 mm pitch; specify pin order", "Other"])])
    result = run_session(tmp_path, brief, ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps(draft)]))
    if existing:
        assert result["status"] == "failed" and not read_state(tmp_path).get("intent")
    else:
        assert result["status"] == "ok", result
        assert any("1×4" in line and "no host compatibility claim" in line
                   for line in read_state(tmp_path)["intent"]["assumptions"])


def test_auto_cannot_turn_a_waiver_into_a_material_default(tmp_path):
    draft = dict(goal="Switch", project_stem="SWITCH", questions=[
        dict(text="Waive creepage clearance?", stage="intent", options=["Yes", "No"]),
    ])
    result = run_session(tmp_path, draft["goal"], ["intent"], auto_default_questions=True,
                         client=_FakeClient([json.dumps(draft)]))
    assert result["status"] == "failed" and "Waive creepage" in result["message"]
    assert not read_state(tmp_path).get("intent")


def test_unrepresented_explicit_termination_blocks_autonomous_profile(tmp_path):
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.design.stage_state import DESIGN_STAGES
    _, brief, facts, _, _ = next(inventory())
    slot = {k: facts[k] for k in ("constraints", "named_parts", "obligations")}
    slot.update(goal=brief, project_stem="FILTER")
    result = run_session(tmp_path, brief + " With mandatory 50 ohm termination.", DESIGN_STAGES[:3],
                         auto_default_questions=True, client=_FakeClient([json.dumps(slot)]))
    assert result["status"] == "failed" and not read_state(tmp_path).get("architecture")


def test_omitted_ground_bond_cannot_authorize_an_isolated_converter(tmp_path):
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import resolve_composition
    from kicraft.server.question_policy import validate_profile
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.design.stage_state import DESIGN_STAGES

    _, brief, facts, _, _ = next(row for row in inventory() if row[0]["slug"] == "dual-rail-supply")
    slot = {k: facts[k] for k in ("constraints", "named_parts", "obligations")}
    from kicraft.design.requirements import canonicalize_intent
    source = canonicalize_intent(IntentSlot(goal=brief, **slot), brief)
    validate_profile(source, resolve_composition(source), brief + " Do not bond output common to input return.")
    slot.update(goal=brief, project_stem="RAILS")
    result = run_session(tmp_path, brief + " Bond output common to input return.", DESIGN_STAGES[:3],
                         auto_default_questions=True, client=_FakeClient([json.dumps(slot)]))
    assert result["status"] == "failed" and "separate input and output returns" in result["message"]
    assert not read_state(tmp_path).get("architecture")


def test_run_session_preserves_explicit_interactive_question_policy(tmp_path):
    question = json.dumps(
        {
            "questions": [
                {
                    "text": "Which battery chemistry?",
                    "stage": "intent",
                    "options": ["LiPo", "Alkaline"],
                    "blocking": True,
                }
            ]
        }
    )

    result = run_session(
        tmp_path,
        "a USB-powered LED",
        ["intent"],
        client=_FakeClient([question]),
        auto_default_questions=False,
    )

    assert result["status"] == "awaiting_input"
    assert result["questions"][0]["options"] == ["LiPo", "Alkaline"]


# ---- derive_stage_statuses: electrical_review tab -----------------------------

from kicraft.server.session import derive_stage_statuses


def _er_state(ok=True, findings=None, where="top"):
    st = {"stage_status": {"electrical_review": {"ok": ok, "cost_usd": 0.05}}}
    if findings is not None:
        if where == "top":
            st["review_findings"] = findings
        else:  # legacy build-tail location
            st["artifacts"] = {"review_findings": findings}
    return st


def test_electrical_review_done_when_ran_clean():
    out = derive_stage_statuses(_er_state(findings=[]))
    assert out["electrical_review"] == "done"


def test_electrical_review_warning_on_uncleared_blocker():
    out = derive_stage_statuses(
        _er_state(findings=[{"severity": "blocker", "issue": "VSENSE divider swapped"}])
    )
    assert out["electrical_review"] == "warning"


def test_electrical_review_done_with_only_warnings():
    out = derive_stage_statuses(_er_state(findings=[{"severity": "warning", "issue": "no TVS"}]))
    assert out["electrical_review"] == "done"


def test_electrical_review_legacy_artifacts_findings():
    out = derive_stage_statuses(
        _er_state(findings=[{"severity": "blocker", "issue": "x"}], where="artifacts")
    )
    assert out["electrical_review"] == "warning"


def test_electrical_review_pending_without_stage_status():
    # Pre-R3 projects / skipped reviews claim nothing.
    assert derive_stage_statuses({})["electrical_review"] == "pending"


def test_electrical_review_failed_status():
    assert derive_stage_statuses(_er_state(ok=False))["electrical_review"] == "failed"


def test_pending_interpretation_reopen_and_atomic_multi_answer(tmp_path):
    brief = "External analog input"
    questions = [dict(stage="intent", text=text, material=True, blocking=True, options=options)
                 for text, options in (("What range?", ["0–1 V", "0–5 V"]),
                                       ("What bandwidth?", ["12 kHz", "20 kHz"]))]
    slot = dict(goal=brief, project_stem="ANALOG")
    initial = run_session(tmp_path, brief, ["intent"], client=_FakeClient([
        json.dumps({**slot, "questions": questions})]))
    saved = read_state(tmp_path)
    assert initial["status"] == "awaiting_input" and saved["partial_intent"]["goal"] == brief
    assert not saved.get("intent")
    reopened = run_session(tmp_path, brief, ["intent"], client_factory=lambda: pytest.fail("redispatched"))
    assert reopened["questions"] == initial["questions"] and reopened["results"] == []
    answers = [dict(text=q["text"], answer=a) for q, a in zip(questions, ("0–1 V", "12 kHz"))]
    failed = run_session(tmp_path, brief, ["intent"], answers=answers, max_retries=0,
                         client=_FakeClient(["{}"] * 5))
    assert failed["status"] == "failed" and read_state(tmp_path) == saved
    followup = run_session(tmp_path, brief, ["intent"], answers=answers,
                           client=_FakeClient([json.dumps({"questions": [
                               dict(stage="intent", text="Source impedance?", options=["50 ohms", "1 kohm"],
                                    material=True, blocking=True)]})]))
    assert followup["status"] == "awaiting_input"
    assert [q["answer"] for q in read_state(tmp_path)["intent_answers"]] == ["0–1 V", "12 kHz"]
    done = run_session(tmp_path, brief, ["intent"], client=_FakeClient([json.dumps(slot)]),
                       answers=[dict(text="Source impedance?", answer="50 ohms")])
    final = read_state(tmp_path)
    assert done["status"] == "ok" and not final.get("partial_intent") and not final["open_questions"]
    assert [q["answer"] for q in final["intent_answers"]] == ["0–1 V", "12 kHz", "50 ohms"]