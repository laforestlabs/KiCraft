"""What a user is told when a design stops, and what they can do about it.

Four defects the live Surprise-me walkthrough found on 2026-09-23:

1. The failure text was a machine dump. The legacy driver prints its result
   mapping on stdout (``-> {'ok': False, 'errors': [...]}``); the activity line
   adopted that line and ``run_finished`` then copied it into the failure fact,
   so the workspace, the projects row and the screen-reader announcement all read
   as unreadable Python -- while the sentences INSIDE the dump named the exact
   gate that refused the design.
2. A reopened project could not say why it stopped: a legacy run records no
   ``stage_status`` entry for a stage that never committed, so a wiring failure
   was reported as "stopped during BOM / no detailed cause was saved" even though
   its own transcript named the failing stage and the offending net.
3. A design that stopped in its LAST stage (wiring) offered "Rebuild board" --
   a button that silently did nothing, because a design that never committed has
   nothing to build. The honest action there is to finish the design stages.
4. The screen-reader alert kept the previous attempt's sentence and spoke the raw
   dump.

Pure module-function + store tests: no NiceGUI client, no LLM, no build.
"""
from __future__ import annotations

from account_fixtures import seed_project

import json
from types import SimpleNamespace

import pytest

from kicraft.server import activity, web
from kicraft.server.accounts import AccountStore

DUMP = ("-> {'ok': False, 'errors': ['9.11 net coverage: wiring produced no "
        "connections — every part pin is uncovered'], 'offenders': ['U2.3']}")
LEGACY_BLOCK = ("[legacy] rc=1\n"
                "  [ok  ] intent           cost=$0.0007  attempts=1\n"
                "  [FAIL] wiring           cost=$0.0039  attempts=1\n"
                f"         {DUMP}")


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
    monkeypatch.setattr(web, "_STORE", s)
    web._DISK_SIGNALS.clear()
    yield s
    web._DISK_SIGNALS.clear()


@pytest.fixture
def user_id(store):
    user = store.create_user("dev@example.com", "hunter2hunter2")
    store.consume_verification_token(store.create_verification_token(user.id))
    return user.id


# ---- the failure text a person may be shown --------------------------------


def test_dump_becomes_the_sentences_it_contains():
    """The gate that refused the design is the useful part of a dump."""
    assert activity.human_failure_text(DUMP) == (
        "9.11 net coverage: wiring produced no connections — every part pin is "
        "uncovered")


def test_dump_inside_a_multi_line_log_block_still_yields_its_cause():
    """The driver's whole block lands on one activity line; the dump is not the
    first line of it."""
    assert activity.human_failure_text(LEGACY_BLOCK) == (
        "9.11 net coverage: wiring produced no connections — every part pin is "
        "uncovered")


def test_dump_with_nothing_to_say_is_refused():
    """Better to have no headline than to quote ``{'ok': False}``."""
    assert activity.human_failure_text("{'ok': False}") is None
    assert activity.human_failure_text("-> None") is None
    assert activity.human_failure_text("Traceback (most recent call last):") is None


def test_ordinary_statements_and_log_lines_pass_through():
    for text in ("Wiring failed", "Build stopped during Wiring",
                 "[3/5] verify: DRC clean", "Run stopped"):
        assert activity.human_failure_text(text) == text


def test_run_finished_keeps_the_recorded_cause_over_a_raw_dump():
    """A structured event already said WHY ("Wiring failed"); the driver's stdout
    dump that follows must not replace it."""
    act = activity.reduce_activity(None, {"kind": "run_started", "run_id": "r"})
    act = activity.reduce_activity(act, {"kind": "stage_done", "stage": "wiring",
                                         "ok": False})
    act = activity.reduce_activity(act, {"kind": "build_log", "text": DUMP})
    act = activity.reduce_activity(act, {"kind": "run_finished", "status": "failed",
                                         "stage": "wiring"})
    assert act["failure"]["message"] == "Wiring failed"
    assert act["failure"]["stage"] == "wiring"


@pytest.mark.parametrize("review_ok", [False, True], ids=["incomplete", "legacy-ok"])
def test_incomplete_electrical_review_does_not_interrupt_the_live_build(review_ok):
    project = SimpleNamespace(status="running")
    act = None
    for event in (
        {"kind": "run_started", "run_id": "r"},
        {"kind": "stage_start", "stage": "electrical_review"},
        {"kind": "build_log", "stage": "electrical_review",
         "text": "electrical review incomplete: mandatory evidence omitted: PIN FUNCTIONS"},
        {"kind": "stage_done", "stage": "electrical_review", "ok": review_ok},
    ):
        act = activity.reduce_activity(act, event)

    live = {"running": True, "activity": act}
    pres = web._project_presentation(project, live=live)
    assert pres["status"] == "running"
    assert pres["detail"] == "Electrical review incomplete; continuing the build"
    assert [(i["severity"], i["code"]) for i in pres["issues"]] == [
        ("warning", "electrical_review_incomplete")]
    assert act["failure"] is None

    activity.reduce_activity(act, {"kind": "build_done", "stage": "place_route", "ok": False})
    pres = web._project_presentation(project, live=live)
    assert pres["status"] == "failed"
    assert pres["stage"] == "place_route"
    assert pres["headline"] == "Build stopped during Place/Route"


def test_completed_electrical_review_reports_findings_without_stopping_the_build():
    act = activity.reduce_activity(None, {"kind": "stage_start", "stage": "electrical_review"})
    activity.reduce_activity(act, {"kind": "stage_done", "stage": "electrical_review",
                                   "ok": True, "semantic_clean": False, "cost": 0.02})
    assert act["last_activity"] == "Electrical review found issues; checking a repair"
    activity.reduce_activity(act, {"kind": "stage_start", "stage": "electrical_review"})
    activity.reduce_activity(act, {"kind": "stage_done", "stage": "electrical_review",
                                   "ok": True, "provider_ok": True, "schema_ok": True,
                                   "semantic_clean": False})
    assert act["phase_status"] == "running"
    assert act["failure"] is None
    assert act["last_activity"] == "Electrical review complete — findings require review"
    assert [(i["severity"], i["code"]) for i in act["issues"]] == [
        ("warning", "electrical_review_findings")]


def test_terminal_synthesis_failure_cannot_quote_the_advisory_review():
    act = activity.reduce_activity(None, {"kind": "stage_start", "stage": "electrical_review"})
    activity.reduce_activity(act, {"kind": "stage_done", "stage": "electrical_review", "ok": False})
    activity.reduce_activity(act, {"kind": "run_finished", "stage": "synthesize", "status": "failed",
                                   "message": "Schematic export refused"})
    assert act["phase_status"] == "failed"
    assert act["failure"]["stage"] == "synthesize"
    assert act["failure"]["message"] == "Schematic export refused"


def test_reopen_does_not_attribute_later_failure_to_incomplete_review(tmp_path):
    review = {"kind": "stage_done", "stage": "electrical_review", "ok": False}
    events = [
        {"kind": "run_started", "run_id": "r"},
        review,
        {"kind": "run_finished", "stage": "place_route", "status": "failed"},
    ]
    transcript = tmp_path / "events.jsonl"

    def write_attempt():
        transcript.write_text("".join(
            json.dumps({**event, "run_id": "r", "seq": seq}) + "\n"
            for seq, event in enumerate(events, 1)
        ))

    write_attempt()
    assert web._durable_attempt_outcome(tmp_path) == {"run_id": "r"}

    # Real synthesis failures still supply the stopped-stage cause, even when
    # the optional review was incomplete in the same attempt.
    events.insert(2, {"kind": "stage_done", "stage": "synthesize", "ok": False})
    events[-1]["stage"] = "synthesize"
    write_attempt()
    failure = web._durable_attempt_outcome(tmp_path)["failure"]
    assert failure["stage"] == "synthesize"
    assert failure["message"] == "Synthesize failed"


def test_run_finished_without_a_recorded_cause_lifts_the_dumps_sentences():
    act = activity.reduce_activity(None, {"kind": "run_started", "run_id": "r"})
    act = activity.reduce_activity(act, {"kind": "build_log", "text": DUMP})
    act = activity.reduce_activity(act, {"kind": "run_finished", "status": "failed",
                                         "stage": "wiring"})
    assert act["failure"]["message"].startswith("9.11 net coverage")
    assert "'ok': False" not in act["failure"]["message"]


def test_run_finished_preserves_exception_type_from_run_error():
    act = activity.reduce_activity(None, {
        "kind": "run_error", "stage": "wiring", "failure_kind": "unexpected_error",
        "exception_type": "TimeoutError", "message": "Provider timed out",
    })
    act = activity.reduce_activity(act, {
        "kind": "run_finished", "status": "failed", "stage": "wiring",
    })
    assert act["phase_status"] == "failed"
    assert act["failure"]["exception_type"] == "TimeoutError"
    assert act["failure"]["message"] == "Provider timed out"


def test_failed_orphan_tool_result_is_recorded_as_failed():
    act = activity.reduce_activity(None, {
        "kind": "tool_result", "call_id": "missing", "name": "lookup",
        "ok": False, "output": "lookup failed",
    })
    assert len(act["tools"]) == 1
    assert act["tools"][0]["orphan"] is True
    assert act["tools"][0]["status"] == "failed"
    assert act["tools"][0]["output"] == "lookup failed"


# ---- what a reopened project reports ---------------------------------------


def _failed_workspace(root, *, failing_stage: str, pending_question: bool):
    """A workspace shaped like a live run that died before any board: four stages
    committed, its last stage uncommitted, and its transcript naming both the
    stage and the gate that refused it."""
    (root / ".kicraft").mkdir(parents=True, exist_ok=True)
    state = {
        "project_stem": "EIGHT_CHANNEL_LIGHT_FRONTEND",
        "stage_status": {s: {"ok": True}
                         for s in ("intent", "functional_spec", "architecture", "bom")},
        "open_questions": (
            [{"text": "Add the MCU decoupling caps?", "stage": failing_stage,
              "blocking": True, "answer": None}] if pending_question else []),
    }
    (root / ".kicraft" / "state.json").write_text(json.dumps(state))
    events = [
        {"kind": "run_started", "run_id": "p1-x", "seq": 1},
        {"kind": "stage_start", "stage": failing_stage, "seq": 2},
        {"kind": "stage_done", "stage": failing_stage, "ok": False, "seq": 3},
        {"kind": "build_log", "text": LEGACY_BLOCK, "seq": 4},
        {"kind": "run_finished", "status": "failed", "stage": failing_stage, "seq": 5},
    ]
    (root / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events))


def _failed_project(store, user_id, brief, *, failing_stage, pending_question=False):
    pid = seed_project(store, user_id, brief)
    root = store.projects_dir / str(user_id) / str(pid)
    _failed_workspace(root, failing_stage=failing_stage,
                      pending_question=pending_question)
    store.finish_project(pid, "failed", dir_path=str(root),
                         stem="EIGHT_CHANNEL_LIGHT_FRONTEND")
    web._DISK_SIGNALS.clear()
    return store.get_project(pid)


def test_reviewed_order_refusal_survives_reopen_without_paid_retry(store, user_id):
    p = _failed_project(store, user_id, "Passive filter", failing_stage="architecture")
    root = store.projects_dir / str(user_id) / str(p.id)
    message = "C2167597: insufficient stock. Review the required order. Saved design unchanged."
    event = dict(kind="run_finished", status="failed", failure_kind="electrical_unavailable",
                 stage="architecture", run_id="p1-x", seq=2, retryable=False, message=message)
    (root / "events.jsonl").write_text(
        json.dumps(dict(kind="run_started", run_id="p1-x", seq=1)) + "\n" + json.dumps(event) + "\n")
    activity_state = activity.reduce_activity(None, event)
    for live in (dict(done=True, ok=False, activity=activity_state), None):
        web._DISK_SIGNALS.clear()
        pres = web._project_presentation(p, live=live)
        assert pres["status"] == "failed"
        assert pres["action"] == "support"
        assert message == pres["detail"]


def test_driver_prose_is_not_quoted_as_a_failure_cause():
    """A driver's informational line describes what the pipeline is doing. Only a
    self-identifying gate sentence may be reported as the reason a run stopped."""
    assert web._gate_cause(
        "native design: keeping post-wiring authorship in its own schema; "
        "current manufacturing will build an isolated snapshot") is None
    assert web._gate_cause(
        "  [ok  ] intent cost=$0.0007 attempts=1") is None
    assert web._gate_cause("-> {'ok': False, 'errors': ['9.11 net coverage: "
                           "wiring produced no connections']}").startswith(
        "9.11 net coverage")


@pytest.mark.parametrize("pending_question", [False, True])
def test_reopened_failure_names_its_stage_and_cause(store, user_id, pending_question):
    """A wiring failure reads as a wiring failure with the offending gate -- not
    as "stopped during BOM" with no cause."""
    p = _failed_project(store, user_id, "eight ambient-light channels",
                        failing_stage="wiring", pending_question=pending_question)

    pres = web._project_presentation(p)

    assert pres["status"] == "failed"
    assert pres["stage"] == "wiring"
    assert pres["headline"].startswith("9.11 net coverage")
    assert "{'ok'" not in pres["headline"]
    assert "{'ok'" not in pres["detail"]


@pytest.mark.parametrize("pending_question", [False, True])
def test_failed_last_stage_offers_finishing_the_design(store, user_id,
                                                       pending_question):
    """The action offered must be possible: the design's last stage never
    committed, so the way forward is to run it -- "Rebuild board" is a dead end
    (there is nothing to build) and must not be offered."""
    p = _failed_project(store, user_id, "eight ambient-light channels",
                        failing_stage="wiring", pending_question=pending_question)

    assert web._project_presentation(p)["action"] == "continue"


def test_failure_of_a_committed_design_still_offers_a_rebuild(store, user_id):
    """The opposite case is unchanged: when every design stage committed, a
    failed board build is a rebuild, not a design re-drive."""
    pid = seed_project(store, user_id, "a routed board")
    root = store.projects_dir / str(user_id) / str(pid)
    (root / ".kicraft").mkdir(parents=True, exist_ok=True)
    (root / ".kicraft" / "state.json").write_text(json.dumps({
        "project_stem": "DONE_BOARD",
        "stage_status": {s: {"ok": True} for s in
                         ("intent", "functional_spec", "architecture", "bom", "wiring")},
        "bom": {"connections": [{"net_name": "+3V3", "endpoints": []}]},
    }))
    store.finish_project(pid, "failed", dir_path=str(root), stem="DONE_BOARD")
    web._DISK_SIGNALS.clear()

    assert web._project_presentation(store.get_project(pid))["action"] == "rebuild"


def test_terminal_diagnostic_leaves_are_current_and_distinct():
    from pathlib import Path
    fixture = json.loads((Path(__file__).parent / "fixtures/stage_reliability/kc_mva3xh_failures.json").read_text())
    diagnostic = fixture["terminal_diagnostic"]
    act = None
    for event in (
        {"kind": "stage_start", "stage": "intent"},
        {"kind": "retry", "stage": "intent", "failure_kind": "collection_limit"},
        {"kind": "stage_done", "stage": "intent", "ok": True},
        {"kind": "stage_start", "stage": "architecture"},
        {"kind": "stage_done", "stage": "architecture", "ok": False,
         "diagnostic": diagnostic},
    ):
        act = activity.reduce_activity(act, event)
    durable = web._durable_issues(
        {"stage_status": {"architecture": {"ok": False, "diagnostics": [diagnostic]}}},
        {"architecture": "failed"})
    issues = web._merge_issues(durable, act["issues"])
    assert len(issues) == 2
    assert all(i["severity"] == "error" and i["stage"] == "architecture" for i in issues)
    assert {i["code"] for i in issues} == {"unbound_required_port"}
    assert any("cc1" in i["message"] for i in issues)
    assert any("cc2" in i["message"] for i in issues)
    assert web._issue_summary(issues) == "2 errors"


def test_terminal_fallback_and_committed_warning():
    act = activity.reduce_activity(None, {"kind": "stage_done", "stage": "intent",
                                          "ok": False, "schema_error": "Invalid property"})
    assert act["issues"][0]["message"] == "Invalid property"
    act = activity.reduce_activity(act, {"kind": "stage_start", "stage": "intent"})
    assert not act["issues"] and act["failure"] is None
    act = activity.reduce_activity(act, {"kind": "stage_done", "stage": "intent",
                                          "ok": True, "warning": True})
    assert act["issues"][0]["severity"] == "warning"


def test_workspace_assurance_keeps_artifact_fact_without_repeating_stage_cause():
    assurance = {"level": "partial", "summary": "Failed: CC1 missing",
                 "limitations": ["Architecture stopped on: CC1 missing",
                                 "No ERC result is recorded"],
                 "capability": []}
    issues = [{"stage": "architecture", "message": "CC1 missing"}]
    compact = web._workspace_assurance(assurance, "architecture", issues)
    assert "CC1" not in compact["summary"]
    assert compact["limitations"] == ["No ERC result is recorded"]
    assert assurance["limitations"][0].endswith("CC1 missing")
    assert web._workspace_assurance(assurance, "intent", issues) is assurance


def test_typed_usb_failure_survives_reopen_at_the_native_stage_only(store, user_id):
    pid = seed_project(store, user_id, "a USB device")
    root = store.projects_dir / str(user_id) / str(pid)
    meta = root / ".kicraft"
    meta.mkdir(parents=True, exist_ok=True)
    generated = root / "generated" / "attempt-1" / "USB_BOARD"
    generated.mkdir(parents=True)
    (meta / "state.json").write_text(json.dumps({
        "project_stem": "USB_BOARD",
        "stage_status": {s: {"ok": True} for s in
                         ("intent", "functional_spec", "architecture", "bom", "wiring")},
        "bom": {"connections": [{"net_name": "USB_DP", "endpoints": []}]},
    }))
    finding = {
        "code": "usb_contract_compiler_invariant",
        "message": "U1.24 does not match its reviewed USB contact",
        "usb_context": {"instance": "core", "endpoints": [{"ref": "U1", "pin": "24"}]},
    }
    (meta / "synthesis_check.json").write_text(json.dumps({"status": "failed",
        "checks": [{"ok": False, "name": "USB routing contract", "diagnostic": finding}],
    }))
    events = [
        {"kind": "run_started", "run_id": "compiled"},
        {"kind": "build_start", "stage": "synthesize", "run_id": "compiled"},
        {"kind": "build_done", "ok": False, "run_id": "compiled"},
        {"kind": "recovery_action", "stage": "synthesize", "owner_stage": "compiler",
         "outcome": "exhausted", "failure_kind": "compiler_defect",
         "reason": finding["message"], "diagnostic": finding, "run_id": "compiled"},
        {"kind":  "run_finished", "status": "failed", "stage": "synthesize",
         "failure_kind": "compiler_defect", "retryable": False, "run_id": "compiled"},
    ]
    (root / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    store.finish_project(pid, "failed", dir_path=str(root), stem="USB_BOARD")
    live = None
    for event in events:
        live = activity.reduce_activity(live, event)
    assert live["failure"]["kind"] == "compiler_defect"
    assert live["failure"]["message"] == finding["message"]
    project = store.get_project(pid)
    reopened = web._project_presentation(project)
    assert reopened["stage"] == "synthesize"
    assert reopened["action"] != "rebuild"
    assert [row["code"] for row in reopened["issues"] if row["severity"] == "error"] == [
        finding["code"],
    ]
    with (root / "events.jsonl").open("a") as stream:
        for row in ({"kind": "run_started", "run_id": "new"},
                    {"kind": "run_finished", "status": "ok", "run_id": "new"}):
            stream.write(json.dumps(row) + "\n")
    assert not web._durable_attempt_outcome(root).get("failure")


def test_brief_is_bound_before_interpretation_and_never_replaced(store, user_id, monkeypatch):
    brief = "  Étage de filtrage\r\nConnecteurs BNC.\n"
    pid = seed_project(store, user_id, brief)
    root = store.projects_dir / str(user_id) / str(pid)
    root.mkdir(parents=True)
    state = web._fresh_run_state()
    state.update(project_id=pid, user_id=user_id, ws=str(root), brief=brief,
                 attempt_generation=0, running=True)
    question = {"text": "Which BNC connectors?", "stage": "intent", "blocking": True}

    def interpret(ws, original, stages, **kwargs):
        assert (ws / "brief.txt").read_bytes() == original.encode("utf-8") == brief.encode("utf-8")
        return {"status": "awaiting_input", "last_stage": "intent", "questions": [question]}

    monkeypatch.setattr(web, "run_session", interpret)
    web._run_design(state, web.DESIGN_STAGES)
    try:
        assert store.get_project(pid).status == "awaiting_input"
        assert state["questions"] == [question]
        generation = store.begin_project_attempt(pid)
        state.update(brief="A different brief", running=True, attempt_generation=generation)
        monkeypatch.setattr(web, "run_session", lambda *a, **kw: pytest.fail("mismatched brief drove design"))
        web._run_design(state, web.DESIGN_STAGES, mode="continue")
        p = store.get_project(pid)
        assert p.status == "failed"
        assert web._project_presentation(p)["action"] == "new_from_brief"
        assert (root / "brief.txt").read_bytes() == brief.encode("utf-8")
    finally:
        web._LIVE_RUNS.pop(pid, None)


@pytest.mark.parametrize("mode", ["design", "build", "manual_route"])
@pytest.mark.parametrize("gate_mismatch", [None, "attempt_generation", "rc"])
def test_native_refusal_is_adopted_only_for_its_own_attempt(
        store, user_id, monkeypatch, mode, gate_mismatch):
    from kicraft.design import cli_app
    from kicraft.server.electrical_session import digest

    brief = "Two BNC terminations"
    pid = seed_project(store, user_id, brief)
    p = store.get_project(pid)
    root = store.projects_dir / str(user_id) / str(pid)
    metadata = root / ".kicraft"
    metadata.mkdir(parents=True)
    plan = {"brief": digest(brief), "profile": "approved"}
    (metadata / "state.json").write_text(json.dumps({
        "intent": {"goal": brief}, "electrical_plan": plan,
        "silk_plan": {"board_code": p.board_code}, "stage_status": {"silk_plan": {"ok": True}},
    }))
    state = web._fresh_run_state()
    state.update(project_id=pid, user_id=user_id, ws=str(root), brief=brief,
                 attempt_generation=p.attempt_generation, running=True)
    sessions = []

    def reviewed_session(ws, original, stages, **kwargs):
        assert original == brief
        sessions.append(tuple(stages))
        return {"status": "ok", "receipt": plan}

    def native_build(*args, **kwargs):
        message = "Reviewed BOM binding is stale. Revalidate the electrical plan."
        gate = {"attempt_generation": p.attempt_generation, "stage": "bom", "rc": 3,
                "failure_kind": "electrical_inconclusive", "message": message}
        if gate_mismatch:
            gate[gate_mismatch] += 1
        (metadata / "build_gate.json").write_text(json.dumps(gate))
        return 3

    monkeypatch.setattr(web, "run_session", reviewed_session)
    monkeypatch.setattr(cli_app, "run_post_wiring_lifecycle",
                        lambda *a, **kw: {"silkscreen": {"status": "completed"}})
    monkeypatch.setattr(web, "_drive_build_queue", native_build)
    if mode == "design":
        web._run_design(state, web.DESIGN_STAGES)
    else:
        web._rerun_build_worker(state, mode)

    p = store.get_project(pid)
    pres = web._project_presentation(p)
    assert p.status == "failed" and not pres["download_ready"]
    if mode == "manual_route":
        assert sessions == []
    else:
        assert sessions == [tuple(web.DESIGN_STAGES if mode == "design" else web.DESIGN_STAGES[1:])]
    if not gate_mismatch:
        assert pres["stage"] == "bom"
        assert pres["derived"]["bom"] == "failed"
        assert pres["derived"]["fab"] not in ("done", "warning")
        assert pres["action"] == "revalidate"
        assert pres["detail"] == "Reviewed BOM binding is stale. Revalidate the electrical plan."
        assert not state["retryable"]
    else:
        assert pres["action"] != "revalidate"
        assert "Reviewed BOM binding is stale" not in pres["detail"]


@pytest.mark.parametrize("mode", ["design", "build"])
@pytest.mark.parametrize("unpublishable", ["boardless", "broken_provenance"])
def test_native_success_without_valid_package_fails_publication(
        store, user_id, monkeypatch, mode, unpublishable):
    from kicraft.design import cli_app

    pid = seed_project(store, user_id, "Connector board")
    project = store.get_project(pid)
    root = store.projects_dir / str(user_id) / str(pid)
    root.mkdir(parents=True)
    previous = root / "kicraft_project.zip"
    previous.write_bytes(b"prior delivery")
    boardless = root / "generated" / f"attempt-{project.attempt_generation}" / "INPUT"
    boardless.mkdir(parents=True)
    (boardless / "INPUT.kicad_sch").write_text("(kicad_sch)")
    if unpublishable == "broken_provenance":
        (boardless / "INPUT.kicad_pcb").write_text("(kicad_pcb)")
        (boardless / "INPUT.provenance.json").write_text("{")
    state = web._fresh_run_state()
    state.update(project_id=pid, user_id=user_id, ws=str(root), brief=project.brief,
                 attempt_generation=project.attempt_generation, zip=str(previous), running=True)
    monkeypatch.setattr(web, "run_session", lambda *a, **kw: {"status": "ok"})
    monkeypatch.setattr(cli_app, "run_post_wiring_lifecycle", lambda *a, **kw: {})
    monkeypatch.setattr(web, "_drive_build_queue", lambda *a, **kw: 0)
    monkeypatch.setattr(web, "_current_attempt_project_dir", lambda *a: boardless)
    if mode == "design":
        web._run_design(state, web.DESIGN_STAGES)
    else:
        web._rerun_build_worker(state, "build")
    project = store.get_project(pid)
    assert project.status == "failed" and project.zip_path is None
    assert previous.read_bytes() == b"prior delivery"
    outcome = web._durable_attempt_outcome(root)
    assert outcome["failure"]["kind"] == "release_package_unavailable"
    assert outcome["stage"] == "fab"


def test_reviewed_rebuild_regenerates_invalidated_silk_before_queue(store, user_id, monkeypatch):
    from kicraft.design import cli_app
    from kicraft.design.models import Architecture, BOM, ConversationState, IntentSlot, SilkPlan
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server.electrical_session import digest
    from kicraft.server.reviewed_filter import prepare_filter
    from kicraft.server.stage_contracts import _normalize_stage_response
    from kicraft.server.stage_work_units import probe_architecture_construction

    _, brief, facts, _, _ = next(inventory())
    pid = seed_project(store, user_id, brief)
    p = store.get_project(pid)
    root = store.projects_dir / str(user_id) / str(pid)
    path = root / ".kicraft/state.json"
    path.parent.mkdir(parents=True)
    intent = IntentSlot(goal=brief, **{k: facts[k] for k in ("named_parts", "constraints", "obligations")})
    draft = prepare_filter(intent)
    # Exercise the real lowerers without loading native footprint libraries
    # during setup of this portable web recovery test.
    inputs = {"intent": intent.model_dump(exclude_none=True)}
    inputs["functional_spec"], _ = _normalize_stage_response(
        "functional_spec", draft.spec.model_dump(exclude_none=True), inputs
    )
    inputs["architecture"], _ = _normalize_stage_response(
        "architecture", draft.architecture.model_dump(by_alias=True, exclude_none=True), inputs
    )
    bom = BOM.model_validate(probe_architecture_construction(inputs, project_root=root))
    plan = {"profile": "approved", "brief": digest(brief)}
    saved = ConversationState(
        intent=intent, functional_spec=draft.spec, architecture=Architecture.model_validate(inputs["architecture"]),
        bom=bom, electrical_plan=plan, silk_plan=SilkPlan(board_code="KC-OLD"),
    ).model_dump(mode="json")
    path.write_text(json.dumps(saved))
    state = web._fresh_run_state()
    state.update(project_id=pid, user_id=user_id, ws=str(root), brief=brief,
                 attempt_generation=p.attempt_generation, running=True)
    observed = []

    def revalidate(ws, original, stages, **kwargs):
        saved["silk_plan"] = None  # a refreshed compiler projection invalidates silk
        path.write_text(json.dumps(saved))
        return {"status": "ok", "receipt": plan}

    def native_build(*args, **kwargs):
        durable = json.loads(path.read_bytes())
        silk = durable["silk_plan"]
        observed.append((silk["board_code"], durable["stage_status"]["silk_plan"]["ok"],
                         {label["anchor"]["ref"] for label in silk["labels"] if label["required"]}))
        return 3

    monkeypatch.setattr(web, "run_session", revalidate)
    monkeypatch.setattr(web, "_drive_build_queue", native_build)
    monkeypatch.setattr(cli_app, "_review_client_and_settings",
                        lambda *a, **kw: pytest.fail("reviewed rebuild created a provider"))
    web._rerun_build_worker(state, "build")
    connectors = {part.ref for part in bom.parts if part.lowering_role == "bnc"}
    assert connectors and observed == [(p.board_code, True, connectors)]
