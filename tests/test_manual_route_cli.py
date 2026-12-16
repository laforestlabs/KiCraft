"""kicraft manual-route: argument gating + the promote tail.

The promote tail (`_promote_verify_fab`, shared with `build`) promotes the
routed candidate unconditionally: a failed verify gate fails loudly (rc 7,
no fab export) but the candidate STAYS at ``<stem>.kicad_pcb`` so the
project always shows the board the build actually produced -- there is
deliberately no restore-the-previous-board fallback (the UI marks any
earlier fab package stale instead). Driven with monkeypatched
verify/align/export seams (no pcbnew, no router)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import kicraft.design.cli_app as cli_app


# ---- subcommand registration -------------------------------------------------


def test_manual_route_registered_and_gates_missing_layout(tmp_path, capsys):
    """Without a saved manual layout the command exits 3 with a clear
    message (and without one it must not touch the build slot)."""
    from kicraft.design.models import ConversationState
    st = ConversationState(project_stem="WIDGET")
    state_path = tmp_path / "state.json"
    state_path.write_text(st.model_dump_json(), encoding="utf-8")

    rc = cli_app.main(["manual-route", str(state_path), str(tmp_path / "generated")])
    assert rc == 3
    err = capsys.readouterr().err
    assert "manual layout" in err or "BOM" in err


# ---- promote tail -------------------------------------------------------------


@pytest.fixture(autouse=True)
def native_promotion_checks(monkeypatch):
    """These persistence tests isolate native checks, not the promotion policy."""
    from kicraft.autoplacer.brain import escape_cleanup
    from kicraft.autoplacer.hardware import silk_legend

    monkeypatch.setattr(escape_cleanup, "cleanup_signal_escapes", lambda *a: {"accepted": True})
    monkeypatch.setattr(escape_cleanup, "finish_boundary_escape_landings", lambda *a: {"accepted": True})
    monkeypatch.setattr(silk_legend, "apply_silk_legend", lambda *a: {"placed": [], "dropped": []})


@pytest.fixture
def project(tmp_path, monkeypatch):
    # Pin the run identity BEFORE the fixture writes boards: run context is
    # created lazily inside the promote tail, so without this the freshness
    # gate stamps run_started_at AFTER the fixture's file mtimes and calls
    # them stale -- the tests then only passed when an EARLIER test in the
    # same pytest process had already stamped the env (order dependence,
    # visible under any -k filter that runs these tests near-alone).
    import time as _time

    from kicraft.cli import artifact_paths as ap

    monkeypatch.setenv(ap.ENV_RUN_ID, "TESTRUN")
    monkeypatch.setenv(ap.ENV_RUN_STARTED_AT, repr(_time.time() - 100.0))
    pd = tmp_path / "WIDGET"
    pd.mkdir()
    # The previous board is ROUTED ("(segment" marker) -- the restore-worthy case.
    (pd / "WIDGET.kicad_pcb").write_text(
        "GOOD BOARD (segment (start 0 0) (end 1 1))", encoding="utf-8")
    routed_dir = pd / ".experiments" / "subcircuits" / "x"
    routed_dir.mkdir(parents=True)
    (routed_dir / "parent_routed.kicad_pcb").write_text("NEW ROUTE", encoding="utf-8")
    return pd


def _state_stub():
    from kicraft.design.models import Architecture, BOM, BomPart, ConversationState
    return ConversationState(
        project_stem="WIDGET",
        architecture=Architecture(sheets=[], power_nets=[], inter_sheet_nets=[]),
        bom=BOM(parts=[BomPart(ref="R1", value="10k", sheet="MAIN",
                               symbol="Device:R",
                               footprint="Resistor_SMD:R_0402_1005Metric")]),
    )


def _artifacts_stub(pd: Path):
    from kicraft.design.models import ArtifactPaths
    return ArtifactPaths(
        project_dir=pd, project_stem="WIDGET",
        root_sch=pd / "WIDGET.kicad_sch", leaf_schs=[],
        kicad_pro=pd / "WIDGET.kicad_pro",
        autoplacer_json=pd / "WIDGET_autoplacer.json",
    )


def test_failed_gate_keeps_candidate_over_previous_routed_board(
        project, tmp_path, monkeypatch):
    # Even when the previous board was a good routed one, the failed candidate
    # wins: the project must show the board THIS build produced so the failure
    # can be inspected (no silent keep-the-last-good fallback).
    pcb = project / "WIDGET.kicad_pcb"
    monkeypatch.setattr(cli_app, "_verify_routed_board", lambda p, **_: {
        "ok": False, "physical_ok": False, "fab_acceptable": False,
        "shorts": 3, "unconnected": 1, "reasons": ["shorts"],
        "tracks": {}})
    state_path = tmp_path / "state.json"
    rc = cli_app._promote_verify_fab(
        _state_stub(), state_path, _artifacts_stub(project), "WIDGET",
        project, pcb)
    assert rc == 7
    assert pcb.read_text(encoding="utf-8") == "NEW ROUTE"
    assert not pcb.with_name(pcb.name + ".prev").exists()


def test_failed_gate_with_no_previous_board_keeps_candidate(project, tmp_path,
                                                            monkeypatch):
    # First build, no prior board: the dirty routed candidate stays promoted
    # so the project shows the actual route result (rc still 7, no fab export).
    pcb = project / "WIDGET.kicad_pcb"
    pcb.unlink()  # no prior board (first promote)
    monkeypatch.setattr(cli_app, "_verify_routed_board", lambda p, **_: {
        "ok": False, "physical_ok": False, "fab_acceptable": False,
        "shorts": 1, "unconnected": 0, "reasons": [], "tracks": {}})
    rc = cli_app._promote_verify_fab(
        _state_stub(), tmp_path / "state.json", _artifacts_stub(project),
        "WIDGET", project, pcb)
    assert rc == 7
    assert pcb.read_text(encoding="utf-8") == "NEW ROUTE"


def test_failed_gate_with_unrouted_previous_board_keeps_candidate(
        project, tmp_path, monkeypatch):
    # The previous board is the synthesis placeholder (parts, no copper):
    # restoring it would render a useless row of floating parts in the UI.
    # The dirty routed candidate must win; the placeholder backup is dropped.
    pcb = project / "WIDGET.kicad_pcb"
    pcb.write_text("PLACED PARTS ONLY no copper here", encoding="utf-8")
    monkeypatch.setattr(cli_app, "_verify_routed_board", lambda p, **_: {
        "ok": False, "physical_ok": False, "fab_acceptable": False,
        "shorts": 0, "unconnected": 1, "reasons": [], "tracks": {}})
    rc = cli_app._promote_verify_fab(
        _state_stub(), tmp_path / "state.json", _artifacts_stub(project),
        "WIDGET", project, pcb)
    assert rc == 7
    assert pcb.read_text(encoding="utf-8") == "NEW ROUTE"
    assert not pcb.with_name(pcb.name + ".prev").exists()


def test_passing_gate_promotes_and_exports(project, tmp_path, monkeypatch):
    pcb = project / "WIDGET.kicad_pcb"
    seen = {}
    monkeypatch.setattr(cli_app, "_verify_routed_board", lambda p, **_: {
        "ok": True, "physical_ok": True, "fab_acceptable": True,
        "shorts": 0, "unconnected": 0, "reasons": [],
        "tracks": {"traces": 12, "vias": 2, "footprint_refs": ["R1"]}})

    def fake_export(pcb_path, project_dir, stem, bom_parts=None, *, state=None, project_root=None):
        seen["bom_parts"] = bom_parts
        zip_path = Path(project_dir) / "fab.zip"
        zip_path.write_text("zip", encoding="utf-8")
        return {"zip": str(zip_path), "files": ["a.gbr"], "fab_dir": project_dir,
                "archive_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                "bom_csv": None, "step": None, "board_3d_png": None}

    import kicraft.design.synthesis.fab_export as fab_export
    monkeypatch.setattr(fab_export, "export_fab", fake_export)

    state = _state_stub()
    state_path = tmp_path / "state.json"
    state_path.write_text(state.model_dump_json())
    rc = cli_app._promote_verify_fab(
        state, state_path, _artifacts_stub(project), "WIDGET", project, pcb,
        done_label="MANUAL ROUTE COMPLETE")
    assert rc == 0
    assert pcb.read_text(encoding="utf-8") == "NEW ROUTE"
    assert not pcb.with_name(pcb.name + ".prev").exists()
    assert seen["bom_parts"][0]["ref"] == "R1"
    # Artifacts persisted onto the state file.
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["artifacts"]["routed_pcb"].endswith("WIDGET.kicad_pcb")
    assert persisted["artifacts"]["fab_zip"].endswith("fab.zip")


@pytest.mark.parametrize("late_change", [None, "question", "sidecar"])
def test_cmd_manual_route_end_to_end_with_stubbed_router(tmp_path, monkeypatch, late_change):
    """The full subcommand glue: state loading, stem-dir resolution,
    compose invocation (stubbed: drops a routed parent), then the real
    promote tail with stubbed verify/export. No the autorouter, no pcbnew."""
    import subprocess as subprocess_mod
    import os
    import time

    from kicraft.cli import artifact_paths as ap

    from kicraft.design.models import FunctionalSpec, IntentSlot, NetConnection, Question
    from kicraft.server import electrical_session

    monkeypatch.setenv("KICRAFT_BUILD_SLOTS", "0")  # slot gate off
    monkeypatch.setenv("KICRAFT_ATTEMPT_GENERATION", "31")
    monkeypatch.setenv("KICRAFT_LAYOUT_HISTORY", "0")
    monkeypatch.setenv(ap.ENV_RUN_ID, "manual-route-test")
    monkeypatch.setenv(ap.ENV_RUN_STARTED_AT, repr(time.time()))

    ws = tmp_path
    state = _state_stub()
    if late_change:
        state.intent = IntentSlot(goal="Reviewed fixture")
        state.functional_spec = FunctionalSpec(blocks=[])
        state.bom.connections = [
            NetConnection(net_name="VIN", sheet="MAIN", endpoints=[{"ref": "R1", "pin": "1"}]),
        ]
        state.wiring_complete = True
        state.electrical_plan = {
            "brief": electrical_session.digest(state.intent.goal),
            "requirements": electrical_session.digest(state.intent.model_dump()),
            "spec": electrical_session.digest(state.functional_spec.model_dump()),
            "architecture": electrical_session.digest(state.architecture.model_dump()),
            "graph": electrical_session.graph_digest(state.bom.model_dump()),
            "layout": electrical_session._layout_digest(state.bom),
            "profile": electrical_session.PROFILE,
        }
        # Isolate catalog/resource requalification. The real admission and
        # promotion guards still verify the plan, saved slots and late question.
        monkeypatch.setattr(electrical_session, "verify_saved", lambda root, current: None)
    state_path = ws / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    state_path.write_text(state.model_dump_json(), encoding="utf-8")
    pd = ws / "generated" / "WIDGET"
    manual_dir = pd / ".experiments" / "manual"
    manual_dir.mkdir(parents=True)
    (pd / "WIDGET.kicad_pcb").write_text("SEED BOARD", encoding="utf-8")
    (manual_dir / "manual_layout.json").write_text("{}", encoding="utf-8")
    config_path = pd / "WIDGET_autoplacer.json"
    if late_change:
        config_path.write_text(json.dumps({
            "electrical_plan_sha256": electrical_session.digest(state.electrical_plan),
        }))
    prior_zip = pd / "fab.zip"
    prior_zip.write_bytes(b"prior delivery")

    seen = {}

    def fake_run(cmd, cwd=None, **kw):
        # The promote tail runs further subprocesses after compose (the
        # silk-legend pcbnew pass): record the COMPOSE invocation, not
        # whichever subprocess happened to run last.
        if any("compose_subcircuits" in str(part) for part in cmd):
            seen["cmd"] = cmd
            seen["cwd"] = cwd
        routed_dir = pd / ".experiments" / "subcircuits" / "x"
        routed_dir.mkdir(parents=True, exist_ok=True)
        (routed_dir / "parent_routed.kicad_pcb").write_text(
            "ROUTED", encoding="utf-8")
        (routed_dir / ap.METADATA_JSON).write_text(json.dumps({
            "run_id": os.environ[ap.ENV_RUN_ID],
        }))
        return subprocess_mod.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess_mod, "run", fake_run)
    monkeypatch.setattr(cli_app, "_preflight_project_router", lambda _p: {})

    def verify_board(*args, **kwargs):
        # The plan was valid at admission and when routed verification began.
        # Only the second authority check can catch either of these updates.
        if late_change == "question":
            fresh = cli_app._load_state(state_path)
            fresh.open_questions.append(Question(text="Exact input load?", stage="functional_spec"))
            state_path.write_text(fresh.model_dump_json())
        elif late_change == "sidecar":
            config_path.write_text("{}")
        return {
            "ok": True, "physical_ok": True, "fab_acceptable": True,
            "shorts": 0, "unconnected": 0, "reasons": [],
            "tracks": {"traces": 5, "vias": 0, "footprint_refs": ["R1"]},
        }

    monkeypatch.setattr(cli_app, "_verify_routed_board", verify_board)

    import kicraft.design.synthesis.fab_export as fab_export

    def fake_export(pcb_path, project_dir, stem, bom_parts=None, *, state=None, project_root=None):
        if late_change:
            pytest.fail("Revoked authority exported a fabrication package")
        zp = Path(project_dir) / "fab.zip"
        zp.write_text("zip", encoding="utf-8")
        return {"zip": str(zp), "files": ["a.gbr"], "fab_dir": project_dir,
                "archive_sha256": hashlib.sha256(zp.read_bytes()).hexdigest(),
                "bom_csv": None, "step": None, "board_3d_png": None}

    monkeypatch.setattr(fab_export, "export_fab", fake_export)

    rc = cli_app.main(["manual-route", str(state_path), str(ws / "generated")])
    if not late_change:
        assert rc == 0
        assert prior_zip.read_bytes() == b"zip"
        receipt = json.loads((pd / "WIDGET.verification.receipt.json").read_text())
        assert receipt["attempt_generation"] == 31
        assert receipt["fab_archive_sha256"] == hashlib.sha256(prior_zip.read_bytes()).hexdigest()
    else:
        assert rc == 7
        assert prior_zip.read_bytes() == b"prior delivery"
        receipt = json.loads((pd / "WIDGET.verification.receipt.json").read_text())
        gate = json.loads((state_path.parent / "build_gate.json").read_text())
        result = json.loads((manual_dir / "last_route_result.json").read_text())
        message = receipt["message"]
        assert result["rc"] == 7 and result["stage"] == "verify"
        assert message in result["verify"]["reasons"]
        assert not receipt["ok"] and not receipt["fab_acceptable"]
        assert gate["attempt_generation"] == 31 and gate["rc"] == 7
        assert gate["message"] == message and gate["failure_kind"] == result["verify"]["failure_kind"]
        if late_change == "question":
            assert gate["stage"] == "functional_spec" and gate["failure_kind"] == "electrical_conflict"
            assert cli_app._load_state(state_path).open_questions[0].text == "Exact input load?"
        else:
            assert "resynthesize" in message.lower()
    # Compose was invoked with the manual layout against the project dir.
    cmd = seen["cmd"]
    assert "kicraft.cli.compose_subcircuits" in cmd
    assert "--manual-layout" in cmd and "--route" in cmd
    assert str(manual_dir / "manual_layout.json") in cmd
    assert seen["cwd"] == str(pd)
    # The routed candidate was promoted over the seed board.
    assert (pd / "WIDGET.kicad_pcb").read_text(encoding="utf-8") == "ROUTED"


@pytest.mark.parametrize("detached", ["state", "missing-state-file", "sidecar", "mismatch"])
def test_manual_admission_refuses_detached_review_before_native_work(tmp_path, monkeypatch, detached):
    from kicraft import layout_history
    from kicraft.design.models import IntentSlot
    from kicraft.server.electrical_session import digest

    state = _state_stub()
    state.intent = IntentSlot(goal="Reviewed fixture")
    plan = {"graph": "approved"}
    if detached in {"sidecar", "mismatch"}:
        state.electrical_plan = plan
    state_path = tmp_path / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    if detached != "missing-state-file":
        state_path.write_text(state.model_dump_json())
    project_dir = tmp_path / "WIDGET"
    manual_dir = project_dir / ".experiments" / "manual"
    manual_dir.mkdir(parents=True)
    (manual_dir / "manual_layout.json").write_text("{}")
    pcb = project_dir / "WIDGET.kicad_pcb"
    pcb.write_bytes(b"unchanged seed")
    if detached != "sidecar":
        (project_dir / "WIDGET_autoplacer.json").write_text(json.dumps({
            "electrical_plan_sha256": "different" if detached == "mismatch" else digest(plan),
        }))

    def forbidden(*a, **kw):
        pytest.fail("Manual admission reached native work with detached authority")

    monkeypatch.setattr(cli_app, "_preflight_project_router", forbidden)
    monkeypatch.setattr(layout_history, "run_capture", forbidden)
    monkeypatch.setenv("KICRAFT_ATTEMPT_GENERATION", "19")
    before = state_path.read_bytes() if state_path.exists() else None
    assert cli_app.main(["manual-route", str(state_path), str(project_dir)]) == 3
    if before is None:
        assert not state_path.exists()
    else:
        assert state_path.read_bytes() == before
    assert pcb.read_bytes() == b"unchanged seed"
    gate = json.loads((state_path.parent / "build_gate.json").read_text())
    assert gate["rc"] == 3 and gate["attempt_generation"] == 19
    assert gate["failure_kind"].startswith("electrical_") and gate["message"]


@pytest.mark.parametrize("command", ["build", "synthesize"])
def test_pending_review_records_early_generation_refusal(tmp_path, monkeypatch, command):
    from kicraft.design.models import ConversationState, IntentSlot, Question

    state_path = tmp_path / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    state = ConversationState(
        project_stem="WIDGET", intent=IntentSlot(goal="Reviewed fixture"),
        electrical_plan={"pending_requirements": "new decision"},
        open_questions=[Question(text="Which operating point?", stage="architecture", blocking=True)],
    )
    original = state.model_dump_json()
    state_path.write_text(original)
    out_dir = tmp_path / "generated"
    monkeypatch.setenv("KICRAFT_ATTEMPT_GENERATION", "22")
    monkeypatch.setenv("KICRAFT_BUILD_LOG", "external")
    monkeypatch.setattr(cli_app, "run_synth", lambda *a, **k: pytest.fail("Unapproved synthesis"))
    assert cli_app.main([command, str(state_path), str(out_dir)]) == 3
    gate = json.loads((state_path.parent / "build_gate.json").read_text())
    assert gate["attempt_generation"] == 22 and gate["stage"] == "architecture" and gate["rc"] == 3
    assert gate["failure_kind"] == "electrical_conflict" and not gate["fab_acceptable"]
    assert state_path.read_text() == original and not out_dir.exists()
