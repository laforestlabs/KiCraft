"""Tests for the LLM-stage replay / full-pipeline harness (stage_driver).

Pure units, no network: the per-run budget guard, the mock-mode budget client,
and the frozen-state seeding + brief recovery of ``drive_replay`` (via a
scripted session so no model call runs).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.server import session, stage_pipeline as sd
from kicraft.server.spend_guard import BudgetExceeded
from kicraft.server.stage_pipeline import (
    _BudgetGuard,
    drive_replay,
    make_budget_client,
    run_pipeline,
)


class _FakeBase:
    """A minimal SpendGuard stand-in with a mutable spend total."""

    def __init__(self, spent: float = 0.0):
        self.spent = spent

    def spent_total(self) -> float:
        return self.spent

    def preflight(self, call_ceiling_usd=0.0, run_id=None) -> None:  # no-op base ceilings
        return None

    def status(self) -> dict:
        return {"spent_total_usd": self.spent, "daily_remaining_usd": 1.0}

    def record(self, *a, **k) -> None:
        return None

    def record_stage(self, *a, **k) -> None:
        return None


def test_budget_guard_refuses_once_budget_exhausted():
    base = _FakeBase(0.0)
    g = _BudgetGuard(base, 0.25)
    g.preflight(call_ceiling_usd=0.001)  # under budget -> ok
    base.spent = 0.25
    with pytest.raises(BudgetExceeded):
        g.preflight(call_ceiling_usd=0.001)


def test_budget_guard_measures_only_its_own_run():
    # The snapshot is taken at construction, so a pre-existing global total
    # does not count against this run's budget.
    base = _FakeBase(spent=12.40)
    g = _BudgetGuard(base, 0.25)
    g.preflight(call_ceiling_usd=0.001)  # delta 0.0 -> ok
    base.spent = 12.40 + 0.24
    g.preflight(call_ceiling_usd=0.001)  # reservation still fits
    base.spent = 12.40 + 0.25
    with pytest.raises(BudgetExceeded):
        g.preflight(call_ceiling_usd=0.001)


def test_budget_guard_reserves_full_next_call_before_dispatch():
    base = _FakeBase(spent=5.0)
    guard = _BudgetGuard(base, 0.25)
    base.spent = 5.19
    guard.preflight(call_ceiling_usd=0.05)
    with pytest.raises(BudgetExceeded, match="next call ceiling"):
        guard.preflight(call_ceiling_usd=0.061)





def test_make_budget_client_mock_mode_skips_wrapper(monkeypatch):
    monkeypatch.setenv("KICRAFT_LLM_MODE", "mock")
    client = make_budget_client(0.25)
    # mock client carries a NullGuard, not the budget wrapper
    assert not isinstance(client.guard, _BudgetGuard)


def test_drive_replay_bad_state_path():
    out = drive_replay("/nonexistent/state.json", "wiring")
    assert "error" in out
    assert "not found" in out["error"]


def test_drive_replay_bad_stage(tmp_path):
    state = {"intent": {"goal": "Build a thing"}, "bom": {"parts": []}}
    sp = tmp_path / "state.json"
    sp.write_text(json.dumps(state))
    out = drive_replay(str(sp), "not_a_stage")
    assert "error" in out
    assert "unsupported stage" in out["error"]


@pytest.mark.parametrize("with_original", [False, True])
def test_drive_replay_seeds_private_workspace_and_prefers_original_brief(
    tmp_path, monkeypatch, with_original
):
    state = {"intent": {"goal": "Model's CAN bus summary"}, "bom": {"parts": [], "connections": []}}
    sp = tmp_path / ".kicraft" / "state.json"
    sp.parent.mkdir()
    snapshot = json.dumps(state).encode()
    sp.write_bytes(snapshot)
    original = "Build a CAN bus node. Keep the 120 Ω termination.\r\n"
    brief_path = tmp_path / "brief.txt"
    if with_original:
        brief_path.write_bytes(original.encode())
    expected = original if with_original else state["intent"]["goal"]
    trace = []
    fake_client = object()

    def run(workspace, brief, stages, *, attempt_observer, client, **kwargs):
        assert workspace != tmp_path
        assert (workspace / "brief.txt").is_file() is with_original
        if with_original:
            assert (workspace / "brief.txt").read_bytes() == original.encode()
        assert brief == expected
        assert stages == ["wiring"] and client is fake_client
        seeded = workspace / ".kicraft" / "state.json"
        assert seeded.read_bytes() == snapshot
        seeded.write_text(json.dumps({
            **state,
            "bom": {"parts": [], "no_connect_pins": [{"ref": "J1", "pin": "1"}]},
            "wiring_complete": True,
        }))
        attempt_observer({"provider_attempt": 1})
        return {
            "status": "ok",
            "results": [{"stage": stages[0], "commit_ok": True}],
            "guard": {"spent_total_usd": 0.0},
        }

    monkeypatch.setattr(session, "run_session", run)
    out = drive_replay(str(sp), "wiring", client=fake_client, attempt_observer=trace.append)
    assert out["all_committed"] is True
    assert out["brief"] == expected
    assert out["brief_source"] == ("brief.txt" if with_original else "intent.goal")
    assert Path(out["state_path"]).read_bytes() != snapshot
    assert sp.read_bytes() == snapshot
    assert trace == [{"provider_attempt": 1}]
    if with_original:
        assert brief_path.read_bytes() == original.encode()


@pytest.mark.parametrize("with_trace", [False, True])
def test_replay_cli_writes_trace_only_when_requested(tmp_path, monkeypatch, capsys, with_trace):
    from kicraft.server import stage_driver

    trace_path = tmp_path / "attempts.jsonl"
    captured = {}

    def fake_drive_replay(*args, **kwargs):
        captured["observer"] = kwargs.get("attempt_observer")
        if captured["observer"] is not None:
            captured["observer"]({"provider_attempt": 1, "candidate": {"connections": []}})
            captured["observer"]({"provider_attempt": 2, "commit_result": {"ok": True}})
        return {
            "workspace": str(tmp_path / "workspace"),
            "state_path": str(tmp_path / "workspace" / ".kicraft" / "state.json"),
            "all_committed": True,
        }

    monkeypatch.setattr(stage_driver, "drive_replay", fake_drive_replay)
    argv = ["replay", "--state", "state.json", "--stage", "wiring"]
    if with_trace:
        argv += ["--trace-jsonl", str(trace_path)]
    assert stage_driver.main(argv) == 0

    output = capsys.readouterr().out
    if with_trace:
        rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
        assert [row["provider_attempt"] for row in rows] == [1, 2]
        assert f"trace: {trace_path.resolve()}" in output
    else:
        assert captured["observer"] is None
        assert not trace_path.exists()
        assert "trace:" not in output


@pytest.mark.parametrize("saved_intent", [False, True])
def test_run_cli_parks_for_reviewed_consent(tmp_path, monkeypatch, capsys, saved_intent):
    from kicraft.design.models import ConversationState, IntentSlot
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server import stage_driver
    from kicraft.server.electrical_session import CONFIRM

    _, brief, facts, _, _ = next(inventory())
    intent = IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )
    state_path = tmp_path / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    interpreted = ConversationState(intent=intent).model_dump_json()
    if saved_intent:
        state_path.write_text(interpreted, encoding="utf-8")

    base = _FakeBase()
    client = SimpleNamespace(guard=_BudgetGuard(base, 0.25))

    def interpret(active_client, stage, _brief, path, *_args, **_kwargs):
        assert not saved_intent and stage == "intent", "park must not dispatch another stage"
        assert active_client is client
        base.spent = 0.014
        path.write_text(interpreted, encoding="utf-8")
        return {"stage": stage, "commit_ok": True, "cost_usd": base.spent}

    def create_client(budget):
        assert not saved_intent, "reviewed resume must not require provider credentials"
        return client

    monkeypatch.setattr(sd, "make_budget_client", create_client)
    monkeypatch.setattr(session, "drive_stage", interpret)
    monkeypatch.setattr(sd, "run_design_cli", lambda *a, **kw: pytest.fail("built without consent"))

    assert stage_driver.main(["run", "--brief", brief, "--workspace", str(tmp_path)]) == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    question = state["open_questions"][0]
    assert state["electrical_plan"] and state["architecture"] is None
    assert question["answer"] is None and question["blocking"]
    output = capsys.readouterr().out
    assert question["text"] in output
    assert CONFIRM in output
    assert f"state: {state_path}" in output
    assert "build rc: skipped" in output
    spent = "unavailable" if saved_intent else "$0.014000"
    assert f"total spent: {spent}" in output

    # A new brief cannot silently re-use or clear a saved consent question.
    before = state_path.read_bytes()
    changed = run_pipeline(brief + " Add another channel.", tmp_path)
    assert changed["status"] == "failed"
    assert changed["failure_kind"] == "electrical_conflict"
    assert changed["last_stage"] == "intent" and changed["message"]
    assert not changed["all_committed"] and state_path.read_bytes() == before


@pytest.mark.parametrize("command", ["run", "replay"])
def test_cli_shows_applied_profile_without_requesting_consent(tmp_path, monkeypatch, capsys, command):
    from kicraft.design.models import ConversationState, IntentSlot
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server import stage_driver
    from kicraft.server.electrical_session import CONFIRM

    _, brief, facts, _, _ = next(inventory())
    assumption = "Which legend style? → Compact (defaulted)"
    intent = IntentSlot(
        goal=brief,
        assumptions=[assumption],
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    source = tmp_path / ".kicraft" / "state.json"
    source.parent.mkdir()
    snapshot = ConversationState(intent=intent).model_dump_json()
    source.write_text(snapshot, encoding="utf-8")
    monkeypatch.setattr(sd, "make_budget_client", lambda *_: pytest.fail("profile required a provider"))
    monkeypatch.setattr(sd, "run_design_cli", lambda *a, **kw: pytest.fail("built an intermediate stage"))
    if command == "run":
        args = ["run", "--brief", brief, "--workspace", str(tmp_path), "--stages", "architecture"]
    else:
        args = ["replay", "--state", str(source), "--stage", "architecture"]

    assert stage_driver.main([*args, "--auto-default-questions"]) == 0
    output = capsys.readouterr().out
    assert assumption in output and CONFIRM not in output
    assert "Automatically selected operating decisions to review:" in output
    state_line = next(line for line in output.splitlines() if line.startswith("state: "))
    state_path = Path(state_line.removeprefix("state: "))
    state = json.loads(state_path.read_bytes())
    decision, = state["electrical_plan"]["decisions"]
    assert decision["source"] == "autonomous"
    for key in ("answer", "rationale", "implications"):
        assert decision[key] in output
    assert state["architecture"] and not state["open_questions"]
    if command == "replay":
        assert source.read_text(encoding="utf-8") == snapshot


def test_run_cli_requires_explicit_stock_exception_even_when_defaulting(tmp_path, monkeypatch, capsys):
    from kicraft.design.models import ConversationState, IntentSlot, Question
    from kicraft.server import stage_driver

    brief = "Use the specified sensor for a controller board."
    question = Question(
        stage="bom",
        decision_id="stock:pending-sensor-order",
        text="The specified sensor is unavailable. Proceed with the exact order anyway?",
        options=["Proceed with the exact order", "Change the brief"],
        blocking=True,
    )
    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    snapshot = ConversationState(intent=IntentSlot(goal=brief), open_questions=[question]).model_dump_json()
    path.write_text(snapshot, encoding="utf-8")
    monkeypatch.setattr(sd, "make_budget_client", lambda *_: pytest.fail("stock rejection required a provider"))
    monkeypatch.setattr(sd, "run_design_cli", lambda *a, **kw: pytest.fail("built without a stock decision"))

    assert stage_driver.main([
        "run", "--brief", brief, "--workspace", str(tmp_path), "--auto-default-questions",
    ]) == 1
    output = capsys.readouterr().out
    assert "Failure at bom: electrical_unavailable" in output
    assert question.text in output and "Review the exact order." in output
    assert "parked" not in output
    assert path.read_text(encoding="utf-8") == snapshot


@pytest.mark.parametrize("wiring_complete", [False, True])
def test_full_pipeline_keeps_requested_limits_and_requires_durable_wiring(
    tmp_path, monkeypatch, wiring_complete
):
    base = _FakeBase(0.42)

    def budget_client(budget):
        return SimpleNamespace(guard=_BudgetGuard(base, budget))

    def run(workspace, brief, stages, *, client_factory, max_tokens, max_retries, **kwargs):
        assert (max_tokens, max_retries) == (12000, 6)
        active = client_factory()
        base.spent += 0.04
        assert client_factory() is active
        with pytest.raises(BudgetExceeded):
            active.guard.preflight(call_ceiling_usd=0.061)
        state_path = workspace / ".kicraft" / "state.json"
        state_path.parent.mkdir()
        state_path.write_text(json.dumps({
            "intent": {"goal": brief},
            "functional_spec": {},
            "architecture": {},
            "bom": {"no_connect_pins": [{"ref": "J1", "pin": "1"}]},
            "wiring_complete": wiring_complete,
        }))
        return {
            "status": "ok",
            "results": [{"stage": stage, "commit_ok": True} for stage in stages],
            "guard": active.guard.status(),
        }

    builds = []

    def build(cmd, *, cwd):
        builds.append(cwd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sd, "make_budget_client", budget_client)
    monkeypatch.setattr(session, "run_session", run)
    monkeypatch.setattr(sd, "run_design_cli", build)
    result = run_pipeline(
        "A test header", tmp_path, budget_usd=0.10, max_tokens=12000, max_retries=6
    )
    assert [row["stage"] for row in result["stages"]] == list(DESIGN_STAGES)
    assert result["status"] == "ok"
    assert result["all_committed"] is wiring_complete
    assert result["build_rc"] == (0 if wiring_complete else None)
    assert builds == ([tmp_path] if wiring_complete else [])


def test_partial_pipeline_does_not_build_without_the_other_milestones(tmp_path, monkeypatch):
    def run(workspace, brief, stages, **kwargs):
        state_path = workspace / ".kicraft" / "state.json"
        state_path.parent.mkdir()
        state_path.write_text(json.dumps({"intent": {"goal": brief}}))
        return {"status": "ok", "results": [{"stage": "intent", "commit_ok": True}]}

    monkeypatch.setattr(session, "run_session", run)
    monkeypatch.setattr(sd, "run_design_cli", lambda *a, **kw: pytest.fail("built partial design"))

    outcome = run_pipeline("A test header", tmp_path, stages=("intent",))
    assert outcome["all_committed"] is True
    assert outcome["build_rc"] is None
