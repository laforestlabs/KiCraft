"""Tests for the LLM-stage replay / full-pipeline harness (stage_driver).

Pure units, no network: the per-run budget guard, the mock-mode budget client,
and the frozen-state seeding + brief recovery of ``drive_replay`` (via a
monkeypatched ``drive_chain`` so no stage-prep subprocess or model call runs).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from kicraft.server import stage_pipeline as sd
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


def test_drive_replay_seeds_temp_workspace_and_recovers_brief(tmp_path, monkeypatch):
    state = {"intent": {"goal": "Build a CAN bus node"}, "bom": {"parts": [], "connections": []}}
    sp = tmp_path / "state.json"
    sp.write_text(json.dumps(state))

    captured = {}

    def _fake_drive_chain(stages, brief, workspace, **kw):
        captured["stages"] = list(stages)
        captured["brief"] = brief
        captured["workspace"] = str(workspace)
        captured["client_is_fake"] = kw.get("client") is fake_client
        captured["seeded_state"] = json.loads((workspace / ".kicraft" / "state.json").read_text())
        return (
            [{"stage": stages[0], "commit_ok": True}],
            {"spent_total_usd": 0.0},
            str(workspace / ".kicraft" / "state.json"),
        )

    monkeypatch.setattr(sd, "drive_chain", _fake_drive_chain)
    fake_client = object()

    out = drive_replay(str(sp), "wiring", client=fake_client)

    assert out["all_committed"] is True
    assert out["brief"] == "Build a CAN bus node"
    assert captured["stages"] == ["wiring"]
    assert captured["brief"] == "Build a CAN bus node"
    assert captured["client_is_fake"] is True
    # source untouched, replay workspace holds a copy
    assert sp.read_text() == json.dumps(state)
    assert captured["seeded_state"] == state
    assert captured["workspace"] != str(tmp_path)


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
    monkeypatch.setattr(sd, "drive_stage", interpret)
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


@pytest.mark.parametrize("wiring_complete", [False, True])
def test_full_pipeline_keeps_stage_caps_and_requires_durable_wiring(
    tmp_path, monkeypatch, wiring_complete
):
    base = _FakeBase(0.42)

    def budget_client(budget):
        return SimpleNamespace(guard=_BudgetGuard(base, budget))

    caps = {}

    def draft(client, stage, brief, state_path, _ws, tokens, retries, **_kwargs):
        caps[stage] = (tokens, retries)
        if stage == "intent":
            state = {"intent": {"goal": brief}}
            base.spent += 0.04
        else:
            # The cap must still include the interpretation spend after the
            # session moves to its downstream stage segment.
            with pytest.raises(BudgetExceeded):
                client.guard.preflight(call_ceiling_usd=0.061)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if stage == "wiring":
                state["wiring_complete"] = wiring_complete
            elif stage == "bom":
                state["bom"] = {"no_connect_pins": [{"ref": "J1", "pin": "1"}]}
            else:
                state[stage] = {}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        return {"stage": stage, "commit_ok": True}

    builds = []

    def build(cmd, *, cwd):
        builds.append(cwd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sd, "make_budget_client", budget_client)
    monkeypatch.setattr(sd, "drive_stage", draft)
    monkeypatch.setattr(sd, "run_design_cli", build)

    result = run_pipeline(
        "A test header", tmp_path, budget_usd=0.10, max_tokens=12000, max_retries=6
    )
    assert caps == {
        "intent": (12000, 6),
        "functional_spec": (12000, 6),
        "architecture": (16384, 6),
        "bom": (16384, 6),
        "wiring": (12000, 7),
    }
    assert result["status"] == "ok"
    assert result["all_committed"] is wiring_complete
    assert result["build_rc"] == (0 if wiring_complete else None)
    assert builds == ([tmp_path] if wiring_complete else [])
