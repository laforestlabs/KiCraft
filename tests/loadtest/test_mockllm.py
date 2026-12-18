"""Tests for the mock-LLM provider mode (kicraft/loadtest/mockllm.py + make_client)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from kicraft.loadtest import mockllm
from kicraft.server.config import Settings

_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "kicraft"
    / "loadtest"
    / "fixtures"
    / "transcript_rc_lowpass.json"
)


# --- transcript reconstruction ------------------------------------------------
def test_transcript_from_state_reconstructs_every_committed_stage():
    state = {
        "project_stem": "DEMO",
        "intent": {"summary": "x", "assumptions": []},
        "functional_spec": {"blocks": []},
        "architecture": {"sheets": []},
        "bom": {
            "parts": [
                {
                    "ref": "R1",
                    "value": "1k",
                    "symbol": "Device:R",
                    "footprint": "Resistor_SMD:R_0603_1608Metric",
                    "sheet": "MAIN",
                }
            ],
            "connections": [
                {
                    "net_name": "N",
                    "sheet": "MAIN",
                    "endpoints": [{"ref": "R1", "pin": "1"}],
                }
            ],
            "no_connect_pins": [{"ref": "R1", "pin": "2"}],
        },
    }
    t = mockllm.transcript_from_state(state)
    assert t["stem"] == "DEMO"
    assert set(t["stages"]) == {"intent", "functional_spec", "architecture", "bom", "wiring"}
    # intent slot carries project_stem (the driver pops it before commit)
    assert json.loads(t["stages"]["intent"])["project_stem"] == "DEMO"
    bom_slot = json.loads(t["stages"]["bom"])
    assert list(bom_slot) == ["groups", "assumptions", "substitutions"]
    assert bom_slot["groups"][0]["reference_prefix"] == "R"
    assert bom_slot["groups"][0]["quantity"] == 1
    wiring = json.loads(t["stages"]["wiring"])
    assert wiring["pins"] == [
        {"ref": "R1", "pin": "1", "net": "N"},
        {"ref": "R1", "pin": "2", "no_connect": True},
    ]


def test_transcript_from_state_partial_state_yields_partial_transcript():
    t = mockllm.transcript_from_state({"project_stem": "P", "intent": {"a": 1}})
    assert set(t["stages"]) == {"intent"}


def test_committed_fixture_has_the_full_design_chain():
    t = mockllm.load_transcript(_FIXTURE)
    assert set(t["stages"]) == {"intent", "functional_spec", "architecture", "bom", "wiring"}


# --- MockClient surface -------------------------------------------------------
def test_mockclient_returns_stage_text_at_zero_cost():
    t = {"stem": "S", "stages": {"intent": '{"ok": 1}', "bom": '{"parts": []}'}}
    c = mockllm.MockClient(transcript=t)
    res = c.chat([{"role": "user", "content": "hi"}], meta_ctx={"stage": "intent"})
    assert res["text"] == '{"ok": 1}'
    assert res["cost_usd"] == 0.0
    assert res["finish_reason"] == "stop"
    # tool path (BOM) keys off the same meta_ctx and is also free
    calls = []
    res2 = c.chat_with_tools(
        [], [], lambda n, a: calls.append(n) or "out", meta_ctx={"stage": "bom"}
    )
    assert res2["text"] == '{"parts": []}'
    assert res2["cost_usd"] == 0.0
    assert calls == []  # tools not invoked by default


def test_mockclient_runs_bom_tools_when_enabled():
    t = {"stem": "S", "stages": {"bom": "{}"}}
    c = mockllm.MockClient(transcript=t, run_bom_tools=True)
    calls = []
    c.chat_with_tools([], [], lambda n, a: calls.append(n) or "out", meta_ctx={"stage": "bom"})
    assert calls == ["list_parts"]


def test_mockclient_guard_never_spends():
    c = mockllm.MockClient(transcript={"stages": {}})
    st = c.guard.status()
    assert st["spent_total_usd"] == 0.0 and st["mock"] is True
    c.guard.record("m", 1, 1, 9.99)  # no-op, must not raise
    assert c.guard.status()["spent_total_usd"] == 0.0


def test_mockclient_unknown_stage_returns_empty_object():
    c = mockllm.MockClient(transcript={"stages": {"intent": "{}"}})
    assert c.chat([], meta_ctx={"stage": "wiring"})["text"] == "{}"


def test_mockclient_without_transcript_raises_clearly(monkeypatch):
    monkeypatch.delenv("KICRAFT_MOCK_TRANSCRIPT", raising=False)
    c = mockllm.MockClient()
    with pytest.raises(RuntimeError, match="no transcript"):
        c.chat([], meta_ctx={"stage": "intent"})


def test_recording_client_captures_committed_text():
    class _Inner:
        s, guard = object(), object()

        def chat(self, messages, **kw):
            return {"text": '{"slot": 1}', "cost_usd": 0.01}

        def chat_with_tools(self, messages, tools, executor, **kw):
            return {"text": '{"bom": 1}', "cost_usd": 0.02}

    rec = mockllm.RecordingClient(_Inner())
    rec.chat([], meta_ctx={"stage": "intent"})
    rec.chat_with_tools([], [], None, meta_ctx={"stage": "bom"})
    assert rec.transcript["stages"] == {"intent": '{"slot": 1}', "bom": '{"bom": 1}'}


# --- make_client factory: prod no-op unless explicitly switched ---------------
def test_make_client_defaults_to_real_client(monkeypatch, tmp_path):
    pytest.importorskip("requests")  # client.py imports requests at module load
    monkeypatch.delenv("KICRAFT_LLM_MODE", raising=False)
    from kicraft.server.client import CappedOpenRouterClient, make_client

    s = Settings(api_key="test-key", ledger_path=tmp_path / "ledger.db")
    assert isinstance(make_client(s), CappedOpenRouterClient)


@pytest.mark.parametrize("mode", ["mock", "replay"])
def test_make_client_returns_mockclient_in_mock_modes(monkeypatch, mode):
    pytest.importorskip("requests")  # client.py imports requests at module load
    monkeypatch.setenv("KICRAFT_LLM_MODE", mode)
    from kicraft.server.client import make_client

    # No settings and no OPENROUTER_API_KEY needed for the mock path.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert isinstance(make_client(), mockllm.MockClient)


# --- full pipeline integration (needs KiCad; skips where absent) --------------
def _kicad_available() -> bool:
    if shutil.which("kicad-cli") is None:
        return False
    try:
        import pcbnew  # noqa: F401

        return True
    except Exception:
        return False


@pytest.mark.skipif(not _kicad_available(), reason="kicad-cli / pcbnew not available")
def test_replay_and_explicit_consent_drive_full_session_at_zero_cost(
    tmp_path, monkeypatch, reviewed_replay
):
    """Replay interpretation through the mock gateway, then compile only after assent."""
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.server.electrical_session import CONFIRM
    from kicraft.server.session import read_state, remaining_stages, run_session

    brief, transcript = reviewed_replay
    path = tmp_path / "intent-transcript.json"
    path.write_text(json.dumps(transcript))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("KICRAFT_MOCK_TRANSCRIPT", str(path))
    workspace = tmp_path / "workspace"

    parked = run_session(workspace, brief, DESIGN_STAGES)
    assert parked["status"] == "awaiting_input" and parked["guard"]["spent_total_usd"] == 0.0
    state = read_state(workspace)
    assert state["architecture"] is None and state["open_questions"][0]["answer"] is None
    decision = parked["questions"][0]
    accepted = run_session(
        workspace, brief, DESIGN_STAGES[1:],
        answers=[{"text": decision["text"], "answer": CONFIRM, "decision_id": decision["decision_id"]}],
    )
    assert accepted["status"] == "ok", accepted.get("message")
    assert accepted["receipt"] is not None
    committed = {row["stage"] for result in (parked, accepted)
                 for row in result["results"] if row["commit_ok"]}
    assert committed == set(DESIGN_STAGES)
    assert remaining_stages(read_state(workspace)) == []
