"""Tests for the resumable, non-mutating stage debug CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kicraft.server import stage_driver


def _intent_candidate() -> dict:
    return {
        "goal": "USB-powered status LED.",
        "constraints": ["3.3 V logic"],
        "named_parts": [],
        "inferred_expertise": "intermediate",
        "assumptions": ["Rectangular board (defaulted)"],
        "project_stem": "STATUS_LED",
    }


@pytest.mark.parametrize("automatic", [False, True])
def test_debug_draft_writes_complete_artifact_without_state(tmp_path, monkeypatch, capsys, automatic):
    brief = tmp_path / "brief.txt"
    brief.write_text("USB-powered status LED.\n", encoding="utf-8")
    slot = _intent_candidate()

    def run(workspace, text, stages, *, progress, review_before_commit, auto_default_questions, **kwargs):
        assert workspace != tmp_path and text == brief.read_text() and stages == ["intent"]
        assert review_before_commit
        assert auto_default_questions is (True if automatic else None)
        progress({"kind": "stage_start", "stage": "intent"})
        progress({"kind": "candidate_review", "stage": "intent", "attempt": 1})
        result = {
            "stage": "intent",
            "needs_review": True,
            "commit_ok": False,
            "slot": slot,
            "diagnostics": [],
            "cost_usd": 0.001,
            "attempts": 1,
            "rounds": None,
            "tool_calls": None,
            "wall_s": 0.1,
            "cpu_s": 0.0,
            "provider_ok": True,
            "schema_ok": True,
            "semantic_clean": True,
            "repair_required": False,
            "fab_safe": True,
            "debug_context": {"raw_response": json.dumps(slot)},
        }
        return {"status": "needs_review", "results": [result]}

    monkeypatch.setattr(stage_driver, "run_session", run)
    rc = stage_driver.main(
        [
            "debug-draft",
            "--workspace",
            str(tmp_path),
            "--stage",
            "intent",
            "--brief-file",
            str(brief),
            *(["--auto-default-questions"] if automatic else []),
        ]
    )

    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "needs_review"
    artifact = json.loads(Path(summary["artifact"]).read_text(encoding="utf-8"))
    assert artifact["version"] == 1
    assert artifact["basis_sha256"] == "absent"
    assert artifact["brief"] == "USB-powered status LED.\n"
    assert artifact["result"]["slot"] == slot
    if automatic:
        assert summary["assumptions"] == slot["assumptions"]
        assert artifact["assumptions"] == slot["assumptions"]
    else:
        assert "assumptions" not in summary
    assert [event["kind"] for event in artifact["events"]] == [
        "stage_start",
        "candidate_review",
    ]
    assert not (tmp_path / ".kicraft" / "state.json").exists()


def test_debug_draft_exposes_material_question_without_mutating_accepted_state(
    tmp_path, monkeypatch, capsys
):
    brief = tmp_path / "brief.txt"
    brief.write_bytes(b"A LoRa node.\r\n")
    state_path = tmp_path / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    snapshot = b'{"intent":{"goal":"A LoRa node."}}\n'
    state_path.write_bytes(snapshot)
    question = {"text": "What antenna impedance must be matched?", "material": True}

    def run(workspace, text, stages, **kwargs):
        assert workspace != tmp_path and text.encode() == brief.read_bytes()
        isolated = workspace / ".kicraft" / "state.json"
        assert isolated.read_bytes() == snapshot
        assert (workspace / "brief.txt").read_bytes() == brief.read_bytes()
        isolated.write_text('{"open_questions":[]}')
        return {"status": "awaiting_input", "results": [], "questions": [question]}

    monkeypatch.setattr(stage_driver, "run_session", run)
    assert stage_driver.main([
        "debug-draft", "--workspace", str(tmp_path), "--stage", "architecture", "--brief-file", str(brief),
    ]) == 0

    summary = json.loads(capsys.readouterr().out)
    artifact = json.loads(Path(summary["artifact"]).read_text())
    assert artifact["basis_sha256"] == hashlib.sha256(snapshot).hexdigest()
    assert summary["status"] == "needs_input"
    assert artifact["result"]["questions"] == [question]
    assert state_path.read_bytes() == snapshot


def test_debug_cli_cannot_accept_an_artifact(tmp_path):
    state_path = tmp_path / ".kicraft" / "state.json"
    state_path.parent.mkdir()
    state_path.write_text("{}\n")
    with pytest.raises(SystemExit) as exc:
        stage_driver.main(["debug-commit", "--workspace", str(tmp_path)])
    assert exc.value.code == 2
    assert state_path.read_text() == "{}\n"
