"""Required portable checks; the private rehearsal additionally uses both real checkouts."""
from __future__ import annotations

import json

import pytest

from kicraft.eval.electrical_rollback import _publication_rehearsal, restore_legacy_snapshot
from kicraft.server import web
from kicraft.server.electrical_session import digest


BRIEF = b"Retained requirements\r\nExact bytes."


def _snapshot(plan_updates=None, **extra):
    return json.dumps({
        "project_stem": "BOARD", "intent": {"goal": BRIEF.decode()},
        "electrical_plan": {"graph": "accepted", "brief": digest(BRIEF.decode()), **(plan_updates or {})},
        "stage_status": {stage: {"ok": True} for stage in web.DESIGN_STAGES}, **extra,
    }, indent=2).encode() + b"\n"


@pytest.mark.parametrize(("state", "brief"), [
    (_snapshot({"schema_version": 2}), BRIEF),
    (_snapshot({"pending_requirements": "still awaiting consent"}), BRIEF),
    (_snapshot(artifacts={"project_dir": "generated/attempt-0/BOARD"}), BRIEF),
    (_snapshot(), BRIEF.replace(b"\r\n", b"\n")),
])
def test_rollback_rejects_unrecognized_pending_or_unbound_snapshots(tmp_path, state, brief):
    workspace = tmp_path / "restore"
    with pytest.raises(ValueError):
        restore_legacy_snapshot(workspace, state, brief)
    assert not workspace.exists()


def test_rollback_preserves_snapshot_bytes_and_fences_stale_manual_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_STORE", None)

    def unexpected_notice(*_args, **_kwargs):
        pytest.fail("a stale generation tried to notify the project owner")

    monkeypatch.setattr(web.notify, "notify_run_event", unexpected_notice)
    original = _snapshot()
    report = _publication_rehearsal(
        tmp_path, original, _snapshot({"schema_version": 2}), BRIEF, old_web=False,
    )
    assert not report["pre_fence_downloadable"] and not report["post_fence_downloadable"]
    assert report["restored_generation"] > report["retired_generation"]
    paths = list((tmp_path / "projects").glob("*/*/.kicraft/state.json"))
    assert len(paths) == 1 and paths[0].read_bytes() == original
    assert not (paths[0].parent.parent / "kicraft_project.zip").exists()
    assert json.loads((tmp_path / "quarantined-upgrade/.kicraft/state.json").read_bytes())[
        "electrical_plan"]["schema_version"] == 2
