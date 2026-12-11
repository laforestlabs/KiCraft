"""Event durability, ordering and attribution across web replay and activity history.

The web transcript used to be a single flat list: journal-only provenance events
were appended AFTER the final transcript, so an old attempt's failure could sit
behind a newer attempt's success, and a reopened page could not tell the current
attempt from history. These are pure-data tests: no NiceGUI, no pcbnew, no
provider.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from kicraft.server import activity, web


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A run whose durable dir is `tmp_path`."""
    monkeypatch.setattr(web, "_project_dir", lambda _state: tmp_path)
    return tmp_path


def _state(**over):
    state = {"events": [], "run_id": "p7-100", "_event_seq": 0, "journal": None}
    state.update(over)
    return state


def _kinds(events):
    return [event.get("kind") for event in events]


def _write_events(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _reopen_events(root):
    return web._replay_attempt_events(activity.current_attempt(activity.load_attempts(root)))


# ---- reading ---------------------------------------------------------------

def test_load_events_reads_and_tolerates_corrupt_lines(tmp_path):
    (tmp_path / "events.jsonl").write_text(
        '{"kind": "build_log", "text": "a"}\n'
        "not json -- skipped\n"
        "\n"  # blank -- skipped
        '{"kind": "stage", "text": "b"}\n'
        "[1, 2, 3]\n",  # non-dict JSON -- skipped
        encoding="utf-8",
    )
    evs = _reopen_events(tmp_path)
    assert [e.get("text") for e in evs] == ["a", "b"]


def test_load_events_missing_or_none_is_empty(tmp_path):
    assert activity.load_attempts(None) == []
    assert activity.load_attempts(tmp_path) == []  # no event files in this dir


def test_torn_final_line_is_ignored(tmp_path):
    """A snapshot interrupted mid-write leaves a torn last line, not a crash."""
    (tmp_path / "events.jsonl").write_text(
        '{"kind": "build_log", "text": "kept"}\n{"kind": "build_log", "text": "tor',
        encoding="utf-8")
    assert [e.get("text") for e in _reopen_events(tmp_path)] == ["kept"]


def test_metadata_free_legacy_transcript_stays_one_older_group(tmp_path):
    """A pre-envelope transcript has no run ids or sequence numbers: it must
    survive as its own history group, with its original order, without invented
    timestamps or reassignment to a newer attempt."""
    events = [
        {"kind": "build_log", "text": "legacy one"},
        {"kind": "build_log", "text": "legacy one"},
        {"kind": "stage_done", "stage": "intent"},
    ]
    _write_events(tmp_path / "events.jsonl", events)
    groups = activity.load_attempts(tmp_path)
    assert groups == [{"run_id": None, "legacy": True, "events": events, "started_at": ""}]
    assert activity.current_build_events(groups[0]) == events


# ---- writing ---------------------------------------------------------------

def test_record_stamps_an_envelope_and_journals_structural_kinds(root):
    state = _state()
    recorded = web._record_progress_event(
        state, {"kind": "work_unit_plan", "stage": "bom", "unit_id": "bom-s000"})

    assert recorded["version"] == 1
    assert recorded["run_id"] == "p7-100"
    assert recorded["seq"] == 1
    assert recorded["ts"]
    assert recorded["event_id"] == "p7-100:1"
    # Durable while the run is in flight: a crash still leaves the record.
    journaled = [json.loads(line)
                 for line in (root / "provenance.jsonl").read_text().splitlines()]
    assert [e["event_id"] for e in journaled] == ["p7-100:1"]


def test_token_deltas_stay_memory_only_but_are_stamped(root):
    """Deltas are high-volume and low-information: never journaled, but stamped
    so the final transcript merges deterministically."""
    state = _state()
    web._record_progress_event(state, {"kind": "reasoning_delta", "text": "private draft"})

    (event,) = state["events"]
    assert event["kind"] == "reasoning_delta" and event["text"] == "private draft"
    assert event["event_id"] == "p7-100:1"
    assert not (root / "provenance.jsonl").exists()


def test_journal_write_failure_keeps_live_activity(root):
    """A storage failure must degrade to a warning -- the run keeps streaming."""
    state = _state()
    state["journal"] = web._EventJournal(Path("/dev/null/provenance.jsonl"))

    web._record_progress_event(state, {"kind": "tool", "call_id": "c-1", "name": "x"})

    assert state["journal_failed"] is True
    assert state["events"][0]["kind"] == "tool"
    assert state["activity"]["tools"][0]["name"] == "x"


def test_tool_calls_and_results_pair_by_local_id(root):
    state = _state()
    for ordinal in (1, 2):
        web._record_progress_event(state, {
            "kind": "tool", "call_id": f"tok-{ordinal}", "name": "lookup_lcsc",
            "args": {"mpn": "TPS54331"}})
    for ordinal in (1, 2):
        web._record_progress_event(state, {
            "kind": "tool_result", "call_id": f"tok-{ordinal}", "name": "lookup_lcsc",
            "output": f"result {ordinal}", "ok": True, "duration_ms": 12,
            "output_chars": 8, "output_truncated": False})

    tools = state["activity"]["tools"]
    assert [t["call_id"] for t in tools] == ["tok-1", "tok-2"]
    assert [t["output"] for t in tools] == ["result 1", "result 2"]
    assert all(t["status"] == "returned" and t["duration_ms"] == 12 for t in tools)


# ---- reopen: ordering, no duplication, no stale state ----------------------

def test_reopen_shows_the_attempt_events_once_in_order(root):
    state = _state()
    web._record_progress_event(state, {"kind": "stage_start", "stage": "bom"})
    web._record_progress_event(
        state, {"kind": "tool", "call_id": "tok-1", "name": "lookup_lcsc", "args": {}})
    web._record_progress_event(
        state, {"kind": "tool", "call_id": "tok-2", "name": "lookup_lcsc", "args": {}})
    web._record_progress_event(
        state, {"kind": "tool_result", "call_id": "tok-1", "name": "lookup_lcsc",
                "output": "one", "ok": True})
    web._record_progress_event(
        state, {"kind": "tool_result", "call_id": "tok-2", "name": "lookup_lcsc",
                "output": "two", "ok": False})
    web._record_progress_event(
        state, {"kind": "retry", "stage": "bom", "failure_kind": "commit_rejected",
                "errors": ["missing footprint"]})
    web._record_progress_event(
        state, {"kind": "stage_diagnostic", "stage": "bom", "code": "unresolved_pin",
                "message": "U1 pin 7 unconnected"})
    web._record_progress_event(
        state, {"kind": "run_error", "failure_kind": "unexpected_error",
                "exception_type": "TimeoutError", "message": "TimeoutError: slow"})
    web._record_progress_event(state, {"kind": "run_finished", "status": "failed"})

    # The snapshot the finalize writes, WITHOUT calling _persist_project: the
    # journal alone must already carry the whole structural history.
    del state["events"]
    reopened = _reopen_events(root)
    assert _kinds(reopened) == [
        "stage_start", "tool", "tool", "tool_result", "tool_result", "retry",
        "stage_diagnostic", "run_error", "run_finished",
    ]
    assert [e["seq"] for e in reopened] == list(range(1, 10))
    assert len({e["event_id"] for e in reopened}) == 9


def test_snapshot_and_journal_are_not_duplicated_on_reopen(root):
    """events.jsonl and provenance.jsonl hold the same structural events; the
    merged read must yield one copy of each."""
    state = _state()
    web._record_progress_event(state, {"kind": "stage_start", "stage": "intent"})
    web._record_progress_event(state, {"kind": "stage_done", "stage": "intent", "ok": True})
    snapshot = web._serialize_events(state["events"], workspace=str(root))
    (root / "events.jsonl").write_text(snapshot, encoding="utf-8")

    reopened = _reopen_events(root)
    assert _kinds(reopened) == ["stage_start", "stage_done"]
    assert len(reopened) == 2


def test_event_id_deduplication_prefers_first_transcript_copy(tmp_path):
    first = {"run_id": "one", "event_id": "one:1", "kind": "build_start"}
    done = {"run_id": "one", "event_id": "one:2", "kind": "build_done", "ok": False}
    _write_events(tmp_path / "events.jsonl", [
        first, {**first, "kind": "build_done", "ok": True},
    ])
    _write_events(tmp_path / "provenance.jsonl", [
        {**first, "kind": "build_done", "ok": True}, done, {**done, "ok": True},
    ])
    assert _reopen_events(tmp_path) == [first, done]
    retained = activity.load_attempts(tmp_path, kinds=frozenset({"build_done"}))
    assert retained[0]["events"] == [done]


def test_journal_only_events_sort_inside_their_own_attempt(root):
    """A crash leaves journal-only events; they belong to the attempt that wrote
    them, not appended after whatever the snapshot already held."""
    older = {
        "kind": "stage_start", "stage": "intent", "version": 1, "run_id": "p9-old",
        "seq": 1, "ts": "2026-01-01T00:00:01+00:00", "event_id": "p9-old:1",
    }
    newer = {
        "kind": "run_started", "version": 1, "run_id": "p9-new", "seq": 1,
        "ts": "2026-02-01T00:00:00+00:00", "event_id": "p9-new:1",
    }
    journal_only = {
        "kind": "stage_done", "stage": "intent", "ok": False, "version": 1,
        "run_id": "p9-old", "seq": 2, "ts": "2026-01-01T00:00:02+00:00",
        "event_id": "p9-old:2",
    }
    (root / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in (older, newer)) + "\n", encoding="utf-8")
    (root / "provenance.jsonl").write_text(
        json.dumps(journal_only) + "\n", encoding="utf-8")

    groups = activity.load_attempts(root)
    assert [[e["event_id"] for e in g["events"]] for g in groups] == [
        ["p9-old:1", "p9-old:2"], ["p9-new:1"]]


def test_timestamped_journal_only_attempt_is_current_after_undated_transcript(tmp_path):
    _write_events(tmp_path / "events.jsonl", [
        {"kind": "build_log", "text": "pre-envelope"},
        {"kind": "run_finished", "status": "failed", "run_id": "undated", "event_id": "undated:3"},
    ])
    started = {
        "kind": "run_started", "run_id": "new", "event_id": "new:1",
        "ts": "2026-02-01T00:00:00+00:00",
    }
    _write_events(tmp_path / "provenance.jsonl", [started])
    groups = activity.load_attempts(tmp_path)
    assert [g["run_id"] for g in groups] == [None, "undated", "new"]
    assert _reopen_events(tmp_path) == [started]
    assert web._durable_attempt_outcome(tmp_path) == {"run_id": "new"}

    filtered = activity.load_attempts(tmp_path, kinds=frozenset({"run_finished"}))
    assert activity.current_attempt(filtered) == {**groups[-1], "events": []}


def test_newer_attempt_does_not_inherit_the_older_failure(root):
    """A continuation is history plus a fresh attempt: the older run_finished
    stays in its own group and the current one starts clean."""
    state = _state()
    web._record_progress_event(state, {"kind": "stage_start", "stage": "wiring"})
    web._record_progress_event(
        state, {"kind": "run_error", "failure_kind": "provider_error",
                "message": "provider_error: 503"})
    web._record_progress_event(state, {"kind": "run_finished", "status": "failed"})

    second = _start_attempt_for_test(state)
    web._record_progress_event(second, {"kind": "stage_start", "stage": "wiring"})
    web._record_progress_event(second, {"kind": "run_finished", "status": "ok"})

    attempts = activity.load_attempts(root)
    assert len(attempts) == 2
    assert attempts[0]["events"][-1]["status"] == "failed"
    current = activity.current_attempt(attempts)
    assert current["events"][0]["kind"] == "run_started"
    assert current["events"][-1]["status"] == "ok"
    assert current["events"][-1]["run_id"] != attempts[0]["events"][0]["run_id"]
    # And the reducer of the current attempt reports the CURRENT outcome.
    assert activity.reduce_activity(None, current["events"][0])["phase_status"] == "running"
    act = web._reduce_attempt_activity(web._replay_attempt_events(current))
    assert act["phase_status"] == "complete" and act["failure"] is None


@pytest.mark.parametrize("status", ["ok", "failed"])
def test_new_build_start_replaces_same_attempt_verdict_and_ignores_late_old_job(tmp_path, status):
    def row(seq, kind, **payload):
        return {"run_id": "one", "event_id": f"one:{seq}", "kind": kind, **payload}

    started = row(1, "run_started")
    synthesis = row(2, "stage_done", stage="wiring", ok=True)
    _write_events(tmp_path / "events.jsonl", [
        started, synthesis, row(3, "build_start", job_id=10),
        row(4, "build_log", text="9.11 old build failure"),
        row(5, "build_done", job_id=10, ok=status == "ok"),
        row(6, "run_finished", status=status, stage="place_route", support_report_id=8),
    ])
    current_start = row(7, "build_start", job_id=11)
    current_log = row(8, "build_log", text="9.14 current build failure")
    late_old_job = [
        row(9, "build_log", job_id=10, text="9.11 delayed old build failure"),
        row(10, "build_done", job_id=10, ok=False),
        row(11, "run_finished", job_id=10, status="failed", stage="place_route"),
    ]
    journal = tmp_path / "provenance.jsonl"
    _write_events(journal, [current_start, current_log, *late_old_job])

    attempt = activity.current_attempt(activity.load_attempts(tmp_path))
    assert activity.current_build_events(attempt) == [current_start, current_log]
    assert _reopen_events(tmp_path) == [started, synthesis, current_start, current_log]
    for events in (_reopen_events(tmp_path), attempt["events"]):
        act = web._reduce_attempt_activity(events)
        assert act["phase_status"] == "running"
        assert act["finished_at"] is None and act["failure"] is None
        assert act["last_activity"] == current_log["text"]
    assert web._durable_attempt_outcome(tmp_path) == {"run_id": "one"}

    # An untagged current terminal still owns the build; a late old-job log
    # must not replace its gate sentence with a previous job's reason.
    _write_events(journal, [
        current_start, current_log, *late_old_job,
        row(12, "run_finished", status="failed", stage="place_route"),
    ])
    assert web._durable_attempt_outcome(tmp_path)["failure"]["message"] == current_log["text"]


def test_bounded_outcome_does_not_revive_snapshot_after_journal_moves_past_it(tmp_path):
    def row(seq, kind, **payload):
        return {"run_id": "one", "seq": seq, "kind": kind, **payload}

    _write_events(tmp_path / "events.jsonl", [
        row(1, "build_start"), row(2, "build_log", text="9.11 old gate refusal"),
        row(3, "run_finished", status="failed", stage="synthesize"),
    ])
    assert web._durable_attempt_outcome(tmp_path)["failure"]["message"] == "9.11 old gate refusal"
    _write_events(tmp_path / "provenance.jsonl", [
        row(4, "build_start"),
        *(row(seq, "build_log", text="routing " * 60) for seq in range(5, 150)),
    ])
    assert web._durable_attempt_outcome(tmp_path) == {"run_id": "one"}


@pytest.mark.parametrize("status", ["ok", "failed", "interrupted", "awaiting_input"])
def test_saved_attempt_duration_stops_and_new_attempt_restarts(status):
    act = activity.reduce_activity(None, {
        "kind": "run_started", "ts": "2026-01-01T00:00:00+00:00",
    })
    activity.reduce_activity(act, {
        "kind": "run_finished", "status": status,
        "ts": "2026-01-01T00:02:00+00:00",
    })
    activity.reduce_activity(act, {
        "kind": "metadata", "ts": "2026-02-01T00:00:00+00:00",
    })
    reopened = dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc)
    assert web._attempt_elapsed_s(act, now=reopened) == 120

    activity.reduce_activity(act, {
        "kind": "run_started", "ts": reopened.isoformat(),
    })
    assert web._attempt_elapsed_s(
        act, now=reopened + dt.timedelta(seconds=5),
    ) == 5


@pytest.mark.parametrize("phase", ["complete", "failed", "interrupted", "awaiting_input"])
def test_legacy_stopped_attempt_uses_last_observed_event_not_reopen_time(phase):
    legacy = {
        "started_at": "2026-01-01T00:00:00+00:00",
        "last_event_at": "2026-01-01T00:02:00+00:00",
        "phase_status": phase,
    }
    assert web._attempt_elapsed_s(
        legacy, now=dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc),
    ) == 120


def _start_attempt_for_test(state: dict) -> dict:
    """`_start_attempt` without touching the store (no project id)."""
    web._start_attempt(state, mode="continue")
    return state


def test_work_unit_progress_belongs_to_current_stage_and_attempt():
    act = activity.reduce_activity(None, {"kind": "run_started", "run_id": "first"})
    for unit in ("a", "b", "c"):
        activity.reduce_activity(act, {"kind": "work_unit_plan", "stage": "bom", "unit_id": unit})
        activity.reduce_activity(act, {"kind": "work_unit_done", "stage": "bom", "unit_id": unit})
    assert act["planned_units"] == act["completed_units"] == {"a", "b", "c"}
    activity.reduce_activity(act, {"kind": "stage_start", "stage": "wiring"})
    activity.reduce_activity(act, {"kind": "work_unit_plan", "stage": "wiring", "unit_id": "a"})
    assert act["planned_units"] == {"a"}
    assert act["completed_units"] == set()
    activity.reduce_activity(act, {"kind": "work_unit_done", "stage": "wiring", "unit_id": "a"})
    activity.reduce_activity(act, {"kind": "build_log", "stage": "synthesize", "text": "synthesis started"})
    assert act["planned_units"] == act["completed_units"] == set()
    activity.reduce_activity(act, {"kind": "work_unit_plan", "stage": "bom", "unit_id": "a"})
    activity.reduce_activity(act, {"kind": "run_started", "run_id": "second"})
    assert act["planned_units"] == act["completed_units"] == set()


def test_reopened_history_matches_current_live_findings(tmp_path):
    events = [
        {"kind": "stage_start", "stage": "intent"},
        {"kind": "retry", "stage": "intent", "failure_kind": "collection_limit"},
        {"kind": "stage_done", "stage": "intent", "ok": True},
        {"kind": "stage_start", "stage": "architecture"},
        {"kind": "stage_done", "stage": "architecture", "ok": False,
         "diagnostic": {"findings": [
             {"code": "port", "message": "CC1 missing", "evidence": ["ports=cc1,cc2"]},
             {"code": "port", "message": "CC2 missing", "evidence": ["ports=cc1,cc2"]},
         ]}},
    ]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    live = reopened = None
    for event in events:
        live = activity.reduce_activity(live, event)
    for event in _reopen_events(tmp_path):
        reopened = activity.reduce_activity(reopened, event)
    assert reopened["issues"] == live["issues"]
    assert len(reopened["issues"]) == 2
    assert all(i["stage"] == "architecture" for i in reopened["issues"])
    assert any(e["kind"] == "retry" for e in _reopen_events(tmp_path))


def test_local_work_is_durable_and_overlap_does_not_hide_active_step(root):
    state = _state()
    web._record_progress_event(state, {"kind": "stage_start", "stage": "bom"})
    base = {"kind": "local_work", "stage": "bom"}
    unit = {**base, "step": "unit_validation", "unit_id": "bom-s000"}
    sourcing = {**base, "step": "bom_sourcing"}
    for event in [
        {**unit, "phase": "start"},
        {**sourcing, "phase": "start"},
        {**unit, "phase": "done", "elapsed_s": 0.12},
    ]:
        web._record_progress_event(state, event)
    active_line = "Working locally: Checking catalog and retail sourcing"
    assert activity.active_local_work_text(state["activity"]) == active_line
    trace = _reopen_events(root)
    assert _kinds(trace) == ["stage_start", "local_work", "local_work", "local_work"]
    assert activity.active_local_work_text(web._reduce_attempt_activity(trace)) == active_line

    web._record_progress_event(state, {**sourcing, "phase": "failed", "elapsed_s": 2.5})
    reopened = web._reduce_attempt_activity(_reopen_events(root))
    assert activity.active_local_work_text(reopened) == ""
    assert reopened["last_activity"] == "Checking catalog and retail sourcing · failed · 2.50s"
    assert reopened["failure"] is None  # A local refusal is not a run's final outcome.


def test_interruption_clears_local_work_even_without_a_step_end():
    act = activity.reduce_activity(None, {
        "kind": "local_work", "stage": "bom", "step": "bom_persist", "phase": "start",
    })
    assert activity.active_local_work_text(act)
    activity.reduce_activity(act, {"kind": "run_finished", "status": "interrupted"})
    assert activity.active_local_work_text(act) == ""


def test_cli_native_compiler_failure_reopens_only_with_current_gate_digests(tmp_path):
    import hashlib

    meta = tmp_path / ".kicraft"
    meta.mkdir()
    state = meta / "state.json"
    state.write_text('{"project_stem":"SAFE"}')
    check = meta / "synthesis_check.json"
    check.write_text(json.dumps({"status": "failed", "checks": [{
        "name": "USB routing contract", "ok": False,
        "diagnostic": {"code": "usb_contract_compiler_invariant", "message": "missing circuit contact",
                       "severity": "repair_required", "usb_context": {"instance": "receptacle"}},
    }]}))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (meta / "build_gate.json").write_text(json.dumps({
        "ok": False, "reasons": ["synthesis_failed"], "state_sha256": digest(state),
        "synthesis_check_sha256": digest(check),
    }))
    failure = web._durable_attempt_outcome(tmp_path)["failure"]
    assert failure["kind"] == "compiler_defect" and failure["owner_stage"] == "compiler"
    assert failure["stage"] == "synthesize" and failure["retryable"] is False
    state.write_text('{"project_stem":"CURRENT"}')
    assert "failure" not in web._durable_attempt_outcome(tmp_path)
