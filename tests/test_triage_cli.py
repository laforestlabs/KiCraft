"""Pin kicraft.cli.triage against artifact-schema drift.

The investigate skill used to carry this logic as untested inline heredocs and
it rotted silently (the worst: testing ``routed_validation is not None`` on a
field that is always a dict, which mis-tiered every never-routed run). These
tests pin the reading logic AND the producer contracts it depends on, so the
next compactor/serializer change breaks a test here instead of the skill.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest

from kicraft.cli import triage


# ---------------------------------------------------------------------------
# fixture builders — a minimal on-disk run shaped like the real artifacts
# ---------------------------------------------------------------------------

def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def make_run(tmp_path: Path, *, stem: str = "BOARD") -> tuple[Path, Path, Path]:
    """(run_dir, stem_dir, experiments_dir) skeleton."""
    run = tmp_path / "1" / "999"
    sd = run / "generated" / stem
    exp = sd / ".experiments"
    exp.mkdir(parents=True)
    return run, sd, exp


def make_parent_round(exp: Path, n: int, state: dict) -> Path:
    return _write(
        exp / "hierarchical_autoexperiment" / f"round_{n:04d}" / "parent_pipeline.json",
        {"state": state},
    )


def _cli_json(capsys, command, run):
    assert triage.main([command, str(run), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def _at(path, timestamp):
    os.utime(path, (timestamp, timestamp))
    return path


def _text(path, content, *, at):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return _at(path, at)


def _event(run_id, seq, timestamp, kind, **fields):
    return {
        "kind": kind, "run_id": run_id, "seq": seq, "event_id": f"{run_id}:{seq}",
        "ts": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(), **fields,
    }


def _events(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _managed_project(run, generation, *, started):
    project = run / "generated" / f"attempt-{generation}" / "BOARD"
    _text(project / "BOARD.kicad_sch", "(kicad_sch)", at=started + 1)
    _write(run / ".kicraft" / "state.json", {
        "project_stem": "BOARD", "artifacts": {"project_dir": str(project.relative_to(run))},
    })
    return project


def _erc_evidence(run, project, started, *, error=None):
    report = f"BOARD.{started}_erc.rpt"
    violations = [] if error is None else [{"severity": "error", "type": error}]
    _at(_write(project / report, {"sheets": [{"violations": violations}]}), started + 2)
    _at(_write(run / ".kicraft" / "synthesis_check.json", {
        "project_stem": "BOARD", "status": "failed" if error else "ok",
        "checked_at": datetime.fromtimestamp(started + 3, timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "checks": [{"name": "9.12 ERC", "report_path": report}],
    }), started + 3)
    return project / report


def _promoted_evidence(run, project, started, *, draft=False):
    content = f"(kicad_pcb (generated at {started}))"
    pcb = _text(project / "BOARD.kicad_pcb", content, at=started + 3)
    _at(_write(project / "BOARD.provenance.json", {
        "schema_version": "promote-provenance-v1", "source_kind": "routed", "fresh": True,
        "run_id": f"native-{started}", "run_started_at": started + 1, "promoted_at": started + 4,
        "md5": hashlib.md5(content.encode()).hexdigest(),
    }), started + 4)
    _at(_write(run / ".kicraft" / "build_gate.json", {
        "ok": True, "physical_ok": True, "fab_acceptable": not draft,
        "review_required": draft, "board_sha256": hashlib.sha256(content.encode()).hexdigest(),
    }), started + 5)
    return pcb


def _historical_layout(run, project, started):
    _promoted_evidence(run, project, started)
    exp = project / ".experiments"
    _at(make_parent_round(exp, 1, {"routed_validation": {"accepted": True}}), started + 2)
    _text(exp / "subcircuits" / "parent" / "parent_routed.kicad_pcb", "(kicad_pcb)", at=started + 2)
    _at(_write(exp / "subcircuits" / "leaf" / "debug.json", {
        "replicated_from": "/LEAF", "sheet_name": "OLD",
    }), started + 2)


# ---------------------------------------------------------------------------
# the routed_validation predicate (the bug that motivated this module)
# ---------------------------------------------------------------------------

def test_pick_parent_round_skips_empty_routed_validation(tmp_path):
    _run, _sd, exp = make_run(tmp_path)
    make_parent_round(exp, 1, {"routed_validation": {"accepted": False,
                                                     "rejection_reasons": ["x"]}})
    # a later round that never routed: routed_validation is {} — NEVER None
    make_parent_round(exp, 2, {"routed_validation": {}})
    pp, st, how = triage.pick_parent_round(triage.parent_rounds(exp))
    assert how == "routed"
    assert pp.parent.name == "round_0001"
    assert st["routed_validation"]["accepted"] is False


def test_pick_parent_round_all_empty_falls_back_to_last(tmp_path):
    _run, _sd, exp = make_run(tmp_path)
    make_parent_round(exp, 1, {"routed_validation": {}})
    make_parent_round(exp, 2, {"routed_validation": {}})
    pp, _st, how = triage.pick_parent_round(triage.parent_rounds(exp))
    assert how == "last_attempted"
    assert pp.parent.name == "round_0002"


def test_scan_tiers_never_routed_as_route_fail(tmp_path):
    """A run whose rounds all have routed_validation == {} (and no routed
    board) must tier route_fail — the old `is not None` test filed it under
    'unknown'."""
    run, _sd, exp = make_run(tmp_path)
    make_parent_round(exp, 1, {"routed_validation": {}})
    data = triage.collect_scan([tmp_path])
    assert data["run_count"] == 1
    assert data["tiers"] == {"route_fail (no routed parent, rc6 family)": 1}
    assert run  # silence unused

def test_scan_home_fetched_buckets(tmp_path, monkeypatch):
    """Provenance flags aggregate into the cross-run library-coverage
    buckets, keyed by slug with the run tags that emitted them."""
    run, _sd, exp = make_run(tmp_path)
    make_parent_round(exp, 1, {"routed_validation": {}})
    monkeypatch.setattr(triage, "collect_library_provenance", lambda _r, *, scope: {
        "rows": [], "tiers": {}, "flagged": [
            ("J1", "home-fetched", "pj-320d"),
            ("U7", "missing-lib", "tl074x"),
        ]})
    data = triage.collect_scan([tmp_path])
    assert data["home_fetched"] == {"pj-320d": ["1/999"]}
    assert data["missing_libs"] == {"tl074x": ["1/999"]}
    assert run  # silence unused


def test_scan_home_fetched_ranked_by_designs_then_latest(tmp_path, monkeypatch):
    """Bucket order: most designs first, ties broken by most-recent run."""
    for pid, mtime in ((998, 0), (999, 86400)):
        run = tmp_path / "1" / str(pid)
        sd = run / "generated" / "BOARD"
        exp = sd / ".experiments"
        exp.mkdir(parents=True)
        _write(exp / "hierarchical_autoexperiment" / "round_0001"
               / "parent_pipeline.json",
               {"state": {"routed_validation": {}}})
        os.utime(run, (mtime, mtime))

    def fake_prov(run: Path, *, scope):
        if run.name == "998":
            return {"rows": [], "tiers": {}, "flagged": [
                ("J1", "home-fetched", "older-slug"),
                ("J2", "home-fetched", "shared-slug")]}
        return {"rows": [], "tiers": {}, "flagged": [
            ("J1", "home-fetched", "shared-slug"),
            ("J2", "home-fetched", "newer-slug")]}

    monkeypatch.setattr(triage, "collect_library_provenance", fake_prov)
    data = triage.collect_scan([tmp_path])
    assert list(data["home_fetched"]) == ["shared-slug", "newer-slug", "older-slug"]


# ---------------------------------------------------------------------------
# unconnected-net classification
# ---------------------------------------------------------------------------

def test_classify_unconnected_with_names():
    cls = triage.classify_unconnected(["GND", "GPIO2"], ["GND", "VBUS"])
    assert cls["cross_leaf"] == ["GND"]
    assert cls["leaf_internal"] == ["GPIO2"]
    assert cls["unclassified"] == []


def test_classify_unconnected_predates_key():
    cls = triage.classify_unconnected(["GND"], None)
    assert cls["cross_leaf"] is None and cls["leaf_internal"] is None
    assert cls["unclassified"] == ["GND"]
    assert "predates" in cls["note"]


# ---------------------------------------------------------------------------
# reason normalization — new failure families must collapse to one row
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("connector_stranded:J1@-4.41mm(left)", "connector_stranded:<ref>"),
    ("connector_misoriented:J2(mouth 90deg vs left outward 180deg)",
     "connector_misoriented:<ref>"),
    ("form-factor non-conformant (4/32 standard header pins present)",
     "form-factor non-conformant"),
    ("outline-shape non-conformant (requested circle, delivered rect 61x44mm)",
     "outline-shape non-conformant"),
    ("unconnected_nets", "unconnected_nets"),
])
def test_norm_reason(raw, expected):
    assert triage.norm_reason(raw) == expected


# ---------------------------------------------------------------------------
# promote provenance — an rc6 partial promote must never read as routed
# ---------------------------------------------------------------------------

def test_partial_promote_is_not_reported_routed(tmp_path):
    run, sd, exp = make_run(tmp_path)
    (sd / "BOARD.kicad_pcb").write_text("(kicad_pcb)")
    _write(sd / "BOARD.provenance.json",
           {"source_kind": "partial", "fresh": True, "run_id": "abc"})
    make_parent_round(exp, 1, {"routed_validation": {}})
    data = triage.collect_run(run)
    prov = data["promotion"]["provenance"]
    assert prov["source_kind"] == "partial"
    assert "rc6 family" in data["verdict"]
    assert "partial" in data["verdict"]


def test_build_done_ok_wins_over_dirty_round(tmp_path):
    """The promote-time verify is authoritative: a dirty last round on a run
    whose build_done says ok must not be reported rc7."""
    run, _sd, exp = make_run(tmp_path)
    make_parent_round(exp, 1, {"routed_validation": {
        "accepted": False, "rejection_reasons": ["unconnected_nets"],
        "drc": {"unconnected": 1, "unconnected_nets": ["CTRL_4"]}}})
    (run / "events.jsonl").write_text(json.dumps({"kind": "build_done", "ok": True}) + "\n")
    data = triage.collect_run(run)
    assert "fab-ready" in data["verdict"]


@pytest.mark.parametrize("journal_only", [False, True])
def test_triage_json_does_not_reuse_prior_success_for_unfinished_attempt(tmp_path, capsys, journal_only):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 1, started=100)
    _historical_layout(run, project, 100)
    erc = _erc_evidence(run, project, 100, error="old-erc")
    _at(_write(run / ".kicraft" / "build_meta.json", {"git_sha": "old"}), 101)
    _at(_write(run / "eval" / "report.json", {"final": "ok", "grade": "old"}), 110)
    historical = [
        _event("old", 1, 99, "run_started", mode="build"),
        _event("old", 2, 100, "build_start", job_id=1),
        _event("old", 3, 106, "build_done", ok=True),
    ]
    current = [
        _event("current", 1, 199, "run_started", mode="build"),
        _event("current", 2, 200, "build_start", job_id=2),
    ]
    if journal_only:
        _events(run / "events.jsonl", *historical)
        _events(run / "provenance.jsonl", *current)
        # A copied check and report cannot make the old synthesis current.
        _at(erc, 201)
        _at(run / ".kicraft" / "synthesis_check.json", 202)
    else:
        _events(run / "events.jsonl", *historical, *current)

    report = _cli_json(capsys, "run", run)
    assert report["pipeline"]["build_start"]["job_id"] == 2
    assert report["pipeline"]["build_done"] is None
    assert "unfinished" in report["verdict"]
    assert report["synthesis_check"] is None
    assert report["build_meta"] is None
    assert report["erc"] == {"present": False}
    assert not report["parent"]["present"] and not report["promotion"]["present"]
    assert not report["leaves"] and not report["promotion"]["routed_board"]
    scan = _cli_json(capsys, "scan", tmp_path)
    assert scan["tiers"] == {"unfinished (no current terminal build verdict)": 1}
    assert not scan["erc_types"] and not scan["sha"]
    audits = _cli_json(capsys, "audits", run)
    assert audits["intent_adherence"]["board"] is None
    assert audits["eval_report"] is None


@pytest.mark.parametrize("current_fails", [False, True])
def test_triage_json_resets_same_attempt_build_and_deduplicates_events(tmp_path, capsys, current_fails):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 1, started=100)
    _historical_layout(run, project, 100)
    prefix = [
        _event("same", 1, 90, "run_started", mode="design"),
        _event("same", 2, 95, "stage_done", stage="wiring", ok=True),
        _event("same", 3, 100, "build_start", job_id=1),
        _event("same", 4, 110, "build_log", text="verify: earlier job"),
        _event("same", 5, 120, "build_done", ok=True, job_id=1),
    ]
    latest = [
        _event("same", 6, 200, "build_start", job_id=2),
        _event("same", 7, 210, "build_log", text="current untagged output"),
        _event("same", 8, 220, "build_log", text="old job late log", job_id=1),
        _event("same", 9, 230, "build_done", ok=True, job_id=1),
    ]
    if current_fails:
        latest.append(_event("same", 10, 240, "build_done", ok=False, rc=7, job_id=2))
    _events(run / "events.jsonl", *prefix)
    _events(run / "provenance.jsonl", *prefix, *latest)

    report = _cli_json(capsys, "run", run)
    assert report["pipeline"]["stages"] == [["wiring", "ok"]]
    assert report["pipeline"]["build_log_tail"] == ["current untagged output"]
    assert report["pipeline"]["build_done"] == (latest[-1] if current_fails else None)
    assert not report["parent"]["present"] and not report["promotion"]["present"]
    tier = ("dirty (routed, not fab-ready, rc7 family)" if current_fails
            else "unfinished (no current terminal build verdict)")
    assert _cli_json(capsys, "scan", run)["tiers"] == {tier: 1}


@pytest.mark.parametrize("manual_rc", [0, 6])
def test_triage_json_reuses_synthesis_but_not_old_parent_for_manual_route(tmp_path, capsys, manual_rc):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 1, started=100)
    _historical_layout(run, project, 100)
    erc = _erc_evidence(run, project, 100)
    _events(
        run / "provenance.jsonl",
        _event("rebuild", 1, 99, "run_started", mode="build"),
        _event("rebuild", 2, 100, "build_start", job_id=1),
        _event("rebuild", 3, 110, "build_done", ok=True),
        _event("manual", 1, 199, "run_started", mode="manual_route"),
        _event("manual", 2, 200, "build_start", job_id=2),
    )
    pending = _cli_json(capsys, "run", run)
    assert "unfinished" in pending["verdict"]
    assert pending["erc"]["path"] == str(erc)
    assert not pending["promotion"]["present"] and not pending["parent"]["present"]

    if manual_rc == 0:
        pcb = _promoted_evidence(run, project, 200)
    else:
        pcb = None
        _at(_write(project / ".experiments/manual/last_route_result.json", {
            "rc": manual_rc, "stage": "route", "verify": None,
            "finished_at": datetime.fromtimestamp(206, timezone.utc).isoformat(),
        }), 206)
    report = _cli_json(capsys, "run", run)
    assert report["erc"]["path"] == str(erc)
    assert report["pipeline"]["build_done"] is None
    if manual_rc == 0:
        assert report["promotion"]["provenance"]["run_id"] == "native-200"
        assert "matches build gate" in report["verdict"]
        tier = "clean (fab-ready)"
    else:
        assert not report["promotion"]["present"]
        assert report["verdict"] == "manual route rc=6"
        tier = "route_fail (no routed parent, rc6 family)"
    assert not report["parent"]["present"] and not report["promotion"]["routed_board"]
    assert _cli_json(capsys, "scan", run)["tiers"] == {tier: 1}
    assert _cli_json(capsys, "audits", run)["intent_adherence"]["board"] == (str(pcb) if pcb else None)


@pytest.mark.parametrize("pointer", ["empty", "malformed", "missing", "outside", "symlink"])
def test_triage_json_invalid_managed_pointer_never_falls_back(tmp_path, capsys, pointer):
    run, legacy, _ = make_run(tmp_path)
    _text(legacy / "BOARD.kicad_sch", "legacy", at=101)
    _historical_layout(run, legacy, 100)
    current = _managed_project(run, 4, started=150)
    _historical_layout(run, current, 150)
    alias = run / "generated" / "ALIAS"
    alias.symlink_to(current, target_is_directory=True)
    recorded = {
        "empty": "", "malformed": {"path": str(current)}, "missing": "generated/attempt-9/BOARD",
        "outside": str(tmp_path), "symlink": str(alias),
    }[pointer]
    _write(run / ".kicraft" / "state.json", {
        "project_stem": "BOARD", "artifacts": {"project_dir": recorded},
    })
    report = _cli_json(capsys, "run", run)
    assert "fab-ready" not in report["verdict"]
    assert not report["parent"]["present"] and not report["promotion"]["present"]
    assert report["erc"] == {"present": False}
    assert _cli_json(capsys, "scan", tmp_path)["tiers"] == {}
    assert _cli_json(capsys, "audits", run)["intent_adherence"]["board"] is None


def test_triage_json_reads_genuine_legacy_directory_not_archived_layout(tmp_path, capsys):
    run, project, exp = make_run(tmp_path)
    archive = exp / "runs" / "old"
    _text(archive / "subcircuits" / "parent" / "parent_routed.kicad_pcb", "archived", at=101)
    make_parent_round(archive, 1, {"routed_validation": {"accepted": True}})
    assert _cli_json(capsys, "scan", tmp_path)["run_count"] == 0
    pcb = _text(project / "BOARD.kicad_pcb", "(kicad_pcb)", at=102)
    report = _write(project / "BOARD_erc.rpt", {"sheets": [{"violations": []}]})
    canonical = _text(exp / "subcircuits" / "parent" / "parent_routed.kicad_pcb", "actual", at=103)
    make_parent_round(exp, 1, {"routed_validation": {"accepted": True}})
    data = _cli_json(capsys, "run", run)
    assert data["erc"]["path"] == str(report)
    assert data["promotion"]["routed_board"] == str(canonical)
    assert "legacy rc0" in data["verdict"]
    assert _cli_json(capsys, "scan", run)["tiers"] == {"clean (fab-ready)": 1}
    assert _cli_json(capsys, "audits", run)["intent_adherence"]["board"] == str(pcb)


@pytest.mark.parametrize("terminal", [
    {"rc": 0}, {"ok": True}, {"rc": 9}, {"ok": False, "review_required": True},
    {"rc": 7, "ok": False},
])
def test_triage_json_uses_current_build_done_over_parent_gate(tmp_path, capsys, terminal):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 4, started=100)
    exp = project / ".experiments"
    _at(make_parent_round(exp, 1, {"routed_validation": {"accepted": False}}), 102)
    pcb = _promoted_evidence(run, project, 100)
    erc = _erc_evidence(run, project, 100)
    _events(
        run / "provenance.jsonl",
        _event("current", 1, 99, "run_started", mode="build"),
        _event("current", 2, 100, "build_start", job_id=4),
        _event("current", 3, 106, "build_done", job_id=4, **terminal),
    )
    data = _cli_json(capsys, "run", run)
    assert data["parent"]["routed_validation"]["accepted"] is False
    assert data["erc"]["path"] == str(erc)
    if terminal.get("rc") == 9 or terminal.get("review_required"):
        assert "engineering-review draft" in data["verdict"]
        tier = "draft (engineering review, rc9 family)"
    elif terminal.get("rc") == 7:
        assert data["verdict"] == "build_done rc=7"
        tier = "dirty (routed, not fab-ready, rc7 family)"
    else:
        assert "fab-ready" in data["verdict"]
        tier = "clean (fab-ready)"
    assert _cli_json(capsys, "scan", tmp_path)["tiers"] == {tier: 1}
    assert _cli_json(capsys, "audits", run)["intent_adherence"]["board"] == str(pcb)


@pytest.mark.parametrize("evidence", [
    "matching", "draft", "changed-board", "different-gate-hash", "old-gate", "old-provenance", "no-gate",
])
def test_triage_json_requires_current_hash_bound_gate_without_build_done(tmp_path, capsys, evidence):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 4, started=100)
    _historical_layout(run, project, 100)
    _events(run / "provenance.jsonl",
            _event("current", 1, 99, "run_started", mode="build"),
            _event("current", 2, 100, "build_start", job_id=4))
    gate = run / ".kicraft" / "build_gate.json"
    if evidence == "draft":
        _promoted_evidence(run, project, 100, draft=True)
    elif evidence == "changed-board":
        _text(project / "BOARD.kicad_pcb", "changed", at=106)
    elif evidence == "different-gate-hash":
        _at(_write(gate, {**json.loads(gate.read_text()), "board_sha256": "mismatch"}), 106)
    elif evidence == "old-gate":
        # Even identical bytes cannot reuse an earlier verification.
        _at(gate, 104)
    elif evidence == "old-provenance":
        provenance = project / "BOARD.provenance.json"
        _at(_write(provenance, {**json.loads(provenance.read_text()), "run_started_at": 99}), 106)
    elif evidence == "no-gate":
        gate.unlink()
    report = _cli_json(capsys, "run", run)
    assert report["parent"]["routed_validation"]["accepted"]
    assert ("fab-ready" in report["verdict"]) is (evidence == "matching")
    tier = {
        "matching": "clean (fab-ready)", "draft": "draft (engineering review, rc9 family)",
    }.get(evidence, "unfinished (no current terminal build verdict)")
    assert _cli_json(capsys, "scan", tmp_path)["tiers"] == {tier: 1}


def test_triage_json_current_partial_promote_reports_stale_preview_without_auditing_it(tmp_path, capsys):
    run = tmp_path / "1" / "999"
    project = _managed_project(run, 4, started=100)
    _historical_layout(run, project, 100)
    provenance = project / "BOARD.provenance.json"
    _at(_write(provenance, {
        **json.loads(provenance.read_text()), "source_kind": "partial", "fresh": False,
    }), 104)
    _events(
        run / "provenance.jsonl",
        _event("current", 1, 99, "run_started", mode="build"),
        _event("current", 2, 100, "build_start", job_id=4),
        _event("current", 3, 106, "build_done", ok=False),
    )
    report = _cli_json(capsys, "run", run)
    assert report["promotion"]["provenance"]["fresh"] is False
    assert "partial" in report["verdict"]
    assert _cli_json(capsys, "scan", run)["tiers"] == {"route_fail (no routed parent, rc6 family)": 1}
    assert _cli_json(capsys, "audits", run)["intent_adherence"]["board"] is None


# ---------------------------------------------------------------------------
# the autorouter fingerprints
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# leaves: replica stubs and the parent artifact must not be counted as leaves
# ---------------------------------------------------------------------------

def test_leaves_classifies_replica_and_parent(tmp_path):
    _run, _sd, exp = make_run(tmp_path)
    _write(exp / "subcircuits" / "leaf_a" / "debug.json", {
        "metadata": {"sheet_name": "POWER"},
        "extra": {"leaf_acceptance_structured": {
            "accepted": False, "rejection_reasons": ["no_unconnected"],
            "gate_results": {"no_unconnected": {
                "passed": False, "unconnected_total": 2,
                "unconnected_nets": ["A", "B"],
                "signal_unconnected_nets": ["A"],
                "ignored_interface_nets": ["B"],
                "failure_class": "router_fail"}}}}
    })
    _write(exp / "subcircuits" / "leaf_b" / "debug.json",
           {"replicated_from": "/leaf_a", "sheet_name": "POWER 2"})
    _write(exp / "subcircuits" / "subcircuit__p" / "debug.json",
           {"routing_result": {}, "composition_state": {}})
    leaves = triage.collect_leaves(exp)
    kinds = sorted(lf["kind"] for lf in leaves)
    assert kinds == ["leaf", "replica"]  # the parent artifact is excluded
    leaf = next(lf for lf in leaves if lf["kind"] == "leaf")
    assert leaf["unconnected"]["signal"] == ["A"]
    assert leaf["raw_drc"] is None


@pytest.mark.parametrize("raw_count", [6, 0, None])
@pytest.mark.parametrize("persisted_rejection", [False, True])
def test_leaf_raw_drc_is_selected_evidence_not_gate_acceptance(
    tmp_path, capsys, raw_count, persisted_rejection,
):
    from kicraft.autoplacer.brain import pins

    run, _sd, exp = make_run(tmp_path)
    leaf = exp / "subcircuits" / "leaf_a"
    validation = {"accepted": True}
    if raw_count is not None:
        validation["drc"] = {"unconnected": raw_count, "unconnected_nets": ["DATA"]}
    selected = {"round_index": 2, "routing": {"validation": validation}}
    if persisted_rejection:
        selected["routing"]["_round_acceptance"] = {
            "accepted": False, "rejection_reasons": ["no_unconnected"],
            "gate_results": {"no_unconnected": {
                "passed": False, "unconnected_total": 6,
            }},
        }
    stale = {"round_index": 5, "routing": {
        "validation": {"drc": {"unconnected": 9}},
        "_round_acceptance": {
            "accepted": False, "gate_results": {
                "no_unconnected": {"passed": False, "unconnected_total": 9},
            },
        },
    }}
    _write(leaf / "debug.json", {"extra": {
        "all_rounds": [selected, stale],
        "leaf_acceptance": stale["routing"]["validation"],
        "leaf_acceptance_structured": stale["routing"]["_round_acceptance"],
    }})
    _write(leaf / "metadata.json", {})
    _write(leaf / "solved_layout.json", {})
    _write(leaf / "round_0002_metadata.json", {})
    _write(leaf / "round_0002_solved_layout.json", {"validation": validation})
    (leaf / "round_0002_leaf_routed.kicad_pcb").write_text("(kicad_pcb)")
    pins.pin_leaf(exp, leaf.name, 2)
    data = triage.collect_run(run)
    report = data["leaves"][0]
    assert report["accepted"] is False
    if persisted_rejection:
        assert report["rejection_reasons"] == ["no_unconnected"]
        assert report["unconnected"]["total"] == 6
    else:
        assert report["rejection_reasons"] == ["pinned_round_acceptance_unavailable"]
        assert report["unconnected"] is None
    assert report["raw_drc"] == (
        {"unconnected": raw_count, "unconnected_nets": ["DATA"]}
        if raw_count is not None else None
    )
    triage.print_run(data)
    text = capsys.readouterr().out
    if raw_count is not None:
        assert f"raw DRC: unconnected={raw_count} nets=['DATA']" in text
    else:
        assert "raw DRC:" not in text
    assert ("router residue" in text) is persisted_rejection


# ---------------------------------------------------------------------------
# intent adherence — the no-template path must not raise (old skill NameError)
# ---------------------------------------------------------------------------

def test_intent_adherence_mech_signal_without_template(tmp_path):
    run, sd, _exp = make_run(tmp_path)
    _write(run / ".kicraft" / "state.json", {
        "intent": {"brief": "A sensor board that fits enclosure X, 50 x 40 mm"},
        "bom": {"parts": []},
    })
    (sd / "BOARD.kicad_pcb").write_text("(kicad_pcb)")
    ia = triage.collect_intent_adherence(run)
    assert ia["explicit_dims"]
    assert "GAP" in ia["verdict"] or "detection gap" in ia["verdict"]


# ---------------------------------------------------------------------------
# MPN relatedness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("a,b,related", [
    ("WJ126V-5.0-2P", "WJ126V-5.0-02P-14-00A", True),
    ("PC817C", "PC817C", True),
    ("SS14", "SS14", True),
    ("TPS5430", "LM2596S-5.0", False),
])
def test_mpn_related(a, b, related):
    assert triage._mpn_related(a, b) is related


# ---------------------------------------------------------------------------
# drift guards — the producer contracts triage depends on
# ---------------------------------------------------------------------------

def test_parent_state_to_dict_carries_every_key_triage_reads():
    from kicraft.cli._compose_state import ParentCompositionState
    d = ParentCompositionState(project_dir=".", spacing_mm=1.0).to_dict()
    missing = [k for k in triage.PARENT_STATE_KEYS if k not in d]
    assert not missing, (
        f"ParentCompositionState.to_dict() no longer emits {missing} — "
        "update triage.py AND the investigate skill together")


def test_compact_routed_validation_keeps_repair_evidence():
    from kicraft.cli.compose_subcircuits import _compact_routed_validation
    full = {
        "accepted": False,
        "rejection_reasons": ["unconnected_nets"],
        "drc": {"unconnected": 1, "report_text": "x" * 5000},
        "post_route_repairs": {"gnd_islands": {}},
        "unconnected_repair": {"ran": True},
        "illegal_geometry_repair": {"ran": True},
    }
    out = _compact_routed_validation(full)
    for k in ("post_route_repairs", "unconnected_repair",
              "illegal_geometry_repair"):
        assert k in out, f"compactor dropped repair-evidence key {k}"
    assert "report_text" not in out["drc"]


def test_leaf_gate_detail_contract():
    """The no_unconnected gate detail keys triage reads, produced by the real
    gate code — not a hand-rolled fixture."""
    from kicraft.autoplacer.brain.leaf_acceptance import (
        LeafAcceptanceConfig, _gate_no_unconnected)
    validation = {
        "drc": {"unconnected": 2, "unconnected_nets": ["A", "IFACE"]},
        "interface_port_names": ["IFACE"],
    }
    passed, detail = _gate_no_unconnected(
        validation, {}, LeafAcceptanceConfig(max_unconnected=0))
    assert passed is False
    for k in ("signal_unconnected_nets", "ignored_interface_nets",
              "failure_class"):
        assert k in detail, f"gate detail lost key {k} triage reads"
    assert detail["failure_class"] == "router_fail"


# ---------------------------------------------------------------------------
# LLM design stages — the failure class that dies before any board exists
# ---------------------------------------------------------------------------

def make_stage_run(tmp_path, *, status: dict, events: list[dict],
                   stem: str = "BOARD") -> Path:
    """A run whose LLM stages are its only artifacts (no .experiments, no ERC
    report) — exactly the shape the layout scan cannot see."""
    run = tmp_path / "1" / "999"
    run.mkdir(parents=True, exist_ok=True)
    (run / ".kicraft").mkdir(exist_ok=True)
    _write(run / ".kicraft" / "state.json", {"stage_status": status})
    (run / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events))
    (run / "generated" / stem).mkdir(parents=True, exist_ok=True)
    return run


def _stage_events(stage: str, retries: list[dict], *, done: dict | None = None):
    evs = [{"kind": "stage_start", "stage": stage, "model": "m"}]
    evs += retries
    evs.append(done or {"kind": "stage_done", "stage": stage, "ok": False})
    return evs


def test_stage_failure_kind_falls_back_to_state_status(tmp_path):
    """Older runs' stage_done carries only {stage, ok, cost, attempts}. The
    classification lives in state.json — reading the event alone loses it and
    the failure reads as unclassified."""
    run = make_stage_run(
        tmp_path,
        status={"wiring": {"ok": False, "attempts": 6, "failure_kind": "commit_rejected"}},
        events=_stage_events("wiring", [
            {"kind": "retry", "stage": "wiring",
             "errors": ["9.15 no dangling signal nets: 39 signal net(s) wire a single pin"]},
        ], done={"kind": "stage_done", "stage": "wiring", "ok": False,
                 "cost": 0.0055, "attempts": 6}),
    )
    d = triage.collect_stages(run)
    assert d["terminal_stage"] == "wiring"
    assert d["terminal_failure_kind"] == "commit_rejected"
    assert d["terminal_family"] == "gate-rejection"


def test_contract_rejection_is_not_reported_as_malformed_json(tmp_path):
    """A pre-`contract_rejected` run reports `invalid_schema` for BOTH malformed
    provider output and a semantic/recipe contract rejection. With a diagnostic
    code present the failure is the contract's, and chasing JSON formatting is
    the wrong investigation."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "attempts": 4,
                                 "failure_kind": "invalid_schema",
                                 "provider_ok": True, "schema_ok": True}},
        events=_stage_events("architecture", [{
            "kind": "retry", "stage": "architecture",
            "errors": ["provider response did not satisfy the required JSON schema"],
            "failure_kind": "invalid_schema",
            "diagnostic": {
                "code": "multiple_recipe_contracts",
                "evidence": [{"code": "unsupported_protected_variant"},
                             {"code": "unsupported_recipe_endpoint"}]},
        }]),
    )
    d = triage.collect_stages(run)
    term = d["stages"][0]
    assert d["terminal_family"] == "contract/recipe"
    assert term["contract_rejection"] is True
    assert term["legacy_schema_label"] is True
    assert term["diagnostics"][0]["code"] == "multiple_recipe_contracts"
    assert term["diagnostics"][0]["sub_codes"] == [
        "unsupported_protected_variant", "unsupported_recipe_endpoint"]
    assert term["attempt_budget_floor"] == 4   # max(2, architecture 3) + 1


def test_invalid_schema_without_diagnostic_stays_schema_output(tmp_path):
    """No diagnostic code => a genuine provider/schema failure, family
    schema-output. The distinction is the whole point of the label."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "failure_kind": "invalid_schema"}},
        events=_stage_events("architecture", [{
            "kind": "retry", "stage": "architecture",
            "errors": ["provider response did not satisfy the required JSON schema"],
            "failure_kind": "invalid_schema"}]),
    )
    term = triage.collect_stages(run)["stages"][0]
    assert term["family"] == "schema-output"
    assert term["contract_rejection"] is False
    assert term["legacy_schema_label"] is False


def test_contract_rejected_kind_classifies_when_the_label_is_honest(tmp_path):
    """The stage driver labels a contract rejection `contract_rejected`, so the
    reader must classify it without needing the diagnostic-code backstop."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "failure_kind": "contract_rejected",
                                 "attempts": 4}},
        events=_stage_events("architecture", [{
            "kind": "retry", "stage": "architecture",
            "errors": ["the reply was schema-valid but a deterministic design contract refused it"],
            "failure_kind": "contract_rejected",
            "diagnostic": {"code": "unsupported_recipe_endpoint"}}]),
    )
    d = triage.collect_stages(run)
    term = d["stages"][0]
    assert d["terminal_failure_kind"] == "contract_rejected"
    assert d["terminal_family"] == "contract/recipe"
    assert term["contract_rejection"] is True
    assert term["legacy_schema_label"] is False


def test_rejection_signature_carries_the_detector_codes(tmp_path):
    """Runs 904/905/907 printed "5 DISTINCT diagnostics under ONE signature".

    A contract rejection repeats the same schema-clean wrapper text on every rung while
    the diagnostic moves, so grouping on the wrapper alone could not tell convergence
    from ping-pong. The codes are part of the signature: one row per attempt-level
    situation, and its count is how often that situation repeated.
    """
    wrapper = ("the reply was schema-valid but a deterministic design contract refused it "
               "(see the diagnostic)")
    retry = lambda mode, codes: {
        "kind": "retry",
        "stage": "architecture",
        "errors": [wrapper],
        "failure_kind": "contract_rejected",
        "call_mode": mode,
        "diagnostic": {
            "code": codes[0],
            "evidence": [{"code": code} for code in codes[1:]],
        },
    }
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "attempts": 3,
                                 "failure_kind": "contract_rejected"}},
        events=_stage_events("architecture", [
            retry("normal", ["multiple_intent_contracts", "declared_signal_port_tied"]),
            retry("clean_slate", ["multiple_intent_contracts", "unsupported_lowerer_contract"]),
            # The same situation twice: one row, count 2.
            retry("normal", ["multiple_intent_contracts", "declared_signal_port_tied"]),
        ]),
    )

    term = triage.collect_stages(run)["stages"][0]
    assert [(r["codes"], r["count"]) for r in term["rejections"]] == [
        (["multiple_intent_contracts", "declared_signal_port_tied"], 2),
        (["multiple_intent_contracts", "unsupported_lowerer_contract"], 1),
    ]


def test_resolved_stage_failure_is_not_a_terminal_failure(tmp_path):
    """A stage that failed and was later re-run reads ok in stage_status (last
    attempt wins). The stale ok=false stage_done must not resurrect it."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": True, "attempts": 2}},
        events=_stage_events("architecture", [], done={
            "kind": "stage_done", "stage": "architecture", "ok": False}) + [
            {"kind": "stage_start", "stage": "architecture"},
            {"kind": "stage_done", "stage": "architecture", "ok": True}],
    )
    d = triage.collect_stages(run)
    assert d["terminal_stage"] is None
    assert d["all_committed"] is False  # the other four still uncommitted


def test_interrupted_stage_is_reported(tmp_path):
    """An exception can escape between stage_start and stage_done; the
    unmatched start identifies the interrupted stage."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": True}},
        events=[{"kind": "stage_start", "stage": "architecture"},
                {"kind": "stage_done", "stage": "architecture", "ok": True},
                {"kind": "stage_start", "stage": "bom"},
                {"kind": "retry", "stage": "bom", "errors": ["x"]}],
    )
    d = triage.collect_stages(run)
    assert d["interrupted"] == ["bom"]
    assert d["terminal_stage"] == "bom"


def test_run_verdict_names_the_stage_not_the_schematic(tmp_path):
    """The mis-route this reader exists to fix: an uncommitted stage means the
    build never ran, so 'investigate the schematic' is a dead end."""
    run = make_stage_run(
        tmp_path,
        status={"functional_spec": {"ok": True},
                "architecture": {"ok": False, "failure_kind": "invalid_schema"}},
        events=_stage_events("architecture", [{
            "kind": "retry", "stage": "architecture", "errors": ["x"],
            "diagnostic": {"code": "missing_recipe_port"}}]),
    )
    data = triage.collect_run(run)
    assert "LLM STAGE FAILURE at architecture" in data["verdict"]
    assert "schematic" not in data["verdict"]


def test_scan_sees_stage_only_failures_the_layout_scan_cannot(tmp_path):
    """A run with an event stream and no layout artifact must rank in the
    stage buckets — and must NOT inflate the layout tier count."""
    make_stage_run(
        tmp_path,
        status={"bom": {"ok": False, "failure_kind": "unit_repair_exhausted"}},
        events=_stage_events("bom", [
            {"kind": "retry", "stage": "bom", "errors": ["9.33 spec-named part accountability"]}]),
    )
    data = triage.collect_scan([tmp_path])
    assert data["run_count"] == 0            # no layout artifact anywhere
    assert data["pipeline_run_count"] == 1
    assert data["stage_fail_run_count"] == 1
    assert data["stage_kinds"] == {"bom: unit_repair_exhausted": ["1/999"]}
    assert data["stage_sigs"] == {"bom: 9.33": ["1/999"]}


@pytest.mark.parametrize("raw,expected", [
    ("9.15 no dangling signal nets: 39 signal net(s) wire a single pin",
     "9.15 no dangling signal nets: <n> signal net(s) wire a single pin"),
    ("9.26 BOM part(s) not orderable: U1 needs stock",
     "9.26 BOM part(s) not orderable: <ref> needs stock"),
])
def test_norm_stage_error_keeps_the_gate_code(raw, expected):
    """The gate code names the contract and must survive; per-instance counts
    and refdes must not, or one family splits into a row per design."""
    assert triage.norm_stage_error(raw) == expected


def test_unit_repair_failure_reports_the_failing_unit(tmp_path):
    """A unit stage's stage-level error is a summary string. The actionable
    evidence is the failing work unit's own validation error, which only the
    work_unit_attempt events carry."""
    bad = "work unit bom-s001 invalid: missing-requirement-implementation=['db9_can']"
    run = make_stage_run(
        tmp_path,
        status={"bom": {"ok": False, "attempts": 5, "rounds": 8,
                        "failure_kind": "unit_repair_exhausted"}},
        events=_stage_events("bom", [], done={
            "kind": "stage_done", "stage": "bom", "ok": False}) + [
            {"kind": "work_unit_attempt", "stage": "bom", "unit_id": "bom-s000",
             "unit_sheet": "STM32 MCU", "outcome": "candidate"},
            {"kind": "work_unit_attempt", "stage": "bom", "unit_id": "bom-s001",
             "unit_sheet": "DB9 CAN INTERFACE", "outcome": "invalid_work_unit",
             "schema_error": bad},
            {"kind": "work_unit_attempt", "stage": "bom", "unit_id": "bom-s001",
             "unit_sheet": "DB9 CAN INTERFACE", "outcome": "invalid_work_unit",
             "schema_error": bad},
        ],
    )
    term = triage.collect_stages(run)["stages"][0]
    assert term["family"] == "unit-repair"
    assert [u["unit_id"] for u in term["units"]] == ["bom-s000", "bom-s001"]
    bad_unit = [u for u in term["units"] if not u["ok"]]
    assert len(bad_unit) == 1
    assert bad_unit[0]["outcomes"] == {"invalid_work_unit": 2}
    assert bad_unit[0]["errors"] == [bad]


def test_ladder_reports_the_clean_slate_escape_as_terminal(tmp_path):
    """A rejected clean-slate escape ends the stage BY POLICY with budget unspent.

    Reading `attempts < budget` as "it had attempts left, so it was breadth"
    would send a reader to raise a budget that never governs this path.
    """
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "attempts": 3,
                                 "failure_kind": "contract_rejected"}},
        events=_stage_events("architecture", [
            {"kind": "retry", "stage": "architecture", "errors": ["a"],
             "failure_kind": "contract_rejected", "call_mode": "normal",
             "diagnostic": {"code": "native_usb_connector_required"}},
            {"kind": "serialization_recovery", "stage": "architecture",
             "failure_kind": "contract_rejected"},
            {"kind": "retry", "stage": "architecture", "errors": ["b"],
             "failure_kind": "contract_rejected", "call_mode": "clean_slate",
             "diagnostic": {"code": "unknown_recipe_port_net"}},
        ]),
    )
    term = triage.collect_stages(run)["stages"][0]

    assert [r["mode"] for r in term["ladder"]["rungs"]] == [
        "normal", "serialization", "clean_slate"]
    assert term["ladder"]["clean_slate_rejected"] is True
    assert term["ladder"]["inferred"] is False
    assert term["terminal_by_policy"] is True
    assert term["budget_spent"] is False          # a slot was never spendable
    note = triage._budget_note(term)
    assert "BY POLICY" in note and "BREADTH" not in note


def test_ladder_infers_rungs_on_artifacts_without_call_mode(tmp_path):
    """`call_mode` on retry events is new; an older run must still yield the
    ladder, and must say that it was inferred."""
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": False, "attempts": 3,
                                 "failure_kind": "invalid_schema"}},
        events=_stage_events("architecture", [
            {"kind": "retry", "stage": "architecture", "errors": ["a"],
             "failure_kind": "invalid_schema"},
        ]) + [{"kind": "serialization_recovery", "stage": "architecture",
               "failure_kind": "invalid_schema"}],
    )
    term = triage.collect_stages(run)["stages"][0]

    assert [r["mode"] for r in term["ladder"]["rungs"]] == [
        "normal", "serialization", "clean_slate"]
    assert term["ladder"]["inferred"] is True
    assert term["terminal_by_policy"] is True


def test_metered_ladder_shows_dispatch_counts_without_budget_inference(tmp_path):
    metrics = {
        "stage_drive_id": "drive-one", "execution_source": "provider",
        "drafts": 1, "repair_attempts": 0, "audit_calls": 1, "reconciliation_calls": 0,
        "provider_ok": True, "first_draft_accepted": True,
        "reader_contract_clean": True, "cost_usd": 0.009098058,
        "uncertain_exposure_usd": 0.0,
    }
    run = make_stage_run(
        tmp_path,
        status={"architecture": {"ok": True, **metrics}},
        events=[
            {"kind": "retry", "stage": "architecture", "stage_drive_id": "previous",
             "call_mode": "clean_slate", "failure_kind": "invalid_schema"},
            {"kind": "stage_done", "stage": "architecture", "ok": True, **metrics},
        ],
    )
    stage, = triage.collect_stages(run)["stages"]
    assert {key: stage[key] for key in metrics} == metrics
    assert stage["attempts"] is None and stage["attempt_budget_floor"] is None
    assert stage["ladder"]["rungs"] == []
    assert not stage["budget_spent"] and not stage["terminal_by_policy"]
    assert triage._stage_usage_text(stage) == "provider drafts=1 repairs=0 audits=1 reconciliations=0"





@pytest.mark.parametrize("raw,expected", [
    ("work unit bom-s001 invalid: missing-requirement-implementation=['db9_can']",
     "work unit <id> invalid: missing-requirement-implementation=…"),
    ("work unit b-1 invalid: no-parts=['J1', 'U2']",
     "work unit <id> invalid: no-parts=…"),
])
def test_norm_unit_error_is_a_stable_cross_run_key(raw, expected):
    """Unit id and argued values are per-instance; the failing check is not, or
    the same contract gap ranks as a separate row per design."""
    assert triage.norm_unit_error(raw) == expected



@pytest.mark.parametrize("persisted, exists", [(False, True), (True, True), (False, False)])
def test_board_code_recovers_existing_active_workspace_read_only(tmp_path, monkeypatch, persisted, exists):
    projects = tmp_path / "projects"
    workspace = tmp_path / "custom" if persisted else projects / "7" / "103"
    if exists:
        workspace.mkdir(parents=True)
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE projects (id INTEGER, user_id INTEGER, board_code TEXT, dir_path TEXT)")
        con.execute("INSERT INTO projects VALUES (103, 7, 'KC-ACTIVE', ?)",
                    (str(workspace) if persisted else None,))
    before = db.read_bytes()
    paths_before = set(tmp_path.rglob("*"))
    monkeypatch.setattr(triage, "resolve_projects_dir", lambda: projects)
    monkeypatch.setattr(triage, "resolve_db_path", lambda _projects: db)
    resolved, _note = triage.resolve_run("kc-active")
    assert resolved == (workspace if exists else None)
    assert db.read_bytes() == before
    assert set(tmp_path.rglob("*")) == paths_before


@pytest.mark.parametrize(
    ("verified", "wrong_unpriced_variant"), [(True, False), (False, False), (True, True)],
)
def test_bom_audit_distinguishes_live_identity_from_missing_assembly_inventory(
    tmp_path, monkeypatch, verified, wrong_unpriced_variant,
):
    from types import SimpleNamespace
    import kicraft.design.cli_app as cli_app
    import kicraft.design.library as library
    from kicraft.parts_library import jlcparts

    run, _, _ = make_run(tmp_path)
    mpn = "ESP32-S3-WROOM-1-N16R8"
    manifest = SimpleNamespace(
        name="esp32-s3-wroom-1-n16r8", mpn=mpn, sourcing={"lcsc": "C2913202"},
    )
    conflicting_manifest = SimpleNamespace(
        name="other-bundle", mpn="ESP32-S3-WROOM-1-N8R8", sourcing={"lcsc": "C2913202"},
    )
    monkeypatch.setattr(library, "_load_library_parts", lambda root: (
        [SimpleNamespace(manifest=manifest), SimpleNamespace(manifest=conflicting_manifest)], [],
    ))
    monkeypatch.setattr(jlcparts, "available", lambda: True)
    monkeypatch.setattr(jlcparts, "dump_age_days", lambda: 0)
    monkeypatch.setattr(jlcparts, "lookup", lambda cid: None)
    monkeypatch.setattr(cli_app.lcsc_retail, "enabled", lambda: True)
    monkeypatch.setattr(cli_app.lcsc_retail, "stock", lambda cid: {
        "product_code": cid, "product_model": mpn if verified else "UNVERIFIED-ORDER-CODE",
        "stock": 25_425, "min_buy": 1, "manufacturer": "ESPRESSIF",
    })
    _write(run / ".kicraft/state.json", {"bom": {"parts": [
        {"ref": ref,
         "mpn": "ESP32-S3-WROOM-1-N8R8" if ref == "U2" and wrong_unpriced_variant else mpn,
         "symbol": f"{manifest.name}:ESP32-S3-WROOM-1",
         "footprint": f"{manifest.name}:Physical",
         "sourcing_note": "LCSC C2913202" if ref == "U1" else None}
        for ref in ("U1", "U2")
    ]}})
    _write(run / ".kicraft/bom_prices.json", {
        "prices": {"U1": {"lcsc": "C2913202", "stock": 999_999}},
    })
    audit = triage.collect_bom_realness(run)
    assert audit["pass_a_suspects"] == (0 if verified else 1)
    if verified:
        assert audit["pass_b"][0]["tag"].startswith("MATCH")
        assert audit["pass_b"][0]["stock"] is None  # Neither retail nor price-cache stock is assembly stock.
        if wrong_unpriced_variant:
            assert audit["pass_c"][0]["tag"].startswith("MPN-MISMATCH")
            assert audit["pass_d"]["silent_substitution_suspects"] == ["U2"]
        else:
            assert audit["pass_c"][0]["tag"] == "LIBRARY-BUNDLE"
    else:
        assert audit["pass_b"][0]["tag"].startswith("UNVERIFIED")
        assert audit["pass_c"][0]["tag"] == "UNVERIFIED-LCSC"


@pytest.mark.parametrize("selection", ["C2977594", None, "C3406"])
def test_bom_audit_uses_procurement_selection_not_footprint_catalog_suffix(
    tmp_path, monkeypatch, selection,
):
    from types import SimpleNamespace
    import kicraft.design.cli_app as cli_app
    import kicraft.design.library as library
    from kicraft.parts_library import jlcparts

    run, _, _ = make_run(tmp_path)
    manifest = SimpleNamespace(
        name="dc3-2p54-16pas", mpn="DC3-2.54-16PAS", sourcing={"lcsc": "C2977594"},
    )
    monkeypatch.setattr(library, "_load_library_parts",
                        lambda root: ([SimpleNamespace(manifest=manifest)], []))
    monkeypatch.setattr(jlcparts, "available", lambda: True)
    monkeypatch.setattr(jlcparts, "dump_age_days", lambda: 0)
    monkeypatch.setattr(jlcparts, "lookup", lambda cid: (
        {"model": "2.54-2*8P简牛", "stock": 35_274} if cid == "C3406" else None
    ))
    monkeypatch.setattr(cli_app.lcsc_retail, "enabled", lambda: True)
    monkeypatch.setattr(cli_app.lcsc_retail, "stock", lambda cid: {
        "product_code": cid, "product_model": manifest.mpn, "stock": 3565,
    })
    _write(run / ".kicraft/state.json", {"bom": {"parts": [{
        "ref": "J2", "mpn": manifest.mpn,
        "symbol": "dc3-2p54-16pas:DC3-2.54-16PAS",
        "footprint": "dc3-2p54-16pas:IDC-TH_16P-P2.54_C3406",
        "sourcing_note": f"LCSC {selection}" if selection else None,
    }]}})
    audit = triage.collect_bom_realness(run)
    assert audit["pass_d"]["silent_substitution_suspects"] == (
        ["J2"] if selection == "C3406" else []
    )
    if selection is None:
        assert audit["pass_c"][0]["tag"] == "LIBRARY-BUNDLE"
    elif selection == "C2977594":
        assert audit["pass_b"][0]["tag"].startswith("MATCH")
        assert audit["pass_b"][0]["stock"] is None
