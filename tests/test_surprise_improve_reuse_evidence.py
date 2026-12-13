"""Exercise offline replay classification with attempt-scoped evidence only."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / ".agents/skills/kicraft-surprise-improve/reuse_evidence.py"
_spec = importlib.util.spec_from_file_location("surprise_improve_reuse_evidence", SCRIPT)
reuse_evidence = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reuse_evidence)

CIRCUIT = "reuse:reviewed_circuit"
LEAF = "reuse:qualified_leaf"
CANDIDATE = {"identity": "d" * 64, "content_hash": "e" * 64}


def _attempts():
    brief = {"slot": 1, "brief_sha256": "a" * 64}
    graph = {"identity": "b" * 64, "fingerprint": "c" * 64}
    earlier = {**brief, "run_id": "private-first-run", "project_id": 12,
               "circuit": {**graph, "reviewed": True, "source": "constructed"},
               "leaves": [CANDIDATE.copy()]}
    replay = {**brief, "run_id": "private-second-run", "project_id": 13,
              "circuit": {**graph, "eligible": True, "source": "constructed"}}
    return earlier, replay


def _leaf(**changes):
    return {**CANDIDATE, "instance": "private/sheet/instance", "eligible": True, "status": "reused",
            "local_solve_performed": False, "installed_verified": True, "parent_preserved": True,
            **changes}


@pytest.mark.parametrize(("source", "verdict", "reason"), [
    ("constructed", True, "graph_stable"),
    ("provider", False, "reviewed_circuit_reauthored"),
    (None, None, "reuse_path_unproved"),
])
def test_stable_electrical_graph_preserves_who_owned_it(source, verdict, reason):
    earlier, replay = _attempts()
    replay["circuit"].update(source=source, reviewed=False)
    replay["leaves"] = [_leaf(status="replicated_within_project", installed_verified=None, parent_preserved=None)]
    result = reuse_evidence.compare_reuse(earlier, replay)
    assert result["checks"] == {CIRCUIT: verdict, LEAF: None}
    assert result["details"][CIRCUIT] == {"reason": reason, "replay_source": source}


def test_warm_native_install_is_separate_from_a_changed_electrical_graph():
    earlier, replay = _attempts()
    replay["circuit"].update(fingerprint="f" * 64, source="provider")
    replay["leaves"] = [_leaf(), _leaf(instance="not qualified", eligible=False, status="miss")]
    result = reuse_evidence.compare_reuse(earlier, replay)
    assert result["checks"] == {CIRCUIT: False, LEAF: True}
    assert result["details"][LEAF]["instance_outcomes"] == {"verified": 1, "ineligible": 1}


@pytest.mark.parametrize("side, changes, reason", [
    (0, {"reviewed": False}, "missing_reviewed_contract"),
    (0, {"reviewed": None}, "missing_reviewed_contract"),
    (1, {"eligible": False}, "eligibility_unproved"),
    (1, {"eligible": None}, "eligibility_unproved"),
    (1, {"identity": "1" * 64}, "contract_changed"),
    (1, {"fingerprint": None}, "fingerprint_unproved"),
])
def test_graph_drift_needs_the_same_proved_reviewed_scope(side, changes, reason):
    attempts = _attempts()
    attempts[1]["circuit"]["fingerprint"] = "f" * 64
    attempts[side]["circuit"].update(changes)
    result = reuse_evidence.compare_reuse(*attempts)
    assert result["checks"][CIRCUIT] is None
    assert result["details"][CIRCUIT]["reason"] == reason


def test_unreached_scopes_are_neither_success_nor_miss():
    earlier, replay = _attempts()
    earlier.pop("leaves")
    earlier.pop("circuit")
    replay["circuit"] = None
    replay["leaves"] = None
    assert reuse_evidence.compare_reuse(earlier, replay)["checks"] == {CIRCUIT: None, LEAF: None}


@pytest.mark.parametrize("changes, outcome", [
    ({"status": "miss", "installed_verified": None, "parent_preserved": None}, "lookup_or_install_failed"),
    ({"status": "qualified_failed", "parent_preserved": None}, "lookup_or_install_failed"),
    ({"status": "rejected_instance", "parent_preserved": None}, "lookup_or_install_failed"),
    ({"status": "already_published", "local_solve_performed": True}, "local_solve"),
    ({"installed_verified": False, "parent_preserved": None}, "install_rejected"),
    ({"parent_preserved": False}, "parent_not_preserved"),
])
def test_one_definite_eligible_miss_is_not_masked_by_other_instances(changes, outcome):
    earlier, replay = _attempts()
    replay["leaves"] = [
        _leaf(instance="verified"),
        _leaf(instance="pending", parent_preserved=None),
        _leaf(instance="missed", **changes),
    ]
    result = reuse_evidence.compare_reuse(earlier, replay)
    assert result["checks"][LEAF] is False
    assert result["details"][LEAF]["instance_outcomes"] == {
        "verified": 1, "install_or_preservation_unproved": 1, outcome: 1,
    }


@pytest.mark.parametrize("changes", [
    {"eligible": None},
    {"local_solve_performed": None},
    {"installed_verified": None},
    {"parent_preserved": None},
    {"status": None},
    {"status": "published"},
    {"content_hash": None},
    {"content_hash": "f" * 64},
])
def test_one_good_instance_cannot_cover_an_unresolved_candidate(changes):
    earlier, replay = _attempts()
    replay["leaves"] = [_leaf(), _leaf(instance="unresolved", **changes)]
    assert reuse_evidence.compare_reuse(earlier, replay)["checks"][LEAF] is None


@pytest.mark.parametrize("candidate, changes", [
    ([], {}),
    ([CANDIDATE], {"eligible": False}),
    ([CANDIDATE], {"eligible": None}),
    ([CANDIDATE], {"identity": "f" * 64}),
    ([CANDIDATE], {"content_hash": "f" * 64}),
    ([CANDIDATE], {"content_hash": None}),
])
def test_local_solve_or_miss_without_exact_eligible_prior_proof_is_inconclusive(candidate, changes):
    earlier, replay = _attempts()
    earlier["leaves"] = candidate
    replay["leaves"] = [_leaf(status="miss", local_solve_performed=True, **changes)]
    assert reuse_evidence.compare_reuse(earlier, replay)["checks"][LEAF] is None
    replay["leaves"][0].update(status="reused", local_solve_performed=False)
    assert reuse_evidence.compare_reuse(earlier, replay)["checks"][LEAF] is None


@pytest.mark.parametrize("side, changes, error", [
    (0, {"slot": 0}, r"earlier\.slot must be a positive integer"),
    (0, {"slot": True}, r"earlier\.slot must be a positive integer"),
    (1, {"slot": 2}, "slot must match"),
    (1, {"project_id": -1}, r"replay\.project_id must be a positive integer"),
    (1, {"project_id": 13.0}, r"replay\.project_id must be a positive integer"),
    (1, {"project_id": 12}, "project_id must be distinct"),
    (1, {"run_id": " "}, r"replay\.run_id must be a nonempty string"),
    (1, {"run_id": "private-first-run"}, "run_id must be distinct"),
    (1, {"brief_sha256": "A" * 64}, r"replay\.brief_sha256 must be a lowercase SHA-256 digest"),
    (1, {"brief_sha256": "b" * 64}, "brief_sha256 must match"),
    (0, {"circuit": {"identity": "b" * 63}}, r"earlier\.circuit\.identity must be a lowercase SHA-256 digest"),
    (1, {"circuit": {"eligible": 1}}, r"replay\.circuit\.eligible must be true, false or null"),
    (0, {"leaves": [{"identity": CANDIDATE["identity"]}]}, r"earlier\.leaves\[0\]\.content_hash"),
    (1, {"leaves": {}}, r"replay\.leaves must be an array or null"),
    (1, {"leaves": [_leaf(content_hash="not-a-hash")]}, r"replay\.leaves\[0\]\.content_hash"),
    (1, {"leaves": [_leaf(installed_verified=1)]}, r"replay\.leaves\[0\]\.installed_verified"),
    (1, {"leaves": [_leaf(), _leaf(status="miss")]}, "duplicates a replay instance"),
])
def test_malformed_or_misbound_receipts_do_not_return_partial_checks(side, changes, error):
    attempts = _attempts()
    attempts[side].update(changes)
    with pytest.raises(ValueError, match=error):
        reuse_evidence.compare_reuse(*attempts)


def test_cli_outputs_only_redacted_evidence_and_fails_closed_on_invalid_receipt(tmp_path):
    earlier, replay = _attempts()
    replay["leaves"] = [_leaf()]
    left, right = tmp_path / "earlier.json", tmp_path / "replay.json"
    left.write_text(json.dumps(earlier), encoding="utf-8")
    right.write_text(json.dumps(replay), encoding="utf-8")
    cmd = [sys.executable, "-B", str(SCRIPT), str(left), str(right)]

    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)["checks"] == {CIRCUIT: True, LEAF: True}
    for private in (earlier["run_id"], replay["run_id"], CANDIDATE["content_hash"], replay["leaves"][0]["instance"]):
        assert private not in result.stdout

    right.write_text('{"slot": 1, "slot": 2}', encoding="utf-8")
    invalid = subprocess.run(cmd, text=True, capture_output=True)
    assert invalid.returncode != 0
    assert invalid.stdout == ""
    assert "replay receipt: duplicate JSON object key" in invalid.stderr
    assert str(tmp_path) not in invalid.stderr
