import json
from pathlib import Path

import pytest

from kicraft.eval.electrical_baseline import STAGES, digest, inventory
from kicraft.eval.electrical_candidate import sha, witness_passed
from kicraft.eval.electrical_differential import RetainedEvidence, _base_failures, _binding, _deployed, _replay


def _custody(root):
    manifest = root / "manifest"
    manifest.write_text("".join(f"{sha(path)}  ./{path.relative_to(root)}\n" for path in root.rglob("*") if path.is_file()))
    return RetainedEvidence(root, manifest)


def test_binding_rejects_an_unsubmitted_paraphrase():
    row, brief, *_ = next(inventory())
    key = {k: row[k] for k in ("index", "slug")}
    value = "sha256:" + digest(brief)
    manifest = dict(key, brief_hash=value)
    record = dict(key, original_brief_hash=value, execution_brief_hash=value)
    execution = dict(record, execution_brief=brief, consent=[])
    _binding(row, brief, manifest, execution, record, brief.encode())
    with pytest.raises(ValueError, match="brief binding differs"):
        _binding(row, brief, manifest, execution, record, b"An abbreviated description")
    with pytest.raises(ValueError, match="brief binding differs"):
        _binding(row, brief, manifest, dict(execution, consent=["approve"]), record, brief.encode())


def test_retained_unit_is_not_a_provider_response_or_commit(tmp_path):
    root = tmp_path / "run"
    drafts = root / ".kicraft/drafts"
    drafts.mkdir(parents=True)
    candidate = {"groups": [{"id": "resistor", "value": "10k"}]}
    units = [dict(stage="bom", unit_id=name, requirement_ids=[name], planned_resolution_source=source)
             for name, source in [("a", "lowerer"), ("b", "model")]]
    (drafts / "bom-units.json").write_text(json.dumps(dict(stage="bom", work_units=units, candidates={"a": candidate})))
    (root / "events.jsonl").write_text('{"kind":"candidate_decoded","stage":"intent"}\n')
    evidence = _custody(tmp_path)
    state = dict(intent={"goal": "Paraphrase"}, open_questions=[dict(stage="bom", blocking=False, material=True)])
    run = dict(slug="demo", design_status="parked", failed_stage="bom", design_failure_kind="clarification_required",
               failure_codes=[], design_committed=False, park_rounds=1, delivery_status="design-only-incomplete")
    outcome = _deployed(evidence, Path("run"), state, run)
    assert outcome["stages"]["intent"]["committed"] is True
    assert outcome["stages"]["bom"]["committed"] is False
    assert [u["accepted_fingerprint"] for u in outcome["units"]["bom"]] == [digest(candidate), None]
    assert outcome["parks"][0]["answered"] is False
    assert outcome["raw_provider_responses"] == "unavailable"
    state["open_questions"][0]["answer"] = "fabricated approval"
    with pytest.raises(ValueError, match="missing material park"):
        _deployed(evidence, Path("run"), state, run)


def test_base_failures_are_retained_and_integrity_changes_fail(tmp_path):
    layout = tmp_path / "layout"
    native = tmp_path / "native"
    layout.write_text("".join(f"FAILED tests/test_layout.py::test_render[{i}]\n" for i in range(4)))
    native.write_text("FAILED tests/test_replay.py::test_native - payload differs\n")
    evidence = _custody(tmp_path)
    failures = _base_failures(evidence, ["layout", "native"])
    assert failures[-1]["failures"] == ["tests/test_replay.py::test_native"]
    native.write_text("1 passed\n")
    with pytest.raises(ValueError, match="altered retained artifact"):
        _base_failures(evidence, ["layout", "native"])


def test_reading_a_new_response_file_cannot_expand_custody(tmp_path):
    evidence = _custody(tmp_path)
    (tmp_path / "response.json").write_text('{"content":"unretained response"}')
    with pytest.raises(ValueError, match="unbound retained artifact"):
        evidence.json("response.json")


def test_no_retained_intent_cannot_be_substituted_from_benchmark():
    result = _replay("A detailed unsubmitted interpretation cannot be inferred.", {})
    assert result == dict(status="unavailable", boundary="intent", failure="no_committed_intent")


def test_typed_witness_requires_saved_graph_and_brief(tmp_path):
    from kicraft.server.electrical_session import graph_digest

    brief = "Original brief"
    bom = dict(parts=[dict(ref="R1", mpn="RC0805FR-0710KL")], connections=[])
    receipt = dict(brief=digest(brief), graph=graph_digest(bom),
                   sourcing={"parts": [{"verdict": "pass"}]})
    row = dict(outcome="validated_wiring", procurement="verified", resumed=True,
               committed_stages=list(STAGES), engineering_checks=["ownership"],
               provider_attempts=0, receipt=receipt, graph_sha256=receipt["graph"])
    path = tmp_path / "state.json"
    assert not witness_passed(row, path, brief)
    state = dict(
        intent={"goal": "Paraphrased original"}, functional_spec={"blocks": ["scalar"]},
        architecture={"requirements": ["resistor"]}, bom=bom, wiring_complete=True,
        stage_status={stage: {"ok": True} for stage in STAGES}, electrical_plan=receipt,
    )
    path.write_text(json.dumps(state))
    assert witness_passed(row, path, brief)
    assert not witness_passed(row, path, "Paraphrased original")
    bom["parts"][0]["mpn"] = "RC0805FR-071KL"
    path.write_text(json.dumps(state))
    assert not witness_passed(row, path, brief)
