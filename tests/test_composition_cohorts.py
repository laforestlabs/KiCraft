import hashlib
import json
from pathlib import Path

import pytest

from kicraft.eval.composition_cohorts import (
    compare,
    curate,
    freeze,
    load_public_manifest,
    main,
    open_private_manifest,
    predicates_pass,
    retire,
    structure_hashes,
)
from kicraft.eval.composition_controls import public_cases

_BASE, _CANDIDATE, _DIGEST = "a" * 40, "b" * 40, "c" * 64


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _case(name, **extras):
    return {"id": name, "ancestry": f"ancestry-{name}", "family": f"family-{name}",
            "input": {"goal": f"Request {name}"}, "expected": "construct", "witness_inputs": {}, **extras}


def _spec(*cases, **extras):
    return {"cases": list(cases), "settings": {"lanes": ["construction"], "timeout_s": 5},
            "stopping_rules": {"attempts": 1}, **extras}


def _graph(*, part="control-a", target="bus", demand=2, capacity=4):
    return {"nodes": [
        {"id": "control", "role": "controller", "part": part},
        {"id": "indicator", "role": "indicator", "part": "lamp"},
        {"id": "bus", "kind": "resource", "role": "gpio", "demand": demand, "capacity": capacity},
        {"id": "domain", "kind": "isolation", "role": "local domain"},
    ], "edges": [
        {"source": "control", "target": target, "service": "control"},
        {"source": "indicator", "target": "bus", "service": "logic"},
        {"source": "bus", "target": "domain", "service": "containment"},
    ]}


def _known(name="known", **graph):
    return _case(name, structure=_graph(**graph))


def _withheld(name="novel", *, familiar="known", novelty="pairing", part="control-b", target="bus", **extras):
    return _case(name, set="withheld_composition", familiar=familiar, novelty=novelty,
                 structure=_graph(part=part, target=target), feasibility="feasible", **extras)


def _qualifications(*parts):
    return [dict(role=role, part=part, evidence_sha256=_DIGEST) for role, part in
            [("indicator", "lamp"), *(("controller", part) for part in parts)]]


def _frozen(spec, *, originals=None):
    return freeze(curate(spec, original_files=originals), baseline_revision=_BASE, candidate_revision=_CANDIDATE)


def _report(manifest, role, outcomes):
    rows = []
    for lane in manifest["settings"]["lanes"]:
        for case in manifest["cases"]:
            outcome, proof = outcomes[lane, case["id"]]
            verified = outcome == "construct"
            stopped = outcome == case["expected"] and not verified
            rows.append(dict(id=case["id"], family=case["family"], lane=lane, route=None,
                             boundary="complete", outcome=outcome,
                             reason=case.get("stop") if stopped else "private run diagnostic",
                             witness=proof, verified=verified, passed=verified or stopped,
                             graph_sha256=_DIGEST if verified else None))
    return dict(cases=rows, settings=manifest["settings"], manifest_sha256=manifest["manifest_sha256"],
                source_revision=manifest["revisions"][role])


def test_functional_graph_hash_ignores_ids_and_order_but_not_edges_or_parts():
    graph = _graph()
    ids = {node["id"]: f"renamed-{i}" for i, node in enumerate(graph["nodes"])}
    renamed = dict(nodes=[{**node, "id": ids[node["id"]]} for node in reversed(graph["nodes"])],
                   edges=[{**edge, "source": ids[edge["source"]], "target": ids[edge["target"]]}
                          for edge in reversed(graph["edges"])])
    original = structure_hashes(graph)
    assert structure_hashes(renamed) == original
    swapped = structure_hashes(_graph(part="control-b"))
    assert swapped["graph_sha256"] != original["graph_sha256"]
    assert swapped["structure_sha256"] == original["structure_sha256"]
    assert structure_hashes(_graph(target="domain"))["structure_sha256"] != original["structure_sha256"]


def test_symmetric_cycles_with_equal_roles_and_degree_do_not_become_aliases():
    nodes = [dict(id=str(i), role="controller") for i in range(6)]

    def graph(next_nodes):
        return dict(nodes=nodes, edges=[dict(source=str(a), target=str(b), service="clock")
                                       for a, b in enumerate(next_nodes)])

    assert structure_hashes(graph([1, 2, 3, 4, 5, 0])) != structure_hashes(graph([1, 2, 0, 4, 5, 3]))
    assert structure_hashes(graph([1, 0, 3, 2, 5, 4])) == structure_hashes(graph([3, 2, 1, 0, 5, 4]))


def test_structure_holdout_detects_parts_only_change_and_novel_pairing_is_separate():
    known = _known()
    withheld = _withheld(novelty="structure")
    spec = _spec(known, withheld, qualifications=_qualifications("control-b"))
    with pytest.raises(ValueError, match="leakage"):
        curate(spec)
    pairing = curate({**spec, "cases": [known, {**withheld, "novelty": "pairing"}]})
    assert not pairing["case_index"]["novel"]["contaminated"]
    structure = curate({**spec, "cases": [known, _withheld(novelty="structure", target="domain")]})
    assert not structure["case_index"]["novel"]["contaminated"]
    with pytest.raises(ValueError, match="familiar connection pattern"):
        curate({**spec, "cases": [known, _withheld(target="domain")]})


def test_withheld_matches_reviewed_complexity_and_relative_resource_pressure():
    withheld = _withheld(novelty="structure", target="domain")
    qual = _qualifications("control-b")
    assert curate(_spec(_known(demand=1, capacity=2), withheld, qualifications=qual))["counts"] == {
        "known": 1, "withheld_composition": 1,
    }
    with pytest.raises(ValueError, match="resource pressure"):
        curate(_spec(_known(demand=3, capacity=4), withheld, qualifications=qual))
    with pytest.raises(ValueError, match="separately qualified"):
        curate(_spec(_known(), withheld, qualifications=_qualifications("unqualified-alternative")))


def test_split_checks_connected_groups_not_case_or_family_labels():
    control_1 = _known("known")
    control_2 = _known("other", part="control-c")
    one = _withheld("one", ancestry=control_1["ancestry"].upper(), groups=["shared-lineage"])
    two = _withheld("two", familiar="other", part="control-d", groups=["shared-lineage"])
    spec = _spec(control_1, control_2, one, two, qualifications=_qualifications("control-b", "control-d"))
    with pytest.raises(ValueError, match="leakage"):
        curate(spec)
    spec["cases"][2] = {**one, "overlap": "independently documented shared ancestor"}
    frozen = _frozen(spec)
    assert {key for key, row in frozen["case_index"].items() if row["contaminated"]} == {"one", "two"}
    outcomes = {("construction", case["id"]): ("construct", {}) for case in spec["cases"]}
    replays = [_report(frozen, role, outcomes) for role in ("baseline", "candidate")]
    summary = compare(frozen, *replays)["lanes"][0]
    assert summary["sets"]["withheld_composition"]["cases"] == 2
    assert summary["novelty"] == {}


def test_structural_holdout_and_counterfactual_pair_cannot_split_same_pattern():
    novel = _withheld(novelty="structure", target="domain")

    def member(i):
        return _case(f"pair-{i}", family="counterfactual", feasibility="feasible", pair="group", change="value",
                     witness_inputs={"value": i}, structure=_graph(part=f"different-part-{i}", target="domain"))

    with pytest.raises(ValueError, match="related cases cross private evaluation sets"):
        curate(_spec(_known(), novel, member(1), member(2), qualifications=_qualifications("control-b")))


def test_published_controls_freeze_without_private_structure_requirements():
    cases = public_cases()
    frozen = _frozen(_spec(*cases, visibility="public"))
    assert frozen["counts"]["counterfactual"] == sum("pair" in case for case in cases)
    assert frozen["counts"]["known"] + frozen["counts"]["counterfactual"] == len(cases)
    assert all(not row["contaminated"] for row in frozen["case_index"].values())


def test_public_manifest_requires_independent_pin_and_detects_input_drift(tmp_path):
    spec = _spec(_case("public"), visibility="public")
    frozen = freeze(curate(spec), baseline_revision=_BASE, candidate_revision=_BASE)
    path = _write(tmp_path / "public.json", frozen)
    pin = frozen["manifest_sha256"]
    assert load_public_manifest(path, expected_sha256=pin)["cases"][0]["input"]["goal"] == "Request public"
    frozen["cases"][0]["input"]["goal"] = "Different request"
    _write(path, frozen)
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_public_manifest(path, expected_sha256=pin)
    with pytest.raises(ValueError, match="separately pinned"):
        load_public_manifest(path, expected_sha256=None)


def test_fresh_provenance_keeps_original_outside_checkout_and_preserves_stops(tmp_path):
    raw = tmp_path / "raw.txt"
    raw.write_text("original source contact and unsanitized design brief", encoding="utf-8")
    fresh = _case("fresh", set="fresh_requests", expected="clarify", stop="ambient range",
                  feasibility="needs_decision", fresh=dict(consented=True, sanitized=True,
                                                          independently_collected=True))
    spec = _spec(fresh)
    with pytest.raises(ValueError, match="consent"):
        curate(_spec({**fresh, "fresh": {**fresh["fresh"], "consented": False}}),
               original_files={"fresh": tmp_path / "not_read"})
    with pytest.raises(ValueError, match="outside development checkouts"):
        curate(spec, original_files={"fresh": Path(__file__)})
    manifest = _frozen(spec, originals={"fresh": raw})
    assert manifest["cases"][0]["original_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert raw.read_text() not in json.dumps(manifest)
    path = _write(tmp_path / "private.json", manifest)
    with pytest.raises(ValueError, match="public runner"):
        load_public_manifest(path, expected_sha256=manifest["manifest_sha256"])
    outcomes = {("construction", "fresh"): ("clarify", {})}
    result = compare(manifest, *(_report(manifest, role, outcomes) for role in ("baseline", "candidate")))
    serialized = json.dumps(result)
    assert result["lanes"][0]["sets"]["fresh_requests"]["candidate_correct_stops"] == 1
    assert not any(value in serialized for value in (fresh["family"], fresh["input"]["goal"], fresh["stop"]))


def test_verified_graph_does_not_satisfy_unproved_curator_predicate():
    case = _case("reviewed-contract", predicates=[dict(path=["contacts", 0, "pin"], equals="SDA")])
    manifest = _frozen(_spec(case, visibility="public"))
    key = "construction", case["id"]
    correct = {key: ("construct", {"contacts": [{"pin": "SDA"}]})}
    wrong = {key: ("construct", {"contacts": [{"pin": "SCL"}]})}
    assert predicates_pass(case, correct[key][1])
    assert not predicates_pass(case, wrong[key][1])
    with pytest.raises(ValueError, match="failed witness predicates"):
        compare(manifest, _report(manifest, "baseline", correct), _report(manifest, "candidate", wrong))


def test_pair_comparison_catches_dropped_obligation_despite_two_constructed_rows():
    def member(i):
        return _case(f"member-{i}", family="paired", pair="trial", change="count",
                     witness_inputs={"count": i, "supply": "external"}, pair_predicates={
                         "changed": [dict(path=["inspected_loads"], equals=i)],
                         "preserved": [dict(path=["supply", "role"], equals="external")],
                     })

    a, b = member(1), member(2)
    del a["witness_inputs"]["count"]  # The base keeps the implicit default.
    manifest = _frozen(_spec(a, b, visibility="public",
                             settings={"lanes": ["construction", "reviewed"]}))
    evidence = {(lane, case["id"]): ("construct", dict(inspected_loads=i, supply={"role": "external"}))
                for i, case in enumerate((a, b), 1) for lane in manifest["settings"]["lanes"]}
    baseline = _report(manifest, "baseline", evidence)
    evidence["reviewed", b["id"]] = ("construct", dict(inspected_loads=2, supply={"role": "internal"}))
    candidate = _report(manifest, "candidate", evidence)
    result = compare(manifest, baseline, candidate)
    assert result["lanes"][0]["counterfactual_pairs"] == {"both": 1}
    assert result["lanes"][1]["counterfactual_pairs"] == {"loss": 1}
    candidate["cases"].pop()
    with pytest.raises(ValueError, match="missing case/lane"):
        compare(manifest, baseline, candidate)
    with pytest.raises(ValueError, match="exactly two"):
        curate(_spec(a, b, {**b, "id": "third"}, visibility="public"))


def test_private_permit_one_use_per_revision_and_retirement(tmp_path):
    manifest = _frozen(_spec(_known()))
    path = _write(tmp_path / "manifest.json", manifest)
    digest = manifest["manifest_sha256"]
    permit = _write(tmp_path / "permit.json", {
        "schema_version": 1, "authorization": "sealed-composition-pair",
        "manifest_sha256": digest, "revisions": manifest["revisions"],
    })
    args = dict(expected_sha256=digest, authorization_path=permit,
                authorization_sha256=hashlib.sha256(permit.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="not authorized"):
        open_private_manifest(path, role="baseline", source_revision=_CANDIDATE, **args)
    with pytest.raises(ValueError, match="without a recorded exposure"):
        retire(path, expected_sha256=digest)
    assert open_private_manifest(path, role="baseline", source_revision=_BASE, **args)["revisions"]["baseline"] == _BASE
    with pytest.raises(ValueError, match="already exposed"):
        open_private_manifest(path, role="baseline", source_revision=_BASE, **args)
    open_private_manifest(path, role="candidate", source_revision=_CANDIDATE, **args)
    record = retire(path, expected_sha256=digest)
    assert record["set"] == "known" and record["exposed_roles"] == ["baseline", "candidate"]
    assert record["references"] == [dict(ancestry="ancestry-known", structure=_graph())]
    with pytest.raises(ValueError, match="retired"):
        open_private_manifest(path, role="candidate", source_revision=_CANDIDATE, **args)


def test_retired_case_cannot_reenter_novelty_by_refreezing_revisions(tmp_path):
    cases = _spec(_known(), _withheld(), qualifications=_qualifications("control-b"))

    def exposure(frozen):
        path = _write(tmp_path / "manifest.json", frozen)
        digest = frozen["manifest_sha256"]
        permit = _write(tmp_path / "permit.json", dict(schema_version=1, authorization="sealed-composition-pair",
                                                      manifest_sha256=digest, revisions=frozen["revisions"]))
        open_private_manifest(path, expected_sha256=digest, authorization_path=permit,
                              authorization_sha256=hashlib.sha256(permit.read_bytes()).hexdigest(),
                              role="candidate", source_revision=frozen["revisions"]["candidate"])
        return path

    first = _frozen(cases)
    path = exposure(first)
    retire(path, expected_sha256=first["manifest_sha256"])
    repinned = freeze(curate(cases), baseline_revision=_BASE, candidate_revision="d" * 40)
    with pytest.raises(ValueError, match="leakage"):
        exposure(repinned)


def test_cli_private_defaults_write_exclusive_custody_artifacts(tmp_path, capsys):
    spec = _write(tmp_path / "spec.json", _spec(_case("private")))
    draft = tmp_path / "draft.json"
    frozen = tmp_path / "frozen.json"
    main(["curate", str(spec), str(draft)])
    main(["freeze", str(draft), str(frozen), "--baseline-revision", _BASE, "--candidate-revision", _CANDIDATE])
    assert json.loads(frozen.read_bytes())["visibility"] == "private"
    assert frozen.stat().st_mode & 0o077 == 0
    assert capsys.readouterr() == ("", "")
    with pytest.raises(SystemExit) as error:
        main(["curate", str(spec), str(draft)])
    assert error.value.code == 2
    assert str(spec) not in capsys.readouterr().err
