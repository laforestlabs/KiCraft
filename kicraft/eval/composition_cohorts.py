"""Offline curator and custody tools for compositional-generalization cohorts.

A spec has visibility (private unless explicit public), cases, settings (including
lanes), stopping_rules and optional references and qualifications. A reviewed
structure has nodes (id, role, optional kind/count/part) and directed edges
(source, target, service). Resource and isolation nodes are typed; each resource
also declares its reviewed demand/capacity in the same unit. Node IDs are local
joins, never evidence of familiarity. Supply reviewed references from fixtures,
demonstrations, known assemblies and past evaluations; ancestry-only references
retain known lineage when a functional graph cannot be determined. Primitive
qualifications bind a role and optional part to independent evidence SHA-256.
A case's optional predicates assert path/equals against independently observed
witness JSON. Custom counterfactuals declare changed and preserved predicate
lists in pair_predicates, independently of the implementation that is selected.

Public manifests can be loaded using a separately pinned digest. Private ones
must remain in one curator custody directory outside all checkouts. A separate,
explicitly authorized and digest-pinned permit is required before each revision
can obtain its cases. This module never runs the evaluator or a provider.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re

from .external_briefs import stable_hash

_VERSION = 1
_CHECKOUT = Path(__file__).resolve().parents[2]
_SETS = {"known", "withheld_composition", "counterfactual", "fresh_requests"}
_EXPECTED = {"construct", "reject", "clarify", "unsupported", "inconclusive", "construct_or_stop"}
_REQUIRED_STOPS = {"reject", "clarify", "unsupported"}
_FEASIBILITY = {"feasible", "infeasible", "needs_decision", "unsupported", "unverified"}
_ROLES = ("baseline", "candidate")
_FRESH_ATTESTATION = {"consented": True, "sanitized": True, "independently_collected": True}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(value, description):
    _require(isinstance(value, dict), f"invalid {description}")
    return value


def _array(value, description):
    _require(isinstance(value, list), f"invalid {description}")
    return value


def _text(value, description):
    _require(isinstance(value, str) and value.strip() and "\0" not in value, f"invalid {description}")
    return value


def _label(value, description):
    return " ".join(_text(value, description).casefold().split())


def _sha(value):
    return stable_hash(value).removeprefix("sha256:")


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _clone(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _role_revisions(revisions, *, private):
    _require(isinstance(revisions, dict) and set(revisions) == set(_ROLES), "invalid pinned revisions")
    _require(all(isinstance(value, str) and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value)
                 for value in revisions.values()), "revisions must be full Git hashes")
    _require(not private or revisions["baseline"] != revisions["candidate"],
             "private baseline and candidate must be distinct")


def _graph(structure):
    structure = _object(structure, "structure")
    _require(set(structure) == {"nodes", "edges"}, "structure requires nodes and edges")
    nodes, by_id, loads = [], {}, []
    for node in _array(structure["nodes"], "graph nodes"):
        node = _object(node, "graph node")
        node_id = _text(node.get("id"), "graph node ID")
        role = _label(node.get("role"), "graph role")
        kind = node.get("kind", "function")
        count = node.get("count", 1)
        _require(kind in ("function", "resource", "isolation"), "invalid graph node kind")
        _require(type(count) is int and count > 0, "graph multiplicity must be a positive integer")
        _require(node_id not in by_id, "duplicate graph node ID")
        part = _label(node["part"], "graph part identity") if "part" in node else ""
        fields = {"id", "role", "kind", "count", "part"}
        if kind == "resource":
            fields |= {"demand", "capacity"}
            demand, capacity = node.get("demand"), node.get("capacity")
            _require(type(demand) in (int, float) and type(capacity) in (int, float)
                     and 0 <= demand < float("inf") and 0 < capacity < float("inf"),
                     "resource pressure requires nonnegative demand and positive finite capacity")
            loads.append((role, count, Fraction(str(demand)) / Fraction(str(capacity))))
        _require(set(node) <= fields, "unexpected graph node field")
        by_id[node_id] = len(nodes)
        nodes.append((kind, role, count, part))
    _require(any(kind == "function" for kind, *_ in nodes), "graph has no functions")

    edges = set()
    for edge in _array(structure["edges"], "graph edges"):
        edge = _object(edge, "graph edge")
        _require(set(edge) == {"source", "target", "service"}, "invalid graph edge fields")
        source = _text(edge["source"], "graph source")
        target = _text(edge["target"], "graph target")
        _require(source in by_id and target in by_id, "graph edge refers to an unknown node")
        link = by_id[source], by_id[target], _label(edge["service"], "graph service")
        _require(link not in edges, "duplicate graph service edge")
        edges.add(link)
    return nodes, edges, loads


def _canonical_graph(labels, edges):
    """Exact colored directed graph canonicalization, including symmetric graphs."""
    adjacent = [[] for _ in labels]
    outgoing = defaultdict(set)
    for source, target, service in edges:
        adjacent[source].append((0, service, target))
        adjacent[target].append((1, service, source))
        outgoing[source, target].add(service)

    def twins(a, b):
        # A transposition preserves this subgraph; no need to search both branches.
        if outgoing.get((a, a)) != outgoing.get((b, b)) or outgoing.get((a, b)) != outgoing.get((b, a)):
            return False
        return {(d, s, n) for d, s, n in adjacent[a] if n not in (a, b)} == {
            (d, s, n) for d, s, n in adjacent[b] if n not in (a, b)
        }

    def refine(cells):
        while True:
            colors = {node: color for color, cell in enumerate(cells) for node in cell}
            refined = []
            for cell in cells:
                signatures = defaultdict(list)
                for node in cell:
                    key = tuple(sorted((direction, service, colors[other])
                                       for direction, service, other in adjacent[node]))
                    signatures[key].append(node)
                refined.extend(signatures[key] for key in sorted(signatures))
            if len(refined) == len(cells):
                return refined
            cells = refined

    def canonical(cells, links):
        cells = refine(cells)
        index = min((i for i, cell in enumerate(cells) if len(cell) > 1),
                    key=lambda i: (len(cells[i]), i), default=None)
        if index is None:
            order = [cell[0] for cell in cells]
            positions = {node: i for i, node in enumerate(order)}
            return tuple(labels[node] for node in order), tuple(sorted(
                (positions[a], positions[b], service) for a, b, service in links
            ))
        branches = []
        cell = cells[index]
        best = None
        for node in cell:
            if any(twins(node, other) for other in branches):
                continue
            branches.append(node)
            rest = [other for other in cell if other != node]
            result = canonical([*cells[:index], [node], rest, *cells[index + 1:]], links)
            if best is None or result < best:
                best = result
        return best

    # Independent components can be ordered without individualizing their nodes
    # against one another (e.g. multiple identical standalone isolated functions).
    unseen = set(range(len(labels)))
    components = []
    while unseen:
        todo = [unseen.pop()]
        colors = defaultdict(list)
        links = []
        while todo:
            node = todo.pop()
            colors[labels[node]].append(node)
            for direction, service, other in adjacent[node]:
                if direction == 0:
                    links.append((node, other, service))
                if other in unseen:
                    unseen.remove(other)
                    todo.append(other)
        components.append(canonical([colors[key] for key in sorted(colors)], links))
    return sorted(components)


def _structure_record(structure):
    nodes, edges, loads = _graph(structure)
    anonymous = [node[:3] for node in nodes]
    shape = _sha(_clone(_canonical_graph(anonymous, edges)))
    graph = _sha(_clone(_canonical_graph(nodes, edges))) if any(part for *_, part in nodes) else shape
    primitives = frozenset((role, part) for kind, role, _, part in nodes if kind == "function")
    functions = sum(count for kind, _, count, _ in nodes if kind == "function")
    profile = (functions, len({role for role, _ in primitives}), sum(n[2] for n in nodes),
               len(edges), tuple(sorted(loads)))
    return graph, shape, primitives, profile


def structure_hashes(structure):
    """Return order/ID-invariant digests with and without part identities."""
    graph, shape, _, _ = _structure_record(structure)
    return {"graph_sha256": graph, "structure_sha256": shape}


def _private_path(path):
    path = Path(path).resolve()
    _require(not path.is_relative_to(_CHECKOUT) and not any(
        (parent / ".git").exists() for parent in path.parents
    ), "private custody files must be outside development checkouts")
    return path


def _qualification_index(qualifications):
    index = set()
    for item in _array(qualifications, "primitive qualifications"):
        item = _object(item, "primitive qualification")
        _require(set(item) <= {"role", "part", "evidence_sha256"} and _digest(item.get("evidence_sha256")),
                 "qualifications require an independent evidence digest")
        key = (_label(item.get("role"), "qualification role"),
               _label(item["part"], "qualification part") if "part" in item else "")
        _require(key not in index, "duplicate primitive qualification")
        index.add(key)
    return index


def _groups(item):
    ancestry = _label(item.get("ancestry"), "case or reference ancestry")
    groups = [_label(group, "group ID") for group in _array(item.get("groups", []), "groups")]
    _require(len(set(groups)) == len(groups), "duplicate group ID")
    return [("ancestry", ancestry), *(("group", group) for group in groups)]


def _validate_case(case, *, private):
    case = _object(case, "case")
    _text(case.get("id"), "case ID")
    _text(case.get("family"), "family")
    _groups(case)
    cohort = case.get("set")
    _require(isinstance(cohort, str) and cohort in _SETS, "invalid evaluation set")
    _require(private or cohort in {"known", "counterfactual"}, "private set in a public manifest")
    expected = _text(case.get("expected"), "expected outcome")
    _require(expected in _EXPECTED, "invalid expected outcome")
    if expected != "construct" or "stop" in case:
        _text(case.get("stop"), "specific stop diagnostic")
    _text(_object(case.get("input"), "reviewed input").get("goal"), "sanitized goal")
    _object(case.get("witness_inputs"), "independent witness inputs")
    if "predicates" in case:
        _assertions(case["predicates"])
    if "feasibility" in case:
        feasibility = _text(case["feasibility"], "reviewed feasibility")
        _require(feasibility in _FEASIBILITY, "invalid reviewed feasibility")
        _require(expected != "construct" or feasibility == "feasible", "construction must be reviewed feasible")
        _require(expected != "reject" or feasibility == "infeasible", "rejection must be reviewed infeasible")
    if cohort == "fresh_requests":
        attestation = case.get("fresh")
        _require(isinstance(attestation, dict) and attestation.keys() == _FRESH_ATTESTATION.keys()
                 and all(attestation[k] is True for k in _FRESH_ATTESTATION)
                 and _digest(case.get("original_sha256")),
                 "fresh cases require consent, independent collection, sanitization and a bound original")
    else:
        _require("fresh" not in case and "original_sha256" not in case, "fresh custody on a non-fresh case")
    if private and cohort != "known":
        _require("feasibility" in case, "private evaluation requires independently reviewed feasibility")
        _require("structure" in case or (cohort == "fresh_requests" and
                 case["feasibility"] in {"needs_decision", "unverified"}),
                 "private evaluation requires independently reviewed structure")
    if "overlap" in case:
        _text(case["overlap"], "documented overlap rationale")
    if "novelty" in case or "familiar" in case:
        _require(cohort == "withheld_composition", "novelty metadata belongs to withheld composition")
    if cohort == "withheld_composition":
        _require(case.get("novelty") in ("pairing", "structure"), "withheld case requires a novelty class")
        _text(case.get("familiar"), "matched familiar case ID")
    if cohort == "counterfactual":
        _text(case.get("pair"), "counterfactual pair ID")
        _text(case.get("change"), "counterfactual change")
    else:
        _require(not ({"pair", "change", "pair_predicates"} & case.keys()),
                 "counterfactual metadata on another set")


def _assertions(assertions):
    lookup = {}
    for assertion in _array(assertions, "independent predicate assertions"):
        assertion = _object(assertion, "independent predicate assertion")
        _require(set(assertion) == {"path", "equals"}, "predicate requires a path and an expected value")
        path = _array(assertion["path"], "predicate path")
        _require(path and all((type(p) is int and p >= 0) or (isinstance(p, str) and p) for p in path),
                 "invalid predicate path")
        key = tuple(path)
        _require(key not in lookup, "duplicate predicate path")
        lookup[key] = assertion["equals"]
    _require(lookup, "predicates must contain independent facts")
    return lookup


def _facts_match(assertions, witness):
    try:
        for path, expected in assertions.items():
            actual = witness
            for token in path:
                if not isinstance(actual, list if type(token) is int else dict):
                    return False
                actual = actual[token]
            if _sha(actual) != _sha(expected):
                return False
    except (KeyError, IndexError, ValueError):
        return False
    return True


def predicates_pass(case, witness):
    """Check predeclared path-equality predicates against independent witness JSON."""
    return "predicates" not in case or _facts_match(_assertions(case["predicates"]), witness)


def _pair_predicates(member):
    predicates = _object(member.get("pair_predicates"), "counterfactual predicates")
    _require(set(predicates) == {"changed", "preserved"}, "pair requires change and preservation predicates")
    result = {kind: _assertions(assertions) for kind, assertions in predicates.items()}
    _require(not result["changed"].keys() & result["preserved"].keys(),
             "a counterfactual fact cannot be both changed and preserved")
    return result


def _stratum(profile):
    functions, _, _, _, loads = profile
    size = "2_or_fewer" if functions <= 2 else "3_to_4" if functions <= 4 else "5_or_more"
    pressure = max((ratio for _, _, ratio in loads), default=0)
    if pressure >= 1:
        load = "at_or_over"
    elif pressure >= Fraction(4, 5):
        load = "high"
    else:
        load = "low" if pressure > 0 else "unused"
    return f"{size}:{load}"


def _split(cases, references, qualifications, *, private, components=None):
    """Connect every relation before checking the split; contamination propagates."""
    by_id, pairs = {}, defaultdict(list)
    records, keys, full_graph, known = [], {}, {}, set()
    for i, item in enumerate([*cases, *references]):
        is_case = i < len(cases)
        item = _object(item, "case or reference")
        groups = _groups(item)
        if is_case:
            _validate_case(item, private=private)
            _require(item["id"] not in by_id, "duplicate case ID")
            by_id[item["id"]] = i
            if "pair" in item:
                pairs[item["pair"]].append(item)
                groups.append(("pair", item["pair"]))
        else:
            _require(set(item) <= {"ancestry", "groups", "structure"}, "invalid development reference")
        if not is_case or not private or item["set"] == "known":
            known.add(i)
        record = _structure_record(item["structure"]) if "structure" in item else None
        records.append(record)
        keys[i] = groups
        if record:
            full_graph[i] = record[0]
            groups.append(("graph", record[0]))

    for pair in pairs.values():
        _require(len(pair) == 2, "counterfactual pair must contain exactly two cases")
        first, second = pair
        change = first["change"]
        a, b = first["witness_inputs"], second["witness_inputs"]
        difference = (a.keys() ^ b.keys()) | {key for key in a.keys() & b.keys() if _sha(a[key]) != _sha(b[key])}
        _require(first["family"] == second["family"] and change == second["change"] and difference == {change},
                 "counterfactual pair must differ in exactly its declared requirement")
        if "pair_predicates" in first or "pair_predicates" in second:
            a, b = _pair_predicates(first), _pair_predicates(second)
            _require(a["preserved"] == b["preserved"] and a["changed"].keys() == b["changed"].keys()
                     and any(a["changed"][path] != b["changed"][path] for path in a["changed"]),
                     "pair predicates must predeclare changed values and identical preserved obligations")

    shape_groups = defaultdict(list)
    known_shapes, known_pairings = set(), set()
    for i, record in enumerate(records):
        if record is not None:
            _, shape, primitives, _ = record
            shape_groups[shape].append(i)
            if i in known:
                known_shapes.add(shape)
                known_pairings.add(primitives)

    parent = list(range(len(records)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[root(i)] = root(j)

    owners, pairing_overlap, claimed_controls = {}, set(), set()
    qualification_index = _qualification_index(qualifications)
    for i, groups in keys.items():
        for key in groups:
            join(i, owners.setdefault(key, i))
        if i >= len(cases) or cases[i]["set"] != "withheld_composition":
            continue
        item = cases[i]
        _, shape, primitives, profile = records[i]
        _require(len(primitives) >= 2 and primitives <= qualification_index,
                 "withheld composition requires separately qualified functions")
        familiar = by_id.get(item["familiar"])
        _require(familiar in known and records[familiar] is not None and records[familiar][3] == profile
                 and cases[familiar]["expected"] == "construct",
                 "familiar control must be a constructible known case matched on complexity, functions and resource pressure")
        _require(familiar not in claimed_controls, "familiar controls must be matched one to one")
        claimed_controls.add(familiar)
        if item["novelty"] == "structure":
            for j in shape_groups[shape]:
                join(i, j)
        else:
            _require(shape in known_shapes, "pairing holdout must use a familiar connection pattern")
            if primitives in known_pairings:
                pairing_overlap.add(i)

    development_groups = {root(i) for i in known}
    private_groups = defaultdict(set)
    overlap_groups = {root(i) for i, item in enumerate(cases) if "overlap" in item}
    contaminated = {root(i) for i in pairing_overlap}
    for i, item in enumerate(cases):
        if i not in known:
            private_groups[root(i)].add(item["set"])
            if root(i) in development_groups:
                contaminated.add(root(i))
    _require(all(len(sets) == 1 for sets in private_groups.values()), "related cases cross private evaluation sets")
    _require(contaminated <= overlap_groups, "undocumented leakage across the development split")
    index = {
        item["id"]: {
            "case_sha256": _sha(item),
            "predicates_sha256": _sha([item["witness_inputs"], item.get("predicates", []),
                                       item["expected"], item.get("stop"), item.get("pair_predicates")]),
            "graph_sha256": full_graph.get(i),
            "structure_sha256": records[i][1] if records[i] else None,
            "stratum": _stratum(records[i][3]) if records[i] else None,
            "contaminated": i not in known and root(i) in contaminated,
        }
        for i, item in enumerate(cases)
    }
    if components is not None:
        # Cluster uncertainty on the same transitive relations as the split,
        # additionally grouping variants within each family. Never serialize roots.
        for i, item in enumerate(cases):
            key = ("family", _label(item["family"], "family"))
            join(i, owners.setdefault(key, i))
        components.update((item["id"], root(i)) for i, item in enumerate(cases))
    return index


def _payload(*, visibility, cases, settings, stopping_rules, references, qualifications, revisions):
    _require(visibility in ("public", "private"), "invalid manifest visibility")
    private = visibility == "private"
    if revisions is not None:
        _role_revisions(revisions, private=private)
    _require(_object(stopping_rules, "predeclared stopping rules"), "predeclare stopping rules")
    lanes = _array(_object(settings, "frozen settings").get("lanes"), "run lanes")
    _require(lanes and all(isinstance(lane, str) and lane.strip() for lane in lanes)
             and len(set(lanes)) == len(lanes), "predeclare distinct run lanes")
    _require(_array(cases, "cases"), "empty cohort")
    _array(references, "split references")
    case_index = _split(cases, references, qualifications, private=private)
    body = dict(schema_version=_VERSION, visibility=visibility, cases=cases, settings=settings,
                stopping_rules=stopping_rules, references=references, qualifications=qualifications,
                revisions=revisions, case_index=case_index,
                counts=dict(Counter(case["set"] for case in cases)))
    if revisions and "pilot" in stopping_rules:
        from .composition_decision import require_pilot

        require_pilot(body)
    return body


def _envelope(payload):
    return {**payload, "manifest_sha256": _sha(payload)}


def curate(spec, *, original_files=None):
    """Build an offline draft; originals are bound by digest and never embedded.

    ``original_files`` maps every fresh case ID to an explicit curator-held file
    outside git checkouts. Supply only already-sanitized reviewed inputs in spec.
    """
    spec = _object(spec, "curator spec")
    _require(set(spec) <= {"visibility", "cases", "settings", "stopping_rules", "references", "qualifications"},
             "unexpected curator spec field")
    _sha(spec)  # Validate JSON types before interpreting or copying the spec.
    visibility = spec.get("visibility", "private")
    cases = _clone(_array(spec.get("cases"), "cases"))
    original_files = {} if original_files is None else _object(original_files, "original custody map")
    fresh_ids = set()
    for case in cases:
        _object(case, "case")
        case.setdefault("set", "counterfactual" if "pair" in case else "known")
        _require("original_sha256" not in case, "original digests are derived by the curator")
        if case["set"] == "fresh_requests":
            _require(visibility == "private", "fresh custody cannot be public")
            case_id = _text(case.get("id"), "fresh case ID")
            _require(case_id in original_files, "fresh case is missing its original")
            # Check consent/sanitization before opening any original file.
            attestation = case.get("fresh")
            _require(isinstance(attestation, dict) and attestation.keys() == _FRESH_ATTESTATION.keys()
                     and all(attestation[key] is True for key in _FRESH_ATTESTATION),
                     "fresh original requires consent, sanitization and independent collection")
            with _private_path(original_files[case_id]).open("rb") as source:
                case["original_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
            fresh_ids.add(case_id)
    _require(fresh_ids == set(original_files), "unbound original custody file")
    return _envelope(_payload(visibility=visibility, cases=cases, settings=_clone(spec.get("settings")),
                             stopping_rules=_clone(spec.get("stopping_rules")),
                             references=_clone(spec.get("references", [])),
                             qualifications=_clone(spec.get("qualifications", [])), revisions=None))


def _verify(manifest, *, expected_sha256=None, frozen=True):
    manifest = _object(manifest, "cohort manifest")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    checksum = _sha(body)
    _require(manifest.get("manifest_sha256") == checksum
             and (expected_sha256 is None or expected_sha256 == checksum), "cohort integrity mismatch")
    fields = {"visibility", "cases", "settings", "stopping_rules", "references", "qualifications", "revisions"}
    _require(set(body) == fields | {"schema_version", "case_index", "counts"}
             and type(body["schema_version"]) is int and body["schema_version"] == _VERSION,
             "unsupported cohort manifest schema")
    _require((body["revisions"] is not None) == frozen, "incorrect cohort freeze state")
    _require(_payload(**{field: body[field] for field in fields}) == body, "inconsistent cohort split or index")
    return manifest


def freeze(draft, *, baseline_revision, candidate_revision):
    """Pin both revisions together; a frozen envelope is not an execution permit."""
    _verify(draft, frozen=False)
    body = _clone({key: value for key, value in draft.items() if key != "manifest_sha256"})
    body["revisions"] = {"baseline": baseline_revision, "candidate": candidate_revision}
    _role_revisions(body["revisions"], private=body["visibility"] == "private")
    if "pilot" in body["stopping_rules"]:
        from .composition_decision import require_pilot

        require_pilot(body)
    return _envelope(body)


def _decode(raw):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), "duplicate JSON field")
        return result

    return json.loads(raw, object_pairs_hook=unique)


def _read_json(path):
    return _decode(Path(path).read_bytes())


def load_public_manifest(path, *, expected_sha256):
    """Load only explicitly authorized public controls; never resolve sources."""
    _require(_digest(expected_sha256), "a separately pinned manifest SHA-256 is required")
    manifest = _object(_read_json(path), "cohort manifest")
    _require(manifest.get("visibility") == "public", "private cohorts are not available to the public runner")
    return _verify(manifest, expected_sha256=expected_sha256)


def _write_private(path, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _custody_path(manifest_path, digest, kind):
    return manifest_path.parent / f".composition-{digest}.{kind}"


@contextmanager
def _custody_lock(manifest_path):
    import fcntl

    path = manifest_path.parent / ".composition-custody.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb+"):
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def _check_prior_exposures(path, manifest):
    digest = manifest["manifest_sha256"]
    previous = set()
    for receipt in path.parent.glob(".composition-*.exposed.json"):
        name = receipt.name.removeprefix(".composition-").split(".", 1)[0]
        if _digest(name) and name != digest:
            previous.add(name)
    if not previous:
        return

    references = list(manifest["references"])
    prior_originals = set()
    for prior in sorted(previous):
        retired = _custody_path(path, prior, "retired.json")
        _require(retired.exists(), "retire previously exposed cohorts before opening a new cohort")
        record = _object(_read_json(retired), "retirement record")
        body = {key: value for key, value in record.items() if key != "retirement_sha256"}
        _require(record.get("retirement_sha256") == _sha(body) and record.get("set") == "known",
                 "invalid retirement custody")
        old = _verify(record.get("manifest"), expected_sha256=prior)
        references.extend(_regression_references(old))
        prior_originals.update(case["original_sha256"] for case in old["cases"] if "original_sha256" in case)

    cases = manifest["cases"]
    _require(not any(case.get("original_sha256") in prior_originals for case in cases),
             "a previously exposed original is not a fresh request")
    _require(_split(cases, references, manifest["qualifications"], private=True) == manifest["case_index"],
             "retired cases change the frozen split; replenish and re-freeze before exposure")


def open_private_manifest(path, *, expected_sha256, authorization_path, authorization_sha256,
                          role, source_revision):
    """Consume one authorized curator exposure for the specified revision role.

    An independently issued JSON permit must contain exactly schema_version=1,
    authorization='sealed-composition-pair', manifest_sha256, and both revisions.
    Its SHA-256 is the hash of the permit file's bytes and must be pinned out of
    band. Use only the authoritative custody directory. Both roles run in isolated
    worker environments, with no report released before the paired comparison.
    """
    _require(_digest(expected_sha256) and _digest(authorization_sha256) and role in _ROLES,
             "private exposure requires pinned manifest and permit and a revision role")
    path = _private_path(path)
    permit_path = _private_path(authorization_path)
    raw = permit_path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == authorization_sha256, "private permit integrity mismatch")
    permit = _object(_decode(raw), "private execution permit")
    _require(set(permit) == {"schema_version", "authorization", "manifest_sha256", "revisions"}
             and type(permit["schema_version"]) is int and permit["schema_version"] == _VERSION
             and permit["authorization"] == "sealed-composition-pair"
             and permit["manifest_sha256"] == expected_sha256, "invalid private execution permit")
    _role_revisions(permit["revisions"], private=True)
    _require(permit["revisions"][role] == source_revision, "private run revision is not authorized")
    with _custody_lock(path):
        _require(not _custody_path(path, expected_sha256, "retired.json").exists(), "cohort was retired")
        receipt_path = _custody_path(path, expected_sha256, f"{role}.exposed.json")
        _require(not receipt_path.exists(), "revision already exposed to this cohort")
        other = "candidate" if role == "baseline" else "baseline"
        manifest = _verify(_read_json(path), expected_sha256=expected_sha256)
        prior_permit = _exposure(path, manifest, other)
        _require(prior_permit in (None, authorization_sha256), "both exposures must use the same frozen permit")
        _require(manifest["visibility"] == "private" and manifest["revisions"] == permit["revisions"],
                 "private execution permit does not bind the frozen pair")
        _check_prior_exposures(path, manifest)
        _write_private(receipt_path, dict(manifest_sha256=expected_sha256, role=role,
                                          source_revision=source_revision,
                                          authorization_sha256=authorization_sha256))
    return manifest


def _exposure(path, manifest, role):
    digest = manifest["manifest_sha256"]
    receipt = _custody_path(path, digest, f"{role}.exposed.json")
    if not receipt.exists():
        return None
    value = _object(_read_json(receipt), "exposure receipt")
    _require(value.get("manifest_sha256") == digest and value.get("role") == role
             and value.get("source_revision") == manifest["revisions"][role]
             and _digest(value.get("authorization_sha256")), "invalid exposure receipt")
    return value["authorization_sha256"]


def _regression_references(manifest):
    return [
        {key: case[key] for key in ("ancestry", "groups", "structure") if key in case}
        for case in manifest["cases"]
    ]


def retire(path, *, expected_sha256):
    """Permanently retire an exposed private cohort to curator-only regression.

    The receipt keeps the frozen payload, including case history, unchanged and
    provides reusable structure-only reference rows for future split checks.
    Exposure to even one revision requires retiring the whole connected cohort.
    """
    _require(_digest(expected_sha256), "a separately pinned manifest SHA-256 is required")
    path = _private_path(path)
    with _custody_lock(path):
        manifest = _verify(_read_json(path), expected_sha256=expected_sha256)
        _require(manifest["visibility"] == "private", "only private cohorts require retirement")
        exposed = [role for role in _ROLES if _exposure(path, manifest, role)]
        _require(exposed, "cannot retire a cohort without a recorded exposure")
        references = [*manifest["references"], *_regression_references(manifest)]
        record = dict(schema_version=_VERSION, visibility="private", set="known", exposed_roles=exposed,
                      manifest=manifest, references=references)
        record["retirement_sha256"] = _sha(record)
        _write_private(_custody_path(path, expected_sha256, "retired.json"), record)
    return record


def _index_report(manifest, report, role):
    report = _object(report, "revision report")
    _require(report.get("manifest_sha256") == manifest["manifest_sha256"]
             and report.get("settings") == manifest["settings"]
             and report.get("source_revision") == manifest["revisions"][role],
             "report does not bind the frozen manifest, settings and revision role")
    cases = {case["id"]: case for case in manifest["cases"]}
    expected = {(key, lane) for key in cases for lane in manifest["settings"]["lanes"]}
    rows = {}
    for row in _array(report.get("cases"), "report rows"):
        row = _object(row, "report row")
        key = (_text(row.get("id"), "report case ID"), _text(row.get("lane"), "report lane"))
        _require(key in expected and key not in rows, "unexpected or repeated report case/lane")
        _require(row.get("family") == cases[key[0]]["family"] and type(row.get("passed")) is bool
                 and type(row.get("verified")) is bool and isinstance(row.get("witness"), dict)
                 and isinstance(row.get("outcome"), str), "invalid report case evidence")
        _require(not row["verified"] or (row["outcome"] == "construct" and _digest(row.get("graph_sha256"))),
                 "verified construction requires an actual construction and graph digest")
        case = cases[key[0]]
        if row["passed"] or row["verified"]:
            _require(predicates_pass(case, row["witness"]), "failed witness predicates counted as a pass")
        if row["passed"]:
            outcome = row["outcome"]
            if outcome == "construct":
                _require(row["verified"] and case["expected"] in {"construct", "construct_or_stop"},
                         "incorrect construction counted as a pass")
            else:
                reason = row.get("reason")
                _require(isinstance(reason, str) and case.get("stop") and case["stop"] in reason
                         and (outcome == case["expected"] and outcome != "construct_or_stop"
                              or case["expected"] == "construct_or_stop" and outcome in _REQUIRED_STOPS),
                         "incorrect stop counted as a pass")
        rows[key] = row
    _require(rows.keys() == expected, "report is missing case/lane evidence")
    return rows


def _transition(before, after):
    return ("both" if before else "gain") if after else ("loss" if before else "neither")


def _scores():
    return dict(cases=0, baseline_passed=0, candidate_passed=0, both=0, gain=0, loss=0, neither=0,
                baseline_verified=0, candidate_verified=0, baseline_invalid_acceptance=0,
                candidate_invalid_acceptance=0, baseline_unverified_wiring=0, candidate_unverified_wiring=0,
                required_stops=0, baseline_correct_stops=0, candidate_correct_stops=0,
                baseline_false_stops=0, candidate_false_stops=0)


def _count(bucket, case, before, after, *, construction_lane):
    bucket["cases"] += 1
    bucket[_transition(before["passed"], after["passed"])] += 1
    required_stop = case["expected"] in _REQUIRED_STOPS
    bucket["required_stops"] += required_stop
    for role, row in zip(_ROLES, (before, after), strict=True):
        bucket[f"{role}_passed"] += row["passed"]
        bucket[f"{role}_verified"] += row["verified"]
        constructed = row["verified"] or row["outcome"] == "construct"
        bucket[f"{role}_unverified_wiring"] += (
            not construction_lane and row["outcome"] == "unverified" and row.get("boundary") == "witness"
        )
        bucket[f"{role}_invalid_acceptance"] += constructed and (required_stop or not row["verified"])
        bucket[f"{role}_correct_stops"] += required_stop and row["passed"] and not constructed
        bucket[f"{role}_false_stops"] += case["expected"] == "construct" and row["outcome"] in _REQUIRED_STOPS


def _check_pair_facts(member, row):
    return row["passed"] and row["verified"] and row["outcome"] == "construct" and all(
        _facts_match(assertions, row["witness"]) for assertions in _pair_predicates(member).values()
    )


def score_pairs(cases, rows):
    """Score published and custom curator pairs in one lane using one policy."""
    from .composition_controls import pair_scores

    custom = defaultdict(list)
    builtin = []
    for case in cases:
        if "pair_predicates" in case:
            custom[case["pair"]].append(case)
        elif "pair" in case:
            builtin.append(case)
    results = pair_scores(builtin, rows)
    if not custom:
        return results

    observed = defaultdict(list)
    for row in rows:
        observed[row["id"]].append(row)
    for pair, members in custom.items():
        passed = len(members) == 2 and all(
            len(observed[case["id"]]) == 1 and _check_pair_facts(case, observed[case["id"]][0])
            for case in members
        )
        reason = ("both constructions prove changed and preserved facts" if passed
                  else "one or more frozen pair facts are unproved")
        results.append(dict(pair=pair, passed=passed, reason=reason))
    return results


def _pair_totals(cases, baseline, candidate):
    before = score_pairs(cases, list(baseline.values()))
    after = score_pairs(cases, list(candidate.values()))
    return dict(Counter(_transition(a["passed"], b["passed"]) for a, b in zip(before, after, strict=True)))


def _summarize_lane(manifest, lane, baseline, candidate):
    cases = manifest["cases"]
    index = manifest["case_index"]
    sets = defaultdict(_scores)
    novelty = defaultdict(lambda: {"all": _scores(), "feasible": _scores()})
    matches = defaultdict(lambda: {"withheld": _scores(), "familiar": _scores()})
    families = defaultdict(_scores)
    private = manifest["visibility"] == "private"
    construction = lane == "construction"
    contaminated = 0
    pairs, eligible_pairs = [], []
    for case in cases:
        case_id = case["id"]
        before, after = baseline[case_id], candidate[case_id]
        _count(sets[case["set"]], case, before, after, construction_lane=construction)
        if case["set"] == "counterfactual":
            pairs.append(case)
        if index[case_id]["contaminated"]:
            contaminated += 1
        elif case["set"] == "counterfactual":
            eligible_pairs.append(case)
        elif case["set"] == "withheld_composition":
            group = novelty[case["novelty"]]
            _count(group["all"], case, before, after, construction_lane=construction)
            if case["feasibility"] == "feasible":
                _count(group["feasible"], case, before, after, construction_lane=construction)
                match = matches[f"{case['novelty']}:{index[case_id]['stratum']}"]
                _count(match["withheld"], case, before, after, construction_lane=construction)
                familiar = case["familiar"]
                _count(match["familiar"], case, baseline[familiar], candidate[familiar],
                       construction_lane=construction)
                if private:
                    _count(families[case["family"]], case, before, after, construction_lane=construction)
        if not private:
            _count(families[case["family"]], case, before, after, construction_lane=construction)
    report = dict(sets=dict(sets), novelty=dict(novelty),
                  counterfactual_pairs=_pair_totals(pairs, baseline, candidate),
                  familiar_matches=dict(matches), contaminated_cases=contaminated)
    if private:
        if len(eligible_pairs) != len(pairs):
            report["counterfactual_uncontaminated_pairs"] = _pair_totals(eligible_pairs, baseline, candidate)
        report["family_transfer"] = dict(Counter(
            "net_gain" if s["gain"] > s["loss"] else "net_loss" if s["loss"] > s["gain"] else "no_net_change"
            for s in families.values()
        ))
    else:
        report.update(lane=lane, families=dict(families))
    return report


def compare(manifest, baseline_report, candidate_report):
    """Return counts-only paired evidence, separately in each frozen lane."""
    _verify(manifest)
    before = _index_report(manifest, baseline_report, "baseline")
    after = _index_report(manifest, candidate_report, "candidate")
    ids = [case["id"] for case in manifest["cases"]]
    return {"lanes": [
        _summarize_lane(manifest, lane, {key: before[key, lane] for key in ids}, {key: after[key, lane] for key in ids})
        for lane in manifest["settings"]["lanes"]
    ]}


def _cli_manifest(path, *, public, expected_sha256=None, frozen=True):
    path = Path(path) if public else _private_path(path)
    manifest = _object(_read_json(path), "cohort manifest")
    _require(manifest.get("visibility") == ("public" if public else "private"),
             "manifest visibility does not match command")
    return _verify(manifest, expected_sha256=expected_sha256, frozen=frozen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    curate_parser = commands.add_parser("curate", help="create an offline draft")
    curate_parser.add_argument("spec", type=Path)
    curate_parser.add_argument("output", type=Path)
    curate_parser.add_argument("--original-map", type=Path)
    freeze_parser = commands.add_parser("freeze", help="pin baseline and candidate revisions")
    freeze_parser.add_argument("manifest", type=Path)
    freeze_parser.add_argument("output", type=Path)
    freeze_parser.add_argument("--baseline-revision", required=True)
    freeze_parser.add_argument("--candidate-revision", required=True)
    compare_parser = commands.add_parser("compare", help="compare frozen offline reports without private details")
    decision_parser = commands.add_parser("decision", help="score paired evidence against Phase E gates")
    for command in (compare_parser, decision_parser):
        command.add_argument("manifest", type=Path)
        command.add_argument("baseline_report", type=Path)
        command.add_argument("candidate_report", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--expected-sha256", required=True)
    retire_parser = commands.add_parser("retire", help="record curator-only retirement in the custody directory")
    retire_parser.add_argument("manifest", type=Path)
    retire_parser.add_argument("--expected-sha256", required=True)
    for command in (curate_parser, freeze_parser, compare_parser, decision_parser):
        command.add_argument("--public", action="store_true", help="explicitly select public controls")
    args = parser.parse_args(argv)
    try:
        if args.command == "retire":
            retire(args.manifest, expected_sha256=args.expected_sha256)
            return 0
        output = args.output if args.public else _private_path(args.output)
        if args.command == "curate":
            spec = _object(_read_json(args.spec if args.public else _private_path(args.spec)), "curator spec")
            visibility = "public" if args.public else "private"
            _require(spec.get("visibility", visibility) == visibility, "spec visibility does not match command")
            _require(not args.public or args.original_map is None, "original custody is never public")
            originals = None if args.original_map is None else _read_json(_private_path(args.original_map))
            result = curate({**spec, "visibility": visibility}, original_files=originals)
        elif args.command == "freeze":
            draft = _cli_manifest(args.manifest, public=args.public, frozen=False)
            result = freeze(draft, baseline_revision=args.baseline_revision, candidate_revision=args.candidate_revision)
        else:
            _require(_digest(args.expected_sha256), "a separately pinned manifest SHA-256 is required")
            manifest = _cli_manifest(args.manifest, public=args.public, expected_sha256=args.expected_sha256)
            if not args.public:
                path = _private_path(args.manifest)
                before, after = (_exposure(path, manifest, role) for role in _ROLES)
                _require(before and before == after, "private comparison requires both authorized exposures")
            paths = (args.baseline_report, args.candidate_report)
            from .composition_decision import decision

            score = decision if args.command == "decision" else compare
            result = score(manifest, *(_read_json(path if args.public else _private_path(path)) for path in paths))
        _write_private(output, result)
    except (OSError, ValueError, TypeError, KeyError):
        # Parser errors for private input can contain filenames, brief text or
        # arbitrary JSON keys. Do not send exceptions to the shared terminal.
        parser.exit(2, "composition cohorts: input, custody or integrity check failed\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
