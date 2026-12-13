"""Compare two private, already owner-bound attempt receipts. Reads only these files.

Usage: python -B reuse_evidence.py EARLIER.json REPLAY.json

Both documents are JSON objects with the same positive integer `slot` and
`brief_sha256`, and distinct `run_id` (nonempty string) and `project_id` (positive
integer). Every digest is a 64-character lowercase SHA-256 hex string.

Optional `circuit` on both documents:
  {"identity": digest, "fingerprint": digest, "reviewed": bool,
   "eligible": bool, "source": "constructed" | "provider"}
  Derive identity from the exact reviewed inputs, port roles, spec and limits,
  not the brief hash. Fingerprint the actual committed electrical/recipe graph,
  not board bytes, refdes or a release SHA. `reviewed: true` requires independent
  exact-contract qualification or complete reviewed construction; `eligible:
  true` means that earlier qualification is applicable at replay time.
  Source describes who owned that electrical graph, not whether a provider ran
  elsewhere in the design. Provider reauthoring of an eligible reviewed scope
  is a miss even if it produces the same graph. Deterministic expansion of a
  stable reviewed graph is electrical reuse, not a warm layout installation.

Optional `leaves` (array) differs by document:
  EARLIER: [{"identity": digest, "content_hash": digest}, ...]
  Only list independently checked candidates from that bound attempt (verify
  the publication's contract, payload hash and native DRC in qualification.json).
  REPLAY: [{"instance": string, "identity": digest, "content_hash": digest,
            "eligible": bool, "status": string, "local_solve_performed": bool,
            "installed_verified": bool, "parent_preserved": bool}, ...]
  Supply one row per observed instance, including misses. Bind the checked leaf
  request and exact solver round's decision to the candidate considered at
  lookup, not to a replacement published after a local solve. Verify the native
  remap and the final board-bound qualified_block_preservation for that instance.
  `eligible: true` requires proof at lookup. False install/preservation flags
  mean a witnessed failure; use null when evidence was not reached or verified.

Omitted/null scopes and omitted/null evidence fields mean unknown (except the
identity fields of each attempt, earlier leaf candidate pair and replay instance
key are required). Exact eligibility and outcomes are evaluated per instance;
explicitly ineligible rows do not vote. A definite miss takes precedence over
unresolved rows; true requires no unresolved candidate rows. The JSON output
contains tri-state checks `reuse:reviewed_circuit` and `reuse:qualified_leaf`,
with redacted `details`. Invalid receipts exit nonzero with a diagnostic and no
verdict. In the pure API, compare_reuse raises ValueError on such receipts.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


_CIRCUIT = "reuse:reviewed_circuit"
_LEAF = "reuse:qualified_leaf"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_NATIVE_FAILURES = frozenset({
    "miss", "qualified_failed", "qualification_failed", "local_solve_failed",
    "rejected", "rejected_instance",
})


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


def _digest(value, field):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _flags(data, field, *keys):
    for key in keys:
        value = data.get(key)
        if value is not None and type(value) is not bool:
            raise ValueError(f"{field}.{key} must be true, false or null")


def _attempt(doc, side):
    _object(doc, side)
    for key in ("slot", "project_id"):
        value = doc.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{side}.{key} must be a positive integer")
    _digest(doc.get("brief_sha256"), f"{side}.brief_sha256")
    _text(doc.get("run_id"), f"{side}.run_id")


def _circuit(doc, side):
    circuit = doc.get("circuit")
    if circuit is None:
        return {}
    field = f"{side}.circuit"
    _object(circuit, field)
    for key in ("identity", "fingerprint"):
        value = circuit.get(key)
        if value is not None:
            _digest(value, f"{field}.{key}")
    _flags(circuit, field, "reviewed", "eligible")
    if circuit.get("source") not in (None, "constructed", "provider"):
        raise ValueError(f"{field}.source must be constructed, provider or null")
    return circuit


def _compare_circuit(earlier, replay):
    earlier_id, replay_id = earlier.get("identity"), replay.get("identity")
    before, after = earlier.get("fingerprint"), replay.get("fingerprint")
    if earlier.get("reviewed") is not True or earlier_id is None or replay_id is None:
        return None, "missing_reviewed_contract"
    if earlier_id != replay_id:
        return None, "contract_changed"
    if replay.get("eligible") is not True:
        return None, "eligibility_unproved"
    if before is None or after is None:
        return None, "fingerprint_unproved"
    if before != after:
        return False, "graph_changed"
    if replay.get("source") == "provider":
        return False, "reviewed_circuit_reauthored"
    if replay.get("source") == "constructed":
        return True, "graph_stable"
    return None, "reuse_path_unproved"


def _leaf_rows(doc, side):
    leaves = doc.get("leaves")
    if leaves is None:
        return
    if not isinstance(leaves, list):
        raise ValueError(f"{side}.leaves must be an array or null")
    for i, leaf in enumerate(leaves):
        field = f"{side}.leaves[{i}]"
        yield _object(leaf, field), field


def _candidate(leaf, field, *, required):
    identity, content_hash = leaf.get("identity"), leaf.get("content_hash")
    if required or identity is not None:
        _digest(identity, f"{field}.identity")
    if required or content_hash is not None:
        _digest(content_hash, f"{field}.content_hash")
    return identity, content_hash


def _leaf_outcome(leaf, *, exact):
    eligible = leaf.get("eligible")
    if eligible is False:
        return None, "ineligible"
    if not exact:
        return None, "no_exact_earlier_candidate"
    if eligible is not True:
        return None, "eligibility_unproved"
    status = leaf.get("status")
    solved = leaf.get("local_solve_performed")
    installed, preserved = leaf.get("installed_verified"), leaf.get("parent_preserved")
    if solved is True:
        return False, "local_solve"
    if status in _NATIVE_FAILURES:
        return False, "lookup_or_install_failed"
    if installed is False:
        return False, "install_rejected"
    if preserved is False:
        return False, "parent_not_preserved"
    if status == "reused" and solved is False and installed is True and preserved is True:
        return True, "verified"
    return None, "install_or_preservation_unproved"


def _compare_leaves(earlier, replay):
    candidates = {_candidate(leaf, field, required=True) for leaf, field in _leaf_rows(earlier, "earlier")}
    instances, counts = set(), Counter()
    missed = verified = unresolved = 0
    for leaf, field in _leaf_rows(replay, "replay"):
        instance = leaf.get("instance")
        _text(instance, f"{field}.instance")
        if instance in instances:
            raise ValueError(f"{field}.instance duplicates a replay instance")
        instances.add(instance)
        candidate = _candidate(leaf, field, required=False)
        _flags(leaf, field, "eligible", "local_solve_performed", "installed_verified", "parent_preserved")
        if leaf.get("status") is not None:
            _text(leaf["status"], f"{field}.status")
        seen, reason = _leaf_outcome(leaf, exact=candidate in candidates)
        counts[reason] += 1
        if seen is False:
            missed += 1
        elif seen is True:
            verified += 1
        elif reason != "ineligible":
            unresolved += 1

    if missed:
        value, reason = False, "eligible_install_missed"
    elif verified and not unresolved:
        value, reason = True, "eligible_installs_verified"
    elif verified or counts["eligibility_unproved"] or counts["install_or_preservation_unproved"]:
        value, reason = None, "unresolved_instances"
    else:
        value, reason = None, "no_exact_eligible_candidate"
    return value, {"reason": reason, "earlier_candidates": len(candidates), "instance_outcomes": dict(counts)}


def compare_reuse(earlier, replay):
    """Return redacted circuit and native-leaf checks without mutating the inputs."""
    _attempt(earlier, "earlier")
    _attempt(replay, "replay")
    for key in ("slot", "brief_sha256"):
        if earlier[key] != replay[key]:
            raise ValueError(f"earlier and replay {key} must match")
    for key in ("run_id", "project_id"):
        if earlier[key] == replay[key]:
            raise ValueError(f"earlier and replay {key} must be distinct")
    prior_circuit = _circuit(earlier, "earlier")
    replay_circuit = _circuit(replay, "replay")
    circuit, circuit_reason = _compare_circuit(prior_circuit, replay_circuit)
    leaf, leaf_details = _compare_leaves(earlier, replay)
    return {
        "checks": {_CIRCUIT: circuit, _LEAF: leaf},
        "details": {
            _CIRCUIT: {"reason": circuit_reason, "replay_source": replay_circuit.get("source")},
            _LEAF: leaf_details,
        },
    }


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("duplicate JSON object key")
        data[key] = value
    return data


def _invalid_constant(_):
    raise ValueError("non-JSON numeric constant")


def _read_receipt(path, side):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
    except OSError as exc:
        raise ValueError(f"cannot read {side} receipt: {exc.strerror}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{side} receipt: invalid JSON at line {exc.lineno}, column {exc.colno}") from exc
    except UnicodeError as exc:
        raise ValueError(f"{side} receipt is not valid UTF-8") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{side} receipt: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("earlier", type=Path, help="private earlier attempt-evidence JSON")
    parser.add_argument("replay", type=Path, help="private replay attempt-evidence JSON")
    args = parser.parse_args(argv)
    try:
        result = compare_reuse(_read_receipt(args.earlier, "earlier"), _read_receipt(args.replay, "replay"))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
