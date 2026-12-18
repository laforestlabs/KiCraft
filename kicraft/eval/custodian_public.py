"""Executable public capacity-check diagnostic for the evaluator protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from .custodian import Custody, Denied, REVISIONS, ROLES, canonical, digest
from .electrical_offline import isolate


_REVISION = {"baseline": canonical({"accounting": "largest"}), "candidate": canonical({"accounting": "sum"})}
_POLICY = {
    "scope": "Public integer load fixtures; no device or PCB claims.",
    "provenance": "Inputs and both executable rule declarations live in this public source module.",
    "qualification": "Not applicable: dimensionless loads and capacities only.",
    "scoring": "Exact canonical artifact bytes; missing, wrong and failed artifacts cannot pass.",
    "exclusions": [],
    "matched_controls": "Both revisions receive the same three inputs under the same frozen bounds.",
}
_WORKER = "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1), run_name='__main__')"


def public_plan():
    cases = {}
    for name, loads, capacity, bound, expected in (
        ("parallel", [4, 4], 7, 4, {"outcome": "stop", "reason": "over_capacity"}),
        ("idle", [], 4, 6, {"outcome": "construct", "remaining": 4}),
        ("single", [3], 8, 4, {"outcome": "construct", "remaining": 5}),
    ):
        cases[name] = {"lane": "reviewed_transfer", "family": "load-check", "input": {"loads": loads, "capacity": capacity},
                       "bound": bound, "expected_artifact": digest(canonical(expected))}
    # Pin the interpreter/checker policy as well as the two immutable rule declarations.
    checkout = Path(__file__).resolve().parent
    policy = digest(canonical({name: digest((checkout / name).read_bytes()) for name in (
        "custodian.py", "custodian_public.py", "electrical_offline.py")}))
    return {"mode": "public-diagnostic", "policy": policy,
            "reviews": {name: digest(canonical(value)) for name, value in _POLICY.items()},
            "revisions": {slot: digest(content) for slot, content in _REVISION.items()},
            "spend_limit": 16, "max_attempts": 2, "timeout_s": 3, "cases": cases}


def _worker():
    isolate()
    request = json.load(sys.stdin)
    capacity = request["input"]["capacity"]
    loads = request["input"]["loads"]
    method = request["revision"]["accounting"]
    if method == "largest":
        demand = max(loads)
    elif method == "sum":
        demand = sum(loads)
    else:
        raise ValueError("unknown public revision rule")
    artifact = ({"outcome": "stop", "reason": "over_capacity"} if demand > capacity
                else {"outcome": "construct", "remaining": capacity - demand})
    sys.stdout.buffer.write(canonical(artifact))


def _evidence(payload):
    # Child gets exactly the fixed evaluator and public input/revision over stdin,
    # no gateway creds, database path, other inputs or expected artifacts.
    request = canonical({"input": payload["input"], "revision": json.loads(payload["revision"])})
    with tempfile.TemporaryDirectory(prefix="custodian-public-worker-") as root:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _WORKER, str(Path(__file__).resolve().parents[2]),
                 "kicraft.eval.custodian_public", "--worker"],
                input=request, capture_output=True, cwd=root, close_fds=True, timeout=payload["timeout_s"],
                env={"HOME": root, "LANG": "C.UTF-8", "KICRAFT_LLM_MODE": "offline"},
            )
        except subprocess.TimeoutExpired as exc:
            return {"failure": "timeout", "diagnostic": exc.stderr[-16_384:] if exc.stderr else None}
    if result.returncode:
        return {"failure": "worker_error", "diagnostic": result.stderr[-16_384:] or str(result.returncode).encode()}
    return {"artifact": result.stdout}


def dry_run(root):
    """Exercise role, spend and release gates with local artifacts and diagnostic units only."""
    root = Path(root)
    root.mkdir(mode=0o700)
    tokens = {role: secrets.token_hex(32) for role in ROLES}
    curator, reviewer, runner, judge, release, submitter, gateway = (tokens[role] for role in ROLES)
    plan = public_plan()
    ledger = Custody.initialize(root / "ledger.sqlite", plan, pin=digest(canonical(plan)),
                                token_hashes={role: digest(token.encode()) for role, token in tokens.items()},
                                curator_token=curator)
    denials = []

    def denied(label, operation, reason, *args, **kwargs):
        try:
            operation(*args, **kwargs)
        except Denied as exc:
            if reason not in str(exc):
                raise
            denials.append(label)
        else:
            raise RuntimeError(f"expected denial: {label}")

    denied("wrong_revision", ledger.submit, "unfrozen revision", submitter, "baseline", _REVISION["candidate"])
    for slot, content in _REVISION.items():
        ledger.submit(submitter, slot, content)
    denied("submit_only", ledger.review_packet, "credential denied", submitter)
    denied("unreviewed_exposure", ledger.expose, "blinded approval", runner, "baseline")
    packet = ledger.review_packet(reviewer)
    # Check public feasibility independently of the revision rules and observed artifacts.
    for case in packet["cases"].values():
        capacity, loads = case["input"]["capacity"], case["input"]["loads"]
        if type(capacity) is not int or capacity <= 0 or any(type(load) is not int or load <= 0 for load in loads):
            raise ValueError("invalid public feasibility inputs")
    ledger.approve_feasibility(reviewer, packet_sha=digest(canonical(packet)))
    receipts = {slot: ledger.expose(runner, slot) for slot in REVISIONS}
    before, after = (receipts[slot] for slot in REVISIONS)
    denied("duplicate_exposure", ledger.expose, "already exposed", runner, "baseline")
    denied("undeclared_operation", ledger.reserve, "undeclared operation", gateway, before, "extra", ordinal=1)
    denied("dispatch_without_reservation", ledger.dispatch, "not reserved", gateway, before, "idle", ordinal=1)

    def reserve(receipt, case, ordinal=1):
        if not ledger.reserve(gateway, receipt, case, ordinal=ordinal):
            raise RuntimeError("unexpected budget denial")

    def settle(receipt, case, ordinal=1):
        # Local accounting receipt; no external provider and no real charge.
        charge_receipt = digest(canonical(["public-unit", receipt, case, ordinal]))
        ledger.settle(gateway, receipt, case, ordinal=ordinal, billed=1, charge_receipt=charge_receipt)

    def execute(receipt, case, ordinal=1, *, settle_now=True):
        payload = ledger.dispatch(gateway, receipt, case, ordinal=ordinal)
        evidence = _evidence(payload)
        ledger.finish_attempt(runner, receipt, case, ordinal=ordinal, **evidence)
        if settle_now:
            settle(receipt, case, ordinal)

    reserve(before, "idle")
    execute(before, "idle", settle_now=False)
    ledger.unresolved(gateway, before, "idle", ordinal=1)
    denied("no_void_after_dispatch", ledger.void, "cannot be voided", gateway, before, "idle", ordinal=1)
    reserve(before, "parallel")
    reserve(after, "parallel")
    if ledger.reserve(gateway, before, "idle", ordinal=2):
        raise RuntimeError("retry over the cumulative cap was admitted")
    denials.append("over_cap_retry_with_unresolved_charge")
    execute(before, "parallel")
    execute(after, "parallel")
    reserve(before, "idle", 2)  # First charge is still held; there is now room for both.
    execute(before, "idle", 2)
    for receipt, case in ((after, "idle"), (before, "single"), (after, "single")):
        reserve(receipt, case)
        execute(receipt, case)
    denied("dispatch_replay", ledger.dispatch, "dispatch denied", gateway, after, "idle", ordinal=1)

    ledger.close_run(runner, before, stops={})
    ledger.retire(curator)
    denied("premature_release", ledger.release, "both runs", release)
    denied("retired_dispatch", ledger.reserve, "cohort was retired", gateway, after, "idle", ordinal=2)
    ledger.close_run(runner, after, stops={})
    for receipt, case in ((before, "parallel"), (before, "idle"), (before, "single"), (after, "parallel"), (after, "single")):
        ledger.adjudicate(judge, receipt, case)
    denied("unaudited_release", ledger.release, "denominator audit", release)
    denied("runner_cannot_judge", ledger.adjudicate, "credential denied", runner, after, "idle")
    ledger.adjudicate(judge, after, "idle")
    denied("unreconciled_release", ledger.release, "unresolved charges", release)
    settle(before, "idle")
    denied("submitter_cannot_release", ledger.release, "credential denied", submitter)
    return {"release": ledger.release(release), "verified_denials": denials, "external_calls": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_root", nargs="?", type=Path, help="new directory for the public diagnostic ledger")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker()
    elif args.new_root is None:
        parser.error("a new diagnostic directory is required")
    else:
        print(json.dumps(dry_run(args.new_root), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
