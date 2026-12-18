from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sqlite3
from threading import Barrier

import pytest

from kicraft.eval.custodian import Custody, Denied, REVISIONS, ROLES, canonical, digest
from kicraft.eval.custodian_public import dry_run, public_plan


_CONTENT = {"baseline": b"revision one", "candidate": b"revision two"}
_ARTIFACT = b'{"valid":true}'
_TOKENS = {role: hashlib.sha256(role.encode()).hexdigest() for role in ROLES}
_HASHES = {role: digest(token.encode()) for role, token in _TOKENS.items()}


def _plan(*, cap=12):
    plan = public_plan()
    plan.update(revisions={slot: digest(raw) for slot, raw in _CONTENT.items()}, spend_limit=cap)
    plan["cases"]["parallel"]["expected_artifact"] = digest(_ARTIFACT)
    return plan


def _init(path, plan):
    return Custody.initialize(path, plan, pin=digest(canonical(plan)), token_hashes=_HASHES,
                              curator_token=_TOKENS["curator"])


def _call(ledger, role, command, *args, **kwargs):
    return getattr(ledger, command)(_TOKENS[role], *args, **kwargs)


def _prepare(ledger):
    for slot, content in _CONTENT.items():
        _call(ledger, "submitter", "submit", slot, content)
    packet = _call(ledger, "reviewer", "review_packet")
    _call(ledger, "reviewer", "approve_feasibility", packet_sha=digest(canonical(packet)))
    return [_call(ledger, "runner", "expose", slot) for slot in REVISIONS]


def _settle(ledger, receipt, case, *, ordinal=1, billed=1, evidence=None):
    _call(ledger, "gateway", "settle", receipt, case, ordinal=ordinal, billed=billed,
          charge_receipt=evidence or digest(canonical([receipt, case, ordinal])))


def test_public_dry_run_keeps_real_worker_errors_mismatches_and_all_cases(tmp_path):
    root = tmp_path / "public"
    report = dry_run(root)
    release = report["release"]
    assert release["lanes"]["reviewed_transfer"] == {
        "cases_per_revision": 3,
        "outcomes": {"baseline": {"pass": 1, "artifact_mismatch": 1, "worker_error": 1}, "candidate": {"pass": 3}},
        "paired": {"both": 1, "gain": 2},
        "attempt_outcomes": {"baseline": {"artifact": 2, "worker_error": 2}, "candidate": {"artifact": 3}},
        "budget_denials": {"baseline": 1, "candidate": 0},
    }
    assert release["budget"] == {"limit": 16, "booked": 7}
    with sqlite3.connect(root / "ledger.sqlite") as db:
        failures = db.execute("SELECT diagnostic FROM attempt WHERE outcome='worker_error'").fetchall()
        assert len(failures) == 2 and all(b"ValueError: max()" in row[0] and b"empty" in row[0] for row in failures)
        with pytest.raises(sqlite3.IntegrityError, match="append only"):
            db.execute("DELETE FROM exposure")
    assert "ValueError: max()" not in json.dumps(release)
    assert {"over_cap_retry_with_unresolved_charge", "premature_release", "unreconciled_release", "unaudited_release"} <= set(
        report["verified_denials"])


def test_concurrent_worst_case_reservations_and_retry_share_the_durable_cap(tmp_path):
    path = tmp_path / "ledger.sqlite"
    ledger = _init(path, _plan(cap=11))
    before, after = _prepare(ledger)
    barrier = Barrier(2)

    def reserve(receipt):
        worker_gateway = Custody(path)
        barrier.wait(timeout=2)
        return _call(worker_gateway, "gateway", "reserve", receipt, "idle", ordinal=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        admissions = list(pool.map(reserve, (before, after)))
    assert sorted(admissions) == [False, True]  # Both cost six; neither can spend the other's headroom.
    accepted, blocked = (before, after) if admissions[0] else (after, before)
    barrier = Barrier(2)

    def dispatch(_):
        barrier.wait(timeout=2)
        try:
            _call(Custody(path), "gateway", "dispatch", accepted, "idle", ordinal=1)
        except Denied as exc:
            assert str(exc) == "dispatch denied"
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(dispatch, range(2))) == [False, True]
    _call(ledger, "runner", "finish_attempt", accepted, "idle", ordinal=1, failure="timeout")
    _call(Custody(path), "gateway", "unresolved", accepted, "idle", ordinal=1)
    assert not _call(Custody(path), "gateway", "reserve", accepted, "idle", ordinal=2)
    assert not _call(Custody(path), "gateway", "reserve", blocked, "idle", ordinal=1)
    _settle(ledger, accepted, "idle", billed=5)
    assert _call(Custody(path), "gateway", "reserve", accepted, "idle", ordinal=2)  # Exactly 11.
    assert not _call(ledger, "gateway", "reserve", blocked, "parallel", ordinal=1)
    _call(ledger, "gateway", "void", accepted, "idle", ordinal=2)
    assert _call(ledger, "gateway", "reserve", blocked, "idle", ordinal=1)
    with pytest.raises(FileExistsError):
        _init(path, _plan())


def test_charge_receipt_uniqueness_and_bound_breach_blocks_pending_dispatch(tmp_path):
    ledger = _init(tmp_path / "ledger", _plan(cap=16))
    before, after = _prepare(ledger)
    for receipt, case in ((before, "parallel"), (after, "parallel"), (after, "single")):
        assert _call(ledger, "gateway", "reserve", receipt, case, ordinal=1)
    for receipt in (before, after):
        _call(ledger, "gateway", "dispatch", receipt, "parallel", ordinal=1)
    reused = digest(b"definitive receipt")
    _settle(ledger, before, "parallel", billed=0, evidence=reused)
    with pytest.raises(Denied, match="receipt already used"):
        _settle(ledger, after, "parallel", evidence=reused)
    _settle(ledger, after, "parallel", billed=5)
    with pytest.raises(Denied, match="charge bound breach"):
        _call(ledger, "gateway", "reserve", before, "single", ordinal=1)
    with pytest.raises(Denied, match="dispatch denied"):
        _call(ledger, "gateway", "dispatch", after, "single", ordinal=1)
    _call(ledger, "gateway", "void", after, "single", ordinal=1)
    for receipt in (before, after):
        _call(ledger, "runner", "finish_attempt", receipt, "parallel", ordinal=1, artifact=_ARTIFACT)
        _call(ledger, "runner", "close_run", receipt, stops={"idle": "not_run", **(
            {"single": "not_run"} if receipt == before else {})})
        for case in ("parallel", "idle", "single"):
            _call(ledger, "judge", "adjudicate", receipt, case)
    _call(ledger, "curator", "retire")
    with pytest.raises(Denied, match="charge bound breach blocks release"):
        _call(ledger, "release", "release")


def test_audit_cannot_drop_cases_or_fabricate_budget_stops_and_keeps_lanes_separate(tmp_path):
    plan = _plan(cap=6)
    plan["cases"]["idle"]["lane"] = "raw_fulfilment"
    ledger = _init(tmp_path / "ledger", plan)
    before, after = _prepare(ledger)
    assert _call(ledger, "gateway", "reserve", before, "parallel", ordinal=1)
    _call(ledger, "gateway", "dispatch", before, "parallel", ordinal=1)
    assert not _call(ledger, "gateway", "reserve", after, "idle", ordinal=1)
    with pytest.raises(Denied, match="unsubstantiated stop"):
        _call(ledger, "runner", "close_run", after, stops={case: "not_run" for case in plan["cases"]})
    with pytest.raises(Denied, match="unsubstantiated stop"):
        _call(ledger, "runner", "close_run", after, stops={"idle": "budget_denied", "parallel": "budget_denied"})
    with pytest.raises(Denied, match="missing case disposition"):
        _call(ledger, "runner", "close_run", after, stops={"idle": "budget_denied", "parallel": "not_run"})
    denied = {"idle": "budget_denied", "parallel": "not_run", "single": "not_run"}
    _call(ledger, "runner", "close_run", after, stops=denied)
    with pytest.raises(Denied, match="lacks evidence"):
        _call(ledger, "runner", "close_run", before, stops={"idle": "not_run", "single": "not_run"})
    _call(ledger, "runner", "finish_attempt", before, "parallel", ordinal=1, artifact=_ARTIFACT)
    _settle(ledger, before, "parallel")
    _call(ledger, "runner", "close_run", before, stops={"idle": "not_run", "single": "not_run"})
    _call(ledger, "curator", "retire")
    for receipt in (before, after):
        for case in plan["cases"]:
            _call(ledger, "judge", "adjudicate", receipt, case)
    report = _call(ledger, "release", "release")
    assert report["lanes"]["raw_fulfilment"] == {
        "cases_per_revision": 1,
        "outcomes": {"baseline": {"not_run": 1}, "candidate": {"budget_denied": 1}},
        "paired": {"neither": 1},
        "attempt_outcomes": {"baseline": {}, "candidate": {}},
        "budget_denials": {"baseline": 0, "candidate": 1},
    }
    assert report["lanes"]["reviewed_transfer"]["outcomes"]["baseline"] == {"not_run": 1, "pass": 1}
    assert _call(ledger, "release", "release") == report


def test_review_does_not_disclose_revision_or_answer_and_retirement_is_irreversible(tmp_path):
    path = tmp_path / "ledger"
    plan = _plan()
    ledger = _init(path, plan)
    packet = _call(ledger, "reviewer", "review_packet")
    assert set(packet) == {"cases", "evidence"}
    assert all(set(case) == {"lane", "family", "input"} for case in packet["cases"].values())
    with pytest.raises(Denied, match="wrong blinded review packet"):
        _call(ledger, "reviewer", "approve_feasibility", packet_sha=digest(canonical(plan)))
    _call(ledger, "reviewer", "approve_feasibility", packet_sha=digest(canonical(packet)))
    _call(ledger, "submitter", "submit", "baseline", _CONTENT["baseline"])
    with pytest.raises(Denied, match="both submissions"):
        _call(ledger, "runner", "expose", "baseline")
    _call(ledger, "submitter", "submit", "candidate", _CONTENT["candidate"])
    _call(ledger, "runner", "expose", "baseline")
    _call(ledger, "curator", "retire")
    with pytest.raises(Denied, match="live cohort"):
        _call(Custody(path), "runner", "expose", "candidate")
    with pytest.raises(Denied, match="both runs"):
        _call(ledger, "release", "release")


@pytest.mark.parametrize("bad_bound", [True, 0, -1, None, 1.5, 10**13])
def test_missing_or_unbounded_tariff_cannot_be_frozen(tmp_path, bad_bound):
    plan = _plan()
    plan["cases"]["parallel"]["bound"] = bad_bound
    path = tmp_path / "ledger"
    with pytest.raises(Denied, match="unbounded operation"):
        _init(path, plan)
    assert not path.exists()
