"""Transactional, public-only evaluator ledger. No provider or worker credentials live here."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3


ROLES = ("curator", "reviewer", "runner", "judge", "release", "submitter", "gateway")
REVISIONS = ("baseline", "candidate")
# Integer micro-units; the dry run does not represent any currency or charges.
_MAX_UNITS = 10**12
_MAX_BYTES = 1 << 20
_FAILURES = ("timeout", "worker_error", "invalid_artifact")
_RETRYABLE = ("timeout", "worker_error", "void_before_dispatch")


class Denied(ValueError):
    """The request was not authorized in the current protocol state."""


def _require(condition, reason):
    if not condition:
        raise Denied(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", value) is not None


def _bounded_int(value, low, high):
    return type(value) is int and low <= value <= high


def _blob(value):
    return isinstance(value, bytes) and 0 < len(value) <= _MAX_BYTES


def _shape(value, keys):
    return isinstance(value, dict) and value.keys() == set(keys.split())


def _validate(plan):
    _require(_shape(plan, "mode revisions policy reviews spend_limit max_attempts timeout_s cases")
             and plan["mode"] == "public-diagnostic", "only a frozen public diagnostic is supported")
    revisions = plan["revisions"]
    _require(_shape(revisions, "baseline candidate") and all(map(_sha, revisions.values()))
             and revisions["baseline"] != revisions["candidate"], "distinct revision content pins required")
    _require(_shape(plan["reviews"], "scope provenance qualification scoring exclusions matched_controls")
             and all(map(_sha, plan["reviews"].values())) and _sha(plan["policy"]),
             "freeze the policy and evidence pins before exposure")
    _require(_bounded_int(plan["spend_limit"], 1, _MAX_UNITS)
             and _bounded_int(plan["max_attempts"], 1, 20)
             and _bounded_int(plan["timeout_s"], 1, 300), "invalid limits")
    cases = plan["cases"]
    _require(isinstance(cases, dict) and 0 < len(cases) <= 1000, "invalid frozen denominator")
    for name, case in cases.items():
        _require(_identifier(name) and _shape(case, "lane family input expected_artifact bound")
                 and case["lane"] in ("reviewed_transfer", "raw_fulfilment")
                 and _identifier(case["family"]) and _sha(case["expected_artifact"])
                 and _bounded_int(case["bound"], 1, _MAX_UNITS), "invalid case or unbounded operation")


_SCHEMA = """
CREATE TABLE freeze(plan BLOB NOT NULL, pin TEXT NOT NULL);
CREATE TABLE principal(role TEXT PRIMARY KEY, token_sha TEXT UNIQUE NOT NULL);
CREATE TABLE revision(slot TEXT PRIMARY KEY, content BLOB NOT NULL);
CREATE TABLE exposure(slot TEXT PRIMARY KEY, receipt TEXT UNIQUE NOT NULL);
CREATE TABLE closed(slot TEXT PRIMARY KEY);
CREATE TABLE attempt (
    slot TEXT NOT NULL, case_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
    held INTEGER NOT NULL,
    charge_state TEXT NOT NULL CHECK (charge_state IN ('reserved','dispatched','unresolved','settled','void')),
    charge INTEGER, charge_receipt TEXT UNIQUE,
    outcome TEXT, artifact BLOB, diagnostic BLOB,
    PRIMARY KEY (slot, case_id, ordinal)
);
CREATE TABLE terminal(slot TEXT NOT NULL, case_id TEXT NOT NULL, outcome TEXT NOT NULL,
                      PRIMARY KEY (slot, case_id));
CREATE TABLE judgement(slot TEXT NOT NULL, case_id TEXT NOT NULL, verdict TEXT NOT NULL,
                       PRIMARY KEY (slot, case_id));
CREATE TABLE event (seq INTEGER PRIMARY KEY, role TEXT NOT NULL, kind TEXT NOT NULL, value BLOB NOT NULL);
CREATE INDEX event_kind ON event(kind);
CREATE TRIGGER event_no_update BEFORE UPDATE ON event BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER event_no_delete BEFORE DELETE ON event BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER exposure_no_update BEFORE UPDATE ON exposure BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER exposure_no_delete BEFORE DELETE ON exposure BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TABLE released(aggregate BLOB NOT NULL);
"""


class Custody:
    """Run inside the trusted accounting/custody boundary, not in a worker.

    Each operation uses its own transaction; processes must share one authoritative
    ledger file. Token authentication is not an operating-account isolation layer.
    """

    def __init__(self, path):
        self._uri = Path(path).absolute().as_uri() + "?mode=rw"

    @classmethod
    def initialize(cls, path, plan, *, pin, token_hashes, curator_token):
        """Freeze a digest-pinned plan in a new custodian-owned ledger."""
        _validate(plan)
        raw = canonical(plan)
        _require(_blob(raw) and digest(raw) == pin, "frozen plan pin mismatch")
        _require(set(token_hashes) == set(ROLES) and all(map(_sha, token_hashes.values()))
                 and len(set(token_hashes.values())) == len(ROLES), "distinct role credentials required")
        cls._verify_token(curator_token, token_hashes["curator"])
        ledger = cls(path)
        # Exclusive creation prevents a retry from resetting the cumulative cap.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        with ledger._connection() as db:
            db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
            db.execute("INSERT INTO freeze VALUES (?, ?)", (raw, pin))
            db.executemany("INSERT INTO principal VALUES (?, ?)", token_hashes.items())
            ledger._event(db, "curator", "frozen", pin)
        return ledger

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self._uri, uri=True, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _verify_token(token, expected):
        _require(isinstance(token, str) and 32 <= len(token) <= 256 and token.isascii()
                 and hmac.compare_digest(digest(token.encode()), expected), "credential denied")

    @contextmanager
    def _transaction(self, role, token):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self._verify_token(token, db.execute("SELECT token_sha FROM principal WHERE role = ?", (role,)).fetchone()[0])
            yield db

    @staticmethod
    def _event(db, role, kind, value):
        db.execute("INSERT INTO event(role,kind,value) VALUES (?,?,?)", (role, kind, canonical(value)))

    @staticmethod
    def _seen(db, kind):
        return db.execute("SELECT 1 FROM event WHERE kind=? LIMIT 1", (kind,)).fetchone() is not None

    @staticmethod
    def _plan(db):
        raw, pin = db.execute("SELECT plan,pin FROM freeze").fetchone()
        _require(digest(raw) == pin, "frozen plan is damaged")
        return json.loads(raw), pin

    @staticmethod
    def _review_packet(plan):
        return {"cases": {key: {field: case[field] for field in ("lane", "family", "input")}
                          for key, case in plan["cases"].items()},
                "evidence": {key: plan["reviews"][key] for key in ("scope", "provenance", "qualification")}}

    def review_packet(self, token):
        with self._transaction("reviewer", token) as db:
            plan, _ = self._plan(db)
            return self._review_packet(plan)

    def approve_feasibility(self, token, *, packet_sha):
        with self._transaction("reviewer", token) as db:
            _require(not self._seen(db, "approved"), "review already recorded")
            plan, pin = self._plan(db)
            _require(packet_sha == digest(canonical(self._review_packet(plan))), "wrong blinded review packet")
            self._event(db, "reviewer", "approved", {"packet_sha": packet_sha, "freeze_sha": pin})

    def submit(self, token, slot, content):
        """One-way intake: accept only the exact bytes predeclared for this slot."""
        with self._transaction("submitter", token) as db:
            plan, _ = self._plan(db)
            _require(slot in REVISIONS and _blob(content) and digest(content) == plan["revisions"][slot],
                     "unfrozen revision")
            _require(db.execute("INSERT OR IGNORE INTO revision VALUES (?,?)", (slot, content)).rowcount == 1,
                     "revision already submitted")
            self._event(db, "submitter", "submitted", [slot, plan["revisions"][slot]])

    def expose(self, token, slot):
        with self._transaction("runner", token) as db:
            plan, pin = self._plan(db)
            _require(slot in REVISIONS and self._seen(db, "approved") and not self._seen(db, "retired")
                     and db.execute("SELECT count(*) FROM revision").fetchone()[0] == len(REVISIONS),
                     "exposure requires blinded approval and both submissions in a live cohort")
            body = {"freeze_sha": pin, "slot": slot, "revision_sha": plan["revisions"][slot]}
            receipt = digest(canonical(body))
            _require(db.execute("INSERT OR IGNORE INTO exposure VALUES (?,?)", (slot, receipt)).rowcount == 1,
                     "revision already exposed")
            self._event(db, "runner", "exposed", {"receipt": receipt, **body})
            return receipt

    @staticmethod
    def _slot(db, receipt, *, open_run):
        row = db.execute("SELECT slot FROM exposure WHERE receipt=?", (receipt,)).fetchone()
        _require(row is not None, "no matching exposure")
        slot = row[0]
        if open_run:
            _require(not db.execute("SELECT 1 FROM closed WHERE slot=?", (slot,)).fetchone(), "run is closed")
        return slot

    @staticmethod
    def _charged(db):
        return db.execute("""SELECT coalesce(sum(charge),0),
             coalesce(sum(held) FILTER (WHERE charge_state IN ('reserved','dispatched','unresolved')),0)
             FROM attempt""").fetchone()

    @staticmethod
    def _last(db, slot, case_id):
        return db.execute("SELECT * FROM attempt WHERE slot=? AND case_id=? ORDER BY ordinal DESC LIMIT 1",
                          (slot, case_id)).fetchone()

    def reserve(self, token, receipt, case_id, *, ordinal):
        """Reserve the frozen worst-case before the one-use dispatch; never trust a caller's estimate."""
        with self._transaction("gateway", token) as db:
            slot = self._slot(db, receipt, open_run=True)
            _require(not self._seen(db, "retired"), "cohort was retired")
            _require(not self._seen(db, "bound_breached"), "charge bound breach closed the gateway")
            plan, _ = self._plan(db)
            _require(case_id in plan["cases"] and _bounded_int(ordinal, 1, plan["max_attempts"]),
                     "unbounded or undeclared operation")
            _require(not db.execute("SELECT 1 FROM terminal WHERE slot=? AND case_id=?", (slot, case_id)).fetchone(),
                     "case is terminal")
            prior = self._last(db, slot, case_id)
            _require((ordinal == 1 and prior is None) or (prior is not None and ordinal == prior["ordinal"] + 1
                     and prior["outcome"] in _RETRYABLE), "not the next authorized attempt")
            bound = plan["cases"][case_id]["bound"]
            spent, held = self._charged(db)
            if spent + held + bound > plan["spend_limit"]:
                # A denied dispatch is evidence, not authority to silently drop the case.
                self._event(db, "gateway", "budget_denied", [slot, case_id, ordinal, spent, held, bound])
                return False
            db.execute("INSERT INTO attempt(slot,case_id,ordinal,held,charge_state) VALUES (?,?,?,?,'reserved')",
                       (slot, case_id, ordinal, bound))
            self._event(db, "gateway", "reserved", [slot, case_id, ordinal, bound])
            return True

    @staticmethod
    def _attempt(db, receipt, case_id, ordinal, *, open_run):
        _require(_bounded_int(ordinal, 1, 20), "invalid attempt ordinal")
        slot = Custody._slot(db, receipt, open_run=open_run)
        key = (slot, case_id, ordinal)
        row = db.execute("SELECT * FROM attempt WHERE slot=? AND case_id=? AND ordinal=?", key).fetchone()
        _require(row is not None, "attempt is not reserved")
        return key, row

    def dispatch(self, token, receipt, case_id, *, ordinal):
        """Consume a reservation before handing payload to the trusted offline dispatcher.

        Never return it again, even if the caller crashes before starting a child.
        The reservation then still counts at full value until reconciliation.
        """
        with self._transaction("gateway", token) as db:
            key, row = self._attempt(db, receipt, case_id, ordinal, open_run=True)
            _require(not self._seen(db, "retired") and not self._seen(db, "bound_breached")
                     and row["charge_state"] == "reserved", "dispatch denied")
            plan, _ = self._plan(db)
            revision = db.execute("SELECT content FROM revision WHERE slot=?", (key[0],)).fetchone()[0]
            _require(digest(revision) == plan["revisions"][key[0]], "submitted bytes are damaged")
            db.execute("UPDATE attempt SET charge_state='dispatched' WHERE slot=? AND case_id=? AND ordinal=?", key)
            self._event(db, "gateway", "dispatched", key)
            return {"input": plan["cases"][case_id]["input"], "revision": revision, "timeout_s": plan["timeout_s"]}

    def void(self, token, receipt, case_id, *, ordinal):
        """Only a reservation that never dispatched can be voided without a charge receipt."""
        with self._transaction("gateway", token) as db:
            key, row = self._attempt(db, receipt, case_id, ordinal, open_run=True)
            _require(row["charge_state"] == "reserved", "dispatched work cannot be voided")
            db.execute("""UPDATE attempt SET charge_state='void',outcome='void_before_dispatch'
                          WHERE slot=? AND case_id=? AND ordinal=?""", key)
            self._event(db, "gateway", "voided_before_dispatch", key)

    def unresolved(self, token, receipt, case_id, *, ordinal):
        with self._transaction("gateway", token) as db:
            key, row = self._attempt(db, receipt, case_id, ordinal, open_run=False)
            _require(row["charge_state"] == "dispatched", "no dispatched charge to mark unresolved")
            db.execute("UPDATE attempt SET charge_state='unresolved' WHERE slot=? AND case_id=? AND ordinal=?", key)
            self._event(db, "gateway", "charge_unresolved", key)

    def settle(self, token, receipt, case_id, *, ordinal, billed, charge_receipt):
        """Book a definitive charge, including zero, based on a unique gateway receipt."""
        with self._transaction("gateway", token) as db:
            key, row = self._attempt(db, receipt, case_id, ordinal, open_run=False)
            _require(row["charge_state"] in ("dispatched", "unresolved") and _sha(charge_receipt),
                     "dispatched work requires a definitive charge receipt")
            _require(_bounded_int(billed, 0, _MAX_UNITS), "invalid charge")
            _require(db.execute("SELECT 1 FROM attempt WHERE charge_receipt=?", (charge_receipt,)).fetchone() is None,
                     "charge receipt already used")
            db.execute("""UPDATE attempt SET charge_state='settled',charge=?,charge_receipt=?
                          WHERE slot=? AND case_id=? AND ordinal=?""", (billed, charge_receipt, *key))
            self._event(db, "gateway", "charge_settled", [*key, billed, charge_receipt])
            if billed > row["held"]:
                # Never discard an actual overrun or let it open headroom for another call.
                self._event(db, "gateway", "bound_breached", [*key, row["held"], billed])

    def finish_attempt(self, token, receipt, case_id, *, ordinal, artifact=None, failure=None, diagnostic=None):
        with self._transaction("runner", token) as db:
            key, row = self._attempt(db, receipt, case_id, ordinal, open_run=True)
            _require(row["charge_state"] in ("dispatched", "unresolved", "settled") and row["outcome"] is None,
                     "attempt was not dispatched or already has evidence")
            _require((_blob(artifact) and failure is None and diagnostic is None)
                     or (artifact is None and failure in _FAILURES and (diagnostic is None or _blob(diagnostic))),
                     "supply a bounded artifact or a typed failure")
            outcome = "artifact" if artifact is not None else failure
            db.execute("UPDATE attempt SET outcome=?,artifact=?,diagnostic=? WHERE slot=? AND case_id=? AND ordinal=?",
                       (outcome, artifact, diagnostic, *key))
            evidence = artifact if artifact is not None else diagnostic
            self._event(db, "runner", "attempt_finished", [*key, outcome, digest(evidence) if evidence else None])

    def close_run(self, token, receipt, *, stops):
        """Close exactly the frozen denominator; non-dispatches require an explicit disposition."""
        with self._transaction("runner", token) as db:
            slot = self._slot(db, receipt, open_run=True)
            plan, _ = self._plan(db)
            _require(isinstance(stops, dict) and stops.keys() <= plan["cases"].keys(), "unexpected stop case")
            denials = {(event[1], event[2]) for (raw,) in db.execute(
                "SELECT value FROM event WHERE kind='budget_denied'") if (event := json.loads(raw))[0] == slot}
            for case_id in plan["cases"]:
                last = self._last(db, slot, case_id)
                _require(last is None or last["outcome"] is not None, "attempt still lacks evidence")
                if case_id in stops:
                    outcome = stops[case_id]
                    next_ordinal = 1 if last is None else last["ordinal"] + 1
                    was_denied = (case_id, next_ordinal) in denials
                    _require((outcome == "not_run" and last is None and not was_denied)
                             or (outcome == "budget_denied" and was_denied
                                 and (last is None or last["outcome"] in _RETRYABLE)),
                             "unsubstantiated stop disposition")
                else:
                    _require(last is not None, "missing case disposition")
                    outcome = last["outcome"]
                db.execute("INSERT INTO terminal VALUES (?,?,?)", (slot, case_id, outcome))
            db.execute("INSERT INTO closed VALUES (?)", (slot,))
            self._event(db, "runner", "run_closed", slot)

    def adjudicate(self, token, receipt, case_id):
        """Independent role runs the frozen exact-artifact check; cannot submit a pass flag."""
        with self._transaction("judge", token) as db:
            slot = self._slot(db, receipt, open_run=False)
            terminal = db.execute("SELECT outcome FROM terminal WHERE slot=? AND case_id=?", (slot, case_id)).fetchone()
            _require(terminal is not None, "no closed case to adjudicate")
            outcome = terminal[0]
            if outcome == "artifact":
                plan, _ = self._plan(db)
                artifact_sha = digest(self._last(db, slot, case_id)["artifact"])
                verdict = "pass" if artifact_sha == plan["cases"][case_id]["expected_artifact"] else "artifact_mismatch"
            else:
                verdict = outcome
            _require(db.execute("INSERT OR IGNORE INTO judgement VALUES (?,?,?)", (slot, case_id, verdict)).rowcount == 1,
                     "case already adjudicated")
            self._event(db, "judge", "adjudicated", [slot, case_id, verdict])
            return verdict

    def retire(self, token):
        """Retire even an abandoned single exposure; do not waive any charges or evidence."""
        with self._transaction("curator", token) as db:
            _require(not self._seen(db, "retired"), "cohort already retired")
            exposures = [row[0] for row in db.execute("SELECT slot FROM exposure ORDER BY slot")]
            _require(exposures, "cannot retire an unexposed cohort")
            self._event(db, "curator", "retired", exposures)

    def release(self, token):
        """Run the denominator and charge audit atomically and publish counts only."""
        with self._transaction("release", token) as db:
            prior = db.execute("SELECT aggregate FROM released").fetchone()
            if prior is not None:
                return json.loads(prior[0])
            _require(self._seen(db, "retired"), "retire exposed cohort before release")
            _require({row[0] for row in db.execute("SELECT slot FROM closed")} == set(REVISIONS),
                     "release requires both runs")
            plan, pin = self._plan(db)
            verdicts = {(slot, case): verdict for slot, case, verdict in db.execute("SELECT * FROM judgement")}
            _require(verdicts.keys() == {(slot, case) for slot in REVISIONS for case in plan["cases"]},
                     "denominator audit requires independent adjudication of every case")
            spent, held = self._charged(db)
            _require(not self._seen(db, "bound_breached"), "charge bound breach blocks release")
            _require(held == 0 and spent <= plan["spend_limit"], "unresolved charges block release")
            lanes = {}
            lane_by_case = {key: case["lane"] for key, case in plan["cases"].items()}
            by_lane = {lane: [] for lane in sorted(set(lane_by_case.values()))}
            history = {(lane, slot): Counter() for lane in by_lane for slot in REVISIONS}
            for slot, case_id, outcome in db.execute("SELECT slot,case_id,outcome FROM attempt"):
                history[lane_by_case[case_id], slot][outcome] += 1
            denials = Counter()
            for (raw,) in db.execute("SELECT value FROM event WHERE kind='budget_denied'"):
                slot, case_id, *_ = json.loads(raw)
                denials[lane_by_case[case_id], slot] += 1
            for case_id, lane in lane_by_case.items():
                by_lane[lane].append(case_id)
            for lane, cases in by_lane.items():
                outcomes = {slot: dict(Counter(verdicts[slot, case] for case in cases)) for slot in REVISIONS}
                transitions = Counter()
                for case in cases:
                    before, after = (verdicts[slot, case] == "pass" for slot in REVISIONS)
                    transitions[("both" if before else "gain") if after else ("loss" if before else "neither")] += 1
                lanes[lane] = {"cases_per_revision": len(cases), "outcomes": outcomes, "paired": dict(transitions),
                               "attempt_outcomes": {slot: dict(history[lane, slot]) for slot in REVISIONS},
                               "budget_denials": {slot: denials[lane, slot] for slot in REVISIONS}}
            report = {"mode": plan["mode"], "freeze_sha": pin, "revisions": plan["revisions"], "lanes": lanes,
                      "budget": {"limit": plan["spend_limit"], "booked": spent}}
            raw = canonical(report)
            db.execute("INSERT INTO released VALUES (?)", (raw,))
            self._event(db, "release", "aggregate_released", digest(raw))
            return report
