"""Offline selection, admission arithmetic and evidence joins for the surprise skill."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from ipaddress import ip_address
from itertools import chain
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import sys
from urllib.parse import urlsplit

from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.server.examples import BRIEF_TEMPLATES, generate_brief

DEFAULT_REPLAY_LIMIT = 10

CHECKS = (*DESIGN_STAGES, "build_ok", "package_delivered", "fulfillment_verified")
_REUSE_CHECKS = frozenset({"reuse:reviewed_circuit", "reuse:qualified_leaf"})
SETTLED_STATUSES = frozenset({"ok", "failed", "interrupted", "review_required", "awaiting_input"})
_FRONTIER = {stage: i for i, stage in enumerate((*DESIGN_STAGES, "build", "delivery", "fulfillment"))}
_CHANGED_BLOCKER = "first blocker changed without evidence of forward progress"
_IDENTITIES = ("project_id", "board_code", "run_id")
_ATTEMPT_FIELDS = (*_IDENTITIES, "user_id", "attempt_generation")
_SEEDS_PER_GROUP = 10_000  # Fail closed if a changed generator cannot supply variety.


def select_briefs(first_seed: int, count: int = 5) -> list[dict]:
    """Take the first distinct texts from distinct families in each dispatch group."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if min(count, 5) > len({family for family, _ in BRIEF_TEMPLATES}):
        raise ValueError("generator has too few distinct families")
    selected = []
    seen = set()
    seed = first_seed
    while len(selected) < count:
        size = min(5, count - len(selected))
        families = set()
        for seed in range(seed, seed + _SEEDS_PER_GROUP):
            family = random.Random(seed).choice(BRIEF_TEMPLATES)[0]
            if family in families:
                continue
            brief = generate_brief(seed)
            if brief in seen:
                continue
            seen.add(brief)
            families.add(family)
            selected.append(dict(slot=len(selected) + 1, seed=seed, family=family, brief=brief,
                                 brief_sha256=sha256(brief.encode("utf-8")).hexdigest()))
            if len(families) == size:
                break
        else:
            raise ValueError("generator did not supply a diverse group of unique briefs")
        seed += 1
    return selected


def _amount(value, *, positive=False):
    return (type(value) in (float, int) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def admission_issues(*, running, admitted, pending_intents, remaining, unsubmitted,
                     cap, active_usage, billed_day, billed_total, exposure, daily, total) -> list[str]:
    """Assess shared headroom. active_usage is the bound lifetime (billed, exposed) pairs."""
    issues = []
    if pending_intents:
        issues.append("unreconciled click intents")
    if running - admitted:
        issues.append("unreconciled active owner projects or build jobs")
    if type(remaining) is not int or type(unsubmitted) is not int or min(remaining, unsubmitted) < 0:
        issues.append("missing or invalid pass quota accounting")
    elif remaining < unsubmitted:
        issues.append("not enough rolling-window quota for unsubmitted slots")
    if not all(_amount(n, positive=True) for n in (cap, daily, total)):
        issues.append("project, daily and total caps must be finite and positive")
        return issues
    if not all(_amount(n) for n in (billed_day, billed_total, exposure)):
        issues.append("missing, negative or non-finite global spend/exposure")
        return issues
    if type(unsubmitted) is not int or unsubmitted < 0:
        return issues
    needed = unsubmitted * cap
    if active_usage is None:
        issues.append("missing run-bound spend/exposure")
        return issues
    for pair in active_usage:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(map(_amount, pair)):
            issues.append("invalid run-bound spend/exposure")
            return issues
        billed, exposed = pair
        needed += max(0, cap - billed - exposed)
    if billed_day + exposure + needed > daily:
        issues.append("not enough UTC-day headroom for the pass")
    if billed_total + exposure + needed > total:
        issues.append("not enough all-time headroom for the pass")
    return issues


_BLOCKER_FIELDS = {"stage", "failure_kind", "signature"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


_OPERATOR_FIELDS = {
    "account_email", "credential_path", "public_origin", "loopback_origin",
    "authorization_ref", "stop_new_utc", "end_utc",
}


def _web_url(value, schemes):
    if not _text(value) or re.search(r"[\s\\?#\x00-\x1f\x7f]", value):
        return None
    try:
        url = urlsplit(value)
        if (url.scheme in schemes
                and re.fullmatch(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?", url.netloc)
                and url.port != 0):
            return url
    except ValueError:
        pass
    return None


def _operator_window(operator):
    if (not isinstance(operator, dict) or operator.keys() != _OPERATOR_FIELDS
            or any(not _text(value) or value != value.strip() for value in operator.values())):
        raise ValueError("operator settings must contain exactly the seven non-empty fields")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+", operator["account_email"]):
        raise ValueError("operator settings require the exact account email")
    path = operator["credential_path"]
    if "\0" in path or not Path(path).is_absolute():
        raise ValueError("operator credential_path must be absolute")
    public = _web_url(operator["public_origin"], {"https"})
    if public is None or public.path:
        raise ValueError("operator public_origin must be an HTTPS origin")
    loopback = _web_url(operator["loopback_origin"], {"http", "https"})
    try:
        local = loopback is not None and not loopback.path and ip_address(loopback.hostname).is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError("operator loopback_origin must be an HTTP(S) literal loopback origin")

    try:
        stop, end = (
            datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
            for value in (operator["stop_new_utc"], operator["end_utc"])
        )
    except ValueError:
        raise ValueError("operator cutoff and end must be UTC-aware timestamps") from None
    if stop.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0):
        raise ValueError("operator cutoff and end must be UTC-aware timestamps")
    if stop > end:
        raise ValueError("operator cutoff must not be after the authorized end")
    return stop, end


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


@contextmanager
def _open_private_file(path, label):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, ValueError):
        raise ValueError(f"cannot open private {label} file") from None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.geteuid()):
            raise ValueError(f"{label} file must be a UID-owned regular file with mode 0600")
        yield fd
    finally:
        os.close(fd)


def _read_private_json(path, label):
    with _open_private_file(path, label) as fd:
        try:
            with os.fdopen(fd, encoding="utf-8", closefd=False) as handle:
                return json.load(handle, object_pairs_hook=_unique_fields)
        except (OSError, ValueError):
            raise ValueError(f"invalid JSON in private {label} file") from None


def load_operator_settings(path) -> dict:
    """Read one explicitly selected private settings file; never look for a default."""
    operator = _read_private_json(path, "operator settings")
    _operator_window(operator)
    return operator


def live_dispatch_issues(operator, *, frozen=None, now=None) -> list[str]:
    """Check explicit, frozen authority; never read a file or authorize a live action."""
    if operator is None:
        return ["explicit live operator settings are required"]
    try:
        stop, end = _operator_window(operator)
    except ValueError as exc:
        return [str(exc)]
    if operator != frozen:
        return ["live operator settings do not match the frozen campaign authorization"]
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.utcoffset() is None:
        return ["live authorization needs a timezone-aware clock"]
    if now >= end:
        return ["live authorization has expired"]
    if now >= stop:
        return ["live dispatch cutoff has passed"]
    return []


def check_operator_credential_path(operator) -> None:
    """Check the selected descriptor without reading credentials outside the browser driver."""
    _operator_window(operator)
    path = operator["credential_path"]
    try:
        with _open_private_file(path, "credential"):
            pass
    except (OSError, ValueError):
        raise ValueError(
            f"credential at {path} must be a regular, non-symlink file owned by the service "
            "user with mode 0600; provision the dedicated account credential there once "
            "or securely correct its ownership and mode"
        ) from None


def load_operator_credentials(operator) -> dict:
    """Read only the credential selected by the operator; callers must not log it."""
    _operator_window(operator)
    credential = _read_private_json(operator["credential_path"], "credential")
    if (not isinstance(credential, dict) or credential.keys() != {"email", "pw"}
            or credential["email"] != operator["account_email"] or not _text(credential["pw"])):
        raise ValueError("credential must contain the exact operator email and a non-empty password")
    return credential


def _index_pass(cohort, rows, release):
    """Separate missing work from contradictory evidence, without choosing a duplicate."""
    results = {slot: dict(slot=slot, verdict=None, changed_checks={}, reasons=[])
               for slot in cohort}
    indexed = {}
    issues = [] if _text(release) else ["missing or mixed pass release"]
    seen = {field: {} for field in _IDENTITIES}
    for row in rows:
        slot = row.get("slot")
        if type(slot) is not int or slot not in cohort:
            issues.append("unexpected slot in evidence")
            continue
        reasons = results[slot]["reasons"]
        if slot in indexed:
            reasons.append("duplicate slot")
        indexed[slot] = row
        if row.get("brief_sha256") != cohort[slot]:
            reasons.append("brief hash mismatch")
        if row.get("release") != release:
            reasons.append("release mismatch")
        if row.get("settings_match") is not True:
            reasons.append("settings match not verified")
        for field, owners in seen.items():
            value = row.get(field)
            valid = (type(value) is int and value > 0) if field == "project_id" else _text(value)
            if not valid:
                reasons.append(f"missing or invalid {field}")
            elif value in owners:
                reason = f"duplicate {field}"
                reasons.append(reason)
                if owners[value] != slot:
                    results[owners[value]]["reasons"].append(reason)
            else:
                owners[value] = slot
        if row.get("settled") is not True:
            continue
        if row.get("status") not in SETTLED_STATUSES:
            reasons.append("unrecognized settled outcome")
        checks = row.get("checks")
        if (not isinstance(checks, dict) or not set(CHECKS) <= checks.keys()
            or any(not _text(name) or (value is not None and type(value) is not bool)
                   for name, value in checks.items())):
            reasons.append("missing or invalid check evidence")
        blocker = row.get("blocker")
        if "blocker" not in row or (blocker is not None and (
            not isinstance(blocker, dict) or set(blocker) != _BLOCKER_FIELDS
            or not all(map(_text, blocker.values()))
        )):
            reasons.append("missing or invalid first-blocker evidence")
    contradictory = bool(issues or any(result["reasons"] for result in results.values()))
    incomplete = False
    for slot, result in results.items():
        if slot not in indexed or indexed[slot].get("settled") is not True:
            result["reasons"].append("missing or unsettled member")
            incomplete = True
        result["reasons"].extend(issues)
    state = "inconclusive" if contradictory else "incomplete" if incomplete else "ready"
    return state, indexed, results


def _frontier(row):
    blocker = row.get("blocker")
    if isinstance(blocker, dict) and _text(blocker.get("stage")):
        return _FRONTIER.get(blocker["stage"])
    return None


def _earlier_blocker(before, after):
    old, new = _frontier(before), _frontier(after)
    return old is not None and new is not None and new < old


def _pair(before, after, result):
    old, new = before["checks"], after["checks"]
    changed = {key: [old.get(key), new.get(key)] for key in sorted(old.keys() | new.keys())
               if old.get(key) is not new.get(key)}
    result["changed_checks"] = changed
    lost = [key for key, values in changed.items() if values == [True, False]]
    unwitnessed = [key for key, values in changed.items() if values == [True, None]]
    # Reuse can improve without moving the delivery or failure frontier.
    gained = any(values[1] is True for key, values in changed.items() if key not in _REUSE_CHECKS)
    if lost:
        result["reasons"].append("previously passed checks failed: " + ", ".join(lost))
        return "regressed"
    if _earlier_blocker(before, after):
        result["reasons"].append("first blocker moved to an earlier stage")
        return "regressed"
    if unwitnessed:
        result["reasons"].append("previously passed checks unwitnessed: " + ", ".join(unwitnessed))
        return "inconclusive"
    first, second = before["blocker"], after["blocker"]
    if first != second:
        if first is not None and second is not None:
            old_stage, new_stage = _frontier(before), _frontier(after)
            if old_stage is not None and new_stage is not None and new_stage > old_stage:
                return "improved"
        elif first is not None and gained:
            return "improved"
        result["reasons"].append(_CHANGED_BLOCKER)
        return "inconclusive"
    if gained:
        return "improved"
    if before["status"] != after["status"]:
        result["reasons"].append("settled outcome changed without a witnessed check gain or loss")
        return "inconclusive"
    return "improved" if any(values[1] is True for values in changed.values()) else "unchanged"


def assess_pass(cohort, rows, *, release, previous=None) -> dict:
    """Validate an exact pass, then pair complete passes by immutable slot and hash."""
    manifest = {}
    hashes = set()
    for member in cohort:
        slot, digest = member.get("slot"), member.get("brief_sha256")
        if (type(slot) is not int or slot != len(manifest) + 1 or not _text(digest)
            or digest in hashes):
            raise ValueError("expected ordered frozen slots with distinct brief hashes")
        manifest[slot] = digest
        hashes.add(digest)
    if not manifest:
        raise ValueError("expected a nonempty frozen cohort")
    state, current, results = _index_pass(manifest, rows, release)
    report = dict(state=state, rows=list(results.values()))
    if state != "ready" or previous is None:
        return report
    previous = iter(previous)
    first = next(previous, {})
    old_state, prior, old_results = _index_pass(
        manifest, chain((first,), previous) if first else (), first.get("release"))
    if old_state != "ready":
        report["state"] = "inconclusive"
        for slot, result in results.items():
            result["reasons"].append("previous pass not comparable")
            result["reasons"].extend(old_results[slot]["reasons"])
        return report
    for field in _IDENTITIES:
        used = {row[field] for row in prior.values()}
        for slot, row in current.items():
            if row[field] in used:
                results[slot]["reasons"].append(f"reused {field} from previous pass")
    if any(result["reasons"] for result in results.values()):
        report["state"] = "inconclusive"
        return report
    verdicts = set()
    for slot, result in results.items():
        result["verdict"] = _pair(prior[slot], current[slot], result)
        verdicts.add(result["verdict"])
    report["state"] = ("regressed" if "regressed" in verdicts else
                       "inconclusive" if "inconclusive" in verdicts else "compared")
    return report


def _join_reuse_reviews(current):
    reviews = current["reuse_reviews"]
    for slot, row in sorted(current["settled"].items()):
        review = reviews.get(slot)
        checks = row.get("checks")
        if review is None:
            current["reuse_review_missing"].append(slot)
            if isinstance(checks, dict) and _REUSE_CHECKS & checks.keys():
                current["settled"][slot] = dict(
                    row, checks={name: value for name, value in checks.items() if name not in _REUSE_CHECKS}
                )
        elif isinstance(checks, dict):
            current["settled"][slot] = dict(row, checks=checks | review["checks"], reuse_review=review)


def replay_journal(campaign, records) -> list[dict]:
    """Index append-only pass records. Caller still reconciles them with production evidence."""
    if campaign["protocol"] != "cohort-v1":
        raise ValueError("not a cohort-v1 campaign")
    reuse_required = "reuse_review" in campaign
    if reuse_required and campaign["reuse_review"] != "paired-v1":
        raise ValueError("unrecognized paired reuse protocol")
    slots = {row["slot"]: row for row in campaign["slots"]}
    passes = []
    used = {field: set() for field in _IDENTITIES}
    for record in records:
        kind = record["kind"]
        if kind not in {"pass_started", "click_intent", "admitted", "not_admitted",
                        "settled", "normalize_blocker", "reuse_reviewed", "pass_stopped"}:
            continue
        number, release = record["pass"], record["release"]
        if type(number) is not int or not 0 <= number <= campaign["replay_limit"] or not _text(release):
            raise ValueError("invalid pass number or release")
        if kind == "pass_started":
            if (number != len(passes) or record["slots"] != list(slots)
                or (not number and release != campaign["baseline_release"])):
                raise ValueError("unexpected pass header")
            if passes:
                prior = passes[-1]
                if reuse_required and number > 1:
                    _join_reuse_reviews(prior)
                if prior["reuse_review_missing"]:
                    raise ValueError("preceding replay lacks paired reuse review")
                if (prior["stopped"] or prior["pending"] or any(p["release"] == release for p in passes)
                    or assess_pass(campaign["slots"], prior["settled"].values(),
                                   release=prior["release"])["state"] != "ready"):
                    raise ValueError("preceding pass is incomplete or release did not change")
            passes.append(dict(release=release, intents={}, admitted={}, settled={}, pending=set(),
                               stopped=False, reuse_reviews={}, reuse_review_missing=[]))
            continue
        if not passes or number != len(passes) - 1 or release != passes[-1]["release"]:
            raise ValueError("record outside its pass/release")
        current = passes[-1]
        if kind == "pass_stopped":
            current["stopped"] = True
            continue
        slot = record["slot"]
        if type(slot) is not int or slot not in slots or slots[slot]["brief_sha256"] != record["brief_sha256"]:
            raise ValueError("journal slot/hash mismatch")
        if kind == "normalize_blocker":
            settled = current["settled"].get(slot)
            blocker = settled.get("blocker") if settled else None
            if (not isinstance(blocker, dict) or not _BLOCKER_FIELDS < blocker.keys()
                    or settled.get("run_id") != record.get("run_id")
                    or not _text(settled.get("evidence"))
                    or settled["evidence"] != record.get("evidence")
                    or not all(_text(blocker[key]) for key in _BLOCKER_FIELDS)):
                raise ValueError("normalization must preserve the same settlement and blocker")
            current["settled"][slot] = dict(
                settled, blocker={key: blocker[key] for key in _BLOCKER_FIELDS},
            )
            continue
        if kind == "reuse_reviewed":
            admitted = current["admitted"].get(slot)
            earlier, checks = record.get("earlier_passes"), record.get("checks")
            if (not reuse_required or not number or slot not in current["settled"]
                    or slot in current["reuse_reviews"]
                    or any(type(record.get(key)) is not type(admitted[key]) or record[key] != admitted[key]
                           for key in _ATTEMPT_FIELDS)
                    or not _text(record.get("evidence")) or not _text(record.get("utc"))
                    or not isinstance(earlier, dict) or earlier.keys() != _REUSE_CHECKS
                    or any(type(n) is not int or not 0 <= n < number
                           or slot not in passes[n]["settled"] for n in earlier.values())
                    or not isinstance(checks, dict) or checks.keys() != _REUSE_CHECKS
                    or any(value is not None and type(value) is not bool for value in checks.values())):
                raise ValueError("reuse review needs one bound settlement, earlier paired scopes and exact checks")
            current["reuse_reviews"][slot] = record
            continue
        if kind == "click_intent":
            if current["stopped"] or current["pending"] or slot != len(current["intents"]) + 1:
                raise ValueError("out-of-order, blocked or duplicate click intent")
            if (record["reserved_usd"] != campaign["settings"]["project_llm_budget_usd"]
                or record["user_id"] != campaign["user_id"]
                or record["auto_default_questions"] is not slots[slot]["auto_default_questions"]
                or type(record["expected_generation"]) is not int or record["expected_generation"] < 0):
                raise ValueError("click intent lacks its frozen settings, owner or cap reservation")
            current["intents"][slot] = record
            current["pending"].add(slot)
        elif kind in {"admitted", "not_admitted"}:
            if slot not in current["pending"]:
                raise ValueError("admission result has no pending intent")
            current["pending"].remove(slot)
            if kind == "not_admitted":
                current["stopped"] = True
                continue
            intent = current["intents"][slot]
            if (record["user_id"] != campaign["user_id"] or record["settings_match"] is not True
                or type(record["attempt_generation"]) is not int
                or record["attempt_generation"] != intent["expected_generation"]
                or type(record["project_id"]) is not int or record["project_id"] < 1
                or record["project_id"] in intent["owner_watermark"]
                or not _text(record["board_code"]) or not _text(record["run_id"])
                or not record["run_id"].startswith(f'p{record["project_id"]}-')):
                raise ValueError("admission has no verified owner, settings or attempt identity")
            for field, seen in used.items():
                if record[field] in seen:
                    raise ValueError(f"reused admitted {field}")
                seen.add(record[field])
            current["admitted"][slot] = record
        else:
            admitted = current["admitted"].get(slot)
            if (not admitted or slot in current["settled"]
                or any(record[k] != admitted[k] for k in (*_ATTEMPT_FIELDS, "settings_match"))):
                raise ValueError("settled row is duplicate or does not match its admission")
            current["settled"][slot] = record
    if reuse_required and len(passes) > 1:
        _join_reuse_reviews(passes[-1])
    return passes


def _work_checkpoint(records, releases):
    """Replay a campaign-wide pause without treating it as a finding disposition."""
    pause = None
    for row in records:
        kind = row["kind"]
        if kind not in ("work_paused", "work_resumed"):
            continue
        number = row.get("pass")
        if (type(number) is not int or not 0 <= number < len(releases)
                or row.get("release") != releases[number] or not _text(row.get("evidence"))):
            return {"action": "reconcile_evidence", "reason": "unbound work checkpoint"}
        if pause is not None and pause["reason"] == "cutoff":
            return {"action": "reconcile_evidence", "reason": "campaign cutoff cannot be cleared"}
        if kind == "work_paused":
            if (row.get("reason") not in ("cutoff", "funding", "authority")
                    or not _text(row.get("utc")) or not _text(row.get("resume_when"))):
                return {"action": "reconcile_evidence", "reason": "incomplete work checkpoint"}
            pause = row
        elif pause is not None and row.get("pause_utc") == pause["utc"]:
            pause = None
        else:
            return {"action": "reconcile_evidence", "reason": "resume does not match paused work"}
    if pause is not None:
        return {"action": "checkpoint_work", "reason": pause["reason"],
                "resume_when": pause["resume_when"]}
    return None


def _investigation(records, settled):
    """Replay the ordered worklist and its one current proposal for this pass."""
    findings, proposals = {}, set()
    slots = sorted(settled)
    required = {}
    for slot in slots:
        row = settled[slot]
        signals = {f"check:{key}" for key, value in row["checks"].items() if value is False}
        if row["blocker"] is not None:
            signals.add("blocker")
        elif row["status"] != "ok":
            signals.add("status")
        required[str(slot)] = signals
    recorded = False
    proposal = tested = landed = None
    for row in records:
        kind = row["kind"]
        if kind == "findings_recorded":
            batch = row.get("findings")
            if (not isinstance(batch, list) or (recorded and not batch)
                    or row.get("slots") != slots or not _text(row.get("evidence"))):
                raise ValueError("findings batch must reference the whole pass report")
            for finding in batch:
                if not isinstance(finding, dict):
                    raise ValueError("invalid finding")
                key, witnesses = finding.get("id"), finding.get("witnesses")
                if (not _text(key) or key in findings or not _text(finding.get("summary"))
                        or not _text(finding.get("evidence"))
                        or not isinstance(witnesses, dict) or not witnesses):
                    raise ValueError("finding needs a fresh id, slot witnesses, summary and evidence")
                for slot, signals in witnesses.items():
                    if (slot not in required or not isinstance(signals, list)
                            or any(not _text(signal) for signal in signals)):
                        raise ValueError("finding must reference settled slots and their witnesses")
                findings[key] = {**finding, "disposition": "open"}
            recorded = True
        elif kind == "finding_disposition":
            key, disposition = row.get("finding"), row.get("disposition")
            if (not _text(key) or key not in findings or not _text(row.get("reason"))
                    or not _text(row.get("evidence"))
                    or disposition not in ("open", "exhausted", "out_of_scope", "blocked")
                    or (disposition == "blocked" and not _text(row.get("resume_when")))):
                raise ValueError("finding disposition needs causal evidence and any resume condition")
            if disposition == "open" and row["evidence"] == findings[key].get("rejection"):
                raise ValueError("reopening a rejected lead requires different evidence")
            findings[key].update(disposition=disposition, resume_when=row.get("resume_when"))
            if proposal is not None and proposal["finding"] == key:
                proposal = tested = landed = None
        elif kind == "proposal":
            proposal = tested = landed = None
            if "finding" not in row:
                continue  # Legacy proposals cannot authorize another deployment.
            key, stamp = row["finding"], row.get("utc")
            if (not _text(key) or key not in findings or findings[key]["disposition"] != "open"
                    or not _text(stamp) or stamp in proposals or not _text(row.get("prediction"))):
                raise ValueError("proposal needs a fresh identity, open finding and predicted result")
            proposals.add(stamp)
            proposal = row
        elif kind == "candidate_tested" and proposal is not None:
            if row.get("proposal_utc") == proposal["utc"]:
                tested = row
                landed = None
        elif kind == "candidate_landed" and _matching_landing(row, tested):
            if landed is not None and any(landed[key] != row[key] for key in ("landing_sha", "pr")):
                raise ValueError("conflicting main PR landing receipts for the current tested candidate")
            landed = row
        elif kind == "candidate_rejected":
            if (proposal is None or row.get("proposal_utc") != proposal["utc"]
                    or not _text(row.get("reason")) or not _text(row.get("evidence"))):
                raise ValueError("rejection must bind the current proposal and its failing evidence")
            key = proposal["finding"]
            findings[key].update(disposition="needs_new_lead", rejection=row["evidence"])
            proposal = tested = landed = None
    for finding in findings.values():
        for slot, signals in finding["witnesses"].items():
            required[slot].difference_update(signals)
    uncovered = {slot: sorted(signals) for slot, signals in required.items() if signals}
    return recorded, findings, proposal, tested, landed, uncovered


def _tested_candidate(tested, base):
    if tested is None or tested.get("parent") != base:
        return None
    checks = tested.get("checks")
    if not isinstance(checks, dict):
        return None
    unit_tests, acceptance = checks.get("pytest"), checks.get("acceptance")
    if (isinstance(unit_tests, dict)
            and type(unit_tests.get("exit")) is int and unit_tests["exit"] == 0
            and isinstance(acceptance, dict) and acceptance.get("prediction") is True
            and acceptance.get("controls") is True and _text(acceptance.get("evidence"))):
        return tested.get("candidate_sha")
    return None


def _matching_landing(row, tested):
    # The operator verifies ancestry, the equivalent tree and the exact green PR
    # outside this offline journal reader; evidence references that private receipt.
    if (tested is None
            or not all(_text(row.get(key)) and row[key] == tested.get(key)
                       for key in ("proposal_utc", "candidate_sha", "parent"))
            or not _text(row.get("landing_sha")) or not _text(row.get("evidence"))):
        return False
    pr = _web_url(row.get("pr"), {"https"})
    return pr is not None and bool(re.search(r"/(?:pulls?|merge_requests|pr)/[1-9][0-9]*$", pr.path))


def _unreviewed_blockers(ambiguous, records):
    """Only resolve acknowledged comparisons between known, same-stage blockers."""
    for row in records:
        if row["kind"] != "blocker_reviewed":
            continue
        if "reference_pass" in row:
            reference, slot = row["reference_pass"], row.get("slot")
            if (type(reference) is int and reference in ambiguous and type(slot) is int
                    and row.get("outcome") in ("progress", "no_progress") and _text(row.get("evidence"))):
                ambiguous[reference].discard(slot)
        elif (isinstance(row.get("evidence"), dict)
              and not any(key in row for key in ("outcome", "slot"))):
            # Older progress receipts covered the named slot across both references.
            reviewed = {slot for slots in ambiguous.values() for slot in slots
                        if _text(row["evidence"].get(str(slot)))}
            for slots in ambiguous.values():
                slots.difference_update(reviewed)
    return {reference: sorted(slots) for reference, slots in ambiguous.items() if slots}


def _replay_prediction(records, prior, number, release):
    """Bind the replay to the qualified landing recorded before its pass started."""
    prior_records = []
    for row in records:
        if row["kind"] == "pass_started" and row["pass"] == number:
            break
        if row.get("pass") == number - 1 and row.get("release") == prior["release"]:
            prior_records.append(row)
    _, _, proposal, tested, landed, uncovered = _investigation(prior_records, prior["settled"])
    if (landed is None or landed["landing_sha"] != release or uncovered
            or not _text(_tested_candidate(tested, landed["parent"]))):
        return None
    return {"proposal_utc": proposal["utc"], "candidate_sha": landed["candidate_sha"],
            "finding": proposal["finding"], "prediction": proposal["prediction"]}


def next_loop_action(campaign, records, *, live_release) -> dict:
    """Choose the next checkpoint from durable state; never authorize a click or deploy."""
    records = list(records)
    passes = replay_journal(campaign, records)
    members = campaign["slots"]
    measured_releases = [p["release"] for p in passes]
    checkpoint = _work_checkpoint(records, measured_releases or [campaign["baseline_release"]])
    if not passes:
        if checkpoint is not None:
            return {**checkpoint, "pass": 0}
        action = "preflight_baseline" if live_release == campaign["baseline_release"] else "verify_release"
        return {"action": action, "pass": 0}

    number = len(passes) - 1
    current = passes[-1]
    release = current["release"]
    active = current["admitted"].keys() - current["settled"].keys()

    def step(action, **details):
        return {"action": action, "pass": number, "release": release, **details}

    if current["pending"]:
        return step("reconcile_click", slots=sorted(current["pending"]), observe=sorted(active))

    own = [r for r in records if r.get("pass") == number and r.get("release") == release]
    references = (0, number - 1) if number > 1 else (0,) if number else ()

    def restored_base():
        recovery = next((r for r in reversed(own) if r["kind"] == "regression_handled"), {})
        restored = recovery.get("restored_release")
        if (any(recovery.get("known_good") == passes[n]["release"] for n in references)
                and _text(restored) and restored != release and _text(recovery.get("evidence"))):
            return restored
        return None

    slot = len(current["intents"]) + 1
    if current["stopped"] or slot <= len(members):
        # A partial regression stops admission, not observation or recovery.
        lost = sorted({n for n, row in current["settled"].items() for ref in references
                       if _earlier_blocker(passes[ref]["settled"][n], row)
                       or any(was is True and row.get("checks", {}).get(check) is False
                              for check, was in passes[ref]["settled"][n]["checks"].items())})
        if lost:
            if active:
                return step("await_settlement", slots=sorted(active), regression=lost)
            restored = restored_base()
            if restored is None:
                return step("handle_regression", slots=lost)
            if live_release != restored:
                return step("verify_release", base=restored)
        if current["stopped"] and active:
            return step("await_settlement", slots=sorted(active))
        if current["reuse_review_missing"]:
            return step("reconcile_evidence", missing_reuse_review=current["reuse_review_missing"],
                        observe=sorted(active))
        if current["stopped"] or lost:
            return step("checkpoint_stopped")
        if checkpoint is not None:
            return step("await_settlement", slots=sorted(active)) if active else step(**checkpoint)
        if live_release != release:
            return step("verify_release", observe=sorted(active))
        if active and (slot - 1) % 5 == 0:
            return step("await_settlement", slots=sorted(active))
        return step("preflight_slot", slot=slot, observe=sorted(active))
    if active:
        return step("await_settlement", slots=sorted(active))

    settled = current["settled"].values()
    result = assess_pass(members, settled, release=release)
    if result["state"] != "ready":
        return step("reconcile_evidence")
    comparisons = [
        (ref, assess_pass(members, settled, release=release,
                          previous=passes[ref]["settled"].values()))
        for ref in references
    ]
    lost = sorted({r["slot"] for _, pair in comparisons for r in pair["rows"]
                   if r.get("verdict") == "regressed"})
    base = restored_base() if lost else release
    if base is None:
        return step("handle_regression", slots=lost)
    if current["reuse_review_missing"]:
        return step("reconcile_evidence", missing_reuse_review=current["reuse_review_missing"])
    ambiguous = {}
    for reference, pair in comparisons:
        for r in pair["rows"]:
            if r.get("verdict") == "inconclusive":
                slot = r["slot"]
                first = _frontier(passes[reference]["settled"][slot])
                second = _frontier(current["settled"][slot])
                if r["reasons"] != [_CHANGED_BLOCKER] or first is None or first != second:
                    return step("reconcile_evidence", slot=slot)
                ambiguous.setdefault(reference, set()).add(slot)
    unreviewed = _unreviewed_blockers(ambiguous, own) if ambiguous else {}
    if unreviewed:
        return step("explain_changed_blocker", references=unreviewed,
                    slots=sorted({slot for slots in unreviewed.values() for slot in slots}))
    if number and not lost:
        try:
            prediction = _replay_prediction(records, passes[-2], number, release)
        except ValueError as exc:
            return step("reconcile_evidence", reason=str(exc))
        if prediction and not any(
            row["kind"] == "replay_assessed"
            and all(row.get(key) == prediction[key] for key in ("proposal_utc", "candidate_sha"))
            and row.get("outcome") in ("validated", "not_met", "unwitnessed")
            and _text(row.get("evidence"))
            for row in own
        ):
            return step("assess_replay_prediction", **prediction)
    if number >= campaign["replay_limit"]:
        return step("close_authorization")
    if checkpoint is not None:
        return step(**checkpoint)

    try:
        recorded, findings, proposal, tested, landed, uncovered = _investigation(own, current["settled"])
    except ValueError as exc:
        return step("reconcile_evidence", reason=str(exc))
    open_findings = [key for key, finding in findings.items() if finding["disposition"] == "open"]
    candidate = _tested_candidate(tested, base) if not uncovered else None
    if _text(candidate) and candidate != base and candidate not in measured_releases:
        landing = landed["landing_sha"] if landed is not None else None
        if landing is not None and landing != base and landing not in measured_releases:
            if live_release == landing:
                return step("preflight_replay", next_pass=number + 1, candidate=landing, base=base)
            if live_release == base:
                return step("guarded_deploy", next_pass=number + 1, candidate=landing, base=base)
        elif live_release == base:
            return step("open_main_pr", next_pass=number + 1, candidate=candidate, base=base)
    if live_release != base:
        return step("verify_release", base=base)
    if not recorded or uncovered:
        return step("investigate_and_propose", next_pass=number + 1, base=base,
                    findings=open_findings, uncovered_witnesses=uncovered)
    if proposal is not None:
        return step("test_candidate", next_pass=number + 1, base=base, finding=proposal["finding"])
    if open_findings:
        return step("investigate_and_propose", next_pass=number + 1, base=base,
                    findings=open_findings)
    rejected = [key for key, finding in findings.items() if finding["disposition"] == "needs_new_lead"]
    if rejected:
        return step("investigate_rejected_findings", base=base, findings=rejected)
    blocked = {key: finding["resume_when"] for key, finding in findings.items()
               if finding["disposition"] == "blocked"}
    if blocked:
        return step("await_investigation_dependency", findings=blocked)
    return step("close_no_supported_fix")


if __name__ == "__main__":
    root, release = Path(sys.argv[1]), sys.argv[2]
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    with (root / "timeline.jsonl").open(encoding="utf-8") as journal:
        print(json.dumps(next_loop_action(manifest, map(json.loads, journal), live_release=release)))
