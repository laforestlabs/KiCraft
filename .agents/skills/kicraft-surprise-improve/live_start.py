"""Live-only startup for the surprise cohort, under the runbook's persistent lock."""
from __future__ import annotations

import argparse
from contextlib import closing
import datetime as dt
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sqlite3
import stat
import subprocess
import sys
import tempfile

from cohort import (
    DEFAULT_REPLAY_LIMIT,
    SETTLED_STATUSES,
    _read_private_json,
    admission_issues,
    assess_pass,
    check_operator_credential_path,
    live_dispatch_issues,
    load_operator_settings,
    replay_journal,
    select_briefs,
)

_DRIVE_EMAIL = "ui-drive@kicraft-test.dev"
_PUBLIC_ORIGIN = "https://kicraft.io"
_NEW_WINDOW = dt.timedelta(hours=8)
_REPORT_WINDOW = dt.timedelta(hours=8, minutes=30)
_PROFILE_ENV = "KICRAFT_SURPRISE_OPERATOR_SETTINGS"
_CREDENTIAL_ENV = "KICRAFT_SURPRISE_CREDENTIAL_PATH"
_LAUNCH = "launch.json"
_LAUNCH_FIELDS = {
    "started_utc", "count", "replay_limit", "invocation", "operator_settings_path",
    "operator", "launch_path",
}
_APPROVAL_FIELDS = {"campaign_budget_usd", "actions"}
_LIVE_ACTIONS = {"design", "main_pr", "guarded_deploy", "forward_revert"}


def _utc_now():
    return dt.datetime.now(dt.timezone.utc)


def _debug_dir():
    return Path.home() / ".kicraft" / "debug"


def _absolute(value, label):
    try:
        path = Path(value).expanduser()
    except RuntimeError:
        raise ValueError(f"{label} path {value!r} uses an unknown home directory") from None
    if not path.is_absolute() or "\0" in str(path):
        raise ValueError(f"{label} path {value!r} must be an absolute file path")
    return path  # Keep the final component intact for O_NOFOLLOW.


def _private_path(explicit, variable):
    value = explicit if explicit is not None else os.environ.get(variable)
    return _absolute(value, variable) if value is not None else None


def _profile_candidate():
    return _debug_dir() / "surprise-improve-operator.json"


def _credential_candidate():
    return _private_path(None, _CREDENTIAL_ENV) or _debug_dir() / "live-cred.json"


def candidate_paths():
    """List candidate paths, without loading service settings or inspecting the files."""
    checkout = Path.cwd()
    home_data = Path.home() / ".kicraft"
    debug = _debug_dir()

    def candidate(var, default):
        # As with Settings, service path overrides are relative to the service CWD.
        return str(checkout / os.environ.get(var, str(default)))

    return dict(
        checkout=str(checkout), python=str(checkout / ".venv/bin/python"),
        debug_dir=str(debug), lock=str(debug / "kicraft-surprise-improve.lock"),
        operator_settings_candidate=str(_private_path(None, _PROFILE_ENV) or _profile_candidate()),
        credential_candidate=str(_credential_candidate()),
        web_log_candidate=candidate("KICRAFT_WEB_LOG", "logs/kicraft_web.log"),
        worker_log_candidate=candidate("KICRAFT_BUILD_WORKER_LOG", "logs/kicraft_build_worker.log"),
        users_db_candidate=candidate("KICRAFT_USERS_DB", home_data / "accounts.db"),
        ledger_candidate=candidate("KICRAFT_SPEND_LEDGER", home_data / "spend_ledger.db"),
        projects_candidate=candidate("KICRAFT_PROJECTS_DIR", home_data / "projects"),
    )


def _present(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _selected_profile(explicit=None):
    nominated = _private_path(explicit, _PROFILE_ENV)
    if nominated is not None:
        return nominated
    conventional = _profile_candidate()
    return conventional if _present(conventional) else None


def _external_operator(path):
    try:
        return load_operator_settings(path)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"operator settings at {path}: {exc}; the selected profile must be a regular, "
            "non-symlink file owned by the service user with mode 0600 and valid policy fields"
        ) from None


def _require_authority(operator, frozen, source, *, now=None):
    if issues := live_dispatch_issues(operator, frozen=frozen, now=_utc_now() if now is None else now):
        raise ValueError(f"{source}: {issues[0]}")


def _scope(count, replay_limit):
    if type(count) is not int or count < 1:
        raise ValueError("brief count must be a positive integer")
    if type(replay_limit) is not int or not 0 <= replay_limit <= DEFAULT_REPLAY_LIMIT:
        raise ValueError(f"replay limit must be an integer in 0..{DEFAULT_REPLAY_LIMIT}")
    return (f"Use kicraft-surprise-improve live for {count} briefs; "
            f"up to {replay_limit} whole-cohort improvement replays")


def _budget_amount(value, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError("campaign dollar amounts must be finite numbers")
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise ValueError("campaign funding requires a positive finite cap and nonnegative finite budget")
    return amount


def _funding(launch, cap, unsubmitted, *, passes=()):
    """Reserve complete passes at full cap and count every durable click intent."""
    if "campaign_budget_usd" not in launch:
        return None
    budget, count = launch["campaign_budget_usd"], launch["count"]
    cap_num, cap_den = _budget_amount(cap, positive=True).as_integer_ratio()
    budget_num, budget_den = _budget_amount(budget).as_integer_ratio()
    # Integer ratios avoid rounding across a pass boundary.
    affordable = (budget_num * cap_den) // (budget_den * cap_num)
    limit = min(launch["replay_limit"], affordable // count - 1)
    used = sum(len(row["intents"]) for row in passes)
    if limit < 0 or used + unsubmitted > (1 + limit) * count:
        raise ValueError("campaign budget cannot fund the whole pass with its existing reservations")
    return dict(campaign_budget_usd=budget, replay_limit=limit, used_intents=used)


def _check_actions(actions):
    if (not isinstance(actions, list) or any(not isinstance(action, str) for action in actions)
            or not {"design"} <= set(actions) <= _LIVE_ACTIONS or len(actions) != len(set(actions))):
        raise ValueError("approval actions must include design and only distinct supported live actions")


def _timestamp(value, label):
    try:
        if isinstance(value, str):
            stamp = dt.datetime.fromisoformat(value.removesuffix("Z") + "+00:00"
                                              if value.endswith("Z") else value)
            if stamp.utcoffset() == dt.timedelta(0):
                return stamp
    except ValueError:
        pass
    raise ValueError(f"{label} must be a UTC-aware timestamp")


def _builtin_loopback():
    try:
        port = int(os.environ.get("KICRAFT_WEB_PORT", "8080"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise ValueError("serving KICRAFT_WEB_PORT must be an integer in 1..65535") from None
    return f"http://127.0.0.1:{port}"


def _builtin_operator(start, launch_path):
    return dict(
        account_email=_DRIVE_EMAIL, credential_path=str(_credential_candidate()),
        public_origin=_PUBLIC_ORIGIN, loopback_origin=_builtin_loopback(),
        authorization_ref=f"{launch_path}#invocation",
        stop_new_utc=(start + _NEW_WINDOW).isoformat(),
        end_utc=(start + _REPORT_WINDOW).isoformat(),
    )


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    _sync_dir(path.parent)


def _encode(record):
    return (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def prepare(*, campaign_budget_usd, actions=("design",), count=5, replay_limit=DEFAULT_REPLAY_LIMIT,
            settings_path=None, stop_new_utc=None, end_utc=None) -> Path:
    invocation = _scope(count, replay_limit)
    _budget_amount(campaign_budget_usd)
    actions = list(actions)
    _check_actions(actions)
    start = _utc_now()
    source = _selected_profile(settings_path)
    debug = _debug_dir().resolve()
    operator = (_external_operator(source) if source is not None
                else _builtin_operator(start, debug / _LAUNCH))
    for key, bound in (("stop_new_utc", stop_new_utc), ("end_utc", end_utc)):
        if bound is None:
            continue
        supplied = _timestamp(bound, key)
        if source is not None and operator[key] != bound:
            raise ValueError(f"approved {key} does not match the selected external profile")
        if supplied > _timestamp(operator[key], key):
            raise ValueError(f"approved {key} cannot extend the built-in window")
        operator[key] = bound
    _require_authority(operator, operator, source or "built-in live settings", now=start)
    check_operator_credential_path(operator)

    prefix = f"surprise-improve-{start:%Y%m%dT%H%M%SZ}-"
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=debug))
    launch_path = str(root / _LAUNCH)
    if source is None:
        operator["authorization_ref"] = f"{launch_path}#invocation"
    _write_new(root / _LAUNCH, _encode(dict(
        started_utc=start.isoformat(), count=count, replay_limit=replay_limit, invocation=invocation,
        operator_settings_path=str(source) if source is not None else None,
        operator=operator, launch_path=launch_path,
        campaign_budget_usd=campaign_budget_usd, actions=actions,
    )))
    _sync_dir(debug)
    return root


def _read_at(path, label):
    try:
        return _read_private_json(path, label)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from None


def load_live_start(root, *, manifest=None, settings_path=None, approved_sha256=None,
                    action="design", now=None) -> dict:
    """Rebind the selected live action to corroborated approval and the original launch."""
    if action not in _LIVE_ACTIONS:
        raise ValueError("unsupported live action")
    now = _utc_now() if now is None else now
    supplied = Path(root)
    root = supplied.resolve()
    path = root / _LAUNCH
    if manifest is not None:
        if not isinstance(manifest, dict) or manifest.get("protocol") != "cohort-v1":
            raise ValueError(f"{root}: expected a frozen cohort-v1 campaign")
        _scope(manifest.get("count"), manifest.get("replay_limit"))
        _timestamp(manifest.get("started_utc"), "frozen start")
        if action != "design" and "approval_sha256" not in manifest:
            raise ValueError("legacy campaign has no approval for publication, deployment or recovery")
        if ("launch_path" not in manifest and "approval_sha256" not in manifest
                and not _present(path)):
            source = _selected_profile(settings_path)
            if source is None:
                raise ValueError(f"{root}: legacy resume requires the original external operator "
                                 f"profile (explicit, {_PROFILE_ENV}, or {_profile_candidate()})")
            operator = _external_operator(source)
            _require_authority(operator, manifest.get("operator"), source, now=now)
            return dict(count=manifest["count"], replay_limit=manifest["replay_limit"],
                        started_utc=manifest["started_utc"], operator=operator,
                        operator_settings_path=str(source), launch_path=None)
        if manifest.get("launch_path") != str(path):
            raise ValueError(f"{path}: does not match the frozen launch path")
    elif _present(root / "campaign.json"):
        raise ValueError(f"{root}: already frozen; use resume, not new preflight or freeze")

    launch = _read_at(path, "launch receipt")
    if (not isinstance(launch, dict) or launch.keys() not in (_LAUNCH_FIELDS, _LAUNCH_FIELDS | _APPROVAL_FIELDS)
            or launch["launch_path"] != str(path)):
        raise ValueError(f"{path}: incomplete launch receipt or wrong campaign directory")
    invocation = _scope(launch["count"], launch["replay_limit"])
    start = _timestamp(launch["started_utc"], "launch start")
    if launch["invocation"] != invocation:
        raise ValueError(f"{path}: launch scope does not match its invocation")
    bounded = "campaign_budget_usd" in launch
    if bounded:
        directory = root.stat()
        if (root != supplied or directory.st_uid != os.getuid()
                or stat.S_IMODE(directory.st_mode) != 0o700):
            raise ValueError(f"{path}: select the exact UID-owned mode 0700 launch directory")
        _budget_amount(launch["campaign_budget_usd"])
        _check_actions(launch["actions"])
        if sha256(_encode(launch)).hexdigest() != approved_sha256:
            raise ValueError(f"{path}: launch does not match independently corroborated approval")
        if action not in launch["actions"]:
            raise ValueError(f"{path}: requested action is outside the original approval")
    elif manifest is None:
        raise ValueError(f"{path}: unfrozen legacy launch has no bounded approval")
    if manifest is not None:
        if (any(launch[key] != manifest.get(key) for key in ("operator", "started_utc", "count"))
                or bounded != ("approval_sha256" in manifest)):
            raise ValueError(f"{path}: launch does not match the frozen campaign authorization")
        if bounded:
            if (manifest["approval_sha256"] != approved_sha256
                    or manifest.get("campaign_budget_usd") != launch["campaign_budget_usd"]):
                raise ValueError(f"{path}: launch does not match the frozen campaign approval and budget")
            settings = manifest.get("settings")
            if not isinstance(settings, dict):
                raise ValueError(f"{path}: missing frozen project cap")
            funding = _funding(launch, settings.get("project_llm_budget_usd"), launch["count"])
            if manifest["replay_limit"] != funding["replay_limit"]:
                raise ValueError(f"{path}: funded replay limit differs from the freeze")
        elif launch["replay_limit"] != manifest["replay_limit"]:
            raise ValueError(f"{path}: launch does not match the frozen campaign authorization")

    recorded = launch["operator_settings_path"]
    if settings_path is not None and str(_absolute(settings_path, "operator settings")) != recorded:
        raise ValueError(f"{path}: an explicit profile may only identify the recorded external source")
    operator = launch["operator"]
    if recorded is not None:
        if not isinstance(recorded, str) or not Path(recorded).is_absolute():
            raise ValueError(f"{path}: launch must name an absolute external source")
        _require_authority(_external_operator(recorded), operator, recorded, now=now)
    else:
        _require_authority(operator, operator, path, now=now)
        if operator["authorization_ref"] != f"{path}#invocation":
            raise ValueError(f"{path}: built-in authorization must refer to this invocation")
        if bounded and (operator["account_email"] != _DRIVE_EMAIL or operator["public_origin"] != _PUBLIC_ORIGIN
                        or operator["loopback_origin"] != _builtin_loopback()):
            raise ValueError(f"{path}: built-in approval must bind the dedicated account and serving origins")
        if bounded and (_timestamp(operator["stop_new_utc"], "dispatch cutoff") > start + _NEW_WINDOW
                        or _timestamp(operator["end_utc"], "reporting deadline") > start + _REPORT_WINDOW):
            raise ValueError(f"{path}: built-in approval cannot extend the launch window")
    if now < start:
        raise ValueError(f"{path}: launch start has not arrived")
    return launch


def _read_only(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def preflight(root, release, mode, number=None, *, settings_path=None, approved_sha256=None) -> dict:
    """Read-only snapshot; caller must verify the serving identity and environment."""
    from kicraft.server.accounts import TIERS
    from kicraft.server.config import LEGAL_VERSION, Settings
    from kicraft.server.spend_guard import _kill_switch_engaged, _today_start_iso

    if not release.strip():
        raise ValueError("verified serving release is required")
    if mode == "new":
        if number is not None:
            raise ValueError("new preflight takes no pass index")
    elif mode not in {"next", "pass"} or type(number) is not int or number < 0:
        raise ValueError("next/pass preflight requires a nonnegative pass index")
    root = Path(root)
    campaign_path = root / "campaign.json"
    campaign = None if mode == "new" else _read_at(campaign_path, "frozen campaign")
    if mode != "new" and not isinstance(campaign, dict):
        raise ValueError(f"{campaign_path}: expected a frozen cohort-v1 campaign")
    launch = load_live_start(root, manifest=campaign, settings_path=settings_path, approved_sha256=approved_sha256)
    operator = launch["operator"]
    check_operator_credential_path(operator)
    issues = []

    s = Settings.from_env()
    keys = """design_profile model backend provider_order provider_allow_fallbacks
              escalation_profile provider_fallback_profile max_price_prompt max_price_completion
              max_tokens_per_call design_reasoning_tokens reasoning_max_tokens design_temperature
              reasoning_repeat_window reasoning_repeat_threshold serialization_max_tokens
              serialization_retries serialization_escape_temperature stage_output_limits
              llm_max_retries review_model review_provider_order review_reasoning_tokens
              review_reasoning_effort review_max_tokens review_max_price_prompt review_max_price_completion
              review_reasoning_max_tokens review_wall_stall_s enable_draft_audit draft_audit_model
              enable_name_reconciliation enable_core_defaults stage_semantics contract_ladder
              project_llm_budget_usd daily_usd_ceiling total_usd_ceiling""".split()
    settings = json.loads(json.dumps({field: getattr(s, field) for field in keys}, allow_nan=False))
    p, daily, total = s.project_llm_budget_usd, s.daily_usd_ceiling, s.total_usd_ceiling
    current, passes = None, ()
    if campaign is None:
        number = unsubmitted = launch["count"]
    else:
        with (root / "timeline.jsonl").open(encoding="utf-8") as journal:
            passes = replay_journal(campaign, map(json.loads, journal))
        slots = campaign["slots"]
        if len(slots) != campaign["count"] or not 0 <= number <= campaign["replay_limit"]:
            raise ValueError("campaign membership or funded pass missing")
        if settings != campaign["settings"]:
            issues.append("effective settings differ from the frozen campaign")
        for slot in slots:
            data = (root / f'brief-{slot["slot"]:02d}' / "brief.txt").read_bytes()
            if (sha256(data).hexdigest() != slot["brief_sha256"]
                    or type(slot["auto_default_questions"]) is not bool):
                issues.append(f'corrupt frozen input or settings for slot {slot["slot"]}')
        if mode == "next":
            if number != len(passes):
                raise ValueError("pass already started or out of order")
            if passes:
                prior = passes[-1]
                if (prior["stopped"] or prior["pending"]
                        or assess_pass(slots, prior["settled"].values(),
                                       release=prior["release"])["state"] != "ready"):
                    issues.append("preceding pass is not complete and coherent")
            elif release != campaign["baseline_release"]:
                issues.append("wrong baseline release")
            unsubmitted = len(slots)
        else:
            if not passes or number != len(passes) - 1:
                raise ValueError("requested pass is not the current pass")
            current = passes[-1]
            if current["release"] != release or current["stopped"]:
                issues.append("wrong serving release or pass stopped")
            unsubmitted = len(slots) - len(current["intents"])
        if passes and passes[-1]["reuse_review_missing"]:
            missing = ", ".join(str(slot) for slot in passes[-1]["reuse_review_missing"])
            issues.append(f"paired circuit reuse review missing for settled slots: {missing}")

    frozen_cap = p if campaign is None else campaign["settings"]["project_llm_budget_usd"]
    funding = _funding(launch, frozen_cap, unsubmitted, passes=passes)
    for origin, path, loopback in ((operator["loopback_origin"], "/healthz", True),
                                   (operator["public_origin"], "/healthz", False),
                                   (operator["public_origin"], "/login", False)):
        args = ["curl", "--disable", "-sS", "--max-time", "5", "--write-out", "%{http_code}"]
        if loopback:
            args += ["--noproxy", "*"]
        if path == "/login":
            args += ["--output", "/dev/null"]
        probe = subprocess.run(args + ["--", origin + path], capture_output=True, check=False)
        expected = b"ok\n200" if path == "/healthz" else b"200"
        if probe.returncode or probe.stdout != expected:
            raise ValueError(f"required service check failed: {origin}{path}")

    running, admitted, active_runs = set(), set(), []
    pending = current["pending"] if current else set()
    active_usage = []
    now = _utc_now()
    with closing(_read_only(s.users_db_path)) as a, closing(_read_only(s.ledger_path)) as l:
        a.execute("BEGIN")
        l.execute("BEGIN")
        matches = a.execute("""SELECT id,tier,role,email_verified,tier_expires_at,
                                      accepted_terms_version,billing_deleting
                               FROM users WHERE email = :email COLLATE BINARY""",
                            {"email": operator["account_email"]}).fetchall()

        def setting(key):
            row = a.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
            return row[0] if row is not None else None

        beat = setting("build_worker_heartbeat")
        support = setting("support.auto_investigate_errors") == "1"
        uid = remaining = tier = None
        if campaign and (len(matches) != 1 or matches[0]["id"] != campaign["user_id"]):
            issues.append("resolved owner differs from the frozen campaign")
        if len(matches) != 1:
            issues.append("dedicated account not uniquely resolved by exact email")
        else:
            u = matches[0]
            uid, tier = u["id"], u["tier"]
            expiry = u["tier_expires_at"]
            if (u["role"] != "user" or not u["email_verified"] or u["billing_deleting"]
                    or tier not in ("pro", "max")
                    or (expiry and dt.datetime.fromisoformat(expiry) <= now)):
                issues.append("account is not an eligible verified private-project user")
            if u["accepted_terms_version"] != LEGAL_VERSION:
                issues.append("current account consent is missing")
            if tier in ("pro", "max"):
                quota = TIERS[tier]
                cutoff = (now - dt.timedelta(days=quota["window_days"])).isoformat()
                used = a.execute("""SELECT COUNT(*) FROM projects WHERE user_id=:uid
                        AND status IN ('running','ok','review_required','awaiting_input')
                        AND created_at >= :cutoff""", {"uid": uid, "cutoff": cutoff}).fetchone()[0]
                remaining = max(0, quota["limit"] - used)
            running = {tuple(row) for row in a.execute(
                """SELECT user_id,id,attempt_generation FROM projects WHERE user_id=? AND status='running'
                   UNION SELECT user_id,project_id,attempt_generation FROM build_jobs
                   WHERE user_id=? AND status IN ('queued','running')""", (uid, uid)
            )}
            if current and uid == campaign["user_id"]:
                for slot, binding in current["admitted"].items():
                    pid, gen, rid = (binding[k] for k in ("project_id", "attempt_generation", "run_id"))
                    key = (uid, pid, gen)
                    row = a.execute("""SELECT attempt_generation,board_code,brief,is_public,
                                              auto_default_questions,status,dir_path
                                       FROM projects WHERE user_id=? AND id=?""", (uid, pid)).fetchone()
                    if (row is None or row["attempt_generation"] != gen or row["is_public"] != 0
                            or row["board_code"] != binding["board_code"]
                            or row["auto_default_questions"] != slots[slot - 1]["auto_default_questions"]
                            or sha256(row["brief"].encode("utf-8")).hexdigest() != binding["brief_sha256"]):
                        issues.append(f"admission identity no longer matches owner row for slot {slot}")
                        continue
                    workspace = Path(row["dir_path"] or s.projects_dir / str(uid) / str(pid))
                    with (workspace / "provenance.jsonl").open(encoding="utf-8") as provenance:
                        start = json.loads(provenance.readline())
                    if (start.get("kind") != "run_started" or start.get("run_id") != rid
                            or start.get("mode") != "design"):
                        issues.append(f"unbound run journal for slot {slot}")
                        continue
                    settled = current["settled"].get(slot)
                    if settled:
                        if (key in running or settled["settled"] is not True
                                or row["status"] not in SETTLED_STATUSES or row["status"] != settled["status"]):
                            issues.append(f"settlement no longer corroborated for slot {slot}")
                        continue
                    admitted.add(key)
                    active_runs.append(rid)

        exposure_filter = "state IN ('reserved','uncertain')"
        invalid = "typeof({column}) NOT IN ('integer','real') OR {column}<0"
        if (l.execute("SELECT 1 FROM spend WHERE " + invalid.format(column="cost_usd") + " LIMIT 1").fetchone()
                or l.execute(f"SELECT 1 FROM provider_exposure WHERE {exposure_filter} AND ("
                             + invalid.format(column="ceiling_usd") + ") LIMIT 1").fetchone()):
            issues.append("invalid ledger amount")
        billed_total, billed_day = l.execute("""SELECT COALESCE(SUM(cost_usd),0),
             COALESCE(SUM(CASE WHEN ts>=? THEN cost_usd ELSE 0 END),0) FROM spend""",
             (_today_start_iso(),)).fetchone()
        exposure = dict(l.execute("SELECT state, SUM(ceiling_usd) FROM provider_exposure "
                                  f"WHERE {exposure_filter} GROUP BY state"))
        for rid in active_runs:
            billed = l.execute("""SELECT COALESCE(SUM(cost_usd),0) FROM spend WHERE
                CASE WHEN json_valid(meta) THEN json_extract(meta,'$.run_id') END=?""", (rid,)).fetchone()[0]
            exposed = l.execute(f"""SELECT COALESCE(SUM(ceiling_usd),0) FROM provider_exposure
                                    WHERE {exposure_filter} AND run_id=?""", (rid,)).fetchone()[0]
            active_usage.append((billed, exposed))

    now = _utc_now()
    beat_age = (now - dt.datetime.fromisoformat(beat)).total_seconds() if beat else None
    kill = _kill_switch_engaged(s)
    if kill:
        issues.append("live kill switch engaged")
    if support:
        issues.append("support auto-investigation may separately bill headless agents")
    if beat_age is None or not 0 <= beat_age <= 15:
        issues.append("missing or stale build worker heartbeat")
    issues.extend(admission_issues(running=running, admitted=admitted, pending_intents=pending,
        remaining=remaining, unsubmitted=unsubmitted, cap=p, active_usage=active_usage,
        billed_day=billed_day, billed_total=billed_total, exposure=sum(exposure.values()),
        daily=daily, total=total))
    free = {}
    for name, path in [("projects", s.projects_dir), ("evidence", root)]:
        row = subprocess.check_output(["df", "-B1", "--output=avail", "--", str(path)], text=True)
        free[name] = int(row.splitlines()[-1].strip())
        if free[name] < 8 * 1024**3:
            issues.append(f"{name} filesystem below 8 GiB free")
    if not issues:
        try:
            if campaign is not None and _read_at(campaign_path, "frozen campaign") != campaign:
                raise ValueError(f"{campaign_path}: frozen campaign changed during preflight")
            if load_live_start(root, manifest=campaign, settings_path=settings_path,
                               approved_sha256=approved_sha256) != launch:
                raise ValueError(f"{root}: launch or selected policy changed during preflight")
        except ValueError as exc:
            issues.append(str(exc))
    report = dict(utc=now.isoformat(), release=release, mode=mode, number=number,
        operator=operator, uid=uid, tier=tier, remaining=remaining, unsubmitted=unsubmitted,
        running=sorted(running), admitted=sorted(admitted), pending_intents=sorted(pending),
        settings=settings, billed_day=billed_day, billed_total=billed_total, exposure=exposure,
        heartbeat=beat, heartbeat_age_s=beat_age, kill_switch=kill,
        support_auto_investigate=support, free_bytes=free, blockers=issues,
        effective_paths={key: str(path.resolve()) for key, path in (
            ("users_db", s.users_db_path), ("ledger", s.ledger_path), ("projects", s.projects_dir),
        )})
    if launch["launch_path"] is not None:
        report["launch_path"] = launch["launch_path"]
    if funding is not None:
        report.update(funding=funding, approval_sha256=approved_sha256)
    return report


def freeze(root, snapshot, release, *, approved_sha256=None) -> None:
    from kicraft.server.examples import BRIEF_SEED_MODULO

    root = Path(root)
    launch = load_live_start(root, approved_sha256=approved_sha256)
    pre = _read_at(snapshot, "preflight snapshot")
    count, operator = launch["count"], launch["operator"]
    if (not isinstance(pre, dict) or pre.get("blockers") != [] or pre.get("mode") != "new"
            or not release.strip() or pre.get("release") != release
            or type(pre.get("number")) is not int or pre["number"] != count
            or pre.get("launch_path") != launch["launch_path"] or pre.get("operator") != operator
            or pre.get("approval_sha256") != approved_sha256
            or type(pre.get("uid")) is not int or pre["uid"] < 1
            or not isinstance(pre.get("settings"), dict)):
        raise ValueError(f"{snapshot}: matching successful new preflight required for this launch")
    funding = _funding(launch, pre["settings"].get("project_llm_budget_usd"), count)
    if pre.get("funding") != funding:
        raise ValueError(f"{snapshot}: campaign funding differs from the new preflight")
    start = _timestamp(launch["started_utc"], "launch start")
    observed = _timestamp(pre.get("utc"), "preflight time")
    cutoff = _timestamp(operator["stop_new_utc"], "dispatch cutoff")
    if not start <= observed < cutoff or observed > _utc_now():
        raise ValueError(f"{snapshot}: preflight UTC is outside this launch's current window")

    selection = root / "selection-start.json"
    if _present(selection) or _present(root / "timeline.jsonl") or any(root.glob("brief-*")):
        raise ValueError(f"{root}: already started freezing; retain the recorded seed and inputs")
    first_seed = secrets.randbelow(BRIEF_SEED_MODULO)
    _write_new(selection, _encode(dict(first_seed=first_seed)))
    slots = select_briefs(first_seed, count)
    for member in slots:
        folder = root / f'brief-{member["slot"]:02d}'
        folder.mkdir(mode=0o700)
        brief = member.pop("brief")
        _write_new(folder / "brief.txt", brief.encode("utf-8"))
        member["auto_default_questions"] = True
    _write_new(root / "timeline.jsonl", b"")
    if load_live_start(root, approved_sha256=approved_sha256) != launch:
        raise ValueError(f"{root}: launch or selected policy changed during freeze")
    _write_new(root / "campaign.json", _encode(dict(
        protocol="cohort-v1", count=count, replay_limit=funding["replay_limit"], first_seed=first_seed,
        reuse_review="paired-v1", approval_sha256=approved_sha256,
        campaign_budget_usd=funding["campaign_budget_usd"],
        started_utc=launch["started_utc"], operator=operator, user_id=pre["uid"],
        settings=pre["settings"], baseline_release=release, slots=slots, launch_path=launch["launch_path"],
    )))


def _decimal(value):
    if not value.isascii() or not value.isdecimal():
        raise argparse.ArgumentTypeError("expected a nonnegative decimal integer")
    return int(value)


def _dollars(value):
    try:
        decimal = Decimal(value)
        number = float(decimal)
        if decimal.is_finite() and decimal >= 0 and decimal == Decimal(str(number)):
            return number
    except (InvalidOperation, ValueError, OverflowError):
        pass
    raise argparse.ArgumentTypeError("expected a nonnegative finite dollar amount without rounding")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paths", help="show unverified, non-secret candidate paths")
    start = commands.add_parser("prepare", help="create one private launch receipt")
    start.add_argument("--count", type=_decimal, default=5)
    start.add_argument("--replay-limit", type=_decimal, default=DEFAULT_REPLAY_LIMIT)
    start.add_argument("--operator-settings")
    start.add_argument("--campaign-budget-usd", type=_dollars, required=True)
    start.add_argument("--action", action="append", choices=sorted(_LIVE_ACTIONS))
    start.add_argument("--stop-new-utc")
    start.add_argument("--end-utc")
    check = commands.add_parser("preflight", help="read current live dispatch guards")
    check.add_argument("campaign", type=Path)
    check.add_argument("release")
    check.add_argument("mode", choices=("new", "next", "pass"))
    check.add_argument("index", type=_decimal, nargs="?")
    check.add_argument("--operator-settings")
    check.add_argument("--approved-sha256")
    seal = commands.add_parser("freeze", help="freeze briefs after a successful new preflight")
    seal.add_argument("campaign", type=Path)
    seal.add_argument("snapshot", type=Path)
    seal.add_argument("release")
    seal.add_argument("--approved-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "paths":
            print(json.dumps(candidate_paths()))
        elif args.command == "prepare":
            os.umask(0o077)
            print(prepare(count=args.count, replay_limit=args.replay_limit,
                          campaign_budget_usd=args.campaign_budget_usd, actions=args.action or ("design",),
                          settings_path=args.operator_settings, stop_new_utc=args.stop_new_utc,
                          end_utc=args.end_utc))
        elif args.command == "preflight":
            report = preflight(args.campaign, args.release, args.mode, args.index,
                               settings_path=args.operator_settings, approved_sha256=args.approved_sha256)
            print(json.dumps(report, indent=2))
            return int(bool(report["blockers"]))
        else:
            os.umask(0o077)
            freeze(args.campaign, args.snapshot, args.release, approved_sha256=args.approved_sha256)
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f"live_start {args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
