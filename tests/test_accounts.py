"""Tests for kicraft.server.accounts: hashing, users, tiers, and quota metering.

Pure stdlib + sqlite (no pcbnew, no network), so it runs fast anywhere.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3

import pytest

from account_fixtures import seed_project

from kicraft.server.accounts import (
    TIERS,
    AccountStore,
    grant_expiry,
    hash_password,
    is_admin,
    new_board_code,
    verify_password,
)


@pytest.fixture
def store(tmp_path):
    return AccountStore(tmp_path / "accounts.db", tmp_path / "projects")


def _backdate(store, project_id, days_ago):
    """Move a project's created_at into the past to exercise the quota window."""
    ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)).isoformat()
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE projects SET created_at=? WHERE id=?", (ts, project_id))


def _set_reset_times(store, *, created_secs_ago=None, expires_secs_from_now=None):
    """Rewrite every password_resets row's created_at / expires_at to a relative
    time, so tests can step past the cooldown or force a token to expire without
    sleeping. A negative expires_secs_from_now puts expiry in the past."""
    now = dt.datetime.now(dt.timezone.utc)
    sets, params = [], []
    if created_secs_ago is not None:
        sets.append("created_at=?")
        params.append((now - dt.timedelta(seconds=created_secs_ago)).isoformat())
    if expires_secs_from_now is not None:
        sets.append("expires_at=?")
        params.append((now + dt.timedelta(seconds=expires_secs_from_now)).isoformat())
    with sqlite3.connect(store.path) as conn:
        conn.execute(f"UPDATE password_resets SET {', '.join(sets)}", params)


def _set_verify_times(store, *, created_secs_ago=None, expires_secs_from_now=None):
    """Rewrite every email_verifications row's created_at / expires_at to a
    relative time, so tests can step past the cooldown or force a token to
    expire without sleeping. A negative expires_secs_from_now puts expiry in
    the past. Mirrors _set_reset_times."""
    now = dt.datetime.now(dt.timezone.utc)
    sets, params = [], []
    if created_secs_ago is not None:
        sets.append("created_at=?")
        params.append((now - dt.timedelta(seconds=created_secs_ago)).isoformat())
    if expires_secs_from_now is not None:
        sets.append("expires_at=?")
        params.append((now + dt.timedelta(seconds=expires_secs_from_now)).isoformat())
    with sqlite3.connect(store.path) as conn:
        conn.execute(f"UPDATE email_verifications SET {', '.join(sets)}", params)

# ---- password hashing -----------------------------------------------------

def test_password_roundtrip():
    h = hash_password("correct horse battery staple")
    assert h.startswith("scrypt$")
    assert verify_password("correct horse battery staple", h)
    assert not verify_password("wrong", h)


def test_verify_rejects_garbage():
    assert not verify_password("x", "not-a-hash")
    assert not verify_password("x", "")


# ---- users ----------------------------------------------------------------

def test_create_and_authenticate(store):
    u = store.create_user("Alice@Example.com", "pw123")
    assert u.email == "alice@example.com"  # normalized to lowercase
    assert u.tier == "free"
    got = store.authenticate("alice@example.com", "pw123")
    assert got is not None and got.id == u.id
    assert store.authenticate("alice@example.com", "nope") is None
    assert store.authenticate("ghost@example.com", "pw123") is None


def test_duplicate_email_rejected(store):
    store.create_user("bob@example.com", "pw")
    with pytest.raises(ValueError):
        store.create_user("BOB@example.com", "other")  # case-insensitive clash


def test_invalid_input_rejected(store):
    with pytest.raises(ValueError):
        store.create_user("not-an-email", "pw")
    with pytest.raises(ValueError):
        store.create_user("ok@e.st", "")  # empty password


def test_set_tier(store):
    store.create_user("carol@example.com", "pw")
    assert store.set_tier("carol@example.com", "pro").tier == "pro"
    with pytest.raises(ValueError):
        store.set_tier("carol@example.com", "platinum")  # unknown tier
    with pytest.raises(ValueError):
        store.set_tier("ghost@example.com", "pro")  # no such user


# ---- consent + data controls ----------------------------------------------

def test_consent_recorded_on_create(store):
    u = store.create_user("c@e.st", "pw",
                          accepted_terms_version="2026-06-04", allow_training=False)
    assert u.accepted_terms_version == "2026-06-04"
    assert u.accepted_terms_at is not None
    assert u.allow_training is False
    got = store.get_user(u.id)  # round-trips through the DB
    assert got.accepted_terms_version == "2026-06-04"
    assert got.allow_training is False


def test_consent_defaults_when_omitted(store):
    u = store.create_user("c2@e.st", "pw")
    assert u.accepted_terms_version is None  # so the re-consent gate fires
    assert u.accepted_terms_at is None
    assert u.allow_training is True  # training defaults on


def test_record_consent_stamps_version(store):
    u = store.create_user("r@e.st", "pw")  # signed up before this terms version
    assert store.get_user(u.id).accepted_terms_version is None
    store.record_consent(u.id, "2026-06-04")
    got = store.get_user(u.id)
    assert got.accepted_terms_version == "2026-06-04"
    assert got.accepted_terms_at is not None


def test_set_training_pref_toggles(store):
    u = store.create_user("t@e.st", "pw")
    store.set_training_pref(u.id, False)
    assert store.get_user(u.id).allow_training is False
    store.set_training_pref(u.id, True)
    assert store.get_user(u.id).allow_training is True


def test_legacy_db_upgrades_without_losing_rows(tmp_path):
    """A DB created before consent tracking gains the columns on open, keeps rows."""
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as conn:  # pre-consent users schema
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,"
            "tier TEXT NOT NULL DEFAULT 'free', created_at TEXT NOT NULL,"
            "last_login_at TEXT)")
        conn.execute(
            "INSERT INTO users (email, password_hash, tier, created_at) "
            "VALUES ('old@e.st', 'scrypt$x', 'pro', '2026-01-01T00:00:00+00:00')")
    store = AccountStore(db, tmp_path / "projects")  # _ensure_columns migrates
    u = store.get_user_by_email("old@e.st")
    assert u is not None and u.tier == "pro"  # existing data preserved
    assert u.accepted_terms_version is None  # legacy user is re-prompted
    assert u.allow_training is True  # backfilled default
    assert u.session_epoch == 0  # backfilled so existing sessions stay valid
    assert u.tier_expires_at is None  # backfilled: existing tiers never lapse


def test_export_user_dumps_metadata_without_password(store):
    u = store.create_user("exp@e.st", "pw",
                          accepted_terms_version="2026-06-04", allow_training=False)
    store.finish_project(seed_project(store, u.id, "board one"), "ok", stem="ONE")
    data = store.export_user(u.id)
    assert data["user"]["email"] == "exp@e.st"
    assert data["user"]["allow_training"] is False
    assert "password_hash" not in data["user"]  # User dataclass omits it
    assert "password" not in json.dumps(data)
    assert len(data["projects"]) == 1
    assert data["projects"][0]["brief"] == "board one"


def test_delete_user_purges_rows_and_files(store):
    u = store.create_user("del@e.st", "pw")
    pid = seed_project(store, u.id, "x")
    store.finish_project(pid, "ok", stem="X")
    tree = store.projects_dir / str(u.id) / str(pid)  # simulate persisted files
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "brief.txt").write_text("hi", encoding="utf-8")
    purged = store.delete_user(u.id)
    assert purged is not None
    assert not (store.projects_dir / str(u.id)).exists()  # tree gone
    assert store.get_user(u.id) is None  # row gone
    assert store.list_projects(u.id) == []  # projects gone


def test_delete_project_purges_one_row_and_tree_keeps_others(store):
    u = store.create_user("p@e.st", "pw")
    keep = seed_project(store, u.id, "keep")
    store.finish_project(keep, "ok", stem="KEEP")
    drop = seed_project(store, u.id, "drop")
    store.finish_project(drop, "ok", stem="DROP")
    drop_tree = store.projects_dir / str(u.id) / str(drop)
    drop_tree.mkdir(parents=True, exist_ok=True)
    (drop_tree / "kicraft_project.zip").write_text("zip", encoding="utf-8")

    purged = store.delete_project(drop)
    assert purged == str(drop_tree)
    assert not drop_tree.exists()                       # only that tree is gone
    assert store.get_project(drop) is None              # only that row is gone
    assert store.get_project(keep) is not None          # sibling untouched
    assert [p.id for p in store.list_projects(u.id)] == [keep]
    assert store.get_user(u.id) is not None             # account intact


def test_delete_project_missing_is_a_noop(store):
    assert store.delete_project(999999) is None


def test_delete_project_reaps_build_jobs_and_refuses_while_running(store, tmp_path):
    """delete_project closes the build_jobs row leak (rows were never deleted)
    and reaps terminal jobs' workspaces -- but REFUSES while a build is running:
    under build-in-place the project tree is the running build's cwd, so
    deleting would rmtree under a live worker subprocess."""
    u = store.create_user("b@e.st", "pw")
    pid = seed_project(store, u.id, "drop")

    ws_done = tmp_path / "ws_done"
    ws_done.mkdir()
    jid_done = store.enqueue_build(workspace=str(ws_done), project_id=pid, user_id=u.id)
    claimed = store.claim_next_build("test-worker")
    assert claimed is not None and claimed.id == jid_done
    store.finish_build(jid_done, rc=0, status="done")

    ws_running = tmp_path / "ws_running"
    ws_running.mkdir()
    jid_running = store.enqueue_build(workspace=str(ws_running), project_id=pid, user_id=u.id)
    claimed = store.claim_next_build("test-worker")
    assert claimed is not None and claimed.id == jid_running  # -> 'running'

    with pytest.raises(ValueError):
        store.delete_project(pid)                      # live build -> refused
    assert store.get_project(pid) is not None          # nothing was deleted

    store.finish_build(jid_running, rc=0, status="done")
    store.delete_project(pid)

    assert store.get_build_job(jid_done) is None       # leak closed: row deleted
    assert store.get_build_job(jid_running) is None    # project gone -> row deleted
    assert not ws_done.exists()                        # terminal workspace reaped
    assert not ws_running.exists()                     # now terminal -> reaped too


# ---- quota metering -------------------------------------------------------

def test_quota_status_reflects_tier(store):
    u = store.create_user("d@e.st", "pw")
    q = store.quota_status(u)
    assert (q["tier"], q["limit"], q["window_days"]) == ("free", 1, 7)
    assert q["used"] == 0 and q["remaining"] == 1


def test_free_quota_one_per_week(store):
    u = store.create_user("free@e.st", "pw")
    pid = seed_project(store, u.id, "a board")
    store.finish_project(pid, "ok", stem="BOARD")
    assert store.quota_status(u)["remaining"] == 0  # used the 1/week
    _backdate(store, pid, 8)  # now older than the 7-day window
    assert store.quota_status(u)["remaining"] == 1  # window cleared it


def test_design_admission_is_atomic_and_respects_rolling_window(store):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    user = store.create_user("admission@e.st", "pw")
    assert store.create_project(user.id, "unverified") is None
    store.consume_verification_token(store.create_verification_token(user.id))
    start = threading.Barrier(2)

    def reserve(brief):
        start.wait(timeout=5)
        return store.create_project(user.id, brief)

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(reserve, ("one", "two")))
    admitted = [pid for pid in ids if pid is not None]
    assert len(admitted) == 1
    assert store.count_active_designs(user.id, 7) == 1
    store.finish_project(admitted[0], "ok")
    _backdate(store, admitted[0], 8)
    assert store.create_project(user.id, "after window") is not None


def test_design_admission_does_not_publish_expired_private_request(store):
    user = store.create_user("private-expired@e.st", "pw", tier="pro",
                             tier_expires_at="2000-01-01T00:00:00+00:00")
    store.consume_verification_token(store.create_verification_token(user.id))
    assert store.create_project(user.id, "private", is_public=False) is None
    assert store.list_projects(user.id) == []


def test_running_design_reserves_a_slot(store):
    u = store.create_user("run@e.st", "pw")
    seed_project(store, u.id, "in flight")  # left at status 'running'
    assert store.quota_status(u)["remaining"] == 0  # reserved before it finishes


def _backdate_secs(store, project_id, secs_ago):
    ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=secs_ago)).isoformat()
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE projects SET created_at=?, attempt_started_at=? WHERE id=?",
                     (ts, ts, project_id))


def test_list_orphaned_running_projects_selects_only_early_deaths(store):
    """Returns running rows older than the floor that never enqueued a build;
    excludes build-stage runs, terminal rows, and just-started runs."""
    u = store.create_user("orphan@e.st", "pw")

    early = seed_project(store, u.id, "lost during LLM stages")
    build_stage = seed_project(store, u.id, "reached the build queue")
    store.enqueue_build(workspace="/ws", project_id=build_stage, user_id=u.id)
    finished = seed_project(store, u.id, "already done")
    store.finish_project(finished, "ok", stem="DONE")
    recent = seed_project(store, u.id, "just started")  # inside the age floor

    for pid in (early, build_stage, finished):
        _backdate_secs(store, pid, 300)

    orphans = store.list_orphaned_running_projects(older_than_s=120)
    assert {p.id for p in orphans} == {early}


def test_orphan_reaper_ignores_previous_attempt_and_stale_snapshot(store):
    user = store.create_user("attempt@e.st", "pw")
    pid = seed_project(store, user.id, "board")
    old = store.enqueue_build(workspace="/attempt", project_id=pid)
    assert store.claim_build(old, "pid:1")
    assert store.finish_build(old, rc=1, status="failed")
    store.finish_project(pid, "failed")
    generation = store.begin_project_attempt(pid)
    assert store.list_unfinalized_builds() == []
    assert not store.finish_project_if_running(
        pid, "failed", expected_attempt_generation=generation, expected_job_id=old)
    _backdate_secs(store, pid, 300)
    assert [p.id for p in store.list_orphaned_running_projects()] == [pid]
    new = store.enqueue_build(workspace="/attempt", project_id=pid,
                              attempt_generation=generation)
    assert not store.finish_project_if_running(
        pid, "interrupted", expected_attempt_generation=generation,
        require_no_attempt_job=True)
    assert store.claim_build(new, "pid:1")
    assert store.finish_build(new, rc=0)
    assert store.finish_project_if_running(
        pid, "ok", expected_attempt_generation=generation, expected_job_id=new)


def test_attempt_start_rejects_overlapping_run_and_active_job(store):
    user = store.create_user("overlap@e.st", "pw")
    pid = seed_project(store, user.id, "board")
    with pytest.raises(ValueError):
        store.begin_project_attempt(pid)
    job = store.enqueue_build(workspace="/busy", project_id=pid)
    store.finish_project(pid, "failed")
    with pytest.raises(ValueError):
        store.begin_project_attempt(pid)
    assert store.finish_build(job, rc=1, status="failed", expect="queued")
    generation = store.begin_project_attempt(pid)
    with pytest.raises(ValueError):
        store.enqueue_build(workspace="/busy", project_id=pid,
                            attempt_generation=generation - 1)


def test_stale_queued_job_neither_claims_nor_blocks_queue(store):
    user = store.create_user("stale-job@e.st", "pw")
    pid = seed_project(store, user.id, "board")
    stale = store.enqueue_build(workspace="/stale", project_id=pid)
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE build_jobs SET attempt_generation=NULL WHERE id=?", (stale,))
    current = store.enqueue_build(workspace="/current")
    assert not store.claim_build(stale, "pid:1")
    assert store.build_queue_position(current)[:2] == (0, 1)
    assert store.claim_next_build("pid:1").id == current


def test_legacy_job_migration_prefers_running_and_closes_ambiguous_queue(store):
    user = store.create_user("legacy-attempt@e.st", "pw")
    pid = seed_project(store, user.id, "board")
    running = store.enqueue_build(workspace="/legacy-running", project_id=pid)
    assert store.claim_build(running, "pid:1")
    queued = store.enqueue_build(workspace="/legacy-queued", project_id=pid)
    with sqlite3.connect(store.path) as conn:
        conn.execute("ALTER TABLE build_jobs DROP COLUMN attempt_generation")

    reopened = AccountStore(store.path, store.projects_dir)
    assert reopened.get_build_job(running).attempt_generation == 0
    assert reopened.get_build_job(running).status == "running"
    assert reopened.get_build_job(queued).attempt_generation is None
    assert reopened.get_build_job(queued).status == "failed"


def test_awaiting_input_holds_the_slot(store):
    u = store.create_user("park@e.st", "pw")
    pid = seed_project(store, u.id, "parked on a question")
    store.update_project_status(pid, "awaiting_input")
    assert store.quota_status(u)["remaining"] == 0  # a parked run still holds the slot
    store.finish_project(pid, "failed")  # abandoning the design frees it
    assert store.quota_status(u)["remaining"] == 1


def test_failed_designs_do_not_count(store):
    store.create_user("fail@e.st", "pw")
    u = store.set_tier("fail@e.st", "pro")
    for _ in range(3):
        pid = seed_project(store, u.id, "x")
        store.finish_project(pid, "failed")
    assert store.quota_status(u)["used"] == 0  # failures free the slot
    assert store.quota_status(u)["remaining"] == 5


def test_pro_and_max_limits(store):
    store.create_user("p@e.st", "pw")
    u = store.set_tier("p@e.st", "pro")
    for _ in range(5):
        store.finish_project(seed_project(store, u.id, "x"), "ok")
    assert store.quota_status(u)["remaining"] == 0
    u = store.set_tier("p@e.st", "max")  # same 5 now count against 20
    assert store.quota_status(u)["remaining"] == 15


def test_window_expiry_for_month_tier(store):
    store.create_user("w@e.st", "pw")
    u = store.set_tier("w@e.st", "pro")
    old = seed_project(store, u.id, "old")
    store.finish_project(old, "ok")
    _backdate(store, old, 40)  # outside the 30-day window
    store.finish_project(seed_project(store, u.id, "new"), "ok")
    assert store.quota_status(u)["used"] == 1  # only the recent one counts


# ---- projects -------------------------------------------------------------

def test_projects_listed_newest_first(store):
    u = store.create_user("l@e.st", "pw")
    p1 = seed_project(store, u.id, "first")
    p2 = seed_project(store, u.id, "second")
    store.finish_project(p1, "ok", stem="FIRST", zip_path="/tmp/f.zip")
    projs = store.list_projects(u.id)
    assert [p.id for p in projs] == [p2, p1]
    first = store.get_project(p1)
    assert first.project_stem == "FIRST" and first.zip_path == "/tmp/f.zip"


# ---- password reset + session epoch ---------------------------------------

def test_reset_token_roundtrip(store):
    store.create_user("reset@e.st", "oldpw")
    token = store.create_reset_token("reset@e.st")
    assert token and len(token) > 20
    assert store.verify_reset_token(token).email == "reset@e.st"  # resolves the user
    updated = store.consume_reset_token(token, "newpw")
    assert updated is not None
    assert store.authenticate("reset@e.st", "oldpw") is None  # old password dead
    assert store.authenticate("reset@e.st", "newpw") is not None  # new one works


def test_reset_token_is_single_use(store):
    store.create_user("once@e.st", "pw")
    token = store.create_reset_token("once@e.st")
    assert store.consume_reset_token(token, "first") is not None
    assert store.consume_reset_token(token, "second") is None  # already spent
    assert store.verify_reset_token(token) is None
    assert store.authenticate("once@e.st", "first") is not None  # second never applied


def test_reset_token_concurrent_consumption_is_single_use(store, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import kicraft.server.accounts as accounts

    user = store.create_user("race@e.st", "old")
    token = store.create_reset_token(user.email)
    original_hash = accounts.hash_password
    start = threading.Barrier(2)

    def slow_hash(password):
        time.sleep(0.2)  # allow the competing reset to reach the token check
        return original_hash(password)

    monkeypatch.setattr(accounts, "hash_password", slow_hash)

    def reset(password):
        start.wait(timeout=5)
        return store.consume_reset_token(token, password)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reset, ("first", "second")))
    assert sum(result is not None for result in results) == 1
    assert store.get_user(user.id).session_epoch == 1
    assert sum(store.authenticate(user.email, password) is not None
               for password in ("first", "second")) == 1


def test_reset_token_expires(store):
    store.create_user("exp@e.st", "pw")
    token = store.create_reset_token("exp@e.st")
    _set_reset_times(store, expires_secs_from_now=-1)  # already expired
    assert store.verify_reset_token(token) is None
    assert store.consume_reset_token(token, "newpw") is None
    assert store.authenticate("exp@e.st", "pw") is not None  # unchanged


def test_new_reset_token_invalidates_prior(store):
    store.create_user("rotate@e.st", "pw")
    first = store.create_reset_token("rotate@e.st")
    _set_reset_times(store, created_secs_ago=120)  # step past the cooldown
    second = store.create_reset_token("rotate@e.st")
    assert second and second != first
    assert store.verify_reset_token(first) is None  # the old link is dead
    assert store.verify_reset_token(second).email == "rotate@e.st"


def test_create_reset_token_unknown_email_returns_none(store):
    assert store.create_reset_token("ghost@e.st") is None  # no enumeration signal


def test_create_reset_token_cooldown(store):
    store.create_user("cool@e.st", "pw")
    assert store.create_reset_token("cool@e.st") is not None
    assert store.create_reset_token("cool@e.st") is None  # within the cooldown window
    _set_reset_times(store, created_secs_ago=120)
    assert store.create_reset_token("cool@e.st") is not None  # cooldown elapsed


@pytest.mark.parametrize("kind", ["reset", "verification"])
def test_token_mint_cooldown_is_atomic(store, monkeypatch, kind):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import kicraft.server.accounts as accounts

    user = store.create_user("mint-race@e.st", "pw")
    original_token = accounts.secrets.token_urlsafe
    start = threading.Barrier(2)

    def slow_token(n):
        time.sleep(0.2)
        return original_token(n)

    monkeypatch.setattr(accounts.secrets, "token_urlsafe", slow_token)

    def mint(_):
        start.wait(timeout=5)
        if kind == "reset":
            return store.create_reset_token(user.email)
        return store.create_verification_token(user.id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tokens = list(pool.map(mint, range(2)))
    issued = [token for token in tokens if token is not None]
    assert len(issued) == 1
    if kind == "reset":
        assert store.verify_reset_token(issued[0]).id == user.id
    else:
        assert store.consume_verification_token(issued[0]).id == user.id


def test_reset_garbage_and_empty_token(store):
    assert store.verify_reset_token("not-a-real-token") is None
    assert store.verify_reset_token("") is None
    assert store.consume_reset_token("not-a-real-token", "pw") is None
    assert store.consume_reset_token("", "pw") is None


def test_consume_empty_password_raises_and_keeps_token(store):
    store.create_user("e@e.st", "pw")
    token = store.create_reset_token("e@e.st")
    with pytest.raises(ValueError):
        store.consume_reset_token(token, "")  # rejected before the token is spent
    assert store.verify_reset_token(token) is not None  # still usable


def test_set_password_bumps_session_epoch(store):
    u = store.create_user("epoch@e.st", "pw")
    assert u.session_epoch == 0
    store.set_password(u.id, "pw2")
    assert store.get_user(u.id).session_epoch == 1  # every change rotates the epoch
    assert store.authenticate("epoch@e.st", "pw2") is not None


def test_set_password_validates(store):
    u = store.create_user("v@e.st", "pw")
    with pytest.raises(ValueError):
        store.set_password(u.id, "")  # empty rejected
    with pytest.raises(ValueError):
        store.set_password(999999, "pw")  # no such user


def test_consume_bumps_session_epoch(store):
    u = store.create_user("ce@e.st", "pw")
    token = store.create_reset_token("ce@e.st")
    updated = store.consume_reset_token(token, "newpw")
    assert updated.session_epoch == 1  # reset evicts other sessions via the epoch


def test_session_epoch_defaults_to_zero(store):
    u = store.create_user("z@e.st", "pw")
    assert u.session_epoch == 0
    assert store.get_user(u.id).session_epoch == 0  # round-trips through the DB


# ---- roles, admin gate, and the retired admin tier ------------------------

def test_new_user_defaults_to_user_role(store):
    u = store.create_user("r@e.st", "pw")
    assert u.role == "user"
    assert is_admin(u) is False


def test_set_role_grants_and_revokes_admin(store):
    promoted = store.set_role(store.create_user("r@e.st", "pw").email, "admin")
    assert promoted.role == "admin" and is_admin(promoted)
    assert is_admin(store.get_user_by_email("r@e.st"))  # round-trips through the DB
    demoted = store.set_role("r@e.st", "user")
    assert demoted.role == "user" and not is_admin(demoted)
    by_id = store.set_role(promoted.id, "admin")  # addressable by id (dashboard path)
    assert by_id.role == "admin"


def test_set_role_validates(store):
    store.create_user("r@e.st", "pw")
    with pytest.raises(ValueError):
        store.set_role("r@e.st", "wizard")     # unknown role
    with pytest.raises(ValueError):
        store.set_role("ghost@e.st", "admin")  # no such user


def test_is_admin_handles_none(store):
    assert is_admin(None) is False


def test_count_role(store):
    store.create_user("a@e.st", "pw")
    store.create_user("b@e.st", "pw")
    assert store.count_role("admin") == 0
    store.set_role("a@e.st", "admin")
    assert store.count_role("admin") == 1
    assert store.count_role("user") == 1


def test_admin_is_no_longer_a_billing_tier(store):
    assert "admin" not in TIERS
    store.create_user("a@e.st", "pw")
    with pytest.raises(ValueError):
        store.set_tier("a@e.st", "admin")  # admin is a role now, not a tier


def test_staff_bypass_quota(store):
    u = store.create_user("op@e.st", "pw")  # free tier: 1/week
    # Verify so the block below is the quota, not the email-verification gate.
    store.consume_verification_token(store.create_verification_token(u.id))
    u = store.get_user(u.id)
    assert store.create_project(u.id, "b1") is not None
    assert store.can_design(u) is False
    assert store.quota_status(u)["unlimited"] is False
    u = store.set_role("op@e.st", "admin")
    assert store.can_design(u) is True
    assert store.create_project(u.id, "admin extra") is not None
    q = store.quota_status(u)
    assert q["unlimited"] is True
    assert q["limit"] is None and q["remaining"] == float("inf")


def test_legacy_admin_tier_migrates_to_role(tmp_path):
    """A user on the retired 'admin' billing tier is promoted to the admin role and
    reset to free when the role column is introduced; a paid customer is untouched;
    re-opening the DB changes nothing (idempotent backfill)."""
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as conn:  # pre-role users schema
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,"
            "tier TEXT NOT NULL DEFAULT 'free', created_at TEXT NOT NULL,"
            "last_login_at TEXT)")
        conn.execute("INSERT INTO users (email, password_hash, tier, created_at) "
                     "VALUES ('op@e.st', 'scrypt$x', 'admin', '2026-01-01T00:00:00+00:00')")
        conn.execute("INSERT INTO users (email, password_hash, tier, created_at) "
                     "VALUES ('cust@e.st', 'scrypt$x', 'max', '2026-01-02T00:00:00+00:00')")
    store = AccountStore(db, tmp_path / "projects")  # _ensure_columns migrates
    op = store.get_user_by_email("op@e.st")
    assert op.role == "admin" and op.tier == "free" and is_admin(op)  # promoted, reset
    cust = store.get_user_by_email("cust@e.st")
    assert cust.role == "user" and cust.tier == "max"  # paid customer untouched

    reopened = AccountStore(db, tmp_path / "projects")  # idempotent on re-open
    op2 = reopened.get_user_by_email("op@e.st")
    assert op2.role == "admin" and op2.tier == "free"
    assert reopened.count_role("admin") == 1


# ---- admin stats ----------------------------------------------------------

def _add_project(store, user_id, status="ok", cost=None, days_ago=0):
    """Create + finish a project, optionally back-dating it to exercise day buckets."""
    pid = seed_project(store, user_id, "brief")
    store.finish_project(pid, status, "stem" if status == "ok" else None, cost)
    if days_ago:
        ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)).isoformat()
        with sqlite3.connect(store.path) as conn:
            conn.execute("UPDATE projects SET created_at=?, finished_at=? WHERE id=?",
                         (ts, ts, pid))
    return pid


def test_overview_stats(store):
    a = store.create_user("a@e.st", "pw")
    b = store.create_user("b@e.st", "pw")
    store.set_tier("b@e.st", "max")
    store.set_role("a@e.st", "admin")
    _add_project(store, a.id, "ok", 1.50)
    _add_project(store, a.id, "failed", None)
    _add_project(store, b.id, "ok", 2.00)
    s = store.overview_stats(window_days=30)
    assert s["users_total"] == 2 and s["admins"] == 1
    assert s["projects_total"] == 3
    assert s["spend_total_usd"] == pytest.approx(3.50)
    assert s["spend_avg_usd"] == pytest.approx(1.75)  # mean of the two non-null costs
    assert s["avg_latency_s"] is not None


def test_overview_stats_empty_db(store):
    s = store.overview_stats()
    assert s["users_total"] == 0 and s["projects_total"] == 0
    assert s["spend_total_usd"] == 0.0
    assert s["spend_avg_usd"] is None and s["avg_latency_s"] is None


def test_distributions(store):
    a = store.create_user("a@e.st", "pw")
    store.create_user("b@e.st", "pw")
    store.set_tier("b@e.st", "max")
    _add_project(store, a.id, "ok", 1.0)
    _add_project(store, a.id, "failed", None)
    assert dict(store.tier_distribution()) == {"free": 1, "max": 1}
    assert dict(store.status_distribution()) == {"ok": 1, "failed": 1}


def test_per_day_series_bucket_by_date(store):
    u = store.create_user("a@e.st", "pw")
    _add_project(store, u.id, "ok", 1.0, days_ago=0)
    _add_project(store, u.id, "ok", 3.0, days_ago=0)
    _add_project(store, u.id, "ok", 5.0, days_ago=10)
    today = dt.date.today().isoformat()
    ppd = dict(store.projects_per_day(60))
    assert ppd[today] == 2 and sum(ppd.values()) == 3
    spd = dict(store.spend_per_day(60))
    assert spd[today] == pytest.approx(4.0)  # 1.0 + 3.0 on the same day
    assert sum(spd.values()) == pytest.approx(9.0)
    assert sum(dict(store.projects_per_day(5)).values()) == 2  # 10d-ago is outside 5d


def test_signups_per_day(store):
    store.create_user("a@e.st", "pw")
    store.create_user("b@e.st", "pw")
    assert dict(store.signups_per_day(30))[dt.date.today().isoformat()] == 2


# ---- invite codes -----------------------------------------------------------

def test_create_and_check_invite_code(store):
    c = store.create_invite_code("FREEMAX", "max", duration_days=30, max_uses=5)
    assert (c["code"], c["tier"], c["duration_days"], c["max_uses"]) \
        == ("FREEMAX", "max", 30, 5)
    assert c["enabled"] is True and c["use_count"] == 0
    got = store.check_invite_code("FREEMAX")
    assert got is not None and got["tier"] == "max"
    assert store.check_invite_code("freemax") is not None  # case-insensitive
    assert store.check_invite_code("  FREEMAX  ") is not None  # whitespace-tolerant
    assert store.check_invite_code("NOPE") is None
    assert store.check_invite_code("") is None


def test_create_invite_code_validates(store):
    with pytest.raises(ValueError):
        store.create_invite_code("has space", "free")  # charset
    with pytest.raises(ValueError):
        store.create_invite_code("ab", "free")  # too short
    with pytest.raises(ValueError):
        store.create_invite_code("OK_CODE", "platinum")  # unknown tier
    with pytest.raises(ValueError):
        store.create_invite_code("OK_CODE", "free", duration_days=0)
    with pytest.raises(ValueError):
        store.create_invite_code("OK_CODE", "free", max_uses=0)
    store.create_invite_code("DUPE", "free")
    with pytest.raises(ValueError):
        store.create_invite_code("dupe", "pro")  # duplicate, case-insensitively


def test_disable_and_reenable_invite_code(store):
    c = store.create_invite_code("BETA", "pro")
    store.set_invite_code_enabled(c["id"], False)
    assert store.check_invite_code("BETA") is None  # disabled codes don't redeem
    listed = store.list_invite_codes()[0]
    assert listed["enabled"] is False and listed["disabled_at"] is not None
    store.set_invite_code_enabled(c["id"], True)
    assert store.check_invite_code("BETA") is not None
    assert store.list_invite_codes()[0]["disabled_at"] is None
    with pytest.raises(ValueError):
        store.set_invite_code_enabled(99999, False)  # no such code


def test_invite_code_max_uses_exhausts(store):
    store.create_invite_code("TWICE", "pro", max_uses=2)
    assert store.create_user("one@e.st", "pw", invite_code="TWICE").tier == "pro"
    assert store.check_invite_code("TWICE") is not None
    assert store.create_user("two@e.st", "pw", invite_code="twice").tier == "pro"
    assert store.check_invite_code("TWICE") is None
    listed = store.list_invite_codes()[0]
    assert listed["use_count"] == 2 and listed["last_used_at"] is not None
    with pytest.raises(ValueError):
        store.create_user("three@e.st", "pw", invite_code="TWICE")
    assert store.get_user_by_email("three@e.st") is None


def test_invite_last_use_is_atomic_and_duplicate_does_not_burn(store):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    store.create_user("duplicate@e.st", "pw")
    store.create_invite_code("LAST", "max", max_uses=1)
    with pytest.raises(ValueError):
        store.create_user("duplicate@e.st", "pw", invite_code="LAST")
    assert store.list_invite_codes()[0]["use_count"] == 0
    start = threading.Barrier(2)

    def signup(email):
        start.wait(timeout=5)
        try:
            return store.create_user(email, "pw", invite_code="LAST")
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        users = list(pool.map(signup, ("one@e.st", "two@e.st")))
    assert sum(user is not None for user in users) == 1
    assert next(user for user in users if user is not None).tier == "max"
    assert store.list_invite_codes()[0]["use_count"] == 1


def test_invite_codes_listed_newest_first(store):
    store.create_invite_code("FIRST", "free")
    store.create_invite_code("SECOND", "max", duration_days=7)
    assert [c["code"] for c in store.list_invite_codes()] == ["SECOND", "FIRST"]


# ---- tier expiry ------------------------------------------------------------

def _past_iso(days=1):
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()


def test_grant_expiry():
    assert grant_expiry(None) is None  # forever
    assert grant_expiry(0) is None
    soon = grant_expiry(7)
    assert soon > dt.datetime.now(dt.timezone.utc).isoformat()  # in the future


def test_code_granted_tier_lapses_on_read(store):
    u = store.create_user("comp@e.st", "pw", tier="max",
                          tier_expires_at=_past_iso())
    got = store.get_user(u.id)
    assert got.tier == "free" and got.tier_expires_at is None  # lapsed + cleared
    with sqlite3.connect(store.path) as conn:  # persisted, not just in the object
        row = conn.execute("SELECT tier, tier_expires_at FROM users WHERE id=?",
                           (u.id,)).fetchone()
    assert row == ("free", None)


def test_unexpired_grant_keeps_tier(store):
    u = store.create_user("max@e.st", "pw", tier="max",
                          tier_expires_at=grant_expiry(30))
    got = store.get_user(u.id)
    assert got.tier == "max" and got.tier_expires_at is not None
    assert store.quota_status(got)["limit"] == TIERS["max"]["limit"]


def test_authenticate_downgrades_expired_grant(store):
    store.create_user("auth@e.st", "pw", tier="pro", tier_expires_at=_past_iso())
    got = store.authenticate("auth@e.st", "pw")
    assert got is not None and got.tier == "free"


def test_expire_due_tiers_sweep(store):
    store.create_user("a@e.st", "pw", tier="max", tier_expires_at=_past_iso())
    store.create_user("b@e.st", "pw", tier="max", tier_expires_at=grant_expiry(30))
    store.create_user("c@e.st", "pw")  # plain free, no expiry
    assert store.expire_due_tiers() == 1  # only the lapsed grant
    assert dict(store.tier_distribution()) == {"free": 2, "max": 1}
    tiers = {u.email: u.tier for u in store.list_users()}
    assert tiers == {"a@e.st": "free", "b@e.st": "max", "c@e.st": "free"}


def test_set_tier_clears_expiry(store):
    u = store.create_user("man@e.st", "pw", tier="pro",
                          tier_expires_at=grant_expiry(7))
    got = store.set_tier(u.email, "max")  # manual assignment = indefinite
    assert got.tier == "max" and got.tier_expires_at is None


# ---- site settings ----------------------------------------------------------

def test_signup_defaults_closed(store):
    assert store.signup_open() is False  # invite-only until flipped at launch


def test_signup_open_roundtrip(store):
    store.set_signup_open(True)
    assert store.signup_open() is True
    store.set_signup_open(False)
    assert store.signup_open() is False


def test_get_setting_default(store):
    assert store.get_setting("missing") is None
    assert store.get_setting("missing", "fallback") == "fallback"
    store.set_setting("k", "v1")
    store.set_setting("k", "v2")  # upsert overwrites
    assert store.get_setting("k") == "v2"


def test_next_cycle_index_wraps_in_order(store):
    # Walks 0..n-1 in order, then wraps -- one brief per "Surprise me" click.
    seen = [store.next_cycle_index("surprise", 3) for _ in range(7)]
    assert seen == [0, 1, 2, 0, 1, 2, 0]


def test_next_cycle_index_persists_and_is_robust(store):
    assert store.next_cycle_index("k", 5) == 0
    assert store.next_cycle_index("k", 5) == 1
    # A shrinking modulo re-bases the stored counter into range.
    assert store.next_cycle_index("k", 2) == 0
    # Non-positive modulo is a no-op that returns 0.
    assert store.next_cycle_index("k", 0) == 0
    # A garbage stored value degrades to 0 rather than raising.
    store.set_setting("bad", "not-an-int")
    assert store.next_cycle_index("bad", 4) == 0
    assert store.next_cycle_index("bad", 4) == 1


def test_users_with_project_counts_left_join(store):
    a = store.create_user("a@e.st", "pw")
    store.create_user("zero@e.st", "pw")  # no projects
    _add_project(store, a.id, "ok", 2.50)
    _add_project(store, a.id, "ok", 1.50)
    rows = {r["email"]: r for r in store.users_with_project_counts()}
    assert rows["a@e.st"]["project_count"] == 2
    assert rows["a@e.st"]["spend_usd"] == pytest.approx(4.0)
    assert rows["a@e.st"]["last_project_at"] is not None
    assert rows["zero@e.st"]["project_count"] == 0  # LEFT JOIN keeps zero-project user
    assert rows["zero@e.st"]["spend_usd"] == 0


# ---- public browser: visibility, metrics, likes, clone --------------------

def _ok_public(store, user_id, brief="a board", stem="BOARD"):
    """Create + finish a public, completed project; return its id."""
    pid = seed_project(store, user_id, brief)
    store.finish_project(pid, "ok", stem=stem)
    return pid




def test_create_project_private_override(store):
    u = store.create_user("priv@e.st", "pw", tier="pro")
    store.consume_verification_token(store.create_verification_token(u.id))
    pid = store.create_project(u.id, "x", is_public=False)
    assert store.get_project(pid).is_public is False


def test_project_visibility_follows_tier(store):
    free = store.create_user("ff@e.st", "pw")
    store.create_user("pp@e.st", "pw")
    paid = store.set_tier("pp@e.st", "pro")
    for owner in (free, paid):
        store.consume_verification_token(store.create_verification_token(owner.id))
    assert store.get_project(store.create_project(free.id, "x")).is_public is True
    assert store.get_project(store.create_project(paid.id, "x")).is_public is False


def test_set_visibility_roundtrips(store):
    u = store.create_user("vis@e.st", "pw")
    pid = _ok_public(store, u.id)
    store.set_visibility(pid, False)
    assert store.get_project(pid).is_public is False
    store.set_visibility(pid, True)
    assert store.get_project(pid).is_public is True


def test_record_view_increments(store):
    u = store.create_user("rv@e.st", "pw")
    pid = _ok_public(store, u.id)
    for _ in range(3):
        store.record_view(pid)
    assert store.get_project(pid).view_count == 3


def test_toggle_like_dedup_and_count(store):
    owner = store.create_user("o@e.st", "pw")
    a = store.create_user("la@e.st", "pw")
    b = store.create_user("lb@e.st", "pw")
    pid = _ok_public(store, owner.id)
    assert store.toggle_like(a.id, pid) is True        # like
    assert store.has_liked(a.id, pid) is True
    assert store.get_project(pid).like_count == 1
    assert store.toggle_like(a.id, pid) is False       # same user unlikes (dedup)
    assert store.has_liked(a.id, pid) is False
    assert store.get_project(pid).like_count == 0
    store.toggle_like(a.id, pid)                        # two distinct likers
    store.toggle_like(b.id, pid)
    assert store.get_project(pid).like_count == 2


def test_clone_from_and_increment_clone_count(store):
    u = store.create_user("cf@e.st", "pw")
    src = _ok_public(store, u.id)
    clone = seed_project(store, u.id, "cloned")
    store.set_cloned_from(clone, src)
    store.increment_clone_count(src)
    store.increment_clone_count(src)
    assert store.get_project(clone).cloned_from_id == src
    assert store.get_project(src).clone_count == 2


def test_list_public_only_ok_and_public(store):
    u = store.create_user("lp@e.st", "pw")
    ok_pub = _ok_public(store, u.id, stem="OKPUB")
    priv = _ok_public(store, u.id, stem="PRIV")
    store.set_visibility(priv, False)                  # ok but private -> excluded
    store.finish_project(seed_project(store, u.id, "f"), "failed")  # failed -> excluded
    seed_project(store, u.id, "r")                    # running -> excluded
    rows = store.list_public_projects()
    assert [r["id"] for r in rows] == [ok_pub]
    assert rows[0]["owner_email"] == "lp@e.st"         # join surfaces the owner
    assert store.count_public_projects() == 1


def test_review_finalization_clears_stale_fab_artifacts(store):
    u = store.create_user("review@e.st", "pw")
    pid = seed_project(store, u.id, "USB board")
    store.set_quality(pid, "fab_ready")
    assert store.finish_project_if_running(pid, "review_required",
                                           zip_path="/old/fab.zip")
    project = store.get_project(pid)
    assert project.status == "review_required"
    assert project.zip_path is None
    assert project.quality is None


def test_popularity_ordering(store):
    u = store.create_user("pop@e.st", "pw")
    liker = store.create_user("lk@e.st", "pw")
    a = _ok_public(store, u.id, stem="A")
    b = _ok_public(store, u.id, stem="B")
    c = _ok_public(store, u.id, stem="C")
    for _ in range(5):
        store.record_view(a)            # a score = 5  (view weight 1)
    store.increment_clone_count(b)      # b score = 4  (clone weight 4)
    store.toggle_like(liker.id, c)      # c score = 3  (like weight 3)
    order = [r["id"] for r in store.list_public_projects(sort="popularity")]
    assert order == [a, b, c]


def test_sort_new_and_clones(store):
    u = store.create_user("sn@e.st", "pw")
    first = _ok_public(store, u.id, stem="FIRST")
    second = _ok_public(store, u.id, stem="SECOND")
    assert store.list_public_projects(sort="new")[0]["id"] == second  # newest finish
    store.increment_clone_count(first)
    assert store.list_public_projects(sort="clones")[0]["id"] == first


def test_badge_filter(store):
    u = store.create_user("bd@e.st", "pw")
    fab = _ok_public(store, u.id, stem="FAB")
    store.set_quality(fab, "fab_ready")
    erc = _ok_public(store, u.id, stem="ERC")
    store.set_quality(erc, "erc_errors")
    assert [r["id"] for r in store.list_public_projects(badge="fab_ready")] == [fab]
    assert store.count_public_projects(badge="fab_ready") == 1


@pytest.mark.parametrize("legacy_defaults", [False, True])
def test_migration_adds_project_columns_to_legacy_db(tmp_path, legacy_defaults):
    """A projects table created before the browser feature gains the columns on
    open; a free user's rows stay public, a paid user's rows backfill to private
    (no retroactive exposure of paid work). Idempotent on re-open."""
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,"
            "tier TEXT NOT NULL DEFAULT 'free', created_at TEXT NOT NULL,"
            "last_login_at TEXT)")
        conn.execute("INSERT INTO users (email, password_hash, tier, created_at) "
                     "VALUES ('free@e.st','scrypt$x','free','2026-01-01T00:00:00+00:00')")
        conn.execute("INSERT INTO users (email, password_hash, tier, created_at) "
                     "VALUES ('paid@e.st','scrypt$x','pro','2026-01-01T00:00:00+00:00')")
        conn.execute(  # pre-browser projects schema (no new columns)
            "CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "user_id INTEGER NOT NULL, brief TEXT NOT NULL, project_stem TEXT,"
            "status TEXT NOT NULL DEFAULT 'running', created_at TEXT NOT NULL,"
            "finished_at TEXT, cost_usd REAL, dir_path TEXT, zip_path TEXT)")
        if legacy_defaults:
            conn.execute("ALTER TABLE projects ADD COLUMN auto_default_questions "
                         "INTEGER NOT NULL DEFAULT 1")
        conn.execute("INSERT INTO projects (user_id, brief, status, created_at) "
                     "VALUES (1,'free board','ok','2026-01-02T00:00:00+00:00')")
        conn.execute("INSERT INTO projects (user_id, brief, status, created_at) "
                     "VALUES (2,'paid board','ok','2026-01-02T00:00:00+00:00')")
    store = AccountStore(db, tmp_path / "projects")  # _ensure_project_columns migrates
    free_proj = store.list_projects(1)[0]
    paid_proj = store.list_projects(2)[0]
    assert free_proj.is_public is True       # free user's project stays public
    assert paid_proj.is_public is False      # paid user's existing project privatized
    assert free_proj.view_count == 0 and free_proj.quality is None  # defaults backfilled
    reopened = AccountStore(db, tmp_path / "projects")  # idempotent
    assert reopened.list_projects(2)[0].is_public is False
    assert reopened.list_projects(1)[0].brief == "free board"
    assert reopened.list_projects(1)[0].auto_default_questions is False
    assert reopened.list_projects(2)[0].auto_default_questions is False


def test_only_explicit_project_opt_in_survives_reopen(store):
    user = store.create_user("questions@e.st", "pw")
    store.consume_verification_token(store.create_verification_token(user.id))
    store.set_tier(user.email, "max")
    interactive = store.create_project(user.id, "interactive board")
    autonomous = store.create_project(user.id, "autonomous board", auto_default_questions=True)
    store.update_project_status(interactive, "awaiting_input")
    reopened = AccountStore(store.path, store.projects_dir)
    assert reopened.get_project(interactive).auto_default_questions is False
    assert reopened.get_project(interactive).status == "awaiting_input"
    assert reopened.get_project(autonomous).auto_default_questions is True


def test_delete_user_purges_likes_and_keeps_others(store):
    owner = store.create_user("own@e.st", "pw")
    other = store.create_user("oth@e.st", "pw")
    pid = _ok_public(store, owner.id)
    other_pid = _ok_public(store, other.id, stem="OTHER")
    store.toggle_like(other.id, pid)        # other likes owner's project
    store.toggle_like(owner.id, other_pid)  # owner likes other's project
    store.delete_user(owner.id)
    assert store.get_project(pid) is None                 # owner's project gone
    assert store.has_liked(owner.id, other_pid) is False  # owner's like cleaned up
    assert store.get_project(other_pid) is not None       # other's project intact


# ---- board ids + support reports -------------------------------------------

_BOARD_CODE_RE = re.compile(r"KC-[2-9A-HJKMNP-Z]{6}\Z")


def test_board_code_format():
    for _ in range(50):
        assert _BOARD_CODE_RE.fullmatch(new_board_code())


def test_new_projects_get_unique_board_codes(store):
    u = store.create_user("bc@e.st", "pw")
    p1 = store.get_project(seed_project(store, u.id, "one"))
    p2 = store.get_project(seed_project(store, u.id, "two"))
    assert _BOARD_CODE_RE.fullmatch(p1.board_code)
    assert _BOARD_CODE_RE.fullmatch(p2.board_code)
    assert p1.board_code != p2.board_code
    assert {p.board_code for p in store.list_projects(u.id)} \
        == {p1.board_code, p2.board_code}


def test_board_code_backfilled_on_migration(tmp_path):
    """A DB from before board ids gains a unique code on every existing project."""
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as conn:  # pre-board_code projects schema
        conn.execute(
            "CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "user_id INTEGER NOT NULL, brief TEXT NOT NULL, project_stem TEXT,"
            "status TEXT NOT NULL DEFAULT 'running', created_at TEXT NOT NULL,"
            "finished_at TEXT, cost_usd REAL, dir_path TEXT, zip_path TEXT)")
        for brief in ("old one", "old two"):
            conn.execute(
                "INSERT INTO projects (user_id, brief, status, created_at) "
                "VALUES (1, ?, 'failed', '2026-01-01T00:00:00+00:00')", (brief,))
    store = AccountStore(db, tmp_path / "projects")  # migrates + backfills
    codes = [p.board_code for p in store.list_projects(1)]
    assert len(codes) == 2 and len(set(codes)) == 2
    assert all(_BOARD_CODE_RE.fullmatch(c) for c in codes)
    reopened = AccountStore(db, tmp_path / "projects")  # idempotent: codes stable
    assert [p.board_code for p in reopened.list_projects(1)] == codes


def test_support_report_roundtrip(store):
    u = store.create_user("sup@e.st", "pw")
    pid = seed_project(store, u.id, "blinky")
    p = store.get_project(pid)
    rid = store.create_support_report(
        user_id=u.id, project_id=pid, board_code=p.board_code,
        kind="error_auto", diagnostics={"build_log_tail": ["boom"]})
    new = store.list_support_reports(status="new")
    assert [r.id for r in new] == [rid]
    r = new[0]
    assert r.kind == "error_auto" and r.status == "new"
    assert r.board_code == p.board_code and r.project_id == pid
    assert r.message is None
    assert r.diagnostics == {"build_log_tail": ["boom"]}
    store.set_support_report_message(rid, "it broke while routing")
    assert store.list_support_reports()[0].message == "it broke while routing"
    store.set_support_report_status(rid, "reviewed")
    assert store.list_support_reports(status="new") == []
    assert store.list_support_reports(status="reviewed")[0].id == rid


def test_support_reports_exported_and_purged_with_user(store, tmp_path):
    u = store.create_user("priv@e.st", "pw")
    other = store.create_user("other@e.st", "pw")
    rid = store.create_support_report(user_id=u.id, kind="user", message="help")
    other_rid = store.create_support_report(user_id=other.id, kind="user")
    log_dir = tmp_path / "support_investigations"
    log_dir.mkdir()
    log = log_dir / f"investigate_report_{rid}.log"
    other_log = log_dir / f"investigate_report_{other_rid}.log"
    log.write_text("private diagnostics")
    other_log.write_text("other user's diagnostics")
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("must not be removed")
    investigation = store.create_investigation(report_id=rid, log_path=str(unrelated))
    store.finish_investigation(investigation, rc=0, report_md="private diagnostics")
    other_investigation = store.create_investigation(report_id=other_rid)
    data = store.export_user(u.id)
    assert [r["id"] for r in data["support_reports"]] == [rid]
    store.delete_user(u.id)
    remaining = store.list_support_reports()
    assert [r.id for r in remaining] == [other_rid]  # other users' reports intact
    assert store.get_investigation(investigation) is None
    assert store.get_investigation(other_investigation) is not None
    assert not log.exists()
    assert other_log.exists() and unrelated.exists()
    with pytest.raises(ValueError):
        store.create_investigation(report_id=rid)


# ---- email verification -------------------------------------------------

def test_new_user_is_unverified(store):
    u = store.create_user("v1@e.st", "pw")
    assert u.email_verified is False
    assert store.get_user(u.id).email_verified is False  # round-trips through DB


def test_verification_token_roundtrip(store):
    u = store.create_user("v2@e.st", "pw")
    token = store.create_verification_token(u.id)
    assert token and len(token) > 20
    updated = store.consume_verification_token(token)
    assert updated is not None and updated.id == u.id
    assert store.get_user(u.id).email_verified is True


def test_verification_token_is_single_use(store):
    u = store.create_user("once2@e.st", "pw")
    token = store.create_verification_token(u.id)
    assert store.consume_verification_token(token) is not None
    assert store.consume_verification_token(token) is None  # already spent


def test_verification_token_expires(store):
    u = store.create_user("expv@e.st", "pw")
    token = store.create_verification_token(u.id)
    _set_verify_times(store, expires_secs_from_now=-1)  # already expired
    assert store.consume_verification_token(token) is None
    assert store.get_user(u.id).email_verified is False  # unchanged


def test_new_verification_token_invalidates_prior(store):
    u = store.create_user("rotate2@e.st", "pw")
    first = store.create_verification_token(u.id)
    _set_verify_times(store, created_secs_ago=120)  # step past the cooldown
    second = store.create_verification_token(u.id)
    assert second and second != first
    assert store.consume_verification_token(first) is None  # old link dead
    assert store.consume_verification_token(second).id == u.id


def test_create_verification_token_cooldown(store):
    u = store.create_user("coolv@e.st", "pw")
    assert store.create_verification_token(u.id) is not None
    assert store.create_verification_token(u.id) is None  # within cooldown
    _set_verify_times(store, created_secs_ago=120)
    assert store.create_verification_token(u.id) is not None  # cooldown elapsed


def test_consume_garbage_and_empty_token(store):
    u = store.create_user("gbv@e.st", "pw")
    assert store.consume_verification_token("not-a-real-token") is None
    assert store.consume_verification_token("") is None
    assert store.get_user(u.id).email_verified is False  # nothing changed


def test_verification_does_not_bump_session_epoch(store):
    """Explicit contrast with the reset flow: verifying email must NOT evict the
    user's just-created signup session (reset does bump it)."""
    u = store.create_user("epochv@e.st", "pw")
    assert u.session_epoch == 0
    token = store.create_verification_token(u.id)
    updated = store.consume_verification_token(token)
    assert updated.session_epoch == 0  # untouched, unlike consume_reset_token


def test_can_design_blocks_unverified_user(store):
    u = store.create_user("block@e.st", "pw")
    assert store.quota_status(u)["remaining"] > 0  # has quota...
    assert store.can_design(u) is False            # ...but still blocked
    token = store.create_verification_token(u.id)
    store.consume_verification_token(token)
    u = store.get_user(u.id)
    assert store.can_design(u) is True             # re-enabled after verify


def test_admin_bypasses_verification(store):
    u = store.create_user("adminv@e.st", "pw")
    store.set_role("adminv@e.st", "admin")
    u = store.get_user_by_email("adminv@e.st")
    assert u.email_verified is False               # still unverified in DB...
    assert is_admin(u) is True
    assert store.can_design(u) is True             # ...but staff bypasses


def test_legacy_db_users_are_grandfathered_verified(tmp_path):
    """The critical lock-out regression: a DB created before email_verified gains
    the column on open and every pre-existing account is marked verified, so the
    upgrade never locks out deployed users."""
    db = tmp_path / "accounts.db"
    with sqlite3.connect(db) as conn:  # pre-email_verified users schema
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,"
            "tier TEXT NOT NULL DEFAULT 'free', created_at TEXT NOT NULL,"
            "last_login_at TEXT)")
        conn.execute(
            "INSERT INTO users (email, password_hash, tier, created_at) "
            "VALUES ('old@e.st', 'scrypt$x', 'pro', '2026-01-01T00:00:00+00:00')")
    store = AccountStore(db, tmp_path / "projects")  # _ensure_columns migrates
    u = store.get_user_by_email("old@e.st")
    assert u is not None
    assert u.email_verified is True  # grandfathered, not locked out
    assert store.can_design(u) is True


def test_disposable_domain_rejected_at_signup(store):
    with pytest.raises(ValueError):
        store.create_user("x@mailinator.com", "pw")
    # a real domain still works, and the disposable one was never persisted
    u = store.create_user("ok@realdomain.example", "pw")
    assert u.email is not None
    assert store.get_user_by_email("x@mailinator.com") is None


def test_signup_ip_throttle_blocks_after_n(store):
    """The web layer rejects once count_recent_signups_by_ip >= 5; verify the
    DB-backed counter that backs it, including window expiry."""
    ip = "203.0.113.7"
    for _ in range(5):
        store.record_signup_attempt(ip)
    assert store.count_recent_signups_by_ip(ip, 3600) == 5
    assert store.count_recent_signups_by_ip(ip, 3600) >= 5  # 6th would be blocked
    store.record_signup_attempt(ip)  # the blocked attempt is still recorded
    assert store.count_recent_signups_by_ip(ip, 3600) == 6
    # Outside the window: not counted.
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=3700)).isoformat()
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE signup_attempts SET created_at=? WHERE ip=?", (old, ip))
    assert store.count_recent_signups_by_ip(ip, 3600) == 0
    # Different IP is a separate counter.
    assert store.count_recent_signups_by_ip("198.51.100.2", 3600) == 0
