import fcntl
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from kicraft.server import deployment_idle as idle
from kicraft.server import service_control as control
from kicraft.server import watchdog


_UTC_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class _Clock(datetime):
    @classmethod
    def now(cls, tz):
        return _UTC_NOW.astimezone(tz)


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database = tmp_path / "accounts.db"
    (tmp_path / ".env").write_text(f"KICRAFT_USERS_DB={database}\n")
    monkeypatch.setenv("KICRAFT_USERS_DB", "")
    monkeypatch.delenv("KICRAFT_USERS_DB")
    state = tmp_path / "watchdog.json"
    proc = tmp_path / "proc"
    boot = proc / "sys/kernel/random/boot_id"
    boot.parent.mkdir(parents=True)
    boot.write_text("test-boot\n")
    monkeypatch.setattr(idle, "_PROC", proc)
    monkeypatch.setattr(idle, "datetime", _Clock)
    monkeypatch.setenv("KICRAFT_BUILD_SLOTS", "1")
    monkeypatch.setenv("KICRAFT_BUILD_SLOTS_DIR", str(tmp_path / "slots"))
    activity = idle.DeploymentActivity(database)
    pids = {"web": 120, "build_worker": 121}
    for role, pid in pids.items():
        process = proc / str(pid)
        process.mkdir()
        (process / "cmdline").write_bytes(f"python3\0-m\0kicraft.server.{role}\0".encode())
        (process / "cwd").symlink_to(tmp_path, target_is_directory=True)
        (process / "stat").write_text(f"{pid} (python) S " + "0 " * 18 + f"{pid * 2}\n")
        with monkeypatch.context() as registration:
            registration.setattr(os, "getpid", lambda: pid)
            activity.register_service(role)
    with sqlite3.connect(database) as db:
        for table in ("projects", "build_jobs", "support_investigations"):
            db.execute(f"CREATE TABLE {table} (status TEXT)")
        db.execute("CREATE TABLE app_settings (key TEXT, value TEXT)")
        db.execute("INSERT INTO app_settings VALUES (?, ?)", (
            "build_worker_heartbeat", _UTC_NOW.isoformat(),
        ))

    host = SimpleNamespace(
        pids=pids, database=database, activity=activity, state=state, now=0,
        web_healthy=True, requested=[], eligible_slots=True,
    )
    monkeypatch.setattr(watchdog, "monotonic", lambda: host.now)
    monkeypatch.setattr(control, "active_pid", pids.__getitem__)
    monkeypatch.setattr(control, "managed_checkout", lambda repo: repo == tmp_path)

    monkeypatch.setattr(control, "local_web_healthy", lambda: host.web_healthy)
    monkeypatch.setattr(idle, "_inspect_slots", lambda *_: {
        "held": 0, "strict_leaks": 0, "owner_unknown": 0, "orphans": 0, "ok": host.eligible_slots,
    })

    def restart(*roles):
        for gate in (activity.drain_intent, activity.admission_lock, activity.restart_lock):
            with pytest.raises(BlockingIOError), idle._lease(gate, fcntl.LOCK_EX):
                pytest.fail("recovery did not hold the deployment lease")
        saved = json.loads(state.read_text())["roles"]
        assert all(saved[role]["restart_at"] == host.now for role in roles)
        host.requested.append(roles)

    def tick(*args):
        host.now += 20
        return watchdog.main(["--state", str(state), *args])

    monkeypatch.setattr(control, "try_restart", restart)
    host.tick = tick
    return host


def test_requires_three_consecutive_failures(host):
    host.web_healthy = False
    for _ in range(2):
        assert host.tick() == 0
        assert host.requested == []
    host.web_healthy = True
    host.tick()
    host.web_healthy = False
    for _ in range(2):
        host.tick()
        assert host.requested == []
    host.tick()
    assert host.requested == [("web",)]


def test_recovers_only_if_confirmation_is_still_unhealthy(host, monkeypatch):
    host.web_healthy = False
    host.tick()
    host.tick()
    probe = iter((False, True))
    with monkeypatch.context() as recheck:
        recheck.setattr(control, "local_web_healthy", lambda: next(probe))
        host.tick()
    for _ in range(2):
        host.tick()
        assert host.requested == []
    host.tick()
    assert host.requested == [("web",)]


@pytest.mark.parametrize("change", ["unit-stopped", "unit-pid", "snapshot-pid", "registration-pid", "pid-reused"])
def test_disagreement_during_snapshot_vetoes_recovery(host, monkeypatch, caplog, change):
    host.web_healthy = False
    host.tick()
    host.tick()
    snapshot = idle.snapshot

    def changed(*args):
        report = snapshot(*args)
        assert report["activity_idle"]
        if change == "unit-stopped":
            host.pids["web"] = 0
        elif change == "unit-pid":
            host.pids["web"] = host.pids["build_worker"]
        elif change == "snapshot-pid":
            report["service_pids"]["web"] = host.pids["build_worker"]
        elif change == "registration-pid":
            marker = host.activity.path / "web.json"
            record = json.loads(marker.read_text())
            record["pid"] = host.pids["build_worker"]
            marker.write_text(json.dumps(record))
        else:
            stat = idle._PROC / str(host.pids["web"]) / "stat"
            stat.write_text(f"{host.pids['web']} (python) S " + "0 " * 18 + "9999\n")
        return report

    monkeypatch.setattr(idle, "snapshot", changed)
    assert host.tick() == 0
    assert host.requested == []
    assert "Deferring recovery" in caplog.text


def test_pid_reuse_does_not_inherit_a_failure_streak(host, monkeypatch):
    host.web_healthy = False
    host.tick()
    host.tick()
    pid = host.pids["web"]
    (idle._PROC / str(pid) / "stat").write_text(f"{pid} (python) S " + "0 " * 18 + "9999\n")
    with monkeypatch.context() as registration:
        registration.setattr(os, "getpid", lambda: pid)
        host.activity.register_service("web")
    for _ in range(2):
        host.tick()
        assert host.requested == []
    host.tick()
    assert host.requested == [("web",)]


def test_cooldown_survives_a_failed_request_but_does_not_block_other_role(host, monkeypatch):
    host.web_healthy = False
    host.tick()
    host.tick()
    restart = control.try_restart

    def fail(*roles):
        restart(*roles)
        raise subprocess.CalledProcessError(1, "systemctl")

    with monkeypatch.context() as failed_restart:
        failed_restart.setattr(control, "try_restart", fail)
        assert host.tick() == 1
    requested_at = host.now
    monkeypatch.setattr(control, "worker_healthy", lambda *_: False)
    for _ in range(3):
        assert host.tick() == 0
    assert host.requested == [("web",), ("build_worker",)]
    host.now = requested_at + 299 - 20
    host.tick()
    assert host.requested == [("web",), ("build_worker",)]
    host.now = requested_at + 300 - 20
    host.tick()
    assert host.requested == [("web",), ("build_worker",), ("web",)]


@pytest.mark.parametrize("blocker", ["admitted-project", "unobservable-slots"])
def test_occupied_or_unobservable_guard_defers_recovery(host, caplog, blocker):
    host.web_healthy = False
    if blocker == "admitted-project":
        with sqlite3.connect(host.database) as db:
            db.execute("INSERT INTO projects VALUES ('running')")
    else:
        host.eligible_slots = False
    for _ in range(3):
        host.tick()
    assert host.requested == []
    assert "activity is present or not fully observable" in caplog.text
    if blocker == "admitted-project":
        with sqlite3.connect(host.database) as db:
            assert db.execute("SELECT status FROM projects").fetchone() == ("running",)
            db.execute("DELETE FROM projects")
    else:
        host.eligible_slots = True
    host.tick()
    assert host.requested == [("web",)]


@pytest.mark.parametrize("gate", ["drain_intent", "admission_lock", "restart_lock"])
def test_busy_deployment_lease_defers_without_waiting(host, caplog, monkeypatch, gate):
    lease = idle._lease

    def nonblocking(path, mode, *, create=False, wait=False):
        assert not wait, "watchdog recovery must not wait on deployment leases"
        return lease(path, mode, create=create, wait=wait)

    monkeypatch.setattr(idle, "_lease", nonblocking)
    host.web_healthy = False
    host.tick()
    host.tick()
    with idle._lease(getattr(host.activity, gate), fcntl.LOCK_EX):
        host.tick()
    assert host.requested == []
    assert "deployment lease is busy or unavailable" in caplog.text
    host.tick()
    assert host.requested == [("web",)]


def test_stale_worker_recovers_without_weakening_activity_guard(host):
    old = (_UTC_NOW - timedelta(minutes=5)).isoformat()
    with sqlite3.connect(host.database) as db:
        db.execute("UPDATE app_settings SET value=?", (old,))
        db.execute("INSERT INTO build_jobs VALUES ('queued')")
    for _ in range(3):
        host.tick()
    assert host.requested == []
    with sqlite3.connect(host.database) as db:
        assert db.execute("SELECT status FROM build_jobs").fetchone() == ("queued",)
        db.execute("DELETE FROM build_jobs")
    host.tick()
    assert host.requested == [("build_worker",)]
    with sqlite3.connect(host.database) as db:
        assert db.execute("SELECT value FROM app_settings").fetchone() == (old,)


def test_public_only_outage_does_not_restart_services(host, monkeypatch, caplog):
    endpoint = "https://example.invalid/healthz"

    def timeout(args, *, capture_output, check, timeout):
        assert args[-1] == endpoint
        raise subprocess.TimeoutExpired(args[0], timeout)

    monkeypatch.setattr(watchdog.subprocess, "run", timeout)
    for _ in range(3):
        assert host.tick("--public-url", endpoint) == 0
    assert host.requested == []
    assert "Public HTTPS health probe failed" in caplog.text


def test_inactive_unit_is_never_started(host):
    host.pids["web"] = 0
    host.web_healthy = False
    for _ in range(4):
        host.tick()
    assert host.requested == []


def test_corrupt_state_is_not_reset_or_used_for_recovery(host):
    host.web_healthy = False
    host.state.write_text('{"boot_id":"test-boot","roles":null}')
    for _ in range(3):
        assert host.tick() == 1
    assert host.requested == []
    assert host.state.read_text() == '{"boot_id":"test-boot","roles":null}'
