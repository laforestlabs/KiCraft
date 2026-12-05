import fcntl
import json
import os
import sqlite3
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kicraft.server import deployment_idle as idle


def _script(path, body):
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o700)


def _process(proc, pid, *args, cwd):
    process = proc / str(pid)
    process.mkdir()
    (process / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in args) + b"\0")
    (process / "cwd").symlink_to(cwd, target_is_directory=True)
    (process / "stat").write_text(f"{pid} (python) S " + "0 " * 18 + f"{pid * 2}\n")
    return process


@pytest.fixture
def instrumented_host(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    deploy = repo / "deploy"
    deploy.mkdir(parents=True)
    proc = tmp_path / "proc"
    boot = proc / "sys/kernel/random/boot_id"
    boot.parent.mkdir(parents=True)
    boot.write_text("test-boot\n")
    monkeypatch.setattr(idle, "_PROC", proc)
    monkeypatch.chdir(repo)
    database = tmp_path / "accounts.db"
    monkeypatch.setenv("KICRAFT_USERS_DB", str(database))
    with sqlite3.connect(database) as db:
        for table in ("projects", "build_jobs", "support_investigations"):
            db.execute(f"CREATE TABLE {table} (status TEXT)")
        db.execute("CREATE TABLE app_settings (key TEXT, value TEXT)")
        db.execute("INSERT INTO app_settings VALUES (?, ?)", (
            "build_worker_heartbeat", "",
        ))
    activity = idle.DeploymentActivity(database)
    for role, pid in (("web", 120), ("build_worker", 121)):
        _process(proc, pid, "python3", "-m", f"kicraft.server.{role}", cwd=repo)
        with monkeypatch.context() as registration:
            registration.setattr(os, "getpid", lambda: pid)
            registration.setenv("KICRAFT_BUILD_SLOTS", "1")
            registration.setenv("KICRAFT_BUILD_SLOTS_DIR", str(tmp_path / "slots"))
            activity.register_service(role)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE app_settings SET value=?", (datetime.now(timezone.utc).isoformat(),))
    _script(deploy / "check-build-slots.sh", 'echo "slots: 0 held / 1 total · strict leaks: 0"\n')
    return repo, database, activity


@pytest.mark.parametrize("blocker", ["project", "build", "support", "slot", "host", "heartbeat",
                                     "previous-worker-heartbeat"])
def test_read_only_snapshot_fails_closed_on_active_or_unverified_work(instrumented_host, blocker):
    repo, database, _ = instrumented_host
    assert idle.snapshot(repo, database)["idle"]
    with sqlite3.connect(database) as db:
        if blocker == "project":
            db.execute("INSERT INTO projects VALUES ('running')")
        elif blocker == "build":
            db.execute("INSERT INTO build_jobs VALUES ('queued')")
        elif blocker == "support":
            db.execute("INSERT INTO support_investigations VALUES ('running')")
        elif blocker in {"heartbeat", "previous-worker-heartbeat"}:
            old = datetime.now(timezone.utc) - timedelta(seconds=120 if blocker == "heartbeat" else 1)
            db.execute("UPDATE app_settings SET value=?", (old.isoformat(),))
    if blocker == "slot":
        _script(repo / "deploy/check-build-slots.sh", 'echo "slots: 1 held / 1 total · strict leaks: 0"\n')
    if blocker == "host":
        _process(idle._PROC, 122, "python3", "-m", "kicraft.eval.self_eval", "private-value", cwd=repo)
    report = idle.snapshot(repo, database)
    assert not report["idle"]
    assert report["blockers"]
    assert "private-value" not in json.dumps(report)


def test_stale_or_missing_serving_registration_is_not_idle(instrumented_host):
    repo, database, activity = instrumented_host
    marker = activity.path / "web.json"
    marker.unlink()
    assert "no readable idle-monitor registration" in idle.snapshot(repo, database)["blockers"][0]
    marker.write_text(json.dumps({"protocol": 1, "pid": 120, "start_ticks": 1, "boot_id": "test-boot"}))
    assert "does not match" in idle.snapshot(repo, database)["blockers"][0]


def test_evaluate_lease_and_restart_are_mutually_exclusive(instrumented_host):
    repo, database, activity = instrumented_host
    entered, release = threading.Event(), threading.Event()

    def work():
        entered.set()
        release.wait(5)

    worker = activity.start_evaluation(work)
    try:
        assert entered.wait(2)
        assert idle.snapshot(repo, database)["evaluate"] is True
        assert idle.main(["restart"]) == 1
    finally:
        release.set()
        worker.join(2)
    with idle._lease(activity.restart_lock, fcntl.LOCK_EX):
        with pytest.raises(BlockingIOError):
            activity.start_evaluation(work)
        with pytest.raises(BlockingIOError):
            activity.begin_remote_loadtest()
    assert idle.snapshot(repo, database)["idle"]


def test_registered_remote_load_prevents_restart_until_finished(instrumented_host):
    repo, database, activity = instrumented_host
    _script(repo / "deploy/deploy-production.sh", 'printf launched > actual-restart\nexit 23\n')
    token = activity.begin_remote_loadtest()
    reopened = idle.DeploymentActivity(database)
    assert idle.snapshot(repo, database)["remote_loadtests"] == 1
    assert idle.main(["restart"]) == 1
    assert not (repo / "actual-restart").exists()
    reopened.finish_remote_loadtest(token)
    assert idle.main(["restart"]) == 23
    assert (repo / "actual-restart").read_text() == "launched"


@pytest.mark.parametrize("generator_rc, retained", [(0, False), (7, False), (143, True)])
def test_remote_runner_releases_only_a_finished_foreground_test(tmp_path, generator_rc, retained):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "ssh", '''
case "$3" in
  *begin-loadtest) touch "$LEASE_FILE"; echo 0123456789abcdef0123456789abcdef;;
  *finish-loadtest*) rm "$LEASE_FILE";;
  *) exit 99;;
esac
''')
    wrapper = Path(__file__).resolve().parents[1] / "scripts/run-remote-loadtest.sh"
    lease = tmp_path / "lease"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "LEASE_FILE": str(lease)}
    completed = subprocess.run([
        "bash", str(wrapper), "test-host", "bash", "-c",
        f'test -f "$LEASE_FILE" && test -n "$KICRAFT_REMOTE_LOADTEST_LEASE" && exit {generator_rc}',
    ], env=env, capture_output=True, timeout=5)
    assert completed.returncode == generator_rc
    assert lease.exists() is retained
