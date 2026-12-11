import fcntl
import json
import os
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kicraft.server import deployment_idle as idle
from kicraft.server.accounts import AccountStore
from kicraft.server.work_admission import ProductionDraining, active_project_worker, admit_new_work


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
    assert report["activity_idle"] is (blocker in {"heartbeat", "previous-worker-heartbeat"})
    if report["activity_idle"]:
        assert report["service_pids"] == {"web": 120, "build_worker": 121}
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


def test_loadtest_cli_refuses_new_lease_during_drain(instrumented_host, capsys):
    _, _, activity = instrumented_host
    assert idle.main(["begin-loadtest"]) == 0
    started = capsys.readouterr()
    token = started.out.strip()
    assert started.err == ""
    assert {path.name for path in activity.remote.iterdir()} == {token}

    with activity.admission_lock.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert idle.main(["begin-loadtest"]) == 1
        refused = capsys.readouterr()
        assert refused.out == ""
        assert refused.err == "Serving host is pausing new load tests for deployment.\n"
        assert {path.name for path in activity.remote.iterdir()} == {token}

    assert idle.main(["finish-loadtest", token]) == 0
    assert not list(activity.remote.iterdir())


def test_drain_blocks_new_admissions_but_waits_for_admitted_work(instrumented_host):
    repo, database, activity = instrumented_host
    _script(repo / "deploy/deploy-production.sh", """
lock=$(readlink "/proc/$$/fd/$KICRAFT_DEPLOY_ADMISSION_FD")
[[ "$lock" == */admission.lock ]]
if flock -n "$lock" true; then exit 19; fi
printf launched > actual-restart
""")
    remote = activity.begin_remote_loadtest()
    done = threading.Event()

    def finish():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                with admit_new_work(database):
                    time.sleep(0.01)
            except ProductionDraining:
                activity.finish_remote_loadtest(remote)
                done.set()
                return

    finisher = threading.Thread(target=finish)
    finisher.start()
    try:
        assert idle.main(["drain", "--timeout-s", "4"]) == 0
    finally:
        finisher.join(4)
    assert done.is_set()
    assert (repo / "actual-restart").read_text() == "launched"
    with admit_new_work(database):
        pass


def test_drain_timeout_reopens_admission_without_interrupting_work(instrumented_host):
    repo, database, _ = instrumented_host
    _script(repo / "deploy/deploy-production.sh", "touch actual-restart\n")
    with active_project_worker(database):
        assert idle.main(["drain", "--timeout-s", "1"]) == 1
        assert idle.snapshot(repo, database)["project_workers"]
        with admit_new_work(database):
            pass
    assert not (repo / "actual-restart").exists()


def test_drain_refuses_legacy_service_without_pausing(instrumented_host, capsys):
    repo, _, activity = instrumented_host
    (activity.path / "web.json").unlink()
    _script(repo / "deploy/deploy-production.sh", "touch actual-restart\n")
    assert idle.main(["drain", "--timeout-s", "1"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["observable"]
    assert not (repo / "actual-restart").exists()


def test_database_drain_preserves_existing_generation_build_and_parked_answers(tmp_path):
    store = AccountStore(tmp_path / "users.db", tmp_path / "projects")
    user = store.create_user("drain-test@example.net", "safe-local-test", tier="pro")
    store.consume_verification_token(store.create_verification_token(user.id))
    admitted = store.create_project(user.id, "existing project")
    parked = store.create_project(user.id, "parked project")
    store.finish_project(parked, "awaiting_input")
    report_id = store.create_support_report(board_code="KC-TEST12")
    activity = idle.DeploymentActivity(store.path)
    with idle._lease(activity.admission_lock, fcntl.LOCK_EX):
        with pytest.raises(ProductionDraining):
            store.create_project(user.id, "new project")
        with pytest.raises(ProductionDraining):
            store.begin_project_attempt(parked)
        with pytest.raises(ProductionDraining):
            store.create_investigation(report_id=report_id)
        with pytest.raises(ProductionDraining):
            store.enqueue_build(workspace=str(tmp_path / "standalone"))
        with pytest.raises(ProductionDraining):
            activity.begin_remote_loadtest()
        with pytest.raises(ProductionDraining):
            activity.start_evaluation(lambda: pytest.fail("draining Evaluate started"))
        generation = store.get_project(admitted).attempt_generation
        job_id = store.enqueue_build(workspace=str(tmp_path / "existing"), project_id=admitted,
                                     attempt_generation=generation)
        assert store.claim_next_build("drain-check").id == job_id
        assert store.finish_build(job_id, rc=0)
    assert store.get_project(parked).status == "awaiting_input"
    assert store.begin_project_attempt(parked) == 1


def test_drain_promotes_only_listed_fast_forward_and_checks_serving_overlay(instrumented_host):
    repo, _, _ = instrumented_host

    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=repo, text=True).strip()

    git("init", "-q")
    git("config", "user.email", "drain-test@example.net")
    git("config", "user.name", "Drain Test")
    serving = repo / "running-version"
    serving.write_text("base")
    _script(repo / "deploy/deploy-production.sh", "test \"$(cat running-version)\" = candidate\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    serving.write_text("candidate")
    git("commit", "-qam", "candidate")
    candidate = git("rev-parse", "HEAD")
    git("switch", "--detach", "--quiet", base)
    extra = repo / "deploy/untracked.sh"
    extra.touch()
    command = ["drain", "--timeout-s", "2", "--base", base, "--candidate", candidate]
    assert idle.main(command) == 1
    assert git("rev-parse", "HEAD") == base
    extra.unlink()
    assert idle.main(command) == 0
    assert git("rev-parse", "HEAD") == candidate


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
