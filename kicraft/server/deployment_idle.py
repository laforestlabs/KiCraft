"""Read-only production idle checks and the work signals they depend on.

Linux service identities bind registration to the actual processes, not to an
old marker or the checkout's current source. Evaluate uses kernel-held leases;
off-host load tests need durable registration because an SSH disconnect does
not prove that their traffic stopped. An idle check is a snapshot, not a
reservation against new Design/Build/Support work.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sqlite3
import subprocess
import threading
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from kicraft.build_slots import slot_count, slots_dir
from kicraft.fsutil import atomic_write_text

from .config import Settings, load_dotenv

_PROTOCOL = 1
_ROLES = {"web", "build_worker"}
_PROC = Path("/proc")
_DEPLOY_SCRIPTS = {"deploy-production.sh", "restart-web.sh", "restart-build-worker.sh"}
_UPDATE_COMMANDS = {
    "am", "apply", "checkout", "cherry-pick", "commit", "merge", "pull", "rebase",
    "reset", "restore", "switch", "update-ref",
}
_SLOT_SUMMARY = re.compile(r"slots: (\d+) held / (\d+) total · strict leaks: (\d+)")


class VisibilityError(ValueError):
    """An idle-check input could not be established."""


@contextmanager
def _lease(path: Path, mode: int, *, create: bool = False, wait: bool = False):
    with path.open("a+b" if create else "rb") as lock:
        fcntl.flock(lock, mode if wait else mode | fcntl.LOCK_NB)
        yield


def _start_ticks(proc: Path) -> int:
    return int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DeploymentActivity:
    def __init__(self, database: Path) -> None:
        database = database.resolve()
        self.path = database.with_suffix(database.suffix + ".deployment-activity")
        self.restart_lock = self.path / "restart.lock"
        self.evaluate_lock = self.path / "evaluate.lock"
        self.remote = self.path / "remote-loadtests"

    def _prepare(self) -> None:
        self.path.mkdir(mode=0o700, exist_ok=True)
        self.remote.mkdir(mode=0o700, exist_ok=True)

    def register_service(self, role: str) -> None:
        """Advertise this process's actual database scope and build gate."""
        if role not in _ROLES:
            raise ValueError(f"Unknown deployment service role: {role}")
        self._prepare()
        # Never replace the lock inode: a prior reader or worker may still hold it.
        self.restart_lock.touch(mode=0o600, exist_ok=True)
        self.evaluate_lock.touch(mode=0o600, exist_ok=True)
        pid = os.getpid()
        registration = {
            "protocol": _PROTOCOL,
            "pid": pid,
            "start_ticks": _start_ticks(_PROC / str(pid)),
            "boot_id": (_PROC / "sys/kernel/random/boot_id").read_text().strip(),
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "slots_dir": str(slots_dir().resolve()),
            "slot_count": slot_count(),
        }
        atomic_write_text(self.path / f"{role}.json", json.dumps(registration) + "\n")

    def start_evaluation(self, target) -> threading.Thread:
        """Take the lease before starting the worker, including its startup gap."""
        self._prepare()
        with ExitStack() as startup:
            startup.enter_context(_lease(self.restart_lock, fcntl.LOCK_SH, create=True))
            # The exclusive observation probe is momentary, not a restart denial.
            startup.enter_context(_lease(self.evaluate_lock, fcntl.LOCK_SH, create=True, wait=True))
            leases = startup.pop_all()

        def run() -> None:
            with leases:
                target()

        thread = threading.Thread(target=run, daemon=True)
        try:
            thread.start()
        except BaseException:
            leases.close()
            raise
        return thread

    def evaluate_active(self) -> bool:
        # Exclusivity is tested and released immediately, without modifying the file.
        with self.evaluate_lock.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def begin_remote_loadtest(self) -> str:
        self._prepare()
        with _lease(self.restart_lock, fcntl.LOCK_SH, create=True):
            token = uuid4().hex
            with (self.remote / token).open("xb") as lease:
                lease.write(datetime.now(timezone.utc).isoformat().encode())
                lease.flush()
                os.fsync(lease.fileno())
            _sync_dir(self.remote)
            _sync_dir(self.path)
            _sync_dir(self.path.parent)
            return token

    def finish_remote_loadtest(self, token: str) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("Invalid off-host load-test lease ID")
        (self.remote / token).unlink()
        _sync_dir(self.remote)


def _host_processes(repo: Path) -> tuple[dict[str, list[Path]], dict[str, int]]:
    services: dict[str, list[Path]] = {role: [] for role in sorted(_ROLES)}
    counts = Counter(build=0, eval=0, loadtest=0, update=0, unreadable=0)
    for proc in _PROC.iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = [os.fsdecode(arg) for arg in (proc / "cmdline").read_bytes().split(b"\0") if arg]
            if not argv:
                continue
            names = {Path(arg).name for arg in argv if not arg.startswith("-")}
            if len(argv) > 2 and argv[1] == "-m" and re.fullmatch(
                r"python(?:[0-9.]+)?", Path(argv[0]).name
            ):
                role = argv[2].removeprefix("kicraft.server.")
                if role in services and argv[2] == f"kicraft.server.{role}":
                    if (proc / "cwd").resolve(strict=True) == repo:
                        services[role].append(proc)
            if any(arg.startswith("kicraft.eval.") for arg in argv) or any(
                name.startswith("kicraft-eval-") for name in names
            ):
                counts["eval"] += 1
            if "kicraft.loadtest" in argv or names & {"kicraft-loadtest", "box-loadtest.sh"}:
                counts["loadtest"] += 1
            if (
                ("kicraft.design.cli_app" in argv or "kicraft" in names)
                and set(argv) & {"build", "place", "manual-route", "replay"}
            ) or names & {"route.py", "solve_subcircuits.py"}:
                counts["build"] += 1
            if names & _DEPLOY_SCRIPTS or (
                "kicraft.server.deployment_idle" in argv and "restart" in argv
                and int(proc.name) != os.getpid()
            ) or (
                Path(argv[0]).name == "git"
                and set(argv[1:]) & _UPDATE_COMMANDS
                and (str(repo) in argv[1:] or (proc / "cwd").resolve(strict=True) == repo)
            ):
                counts["update"] += 1
        except FileNotFoundError:
            continue  # process exited during this snapshot
        except PermissionError:
            counts["unreadable"] += 1
    return services, dict(counts)


def _registered_slots(
    activity: DeploymentActivity, services: dict[str, list[Path]],
) -> tuple[str, int, datetime]:
    boot = (_PROC / "sys/kernel/random/boot_id").read_text().strip()
    slots = set()
    worker_since = None
    for role, processes in services.items():
        if len(processes) != 1:
            raise VisibilityError(f"Expected one serving {role} process")
        proc = processes[0]
        try:
            record = json.loads((activity.path / f"{role}.json").read_text())
        except (OSError, ValueError) as exc:
            raise VisibilityError(f"Serving {role} has no readable idle-monitor registration") from exc
        if not isinstance(record, dict) or (
            record.get("protocol"), record.get("pid"), record.get("start_ticks"), record.get("boot_id")
        ) != (_PROTOCOL, int(proc.name), _start_ticks(proc), boot):
            raise VisibilityError(f"Idle-monitor registration does not match the current {role}")
        directory, count = record.get("slots_dir"), record.get("slot_count")
        if not isinstance(directory, str) or not Path(directory).is_absolute() or (
            type(count) is not int or count <= 0
        ):
            raise VisibilityError(f"Serving {role} build slots are disabled or unverified")
        slots.add((directory, count))
        if role == "build_worker":
            worker_since = datetime.fromisoformat(record.get("registered_utc"))
            if worker_since.tzinfo is None:
                raise VisibilityError("Build worker registration has no UTC time")
    if len(slots) != 1 or worker_since is None:
        raise VisibilityError("Serving web and worker disagree about the build gate")
    directory, count = slots.pop()
    return directory, count, worker_since


def _db_work(database: Path) -> dict:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("BEGIN")
        counts = db.execute("""SELECT
            (SELECT COUNT(*) FROM projects WHERE status='running'),
            (SELECT COUNT(*) FROM build_jobs WHERE status IN ('queued','running')),
            (SELECT COUNT(*) FROM support_investigations WHERE status IN ('queued','running'))
        """).fetchone()
        beat = db.execute("SELECT value FROM app_settings WHERE key='build_worker_heartbeat'").fetchone()
    timestamp = datetime.fromisoformat(beat[0]) if beat else None
    age = (datetime.now(timezone.utc) - timestamp).total_seconds() if timestamp and timestamp.tzinfo else None
    return dict(zip(("projects", "builds", "support"), counts),
                heartbeat_age_s=age, heartbeat_utc=timestamp.isoformat() if timestamp else None)


def _inspect_slots(repo: Path, directory: str, count: int) -> dict:
    result = subprocess.run(
        [str(repo / "deploy/check-build-slots.sh")], cwd=repo, capture_output=True,
        env={**os.environ, "KICRAFT_BUILD_SLOTS_DIR": directory, "KICRAFT_BUILD_SLOTS": str(count)},
        text=True, timeout=10,
    )
    lines = result.stdout.splitlines()
    footer = _SLOT_SUMMARY.fullmatch(lines[-1]) if lines else None
    if footer is None:
        raise VisibilityError("Build-slot count or ownership is not observable")
    held, total, leaks = map(int, footer.groups())
    return {"held": held, "total": total, "strict_leaks": leaks,
            "owner_unknown": any("owner unknown" in line for line in lines),
            "orphans": sum(line.startswith("orphan build process ") for line in lines),
            "ok": result.returncode == 0 and total == count}


def snapshot(repo: Path, database: Path) -> dict:
    """Aggregate observations only; never print process arguments or DB rows."""
    activity = DeploymentActivity(database)
    report: dict = {"utc": datetime.now(timezone.utc).isoformat(), "blockers": []}
    blockers = report["blockers"]
    try:
        services, counts = _host_processes(repo.resolve())
        report["host"] = counts
        if any(counts.values()):
            blockers.append("Host activity present or process visibility incomplete")
        work = _db_work(database)
        report["work"] = work
        if any(work[k] for k in ("projects", "builds", "support")):
            blockers.append("Projects, build jobs, or support work are active")
        age = work["heartbeat_age_s"]
        if age is None or not 0 <= age <= 15:
            blockers.append("Build worker heartbeat is missing or stale")
        directory, count, worker_since = _registered_slots(activity, services)
        if work["heartbeat_utc"] is None or datetime.fromisoformat(work["heartbeat_utc"]) < worker_since:
            blockers.append("Build worker has not heartbeated since it registered")
        if not activity.restart_lock.is_file():
            blockers.append("Restart gate is missing")
        evaluate = activity.evaluate_active()
        remote = sum(1 for _ in activity.remote.iterdir())
        report.update(evaluate=evaluate, remote_loadtests=remote)
        if evaluate or remote:
            blockers.append("Evaluate or a registered off-host load test is active")
        slots = _inspect_slots(repo, directory, count)
        report["slots"] = slots
        if not slots["ok"] or any(slots[k] for k in ("held", "strict_leaks", "owner_unknown", "orphans")):
            blockers.append("Build slots are occupied or not fully observable")
        latest_services, latest_counts = _host_processes(repo.resolve())
        if latest_services != services or _registered_slots(activity, latest_services) != (
            directory, count, worker_since,
        ):
            blockers.append("Serving identities changed during the snapshot")
        if latest_counts != counts and any(latest_counts.values()):
            blockers.append("Host activity changed during the snapshot")
        if (not evaluate and activity.evaluate_active()) or (not remote and any(activity.remote.iterdir())):
            blockers.append("Evaluate or off-host load-test activity started during the snapshot")
    except VisibilityError as exc:
        blockers.append(str(exc))
    except (OSError, ValueError, TypeError, IndexError, sqlite3.Error, subprocess.SubprocessError):
        blockers.append("Could not read complete production idle evidence")
    report["idle"] = not blockers
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="Print a read-only JSON idle snapshot")
    commands.add_parser("restart", help="Repeat the idle guard and then run the canonical restart")
    commands.add_parser("begin-loadtest", help="Register an off-host test before it sends traffic")
    finish = commands.add_parser("finish-loadtest", help="Clear the lease after all traffic stops")
    finish.add_argument("id")
    args = parser.parse_args(argv)
    launcher_env = dict(os.environ)
    load_dotenv()
    database = Path(os.environ.get("KICRAFT_USERS_DB", str(Settings.users_db_path)))
    activity = DeploymentActivity(database)
    if args.command == "begin-loadtest":
        print(activity.begin_remote_loadtest())
    elif args.command == "finish-loadtest":
        activity.finish_remote_loadtest(args.id)
    elif args.command == "restart":
        try:
            with _lease(activity.restart_lock, fcntl.LOCK_EX):
                result = snapshot(Path.cwd(), database)
                print(json.dumps(result, indent=2), flush=True)
                if not result["idle"]:
                    return 1
                return subprocess.run(["./deploy/deploy-production.sh"], env=launcher_env).returncode
        except BlockingIOError:
            print(json.dumps({"idle": False, "blockers": ["Evaluate or restart holds the gate"]}))
            return 1
        except FileNotFoundError:
            print(json.dumps({"idle": False, "blockers": ["Restart gate is not installed"]}))
            return 1
    else:
        result = snapshot(Path.cwd(), database)
        print(json.dumps(result, indent=2))
        return 0 if result["idle"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
