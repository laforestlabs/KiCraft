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
import sys
import threading
import time
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from kicraft.build_slots import slot_count, slots_dir
from kicraft.fsutil import atomic_write_text

from .config import Settings, load_dotenv
from .work_admission import ProductionDraining, activity_directory, admit_new_work

_PROTOCOL = 2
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
        yield lock.fileno()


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
        self.database = database.resolve()
        self.path = activity_directory(self.database)
        self.admission_lock = self.path / "admission.lock"
        self.drain_intent = self.path / "drain-intent.lock"
        self.project_workers = self.path / "project-workers.lock"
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
        self.admission_lock.touch(mode=0o600, exist_ok=True)
        self.drain_intent.touch(mode=0o600, exist_ok=True)
        self.project_workers.touch(mode=0o600, exist_ok=True)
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
        with admit_new_work(self.database):
            return self._start_evaluation(target)

    def _start_evaluation(self, target) -> threading.Thread:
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
        return _held(self.evaluate_lock)

    def begin_remote_loadtest(self) -> str:
        self._prepare()
        with admit_new_work(self.database), _lease(self.restart_lock, fcntl.LOCK_SH, create=True):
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


def _service_registration(activity: DeploymentActivity, role: str, proc: Path, boot: str) -> dict:
    try:
        record = json.loads((activity.path / f"{role}.json").read_text())
    except (OSError, ValueError) as exc:
        raise VisibilityError(f"Serving {role} has no readable idle-monitor registration") from exc
    if not isinstance(record, dict) or (
        record.get("protocol"), record.get("pid"), record.get("start_ticks"), record.get("boot_id")
    ) != (_PROTOCOL, int(proc.name), _start_ticks(proc), boot):
        raise VisibilityError(f"Idle-monitor registration does not match the current {role}")
    return record


def _registered_slots(
    activity: DeploymentActivity, services: dict[str, list[Path]],
) -> tuple[str, int, datetime]:
    boot = (_PROC / "sys/kernel/random/boot_id").read_text().strip()
    slots = set()
    worker_since = None
    for role, processes in services.items():
        if len(processes) != 1:
            raise VisibilityError(f"Expected one serving {role} process")
        record = _service_registration(activity, role, processes[0], boot)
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


def _held(path: Path) -> bool:
    # Probing the lock never alters the file or admits work.
    try:
        with _lease(path, fcntl.LOCK_EX):
            return False
    except BlockingIOError:
        return True


def snapshot(repo: Path, database: Path) -> dict:
    """Aggregate observations only; never print process arguments or DB rows."""
    activity = DeploymentActivity(database)
    report: dict = {"utc": datetime.now(timezone.utc).isoformat(), "blockers": [],
                    "observable": False, "activity_idle": False}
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
        directory, count, worker_since = _registered_slots(activity, services)
        gates_present = all(p.is_file() for p in (
            activity.restart_lock, activity.admission_lock, activity.drain_intent,
        ))
        if not gates_present:
            blockers.append("Deployment gate is missing")
        evaluate = activity.evaluate_active()
        drivers = _held(activity.project_workers)
        report["project_workers"] = drivers
        if drivers:
            blockers.append("An admitted project driver has not exited")
        remote = sum(1 for _ in activity.remote.iterdir())
        report.update(evaluate=evaluate, remote_loadtests=remote)
        if evaluate or remote:
            blockers.append("Evaluate or a registered off-host load test is active")
        slots = _inspect_slots(repo, directory, count)
        report["slots"] = slots
        if not slots["ok"] or any(slots[k] for k in ("held", "strict_leaks", "owner_unknown", "orphans")):
            blockers.append("Build slots are occupied or not fully observable")
        beat = work["heartbeat_utc"]
        current_heartbeat = beat is not None and datetime.fromisoformat(beat) >= worker_since
        fresh_heartbeat = current_heartbeat and age is not None and 0 <= age <= 15
        latest_services, latest_counts = _host_processes(repo.resolve())
        identities_match = latest_services == services and _registered_slots(
            activity, latest_services,
        ) == (directory, count, worker_since)
        if not identities_match:
            blockers.append("Serving identities changed during the snapshot")
        if latest_counts != counts and any(latest_counts.values()):
            blockers.append("Host activity changed during the snapshot")
        if (not evaluate and activity.evaluate_active()) or (not remote and any(activity.remote.iterdir())):
            blockers.append("Evaluate or off-host load-test activity started during the snapshot")
        visible = (
            identities_match and not counts["unreadable"] and not latest_counts["unreadable"]
            and slots["ok"] and not slots["owner_unknown"] and gates_present
        )
        if visible:
            report["service_pids"] = {role: int(procs[0].name) for role, procs in latest_services.items()}
        # A hang recovery needs proof that nothing will be interrupted, not a
        # fresh heartbeat from the very process that may need restarting.
        report["activity_idle"] = visible and not blockers
        report["observable"] = visible and fresh_heartbeat
        if age is None or not 0 <= age <= 15:
            blockers.append("Build worker heartbeat is missing or stale")
        if not current_heartbeat:
            blockers.append("Build worker has not heartbeated since it registered")
    except VisibilityError as exc:
        blockers.append(str(exc))
    except (OSError, ValueError, TypeError, IndexError, sqlite3.Error, subprocess.SubprocessError):
        blockers.append("Could not read complete production idle evidence")
    report["idle"] = not blockers
    return report


def _print_snapshot(report) -> None:
    print(json.dumps(report, indent=2), flush=True)


def _restart(repo: Path, database: Path, launcher_env: dict[str, str], admission_fd: int) -> int:
    report = snapshot(repo, database)
    _print_snapshot(report)
    if not report["idle"]:
        return 1
    # Retain the admission pause if the controller goes away during the canonical
    # restart. Both launchers close the descriptor before detaching the daemons.
    result = subprocess.run(
        ["./deploy/deploy-production.sh"], cwd=repo, capture_output=True,
        env={**launcher_env, "KICRAFT_DEPLOY_ADMISSION_FD": str(admission_fd)},
        pass_fds=(admission_fd,), start_new_session=True,
    )
    print(json.dumps({"restart_exit": result.returncode}), flush=True)
    return result.returncode


def _check_tree(repo: Path, head: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if actual != head:
        raise VisibilityError("Serving checkout is not at the expected release")
    diff = subprocess.run(
        ["git", "--no-optional-locks", "diff", "--quiet", "HEAD", "--", ".", ":(exclude)tests/**"],
        cwd=repo, capture_output=True,
    )
    overlays = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "kicraft", "deploy", "scripts"],
        cwd=repo,
    )
    if diff.returncode or overlays:
        raise VisibilityError("Serving checkout has unrelated deployable differences")


def drain_and_restart(repo: Path, database: Path, launcher_env: dict[str, str], *,
                      timeout_s: float, base: str | None, candidate: str | None) -> int:
    """Pause new work, drain admitted work, and keep custody through cutover."""
    activity = DeploymentActivity(database)
    report = snapshot(repo, database)
    _print_snapshot(report)
    if not report["observable"]:
        return 1  # Never pause or act on a process that has not registered this protocol.
    if base:
        _check_tree(repo, base)
    deadline = time.monotonic() + timeout_s
    with ExitStack() as custody:
        custody.enter_context(_lease(activity.drain_intent, fcntl.LOCK_EX))
        while True:
            try:
                admission_fd = custody.enter_context(_lease(activity.admission_lock, fcntl.LOCK_EX))
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VisibilityError("Timed out waiting to acquire the admission pause")
                time.sleep(min(remaining, 0.25))
        previous = None
        while True:
            report = snapshot(repo, database)
            state = (report["observable"], report["blockers"])
            if state != previous:
                _print_snapshot(report)
                previous = state
            if not report["observable"]:
                return 1
            if report["idle"]:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VisibilityError("Timed out draining admitted work; admissions resumed")
            time.sleep(min(remaining, 1))
        custody.enter_context(_lease(activity.restart_lock, fcntl.LOCK_EX))
        if base and candidate:
            _check_tree(repo, base)
            ancestor = subprocess.run(
                ["git", "merge-base", "--is-ancestor", base, candidate], cwd=repo,
                capture_output=True,
            )
            if ancestor.returncode:
                raise VisibilityError("Candidate is not a fast-forward of the verified base")
            before = snapshot(repo, database)
            _print_snapshot(before)
            if not before["idle"]:
                return 1
            subprocess.run(["git", "merge", "--ff-only", candidate], cwd=repo, check=True,
                           pass_fds=(admission_fd,))
            _print_snapshot({"promoted": candidate})
            _check_tree(repo, candidate)
        return _restart(repo, database, launcher_env, admission_fd)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="Print a read-only JSON idle snapshot")
    commands.add_parser("restart", help="Repeat the idle guard and then run the canonical restart")
    drain = commands.add_parser("drain", help="Pause admissions, wait for work, then restart")
    drain.add_argument("--timeout-s", type=int, default=900)
    drain.add_argument("--base")
    drain.add_argument("--candidate")
    commands.add_parser("begin-loadtest", help="Register an off-host test before it sends traffic")
    finish = commands.add_parser("finish-loadtest", help="Clear the lease after all traffic stops")
    finish.add_argument("id")
    args = parser.parse_args(argv)
    if args.command == "drain":
        if args.timeout_s < 1 or bool(args.base) != bool(args.candidate):
            parser.error("drain requires a positive timeout and either both release SHAs or neither")
        if args.base and (args.base == args.candidate or any(
            not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha) for sha in (args.base, args.candidate)
        )):
            parser.error("drain requires distinct full release SHAs")
    launcher_env = dict(os.environ)
    load_dotenv()
    database = Path(os.environ.get("KICRAFT_USERS_DB", str(Settings.users_db_path)))
    activity = DeploymentActivity(database)
    if args.command == "begin-loadtest":
        try:
            print(activity.begin_remote_loadtest())
        except (ProductionDraining, BlockingIOError):
            print("Serving host is pausing new load tests for deployment.", file=sys.stderr)
            return 1
    elif args.command == "finish-loadtest":
        activity.finish_remote_loadtest(args.id)
    elif args.command in ("restart", "drain"):
        try:
            if args.command == "drain":
                return drain_and_restart(Path.cwd(), database, launcher_env, timeout_s=args.timeout_s,
                                         base=args.base, candidate=args.candidate)
            with _lease(activity.admission_lock, fcntl.LOCK_EX) as admission_fd, _lease(
                activity.restart_lock, fcntl.LOCK_EX,
            ):
                return _restart(Path.cwd(), database, launcher_env, admission_fd)
        except (BlockingIOError, FileNotFoundError):
            _print_snapshot({"idle": False, "blockers": ["A deployment gate is busy or unavailable"]})
            return 1
        except VisibilityError as exc:
            _print_snapshot({"idle": False, "blockers": [str(exc)]})
            return 1
        except subprocess.CalledProcessError as exc:
            _print_snapshot({"idle": False, "blockers": [f"Release operation exited {exc.returncode}"]})
            return 1
    else:
        result = snapshot(Path.cwd(), database)
        print(json.dumps(result, indent=2))
        return 0 if result["idle"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
