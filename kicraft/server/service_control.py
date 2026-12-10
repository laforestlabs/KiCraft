"""Checkout ownership and health-checked restart for the production user units."""
from __future__ import annotations

import argparse
import http.client
import os
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .config import Settings, load_dotenv

ROLE_UNITS = {"web": "kicraft-web.service", "build_worker": "kicraft-build-worker.service"}
HEALTH_PATH = "/healthz"
HEALTH_BODY = b"ok\n"


def managed_checkout(repo: Path) -> bool:
    """An explicit per-host opt-in, scoped to the checked-out production path."""
    marker = Path.home() / ".config/kicraft/user-service-checkout"
    try:
        return marker.read_text(encoding="utf-8").strip() == str(repo.resolve())
    except FileNotFoundError:
        return False


def unmanaged_launch(role: str) -> bool:
    managed = managed_checkout(Path.cwd())
    declared = os.environ.get("KICRAFT_USER_SERVICE")
    if declared is not None and (declared != role or not managed):
        raise RuntimeError("systemd user unit has no matching checkout ownership")
    return managed and declared is None


def active_pid(role: str) -> int:
    observed = subprocess.check_output(
        ["systemctl", "--user", "show", "--property=MainPID,ActiveState", ROLE_UNITS[role]],
        text=True, timeout=5,
    )
    properties = dict(line.split("=", 1) for line in observed.splitlines())
    return int(properties["MainPID"]) if properties["ActiveState"] == "active" else 0


def _restart(action: str, roles: tuple[str, ...]) -> None:
    subprocess.run(
        ["systemctl", "--user", action, *(ROLE_UNITS[role] for role in roles)],
        check=True, timeout=70,
    )


def restart(*roles: str) -> None:
    _restart("restart", roles)


def try_restart(*roles: str) -> None:
    _restart("try-restart", roles)


def local_web_healthy(port: int = 8080) -> bool:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", HEALTH_PATH)
        response = conn.getresponse()
        return response.status == 200 and response.read(len(HEALTH_BODY) + 1) == HEALTH_BODY
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def worker_healthy(database: Path, pid: int) -> bool:
    from . import deployment_idle as idle

    if not pid:
        return False
    activity = idle.DeploymentActivity(database)
    try:
        boot = (idle._PROC / "sys/kernel/random/boot_id").read_text().strip()
        record = idle._service_registration(activity, "build_worker", idle._PROC / str(pid), boot)
        work = idle._db_work(database)
        age, heartbeat = work["heartbeat_age_s"], work["heartbeat_utc"]
        return bool(age is not None and 0 <= age <= 15 and heartbeat
                    and datetime.fromisoformat(heartbeat) >= datetime.fromisoformat(record["registered_utc"]))
    except (idle.VisibilityError, OSError, ValueError, TypeError, KeyError, sqlite3.Error):
        return False


def wait_ready(database: Path, timeout: float = 30) -> bool:
    """Validate both fresh systemd instances before opening the admission pause."""
    from . import deployment_idle as idle

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pids = {role: active_pid(role) for role in ROLE_UNITS}
        if pids["web"] and local_web_healthy() and worker_healthy(database, pids["build_worker"]):
            report = idle.snapshot(Path.cwd(), database)
            if report["observable"] and report["service_pids"] == pids:
                return True
        time.sleep(0.25)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("mode", "restart"))
    args = parser.parse_args(argv)
    managed = managed_checkout(Path.cwd())
    if args.command == "mode":
        print("user" if managed else "legacy")
        return 0

    from .deployment_idle import DeploymentActivity

    load_dotenv()
    database = Path(os.environ.get("KICRAFT_USERS_DB", str(Settings.users_db_path)))
    admission = DeploymentActivity(database).admission_lock
    try:
        fd = int(os.environ.get("KICRAFT_DEPLOY_ADMISSION_FD", "-1"))
        supplied = os.fstat(fd)
        expected = admission.stat()
        if not managed or (supplied.st_dev, supplied.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("wrong checkout or admission descriptor")
    except (OSError, ValueError):
        parser.error("managed restart requires the checked-out owner and the deployment admission lease")

    restart(*ROLE_UNITS)
    if not wait_ready(database):
        print("managed services did not both become ready", flush=True)
        return 1
    print("production health passed: managed web and build worker are ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
