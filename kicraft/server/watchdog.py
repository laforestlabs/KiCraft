"""One-shot health sampling and idle-only recovery for the production user units."""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from kicraft.fsutil import atomic_write_text

from . import deployment_idle as idle, service_control as control
from .config import Settings, load_dotenv

_ROLES = ("web", "build_worker")
_FAILURES_REQUIRED = 3
_COOLDOWN_S = 300
_LOG = logging.getLogger(__name__)
_OBSERVATION_ERRORS = (OSError, ValueError, TypeError, IndexError, KeyError, subprocess.SubprocessError)


class _InvalidState(ValueError):
    """Persisted watchdog state cannot safely authorize an automatic restart."""


@dataclass
class _RoleState:
    pid: int
    start_ticks: int
    failures: int
    restart_at: float | None

    def observe(self, identity: tuple[int, int], *, failed: bool) -> None:
        if (self.pid, self.start_ticks) != identity:
            self.pid, self.start_ticks = identity
            self.failures = 0
        self.failures = min(self.failures + 1, _FAILURES_REQUIRED) if failed else 0


def _load(path: Path, boot: str, now: float) -> dict[str, _RoleState]:
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {role: _RoleState(0, 0, 0, None) for role in _ROLES}
    try:
        raw = json.loads(text)
        if not isinstance(raw["boot_id"], str) or not raw["boot_id"] or set(raw["roles"]) != set(_ROLES):
            raise ValueError
        state = {role: _RoleState(**raw["roles"][role]) for role in _ROLES}
        for record in state.values():
            if (type(record.pid) is not int or type(record.start_ticks) is not int
                    or record.pid < 0 or record.start_ticks < 0
                    or (record.pid == 0 and (record.start_ticks or record.failures))
                    or type(record.failures) is not int or not 0 <= record.failures <= _FAILURES_REQUIRED):
                raise ValueError
            if record.restart_at is not None and (
                type(record.restart_at) not in (int, float) or not 0 <= record.restart_at < float("inf")
                or (raw["boot_id"] == boot and record.restart_at > now)
            ):
                raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise _InvalidState("Invalid watchdog state; refusing automatic recovery") from exc
    if raw["boot_id"] != boot:
        return {role: _RoleState(0, 0, 0, None) for role in _ROLES}
    return state


def _unit_identity(role: str) -> tuple[int, int]:
    pid = control.active_pid(role)
    return (pid, idle._start_ticks(idle._PROC / str(pid))) if pid else (0, 0)


def _healthy(role: str, database: Path, pid: int) -> bool:
    return control.local_web_healthy() if role == "web" else control.worker_healthy(database, pid)


def _registered_matches(activity: idle.DeploymentActivity, role: str,
                        boot: str, identity: tuple[int, int]) -> bool:
    record = idle._service_registration(activity, role, idle._PROC / str(identity[0]), boot)
    return (record["pid"], record["start_ticks"]) == identity


def _recoverable(repo: Path, database: Path, boot: str, observed: dict[str, tuple[int, int]],
                 candidates: list[str], state: dict[str, _RoleState], custody: ExitStack) -> list[str]:
    activity = idle.DeploymentActivity(database)
    try:
        for gate in (activity.drain_intent, activity.admission_lock, activity.restart_lock):
            custody.enter_context(idle._lease(gate, fcntl.LOCK_EX))
    except OSError:
        _LOG.warning("Deferring recovery: a deployment lease is busy or unavailable")
        return []

    report = idle.snapshot(repo, database)
    if report.get("activity_idle") is not True:
        _LOG.warning("Deferring recovery: all-owner activity is present or not fully observable")
        return []
    if report.get("service_pids") != {role: identity[0] for role, identity in observed.items()}:
        _LOG.warning("Deferring recovery: systemd units do not match the validated serving processes")
        return []

    try:
        requested = []
        for role in candidates:
            if _healthy(role, database, observed[role][0]):
                state[role].observe(observed[role], failed=False)
                _LOG.info("Deferring %s recovery: the service passed its health recheck", role)
            else:
                requested.append(role)
        if not requested:
            return []
        # Read registrations after the validated snapshot and recheck systemd after
        # the potentially slow probes. A change to either service invalidates the gate.
        if ({role: _unit_identity(role) for role in _ROLES} != observed
                or not all(_registered_matches(activity, role, boot, observed[role]) for role in _ROLES)
                or not control.managed_checkout(repo)):
            _LOG.warning("Deferring recovery: a serving identity or checkout owner changed")
            return []
    except _OBSERVATION_ERRORS:
        _LOG.warning("Deferring recovery: serving identity or health could not be rechecked")
        return []
    return requested


def _tick(repo: Path, database: Path, path: Path) -> None:
    # systemd serializes timer firings; a separate stable inode also excludes
    # overlapping manual invocations while the JSON is atomically replaced.
    with ExitStack() as sampler:
        try:
            sampler.enter_context(idle._lease(path.with_name(path.name + ".lock"), fcntl.LOCK_EX, create=True))
        except BlockingIOError:
            _LOG.info("Deferring recovery: a watchdog sample is already in progress")
            return
        _sample_and_recover(repo, database, path)


def _sample_and_recover(repo: Path, database: Path, path: Path) -> None:
    boot = (idle._PROC / "sys/kernel/random/boot_id").read_text().strip()
    now = monotonic()
    state = _load(path, boot, now)
    observed = {}
    candidates = []
    for role, record in state.items():
        try:
            identity = _unit_identity(role)
            failed = bool(identity[0]) and not _healthy(role, database, identity[0])
        except _OBSERVATION_ERRORS:
            identity, failed = (0, 0), False
            _LOG.warning("Deferring recovery: could not sample %s identity or health", role)
        observed[role] = identity
        record.observe(identity, failed=failed)
        if record.failures == _FAILURES_REQUIRED:
            if record.restart_at is None or now - record.restart_at >= _COOLDOWN_S:
                candidates.append(role)
            else:
                _LOG.info("Deferring %s recovery: restart cooldown is active", role)

    with ExitStack() as custody:
        requested = _recoverable(repo, database, boot, observed, candidates, state, custody) if candidates else []
        if requested:
            restart_at = monotonic()
            for role in requested:
                state[role].restart_at = restart_at
                state[role].failures = 0
        atomic_write_text(path, json.dumps({
            "boot_id": boot, "roles": {role: vars(record) for role, record in state.items()},
        }) + "\n")
        if requested:
            _LOG.warning("Requesting idle-only recovery for %s", ", ".join(requested))
            control.try_restart(*requested)


def _public_healthy(url: str) -> bool:
    # curl bounds DNS, connection and TLS as well as response time; disable
    # curlrc, proxies and redirects so this checks the configured HTTPS endpoint.
    try:
        result = subprocess.run([
            "curl", "--disable", "--noproxy", "*", "--globoff", "--proto", "=https",
            "--connect-timeout", "3", "--max-time", "5", "--max-filesize", "16",
            "--silent", "--write-out", "%{http_code}", "--", url,
        ], capture_output=True, check=False, timeout=6)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout == control.HEALTH_BODY + b"200"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--public-url", help="Optional HTTPS health endpoint to monitor without restarting for it")
    args = parser.parse_args(argv)
    if args.public_url is not None:
        try:
            public = urlsplit(args.public_url)
            valid = public.scheme == "https" and public.hostname and public.username is None
        except ValueError:
            valid = False
        if not valid:
            parser.error("--public-url must be an HTTPS URL without credentials")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    repo = Path.cwd()
    if not control.managed_checkout(repo):
        _LOG.warning("Deferring recovery: this is not the managed checkout")
        return 1
    result = 0
    try:
        load_dotenv(repo / ".env")
        database = Path(os.environ.get("KICRAFT_USERS_DB", str(Settings.users_db_path))).resolve()
        _tick(repo, database, args.state)
    except _InvalidState as exc:
        _LOG.error("%s", exc)
        result = 1
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # A failure after the state write still incurs cooldown. Never include
        # subprocess output or configuration values in the watchdog journal.
        _LOG.error("Watchdog could not complete local recovery checks (%s)", type(exc).__name__)
        result = 1
    if args.public_url and not _public_healthy(args.public_url):
        _LOG.warning("Public HTTPS health probe failed; public health does not trigger restarts")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
