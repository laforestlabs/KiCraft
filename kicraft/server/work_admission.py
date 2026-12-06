"""Separate admitting work from completing it during a production drain."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path


class ProductionDraining(ValueError):
    def __init__(self) -> None:
        super().__init__("New work is paused for deployment. Existing work can finish; try again shortly.")


def activity_directory(database: Path) -> Path:
    path = database.resolve()
    return path.with_suffix(path.suffix + ".deployment-activity")


@contextmanager
def admit_new_work(database: Path):
    """Hold a shared lease through the transaction or launch that admits work."""
    if sys.platform != "linux":
        yield
        return
    import fcntl

    root = activity_directory(database)
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / "admission.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            # Take this probe after acquiring the lease so a drain can first
            # close admissions and then wait for transactions already inside.
            with (root / "drain-intent.lock").open("ab") as intent:
                fcntl.flock(intent, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProductionDraining() from exc
        yield


@contextmanager
def active_project_worker(database: Path):
    """Keep an admitted attempt visible through persistence and driver exit."""
    if sys.platform != "linux":
        yield
        return
    import fcntl

    root = activity_directory(database)
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / "project-workers.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        yield
