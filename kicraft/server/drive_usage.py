"""On-demand allocated-block inventory of the filesystem backing the drive chart."""
from __future__ import annotations

import os
import re
import selectors
import shutil
import subprocess
import threading
import time
from bisect import insort
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from itertools import islice
from pathlib import Path

from . import host_metrics
from ..leaf_library.loader import resolve_library_dir
from ..parts_library import jlcparts

_SCAN_TIMEOUT = 30 * 60
_AREA_LIMIT = 12
_MOUNTINFO = Path("/proc/self/mountinfo")


class DriveScanError(RuntimeError):
    """An operator-facing failure without raw subprocess or OS diagnostics."""


@dataclass(frozen=True)
class _Mount:
    id: int
    parent: int
    device: tuple[int, int]
    root: Path
    point: Path


def _mount_path(field: bytes) -> Path:
    return Path(os.fsdecode(re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), field)))


def _mount_at(path: Path, mounts: dict[Path, _Mount]) -> _Mount | None:
    mount = mounts.get(path)
    if mount is not None:
        return mount
    return next((mounts[p] for p in path.parents if p in mounts), None)


def _visible_mounts() -> dict[Path, _Mount]:
    groups: dict[Path, dict[int, _Mount]] = {}
    ids = set()
    for line in _MOUNTINFO.read_bytes().split(b"\n"):
        if not line:
            continue
        head, sep, _ = line.partition(b" - ")
        mid, parent, dev, root, point, *_ = head.split(b" ")
        major, minor = dev.split(b":")
        mount = _Mount(int(mid), int(parent), (int(major), int(minor)),
                       _mount_path(root), _mount_path(point))
        if not sep or not mount.root.is_absolute() or not mount.point.is_absolute():
            raise ValueError("Invalid mountinfo")
        groups.setdefault(mount.point, {})[mount.parent] = mount
        ids.add(mount.id)

    visible: dict[Path, _Mount] = {}
    for point in sorted(groups, key=lambda p: len(p.parts)):
        stack = groups[point]
        parent = _mount_at(point, visible)
        if parent is not None:
            mount = stack.get(parent.id)
        else:
            # The namespace root's parent can be outside the process's view.
            mount = next((m for m in stack.values() if m.parent not in ids), None)
        if mount is not None:
            # An overmount hides any descendants tied to lower mounts.
            while mount.id in stack:
                mount = stack[mount.id]
            visible[point] = mount
    if Path("/") not in visible:
        raise ValueError("No root mount")
    return visible


def _device(path: Path) -> tuple[int, int]:
    dev = path.stat().st_dev
    return os.major(dev), os.minor(dev)


@dataclass(frozen=True)
class DriveVolume:
    mount_root: Path
    filesystem_root: Path = Path("/")
    nested_mounts: tuple[Path, ...] = ()
    _mount: _Mount | None = None
    _mounts: tuple[_Mount, ...] = ()

    @property
    def partial_view(self) -> bool:
        return self.filesystem_root != Path("/")


def resolve_volume(disk_path: Path) -> DriveVolume:
    """Choose a full visible view when the monitored path is in a bind mount."""
    try:
        target = disk_path.resolve(strict=True)
        device = _device(target)
    except (OSError, RuntimeError) as exc:
        raise DriveScanError("The monitored path is unavailable.") from exc
    try:
        mounts = _visible_mounts()
    except (OSError, ValueError) as exc:
        raise DriveScanError("The filesystem mount table is unavailable.") from exc
    selected = _mount_at(target, mounts)
    if selected is None or selected.device != device:
        raise DriveScanError("The monitored filesystem could not be identified.")
    if selected.root != Path("/"):
        for point in sorted(mounts, key=lambda p: (len(p.parts), p)):
            candidate = mounts[point]
            if candidate.device == device and candidate.root == Path("/"):
                try:
                    if _device(point) == device:
                        selected = candidate
                        break
                except OSError:
                    continue
    nested = tuple(sorted(p for p in mounts if p != selected.point and
                          p.is_relative_to(selected.point)))
    return DriveVolume(selected.point, selected.root, nested, selected, tuple(mounts.values()))


@dataclass(frozen=True)
class Advice:
    label: str
    explanation: str
    reviewable: bool = False


class Category(Enum):
    # Declaration order is also the priority for coincident rules.
    PROJECTS = "Projects"
    CODE = "Code & runtime"
    SERVICE = "KiCraft service data"
    SYSTEM = "System"
    LOGS = "Logs & run history"
    WORK = "Workspaces & temporary files"
    CACHES = "Caches"
    OTHER = "Other directories"


_ADVICE = {
    Category.PROJECTS: Advice("Keep", "User data or a live build. Use the project workflow with "
                                      "owner approval; never remove the directory by hand."),
    Category.CODE: Advice("Keep", "Deployed source, history and dependencies."),
    Category.SERVICE: Advice("Keep", "Accounts, spend/host history, catalog, sessions, reusable "
                                     "leaves and diagnostic evidence are not scratch."),
    Category.SYSTEM: Advice("Keep / service-managed", "Use the owning service or package manager, "
                                                      "not manual deletion."),
    Category.LOGS: Advice("Review retention", "Rotate logs with their owner; archive only completed "
                                               "runs that are no longer needed.", True),
    Category.WORK: Advice("Review inactive work", "Confirm the run or updater has stopped and "
                          "evidence is no longer needed. Age-based GC applies only to the configured "
                          "shared work directory.", True),
    Category.CACHES: Advice("Review with owning tool", "Check active use and rebuild or download "
                                                      "cost.", True),
    Category.OTHER: Advice("Identify owner first", "Confirm what owns these files before changing them."),
}
_MIXED = Advice("Mixed — contains service data", "Do not clean this area as a unit; it also "
                                                 "contains protected data.")
_PRIORITY = {category: i for i, category in enumerate(Category)}


@dataclass(frozen=True)
class AreaRule:
    root: Path
    category: Category
    depth: int
    report_off_drive: bool = False
    protect_only: bool = False

    @property
    def advice(self) -> Advice:
        return _ADVICE[self.category]


@dataclass(frozen=True)
class DrivePaths:
    projects_dir: Path
    work_dir: Path
    users_db_path: Path
    ledger_path: Path


def drive_rules(paths: DrivePaths, session_dir: Path) -> tuple[AreaRule, ...]:
    """Read path producers only; no Settings object or database needed in the worker."""
    checkout = Path(__file__).resolve().parents[2]
    home = Path.home()
    service = home / ".kicraft"
    projects = paths.projects_dir
    catalog = jlcparts.db_path()
    rules = [
        AreaRule(projects, Category.PROJECTS, 2, report_off_drive=True),
        AreaRule(checkout, Category.CODE, 1, report_off_drive=True),
        AreaRule(service, Category.SERVICE, 1),
        AreaRule(service / "debug", Category.SERVICE, 1),
    ]
    router = os.getenv("KICRAFT_KICAD_ROUTING_TOOLS_PATH", "").strip()
    if router:
        rules.append(AreaRule(Path(router).expanduser(), Category.CODE, 0))
    python = os.getenv("KICRAFT_KICAD_ROUTING_TOOLS_PYTHON", "").strip()
    if python:
        bin_dir = Path(python).expanduser().parent
        # The entry point is often a symlink to the system Python.
        if bin_dir.name == "bin" and (bin_dir.parent / "pyvenv.cfg").is_file():
            rules.append(AreaRule(bin_dir.parent, Category.CODE, 0))

    rules.extend(AreaRule(p, Category.SERVICE, 0) for p in (
        session_dir, projects.parent / "support_investigations", resolve_library_dir(),
    ))
    rules.extend(AreaRule(p, Category.SERVICE, 0, protect_only=True) for p in (
        paths.users_db_path, paths.ledger_path, catalog, host_metrics.default_store_path(),
    ))
    logs = checkout / "logs"
    rules.extend(AreaRule(p, Category.LOGS, 1) for p in (logs, Path("/var/log")))
    rules.extend(AreaRule(base / name, Category.LOGS, 1)
                 for base in (projects.parent, logs)
                 for name in ("self_eval", "tuning", "tidiness_ab"))
    rules.extend(AreaRule(p, Category.WORK, 1) for p in (
        paths.work_dir, service / "loadtest_work", Path("/tmp"), Path("/var/tmp"),
    ))
    rules.append(AreaRule(catalog.parent / "update.tmp", Category.WORK, 0))
    cache = Path(os.getenv("XDG_CACHE_HOME", ""))
    rules.extend(AreaRule(p, Category.CACHES, 1) for p in (
        cache if cache.is_absolute() else home / ".cache", Path("/var/cache"),
    ))
    rules.extend(AreaRule(checkout / name, Category.CACHES, 0)
                 for name in (".pytest_cache", ".ruff_cache"))
    rules.extend(AreaRule(Path(name), Category.SYSTEM, 1) for name in (
        "/usr", "/etc", "/boot", "/opt", "/bin", "/sbin", "/lib", "/lib64", "/var", "/var/lib",
    ))
    return tuple(rules)


@dataclass(frozen=True)
class StorageArea:
    path: Path
    category: Category
    size: int
    advice: Advice


def _rank(area: StorageArea) -> tuple[int, str]:
    return -area.size, os.fspath(area.path)


@dataclass(frozen=True)
class DriveUsage:
    mount_root: Path
    partial_view: bool
    partial: bool
    total: int
    used: int
    available: int
    categories: tuple[tuple[Category, int], ...]
    areas: tuple[StorageArea, ...]
    off_drive: tuple[Path, ...]

    @property
    def measured(self) -> int:
        return sum(size for _, size in self.categories)

    @property
    def unattributed(self) -> int:
        return max(0, self.used - self.measured)

    @property
    def reserved(self) -> int:
        return max(0, self.total - self.used - self.available)

    @property
    def share_base(self) -> int:
        return max(self.used, self.measured)

    def largest(self, category: Category | None = None, *, review_only: bool = False
                ) -> tuple[StorageArea, ...]:
        matching = (area for area in self.areas if (category is None or area.category == category)
                    and (not review_only or area.advice.reviewable))
        return tuple(islice(matching, _AREA_LIMIT))


def _prepare_rules(volume: DriveVolume, rules: tuple[AreaRule, ...]
                   ) -> tuple[dict[Path, AreaRule], set[Path], tuple[Path, ...]]:
    mounts = {m.point: m for m in volume._mounts}

    def locate(path: Path) -> tuple[Path | None, bool]:
        if volume._mount is None:
            return (path if path.is_relative_to(volume.mount_root) else None), False
        mount = _mount_at(path, mounts)
        if mount is None or mount.device != volume._mount.device:
            return None, True
        internal = mount.root / path.relative_to(mount.point)
        if not internal.is_relative_to(volume.filesystem_root):
            return None, False
        return volume.mount_root / internal.relative_to(volume.filesystem_root), False

    by_root: dict[Path, AreaRule] = {}
    protected: set[Path] = set()
    off_drive = []
    for rule in rules:
        try:
            resolved = rule.root.resolve()
        except (OSError, RuntimeError):
            continue
        root, different_device = locate(resolved)
        if different_device and rule.report_off_drive:
            off_drive.append(rule.root)
        if rule.protect_only or not rule.advice.reviewable:
            # Keep a configured symlink as well as the data it references.
            lexical = Path(os.path.abspath(rule.root))
            alias = locate(lexical)[0] if lexical != resolved else None
            if root is None and alias is None:
                continue
            # Treat configured DBs as active even if they have not been created yet.
            if not rule.protect_only:
                try:
                    resolved.stat()
                except (FileNotFoundError, NotADirectoryError):
                    continue
                except PermissionError:
                    pass  # An inaccessible protected path is not safe to clean.
            for path in (root, alias):
                if path is not None:
                    protected.add(path)
                    protected.update(path.parents)
        if root is not None and not rule.protect_only:
            previous = by_root.get(root)
            if previous is None or _PRIORITY[rule.category] < _PRIORITY[previous.category]:
                by_root[root] = replace(rule, root=root)
    return by_root, protected, tuple(off_drive)


class _Attribution:
    def __init__(self, volume: DriveVolume, rules: tuple[AreaRule, ...]) -> None:
        self.root = volume.mount_root
        self.rules, self.protected, self.off_drive = _prepare_rules(volume, rules)
        self.projects = tuple(p for p, rule in self.rules.items() if rule.category is Category.PROJECTS)
        self.totals: dict[Category, int] = {}
        self.pending: dict[Path, int] = {}
        self.top: dict[tuple[Category, Advice], list[StorageArea]] = {}

    def _area(self, path: Path) -> tuple[Category, Path]:
        rule = self.rules.get(path)
        if rule is None:
            for parent in path.parents:
                rule = self.rules.get(parent)
                if rule is not None or parent == self.root:
                    break
        if rule is None:
            parts = path.relative_to(self.root).parts
            depth = 3 if parts and parts[0] == "home" else 2
            return Category.OTHER, self.root.joinpath(*parts[:depth])
        key = rule.root.joinpath(*path.relative_to(rule.root).parts[:rule.depth])
        return rule.category, key

    def _finish(self, category: Category, key: Path, size: int) -> None:
        if size == 0:
            return
        advice = _ADVICE[category]
        if advice.reviewable and (key in self.protected or
                                  any(key.is_relative_to(p) for p in self.projects)):
            advice = _MIXED
        best = self.top.setdefault((category, advice), [])
        area = StorageArea(key, category, size, advice)
        if len(best) < _AREA_LIMIT or _rank(area) < _rank(best[-1]):
            insort(best, area, key=_rank)
            if len(best) > _AREA_LIMIT:
                best.pop()

    def add(self, path: Path, size: int) -> None:
        category, key = self._area(path)
        self.totals[category] = self.totals.get(category, 0) + size
        if path == key:
            self._finish(category, key, size + self.pending.pop(key, 0))
        elif size:
            self.pending[key] = self.pending.get(key, 0) + size

    def finish(self, *, partial: bool) -> None:
        if self.pending and not partial:
            raise DriveScanError("The scan returned incomplete directory totals.")
        for path, size in self.pending.items():
            category, key = self._area(path)
            self._finish(category, key, size)
        self.pending.clear()


def _du_record(record: bytes) -> tuple[int, Path]:
    size, sep, name = record.partition(b"\t")
    if not sep or not size.isdigit() or not name.startswith(b"/"):
        raise DriveScanError("The scan returned invalid directory totals.")
    try:
        return int(size), Path(os.fsdecode(name))
    except ValueError as exc:
        raise DriveScanError("The scan returned invalid directory totals.") from exc


def _exclude(path: Path) -> str:
    # GNU du's excludes are fnmatch patterns, not literal names.
    return "--exclude=" + re.sub(r"([\\*?\[\]])", r"\\\1", os.fspath(path))


def _run_du(volume: DriveVolume, add: Callable[[Path, int], None]) -> bool:
    command = ["ionice", "-c", "3", "nice", "-n", "19", "du", "--one-file-system",
               "--no-dereference", "--separate-dirs", "--block-size=1", "--null",
               *map(_exclude, volume.nested_mounts), "--", os.fspath(volume.mount_root)]
    try:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise DriveScanError("The low-priority drive scan could not start.") from exc
    deadline = time.monotonic() + _SCAN_TIMEOUT
    seen_root = False
    remainder = b""
    try:
        with child.stdout as pipe, selectors.DefaultSelector() as ready:
            ready.register(pipe, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not ready.select(remaining):
                    raise DriveScanError("The drive scan exceeded its 30-minute deadline.")
                chunk = os.read(pipe.fileno(), 65536)
                if not chunk:
                    break
                records = (remainder + chunk).split(b"\0")
                remainder = records.pop()
                for record in records:
                    size, path = _du_record(record)
                    if seen_root or ".." in path.parts or not path.is_relative_to(volume.mount_root):
                        raise DriveScanError("The scan returned invalid directory totals.")
                    add(path, size)
                    seen_root = path == volume.mount_root
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DriveScanError("The drive scan exceeded its 30-minute deadline.")
        status = child.wait(timeout=remaining)
        if status < 0 or not seen_root or remainder:
            raise DriveScanError("The drive scan did not finish with usable directory totals.")
        return status != 0
    except subprocess.TimeoutExpired as exc:
        raise DriveScanError("The drive scan exceeded its 30-minute deadline.") from exc
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()


def collect_drive_usage(volume: DriveVolume, rules: tuple[AreaRule, ...]) -> DriveUsage:
    """Stream directory records from one low-priority du; never retain the listing."""
    def check_device() -> None:
        if volume._mount is not None and _device(volume.mount_root) != volume._mount.device:
            raise DriveScanError("The monitored filesystem changed during the scan.")

    try:
        check_device()
    except OSError as exc:
        raise DriveScanError("The monitored filesystem is unavailable.") from exc
    attribution = _Attribution(volume, rules)
    partial = _run_du(volume, attribution.add)
    attribution.finish(partial=partial)
    try:
        check_device()
        capacity = shutil.disk_usage(volume.mount_root)
    except OSError as exc:
        raise DriveScanError("Filesystem capacity is unavailable.") from exc
    areas = sorted((a for group in attribution.top.values() for a in group), key=_rank)
    return DriveUsage(volume.mount_root, volume.partial_view, partial,
                      capacity.total, capacity.used, capacity.free,
                      tuple(attribution.totals.items()), tuple(areas), attribution.off_drive)


def display_path(path: Path) -> str:
    def escape(char: str) -> str:
        value = ord(char)
        if 0xDC80 <= value <= 0xDCFF:
            return f"\\x{value - 0xDC00:02x}"
        return char.encode("unicode_escape").decode("ascii")

    return "".join(c if c.isprintable() and c != "\\" else escape(c) for c in os.fspath(path))


@dataclass(frozen=True)
class ScanState:
    running: bool = False
    usage: DriveUsage | None = None
    completed_at: datetime | None = None
    failure: str | None = None


class DriveScan:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = ScanState()

    def state(self) -> ScanState:
        with self._lock:
            return self._state

    def start(self, collect: Callable[[], DriveUsage]) -> bool:
        with self._lock:
            if self._state.running:
                return False
            self._state = replace(self._state, running=True, failure=None)
            try:
                threading.Thread(target=self._run, args=(collect,), name="drive-scan",
                                 daemon=True).start()
            except RuntimeError:
                self._state = replace(self._state, running=False,
                                      failure="The drive scan worker could not start.")
                return False
            return True

    def _run(self, collect: Callable[[], DriveUsage]) -> None:
        failure = "The drive scan failed."
        result = None
        try:
            result = collect()
        except DriveScanError as exc:
            failure = str(exc)
        except Exception:
            pass  # Do not send arbitrary OS diagnostics to clients.
        finally:
            with self._lock:
                if result is None:
                    self._state = replace(self._state, running=False, failure=failure)
                else:
                    self._state = ScanState(usage=result, completed_at=datetime.now(timezone.utc))
