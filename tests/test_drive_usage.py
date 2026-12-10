"""Exercise low-priority du without touching the host's mounted volume."""
from __future__ import annotations

import os
import shutil
import stat
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from pathlib import Path

import pytest

from kicraft.server import drive_usage as storage
from kicraft.server.drive_usage import AreaRule, Category, DriveScan, DriveScanError, DriveVolume

BACKUP = Path("home/archivist") / ("backup-" + "quarterly-archive-" * 8 + "2026")
SERVICE = Path("home/service/.kicraft")
CHECKOUT = Path("home/service/KiCraft")
PROJECT = SERVICE / "projects/alice/sensor"
SCRATCH = SERVICE / "work/finished-run"
MIXED = SERVICE / "work/live-state"
CACHE = Path("home/service/.cache")
LOG = CHECKOUT / "logs/worker"
ODD = CACHE / os.fsdecode(b"tabs\tline\nraw\xff")
EXCLUDED = Path(r"mnt/skip[*?]\ mount")
CAPACITY = shutil._ntuple_diskusage(4 << 20, 3 << 20, 512 << 10)


def _file(root, name, size):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def make_storage_fixture(root):
    """A real fixture volume shared by the simulated and browser UI checks."""
    _file(root, BACKUP / "full.tar", 512 << 10)
    _file(root, CHECKOUT / "src/web.py", 100)
    _file(root, LOG / "web.log", 8192)
    _file(root, CHECKOUT / "logs/tuning/example/report.json", 200)
    source = _file(root, PROJECT / "artifacts/board.pcb", 8192)
    experiments = root / PROJECT / ".experiments"
    experiments.mkdir()
    (experiments / "duplicate.pcb").hardlink_to(source)
    with (experiments / "sparse").open("wb") as f:
        f.truncate(32 << 20)
    (experiments / "outside").symlink_to(root.parent / "outside", target_is_directory=True)
    _file(root.parent, "outside/not-on-fixture", 1 << 20)
    _file(root, SCRATCH / "attempt/data", 8192)
    _file(root, MIXED / "account.db", 8192)
    _file(root, MIXED / "evidence/stage.json", 8192)
    _file(root, ODD / "item", 8192)
    _file(root, "usr/lib/libexample.so", 12288)
    _file(root, EXCLUDED / "not-on-drive", 1 << 20)
    _file(root, "mnt/skip* mount/kept", 4096)
    return DriveVolume(root, nested_mounts=(root / EXCLUDED,)), tuple(
        AreaRule(root / path, category, depth, protect_only=protect_only)
        for path, category, depth, protect_only in (
            (SERVICE / "projects", Category.PROJECTS, 2, False),
            (SERVICE / "projects", Category.WORK, 1, False),  # coincident rule loses
            (SERVICE, Category.SERVICE, 1, False),
            (SERVICE / "work", Category.WORK, 1, False),
            (MIXED / "account.db", Category.SERVICE, 0, True),
            (CHECKOUT, Category.CODE, 1, False),
            (CHECKOUT / "logs", Category.LOGS, 1, False),
            (CHECKOUT / "logs/tuning", Category.LOGS, 1, False),
            (CACHE, Category.CACHES, 1, False),
            (Path("usr"), Category.SYSTEM, 1, False),
        )
    )


def allocated(path, *, exclude=()):
    seen = set()

    def count(p):
        if p in exclude:
            return 0
        info = p.lstat()
        key = (info.st_dev, info.st_ino)
        if key in seen:
            return 0
        seen.add(key)
        nested = sum(map(count, p.iterdir())) if stat.S_ISDIR(info.st_mode) else 0
        return info.st_blocks * 512 + nested

    return count(path)


def test_real_du_allocations_and_review_filter(tmp_path, monkeypatch):
    root = tmp_path / "volume"
    volume, rules = make_storage_fixture(root)
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda path: CAPACITY)
    usage = storage.collect_drive_usage(volume, rules)
    assert not usage.partial
    assert usage.measured == allocated(root, exclude=volume.nested_mounts)
    assert usage.largest()[0].path == root / BACKUP
    areas = {area.path.relative_to(root): area for area in usage.areas}
    assert areas[PROJECT].size == allocated(root / PROJECT)
    assert areas[PROJECT].category is Category.PROJECTS
    assert not any(p.is_relative_to(PROJECT) and p != PROJECT for p in areas)
    assert areas[PROJECT].size < (root / PROJECT / ".experiments/sparse").stat().st_size
    assert areas[LOG].size == allocated(root / LOG)
    run = CHECKOUT / "logs/tuning/example"
    assert areas[run].size == allocated(root / run)
    assert dict(usage.categories)[Category.LOGS] == allocated(root / CHECKOUT / "logs")
    assert dict(usage.categories)[Category.CODE] == allocated(
        root / CHECKOUT, exclude=(root / CHECKOUT / "logs",),
    )
    assert areas[ODD].size == allocated(root / ODD)
    assert storage.display_path(areas[ODD].path).endswith(r"tabs\tline\nraw\xff")
    assert not any(p.is_relative_to(EXCLUDED) for p in areas)
    assert Path("mnt/skip* mount") in areas
    assert areas[MIXED].advice.label == "Mixed — contains service data"
    review_roots = (CHECKOUT / "logs", CHECKOUT / "logs/tuning", CACHE)
    standalone = {p for p in review_roots if (root / p).lstat().st_blocks}
    assert {a.path.relative_to(root) for a in usage.largest(review_only=True)} == {
        SCRATCH, LOG, run, ODD, *standalone,
    }
    assert usage.measured + usage.unattributed == usage.share_base == usage.used
    assert usage.used + usage.available + usage.reserved == usage.total
    assert usage.reserved == 512 << 10


def test_producer_rules_keep_venv_and_catalog_but_review_staging(tmp_path, monkeypatch):
    root = tmp_path / "volume"
    checkout = root / "checkout"
    home = root / "home/service"
    service = home / ".kicraft"
    work = service / "work"
    router_env = work / "run/router-env"
    python = _file(root, "usr/bin/python", 4096)
    _file(router_env, "pyvenv.cfg", 10)
    _file(router_env, "lib/library.py", 4096)
    (router_env / "bin").mkdir()
    (router_env / "bin/python").symlink_to(python)
    _file(work, "run/evidence/log", 4096)
    catalog = _file(service, "jlcparts/cache.sqlite3", 4096)
    staging = _file(service, "jlcparts/update.tmp/download", 4096).parent
    cache = _file(home, ".cache/tool/item", 4096).parent
    checkout.mkdir()
    sessions = _file(service, "sessions/session.json", 100).parent
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", "relative-is-not-valid")
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(catalog))
    monkeypatch.setenv("KICRAFT_KICAD_ROUTING_TOOLS_PYTHON", str(router_env / "bin/python"))
    monkeypatch.setattr(storage, "__file__", str(checkout / "kicraft/server/drive_usage.py"))
    paths = storage.DrivePaths(service / "projects", work, service / "users.db", service / "ledger.db")
    result = storage.collect_drive_usage(DriveVolume(root), storage.drive_rules(paths, sessions))
    areas = {a.path: a for a in result.areas}
    assert areas[router_env].category is Category.CODE
    assert areas[router_env].size == allocated(router_env)
    assert areas[router_env.parent].advice.label == "Mixed — contains service data"
    assert areas[catalog.parent].category is Category.SERVICE
    assert areas[catalog.parent].size == allocated(catalog.parent, exclude=(staging,))
    assert areas[staging].category is Category.WORK and areas[staging].advice.reviewable
    assert areas[sessions].category is Category.SERVICE
    assert areas[cache].category is Category.CACHES


def test_zero_allocation_and_capacity(tmp_path, monkeypatch):
    _du_stub(monkeypatch, _record(tmp_path, 0), "")
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(0, 0, 0))
    usage = storage.collect_drive_usage(DriveVolume(tmp_path), ())
    assert usage.largest() == ()
    assert usage.share_base == usage.unattributed == usage.reserved == 0


def test_project_scratch_and_symlinked_active_db_are_not_cleanup_targets(tmp_path):
    root = tmp_path / "volume"
    project = root / PROJECT
    experiments = _file(project, ".experiments/saved-run", 4096).parent
    work = _file(root, "work/run/output", 4096).parent
    active_db = work / "ledger.db"
    active_db.symlink_to(_file(tmp_path, "outside/spend.db", 4096))
    rules = (
        AreaRule(project.parent.parent, Category.PROJECTS, 2),
        AreaRule(experiments, Category.WORK, 0),
        AreaRule(work.parent, Category.WORK, 1),
        AreaRule(active_db, Category.SERVICE, 0, protect_only=True),
    )
    result = storage.collect_drive_usage(DriveVolume(root), rules)
    advice = {a.path: a.advice.label for a in result.areas}
    assert advice[experiments] == advice[work] == "Mixed — contains service data"
    assert result.largest(review_only=True) == ()


def _escape_mount(path):
    return os.fsencode(path).replace(b"\\", b"\\134").replace(b" ", b"\\040").replace(
        b"\t", b"\\011",
    ).replace(b"\n", b"\\012")


def _mount(mid, parent, dev, root, point):
    return (f"{mid} {parent} 8:{dev} ".encode() + _escape_mount(root) + b" " +
            _escape_mount(point) + b" rw - ext4 /dev/test rw\n")


def test_mount_discovery_and_bind_rule_mapping(tmp_path, monkeypatch):
    full = tmp_path / "data drive"
    source = full / "source\t\\\n"
    alias = tmp_path / "bind view"
    unrelated = tmp_path / "data drive suffix"
    nested = full / "same-device subtree"
    for path in (source / "build", alias / "build", unrelated, nested):
        path.mkdir(parents=True)
    _file(full, source.relative_to(full) / "build/artifact", 4096)
    mountinfo = tmp_path / "mountinfo"
    monkeypatch.setattr(storage, "_MOUNTINFO", mountinfo)
    monkeypatch.setattr(storage, "_device", lambda p: (
        8, 2 if any(p.is_relative_to(r) for r in (full, alias)) else 1,
    ))
    base = _mount(1, 99, 1, "/", "/")
    bind = _mount(3, 1, 2, Path("/") / source.name, alias)
    mountinfo.write_bytes(base + _mount(2, 1, 2, "/", full) + bind +
                          _mount(4, 2, 2, "/hidden", nested))
    assert storage.resolve_volume(unrelated).mount_root == Path("/")
    assert storage.resolve_volume(full / source.name).mount_root == full
    volume = storage.resolve_volume(alias / "build")
    assert volume.mount_root == full
    assert volume.filesystem_root == Path("/")
    assert volume.nested_mounts == (nested,)
    usage = storage.collect_drive_usage(volume, (
        AreaRule(alias / "build", Category.PROJECTS, 0),
        AreaRule(unrelated, Category.CODE, 1, report_off_drive=True),
    ))
    ranked = usage.largest(Category.PROJECTS)
    assert [(a.path, a.size) for a in ranked] == [(source / "build", allocated(source / "build"))]
    assert usage.off_drive == (unrelated,)

    mountinfo.write_bytes(base + bind)
    partial = storage.resolve_volume(alias / "build")
    assert partial.mount_root == alias
    assert partial.filesystem_root == Path("/") / source.name
    assert partial.partial_view


def test_mount_overmount_hides_lower_children(tmp_path, monkeypatch):
    cover = tmp_path / "covered"
    hidden = cover / "hidden"
    hidden.mkdir(parents=True)
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(_mount(3, 2, 2, "/", hidden) + _mount(4, 2, 1, "/visible", cover) +
                          _mount(1, 99, 2, "/", "/") + _mount(2, 1, 2, "/lower", cover))
    monkeypatch.setattr(storage, "_MOUNTINFO", mountinfo)
    monkeypatch.setattr(storage, "_device", lambda _: (8, 1))
    result = storage.resolve_volume(hidden)
    assert result.mount_root == cover and result.partial_view
    assert result.nested_mounts == ()


def test_discovery_refuses_missing_target_or_mount_table(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_MOUNTINFO", tmp_path / "missing-mountinfo")
    with pytest.raises(DriveScanError, match="monitored path is unavailable"):
        storage.resolve_volume(tmp_path / "missing-target")
    with pytest.raises(DriveScanError, match="mount table is unavailable"):
        storage.resolve_volume(tmp_path)


def _du_stub(monkeypatch, output, suffix):
    real = storage.subprocess.Popen
    children = []

    def spawn(_, **kwargs):
        child = real([sys.executable, "-c", f"import os, signal, time\n"
                      f"os.write(1, {output!r})\n{suffix}"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(storage.subprocess, "Popen", spawn)
    return children


def _record(path, size):
    return str(size).encode() + b"\t" + os.fsencode(path) + b"\0"


def test_partial_averages_use_measured_when_over_reported_used(tmp_path, monkeypatch):
    path = tmp_path / "parent" / "backup"
    # A child was measured, but the ancestor that would finalize this area was not.
    output = _record(path / "child", 40) + _record(tmp_path, 10)
    children = _du_stub(monkeypatch, output, 'os.write(2, b"private diagnostic"); os._exit(1)')
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(100, 20, 60))
    usage = storage.collect_drive_usage(DriveVolume(tmp_path), ())
    assert usage.partial
    assert usage.share_base == usage.measured == 50 > usage.used
    assert usage.unattributed == 0
    assert usage.reserved == 20
    assert (usage.largest()[0].path, usage.largest()[0].size) == (path, 40)
    assert children[0].returncode == 1


@pytest.mark.parametrize("kind", ["missing-root", "invalid-output", "truncated", "signal", "timeout"])
def test_unusable_du_is_a_failure_and_reaped(tmp_path, monkeypatch, kind):
    record = _record(tmp_path, 1)
    output, suffix = {
        "missing-root": (_record(tmp_path / "nested", 2), "os._exit(1)"),
        "invalid-output": (b"junk\0" + record, "time.sleep(30)"),
        "truncated": (record + b"20\t/truncated", "os._exit(1)"),
        "signal": (record, "os.kill(os.getpid(), signal.SIGTERM)"),
        "timeout": (b"", "time.sleep(30)"),
    }[kind]
    children = _du_stub(monkeypatch, output, suffix)
    monkeypatch.setattr(storage, "_SCAN_TIMEOUT", 0.2 if kind == "timeout" else 2)
    with pytest.raises(DriveScanError, match="deadline" if kind == "timeout" else "directory totals"):
        storage.collect_drive_usage(DriveVolume(tmp_path), ())
    assert children[0].returncode is not None


def test_missing_executable_and_unavailable_capacity(tmp_path, monkeypatch):
    with monkeypatch.context() as env:
        env.setenv("PATH", "")
        with pytest.raises(DriveScanError, match="could not start"):
            storage.collect_drive_usage(DriveVolume(tmp_path), ())

    def unavailable(_):
        raise OSError("private diagnostic")

    monkeypatch.setattr(storage.shutil, "disk_usage", unavailable)
    with pytest.raises(DriveScanError, match=r"^Filesystem capacity is unavailable\.$"):
        storage.collect_drive_usage(DriveVolume(tmp_path), ())


def test_review_ranking_keeps_12_per_status_and_sorts_ties(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    mixed = [work / f"mixed-{i:02d}" for i in range(15)]
    safe = [work / f"safe-{i:02d}" for i in range(15)]
    stream = b"".join(_record(p, 30) for p in reversed(mixed))
    stream += b"".join(_record(p, 10) for p in reversed(safe))
    stream += _record(work, 0) + _record(tmp_path, 0)
    _du_stub(monkeypatch, stream, "")
    rules = (AreaRule(work, Category.WORK, 1), *(
        AreaRule(p / "db.sqlite", Category.SERVICE, 0, protect_only=True) for p in mixed
    ))
    result = storage.collect_drive_usage(DriveVolume(tmp_path), rules)
    assert [a.path for a in result.largest(Category.WORK)] == mixed[:12]
    assert [a.path for a in result.largest(review_only=True)] == safe[:12]
    assert dict(result.categories)[Category.WORK] == 15 * 40


def _after_scan(scan):
    deadline = time.monotonic() + 2
    while (state := scan.state()).running and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not state.running
    return state


def test_concurrent_start_and_failure_keep_last_snapshot(tmp_path):
    usage = storage.collect_drive_usage(DriveVolume(tmp_path), ())
    scan = DriveScan()
    start_together = threading.Barrier(2)
    collecting, release = threading.Event(), threading.Event()
    calls = []

    def collect():
        calls.append(True)
        collecting.set()
        assert release.wait(2)
        return usage

    def click():
        start_together.wait(timeout=2)
        return scan.start(collect)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            starts = [pool.submit(click), pool.submit(click)]
            assert sorted(start.result(timeout=2) for start in starts) == [False, True]
        assert collecting.wait(2)
        assert scan.state().running and scan.state().usage is None
    finally:
        release.set()
    ready = _after_scan(scan)
    assert calls == [True]
    assert scan.state().usage is ready.usage is usage
    assert ready.completed_at.tzinfo is timezone.utc

    failed, fail = threading.Event(), threading.Event()

    def unavailable():
        failed.set()
        assert fail.wait(2)
        raise OSError("private diagnostics should not be published")

    assert scan.start(unavailable)
    try:
        assert failed.wait(2)
        assert scan.state().usage is ready.usage
    finally:
        fail.set()
    retained = _after_scan(scan)
    assert retained.usage is ready.usage
    assert retained.completed_at == ready.completed_at
    assert retained.failure == "The drive scan failed."
