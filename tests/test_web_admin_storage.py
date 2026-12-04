"""Render storage on the real admin page with isolated NiceGUI sessions."""
from __future__ import annotations

import importlib
import sys
import threading
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.storage import Storage
from nicegui.testing.user_simulation import user_simulation

from kicraft.server import drive_usage
from kicraft.server.accounts import AccountStore
from kicraft.server.config import LEGAL_VERSION
from test_drive_usage import (
    BACKUP, CAPACITY, LOG, MIXED, PROJECT, SCRATCH, allocated, make_storage_fixture,
)

pytestmark = pytest.mark.anyio
ADMIN_EMAIL = "storage-admin@example.com"
USER_EMAIL = "storage-user@example.com"
PASSWORD = "test-storage-login"
WEB = "kicraft.server.web"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def harness(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KICRAFT_HOST_METRICS_DIR", str(tmp_path / "metrics"))
    monkeypatch.setattr(Storage, "path", tmp_path / "sessions")
    monkeypatch.setattr(Storage, "redis_url", None)
    volume, rules = make_storage_fixture(tmp_path / "drive")
    monkeypatch.setenv("KICRAFT_HOST_METRICS_DISK", str(volume.mount_root))

    modules = {name: mod for name, mod in sys.modules.items()
               if name == "kicraft" or name.startswith("kicraft.")}
    try:
        async with user_simulation() as user:
            web = importlib.reload(sys.modules[WEB])
            routes = web.routes_admin
            store = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
            monkeypatch.setattr(web, "_STORE", store)
            monkeypatch.setattr(web, "_safe_fetch", lambda _: web._FETCH_ERROR)
            for email in (ADMIN_EMAIL, USER_EMAIL):
                account = store.create_user(email, PASSWORD)
                store.consume_verification_token(store.create_verification_token(account.id))
                store.record_consent(account.id, LEGAL_VERSION)
            store.set_role(ADMIN_EMAIL, "admin")
            scan = drive_usage.DriveScan()
            monkeypatch.setattr(routes, "_DRIVE_SCAN", scan)
            calls = []

            def resolve(path):
                calls.append(path)
                assert path == volume.mount_root
                return volume

            monkeypatch.setattr(drive_usage, "resolve_volume", resolve)
            monkeypatch.setattr(drive_usage, "drive_rules", lambda *_: rules)
            monkeypatch.setattr(drive_usage.shutil, "disk_usage", lambda _: CAPACITY)
            yield SimpleNamespace(user=user, routes=routes, store=store, scan=scan,
                                  root=volume.mount_root, calls=calls)
    finally:
        # NiceGUI removes routes and parent packages during teardown.
        sys.modules.update(modules)


async def _login(user, email):
    await user.open("/login")
    user.find("Email").type(email)
    user.find("Password").type(PASSWORD).trigger("keydown.enter")
    await user.should_see("design a PCB from a sentence")


async def test_scan_publishes_allocations_and_filters_without_rescan(harness, monkeypatch):
    user, root = harness.user, harness.root
    backup, project, scratch, logs, mixed = map(str, (root / p for p in (
        BACKUP, PROJECT, SCRATCH, LOG, MIXED,
    )))
    await _login(user, USER_EMAIL)
    await user.open("/admin")
    await user.should_not_see("Drive storage")
    await user.should_not_see(str(root))

    def ledger_unavailable(*_):
        raise OSError("ledger unavailable")

    monkeypatch.setattr(harness.routes, "SpendGuard", ledger_unavailable)
    await _login(user, ADMIN_EMAIL)
    await user.open("/admin")
    await user.should_see(f"Monitored path: {root}")
    await user.should_see("Scan drive")
    await user.should_not_see("Largest storage areas")
    assert not harness.calls

    user.find("Scan drive").click()
    await user.should_see("Largest storage areas", retries=20)
    await user.should_see("Used / Total: 3.0 MiB / 4.0 MiB")
    await user.should_see("Available: 512.0 KiB")
    await user.should_see("Reserved: 512.0 KiB")
    await user.should_see(backup)
    await user.should_see(project)
    await user.should_see("Identify owner first")
    await user.should_see("Mixed — contains service data")
    chart = next(c.options for c in user.find(ui.echart).elements
                 if c.options.get("yAxis", {}).get("inverse"))
    labels = chart["yAxis"]["data"]
    bars = chart["series"][0]["data"]
    values = dict(zip(labels, (bar["value"] for bar in bars)))
    assert [bar["value"] for bar in bars] == sorted(values.values(), reverse=True)
    project_parents = (root / PROJECT.parent, root / PROJECT.parent.parent)
    assert values["Projects"] == allocated(root / PROJECT) + sum(
        p.lstat().st_blocks * 512 for p in project_parents
    )
    assert sum(values.values()) == CAPACITY.used
    assert "KiB · " in bars[labels.index("Projects")]["label"]["formatter"]

    user.find("Show areas").click()
    user.find("Cleanup review").click()
    await user.should_see(scratch)
    await user.should_see(logs)
    await user.should_see("Review inactive work")
    for protected in (backup, project, mixed, str(root / "usr/lib")):
        await user.should_not_see(protected)
    user.find("Show areas").click()
    user.find("System").click()
    await user.should_see(str(root / "usr/lib"))
    await user.should_not_see(scratch)

    await user.open("/admin")
    await user.should_see(backup)
    assert harness.calls == [root]
    harness.store.set_role(ADMIN_EMAIL, "user")
    user.find("Rescan drive").click()
    await user.should_see("Admin access required.")
    assert harness.calls == [root]
    await user.open("/admin")
    await user.should_not_see(backup)


async def test_revoked_admin_does_not_receive_inflight_results(harness, monkeypatch):
    user, root = harness.user, harness.root
    release = threading.Event()
    collect = drive_usage.collect_drive_usage

    def hold(volume, rules):
        assert release.wait(3)
        return collect(volume, rules)

    monkeypatch.setattr(drive_usage, "collect_drive_usage", hold)
    await _login(user, ADMIN_EMAIL)
    await user.open("/admin")
    try:
        user.find("Scan drive").click()
        await user.should_see("Scanning…")
        harness.store.set_role(ADMIN_EMAIL, "user")
    finally:
        release.set()
    await user.should_see("Admin access required.", retries=20)
    await user.should_not_see(str(root / BACKUP))
    assert harness.scan.state().usage is not None
