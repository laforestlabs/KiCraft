"""Web render-PNG serving and Place/Route live gallery progress."""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import pytest
from nicegui import ui
from starlette.responses import FileResponse

from kicraft.server import web


def _touch(path: Path, *, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _leaf(project: Path, uuid: str, sheet_name: str) -> Path:
    d = project / ".experiments" / "subcircuits" / uuid
    (d / "renders").mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(
        '{"sheet_name": "%s", "internal_trace_count": 7, "internal_via_count": 1}'
        % sheet_name,
        encoding="utf-8",
    )
    return d


# ---------------------------------------------------------------- render endpoint

def test_render_endpoint_serves_png(tmp_path):
    token = web._register_project_dir(tmp_path)
    rel = ".experiments/subcircuits/aa__bb/renders/pre_route_front_all.png"
    _touch(tmp_path / rel)
    resp = web.serve_project_render(token, rel)
    assert isinstance(resp, FileResponse)
    assert resp.media_type == "image/png"


def test_render_endpoint_rejects_non_png(tmp_path):
    token = web._register_project_dir(tmp_path)
    (tmp_path / "secret.kicad_sch").write_text("x", encoding="utf-8")
    assert web.serve_project_render(token, "secret.kicad_sch").status_code == 404


def test_render_endpoint_rejects_missing_and_bad_token(tmp_path):
    token = web._register_project_dir(tmp_path)
    assert web.serve_project_render(token, "nope/x.png").status_code == 404
    assert web.serve_project_render("not-a-token", "x.png").status_code == 404


def test_render_endpoint_blocks_traversal(tmp_path):
    # A png that exists OUTSIDE the project dir must not be reachable via `..`.
    outside = _touch(tmp_path.parent / "outside.png")
    token = web._register_project_dir(tmp_path / "project")
    (tmp_path / "project").mkdir()
    resp = web.serve_project_render(token, f"../{outside.name}")
    assert resp.status_code == 404


# ------------------------------------------------------------ _latest_render

def test_latest_render_prefers_newest_round(tmp_path):
    r = tmp_path / "renders"
    _touch(r / "pre_route_front_all.png", mtime=1000)
    _touch(r / "round_0000_pre_route_front_all.png", mtime=1001)
    newest = _touch(r / "round_0001_pre_route_front_all.png", mtime=1002)
    assert web._latest_render(r, "pre_route_front_all") == (newest, newest.stat().st_mtime_ns)
    assert web._latest_render(r, "routed_front_all") is None


# ------------------------------------------------------- _leaf_layout_progress

def test_leaf_progress_placed_then_routed(tmp_path):
    token = web._register_project_dir(tmp_path)
    a = _leaf(tmp_path, "aaaa__1", "USB INPUT")
    b = _leaf(tmp_path, "bbbb__2", "MCU")
    # leaf A: only placement render -> "Placed"; leaf B: placement + routed -> "Routed".
    _touch(a / "renders" / "pre_route_front_all.png")
    _touch(b / "renders" / "pre_route_front_all.png")
    _touch(b / "renders" / "routed_front_all.png")

    prog = web._leaf_layout_progress(tmp_path, token)
    by_name = {d["sheet_name"]: d for d in prog}
    assert set(by_name) == {"USB INPUT", "MCU"}
    assert by_name["USB INPUT"]["status"] == "Placed"
    assert by_name["MCU"]["status"] == "Routed"
    # placement-only leaf shows its pre-route image; URL is token-scoped + cache-busted.
    assert by_name["USB INPUT"]["url"].startswith(
        f"/project/{token}/render/.experiments/subcircuits/aaaa__1/renders/"
        "pre_route_front_all.png?v="
    )
    assert by_name["MCU"]["traces"] == 7 and by_name["MCU"]["vias"] == 1
    # sorted by sheet name (MCU before USB INPUT).
    assert [d["sheet_name"] for d in prog] == ["MCU", "USB INPUT"]


def test_leaf_progress_empty_when_no_experiments(tmp_path):
    token = web._register_project_dir(tmp_path)
    assert web._leaf_layout_progress(tmp_path, token) == []


# ------------------------------------------------- _schematic_sources (selector feed)

def test_schematic_sources_root_first(tmp_path):
    for n in ("MCU.kicad_sch", "DEMO.kicad_sch", "USB_INPUT.kicad_sch"):
        (tmp_path / n).write_text("x", encoding="utf-8")
    srcs = web._schematic_sources(tmp_path, "DEMO", "tok")
    names = [f for _u, f in srcs]
    assert names[0] == "DEMO.kicad_sch"  # root sheet first (selector's "Overview")
    assert set(names) == {"DEMO.kicad_sch", "MCU.kicad_sch", "USB_INPUT.kicad_sch"}


def test_hierarchy_progress_scopes_do_not_inherit_another_phase_percentage():
    leaf = web._build_place_route_progress({
        "phase": "running", "progress_percent": 100,
        "hierarchy": {"current_stage": "solve_leafs", "leaf_total": 4,
                      "leaf_workers": {"completed": 2}},
    }, [])
    assert leaf["percent"] == 50
    parent = web._build_place_route_progress({
        "phase": "running", "progress_percent": 100, "round": 1, "total_rounds": 3,
        "hierarchy": {"current_stage": "route_parent"},
    }, [])
    assert parent["percent"] == 100 / 3
    complete = web._build_place_route_progress({
        "phase": "done", "progress_percent": 66.67,
        "hierarchy": {"current_stage": "complete", "parent_routed": True},
    }, [])
    assert complete["percent"] is None
    unknown = web._build_place_route_progress({"phase": "running", "progress_percent": 33}, [])
    assert unknown["percent"] is None


def test_stopped_leaf_route_keeps_accepted_count_without_active_work():
    progress = web._build_place_route_progress({
        "phase": "failed",
        "elapsed_s": 22,
        "eta_s": 120,
        "progress_percent": 100,
        "hierarchy": {"current_stage": "solve_leafs", "leaf_total": 3,
                      "leaf_accepted": 1, "leaf_workers": {"completed": 2}},
    }, [{"sheet_name": "POWER", "status": "Routed"},
        {"sheet_name": "SENSOR", "status": "Placed"}])
    assert progress["phase"] == "Routing stopped before parent layout"
    assert progress["action"] == "1 of 3 circuit blocks accepted"
    assert progress["percent"] is None
    assert progress["elapsed"] == "22s"
    assert not progress["eta"]
    assert progress["items"] == [
        {"label": "POWER", "done": True, "active": False},
        {"label": "SENSOR", "done": False, "active": False},
    ]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_place_route_gallery_updates_while_run_status_is_unchanged(tmp_path, monkeypatch):
    from account_fixtures import seed_project
    from test_web_layout_history import _isolated_web_user
    from kicraft.server.accounts import AccountStore
    from kicraft.server.config import LEGAL_VERSION

    async with _isolated_web_user() as user:
        loaded = sys.modules.get(web.__name__)
        live_web = importlib.reload(loaded) if loaded else importlib.import_module(web.__name__)
        store = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
        monkeypatch.setattr(live_web, "_STORE", store)
        monkeypatch.setattr(live_web, "_LIVE_RUNS", {})
        email, password = "progress@example.com", "fixture-password"
        account = store.create_user(email, password)
        store.consume_verification_token(store.create_verification_token(account.id))
        store.record_consent(account.id, LEGAL_VERSION)
        pid = seed_project(store, account.id, "Leaf progress fixture")
        workspace = store.projects_dir / str(account.id) / str(pid)
        project = workspace / "generated" / "BOARD"
        leaf = _leaf(project, "power__1", "POWER")
        (project / "BOARD.kicad_sch").write_text("(kicad_sch)")
        _touch(leaf / "renders" / "pre_route_front_all.png", mtime=1000)
        status = project / ".experiments" / "run_status.json"
        status.write_text(json.dumps({
            "phase": "running",
            "hierarchy": {"current_stage": "solve_leafs", "leaf_total": 2, "leaf_accepted": 0},
        }))
        status_mtime = status.stat().st_mtime_ns
        store.finish_project(pid, "failed", stem="BOARD", dir_path=str(workspace))

        await user.open("/login")
        user.find("Email").type(email)
        user.find("Password").type(password).trigger("keydown.enter")
        await user.should_see("design a PCB from a sentence")
        await user.open(f"/?project={pid}")
        user.find("Place/Route").click()
        await user.should_see("Placed", kind=ui.label, retries=30)
        await user.should_see(kind=ui.image, content="pre_route_front_all.png?v=")

        placed_board = leaf / "leaf_placed.kicad_pcb"
        placed_board.write_text("(kicad_pcb)")
        os.utime(placed_board, (1000, 1000))
        await user.should_see(kind=ui.html, content=placed_board.name, retries=30)

        routed_board = leaf / "leaf_routed.kicad_pcb"
        routed_board.write_text("(kicad_pcb)")
        os.utime(routed_board, (1000.1, 1000.1))
        routed = _touch(leaf / "renders" / "routed_front_all.png", mtime=1000.1)
        await user.should_see(kind=ui.html, content=routed_board.name, retries=30)
        await user.should_see("Routed", kind=ui.label)
        await user.should_not_see("Placed", kind=ui.label)
        await user.should_see(kind=ui.image, content=f"{routed.name}?v={routed.stat().st_mtime_ns}")

        # The router can rewrite the same canonical PNG twice in one second.
        routed.write_bytes(b"\x89PNG\r\nupdated")
        os.utime(routed, (1000.2, 1000.2))
        await user.should_see(
            kind=ui.image, content=f"{routed.name}?v={routed.stat().st_mtime_ns}", retries=30,
        )
        assert status.stat().st_mtime_ns == status_mtime
