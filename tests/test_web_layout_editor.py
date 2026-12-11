"""Web manual-layout editor: gating, entry points, and editor render.

Pure-helper tests plus NiceGUI User-simulation flows (same harness as
test_web_index_autoopen): a pro user opening a finished project gets an
"Edit board layout" button on the place/route tab that swaps the slot to the
editor (canvas + outline/shape controls + mounting holes + save); a
free user sees the button disabled with an upgrade link; a reopened
FAILED project whose leaves routed gets the rescue CTA.

No real browser, no build, no LLM: leaf artifacts are dummy files
(leaf discovery degrades gracefully when kicad-cli can't render them).
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from account_fixtures import seed_project

from kicraft.autoplacer.brain.subcircuit_artifacts import derive_leaf_key
from kicraft.build_outcome import REVIEW_REQUIRED_RC
from kicraft.server.accounts import AccountStore
from kicraft.server.config import LEGAL_VERSION
from kicraft.server.layout_panel import (
    _project_render_url_for,
    leaf_artifacts_exist,
    manual_preview_name,
    user_may_edit_layout,
)

pytestmark = pytest.mark.anyio

EMAIL, PASSWORD = "dev@example.com", "hunter2hunter2"
WEB = "kicraft.server.web"
STATE_FIXTURE = Path(__file__).parent / "fixtures" / "bmp280_reader_state.json"
PROJECT_STEM = "USB_BMP280_READER"  # == STATE_FIXTURE's project_stem
SHEET_IDS = {
    "POWER": "426b418a-2f17-4fd4-91ef-fa1594246010",
    "CONTROLLER": "a35a3025-8ad9-4438-ad6b-584c30726800",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---- pure helpers ------------------------------------------------------------


def test_user_may_edit_layout_tiers():
    def u(tier=None, role=""):
        return types.SimpleNamespace(tier=tier, role=role)

    assert user_may_edit_layout(u(tier="pro"))
    assert user_may_edit_layout(u(tier="max"))
    assert user_may_edit_layout(u(tier="free", role="admin"))
    assert not user_may_edit_layout(u(tier="free"))
    assert not user_may_edit_layout(u(tier=None))
    assert not user_may_edit_layout(None)


def test_leaf_artifacts_exist(tmp_path):
    assert not leaf_artifacts_exist(tmp_path)
    leaf = tmp_path / ".experiments" / "subcircuits" / "leaf__abc"
    leaf.mkdir(parents=True)
    assert not leaf_artifacts_exist(tmp_path)  # dir without routed board
    (leaf / "leaf_routed.kicad_pcb").write_text("x", encoding="utf-8")
    assert leaf_artifacts_exist(tmp_path)


def test_project_render_url_for(tmp_path):
    png = tmp_path / ".experiments" / "subcircuits" / "x" / "renders" / "leaf_canvas.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"png")
    url = _project_render_url_for(tmp_path, "TOK")(png)
    assert url is not None
    assert url.startswith("/project/TOK/render/.experiments/subcircuits/x/renders/leaf_canvas.png?v=")
    # Outside the project dir -> not servable.
    other = tmp_path.parent / "elsewhere.png"
    other.write_bytes(b"png")
    assert _project_render_url_for(tmp_path, "TOK")(other) is None


def test_manual_preview_name():
    assert manual_preview_name("FOO") == "FOO_manual_preview.kicad_pcb"


# ---- simulation flows --------------------------------------------------------

user_simulation = pytest.importorskip(
    "nicegui.testing.user_simulation"
).user_simulation


@pytest.fixture
async def harness(tmp_path):
    async with user_simulation() as u:
        mod = sys.modules.get(WEB)
        web = importlib.reload(mod) if mod else importlib.import_module(WEB)
        store = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
        web._STORE = store
        real_fetch = web._safe_fetch
        web._safe_fetch = lambda key: web._FETCH_ERROR
        acct = store.create_user(EMAIL, PASSWORD)
        acct = store.consume_verification_token(store.create_verification_token(acct.id))
        store.record_consent(acct.id, LEGAL_VERSION)
        try:
            yield u, web, store, acct
        finally:
            web._safe_fetch = real_fetch
            web._STORE = None
            web._LIVE_RUNS.clear()


def _layout_project_dir(store, user_id: int, pid: int) -> Path:
    return store.projects_dir / str(user_id) / str(pid) / "generated" / PROJECT_STEM


def _leaf_dir(project_dir: Path, name: str) -> Path:
    key = derive_leaf_key(name, f"{name}.kicad_sch", f"/{SHEET_IDS[name]}")
    return project_dir / ".experiments" / "subcircuits" / key


def _persisted_project_with_board(
    store, user_id: int, *, status: str = "ok", with_pcb: bool = True,
    missing_leaf: str | None = None, with_saved_layout: bool = False,
) -> int:
    """A finished project whose generated tree carries leaf artifacts
    (dummy files; the editor's leaf discovery falls back to metadata
    dims when rendering fails) and, optionally, the promoted board.

    The stem must match the state fixture's project_stem and the dir
    must hold a .kicad_sch: that's how _discover_generated_dir finds
    the project (and how open_project derives pcb_ready)."""
    pid = seed_project(store, user_id, f"{PROJECT_STEM} brief")
    base = store.projects_dir / str(user_id) / str(pid)
    (base / ".kicraft").mkdir(parents=True)
    (base / "brief.txt").write_text("brief", encoding="utf-8")
    shutil.copy2(STATE_FIXTURE, base / ".kicraft" / "state.json")

    pd = _layout_project_dir(store, user_id, pid)
    pd.mkdir(parents=True)
    sheets = []
    for name, uuid in SHEET_IDS.items():
        sheet_file = f"{name}.kicad_sch"
        sheets.append(
            f'(sheet (uuid "{uuid}") (property "Sheetname" "{name}") '
            f'(property "Sheetfile" "{sheet_file}"))'
        )
        (pd / sheet_file).write_text("(kicad_sch)", encoding="utf-8")
        problem = missing_leaf if name == "CONTROLLER" else None
        if problem == "missing_dir":
            continue
        leaf = _leaf_dir(pd, name)
        leaf.mkdir(parents=True)
        if problem != "board_only":
            metadata = [] if problem == "malformed_metadata" else {
                "instance_path": f"/{uuid}",
                "sheet_name": name,
                "local_board_outline": {"width_mm": 20.0, "height_mm": 12.0},
            }
            (leaf / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        if problem != "metadata_only":
            (leaf / "leaf_routed.kicad_pcb").write_text(
                "" if problem == "empty_board" else "(kicad_pcb)", encoding="utf-8"
            )
    (pd / f"{PROJECT_STEM}.kicad_sch").write_text(
        "(kicad_sch " + " ".join(sheets) + ")", encoding="utf-8"
    )
    if with_saved_layout:
        manual = pd / ".experiments" / "manual"
        manual.mkdir(parents=True)
        (manual / "manual_layout.json").write_text(json.dumps({
            "schema_version": "manual_layout.v1",
            "board_outline": {"min": {"x": 0, "y": 0}, "max": {"x": 60, "y": 30}},
            "placements": [
                {"instance_path": f"/{uuid}", "origin": {"x": 5 + i * 25, "y": 5},
                 "rotation": 0}
                for i, uuid in enumerate(SHEET_IDS.values())
            ],
        }), encoding="utf-8")
    if with_pcb:
        (pd / f"{PROJECT_STEM}.kicad_pcb").write_text("(kicad_pcb)", encoding="utf-8")
    store.finish_project(pid, status, stem=PROJECT_STEM, dir_path=str(base))
    return pid


async def _login(u):
    await u.open("/login")
    u.find("Email").type(EMAIL)
    u.find("Password").type(PASSWORD).trigger("keydown.enter")
    await u.should_see("design a PCB from a sentence")


async def test_pro_user_opens_layout_editor(harness):
    u, web, store, acct = harness
    store.set_tier(EMAIL, "pro")
    _persisted_project_with_board(store, acct.id)

    await _login(u)  # auto-opens the unseen finished project
    await u.should_see("USB_BMP280_READER")
    await u.should_see("Edit board layout")

    from nicegui import ui
    u.find("Edit board layout", kind=ui.button).click()
    await u.should_see("Manual layout")
    await u.should_see("Save & stamp preview")
    await u.should_see("Mounting Holes")
    await u.should_see("View options")

    # Back out: the close is deferred one tick and the board view is
    # repainted by the page's 0.2 s render timer, so allow more retries
    # than the 3 x 0.1 s default.
    u.find("Back to board", kind=ui.button).click()
    await u.should_see("Edit board layout", retries=30)


@pytest.mark.parametrize("missing_leaf", [
    "missing_dir", "metadata_only", "board_only", "malformed_metadata", "empty_board",
])
async def test_partial_rescue_cannot_save_or_route_a_previously_saved_layout(harness, missing_leaf):
    from nicegui import ui

    u, _, store, acct = harness
    store.set_tier(EMAIL, "max")
    _persisted_project_with_board(
        store, acct.id, status="failed", with_pcb=False, missing_leaf=missing_leaf,
        with_saved_layout=True,
    )

    await _login(u)
    u.find("Rescue: lay out the board manually", kind=ui.button).click()
    await u.should_see("Missing or incomplete circuit blocks: CONTROLLER", retries=30)
    await u.should_see("Saving and routing are disabled")
    await u.should_see("View options")  # The remaining POWER leaf is still drawable.
    assert not u.find("Save & stamp preview", kind=ui.button).elements.pop().enabled
    assert not u.find("Route this layout", kind=ui.button).elements.pop().enabled


@pytest.mark.parametrize(("action", "lose_during_canvas_read"), [
    pytest.param("Save & stamp preview", False, id="stale-save"),
    pytest.param("Route this layout", False, id="stale-route"),
    pytest.param("Save & stamp preview", True, id="during-save"),
])
async def test_manual_layout_callbacks_refuse_a_leaf_lost_after_opening(
    harness, monkeypatch, action, lose_during_canvas_read,
):
    from nicegui import ui

    u, _, store, acct = harness
    store.set_tier(EMAIL, "max")
    pid = _persisted_project_with_board(
        store, acct.id, status="failed", with_pcb=False, with_saved_layout=True,
    )
    pd = _layout_project_dir(store, acct.id, pid)
    manual = pd / ".experiments" / "manual"
    layout = manual / "manual_layout.json"
    original_layout = layout.read_bytes()

    await _login(u)
    u.find("Rescue: lay out the board manually", kind=ui.button).click()
    await u.should_see(action, retries=30)
    assert u.find(action, kind=ui.button).elements.pop().enabled
    routed = _leaf_dir(pd, "CONTROLLER") / "leaf_routed.kicad_pcb"
    if lose_during_canvas_read:
        run_javascript = ui.run_javascript

        async def canvas_reply():
            routed.unlink()
            return original_layout.decode("utf-8")

        def reply_to_canvas_state(script, *args, **kwargs):
            if ".getState()" in script:
                return canvas_reply()
            return run_javascript(script, *args, **kwargs)

        monkeypatch.setattr(ui, "run_javascript", reply_to_canvas_state)
    else:
        routed.unlink()
    u.find(action, kind=ui.button).click()
    await u.should_see("Missing or incomplete circuit blocks: CONTROLLER", retries=30)

    assert not u.find("Save & stamp preview", kind=ui.button).elements.pop().enabled
    assert not u.find("Route this layout", kind=ui.button).elements.pop().enabled
    assert layout.read_bytes() == original_layout
    events = [
        json.loads(line)["event"]
        for line in (manual / "usage.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "route_enqueued" not in events


async def test_failed_route_attempt_shows_diagnosis_card(harness):
    """A persisted last_route_result.json with a verify failure must
    surface its diagnosis (counts + unconnected nets) when the editor
    reopens -- the round trip out of the generic failed-build view."""
    u, web, store, acct = harness
    store.set_tier(EMAIL, "pro")
    pid = _persisted_project_with_board(store, acct.id)
    base = store.projects_dir / str(acct.id) / str(pid)
    manual = (base / "generated" / "USB_BMP280_READER" / ".experiments"
              / "manual")
    manual.mkdir(parents=True)
    (manual / "last_route_result.json").write_text(json.dumps({
        "rc": 7, "stage": "verify", "finished_at": "2026-07-17T00:00:00+00:00",
        "verify": {"shorts": 0, "unconnected": 2,
                   "unconnected_nets": ["SDA", "SCL"], "violations": []},
    }), encoding="utf-8")

    await _login(u)
    await u.should_see("Edit board layout")

    from nicegui import ui
    u.find("Edit board layout", kind=ui.button).click()
    await u.should_see("Manual layout")
    await u.should_see("failed verification", retries=30)
    await u.should_see("SDA, SCL", retries=10)


async def test_review_required_manual_route_shows_draft_not_failure(harness):
    from nicegui import ui

    u, _, store, acct = harness
    store.set_tier(EMAIL, "pro")
    pid = _persisted_project_with_board(store, acct.id, status="review_required")
    base = store.projects_dir / str(acct.id) / str(pid)
    manual = base / "generated" / "USB_BMP280_READER" / ".experiments" / "manual"
    manual.mkdir(parents=True)
    (manual / "last_route_result.json").write_text(json.dumps({
        "rc": REVIEW_REQUIRED_RC, "stage": "review_required",
        "verify": {"shorts": 0, "unconnected": 0, "violations": []},
    }), encoding="utf-8")

    await _login(u)
    await u.should_see("Edit board layout")
    u.find("Edit board layout", kind=ui.button).click()
    await u.should_see("Last routing attempt produced an editable draft.", retries=30)
    await u.should_see("USB fabrication confirmation is still needed.")
    await u.should_not_see("failed verification")


async def test_free_user_sees_upgrade_gate(harness):
    u, web, store, acct = harness
    _persisted_project_with_board(store, acct.id)

    await _login(u)
    await u.should_see("Edit board layout")
    await u.should_see("Upgrade")  # the /pricing link next to the disabled button

    from nicegui import ui
    btn = u.find("Edit board layout", kind=ui.button).elements.pop()
    assert not btn.enabled


async def test_failed_project_offers_rescue(harness):
    u, web, store, acct = harness
    store.set_tier(EMAIL, "max")
    _persisted_project_with_board(
        store, acct.id, status="failed", with_pcb=False, with_saved_layout=True,
    )

    await _login(u)
    await u.should_see("USB_BMP280_READER")
    await u.should_see("Rescue: lay out the board manually")

    from nicegui import ui
    u.find("Rescue: lay out the board manually", kind=ui.button).click()
    await u.should_see("Manual layout")
    await u.should_see("Save & stamp preview")
    assert u.find("Save & stamp preview", kind=ui.button).elements.pop().enabled
    assert u.find("Route this layout", kind=ui.button).elements.pop().enabled


async def test_pro_user_opens_placement_rules_panel(harness):
    u, web, store, acct = harness
    store.set_tier(EMAIL, "pro")
    _persisted_project_with_board(store, acct.id)

    await _login(u)
    await u.should_see("Placement rules")

    from nicegui import ui
    u.find("Placement rules", kind=ui.button).click()
    await u.should_see("Apply & re-place", retries=10)
    await u.should_see("Auto size")
    # Grouped component rows come from the schematic; the dummy sheet
    # parses to no components, so just the chrome is asserted here (the
    # rules data layer itself is covered by test_gui_per_component_overrides
    # and test_placement_section).

    u.find("Back to board", kind=ui.button).click()
    await u.should_see("Placement rules", retries=30)


async def test_fixed_board_rules_require_both_dimensions(harness):
    u, web, store, acct = harness
    store.set_tier(EMAIL, "pro")
    _persisted_project_with_board(store, acct.id)

    await _login(u)
    await u.should_see("Placement rules")
    from nicegui import ui
    u.find("Placement rules", kind=ui.button).click()
    await u.should_see("Auto size")
    u.find("Auto size", kind=ui.switch).click()
    u.find("Apply & re-place", kind=ui.button).click()
    await u.should_see("Enter both board dimensions when Auto size is off.")
    await u.should_not_see("Apply placement rules and re-place the board?")

    u.find("W (mm)", kind=ui.number).clear().type("60")
    u.find("H (mm)", kind=ui.number).clear().type("40")
    u.find("Apply & re-place", kind=ui.button).click()
    await u.should_see("Apply placement rules and re-place the board?")
