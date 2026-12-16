"""End-to-end (simulated browser) test of the workspace default view.

Reproduces the reported flow: a user kicks off a design, clicks away to
/parts, and returns to "/". The index page must re-attach to the in-flight
run (live "Designing ..." status line from the first second of the run),
not land on a blank "new project" composer. Uses NiceGUI's User simulation --
no real browser, no LLM, no build: the "run" is a state dict in
web._LIVE_RUNS, exactly what a worker thread registers.

web.py registers its pages at import time, but the simulation context resets
NiceGUI's globals on entry (and drops the module from sys.modules on exit),
so the harness (re)imports web inside the context to register its pages on
the fresh app, and yields that module for the test to poke.
"""
from __future__ import annotations

from account_fixtures import seed_project

import importlib
import json
import shutil
import sys
from pathlib import Path

import pytest
from nicegui.testing.user_simulation import user_simulation

from kicraft.server.accounts import AccountStore
from kicraft.server.config import LEGAL_VERSION

pytestmark = pytest.mark.anyio

EMAIL, PASSWORD = "dev@example.com", "hunter2hunter2"
AUTO_DEFAULTS = "Auto Default Questions"
WEB = "kicraft.server.web"
STATE_FIXTURE = Path(__file__).parent / "fixtures" / "bmp280_reader_state.json"


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_signup_client_ip_uses_only_trusted_proxy_processing():
    from starlette.requests import Request
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
    from kicraft.server import web

    seen = []

    async def app(scope, receive, send):
        seen.append(web._client_ip(Request(scope)))

    middleware = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")
    for peer in ("203.0.113.5", "127.0.0.1"):
        scope = {"type": "http", "client": (peer, 1234), "scheme": "http",
                 "headers": [(b"x-forwarded-for", b"198.51.100.7")]}
        await middleware(scope, None, None)
    assert seen == ["203.0.113.5", "198.51.100.7"]


@pytest.fixture
async def harness(tmp_path, monkeypatch):
    # NiceGUI removes every parent of a page module, but leaves other imported
    # children cached. Restore the package objects for subsequent library tests.
    for package in ("kicraft", "kicraft.server"):
        monkeypatch.setitem(sys.modules, package, sys.modules[package])
    async with user_simulation() as u:
        mod = sys.modules.get(WEB)
        web = importlib.reload(mod) if mod else importlib.import_module(WEB)
        store = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
        web._STORE = store
        # No live pricing in tests: resolve every BOM price fetch to the error
        # sentinel instantly instead of hitting easyeda/jlcpcb from a thread.
        real_fetch = web._safe_fetch
        web._safe_fetch = lambda key: web._FETCH_ERROR
        acct = store.create_user(EMAIL, PASSWORD)
        acct = store.consume_verification_token(
            store.create_verification_token(acct.id))  # verified so clone works
        store.record_consent(acct.id, LEGAL_VERSION)
        try:
            yield u, web, store, acct
        finally:
            web._safe_fetch = real_fetch
            web._STORE = None
            web._LIVE_RUNS.clear()


async def test_signup_rechecks_invite_before_creating_account(harness, monkeypatch):
    u, _web, store, _acct = harness
    store.create_invite_code("ONEUSE", "pro", duration_days=30, max_uses=1)
    original_check = store.check_invite_code

    def check_then_concurrent_signup(code):
        grant = original_check(code)
        store.create_user("winner@example.com", "password", invite_code=code)
        return grant

    monkeypatch.setattr(store, "check_invite_code", check_then_concurrent_signup)
    await u.open("/signup")
    u.find("Email").type("loser@example.com")
    u.find("Password").type("password")
    u.find("Invite code").type("ONEUSE")
    u.find("I agree to the Terms of Service and Privacy Policy").click()
    u.find("Create account").click()
    await u.should_see("Invalid or disabled invite code.")
    assert store.get_user_by_email("loser@example.com") is None
    assert store.get_user_by_email("winner@example.com").tier == "pro"


async def test_login_throttle_keeps_generic_error(harness):
    u, _web, store, _acct = harness
    for _ in range(5):
        assert store.authenticate(EMAIL, "incorrect", client_ip="203.0.113.5") is None
    await u.open("/login")
    u.find("Email").type(EMAIL)
    u.find("Password").type(PASSWORD).trigger("keydown.enter")
    await u.should_see("Wrong email or password.")
    await u.should_not_see("design a PCB from a sentence")


def _persisted_project(store, user_id: int, brief: str, stem: str, *, auto_default_questions=False) -> int:
    """Lay a finished project on disk the way build-in-place does (brief +
    .kicraft/state.json + the fab package) and record its row, so open/clone flows
    run against the real artifact layout."""
    pid = seed_project(store, user_id, brief, auto_default_questions=auto_default_questions)
    base = store.projects_dir / str(user_id) / str(pid)
    (base / ".kicraft").mkdir(parents=True)
    (base / "brief.txt").write_text(brief, encoding="utf-8")
    shutil.copy2(STATE_FIXTURE, base / ".kicraft" / "state.json")
    (base / "kicraft_project.zip").write_bytes(b"package")
    store.finish_project(pid, "ok", stem=stem, dir_path=str(base),
                         zip_path=str(base / "kicraft_project.zip"))
    return pid


async def _login(u):
    await u.open("/login")
    u.find("Email").type(EMAIL)
    # Enter in the password field submits (the page wires keydown.enter);
    # find("Sign in").click() would hit the "Sign in to design..." LABEL first.
    u.find("Password").type(PASSWORD).trigger("keydown.enter")
    await u.should_see("design a PCB from a sentence")  # the workspace header


_HALL = "ah49entr-g1-analog-hall@2"
_PREVIEWS = ("BLOCK.kicad_sch", "reference.kicad_pcb")


async def test_circuit_auth_and_consent(harness):
    u, _, store, acct = harness
    for redirect in ("/login", "/consent"):
        if redirect == "/consent":
            await _login(u)
            store.record_consent(acct.id, "obsolete")
        for path in ("/circuits", f"/circuits/{_HALL}"):
            response = await u.http_client.get(path, follow_redirects=False)
            assert response.is_redirect and response.headers["location"] == redirect
        for name in _PREVIEWS:
            response = await u.http_client.get(f"/circuit-preview/{_HALL}/{name}")
            assert response.status_code == 404 and response.text == "not found"


async def test_circuit_library_navigation(harness):
    from kicraft.server.circuit_catalog import circuit_catalog

    u, _, _, _ = harness
    await _login(u)
    u.find("Circuit library").click()
    total = len(circuit_catalog())
    await u.should_see(f"{total} of {total} circuits")
    u.find("Search circuits").type("AH49ENTR 100nf")
    u.find("Sheet role").click()
    u.find("Power").click()
    await u.should_see("No circuits match these filters.")
    u.find("Sheet role").click()
    u.find("Sensor").click()
    await u.should_see(f"1 of {total} circuits")
    u.find(_HALL).click()
    await u.should_see("Routed reference layout. Not fabrication approval.")
    for text in ("Bill of materials", "U1", "C1", "100nF", "Supply voltage: 3.3 V", "Specifications"):
        await u.should_see(text)
    for name, prefix in zip(_PREVIEWS, ("(kicad_sch", "(kicad_pcb"), strict=True):
        response = await u.http_client.get(f"/circuit-preview/{_HALL}/{name}")
        assert response.status_code == 200 and response.text.startswith(prefix)
        assert response.headers["cache-control"] == "private, no-store"
        assert response.headers["content-type"].startswith("text/plain")
    u.find("Back to library").click()
    await u.should_see(f"{total} of {total} circuits")
    u.find("Back to workspace").click()
    await u.should_see("design a PCB from a sentence")
    u.find("Part library").click()
    await u.should_see("part library")
    u.find("Back to workspace").click()
    await u.should_see("design a PCB from a sentence")


async def test_circuit_unknown_and_corrupt(harness, tmp_path, monkeypatch):
    from kicraft.server import circuit_catalog as catalog

    u, _, _, _ = harness
    await _login(u)
    for recipe in ("missing@1", "rp2040-minimal@4"):
        await u.open(f"/circuits/{recipe}")
        await u.should_see("Circuit not found")
        assert (await u.http_client.get(f"/circuit-preview/{recipe}/{_PREVIEWS[0]}")).status_code == 404
    for name in ("reference.kicad_sch", "reference.json", "BOUNDARY.kicad_sch",
                 "reference.kicad_pro", "..%2Freference.json"):
        assert (await u.http_client.get(f"/circuit-preview/{_HALL}/{name}")).status_code == 404
    folder = tmp_path / _HALL
    shutil.copytree(catalog.PROJECTS / _HALL, folder)
    monkeypatch.setattr(catalog, "PROJECTS", tmp_path)
    (folder / _PREVIEWS[1]).write_text("damaged")
    await u.open(f"/circuits/{_HALL}")
    await u.should_see("Reference files unavailable")
    await u.should_see("100nF")
    await u.should_not_see("Routed reference layout.")
    for name in _PREVIEWS:
        assert (await u.http_client.get(f"/circuit-preview/{_HALL}/{name}")).status_code == 404


async def test_circuit_empty_index_and_current_labels(harness, monkeypatch):
    from kicraft.server import circuit_catalog as catalog

    u, _, _, _ = harness
    await _login(u)
    await u.open("/circuits/pam8302a-pwm-speaker@2")
    await u.should_see("Budget reservation (vdd): 0.6 A")
    await u.should_not_see("Rated output current")
    await u.open("/circuits/dual-source-battery-power@2")
    await u.should_see("Rated output current: 0.5 A")
    await u.open("/circuits/ams1117-3v3@3")
    await u.should_see("Output voltage: 3.3 V")
    await u.open("/circuits/usb-c-pd-receptacle@3")
    await u.should_see("1 component")
    await u.should_not_see("1 components")
    monkeypatch.setattr(catalog, "circuit_catalog", lambda: ())
    await u.open("/circuits")
    await u.should_see("No circuits are available right now.")


async def test_returning_to_index_attaches_to_live_run(harness):
    u, web, store, acct = harness
    pid = seed_project(store, acct.id, "usb battery bank")
    live = web._fresh_run_state()
    live.update(running=True, user_id=acct.id, project_id=pid,
                brief="usb battery bank")
    web._LIVE_RUNS[pid] = live

    await _login(u)  # lands on "/" -- the return to the workspace
    await u.should_see("usb battery bank")  # attached to the run, not blank
    # The live summary (above the stage tabs) says what is happening; the project
    # list lives on /projects, so this is the workspace's own status surface.
    await u.should_see("Running")


async def test_attached_workspace_streams_a_new_attempt_without_reload(harness):
    u, web, store, acct = harness
    pid = seed_project(store, acct.id, "resume stream")
    live = web._fresh_run_state()
    live.update(running=True, user_id=acct.id, project_id=pid, brief="resume stream")
    web._LIVE_RUNS[pid] = live
    web._start_attempt(live, mode="design")
    web._record_progress_event(live, {"kind": "stage_start", "stage": "intent"})
    for _ in range(10):
        web._record_progress_event(live, {"kind": "reasoning_delta", "text": "old "})

    await _login(u)
    await u.should_see("Intent started")
    web._start_attempt(live, mode="continue")
    web._record_progress_event(live, {"kind": "stage_start", "stage": "architecture"})
    await u.should_see("Architecture started")

async def test_blank_composer_when_nothing_needs_attention(harness):
    # The project list moved to /projects, so a fresh user lands on the blank
    # composer (first-run welcome), not an inline "No projects yet" list.
    u, web, store, acct = harness
    await _login(u)
    await u.should_see("Welcome to KiCraft")


async def test_new_design_clears_previous_brief(harness):
    u, _web, _store, _acct = harness
    await _login(u)
    u.find("Describe your board").type("A connector board")
    u.find("New design").click()
    assert next(iter(u.find("Describe your board").elements)).value == ""


async def test_router_selector_is_absent_from_new_run(harness, monkeypatch):
    u, web, _store, _acct = harness
    await _login(u)
    await u.should_not_see("Router")
    await u.should_not_see("KiCad Routing Tools")
    captured = {}

    def fake_design_worker(brief, state):
        captured.update(brief=brief, state=dict(state))

    class ImmediateThread:
        def __init__(self, *, target, args=(), kwargs=None, **_):
            self.target = target
            self.args = args
            self.kwargs = kwargs or {}

        def start(self):
            self.target(*self.args, **self.kwargs)

        def join(self, *_args, **_kwargs):
            return None

        def is_alive(self):
            return False

    monkeypatch.setattr(web, "_design_worker", fake_design_worker)
    monkeypatch.setattr(web.threading, "Thread", ImmediateThread)
    u.find("Describe your board").type("an RP2040 status LED")
    u.find("Design").click()
    assert captured["brief"] == "an RP2040 status LED"
    assert "routing_backend" not in captured["state"]

async def test_cloned_project_opens_with_bom(harness):
    """Reported: 'when i cloned a public project i couldnt see the BOM at all,
    just a blank screen.' A clone must land the user IN the cloned project
    (auto-open of the fresh unseen result) with its BOM inspector populated
    from the cloned state.json -- not on a blank composer."""
    u, web, store, acct = harness

    owner = store.create_user("owner@example.com", "ownerpw12345")
    owner = store.consume_verification_token(store.create_verification_token(owner.id))
    src_id = _persisted_project(store, owner.id, "bmp280 reader", "BMP280_READER",
                                auto_default_questions=True)

    pid, err = web._clone_project(store.get_project(src_id), acct,
                                  make_private=False)
    assert err is None and pid is not None
    assert store.get_project(pid).auto_default_questions is False

    await _login(u)  # the post-clone ui.navigate.to("/")
    await u.should_see("BMP280_READER")  # auto-opened the clone
    # The BOM tab's inspector renders the cloned parts (render-timer driven).
    await u.should_see("Summary")
    await u.should_see("Parts")


async def test_clone_deep_link_outranks_parked_default(harness):
    """The clone flow navigates to /?project=<clone id>. Without the deep link
    a plain "/" would auto-open an older parked run instead of the fresh copy
    (parked runs outrank unseen finished results in the default pick)."""
    u, web, store, acct = harness
    store.set_tier(EMAIL, "max")  # room for two designs: the parked + the clone
    parked = _persisted_project(store, acct.id, "old parked design", "PARKED_ONE")
    store.update_project_status(parked, "awaiting_input")

    owner = store.create_user("owner2@example.com", "ownerpw12345")
    owner = store.consume_verification_token(store.create_verification_token(owner.id))
    src = _persisted_project(store, owner.id, "bmp280 reader", "BMP280_READER")
    pid, err = web._clone_project(store.get_project(src), store.get_user(acct.id),
                                  make_private=False)
    assert err is None

    await _login(u)  # plain "/": the parked design wins the default pick
    await u.should_see("Waiting for your answer")

    await u.open(f"/?project={pid}")  # what do_clone navigates to
    await u.should_not_see("Waiting for your answer")
    await u.should_see(store.get_project(pid).brief)


async def test_reviewed_operating_point_requires_explicit_approval_on_reopen(harness):
    from nicegui import ui
    from kicraft.design.models import ConversationState, IntentSlot
    from kicraft.eval.electrical_baseline import inventory
    from kicraft.server.electrical_session import CONFIRM, PROFILE
    from kicraft.server.session import remaining_stages, run_session

    u, _, store, acct = harness
    _, brief, facts, _, _ = next(inventory())
    pid = seed_project(store, acct.id, brief, auto_default_questions=False)
    root = store.projects_dir / str(acct.id) / str(pid)
    (root / ".kicraft").mkdir(parents=True)
    intent = IntentSlot(goal=brief, **{k: facts[k] for k in ("constraints", "named_parts", "obligations")})
    state = ConversationState(intent=intent)
    path = root / ".kicraft/state.json"
    path.write_text(state.model_dump_json())
    result = run_session(root, brief, remaining_stages(state.model_dump()), auto_default_questions=False)
    assert result["status"] == "awaiting_input"
    saved = path.read_bytes()
    store.finish_project(pid, "awaiting_input", stem="FILTER", dir_path=str(root))
    await _login(u)
    await u.should_see(PROFILE)
    await u.should_not_see(f"{CONFIRM} (Recommended default)")
    await u.should_see("Default: keep on hold.")
    u.find("Submit & continue").click()
    await u.should_see("Answer each required question before continuing.")
    u.find(CONFIRM).click()
    assert any(e.value == CONFIRM for e in u.find(ui.input).elements)
    assert path.read_bytes() == saved

    u.find("Other operating point").click()
    u.find("Submit & continue").click()
    await u.should_see("Start a new design from this brief", retries=15)
    assert store.get_project(pid).status == "failed"
    assert path.read_bytes() == saved


async def test_reopen_shows_earlier_intent_question_before_compiler_consent(harness):
    from kicraft.server.electrical_session import CONFIRM

    u, _, store, acct = harness
    brief = "Two-channel filter"
    pid = seed_project(store, acct.id, brief, auto_default_questions=False)
    root = store.projects_dir / str(acct.id) / str(pid)
    path = root / ".kicraft/state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "intent": {"goal": brief},
        "electrical_plan": {"pending_requirements": "current"},
        "open_questions": [
            {"stage": "architecture", "text": "Approve the conditions?", "blocking": True,
             "options": [CONFIRM, "Other operating point"]},
            {"stage": "intent", "text": "What voltage is present?", "material": True},
            {"stage": "intent", "text": "What temperature range is needed?", "material": True},
        ],
    }))
    store.finish_project(pid, "awaiting_input", stem="FILTER", dir_path=str(root))
    await _login(u)
    await u.should_see("What voltage is present?")
    await u.should_see("Default: keep on hold until the required information is verified.")
    await u.should_not_see("What temperature range is needed?")
    await u.should_not_see(CONFIRM)


async def test_reopen_shows_decisions_and_prefills_a_separate_revision(harness):
    from kicraft.server.electrical_session import CONFIRM

    u, _, store, acct = harness
    original = "Two-channel passive filter"
    pid = seed_project(store, acct.id, original, auto_default_questions=True)
    root = store.projects_dir / str(acct.id) / str(pid)
    path = root / ".kicraft/state.json"
    path.parent.mkdir(parents=True)
    assumption = "Which connector? → Screw terminal (defaulted); matches the low-current design."
    path.write_text(json.dumps({
        "intent": {"goal": original, "assumptions": [assumption]},
        "electrical_plan": {"decisions": [
            {"id": "operating-profile", "answer": "High-impedance load", "source": "autonomous",
             "rationale": "Reviewed for a low-impedance source.",
             "implications": "Do not expect the cutoff at a 50 Ω load."},
        ]},
    }))
    store.finish_project(pid, "failed", stem="FILTER", dir_path=str(root))
    before = path.read_bytes()
    await _login(u)
    await u.open(f"/?project={pid}")
    await u.should_see("Design decisions")
    await u.should_see(assumption)
    await u.should_see("Automatically selected operating profile: High-impedance load")
    await u.should_see("Rationale: Reviewed for a low-impedance source.")
    await u.should_see("Implications: Do not expect the cutoff at a 50 Ω load.")
    await u.should_not_see(CONFIRM)

    u.find("Revise in a new design").click()
    await u.should_see("Describe your board")
    assert next(iter(u.find("Describe your board").elements)).value == original
    assert next(iter(u.find(AUTO_DEFAULTS).elements)).value is False
    assert [p.id for p in store.list_projects(acct.id)] == [pid]
    assert store.get_project(pid).auto_default_questions is True
    assert path.read_bytes() == before


async def test_opted_in_blocker_stops_and_reopens_with_prefilled_revision(harness, monkeypatch):
    u, web, store, acct = harness
    message = "Specify the measured enclosure clearance in a revised brief."
    builds = []

    def scenario(ws, brief, stages, **kwargs):
        if not kwargs["auto_default_questions"]:
            return {"status": "awaiting_input", "questions": [
                {"stage": "intent", "text": "What is the enclosure clearance?", "blocking": True}]}
        return {"status": "failed", "last_stage": "intent",
                "failure_kind": "electrical_unsupported", "retry_action": "new_from_brief",
                "message": message}

    monkeypatch.setattr(web, "run_session", scenario)
    monkeypatch.setattr(web, "_drive_build_queue", lambda *a, **kw: builds.append(a))
    await _login(u)
    await u.should_see("allow stock exceptions, or authorize fabrication")
    u.find(AUTO_DEFAULTS).click()
    original = "A controller for my existing enclosure"
    u.find("Describe your board").type(original)
    u.find("Design").click()
    await u.should_see(message, retries=15)
    await u.should_see("Start a new design from this brief", retries=15)
    project = store.list_projects(acct.id)[0]
    assert project.status == "failed"
    assert project.auto_default_questions is True
    assert not builds
    await u.open(f"/?project={project.id}")
    await u.should_see(message)
    await u.should_not_see("Answer questions")
    await u.should_not_see("Continue design")
    u.find("Start a new design from this brief").click()
    await u.should_see("Describe your board")
    assert next(iter(u.find("Describe your board").elements)).value == original
    assert next(iter(u.find(AUTO_DEFAULTS).elements)).value is False


async def test_interactive_policy_reopens_and_requires_every_blocker(harness, monkeypatch):
    from nicegui import ui
    from nicegui.testing.user_interaction import UserInteraction
    from kicraft.server.stage_state_io import attach_questions

    u, web, store, acct = harness
    calls = []

    def scenario(ws, brief, stages, **kwargs):
        calls.append(kwargs.get("answers"))
        questions = [
            {"stage": "intent", "text": "Which connector?", "blocking": True,
             "options": ["USB-C", "Terminal block"]},
            {"stage": "intent", "text": "Which mounting style?", "blocking": True,
             "options": ["Mounting holes", "No mounting holes"]},
        ] if len(calls) == 1 else [
            {"stage": "intent", "text": "What enclosure clearance?", "blocking": True,
             "options": ["Measure the enclosure", "Use supplied dimensions"]},
        ]
        if kwargs["auto_default_questions"]:
            return {"status": "failed"}
        attach_questions(Path(ws) / ".kicraft" / "state.json", "intent", questions)
        kwargs["progress"]({"kind": "question", "stage": "intent", "questions": questions})
        return {"status": "awaiting_input", "last_stage": "intent", "questions": questions}

    monkeypatch.setattr(web, "run_session", scenario)
    await _login(u)
    assert next(iter(u.find(AUTO_DEFAULTS).elements)).value is False
    u.find("Describe your board").type("A connector board")
    u.find("Design").click()
    await u.should_see("Which mounting style?")
    project = store.list_projects(acct.id)[0]
    assert project.auto_default_questions is False
    web._LIVE_RUNS.pop(project.id, None)
    await u.open(f"/?project={project.id}")
    await u.should_see("Which connector?")
    fields = sorted(
        (e for e in u.find(ui.input).elements if e._props.get("placeholder") == "Type your answer…"),
        key=lambda e: e.id,
    )
    assert [e.value for e in fields] == ["", ""]
    UserInteraction(u, {fields[0]}, None).type("A custom locking connector")
    u.find("Submit & continue").click()
    await u.should_see("Answer each required question before continuing.")
    assert calls == [None]
    u.find("Mounting holes (Recommended default)").click()
    u.find("Submit & continue").click()
    await u.should_see("What enclosure clearance?")
    assert calls[-1] == [
        {"text": "Which connector?", "answer": "A custom locking connector"},
        {"text": "Which mounting style?", "answer": "Mounting holes"},
    ]
    u.find("New design").click()
    await u.should_see(AUTO_DEFAULTS)
    assert next(iter(u.find(AUTO_DEFAULTS).elements)).value is False
    assert store.get_project(project.id).auto_default_questions is False
