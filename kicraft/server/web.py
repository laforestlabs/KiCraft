"""kicraft.io web app: a gated, capped, live front end over the agent loop.

A single page: enter a brief, watch each design stage's reasoning stream in as it
commits, follow the whole pipeline on an all-phases stepper, see the schematic and
the routed board rendered natively in the browser (KiCanvas), and download the
finished KiCad project. Every model call still flows through the capped gateway
(SpendGuard), so the global spend ceilings and kill switch apply to the whole site.
Access is gated by a shared password (KICRAFT_ACCESS_PASSWORD) so only invited
users spend the balance.

Run locally:   KICRAFT_ACCESS_PASSWORD=secret python -m kicraft.server.web
"""
from __future__ import annotations

import asyncio
import datetime as dt
import fcntl
import hashlib
import hmac
import importlib
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from pathlib import Path
from urllib.parse import quote

from nicegui import app, ui
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import FileResponse, PlainTextResponse, RedirectResponse, StreamingResponse

from .accounts import (
    _RESET_TTL_SECONDS,
    _VERIFY_TTL_SECONDS,
    TIERS,
    AccountStore,
    is_admin,
)
from .config import LEGAL_VERSION, Settings, default_legal_dir
from .examples import BRIEF_SEED_MODULO, EXAMPLE_PROMPTS, generate_brief
from .question_policy import question_options, suggested_answer
from .work_admission import ProductionDraining, active_project_worker
from .kicanvas import KICANVAS_ASSET, KiCanvasSource, KiCanvasView
from .layout_panel import (
    LayoutEditorPanel,
    leaf_artifacts_exist,
    user_may_edit_layout,
)
from ..layout_editor import manual_layout_status
from ..layout_editor.leaves import discover_missing_leaves
from .rules_panel import PlacementRulesPanel
from .mailer import send_reset_email, send_verification_email
from ..parts_library import Tier
from ..parts_library import jlcparts, lcsc_retail
from .parts_catalog import (
    _content_hash_key,
    catalog,
    footprint_svg,
    get_part,
    kicad_cli_available,
    lcsc_url,
    symbol_svgs,
    tier_label,
    usage_markdown,
)
from .samples import SAMPLES_DIR, available_samples, featured_sample
from .session import (
    derive_stage_statuses,
    downstream_stages,
    read_state,
    remaining_stages,
    run_build_recovery,
    run_session,
)
from .spend_guard import SpendGuard
from kicraft import __version__ as KICRAFT_VERSION
from kicraft.build_outcome import REVIEW_REQUIRED_RC, review_archive_notice
from kicraft.build_slots import ACQUIRED_MARKER, slot_count
from kicraft.design.advisories import advisory_code
from kicraft.fsutil import atomic_write_text

from . import activity as _activity
from . import billing, notify
from .build_worker import JOB_KIND_COMMANDS, _kill_build, job_command
from .stage_driver import DESIGN_STAGES
from .stagetabs import (
    StageTabs,
    _build_substage,
    _render_section,
    demo_events,
    issues_section,
)
from . import stage_diagram
from .storage import (
    _discover_generated_dir,
    _gc_workspaces,
    _kicraft_dir,
    _new_workspace,
    _persisted_generated_dir,
    _read_project_stem,
    _state_path,
)
from .pricing import (  # pure BOM-pricing helpers; fetch/cache stay below
    _LCSC_CODE_RE,
    _fmt_price,
    _fmt_stock,
    _fmt_total,
    _pick_price,
    _price_key,
    _resolve_part,  # noqa: F401  re-exported for tests / back-compat
    _vendor_cell,
)
from . import render_serving  # importing registers the /project/<token>/... + /part-preview routes
from .render_serving import (
    _project_secret,  # noqa: F401  re-exported for tests
    _register_project_dir,
    _resolve_project_token,  # noqa: F401  re-exported for tests (security/test_capability_token)
    serve_project_file,  # noqa: F401  called directly by tests
    serve_project_render,  # noqa: F401  called directly by tests
)

# Self-host the KiCanvas ES module bundle so the browser fetches it same-origin.
app.add_static_files("/static", str(KICANVAS_ASSET.parent))

# Shared manual-layout canvas controller (kicraft.layout_editor); the editor
# bootstrap loads it from this mount on first use.
from kicraft.layout_editor.canvas import (  # noqa: E402
    DEFAULT_ASSET_MOUNT as _LAYOUT_ASSET_MOUNT,
    STATIC_DIR as _LAYOUT_STATIC_DIR,
)

app.add_static_files(_LAYOUT_ASSET_MOUNT, str(_LAYOUT_STATIC_DIR))

# Prebuilt sample projects (preview renders + raw KiCad files) for the public
# landing showcase and the logged-in explorer. Public on purpose: these are
# curated, finished demos, so serving them costs nothing and needs no auth.
# Source deployments include the demos; the installed client wheel does not.
if SAMPLES_DIR.is_dir():
    app.add_static_files("/samples", str(SAMPLES_DIR))

# Global visual theme: palette + fonts + depth, injected once into every page's
# head (shared). The single source of truth for the app's look lives in
# kicraft.server.theme; import color constants from there instead of hex.
from . import theme as _theme  # noqa: E402

_theme.install()

# Sizing for the in-tab KiCanvas on the build stages (the schematic on Synthesize
# and the routed board on Place/Route). The build tabs give the artifact the full
# width and nearly the viewport height (stagetabs puts Thinking/Activity below
# it), so the view should fill almost the whole screen; the offset leaves room
# for the header, tab row, and the labels + sheet selector above the view, and
# the floor keeps it usable on short screens. One constant so the two views
# never drift apart.
_BUILD_VIEW_STYLE = "height:calc(100vh - 250px);min-height:540px"
# How much of an OBSERVED build log (a build this page does not drive and which
# recorded no start offset) is tailed on attach: enough for the current phase,
# bounded so a huge legacy log cannot flood the pane in one tick.
_OBSERVED_LOG_TAIL_BYTES = 20000

# Shown in the reset email; derived from the token TTL so the two never drift.
_RESET_TTL_MINUTES = _RESET_TTL_SECONDS // 60
# Shown in the verification email; derived from the token TTL so the two never drift.
_VERIFY_TTL_HOURS = _VERIFY_TTL_SECONDS // 3600


_STORE: AccountStore | None = None


def _store() -> AccountStore:
    """The shared accounts store, built once per process from settings."""
    global _STORE
    if _STORE is None:
        s = Settings.from_env()
        _STORE = AccountStore(s.users_db_path, s.projects_dir)
    return _STORE


# Build jobs currently driven by a live thread of THIS process; the orphan
# reaper leaves these alone. set add/discard are atomic under the GIL.
_ACTIVE_JOBS: set[int] = set()

# Serialize attempt start with orphan recovery's workspace side effects.
# SQLite generation guards remain authoritative across processes.
_ATTEMPT_LOCK = threading.RLock()


def _begin_project_attempt(state: dict) -> None:
    pid = state.get("project_id")
    if pid:
        with _ATTEMPT_LOCK:
            state["attempt_generation"] = _store().begin_project_attempt(pid)


def _drain_build_log(path: Path, offset: int, remainder: str, progress, *,
                     job_id: int | None = None) -> tuple[int, str]:
    """Incrementally stream a worker-written build log into the event feed.
    Returns the new (byte offset, partial-line remainder)."""
    try:
        with path.open("rb") as f:
            f.seek(offset)
            chunk = f.read()
    except OSError:  # not created yet (job still queued) or transiently unreadable
        return offset, remainder
    if not chunk:
        return offset, remainder
    lines = (remainder + chunk.decode("utf-8", "replace")).split("\n")
    for line in lines[:-1]:
        event: dict = {"kind": "build_log", "text": line.rstrip()[:500]}
        if job_id is not None:
            event["job_id"] = job_id
        progress(event)
    return offset + len(chunk), lines[-1]


def _iso_age_s(iso: str) -> float:
    try:
        return (dt.datetime.now(dt.timezone.utc)
                - dt.datetime.fromisoformat(iso)).total_seconds()
    except (ValueError, TypeError):
        return 0.0


def _attempt_elapsed_s(activity: dict, *, now: dt.datetime | None = None) -> float:
    """A stopped attempt's duration must not grow while its saved page is open."""
    try:
        started = dt.datetime.fromisoformat(activity["started_at"])
        ended = activity.get("finished_at")
        if not ended and activity.get("phase_status") in (
            "complete", "review_required", "failed", "interrupted", "awaiting_input",
        ):
            ended = activity.get("last_event_at")
        stop = dt.datetime.fromisoformat(ended) if ended else (
            now if now is not None else dt.datetime.now(dt.timezone.utc)
        )
        return max(0.0, (stop - started).total_seconds())
    except (KeyError, ValueError, TypeError):
        return 0.0


def _finalize_orphan(job) -> None:
    with _ATTEMPT_LOCK:
        _finalize_orphan_locked(job)


def _finalize_orphan_locked(job) -> None:
    """Finalize a project whose driving web thread died (a restart): persist
    whatever the build produced, close the project row, and email the owner.
    The LLM-stage transcript is gone with the old process; the artifacts and the
    outcome are what the user actually needs back.

    Identity is recovered on FAILURE as well as success: a stem committed before
    the crash is still this project's name, and dropping it is what left a
    finished-but-failed run showing "(building...)" on every surface."""
    store = _store()
    p = store.get_project(job.project_id)
    if (p is None or p.status != "running"
            or job.attempt_generation is None
            or p.attempt_generation != job.attempt_generation
            or not any(candidate.id == job.id for candidate in store.list_unfinalized_builds())):
        return
    live = _LIVE_RUNS.get(job.project_id)
    if (live is not None and live.get("running")
            and live.get("attempt_generation") == job.attempt_generation):
        # A driver can release its finished job before enqueueing a recovery
        # build. Reaping that job would close the active project between jobs.
        return
    ws = Path(job.workspace) if job.workspace else None
    if ws is not None and not ws.is_dir():
        ws = None
    root = ws if ws is not None else _project_root_for(p, p.id)
    native_ok = job.status == "done" and job.rc == 0
    st: dict = {"project_id": job.project_id, "user_id": job.user_id,
                "brief": p.brief or "", "events": [], "status": None,
                "ok": False, "stem": p.project_stem,
                "spend": _project_spend_usd(job.project_id), "notify_force": True,
                "dir_path": str(root) if root is not None else None,
                "attempt_generation": job.attempt_generation,
                "orphan_job_id": job.id}
    if ws is not None:
        st["stem"] = _read_project_stem(ws) or p.project_stem
        pd = _current_attempt_project_dir(ws, job.attempt_generation, job.kind)
        if job.status in ("done", "failed"):
            from kicraft.layout_history_export import recover_terminated_capture
            recover_terminated_capture(pd, generation=job.attempt_generation, build_rc=job.rc)
        if job.status == "done" and job.rc == REVIEW_REQUIRED_RC:
            _adopt_review_outcome(st, ws, pd)
        elif native_ok:
            try:
                st["zip"] = _zip_generated(
                    ws, pd, require_board=True, generation=job.attempt_generation, kind=job.kind,
                )
            except Exception as exc:
                # Packaging runs after the native worker exited. A corrupt receipt
                # or I/O failure must close this attempt, not leave it finalizing.
                print(f"[release-package] orphan project {job.project_id}: {type(exc).__name__}",
                      flush=True)
            st["ok"] = bool(st.get("zip"))
        else:
            _adopt_native_refusal(st, ws, job.rc)
    if st["ok"] or st.get("status") == "review_required":
        message = "The build finished after the web process restarted."
    elif native_ok:
        st["failure_kind"] = "release_package_unavailable"
        message = _RELEASE_PACKAGE_UNAVAILABLE
    elif st.get("failure_kind") == "draft_evidence_unavailable":
        message = _DRAFT_EVIDENCE_UNAVAILABLE
    else:
        st.setdefault("failure_kind", "orphaned_build")
        message = st.get("electrical_message") or (
            "The build was interrupted when the web process restarted.")
    _record_reconciliation(
        st, status=st.get("status") or ("ok" if st["ok"] else "failed"), message=message)
    _persist_project(st)


# A live run appends to its journal (`provenance.jsonl`) continuously, so a
# workspace untouched for this long is proof its worker is gone. The widest quiet
# gap observed on a healthy run is under two minutes (a stage retrying between
# state writes), so this leaves real headroom on top of the 120 s query floor.
_ORPHAN_ACTIVITY_GRACE_S = 300.0


def _workspace_is_producing(root: Path | None, grace_s: float) -> bool:
    """Whether a project's workspace has been written to within `grace_s`.

    The in-process registry is the primary liveness signal, but it is not the
    only one a reaper may rely on: a run that is still producing rewrites its
    journal/state continuously, so a workspace that went quiet is the durable
    proof that its worker is gone. Reaping on the registry alone risks ending a
    healthy run's row while its stages are still running."""
    if root is None:
        return False
    cutoff = time.time() - grace_s
    for candidate in (
        root / "events.jsonl",
        root / "provenance.jsonl",
        root / ".kicraft" / "state.json",
        root / ".kicraft" / "build.log",
        root / ".kicraft" / "bom_prices.json",
    ):
        try:
            if candidate.stat().st_mtime >= cutoff:
                return True
        except OSError:
            continue
    return False


def _build_target(state: dict, ws: Path) -> Path | None:
    """The ``generated/<stem>`` directory a build should populate for an open
    design, or None when the workspace has no committed design to build.

    A design that committed its stages but never produced a board has no
    ``generated/`` directory yet -- the BUILD creates it. Requiring one first
    made "Rebuild board" a dead end for exactly the design that needed a first
    build, and it is the state every legacy-owned design lands in (this tree
    manufactures legacy designs from their committed state)."""
    if state.get("project_dir"):
        return Path(state["project_dir"])
    stem = _read_project_stem(ws)
    return (ws / "generated" / stem) if stem else None


def _reconcile_orphan_projects() -> None:
    with _ATTEMPT_LOCK:
        _reconcile_orphan_projects_locked()


def _reconcile_orphan_projects_locked() -> None:
    """Close runs lost to a web restart BEFORE they reached the build queue.

    A run is an in-process thread tracked in _LIVE_RUNS; the project row's
    terminal outcome is written only by that thread. If the process dies during
    the LLM schematic stages the row is stranded at 'running' forever -- the
    build-job reaper above never sees it (no build_jobs row was ever enqueued),
    it renders as a phantom 'interrupted' with no way back, and it keeps burning
    a quota slot. Mark such rows 'interrupted' (durable, frees the slot),
    preserving whatever identity the workspace committed (stem, dir, pipeline) so
    the row keeps its name and a rebuilt/continued run has somewhere to go. The
    _LIVE_RUNS guard protects a healthy run live in THIS process; the query's
    NOT IN build_jobs filter leaves every build-stage orphan to _finalize_orphan,
    which can still recover artifacts. No email: an infra restart is not a design
    failure, and the row + its action button are enough."""
    store = _store()
    for p in store.list_orphaned_running_projects():
        if p.id in _LIVE_RUNS:  # live in this process -> not an orphan
            continue
        root = _project_root_for(p, p.id)
        if _workspace_is_producing(root, _ORPHAN_ACTIVITY_GRACE_S):
            continue  # still writing: its worker is alive, whatever the registry says
        stem = (_project_signals(root)["stem"] if root is not None else None) \
            or p.project_stem
        dir_path = str(root) if root is not None else p.dir_path
        state: dict = {"project_id": p.id, "user_id": p.user_id,
                       "brief": p.brief or "", "events": [], "dir_path": dir_path,
                       "stem": stem}
        # Conditional: the run's own worker may have written its real outcome
        # between the query above and this write. A janitor must never overwrite
        # a terminal result with its own guess.
        landed = store.finish_project_if_running(
            p.id, "interrupted", cost_usd=_project_spend_usd(p.id), stem=stem,
            dir_path=dir_path, expected_attempt_generation=p.attempt_generation,
            require_no_attempt_job=True)
        if not landed:
            continue
        # Only journal the reconciliation for a row this sweep actually closed:
        # an event describing a write that did not land would be a phantom cause.
        _record_reconciliation(
            state, status="interrupted",
            message="The run was interrupted before it reached the board build.")
        print(f"[reap] project {p.id} marked interrupted: no live run in this "
              f"process and its workspace is idle", flush=True)


def _orphan_reaper() -> None:
    """Background janitor for the build queue (started once in main()):
    - requeue jobs whose claimant process died mid-build;
    - finalize finished jobs nobody is tailing (their web thread predates the
      last restart), so users get their board + email instead of a project stuck
      'running' forever;
    - fail queued jobs that have neither a driving thread nor a live worker
      (nothing will ever pick them up);
    - close runs lost to a restart before any build was enqueued (no build_jobs
      row to key on), so an LLM-stage death stops masquerading as 'running';
    - hourly, garbage-collect aged-out run workspaces (restarts are no longer
      the only reclaim point precisely because builds now survive them)."""
    ticks = 0
    while True:
        try:
            ticks += 1
            if ticks % 120 == 0:  # ~hourly at the 30s cadence
                _gc_workspaces()
            store = _store()
            store.requeue_stale_builds()
            worker_up = store.build_worker_alive()
            for job in store.list_unfinalized_builds():
                if job.id in _ACTIVE_JOBS or job.project_id is None:
                    continue
                if job.status in ("done", "failed"):
                    _finalize_orphan(job)
                elif (job.status == "queued" and not worker_up
                        and _iso_age_s(job.created_at) > 120):
                    # expect='queued': if a worker claimed it in the meantime,
                    # this no-ops instead of failing a now-running build.
                    if store.finish_build(job.id, rc=None, status="failed",
                                          expect="queued"):
                        _finalize_orphan(store.get_build_job(job.id))
            # Runs lost before they ever enqueued a build (LLM-stage death) have
            # no build_jobs row above to trigger finalization -- close them here.
            _reconcile_orphan_projects()
        except Exception:  # the janitor must survive any single bad row
            pass
        time.sleep(30)


def _project_spend_usd(project_id) -> float | None:
    """This project's true spend: the sum of its own ledger-recorded model calls
    (each tagged run_id='p<id>-...'), across however many runs it took. Replaces the
    old `spent_total_usd`, which was the site-wide running total -- so every project
    used to record the whole site's cumulative spend, not its own cost. Returns None
    if the ledger can't be read."""
    if project_id is None:
        return None
    try:
        return SpendGuard(Settings.from_env()).spent_for_project(project_id)
    except Exception:  # never let a billing read-back crash the run worker
        return None


def _signup_code() -> str:
    """The LEGACY env-var invite code (KICRAFT_SIGNUP_CODE, older boxes used
    KICRAFT_ACCESS_PASSWORD), read live (env loads in main(), so reading it at
    import time would capture an empty string). Still honored at signup as a
    plain free-tier code so links already handed out keep working, but new
    codes -- including ones that grant a paid tier for N days -- are minted in
    the DB from /admin/invites."""
    return (os.environ.get("KICRAFT_SIGNUP_CODE")
            or os.environ.get("KICRAFT_ACCESS_PASSWORD", "")).strip()


def _client_ip(request) -> str:
    """Client address from the ASGI server's trusted-proxy processing.

    Never read X-Forwarded-For here: a direct caller can forge it. Uvicorn
    rewrites the ASGI peer only for its configured trusted proxies.
    """
    if request is None:
        return ""
    peer = getattr(request, "client", None)
    return peer.host if peer else ""


def _current_user():
    """The logged-in User for this page session, or None. Must be called inside a
    page/connection context (it reads app.storage.user)."""
    uid = app.storage.user.get("user_id")
    if not uid:
        return None
    user = _store().get_user(int(uid))
    if user is None:
        return None
    # Session invalidation: a password reset bumps the user's session_epoch, so a
    # session that logged in before the reset (an attacker's included) no longer
    # matches and is treated as logged out. Sessions predating this feature have no
    # stored epoch; the default 0 matches a never-reset account, so they persist.
    if app.storage.user.get("session_epoch", 0) != user.session_epoch:
        for k in ("user_id", "email", "session_epoch"):
            app.storage.user.pop(k, None)
        return None
    notify.mark_active(user.id)  # liveness for walk-away email suppression
    return user


def _require_admin():
    """Gate an admin-only page. Returns (user, None) for staff, or (None, response)
    for the page to return immediately. An authed non-admin is bounced to / rather
    than shown a 403/404 -- the /admin routes are only ever advertised to staff (the
    header link is is_admin-gated), so we don't confirm the route exists to anyone
    else. Mutating handlers re-check is_admin() on their own (defense in depth)."""
    user = _current_user()
    if user is None:
        return None, RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return None, RedirectResponse("/consent")
    if not is_admin(user):
        return None, RedirectResponse("/")
    return user, None


_LEGAL_DOCS = {"terms-of-service": "Terms of Service", "privacy-policy": "Privacy Policy"}


def _legal_markdown(name: str) -> str:
    """Load a legal document's markdown from the configured docs dir (public)."""
    if name not in _LEGAL_DOCS:
        return "# Not found"
    try:
        return (default_legal_dir() / f"{name}.md").read_text(encoding="utf-8")
    except OSError:
        return (f"# {_LEGAL_DOCS[name]} unavailable\n\nThis document could not be "
                "loaded. Please contact support.")


@app.post("/billing/webhook")
async def stripe_webhook(request: Request):
    """Stripe webhook: the authoritative sync path for paid tiers.

    Raw Starlette endpoint (signature verification needs the exact body bytes).
    Verify the signature, skip completed events, then sync from re-fetched
    subscription state. Mark completion only after the handler succeeds so a
    crash during processing cannot suppress Stripe's retry.
    """
    settings = Settings.from_env()
    if not settings.billing_enabled:
        return PlainTextResponse("billing not configured", status_code=503)
    payload = await request.body()
    sig = request.headers.get("stripe-signature", "")
    try:
        event = billing.verify_event(settings, payload, sig)
    except ValueError:
        return PlainTextResponse("bad signature", status_code=400)

    store = _store()
    event_id = str(event.get("id") or "")
    event_type = str(event.get("type") or "")
    if not event_id:
        return PlainTextResponse("no event id", status_code=400)
    if store.billing_event_processed(event_id):
        return PlainTextResponse("duplicate", status_code=200)
    try:
        outcome = await asyncio.to_thread(
            billing.handle_event, store, settings, event,
            billing.gateway(settings))
        store.record_billing_event(event_id, event_type)
    except Exception as e:
        print(f"[billing] {event_type} {event_id} failed: {e}", flush=True)
        return PlainTextResponse("handler error", status_code=500)
    print(f"[billing] {event_type} {event_id}: {outcome}", flush=True)
    return PlainTextResponse("ok", status_code=200)


def _current_attempt_project_dir(ws: Path, generation: int, kind: str) -> Path | None:
    """Resolve the artifact pointer only if it belongs to this build attempt."""
    project_dir = _discover_generated_dir(ws)
    if project_dir is None:
        return None
    stem = _read_project_stem(ws)
    if not stem or project_dir.name != stem:
        return None
    ws = ws.resolve()
    actual = project_dir.resolve()
    if not actual.is_relative_to(ws / "generated") or project_dir.absolute() != actual:
        return None
    if kind == "manual_route":
        # Manual routing deliberately reuses the synthesized directory. Its
        # publication, unlike the preview, must have this generation's receipt.
        return actual
    expected = ws / "generated" / f"attempt-{generation}" / stem
    return actual if actual == expected else None


def _zip_generated(
    ws: Path, project_dir: Path | None, *, require_board: bool = False,
    generation: int | None = None, kind: str = "build",
) -> str | None:
    """Serialize publication by workspace, across both web threads and processes."""
    if project_dir is None or not project_dir.is_dir():
        return None
    metadata = _kicraft_dir(ws)
    metadata.mkdir(exist_ok=True)
    # Lock a stable inode, not the ZIP we're about to replace.
    with (metadata / "release-package.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = _json_dict(ws / "kicraft_project.receipt.json").get("attempt_generation")
        if type(previous) is int and (generation is None or previous > generation):
            return None
        if generation is not None and project_dir.resolve() != _current_attempt_project_dir(ws, generation, kind):
            return None
        return _publish_release_package(
            ws, project_dir, require_board=require_board, generation=generation, kind=kind,
        )


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _release_stream_sha256(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _release_file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return _release_stream_sha256(stream)


def _plan_binding(state: dict) -> str | None:
    if (plan := state.get("electrical_plan")) is not None:
        from .electrical_session import digest

        return digest(plan)
    return None


def _release_attempt_evidence(
    ws: Path, board: Path, generation: int, kind: str, *,
    board_hash: str, promoted: dict, verification: dict, fab_archive: Path, fab_hash: str,
) -> bool:
    state = _read_state_json(ws)
    artifacts = state.get("artifacts") or {}
    if (not isinstance(artifacts, dict)
            or artifacts.get("status") != "ok"
            or any(q.get("material") or q.get("blocking") for q in state.get("open_questions") or ()
                   if isinstance(q, dict) and not q.get("answer"))
            or type(verification.get("attempt_generation")) is not int
            or verification["attempt_generation"] != generation
            or verification.get("physical_ok") is not True
            or verification.get("fab_acceptable") is not True
            or verification.get("fab_archive") != fab_archive.name
            or verification.get("fab_archive_sha256") != fab_hash
            or verification.get("board_sha256") != board_hash
            or verification.get("electrical_plan_sha256") != _plan_binding(state)
            or promoted.get("fresh") is not True or promoted.get("source_kind") != "routed"
            or not verification.get("run_id") or verification["run_id"] != promoted.get("run_id")
            or verification.get("run_started_at") is None
            or verification["run_started_at"] != promoted.get("run_started_at")
            or _current_attempt_project_dir(ws, generation, kind) != board.parent.resolve()):
        return False

    def local(value) -> Path | None:
        if not isinstance(value, str) or not value:
            return None
        candidate = Path(value)
        return (ws / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    return (local(artifacts.get("routed_pcb")) == board.resolve()
            and local(artifacts.get("fab_zip")) == fab_archive.resolve())


def _publish_release_package(
    ws: Path, project_dir: Path, *, require_board: bool = False,
    generation: int | None = None, kind: str = "build",
) -> str | None:
    """Bind release inputs to the promoted PCB before replacing the download."""
    stem = _read_project_stem(ws)
    provenance = sorted(project_dir.glob("*.provenance.json"))
    promoted = []
    proven_hashes: dict[Path, str] = {}
    for path in provenance:
        data = path.read_bytes()
        record = json.loads(data)
        candidate = project_dir / Path(record.get("promoted_pcb") or "").name
        if candidate.suffix == ".kicad_pcb" and _regular_file(candidate):
            promoted.append((candidate, path, record))
            proven_hashes[path] = hashlib.sha256(data).hexdigest()
    if len(promoted) > 1:
        raise ValueError("Multiple promoted PCBs in release directory")
    board = promoted[0][0] if promoted else (
        project_dir / f"{stem}.kicad_pcb" if stem else None
    )
    if board is not None and not _regular_file(board):
        board = None
    if board is None:
        if require_board:
            return None
        if any(project_dir.glob("*.kicad_pcb")):
            raise ValueError("Cannot identify promoted PCB from provenance or project state")
    board_hash = _release_file_digest(board) if board else None
    selected: set[Path] = set()
    if board:
        selected.add(board)
        proven_hashes[board] = board_hash
        stem = board.stem
        if promoted:
            selected.add(promoted[0][1])
        project = project_dir / f"{stem}.kicad_pro"
        if not project.is_file():
            raise ValueError("Promoted PCB has no matching KiCad project")
        selected.add(project)
    selected.update(p for p in project_dir.glob("*.kicad_sch")
                    if not p.stem.endswith("_best") and not p.name.startswith(("~", "#", "_autosave")))
    for name in ("sym-lib-table", "fp-lib-table"):
        path = project_dir / name
        if path.is_file():
            selected.add(path)
    for directory in ("3dmodels", "symbols", "footprints"):
        root = project_dir / directory
        if root.is_dir():
            selected.update(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    for pattern in ("*.kicad_sym", "*.pretty"):
        for path in project_dir.glob(pattern):
            if path.is_file():
                selected.add(path)
            elif path.is_dir():
                selected.update(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())

    receipts = sorted(project_dir.glob("*_fab_*.receipt.json"))
    expected_archive = None
    if generation is not None:
        artifacts = _read_state_json(ws).get("artifacts") or {}
        expected_archive = Path(artifacts.get("fab_zip") or "").name
    matching = []
    for path in receipts:
        data = path.read_bytes()
        receipt = json.loads(data)
        if (receipt.get("board_sha256") == board_hash
                and receipt.get("board") == (board.name if board else None)
                and (expected_archive is None or receipt.get("archive") == expected_archive)):
            matching.append((path, receipt))
            proven_hashes[path] = hashlib.sha256(data).hexdigest()
    if board and not matching:
        raise ValueError("Fabrication receipt missing or does not match promoted PCB hash")
    if matching:
        receipt_path, receipt = matching[-1]
        if "operating_interfaces.txt" not in receipt.get("files", {}):
            raise ValueError("Release requires a hash-bound operating/interface sheet")
        archive_name = receipt.get("archive", "")
        if Path(archive_name).name != archive_name:
            raise ValueError("Invalid fabrication archive path")
        archive = project_dir / archive_name
        if not _regular_file(archive) or _release_file_digest(archive) != receipt.get("archive_sha256"):
            raise ValueError("Fabrication archive hash mismatch")
        proven_hashes[archive] = receipt["archive_sha256"]
        selected.update((receipt_path, archive))
        for name, digest in receipt.get("files", {}).items():
            if Path(name).name != name:
                raise ValueError("Invalid fabrication file path")
            path = project_dir / "fab" / name
            if not _regular_file(path) or _release_file_digest(path) != digest:
                raise ValueError(f"Fabrication file hash mismatch: {name}")
            proven_hashes[path] = digest
            selected.add(path)
    release_identity = {}
    if board:
        for suffix, label in (
            (".usb-routing.receipt.json", "USB physical"),
            (".silk.receipt.json", "Silkscreen"),
            (".escape-cleanup.receipt.json", "Escape cleanup"),
            (".dangling.receipt.json", "Dangling copper"),
            (".verification.receipt.json", "Verification"),
        ):
            path = board.with_suffix(suffix)
            if not path.is_file() and label != "USB physical":
                raise ValueError(f"{label} receipt is required for release")
            if path.is_file():
                data = path.read_bytes()
                record = json.loads(data)
                if record.get("board_sha256") != board_hash:
                    raise ValueError(f"{label} receipt does not match promoted PCB hash")
                accepted = (record.get("fab_acceptable") is True if label == "Verification"
                            else record.get("ok") is True)
                if not accepted or (label == "Verification" and record.get("physical_ok") is False):
                    raise ValueError(f"{label} receipt records an incomplete delivery")
                if label == "Verification":
                    verification = record
                proven_hashes[path] = hashlib.sha256(data).hexdigest()
                selected.add(path)
        if generation is not None:
            if not promoted or not _release_attempt_evidence(
                ws, board, generation, kind, board_hash=board_hash, promoted=promoted[0][2],
                verification=verification, fab_archive=archive, fab_hash=receipt["archive_sha256"],
            ):
                raise ValueError("Fabrication verification does not belong to this attempt")
            plan = _read_state_json(ws).get("electrical_plan") or {}
            if plan.get("schema_version") == 2:
                from kicraft.design.synthesize import verify_emitted_projection

                sheets = verify_emitted_projection(
                    project_dir, stem, verification["electrical_plan_sha256"],
                )
                selected = {path for path in selected if path.suffix != ".kicad_sch"}
                for name, digest in sheets.items():
                    path = project_dir / name
                    selected.add(path)
                    proven_hashes[path] = digest
            release_identity = {
                "attempt_generation": generation,
                "kind": kind,
                "project_dir": project_dir.resolve().relative_to(ws.resolve()).as_posix(),
                "run_id": verification["run_id"],
                "electrical_plan_sha256": verification.get("electrical_plan_sha256"),
                "fab_archive": archive.name,
                "fab_archive_sha256": receipt["archive_sha256"],
            }
    if (project_dir / "layout-history.json").is_file():
        from kicraft.layout_history_export import published_capture
        publication = published_capture(project_dir)
        history = publication[0] if publication else {}
        expected_generation = generation
        if expected_generation is None:
            attempt = project_dir.parent.name.removeprefix("attempt-")
            expected_generation = int(attempt) if attempt.isdecimal() else None
        if (publication and history.get("final_board_sha256") == board_hash
                and history.get("final_board_path") == (board.name if board else None)
                and (expected_generation is None or history.get("generation") == expected_generation)):
            selected.update((publication[1], publication[1].parent / "manifest.json"))
        else:
            print("[layout-history] omitted stale, unavailable or hash-mismatched history from release", flush=True)
    if any(not _regular_file(p) for p in selected if p in proven_hashes):
        raise ValueError("A required release file is no longer regular")
    selected = {p for p in selected if p.is_file() and not p.is_symlink()}
    manifest = {
        "schema_version": 2 if release_identity else 1,
        "board": board.name if board else None,
        "board_sha256": board_hash,
        **release_identity,
        "files": {p.relative_to(project_dir).as_posix(): proven_hashes.get(p) or _release_file_digest(p)
                  for p in sorted(selected)},
    }
    out = ws / "kicraft_project.zip"
    receipt_path = out.with_suffix(".receipt.json")
    archive_root = Path(project_dir.name)
    with tempfile.TemporaryDirectory(prefix=".release-package-", dir=ws) as staging:
        staged_zip = Path(staging) / out.name
        staged_receipt = staged_zip.with_suffix(".receipt.json")
        with zipfile.ZipFile(staged_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in manifest["files"]:
                zf.write(project_dir / name, str(archive_root / name))
            if board:
                zf.writestr(str(archive_root / "release_manifest.json"),
                            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with zipfile.ZipFile(staged_zip) as zf:
            for name, digest in manifest["files"].items():
                with zf.open(str(archive_root / name)) as member:
                    if _release_stream_sha256(member) != digest:
                        raise ValueError(f"Release file changed during packaging: {name}")
        if board:
            if (board not in selected or not _regular_file(board)
                    or _release_file_digest(board) != board_hash):
                raise ValueError("Promoted PCB changed during release packaging")
            if release_identity and not _release_attempt_evidence(
                ws, board, generation, kind, board_hash=board_hash,
                promoted=promoted[0][2], verification=verification, fab_archive=archive,
                fab_hash=receipt["archive_sha256"],
            ):
                raise ValueError("Fabrication authority changed during release packaging")
            receipt = {
                "schema_version": manifest["schema_version"], "board": board.name,
                "board_sha256": board_hash, "archive": out.name,
                "archive_sha256": _release_file_digest(staged_zip), **release_identity,
            }
            staged_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")

        # Commit the ZIP last, preserving the old archive even if the receipt
        # cannot be installed. Restore the previous receipt if the ZIP fails.
        previous_receipt = Path(staging) / "previous-receipt"
        try:
            os.link(receipt_path, previous_receipt, follow_symlinks=False)
        except FileNotFoundError:
            had_receipt = False
        else:
            had_receipt = True
        if board:
            staged_receipt.replace(receipt_path)
        else:
            receipt_path.unlink(missing_ok=True)
        try:
            staged_zip.replace(out)
        except OSError:
            if had_receipt:
                previous_receipt.replace(receipt_path)
            else:
                receipt_path.unlink(missing_ok=True)
            raise
    return str(out)


def _erc_offenders(ws: Path) -> list[str]:
    """The §9.12 ERC error descriptions from the build's synthesis_check.json, or
    [] if ERC was not the failing check (so recovery only fires for real ERC
    errors, not other synth failures). check_erc stores up to 20 offenders."""
    try:
        sc = json.loads((_kicraft_dir(ws) / "synthesis_check.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    for c in sc.get("checks") or []:
        if "ERC" in str(c.get("name", "")) and not c.get("ok"):
            return [str(o) for o in (c.get("offenders") or [])]
    return []


# Single source of truth lives in kicraft.server.session (shared with the
# self-eval driver, WS6); kept re-exported here for back-compat callers/tests.


def _synth_check_failures(ws: Path | None) -> list[str]:
    """Legacy synthesis-check lines from the workspace root, not an artifact dir."""
    return _legacy_synth_failures(_json_dict(ws / _SYNTH_CHECK_REL)) if ws else []


def _legacy_synth_failures(summary: dict) -> list[str]:
    # Typed rows have no attempt identity on disk. Their currentness is proved
    # in the build callback and journaled with the classified cause.
    out: list[str] = []
    for c in summary.get("checks") or []:
        if not isinstance(c, dict) or c.get("ok") or _activity.is_usb_diagnostic(c.get("diagnostic")):
            continue
        name = str(c.get("name", "check"))
        offenders = [str(o) for o in (c.get("offenders") or [])]
        if offenders:
            out.extend(f"{name}: {o}" for o in offenders)
        else:
            out.append(f"{name}: {c.get('message', 'failed')}")
    return out


def _schematic_sources(project_dir: Path, stem: str, token: str) -> list[tuple[str, str]]:
    """(url, filename) for the root schematic + every leaf sheet, root sheet first."""
    schs = list(project_dir.glob("*.kicad_sch"))
    root = f"{stem}.kicad_sch"
    schs.sort(key=lambda p: (p.name != root, p.name))
    return [(f"/project/{token}/{p.name}", p.name) for p in schs]


def _read_run_status(project_dir: Path) -> dict:
    """Place/route progress written by autoexperiment; {} if absent or mid-write."""
    try:
        data = json.loads(
            (project_dir / ".experiments" / "run_status.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _artifact_mtime_ns(path: Path) -> int | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns if stat.S_ISREG(info.st_mode) else None


def _latest_render(renders: Path, kind: str) -> tuple[Path, int] | None:
    """Newest stable or per-round render, with its cache version."""
    direct = renders / f"{kind}.png"
    version = _artifact_mtime_ns(direct)
    latest = (direct, version) if version is not None else None
    for path in renders.glob(f"round_*_{kind}.png"):
        version = _artifact_mtime_ns(path)
        if version is not None and (latest is None or version > latest[1]):
            latest = (path, version)
    return latest


def _leaf_meta(leaf_dir: Path) -> tuple[str | None, int | None, int | None]:
    """(sheet_name, trace_count, via_count) from a leaf's metadata.json, or Nones
    if it is absent or mid-write (metadata is finalized only when the leaf solves)."""
    try:
        m = json.loads((leaf_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None, None
    return (m.get("sheet_name"),
            m.get("internal_trace_count"),
            m.get("internal_via_count"))


def _leaf_layout_progress(project_dir: Path, token: str) -> list[dict]:
    """Per-leaf placement/route progress for the Place/Route gallery.

    The layout engine solves each leaf (placement, then routing) and writes
    preview PNGs under `.experiments/subcircuits/<uuid>/renders/`. We surface the
    *placement* preview (produced before routing) so the build shows progress
    early, upgrading to the routed preview once it exists. Best-effort: dirs
    without a render yet are skipped. URLs carry `?v=<mtime>` so an overwritten
    render is re-fetched."""
    sub = project_dir / ".experiments" / "subcircuits"
    if not sub.is_dir():
        return []
    out: list[dict] = []
    for leaf_dir in sorted(sub.iterdir()):
        renders = leaf_dir / "renders"
        if not renders.is_dir():
            continue
        routed = _latest_render(renders, "routed_front_all")
        render = routed or _latest_render(renders, "pre_route_front_all")
        if render is None:
            continue
        img, version = render
        sheet_name, traces, vias = _leaf_meta(leaf_dir)
        rel = img.relative_to(project_dir).as_posix()
        out.append({
            "sheet_name": sheet_name or leaf_dir.name.split("__")[0][:8],
            "status": "Routed" if routed else "Placed",
            "url": f"/project/{token}/render/{rel}?v={version}",
            "traces": traces,
            "vias": vias,
        })
    out.sort(key=lambda d: d["sheet_name"])
    return out


def _live_board_urls(
    run_status: dict, project_dir: Path, token: str,
) -> tuple[tuple[str, str] | None, tuple[str, str] | None]:
    """Versioned (URL, name) sources for the live leaf and parent board panes."""
    h = run_status.get("hierarchy") or {}
    previews = run_status.get("preview_paths") or h.get("preview_paths") or {}
    project_root = project_dir.resolve()

    def source(board: str | Path) -> tuple[int, tuple[str, str]] | None:
        try:
            path = Path(board).resolve()
        except OSError:
            return None
        try:
            rel = path.relative_to(project_root).as_posix()
        except ValueError:
            return None
        version = _artifact_mtime_ns(path)
        if version is not None:
            return version, (f"/project/{token}/board/{rel}?m={version}", path.name)
        return None

    def hinted(*keys: str) -> tuple[int, tuple[str, str]] | None:
        for key in keys:
            if (path := previews.get(key)) and (board := source(path)):
                return board
        return None

    leaf = hinted("leaf_round_routed_board", "leaf_round_pre_route_board")
    leaf_phase = (h.get("current_stage") in {"leaves", "solve_leafs"}
                  or run_status.get("phase") == "leaf")
    if leaf_phase:
        # Round snapshots are advertised after the solver reports back. Show
        # canonical outputs during a quiet solve, but not from an older run.
        started_at = run_status.get("timestamp_epoch_s", 0) - run_status.get("elapsed_s", 0)
        floor_ns = int(started_at * 1_000_000_000)
        sub = project_root / ".experiments" / "subcircuits"
        for path in sub.glob("*/leaf_*.kicad_pcb"):
            if path.name not in {"leaf_placed.kicad_pcb", "leaf_routed.kicad_pcb"}:
                continue
            board = source(path)
            if board and board[0] >= floor_ns and (leaf is None or board[0] > leaf[0]):
                leaf = board

    parent = None
    if not (leaf_phase and run_status.get("phase") == "failed"):
        parent = hinted("parent_routed_board", "parent_placed_board")
    return leaf[1] if leaf else None, parent[1] if parent else None


def _nonpower_symbol_count(sch_path: Path) -> int:
    """Number of placed (non-power) symbol instances in a ``.kicad_sch``.

    Each placed instance carries exactly one ``(lib_id "...")``; the lib_symbols
    definition block at the top of the file does not, so counting ``lib_id``
    occurrences counts instances. Power symbols (``power:GND`` / ``power:VCC`` /
    flags) are excluded so a rail sheet thick with power flags doesn't outrank
    the real circuit. Best-effort: an unreadable sheet counts 0."""
    try:
        text = sch_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    return sum(1 for m in re.finditer(r'\(lib_id "([^"]*)"', text)
               if not m.group(1).startswith("power:"))


def _primary_sheet_index(
    srcs: list[tuple[str, str]], project_dir: Path | None
) -> int:
    """Index into `srcs` of the sheet to show first in the Synthesize tab.

    `srcs` is root-first (see `_schematic_sources`). The "primary" sheet is the
    leaf with the most non-power symbols -- the design's centerpiece (e.g. the
    LED array, not the power header) -- so the user lands on a readable,
    content-rich schematic rather than the block-diagram root. Ties keep the
    earlier (alphabetical) leaf. Falls back to the first leaf (or the root for a
    single-sheet design) when there's no project_dir or nothing to count."""
    if len(srcs) <= 1:
        return 0
    first_leaf = 1  # srcs[0] is always the root container; leaves follow
    if project_dir is None:
        return first_leaf
    best_idx, best_count = first_leaf, 0
    for i in range(1, len(srcs)):
        count = _nonpower_symbol_count(project_dir / srcs[i][1])
        if count > best_count:
            best_idx, best_count = i, count
    return best_idx


def _render_synth_view(
    srcs: list[tuple[str, str]], stem: str, project_dir: Path | None = None
) -> KiCanvasView:
    """Sheet selector + KiCanvas for the Synthesize tab. `srcs` is (url, filename),
    root-first. One button per sheet (root='Overview', leaves by name) swaps the
    embed to that single sheet via `set_sources`, so KiCanvas renders it directly.
    Defaults to the design's centerpiece sheet (most non-power symbols; see
    `_primary_sheet_index`) so a readable schematic -- not the block-diagram root
    or an incidental connector sheet -- is what the user sees first."""
    root_file = f"{stem}.kicad_sch"

    def _label(fname: str) -> str:
        if fname == root_file:
            return "Overview"
        return fname[:-len(".kicad_sch")] if fname.endswith(".kicad_sch") else fname

    default_idx = _primary_sheet_index(srcs, project_dir)
    ui.label("Schematic").classes("text-xs font-medium").style("color:#94a3b8")
    selector = ui.row().classes("w-full flex-wrap gap-1")
    # Fill (nearly) the whole screen so the schematic is large enough to read;
    # the structured sheet/synthesis data scrolls below. Shared with the
    # Place/Route board view (_BUILD_VIEW_STYLE).
    view = KiCanvasView(
        [KiCanvasSource(srcs[default_idx][0], srcs[default_idx][1])],
        height="", style=_BUILD_VIEW_STYLE)
    with selector:
        for url, fname in srcs:
            ui.button(_label(fname),
                      on_click=lambda u=url, f=fname:
                      view.set_sources([KiCanvasSource(u, f)])) \
                .props("flat dense no-caps").classes("text-xs")
    return view


def _fmt_duration(seconds: float) -> str:
    """Human-readable duration: ``2m 34s`` or ``48s``."""
    if seconds < 1:
        return "0s"
    m, s = divmod(int(seconds), 60)
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def _fmt_eta(seconds: float) -> str:
    """Human-readable ETA: ``~2m`` or ``<1m``."""
    if seconds < 1:
        return "<1m"
    m = round(seconds / 60)
    if m < 1:
        return "<1m"
    return f"~{m}m"


def _build_place_route_progress(run_status: dict, leaf_prog: list[dict]) -> dict:
    """Build a 'progress' inspector section from run_status.json fields."""
    h = run_status.get("hierarchy") or {}
    phase_raw = run_status.get("phase", "")
    stage_raw = h.get("current_stage")
    pct = None
    elapsed = run_status.get("elapsed_s", 0)
    eta = run_status.get("eta_s", 0)
    action = h.get("current_action") or run_status.get("current_action") or ""

    leaf_phase = stage_raw in {"leaves", "solve_leafs"} or phase_raw == "leaf"
    stopped = phase_raw == "failed"
    finished = phase_raw == "done" or stage_raw in {"done", "complete"}
    if stopped:
        phase = "Routing stopped before parent layout" if leaf_phase else "Routing stopped"
        bar_color = "#f87171"
        if leaf_phase:
            accepted = h.get("leaf_accepted")
            if accepted is None:
                accepted = (h.get("leaf_workers") or {}).get("completed")
            total = h.get("leaf_total")
            if accepted is not None and total is not None:
                action = f"{accepted} of {total} circuit blocks accepted"
    elif finished:
        phase = "Routed candidate ready" if h.get("parent_routed") else "Routing run finished"
        bar_color = "#34d399" if h.get("parent_routed") else "#60a5fa"
    elif leaf_phase:
        phase = "Leaf solves"
        bar_color = "#60a5fa"
        total = h.get("leaf_total") or len(leaf_prog)
        completed = (h.get("leaf_workers") or {}).get("completed")
        if completed is None:
            completed = sum(item.get("status") == "Routed" for item in leaf_prog)
        if total:
            pct = 100 * completed / total
            action = f"solving leaf circuits ({completed}/{total})"
    elif stage_raw in {"parent", "route_parent"} or phase_raw in ("parent", "compose"):
        phase = "Parent attempt budget"
        bar_color = "#a78bfa"
        round_num = run_status.get("round", 0)
        total_rounds = run_status.get("total_rounds", 0)
        if total_rounds:
            pct = 100 * round_num / total_rounds
            action = f"compose + route attempt {round_num}/{total_rounds}"
    else:
        phase = "Scoring candidate" if stage_raw == "score_round" else "Routing"
        bar_color = "#60a5fa"

    elapsed_str = _fmt_duration(elapsed) if elapsed else ""
    eta_str = _fmt_eta(eta) if eta and pct is not None else ""

    chips = []
    for d in (leaf_prog or []):
        chips.append({
            "label": d.get("sheet_name", "?"),
            "done": d.get("status") == "Routed",
            "active": not (stopped or finished) and d.get("status") == "Placed",
        })

    return {
        "type": "progress",
        "title": "Layout progress",
        "phase": phase,
        "action": action,
        "percent": pct,
        "elapsed": elapsed_str,
        "eta": eta_str,
        "bar_color": bar_color,
        "items": chips,
    }


def _render_leaf_gallery(
    prog: list[dict],
    leaf_src: tuple[str, str] | None,
    parent_src: tuple[str, str] | None,
    *,
    stopped: bool,
) -> None:
    """Render the current boards and leaf thumbnails in the gallery's own slot."""
    if leaf_src or parent_src:
        # Leave room below the board panes for the thumbnails and progress.
        with ui.row().classes("w-full gap-2").style(
                "height:calc(100vh - 380px);min-height:380px"):
            with ui.column().classes("flex-1 min-w-0 h-full gap-1"):
                ui.label("Last leaf board" if stopped else "Current leaf").classes(
                    "text-xs font-medium").style("color:#60a5fa")
                if leaf_src:
                    KiCanvasView([KiCanvasSource(leaf_src[0], leaf_src[1])],
                                 height="", style="flex:1;min-height:0")
                else:
                    ui.label("(waiting for leaf board…)").classes("text-xs italic") \
                        .style("color:#64748b")
            if parent_src or not stopped:
                with ui.column().classes("flex-1 min-w-0 h-full gap-1"):
                    ui.label("Parent board").classes("text-xs font-medium").style("color:#a78bfa")
                    if parent_src:
                        KiCanvasView([KiCanvasSource(parent_src[0], parent_src[1])],
                                     height="", style="flex:1;min-height:0")
                    else:
                        ui.label("(waiting for parent board…)").classes("text-xs italic") \
                            .style("color:#64748b")

    if prog:
        ui.label("Leaves").classes("text-xs font-medium mt-2").style("color:#94a3b8")
        with ui.row().classes("w-full flex-wrap gap-2"):
            for d in prog:
                chip = (
                    "#34d399" if d.get("status") == "Routed" else "#94a3b8" if stopped else "#fbbf24"
                )
                with ui.column().classes("gap-0 items-center").style("width:118px"):
                    ui.image(d.get("url", "")).classes("w-full rounded border border-slate-700") \
                        .style("background:var(--kc-bg)")
                    ui.label(d.get("sheet_name", "?")).classes(
                        "text-xs truncate w-full text-center").style("color:#cbd5e1")
                    ui.label(d.get("status", "?")).classes("text-xs").style(f"color:{chip}")


def _refresh_leaf_gallery(
    project_dir: Path, token: str, run_status: dict, tabs: StageTabs, view: dict,
) -> list[dict]:
    prog = _leaf_layout_progress(project_dir, token) if run_status else []
    leaf_src, parent_src = (
        _live_board_urls(run_status, project_dir, token) if run_status else (None, None)
    )
    stopped = run_status.get("phase") == "failed"
    sig = (leaf_src, parent_src, stopped, prog)
    if sig != view.get("leaf_progress_sig"):
        slot = view.get("leaf_gallery_slot")
        if slot is not None and not slot.is_deleted:
            slot.clear()
        elif leaf_src or parent_src or prog:
            # Refreshing thumbnails must not discard an already offered rescue.
            with tabs.view_slot("place_route"):
                slot = view["leaf_gallery_slot"] = ui.column().classes("w-full")
        if slot is not None and not slot.is_deleted:
            with slot:
                _render_leaf_gallery(prog, leaf_src, parent_src, stopped=stopped)
        view["leaf_progress_sig"] = sig
    return prog


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_state_json(ws: Path) -> dict:
    """The progressively-built ConversationState (each stage commits a slot); {}
    if absent or mid-write."""
    try:
        data = json.loads(_state_path(ws).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _endpoints_str(eps) -> str:
    return ", ".join(f"{p.get('ref')}.{p.get('pin')}" for p in (eps or []))


def _build_lines_for(stage: str, lines: list[str]) -> list[str]:
    """Build-log lines that belong to a given build sub-phase, by marker.
    Shares the live tabs' classifier so reopen and live agree on the split."""
    out, cur = [], None
    for ln in lines:
        s = _build_substage(ln)
        if s:
            cur = s
        if cur == stage:
            out.append(ln)
    return out

_REVIEW_FINDING_RE = __import__("re").compile(
    r"review (BLOCKER|WARNING|NOTE):\s*\[([^\]]+)\]\s*(.+)")

def _parse_review_findings(lines: list[str]) -> list[dict]:
    """Parse structured electrical-review findings from build_log lines.

    Each finding line has the form:
        review SEVERITY: [area] issue text
    Returns a list of {severity, area, issue} dicts.
    """
    findings = []
    for ln in lines:
        m = _REVIEW_FINDING_RE.search(ln)
        if m:
            findings.append({
                "severity": m.group(1).lower(),
                "area": m.group(2).strip(),
                "issue": m.group(3).strip(),
            })
    return findings


# ---- BOM part pricing (live LCSC lookups, cached) ---------------------------
# Resolved unit prices keyed by a part's lookup key ("id:C123" / "mpn:.." /
# "kw:.."). Shared process-wide (a key like "kw:5.1k 0402" is project-independent)
# and persisted per project to .kicraft/bom_prices.json so a reopen is instant. A
# cached value is a dict (priced), None (looked up, genuinely no price), or
# _UNAVAILABLE (every pricing source was unreachable -- e.g. the JLCPCB keyword API
# is WAF-blocked); a missing key means "not fetched yet" -> shown as "..." while a
# background fetch runs.
_PRICE_CACHE: dict[str, dict | None | object] = {}
_PRICE_INFLIGHT: set[str] = set()
_PRICE_LOCK = threading.Lock()
_PRICE_FILE = "bom_prices.json"
_FETCH_ERROR = object()  # sentinel: fetch raised unexpectedly; don't cache, retry later
# sentinel: a source was reachable-but-blocked / nothing could price this part.
# Cached (so we don't hammer a dead endpoint every render) but NOT persisted, so a
# reopen re-tries and it self-heals when the blocked source comes back.
_UNAVAILABLE = object()


class _SourceUnavailable(Exception):
    """A pricing source could not be reached (transport/HTTP error, or the only
    source for this part is currently blocked) -> cache as _UNAVAILABLE."""


# Bump when the pricing logic changes so persisted prices from the old logic are
# dropped and re-fetched. v3: price LCSC ids via the easyeda.com product endpoint
# (the JLCPCB keyword API is WAF-blocked); this also drops the frozen $0.00 caches
# written while every lookup was returning "no match". v4: the offline jlcparts
# catalog adds 10/100-pc break prices and keyword pricing; drop the single-price
# v3 caches so the breaks backfill. v5: keyword/MPN picks prefer Basic parts +
# a stock floor over bare-cheapest (KC-V8YWN8: the cheapest-Extended 1k pick
# 404'd on live LCSC); drop v4 caches so old churn-prone picks re-resolve.
# v6: live lcsc.com retail stock rides every pick (retail_stock/retail_min_buy;
# KC-4AZ7PE: JLC dump said millions, storefront had 0); OOS rows can no longer
# win kw/mpn picks and id keys never price a substitute part — drop v5 caches
# so old picks re-resolve and pick up the retail reading.
_PRICE_SCHEMA = 7

# easyeda.com product endpoint: serves the same data KiCraft fetches symbols and
# footprints from, and -- unlike jlcpcb.com's keyword-search API -- is NOT behind
# the Akamai WAF, so it is the one LCSC price source that still resolves. It
# carries a single unit price (no quantity ladder).
_SSL_CTX = ssl.create_default_context()
_EASYEDA_PRODUCT_URL = "https://easyeda.com/api/products/{cid}/components"
_EASYEDA_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://easyeda.com/",
}


def _jlcparts_price(cid: str) -> dict | None:
    """Price + stock + 10/100-pc breaks for an LCSC id from the offline JLC
    catalog (no network). None when the catalog is absent or carries no
    usable price for the part — callers fall through to the network source."""
    part = jlcparts.lookup(cid)
    if not part:
        return None
    ladder = part.get("ladder") or []
    unit = jlcparts.price_at(ladder, 1)
    if not unit or unit <= 0:
        return None
    return {"unit_price": unit, "lcsc": part["lcsc"],
            "stock": part.get("stock") or 0,
            "price_10": jlcparts.price_at(ladder, 10),
            "price_100": jlcparts.price_at(ladder, 100)}


def _easyeda_lcsc_price(cid: str) -> dict | None:
    """Unit price + stock for an LCSC ``C####`` via the easyeda.com product API.

    Prefers the in-stock LCSC tier. Returns ``{"unit_price","lcsc","stock"}`` or
    None when the part carries no price. Raises ``_SourceUnavailable`` on any
    transport/HTTP error so a transient block is retried, not frozen as 'no price'.
    The endpoint exposes a single unit price (no quantity ladder)."""
    req = urllib.request.Request(_EASYEDA_PRODUCT_URL.format(cid=cid),
                                 headers=_EASYEDA_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        raise _SourceUnavailable(f"easyeda {cid}: {e}") from e
    result = (data or {}).get("result") or {}
    best = None
    # NB: neither tier tracks the lcsc.com retail storefront — "lcsc" follows
    # JLC-side inventory (verified: parts the storefront shows sold out report
    # millions here) and "szlcsc" the China catalogue. Retail stock comes from
    # lcsc_retail.stock(), not from this endpoint.
    for tier in ("lcsc", "szlcsc"):
        d = result.get(tier) or {}
        try:
            price = float(d.get("price"))
        except (TypeError, ValueError):
            continue
        if price <= 0:
            continue
        jlc_stock = (result.get("lcsc") or {}).get("stock")
        cand = {"unit_price": price, "lcsc": str(d.get("number") or cid).upper(),
                "stock": int(jlc_stock) if jlc_stock is not None else None}
        in_stock = int(d.get("stock") or 0) > 0
        if best is None or (in_stock and not best[1]):
            best = (cand, in_stock)
    return best[0] if best is not None else None


def _attach_retail(pick: dict) -> dict:
    """Best-effort live lcsc.com retail reading for the picked part.
    ``retail_stock`` None = unverified (endpoint disabled or unreachable):
    the cost UI shows it as such and ``_load_price_cache`` refuses to merge
    it, so a reopen re-checks instead of freezing an unknown. One shared
    wrap: lcsc_retail.attach_stock."""
    return lcsc_retail.attach_stock(pick, pick.get("lcsc"), nullable=True)


def _fetch_price(key: str) -> dict:
    """Resolve one price key to ``{"unit_price","lcsc","stock",
    "retail_stock","retail_min_buy"}`` (plus ``price_10``/``price_100``
    breaks when the offline catalog has them), or raise ``_SourceUnavailable``
    when nothing can price it right now.

    ``id:`` keys (curated-library + easyeda-vendored parts, which dominate BOM
    cost) price via the offline JLC catalog first (qty ladder + live stock, no
    network), then the easyeda.com endpoint. ``mpn:``/``kw:`` keys (un-vendored
    MPNs, generic passives) keyword-search the offline catalog; without it
    installed they have no source (jlcpcb.com's API is WAF-blocked). Every
    pick carries a live lcsc.com retail reading (see ``_attach_retail``)."""
    kind, _, query = key.partition(":")
    if kind == "id":
        pick = _jlcparts_price(query) or _easyeda_lcsc_price(query)
        if pick is not None:
            return _attach_retail(pick)
        raise _SourceUnavailable(f"no price source for {query}")
    pick = _pick_price(kind, query, jlcparts.search(query))
    if pick is None:
        raise _SourceUnavailable(f"keyword pricing unavailable for {query!r}")
    return _attach_retail(pick)


def _safe_fetch(key: str):
    try:
        return _fetch_price(key)
    except _SourceUnavailable:
        return _UNAVAILABLE
    except Exception:
        return _FETCH_ERROR


def _load_price_cache(ws: Path) -> None:
    """Merge a project's persisted prices into the process cache (best-effort).
    Files written by an older pricing schema (or the pre-schema flat format) are
    ignored so a _pick_price change re-fetches instead of serving stale prices."""
    try:
        data = json.loads((_kicraft_dir(ws) / _PRICE_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict) or data.get("_schema") != _PRICE_SCHEMA:
        return
    with _PRICE_LOCK:
        for k, v in (data.get("prices") or {}).items():
            if isinstance(v, dict) and v.get("retail_stock") is None:
                # Retail was unverified when this was saved — leave the key
                # unmerged so the reopen re-fetches and self-heals.
                continue
            if k not in _PRICE_CACHE:
                _PRICE_CACHE[k] = v if isinstance(v, dict) else None


def _save_price_cache(ws: Path, keys: set[str]) -> None:
    """Persist this project's resolved keys (tagged with the pricing schema) so a
    reopen/restart is instant. Only stable results (a price dict or a genuine
    'no price' None) are persisted; an _UNAVAILABLE (source blocked) is skipped so
    the reopen re-tries it and pricing self-heals when the source comes back."""
    with _PRICE_LOCK:
        snap = {k: _PRICE_CACHE[k] for k in keys
                if k in _PRICE_CACHE and _PRICE_CACHE[k] is not _UNAVAILABLE}
    try:
        d = _kicraft_dir(ws)
        d.mkdir(parents=True, exist_ok=True)
        age = jlcparts.dump_age_days()
        (d / _PRICE_FILE).write_text(
            json.dumps({"_schema": _PRICE_SCHEMA,
                        # Staleness provenance: every REAL/stock verdict an
                        # audit derives from this file is as-of the dump, not
                        # live LCSC (KC-V8YWN8: a 3-week-old dump said 2M
                        # stock for a part live LCSC 404'd).
                        "catalog_age_days": round(age, 1) if age is not None else None,
                        "prices": snap}, indent=2),
            encoding="utf-8")
    except OSError:
        pass


def _ensure_bom_prices(parts: list[dict], ws: str | None, state: dict) -> None:
    """Kick a background fetch for any not-yet-priced parts, then bump
    ``state['prices_rev']`` so the render loop re-renders the BOM with the prices.
    No-op when everything is already cached or in flight."""
    keys = {k for p in parts if (k := _price_key(p))}
    if not keys:
        return
    with _PRICE_LOCK:
        todo = [k for k in keys if k not in _PRICE_CACHE and k not in _PRICE_INFLIGHT]
        _PRICE_INFLIGHT.update(todo)
    if not todo:
        return

    def work():
        try:
            with ThreadPoolExecutor(max_workers=6) as ex:
                for k, r in zip(todo, ex.map(_safe_fetch, todo)):
                    if r is not _FETCH_ERROR:
                        with _PRICE_LOCK:
                            _PRICE_CACHE[k] = r
        finally:
            with _PRICE_LOCK:
                _PRICE_INFLIGHT.difference_update(todo)
            if ws:
                _save_price_cache(Path(ws), keys)
            state["prices_rev"] = state.get("prices_rev", 0) + 1

    threading.Thread(target=work, daemon=True).start()


def _price_for_lcsc(cid: str):
    """Cached price for one LCSC ``C####`` (the part-library detail view).

    Returns a price dict, ``_UNAVAILABLE``, or None ("not fetched yet" -> a
    background fetch is running; poll again). Reuses the shared BOM price cache, so
    a part priced here is already priced when it appears in a BOM and vice versa."""
    key = f"id:{cid}"
    with _PRICE_LOCK:
        if key in _PRICE_CACHE:
            return _PRICE_CACHE[key]
        if key in _PRICE_INFLIGHT:
            return None
        _PRICE_INFLIGHT.add(key)

    def work():
        r = _safe_fetch(key)
        with _PRICE_LOCK:
            if r is not _FETCH_ERROR:
                _PRICE_CACHE[key] = r
            _PRICE_INFLIGHT.discard(key)

    threading.Thread(target=work, daemon=True).start()
    return None


def _silk_sections(sj: dict, arts: dict) -> list[dict]:
    """Read-only surface of the authored silkscreen plan and what the build-tail
    placer actually stamped. Content lives in ``state.silk_plan`` (authored
    pre-build, like ``review_findings``); placement truth in
    ``state.artifacts.silk_placed`` / ``silk_dropped``. Silk is cosmetic — it
    never gates a build — so this is purely informational. Returns [] when no
    plan was committed (older projects, or authoring disabled/failed)."""
    silk = sj.get("silk_plan") or {}
    if not silk:
        return []
    labels = silk.get("labels") or []
    placed = [str(x) for x in (arts.get("silk_placed") or [])]
    place_dropped = [str(x) for x in (arts.get("silk_dropped") or [])]
    lint_dropped = [str(x) for x in (silk.get("dropped_at_lint") or [])]
    placed_ids = set(placed)
    # Legend lines carry synthetic ids "legend:N"; separate them from content labels.
    n_legend = sum(1 for p in placed if p.startswith("legend:"))
    dropped_ids = {item.partition(": ")[0] for item in place_dropped}
    label_status: dict[str, str] = {}
    for label in labels:
        lid = str(label.get("id", ""))
        owned = {item for item in placed_ids if item == lid or item.startswith(lid + ":")}
        dropped = any(item == lid or item.startswith(lid + ":") for item in dropped_ids)
        pins = label.get("pins") or []
        expected = {f"{lid}:{pin['pin']}" for pin in pins} if label.get("kind") == "pinout" and pins else {lid}
        complete = not dropped and (lid in placed_ids or expected <= placed_ids)
        label_status[lid] = "yes" if complete else "partial" if owned else "no"

    secs: list[dict] = [{"type": "kv", "title": "Silkscreen", "rows": [
        ("title", silk.get("title") or "(board stem)"),
        ("board code", silk.get("board_code") or "(pending)"),
        ("rev", silk.get("rev", "")),
        ("legend lines", n_legend),
        ("labels complete", f"{sum(value == 'yes' for value in label_status.values())} / {len(labels)}"),
        ("dropped (no space)", len(place_dropped))]}]

    if labels:
        rows = []
        for lb in labels:
            lid = str(lb.get("id", ""))
            if lb.get("kind") == "pinout":
                text = " → ".join(
                    f"{p['pin']}:{p['text']}" for p in (lb.get("pins") or [])
                )
            else:
                text = (lb.get("text") or "").replace("\n", " / ")
            anchor = (lb.get("anchor") or {}).get("ref") or ""
            rows.append([lb.get("kind", "note"), text, anchor,
                         lb.get("priority", 2),
                         label_status[lid]])
        note = None
        if any(lb.get("kind") == "table" for lb in labels):
            note = ("Tables (e.g. DIP-switch settings) are LLM-authored from the "
                    "netlist — verify against the physical part before assembly.")
        secs.append({"type": "table", "title": "Board labels",
                     "columns": ["type", "text", "near", "priority", "placed"],
                     "rows": rows, "note": note})
    if place_dropped:
        secs.append({"type": "list", "title": "Dropped — no clear silk space",
                     "items": place_dropped})
    if lint_dropped:
        secs.append({"type": "list", "title": "Rejected by content lint",
                     "items": lint_dropped})
    uncovered = silk.get("uncovered_connectors") or []
    if uncovered:
        secs.append({"type": "list", "title": "Uncovered IO connectors",
                     "items": [str(x) for x in uncovered]})
    return secs


def _pcb_error_section(
    sj: dict,
    project_dir: Path | None,
    build_lines: list[str] | None = None,
    token: str | None = None,
) -> dict | None:
    """Convert durable PCB errors into one bounded inspector section."""
    arts = sj.get("artifacts") or {}
    raw_errors = arts.get("pcb_errors") or []
    errors = [item for item in raw_errors if isinstance(item, dict)]
    # Build logs retain failed candidates during automatic recovery. They are
    # evidence, not the current attempt's terminal status.
    legacy_failed = not errors and arts.get("status") == "failed"
    if legacy_failed:
        # Legacy projects predate pcb_errors. Preserve useful bounded evidence
        # without pretending that a location exists.
        lines = list(build_lines or [])[-12:]
        return {
            "type": "pcb_error",
            "title": "PCB place/route failed",
            "stage": "place_route",
            "explanation": (
                "This project failed before a structured PCB diagnostic was persisted. "
                "No precise PCB location is available from the legacy evidence."
            ),
            "details": lines or ["No bounded place/route evidence was recorded."],
            "counts": [],
            "nets": [],
            "footprint_refs": [],
            "violations": [],
            "next_action": "Use Rebuild or manual layout to retry the board.",
            "overlay_url": None,
        }
    if not errors:
        return None

    first = errors[0]
    stage = first.get("stage") if first.get("stage") in ("place_route", "verify") else "verify"
    title = "PCB place/route failed" if stage == "place_route" else "PCB verification failed"
    details: list[str] = []
    nets: list[str] = []
    refs: list[str] = []
    counts: dict[str, int] = {}
    violations: list[dict] = []
    next_actions: list[str] = []
    explanations: list[str] = []
    for error in errors:
        explanations.append(str(error.get("explanation") or "").strip())
        details.extend(error.get("details") or [])
        nets.extend(error.get("nets") or [])
        refs.extend(error.get("footprint_refs") or [])
        next_action = str(error.get("next_action") or "").strip()
        if next_action:
            next_actions.append(next_action)
        for key, value in (error.get("counts") or {}).items():
            try:
                counts[key] = max(counts.get(key, 0), int(value))
            except (TypeError, ValueError):
                continue
        for violation in error.get("violations") or []:
            if isinstance(violation, dict):
                violations.append(violation)

    def unique(values, limit):
        return list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))[:limit]

    overlay_url = None
    stored = next((error.get("overlay_path") for error in errors
                   if error.get("overlay_path")), None)
    if project_dir is not None and stored:
        try:
            base = project_dir.resolve()
            candidate = Path(str(stored)).expanduser().resolve()
            if (candidate.is_file() and candidate.suffix.lower() == ".png"
                    and candidate.is_relative_to(base)):
                rel = candidate.relative_to(base).as_posix()
                use_token = token or _register_project_dir(base)
                overlay_url = f"/project/{use_token}/render/{rel}?v={int(candidate.stat().st_mtime)}"
        except (OSError, ValueError):
            overlay_url = None

    table = []
    for violation in violations[:40]:
        x, y = violation.get("x_mm"), violation.get("y_mm")
        location = (f"{float(x):.3f}, {float(y):.3f} mm"
                    if x is not None and y is not None else "location unavailable")
        net_values = [violation.get("net1"), violation.get("net2")]
        table.append([
            violation.get("type", "unknown"),
            location,
            " / ".join(unique(net_values, 2)) or "—",
            ", ".join(unique(violation.get("footprint_refs") or [], 12)) or "—",
            str(violation.get("description") or "")[:240],
        ])
    return {
        "type": "pcb_error",
        "title": title,
        "stage": stage,
        "explanation": " ".join(unique(explanations, 8)),
        "details": unique(details, 24),
        "counts": sorted(counts.items()),
        "nets": unique(nets, 12),
        "footprint_refs": unique(refs, 40),
        "violations": table,
        "next_action": " ".join(unique(next_actions, 8)),
        "overlay_url": overlay_url,
    }


def _bom_position_mismatch_refs(parts: list, project_dir: Path | None) -> set[str]:
    """Warn-only BOM-tab helper: refs whose ordered LCSC part has more pins
    than their footprint has pads (a 40-position strip on a 2-pad jumper —
    KC-6DCV66 J3/J4). Reuses the commit gate's detector on dict-derived parts.
    Never raises — a partial draft or missing library just yields no flags."""
    if not parts:
        return set()
    try:
        from types import SimpleNamespace
        from kicraft.design.cli_app import bom_position_mismatches

        def _get(p, k):
            return p.get(k) if isinstance(p, dict) else getattr(p, k, None)

        ns_parts = [
            SimpleNamespace(
                ref=_get(p, "ref"),
                footprint=_get(p, "footprint"),
                symbol=_get(p, "symbol"),
                sourcing_note=_get(p, "sourcing_note"),
            )
            for p in parts
        ]
        return {m["ref"] for m in bom_position_mismatches(ns_parts, project_dir)}
    except Exception:
        return set()


def _step_model_summary(artifacts: dict) -> str:
    if not artifacts.get("step_file"):
        return "not exported"
    missing = artifacts.get("step_model_missing_refs")
    if not isinstance(missing, list) or not all(isinstance(ref, str) for ref in missing):
        return "exported; body-reference coverage unmeasured"
    if missing:
        return "exported; missing bodies: " + ", ".join(missing)
    return "exported; all expected assembly references present"


def _electrical_review_state(sj: dict) -> str:
    """Read review completeness from persisted evidence, not an empty findings list."""
    coverage = sj.get("review_coverage")
    if not isinstance(coverage, dict):
        return "unknown"
    identities = ("refs", "nets")
    for kind in identities:
        expected = coverage.get(f"expected_{kind}")
        included = coverage.get(f"included_{kind}")
        if (not isinstance(expected, list) or not isinstance(included, list)
                or not all(isinstance(item, str) for item in expected + included)
                or set(expected) != set(included)):
            return "incomplete"
    if (coverage.get("complete") is not True
            or coverage.get("omitted_mandatory") != []):
        return "incomplete"
    statuses = sj.get("stage_status")
    entry = statuses.get("electrical_review") if isinstance(statuses, dict) else None
    if not isinstance(entry, dict) or any(
        entry.get(key) is not True for key in ("ok", "provider_ok", "schema_ok")
    ) or not isinstance(entry.get("semantic_clean"), bool):
        return "incomplete"
    return "complete"


def _inspector_spec(stage: str, sj: dict, run_status: dict, project_dir: Path | None,
                    build_lines: list[str], *, prices: dict | None = None,
                    assurance: dict | None = None, workspace: Path | None = None) -> list[dict]:
    """Build the structured project-state spec for a stage's inspector window.

    Pure-data stages read their committed slot from `sj` (state.json); the build
    stages read filesystem signals (sheets, run_status, build log). Returns the
    section list consumed by StagePanel.set_inspector; [] means "nothing yet".

    `prices` is the part-price lookup the BOM cost column reads (defaults to the
    process-wide `_PRICE_CACHE`; the demo passes a canned map so it needs no
    network).

    `assurance` is the page's derived assurance reading (see _project_assurance);
    when given it leads the Fab inspector, so the export tab states what the
    package is and is not before the download button.
    """
    prices = _PRICE_CACHE if prices is None else prices
    if stage == "intent":
        sl = sj.get("intent") or {}
        if not sl:
            return []
        secs = [{"type": "kv", "title": "Intent", "rows": [
            ("goal", sl.get("goal", "")),
            ("expertise", sl.get("inferred_expertise", "")),
            ("project_stem", sj.get("project_stem", ""))]}]
        if sl.get("constraints"):
            secs.append({"type": "list", "title": "Constraints", "items": sl["constraints"]})
        if sl.get("named_parts"):
            secs.append({"type": "list", "title": "Named parts", "items": sl["named_parts"]})
        if sl.get("assumptions"):
            secs.append({"type": "list", "title": "Assumptions", "items": sl["assumptions"]})
        return secs

    if stage == "functional_spec":
        sl = sj.get("functional_spec") or {}
        if not sl:
            return []
        secs: list[dict] = []
        opt = stage_diagram.functional_spec_diagram(sl)
        if opt is not None:
            secs.append({"type": "graph", "title": "Concept diagram", "option": opt})
        secs.append({"type": "table", "title": "Functional blocks",
                     "columns": ["name", "category", "purpose"],
                     "rows": [[b.get("name"), b.get("category"), b.get("purpose")]
                              for b in sl.get("blocks", [])]})
        if sl.get("connections"):
            secs.append({"type": "table", "title": "Block connections",
                         "columns": ["from", "to", "signal"],
                         "rows": [[c.get("from_block"), c.get("to_block"), c.get("signal_type")]
                                  for c in sl["connections"]]})
        if sl.get("assumptions"):
            secs.append({"type": "list", "title": "Assumptions", "items": sl["assumptions"]})
        return secs

    if stage == "architecture":
        sl = sj.get("architecture") or {}
        if not sl:
            return []
        secs: list[dict] = []
        opt = stage_diagram.architecture_diagram(sl)
        if opt is not None:
            secs.append({"type": "graph", "title": "Concept diagram", "option": opt})
        secs.append({"type": "table", "title": "Sheets", "columns": ["name", "stem", "function"],
                 "rows": [[s.get("name"), s.get("stem"), s.get("function")]
                          for s in sl.get("sheets", [])]})
        if sl.get("power_nets"):
            secs.append({"type": "list", "title": "Power nets", "items": sl["power_nets"]})
        if sl.get("rail_voltages"):
            secs.append({"type": "kv", "title": "Rail voltages",
                         "rows": [(k, f"{v} V") for k, v in sl["rail_voltages"].items()]})
        if sl.get("topologies"):
            secs.append({"type": "kv", "title": "Topologies",
                         "rows": list(sl["topologies"].items())})
        secs.append({"type": "kv", "title": "Misc", "rows": [
            ("mcu_present", sl.get("mcu_present", False)),
            ("comms", ", ".join(sl.get("comms_protocols", [])) or "(none)"),
            ("inter-sheet nets", len(sl.get("inter_sheet_nets", [])))]})
        return secs

    if stage == "bom":
        sl = sj.get("bom") or {}
        parts = sl.get("parts") or []
        if not parts:
            return []
        rows, total, priced, pending, blocked = [], 0.0, 0, False, 0
        mismatch_refs = _bom_position_mismatch_refs(parts, project_dir)
        for p in parts:
            key = _price_key(p)
            stock_cell = ""
            if key is None:
                cost = "n/a"
            elif key in prices:
                res = prices[key]
                if isinstance(res, dict):
                    total += res["unit_price"]
                    priced += 1
                    cost = _fmt_price(res["unit_price"])
                    stock_cell = (f"{_fmt_stock(res.get('stock'))} / "
                                  f"{_fmt_stock(res.get('retail_stock'))}")
                elif res is _UNAVAILABLE:
                    cost = "—"  # priced source unreachable -> not free, just unknown
                    blocked += 1
                else:
                    cost = "n/a"  # looked up, genuinely no price
            else:
                cost = "..."  # fetch in flight
                pending = True
            ref_cell = p.get("ref")
            if ref_cell in mismatch_refs:
                ref_cell = {"text": ref_cell, "warn": True}
            rows.append([ref_cell, p.get("value"), cost, stock_cell,
                         _vendor_cell(p, prices),
                         p.get("footprint"), p.get("sheet"), p.get("symbol")])
        if pending and priced == 0:
            total_txt, note = "pricing...", f"fetching live LCSC prices... (0/{len(parts)} so far)"
        else:
            total_txt = _fmt_total(total)
            note = (f"est. unit price, cheapest in-stock LCSC match "
                    f"({priced}/{len(parts)} priced); stock = JLCPCB assembly "
                    f"/ lcsc.com retail ('—' = retail unverified)")
            if pending:
                note = f"fetching live LCSC prices... ({priced}/{len(parts)} so far)"
            elif blocked:
                note += f"; {blocked} unavailable (live qty-break vendor API blocked)"
        if mismatch_refs:
            note += (f"; ⚠ {len(mismatch_refs)} part(s) ordered with more pins than "
                     f"their footprint pads: {', '.join(sorted(mismatch_refs))}")
        secs = [{"type": "kv", "title": "Summary", "rows": [("parts", len(parts))]},
                {"type": "table", "title": "Parts",
                 "columns": ["ref", "value", "cost", "stock (JLC/retail)",
                             "vendor", "footprint", "sheet", "symbol"],
                 "rows": rows,
                 "foot": [["", "TOTAL (est.)", total_txt, "", "", "", "", ""]],
                 "note": note}]
        accessories = [
            [part.get("ref"), accessory.get("quantity"), accessory.get("mpn"),
             accessory.get("lcsc")]
            for part in parts for accessory in (part.get("accessories") or ())
        ]
        if accessories:
            secs[1]["foot"][0][1] = "PCB TOTAL (est.)"
            secs[1]["note"] += (
                "; hand-fitted accessories are listed separately and are not "
                "included in the PCB price estimate")
            secs.append({
                "type": "table", "title": "Hand-fitted procurement accessories",
                "columns": ["owner ref", "quantity", "MPN", "LCSC"],
                "rows": accessories,
                "note": "Procure and fit these non-PCB items; see accessories.csv in the package.",
            })
        return secs

    if stage == "wiring":
        sl = sj.get("bom") or {}
        conns = sl.get("connections") or []
        ncs = sl.get("no_connect_pins") or []
        if not conns and not ncs:
            return []
        secs = [{"type": "kv", "title": "Summary",
                 "rows": [("nets", len(conns)), ("no-connect pins", len(ncs))]}]
        if conns:
            secs.append({"type": "table", "title": "Connections",
                         "columns": ["net", "sheet", "endpoints"],
                         "rows": [[c.get("net_name"), c.get("sheet"),
                                   _endpoints_str(c.get("endpoints"))] for c in conns]})
        if ncs:
            secs.append({"type": "table", "title": "No-connect pins",
                         "columns": ["ref", "pin"],
                         "rows": [[p.get("ref"), p.get("pin")] for p in ncs]})
        return secs

    if stage == "synthesize":
        secs = []
        if project_dir is not None:
            sheets = sorted(p.name for p in project_dir.glob("*.kicad_sch"))
            if sheets:
                secs.append({"type": "list", "title": "Schematic sheets", "items": sheets})
        fails = _synth_check_failures(workspace)
        if fails:
            secs.append({"type": "list", "title": "Checks failed", "items": fails})
        log = _build_lines_for("synthesize", build_lines)
        if log:
            secs.append({"type": "list", "title": "Synthesis", "items": log})
        return secs

    if stage == "place_route":
        secs = []
        pcb_error = _pcb_error_section(sj, project_dir, build_lines)
        if pcb_error:
            secs.append(pcb_error)
        if run_status:
            leaf_prog = run_status.get("_leaf_progress") or []
            secs.append(_build_place_route_progress(run_status, leaf_prog))
            h = run_status.get("hierarchy") or {}
            copper = h.get("copper_accounting") or {}
            kv_rows = []
            for k in ("best_score", "kept_count"):
                v = run_status.get(k)
                if v is not None:
                    kv_rows.append((k, v))
            if copper:
                kv_rows.append(("traces", copper.get("routed_total_trace_count", "?")))
                kv_rows.append(("vias", copper.get("routed_total_via_count", "?")))
            bm = h.get("board_metrics") or {}
            if bm:
                kv_rows.append((
                    "board size",
                    f"{bm.get('board_width_mm', 0):.1f} x "
                    f"{bm.get('board_height_mm', 0):.1f} mm",
                ))
                kv_rows.append((
                    "area utilization",
                    f"{float(bm.get('area_utilization', 0.0)) * 100:.1f}%",
                ))
                kv_rows.append(
                    ("aspect ratio", f"{float(bm.get('aspect_ratio', 0.0)):.2f}")
                )
            if kv_rows:
                secs.append({"type": "kv", "title": "Stats", "rows": kv_rows})
        else:
            log = _build_lines_for("place_route", build_lines)
            if log:
                secs.append({"type": "list", "title": "Place / route", "items": log})
        return secs

    if stage == "electrical_review":
        secs = []
        arts = sj.get("artifacts") or {}
        # Coverage marks the top-level findings as authoritative, including [].
        covered = isinstance(sj.get("review_coverage"), dict)
        raw = (sj.get("review_findings") or []) if covered else (
            sj.get("review_findings") or arts.get("review_findings") or [])
        if raw:
            findings = [{"severity": f.get("severity", "note"),
                         "area": f.get("area", ""),
                         "issue": f.get("issue", ""),
                         "suggestion": f.get("suggestion", "")}
                        for f in raw]
        else:
            findings = [] if covered else _parse_review_findings(build_lines)
        review_state = _electrical_review_state(sj)
        blocked = any(f["severity"] == "blocker" for f in findings)
        n_blockers = sum(1 for f in findings if f["severity"] == "blocker")
        n_warnings = sum(1 for f in findings if f["severity"] == "warning")
        n_notes = sum(1 for f in findings if f["severity"] == "note")
        statuses = sj.get("stage_status")
        entry = statuses.get("electrical_review") if isinstance(statuses, dict) else None
        if not isinstance(entry, dict):
            entry = {}
        if review_state == "unknown":
            status = "Electrical review incomplete (coverage unknown)"
        elif review_state == "incomplete":
            status = "Electrical review incomplete"
        elif blocked:
            status = "BLOCKED"
        elif not findings and entry.get("semantic_clean") is True:
            status = "Complete — no findings"
        else:
            status = "Complete — findings require review"
        secs.append({"type": "kv", "title": "Review outcome",
                     "rows": [("status", status),
                              ("blockers", n_blockers),
                              ("warnings", n_warnings),
                              ("notes", n_notes)]})
        if findings:
            secs.append({"type": "findings", "title": "Findings",
                         "items": findings})
        elif not covered:
            log = _build_lines_for("electrical_review", build_lines)
            if log:
                secs.append({"type": "list", "title": "Electrical review", "items": log})
        return secs

    if stage == "fab":
        secs = []
        if assurance:
            secs.append({"type": "assurance", "assurance": assurance})
        arts = sj.get("artifacts") or {}
        if arts:
            draft = arts.get("status") == "review_required"
            secs.append({"type": "kv", "title": "Artifacts", "rows": [
                ("status", "Editable draft — confirmation needed" if draft else arts.get("status", "")),
                ("fab package", "not exported" if draft else "ready" if arts.get("fab_zip") else "pending"),
                ("STEP model", "not exported" if draft else _step_model_summary(arts)),
                ("3D render", "not exported" if draft else "ready" if arts.get("board_3d_png") else "pending")]})
            secs.extend(_silk_sections(sj, arts))
        log = _build_lines_for("fab", build_lines)
        if log:
            secs.append({"type": "list", "title": "Fab export", "items": log})
        return secs

    return []


# The LLM stages' streaming content draft is the slot JSON being written; map each
# stage to the state.json key its slot commits under so the draft can be shaped by
# the same _inspector_spec as the committed view (wiring commits into the bom slot).
_DRAFT_SLOT_KEY = {"intent": "intent", "functional_spec": "functional_spec",
                   "architecture": "architecture", "bom": "bom", "wiring": "bom"}


def _draft_sections(stage: str, parsed, *, prices: dict | None = None) -> list[dict]:
    """Live project-state sections for a partially streamed slot draft.

    `parsed` is the model's in-flight content buffer, bracket-repaired and parsed
    (stagetabs._parse_draft). Wrapping it in a synthetic state.json and reusing
    _inspector_spec renders the draft with the committed view's exact layout, so
    e.g. the BOM table fills in row by row instead of showing raw JSON. Graph
    sections are dropped: rebuilding an echart every flush tick is heavy and
    flickery for a preview. [] (builder can't shape the partial data yet) falls
    back to the pretty-JSON text draft."""
    slot = _DRAFT_SLOT_KEY.get(stage)
    if slot is None or not isinstance(parsed, dict):
        return []
    sj: dict = {slot: parsed}
    if stage == "intent":
        sj["project_stem"] = parsed.get("project_stem", "")
    secs = _inspector_spec(stage, sj, {}, None, [], prices=prices)
    return [s for s in secs if s.get("type") != "graph"]


def _collect_support_diagnostics(state: dict) -> dict:
    """Snapshot a run's troubleshooting context for a support report: what was
    asked, how far the run got, the current attempt/stage/failure, and the
    concrete failure evidence (build-log tail, failed synthesis checks, ERC
    offenders, the same bounded issue list the screen shows). Deliberately a
    bounded summary, not the full event stream (which _persist_project already
    saves per project): this payload is what automated review reads first."""
    events = state.get("events") or []
    # Read root: the scratch workspace, or (on a reopen) the durable project
    # root -- so a reopened FAILED project still yields its synth-check / ERC
    # evidence in the support report instead of an empty one.
    root = state.get("ws") or state.get("dir_path")
    read_root = Path(root) if root else None
    build_tail = [e.get("text", "") for e in events
                  if e.get("kind") == "build_log"][-60:]
    sj = read_state(read_root) if read_root else {}
    # Durable per-stage outcomes first (they cover stages run before a resume);
    # the in-memory event scan remains as the legacy fallback.
    ss = sj.get("stage_status") or {}
    stages_done = ([s for s in DESIGN_STAGES
                    if isinstance(ss.get(s), dict) and ss[s].get("ok")]
                   or [e.get("stage") for e in events if e.get("kind") == "stage_done"])
    if state.get("status"):
        run_status = state["status"]
    elif state.get("failed"):
        # A REOPENED failed project carries ok=None (only a live run sets
        # ok=False). Reporting it as "running" made a dead run look alive to
        # automated review.
        run_status = "failed"
    elif state.get("ok") is None:
        run_status = "running" if state.get("running") else "unknown"
    else:
        run_status = "ok" if state.get("ok") else "failed"
    act = state.get("activity") or {}
    signals = _project_signals(read_root) if read_root is not None else dict(_EMPTY_SIGNALS)
    generated = signals.get("generated")
    durable = signals.get("attempt_outcome") or {}
    if (durable.get("run_id") and not _same_attempt(durable, state.get("run_id"))
            and not state.get("running")):
        act = {}
        failure = durable.get("failure")
    else:
        failure = (state.get("build_cause") or act.get("failure")
                   or (durable.get("failure") if _same_attempt(durable, state.get("run_id")) else None))
        if str(state.get("failure_kind")).startswith("electrical_"):
            failure = {
                "kind": state["failure_kind"], "stage": state.get("electrical_stage"),
                "message": _activity.human_failure_text(state.get("electrical_message")),
                "retryable": state.get("retryable"), "retry_action": state.get("retry_action"),
            }
    issues = _merge_issues(
        _durable_issues(
            signals, _derived_statuses(read_root, sj, run_status, bool(state.get("zip")),
                                       signals=signals, failure=failure or {}),
            failure=failure or {}),
        act.get("issues") or [],
        failure=failure or {},
    )
    return {
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "app_version": KICRAFT_VERSION,
        "board_code": state.get("board_code"),
        "project_id": state.get("project_id"),
        "user_id": state.get("user_id"),
        "brief": (state.get("brief") or "")[:2000],
        "stem": state.get("stem") or signals.get("stem"),
        "run_status": run_status,
        "run_id": state.get("run_id"),
        "stage": (failure or {}).get("stage") or act.get("stage") or _attempt_stage(state),
        # The exception classification and a bounded message only: a provider
        # exception's text can carry a response body or request headers.
        "failure": failure or (
            {"kind": state.get("failure_kind"),
             "stage": act.get("stage") or _attempt_stage(state),
             "retryable": bool(state.get("retryable")),
             "retry_action": state.get("retry_action"), "message": None}
            if state.get("failure_kind") else None),
        "issues": issues[:20],
        "stages_done": stages_done,
        "awaiting_input": bool(state.get("awaiting_input")),
        "pcb_ready": bool(state.get("pcb_ready")),
        "spend_usd": state.get("spend"),
        "build_log_tail": build_tail,
        "failed_checks": signals.get("synth_failures") or [],
        "erc_errors": _erc_offenders(read_root) if read_root else [],
        "generated_dir": generated,
    }


def _file_failure_report(state: dict) -> None:
    """Auto-file a support report for a failed run, so every failure is queued
    for automated review even when nobody is watching (a walk-away user, a
    queued build). The row id lands in state["support_report_id"] so the
    error dialog can attach the user's feedback to THIS report instead of
    filing a duplicate. Best-effort: reporting must never crash the worker."""
    try:
        state["support_report_id"] = _store().create_support_report(
            user_id=state.get("user_id"), project_id=state.get("project_id"),
            board_code=state.get("board_code"), kind="error_auto",
            diagnostics=_collect_support_diagnostics(state))
        _auto_investigate_error_if_enabled(state.get("support_report_id"))
    except Exception:
        pass


def _investigation_log_dir() -> Path:
    """Where headless kicraft-investigate skill runs tee their stdout: a sibling
    of the projects dir (not per-project, since a report may have no project)."""
    return _store().projects_dir.parent / "support_investigations"


# Daily ceiling on error_auto-triggered headless investigations: each is a
# real OMP agent session (LLM spend), so a bad deploy day (every build
# failing) must not fan out unbounded.
_AUTO_ERROR_INVESTIGATE_DAILY_CAP = int(
    os.environ.get("KICRAFT_INVESTIGATE_ERRORS_DAILY_CAP", "6"))


def _auto_investigate_error_if_enabled(report_id: int | None) -> None:
    """Headless triage for the silent per-failure auto-filed reports. OFF by
    default (`support.auto_investigate_errors`) and capped per day — unlike
    user-filed reports (`support.auto_investigate`, on by default), error_auto
    rows arrive for EVERY failed build. Best-effort: must never break the
    build-failure path."""
    if report_id is None:
        return
    try:
        store = _store()
        if store.get_setting("support.auto_investigate_errors", "0") != "1":
            return
        since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)).isoformat()
        if store.investigations_created_since(since) >= _AUTO_ERROR_INVESTIGATE_DAILY_CAP:
            return
        report = store.get_support_report(report_id)
        if report is None:
            return
        from . import investigate_runner
        investigate_runner.enqueue_investigation(
            store, report, log_dir=_investigation_log_dir())
    except Exception:
        pass


def _auto_investigate_if_enabled(report_id: int) -> None:
    """Kick off a headless kicraft-investigate skill run for a report a user filed
    (the manual Support button or feedback attached to a failed run), gated by
    the admin toggle. Not called for the silent per-failure auto-file, which
    would investigate every failed build. Best-effort: triage must never break
    the support dialog."""
    try:
        store = _store()
        if store.get_setting("support.auto_investigate", "1") != "1":
            return
        report = store.get_support_report(report_id)
        if report is None:
            return
        from . import investigate_runner
        investigate_runner.enqueue_investigation(
            store, report, log_dir=_investigation_log_dir())
    except Exception:
        pass


def _project_dir(state: dict) -> Path | None:
    """The durable project directory (projects_dir/<uid>/<pid>/) -- the ONE place a
    project lives AND builds (build-in-place: no scratch workspace, no copytree).
    Created on demand. None for a run with no user/project id yet (e.g. an admin
    self-eval scratch run, which still uses a throwaway tempdir)."""
    uid, pid = state.get("user_id"), state.get("project_id")
    if not uid or not pid:
        return None
    d = _store().projects_dir / str(uid) / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _persist_project(state: dict) -> None:
    with _ATTEMPT_LOCK:
        _persist_project_locked(state)


def _persist_project_locked(state: dict) -> None:
    """Finalize a build-in-place run: snapshot events and publish the terminal
    row. The submitted brief was bound before interpretation; finishing an
    attempt must not rewrite it."""
    pid = state.get("project_id")
    uid = state.get("user_id")
    if not pid or not uid:
        return
    store = _store()
    generation = state.get("attempt_generation")
    if generation is None:
        print(f"[persist] project {pid} has no attempt identity; refusing finalization",
              flush=True)
        return
    current = store.get_project(pid)
    if (current is None or current.status != "running"
            or current.attempt_generation != generation):
        return
    # An explicit status (e.g. "awaiting_input" when a run parks on a question)
    # wins; otherwise derive ok/failed from the run outcome.
    status = state.get("status") or ("ok" if state.get("ok") else "failed")
    stem = state.get("stem")
    dir_path = None
    zip_path = None
    try:
        base = store.projects_dir / str(uid) / str(pid)
        base.mkdir(parents=True, exist_ok=True)
        dir_path = str(base)
        # Never truncate an existing transcript with an empty snapshot: a
        # restart-recovery finalize (_finalize_orphan) has no in-memory events,
        # and the file on disk is the project's only persisted design timeline.
        # Otherwise merge the on-disk transcript with the in-memory feed (one
        # copy per event) and write it atomically -- a torn write here would cost
        # the whole timeline.
        events = list(state.get("_earlier_events") or []) + list(state.get("events") or [])
        if events or not (base / "events.jsonl").exists():
            merged = _merge_event_history(
                _activity.iter_event_jsonl(base / "events.jsonl"), events)
            atomic_write_text(base / "events.jsonl",
                              _serialize_events(merged, workspace=str(base)))
        # Build-in-place: this project's .kicraft/, generated/ and kicraft_project.zip
        # are already under `base` (the build dir IS the durable dir) -- nothing to
        # copy. Adopt the zip ONLY for a CURRENT successful, validated package: a
        # leftover kicraft_project.zip from an earlier build must never be
        # re-offered as this run's download (the file itself is kept as evidence).
        if status == "ok" and state.get("zip"):
            release = _current_release_zip(base, generation)
            if release and release[0] == state["zip"]:
                zip_path = release[0]
            else:
                state.update(zip=None, ok=False, failed=True, failure_kind="release_package_unavailable")
                status = "failed"
    except Exception as e:  # never crash the worker on persistence
        state.setdefault("events", []).append(
            {"kind": "build_log", "text": f"persist error: {e}"})
    finally:
        _close_journal(state)
        try:
            # Review and silkscreen calls finish after the main-stage estimate.
            spend = _project_spend_usd(pid)
            if spend is not None:
                state["spend"] = spend
            landed = store.finish_project_if_running(
                pid, status, stem=stem, cost_usd=state.get("spend"),
                dir_path=dir_path, zip_path=zip_path,
                expected_attempt_generation=generation,
                expected_job_id=state.get("orphan_job_id"))
            if not landed:
                return
        except Exception as e:
            # This write flips the durable row to its terminal status; losing it
            # silently leaves a phantom 'running' project with no diagnostics.
            print(f"[persist] finish_project({pid}, {status}) failed: {e}",
                  flush=True)
            return
        # Catalog: stamp the quality badge and (re)index for the community browser.
        # reindex_search indexes only public, completed projects and removes anything
        # else, so a failed/awaiting/private run is correctly kept out. Best-effort:
        # a catalog hiccup must never crash the worker.
        try:
            if status == "ok" and dir_path:
                store.set_quality(pid, _quality_badge_from_ws(Path(dir_path)))
            store.reindex_search(pid)
        except Exception:
            pass
        # Walk-away notification: the run just reached a state worth an email
        # (done, failed, or parked on a question). Suppressed inside notify when
        # the user is actively watching, unless a restart-recovery finalize
        # forces it (nobody was watching that run's stream by definition).
        try:
            notify.notify_run_event(
                store, Settings.from_env(), user_id=uid, project_id=pid,
                status=status, brief=state.get("brief", ""),
                skip_if_active=not state.get("notify_force"))
        except Exception:
            pass


def _derived_statuses(ws: Path | None, sj: dict, project_status: str | None,
                      zip_ok: bool, *, signals: dict | None = None,
                      failure: dict | None = None) -> dict[str, str]:
    """Every tab's durable status for a (re)opened project (the pure mapping is
    session.derive_stage_statuses; this reads the filesystem signals it needs
    from the workspace: generated sheets, synth-check failures, the routed
    board). Feeds StageTabs.set_statuses so a reopened project's stage icons
    reflect the stages that actually completed.

    Pass `signals` (from :func:`_project_signals`) to reuse an already-read,
    mtime-cached reading instead of touching the filesystem again."""
    if signals is None and ws is not None:
        signals = _project_signals(ws)
    state = sj or (signals.get("state") or {} if signals is not None else {})
    current_failure = _presentation_failure(signals, failure)
    typed_synth_failure = (
        project_status in ("failed", "running", "interrupted")
        and current_failure.get("stage") == "synthesize"
        and _activity.is_usb_diagnostic(current_failure.get("diagnostic"))
    )
    if signals is not None:
        derived = derive_stage_statuses(
            state, project_status=project_status,
            sheets_exist=signals["sheets"] and not typed_synth_failure,
            synth_checks_failed=signals["checks_failed"] or typed_synth_failure,
            pcb_ready=signals["pcb"] and not typed_synth_failure,
            zip_ok=zip_ok and not typed_synth_failure)
    else:
        derived = derive_stage_statuses(state, project_status=project_status,
                                        sheets_exist=False,
                                        synth_checks_failed=False,
                                        pcb_ready=False, zip_ok=zip_ok)
    if typed_synth_failure:
        derived.update(synthesize="failed", place_route="pending", fab="pending")
    if _electrical_review_state(state) == "complete":
        if state["stage_status"]["electrical_review"]["semantic_clean"] is False:
            derived["electrical_review"] = "warning"
    elif (derived.get("electrical_review") in ("done", "warning", "failed")
          or all(derived.get(stage) in ("done", "warning") for stage in DESIGN_STAGES)):
        derived["electrical_review"] = "warning"
    return derived


# Live design runs, keyed by project id. A run's worker registers its state dict
# here so a later page load (a reload, navigating back from /parts, a second tab)
# can re-attach to the in-flight run and stream its progress, instead of landing
# on a blank composer. Parked (awaiting_input) runs stay registered so answering
# from any page resumes the ONE live workspace; terminal runs are evicted once
# their artifacts are persisted (the saved project row takes over from there).
# Single-process registry: ui.run() serves from one process (reload=False), and
# dict get/set/pop are atomic under the GIL, so no lock is needed.
_LIVE_RUNS: dict[int, dict] = {}


def _newest_project_job(pid, uid):
    """This project's newest build job (any status), or None.

    Owner-scoped through ``project_build_jobs`` so a page can never look up
    another user's job, and NULL when the pair is incomplete."""
    if not pid or not uid:
        return None
    try:
        return _store().project_build_jobs(int(uid)).get(int(pid))
    except Exception:  # never block a write action on a read hiccup
        return None


def _project_run_live(state: dict) -> bool:
    """True when a run for this page's project is already under way.

    The rebuild/resume guards must check three signals, not just the page-local
    dict. Two tabs opened on the same FINISHED project each hold an independent
    state dict, so guarding only state['running'] lets both start a build in the
    same build-in-place project dir -- two cli_app processes racing on one
    state.json. And a build SURVIVES the web process through the host queue, so
    after a restart `_LIVE_RUNS` is empty while this project's newest job is
    still queued/running: duplicate execution has to be refused then too."""
    if state.get("running"):
        return True
    pid = state.get("project_id")
    if not pid:
        return False
    live = _LIVE_RUNS.get(pid)
    if live is not None and live is not state and live.get("running"):
        return True
    job = _newest_project_job(pid, state.get("user_id"))
    return job is not None and job.status in ("queued", "running")


def _fresh_run_state() -> dict:
    """A blank per-design run state. This dict is the unit of a design run: the
    page that starts a run shares it with the worker thread (and, via
    _LIVE_RUNS, with any other page attached to the same run), so pages must
    never recycle one for a different design -- they re-bind to a fresh dict
    (see open_project / start in index). Page-local render bookkeeping (event
    cursor, view handles, mtime caches) lives in the page's own `view` dict."""
    return {
        "events": [], "running": False, "done": False, "ok": None,
        "spend": None, "zip": None, "ws": None, "token": None,
        "project_dir": None, "stem": None, "pcb_ready": False,
        # True only for a REOPENED project whose persisted status is
        # "failed" (a live failure sets ok=False instead); the rescue
        # manual-layout CTA keys on either signal.
        "failed": False,
        "user_id": None, "project_id": None, "brief": "",
        "status": None, "awaiting_input": False, "questions": [],
        "auto_default_questions": False,
        "prices_rev": 0, "run_id": None, "_event_seq": 0,
        # The reduced activity of the CURRENT attempt (activity.reduce_activity),
        # folded event by event as the stream arrives; None until the first event.
        "activity": None,
        # Failure facts a terminal stage hands off (stage_runtime -> run_session),
        # reused by the presentation instead of re-deriving them from prose.
        "failure_kind": None, "retryable": False, "retry_action": None,
        # The attempt's durability writer (see _EventJournal) and whether it ever
        # failed, so the page can say once that history was not saved.
        "journal": None, "journal_failed": False,
        # Support: the project's human-quotable id, and the auto-filed error
        # report's row id once a failure has been logged (see _file_failure_report).
        "board_code": None, "support_report_id": None,
    }


class _EventJournal:
    """Append-only journal for ONE attempt's durable activity.

    The writer belongs to the run (never to a page widget), so a second tab
    cannot close or double-write it. Structural and terminal records are flushed
    and fsynced as they happen -- a crash mid-stage then still leaves an ordered,
    attributable history. Build-log lines are fsynced at most once a second (and
    always at attempt exit) so a chatty build does not pay a disk barrier per
    line. A failed append is latched: the live activity stays in memory, the page
    says once that history could not be saved, and the ordinary final atomic
    snapshot still happens.
    """

    _BUILD_LOG_FSYNC_S = 1.0

    __slots__ = ("path", "stream", "last_fsync", "failed")

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream = None
        self.last_fsync = 0.0
        self.failed = False

    def append(self, record: dict, *, kind: str) -> None:
        if self.failed:
            return
        try:
            if self.stream is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.stream = self.path.open("a", encoding="utf-8")
            self.stream.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self.stream.flush()
            now = time.monotonic()
            if kind != "build_log" or now - self.last_fsync >= self._BUILD_LOG_FSYNC_S:
                os.fsync(self.stream.fileno())
                self.last_fsync = now
        except OSError:
            self.failed = True

    def close(self) -> None:
        stream, self.stream = self.stream, None
        if stream is None:
            return
        try:
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            pass
        try:
            stream.close()
        except OSError:
            pass


def _journal_for(state: dict) -> _EventJournal | None:
    """This attempt's journal writer, opened on first use. None for a run with no
    durable project dir (an id-less admin/self-eval scratch run) or once an
    append has failed."""
    journal = state.get("journal")
    if journal is not None:
        return None if journal.failed else journal
    try:
        project_dir = _project_dir(state)
    except OSError:  # a storage failure must not break the run itself
        return None
    if project_dir is None:
        return None
    journal = _EventJournal(project_dir / "provenance.jsonl")
    state["journal"] = journal
    return journal


def _close_journal(state: dict) -> None:
    """Flush and close the attempt's journal (attempt exit)."""
    journal = state.get("journal")
    if isinstance(journal, _EventJournal):
        journal.close()
    state["journal"] = None


def _record_progress_event(state: dict, event: dict, *, run_id: str | None = None) -> dict:
    """Append progress in memory and journal the structural subset durably.

    Every event -- including token deltas -- gets an envelope (``version``,
    ``run_id``, ``seq``, UTC ISO ``ts``, ``event_id``), so the final transcript
    snapshot and the crash journal merge deterministically. Only the explicit
    structural kinds in :data:`activity.DURABLE_ACTIVITY_KINDS` are appended to
    ``provenance.jsonl`` while the run is in flight; the sanitized copy is what
    both the journal and the live UI see, so a credential can never reach either.
    """
    recorded = dict(event)
    active_run_id = run_id or state.get("run_id")
    state["_event_seq"] = int(state.get("_event_seq") or 0) + 1
    recorded.setdefault("version", 1)
    recorded.setdefault("run_id", active_run_id)
    recorded.setdefault("seq", state["_event_seq"])
    recorded.setdefault("ts", _activity.now_iso())
    recorded.setdefault(
        "event_id", f"{recorded.get('run_id') or 'local'}:{recorded['seq']}")
    # Attribute an implicit event (tool call, retry, delta, build log) to the
    # most recently announced stage before anything reads it.
    act = state.get("activity")
    _activity.attribute_stage(recorded, act.get("stage") if act else None)
    kind = recorded.get("kind")
    if kind in _activity.DURABLE_ACTIVITY_KINDS:
        recorded = _activity.sanitize_activity_event(
            recorded, workspace=state.get("ws"))
        journal = _journal_for(state)
        if journal is not None:
            journal.append(recorded, kind=str(kind))
            if journal.failed:
                state["journal_failed"] = True
    state["activity"] = _activity.reduce_activity(state.get("activity"), recorded)
    state.setdefault("events", []).append(recorded)
    return recorded


def _start_attempt(state: dict, *, mode: str) -> str:
    """Begin ONE attempt of a project's design/build run.

    Mints a distinct run id (``p<project_id>-<uuid4 hex>``; also the spend
    ledger's attribution key), resets the per-attempt event sequence and reduced
    activity, opens a fresh journal, and emits ``run_started``. A continuation
    reusing the same process or a reopened page thus starts a NEW attempt whose
    older events stay history rather than current status.
    """
    _close_journal(state)
    run_id = f"p{state.get('project_id')}-{uuid.uuid4().hex}"
    state["run_id"] = run_id
    state["_event_seq"] = 0
    state.update(activity=None, build_cause=None, failure_kind=None,
                 electrical_stage=None, electrical_message=None, error=None,
                 build_recovery=None, post_wiring_lifecycle=None,
                 retryable=False, retry_action=None, support_report_id=None,
                 status=None, awaiting_input=False, questions=[], ok=None,
                 failed=False, pcb_ready=False, zip=None)
    state["journal_failed"] = False
    # Keep the earlier attempts out of the live cursor: every attempt persists on
    # exit, so those events are already on disk, and replaying them here could let
    # an old failure overwrite the newer attempt's status.
    earlier = state.get("events")
    if earlier:
        state["_earlier_events"] = list(earlier)
        state["events"] = []
    _record_progress_event(
        state, {"kind": "run_started", "run_id": run_id, "mode": mode})
    return run_id


def _finish_attempt(state: dict) -> None:
    """Emit the attempt's single terminal event, then close its journal.

    Emitted before the final transcript snapshot so the durable terminal record
    exists even if the snapshot never lands. The auto-filed support report's id
    is included only when the report was actually created.
    """
    if state.get("status") == "review_required":
        status = "review_required"
    elif state.get("status") == "awaiting_input":
        status = "awaiting_input"
    elif state.get("ok") is False:
        status = "failed"
    elif state.get("ok"):
        status = "ok"
    else:
        status = "interrupted"
    stage = state.get("electrical_stage") or _attempt_stage(state)
    if status == "awaiting_input":
        stage = _question_stage(state) or stage
    elif status == "review_required":
        stage = "place_route"
    event = {"kind": "run_finished", "status": status, "stage": stage}
    for key in ("failure_kind", "retryable", "retry_action"):
        if state.get(key) is not None:
            event[key] = state.get(key)
    if state.get("failure_kind") == "draft_evidence_unavailable":
        event.update(stage="place_route", message=_DRAFT_EVIDENCE_UNAVAILABLE)
    if status == "failed" and state.get("electrical_message"):
        event["message"] = state["electrical_message"]
    if state.get("failure_kind") == "release_package_unavailable":
        event.update(stage="fab", message=_RELEASE_PACKAGE_UNAVAILABLE)
    if status == "failed" and (cause := state.get("build_cause")):
        event.update(stage=cause["stage"], owner_stage=cause["owner_stage"],
                     diagnostic=cause["diagnostic"], message=cause["message"])
    if status == "failed" and state.get("support_report_id") is not None:
        event["support_report_id"] = state.get("support_report_id")
    _record_progress_event(state, event)
    _close_journal(state)


def _attempt_stage(state: dict) -> str | None:
    """The stage this attempt last reached: its reduced activity's stage, else
    the last stage it announced an event for."""
    act = state.get("activity") or {}
    if act.get("stage"):
        return act["stage"]
    for event in reversed(state.get("events") or []):
        if isinstance(event, dict) and event.get("run_id") == state.get("run_id"):
            if event.get("stage"):
                return event["stage"]
    return None


def _record_reconciliation(state: dict, *, status: str, message: str) -> None:
    """Record a restart-reconciliation outcome on a project's timeline.

    Uses the project's EXISTING/latest run id (recovered from its durable
    history) so an infrastructure restart never mints a fictitious design
    attempt, and continues that run's sequence so the new record sorts after
    everything already on disk. Written through the ordinary journal path and
    merged into the transcript by :func:`_persist_project`."""
    attempt = _activity.current_attempt(_activity.load_attempts(state.get("dir_path"))) or {}
    seq = 0
    for event in attempt.get("events", ()):
        raw = event.get("seq")
        if isinstance(raw, int) and raw > seq:
            seq = raw
        else:
            derived = _activity.seq_from_event_id(event.get("event_id"))
            if derived is not None and derived > seq:
                seq = derived
    if run_id := attempt.get("run_id"):
        state["run_id"] = run_id
    state["_event_seq"] = seq
    failure_kind = state.get("failure_kind")
    stage = state.get("electrical_stage")
    if status == "review_required" or failure_kind == "draft_evidence_unavailable":
        stage = "place_route"
    elif failure_kind == "release_package_unavailable":
        stage = "fab"
    _record_progress_event(
        state,
        {"kind": "run_finished", "status": status, "message": message,
         "failure_kind": failure_kind, "stage": stage,
         "retryable": state.get("retryable"),
         "retry_action": state.get("retry_action"),
         "reconciled": True},
    )
    _close_journal(state)


def _merge_event_history(disk_events, memory_events) -> list[dict]:
    """Merge the on-disk transcript with the in-memory feed, one copy per event.

    Versioned events are identified by ``event_id`` and the in-memory copy wins
    (it is the current writer's). Metadata-free legacy rows are preserved from
    disk unless the in-memory feed already carries metadata-free rows of its own
    -- a reopened project's events were loaded from that very file, so re-adding
    them would duplicate the whole history."""
    disk = [e for e in (disk_events or []) if isinstance(e, dict)]
    memory = [e for e in (memory_events or []) if isinstance(e, dict)]
    if not memory:
        return disk
    out: list[dict] = []
    seen: set[str] = set()
    if not any(not e.get("event_id") for e in memory):
        out.extend(e for e in disk if not e.get("event_id"))
    for event in memory:
        event_id = event.get("event_id")
        if event_id is not None:
            key = str(event_id)
            if key in seen:
                continue
            seen.add(key)
        out.append(event)
    for event in disk:
        event_id = event.get("event_id")
        if event_id is None:
            continue
        key = str(event_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(event)
    return out


def _serialize_events(events, *, workspace: str | None) -> str:
    """The ``events.jsonl`` payload: sanitized, attempt-ordered, one line each."""
    lines: list[str] = []
    for group in _activity.group_attempts(events):
        for event in group["events"]:
            safe = _activity.sanitize_activity_event(event, workspace=workspace)
            lines.append(
                json.dumps(safe, ensure_ascii=False, default=str) + "\n")
    return "".join(lines)


def _replay_attempt_events(attempt: dict | None) -> list[dict]:
    """Keep synthesis history but replay only the current build's evidence."""
    current = _activity.current_build_events(attempt)
    if attempt is None or current is attempt["events"]:
        return current
    prefix = []
    for event in attempt["events"]:
        if event is current[0]:
            break
        if event.get("job_id") is None and event.get("kind") not in (
                "build_start", "build_log", "build_done", "queue",
                "run_finished", "run_error", "recovery_action"):
            prefix.append(event)
    prefix.extend(current)
    return prefix


def _reduce_attempt_activity(events) -> dict | None:
    """Fold a persisted attempt's events into an activity.

    Reading history, not replaying it as a state change: nothing is journaled,
    re-emitted, or written back."""
    act = None
    for event in events or []:
        if isinstance(event, dict):
            act = _activity.reduce_activity(act, event)
    return act


def _select_stage(pres: dict, derived: dict) -> str | None:
    """The one stage the workspace should show once history has been replayed.

    Priority: the stage that asked a question, then the active/queued stage, then
    the actual failing stage, then the first current warning, then Fab when a
    download is ready, else the first incomplete stage (or the last completed
    one, so a finished project does not land on a blank tab).
    """
    order = _activity.stage_order()
    if pres.get("status") == "awaiting_input" and pres.get("stage"):
        return pres["stage"]
    if pres.get("status") in ("running", "queued", "retrying", "finalizing",
                              "starting") and pres.get("stage"):
        return pres["stage"]
    if pres.get("status") in ("failed", "unavailable") and pres.get("stage"):
        return pres["stage"]
    if pres.get("status") == "interrupted" and pres.get("stage"):
        # An interrupted attempt's own last stage is what the user was watching.
        return pres["stage"]
    if pres.get("status") == "review_required":
        return "place_route"
    for key in order:
        if derived.get(key) == "failed":
            return key
    for key in order:
        if derived.get(key) == "warning":
            return key
    if pres.get("download_ready"):
        return "fab"
    last_done = None
    for key in order:
        if derived.get(key) in ("done", "warning"):
            last_done = key
    for key in order:
        if derived.get(key) == "pending":
            return key
    return last_done


def _pick_default_project(user_id: int):
    """The project the workspace should open by default: the newest parked run
    (it is blocked on the user), else the newest live run, else the newest
    finished design whose result the user has not seen yet. None = nothing
    needs attention -> show the blank composer."""
    projs = _store().list_projects(user_id)  # newest first
    for p in projs:
        if p.status == "awaiting_input" and (p.id in _LIVE_RUNS or p.dir_path):
            return p
    for p in projs:
        if p.status == "running" and p.id in _LIVE_RUNS:
            return p
    for p in projs:
        if p.status in ("ok", "review_required", "failed") and p.dir_path and not p.viewed_at:
            return p
    return None


# --------------------------------------------------------------------------- #
# Presentation contract (one reading of a project, shared by every surface)
# --------------------------------------------------------------------------- #

_EMPTY_SIGNALS: dict = {
    "state": {}, "stem": None, "generated": None, "sheets": False, "pcb": False,
    "checks_failed": False, "synth_failures": [], "zip_ok": False, "history": False,
    "build_warnings": [], "pcb_errors": [], "review_findings": [],
    "stage_status": {}, "state_mtime": None, "attempt_outcome": {},
    # Assurance evidence: the structured build verdict, the synthesis-check summary
    # and any independent fulfilment verification recorded for this run. All three
    # are read from the run's own persisted files (never a second database).
    "build_gate": {}, "synth_check": {}, "fulfillment": {},
    "brief": None,
}

# Disk-derived readings keyed by project root: the My-projects list polls every
# 2 s, so re-reading state.json and globbing generated/ per row per poll would be
# pure waste. The cache key is a signature of the files a presentation reads.
_DISK_SIGNALS: dict[str, tuple[tuple, dict]] = {}


_GATE_ID_RE = re.compile(r"\b9\.\d+\b")


def _gate_cause(text) -> str | None:
    """The failure sentence a driver's output line is allowed to supply, or None.

    Design gates identify themselves by number ("9.11 net coverage: ..."), so a
    durable cause is quoted only when the line carries one. Drivers also print
    ordinary prose ("native design: keeping post-wiring authorship ...") that
    describes what the pipeline is DOING, and reporting that as the reason a run
    stopped is worse than reporting nothing."""
    sentence = _activity.human_failure_text(text)
    return sentence if sentence and _GATE_ID_RE.search(sentence) else None


def _durable_attempt_outcome(root: Path | None) -> dict:
    """Read only the newest attempt's bounded transcript/journal tail.

    Typed terminal recovery can be seen while the support report is being
    filed. The terminal event is authoritative when present.
    """
    if root is None:
        return {}
    attempt = _activity.load_attempt_tail(root)
    if not attempt:
        # CLI-only native runs have no owner journal. Require both published
        # digests so a legacy or superseded check cannot disable recovery.
        try:
            gate = json.loads((root / _BUILD_GATE_REL).read_text(encoding="utf-8"))
            if (gate.get("ok") is not False or "synthesis_failed" not in gate.get("reasons", ())
                    or gate.get("synthesis_check_sha256") != hashlib.sha256((root / _SYNTH_CHECK_REL).read_bytes()).hexdigest()
                    or gate.get("state_sha256") != hashlib.sha256(_state_path(root).read_bytes()).hexdigest()):
                return {}
            from .session import classify_build_failure

            failure = classify_build_failure(root, rc=5).cause()
        except (AttributeError, OSError, TypeError, ValueError):
            return {}
        return {"stage": failure["stage"], "failure": failure} if failure else {}
    identity = {"run_id": attempt["run_id"]} if attempt["run_id"] else {}
    outcome: dict = {}
    cause_text: str | None = None
    stage_statement: str | None = None
    typed_failure = None
    for event in _activity.current_build_events(attempt):
        kind = event.get("kind")
        if kind == "run_started":
            outcome, cause_text, stage_statement = {}, None, None
            typed_failure = None
        elif kind == "build_start" or kind == "run_error":
            cause_text = None
            typed_failure = None
        elif kind == "build_done" and (event.get("ok") or event.get("review_required")):
            cause_text = None
            typed_failure = None
        elif kind == "recovery_action":
            if current := _activity.build_failure_from_event(event):
                typed_failure = current
            elif event.get("outcome") == "applied":
                cause_text = None
                typed_failure = None
        elif (kind == "stage_done" and event.get("ok") is False
              and event.get("stage") != "electrical_review"):
            stage_statement = f"{_activity.stage_label(event.get('stage')) or 'Stage'} failed"
        elif kind == "build_log":
            text = _gate_cause(event.get("text"))
            if text:
                cause_text = text
        elif kind == "run_finished":
            terminal = _activity.build_failure_from_event(event)
            if not (typed_failure and event.get("status") == "failed"
                    and event.get("stage") == typed_failure["stage"]
                    and event.get("failure_kind") == typed_failure["kind"]):
                typed_failure = terminal
            elif terminal:
                typed_failure = terminal
            outcome = {
                "stage": event.get("stage"),
                "status": str(event.get("status") or ""),
                "failure_kind": event.get("failure_kind"),
                "message": _activity.human_failure_text(event.get("message")),
                "retryable": event.get("retryable"),
                "retry_action": event.get("retry_action"),
                "reconciled": event.get("reconciled"),
            }
    if typed_failure:
        return {**identity, "stage": typed_failure["stage"], "failure": typed_failure}
    if outcome.get("status") not in ("failed", "interrupted"):
        return identity
    message = outcome.get("message")
    if not message or (outcome.get("reconciled") and outcome.get("failure_kind") == "orphaned_build"):
        message = cause_text or stage_statement or message
    if not message:
        return identity
    stage = outcome.get("stage")
    return {
        **identity,
        "stage": stage,
        "failure": {
            "kind": outcome.get("failure_kind") or "stage_failed",
            "stage": stage,
            "retryable": bool(outcome.get("retryable")),
            "retry_action": outcome.get("retry_action"),
            "message": message,
        },
    }


def _same_attempt(outcome: dict, run_id: str | None) -> bool:
    return not run_id or run_id == outcome.get("run_id")


def _presentation_failure(signals: dict | None, failure: dict | None) -> dict:
    if failure is not None:
        return failure
    return ((signals or {}).get("attempt_outcome") or {}).get("failure") or {}


def _project_signals(root: Path | None) -> dict:
    """The durable facts a presentation needs for one project root.

    Cached by (state.json, generated/, zip, board, transcript, build verdict,
    synthesis summary, recorded verification) mtimes. Recorded fulfilment is
    rechecked on cache hits because its referenced artifacts and selection can
    change independently of those mtimes. A mid-write state.json keeps the
    previous reading rather than blanking the row.
    """
    if root is None:
        return dict(_EMPTY_SIGNALS)
    key = str(root)
    prior = _DISK_SIGNALS.get(key)
    gen_root = root / "generated"
    zip_path = root / "kicraft_project.zip"
    build_gate_path = root / _BUILD_GATE_REL
    synth_check_path = root / _SYNTH_CHECK_REL
    audit_path = root / _FULFILLMENT_AUDIT_REL
    evidence_path = root / _ACCEPTANCE_EVIDENCE_REL
    brief_path = root / "brief.txt"
    prior_gen = prior[1]["generated"] if prior else None
    probe = (Path(prior_gen) / f"{Path(prior_gen).name}.kicad_pcb") if prior_gen else None
    try:
        board_stat = probe.lstat() if probe is not None else None
    except OSError:
        board_stat = None
    board_mtime = (board_stat.st_mtime_ns
                   if board_stat is not None and stat.S_ISREG(board_stat.st_mode) else None)
    sig = (_mtime(_state_path(root)), _mtime(gen_root), _mtime(zip_path), board_mtime,
           _mtime(root / "events.jsonl"), _mtime(root / "provenance.jsonl"),
           _mtime(build_gate_path), _mtime(synth_check_path),
           _mtime(audit_path), _mtime(evidence_path), _mtime(brief_path))
    if prior is not None and prior[0] == sig:
        if audit_path.is_file() or evidence_path.is_file():
            prior[1]["fulfillment"] = _verified_fulfillment(root, prior[1]["brief"])
        return prior[1]
    sj = _read_state_json(root)
    if not sj and prior is not None:
        sj = prior[1]["state"]  # preserve committed facts, but still read the latest journal
    stem = sj.get("project_stem") or _read_project_stem(root)
    generated = _discover_generated_dir(root)
    artifacts = sj.get("artifacts") or {}
    brief = None
    try:
        brief = brief_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        brief = None  # no recorded brief: the verification's brief binding can't be checked
    synth_check = _json_dict(synth_check_path)
    build_gate = _json_dict(build_gate_path)
    synth_failures = _legacy_synth_failures(synth_check)
    # The current typed failure is rendered by its stage's issue panel. A
    # leftover typed check file cannot provide even a generic assurance claim.
    if any(isinstance(check, dict) and _activity.is_usb_diagnostic(check.get("diagnostic"))
           for check in synth_check.get("checks") or []):
        synth_check = {}
        if build_gate.get("reasons") == ["synthesis_failed"]:
            build_gate = {}
    info = {
        "state": sj,
        "stem": stem or (generated.name if generated else None),
        "generated": str(generated) if generated else None,
        "sheets": bool(generated) and any(generated.glob("*.kicad_sch")),
        "pcb": bool(generated) and _regular_file(generated / f"{generated.name}.kicad_pcb"),
        "checks_failed": bool(synth_failures),
        "synth_failures": synth_failures,
        "zip_ok": zip_path.is_file(),
        "history": (root / "events.jsonl").is_file()
        or (root / "provenance.jsonl").is_file(),
        "build_warnings": list(artifacts.get("build_warnings") or []),
        "pcb_errors": list(artifacts.get("pcb_errors") or []),
        "review_findings": list(
            (sj.get("review_findings") or []) if isinstance(sj.get("review_coverage"), dict)
            else (sj.get("review_findings") or artifacts.get("review_findings") or [])),
        "stage_status": sj.get("stage_status") or {},
        "state_mtime": sig[0],
        # Why the newest attempt ended, from its own transcript: the only durable
        # statement of a stage that never committed (see _durable_attempt_outcome).
        "attempt_outcome": _durable_attempt_outcome(root),
        "build_gate": build_gate,
        "synth_check": synth_check,
        "fulfillment": _verified_fulfillment(root, brief),
        "brief": brief,
    }
    _DISK_SIGNALS[key] = (sig, info)
    return info


# --------------------------------------------------------------------------- #
# Assurance: what a project's OWN current evidence does and does not support
# --------------------------------------------------------------------------- #
# ONE derived reading, shared by the workspace summary, the project list and the
# export/download surfaces. It is deliberately not a second status store: every
# fact comes from persisted evidence (committed slots, stage_status, review
# findings, the build verdict files, and any independent fulfilment verification
# recorded for this run), so a reopen derives exactly the same answer.
#
# What may NOT promote assurance: parts coverage, a committed review stage, the
# presence of a package on disk, or an accepted substitution/assumption ledger
# entry -- a ledger records a change, not the user's consent to it.
_FULFILLMENT_AUDIT_REL = Path("eval") / "product_acceptance.json"
_ACCEPTANCE_EVIDENCE_REL = Path("eval") / "acceptance_evidence.json"
_BUILD_GATE_REL = Path(".kicraft") / "build_gate.json"
_SYNTH_CHECK_REL = Path(".kicraft") / "synthesis_check.json"

# Assurance level -> (short label, colour). One table so every surface badges the
# same reading the same way.
_ASSURANCE_LEVELS: dict[str, tuple[str, str]] = {
    "verified": ("Software-verified complete export", "#34d399"),
    "generated": ("Generated package · independently unverified", "#60a5fa"),
    "review_required": ("Generated with recorded gaps · review required", "#eab308"),
    "limited": ("Recorded capability limitation", "#f59e0b"),
    "partial": ("Incomplete or failed preview", "#f87171"),
    "clarification": ("Waiting for your answer", "#a78bfa"),
    "working": ("Work in progress", "#94a3b8"),
    "none": ("No design evidence yet", "#64748b"),
}

# RecoveryPolicy's durable action vocabulary, in plain user-facing words (plan
# §9.2: explain the action actually taken, never an internal contract name).
_RECOVERY_ACTION_TEXT: dict[str, str] = {
    "repair_wiring": "repaired the wiring the evidence pointed at",
    "backtrack_bom": "reassigned the responsible component choice",
    "backtrack_architecture": "reassigned the responsible architecture choice",
    "try_reviewed_alternative": "switched to an available reviewed alternative",
    "rebuild": "rebuilt the affected board",
    "none": "stopped without changing the design",
}

_MAX_ASSURANCE_LINES = 24


def _json_dict(path: Path) -> dict:
    """A JSON object read from disk, or {} when absent/unreadable/invalid."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _file_sha256(path: Path) -> str | None:
    try:
        return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None

_DRAFT_EVIDENCE_UNAVAILABLE = "The build did not produce a current, verifiable editable draft."
_RELEASE_PACKAGE_UNAVAILABLE = "The build did not produce a current, verifiable board package."


def _draft_file_id(s: os.stat_result) -> tuple[int, int, int, int, int]:
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("draft input is not a regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _draft_stamp(path: Path) -> tuple[int, int, int, int, int]:
    return _draft_file_id(path.stat())


@lru_cache(maxsize=32)
def _draft_source_members(archive: Path, stamp: tuple, stem: str, operating_notes: bool) -> tuple[str, ...]:
    """Accept only the source-file classes the draft producer packages."""
    notice = "DRAFT-NOT-FOR-FABRICATION.txt"
    required = {
        f"{stem}.kicad_pcb", f"{stem}.kicad_sch", f"{stem}.kicad_pro",
        f"{stem}_autoplacer.json", f"{stem}.verification.receipt.json",
        f"{stem}.engineering-review.receipt.json",
    }
    if operating_notes:
        required.add("operating_interfaces.txt")
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
    names = [info.filename for info in entries]
    if len(names) != len(set(names)) or not required.union({notice}).issubset(names):
        raise ValueError("draft archive is missing required sources or has duplicates")
    for info in entries:
        name = info.filename
        path = Path(name)
        if (path.is_absolute() or path.as_posix() != name or ".." in path.parts
                or "\\" in name or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)):
            raise ValueError("invalid draft archive member")
        if len(path.parts) == 1:
            if (name in required or name in (notice, "sym-lib-table", "fp-lib-table",
                                              f"{stem}.kicad_dru", f"{stem}.usb-routing.receipt.json")
                    or path.suffix in (".kicad_sch", ".kicad_sym")):
                continue
        elif ((path.parts[0] == "3dmodels" and path.suffix in (".step", ".stp", ".wrl"))
              or (path.parts[0].endswith(".pretty") and path.suffix == ".kicad_mod")):
            continue
        raise ValueError("draft archive contains non-source data")
    return tuple(name for name in names if name != notice)


@lru_cache(maxsize=32)
def _draft_archive_matches(archive: Path, stamp: tuple, sources: tuple,
                           board: Path, provenance: Path, provenance_stamp: tuple,
                           generation: int, notice: bytes) -> bool:
    # Stamps invalidate the cache when files change independently of state.json.
    review_path = board.with_suffix(".engineering-review.receipt.json")
    verify_path = board.with_suffix(".verification.receipt.json")
    review, verify, promoted = map(_json_dict, (review_path, verify_path, provenance))
    data = board.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if (review.get("mode") != "engineering_review"
            or review.get("physical_ok") is not True
            or review.get("fabrication_approved") is not False
            or review.get("board_sha256") != digest
            or type(review.get("attempt_generation")) is not int
            or review["attempt_generation"] != generation
            or not review.get("run_id") or review["run_id"] != promoted.get("run_id")
            or review.get("run_started_at") is None
            or review["run_started_at"] != promoted.get("run_started_at")
            or promoted.get("fresh") is not True or promoted.get("source_kind") != "routed"
            or promoted.get("md5") != hashlib.md5(data).hexdigest()
            or review.get("verification_receipt") != verify_path.name
            or verify.get("ok") is not True
            or verify.get("physical_ok") is not True
            or verify.get("review_required") is not True
            or verify.get("fab_acceptable") is not False
            or verify.get("electrical_plan_sha256") != review.get("electrical_plan_sha256")
            or verify.get("board_sha256") != digest):
        return False
    with zipfile.ZipFile(archive) as z:
        with z.open("DRAFT-NOT-FOR-FABRICATION.txt") as entry:
            if entry.read(len(notice) + 1) != notice:
                return False
        for name, source, source_stamp in sources:
            if z.getinfo(name).file_size != source_stamp[2]:
                return False
            with z.open(name) as entry, source.open("rb") as original:
                for chunk in iter(lambda: original.read(1 << 20), b""):
                    if entry.read(len(chunk)) != chunk:
                        return False
                if entry.read(1):
                    return False
    return True


def _current_review_zip(root: Path | None, generation, *, state: dict | None = None
                        ) -> tuple[str, tuple[int, int, int, int, int]] | None:
    """Resolve only a physically verified draft bound to this attempt and run."""
    if root is None or type(generation) is not int:
        return None
    sj = state if state is not None else _read_state_json(root)
    arts = sj.get("artifacts")
    stem = sj.get("project_stem")
    if (not isinstance(arts, dict) or not isinstance(stem, str)
            or not stem or Path(stem).name != stem
            or arts.get("status") != "review_required" or arts.get("fab_zip")):
        return None
    architecture = sj.get("architecture")
    bench_power = isinstance(architecture, dict) and bool(architecture.get("bench_power_contract"))
    operating_notes = bench_power or (isinstance(architecture, dict)
                                      and bool(architecture.get("i2c_bus_contracts")))
    try:
        root = root.resolve()
        generated = root / "generated"

        def local(value):
            path = Path(value)
            path = path if path.is_absolute() else root / path
            if path.is_symlink():
                raise ValueError("draft artifact pointer is a symbolic link")
            path = path.resolve()
            path.relative_to(generated)
            return path

        project = local(arts["project_dir"])
        board = local(arts["routed_pcb"])
        archive = local(arts["review_zip"])
        if (project.name != stem or board != project / f"{stem}.kicad_pcb"
                or archive != project / f"{stem}_review.zip"):
            return None
        if (_json_dict(board.with_suffix(".engineering-review.receipt.json"))
                .get("electrical_plan_sha256") != _plan_binding(sj)):
            return None
        stamp = _draft_stamp(archive)
        members = _draft_source_members(archive, stamp, stem, operating_notes)
        sources = []
        for name in members:
            source = project / name
            if source.resolve() != source:
                return None
            sources.append((name, source, _draft_stamp(source)))
        provenance = board.with_suffix(".provenance.json")
        if provenance.resolve() != provenance:
            return None
        if _draft_archive_matches(archive, stamp, tuple(sources), board, provenance,
                                  _draft_stamp(provenance), generation,
                                  review_archive_notice(bench_power=bench_power)):
            return str(archive), stamp
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError,
            zipfile.BadZipFile, zlib.error):
        pass
    return None


def _adopt_review_outcome(state: dict, ws: Path, project_dir: Path | None) -> None:
    """RC 9 stops design recovery, but only evidence makes it a deliverable."""
    state["zip"] = None
    sj = _read_state_json(ws)
    statuses = _derived_statuses(ws, sj, "review_required", False) if project_dir else {}
    draft = (_current_review_zip(ws, state["attempt_generation"], state=sj)
             if project_dir and all(statuses[s] in ("done", "warning") for s in DESIGN_STAGES)
             else None)
    if draft and Path(draft[0]).parent == project_dir.resolve():
        state.update(status="review_required", ok=None, failed=False)
    else:
        state.update(status=None, ok=False, failed=True, failure_kind="draft_evidence_unavailable")


def _stream_download(stream, filename: str) -> StreamingResponse:
    def chunks():
        with stream:
            yield from iter(lambda: stream.read(1 << 20), b"")

    return StreamingResponse(chunks(), media_type="application/zip", headers={
        "Cache-Control": "private, no-store",
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
    }, background=BackgroundTask(stream.close))


@app.get("/project-draft/{project_id}/{generation}")
def download_project_draft(project_id: int, generation: int):
    """Recheck the logged-in owner, attempt and current evidence at file fetch."""
    unavailable = PlainTextResponse("Draft is no longer available.", status_code=404,
                                    headers={"Cache-Control": "private, no-store"})
    user = _current_user()
    if user is None or user.accepted_terms_version != LEGAL_VERSION:
        return unavailable
    with _ATTEMPT_LOCK:
        p = _store().get_project(project_id)
        if (p is None or p.user_id != user.id or p.status != "review_required"
                or p.attempt_generation != generation):
            return unavailable
        live = _LIVE_RUNS.get(p.id)
        job = _newest_project_job(p.id, user.id)
        root = _project_root_for(p, p.id)
        pres = _project_presentation(p, live=live, job=job,
                                     state_json=_read_state_json(root) if root is not None else {})
        path = pres["review_zip"]
        if not path:
            return unavailable
        try:
            stream = Path(path).open("rb")
        except OSError:
            return unavailable
        try:
            current = _store().get_project(project_id)
            if (_draft_file_id(os.fstat(stream.fileno())) != pres["review_stamp"]
                    or current is None or current.user_id != user.id
                    or current.status != "review_required"
                    or current.attempt_generation != generation):
                stream.close()
                return unavailable
        except (OSError, ValueError):
            stream.close()
            return unavailable

    return _stream_download(stream, Path(path).name)


def _download_review_project(project_id: int, generation: int) -> None:
    ui.download.from_url(f"/project-draft/{project_id}/{generation}")


def _open_release_archive(path: Path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")


@lru_cache(maxsize=32)
def _release_archive_matches(archive: Path, stamp: tuple, expected_hash: str, manifest_meta: tuple,
                             verification_hash: str) -> bool:
    # The checked bytes must come from the inode that the caller observed.
    with _open_release_archive(archive) as stream:
        if _draft_file_id(os.fstat(stream.fileno())) != stamp:
            return False
        if _release_stream_sha256(stream) != expected_hash:
            return False
        with zipfile.ZipFile(stream) as z:
            expected = dict(manifest_meta)
            board = Path(expected["board"])
            manifest = json.loads(z.read(f"{board.stem}/release_manifest.json"))
            if not all(manifest.get(key) == value for key, value in expected.items()):
                return False
            if ("fab_archive" in expected and manifest["files"].get(expected["fab_archive"])
                    != expected["fab_archive_sha256"]):
                return False
            verification = board.with_suffix(".verification.receipt.json").name
            for name, digest in ((board.name, expected["board_sha256"]), (verification, verification_hash)):
                if manifest["files"].get(name) != digest:
                    return False
                with z.open(f"{board.stem}/{name}") as member:
                    if _release_stream_sha256(member) != digest:
                        return False
        return _draft_file_id(os.fstat(stream.fileno())) == stamp


def _current_release_zip(root: Path | None, generation
                         ) -> tuple[str, tuple[int, int, int, int, int]] | None:
    """Resolve a verified release for the current generation and current PCB."""
    if root is None or type(generation) is not int:
        return None
    archive = root / "kicraft_project.zip"
    receipt_path = archive.with_suffix(".receipt.json")
    try:
        if not _regular_file(archive) or not _regular_file(receipt_path):
            return None
        receipt = _json_dict(receipt_path)
        state = _read_state_json(root)
        schema = receipt.get("schema_version")
        stem = state.get("project_stem") or _read_project_stem(root)
        if not stem or Path(stem).name != stem or receipt.get("board") != f"{stem}.kicad_pcb":
            return None
        manifest_keys = ["schema_version", "board", "board_sha256"]
        if schema == 2:
            kind = receipt.get("kind")
            if (kind not in ("build", "manual_route")
                    or type(receipt.get("attempt_generation")) is not int
                    or receipt["attempt_generation"] != generation
                    or receipt.get("electrical_plan_sha256") != _plan_binding(state)):
                return None
            project_dir = _current_attempt_project_dir(root, generation, kind)
            if (project_dir is None
                    or receipt.get("project_dir") != project_dir.relative_to(root.resolve()).as_posix()):
                return None
            manifest_keys.extend(("attempt_generation", "kind", "project_dir", "run_id",
                                  "electrical_plan_sha256", "fab_archive", "fab_archive_sha256"))
        elif schema == 1:
            # Historical releases already hash the archive and board. Their
            # directory must identify the attempt; do not infer a new manual
            # generation from a receipt that predates generation binding.
            project_dir = _current_attempt_project_dir(root, generation, "build")
            if project_dir is None and generation == 0:
                legacy = root.resolve() / "generated" / stem
                discovered = _discover_generated_dir(root)
                if discovered is not None and discovered.resolve() == legacy:
                    project_dir = legacy
            if project_dir is None:
                return None
        else:
            return None
        board = project_dir / receipt["board"]
        verification_path = board.with_suffix(".verification.receipt.json")
        if not (_regular_file(board) and _regular_file(verification_path)):
            return None
        digest = _release_file_digest(board)
        data = verification_path.read_bytes()
        verification = json.loads(data)
        if (receipt.get("archive") != archive.name or receipt.get("board_sha256") != digest
                or verification.get("board_sha256") != digest
                or verification.get("fab_acceptable") is not True
                or verification.get("physical_ok") is False):
            return None
        if schema == 2:
            fab_name = receipt.get("fab_archive")
            provenance_path = board.with_suffix(".provenance.json")
            if (not isinstance(fab_name, str) or not fab_name or Path(fab_name).name != fab_name
                    or not _regular_file(provenance_path)
                    or verification.get("run_id") != receipt.get("run_id")
                    or not _release_attempt_evidence(
                        root, board, generation, kind, board_hash=digest,
                        promoted=_json_dict(provenance_path), verification=verification,
                        fab_archive=project_dir / fab_name, fab_hash=receipt["fab_archive_sha256"],
                    )):
                return None
        stamp = _draft_stamp(archive)
        if _release_archive_matches(
            archive, stamp, receipt["archive_sha256"],
            tuple((key, receipt[key]) for key in manifest_keys), hashlib.sha256(data).hexdigest(),
        ):
            return str(archive), stamp
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, EOFError,
            zipfile.BadZipFile, zlib.error):
        pass
    return None


@app.get("/project-fab/{project_id}/{generation}")
def download_project_fab(project_id: int, generation: int):
    """Open and stream the current owner's verified release, never a later path lookup."""
    unavailable = PlainTextResponse("Fabrication package is no longer available.", status_code=404,
                                    headers={"Cache-Control": "private, no-store"})
    user = _current_user()
    if user is None or user.accepted_terms_version != LEGAL_VERSION:
        return unavailable
    with _ATTEMPT_LOCK:
        p = _store().get_project(project_id)
        if (p is None or p.user_id != user.id or p.status != "ok"
                or p.attempt_generation != generation):
            return unavailable
        pres = _project_presentation(p, live=_LIVE_RUNS.get(project_id),
                                     job=_newest_project_job(project_id, user.id))
        if not (path := pres["zip_path"]):
            return unavailable
        try:
            stream = _open_release_archive(Path(path))
        except OSError:
            return unavailable
        try:
            current = _store().get_project(project_id)
            if (_draft_file_id(os.fstat(stream.fileno())) != pres["zip_stamp"]
                    or current is None or current.user_id != user.id or current.status != "ok"
                    or current.attempt_generation != generation or current.zip_path != path):
                stream.close()
                return unavailable
        except (OSError, ValueError):
            stream.close()
            return unavailable

    return _stream_download(stream, Path(path).name)


def _download_current_fab(project_id: int, generation: int, path: str) -> None:
    """A stale browser button cannot deliver an earlier attempt's fab package."""
    with _ATTEMPT_LOCK:
        user = _current_user()
        p = _store().get_project(project_id) if user else None
        if (p is not None and p.user_id == user.id and p.status == "ok"
                and p.attempt_generation == generation):
            pres = _project_presentation(p, live=_LIVE_RUNS.get(project_id),
                                         job=_newest_project_job(project_id, user.id))
            if pres["zip_path"] == path:
                ui.download.from_url(f"/project-fab/{project_id}/{generation}")
                return
    ui.notify("This fabrication package is no longer current.", color="warning")


def _stable_hash(value) -> str:
    """The evaluator's own stable-hash convention (kicraft.eval.design_acceptance)."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _verified_artifact_staleness(payload: dict, root: Path) -> str | None:
    """Why a recorded verification's hashed artifacts no longer describe this run."""
    rows = payload.get("artifacts")
    if not isinstance(rows, list) or not rows:
        return "the recorded verification hashes no artifacts"
    for row in rows:
        if not isinstance(row, dict):
            return "the recorded verification has an invalid artifact row"
        rel = row.get("path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            return "the recorded verification names a non-local artifact"
        path = root / rel
        if not path.is_file():
            return f"verified artifact {rel} is no longer on disk"
        if _file_sha256(path) != row.get("sha256"):
            return f"verified artifact {rel} changed since it was verified"
    return None


def _product_acceptance_current(payload: dict, root: Path,
                               brief: str | None) -> tuple[bool, str]:
    """(current, why-not) for an independent product-acceptance audit.

    Every check re-verifies the recorded success against the files on disk; the
    audit's own frozen-input hashes are not recomputable here, but a changed
    artifact, a changed delivered-artifact selection or a different brief makes
    the recorded success stale, and a stale success never counts.
    """
    if payload.get("schema_version") != 2:
        return False, "the recorded verification uses an unsupported schema"
    if payload.get("product_success") is not True or payload.get("errors"):
        return False, "the recorded verification does not certify successful fulfilment"
    verdicts = payload.get("obligations")
    if not isinstance(verdicts, dict) or not verdicts:
        return False, "the recorded verification carries no obligation verdicts"
    for row in verdicts.values():
        if not isinstance(row, dict) or row.get("status") != "pass" \
                or row.get("reason") is not None:
            return False, "the recorded verification has an unmet obligation"
    why = _verified_artifact_staleness(payload, root)
    if why:
        return False, why
    from kicraft.eval.product_acceptance import _artifact_inventory
    if payload.get("artifact_inventory") != _artifact_inventory(root):
        return False, "the delivered artifact selection changed since it was verified"
    if brief and (payload.get("context") or {}).get("original_brief_hash") != _stable_hash(brief):
        return False, "the recorded verification is for a different brief"
    return True, ""


def _acceptance_evidence_current(payload: dict, root: Path,
                                 brief: str | None) -> tuple[bool, str]:
    """(current, why-not) for filled acceptance evidence recorded for this run."""
    if payload.get("schema_version") != 1:
        return False, "the recorded acceptance evidence uses an unsupported schema"
    for phase in ("generation", "fabrication", "software_fulfillment"):
        record = payload.get(phase)
        if not isinstance(record, dict) or record.get("status") != "pass":
            return False, f"the recorded acceptance evidence does not verify {phase}"
    gates = payload.get("common_gates")
    if not isinstance(gates, dict) or any(gates.get(g) != "pass" for g in ("erc", "drc")):
        return False, "the recorded acceptance evidence has no passing ERC/DRC verdicts"
    results = payload.get("obligations")
    if not isinstance(results, dict) or not results:
        return False, "the recorded acceptance evidence carries no obligation results"
    for row in results.values():
        if not isinstance(row, dict) or row.get("status") != "pass":
            return False, "the recorded acceptance evidence has an unmet obligation"
    paths = (payload.get("fabrication") or {}).get("artifact_paths")
    if not isinstance(paths, list) or not paths:
        return False, "the recorded acceptance evidence names no delivered artifacts"
    for rel in paths:
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() \
                or not (root / rel).is_file():
            return False, f"the recorded acceptance evidence names a missing artifact {rel!r}"
    if brief and payload.get("brief_hash") != _stable_hash(brief):
        return False, "the recorded acceptance evidence is for a different brief"
    return True, ""


def _verified_fulfillment(root: Path, brief: str | None) -> dict:
    """Independent fulfilment verification recorded FOR THIS RUN and still current.

    The product-acceptance audit binds its result to artifact hashes. Filled
    acceptance evidence does not bind artifact contents, so it cannot certify
    that the current export is the one independently reviewed.
    """
    stale = ""
    audit = _json_dict(root / _FULFILLMENT_AUDIT_REL)
    if audit:
        ok, why = _product_acceptance_current(audit, root, brief)
        if ok:
            return {"verified": True, "carrier": "an independent product-acceptance audit",
                    "stale": None}
        stale = why
    evidence = _json_dict(root / _ACCEPTANCE_EVIDENCE_REL)
    if evidence:
        ok, why = _acceptance_evidence_current(evidence, root, brief)
        if ok:
            return {"verified": False, "carrier": None,
                    "stale": stale or "the recorded acceptance evidence does not bind artifact contents"}
        stale = stale or why
    return {"verified": False, "carrier": None, "stale": stale or None}


def _normalized_token(value) -> str:
    """Case/punctuation-insensitive identity token for part-name comparison."""
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _user_required_tokens(intent: dict, arch: dict) -> list[str]:
    """Identity tokens for parts the USER required (never a model-selected one)."""
    raw = [str(part) for part in (intent.get("named_parts") or [])]
    raw.extend(str(identity) for identity in (arch.get("protected_identities") or []))
    for row in arch.get("requirements") or []:
        if isinstance(row, dict) and row.get("exact_part"):
            raw.append(str(row["exact_part"]))
    return [token for token in (_normalized_token(item) for item in raw) if token]


def _deviation_consent(questions, wanted: str, got: str) -> str | None:
    """The recorded user answer that approves substituting `wanted`, or None.

    A ledger entry or a default is not consent. Require an affirmative answer to
    a question that identifies both parts and asks about the substitution; a
    denial or an unrelated answer must never promote an export's assurance.
    """
    tokens = [_normalized_token(wanted), _normalized_token(got)]
    if not all(tokens):
        return None
    for question in questions or []:
        if not isinstance(question, dict):
            continue
        answer = str(question.get("answer") or "").strip()
        text = str(question.get("text") or "")
        if not re.match(r"^(?:yes|approve|approved|agree|agreed)\b", answer, re.I):
            continue
        if re.search(r"\b(?:no|not|never|don't|do not|reject)\b", answer, re.I):
            continue
        if not re.search(r"\b(?:use|replace|substitut\w*|alternative|instead|swap)\b",
                         text, re.I):
            continue
        haystack = _normalized_token(f"{text} {answer}")
        if all(token in haystack for token in tokens):
            return answer
    return None


def _project_assurance(*, status: str, derived: dict, signals: dict) -> dict:
    """The honest assurance reading of one project, from its own persisted evidence.

    Levels, strongest first:

    ``verified``         a CURRENT independent verification of this exact export
    ``generated``        a completed, fabrication-gate-clean export with no
                         recorded review gap -- still not independently verified
    ``review_required``  design committed, but recorded gaps must be reviewed
    ``limited``          a recorded requirement KiCraft could not realize
    ``partial``          build failed/exhausted, or the design never completed
    ``clarification``    waiting on the user's answer
    ``working``          work in flight (no assurance claim yet)
    ``none``             nothing to assess

    ``stale_preview`` is True when board artifacts exist that the CURRENT accepted
    design no longer matches (an upstream edit invalidated them, or the attempt
    that produced them failed): those artifacts stay on disk as history but are
    never presented as this design's delivery.
    """
    sj = signals.get("state") or {}
    ss = signals.get("stage_status") or {}
    arts = sj.get("artifacts") or {}
    intent = sj.get("intent") or {}
    spec = sj.get("functional_spec") or {}
    arch = sj.get("architecture") or {}
    bom = sj.get("bom") or {}
    questions = [q for q in (sj.get("open_questions") or []) if isinstance(q, dict)]
    gate = signals.get("build_gate") or {}
    flow = signals.get("fulfillment") or {}
    design_complete = all(derived.get(s) in ("done", "warning") for s in DESIGN_STAGES)
    artifacts_present = bool(
        signals.get("sheets") or signals.get("pcb") or signals.get("zip_ok"))

    evidence: list[str] = []
    assumptions: list[str] = []
    limitations: list[str] = []
    auto_actions: list[str] = []
    # A gap that must be resolved by a human (consent, a blocking finding, a
    # broken verification) or by the design itself. Advisories alone do not block
    # verification -- they are recorded properties the export did not prove.
    blocking_notes: list[str] = []

    def limit(note: str, *, blocking: bool = False) -> None:
        limitations.append(note)
        if blocking:
            blocking_notes.append(note)

    from kicraft.design.qwiic import QWIIC_FAMILIES

    has_qwiic = any(isinstance(row, dict) and row.get("family") in QWIIC_FAMILIES
                    for row in arch.get("requirements") or ())
    has_bench_power = bool(arch.get("bench_power_contract"))
    if has_qwiic or has_bench_power:
        facts = []
        if (sj.get("wiring_complete") is not False and bom.get("connections")
                and (arch.get("i2c_bus_contracts") or has_bench_power)):
            from kicraft.design.models import ConversationState
            from kicraft.design.synthesis.interface_facts import reviewed_interface_facts

            try:
                state = ConversationState(architecture=arch, bom=bom)
            except ValueError:
                pass  # old or incomplete state is not current operating evidence
            else:
                facts = reviewed_interface_facts(state)
        if has_qwiic:
            qwiic = [fact for fact in facts if fact["kind"] == "qwiic" and fact["notes"]]
            if qwiic:
                for fact in qwiic:
                    assumptions.extend(f"Qwiic {fact['ref']}: {note}" for note in fact["notes"])
            else:
                assumptions.append(
                    "Qwiic operating limits are unproven without a bus contract verified against wiring."
                )
        if has_bench_power:
            bench = next((fact for fact in facts if fact["kind"] == "power_input" and fact["notes"]), None)
            if bench:
                evidence.append(f"Bench power {bench['ref']}: fitted parts and shared supply/return verified against wiring.")
                assumptions.extend(f"Bench power {bench['ref']}: {note}" for note in bench["notes"])
                limit("Bench power is engineering review only: startup, load transients and thermal operation "
                      "have not been measured. No assembly or fabrication authorization.")
            else:
                limit("Bench power operating limits are unproven without the contract verified against wiring.")

    committed = [s for s in DESIGN_STAGES if derived.get(s) in ("done", "warning")]
    if design_complete:
        evidence.append("All five design stages committed")
    elif committed:
        evidence.append("Committed stages: "
                        + ", ".join(_activity.stage_label(s) or s for s in committed))

    # Recorded assumptions/defaults. An assumption or auto-defaulted answer is
    # what KiCraft decided, never what the user approved.
    for label, rows in (
        ("Intent", intent.get("assumptions")),
        ("Functional spec", spec.get("assumptions")),
        ("Architecture", arch.get("assumptions")),
        ("BOM", bom.get("assumptions")),
    ):
        for line in rows or []:
            text = str(line).strip()
            if not text or advisory_code(text):
                continue  # advisories are reported below, as recorded gaps
            assumptions.append(f"{label}: {text}")

    # Advisory findings: properties the derivation could not prove about an
    # otherwise buildable design (kicraft.design.advisories is the one reader).
    for row in arch.get("advisories") or []:
        if isinstance(row, dict) and row.get("code"):
            limit(f"Advisory {row['code']}: {row.get('message') or ''}".strip())
    for line in bom.get("assumptions") or []:
        if advisory_code(line):
            limit(str(line).strip())

    declared = [str(name) for name in (arch.get("declared_interfaces") or [])]
    if declared:
        limit("Pin functions declared by the model for parts no reviewed recipe covers "
              "(not independently verified): " + ", ".join(declared))
    unresolved = [str(name) for name in (arch.get("unresolved_requirement_ids") or [])]
    if unresolved:
        limit("Requirements outside reviewed circuit-recipe coverage (including deterministic primitive lowering): "
              + ", ".join(unresolved))

    # Part substitutions: a required part keeps its own consent requirement; a
    # model-selected part's automatic alternative is reported as an action, not
    # as a limitation.
    required_tokens = _user_required_tokens(intent, arch)
    deviations: list[dict] = []
    for row in bom.get("substitutions") or []:
        if not isinstance(row, dict):
            continue
        wanted, got = str(row.get("wanted") or ""), str(row.get("got") or "")
        reason = str(row.get("reason") or "")
        token = _normalized_token(wanted)
        required = bool(token) and any(
            other and (other in token or token in other) for other in required_tokens)
        consent = _deviation_consent(questions, wanted, got)
        deviations.append({"wanted": wanted, "got": got, "reason": reason,
                           "required": required, "consent": consent})
        if required and consent is None:
            limit(f"Change to a required part with no recorded user approval: "
                  f"{wanted} → {got}" + (f" ({reason})" if reason else ""), blocking=True)
        elif required:
            evidence.append(
                f"User-approved change to a required part: {wanted} → {got} "
                f"(recorded answer: {consent})")
        else:
            auto_actions.append(
                f"Chose an available alternative automatically: {wanted} → {got}"
                + (f" ({reason})" if reason else ""))

    # Auto-defaulted questions: recorded, and explicitly not consent.
    for question in questions:
        default = str(question.get("default_applied") or "").strip()
        answered = bool(str(question.get("answer") or "").strip())
        if default and not answered and not question.get("reconcile_target"):
            auto_actions.append(
                f"Defaulted a cosmetic choice automatically: "
                f"{question.get('text') or ''} → {default}")

    # Build/verification evidence: the routed-board verdict, the synthesis checks
    # and the recorded independent verification (if any).
    if gate:
        if gate.get("fab_acceptable") is True:
            counts = ", ".join(f"{gate.get(key, 0)} {key}"
                               for key in ("shorts", "unconnected", "courtyard", "keepout"))
            evidence.append(f"Routed-board fabrication gate passed ({counts})")
        else:
            reasons = ", ".join(str(r) for r in (gate.get("reasons") or [])[:4])
            limit("The routed board is not fabrication-acceptable"
                  + (f": {reasons}" if reasons else ""), blocking=True)
    elif design_complete and signals.get("zip_ok"):
        limit("No routed-board fabrication gate is recorded for this export",
              blocking=True)
    for warning in gate.get("warnings") or []:
        limit(f"Fabrication caution: {warning}")
    synth_check = signals.get("synth_check") or {}
    if synth_check:
        if str(synth_check.get("status")) == "ok":
            evidence.append("Synthesis checks passed")
        else:
            failures = ", ".join(str(name) for name in (synth_check.get("failed_checks") or []))
            limit("Synthesis checks did not pass"
                  + (f": {failures}" if failures else ""), blocking=True)
    if design_complete and signals.get("zip_ok") and not synth_check:
        limit("No synthesis-check summary is recorded for this export", blocking=True)

    review_state = _electrical_review_state(sj)
    if design_complete and review_state != "complete":
        detail = " (coverage unknown)" if review_state == "unknown" else ""
        limit(f"Electrical review incomplete{detail}; circuit review is unverified",
              blocking=True)
    elif review_state == "complete":
        evidence.append("Electrical review completed with complete evidence")


    findings = [f for f in (signals.get("review_findings") or []) if isinstance(f, dict)]
    blockers = [f for f in findings if str(f.get("severity")) == "blocker"]
    if blockers:
        limit(f"Electrical review recorded {len(blockers)} blocker(s) the pipeline did not clear; "
              "each needs a human review before fabrication", blocking=True)

    # Durable findings remain blockers. Only explicit library/resource
    # diagnostics establish a capability limit; compiler/input/procurement
    # failures do not prove that the user's requirement is unsupported.
    capability: list[str] = []
    for stage in (*DESIGN_STAGES, "electrical_review"):
        entry = ss.get(stage)
        if not isinstance(entry, dict):
            continue
        if stage == "electrical_review" and review_state != "complete":
            # Missing review evidence is a capability gap, not a circuit finding.
            continue
        label = _activity.stage_label(stage) or stage
        if entry.get("repair_required") or entry.get("semantic_clean") is False:
            limit(f"{label}: committed with findings that still need review", blocking=True)
        for diagnostic in entry.get("diagnostics") or []:
            if not isinstance(diagnostic, dict):
                continue
            severity = str(diagnostic.get("severity") or "")
            if severity not in ("repair_required", "fab_gate"):
                continue
            detail = (f"{diagnostic.get('code') or 'finding'}: "
                      f"{diagnostic.get('message') or 'a required property could not be established'}")
            scope = (f" (requirement {diagnostic['requirement_id']})"
                     if diagnostic.get("requirement_id") else "")
            if entry.get("ok") is False:
                finding_codes = {
                    str(diagnostic.get("code") or ""),
                    *(str(finding.get("code") or "")
                      for finding in diagnostic.get("findings") or []
                      if isinstance(finding, dict)),
                }
                if any(code == "unknown_part_refused" or code.startswith("unavailable_recipe_")
                       for code in finding_codes):
                    capability.append(f"{label}: {detail}{scope}")
                limit(f"{label} stopped on: {detail}{scope}", blocking=True)
            else:
                limit(f"{label}: {detail}{scope}", blocking=True)
        if entry.get("fab_safe") is False:
            limit(f"{label}: recorded as not fabrication-safe", blocking=True)

    # A recorded verification that no longer matches this export.
    if flow.get("stale"):
        limit(f"Recorded independent verification is stale: {flow['stale']}", blocking=True)

    # Build-recovery history (RecoveryPolicy's durable stage_status entry).
    recovery = ss.get("build_recovery") if isinstance(ss.get("build_recovery"), dict) else {}
    # USB proof failures belong to the synthesis issue (or earlier history),
    # not a second, supposedly successful recovery action in assurance.
    recovery_events = [
        e for e in recovery.get("recovery_events") or []
        if isinstance(e, dict)
        and (e.get("outcome") == "applied" or not any(
            _activity.is_usb_diagnostic(row) for row in e.get("diagnostics") or ()))
    ]
    for event in recovery_events:
        action = str(event.get("action") or "")
        auto_actions.append(
            f"Recovered automatically: {_RECOVERY_ACTION_TEXT.get(action, action or 'recovery action')}"
            f" — {event.get('reason') or ''} ({event.get('outcome') or 'unknown'})")
    recovered = any(str(event.get("outcome")) == "applied" for event in recovery_events)
    exhausted_reason = next(
        (str(event.get("reason") or "") for event in reversed(recovery_events)
         if str(event.get("outcome")) == "exhausted"), "")

    open_unanswered = [q for q in questions
                       if not str(q.get("answer") or "").strip() and not q.get("reconcile_target")]
    blocking_open = [q for q in open_unanswered if q.get("blocking", True)]
    for question in open_unanswered:
        if question in blocking_open:
            continue
        if not str(question.get("default_applied") or "").strip():
            limit("A recorded question was never answered or defaulted: "
                  f"{question.get('text') or ''}")

    verified = bool(flow.get("verified")) and design_complete
    stale_preview = artifacts_present and not design_complete
    zip_fresh = bool(signals.get("zip_ok")) and derived.get("fab") in ("done", "warning")

    if status in ("running", "retrying", "queued", "starting", "finalizing"):
        level = "working"
    elif status == "awaiting_input" or blocking_open:
        level = "clarification"
    elif not design_complete:
        level = "limited" if capability else "partial"
    elif status == "review_required":
        level = "review_required"
    elif status in ("failed", "interrupted") or not zip_fresh:
        level = "partial"
    elif capability:
        level = "limited"
    elif verified and not blocking_notes:
        level = "verified"
    elif limitations:
        level = "review_required"
    else:
        level = "generated"

    # The one line every download/status surface shows. Recorded ASSUMPTIONS and
    # automatic actions do not by themselves downgrade the label (they are
    # decisions KiCraft made and records); a recorded LIMITATION or a blocking
    # finding does, and leads the sentence.
    lead = (blocking_notes or limitations or [""])[0]
    if level == "verified":
        summary = (f"Independently verified by {flow.get('carrier')} against this exact "
                   "export. Hardware qualification is still the user's to obtain.")
        if limitations:
            summary += " Recorded, unproven properties are listed in the details."
    elif level == "generated":
        summary = ("A current, fabrication-gate-clean package exists. No independent "
                   "fulfilment verification is recorded for this export.")
    elif status == "review_required":
        summary = ("Physical verification passed for this editable draft. "
                   "USB fabrication confirmation is still required; no fabrication package was exported.")
    elif level == "review_required":
        summary = f"Generated, but review is required before fabrication: {lead}"
    elif level == "limited":
        summary = ("KiCraft stopped on a requirement it could not realize with the reviewed "
                   f"library: {capability[0] if capability else lead}. A different part, range "
                   "or board choice — or your explicit approval — may resolve it.")
    elif level == "partial":
        if stale_preview:
            summary = ("The board on disk is a preview of an earlier design and does not match "
                       "the current accepted design. Nothing here is fabrication-ready.")
        elif exhausted_reason:
            summary = (f"The build exhausted its allowed recovery and did not deliver: "
                       f"{exhausted_reason}")
        elif lead:
            summary = f"The build did not produce a current, fabrication-ready package: {lead}"
        else:
            summary = "The build did not produce a current, fabrication-ready package."
    elif level == "clarification":
        summary = "The design is waiting on your answer before it can continue."
    elif level == "working":
        summary = "Work is in progress; no assurance claim is made yet."
    else:
        summary = "No design evidence is available for this project yet."

    if recovered and level in ("verified", "generated", "review_required"):
        applied = next((str(event.get("action") or "") for event in recovery_events
                        if str(event.get("outcome")) == "applied"), "")
        summary += (" It was recovered automatically after a recorded failure ("
                    f"{_RECOVERY_ACTION_TEXT.get(applied, applied or 'recovery action')}); "
                    "see the actions below.")

    def _capped(lines: list[str]) -> list[str]:
        if len(lines) <= _MAX_ASSURANCE_LINES:
            return lines
        return [*lines[:_MAX_ASSURANCE_LINES],
                f"… {len(lines) - _MAX_ASSURANCE_LINES} more recorded item(s) in state.json"]

    label, color = _ASSURANCE_LEVELS[level]
    return {
        "level": level,
        "label": label,
        "color": color,
        "summary": summary,
        "evidence": _capped(evidence),
        "assumptions": _capped(assumptions),
        "limitations": _capped(limitations),
        "auto_actions": _capped(auto_actions),
        "capability": _capped(capability),
        "deviations": deviations,
        "recovered": recovered,
        "exhausted_reason": exhausted_reason,
        "stale_preview": stale_preview,
        "verified_export": level == "verified",
    }


def _project_field(p, name: str, default=None):
    """One project attribute, from a `Project` row or a plain dict (the public
    browse/search rows are dicts)."""
    if isinstance(p, dict):
        return p.get(name, default)
    return getattr(p, name, default)


def _project_display_name(p, stem: str | None = None) -> str:
    """The presentation name of a project row (see activity.project_title).

    `stem` lets a caller pass a more current identity (the live run's stem or the
    committed on-disk one) than the database column holds.
    """
    return _activity.project_title(
        _project_field(p, "brief"),
        stem if stem is not None else _project_field(p, "project_stem"),
        board_code=_project_field(p, "board_code"),
        project_id=_project_field(p, "id"),
    )


def _project_root_for(p, pid) -> Path | None:
    """A project's durable root: its recorded dir_path, else the owned directory
    `projects_dir/<uid>/<pid>` when that exists (a legacy row can lose dir_path
    while the directory survives). Never created on read."""
    dir_path = getattr(p, "dir_path", None)
    if dir_path:
        return Path(dir_path)
    uid = getattr(p, "user_id", None)
    if uid and pid:
        candidate = _store().projects_dir / str(uid) / str(pid)
        if candidate.is_dir():
            return candidate
    return None


def _resolve_stem(p, live, signals: dict) -> str | None:
    """The project's identity, most-current source first: the live run's stem,
    then the committed on-disk stem, then the database row's."""
    if live is not None and live.get("stem"):
        return str(live["stem"])
    if signals.get("stem"):
        return str(signals["stem"])
    stem = getattr(p, "project_stem", None)
    return str(stem) if stem else None


def _issue(*, severity, stage, code, message, evidence=()) -> dict:
    return {
        "severity": severity,
        "stage": stage,
        "code": str(code or ""),
        "message": str(message or ""),
        "evidence": [str(item) for item in evidence],
    }


def _merge_issues(*groups, failure: dict | None = None) -> list[dict]:
    """Deduplicate issues by stage, code, message and evidence."""
    has_typed_failure = _activity.is_usb_diagnostic((failure or {}).get("diagnostic"))
    out: list[dict] = []
    index: dict[tuple, int] = {}
    for group in groups:
        for issue in group or []:
            if not isinstance(issue, dict):
                continue
            if has_typed_failure and issue.get("code") == "build_failed":
                continue  # a queue exit code adds nothing to the typed cause
            key = (issue.get("stage"), issue.get("code"), issue.get("message"),
                   tuple(issue.get("evidence") or []))
            if key in index:
                out[index[key]] = issue
            else:
                index[key] = len(out)
                out.append(issue)
    return out


def _durable_issues(signals: dict, derived: dict, *, failure: dict | None = None) -> list[dict]:
    """Findings a project's durable artifacts still carry, most specific first.

    Committed-with-findings is a warning, not a failed design; a fabrication
    blocker or a failed verification is an error. Deduplicated by
    stage+code+evidence, and scoped to what the CURRENT artifacts say -- an
    earlier rejected candidate is history, not an open blocker. A stage that
    already carries a concrete finding does not also get the generic "did not
    complete" marker."""
    concrete = _activity.build_failure_issues(_presentation_failure(signals, failure))
    stages_with_concrete_error = {issue["stage"] for issue in concrete}
    stopped_before_emission = "synthesize" in stages_with_concrete_error
    review_state = _electrical_review_state(signals.get("state") or {})
    if review_state != "complete" and (
        "electrical_review" in (signals.get("stage_status") or {})
        or all(derived.get(stage) in ("done", "warning") for stage in DESIGN_STAGES)
    ):
        detail = " (coverage unknown)" if review_state == "unknown" else ""
        concrete.append(_issue(severity="warning", stage="electrical_review",
                               code="electrical_review_incomplete",
                               message=f"Electrical review incomplete{detail}"))
    for stage, entry in (signals.get("stage_status") or {}).items():
        if not isinstance(entry, dict):
            continue
        if stage == "electrical_review" and review_state != "complete":
            continue
        diagnostics = list(entry.get("diagnostics") or [])
        if isinstance(entry.get("diagnostic"), dict):
            diagnostics.append(entry["diagnostic"])
        for diagnostic in diagnostics:
            if not isinstance(diagnostic, dict):
                continue
            if stage == "build_recovery" and _activity.is_usb_diagnostic(diagnostic):
                continue  # ownership/history ledger, not a second open issue
            raw_sev = str(diagnostic.get("severity") or "").lower()
            severity = ("error" if entry.get("ok") is False or
                        raw_sev in ("fab_gate", "error", "blocker") else
                        "info" if raw_sev in ("info", "note") else "warning")
            findings = _activity.diagnostic_issues(stage, diagnostic, severity=severity)
            if findings and severity == "error":
                stages_with_concrete_error.add(str(stage))
            concrete.extend(findings)
        if entry.get("ok") is False and str(stage) not in stages_with_concrete_error:
            detail = (_activity.human_failure_text(entry.get("schema_error"))
                      or _activity.human_failure_text(entry.get("errors"))
                      or _activity.human_failure_text(entry.get("error")))
            if detail:
                stages_with_concrete_error.add(str(stage))
                concrete.append(_issue(severity="error", stage=stage,
                                       code=entry.get("failure_kind") or "stage_failed",
                                       message=detail))
        if entry.get("ok") is not False and (entry.get("repair_required") or entry.get("semantic_clean") is False):
            concrete.append(_issue(
                severity="warning", stage=stage, code="committed_with_findings",
                message=f"{_activity.stage_label(stage) or stage} committed with findings",
            ))
    for legacy_failure in (() if stopped_before_emission else signals.get("synth_failures") or ()):
        stages_with_concrete_error.add("synthesize")
        concrete.append(_issue(
            severity="error", stage="synthesize", code="synthesis_check",
            message=str(legacy_failure)))
    for error in (() if stopped_before_emission else signals.get("pcb_errors") or ()):
        if not isinstance(error, dict):
            continue
        stage = str(error.get("stage") or "place_route")
        stages_with_concrete_error.add(stage)
        concrete.append(_issue(
            severity="error" if error.get("severity") != "warning" else "warning",
            stage=stage,
            code=error.get("code") or error.get("kind") or "pcb_error",
            message=error.get("message") or error.get("explanation") or "PCB error",
            evidence=error.get("refs") or error.get("nets") or [],
        ))
    for finding in signals.get("review_findings") or []:
        if not isinstance(finding, dict):
            continue
        raw_sev = str(finding.get("severity") or "note").lower()
        concrete.append(_issue(
            severity="error" if raw_sev == "blocker" else
            "warning" if raw_sev == "warning" else "info",
            stage="electrical_review",
            code=f"review_{raw_sev}",
            message=finding.get("issue") or finding.get("area") or "review finding",
            evidence=[finding.get("suggestion")] if finding.get("suggestion") else [],
        ))
    for warning in (() if stopped_before_emission else signals.get("build_warnings") or ()):
        concrete.append(_issue(
            severity="warning", stage="fab",
            code="build_warning", message=str(warning)))
    generic = [
        _issue(severity="error", stage=stage, code="stage_failed",
               message=f"{_activity.stage_label(stage) or stage} did not complete")
        for stage, state in (derived or {}).items()
        if state == "failed" and str(stage) not in stages_with_concrete_error
        and not (stage == "electrical_review" and review_state != "complete")
    ]
    return concrete + generic


def _relevant_stage(derived: dict, act: dict, *, failing: bool = False) -> str | None:
    """The stage a presentation should foreground: the failure's stage when there
    is one, else the failed stage, else the last completed one, else the next
    pending one."""
    failure = act.get("failure") or {}
    if failing and failure.get("stage"):
        return failure["stage"]
    if act.get("stage"):
        return act["stage"]
    order = _activity.stage_order()
    for key in order:
        if derived.get(key) == "failed":
            return key
    last_done = None
    for key in order:
        if derived.get(key) in ("done", "warning"):
            last_done = key
    if last_done:
        return last_done
    for key in order:
        if derived.get(key) == "pending":
            return key
    return None


# The activity reducer's own terminal markers (activity.reduce_activity): they say
# THAT a run ended, never why, so they are not a cause for the detail line.
_GENERIC_TERMINAL_LINES = ("Run stopped", "Run was interrupted", "Run finished")


def _is_bare_stage_statement(text) -> bool:
    """Whether the text is just ``<Stage> failed``: it names the stage but says
    nothing about why, so a specific recorded offender should outrank it."""
    body = str(text or "").strip()
    if not body:
        return True
    if body == "Stage failed":
        return True
    return any(body == f"{_activity.stage_label(stage)} failed"
               for stage in _activity.stage_order())


def _headline_for(status: str, stage: str | None, act: dict, issues=()) -> str:
    """The one-line statement of what is happening / what happened."""
    label = _activity.stage_label(stage)
    if status in ("running", "starting"):
        return _activity.stage_activity(stage) if stage else "Starting the design run"
    if status == "retrying":
        return f"Retrying {label}" if label else "Retrying the current stage"
    if status == "queued":
        return "Queued for board build"
    if status == "awaiting_input":
        return "Waiting for your answer"
    if status == "finalizing":
        return "Finalizing the board build"
    if status == "review_required":
        return "Draft ready — USB fabrication confirmation needed"
    if status == "complete":
        return "Generation complete"
    if status == "complete_with_warnings":
        return "Generation complete, with cautions"
    if status == "stale":
        return "Stale preview: the board on disk is not this design's delivery"
    if status == "failed":
        failure = act.get("failure") or {}
        if failure.get("message"):
            return str(failure["message"])
        # No statement of its own: the concrete finding names the cause far better
        # than "this stage did not complete" does.
        concrete = _first_evidence_issue([i for i in issues or ()
                                          if i.get("severity") == "error"])
        if concrete and concrete != f"Build stopped during {label}":
            return concrete
        return f"Build stopped during {label}" if label else "The run stopped"
    if status == "interrupted":
        return "Run was interrupted"
    if status == "unavailable":
        return "Files unavailable"
    return "No saved activity is available for this run"


def _plan_from(status: str, derived: dict, signals: dict) -> str | None:
    """The single action a surface should offer, from actual prerequisites.

    "Recoverable" means the workspace holds something to resume or rebuild from --
    a committed state, produced artifacts, a package, or a recorded attempt. A
    directory that exists but was never written to is NOT recoverable: the honest
    action there is to start over from the brief."""
    recoverable = bool(signals.get("state")) or bool(signals.get("generated")) \
        or bool(signals.get("zip_ok")) or bool(signals.get("history"))
    # A design stage that FAILED -- or one still parked on an unanswered question
    # -- is design work still owed: re-driving it is the one action that can
    # finish the design. Counting only never-started stages made the LAST stage
    # (wiring) failing read as "design finished", which offered Rebuild board for
    # a design that was never committed to be built.
    design_left = any(derived.get(key) in ("pending", "failed", "parked")
                      for key in DESIGN_STAGES)
    if status == "awaiting_input":
        return "answer"
    if status in ("complete", "complete_with_warnings"):
        return "download"
    if status == "review_required":
        return "download_review"
    if status == "stale":
        # The artifacts on disk are not this design's delivery: finish (or rebuild
        # from) the current design state before any download is offered again.
        if not recoverable:
            return "new_from_brief"
        return "continue" if design_left else "rebuild"
    if status in ("failed", "interrupted"):
        if recoverable:
            return "continue" if design_left else "rebuild"
        return "new_from_brief"
    if status == "unavailable":
        return "rebuild" if recoverable else "new_from_brief"
    if status in ("running", "queued", "finalizing", "starting", "retrying"):
        return None
    return "support"


def _project_presentation(p, *, live=None, job=None, activity=None,
                          state_json=None, signals=None) -> dict:
    """One truthful reading of a project, for the list and the workspace.

    Precedence, in order:
      1. A genuinely running live attempt owns its activity; an active queue job
         is genuine work too. A NEW attempt resets an old terminal presentation,
         and a stale (non-running) live dict never overrides a terminal DB
         outcome.
      2. A parked live/DB run with outstanding questions is `awaiting_input` --
         never running, never green. A queued job is `queued`; a running job is
         running; a finished job whose project row has not caught up is
         `finalizing`.
      3. Otherwise the durable DB/run outcome and the artifact-derived stage
         facts win over historical events: `ok` plus a valid current package is
         Complete (with warnings when the current build carries them); a missing
         package on an `ok` legacy row is "Files unavailable" with Rebuild,
         never a false Download.
      4. A `running` row with neither a live attempt nor an unfinished build job
         is Interrupted. An interrupted historical event never defeats a newer
         active attempt.
      5. Completion is never inferred from silence, elapsed time, a created PCB
         file, or the mere existence of a zip.

    `status` is presentation-only (see :data:`activity.PRESENTATION_STATUSES`);
    the durable DB status is untouched. `action` names the single affordance to
    to offer -- `answer|continue|rebuild|revalidate|download|download_review|open|new_from_brief|support|None`
    -- and the handlers stay in this module.
    """
    pid = getattr(p, "id", None)
    root = _project_root_for(p, pid)
    sig = signals if signals is not None else (
        _project_signals(root) if root is not None else dict(_EMPTY_SIGNALS))
    sj = state_json if state_json is not None else (sig.get("state") or {})
    db_status = getattr(p, "status", None) or "unavailable"
    generation = _project_field(p, "attempt_generation")
    if getattr(job, "attempt_generation", None) not in (None, generation):
        job = None  # a previous generation's queue entry cannot own this attempt
    live = live if isinstance(live, dict) else None
    act = activity if activity is not None else (
        (live.get("activity") if live else None) or {})
    if not isinstance(act, dict):
        act = {}
    # A stopped run's cause must survive two degradations: a driver's raw stdout
    # dump on the activity line, and a reopened project whose live activity is
    # gone while its transcript still names the failing stage. The durable
    # reading fills what the live one lacks, and only text a person may be shown
    # is carried into the headline, the detail, and the announcement.
    act = dict(act)
    durable = sig.get("attempt_outcome") or {}
    live_running = bool(live and live.get("running"))
    live_cause = (live or {}).get("build_cause")
    if (durable.get("run_id") and act.get("run_id")
            and not _same_attempt(durable, act["run_id"])):
        if live_running:
            durable = {}  # the latest live run may not have journaled yet
        else:
            act, live_cause = {}, None  # the page still holds the previous attempt
    if durable or live_cause:
        if not act.get("stage") and durable.get("stage"):
            act["stage"] = durable["stage"]
        durable_failure = live_cause or durable.get("failure") or {}
        if (_activity.is_usb_diagnostic(durable_failure.get("diagnostic"))
                or durable_failure.get("kind") == "release_package_unavailable"
                or durable_failure.get("retry_action") == "new_from_brief"
                or str(durable_failure.get("kind")).startswith("electrical_")):
            act.update(failure=durable_failure, stage=durable_failure["stage"], phase_status="failed")
        elif not (act.get("failure") or {}).get("message") and durable_failure:
            act["failure"] = durable_failure
        elif durable_failure.get("message") and _is_bare_stage_statement(
                (act.get("failure") or {}).get("message")):
            # "BOM failed" says WHICH stage stopped, not which rule refused it:
            # the offender sentence the transcript recorded is the actionable one.
            act["failure"] = {**act["failure"], "message": durable_failure["message"]}
    failure = dict(act.get("failure") or {})
    if failure:
        failure["message"] = _activity.human_failure_text(failure.get("message"))
        act["failure"] = failure
    act["last_activity"] = _activity.human_failure_text(act.get("last_activity"))
    live_parked = bool(live and live.get("awaiting_input"))
    live_failed = bool(live and live.get("ok") is False and live.get("done"))
    job_status = getattr(job, "status", None)
    job_active = job_status in ("queued", "running")
    zip_ref = getattr(p, "zip_path", None)
    package = Path(zip_ref) if zip_ref else None
    artifact_dir = sig.get("generated")
    manual_route = ((getattr(job, "kind", None) == "manual_route"
                     and getattr(job, "attempt_generation", None) == generation)
                    or (live_running and live.get("attempt_generation") == generation
                        and act.get("mode") == "manual_route"))
    older_generation = (
        root is not None and artifact_dir and isinstance(generation, int)
        and generation > 0 and not manual_route
        and Path(artifact_dir).parent != root / "generated" / f"attempt-{generation}")
    current_release = (
        _current_release_zip(root, generation)
        if (db_status == "ok" and not live_running and not job_active
            and root is not None and package == root / "kicraft_project.zip" and sig["pcb"])
        else None
    )
    package_ok = current_release is not None

    derived = _derived_statuses(
        root, sj, db_status, package_ok and not older_generation,
        signals=sig, failure=failure)

    if db_status == "failed" and str(failure.get("kind")).startswith("electrical_"):
        # Accepted slots can survive a refusal. Show where THIS attempt stopped,
        # not the success of a previously delivered board.
        if failure.get("stage") in derived:
            derived[failure["stage"]] = "failed"
        if older_generation:
            derived.update(synthesize="pending", place_route="pending", fab="pending")

    status = db_status
    detail = act.get("last_activity") or ""
    if detail in _GENERIC_TERMINAL_LINES:
        detail = ""  # a terminal marker is not a cause: fall through to the finding
    issues = _merge_issues(_durable_issues(sig, derived, failure=failure),
                           act.get("issues") or [], failure=failure)
    concrete_error_stages = {i.get("stage") for i in issues
                             if i.get("severity") == "error"
                             and i.get("code") != "stage_failed"}
    issues = [i for i in issues if not (i.get("code") == "stage_failed"
              and i.get("stage") in concrete_error_stages)]
    last_event_at = act.get("last_event_at")
    stage = act.get("stage")
    download_ready = False

    if live_running:
        # 1. Real work in this process: report the attempt as it actually is.
        local_step = _activity.active_local_work_text(act)
        phase = act.get("phase_status")
        if phase == "starting" and not act.get("started_at"):
            status = "starting"
        elif phase in ("queued", "awaiting_input", "failed"):
            status = phase
        else:
            status = "retrying" if not local_step and _retrying(act) else "running"
            detail = local_step or detail
        if status == "failed":
            stage = _relevant_stage(derived, act, failing=True)
    elif live_parked:
        status = "awaiting_input"
        stage = stage or _question_stage(live)
    elif job_active:
        status = "queued" if job_status == "queued" else "running"
        stage = stage or ("fab" if job_status == "running" else None)
    elif job_status == "done" and db_status == "running":
        status = "finalizing"
        stage = "place_route" if getattr(job, "rc", None) == REVIEW_REQUIRED_RC else stage or "fab"
    elif job_status == "failed" and db_status == "running":
        status = "failed"
        stage = stage or _relevant_stage(derived, act, failing=True)
    elif db_status == "awaiting_input":
        status = "awaiting_input"
        stage = stage or _question_stage(live) or _relevant_stage(derived, act)
    elif db_status == "ok":
        if not package_ok:
            status = "unavailable"
            stage = stage or _relevant_stage(derived, act)
            detail = detail or "This project's board or finished package is no longer available."
        elif older_generation or not all(derived.get(s) in ("done", "warning") for s in DESIGN_STAGES):
            # `ok` says an earlier attempt finished, not that the CURRENT accepted
            # design produced the artifacts on disk: an upstream edit invalidated
            # them. They stay viewable as history, never as this design's delivery.
            status = "stale"
            stage = stage or _relevant_stage(derived, act)
            detail = detail or ("A board from an earlier accepted design is on disk; "
                               "it does not match the current design state.")
        else:
            has_warnings = bool(derived.get("fab") == "warning"
                                or derived.get("place_route") == "warning"
                                or derived.get("electrical_review") == "warning"
                                or sig.get("build_warnings"))
            status = "complete_with_warnings" if has_warnings else "complete"
            stage = stage or "fab"
    elif db_status == "review_required":
        current_review = _current_review_zip(root, generation, state=sj)
        if (current_review and all(derived.get(s) in ("done", "warning")
                                   for s in DESIGN_STAGES)):
            status = "review_required"
            stage = "place_route"
            detail = "Editable source only; USB fabrication parameters require fabricator confirmation."
        else:
            status = "stale"
            stage = "place_route"
            detail = "The draft or its verification no longer matches the current attempt."
    elif db_status == "failed" or live_failed:
        status = "failed"
        stage = _relevant_stage(derived, act, failing=True)
    elif db_status == "interrupted":
        status = "interrupted"
        stage = _relevant_stage(derived, act)
    elif db_status == "running":
        # 4. A running row with no live attempt and no unfinished job at all was
        # lost (a restart before it could reach the queue, or after it finished).
        status = "interrupted"
        stage = _relevant_stage(derived, act)
    else:
        status = "unavailable"

    if not detail:
        detail = _fallback_detail(status, sig, act, issues)
    # A queued job's real position and (approximate) ETA, when a host queue
    # exists: the label says "approximate" and an unavailable average omits it.
    queue_note = ""
    if status == "queued" and job is not None:
        try:
            ahead, _depth, _running = _store().build_queue_position(job.id)
            avg = _store().avg_build_seconds()
            queue_note = "Next in queue" if ahead <= 0 else f"{ahead} ahead in queue"
            if avg:
                queue_note += f" · est. ~{_fmt_eta(avg * (ahead + 1))}"
        except Exception:  # a queue read must never break the presentation
            queue_note = ""
    if not detail:
        detail = queue_note

    headline = _headline_for(status, stage, act, issues)
    action = _plan_from(status, derived, sig)
    stopped = status in ("failed", "interrupted")
    stopped_before_emission = (stopped and failure.get("stage") == "synthesize"
                              and _activity.is_usb_diagnostic(failure.get("diagnostic")))
    if stopped_before_emission and failure.get("message"):
        detail = failure["message"]
    block_blind_retry = stopped and (
        (stopped_before_emission and not failure.get("retryable"))
        or any(issue.get("stage") == stage and issue.get("severity") == "error"
               and issue.get("code") in ("usb_contract_compiler_invariant", "usb_contract_rebuild_required")
               for issue in issues)
    )
    if block_blind_retry:
        action = "support"
    if stopped and failure.get("retry_action") == "new_from_brief":
        block_blind_retry = True
        detail = failure.get("message") or detail
        action = "new_from_brief"
    elif stopped and str(failure.get("kind")).startswith("electrical_"):
        block_blind_retry = True
        detail = failure.get("message") or detail
        action = ("revalidate" if failure["kind"] in ("electrical_inconclusive", "electrical_unavailable")
                  and sj.get("electrical_plan") else "support")
    # The honest assurance reading of this project's own evidence (see
    # _project_assurance). Derived, never stored: a reopen reads the same files
    # and reaches the same answer, and no surface may claim more than this.
    assurance_signals = (
        {**sig, "sheets": False, "pcb": False, "zip_ok": False, "fulfillment": {}}
        if stopped_before_emission else sig
    )
    assurance = _project_assurance(status=status, derived=derived, signals=assurance_signals)
    if db_status == "review_required" and status == "stale":
        assurance["stale_preview"] = True
        assurance["summary"] = ("The saved draft or its verification is stale; "
                                "it is not a current fabrication-ready delivery.")
    # A previous generation remains inspectable while a new build starts, but
    # it is not evidence for the current attempt or a current download.
    if artifact_dir and (stopped_before_emission or (older_generation and status != "review_required")):
        assurance["stale_preview"] = True
        assurance["summary"] += (" The displayed files are from an earlier build."
                                 if stopped_before_emission else
                                 " The displayed board is from an earlier attempt.")

    if status in ("complete", "complete_with_warnings"):
        # A download is offered only for the CURRENT validated package: the
        # attempt's own zip, no work in flight, and a fab stage that actually
        # produced it. Never a leftover filename discovered on disk, and never a
        # stale preview whose artifacts no longer match the accepted design.
        download_ready = (package_ok and derived.get("fab") in ("done", "warning")
                          and not assurance["stale_preview"])

    return {
        "title": _project_display_name(p, _resolve_stem(p, live, sig)),
        "attempt_generation": generation,
        "status": status,
        "stage": stage,
        "headline": headline,
        "detail": detail,
        "last_event_at": last_event_at,
        "issues": issues,
        "action": action,
        "block_blind_retry": block_blind_retry,
        "stopped_before_emission": stopped_before_emission,
        "download_ready": download_ready,
        "zip_path": zip_ref if download_ready else None,
        "zip_stamp": current_release[1] if download_ready else None,
        "review_zip": current_review[0] if status == "review_required" else None,
        "review_stamp": current_review[1] if status == "review_required" else None,
        "queue_note": queue_note,
        # What this project's evidence does and does not support: the label and
        # the recorded evidence/assumptions/limitations every surface shows next
        # to a status or a download.
        "assurance": assurance,
        "intent_assumptions": (sj.get("intent") or {}).get("assumptions") or (),
        "electrical_decisions": (sj.get("electrical_plan") or {}).get("decisions") or (),
        # The artifact-derived per-stage outcomes this reading was based on, so a
        # caller (the workspace's replay selection) can reuse it instead of
        # re-deriving.
        "derived": derived,
    }


def _retrying(act: dict) -> bool:
    """Whether the last structural thing this attempt did was a retry."""
    return (act.get("phase_status") == "running"
            and bool(act.get("last_activity"))
            and str(act.get("last_activity")).startswith("Retrying "))


def _question_stage(live) -> str | None:
    if not live:
        return None
    for question in live.get("questions") or []:
        if isinstance(question, dict) and question.get("stage"):
            return str(question["stage"])
    return None


def _questions_for_reopen(saved: dict, stage: str | None) -> list[dict]:
    """Reopen at the parked owner, not at a different question still on disk."""
    questions = [q for q in (saved.get("open_questions") or [])
                 if isinstance(q, dict) and not q.get("answer") and q.get("stage") in DESIGN_STAGES]
    if not questions:
        return []
    plan = saved.get("electrical_plan")
    if plan is not None or (saved.get('intent') and any(q['stage'] == 'intent' and q.get('material') for q in questions)):
        from .electrical_session import reviewed_user_questions

        earlier = reviewed_user_questions(saved)
        if earlier:
            return earlier[:1] if earlier[0]['stage'] == 'intent' or (
                earlier[0].get('decision_id') or ''
            ).startswith('stock:') else []
        if (plan or {}).get("pending_requirements"):
            return [q for q in questions if q["stage"] == "architecture" and q.get("blocking")][:1]
    if not any(q["stage"] == stage for q in questions):
        stage = questions[0]["stage"]
    return [q for q in questions if q["stage"] == stage]


def _fallback_detail(status: str, sig: dict, act: dict, issues=()) -> str:
    """What to say when the attempt left no activity line of its own."""
    failure = act.get("failure") or {}
    if failure.get("message"):
        return str(failure["message"])
    if status in ("failed", "interrupted"):
        # Prefer the concrete recorded evidence over a generic sentence -- and
        # never invent a cause when there is none.
        concrete = _first_evidence_issue(issues)
        if concrete:
            return concrete
    if status == "interrupted":
        if not sig.get("state") and not sig.get("generated") and not sig.get("zip_ok") \
                and not sig.get("history"):
            return "No saved activity is available for this run."
        return "The run stopped before it could report progress."
    if status == "failed":
        return "Run stopped; no detailed cause was saved."
    if status in ("complete", "complete_with_warnings"):
        return "Generation complete. Review the recorded evidence and limitations before fabrication."
    if status == "stale":
        return ("The board on disk is a preview of an earlier design and does not match "
                "the current one; continue or rebuild before downloading.")
    return ""


# Presentation status -> (Material icon, colour, accessible text). One table so
# the list and the workspace badge the same state the same way; a waiting run is
# never green, a queued one is never a failure.
_STATUS_BADGE: dict[str, tuple[str, str, str]] = {
    "starting": ("hourglass_empty", "#94a3b8", "Starting"),
    "running": ("autorenew", "#4ade80", "Running"),
    "retrying": ("restart_alt", "#fbbf24", "Retrying"),
    "queued": ("hourglass_top", "#fbbf24", "Queued for board build"),
    "awaiting_input": ("help", "#a78bfa", "Waiting for your answer"),
    "finalizing": ("hourglass_bottom", "#94a3b8", "Finalizing"),
    "complete": ("check_circle", "#4ade80", "Generated"),
    "review_required": ("warning", "#eab308", "Draft ready — USB fabrication confirmation needed"),
    "complete_with_warnings": ("warning", "#eab308", "Generated with cautions"),
    "stale": ("history_toggle_off", "#eab308", "Stale preview"),
    "failed": ("cancel", "#f87171", "Failed"),
    "interrupted": ("link_off", "#94a3b8", "Interrupted"),
    "unavailable": ("folder_off", "#94a3b8", "Files unavailable"),
}
_SEVERITY_COLOR = {"error": "#f87171", "warning": "#eab308", "info": "#94a3b8"}


def _status_badge(status: str) -> tuple[str, str, str]:
    return _STATUS_BADGE.get(status, _STATUS_BADGE["unavailable"])


def _relative_age(iso: str | None) -> str:
    """A short 'how long ago' for a timestamp, '' when there is none."""
    if not iso:
        return ""
    seconds = _iso_age_s(iso)
    if seconds < 45:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


def _workspace_assurance(assurance: dict, stage: str | None,
                         issues: list[dict]) -> dict:
    """Avoid repeating the failed stage's diagnostic outside its issue panel."""
    if not stage or not any(i.get("stage") == stage for i in issues):
        return assurance
    label = _activity.stage_label(stage) or stage
    result = dict(assurance)
    result["limitations"] = [line for line in assurance.get("limitations") or []
                             if not str(line).startswith(f"{label} stopped on: ")]
    result["capability"] = [line for line in assurance.get("capability") or []
                            if not str(line).startswith(f"{label}: ")]
    if assurance.get("level") in ("partial", "limited") and not assurance.get("stale_preview"):
        result["summary"] = "The build did not produce a current, fabrication-ready package."
    return result


def _issue_summary(issues: list[dict]) -> str:
    """One short line for a set of issues, counted by severity."""
    if not issues:
        return ""
    errors = sum(1 for i in issues if i.get("severity") == "error")
    warnings = sum(1 for i in issues if i.get("severity") == "warning")
    notes = len(issues) - errors - warnings
    parts = []
    if errors:
        parts.append(f"{errors} error{'s' if errors != 1 else ''}")
    if warnings:
        parts.append(f"{warnings} warning{'s' if warnings != 1 else ''}")
    if notes:
        parts.append(f"{notes} note{'s' if notes != 1 else ''}")
    return " · ".join(parts)


def _first_evidence_issue(issues) -> str:
    """The most concrete error message among a project's issues.

    A specific finding (a route failure, a DRC violation, a diagnostic) says far
    more than the generic "this stage did not complete" marker, so it wins."""
    generic = {"stage_failed", "build_failed"}
    for issue in issues or []:
        if issue.get("severity") == "error" and issue.get("code") not in generic \
                and issue.get("message"):
            return str(issue["message"])
    for issue in issues or []:
        if issue.get("severity") == "error" and issue.get("message"):
            return str(issue["message"])
    return ""


def _execute_claimed_job_local(ws: Path, state: dict, job_id: int, progress,
                               *, kind: str = "build") -> int:
    """Execute our own (self-claimed) job in-process: the pre-queue behavior,
    kept as the fallback for deploys without the worker unit. The 30m wall
    clock restarts at the slot-acquired marker so time spent queued for a host
    build slot is not billed against the job."""
    timeout_s = 1800.0
    cmd = job_command(kind, JOB_KIND_COMMANDS[kind], ws,
                      project_id=state.get("project_id"),
                      attempt_generation=state.get("attempt_generation"))
    if kind == "build":
        quality = _store().build_quality_for_user(state.get("user_id"))
        if quality:  # tier override (free tier -> draft); None = default
            cmd += ["--quality", quality]
    # The build self-limits at 90% of the watchdog so the layout search
    # finalizes a best-so-far board instead of being SIGKILLed mid-round with
    # zero artifacts (mirrors the standalone worker); setdefault so an
    # operator env override wins.
    env = {**os.environ}
    env.setdefault("KICRAFT_BUILD_MAX_WALL_S", f"{timeout_s * 0.9:.0f}")
    if state.get("attempt_generation") is not None:
        env["KICRAFT_ATTEMPT_GENERATION"] = str(state["attempt_generation"])
    proc = subprocess.Popen(
        cmd, cwd=str(ws), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", bufsize=1, start_new_session=True,
        env=env)
    # Watchdog thread, mirroring the standalone worker: the deadline must fire
    # even when the build goes silent (a hung KiCad Routing Tools prints nothing, so a
    # per-line check blocks in readline forever and the job stays 'running'
    # until the web process restarts).
    wd = {"deadline": time.monotonic() + timeout_s, "killed": False}

    def _watchdog() -> None:
        while proc.poll() is None:
            if time.monotonic() > wd["deadline"]:
                wd["killed"] = True
                _kill_build(proc)
                return
            time.sleep(5.0)

    threading.Thread(target=_watchdog, daemon=True).start()
    for line in proc.stdout or []:
        text = line.rstrip()
        progress({"kind": "build_log", "job_id": job_id, "text": text[:500]})
        if ACQUIRED_MARKER in text:
            wd["deadline"] = time.monotonic() + timeout_s
    rc = proc.wait()
    from kicraft.layout_history_export import recover_terminated_capture
    recover_terminated_capture(
        _current_attempt_project_dir(ws, state.get("attempt_generation"), kind),
        generation=state.get("attempt_generation"), build_rc=rc,
    )
    if wd["killed"]:
        progress({"kind": "build_log", "job_id": job_id,
                  "text": "[build exceeded 30m, killed]"})
    _store().finish_build(job_id, rc=rc)
    progress({"kind": "build_done", "job_id": job_id, "rc": rc, "ok": rc == 0,
              "review_required": rc == REVIEW_REQUIRED_RC})
    return rc


def _drive_build_queue(ws: Path, state: dict, progress, *,
                       kind: str = "build") -> int:
    """Run one deterministic job through the host build queue.

    Enqueues a build_jobs row, then drives one polling state machine:
    while 'queued' it emits queue events (position/ETA) and, when no
    standalone worker is heartbeating, self-claims the row once it
    reaches the queue head and a slot is free (FIFO across this process'
    run threads via the row order); while 'running' under the worker it
    tails the job's log file into the live event stream. A worker death
    mid-build surfaces here as the row going back to 'queued' (the
    reaper requeues it), which this loop simply handles again."""
    store = _store()
    log_path = ws / ".kicraft" / "build.log"
    # The worker APPENDS to build.log, so start tailing at the current end
    # (measured BEFORE enqueue, so no new line can be missed): from byte 0 a
    # rebuild would replay the entire previous build's log into this run's
    # event stream before the new build writes anything.
    try:
        offset = log_path.stat().st_size
    except OSError:
        offset = 0
    job_id = store.enqueue_build(
        workspace=str(ws), project_id=state.get("project_id"),
        user_id=state.get("user_id"), log_path=str(log_path), kind=kind,
        attempt_generation=state.get("attempt_generation"))
    # Announce the build WITH its job identity and log origin, so a reopened page
    # can tail the right job and never attribute an earlier build's log lines to
    # this attempt.
    progress({"kind": "build_start", "job_id": job_id, "log_offset": offset,
              **({"stage": "synthesize"} if kind == "build" else {})})
    _ACTIVE_JOBS.add(job_id)
    try:
        last_pos = None
        tail_buf = ""
        while True:
            job = store.get_build_job(job_id)
            if job is None:
                progress({"kind": "build_done", "job_id": job_id, "rc": 1, "ok": False})
                return 1
            offset, tail_buf = _drain_build_log(
                log_path, offset, tail_buf, progress, job_id=job_id)
            if job.status in ("done", "failed"):
                rc = job.rc if job.rc is not None else 1
                progress({"kind": "build_done", "job_id": job_id, "rc": rc, "ok": rc == 0,
                          "review_required": rc == REVIEW_REQUIRED_RC})
                return rc
            if job.status == "queued":
                ahead, depth, running = store.build_queue_position(job_id)
                if (not store.build_worker_alive() and ahead == 0
                        and running < max(1, slot_count())):
                    if store.claim_build(job_id, f"pid:{os.getpid()}"):
                        return _execute_claimed_job_local(
                            ws, state, job_id, progress, kind=kind)
                    continue  # lost the claim race; re-read the row
                if ahead != last_pos:
                    last_pos = ahead
                    avg = store.avg_build_seconds()
                    progress({"kind": "queue", "job_id": job_id, "position": ahead, "depth": depth,
                              "eta_s": (avg * (ahead + 1)) if avg else None})
            else:
                last_pos = None  # re-announce position if requeued later
            time.sleep(1.0)
    finally:
        _ACTIVE_JOBS.discard(job_id)


def _adopt_build_failure(state: dict, recovery: dict) -> bool:
    """Bind the callback's terminal classification before reporting the failure."""
    cause = recovery.get("cause")
    if not isinstance(cause, dict) or not _activity.is_usb_diagnostic(cause.get("diagnostic")):
        return False
    cause = _activity.sanitize_activity_event(cause, workspace=state.get("ws"))
    state.update(build_cause=cause, failure_kind=cause["kind"],
                 retryable=cause["retryable"], retry_action=cause["retry_action"],
                 pcb_ready=False, zip=None, ok=False)
    return True


def _adopt_native_refusal(state: dict, ws: Path, rc: int) -> bool:
    """Trust native authority evidence only for this attempt and process exit."""
    generation = state.get("attempt_generation")
    if type(generation) is not int or type(rc) is not int or rc == 0:
        return False
    gate = _json_dict(ws / _BUILD_GATE_REL)
    if (type(gate.get("attempt_generation")) is not int
            or gate["attempt_generation"] != generation
            or type(gate.get("rc")) is not int or gate["rc"] != rc):
        return False
    stage = gate.get("stage")
    kind = gate.get("failure_kind")
    message = _activity.human_failure_text(gate.get("message"))
    if stage not in DESIGN_STAGES or not isinstance(kind, str) or not kind.startswith("electrical_") or not message:
        return False
    state.update(failure_kind=kind, electrical_stage=stage, electrical_message=message,
                 retryable=False, retry_action=None, pcb_ready=False, zip=None, ok=False)
    return True


class _NativeBuildRefused(Exception):
    """Leave the shared recovery loop without letting it revise a refused design."""


def _run_web_build(ws: Path, state: dict, progress, *, kind: str = "build") -> int:
    rc = (_drive_build_queue(ws, state, progress) if kind == "build"
          else _drive_build_queue(ws, state, progress, kind=kind))
    if _adopt_native_refusal(state, ws, rc):
        raise _NativeBuildRefused
    return rc


def _adopt_session_outcome(state: dict, result: dict) -> bool:
    """Return whether the session can proceed to build; persist parks and failures."""
    if result["status"] == "ok":
        return True
    parked = result["status"] == "awaiting_input"
    state.update(status="awaiting_input" if parked else None, awaiting_input=parked,
                 questions=(result.get("questions") or []) if parked else [],
                 ok=None if parked else False, failure_kind=result.get("failure_kind"),
                 electrical_stage=result.get("last_stage"),
                 electrical_message=result.get("message"),
                 retryable=bool(result.get("retryable")), retry_action=result.get("retry_action"))
    return False


def _adopt_recovery_stop(state: dict, recovery: dict) -> bool:
    if (recovery["status"] == "awaiting_input"
            or (recovery["status"] == "blocked" and recovery.get("last_stage"))):
        # A stopped design redrive owns the explanation, not the older build
        # error that triggered it. Keep review-required native exits separate.
        _adopt_session_outcome(state, recovery)
        return True
    return _adopt_build_failure(state, recovery)


def _bound_design_brief(state: dict, ws: Path, saved: dict) -> str:
    """Bind the original, unmodified brief before interpretation or revalidation."""
    path = ws / "brief.txt"
    try:
        bound = path.read_bytes()
    except FileNotFoundError:
        bound = None
    brief = state.get("brief") or (bound.decode("utf-8") if bound is not None
                                   else (saved.get("intent") or {}).get("goal") or "")
    if bound is not None and bound != brief.encode("utf-8"):
        raise _BriefConflict
    if (plan := saved.get("electrical_plan")) is not None:
        from .electrical_session import digest
        if plan.get("brief") != digest(brief):
            raise _BriefConflict
    if bound is None:
        atomic_write_text(path, brief)
    return brief


class _BriefConflict(Exception):
    """An attempt cannot change the brief bound to its workspace."""


def _adopt_brief_conflict(state: dict) -> None:
    _adopt_session_outcome(state, {
        "status": "failed", "last_stage": "intent", "failure_kind": "electrical_conflict",
        "message": "This workspace is bound to a different brief. Start a new design to change it.",
        "retry_action": "new_from_brief",
    })


def _attempt_board_code(state: dict) -> str | None:
    pid = state.get("project_id")
    if not pid:
        return state.get("board_code")
    try:
        return getattr(_store().get_project(pid), "board_code", None)
    except Exception:
        return state.get("board_code")


def _adopt_required_silk_failure(state: dict, message: str) -> None:
    _adopt_session_outcome(state, {
        "status": "failed", "last_stage": "wiring", "failure_kind": "electrical_projection",
        "message": message,
    })


def _package_web_build(
    state: dict, ws: Path, pd: Path | None, *, kind: str = "build",
) -> None:
    state["zip"] = None
    try:
        state["zip"] = _zip_generated(
            ws, pd, require_board=True, generation=state["attempt_generation"], kind=kind,
        )
    except Exception as exc:
        state["failure_kind"] = "release_package_unavailable"
        _record_run_error(state, exc)
    state["ok"] = bool(state["zip"])
    if not state["ok"]:
        state["failure_kind"] = "release_package_unavailable"


def _track_project_worker(function):
    @wraps(function)
    def run(state, *args, **kwargs):
        if not state.get("project_id"):
            return function(state, *args, **kwargs)
        with active_project_worker(_store().path):
            return function(state, *args, **kwargs)
    return run


@_track_project_worker
def _rerun_build_worker(state: dict, kind: str) -> None:
    """Re-run one deterministic job (kind='manual_route': route + promote a
    saved manual layout; kind='build': full LLM-free rebuild, e.g. after a
    placement-rules edit or the Rebuild button) through the build queue,
    then refresh the persisted project.

    The outcome persists either way -- success exactly like a build, and
    failure flips the durable project to failed with the failed candidate
    board on display (no keep-the-last-good-state fallback: the user asked
    failures to be loudly inspectable in the UI, and the fab tab marks any
    earlier package stale). The build log streams to the tab and the
    walk-away email goes out via _persist_project."""
    ws = Path(state["ws"])
    pid = state.get("project_id")
    if pid:
        # The UI reserves the generation before starting this thread.
        _LIVE_RUNS[pid] = state

    try:
        # The attempt (run id, fresh journal, reduced activity) starts INSIDE the
        # protected scope, so a setup failure still reaches the terminal path.
        run_id = _start_attempt(
            state, mode="manual_route" if kind == "manual_route" else "build")

        def progress(ev):
            _record_progress_event(state, ev, run_id=run_id)

        def _run_build() -> int:
            return _run_web_build(ws, state, progress, kind=kind)

        recovery = None
        if kind == "build":
            # A user-requested rebuild shares the same build-to-design policy as
            # the initial design: the durable recovery budget lives in
            # state.json, so this cannot reset it. A manual route is the user's
            # explicit instruction and never triggers a design revision.
            saved = read_state(ws)
            brief = _bound_design_brief(state, ws, saved)
            state["brief"] = brief
            auto_default_questions = state["auto_default_questions"]
            if saved.get("electrical_plan") is not None:
                result = run_session(
                    ws, brief, DESIGN_STAGES[1:], progress=progress, run_id=run_id,
                    auto_default_questions=auto_default_questions,
                )
                if not _adopt_session_outcome(state, result):
                    return
                receipt = result["receipt"]
                refreshed = read_state(ws)
                if refreshed.get("electrical_plan") != receipt:
                    _adopt_session_outcome(state, {
                        "status": "failed", "last_stage": "architecture",
                        "failure_kind": "electrical_inconclusive",
                        "message": "The saved electrical plan changed during revalidation.",
                    })
                    return
                silk = refreshed.get("silk_plan") or {}
                board_code = _attempt_board_code(state)
                silk_status = (refreshed.get("stage_status") or {}).get("silk_plan") or {}
                if (not silk or silk_status.get("ok") is not True
                        or (board_code is not None and silk.get("board_code") != board_code)):
                    from kicraft.design.cli_app import run_silk_plan_authoring

                    outcome = run_silk_plan_authoring(
                        _state_path(ws), ws, progress, board_code=board_code, run_id=run_id,
                        expected_reviewed_plan=receipt,
                    )
                    if outcome.get("errors"):
                        _adopt_required_silk_failure(state, outcome["errors"][0])
                        return

            recovery = run_build_recovery(
                ws, brief, _run_build, progress=progress, run_id=run_id,
                auto_default_questions=state.get("auto_default_questions", True),
            )
        rc = recovery.get("rc") if recovery is not None else _run_build()
        if recovery is not None:
            state["build_recovery"] = {
                "status": recovery.get("status"),
                "attempts": recovery.get("attempts"),
                "max_attempts": recovery.get("max_attempts"),
                "failure_kind": recovery.get("failure_kind"),
            }
            if _adopt_recovery_stop(state, recovery):
                return
        # Surface whatever board the build left behind -- on a failed verify
        # the promote tail keeps the failed candidate, and inspecting it is
        # the whole point of showing failures.
        pd = _current_attempt_project_dir(ws, state["attempt_generation"], kind)
        if pd is not None:
            state["pcb_ready"] = (pd / f"{pd.name}.kicad_pcb").is_file()
        if rc == REVIEW_REQUIRED_RC:
            _adopt_review_outcome(state, ws, pd)
            return
        if rc != 0:
            if recovery:
                state["failure_kind"] = recovery.get("failure_kind") or state.get("failure_kind")
            state["ok"] = False
            return
        _package_web_build(state, ws, pd, kind=kind)
    except _BriefConflict:
        _adopt_brief_conflict(state)
    except _NativeBuildRefused:
        pass  # the native gate has already set the terminal outcome
    except Exception as e:  # surface, never crash the UI thread
        _record_run_error(state, e)
        state["ok"] = False
    finally:
        if state.get("status") not in ("awaiting_input", "review_required") and not state.get("ok"):
            # A failed (re)build has no valid package: drop any stale zip so
            # the persisted row offers no download that mismatches the board.
            # A PARKED rebuild is not a failure: it waits for the user's answer,
            # so it keeps its accepted state and files no failure report.
            state["zip"] = None
            state["failed"] = True
            _file_failure_report(state)  # filed before the terminal event
        _finish_attempt(state)
        _persist_project(state)
        state["done"] = True
        state["running"] = False
        if (pid and state.get("status") != "awaiting_input"
                and _LIVE_RUNS.get(pid) is state):
            _LIVE_RUNS.pop(pid, None)


def _ensure_workspace(state: dict) -> Path | None:
    """Ensure state["ws"] points at the project's build directory for a WRITE action
    (continue, edit, answer, manual layout, rebuild). Build-in-place: that directory
    IS the durable project dir, so this just resolves `_project_dir` -- no copy, no
    scratch workspace. Idempotent; a no-op once ws is set (live runs, and reopened
    projects whose ws was set on open). Returns None only for an id-less scratch run.
    """
    if state.get("ws"):
        return Path(state["ws"])
    pd = _project_dir(state)
    if pd is None:
        return None
    state["ws"] = str(pd)
    gen = _discover_generated_dir(pd)
    if gen is not None:
        state["stem"] = gen.name
        state["project_dir"] = str(gen)
        state["token"] = _register_project_dir(gen)
    return pd


class _LifecycleRedriveStopped(Exception):
    """Exit the advisory lifecycle without building after a stopped redrive."""


@_track_project_worker
def _run_design(state: dict, stages, answers=None, *, mode: str = "design") -> None:
    """Drive `stages` for this page's session, streaming progress into `state`,
    then (on success) run the deterministic build. Shared by the initial design,
    resume/continue, and answering a parked question.

    The thread only mutates `state` (appends progress events, sets flags); every
    NiceGUI element update happens in the page render timer (elements must not be
    touched off the UI context). `answers` apply to the first of `stages` (the
    stage being resumed).
    """
    ws = (Path(state["ws"]) if state.get("ws")
          else _new_workspace("kicraft_web_"))
    state["ws"] = str(ws)
    pid = state.get("project_id")
    if pid:
        _LIVE_RUNS[pid] = state

    try:
        # Mint this attempt inside the protected scope: a configuration/session
        # setup failure must still reach the terminal path (a run_finished event
        # plus a persisted row), not strand the project at 'running' forever.
        # The run id also stamps every model call so the spend ledger can
        # attribute cost per run/stage (see kicraft.cli.web_cost_report).
        run_id = _start_attempt(state, mode=mode)
        saved = read_state(ws)
        brief = _bound_design_brief(state, ws, saved)
        state["brief"] = brief
        # Core-components registry rows for the architecture/bom prompts, fetched
        # fresh each run so admin edits apply to reruns. Registry trouble must never
        # block a design run; it degrades to "no defaults block".
        core_defaults = None
        if Settings.from_env().enable_core_defaults:
            try:
                core_defaults = _store().list_core_components(include_disabled=False)
            except Exception:
                core_defaults = None

        def progress(ev):
            _record_progress_event(state, ev, run_id=run_id)

        auto_default_questions = state["auto_default_questions"]
        res = run_session(
            ws, brief, stages, answers=answers,
            progress=progress, run_id=run_id, core_defaults=core_defaults,
            auto_default_questions=auto_default_questions,
        )
        if res.get("guard"):
            state["spend"] = _project_spend_usd(state.get("project_id"))

        if not _adopt_session_outcome(state, res):
            return
        reviewed = res.get("receipt") is not None
        # Share the advisory lifecycle with batch evaluation. Reviewed work
        # skips advisory authorship but still needs deterministic silk facts.
        pending_post_wiring_result: dict | None = None
        try:
            from kicraft.design.cli_app import run_post_wiring_lifecycle

            def _rewire(instr: str, stages=None) -> None:
                nonlocal pending_post_wiring_result
                stage_list = list(stages or ["wiring"])
                rr = run_session(
                    ws,
                    brief,
                    stage_list,
                    instruction=instr,
                    progress=progress,
                    run_id=run_id,
                    auto_default_questions=auto_default_questions,
                )
                if rr.get("guard"):
                    state["spend"] = _project_spend_usd(state.get("project_id"))
                if (rr["status"] == "awaiting_input"
                        or (auto_default_questions and rr["status"] != "ok")):
                    pending_post_wiring_result = rr
                    raise _LifecycleRedriveStopped("The design repair did not complete.")

            state["post_wiring_lifecycle"] = run_post_wiring_lifecycle(
                _state_path(ws),
                ws,
                progress,
                None if reviewed else _rewire,
                board_code=_attempt_board_code(state),
                run_id=run_id,
                execution_mode="web",
                expected_reviewed_plan=res.get("receipt"),
            )
        except _LifecycleRedriveStopped:
            pass  # the callback stored the outcome, even if the lifecycle swallowed the exception
        except Exception:
            if reviewed:
                raise  # required deterministic silkscreen is not advisory
        if pending_post_wiring_result is not None:
            _adopt_session_outcome(state, pending_post_wiring_result)
            return
        if (reviewed and state["post_wiring_lifecycle"]["silkscreen"]["status"] != "completed"):
            _adopt_required_silk_failure(state, "Required silkscreen labels could not be verified.")
            return

        # Deterministic (zero-LLM) build: synthesize -> place -> route -> verify ->
        # fab. `build` re-runs synthesize first, so the schematic appears as soon
        # as that step writes the sheets.
        stem = _read_project_stem(ws)
        if stem:
            project_dir = ws / "generated" / f"attempt-{state['attempt_generation']}" / stem
            state["stem"] = stem
            state["project_dir"] = str(project_dir)
            state["token"] = _register_project_dir(project_dir)

        def _run_build() -> int:
            return _run_web_build(ws, state, progress)

        # Shared build-to-design recovery (web / headless / self-eval parity):
        # the deterministic build worker returns the exit code and durable
        # evidence; this session owner selects the smallest owning choice and
        # re-drives it under the run's existing spend/time ceilings. The
        # per-project budget is durable, so a rebuild/re-entry cannot reset it.
        recovery = run_build_recovery(
            ws, brief, _run_build,
            progress=progress, run_id=run_id,
            auto_default_questions=auto_default_questions,
            core_defaults=core_defaults,
        )
        state["build_recovery"] = {
            "status": recovery.get("status"),
            "attempts": recovery.get("attempts"),
            "max_attempts": recovery.get("max_attempts"),
            "failure_kind": recovery.get("failure_kind"),
        }
        if _adopt_recovery_stop(state, recovery):
            return
        rc = recovery.get("rc")
        # Surface whatever board the build left behind: on a failed verify the
        # promote tail keeps the failed candidate so it can be inspected.
        pd = _current_attempt_project_dir(ws, state["attempt_generation"], "build")
        if pd is not None:
            state["pcb_ready"] = (pd / f"{pd.name}.kicad_pcb").is_file()
        if rc == REVIEW_REQUIRED_RC:
            _adopt_review_outcome(state, ws, pd)
            return
        if rc != 0:
            state["failure_kind"] = recovery.get("failure_kind") or state.get("failure_kind")
            state["ok"] = False
            return

        _package_web_build(state, ws, pd)
    except _BriefConflict:
        _adopt_brief_conflict(state)
    except _NativeBuildRefused:
        pass  # the native gate has already set the terminal outcome
    except Exception as e:  # surface, never crash the UI thread
        _record_run_error(state, e)
        state["ok"] = False
    finally:
        if state.get("ok") is False:  # terminal failure (parked runs have ok=None)
            # Filed BEFORE the terminal event: its report id rides along on
            # run_finished, and a persistence/support hiccup can never replace the
            # pipeline's own cause (each step is independently best-effort).
            _file_failure_report(state)
        _finish_attempt(state)
        _persist_project(state)
        state["done"] = True
        state["running"] = False
        # Terminal runs leave the live registry (their persisted project row,
        # written above, takes over). A parked run stays registered, so a reload
        # re-attaches to the live workspace and an answer resumes it in place.
        # Identity-guarded: never evict a newer run of the same project.
        if (pid and state.get("status") != "awaiting_input"
                and _LIVE_RUNS.get(pid) is state):
            _LIVE_RUNS.pop(pid, None)


def _record_run_error(state: dict, exc: BaseException) -> None:
    """The terminal technical record for an unexpected exception.

    Persisted as its classification plus the exception TYPE and one bounded,
    sanitized line -- a provider exception's text can carry a response body or
    request headers, which are not a public summary."""
    state["build_cause"] = None
    state["failure_kind"] = state.get("failure_kind") or "unexpected_error"
    _record_progress_event(state, {
        "kind": "run_error",
        "stage": _attempt_stage(state),
        "failure_kind": state.get("failure_kind"),
        "exception_type": type(exc).__name__,
        "message": _run_error_message(exc),
        "retryable": bool(state.get("retryable")),
        "retry_action": state.get("retry_action"),
    })


def _run_error_message(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if not text:
        return type(exc).__name__
    return f"{type(exc).__name__}: {text[:400]}"


def _design_worker(brief: str, state: dict) -> None:
    """Initial design from a brief: build IN the durable project dir (build-in-place,
    no scratch workspace), running all schematic stages + the deterministic build."""
    state["brief"] = brief
    pd = _project_dir(state)  # the durable dir IS the workspace
    state["ws"] = str(pd) if pd else None  # None only for an id-less scratch run
    _run_design(state, list(DESIGN_STAGES))


# --------------------------------------------------------------------------- #
# Admin-only self-evaluation (Class-C deterministic + Class-J LLM judge)
# --------------------------------------------------------------------------- #
_GRADE_COLORS = {"A": "#16a34a", "B": "#65a30d", "C": "#ca8a04",
                 "D": "#ea580c", "F": "#dc2626"}


def _run_eval(project_dir: Path) -> dict:
    """Blocking: build the capped client from settings and self-evaluate one
    persisted project dir (Class-C from artifacts + Class-J via the LLM judge)."""
    from kicraft.eval.run_web import _project_times, evaluate_project

    from .client import CappedOpenRouterClient, make_client
    s = Settings.from_env()
    client = CappedOpenRouterClient(s)
    # Judge identity is independent from the electrical-review role.
    judge_model = getattr(s, "eval_judge_model", None) or s.model
    judge_client = make_client(s.for_judge()) if judge_model != s.model else None
    started, finished = _project_times(project_dir, s.users_db_path)
    return evaluate_project(project_dir, client, judge_model=judge_model,
                            judge_client=judge_client,
                            ledger_path=s.ledger_path, started_at=started,
                            finished_at=finished)


def _render_scorecard(container, report: dict) -> None:
    """Render a self-eval report.json into `container` (called in a UI context)."""
    container.clear()
    s = report.get("score") or {}
    j = report.get("judge") or {}
    m = report.get("metrics") or {}
    tu = m.get("token_usage") or {}
    with container:
        with ui.row().classes("items-center gap-3"):
            grade = s.get("grade")
            if grade:
                ui.label(grade).classes("text-3xl font-bold") \
                    .style(f"color:{_GRADE_COLORS.get(grade, '#94a3b8')}")
                ui.label(f"{s.get('final')} / 100   {s.get('verdict') or ''}") \
                    .classes("text-lg").style("color:#e2e8f0")
            else:
                ui.label("Class-C only").classes("text-lg font-bold") \
                    .style("color:#94a3b8")
            ui.label(f"rubric v{report.get('rubric_version')}") \
                .classes("text-xs").style("color:#64748b")
        if s.get("note"):
            ui.label(s["note"]).classes("text-xs").style("color:#94a3b8")
        ui.label(
            f"synth={m.get('synthesis_status')}  "
            f"ERC={m.get('erc_errors')}e/{m.get('erc_warnings')}w  "
            f"latency={m.get('latency_min')}min  "
            f"tokens={tu.get('total_tokens', '-')}  "
            f"est=${tu.get('estimated_cost_usd', '-')}  "
            f"judge={j.get('model') or '-'} "
            f"({'ok' if j.get('ok') else (j.get('error') or 'n/a')})"
        ).classes("text-xs font-mono").style("color:#94a3b8")

        with ui.row().classes("w-full items-center gap-2 text-xs font-bold mt-1") \
                .style("color:#64748b"):
            ui.label("dimension").style("width:220px")
            ui.label("cls").style("width:26px")
            ui.label("wt").style("width:26px")
            ui.label("lvl").style("width:26px")
            ui.label("pts").style("width:38px")
            ui.label("rationale").classes("flex-1")
        for did, v in (report.get("dimensions") or {}).items():
            lvl = v.get("level")
            pts = f"{v['weight'] * lvl / 4:.1f}" if lvl is not None else "-"
            with ui.row().classes("w-full items-start gap-2 text-xs"):
                ui.label(did).style("width:220px;color:#e2e8f0")
                ui.label(v.get("class")).style(
                    f"width:26px;color:{'#60a5fa' if v.get('class') == 'C' else '#f0abfc'}")
                ui.label(str(v.get("weight"))).style("width:26px;color:#cbd5e1")
                ui.label("-" if lvl is None else str(lvl)).style("width:26px;color:#cbd5e1")
                ui.label(pts).style("width:38px;color:#cbd5e1")
                ui.label(v.get("rationale") or "").classes("flex-1").style("color:#94a3b8")

        gates = (report.get("gates") or {}).get("triggered") or []
        if gates:
            ui.label("Gates capped: "
                     + ", ".join(f"{g['id']}≤{g['cap']}" for g in gates)) \
                .classes("text-xs").style("color:#f87171")


def open_eval_dialog(project_dir, title: str) -> None:
    """Admin action: pop a dialog, run the self-eval in a worker thread, and render
    the scorecard when it lands (mirrors the design worker + render-timer idiom)."""
    if not is_admin(_current_user()):  # defense in depth; never trust UI-gating alone
        ui.notify("Admin access required.", color="warning")
        return
    project_dir = Path(project_dir)
    holder = {"done": False, "rendered": False, "report": None, "error": None}

    def worker():
        try:
            holder["report"] = _run_eval(project_dir)
        except Exception as e:  # surface in the dialog, never crash the page
            holder["error"] = str(e)
        finally:
            holder["done"] = True

    with ui.dialog() as dlg, ui.card().classes("w-[780px] max-w-[95vw]") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Self-evaluation: {title}").classes("text-base font-bold") \
                .style("color:#e2e8f0")
            ui.button(icon="close", on_click=dlg.close).props("flat dense round")
        status = ui.row().classes("items-center gap-2")
        with status:
            ui.spinner(size="sm")
            ui.label("Scoring Class-C and grading Class-J (LLM judge)...") \
                .classes("text-sm").style("color:#94a3b8")
        body = ui.column().classes("w-full gap-1")

    def tick():
        if not holder["done"] or holder["rendered"]:
            return
        holder["rendered"] = True
        tmr.active = False
        status.clear()
        if holder["error"]:
            with body:
                ui.label(f"Evaluation failed: {holder['error']}") \
                    .classes("text-sm").style("color:#f87171")
        else:
            _render_scorecard(body, holder["report"])

    tmr = ui.timer(0.3, tick)
    if sys.platform == "linux":
        from .deployment_idle import DeploymentActivity

        try:
            DeploymentActivity(_store().path).start_evaluation(worker)
        except ProductionDraining as exc:
            tmr.active = False
            ui.notify(str(exc), color="warning")
            return
        except BlockingIOError:
            tmr.active = False
            ui.notify("Evaluation cannot start during a production restart.", color="warning")
            return
    else:
        threading.Thread(target=worker, daemon=True).start()
    dlg.open()


def _legal_footer() -> None:
    """Public links to the Terms and Privacy Policy (shown on auth cards)."""
    with ui.row().classes("items-center gap-3 w-full justify-center"):
        ui.link("Terms of Service", "/terms", new_tab=True) \
            .classes("text-xs").style("color:#64748b")
        ui.link("Privacy Policy", "/privacy", new_tab=True) \
            .classes("text-xs").style("color:#64748b")


def _laforest_footer() -> None:
    """Subtle parent-company branding: a quiet link out to LaForest Labs,
    KiCraft's parent. Used on the app-shell footer and the auth cards."""
    with ui.row().classes("items-center justify-center gap-1 w-full"):
        ui.label("A").classes("text-xs").style("color:#475569")
        ui.link("LaForest Labs", "https://laforestlabs.com", new_tab=True) \
            .classes("text-xs").style("color:#64748b")
        ui.label("product").classes("text-xs").style("color:#475569")


def _legal_page(title: str, name: str) -> None:
    """Render a legal document. Public: no login required, so prospective users
    can read the Terms and Privacy Policy before signing up."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    with ui.column().classes("w-full max-w-3xl mx-auto p-6 gap-3"):
        with ui.row().classes("items-center justify-between w-full"):
            ui.label(f"KiCraft {title}").classes("text-2xl font-bold text-white")
            ui.button("Back", icon="arrow_back",
                      on_click=lambda: ui.navigate.to("/login")) \
                .props("flat dense color=white")
        with ui.card().classes("w-full").style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.markdown(_legal_markdown(name)).classes("w-full").style("color:#cbd5e1")


@ui.page("/terms")
def terms_page():
    _legal_page("Terms of Service", "terms-of-service")


@ui.page("/privacy")
def privacy_page():
    _legal_page("Privacy Policy", "privacy-policy")


@ui.page("/login")
def login_page(prompt: str = ""):
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    # The request peer is available at page load, not in the websocket callback.
    try:
        login_ip = _client_ip(app.get_request())
    except Exception:
        login_ip = ""
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label("KiCraft").classes("text-2xl font-bold text-white")
        ui.label("Sign in to design a board.").classes("text-sm").style("color:#94a3b8")
        email = ui.input("Email").classes("w-full")
        pw = ui.input("Password", password=True, password_toggle_button=True).classes("w-full")

        def submit():
            user = _store().authenticate(email.value or "", pw.value or "",
                                         client_ip=login_ip)
            if user:
                app.storage.user["user_id"] = user.id
                app.storage.user["email"] = user.email
                app.storage.user["session_epoch"] = user.session_epoch
                if prompt:  # carry a sample's brief through into the workspace
                    app.storage.user["pending_prompt"] = prompt
                ui.navigate.to("/")
            else:
                ui.notify("Wrong email or password.", color="negative")

        pw.on("keydown.enter", submit)
        ui.button("Sign in", on_click=submit).classes("w-full")
        with ui.row().classes("w-full justify-end -mt-1"):
            ui.button("Forgot password?",
                      on_click=lambda: ui.navigate.to("/forgot")) \
                .props("flat dense no-caps").classes("text-xs")
        ui.separator().style("background:var(--kc-border)")
        with ui.row().classes("items-center justify-between w-full"):
            ui.label("New to KiCraft?").classes("text-xs").style("color:#94a3b8")
            ui.button("Create an account",
                      on_click=lambda: ui.navigate.to(
                          f"/signup?prompt={quote(prompt)}" if prompt else "/signup")) \
                .props("flat dense")
        _legal_footer()


@ui.page("/signup")
def signup_page(prompt: str = ""):
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    # Capture the client IP once at page load (it's the HTTP request peer, not
    # available inside the websocket submit callback) for the per-IP throttle.
    try:
        signup_ip = _client_ip(app.get_request())
    except Exception:
        signup_ip = ""
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label("Create your account").classes("text-2xl font-bold text-white")
        ui.label("Free tier: one design per week. No credit card.") \
            .classes("text-sm").style("color:#94a3b8")
        if prompt:  # arrived from a sample card: show what they'll build first
            ui.label(f'You will start with: "{prompt}"') \
                .classes("text-xs") \
                .style("color:#cbd5e1;border-left:3px solid #60a5fa;padding-left:8px")
        email = ui.input("Email").classes("w-full")
        pw = ui.input("Password", password=True, password_toggle_button=True).classes("w-full")
        # When the operator opens public signup (/admin/invites), the code becomes
        # optional: blank = free tier, while a code still applies its tier grant.
        open_signup = _store().signup_open()
        code = ui.input("Invite code (optional)" if open_signup else "Invite code",
                        password=True).classes("w-full")

        agree = ui.checkbox("I agree to the Terms of Service and Privacy Policy") \
            .classes("text-sm")
        with ui.row().classes("items-center gap-3 -mt-2"):
            ui.link("Terms of Service", "/terms", new_tab=True) \
                .classes("text-xs").style("color:#60a5fa")
            ui.link("Privacy Policy", "/privacy", new_tab=True) \
                .classes("text-xs").style("color:#60a5fa")
        allow_training = ui.checkbox(
            "Allow KiCraft to use my designs to improve its AI models", value=True) \
            .classes("text-sm")
        ui.label("Optional, and changeable later in your profile.") \
            .classes("text-xs -mt-2").style("color:#64748b")

        def submit():
            store = _store()
            code_str = (code.value or "").strip()
            grant = None  # an invite_codes row when a DB code applies its tier
            if code_str:
                grant = store.check_invite_code(code_str)
                legacy = _signup_code()
                if grant is None and not (
                        legacy and hmac.compare_digest(code_str, legacy)):
                    ui.notify("Invalid or disabled invite code.", color="negative")
                    return
            elif not store.signup_open():
                ui.notify("An invite code is required while KiCraft is in "
                          "private beta.", color="negative")
                return
            if not agree.value:
                ui.notify("Please accept the Terms of Service and Privacy Policy "
                          "to create an account.", color="warning")
                return
            # Per-IP signup throttle: blunts automated throwaway-account
            # creation across the multi-worker deployment (DB-backed counter).
            if store.count_recent_signups_by_ip(signup_ip, 3600) >= 5:
                ui.notify("Too many signups from this network — try again later.",
                          color="negative")
                return
            store.record_signup_attempt(signup_ip)
            try:
                user = store.create_user(
                    email.value or "", pw.value or "",
                    invite_code=code_str if grant else None,
                    accepted_terms_version=LEGAL_VERSION,
                    allow_training=bool(allow_training.value))
            except ValueError as e:
                ui.notify(str(e), color="negative")
                return
            # Mint + send the verification link. The user is auto-logged-in but
            # unverified, so the Design button stays disabled until they click.
            token = store.create_verification_token(user.id)
            if token:
                try:
                    s = Settings.from_env()
                    send_verification_email(
                        s, user.email,
                        f"{s.public_url}/verify?token={token}", _VERIFY_TTL_HOURS)
                except Exception:
                    pass  # mail trouble must never block a successful signup
            app.storage.user["user_id"] = user.id
            app.storage.user["email"] = user.email
            app.storage.user["session_epoch"] = user.session_epoch
            if prompt:  # carry a sample's brief through into the workspace
                app.storage.user["pending_prompt"] = prompt
            ui.navigate.to("/")

        pw.on("keydown.enter", submit)
        code.on("keydown.enter", submit)
        ui.button("Create account", on_click=submit).classes("w-full")
        with ui.row().classes("items-center justify-between w-full"):
            ui.label("Already registered?").classes("text-xs").style("color:#94a3b8")
            ui.button("Sign in",
                      on_click=lambda: ui.navigate.to(
                          f"/login?prompt={quote(prompt)}" if prompt else "/login")) \
                .props("flat dense")
        ui.separator().style("background:var(--kc-border)")
        _laforest_footer()


@ui.page("/forgot")
def forgot_page():
    """Public: request a password-reset link. Always shows the same neutral
    confirmation, so it never reveals whether an email is registered."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label("Reset your password").classes("text-2xl font-bold text-white")
        ui.label("Enter your account email and we'll send a link to set a new "
                 "password.").classes("text-sm").style("color:#94a3b8")
        email = ui.input("Email").classes("w-full")

        def submit():
            addr = (email.value or "").strip()
            # Mint + send only for a real account, but never surface success or
            # failure differently: the message below is identical either way, so an
            # attacker can't probe which emails exist.
            if addr:
                try:
                    token = _store().create_reset_token(addr)
                    if token:
                        s = Settings.from_env()
                        url = f"{s.public_url}/reset?token={token}"
                        send_reset_email(s, addr, url, _RESET_TTL_MINUTES)
                except Exception:
                    pass
            ui.notify("If that email has an account, a reset link is on its way. "
                      "The link expires in an hour.", color="positive")

        email.on("keydown.enter", submit)
        ui.button("Send reset link", on_click=submit).classes("w-full")
        ui.separator().style("background:var(--kc-border)")
        with ui.row().classes("items-center justify-between w-full"):
            ui.label("Remembered it?").classes("text-xs").style("color:#94a3b8")
            ui.button("Back to sign in",
                      on_click=lambda: ui.navigate.to("/login")).props("flat dense")
        _legal_footer()


@ui.page("/reset")
def reset_page(token: str = ""):
    """Public: consume a reset token and set a new password. On success the user is
    auto-signed-in; the new session carries the bumped epoch, so every other
    session (an attacker's included) is evicted."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    user = _store().verify_reset_token(token)
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        if user is None:
            ui.label("Reset link invalid or expired") \
                .classes("text-2xl font-bold text-white")
            ui.label("Reset links are single-use and expire after an hour. Request "
                     "a fresh one to continue.").classes("text-sm").style("color:#94a3b8")
            ui.button("Request a new link",
                      on_click=lambda: ui.navigate.to("/forgot")).classes("w-full")
            _legal_footer()
            return
        ui.label("Choose a new password").classes("text-2xl font-bold text-white")
        ui.label(f"for {user.email}").classes("text-sm").style("color:#94a3b8")
        pw = ui.input("New password", password=True,
                      password_toggle_button=True).classes("w-full")
        pw2 = ui.input("Confirm new password", password=True).classes("w-full")

        def submit():
            if not (pw.value or ""):
                ui.notify("Please enter a new password.", color="warning")
                return
            if pw.value != pw2.value:
                ui.notify("Those passwords don't match.", color="warning")
                return
            updated = _store().consume_reset_token(token, pw.value)
            if updated is None:
                ui.notify("That reset link just expired. Please request a new one.",
                          color="negative")
                return
            app.storage.user["user_id"] = updated.id
            app.storage.user["email"] = updated.email
            app.storage.user["session_epoch"] = updated.session_epoch
            ui.notify("Password updated. You're signed in, and other devices have "
                      "been signed out.", color="positive")
            ui.navigate.to("/")

        pw.on("keydown.enter", submit)
        pw2.on("keydown.enter", submit)
        ui.button("Set new password and sign in", on_click=submit).classes("w-full")
        _legal_footer()


@ui.page("/verify")
def verify_page(token: str = ""):
    """Consume an email-verification token on GET. Single-use and short-lived, so
    consuming on GET is safe. On success the user can start designing on their
    next page load (no session change). The 'already verified -> success'
    fallback makes email-scanner prefetch double-hits harmless: the scanner
    consumes the token first, and the user's real click still sees success."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    updated = _store().consume_verification_token(token) if token else None
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        if updated is not None:
            ui.label("Email confirmed").classes("text-2xl font-bold text-white")
            ui.label("You can start designing now. Head back to the workspace.") \
                .classes("text-sm").style("color:#94a3b8")
            ui.button("Go to workspace", on_click=lambda: ui.navigate.to("/")) \
                .classes("w-full")
            _legal_footer()
            return
        # Token invalid/expired/already-used. If the logged-in user is already
        # verified, treat it as success (scanner prefetch consumed it first).
        current = _current_user()
        if current is not None and current.email_verified:
            ui.label("Email confirmed").classes("text-2xl font-bold text-white")
            ui.label("Your email is already verified.") \
                .classes("text-sm").style("color:#94a3b8")
            ui.button("Go to workspace", on_click=lambda: ui.navigate.to("/")) \
                .classes("w-full")
            _legal_footer()
            return
        ui.label("Verification link invalid or expired") \
            .classes("text-2xl font-bold text-white")
        ui.label("Verification links are single-use and expire after 24 hours. "
                 "Request a fresh one to continue.") \
            .classes("text-sm").style("color:#94a3b8")

        def resend():
            u = _current_user()
            if u is None:
                ui.navigate.to("/login")
                return
            new_token = _store().create_verification_token(u.id)
            if new_token is None:
                ui.notify("A verification link was sent recently — check your inbox "
                          "in a minute.", color="warning")
                return
            try:
                s = Settings.from_env()
                send_verification_email(
                    s, u.email, f"{s.public_url}/verify?token={new_token}",
                    _VERIFY_TTL_HOURS)
            except Exception:
                pass
            ui.notify("Verification link sent. Check your email.", color="positive")

        if current is not None:
            ui.button("Resend verification link", on_click=resend).classes("w-full")
        else:
            ui.button("Sign in to resend",
                      on_click=lambda: ui.navigate.to("/login")).classes("w-full")
        _legal_footer()


@ui.page("/consent")
def consent_page():
    """Re-consent gate: shown when a logged-in user's accepted Terms version is
    missing or older than the current LEGAL_VERSION (a fresh box account, or a
    terms bump). Index redirects here until they accept."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version == LEGAL_VERSION:
        return RedirectResponse("/")
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    with ui.card().classes("absolute-center w-96") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label("Please review our terms").classes("text-2xl font-bold text-white")
        ui.label("We've updated our Terms of Service and Privacy Policy. Please "
                 "accept to continue.").classes("text-sm").style("color:#94a3b8")
        with ui.row().classes("items-center gap-3"):
            ui.link("Terms of Service", "/terms", new_tab=True) \
                .classes("text-xs").style("color:#60a5fa")
            ui.link("Privacy Policy", "/privacy", new_tab=True) \
                .classes("text-xs").style("color:#60a5fa")
        agree = ui.checkbox("I agree to the Terms of Service and Privacy Policy") \
            .classes("text-sm")

        def accept():
            if not agree.value:
                ui.notify("Please accept to continue.", color="warning")
                return
            _store().record_consent(user.id, LEGAL_VERSION)
            ui.navigate.to("/")

        ui.button("Accept and continue", on_click=accept).classes("w-full")

        def logout():
            for k in ("user_id", "email"):
                app.storage.user.pop(k, None)
            ui.navigate.to("/login")

        ui.button("Log out", on_click=logout).props("flat dense color=white") \
            .classes("text-xs")


@ui.page("/profile")
def profile_page():
    """The user's profile: an account summary plus the privacy and data controls
    that used to sit in an expander on the main workspace. Reached by clicking
    your email in the header, which keeps the work GUI uncluttered."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")
    q = _store().quota_status(user)

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()

    def logout():
        for k in ("user_id", "email"):
            app.storage.user.pop(k, None)
        ui.navigate.to("/login")

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("your profile").classes("text-sm kc-tagline").style("color:#94a3b8")
        with ui.row().classes("items-center gap-2"):
            if is_admin(user):
                ui.button("Admin", icon="admin_panel_settings",
                          on_click=lambda: ui.navigate.to("/admin")) \
                    .props("flat dense no-caps color=white").classes("text-xs") \
                    .tooltip("Admin dashboard")
            ui.button("Back to workspace", icon="arrow_back",
                      on_click=lambda: ui.navigate.to("/")) \
                .props("flat dense no-caps color=white").classes("text-xs")

    with ui.column().classes("w-full max-w-2xl mx-auto p-6 gap-4"):
        ui.label("Profile").classes("text-2xl font-bold text-white")

        with ui.card().classes("w-full gap-2") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Account").classes("text-base font-semibold text-white")
            with ui.row().classes("items-center gap-2"):
                ui.icon("mail").style("color:#94a3b8")
                ui.label(user.email).classes("text-sm").style("color:#e2e8f0")
            period = "week" if q["window_days"] <= 7 else "month"
            with ui.row().classes("items-center gap-2"):
                ui.badge(q["label"], color="primary")
                if user.subscription_status in ("active", "trialing"):
                    # A subscriber's tier_expires_at is period end + grace, so
                    # the raw date would read ~3 days late; say what matters.
                    ui.label("renews monthly") \
                        .classes("text-xs").style("color:#94a3b8")
                elif user.tier_expires_at:  # an invite-code grant with an end date
                    ui.label(f"until {user.tier_expires_at[:10]}") \
                        .classes("text-xs").style("color:#94a3b8")
                if q.get("unlimited"):
                    ui.label("Unlimited designs (staff).") \
                        .classes("text-sm").style("color:#94a3b8")
                else:
                    ui.label(f"{q['remaining']} of {q['limit']} designs left this "
                             f"{period}.").classes("text-sm").style("color:#94a3b8")
            ui.label(f"Member since {user.created_at[:10]}.") \
                .classes("text-xs").style("color:#64748b")

        with ui.card().classes("w-full gap-2") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Plan & billing").classes("text-base font-semibold text-white")
            billing_on = Settings.from_env().billing_enabled
            if user.subscription_status:
                healthy = user.subscription_status in ("active", "trialing")
                ui.label(f"Subscription: {user.subscription_status}") \
                    .classes("text-xs") \
                    .style(f"color:{'#34d399' if healthy else '#f59e0b'}")
                if user.subscription_status == "past_due":
                    ui.label("Your last payment failed; Stripe is retrying. "
                             "Update your card in the billing portal to keep "
                             "your plan.").classes("text-xs").style("color:#f59e0b")
            elif user.tier == "free":
                ui.label("You're on the free plan.") \
                    .classes("text-xs").style("color:#94a3b8")
            else:
                ui.label(f"Your {q['label']} plan was granted by an invite or "
                         "by staff; no card on file.") \
                    .classes("text-xs").style("color:#94a3b8")
            with ui.row().classes("items-center gap-2"):
                ui.button("See plans", icon="workspace_premium",
                          on_click=lambda: ui.navigate.to("/pricing")) \
                    .props("flat dense no-caps color=primary").classes("text-xs")
                if billing_on and user.stripe_customer_id:
                    ui.button("Manage billing", icon="credit_card",
                              on_click=lambda: ui.navigate.to("/billing/portal")) \
                        .props("flat dense no-caps color=primary").classes("text-xs") \
                        .tooltip("Stripe portal: update card, switch plan, "
                                 "cancel, download invoices")

        with ui.card().classes("w-full gap-2") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Privacy & data").classes("text-base font-semibold text-white")
            train_sw = ui.switch(
                "Allow KiCraft to use my designs to improve its AI models",
                value=user.allow_training)
            train_sw.on_value_change(
                lambda e: _store().set_training_pref(user.id, bool(e.value)))
            with ui.row().classes("items-center gap-3"):
                ui.link("Terms of Service", "/terms", new_tab=True) \
                    .classes("text-xs").style("color:#60a5fa")
                ui.link("Privacy Policy", "/privacy", new_tab=True) \
                    .classes("text-xs").style("color:#60a5fa")
            def _file_data_request(action: str):
                rid = _store().create_support_report(
                    user_id=user.id, kind="data_request",
                    message=f"User requests {action} of all their data "
                            f"(account {user.email}).")
                ui.notify(f"Request filed (ref #{rid}). We'll follow up at "
                          f"{user.email}.", color="positive")

            ui.label("To export or delete all your data, file a request "
                     "below; we follow up at your account email.") \
                .classes("text-xs").style("color:#64748b")
            with ui.row().classes("gap-2"):
                ui.button("Request data export",
                          on_click=lambda: _file_data_request("an export")) \
                    .props("outline no-caps size=sm color=white")
                ui.button("Request account deletion",
                          on_click=lambda: _file_data_request("deletion")) \
                    .props("outline no-caps size=sm color=negative")

        with ui.card().classes("w-full gap-2") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Community visibility").classes("text-base font-semibold text-white")
            if _can_make_private(user):
                ui.label("Choose which of your completed projects appear in the "
                         "community browser from your projects page.") \
                    .classes("text-xs").style("color:#94a3b8")
            else:
                ui.label("New completed projects are public in the community browser. "
                         "Projects made private before a downgrade remain private. "
                         "Upgrade to Pro to change visibility.") \
                    .classes("text-xs").style("color:#94a3b8")
            with ui.row().classes("items-center gap-2 mt-1"):
                ui.button("Manage your projects", icon="folder",
                          on_click=lambda: ui.navigate.to("/projects")) \
                    .props("flat dense no-caps color=primary").classes("text-xs")
                ui.button("Open community browser", icon="travel_explore",
                          on_click=lambda: ui.navigate.to("/browse")) \
                    .props("flat dense no-caps color=primary").classes("text-xs")

        with ui.row().classes("w-full justify-end"):
            ui.button("Log out", icon="logout", on_click=logout) \
                .props("flat dense no-caps color=white").classes("text-xs")


@ui.page("/projects")
def projects_page():
    """The user's own designs on their own page: every project they've started,
    newest first, with Open / Download actions and -- for paid (pro/max) plans --
    a per-project Public toggle that lists a completed board in the community
    browser. This is the home the 'Your projects' workspace expander used to be;
    living on its own page keeps the composer uncluttered and gives visibility its
    own room. Login + consent gated like the rest of the app."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()

    # Whether this plan may keep a project private. Re-checked server-side on every
    # toggle below, never trusting this initial UI gate.
    can_private = _can_make_private(user)

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("your projects").classes("text-sm kc-tagline").style("color:#94a3b8")
        with ui.row().classes("items-center gap-2"):
            ui.button("Browse community", icon="travel_explore",
                      on_click=lambda: ui.navigate.to("/browse")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Browse and clone community projects")
            ui.button("Back to workspace", icon="arrow_back",
                      on_click=lambda: ui.navigate.to("/")) \
                .props("flat dense no-caps color=white").classes("text-xs")

    with ui.column().classes("w-full max-w-4xl mx-auto p-6 gap-3"):
        ui.label("Your projects").classes("text-2xl font-bold text-white")
        if can_private:
            ui.label("Every board you've designed. Flip a completed project to "
                     "Public to list it in the community browser; flip it back "
                     "to keep it private.").classes("text-sm").style("color:#94a3b8")
        else:
            ui.label("Every board you've designed. On the free plan, completed "
                     "projects are public and appear in the community browser -- "
                     "upgrade to Pro to keep projects private.") \
                .classes("text-sm").style("color:#94a3b8")

        rows_box = ui.column().classes("w-full gap-2")

        # One reusable confirm dialog, built once OUTSIDE the rebuildable rows so a
        # row refresh never deletes it mid-handler. A row's Delete button
        # parks its target here, then opens it.
        del_target = {"pid": None, "stem": None}
        with ui.dialog() as del_dialog, ui.card().classes("gap-2") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Delete project?").classes("text-base font-semibold text-white")
            del_msg = ui.label().classes("text-sm").style("color:#e2e8f0")
            ui.label("This permanently removes the design, its files, and any "
                     "community listing. It can't be undone.") \
                .classes("text-xs").style("color:#f59e0b")
            with ui.row().classes("w-full justify-end gap-2 mt-1"):
                ui.button("Cancel", on_click=del_dialog.close) \
                    .props("flat no-caps color=white")
                ui.button("Delete permanently", icon="delete", color="negative",
                          on_click=lambda: _do_delete()).props("no-caps") \
                    .mark("confirm-delete")

        def _ask_delete(p):
            del_target.update(pid=p.id, stem=_project_display_name(p))
            del_msg.text = f'"{del_target["stem"]}" will be deleted.'
            del_dialog.open()

        def _do_delete():
            pid = del_target["pid"]
            if pid is None:
                return
            # Re-check ownership + liveness server-side; never trust the UI gate.
            p = _store().get_project(pid)
            u = _current_user()
            if p is None or u is None or p.user_id != u.id:
                ui.notify("That project is not available.", color="warning")
                del_dialog.close()
                return
            if _LIVE_RUNS.get(pid) is not None:
                ui.notify("This design is still running -- open it and finish (or "
                          "start a new one) before deleting.", color="warning")
                del_dialog.close()
                return
            try:
                _store().delete_project(pid)
            except ValueError:
                # A build that survived a web restart is not in _LIVE_RUNS but
                # still owns the project dir (build-in-place).
                ui.notify("A build is still running for this design -- try "
                          "again once it finishes.", color="warning")
                del_dialog.close()
                return
            # Notify + refresh BEFORE closing the dialog: closing first drops the
            # slot ui.notify resolves through, so the toast is lost (and the list
            # never repaints). The clicked button lives in the dialog, not in
            # rows_box, so the refresh does not delete it.
            ui.notify(f'Deleted "{del_target["stem"]}".', color="positive")
            _refresh_rows(force=True)
            del_dialog.close()

        # Each row is built ONCE and then updated in place, so a 2 s poll cannot
        # steal focus, collapse a disclosure, or reset a switch. A row is rebuilt
        # only when its action set changes (a new button would otherwise land
        # under the cursor), and the roster is rebuilt only when projects are
        # added or removed -- never merely to reorder.
        rows: dict[int, dict] = {}
        row_order: list[int] = []

        def _roster() -> list:
            # Self-eval runs are NOT user projects -- they live on their own page
            # (/admin/self-eval), browsable to full depth there, and never in a
            # board list. Defensively drop any stray EV- row so a leftover from
            # before the decoupling never resurfaces here.
            return [p for p in _store().list_projects(user.id)
                    if not (p.board_code or "").startswith("EV-")]

        def _actions_sig(p, pres, live) -> tuple:
            return (
                pres["action"], pres["download_ready"], pres["status"], pres.get("review_zip"),
                pres["zip_path"], p.attempt_generation,
                bool(p.dir_path or live is not None), bool(p.brief),
                live is None, bool(p.dir_path) and is_admin(user),
            )

        def _build_row(p, pres, live) -> dict:
            handles: dict = {}
            with ui.card().classes("w-full gap-2") \
                    .style("background:var(--kc-surface);"
                           "border:1px solid var(--kc-border)"):
                with ui.row().classes("w-full items-center gap-3"):
                    handles["title"] = ui.label().classes("text-sm font-semibold") \
                        .style("color:#e2e8f0")
                    handles["code"] = ui.label().classes("text-xs font-mono") \
                        .style("color:#64748b") \
                        .tooltip("Board ID. Quote it when reporting an issue.")
                    with ui.row().classes("items-center gap-1"):
                        handles["badge_icon"] = ui.icon("radio_button_unchecked").style("font-size:1rem")
                        handles["badge"] = ui.label().classes("text-xs")
                    handles["when"] = ui.label().classes("text-xs") \
                        .style("color:#64748b")
                    ui.space()
                    handles["actions"] = ui.row().classes("items-center gap-1")
                    handles["actions_sig"] = None
                with ui.row().classes("w-full items-start gap-2 min-w-0"):
                    handles["stage"] = ui.label().classes("text-xs shrink-0") \
                        .style("color:#94a3b8")
                    handles["headline"] = ui.label().classes("text-xs min-w-0") \
                        .style("color:#e2e8f0")
                handles["detail"] = ui.label().classes("text-xs min-w-0 w-full") \
                    .style("color:#64748b;white-space:normal")
                # What the evidence supports, next to the status: the list must not
                # imply a fabrication-ready board from a status badge or a Download.
                handles["assurance"] = ui.label().classes(
                    "text-xs min-w-0 w-full font-semibold") \
                    .style("white-space:normal")
                handles["assurance"].set_visibility(False)
                handles["issues"] = ui.row().classes("w-full items-center gap-2")
                handles["issues_sig"] = None
                # The community catalog lists completed fabrication builds and
                # drafts. Paid plans can change visibility; free plans cannot.
                handles["visibility"] = ui.column().classes("w-full gap-1")
                handles["vis_sig"] = None
            handles["key"] = None
            return handles

        def _paint_row(handles, p, pres, live) -> None:
            assurance = pres.get("assurance") or {}
            key = (pres["title"], pres["status"], pres["stage"], pres["headline"],
                   pres["detail"], pres["last_event_at"], pres["action"],
                   pres["download_ready"], p.status, p.is_public, p.board_code,
                   p.created_at, p.finished_at, _actions_sig(p, pres, live),
                   json.dumps(pres["issues"], sort_keys=True),
                   json.dumps(assurance, sort_keys=True))
            if key == handles["key"]:
                return  # nothing observable changed: leave the widgets alone
            handles["key"] = key

            icon, color, text = _status_badge(pres["status"])
            badge = text
            if pres["stage"] and pres["status"] in ("running", "retrying", "queued"):
                badge = f"{text} · {_activity.stage_label(pres['stage'])}"
            handles["title"].text = pres["title"]
            handles["code"].text = p.board_code or ""
            handles["code"].set_visibility(bool(p.board_code))
            handles["badge_icon"].name = icon
            handles["badge_icon"].style(f"color:{color}")
            handles["badge"].text = badge
            handles["badge"].style(f"color:{color}")
            stamp = pres["last_event_at"] or p.finished_at or p.created_at
            handles["when"].text = _relative_age(stamp)
            handles["when"].tooltip(f"Last update {stamp}" if stamp else "")
            handles["stage"].text = _activity.stage_label(pres["stage"])
            handles["stage"].set_visibility(bool(pres["stage"]))
            handles["headline"].text = pres["headline"]
            detail = pres["detail"] if pres["detail"] != pres["headline"] else ""
            handles["detail"].text = detail
            handles["detail"].set_visibility(bool(detail))

            # Assurance: shown whenever it qualifies the status/detail line, i.e.
            # for every state except "work in flight / nothing to judge".
            assurance = pres.get("assurance") or {}
            if assurance.get("level") in (None, "working", "none"):
                handles["assurance"].set_visibility(False)
            else:
                label = str(assurance.get("label") or "")
                summary = str(assurance.get("summary") or "")
                handles["assurance"].text = (f"{label} — {summary}" if label and summary
                                             else label or summary)
                handles["assurance"].style(
                    f"color:{assurance.get('color') or '#94a3b8'}")
                handles["assurance"].set_visibility(bool(label or summary))
                detail_lines = [str(line) for line in
                                [*(assurance.get("capability") or ()),
                                 *(assurance.get("limitations") or ())]]
                handles["assurance"].tooltip("\n".join(detail_lines))

            sig = _actions_sig(p, pres, live)
            if sig != handles["actions_sig"]:
                handles["actions_sig"] = sig
                handles["actions"].clear()
                with handles["actions"]:
                    _render_actions(p, pres, live)

            issues = pres["issues"]
            if handles["issues_sig"] != _issue_summary(issues):
                handles["issues_sig"] = _issue_summary(issues)
                handles["issues"].clear()
                handles["issues"].set_visibility(bool(issues))
                if issues:
                    with handles["issues"]:
                        worst = "error" if any(i["severity"] == "error" for i in issues) \
                            else "warning"
                        ui.icon("report_problem").style(
                            f"color:{_SEVERITY_COLOR[worst]};font-size:1rem")
                        ui.label(_issue_summary(issues)).classes("text-xs") \
                            .style(f"color:{_SEVERITY_COLOR[worst]}") \
                            .tooltip("\n".join(
                                f"{i['severity']}: {i['message']}" for i in issues[:8]))

            vis_sig = (p.status, p.is_public, can_private)
            if vis_sig != handles["vis_sig"]:
                handles["vis_sig"] = vis_sig
                handles["visibility"].clear()
                handles["visibility"].set_visibility(p.status in ("ok", "review_required"))
                if p.status in ("ok", "review_required"):
                    with handles["visibility"]:
                        _render_visibility(p)

        def _render_actions(p, pres, live) -> None:
            # Open deep-links into the workspace, which attaches to the live run
            # when there is one (see index()'s ?project= branch).
            if p.dir_path or live is not None:
                ui.button("Open", icon="folder_open",
                          on_click=lambda pp=p: ui.navigate.to(
                              f"/?project={pp.id}")) \
                    .props("flat dense no-caps")
            action = pres["action"]
            if action == "answer":
                ui.button("Answer questions", icon="help",
                          on_click=lambda pp=p: ui.navigate.to(f"/?project={pp.id}")) \
                    .props("flat dense no-caps").style("color:#a78bfa") \
                    .tooltip("Open the design and answer its questions")
            elif action == "continue":
                ui.button("Continue design", icon="play_arrow",
                          on_click=lambda pp=p: ui.navigate.to(f"/?project={pp.id}")) \
                    .props("flat dense no-caps color=primary")
            elif action in ("rebuild", "revalidate"):
                label = "Revalidate electrical plan" if action == "revalidate" else "Rebuild board"
                ui.button(label, icon="restart_alt",
                          on_click=lambda pp=p: ui.navigate.to(f"/?project={pp.id}")) \
                    .props("flat dense no-caps")
            elif action == "support":
                ui.button("Get help", icon="support_agent",
                          on_click=lambda pp=p: ui.navigate.to(f"/?project={pp.id}")) \
                    .props("flat dense no-caps")
            elif action == "new_from_brief" and p.brief:
                # No recoverable workspace: start over from the saved brief. No run
                # starts until the user clicks Design, so no quota slot is spent.
                ui.button("Start a new design from this brief", icon="replay",
                          on_click=lambda pp=p: ui.navigate.to(
                              f"/?prompt={quote(pp.brief or '')}")) \
                    .props("flat dense no-caps")
            if pres.get("review_zip"):
                ui.button("Download editable draft source (.zip)", icon="download",
                          on_click=lambda pid=p.id, gen=p.attempt_generation:
                          _download_review_project(pid, gen)) \
                    .props("flat dense no-caps") \
                    .tooltip("Editable source only; not approved for fabrication.")
            if pres["download_ready"] and pres["zip_path"]:
                assurance = pres.get("assurance") or {}
                btn = ui.button("Download", icon="download",
                                on_click=lambda pid=p.id, gen=p.attempt_generation, zp=pres["zip_path"]:
                                _download_current_fab(pid, gen, zp)) \
                    .props("flat dense no-caps")
                if assurance.get("level") == "verified":
                    btn.tooltip("Download the package whose export was independently verified.")
                else:
                    btn.tooltip("Download the generated KiCad package. Independent fulfilment "
                                "verification is not recorded for this export — review before "
                                "fabrication.")
            if p.dir_path and is_admin(user):
                ui.button("Evaluate", icon="fact_check",
                          on_click=lambda pp=p: open_eval_dialog(
                              pp.dir_path, _project_display_name(pp))) \
                    .props("flat dense no-caps").style("color:#a78bfa")
            # Delete is offered only for a project with no live worker, so an
            # in-flight run can't be purged from under itself; the handler
            # re-checks liveness + ownership before deleting.
            if live is None:
                ui.button("Delete", icon="delete",
                          on_click=lambda pp=p: _ask_delete(pp)) \
                    .props("flat dense no-caps").style("color:#f87171") \
                    .mark("row-delete")

        def _render_visibility(p) -> None:
            if can_private:
                sw = ui.switch("Public in the community", value=p.is_public)

                def _flip(e, pid=p.id):
                    # A long-lived page can outlive a logout or a plan change.
                    actor = _current_user()
                    if not _can_make_private(actor):
                        ui.notify("Only paid plans can change visibility.", color="warning")
                        return
                    if actor.id != user.id:
                        ui.notify("This project is no longer available.", color="warning")
                        return
                    _store().set_visibility(pid, bool(e.value))
                    _store().reindex_search(pid)
                    ui.notify("Now public in the community." if e.value
                              else "Now private.", color="positive")

                sw.on_value_change(_flip)
            else:
                with ui.row().classes("items-center gap-1"):
                    ui.icon("public" if p.is_public else "lock").classes("text-sm") \
                        .style("color:#34d399" if p.is_public else "color:#94a3b8")
                    ui.label("Public in the community browser" if p.is_public else
                             "Private (retained after downgrade)") \
                        .classes("text-xs").style("color:#94a3b8")

        def _refresh_rows(*, force: bool = False) -> None:
            """Repaint the list: one projects query + one build-job query per
            refresh, disk reads cached by mtime, rows updated in place."""
            shown = _roster()
            jobs = {}
            try:
                jobs = _store().project_build_jobs(user.id)
            except Exception:
                jobs = {}
            ids = [p.id for p in shown]
            if force or ids != row_order or (rows and not shown):
                rows_box.clear()
                rows.clear()
                row_order[:] = ids
                with rows_box:
                    if not shown:
                        ui.label("No projects yet. Describe a board in the "
                                 "workspace to begin.") \
                            .classes("text-sm").style("color:#64748b")
                        return
                    for p in shown:
                        live = _LIVE_RUNS.get(p.id)
                        pres = _project_presentation(
                            p, live=live, job=jobs.get(p.id),
                            activity=(live or {}).get("activity"))
                        handles = _build_row(p, pres, live)
                        rows[p.id] = handles
                        _paint_row(handles, p, pres, live)
                return
            for p in shown:
                live = _LIVE_RUNS.get(p.id)
                pres = _project_presentation(
                    p, live=live, job=jobs.get(p.id),
                    activity=(live or {}).get("activity"))
                _paint_row(rows[p.id], p, pres, live)

        _refresh_rows(force=True)
        # Poll while the page is connected (the timer stops with the websocket), so
        # a run that starts, queues, or finishes anywhere shows up here without a
        # manual reload.
        ui.timer(2.0, _refresh_rows)


# --------------------------------------------------------------------------- #
# Pricing + billing (Stripe Checkout / Customer Portal). The /pricing page is
# public marketing (no model calls, like the landing page); the /billing/*
# pages are thin authed redirects into Stripe-hosted flows, so no card form
# ever renders here. Tier sync happens in the /billing/webhook endpoint above.
# --------------------------------------------------------------------------- #

def _pricing_bullets(tier_key: str, info: dict) -> list[str]:
    """Feature bullets per tier, with the quota numbers taken from TIERS so the
    page can never disagree with what quota_status actually enforces."""
    period = "week" if info["window_days"] <= 7 else "month"
    designs = f"{info['limit']} full design{'s' if info['limit'] != 1 else ''} a {period}"
    if tier_key == "free":
        return [designs,
                "The whole pipeline: schematic, real parts, placed + routed",
                "Projects are public and cloneable in the community",
                "No credit card required"]
    if tier_key == "pro":
        return [designs,
                "Everything in Free, with real headroom",
                "Keep projects private",
                "Cancel anytime in the billing portal"]
    return [designs,
            "Keep projects private",
            "Room to iterate on real products",
            "Cancel anytime in the billing portal"]


def _pricing_cta(user, tier_key: str, billing_on: bool) -> tuple[str, str | None]:
    """(label, href) for a tier card's button; href None renders a disabled
    chip. Logged-out paid CTAs route to signup first (hard rule: no checkout,
    nothing chargeable, before an account exists)."""
    if user is None:
        return ("Start free", "/signup") if tier_key == "free" \
            else (f"Get {TIERS[tier_key]['label']}", "/signup")
    if user.tier == tier_key:
        return ("Current plan", None)
    if tier_key == "free":
        # Paid users downgrade by cancelling in the portal, not by "buying" free.
        return ("Your plan if you cancel", None)
    if not billing_on:
        return ("Coming soon", None)
    verb = "Switch to" if user.tier in ("pro", "max") else "Upgrade to"
    return (f"{verb} {TIERS[tier_key]['label']}", f"/billing/checkout?tier={tier_key}")


def _render_pricing(user, error: str = "") -> None:
    """The public pricing page: three tier cards driven from TIERS, plus a small
    FAQ. Static marketing chrome shared with the landing page (kc_landing.css);
    deliberately no kc-reveal/JS dependency, so it renders fully without
    kc_landing.js."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    ui.add_head_html('<link rel="stylesheet" href="/static/kc_landing.css">')

    billing_on = Settings.from_env().billing_enabled
    cards = []
    for key, info in TIERS.items():
        label, href = _pricing_cta(user, key, billing_on)
        featured = key == "pro"
        price = (f'<span class="kc-price-n">${info["price_usd"]}</span>'
                 '<span class="kc-price-per">/month</span>') if info["price_usd"] \
            else '<span class="kc-price-n">$0</span>'
        bullets = "".join(f"<li>{b}</li>" for b in _pricing_bullets(key, info))
        cta = (f'<a class="kc-btn {"kc-btn-primary" if featured else "kc-btn-ghost"} '
               f'kc-price-cta" href="{href}">{label}</a>') if href \
            else f'<span class="kc-price-chip">{label}</span>'
        badge = '<span class="kc-badge kc-price-pop">Most popular</span>' if featured else ""
        cards.append(
            f'<div class="kc-price-card{" kc-price-featured" if featured else ""}">'
            f'{badge}<h3>{info["label"]}</h3>'
            f'<div class="kc-price">{price}</div>'
            f'<ul class="kc-price-feats">{bullets}</ul>{cta}</div>')

    nav_actions = (
        '<a class="kc-nav-signin" href="/">Workspace</a>' if user else
        '<a class="kc-nav-signin" href="/login">Sign in</a>'
        '<a class="kc-btn kc-btn-primary" href="/signup">Start building</a>')
    error_banner = ('<p class="kc-price-error">We could not start checkout. '
                    'If you have a checkout in progress, complete it or contact '
                    'billing support before trying again.</p>') if error else ""

    faq = "".join(
        f'<div class="kc-faq-item"><h3>{q}</h3><p>{a}</p></div>' for q, a in (
            ("Can I cancel anytime?",
             "Yes. Manage billing on your profile opens the Stripe portal; "
             "cancelling stops renewal and your plan runs to the end of the "
             "period you already paid for."),
            ("Do I need a credit card for Free?",
             "No. The free tier only needs an email address."),
            ("How does payment work?",
             "Monthly card subscription handled by Stripe. KiCraft never sees "
             "or stores your card number."),
            ("What happens to my projects if I downgrade?",
             "They stay yours. Designs you made private stay private; new "
             "projects follow your current plan's rules.")))

    html = f"""
<div class="kc-landing">
  <div class="kc-nav"><div class="kc-wrap kc-nav-inner">
    <div class="kc-brand"><a class="kc-logo kc-grad" href="/"
      style="text-decoration:none">KiCraft</a>
      <span class="kc-tag">design a PCB from a sentence</span></div>
    <div class="kc-nav-actions">{nav_actions}</div>
  </div></div>

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-kicker">Pricing</div>
      <h2 class="kc-h2">Simple plans, real boards</h2>
      <p class="kc-lead">Every plan runs the full pipeline: hierarchical
        schematic, real orderable parts, placement, routing, and fab-ready
        output. Paid plans add headroom and private projects.</p>
      {error_banner}
      <div class="kc-pricing">{"".join(cards)}</div>
      <p class="kc-price-fine">Prices in USD. Subscriptions renew monthly and
        can be cancelled anytime; payment is processed by Stripe.</p>
    </div>
  </section>

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-kicker">Questions</div>
      <h2 class="kc-h2">Pricing FAQ</h2>
      <div class="kc-faq">{faq}</div>
    </div>
  </section>

  <footer class="kc-foot"><div class="kc-wrap kc-foot-inner">
    <span>&copy; KiCraft &middot; A <a href="https://laforestlabs.com" target="_blank"
      rel="noopener">LaForest Labs</a> product</span>
    <div class="kc-foot-links">
      <a href="/terms" target="_blank" rel="noopener">Terms of Service</a>
      <a href="/privacy" target="_blank" rel="noopener">Privacy Policy</a>
      <a href="/login">Sign in</a>
    </div>
  </div></footer>
</div>
"""
    ui.html(html, sanitize=False)


@ui.page("/pricing")
def pricing_page(error: str = ""):
    _render_pricing(_current_user(), error=error)


@ui.page("/billing/checkout")
async def billing_checkout_page(tier: str = ""):
    """Authed redirect into Stripe Checkout for `tier` (or into the Customer
    Portal when the user already has a live subscription; switching plans there
    avoids a second subscription). The Stripe call runs off the event loop."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/signup")
    settings = Settings.from_env()
    if tier not in ("pro", "max") or not settings.billing_enabled:
        return RedirectResponse("/pricing")
    try:
        url = await asyncio.to_thread(
            billing.checkout_or_portal_url, _store(), settings, user, tier,
            billing.gateway(settings))
    except Exception as e:
        print(f"[billing] checkout failed for user {user.id}: {e}", flush=True)
        return RedirectResponse("/pricing?error=checkout")
    return RedirectResponse(url)


@ui.page("/billing/portal")
async def billing_portal_page():
    """Authed redirect into the Stripe Customer Portal (update card, switch
    plan, cancel, download invoices)."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    settings = Settings.from_env()
    if not (settings.billing_enabled and user.stripe_customer_id):
        return RedirectResponse("/profile")
    try:
        url = await asyncio.to_thread(
            billing.portal_url, _store(), settings, user, billing.gateway(settings))
    except Exception as e:
        print(f"[billing] portal failed for user {user.id}: {e}", flush=True)
        return RedirectResponse("/profile")
    return RedirectResponse(url)


@ui.page("/billing/success")
async def billing_success_page(session_id: str = ""):
    """Where Stripe Checkout returns on success. Syncs the subscription
    immediately (after confirming the session belongs to this user), so the
    upgrade shows without waiting on the webhook; the webhook remains the
    authoritative path for everything afterwards."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    settings = Settings.from_env()
    if settings.billing_enabled and session_id:
        try:
            outcome = await asyncio.to_thread(
                billing.sync_from_checkout_session, _store(), settings, user,
                session_id, billing.gateway(settings))
            print(f"[billing] success-page sync user {user.id}: {outcome}",
                  flush=True)
        except Exception as e:
            # The webhook will still land the upgrade; never fail the page.
            print(f"[billing] success-page sync failed for user {user.id}: {e}",
                  flush=True)
    fresh = _store().get_user(user.id) or user
    q = _store().quota_status(fresh)

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    with ui.card().classes("absolute-center w-96 items-center gap-2") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.icon("check_circle").classes("text-4xl").style("color:#34d399")
        ui.label(f"You're on {q['label']}").classes("text-xl font-bold text-white")
        period = "week" if q["window_days"] <= 7 else "month"
        if q.get("unlimited"):
            ui.label("Unlimited designs (staff).") \
                .classes("text-sm").style("color:#94a3b8")
        else:
            ui.label(f"{q['remaining']} of {q['limit']} designs available this "
                     f"{period}.").classes("text-sm").style("color:#94a3b8")
        ui.label("A receipt is on its way from Stripe. Manage or cancel the "
                 "subscription anytime from your profile.") \
            .classes("text-xs text-center").style("color:#64748b")
        ui.button("Start designing", icon="rocket_launch",
                  on_click=lambda: ui.navigate.to("/")).classes("w-full")
        ui.button("Go to profile", on_click=lambda: ui.navigate.to("/profile")) \
            .props("flat dense no-caps").classes("text-xs")




# --------------------------------------------------------------------------- #
# Public project browser: a searchable, cross-user catalog of public, completed
# designs. Free users' projects are public; paid users' are private by default
# (toggle on /profile). Anyone can clone a public project into their own account.
# Reuses the samples card grid, the parts search idiom, the KiCanvas helpers, and
# the capability-token file serving -- the privacy boundary is that a file token
# is only ever minted for a project that passes _public_project_or_none.
# --------------------------------------------------------------------------- #
_QUALITY_CHIP = {
    "fab_ready": ("Synthesis checks passed", "#34d399"),
    "erc_errors": ("Has ERC issues", "#fbbf24"),
    "unverified": ("Unverified", "#64748b"),
}


def _quality_chip(quality) -> None:
    """A small colored badge for a project's build quality."""
    label, color = _QUALITY_CHIP.get(quality or "unverified", _QUALITY_CHIP["unverified"])
    ui.label(label).classes("text-xs rounded").style(
        f"background:var(--kc-bg);border:1px solid {color};color:{color};padding:1px 8px")


def _stat_icon(icon: str, n) -> None:
    """An icon + count pair (views / clones / likes) for a card or detail header."""
    with ui.row().classes("items-center gap-1").style("color:#64748b"):
        ui.icon(icon).style("font-size:15px")
        ui.label(str(n or 0)).classes("text-xs")


def _can_make_private(user) -> bool:
    """Whether a user's plan may keep a project private. Free projects are always
    public (the community rule); only paid (pro/max) plans can opt out. Re-checked
    server-side on every visibility/clone mutation, not just in the UI."""
    return bool(user is not None and getattr(user, "tier", None) in ("pro", "max"))


def _quality_badge_from_ws(ws: Path | None) -> str:
    """Derive the catalog quality badge from a finished run's synthesis check (in
    the workspace): 'fab_ready' = passed clean, 'erc_errors' = ran but failed,
    'unverified' = no readable check. Mirrors eval.artifacts.parse_synthesis_check
    without importing the eval layer into the server."""
    if ws is None:
        return "unverified"
    try:
        sc = json.loads(
            (_kicraft_dir(ws) / "synthesis_check.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unverified"
    if not isinstance(sc, dict) or sc.get("status") is None:
        return "unverified"
    failed = sc.get("failed_checks")
    if failed is None:
        failed = [c.get("name") for c in (sc.get("checks") or []) if c.get("ok") is False]
    return "fab_ready" if (sc.get("status") == "ok" and not failed) else "erc_errors"


def _board_thumb_url(dir_path, stem) -> str | None:
    """A small board-preview URL for a browse card: the routed front render of the
    project's first leaf (falling back to its placement render), served via a signed
    token. None when no render exists yet (the card shows a placeholder)."""
    gen = _persisted_generated_dir(dir_path, stem)
    if gen is None:
        return None
    sub = gen / ".experiments" / "subcircuits"
    if not sub.is_dir():
        return None
    best = None
    for leaf in sorted(sub.iterdir()):
        renders = leaf / "renders"
        if not renders.is_dir():
            continue
        routed = _latest_render(renders, "routed_front_all")
        if routed is not None:
            best = routed
            break
        if best is None:
            best = _latest_render(renders, "pre_route_front_all")
    if best is None:
        return None
    tok = _register_project_dir(gen)
    rel = best.relative_to(gen).as_posix()
    return f"/project/{tok}/render/{rel}?v={int(best.stat().st_mtime)}"


def _board_source(gen: Path, stem: str, token: str):
    """(url, filename) for the project's board PCB, or None. Prefers <stem>.kicad_pcb
    (the file KiCanvas + serve_project_file expect in the dir root)."""
    cand = gen / f"{stem}.kicad_pcb"
    if cand.is_file():
        return (f"/project/{token}/{cand.name}", cand.name)
    pcbs = sorted(gen.glob("*.kicad_pcb"))
    if pcbs:
        return (f"/project/{token}/{pcbs[0].name}", pcbs[0].name)
    return None


def _load_persisted_state(dir_path) -> dict | None:
    """Read a persisted project's state.json for the detail page's BOM. The
    metadata dir is always `.kicraft/` via _state_path (one layout, no fallback;
    pre-Phase-4a projects were purged). None if unreadable."""
    if not dir_path:
        return None
    p = _state_path(Path(dir_path))
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _public_project_or_none(project_id):
    """The project for a public, completed id, else None. This is the detail page's
    privacy gate: a file token is minted only for a non-None result, so a private,
    failed, or missing project's files are never served through the public page."""
    try:
        pid = int(project_id)
    except (TypeError, ValueError):
        return None
    p = _store().get_project(pid)
    if p is None or p.status not in ("ok", "review_required") or not p.is_public:
        return None
    return p


def _rebase_cloned_artifacts(src: Path, dst: Path) -> None:
    """Point copied artifact paths at the clone, never back at the source."""
    path = _state_path(dst)
    if not path.is_file():
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    artifacts = state.get("artifacts")
    if not isinstance(artifacts, dict):
        return
    source_root = src.resolve()

    def rebase(value):
        if value is None:
            return None
        candidate = Path(value)
        candidate = candidate if candidate.is_absolute() else src / candidate
        relative = candidate.resolve().relative_to(source_root)
        copied = dst / relative
        if not copied.exists():
            raise ValueError("artifact was not included in the cloned project")
        return str(copied)

    for key in ("project_dir", "root_sch", "kicad_pro", "autoplacer_json",
                "custom_footprint_dir", "routed_pcb", "fab_zip", "step_file",
                "board_3d_png", "layout_history_manifest"):
        if artifacts.get(key) is not None:
            artifacts[key] = rebase(artifacts[key])
    if artifacts.get("leaf_schs") is not None:
        artifacts["leaf_schs"] = [rebase(value) for value in artifacts["leaf_schs"]]
    atomic_write_text(path, json.dumps(state, indent=2) + "\n")


def _clone_project(source, cloner, make_private: bool):
    # Serialize in-process attempt starts and clone snapshots of the same board.
    with _ATTEMPT_LOCK:
        return _clone_project_locked(source, cloner, make_private)


def _clone_project_locked(source, cloner, make_private: bool):
    """Copy a source project into ``cloner``'s account as a new, re-runnable project.

    The caller supplies the source visibility/completion gate. The public detail
    page admits only ``_public_project_or_none`` results; the admin detail page
    performs its own admin-side recheck and may admit private projects. Returns
    (new_project_id, None) on success or (None, reason) on failure. Consumes a
    quota slot like a normal design (it is an owned, re-runnable copy). The copied
    tree keeps the `.kicraft/` + `generated/` layout so the clone opens + rebuilds in
    place. events.jsonl is NOT copied: the clone starts a fresh history."""
    store = _store()
    fresh_source = store.get_project(source.id)
    if (fresh_source is None or fresh_source.status != "ok"
            or (source.is_public and not fresh_source.is_public)
            or _project_run_live({"project_id": source.id, "user_id": source.user_id})):
        return None, "missing"
    source = fresh_source
    # The store reserves quota atomically after validating the source below.
    make_private = bool(make_private and _can_make_private(cloner))
    src = Path(source.dir_path) if source.dir_path else None
    if src is None or src.is_symlink() or not src.is_dir():
        return None, "missing"
    try:
        # Copy the saved design, not another owner's authorization for future decisions.
        pid = store.create_project(cloner.id, source.brief or "", is_public=not make_private)
    except ProductionDraining:
        return None, "draining"
    if pid is None:
        return None, "quota"
    dst = store.projects_dir / str(cloner.id) / str(pid)
    zip_path = None
    try:
        # Copy only the selected project, not historical generations, and never
        # follow or retain symlinked evidence.
        current = _discover_generated_dir(src)
        if current is None:
            saved = _load_persisted_state(src)
            if not isinstance(saved, dict) or saved.get("artifacts") is not None:
                raise ValueError("source has no current project")
        relative = current.relative_to(src) if current is not None else None
        ancestors = ([src.joinpath(*relative.parts[:i])
                      for i in range(1, len(relative.parts) + 1)]
                     if relative is not None else [])
        for candidate in (src / ".kicraft", src / "brief.txt",
                          src / "kicraft_project.zip", *ancestors):
            if candidate.is_symlink():
                raise ValueError("source contains a symlink")
        for tree in (src / ".kicraft", current):
            if tree is not None and tree.is_dir() and any(p.is_symlink() for p in tree.rglob("*")):
                raise ValueError("source contains a symlink")
        dst.mkdir(parents=True, exist_ok=True)
        if (src / "brief.txt").is_file():
            shutil.copy2(src / "brief.txt", dst / "brief.txt")
        trees = [(src / ".kicraft", dst / ".kicraft")]
        if current is not None:
            trees.append((current, dst / relative))
        for tree, target in trees:
            if tree.is_dir():
                shutil.copytree(tree, target, dirs_exist_ok=True, symlinks=True)
                if any(p.is_symlink() for p in target.rglob("*")):
                    raise ValueError("source changed to contain a symlink")
        _rebase_cloned_artifacts(src, dst)
        if current is not None and source.attempt_generation == 0:
            release = _current_release_zip(src, source.attempt_generation)
            if release and release[0] == source.zip_path:
                source_zip = Path(release[0])
                copied_zip = dst / source_zip.name
                with _open_release_archive(source_zip) as stream:
                    if _draft_file_id(os.fstat(stream.fileno())) != release[1]:
                        raise ValueError("source release changed during clone")
                    with copied_zip.open("wb") as target:
                        shutil.copyfileobj(stream, target)
                shutil.copy2(source_zip.with_suffix(".receipt.json"),
                             copied_zip.with_suffix(".receipt.json"))
                if _current_release_zip(dst, 0) is None:
                    raise ValueError("cloned release does not match copied evidence")
                zip_path = str(copied_zip)
        after = store.get_project(source.id)
        if (after is None or after.status != "ok"
                or after.attempt_generation != source.attempt_generation
                or (source.is_public and not after.is_public)):
            raise ValueError("source changed during clone")
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        try:
            store.finish_project(pid, "failed")  # free the reserved quota slot
        except Exception:
            pass
        return None, "copy_error"
    store.finish_project(pid, "ok", stem=source.project_stem, cost_usd=None,
                         dir_path=str(dst), zip_path=zip_path)
    store.set_cloned_from(pid, source.id)
    if source.quality:
        store.set_quality(pid, source.quality)
    store.increment_clone_count(source.id)
    try:
        store.reindex_search(pid)  # make the clone searchable if it is public
    except Exception:
        pass
    return pid, None


def _project_card(r: dict) -> None:
    """One browse-grid card for a public project dict (from list_public_projects)."""
    stem = _project_display_name(r)
    is_draft = r.get("status") == "review_required"
    # Do not mint a preview capability for an unchecked (possibly stale) draft.
    thumb = None if is_draft else _board_thumb_url(r.get("dir_path"), r.get("project_stem"))
    card = ui.card().classes("w-72 gap-1 cursor-pointer") \
        .style("background:var(--kc-surface);border:1px solid var(--kc-border)")
    with card:
        if thumb:
            ui.image(thumb).props("fit=contain") \
                .style("height:150px;background:#0a0f1e").classes("w-full rounded")
        else:
            with ui.element("div").classes("w-full rounded flex items-center justify-center") \
                    .style("height:150px;background:#0a0f1e"):
                ui.icon("developer_board").style("color:var(--kc-border-strong);font-size:46px")
        with ui.row().classes("w-full items-center justify-between gap-1"):
            ui.label(stem).classes("text-base font-semibold text-white")
            _quality_chip(r.get("quality"))
        if is_draft:
            ui.label("Draft — not approved for fabrication").classes("text-xs") \
                .style("color:#eab308")
        with ui.row().classes("items-center gap-3"):
            _stat_icon("visibility", r.get("view_count"))
            _stat_icon("content_copy", r.get("clone_count"))
            _stat_icon("favorite", r.get("like_count"))
        brief = (r.get("brief") or "").strip()
        if brief:
            ui.label(brief).classes("text-xs").style(
                "color:#94a3b8;display:-webkit-box;-webkit-line-clamp:2;"
                "-webkit-box-orient:vertical;overflow:hidden")
    card.on("click", lambda rr=r: ui.navigate.to(f"/p/{rr['id']}"))


@ui.page("/browse")
def browse_page():
    """The community browser: every public, completed design, searchable by part or
    function and sortable by popularity / newest / most-cloned. Login + consent gated
    like the rest of the app; cloning and liking happen on a project's detail page."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("community browser").classes("text-sm kc-tagline").style("color:#94a3b8")
        ui.button("Back to workspace", icon="arrow_back",
                  on_click=lambda: ui.navigate.to("/")) \
            .props("flat dense no-caps color=white").classes("text-xs")

    PAGE = 24
    state = {"offset": 0, "deb": None}

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1200px"):
        ui.label("Community projects").classes("text-2xl font-bold text-white")
        ui.label("Browse boards the KiCraft community has built. Search by a part "
                 "(like esp32) or by what it does (like plant watering), then open "
                 "one to view it and clone it into your own workspace.") \
            .classes("text-sm").style("color:#94a3b8")

        with ui.row().classes("w-full items-center gap-3"):
            search = ui.input(
                placeholder="Search by part (esp32) or function (plant watering)…") \
                .props("dense outlined clearable dark").classes("flex-grow") \
                .style("min-width:240px")
            sort_toggle = ui.toggle(
                {"popularity": "Popular", "new": "New", "clones": "Most clones"},
                value="popularity").props("dense no-caps")
            badge_toggle = ui.toggle(
                {"all": "All", "fab_ready": "Synthesis checks passed", "erc_errors": "Has ERC issues"},
                value="all").props("dense no-caps")
        count_label = ui.label().classes("text-xs").style("color:#64748b")
        grid = ui.row().classes("w-full flex-wrap gap-4")
        more_row = ui.row().classes("w-full justify-center")

        def _q():
            return (search.value or "").strip() or None

        def _badge():
            return None if badge_toggle.value == "all" else badge_toggle.value

        def _maybe_more(total):
            more_row.clear()
            if state["offset"] < total:
                with more_row:
                    ui.button(f"Load more ({total - state['offset']} more)",
                              on_click=load_more).props("flat no-caps color=primary")

        def add_cards(rows):
            with grid:
                for r in rows:
                    _project_card(r)

        def render():
            grid.clear()
            state["offset"] = 0
            q, badge = _q(), _badge()
            total = _store().count_public_projects(query=q, badge=badge)
            rows = _store().list_public_projects(
                sort=sort_toggle.value, query=q, badge=badge, limit=PAGE, offset=0)
            suffix = " found" if (q or badge) else ""
            count_label.text = f"{total} project{'' if total == 1 else 's'}{suffix}"
            add_cards(rows)
            state["offset"] = len(rows)
            _maybe_more(total)

        def load_more():
            q, badge = _q(), _badge()
            rows = _store().list_public_projects(
                sort=sort_toggle.value, query=q, badge=badge,
                limit=PAGE, offset=state["offset"])
            add_cards(rows)
            state["offset"] += len(rows)
            _maybe_more(_store().count_public_projects(query=q, badge=badge))

        def schedule_render():
            if state["deb"] is not None:
                state["deb"].cancel()
            state["deb"] = ui.timer(0.25, render, once=True)  # debounce typing

        search.on_value_change(lambda: schedule_render())
        sort_toggle.on_value_change(lambda: render())
        badge_toggle.on_value_change(lambda: render())
        render()


@ui.page("/p/{project_id}")
def public_project_page(project_id: str):
    """A public project's detail page: schematic + board (KiCanvas), BOM, community
    metrics, and the Like + Clone actions. Login + consent gated. A private, failed,
    or missing project renders a neutral 'not available' panel and mints no token."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("community project").classes("text-sm kc-tagline").style("color:#94a3b8")
        ui.button("Back to browse", icon="arrow_back",
                  on_click=lambda: ui.navigate.to("/browse")) \
            .props("flat dense no-caps color=white").classes("text-xs")

    p = _public_project_or_none(project_id)
    if p is None:
        with ui.column().classes("w-full mx-auto p-8 gap-2 items-center") \
                .style("max-width:760px"):
            ui.icon("lock").style("color:#64748b;font-size:40px")
            ui.label("This project isn't available.").classes("text-lg text-white")
            ui.label("It may be private, still building, or no longer exists.") \
                .classes("text-sm").style("color:#94a3b8")
            ui.button("Browse community projects", icon="travel_explore",
                      on_click=lambda: ui.navigate.to("/browse")).props("flat no-caps")
        return

    # One view per browser session per project, so a refresh doesn't inflate the count.
    viewed = app.storage.user.setdefault("viewed_projects", [])
    if p.id not in viewed:
        try:
            _store().record_view(p.id)
        except Exception:
            pass
        viewed.append(p.id)
        app.storage.user["viewed_projects"] = viewed

    is_draft = p.status == "review_required"
    current_draft = _project_presentation(p)["review_zip"] if is_draft else None
    # Directory capabilities are not revoked on privacy changes. Do not issue
    # one from the public listing for a draft's owner-only editable sources.
    gen = None if is_draft else _persisted_generated_dir(p.dir_path, p.project_stem)
    token = _register_project_dir(gen) if gen else None

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1200px"):
        with ui.row().classes("w-full items-center justify-between gap-2"):
            ui.label(_project_display_name(p)) \
                .classes("text-2xl font-bold text-white")
            _quality_chip(p.quality)
        if is_draft:
            ui.label("Draft ready — USB fabrication confirmation needed" if current_draft else
                     "Saved draft unavailable — not approved for fabrication") \
                .classes("text-sm").style("color:#eab308")
        if (p.brief or "").strip():
            ui.label(p.brief).classes("text-sm").style("color:#94a3b8")

        with ui.row().classes("items-center gap-4 flex-wrap"):
            _stat_icon("visibility", p.view_count)
            _stat_icon("content_copy", p.clone_count)
            like_state = {"liked": _store().has_liked(user.id, p.id), "n": p.like_count}

            def _refresh_like():
                like_btn.props(
                    f"icon={'favorite' if like_state['liked'] else 'favorite_border'}")
                like_btn.set_text(str(like_state["n"]))

            def _on_like():
                like_state["liked"] = _store().toggle_like(user.id, p.id)
                fresh = _store().get_project(p.id)
                like_state["n"] = fresh.like_count if fresh else like_state["n"]
                _refresh_like()

            like_btn = ui.button(on_click=_on_like) \
                .props("flat dense no-caps color=white").classes("text-xs")
            _refresh_like()
            if p.status == "ok":
                _clone_button(p, user)
            ui.label("Community project").classes("text-xs").style("color:#64748b")

        if gen and token:
            srcs = _schematic_sources(gen, p.project_stem or "", token)
            if srcs:
                with ui.card().classes("w-full") \
                        .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                    _render_synth_view(srcs, p.project_stem or "", gen)
            board = _board_source(gen, p.project_stem or "", token)
            if board:
                with ui.card().classes("w-full") \
                        .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                    ui.label("Board").classes("text-xs font-medium").style("color:#94a3b8")
                    KiCanvasView([KiCanvasSource(board[0], board[1])], height="h-[520px]")
        elif current_draft:
            ui.label("Editable sources are available only to the project owner.") \
                .classes("text-sm").style("color:#64748b")
        else:
            ui.label("This project's files aren't available to preview.") \
                .classes("text-sm").style("color:#64748b")

        _render_bom_table(_load_persisted_state(p.dir_path))


def _clone_button(source, user) -> None:
    """Render the Clone action: paid users get a 'make private' dialog (private by
    default), free users clone publicly in one click. The tier gate is re-checked in
    _clone_project, so the dialog is convenience, not the security boundary."""
    def do_clone(make_private):
        pid, err = _clone_project(source, user, make_private)
        if err == "draining":
            ui.notify(str(ProductionDraining()), color="warning")
            return
        if err == "quota":
            ui.notify("You've used your design quota for this period. "
                      "See /pricing to upgrade.",
                      color="warning")
            return
        if err is not None or pid is None:
            ui.notify("Couldn't clone this project. Please try again.", color="negative")
            return
        ui.notify("Cloned into your workspace.", color="positive")
        # Deep-link straight into the fresh copy: a plain "/" runs the default
        # pick, where an older parked run would outrank the new clone.
        ui.navigate.to(f"/?project={pid}")

    if _can_make_private(user):
        def open_dialog():
            with ui.dialog() as dlg, ui.card().classes("gap-2") \
                    .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                ui.label("Clone this project").classes("text-base font-bold text-white")
                ui.label("A copy lands in your workspace; you can open and re-run it.") \
                    .classes("text-xs").style("color:#94a3b8")
                priv = ui.switch("Make my clone private", value=True)
                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat no-caps")
                    ui.button("Clone",
                              on_click=lambda: (dlg.close(), do_clone(priv.value))) \
                        .props("color=primary unelevated no-caps")
            dlg.open()
        ui.button("Clone", icon="content_copy", on_click=open_dialog) \
            .props("color=primary unelevated no-caps")
    else:
        ui.button("Clone", icon="content_copy", on_click=lambda: do_clone(False)) \
            .props("color=primary unelevated no-caps")


def _render_bom_table(state) -> None:
    """A compact, read-only bill of materials for the detail page."""
    parts = (((state or {}).get("bom") or {}).get("parts")) or []
    with ui.card().classes("w-full gap-1") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label(f"Bill of materials ({len(parts)} parts)") \
            .classes("text-xs font-medium").style("color:#94a3b8")
        if not parts:
            ui.label("No parts listed.").classes("text-xs").style("color:#64748b")
            return
        with ui.row().classes("w-full items-center gap-2 text-xs font-bold") \
                .style("color:#64748b"):
            ui.label("ref").style("width:64px")
            ui.label("value").style("width:170px")
            ui.label("mpn / sourcing").classes("flex-grow")
            ui.label("sheet").style("width:120px")
        for prt in parts:
            with ui.row().classes("w-full items-center gap-2 text-xs") \
                    .style("border-top:1px solid var(--kc-border);padding:3px 0"):
                ui.label(str(prt.get("ref") or "")).classes("font-mono") \
                    .style("width:64px;color:#e2e8f0")
                ui.label(str(prt.get("value") or "")).style("width:170px;color:#cbd5e1")
                ui.label(str(prt.get("mpn") or prt.get("sourcing_note") or "")) \
                    .classes("flex-grow font-mono").style("color:#94a3b8")
                ui.label(str(prt.get("sheet") or "")).style("width:120px;color:#64748b")
            for accessory in prt.get("accessories") or ():
                ui.label(
                    f"Hand-fit for {prt.get('ref')}: {accessory.get('quantity')} × "
                    f"{accessory.get('mpn')} ({accessory.get('lcsc')})"
                ).classes("text-xs pl-4").style("color:#94a3b8")


@ui.page("/samples")
def samples_page():
    """Logged-in explorer for the showcase boards: open any sample's real schematic
    and routed PCB in KiCanvas, or send its brief into the workspace as a starting
    point. Same login + consent gating as the rest of the app. Reuses the app's own
    KiCanvas helpers (_render_synth_view / KiCanvasView), and the files are served
    from the public /samples static mount."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()
    if any(s.has_3d() for s in available_samples()):
        # <model-viewer> (Google @google/model-viewer 4.0.0, BSD-3) — self-hosted
        # like kicanvas.js. The explorer is where the interactive 3D board lives.
        ui.add_head_html(
            '<script type="module" src="/static/model-viewer.min.js"></script>')

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("example boards").classes("text-sm kc-tagline").style("color:#94a3b8")
        ui.button("Back to workspace", icon="arrow_back",
                  on_click=lambda: ui.navigate.to("/")) \
            .props("flat dense no-caps color=white").classes("text-xs")

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1200px"):
        ui.label("Boards KiCraft designed").classes("text-2xl font-bold text-white")
        ui.label("Open one to explore its real schematic and routed board, or use "
                 "its brief as a starting point for your own design.") \
            .classes("text-sm").style("color:#94a3b8")

        samples = available_samples()
        if not samples:
            ui.label("No sample boards are available right now.") \
                .classes("text-sm").style("color:#64748b")
            return

        grid = ui.row().classes("w-full flex-wrap gap-4")
        viewer = ui.column().classes("w-full kc-viewer gap-2")

        def open_sample(s):
            viewer.clear()
            with viewer:
                with ui.row().classes("items-center justify-between w-full mt-2"):
                    ui.label(s.title).classes("text-lg font-bold text-white")
                    ui.button("Use as a starting point", icon="bolt",
                              on_click=lambda ss=s: ui.navigate.to(
                                  f"/?prompt={quote(ss.prompt)}")) \
                        .props("color=primary unelevated")
                ui.label(s.blurb).classes("text-sm").style("color:#94a3b8")
                # Interactive 3D board first (the show-off view), then the real
                # schematic and routed board in KiCanvas.
                _render_sample_3d(s)
                # Schematic and board are both rendered visible (not in tabs/dialogs):
                # a KiCanvas WebGL canvas built inside a hidden container can size to
                # zero and never repaint, so keeping both on-screen avoids that.
                with ui.card().classes("w-full") \
                        .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                    _render_synth_view(s.schematic_sources(), s.stem, s.dir)
                with ui.card().classes("w-full") \
                        .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                    ui.label("Board").classes("text-xs font-medium").style("color:#94a3b8")
                    url, name = s.board_source()
                    KiCanvasView([KiCanvasSource(url, name)], height="h-[520px]")
            ui.run_javascript(
                "document.querySelector('.kc-viewer')?."
                "scrollIntoView({behavior:'smooth',block:'start'})")

        with grid:
            for s in samples:
                card = ui.card().classes("w-72 gap-1 cursor-pointer") \
                    .style("background:var(--kc-surface);border:1px solid var(--kc-border)")
                with card:
                    ui.image(s.board_png_url).props("fit=contain") \
                        .style("height:150px;background:#0a0f1e").classes("w-full rounded")
                    ui.label(s.title).classes("text-base font-semibold text-white")
                    ui.label(f"{s.sheets} sheets / {s.parts} parts / routed") \
                        .classes("text-xs").style("color:#64748b")
                    ui.label(s.blurb).classes("text-xs").style("color:#94a3b8")
                card.on("click", lambda ss=s: open_sample(ss))

@ui.page("/examples/{sample_id}")
def sample_detail_page(sample_id: str):
    """Public detail view for one curated example board.

    The files are prebuilt static assets, so logged-out visitors can inspect the
    3D model, schematic, and routed board without starting a model run. The CTA
    sends signed-in users to the workspace and visitors through signup.
    """
    sample = next((s for s in available_samples() if s.id == sample_id), None)
    if sample is None:
        return PlainTextResponse("Example board not found.\n", status_code=404)

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _mobile_head()
    if sample.has_3d():
        ui.add_head_html(
            '<script type="module" src="/static/model-viewer.min.js"></script>')

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("example board").classes("text-sm kc-tagline").style("color:#94a3b8")
        ui.button("Back to examples", icon="arrow_back",
                  on_click=lambda: ui.navigate.to("/")) \
            .props("flat dense no-caps color=white").classes("text-xs")

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1200px"):
        with ui.row().classes("w-full items-center justify-between gap-2"):
            ui.label(sample.title).classes("text-2xl font-bold text-white")
            ui.button("Use this design as a starting point", icon="bolt",
                      on_click=lambda: ui.navigate.to(
                          f"{'/' if _current_user() else '/signup'}?prompt={quote(sample.prompt)}")) \
                .props("color=primary unelevated")
        ui.label(sample.blurb).classes("text-sm").style("color:#94a3b8")
        ui.label(f"{sample.sheets} sheets / {sample.parts} parts / routed") \
            .classes("text-xs font-mono").style("color:#64748b")

        # The public page gets the same interactive 3D model as the logged-in
        # explorer, with the generated still as an immediate poster fallback.
        _render_sample_3d(sample)

        with ui.card().classes("w-full") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            _render_synth_view(sample.schematic_sources(), sample.stem, sample.dir)
        with ui.card().classes("w-full") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.label("Board").classes("text-xs font-medium").style("color:#94a3b8")
            url, name = sample.board_source()
            KiCanvasView([KiCanvasSource(url, name)], height="h-[520px]")



def _mobile_head() -> None:
    """Load the mobile/tablet-only stylesheet. Every rule in it sits under a
    max-width media query, so desktop (>=1024px) rendering is unaffected."""
    ui.add_head_html('<link rel="stylesheet" href="/static/kc_mobile.css">')


def _library_header(title: str, subtitle_btn_label: str, subtitle_btn_target: str) -> None:
    """Shared dark library header with a single back button."""
    _mobile_head()
    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label(title).classes("text-sm kc-tagline").style("color:#94a3b8")
        ui.button(subtitle_btn_label, icon="arrow_back",
                  on_click=lambda: ui.navigate.to(subtitle_btn_target)) \
            .props("flat dense no-caps color=white").classes("text-xs")


@ui.page("/circuit-preview/{recipe_id}/{filename}")
def circuit_preview(recipe_id: str, filename: str):
    user = _current_user()
    if user is None or user.accepted_terms_version != LEGAL_VERSION:
        return PlainTextResponse("not found", status_code=404)
    from .circuit_catalog import BOARD, SCHEMATIC, get_circuit, reference_assets

    if filename not in (SCHEMATIC, BOARD):
        return PlainTextResponse("not found", status_code=404)
    circuit = get_circuit(recipe_id)
    assets = reference_assets(circuit) if circuit else None
    if not assets:
        return PlainTextResponse("not found", status_code=404)
    return FileResponse(assets.schematic if filename == SCHEMATIC else assets.board,
                        media_type="text/plain", headers={"Cache-Control": "private, no-store"})


def _circuit_page(label: str, target: str):
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _library_header("circuit library", label, target)
    return ui.column().classes("w-full min-w-0 mx-auto p-4 gap-3").style(
        "max-width:1100px;overflow-wrap:anywhere")


@ui.page("/circuits")
def circuits_page():
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")
    from .circuit_library import render_index

    with _circuit_page("Back to workspace", "/"):
        render_index()


@ui.page("/circuits/{recipe_id}")
def circuit_detail_page(recipe_id: str):
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")
    from .circuit_library import render_detail

    with _circuit_page("Back to library", "/circuits"):
        render_detail(recipe_id)


def _tier_badge(tier) -> None:
    """A small badge marking a part as Standard (vendored) vs the user's own."""
    ui.badge(tier_label(tier),
             color="primary" if tier == Tier.VENDORED else "teal")


@ui.page("/parts")
def parts_page():
    """Logged-in browser for the part library: every standard (vendored) part plus
    anything the user added, listed by part number. Clicking a row opens its detail
    page. Same login + consent gating as the rest of the app; no model is ever called,
    so this is pure reference content."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _library_header("part library", "Back to workspace", "/")

    parts = catalog()

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1100px"):
        ui.label("Part library").classes("text-2xl font-bold text-white")
        ui.label("Browse the standard library and parts you've added. Click a part to "
                 "see its symbol, footprint, how to use it, and where to buy it.") \
            .classes("text-sm").style("color:#94a3b8")

        if not parts:
            ui.label("No parts are available right now.") \
                .classes("text-sm").style("color:#64748b")
            return

        with ui.row().classes("w-full items-center gap-3"):
            search = ui.input(placeholder="Search by part number, name, tag...") \
                .props("dense outlined clearable dark").classes("flex-grow") \
                .style("min-width:240px")
            tier_filter = ui.toggle(["All", "Standard", "Yours"], value="All") \
                .props("dense no-caps")
        count_label = ui.label().classes("text-xs").style("color:#64748b")
        results = ui.column().classes("w-full gap-2")

        def matches(p) -> bool:
            is_std = p.tier == Tier.VENDORED
            if tier_filter.value == "Standard" and not is_std:
                return False
            if tier_filter.value == "Yours" and is_std:
                return False
            q = (search.value or "").strip().lower()
            if not q:
                return True
            m = p.manifest
            hay = " ".join([m.mpn, m.name, m.description, " ".join(m.tags)]).lower()
            return all(term in hay for term in q.split())

        def render() -> None:
            results.clear()
            shown = [p for p in parts if matches(p)]
            count_label.text = f"{len(shown)} of {len(parts)} parts"
            with results:
                for p in shown:
                    m = p.manifest
                    row = ui.row().classes(
                        "w-full items-center gap-3 cursor-pointer p-3 rounded "
                        "hover:bg-slate-800").style(
                        "background:var(--kc-surface);border:1px solid var(--kc-border)")
                    with row:
                        with ui.column().classes("gap-0").style("min-width:170px"):
                            ui.label(m.mpn).classes("text-sm font-bold text-white")
                            ui.label(m.name).classes("text-xs").style("color:#64748b")
                        ui.label(m.description).classes("text-xs flex-grow").style(
                            "color:#94a3b8;display:-webkit-box;-webkit-line-clamp:2;"
                            "-webkit-box-orient:vertical;overflow:hidden")
                        _tier_badge(p.tier)
                        ui.badge(m.maturity, color="grey-7")
                        code = (m.sourcing or {}).get("lcsc", "").strip().upper()
                        if _LCSC_CODE_RE.match(code):
                            ui.label(code).classes("text-xs font-mono rounded") \
                                .style("background:var(--kc-border);color:#94a3b8;padding:2px 8px")
                    row.on("click",
                           lambda pp=p: ui.navigate.to(f"/parts/{pp.manifest.name}"))

        search.on_value_change(lambda: render())
        tier_filter.on_value_change(lambda: render())
        render()


@ui.page("/parts/{name}")
def part_detail_page(name: str):
    """Detail view for one library part: its symbol and footprint (rendered to SVG by
    kicad-cli, shown on light cards), a how-to-use doc built from the manifest, and
    datasheet + LCSC links."""
    user = _current_user()
    if user is None:
        return RedirectResponse("/login")
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")

    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    _library_header("part library", "Back to library", "/parts")

    part = get_part(name)
    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1100px"):
        if part is None:
            ui.label("Part not found").classes("text-2xl font-bold text-white")
            ui.label(f"No library part named '{name}'.").classes("text-sm") \
                .style("color:#94a3b8")
            ui.button("Back to library", on_click=lambda: ui.navigate.to("/parts")) \
                .props("color=primary unelevated")
            return

        m = part.manifest
        with ui.row().classes("items-center gap-3 flex-wrap"):
            ui.label(m.mpn).classes("text-2xl font-bold text-white")
            _tier_badge(part.tier)
            ui.badge(m.maturity, color="grey-7")
        ui.label(m.name).classes("text-sm").style("color:#64748b")

        # Symbol + footprint on light cards (the white-canvas look users know from KiCad).
        img_style = "height:260px;background:#ffffff;padding:10px"
        with ui.row().classes("w-full gap-4 flex-wrap"):
            with ui.card().classes("flex-grow").style(
                    "background:var(--kc-surface);border:1px solid var(--kc-border);min-width:300px"):
                ui.label("Symbol").classes("text-xs font-medium").style("color:#94a3b8")
                # ?v=<content-hash> makes the URL content-addressed so the
                # long-lived immutable cache header in serve_part_preview is
                # safe: an edited bundle changes the hash, hence the URL.
                ver = _content_hash_key(m)
                syms = symbol_svgs(part) if kicad_cli_available() else []
                if syms:
                    for i in range(len(syms)):
                        ui.image(f"/part-preview/{m.name}/symbol-{i + 1}.svg?v={ver}") \
                            .props("fit=contain").classes("w-full rounded").style(img_style)
                else:
                    ui.label("Preview unavailable").classes("text-xs") \
                        .style("color:#64748b;padding:16px")
            with ui.card().classes("flex-grow").style(
                    "background:var(--kc-surface);border:1px solid var(--kc-border);min-width:300px"):
                ui.label("Footprint").classes("text-xs font-medium") \
                    .style("color:#94a3b8")
                fp = footprint_svg(part) if kicad_cli_available() else None
                if fp:
                    ui.image(f"/part-preview/{m.name}/footprint.svg?v={ver}") \
                        .props("fit=contain").classes("w-full rounded").style(img_style)
                else:
                    ui.label("Preview unavailable").classes("text-xs") \
                        .style("color:#64748b;padding:16px")

        with ui.row().classes("w-full gap-3 flex-wrap"):
            if m.datasheet_url:
                ui.button("Datasheet", icon="description",
                          on_click=lambda u=m.datasheet_url:
                          ui.navigate.to(u, new_tab=True)) \
                    .props("outline no-caps color=white")
            url = lcsc_url(m)
            if url:
                ui.button("View on LCSC", icon="shopping_cart",
                          on_click=lambda u=url: ui.navigate.to(u, new_tab=True)) \
                    .props("outline no-caps color=white")

        # Live LCSC pricing: the C-number plus a unit price from the easyeda.com
        # endpoint. The qty-break ladder source (JLCPCB) is WAF-blocked, so the
        # 10/100-pc columns show "n/a" rather than a guessed number.
        code = (m.sourcing or {}).get("lcsc", "").strip().upper()
        if _LCSC_CODE_RE.match(code):
            with ui.card().classes("w-full") \
                    .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                with ui.row().classes("items-center gap-2"):
                    ui.label("LCSC pricing").classes("text-sm font-medium") \
                        .style("color:#94a3b8")
                    ui.label(code).classes("text-xs font-mono rounded") \
                        .style("background:var(--kc-border);color:#cbd5e1;padding:2px 8px")
                price_row = ui.row().classes("items-center gap-6")
                with price_row:
                    ui.label("Loading live price…").classes("text-sm") \
                        .style("color:#64748b")

                def _fill_price(row=price_row, cid=code) -> bool:
                    res = _price_for_lcsc(cid)
                    if res is None:
                        return False  # still fetching -> keep polling
                    row.clear()
                    with row:
                        if isinstance(res, dict):
                            for qty, val in (("1", res["unit_price"]),
                                             ("10", res.get("price_10")),
                                             ("100", res.get("price_100"))):
                                with ui.column().classes("gap-0 items-start"):
                                    ui.label(f"@{qty} pc").classes("text-xs") \
                                        .style("color:#64748b")
                                    ui.label(_fmt_price(val) if val is not None
                                             else "n/a") \
                                        .classes("text-sm font-mono text-white")
                            with ui.column().classes("gap-0 items-start"):
                                ui.label("JLC stock").classes("text-xs") \
                                    .style("color:#64748b")
                                stock = res.get("stock")
                                ui.label(f"{stock:,}" if stock is not None else "unverified") \
                                    .classes("text-sm font-mono text-white")
                            with ui.column().classes("gap-0 items-start"):
                                ui.label("LCSC retail").classes("text-xs") \
                                    .style("color:#64748b")
                                retail = res.get("retail_stock")
                                if retail is None:
                                    ui.label("unverified").classes("text-xs") \
                                        .style("color:#64748b;padding-top:2px")
                                else:
                                    ui.label(f"{retail:,}") \
                                        .classes("text-sm font-mono") \
                                        .style("color:#f87171" if retail == 0
                                               else "color:#ffffff")
                        else:  # _UNAVAILABLE
                            ui.label("Live pricing unavailable (vendor API "
                                     "blocked).").classes("text-sm") \
                                .style("color:#f59e0b")
                    return True

                if not _fill_price():
                    timer = ui.timer(1.0,
                                     lambda: _fill_price() and timer.deactivate())
                ui.label("LCSC pricing; 10/100-pc breaks come from the offline "
                         "JLC catalog when it covers the part. JLC stock = "
                         "JLCPCB assembly inventory; LCSC retail = live "
                         "lcsc.com storefront.").classes("text-xs") \
                    .style("color:#64748b")

        with ui.card().classes("w-full") \
                .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
            ui.markdown(usage_markdown(part)).classes("w-full").style("color:#cbd5e1")


# ---------------------------------------------------------------------------
# Public landing page (shown at / to logged-out visitors).
# ---------------------------------------------------------------------------

# User-facing pipeline shown as a stepper. The first four mirror DESIGN_STAGES
# (intent/functional_spec/architecture/bom); the last three are the deterministic
# build phases. `True` marks the build half (accented).
_LANDING_PIPELINE = [
    ("01", "Intent", "What you're building", False),
    ("02", "Functional spec", "Blocks, rails, interfaces", False),
    ("03", "Architecture", "Topologies &amp; sheet plan", False),
    ("04", "Real BOM", "Actual orderable parts", False),
    ("05", "Synthesize", "Hierarchical schematic", True),
    ("06", "Place &amp; route", "Placed, routed, DRC-clean", True),
    ("07", "Fab files", "Gerbers + KiCad project", True),
]

# Inline SVG icons (Heroicons-style) so the page needs no icon font or CDN.
_SVG_CPU = ('<path stroke-linecap="round" stroke-linejoin="round" d="M8.25 3v1.5M4.5 '
            '8.25H3m18 0h-1.5M4.5 12H3m18 0h-1.5m-15 3.75H3m18 0h-1.5M8.25 19.5V21M12 '
            '3v1.5m0 15V21m3.75-18v1.5m0 15V21m-9-1.5h10.5a2.25 2.25 0 0 0 '
            '2.25-2.25V6.75a2.25 2.25 0 0 0-2.25-2.25H6.75A2.25 2.25 0 0 0 4.5 '
            '6.75v10.5a2.25 2.25 0 0 0 2.25 2.25Zm.75-12h9v9h-9v-9Z"/>')
_SVG_STACK = ('<path stroke-linecap="round" stroke-linejoin="round" d="M16.5 8.25V6a2.25 '
              '2.25 0 0 0-2.25-2.25H6A2.25 2.25 0 0 0 3.75 6v8.25A2.25 2.25 0 0 0 6 '
              '16.5h2.25m8.25-8.25H18a2.25 2.25 0 0 1 2.25 2.25V18A2.25 2.25 0 0 1 18 '
              '20.25h-7.5A2.25 2.25 0 0 1 8.25 18v-1.5m8.25-8.25h-6a2.25 2.25 0 0 '
              '0-2.25 2.25v6"/>')
_SVG_DOWNLOAD = ('<path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 '
                 '2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5M16.5 12 12 '
                 '16.5m0 0L7.5 12m4.5 4.5V3"/>')
_SVG_TUNE = ('<path stroke-linecap="round" stroke-linejoin="round" d="M10.5 6h9.75M10.5 '
             '6a1.5 1.5 0 1 1-3 0m3 0a1.5 1.5 0 1 0-3 0M3.75 6H7.5m3 12h9.75m-9.75 0a1.5 '
             '1.5 0 0 1-3 0m3 0a1.5 1.5 0 0 0-3 0m-3.75 0H7.5m9-6h3.75m-3.75 0a1.5 1.5 0 '
             '0 1-3 0m3 0a1.5 1.5 0 0 0-3 0m-9.75 0h9.75"/>')
_SVG_ARROW = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
              'stroke-width="2" width="16" height="16" aria-hidden="true">'
              '<path stroke-linecap="round" stroke-linejoin="round" d="M13.5 4.5 21 '
              '12m0 0-7.5 7.5M21 12H3"/></svg>')

_LANDING_FEATURES = [
    (_SVG_CPU, "Real parts, not placeholders",
     "Every line of the BOM is a real, orderable component with a real footprint, "
     "resolved to LCSC / JLCPCB part numbers."),
    (_SVG_STACK, "Schematic and layout",
     "A hierarchical, ERC-checked schematic, then a board that is actually placed, "
     "routed, and DRC-clean. Not just a netlist."),
    (_SVG_DOWNLOAD, "Native KiCad, no lock-in",
     "Download a real .kicad_pro project plus Gerbers. Open it in KiCad, change "
     "anything, send it to any fab."),
    (_SVG_TUNE, "You stay in control",
     "Rearrange the board yourself: drag and rotate circuit blocks, reshape the "
     "outline, re-route. KiCraft asks you when a design choice is yours to make."),
]

_LANDING_HOW = [
    ("1", "Describe your board",
     "One sentence or a detailed brief. Big or small: be bold."),
    ("2", "Watch it design",
     "Follow the agent's thinking live as the schematic and the board take shape."),
    ("3", "Download &amp; build",
     "Grab the KiCad files and Gerbers, then order the PCB from any fab."),
]


def _svg_icon(path: str) -> str:
    return ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.6" width="22" height="22" aria-hidden="true">'
            f'{path}</svg>')


def _sample_media(s, *, hero: bool = False) -> str:
    """A static, high-quality isometric render of the board. The landing page is
    all stills now — the hero and every gallery card — so it paints instantly and
    shows the board the way the renderer drew it. The interactive 3D model lives
    on the public detail page and the logged-in explorer instead."""
    alt = f"{s.title} board, designed by KiCraft"
    if hero:
        # The featured board's dedicated hero render (hero.png, else board.png).
        return (f'<img class="kc-board" src="{s.board_hero_url}" alt="{alt}" '
                f'fetchpriority="high">')
    return f'<img src="{s.board_png_url}" alt="{alt}" loading="lazy">'


def _sample_model_viewer(s) -> str:
    """Interactive 3D ``<model-viewer>`` of a curated example board.
    Orbit/zoom enabled and gently auto-rotating, grounded with a soft shadow; the
    static render is the poster so it paints instantly before the GLB streams in.
    Starts at a flat, mostly-top-down angle to match the landing stills."""
    alt = f"{s.title} board, designed by KiCraft"
    return (
        f'<model-viewer src="{s.board_glb_url}" poster="{s.board_png_url}" '
        f'alt="{alt}" camera-controls auto-rotate auto-rotate-delay="1500" '
        f'rotation-per-second="14deg" camera-orbit="16deg 58deg 105%" '
        f'interaction-prompt="none" shadow-intensity="1" shadow-softness="0.85" '
        f'exposure="1.05" touch-action="pan-y" reveal="auto" loading="lazy" '
        f'style="width:100%;height:520px;background:transparent;'
        f'--poster-color:transparent;"></model-viewer>')

def _render_sample_3d(s) -> None:
    """Render the trusted interactive 3D model card for a sample board."""
    if not s.has_3d():
        return
    with ui.card().classes("w-full") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
        ui.label("3D model").classes("text-xs font-medium") \
            .style("color:#94a3b8")
        # sanitize=False: NiceGUI would strip the custom element. The input is a
        # curated Sample, never a user-submitted brief.
        ui.html(_sample_model_viewer(s), sanitize=False).classes("w-full")


def _landing_sample_card(s) -> str:
    badge = '<span class="kc-badge">Featured</span>' if s.featured else ""
    href = f"/examples/{s.id}"
    return (
        f'<a class="kc-sample kc-reveal" href="{href}">'
        f'<div class="kc-sample-art">{badge}{_sample_media(s)}</div>'
        f'<div class="kc-sample-body">'
        f'<h3>{s.title}</h3>'
        f'<div class="kc-sample-stats">{s.sheets} sheets &middot; {s.parts} parts '
        f'&middot; routed</div>'
        f'<p>{s.blurb}</p>'
        f'<div class="kc-sample-prompt">&ldquo;{s.prompt}&rdquo;</div>'
        f'<span class="kc-sample-cta">Explore this board {_SVG_ARROW}</span>'
        f'</div></a>'
    )


def _render_landing() -> None:
    """The public marketing page at / for logged-out visitors: a hero, the pipeline,
    feature cards, a gallery of real boards KiCraft designed, and public detail-page
    links. Use-design CTAs still route through signup; no model runs here."""
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    ui.add_head_html('<link rel="stylesheet" href="/static/kc_landing.css">')
    ui.add_head_html('<style>html{scroll-behavior:smooth}</style>')
    ui.add_head_html(
        f"<script>window.KICRAFT_PROMPTS={json.dumps(EXAMPLE_PROMPTS)};</script>")
    ui.add_head_html('<script src="/static/kc_landing.js" defer></script>')

    samples = available_samples()
    hero = featured_sample()
    # The landing page is all static renders now — no <model-viewer> and no
    # model-viewer bundle loaded here. Public detail pages and the logged-in
    # explorer load the interactive 3D board when a visitor opens a sample.

    pipeline = "".join(
        f'<div class="kc-step{" kc-step-build" if b else ""}">'
        f'<div class="kc-step-n">{n}</div>'
        f'<div class="kc-step-name">{name}</div>'
        f'<div class="kc-step-d">{desc}</div></div>'
        for n, name, desc, b in _LANDING_PIPELINE)

    features = "".join(
        f'<div class="kc-card kc-reveal"><div class="kc-ic">{_svg_icon(svg)}</div>'
        f'<h3>{title}</h3><p>{desc}</p></div>'
        for svg, title, desc in _LANDING_FEATURES)

    how = "".join(
        f'<div class="kc-how kc-reveal"><div class="kc-num">{n}</div>'
        f'<h3>{title}</h3><p>{desc}</p></div>'
        for n, title, desc in _LANDING_HOW)

    # Seed the console with a real brief so it is never blank (the typewriter takes
    # over once the JS and the client-injected markup are both ready).
    seed = EXAMPLE_PROMPTS[0] if EXAMPLE_PROMPTS else "Describe your board. Be bold."
    seed_html = seed.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    gallery = "".join(_landing_sample_card(s) for s in samples)
    hero_art = (f'<div class="kc-hero-art">{_sample_media(hero, hero=True)}</div>'
                if hero else "")
    gallery_block = (
        f'<section class="kc-section" id="samples" style="scroll-margin-top:80px">'
        f'<div class="kc-wrap">'
        f'<div class="kc-kicker">Real output</div>'
        f'<h2 class="kc-h2">Boards KiCraft designed</h2>'
        f'<p class="kc-lead">Each of these started as a single sentence. Open one to '
        f'see the schematic and the routed board, or build your own version.</p>'
        f'<div class="kc-gallery">{gallery}</div></div></section>'
    ) if samples else ""

    html = f"""
<div class="kc-landing">
  <div class="kc-nav"><div class="kc-wrap kc-nav-inner">
    <div class="kc-brand"><span class="kc-logo kc-grad">KiCraft</span>
      <span class="kc-tag">design a PCB from a sentence</span></div>
    <div class="kc-nav-actions">
      <a class="kc-nav-signin" href="/pricing">Pricing</a>
      <a class="kc-nav-signin" href="/login">Sign in</a>
      <a class="kc-btn kc-btn-primary" href="/signup">Start building</a>
    </div>
  </div></div>

  <section class="kc-hero">
    <div class="kc-glow kc-glow-a"></div>
    <div class="kc-glow kc-glow-b"></div>
    <div class="kc-wrap kc-hero-grid">
      <div class="kc-hero-copy">
        <span class="kc-eyebrow">AI PCB design &middot; powered by KiCad</span>
        <h1 class="kc-h1">Describe a board.<br><span class="kc-grad">Get real KiCad files.</span></h1>
        <p class="kc-sub">KiCraft turns one sentence into a finished design: a
          hierarchical schematic, real orderable parts, and a board that is placed,
          routed, and fab-ready.</p>
        <div class="kc-console">
          <div class="kc-console-bar"><i></i><i></i><i></i></div>
          <div class="kc-console-line"><span class="kc-prompt">&gt;</span><span
            class="kc-type">{seed_html}</span><span class="kc-caret">&nbsp;</span></div>
        </div>
        <div class="kc-cta-row">
          <a class="kc-btn kc-btn-primary kc-btn-lg" href="/signup">Start building free</a>
          <a class="kc-btn kc-btn-ghost kc-btn-lg" href="#samples">See the boards</a>
        </div>
        <p class="kc-trust"><b>Free tier:</b> one full design a week. No credit card.</p>
      </div>
      {hero_art}
    </div>
  </section>

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-kicker">The pipeline</div>
      <h2 class="kc-h2">From a sentence to a fabricable board</h2>
      <p class="kc-lead">KiCraft runs the whole flow an engineer would, one
        reviewable stage at a time.</p>
      <div class="kc-pipe">{pipeline}</div>
    </div>
  </section>

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-kicker">Why it's different</div>
      <h2 class="kc-h2">Designs you can actually build</h2>
      <div class="kc-grid-4">{features}</div>
    </div>
  </section>

  {gallery_block}

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-kicker">How it works</div>
      <h2 class="kc-h2">Three steps to a PCB</h2>
      <div class="kc-steps3">{how}</div>
    </div>
  </section>

  <section class="kc-section">
    <div class="kc-wrap">
      <div class="kc-cta-band kc-reveal">
        <h2>Ready to build your board?</h2>
        <p>Describe it in a sentence. KiCraft does the rest.</p>
        <a class="kc-btn kc-btn-primary kc-btn-lg" href="/signup">Start building free</a>
      </div>
    </div>
  </section>

  <footer class="kc-foot"><div class="kc-wrap kc-foot-inner">
    <span>&copy; KiCraft &middot; A <a href="https://laforestlabs.com" target="_blank"
      rel="noopener">LaForest Labs</a> product</span>
    <div class="kc-foot-links">
      <a href="/pricing">Pricing</a>
      <a href="/terms" target="_blank" rel="noopener">Terms of Service</a>
      <a href="/privacy" target="_blank" rel="noopener">Privacy Policy</a>
      <a href="/login">Sign in</a>
    </div>
  </div></footer>
</div>
"""
    ui.html(html, sanitize=False)


@ui.page("/")
def index(prompt: str = "", project: str = ""):
    user = _current_user()
    if user is None:
        _render_landing()
        return
    if user.accepted_terms_version != LEGAL_VERSION:
        return RedirectResponse("/consent")
    requested = None
    if project.strip():
        # An explicit link must resolve or report availability, never silently
        # substitute the current account's default project.
        try:
            requested = _store().get_project(int(project.strip()))
        except (ValueError, OverflowError):
            requested = None
        if requested is None:
            return RedirectResponse("/p/unavailable")
        if requested.user_id != user.id:
            if is_admin(user):
                return RedirectResponse(f"/admin/projects/view?project={requested.id}")
            # Reuse the public viewer's visibility gate and neutral unavailable
            # panel; this does not grant access to another account's workspace.
            return RedirectResponse(f"/p/{requested.id}")
    q0 = _store().quota_status(user)

    _mobile_head()
    ui.add_head_html('<link rel="stylesheet" href="/static/kc_onboarding.css">')
    ui.add_head_html(
        f"<script>window.KICRAFT_PROMPTS={json.dumps(EXAMPLE_PROMPTS)};"
        f"window.KICRAFT_PLACEHOLDER_FALLBACK="
        f"{json.dumps('Describe your board, big or small. Be bold.')};</script>")
    ui.add_head_html('<script src="/static/kc_onboarding.js" defer></script>')
    ui.dark_mode().enable()
    ui.query("body").style("background:var(--kc-bg)")
    first_run = not _store().list_projects(user.id)
    welcome_card = None
    arrow_hint = None
    # The open design's run state. Shared with the worker thread while a run is
    # live (and with other pages attached to the same run via _LIVE_RUNS), so
    # opening a different design RE-BINDS this name to another dict (nonlocal in
    # open_project/start/start_fresh) -- it is never recycled in place.
    state: dict = _fresh_run_state()

    # Page-local render bookkeeping: this page's event cursor, widget handles
    # and mtime caches. Kept OUT of `state` so two pages can watch the same run
    # without fighting over the cursor or refreshing each other's widgets. The
    # dict object is stable (closures capture it); only its contents reset.
    view: dict = {}

    def _reset_view():
        live_sig = view.get("live_sig")  # page-level, survives project switches
        previous_history = view.get("history_panel")
        if previous_history is not None:
            previous_history.dispose()
        view.clear()
        view.update(rendered=0, build_lines=[], fab_done=False,
                    sch_view=None, pcb_view=None, pcb_overlay_url=None,
                    pcb_mtime=None, state_mtime=None, run_mtime=None, run_status={},
                    leaf_progress_sig=None, questions_rendered=None,
                    prices_rev_seen=0, prices_loaded_ws=None,
                    account_refreshed=False, viewed_marked=False,
                    support_prompted=False, live_sig=live_sig,
                    # ---- summary / failure / replay bookkeeping ----
                    # True while the first render tick is still replaying the
                    # loaded history; the selection is applied exactly once after.
                    replay_pending=False, summary_sig=None, failure_sig=None,
                    failure_shown=False, announced_alert=None,
                    question_inputs=[], place_route_detail=None,
                    # Manual layout editor: while True the place/route
                    # view slot belongs to the editor and the timer must
                    # not repaint the gallery/board over it.
                    layout_editor=False, rescue_offered=False)

    _reset_view()

    def logout():
        for k in ("user_id", "email"):
            app.storage.user.pop(k, None)
        ui.navigate.to("/login")

    with ui.header().classes("items-center justify-between") \
            .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
        with ui.row().classes("items-center gap-2"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("design a PCB from a sentence").classes("text-sm kc-tagline") \
                .style("color:#94a3b8")
        # Full nav row on desktop (>=1024px) ...
        with ui.row().classes("items-center flex-wrap gap-2 gt-sm").style("max-width:100%"):
            # Start a fresh design. Lives here (not in the composer) because the
            # composer's prompt chrome collapses once a design is open. start_fresh
            # is defined further down; the lambda resolves it at click time.
            ui.button("New design", icon="add",
                      on_click=lambda: start_fresh()) \
                .props("flat dense no-caps color=primary").classes("text-xs") \
                .tooltip("Start a fresh design. The open one keeps running in the "
                         "background and stays under My projects.")
            ui.button("My projects", icon="folder",
                      on_click=lambda: ui.navigate.to("/projects")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Your designs -- open them and publish to the community")
            ui.button("Examples", icon="dashboard",
                      on_click=lambda: ui.navigate.to("/samples")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Explore boards KiCraft designed")
            ui.button("Part library", icon="memory",
                      on_click=lambda: ui.navigate.to("/parts")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Browse the standard library and parts you've added")
            ui.button("Circuit library", icon="account_tree",
                      on_click=lambda: ui.navigate.to("/circuits")) \
                .props("flat dense no-caps color=white").classes("text-xs")
            ui.button("Browse", icon="travel_explore",
                      on_click=lambda: ui.navigate.to("/browse")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Browse and clone community projects")
            ui.button("Pricing", icon="workspace_premium",
                      on_click=lambda: ui.navigate.to("/pricing")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Plans and upgrades")
            ui.button("Support", icon="support_agent",
                      on_click=lambda: open_support_dialog()) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Report a problem (the open board's ID and error "
                         "details are attached automatically)")
            if is_admin(user):
                ui.button("Admin", icon="admin_panel_settings",
                          on_click=lambda: ui.navigate.to("/admin")) \
                    .props("flat dense no-caps color=white").classes("text-xs") \
                    .tooltip("Admin dashboard")
            ui.button(user.email, icon="account_circle",
                      on_click=lambda: ui.navigate.to("/profile")) \
                .props("flat dense no-caps color=white").classes("text-xs") \
                .tooltip("Profile & account settings")
            tier_badge = ui.badge(q0["label"], color="primary")
            ui.button("Log out", on_click=logout).props("flat dense color=white").classes("text-xs")
        # ... collapsed to a badge + hamburger menu on phones/tablets (<1024px).
        with ui.row().classes("items-center gap-2 lt-md"):
            m_tier_badge = ui.badge(q0["label"], color="primary")
            with ui.button(icon="menu").props("flat dense color=white"):
                with ui.menu().props("auto-close") \
                        .style("background:var(--kc-surface);border:1px solid var(--kc-border)"):
                    ui.menu_item("New design", lambda: start_fresh())
                    ui.menu_item("My projects", lambda: ui.navigate.to("/projects"))
                    ui.menu_item("Examples", lambda: ui.navigate.to("/samples"))
                    ui.menu_item("Part library", lambda: ui.navigate.to("/parts"))
                    ui.menu_item("Circuit library", lambda: ui.navigate.to("/circuits"))
                    ui.menu_item("Browse", lambda: ui.navigate.to("/browse"))
                    ui.menu_item("Pricing", lambda: ui.navigate.to("/pricing"))
                    ui.menu_item("Support", lambda: open_support_dialog())
                    if is_admin(user):
                        ui.menu_item("Admin", lambda: ui.navigate.to("/admin"))
                    ui.separator()
                    ui.menu_item(user.email, lambda: ui.navigate.to("/profile"))
                    ui.menu_item("Log out", logout)

    with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1600px"):
        # Site-wide LLM budget is admin-only telemetry; users never see a cost figure.
        if is_admin(user):
            try:
                budget = SpendGuard(Settings.from_env()).status()
                ui.label(f"Daily budget remaining: ${budget['daily_remaining_usd']:.2f} "
                         f"of ${budget['daily_ceiling_usd']:.0f}").classes("text-xs").style("color:#64748b")
            except Exception:
                ui.label("").classes("hidden")

        with ui.row().classes("items-center gap-2"):
            quota_label = ui.label().classes("text-xs").style("color:#94a3b8")
            upgrade_link = ui.button("Upgrade", icon="workspace_premium",
                                     on_click=lambda: ui.navigate.to("/pricing")) \
                .props("flat dense no-caps color=primary").classes("text-xs")
            upgrade_link.set_visibility(False)
        # Unverified-email banner: shown when a non-staff user hasn't confirmed
        # their signup email. The Design button (managed in refresh_account_ui)
        # stays disabled until they verify; the Resend button mints a fresh link.
        with ui.row().classes("items-center gap-2 kc-unverified") as unverified_row:
            ui.label(
                "Verify your email to start designing. Check your inbox for the "
                "confirmation link.").classes("text-xs").style("color:#f59e0b")

            def _resend_verify():
                u = _current_user()
                if u is None:
                    return
                token = _store().create_verification_token(u.id)
                if token is None:
                    ui.notify("A verification link was sent recently — check your "
                              "inbox in a minute.", color="warning")
                    return
                try:
                    s = Settings.from_env()
                    send_verification_email(
                        s, u.email, f"{s.public_url}/verify?token={token}",
                        _VERIFY_TTL_HOURS)
                except Exception:
                    pass
                ui.notify("Verification link sent. Check your email.",
                          color="positive")

            ui.button("Resend verification link", on_click=_resend_verify) \
                .props("flat dense no-caps color=primary").classes("text-xs")
        unverified_row.set_visibility(False)

        if first_run:
            with ui.row().classes("w-full items-start justify-between kc-welcome") \
                    .style("background:var(--kc-surface);border:1px solid var(--kc-border);"
                           "border-radius:8px;padding:12px 14px") as welcome_card:
                with ui.column().classes("gap-1"):
                    ui.label("Welcome to KiCraft") \
                        .classes("text-base font-semibold text-white")
                    ui.label("Describe a board in a sentence and KiCraft turns it into "
                             "real KiCad files: schematic, real parts, placed and routed. "
                             "Be bold: the bigger the ask, the better the demo.") \
                        .classes("text-sm").style("color:#94a3b8")
                    ui.button("Explore example boards", icon="dashboard",
                              on_click=lambda: ui.navigate.to("/samples")) \
                        .props("flat dense no-caps color=primary").classes("text-xs mt-1")

                def dismiss_welcome():
                    welcome_card.set_visibility(False)
                    ui.run_javascript("localStorage.setItem('kc_welcome_dismissed','1')")

                ui.button(icon="close", on_click=dismiss_welcome) \
                    .props("flat dense round color=white")

        # Once a design is open (started, attached, or reopened) the compose chrome
        # below collapses and only this read-only prompt header stays at the top.
        # _enter_run_view / _enter_compose_view (defined below) toggle the two.
        prompt_display = ui.column().classes("w-full gap-1 kc-prompt-shown") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border);"
                   "border-radius:8px;padding:12px 14px")
        with prompt_display:
            ui.label("Your prompt").classes("text-xs uppercase tracking-wide") \
                .style("color:#64748b")
            prompt_label = ui.label("").classes("text-sm") \
                .style("color:#e2e8f0;white-space:pre-wrap")
        prompt_display.set_visibility(False)

        brief = ui.textarea(
            "Describe your board",
            placeholder="Describe your board, big or small. Be bold.") \
            .props("rows=4 stack-label").classes("w-full kc-brief")
        auto_default_chk = ui.checkbox("Auto Default Questions", value=False) \
            .props("dense size=xs").classes("text-xs").style("color:#94a3b8")
        auto_default_help = ui.label(
            "KiCraft can use recommended design preferences and reviewed operating profiles "
            "when your brief leaves room. It won't invent external facts, change explicit "
            "requirements, allow stock exceptions, or authorize fabrication. If a required "
            "detail has no safe default, the run stops. Leave unchecked to answer questions yourself."
        ).classes("text-xs").style("color:#94a3b8")

        # One-click inspiration: "Surprise me" composes a fresh random brief
        # (kicraft.server.examples.generate_brief; the cycling placeholder in
        # kc_onboarding.js supplies passive ideas). Created here for position; its
        # click handler is wired below once `start` exists so it can both load the
        # next brief AND launch the run.
        chips_row = ui.row().classes("items-center gap-2 kc-chips")

        with ui.row().classes("items-center gap-2"):
            design_btn = ui.button("Design").props("color=primary unelevated") \
                .classes("kc-design")
            continue_btn = ui.button("Continue design", icon="play_arrow") \
                .props("color=primary outline")
            continue_btn.set_visibility(False)
            # Escape hatch from the auto-opened design: detach to a blank
            # composer so a second design can run in parallel (the open one
            # keeps running in the background, reachable from My projects).
            new_btn = ui.button("New design", icon="add") \
                .props("outline color=white") \
                .tooltip("Start a fresh design. The open one keeps running in "
                         "the background and stays under My projects.")
            new_btn.set_visibility(False)
            if first_run:
                design_btn.classes(add="kc-pulse")
                with ui.row().classes("items-center kc-arrow") as arrow_hint:
                    ui.icon("arrow_back").classes("kc-arrow-icon")
                    ui.label("click to start")

        # Walk-away notifications: persisted per user; the run worker reads the
        # stored preference at send time, so flipping it mid-run takes effect.
        notify_chk = ui.checkbox("Email me when a run finishes or needs my input",
                    value=bool(user.notify_email),
                    on_change=lambda e: _store().set_notify_email(
                        user.id, bool(e.value))) \
            .props("dense size=xs").classes("text-xs").style("color:#94a3b8")

        def use_prompt(text: str):
            brief.value = text
            brief.run_method("focus")
            design_btn.classes(add="kc-pulse")  # draw the eye to the next click

        with chips_row:
            # Generates a fresh random brief and runs it (handler wired below,
            # once `start` is defined).
            surprise_btn = ui.button("Surprise me", icon="casino") \
                .props("flat rounded dense no-caps").classes("kc-chip") \
                .tooltip("Generate a fresh random brief and run it — a different "
                         "design every click, never one of the saved examples.")

        def _enter_run_view(prompt_text: str) -> None:
            """A design is open (started / attached / reopened): collapse the
            compose chrome to the read-only prompt header so only the user's
            prompt stays at the top. Starting a fresh one happens from the
            header's "New design" button now."""
            prompt_label.text = (prompt_text or "").strip()
            prompt_display.set_visibility(True)
            for el in (welcome_card, brief, auto_default_chk, auto_default_help, chips_row,
                       notify_chk, design_btn, new_btn, arrow_hint, continue_btn):
                if el is not None:
                    el.set_visibility(False)

        def _enter_compose_view() -> None:
            """Back to a blank composer: restore the prompt box and its chrome."""
            prompt_display.set_visibility(False)
            prompt_label.text = ""
            for el in (brief, auto_default_chk, auto_default_help, chips_row, notify_chk, design_btn):
                if el is not None:
                    el.set_visibility(True)

        # Prefill from a sample the visitor chose before signing up (carried via the
        # ?prompt= query or stashed across the signup hop). No run starts: the user
        # still clicks Design themselves, so no model is called without a signup.
        prefill = (prompt or app.storage.user.pop("pending_prompt", "") or "").strip()
        if prefill:
            use_prompt(prefill)

        with ui.row().classes("items-center gap-3"):
            status = ui.label("").classes("text-sm").style("color:#e2e8f0")
            # The open design's unique, human-quotable id. Always on screen while
            # a board is open so a user can quote it in any support report.
            board_label = ui.label("").classes("text-xs font-mono cursor-pointer") \
                .style("color:#94a3b8;border:1px solid var(--kc-border-strong);"
                       "border-radius:4px;padding:1px 8px") \
                .tooltip("This board's unique ID. Click to copy; quote it when "
                         "reporting an issue.")
            board_label.set_visibility(False)

            def _copy_board_code():
                code = state.get("board_code")
                if code:
                    ui.run_javascript(
                        f"navigator.clipboard.writeText({json.dumps(code)})")
                    ui.notify(f"Copied {code}.", color="positive")
            board_label.on("click", _copy_board_code)
        # Per-design LLM spend: admin-only. Users never see what a design costs;
        # the spend is still tracked server-side (state["spend"] -> ledger / admin).
        spend = ui.label("").classes("text-sm").style("color:#64748b")
        spend.set_visibility(is_admin(user))
        question_box = ui.column().classes("w-full")

        support_dialog = ui.dialog()

        def open_support_dialog() -> None:
            """(Re)build and open the support dialog over the open design.

            Reuses the run's already auto-filed error report when there is one, so
            the user's optional note joins that row instead of filing a duplicate;
            otherwise it files a fresh report with the same bounded diagnostics
            snapshot shown on screen."""
            diag = _collect_support_diagnostics(state)
            code = state.get("board_code")
            existing_report_id = state.get("support_report_id")
            support_dialog.clear()
            with support_dialog, ui.card().classes("w-[680px] max-w-[95vw] gap-2") \
                    .style("background:var(--kc-surface);border:1px solid var(--kc-border-strong)"):
                ui.label("Contact support") \
                    .classes("text-lg font-bold text-white")
                ui.label("Report a problem with the open design or the app. "
                         "The technical details below are attached "
                         "automatically.") \
                    .classes("text-sm").style("color:#94a3b8")
                with ui.row().classes("items-center gap-2"):
                    ui.label("Board ID").classes("text-xs").style("color:#64748b")
                    ui.label(code or "(no design open)") \
                        .classes("text-sm font-mono font-bold") \
                        .style("color:#e2e8f0" if code else "color:#64748b")
                with ui.expansion("Details that will be sent").classes("w-full") \
                        .style("background:var(--kc-bg);border:1px solid var(--kc-border)"):
                    ui.label(json.dumps(diag, indent=2, ensure_ascii=False)) \
                        .classes("text-xs font-mono whitespace-pre-wrap") \
                        .style("color:#94a3b8;max-height:240px;overflow:auto")
                feedback = ui.textarea(
                    "Anything you'd like to add? (optional)",
                    placeholder="What were you trying to build? What did you "
                                "expect to happen?") \
                    .props("rows=3").classes("w-full")

                def submit():
                    msg = (feedback.value or "").strip()
                    rid = existing_report_id
                    try:
                        if rid is None:
                            rid = _store().create_support_report(
                                user_id=user.id,
                                project_id=state.get("project_id"),
                                board_code=code,
                                kind="user",
                                message=(msg or None), diagnostics=diag)
                            # Remembered so a second submission attaches to the
                            # same row rather than filing another report.
                            state["support_report_id"] = rid
                        elif msg:
                            _store().set_support_report_message(rid, msg)
                    except Exception:
                        # Never claim a report that was not recorded.
                        ui.notify("Could not record the report. Please try "
                                  "again.", color="negative")
                        return
                    # A user just engaged -- auto-investigate if the admin toggle
                    # is on. A bare per-failure auto-file is left alone so we don't
                    # investigate every failed build.
                    if rid is not None and msg:
                        _auto_investigate_if_enabled(rid)
                    support_dialog.close()
                    ref = code or f"report #{rid}"
                    ui.notify(f"Thanks, that's logged. Your reference is {ref}.",
                              color="positive")

                with ui.row().classes("justify-end gap-2 w-full"):
                    ui.button("Close", on_click=support_dialog.close) \
                        .props("flat color=white")
                    ui.button("Send report", icon="send", on_click=submit) \
                        .props("color=primary")
            support_dialog.open()

        # ---- workspace summary (always on screen, above the stage tabs) ------
        # One truthful reading of the open design: who it is, what is happening,
        # what needs attention, and the single action that makes sense next.
        # Technical detail stays in the stage tabs; this is the summary.
        summary_card = ui.column().classes("w-full gap-1") \
            .style("background:var(--kc-surface);border:1px solid var(--kc-border);"
                   "border-radius:8px;padding:10px 12px")
        summary_card.set_visibility(False)
        with summary_card:
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                summary_title = ui.label().classes("text-sm font-semibold text-white")
                summary_code = ui.label().classes("text-xs font-mono cursor-pointer") \
                    .style("color:#94a3b8;border:1px solid var(--kc-border-strong);"
                           "border-radius:4px;padding:1px 6px") \
                    .tooltip("This board's unique ID. Click to copy; quote it "
                             "when reporting an issue.")
                with ui.row().classes("items-center gap-1"):
                    summary_badge_icon = ui.icon("radio_button_unchecked").style("font-size:1rem")
                    summary_badge = ui.label().classes("text-xs")
                summary_age = ui.label().classes("text-xs").style("color:#64748b")
            summary_headline = ui.label().classes("text-sm").style("color:#e2e8f0")
            summary_detail = ui.label().classes("text-xs w-full") \
                .style("color:#94a3b8;white-space:normal")
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                summary_stage = ui.label().classes("text-xs").style("color:#94a3b8")
                summary_activity = ui.label().classes("text-xs font-mono") \
                    .style("color:#94a3b8")
                summary_issues = ui.label().classes("text-xs")
            summary_actions = ui.row().classes("items-center gap-2 flex-wrap")
            summary_actions_sig = [None]
            issues_box = ui.column().classes("w-full gap-2")
            issues_box_sig = [None]
            # WHAT the evidence does and does not support: always next to the
            # status, so a status line or a download button is never read as more
            # than the artifacts prove. Details (recorded evidence, assumptions,
            # limitations, automatic actions, deviations) fold under one
            # disclosure; only the honest label and the one-line summary show.
            summary_assurance = ui.label().classes("text-xs w-full") \
                .style("white-space:normal")
            with ui.expansion("Evidence, assumptions and limitations", icon="fact_check") \
                    .classes("w-full").props('dense header-class="text-xs text-grey-5"') as assurance_exp:
                assurance_box = ui.column().classes("w-full gap-1")
            assurance_exp.set_visibility(False)
            assurance_sig = [None]

            with ui.expansion("Design decisions", icon="rule", value=True).classes("w-full") \
                    .props('dense header-class="text-xs text-grey-5"') as decisions_exp:
                decisions_box = ui.column().classes("w-full gap-2")
            decisions_exp.set_visibility(False)

            def _copy_summary_code():
                code = state.get("board_code")
                if code:
                    ui.run_javascript(
                        f"navigator.clipboard.writeText({json.dumps(code)})")
                    ui.notify(f"Copied {code}.", color="positive")

            summary_code.on("click", _copy_summary_code)

            # The original brief, collapsed: the workspace shows a derived title,
            # so the exact words the user typed must stay inspectable.
            with ui.expansion("Original brief", icon="notes").classes("w-full") \
                    .props('dense header-class="text-xs text-grey-5"'):
                summary_brief = ui.label().classes("text-xs w-full") \
                    .style("color:#cbd5e1;white-space:pre-wrap")

            # Earlier attempts of the SAME project, collapsed: a continuation keeps
            # its history, but history never overrides the current outcome.
            earlier_exp = ui.expansion("Earlier attempts", icon="history") \
                .classes("w-full").props('dense header-class="text-xs text-grey-5"')
            earlier_exp.set_visibility(False)
            earlier_box = ui.column().classes("w-full gap-1")

            # Screen-reader regions: ordinary state changes are announced politely;
            # a terminal failure or a question that needs the user is announced
            # ONCE (never on every token or timer tick).
            _sr_only = ("position:absolute;width:1px;height:1px;padding:0;margin:-1px;"
                        "overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0")
            summary_live = ui.label("").style(_sr_only).props("aria-live=polite role=status")
            summary_alert = ui.label("").style(_sr_only).props("aria-live=assertive role=alert")

        # Inline failure card: the cause, what survived, and what can be done --
        # in the page, instead of a modal that hijacks the screen on every failure.
        failure_card = ui.column().classes("w-full gap-2")
        with failure_card:
            failure_box = ui.column().classes("w-full gap-2 p-3") \
                .style("border:1px solid #b91c1c;background:#450a0a;border-radius:8px")
        failure_card.set_visibility(False)

        # Per-stage tabs: each phase gets its own tab with a project-state
        # inspector plus the LLM thinking + activity/log windows (LLM stages:
        # inspector left / streams right; build stages: full-width artifact on
        # top, streams below — see stagetabs). The native KiCad schematic/board
        # (KiCanvas) and the download land in the build tabs.
        tabs = StageTabs(show_cost=is_admin(user), draft_spec=_draft_sections)

        # Rebuild a tab's KiCanvas embed EVERY time the user reveals that tab.
        # The tab panels are keep-alive, so switching away detaches the panel's
        # DOM -- and <kicanvas-embed> cannot survive that: its disconnectedCallback
        # disposes the viewer, and re-attaching the same element throws in
        # attachShadow (a shadow root already exists), leaving the canvas
        # permanently blank. refresh() re-sets the innerHTML, which parses a
        # fresh element -- the only reliable revival (see kicanvas.py docstring).
        def _reveal_view(view_key: str) -> None:
            v = view.get(view_key)
            if v is not None:
                v.refresh()
        tabs.on_show("synthesize", lambda: _reveal_view("sch_view"))

        def _reveal_place_route() -> None:
            if view.get("pcb_view") is not None:
                view["pcb_view"].refresh()
            elif not view.get("layout_editor"):
                # Recreate the live embeds when the tab is revealed.
                view["leaf_progress_sig"] = None
        tabs.on_show("place_route", _reveal_place_route)

        def build_question_panel():
            """(Re)build the clarifying-question panel for a parked run as a
            conversational card: each question is an agent 'bubble', suggested
            options are tappable quick-pick chips that fill the reply box, and a
            clearly-outlined answer field carries a green focus ring. Freeform
            text is always accepted; chips are just shortcuts."""
            question_box.clear()
            view["questions_rendered"] = state.get("questions")
            view["question_inputs"] = []
            qs = state.get("questions") or []
            if not (state.get("awaiting_input") and qs):
                return
            stage = qs[0].get("stage", "")
            with question_box:
                with ui.column().classes("w-full kc-qcard gap-3") \
                        .style("padding:16px 18px"):
                    with ui.row().classes("items-center gap-2 w-full"):
                        ui.icon("smart_toy").classes("text-lg") \
                            .style("color:var(--kc-brand)")
                        ui.label("KiCraft needs a detail") \
                            .classes("text-sm font-semibold") \
                            .style("color:var(--kc-text)")
                        ui.space()
                        if stage:
                            ui.label(stage).classes("text-xs kc-stage-pill")
                    widgets = []
                    for q in qs:
                        with ui.row().classes("w-full"):
                            with ui.element("div").classes("kc-bubble") \
                                    .style("padding:10px 14px;max-width:640px"):
                                ui.label(q.get("text", "")).classes("text-sm") \
                                    .style("color:var(--kc-text);white-space:pre-wrap")
                        ans = ui.input(placeholder="Type your answer…") \
                            .props("outlined dense") \
                            .classes("w-full").style("max-width:640px")
                        opts = question_options(q)
                        from .electrical_session import CONFIRM

                        suggestion = suggested_answer(q)
                        if CONFIRM in opts:
                            guidance = "Default: keep on hold. Review the proposed conditions before confirming."
                        elif q.get("stage") == "bom":
                            guidance = "Default: keep on hold. No part change or stock exception is approved."
                        elif suggestion and q.get("material", True):
                            guidance = "Proposed default only. Verify or edit it before continuing."
                        elif suggestion:
                            guidance = "Select the recommended default or enter a different answer."
                        else:
                            guidance = "Default: keep on hold until the required information is verified."
                        ui.label(guidance).classes("text-xs").style("color:var(--kc-dim)")
                        if opts:
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.label("Quick pick").classes("text-xs") \
                                    .style("color:var(--kc-dim)")
                                for opt in opts:
                                    recommended = opt == suggestion and CONFIRM not in opts
                                    suffix = " (Proposed default)" if q.get("material") else " (Recommended default)"
                                    ui.button(
                                        f"{opt}{suffix}" if recommended else opt,
                                        on_click=lambda o=opt, a=ans: (
                                            a.set_value(o), a.run_method("focus"))) \
                                        .props("flat dense no-caps") \
                                        .classes("kc-qchip text-xs" + (
                                            " kc-qchip-recommended" if recommended else ""))
                        widgets.append((q, ans))
                    view["question_inputs"] = [a for _q, a in widgets]

                    def submit_answers():
                        answers = [{"text": q.get("text", ""),
                                    "answer": (a.value or "").strip()}
                                   for q, a in widgets if (a.value or "").strip()]
                        if len(answers) != len(widgets) or not answers:
                            ui.notify("Answer each required question before continuing.",
                                      color="warning")
                            return
                        _answer_and_resume(stage, answers)

                    # Enter submits from any answer field (single-question is the
                    # common case; multi still validates every field).
                    for _q, _a in widgets:
                        _a.on("keydown.enter", lambda: submit_answers())

                    with ui.row().classes("w-full justify-end mt-1"):
                        ui.button("Submit & continue", icon="send",
                                  on_click=submit_answers) \
                            .props("unelevated no-caps color=primary")

        def _answer_and_resume(stage, answers):
            if stage not in DESIGN_STAGES or _project_run_live(state):
                return
            _ensure_workspace(state)  # rehydrate the durable project before the write
            ws = state["ws"]
            if not ws:
                ui.notify("No open design.", color="warning")
                return
            try:
                _begin_project_attempt(state)
            except ValueError as exc:
                ui.notify(str(exc), color="warning")
                return
            runs = [stage] + downstream_stages(stage)
            state.update(running=True, done=False, ok=None,
                         awaiting_input=False, questions=[])
            view.update(fab_done=False, account_refreshed=False,
                        viewed_marked=False, questions_rendered=None,
                        support_prompted=False)
            question_box.clear()
            continue_btn.set_visibility(False)
            design_btn.disable()
            threading.Thread(target=_run_design, args=(state, runs),
                             kwargs={"answers": answers, "mode": "continue"},
                             daemon=True).start()

        def _continue(stages=None):
            """Run the stages still missing, or explicitly revalidate a reviewed tail."""
            if _project_run_live(state):
                return
            pres = _workspace_presentation() or {}
            if pres.get("block_blind_retry") and not (stages is not None and pres.get("action") == "revalidate"):
                ui.notify("This failure cannot be retried on the current design.", color="warning")
                return
            _ensure_workspace(state)  # rehydrate the durable project before continuing
            rem = stages if stages is not None else remaining_stages(
                read_state(state["ws"]) if state["ws"] else {}
            )
            if not rem:
                ui.notify("Nothing left to run for this design.", color="info")
                return
            try:
                _begin_project_attempt(state)
            except ValueError as exc:
                ui.notify(str(exc), color="warning")
                return
            state.update(running=True, done=False, ok=None)
            view.update(fab_done=False, account_refreshed=False, viewed_marked=False,
                        support_prompted=False)
            continue_btn.set_visibility(False)
            design_btn.disable()
            status.text = "Continuing: " + " -> ".join(rem) + " ..."
            threading.Thread(target=_run_design, args=(state, rem),
                             kwargs={"mode": "continue"}, daemon=True).start()

        continue_btn.on_click(lambda: _continue())

        def open_project(p, *, notify=True):
            """Open a project. If its run is live in this process, attach to the
            running state dict so progress streams into this page; otherwise
            rehydrate the saved workspace and render its committed slots. Either
            way the design this page was showing keeps any background worker it
            had (its dict stays in _LIVE_RUNS, reopenable from the list), and
            the same project_id is reused (no new quota slot)."""
            nonlocal state
            # A design is open: collapse the compose chrome to the prompt header.
            _enter_run_view(p.brief or "")
            live = _LIVE_RUNS.get(p.id)
            if live is not None:
                state = live
                _reset_view()
                tabs.reset()
                # Replaying the attempt's stream must not drag the tab selection
                # around; the authoritative stage is selected once the backlog is
                # drained (see render()).
                tabs.begin_replay()
                view["replay_pending"] = True
                # Restore the durable stage statuses first: a live run resumed
                # after a reopen only streams events for the stages it re-runs,
                # so the replay below cannot repaint the earlier, already-
                # committed stages.
                live_ws = Path(state["ws"]) if state.get("ws") else None
                live_sj = read_state(state["ws"]) if state.get("ws") else {}
                tabs.set_statuses(
                    _derived_statuses(live_ws, live_sj, p.status,
                                      bool(state.get("zip"))),
                    live_sj.get("stage_status"),
                    electrical_review_complete=_electrical_review_state(live_sj) == "complete",
                )
                _render_earlier_attempts(_activity.group_attempts(
                    state.get("_earlier_events") or []))
                continue_btn.set_visibility(False)
                new_btn.set_visibility(False)  # "New design" lives in the header now
                if state.get("running"):
                    design_btn.disable()
                elif state.get("awaiting_input"):
                    view["account_refreshed"] = True
                pres = _workspace_presentation()
                view["presentation"] = pres
                if pres is not None:
                    _paint_summary(pres)
                    _paint_failure_card(pres)
                # Notify BEFORE refresh_account_ui: rebuilding the projects list
                # deletes the clicked Open button's slot, and ui.notify resolves
                # the client through that slot -- notifying after the rebuild
                # raises "parent element ... has been deleted" (seen live).
                if notify:
                    ui.notify(f"Attached to {_project_display_name(p, state.get('stem'))}.",
                              color="positive")
                refresh_account_ui()
                return
            # Build-in-place: the durable project dir IS the workspace -- reads AND any
            # later writes (continue/edit/rebuild) happen here, no scratch, no copytree.
            # A row whose dir_path was never recorded (an attempt lost before it
            # persisted) still gets its owned directory back when that directory
            # exists, so its journaled history is not thrown away on reopen.
            root = _project_root_for(p, p.id)
            read_root = root
            ws_str = str(root) if root is not None else None
            project_dir = (_persisted_generated_dir(root, p.project_stem)
                           if root is not None else None)
            sj = read_state(read_root) if read_root else {}
            zip_ok = bool(p.zip_path and Path(p.zip_path).is_file())
            completed = p.status in ("ok", "review_required")
            state = _fresh_run_state()
            state.update(done=completed, ok=(True if p.status == "ok" else None),
                         failed=(p.status == "failed"),
                         auto_default_questions=p.auto_default_questions,
                         spend=p.cost_usd, zip=(p.zip_path if zip_ok else None),
                         ws=ws_str, stem=p.project_stem,
                         user_id=user.id, project_id=p.id, brief=p.brief or "",
                         attempt_generation=p.attempt_generation,
                         board_code=p.board_code,
                         status=(p.status if p.status in ("awaiting_input", "review_required") else None),
                         awaiting_input=(p.status == "awaiting_input"))
            # Reopen the build timeline + LLM reasoning: events.jsonl is persisted at
            # finalize but was never read back, so the timeline rendered blank. Each
            # attempt is replayed in order into the tabs (display-only: tabs.push
            # paints), with the current attempt in the live cursor and the earlier
            # ones in a collapsed list.
            attempts = _activity.load_attempts(read_root)
            current = _activity.current_attempt(attempts)
            state["events"] = _replay_attempt_events(current)
            terminal = next((e for e in reversed(state["events"])
                             if e.get("kind") == "run_finished"), {})
            if current:
                state["run_id"] = current.get("run_id")
            if terminal.get("status") == "failed":
                state["support_report_id"] = terminal.get("support_report_id")
            if state["awaiting_input"]:
                state["questions"] = _questions_for_reopen(sj, terminal.get("stage"))
            state["_earlier_events"] = [
                event for group in attempts[:-1] for event in group.get("events") or []]
            _reset_view()
            view["account_refreshed"] = True
            tabs.reset()
            tabs.begin_replay()
            view["replay_pending"] = True
            new_btn.set_visibility(False)  # "New design" lives in the header now
            # project_dir resolved above (durable or rehydrated workspace); restored
            # artifacts -> schematic / PCB render, even if the run FAILED.
            if project_dir is not None:
                state["stem"] = project_dir.name
                state["project_dir"] = str(project_dir)
                state["token"] = _register_project_dir(project_dir)
                state["pcb_ready"] = (project_dir / f"{project_dir.name}.kicad_pcb").is_file()
            # Stage icons reflect the persisted progress, not just live events:
            # without this every reopened project showed all-pending tabs.
            tabs.set_statuses(
                _derived_statuses(read_root, sj, p.status, zip_ok),
                sj.get("stage_status"),
                electrical_review_complete=_electrical_review_state(sj) == "complete",
            )
            # The current attempt's activity (folded from its own events) drives the
            # summary; the durable stage state still shows what a continuation
            # completed earlier.
            state["activity"] = _reduce_attempt_activity(state["events"])
            failure = (state["activity"] or {}).get("failure") or {}
            if (state["failed"] and state["pcb_ready"]
                    and not _activity.is_usb_diagnostic(failure.get("diagnostic"))):
                _mark_fab_invalid()
            _render_earlier_attempts(attempts[:-1])
            # No composer "Continue design": the summary (and the failure card)
            # own that action now, so the same button is not offered twice with
            # two different guards.
            continue_btn.set_visibility(False)
            if p.status in ("ok", "review_required", "failed"):
                view["viewed_marked"] = True
                _store().mark_viewed(p.id)
            pres = _workspace_presentation()
            view["presentation"] = pres
            if pres is not None:
                _paint_summary(pres)
                _paint_failure_card(pres)
            # Notify BEFORE refresh_account_ui (see the attach branch above).
            if notify:
                ui.notify(f"Opened {_project_display_name(p, state.get('stem'))}.",
                          color="positive")
            refresh_account_ui()

        def refresh_account_ui():
            u = _current_user()
            if u is None:
                return
            q = _store().quota_status(u)
            period = "week" if q["window_days"] <= 7 else "month"
            # Unverified non-staff users get the verify banner and a disabled
            # Design button, shown instead of a misleading "0 of 1 left".
            needs_verify = (not is_admin(u)) and not u.email_verified
            unverified_row.set_visibility(needs_verify)
            if needs_verify:
                quota_label.text = "Email not verified — verify to start designing."
                quota_label.style("color:#f59e0b")
                design_btn.disable()
                # A free unverified user has no quota story to upgrade past yet.
                upgrade_link.set_visibility(False)
                return
            if q.get("unlimited"):
                quota_label.text = f"{q['label']} tier: unlimited designs (staff)."
            else:
                quota_label.text = (f"{q['label']} tier: {q['remaining']} of {q['limit']} "
                                    f"designs left this {period}.")
            tier_badge.text = q["label"]
            m_tier_badge.text = q["label"]
            # Quietly offer the paid tiers to free users; insist once the
            # quota is spent (the Design button below goes dark with it).
            upgrade_link.set_visibility(
                not q.get("unlimited")
                and (u.tier == "free" or q["remaining"] <= 0))
            if q["remaining"] <= 0:
                design_btn.disable()
                quota_label.style("color:#f59e0b")
            else:
                if not state["running"]:
                    design_btn.enable()
                quota_label.style("color:#94a3b8")

        def _replace_project_url(project_id: int | None) -> None:
            """Keep reload/share recovery attached to the design being viewed."""
            ui.run_javascript(
                "(() => {const url = new URL(window.location.href);"
                "url.searchParams.delete('project');"
                "url.searchParams.delete('prompt');"
                f"const projectId = {json.dumps(project_id)};"
                "if (projectId !== null) "
                "url.searchParams.set('project', String(projectId));"
                "history.replaceState(history.state, '', "
                "url.pathname + url.search + url.hash);})();"
            )

        def start_fresh():
            """Detach from the open design and reset to a blank composer. A
            still-running design keeps its worker and its _LIVE_RUNS entry, so
            this is how a second design gets started in parallel."""
            nonlocal state
            state = _fresh_run_state()
            _replace_project_url(None)
            auto_default_chk.value = False
            brief.value = ""
            _reset_view()
            question_box.clear()
            tabs.reset()
            summary_card.set_visibility(False)
            failure_card.set_visibility(False)
            status.text = ""
            spend.text = ""
            board_label.set_visibility(False)
            continue_btn.set_visibility(False)
            new_btn.set_visibility(False)
            # Restore the prompt box + chrome that collapsed when a design opened.
            _enter_compose_view()
            refresh_account_ui()  # re-enables Design when quota allows

        new_btn.on_click(start_fresh)

        def _revise_design():
            original = state.get("brief") or ""
            start_fresh()
            use_prompt(original)

        def start():
            nonlocal state
            if state["running"]:
                return
            u = _current_user()
            if u is None:
                ui.navigate.to("/login")
                return
            if not (brief.value or "").strip():
                ui.notify("Enter a brief first.", color="warning")
                return
            if not is_admin(u) and not u.email_verified:
                ui.notify("Verify your email first — check your inbox for the "
                          "confirmation link (or click Resend above).",
                          color="warning")
                return
            q = _store().quota_status(u)
            if q["remaining"] <= 0:
                period = "week" if q["window_days"] <= 7 else "month"
                ui.notify(f"You've used your {q['limit']} design(s) this {period}. "
                          "See Pricing to upgrade.", color="warning")
                return
            auto_default_questions = bool(auto_default_chk.value)
            try:
                pid = _store().create_project(u.id, brief.value,
                                             auto_default_questions=auto_default_questions)
            except ProductionDraining as exc:
                ui.notify(str(exc), color="warning")
                return
            if pid is None:
                ui.notify("Unable to start a design. Verify your email and check your "
                          "remaining quota before trying again.", color="warning")
                refresh_account_ui()
                return
            proj = _store().get_project(pid)
            state = _fresh_run_state()
            state.update(running=True, user_id=u.id, project_id=pid,
                         attempt_generation=proj.attempt_generation if proj else 0,
                         auto_default_questions=auto_default_questions,
                         board_code=(proj.board_code if proj else None))
            _replace_project_url(pid)
            _reset_view()
            continue_btn.set_visibility(False)
            new_btn.set_visibility(False)  # "New design" lives in the header now
            tabs.reset()
            summary_card.set_visibility(False)
            failure_card.set_visibility(False)
            design_btn.disable()
            design_btn.classes(remove="kc-pulse")
            # Collapse the compose chrome -- only the user's prompt stays at the top.
            _enter_run_view(brief.value)
            threading.Thread(target=_design_worker, args=(brief.value, state), daemon=True).start()

        design_btn.on_click(start)

        def surprise():
            """Compose a fresh random brief and launch it. The seed comes from a
            persistent counter (never the same number twice), so every click is a
            new request and any single brief is reproducible from its seed via
            ``kicraft.server.examples.generate_brief``. `start` enforces the usual
            quota / verification gates."""
            if state["running"]:
                return
            seed = _store().next_cycle_index("surprise_me_seed", BRIEF_SEED_MODULO)
            brief.value = generate_brief(seed)
            print(f"[surprise] seed={seed} brief={brief.value!r}", flush=True)
            start()

        surprise_btn.on_click(surprise)

        def _close_layout_editor():
            """Leave the manual layout editor; the render timer repaints
            the board view (pcb_view None) or gallery on its next tick.
            Deferred one tick: the Back button lives inside the slot
            being cleared, and deleting the clicked element during its
            own event dispatch is unsafe."""

            def _do_close():
                view["layout_editor"] = False
                view["layout_panel"] = None
                tabs.view_slot("place_route").clear()
                view["pcb_view"] = None
                view["pcb_mtime"] = None
                view["leaf_progress_sig"] = None
                view["rescue_offered"] = False

            ui.timer(0.05, _do_close, once=True)

        def _open_layout_editor():
            if state["running"]:
                ui.notify("Wait for the current run to finish first.",
                          color="warning")
                return
            if not state["project_dir"] or not state["token"]:
                return
            u = _current_user()
            if not user_may_edit_layout(u):
                ui.notify("The layout editor needs a Pro or Max plan. "
                          "See Pricing.", color="warning")
                return
            # The editor's _on_save writes manual_layout.json/preview/stamp.log into
            # state["project_dir"]; in view mode that is the DURABLE tree, so
            # materialize a scratch workspace first and re-point project_dir at it.
            _ensure_workspace(state)
            view["layout_editor"] = True

            def _do_open():
                panel = LayoutEditorPanel(
                    project_dir=Path(state["project_dir"]),
                    stem=state["stem"],
                    token=state["token"],
                    user=u,
                    on_exit=_close_layout_editor,
                    is_run_active=lambda: bool(state["running"]),
                    on_route=_start_manual_route,
                )
                view["layout_panel"] = panel
                slot = tabs.view_slot("place_route")
                slot.clear()  # deletes the entry button (deferred, see above)
                with slot:
                    # render() builds its shell synchronously and fills it
                    # from a background task (leaf discovery + PNG rendering
                    # run in the executor, never on the UI event loop). It
                    # must stay synchronous HERE: this timer element lives in
                    # the slot cleared above, so the clear cancels this very
                    # task the moment it awaits.
                    panel.render()

            ui.timer(0.05, _do_open, once=True)

        def _start_manual_route():
            """Enqueue a manual_route job for this project's workspace and
            return the tab to the live build view; logs + queue position
            stream through the same plumbing as a normal build."""
            if _project_run_live(state):
                ui.notify("A run is already in progress.", color="warning")
                return
            u = _current_user()
            if not user_may_edit_layout(u):
                ui.notify("Routing a manual layout needs a Pro or Max plan.",
                          color="warning")
                return
            _ensure_workspace(state)  # defensive: editor-open should have made it
            if not state.get("ws") or not state.get("project_dir"):
                return
            project_dir = Path(state["project_dir"])
            if discover_missing_leaves(project_dir):
                ui.notify("Every circuit block needs a routed board before routing.",
                          color="warning")
                return
            ml = project_dir / ".experiments" / "manual" / "manual_layout.json"
            if not ml.is_file():
                ui.notify("Save the layout first.", color="warning")
                return
            try:
                _begin_project_attempt(state)
            except ValueError as exc:
                ui.notify(str(exc), color="warning")
                return
            state.update(running=True, done=False, ok=None, status=None, zip=None)
            _reset_fab_view()
            status.text = ("Routing your manual layout (KiCad Routing Tools, may take "
                           "minutes) -- live progress is in the Place/Route tab.")
            design_btn.disable()
            _close_layout_editor()
            threading.Thread(target=_rerun_build_worker,
                             args=(state, "manual_route"), daemon=True).start()

        def _open_rules_panel():
            if state["running"]:
                ui.notify("Wait for the current run to finish first.",
                          color="warning")
                return
            _ensure_workspace(state)  # rules edits (commit_slot) must land in scratch
            if not state["project_dir"] or not state.get("ws"):
                return
            u = _current_user()
            if not user_may_edit_layout(u):
                ui.notify("Placement rules need a Pro or Max plan. "
                          "See Pricing.", color="warning")
                return
            view["layout_editor"] = True  # the panel owns the view slot

            def _do_open():
                panel = PlacementRulesPanel(
                    ws=Path(state["ws"]),
                    project_dir=Path(state["project_dir"]),
                    stem=state["stem"],
                    user=u,
                    on_exit=_close_layout_editor,
                    on_rebuild=_start_replace_build,
                    is_run_active=lambda: bool(state["running"]),
                )
                view["layout_panel"] = panel
                slot = tabs.view_slot("place_route")
                slot.clear()
                with slot:
                    panel.render()

            ui.timer(0.05, _do_open, once=True)

        def _start_replace_build(
                message: str = ("Re-placing with your rules (place + route + "
                                "fab, may take minutes) -- live progress is "
                                "in the tabs."), *, revalidate: bool = False):
            """LLM-free rebuild (synthesize -> place -> route -> fab): after a
            committed placement-rules edit, or directly from the Rebuild
            button (e.g. to retry a failed board on a newer pipeline)."""
            if _project_run_live(state):
                ui.notify("A run is already in progress.", color="warning")
                return
            pres = _workspace_presentation() or {}
            if pres.get("block_blind_retry") and not (revalidate and pres.get("action") == "revalidate"):
                ui.notify("This failure cannot be retried on the current design.", color="warning")
                return
            _ensure_workspace(state)  # rehydrate the durable project before the build enqueue
            ws_dir = state.get("ws")
            if not ws_dir:
                ui.notify("No open design.", color="warning")
                return
            target = _build_target(state, Path(ws_dir))
            if target is None:
                ui.notify("This design has no committed schematic to build yet. "
                          "Finish the design stages first (Continue design).",
                          color="warning")
                return
            if not state.get("project_dir"):
                state["stem"] = target.name
                state["project_dir"] = str(target)
                state["token"] = _register_project_dir(target)
            try:
                _begin_project_attempt(state)
            except ValueError as exc:
                ui.notify(str(exc), color="warning")
                return
            state.update(running=True, done=False, ok=None, status=None, zip=None)
            _reset_fab_view()
            tabs.set_statuses(dict.fromkeys(("synthesize", "place_route", "fab"), "pending"))
            status.text = message
            design_btn.disable()
            _close_layout_editor()
            target = Path(ws_dir) / "generated" / f"attempt-{state['attempt_generation']}" / target.name
            state.update(project_dir=str(target), stem=target.name, pcb_ready=False,
                         token=_register_project_dir(target))
            threading.Thread(target=_rerun_build_worker,
                             args=(state, "build"), daemon=True).start()

        def _start_rebuild():
            _start_replace_build(
                "Rebuilding (synthesize + place + route + fab, may take "
                "minutes) -- live progress is in the tabs.")

        def _revalidate_electrical():
            if (_workspace_presentation() or {}).get("action") != "revalidate":
                return
            ws = _ensure_workspace(state)
            plan = read_state(ws).get("electrical_plan") if ws is not None else None
            if plan is None:
                return
            if "profile" not in plan:
                _continue(list(DESIGN_STAGES[1:]))
            else:
                _start_replace_build("Revalidating the electrical plan before building.",
                                     revalidate=True)

        def _reset_fab_view():
            view.update(fab_done=False, fab_invalid=False, fab_delivery=None)
            tabs.view_slot("fab").clear()

        def _mark_fab_invalid():
            """Fail loudly in the FAB tab: red icon + banner. The board on
            display is a failed verify candidate (kept for inspection), so no
            valid fab package exists and any earlier download is stale."""
            if view.get("fab_invalid"):
                return
            view["fab_invalid"] = True
            tabs.set_statuses({"fab": "failed"})
            stale = bool(state.get("zip"))
            with tabs.view_slot("fab"):
                with ui.card().classes("w-full p-3").style(
                        "border:1px solid #b91c1c;background:#450a0a"):
                    ui.label("Fab package invalid -- this build FAILED "
                             "verification.") \
                        .classes("text-sm font-medium").style("color:#fecaca")
                    ui.label(
                        "The board in PLACE/ROUTE is the failed candidate, "
                        "kept so the problem can be inspected. Do not "
                        "fabricate it. "
                        + ("Any package downloaded earlier is from an older "
                           "successful build and does NOT match this board."
                           if stale else
                           "No fab package was exported for this build.")
                    ).classes("text-xs").style("color:#fca5a5")

        def _layout_editor_entry_row(label: str = "Edit board layout",
                                     title: str | None = None) -> None:
            """Toolbar into the manual layout editor + placement rules (both
            tier-gated visually; the open handlers and the panels' apply
            paths re-check server-side) + an ungated deterministic Rebuild
            (same machinery as the original build, no LLM spend). Rendered
            ABOVE the board viewer (which is near-fullscreen) so it is
            visible without scrolling."""
            gated = not user_may_edit_layout(user)
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                if title:
                    ui.label(title).classes("text-xs font-medium") \
                        .style("color:#94a3b8")
                btn = ui.button(label, icon="design_services",
                                on_click=_open_layout_editor) \
                    .props("dense unelevated no-caps color=primary")
                rules_btn = ui.button("Placement rules", icon="rule",
                                      on_click=_open_rules_panel) \
                    .props("dense outline no-caps")
                rebuild = ui.button("Rebuild board", icon="restart_alt",
                                    on_click=_start_rebuild).props("dense outline no-caps") \
                    .tooltip("Re-run the deterministic build on the current "
                             "design: synthesize, place, route, verify, "
                             "export. No AI step. Picks up pipeline fixes "
                             "deployed since the last build.")
                view["rebuild_board_button"] = rebuild
                rebuild.set_visibility(not (view.get("presentation") or {}).get("block_blind_retry"))
                if gated:
                    btn.disable()
                    btn.tooltip("Manual layout editing (drag blocks, board "
                                "size and shape, mounting holes) is a "
                                "Pro/Max feature.")
                    rules_btn.disable()
                    rules_btn.tooltip("Per-component placement rules are a "
                                      "Pro/Max feature.")
                    ui.link("Upgrade", "/pricing").classes("text-xs") \
                        .style("color:#38bdf8")
                else:
                    btn.tooltip("Rearrange the board by hand: drag and "
                                "rotate the circuit blocks, change the "
                                "board's size and shape, add mounting "
                                "holes, then re-route.")
                    ui.label("drag & rotate circuit blocks · board size "
                             "& shape · mounting holes") \
                        .classes("text-xs").style("color:#64748b")
                # Manual-layout state chip: saved / last route outcome, so
                # the manual flow stays visible after leaving the editor.
                if state.get("project_dir"):
                    chip = manual_layout_status(Path(state["project_dir"]))
                    if chip:
                        ui.label(chip).classes("text-xs ml-auto") \
                            .style("color:#94a3b8")

        def _workspace_signals() -> dict:
            ws = Path(state["ws"]) if state.get("ws") else None
            return _project_signals(ws) if ws is not None else dict(_EMPTY_SIGNALS)

        def _workspace_presentation() -> dict | None:
            """The shared presentation for the OPEN design, or None when nothing is
            open (the blank composer keeps no summary)."""
            pid = state.get("project_id")
            if not pid:
                return None
            p = _store().get_project(pid)
            if p is None:
                return None
            live = _LIVE_RUNS.get(pid)
            if live is None:
                live = state  # this page owns the run (or rehydrated its history)
            act = dict(live.get("activity") or {})
            observed = view.get("observed_job_stage")
            if observed and not state.get("running"):
                # A build this page only OBSERVES: its log is the truth about
                # which sub-phase is running, not a guess about the last one.
                act["stage"] = observed
            return _project_presentation(
                p, live=live, job=_newest_project_job(pid, state.get("user_id")),
                activity=act or None, signals=_workspace_signals())

        def _render_earlier_attempts(groups) -> None:
            """The collapsed list of attempts before the current one.

            History stays inspectable (outcome + age + event count) without ever
            being replayed into the live panels, where it could overwrite the
            current attempt's status.
            """
            earlier_box.clear()
            earlier_exp.set_visibility(bool(groups))
            if not groups:
                return
            earlier_exp.text = f"Earlier attempts ({len(groups)})"
            with earlier_box:
                for group in groups:
                    events = group.get("events") or []
                    act = _reduce_attempt_activity(_replay_attempt_events(group)) or {}
                    headline = act.get("last_activity") or (
                        "No saved activity is available for this run.")
                    when = _relative_age(group.get("started_at") or None)
                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        ui.label(_activity.stage_label(act.get("stage")) or
                                 (group.get("run_id") or "earlier history")) \
                            .classes("text-xs font-mono shrink-0") \
                            .style("color:#94a3b8")
                        ui.label(str(headline)).classes("text-xs min-w-0") \
                            .style("color:#64748b")
                        ui.space()
                        if when:
                            ui.label(when).classes("text-xs shrink-0") \
                                .style("color:#64748b")
                        ui.label(f"{len(events)} events").classes("text-xs shrink-0") \
                            .style("color:#475569")

        def _view_stage(stage: str) -> None:
            """Jump to a stage's tab (the issues list's 'View stage')."""
            tabs.select(stage)

        def _render_presentation_actions(pres: dict) -> None:
            """The single affordance a presentation calls for, reusing the existing
            handlers (and their guards) -- never a second execution path."""
            action = pres.get("action")
            if action == "answer":
                def _focus_questions():
                    inputs = view.get("question_inputs") or []
                    if inputs:
                        inputs[0].run_method("focus")
                    question_box.run_method(
                        "scrollIntoView", {"behavior": "smooth", "block": "center"})

                ui.button("Answer questions", icon="help", on_click=_focus_questions) \
                    .props("dense no-caps color=primary")
            elif action == "continue":
                # "Retry stage" only when the failure metadata says it is retryable.
                label = "Retry stage" if state.get("retryable") else "Continue design"
                ui.button(label, icon="play_arrow", on_click=lambda: _continue()) \
                    .props("dense no-caps color=primary")
            elif action == "rebuild":
                ui.button("Rebuild board", icon="restart_alt",
                          on_click=lambda: _start_rebuild()) \
                    .props("dense outline no-caps")
            elif action == "revalidate":
                ui.button("Revalidate electrical plan", icon="restart_alt",
                          on_click=_revalidate_electrical).props("dense outline no-caps")
            elif action == "download":
                if pres.get("zip_path"):
                    assurance = pres.get("assurance") or {}
                    btn = ui.button("Download KiCad project (.zip)", icon="download",
                                    on_click=lambda pid=state["project_id"], gen=pres["attempt_generation"],
                                    z=pres["zip_path"]: _download_current_fab(pid, gen, z)) \
                        .props("dense no-caps color=positive")
                    btn.tooltip(
                        "Download the package whose export was independently verified."
                        if assurance.get("level") == "verified" else
                        "Generated KiCad package. Independent fulfilment verification is not "
                        "recorded for this export — review before fabrication.")
            elif action == "download_review" and pres.get("review_zip"):
                ui.button("Download editable draft source (.zip)", icon="download",
                          on_click=lambda pid=state["project_id"], gen=pres["attempt_generation"]:
                          _download_review_project(pid, gen)) \
                    .props("dense outline no-caps") \
                    .tooltip("Editable source only; not approved for fabrication.")
            elif action == "new_from_brief":
                brief_text = state.get("brief") or ""
                if brief_text:
                    ui.button("Start a new design from this brief", icon="replay",
                              on_click=_revise_design).props("dense outline no-caps") \
                        .tooltip("Edit the original brief in a new design. This project stays unchanged.")
            elif action == "support":
                ui.button("Contact support", icon="support_agent",
                          on_click=lambda: open_support_dialog()) \
                    .props("dense outline no-caps")
            # A stopped run can always be asked about, whatever the cause: the
            # report carries the same bounded diagnostics shown on screen.
            if action in ("continue", "rebuild", "revalidate", "new_from_brief"):
                ui.button("Contact support", icon="support_agent",
                          on_click=lambda: open_support_dialog()) \
                    .props("flat dense no-caps")

        def _failure_card_shows(pres: dict) -> bool:
            """Whether the inline failure card is this page's failure block.

            The card states the cause, what survived on disk and the board id, so it owns
            a stopped run's affordances: the summary card above it must not repeat the
            same button. One failed run used to render two VISIBLE "Continue design"
            nodes -- the summary's and the card's -- which reads as two different actions
            on one failure.
            """
            return pres["status"] in ("failed", "interrupted") and bool(
                state.get("project_id"))

        def _paint_design_decisions(pres: dict) -> None:
            assumptions = pres["intent_assumptions"]
            decisions = pres["electrical_decisions"]
            opted_in = state["auto_default_questions"]
            can_revise = bool(state.get("brief")) and pres["action"] != "new_from_brief"
            sig = (assumptions, decisions, opted_in, can_revise)
            if sig == view.get("decisions_sig"):
                return
            view["decisions_sig"] = sig
            decisions_box.clear()
            visible = bool(assumptions or decisions or opted_in)
            decisions_exp.set_visibility(visible)
            if not visible:
                return
            with decisions_box:
                if opted_in:
                    ui.label("Automatic defaults enabled for this design. Design choices do "
                             "not constitute fabrication approval.").classes("text-xs text-grey-5")
                for assumption in assumptions:
                    ui.label(f"Assumption: {assumption}").classes("text-xs whitespace-pre-wrap")
                for decision in decisions:
                    if not isinstance(decision, dict) or not decision.get("answer"):
                        continue
                    label = ("Automatically selected operating profile"
                             if decision.get("source") == "autonomous" else "Recorded electrical decision")
                    ui.label(f"{label}: {decision['answer']}").classes("text-xs whitespace-pre-wrap")
                    for key, title in (("rationale", "Rationale"), ("implications", "Implications")):
                        if text := decision.get(key):
                            ui.label(f"{title}: {text}").classes("text-xs whitespace-pre-wrap text-grey-5")
                if can_revise:
                    ui.button("Revise in a new design", icon="edit_note",
                              on_click=_revise_design).props("flat dense no-caps") \
                        .tooltip("Specify your preferred choices in a new brief. This project stays unchanged.")

        def _paint_summary(pres: dict) -> None:
            """Refresh the clock, then repaint execution facts only when changed."""
            _paint_design_decisions(pres)
            act = state.get("activity") or {}
            # Time passes even when execution facts do not. Keep the live clock
            # and last-event age fresh without inferring an execution outcome.
            elapsed = ""
            if act.get("started_at"):
                elapsed = f"elapsed {_fmt_duration(_attempt_elapsed_s(act))}"
            age = _relative_age(pres["last_event_at"])
            clock = "  ·  ".join(
                part for part in (elapsed, f"updated {age}" if age else "") if part)
            if summary_age.text != clock:
                summary_age.text = clock
            planned = set(act.get("planned_units") or ())
            units = (f"{len(set(act.get('completed_units') or ()) & planned)}/"
                     f"{len(planned)} units") if planned else ""
            detail = view.get("place_route_detail") or {}
            assurance = pres.get("assurance") or {}
            if pres["status"] == "failed":
                assurance = _workspace_assurance(assurance, pres["stage"], pres["issues"])
            sig = (pres["title"], pres["status"], pres["stage"], pres["headline"],
                   pres["detail"], pres["last_event_at"], pres["action"],
                   pres["download_ready"], pres["zip_path"], pres["review_zip"],
                   pres["attempt_generation"], state.get("brief"),
                   state.get("retryable"), json.dumps(pres["issues"], sort_keys=True),
                   units, detail.get("percent"), detail.get("phase"),
                   state.get("journal_failed"), state.get("board_code"),
                   json.dumps(assurance, sort_keys=True))
            if sig == view.get("summary_sig"):
                return
            previous_sig = view.get("summary_sig")
            view["summary_sig"] = sig
            icon, color, text = _status_badge(pres["status"])
            summary_badge_icon.name = icon
            summary_badge_icon.style(f"color:{color}")
            summary_badge.text = text
            summary_badge.style(f"color:{color}")
            summary_title.text = pres["title"]
            code = state.get("board_code")
            summary_code.text = code or ""
            summary_code.set_visibility(bool(code))
            has_stage_issues = any(i.get("stage") == pres["stage"] for i in pres["issues"]) if pres["stage"] else False
            compact = (f"Design stopped at {_activity.stage_label(pres['stage'])}"
                       if pres["status"] == "failed" and pres["stage"] else
                       "Design stopped" if pres["status"] == "failed" else pres["headline"])
            summary_headline.text = compact
            repeats = (pres["status"] == "failed" or has_stage_issues
                       or not pres["detail"] or pres["detail"] == pres["headline"])
            summary_detail.text = "" if repeats else pres["detail"]
            summary_detail.set_visibility(not repeats)
            # The page's status line is the same shared headline, so no surface
            # can claim something the artifacts do not support.
            status.text = compact
            stage = _activity.stage_label(pres["stage"])
            summary_stage.text = f"Stage: {stage}" if stage else ""
            summary_stage.set_visibility(bool(stage))
            activity_bits = []
            if detail and pres["stage"] == "place_route":
                phase = detail.get("phase") or "Layout"
                percent = detail.get("percent")
                activity_bits.append(phase if percent is None else f"{phase} {int(percent)}%")
            if units:
                activity_bits.append(units)
            if state.get("journal_failed"):
                activity_bits.append("Activity history could not be saved")
            summary_activity.text = "  ·  ".join(activity_bits)
            summary_activity.style(
                "color:#eab308" if state.get("journal_failed") else "color:#94a3b8")

            owner = _failure_card_shows(pres)
            # Assurance: the honest label + one-line summary always visible, the
            # recorded evidence/assumptions/limitations/actions folded away. A
            # download or a green status must never be read as more than this.
            a_sig = (assurance.get("level"), assurance.get("label"), assurance.get("summary"),
                     assurance.get("stale_preview"), tuple(assurance.get("capability") or ()),
                     tuple(assurance.get("limitations") or ()),
                     tuple(assurance.get("evidence") or ()),
                     tuple(assurance.get("assumptions") or ()),
                     tuple(assurance.get("auto_actions") or ()),
                     tuple((d.get("wanted"), d.get("got"), d.get("required"), d.get("consent"))
                           for d in (assurance.get("deviations") or [])))
            if a_sig != assurance_sig[0]:
                assurance_sig[0] = a_sig
                label = str(assurance.get("label") or "")
                summary = str(assurance.get("summary") or "")
                summary_assurance.text = (f"{label} — {summary}" if label and summary
                                          else label or summary)
                summary_assurance.style(
                    f"color:{assurance.get('color') or '#94a3b8'}")
                summary_assurance.set_visibility(bool(label or summary))
                has_details = bool(
                    assurance.get("evidence") or assurance.get("assumptions")
                    or assurance.get("limitations") or assurance.get("auto_actions")
                    or assurance.get("deviations") or assurance.get("capability")
                    or assurance.get("stale_preview"))
                assurance_exp.set_visibility(has_details)
                assurance_box.clear()
                if has_details:
                    with assurance_box:
                        _render_section({"type": "assurance", "assurance": assurance},
                                        "#94a3b8")
            actions_sig = (pres["action"], pres["download_ready"], pres["zip_path"],
                           pres["review_zip"], pres["attempt_generation"],
                           assurance.get("level"), bool(state.get("retryable")),
                           state.get("brief"), owner)
            if actions_sig != summary_actions_sig[0]:
                summary_actions_sig[0] = actions_sig
                summary_actions.clear()
                # The inline failure card owns a stopped run's affordances; the summary
                # keeps the status line (and its actions for every other state).
                if not owner:
                    with summary_actions:
                        _render_presentation_actions(pres)

            issues = pres["issues"]
            issues_sig = tuple((i.get("stage"), i.get("severity")) for i in issues)
            if issues_sig != issues_box_sig[0]:
                issues_box_sig[0] = issues_sig
                issues_box.clear()
                issues_box.set_visibility(bool(issues))
                if issues:
                    with issues_box:
                        ui.label(_issue_summary(issues)).classes("text-xs font-bold")
                        for stage_key in _activity.stage_order():
                            stage_issues = [i for i in issues if i.get("stage") == stage_key]
                            if stage_issues:
                                ui.button(f"{_activity.stage_label(stage_key)} · {_issue_summary(stage_issues)}",
                                          on_click=lambda s=stage_key: _view_stage(s)) \
                                    .props("flat dense no-caps")
            summary_live.text = f"{pres['title']}: {compact}"
            # Announce a terminal failure or an outstanding question ONCE, in the
            # same words the visible card uses -- never a raw internal dump, and
            # never a stale sentence from the previous attempt (a cleared alert
            # lets the next failure announce itself).
            alert = ""
            if pres["status"] == "failed":
                alert = compact
            elif pres["status"] == "awaiting_input":
                alert = "The design needs your answer to continue."
            if not alert:
                view["announced_alert"] = None
                if summary_alert.text:
                    summary_alert.text = ""  # a live run must not leave a stale cause on screen
            elif view.get("announced_alert") != alert:
                view["announced_alert"] = alert
                summary_alert.text = alert
            summary_brief.text = state.get("brief") or ""

        def _paint_stage_issues(pres: dict) -> None:
            """Keep each explanation in its own stage inspector."""
            by_stage: dict[str, list[dict]] = {}
            for issue in pres["issues"]:
                stage = issue.get("stage")
                if stage:
                    by_stage.setdefault(stage, []).append(issue)
            for stage in _activity.stage_order():
                tabs.set_issues(stage, by_stage.get(stage, []))

        def _paint_failure_card(pres: dict) -> None:
            """The inline failure/interruption card: cause, what survived, and the
            actions that are actually possible -- no modal, no false claims."""
            show = _failure_card_shows(pres)
            if not show:
                if view.get("failure_shown"):
                    view["failure_shown"] = False
                    failure_box.clear()
                    failure_card.set_visibility(False)
                return
            stage_issues = [i for i in pres["issues"] if pres["stage"] and i.get("stage") == pres["stage"]]
            unassigned = [i for i in pres["issues"] if not i.get("stage")]
            sig = (pres["headline"], pres["detail"], pres["stage"], pres["action"],
                   pres["title"], bool(state.get("support_report_id")),
                   bool(view.get("pcb_ready_seen")), json.dumps(pres["issues"], sort_keys=True))
            if view.get("failure_sig") == sig:
                return
            view["failure_sig"] = sig
            view["failure_shown"] = True
            failure_card.set_visibility(True)
            signals = _workspace_signals()
            failure_box.clear()
            with failure_box:
                with ui.row().classes("w-full items-center gap-2"):
                    ui.icon("cancel").style("color:#fecaca;font-size:1.2rem")
                    stage = _activity.stage_label(pres["stage"])
                    headline = (f"Design stopped at {stage}" if stage_issues and stage
                                else pres["headline"])
                    ui.label(headline).classes("text-sm font-medium") \
                        .style("color:#fecaca")
                if (pres["detail"] and pres["detail"] != headline
                        and (not stage_issues or pres["action"] == "new_from_brief")):
                    ui.label(pres["detail"]).classes("text-xs whitespace-pre-wrap") \
                        .style("color:#fca5a5")
                for issue in unassigned:
                    if issue.get("message") not in (pres["headline"], pres["detail"]):
                        ui.label(str(issue["message"])).classes("text-xs whitespace-pre-wrap")
                if stage_issues:
                    ui.button(f"View {stage} issues", on_click=lambda: _view_stage(pres["stage"])) \
                        .props("flat dense no-caps")
                # What actually survived on disk -- never a claimed artifact that
                # is not there.
                kept = []
                earlier = pres.get("stopped_before_emission")
                if signals["sheets"]:
                    kept.append("an earlier schematic" if earlier else "the schematic")
                if signals["pcb"]:
                    kept.append("an earlier board" if earlier else "the board (for inspection)")
                if signals["zip_ok"]:
                    kept.append("an older fab package (not current)")
                ui.label(
                    ("Still on disk: " + ", ".join(kept) + ".") if kept
                    else "No artifacts were produced for this run.") \
                    .classes("text-xs").style("color:#fca5a5")
                if state.get("board_code"):
                    ui.label(f"Board ID: {state['board_code']}") \
                        .classes("text-xs font-mono").style("color:#fecaca")
                if state.get("support_report_id"):
                    ui.label("Details recorded for support.") \
                        .classes("text-xs").style("color:#fca5a5")
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    _render_presentation_actions(pres)

        def _recorded_log_offset(job_id) -> int | None:
            """The build-log byte offset this job's own build_start recorded.

            Without it (a legacy attempt) the observer starts at the end of the
            file and labels the pane "Earlier build log" rather than attributing
            a previous build's lines to the current attempt."""
            for event in list(state.get("events") or []) + list(
                    state.get("_earlier_events") or []):
                if not isinstance(event, dict) or event.get("kind") != "build_start":
                    continue
                if event.get("job_id") != job_id:
                    continue
                offset = event.get("log_offset")
                if isinstance(offset, int):
                    return offset
            return None

        def _observe_foreign_job() -> None:
            """Read-only tail of a build this page does not drive.

            A build outlives the web process through the host queue (and can be
            driven by the standalone worker), so a page opened after a restart
            must still be able to WATCH it. The job's log lines are pushed into
            the stage tabs as display events only -- never journaled, persisted,
            or re-emitted as durable activity -- and nothing here enqueues a job,
            registers a live run, or writes project state."""
            pid = state.get("project_id")
            if not pid or state.get("running") or _LIVE_RUNS.get(pid) is not None:
                return
            job = _newest_project_job(pid, state.get("user_id"))
            if job is None or job.status != "running" or not job.log_path:
                return
            log = Path(job.log_path)
            if view.get("observed_job") != job.id:
                view["observed_job"] = job.id
                offset = _recorded_log_offset(job.id)
                view["observed_job_legacy"] = offset is None
                if offset is None:
                    # This job never recorded where its log began (a legacy attempt
                    # or a page opened after the build started). Tail the last part
                    # of the file and SAY it may include earlier output, rather
                    # than skipping the current build's first lines or silently
                    # attributing an older build's log to this attempt.
                    try:
                        size = log.stat().st_size
                    except OSError:
                        size = 0
                    offset = max(0, size - _OBSERVED_LOG_TAIL_BYTES)
                view["observed_job_offset"] = offset
                view["observed_job_remainder"] = ""
                view["observed_job_stage"] = None
                view["observed_job_line"] = ""
                if view["observed_job_legacy"]:
                    tabs.push({"kind": "build_log",
                               "text": "[earlier build log] this build did not "
                                       "record where it started; output above may "
                                       "come from before this page attached\n"})

            def _display(ev: dict) -> None:
                view["build_lines"].append(ev.get("text", ""))
                sub = _build_substage(ev.get("text", ""))
                if sub:
                    view["observed_job_stage"] = sub
                view["observed_job_line"] = ev.get("text", "").strip()
                tabs.push(ev)

            try:
                offset, remainder = _drain_build_log(
                    log, view.get("observed_job_offset") or 0,
                    view.get("observed_job_remainder") or "", _display)
            except OSError:
                # A missing/rotated log resets this page's byte cursor only --
                # never the execution state, which is the job row's business.
                view["observed_job_offset"] = 0
                view["observed_job_remainder"] = ""
                return
            view["observed_job_offset"] = offset
            view["observed_job_remainder"] = remainder

        def _paint_observed_build(pres: dict) -> None:
            """Show a build THIS page does not drive on its stage tabs: the queued
            hourglass while it waits for a host slot, then the sub-stage its log
            actually reached. Display only -- no driver, no enqueue, no writes."""
            pid = state.get("project_id")
            if not pid or state.get("running") or _LIVE_RUNS.get(pid) is not None:
                return
            job = _newest_project_job(pid, state.get("user_id"))
            if job is None:
                return
            if job.status == "queued":
                tabs.mark_queued(pres.get("queue_note") or "")
            elif job.status == "running":
                stage = view.get("observed_job_stage")
                if stage:
                    tabs.mark_building(stage, view.get("observed_job_line") or "")

        def _live_sig():
            # Includes the running flag so a run parking on a question (it stays
            # registered) still refreshes the list's status label. list() first:
            # design/build threads insert and pop entries concurrently, and
            # iterating the live dict here raises 'dictionary changed size'.
            return tuple(sorted(
                (pid, bool(st.get("running")))
                for pid, st in list(_LIVE_RUNS.items())
                if st.get("user_id") == user.id))

        def render():
            # This timer only ticks while the page's websocket is connected, so it
            # is the "still watching" signal that suppresses walk-away emails.
            notify.mark_active(state.get("user_id"))
            evs = state["events"]
            # A continuation replaces the attempt's event list. Each attached page
            # has its own cursor, so reset it when that list changes rather than
            # skipping the new attempt until it grows beyond the old cursor.
            if view.get("event_list") is not evs:
                view["event_list"] = evs
                view["rendered"] = 0
                view["build_lines"] = []
            changed = False
            while view["rendered"] < len(evs):
                e = evs[view["rendered"]]
                view["rendered"] += 1
                if e.get("kind") == "build_log":
                    text = e.get("text", "")
                    # Native stdout is kept for support. The same check has
                    # one owner-facing entry, in the Synthesize issue panel.
                    if text.lstrip().startswith("[USB routing contract] "):
                        continue
                    view["build_lines"].append(text)
                tabs.push(e)
                changed = True
            if changed:
                tabs.flush()
            if is_admin(user) and state["spend"] is not None:
                spend.text = f"Ledger-recorded cost this design: ${state['spend']:.4f}"

            # ---- workspace summary + failure card ---------------------------
            # The in-memory stream is ticked at 0.2 s, but the disk + queue
            # observers (which cost file stats and a database query) run at 1 s,
            # and the summary text is only rewritten when a fact actually changed.
            now = time.monotonic()
            observe_disk = now - view.get("observed_at", 0.0) >= 1.0
            if observe_disk:
                view["observed_at"] = now
                pres = _workspace_presentation()
                view["presentation"] = pres
                rebuild = view.get("rebuild_board_button")
                if rebuild is not None and not rebuild.is_deleted:
                    rebuild.set_visibility(not (pres or {}).get("block_blind_retry"))
                if (delivery := view.get("fab_delivery")) is not None:
                    delivery.set_visibility(bool(pres and pres["download_ready"]
                                                 and pres["attempt_generation"] == state["attempt_generation"]))
                summary_card.set_visibility(pres is not None)
                if pres is not None:
                    _paint_summary(pres)
                    _paint_stage_issues(pres)
                    _paint_failure_card(pres)
                    tabs.set_live(pres["status"] in (
                        "running", "retrying", "queued", "finalizing", "starting",
                        "awaiting_input"))
                    # A durable parked run keeps its question's stage marked even
                    # though that stage's artifact already committed.
                    if pres["status"] == "awaiting_input":
                        tabs.mark_parked(pres["stage"])
                    # A build running outside this page (the standalone worker, or
                    # another process after a restart) is watched READ-ONLY.
                    _observe_foreign_job()
                    _paint_observed_build(pres)
                    # Revalidation can reuse an approved stage without emitting
                    # another stage_done. Reconcile attached tabs, not just reloads.
                    if pres["status"] in ("failed", "complete", "complete_with_warnings", "review_required"):
                        stamp = (state.get("project_id"), pres["attempt_generation"],
                                 pres["status"], pres["derived"])
                        if view.get("settled_attempt") != stamp:
                            view["settled_attempt"] = stamp
                            saved = _workspace_signals().get("state") or {}
                            tabs.set_statuses(
                                pres["derived"], saved.get("stage_status"),
                                electrical_review_complete=_electrical_review_state(saved) == "complete",
                            )
                elif view.get("failure_shown"):
                    view["failure_shown"] = False
                    failure_box.clear()
                    failure_card.set_visibility(False)

            # ---- replay finished: make the ONE authoritative selection ------
            # Replay is rendering history, not a state transition: once the loaded
            # backlog is drained, apply the current derived statuses and pick the
            # stage that needs attention exactly once. Afterwards a manual tab
            # choice is respected (the follow control brings you back).
            if view.get("replay_pending") and view["rendered"] >= len(evs):
                view["replay_pending"] = False
                pres = view.get("presentation")
                # Replay is rendering HISTORY: re-apply the authoritative
                # artifact-derived statuses so an old stage_start from a lost
                # attempt cannot leave a stage looking like it is still running.
                # A genuinely live attempt keeps the status the stream set.
                if pres and pres["status"] not in (
                        "running", "retrying", "queued", "finalizing", "starting",
                        "awaiting_input"):
                    sj_now = (_read_state_json(Path(state["ws"]))
                              if state.get("ws") else {})
                    tabs.set_statuses(
                        pres.get("derived") or {},
                        sj_now.get("stage_status"),
                        electrical_review_complete=_electrical_review_state(sj_now) == "complete",
                    )
                tabs.end_replay(
                    _select_stage(pres, pres.get("derived") or {}) if pres else None)
            else:
                # Re-assert a selection the browser's initial tab value may have
                # echoed over (see StageTabs.settle).
                tabs.settle()

            # Board ID chip: tracks the open design (state rebinding included).
            code = state.get("board_code")
            want = f"Board ID: {code}" if code else ""
            if board_label.text != want:
                board_label.text = want
                board_label.set_visibility(bool(want))

            # A background run starting or ending (this page's, another tab's,
            # or one this page detached from) changes what the project list
            # should offer (Open/Download, status), so rebuild it on roster
            # changes -- this is what used to need a manual page reload.
            sig = _live_sig()
            if sig != view.get("live_sig"):
                view["live_sig"] = sig
                refresh_account_ui()

            # Clarifying-question panel: (re)build only when the question set changes
            # (a worker parks the run from its thread; this picks it up next tick).
            if state.get("questions") != view.get("questions_rendered"):
                build_question_panel()

            # Design-stage inspectors: rebuild from state.json whenever it changes.
            # read_root is the scratch workspace, or (on a reopen) the durable
            # project root -- the readers resolve either via the storage accessors.
            read_root = Path(state["ws"]) if state.get("ws") else None
            if read_root:
                # Seed the price cache from this project's persisted prices once
                # (so a reopen shows costs immediately, before any new fetch).
                if view.get("prices_loaded_ws") != str(read_root):
                    view["prices_loaded_ws"] = str(read_root)
                    _load_price_cache(read_root)
                mt = _mtime(_state_path(read_root))
                if mt and mt != view["state_mtime"]:
                    view["state_mtime"] = mt
                    sj = _read_state_json(read_root)
                    if not sj:
                        # Caught the file mid-write: un-consume the mtime and
                        # retry next tick instead of wiping the inspectors.
                        view["state_mtime"] = None
                    else:
                        # Unconditional set: an empty spec CLEARS a stage whose
                        # slot was nulled by an edit (it used to stay stale).
                        # set_inspector keeps an in-progress live draft on screen.
                        for stg in ("intent", "functional_spec", "architecture",
                                    "bom", "wiring", "place_route", "electrical_review"):
                            inspector_dir = (
                                Path(state["project_dir"])
                                if state.get("project_dir") else None
                            )
                            rs = view["run_status"] if stg == "place_route" else {}
                            tabs.set_inspector(stg, _inspector_spec(
                                stg, sj, rs, inspector_dir, view["build_lines"]))
                        # Live-price any BOM parts in the background (fills in the
                        # cost column + total once the fetch lands; cached parts
                        # are instant).
                        bom_parts = (sj.get("bom") or {}).get("parts") or []
                        if bom_parts:
                            # In view mode str(read_root) is the durable root, so the
                            # background _save_price_cache writes through to durable
                            # kicraft/<price file> -- the intended cache, no workspace.
                            _ensure_bom_prices(bom_parts, str(read_root), state)

            # Prices arrive on a background thread; re-render the BOM when they do.
            if read_root and state.get("prices_rev") != view.get("prices_rev_seen"):
                view["prices_rev_seen"] = state.get("prices_rev")
                spec = _inspector_spec(
                    "bom", _read_state_json(read_root), {}, None,
                    view["build_lines"])
                if spec:
                    tabs.set_inspector("bom", spec)

            # Even when the build later FAILS, show the schematic as soon as synthesis
            # writes the sheets: discover the generated dir from the workspace so the
            # viewer never depends on a project_stem being recorded or on the pre-build
            # wiring having found one. Self-heals on both live and reopened runs.
            if state["project_dir"] is None and read_root:
                pd = _discover_generated_dir(read_root)
                if pd is not None:
                    state["stem"] = pd.name
                    state["project_dir"] = str(pd)
                    state["token"] = _register_project_dir(pd)

            project_dir = Path(state["project_dir"]) if state["project_dir"] else None
            current_dir = str(project_dir) if project_dir is not None else None
            if view.get("project_dir_seen") != current_dir:
                previous_history = view.get("history_panel")
                if previous_history is not None:
                    previous_history.dispose()
                view["history_panel"] = None
                tabs.history_slot("place_route").clear()
                view["project_dir_seen"] = current_dir
                view.update(sch_view=None, pcb_view=None, pcb_mtime=None,
                            pcb_overlay_url=None, run_mtime=None, run_status={},
                            leaf_progress_sig=None, leaf_gallery_slot=None,
                            place_route_detail=None)
                if not view.get("layout_editor"):
                    tabs.view_slot("synthesize").clear()
                    tabs.view_slot("place_route").clear()

            # Schematic appears in the Synthesize tab once synth writes the sheets.
            if project_dir is not None and view["sch_view"] is None:
                srcs = _schematic_sources(project_dir, state["stem"], state["token"])
                if srcs:
                    sj = _read_state_json(read_root) if read_root else {}
                    tabs.set_inspector("synthesize", _inspector_spec(
                        "synthesize", sj, {}, project_dir, view["build_lines"],
                        workspace=read_root))
                    slot = tabs.view_slot("synthesize")
                    slot.clear()  # an edit-rerun renders again; never stack views
                    with slot:
                        view["sch_view"] = _render_synth_view(
                            srcs, state["stem"], project_dir)

            # Place/route: live progress bar (inspector) + KiCanvas board views
            # (view_slot) during the build, replaced by the final PCB when done.
            if project_dir is not None:
                if view.get("history_panel") is None and state.get("token"):
                    from .layout_history import LayoutHistoryPanel
                    with tabs.history_slot("place_route"):
                        view["history_panel"] = LayoutHistoryPanel(
                            project_dir, state["token"], generation=state.get("attempt_generation"),
                        )
                if view.get("history_panel") is not None:
                    view["history_panel"].refresh()
                rs = view["run_status"]
                progress_changed = False
                rmt = _artifact_mtime_ns(project_dir / ".experiments" / "run_status.json")
                if rmt != view["run_mtime"]:
                    status = _read_run_status(project_dir) if rmt is not None else {}
                    # Don't consume a partial write; retry without clearing the UI.
                    if status or rmt is None:
                        view["run_mtime"] = rmt
                        view["run_status"] = rs = status
                        progress_changed = True
                if ((rs or progress_changed) and state["token"]
                        and not state["pcb_ready"] and not view.get("layout_editor")
                        and (observe_disk or progress_changed or view["leaf_progress_sig"] is None)):
                    # Solvers can write previews while the status file is quiet.
                    prog = _refresh_leaf_gallery(project_dir, state["token"], rs, tabs, view)
                    if rs and prog != rs.get("_leaf_progress", []):
                        rs["_leaf_progress"] = prog
                        progress_changed = True
                if progress_changed:
                    # The measured layout phase, never a fabricated overall percentage.
                    view["place_route_detail"] = (
                        _build_place_route_progress(rs, rs.get("_leaf_progress") or [])
                        if rs else None
                    )
                    tabs.set_inspector("place_route", _inspector_spec(
                        "place_route", {}, rs, project_dir, view["build_lines"]))
                if state["pcb_ready"] and not view.get("layout_editor"):
                    pcb_name = f"{state['stem']}.kicad_pcb"
                    pcb_path = project_dir / pcb_name
                    pcb_url = f"/project/{state['token']}/{pcb_name}"
                    board_state = _read_state_json(read_root) if read_root else {}
                    pcb_section = _pcb_error_section(
                        board_state, project_dir, view["build_lines"], state["token"]
                    )
                    overlay_url = pcb_section.get("overlay_url") if pcb_section else None
                    rebuild_board = (
                        view["pcb_view"] is None
                        or overlay_url != view.get("pcb_overlay_url")
                    )
                    if rebuild_board:
                        view["pcb_mtime"] = _mtime(pcb_path)
                        view["pcb_overlay_url"] = overlay_url
                        slot = tabs.view_slot("place_route")
                        slot.clear()  # drop progress gallery or stale board view
                        with slot:
                            # Toolbar first: below the near-fullscreen viewer
                            # it sits under the fold and nobody finds the
                            # layout editor. Click during a still-running
                            # build is refused by the open handler.
                            _layout_editor_entry_row(title="PCB")
                            if overlay_url:
                                ui.label("Failure locations (red arrows)").classes(
                                    "text-sm font-semibold mt-2").style("color:#fca5a5")
                                ui.image(overlay_url).classes(
                                    "w-full max-w-3xl rounded-borders q-mb-sm").style(
                                        _BUILD_VIEW_STYLE)
                            view["pcb_view"] = KiCanvasView(
                                [KiCanvasSource(pcb_url, pcb_name)],
                                height="", style=_BUILD_VIEW_STYLE)
                    else:
                        mt = _mtime(pcb_path)
                        if mt != view["pcb_mtime"]:
                            view["pcb_mtime"] = mt
                            view["pcb_view"].refresh()

                # Partial leaf results are inspectable. The editor independently
                # gates Save and Route on the current schematic hierarchy.
                if (not view.get("rescue_offered")
                        and not view.get("layout_editor")
                        and not state["running"]
                        and not (view.get("presentation") or {}).get("stopped_before_emission")
                        and (state.get("ok") is False or state.get("failed"))
                        and state["token"]
                        and leaf_artifacts_exist(project_dir)):
                    view["rescue_offered"] = True
                    with tabs.view_slot("place_route"):
                        with ui.card().classes("w-full p-3").style(
                                "border:1px solid #b45309;background:#451a03"):
                            ui.label(
                                "Automatic board layout did not finish. You can inspect the "
                                "available circuit blocks in the layout editor. Saving and "
                                "routing require every block to have a routed board."
                            ).classes("text-sm").style("color:#fcd34d")
                            _layout_editor_entry_row(
                                "Rescue: lay out the board manually")

            if state["done"]:
                design_btn.enable()
                if not view["account_refreshed"]:
                    view["account_refreshed"] = True
                    refresh_account_ui()
                # The user is looking at the finished result, so it no longer
                # counts as "unseen" for the auto-open default. Parked runs are
                # done=True too but not terminal -- their result is still owed.
                if (state["project_id"] and not view["viewed_marked"]
                        and state.get("status") != "awaiting_input"):
                    view["viewed_marked"] = True
                    try:
                        _store().mark_viewed(state["project_id"])
                    except Exception:
                        pass
                if state["ok"]:
                    if not view["fab_done"]:
                        view["fab_done"] = True
                        sj = _read_state_json(read_root) if read_root else {}
                        rs = view["run_status"]
                        # Non-blocking fab warnings (e.g. a minor courtyard clip):
                        # the project IS ready + 3D-rendered, but we flag the gap
                        # in yellow rather than a plain green "Done".
                        build_warnings = list(
                            (sj.get("artifacts") or {}).get("build_warnings") or []
                        )
                        view["fab_caution"] = bool(build_warnings)
                        fab_pres = _workspace_presentation() or {}
                        fab_assurance = fab_pres.get("assurance") or {}
                        for stg in ("synthesize", "place_route", "electrical_review", "fab"):  # finalize build logs
                            tabs.set_inspector(stg, _inspector_spec(
                                stg, sj, rs, project_dir, view["build_lines"],
                                assurance=fab_assurance if stg == "fab" else None,
                                workspace=read_root))
                        if state["zip"]:
                            with tabs.view_slot("fab"), ui.column().classes("w-full") as delivery:
                                if fab_pres.get("download_ready"):
                                    view["fab_delivery"] = delivery
                                # The honest export label: what this package is and is
                                # not, directly above the download that used to imply
                                # fabrication readiness on its own.
                                if fab_assurance:
                                    ui.label(str(fab_assurance.get("label") or "")).classes(
                                        "text-sm font-semibold").style(
                                            f"color:{fab_assurance.get('color') or '#94a3b8'}")
                                    ui.label(str(fab_assurance.get("summary") or "")).classes(
                                        "text-xs w-full max-w-3xl"
                                    ).style("color:#94a3b8;white-space:normal")
                                if build_warnings:
                                    with ui.element("div").classes(
                                        "w-full max-w-3xl q-mb-sm q-pa-sm rounded-borders"
                                    ).style("background:#422006;border:1px solid #eab308"):
                                        ui.label("⚠ Fabricable, with a caution").classes(
                                            "text-sm text-weight-medium"
                                        ).style("color:#eab308")
                                        for w in build_warnings:
                                            ui.label(w).classes("text-xs").style(
                                                "color:#fde68a"
                                            )
                                # Model bodies are best-effort; report actual STEP
                                # reference coverage rather than implying a full assembly.
                                ui.label(_step_model_summary(sj.get("artifacts") or {})).classes(
                                    "text-xs w-full max-w-3xl q-mb-sm"
                                ).style("color:#94a3b8")
                                png = (project_dir / "fab" / "board_3d.png"
                                       if project_dir else None)
                                if png is not None and png.is_file() and state["token"]:
                                    ui.image(
                                        f"/project/{state['token']}/render/fab/"
                                        f"board_3d.png?v={int(png.stat().st_mtime)}"
                                    ).classes("w-full max-w-3xl rounded-borders q-mb-sm")
                                if fab_pres.get("download_ready"):
                                    ui.button("Download KiCad project (.zip)", icon="download",
                                              on_click=lambda pid=state["project_id"],
                                              gen=fab_pres["attempt_generation"], z=fab_pres["zip_path"]:
                                              _download_current_fab(pid, gen, z)) \
                                        .props("color=positive")
                                else:
                                    # state["zip"] exists but is not the CURRENT
                                    # design's export (a stale preview): offering it
                                    # would present a superseded board as this design.
                                    ui.label(
                                        "This package is not offered for download: it is not "
                                        "the current design's export. "
                                        + str(fab_assurance.get("summary") or "")
                                    ).classes("text-xs w-full max-w-3xl") \
                                        .style("color:#eab308;white-space:normal")
                elif state["ok"] is False:
                    # The failure is reported by the shared presentation: an inline
                    # card with the cause, what survived, and the actions that are
                    # actually possible. The failure itself is auto-filed for
                    # support by the worker; opening a modal over the page is not
                    # how a user finds out, so nothing is opened automatically.
                    if state.get("pcb_ready"):
                        _mark_fab_invalid()

        refresh_account_ui()
        view["live_sig"] = _live_sig()
        # Default view: an explicit /?project=<id> deep link (the clone flow and
        # the notification emails) wins; otherwise surface the design that needs
        # the user instead of a blank composer -- a run still going (or parked on
        # a question) first, else the newest finished design they haven't seen.
        # Arriving with a prefilled brief (?prompt= / a sample picked before
        # signup) means "start a new one", so that keeps the composer.
        if requested is not None:
            open_project(requested, notify=False)
        elif not prefill:
            _auto = _pick_default_project(user.id)
            if _auto is not None:
                open_project(_auto, notify=False)
        ui.timer(0.2, render)

    # Non-sticky: the branding sits at the end of the page content and scrolls
    # away with it (fixed=False) rather than pinning to the viewport bottom --
    # on mobile the pinned banner used to overlap the composer.
    with ui.footer(fixed=False).classes("justify-center py-1") \
            .style("background:var(--kc-bg);border-top:1px solid var(--kc-border)"):
        _laforest_footer()


if os.environ.get("KICRAFT_WEB_DEMO"):

    # A canned committed-state for the flashlight brief, so the demo populates the
    # per-stage inspector windows (not just the streaming) for screenshots. Shaped
    # like ConversationState so it feeds the real _inspector_spec builders.
    _DEMO_STATE = {
        "project_stem": "FLASHLIGHT",
        "intent": {"goal": "USB-C rechargeable 18650 flashlight, no microcontroller",
                   "inferred_expertise": "intermediate",
                   "constraints": ["single-sided assembly ok", "through-hole 18650 holder"],
                   "named_parts": ["TP4056", "18650 cell"],
                   "assumptions": ["USB-C 5V input (defaulted)"]},
        "functional_spec": {"blocks": [
            {"name": "USB_C_INPUT", "category": "power", "purpose": "5V from USB-C"},
            {"name": "CHARGER", "category": "power", "purpose": "TP4056 Li-ion charger"},
            {"name": "LED_DRIVER", "category": "power", "purpose": "constant-current boost"}],
            "connections": [{"from_block": "USB_C_INPUT", "to_block": "CHARGER",
                             "signal_type": "power"}],
            "assumptions": ["1A charge current (defaulted)"]},
        "architecture": {"sheets": [{"name": "MAIN", "stem": "FLASHLIGHT", "function": "all"}],
                         "power_nets": ["VBUS", "VBAT", "GND"],
                         "rail_voltages": {"VBUS": 5.0, "VBAT": 4.2},
                         "topologies": {"LED_DRIVER": "boost constant-current"},
                         "mcu_present": False, "comms_protocols": [], "inter_sheet_nets": []},
        "bom": {"parts": [
            {"ref": "U1", "value": "TP4056", "symbol": "tp4056:TP4056_C725790",
             "footprint": "tp4056:ESOP-8", "sheet": "MAIN"},
            {"ref": "J1", "value": "USB-C", "symbol": "usb-c-16p:TYPE-C-31-M-12",
             "footprint": "usb-c-16p:TYPE-C", "sheet": "MAIN"},
            {"ref": "D1", "value": "white LED", "symbol": "Device:LED",
             "footprint": "LED_SMD:LED_0603_1608Metric", "sheet": "MAIN"}],
            "connections": [
                {"net_name": "VBUS", "sheet": "MAIN",
                 "endpoints": [{"ref": "J1", "pin": "A4"}, {"ref": "U1", "pin": "4"}]},
                {"net_name": "GND", "sheet": "MAIN",
                 "endpoints": [{"ref": "J1", "pin": "A1"}, {"ref": "U1", "pin": "3"}]}],
            "no_connect_pins": [{"ref": "J1", "pin": "A8"}, {"ref": "J1", "pin": "B8"}]},
        "artifacts": {"status": "ok", "fab_zip": "FLASHLIGHT_fab.zip"},
    }

    # Canned prices for the demo BOM (keyed by _price_key) so the cost column +
    # total render with no network. TP4056/USB-C come from curated bundles, so
    # they resolve to their manifest LCSC id (id:C…); the LED is a generic passive.
    _DEMO_PRICES = {
        "id:C725790": {"unit_price": 0.18, "lcsc": "C725790", "stock": 9999},
        "id:C165948": {"unit_price": 0.0667, "lcsc": "C165948", "stock": 9999},
        "kw:white LED 0603": {"unit_price": 0.014, "lcsc": "C72043", "stock": 9999},
    }

    @ui.page("/demo")
    def demo_page():
        """Dev-only: replay a canned design through the per-stage tabs so the layout
        and styling can be previewed and screenshotted with no spend or network.
        Registered only when KICRAFT_WEB_DEMO is set (off in production)."""
        ui.dark_mode().enable()
        ui.query("body").style("background:var(--kc-bg)")
        _mobile_head()
        with ui.header().classes("items-center justify-between") \
                .style("background:var(--kc-surface);border-bottom:1px solid var(--kc-border)"):
            ui.label("KiCraft").classes("text-xl font-bold text-white")
            ui.label("design preview (demo)").classes("text-sm kc-tagline").style("color:#94a3b8")
        with ui.column().classes("w-full mx-auto p-4 gap-3").style("max-width:1600px"):
            ui.label("Replaying a canned design to preview the per-stage tabs.") \
                .classes("text-sm").style("color:#94a3b8")
            tabs = StageTabs(draft_spec=lambda stg, obj: _draft_sections(
                stg, obj, prices=_DEMO_PRICES))
            d = {"events": demo_events(), "i": 0, "build_lines": []}

            def step():
                evs = d["events"]
                pushed = 0
                while d["i"] < len(evs) and pushed < 2:  # ~2 events/tick = streaming feel
                    e = evs[d["i"]]
                    if e.get("kind") == "build_log":
                        d["build_lines"].append(e.get("text", ""))
                    tabs.push(e)
                    if e.get("kind") == "stage_done":
                        stg = e.get("stage")
                        tabs.set_inspector(stg, _inspector_spec(
                            stg, _DEMO_STATE, {}, None, [], prices=_DEMO_PRICES))
                    elif e.get("kind") == "build_done":
                        rs = {"phase": "done", "progress_percent": 100}
                        for stg in ("synthesize", "place_route", "electrical_review", "fab"):
                            tabs.set_inspector(stg, _inspector_spec(
                                stg, _DEMO_STATE, rs, None, d["build_lines"]))
                    d["i"] += 1
                    pushed += 1
                tabs.flush()
                if d["i"] >= len(evs):
                    timer.cancel()  # replay finished; stop ticking

            timer = ui.timer(0.25, step)


# Admin dashboards live in their own module; importing it registers the
# /admin/* @ui.page routes (and pulls its shared helpers from this module).
# Reload-safety: the web test harnesses call importlib.reload(web) to reset
# module state between cases. That re-runs web's own @ui.page decorators but NOT
# an already-imported submodule's, and NiceGUI drops a page route whose module
# didn't (re-)register -- so on a *reload* (not the first import) we must re-run
# routes_admin too, or every /admin/* page 404s. (render_serving is immune: its
# @app.get routes live on the FastAPI app, which a reload doesn't clear.)
from . import routes_admin  # noqa: E402,F401  side-effecting: registers routes
if "_ADMIN_ROUTES_REGISTERED" in globals():  # set below => this is a reload
    importlib.reload(routes_admin)
_ADMIN_ROUTES_REGISTERED = True


async def _healthz() -> PlainTextResponse:
    from .service_control import HEALTH_BODY

    return PlainTextResponse(HEALTH_BODY, headers={"Cache-Control": "no-store"})


def main() -> None:
    from .service_control import HEALTH_PATH, unmanaged_launch

    if unmanaged_launch("web"):
        print("KiCraft web is owned by the persistent systemd user unit", flush=True)
        return
    Settings.from_env()  # fail fast if OPENROUTER_API_KEY is missing; also loads .env
    store = _store()
    if sys.platform == "linux":
        from .deployment_idle import DeploymentActivity

        DeploymentActivity(store.path).register_service("web")
    if not (_signup_code() or store.signup_open()
            or any(c["enabled"] for c in store.list_invite_codes())):
        print("WARNING: public signup is off and no invite code exists; no one can "
              "register. Mint a code at /admin/invites or set KICRAFT_SIGNUP_CODE.")
    _gc_workspaces()
    # Recover builds that outlived the previous web process (see _orphan_reaper).
    threading.Thread(target=_orphan_reaper, daemon=True).start()
    # Always-on host-resource sampler feeding the /admin usage charts
    # (drive / RAM / CPU over time). Idempotent + daemon; failures are
    # swallowed inside the sampler so they never affect serving.
    try:
        from .host_metrics import start_host_metrics_sampler
        start_host_metrics_sampler()
    except Exception:  # pragma: no cover - diagnostics only
        print("WARNING: host-metrics sampler failed to start; "
              "/admin usage charts will be empty until restart.")
    app.get(HEALTH_PATH, include_in_schema=False)(_healthz)
    ui.run(
        host=os.environ.get("KICRAFT_WEB_HOST", "127.0.0.1"),
        port=int(os.environ.get("KICRAFT_WEB_PORT", "8080")),
        title="KiCraft",
        # Shared with the capability tokens; never falls open to a public
        # default (render_serving generates a per-process secret when unset).
        storage_secret=render_serving.storage_secret(),
        reload=False,
        show=False,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
