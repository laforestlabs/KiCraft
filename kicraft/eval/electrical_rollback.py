"""Rehearse a selective electrical rollback in disposable workspaces, offline.

An older runtime must not serve upgraded workspaces or their project rows.
Restore only a separately preserved, revalidated legacy snapshot. This tool
never starts services, changes a checkout, or modifies a retained snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _state_path(root: Path) -> Path:
    return root / ".kicraft/state.json"


def restore_legacy_snapshot(root: Path, original: bytes, brief: bytes) -> Path:
    """Restore input custody only: never copy artifact pointers, ZIPs or jobs."""
    state = json.loads(original)
    plan = state.get("electrical_plan") or {}
    if (plan.get("schema_version") not in (None, 1) or not plan.get("graph")
            or "pending_requirements" in plan or state.get("artifacts") is not None):
        raise ValueError("rollback needs a separately accepted legacy snapshot without artifact pointers")
    expected = _sha(json.dumps(brief.decode(), sort_keys=True).encode())
    if plan.get("brief") != expected:
        raise ValueError("legacy snapshot does not bind the supplied brief")
    root.mkdir(mode=0o700)
    path = _state_path(root)
    path.parent.mkdir()
    path.write_bytes(original)
    (root / "brief.txt").write_bytes(brief)
    return path


def _require(condition, error):
    if not condition:
        raise RuntimeError(error)


def _authority(root: Path, *, fab: bool, expected: str | None = None) -> str:
    from kicraft.design.models import ConversationState
    from kicraft.server import electrical_session as electrical

    path = _state_path(root)
    original = path.read_bytes()
    state = ConversationState.model_validate_json(original)
    try:
        electrical.verify_promotion(
            path, state, {"electrical_plan_sha256": electrical.digest(state.electrical_plan)}, do_fab=fab,
        )
    except electrical.ElectricalAuthorityError as exc:
        if expected is None or expected not in str(exc):
            raise
        verdict = exc.failure_kind
    else:
        _require(expected is None, "native promotion granted authority to a refused receipt")
        verdict = "accepted"
    _require(path.read_bytes() == original, "the native authority check changed saved design bytes")
    return verdict


def _publication_rehearsal(
    scratch: Path, legacy: bytes, upgraded: bytes, brief: bytes, *, old_web: bool,
) -> dict:
    """Exercise actual web reads and orphan generation fencing on a private store."""
    from kicraft.server import web
    from kicraft.server.accounts import AccountStore

    store = AccountStore(scratch / "accounts.db", scratch / "projects")
    web._STORE = store
    user = store.create_user("rollback-rehearsal@example.invalid", "a-local-test-password")
    user = store.consume_verification_token(store.create_verification_token(user.id))
    store.set_tier(user.email, "pro")  # the disposable project must remain private
    pid = store.create_project(user.id, brief.decode(), is_public=False, auto_default_questions=False)
    _require(pid is not None, "could not create the rehearsal project")
    root = store.projects_dir / str(user.id) / str(pid)
    before = store.get_project(pid)
    generation = before.attempt_generation
    state = json.loads(upgraded)
    stem = state["project_stem"]
    project = root / "generated" / f"attempt-{generation}" / stem
    project.mkdir(parents=True)
    (project / f"{stem}.kicad_pcb").write_text("(kicad_pcb)")
    (project / f"{stem}.kicad_sch").write_text("(kicad_sch)")
    state["artifacts"] = {"project_dir": str(project), "status": "ok"}
    path = _state_path(root)
    path.parent.mkdir()
    exposed_bytes = json.dumps(state).encode()
    path.write_bytes(exposed_bytes)
    archive = root / "kicraft_project.zip"
    # An inert sentinel models the pathname an old row retained. It is not an
    # accepted board or a manufacturing package; no native/fab command runs.
    sentinel = b"rollback rehearsal: no fabrication content"
    archive.write_bytes(sentinel)
    job_id = store.enqueue_build(
        workspace=str(root), project_id=pid, user_id=user.id,
        kind="manual_route", attempt_generation=generation,
    )
    _require(store.claim_build(job_id, "offline-rehearsal"), "could not claim the old job")
    _require(store.finish_build(job_id, rc=0), "could not close the old job")
    store.finish_project(pid, "ok", stem=stem, dir_path=str(root), zip_path=str(archive))
    presentation = web._project_presentation(store.get_project(pid))
    pre_fence = presentation["download_ready"]
    _require(pre_fence is old_web, f"unexpected pre-fence publication status: {presentation['status']}")

    # Stop exposing the upgraded row before relocating its entire workspace.
    # Only the test's private store is changed; this is not a service action.
    store.finish_project(pid, "interrupted", stem=stem)
    quarantine = scratch / "quarantined-upgrade"
    root.rename(quarantine)
    new_generation = store.begin_project_attempt(pid)
    _require(new_generation > generation, "restoration did not advance the generation fence")
    restored = restore_legacy_snapshot(root, legacy, brief)
    web._finalize_orphan(store.get_build_job(job_id))
    current = store.get_project(pid)
    _require(
        current.attempt_generation == new_generation and current.status == "running"
        and current.zip_path is None and not archive.exists()
        and not web._project_presentation(current)["download_ready"],
        "a stale manual result escaped the rollback publication fence",
    )
    _require(restored.read_bytes() == legacy, "restored legacy bytes were rewritten")
    _require((quarantine / archive.name).read_bytes() == sentinel
             and _state_path(quarantine).read_bytes() == exposed_bytes,
             "quarantine changed prior evidence")
    return dict(pre_fence_downloadable=pre_fence, post_fence_downloadable=False,
                retired_generation=generation, restored_generation=new_generation,
                restored_state_sha256=_sha(legacy), quarantined_state_sha256=_sha(exposed_bytes))


def _phase(checkout: Path, run: Path, phase: str, hold: str) -> dict:
    # Isolate before importing either checkout's native authority or web code.
    runpy.run_path(str(Path(__file__).with_name("electrical_offline.py")))["isolate"]()

    def refuse_execution(event, args):
        if event == "subprocess.Popen":
            executable, argv, cwd, env = args
            if executable == "/sbin/ldconfig" and argv == ["/sbin/ldconfig", "-p"]:
                return  # ctypes' read-only library lookup during NiceGUI import
            # Migration uses the ordinary stage-commit subprocess. It inherits
            # the kernel network filter and imports only this phase's checkout.
            if (phase == "upgrade" and executable == sys.executable
                    and argv[:4] == [sys.executable, "-m", "kicraft.design.cli_app", "stage-commit"]
                    and Path(cwd).resolve().is_relative_to(run)
                    and env.get("PYTHONPATH") == str(checkout)):
                return
        elif event not in ("os.system", "os.exec", "os.posix_spawn", "os.fork"):
            return
        raise RuntimeError(f"process creation is not allowed in the rollback probe: {event}")

    sys.addaudithook(refuse_execution)
    sys.path.insert(0, str(checkout))
    os.environ.update(PYTHONPATH=str(checkout), PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(run))
    from kicraft.server import electrical_session as electrical
    from kicraft.parts_library import jlcparts, lcsc_retail

    _require(Path(electrical.__file__).resolve().is_relative_to(checkout), "wrong authority checkout imported")
    observed = float(os.environ["KICRAFT_INVENTORY_AS_OF"])
    if phase != "upgrade":
        # Historical adapters predate the explicit as-of setting. Freeze only
        # their source observation clocks, not DB timestamps or runtime clocks.
        jlcparts.time = lcsc_retail.time = SimpleNamespace(time=lambda: observed)
    legacy_root, held_root, upgraded_root = (run / name for name in ("legacy", "held", "upgraded"))
    legacy = _state_path(legacy_root).read_bytes()
    brief = (legacy_root / "brief.txt").read_bytes()
    if phase == "legacy":
        return dict(legacy=_authority(legacy_root, fab=True), held_layout=_authority(held_root, fab=False),
                    held_fab=_authority(held_root, fab=True, expected=hold))
    if phase == "upgrade":
        from kicraft.server import session

        path = restore_legacy_snapshot(upgraded_root, legacy, brief)
        _authority(upgraded_root, fab=False, expected="saved electrical design changed")
        result = session.run_session(upgraded_root, brief.decode(), session.DESIGN_STAGES[1:],
                                     auto_default_questions=False)
        _require(result.get("status") == "ok", f"retained approval did not migrate: {result.get('message')}")
        upgraded = path.read_bytes()
        before, after = (json.loads(data)["electrical_plan"] for data in (legacy, upgraded))
        _require(before["graph"] == after["graph"] and after.get("schema_version") == 2
                 and before["profile"] == after["profile"] and after.get("brief") == before["brief"],
                 "migration did not retain the approved brief, graph and operating point")
        web = _publication_rehearsal(run / "candidate-publication", legacy, upgraded, brief, old_web=False)
        return dict(state_sha256=_sha(upgraded), graph=after["graph"],
                    authority=_authority(upgraded_root, fab=True),
                    held_fab=_authority(held_root, fab=True, expected=hold), publication=web)

    # Test the exact upgraded bytes with a matching sidecar hash. Also hold all
    # old receipt values constant in a separate negative control except for the
    # unrecognized schema marker, ruling out a denial due only to inventory drift.
    upgraded = _state_path(upgraded_root).read_bytes()
    marker_root = run / "unknown-schema"
    path = restore_legacy_snapshot(marker_root, legacy, brief)
    marker = json.loads(legacy)
    marker["electrical_plan"]["schema_version"] = 2
    path.write_text(json.dumps(marker))
    denied = _authority(upgraded_root, fab=True, expected="saved electrical design changed")
    marker_denied = _authority(marker_root, fab=True, expected="electrical plan is stale")
    web = _publication_rehearsal(run / "deployed-publication", legacy, upgraded, brief, old_web=True)
    restored_root = run / "restored-authority"
    restore_legacy_snapshot(restored_root, legacy, brief)
    return dict(upgraded_authority=denied, unknown_schema_authority=marker_denied,
                upgraded_state_sha256=_sha(upgraded), restored_authority=_authority(restored_root, fab=True),
                held_fab=_authority(held_root, fab=True, expected=hold), publication=web)


def _run_phase(checkout, run, phase, hold, env):
    completed = subprocess.run(
        [sys.executable, "-IB", str(Path(__file__).resolve()), "--phase", phase,
         str(checkout), str(run), hold], cwd=run, env=env, capture_output=True, text=True, timeout=60,
    )
    if completed.returncode:
        raise RuntimeError(f"{phase} failed ({completed.returncode}):\n{completed.stdout}{completed.stderr}")
    return json.loads(completed.stdout.splitlines()[-1])


def main():
    if sys.argv[1:2] == ["--phase"]:
        phase, checkout, run, hold = sys.argv[2:]
        print(json.dumps(_phase(Path(checkout), Path(run), phase, hold), sort_keys=True))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployed", "evidence", "integrity", "proof", "stock", "scratch", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--project", required=True, help="unheld retained legacy proof slug")
    parser.add_argument("--held-project", required=True, help="retained proof slug with a fabrication hold")
    args = parser.parse_args()
    from .electrical_differential import DEPLOYED, RetainedEvidence

    candidate = Path(__file__).resolve().parents[2]
    deployed = args.deployed.resolve(strict=True)
    if deployed == candidate:
        parser.error("supply a distinct frozen deployed checkout")
    evidence = RetainedEvidence(args.evidence, args.integrity)
    authority = evidence.json(args.proof / "authority.json")
    observed = float(authority["checked"])
    _require(math.isfinite(observed) and observed > 0, "invalid frozen inventory time")
    hold = authority["holds"][args.held_project]
    fixtures = {
        label: evidence.bytes(args.proof / "b" / slug / ".kicraft/state.json")
        for label, slug in (("legacy", args.project), ("held", args.held_project))
    }
    _require(args.project in authority["eligible_for_native_checks"], "project is not an unheld witness")
    with TemporaryDirectory(dir=args.scratch, prefix="rollback-") as temporary:
        run = Path(temporary)
        home = run / "home"
        home.mkdir()
        env = {"HOME": str(home), "PATH": os.defpath, "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1",
               "KICRAFT_LLM_MODE": "offline", "KICRAFT_INVENTORY_AS_OF": str(observed),
               "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
               "GIT_OPTIONAL_LOCKS": "0"}
        git = ["git", "-c", "core.fsmonitor=false", "-C", str(deployed)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=run, env=env, text=True).strip()
        dirty = subprocess.check_output([*git, "status", "--porcelain"],
                                        cwd=run, env=env, text=True).strip()
        _require(head == DEPLOYED and not dirty, "deployed checkout is not the frozen clean revision")
        for filename, key in (("db.sqlite3", "KICRAFT_JLCPARTS_DB"), ("all.json", "KICRAFT_LCSC_RETAIL_CACHE")):
            source = evidence.path(args.stock / filename)
            target = run / filename
            shutil.copy2(source, target)
            env[key] = str(target)
        for label, data in fixtures.items():
            # Historical typed proofs bind the raw goal when no separate
            # brief.txt was recorded. Validate its receipt before copying it.
            brief = json.loads(data)["intent"]["goal"].encode()
            restore_legacy_snapshot(run / label, data, brief)
        prior = _run_phase(deployed, run, "legacy", hold, env)
        upgrade = _run_phase(candidate, run, "upgrade", hold, env)
        rollback = _run_phase(deployed, run, "rollback", hold, env)
        _require(upgrade["state_sha256"] == rollback["upgraded_state_sha256"], "upgrade bytes changed in rollback")
        _require(all(_state_path(run / k).read_bytes() == v for k, v in fixtures.items()),
                 "a retained workspace was changed")
        report = dict(deployed_revision=head, inventory_as_of=observed,
                      retained={label: _sha(data) for label, data in fixtures.items()},
                      unheld_project=args.project, held_project=args.held_project, hold=hold,
                      prior=prior, upgrade=upgrade, rollback=rollback, provider_attempts=0,
                      native_builds=0, deployed_services_started=False)
    with args.report.open("x") as out:
        json.dump(report, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
