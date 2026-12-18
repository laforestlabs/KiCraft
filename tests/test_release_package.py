"""Release archives contain one hash-bound promoted PCB and fabrication set."""
import fcntl
import hashlib
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from account_fixtures import seed_project
from kicraft.server import web
from kicraft.server.accounts import AccountStore
from kicraft.server.web import _zip_generated


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _release(tmp_path, *, generation=None):
    generated = tmp_path / "generated"
    if generation is not None:
        generated /= f"attempt-{generation}"
    project = generated / "BOARD"
    project.mkdir(parents=True)
    board = project / "BOARD.kicad_pcb"
    board.write_text("promoted copper")
    (project / "BOARD.provenance.json").write_text(json.dumps({"promoted_pcb": str(board)}))
    (project / "BOARD.kicad_pro").write_text("project")
    (project / "BOARD.kicad_sch").write_text("schematic")
    (project / "BOARD_best.kicad_pcb").write_text("intermediate")
    (project / "router.log").write_text("internal")
    fab = project / "fab"
    fab.mkdir()
    (fab / "fabrication_instructions.txt").write_text("2 oz, via-in-pad process")
    (fab / "operating_interfaces.txt").write_text("power separately")
    archive = project / "BOARD_fab_20260101.zip"
    archive.write_text("fab archive")
    receipt = {"board": board.name, "board_sha256": _sha(board),
               "archive": archive.name, "archive_sha256": _sha(archive),
               "files": {p.name: _sha(p) for p in fab.iterdir()}}
    (project / "BOARD_fab_20260101.receipt.json").write_text(json.dumps(receipt))
    for suffix in (".silk.receipt.json", ".escape-cleanup.receipt.json",
                   ".dangling.receipt.json", ".verification.receipt.json"):
        board.with_suffix(suffix).write_text(json.dumps({
            "board_sha256": _sha(board), "ok": True, "fab_acceptable": True,
        }))
    return project, board


def test_release_excludes_intermediate_and_binds_receipts(tmp_path):
    project, board = _release(tmp_path)
    usb = board.with_suffix(".usb-routing.receipt.json")
    usb.write_text(json.dumps({"board_sha256": _sha(board), "ok": True}))
    result = _zip_generated(tmp_path, project, require_board=True)
    with zipfile.ZipFile(result) as archive:
        names = archive.namelist()
        assert "BOARD/BOARD.kicad_pcb" in names
        assert "BOARD/BOARD_best.kicad_pcb" not in names
        assert "BOARD/router.log" not in names
        assert "BOARD/fab/operating_interfaces.txt" in names
        assert "BOARD/BOARD.usb-routing.receipt.json" in names
        manifest = json.loads(archive.read("BOARD/release_manifest.json"))
        assert manifest["board_sha256"] == _sha(board)
    receipt = json.loads((tmp_path / "kicraft_project.receipt.json").read_text())
    assert receipt["board_sha256"] == _sha(board)
    assert receipt["archive_sha256"] == _sha(tmp_path / "kicraft_project.zip")


def test_concurrent_packaging_keeps_previous_download_until_verification(tmp_path, monkeypatch):
    project, _ = _release(tmp_path)
    other_project, _ = _release(tmp_path / "other")
    archive = Path(_zip_generated(tmp_path, project))
    old_download = archive.read_bytes()
    receipt_path = archive.with_suffix(".receipt.json")
    old_receipt = receipt_path.read_bytes()
    (project / "BOARD.kicad_sch").write_text("new schematic")
    verifying = threading.Event()
    publish = threading.Event()
    blocked = threading.Event()
    zip_open, flock = zipfile.ZipFile.open, fcntl.flock

    def pause_verification(zf, name, mode="r", *args, **kwargs):
        if mode == "r" and name == "BOARD/BOARD.kicad_sch" and not verifying.is_set():
            verifying.set()
            assert publish.wait(5), "writer did not resume"
        return zip_open(zf, name, mode, *args, **kwargs)

    def observe_contention(fd, operation):
        try:
            flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            blocked.set()
            flock(fd, operation)

    monkeypatch.setattr(zipfile.ZipFile, "open", pause_verification)
    monkeypatch.setattr(fcntl, "flock", observe_contention)
    with archive.open("rb") as in_flight, ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(_zip_generated, tmp_path, project)
        try:
            assert verifying.wait(5), "first writer did not reach verification"
            second = pool.submit(_zip_generated, tmp_path, project)
            assert blocked.wait(5), "another writer entered the same project's packaging"
            independent = pool.submit(_zip_generated, tmp_path / "other", other_project)
            with zipfile.ZipFile(independent.result(timeout=5)) as zf:
                assert zf.read("BOARD/BOARD.kicad_sch") == b"schematic"
            assert archive.read_bytes() == old_download
            assert receipt_path.read_bytes() == old_receipt
        finally:
            publish.set()
        assert first.result(timeout=5) == second.result(timeout=5) == str(archive)
        assert in_flight.read() == old_download
    with zipfile.ZipFile(archive) as zf:
        assert zf.read("BOARD/BOARD.kicad_sch") == b"new schematic"
    assert json.loads(receipt_path.read_text())["archive_sha256"] == _sha(archive)


@pytest.mark.parametrize("previous_release", [False, True])
def test_invalid_staged_release_does_not_replace_download(tmp_path, monkeypatch, previous_release):
    project, _ = _release(tmp_path)
    archive = tmp_path / "kicraft_project.zip"
    receipt = archive.with_suffix(".receipt.json")
    if previous_release:
        _zip_generated(tmp_path, project)
        previous = (archive.read_bytes(), receipt.read_bytes())
    schematic = project / "BOARD.kicad_sch"
    zip_write = zipfile.ZipFile.write

    def change_source(zf, filename, *args, **kwargs):
        if filename == schematic:
            schematic.write_text("changed after manifest")
        return zip_write(zf, filename, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(zipfile.ZipFile, "write", change_source)
        with pytest.raises(ValueError, match=r"Release file changed during packaging: BOARD\.kicad_sch"):
            _zip_generated(tmp_path, project)
    if previous_release:
        assert (archive.read_bytes(), receipt.read_bytes()) == previous
    else:
        assert not archive.exists()
        assert not receipt.exists()
    with zipfile.ZipFile(_zip_generated(tmp_path, project)) as zf:
        assert zf.read("BOARD/BOARD.kicad_sch") == b"changed after manifest"


@pytest.mark.parametrize("boardless", ["absent", "symlink", "directory"])
def test_required_board_preserves_previous_release(tmp_path, boardless):
    project, board = _release(tmp_path)
    result = _zip_generated(tmp_path, project, require_board=True)
    archive = Path(result)
    receipt = archive.with_suffix(".receipt.json")
    previous = (archive.read_bytes(), receipt.read_bytes())
    board.unlink()
    if boardless == "symlink":
        board.symlink_to(project / "BOARD_best.kicad_pcb")
    elif boardless == "directory":
        board.mkdir()

    assert _zip_generated(tmp_path, project, require_board=True) is None
    assert (archive.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("failed_replace", ["zip", "receipt.json"])
def test_publish_failure_keeps_previous_release_pair(tmp_path, monkeypatch, failed_replace):
    project, _ = _release(tmp_path)
    archive = Path(_zip_generated(tmp_path, project, require_board=True))
    receipt = archive.with_suffix(".receipt.json")
    previous = (archive.read_bytes(), receipt.read_bytes())
    (project / "BOARD.kicad_sch").write_text("changed schematic")
    replace = Path.replace

    def fail_publication(source, target):
        if target == archive.with_suffix(f".{failed_replace}"):
            raise PermissionError("injected publication failure")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_publication)
    with pytest.raises(PermissionError, match="publication failure"):
        _zip_generated(tmp_path, project, require_board=True)
    assert (archive.read_bytes(), receipt.read_bytes()) == previous


@pytest.fixture
def orphan(tmp_path, monkeypatch):
    store = AccountStore(tmp_path / "accounts.db", tmp_path / "projects")
    user = store.create_user("orphan@example.com", "hunter2hunter2")
    pid = seed_project(store, user.id, "build after a restart")
    root = store.projects_dir / str(user.id) / str(pid)
    monkeypatch.setattr(web, "_STORE", store)
    monkeypatch.setattr(web.notify, "notify_run_event", lambda *args, **kwargs: None)
    return store, user.id, pid, root


def _attest_release(root, project, board, generation):
    run_id = f"native-{generation}"
    fab_archive = next(project.glob("*_fab_*.zip"))
    (project / "BOARD.provenance.json").write_text(json.dumps({
        "promoted_pcb": str(board), "fresh": True, "source_kind": "routed",
        "run_id": run_id, "run_started_at": float(generation),
    }))
    board.with_suffix(".verification.receipt.json").write_text(json.dumps({
        "board_sha256": _sha(board), "physical_ok": True, "fab_acceptable": True,
        "attempt_generation": generation, "run_id": run_id, "run_started_at": float(generation),
        "fab_archive": fab_archive.name, "fab_archive_sha256": _sha(fab_archive),
    }))
    metadata = root / ".kicraft"
    metadata.mkdir(exist_ok=True)
    (metadata / "state.json").write_text(json.dumps({
        "project_stem": "BOARD",
        "artifacts": {
            "project_dir": str(project), "status": "ok", "routed_pcb": str(board),
            "fab_zip": str(fab_archive),
        },
        "stage_status": {stage: {"ok": True} for stage in web.DESIGN_STAGES},
    }))


def _finalize_job(store, user_id, pid, workspace, generation, rc, *, kind="build"):
    job_id = store.enqueue_build(workspace=str(workspace), project_id=pid, user_id=user_id,
                                 attempt_generation=generation, kind=kind)
    assert store.claim_build(job_id, "test-worker")
    assert store.finish_build(job_id, rc=rc)
    job = store.get_build_job(job_id)
    web._finalize_orphan(job)
    return job


@pytest.mark.parametrize("output", ["boardless", "invalid_receipt", "missing_workspace", "valid"])
def test_restart_only_publishes_a_current_valid_board(orphan, output):
    store, uid, pid, root = orphan
    prior, _ = _release(root, generation=0)
    archive = Path(_zip_generated(root, prior, require_board=True))
    receipt = archive.with_suffix(".receipt.json")
    previous = (archive.read_bytes(), receipt.read_bytes())
    store.finish_project(pid, "ok", stem="BOARD", dir_path=str(root), zip_path=str(archive))
    generation = store.begin_project_attempt(pid)
    run = {"project_id": pid, "user_id": uid, "run_id": "orphaned-attempt"}
    web._record_progress_event(run, {"kind": "run_started", "mode": "build"})
    web._close_journal(run)

    project, board = _release(root, generation=generation)
    (project / "BOARD.kicad_sch").write_text("current schematic")
    _attest_release(root, project, board, generation)
    if output == "boardless":
        board.unlink()
    elif output == "invalid_receipt":
        board.with_suffix(".verification.receipt.json").write_text("{}")
    workspace = root / "missing" if output == "missing_workspace" else root

    job = _finalize_job(store, uid, pid, workspace, generation, 0)

    p = store.get_project(pid)
    assert p.attempt_generation == generation
    assert p.project_stem == "BOARD"
    attempt = web._durable_attempt_outcome(root)
    assert attempt["run_id"] == run["run_id"]
    pres = web._project_presentation(p, job=job)
    if output == "valid":
        assert p.status == "ok"
        assert pres["zip_path"] == str(archive)
        with zipfile.ZipFile(archive) as zf:
            assert zf.read("BOARD/BOARD.kicad_sch") == b"current schematic"
    else:
        assert p.status == "failed"
        assert p.zip_path is None
        assert (archive.read_bytes(), receipt.read_bytes()) == previous
        assert pres["download_ready"] is False
        assert pres["stage"] == "fab"
        assert "verifiable board package" in pres["detail"]


@pytest.mark.parametrize("fresh", [False, True])
def test_manual_release_requires_current_native_evidence(orphan, fresh):
    store, uid, pid, root = orphan
    project, board = _release(root, generation=0)
    _attest_release(root, project, board, 0)
    archive = Path(_zip_generated(root, project, require_board=True, generation=0))
    old = archive.read_bytes()
    store.finish_project(pid, "ok", stem="BOARD", dir_path=str(root), zip_path=str(archive))

    generation = store.begin_project_attempt(pid)
    if fresh:
        # The manual run can yield identical copper in the same synthesis directory.
        _attest_release(root, project, board, generation)
    job = _finalize_job(store, uid, pid, root, generation, 0, kind="manual_route")
    p = store.get_project(pid)
    pres = web._project_presentation(p, job=job)
    assert p.status == ("ok" if fresh else "failed")
    assert pres["download_ready"] is fresh
    assert (web._current_release_zip(root, generation - 1) is None) is fresh
    if fresh:
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("BOARD/release_manifest.json"))
        assert manifest["attempt_generation"] == generation
        assert manifest["kind"] == "manual_route"
        assert manifest["board_sha256"] == _sha(board)
    else:
        assert archive.read_bytes() == old


@pytest.mark.parametrize("change", ["archive", "plan", "schematic"])
def test_release_rejects_evidence_changed_since_native_success(orphan, change):
    from kicraft.server.electrical_session import digest

    _, _, _, root = orphan
    project, board = _release(root, generation=0)
    _attest_release(root, project, board, 0)
    state_path = root / ".kicraft/state.json"
    state = json.loads(state_path.read_text())
    plan = {"schema_version": 2, "graph": "accepted graph"}
    state["electrical_plan"] = plan
    state_path.write_text(json.dumps(state))
    verification_path = board.with_suffix(".verification.receipt.json")
    proof = json.loads(verification_path.read_text())
    proof["electrical_plan_sha256"] = digest(plan)
    verification_path.write_text(json.dumps(proof))
    schematic = project / "BOARD.kicad_sch"
    native_manifest = project / ".kicraft/synthesis-generated.json"
    native_manifest.parent.mkdir()
    native_manifest.write_text(json.dumps({
        "version": 1, "status": "complete", "electrical_plan_sha256": digest(plan),
        "files": {schematic.name: _sha(schematic)},
    }))
    published = Path(_zip_generated(root, project, require_board=True, generation=0))
    previous = published.read_bytes()
    if change == "archive":
        fab_archive = project / proof["fab_archive"]
        fab_archive.write_bytes(b"replacement archive from another run")
        fab_receipt = fab_archive.with_suffix(".receipt.json")
        receipt = json.loads(fab_receipt.read_text())
        receipt["archive_sha256"] = _sha(fab_archive)
        fab_receipt.write_text(json.dumps(receipt))
    elif change == "plan":
        plan["graph"] = "a newly accepted graph"
        state_path.write_text(json.dumps(state))
    else:
        schematic.write_text("changed source")

    with pytest.raises(ValueError, match="verification does not belong|emitted schematic no longer matches"):
        _zip_generated(root, project, require_board=True, generation=0)
    assert published.read_bytes() == previous


@pytest.mark.parametrize("swap_before_open", [False, True])
def test_download_never_follows_a_replaced_archive(orphan, monkeypatch, swap_before_open):
    import asyncio
    from types import SimpleNamespace

    store, uid, pid, root = orphan
    project, board = _release(root, generation=0)
    _attest_release(root, project, board, 0)
    _finalize_job(store, uid, pid, root, 0, 0)
    archive = root / "kicraft_project.zip"
    original = archive.read_bytes()
    replacement = root / "replacement.zip"
    replacement.write_bytes(b"unverified replacement")
    monkeypatch.setattr(web, "_current_user", lambda: SimpleNamespace(
        id=uid, accepted_terms_version=web.LEGAL_VERSION,
    ))
    if swap_before_open:
        actual_presentation = web._project_presentation

        def swap(*args, **kwargs):
            result = actual_presentation(*args, **kwargs)
            assert result["download_ready"]
            replacement.replace(archive)
            return result

        monkeypatch.setattr(web, "_project_presentation", swap)
    response = web.download_project_fab(pid, 0)
    assert response.status_code == (404 if swap_before_open else 200)
    if not swap_before_open:
        replacement.replace(archive)

        async def read_response():
            return b"".join([chunk async for chunk in response.body_iterator])

        assert asyncio.run(read_response()) == original


@pytest.mark.parametrize("evidence_generation, evidence_rc", [(0, 7), (1, 7), (0, 3)])
def test_restart_adopts_only_current_native_refusal(orphan, evidence_generation, evidence_rc):
    store, uid, pid, root = orphan
    metadata = root / ".kicraft"
    metadata.mkdir(parents=True)
    message = "The accepted wiring needs revalidation."
    (metadata / "build_gate.json").write_text(json.dumps({
        "attempt_generation": evidence_generation, "rc": evidence_rc,
        "stage": "wiring", "failure_kind": "electrical_inconclusive", "message": message,
    }))

    job = _finalize_job(store, uid, pid, root, 0, 7)

    p = store.get_project(pid)
    assert p.status == "failed"
    assert p.zip_path is None
    pres = web._project_presentation(p, job=job)
    if (evidence_generation, evidence_rc) == (0, 7):
        assert pres["stage"] == "wiring"
        assert pres["detail"] == message
        assert pres["block_blind_retry"] is True
    else:
        assert "revalidation" not in pres["detail"]
        assert pres["block_blind_retry"] is False


def test_release_rejects_stale_fab_board(tmp_path):
    project, board = _release(tmp_path)
    board.write_text("changed copper")
    with pytest.raises(ValueError, match="does not match promoted PCB"):
        _zip_generated(tmp_path, project)


def test_release_rejects_stale_usb_receipt(tmp_path):
    project, board = _release(tmp_path)
    board.with_suffix(".usb-routing.receipt.json").write_text(
        json.dumps({"board_sha256": "obsolete"}))
    with pytest.raises(ValueError, match="USB physical receipt"):
        _zip_generated(tmp_path, project)


def test_release_rejects_unplaced_required_silk(tmp_path):
    project, board = _release(tmp_path)
    board.with_suffix(".silk.receipt.json").write_text(json.dumps({
        "board_sha256": _sha(board), "ok": False,
        "errors": ["J1 required power label could not be placed"],
    }))
    with pytest.raises(ValueError, match="Silkscreen receipt records an incomplete delivery"):
        _zip_generated(tmp_path, project)


def test_release_requires_operating_sheet_in_fabrication_receipt(tmp_path):
    project, _ = _release(tmp_path)
    receipt_path = project / "BOARD_fab_20260101.receipt.json"
    receipt = json.loads(receipt_path.read_text())
    del receipt["files"]["operating_interfaces.txt"]
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="hash-bound operating/interface sheet"):
        _zip_generated(tmp_path, project)


@pytest.mark.parametrize("suffix", [
    ".silk.receipt.json", ".escape-cleanup.receipt.json",
    ".dangling.receipt.json", ".verification.receipt.json",
])
def test_release_rejects_missing_physical_delivery_proof(tmp_path, suffix):
    project, board = _release(tmp_path)
    board.with_suffix(suffix).unlink()
    with pytest.raises(ValueError, match="receipt is required for release"):
        _zip_generated(tmp_path, project)


@pytest.mark.parametrize("record", [{"ok": True, "fab_acceptable": False}, {}])
def test_release_rejects_failed_or_unknown_fabrication_verdict(tmp_path, record):
    project, board = _release(tmp_path)
    board.with_suffix(".verification.receipt.json").write_text(json.dumps({
        "board_sha256": _sha(board), **record,
    }))
    with pytest.raises(ValueError, match="Verification receipt records an incomplete delivery"):
        _zip_generated(tmp_path, project)


def _history_release(project, board):
    from kicraft.layout_history import atomic_json, start_capture
    from kicraft.layout_history_export import finalize_capture
    root = start_capture(project, run_id="release")
    root.scene([], phase="delivered", geometry_source="native_board")
    root.end("complete")
    atomic_json(Path(root.descriptor.directory) / "final-board.json", {
        "source_scene": {"scope_id": root.scope_id}, "final_board_path": board.name,
        "final_board_sha256": _sha(board),
    })
    return finalize_capture(project, root.descriptor.capture_id, build_rc=0)


def test_release_binds_only_current_finalized_history(tmp_path):
    project, board = _release(tmp_path)
    manifest_path = _history_release(project, board)
    history = json.loads(manifest_path.read_text())
    result = _zip_generated(tmp_path, project)
    with zipfile.ZipFile(result) as archive:
        release = json.loads(archive.read("BOARD/release_manifest.json"))
        html = "BOARD/" + history["html_path"]
        assert html in archive.namelist()
        assert release["files"][history["html_path"]] == hashlib.sha256(archive.read(html)).hexdigest()
        assert not any(name.endswith(".jsonl.gz") for name in archive.namelist())


def test_release_omits_hash_mismatched_history_without_failing_fab(tmp_path):
    project, board = _release(tmp_path)
    manifest_path = _history_release(project, board)
    (manifest_path.parent / "timelapse.html").write_text("changed")
    result = _zip_generated(tmp_path, project)
    with zipfile.ZipFile(result) as archive:
        assert not any("/layout-history/" in name for name in archive.namelist())
