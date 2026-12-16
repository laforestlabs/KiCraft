"""Historical project rows for tests that do not exercise design admission.

Keep this outside the shipped package: production callers must use the atomic
``AccountStore.create_project`` verification/quota admission API.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from kicraft.server.accounts import AccountStore


def seed_project(
    store: AccountStore,
    user_id: int,
    brief: str,
    *,
    is_public: bool | None = None,
    auto_default_questions: bool = True,
) -> int:
    owner = store.get_user(user_id)
    if owner is None:
        raise ValueError("historical project fixture requires an existing owner")
    if is_public is None:
        is_public = owner.tier not in ("pro", "max")
    with store._conn() as conn:
        return store._insert_project(conn, user_id, brief, is_public, auto_default_questions)


def seed_legacy_release(root: Path, project: Path) -> str:
    """Exercise the real release packager with a pre-generation worker's evidence."""
    from kicraft.server.web import _zip_generated

    stem = project.name
    board = project / f"{stem}.kicad_pcb"
    (project / f"{stem}.kicad_pro").write_text("{}")
    (project / f"{stem}.provenance.json").write_text(json.dumps({"promoted_pcb": str(board)}))
    digest = hashlib.sha256(board.read_bytes()).hexdigest()
    for suffix in (".silk", ".escape-cleanup", ".dangling", ".verification"):
        board.with_suffix(f"{suffix}.receipt.json").write_text(json.dumps({
            "ok": True, "fab_acceptable": True, "board_sha256": digest,
        }))
    fab = project / "fab"
    fab.mkdir(exist_ok=True)
    operating = b"Fixture operating instructions"
    (fab / "operating_interfaces.txt").write_bytes(operating)
    archive = project / f"{stem}_fab_20260101.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("operating_interfaces.txt", operating)
    archive.with_suffix(".receipt.json").write_text(json.dumps({
        "board": board.name, "board_sha256": digest, "archive": archive.name,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": {"operating_interfaces.txt": hashlib.sha256(operating).hexdigest()},
    }))
    return _zip_generated(root, project, require_board=True)
