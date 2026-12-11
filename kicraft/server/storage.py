"""Run-storage layout + throwaway workspaces (the single layout definition).

Extracted from web.py (refactor roadmap Phase 3). Since Phase 4a
(build-in-place) a project lives AND builds in projects_dir/<uid>/<pid>/ with
its metadata always under `.kicraft/` -- one name, no fallback, no
workspace<->durable duality. What remains of
"workspaces" is KICRAFT_WORK_DIR tempdirs for id-less/admin runs only.

NOTE: persistence (``_persist_project``) still lives in web.py for now because
it is coupled to the accounts store + notifications; it moves here when build
orchestration is extracted.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path

from .config import Settings


def _kicraft_dir(root: Path) -> Path:
    """The run-metadata dir for a project: always ``<root>/.kicraft/`` (state.json,
    fetched parts, check files). One name, no fallback."""
    return root / ".kicraft"


def _state_path(root: Path) -> Path:
    """The committed ``state.json`` for a root: always ``<root>/.kicraft/state.json``."""
    return root / ".kicraft" / "state.json"


def _new_workspace(prefix: str) -> Path:
    """A run workspace under the shared work dir (KICRAFT_WORK_DIR), NOT /tmp:
    the standalone build worker is a separate systemd unit, and PrivateTmp would
    hide a /tmp workspace from it. Also what lets a build survive a web restart."""
    root = Settings.from_env().work_dir
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _gc_workspaces(max_age_days: float = 2.0) -> None:
    """Drop abandoned throwaway tempdirs under KICRAFT_WORK_DIR. Real projects build
    in place under projects_dir (not here), so this only reaps the scratch tempdirs of
    id-less/admin (self-eval) runs. Two days bounds the disk their .experiments trees hold."""
    try:
        root = Settings.from_env().work_dir
        if not root.is_dir():
            return
        cutoff = time.time() - max_age_days * 86400
        for d in root.iterdir():
            try:
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue
    except Exception:  # housekeeping must never block startup
        pass


def _read_project_stem(ws: Path) -> str | None:
    """The project_stem committed by the intent stage (UPPER_SNAKE_CASE)."""
    try:
        data = json.loads(_state_path(ws).read_text(encoding="utf-8"))
        stem = data.get("project_stem")
        if stem:
            return str(stem)
    except (OSError, json.JSONDecodeError):
        pass
    for pro in (ws / "generated").glob("*/*.kicad_pro"):  # fallback once synth ran
        return pro.stem
    return None


_MANAGED_ATTEMPT = re.compile(r"attempt-\d+")


def _generated_scope(
    ws: Path, *, stem: str | None = None, require_legacy_schematic: bool = True,
) -> tuple[Path | None, bool]:
    """Resolve the artifact directory and whether the layout is genuinely legacy.

    A recorded but unusable pointer is not permission to rediscover a board.
    Only unrecorded, direct legacy directories participate in fallback.
    """
    gen = ws / "generated"
    state_path = _state_path(ws)
    if state_path.is_symlink() or state_path.parent.is_symlink():
        return None, False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        state = {}
    except (OSError, ValueError):
        return None, False
    if not isinstance(state, dict):
        return None, False
    artifacts = state.get("artifacts")
    if artifacts is not None and not isinstance(artifacts, dict):
        return None, False
    managed = artifacts is not None and "project_dir" in artifacts
    if gen.is_symlink() or not gen.is_dir():
        return None, not managed

    def has_schematic(project: Path) -> bool:
        return any(p.is_file() and not p.is_symlink() for p in project.glob("*.kicad_sch"))

    if managed:
        recorded = artifacts["project_dir"]
        if not isinstance(recorded, str) or not recorded.strip() or "\x00" in recorded:
            return None, False
        project = Path(recorded)
        if not project.is_absolute():
            project = ws / project
        try:
            parts = project.absolute().relative_to(gen.absolute()).parts
        except ValueError:
            return None, False
        if (".." in parts or not parts or _MANAGED_ATTEMPT.fullmatch(parts[-1])
                or (len(parts) != 1 and (len(parts) != 2 or not _MANAGED_ATTEMPT.fullmatch(parts[0])))):
            return None, False
        current = gen
        for part in parts:
            current /= part
            if current.is_symlink() or not current.is_dir():
                return None, False
        return (current if has_schematic(current) else None), False

    stem = stem or state.get("project_stem")
    candidates = (
        p for p in gen.iterdir()
        if p.is_dir() and not p.is_symlink() and not _MANAGED_ATTEMPT.fullmatch(p.name)
        and (has_schematic(p) or (not require_legacy_schematic and (
            (p / ".experiments").is_dir() or (p / f"{p.name}.kicad_pcb").is_file()
            or any(p.glob("*_erc.rpt"))
        )))
    )
    return min(candidates, key=lambda p: (p.name != stem, p.name), default=None), True


def _discover_generated_dir(ws: Path | None, *, stem: str | None = None) -> Path | None:
    """Select the current generated KiCad project for the UI and build worker."""
    return _generated_scope(ws, stem=stem)[0] if ws is not None else None


def _persisted_generated_dir(dir_path, stem) -> Path | None:
    """The generated KiCad dir (`generated/<STEM>/`) inside a persisted project, by
    stem first then by inspection, so it resolves even for legacy/odd-named runs."""
    if not dir_path:
        return None
    return _discover_generated_dir(Path(dir_path), stem=stem)
