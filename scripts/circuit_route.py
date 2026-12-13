"""Route one synthetic BLOCK and promote only a natively validated board."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from kicraft.cli.artifact_paths import ENV_RUN_ID, METADATA_JSON, artifact_root


_BIN = Path(__file__).resolve().parents[1] / ".venv" / "bin"
_SOLVE_START = "===SOLVE_SUBCIRCUITS_JSON_START===\n"
_SOLVE_END = "===SOLVE_SUBCIRCUITS_JSON_END===\n"


def _preflight(config: Path) -> None:
    from kicraft.autoplacer.config import DEFAULT_CONFIG, load_project_config
    from kicraft.autoplacer.kicad_routing_tools import (
        KicadRoutingToolsUnavailableError,
        _require_krt_strict_coupled,
        _usb_bounded_launches_enabled,
        preflight_kicad_routing_tools,
    )
    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE

    cfg = {**DEFAULT_CONFIG, **load_project_config(str(config))}
    try:
        runtime = preflight_kicad_routing_tools(cfg)
        if cfg.get("usb_routing_contracts"):
            _require_krt_strict_coupled(
                runtime, float(cfg["kicad_routing_tools_timeout_s"]),
                bounded_launches=_usb_bounded_launches_enabled(cfg),
                front_only=cfg.get("usb_stack_profile") == USB_FOUR_LAYER_PROFILE,
            )
    except KicadRoutingToolsUnavailableError as exc:
        raise ValueError(f"Routing tool preflight failed: {exc}") from exc


def _run(directory: Path, env: dict[str, str], name: str, *args: str | Path) -> Path:
    log, errors = (directory / f"{name}.{stream}.log" for stream in ("stdout", "stderr"))
    with log.open("wb") as stdout, errors.open("wb") as stderr:
        result = subprocess.run([_BIN / name, *args], cwd=directory, env=env,
                                stdout=stdout, stderr=stderr, check=False)
    if result.returncode:
        messages = []
        for path in (errors, log):
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 4096))
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
                messages.extend(line for line in lines if "Adding duplicate image handler" not in line)
        diagnostic = "\n".join(messages)
        raise ValueError(f"{name} exited {result.returncode}: {diagnostic} (logs: {log}, {errors})")
    return log


def _object(text: str, source: Path) -> dict:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {source}")
    return data


def _solve_result(log: Path) -> dict:
    with log.open(encoding="utf-8", errors="replace") as stream:
        if any(line == _SOLVE_START for line in stream):
            payload = []
            for line in stream:
                if line == _SOLVE_START:
                    break
                if line == _SOLVE_END:
                    if not any(line in (_SOLVE_START, _SOLVE_END) for line in stream):
                        return _object("".join(payload), log)
                    break
                payload.append(line)
    raise ValueError(f"Expected one delimited solver JSON result in {log}")


def _artifact_file(directory: Path, paths: object, name: str) -> Path:
    raw = paths.get(name) if isinstance(paths, dict) else None
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Missing {name} in artifact metadata")
    path = (directory / raw).resolve()
    if not path.is_relative_to(artifact_root(directory)) or not path.is_file():
        raise ValueError(f"{name} is not a file in this attempt's artifacts: {path}")
    return path


def _leaf_candidate(directory: Path, log: Path) -> tuple[Path, dict]:
    summary = _solve_result(log)
    try:
        (result,) = summary["results"]
        solved = result["solved"]
        metadata = result["artifact_metadata"]
        paths = metadata["artifact_paths"]
        if (summary["leaf_subcircuits"] != 1 or solved["sheet_name"] != "BLOCK"
                or metadata["sheet_name"] != "BLOCK"):
            raise ValueError("Expected exactly one solved BLOCK")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid BLOCK solve result ({log}): {exc}") from exc
    try:
        layout_path = _artifact_file(directory, paths, "solved_layout_json")
        board = _artifact_file(directory, paths, "mini_pcb")
    except ValueError as exc:
        failure = solved.get("failure_summary")
        raise ValueError(f"BLOCK has no complete leaf candidate: {exc}; failure={failure} ({log})") from exc
    layout = _object(layout_path.read_text(encoding="utf-8"), layout_path)
    try:
        verdict = layout["validation"]["leaf_acceptance_result"]
        if type(verdict["accepted"]) is not bool:
            raise ValueError("leaf acceptance verdict must be boolean")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid BLOCK acceptance result ({layout_path}): {exc}") from exc
    return board, verdict


def _compose_candidate(directory: Path, env: dict[str, str], pcb: Path, config: Path, seed: int) -> Path:
    snapshot = directory / "result.json"
    _run(directory, env, "compose-subcircuits", "--project", directory, "--parent", "/",
         "--only", "BLOCK", "--pcb", pcb, "--config", config, "--route", "--seed", str(seed),
         "--output", snapshot)
    result = _object(snapshot.read_text(encoding="utf-8"), snapshot)
    try:
        verdict = result["state"]["routed_validation"]
        accepted = verdict["accepted"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Compose result has no routed validation ({snapshot})") from exc
    if accepted is not True:
        raise ValueError(f"Compose did not accept routed BLOCK: {verdict.get('rejection_reasons', verdict)}")

    parents = []
    for path in artifact_root(directory).glob(f"*/{METADATA_JSON}"):
        metadata = _object(path.read_text(encoding="utf-8"), path)
        if metadata.get("parent_composition") is True and metadata.get("run_id") == env[ENV_RUN_ID]:
            parents.append(metadata)
    if len(parents) != 1 or parents[0].get("child_count") != 1:
        raise ValueError("Compose did not produce exactly one fresh single-child routed parent")
    return _artifact_file(directory, parents[0].get("artifact_paths", {}), "parent_routed_board")


def _finish_parent(source: Path, candidate: Path, pcb: Path, receipt_path: Path) -> None:
    from kicraft.autoplacer.brain.escape_cleanup import (
        cleanup_signal_escapes,
        finish_boundary_escape_landings,
    )
    from kicraft.autoplacer.kicad_routing_tools import _propagate_sibling_project_rules

    shutil.copyfile(source, candidate)
    _propagate_sibling_project_rules(str(pcb), str(candidate))
    ownership = source.with_name(f"{source.name}.escape_ownership.json")
    receipt = cleanup_signal_escapes(candidate, ownership, receipt_path)
    if receipt.get("accepted") is not True:
        reason = receipt.get("reason", receipt.get("retained"))
        raise ValueError(f"Parent signal escape cleanup rejected: {reason} (see {receipt_path})")
    landings = finish_boundary_escape_landings(candidate, ownership, receipt)
    if landings and landings.get("accepted") is not True:
        raise ValueError(f"Parent boundary escape landing rejected: {landings}")


def _promote(candidate: Path, pcb: Path, validate: Callable[[Path], dict]) -> dict:
    seed = candidate.parent / "seed.kicad_pcb"
    pcb.replace(seed)
    accepted = False
    try:
        candidate.replace(pcb)
        facts = validate(pcb.parent)
        accepted = True
        return facts
    finally:
        if not accepted:
            seed.replace(pcb)


def route(directory: Path, seed: int, rounds: int, validate: Callable[[Path], dict]) -> dict:
    """Run one solve/compose attempt in an isolated reference workspace.

    ``validate`` must raise ValueError for an unacceptable board. Only a board
    that passes it replaces the seed; solver artifacts and logs are retained
    in the attempt workspace, not the release bundle.
    """
    directory = directory.resolve()
    pcb = directory / "reference.kicad_pcb"
    config = directory / "reference_autoplacer.json"
    env = dict(os.environ, **{ENV_RUN_ID: uuid4().hex})
    try:
        _preflight(config)
        log = _run(directory, env, "solve-subcircuits", directory / "reference.kicad_sch",
                   "--pcb", pcb, "--config", config, "--only", "BLOCK", "--route", "--workers", "1",
                   "--rounds", str(rounds), "--seed", str(seed), "--json")
        leaf, verdict = _leaf_candidate(directory, log)
        with tempfile.TemporaryDirectory(dir=directory, prefix=".route-candidate-") as stage:
            candidate = Path(stage) / pcb.name
            if verdict["accepted"]:
                try:
                    shutil.copyfile(leaf, candidate)
                    return _promote(candidate, pcb, validate)
                except ValueError as exc:
                    leaf_failure = f"standalone leaf validation failed: {exc}"
            else:
                leaf_failure = f"leaf routing rejected: {verdict.get('rejection_reasons', verdict)}"

            try:
                parent = _compose_candidate(directory, env, pcb, config, seed)
                _finish_parent(parent, candidate, pcb, directory / "compose-cleanup.json")
                return _promote(candidate, pcb, validate)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{leaf_failure}; composed BLOCK failed: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not route BLOCK: {exc}") from exc
