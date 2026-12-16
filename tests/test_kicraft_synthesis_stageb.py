"""Stage-B end-to-end regression: the BMP280 reader must synthesize ERC-clean.

This is the canonical Stage-B fixture (``bom.connections`` populated), so it
exercises the comb-stub router, sheet placement, and root inter-sheet wiring —
the code paths the ``llups_like_state`` Stage-A fixture in
``test_kicraft_synthesis.py`` never touches. It guards against the three
synthesis regressions found in the manual BMP280 test:

- RC1: pin coordinates snapped off their half-grid positions -> dangling wires;
- RC2: placement collisions -> two pins share one node (a short);
- RC3: the root sheet never wiring its inter-sheet pins.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from kicraft.design.models import ConversationState
from kicraft.design.synthesize import SynthesisInputError, run, verify_emitted_projection
from kicraft.server.electrical_session import _layout_digest, digest, graph_digest

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "bmp280_reader_state.json"

# `multiple_net_names` ("both X and Y are attached to the same items") is
# the reliable signal that two distinct nets were shorted onto one node.
# It is an ERC *warning*, so an errors-only check would miss a placement or
# routing collision -- assert on it explicitly to cover RC2. (We do NOT key
# on `pin_to_pin`: here it only flags vendored symbols whose power pins are
# typed "unspecified" touching a power symbol -- a symbol-quality nit, not a
# short.)
_SHORT_TYPES = {"multiple_net_names"}


@pytest.fixture
def bmp280_state() -> ConversationState:
    if not _FIXTURE.is_file():
        pytest.skip(f"fixture missing: {_FIXTURE}")
    return ConversationState.model_validate_json(_FIXTURE.read_text())


@pytest.mark.skipif(
    shutil.which("kicad-cli") is None, reason="kicad-cli not installed"
)
def test_bmp280_stageb_synthesizes_erc_clean(tmp_path, bmp280_state) -> None:
    """state.json -> synthesize -> KiCad ERC: zero errors and no shorts.

    ``run`` raises ``SynthesisValidationError`` if any check (incl. §9.12 ERC)
    fails, so reaching the assertions already means ERC errors == 0.
    """
    _artifacts, results = run(bmp280_state, tmp_path)

    erc = next((r for r in results if r.name.startswith("9.12")), None)
    assert erc is not None and erc.ok, (
        f"ERC check failed: {erc.message if erc else 'no ERC result'}"
    )

    report_path = tmp_path / f"{bmp280_state.project_stem}_erc.rpt"
    report = json.loads(report_path.read_text())
    shorts = [
        f"{s.get('path', '?')}: {v['type']} - {v.get('description', '')}"
        for s in report.get("sheets", [])
        for v in s.get("violations", [])
        if v.get("type") in _SHORT_TYPES
    ]
    assert not shorts, "unintended net shorts (placement collision?):\n" + "\n".join(
        shorts
    )


def _bind_plan(state):
    state.electrical_plan = {
        "schema_version": 2, "architecture": digest(state.architecture.model_dump()),
        "graph": graph_digest(state.bom.model_dump()), "layout": _layout_digest(state.bom),
    }


def test_synthesis_rejects_detached_plan_before_writing(tmp_path, bmp280_state):
    _bind_plan(bmp280_state)
    bmp280_state.bom.parts[0].value += " changed"
    output = tmp_path / "output"

    with pytest.raises(SynthesisInputError, match="Accepted electrical plan does not match"):
        run(bmp280_state, output)

    assert not output.exists()


@pytest.mark.skipif(shutil.which("kicad-cli") is None, reason="kicad-cli not installed")
def test_bound_synthesis_preserves_plan_when_partitioning_sheet_files(tmp_path, bmp280_state):
    # A hierarchy rewrite is valid for the emitted project but cannot rewrite
    # accepted stage data or detach the sidecar from its source authority.
    bmp280_state.architecture.sheets[0].stem = bmp280_state.project_stem
    _bind_plan(bmp280_state)
    accepted = bmp280_state.model_copy(deep=True)

    artifacts, results = run(bmp280_state, tmp_path)

    assert bmp280_state == accepted
    assert artifacts.root_sch not in artifacts.leaf_schs
    assert next(r for r in results if r.name.startswith("9.13")).ok
    physical = json.loads(artifacts.autoplacer_json.read_text())
    plan_sha256 = digest(accepted.electrical_plan)
    assert physical["electrical_plan_sha256"] == plan_sha256
    verify_emitted_projection(tmp_path, bmp280_state.project_stem, plan_sha256)
    artifacts.leaf_schs[0].write_text("(kicad_sch)")
    with pytest.raises(SynthesisInputError, match="emitted schematic no longer matches"):
        verify_emitted_projection(tmp_path, bmp280_state.project_stem, plan_sha256)
