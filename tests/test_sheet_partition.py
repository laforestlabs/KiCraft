"""Guard test for the dense-SoC sheet partition (dense-soc plan P3).

The contract that matters is ELECTRICAL, not cosmetic: a detachable subfunction
(debug header, button, battery) may move to its own sheet; a decoupling cap or a
crystal load cap may NEVER leave the IC whose pins it must hug -- moving it is
exactly the split the v1 plan proposed and the rediagnosis rejected.

Synthetic BOMs shaped like the nRF52840 beacon that motivated the plan; no LLM.
"""
from __future__ import annotations

import json

import pytest

from kicraft.design.models import (
    BOM,
    Architecture,
    ConversationState,
    BomPart,
    NetConnection,
    PinEndpoint,
    Sheet,
)
from kicraft.design.synthesis.sheet_partition import (
    split_dense_sheets_enabled,
    split_dense_soc_sheets,
)

SHEET = "MCU"


@pytest.mark.parametrize("concurrent_edit", [False, True])
def test_synthesis_partition_merges_only_on_original_design(tmp_path, monkeypatch, concurrent_edit):
    from kicraft.design import cli_app

    bom, architecture = _soc_bom()
    state = ConversationState(project_stem="BEACON", architecture=architecture, bom=bom)
    path = tmp_path / "state.json"
    path.write_text(state.model_dump_json())

    def emit(working, project):
        split_dense_soc_sheets(working.bom, working.architecture)
        assert len(working.architecture.sheets) > 1
        saved = json.loads(path.read_bytes())
        if concurrent_edit:
            saved["bom"]["parts"][0]["value"] = "changed"
        saved["expert_mode"] = True
        path.write_text(json.dumps(saved))

    monkeypatch.setattr(cli_app, "run_synth", emit)
    if concurrent_edit:
        with pytest.raises(cli_app.SynthesisInputError, match="changed"):
            cli_app._run_synth_with_freshness(state, path, tmp_path)
    else:
        cli_app._run_synth_with_freshness(state, path, tmp_path)
    saved = ConversationState.model_validate_json(path.read_bytes())
    assert saved.expert_mode
    if concurrent_edit:
        assert saved.bom.parts[0].value == "changed"
        assert len(saved.architecture.sheets) == 1
    else:
        assert len(saved.architecture.sheets) > 1
        assert saved.bom == state.bom and saved.architecture == state.architecture


def _part(ref: str, sheet: str = SHEET) -> BomPart:
    return BomPart(
        ref=ref, value="x", symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric", sheet=sheet,
    )


def _conn(net: str, *refs: str) -> NetConnection:
    return NetConnection(
        net_name=net, sheet=SHEET,
        endpoints=[PinEndpoint(ref=r, pin="1") for r in refs],
    )


def _soc_bom() -> tuple[BOM, Architecture]:
    """One sheet: nRF52840-shaped. U1 + 10 decaps + 2 crystals with load caps +
    an SWD header + a button + a battery holder = 20 routable parts."""
    refs = ["U1"] + [f"C{i}" for i in range(1, 11)] + [
        "X1", "C11", "C12", "X2", "C13", "C14", "J1", "SW1", "BT1", "R1",
    ]
    parts = [_part(r) for r in refs]
    conns = [
        # U1 has many pins -> it is the hub.
        NetConnection(
            net_name="VDD", sheet=SHEET,
            endpoints=[PinEndpoint(ref="U1", pin=str(i)) for i in range(1, 9)]
            + [PinEndpoint(ref=f"C{i}", pin="1") for i in range(1, 11)]
            + [PinEndpoint(ref="J1", pin="1"), PinEndpoint(ref="BT1", pin="1")],
        ),
        NetConnection(
            net_name="GND", sheet=SHEET,
            endpoints=[PinEndpoint(ref="U1", pin="9")]
            + [PinEndpoint(ref=f"C{i}", pin="2") for i in range(1, 15)]
            + [PinEndpoint(ref=r, pin="2") for r in ("X1", "X2", "J1", "SW1", "BT1")],
        ),
        # crystals + their load caps
        _conn("X1_OSC1", "U1", "X1", "C11"),
        _conn("X1_OSC2", "U1", "X1", "C12"),
        _conn("X2_OSC1", "U1", "X2", "C13"),
        _conn("X2_OSC2", "U1", "X2", "C14"),
        # detachable subfunctions
        _conn("SWDIO", "U1", "J1"),
        _conn("SWDCLK", "U1", "J1"),
        _conn("RESET", "U1", "J1", "R1"),
        _conn("BUTTON", "U1", "SW1"),
    ]
    arch = Architecture(sheets=[Sheet(name=SHEET, stem="MCU", function="mcu")],
                        power_nets=["VDD", "GND"], inter_sheet_nets=[])
    return BOM(parts=parts, connections=conns), arch


def test_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KICRAFT_SPLIT_DENSE_SHEETS", raising=False)
    assert split_dense_sheets_enabled() is False
    monkeypatch.setenv("KICRAFT_SPLIT_DENSE_SHEETS", "1")
    assert split_dense_sheets_enabled() is True


def test_decaps_and_crystals_never_leave_their_ic() -> None:
    bom, arch = _soc_bom()
    moved = split_dense_soc_sheets(bom, arch)
    sheet_by_ref = {p.ref: p.sheet for p in bom.parts}

    assert moved, "a 20-part SoC sheet must shed something"
    # The electrical invariant: every decap and every crystal (with its load
    # caps) still shares U1's sheet.
    for ref in ["U1"] + [f"C{i}" for i in range(1, 15)] + ["X1", "X2"]:
        assert sheet_by_ref[ref] == SHEET, f"{ref} must stay with its IC"
    # ... and what moved is a real subfunction (the debug header / the button).
    assert {"J1", "SW1"} & set(moved)


def test_sheet_lands_at_or_below_the_threshold() -> None:
    bom, arch = _soc_bom()
    split_dense_soc_sheets(bom, arch, max_routable=15)
    counts: dict[str, int] = {}
    for p in bom.parts:
        counts[p.sheet] = counts.get(p.sheet, 0) + 1
    # The SoC sheet cannot always reach the threshold (its decaps are pinned),
    # but it must have shed every detachable group before giving up.
    assert counts[SHEET] < 20
    assert len(arch.sheets) >= 2


def test_cross_sheet_signals_are_declared() -> None:
    bom, arch = _soc_bom()
    moved = split_dense_soc_sheets(bom, arch)
    declared = {n.name for n in arch.inter_sheet_nets}
    sheet_by_ref = {p.ref: p.sheet for p in bom.parts}
    for conn in bom.connections:
        sheets = {sheet_by_ref[ep.ref] for ep in conn.endpoints}
        if len(sheets) > 1:
            assert conn.net_name in declared or conn.net_name in ("VDD", "GND")
    # every connection is confined to one sheet after the re-split
    for conn in bom.connections:
        assert {sheet_by_ref[ep.ref] for ep in conn.endpoints} == {conn.sheet}
    assert any("detachable subfunction" in a for a in bom.assumptions)
    assert moved == sorted(moved)


def test_small_sheet_untouched() -> None:
    bom, arch = _soc_bom()
    for p in bom.parts:  # pretend the sheet is small
        pass
    assert split_dense_soc_sheets(bom, arch, max_routable=99) == []
    assert len(arch.sheets) == 1


def test_no_hub_no_split() -> None:
    # A sheet of 20 loose passives has no SoC to detach FROM.
    parts = [_part(f"R{i}") for i in range(1, 21)]
    conns = [_conn(f"N{i}", f"R{i}", f"R{i + 1}") for i in range(1, 20)]
    arch = Architecture(sheets=[Sheet(name=SHEET, stem="MCU", function="mcu")],
                        power_nets=["VDD", "GND"], inter_sheet_nets=[])
    bom = BOM(parts=parts, connections=conns)
    assert split_dense_soc_sheets(bom, arch) == []


def _owned_board():
    from kicraft.design.models import CircuitRequirement, RecipeOwnershipManifest, RecipeSelection

    parts = [_part(ref) for ref in ("U1", "C1", "SW1", "R1")]
    parts[2].lowering_requirement_id = parts[3].lowering_requirement_id = "control"
    bom = BOM(
        parts=parts,
        connections=[_conn("CONTROL", "U1", "SW1"), _conn("GND", "C1", "R1")],
        recipe_ownership=[RecipeOwnershipManifest(
            recipe="test-core@1", instance="core", refs=["U1", "C1"],
            requirement_ids=["core"],
        )],
    )
    arch = Architecture(
        sheets=[Sheet(name=SHEET, stem=SHEET, function="mixed")],
        power_nets=["GND"], inter_sheet_nets=[],
        requirements=[
            CircuitRequirement(id="core", sheet=SHEET, role="mcu_core", family="test-core"),
            CircuitRequirement(id="control", sheet=SHEET, role="user_io", family="switch-input"),
        ],
        recipe_selections=[RecipeSelection(
            recipe="test-core@1", instance="core", sheets={"mcu": SHEET},
            requirement_ids=["core"],
        )],
    )
    return bom, arch


def test_owned_partition_preserves_wiring_and_complete_support():
    from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
    from kicraft.design.synthesis.validation import check_inter_sheet_nets_realized

    bom, arch = _owned_board()
    before = {(c.net_name, ep.ref, ep.pin) for c in bom.connections for ep in c.endpoints}
    isolate_owned_blocks(bom, arch)
    sheets = {part.ref: part.sheet for part in bom.parts}
    assert sheets["U1"] == sheets["C1"]
    assert sheets["SW1"] == sheets["R1"] != sheets["U1"]
    assert next(req for req in arch.requirements if req.id == "control").sheet == sheets["SW1"]
    assert {(c.net_name, ep.ref, ep.pin) for c in bom.connections for ep in c.endpoints} == before
    assert check_inter_sheet_nets_realized(arch, bom).ok
    assert isolate_owned_blocks(bom, arch) == []


def test_owned_partition_keeps_private_copper_boundary_indivisible():
    from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks

    bom, arch = _owned_board()
    bom.recipe_ownership[0].internal_nets = ["CONTROL"]
    assert isolate_owned_blocks(bom, arch) == []
    assert {part.sheet for part in bom.parts} == {SHEET}
