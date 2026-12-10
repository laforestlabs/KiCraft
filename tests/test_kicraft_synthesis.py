"""End-to-end synthesis tests.

Builds a frozen ConversationState mirroring (a slimmed-down version of) LLUPS,
synthesizes the project, and verifies:
- §9.1-§9.6 mechanical checks all pass;
- KiCraft's hierarchy parser can parse the result and finds every BOM ref in
  exactly one leaf;
- power/ground net naming is recognized as power.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from kicraft.design.models import (
    BOM,
    Architecture,
    ArraySpec,
    BomPart,
    ConversationState,
    FunctionalBlock,
    FunctionalSpec,
    IntentSlot,
    InterSheetNet,
    Sheet,
    SheetPin,
)
from kicraft.design.synthesize import SynthesisInputError, run
from kicraft.design.synthesis.validation import (
    SynthesisValidationError,
    check_named_refs_exist,
    check_pin_directions,
    check_sheetfile_refs_resolve,
    run_validations,
)


@pytest.fixture
def llups_like_state() -> ConversationState:
    """A two-sheet project: USB INPUT + LDO 3V3, with proper inter-sheet net."""
    intent = IntentSlot(goal="USB-powered 3.3V regulator demo", inferred_expertise="expert")
    spec = FunctionalSpec(
        blocks=[
            FunctionalBlock(name="USB_INPUT", category="interface", purpose="USB-C VBUS in"),
            FunctionalBlock(name="LDO_3V3", category="power", purpose="3.3V LDO regulation"),
        ]
    )
    architecture = Architecture(
        sheets=[
            Sheet(name="USB INPUT", stem="USB_INPUT", function="USB-C VBUS input + ESD"),
            Sheet(name="LDO 3V3", stem="LDO_3V3", function="3.3V LDO from VBUS"),
        ],
        power_nets=["VBUS", "+3V3", "GND"],
        inter_sheet_nets=[
            InterSheetNet(
                name="VBUS",
                endpoints=[
                    SheetPin(sheet="USB INPUT", direction="output"),
                    SheetPin(sheet="LDO 3V3", direction="input"),
                ],
            ),
            InterSheetNet(
                name="+3V3",
                endpoints=[
                    SheetPin(sheet="LDO 3V3", direction="output"),
                    SheetPin(sheet="USB INPUT", direction="input"),
                ],
            ),
            InterSheetNet(
                name="GND",
                endpoints=[
                    SheetPin(sheet="USB INPUT", direction="passive"),
                    SheetPin(sheet="LDO 3V3", direction="passive"),
                ],
            ),
        ],
    )
    bom = BOM(
        parts=[
            BomPart(
                ref="J1",
                value="USB-C 16-pin",
                symbol="Connector:USB_C_Receptacle_USB2.0_16P",
                footprint="Connector_USB:USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal",
                sheet="USB INPUT",
            ),
            BomPart(
                ref="C1",
                value="10uF",
                symbol="Device:C",
                footprint="Capacitor_SMD:C_0603_1608Metric",
                sheet="USB INPUT",
            ),
            BomPart(
                ref="U1",
                value="AP2112K-3.3",
                symbol="Regulator_Linear:AP2112K-3.3",
                footprint="Package_TO_SOT_SMD:SOT-23-5",
                sheet="LDO 3V3",
            ),
            BomPart(
                ref="C2",
                value="1uF",
                symbol="Device:C",
                footprint="Capacitor_SMD:C_0402_1005Metric",
                sheet="LDO 3V3",
            ),
            BomPart(
                ref="C3",
                value="1uF",
                symbol="Device:C",
                footprint="Capacitor_SMD:C_0402_1005Metric",
                sheet="LDO 3V3",
            ),
        ],
        ic_groups={"U1": ["C2", "C3"]},
        group_labels={"U1": "LDO 3V3"},
        thermal_refs=["U1"],
        signal_flow_order=["J1", "U1"],
        component_zones={"J1": {"edge": "left"}},
    )
    return ConversationState(
        project_stem="DEMO33",
        intent=intent,
        functional_spec=spec,
        architecture=architecture,
        bom=bom,
    )


def test_synthesis_writes_expected_files(tmp_path, llups_like_state) -> None:
    artifacts, results = run(llups_like_state, tmp_path)
    assert artifacts.root_sch.name == "DEMO33.kicad_sch"
    assert artifacts.root_sch.is_file()
    leaf_stems = {p.stem for p in artifacts.leaf_schs}
    assert leaf_stems == {"USB_INPUT", "LDO_3V3"}
    assert artifacts.kicad_pro.is_file()
    assert artifacts.autoplacer_json.is_file()
    # Every §9.1-§9.6 check passed.
    assert all(r.ok for r in results), [r.message for r in results if not r.ok]


def test_synthesis_passes_all_validations(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    # Re-run the aggregator on disk; it raises on failure.
    run_validations(tmp_path, "DEMO33")


def _stackup_row(layers: int):
    from kicraft.design.models import QuantitativeObligation

    return QuantitativeObligation(
        kind="quantitative",
        original_obligation_id="board-copper-layers",
        quantity="PCB copper layers",
        relation="equal",
        value=float(layers),
        unit="layers",
    )


def test_synthesis_declares_the_requested_copper_layers(tmp_path, llups_like_state) -> None:
    import pcbnew

    llups_like_state.intent.obligations.append(_stackup_row(4))
    artifacts, results = run(llups_like_state, tmp_path)
    assert all(r.ok for r in results), [r.message for r in results if not r.ok]

    board = pcbnew.LoadBoard(str(artifacts.project_dir / "DEMO33.kicad_pcb"))
    assert board.GetCopperLayerCount() == 4
    assert [board.GetLayerName(layer) for layer in board.GetEnabledLayers().CuStack()] == [
        "F.Cu", "In1.Cu", "In2.Cu", "B.Cu",
    ]


def test_synthesis_refuses_a_stack_up_no_board_can_carry(tmp_path, llups_like_state) -> None:
    llups_like_state.intent.obligations.append(_stackup_row(3))
    with pytest.raises(SynthesisInputError):
        run(llups_like_state, tmp_path)
    # Refused before anything was written, so a retry starts from a clean directory.
    assert not list(tmp_path.glob("*.kicad_sch"))


def _led_array_arch_bom() -> tuple[Architecture, BOM]:
    arch = Architecture(
        sheets=[Sheet(name="LED MATRIX", stem="LED_MATRIX", function="LED array")],
        power_nets=["VBUS", "GND"],
        inter_sheet_nets=[],
    )
    parts = [
        BomPart(ref=f"D{i}", value="LED", symbol="L:LED", footprint="L:LED",
                sheet="LED MATRIX")
        for i in range(1, 5)
    ]
    return arch, BOM(parts=parts)


def test_autoplacer_json_includes_arrays(tmp_path) -> None:
    from kicraft.design.synthesis.autoplacer import write_autoplacer_json

    arch, bom = _led_array_arch_bom()
    bom.arrays = [ArraySpec(refs=["D1", "D2", "D3", "D4"], rows=2, cols=2, pitch_mm=3.0)]
    out = write_autoplacer_json(tmp_path, "DEMO", arch, bom)
    data = json.loads(out.read_text())
    assert data["arrays"] == [
        {"refs": ["D1", "D2", "D3", "D4"], "pattern": "grid",
         "pitch_mm": 3.0, "serpentine": True, "rows": 2, "cols": 2}
    ]


def test_autoplacer_json_emits_ring_array(tmp_path) -> None:
    from kicraft.design.synthesis.autoplacer import write_autoplacer_json

    arch, bom = _led_array_arch_bom()
    bom.arrays = [ArraySpec(refs=["D1", "D2", "D3", "D4"], pattern="ring",
                            radius_mm=24.0)]
    out = write_autoplacer_json(tmp_path, "DEMO", arch, bom)
    data = json.loads(out.read_text())
    # No rows/cols keys: consumers key ring handling off "pattern" and
    # int(spec.get("rows", 0)) must never see None.
    assert data["arrays"] == [
        {"refs": ["D1", "D2", "D3", "D4"], "pattern": "ring",
         "pitch_mm": None, "serpentine": True,
         "radius_mm": 24.0, "start_angle_deg": 0.0}
    ]


def test_autoplacer_json_omits_arrays_when_empty(tmp_path) -> None:
    from kicraft.design.synthesis.autoplacer import write_autoplacer_json

    arch, bom = _led_array_arch_bom()
    out = write_autoplacer_json(tmp_path, "DEMO", arch, bom)
    assert "arrays" not in json.loads(out.read_text())


def test_autoplacer_reserves_a_same_face_pmos_input_exit_only_between_leaves(tmp_path):
    from kicraft.design.models import NetConnection, PinEndpoint, RecipeSelection
    from kicraft.design.recipes.registry import expand_recipe
    from kicraft.design.synthesis.autoplacer import write_autoplacer_json

    selection = RecipeSelection(
        recipe="reverse-polarity-pmos@1", instance="battery",
        sheets={"power": "PROTECTION"},
        port_bindings={"input": "PACK_PLUS", "output": "LOAD_PLUS", "gnd": "GND"},
    )
    expansion = expand_recipe(selection)
    arch = Architecture(
        sheets=[Sheet(name=n, stem=n, function=n) for n in ("PROTECTION", "INPUT")],
        recipe_selections=[expansion.selection], inter_sheet_nets=[],
        power_nets=["PACK_PLUS", "LOAD_PLUS", "GND"],
    )
    terminal = BomPart(ref="J1", value="Pack input", sheet="INPUT",
                       symbol="Connector_Generic:Conn_01x02",
                       footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical")
    bom = BOM(
        parts=[*expansion.parts, terminal],
        connections=[*expansion.connections, NetConnection(
            net_name="PACK_PLUS", sheet="INPUT", endpoints=[PinEndpoint(ref="J1", pin="1")],
        )],
        recipe_ownership=[expansion.ownership],
    )
    mosfet = next(p for p in expansion.parts if p.recipe_role == "mosfet")
    spec, = json.loads(write_autoplacer_json(tmp_path, "CROSS", arch, bom).read_text())["breakout_specs"]
    assert spec["ref"] == mosfet.ref and spec["pad"] == "7"
    assert spec["width_mm"] == 0.5 and not spec.get("via_at_end")
    assert spec["layer"] == "F.Cu"

    # The source is now on the same leaf, so it routes with the protection
    # components instead of requiring an interface launch.
    terminal.sheet = "PROTECTION"
    bom.connections[-1].sheet = terminal.sheet
    assert "breakout_specs" not in json.loads(
        write_autoplacer_json(tmp_path, "LOCAL", arch, bom).read_text())


def test_synthesis_refs_match_autoplacer_named_refs(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    r = check_named_refs_exist(tmp_path, "DEMO33")
    assert r.ok, r.offenders


def test_synthesis_power_nets_in_autoplacer(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    cfg = json.loads((tmp_path / "DEMO33_autoplacer.json").read_text())
    assert set(cfg["power_nets"]) == {"VBUS", "+3V3", "GND"}

def test_synthesis_omits_router_selector_from_autoplacer_config(
    tmp_path, llups_like_state
) -> None:
    run(llups_like_state, tmp_path)
    cfg = json.loads((tmp_path / "DEMO33_autoplacer.json").read_text())
    assert "routing_backend" not in cfg


def test_synthesis_pin_directions_valid(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    r = check_pin_directions(tmp_path)
    assert r.ok, r.offenders


def test_synthesis_sheetfile_refs_resolve(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    r = check_sheetfile_refs_resolve(tmp_path)
    assert r.ok, r.offenders


def test_synthesis_kicad_pro_has_default_and_power_netclasses(
    tmp_path, llups_like_state
) -> None:
    run(llups_like_state, tmp_path)
    pro = json.loads((tmp_path / "DEMO33.kicad_pro").read_text())
    names = {c["name"] for c in pro["net_settings"]["classes"]}
    assert names == {"Default", "Power"}


def test_synthesis_input_missing_state_raises(tmp_path) -> None:
    with pytest.raises(SynthesisInputError):
        run(ConversationState(), tmp_path)


def test_synthesis_bom_references_unknown_sheet_raises(tmp_path, llups_like_state) -> None:
    llups_like_state.bom.parts[0] = llups_like_state.bom.parts[0].model_copy(
        update={"sheet": "GHOST"}
    )
    with pytest.raises(SynthesisInputError):
        run(llups_like_state, tmp_path)


# ---------- KiCraft's hierarchy_parser can parse the result ----------


def test_synthesis_output_parses_with_hierarchy_parser(tmp_path, llups_like_state) -> None:
    """KiCraft must be able to extract subcircuits from our synthesis output.

    This is the strongest assertion in the file: it exercises the same code path
    that solve-subcircuits would, minus the PCB routing step.
    """
    from kicraft.autoplacer.brain.hierarchy_parser import parse_hierarchy

    run(llups_like_state, tmp_path)
    graph = parse_hierarchy(str(tmp_path), str(tmp_path / "DEMO33.kicad_sch"))
    leaf_names = {n.definition.id.sheet_name for n in graph.leaf_nodes()}
    assert leaf_names == {"USB INPUT", "LDO 3V3"}, leaf_names


def test_synthesis_every_bom_ref_lives_in_correct_leaf(tmp_path, llups_like_state) -> None:
    from kicraft.autoplacer.brain.hierarchy_parser import parse_hierarchy

    run(llups_like_state, tmp_path)
    graph = parse_hierarchy(str(tmp_path), str(tmp_path / "DEMO33.kicad_sch"))
    ref_to_sheet: dict[str, str] = {}
    for node in graph.leaf_nodes():
        for ref in node.definition.component_refs:
            ref_to_sheet[ref] = node.definition.id.sheet_name
    # Compare against the BOM.
    expected = {p.ref: p.sheet for p in llups_like_state.bom.parts}
    assert ref_to_sheet == expected, f"got={ref_to_sheet}, want={expected}"


def test_validation_failure_raises(tmp_path, llups_like_state) -> None:
    """If we deliberately corrupt the output, validation raises."""
    run(llups_like_state, tmp_path)
    # Corrupt the autoplacer json so §9.5 fails.
    (tmp_path / "DEMO33_autoplacer.json").write_text("{not json")
    with pytest.raises(SynthesisValidationError):
        run_validations(tmp_path, "DEMO33")


# ---------- root/leaf schematic filename collision (the 'cyan blob') ----------


def _stem_collision_state() -> ConversationState:
    """A single-sheet design whose only sheet stem equals the project stem.

    This is the shape that produced the cyan blob on kicraft.io: the root is
    emitted to ``<project_stem>.kicad_sch`` and the leaf to ``<sheet.stem>``
    ``.kicad_sch`` -- the SAME path when they are equal. One write clobbers the
    other, so instead of a readable component schematic the user is left with a
    lone non-readable block-diagram root (which KiCanvas auto-fits and paints as
    a solid fill).
    """
    intent = IntentSlot(goal="Garden soil-moisture sensor", inferred_expertise="beginner")
    spec = FunctionalSpec(
        blocks=[FunctionalBlock(name="SENSOR", category="sense", purpose="soil moisture")]
    )
    architecture = Architecture(
        sheets=[Sheet(name="GARDEN SENSOR", stem="GARDEN_SENSOR", function="all")],
        power_nets=["VCC", "GND"],
        inter_sheet_nets=[],
    )
    bom = BOM(
        parts=[
            BomPart(ref="U1", value="NE555P", symbol="Timer:NE555P",
                    footprint="Package_DIP:DIP-8_W7.62mm", sheet="GARDEN SENSOR"),
            BomPart(ref="R1", value="10k", symbol="Device:R",
                    footprint="Resistor_SMD:R_0603_1608Metric", sheet="GARDEN SENSOR"),
            BomPart(ref="C1", value="10nF", symbol="Device:C",
                    footprint="Capacitor_SMD:C_0603_1608Metric", sheet="GARDEN SENSOR"),
        ]
    )
    return ConversationState(
        project_stem="GARDEN_SENSOR",
        intent=intent,
        functional_spec=spec,
        architecture=architecture,
        bom=bom,
    )


def test_single_sheet_stem_collision_keeps_readable_leaf(tmp_path) -> None:
    """Regression: a sheet whose stem equals the project stem must not collapse
    the project to a single block-diagram root. The root (``<stem>.kicad_sch``)
    and the leaf must land in DISTINCT files, so the user sees a human-readable
    component schematic and not the cyan-blob block diagram."""
    run(_stem_collision_state(), tmp_path)

    schs = sorted(p.name for p in tmp_path.glob("*.kicad_sch"))
    root = "GARDEN_SENSOR.kicad_sch"
    # Root + exactly one leaf, as separate files (no filename collision).
    assert len(schs) == 2, f"root/leaf filename collision; on disk: {schs}"
    assert root in schs
    leaf_names = [n for n in schs if n != root]
    assert len(leaf_names) == 1, schs

    # The root stays a hierarchical block diagram that references its leaf.
    root_txt = (tmp_path / root).read_text(encoding="utf-8")
    assert "Sheetfile" in root_txt, "root schematic is not a hierarchy (was clobbered by the leaf)"

    # The leaf is the human-readable component schematic.
    leaf_txt = (tmp_path / leaf_names[0]).read_text(encoding="utf-8")
    assert "(symbol" in leaf_txt and "Timer:NE555P" in leaf_txt, \
        "leaf schematic lacks component symbols (was clobbered by the root block diagram)"


def _at_rotations(text: str) -> list[float]:
    """Every explicit rotation from `(at x y ROT)` triples in a schematic."""
    return [float(m.group(1)) for m in
            re.finditer(r"\(at\s+-?[\d.]+\s+-?[\d.]+\s+(-?[\d.]+)\)", text)]


def test_synthesis_emits_only_cardinal_rotations(tmp_path, llups_like_state) -> None:
    """KiCanvas (the in-browser schematic viewer) THROWS on a non-cardinal symbol,
    pin, or label rotation (e.g. ``unexpected rotation 45``), aborts before painting,
    and shows its aqua ``<kicanvas-embed>`` background -- the reported "teal blob".
    Guard that synthesis only ever emits rotations that are multiples of 90 so the
    viewer can render every sheet."""
    run(llups_like_state, tmp_path)
    for sch in tmp_path.glob("*.kicad_sch"):
        bad = [r for r in _at_rotations(sch.read_text(encoding="utf-8")) if r % 90 != 0]
        assert not bad, f"{sch.name} has non-cardinal rotations {bad} (KiCanvas blanks to teal)"


def test_resynthesis_removes_only_tracked_unchanged_obsolete_sheets(tmp_path, llups_like_state) -> None:
    run(llups_like_state, tmp_path)
    old_leaf = tmp_path / "USB_INPUT.kicad_sch"
    assert old_leaf.is_file()
    unrelated = tmp_path / "OLD_MOTOR_DRIVER.kicad_sch"
    unrelated.write_text("(kicad_sch (version 20250114))\n", encoding="utf-8")
    other_board = tmp_path / "other.kicad_pcb"
    other_board.write_text("user board", encoding="utf-8")
    custom_model = tmp_path / "3dmodels" / "custom" / "model.step"
    custom_model.parent.mkdir(parents=True)
    custom_model.write_text("user model", encoding="utf-8")

    llups_like_state.architecture.sheets[0].stem = "USB_INPUT_NEW"
    run(llups_like_state, tmp_path)
    assert not old_leaf.exists()
    assert (tmp_path / "USB_INPUT_NEW.kicad_sch").is_file()
    assert unrelated.read_text(encoding="utf-8").startswith("(kicad_sch")
    assert other_board.read_text(encoding="utf-8") == "user board"
    assert custom_model.read_text(encoding="utf-8") == "user model"


@pytest.mark.parametrize("filename", [
    "DEMO33.kicad_sch", "USB_INPUT.kicad_sch", "DEMO33.kicad_pcb",
    "DEMO33.kicad_pro", "DEMO33_autoplacer.json",
])
def test_synthesis_refuses_untracked_destination(tmp_path, llups_like_state, filename) -> None:
    target = tmp_path / filename
    target.write_text("user-authored file", encoding="utf-8")
    with pytest.raises(SynthesisInputError, match="untracked or modified"):
        run(llups_like_state, tmp_path)
    assert target.read_text(encoding="utf-8") == "user-authored file"
    assert sorted(p.name for p in tmp_path.iterdir()) == [filename]


@pytest.mark.parametrize("filename", [
    "DEMO33.kicad_sch", "USB_INPUT.kicad_sch", "DEMO33.kicad_pcb",
    "DEMO33.kicad_pro", "DEMO33_autoplacer.json",
])
def test_resynthesis_refuses_user_modified_output(tmp_path, llups_like_state, filename) -> None:
    run(llups_like_state, tmp_path)
    target = tmp_path / filename
    target.write_text("user edit", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    receipt = tmp_path / ".kicraft" / "synthesis-generated.json"
    before_receipt = receipt.read_bytes()
    with pytest.raises(SynthesisInputError, match="untracked or modified"):
        run(llups_like_state, tmp_path)
    assert target.read_text(encoding="utf-8") == "user edit"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before
    assert receipt.read_bytes() == before_receipt


@pytest.mark.parametrize("writer", ["project", "pcb"])
def test_failed_resynthesis_records_completed_outputs_without_cleanup(
    tmp_path, llups_like_state, monkeypatch, writer
) -> None:
    import kicraft.design.synthesize as synthesis
    from kicraft.design.synthesis.kicad_pcb_stub import PadBindingError

    run(llups_like_state, tmp_path)
    old_leaf = tmp_path / "USB_INPUT.kicad_sch"
    board = tmp_path / "DEMO33.kicad_pcb"
    old_board = board.read_bytes()
    unrelated = tmp_path / "user-notes.kicad_pcb"
    unrelated.write_text("user data", encoding="utf-8")
    llups_like_state.architecture.sheets[0].stem = "USB_INPUT_NEW"

    def fail(*args, **kwargs):
        if writer == "pcb":
            raise PadBindingError("unbound pad")
        raise RuntimeError("project write failed")

    method = "write_empty_pcb" if writer == "pcb" else "write_kicad_pro"
    expected = SynthesisValidationError if writer == "pcb" else RuntimeError
    with monkeypatch.context() as patch:
        patch.setattr(synthesis, method, fail)
        with pytest.raises(expected):
            run(llups_like_state, tmp_path)

    assert old_leaf.is_file()  # failure does not run obsolete-output cleanup
    assert board.read_bytes() == old_board
    assert unrelated.read_text(encoding="utf-8") == "user data"
    manifest = json.loads((tmp_path / ".kicraft" / "synthesis-generated.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["attempt_id"]
    assert "USB_INPUT.kicad_sch" in manifest["files"]
    assert "USB_INPUT_NEW.kicad_sch" in manifest["files"]

    run(llups_like_state, tmp_path)
    completed = json.loads((tmp_path / ".kicraft" / "synthesis-generated.json").read_text())
    assert completed["status"] == "complete"
    assert completed["attempt_id"] != manifest["attempt_id"]
    assert not old_leaf.exists()
    assert (tmp_path / "USB_INPUT_NEW.kicad_sch").is_file()
    assert unrelated.read_text(encoding="utf-8") == "user data"


def test_partial_schematic_emission_records_only_completed_files(
    tmp_path, llups_like_state, monkeypatch
) -> None:
    import hashlib
    import kicraft.design.synthesis.emitter as emitter

    run(llups_like_state, tmp_path)
    old_leaf = tmp_path / "LDO_3V3.kicad_sch"
    old_bytes = old_leaf.read_bytes()
    original = emitter._emit_leaf

    def fail_second(project_dir, project_stem, sheet_inst, *args, **kwargs):
        if sheet_inst.sheet.name == "LDO 3V3":
            raise RuntimeError("leaf emission failed")
        return original(project_dir, project_stem, sheet_inst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(emitter, "_emit_leaf", fail_second)
        with pytest.raises(RuntimeError, match="leaf emission failed"):
            run(llups_like_state, tmp_path)

    manifest = json.loads((tmp_path / ".kicraft" / "synthesis-generated.json").read_text())
    assert manifest["status"] == "failed"
    for name in ("DEMO33.kicad_sch", "USB_INPUT.kicad_sch"):
        assert manifest["files"][name] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert old_leaf.read_bytes() == old_bytes
    run(llups_like_state, tmp_path)


def test_partial_library_install_records_written_leaf_for_retry(
    tmp_path, llups_like_state, monkeypatch
) -> None:
    from types import SimpleNamespace
    import kicraft.leaf_library as library

    llups_like_state.architecture.sheets[0].from_library = "fixture@1"
    llups_like_state.architecture.sheets[0].library_instance = 1
    monkeypatch.setattr(library.LeafLibrary, "from_env",
                        lambda: SimpleNamespace(find=lambda name: object()))
    calls = []

    def fail_after_sheet(*args, **kwargs):
        calls.append(1)
        path = kwargs["project_dir"] / f'{kwargs["sheet_stem"]}.kicad_sch'
        path.write_text("(kicad_sch (version 20250114))", encoding="utf-8")
        kwargs["on_schematic_written"](path)
        raise RuntimeError("library metadata failed")

    monkeypatch.setattr(library, "install_leaf", fail_after_sheet)
    unrelated = tmp_path / "other.kicad_pcb"
    unrelated.write_text("user board", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="library metadata failed"):
            run(llups_like_state, tmp_path)
        receipt = json.loads((tmp_path / ".kicraft" / "synthesis-generated.json").read_text())
        assert receipt["status"] == "failed"
        assert "USB_INPUT.kicad_sch" in receipt["files"]
        assert unrelated.read_text(encoding="utf-8") == "user board"
    assert len(calls) == 2


def test_synthesis_preserves_user_modified_obsolete_output(tmp_path) -> None:
    from kicraft.design.synthesize import _reconcile_generated_files

    stale = tmp_path / "old.kicad_sch"
    stale.write_text("generated", encoding="utf-8")
    _reconcile_generated_files(tmp_path, [stale])
    stale.write_text("user edited", encoding="utf-8")
    _reconcile_generated_files(tmp_path, [])
    assert stale.read_text(encoding="utf-8") == "user edited"


def test_synthesis_does_not_resize_unqualified_array_capacitors(
    tmp_path, llups_like_state, monkeypatch
) -> None:
    import kicraft.design.synthesize as synthesis
    from kicraft.design.models import NetConnection, PinEndpoint

    sheet = "USB INPUT"
    footprint = "Capacitor_SMD:C_0805_2012Metric"
    llups_like_state.bom = BOM(
        parts=[
            BomPart(ref="D1", value="LED", symbol="LED:WS2812B",
                    footprint="LED:WS2812B-1313", sheet=sheet),
            BomPart(ref="C1", value="100uF", symbol="Device:C",
                    footprint=footprint, sheet=sheet),
            BomPart(ref="C2", value="100nF", symbol="Device:C",
                    footprint=footprint, sheet=sheet, sourcing_note="LCSC C12345"),
        ],
        arrays=[ArraySpec(refs=["D1"], rows=1, cols=1)],
        connections=[
            NetConnection(net_name="+5V", sheet=sheet, endpoints=[
                PinEndpoint(ref="C1", pin="1"), PinEndpoint(ref="C2", pin="1")]),
            NetConnection(net_name="GND", sheet=sheet, endpoints=[
                PinEndpoint(ref="C1", pin="2"), PinEndpoint(ref="C2", pin="2")]),
        ],
    )

    class StopBeforeEmission(Exception):
        pass

    def stop(*args, **kwargs):
        raise StopBeforeEmission

    monkeypatch.setattr(synthesis, "_install_library_sheets", stop)
    with pytest.raises(StopBeforeEmission):
        synthesis.run(llups_like_state, tmp_path)
    assert [p.footprint for p in llups_like_state.bom.parts[1:]] == [footprint, footprint]


def _strict_sexpr_parses(text: str) -> bool:
    """Escape-aware balanced-paren check — the same parse contract eeschema
    enforces. An unescaped quote inside a string desynchronizes everything
    after it, which KiCad surfaces as a silently EMPTY hierarchy child."""
    depth, in_str, i, n = 0, False, 0, len(text)
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0 and not in_str


def test_quote_in_part_fields_survives_emission(tmp_path, llups_like_state) -> None:
    """A part description with an inch mark (`0.96" OLED`) used to terminate the
    s-expression string early and corrupt the whole leaf file; KiCad then loaded
    the child sheet as EMPTY (hier_label_mismatch on the parent, part missing
    from netlist AND board). Every model/part-derived string must be escaped."""
    j1 = llups_like_state.bom.parts[0]
    j1.sourcing_note = '4-pin header for SSD1306 0.96" OLED module (VCC, GND, SCL, SDA)'
    j1.datasheet = 'https://example.com/ssd1306-0.96".pdf'
    run(llups_like_state, tmp_path)
    for sch in tmp_path.glob("*.kicad_sch"):
        text = sch.read_text(encoding="utf-8")
        assert _strict_sexpr_parses(text), f"{sch.name} does not parse"
    leaf = (tmp_path / "USB_INPUT.kicad_sch").read_text(encoding="utf-8")
    assert '0.96\\" OLED' in leaf, "description quote was not escaped"


def test_write_guard_rejects_unescaped_quote(tmp_path) -> None:
    """Belt-and-suspenders: if a future writer bypasses escaping, the emitter
    must refuse to write the corrupt file instead of letting KiCad silently
    drop the sheet three stages later."""
    from kicraft.design.synthesis.emitter import assert_schematic_parses

    corrupt = '(kicad_sch (property "Description" "0.96" OLED (VCC)"))\n'
    with pytest.raises(ValueError, match="unparseable schematic"):
        assert_schematic_parses(corrupt, tmp_path / "X.kicad_sch")
    assert_schematic_parses('(kicad_sch (property "D" "0.96\\" OLED"))\n', tmp_path / "X.kicad_sch")
