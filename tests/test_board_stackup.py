"""A brief that asks for a four-layer stack-up must actually get one.

Before this, the request reached no gate: the intent kept it as prose in ``constraints``, the
builder emitted two copper layers, and the fab package carried two copper gerbers. These tests
pin each seam -- recording the request, declaring it on the seed board the whole pipeline
inherits, refusing a count no stack-up can carry, plotting the layers the board declares, and
keeping the router off the inner planes (KiCraft's copper bookkeeping carries front/back only,
so a signal routed on an inner layer would come back as front copper and be rebuilt there).
"""
from __future__ import annotations

import pytest

from kicraft.design.stage_semantics import (
    complete_intent_classification,
    requested_board_copper_layers,
)
from kicraft.design.synthesis.fab_export import fab_stack_layers

FOUR_LAYER_BRIEF = (
    "A 5 V header from the host board to 3.3 V converter with reverse-polarity protection, a "
    "6-pin 0.1 inch header, and a power LED. Use a four-layer stack-up."
)


def test_stated_stack_up_is_recorded_as_a_board_obligation() -> None:
    completed = complete_intent_classification(FOUR_LAYER_BRIEF, {"obligations": []})
    row = completed["obligations"][-1]
    assert row["kind"] == "quantitative"
    assert row["quantity"] == "PCB copper layers"
    assert row["value"] == 4.0
    assert row["unit"] == "layers"


@pytest.mark.parametrize(
    ("brief", "expected"),
    [
        (FOUR_LAYER_BRIEF, 4),
        ("Use a two-layer stack-up.", 2),
        ("A 6-layer PCB with a radio.", 6),
        ("Keep it under 100 x 100 mm and use a power LED.", None),
        ("Make it a hundred-layer board.", 100),
        ("Use a 4.5-layer PCB.", 4.5),
        ("Use a 34-layer PCB.", 34),
    ],
)
def test_the_recorded_count_comes_from_the_briefs_own_words(brief, expected) -> None:
    assert requested_board_copper_layers(brief) == expected
    row = complete_intent_classification(brief, {"obligations": []})["obligations"]
    recorded = [item for item in row if item.get("quantity") == "PCB copper layers"]
    assert len(recorded) == (0 if expected is None else 1)


def test_the_original_stackup_overrides_a_contradictory_writer_row() -> None:
    written = {
        "kind": "quantitative",
        "original_obligation_id": "pcb_layers",
        "quantity": "PCB copper layers",
        "relation": "equal",
        "value": 2.0,
        "unit": "layers",
    }
    completed = complete_intent_classification(FOUR_LAYER_BRIEF, {"obligations": [written]})
    assert completed["obligations"][0]["value"] == 4.0
    assert completed["obligations"][0]["original_obligation_id"] == "pcb_layers"
    assert written["value"] == 2.0
    assert complete_intent_classification(FOUR_LAYER_BRIEF, completed) == completed


def test_board_dimensions_are_ownerless_but_cannot_set_the_copper_stack() -> None:
    from kicraft.design.models import (
        ConversationState,
        obligation_requires_requirement_owner,
    )
    from kicraft.design.synthesize import _requested_copper_layers

    geometry = {
        "kind": "quantitative",
        "original_obligation_id": "board_size",
        "quantity": "board dimensions",
        "relation": "maximum",
        "value": 10.0,
        "unit": "mm per side",
    }
    state = ConversationState(intent={"goal": "Small board", "obligations": [geometry]})
    assert not obligation_requires_requirement_owner(state.intent.obligations[0])
    assert _requested_copper_layers(state) == 2
    geometry["quantity"] = "connector dimensions"
    assert obligation_requires_requirement_owner(geometry)


@pytest.mark.parametrize("count", [0, 1, 3, 4.5, 34, 100])
def test_unusable_stated_stackup_is_refused_without_rounding_or_defaulting(count) -> None:
    from kicraft.design.models import ConversationState
    from kicraft.design.synthesize import SynthesisInputError, _requested_copper_layers

    intent = complete_intent_classification(f"Use a {count}-layer PCB.", {"goal": "Board"})
    state = ConversationState(intent=intent)
    assert state.intent.obligations[0].value == count
    with pytest.raises(SynthesisInputError):
        _requested_copper_layers(state)


def test_conflicting_typed_stackups_cannot_silently_select_the_first() -> None:
    from kicraft.design.models import ConversationState
    from kicraft.design.synthesize import SynthesisInputError, _requested_copper_layers

    rows = [
        {
            "kind": "quantitative", "original_obligation_id": f"layers_{count}",
            "quantity": "copper layers" if count == 4 else "PCB copper layers", "relation": "equal",
            "value": count, "unit": "layers",
        }
        for count in (2, 4)
    ]
    state = ConversationState(intent={"goal": "Board", "obligations": rows})
    with pytest.raises(SynthesisInputError):
        _requested_copper_layers(state)


def _board(tmp_path, name: str, copper_layers: int):
    pcbnew = pytest.importorskip("pcbnew")
    path = tmp_path / name
    board = pcbnew.NewBoard(str(path))
    board.SetCopperLayerCount(copper_layers)
    board.Save(str(path))
    return path


def test_the_seed_board_declares_the_requested_layers(tmp_path) -> None:
    from kicraft.design.synthesis.kicad_pcb_stub import write_empty_pcb

    pcbnew = pytest.importorskip("pcbnew")
    out = write_empty_pcb(tmp_path, "FOURUP", None, copper_layers=4)
    board = pcbnew.LoadBoard(str(out))
    assert board.GetCopperLayerCount() == 4
    layers = [board.GetLayerName(layer) for layer in board.GetEnabledLayers().CuStack()]
    assert layers == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]

    # The default board every earlier design gets is untouched.
    default = pcbnew.LoadBoard(str(write_empty_pcb(tmp_path, "TWOUP", None)))
    assert default.GetCopperLayerCount() == 2


def test_unqualified_copper_layer_fact_reaches_the_actual_seed_board(tmp_path) -> None:
    from kicraft.design.models import ConversationState
    from kicraft.design.synthesize import _requested_copper_layers
    from kicraft.design.synthesis.kicad_pcb_stub import write_empty_pcb

    pcbnew = pytest.importorskip("pcbnew")
    state = ConversationState(intent={
        "goal": "Temperature board",
        "obligations": [{
            "kind": "quantitative", "original_obligation_id": "copper_layers",
            "quantity": "copper layers", "relation": "equal", "value": 4,
            "unit": "layers",
        }],
    })
    path = write_empty_pcb(
        tmp_path, "COPPER_LAYERS", None,
        copper_layers=_requested_copper_layers(state),
    )
    assert pcbnew.LoadBoard(str(path)).GetCopperLayerCount() == 4


def test_the_fab_stack_follows_the_board_it_plots(tmp_path) -> None:
    from kicraft.design.synthesis.fab_export import _FAB_LAYERS

    four = fab_stack_layers(str(_board(tmp_path, "four.kicad_pcb", 4)))
    assert four.split(",")[:4] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert fab_stack_layers(str(_board(tmp_path, "two.kicad_pcb", 2))) == _FAB_LAYERS


def test_the_router_keeps_signals_off_the_inner_planes(tmp_path) -> None:
    from kicraft.autoplacer import kicad_routing_tools as krt

    four = _board(tmp_path, "four.kicad_pcb", 4)
    config = {"kicad_routing_tools_path": str(tmp_path / "krt")}
    cmd = krt._krt_command(str(four), str(tmp_path / "out.kicad_pcb"), config, tmp_path / "fab.json")
    assert cmd[cmd.index("--layers") + 1:cmd.index("--layers") + 3] == ["F.Cu", "B.Cu"]

    two = _board(tmp_path, "two.kicad_pcb", 2)
    assert "--layers" not in krt._krt_command(
        str(two), str(tmp_path / "out.kicad_pcb"), config, tmp_path / "fab.json"
    )

    # An explicit routing-layer config still wins over the outer-pair default.
    pinned = krt._krt_command(
        str(four), str(tmp_path / "out.kicad_pcb"),
        {**config, "kicad_routing_tools_layers": ["F.Cu"]}, tmp_path / "fab.json",
    )
    assert pinned[pinned.index("--layers") + 1] == "F.Cu"


def test_the_gnd_plane_grows_to_the_inner_layers() -> None:
    from kicraft.autoplacer.brain.gnd_pour import _plane_layers

    four = {"F.Cu": 0, "In1.Cu": 4, "In2.Cu": 6, "B.Cu": 2}
    assert _plane_layers(four, ("B.Cu",)) == ("B.Cu", "In1.Cu", "In2.Cu")
    assert _plane_layers(four, ("B.Cu", "F.Cu")) == ("B.Cu", "F.Cu", "In1.Cu", "In2.Cu")
    assert _plane_layers({"F.Cu": 0, "B.Cu": 2}, ("B.Cu", "F.Cu")) == ("B.Cu", "F.Cu")


def test_two_ounce_stackup_roundtrips_through_pcbnew(tmp_path):
    pcbnew = pytest.importorskip("pcbnew")
    from kicraft.pcb_layers import has_two_ounce_outer_stackup, set_two_ounce_outer_stackup

    path = _board(tmp_path, "two-ounce.kicad_pcb", 2)
    set_two_ounce_outer_stackup(path)
    assert has_two_ounce_outer_stackup(path)
    pcbnew.LoadBoard(str(path)).Save(str(path))
    assert has_two_ounce_outer_stackup(path)
    set_two_ounce_outer_stackup(path)
    assert path.read_text().count("(stackup") == 1


def test_nominal_two_layer_usb_stack_survives_native_save(tmp_path):
    pcbnew = pytest.importorskip("pcbnew")
    from kicraft.pcb_layers import _block, _children, _stack_properties, stamp_usb_two_layer_stack

    path = _board(tmp_path, "usb-review.kicad_pcb", 2)
    stamp_usb_two_layer_stack(path)
    pcbnew.LoadBoard(str(path)).Save(str(path))
    stack = _block(_block(path.read_text(), "setup"), "stackup")
    material = [_stack_properties(stack[start:end]) for start, end in _children(stack)]
    copper = [float(row["thickness"]) for row in material if row.get("type") == "copper"]
    (core,) = [row for row in material if row.get("type") == "core"]
    assert copper == [0.035, 0.035]
    assert core["material"] == "FR4"
    assert float(core["epsilon_r"]) == 4.5
    assert float(core["thickness"]) == 1.51


def test_nominal_usb_stamp_preserves_an_explicit_thermal_stack(tmp_path):
    from kicraft.pcb_layers import (
        has_two_ounce_outer_stackup, set_two_ounce_outer_stackup, stamp_usb_two_layer_stack,
    )

    path = _board(tmp_path, "thermal-usb-review.kicad_pcb", 2)
    set_two_ounce_outer_stackup(path)
    stamp_usb_two_layer_stack(path)
    assert has_two_ounce_outer_stackup(path)


def test_two_ounce_stackup_refuses_unsupported_multilayer_board(tmp_path):
    from kicraft.pcb_layers import set_two_ounce_outer_stackup

    path = _board(tmp_path, "four-ounce.kicad_pcb", 4)
    with pytest.raises(ValueError, match="two-layer"):
        set_two_ounce_outer_stackup(path)


def test_heavy_copper_recipe_refuses_unqualified_layer_count_before_emission(tmp_path):
    from kicraft.design.models import BOM, ConversationState, RecipeSelection
    from kicraft.design.recipes.registry import expand_recipe
    from kicraft.design.synthesize import SynthesisValidationError, run

    selection = RecipeSelection(recipe="ap63205-5v@2", instance="buck",
                                sheets={"power": "POWER"}, port_bindings={
                                    "input": "VIN", "gnd": "GND", "output": "VOUT",
                                })
    expanded = expand_recipe(selection)
    state = ConversationState(
        project_stem="BUCK",
        intent=complete_intent_classification("Use a four-layer PCB.", {"goal": "5 V supply"}),
        functional_spec={"blocks": []},
        architecture={
            "sheets": [{"name": "POWER", "stem": "POWER", "function": "Supply"}],
            "power_nets": ["VIN", "GND", "VOUT"], "inter_sheet_nets": [],
            "recipe_selections": [expanded.selection],
        },
        bom=BOM(parts=expanded.parts, connections=expanded.connections,
                recipe_ownership=[expanded.ownership]),
    )
    output = tmp_path / "BUCK"
    with pytest.raises(SynthesisValidationError) as exc:
        run(state, output)
    (result,) = exc.value.failures
    assert result.diagnostic.code == "outer_copper_stackup_requires_two_layers"
    assert "4-layer" in result.message and "2 oz outer copper" in result.message
    assert not output.exists()
