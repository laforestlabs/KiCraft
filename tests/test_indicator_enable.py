"""Bounded shunt control and native independent logic-output paths."""
from itertools import count

import pytest

from kicraft.design.lowering import lower_requirement
from kicraft.design.models import CircuitRequirement, RecipeSelection
from kicraft.design.recipes import expand_recipe
from kicraft.design.recipes.indicator_enable import (
    CONTROLLER_BRANCH_ENABLE,
    qualified_controller_branch_enable,
)
from kicraft.design.recipes.models import ResolvedRecipeSelection
from kicraft.design.recipes.pin_allocator import allocate_requirement_pins
from kicraft.design.recipes.registry import expand_static_definition
from kicraft.design.recipes.wave_a_mcus import ATTINY1604_SSN_MINIMAL
from kicraft.parts_library.loader import find_part


_GATE_NETS = {"input": "HOST5", "output": "CTRL5", "gnd": "GND"}


def _switch():
    definition = CONTROLLER_BRANCH_ENABLE
    return expand_static_definition(
        definition,
        ResolvedRecipeSelection(
            selection=RecipeSelection(recipe=definition.recipe, instance="enable",
                                      sheets={"power": "POWER"}, port_bindings=_GATE_NETS),
            parameters={},
        ),
    )


class _Assembly:
    def __init__(self):
        self.parts = []
        self.pads = {}
        self.serial = count(1)

    def add_expansion(self, expansion):
        refs = {
            part.ref: f"{part.ref.rstrip('0123456789')}{next(self.serial)}"
            for part in expansion.parts
        }
        self.parts.extend(part.model_dump(mode="json") | {"ref": refs[part.ref]} for part in expansion.parts)
        for connection in expansion.connections:
            self.pads.update({(refs[pad.ref], pad.pin): connection.net_name for pad in connection.endpoints})
        return {part.recipe_role: refs[part.ref] for part in expansion.parts}

    def add_lowering(self, requirement):
        lowering = lower_requirement(requirement)
        assert lowering is not None
        refs = {}
        for group in lowering.groups:
            for index in range(group.quantity):
                ref = f"{group.reference_prefix}{next(self.serial)}"
                refs[(group.role, index)] = ref
                self.parts.append(group.model_dump(mode="json") | {"ref": ref})
        self.pads.update({(refs[(pin.role, pin.index)], pin.pin): pin.net for pin in lowering.pins})
        return refs


def _standalone_controller():
    board = _Assembly()
    refs = board.add_expansion(_switch())
    # A 5 V controller with one passive output, independent of the indicator.
    board.parts.extend((
        {"ref": "U90", "mpn": "ATMEGA328P-AU", "symbol": "MCU_Microchip_ATmega:ATmega328P-AU",
         "footprint": "Package_QFP:TQFP-32_7x7mm_P0.8mm"},
        {"ref": "J90", "symbol": "Connector_Generic:Conn_01x02"},
        {"ref": "J91", "symbol": "Connector_Generic:Conn_01x02"},
    ))
    board.pads.update({
        ("U90", "4"): "CTRL5", ("U90", "6"): "CTRL5", ("U90", "18"): "CTRL5",
        ("U90", "3"): "GND", ("U90", "5"): "GND", ("U90", "21"): "GND",
        ("U90", "12"): "PULSE", ("J90", "1"): "PULSE", ("J90", "2"): "GND",
        ("J91", "1"): "HOST5", ("J91", "2"): "GND",
    })
    return board, refs


def _qualify(board, *, supply=("U90", "4"), ground=("U90", "3"), contacts=None, **bounds):
    return qualified_controller_branch_enable(
        board.parts, board.pads, input_net="HOST5", output_net="CTRL5", ground_net="GND",
        controller_supply_pad=supply, controller_ground_pad=ground,
        external_contacts={("J90", "1"): "passive-load"} if contacts is None else contacts,
        **({"input_voltage_v": 5.0, "design_load_current_a": 0.030} | bounds),
    )


@pytest.mark.parametrize("voltage", [4.75, 5.25])
def test_standalone_controller_switch_accepts_finite_passive_load(voltage):
    board, _ = _standalone_controller()
    assert _qualify(board, input_voltage_v=voltage, design_load_current_a=0.30)


@pytest.mark.parametrize("change", [
    "raw_supply", "missing_bias", "parallel_supply", "missing_shunt", "open_bleeder",
    "injected_enable", "wrong_limiter", "substituted_switch", "driven_header", "other_power_domain",
])
def test_controller_switch_rejects_invalid_power_or_external_paths(change):
    board, refs = _standalone_controller()
    contacts = None
    other_sources = ()
    match change:
        case "raw_supply":
            board.pads[("U90", "4")] = "HOST5"
        case "missing_bias":
            del board.pads[(refs["enable_pulldown"], "2")]
        case "parallel_supply":
            board.parts.append({"ref": "R90", "symbol": "Device:R"})
            board.pads.update({("R90", "1"): "PULSE", ("R90", "2"): "HOST5"})
        case "missing_shunt":
            next(part for part in board.parts if part["ref"] == refs["enable_jumper"])["accessories"] = []
        case "open_bleeder":
            del board.pads[(refs["output_bleed"], "2")]
        case "injected_enable":
            board.parts.append({"ref": "J92", "symbol": "Connector_Generic:Conn_01x02"})
            board.pads[("J92", "1")] = board.pads[(refs["switch"], "3")]
        case "wrong_limiter":
            next(part for part in board.parts if part["ref"] == refs["limit_resistor"])["mpn"] = "RC0603FR-0710KL"
        case "substituted_switch":
            next(part for part in board.parts if part["ref"] == refs["switch"])["mpn"] = "TPS2552DBVR"
        case "driven_header":
            contacts = {("J90", "1"): "independently-driven"}
        case "other_power_domain":
            board.parts.append({"ref": "R90", "symbol": "Device:R"})
            board.pads.update({("R90", "1"): "PULSE", ("R90", "2"): "BACKUP"})
            other_sources = ("BACKUP",)
    assert not _qualify(board, contacts=contacts, other_source_nets=other_sources)


@pytest.mark.parametrize("bounds", [
    {"input_voltage_v": 4.74}, {"input_voltage_v": 5.26}, {"design_load_current_a": 0.301},
])
def test_controller_switch_refuses_unqualified_steady_envelope(bounds):
    board, _ = _standalone_controller()
    assert not _qualify(board, **bounds)


def test_controller_switch_does_not_infer_an_external_connection_is_passive():
    board, _ = _standalone_controller()
    assert not _qualify(board, contacts={})


@pytest.mark.parametrize("expander", [False, True], ids=["direct", "mcp23017"])
def test_indicator_connects_eight_independent_exports_and_three_rgb_controls(expander):
    board = _Assembly()
    board.add_expansion(_switch())
    ldo = board.add_expansion(expand_recipe(RecipeSelection(
        recipe="me6211-3v3@3", instance="controller_rail", sheets={"power": "POWER"},
        port_bindings={"input": "CTRL5", "output": "LOGIC3V3", "gnd": "GND"},
    )))
    output_nets = tuple(f"CH{index + 1}" for index in range(8))
    rgb_nets = ("RED_DRIVE", "GREEN_DRIVE", "BLUE_DRIVE")
    logical = CircuitRequirement(
        id="controller", role="mcu_core", family="attiny1604", exact_part="ATTINY1604-SSN", sheet="MCU",
        ports={"vdd": "LOGIC3V3", "gnd": "GND"}
        | {f"output_{index}": net for index, net in enumerate((*output_nets, *rgb_nets))},
    )
    definition = ATTINY1604_SSN_MINIMAL
    controller = board.add_expansion(expand_recipe(RecipeSelection(
        recipe=definition.recipe, instance="attiny", sheets={"mcu": "MCU"}, port_bindings=logical.ports,
        parameters={"gpio_expansion": "mcp23017"} if expander else {},
        pin_allocations=[] if expander else allocate_requirement_pins(definition, logical),
    )))
    rgb = board.add_lowering(CircuitRequirement(
        id="status", role="driver", family="common-anode-rgb-indicator", sheet="DISPLAY",
        exact_part="XL-1615RGBC-RF", parameters={"target_current_ma": 2.0},
        ports={"vdd_5v": "CTRL5", "gnd": "GND"} | dict(zip(("red", "green", "blue"), rgb_nets, strict=True)),
    ))
    connector = board.add_lowering(CircuitRequirement(
        id="outputs", role="connector", family="pin-header", exact_part="TSW-109-07-G-S", sheet="OUTPUTS",
        ports={f"pin{index}": net for index, net in enumerate((*output_nets, "GND"), 1)},
    ))[("connector", 0)]
    mcu = controller["mcu"]
    updi = controller["updi_header"]
    driver = controller["mcp23017"] if expander else mcu
    driver_pins = (*map(str, range(21, 29)), "1", "2", "3") if expander else (
        *map(str, range(2, 10)), "11", "12", "13",
    )
    exported = tuple(board.pads[(connector, str(index))] for index in range(1, 9))
    controlled = tuple(board.pads[(rgb[("base_resistor", index)], "1")] for index in range(3))
    assert exported == output_nets and controlled == rgb_nets
    assert {board.pads[(driver, pin)] for pin in driver_pins} == set((*exported, *controlled))
    assert board.pads[(connector, "9")] == "GND"
    assert board.pads[(mcu, "10")] == board.pads[(updi, "2")]
    assert board.pads[(updi, "2")] not in (*exported, *controlled, "CTRL5", "LOGIC3V3", "GND")
    if expander:
        assert board.pads[(mcu, "8")] == board.pads[(driver, "13")]  # PB1 / SDA
        assert board.pads[(mcu, "9")] == board.pads[(driver, "12")]  # PB0 / SCL
        assert board.pads[(driver, "9")] == board.pads[(mcu, "1")] == "LOGIC3V3"
    contacts = {(connector, str(index)): "passive-load" for index in range(1, 9)}
    contacts.update({(updi, "1"): "target-sense", (updi, "2"): "programmer-when-enabled"})
    controller_pads = {"supply": (mcu, "1"), "ground": (mcu, "14")}
    assert _qualify(board, contacts=contacts, **controller_pads)
    # A native RGB power leg bypassed to the raw host rail would bridge the boundary.
    common_pad = next(pad for pad, net in board.pads.items() if pad[0] == rgb[("rgb_led", 0)] and net == "CTRL5")
    board.pads[common_pad] = "HOST5"
    assert not _qualify(board, contacts=contacts, **controller_pads)
    board.pads[common_pad] = "CTRL5"
    board.pads[(ldo["regulator"], "3")] = "HOST5"
    assert not _qualify(board, contacts=contacts, **controller_pads)


def test_jnj_reference_cad_loads_without_overriding_original_bundle(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KICRAFT_EXTRA_PARTS_DIRS", raising=False)
    part = find_part("jnj-30101870-a3", tmp_path)
    original = find_part("jnj-ltjw0115w120-63mil-6500-7000k", tmp_path)
    assert part is not None and original is not None
    assert part.manifest.mpn == original.manifest.mpn
    assert part.manifest.footprint_name == "LED-3535-JNJ-30101870-A3"
    assert part.manifest.three_d_model == "unavailable"
