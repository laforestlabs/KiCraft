"""Hardware contract of the PCB-held TPSM63606RDLR reference."""

import shutil

import pytest
import sexpdata

from kicraft.design.models import Architecture, BOM, BomPart, CircuitRequirement, PinEndpoint, RecipeSelection, Sheet
from kicraft.design.recipes.models import RegisteredRecipe, ResolvedRecipeSelection
from kicraft.design.recipes.registry import expand_static_definition
from kicraft.design.recipes.resolver import (
    _converter_compatibility_diagnostics,
    qualified_converter_alternatives,
)
from kicraft.design.recipes.tpsm63606_power import TPSM63606_POWER
from kicraft.design.synthesis.symbol_pinout import lookup_pins
from kicraft.parts_library.loader import vendored_parts_dir
from kicraft.parts_library.manifest import footprint_file_path, load_manifest, verify_content_hash

_PORTS = {"input": "HOST_5V_RAW", "gnd": "GND", "output": "+3V3"}
_PIN_NAMES = dict(enumerate((
    "VIN1", "SW", "CBOOT", "RBOOT", "VLDOIN", "AGND", "VCC", "VOUT1", "VOUT2",
    "FB", "AGND", "RT", "PG", "EN/SYNC", "NC", "VIN2", "PGND", "PGND", "PGND", "PGND",
), start=1))


def test_land_pattern_preserves_all_numbered_package_terminals():
    part_dir = vendored_parts_dir() / "tpsm63606rdlr"
    manifest = load_manifest(part_dir)
    assert manifest.mpn == "TPSM63606RDLR"
    assert manifest.sourcing["lcsc"] == "C5219325"
    assert verify_content_hash(part_dir, manifest)
    pins = lookup_pins(f"{manifest.name}:{manifest.symbol_name}", all_units=True)["pins"]
    assert {int(pin["number"]): pin["name"] for pin in pins} == _PIN_NAMES

    footprint = sexpdata.loads(footprint_file_path(part_dir, manifest.footprint_name).read_text())

    def fields(entries):
        return {str(prop[0]): prop[1:] for prop in entries if isinstance(prop, list)}

    pads = [item for item in footprint if isinstance(item, list) and str(item[0]) == "pad"]
    assert sorted(int(pad[1]) for pad in pads) == list(_PIN_NAMES)
    side_y = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)
    expected = {
        1: ((-2, -2.175), (1.4, 0.5)), 8: ((-2, 2.125), (1.4, 0.5)),
        9: ((2, 2.125), (1.4, 0.5)), 16: ((2, -2.175), (1.4, 0.5)),
        **{i: ((-2.25, y), (0.9, 0.25)) for i, y in enumerate(side_y, 2)},
        **{i: ((2.25, y), (0.9, 0.25)) for i, y in enumerate(reversed(side_y), 10)},
        **{i: ((0, y), (1.58, 0.875)) for i, y in enumerate((-1.613, -0.538, 0.538, 1.613), 17)},
    }
    for pad in pads:
        properties = fields(pad[4:])
        at, size = expected[int(pad[1])]
        assert properties["at"][:2] == list(at)
        assert properties["size"] == list(size)
        assert properties["layers"] == ["F.Cu", "F.Paste", "F.Mask"]
    assert fields(footprint)["solder_paste_margin"] == [-0.025]


@pytest.fixture
def expanded():
    definition = TPSM63606_POWER
    selection = RecipeSelection(
        recipe=definition.recipe, instance="host_converter", sheets={"power": "POWER"},
        requirement_ids=["buck"], port_bindings=_PORTS,
    )
    return expand_static_definition(definition, ResolvedRecipeSelection(
        selection=selection, parameters=definition.parameter_defaults,
    ))


def test_expanded_power_path_has_no_jumper_or_raw_inlet_bypass(expanded):
    parts = {}
    for part in expanded.parts:
        parts.setdefault(part.recipe_role, []).append(part)
    nets = {(pin.ref, pin.pin): row.net_name for row in expanded.connections for pin in row.endpoints}
    nc = {(pin.ref, pin.pin) for pin in expanded.no_connect_pins}

    def pins(role, idx=0):
        ref = parts[role][idx].ref
        return {n: net for (owner, n), net in nets.items() if owner == ref}

    regulator = pins("regulator")
    protected = regulator["1"]
    enable = regulator["14"]
    assert protected not in set(_PORTS.values())
    assert {pin for pin, net in nets.items() if net == _PORTS["input"]} == {
        (parts["reverse_mosfet"][0].ref, p) for p in ("5", "6", "7", "8", "9")
    }
    assert pins("reverse_mosfet") == {
        **dict.fromkeys(("1", "2", "3"), protected), "4": "GND",
        **dict.fromkeys(("5", "6", "7", "8", "9"), _PORTS["input"]),
    }
    assert pins("protected_bleed") == {"1": protected, "2": "GND"}
    assert pins("enable_jumper") == {"1": protected, "2": pins("enable_high")["1"]}
    assert pins("enable_high")["2"] == enable
    assert pins("enable_low") == {"1": enable, "2": "GND"}
    assert {pin for pin, net in nets.items() if net == enable} == {
        (parts[role][0].ref, pin)
        for role, pin in (("regulator", "14"), ("enable_high", "2"), ("enable_low", "1"))
    }
    assert regulator["16"] == protected
    assert all(regulator[p] == "+3V3" for p in ("5", "8", "9"))
    assert all(regulator[p] == "GND" for p in ("6", "11", "17", "18", "19", "20"))
    assert pins("boot_link") == {"1": regulator["3"], "2": regulator["4"]}
    assert pins("frequency") == {"1": regulator["12"], "2": "GND"}
    assert pins("feedback_low") == {"1": regulator["10"], "2": "GND"}
    assert pins("feedback_high") == pins("feedforward") == {"1": "+3V3", "2": regulator["10"]}
    assert nc == {(parts["regulator"][0].ref, p) for p in ("2", "7", "13", "15")} | {
        (parts["output_connector"][0].ref, p) for p in ("3", "4")
    }
    for role, rail, mpn in (
        ("cin1", protected, "GRM32ER71H106KA12L"), ("cin2", protected, "GRM32ER71H106KA12L"),
        ("cout1", "+3V3", "GRM32EC81C476ME15L"), ("cout2", "+3V3", "GRM32EC81C476ME15L"),
    ):
        assert len(parts[role]) == 2
        for idx, cap in enumerate(parts[role]):
            assert cap.mpn == mpn
            assert pins(role, idx) == {"1": rail, "2": "GND"}
    assert pins("input_bulk") == {"1": protected, "2": "GND"}
    assert pins("indicator_resistor") == {"1": "+3V3", "2": pins("output_indicator")["2"]}
    assert pins("output_indicator")["1"] == "GND"
    assert pins("output_connector") == {"1": "+3V3", "2": "GND"}
    connector = parts["output_connector"][0]
    assert connector.mpn == "B4B-XH-A(LF)(SN)"
    assert {p.mpn: p.quantity for p in connector.accessories} == {"XHP-4": 1, "SXH-001T-P0.6": 2}
    assert "pcb_release_hold" in expanded.ownership.assertions

@pytest.mark.skipif(shutil.which("kicad-cli") is None, reason="needs native KiCad")
def test_reference_schematic_is_erc_clean_and_matches_the_rated_path(tmp_path, expanded):
    from kicraft.design.synthesis.emitter import emit_schematic
    from kicraft.design.synthesis.validation import check_erc, check_netlist_faithfulness

    architecture = Architecture(
        sheets=[Sheet(name="POWER", stem="POWER", function="5 V to 3.3 V")],
        power_nets=list(_PORTS.values()), inter_sheet_nets=[],
    )
    source = BomPart(
        ref="J99", value="5 V host", symbol="Connector_Generic:Conn_01x02",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical", sheet="POWER",
    )
    source_pins = {_PORTS["input"]: "1", _PORTS["gnd"]: "2"}
    for connection in expanded.connections:
        if connection.net_name in source_pins:
            connection.endpoints.append(PinEndpoint(ref=source.ref, pin=source_pins[connection.net_name]))
    bom = BOM(
        parts=[*expanded.parts, source], connections=expanded.connections,
        no_connect_pins=expanded.no_connect_pins, recipe_ownership=[expanded.ownership],
    )
    emit_schematic(tmp_path, "REFBUCK", architecture, bom)
    for result in (
        check_erc(tmp_path, "REFBUCK"),
        check_netlist_faithfulness(tmp_path, "REFBUCK", bom),
    ):
        assert result.ok, (result.message, result.offenders)


@pytest.mark.parametrize(("input_v", "amps", "reason"), [
    (4.75, 3.0, None),
    (5.25, 3.0, None),
    (5.0, 3.01, "requested current 3.01 A exceeds 3 A"),
    (4.74, 3.0, "input 4.74 V outside"),
    (5.26, 3.0, "input 5.26 V outside"),
    (-5.25, 3.0, "input -5.25 V outside"),
])
def test_compatibility_checks_bound_output_current_and_operating_polarity(input_v, amps, reason):
    requirement = CircuitRequirement.model_validate({
        "id": "buck", "sheet": "POWER", "role": "regulator", "family": TPSM63606_POWER.family,
        "ports": _PORTS,
        "obligations": [{
            "kind": "quantitative", "original_obligation_id": "external_load", "quantity": "output current",
            "relation": "minimum", "value": amps, "unit": "A",
        }],
    })
    architecture = Architecture.model_validate({
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": list(_PORTS.values()), "inter_sheet_nets": [],
        "rail_voltages": {_PORTS["input"]: input_v, _PORTS["output"]: 3.3},
        "requirements": [requirement],
    })
    diagnostics = _converter_compatibility_diagnostics(TPSM63606_POWER, requirement, architecture, ())
    if reason:
        assert diagnostics[0].code == "incompatible_converter"
        assert any(reason in item for item in diagnostics[0].evidence)
    else:
        assert not diagnostics
        assert not qualified_converter_alternatives(
            (RegisteredRecipe(TPSM63606_POWER),), input_v=input_v, output_v=3.3,
            bound_ports=dict.fromkeys(_PORTS, "power"), obligations=requirement.obligations,
        )
