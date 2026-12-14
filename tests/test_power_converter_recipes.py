"""Focused structural tests for reviewed converter recipes.

These exercise recipe topology before artifact-level electrical observers inspect a routed board.
"""

from __future__ import annotations

import pytest

from kicraft.design.models import RecipeSelection
from kicraft.design.recipes import expand_recipe
from kicraft.design.recipes.registry import get_recipe
from kicraft.design.recipes.wave_b_power import enable_control_max_voltage
from kicraft.design.recipes.resolver import resolve_architecture_recipes


def _endpoint_nets(expansion):
    return {
        (endpoint.ref, endpoint.pin): connection.net_name
        for connection in expansion.connections
        for endpoint in connection.endpoints
    }


@pytest.mark.parametrize(
    ("quantity", "relation", "value", "unit", "blocked"),
    [
        ("output current", "equal", 1.0, "A", False),
        ("output current", "minimum", 1001, "mA", True),
        ("3.3 V supply current capacity", "minimum", 1.5, "A", True),
        ("output current", "maximum", 2.0, "A", False),
        ("input current", "equal", 2.0, "A", False),
        ("inductor current", "equal", 2.0, "A", False),
        ("output current per channel", "equal", 2.0, "A", False),
    ],
)
def test_recipe_output_current_uses_owned_typed_load_only(quantity, relation, value, unit, blocked):
    requirement = {
        "id": "reg", "sheet": "POWER", "role": "regulator",
        "family": "ap63203-3v3", "exact_part": "AP63203WU-7",
        "ports": {"input": "VIN", "output": "VOUT", "gnd": "GND"},
        "obligations": [{
            "kind": "quantitative", "original_obligation_id": "load-current",
            "quantity": quantity, "relation": relation, "value": value, "unit": unit,
        }],
    }
    architecture = {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"],
        "inter_sheet_nets": [],
        "requirements": [requirement],
    }
    result = resolve_architecture_recipes(architecture)
    errors = [d for d in result.blocking if d.code == "recipe_output_current_exceeded"]
    assert bool(errors) is blocked
    if blocked:
        assert errors[0].requirement_id == "reg"
        assert "obligation=load-current" in errors[0].evidence
        assert "rated_output_current_a=1" in errors[0].evidence
        assert not result.selections
    else:
        assert any(row.recipe == "ap63203-3v3@2" for row in result.selections)


@pytest.mark.parametrize(("maximum", "blocked"), [(1.0, False), (1.1, True)])
def test_recipe_output_current_range_uses_upper_requested_load(maximum, blocked):
    architecture = {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"],
        "inter_sheet_nets": [],
        "requirements": [{
            "id": "reg", "sheet": "POWER", "role": "regulator",
            "family": "ap63203-3v3",
            "ports": {"input": "VIN", "output": "VOUT", "gnd": "GND"},
            "obligations": [{
                "kind": "quantitative", "original_obligation_id": "load-range",
                "quantity": "load current", "relation": "range",
                "minimum": 0, "maximum": maximum, "unit": "A",
            }],
        }],
    }
    result = resolve_architecture_recipes(architecture)
    assert any(d.code == "recipe_output_current_exceeded" for d in result.blocking) is blocked


@pytest.mark.parametrize(("family", "recipe", "limit_a"), [
    ("tps54331-adjustable", "tps54331-adjustable@5", 0.5),
    ("ams1117-3v3", "ams1117-3v3@3", 0.25),
    ("mcp1700-3v3", "mcp1700-3v3@3", 0.075),
    ("me6211-3v3", "me6211-3v3@3", 0.05),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_3v3_composition_respects_load_boundary(family, recipe, limit_a, blocked):
    load_a = limit_a + 0.001 if blocked else limit_a
    architecture = {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"],
        "inter_sheet_nets": [],
        "requirements": [{
            "id": "reg", "sheet": "POWER", "role": "regulator",
            "family": family,
            "ports": {"input": "VIN", "output": "VOUT", "gnd": "GND"},
            "obligations": [{
                "kind": "quantitative", "original_obligation_id": "load-current",
                "quantity": "output current", "relation": "minimum",
                "value": load_a, "unit": "A",
            }],
        }],
    }
    result = resolve_architecture_recipes(architecture)
    assert any(d.code == "recipe_output_current_exceeded" for d in result.blocking) is blocked
    if not blocked:
        assert any(s.recipe == recipe for s in result.selections)


def test_tps54331_3v3_feedback_tolerance_stays_within_c3_supply_range():
    definition = get_recipe("tps54331-adjustable@5")
    parts = {part.role: part for part in definition.parts}
    top = float(parts["feedback_top"].value.split("k", 1)[0])
    bottom = float(parts["feedback_bottom"].value.split("k", 1)[0])
    low = 0.772 * (1 + top * 0.99 / (bottom * 1.01))
    high = 0.828 * (1 + top * 1.01 / (bottom * 0.99))
    assert 3.0 <= low < high <= 3.6

def _assert_tps54331_buck_topology(definition) -> None:
    """Validate topology from pins, not recipe/rail naming prose."""
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in definition.pins}

    assert pins[("converter", 0, "2")] == "input"
    assert pins[("converter", 0, "7")] == pins[("converter", 0, "9")] == "gnd"
    assert pins[("converter", 0, "8")] == pins[("inductor", 0, "1")] == "switch"
    # Device:D_Schottky pin 1 is cathode, so this is the required SW-cathode/GND-anode
    # freewheel orientation for the non-synchronous buck.
    assert pins[("catch_diode", 0, "1")] == "switch"
    assert pins[("catch_diode", 0, "2")] == "gnd"
    assert pins[("inductor", 0, "2")] == pins[("feedback_top", 0, "1")] == "output"
    assert pins[("feedback_top", 0, "2")] == pins[("feedback_bottom", 0, "1")] == pins[("converter", 0, "5")] == "feedback"
    assert pins[("feedback_bottom", 0, "2")] == "gnd"
    assert pins[("converter", 0, "1")] == pins[("bootstrap_cap", 0, "1")] == "bootstrap"
    assert pins[("bootstrap_cap", 0, "2")] == "switch"
    assert pins[("converter", 0, "6")] == pins[("comp_resistor", 0, "1")] == pins[("comp_hf_capacitor", 0, "1")] == "compensation"
    assert pins[("comp_resistor", 0, "2")] == pins[("comp_capacitor", 0, "1")] == "comp_rc"
    assert pins[("comp_capacitor", 0, "2")] == pins[("comp_hf_capacitor", 0, "2")] == "gnd"
    # Shunt fitted means OFF; the unpopulated shunt leaves EN floating for the IC's
    # internal pull-up.  It is never a VIN-to-EN raw high-voltage strap.
    assert pins[("converter", 0, "3")] == pins[("enable_jumper", 0, "1")] == "enable"
    assert pins[("enable_jumper", 0, "2")] == "gnd"


@pytest.mark.parametrize("recipe", ("tps54331-adjustable@5", "tps54331-12v-1a@3"))
def test_tps54331_recipes_have_complete_buck_and_safe_enable_topology(recipe):
    definition = get_recipe(recipe)
    _assert_tps54331_buck_topology(definition)

    enabled_expansion = expand_recipe(
        RecipeSelection(
            recipe=recipe,
            instance="regulated",
            sheets={"power": "POWER"},
            parameters={"enable_control": True},
            port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
        )
    )
    nets = _endpoint_nets(enabled_expansion)
    converter = next(part for part in enabled_expansion.parts if part.recipe_role == "converter")
    assert nets[(converter.ref, "2")] == "VIN"
    assert nets[(converter.ref, "7")] == nets[(converter.ref, "9")] == "GND"
    assert nets[(converter.ref, "3")].startswith("__KICRAFT_RECIPE__")

    default_expansion = expand_recipe(
        RecipeSelection(
            recipe=recipe,
            instance="default",
            sheets={"power": "POWER"},
            port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
        )
    )
    default_converter = next(
        part for part in default_expansion.parts if part.recipe_role == "converter"
    )
    assert (default_converter.ref, "3") in {
        (pin.ref, pin.pin) for pin in default_expansion.no_connect_pins
    }
    assert not any(part.recipe_role == "enable_jumper" for part in default_expansion.parts)


@pytest.mark.parametrize("recipe", ("tps54331-adjustable@5", "tps54331-3v3-shunt-controls@4"))
def test_tps54331_3v3_uses_rated_c0g_compensation_and_x7r_power_caps(recipe):
    supports = {part.role: part for part in get_recipe(recipe).parts}
    for role, mpn, rating in (
        ("input_hf_cap", "GCM188R71H103KA37D", "10nF 50V X7R"),
        ("softstart_cap", "GCM188R71H103KA37D", "10nF 50V X7R"),
        ("comp_capacitor", "GRM1885C1H682JA01D", "6.8nF 50V C0G"),
        ("comp_hf_capacitor", "GRM1885C1H391JA01D", "390pF 50V C0G"),
    ):
        assert supports[role].mpn == mpn
        assert supports[role].value == f"{rating}, {mpn}"
        assert supports[role].footprint == "Capacitor_SMD:C_0603_1608Metric"
        assert supports[role].datasheet
    for role in ("input_cap", "output_cap"):
        assert supports[role].quantity == 2
        assert supports[role].mpn == "C3225X7R1H226M250AC"


@pytest.mark.parametrize("recipe", (
    "tps54331-adjustable@5", "tps54331-3v3-shunt-controls@4", "tps54331-12v-1a@3",
))
def test_tps54331_dda_assembly_land_keeps_no_vip_thermal_path(recipe):
    from pathlib import Path
    from types import SimpleNamespace

    from kicraft.design.models import BOM
    from kicraft.design.part_identity import physical_inventory_record
    from kicraft.design.synthesis.autoplacer import canonical_recipe_thermal_requirements
    from kicraft.parts_library.manifest import load_manifest, verify_content_hash

    selection = RecipeSelection(recipe=recipe, instance="buck", sheets={"power": "POWER"},
                                port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"})
    expanded = expand_recipe(selection)
    part = next(p for p in expanded.parts if p.recipe_role == "converter")
    assert part.mpn == "TPS54331DDAR"
    record = physical_inventory_record(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint)
    assert record is not None and record.contacts == tuple(str(i) for i in range(1, 10))
    library, footprint = part.footprint.split(":")
    path = Path(__file__).resolve().parents[1] / "kicraft" / "parts_library" / library
    manifest = load_manifest(path)
    assert manifest.footprint_name == footprint and verify_content_hash(path, manifest)
    text = (path / f"{library}.pretty" / f"{footprint}.kicad_mod").read_text()
    assert "(drill " not in text
    assert '(pad "9" smd rect (at 0 0) (size 4.89 2.94)' in text
    assert '(size 3.00 2.13) (layers "F.Mask" "F.Paste")' in text
    bom = BOM(parts=expanded.parts, connections=expanded.connections,
              recipe_ownership=[expanded.ownership])
    assert canonical_recipe_thermal_requirements(
        SimpleNamespace(recipe_selections=[expanded.selection]), bom
    ) == [{
        "owner_ref": part.ref, "ground_pins": ["7", "9"], "outer_copper_oz": 1.0,
        "ground_layers": ["F.Cu", "B.Cu"], "local_radius_mm": 4.0,
        "minimum_local_ground_area_mm2": 4.0, "connected_ground_spreading": True,
    }]


def test_tps54331_momentary_reset_and_disable_shunt_share_only_local_enable():
    selection = RecipeSelection(
        recipe="tps54331-3v3-shunt-controls@4", instance="controls", sheets={"power": "POWER"},
        parameters={"enable_control": True, "reset_control": True},
        port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
    )
    definition = get_recipe(selection.recipe)
    assert definition.rated_output_current_a == 0.5
    assert next(row for row in definition.ports if row.name == "input").supply_voltage_range_v == (18, 28)
    expansion = expand_recipe(selection)
    nets = _endpoint_nets(expansion)
    parts = {part.recipe_role: part for part in expansion.parts}
    en = nets[parts["converter"].ref, "3"]
    assert en not in {"VIN", "VOUT", "GND"}
    for role in ("enable_jumper", "reset_button", "enable_bias_bottom"):
        assert nets[parts[role].ref, "1"] == en
        assert nets[parts[role].ref, "2"] == "GND"
    assert [accessory.mpn for accessory in parts["enable_jumper"].accessories] == ["SNT-100-BL-G"]
    top = [part for part in expansion.parts if part.recipe_role == "enable_bias_top"]
    assert len(top) == 3
    assert {part.mpn for part in top} == {"0603WAF1002T5E"}
    assert parts["enable_bias_bottom"].mpn == "0603WAF5901T5E"
    assert [nets[part.ref, "1"] for part in top] == ["VIN", nets[top[0].ref, "2"], nets[top[1].ref, "2"]]
    assert nets[top[-1].ref, "2"] == en
    with pytest.raises(ValueError, match="enable"):
        expand_recipe(selection.model_copy(update={
            "port_bindings": {**selection.port_bindings, "enable": "VOUT"},
        }))


def test_tps54331_12v_feedback_math_is_connected_and_exact_nominally():
    definition = get_recipe("tps54331-12v-1a@3")
    parts = {part.role: part for part in definition.parts}
    r_top = float(parts["feedback_top"].value.split("k", 1)[0]) * 1_000
    r_bottom = float(parts["feedback_bottom"].value.split("k", 1)[0]) * 1_000
    assert 0.8 * (1 + r_top / r_bottom) == pytest.approx(12.0)
    _assert_tps54331_buck_topology(definition)



def test_enable_control_voltage_limits_are_part_specific():
    # AP6320x documents EN as a high-voltage input; TPS54331 does not.
    assert enable_control_max_voltage("ap63203-3v3@2") == 32.0
    assert enable_control_max_voltage("ap63205-5v@3") == 32.0
    assert enable_control_max_voltage("tps54331-adjustable@5") == 6.0
    assert enable_control_max_voltage("tps54331-12v-1a@3") == 6.0
    assert enable_control_max_voltage("lm2577t-adj-12v-boost@2") == 18.0

    assert enable_control_max_voltage("tps61088-2s-12v-1a@2") == 18.0
    assert enable_control_max_voltage("tps61088-host5-12v-1a@2") == 18.0

def _assert_lm2577_fault_limited_boost_topology(definition) -> None:
    """Validate boost, feedback and external fault limiting from connected pins."""
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in definition.pins}

    assert all(
        pins[("current_limiter", 0, str(pin))] == "protected_input"
        for pin in range(4, 9)
    )
    assert pins[("current_limiter", 0, "17")] == pins[("efuse_ilim", 0, "1")] == "ilim"
    assert pins[("efuse_ilim", 0, "2")] == "gnd"
    assert pins[("current_limiter", 0, "21")] == "gnd"
    assert pins[("converter", 0, "5")] == pins[("inductor", 0, "1")] == "protected_input"
    assert pins[("inductor", 0, "2")] == pins[("converter", 0, "4")] == "switch"
    # Device:D_Schottky pin 2 is anode and pin 1 cathode.
    assert pins[("boost_diode", 0, "2")] == "switch"
    assert pins[("boost_diode", 0, "1")] == pins[("output_cap", 0, "1")] == "output"
    assert pins[("output_cap", 0, "2")] == pins[("converter", 0, "3")] == "gnd"
    assert (
        pins[("feedback_top_a", 0, "1")]
        == pins[("output_cap", 0, "1")]
        == "output"
    )
    assert pins[("feedback_top_a", 0, "2")] == pins[("feedback_top_b", 0, "1")]
    assert pins[("feedback_top_b", 0, "2")] == pins[("feedback_bottom", 0, "1")] == pins[("converter", 0, "2")] == "feedback"
    assert pins[("feedback_bottom", 0, "2")] == "gnd"


@pytest.mark.parametrize(
    "recipe",
    ("lm2577t-adj-12v-boost@2", "lm2577t-adj-2s-12v-boost@2"),
)
def test_lm2577_12v_recipes_are_boost_and_fault_limited(recipe):
    definition = get_recipe(recipe)
    _assert_lm2577_fault_limited_boost_topology(definition)

    expansion = expand_recipe(
        RecipeSelection(
            recipe=recipe,
            instance="boost",
            sheets={"power": "POWER"},
            port_bindings={"input": "SOURCE", "output": "LOAD", "gnd": "RETURN"},
        )
    )
    nets = _endpoint_nets(expansion)
    refs = {part.recipe_role: part.ref for part in expansion.parts}
    # The published source must feed the protection device, not an orphaned
    # private rail that leaves an otherwise complete boost circuit unpowered.
    assert all(nets[refs["current_limiter"], str(pin)] == "SOURCE" for pin in range(9, 14))
    assert nets[refs["input_bulk_cap"], "1"] == "SOURCE"
    assert nets[refs["efuse_input_bypass"], "1"] == "SOURCE"
    protected = nets[refs["converter"], "5"]
    assert protected == nets[refs["current_limiter"], "4"]
    assert protected != "SOURCE"
    assert nets[refs["protected_bulk_cap"], "1"] == protected
    assert nets[refs["protected_bypass"], "1"] == protected
    assert nets[refs["protected_bulk_cap"], "2"] == "RETURN"
    assert nets[refs["protected_bypass"], "2"] == "RETURN"




def _assert_tps61088_protected_boost_topology(definition) -> None:
    """Check the actual synchronous boost, feedback and connector-short path."""
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in definition.pins}

    assert all(pins[("converter", 0, str(pin))] == "switch" for pin in range(4, 8))
    assert pins[("inductor", 0, "1")] == pins[("converter", 0, "9")] == "input"
    assert pins[("inductor", 0, "2")] == "switch"
    assert all(
        pins[("converter", 0, str(pin))] == "boost_output" for pin in range(14, 17)
    )
    assert all(
        pins[("output_limiter", 0, str(pin))] == "boost_output" for pin in range(9, 14)
    )
    assert all(
        pins[("output_limiter", 0, str(pin))] == "output" for pin in range(4, 9)
    )
    assert pins[("output_limiter", 0, "21")] == "gnd"
    assert pins[("converter", 0, "17")] == pins[("feedback_bottom", 0, "1")] == "feedback"
    assert pins[("feedback_top_a", 0, "1")] == "boost_output"
    assert pins[("feedback_top_a", 0, "2")] == pins[("feedback_top_b", 0, "1")]
    assert pins[("feedback_top_b", 0, "2")] == pins[("feedback_bottom", 0, "1")]
    assert pins[("feedback_bottom", 0, "2")] == "gnd"
    assert pins[("converter", 0, "8")] == pins[("bootstrap_cap", 0, "1")] == "bootstrap"
    assert pins[("bootstrap_cap", 0, "2")] == "switch"
    assert pins[("converter", 0, "3")] == pins[("frequency_resistor", 0, "1")]
    assert pins[("frequency_resistor", 0, "2")] == "switch"
    assert pins[("converter", 0, "19")] == pins[("switch_limit", 0, "1")] == "ilim"
    assert pins[("switch_limit", 0, "2")] == "gnd"
    assert pins[("output_limiter", 0, "17")] == pins[("efuse_ilim_resistor", 0, "1")]
    assert pins[("efuse_ilim_resistor", 0, "2")] == "gnd"


@pytest.mark.parametrize(
    "recipe",
    ("tps61088-2s-12v-1a@2", "tps61088-host5-12v-1a@2"),
)
def test_tps61088_recipes_are_feedback_regulated_and_output_short_protected(recipe):
    definition = get_recipe(recipe)
    assert definition.rated_output_current_a == 1.0
    _assert_tps61088_protected_boost_topology(definition)

    parts = {part.role: part for part in definition.parts}
    assert 1.204 * (1 + (499_000 + 3_160) / 56_000) == pytest.approx(12.00044)
    assert parts["switch_limit"].mpn == "RC0603FR-07100KL"  # TI's characterized 100 kΩ point
    pins = {(pin.role, pin.pin): pin.net for pin in definition.pins if pin.index == 0}
    assert all(pins["converter", str(pin)] == "gnd" for pin in (11, 12, 13))
    assert pins["efuse_input_bypass", "1"] == pins["output_limiter", "9"]
    assert pins["efuse_input_bypass", "2"] == "gnd"




@pytest.mark.parametrize("recipe", ("tps61088-2s-12v-1a@2", "tps61088-host5-12v-1a@2"))
def test_feedback_regulated_boost_satisfies_architecture_and_bom_class(recipe):
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.stage_semantics import _architecture_obligation_family_mismatch
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    ports = {"input": "VIN", "output": "VOUT", "gnd": "GND"}
    selection = RecipeSelection(
        recipe=recipe, instance="boost", sheets={"power": "POWER"},
        requirement_ids=["boost"], port_bindings=ports,
    )
    architecture = Architecture.model_validate({
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "Regulated output"}],
        "power_nets": list(ports.values()), "inter_sheet_nets": [],
        "recipe_selections": [selection],
        "requirements": [{
            "id": "boost", "sheet": "POWER", "role": "regulator",
            "family": get_recipe(recipe).family, "exact_part": "TPS61088RHLR", "ports": ports,
            "obligations": [{"kind": "physical", "original_obligation_id": "regulator",
                             "component_class": "voltage-regulator"}],
        }],
    })
    candidate = architecture.model_dump(mode="json")
    assert not _architecture_obligation_family_mismatch(candidate)
    candidate["requirements"][0]["obligations"][0]["component_class"] = "jumper"
    assert _architecture_obligation_family_mismatch(candidate)

    expanded = expand_recipe(selection)
    bom = BOM(parts=expanded.parts, connections=expanded.connections,
              no_connect_pins=expanded.no_connect_pins, recipe_ownership=[expanded.ownership])
    assert check_requirement_physical_realization(architecture, bom).ok
    converter = next(part for part in bom.parts if part.recipe_role == "converter")
    converter.mpn = "TPS61088RHLR-X"
    assert not check_requirement_physical_realization(architecture, bom).ok


@pytest.mark.parametrize("recipe", ("tps552892-12v-2a@2", "tps552892-5v-2a@2"))
def test_tps552892_expansion_has_delivered_kelvin_sense_and_four_switch_path(recipe):
    """Check the production expansion, including its scoped internal nets."""
    expansion = expand_recipe(
        RecipeSelection(
            recipe=recipe,
            instance="regulated",
            sheets={"power": "POWER"},
            port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
        )
    )
    nets = _endpoint_nets(expansion)
    parts = {part.recipe_role: part for part in expansion.parts}
    refs = {role: part.ref for role, part in parts.items()}
    output_caps = [
        part for part in expansion.parts if part.recipe_role == "output_cap"
    ]
    input_caps = [
        part for part in expansion.parts if part.recipe_role == "input_cap"
    ]
    converter = refs["converter"]
    raw, isp, isn = (nets[(converter, pin)] for pin in ("11", "12", "13"))

    assert nets[(converter, "7")] == "VIN"
    assert nets[(converter, "8")] == nets[(refs["inductor"], "1")]
    assert nets[(converter, "10")] == nets[(refs["inductor"], "2")]
    assert len({raw, isp, isn, "VOUT"}) == 4
    assert raw == nets[(refs["sense_resistor"], "1")]
    assert nets[(refs["sense_resistor"], "2")] == "VOUT"
    assert nets[(refs["sense_positive_filter"], "1")] == raw
    assert nets[(refs["sense_positive_filter"], "2")] == isp
    assert nets[(refs["sense_negative_filter"], "1")] == "VOUT"
    assert nets[(refs["sense_negative_filter"], "2")] == isn
    assert nets[(refs["sense_filter_cap"], "1")] == isp
    assert nets[(refs["sense_filter_cap"], "2")] == isn
    assert nets[(refs["feedback_top"], "1")] == "VOUT"
    assert (
        nets[(refs["feedback_top"], "2")]
        == nets[(refs["feedback_bottom"], "1")]
        == nets[(converter, "14")]
    )
    assert nets[(refs["feedback_bottom"], "2")] == "GND"
    assert all(nets[(part.ref, "1")] == raw and nets[(part.ref, "2")] == "GND"
               for part in output_caps)
    assert all(nets[(part.ref, "1")] == "VIN" and nets[(part.ref, "2")] == "GND"
               for part in input_caps)
    connected_converter_pins = {
        endpoint.pin
        for connection in expansion.connections
        for endpoint in connection.endpoints
        if endpoint.ref == converter
    }
    connected_converter_pins.update(
        endpoint.pin for endpoint in expansion.no_connect_pins if endpoint.ref == converter
    )
    assert connected_converter_pins == {str(pin) for pin in range(1, 22)}

    owned_internal_nets = set(expansion.ownership.internal_nets)
    for net in (
        "enable",
        "frequency",
        "sw1",
        "sw2",
        "output_raw",
        "feedback",
        "compensation",
        "comp_rc",
        "boot1",
        "boot2",
        "vcc",
        "isp",
        "isn",
    ):
        assert any(scoped.endswith(f"__{net}") for scoped in owned_internal_nets)
    assert (converter, "3") in {
        (endpoint.ref, endpoint.pin) for endpoint in expansion.no_connect_pins
    }
    assert (converter, "4") in {
        (endpoint.ref, endpoint.pin) for endpoint in expansion.no_connect_pins
    }
    assert (converter, "16") in {
        (endpoint.ref, endpoint.pin) for endpoint in expansion.no_connect_pins
    }
    assert all(part.recipe_role != "soft_start" for part in expansion.parts)

    assert nets[(converter, "18")].endswith("__vcc")
    assert nets[(converter, "2")] == nets[(converter, "18")]
    assert nets[(refs["vcc_cap"], "1")] == nets[(converter, "18")]
    assert (converter, "21") in {
        (endpoint.ref, endpoint.pin) for endpoint in expansion.no_connect_pins
    }


def _assert_tps552892_independent_shunt_picks(recipe):
    import pcbnew

    from kicraft.server.circuit_catalog import BOARD, PROJECTS

    board = pcbnew.LoadBoard(str(PROJECTS / recipe / BOARD))
    board.BuildConnectivity()
    connectivity = board.GetConnectivity()
    assert connectivity.GetUnconnectedCount(False) == 0
    shunt = board.FindFootprintByReference("R3")
    high, low = (shunt.FindPadByNumber(number) for number in ("1", "2"))
    power, isp = sorted(connectivity.GetConnectedTracks(high), key=lambda t: -t.GetWidth())
    assert pcbnew.ToMM(power.GetWidth()) >= 1.5
    isn, feedback = connectivity.GetConnectedTracks(low)
    for pad, opposite, tracks in ((high, low, (isp,)), (low, high, (isn, feedback))):
        pad_x, pad_y = pad.GetPosition()
        opposite_x, opposite_y = opposite.GetPosition()
        for track in tracks:
            # The route must depart the land toward the resistor body.
            x, y = next(pos for pos in (track.GetStart(), track.GetEnd()) if not pad.HitTest(pos))
            assert (x - pad_x) * (opposite_x - pad_x) + (y - pad_y) * (opposite_y - pad_y) > 0

    # A bottom power via touching a same-net sense trace can pass DRC but
    # defeat Kelvin sensing. Each cut must disconnect one additional branch.
    for expected, track in enumerate((isp, isn, feedback), 1):
        board.Remove(track)
        board.BuildConnectivity()
        connectivity.RecalculateRatsnest()
        assert connectivity.GetUnconnectedCount(False) == expected


@pytest.mark.parametrize("recipe", ("tps552892-12v-2a@2", "tps552892-5v-2a@2"))
def test_tps552892_reference_shunt_taps_are_independent(recipe):
    from importlib.util import find_spec
    import subprocess
    import sys

    if find_spec("pcbnew") is None:
        pytest.skip("KiCad Python bindings not available")
    # Isolate the native ratsnest mutations, including SWIG object ownership.
    result = subprocess.run(
        [sys.executable, "-c",
         "import runpy,sys; runpy.run_path(sys.argv[1])"
         "['_assert_tps552892_independent_shunt_picks'](sys.argv[2])",
         __file__, recipe],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("recipe", ("tps552892-12v-2a@2", "tps552892-5v-2a@2"))
def test_tps552892_production_expansion_rejects_unbound_delivered_output(recipe):
    with pytest.raises(ValueError, match=r"port bindings mismatch.*output"):
        expand_recipe(
            RecipeSelection(
                recipe=recipe,
                instance="missing-output",
                sheets={"power": "POWER"},
                port_bindings={"input": "VIN", "gnd": "GND"},
            )
        )


def _tps552892_polarity_bom(recipe="tps552892-5v-2a@2"):
    from kicraft.design.models import BOM

    expansion = expand_recipe(
        RecipeSelection(
            recipe=recipe, instance="polarity", sheets={"power": "POWER"},
            port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
        )
    )
    return BOM(
        parts=expansion.parts, arrays=[], connections=expansion.connections,
        no_connect_pins=expansion.no_connect_pins, recipe_ownership=[expansion.ownership],
    )


@pytest.mark.parametrize("recipe", ("tps552892-5v-2a@2", "tps552892-12v-2a@2"))
def test_tps552892_internal_bias_has_correct_power_pin_polarity(recipe):
    from kicraft.design.synthesis.validation import check_power_pin_polarity

    result = check_power_pin_polarity(_tps552892_polarity_bom(recipe))
    assert result.ok, result.offenders


@pytest.mark.parametrize(
    ("pin", "net"),
    [("18", "GND"), ("7", "GND"), ("17", "VIN"), ("21", "-5V")],
)
def test_tps552892_mode_role_does_not_excuse_reversed_real_supplies(pin, net):
    from kicraft.design.models import BOM
    from kicraft.design.synthesis.validation import check_power_pin_polarity

    bom = _tps552892_polarity_bom()
    converter = next(part for part in bom.parts if part.recipe_role == "converter")
    payload = bom.model_dump(mode="json")
    for connection in payload["connections"]:
        connection["endpoints"] = [
            endpoint for endpoint in connection["endpoints"]
            if (endpoint["ref"], endpoint["pin"]) != (converter.ref, pin)
        ]
    payload["connections"] = [
        connection for connection in payload["connections"] if connection["endpoints"]
    ]
    target = next(
        (connection for connection in payload["connections"] if connection["net_name"] == net),
        None,
    )
    if target is None:
        target = {"sheet": converter.sheet, "net_name": net, "endpoints": []}
        payload["connections"].append(target)
    target["endpoints"].append({"ref": converter.ref, "pin": pin})
    result = check_power_pin_polarity(BOM.model_validate(payload))
    assert not result.ok


@pytest.mark.parametrize(
    ("field", "value"),
    [("mpn", "TPS552892WRONG"), ("footprint", "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm")],
)
def test_extvcc_mode_requires_exact_reviewed_device_and_package(field, value):
    from kicraft.design.models import PinEndpoint
    from kicraft.design.synthesis.validation import check_power_pin_polarity

    bom = _tps552892_polarity_bom()
    converter = next(part for part in bom.parts if part.recipe_role == "converter")
    # Exercise the manufacturer-defined external mode independently of
    # which mode the published reference selects.
    select = PinEndpoint(ref=converter.ref, pin="21")
    bom.no_connect_pins = [
        pin for pin in bom.no_connect_pins if (pin.ref, pin.pin) != (select.ref, select.pin)
    ]
    ground = next(connection for connection in bom.connections if connection.net_name == "GND")
    ground.endpoints.append(select)
    vcc = next(connection for connection in bom.connections if connection.net_name.endswith("__vcc"))
    vin = next(connection for connection in bom.connections if connection.net_name == "VIN")
    vin.endpoints.extend(vcc.endpoints)
    bom.connections.remove(vcc)
    assert check_power_pin_polarity(bom).ok

    setattr(converter, field, value)
    assert not check_power_pin_polarity(bom).ok


def _exact_converter_family(family="k7803m-1000r3", *, load=0.5):
    return {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "24 V to 3.3 V supply"}],
        "power_nets": ["VIN", "VOUT", "GND"],
        "rail_voltages": {"VIN": 24.0, "VOUT": 3.3},
        "inter_sheet_nets": [],
        "requirements": [{
            "id": "reg", "sheet": "POWER", "role": "regulator", "family": family,
            "parameters": {"output_voltage": 3.3},
            "ports": {"input": "VIN", "gnd": "GND", "output": "VOUT"},
            "obligations": [{
                "kind": "quantitative", "original_obligation_id": "load",
                "quantity": "output current", "relation": "minimum", "value": load, "unit": "A",
            }],
        }],
    }


def test_exact_converter_identity_in_family_owns_its_complete_native_power_graph():
    from kicraft.design.architecture_intent import derive_architecture
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution
    from kicraft.server.stage_work_units import probe_architecture_construction

    native = derive_architecture({
        "sheets": [{"name": "POWER", "stem": "POWER", "role": "power", "function": "Supply"}],
        "requirements": [
            {"id": "input", "sheet": "POWER", "role": "power_input",
             "family": "screw-terminal", "ties": {"negative": "GND"}},
            {"id": "reg", "sheet": "POWER", "role": "regulator",
             "family": "k7803m-1000r3", "supply_bindings": {"input": "VIN"},
             "parameters": {"output_voltage": 3.3}},
        ],
        "power": {"rails": {
            "VIN": {"voltage": 24.0, "from": "input.positive"},
            "VOUT": {"voltage": 3.3, "from": "reg.output"},
        }},
        "signals": [],
    })
    resolved = apply_architecture_recipe_resolution(native)
    reg = next(row for row in resolved.requirements if row.id == "reg")
    assert reg.family == "ylptec-k7803m-1000r3"
    assert reg.declared_interface is None
    construction = probe_architecture_construction({"architecture": resolved.model_dump(mode="json")})
    module = next(part for part in construction["parts"] if part.get("recipe_role") == "converter")
    assert module["mpn"] == "K7803M-1000R3"
    pins = {
        endpoint["pin"]: connection["net_name"]
        for connection in construction["connections"]
        for endpoint in connection["endpoints"] if endpoint["ref"] == module["ref"]
    }
    assert pins == {"1": "VIN", "2": "GND", "3": "VOUT"}
    for role, rail in (("input_cap", "VIN"), ("output_cap", "VOUT")):
        cap = next(part for part in construction["parts"] if part.get("recipe_role") == role)
        assert {
            endpoint["pin"]: connection["net_name"]
            for connection in construction["connections"]
            for endpoint in connection["endpoints"] if endpoint["ref"] == cap["ref"]
        } == {"1": rail, "2": "GND"}


def test_exact_converter_family_does_not_expand_prefixes_or_override_user_parts():
    unresolved = resolve_architecture_recipes(_exact_converter_family("k7803m"))
    assert unresolved.unresolved_requirements == ["reg"]
    assert unresolved.selections == []
    conflict = _exact_converter_family()
    conflict["requirements"][0]["exact_part"] = "AP63203WU-7"
    result = resolve_architecture_recipes(conflict, {"named_parts": ["K7803M-1000R3"]})
    assert any(d.code == "conflicting_exact_variant" for d in result.blocking)


def test_exact_converter_family_keeps_the_reviewed_output_current_limit():
    result = resolve_architecture_recipes(_exact_converter_family(load=0.501))
    assert any(d.code == "recipe_output_current_exceeded" for d in result.blocking)
    assert result.selections == []


def _ap63203_contract(*, vin=5.0, vout=3.3, load=0.8):
    requirement = {
        "id": "reg", "sheet": "POWER", "role": "regulator",
        "family": "ap63203-3v3", "exact_part": "AP63203WU-7",
        "ports": {"input": "VIN", "output": "VOUT", "gnd": "GND"},
        "parameters": {"output_voltage": 3.3},
    }
    if load is not None:
        requirement["obligations"] = [{
            "kind": "quantitative", "original_obligation_id": "load",
            "quantity": "output current", "relation": "minimum", "value": load, "unit": "A",
        }]
    return {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"], "inter_sheet_nets": [],
        "rail_voltages": {"VIN": vin, "VOUT": vout}, "requirements": [requirement],
    }


def test_converter_diagnostic_uses_bound_rails_and_reports_only_qualified_alternatives():
    architecture = _ap63203_contract(vin=24, vout=5.0)
    result = resolve_architecture_recipes(architecture)
    diagnostic = next(d for d in result.blocking if d.code == "incompatible_converter")
    assert diagnostic.requirement_id == "reg"
    assert diagnostic.recipe == "ap63203-3v3@2"
    assert any("requested output 5" in evidence for evidence in diagnostic.evidence)
    assert "qualified_candidate=ap63205-5v@3" in diagnostic.evidence
    assert "qualified_candidate=ap63203-3v3@2" not in diagnostic.evidence
    assert all(row.recipe != "ap63205-5v@3" for row in result.selections)
    assert architecture["requirements"][0]["exact_part"] == "AP63203WU-7"


def test_converter_alternatives_without_load_still_have_reviewed_current_ratings():
    result = resolve_architecture_recipes(_ap63203_contract(vin=24, vout=5.0, load=None))
    diagnostic = next(d for d in result.blocking if d.code == "incompatible_converter")
    candidates = [value.split("=", 1)[1] for value in diagnostic.evidence
                  if value.startswith("qualified_candidate=")]
    assert candidates
    assert all(get_recipe(candidate).rated_output_current_a is not None for candidate in candidates)


@pytest.mark.parametrize(
    ("vin", "relation", "quantity", "extra_port", "mandate", "qualifies"),
    [
        (24, "minimum", "output current", None, None, False),
        (24, "maximum", "output current", None, None, True),
        (24, "minimum", "output current per pin", None, None, True),
        (5, "maximum", "output current", None, None, False),
        (4.5, "maximum", "output current", None, None, False),
        (24, "maximum", "output current", "power_good", None, False),
        (24, "maximum", "output current", None, "L7805CV", False),
    ],
)
def test_buck_repair_preserves_only_applicable_converter_contracts(
    vin, relation, quantity, extra_port, mandate, qualifies,
):
    from kicraft.design.models import QuantitativeObligation
    from kicraft.design.recipes.registry import registered_recipes
    from kicraft.design.recipes.resolver import qualified_converter_alternatives

    bound_ports = {"input": "power", "output": "power", "gnd": "power"}
    if extra_port:
        bound_ports[extra_port] = "output"
    alternatives = qualified_converter_alternatives(
        registered_recipes(), input_v=vin, output_v=5, bound_ports=bound_ports,
        obligations=[QuantitativeObligation(
            kind="quantitative", original_obligation_id="load", relation=relation,
            quantity=quantity, unit="A", value=2.1,
        )],
        mandated_part=mandate,
    )
    assert any(row.recipe == "ap63205-5v@3" for row in alternatives) is qualifies
    assert all(row.recipe != "ap63203-3v3@2" for row in alternatives)


@pytest.mark.parametrize(("vin", "incompatible"), [(4.29, True), (4.3, False), (28.0, False), (28.01, True)])
def test_converter_input_rail_respects_reviewed_voltage_envelope(vin, incompatible):
    result = resolve_architecture_recipes(_ap63203_contract(vin=vin))
    assert any(d.code == "incompatible_converter" for d in result.blocking) is incompatible


@pytest.mark.parametrize(
    ("recipe", "vin", "expected"),
    [
        ("tlv62569-3v3@4", 3.3, False),
        ("tlv62569-3v3@4", 4.49, False),
        ("tlv62569-3v3@4", 4.5, True),
        ("tlv62569-3v3@4", 5.5, True),
        ("tlv62569-3v3@4", 5.6, False),
        ("ap63205-5v@3", 5.0, False),
        ("ap63205-5v@3", 5.99, False),
        ("ap63205-5v@3", 6.0, True),
        ("ap63205-5v@3", 28.0, True),
        ("ap63205-5v@3", 28.1, False),
        ("me6211-3v3@3", 5.0, True),
        ("me6211-3v3@3", 6.1, False),
        ("mcp1700-3v3@3", 5.0, True),
        ("mcp1700-3v3@3", 6.1, False),
        ("ams1117-3v3@3", 5.0, True),
        ("ams1117-3v3@3", 6.0, False),
        ("ylptec-k7803m-1000r3@3", 24.0, True),
        ("ylptec-k7803m-1000r3@3", 30.0, False),
        ("k7803m-3v3-reverse-blocked@3", 12.0, True),
        ("k7803m-3v3-reverse-blocked@3", 30.0, False),
        ("lm2577t-adj-12v-boost@2", 5.0, True),
        ("lm2577t-adj-12v-boost@2", 6.0, False),
        ("lm2577t-adj-2s-12v-boost@2", 7.4, True),
        ("lm2577t-adj-2s-12v-boost@2", 9.0, False),
        ("tps54331-adjustable@5", 24.0, True),
        ("tps54331-adjustable@5", 28.1, False),
        ("tps54331-12v-1a@3", 16.0, True),
        ("tps54331-12v-1a@3", 20.0, True),
        ("tps54331-12v-1a@3", 15.9, False),
        ("tps54331-12v-1a@3", 20.1, False),
        ("tps61088-2s-12v-1a@2", 7.4, True),
        ("tps61088-2s-12v-1a@2", 9.0, False),
        ("tps61088-host5-12v-1a@2", 5.0, True),
        ("tps61088-host5-12v-1a@2", 6.0, False),
    ],
)
def test_reviewed_converter_envelopes_qualify_only_bounded_inputs(recipe, vin, expected):
    from kicraft.design.models import Architecture, CircuitRequirement
    from kicraft.design.recipes.registry import registered_recipes
    from kicraft.design.recipes.resolver import _converter_compatibility_diagnostics

    definition = get_recipe(recipe)
    requirement = CircuitRequirement(
        id="reg", sheet="POWER", role="regulator", family=definition.family,
        ports={"input": "VIN", "output": "VOUT", "gnd": "GND"},
    )
    architecture = Architecture.model_validate({
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"], "inter_sheet_nets": [],
        "rail_voltages": {"VIN": vin, "VOUT": definition.parameter_defaults["output_voltage"]},
        "requirements": [requirement],
    })
    diagnostics = _converter_compatibility_diagnostics(
        definition, requirement, architecture, registered_recipes(),
    )
    assert bool(diagnostics) is not expected
    if diagnostics:
        assert diagnostics[0].code == "incompatible_converter"
        assert any("input " in item for item in diagnostics[0].evidence)


@pytest.mark.parametrize(("load", "accepted"), ((1.5, True), (2.0, False)))
def test_ap63205_rejects_ic_headline_current_as_board_capacity(load, accepted):
    architecture = _ap63203_contract(vin=24, vout=5.0, load=load)
    architecture["requirements"][0].update(
        family="ap63205-5v", exact_part="AP63205WU-7", parameters={"output_voltage": 5.0},
    )
    resolution = resolve_architecture_recipes(architecture)
    assert any(row.recipe == "ap63205-5v@3" for row in resolution.selections) is accepted
    assert any(d.code == "recipe_output_current_exceeded" for d in resolution.blocking) is not accepted


def test_converter_missing_input_envelope_remains_unverified():
    from kicraft.design.models import Architecture, CircuitRequirement
    from kicraft.design.recipes.resolver import _converter_compatibility_diagnostics

    definition = get_recipe("tlv62569-3v3@4")
    definition = definition.model_copy(update={"ports": tuple(
        port.model_copy(update={"supply_voltage_range_v": None})
        if port.name == "input" else port for port in definition.ports
    )})
    requirement = CircuitRequirement(
        id="reg", sheet="POWER", role="regulator", family=definition.family,
        ports={"input": "VIN", "output": "VOUT", "gnd": "GND"},
    )
    architecture = Architecture.model_validate({
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "power"}],
        "power_nets": ["VIN", "VOUT", "GND"], "inter_sheet_nets": [],
        "rail_voltages": {"VIN": 5.0, "VOUT": 3.3}, "requirements": [requirement],
    })
    diagnostics = _converter_compatibility_diagnostics(definition, requirement, architecture, ())
    assert diagnostics[0].code == "unverified_converter_compatibility"
    assert "input operating envelope is not reviewed" in diagnostics[0].evidence


@pytest.mark.parametrize(
    ("quantity", "blocked"),
    [
        ("ambient light measurement accuracy", True),
        ("ADC sample rate", True),
        ("sensor response time", True),
        ("sensor independent power", True),
        ("board width", False),
    ],
)
def test_temt_ads_composition_does_not_promise_unreviewed_performance(quantity, blocked):
    from kicraft.design.models import Architecture, CircuitRequirement
    from kicraft.design.recipes.resolver import ResolutionResult, _temt_ads_performance_diagnostics

    sensor = CircuitRequirement.model_validate({
        "id": "light", "sheet": "SENSING", "role": "sensor",
        "family": "ambient-light-phototransistor", "exact_part": "TEMT6000X01",
        "ports": {"vplus": "3V3", "vminus": "GND", "analog_out": "LIGHT"},
        "obligations": [{
            "kind": "quantitative", "original_obligation_id": "measurement",
            "quantity": quantity, "relation": "minimum", "value": 1, "unit": "Hz",
        }],
    })
    adc = CircuitRequirement.model_validate({
        "id": "adc", "sheet": "SENSING", "role": "sensor",
        "family": "ads1115-i2c-adc",
        "ports": {"vdd": "3V3", "gnd": "GND", "io0": "LIGHT"},
    })
    selection = RecipeSelection(
        recipe="ads1115-i2c-adc@2", instance="adc", sheets={"interface": "SENSING"},
        requirement_ids=["adc"], port_bindings=adc.ports,
    )
    architecture = Architecture.model_validate({
        "sheets": [{"name": "SENSING", "stem": "SENSING", "function": "light"}],
        "requirements": [sensor, adc], "power_nets": ["3V3", "GND"], "inter_sheet_nets": [],
    })
    result = ResolutionResult(requirements=[sensor, adc], selections=[selection])
    _temt_ads_performance_diagnostics(
        result, {"ads1115-i2c-adc@2": get_recipe("ads1115-i2c-adc@2")}, architecture,
    )
    assert any(row.code == "temt_ads_performance_unverified" for row in result.blocking) is blocked


@pytest.mark.parametrize("field", ["minimum_sample_rate_hz", "maximum_error_v", "may_drive_unpowered"])
def test_temt_ads_rejects_external_source_demands_beyond_the_reviewed_composition(field):
    from kicraft.design.models import Architecture
    from kicraft.design.recipes.resolver import ResolutionResult, _temt_ads_performance_diagnostics

    architecture = Architecture.model_validate({
        "sheets": [{"name": "SENSING", "stem": "SENSING", "function": "light"}],
        "power_nets": ["3V3", "GND"], "inter_sheet_nets": [],
        "requirements": [
            {"id": "light", "sheet": "SENSING", "role": "sensor",
             "family": "ambient-light-phototransistor", "exact_part": "TEMT6000X01",
             "ports": {"vplus": "3V3", "vminus": "GND", "analog_out": "LIGHT"}},
            {"id": "adc", "sheet": "SENSING", "role": "sensor",
             "family": "ads1115-i2c-adc",
             "ports": {"vdd": "3V3", "gnd": "GND", "io0": "LIGHT"}},
            {"id": "source", "sheet": "SENSING", "role": "connector",
             "family": "pin-header", "ports": {"pin1": "LIGHT"},
             "obligations": [{"kind": "external_analog_source",
                              "original_obligation_id": "source-limit",
                              field: True if field == "may_drive_unpowered" else 1.0}]},
        ],
    })
    adc = architecture.requirements[1]
    result = ResolutionResult(requirements=architecture.requirements, selections=[
        RecipeSelection(recipe="ads1115-i2c-adc@2", instance="adc",
                        sheets={"interface": "SENSING"}, requirement_ids=["adc"],
                        port_bindings=adc.ports),
    ])
    _temt_ads_performance_diagnostics(
        result, {"ads1115-i2c-adc@2": get_recipe("ads1115-i2c-adc@2")}, architecture,
    )
    assert any(row.code == "temt_ads_performance_unverified" for row in result.blocking)
