from collections import Counter
from dataclasses import FrozenInstanceError

import pytest

from kicraft.design import lowering, part_identity
from kicraft.design.capability_index import capabilities
from kicraft.design.part_identity import ReviewedPart
from kicraft.design.recipes import registry as recipes
from kicraft.design.recipes.models import RecipeAllocatablePin, RecipeDefinition


def _entry(kind, key):
    return next(row for row in capabilities() if row.kind == kind and row.key == key)


def test_includes_every_record_even_when_not_selectable():
    inventory = part_identity.reviewed_inventory()
    indexed = capabilities()
    assert Counter(id(row.definition) for row in indexed if row.kind == "part") == Counter(map(id, inventory))
    assert {id(row.definition) for row in indexed if row.kind == "lowerer"} == {
        id(lowerer) for lowerer in lowering.registered_lowerers()
    }
    assert {id(row.definition): row.selectable for row in indexed if row.kind == "recipe"} == {
        id(row.definition): row.selectable for row in recipes._REGISTRY.values()
    }
    boundary = next(part for part in inventory if not part.is_portable_candidate)
    entry = next(row for row in indexed if row.definition is boundary)
    assert not entry.selectable
    assert entry.orders == (boundary.identity,)


def test_exact_orders_do_not_promote_synthetic_selectors_or_support_parts():
    connector = _entry("recipe", "usb-c-usb2-device@2")
    assert connector.orders == ("type-c-31-m-12",)
    assert "usb-c-receptacle" in connector.features
    assert "resistor-0603" not in connector.features
    assert {"usb-c", "usb 2.0 device"} <= set(connector.external_protocols)

    bridge = _entry("recipe", "cp2102n-usb-uart@2")
    assert "cp2102n-a02-gqfn28" in bridge.orders
    assert "cp2102n" not in bridge.orders
    assert {"usb", "uart"} <= set(bridge.protocols)
    assert not bridge.external_protocols  # Local contacts do not create a board interface claim.


def test_recipe_power_contacts_use_circuit_limits_and_preserve_defaults():
    converter = _entry("recipe", "tps54331-adjustable@5")
    assert converter.supplies == ("input",)
    assert converter.returns == ("gnd",)
    assert converter.voltage_ranges == {"input": (7.0, 28.0)}
    assert converter.directions["output"] == "power"
    assert converter.directions["enable"] == "input"
    assert "enable" not in converter.default_ties  # The shunt input must never be tied to VIN.
    assert "input" in converter.required
    assert "output_voltage" in converter.parameter_keys
    assert converter.rated_output_current_a > 0

    mcu = _entry("recipe", "esp32-s3-mini-1-minimal@2")
    assert mcu.reservations["vdd"] > 0
    assert "gnd" not in mcu.reservations
    assert mcu.capacity["output"] > 0


def test_silicon_limits_do_not_qualify_an_entire_lowering():
    rs485 = _entry("lowerer", "isolated-half-duplex-rs485@1")
    assert rs485.supplies == ("host_vdd", "field_vdd")
    assert rs485.returns == ("host_gnd", "field_gnd")
    assert {"rs485", "rs-485"} <= set(rs485.external_protocols)
    assert rs485.orders == ("max485esa+t",)
    assert "rs485-transceiver" in rs485.features
    assert rs485.part_evidence[0].operating_limits["supply_min_v"] == 4.75
    assert "host_vdd" not in rs485.voltage_ranges

    pmic = _entry("lowerer", "dual-source-battery-power@2")
    assert {"host_voltage_min_v", "battery_voltage_min_v"} <= pmic.required_parameters
    assert pmic.parameter_choices["battery_chemistry"] == ("single-cell-liion",)
    assert pmic.parameter_constraints
    assert set(pmic.supplies) == {"host_input", "battery_input"}
    assert pmic.voltage_ranges == {"host_input": (4.75, 5.25), "battery_input": (3.0, 4.2)}


def test_part_scope_preserves_operating_behavior_and_distinct_voltage_domains():
    sensor = _entry("part", "bme280")
    assert sensor.voltage_ranges == {"vdd": (1.71, 3.6), "vddio": (1.2, 3.6)}
    assert {"vdd", "vddio"} == set(sensor.supplies)
    assert sensor.returns == ("ground",)
    assert "i2c" in sensor.protocols and not sensor.external_protocols
    assert "sda" in sensor.port_pins and "sda" not in sensor.directions
    assert sensor.support_network["address_strap"]["addresses"]["ground"] == 0x76
    with pytest.raises(TypeError):
        sensor.support_network["address_strap"]["addresses"]["ground"] = 0x77
    with pytest.raises(FrozenInstanceError):
        sensor.selectable = False

    target = _entry("lowerer", "tmp102-i2c-temperature@1")
    assert "i2c_target" in target.protocols and target.fixed_i2c_address == 0x48


def test_onboard_bme280_capability_has_one_logic_domain_and_no_external_interface():
    target = _entry("recipe", "bme280-i2c@1")
    assert target.selectable and "bme280" in target.features
    assert target.orders == ("bme280",) and target.part_evidence[0].lcsc == "C92489"
    assert "i2c" in target.protocols and not target.external_protocols
    assert target.supplies == ("vdd",) and target.returns == ("gnd",)
    low, high = target.voltage_ranges["vdd"]
    assert low <= 3.3 <= high < 5
    assert target.default_ties["sdo"] == "gnd" and target.fixed_i2c_address is None


def test_new_registrations_are_visible_without_building_or_claiming_muxed_capacity(monkeypatch):
    initial = capabilities()
    monkeypatch.setattr(recipes, "_REGISTRY", dict(recipes._REGISTRY))
    monkeypatch.setattr(recipes, "_SELECTORS", dict(recipes._SELECTORS))
    monkeypatch.setattr(lowering, "_REGISTRY", dict(lowering._REGISTRY))
    monkeypatch.setattr(lowering, "_FAMILIES", dict(lowering._FAMILIES))

    # Both I2C functions are advertised by the same allocatable pad. The other
    # SCL-capable pads are input-only, strapping, or reserved.
    pins = (
        RecipeAllocatablePin(role="mcu", pin="1", capabilities=("gpio", "i2c-sda", "i2c-scl")),
        RecipeAllocatablePin(role="mcu", pin="2", capabilities=("gpio", "i2c-scl"), input_only=True),
        RecipeAllocatablePin(role="mcu", pin="3", capabilities=("gpio", "i2c-scl"), strapping=True),
        RecipeAllocatablePin(role="mcu", pin="4", capabilities=("gpio", "i2c-scl"), reserved=True),
    )
    recipe = RecipeDefinition(
        recipe="capability-index-muxed-pins@1", family="capability-index-muxed-pins",
        required_sheet_roles=("mcu",), parts=(), pins=(), allocatable_pins=pins,
    )
    recipes.register_recipe(recipe)

    def should_not_build(_requirement):
        pytest.fail("the inventory must not run implementation builders")

    lowerer = lowering.RegisteredLowerer(
        "capability-index-patterns@1", frozenset({"capability-index-patterns"}), should_not_build,
        port_directions=(("sense", "input"),), required_port_keys=("sense",),
        port_patterns=((r"out[1-4]", "output"),), derived_port_patterns=((r"local_[0-9]+", "output"),),
    )
    lowering.register_lowerer(lowerer)
    new_part = ReviewedPart("capability-index-new-part", "new-part", "test", None, None, None)
    current_inventory = part_identity.reviewed_inventory()
    monkeypatch.setattr(part_identity, "reviewed_inventory", lambda: (*current_inventory, new_part))

    updated = {row.key: row for row in capabilities()}
    muxed = updated[recipe.recipe]
    assert muxed.capacity == {"gpio": 1, "i2c-scl": 1, "i2c-sda": 1, "input": 2, "output": 1}
    assert "i2c_controller" not in muxed.protocols
    contact = updated[lowerer.lowerer_id]
    assert contact.required == {"sense"}
    assert contact.directions == {"sense": "input"}
    assert contact.port_patterns == ((r"out[1-4]", "output"),)
    assert not updated[new_part.identity].selectable
    assert {recipe.recipe, lowerer.lowerer_id, new_part.identity}.isdisjoint(row.key for row in initial)
