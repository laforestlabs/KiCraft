import pytest

from kicraft.design.models import BOM
from kicraft.design.recipes import expand_recipe, resolve_architecture_recipes
from kicraft.design.synthesis.validation import check_net_coverage


def _architecture(sdo=None, voltage=3.3):
    ports = {"vdd": "LOAD", "gnd": "GND", "sda": "SDA", "scl": "SCL"}
    if sdo is not None:
        ports["sdo"] = sdo
    return {
        "sheets": [{"name": "SENSOR", "stem": "SENSOR", "role": "sensor", "function": "Environmental sensing"}],
        "requirements": [{"id": "environment", "sheet": "SENSOR", "role": "sensor",
                          "family": "bme280", "ports": ports}],
        "power_nets": ["GND", "LOAD", "AUX"],
        "rail_voltages": {"LOAD": voltage, "AUX": 3.3},
        "inter_sheet_nets": [],
    }


@pytest.mark.parametrize(("sdo", "strap_net"), [(None, "GND"), ("LOAD", "LOAD")])
def test_bme280_i2c_materializes_both_address_straps_with_local_support(sdo, strap_net):
    result = resolve_architecture_recipes(_architecture(sdo))
    assert not result.blocking
    selection, = result.selections
    expansion = expand_recipe(selection)
    assert check_net_coverage(BOM(
        parts=expansion.parts, connections=expansion.connections, no_connect_pins=expansion.no_connect_pins,
    )).ok
    roles = {part.ref: part.recipe_role for part in expansion.parts}
    parts = {part.recipe_role: part for part in expansion.parts}
    nets = {(roles[endpoint.ref], endpoint.pin): connection.net_name
            for connection in expansion.connections for endpoint in connection.endpoints}
    sensor = parts["sensor"]
    assert (sensor.mpn, sensor.sourcing_note, sensor.footprint) == (
        "BME280", "LCSC C92489", "bme280-bosch-sensor:LGA-8_BME280_BL",
    )
    assert tuple(nets["sensor", str(pin)] for pin in range(1, 9)) == (
        "GND", "LOAD", "SDA", "SCL", strap_net, "LOAD", "GND", "LOAD",
    )
    for role in ("core_bypass", "io_bypass"):
        assert (parts[role].mpn, parts[role].value) == ("CL10B104KO8NNNC", "100nF")
        assert (nets[role, "1"], nets[role, "2"]) == ("LOAD", "GND")
    for role, signal in (("sda_pullup", "SDA"), ("scl_pullup", "SCL")):
        assert (parts[role].mpn, parts[role].value) == ("RC0603FR-074K7L", "4.7k")
        assert (nets[role, "1"], nets[role, "2"]) == ("LOAD", signal)


@pytest.mark.parametrize(("sdo", "voltage", "code"), [
    ("AUX", 3.3, "invalid_i2c_address_strap"),  # Equal voltage, electrically different rail.
    ("SDA", 3.3, "invalid_i2c_address_strap"),
    (None, 5.0, "conflicting_recipe_supply"),
])
def test_bme280_qualification_rejects_nonlocal_straps_and_non_3v3_supply(sdo, voltage, code):
    result = resolve_architecture_recipes(_architecture(sdo, voltage))
    assert not result.selections
    diagnostic, = result.blocking
    assert (diagnostic.requirement_id, diagnostic.code) == ("environment", code)


def test_bme280_reexpansion_rejects_a_saved_signal_strap():
    selection, = resolve_architecture_recipes(_architecture()).selections
    selection.port_bindings["sdo"] = "SDA"
    with pytest.raises(ValueError, match="sdo must be strapped"):
        expand_recipe(selection)
