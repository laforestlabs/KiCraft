import pytest

from kicraft.design.models import BOM
from kicraft.design.recipes import expand_recipe, recipe_summaries, resolve_architecture_recipes
from kicraft.design.recipes.tca9548a import check_switched_bias
from kicraft.design.synthesis.validation import check_net_coverage

_RECIPE = "tca9548a-i2c-switch@1"
_PAIRS = ((4, 5), (6, 7), (8, 9), (10, 11), (13, 14), (15, 16), (17, 18), (19, 20))


def _architecture(channels=2):
    ports = {"vdd": "LOAD", "gnd": "GND", "sda": "ROOT_DATA", "scl": "ROOT_CLOCK"}
    for channel in range(channels):
        ports[f"sd{channel}"] = f"DATA_{channel}"
        ports[f"sc{channel}"] = f"CLOCK_{channel}"
    return {
        "sheets": [{"name": "SWITCH", "stem": "SWITCH", "function": "Local channel selection"}],
        "requirements": [{
            "id": "switch", "sheet": "SWITCH", "role": "bus_interface",
            "family": "tca9548a-i2c-switch", "exact_part": "TCA9548APWR",
            "ports": ports, "parameters": {"channels": channels},
        }],
        "power_nets": ["GND", "LOAD"], "rail_voltages": {"LOAD": 3.3},
        "inter_sheet_nets": [],
    }


@pytest.mark.parametrize("channels", [2, 5, 8])
def test_switch_fits_grounded_address_and_marks_only_unused_channel_contacts_nc(channels):
    result = resolve_architecture_recipes(_architecture(channels))
    assert not result.blocking
    selection, = result.selections
    expansion = expand_recipe(selection)
    assert check_net_coverage(BOM(
        parts=expansion.parts, connections=expansion.connections, no_connect_pins=expansion.no_connect_pins,
    )).ok
    parts = {part.recipe_role: part for part in expansion.parts}
    switch = parts["switch"]
    assert (switch.mpn, switch.sourcing_note, switch.footprint) == (
        "TCA9548APWR", "LCSC C130026", "tca9548a:TSSOP-24_L7.8-W4.4-P0.65-LS6.4-BL",
    )
    nets = {(ep.ref, ep.pin): row.net_name for row in expansion.connections for ep in row.endpoints}
    reset, = expansion.ownership.internal_nets
    expected = {"1": "GND", "2": "GND", "3": reset, "12": "GND", "21": "GND",
                "22": "ROOT_CLOCK", "23": "ROOT_DATA", "24": "LOAD"}
    for channel, (sd, sc) in enumerate(_PAIRS[:channels]):
        expected[str(sd)] = f"DATA_{channel}"
        expected[str(sc)] = f"CLOCK_{channel}"
    assert {pin: net for (ref, pin), net in nets.items() if ref == switch.ref} == expected
    assert {(ep.ref, ep.pin) for ep in expansion.no_connect_pins} == {
        (switch.ref, str(pin)) for pair in _PAIRS[channels:] for pin in pair
    }
    bypass = parts["bypass"]
    assert (bypass.mpn, bypass.value, nets[bypass.ref, "1"], nets[bypass.ref, "2"]) == (
        "CL10B104KO8NNNC", "100nF", "LOAD", "GND",
    )
    for role, signal in (("reset_pullup", reset), ("sda_pullup", "ROOT_DATA"), ("scl_pullup", "ROOT_CLOCK")):
        part = parts[role]
        assert (part.mpn, part.value, nets[part.ref, "1"], nets[part.ref, "2"]) == (
            "RC0603FR-074K7L", "4.7k", "LOAD", signal,
        )


def test_composition_switch_is_not_advertised_as_a_standalone_reference():
    assert _RECIPE not in {summary["recipe"] for summary in recipe_summaries()}


@pytest.mark.parametrize(("changes", "code"), [
    ({"exact_part": None}, "unsupported_i2c_switch_requirement"),
    ({"parameters": {}}, "invalid_i2c_switch_bindings"),
    ({"parameters": {"channels": 2.0}}, "invalid_i2c_switch_bindings"),
    ({"parameters": {"channels": 2, "allow_multichannel": True}}, "conflicting_recipe_parameter"),
])
def test_resolver_rejects_unqualified_switch_requirements(changes, code):
    architecture = _architecture()
    architecture["requirements"][0].update(changes)
    result = resolve_architecture_recipes(architecture)
    assert not result.selections
    assert any(d.requirement_id == "switch" and d.code == code for d in result.blocking)


@pytest.mark.parametrize("voltage", [None, 3.2, 5.0])
def test_resolver_requires_a_proven_switch_supply(voltage):
    architecture = _architecture()
    architecture["rail_voltages"] = {} if voltage is None else {"LOAD": voltage}
    result = resolve_architecture_recipes(architecture)
    assert not result.selections
    assert any(d.requirement_id == "switch" and d.code == "conflicting_recipe_supply" for d in result.blocking)


@pytest.mark.parametrize(("port", "net", "message"), [
    ("sc1", None, "missing=.*sc1"),
    ("sd2", "UNUSED", "unexpected=.*sd2"),
    ("sd0", "ROOT_DATA", "distinct"),
])
def test_reexpansion_rejects_incomplete_extra_or_aliased_switch_pins(port, net, message):
    selection, = resolve_architecture_recipes(_architecture()).selections
    if net is None:
        del selection.port_bindings[port]
    else:
        selection.port_bindings[port] = net
    with pytest.raises(ValueError, match=message):
        expand_recipe(selection)


def test_selected_path_checks_pullups_together_at_the_high_rail_corner():
    pull = (4653.0, 4747.0)
    check_switched_bias("SDA", [pull], [pull, pull], 3.3)
    # Each segment alone passes, and even the combined network sinks only 2.9 mA
    # at nominal voltage; it exceeds 3 mA at the actual high rail corner.
    strong = [(2000.0, 2020.0)]
    with pytest.raises(ValueError, match="combined 3 mA"):
        check_switched_bias("SDA", strong, strong, 3.3)


@pytest.mark.parametrize(("upstream", "downstream", "conditions", "message"), [
    ([(4653.0, 4747.0)], [], {}, "each require local pull-ups"),
    ([(4653.0, 4747.0)], [(15000.0, 15200.0)], {}, "rise time"),
    ([(4653.0, 4747.0)], [(4653.0, float("nan"))], {}, "resistance bounds"),
    ([(4653.0, 4747.0)], [(4653.0, 4747.0)], {"capacitance_pf": 101.0}, "100 pF"),
    ([(4653.0, 4747.0)], [(4653.0, 4747.0)], {"speed_hz": 400_000}, "100 kHz"),
])
def test_selected_path_rejects_missing_or_unqualified_physical_evidence(upstream, downstream, conditions, message):
    with pytest.raises(ValueError, match=message):
        check_switched_bias("SCL", upstream, downstream, 3.3, **conditions)
