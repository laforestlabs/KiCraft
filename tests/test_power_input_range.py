import pytest

from kicraft.design.architecture_intent import ArchitectureIntentError, derive_architecture
from kicraft.design.models import IntentSlot
from kicraft.design.recipes.registry import registered_recipes
from kicraft.design.recipes.resolver import converter_electrical_candidates, resolve_architecture_recipes
from kicraft.design.topology_solver import ConstraintFailure
from kicraft.server.resolution import resolve_topology


_AP63203 = "AP63203WU-7"
_AP63203_RECIPE = "ap63203-3v3@2"


def _input_range(low=21.6, high=26.4, unit="V"):
    return dict(kind="quantitative", original_obligation_id="input_voltage",
                quantity="input voltage", relation="range", minimum=low, maximum=high, unit=unit)


def _source(input_range, amps=.25, indicators=1):
    roles = {
        "inlet": ("dc_entry", "screw-terminal"),
        "regulator": ("regulation", "voltage-regulator"),
        "delivery": ("dc_delivery", "screw-terminal"),
        "indicators": ("power_indicator", "led-0603"),
    }
    obligations = [input_range,
                   dict(kind="quantitative", original_obligation_id="output_voltage", quantity="output voltage",
                        relation="equal", value=3.3, unit="V"),
                   dict(kind="quantitative", original_obligation_id="load_current", quantity="output current",
                        relation="minimum", value=amps, unit="A")]
    obligations.extend(dict(kind="physical", original_obligation_id=owner, component_class=part)
                       for owner, (_, part) in roles.items())
    if indicators > 1:
        obligations.append(dict(kind="quantity", original_obligation_id="indicator_count",
                                subject="led-0603", minimum=indicators))
    return IntentSlot(
        goal="Regulated DC input via a screw terminal, no hot plug, surge or reverse polarity; "
             "regulated 3.3 V screw-terminal output with independent indicators.",
        services=[dict(owner=owner, function=role) for owner, (role, _) in roles.items()],
        named_parts=[_AP63203], obligations=obligations,
    )


@pytest.mark.parametrize("voltage", [_input_range(), _input_range(21600, 26400, "mV")])
def test_required_input_envelope_stops_before_architecture_commit(voltage):
    source = _source(voltage)
    proposals = {}
    with pytest.raises(ConstraintFailure, match="21.6–26.4 V input range") as exc:
        resolve_topology(source, source.goal, proposals, autonomous=True)
    message = str(exc.value)
    assert _AP63203_RECIPE in message
    assert "worst-case dissipation" in message
    assert "±24 V" in message
    assert {"input_voltage", "inlet", "regulator", "load_current"} <= exc.value.conflict.owners
    assert proposals == {}


@pytest.mark.parametrize(("bounds", "candidate"), [
    ((4.29, 24), False), ((4.3, 24), True), ((21.6, 28), True), ((21.6, 28.01), False),
])
def test_converter_screen_requires_both_reviewed_endpoints(bounds, candidate):
    results = converter_electrical_candidates(
        registered_recipes(), input_bounds_v=bounds, output_v=3.3,
        bound_ports={"input": "power", "output": "power", "gnd": "power"},
        mandated_part=_AP63203,
    )
    assert any(row.recipe == _AP63203_RECIPE for row in results) is candidate


def test_required_range_does_not_erase_repeated_load_reservations():
    # One 0603 branch at the qualified design target fits the remaining 4 mA;
    # two independent branches, plus external demand, cannot fit 1 A.
    source = _source(_input_range(21.6, 24), amps=.996, indicators=2)
    with pytest.raises(ConstraintFailure, match="ceiling 1 A"):
        resolve_topology(source, source.goal, {}, autonomous=True)


def test_authoring_a_scalar_rail_cannot_erase_the_input_range():
    draft = {
        "sheets": [{"name": "POWER", "stem": "POWER", "role": "power", "function": "Supply"}],
        "obligations": [_input_range()],
        "requirements": [
            {"id": "inlet", "sheet": "POWER", "role": "power_input", "family": "screw-terminal",
             "ties": {"negative": "GND"}, "obligation_ids": ["input_voltage"]},
            {"id": "reg", "sheet": "POWER", "role": "regulator", "family": "ap63203-3v3",
             "exact_part": _AP63203, "supply_bindings": {"input": "VIN"},
             "parameters": {"output_voltage": 3.3}},
        ],
        "power": {"rails": {"VIN": {"voltage": 24, "from": "inlet.positive"},
                            "VOUT": {"voltage": 3.3, "from": "reg.output"}}},
    }
    with pytest.raises(ArchitectureIntentError, match="input_voltage_range_unqualified") as exc:
        derive_architecture(draft)
    diagnostic, = exc.value.diagnostics
    assert diagnostic.requirement_id == "inlet"
    assert "obligation=input_voltage" in diagnostic.evidence


def test_canonical_recipe_gate_rejects_retained_range_on_the_power_source():
    architecture = {
        "sheets": [{"name": "POWER", "stem": "POWER", "function": "Supply"}],
        "power_nets": ["VIN", "VOUT", "GND"], "inter_sheet_nets": [],
        "rail_voltages": {"VIN": 24, "VOUT": 3.3},
        "requirements": [
            {"id": "inlet", "sheet": "POWER", "role": "power_input", "family": "screw-terminal",
             "ports": {"positive": "VIN", "negative": "GND"}},
            {"id": "reg", "sheet": "POWER", "role": "regulator", "family": "ap63203-3v3",
             "exact_part": _AP63203, "ports": {"input": "VIN", "output": "VOUT", "gnd": "GND"},
             "parameters": {"output_voltage": 3.3}},
        ],
    }
    fixed = resolve_architecture_recipes(architecture)
    assert not fixed.blocking and any(row.recipe == _AP63203_RECIPE for row in fixed.selections)
    architecture["requirements"][0]["obligations"] = [_input_range()]
    ranged = resolve_architecture_recipes(architecture)
    diagnostic, = ranged.blocking
    assert diagnostic.code == "input_voltage_range_unqualified"
    assert diagnostic.requirement_id == "inlet"
    assert "obligation=input_voltage" in diagnostic.evidence
    assert not ranged.selections
