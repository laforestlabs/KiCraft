"""Fitted identities and ownership for the restricted bench converter recipe."""

from types import SimpleNamespace

import pytest

from kicraft.design.models import BOM, RecipeSelection
from kicraft.design.recipes.registry import expand_recipe, get_recipe, recipe_summaries
from kicraft.design.synthesis.autoplacer import _recipe_local_bypasses


BENCH_RECIPE = "ylptec-k7803m-3v3-bench-1a@1"


@pytest.fixture
def bench_converter():
    selection = RecipeSelection(
        recipe=BENCH_RECIPE, instance="bench_supply", sheets={"power": "POWER"},
        requirement_ids=["regulator"],
        port_bindings={"input": "VIN24", "gnd": "GND", "output": "+3V3"},
    )
    expansion = expand_recipe(selection)
    return SimpleNamespace(recipe_selections=[selection]), BOM(
        parts=expansion.parts, connections=expansion.connections,
        recipe_ownership=[expansion.ownership],
    )


def test_bench_recipe_keeps_vendor_parts_without_claiming_the_exact_part_alias(bench_converter):
    definition = get_recipe(BENCH_RECIPE)
    assert definition.family == "ylptec-k7803m-3v3-bench-1a"
    assert definition.exact_part is None and not definition.identity_aliases
    assert definition.maturity == "experimental"
    assert BENCH_RECIPE not in {row["recipe"] for row in recipe_summaries()}
    assert definition.rated_output_current_a == 1.0
    assert {p.name: p.supply_voltage_range_v for p in definition.ports} == {
        "input": (22.8, 25.2), "gnd": None, "output": None,
    }
    base = get_recipe("ylptec-k7803m-1000r3@1")
    assert base.exact_part == "K7803M-1000R3"
    assert base.rated_output_current_a == 0.5

    _, bom = bench_converter
    assert {
        part.recipe_role: (part.mpn, part.footprint, part.sourcing_note)
        for part in bom.parts
    } == {
        "converter": ("K7803M-1000R3", "ylptec-k7803m-1000r3:PWRM-TH_K78XXM-1000R3",
                      "LCSC C22749779"),
        "input_cap": ("CL31B106KBHNNNE", "Capacitor_SMD:C_1206_3216Metric", "LCSC C89632"),
        "output_cap": ("EMK316BB7226ML-T", "Capacitor_SMD:C_1206_3216Metric", "LCSC C385906"),
    }
    nets = {(endpoint.ref, endpoint.pin): connection.net_name
            for connection in bom.connections for endpoint in connection.endpoints}
    assert nets == {
        ("U1", "1"): "VIN24", ("U1", "2"): "GND", ("U1", "3"): "+3V3",
        ("C1", "1"): "VIN24", ("C1", "2"): "GND",
        ("C2", "1"): "+3V3", ("C2", "2"): "GND",
    }


def test_bench_recipe_emits_both_owned_feed_and_return_pairs(bench_converter):
    architecture, bom = bench_converter
    by_ref = {spec["bypass_ref"]: spec for spec in _recipe_local_bypasses(architecture, bom)}
    assert set(by_ref) == {"C1", "C2"}
    for ref, owner_pin in (("C1", "1"), ("C2", "3")):
        spec = by_ref[ref]
        assert spec["owner_ref"] == "U1"
        assert spec["pin_pairs"] == [[owner_pin, "1"], ["2", "2"]]
        assert (spec["max_distance_mm"], spec["max_route_length_mm"],
                spec["min_route_width_mm"]) == (4.5, 6.0, 0.50)
    assert by_ref["C2"]["current_carrying_net"] == "+3V3"

    altered = bom.model_copy(update={"connections": [
        connection.model_copy(update={"endpoints": [
            endpoint for endpoint in connection.endpoints
            if (endpoint.ref, endpoint.pin) != ("C2", "2")
        ]}) for connection in bom.connections
    ]})
    with pytest.raises(ValueError, match=r"unproven local pin C2\.2"):
        _recipe_local_bypasses(architecture, altered)
