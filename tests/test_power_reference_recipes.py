import shutil

import pytest

from kicraft.design.models import Architecture, BOM, BomPart, PinEndpoint, RecipeSelection, Sheet
from kicraft.design.recipes import expand_selections, get_recipe, recipe_summaries


@pytest.mark.parametrize("recipe", [
    "tpsm63606-power@1",
    "5v-controller-branch-enable@1",
    "al8860-12v-power-indicator@1",
])
def test_reference_circuits_require_exact_id_and_are_not_available_to_design_selection(recipe):
    published = recipe_summaries(allowed_maturities=frozenset({"experimental", "canary", "production"}))
    assert recipe not in {row["recipe"] for row in published}
    definition = get_recipe(recipe)
    assert definition.maturity == "experimental"
    assert any(note.code == "pcb_release_hold" for note in definition.electrical_assertions)


@pytest.mark.skipif(shutil.which("kicad-cli") is None, reason="needs native KiCad")
def test_5v_host_powers_indicator_without_driving_ctrl_or_thermal_pad(tmp_path):
    from kicraft.design.synthesis.emitter import emit_schematic
    from kicraft.design.synthesis.validation import check_erc, check_netlist_faithfulness

    boost_selection = RecipeSelection(
        recipe="lm2577t-adj-12v-boost@1", instance="led_supply",
        sheets={"power": "INDICATOR"},
        port_bindings={"input": "HOST_5V", "output": "+12V", "gnd": "GND"},
    )
    selected = RecipeSelection(
        recipe="al8860-12v-power-indicator@1", instance="indicator",
        sheets={"interface": "INDICATOR"}, port_bindings={"vin": "+12V", "gnd": "GND"},
    )
    boost, built = expand_selections([boost_selection, selected])
    boost_diode = next(p for p in boost.parts if p.recipe_role == "boost_diode")
    assert any(row.net_name == "+12V" and PinEndpoint(ref=boost_diode.ref, pin="1") in row.endpoints
               for row in boost.connections)
    assert (get_recipe(selected.recipe).supply_current_reservations_a["vin"]
            <= get_recipe(boost_selection.recipe).rated_output_current_a)
    by_role = {p.recipe_role: p for p in built.parts}
    nets = {(ep.ref, ep.pin): row.net_name for row in built.connections for ep in row.endpoints}

    def net(role, pin):
        return nets[by_role[role].ref, pin]

    assert by_role["sense"].mpn == "RL2512FK-070R15L"
    assert net("driver", "8") == net("sense", "1") == net("catch_diode", "1") == "+12V"
    assert net("driver", "1") == net("sense", "2") == net("emitter", "2")
    assert net("emitter", "1") == net("inductor", "1") != net("emitter", "2")
    assert net("driver", "5") == net("driver", "6") == net("inductor", "2") == net("catch_diode", "2")
    absent = {(by_role["driver"].ref, "4"), (by_role["emitter"].ref, "3")}
    assert absent.isdisjoint(nets)
    assert absent <= {(p.ref, p.pin) for p in built.no_connect_pins}

    architecture = Architecture(
        sheets=[Sheet(name="INDICATOR", stem="INDICATOR", function="12 V power indicator")],
        power_nets=["HOST_5V", "+12V", "GND"], inter_sheet_nets=[],
        recipe_selections=[boost_selection, selected],
    )
    source = BomPart(ref="J99", value="5 V host", symbol="Connector_Generic:Conn_01x02",
                     footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
                     sheet="INDICATOR")
    ports = {}
    for row in (*boost.connections, *built.connections):
        if row.net_name not in ports:
            ports[row.net_name] = row.model_copy(update={"endpoints": list(row.endpoints)})
        else:
            ports[row.net_name].endpoints.extend(row.endpoints)
    for name, pin in (("HOST_5V", "1"), ("GND", "2")):
        ports[name].endpoints.append(PinEndpoint(ref=source.ref, pin=pin))
    bom = BOM(parts=[*boost.parts, *built.parts, source], connections=list(ports.values()),
              no_connect_pins=[*boost.no_connect_pins, *built.no_connect_pins],
              recipe_ownership=[boost.ownership, built.ownership])
    emit_schematic(tmp_path, "INDICATOR", architecture, bom)
    for result in (check_erc(tmp_path, "INDICATOR"), check_netlist_faithfulness(tmp_path, "INDICATOR", bom)):
        assert result.ok, (result.message, result.offenders)
