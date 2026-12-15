from copy import deepcopy

from kicraft.design.models import BOM
from kicraft.server.electrical_session import _layout_digest, graph_digest


def test_ref_renaming_and_permutation_do_not_mask_channel_pin_package_or_owner_changes():
    def pair(refs):
        return {
            "parts": [dict(ref=r, mpn="R", footprint="0603", sheet="MAIN") for r in refs],
            "connections": [
                dict(net_name="GND", endpoints=[dict(ref=r, pin="2") for r in refs]),
                *[
                    dict(net_name=f"IN{i}", endpoints=[dict(ref=r, pin="1")])
                    for i, r in enumerate(refs)
                ],
            ],
            "lowerer_ownership": [
                dict(ref=r, pin="1", owner="lowerer", owner_id=f"input{i}")
                for i, r in enumerate(refs)
            ],
        }

    base = pair(["R1", "R2"])
    expected = graph_digest(base)
    renamed = pair(["R99", "R3"])
    renamed["parts"].reverse()
    renamed["connections"][0]["endpoints"].reverse()
    renamed["connections"].reverse()
    assert graph_digest(renamed) == expected
    assert graph_digest(pair(["R1"])) != expected
    for collection, key, value in [
        ("parts", "footprint", "0805"),
        ("parts", "accessories", [dict(mpn="SNT-100-BL-G", lcsc="C6680974", quantity=1)]),
        ("lowerer_ownership", "owner_id", "other"),
    ]:
        changed = deepcopy(base)
        changed[collection][0][key] = value
        assert graph_digest(changed) != expected
    base["connections"][0]["endpoints"][0]["pin"] = "3"
    assert graph_digest(base) != expected


def test_sheet_binding_is_layout_authority_but_keeps_historical_graph_digest():
    bom = BOM(parts=[
        dict(ref="C1", value="100nF", symbol="Device:C",
             footprint="Capacitor_SMD:C_0603_1608Metric", sheet="SUPPLY"),
        dict(ref="U1", value="Regulator", symbol="Regulator_Linear:AP2112K-3.3",
             footprint="Package_TO_SOT_SMD:SOT-23-5", sheet="CONTROL"),
    ], connections=[
        dict(net_name="POWER", sheet="SUPPLY", endpoints=[
            dict(ref="C1", pin="1"), dict(ref="U1", pin="1"),
        ]),
        dict(net_name="REF", sheet="CONTROL", endpoints=[dict(ref="U1", pin="2")]),
    ], assumptions=["Use a 5 V supply"])
    ordered = bom.model_copy(deep=True)
    ordered.connections.reverse()
    ordered.connections[1].endpoints.reverse()
    ordered.assumptions.extend(["fab warning: inspect", "electrical review (advisory)"])
    assert _layout_digest(ordered) == _layout_digest(bom)

    altered = bom.model_copy(deep=True)
    altered.connections[0].sheet = "CONTROL"
    assert graph_digest(altered.model_dump()) == graph_digest(bom.model_dump())
    assert _layout_digest(altered) != _layout_digest(bom)
