from copy import deepcopy

from kicraft.server.electrical_session import graph_digest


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
