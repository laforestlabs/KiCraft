import pytest

from kicraft.design.models import Architecture, CircuitRequirement
from kicraft.design.qwiic import QwiicContractError, derive_qwiic_contracts


def req(identifier, family, ports, *, role="bus_interface", sheet="BUS", **kw):
    return CircuitRequirement(id=identifier, family=family, sheet=sheet, role=role, ports=ports, **kw)


def architecture(*peers, external=False):
    connectors = [req(
        "qwiic", "qwiic-i2c-connector", {"ground": "GND", "vcc": "+3V3", "sda": "A", "scl": "B"},
        role="connector", parameters={"pullup_policy": "external"} if external else {},
    )]
    mcu = req("controller", "esp32-s3-module", {"gnd": "GND", "vdd": "+3V3", "sda": "A", "scl": "B"},
              role="mcu_core", sheet="MCU")
    return Architecture.model_validate({
        "sheets": [{"name": sheet, "stem": sheet, "function": sheet} for sheet in ("MCU", "BUS", "AUX")],
        "power_nets": ["GND", "+3V3", "AUX3V3"],
        "rail_voltages": {"+3V3": 3.3, "AUX3V3": 3.3},
        "inter_sheet_nets": [
            {"name": line, "endpoints": [{"sheet": sheet, "direction": "bidirectional"}
                                         for sheet in ("MCU", "BUS")]}
            for line in ("A", "B")
        ],
        "requirements": [mcu, *connectors, *peers],
        "recipe_selections": [{
            "instance": "controller", "recipe": "esp32-s3-mini-1-minimal@1", "sheets": {"mcu": "MCU"},
            "requirement_ids": ["controller"],
            "port_bindings": {"gnd": "GND", "vdd": "+3V3", "usb_dp": "USB_DP", "usb_dm": "USB_DM"},
            "parameters": {"native_usb": True},
            "pin_allocations": [{"net": net, "pin": pin, "capability": capability}
                                for net, pin, capability in (("A", "6", "i2c-sda"), ("B", "5", "i2c-scl"))],
        }],
    })


def test_qwiic_two_connectors_share_one_bias_pair():
    second = req("aux_qwiic", "qwiic-i2c-connector", {"ground": "GND", "vcc": "+3V3", "sda": "A", "scl": "B"},
                 role="connector", sheet="AUX")
    arch = derive_qwiic_contracts(architecture(second))
    bus, = arch.i2c_bus_contracts
    assert bus.connector_requirements == ["aux_qwiic", "qwiic"]
    assert (bus.speed_hz, bus.capacitance_pf) == (100000, 400)
    assert (bus.pullup_policy, bus.controller_requirement) == ("board", "controller")
    bias, = [r for r in arch.requirements if r.compiler_origin == "qwiic_pullups"]
    assert bias.sheet == "AUX"
    assert bias.ports == {"sda": "A", "scl": "B", "vdd": "+3V3"}
    assert bus.bias_owners == [bias.id]
    assert 0.8473 * bus.resistance_max_ohm * 400e-12 <= 1e-6
    assert derive_qwiic_contracts(arch) == arch


@pytest.mark.parametrize("owner", ["sensor", "storage"])
def test_qwiic_keeps_a_preexisting_weaker_bias_pair(owner):
    storage = owner == "storage"
    device = req(owner, "i2c-eeprom-256k" if storage else "tmp102-temperature",
                 {"gnd": "GND", "vdd": "+3V3", "sda": "A", "scl": "B"}, role="sensor")
    arch = architecture(device)
    if storage:
        from kicraft.design.models import RecipeSelection
        arch.recipe_selections.append(RecipeSelection(
            instance=owner, recipe="24lc256-i2c-eeprom@1", sheets={"storage": "BUS"},
            requirement_ids=[owner], port_bindings=device.ports,
        ))
    bounded = derive_qwiic_contracts(arch)
    bus, = bounded.i2c_bus_contracts
    assert bus.bias_owners == [owner]
    assert 200 < bus.capacitance_pf < 300
    assert len(bounded.requirements) == len(arch.requirements)
    arch.requirements[1].parameters["bus_capacitance_pf"] = 400
    with pytest.raises(QwiicContractError) as exc:
        derive_qwiic_contracts(arch)
    assert exc.value.diagnostic.code == "qwiic_bias_too_weak"


def test_qwiic_external_policy_is_an_assembled_bus_dependency():
    arch = derive_qwiic_contracts(architecture(external=True))
    bus, = arch.i2c_bus_contracts
    assert bus.pullup_policy == "external"
    assert (bus.sda, bus.scl, bus.supply_net, bus.reference_net) == ("A", "B", "+3V3", "GND")
    assert not bus.bias_owners
    assert not any(row.family == "i2c-pullups" for row in arch.requirements)


def test_qwiic_refuses_prebound_mismatched_domain():
    arch = architecture()
    arch.requirements[1].ports["vcc"] = "AUX3V3"
    with pytest.raises(QwiicContractError) as exc:
        derive_qwiic_contracts(arch)
    assert exc.value.diagnostic.code == "qwiic_bus_domain_conflict"


@pytest.mark.parametrize(("rail", "code"), [
    ("+3V3", "qwiic_bias_partial"), ("AUX3V3", "qwiic_bias_endpoint_conflict"),
])
def test_qwiic_refuses_a_partial_or_wrong_rail_resistor(rail, code):
    arch = architecture(req("pull_sda", "open-drain-pullup", {"vdd": rail, "signal": "A"},
                            parameters={"resistance": "4.7k"}))
    with pytest.raises(QwiicContractError) as exc:
        derive_qwiic_contracts(arch)
    assert exc.value.diagnostic.code == code


def test_qwiic_rejects_parallel_bias_beyond_weakest_sink():
    arch = architecture(*(req(f"pull_{i}", "i2c-pullups", {"vdd": "+3V3", "sda": "A", "scl": "B"},
                               parameters={"speed_hz": 100000, "bus_capacitance_pf": 400, "voltage": 3.3})
                          for i in range(3)))
    with pytest.raises(QwiicContractError) as exc:
        derive_qwiic_contracts(arch)
    assert exc.value.diagnostic.code == "qwiic_bias_too_strong"


def test_qwiic_refuses_to_replace_an_existing_requirement_id():
    arch = architecture(req("qwiic_bias_qwiic", "unrelated", {}))
    with pytest.raises(QwiicContractError) as exc:
        derive_qwiic_contracts(arch)
    assert exc.value.diagnostic.code == "qwiic_bias_owner_collision"
