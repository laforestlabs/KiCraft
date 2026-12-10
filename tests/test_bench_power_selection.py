from types import SimpleNamespace

import pytest

from kicraft.design.bench_power import BENCH_FAMILY, BenchPowerError, prepare_bench_power
from kicraft.design.cli_app import _configure_usb_geometry_mode, _require_bench_power_authority
from kicraft.design.models import Architecture, CircuitRequirement


def bench_architecture():
    def row(identifier, family, role, ports, **kwargs):
        return CircuitRequirement(id=identifier, family=family, role=role, sheet="MAIN", ports=ports, **kwargs)

    return Architecture(
        sheets=[{"name": "MAIN", "stem": "MAIN", "function": "development circuit"}],
        power_nets=["GND", "VIN24", "+3V3", "VBUS"],
        rail_voltages={"VIN24": 24, "+3V3": 3.3, "VBUS": 5}, inter_sheet_nets=[],
        obligations=[{"kind": "quantitative", "original_obligation_id": "stack", "quantity": "PCB copper layers",
                      "relation": "equal", "value": 4, "unit": "layers"},
                     {"kind": "physical", "original_obligation_id": "reset", "component_class": "push-button"}],
        requirements=[
            row("source", "screw-terminal", "power_input", {"positive": "VIN24", "negative": "GND"}),
            row("converter", "tps54331-3v3-shunt-controls", "regulator", {"input": "VIN24", "output": "+3V3", "gnd": "GND"},
                parameters={"output_voltage": 3.3, "enable_control": False, "reset_control": False}),
            row("core", "esp32-s3-module", "mcu_core", {"gnd": "GND", "vdd": "+3V3", "usb_dp": "USB_DP", "usb_dm": "USB_DM"},
                exact_part="ESP32-S3-MINI-1-N8", parameters={"native_usb": True},
                obligations=[{"kind": "physical", "original_obligation_id": "reset", "component_class": "push-button"}]),
            row("usb", "usb-c-usb2-device", "connector", {"gnd": "GND", "vbus": "VBUS", "usb_dp": "USB_DP", "usb_dm": "USB_DM"}),
            row("qwiic", "qwiic-i2c-connector", "connector", {"ground": "GND", "vcc": "+3V3", "sda": "SDA", "scl": "SCL"}),
            row("aux", "pin-header", "connector", {"pin1": "OUT1", "pin2": "OUT2", "pin3": "OUT3", "pin4": "OUT4", "pin5": "GND", "pin6": "+3V3"}),
            row("led", "status-led", "user_io", {"gnd": "GND", "drive": "OUT"}),
        ],
    )


def test_bench_power_replaces_only_a_default_and_is_unconditionally_review_only(tmp_path):
    arch = prepare_bench_power(bench_architecture())
    contract = arch.bench_power_contract
    assert (contract.steady_min_v, contract.nominal_v, contract.steady_max_v, contract.peak_v) == (22.8, 24, 25.2, 27)
    assert contract.accessory_requirements == ["aux", "qwiic"]
    assert contract.mcu_reserve_a + contract.overhead_reserve_a + contract.accessory_total_a == pytest.approx(0.91)
    converter = arch.requirements[1]
    assert converter.family == BENCH_FAMILY
    assert converter.ports == {"input": "VIN24", "output": "+3V3", "gnd": "GND"}
    assert converter.parameters == {"output_voltage": 3.3}
    assert prepare_bench_power(arch) == arch
    state = SimpleNamespace(architecture=arch)
    config = {"bench_power_contract": contract.model_dump(mode="json")}
    with pytest.raises(ValueError, match="committed BOM"):
        _require_bench_power_authority(state, config)
    config = _configure_usb_geometry_mode(tmp_path, "X", config, engineering_review=False)
    assert config["usb_geometry_mode"] == "engineering_review"
    with pytest.raises(ValueError, match="review only"):
        _configure_usb_geometry_mode(tmp_path, "X", config, engineering_review=False,
                                     require_fabrication_approval=True)
    with pytest.raises(ValueError, match="committed architecture"):
        _require_bench_power_authority(state, {})


@pytest.mark.parametrize("constraint", ["exact", "enable", "smt-only", "2 oz"])
def test_bench_power_does_not_override_explicit_constraints(constraint):
    arch = bench_architecture()
    if constraint == "exact":
        arch.requirements[1].exact_part = "TPS54331DDAR"
    elif constraint == "enable":
        arch.requirements[1].parameters["enable_control"] = True
    intent = {"constraints": [constraint]}
    assert prepare_bench_power(arch, intent) == arch


def test_unprotected_named_default_is_a_specific_conflict_for_field_surge():
    arch = bench_architecture()
    arch.requirements[1].exact_part = "TPS54331DDAR"
    with pytest.raises(BenchPowerError, match="coordinated source protection"):
        prepare_bench_power(arch, {"constraints": ["industrial surge immunity"]})


@pytest.mark.parametrize(("owner_index", "quantity", "value", "unit"), [
    (0, "input peak voltage", 27.01, "V"), (5, "port output current", 151, "mA"),
])
def test_bench_power_refuses_an_explicit_envelope_conflict(owner_index, quantity, value, unit):
    from kicraft.design.models import QuantitativeObligation
    arch = bench_architecture()
    arch.requirements[owner_index].obligations.append(QuantitativeObligation(
        kind="quantitative", original_obligation_id="env", quantity=quantity, relation="equal",
        value=value, unit=unit,
    ))
    with pytest.raises(BenchPowerError) as exc:
        prepare_bench_power(arch)
    assert exc.value.diagnostic.code == "bench_power_envelope_conflict"
    assert "env" in str(exc.value)
