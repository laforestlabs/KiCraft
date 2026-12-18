from __future__ import annotations

import json
import sqlite3

import pytest

from kicraft.design.models import (
    Architecture, BOM, BomPart, CircuitRequirement, ConversationState, FunctionalSpec,
    IntentSlot, NetConnection, PinEndpoint, RecipeSelection, Sheet,
)
from kicraft.design.qwiic import derive_qwiic_contracts
from kicraft.design.recipes import get_recipe
from kicraft.design.recipes.pin_allocator import allocate_requirement_pins
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.validation import (
    SynthesisValidationError, check_composed_wiring, check_qwiic_bus_contracts,
)
from kicraft.design.synthesize import run
from kicraft.server.stage_work_units import probe_architecture_construction


_SIGNALS = {"sda": "DATA_BUS", "scl": "CLOCK_BUS"}
_DOMAIN = {"vdd": "+3V3", "gnd": "GND"}


def _instance(recipe: str, owner: str) -> tuple[CircuitRequirement, RecipeSelection]:
    definition = get_recipe(recipe)
    signals = {
        next((port for port in (name, f"i2c_{name}") if port in (definition.fixed_port_pins or {})),
             name): net
        for name, net in _SIGNALS.items()
    }
    requirement = CircuitRequirement(
        id=owner, sheet="MAIN", role="mcu_core" if owner == "mcu" else "sensor",
        family=definition.family, exact_part=definition.exact_part,
        ports={**_DOMAIN, **signals}, interfaces=["i2c_controller"] if owner == "mcu" else [],
    )
    return requirement, RecipeSelection(
        recipe=recipe, instance=owner, requirement_ids=[owner],
        sheets={role: "MAIN" for role in definition.required_sheet_roles},
        port_bindings={key: net for key, net in requirement.ports.items()
                       if key in {port.name for port in definition.ports}},
        pin_allocations=allocate_requirement_pins(definition, requirement) if owner == "mcu" else [],
    )


def _build(*, ports=1, existing=(), external=False, allocated=False):
    mcu, selection = _instance(
        "esp32-s3-wroom-1-minimal@2" if allocated else "ch32v003f4p6-minimal@2", "mcu",
    )
    requirements = [mcu]
    selections = [selection]
    if "eeprom" in existing:
        storage, storage_selection = _instance("24lc256-i2c-eeprom@2", "eeprom")
        requirements.append(storage)
        selections.append(storage_selection)
    if "tmp102" in existing:
        requirements.append(CircuitRequirement(
            id="tmp102", sheet="MAIN", family="tmp102-temperature", role="sensor",
            ports={**_SIGNALS, **_DOMAIN},
        ))
    requirements.extend(CircuitRequirement(
        id=f"port{ix}", sheet="MAIN", role="connector", family="qwiic-i2c-connector",
        parameters={"pullup_policy": "external"} if external else {},
        ports={**_SIGNALS, "ground": "GND", "vcc": "+3V3"},
    ) for ix in range(1, ports + 1))
    arch = derive_qwiic_contracts(Architecture(
        sheets=[Sheet(name="MAIN", stem="MAIN", function="I2C development board")],
        power_nets=["+3V3", "GND"], rail_voltages={"+3V3": 3.3}, inter_sheet_nets=[],
        requirements=requirements, recipe_selections=selections,
    ))
    built = probe_architecture_construction({"architecture": arch.model_dump(mode="json")})
    assert built is not None
    return arch, BOM.model_validate(built)


def _move_contact(bom, ref, pin, destination):
    endpoint = PinEndpoint(ref=ref, pin=pin)
    connection = next(net for net in bom.connections if endpoint in net.endpoints)
    connection.endpoints.remove(endpoint)
    if not connection.endpoints:
        bom.connections.remove(connection)
    if destination is not None:
        bom.connections.append(NetConnection(
            sheet=connection.sheet, net_name=destination, endpoints=[endpoint],
        ))


def test_shared_pair_and_contact_proof_survive_native_partition():
    arch, bom = _build(ports=2)
    (bus,) = arch.i2c_bus_contracts
    assert bus.connector_requirements == ["port1", "port2"]
    (owner,) = bus.bias_owners
    assert bus.speed_hz == 100_000 and bus.capacitance_pf == 400
    pulls = [part for part in bom.parts if part.lowering_requirement_id == owner]
    assert len(pulls) == 2
    assert {part.value for part in pulls} == {"2.2k 1%"}
    assert check_qwiic_bus_contracts(arch, bom).ok
    isolate_owned_blocks(bom, arch)
    assert check_qwiic_bus_contracts(arch, bom).ok


def test_numbered_i2c_header_requires_the_real_controller_pair_and_bom_contacts():
    from kicraft.design.architecture_intent import derive_architecture
    from kicraft.design.qwiic import QwiicContractError
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    payload = {
        "sheets": [{"name": "MAIN", "stem": "MAIN", "role": "mcu", "function": "MCU and bus"}],
        "requirements": [
            {"id": "source", "sheet": "MAIN", "role": "power_input", "family": "pin-header",
             "ties": {"pin2": "GND"}},
            {"id": "controller", "sheet": "MAIN", "role": "mcu_core", "family": "attiny1604",
             "supply": "+3V3"},
            {"id": "bus", "sheet": "MAIN", "role": "connector", "family": "i2c-header",
             "obligation_ids": ["external_bus"], "ties": {"pin1": "+3V3", "pin4": "GND"}},
        ],
        "power": {"rails": {"+3V3": {"voltage": 3.3, "from": "source.pin1"}}},
        "signals": [
            {"name": "DATA_BUS", "from": "controller.i2c_sda", "to": "bus.pin3"},
            {"name": "CLOCK_BUS", "from": "controller.i2c_scl", "to": "bus.pin2"},
        ],
        "obligations": [
            {"kind": "external_interface", "original_obligation_id": "external_bus", "protocol": "i2c"},
        ],
    }
    architecture = apply_architecture_recipe_resolution(derive_architecture(payload))
    (bus,) = architecture.i2c_bus_contracts
    assert bus.connector_requirements == ["bus"]
    assert (bus.sda, bus.scl, bus.controller_requirement) == ("DATA_BUS", "CLOCK_BUS", "controller")
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    assert check_requirement_physical_realization(architecture, bom).ok
    connector = next(part for part in bom.parts if part.lowering_requirement_id == "bus")
    facts = reviewed_interface_facts(ConversationState(architecture=architecture, bom=bom))
    fact = next(row for row in facts if row["ref"] == connector.ref)
    assert {row["pin"]: row["text"] for row in fact["pins"]} == {
        "1": "3V3", "2": "SCL", "3": "SDA", "4": "GND",
    }
    _move_contact(bom, connector.ref, "3", "NOT_SDA")
    assert not check_requirement_physical_realization(architecture, bom).ok

    payload["signals"][-1]["to"] = "source.pin3"
    with pytest.raises(QwiicContractError, match="four distinct numbered contacts"):
        apply_architecture_recipe_resolution(derive_architecture(payload))


@pytest.mark.parametrize("mixed", [False, True])
def test_rp2040_qwiic_uses_one_i2c_lane_with_programming_uart_reserved(mixed):
    from kicraft.design.recipes import apply_architecture_recipe_resolution

    mcu = CircuitRequirement(
        id="core", sheet="MAIN", role="mcu_core", family="rp2040", exact_part="RP2040",
        interfaces=["i2c_controller"], parameters={"native_usb": False, "programming": "swd"},
        ports={**_DOMAIN, **_SIGNALS, "gpio5": "CLOCK_BUS",
               "uart_tx": "PROGRAM_TX", "uart_rx": "PROGRAM_RX"},
    )
    connector = CircuitRequirement(
        id="qwiic", sheet="MAIN", role="connector", family="qwiic-i2c-connector",
        ports={**_SIGNALS, "ground": "GND", "vcc": "+3V3"},
    )
    arch = apply_architecture_recipe_resolution(Architecture(
        sheets=[Sheet(name="MAIN", stem="MAIN", function="RP2040 and external I2C")],
        power_nets=["+3V3", "GND"], rail_voltages={"+3V3": 3.3}, inter_sheet_nets=[],
        requirements=[mcu, connector],
    ))
    if mixed:
        (selection,) = [row for row in arch.recipe_selections if "core" in row.requirement_ids]
        sda = next(pin for pin in selection.pin_allocations if pin.net == "DATA_BUS")
        # GP2 (pad 4) has an SDA function, but on I2C1, unlike the held GP5 clock.
        sda.pin = "4"
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": arch.model_dump(mode="json"),
    }))
    result = check_qwiic_bus_contracts(arch, bom)
    if mixed:
        assert not result.ok and "E_QWIIC_CONTROLLER_INVALID" in result.offenders[0]
        return
    assert result.ok, result.offenders
    controller = next(part for part in bom.parts if part.recipe_role == "mcu")
    socket = next(part for part in bom.parts if part.lowering_requirement_id == "qwiic")
    swd = next(part for part in bom.parts if part.recipe_role == "swd_header")
    nets = {
        (endpoint.ref, endpoint.pin): connection.net_name
        for connection in bom.connections for endpoint in connection.endpoints
    }
    assert nets[socket.ref, "1"] == "GND"
    assert nets[socket.ref, "2"] == "+3V3"
    assert nets[socket.ref, "3"] == nets[controller.ref, "6"] == "DATA_BUS"
    assert nets[socket.ref, "4"] == nets[controller.ref, "7"] == "CLOCK_BUS"
    assert nets[controller.ref, "2"] == "PROGRAM_TX"
    assert nets[controller.ref, "3"] == "PROGRAM_RX"
    assert nets[controller.ref, "24"] == nets[swd.ref, "4"]
    assert nets[controller.ref, "25"] == nets[swd.ref, "3"]


@pytest.mark.parametrize("existing", [("eeprom",), ("tmp102",), ("eeprom", "tmp102")])
def test_existing_bias_is_reused_and_parallel_limits_are_checked(existing):
    arch, bom = _build(existing=existing)
    (bus,) = arch.i2c_bus_contracts
    assert bus.bias_owners == sorted(existing)
    if len(existing) == 1:
        assert bus.capacitance_pf < 400
    else:
        assert bus.capacitance_pf == 400
    assert bus.resistance_min_ohm == pytest.approx(4700 * .945 / len(existing))
    assert bus.resistance_max_ohm == pytest.approx(4700 * 1.055 / len(existing))
    assert check_qwiic_bus_contracts(arch, bom).ok


@pytest.mark.parametrize("allocated", [False, True])
@pytest.mark.parametrize("contact", ["signal", "ground", "supply"])
def test_controller_contact_must_match_actual_fixed_and_allocated_pads(allocated, contact):
    arch, bom = _build(allocated=allocated)
    assert check_qwiic_bus_contracts(arch, bom).ok
    mcu = next(part for part in bom.parts if part.recipe_role == "mcu")
    if contact == "signal":
        pad = next(pin.pin for pin in arch.recipe_selections[0].pin_allocations
                   if pin.capability == "i2c-sda")
        if not allocated:
            assert pad == "11"
    elif contact == "ground":
        pad = "40" if allocated else "7"
    else:
        pad = "2" if allocated else "9"
    _move_contact(bom, mcu.ref, pad, None)
    result = check_qwiic_bus_contracts(arch, bom)
    assert not result.ok
    assert f"{mcu.ref}.{pad}" in result.offenders[0]


@pytest.mark.parametrize("fault", ["wrong rail", "open", "value", "package", "not fitted"])
def test_board_bias_must_match_fitted_resistors(fault):
    arch, bom = _build()
    (owner,) = arch.i2c_bus_contracts[0].bias_owners
    pull = next(part for part in bom.parts if part.lowering_requirement_id == owner)
    if fault == "wrong rail":
        _move_contact(bom, pull.ref, "1", "GND")
    elif fault == "open":
        _move_contact(bom, pull.ref, "2", None)
    elif fault == "value":
        pull.value = "2.2k ±5%"
    elif fault == "package":
        pull.footprint = "Resistor_SMD:R_0402_1005Metric"
    else:
        pull.assembly = False
    result = check_qwiic_bus_contracts(arch, bom)
    assert not result.ok
    assert pull.ref in result.offenders[0]


@pytest.mark.parametrize(
    "package,resistance,tolerance,tcr,error",
    [
        ("0603", "2.2kΩ", "±1%", "±100ppm/℃", None),
        ("0402", "2.2kΩ", "±1%", "±100ppm/℃", "package"),
        ("0603", "4.7kΩ", "±1%", "±100ppm/℃", "resistance"),
        ("0603", "2.2kΩ", "±5%", "±100ppm/℃", "tolerance"),
        ("0603", "2.2kΩ", "±1%", "±200ppm/℃", "temperature coefficient"),
    ],
)
def test_selected_pullup_sku_must_attest_its_component_limits(
    tmp_path, monkeypatch, package, resistance, tolerance, tcr, error,
):
    arch, bom = _build()
    (owner,) = arch.i2c_bus_contracts[0].bias_owners
    pull = next(part for part in bom.parts if part.lowering_requirement_id == owner)
    pull.lcsc = "C999991"
    db = tmp_path / "catalog.sqlite3"
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db))
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, "
            "price, description, joints, attributes, datasheet)"
        )
        con.execute(
            "INSERT INTO jlc_components VALUES (999991, 'R1P', ?, 'Fixture', 'base', 0, '', '', 2, ?, '')",
            (package, json.dumps({"Resistance": resistance, "Tolerance": tolerance,
                                  "Temperature Coefficient": tcr})),
        )
    result = check_qwiic_bus_contracts(arch, bom)
    if error is None:
        assert result.ok
    else:
        assert not result.ok and "E_QWIIC_BIAS_CATALOG" in result.offenders[0]
        assert error in result.offenders[0]


def test_external_dependency_does_not_permit_an_unplanned_resistor():
    arch, bom = _build(external=True)
    assert arch.i2c_bus_contracts[0].bias_owners == []
    assert check_qwiic_bus_contracts(arch, bom).ok
    bom.parts.append(BomPart(
        ref="R997", value="2.2k ±1%", symbol="Device:R", sheet="MAIN",
        footprint="Resistor_SMD:R_0603_1608Metric",
    ))
    for pin, net in (("1", "+3V3"), ("2", _SIGNALS["sda"])):
        bom.connections.append(NetConnection(
            sheet="MAIN", net_name=net, endpoints=[PinEndpoint(ref="R997", pin=pin)],
        ))
    result = check_qwiic_bus_contracts(arch, bom)
    assert not result.ok and "E_QWIIC_BIAS_UNPLANNED" in result.offenders[0]


def test_stale_bus_rows_do_not_verify_historic_qwiic_or_unrelated_architecture():
    arch, bom = _build()
    row = arch.i2c_bus_contracts[0]
    arch.i2c_bus_contracts = [row.model_copy(update={"capacitance_pf": 333})]
    result = check_qwiic_bus_contracts(arch, bom)
    assert not result.ok and "E_QWIIC_CONTRACT_CHANGED" in result.offenders[0]
    arch.i2c_bus_contracts = []
    result = check_qwiic_bus_contracts(arch, bom)
    assert not result.ok and "E_QWIIC_CONTRACT_MISSING" in result.offenders[0]
    arch.requirements = []
    assert check_qwiic_bus_contracts(arch, BOM(parts=[])).ok


def test_crossed_connector_fails_composition_and_native_before_emitting(tmp_path):
    arch, bom = _build()
    connector = next(part for part in bom.parts if part.lowering_requirement_id == "port1")
    _move_contact(bom, connector.ref, "3", _SIGNALS["scl"])
    (wiring_check,) = [result for result in check_composed_wiring(arch, bom)
                       if result.name == "External I2C bus contracts"]
    assert not wiring_check.ok
    stored = tmp_path / "QWIIC.kicad_sch"
    stored.write_text("previous attempt\n")
    state = ConversationState(
        project_stem="QWIIC", intent=IntentSlot(goal="Qwiic board"),
        functional_spec=FunctionalSpec(blocks=[]), architecture=arch, bom=bom,
    )
    with pytest.raises(SynthesisValidationError) as raised:
        run(state, tmp_path)
    assert raised.value.artifacts is None
    assert raised.value.failures[0].name == "External I2C bus contracts"
    assert list(tmp_path.iterdir()) == [stored]
    assert stored.read_text() == "previous attempt\n"
