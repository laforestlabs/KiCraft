from __future__ import annotations

import pytest

from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.synthesis.validation import check_requirement_physical_realization
from kicraft.server import reviewed_can, reviewed_rp2040, reviewed_stm
from kicraft.server.reviewed_filter import _construct


def _physical(identifier, component):
    return dict(kind="physical", original_obligation_id=identifier, component_class=component)


def _quantitative(identifier, quantity, value, unit):
    return dict(kind="quantitative", original_obligation_id=identifier,
                quantity=quantity, relation="equal", value=value, unit=unit)


def _count(identifier, subject, minimum=1):
    return dict(kind="quantity", original_obligation_id=identifier, subject=subject, minimum=minimum)


def _interface(identifier, protocol):
    return dict(kind="external_interface", original_obligation_id=identifier, protocol=protocol)


@pytest.fixture
def stm():
    return IntentSlot(goal="Clocked development target", named_parts=["STM32F103", "USB-C"], obligations=[
        _physical("processor", "microcontroller"), _physical("receptacle", "usb-c-connector"),
        _count("receptacle-count", "usb-c-connector"), _interface("usb-data", "usb 2.0 device"),
        _physical("oscillator", "crystal"), _count("oscillator-count", "crystal"),
        _quantitative("hse", "crystal frequency", 8000, "kHz"),
        _physical("debug-header", "pin-header"), _count("header-count", "pin-header"),
        _interface("debug-protocol", "swd"), _physical("buttons", "pushbutton"),
        _count("button-count", "pushbutton", 2),
    ])


@pytest.fixture
def rp():
    return IntentSlot(goal="A custom breakout for the RP2040 GPIO",
                      named_parts=["RP2040", "QSPI flash", "USB-C"], obligations=[
        _physical("processor", "microcontroller"), _physical("boot-storage", "flash-memory"),
        _count("boot-storage-count", "qspi flash"),
        _physical("receptacle", "usb-c-connector"), _physical("oscillator", "crystal"),
        _interface("external-usb", "usb-c"),
        dict(kind="fabrication", original_obligation_id="edge-banks", feature="castellated-edge"),
        _quantitative("package", "microcontroller package pins", 56, "pins"),
        _quantitative("clock", "crystal frequency", 12_000_000, "Hz"),
    ])


def _owned(requirement):
    return {row.original_obligation_id for row in requirement.obligations}


def _compile(contract, source, root):
    draft = contract.prepare(source)
    assert draft.spec.obligations == draft.architecture.obligations == source.obligations
    raw, bom = _construct(source, root, draft)
    architecture = Architecture.model_validate(raw)
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in source.obligations
    }
    owned = {row.original_obligation_id: row for r in architecture.requirements for row in r.obligations}
    assert all(owned[row.original_obligation_id] == row for row in source.obligations
               if row.kind != "quantity")
    contract.verify(bom)
    result = check_requirement_physical_realization(architecture, bom)
    assert result.ok, result.offenders
    return architecture, bom


def test_stm_proves_usb_device_and_swd_in_their_own_circuits(stm, tmp_path):
    architecture, bom = _compile(reviewed_stm, stm, tmp_path)
    usb = next(r for r in architecture.requirements if r.id == "usb")
    core = next(r for r in architecture.requirements if r.id == "core")
    assert {"receptacle", "usb-data"} <= _owned(usb)
    assert {"hse", "oscillator", "debug-header", "debug-protocol"} <= _owned(core)
    assert {claim.original_obligation_id for claim in architecture.obligations if claim.kind == "quantity"} == {
        "receptacle-count", "oscillator-count", "header-count", "button-count",
    }
    header = next(p for p in bom.parts if p.recipe_role == "program_header")
    for net in bom.connections:
        for pin in net.endpoints:
            if pin.ref == header.ref:
                pin.pin = {"1": "2", "2": "1"}.get(pin.pin, pin.pin)
    result = check_requirement_physical_realization(architecture, bom)
    assert not result.ok and any("external protocol 'swd'" in row for row in result.offenders)


def test_rp_proves_port_to_native_phy_and_retains_package_fact(rp, tmp_path):
    architecture, bom = _compile(reviewed_rp2040, rp, tmp_path)
    assert "package" in _owned(next(r for r in architecture.requirements if r.id == "core"))
    mcu = next(p for p in bom.parts if p.recipe_role == "mcu")
    for net in bom.connections:
        for pin in net.endpoints:
            if pin.ref == mcu.ref:
                pin.pin = {"46": "47", "47": "46"}.get(pin.pin, pin.pin)
    result = check_requirement_physical_realization(architecture, bom)
    assert not result.ok and any("external protocol 'usb-c'" in row for row in result.offenders)
    next(row for row in rp.obligations if row.original_obligation_id == "package").value = 57
    with pytest.raises(ValueError, match="QFN-56"):
        reviewed_rp2040.prepare(rp)


def test_stm_does_not_treat_pin_count_or_unrelated_protocol_as_equivalent(stm):
    count = next(row for row in stm.obligations if row.original_obligation_id == "header-count")
    count.minimum = 2
    with pytest.raises(ValueError, match="header count"):
        reviewed_stm.prepare(stm)
    count.minimum = 1
    next(row for row in stm.obligations if row.original_obligation_id == "usb-data").protocol = "usb-pd"
    with pytest.raises(ValueError, match="usb-data: unsupported"):
        reviewed_stm.prepare(stm)


def test_can_proves_d_sub_and_termination_resistor_without_claiming_a_fitted_switch(tmp_path):
    source = IntentSlot(goal="A configurable CAN interface", named_parts=["STM32", "SN65HVD230", "DB9"], obligations=[
        _physical("controller", "microcontroller"), _physical("transceiver", "can-transceiver"),
        _physical("socket", "d-sub-connector"), _physical("termination-element", "resistor"),
        dict(kind="adjustability", original_obligation_id="termination-control",
             parameter="CAN bus termination", mechanism="switch"),
    ])
    architecture, _ = _compile(reviewed_can, source, tmp_path)
    assert "termination-element" in _owned(next(r for r in architecture.requirements if r.id == "phy"))
    source = IntentSlot.model_validate({
        **source.model_dump(), "obligations": [*source.model_dump()["obligations"], _physical("pole", "switch")],
    })
    with pytest.raises(ValueError, match="solder link does not provide a fitted switch"):
        reviewed_can.prepare(source)
