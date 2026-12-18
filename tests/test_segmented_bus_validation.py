"""Recheck a compiled switched I²C bus using fitted contacts and bias paths."""
from types import SimpleNamespace

import pytest

from kicraft.design.models import Architecture, BomPart, IntentSlot, NetConnection, PinEndpoint
from kicraft.design.synthesis.validation import check_reviewed_i2c_address_assignments
from kicraft.eval.composition_controls import public_cases
from kicraft.server.resolution import resolve_topology
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def constructed(tmp_path_factory):
    case = next(case for case in public_cases() if case["id"] == "E2")
    source = IntentSlot.model_validate(case["input"])
    runtime = SimpleNamespace(request=lambda *_args, **_kwargs: {
        "strategy": "tca9548a-i2c-switch@1", "segments": [2, 2],
    })
    assignment = resolve_topology(source, source.goal, {}, runtime=runtime, autonomous=True,
                                  arrangement_policy="proposal")
    arch, bom = _construct(source, tmp_path_factory.mktemp("switched_bus"), assignment.draft)
    return Architecture.model_validate(arch), bom


@pytest.fixture
def board(constructed):
    return tuple(row.model_copy(deep=True) for row in constructed)


def _switch(bom):
    return next(part for part in bom.parts if part.mpn == "TCA9548APWR")


def _line(bom, part, pin):
    return next(line for line in bom.connections
                if any(ep.ref == part.ref and ep.pin == pin for ep in line.endpoints))


def _move_pin(bom, part, pin, net):
    source = _line(bom, part, pin)
    endpoint = next(ep for ep in source.endpoints if ep.ref == part.ref and ep.pin == pin)
    source.endpoints.remove(endpoint)
    _add_pin(bom, part, pin, net)


def _add_pin(bom, part, pin, net):
    for line in bom.connections:
        if (line.sheet, line.net_name) == (part.sheet, net):
            line.endpoints.append(PinEndpoint(ref=part.ref, pin=pin))
            return
    bom.connections.append(NetConnection(sheet=part.sheet, net_name=net,
                                         endpoints=[PinEndpoint(ref=part.ref, pin=pin)]))


def test_reused_addresses_are_reachable_one_channel_at_a_time(constructed):
    arch, bom = constructed
    switch = _switch(bom)
    sensors = [part for part in bom.parts if part.mpn == "BME280"]
    straps = []
    for sda, scl in (("4", "5"), ("6", "7")):
        pair = _line(bom, switch, sda).net_name, _line(bom, switch, scl).net_name
        attached = [part for part in sensors if tuple(_line(bom, part, pin).net_name
                                                     for pin in ("3", "4")) == pair]
        straps.append(sorted(_line(bom, part, "5").net_name for part in attached))
    assert straps == [sorted(("GND", _line(bom, switch, "24").net_name))] * 2
    result = check_reviewed_i2c_address_assignments(arch, bom)
    assert result.ok, result.offenders


@pytest.mark.parametrize(("fault", "code"), [
    ("unreviewed switch", "E_I2C_SWITCH_OWNER"),
    ("missing switch owner", "E_I2C_SWITCH_SUPPORT"),
    ("incorrect bypass", "E_I2C_SWITCH_SUPPORT"),
    ("not fitted reset pull-up", "E_I2C_SWITCH_SUPPORT"),
    ("unproved switching mode", "E_I2C_SWITCH_MODE"),
    ("floating inactive contact", "E_I2C_SWITCH_CONTACT"),
    ("wired inactive contact", "E_I2C_SWITCH_CONTACT"),
    ("wrong switch address", "E_I2C_ADDRESS_UNPROVEN"),
    ("joined channels", "E_I2C_SWITCH_TOPOLOGY"),
    ("broken hierarchy", "E_I2C_SWITCH_TOPOLOGY"),
    ("unknown upstream contact", "E_I2C_SWITCH_CONTACT"),
    ("swapped controller pads", "E_I2C_SWITCH_CONTROLLER"),
    ("target crosses channels", "E_I2C_SWITCH_TARGET"),
    ("SPI-mode sensor", "E_I2C_MODE_UNPROVEN"),
    ("duplicate target address", "E_I2C_ADDRESS_COLLISION"),
    ("5 V supply", "E_I2C_DOMAIN"),
])
def test_segment_contract_rejects_changed_copper_and_ownership(board, fault, code):
    arch, bom = board
    switch = _switch(bom)
    manifest = next(row for row in bom.recipe_ownership if switch.ref in row.refs)
    vdd = _line(bom, switch, "24").net_name
    upstream = _line(bom, switch, "23").net_name
    branch = _line(bom, switch, "4").net_name
    sensors = [p for p in bom.parts if p.mpn == "BME280" and _line(bom, p, "3").net_name == branch]
    if fault == "unreviewed switch":
        switch.mpn = "PCA9548APW"
    elif fault == "missing switch owner":
        bom.recipe_ownership.remove(manifest)
    elif fault == "incorrect bypass":
        next(p for p in bom.parts if p.ref in manifest.refs and p.recipe_role == "bypass").value = "10nF"
    elif fault == "not fitted reset pull-up":
        next(p for p in bom.parts if p.ref in manifest.refs and p.recipe_role == "reset_pullup").assembly = False
    elif fault == "unproved switching mode":
        manifest.assertions.clear()
    elif fault == "floating inactive contact":
        bom.no_connect_pins.remove(PinEndpoint(ref=switch.ref, pin="8"))
    elif fault == "wired inactive contact":
        _add_pin(bom, switch, "8", branch)
    elif fault == "wrong switch address":
        _move_pin(bom, switch, "1", vdd)
    elif fault == "joined channels":
        _move_pin(bom, switch, "6", branch)
    elif fault == "broken hierarchy":
        arch.inter_sheet_nets.remove(next(net for net in arch.inter_sheet_nets if net.name == branch))
    elif fault == "unknown upstream contact":
        added = BomPart(ref="J999", value="external bus", symbol="Connector_Generic:Conn_01x02",
                        footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
                        sheet=switch.sheet)
        bom.parts.append(added)
        _add_pin(bom, added, "1", upstream)
        _add_pin(bom, added, "2", "GND")
    elif fault == "swapped controller pads":
        mcu = next(p for p in bom.parts if p.recipe_role == "mcu")
        _move_pin(bom, mcu, "8", _line(bom, switch, "22").net_name)
        _move_pin(bom, mcu, "9", upstream)
    elif fault == "target crosses channels":
        _move_pin(bom, sensors[0], "3", _line(bom, switch, "6").net_name)
    elif fault == "SPI-mode sensor":
        _move_pin(bom, sensors[0], "2", "GND")
    elif fault == "duplicate target address":
        high = next(p for p in sensors if _line(bom, p, "5").net_name == vdd)
        _move_pin(bom, high, "5", "GND")
    elif fault == "5 V supply":
        arch.rail_voltages[vdd] = 5.0
    result = check_reviewed_i2c_address_assignments(arch, bom)
    assert not result.ok and any(row.startswith(code) for row in result.offenders), result.offenders


def test_bias_budget_counts_both_sides_of_only_the_selected_channel(board):
    arch, bom = board
    switch = _switch(bom)
    line = _line(bom, switch, "4").net_name
    supply = _line(bom, switch, "24").net_name
    for index in (1, 2):
        resistor = BomPart(ref=f"R99{index}", value="4.7k", symbol="Device:R",
                           footprint="Resistor_SMD:R_0603_1608Metric", sheet=switch.sheet)
        bom.parts.append(resistor)
        _add_pin(bom, resistor, "1", supply)
        _add_pin(bom, resistor, "2", line)
        result = check_reviewed_i2c_address_assignments(arch, bom)
        if index == 1:
            assert result.ok, result.offenders
    # Four downstream pulls would still meet the local sink limit, but the
    # additional upstream pull pushes only this selected path beyond 3 mA.
    assert not result.ok
    failures = [row for row in result.offenders if "combined 3 mA sink budget" in row]
    assert failures and all("channel 0" in row for row in failures)
