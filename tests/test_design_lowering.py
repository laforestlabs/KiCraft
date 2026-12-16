import json
import math

import pytest

from kicraft.design.lowering import lower_requirement, lowerer_contract_diagnostic
from kicraft.design.models import CircuitRequirement
from kicraft.server.stage_work_units import (
    StageWorkUnit,
    deterministic_bom_candidate,
    deterministic_wiring_candidate,
    merge_bom_units,
    plan_stage_work_units,
    validate_unit_candidate,
)


def _requirement(family: str, *, parameters=None, ports=None) -> CircuitRequirement:
    return CircuitRequirement(
        id="block",
        sheet="MAIN",
        role="analog_block",
        family=family,
        parameters=parameters or {},
        ports=ports or {},
    )


def _state(requirement: CircuitRequirement, parts=None) -> dict:
    return {
        "architecture": {
            "sheets": [{"name": "MAIN"}],
            "requirements": [requirement.model_dump(mode="json")],
            "recipe_selections": [],
            "power_nets": ["GND"],
            "inter_sheet_nets": [],
        },
        "bom": {"parts": parts or []},
    }


def test_tmp102_temperature_lowerer_owns_power_i2c_and_address():
    req = _requirement("tmp102-temperature", ports={
        "vdd": "+3V3", "gnd": "GND", "sda": "SDA", "scl": "SCL",
    })
    artifact = lower_requirement(req)
    sensor = next(group for group in artifact.groups if group.role == "sensor")
    assert sensor.mpn == "TMP102AIDRLR"
    assert {pin.pin: pin.net for pin in artifact.pins if pin.role == "sensor"} == {
        "1": "SCL", "2": "GND", "4": "GND", "5": "+3V3", "6": "SDA",
    }
    assert {(pin.role, pin.pin) for pin in artifact.no_connects} == {("sensor", "3")}
    for role, net in (("bypass", "GND"), ("sda_pullup", "SDA"), ("scl_pullup", "SCL")):
        assert {pin.pin: pin.net for pin in artifact.pins if pin.role == role} == {
            "1": "+3V3", "2": net,
        }
    shorted = req.model_copy(update={"ports": {**req.ports, "sda": "SCL"}})
    with pytest.raises(ValueError):
        lower_requirement(shorted)


def test_tmp102_export_reconstructs_each_canonical_owner_and_rejects_spoof(tmp_path):
    from collections import defaultdict
    from kicraft.design.models import Architecture, BOM, BomPart, NetConnection, PinEndpoint
    from kicraft.design.synthesis.autoplacer import write_autoplacer_json

    requirements = [
        _requirement("tmp102-temperature", ports={
            "vdd": "+3V3", "gnd": "GND", "sda": f"SDA{i}", "scl": f"SCL{i}",
        }).model_copy(update={"id": f"sensor{i}"})
        for i in (1, 2)
    ]
    parts = []
    nets = defaultdict(list)
    for i, requirement in enumerate(requirements, 1):
        artifact = lower_requirement(requirement)
        refs = {"sensor": f"U{i}", "bypass": f"C{i}",
                "sda_pullup": f"R{2*i-1}", "scl_pullup": f"R{2*i}"}
        for group in artifact.groups:
            parts.append(BomPart(
                ref=refs[group.role], value=group.value, symbol=group.symbol,
                footprint=group.footprint, sheet="MAIN", mpn=group.mpn,
                resolution_source="lowerer", resolution_id=artifact.lowerer_id,
                lowering_requirement_id=requirement.id, lowering_role=group.role,
                lowering_index=0,
            ))
        for pin in artifact.pins:
            nets[pin.net].append(PinEndpoint(ref=refs[pin.role], pin=pin.pin))
    bom = BOM(parts=parts, connections=[
        NetConnection(net_name=net, endpoints=endpoints, sheet="MAIN")
        for net, endpoints in nets.items()
    ])
    arch = Architecture(
        requirements=requirements,
        sheets=[{"name": "MAIN", "stem": "MAIN", "function": "Sensors"}],
        power_nets=["+3V3", "GND"], inter_sheet_nets=[],
    )
    out = write_autoplacer_json(tmp_path, "OWNERS", arch, bom)
    specs = json.loads(out.read_text())["local_bypasses"]
    assert [(s["owner_ref"], s["bypass_ref"]) for s in specs] == [("U1", "C1"), ("U2", "C2")]
    assert all(s["power_pins"] == ["5", "1"] and s["ground_pins"] == ["2", "2"]
               and s["max_distance_mm"] == 2.5 for s in specs)
    # A DTO cannot steal the other requirement's bypass despite a common rail.
    next(p for p in bom.parts if p.ref == "C1").lowering_requirement_id = "sensor2"
    with pytest.raises(ValueError, match="canonical BOM/wiring ownership"):
        write_autoplacer_json(tmp_path, "BAD", arch, bom)


def test_tmp102_merge_reconstructs_role_provenance_not_candidate_metadata():
    reqs = [
        _requirement("tmp102-temperature", ports={
            "vdd": "+3V3", "gnd": "GND", "sda": f"SDA{i}", "scl": f"SCL{i}",
        }).model_copy(update={"id": f"sensor{i}"})
        for i in (1, 2)
    ]
    state = _state(reqs[0])
    state["architecture"]["requirements"] = [r.model_dump(mode="json") for r in reqs]
    units = tuple(StageWorkUnit(f"bom-r00{i}", "bom", "MAIN", requirement_ids=(r.id,))
                  for i, r in enumerate(reqs))
    candidates = {}
    for unit in units:
        candidate = deterministic_bom_candidate(unit, state)
        candidate["_lowering_roles"] = {"bypass": {"lowering_role": "sensor"}}
        candidates[unit.unit_id] = candidate
    _, _, provenance, _, _ = merge_bom_units(units, candidates, state)
    for requirement in reqs:
        owned = [v for v in provenance.values()
                 if v["lowering_requirement_id"] == requirement.id]
        assert {v["lowering_role"] for v in owned} == {
            "sensor", "bypass", "sda_pullup", "scl_pullup",
        }


def test_tmp102_qualified_ti_land_pattern():
    from pathlib import Path

    import pcbnew

    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.parts_library.manifest import load_manifest, verify_content_hash

    req = _requirement("tmp102-temperature", ports={
        "vdd": "+3V3", "gnd": "GND", "sda": "SDA", "scl": "SCL",
    })
    sensor = next(g for g in lower_requirement(req).groups if g.role == "sensor")
    record = reviewed_part("TMP102AIDRLR")
    assert (sensor.symbol, sensor.footprint) == (record.symbol, record.footprint)
    assert record.lcsc == "C99269"
    bundle = Path("kicraft/parts_library/tmp102aidrlr")
    manifest = load_manifest(bundle)
    assert verify_content_hash(bundle, manifest)
    footprint, _ = load_footprint(pcbnew, *sensor.footprint.split(":"), project_root=Path("."))
    pads = {pad.GetNumber(): pad for pad in footprint.Pads()}
    locations = {
        "1": (-0.74, -0.5), "2": (-0.74, 0.0), "3": (-0.74, 0.5),
        "4": (0.74, 0.5), "5": (0.74, 0.0), "6": (0.74, -0.5),
    }
    assert set(pads) == set(locations)
    for number, pad in pads.items():
        assert (pcbnew.ToMM(pad.GetPosition().x), pcbnew.ToMM(pad.GetPosition().y)) == locations[number]
        assert (pcbnew.ToMM(pad.GetSize().x), pcbnew.ToMM(pad.GetSize().y)) == (0.67, 0.30)
        assert pad.GetShape() == pcbnew.PAD_SHAPE_ROUNDRECT
        assert pcbnew.ToMM(pad.GetRoundRectCornerRadius()) == pytest.approx(0.05)
        assert pcbnew.ToMM(pad.GetLocalSolderMaskMargin()) == pytest.approx(0.05)
        assert all(pad.GetLayerSet().Contains(layer) for layer in (pcbnew.F_Cu, pcbnew.F_Mask, pcbnew.F_Paste))
    assert pcbnew.ToMM(pads["2"].GetPosition().y - pads["1"].GetPosition().y - pads["1"].GetSize().y) == pytest.approx(0.20)


def test_verified_lowerer_can_own_an_exact_part_used_inside_an_active_recipe():
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution

    requirement = CircuitRequirement(
        id="usb",
        sheet="USB",
        role="connector",
        family="usb-c-breakout",
        exact_part="TYPE-C-31-M-12",
        ports={"vbus": "VBUS", "gnd": "GND"},
    )
    architecture = {
        "topologies": {},
        "rail_voltages": {"VBUS": 5.0},
        "comms_protocols": [],
        "mcu_present": False,
        "sheets": [{"name": "USB", "stem": "USB", "function": "Passive receptacle"}],
        "power_nets": ["VBUS", "GND"],
        "inter_sheet_nets": [],
        "assumptions": [],
        "requirements": [requirement.model_dump()],
    }
    resolved = apply_architecture_recipe_resolution(architecture)
    assert resolved.recipe_selections == []
    artifact = lower_requirement(resolved.requirements[0])
    assert [group.reference_prefix for group in artifact.groups] == ["J"]
    assert {"A5", "B5"} <= {pin.pin for pin in artifact.no_connects}


def _pinout(count: int) -> dict:
    return {"pins": [{"number": str(index)} for index in range(1, count + 1)]}


def test_passive_usb_breakout_carries_exact_symbol_pins_without_terminations():
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = CircuitRequirement(
        id="usb",
        sheet="MAIN",
        role="connector",
        family="usb-c-breakout",
        ports={
            "vbus": "VBUS",
            "gnd": "GND",
            "usb_dp": "D+",
            "usb_dm": "D-",
            "cc1": "CC1",
            "cc2": "CC2",
            "sbu1": "SBU1",
            "sbu2": "SBU2",
        },
    )
    artifact = lower_requirement(requirement)
    assert [group.reference_prefix for group in artifact.groups] == ["J"]
    by_pin = {pin.pin: pin.net for pin in artifact.pins}
    assert len(artifact.pins) == len(by_pin)
    assert set(by_pin) | {pin.pin for pin in artifact.no_connects} == {
        pin["number"] for pin in lookup_pins(artifact.groups[0].symbol, all_units=True)["pins"]
    }
    assert {by_pin["A6"], by_pin["B6"]} == {"D+"}
    assert {by_pin["A7"], by_pin["B7"]} == {"D-"}
    assert {by_pin["A1B12"], by_pin["B1A12"]} == {"GND"}
    assert {by_pin["A4B9"], by_pin["B4A9"]} == {"VBUS"}
    assert by_pin["A5"] == "CC1"
    assert by_pin["B5"] == "CC2"
    assert {pin.pin for pin in artifact.no_connects} == {"1", "2", "3", "4"}
    assert not any(pin in by_pin for pin in ("1", "2", "3", "4"))
    wider = requirement.model_copy(update={"ports": {**requirement.ports, "tx1p": "TX1+"}})
    state = _state(wider)
    state["architecture"]["sheets"][0]["function"] = "USB-C receptacle breakout"
    unit = StageWorkUnit("bom-r000", "bom", "MAIN", requirement_ids=("usb",))
    candidate = deterministic_bom_candidate(unit, state)
    assert candidate["groups"][0]["symbol"] == "Connector:USB_C_Receptacle"


def test_superspeed_breakout_uses_real_contacts_without_usb2_substitution():
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    ports = {
        "vbus": "VBUS",
        "gnd": "GND",
        "cc1": "CC1",
        "cc2": "CC2",
        "sbu1": "SBU1",
        "sbu2": "SBU2",
        "usb_dp": "D+",
        "usb_dm": "D-",
        "tx1p": "TX1+",
        "tx1n": "TX1-",
        "tx2p": "TX2+",
        "tx2n": "TX2-",
        "rx1p": "RX1+",
        "rx1n": "RX1-",
        "rx2p": "RX2+",
        "rx2n": "RX2-",
    }
    artifact = lower_requirement(_requirement("usb-c-breakout", ports=ports))
    group = artifact.groups[0]
    assert group.mpn == "12401610E4#2A"
    connected = {pin.pin: pin.net for pin in artifact.pins}
    expected = {
        "A1": "GND",
        "A2": "TX1+",
        "A3": "TX1-",
        "A4": "VBUS",
        "A5": "CC1",
        "A6": "D+",
        "A7": "D-",
        "A8": "SBU1",
        "A9": "VBUS",
        "A10": "RX2-",
        "A11": "RX2+",
        "A12": "GND",
        "B1": "GND",
        "B2": "TX2+",
        "B3": "TX2-",
        "B4": "VBUS",
        "B5": "CC2",
        "B6": "D+",
        "B7": "D-",
        "B8": "SBU2",
        "B9": "VBUS",
        "B10": "RX1-",
        "B11": "RX1+",
        "B12": "GND",
    }
    assert connected == expected
    assert {pin.pin for pin in artifact.no_connects} == {"S1"}
    symbol = lookup_pins(group.symbol, all_units=True)
    footprint, _ = load_footprint(pcbnew, *group.footprint.split(":"), project_root=Path("."))
    owned = set(connected) | {pin.pin for pin in artifact.no_connects}
    assert {pad.GetNumber() for pad in footprint.Pads() if pad.GetNumber()} == owned
    assert {pin["number"] for pin in symbol["pins"]} == owned
    assert {
        pin["number"]: pin["name"]
        for pin in symbol["pins"]
        if pin["number"] in ("A2", "A3", "B2", "B3", "A10", "A11", "B10", "B11")
    } == {pin: expected[pin] for pin in ("A2", "A3", "B2", "B3", "A10", "A11", "B10", "B11")}


@pytest.mark.parametrize("exposed", [{}, {"tx1p": "TX1+", "tx1n": "TX1-"}])
def test_exact_superspeed_subset_disconnects_every_omitted_contact(exposed):
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        "usb-c-breakout", ports={"vbus": "VBUS", "gnd": "GND", **exposed}
    ).model_copy(update={"exact_part": "12401610E4#2A"})
    artifact = lower_requirement(requirement)
    connected = {pin.pin: pin.net for pin in artifact.pins}
    disconnected = {pin.pin for pin in artifact.no_connects}
    expected_nc = {
        "S1",
        "A2",
        "A3",
        "B2",
        "B3",
        "A10",
        "A11",
        "B10",
        "B11",
        "A5",
        "B5",
        "A6",
        "B6",
        "A7",
        "B7",
        "A8",
        "B8",
    } - ({"A2", "A3"} if exposed else set())
    assert disconnected == expected_nc
    assert set(connected).isdisjoint(disconnected)
    assert set(connected) | disconnected == {
        pin["number"] for pin in lookup_pins(artifact.groups[0].symbol, all_units=True)["pins"]
    }
    if exposed:
        assert connected["A2"] == "TX1+"
        assert connected["A3"] == "TX1-"
    state = _state(
        requirement,
        parts=[
            {
                "ref": "J1",
                "sheet": "MAIN",
                "symbol": artifact.groups[0].symbol,
                "resolution_source": "lowerer",
                "resolution_id": artifact.lowerer_id,
                "lowering_requirement_id": requirement.id,
                "lowering_role": "connector",
            }
        ],
    )
    extras = {"symbol_pinouts": {"J1": lookup_pins(artifact.groups[0].symbol, all_units=True)}}
    (unit,) = plan_stage_work_units("wiring", state, extras)
    candidate = deterministic_wiring_candidate(unit, state, extras)
    assert {row["pin"] for row in candidate["pins"] if row.get("no_connect")} == disconnected
    assert {row["pin"]: row["net"] for row in candidate["pins"] if row.get("net")} == connected


@pytest.mark.parametrize("exact_part", ["TYPE-C-31-M-12", "USB4085"])
def test_superspeed_never_substitutes_for_another_exact_connector(exact_part):
    requirement = _requirement(
        "usb-c-breakout", ports={"vbus": "VBUS", "gnd": "GND", "tx1p": "TX1+"}
    ).model_copy(update={"exact_part": exact_part})
    with pytest.raises(ValueError):
        lower_requirement(requirement)


@pytest.mark.parametrize("exact_part", ["12401610E4#2A", "12401610E4-2A"])
def test_either_documented_order_code_names_the_reviewed_superspeed_receptacle(exact_part):
    """Amphenol documents one 12401610E4 receptacle under both order-code spellings.

    The reviewed inventory keeps a record per spelling on one symbol/footprint pair ("the same
    part and the same pair, deliberately separate identities so a design may assert either
    documented order code"), so a draft naming the hyphen spelling is asking for the device this
    build places -- not for another connector. Live usb-c-full-breakout runs
    consolidation_r7/consolidation_r15 asserted one spelling each, and the build refused the
    hyphen one, so the only accepted shape was an identity no catalogue exposes.
    """
    requirement = _requirement(
        "usb-c-breakout", ports={"vbus": "VBUS", "gnd": "GND", "tx1p": "TX1+"}
    ).model_copy(update={"exact_part": exact_part})
    artifact = lower_requirement(requirement)
    (group,) = artifact.groups
    assert (group.symbol, group.footprint) == (
        "Connector:USB_C_Receptacle",
        "Connector_USB:USB_C_Receptacle_Amphenol_12401610E4-2A",
    )
    # The design's own spelling of the one device is carried, so the BOM states what was asked.
    assert group.mpn == group.value == exact_part


@pytest.mark.parametrize(
    "ports",
    [
        {"vbus": "VBUS", "gnd": "GND"},
        {"vbus": "VBUS", "gnd": "GND", "cc1": "PD_CC1", "cc2": "PD_CC2"},
    ],
)
def test_passive_usb_subset_explicitly_disconnects_unexposed_signal_pins(ports):
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement("usb-c-breakout", ports=ports)
    artifact = lower_requirement(requirement)
    assert [group.reference_prefix for group in artifact.groups] == ["J"]
    connected = {pin.pin: pin.net for pin in artifact.pins}
    disconnected = {pin.pin for pin in artifact.no_connects}
    assert disconnected == {"1", "2", "3", "4", "A6", "B6", "A7", "B7", "A8", "B8"} | (
        set() if "cc1" in ports else {"A5", "B5"}
    )
    assert set(connected).isdisjoint(disconnected)
    assert set(connected) | disconnected == {
        pin["number"] for pin in lookup_pins(artifact.groups[0].symbol, all_units=True)["pins"]
    }
    if "cc1" in ports:
        assert connected["A5"] == "PD_CC1"
        assert connected["B5"] == "PD_CC2"

    state = _state(requirement)
    state["bom"]["parts"] = [
        {
            "ref": "J1",
            "sheet": "MAIN",
            "symbol": artifact.groups[0].symbol,
            "resolution_source": "lowerer",
            "resolution_id": artifact.lowerer_id,
            "lowering_requirement_id": requirement.id,
            "lowering_role": "connector",
        }
    ]
    extras = {"symbol_pinouts": {"J1": lookup_pins(artifact.groups[0].symbol, all_units=True)}}
    (unit,) = plan_stage_work_units("wiring", state, extras)
    candidate = deterministic_wiring_candidate(unit, state, extras)
    assert {row["pin"] for row in candidate["pins"] if row.get("no_connect")} == disconnected
    assert {row["pin"]: row["net"] for row in candidate["pins"] if row.get("net")} == connected


@pytest.mark.parametrize(
    ("exact_part", "shell_pins"),
    [("TYPE-C-31-M-12", {"1", "2", "3", "4"}), ("12401610E4#2A", {"S1"})],
)
def test_explicit_usb_shield_binding_is_not_grounded_or_disconnected(exact_part, shell_pins):
    requirement = _requirement(
        "usb-c-breakout", ports={"vbus": "VBUS", "gnd": "GND", "shield": "CHASSIS"}
    ).model_copy(update={"exact_part": exact_part})
    artifact = lower_requirement(requirement)
    connected = {pin.pin: pin.net for pin in artifact.pins}
    assert {connected[pin] for pin in shell_pins} == {"CHASSIS"}
    assert shell_pins.isdisjoint(pin.pin for pin in artifact.no_connects)

    grounded = lower_requirement(
        requirement.model_copy(update={"ports": {**requirement.ports, "shield": "GND"}})
    )
    assert {pin.net for pin in grounded.pins if pin.pin in shell_pins} == {"GND"}


@pytest.mark.parametrize(
    "ports",
    [
        {"vbus": "VBUS"},
        {"vbus": "VBUS", "gnd": "GND", "unknown_lane": "TX+"},
        {"vbus": "VBUS", "gnd": "GND", "cc1": ""},
    ],
)
def test_passive_usb_lowerer_refuses_unproven_or_unsupported_bindings(ports):
    with pytest.raises(ValueError):
        lower_requirement(_requirement("usb-c-breakout", ports=ports))


def test_lowerer_registry_matches_exact_family_without_ordered_fallback():
    assert lower_requirement(_requirement("pin_header_extra", ports={"one": "N"})) is None
    assert lower_requirement(_requirement("unknown", ports={"one": "N"})) is None
    assert lower_requirement(_requirement("pin-header", ports={"pin1": "N"})) is not None


@pytest.mark.parametrize(
    ("family", "rows", "count"),
    [
        ("pin-header", 1, 4),
        ("pin-header", 2, 2),
        ("pin-header", 2, 8),
        ("spi-header", 1, 6),
    ],
)
def test_pin_header_lowerer_preserves_real_contact_geometry(family, rows, count):
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        family,
        parameters={"rows": rows},
        ports={f"pin{index}": f"NET{index}" for index in range(1, count + 1)},
    )
    artifact = lower_requirement(requirement)
    group = artifact.groups[0]
    symbol = lookup_pins(group.symbol, all_units=True)
    footprint, _ = load_footprint(pcbnew, *group.footprint.split(":"), project_root=Path("."))
    contacts = {str(index) for index in range(1, count + 1)}
    assert {pin["number"] for pin in symbol["pins"]} == contacts
    assert {pad.GetNumber() for pad in footprint.Pads()} == contacts
    assert {pin.pin for pin in artifact.pins} == contacts
    assert sorted((
        len({pad.GetPosition().x for pad in footprint.Pads()}),
        len({pad.GetPosition().y for pad in footprint.Pads()}),
    )) == sorted((rows, count // rows))


@pytest.mark.parametrize(
    ("count", "mpn", "lcsc"),
    [(9, "ds1021-1x9sf11-b", "C7430365"), (24, "ds1021-1x24sf11-b", "C7430380")],
)
def test_generic_header_bom_selects_a_reviewed_order_and_its_land(count, mpn, lcsc):
    from pathlib import Path

    import pcbnew

    from kicraft.design.part_identity import physical_inventory_record
    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        "pin-header", ports={f"pin{i}": f"NET{i}" for i in range(count, 0, -1)}
    )
    unit = StageWorkUnit("bom-r000", "bom", "MAIN", requirement_ids=(requirement.id,))
    (group,) = deterministic_bom_candidate(unit, _state(requirement))["groups"]
    assert group["mpn"] == mpn
    record = physical_inventory_record(
        mpn=group["mpn"], symbol=group["symbol"], footprint=group["footprint"],
    )
    assert record is not None and record.lcsc == lcsc

    expected_pins = {str(pin) for pin in range(1, count + 1)}
    assert {pin["number"] for pin in lookup_pins(group["symbol"], all_units=True)["pins"]} == expected_pins
    footprint, _ = load_footprint(
        pcbnew, *group["footprint"].split(":"), project_root=Path(".")
    )
    pads = {pad.GetNumber(): pad for pad in footprint.Pads()}
    assert set(pads) == expected_pins
    origin = pads["1"].GetPosition()
    drill = pcbnew.FromMM(1.02)
    for index in range(count):
        pad = pads[str(index + 1)]
        assert pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH
        assert pad.GetDrillSize() == pcbnew.VECTOR2I(drill, drill)
        offset = pad.GetPosition() - origin
        assert (pcbnew.ToMM(offset.x), pcbnew.ToMM(offset.y)) == pytest.approx((0, 2.54 * index))
    assert {pin.pin: pin.net for pin in lower_requirement(requirement).pins} == {
        str(index): f"NET{index}" for index in range(1, count + 1)
    }


@pytest.mark.parametrize("count", [9, 24])
def test_reviewed_header_order_rejects_generic_drill_and_conflicting_gender(count):
    from kicraft.design.part_identity import physical_inventory_record

    requirement = _requirement("pin-header", ports={"pin1": "SIGNAL", f"pin{count}": "GND"})
    (group,) = lower_requirement(requirement).groups
    assert physical_inventory_record(
        mpn=group.mpn, symbol=group.symbol,
        footprint=f"Connector_PinHeader_2.54mm:PinHeader_1x{count:02d}_P2.54mm_Vertical",
    ) is None
    female = requirement.model_copy(
        update={"exact_part": group.mpn, "parameters": {"gender": "female"}}
    )
    with pytest.raises(ValueError, match="male header"):
        lower_requirement(female)


@pytest.mark.parametrize(
    ("identity", "count"),
    [
        ("2.54-1x6P直针", 6), ("TSW-103-07-G-S", 3), ("PM254V-11-04-H85", 4),
        ("DS1021-1x24SF11-B", 24),
    ],
)
def test_exact_reviewed_header_preserves_identity_and_physical_contacts(identity, count):
    from kicraft.design.part_identity import physical_inventory_record
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        "pin-header", ports={f"pin{pin}": f"NET{pin}" for pin in range(1, count + 1)}
    ).model_copy(update={"exact_part": identity})
    artifact = lower_requirement(requirement)
    group = artifact.groups[0]
    assert group.mpn.casefold() == identity.casefold()
    record = physical_inventory_record(
        mpn=group.mpn, symbol=group.symbol, footprint=group.footprint
    )
    assert record is not None and record.identity == identity.casefold()
    assert {pin["number"] for pin in lookup_pins(group.symbol, all_units=True)["pins"]} == {
        str(pin) for pin in range(1, count + 1)
    }
    assert {pin.pin: pin.net for pin in artifact.pins} == {
        str(pin): f"NET{pin}" for pin in range(1, count + 1)
    }


@pytest.mark.parametrize(
    ("component_class", "identity", "count", "native"),
    [
        ("pin-header", "PM254V-11-04-H85", 4, True),
        ("analog-output-header", "PM254V-11-04-H85", 4, False),
        ("pin-header", "640456-5", 5, False),
    ],
)
def test_committed_carrier_class_controls_generic_header_lowering(
    component_class, identity, count, native
):
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [{
            "id": "header", "sheet": "MAIN", "role": "connector",
            "family": "analog-output-header",
            "exact_part": identity,
            "parameters": {"rows": 1},
            "obligation_ids": ["carrier"],
            "declared_ports": [
                {"key": f"pin{pin}", "pin": str(pin), "direction": "bidirectional"}
                for pin in range(1, count + 1)
            ],
        }],
        "obligations": [{
            "kind": "physical", "original_obligation_id": "carrier",
            "component_class": component_class,
        }],
    }
    completed = complete_architecture_payload(payload)
    row = completed["requirements"][0]
    requirement = CircuitRequirement(
        id=row["id"], sheet=row["sheet"], role=row["role"],
        family=row["family"], parameters=row["parameters"], exact_part=row["exact_part"],
        ports={f"pin{pin}": f"NET{pin}" for pin in range(1, count + 1)},
    )
    artifact = lower_requirement(requirement)
    if not native:
        # Neither a narrower physical class nor an exact carrier with unproven
        # primitive geometry may be transferred from its model-owned path.
        assert artifact is None
    else:
        group = artifact.groups[0]
        assert group.mpn.casefold() == identity.casefold()
        assert {pin.pin: pin.net for pin in artifact.pins} == {
            str(pin): f"NET{pin}" for pin in range(1, count + 1)
        }


def test_reserved_header_contacts_are_no_connects_not_a_shared_net():
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        "pin-header",
        ports={"pin1": "NC", "pin2": "SIGNAL", "pin3": "GND", "pin4": "NC"},
    )
    artifact = lower_requirement(requirement)
    state = _state(
        requirement,
        parts=[
            {
                "ref": "J1",
                "sheet": "MAIN",
                "symbol": artifact.groups[0].symbol,
                "resolution_source": "lowerer",
                "resolution_id": artifact.lowerer_id,
                "lowering_requirement_id": requirement.id,
                "lowering_role": "connector",
            }
        ],
    )
    extras = {"symbol_pinouts": {"J1": lookup_pins(artifact.groups[0].symbol, all_units=True)}}
    (unit,) = plan_stage_work_units("wiring", state, extras)
    candidate = deterministic_wiring_candidate(unit, state, extras)
    assert {row["pin"] for row in candidate["pins"] if row.get("no_connect")} == {"1", "4"}
    assert {row["pin"]: row["net"] for row in candidate["pins"] if row.get("net")} == {
        "2": "SIGNAL",
        "3": "GND",
    }


@pytest.mark.parametrize("rows", [16, 1.5, True, "2"])
def test_header_lowerer_does_not_coerce_unsupported_row_choices(rows):
    requirement = _requirement(
        "pin-header",
        parameters={"rows": rows},
        ports={f"pin{index}": f"NET{index}" for index in range(1, 17)},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_header_physical_numbers_survive_sorted_json_round_trip():
    requirement = _requirement(
        "pin-header", ports={f"pin{index}": f"NET{index}" for index in range(1, 17)}
    )
    reordered = json.loads(json.dumps(requirement.model_dump(mode="json"), sort_keys=True))
    expected = {("connector", str(index)): f"NET{index}" for index in range(1, 17)}
    assert {(pin.role, pin.pin): pin.net for pin in lower_requirement(requirement).pins} == expected
    assert {(pin.role, pin.pin): pin.net for pin in lower_requirement(reordered).pins} == expected


@pytest.mark.parametrize(
    "ports",
    [
        {"one": "NET1", "two": "NET2"},
        {"pin0": "NET0", "pin1": "NET1"},
        {"pin01": "NET1", "pin2": "NET2"},
        {"pin1": "NET1", "signal": "NET2"},
        {"pin1": "NET1", "pin2": " "},
    ],
)
def test_header_rejects_ambiguous_contact_contracts(ports):
    with pytest.raises(ValueError):
        lower_requirement(_requirement("pin-header", ports=ports))


def test_header_accepts_a_declared_contact_subset_as_no_connects():
    """A header whose middle positions are unused is a normal board part.

    Live runs 4 (seed 21) and the seed-18 pair declared only the contacts their circuit
    uses -- an "8-pin 0.1 inch header" arriving as ``pin1,pin2,pin3,pin4,pin8`` -- and
    `pin-header@1` refused every draft because it required contiguous ``pin1..pinN``.
    Without an exact part or a stated width, the highest bound position sizes the
    header. Any gaps are individual no-connects.
    """
    requirement = _requirement(
        "pin-header",
        parameters={"rows": 1, "gender": "male"},
        ports={"pin1": "A", "pin2": "B", "pin3": "C", "pin4": "D", "pin8": "H"},
    )
    assert lowerer_contract_diagnostic(requirement) is None
    artifact = lower_requirement(requirement)
    assert artifact.groups[0].symbol == "Connector_Generic:Conn_01x08"
    assert artifact.groups[0].footprint == (
        "Connector_PinHeader_2.54mm:PinHeader_1x08_P2.54mm_Vertical"
    )
    assert {pin.pin: pin.net for pin in artifact.pins} == {
        "1": "A",
        "2": "B",
        "3": "C",
        "4": "D",
        "8": "H",
    }
    assert {row.pin for row in artifact.no_connects} == {"5", "6", "7"}
    # The same shape starting above 1 (the seed-18 "main_header" draft): position 1 is
    # the unused one, and the part is still the 8-way the brief asked for.
    leading = lower_requirement(
        _requirement(
            "pin-header",
            parameters={"rows": 1, "gender": "male"},
            ports={f"pin{index}": f"N{index}" for index in range(2, 9)},
        )
    )
    assert leading.groups[0].symbol == "Connector_Generic:Conn_01x08"
    assert {row.pin for row in leading.no_connects} == {"1"}
    # A genuinely unknown contact still refuses, naming what the contract does publish.
    unknown = lowerer_contract_diagnostic(
        _requirement("pin-header", ports={"pin1": "A", "signal": "B"})
    )
    assert unknown is not None
    assert "does not support ports ['signal']" in unknown.message


@pytest.mark.parametrize(
    "updates",
    [
        {"parameters": {"pin_count": 20}},
        {"parameters": {"pitch_mm": 1.27}},
        {"exact_part": "TSW-118-07-L-D"},
    ],
)
def test_header_physical_constraints_reject_unproven_known_lowerer_claims(updates):
    requirement = _requirement("pin-header", ports={"pin1": "SIGNAL", "pin2": "GND"}).model_copy(
        update=updates
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)
    unit = StageWorkUnit(stage="bom", unit_id="bom:MAIN", sheet="MAIN", requirement_ids=("block",))
    state = _state(requirement)
    state["architecture"]["sheets"][0]["function"] = "2-pin header"
    with pytest.raises(ValueError):
        deterministic_bom_candidate(unit, state)


def test_screw_terminal_rejects_unregistered_row_parameter():
    requirement = _requirement(
        "screw-terminal", parameters={"rows": 2}, ports={"positive": "VIN", "negative": "GND"}
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_selector_cannot_silently_substitute_an_explicit_device():
    requirement = _requirement(
        "voltage_selector_switch",
        parameters={"positions": 3},
        ports={"common": "CFG", "throw_1": "R9", "throw_2": "R12", "gnd": "RETURN"},
    )
    artifact = lower_requirement(requirement.model_copy(update={"exact_part": "SS13D07VG4"}))
    assert artifact.groups[0].mpn == "SS13D07VG4"
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update={"exact_part": "MSK13C02-SZ"}))


def test_internal_switch_bias_cannot_discard_requested_resistor():
    requirement = _requirement(
        "switch-input",
        parameters={"pull_policy": "internal", "resistance": "4.7k"},
        ports={"signal": "BUTTON", "gnd": "GND", "vdd": "3V3"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_r2r_conflicting_parameter_aliases_reject_known_lowerer_claims():
    requirement = _requirement(
        "r2r-ladder",
        parameters={"bits": 2, "r_value": "10k", "r_series": "22k", "two_r_value": "20k"},
        ports={"bit0": "D0", "bit1": "D1", "output": "OUT", "gnd": "GND"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_selector_realizes_common_throws_grounded_frame_and_open_position():
    import json

    ports = json.loads(json.dumps(
        {"common": "CFG", "throw_1": "R9", "throw_2": "R12", "gnd": "FIELD_RETURN"},
        sort_keys=True,
    ))
    artifact = lower_requirement(
        _requirement("voltage_selector_switch", parameters={"positions": 3}, ports=ports)
    )
    assert {pin.pin: pin.net for pin in artifact.pins} == {
        "1": "R9", "2": "CFG", "3": "R12", "5": "FIELD_RETURN", "6": "FIELD_RETURN",
    }
    assert {pin.pin for pin in artifact.no_connects} == {"4"}
    all_throws = lower_requirement(
        _requirement(
            "voltage_selector_switch", parameters={"positions": 3},
            ports={**ports, "throw_3": "R20"},
        )
    )
    assert {pin.pin: pin.net for pin in all_throws.pins} == {
        "1": "R9", "2": "CFG", "3": "R12", "4": "R20",
        "5": "FIELD_RETURN", "6": "FIELD_RETURN",
    }
    assert not all_throws.no_connects


@pytest.mark.parametrize("exact_part", [None, "TL3342F260QG"])
@pytest.mark.parametrize("policy", ["internal", "external"])
@pytest.mark.parametrize(
    ("active_level", "active_net", "pull_role", "idle_net"),
    [("low", "GND", "pullup", "3V3"), ("high", "3V3", "pulldown", "GND")],
)
def test_button_actuation_and_bias_follow_explicit_polarity(
    policy, active_level, active_net, pull_role, idle_net, exact_part
):
    artifact = lower_requirement(
        _requirement(
            "switch-input",
            parameters={"pull_policy": policy, "active_level": active_level},
            ports={"signal": "CONTROL", "vdd": "3V3", "gnd": "GND"},
        ).model_copy(update={"exact_part": exact_part})
    )
    by_pin = {(pin.role, pin.pin): pin.net for pin in artifact.pins}
    expected = {
        ("switch", "1"): "CONTROL",
        ("switch", "2"): active_net,
    }
    if policy == "external":
        expected.update({(pull_role, "1"): idle_net, (pull_role, "2"): "CONTROL"})
    assert by_pin == expected
    assert {group.role for group in artifact.groups} == (
        {"switch", pull_role} if policy == "external" else {"switch"}
    )
    switch = next(group for group in artifact.groups if group.role == "switch")
    if exact_part:
        assert switch.mpn == exact_part


@pytest.mark.parametrize(("voltage", "exact_part", "accepted"), [
    (24, None, True),
    (32, None, True),
    (33, None, False),
    (12, "TL3342F260QG", True),
    (13, "TL3342F260QG", False),
])
def test_button_voltage_respects_selected_exact_identity(voltage, exact_part, accepted):
    requirement = _requirement(
        "switch-input",
        parameters={"voltage": voltage},
        ports={"signal": "CONTROL", "vdd": "CONTROL_SUPPLY", "gnd": "GND"},
    ).model_copy(update={"exact_part": exact_part})
    if accepted:
        artifact = lower_requirement(requirement)
        switch = next(group for group in artifact.groups if group.role == "switch")
        from kicraft.design.part_identity import physical_inventory_record
        record = physical_inventory_record(
            mpn=switch.mpn, symbol=switch.symbol, footprint=switch.footprint
        )
        assert record is not None
        assert record.operating_limits["voltage_v"] >= voltage
        if exact_part:
            assert switch.mpn == exact_part
    else:
        with pytest.raises(ValueError):
            lower_requirement(requirement)



def test_button_catalog_binding_rejects_different_physical_switch():
    from types import SimpleNamespace
    from kicraft.design.cli_app import _lcsc_identity_conflict

    artifact = lower_requirement(_requirement(
        "switch-input", parameters={},
        ports={"signal": "CONTROL", "vdd": "3V3", "gnd": "GND"},
    ))
    switch = next(group for group in artifact.groups if group.role == "switch")
    part = SimpleNamespace(symbol=switch.symbol, footprint=switch.footprint)
    assert _lcsc_identity_conflict(part, {"model": "KMR232NGULCLFS"}) is None
    assert _lcsc_identity_conflict(part, {"model": "TL3342F260QG"}) is not None



@pytest.mark.parametrize(
    ("parameters", "ports"),
    [
        ({"pull_policy": "external"}, {"signal": "CONTROL", "gnd": "GND"}),
        (
            {"pull_policy": "external"},
            {"signal": "CONTROL", "gnd": "GND", "vdd": "GND"},
        ),
        (
            {"pull_policy": "external", "active_level": "toggle"},
            {"signal": "CONTROL", "gnd": "GND", "vdd": "3V3"},
        ),
    ],
)
def test_button_lowerer_refuses_ambiguous_supply_or_actuation(parameters, ports):
    with pytest.raises(ValueError):
        lower_requirement(_requirement("switch-input", parameters=parameters, ports=ports))


@pytest.mark.parametrize("mechanism", ["rotary switch", "potentiometer"])
def test_button_cannot_replace_a_different_adjustment_mechanism(mechanism):
    requirement = CircuitRequirement(
        id="enable", sheet="MAIN", role="user_io", family="switch-input",
        parameters={"pull_policy": "external", "active_level": "high"},
        ports={"signal": "ENABLE", "gnd": "GND", "vdd": "VIN"},
        obligations=[{
            "kind": "adjustability", "original_obligation_id": "enable",
            "parameter": "enable", "mechanism": mechanism,
        }],
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)
    assert lowerer_contract_diagnostic(requirement) is not None


def test_jst_xh_lowerer_selects_the_reviewed_carrier_with_exact_contact_count():
    four = lower_requirement(
        _requirement(
            "jst-xh-connector",
            ports={f"pin{index}": f"NET{index}" for index in range(1, 5)},
        )
    )
    assert four.groups[0].mpn == "B4B-XH-A(LF)(SN)"
    assert four.groups[0].footprint == "Connector_JST:JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical"
    assert {(pin.pin, pin.net) for pin in four.pins} == {
        ("1", "NET1"), ("2", "NET2"), ("3", "NET3"), ("4", "NET4"),
    }

    two = lower_requirement(
        _requirement("jst-xh-connector", ports={"pin1": "A", "pin2": "B"})
    )
    assert two.groups[0].mpn == "B2B-XH-A(LF)(SN)"

    with pytest.raises(ValueError, match="cannot realize"):
        lower_requirement(
            _requirement(
                "jst-xh-connector",
                ports={f"pin{index}": f"NET{index}" for index in range(1, 5)},
            ).model_copy(update={"exact_part": "B2B-XH-A(LF)(SN)"})
        )


@pytest.mark.parametrize(
    ("active_level", "active_net", "idle_net", "pull_role"),
    [("low", "GND", "+3V3", "pullup"), ("high", "+3V3", "GND", "pulldown")],
)
def test_enable_jumper_is_real_hardware_with_deterministic_fitted_and_removed_states(
    active_level, active_net, idle_net, pull_role
):
    artifact = lower_requirement(
        CircuitRequirement(
            id="enable", sheet="POWER", role="user_io", family="switch-input",
            parameters={"pull_policy": "external", "active_level": active_level},
            ports={"signal": "REG_EN", "gnd": "GND", "vdd": "+3V3"},
            obligations=[{
                "kind": "adjustability", "original_obligation_id": "enable",
                "parameter": "enable", "mechanism": "jumper",
            }],
        )
    )
    assert {group.role for group in artifact.groups} == {"jumper", pull_role}
    jumper = next(group for group in artifact.groups if group.role == "jumper")
    assert jumper.mpn == "TSW-102-07-G-S"
    assert jumper.symbol == "Connector_Generic:Conn_01x02"
    assert {(pin.role, pin.pin): pin.net for pin in artifact.pins} == {
        ("jumper", "1"): "REG_EN",
        ("jumper", "2"): active_net,
        (pull_role, "1"): idle_net,
        (pull_role, "2"): "REG_EN",
    }


def test_enable_jumper_accessory_is_qualified_and_exported_without_a_pcb_part(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace
    import zipfile
    from kicraft.eval.artifact_evidence import (
        _bom_parts_digest, _reconcile_inventory, _verified_export_paths,
    )
    from kicraft.design.models import BOM, BomPart
    from kicraft.design.sourcing_policy import validate_bom_accessories
    from kicraft.design.synthesis.fab_export import _write_accessories_csv, _write_bom_csv
    from kicraft.parts_library import jlcparts

    requirement = CircuitRequirement(
        id="enable", sheet="POWER", role="user_io", family="switch-input",
        parameters={"pull_policy": "external", "active_level": "high"},
        ports={"signal": "EN", "gnd": "GND", "vdd": "+3V3"},
        obligations=[{"kind": "adjustability", "original_obligation_id": "enable",
                      "parameter": "enable", "mechanism": "jumper"}],
    )
    artifact = lower_requirement(requirement)
    group = next(g for g in artifact.groups if g.role == "jumper")
    part = BomPart(
        ref="J1", sheet="POWER", value=group.value, symbol=group.symbol,
        footprint=group.footprint, mpn=group.mpn, accessories=group.accessories,
        resolution_source="lowerer", resolution_id=artifact.lowerer_id,
        lowering_requirement_id="enable", lowering_role="jumper", lowering_index=0,
    )
    bom = BOM(parts=[part])
    architecture = SimpleNamespace(requirements=[requirement])
    monkeypatch.setattr(jlcparts, "lookup", lambda cid: {
        "model": "SNT-100-BL-G", "stock": 1,
    } if cid == "C6680974" else None)
    errors, receipt = validate_bom_accessories(bom, architecture)
    assert errors == []
    assert [(row["exact_lcsc"], row["quantity"]) for row in receipt] == [("C6680974", 1)]
    facts = {
        "board_footprints": {"J1": part.footprint},
        "board_pad_observations": [
            {"footprint_pad": "J1.1"}, {"footprint_pad": "J1.2"},
        ],
        "bom_parts": [part.model_dump()], "all_bom_parts": [part.model_dump()],
        "sourcing_validation": {
            "schema_version": 1, "parts_digest": _bom_parts_digest([part.model_dump()]),
            "parts": receipt,
        },
    }
    _reconcile_inventory(facts)
    assert "J1:A1" not in facts["unqualified_source_refs"]
    facts["bom_parts"] = [part.model_dump()]
    facts["sourcing_validation"]["parts"] = []
    _reconcile_inventory(facts)
    assert "J1:A1" in facts["unqualified_source_refs"]

    pcb_csv, accessories_csv = tmp_path / "bom.csv", tmp_path / "accessories.csv"
    _write_bom_csv(pcb_csv, [part.model_dump()])
    assert _write_accessories_csv(accessories_csv, [part.model_dump()])
    with pcb_csv.open(newline="") as stream:
        assert [row["ref"] for row in csv.DictReader(stream)] == ["J1"]
    with accessories_csv.open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert (row["owner_ref"], row["quantity"], row["mpn"], row["lcsc"]) == (
        "J1", "1", "SNT-100-BL-G", "C6680974",
    )

    archive = tmp_path / "board.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("board.gbrjob", "{}")
        package.writestr("board.drl", "")
        package.writestr("board.gtl", "")
        package.write(accessories_csv, "accessories.csv")
    assert _verified_export_paths(tmp_path, [archive], [part.model_dump()]) == ["board.zip"]
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("board.gbrjob", "{}")
        package.writestr("board.drl", "")
        package.writestr("board.gtl", "")
    assert not _verified_export_paths(tmp_path, [archive], [part.model_dump()])

    part.accessories = ()
    errors, _ = validate_bom_accessories(bom, architecture)
    assert any("required lowerer accessories" in error for error in errors)
    part.accessories = group.accessories
    monkeypatch.setattr(jlcparts, "lookup", lambda cid: {"model": "SNT-100-BL-G", "stock": 0})
    errors, _ = validate_bom_accessories(bom, architecture)
    assert any("stock 0" in error for error in errors)


def test_enable_jumper_refuses_an_internal_pull_or_unbounded_raw_supply():
    def requirement(parameters, vdd="+3V3"):
        return CircuitRequirement(
            id="enable", sheet="POWER", role="user_io", family="switch-input",
            parameters=parameters,
            ports={"signal": "REG_EN", "gnd": "GND", "vdd": vdd},
            obligations=[{
                "kind": "adjustability", "original_obligation_id": "enable",
                "parameter": "enable", "mechanism": "jumper",
            }],
        )

    with pytest.raises(ValueError, match="external pull"):
        lower_requirement(requirement({"pull_policy": "internal"}))
    with pytest.raises(ValueError, match="verified logic/control rail"):
        lower_requirement(requirement({"pull_policy": "external"}, vdd="VIN18"))


@pytest.mark.parametrize("mechanism", ["pushbutton", "momentary button", "push-button"])
def test_button_adjustment_retains_momentary_contacts(mechanism):
    requirement = CircuitRequirement(
        id="enable", sheet="MAIN", role="user_io", family="switch-input",
        parameters={"pull_policy": "external", "active_level": "high"},
        ports={"signal": "ENABLE", "gnd": "GND", "vdd": "VIN"},
        obligations=[{
            "kind": "adjustability", "original_obligation_id": "enable",
            "parameter": "enable", "mechanism": mechanism,
        }],
    )
    artifact = lower_requirement(requirement)
    assert {(p.pin, p.net) for p in artifact.pins if p.role == "switch"} == {
        ("1", "ENABLE"), ("2", "VIN"),
    }


def test_coin_cell_holder_lowers_real_source_and_preserves_battery_polarity():
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins
    from kicraft.server.stage_contracts import _expand_bom_groups

    requirement = _requirement(
        "coin-cell-holder",
        parameters={"cell_format": "CR2032"},
        ports={"positive": "VBAT", "negative": "RETURN"},
    )
    state = _state(requirement)
    (bom_unit,) = plan_stage_work_units("bom", state, {})
    candidate = validate_unit_candidate(bom_unit, {"groups": []}, state, {})
    merged, _, provenance, _, _ = merge_bom_units((bom_unit,), {bom_unit.unit_id: candidate}, state)
    _, parts, _, _, _ = _expand_bom_groups(merged, state)
    (holder,) = parts
    assert holder.mpn == "BS-07-A1BJ001"
    assert holder.footprint == "Battery:BatteryHolder_MYOUNG_BS-07-A1BJ001_CR2032"
    assert holder.sourcing_note.startswith("LCSC C2979167;")
    footprint, _ = load_footprint(pcbnew, *holder.footprint.split(":"), project_root=Path("."))
    assert {pad.GetNumber() for pad in footprint.Pads()} == {"1", "2"}
    pinout = lookup_pins(holder.symbol, project_root=Path("."))
    assert {pin["number"]: pin["name"] for pin in pinout["pins"]} == {"1": "+", "2": "-"}
    state["bom"]["parts"] = [
        {
            **holder.model_dump(mode="json"),
            "resolution_source": "lowerer",
            **provenance[holder.ref],
        }
    ]
    extras = {"symbol_pinouts": {holder.ref: pinout}}
    (unit,) = plan_stage_work_units("wiring", state, extras)
    wiring = deterministic_wiring_candidate(unit, state, extras)
    assert {(row["ref"], row["pin"]): row["net"] for row in wiring["pins"]} == {
        (holder.ref, "1"): "VBAT",
        (holder.ref, "2"): "RETURN",
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"parameters": {"cell_format": "CR2025"}},
        {"parameters": {}},
        {"parameters": {"cell_format": "CR2032", "cells": 2}},
        {"ports": {"positive": "VBAT"}},
        {"ports": {"positive": "VBAT", "negative": "VBAT"}},
        {"ports": {"positive": "VBAT", "negative": "GND", "output": "VBAT"}},
        {"exact_part": "CR2032-HFN"},
        {"parameters": {"cell_format": "CR2032", "named_part_identities": "CR2032"}},
    ],
)
def test_coin_cell_holder_refuses_other_cells_and_ambiguous_bindings(updates):
    from kicraft.design.recipes.resolver import resolve_architecture_recipes

    requirement = _requirement(
        "coin-cell-holder",
        parameters={"cell_format": "CR2032"},
        ports={"positive": "VBAT", "negative": "GND"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update=updates))

    invalid = requirement.model_copy(update=updates)
    result = resolve_architecture_recipes(
        {
            "sheets": [{"name": "MAIN", "stem": "MAIN", "function": "Battery source"}],
            "requirements": [invalid],
            "topologies": {},
            "rail_voltages": {"VBAT": 3.0},
            "power_nets": ["VBAT", "GND"],
            "comms_protocols": [],
            "mcu_present": False,
            "inter_sheet_nets": [],
            "assumptions": [],
        },
        {"named_parts": ["CR2032"]},
    )
    assert "missing_recipe_requirement" in {row.code for row in result.blocking}


@pytest.mark.parametrize(
    "family",
    [
        "resistor-network",
        "resistor_network",
        "resistor-ladder",
        "resistor_ladder",
        "r2r_ladder",
    ],
)
def test_r2r_lowerer_accepts_compact_architecture_requirement(family):
    artifact = lower_requirement(
        _requirement(
            family,
            parameters={"bits": 8, "r_series": 10000, "r_shunt": 20000},
            ports={"digital_inputs": "D0-D7", "analog_output": "LADDER_OUT"},
        )
    )

    assert artifact is not None
    assert artifact.lowerer_id == "r2r-ladder@1"
    assert [(group.quantity, group.value) for group in artifact.groups] == [
        (7, "10k"),
        (9, "20k"),
    ]
    assert len(artifact.pins) == 32
    nets = {pin.net for pin in artifact.pins}
    assert {"D0", "D7", "LADDER_OUT", "GND"} <= nets


def test_r2r_lowerer_derives_two_r_from_single_r_parameter():
    artifact = lower_requirement(
        _requirement(
            "resistor_network",
            parameters={"bits": 8, "r": 10000},
            ports={"digital_inputs": "D0-D7", "analog_output": "LADDER_OUT"},
        )
    )

    assert artifact is not None
    assert [(group.quantity, group.value) for group in artifact.groups] == [
        (7, "10k"),
        (9, "20k"),
    ]


@pytest.mark.parametrize(
    ("family", "parameters", "ports"),
    [
        (
            "led-current-resistor",
            {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 5},
            {"drive": "STATUS", "gnd": "GND"},
        ),
        (
            "voltage-divider",
            {"input_voltage": 12, "target_voltage": 3.3, "bottom_resistance_ohm": 10000},
            {"input": "VIN", "output": "SENSE", "gnd": "GND"},
        ),
        (
            "rc-lowpass",
            {"cutoff_hz": 1000, "resistance_ohm": 10000},
            {"input": "RAW", "output": "FILTERED", "gnd": "GND"},
        ),
    ],
)
def test_calculated_lowerers_choose_standard_values_with_bounded_error(family, parameters, ports):
    artifact = lower_requirement(_requirement(family, parameters=parameters, ports=ports))
    assert artifact is not None
    assert artifact.calculations
    assert "unrounded" not in artifact.calculations[0].tolerance


def test_voltage_divider_rejects_unachievable_error_bound():
    requirement = _requirement(
        "voltage-divider",
        parameters={
            "input_voltage": 12,
            "target_voltage": math.pi,
            "bottom_resistance_ohm": 10000,
            "max_error_percent": 0.001,
        },
        ports={"input": "VIN", "output": "SENSE", "gnd": "GND"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


@pytest.mark.parametrize("capacitance", [10])
def test_i2c_pullup_lowerer_accepts_bus_capacitance_boundaries(capacitance):
    requirement = _requirement(
        "i2c-pullups",
        parameters={"speed_hz": 400000, "bus_capacitance_pf": capacitance, "voltage": 3.3},
        ports={"vdd": "3V3", "sda": "SDA", "scl": "SCL"},
    )
    assert lower_requirement(requirement) is not None


@pytest.mark.parametrize("speed,capacitance,resistance,rise_limit_us", [
    (400000, 100, 2200, 0.3),
    (100000, 100, 10000, 1.0),
    (100000, 117, 4700, 1.0),  # nominal 10k fits, but its tolerance corner does not
    (100000, 200, 4700, 1.0),
    (100000, 400, 2200, 1.0),
])
def test_i2c_pullup_value_meets_rise_time_and_sink_limits(speed, capacitance, resistance, rise_limit_us):
    from kicraft.design.synthesis.validation import _resistance_ohms

    artifact = lower_requirement(_requirement(
        "i2c-pullups",
        parameters={"speed_hz": speed, "bus_capacitance_pf": capacitance,
                    "voltage": 3.3, "rail_max_v": 3.55},
        ports={"vdd": "3V3", "sda": "SDA", "scl": "SCL"},
    ))
    (group,) = artifact.groups
    (calculation,) = artifact.calculations
    assert group.quantity == 2
    assert group.footprint == "Resistor_SMD:R_0603_1608Metric"
    assert _resistance_ohms(group.value) == resistance
    assert group.value.split()[1:] == ["1%"]
    assert calculation.chosen_value == group.value
    low = calculation.inputs["resistance_min_ohm"]
    high = calculation.inputs["resistance_max_ohm"]
    assert (low, high) == pytest.approx((0.985 * resistance, 1.015 * resistance))
    assert (3.55 - 0.4) / low <= 0.003
    assert (0.8473 * high * capacitance * 1e-12) <= rise_limit_us * 1e-6
    assert {(pin.index, pin.pin, pin.net) for pin in artifact.pins} == {
        (0, "1", "3V3"), (0, "2", "SDA"), (1, "1", "3V3"), (1, "2", "SCL"),
    }


@pytest.mark.parametrize("speed,capacitance", [(400000, 400), (1000000, 400)])
def test_i2c_pullup_refuses_when_all_offered_values_exceed_rise_time(speed, capacitance):
    with pytest.raises(ValueError):
        lower_requirement(_requirement(
            "i2c-pullups",
            parameters={"speed_hz": speed, "bus_capacitance_pf": capacitance, "voltage": 3.3},
            ports={"vdd": "3V3", "sda": "SDA", "scl": "SCL"},
        ))


@pytest.mark.parametrize("capacitance", [9, 401])
def test_i2c_pullup_lowerer_rejects_out_of_range_capacitance(capacitance):
    requirement = _requirement(
        "i2c-pullups",
        parameters={"speed_hz": 400000, "bus_capacitance_pf": capacitance, "voltage": 3.3},
        ports={"vdd": "3V3", "sda": "SDA", "scl": "SCL"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_i2c_pullup_rejects_rail_peak_that_exhausts_sink_budget():
    requirement = _requirement(
        "i2c-pullups",
        parameters={"speed_hz": 100000, "bus_capacitance_pf": 400, "voltage": 5, "rail_max_v": 7},
        ports={"vdd": "VDD", "sda": "SDA", "scl": "SCL"},
    )
    with pytest.raises(ValueError, match="no supported value fits with tolerance"):
        lower_requirement(requirement)


@pytest.mark.parametrize("policy", ["board", "external"])
def test_qwiic_lowerer_accepts_operating_request_without_owning_bias(policy):
    artifact = lower_requirement(_requirement(
        "qwiic-i2c-connector",
        parameters={"pullup_policy": policy, "speed_hz": 100000, "bus_capacitance_pf": 400},
        ports={"vcc": "+3V3", "ground": "GND", "sda": "DATA", "scl": "CLOCK"},
    ))
    assert [(group.role, group.quantity) for group in artifact.groups] == [("connector", 1)]
    assert {pin.pin: pin.net for pin in artifact.pins} == {
        "1": "GND", "2": "+3V3", "3": "DATA", "4": "CLOCK",
    }


@pytest.mark.parametrize("parameters", [
    {"pullup_policy": "none"}, {"speed_hz": 400000}, {"bus_capacitance_pf": 401},
    {"bus_capacitance_pf": True}, {"verified": True},
])
def test_qwiic_lowerer_rejects_unsupported_requests_and_authored_verification(parameters):
    requirement = _requirement(
        "qwiic-i2c-connector", parameters=parameters,
        ports={"vcc": "+3V3", "ground": "GND", "sda": "DATA", "scl": "CLOCK"},
    )
    with pytest.raises(ValueError):
        lower_requirement(requirement)


@pytest.mark.parametrize("policy", ["board", "external"])
def test_qwiic_operating_notes_follow_proved_wiring_and_stay_off_silkscreen(policy):
    from kicraft.design.models import Architecture, BOM, ConversationState
    from kicraft.design.qwiic import derive_qwiic_contracts
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.emitter import _reviewed_operating_notes
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.design.synthesis.silk_plan import required_labels
    from kicraft.server.stage_work_units import probe_architecture_construction
    from kicraft.server.web import _project_assurance

    architecture = Architecture.model_validate({
        "mcu_present": True,
        "rail_voltages": {"+3V3": 3.3, "GND": 0.0, "VBUS": 5.0},
        "power_nets": ["+3V3", "GND", "VBUS"],
        "inter_sheet_nets": [],
        "sheets": [{"name": "MAIN", "stem": "MAIN", "function": "Qwiic controller"}],
        "requirements": [
            {"id": "mcu", "sheet": "MAIN", "role": "mcu_core",
             "family": "esp32-s3-module", "exact_part": "ESP32-S3-MINI-1-N8",
             "interfaces": ["i2c_controller", "usb_device"],
             "ports": {"vdd": "+3V3", "gnd": "GND", "i2c_sda": "DATA", "i2c_scl": "CLOCK",
                       "usb_dm": "USB_DM", "usb_dp": "USB_DP"}},
            {"id": "usb", "sheet": "MAIN", "role": "connector",
             "family": "usb-c-usb2-device", "exact_part": "USB-C-USB2-DEVICE",
             "ports": {"vbus": "VBUS", "gnd": "GND", "usb_dm": "USB_DM", "usb_dp": "USB_DP"}},
            {"id": "qwiic", "sheet": "MAIN", "role": "connector",
             "family": "qwiic-i2c-connector", "parameters": {"pullup_policy": policy},
             "ports": {"vcc": "+3V3", "ground": "GND", "sda": "DATA", "scl": "CLOCK"}},
        ],
    })
    architecture = derive_qwiic_contracts(apply_architecture_recipe_resolution(architecture))
    bom = BOM.model_validate(probe_architecture_construction({"architecture": architecture.model_dump()}))
    state = ConversationState(architecture=architecture, bom=bom, wiring_complete=True)
    (fact,) = [fact for fact in reviewed_interface_facts(state) if fact["kind"] == "qwiic"]
    handling = "No dedicated Qwiic ESD protection; connect with power off under controlled handling."
    notes = " ".join(fact["notes"])
    assert "100 kHz and 400 pF total per line" in notes
    assert "3 mA at 0.4 V" in notes
    assert "temperature allowance" in notes
    assert handling in fact["notes"]
    if policy == "board":
        assert architecture.i2c_bus_contracts[0].bias_owners[0] in notes
        assert "combined equivalent resistance" in notes
    else:
        assert "External bias required on the assembled bus: pull up both SDA and SCL" in notes
    assert f"{fact['ref']}: {handling}" in _reviewed_operating_notes(architecture, bom)
    labels = [label for label in required_labels(state) if label.anchor.ref == fact["ref"]]
    assert [label.text for label in labels] == ["I2C / QWIIC", ""]
    assurance = _project_assurance(
        status="done", derived={"wiring": "done"}, signals={"state": state.model_dump(mode="json")},
    )
    assert f"Qwiic {fact['ref']}: {handling}" in assurance["assumptions"]

    broken_bom = bom.model_copy(deep=True)
    controller_ref = next(part.ref for part in bom.parts if part.recipe_role == "mcu")
    data_net = next(net for net in broken_bom.connections if net.net_name == "DATA")
    data_net.endpoints = [endpoint for endpoint in data_net.endpoints if endpoint.ref != controller_ref]
    broken = state.model_copy(update={"bom": broken_bom})
    (broken_fact,) = [row for row in reviewed_interface_facts(broken) if row["kind"] == "qwiic"]
    assert broken_fact["pins"] == fact["pins"]
    assert not broken_fact["notes"]

    # Pinout remains readable for old artifacts but no unproved ratings are shown.
    legacy = state.model_copy(update={"architecture": architecture.model_copy(update={
        "i2c_bus_contracts": [],
    })})
    (legacy_fact,) = [row for row in reviewed_interface_facts(legacy) if row["kind"] == "qwiic"]
    assert legacy_fact["pins"] == fact["pins"]
    assert not legacy_fact["notes"]
    assurance = _project_assurance(
        status="done", derived={"wiring": "done"}, signals={"state": legacy.model_dump(mode="json")},
    )
    assert any("Qwiic operating limits are unproven" in line for line in assurance["assumptions"])


def test_r2r_bom_provenance_drives_wiring_from_the_same_artifact():
    requirement = _requirement(
        "r2r-ladder",
        parameters={"bits": 3, "r_value": "10k", "two_r_value": "20k"},
        ports={"bit0": "D0", "bit1": "D1", "bit2": "D2", "output": "DAC", "gnd": "GND"},
    )
    state = _state(requirement)
    bom_unit = StageWorkUnit("bom-r000", "bom", "MAIN", requirement_ids=(requirement.id,))
    candidate = validate_unit_candidate(bom_unit, {"groups": [], "arrays": []}, state, {})
    merged, ref_to_unit, ref_to_lowering, trusted_groups, _ = merge_bom_units(
        (bom_unit,), {bom_unit.unit_id: candidate}, state
    )
    assert trusted_groups == frozenset({"r000_branch", "r000_series"})
    assert ref_to_unit == {f"R{index}": "bom-r000" for index in range(1, 7)}
    assert ref_to_lowering["R1"] == {
        "resolution_id": "r2r-ladder@1",
        "lowering_requirement_id": "block",
        "lowering_role": "series",
        "lowering_index": 0,
    }

    parts = []
    next_ref = 1
    for group in merged["groups"]:
        for _ in range(group["quantity"]):
            ref = f"R{next_ref}"
            next_ref += 1
            parts.append(
                {
                    "ref": ref,
                    "sheet": "MAIN",
                    "symbol": group["symbol"],
                    "value": group["value"],
                    "resolution_source": "lowerer",
                    **ref_to_lowering[ref],
                }
            )
    state["bom"] = {"parts": parts}
    extras = {"symbol_pinouts": {part["ref"]: _pinout(2) for part in parts}}
    units = plan_stage_work_units("wiring", state, extras)
    assert len(units) == 1
    assert units[0].planned_resolution_source == "lowerer"
    assert units[0].lowerer_ids == ("r2r-ladder@1",)

    wiring = deterministic_wiring_candidate(units[0], state, extras)
    assert wiring is not None
    by_pin = {(row["ref"], row["pin"]): row["net"] for row in wiring["pins"]}
    assert by_pin[("R1", "1")] == "DAC"
    assert by_pin[("R3", "1")] == "D2"
    assert by_pin[("R6", "2")] == "GND"


def test_bom_candidate_requires_typed_requirement_ownership():
    requirement = _requirement("pin-header", ports={"pin1": "GND"})
    state = _state(requirement)
    assert deterministic_bom_candidate(StageWorkUnit("bom-s000", "bom", "MAIN"), state) is None


def test_lowerer_groups_use_loadable_symbols_and_footprints():
    from pathlib import Path

    from kicraft.design.synthesis.footprint_library import lookup_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirements = [
        _requirement("pin-header", parameters={"rows": 1}, ports={"pin1": "GND", "pin2": "3V3"}),
        _requirement("screw-terminal", ports={"p1": "VIN", "p2": "GND"}),
        _requirement(
            "fpc-connector",
            parameters={"pitch_mm": 0.5},
            ports={f"pin{index}": f"N{index}" for index in range(1, 25)},
        ),
        _requirement(
            "connector-bank",
            parameters={"channels": 2},
            ports={"vdd": "5V", "gnd": "GND", "signal0": "S0", "signal1": "S1"},
        ),
        _requirement(
            "r2r-ladder",
            parameters={"bits": 2, "r_value": "10k", "two_r_value": "20k"},
            ports={"bit0": "D0", "bit1": "D1", "output": "DAC", "gnd": "GND"},
        ),
        _requirement(
            "led-current-resistor",
            parameters={"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 5},
            ports={"drive": "LED", "gnd": "GND"},
        ),
        _requirement(
            "voltage-divider",
            parameters={"input_voltage": 12, "target_voltage": 3.3, "bottom_resistance_ohm": 10000},
            ports={"input": "VIN", "output": "SENSE", "gnd": "GND"},
        ),
        _requirement(
            "rc-lowpass",
            parameters={"cutoff_hz": 1000, "resistance_ohm": 10000},
            ports={"input": "RAW", "output": "FILTERED", "gnd": "GND"},
        ),
        _requirement(
            "i2c-pullups",
            parameters={"speed_hz": 400000, "bus_capacitance_pf": 100, "voltage": 3.3},
            ports={"vdd": "3V3", "sda": "SDA", "scl": "SCL"},
        ),
        _requirement(
            "open-drain-pullup",
            parameters={"resistance": "10k"},
            ports={"vdd": "3V3", "signal": "IRQ"},
        ),
        _requirement(
            "switch-input",
            parameters={"pull_policy": "external", "resistance": "10k"},
            ports={"signal": "BUTTON", "gnd": "GND", "vdd": "3V3"},
        ),
        _requirement(
            "explicit-decoupling",
            parameters={"count": 2, "value": "100nF"},
            ports={"vdd": "3V3", "gnd": "GND"},
        ),
    ]
    for requirement in requirements:
        artifact = lower_requirement(requirement)
        assert artifact is not None, requirement.family
        for group in artifact.groups:
            lookup_pins(group.symbol, project_root=Path("."))
            lookup_footprint(group.footprint, project_root=Path("."))


def test_led_lowerer_forward_bias_and_current_follow_physical_symbol():
    from kicraft.design.synthesis.symbol_pinout import lookup_pins
    from kicraft.design.synthesis.validation import _resistance_ohms

    artifact = lower_requirement(
        _requirement(
            "led-current-resistor",
            parameters={"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 5},
            ports={"drive": "LED_DRIVE", "gnd": "GND"},
        )
    )
    led = next(group for group in artifact.groups if group.role == "led")
    names = {pin["number"]: pin["name"] for pin in lookup_pins(led.symbol)["pins"]}
    led_nets = {names[pin.pin]: pin.net for pin in artifact.pins if pin.role == "led"}
    resistor_nets = {pin.pin: pin.net for pin in artifact.pins if pin.role == "resistor"}
    assert led_nets["K"] == "GND"
    assert led_nets["A"] == resistor_nets["2"]
    assert resistor_nets["1"] == "LED_DRIVE"
    resistance = _resistance_ohms(
        next(group.value for group in artifact.groups if group.role == "resistor")
    )
    assert 0 < (3.3 - 2.0) / resistance <= 0.005


def test_reviewed_fpc_connector_owns_only_the_24_contact_fpc():
    requirement = _requirement(
        "fpc-connector",
        parameters={"pitch_mm": 0.5},
        ports={f"pin{index}": f"FPC_{index}" for index in range(1, 25)},
    )

    artifact = lower_requirement(requirement)

    assert artifact is not None
    assert artifact.lowerer_id == "fpc-connector@1"
    assert [(group.role, group.mpn) for group in artifact.groups] == [
        ("fpc", "KH-FG0.5-H2.0-24PIN")
    ]
    assert {(pin.role, pin.pin) for pin in artifact.pins} == {
        ("fpc", str(index)) for index in range(1, 25)
    }




def test_reviewed_two_contact_terminal_preserves_exact_identity_and_polarity():
    artifact = lower_requirement(
        _requirement(
            "screw-terminal",
            parameters={"rows": 1},
            ports={"positive": "VOUT", "negative": "RETURN"},
        ).model_copy(update={"exact_part": "WJ126V-5.0-02P-14-00A"})
    )
    assert artifact.groups[0].mpn == "WJ126V-5.0-02P-14-00A"
    assert {pin.pin: pin.net for pin in artifact.pins} == {"1": "VOUT", "2": "RETURN"}
    assert not artifact.no_connects


def test_reviewed_three_position_terminal_uses_the_declared_three_rail_pin_order():
    requirement = _requirement(
        "screw-terminal",
        ports={"positive": "+12V", "common": "ISO_COM", "negative": "-12V"},
    ).model_copy(update={"exact_part": "WJ126V-5.0-03P-14-00A"})
    artifact = lower_requirement(
        json.loads(json.dumps(requirement.model_dump(mode="json"), sort_keys=True))
    )

    assert artifact is not None
    assert artifact.groups[0].mpn == "WJ126V-5.0-03P-14-00A"
    assert [(pin.pin, pin.net) for pin in artifact.pins] == [
        ("1", "+12V"),
        ("2", "ISO_COM"),
        ("3", "-12V"),
    ]


def test_reviewed_terminal_identity_resolves_in_its_canonical_lower_case_spelling():
    """The reviewed library's own spelling of a part must realize it.

    `part_identity` keys a screw terminal by its canonical identity
    (`wj126v-5.0-02p-14-00a`) while the shipped ordering code is the same string in
    another case. A private code table matched only the upper-case spelling, so the
    architecture derivation -- which writes the canonical identity onto the requirement --
    refused the very part it had just chosen (the 2026-09-18 self-eval: 29 refusals over
    10 briefs, the largest single fatal cause).
    """
    for spelling in ("wj126v-5.0-02p-14-00a", "WJ126V-5.0-02P-14-00A"):
        artifact = lower_requirement(
            _requirement(
                "screw-terminal",
                parameters={"rows": 1},
                ports={"pin1": "VOUT", "pin2": "RETURN"},
            ).model_copy(update={"exact_part": spelling})
        )
        assert artifact is not None, spelling
        # The claimed part is the shipped ordering code, never the raw draft spelling.
        assert artifact.groups[0].mpn == "WJ126V-5.0-02P-14-00A"
        assert artifact.groups[0].footprint == "screw-terminal-5mm-2p:CONN-TH_WJ126V-5.0-2P"


def test_reviewed_four_contact_terminal_realizes_the_reviewed_four_way_part():
    """Every reviewed contact count is reachable, not only the two a table held."""
    artifact = lower_requirement(
        _requirement(
            "screw-terminal",
            parameters={"rows": 1},
            ports={f"pin{index}": f"NET{index}" for index in range(1, 5)},
        ).model_copy(update={"exact_part": "wj126v-5.0-04p-14-00a"})
    )

    assert artifact is not None
    assert artifact.groups[0].mpn == "WJ126V-5.0-04P-14-00A"
    assert artifact.groups[0].footprint == "screw-terminal-5mm-4p:CONN-TH_4P-P5.00_WJ126V-5.0-4P-1"
    assert len(artifact.pins) == 4


def test_unreviewed_terminal_identity_is_still_refused():
    with pytest.raises(ValueError):
        lower_requirement(
            _requirement(
                "screw-terminal",
                parameters={"rows": 1},
                ports={"pin1": "VOUT", "pin2": "RETURN"},
            ).model_copy(update={"exact_part": "WJ126V-5.0-02P"})
        )




def test_reviewed_bnc_connector_preserves_signal_and_all_shell_ground_pins():
    artifact = lower_requirement(
        _requirement(
            "bnc-connector",
            ports={"signal": "FILTER_OUT", "gnd": "GND"},
        ).model_copy(update={"exact_part": "KH-BNC50-3511"})
    )

    assert artifact is not None
    assert artifact.groups[0].mpn == "KH-BNC50-3511"
    assert {(pin.pin, pin.net) for pin in artifact.pins} == {
        ("1", "FILTER_OUT"),
        ("2", "GND"),
        ("3", "GND"),
        ("4", "GND"),
    }


def test_reviewed_de9_can_lowerer_owns_real_contacts_and_deterministic_units():
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = _requirement(
        "dsub-9",
        parameters={"positions": 9, "gender": "female"},
        ports={"can_h": "CAN_H", "can_l": "CAN_L", "gnd": "GND"},
    ).model_copy(update={"exact_part": "DS1034-09FUNSi44"})
    artifact = lower_requirement(requirement)
    group = artifact.groups[0]
    connected = {pin.pin: pin.net for pin in artifact.pins}
    disconnected = {pin.pin for pin in artifact.no_connects}

    assert artifact.lowerer_id == "reviewed-de9-connector@1"
    assert group.mpn == "DS1034-09FUNSI44"
    assert group.footprint == (
        "Connector_Dsub:DSUB-9_Socket_Vertical_P2.77x2.84mm_MountingHoles"
    )
    assert connected == {"2": "CAN_L", "3": "GND", "7": "CAN_H"}
    assert disconnected == {"1", "4", "5", "6", "8", "9"}

    # The reviewed supplier model's two extra positions are mechanical posts.
    # The selected stock footprint carries them as two pad-0 mounting holes, not
    # as phantom electrical contacts; the symbol and every artifact endpoint stay
    # on the actual signal-contact inventory.
    symbol = lookup_pins(group.symbol, all_units=True)
    footprint, _ = load_footprint(pcbnew, *group.footprint.split(":"), project_root=Path("."))
    assert {pin["number"] for pin in symbol["pins"]} == set(connected) | disconnected
    assert {pad.GetNumber() for pad in footprint.Pads() if pad.GetNumber() != "0"} == (
        set(connected) | disconnected
    )
    mounting_posts = [pad for pad in footprint.Pads() if pad.GetNumber() == "0"]
    assert len(mounting_posts) == 2
    assert abs(
        pcbnew.ToMM(mounting_posts[0].GetPosition().x)
        - pcbnew.ToMM(mounting_posts[1].GetPosition().x)
    ) == pytest.approx(25.0)

    state = _state(requirement)
    (bom_unit,) = plan_stage_work_units("bom", state, {})
    bom_candidate = deterministic_bom_candidate(bom_unit, state)
    assert bom_candidate is not None
    assert bom_candidate["groups"][0]["mpn"] == group.mpn
    assert bom_candidate["_lowerer_id"] == artifact.lowerer_id

    state["bom"]["parts"] = [
        {
            "ref": "J1",
            "sheet": "MAIN",
            "symbol": group.symbol,
            "footprint": group.footprint,
            "resolution_source": "lowerer",
            "resolution_id": artifact.lowerer_id,
            "lowering_requirement_id": requirement.id,
            "lowering_role": "connector",
        }
    ]
    extras = {"symbol_pinouts": {"J1": symbol}}
    (wiring_unit,) = plan_stage_work_units("wiring", state, extras)
    assert wiring_unit.planned_resolution_source == "lowerer"
    wiring_candidate = deterministic_wiring_candidate(wiring_unit, state, extras)
    assert {row["pin"]: row["net"] for row in wiring_candidate["pins"] if row.get("net")} == connected
    assert {row["pin"] for row in wiring_candidate["pins"] if row.get("no_connect")} == disconnected


def test_reviewed_de9_accepts_only_complete_explicit_numbered_contacts():
    artifact = lower_requirement(
        _requirement(
            "de-9-connector",
            ports={
                "pin1": "NC",
                "pin2": "RX",
                "pin3": "GND",
                "pin4": "NC",
                "pin5": "NC",
                "pin6": "NC",
                "pin7": "TX",
                "pin8": "NC",
                "pin9": "NC",
            },
        )
    )

    assert artifact.groups[0].mpn == "DS1034-09FUNSI44"
    assert {(pin.pin, pin.net) for pin in artifact.pins} == {
        ("2", "RX"),
        ("3", "GND"),
        ("7", "TX"),
    }
    assert {pin.pin for pin in artifact.no_connects} == {"1", "4", "5", "6", "8", "9"}


@pytest.mark.parametrize(
    ("updates", "ports"),
    [
        ({"exact_part": "DS1034-09FUNSiSS"}, {"can_h": "CAN_H", "can_l": "CAN_L", "gnd": "GND"}),
        ({}, {"can_h": "CAN_H", "can_l": "CAN_H", "gnd": "GND"}),
        (
            {},
            {
                **{f"pin{index}": ("NC" if index != 2 else "CAN_L") for index in range(1, 10)},
                "p2": "CAN_H",
            },
        ),
        (
            {},
            {
                "can_h": "CAN_H",
                "can_l": "CAN_L",
                "gnd": "GND",
                "pin7": "CAN_H",
            },
        ),
    ],
)
def test_reviewed_de9_refuses_other_variants_ambiguous_or_duplicate_contacts(updates, ports):
    requirement = _requirement("dsub-9", ports=ports).model_copy(update=updates)

    with pytest.raises(ValueError):
        lower_requirement(requirement)


def test_reviewed_trim_pot_rc_filter_has_an_adjustable_physical_resistance_path():
    artifact = lower_requirement(
        _requirement(
            "adjustable-rc-lowpass",
            parameters={
                "capacitance_f": 10e-9,
                "capacitor_exact_part": "C0805C103J5GACTU",
            },
            ports={"input": "BNC_IN", "output": "FILTER_OUT", "gnd": "GND"},
        ).model_copy(update={"exact_part": "3296W-1-103LF"})
    )

    assert artifact is not None
    assert [(group.role, group.mpn) for group in artifact.groups] == [
        ("trim_pot", "3296W-1-103LF"),
        ("capacitor", "C0805C103J5GACTU"),
    ]
    assert {
        (pin.role, pin.pin, pin.net) for pin in artifact.pins if pin.role == "trim_pot"
    } == {
        ("trim_pot", "1", "BNC_IN"),
        ("trim_pot", "2", "FILTER_OUT"),
        ("trim_pot", "3", "FILTER_OUT"),
    }


def test_reviewed_audio_jack_uses_named_contacts_and_mono_ring_no_connect():
    artifact = lower_requirement(
        _requirement(
            "audio-jack",
            ports={"sleeve": "AGND", "tip": "CHANNEL_IN", "ring": "NC"},
        ).model_copy(update={"exact_part": "SJ1-3533NG"})
    )

    assert artifact is not None
    assert artifact.groups[0].mpn == "SJ1-3533NG"
    assert {(pin.pin, pin.net) for pin in artifact.pins} == {
        ("S", "AGND"),
        ("T", "CHANNEL_IN"),
    }
    assert artifact.no_connects[0].pin == "R"


def test_capacitive_touch_lowerer_emits_two_board_fabricated_electrodes():
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    artifact = lower_requirement(
        _requirement(
            "capacitive-touch-pad",
            parameters={
                "count": 2,
                "pins": "PA4,PA5",
                "no_copper_underlay": True,
            },
            ports={"touch1": "TOUCH1", "touch2": "TOUCH2"},
        )
    )

    assert artifact is not None
    group = artifact.groups[0]
    assert (group.quantity, group.assembly) == (2, False)
    assert {(pin.index, pin.pin, pin.net) for pin in artifact.pins} == {
        (0, "1", "TOUCH1"),
        (1, "1", "TOUCH2"),
    }
    symbol = lookup_pins(group.symbol, all_units=True)
    footprint, _ = load_footprint(pcbnew, *group.footprint.split(":"), project_root=Path("."))
    pad = next(iter(footprint.Pads()))
    assert {pin["number"] for pin in symbol["pins"]} == {"1"}
    assert [candidate.GetNumber() for candidate in footprint.Pads()] == ["1"]
    assert (pcbnew.ToMM(pad.GetSizeX()), pcbnew.ToMM(pad.GetSizeY())) == (12.0, 12.0)
    assert pad.GetLayerSet().Contains(pcbnew.F_Cu)
    assert not pad.GetLayerSet().Contains(pcbnew.F_Mask)
    assert not pad.GetLayerSet().Contains(pcbnew.B_Cu)


@pytest.mark.parametrize(
    ("parameters", "ports"),
    [
        (
            {"count": 0, "pins": "", "no_copper_underlay": True},
            {},
        ),
        (
            {
                "count": 501,
                "pins": ",".join(f"PA{index}" for index in range(1, 502)),
                "no_copper_underlay": True,
            },
            {f"touch{index}": f"T{index}" for index in range(1, 502)},
        ),
        (
            {"count": 2, "pins": "PA4,PA5", "no_copper_underlay": True},
            {"touch1": "T1", "touch2": "T1"},
        ),
        (
            {"count": 2, "pins": "PA4,PA5", "no_copper_underlay": False},
            {"touch1": "T1", "touch2": "T2"},
        ),
    ],
)
def test_capacitive_touch_lowerer_refuses_unsupported_geometry_or_underlay(
    parameters, ports
):
    with pytest.raises(ValueError):
        lower_requirement(_requirement("capacitive-touch-pad", parameters=parameters, ports=ports))


def test_lowerer_refusal_names_missing_ports():
    """A lowerer-owned family with no declared contacts must say so.

    `screw-terminal@1` owns the family, so a model-authored fallback is refused; the
    requirement here simply declared no ports. The refusal must name that, not the
    generic "cannot realize this port/parameter combination", which a draft cannot
    act on.
    """
    diagnostic = lowerer_contract_diagnostic(_requirement("screw-terminal"))
    assert diagnostic is not None
    assert "needs this requirement's ports declared" in diagnostic.message
    # With its contacts bound, the lowerer realizes it and there is no refusal.
    realized = _requirement("screw-terminal", ports={"pin1": "+3V3", "pin2": "GND"})
    assert lowerer_contract_diagnostic(realized) is None


def test_lowerer_summary_publishes_required_ports():
    """The model must be told which ports a lowerer needs.

    These lowerers privately demanded specific ports in their build code while
    publishing no port contract, so a draft could not discover them and the refusal
    named nothing. `extras.circuit_lowerers` carries `required_port_keys` whenever the
    lowerer sets it.
    """
    from kicraft.design.lowering import lowerer_summaries

    rows = {row["lowerer"]: row for row in lowerer_summaries()}
    for lowerer_id, wanted in {
        "rc-lowpass@1": ["input", "output", "gnd"],
        "adjustable-rc-lowpass@1": ["input", "output", "gnd"],
        "voltage-divider@1": ["input", "output", "gnd"],
        "i2c-pullups@1": ["vdd", "sda", "scl"],
        "led-current-resistor@1": ["drive", "gnd"],
        "open-drain-pullup@1": ["vdd", "signal"],
        "switch-input@1": ["signal", "gnd", "vdd"],
        "coin-cell-holder@1": ["positive", "negative"],
        "explicit-decoupling@1": ["vdd", "gnd"],
    }.items():
        assert rows[lowerer_id]["required_port_keys"] == wanted


def test_lowerer_refusal_publishes_the_declared_contacts_and_the_family_contract():
    """A refusal must name the contacts the draft declared and the shapes the family builds.

    The 2026-09-18 self-eval refused five terminals whose contact numbers were gapped or
    written in a second key alphabet, with only the generic "cannot realize this
    port/parameter combination" text: the draft could not see which of its own contacts
    the lowerer rejected, nor which contact spellings the family accepts.
    """
    diagnostic = lowerer_contract_diagnostic(
        _requirement("screw-terminal", parameters={"rows": 1}, ports={"pin1": "A", "pin3": "B"})
    )

    assert diagnostic is not None
    assert "requirement_ports=pin1,pin3" in diagnostic.evidence
    contract = [line for line in diagnostic.evidence if line.startswith("port_contract=")]
    assert contract and "positive/negative" in contract[0]


def test_lowerer_refusal_names_required_ports():
    """An unported lowerer family names the exact ports its build code wants.

    `rc-lowpass@1` was the top live blocker: a draft declared none of input/output/gnd
    and got "cannot realize this port/parameter combination", which names nothing to
    bind, so the repair rounds repeated it.
    """
    diagnostic = lowerer_contract_diagnostic(
        _requirement("rc-lowpass", parameters={"cutoff_hz": 1000, "resistance_ohm": 10_000})
    )
    assert diagnostic is not None
    assert "input, output, gnd" in diagnostic.message
    assert "required_ports=input,output,gnd" in diagnostic.evidence
    # With its contacts bound the lowerer realizes it, so there is no refusal.
    bound = _requirement(
        "rc-lowpass",
        parameters={"cutoff_hz": 1000, "resistance_ohm": 10_000},
        ports={"input": "SIG_IN", "output": "SIG_FILT", "gnd": "GND"},
    )
    assert lowerer_contract_diagnostic(bound) is None




def test_lowerer_refusal_names_the_reviewed_part_and_the_accepted_parameter():
    """The refusal must name the accepted value, not only that none was accepted.

    The canary (2026-09-17, `audio-jack-buffer`, `rc-lowpass-bnc`) refused four audio jacks
    and two filters with "cannot realize this port/parameter combination": the draft had
    bound every contact, and the one wrong fact — the ordering code, or one parameter
    value — was not published anywhere the draft could read.
    """
    jack_ports = {"sleeve": "GND", "tip": "IN", "ring": "OUT"}
    wrong_part = CircuitRequirement(
        id="jack",
        sheet="MAIN",
        role="connector",
        family="audio-jack",
        exact_part="SJ1-3533",
        ports=jack_ports,
    )
    diagnostic = lowerer_contract_diagnostic(wrong_part)
    assert diagnostic is not None
    assert "SJ1-3533NG" in diagnostic.message
    assert "required_exact_part=SJ1-3533NG" in diagnostic.evidence

    wrong_value = _requirement(
        "adjustable-rc-lowpass",
        parameters={"capacitance_f": 2.2e-6, "capacitor_exact_part": "C0805C103J5GACTU"},
        ports={"input": "IN", "output": "OUT", "gnd": "GND"},
    )
    diagnostic = lowerer_contract_diagnostic(wrong_value)
    assert diagnostic is not None
    assert "capacitance_f" in diagnostic.message
    assert "1e-08" in diagnostic.message
    assert "parameter_choices=capacitance_f=[1e-08]" in ";".join(diagnostic.evidence)


# ---------- the prototyping pad field: a board feature, not a component ------
#
# A prototyping shield's defining feature is a bare 2.54 mm pad field. It owns no
# contact, so its requirement declares no ports; the lowerer builds the pads from
# stock KiCad, declares every one a no-connect (no provider involvement at all) and
# declares the grid its members must be placed on instead of leaving them to the
# annealing solver.

_PAD_SYMBOL = "prototyping-area:PrototypingPad"
_PAD_FOOTPRINT = "prototyping-area:PrototypingPad_1.5mm_Drill0.8mm"
_PAD_SHEET = "PROTOTYPING AREA"


def _prototyping_area_requirement(**parameters) -> CircuitRequirement:
    return CircuitRequirement(
        id="prototyping_area",
        sheet=_PAD_SHEET,
        role="user_io",
        family="prototyping-area",
        parameters=parameters or {"rows": 5, "cols": 5, "pitch_mm": 2.54},
    )


def _prototyping_area_state(requirement: CircuitRequirement) -> dict:
    """The architecture the derivation writes for a pad-field obligation."""
    return {
        "architecture": {
            "sheets": [
                {
                    "name": _PAD_SHEET,
                    "stem": "PROTOTYPING_AREA",
                    "function": "Bare pad field the user solders through-hole parts into.",
                }
            ],
            "requirements": [requirement.model_dump(mode="json")],
            "recipe_selections": [],
            "power_nets": ["GND"],
            "inter_sheet_nets": [],
        },
        "bom": {"parts": []},
    }


def _lower_prototyping_area_bom():
    """The deterministic BOM the pipeline commits for one pad-field requirement."""
    from kicraft.design.models import BOM
    from kicraft.server.stage_contracts import _normalize_stage_response

    requirement = _prototyping_area_requirement()
    state = _prototyping_area_state(requirement)
    unit = StageWorkUnit("bom-r000", "bom", _PAD_SHEET, requirement_ids=(requirement.id,))
    candidate = deterministic_bom_candidate(unit, state)
    assert candidate is not None, "a ports-less board feature must not reach the provider"
    validated = validate_unit_candidate(
        unit, {**candidate, "_trusted_deterministic_candidate": True}, state, {}
    )
    merged, _ref_to_unit, ref_to_lowering, trusted, _ = merge_bom_units(
        (unit,), {unit.unit_id: validated}, state
    )
    normalized, _count = _normalize_stage_response(
        "bom", merged, {"architecture": state["architecture"], "_trusted_lowering_group_ids": trusted}
    )
    return state, BOM.model_validate(normalized), ref_to_lowering


def test_prototyping_area_lowerer_builds_a_board_fabricated_pad_field():
    artifact = lower_requirement(_prototyping_area_requirement())
    assert artifact.lowerer_id == "prototyping-area@1"
    assert len(artifact.groups) == 1
    field = artifact.groups[0]
    assert (field.role, field.reference_prefix, field.quantity) == ("pad_field", "PB", 25)
    assert (field.symbol, field.footprint) == (_PAD_SYMBOL, _PAD_FOOTPRINT)
    assert field.assembly is False
    assert "2.54 mm" in field.value
    # The grid is the deliverable, so it travels with the group.
    assert field.array is not None
    assert (field.array.pattern, field.array.rows, field.array.cols) == ("grid", 5, 5)
    assert field.array.pitch_mm == 2.54
    # No pad carries a net: each is a declared no-connect at its own array index.
    assert artifact.pins == ()
    assert [(row.role, row.index, row.pin) for row in artifact.no_connects] == [
        ("pad_field", index, "1") for index in range(25)
    ]


def test_prototyping_area_lowerer_reads_the_declared_field_size():
    artifact = lower_requirement(_prototyping_area_requirement(rows=4, cols=8))
    field = artifact.groups[0]
    assert field.quantity == 32
    assert (field.array.rows, field.array.cols) == (4, 8)
    assert [row.index for row in artifact.no_connects] == list(range(32))


@pytest.mark.parametrize(
    "parameters",
    [
        {"rows": 4, "cols": 4, "pitch_mm": 2.54},  # 16 pads: no 0.1 inch part fits
        {"rows": 5, "cols": 5, "pitch_mm": 1.27},  # not the 0.1 inch grid
        {"rows": 25, "cols": 25, "pitch_mm": 2.54},  # 625 pads: beyond one group
        {"rows": "5", "cols": 5, "pitch_mm": 2.54},
        {"rows": True, "cols": 25, "pitch_mm": 2.54},
        {"rows": 5, "cols": 5, "pitch_mm": "2.54"},
    ],
)
def test_prototyping_area_lowerer_refuses_geometry_it_cannot_deliver(parameters):
    with pytest.raises(ValueError):
        lower_requirement(_prototyping_area_requirement(**parameters))


def test_prototyping_area_pad_symbol_pin_maps_to_its_footprint_pad():
    """§9.27: the symbol's one pin number must be a pad number on the footprint."""
    from pathlib import Path

    from kicraft.design.cli_app import _footprint_pad_numbers
    from kicraft.design.synthesis.footprint_library import lookup_footprint
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    pins = lookup_pins(_PAD_SYMBOL, all_units=True)["pins"]
    assert [(pin["number"], pin["electrical_type"]) for pin in pins] == [("1", "passive")]
    assert _footprint_pad_numbers(_PAD_FOOTPRINT, Path(".")) == {"1"}
    assert lookup_footprint(_PAD_FOOTPRINT, project_root=Path(".")) is not None


def test_prototyping_area_unit_passes_the_bom_identity_and_sourcing_gates():
    """The pads are bare copper: §9.27 resolves and §9.26 has nothing to order."""
    from pathlib import Path

    requirement = _prototyping_area_requirement()
    state = _prototyping_area_state(requirement)
    unit = StageWorkUnit("bom-r000", "bom", _PAD_SHEET, requirement_ids=(requirement.id,))
    candidate = deterministic_bom_candidate(unit, state)
    # A project root turns on the unit's own identity (§9.27 symbol/footprint pair,
    # resolvable library ids) and sourcing (§9.26) seams.
    validated = validate_unit_candidate(
        unit,
        {**candidate, "_trusted_deterministic_candidate": True},
        state,
        {"_validation_project_root": Path(".")},
    )
    assert [group["reference_prefix"] for group in validated["groups"]] == ["PB"]




def test_prototyping_area_bom_carries_its_grid_over_the_pad_refs():
    from kicraft.design.models import BOM

    state, bom, ref_to_lowering = _lower_prototyping_area_bom()
    assert [part.ref for part in bom.parts] == [f"PB{n}" for n in range(1, 26)]
    assert {part.assembly for part in bom.parts} == {False}
    assert len(bom.arrays) == 1
    grid = bom.arrays[0]
    assert grid.refs == [part.ref for part in bom.parts]
    assert (grid.pattern, grid.rows, grid.cols) == ("grid", 5, 5)
    assert grid.rows * grid.cols == len(grid.refs) == 25
    assert grid.pitch_mm == 2.54
    assert ref_to_lowering["PB1"] == {
        "resolution_id": "prototyping-area@1",
        "lowering_requirement_id": "prototyping_area",
        "lowering_role": "pad_field",
        "lowering_index": 0,
    }
    # Additive: a requirement that declares no pattern keeps the empty array list.
    header = _requirement("pin-header", parameters={"rows": 1}, ports={"pin1": "GND"})
    header_state = _state(header)
    header_unit = StageWorkUnit("bom-r000", "bom", "MAIN", requirement_ids=(header.id,))
    assert deterministic_bom_candidate(header_unit, header_state)["arrays"] == []


def test_prototyping_area_bom_keeps_a_model_declared_array_for_the_group():
    """One array per group: a pattern already declared for it is not duplicated."""
    requirement = _prototyping_area_requirement()
    state = _prototyping_area_state(requirement)
    unit = StageWorkUnit("bom-r000", "bom", _PAD_SHEET, requirement_ids=(requirement.id,))
    validated = validate_unit_candidate(
        unit,
        {"groups": [], "arrays": [{"group_id": "pad_field", "rows": 1, "cols": 25}]},
        state,
        {},
    )
    assert [array["group_id"] for array in validated["arrays"]] == ["pad_field"]
    assert (validated["arrays"][0]["rows"], validated["arrays"][0]["cols"]) == (1, 25)
    assert len(validated["groups"]) == 1


def test_prototyping_area_pads_are_declared_no_connects_after_expansion():
    """Every pad is addressed by (role, index) -> PB{index + 1} and left unwired."""
    from kicraft.design.models import PinEndpoint
    from kicraft.design.synthesis.validation import check_net_coverage

    state, bom, ref_to_lowering = _lower_prototyping_area_bom()
    state["bom"] = {
        "parts": [
            {
                **part.model_dump(exclude_none=True),
                "resolution_source": "lowerer",
                **ref_to_lowering[part.ref],
            }
            for part in bom.parts
        ]
    }
    extras = {
        "symbol_pinouts": {
            part.ref: {"pins": [{"number": "1", "electrical_type": "passive"}]}
            for part in bom.parts
        }
    }
    units = plan_stage_work_units("wiring", state, extras)
    assert len(units) == 1 and units[0].planned_resolution_source == "lowerer"
    wiring = deterministic_wiring_candidate(units[0], state, extras)
    assert wiring["pins"] == [
        {"ref": f"PB{n}", "pin": "1", "no_connect": True} for n in range(1, 26)
    ]
    # §9.11: every symbol pin is accounted for by the declared no-connects.
    committed = bom.model_copy(
        update={
            "no_connect_pins": [
                PinEndpoint(ref=row["ref"], pin=row["pin"]) for row in wiring["pins"]
            ]
        }
    )
    coverage = check_net_coverage(committed)
    assert coverage.ok, coverage.offenders


def test_prototyping_area_pads_are_what_populate_their_sheet():
    """§9.13: the derived sheet is a BOM work unit, not an empty sheet.

    A requirement-less sheet dies here -- it emits a blank leaf and any inter-sheet
    net routed through it has no pin to land on -- which is why the pad field's
    requirement and its parts are both derived rather than left to the model.
    """
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.synthesis.validation import (
        check_bom_parts_reference_architecture_sheets,
        check_sheets_have_parts,
    )

    state, bom, _ref_to_lowering = _lower_prototyping_area_bom()
    architecture = Architecture.model_validate(state["architecture"])
    assert check_sheets_have_parts(architecture, bom).ok
    assert check_bom_parts_reference_architecture_sheets(architecture, bom).ok
    # The same sheet with no pads is exactly the empty sheet §9.13 refuses.
    assert not check_sheets_have_parts(architecture, BOM(parts=[])).ok


def test_a_reviewed_led_identity_is_built_not_refused():
    """A draft that follows "name exact_part from the reviewed list" must not be refused for it.

    Live run KC-HPD3YF (seed 25) declared its status LED with the reviewed code the architecture
    stage had just told it to use (`ltst-c190kgkt`) and `led-current-resistor@1` refused it three
    rungs running -- "does not implement the exact part" -- because the build emitted a generic
    ``Device:LED`` with no MPN. The reviewed record's own pin map (`anode` on 2, `cathode` on 1)
    already agrees with the contacts the build places, so the identity is placed.
    """
    requirement = _requirement(
        "status-led",
        parameters={"rail_voltage": 5.0, "led_vf": 2.0, "target_current_ma": 10},
        ports={"drive": "LED_DRIVE", "gnd": "GND"},
    ).model_copy(update={"exact_part": "LTST-C190KGKT"})

    assert lowerer_contract_diagnostic(requirement) is None
    artifact = lower_requirement(requirement)
    led = next(group for group in artifact.groups if group.role == "led")
    assert led.value == "LTST-C190KGKT"
    assert led.mpn == "LTST-C190KGKT"
    assert led.symbol == "Device:LED"
    assert led.footprint == "LED_SMD:LED_0603_1608Metric"
    # The name the build resolves is the reviewed one, and the circuit is unchanged: anode on
    # the drive node, cathode on the return.
    assert {pin.pin: pin.net for pin in artifact.pins if pin.role == "led"} == {
        "1": "GND",
        "2": "__lowerer__block__led_anode",
    }


def test_a_reviewed_indicator_led_family_is_realized_by_the_led_build():
    """A draft that names the LED by its reviewed part class stays in compiler ownership.

    Live cohort 2026-09-30, brief 2: the architecture committed `power_led` with family
    `warm-white-led` -- the spelling the reviewed record `e6c0805wway1uda(1.1t m)` itself carries --
    and that reviewed exact part. No registered lowerer claimed the family, so the BOM planning put
    the requirement in a model-owned unit (`planned_resolution_source="llm", lowerer_ids=[]`) and the
    draft failed the ownership gate identically in two passes
    ("missing-requirement-implementation=['power_led']; declared-interface-unrealized=['power_led:
    declared interface needs one identified hardware owner']") until the stage ran out of attempts.
    The class spellings now route to this build, which places the reviewed part the draft named plus
    the series resistor its own rail and current parameters compute.
    """
    requirement = _requirement(
        "warm-white-led",
        parameters={
            "rail_voltage": 5.0,
            "led_vf": 2.0,
            "target_current_ma": 2.0,
            "color": "warm-white",
        },
        ports={"drive": "VBUS", "gnd": "GND"},
    ).model_copy(update={"exact_part": "e6c0805wway1uda(1.1t m)"})

    assert lowerer_contract_diagnostic(requirement) is None
    artifact = lower_requirement(requirement)
    assert artifact.lowerer_id == "led-current-resistor@1"
    by_role = {group.role: group for group in artifact.groups}
    # The reviewed record is the hardware, not a generic 0603 outline.
    assert by_role["led"].symbol == "e6c0805wway1uda-1-1t-m:E6C0805WWAY1UDA"
    assert by_role["led"].mpn == "E6C0805WWAY1UDA(1.1T M)"
    assert by_role["led"].reference_prefix == "D"
    # R = (5.0 - 2.0) / 2 mA = 1500 ohm, at or above the ideal on the E24 grid.
    assert by_role["resistor"].value == "1.5k"

    # The partial port set the live draft committed is refused with the missing contact named, so
    # the refusal is repairable at the stage that owns the requirement.
    diagnostic = lowerer_contract_diagnostic(requirement.model_copy(update={"ports": {"drive": "VBUS"}}))
    assert diagnostic is not None
    assert "'gnd'" in diagnostic.message and "unbound" in diagnostic.message

    # The other spelling the reviewed indicator records carry resolves the same way.
    assert (
        lower_requirement(requirement.model_copy(update={"family": "led-0603"})).lowerer_id
        == "led-current-resistor@1"
    )


def test_a_reviewed_dc_jack_is_built_on_its_own_symbol_and_footprint():
    """The reviewed DC inlet is placeable, so a `barrel-jack` requirement is not a dead end.

    Live run KC-HPD3YF asked for "a 12 V DC barrel jack", the architecture stage named the one
    reviewed carrier (`dc005`) as the prompt instructs, and the requirement was then refused as
    "no curated recipe and declares no interface". The record owns the contact functions and the
    symbol/footprint pair, so the build wires the draft's two nets onto them: tip on the positive
    net, sleeve on the return, and the switched jack's normally-closed contact left unconnected.
    """
    requirement = _requirement(
        "barrel-jack",
        ports={"positive": "VIN_12V", "gnd": "GND"},
    ).model_copy(update={"exact_part": "dc005"})

    assert lowerer_contract_diagnostic(requirement) is None
    artifact = lower_requirement(requirement)
    (group,) = artifact.groups
    assert group.value == "DC005" and group.mpn == "DC005"
    assert group.symbol == "dc005-barrel-jack:DC005_C431533"
    assert group.footprint == "dc005-barrel-jack:DC-IN-TH_DC005"
    assert {pin.pin: pin.net for pin in artifact.pins} == {"1": "VIN_12V", "3": "GND"}
    # Contact 2 is the normally-closed switch: closed to the tip only while no plug is inserted.
    assert {row.pin for row in artifact.no_connects} == {"2"}
    assert any("dc005" in note for note in artifact.assumptions)


def test_dc_jack_accepts_the_spellings_drafts_use_for_its_two_wires():
    """The corpus writes this inlet's rails several ways; all of them reach the same two contacts."""
    cases = (
        ({"positive": "VIN", "negative": "GND"}, ("VIN", "GND")),
        ({"vbus": "VIN", "sleeve": "GND"}, ("VIN", "GND")),
        ({"input_12v": "+12V", "gnd": "GND"}, ("+12V", "GND")),
    )
    for ports, (positive, reference) in cases:
        requirement = _requirement("barrel-jack", ports=ports).model_copy(
            update={"exact_part": "dc005"}
        )
        assert lowerer_contract_diagnostic(requirement) is None, ports
        artifact = lower_requirement(requirement)
        assert {pin.pin: pin.net for pin in artifact.pins} == {
            "1": positive,
            "3": reference,
        }, ports


def test_generic_dc_jack_uses_reviewed_identity_and_coalesces_contact_aliases():
    from kicraft.design.lowering import lowerer_summaries, registered_lowerers, lowerer_canonical_port_name

    requirement = _requirement(
        "barrel-jack",
        ports={"tip": "VIN", "positive": "VIN", "sleeve": "GND", "gnd": "GND"},
    )
    artifact = lower_requirement(requirement)
    assert artifact.groups[0].mpn == "DC005"
    assert {pin.pin: pin.net for pin in artifact.pins} == {"1": "VIN", "3": "GND"}
    assert {pin.pin for pin in artifact.no_connects} == {"2"}
    summary = next(row for row in lowerer_summaries() if row["lowerer"] == "reviewed-connector@1")
    assert summary["reviewed_exact_part"] == "DC005"
    lowerer = next(row for row in registered_lowerers() if row.lowerer_id == "reviewed-connector@1")
    assert lowerer_canonical_port_name(lowerer, "TIP") == "positive"
    assert lowerer_canonical_port_name(lowerer, "sleeve") == "gnd"


@pytest.mark.parametrize(
    "ports,first,second",
    [
        ({"tip": "VIN", "positive": "OTHER", "gnd": "GND"}, "tip='VIN'", "positive='OTHER'"),
        ({"positive": "VIN", "gnd": "GND", "sleeve": "RETURN"}, "gnd='GND'", "sleeve='RETURN'"),
    ],
)
def test_dc_jack_rejects_conflicting_contact_aliases(ports, first, second):
    requirement = _requirement("barrel-jack", ports=ports)
    with pytest.raises(ValueError) as exc:
        lower_requirement(requirement)
    assert first in str(exc.value) and second in str(exc.value)
    diagnostic = lowerer_contract_diagnostic(requirement)
    assert diagnostic is not None
    assert first in diagnostic.message and second in diagnostic.message


def test_dc_jack_rejects_unknown_or_incompatible_exact_identity():
    requirement = _requirement("barrel-jack", ports={"positive": "VIN", "gnd": "GND"})
    for identity in ("UNKNOWN-JACK", "TMP102AIDRLR"):
        with pytest.raises(ValueError):
            lower_requirement(requirement.model_copy(update={"exact_part": identity}))


def test_an_unrealizable_exact_part_names_the_part_in_the_diagnostic():
    """The build's own refusal is what the draft can act on; the generic sentence alone is not.

    KC-HPD3YF re-emitted the same named exact part through every rung of the ladder, because the
    only text it saw was "cannot realize this port/parameter combination" while the actionable
    half -- which part the build refuses -- sat in `evidence`.
    """
    requirement = _requirement(
        "status-led",
        parameters={"rail_voltage": 5.0, "led_vf": 2.0, "target_current_ma": 10},
        ports={"drive": "LED_DRIVE", "gnd": "GND"},
    ).model_copy(update={"exact_part": "S2B-PH-SM4-TB(LF)(SN)"})

    diagnostic = lowerer_contract_diagnostic(requirement)
    assert diagnostic is not None
    assert "does not implement the exact part" in diagnostic.message
    assert "S2B-PH-SM4-TB(LF)(SN)" in diagnostic.message


def test_a_connector_refusal_names_the_shape_it_needs():
    """A published-contract refusal has to say what is wrong with the declaration.

    Live run KC-HPD3YF declared its `terminals` requirement with one contact (`pin1`), and the
    only feedback across three rungs was "cannot realize this identity/port/parameter
    combination" -- the build returned None without a reason, so the draft had nothing to repair.
    The 1-contact case is a real bound, not an oversight: KiCad ships `Screw_Terminal_01x01` but
    no 1-position MKDS footprint, so the generic part cannot be placed.
    """
    def message(**kw):
        return lowerer_contract_diagnostic(
            CircuitRequirement(id="terminals", sheet="POWER", role="power_input", **kw)
        ).message

    one_contact = message(family="screw-terminal", parameters={"rows": 1}, ports={"pin1": "VOUT"})
    assert "carries 2 to 12 contacts and this requirement declares 1" in one_contact
    assert "positive`/`negative" in one_contact

    mixed = message(
        family="screw-terminal", parameters={"rows": 1},
        ports={"p2": "VOUT", "positive": "VIN"},
    )
    assert "cannot be numbered" in mixed and "p2" in mixed and "positive" in mixed

    too_many = message(
        family="screw-terminal", parameters={"rows": 1},
        ports={f"pin{i}": f"N{i}" for i in range(1, 14)},
    )
    assert "declares 13" in too_many
    # No reviewed block carries more than twelve positions, so a bigger demand is a
    # composition; the refusal names that shape instead of an unreachable single block.
    assert "split the demand across several terminal requirements" in too_many


def test_generic_terminal_bank_maps_contacts_and_reserves_quantity():
    def build(ports, minimum):
        return lower_requirement(CircuitRequirement(
            id="terminals", sheet="MAIN", role="connector", family="screw-terminal",
            parameters={"rows": 1}, ports=ports,
            obligations=[{"kind": "quantity", "original_obligation_id": "terminal_count",
                          "subject": "screw-terminal", "minimum": minimum}],
        ))

    bank = build({"pin1": "A", "pin2": "B", "pin3": "C", "pin4": "D"}, 4)
    assert bank.groups[0].quantity == 2
    assert bank.groups[0].mpn == "WJ126V-5.0-02P-14-00A"
    assert [(p.index, p.pin, p.net) for p in bank.pins] == [
        (0, "1", "A"), (0, "2", "B"), (1, "1", "C"), (1, "2", "D"),
    ]
    assert not bank.no_connects

    reserved = build({"pin1": "OUT", "pin2": "GND"}, 4)
    assert reserved.groups[0].quantity == 2
    assert [(p.index, p.pin, p.net) for p in reserved.pins] == [
        (0, "1", "OUT"), (0, "2", "GND"),
    ]
    assert [(p.index, p.pin) for p in reserved.no_connects] == [(1, "1"), (1, "2")]

    odd = build({f"pin{i}": f"N{i}" for i in range(1, 6)}, 5)
    assert odd.groups[0].quantity == 3
    assert [(p.index, p.pin, p.net) for p in odd.pins][-1] == (2, "1", "N5")
    assert [(p.index, p.pin) for p in odd.no_connects] == [(2, "2")]

    # The same partition must survive BOM group expansion and deterministic wiring.
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    requirement = CircuitRequirement(
        id="terminals", sheet="MAIN", role="connector", family="screw-terminal",
        ports={"pin1": "A", "pin2": "B", "pin3": "C", "pin4": "D"},
    )
    state = _state(requirement)
    (bom_unit,) = plan_stage_work_units("bom", state, {})
    candidate = deterministic_bom_candidate(bom_unit, state)
    assert candidate["groups"][0]["quantity"] == 2
    group = bank.groups[0]
    state["bom"]["parts"] = [
        {"ref": f"J{i + 1}", "sheet": "MAIN", "symbol": group.symbol,
         "footprint": group.footprint, "resolution_source": "lowerer",
         "resolution_id": bank.lowerer_id, "lowering_requirement_id": requirement.id,
         "lowering_role": "connector", "lowering_index": i}
        for i in range(2)
    ]
    symbol = lookup_pins(group.symbol, all_units=True)
    extras = {"symbol_pinouts": {"J1": symbol, "J2": symbol}}
    (unit,) = plan_stage_work_units("wiring", state, extras)
    wiring = deterministic_wiring_candidate(unit, state, extras)
    assert {(p["ref"], p["pin"]): p["net"] for p in wiring["pins"]} == {
        ("J1", "1"): "A", ("J1", "2"): "B",
        ("J2", "1"): "C", ("J2", "2"): "D",
    }


def test_a_terminal_demand_wider_or_narrower_than_its_pinned_block_composes():
    """The pinned reviewed block is the unit: a wider demand instantiates it, a narrower leaves spare.

    Held-out r3 `rp2040-dual-adc-usb` (2026-09-30) refused two drafts at the pinned width:
    an eight-contact `terminals` requirement pinning the four-position WJ126V-5.0-04P
    ("carries 4 contacts and this requirement declares 8") and a two-contact `terminal-ground`
    pinning the three-position WJ126V-5.0-03P. A position-array block IS its contacts, so the
    realizable shape is `ceil(count / block positions)` blocks of the *same* reviewed part,
    with the last block's surplus positions reserved unconnected -- never a refusal, and no
    other part invented.
    """
    def build(ports, exact_part):
        requirement = CircuitRequirement(
            id="terminals", sheet="ANALOG INPUTS", role="connector", family="screw-terminal",
            parameters={"rows": 1}, ports=ports,
        ).model_copy(update={"exact_part": exact_part})
        assert lowerer_contract_diagnostic(requirement) is None
        return lower_requirement(requirement)

    wider = build({f"pin{i}": f"AIN{i - 1}" for i in range(1, 9)}, "wj126v-5.0-04p-14-00a")
    (group,) = wider.groups
    assert group.quantity == 2 and group.mpn == "WJ126V-5.0-04P-14-00A"
    # Contacts 1-4 land on the first block, 5-8 on the second; nothing is left over.
    assert sorted((pin.index, pin.pin, pin.net) for pin in wider.pins) == [
        (0, "1", "AIN0"), (0, "2", "AIN1"), (0, "3", "AIN2"), (0, "4", "AIN3"),
        (1, "1", "AIN4"), (1, "2", "AIN5"), (1, "3", "AIN6"), (1, "4", "AIN7"),
    ]
    assert not wider.no_connects

    narrower = build({"pin1": "AIN_GND", "pin2": "GND"}, "wj126v-5.0-03p-14-00a")
    (group,) = narrower.groups
    assert group.quantity == 1 and group.mpn == "WJ126V-5.0-03P-14-00A"
    assert sorted((pin.index, pin.pin, pin.net) for pin in narrower.pins) == [
        (0, "1", "AIN_GND"), (0, "2", "GND"),
    ]
    assert [(row.index, row.pin) for row in narrower.no_connects] == [(0, "3")]

    # An unreviewed exact part is still refused, and the 2..12 contact bound still holds.
    unreviewed = lowerer_contract_diagnostic(
        CircuitRequirement(
            id="terminals", sheet="ANALOG INPUTS", role="connector", family="screw-terminal",
            parameters={"rows": 1}, ports={f"pin{i}": f"AIN{i}" for i in range(1, 9)},
        ).model_copy(update={"exact_part": "Connector:Screw_Terminal_01x08"})
    )
    assert unreviewed is not None and "is not a reviewed screw terminal" in unreviewed.message


def test_the_shapes_a_screw_terminal_publishes_still_build():
    """The explanation must not narrow the contract: both published spellings still lower."""
    for ports in ({"positive": "VIN", "negative": "GND"}, {"pin1": "A", "pin2": "B", "pin3": "C"}):
        requirement = CircuitRequirement(
            id="terminals", sheet="POWER", role="power_input", family="screw-terminal",
            parameters={"rows": 1}, ports=ports,
        )
        assert lowerer_contract_diagnostic(requirement) is None, ports
        artifact = lower_requirement(requirement)
        assert artifact.groups[0].role == "connector"


def test_a_reviewed_trimmer_is_built_on_its_own_symbol_and_footprint():
    """The prompt tells the stage to name a reviewed part for a demanded class, so naming one works.

    Live run KC-5UG8UR declared its `gain_pot` as the reviewed `3296W-1-103LF` and was refused as
    "no curated recipe and declares no interface" — the same contradiction the barrel jack and the
    indicator LED were fixed for. The build places the record the draft named, wiring the wiper and
    the travel ends onto the contacts the record's own pin map gives them (1 = CCW, 2 = wiper,
    3 = CW, per the datasheet's ordering block).
    """
    def build(ports):
        requirement = CircuitRequirement(
            id="gain_pot", sheet="SIGNAL CONDITIONING", role="analog_block",
            family="trim-potentiometer", parameters={}, ports=ports,
        ).model_copy(update={"exact_part": "3296W-1-103LF"})
        assert lowerer_contract_diagnostic(requirement) is None, ports
        return lower_requirement(requirement)

    three = build({"end_a": "IN", "wiper": "OUT", "end_b": "GND"})
    (group,) = three.groups
    assert group.value == "3296W-1-103LF" and group.mpn == "3296W-1-103LF"
    assert group.symbol == "trim-pot-3296w-10k:3296W-1-103LF"
    assert group.footprint == "trim-pot-3296w-10k:RES-ADJ-TH_3296W"
    assert {pin.pin: pin.net for pin in three.pins} == {"1": "IN", "2": "OUT", "3": "GND"}
    assert not three.no_connects

    # Wired as a rheostat (wiper + one end) the unused end is a no-connect, not a refusal, and
    # the corpus's other spellings for the same two ends reach the same contacts.
    rheostat = build({"wiper": "W", "end_a": "GND"})
    assert {pin.pin: pin.net for pin in rheostat.pins} == {"2": "W", "1": "GND"}
    assert {row.pin for row in rheostat.no_connects} == {"3"}
    for ports in ({"end1": "A", "end2": "B", "wiper": "W"},
                  {"contact1": "A", "contact3": "B", "wiper": "W"},
                  {"wiper": "W", "gnd": "GND"}):
        assert build(ports).groups[0].value == "3296W-1-103LF", ports


def test_a_trimmer_with_no_ports_is_told_which_contact_it_needs():
    """A draft that declares nothing must be told the one port to add, not handed a generic refusal."""
    requirement = CircuitRequirement(
        id="gain_pot", sheet="SIGNAL CONDITIONING", role="analog_block",
        family="trim-potentiometer", parameters={}, ports={},
    ).model_copy(update={"exact_part": "3296W-1-103LF"})
    diagnostic = lowerer_contract_diagnostic(requirement)
    assert diagnostic is not None and "wiper" in diagnostic.message


@pytest.mark.parametrize("relation", ["equal", "minimum"])
def test_a_stated_contact_count_sizes_the_header_the_circuit_only_partly_uses(relation):
    """The brief's "6-pin header" must not become a 2-pin header because two pins are used.

    Live 2026-09-25 (5 V to 3.3 V converter): the intent and the committed architecture both carry
    "header pins = 6" on the header requirement, the circuit uses contacts 1 and 2, and the parts
    step emitted a 2-way header -- a board that could not mate with its host, with no diagnostic
    from any gate. The stated count now sizes the part, and the unused contacts are no-connects.
    """
    requirement = CircuitRequirement(
        id="header",
        sheet="MAIN",
        role="connector",
        family="pin-header",
        parameters={"rows": 1, "gender": "male"},
        ports={"pin1": "HOST_5V", "pin2": "+3V3"},
        obligations=[
            {
                "kind": "quantitative",
                "original_obligation_id": "header-pin-count",
                "quantity": "header pins",
                "relation": relation,
                "value": 6.0,
                "minimum": None,
                "maximum": None,
                "unit": "pins",
            }
        ],
    )

    artifact = lower_requirement(requirement)

    assert artifact.groups[0].symbol == "Connector_Generic:Conn_01x06"
    assert {pin.pin: pin.net for pin in artifact.pins} == {"1": "HOST_5V", "2": "+3V3"}
    assert {row.pin for row in artifact.no_connects} == {"3", "4", "5", "6"}

    # A circuit that already uses the stated count is unchanged, and so is a header with no
    # stated count at all (its size is still the highest contact the draft named).
    assert lower_requirement(
        requirement.model_copy(
            update={"ports": {f"pin{index}": f"N{index}" for index in range(1, 7)}}
        )
    ).groups[0].symbol == "Connector_Generic:Conn_01x06"
    assert lower_requirement(
        requirement.model_copy(update={"obligations": [], "ports": {"pin1": "A", "pin2": "B"}})
    ).groups[0].symbol == "Connector_Generic:Conn_01x02"


@pytest.mark.parametrize("exact_part", [None, "PM254V-11-08-H85"])
def test_sparse_female_header_retains_ordered_physical_pads_and_inch_pitch(exact_part):
    from pathlib import Path

    import pcbnew

    from kicraft.design.synthesis.footprint_library import load_footprint

    requirement = CircuitRequirement(
        id="light-header", sheet="MAIN", role="connector", family="pin-header",
        exact_part=exact_part, parameters={"gender": "female", "pitch_mm": 2.54},
        ports={"pin3": "GND", "pin1": "CONDITIONED", "pin2": "+5V"},
        obligations=[
            {"kind": "quantitative", "original_obligation_id": "header-width",
             "quantity": "header pins", "relation": "equal", "value": 8, "unit": "pins"},
            {"kind": "quantitative", "original_obligation_id": "header-pitch",
             "quantity": "header pitch", "relation": "equal", "value": 0.1, "unit": "inch"},
        ],
    )
    artifact = lower_requirement(requirement)
    (group,) = artifact.groups
    assert group.quantity == 1 and group.mpn.casefold() == "pm254v-11-08-h85"
    assert {pin.pin: pin.net for pin in artifact.pins} == {
        "1": "CONDITIONED", "2": "+5V", "3": "GND",
    }
    assert {pin.pin for pin in artifact.no_connects} == {"4", "5", "6", "7", "8"}
    footprint, _ = load_footprint(pcbnew, *group.footprint.split(":"), project_root=Path("."))
    pads = {pad.GetNumber(): pad.GetPosition() for pad in footprint.Pads()}
    assert set(pads) == {str(pin) for pin in range(1, 9)}
    assert sorted((
        len({position.x for position in pads.values()}),
        len({position.y for position in pads.values()}),
    )) == [1, 8]
    for pin in range(1, 8):
        first, second = pads[str(pin)], pads[str(pin + 1)]
        pitch = math.hypot(pcbnew.ToMM(second.x - first.x), pcbnew.ToMM(second.y - first.y))
        assert pitch == pytest.approx(2.54)

    if exact_part:
        # The reviewed SKU has eight actual positions even if no width was requested
        # or the requested width was only a lower bound.
        minimum = requirement.obligations[0].model_copy(update={"relation": "minimum", "value": 6})
        for obligations in ([], [minimum]):
            fixed = lower_requirement(requirement.model_copy(update={"obligations": obligations}))
            assert {pin.pin for pin in fixed.no_connects} == {"4", "5", "6", "7", "8"}


@pytest.mark.parametrize(
    ("relation", "count", "rows", "part", "last_pin", "expected"),
    [
        ("equal", 8, 1, None, 9, "pin9 exceeds"),
        ("equal", 8, 1, "PM254V-11-08-H85", 9, "pin9 exceeds"),
        ("equal", 6, 1, "PM254V-11-08-H85", 2, "needs exactly 6"),
        ("equal", 8, 1, "PM254V-11-04-H85", 2, "needs exactly 8"),
        ("equal", 7, 2, None, 2, "needs exactly 7"),
        ("minimum", 6, 1, "PM254V-11-08-H85", 9, "pin9 is outside"),
        ("minimum", 6, 1, None, 8, "Conn_01x08"),
        ("minimum", 7, 2, None, 2, "Conn_02x04_Odd_Even"),
    ],
)
def test_pin_header_position_limits_apply_to_the_physical_carrier(
    relation, count, rows, part, last_pin, expected,
):
    requirement = CircuitRequirement(
        id="header", sheet="MAIN", role="connector", family="pin-header", exact_part=part,
        parameters={"rows": rows}, ports={"pin1": "SIGNAL", f"pin{last_pin}": "GND"},
        obligations=[{
            "kind": "quantitative", "original_obligation_id": "header-width",
            "quantity": "header pins", "relation": relation, "value": count, "unit": "count",
        }],
    )
    if expected.startswith("Conn_"):
        artifact = lower_requirement(requirement)
        assert artifact.groups[0].symbol == f"Connector_Generic:{expected}"
        assert {pin.pin: pin.net for pin in artifact.pins} == {"1": "SIGNAL", str(last_pin): "GND"}
        assert {pin.pin for pin in artifact.no_connects} == {str(n) for n in range(2, 9) if n != last_pin}
    else:
        diagnostic = lowerer_contract_diagnostic(requirement)
        assert diagnostic is not None and expected in diagnostic.message


@pytest.mark.parametrize("exact_part", [None, "PM254V-11-08-H85"])
def test_pin_header_refuses_incompatible_retained_pitch(exact_part):
    requirement = CircuitRequirement(
        id="header", sheet="MAIN", role="connector", family="pin-header", exact_part=exact_part,
        ports={"pin1": "SIGNAL", "pin2": "GND"},
        obligations=[{
            "kind": "quantitative", "original_obligation_id": "header-pitch",
            "quantity": "header contact pitch", "relation": "equal", "value": 0.05, "unit": "in",
        }],
    )
    diagnostic = lowerer_contract_diagnostic(requirement)
    assert "0.05 in" in diagnostic.message and "2.54 mm" in diagnostic.message


def test_pin_header_refuses_a_declared_remap_of_a_numbered_pad():
    requirement = CircuitRequirement(
        id="header", sheet="MAIN", role="connector", family="pin-header",
        ports={"pin1": "SIGNAL", "pin2": "GND"},
        declared_interface={"ports": [
            {"key": "pin1", "pin": "2", "direction": "passive", "function": "signal"},
            {"key": "pin2", "pin": "1", "direction": "passive", "function": "return"},
        ]},
    )
    assert "pin1 means physical pad 1, not pad 2" in lowerer_contract_diagnostic(requirement).message


def test_r2r_ladder_takes_its_published_output_spelling_with_the_expanded_bits():
    """The ladder's two contact spellings are one contract; a draft may spell the output either way.

    The breaker's own record: r2r-dac r13 declared `bit0..bit7` (the expanded contacts) with the
    output spelled `analog_output` (the compact form's name for the same contact) and was refused
    even though the published contract is exactly "<bit0..bitN/output/gnd or
    digital_inputs/analog_output>". The build takes the published spelling instead of refusing a
    draft whose contacts the family publishes.
    """
    requirement = _requirement(
        "r2r-ladder",
        parameters={"bits": 8, "r_value": 10_000, "two_r_value": 20_000},
        ports={
            **{f"bit{index}": f"BIT{index}" for index in range(8)},
            "analog_output": "DAC_OUT",
            "gnd": "GND",
        },
    )
    assert lower_requirement(requirement).lowerer_id == "r2r-ladder@1"
    assert lowerer_contract_diagnostic(requirement) is None


def test_r2r_ladder_still_takes_its_compact_contact_form():
    """The compact spelling keeps working: the synonym is a second spelling, not a replacement."""
    requirement = _requirement(
        "r2r-ladder",
        parameters={"bits": 4, "r_value": 10_000},
        ports={"digital_inputs": "BIT0-BIT3", "analog_output": "DAC_OUT"},
    )
    assert lower_requirement(requirement).lowerer_id == "r2r-ladder@1"


def test_r2r_ladder_still_refuses_an_unknown_contact():
    """A contact the contract does not publish is still refused."""
    diagnostic = lowerer_contract_diagnostic(
        _requirement(
            "r2r-ladder",
            parameters={"bits": 4, "r_value": 10_000},
            ports={
                **{f"bit{index}": f"BIT{index}" for index in range(4)},
                "analog_output": "DAC_OUT",
                "gnd": "GND",
                "vref": "REF",
            },
        )
    )
    assert diagnostic is not None
    assert "vref" in diagnostic.message


def test_touch_pad_takes_the_electrode_pin_count():
    """A pad field's `pins` may be the count its `count` already states.

    chamfered-badge r13/r14/r15 declared `count: 2, pins: 2, no_copper_underlay: true` and was
    refused for a parameter-shape the published contract never stated. One electrode needs one
    pin, so the count is the same statement; the electrodes-on-one-net defect is still refused,
    because that is the one the netlist can be wrong about.
    """
    requirement = _requirement(
        "capacitive-touch-pad",
        parameters={"count": 2, "pins": 2, "no_copper_underlay": True},
        ports={"touch1": "TOUCH_A", "touch2": "TOUCH_B"},
    )
    assert lower_requirement(requirement).lowerer_id == "capacitive-touch-pad@1"
    assert lowerer_contract_diagnostic(requirement) is None


@pytest.mark.parametrize(
    "parameters",
    [
        {"count": 2, "pins": 3, "no_copper_underlay": True},
        {"count": 2, "pins": 2, "no_copper_underlay": False},
    ],
)
def test_touch_pad_still_refuses_a_pin_count_that_contradicts_its_electrodes(parameters):
    """The completion is bounded: a different count, or a permitted underlay, still refuses."""
    with pytest.raises(ValueError):
        lower_requirement(
            _requirement(
                "capacitive-touch-pad",
                parameters=parameters,
                ports={"touch1": "TOUCH_A", "touch2": "TOUCH_B"},
            )
        )


def test_a_contact_bound_under_a_published_spelling_is_not_reported_unbound():
    """`output` is the trimmer's published wiper spelling, so the wiper *is* bound.

    The build reads the spelling groups; the contract check read none, so a draft that bound
    `output` (and nothing else wrong) would have been told its `wiper` was unbound.
    """
    requirement = _requirement(
        "trim-potentiometer",
        ports={"gnd": "GND", "output": "FILTERED_SIGNAL", "end_a": "GND"},
    ).model_copy(update={"exact_part": "3296W-1-103LF"})
    assert lower_requirement(requirement).lowerer_id == "trim-potentiometer@1"
    assert lowerer_contract_diagnostic(requirement) is None


def test_a_parameter_the_lowerer_does_not_publish_is_named_with_the_accepted_keys():
    """The refusal names the repair: the parameter the contract rejects, not a bound contact.

    Live rc-lowpass r13/r14/r15: the draft stated the composition's `capacitance_f` /
    `capacitor_exact_part` on a bare trimmer and bound its wiper as `output`. The refusal said
    "['wiper'] is unbound" -- a contact that was bound -- while what actually stopped the build was
    the parameter key, so three repair rounds changed the ports and never the parameters.
    """
    requirement = _requirement(
        "trim-potentiometer",
        parameters={"resistance_ohm": 10_000},
        ports={"gnd": "GND", "output": "FILTERED_SIGNAL"},
    ).model_copy(update={"exact_part": "3296W-1-103LF"})
    diagnostic = lowerer_contract_diagnostic(requirement)
    assert diagnostic is not None
    assert "does not accept parameters" in diagnostic.message
    assert "resistance_ohm" in diagnostic.message
    assert "wiper" not in diagnostic.message
    # The trimmer's accepted key set is empty, and the message says so.
    assert "takes no parameters" in diagnostic.message


def test_a_trimmer_with_no_end_bound_is_still_refused_by_name():
    """A genuinely unbound travel end is still refused, and still names the missing contact."""
    diagnostic = lowerer_contract_diagnostic(
        _requirement(
            "trim-potentiometer", ports={"gnd": "GND", "output": "FILTERED_SIGNAL"}
        ).model_copy(update={"exact_part": "3296W-1-103LF"})
    )
    assert diagnostic is None  # gnd is itself a published end spelling: the rheostat builds

    bare = lowerer_contract_diagnostic(
        _requirement("trim-potentiometer", ports={"vcc": "RAIL"}).model_copy(
            update={"exact_part": "3296W-1-103LF"}
        )
    )
    assert bare is not None
    assert "wiper" in bare.message


def _distribution_requirement(
    *, channels=4, voltage=18.0, current=0.5, enable=True, reset=False, rgb=False
):
    return CircuitRequirement(
        id="distribution",
        sheet="POWER",
        role="power_input",
        family="fused-power-distribution",
        parameters={
            "channels": channels,
            "input_voltage_v": voltage,
            "source_current_a": current,
            "enable_jumper": enable,
            "reset_button": reset,
            "rgb_status": rgb,
        },
        ports={
            "input": "SOURCE_POSITIVE",
            "gnd": "SOURCE_RETURN",
            **{f"output{index}": f"LOAD_{index}_POSITIVE" for index in range(1, channels + 1)},
        },
    )


@pytest.mark.parametrize("channels", [2, 4, 8])
def test_fused_distribution_has_distinct_post_fuse_outputs_and_safe_enable(channels):
    artifact = lower_requirement(_distribution_requirement(channels=channels, current=0.5))
    assert artifact.lowerer_id == "fused-power-distribution@1"
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    source_bus = "__KICRAFT_DISTRIBUTION__distribution__SWITCHED"
    for index in range(channels):
        output = f"LOAD_{index + 1}_POSITIVE"
        # A distinct fuse is the only route from the switched source to each
        # terminal's positive contact; every terminal return is the source return.
        assert pins[("branch_fuse", index, "1")] == source_bus
        assert pins[("branch_fuse", index, "2")] == output
    assert pins[("source_fuse", 0, "1")] == "SOURCE_POSITIVE"
    assert pins[("source_fuse", 0, "2")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("global_switch", 0, "1")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("global_switch", 0, "5")] == source_bus
    assert pins[("global_switch", 0, "4")] == "__KICRAFT_DISTRIBUTION__distribution__GATE"
    assert pins[("gate_clamp", 0, "1")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("gate_clamp", 0, "2")] == "__KICRAFT_DISTRIBUTION__distribution__GATE"
    assert pins[("enable_jumper", 0, "2")] == "SOURCE_RETURN"


def test_fused_distribution_refuses_missing_or_bypassed_output_contracts():
    requirement = _distribution_requirement(channels=2, current=0.5)
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update={"ports": {
            "input": "SOURCE_POSITIVE", "gnd": "SOURCE_RETURN", "output1": "LOAD_1_POSITIVE",
        }}))
    # An output on the source net would bypass its own physical fuse and is never
    # normalized into a superficially valid distribution.
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update={"ports": {
            "input": "SOURCE_POSITIVE", "gnd": "SOURCE_RETURN",
            "output1": "SOURCE_POSITIVE", "output2": "LOAD_2_POSITIVE",
        }}))
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update={"ports": {
            **requirement.ports, "input": requirement.ports["gnd"],
        }}))
    with pytest.raises(ValueError):
        lower_requirement(requirement.model_copy(update={"parameters": {
            **requirement.parameters, "channels": 2.5,
        }}))


def test_five_volt_power_cycle_is_real_reverse_blocked_and_discharged():
    artifact = lower_requirement(
        _distribution_requirement(channels=2, voltage=5.0, current=0.5, enable=True, reset=True)
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    for index in range(2):
        output = f"LOAD_{index + 1}_POSITIVE"
        assert pins[("branch_switch", index, "1")] == f"__KICRAFT_DISTRIBUTION__distribution__FUSED_{index + 1}"
        assert pins[("branch_switch", index, "6")] == output
        assert pins[("output_discharge", index, "1")] == output
        assert pins[("output_discharge", index, "2")] == "SOURCE_RETURN"
    assert {row.pin for row in artifact.no_connects if row.role == "branch_switch"} == {"4"}


@pytest.mark.parametrize("voltage", [18.0, 24.0])
def test_high_voltage_power_cycle_has_isolated_rtn_and_real_global_efuse(voltage):
    artifact = lower_requirement(
        _distribution_requirement(channels=2, voltage=voltage, current=1.0, enable=True, reset=True)
    )
    switch = next(group for group in artifact.groups if group.role == "efuse_power_cycle_button")
    assert switch.mpn == "KMR232NGULCLFS"
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    assert pins[("global_efuse", 0, "9")] == "SOURCE_RETURN"
    assert pins[("global_efuse", 0, "8")] == "__KICRAFT_DISTRIBUTION__distribution__EFUSE_RTN"
    assert pins[("global_efuse", 0, "17")] == "__KICRAFT_DISTRIBUTION__distribution__EFUSE_RTN"
    assert pins[("global_efuse", 0, "15")] == "__KICRAFT_DISTRIBUTION__distribution__EFUSE_OUT"
    assert pins[("efuse_power_cycle_button", 0, "2")] == "__KICRAFT_DISTRIBUTION__distribution__EFUSE_RTN"
    assert pins[("efuse_power_cycle_button", 0, "1")] == pins[("global_efuse", 0, "7")]
    for index in range(2):
        assert pins[("branch_fuse", index, "1")] == "__KICRAFT_DISTRIBUTION__distribution__EFUSE_OUT"
        assert pins[("efuse_output_discharge", index, "1")] == f"LOAD_{index + 1}_POSITIVE"
    assert {row.pin for row in artifact.no_connects if row.role == "global_efuse"} == {
        "4", "6", "10", "13", "14"
    }


def test_three_amp_distribution_is_not_clamped_to_a_smaller_switch():
    with pytest.raises(ValueError):
        lower_requirement(_distribution_requirement(channels=8, voltage=18.0, current=3.0, reset=True))


def test_discrete_rgb_status_uses_actual_source_and_output_presence():
    artifact = lower_requirement(
        _distribution_requirement(channels=2, voltage=24.0, current=0.5, enable=False, rgb=True)
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    assert pins[("rgb_status_led", 0, "2")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("rgb_base_resistor", 0, "1")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("rgb_base_resistor", 5, "1")] == "LOAD_1_POSITIVE"
    assert pins[("rgb_base_resistor", 10, "1")] == "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED"
    assert pins[("rgb_sense_base_resistor", 0, "1")] == "LOAD_1_POSITIVE"
    assert pins[("rgb_output_sense", 0, "3")] == "__KICRAFT_DISTRIBUTION__distribution__RGB_BASE_0"
    assert pins[("rgb_driver", 0, "2")] == "SOURCE_RETURN"


@pytest.mark.parametrize("reset,role,anode,cathodes", [
    (False, "rgb_status_led", "__KICRAFT_DISTRIBUTION__distribution__SOURCE_FUSED", (
        "__KICRAFT_DISTRIBUTION__distribution__RGB_RED_K", "__KICRAFT_DISTRIBUTION__distribution__RGB_GREEN_K",
        "__KICRAFT_DISTRIBUTION__distribution__RGB_BLUE_K",
    )),
    (True, "efuse_rgb_status_led", "SOURCE_POSITIVE", (
        "__KICRAFT_EFUSE_distribution__RGB_R", "__KICRAFT_EFUSE_distribution__RGB_G", "__KICRAFT_EFUSE_distribution__RGB_B",
    )),
])
def test_distribution_rgb_uses_reviewed_led_and_three_real_channel_paths(reset, role, anode, cathodes):
    artifact = lower_requirement(_distribution_requirement(
        channels=2, voltage=24.0, current=0.5, enable=False, reset=reset, rgb=True,
    ))
    group = next(group for group in artifact.groups if group.role == role)
    from kicraft.design.part_identity import reviewed_part
    led = reviewed_part("XL-1615RGBC-RF")
    assert (group.mpn.casefold(), group.symbol, group.footprint) == (
        led.identity, led.symbol, led.footprint,
    )
    pins = {pin.pin: pin.net for pin in artifact.pins if pin.role == role}
    assert pins[led.port_pins["common_anode"]] == anode
    assert tuple(pins[led.port_pins[f"{color}_cathode"]] for color in ("red", "green", "blue")) == cathodes
    resistor_role = "efuse_rgb_current_resistor" if reset else "rgb_channel_resistor"
    for cathode in cathodes:
        assert any(pin.role == resistor_role and pin.net == cathode for pin in artifact.pins)


def test_reset_without_enable_jumper_defaults_to_powered_outputs():
    artifact = lower_requirement(
        _distribution_requirement(channels=2, voltage=5.0, enable=False, reset=True)
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    control = pins["branch_switch", 0, "3"]
    assert pins["branch_switch", 1, "3"] == control
    assert pins["reset_enable_series", 0, "1"] == pins["source_fuse", 0, "2"]
    assert pins["reset_enable_series", 0, "2"] == control
    assert pins["power_cycle_button", 0, "1"] == control
    assert pins["power_cycle_button", 0, "2"] == "SOURCE_RETURN"


def test_analog_power_cycle_reset_has_one_real_switched_load_rail():
    artifact = lower_requirement(
        CircuitRequirement(
            id="analog-reset", sheet="ANALOG", role="power_input",
            family="analog-power-cycle-reset",
            parameters={"rail_voltage_v": 5.0, "source_current_a": 0.5},
            ports={"input": "ANALOG_PRE", "output": "ANALOG_SWITCHED", "gnd": "AGND"},
        )
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    supervisor = next(group for group in artifact.groups if group.role == "power_cycle_supervisor")
    assert supervisor.mpn == "TPS3808G50DBVR"
    assert pins["power_cycle_switch", 0, "1"] == "ANALOG_PRE"
    assert pins["power_cycle_switch", 0, "6"] == "ANALOG_SWITCHED"
    assert pins["power_cycle_supervisor", 0, "6"] == "ANALOG_PRE"
    assert pins["power_cycle_supervisor", 0, "5"] == "ANALOG_SWITCHED"
    assert pins["power_cycle_supervisor", 0, "3"] == "ANALOG_PRE"
    assert pins["power_cycle_supervisor", 0, "1"] != pins["power_cycle_switch", 0, "3"]
    assert {pins["supervisor_reset_pullup", 0, "1"], pins["supervisor_reset_pullup", 0, "2"]} == {
        pins["power_cycle_supervisor", 0, "1"], pins["power_cycle_switch", 0, "3"],
    }
    assert pins["output_discharge", 0, "1"] == "ANALOG_SWITCHED"
    assert pins["output_discharge", 0, "2"] == "AGND"

def test_analog_power_cycle_reset_exports_only_supervised_isolation_release():
    artifact = lower_requirement(
        CircuitRequirement(
            id="analog-reset", sheet="ANALOG", role="power_input",
            family="analog-power-cycle-reset",
            parameters={"rail_voltage_v": 5.0, "source_current_a": 0.5},
            ports={
                "input": "HOST_5V", "output": "SWITCHED_5V", "gnd": "AGND",
                "isolation_enable": "ISOLATION_RELEASE",
            },
        )
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    assert pins["isolation_control_buffer", 0, "4"] == "ISOLATION_RELEASE"
    assert pins["isolation_control_buffer", 0, "2"] == pins["power_cycle_supervisor", 0, "1"]
    assert pins["isolation_control_buffer", 0, "5"] == "HOST_5V"
    assert pins["isolation_control_buffer", 0, "3"] == "AGND"
    assert pins["power_cycle_supervisor", 0, "1"] != "ISOLATION_RELEASE"
    assert pins["power_cycle_supervisor", 0, "1"] != pins["power_cycle_switch", 0, "3"]
    assert {pins["supervisor_reset_pullup", 0, "1"], pins["supervisor_reset_pullup", 0, "2"]} == {
        pins["power_cycle_supervisor", 0, "1"], pins["power_cycle_switch", 0, "3"],
    }


def test_analog_conditioner_isolates_every_external_output_for_power_cycle_reset():
    artifact = lower_requirement(
        CircuitRequirement(
            id="humidity-reset", sheet="ANALOG", role="analog_block",
            family="analog-conditioner",
            parameters={"channel_count": 2, "sensor_type": "humidity", "power_cycle_isolation": True},
            ports={
                "vplus": "SWITCHED_5V", "vminus": "AGND", "analog_out_return": "AGND",
                "isolation_vdd": "HOST_5V", "isolation_enable": "POWER_CYCLE_EN",
                "sensor_1_signal": "RAW_1", "sensor_1_return": "AGND",
                "sensor_2_signal": "RAW_2", "sensor_2_return": "AGND",
                "conditioned_1": "ANALOG_1", "conditioned_2": "ANALOG_2",
                "analog_out_1": "HOST_OUT_1", "analog_out_2": "HOST_OUT_2",
            },
        )
    )
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    assert pins["output_isolator", 0, "1"] == "ANALOG_1"
    assert pins["output_isolator", 0, "2"] == "HOST_OUT_1"
    assert pins["output_isolator", 0, "4"] == "POWER_CYCLE_EN"
    assert pins["output_isolator", 0, "5"] == "HOST_5V"

@pytest.mark.parametrize(
    "parameters",
    (
        {"rail_voltage_v": 3.3, "source_current_a": 0.5},
        {"rail_voltage_v": 24.0, "source_current_a": 0.5},
        {"rail_voltage_v": 5.0, "source_current_a": 1.0},
    ),
)
def test_analog_power_cycle_reset_refuses_unqualified_voltage_and_source_current(parameters):
    with pytest.raises(ValueError):
        lower_requirement(
            CircuitRequirement(
                id="analog-reset", sheet="ANALOG", role="power_input",
                family="analog-power-cycle-reset", parameters=parameters,
                ports={"input": "ANALOG_PRE", "output": "ANALOG_SWITCHED", "gnd": "AGND"},
            )
        )


@pytest.mark.parametrize("voltage", [6.0, 7.4, 8.4, 12.0, 18.0, 24.0])
def test_efuse_divider_allows_its_input_with_resistor_and_source_tolerance(voltage):
    from kicraft.design.synthesis.validation import _resistance_ohms

    requirement = _distribution_requirement(voltage=voltage, reset=True)
    artifact = lower_requirement(requirement)
    pins = {(pin.role, pin.index, pin.pin): pin.net for pin in artifact.pins}
    adjacency = {}
    for group in artifact.groups:
        if not group.role.startswith("efuse_uvlo_ovp_"):
            continue
        resistance = _resistance_ohms(group.value)
        for index in range(group.quantity):
            left, right = pins[group.role, index, "1"], pins[group.role, index, "2"]
            adjacency.setdefault(left, []).append((right, resistance))
            adjacency.setdefault(right, []).append((left, resistance))
    # Solve the actual series chain from RTN, rather than trusting UVLO/OVP labels.
    current = pins["global_efuse", 0, "8"]
    below = {current: 0.0}
    while current != requirement.ports["input"]:
        choices = [(net, resistance) for net, resistance in adjacency[current] if net not in below]
        assert len(choices) == 1
        following, resistance = choices[0]
        below[following] = below[current] + resistance
        current = following
    total = below[current]
    uvlo_below = below[pins["global_efuse", 0, "3"]]
    ovp_below = below[pins["global_efuse", 0, "5"]]
    # Independent 1% resistor extrema and a 5% input source tolerance.
    uvlo_min = voltage * .95 * uvlo_below * .99 / (
        uvlo_below * .99 + (total - uvlo_below) * 1.01
    )
    ovp_max = voltage * 1.05 * ovp_below * 1.01 / (
        ovp_below * 1.01 + (total - ovp_below) * .99
    )
    assert uvlo_min > 1.225
    assert ovp_max < 1.170


@pytest.mark.parametrize("voltage,reset", [(5.0, False), (24.0, True)])
def test_distribution_internal_nodes_are_unique_per_requirement(voltage, reset):
    base = _distribution_requirement(channels=2, voltage=voltage, reset=reset, rgb=True)
    first = lower_requirement(base.model_copy(update={"id": "first"}))
    second = lower_requirement(base.model_copy(update={"id": "second"}))
    def internal(artifact):
        return {pin.net for pin in artifact.pins if pin.net.startswith(
            ("__KICRAFT_DISTRIBUTION__", "__KICRAFT_EFUSE_")
        )}
    assert internal(first)
    assert internal(second)
    assert not internal(first) & internal(second)


def test_analog_power_cycle_internal_nodes_are_unique_per_requirement():
    base = CircuitRequirement(
        id="first", sheet="ANALOG", role="power_input",
        family="analog-power-cycle-reset",
        parameters={"rail_voltage_v": 5.0, "source_current_a": 0.5},
        ports={"input": "IN", "output": "OUT", "gnd": "GND"},
    )
    first = lower_requirement(base)
    second = lower_requirement(base.model_copy(update={"id": "second"}))
    def internal(artifact):
        return {pin.net for pin in artifact.pins if pin.net.startswith("__KICRAFT_ANALOG_POWER_CYCLE__")}
    assert internal(first)
    assert internal(second)
    assert not internal(first) & internal(second)


def test_rgb_indicator_internal_nodes_are_unique_per_requirement():
    base = CircuitRequirement(
        id="first", sheet="IO", role="user_io", family="rgb-led",
        parameters={"target_current_ma": 2.0},
        ports={"vdd_5v": "5V", "gnd": "GND", "red": "R", "green": "G", "blue": "B"},
    )
    first = lower_requirement(base)
    second = lower_requirement(base.model_copy(update={"id": "second"}))
    def internal(artifact):
        return {pin.net for pin in artifact.pins if pin.net.startswith("__KICRAFT_RGB_INDICATOR_")}
    assert internal(first)
    assert internal(second)
    assert not internal(first) & internal(second)


@pytest.mark.parametrize(
    ("exact_part", "ports", "missing"),
    [
        (None, {"pin1": "SIGNAL"}, {"pin2"}),
    ],
)
def test_jst_repair_identifies_missing_real_contacts_without_changing_part(exact_part, ports, missing):
    from kicraft.design.lowering import lowerer_contract_diagnostic

    request = _requirement("jst-xh-connector", ports=ports).model_copy(
        update={"exact_part": exact_part}
    )
    diagnostic = lowerer_contract_diagnostic(request)
    required = next(value.removeprefix("required_ports=") for value in diagnostic.evidence
                    if value.startswith("required_ports="))
    assert set(required.split(",")) - ports.keys() == missing
    repaired = request.model_copy(update={"ports": {**ports, **{pin: "GND" for pin in missing}}})
    artifact = lower_requirement(repaired)
    assert artifact.groups[0].mpn == (exact_part or "B2B-XH-A(LF)(SN)")
    assert {(pin.pin, pin.net) for pin in artifact.pins} == {
        (name.removeprefix("pin"), net) for name, net in repaired.ports.items()
    }


@pytest.mark.parametrize('dimension,unit', [('positions per row', 'positions'), ('columns', 'columns')])
def test_header_dimensions_intersect_as_grid(dimension, unit):
    def count(label, value, units, key):
        return dict(kind='quantitative', original_obligation_id=key, quantity='connector ' + label,
                    relation='equal', value=value, unit=units)

    header = CircuitRequirement(id='out', sheet='OUT', role='connector', family='pin-header',
        parameters={'rows': 2}, ports={'pin1': 'A', 'pin14': 'GND'}, obligations=[
            count('rows', 2, 'rows', 'rows'), count(dimension, 7, unit, 'columns'),
            count('pin count', 14, 'pins', 'total')])
    graph = lower_requirement(header)
    assert graph.groups[0].symbol == 'Connector_Generic:Conn_02x07_Odd_Even'
    assert len(graph.no_connects) == 12
    header.parameters['rows'] = 1
    assert 'row count' in lowerer_contract_diagnostic(header).message
    header.parameters['rows'] = 2
    header.obligations[1].value = 8
    assert 'common whole width' in lowerer_contract_diagnostic(header).message


def test_fixed_jst_carrier_preserves_declared_wires_and_marks_spare_contact_nc():
    request = _requirement(
        "jst-xh-connector", ports={"pin1": "A", "pin2": "B", "pin3": "+5V"},
    ).model_copy(update={"exact_part": "B4B-XH-A(LF)(SN)"})
    artifact = lower_requirement(request)
    assert artifact.groups[0].mpn == "B4B-XH-A(LF)(SN)"
    assert {(pin.pin, pin.net) for pin in artifact.pins} == {
        ("1", "A"), ("2", "B"), ("3", "+5V"),
    }
    assert {pin.pin for pin in artifact.no_connects} == {"4"}
