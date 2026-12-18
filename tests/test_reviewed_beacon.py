from pathlib import Path

import pytest

from kicraft.design.models import Architecture, ConversationState, IntentSlot
from kicraft.design.part_identity import reviewed_part
from kicraft.design.reviewed_beacon import prepare, verify
from kicraft.design.synthesis.rf_layout import corner_violations
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.silk_plan import required_labels
from kicraft.design.synthesis.validation import check_power_pin_polarity
from kicraft.server.reviewed_filter import _construct


def _intent():
    return IntentSlot(
        goal="Coin-operated Bluetooth advertising device with one user switch and ceramic antenna.",
        named_parts=["nRF52840"],
        obligations=[dict(kind="physical", original_obligation_id=name, component_class=kind)
                     for name, kind in (("radio", "bluetooth-le-soc"), ("radiator", "chip-antenna"),
                                        ("primary-cell", "coin-cell-holder"), ("control", "push-button"))],
    )


@pytest.fixture
def beacon(tmp_path):
    intent = _intent()
    arch, bom = _construct(intent, tmp_path, prepare(intent))
    return intent, Architecture.model_validate(arch), bom


def test_device_count_and_physical_class_share_an_owner(tmp_path):
    data = _intent().model_dump()
    data["obligations"][0]["component_class"] = "microcontroller"
    data["obligations"].append(dict(kind="quantity", original_obligation_id="device-count",
                                    subject="microcontroller", minimum=1))
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].minimum = 2
    with pytest.raises(ValueError, match="device-count"):
        prepare(source)


def test_single_button_alias_must_keep_its_proven_count(tmp_path):
    source = _intent()
    source.obligations[-1].component_class = "button"
    from kicraft.design.models import QuantityObligation
    count = QuantityObligation(kind="quantity", original_obligation_id="count", subject="button", minimum=1)
    source.obligations.append(count)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    count.minimum = 2
    with pytest.raises(ValueError, match="incompatible"):
        prepare(source)


def test_ble_advertising_requires_a_real_match_and_radiator(beacon, tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    from kicraft.design.reviewed_beacon import FABRICATION_HOLD
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.composition import fabrication_holds, resolve_composition

    intent, _, baseline = beacon
    data = intent.model_dump()
    data["obligations"] = data["obligations"][1:]
    data["obligations"].append(dict(kind="external_interface", original_obligation_id="advertising",
                                    protocol="ble"))
    source = canonicalize_intent(IntentSlot.model_validate(data),
                                 "An nRF52840 BLE beacon with a chip antenna, coin-cell holder and one pushbutton.")
    composition = resolve_composition(source)
    assert composition.complete
    raw, bom = _construct(source, tmp_path, composition.draft)
    architecture = Architecture.model_validate(raw)
    assert [(req.id, row.protocol) for req in architecture.requirements for row in req.obligations
            if row.original_obligation_id == "advertising"] == [("core", "ble")]
    assert fabrication_holds(architecture) == (FABRICATION_HOLD,)
    assert bom.parts == baseline.parts
    assert bom.connections == baseline.connections
    assert check_requirement_physical_realization(architecture, bom).ok

    antenna = next(p.ref for p in bom.parts if p.lowering_role == "antenna")
    for net in bom.connections:
        net.endpoints[:] = [ep for ep in net.endpoints if ep.ref != antenna]
    result = check_requirement_physical_realization(architecture, bom)
    assert not result.ok
    assert any("E_EXTERNAL_INTERFACE" in bad and "'ble'" in bad for bad in result.offenders)
    source.obligations[-1].protocol = "bluetooth-classic"
    with pytest.raises(ValueError, match="advertising"):
        prepare(source)


def test_beacon_does_not_substitute_explicit_order():
    source = _intent().model_copy(update={"named_parts": ["NRF52840-QIAA-R7"]})
    with pytest.raises(ValueError, match="unreviewed beacon part"):
        prepare(source)


def test_beacon_power_radio_and_controls_are_physically_owned(beacon, tmp_path):
    intent, arch, bom = beacon
    roles = {part.lowering_role: part.ref for part in bom.parts}
    assert not isolate_owned_blocks(bom, arch)
    verify(bom)
    labels = required_labels(ConversationState(intent=intent, architecture=arch, bom=bom), tmp_path)
    assert {label.anchor.ref: label.text for label in labels if label.text} == {
        roles["holder"]: "CR2032", roles["button"]: "USER", roles["swd"]: "SWD",
    }
    pinout = next(label for label in labels if label.anchor.ref == roles["swd"] and label.pins)
    assert [(pin.pin, pin.text) for pin in pinout.pins] == [
        ("1", "VTREF"), ("2", "GND"), ("3", "SWDIO"), ("4", "SWCLK"), ("5", "NRST"),
    ]
    # A design can still have each required part after a ground/feed reversal.
    for connection in bom.connections:
        for item in connection.endpoints:
            if item.ref == roles["antenna"] and item.pin == "1":
                item.pin = "2"
    with pytest.raises(ValueError, match="RF topology mismatch"):
        verify(bom)


def test_grounding_vbus_does_not_qualify_an_enabled_usb_port(beacon):
    _, _, bom = beacon
    mcu = next(part for part in bom.parts if part.lowering_role == "mcu")
    assert check_power_pin_polarity(bom).ok
    # No permission to ground VBUS if a USB pad is repurposed or connected.
    net = next(row for row in bom.connections if any(p.ref == mcu.ref and p.pin == "AC24" for p in row.endpoints))
    net.endpoints.append(type(net.endpoints[0])(ref=mcu.ref, pin="AD4"))
    result = check_power_pin_polarity(bom)
    assert not result.ok and any(f"{mcu.ref}.AD2" in error for error in result.offenders)


@pytest.fixture
def rf_board():
    pcbnew = pytest.importorskip("pcbnew")
    asset = reviewed_part("RFANT3216120A5T")
    geometry = asset.support_network["rf_antenna_geometry"]
    library = Path(__file__).resolve().parents[1] / "kicraft" / "parts_library" / asset.bundle
    board = pcbnew.BOARD()
    board.SetCopperLayerCount(2)
    board.GetDesignSettings().SetBoardThickness(pcbnew.FromMM(1.2))

    def point(x, y):
        return pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))

    outline = ((5, 10), (30, 10), (30, 32), (5, 32))
    for i, start in enumerate(outline):
        edge = pcbnew.PCB_SHAPE()
        edge.SetShape(pcbnew.SHAPE_T_SEGMENT)
        edge.SetLayer(pcbnew.Edge_Cuts)
        edge.SetStart(point(*start))
        edge.SetEnd(point(*outline[(i + 1) % len(outline)]))
        board.Add(edge)

    antenna = pcbnew.FootprintLoad(str(library / f"{asset.bundle}.pretty"), "RFANT3216120A5T")
    stock = Path("/usr/share/kicad/footprints/Inductor_SMD.pretty")
    if not stock.is_dir():
        pytest.skip("native reference inductor footprint not installed")
    matching = pcbnew.FootprintLoad(str(stock), "L_0402_1005Metric")
    for fp, ref, position in ((antenna, "AE1", (27.58, 11.74)), (matching, "L1", (24.62, 11.74))):
        fp.SetReference(ref)
        fp.SetPosition(point(*position))
        board.Add(fp)
    feed, line, signal = [pcbnew.NETINFO_ITEM(board, label) for label in ("FEED", "LINE", "SIGNAL")]
    for net in (feed, line, signal):
        board.Add(net)
    for fp, pin, net in ((antenna, "1", feed), (matching, "1", line), (matching, "2", feed)):
        next(p for p in fp.Pads() if p.GetNumber() == pin).SetNetCode(net.GetNetCode())

    def track(layer, net, start, end):
        wire = pcbnew.PCB_TRACK(board)
        wire.SetLayer(layer)
        wire.SetStart(point(*start))
        wire.SetEnd(point(*end))
        wire.SetWidth(pcbnew.FromMM(0.18))
        board.Add(wire)
        wire.SetNetCode(net.GetNetCode())
        return wire

    return pcbnew, board, antenna, geometry, track, feed, line, signal


def test_only_owned_front_launch_can_enter_radiator_keepout(rf_board):
    pcbnew, board, _, geometry, track, _, line, signal = rf_board
    track(pcbnew.F_Cu, line, (23, 11.74), (24.135, 11.74))
    assert not corner_violations(board, "AE1", "L1", geometry)
    stray = track(pcbnew.F_Cu, signal, (23, 11.85), (24.3, 11.85))
    assert any("SIGNAL" in v for v in corner_violations(board, "AE1", "L1", geometry))
    board.Remove(stray)
    track(pcbnew.B_Cu, line, (22, 11.74), (24.3, 11.74))
    assert any("front without vias" in v for v in corner_violations(board, "AE1", "L1", geometry))


def test_antenna_rule_loss_is_not_treated_as_measured_clearance(rf_board):
    _, board, antenna, geometry, *_ = rf_board
    zone = next(z for z in antenna.Zones() if z.GetZoneName() == geometry["rule_area_name"])
    zone.SetDoNotAllowVias(False)
    assert any("RF rule area" in v for v in corner_violations(board, "AE1", "L1", geometry))
