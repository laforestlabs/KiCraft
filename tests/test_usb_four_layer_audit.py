"""Exercise the promoted four-layer proof with real stack solver and saved KiCad fills."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

pcbnew = pytest.importorskip("pcbnew")

from kicraft.autoplacer.hardware.usb_contract import _paired_geometry, audit_usb_routing
from kicraft.autoplacer.kicad_routing_tools import calculate_usb_review_geometry
from kicraft.design.synthesis.kicad_pro import DEFAULT_NETCLASS, DEFAULT_RULES
from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE, stamp_usb_four_layer_stack


def _point(x, y):
    return pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))


def _ring(x0, y0, x1, y1):
    ring = pcbnew.SHAPE_LINE_CHAIN()
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ring.Append(_point(x, y))
    ring.SetClosed(True)
    return ring


def _pad(board, ref, pin, xy, net, *, drill=0, plated=True):
    fp = board.FindFootprintByReference(ref)
    if fp is None:
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(ref)
        fp.SetLayer(pcbnew.F_Cu)
        board.Add(fp)
    pad = pcbnew.PAD(fp)
    pad.SetPosition(_point(*xy))
    pad.SetNumber(str(pin))
    pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
    if drill:
        pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH if plated else pcbnew.PAD_ATTRIB_NPTH)
        pad.SetLayerSet(pcbnew.PAD.PTHMask())
        pad.SetSize(_point(1.2 if plated else drill, 1.2 if plated else drill))
        pad.SetDrillSize(_point(drill, drill))
    else:
        pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
        pad.SetLayerSet(pcbnew.PAD.SMDMask())
        pad.SetSize(_point(0.18, 0.18))
    if net:
        pad.SetNet(board.GetNetInfo().GetNetItem(net))
    fp.Add(pad)
    return pad


def _track(board, net, a, b, width, layer=pcbnew.F_Cu):
    track = pcbnew.PCB_TRACK(board)
    track.SetStart(_point(*a))
    track.SetEnd(_point(*b))
    track.SetWidth(pcbnew.FromMM(width))
    track.SetLayer(layer)
    track.SetNet(board.GetNetInfo().GetNetItem(net))
    board.Add(track)
    return track


def _via(board, net, xy):
    via = pcbnew.PCB_VIA(board)
    via.SetViaType(pcbnew.VIATYPE_THROUGH)
    via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
    via.SetPosition(_point(*xy))
    via.SetWidth(pcbnew.FromMM(0.60))
    via.SetDrill(pcbnew.FromMM(0.30))
    via.SetNet(board.GetNetInfo().GetNetItem(net))
    board.Add(via)
    return via


def _zone(board, layer, bounds, *, net="GND", hole=None):
    zone = pcbnew.ZONE(board)
    zone.SetNet(board.GetNetInfo().GetNetItem(net))
    zone.SetLayer(layer)
    zone.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
    zone.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_NEVER)
    zone.SetMinThickness(pcbnew.FromMM(0.10))
    zone.Outline().AddOutline(_ring(*bounds))
    if hole:
        zone.Outline().AddHole(_ring(*hole))
    board.Add(zone)
    return zone


def _save(board, path):
    assert board.Save(str(path))
    return pcbnew.LoadBoard(str(path))


def test_pair_coverage_checks_physical_adjacency_not_saved_track_order():
    width = pcbnew.FromMM(0.225)
    approval = {"geometry_by_layer": {"F.Cu": {"width_mm": 0.225, "gap_mm": 0.250}}}

    def trace(a, b):
        return (tuple(_point(*a)), tuple(_point(*b)), pcbnew.F_Cu, width)

    def member(y, side):
        # The two tails are separate on the board but consecutive in file order.
        return [trace((9.5, y + side), (10, y)),
                trace((15, y), (15.5, y + side)),
                trace((10, y), (15, y))]

    positive, negative = member(10, -0.2), member(10.475, 0.2)
    spans, _ = _paired_geometry(positive, negative, None, approval)
    assert {m["length_mm"] for m in spans} == {5}
    positive.insert(1, trace((9, 9.7), (9.5, 9.8)))
    with pytest.raises(ValueError, match="unpaired span exceeds"):
        _paired_geometry(positive, negative, None, approval)


@pytest.fixture
def native_usb(tmp_path):
    root = Path(os.environ.get("KICRAFT_KICAD_ROUTING_TOOLS_PATH", "."))
    python = Path(os.environ.get("KICRAFT_KICAD_ROUTING_TOOLS_PYTHON", "."))
    if not python.is_file() or not (root / "py_router" / "impedance.py").is_file():
        pytest.skip("requires the pinned KiCadRoutingTools USB runtime")

    def create(*, reference=pcbnew.In1_Cu, split=False, cap_void=False, anchor="pad",
               nearby_front=False, bounded=True, bent=False, local=None):
        path = tmp_path / "native_usb.kicad_pcb"
        path.with_suffix(".kicad_pro").write_text(json.dumps({
            "board": {"design_settings": {"rules": dict(DEFAULT_RULES)}},
            "net_settings": {"classes": [dict(DEFAULT_NETCLASS)]},
        }))
        path.with_suffix(".kicad_dru").write_text("(version 1)\n")
        board = pcbnew.NewBoard(str(path))
        board.SetCopperLayerCount(4)
        refs = ("J1", "U2", "R1", "U1")
        nets = [f"USB_{index}_{suffix}" for index in range(3) for suffix in ("DP", "DM")]
        for net in (*nets, "GND", "OTHER"):
            board.Add(pcbnew.NETINFO_ITEM(board, net))
        corners = [(0, 0), (24, 0), (24, 8), (0, 8)]
        for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
            edge = pcbnew.PCB_SHAPE(board)
            edge.SetShape(pcbnew.SHAPE_T_SEGMENT)
            edge.SetStart(_point(*a))
            edge.SetEnd(_point(*b))
            edge.SetLayer(pcbnew.Edge_Cuts)
            board.Add(edge)
        contract = {"id": "usb", "reference_net": "GND", "impedance_ohm": 90,
                    "impedance_tolerance": 0.1, "max_skew_mm": 0.5,
                    "max_layer_transitions": 0, "segments": []}
        positions = []
        starts, ends = (2.3, 9, 15), (2.3 + local if local is not None else 7, 13, 20)
        for index, (first, last) in enumerate(zip(starts, ends, strict=True)):
            segment = {"id": "connector_esd" if index == 0 and local is not None else f"section-{index}"}
            contract["segments"].append(segment)
            for offset, polarity in enumerate(("positive", "negative")):
                net = nets[2 * index + offset]
                segment[f"{polarity}_net"] = net
                for side, ref, pin, x in (("from", refs[index], 3 + offset, first),
                                          ("to", refs[index+1], 1 + offset, last)):
                    segment[f"{polarity}_{side}"] = [{"ref": ref, "pin": str(pin)}]
                    positions.append((ref, pin, x, offset, net))
                    if not index and side == "from" and bounded:
                        segment[f"{polarity}_{side}"].append({"ref": ref, "pin": str(pin + 2)})
                        positions.append((ref, pin + 2, 2.0, offset, net))
        for ref, pin, x, offset, net in positions:
            _pad(board, ref, pin, (x, 3 + offset * 0.35), net)
        _pad(board, "TP1", 1, (5, 4.3) if nearby_front else (22, 1), "OTHER")
        if anchor in ("pad", "offset_pad"):
            pad = _pad(board, "J2", 1, (22, 6), "GND", drill=0.6)
            if anchor == "offset_pad":
                pad.SetOffset(_point(1.0, 0))
        else:
            _via(board, "GND", (22, 6))
            _pad(board, "J2", 1, (22 if anchor == "drill_only" else 21, 6), "GND")
            if anchor == "connected_via":
                _track(board, "GND", (21, 6), (22, 6), 0.25)
        assert board.Save(str(path))
        stamp_usb_four_layer_stack(path)
        config = {"usb_geometry_mode": "engineering_review",
                  "kicad_routing_tools_path": str(root),
                  "kicad_routing_tools_python": str(python),
                  "usb_stack_profile": USB_FOUR_LAYER_PROFILE,
                  "usb_review_allow_bounded_launches": bounded,
                  "usb_routing_contracts": [contract]}
        planned = calculate_usb_review_geometry(path, config, contract, nets)
        dimensions = planned["geometry_by_layer"]["F.Cu"]
        width, gap = dimensions["width_mm"], dimensions["gap_mm"]
        assert 81 <= dimensions["estimated_ohm"] <= 99
        pitch = width + gap
        board = pcbnew.LoadBoard(str(path))
        for ref, pin, x, offset, net in positions:
            pad = next(p for p in board.FindFootprintByReference(ref).Pads() if p.GetNumber() == str(pin))
            bend_offset = 1 if bent and ref == "U2" and pin < 3 else 0
            extra_pitch = 0.05 if local is not None and net in nets[:2] else 0
            pad.SetPosition(_point(x, 3 + offset * (pitch + extra_pitch) + bend_offset))
        for index, (first, last) in enumerate(zip(starts, ends, strict=True)):
            for offset in range(2):
                is_local = not index and local is not None
                net = nets[2 * index + offset]
                y = 3 + offset * (pitch + (0.05 if is_local else 0))
                if not index and bent:
                    miter = offset * pitch * (1 - math.sqrt(2))
                    route = [(first, y), (5 + miter, y), (6 + miter, y + 1), (last, y + 1)]
                    for a, b in zip(route, route[1:]):
                        _track(board, net, a, b, width)
                else:
                    local_width = planned["launch_policy"]["width_mm"] if is_local else width
                    _track(board, net, (first, y), (last, y), local_width)
                if not index and bounded:
                    _track(board, net, (2, y), (first, y), planned["launch_policy"]["width_mm"])
        _zone(board, pcbnew.In2_Cu, (0.25, 0.25, 23.75, 7.75))
        if reference is not None:
            if split:
                _zone(board, reference, (0.25, 0.25, 7.8, 7.75))
                _zone(board, reference, (8.2, 0.25, 23.75, 7.75))
            else:
                _zone(board, reference, (0.25, 0.25, 23.75, 7.75),
                      hole=(1.70, 2.95, 1.83, 3.10) if cap_void else None)
        if nearby_front:
            zone = _zone(board, pcbnew.F_Cu, (2, 3.60, 6, 4.6), net="OTHER")
            zone.SetLocalClearance(pcbnew.FromMM(gap))
        board.BuildConnectivity()
        assert pcbnew.ZONE_FILLER(board).Fill(board.Zones())
        return _save(board, path), path, contract, config

    return create


def test_two_layer_stamped_ends_need_a_real_coupled_middle(tmp_path, native_usb):
    from kicraft.autoplacer.kicad_routing_tools import route_with_kicad_routing_tools
    from kicraft.build_slots import build_slot
    from kicraft.pcb_layers import set_two_ounce_outer_stackup

    source, output = (tmp_path / name for name in ("parent.kicad_pcb", "routed.kicad_pcb"))
    board = pcbnew.NewBoard(str(source))
    board.SetCopperLayerCount(2)
    corners = [(0, 0), (30, 0), (30, 40), (0, 40)]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        edge = pcbnew.PCB_SHAPE(board)
        edge.SetShape(pcbnew.SHAPE_T_SEGMENT)
        edge.SetStart(_point(*a))
        edge.SetEnd(_point(*b))
        edge.SetLayer(pcbnew.Edge_Cuts)
        board.Add(edge)
    board.Add(pcbnew.NETINFO_ITEM(board, "GND"))
    _pad(board, "J2", 1, (4, 5), "GND", drill=.6)
    _pad(board, "D1", 5, (15, 32), "GND")
    segments = [{"id": name} for name in ("connector_esd", "connector_mcu_series", "series_mcu")]
    for sign, polarity, suffix, ref in ((1, "positive", "DP", "R1"), (-1, "negative", "DM", "R2")):
        x = 15 + sign * .95
        pins = [("J1", 1 if sign == 1 else 2, 36), ("D1", 3 if sign == 1 else 1, 34),
                ("D1", 4 if sign == 1 else 6, 32), (ref, 2, 8), (ref, 1, 6),
                ("U1", 1 if sign == 1 else 2, 4)]
        for index, segment in enumerate(segments):
            net = f"USB_{index}_{suffix}"
            board.Add(pcbnew.NETINFO_ITEM(board, net))
            segment[f"{polarity}_net"] = net
            first, last = pins[2*index:2*index+2]
            for side, (part, pin, y) in (("from", first), ("to", last)):
                segment[f"{polarity}_{side}"] = [{"ref": part, "pin": str(pin)}]
                _pad(board, part, pin, (x, y), net)
            if index != 1:
                _track(board, net, (x, first[2]), (x, last[2]), .17)
        resistor = board.FindFootprintByReference(ref)
        resistor.SetFPID(pcbnew.LIB_ID("fixture", "R_0603_1608Metric"))
        resistor.SetValue("22R")
        resistor.SetOrientationDegrees(-90)
        for pad in resistor.Pads():
            pad.SetPosition(_point(x, 8 if pad.GetNumber() == "2" else 6))
    board.FindFootprintByReference("D1").SetValue("USBLC6-2SC6")
    assert board.Save(str(source))
    set_two_ounce_outer_stackup(source)
    source.with_suffix(".kicad_pro").write_text(json.dumps({
        "board": {"design_settings": {"rules": dict(DEFAULT_RULES, min_track_width=.17, min_clearance=.17)}},
        "net_settings": {"classes": [dict(DEFAULT_NETCLASS, clearance=.17)]},
    }))
    contracts = [{"id": "port", "segments": segments, "reference_net": "GND", "max_skew_mm": .5}]
    config = dict(usb_geometry_mode="engineering_review", usb_review_allow_bounded_launches=True,
                  usb_routing_contracts=contracts, kicad_routing_tools_path="", kicad_routing_tools_python="")
    with build_slot():
        stats = route_with_kicad_routing_tools(str(source), str(output), config)
    first, middle, last = stats["usb_routing_receipts"]
    for local in (first, last):
        assert set(local["stamped_local_copper"]["local_links"]) == {"positive", "negative"}
    assert middle["native_coupled_launches"]["paired_spans"]
    assert stats["passes"][0]["json_summaries"][0]["pair_reports"][0]["outcome"] == "coupled"
    board = pcbnew.LoadBoard(str(output))
    _zone(board, pcbnew.B_Cu, (1, 1, 29, 39))
    board.BuildConnectivity()
    assert pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    receipt = audit_usb_routing(_save(board, output), contracts, config)
    assert receipt["geometry_ok"], receipt["geometry_errors"]
    assert not receipt["fabrication_approved"] and not receipt["ok"]
    board.Remove(next(t for t in board.GetTracks() if t.GetNetname() == "USB_1_DM"))
    assert not audit_usb_routing(board, contracts, config)["geometry_ok"]


@pytest.mark.parametrize("anchor,bounded,bent,kind", [
    ("pad", True, True, "plated_pad"),
    ("connected_via", False, False, "plated_through_via"),
])
def test_saved_native_four_layer_reference_passes_only_review(native_usb, anchor, bounded, bent, kind):
    board, _, contract, config = native_usb(anchor=anchor, bounded=bounded, bent=bent)
    receipt = audit_usb_routing(board, [contract], config)
    assert receipt["geometry_ok"], receipt["geometry_errors"]
    assert not receipt["fabrication_approved"] and not receipt["ok"]
    row, = receipt["contracts"]
    evidence = row["reference"]
    assert evidence["signal_layer"] == "F.Cu" and evidence["reference_layer"] == "In1.Cu"
    assert evidence["anchor"]["kind"] == kind
    assert evidence["anchor"]["pad"] == {"ref": "J2", "pin": "1"}
    assert evidence["anchor"]["overlap_mm2"] > 0
    assert evidence["main_track_count"] == (10 if bent else 6)
    assert evidence["launch_track_count"] == (2 if bounded else 0)
    assert len(row["segments"]) == 3
    assert row["skew_mm"] == pytest.approx(0)
    if bounded:
        assert len(row["orientation_lengths_mm"]) == 2
        assert {span["kind"] for span in row["segments"][0]["uncontrolled_spans"]} == {"contact_join"}


@pytest.mark.parametrize("case,expected", [
    ({"reference": None}, "missing filled In1.Cu"),
    ({"reference": pcbnew.B_Cu}, "missing filled In1.Cu"),
    ({"split": True}, "do not share one continuous filled In1.Cu island"),
    ({"cap_void": True}, "gap, void, hole"),
    ({"anchor": "unbonded_via"}, "positive-area plated GND anchor"),
    ({"anchor": "drill_only"}, "positive-area plated GND anchor"),
    ({"anchor": "offset_pad"}, "positive-area plated GND anchor"),
    ({"nearby_front": True}, "F.Cu pour within 0.350 mm"),
])
def test_four_layer_fill_has_to_be_physical_and_continuous(native_usb, case, expected):
    board, _, contract, config = native_usb(**case)
    receipt = audit_usb_routing(board, [contract], config)
    assert not receipt["geometry_ok"] and not receipt["fabrication_approved"]
    assert any(expected in error for error in receipt["geometry_errors"]), receipt["geometry_errors"]


@pytest.mark.parametrize("change,expected", [
    ("via", "every USB-net via"),
    ("back", "must stay on F.Cu"),
    ("inner", "prohibits inner-layer traces and arcs"),
    ("polarity", "wrong polarity"),
    ("stale", "gap, void, hole"),
    ("unfilled", "missing filled In1.Cu"),
    ("approval", "fabrication approval conflicts"),
    ("stack", "incompatible"),
])
def test_four_layer_audit_rejects_saved_board_mutations(native_usb, change, expected):
    board, path, contract, config = native_usb()
    old = path.read_bytes()
    if change == "via":
        _via(board, "USB_0_DP", (4, 6))  # Not on any terminal path.
    elif change == "back":
        _track(board, "USB_0_DP", (4, 3), (4, 5), 0.2, pcbnew.B_Cu)
    elif change == "inner":
        _track(board, "OTHER", (4, 5), (4, 6), 0.2, pcbnew.In2_Cu)
    elif change == "polarity":
        pad = next(p for p in board.FindFootprintByReference("J1").Pads() if p.GetNumber() == "3")
        pad.SetNet(board.GetNetInfo().GetNetItem("USB_0_DM"))
    elif change == "stale":
        _pad(board, "H1", 1, (5, 3.2), None, drill=0.2, plated=False)
    elif change == "unfilled":
        next(zone for zone in board.Zones() if zone.IsOnLayer(pcbnew.In1_Cu)).UnFill()
    elif change == "approval":
        config["usb_impedance_fabrication_approval"] = {"source": "asserted"}
    if change == "stack":
        path.write_bytes(old.replace(b'(material "3313")', b'(material "7628")', 1))
        board = pcbnew.LoadBoard(str(path))
    elif change != "approval":
        board = _save(board, path)  # Deliberately no refill after mutation.
    receipt = audit_usb_routing(board, [contract], config)
    assert not receipt["geometry_ok"] and not receipt["fabrication_approved"]
    assert any(expected in error for error in receipt["geometry_errors"]), receipt["geometry_errors"]
    if change != "approval":
        assert hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(old).digest()


@pytest.mark.parametrize("mode,expected", [
    ("valid", None),
    ("overlength", "bounded local link exceeds twice the launch length"),
    ("unowned", "outside the bounded local link and alias joins"),
    ("wrong_owner", "bounded contiguous declared-pad launch"),
])
def test_saved_four_layer_bounded_local_connector(native_usb, mode, expected):
    board, path, contract, config = native_usb(local=2.0 if mode == "overlength" else 1.1)
    if mode == "unowned":
        track = next(item for item in board.GetTracks()
                     if item.GetNetname() == "USB_0_DP" and item.GetLength() > pcbnew.FromMM(1))
        _track(board, "USB_0_DP", (2.3, 3), (2.3, 2.8), pcbnew.ToMM(track.GetWidth()))
        board = _save(board, path)
    elif mode == "wrong_owner":
        contract["segments"][0]["id"] = "esd_series"
    receipt = audit_usb_routing(board, [contract], config)
    assert not receipt["fabrication_approved"]
    if expected is not None:
        assert not receipt["geometry_ok"]
        assert any(expected in error for error in receipt["geometry_errors"]), receipt["geometry_errors"]
    else:
        assert receipt["geometry_ok"], receipt["geometry_errors"]
        local, main, _ = receipt["contracts"][0]["segments"]
        assert not local["paired_spans"] and main["paired_spans"]
        assert {span["kind"] for span in local["uncontrolled_spans"]} == {"contact_join", "local_link"}
        for polarity in ("positive", "negative"):
            assert local["local_links"][polarity]["length_mm"] == pytest.approx(1.1)
            assert not local["local_links"][polarity]["impedance_qualified"]


def test_promoted_board_receipt_binds_current_bytes(native_usb):
    from kicraft.design.cli_app import _verify_usb_routes

    board, path, _, config = native_usb()
    # The delivered compiler sidecar has contracts, not the host's pinned
    # runtime paths; both independent audits must resolve the runtime defaults.
    del config["kicad_routing_tools_path"], config["kicad_routing_tools_python"]
    original = path.read_bytes()
    receipt = _verify_usb_routes(path, config)
    assert receipt["geometry_ok"], receipt["errors"]
    assert receipt["board_sha256"] == hashlib.sha256(original).hexdigest()
    assert path.read_bytes() == original
    _via(board, "USB_1_DM", (10, 6))
    _save(board, path)
    receipt = _verify_usb_routes(path, config)
    assert not receipt["geometry_ok"] and not receipt["fabrication_approved"]
    assert receipt["board_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["board_sha256"] != hashlib.sha256(original).hexdigest()
