"""Native, layout-specific proof for the bounded bench power composition."""
from __future__ import annotations

import heapq
import math
from itertools import count

import pcbnew

from .local_contract import _copper_graph, _position, _shortest_qualified
from .usb_contract import _drilled_voids, _in1_islands, _overlap, _shape_polygon


def _strict_length(graph, sources, targets):
    """Exclude intermediate pads and all unproven neck-down copper."""
    serial = count()
    queue = [(0.0, next(serial), source) for source in sources]
    heapq.heapify(queue)
    targets = set(targets)
    seen = set()
    while queue:
        distance, _, node = heapq.heappop(queue)
        if node in seen:
            continue
        if node in targets:
            return distance
        seen.add(node)
        for other, span, width in graph.get(node, ()):
            if len(other) == 2 and other[0] == "pad" and other not in targets:
                continue
            if width >= 0.5 - 1e-6 or width == -2.0:
                heapq.heappush(queue, (distance + span, next(serial), other))
    return None


def audit_bench_power_copper(board, contract, refs):
    """Prove four short 0.50 mm links, the feed tree and the SIP land on In1."""
    result = {"ok": False, "local_links": [], "supply_paths": [], "errors": []}
    try:
        terminal, module, cap_in, cap_out, mcu, gpio, qwiic = (
            refs[key] for key in ("terminal", "module", "input_cap", "output_cap", "mcu", "gpio", "qwiic")
        )
        vin, ground, supply = (contract[key] for key in ("input_net", "reference_net", "supply_net"))
        tracks = list(board.GetTracks())
        front = [item for item in tracks if item.GetClass() == "PCB_TRACK" and item.GetLayer() == pcbnew.F_Cu]
        footprints = list(board.GetFootprints())
        pins = [(fp.GetReferenceAsString(), pad) for fp in footprints for pad in fp.Pads()]
        by_pin = {}
        for ref, pad in pins:
            by_pin.setdefault((ref, pad.GetNumber()), []).append(pad)

        def bound(key, net):
            contacts = by_pin.get(key, ())
            if len(contacts) != 1 or contacts[0].GetNetname() != net:
                raise ValueError(f"{key[0]}.{key[1]}: wrong or ambiguous delivered net; expected {net}")
            return contacts[0]

        graphs = {}
        for net, source, dest in (
            (vin, (module, "1"), (cap_in, "1")), (ground, (module, "2"), (cap_in, "2")),
            (supply, (module, "3"), (cap_out, "1")), (ground, (module, "2"), (cap_out, "2")),
        ):
            a, b = bound(source, net), bound(dest, net)
            if not (a.FlashLayer(pcbnew.F_Cu) and b.FlashLayer(pcbnew.F_Cu)):
                raise ValueError(f"{source}/{dest}: requires two actual F.Cu contacts")
            centers = pcbnew.ToMM(round(math.dist(_position(a.GetPosition()), _position(b.GetPosition()))))
            if net not in graphs:
                graphs[net] = _copper_graph(board, net, copper=front)
            graph, nodes, _ = graphs[net]
            length = _strict_length(graph, nodes.get(source, ()), nodes.get(dest, ()))
            row = {"net": net, "source": list(source), "target": list(dest), "pad_distance_mm": centers,
                   "track_length_mm": length, "minimum_width_mm": 0.50, "layer": "F.Cu"}
            result["local_links"].append(row)
            if centers > 4.5 or length is None or length > 6.0 + 1e-6:
                result["errors"].append(f"{source}/{dest}: requires ≤4.5 mm pad spacing and a ≤6 mm, ≥0.50 mm F.Cu via-free track")

        for net, source, dests in (
            (vin, (terminal, "1"), [(module, "1")]),
            (supply, (module, "3"), [(mcu, "3"), (gpio, "6"), (qwiic, "2")]),
        ):
            graph, nodes, pad_nodes = _copper_graph(board, net)
            bound(source, net)
            for dest in dests:
                bound(dest, net)
                length = _shortest_qualified(graph, nodes.get(source, ()), nodes.get(dest, ()), 0.50, pad_nodes)
                result["supply_paths"].append({"net": net, "source": list(source), "target": list(dest),
                                                "track_length_mm": length, "minimum_trunk_width_mm": 0.50})
                if length is None:
                    result["errors"].append(f"{source}/{dest}: no 0.50 mm supply path with only bounded terminal escapes")

        layer = board.GetLayerID("In1.Cu")
        zones = [*board.Zones(), *(zone for fp in footprints for zone in fp.Zones())]
        drills = _drilled_voids(tracks, pins)
        islands = _in1_islands(board, zones, layer, ground, drills)
        anchors = ((module, "2"), (terminal, "2"), (gpio, "5"))
        overlap = []
        for pin in anchors:
            pad = bound(pin, ground)
            if pad.GetAttribute() != pcbnew.PAD_ATTRIB_PTH or not pad.HasHole() or not pad.FlashLayer(layer):
                raise ValueError(f"{pin}: expected plated In1 contact")
            metal = _shape_polygon(pad, layer)
            metal.BooleanSubtract(drills)
            overlap.append([_overlap(island, metal) for _, _, island in islands])
        for index, areas in enumerate(zip(*overlap)):
            if all(areas):
                result["inner_return"] = {"layer": "In1.Cu", "zone": islands[index][0], "island": islands[index][1],
                                           "plated_pins": [list(pin) for pin in anchors],
                                           "overlap_mm2": [area / pcbnew.FromMM(1) ** 2 for area in areas]}
                break
        if "inner_return" not in result:
            result["errors"].append("SIP, input terminal and GPIO return need a common filled In1.Cu island with plated bonds")
        bound((mcu, "1"), ground)
        bound((qwiic, "1"), ground)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        result["errors"].append(f"bench power native evidence unavailable: {exc}")
    result["ok"] = not result["errors"]
    return result
