"""Native pad escapes for the reviewed USBLC6 / ESP32-S3-MINI USB chain.

These shapes are footprint-local, not board templates. Only the supported
terminal arrangement is eligible; the route and native audit still decide
whether its particular copper and reference geometry are valid.
"""
from __future__ import annotations

import math
from itertools import product

import pcbnew

from .local_contract import _position
from .usb_contract import (
    _bounded_review_segment, _certify_stamped_local_usb, _component_boundary_length,
    _orientation_lengths, _overlap, _segment_path, _shape_polygon,
)

_POLARITIES = ("positive", "negative")
_MM = pcbnew.FromMM


def _pad(board, endpoint):
    footprint = board.FindFootprintByReference(endpoint["ref"])
    if footprint is None:
        raise ValueError(f"USB footprint is absent: {endpoint['ref']}")
    rows = [pad for pad in footprint.Pads() if pad.GetNumber() == str(endpoint["pin"])]
    if len(rows) != 1:
        raise ValueError(f"USB pad is ambiguous: {endpoint}")
    return rows[0]


def _single(board, segment, polarity, side):
    endpoints = segment[f"{polarity}_{side}"]
    if len(endpoints) != 1:
        raise ValueError("stock main launch requires one native pad per end")
    pad = _pad(board, endpoints[0])
    if pad.GetNetname() != segment[f"{polarity}_net"]:
        raise ValueError(f"USB native pad net differs from declared terminal: {endpoints[0]}")
    return pad


def _track(board, name, a, b, width):
    if a == b:
        raise ValueError("zero-length USB launch copper")
    item = pcbnew.PCB_TRACK(board)
    item.SetStart(pcbnew.VECTOR2I(*a))
    item.SetEnd(pcbnew.VECTOR2I(*b))
    item.SetWidth(width)
    item.SetLayer(pcbnew.F_Cu)
    item.SetNet(board.FindNet(name))
    board.Add(item)


def _delta(a, b):
    return b[0] - a[0], b[1] - a[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _heading(a, b):
    x, y = _delta(a, b)
    if x and y and abs(abs(x) - abs(y)) > 2:
        return None
    return (x > 0) - (x < 0), (y > 0) - (y < 0)


def _profile(geometry):
    main = geometry["geometry_by_layer"]["F.Cu"]
    width = _MM(main["width_mm"])
    pitch = width + _MM(main["gap_mm"])
    grid = _MM(geometry["route_grid_mm"])
    narrow = _MM(geometry["launch_policy"]["width_mm"])
    if (width, pitch, narrow, grid) != (_MM(.225), _MM(.475), _MM(.127), _MM(.025)):
        return None
    return width, pitch, narrow, grid

def _stamp_main_launches(board, segment, geometry):
    """Stamp the supported stock pad escapes; return false for other layouts."""
    profile = _profile(geometry)
    if segment["id"] != "connector_mcu_series" or profile is None:
        return False
    width, pitch, narrow, grid = profile
    ends = {side: [_single(board, segment, pol, side) for pol in _POLARITIES]
            for side in ("from", "to")}
    clamp = ends["from"][0].GetParentFootprint()
    resistors = [pad.GetParentFootprint() for pad in ends["to"]]
    if (clamp.GetValue() != "USBLC6-2SC6"
            or str(clamp.GetFPID().GetLibItemName()) != "SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL"
            or [p.GetNumber() for p in ends["from"]] != ["4", "6"]
            or ends["from"][1].GetParentFootprint().GetReference() != clamp.GetReference()
            or any(p.GetNumber() != "2" for p in ends["to"])
            or any(fp.GetValue() != "22R" or str(fp.GetFPID().GetLibItemName()) != "R_0603_1608Metric"
                   for fp in resistors)):
        return False
    pad_positions = {side: [_position(pad.GetPosition()) for pad in pads]
                     for side, pads in ends.items()}
    if (any(abs(positive[1] - negative[1]) > 2 or
            abs(positive[0] - negative[0] - _MM(separation)) > 2
            for (positive, negative), separation in zip(pad_positions.values(), (1.900, 1.575), strict=True))
            or not math.isclose(clamp.GetOrientationDegrees(), 0, abs_tol=1e-6)
            or any(not math.isclose(fp.GetOrientationDegrees(), -90, abs_tol=1e-6) for fp in resistors)):
        return False
    nets = [segment[f"{pol}_net"] for pol in _POLARITIES]
    if any(item.GetNetname() in nets for item in board.GetTracks()):
        raise ValueError("stock USB main launch cannot replace existing main-pair copper")
    for side, forward, length, inward, rail in (
        ("from", -1, .875, .125, 4.0), ("to", 1, .850, .120, 1.5),
    ):
        p, n = pad_positions[side]
        x0 = round((p[0] + n[0] - pitch) / (2 * grid)) * grid
        y0 = round(((p[1] + n[1]) / 2 + forward * _MM(length + .6)) / grid) * grid
        for net, pad, dx, x in ((nets[0], p, -1, x0 + pitch), (nets[1], n, 1, x0)):
            neck = (pad[0] + dx * _MM(inward), pad[1] + forward * _MM(length))
            _track(board, net, pad, neck, narrow)
            _track(board, net, neck, (x, y0), width)
            _track(board, net, (x, y0), (x, y0 + forward * _MM(rail)), width)
    return True


def _near(a, b):
    return all(abs(x - y) <= 2 for x, y in zip(a, b, strict=True))


def _matched_edges(board, net, points):
    items = [item for item in board.GetTracks() if item.GetNetname() == net
             and item.GetClass() == "PCB_TRACK" and item.GetLayer() == pcbnew.F_Cu]
    found = []
    for a, b in zip(points, points[1:]):
        matches = []
        for item in items:
            start, end = _position(item.GetStart()), _position(item.GetEnd())
            if (_near(a, start) and _near(b, end)) or (_near(a, end) and _near(b, start)):
                matches.append(item)
        if len(matches) != 1:
            return None
        found.append(matches[0])
    return found


def _stage_two_layer(board, segments, geometry):
    """Escape the USBLC6 centre VBUS pad before starting a full-width pair."""
    contact, main, series = segments
    profile = geometry["geometry_by_layer"]["F.Cu"]
    if (profile["width_mm"], profile["gap_mm"], geometry["launch_policy"]["width_mm"]) != (1.02, .18, .17):
        return None
    ends = {side: [_single(board, main, p, side) for p in _POLARITIES] for side in ("from", "to")}
    clamp = ends["from"][0].GetParentFootprint()
    if (clamp.GetValue() != "USBLC6-2SC6" or clamp.GetOrientationDegrees() != 0
            or [p.GetNumber() for p in ends["from"]] != ["4", "6"]
            or ends["from"][1].GetParentFootprint().GetReference() != clamp.GetReference()
            or any(p.GetNumber() != "2" or p.GetParentFootprint().GetValue() != "22R"
                   or p.GetParentFootprint().GetOrientationDegrees() != -90 for p in ends["to"])
            or any(p.GetParentFootprint().GetLayer() != pcbnew.F_Cu for pads in ends.values() for p in pads)):
        return None
    nets = [main[f"{pol}_net"] for pol in _POLARITIES]
    if any(t.GetNetname() in nets for t in board.GetTracks()):
        raise ValueError("cannot replace existing main-pair copper")
    grid, pitch = _MM(.1), _MM(1.2)
    for side, direction in (("from", -1), ("to", 1)):
        p, n = [_position(pad.GetPosition()) for pad in ends[side]]
        if abs(p[1] - n[1]) > 2 or not pitch <= p[0] - n[0] <= 2 * pitch:
            return None
        x = round((p[0] + n[0]) / (2 * grid)) * grid
        y = round((p[1] + direction * _MM(1.5)) / grid) * grid
        for net, pad, sign in zip(nets, (p, n), (1, -1), strict=True):
            joint = (x + sign * (pitch // 2), y)
            _track(board, net, pad, joint, _MM(.17))
            _track(board, net, joint, (joint[0], y + direction * pitch), _MM(1.02))
    if any(_certify_stamped_local_usb(board, s, geometry) is None for s in (contact, series)):
        return None
    return {"grid_mm": pcbnew.ToMM(grid), "pitch_mm": pcbnew.ToMM(pitch)}


def _stage_stock_parent(board, contract, geometry, zone_name):
    """Build a private, independently certified stock parent routing input."""
    segments = contract["segments"]
    if [segment["id"] for segment in segments] != ["connector_esd", "connector_mcu_series", "series_mcu"]:
        return None
    if board.GetCopperLayerCount() == 2:
        return _stage_two_layer(board, segments, geometry)
    if _profile(geometry) is None:
        return None
    contact, main, series = segments
    if ([str(p["pin"]) for p in contact["positive_from"]] != ["A6", "B6"]
            or [str(p["pin"]) for p in contact["negative_from"]] != ["A7", "B7"]):
        return None
    connector = _pad(board, contact["positive_from"][0]).GetParentFootprint()
    clamp = _single(board, main, "positive", "from").GetParentFootprint()
    mcu = _single(board, series, "positive", "to").GetParentFootprint()
    if (connector.GetValue() != "TYPE-C-31-M-12"
            or str(connector.GetFPID().GetLibItemName()) != "USB-C_SMD-TYPE-C-31-M-12_1"
            or mcu.GetValue() != "ESP32-S3-MINI-1-N8"
            or any(fp.GetOrientationDegrees() or fp.GetLayer() != pcbnew.F_Cu
                   for fp in (connector, clamp, mcu))):
        return None
    cx, cy = _position(connector.GetPosition())
    ux, uy = _position(clamp.GetPosition())
    if not _near((cx, cy - _MM(5.370)), (ux, uy)):
        return None

    def location(x, y):
        return cx + _MM(x), cy + _MM(y)

    # The opposite contact order forces two different routes around the
    # connector lands. Only edit the measured stock leaf's alias branches.
    changes = []
    for pol, old, new in (
        ("positive", [(-.15, -3.195), (.025, -3.370001)],
         [(-.15, -3.195), (-.33, -3.195), (-.39, -3.255), (-.39, -3.39),
          (-.30, -3.402), (-.22, -3.38), (.025, -3.370001)]),
        ("negative", [(.25, -2.47), (.25, -1.845), (-.025, -1.57), (-.475, -1.57),
                      (-.675, -1.77), (-.675, -2.395), (-.75, -2.47)],
         [(.25, -2.47), (.07, -1.565), (-.59, -1.565), (-.75, -2.47)]),
    ):
        name = contact[f"{pol}_net"]
        old_edges = _matched_edges(board, name, [location(*xy) for xy in old])
        if old_edges is None or any(track.GetWidth() != _MM(.127) for track in old_edges):
            return None
        points = [location(*xy) for xy in new]
        # Keep the exact leaf joints, including the native one-unit rounding.
        for i, edge in ((0, old_edges[0]), (-1, old_edges[-1])):
            points[i] = min((_position(edge.GetStart()), _position(edge.GetEnd())),
                            key=lambda xy: math.dist(xy, points[i]))
        changes.append((name, old_edges, points))

    tracks = list(board.GetTracks())
    gnd, vbus = (_pad(board, {"ref": clamp.GetReference(), "pin": pin}) for pin in ("2", "5"))
    reference, rail = gnd.GetNetname(), vbus.GetNetname()
    if reference != contract["reference_net"] or not rail or rail == reference:
        return None
    rail_owners = {fp.GetReference() for fp in board.Footprints()
                   if any(pad.GetNetname() == rail for pad in fp.Pads())}
    if rail_owners != {connector.GetReference(), clamp.GetReference()}:
        return None
    # Release only the characterized crossbar and the connector/clamp rail.
    # Both are in the ordinary router's worklist and must pass native DRC
    # and connectivity after replacement. No other inherited net is released.
    blocker = _matched_edges(board, reference, [location(-1.375, -7.645),
                                                location(1.325, -7.645)])
    if not blocker or blocker[0].GetWidth() != _MM(.5):
        return None
    replaced = {}
    for item in tracks:
        replaced.setdefault(item.GetNetname(), []).append(item)
    vias = [item for item in tracks if isinstance(item, pcbnew.PCB_VIA) and item.GetNetname() != rail]
    if not _stamp_main_launches(board, main, geometry):
        return None
    board.Delete(blocker[0])
    for item in replaced.get(rail, ()):
        board.Delete(item)
    for name, old, points in changes:
        for item in old:
            board.Delete(item)
        for a, b in zip(points, points[1:]):
            _track(board, name, a, b, _MM(.127))
    for pol in _POLARITIES:
        name = series[f"{pol}_net"]
        for item in replaced.get(name, ()):
            if item.GetClass() != "PCB_TRACK" or item.GetLayer() != pcbnew.F_Cu:
                raise ValueError("stock USB local tuning cannot replace a via or arc")
            board.Delete(item)
        start = _position(_single(board, series, pol, "from").GetPosition())
        end = _position(_single(board, series, pol, "to").GetPosition())
        if pol == "positive":
            midpoint = (start[0] + _MM(.280), (start[1] + end[1]) // 2)
            _track(board, name, start, midpoint, _MM(.127))
            start = midpoint
        _track(board, name, start, end, _MM(.127))
    start = _position(gnd.GetPosition())
    end = (start[0] - _MM(.325), start[1] - _MM(.947393))
    _track(board, reference, start, end, _MM(.4))
    via = pcbnew.PCB_VIA(board)
    via.SetPosition(pcbnew.VECTOR2I(*end))
    via.SetViaType(pcbnew.VIATYPE_THROUGH)
    via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
    via.SetWidth(_MM(.6))
    via.SetDrill(_MM(.3))
    via.SetNet(gnd.GetNet())
    board.Add(via)
    for local in (contact, series):
        if _certify_stamped_local_usb(board, local, geometry) is None:
            raise ValueError(f"{local['id']}: replacement copper was not certified")
    # Allow the imposed front-only pair to see reference obstacles too.
    # The temporary zones forbid tracks, not planes or ordinary routing.
    pads = (pad for fp in board.Footprints() for pad in fp.Pads() if pad.HasHole())
    for items, margin in ((pads, .65), (vias, .55)):
        for item in items:
            shape = _shape_polygon(item, pcbnew.F_Cu, _MM(margin), outside=True)
            for index in range(shape.OutlineCount()):
                zone = pcbnew.ZONE(board)
                zone.SetIsRuleArea(True)
                zone.SetLayer(pcbnew.F_Cu)
                zone.SetZoneName(zone_name)
                zone.SetDoNotAllowTracks(True)
                zone.SetDoNotAllowVias(False)
                zone.SetDoNotAllowPads(False)
                zone.SetDoNotAllowFootprints(False)
                zone.SetDoNotAllowCopperPour(False)
                zone.AddPolygon(shape.Outline(index))
                board.Add(zone)
    return {"released_ground_crossbars": 1, "reroute_nets": sorted((reference, rail))}


def _finish_stock_parent(seed, board, contract, geometry, zone_name):
    contact, main, series = contract["segments"]
    if seed.GetCopperLayerCount() == 2:
        return _finish_two_layer(seed, board, main, geometry, contract)
    proof = _smooth_joins(seed, board, main, geometry, reference=contract["reference_net"])
    segments = (contact, main, series)
    cache = {}
    for segment in segments:
        for pol in _POLARITIES:
            _segment_path(board, segment, pol, cache)
    boundaries = [{pol: {"pad_center_distance_mm": _component_boundary_length(
        board, first[f"{pol}_to"], last[f"{pol}_from"])} for pol in _POLARITIES}
                  for first, last in zip(segments, segments[1:])]
    orientation_lengths = _orientation_lengths(board, segments, cache, boundaries)
    skew = max(abs(row["positive"] - row["negative"]) for row in orientation_lengths)
    if skew > min(.5, contract.get("max_skew_mm", .5)) + 1e-9:
        raise ValueError(f"stock USB orientation skew is {skew:.6f} mm")
    for zone in list(board.Zones()):
        if zone.GetIsRuleArea() and zone.GetZoneName() == zone_name:
            board.Delete(zone)
    return {**proof, "orientation_lengths_mm": orientation_lengths, "skew_mm": skew}


def _track_graph(board, net):
    adjacency, items = {}, {}
    for item in board.GetTracks():
        if item.GetNetname() != net:
            continue
        if item.GetClass() != "PCB_TRACK" or item.GetLayer() != pcbnew.F_Cu:
            raise ValueError("stock USB main must stay on the front layer without vias or arcs")
        a, b = _position(item.GetStart()), _position(item.GetEnd())
        edge = frozenset((a, b))
        if a == b or edge in items:
            raise ValueError("duplicate or empty main-pair track")
        items[edge] = item
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    return adjacency, items


def _walk(graph, start, previous=None, limit=8):
    points = [start]
    while len(points) < limit:
        nxt = [node for node in graph.get(points[-1], ()) if node != previous]
        if not nxt:
            break
        if len(nxt) != 1 or nxt[0] in points:
            raise ValueError("main-pair launch has an ambiguous native track path")
        previous = points[-1]
        points.append(nxt[0])
    return points


def _finish_two_layer(seed, board, main, geometry, contract):
    """Remove KRT setback jogs at the two starter tips, not on the routed trunk."""
    profile = geometry["geometry_by_layer"]["F.Cu"]
    width = _MM(profile["width_mm"])
    pitch = width + _MM(profile["gap_mm"])
    nets = [main[f"{pol}_net"] for pol in _POLARITIES]
    for side, direction in (("from", -1), ("to", 1)):
        paths = []
        for net, pol in zip(nets, _POLARITIES, strict=True):
            start = _position(_single(seed, main, pol, side).GetPosition())
            _, joint, tip = _walk(_track_graph(seed, net)[0], start)
            graph, items = _track_graph(board, net)
            points = _walk(graph, tip, previous=joint, limit=12)
            # KRT can double back at the end of its setback, necking the
            # preceding diagonal. Collapse only the collinear part of the jog.
            i = 0
            while i + 1 < len(points) and points[i+1][0] == tip[0]:
                i += 1
            if i and (points[i][1] - tip[1]) * direction > 0:
                if i > 1:
                    for edge in zip(points[:i], points[1:i+1]):
                        board.Delete(items[frozenset(edge)])
                    _track(board, net, tip, points[i], width)
                    if i + 1 < len(points):
                        items[frozenset(points[i:i+2])].SetWidth(width)
                    points = [tip]
            paths.append((net, points, items))
        # An angled setback may end at a laterally displaced parallel pair.
        # Replace the short fan with two exact 45-degree mitres. Only join
        # forward tangent runs, and only within the two-pitch escape region
        # plus the router's two-pitch setback.
        candidates = []
        for _, points, _ in paths:
            candidates.append([(i, a) for i, (a, b) in enumerate(zip(points, points[1:]))
                               if a[0] == b[0] and direction * (b[1] - a[1]) >= pitch
                               and math.dist(points[0], a) <= 4 * pitch])
        for (i, p), (j, n) in product(*candidates):
            if p[0] - n[0] != pitch or not i or not j:
                continue
            shift = p[0] - paths[0][1][0][0]
            if not shift or abs(shift) > 2 * pitch or n[0] - paths[1][1][0][0] != shift:
                continue
            centre = paths[0][1][0][1] + direction * (pitch // 2 - _MM(.1))
            inset = round(pitch * (math.sqrt(2) - 1) / 2)
            for (net, points, items), index, sign in zip(paths, (i, j), (1, -1), strict=True):
                a, b = points[0], points[index+1]
                corner = (a[0], centre - direction * sign * (1 if shift > 0 else -1) * inset)
                end = (b[0], corner[1] + direction * abs(shift))
                if direction * (corner[1] - a[1]) <= 0 or direction * (b[1] - end[1]) <= 0:
                    raise ValueError("USB starter lacks room for a paired turn")
                for edge in zip(points[:index+1], points[1:index+2]):
                    board.Delete(items[frozenset(edge)])
                for first, last in ((a, corner), (corner, end), (end, b)):
                    _track(board, net, first, last, width)
            break
    # Restore the nominal width only where the native copper can carry it.
    # Clearance against foreign pads/tracks and pair clearance are independent.
    others = [item for item in (*board.GetTracks(), *(pad for fp in board.GetFootprints() for pad in fp.Pads()))
              if item.IsOnLayer(pcbnew.F_Cu) and item.GetNetname() not in nets]
    for net in nets:
        _, tracks = _track_graph(board, net)
        for track in tracks.values():
            halo = _shape_polygon(track, pcbnew.F_Cu, _MM(.17), outside=True)
            for item in others:
                if halo.BBox().Intersects(item.GetBoundingBox()) and _overlap(
                        halo, _shape_polygon(item, pcbnew.F_Cu, outside=True)):
                    raise ValueError(f"{net}: main-pair escape conflicts with {item.GetNetname()}")
    cache = {}
    lengths = {pol: _segment_path(board, main, pol, cache)[0] for pol in _POLARITIES}
    paired, _, spans, joins, _ = _bounded_review_segment(board, main, cache, None, geometry)
    if not paired or abs(lengths["positive"] - lengths["negative"]) > min(.5, contract.get("max_skew_mm", .5)):
        raise ValueError("two-layer USB main lacks a matched full-width coupled corridor")
    return {"length_mm": lengths, "main_geometry": "coupled", "paired_spans": paired,
            "uncontrolled_spans": spans, "contact_join_bounds": joins}


def _corner_choices(seed, route, pad, pitch):
    chain = _walk(seed, pad)
    if len(chain) != 4 or not (lead := _heading(*chain[-2:])):
        raise ValueError("stock USB launch does not have one straight starter")
    tip = chain[-1]
    path = _walk(route, tip, previous=chain[-2], limit=24)
    choices = []
    length = 0.0
    for index, (a, b) in enumerate(zip(path, path[1:])):
        if length > _MM(6):
            break
        span = math.dist(a, b)
        length += span
        heading = _heading(a, b)
        determinant = _cross(lead, heading) if heading else 0
        if not determinant or span < pitch / 2:
            continue
        distance = _cross(_delta(tip, b), heading) / determinant
        corner = tuple(round(x + distance * d) for x, d in zip(tip, lead, strict=True))
        if (0 < distance <= _MM(6)
                and _dot(_delta(corner, b), heading) > 0 and _heading(corner, b) == heading):
            choices.append((index, heading, corner, path[:index + 2]))
    return choices


def _smooth_joins(seed, board, segment, geometry, *, reference=None):
    """Replace native join jogs by paired turns, then measure actual copper."""
    width, pitch, _, _ = _profile(geometry)
    nets = [segment[f"{pol}_net"] for pol in _POLARITIES]
    before = [_track_graph(seed, net) for net in nets]
    after = [_track_graph(board, net) for net in nets]
    plans = []
    for side in ("from", "to"):
        choices = [_corner_choices(before[i][0], after[i][0],
                                   _position(_single(seed, segment, pol, side).GetPosition()), pitch)
                   for i, pol in enumerate(_POLARITIES)]
        compatible = [(p, n) for p, n in product(*choices) if p[1] == n[1]
                      and abs(abs(_cross(p[1], _delta(p[3][-1], n[3][-1]))) /
                              math.hypot(*p[1]) - pitch) <= 1.5]
        if not compatible:
            raise ValueError("native router did not produce paired main continuations at both launches")
        a, b = min(compatible, key=lambda pair: (max(pair[0][0], pair[1][0]), pair[0][0] + pair[1][0]))
        plan = []
        orthogonal = all(abs(_dot(_heading(path[0], corner), heading)) == 0
                         for _, heading, corner, path in (a, b))
        for i, (_, out, corner, path) in enumerate((a, b)):
            edges = {frozenset(edge) for edge in zip(path, path[1:])}
            if (edges & before[i][1].keys() or
                    any(after[i][1][edge].GetWidth() != width for edge in edges)):
                raise ValueError("join correction would modify inherited or non-main copper")
            points = [path[0], corner, path[-1]]
            if orthogonal:
                lead = _heading(*points[:2])
                # Trim both supporting lines. The inside and outside cuts
                # differ so the two 45-degree tracks keep the exact pitch.
                other_corner = (b if i == 0 else a)[2]
                inside = _dot(_delta(corner, other_corner), out) < 0
                cut = _MM(.25) + (0 if inside else round(pitch * (2 - math.sqrt(2))))
                if min(math.dist(points[0], corner), math.dist(corner, points[-1])) > cut:
                    start = tuple(c - cut * d for c, d in zip(corner, lead, strict=True))
                    end = tuple(c + cut * d for c, d in zip(corner, out, strict=True))
                    points = [points[0], start, end, points[-1]]
            plan.append((i, edges, points))
        if len(plan[0][2]) != len(plan[1][2]):
            plan = [(i, edges, [points[0], chosen[2], points[-1]])
                    for (i, edges, points), chosen in zip(plan, (a, b), strict=True)]
        plans.extend(plan)
    claimed = [set(), set()]
    for i, edges, points in plans:
        if edges & claimed[i]:
            raise ValueError("main-pair joins overlap; no independent main corridor")
        claimed[i].update(edges)
        for edge in edges:
            board.Delete(after[i][1][edge])
        for a, b in zip(points, points[1:]):
            _track(board, nets[i], a, b, width)
    deflection = _deflect_drilled_pad(board, segment, geometry, reference) if reference else None
    cache = {}
    lengths = {pol: _segment_path(board, segment, pol, cache)[0] for pol in _POLARITIES}
    paired, _, spans, joins, _ = _bounded_review_segment(board, segment, cache, None, geometry)
    if not paired:
        raise ValueError("corrected launch contains no full-width coupled main corridor")
    return {"length_mm": lengths, "main_geometry": "coupled", "paired_spans": paired,
            "uncontrolled_spans": spans, "contact_join_bounds": joins,
            "drilled_pad_deflection": deflection}


def _deflect_drilled_pad(board, segment, geometry, reference):
    """Translate an exact paired bend clear of the alien header antipad."""
    wing = ((1, -1), (0, -1), (-1, -1), (0, -1), (1, -1))
    tail = ((1, 0), (1, -1))
    width, pitch, _, _ = _profile(geometry)
    gap = pitch - width
    # In1 allows a 0.127 mm ground clearance. Add two route grid cells
    # rather than relying on exact polygon tangency at the filled edge.
    guards = [(fp.GetReference(), pad.GetNumber(), _shape_polygon(
        pad, pcbnew.F_Cu, _MM(.177), outside=True))
              for fp in board.Footprints() for pad in fp.Pads()
              if pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH and pad.HasHole() and pad.GetNetname() != reference]
    choices = []
    for pol in _POLARITIES:
        name = segment[f"{pol}_net"]
        adjacency, items = _track_graph(board, name)
        start = _position(_single(board, segment, pol, "from").GetPosition())
        points = _walk(adjacency, start, limit=len(adjacency) + 1)
        heads = [_heading(a, b) for a, b in zip(points, points[1:])]
        candidates = []
        for begin in range(len(heads) - len(wing)):
            if tuple(heads[begin:begin + len(wing)]) != wing:
                continue
            for end in reversed(range(begin + len(wing) + 2, min(begin + 15, len(heads) - 1))):
                if tuple(heads[end:end + 2]) != tail:
                    continue
                path = points[begin:end + 3]
                edges = [items[frozenset((a, b))] for a, b in zip(path, path[1:])]
                if all(item.GetWidth() == width for item in edges):
                    candidates.append((name, path, edges, heads[begin:end + 2]))
        choices.append(candidates)
    for (name, path, edges, heads), (other, peer, other_edges, peer_heads) in product(*choices):
        if heads != peer_heads:
            continue
        if any(abs(abs(_cross(head, _delta(a, b))) / math.hypot(*head) - pitch) > 1.5
               for head, a, b in zip(heads, path, peer)):
            continue
        projections = [_shape_polygon(item, pcbnew.F_Cu, width + gap, outside=True)
                       for item in edges + other_edges]
        touched = [(ref, pin) for ref, pin, guard in guards if any(
            _overlap(projection, guard) for projection in projections)]
        if not touched:
            continue
        run, slope = _MM(.500), _MM(.225)
        rise = run - slope
        moved = []
        for net, old, objects in ((name, path, edges), (other, peer, other_edges)):
            a, b = old[1:3]
            x, y = old[-2]
            new = [old[0], (a[0] - slope, a[1] + slope), (b[0] - slope, b[1])]
            new.extend((x - run, y - rise) for x, y in old[3:-2])
            new.extend(((x + rise, y - rise), old[-1]))
            if [_heading(a, b) for a, b in zip(new, new[1:])] != heads:
                break
            moved.append((net, new, objects))
        if len(moved) != 2:
            continue
        for net, new, objects in moved:
            for item in objects:
                board.Delete(item)
            for a, b in zip(new, new[1:]):
                _track(board, net, a, b, width)
        return {"foreign_drilled_pads": touched, "lateral_mm": .500, "diagonal_offset_mm": .225}
    return None
