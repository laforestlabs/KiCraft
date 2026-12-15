"""Post-route solid copper for a reviewed high-side net partition.

Measurements are geometric, not ampacity, temperature, SOA or a load rating.
The caller supplies BOM-owned contacts and must still run native DRC with the
project's rules after this pass. No existing routes or footprints are moved.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
from math import cos, pi
from pathlib import Path
from tempfile import TemporaryDirectory

import pcbnew as pcb
import shapely
from shapely.geometry import LineString, Point, box
from shapely.ops import nearest_points

from kicraft.autoplacer.brain.signal_mesh import _native_region, _polygons
from kicraft.autoplacer.hardware.ground_reservations import _mesh, _mesh_centerline, _native_polygon

Contact = tuple[str, str]
_FRONT, _BACK = pcb.F_Cu, pcb.B_Cu
_PREFIX = "kicraft-highside:"
# Widths are geometric acceptance floors, not a current-sizing model. The
# 0.30 mm escape is limited to each individual land in the package fan-out.
_TRUNK = 2.5
# A direct 2 mm return avoids forcing the load current through the connector
# escape detours or crediting narrow secondary copper on the opposite face.
_RETURN_WIDTH = 2.0
_LAND = 0.30
_FRONT_FAN = 0.80
_VIA_DIA, _VIA_DRILL = 0.65, 0.30
_PITCH = 0.88
_CAPTURE_FRACTION = 0.98
_ERROR = 0.001


@dataclass(frozen=True)
class HighsideCopperSpec:
    """Complete power-contact partition from the independently verified BOM."""

    source: tuple[Contact, ...]
    drain: tuple[Contact, ...]
    supply_positive: Contact
    load_positive: Contact
    returns: tuple[Contact, ...]


def _iu(mm):
    return pcb.FromMM(mm)


def _point(item):
    pos = item.GetPosition()
    return Point(pos.x, pos.y)


def _shape(polys):
    return shapely.union_all([_native_polygon(polys, i) for i in range(polys.OutlineCount())])


def _copper(item, layer, *, inside=False):
    shape = pcb.SHAPE_POLY_SET()
    item.TransformShapeToPolygon(shape, layer, 0, _iu(_ERROR),
                                 pcb.ERROR_INSIDE if inside else pcb.ERROR_OUTSIDE)
    return _shape(shape)


def _pad_hole(pad):
    if not pad.HasDrilledHole():
        return None
    shape = pcb.SHAPE_POLY_SET()
    pad.TransformHoleToPolygon(shape, 0, _iu(_ERROR), pcb.ERROR_OUTSIDE)
    return _shape(shape)


def _via_hole(via):
    return _outset(_point(via), via.GetDrillValue() / 2)


def _outset(shape, radius):
    # Enclose the true disk instead of using Shapely's inscribed chords.
    return shape.buffer(radius / cos(pi / 64) + 2, quad_segs=16)


def _core(shape, width):
    return shape.buffer(-(_iu(width / 2 + _ERROR) / cos(pi / 64)), quad_segs=16)


def _paths(board, spec):
    contacts = {}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            contacts.setdefault((fp.GetReference(), pad.GetNumber()), []).append(pad)

    groups = (("source", spec.source, (spec.supply_positive,)),
              ("drain", spec.drain, (spec.load_positive,)),
              ("return", (), spec.returns))
    nets, used = set(), set()
    if not spec.source or not spec.drain or len(spec.returns) < 2:
        raise ValueError("high-side copper requires all source/drain lands and terminal returns")
    if len({ref for ref, _ in (*spec.source, *spec.drain)}) != 1:
        raise ValueError("high-side source and drain must be on the same MOSFET")
    if (len({ref for ref, _ in spec.returns}) != len(spec.returns)
            or not {spec.supply_positive[0], spec.load_positive[0]} <= {ref for ref, _ in spec.returns}
            or spec.supply_positive[0] == spec.load_positive[0]):
        raise ValueError("high-side return must cover distinct supply and load connectors")
    resolved = []
    for role, fet, terminals in groups:
        pads = []
        for contact in (*fet, *terminals):
            if contact in used or len(contacts.get(contact, ())) != 1:
                raise ValueError(f"missing, repeated or ambiguous high-side contact: {contact}")
            used.add(contact)
            pads.append(contacts[contact][0])
        net, *rest = [pad.GetNetCode() for pad in pads]
        if net <= 0 or net in nets or any(code != net for code in rest):
            raise ValueError(f"high-side {role} contacts do not form a distinct native net")
        nets.add(net)
        lands, terminals = pads[:len(fet)], pads[len(fet):]
        if any(p.GetAttribute() != pcb.PAD_ATTRIB_SMD or not p.IsOnLayer(_FRONT) for p in lands):
            raise ValueError(f"high-side {role} requires front SMD MOSFET lands")
        if any(p.GetAttribute() != pcb.PAD_ATTRIB_PTH or not p.HasDrilledHole()
               or not all(p.IsOnLayer(layer) for layer in (_FRONT, _BACK)) for p in terminals):
            raise ValueError(f"high-side {role} requires plated through-hole terminal lands")
        if lands:
            fet_pads = [p for p in lands[0].GetParentFootprint().Pads() if p.GetNetCode() == net]
            if sorted(p.GetNumber() for p in lands) != sorted(p.GetNumber() for p in fet_pads):
                raise ValueError(f"high-side {role} contract omits a MOSFET land")
        resolved.append((role, net, lands, terminals))
    return resolved


def _policy(board):
    settings = board.GetDesignSettings()
    clearance = max(_iu(0.16), settings.m_MinClearance) + _iu(0.025)
    return settings, clearance


class _Space:
    """Planner's best-effort envelope; the native fill and DRC are authoritative."""

    def __init__(self, board):
        settings, self.clearance = _policy(board)
        outline = pcb.SHAPE_POLY_SET()
        if not board.GetBoardPolygonOutlines(outline) or not outline.OutlineCount():
            raise ValueError("high-side copper needs a closed native board outline")
        self.surface = _shape(outline).buffer(-max(_iu(0.25), settings.m_CopperEdgeClearance + _iu(0.05)))
        self.items = {_FRONT: [], _BACK: []}
        self.zone_reservations = {_FRONT: [], _BACK: []}
        self.via_rule_areas = []
        pads = [p for fp in board.GetFootprints() for p in fp.Pads()]
        tracks = list(board.GetTracks())
        vias = [t for t in tracks if isinstance(t, pcb.PCB_VIA)]
        smd = [_copper(p, _FRONT) for p in pads if p.GetAttribute() == pcb.PAD_ATTRIB_SMD
               and p.IsOnLayer(_FRONT)]
        smd.extend(_copper(p, _BACK) for p in pads if p.GetAttribute() == pcb.PAD_ATTRIB_SMD
                   and p.IsOnLayer(_BACK))
        pad_holes = [(p.GetNetCode(), h) for p in pads if (h := _pad_hole(p)) is not None]
        holes = [h for _, h in pad_holes]
        holes.extend(_via_hole(v) for v in vias)
        self.via_block = shapely.union_all([
            _outset(shapely.union_all(smd), _iu(_VIA_DIA / 2 + 0.20)),
            _outset(shapely.union_all(holes),
                    _iu(_VIA_DRILL / 2 + 0.025) + max(_iu(0.25), settings.m_HoleToHoleMin)),
        ])
        drawings = [d for d in board.GetDrawings() if d.GetLayer() in self.items]
        for fp in board.GetFootprints():
            drawings.extend(d for d in fp.GraphicalItems() if d.GetLayer() in self.items)
        for layer in self.items:
            for item in (*pads, *tracks, *drawings):
                if item.IsOnLayer(layer):
                    net = getattr(item, "GetNetCode", lambda: 0)()
                    self.items[layer].append((net, _outset(_copper(item, layer), self.clearance)))
            self.items[layer].extend((net, _outset(
                hole, max(_iu(0.25), settings.m_HoleClearance) + _iu(0.025)))
                for net, hole in pad_holes)
            for zone in board.Zones():
                if zone.IsOnLayer(layer) and zone.GetIsRuleArea():
                    region = _shape(zone.Outline())
                    if zone.GetDoNotAllowCopperPour():
                        self.zone_reservations[layer].append((0, region))
                    if zone.GetDoNotAllowVias():
                        self.via_rule_areas.append(region)

    def free(self, net, layer):
        blocked = [shape for owner, shape in (*self.items[layer], *self.zone_reservations[layer])
                   if owner != net]
        return self.surface.difference(shapely.union_all(blocked))


def _zone(board, space, role, net, layer, region, priority, contacts):
    # KiCad serializes a zone as one outer ring followed by holes. A second
    # disjoint exterior can otherwise survive in the cached fill but vanish
    # from the outline on reload. Keep only the island joining the contacts.
    native = _native_region(region)
    islands = [i for i in range(native.OutlineCount())
               if all(native.UnitSet(i).Contains(point) for point in contacts)]
    if len(islands) != 1:
        raise ValueError(f"high-side {role} lacks a single connected zone outline")
    index = islands[0]
    zone = pcb.ZONE(board)
    zone.SetZoneName(f"{_PREFIX}{role}:{board.GetLayerName(layer)}")
    zone.SetNetCode(net)
    zone.SetLayer(layer)
    zone.SetAssignedPriority(priority)
    zone.SetLocalClearance(space.clearance)
    zone.SetMinThickness(_iu(0.22))
    zone.SetPadConnection(pcb.ZONE_CONNECTION_FULL)
    zone.SetIslandRemovalMode(pcb.ISLAND_REMOVAL_MODE_ALWAYS)
    outline = zone.Outline()
    outline.AddOutline(native.Outline(index))
    for h in range(native.HoleCount(index)):
        outline.AddHole(native.Hole(index, h), 0)
    board.Add(zone)
    space.zone_reservations[layer].append((net, _outset(_shape(outline), space.clearance)))


def _target(geometry, point):
    found = nearest_points(geometry, point)[0]
    return round(found.x), round(found.y)


def _region_along(component, first, second, width):
    points = _mesh_centerline(component, first, second)
    if not points:
        return None
    path = LineString(points) if first != second else Point(first)
    return path.buffer(_iu(width / 2), quad_segs=12)


def _leg(board, space, role, net, lands, terminal, priority):
    front = space.free(net, _FRONT)
    back = space.free(net, _BACK)
    board_via = front.intersection(back).buffer(-_iu(_VIA_DIA / 2 + 0.035))
    board_via = board_via.difference(space.via_block)
    if space.via_rule_areas:
        blocked = _outset(shapely.union_all(space.via_rule_areas), _iu(_VIA_DIA / 2))
        board_via = board_via.difference(blocked)
    shapely.prepare(board_via)
    points = shapely.union_all([_point(p) for p in lands])
    footprints = [_copper(p, _FRONT, inside=True) for p in lands]
    centre = points.centroid
    front_core = _core(front, _LAND)
    front_core = [p for p in _polygons(front_core) if p.covers(points)]
    if not front_core:
        raise ValueError(f"high-side {role} front lands cannot share a local solid fan")
    for component in front_core:
        shapely.prepare(component)
    back_mesh = _mesh(_native_region(back), _iu(_TRUNK + 0.55))
    terminal_pt = _point(terminal)
    terminal_region = terminal_pt.buffer(_iu(2.45))
    terminal_collar = (_terminal_collar(terminal, _BACK), _pad_hole(terminal))
    meshes = []
    for mesh in back_mesh:
        if mesh[1].distance(terminal_pt) < _iu(0.9) and mesh[1].area > _iu(1)**2:
            inner = mesh[1].buffer(-_iu(0.004))
            if not inner.is_empty:
                meshes.append((mesh, inner, _target(inner, terminal_pt)))
    if not meshes:
        raise ValueError(f"high-side {role} has no back-side trunk space at its terminal")
    steps = sorted(product(range(-12, 13), repeat=2), key=lambda ij: (ij[0]**2 + ij[1]**2, ij))
    for ix, iy in steps:
        bank = Point(centre.x + ix * _iu(0.28), centre.y + iy * _iu(0.28))
        if points.distance(bank) > _iu(3.2):
            continue
        holes = [(round(bank.x + dx * _iu(_PITCH / 2)), round(bank.y + dy * _iu(_PITCH / 2)))
                 for dx, dy in product((-1, 1), repeat=2)]
        via_points = shapely.multipoints(holes)
        if not board_via.covers(via_points) or not any(p.covers(via_points) for p in front_core):
            continue
        front_local = front.intersection(shapely.union_all([*footprints, via_points]).convex_hull.buffer(_iu(1.25)))
        if not _fan_valid(front_local, lands, [Point(p) for p in holes]):
            continue
        back_local = back.intersection(via_points.convex_hull.buffer(_iu(2.55)))
        for mesh, inner, end in meshes:
            if mesh[1].distance(bank) > _iu(1.35):
                continue
            start = _target(inner, bank)
            strip = _region_along(mesh, start, end, _TRUNK + 0.30)
            if strip is None:
                continue
            region = back.intersection(shapely.union_all([
                strip, back_local, terminal_region,
            ]))
            drills = [_outset(Point(p), _iu(_VIA_DRILL / 2)) for p in holes]
            collars = [(_outset(Point(p), _iu(_VIA_DIA / 2 - _ERROR)), drill)
                       for p, drill in zip(holes, drills)]
            if not _trunk_valid(region, [*collars, terminal_collar], via_bank=True):
                continue
            bank_centres = [pcb.VECTOR2I(x, y) for x, y in holes]
            _zone(board, space, role, net, _FRONT, front_local, priority,
                  [*bank_centres, *(p.GetPosition() for p in lands)])
            _zone(board, space, role, net, _BACK, region, priority,
                  [*bank_centres, terminal.GetPosition()])
            for x, y in holes:
                via = pcb.PCB_VIA(board)
                via.SetPosition(pcb.VECTOR2I(x, y))
                via.SetViaType(pcb.VIATYPE_THROUGH)
                via.SetLayerPair(_FRONT, _BACK)
                via.SetWidth(_iu(_VIA_DIA))
                via.SetDrill(_iu(_VIA_DRILL))
                via.SetNetCode(net)
                board.Add(via)
            return
    raise ValueError(f"high-side {role} cannot fit a four-via bank and continuous solid trunk")


def _terminal_collar(pad, layer):
    # Require solid copper outside the rim, not merely the land itself
    # (the latter can be present with spoke-only thermals).
    return _outset(_copper(pad, layer, inside=True), _iu(0.08))


def _covers_land(fill, copper, hole=None):
    land = copper if hole is None else copper.difference(hole)
    return land.area > 0 and fill.intersection(land).area >= land.area * _CAPTURE_FRACTION


def _fan_valid(fill, lands, bank_points):
    holes = shapely.union_all([_outset(p, _iu(_VIA_DRILL / 2)) for p in bank_points])
    fill = fill.difference(holes)
    reference = shapely.union_all([_point(p) for p in lands])
    for core in _polygons(_core(fill, _FRONT_FAN)):
        open_copper = core.buffer(_iu(_FRONT_FAN / 2))
        via_copper = [_outset(p, _iu(_VIA_DIA / 2 - _ERROR)).difference(holes) for p in bank_points]
        if not all(open_copper.intersection(c).area >= c.area * 0.12 for c in via_copper):
            continue
        for narrow in _polygons(_core(fill.intersection(reference.buffer(_iu(1.35))), _LAND)):
            if narrow.covers(reference) and narrow.intersection(core).area > 0:
                return all(_covers_land(fill, _copper(p, _FRONT, inside=True)) for p in lands)
    return False


def _trunk_valid(fill, collars, *, via_bank=False, width=_TRUNK):
    holes = shapely.union_all([hole for _, hole in collars])
    fill = fill.difference(holes)
    if not all(_covers_land(fill, pad, hole) for pad, hole in collars):
        return False
    for core in _polygons(_core(fill, width)):
        opened = core.buffer(_iu(width / 2))
        if opened.intersection(collars[-1][0].difference(collars[-1][1])).area <= _iu(0.05)**2:
            continue
        if via_bank:
            # A wide trunk meets the bank fan directly; each collar also
            # needs a short, independently width-checked connection to it.
            bank = shapely.union_all([pad for pad, _ in collars[:-1]]).convex_hull
            local = fill.intersection(bank.buffer(_iu(2.30)))
            for part in _polygons(_core(local, _FRONT_FAN)):
                if part.intersection(core).area <= 0:
                    continue
                swept = part.buffer(_iu(_FRONT_FAN / 2))
                if all(swept.intersection(pad.difference(hole)).area > _iu(0.03)**2
                       for pad, hole in collars[:-1]):
                    return True
        elif all(opened.intersection(pad.difference(hole)).area > _iu(0.05)**2
                 for pad, hole in collars):
            return True
    return False


def _audit(board, paths):
    rows = []
    all_vias = [t for t in board.GetTracks() if isinstance(t, pcb.PCB_VIA)]
    pad_drills = [hole for f in board.GetFootprints() for pad in f.Pads()
                  if (hole := _pad_hole(pad)) is not None]
    drills = {layer: shapely.union_all([*pad_drills, *(_via_hole(v) for v in all_vias if v.IsOnLayer(layer))])
              for layer in (_FRONT, _BACK)}
    for role, net, lands, terminals in paths:
        layers = (_FRONT, _BACK)
        filled = {}
        trunk_layer = _BACK
        for layer in layers:
            zones = [z for z in board.Zones() if not z.GetIsRuleArea() and z.IsOnLayer(layer)
                     and z.GetNetCode() == net and z.GetPadConnection() == pcb.ZONE_CONNECTION_FULL]
            copper = shapely.union_all([_shape(z.GetFilledPolysList(layer)) for z in zones])
            filled[layer] = copper.difference(drills[layer])
        holes = [_pad_hole(p) for p in terminals]
        if not lands:
            ok = False
            vias = []
            for layer in layers:
                collars = [(_terminal_collar(p, layer), h) for p, h in zip(terminals, holes)]
                if _trunk_valid(filled[layer], collars, width=_RETURN_WIDTH):
                    trunk_layer, ok = layer, True
                    break
        else:
            terminal_collars = [(_terminal_collar(p, _BACK), h) for p, h in zip(terminals, holes)]
            cap = shapely.union_all([_point(p) for p in lands]).buffer(_iu(3.7))
            vias = [v for v in all_vias if v.GetNetCode() == net and v.GetViaType() == pcb.VIATYPE_THROUGH
                    and v.IsOnLayer(_FRONT) and v.IsOnLayer(_BACK) and v.GetDrillValue() >= _iu(_VIA_DRILL)
                    and min(v.GetWidth(layer) - v.GetDrillValue() for layer in layers) >= _iu(_VIA_DIA - _VIA_DRILL)
                    and cap.covers(_point(v))]
            # Audit from physical geometry, not via UUIDs or planner output.
            candidates = [(v, _point(v)) for v in vias if all(
                _covers_land(filled[layer], _copper(v, layer, inside=True), _via_hole(v)) for layer in layers)]
            ok = False
            for bank in combinations(candidates, 4):
                bank_points = [p for _, p in bank]
                points = shapely.union_all(bank_points)
                if points.convex_hull.length > _iu(5):
                    continue
                if not _fan_valid(filled[_FRONT], lands, bank_points):
                    continue
                collars = [(_copper(v, _BACK, inside=True), _via_hole(v)) for v, _ in bank]
                if _trunk_valid(filled[_BACK], [*collars, *terminal_collars], via_bank=True):
                    vias = [v for v, _ in bank]
                    ok = True
                    break
        rows.append({"role": role, "net": (lands or terminals)[0].GetNetname(), "ok": ok,
                     "fet_lands": [[p.GetParentFootprint().GetReference(), p.GetNumber()] for p in lands],
                     "terminals": [[p.GetParentFootprint().GetReference(), p.GetNumber()] for p in terminals],
                     "trunk_layer": board.GetLayerName(trunk_layer) if ok else None,
                     "trunk_min_mm": (_TRUNK if lands else _RETURN_WIDTH) if ok else None,
                     "fan_min_mm": _FRONT_FAN if ok and lands else None,
                     "land_min_mm": _LAND if ok and lands else None,
                     "via_count": len(vias) if ok else 0,
                     "via_drill_min_mm": min((pcb.ToMM(v.GetDrillValue()) for v in vias), default=None) if ok else None,
                     "via_annulus_min_mm": min(
                         (pcb.ToMM(v.GetWidth(layer) - v.GetDrillValue()) / 2
                          for v in vias for layer in layers), default=None) if ok else None,
                     "filled_mm2": {board.GetLayerName(layer): round(copper.area / _iu(1)**2, 3)
                                    for layer, copper in filled.items()}})
    return {"ok": all(row["ok"] for row in rows), "paths": rows}


def audit_highside_copper(pcb_path: str | Path, spec: HighsideCopperSpec) -> dict:
    """Prove width/contact from reloaded native fill, excluding tracks and drills."""
    path = Path(pcb_path)
    board = pcb.LoadBoard(str(path))
    paths = _paths(board, spec)
    result = _audit(board, paths)
    if result["ok"]:
        board.BuildConnectivity()
        if not pcb.ZONE_FILLER(board).Fill(board.Zones()):
            raise ValueError("could not refill saved high-side geometry")
        result["refill"] = _audit(board, paths)
        result["ok"] = result["refill"]["ok"]
    return {**result, "board_sha256": sha256(path.read_bytes()).hexdigest()}


def finish_highside_copper(pcb_path: str | Path, spec: HighsideCopperSpec) -> dict:
    """Refill a scratch board and replace the candidate only on geometric success.

    No board write on failure. Native DRC is a separate required caller gate.
    Existing project and design-rule sidecars retain their original bytes.
    """
    path = Path(pcb_path)
    board = pcb.LoadBoard(str(path))
    paths = _paths(board, spec)
    prior = _audit(board, paths)
    if prior["ok"]:
        return {**prior, "board_sha256": sha256(path.read_bytes()).hexdigest()}
    if any(z.GetZoneName().startswith(_PREFIX) for z in board.Zones()):
        raise ValueError("existing high-side finished zones do not meet the copper contract")
    space = _Space(board)
    priority = 1 + max((z.GetAssignedPriority() for z in board.Zones()), default=0)
    for role, net, lands, terminals in paths:
        for pad in (*lands, *terminals):
            pad.SetLocalZoneConnection(pcb.ZONE_CONNECTION_FULL)
    # Allocate source first: its narrow gate-side fan has fewer escapes than
    # the exposed drain. Both faces are reserved before filling the next leg.
    for role, net, lands, terminals in paths[:2]:
        _leg(board, space, role, net, lands, terminals[0], priority)
    ground = paths[2]
    # Reuse an existing solid return only if it is wide after native refill.
    # Otherwise cover the terminal corridor, leaving unrelated GND pads alone.
    board.BuildConnectivity()
    if not pcb.ZONE_FILLER(board).Fill(board.Zones()):
        raise ValueError("native high-side zone fill failed")
    if not _audit(board, [ground])["ok"]:
        role, net, _, terminals = ground
        bounds = shapely.union_all([_point(p) for p in terminals]).bounds
        margin = _iu(4.0)
        corridor = box(bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin)
        _zone(board, space, role, net, _FRONT, space.free(net, _FRONT).intersection(corridor),
              priority, [p.GetPosition() for p in terminals])
        if not pcb.ZONE_FILLER(board).Fill(board.Zones()):
            raise ValueError("native high-side return zone fill failed")
    with TemporaryDirectory(prefix=".highside-copper-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        for extension in (".kicad_pro", ".kicad_dru"):
            sidecar = path.with_suffix(extension)
            if sidecar.is_file():
                staged.with_suffix(extension).write_bytes(sidecar.read_bytes())
        if not pcb.SaveBoard(str(staged), board):
            raise ValueError("could not save native high-side copper candidate")
        result = audit_highside_copper(staged, spec)
        if not result["ok"]:
            failed = [row["role"] for row in result["paths"] if not row["ok"]]
            raise ValueError(f"filled high-side copper failed width/contact proof: {', '.join(failed)}")
        staged.replace(path)
    return result
