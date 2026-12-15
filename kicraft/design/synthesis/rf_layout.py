"""Native corner-antenna constraints, separate from RF-performance evidence."""

from __future__ import annotations

from collections.abc import Mapping
from math import hypot

from kicraft.design.part_identity import physical_inventory_record


def corner_antennas(bom):
    """Bind exact installed antenna and matching element to their owned contacts."""
    for part in bom.parts:
        record = physical_inventory_record(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint)
        geometry = record.support_network.get("rf_antenna_geometry") if record else None
        if not isinstance(geometry, Mapping) or "feed_window" not in geometry:
            continue
        matches = [p for p in bom.parts if p.mpn and p.mpn.casefold() == geometry["matching_part"]
                   and p.lowering_requirement_id == part.lowering_requirement_id
                   and p.resolution_id == part.resolution_id]
        if len(matches) != 1:
            raise ValueError(f"{part.ref}: expected one owned antenna matching element")
        yield part.ref, matches[0].ref, geometry


def corner_violations(board, antenna_ref: str, launch_ref: str, geometry: Mapping) -> list[str]:
    """Check real rule areas and occupied copper in the reviewed two-layer corner.

    Rule geometry is exact to native coordinates. Only the antenna lands and
    the two RF nets in the bounded front-side launch window are exempt; a
    track labelled RF elsewhere in the square is not evidence of a launch.
    """
    import pcbnew

    def bad(reason):
        return [f"{antenna_ref}: {reason}"]

    fp = board.FindFootprintByReference(antenna_ref)
    launch = board.FindFootprintByReference(launch_ref)
    if fp is None or launch is None or fp.GetLayer() != pcbnew.F_Cu or launch.GetLayer() != pcbnew.F_Cu:
        return bad("missing front-side antenna or matching footprint")
    if board.GetCopperLayerCount() != 2 or abs(
        pcbnew.ToMM(board.GetDesignSettings().GetBoardThickness()) - geometry["board_thickness_mm"]
    ) > 0.01:
        return bad("antenna corner requires the reviewed 1.2 mm two-layer board")

    origin = fp.GetPosition()
    angle = fp.GetOrientation()
    co, si = angle.Cos(), angle.Sin()

    def world(x, y):
        return origin + pcbnew.VECTOR2I(pcbnew.FromMM(co * x + si * y), pcbnew.FromMM(co * y - si * x))

    def outline(points):
        chain = pcbnew.SHAPE_LINE_CHAIN()
        for x, y in points:
            chain.Append(world(x, y))
        chain.SetClosed(True)
        polygon = pcbnew.SHAPE_POLY_SET()
        polygon.AddOutline(chain)
        return polygon

    def rectangle(x0, y0, x1, y1):
        return outline(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

    def boolean_area(method, first, second):
        out = pcbnew.SHAPE_POLY_SET()
        getattr(out, method)(first, second)
        return out.Area()

    def is_same(first, second):
        # 100 square micrometres covers native transform rounding, not a layout move.
        return boolean_area("BooleanXor", first, second) <= 100_000_000

    shape = tuple(geometry["local_shape"])
    region = outline(shape)
    x0, y0, x1, y1 = geometry["feed_window"]
    window = rectangle(x0, y0, x1, y1)
    front_rule = pcbnew.SHAPE_POLY_SET()
    front_rule.BooleanSubtract(region, window)
    zones = {z.GetZoneName(): z for z in fp.Zones() if z.GetIsRuleArea()}
    front, back = pcbnew.F_Cu, pcbnew.B_Cu
    front_name, bottom_name = geometry["track_rules"]
    for name, layers, expected, block_tracks in (
        (geometry["rule_area_name"], (front, back), region, False),
        (front_name, (front,), front_rule, True),
        (bottom_name, (back,), region, True),
    ):
        zone = zones.get(name)
        if (zone is None or not zone.GetDoNotAllowVias() or not zone.GetDoNotAllowCopperPour()
                or zone.GetDoNotAllowTracks() != block_tracks or not is_same(zone.Outline(), expected)
                or {layer for layer in (front, back) if zone.IsOnLayer(layer)} != set(layers)):
            return bad(f"missing or changed RF rule area {name}")

    edges = pcbnew.SHAPE_POLY_SET()
    if not board.GetBoardPolygonOutlines(edges) or edges.OutlineCount() != 1:
        return bad("antenna requires one measurable board outline")
    # Verify both corner support lines on real Edge.Cuts, not the axis-aligned
    # board bounding box (which would accept a chamfer or a detached outline).
    contour = edges.COutline(0)
    native_edges = [contour.GetSegment(i) for i in range(contour.SegmentCount())]
    a, b, c = world(*shape[0]), world(*shape[1]), world(*shape[2])
    edge_slack = pcbnew.FromMM(0.08)
    if (not all(any(all(segment.Distance(point) <= edge_slack for point in pair)
                    for segment in native_edges) for pair in ((a, b), (b, c)))
            or boolean_area("BooleanSubtract", region, edges) > pcbnew.FromMM(0.08) * pcbnew.FromMM(12)):
        return bad("6 × 6 mm antenna clearance does not terminate at a real board corner")

    lands = {pad.GetNumber(): pad for pad in fp.Pads()}
    matching = {pad.GetNumber(): pad for pad in launch.Pads()}
    if lands.keys() != {"1", "2"} or matching.keys() != {"1", "2"}:
        return bad("unexpected antenna or matching lands")
    feed = lands["1"].GetNetCode()
    upstream = matching["1"].GetNetCode()
    if (feed <= 0 or upstream <= 0 or upstream == feed or lands["2"].GetNetCode() != 0
            or matching["2"].GetNetCode() != feed):
        return bad("antenna feed, matching order or isolated land changed")
    delta = lands["1"].GetPosition() - matching["2"].GetPosition()
    if hypot(delta.x, delta.y) > pcbnew.FromMM(1.6):
        return bad("antenna series matching element is not local to the launch")

    def copper(item, layer, error_location):
        result = pcbnew.SHAPE_POLY_SET()
        item.TransformShapeToPolygon(result, layer, 0, pcbnew.FromMM(0.005), error_location)
        return result

    tolerance = 100_000_000
    bounds = region.BBox()
    for number, expected in (
        ("1", outline(((-2.78, -0.4), (-1.95, -0.4), (-1.95, -0.83), (-1.15, -0.83),
                       (-1.15, 0.83), (-1.95, 0.83), (-1.95, 0.4), (-2.78, 0.4)))),
        ("2", rectangle(1.15, -0.83, 1.95, 0.83)),
    ):
        pad = lands[number]
        # Both reviewed lands have straight edges. Avoid the deliberate
        # expansion applied by ERROR_OUTSIDE to custom pad polygons.
        if pad.IsOnLayer(back) or not is_same(copper(pad, front, pcbnew.ERROR_INSIDE), expected):
            return bad(f"manufacturer land {number} was changed")

    for item in board.GetTracks():
        on_launch = item.GetNetCode() in (feed, upstream)
        via = isinstance(item, pcbnew.PCB_VIA)
        if on_launch and (via or item.GetLayer() != front):
            return bad("RF launch must remain on the front without vias")
        if not bounds.Intersects(item.GetBoundingBox()):
            continue
        layer = item.GetLayer()
        allowed_front = on_launch and not via and layer == front
        if boolean_area(
            "BooleanIntersection", copper(item, layer, pcbnew.ERROR_OUTSIDE),
            front_rule if allowed_front else region,
        ) > tolerance:
            return bad(f"copper enters the forbidden antenna clearance: {item.GetNetname()}")

    for other in board.GetFootprints():
        if other.GetReference() not in (antenna_ref, launch_ref) and bounds.Intersects(other.GetBoundingBox(False, False)):
            return bad(f"component {other.GetReference()} enters the antenna clearance")
        for item in other.GraphicalItems():
            if item.GetLayer() in (front, back) and bounds.Intersects(item.GetBoundingBox()):
                return bad("footprint copper artwork enters the antenna clearance")
    for item in board.GetDrawings():
        if item.GetLayer() in (front, back) and bounds.Intersects(item.GetBoundingBox()):
            return bad("board copper artwork enters the antenna clearance")
    for other in board.Zones():
        if other.GetIsRuleArea():
            continue
        for layer in (front, back):
            if other.HasFilledPolysForLayer(layer) and boolean_area(
                "BooleanIntersection", other.GetFilledPolysList(layer), region
            ) > tolerance:
                return bad("copper pour enters the antenna clearance")
    return []


def promoted_antenna_violations(pcb, bom) -> list[str]:
    """Verify with a native board in the existing isolated pcbnew runner."""
    import json
    import tempfile
    from pathlib import Path

    from kicraft.autoplacer.routing_board import run_pcbnew_script

    targets = [(ref, launch, dict(geometry)) for ref, launch, geometry in corner_antennas(bom)]
    if not targets:
        return []
    with tempfile.TemporaryDirectory(prefix="kicraft-rf-corner-") as directory:
        result = Path(directory) / "errors.json"
        script = (
            "import json, pcbnew\n"
            "from pathlib import Path\n"
            "from kicraft.design.synthesis.rf_layout import corner_violations\n"
            f"board = pcbnew.LoadBoard({str(pcb)!r})\n"
            f"targets = json.loads({json.dumps(targets)!r})\n"
            "errors = [error for ref, launch, geometry in targets\n"
            "          for error in corner_violations(board, ref, launch, geometry)]\n"
            f"Path({str(result)!r}).write_text(json.dumps(errors))\n"
        )
        run_pcbnew_script(script)
        return json.loads(result.read_text())
