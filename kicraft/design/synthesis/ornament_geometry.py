"""Translate the reviewed pulsed-emitter array's roles into board millimetres."""

from math import hypot

from kicraft.design.reviewed_ornament import FAMILY, verify
from kicraft.shapes import build_unit_polygon


def approved_geometry(architecture, bom, form_factor):
    requirements = [r for r in architecture.requirements if r.family == FAMILY]
    if not requirements:
        return None
    verify(bom)
    if len(requirements) != 1 or len({part.sheet for part in bom.parts}) != 1:
        raise ValueError("reviewed ornament requires one intact electrical leaf")
    shape = requirements[0].parameters["shape"]
    if form_factor is None or form_factor.shape != shape or form_factor.size_mm is not None:
        raise ValueError("approved ornament placement does not match the requested board")
    by_role = {part.lowering_role: part.ref for part in bom.parts}
    polygon = build_unit_polygon(shape)
    x0, y0, x1, y1 = polygon.bounds
    size = 96.0
    # Avoid feeding hundreds of near-collinear submillimetre segments to the
    # native router; preserve the compound necks and the contour to 25 µm.
    contour = polygon.simplify(.025 / size) if shape == "snowman" else polygon
    outline = [[round((x - x0) * size, 5), round((y - y0) * size, 5)]
               for x, y in contour.exterior.coords[:-1]]
    width, height = (x1 - x0) * size, (y1 - y0) * size
    cx = width / 2
    if shape == "star":
        # Every emitter sits just inside its own extremum. The top emitter is
        # outboard of the hanging hole; the drilled body is farther down the tip.
        cy = size / 1.902113032590307
        tips = sorted(outline, key=lambda p: hypot(p[0] - cx, p[1] - cy), reverse=True)[:5]
        emitters = [(x + (cx - x) * 4.2 / cy, y + (cy - y) * 4.2 / cy) for x, y in sorted(tips)]
        holder_y = cy + 10.5
        core_y = cy - 9.0
        program = (cx + 13.6, core_y - 2.6, 0)
        hanger_y = 12.0
    else:
        # The shape library uses radii 1, .7, .5, at overlap factor .82.
        # The named section centers, in top-to-bottom order, come from that drawing.
        scale = height / (1.0 + 1.7 * .82 + 1.2 * .82 + .5)
        head, body, base = (.5 * scale, (.5 + 1.2 * .82) * scale, height - scale)
        emitters = [(cx + 3.0, head), (cx - 9.0, body), (cx, base + 17.0)]
        holder_y = base + 2.0
        core_y = body + 1.0
        program = (cx, core_y + 13.4, 0)
        hanger_y = 5.5
    positions = {
        "holder": (cx - 10.4, holder_y, 0),
        "controller": (cx, core_y, 0),
        "bypass": (cx - 4.08, core_y, 90),
        "program": program,
        "ballast": (cx - 10.4, holder_y - 14.5, 0),
        "reservoir_a": (cx - 9.1, core_y - 6.35, 0),
        "reservoir_b": (cx - 3.6, core_y - 6.35, 0),
        "pump_limit": (cx - 4.1, core_y + 5.6, 0),
        "flying": (cx, core_y + 5.6, 0),
        "rectifier": (cx + 4.9, core_y + 5.6, 0),
        "switch": (cx + 5.15, core_y + 0.7, 0),
        "gate_bias": (cx + 5.15, core_y - 2.4, 0),
        "hang_hole": (cx, hanger_y, 0),
    }
    for i, (x, y) in enumerate(emitters):
        positions[f"led_{i}"] = (x, y, 0)
        positions[f"limit_{i}"] = (cx + 3.6 * (i - (len(emitters) - 1) / 2), core_y - 10.1, 0)
    return {
        "shape": shape,
        "outline": outline,
        "positions": {by_role[role]: pose for role, pose in positions.items()},
    }
