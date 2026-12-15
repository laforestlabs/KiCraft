"""Physical checks shared by native delivery and artifact evidence."""


def castellation_geometry_violations(board, interfaces) -> list[str]:
    """Check every ordered plated half-hole at its actual Edge.Cuts datum."""
    import pcbnew

    tolerance = pcbnew.FromMM(0.15)
    box = board.GetBoardEdgesBoundingBox()
    coordinates = {
        "left": box.GetLeft(), "right": box.GetRight(),
        "top": box.GetTop(), "bottom": box.GetBottom(),
    }
    segments = []
    for drawing in board.GetDrawings():
        if not isinstance(drawing, pcbnew.PCB_SHAPE) or drawing.GetLayer() != pcbnew.Edge_Cuts:
            continue
        if drawing.GetShape() == pcbnew.SHAPE_T_SEGMENT:
            segments.append((drawing.GetStart(), drawing.GetEnd()))
        elif drawing.GetShape() == pcbnew.SHAPE_T_RECT:
            a, c = drawing.GetStart(), drawing.GetEnd()
            b, d = pcbnew.VECTOR2I(a.x, c.y), pcbnew.VECTOR2I(c.x, a.y)
            segments.extend(((a, b), (b, c), (c, d), (d, a)))
    violations = []
    seen = set()
    footprints = {fp.GetReferenceAsString(): fp for fp in board.GetFootprints()}
    for interface in interfaces:
        positions = []
        for ref in interface.refs:
            if ref in seen:
                violations.append(f"castellation {ref} repeated in edge interfaces")
                continue
            seen.add(ref)
            footprint = footprints.get(ref)
            if footprint is None:
                violations.append(f"castellation {ref} missing from board")
                continue
            pads = list(footprint.Pads())
            if len(pads) != 1:
                violations.append(f"castellation {ref} must have exactly one pad")
                continue
            pad = pads[0]
            drill = pad.GetDrillSize()
            if (
                min(drill.x, drill.y) <= 0 or pad.GetAttribute() != pcbnew.PAD_ATTRIB_PTH
                or pad.GetProperty() != pcbnew.PAD_PROP_CASTELLATED
                or not pad.IsOnLayer(pcbnew.F_Cu) or not pad.IsOnLayer(pcbnew.B_Cu)
            ):
                violations.append(f"castellation {ref} is not plated through-hole geometry")
            position = pad.GetPosition()
            touches = []
            for side, edge in coordinates.items():
                vertical = side in {"left", "right"}
                normal, tangent = (position.x, position.y) if vertical else (position.y, position.x)
                if abs(normal - edge) > tolerance:
                    continue
                for first, last in segments:
                    an, at, bn, bt = (
                        (first.x, first.y, last.x, last.y) if vertical
                        else (first.y, first.x, last.y, last.x)
                    )
                    if an == bn and abs(an - edge) <= tolerance and min(at, bt) <= tangent <= max(at, bt):
                        touches.append(side)
                        break
            if touches != [interface.side]:
                violations.append(f"castellation {ref} touches {touches or 'no edge'}, expected {interface.side}")
            positions.append(position.y if interface.side in {"left", "right"} else position.x)
        pitch = pcbnew.FromMM(interface.pitch_mm)
        if any(abs(b - a - pitch) > tolerance for a, b in zip(positions, positions[1:])):
            violations.append(
                f"castellation bank {interface.name} pitch/order does not match {interface.pitch_mm:.3f} mm"
            )
    for ref in sorted(footprints.keys() - seen):
        if any(pad.GetProperty() == pcbnew.PAD_PROP_CASTELLATED for pad in footprints[ref].Pads()):
            violations.append(f"castellation {ref} has no declared edge interface")
    return violations
