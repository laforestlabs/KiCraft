from dataclasses import replace

import pytest
from shapely.geometry import Point, box

pcb = pytest.importorskip("pcbnew")

from kicraft.autoplacer.brain.highside_copper import (  # noqa: E402
    HighsideCopperSpec,
    _trunk_valid,
    audit_highside_copper,
    finish_highside_copper,
)


def _xy(x, y):
    return pcb.VECTOR2I(pcb.FromMM(x), pcb.FromMM(y))


def _board(path):
    board = pcb.BOARD()
    board.SetCopperLayerCount(2)
    corners = [(100, 100), (150, 100), (150, 135), (100, 135)]
    for start, end in zip(corners, corners[1:] + corners[:1]):
        edge = pcb.PCB_SHAPE(board)
        edge.SetShape(pcb.SHAPE_T_SEGMENT)
        edge.SetLayer(pcb.Edge_Cuts)
        edge.SetStart(_xy(*start))
        edge.SetEnd(_xy(*end))
        board.Add(edge)
    nets = {}
    for name in ("feed", "output", "common", "control"):
        nets[name] = pcb.NETINFO_ITEM(board, name)
        board.Add(nets[name])

    def footprint(ref, lands):
        fp = pcb.FOOTPRINT(board)
        fp.SetReference(ref)
        board.Add(fp)
        for number, name, x, y, w, h, drill in lands:
            pad = pcb.PAD(fp)
            pad.SetNumber(number)
            pad.SetPosition(_xy(x, y))
            pad.SetSize(_xy(w, h))
            pad.SetNet(nets[name])
            if drill:
                pad.SetShape(pcb.PAD_SHAPE_CIRCLE)
                pad.SetAttribute(pcb.PAD_ATTRIB_PTH)
                pad.SetLayerSet(pcb.PAD.PTHMask())
                pad.SetDrillSize(_xy(drill, drill))
            else:
                pad.SetShape(pcb.PAD_SHAPE_RECT)
                pad.SetAttribute(pcb.PAD_ATTRIB_SMD)
                pad.SetLayerSet(pcb.PAD.SMDMask())
            fp.Add(pad)

    footprint("Q9", [
        ("1", "feed", 124, 114, 0.4, 0.8, 0),
        ("2", "feed", 124.65, 114, 0.4, 0.8, 0),
        ("3", "control", 125.30, 114, 0.4, 0.8, 0),
        ("4", "output", 124, 110, 0.4, 0.8, 0),
        ("5", "output", 124.65, 110, 0.4, 0.8, 0),
        ("6", "output", 124.35, 111.2, 2.0, 1.8, 0),
    ])
    for ref, x, rail in (("J8", 110, "output"), ("J5", 125, "control"), ("J7", 140, "feed")):
        footprint(ref, [("1", rail, x, 130, 2.4, 2.4, 1.5),
                        ("2", "common", x + 5, 130, 2.4, 2.4, 1.5)])
    assert pcb.SaveBoard(str(path), board)
    return HighsideCopperSpec((("Q9", "1"), ("Q9", "2")), (("Q9", "4"), ("Q9", "5"), ("Q9", "6")),
                             ("J7", "1"), ("J8", "1"), (("J8", "2"), ("J5", "2"), ("J7", "2")))


def test_native_finish_proves_power_paths_and_refuses_omitted_land(tmp_path):
    path = tmp_path / "switch.kicad_pcb"
    spec = _board(path)
    before = path.read_bytes()
    assert not audit_highside_copper(path, spec)["ok"]
    with pytest.raises(ValueError, match="omits a MOSFET land"):
        finish_highside_copper(path, replace(spec, drain=spec.drain[:-1]))
    assert path.read_bytes() == before

    finish_highside_copper(path, spec)
    result = audit_highside_copper(path, spec)
    assert result["ok"]
    paths = {row["role"]: row for row in result["paths"]}
    assert all(paths[name]["trunk_min_mm"] >= 2.5 and paths[name]["via_count"] >= 4
               for name in ("source", "drain"))
    assert paths["return"]["trunk_min_mm"] >= 2.0

    # Destroy one real barrel while leaving all zones and all other paths on
    # the same PCB. Large pours alone cannot witness a layer transition.
    board = pcb.LoadBoard(str(path))
    board.Remove(next(v for v in board.GetTracks() if isinstance(v, pcb.PCB_VIA) and v.GetNetname() == "feed"))
    assert pcb.SaveBoard(str(path), board)
    paths = {row["role"]: row for row in audit_highside_copper(path, spec)["paths"]}
    assert not paths["source"]["ok"]
    assert paths["drain"]["ok"] and paths["return"]["ok"]


def test_continuity_rejects_thinner_neck_and_thermal_spokes():
    mm = pcb.FromMM
    copper_pads = [Point(mm(x), 0).buffer(mm(1.2)) for x in (0, 12)]
    drills = [Point(mm(x), 0).buffer(mm(0.75)) for x in (0, 12)]
    collars = list(zip(copper_pads, drills))
    left, right = box(mm(-3), mm(-3), mm(3), mm(3)), box(mm(9), mm(-3), mm(15), mm(3))
    assert _trunk_valid(left.union(right).union(box(0, mm(-1.4), mm(12), mm(1.4))), collars)
    assert not _trunk_valid(left.union(right).union(box(0, mm(-0.8), mm(12), mm(0.8))), collars)
    thermal_gap = Point(mm(12), 0).buffer(mm(1.6)).difference(copper_pads[1])
    plane = box(mm(-3), mm(-3), mm(15), mm(3)).difference(thermal_gap)
    spokes = box(mm(10.3), mm(-0.12), mm(13.7), mm(0.12))
    assert not _trunk_valid(plane.union(spokes), collars)
