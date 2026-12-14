"""Fabrication geometry regressions for the composable ESP32 USB cores."""

import pytest

from kicraft.server.circuit_catalog import PROJECTS, get_circuit


@pytest.mark.parametrize("recipe", [
    "esp32-c3-mini-1-h4x-minimal@3",
    "esp32-c3-mini-1-minimal@3",
    "esp32-s3-mini-1-minimal@2",
    "esp32-s3-mini-1u-n4r2-minimal@2",
    "esp32-s3-wroom-1-minimal@2",
    "esp32-s3-wroom-1-n16r8-minimal@2",
])
def test_reference_usb_inner_pair_stays_on_one_layer_and_matches_length(recipe):
    pcbnew = pytest.importorskip("pcbnew")
    board = pcbnew.LoadBoard(str(PROJECTS / recipe / "reference.kicad_pcb"))
    circuit = get_circuit(recipe)
    refs = {part.recipe_role: part.ref for part in circuit.expansion.parts}
    lengths = []
    for role in ("usb_dm_series", "usb_dp_series"):
        series = board.FindFootprintByReference(refs[role])
        pad = next(pad for pad in series.Pads() if pad.GetNumber() == "1")
        tracks = board.TracksInNet(pad.GetNetCode())
        assert tracks
        assert all(track.GetLayer() == pcbnew.F_Cu and not isinstance(track, pcbnew.PCB_VIA)
                   for track in tracks)
        lengths.append(pcbnew.ToMM(sum(track.GetLength() for track in tracks)))
    assert abs(lengths[0] - lengths[1]) <= 0.5
