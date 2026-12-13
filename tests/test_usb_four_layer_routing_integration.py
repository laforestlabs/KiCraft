"""Run native USB routing checks with the pinned strict frontend configured.

Without the native dependencies pytest skips; a skip is not routing evidence.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import shutil

import pytest

pcbnew = pytest.importorskip("pcbnew")

from kicraft.autoplacer import kicad_routing_tools as router
from kicraft.autoplacer.hardware.usb_contract import audit_usb_routing
from kicraft.build_slots import build_slot
from kicraft.design.synthesis.kicad_pro import DEFAULT_NETCLASS, DEFAULT_RULES
from kicraft.pcb_layers import (
    USB_FOUR_LAYER_PROFILE,
    require_usb_four_layer_stack,
    stamp_usb_four_layer_stack,
    stamp_usb_two_layer_stack,
)


USB_NETS = ("USB_DP", "USB_DM")
MAIN_PAD_ROWS_MM = (10.0125, 10.4875)


def _pt(x, y):
    return pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))


def _save_board(board, path):
    # pcbnew native edits can rewrite the sibling project (including its
    # Default clearance). A copper/fill mutation must not change that rule.
    project = path.with_suffix(".kicad_pro")
    original = project.read_bytes()
    board.Save(str(path))
    project.write_bytes(original)


def _fixture(path, *, local_segment=False, layers=4):
    board = pcbnew.NewBoard(str(path))
    board.SetCopperLayerCount(layers)
    for name in (*USB_NETS, "GND", "SIG"):
        board.Add(pcbnew.NETINFO_ITEM(board, name))

    def footprint(ref, x, pads):
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(ref)
        fp.SetFPID(pcbnew.LIB_ID("fixture", ref))
        fp.SetPosition(_pt(x, 10))
        board.Add(fp)
        for number, y, name, pth in pads:
            pad = pcbnew.PAD(fp)
            pad.SetNumber(number)
            pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
            pad.SetPosition(_pt(x, y))
            if pth:
                pad.SetSize(_pt(1.4, 1.4))
                pad.SetDrillSize(_pt(0.6, 0.6))
                pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
                pad.SetLayerSet(pcbnew.PAD.PTHMask())
            else:
                pad.SetSize(_pt(0.16, 0.16))
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetLayerSet(pcbnew.PAD.SMDMask())
            pad.SetNet(board.FindNet(name))
            fp.Add(pad)

    rows = (10, 10.4) if local_segment else MAIN_PAD_ROWS_MM
    for ref, x in (("J1", 10), ("U1", 11 if local_segment else 25)):
        footprint(ref, x, [("1", rows[0], "USB_DP", False), ("2", rows[1], "USB_DM", False)])
    for ref, x in (("J2", 10), ("J3", 25)):
        footprint(ref, x, [("1", 16, "GND", True), ("2", 6, "SIG", False)])

    corners = [(5, 3), (30, 3), (30, 19), (5, 19)]
    for first, second in zip(corners, corners[1:] + corners[:1], strict=True):
        edge = pcbnew.PCB_SHAPE(board)
        edge.SetShape(pcbnew.SHAPE_T_SEGMENT)
        edge.SetLayer(pcbnew.Edge_Cuts)
        edge.SetStart(_pt(*first))
        edge.SetEnd(_pt(*second))
        board.Add(edge)
    board.Save(str(path))
    if layers == 4:
        stamp_usb_four_layer_stack(path)
    else:
        stamp_usb_two_layer_stack(path)
    path.with_suffix(".kicad_pro").write_text(json.dumps({
        "board": {"design_settings": {"rules": DEFAULT_RULES}},
        "net_settings": {"classes": [DEFAULT_NETCLASS]},
    }))
    path.with_suffix(".kicad_dru").write_text("(version 1)\n")


def _fill_planes(path, *, front_reference=True, split=False):
    board = pcbnew.LoadBoard(str(path))
    for zone in list(board.Zones()):
        board.Delete(zone)
    for layer in ((pcbnew.In1_Cu, pcbnew.In2_Cu) if front_reference else (pcbnew.In2_Cu,)):
        bounds = (6, 29),
        if split and layer == pcbnew.In1_Cu:
            bounds = ((6, 16), (18, 29))
        for left, right in bounds:
            zone = pcbnew.ZONE(board)
            zone.SetLayer(layer)
            zone.SetNet(board.FindNet("GND"))
            zone.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
            zone.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
            zone.Outline().NewOutline()
            for x, y in ((left, 4), (right, 4), (right, 18), (left, 18)):
                zone.Outline().Append(pcbnew.FromMM(x), pcbnew.FromMM(y))
            board.Add(zone)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    assert all(zone.GetFilledPolysList(zone.GetLayer()).OutlineCount() for zone in board.Zones())
    _save_board(board, path)


def _copy_fixture(source, target):
    for suffix in (".kicad_pcb", ".kicad_pro", ".kicad_dru"):
        shutil.copyfile(source.with_suffix(suffix), target.with_suffix(suffix))


def _contract():
    return {"id": "usb", "reference_net": "GND", "impedance_ohm": 90,
            "impedance_tolerance": 0.1, "max_skew_mm": 0.5, "max_layer_transitions": 0,
            "segments": [{"id": "data", "positive_net": "USB_DP", "negative_net": "USB_DM",
                          "positive_from": [{"ref": "J1", "pin": "1"}],
                          "positive_to": [{"ref": "U1", "pin": "1"}],
                          "negative_from": [{"ref": "J1", "pin": "2"}],
                          "negative_to": [{"ref": "U1", "pin": "2"}]}]}


@pytest.fixture(scope="module")
def review_config():
    config = {"kicad_routing_tools_path": "", "kicad_routing_tools_python": "",
              "usb_stack_profile": USB_FOUR_LAYER_PROFILE, "usb_geometry_mode": "engineering_review",
              "usb_review_allow_bounded_launches": True, "usb_routing_contracts": [_contract()],
              "kicad_routing_tools_timeout_s": 60}
    try:
        runtime = router.preflight_kicad_routing_tools(config)
        router._require_krt_strict_coupled(runtime, 30, bounded_launches=True, front_only=True)
    except router.KicadRoutingToolsUnavailableError as exc:
        pytest.skip(f"Real pinned strict frontend required (not routing evidence): {exc}")
    return config


@pytest.fixture(scope="module")
def authored_review(tmp_path_factory, review_config):
    """Reference negatives use real fill and real geometry independent of A*."""
    path = tmp_path_factory.mktemp("usb-four-layer-native") / "authored.kicad_pcb"
    _fixture(path)
    [contract] = review_config["usb_routing_contracts"]
    geometry = router.calculate_usb_review_geometry(path, review_config, contract, list(USB_NETS))
    assert set(geometry["geometry_by_layer"]) == {"F.Cu"}
    front = geometry["geometry_by_layer"]["F.Cu"]
    print("Nominal geometry:", json.dumps(front, sort_keys=True))
    assert front["gap_mm"] == 0.250
    assert front["width_mm"] == 0.225
    assert 81 <= front["estimated_ohm"] <= 99
    board = pcbnew.LoadBoard(str(path))
    for net, y in zip(USB_NETS, MAIN_PAD_ROWS_MM, strict=True):
        track = pcbnew.PCB_TRACK(board)
        track.SetStart(_pt(10, y))
        track.SetEnd(_pt(25, y))
        track.SetLayer(pcbnew.F_Cu)
        track.SetWidth(pcbnew.FromMM(front["width_mm"]))
        track.SetNet(board.FindNet(net))
        board.Add(track)
    _save_board(board, path)
    _fill_planes(path)
    return path


def test_real_solver_geometry_and_native_plane(authored_review, review_config):
    receipt = audit_usb_routing(pcbnew.LoadBoard(str(authored_review)), review_config["usb_routing_contracts"], review_config)
    assert receipt["geometry_ok"], receipt["geometry_errors"]
    assert receipt["fabrication_approved"] is False


def test_pour_only_clearance_and_independent_native_refill_use_final_frame(
    authored_review, review_config, tmp_path,
):
    from kicraft.autoplacer.brain.gnd_pour import pour_gnd_planes
    from kicraft.design.cli_app import _verify_usb_routes

    candidate = tmp_path / "promoted.kicad_pcb"
    _copy_fixture(authored_review, candidate)
    assert pour_gnd_planes(str(candidate), review_config, layers=("F.Cu", "B.Cu")) == {"zones": 4}
    # The router can preserve the pour-only rule area before any planes exist
    # in the routed output. Refresh it without invalidating the native tracks.
    board = pcbnew.LoadBoard(str(candidate))
    for zone in list(board.Zones()):
        if not zone.GetIsRuleArea():
            board.Delete(zone)
    _save_board(board, candidate)
    assert pour_gnd_planes(str(candidate), review_config, layers=("F.Cu", "B.Cu")) == {"zones": 4}
    original = candidate.read_bytes()
    receipt = _verify_usb_routes(candidate, review_config)
    assert receipt["geometry_ok"] and receipt["native_refill"]["geometry_ok"], receipt
    assert receipt["board_sha256"] == hashlib.sha256(original).hexdigest()
    assert candidate.read_bytes() == original and not receipt["fabrication_approved"]


def _route_local_leaf(folder, review_config, *, layers):
    source, output = folder / "seed.kicad_pcb", folder / "leaf.kicad_pcb"
    _fixture(source, local_segment=True, layers=layers)
    contract = _contract()
    contract["segments"][0]["id"] = "connector_esd"
    config = dict(review_config, usb_routing_scope="leaf", usb_routing_contracts=[contract])
    if layers == 2:
        config.pop("usb_stack_profile")
    with build_slot():
        stats = router.route_with_kicad_routing_tools(str(source), str(output), config)
    if layers == 4:
        _fill_planes(output)
    return source, output, config, stats


@pytest.fixture(scope="module")
def routed_review(tmp_path_factory, review_config):
    return _route_local_leaf(tmp_path_factory.mktemp("usb-four-layer"), review_config, layers=4)


def test_four_layer_native_route_bounded_leaf(routed_review):
    source, output, config, stats = routed_review
    passes = stats["passes"]
    diff = passes[0]["command"]
    print("Differential invocation:", shlex.join(diff))
    geometry = stats["usb_routing_receipts"][0]["geometry_profile"]
    print("Nominal geometry:", json.dumps(geometry["geometry_by_layer"], sort_keys=True))
    assert diff[1].endswith("/route_diff.py")
    assert diff[diff.index("--layers") + 1 : diff.index("--layers") + 3] == ["F.Cu", "--no-stub-layer-swap"]
    assert diff[diff.index("--grid-step") + 1] == "0.025"
    assert {"--require-coupled", "--no-gnd-vias", "--usb-bounded-launch-policy"} <= set(diff)
    assert "--impedance" not in diff
    for width_pass in passes[1:]:
        args = width_pass["command"]
        start = args.index("--layers") + 1
        assert args[start:start + 2] == ["F.Cu", "B.Cu"]
        assert not {"--no-gnd-vias", "--usb-bounded-launch-policy", "--require-coupled"}.intersection(args)
    assert len(passes) > 1
    assert set(geometry["geometry_by_layer"]) == {"F.Cu"}
    front = geometry["geometry_by_layer"]["F.Cu"]
    assert front["gap_mm"] == 0.250
    assert front["width_mm"] == 0.225
    assert front["width_mm"] == round(front["width_mm"], 3)
    assert 81 <= front["estimated_ohm"] <= 99
    assert diff[diff.index("--track-width") + 1] == str(front["width_mm"])
    assert diff[diff.index("--diff-pair-gap") + 1] == str(front["gap_mm"])
    for suffix in (".kicad_pro", ".kicad_dru"):
        original = source.with_suffix(suffix).read_bytes()
        assert output.with_suffix(suffix).read_bytes() == original
        assert stats["review_routing_custody"]["project_rule_sha256"][suffix] == hashlib.sha256(original).hexdigest()
    assert require_usb_four_layer_stack(output)["reference_by_signal_layer"] == {"F.Cu": "In1.Cu"}
    board = pcbnew.LoadBoard(str(output))
    signal_items = [item for item in board.GetTracks() if item.GetNetname() in USB_NETS]
    assert {item.GetNetname() for item in signal_items} == set(USB_NETS)
    assert all(not isinstance(item, pcbnew.PCB_VIA) and item.GetLayer() == pcbnew.F_Cu for item in signal_items)
    native = stats["usb_routing_receipts"][0]["native_launch_receipt"]
    assert native["main_geometry"] == "local_uncontrolled"
    assert {(span["kind"], span["net"], span["length_mm"]) for span in native["spans"]} == {
        ("local_link", "USB_DP", 1.0), ("local_link", "USB_DM", 1.0),
    }
    assert all(item.GetWidth() == pcbnew.FromMM(0.127) for item in signal_items)
    receipt = audit_usb_routing(board, config["usb_routing_contracts"], config)
    assert not receipt["geometry_ok"]
    assert any("no coupled main" in issue for issue in receipt["geometry_errors"])
    assert receipt["fabrication_approved"] is False


@pytest.mark.parametrize("layers", (2, 4))
def test_parent_certifies_inherited_local_copper_but_still_requires_main(review_config, tmp_path, layers):
    _, leaf, leaf_config, _ = _route_local_leaf(tmp_path, review_config, layers=layers)
    parent = tmp_path / "parent.kicad_pcb"
    output = tmp_path / "routed.kicad_pcb"
    _copy_fixture(leaf, parent)
    config = dict(leaf_config, usb_routing_scope="parent")

    with pytest.raises(RuntimeError, match="no full-width coupled main copper"), build_slot():
        router.route_with_kicad_routing_tools(str(parent), str(output), config)
    assert not output.exists()

    board = pcbnew.LoadBoard(str(parent))
    board.Remove(next(item for item in board.GetTracks() if item.GetNetname() == "USB_DM"))
    _save_board(board, parent)
    with pytest.raises(ValueError, match="stamped local copper: USB_DM: expected terminals"), build_slot():
        router.route_with_kicad_routing_tools(str(parent), str(output), config)
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["wrong_layer", "split", "unfilled", "polarity", "usb_via", "off_front"])
def test_real_reference_and_copper_fail_closed(authored_review, review_config, tmp_path, mutation):
    changed = tmp_path / "mutated.kicad_pcb"
    _copy_fixture(authored_review, changed)
    if mutation in ("wrong_layer", "split"):
        _fill_planes(changed, front_reference=mutation != "wrong_layer", split=mutation == "split")
    else:
        board = pcbnew.LoadBoard(str(changed))
        if mutation == "unfilled":
            for zone in board.Zones():
                zone.UnFill()
        elif mutation == "polarity":
            terminals = {pad.GetNumber(): pad for pad in board.FindFootprintByReference("U1").Pads()}
            for pin, net in zip(("1", "2"), reversed(USB_NETS), strict=True):
                terminals[pin].SetNet(board.FindNet(net))
        elif mutation == "usb_via":
            via = pcbnew.PCB_VIA(board)
            via.SetPosition(_pt(7, 13))  # deliberately off the shortest path
            via.SetWidth(pcbnew.FromMM(0.60))
            via.SetDrill(pcbnew.FromMM(0.30))
            via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
            via.SetNet(board.FindNet("USB_DP"))
            board.Add(via)
        else:
            next(item for item in board.GetTracks() if item.GetNetname() == "USB_DM").SetLayer(pcbnew.B_Cu)
        _save_board(board, changed)
    receipt = audit_usb_routing(
        pcbnew.LoadBoard(str(changed)), review_config["usb_routing_contracts"], review_config,
    )
    assert not receipt["geometry_ok"], receipt
    assert not receipt["fabrication_approved"]


def test_deferred_leaf_still_enforces_native_input_and_rules(review_config, tmp_path):
    leaf, target = tmp_path / "leaf.kicad_pcb", tmp_path / "out.kicad_pcb"
    _fixture(leaf)
    settings = dict(review_config, usb_routing_scope="leaf")
    board = pcbnew.LoadBoard(str(leaf))
    board.Delete(board.FindFootprintByReference("U1"))
    _save_board(board, leaf)
    with build_slot():
        stats = router.route_with_kicad_routing_tools(str(leaf), str(target), settings)
    assert stats["deferred_usb_segments"] == ["data"]
    assert stats["usb_routing_receipts"] == []
    assert stats["review_routing_custody"]["fabrication_approved"] is False
    with pytest.raises(ValueError, match="engineering-review only"):
        router.route_with_kicad_routing_tools(str(leaf), str(target),
                                            dict(settings, usb_impedance_fabrication_approval={}))

    pro = leaf.with_suffix(".kicad_pro")
    original = pro.read_bytes()
    body = json.loads(original)
    body["kicad_routing_tools"] = {"net_impedance": {"USB_DP": {"target": 99}}}
    pro.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="stored USB impedance override"):
        router.route_with_kicad_routing_tools(str(leaf), str(target), settings)
    pro.write_bytes(original)
    rules = leaf.with_suffix(".kicad_dru")
    rules.write_text('(version 1)\n(rule "stricter copper" (constraint clearance (min 0.25mm)))\n')
    with pytest.raises(ValueError, match="custom rules conflict"):
        router.route_with_kicad_routing_tools(str(leaf), str(target), settings)
    rules.write_text("(version 1)\n")

    native = leaf.read_text()
    changed = native.replace("(epsilon_r 4.1)", "(epsilon_r 4.2)", 1)
    assert changed != native
    leaf.write_text(changed)
    with pytest.raises(ValueError, match="incompatible"):
        router.route_with_kicad_routing_tools(str(leaf), str(target), settings)
    leaf.write_text(native)

    rejected = tmp_path / "reject.kicad_pcb"
    inner = pcbnew.PCB_ARC(board)
    inner.SetStart(_pt(8, 7))
    inner.SetMid(_pt(9, 6.60))
    inner.SetEnd(_pt(10, 7))
    inner.SetWidth(pcbnew.FromMM(0.2))
    inner.SetLayer(pcbnew.In1_Cu)
    inner.SetNet(board.FindNet("SIG"))
    board.Add(inner)
    _save_board(board, leaf)
    with pytest.raises(RuntimeError, match="inner copper tracks/arcs"):
        router.route_with_kicad_routing_tools(str(leaf), str(rejected), settings)
    assert not rejected.exists()

    board.Delete(inner)
    via = pcbnew.PCB_VIA(board)
    via.SetPosition(_pt(8, 7))
    via.SetWidth(pcbnew.FromMM(0.60))
    via.SetDrill(pcbnew.FromMM(0.30))
    via.SetViaType(pcbnew.VIATYPE_BLIND_BURIED)
    via.SetLayerPair(pcbnew.F_Cu, pcbnew.In1_Cu)
    via.SetNet(board.FindNet("SIG"))
    board.Add(via)
    _save_board(board, leaf)
    with pytest.raises(RuntimeError, match="requires conventional through vias"):
        router.route_with_kicad_routing_tools(str(leaf), str(rejected), settings)
    assert not rejected.exists()
