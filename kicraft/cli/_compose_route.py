"""Route a stamped parent board via KRT and validate it.

Split out of ``compose_subcircuits.py`` (Lever 2.5); re-exported there.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kicraft.autoplacer.config import jsonable_config_value

if TYPE_CHECKING:
    from kicraft.cli._compose_state import ParentCompositionState


def _route_parent_board(
    stamped_pcb: Path,
    state: ParentCompositionState,
    project_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Route the stamped parent once with KRT, then finish and validate it."""
    from kicraft.autoplacer.brain.gnd_pour import pour_gnd_planes
    from kicraft.autoplacer.kicad_routing_tools import route_with_kicad_routing_tools
    from kicraft.autoplacer.routing_board import (
        import_routed_copper,
        validate_routed_board,
    )

    if state.composition is None:
        raise RuntimeError("ParentCompositionState has no composition object")

    from kicraft.autoplacer.kicad_routing_tools import KicadRoutingToolsTimeoutError

    routed_pcb = stamped_pcb.parent / "parent_routed.kicad_pcb"
    # A failed or historical stamp must not inherit an earlier round's receipt.
    Path(str(routed_pcb) + ".escape_ownership.json").unlink(missing_ok=True)
    # The parent route is a single KRT invocation over the whole composed net
    # set, and its in-run recovery ladder (rip -> #103 reconciliation) does not
    # fit the 120 s leaf cap -- see kicad_routing_tools_parent_timeout_s. The
    # parent key is authoritative for this route; kicad_routing_tools_timeout_s
    # remains the LEAF/local-subcircuit cap.
    route_cfg = {**cfg, "pcb_path": str(stamped_pcb)}
    route_cfg["kicad_routing_tools_ordering"] = cfg.get(
        "kicad_routing_tools_parent_ordering", "inside_out"
    )
    # Native local returns and thermal spreading are parent-owned constraints.
    # Preserve their existing B.Cu copper while adding foreign interconnects.
    route_cfg["routing_local_ground_reservations"] = bool(
        cfg.get("thermal_requirements")
        or any("ground_return" in spec for spec in cfg.get("local_bypasses", []))
    )
    _parent_timeout = cfg.get(
        "kicad_routing_tools_parent_timeout_s",
        cfg.get("kicad_routing_tools_timeout_s"),
    )
    if _parent_timeout is not None:
        route_cfg["kicad_routing_tools_timeout_s"] = int(_parent_timeout)
    # The leaf grid knob is a leaf-escape fix; the parent's grid is its own
    # decision (see kicad_routing_tools_parent_grid_step_mm). Without this the
    # parent would inherit a leaf-tuned 0.05 grid and time out on a large board.
    route_cfg["kicad_routing_tools_grid_step_mm"] = cfg.get(
        "kicad_routing_tools_parent_grid_step_mm"
    )
    try:
        routing_stats = route_with_kicad_routing_tools(
            str(stamped_pcb), str(routed_pcb), route_cfg
        )
    except KicadRoutingToolsTimeoutError as exc:
        # A router killed at its deadline leaves no routed board, but it also
        # proves nothing about routability. Carry that distinction out of this
        # function so the run reports a deadline instead of asserting the
        # placement is unroutable (the rc6 text in design/cli_app.py reads it).
        return {
            "failed": True,
            "deadline_exceeded": True,
            "error": str(exc),
            "routed_board_path": str(routed_pcb),
            "_trace_segments": [],
            "_via_objects": [],
            "validation": {},
            "routing_stats": {},
        }
    except Exception as exc:
        return {
            "failed": True,
            "deadline_exceeded": False,
            "error": str(exc),
            "routed_board_path": str(routed_pcb),
            "_trace_segments": [],
            "_via_objects": [],
            "validation": {},
            "routing_stats": {},
        }
    from kicraft.autoplacer.brain.escape_cleanup import prune_router_spurs

    qualified_private_nets = {
        net for block in state.qualified_geometry for net in block["internal_nets"]
    }
    routing_stats["router_spur_cleanup"] = prune_router_spurs(
        stamped_pcb, routed_pcb, cfg, protected_nets=qualified_private_nets,
    )
    cfg = dict(cfg)
    plan = routing_stats.get("local_ground_reservation_plan")
    if plan is not None:
        cfg["_parent_ground_reservation_plan"] = plan


    thermal_requirements = cfg.get("thermal_requirements") or []
    ground_returns = [spec for spec in cfg.get("local_bypasses", [])
                      if "ground_return" in spec]
    needs_ground_finish = bool(thermal_requirements or ground_returns)
    gnd_net = cfg.get("gnd_zone_net", "GND")
    return_nets = set()
    for spec in ground_returns:
        ground = spec["ground_return"]
        if not isinstance(ground, dict) or any(
            not isinstance(ground.get(key), str) or not ground[key].strip()
            for key in ("owner_ref", "owner_pin", "member_pin", "net")
        ):
            raise ValueError("local ground return requires explicit owner ref, pins and canonical net")
        net = ground["net"]
        return_nets.add(net)
    if thermal_requirements and not gnd_net:
        raise RuntimeError("thermal requirement needs a ground net")
    required_nets = return_nets | ({gnd_net} if thermal_requirements else set())
    original_copper = import_routed_copper(str(routed_pcb)) if needs_ground_finish else None
    if needs_ground_finish:
        from kicraft.autoplacer.brain.gnd_pour import add_gnd_pour_and_thermal_vias

        if thermal_requirements and any(
            float(r.get("outer_copper_oz", 0)) not in {1.0, 2.0}
            or set(r.get("ground_layers", ())) != {"F.Cu", "B.Cu"}
            or not r.get("connected_ground_spreading")
            for r in thermal_requirements
        ):
            raise ValueError("unsupported thermal fabrication contract")
        for net in sorted(required_nets):
            net_cfg = {**cfg, "gnd_zone_net": net,
                       "local_bypasses": [spec for spec in ground_returns
                                          if spec["ground_return"]["net"] == net]}
            result = add_gnd_pour_and_thermal_vias(str(routed_pcb), net_cfg)
            if not result.get("zone_filled") or result.get("error") or result.get("escape_error"):
                raise RuntimeError(f"required ground finishing failed for {net}: {result}")

    plane_nets = required_nets | ({gnd_net} if gnd_net else set())
    for net in sorted(plane_nets):
        net_cfg = {**cfg, "gnd_zone_net": net}
        plane_result = pour_gnd_planes(str(routed_pcb), net_cfg, layers=("B.Cu", "F.Cu"))
        if net in required_nets and (plane_result.get("error") or plane_result.get("zones", 0) < 2):
            raise RuntimeError(f"required dual ground planes failed for {net}: {plane_result}")

    # Pour the primary power rail (e.g. VBUS) as an F.Cu plane, post-route only:
    # it lives on the signal layer, so pouring it before routing would saturate
    # F.Cu. At higher priority than GND it wins its region; GND fills the rest.
    # This ties paired connector power pads the autorouter can't thread together.
    if cfg.get("power_plane_enabled", True):
        from kicraft.autoplacer.brain.gnd_pour import pour_power_planes

        pour_power_planes(
            str(routed_pcb), cfg, layers=(cfg.get("power_plane_layer", "F.Cu"),)
        )

    post_route_repairs: dict[str, Any] = {}


    # Power strand repair: the power-rail pour fragments exactly like the GND
    # plane (KC-Z57JEZ: +3V3 split into two F.Cu islands around a fine-pitch
    # LGA, stranding the part's supply pads) -- tie each stranded power
    # cluster back the same way. pcbnew work -> subprocess.
    if cfg.get("power_plane_enabled", True) and cfg.get(
            "power_strand_repair_enabled", True):
        sidecar = Path(str(routed_pcb) + ".power_strand_repair.json")
        try:
            from kicraft.autoplacer.routing_board import run_pcbnew_script

            _pwr_cfg = json.dumps(jsonable_config_value(cfg))
            run_pcbnew_script(
                "import json\n"
                "from kicraft.autoplacer.brain.gnd_pour import repair_stranded_power\n"
                f"cfg = json.loads({_pwr_cfg!r})\n"
                f"s = repair_stranded_power({str(routed_pcb)!r}, None, cfg)\n"
                f"open({str(sidecar)!r}, 'w').write(json.dumps(s))\n"
            )
            s = json.loads(sidecar.read_text(encoding="utf-8"))
            post_route_repairs["power_strand"] = s
            print(f"  power strand repair: {s.get('nets')} -- "
                  f"{s.get('stranded')} stranded, {s.get('tied')} tied, "
                  f"{len(s.get('skipped') or [])} skipped"
                  + (": " + "; ".join(s["skipped"]) if s.get("skipped") else ""))
        except Exception as exc:
            post_route_repairs["power_strand"] = {"failed": str(exc)}
            print(f"warning: power strand repair failed: {exc}", file=sys.stderr)
        finally:
            sidecar.unlink(missing_ok=True)

    # GND island repair (convergence loop): the single-pass track-based
    # repair (repair_stranded_gnd) ties stranded fill islands with same-net
    # tracks, but the parent re-pour after power-plane addition refills ALL
    # zones (including GND) at higher priority, which can re-fragment the
    # GND plane -- leaving islands that a second pass would tie. The
    # convergence loop also tries via-stitching for cross-layer overlapping
    # fill islands (B.Cu <-> F.Cu), which the track-only pass cannot bridge.
    # pcbnew work -> subprocess. Each repair persists its summary through a
    # sidecar the parent re-prints and stores: the subprocess's own stdout is
    # swallowed by _run_pcbnew_script, which left the 1/655 investigation
    # unable to tell whether these passes ran at all (KC-ZRAUR7 workstream B).
    if cfg.get("gnd_strand_repair_enabled", True):
        for net in sorted(plane_nets):
            sidecar = Path(str(routed_pcb) + ".gnd_island_repair.json")
            try:
                from kicraft.autoplacer.routing_board import run_pcbnew_script

                # The finisher consumes fabrication and pour settings as well
                # as local contracts. Pass the same configuration used by
                # routing; dropping individual guards here changes geometry.
                repair_cfg = {**cfg, "gnd_zone_net": net}
                _rep_cfg = json.dumps(jsonable_config_value(repair_cfg))
                run_pcbnew_script(
                    "import json\n"
                    "from kicraft.autoplacer.brain.gnd_pour import repair_parent_gnd_islands\n"
                    f"cfg = json.loads({_rep_cfg!r})\n"
                    f"s = repair_parent_gnd_islands({str(routed_pcb)!r}, cfg)\n"
                    f"open({str(sidecar)!r}, 'w').write(json.dumps(s))\n"
                )
                s = json.loads(sidecar.read_text(encoding="utf-8"))
                if net == gnd_net:
                    post_route_repairs["gnd_islands"] = s
                else:
                    post_route_repairs.setdefault("ground_return_islands", {})[net] = s
                print(f"  parent {net} island repair: {s.get('stranded')} stranded, "
                      f"{s.get('tied_pads')} tied, {s.get('vias')} vias, "
                      f"{(s.get('edge_spine') or {}).get('stubs', 0)} spine stubs, "
                      f"{s.get('unresolved')} unresolved, iterations: {s.get('iterations')}")
            except Exception as exc:
                if net in required_nets:
                    raise RuntimeError(f"required ground island repair failed for {net}: {exc}") from exc
                if net == gnd_net:
                    post_route_repairs["gnd_islands"] = {"failed": str(exc)}
                print(f"warning: parent {net} island repair failed: {exc}", file=sys.stderr)
            finally:
                sidecar.unlink(missing_ok=True)

    # Ground finishing is append-only. Certify it before guarded repairs,
    # which may intentionally replace illegal or dangling routed copper.
    if needs_ground_finish:
        from kicraft.autoplacer.brain.copper_accounting import fingerprint_trace, fingerprint_via
        from kicraft.autoplacer.kicad_routing_tools import _preservation_group
        finished_copper = import_routed_copper(str(routed_pcb))
        custody = {
            name: _preservation_group(original_copper.get(name, []), finished_copper.get(name, []), fp)
            for name, fp in (("traces", fingerprint_trace), ("vias", fingerprint_via))
        }
        if any(group["missing_count"] for group in custody.values()):
            raise RuntimeError(f"ground finishing lost routed copper: {custody}")

    # Native refill can expose router-born terminal spurs that were not
    # reported before finishing. Keep the same original stamp boundary.
    post_route_repairs["router_spur_cleanup"] = prune_router_spurs(
        stamped_pcb, routed_pcb, cfg, protected_nets=qualified_private_nets,
    )

    # Root parent has no interface anchors -- skip anchor validation.
    # Anchor completeness is a leaf-level gate, not a parent-level gate.
    validation = validate_routed_board(
        str(routed_pcb),
        cfg=cfg,
        expected_anchor_names=[],
        actual_anchor_names=[],
        required_anchor_names=[],
    )
    # Persist post-route repair evidence with the validation record.
    validation["post_route_repairs"] = post_route_repairs
    # Illegal-geometry remediation (self-eval 2026-07-20 N2): a router or repair pass can produce copper the fab gate must reject -- escaped past
    # Edge.Cuts, inside the copper-edge clearance, or in genuine
    # track-clearance conflict. Rip exactly the offending track/via copper,
    # re-close the opens with the existing repair machinery, then
    # accept-or-revert on a full re-validate: the geometry flags must clear
    # and shorts/unconnected must not rise, else the board is byte-restored
    # and the honest rejection below stands.
    if (
        cfg.get("illegal_geometry_repair_enabled", True)
        and (
            validation.get("malformed_board_geometry")
            or validation.get("obviously_illegal_routed_geometry")
        )
    ):
        validation = _attempt_illegal_geometry_repair(
            routed_pcb, cfg, validation
        )

    # Finish power and signal opens with guarded copper, retaining the shared
    # full re-DRC accept-or-revert gate.
    unconnected = int((validation.get("drc") or {}).get("unconnected", 0) or 0)
    if unconnected > 0 and (
        cfg.get("signal_unconnected_repair_enabled", True)
        or cfg.get("power_strand_repair_enabled", True)
    ):
        validation = _attempt_unconnected_repair(
            routed_pcb, cfg, validation
        )
        unconnected = int(
            (validation.get("drc") or {}).get("unconnected", 0) or 0
        )
    elif unconnected > 0:
        validation["unconnected_repair"] = {
            "ran": False, "reason": "disabled"
        }

    # Import all copper from the routed board (child + new parent traces +
    # any repair ties; must run AFTER the repair so its copper is captured).
    copper = import_routed_copper(str(routed_pcb))
    ownership_path = Path(str(stamped_pcb) + ".escape_ownership.json")
    if ownership_path.is_file():
        from kicraft.autoplacer.brain.copper_accounting import attach_stamped_escape_ownership

        ownership = json.loads(ownership_path.read_text())
        if ownership.get("stamped_board_sha256") != hashlib.sha256(stamped_pcb.read_bytes()).hexdigest():
            raise ValueError("signal escape ownership receipt does not bind the parent stamp")
        validation["signal_escape_ownership"] = attach_stamped_escape_ownership(copper, ownership)
        routed_ownership_path = Path(str(routed_pcb) + ".escape_ownership.json")
        validation["signal_escape_ownership"]["receipt_path"] = str(routed_ownership_path)
        if validation["signal_escape_ownership"]["unresolved_source_uuids"]:
            validation["accepted"] = False
            validation.setdefault("rejection_reasons", []).append("signal_escape_ownership_incomplete")

    if needs_ground_finish:
        validation["ground_finish_custody"] = custody
        if thermal_requirements:
            from kicraft.autoplacer.brain.gnd_pour import audit_thermal_ground
            from kicraft.autoplacer.fab_profile import requires_two_ounce

            validation["thermal_ground"] = audit_thermal_ground(
                str(routed_pcb), thermal_requirements, str(gnd_net)
            )
            validation["thermal_finish_custody"] = custody
            if requires_two_ounce(cfg):
                from kicraft.pcb_layers import set_two_ounce_outer_stackup
                set_two_ounce_outer_stackup(routed_pcb)

    # A parent must close every net. Unlike a leaf -- whose interface ports are
    # legitimately open, so validate_routed_board waives unconnected -- unrouted
    # nets on the parent mean an unusable board (the final build verify requires
    # 0 unconnected). Reject here so the search keeps trying other rounds for a
    # fully-routed parent instead of promoting one the verify gate would fail.
    if unconnected > 0:
        validation["accepted"] = False
        reasons = validation.setdefault("rejection_reasons", [])
        if "unconnected_nets" not in reasons:
            reasons.append("unconnected_nets")

    # Gross courtyard overlaps are a guaranteed terminal-verify failure, but
    # validate_routed_board's DRC-derived reasons never included them, so a
    # parent whose only defect was courtyards_overlap was accepted here and
    # scored "functional" -- the search converged on boards the fab gate then
    # rejected (replay-confirmed on live 623/628). Mirror the verify gate's
    # severity split exactly (_verify_routed_board): a minor clip (below the
    # warn thresholds) stays a warning there, so it must not reject here
    # either; a gross overlap -- or one whose magnitude cannot be measured --
    # rejects like unconnected. Compose main still promotes the board for
    # inspection via the promotable-defect path.
    courtyard = int((validation.get("drc") or {}).get("courtyard", 0) or 0)
    if courtyard > 0:
        from kicraft.autoplacer.courtyard_overlap import (
            classify_courtyard_overlaps,
            measure_courtyard_overlaps,
        )

        measured = measure_courtyard_overlaps(str(routed_pcb))
        _, gross = classify_courtyard_overlaps(
            measured or [],
            max_penetration_mm=float(
                cfg.get("courtyard_overlap_warn_penetration_mm", 0.5)
            ),
            max_area_mm2=float(cfg.get("courtyard_overlap_warn_area_mm2", 0.5)),
        )
        if gross or not measured:
            validation["accepted"] = False
            reasons = validation.setdefault("rejection_reasons", [])
            reason = (
                "courtyards_overlap" if measured else "courtyard_unmeasured"
            )
            if reason not in reasons:
                reasons.append(reason)
            validation["courtyard_overlaps"] = [o.to_dict() for o in (measured or [])]

    if ownership_path.is_file():
        ownership["prune_terminal_tracks"] = True
        ownership["require_native_drc"] = True
        ownership["interface_net_names"] = sorted(state.interconnect_net_names)
        ownership["boundary_landing_constraints"] = {
            key: jsonable_config_value(cfg[key]) for key in
            ("power_nets", "local_bypasses", "usb_routing_contracts", "fab_capability")
            if key in cfg
        }
        ownership["routed_board_sha256"] = hashlib.sha256(routed_pcb.read_bytes()).hexdigest()
        routed_ownership_path.write_text(json.dumps(ownership, indent=2, sort_keys=True) + "\n")

    if state.qualified_geometry:
        from kicraft.leaf_library.qualification import check_composed_geometry

        preservation = check_composed_geometry(routed_pcb, state.qualified_geometry)
        validation["qualified_block_preservation"] = preservation
        if not preservation["accepted"]:
            validation["accepted"] = False
            validation.setdefault("rejection_reasons", []).append("qualified_block_geometry_invalidated")
        for instance in preservation["instances"]:
            print(f"[qualified-leaf] composed {instance['entry']} {instance['instance_path']}: {instance['status']}")

    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE

    if (validation.get("accepted") and cfg.get("usb_geometry_mode") == "engineering_review"
            and cfg.get("usb_stack_profile") == USB_FOUR_LAYER_PROFILE):
        errors = _review_parent_contract_errors(
            routed_pcb, Path(str(routed_pcb) + ".escape_ownership.json"), cfg,
        )
        if errors:
            validation["accepted"] = False
            validation.setdefault("rejection_reasons", []).append("review_physical_contract")
            validation["review_physical_contract_errors"] = errors
            print("  native review rejected: " + "; ".join(errors), file=sys.stderr)

    return {
        "failed": False,
        "routed_board_path": str(routed_pcb),
        "_trace_segments": copper.get("traces", []),
        "_via_objects": copper.get("vias", []),
        "validation": validation,
        "backend": "kicad-routing-tools",
        "routing_stats": routing_stats,
    }


def _review_parent_contract_errors(board: Path, ownership: Path, config: dict) -> list[str]:
    """Score only layouts whose native copper is eligible after promotion cleanup."""
    import shutil
    import tempfile

    from kicraft.autoplacer.brain.escape_cleanup import cleanup_signal_escapes, finish_boundary_escape_landings
    from kicraft.autoplacer.kicad_routing_tools import _propagate_sibling_project_rules
    from kicraft.autoplacer.routing_board import run_pcbnew_script
    from kicraft.design.cli_app import _verify_routed_board

    with tempfile.TemporaryDirectory(dir=board.parent, prefix=".native-review-parent-") as stage:
        candidate = Path(stage) / board.name
        shutil.copyfile(board, candidate)
        _propagate_sibling_project_rules(str(board), str(candidate))
        receipt = cleanup_signal_escapes(candidate, ownership, candidate.with_suffix(".cleanup.json"))
        landings = finish_boundary_escape_landings(candidate, ownership, receipt)
        if not receipt.get("accepted") or landings.get("accepted") is False:
            return ["signal escape cleanup ownership or topology unverified"]
        gate = _verify_routed_board(candidate, physical_config=config)
        if not gate["physical_ok"]:
            return gate["reasons"] or ["native physical verification failed"]
        spec = json.dumps(jsonable_config_value(config.get("local_bypasses", ())))
        result = candidate.with_suffix(".local.json")
        run_pcbnew_script(
            "import json, pcbnew\n"
            "from pathlib import Path\n"
            "from kicraft.autoplacer.hardware.local_contract import audit_local_copper\n"
            f"board = pcbnew.LoadBoard({str(candidate)!r})\n"
            f"errors = audit_local_copper(board, json.loads({spec!r}))\n"
            f"Path({str(result)!r}).write_text(json.dumps(errors))\n",
        )
        return json.loads(result.read_text())


def _attempt_unconnected_repair(
    routed_pcb, cfg: dict, validation: dict
) -> dict:
    """Parent-side entry to the shared accept-or-revert repair pass."""
    from kicraft.autoplacer.brain.unconnected_repair_pass import (
        attempt_unconnected_repair,
    )

    return attempt_unconnected_repair(routed_pcb, cfg, validation)


def _attempt_illegal_geometry_repair(
    routed_pcb, cfg: dict, validation: dict
) -> dict:
    """Rip DRC-illegal copper, re-close the opens, keep only a clean result.

    Accept iff BOTH geometry flags cleared AND shorts/unconnected did not
    increase; anything else (including a crashed subprocess) restores the
    pre-repair board byte-for-byte and returns the original validation.
    """
    import shutil

    from kicraft.autoplacer.routing_board import (
        run_pcbnew_script,
        validate_routed_board,
    )

    drc = validation.get("drc") or {}
    unconnected_before = int(drc.get("unconnected", 0) or 0)
    shorts_before = int(drc.get("shorts", 0) or 0)
    backup = Path(str(routed_pcb) + ".pre_geometry_repair")
    shutil.copy2(routed_pcb, backup)
    sidecar = Path(str(routed_pcb) + ".geometry_repair.json")
    # Recorded on whichever validation dict is returned -- see the signal
    # wrapper's record note (a repair pass must never run traceless again).
    record: dict = {"ran": True, "kept": False}
    try:
        _geo_cfg = json.dumps({
            k: cfg[k] for k in ("geometry_repair_max_rips", "usb_routing_contracts") if k in cfg
        })
        run_pcbnew_script(
            "import json\n"
            "from kicraft.autoplacer.brain.geometry_repair import "
            "rip_illegal_copper\n"
            f"cfg = json.loads({_geo_cfg!r})\n"
            f"s = rip_illegal_copper({str(routed_pcb)!r}, cfg)\n"
            # NB: keys must match rip_illegal_copper's return contract
            # {ripped, over_cap, nets, skipped} EXACTLY (see the signal
            # wrapper's no-op-on-KeyError incident).
            "print('illegal geometry rip:', s['ripped'], 'ripped,',\n"
            "      s['over_cap'], 'over cap,', len(s['skipped']),\n"
            "      'skipped, nets:', ','.join(s['nets']))\n"
            f"open({str(sidecar)!r}, 'w').write(json.dumps(s))\n"
        )
        s = json.loads(sidecar.read_text(encoding="utf-8"))
        record["rip"] = s
        ripped = int(s.get("ripped", 0) or 0)
        print(
            f"  illegal geometry rip: {ripped} item(s) ripped, "
            f"{s.get('over_cap')} over cap, "
            f"{len(s.get('skipped') or [])} skipped"
            + (f", nets: {', '.join(s['nets'])}" if s.get("nets") else "")
        )
        if ripped == 0:
            backup.unlink(missing_ok=True)
            validation["illegal_geometry_repair"] = record
            return validation

        # Close the opens the rip created: pour nets go back through the
        # island/strand machinery, everything else through the C1 stamper.
        pour_nets = {str(cfg.get("gnd_zone_net", "GND"))}
        pour_nets.update(cfg.get("power_plane_nets") or [])
        if pour_nets & set(s.get("nets") or []):
            _rep_cfg = json.dumps(jsonable_config_value(cfg))
            run_pcbnew_script(
                "import json\n"
                "from kicraft.autoplacer.brain.gnd_pour import "
                "repair_parent_gnd_islands\n"
                f"cfg = json.loads({_rep_cfg!r})\n"
                f"s = repair_parent_gnd_islands({str(routed_pcb)!r}, cfg)\n"
                "print('post-rip gnd island repair:', s['stranded'],\n"
                "      'stranded,', s['tied_pads'], 'tied,', s['vias'],\n"
                "      'vias,', s['unresolved'], 'unresolved')\n"
            )
        _sig_cfg = json.dumps({
            k: cfg[k]
            for k in (
                "gnd_zone_net",
                "thermal_requirements",
                "fab_capability",
                "power_plane_nets",
                "signal_repair_max_mm",
                "via_size_mm",
                "via_drill_mm",
                "usb_routing_contracts",
            )
            if k in cfg
        })
        run_pcbnew_script(
            "import json\n"
            "from kicraft.autoplacer.brain.unconnected_repair import "
            "repair_unconnected_signals\n"
            f"cfg = json.loads({_sig_cfg!r})\n"
            f"s = repair_unconnected_signals({str(routed_pcb)!r}, cfg)\n"
            "print('post-rip signal repair:', s['edges'], 'edge(s) --',\n"
            "      s['tied'], 'tied,', len(s['skipped']), 'skipped,',\n"
            "      s['pruned'], 'pruned')\n"
        )

        revalidation = validate_routed_board(
            str(routed_pcb),
            cfg=cfg,
            expected_anchor_names=[],
            actual_anchor_names=[],
            required_anchor_names=[],
        )
        re_drc = revalidation.get("drc") or {}
        unconnected_after = int(re_drc.get("unconnected", 0) or 0)
        shorts_after = int(re_drc.get("shorts", 0) or 0)
        evidence_failed = (
            re_drc.get("timed_out")
            or re_drc.get("missing_cli")
            or (re_drc.get("ran") and re_drc.get("returncode", 0) != 0)
            or revalidation.get("python_exception")
            or "empty_board" in revalidation.get("rejection_reasons", ())
        )
        geometry_clean = not (
            revalidation.get("malformed_board_geometry")
            or revalidation.get("obviously_illegal_routed_geometry")
        )
        record["unconnected"] = [unconnected_before, unconnected_after]
        record["shorts"] = [shorts_before, shorts_after]
        if (geometry_clean
                and not evidence_failed
                and shorts_after <= shorts_before
                and unconnected_after <= unconnected_before):
            print(
                f"  illegal geometry repair KEPT: geometry clean, "
                f"unconnected {unconnected_before} -> {unconnected_after}, "
                f"shorts {shorts_before} -> {shorts_after}"
            )
            backup.unlink(missing_ok=True)
            record["kept"] = True
            for key in ("post_route_repairs", "power_first"):
                if key in validation:
                    revalidation[key] = validation[key]
            revalidation["illegal_geometry_repair"] = record
            return revalidation
        print(
            f"  illegal geometry repair reverted (geometry_clean="
            f"{geometry_clean}, unconnected {unconnected_before} -> "
            f"{unconnected_after}, shorts {shorts_before} -> "
            f"{shorts_after}); board restored"
        )
        shutil.copy2(backup, routed_pcb)
        from kicraft.autoplacer.hardware.history_geometry import capture_restored_external
        capture_restored_external(routed_pcb, phase="illegal_geometry_repair_restore")
        backup.unlink(missing_ok=True)
        record["reverted"] = True
        validation["illegal_geometry_repair"] = record
        return validation
    except Exception as exc:  # noqa: BLE001 -- a repair may never fail a board
        print(f"warning: illegal geometry repair failed: {exc}",
              file=sys.stderr)
        if backup.exists():
            shutil.copy2(backup, routed_pcb)
            from kicraft.autoplacer.hardware.history_geometry import capture_restored_external
            capture_restored_external(routed_pcb, phase="illegal_geometry_exception_restore")
            backup.unlink(missing_ok=True)
        record["failed"] = str(exc)
        validation["illegal_geometry_repair"] = record
        return validation
    finally:
        sidecar.unlink(missing_ok=True)
