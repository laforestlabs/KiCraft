"""Rebind approved layout contracts to the saved native board, not placer estimates."""
from __future__ import annotations

import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from .geometry_artifact_evidence import (
    _EDGE_TOUCH_TOL_MM, _box, _closed_outline_geometry, _realizes_footprint, _rect_hits,
)


_TERMINAL_ITEM = 'CONN-TH_WJ126V-5.0-2P'
_EDGES = {0: 'left', 90: 'bottom', 180: 'right', 270: 'top'}


def _mouth(box, position, angle, others):
    # Reviewed front-side WJ126V 2P wire entry is at local (-3.80, 0) mm.
    # Measure the mouth, not the closest point of the footprint bounding box.
    left, top, right, bottom = box
    x, y = position
    heading = round(angle / 90) * 90
    edge = _EDGES[heading % 360]
    if abs(angle - heading) > 0.001:
        return dict(edge=None, gap_mm=None, clear=None, ok=False)
    gap, corridor, along = {
        'left': (x - 3.8 - left, (left - 3, y - 5, x - 3.8, y + 5), top <= y <= bottom),
        'bottom': (bottom - y - 3.8, (x - 5, y + 3.8, x + 5, bottom + 3), left <= x <= right),
        'right': (right - x - 3.8, (x + 3.8, y - 5, right + 3, y + 5), top <= y <= bottom),
        'top': (y - 3.8 - top, (x - 5, top - 3, x + 5, y - 3.8), left <= x <= right),
    }[edge]
    clear = not any(_rect_hits(other, corridor) for other in others)
    return dict(edge=edge, gap_mm=round(gap, 4), clear=clear,
                ok=along and clear and abs(gap) <= _EDGE_TOUCH_TOL_MM)


def freeze_physical_contract(state, witness):
    """Compile owned limits from approved state before accepting build artifacts."""
    from kicraft.design.models import Architecture, BOM, IntentSlot, PlacementSection
    from kicraft.design.synthesis.autoplacer import usb_routing_contracts, write_autoplacer_json

    bom = BOM.model_validate(state['bom'])
    architecture = Architecture.model_validate(state['architecture'])
    intent = IntentSlot.model_validate(row) if (row := state.get('intent')) else None
    placement = PlacementSection.model_validate(row) if (row := state.get('placement')) else None
    usb = usb_routing_contracts(architecture, bom)
    form_factor = intent.form_factor if intent else None
    # Reuse the canonical compiler (not router-generated config) for exact pin
    # pairs, widths, and lengths. Only the diagnostic projection is retained.
    with TemporaryDirectory(prefix='kicraft-physical-contract-') as tmp:
        config = json.loads(write_autoplacer_json(
            Path(tmp), 'audit', architecture, bom, usb_contracts=usb, placement=placement,
            intent=intent, form_factor=form_factor,
        ).read_bytes())

    devices = witness.get('devices', {})
    terminals = set(devices.get('delivery', ()))
    if devices.get('inlet_kind') == 'screw-terminal':
        terminals.add(devices['inlet'])
    parts = {part.ref: part.footprint for part in bom.parts}
    # Use the declared side where the native layout contract carried one.
    zones = config.get('component_zones', {})
    access = {ref: zones.get(ref, {}).get('edge') for ref in sorted(terminals)}
    same_edge = config.get('required_same_edge_connectors')
    if same_edge is not None:
        access.update(dict.fromkeys(same_edge['refs'], same_edge['edge']))

    # No successful aggregate certification for explicit layout requirements
    # outside this independent auditor's current coverage.
    unsupported = [key for key in (
        'usb_routing_contracts', 'bench_power_contract',
        'edge_interfaces', 'fixed_board', 'board_outline', 'form_factor_standard', 'arrays',
    ) if config.get(key)]
    if devices.get('inlet_kind') not in (None, 'screw-terminal') or devices.get('controller'):
        unsupported.append('unmeasured connector or programming access')
    if placement and (placement.thermal_refs or placement.backside_through_hole_leaves):
        unsupported.append('user thermal or backside placement')
    rotations = {}
    if placement:
        for ref, rule in placement.component_zones.items():
            if 'rotation' in rule:
                rotations[ref] = float(rule['rotation'])
            if set(rule) & {'corner', 'zone'} or ('edge' in rule and ref not in access):
                unsupported.append(f'{ref}: unmeasured user placement anchor')
    bounds = None
    if placement and placement.board and not placement.board.size_search:
        bounds = [placement.board.width_mm, placement.board.height_mm]

    pins = {ref: {} for ref in parts}
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            pin_nets = pins[endpoint.ref]
            if pin_nets.setdefault(endpoint.pin, connection.net_name) != connection.net_name:
                raise ValueError(f'{endpoint.ref}.{endpoint.pin}: conflicting approved nets')

    return dict(local=config.get('local_bypasses', []), thermal=config.get('thermal_requirements', []),
                access=access, same_edge=same_edge, rotations=rotations, bounds=bounds,
                parts=parts, pins=pins, unsupported=unsupported)


def layout_binding_errors(path, contract):
    """A weakened or missing handoff cannot inherit pre-build approval."""
    errors = []
    declared = {}
    if path.is_file():
        declared = json.loads(path.read_bytes())
    for key, default, wanted in (
        ('local_bypasses', [], contract['local']),
        ('thermal_requirements', [], contract['thermal']),
        ('required_same_edge_connectors', None, contract['same_edge']),
    ):
        if declared.get(key, default) != wanted:
            errors.append(f'promoted layout binding changed: {key}')
    zones = declared.get('component_zones', {})
    for ref, edge in contract['access'].items():
        if edge is not None and zones.get(ref, {}).get('edge') != edge:
            errors.append(f'{ref}: promoted layout lost {edge} access constraint')
    for ref, angle in contract['rotations'].items():
        rotation = zones.get(ref, {}).get('rotation')
        if rotation is None or float(rotation) != angle:
            errors.append(f'{ref}: promoted layout lost {angle:g}° rotation constraint')
    if (contract['bounds'] is not None
            and (declared.get('enable_board_size_search') is not False
                 or [declared.get('board_width_mm'), declared.get('board_height_mm')] != contract['bounds'])):
        errors.append('promoted layout lost fixed board dimension constraint')
    return errors


def audit_physical_board(board_path, contract):
    """Measure native contacts, mouth approach, local pad distances and copper."""
    import pcbnew
    from kicraft.autoplacer.hardware.local_contract import audit_local_copper

    board = pcbnew.LoadBoard(str(board_path))
    mapping = {}
    footprints = {}
    placement_errors = [f'unverified physical obligation: {s}' for s in contract['unsupported']]
    routing_errors = []
    for fp in board.GetFootprints():
        ref = str(fp.GetReferenceAsString())
        if ref in footprints:
            placement_errors.append(f'{ref}: ambiguous delivered footprint')
        footprints[ref] = fp
    for ref, footprint in contract['parts'].items():
        if ref not in footprints or not _realizes_footprint(footprint, footprints[ref]):
            placement_errors.append(f'{ref}: approved footprint {footprint} absent')
    for ref in sorted(footprints.keys() - contract['parts'].keys()):
        placement_errors.append(f'{ref}: unexpected delivered footprint')

    def exact_pad(ref, number):
        if ref not in mapping:
            mapping[ref] = {}
            if ref in footprints:
                for pad in footprints[ref].Pads():
                    mapping[ref].setdefault(str(pad.GetNumber()), []).append(pad)
        pads = mapping[ref].get(str(number), [])
        net = contract['pins'].get(ref, {}).get(str(number))
        if len(pads) != 1 or not net or pads[0].GetNetname() != net:
            raise ValueError(f'{ref}.{number}: missing, ambiguous or different approved net ({net})')
        return pads[0]

    terminals, distances = {}, []
    geometry = _closed_outline_geometry(board) if contract['access'] or contract['bounds'] else None
    box, vertices = geometry or (None, [])
    rect = box and {(p.x, p.y) for p in vertices} == {(x, y) for x in box[::2] for y in box[1::2]}
    if contract['bounds'] is not None:
        width, height = contract['bounds']
        if not rect or width is None or height is None:
            placement_errors.append('unverified fixed board dimensions')
        else:
            actual = [box[2] - box[0], box[3] - box[1]]
            if any(abs(a - e) > 0.01 for a, e in zip(actual, (width, height))):
                placement_errors.append(f'board bounds {actual} mm do not match {[width, height]} mm')
    front_boxes = {ref: _box(fp, include_text=False) for ref, fp in footprints.items()
                   if rect and contract['access'] and not fp.IsFlipped()}
    for ref, edge in contract['access'].items():
        fp = footprints.get(ref)
        if not rect or fp is None or fp.IsFlipped() or str(fp.GetFPID().GetLibItemName()) != _TERMINAL_ITEM:
            placement_errors.append(f'{ref}: unverified wire approach (outline, footprint or mounting side)')
            continue
        others = [bounds for key, bounds in front_boxes.items() if key != ref]
        if any(other is None for other in others):
            placement_errors.append(f'{ref}: unmeasured approach obstruction')
            continue
        p = fp.GetPosition()
        access = _mouth(box, (pcbnew.ToMM(p.x), pcbnew.ToMM(p.y)), fp.GetOrientationDegrees(), others)
        access['required_edge'] = edge
        access['ok'] &= edge is None or access['edge'] == edge
        if not access['ok']:
            placement_errors.append(f'{ref}: wire approach fails (required {edge}, observed {access})')
        pads = list(fp.Pads())
        actual = {str(pad.GetNumber()): str(pad.GetNetname()) for pad in pads}
        mapped = len(pads) == 2 and actual == contract['pins'].get(ref) and set(actual) == {'1', '2'}
        mapped &= all(pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for pad in pads)
        if not mapped:
            routing_errors.append(f'{ref}: expected two approved plated contacts, observed {actual}')
        terminals[ref] = dict(pads=actual, mapped=mapped, access=access)

    for ref, angle in contract['rotations'].items():
        fp = footprints.get(ref)
        if fp is None or abs((fp.GetOrientationDegrees() - angle + 180) % 360 - 180) > 0.01:
            actual = fp.GetOrientationDegrees() if fp is not None else None
            placement_errors.append(f'{ref}: required rotation {angle:g}°, observed {actual}°')

    copper_specs = []
    for spec in contract['local']:
        owner, member = spec['owner_ref'], spec['bypass_ref']
        pairs = spec.get('pin_pairs') or [spec['power_pins'], spec['ground_pins']]
        limit = spec['max_distance_mm']
        try:
            for source, dest in pairs:
                sources = [source] if isinstance(source, str) else source
                target = exact_pad(member, dest).GetPosition()
                points = [exact_pad(owner, pin).GetPosition() for pin in sources]
                distance = pcbnew.ToMM(min(hypot(p.x - target.x, p.y - target.y) for p in points))
                distances.append(dict(owner=owner, member=member, owner_pins=sources, member_pin=dest,
                                      distance_mm=round(distance, 6), limit_mm=limit))
                if distance > limit + 1e-6:
                    placement_errors.append(f'{owner}.{sources}/{member}.{dest}: '
                                            f'pad distance {distance:.3f} mm exceeds {limit:g} mm')
            if ground := spec.get('ground_return'):
                exact_pad(ground['owner_ref'], ground['owner_pin'])
                exact_pad(member, ground['member_pin'])
            if 'route_anchor_ref' in spec:
                exact_pad(spec['route_anchor_ref'], spec['route_anchor_pin'])
            copper_specs.append(spec)
        except ValueError as exc:
            routing_errors.append(str(exc))
    routing_errors.extend(audit_local_copper(board, copper_specs))
    thermal = []
    if contract['thermal']:
        from kicraft.autoplacer.brain.gnd_pour import audit_thermal_ground
        from kicraft.pcb_layers import has_two_ounce_outer_stackup

        thermal_groups = {}
        for spec in contract['thermal']:
            ref = spec['owner_ref']
            try:
                nets = {exact_pad(ref, pin).GetNetname() for pin in spec['ground_pins']}
                if len(nets) != 1:
                    raise ValueError(f'{ref}: ambiguous thermal ground net')
                thermal_groups.setdefault(nets.pop(), []).append(spec)
            except ValueError as exc:
                routing_errors.append(str(exc))
        if any(spec['outer_copper_oz'] == 2 for spec in contract['thermal']) and not has_two_ounce_outer_stackup(board_path):
            routing_errors.append('thermal contract: required 2 oz outer copper stackup is absent')
        for net, specs in thermal_groups.items():
            try:
                thermal.append(audit_thermal_ground(str(board_path), specs, gnd_name=net))
            except ValueError as exc:
                routing_errors.append(f'thermal contract: {exc}')

    return dict(bounds_mm=box, terminals=terminals, local_distances=distances, thermal=thermal,
                placement_errors=placement_errors, routing_errors=routing_errors,
                ok=not (placement_errors or routing_errors))
