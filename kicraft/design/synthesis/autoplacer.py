"""Emit `<PROJECT>_autoplacer.json` from architecture + BOM slots.

Straight serialization of the state into the schema KiCraft already reads
(see `docs/kicraft_schematic_prompt.md` §4 and the existing
`LLUPS_autoplacer.json` for shape).

When the architecture contains library-backed sheets, the synthesis
stage passes in the merged library fragments and a ``library_leaves``
map; both flow into the emitted JSON.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from ..models import Architecture, BOM, USBRoutingContract

# Edge-mount connector footprint families that mate off-board and therefore
# belong at a board edge. Matched (fnmatch, case-insensitive) against a
# BomPart.footprint "Library:Name". When such a connector has no
# component_zone, synthesis injects {edge: DEFAULT_EDGE_CONNECTOR_ZONE} so the
# composer pins it to the board edge even if the BOM stage didn't say so.
# Pure name match; orientation is resolved downstream (detect_opening_direction
# + _best_rotation_for_edge). See .agents/skills/kicraft/stages/bom.md.
DEFAULT_EDGE_CONNECTOR_ZONE = "bottom"
_EDGE_CONNECTOR_FOOTPRINT_PATTERNS = (
    "*usb_c_receptacle*",
    "*usb_c_plug*",
    "*usb_a_*",
    "*usb_b_*",
    "*usb-c*",  # vendored easyeda equivalents, e.g. USB-C_SMD-TYPE-C-31-M-12
    "*type-c*",
    "*barreljack*",
    "*barrel_jack*",
    "*dc-in-th*",  # vendored easyeda barrel jacks, e.g. DC-IN-TH_DC005-5.5-2.1
    # Screw terminals: 90-degree wire-entry blocks that MUST face a board
    # edge (KC-YJ7Q69 shipped with the wire mouths parallel to the edge; the
    # facing gate only covers ZONED refs, so the zone must never depend on
    # the BOM stage remembering to set one).
    "*screw-terminal*",
    "*wj126v*",
    "*terminal_block*",
    "*terminalblock*",
)


def _edge_connector_zone_injections(
    parts: Iterable[tuple[str, str]],
    existing: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Edge zones to inject for edge-mount connectors that lack one.

    Returns ``{ref: {"edge": DEFAULT_EDGE_CONNECTOR_ZONE}}`` for every
    ``(ref, footprint)`` whose footprint matches an edge-mount family and whose
    ref is not already in ``existing``. Defense-in-depth so an off-board
    connector can't float when the LLM forgot to zone it.
    """
    out: dict[str, dict[str, str]] = {}
    for ref, footprint in parts:
        if ref in existing:
            continue
        fp = (footprint or "").lower()
        if any(fnmatch(fp, pat) for pat in _EDGE_CONNECTOR_FOOTPRINT_PATTERNS):
            out[ref] = {"edge": DEFAULT_EDGE_CONNECTOR_ZONE}
    return out

_ALL_CONNECTORS_ONE_EDGE = re.compile(
    r"\ball\s+(?:the\s+)?connectors\b[^.;]{0,80}\b(?:on|along|at)\s+"
    r"(?:the\s+)?(?:one|same|single)\s+(?:board\s+)?edge\b",
    re.IGNORECASE,
)


def _same_edge_connector_constraint(constraints: Iterable[str]) -> bool:
    """Recognize an explicit positive constraint, never model-authored assumptions."""
    for constraint in constraints:
        text = str(constraint)
        for match in _ALL_CONNECTORS_ONE_EDGE.finditer(text):
            prefix = re.split(r"[.;]", text[:match.start()])[-1]
            if not re.search(r"\b(?:not|never|without|avoid)\b", prefix, re.IGNORECASE):
                return True
    return False


def required_same_edge_connector_refs(intent, bom: BOM) -> tuple[str, ...] | None:
    """Return all physical connector refs for the explicit original constraint."""
    if intent is None or not _same_edge_connector_constraint(intent.constraints):
        return None
    from kicraft.design.part_identity import physical_inventory_record

    refs = []
    for part in bom.parts:
        record = physical_inventory_record(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint)
        features = record.physical_features if record is not None else ()
        if (re.fullmatch(r"J[0-9]+", part.ref) or any(
            feature in {"connector", "header", "pin-header", "screw-terminal", "terminal-block"}
            or feature.endswith("-connector") for feature in features
        )):
            refs.append(part.ref)
    return tuple(sorted(refs))


def _same_edge_connector_zones(refs, component_zones, placement):
    """Zone every connector named by the original all-one-edge contract."""
    if not refs:
        raise ValueError("all-connectors-one-edge constraint has no connector references")
    explicit = {
        ref: spec for ref, spec in (getattr(placement, "component_zones", None) or {}).items()
        if ref in refs
    }
    if any("corner" in spec or "zone" in spec for spec in explicit.values()):
        raise ValueError("all-connectors-one-edge conflicts with an explicit connector zone")
    explicit_edges = {spec["edge"] for spec in explicit.values() if "edge" in spec}
    if len(explicit_edges) > 1:
        raise ValueError("all-connectors-one-edge conflicts with explicit connector edges")
    edge = next(iter(explicit_edges), DEFAULT_EDGE_CONNECTOR_ZONE)
    for ref in refs:
        # The hard original brief takes precedence over model-authored hints.
        old = component_zones.get(ref, {})
        component_zones[ref] = {"edge": edge, **({"rotation": old["rotation"]} if "rotation" in old else {})}
    return {"edge": edge, "refs": list(refs)}


def usb_routing_contracts(architecture: Architecture, bom: BOM):
    """Compile reviewed USB recipe roles against canonical ownership and wiring.

    A saved BOM built with an older recipe expansion is deliberately rejected:
    changing only the board-side net names would lose schematic custody.
    """
    from kicraft.design.models import PinEndpoint, USBPairSegment
    from kicraft.design.recipe_versions import RP2040_PINNED_RECIPE
    from kicraft.design.recipes.registry import expand_recipe, get_recipe
    from kicraft.design.recipes.wave_a_mcus import STM32F103_USB_PINS
    from kicraft.design.usb_identity import (
        DATA_PORTS, DEVICE_RECIPE, canonical_usb_pair, canonicalize_usb_identity,
        native_usb_pins, usb_error, usb_router_base,
    )

    mcu_pins = native_usb_pins()

    def refusal(selection, detail, *, peer=None, segment=None, endpoints=None, nets=None,
                code="usb_contract_compiler_invariant"):
        p, n = nets or (selection.port_bindings.get("usb_dp"), selection.port_bindings.get("usb_dm"))
        return usb_error(
            f"{selection.instance}: {detail}", code=code, instance=selection.instance,
            peer_instance=peer.instance if peer else None, recipe=selection.recipe,
            requirement_id=next(iter(selection.requirement_ids), None), segment=segment,
            positive_net=p, negative_net=n, endpoints=endpoints,
        )

    def targets(selection, role):
        rules = [r for r in get_recipe(selection.recipe).placement_constraints
                 if r.kind == "usb_differential_pair" and r.role == role]
        keys = {"impedance_ohm", "impedance_tolerance", "max_skew_mm", "max_layer_transitions"}
        if len(rules) != 1 or set(rules[0].parameters) != keys:
            raise refusal(selection, "missing reviewed USB routing targets")
        return rules[0].parameters
    actual: dict[tuple[str, str], list[str]] = {}
    endpoints_by_net: dict[str, list[tuple[str, str]]] = {}
    for connection in bom.connections:
        for ep in connection.endpoints:
            coord = (ep.ref, ep.pin)
            actual.setdefault(coord, []).append(connection.net_name)
            endpoints_by_net.setdefault(connection.net_name, []).append(coord)

    used_members = set()

    def prove_segment(selection, name, pf, pt, nf, nt, *, peer=None, branches=()):
        pn, nn = pf[0][1], nf[0][1]
        endpoints = [ep for ep, _ in (*pf, *pt, *nf, *nt)]
        endpoints.extend(ep for ep, _ in branches)

        def fail(detail):
            return refusal(selection, detail, peer=peer, segment=name, endpoints=endpoints,
                           nets=(pn, nn))

        if (any(net != pn for _, net in (*pf, *pt))
                or any(net != nn for _, net in (*nf, *nt)) or pn == nn):
            raise fail(f"swapped or broken USB {name} wiring")
        if not canonical_usb_pair(pn, nn):
            raise fail("USB pair names require matching _DP/_DM suffixes")
        router_base = usb_router_base(pn)
        if (used_members.intersection((pn, nn)) or
                any(usb_router_base(net) == router_base for net in endpoints_by_net.keys() - {pn, nn})):
            raise fail("USB pair shares a router identity with another conductor")
        for net, rows in ((pn, (*pf, *pt)), (nn, (*nf, *nt))):
            expected_contacts = [(ep.ref, ep.pin) for ep, _ in rows]
            expected_contacts.extend((ep.ref, ep.pin) for ep, branch in branches if branch == net)
            if sorted(endpoints_by_net[net]) != sorted(expected_contacts):
                raise fail(f"USB {name} has unrelated or duplicate contacts on {net}")
        used_members.update((pn, nn))
        return USBPairSegment(
            id=name, positive_net=pn, negative_net=nn,
            positive_from=[ep for ep, _ in pf], positive_to=[ep for ep, _ in pt],
            negative_from=[ep for ep, _ in nf], negative_to=[ep for ep, _ in nt],
        )

    def materialize(selection):
        manifest = [m for m in bom.recipe_ownership
                    if (m.recipe, m.instance) == (selection.recipe, selection.instance)]
        if (len(manifest) != 1 or manifest[0].port_bindings != selection.port_bindings
                or set(manifest[0].requirement_ids) != set(selection.requirement_ids)):
            raise refusal(selection, "USB recipe ownership missing or changed")
        manifest = manifest[0]
        try:
            expected = expand_recipe(selection)
        except ValueError as exc:
            raise refusal(selection, f"USB recipe could not prove its fixed pins: {exc}") from exc
        parts = [p for p in bom.parts if p.recipe_id == selection.recipe
                 and p.recipe_instance == selection.instance and p.resolution_source == "recipe"]
        if {p.ref for p in parts} != set(manifest.refs):
            raise refusal(selection, "USB component ownership changed")

        def key(p):
            match = re.fullmatch(r"([A-Z]+)([0-9]+)", p.ref)
            if not match:
                raise refusal(selection, f"invalid recipe reference {p.ref}")
            return match.group(1), int(match.group(2))

        roles = {}
        canonical = {}
        for part in parts:
            roles.setdefault(part.recipe_role, []).append(part)
        for part in expected.parts:
            canonical.setdefault(part.recipe_role, []).append(part)
        for members in roles.values():
            members.sort(key=key)
        for members in canonical.values():
            members.sort(key=key)
        expected_pins = {(p.ref, p.pin): p.net for p in expected.ownership.pins}
        owned = {(p.ref, p.pin): p for p in manifest.pins}
        if len(owned) != len(manifest.pins):
            raise refusal(selection, "duplicate USB recipe pin ownership")

        def pin(role, number, index=0):
            members, originals = roles.get(role, []), canonical.get(role, [])
            if len(members) != len(originals) or index >= len(members):
                raise refusal(selection, f"USB role {role} missing or ambiguous")
            part, original = members[index], originals[index]
            if (part.value, part.symbol, part.footprint, part.mpn) != (
                    original.value, original.symbol, original.footprint, original.mpn):
                raise refusal(selection, f"USB role {role} identity changed",
                              endpoints=[PinEndpoint(ref=part.ref, pin=number)])
            net = expected_pins.get((original.ref, number))
            owner = owned.get((part.ref, number))
            if (not net or owner is None or owner.owner != "recipe"
                    or owner.owner_id != selection.recipe or owner.net != net
                    or (owner.requirement_id not in selection.requirement_ids
                        if selection.requirement_ids else owner.requirement_id is not None)
                    or actual.get((part.ref, number)) != [net]):
                raise refusal(selection, f"USB pin {part.ref}.{number} is not canonical",
                              endpoints=[PinEndpoint(ref=part.ref, pin=number)])
            return PinEndpoint(ref=part.ref, pin=number), net
        return pin

    connectors = [s for s in architecture.recipe_selections if s.recipe == DEVICE_RECIPE]
    devices = [s for s in architecture.recipe_selections if s.recipe in mcu_pins
               and {"usb_dp", "usb_dm"}.intersection(s.port_bindings)]
    if isinstance(architecture, Architecture) and architecture.requirements:
        # Editable binding problems must be proven against requirements, not
        # inferred from a selection or a locked pin that the compiler owns.
        canonicalize_usb_identity(architecture.model_copy(update={"recipe_selections": []}))
        requirements = {row.id: row for row in architecture.requirements}
        selected_connectors = {req for row in connectors for req in row.requirement_ids}
        for req in requirements.values():
            if req.family == "usb-c-usb2-device" and req.id not in selected_connectors:
                raise usb_error(
                    f"{req.id}: missing reviewed USB recipe selection",
                    instance=req.id, recipe=DEVICE_RECIPE, requirement_id=req.id,
                    positive_net=req.ports.get("usb_dp"), negative_net=req.ports.get("usb_dm"),
                    code="usb_contract_compiler_invariant",
                )
        for selection in (*connectors, *devices):
            owners = [requirements[key] for key in selection.requirement_ids if key in requirements]
            if len(owners) != 1 or any(
                owners[0].ports.get(key) != selection.port_bindings.get(key)
                for key in (*DATA_PORTS, "gnd")
            ):
                raise refusal(selection, "USB selection conflicts with its committed requirement")
    result = []
    for connector in connectors:
        bindings = connector.port_bindings
        p, n = bindings.get("usb_dp"), bindings.get("usb_dm")
        if not p or not n:
            raise refusal(connector, "USB data edge needs both usb_dp and usb_dm",
                          code="incomplete_usb_edge")
        matches = [s for s in devices
                   if {p, n}.intersection(s.port_bindings.get(k) for k in ("usb_dp", "usb_dm"))]
        if not matches:
            raise refusal(connector, "no reviewed USB device with matching polarity",
                          code="usb_contract_binding_mismatch")
        if len(matches) != 1:
            raise refusal(connector, "ambiguous USB device", code="usb_contract_binding_mismatch")
        device = matches[0]
        if (p, n) != (device.port_bindings.get("usb_dp"), device.port_bindings.get("usb_dm")) or p == n:
            raise refusal(connector, "no reviewed USB device with matching polarity", peer=device,
                          code="usb_contract_binding_mismatch")
        if bindings.get("gnd") != device.port_bindings.get("gnd") or not bindings.get("gnd"):
            raise refusal(connector, "USB reference mismatch", peer=device,
                          code="usb_contract_binding_mismatch")
        c, d = materialize(connector), materialize(device)
        if c("esd", "2")[1] != bindings["gnd"]:
            raise refusal(connector, "USB ESD reference mismatch", peer=device)
        if not canonical_usb_pair(p, n):
            raise refusal(connector, "USB pair names require matching _DP/_DM suffixes; "
                          "reconstruct from architecture, then regenerate BOM and wiring",
                          peer=device, segment="connector_mcu_series",
                          code="usb_contract_rebuild_required")
        segments = []

        def segment(name, pf, pt, nf, nt, *, branches=()):
            segments.append(prove_segment(
                connector, name, pf, pt, nf, nt, peer=device, branches=branches,
            ))

        segment("connector_esd", [c("connector", "A6"), c("connector", "B6")],
                [c("esd", "3")], [c("connector", "A7"), c("connector", "B7")],
                [c("esd", "1")])
        if connector.parameters.get(
            "series_resistors", get_recipe(connector.recipe).parameter_defaults["series_resistors"],
        ):
            segment("esd_connector_series", [c("esd", "4")], [c("usb_series", "1", 1)],
                    [c("esd", "6")], [c("usb_series", "1", 0)])
            positive, negative = c("usb_series", "2", 1), c("usb_series", "2", 0)
        else:
            positive, negative = c("esd", "4"), c("esd", "6")
        dm_pin, dp_pin = mcu_pins[device.recipe]
        if device.recipe in STM32F103_USB_PINS:
            # The published STM32F103 circuit places its D+ attach pull-up on
            # the PHY side. Admit only that recipe-owned branch, including its
            # fixed power connection; any additional contact still fails proof.
            attach = d("usb_attach_pullup", "2")
            if (attach[1] != p
                    or d("usb_attach_pullup", "1")[1] != device.port_bindings.get("vdd")):
                raise refusal(connector, "STM32F103 USB attach pull-up wiring changed", peer=device)
            segment("connector_mcu", [positive], [d("mcu", dp_pin)],
                    [negative], [d("mcu", dm_pin)], branches=(attach,))
        else:
            # The pinned castellated module exposes the public half after ESD.
            branches = (d("cast_right", "1", 16), d("cast_right", "1", 15)) if (
                device.recipe == RP2040_PINNED_RECIPE
            ) else ()
            segment("connector_mcu_series", [positive], [d("usb_dp_series", "2")],
                    [negative], [d("usb_dm_series", "2")], branches=branches)
            segment("series_mcu", [d("usb_dp_series", "1")], [d("mcu", dp_pin)],
                    [d("usb_dm_series", "1")], [d("mcu", dm_pin)])
        result.append(USBRoutingContract(id=f"{connector.instance}:{device.instance}",
                                         segments=segments, reference_net=bindings["gnd"],
                                         **targets(device, "mcu")))
    bridge_pins = {
        "ch340c-usb-uart@2": ("5", "6"),
        "cp2102n-usb-uart@2": ("4", "5"),
    }
    for bridge in architecture.recipe_selections:
        if bridge.recipe not in bridge_pins:
            continue
        c = materialize(bridge)
        reference = bridge.port_bindings.get("gnd")
        if not reference or c("esd", "2")[1] != reference:
            raise refusal(bridge, "USB ESD reference mismatch")
        positive_pin, negative_pin = bridge_pins[bridge.recipe]
        segments = []
        for name, pf, pt, nf, nt in (
            ("connector_esd", [c("connector", "A6"), c("connector", "B6")],
             [c("esd", "3")], [c("connector", "A7"), c("connector", "B7")],
             [c("esd", "1")]),
            ("esd_bridge", [c("esd", "4")], [c("bridge", positive_pin)],
             [c("esd", "6")], [c("bridge", negative_pin)]),
        ):
            segments.append(prove_segment(bridge, name, pf, pt, nf, nt))
        result.append(USBRoutingContract(id=bridge.instance, segments=segments,
                                         reference_net=reference, **targets(bridge, "bridge")))
    return result


def _usb_local_placement(contracts):
    """Compile proven USB endpoints into existing pad-local placement contracts."""
    result = []
    for contract in contracts:
        for segment in contract.segments:
            if segment.id == "connector_esd":
                pf, nf = segment.positive_from, segment.negative_from
                pt, nt = segment.positive_to, segment.negative_to
                if (len({p.ref for p in pf + nf}) != 1
                        or len(pt) != 1 or len(nt) != 1 or pt[0].ref != nt[0].ref):
                    raise ValueError(f"{contract.id}: invalid USB connector/ESD placement endpoints")
                result.append({
                    "owner_ref": pf[0].ref, "bypass_ref": pt[0].ref,
                    "pin_pairs": [[pf[0].pin, pt[0].pin], [nf[0].pin, nt[0].pin]],
                    "max_distance_mm": 3.0,
                })
            elif segment.id in {"series_mcu", "esd_connector_series"}:
                for source, target in ((segment.positive_from, segment.positive_to),
                                       (segment.negative_from, segment.negative_to)):
                    if len(source) != 1 or len(target) != 1:
                        raise ValueError(f"{contract.id}: invalid USB series placement endpoints")
                    # A series resistor is the local member, not the anchor.
                    anchor, member = ((target[0], source[0]) if segment.id == "series_mcu"
                                      else (source[0], target[0]))
                    result.append({"owner_ref": anchor.ref, "bypass_ref": member.ref,
                                   "pin_pairs": [[anchor.pin, member.pin]],
                                   "max_distance_mm": 3.0})
    return result


def _recipe_local_bypasses(architecture: Architecture, bom: BOM) -> list[dict]:
    """Resolve reviewed recipe pin contracts from selection, manifest and wiring."""
    from kicraft.design.recipes.registry import expand_recipe, get_recipe
    from kicraft.design.recipes.wave_c_interfaces import WS2812_OUTPUT, ws2812_output_definition

    actual = {}
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            actual.setdefault((endpoint.ref, endpoint.pin), []).append(connection.net_name)
    result = []
    for selection in architecture.recipe_selections:
        try:
            definition = get_recipe(selection.recipe)
        except (KeyError, ValueError):
            continue
        if definition.recipe == WS2812_OUTPUT.recipe:
            definition = ws2812_output_definition(
                selection.parameters.get("quantity", definition.parameter_defaults["quantity"]),
                export_data_out="data_out" in selection.port_bindings,
            )
        rules = [r for r in definition.placement_constraints
                 if r.kind in ("owned_bypass", "owned_pin_local")]
        if not rules:
            continue
        manifests = [m for m in bom.recipe_ownership
                     if m.recipe == selection.recipe and m.instance == selection.instance]
        if len(manifests) != 1:
            raise ValueError(f"{selection.instance}: missing canonical bypass recipe ownership")
        manifest = manifests[0]
        if (manifest.port_bindings != selection.port_bindings or
                set(manifest.requirement_ids) != set(selection.requirement_ids)):
            raise ValueError(f"{selection.instance}: bypass recipe ownership bindings mismatch")
        parts = [p for p in bom.parts if p.recipe_id == selection.recipe
                 and p.recipe_instance == selection.instance and p.resolution_source == "recipe"]
        if {p.ref for p in parts} != set(manifest.refs):
            raise ValueError(f"{selection.instance}: bypass recipe component ownership mismatch")
        # Re-expand the selected recipe through the producer, not the saved
        # manifest: internal nets are instance-scoped by that same producer.
        canonical = expand_recipe(selection)
        def ref_key(part):
            prefix = part.ref.rstrip("0123456789")
            return prefix, int(part.ref[len(prefix):] or 0)

        canonical_roles = {}
        for part in canonical.parts:
            canonical_roles.setdefault(part.recipe_role, []).append(part)
        for members in canonical_roles.values():
            members.sort(key=ref_key)
        canonical_pins = {(p.ref, p.pin): p.net for p in canonical.ownership.pins}
        ports = {port.name: port for port in definition.ports}
        declared_nets = set(ports) | set(definition.internal_nets)
        def role_part(role, index=None):
            groups = [g for g in definition.parts if g.role == role]
            members = sorted((p for p in parts if p.recipe_role == role), key=ref_key)
            canonical_members = canonical_roles.get(role, [])
            if (len(groups) != 1 or len(members) != groups[0].quantity
                    or len(canonical_members) != groups[0].quantity):
                raise ValueError(f"{selection.instance}: ambiguous recipe role {role}")
            if index is None:
                if len(members) != 1:
                    raise ValueError(f"{selection.instance}: ambiguous recipe role {role}")
                index = 0
            if not isinstance(index, int) or not 0 <= index < len(members):
                raise ValueError(f"{selection.instance}: invalid recipe role index {role}")
            part = members[index]
            group = groups[0]
            if (part.value, part.symbol, part.footprint, part.mpn) != (
                    group.value, group.symbol, group.footprint, group.mpn):
                raise ValueError(f"{selection.instance}: altered recipe role {role}")
            return part

        def canonical_ref(part):
            members = sorted((p for p in parts if p.recipe_role == part.recipe_role), key=ref_key)
            return canonical_roles[part.recipe_role][members.index(part)].ref

        def role_index(part):
            return sorted((p for p in parts if p.recipe_role == part.recipe_role),
                          key=ref_key).index(part)

        def prove_pin(part, number):
            net = canonical_pins.get((canonical_ref(part), number))
            rows = [p for p in manifest.pins if (p.ref, p.pin) == (part.ref, number)]
            if (len(rows) != 1 or not net or rows[0].owner != "recipe"
                    or rows[0].owner_id != selection.recipe
                    or (rows[0].requirement_id not in selection.requirement_ids
                        if selection.requirement_ids else rows[0].requirement_id is not None)
                    or rows[0].net != net or actual.get((part.ref, number)) != [net]):
                raise ValueError(f"{selection.instance}: unproven local pin {part.ref}.{number}")
            return net

        for rule in rules:
            owner = role_part(str(rule.parameters["anchor_role"]), rule.parameters.get("anchor_index"))
            if rule.kind == "owned_pin_local":
                member = role_part(str(rule.role), rule.parameters.get("member_index"))
                pairs = []
                declared_pairs = [(rule.parameters["owner_pin"], rule.parameters["member_pin"])]
                if "return_owner_pin" in rule.parameters or "return_member_pin" in rule.parameters:
                    declared_pairs.append((rule.parameters["return_owner_pin"],
                                           rule.parameters["return_member_pin"]))
                for pair in declared_pairs:
                    owner_pin, member_pin = str(pair[0]), str(pair[1])
                    owner_rows = [p for p in definition.pins if p.role == owner.recipe_role
                                  and p.index == role_index(owner) and str(p.pin) == owner_pin]
                    member_rows = [p for p in definition.pins if p.role == member.recipe_role
                                   and p.index == role_index(member) and str(p.pin) == member_pin]
                    if (len(owner_rows) != 1 or len(member_rows) != 1
                            or owner_rows[0].net != member_rows[0].net):
                        raise ValueError(f"{selection.instance}: invalid local pin pair")
                    logical = owner_rows[0].net
                    if logical not in declared_nets:
                        raise ValueError(f"{selection.instance}: unknown local net {logical}")
                    if prove_pin(owner, owner_pin) != prove_pin(member, member_pin):
                        raise ValueError(f"{selection.instance}: mismatched local pin pair")
                    pairs.append([owner_pin, member_pin])
                if not 1 <= len(pairs) <= 2:
                    raise ValueError(f"{selection.instance}: local contract requires one or two pin pairs")
                spec = {"owner_ref": owner.ref, "bypass_ref": member.ref,
                        "pin_pairs": pairs, "max_distance_mm": float(rule.parameters["max_mm"])}
                plane_keys = ("plane_owner_pin", "plane_member_pin", "plane_net", "max_plane_via_mm")
                if any(key in rule.parameters for key in (*plane_keys, "plane_owner_role", "plane_owner_index")):
                    if not all(key in rule.parameters for key in plane_keys):
                        raise ValueError(f"{selection.instance}: incomplete ground return")
                    plane_owner = owner
                    if "plane_owner_role" in rule.parameters or "plane_owner_index" in rule.parameters:
                        plane_owner = role_part(
                            str(rule.parameters.get("plane_owner_role", owner.recipe_role)),
                            rule.parameters.get("plane_owner_index"),
                        )
                    owner_pin = str(rule.parameters["plane_owner_pin"])
                    member_pin = str(rule.parameters["plane_member_pin"])
                    logical = str(rule.parameters["plane_net"])
                    owner_rows = [p for p in definition.pins if p.role == plane_owner.recipe_role
                                  and p.index == role_index(plane_owner) and str(p.pin) == owner_pin]
                    member_rows = [p for p in definition.pins if p.role == member.recipe_role
                                   and p.index == role_index(member) and str(p.pin) == member_pin]
                    if (logical not in declared_nets or len(owner_rows) != 1
                            or len(member_rows) != 1 or owner_rows[0].net != logical
                            or member_rows[0].net != logical):
                        raise ValueError(f"{selection.instance}: invalid ground return pins")
                    net = prove_pin(plane_owner, owner_pin)
                    if prove_pin(member, member_pin) != net:
                        raise ValueError(f"{selection.instance}: mismatched ground return")
                    distance = float(rule.parameters["max_plane_via_mm"])
                    if distance <= 0:
                        raise ValueError(f"{selection.instance}: invalid ground return distance")
                    spec["ground_return"] = {"owner_ref": plane_owner.ref, "owner_pin": owner_pin,
                                             "member_pin": member_pin, "net": net,
                                             "max_via_distance_mm": distance}
                if "max_route_length_mm" in rule.parameters:
                    spec["max_route_length_mm"] = float(rule.parameters["max_route_length_mm"])
                    spec["min_route_width_mm"] = float(rule.parameters.get("min_route_width_mm", 0.5))
                if rule.parameters.get("current_carrying"):
                    spec["current_carrying_net"] = actual[(owner.ref, pairs[0][0])][0]
                    if "min_net_width_mm" in rule.parameters:
                        spec["min_net_width_mm"] = float(rule.parameters["min_net_width_mm"])
                result.append(spec)
                continue
            cap = role_part(str(rule.role), rule.parameters.get("member_index"))
            power, ground = str(rule.parameters["power_net"]), str(rule.parameters["ground_net"])

            def pin_numbers(role, logical, index=None):
                return [str(p.pin) for p in definition.pins
                        if p.role == role and p.net == logical
                        and (index is None or p.index == index)]

            op = pin_numbers(owner.recipe_role, power, role_index(owner))
            if "anchor_power_pin" in rule.parameters:
                requested = str(rule.parameters["anchor_power_pin"])
                if requested not in op:
                    raise ValueError(f"{selection.instance}: invalid qualified bypass pin")
                op = [requested]
            og = pin_numbers(owner.recipe_role, ground, role_index(owner))
            cp = pin_numbers(cap.recipe_role, power, role_index(cap))
            cg = pin_numbers(cap.recipe_role, ground, role_index(cap))
            if len(op) != 1 or not og or len(cp) != 1 or len(cg) != 1:
                raise ValueError(f"{selection.instance}: invalid reviewed bypass pins")
            for ref, numbers, logical in ((owner.ref, op, power), (owner.ref, og, ground),
                                           (cap.ref, cp, power), (cap.ref, cg, ground)):
                if logical not in declared_nets:
                    raise ValueError(f"{selection.instance}: unknown bypass net {logical}")
                port = ports.get(logical)
                if (logical not in selection.port_bindings
                        and logical not in definition.internal_nets
                        and (port is None or not port.default_tie
                             or not selection.port_bindings.get(port.default_tie))):
                    raise ValueError(f"{selection.instance}: unbound bypass net {logical}")
                canonical_part_ref = canonical_ref(owner if ref == owner.ref else cap)
                for number in numbers:
                    net = canonical_pins.get((canonical_part_ref, number))
                    rows = [p for p in manifest.pins if (p.ref, p.pin) == (ref, number)]
                    row = rows[0] if len(rows) == 1 else None
                    if (not net or row is None or row.owner != "recipe"
                            or row.owner_id != selection.recipe
                            or (row.requirement_id not in selection.requirement_ids
                                if selection.requirement_ids else row.requirement_id is not None)
                            or row.net != net or actual.get((ref, number)) != [net]):
                        raise ValueError(f"{selection.instance}: unproven bypass pin {ref}.{number}")
            spec = {
                "owner_ref": owner.ref, "bypass_ref": cap.ref,
                "power_pins": [op[0], cp[0]], "ground_pins": [og, cg[0]],
                "max_distance_mm": float(rule.parameters["max_mm"]),
            }
            if "max_route_length_mm" in rule.parameters:
                spec["max_route_length_mm"] = float(rule.parameters["max_route_length_mm"])
                spec["min_route_width_mm"] = float(rule.parameters.get("min_route_width_mm", 0.5))
                if "route_anchor_role" in rule.parameters:
                    route_owner = role_part(str(rule.parameters["route_anchor_role"]))
                    route_pin = str(rule.parameters["route_anchor_pin"])
                    if route_pin not in pin_numbers(route_owner.recipe_role, power, role_index(route_owner)):
                        raise ValueError(f"{selection.instance}: invalid current-path anchor")
                    route_canonical_ref = canonical_ref(route_owner)
                    net = canonical_pins.get((route_canonical_ref, route_pin))
                    rows = [p for p in manifest.pins
                            if (p.ref, p.pin) == (route_owner.ref, route_pin)]
                    if (len(rows) != 1 or not net or rows[0].owner != "recipe"
                            or rows[0].owner_id != selection.recipe
                            or (rows[0].requirement_id not in selection.requirement_ids
                                if selection.requirement_ids else rows[0].requirement_id is not None)
                            or rows[0].net != net or actual.get((route_owner.ref, route_pin)) != [net]
                            or actual.get((cap.ref, cp[0])) != [net]):
                        raise ValueError(f"{selection.instance}: unproven current-path anchor")
                    spec["route_anchor_ref"] = route_owner.ref
                    spec["route_anchor_pin"] = route_pin
            result.append(spec)
    return result


def canonical_recipe_thermal_requirements(architecture: Architecture, bom: BOM) -> list[dict]:
    """Rebuild thermal requirements from selected recipes and proven BOM wiring."""
    from kicraft.design.recipes.registry import expand_recipe, get_recipe

    actual = {}
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            actual.setdefault((endpoint.ref, endpoint.pin), []).append(connection.net_name)
    result = []
    for selection in architecture.recipe_selections:
        definition = get_recipe(selection.recipe)
        rules = [rule for rule in definition.placement_constraints
                 if rule.kind == "thermal_current_path" and "outer_copper_oz" in rule.parameters]
        if not rules:
            continue
        manifests = [m for m in bom.recipe_ownership
                     if m.recipe == selection.recipe and m.instance == selection.instance]
        if len(manifests) != 1:
            raise ValueError(f"{selection.instance}: missing canonical thermal recipe ownership")
        manifest = manifests[0]
        if (manifest.port_bindings != selection.port_bindings
                or set(manifest.requirement_ids) != set(selection.requirement_ids)):
            raise ValueError(f"{selection.instance}: thermal ownership bindings mismatch")
        parts = [p for p in bom.parts if p.recipe_id == selection.recipe
                 and p.recipe_instance == selection.instance and p.resolution_source == "recipe"]
        if {p.ref for p in parts} != set(manifest.refs):
            raise ValueError(f"{selection.instance}: thermal component ownership mismatch")
        canonical = expand_recipe(selection)
        canonical_roles = {p.recipe_role: p.ref for p in canonical.parts}
        canonical_pins = {(p.ref, p.pin): p.net for p in canonical.ownership.pins}
        for rule in rules:
            groups = [group for group in definition.parts if group.role == rule.role]
            owners = [p for p in parts if p.recipe_role == rule.role]
            if len(groups) != 1 or groups[0].quantity != 1 or len(owners) != 1:
                raise ValueError(f"{selection.instance}: ambiguous thermal owner")
            owner, group = owners[0], groups[0]
            if (owner.value, owner.symbol, owner.footprint, owner.mpn) != (
                    group.value, group.symbol, group.footprint, group.mpn):
                raise ValueError(f"{selection.instance}: altered thermal recipe role {rule.role}")
            ground_pins = [str(p.pin) for p in definition.pins
                           if p.role == rule.role and p.net == "gnd"]
            if not ground_pins:
                raise ValueError(f"{selection.instance}: thermal owner has no declared ground pins")
            for number in ground_pins:
                net = canonical_pins.get((canonical_roles.get(rule.role), number))
                rows = [p for p in manifest.pins if (p.ref, p.pin) == (owner.ref, number)]
                if (len(rows) != 1 or not net or rows[0].owner != "recipe"
                        or rows[0].owner_id != selection.recipe
                        or (rows[0].requirement_id not in selection.requirement_ids
                            if selection.requirement_ids else rows[0].requirement_id is not None)
                        or rows[0].net != net or actual.get((owner.ref, number)) != [net]):
                    raise ValueError(f"{selection.instance}: unproven thermal ground pin {owner.ref}.{number}")
            result.append({
                "owner_ref": owner.ref,
                "ground_pins": ground_pins,
                "outer_copper_oz": float(rule.parameters["outer_copper_oz"]),
                "ground_layers": (["F.Cu", "B.Cu"]
                                  if rule.parameters.get("dual_layer_ground") else []),
                "local_radius_mm": float(rule.parameters["local_radius_mm"]),
                "minimum_local_ground_area_mm2": float(
                    rule.parameters["minimum_local_ground_area_mm2"]),
                "connected_ground_spreading": True,
            })
    return result


def _reverse_protection_input_breakouts(architecture: Architecture, bom: BOM) -> list[dict]:
    """Give the reviewed PMOS drain a way out before its source route can cage it."""
    from kicraft.design.recipes.wave_b_power import REVERSE_POLARITY_PMOS

    from .kicad_pro import POWER_NETCLASS

    parts = {part.ref: part for part in bom.parts}
    mosfet = next(group for group in REVERSE_POLARITY_PMOS.parts if group.role == "mosfet")
    result = []
    for owner in bom.recipe_ownership:
        if owner.recipe != REVERSE_POLARITY_PMOS.recipe:
            continue
        net = owner.port_bindings.get("input")
        if net not in architecture.power_nets:
            continue
        for ref in owner.refs:
            part = parts[ref]
            if (part.recipe_instance != owner.instance or part.recipe_id != owner.recipe
                    or part.recipe_role != "mosfet"
                    or (part.mpn, part.footprint) != (mosfet.mpn, mosfet.footprint)):
                continue
            # The middle outer drain pad of this land pattern has an outward
            # full-width launch. A speculative via can fail the dangling gate
            # if the parent completes the connection on the same face.
            if not any(pin.ref == ref and pin.pin == "7" and pin.net == net
                       for pin in owner.pins):
                continue
            local = {connection.net_name for connection in bom.connections
                     if any(ep.ref == ref and ep.pin == "7" for ep in connection.endpoints)}
            if local == {net} and any(
                connection.net_name == net
                and any(parts[ep.ref].sheet != part.sheet for ep in connection.endpoints)
                for connection in bom.connections
            ):
                result.append({"ref": ref, "pad": "7", "length_mm": 1.25,
                               "width_mm": POWER_NETCLASS["track_width"],
                               "layer": "B.Cu" if part.side == "back" else "F.Cu"})
    return result


def canonical_silk_label_reservations(architecture: Architecture, bom: BOM, intent=None,
                                      project_root=None) -> dict:
    """Compile conservative placement envelopes from owned required content."""
    from .interface_facts import reviewed_interface_facts
    from ..models import ConversationState

    facts = reviewed_interface_facts(ConversationState(
        architecture=architecture, bom=bom, intent=intent), project_root)
    return {
        fact["ref"]: {
            "text": "\n".join(fact["lines"]),
            "pin_texts": [pin["text"] for pin in fact["pins"]],
        }
        for fact in facts
    }


def write_autoplacer_json(
    project_dir: Path,
    project_stem: str,
    architecture: Architecture,
    bom: BOM,
    *,
    usb_contracts: tuple[USBRoutingContract, ...] | list[USBRoutingContract] = (),
    usb_stack_profile: str | None = None,
    library_fragments: dict[str, Any] | None = None,
    library_leaves: dict[str, dict[str, Any]] | None = None,
    placement=None,
    form_factor=None,
    intent=None,
) -> Path:
    """Write `<project_stem>_autoplacer.json` to project_dir. Returns the path.

    Merge precedence, lowest to highest: library fragments < the BOM's
    LLM-derived hints < the user's ``placement`` section. The generated
    file is a build artifact: hand edits are overwritten on the next
    synthesis, so durable user rules belong in ``state.placement``.

    Args:
        library_fragments: dict already merged from every library leaf's
            ``autoplacer_fragment.json`` (renumbered). Keys like
            ``ic_groups``, ``thermal_refs`` are unioned with the
            project's BOM-derived values.
        library_leaves: ``{sheet_name: InstalledLeaf.to_library_leaves_entry()}``
            written as a top-level audit record.
        placement: the state's ``PlacementSection`` (user rules) or None.
            Rules naming refs the BOM no longer carries are dropped with
            a warning (parts churn across BOM re-runs; a stale rule must
            not fail the §9.6 named-refs check).
    """
    out = project_dir / f"{project_stem}_autoplacer.json"
    body: dict[str, object] = {
        "project_name": project_stem,
        "pcb_file": f"{project_stem}.kicad_pcb",
        "power_nets": sorted(set(architecture.power_nets)),
    }
    if architecture.bench_power_contract is not None:
        from .bench_power import bench_power_copper_refs

        body["bench_power_copper_refs"] = bench_power_copper_refs(architecture, bom)
        body["bench_power_contract"] = architecture.bench_power_contract.model_dump(mode="json")
    from kicraft.design.reviewed_beacon import board_geometry
    from .ornament_geometry import approved_geometry

    if geometry := approved_geometry(architecture, bom, form_factor):
        body["fixed_board"] = geometry
        # Gap between expanded assembly courtyards, including silk reservations.
        # The general solver's 2.5 mm routing allowance is not a fabrication rule.
        body["placement_clearance_mm"] = 0.4
    if geometry := board_geometry(architecture, bom, form_factor):
        body["fixed_board"] = geometry
        body["legality_clearance_mm"] = 0.2
        body["edge_margin_mm"] = 0.5
    reservations = canonical_silk_label_reservations(architecture, bom, intent, project_dir)
    if reservations:
        body["silk_label_reservations"] = reservations
    if usb_contracts:
        body["usb_routing_contracts"] = [
            contract.model_dump(mode="json") for contract in usb_contracts
        ]
    if usb_stack_profile is not None:
        body["usb_stack_profile"] = usb_stack_profile
    # Reconstruct compiler-owned constraints, rather than accepting candidate
    # metadata. The canonical check includes all roles and their wired nets.
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.synthesis.validation import _canonical_lowerer_refs
    from .rf_layout import corner_antennas

    rf_corners = {ref: spec["corner"] for ref, _, spec in corner_antennas(bom)}
    local_bypasses = []
    for requirement in architecture.requirements:
        try:
            artifact = lower_requirement(requirement)
        except ValueError:
            # Other requirements may be recipe-owned rather than realizable
            # by a registered lowerer. Do not change their export behavior.
            if any(p.resolution_source == "lowerer" and
                   p.lowering_requirement_id == requirement.id for p in bom.parts):
                raise
            continue
        if artifact is None:
            continue
        if artifact.lowerer_id == "a4988-carrier-socket@2" and any(
                p.resolution_source == "lowerer" and p.lowering_requirement_id == requirement.id
                for p in bom.parts):
            from kicraft.design.recipes.registry import get_recipe

            refs = _canonical_lowerer_refs(requirement, bom)
            if not refs:
                raise ValueError(f"{requirement.id}: unproven motor terminal wiring")
            by_role = {p.lowering_role: p.ref for p in bom.parts if p.ref in refs}
            for rule in get_recipe(artifact.lowerer_id).placement_constraints:
                if rule.kind != "owned_pin_local":
                    continue
                params = rule.parameters
                net = next(p.net for p in artifact.pins if p.role == rule.role
                           and p.pin == params["member_pin"])
                local_bypasses.append({
                    "owner_ref": by_role[params["anchor_role"]], "bypass_ref": by_role[rule.role],
                    "pin_pairs": [[params["owner_pin"], params["member_pin"]]],
                    "max_distance_mm": params["max_mm"], "current_carrying_net": net,
                    "min_route_width_mm": params["min_route_width_mm"],
                    "min_net_width_mm": params["min_net_width_mm"],
                    "max_route_length_mm": params["max_route_length_mm"],
                })
        if not artifact.local_bypasses:
            continue
        refs = _canonical_lowerer_refs(requirement, bom)
        if not refs:
            raise ValueError(f"{requirement.id}: local bypass lacks canonical BOM/wiring ownership")
        by_role = {
            (part.lowering_role, part.lowering_index): part.ref
            for part in bom.parts if part.ref in refs
        }
        for local in artifact.local_bypasses:
            if artifact.lowerer_id == "nrf52840-walsin-ble@2" and local.bypass_role != "rf_shunt_ic":
                # The 7 mm QIAA's exposed-pad centre is not a physical
                # return target for a capacitor outside its courtyard.
                # Require a native, connected local ground-plane via instead.
                owner = by_role[(local.owner_role, local.owner_index)]
                local_bypasses.append({
                    "owner_ref": owner, "bypass_ref": by_role[(local.bypass_role, local.bypass_index)],
                    "pin_pairs": [list(local.power_pins)], "max_distance_mm": local.max_distance_mm,
                    "ground_return": {"owner_ref": owner, "owner_pin": local.ground_pins[0],
                                      "member_pin": local.ground_pins[1], "net": "GND",
                                      "max_via_distance_mm": 2.0},
                })
                continue
            local_bypasses.append({
                "owner_ref": by_role[(local.owner_role, local.owner_index)],
                "bypass_ref": by_role[(local.bypass_role, local.bypass_index)],
                "power_pins": list(local.power_pins),
                "ground_pins": list(local.ground_pins),
                "max_distance_mm": local.max_distance_mm,
            })
        if artifact.lowerer_id == "nrf52840-walsin-ble@2":
            local_bypasses.extend({
                "owner_ref": by_role[(owner_role, 0)], "bypass_ref": by_role[(member, 0)],
                "pin_pairs": [[owner_pin, member_pin]], "max_distance_mm": distance,
            } for owner_role, member, owner_pin, member_pin, distance in (
                ("mcu", "rf_series_ic", "H23", "1", 2.5),
                ("rf_series_ic", "rf_shunt_line", "2", "1", 2.5),
                ("antenna", "launch", "1", "2", 1.6),
            ))
    local_bypasses.extend(_recipe_local_bypasses(architecture, bom))
    local_bypasses.extend(_usb_local_placement(usb_contracts))
    current_nets = {spec["current_carrying_net"] for spec in local_bypasses
                    if "current_carrying_net" in spec}
    body["power_nets"] = sorted(set(body["power_nets"]) | current_nets)
    thermal = canonical_recipe_thermal_requirements(architecture, bom)
    if thermal:
        body["thermal_requirements"] = thermal
    if local_bypasses:
        body["local_bypasses"] = local_bypasses
    breakouts = _reverse_protection_input_breakouts(architecture, bom)
    if breakouts:
        body["breakout_specs"] = breakouts

    # Start with BOM-derived values; fold in library fragments additively.
    ic_groups: dict[str, list[str]] = {ic: list(members) for ic, members in bom.ic_groups.items()}
    group_labels: dict[str, str] = dict(bom.group_labels)
    thermal_refs: list[str] = list(bom.thermal_refs)
    signal_flow_order: list[str] = list(bom.signal_flow_order)
    component_zones: dict[str, dict[str, str]] = {
        ref: dict(spec) for ref, spec in bom.component_zones.items()
    }

    if library_fragments:
        for k, v in (library_fragments.get("ic_groups") or {}).items():
            if k not in ic_groups:
                ic_groups[k] = list(v)
        for k, v in (library_fragments.get("group_labels") or {}).items():
            group_labels.setdefault(k, v)
        for r in library_fragments.get("thermal_refs", []) or []:
            if r not in thermal_refs:
                thermal_refs.append(r)
        for r in library_fragments.get("signal_flow_order", []) or []:
            if r not in signal_flow_order:
                signal_flow_order.append(r)
        for k, v in (library_fragments.get("component_zones") or {}).items():
            component_zones.setdefault(k, dict(v))

    # Defense-in-depth: auto-derive an edge zone for edge-mount connectors the
    # BOM left unzoned (off-board USB / barrel jacks must sit at a board edge).
    for ref, spec in _edge_connector_zone_injections(
        [(p.ref, p.footprint) for p in bom.parts], component_zones
    ).items():
        component_zones[ref] = spec

    from kicraft.design.reviewed_servo import output_edges

    for ref, edge in output_edges(bom).items():
        component_zones[ref] = {"edge": edge}

    # User placement rules: highest precedence. Stale refs are dropped
    # (with a warning) rather than emitted, because §9.6 fails synthesis
    # for any autoplacer.json ref absent from the schematic.
    backside_leaves: list[str] = []
    if placement is not None:
        known_refs = {p.ref for p in bom.parts}
        dropped: list[str] = []
        for ref, spec in (placement.component_zones or {}).items():
            if ref in known_refs:
                component_zones[ref] = dict(spec)
            else:
                dropped.append(ref)
        for ref in placement.thermal_refs or []:
            if ref not in known_refs:
                dropped.append(ref)
            elif ref not in thermal_refs:
                thermal_refs.append(ref)
        backside_leaves = sorted(placement.backside_through_hole_leaves or [])
        if dropped:
            print(
                "[autoplacer] warning: dropping placement rule(s) for ref(s) "
                f"not in the BOM: {', '.join(sorted(set(dropped)))}"
            )

    for ref, corner in rf_corners.items():
        # The footprint's PCB Edge marker gives the parent solver the corner
        # datum independently of the chip or courtyard bounding box.
        component_zones[ref] = {"corner": corner}

    required_refs = required_same_edge_connector_refs(intent, bom)
    if required_refs is not None:
        body["required_same_edge_connectors"] = _same_edge_connector_zones(
            required_refs, component_zones, placement
        )

    if ic_groups:
        body["ic_groups"] = ic_groups
    if group_labels:
        body["group_labels"] = group_labels
    if thermal_refs:
        body["thermal_refs"] = thermal_refs
    if signal_flow_order:
        body["signal_flow_order"] = signal_flow_order
    if component_zones:
        body["component_zones"] = component_zones

    # Back-side parts: BomPart.side == "back" -> place on B.Cu. autoplacer.json
    # is the solver config (merged via config.discover_project_config), so the
    # adapter reads this map at board load and sets Component.layer = BACK; the
    # existing stamp path then flips the footprint. Replay-safe (no re-synthesis).
    component_layers = {p.ref: "back" for p in bom.parts if p.side == "back"}
    if component_layers:
        body["component_layers"] = component_layers

    # Matrix/array placement hints. The autoplacer grids these members
    # programmatically (serpentine) instead of running force/SA over them.
    # autoplacer.json is the project config, so this key merges straight into
    # the solver cfg (see autoplacer/config.discover_project_config).
    arrays = []
    for spec in bom.arrays:
        entry: dict[str, Any] = {
            "refs": list(spec.refs),
            "pattern": spec.pattern,
            "pitch_mm": spec.pitch_mm,
            "serpentine": spec.serpentine,
        }
        if spec.pattern == "ring":
            # rows/cols intentionally absent: consumers key ring handling off
            # "pattern" and int(spec.get("rows", 0)) must not see None.
            entry["radius_mm"] = spec.radius_mm
            entry["start_angle_deg"] = spec.start_angle_deg
        else:
            entry["rows"] = spec.rows
            entry["cols"] = spec.cols
        arrays.append(entry)
    if arrays:
        body["arrays"] = arrays

    if bom.edge_interfaces:
        body["edge_interfaces"] = [
            {
                "name": interface.name,
                "refs": list(interface.refs),
                "side": interface.side,
                "pitch_mm": interface.pitch_mm,
                "behavior": interface.behavior,
                "exact_edge_datum": True,
            }
            for interface in bom.edge_interfaces
        ]

    if library_leaves:
        body["library_leaves"] = library_leaves

    if backside_leaves:
        body["parent_placement"] = {"backside_through_hole_leaves": backside_leaves}

    # Fixed board dimensions (user-chosen) pin the solver's board and
    # disable the size search; otherwise the search stays on and derives
    # dimensions from leaf areas.
    board = placement.board if placement is not None else None
    if board is not None and board.width_mm and board.height_mm:
        body["board_width_mm"] = float(board.width_mm)
        body["board_height_mm"] = float(board.height_mm)
        body["enable_board_size_search"] = bool(board.size_search)
    else:
        body["enable_board_size_search"] = True

    # Requested non-rectangular outline shape (captured at the intent stage as
    # ``intent.form_factor``). Flows to the compose pipeline, which resolves it
    # to ``Edge.Cuts`` geometry. "rect" / absent emits nothing, leaving the
    # default rectangular path untouched. A future ``placement.board`` shape
    # override would take precedence over the captured intent here.
    if form_factor is not None and getattr(form_factor, "shape", "rect") not in (
        "",
        "rect",
        None,
    ):
        outline: dict[str, Any] = {"shape": form_factor.shape}
        if form_factor.corner_radius_mm is not None:
            outline["corner_radius_mm"] = float(form_factor.corner_radius_mm)
        if form_factor.chamfer_mm is not None:
            outline["chamfer_mm"] = float(form_factor.chamfer_mm)
        if form_factor.size_mm is not None:
            outline["size_mm"] = float(form_factor.size_mm)
        body["board_outline"] = outline

    # Named standard form factor (Arduino shield, ...): surface the template's
    # fixed geometry (outline + connector positions + holes) so the compose
    # pipeline can honor it. Consumers gate on the embedded ``validated`` flag
    # before laying a board out on the datum. ``form_factor_enforce`` is the
    # master switch that turns the compose placement fork ON -- it is the SAME
    # env gate (``KICRAFT_FORM_FACTOR_ENFORCE``) that drives the synthesis-side
    # replace & rewire reconcile, so both halves activate together: with it off,
    # emitting the template block alone changes no build behavior.
    standard_key = getattr(form_factor, "standard", None) if form_factor else None
    if standard_key:
        from kicraft.form_factors import get_template
        from kicraft.form_factors.reconcile import enforce_enabled

        template = get_template(standard_key)
        if template is not None:
            ff_block = template.to_autoplacer_dict()
            if enforce_enabled():
                body["form_factor_enforce"] = True
                # Map each template connector role to the actual BOM ref the
                # reconcile emitted (sourcing_note "standard form factor: <key>
                # <role>") so the compose scaffold locks the SAME parts the
                # schematic carries rather than guessing J1.. (refs get recycled/
                # renumbered). Only meaningful under enforcement -- the reconcile
                # that creates these parts runs on the same env gate.
                marker = f"standard form factor: {template.key} "
                header_refs = {
                    (p.sourcing_note or "")[len(marker) :].strip(): p.ref
                    for p in bom.parts
                    if (p.sourcing_note or "").startswith(marker)
                }
                if header_refs:
                    ff_block["header_refs"] = header_refs
            body["form_factor_standard"] = ff_block

    out.write_text(json.dumps(body, indent=2) + "\n")
    return out
