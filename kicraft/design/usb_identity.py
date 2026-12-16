"""Architecture-only USB identity. Physical pin proof is in synthesis.autoplacer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Architecture, PinEndpoint, StageDiagnostic, USBContext

DEVICE_RECIPE = "usb-c-usb2-device@2"
USB_C_PORT_PROTOCOL = "usb-c"
USB2_DEVICE_PROTOCOL = "usb 2.0 device"
DATA_PORTS = ("usb_dp", "usb_dm")
_SAFE_NET = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+\-]*\Z")
_DP_STYLE = re.compile(r"(.*_)D(P|M|N|PLUS|MINUS)\Z", re.IGNORECASE)


class USBContractError(ValueError):
    """One USB refusal with attributable, serializable evidence."""

    def __init__(self, diagnostic: StageDiagnostic):
        self.diagnostic = diagnostic
        super().__init__(diagnostic.message)


def usb_error(
    message: str, *, instance: str, recipe: str | None = None,
    requirement_id: str | None = None, peer_instance: str | None = None,
    positive_net: str | None = None, negative_net: str | None = None,
    segment: str | None = None, endpoints: list[PinEndpoint] | None = None,
    code: str = "usb_contract_binding_mismatch", evidence: list[str] | None = None,
) -> USBContractError:
    return USBContractError(StageDiagnostic(
        code=code, severity="repair_required", detector_version=1, message=message,
        recipe=recipe, requirement_id=requirement_id, evidence=(evidence or [])[:16],
        usb_context=USBContext(
            instance=instance, peer_instance=peer_instance, positive_net=positive_net,
            negative_net=negative_net, segment=segment, endpoints=endpoints,
        ),
    ))


def native_usb_pins() -> dict[str, tuple[str, str]]:
    """The reviewed negative/positive fixed PHY pins, not pin-allocation hints."""
    from .recipe_versions import RP2040_CASTELLATED_RECIPE, RP2040_RECIPE_IDS
    from .recipes.rp2040_minimal_v2 import RP2040_USB_PINS
    from .recipes.wave_a_mcus import STM32F103_USB_PINS, _NATIVE_USB_PINS

    return {
        **_NATIVE_USB_PINS,
        "esp32-s3-mini-1-minimal@2": ("23", "24"),
        **STM32F103_USB_PINS,
        **dict.fromkeys(RP2040_RECIPE_IDS, RP2040_USB_PINS),
        RP2040_CASTELLATED_RECIPE: RP2040_USB_PINS,
    }


def canonical_usb_pair(positive: str, negative: str) -> bool:
    return (bool(_SAFE_NET.fullmatch(positive)) and len(positive) > 3
            and positive.endswith("_DP") and negative == positive[:-3] + "_DM")


def usb_router_base(name: str) -> str | None:
    """DP-style key for canonical names and their colliding aliases.

    The native parser remains authoritative, including generated/hierarchical nets.
    """
    match = _DP_STYLE.fullmatch(name)
    return match[1] + "D" if match else None


@dataclass(frozen=True)
class _Interface:
    instance: str
    recipe: str
    requirement_id: str | None
    selection: str | None
    ports: dict[str, str]
    sheets: frozenset[str]

    def error(self, message: str, *, peer: _Interface | None = None, **kw) -> USBContractError:
        return usb_error(
            f"{self.instance}: {message}", instance=self.instance, recipe=self.recipe,
            requirement_id=self.requirement_id, peer_instance=peer.instance if peer else None,
            positive_net=self.ports.get("usb_dp"), negative_net=self.ports.get("usb_dm"), **kw,
        )


def canonicalize_usb_identity(architecture: Architecture, *, draft: bool = False) -> Architecture:
    """Canonicalize a uniquely owned receptacle↔PHY pair before expansion.

    A provider draft may still need recipe resolution to identify the MCU
    and bind its ports. Never complete a partially specified data pair.
    """
    from .recipes.registry import _scope_internal_net, get_recipe, registered_recipes
    from .recipes.resolver import _family_recipes, _recipe_for_exact, _recipe_for_unique_family_prefix

    recipes = registered_recipes()
    reviewed = native_usb_pins().keys() | {DEVICE_RECIPE}
    # A saved PHY may be pinned to a non-selectable version. Only search
    # selectable recipes for new requirements, but validate every reviewed ID.
    definitions = {row.definition.recipe: row.definition for row in recipes}
    requirements = {row.id: row for row in architecture.requirements}
    by_requirement = {}
    legacy = []
    for selection in architecture.recipe_selections:
        if selection.recipe not in reviewed:
            continue
        definition = get_recipe(selection.recipe)
        definitions[selection.recipe] = definition
        ports = selection.port_bindings
        if selection.recipe != DEVICE_RECIPE and not any(k in ports for k in DATA_PORTS):
            continue
        interface = _Interface(selection.instance, selection.recipe, None, selection.instance,
                               ports, frozenset(selection.sheets.values()))
        owner_ids = selection.requirement_ids
        if not owner_ids and not requirements:
            if set(selection.sheets) != set(definition.required_sheet_roles):
                raise interface.error("selection-only USB interface has incomplete sheet ownership")
            legacy.append(interface)
            continue
        if len(owner_ids) != 1 or owner_ids[0] in by_requirement:
            raise interface.error("USB selection requires one distinct owning requirement")
        owner = requirements[owner_ids[0]]
        interface = _Interface(selection.instance, selection.recipe, owner.id, selection.instance,
                               ports, frozenset(selection.sheets.values()))
        family = {row.definition.family for row in _family_recipes(owner.family, recipes)}
        exact = (_recipe_for_exact(owner.exact_part, recipes)
                 or _recipe_for_unique_family_prefix(owner.exact_part, recipes))
        contained_exact = (
            definition.exact_part is None and exact is not None and any(
                part.role == "mcu" and part.mpn == exact.definition.exact_part
                for part in definition.parts
            )
        )
        if ((exact is not None and exact.definition.exact_part != definition.exact_part
             and not contained_exact)
                or (owner.exact_part and exact is None)
                or definition.family not in family
                or set(selection.sheets) != set(definition.required_sheet_roles)
                or interface.sheets != {owner.sheet}
                or any(owner.ports.get(k) != ports.get(k) for k in (*DATA_PORTS, "gnd"))
                or any(k in owner.ports and owner.ports[k] != v for k, v in ports.items())
                or any(k in owner.parameters and owner.parameters[k] != v
                       for k, v in selection.parameters.items())):
            raise interface.error("explicit USB selection conflicts with its typed requirement")
        by_requirement[owner.id] = interface

    interfaces = list(legacy)
    for owner in architecture.requirements:
        if owner.id in by_requirement:
            interfaces.append(by_requirement[owner.id])
            continue
        looks_like_usb = any(key in owner.ports for key in DATA_PORTS)
        if not looks_like_usb and owner.family != "usb-c-usb2-device":
            continue
        exact = (_recipe_for_exact(owner.exact_part, recipes)
                 or _recipe_for_unique_family_prefix(owner.exact_part, recipes))
        candidates = ([exact] if exact else [] if owner.exact_part
                      else _family_recipes(owner.family, recipes))
        candidates = [row.definition for row in candidates if row.definition.recipe in reviewed]
        if not candidates:
            continue
        defaults = [row for row in candidates if row.default_for_family]
        chosen = (defaults or candidates)[0]
        interface = _Interface(owner.id, chosen.recipe, owner.id, None,
                               owner.ports, frozenset({owner.sheet}))
        if len(defaults or candidates) != 1:
            raise interface.error("ambiguous reviewed USB construction selector")
        interfaces.append(interface)

    connectors = [row for row in interfaces if row.recipe == DEVICE_RECIPE]
    if not connectors:
        return architecture
    phys = [row for row in interfaces if row.recipe != DEVICE_RECIPE]
    renamed: dict[str, str] = {}
    used: set[str] = set()
    allowed_allocations: set[tuple[str, str]] = set()
    bound_names = set(architecture.power_nets) | set(architecture.rail_voltages)
    domains = set(bound_names)
    for contract in architecture.external_adc_contracts:
        domains.update((contract.net, contract.reference_net, contract.supply_net))
    for contract in architecture.power_output_header_contracts:
        domains.update((contract.rail, contract.ground))
    for owner in architecture.requirements:
        if owner.declared_interface:
            for port in owner.declared_interface.ports:
                domains.update(net for net in (port.reference_domain, port.supply_rail) if net)
    instances = {(row.recipe, row.instance) for row in interfaces}
    instances.update((row.recipe, row.instance) for row in architecture.recipe_selections)
    for recipe, instance in instances:
        definition = definitions.get(recipe)
        if definition:
            domains.update(_scope_internal_net(recipe, instance, net) for net in definition.internal_nets)
    bound_names.update(domains)
    bound_names.update(net.name for net in architecture.inter_sheet_nets)
    bound_names.update(value for row in architecture.requirements for value in row.ports.values())
    for selection in architecture.recipe_selections:
        bound_names.update(selection.port_bindings.values())
        bound_names.update(row.net for row in selection.pin_allocations)

    for connector in connectors:
        old = tuple(connector.ports.get(key) for key in DATA_PORTS)
        if not all(old):
            raise connector.error("USB data edge needs both usb_dp and usb_dm", code="incomplete_usb_edge")
        p, n = old
        if p == n or not all(_SAFE_NET.fullmatch(net) for net in old):
            raise connector.error("shorted USB data pair or unsafe net selector")
        matches = [row for row in phys if set(old).intersection(row.ports.get(key) for key in DATA_PORTS)]
        if not matches and draft:
            # Leave both aliases intact for the resolver's sheet-local port lookup.
            # The resolved architecture must still pass the strict check.
            continue
        if len(matches) != 1:
            raise connector.error("expected exactly one reviewed native PHY on this USB pair")
        phy = matches[0]
        peer_pair = tuple(phy.ports.get(key) for key in DATA_PORTS)
        if not all(peer_pair):
            raise phy.error("USB PHY needs both usb_dp and usb_dm", peer=connector, code="incomplete_usb_edge")
        if peer_pair != old:
            raise connector.error("USB PHY does not match typed pair polarity", peer=phy)
        ground = connector.ports.get("gnd")
        if not ground or ground != phy.ports.get("gnd") or ground in old:
            raise connector.error("USB reference mismatch", peer=phy)
        # A correctly spelled name is not evidence of polarity; but a typed
        # pair contradicting an existing canonical ordered name is not safe.
        if canonical_usb_pair(n, p):
            raise connector.error("canonical USB names contradict typed polarity", peer=phy)
        if used.intersection(old) or domains.intersection(old):
            raise connector.error("USB data pair shares a rail or another USB pair", peer=phy)
        owner_ids = {connector.requirement_id, phy.requirement_id}
        selection_ids = {connector.selection, phy.selection}
        for row in architecture.requirements:
            if any(net in old and (row.id not in owner_ids or key not in DATA_PORTS)
                   for key, net in row.ports.items()):
                raise connector.error(f"USB data pair also binds unrelated requirement {row.id!r}", peer=phy)
        for row in architecture.recipe_selections:
            if (any(net in old and (row.instance not in selection_ids or key not in DATA_PORTS)
                    for key, net in row.port_bindings.items())
                    or (row.instance not in selection_ids and any(a.net in old for a in row.pin_allocations))):
                raise connector.error(f"USB data pair also binds unrelated selection {row.instance!r}", peer=phy)
            if row.instance in selection_ids:
                allowed_allocations.update((row.instance, net) for net in old)
        for net in old:
            crossings = [row for row in architecture.inter_sheet_nets if row.name == net]
            if (len(crossings) > 1 or (crossings and
                    {ep.sheet for ep in crossings[0].endpoints} != connector.sheets | phy.sheets)):
                raise connector.error(f"USB crossing {net!r} has ambiguous sheet ownership", peer=phy)
        base = "USB_" + re.sub(r"[^A-Z0-9]", "_", connector.instance.upper())
        new = old if canonical_usb_pair(p, n) else (base + "_DP", base + "_DM")
        router_base = usb_router_base(new[0])
        if any(net in new or usb_router_base(net) == router_base
               for net in (bound_names | used) - set(old)):
            raise connector.error(f"USB router identity {new!r} collides with another net", peer=phy)
        used.update((*old, *new))
        renamed.update({before: after for before, after in zip(old, new, strict=True) if before != after})
    if not renamed:
        return architecture

    def rename_ports(ports: dict[str, str]) -> dict[str, str]:
        return {k: renamed.get(net, net) for k, net in ports.items()}

    return architecture.model_copy(update={
        "requirements": [row.model_copy(update={"ports": rename_ports(row.ports)})
                         for row in architecture.requirements],
        "recipe_selections": [row.model_copy(update={
            "port_bindings": rename_ports(row.port_bindings),
            "pin_allocations": [a.model_copy(update={"net": renamed.get(a.net, a.net)})
                                if (row.instance, a.net) in allowed_allocations else a
                                for a in row.pin_allocations],
        }) for row in architecture.recipe_selections],
        "inter_sheet_nets": [row.model_copy(update={"name": renamed[row.name]})
                             if row.name in renamed else row for row in architecture.inter_sheet_nets],
    })
