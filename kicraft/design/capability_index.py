"""Compiler-visible capabilities projected from reviewed implementation records.

Absence of evidence is not a negative assertion. In particular, a bare part's
ratings do not qualify a circuit built around it, and internal electrical
compatibility does not establish the presence of a physical external interface.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, TypeVar

from . import component_qualification, lowering, part_identity
from .component_qualification import ComponentBinding, ComponentProposal
from .lowering import RegisteredLowerer
from .models import JsonScalar
from .part_identity import ReviewedPart
from .recipes import registry as recipes
from .recipes.models import RecipeComponentGroup, RecipeDefinition, RegisteredRecipe
from .recipes.pin_allocator import (
    FIXED_INTERFACES,
    PinAllocationError,
    PinAllocationRequest,
    allocatable_capability_counts,
    allocate_pins,
)


_EMPTY = MappingProxyType({})
_K = TypeVar("_K")
_V = TypeVar("_V")


@dataclass(frozen=True)
class Capability:
    """One registry record, not an electrical equivalence or a selection.

    ``orders`` are bound hardware identities, not selectors or device-family
    aliases. ``external_protocols`` are explicitly published construction
    claims, while ``protocols`` also includes compatible electrical contacts.
    Pin capacities are per capability before bindings, not additive across a
    pin mux. Empty facts (including missing directions and ratings) are unknown.
    ``selectable`` records legacy registry eligibility, not fitness for a
    design. ``qualified_component`` is separately reviewed device evidence
    for a part's exact binding; it cannot authorize a circuit or modify the
    existing projection.
    """

    key: str
    kind: Literal["recipe", "lowerer", "part"]
    families: tuple[str, ...]
    orders: tuple[str, ...]
    selectable: bool
    definition: RecipeDefinition | RegisteredLowerer | ReviewedPart
    protocols: tuple[str, ...] = ()
    external_protocols: tuple[str, ...] = ()
    features: frozenset[str] = frozenset()
    directions: Mapping[str, str] = field(default_factory=lambda: _EMPTY)
    required: frozenset[str] = frozenset()
    supplies: tuple[str, ...] = ()
    returns: tuple[str, ...] = ()
    capacity: Mapping[str, int] = field(default_factory=lambda: _EMPTY)
    voltage_ranges: Mapping[str, tuple[float, float]] = field(default_factory=lambda: _EMPTY)
    reservations: Mapping[str, float] = field(default_factory=lambda: _EMPTY)
    rated_output_current_a: float | None = None
    pass_through: bool | None = None
    linear_regulator: bool | None = None
    full_input_reservation_ports: tuple[str, ...] = ()
    port_pins: Mapping[str, str] = field(default_factory=lambda: _EMPTY)
    port_patterns: tuple[tuple[str, str], ...] = ()
    port_aliases: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY)
    default_ties: Mapping[str, str] = field(default_factory=lambda: _EMPTY)
    fixed_i2c_address: int | None = None
    parameter_keys: tuple[str, ...] = ()
    required_parameters: frozenset[str] = frozenset()
    parameter_defaults: Mapping[str, JsonScalar] = field(default_factory=lambda: _EMPTY)
    parameter_choices: Mapping[str, tuple[JsonScalar, ...]] = field(default_factory=lambda: _EMPTY)
    parameter_constraints: tuple[str, ...] = ()
    operating_limits: Mapping[str, object] = field(default_factory=lambda: _EMPTY)
    current_feedback: Mapping[str, object] = field(default_factory=lambda: _EMPTY)
    power_transfer: Mapping[str, object] = field(default_factory=lambda: _EMPTY)
    bootstrap: Mapping[str, object] = field(default_factory=lambda: _EMPTY)
    support_network: Mapping[str, object] = field(default_factory=lambda: _EMPTY)
    function_keys: frozenset[str] = frozenset()
    electrical_assertions: Mapping[str, str] = field(default_factory=lambda: _EMPTY)
    part_evidence: tuple[ReviewedPart, ...] = ()
    sources: tuple[str, ...] = ()
    qualified_component: ComponentProposal | None = None


def _mapping(items: Mapping[_K, _V] | Iterable[tuple[_K, _V]]) -> Mapping[_K, _V]:
    return MappingProxyType(snapshot) if (snapshot := dict(items)) else _EMPTY


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return _facts(value)
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    if isinstance(value, (set, frozenset)):
        return frozenset(map(_freeze, value))
    return value


def _facts(items: Mapping[str, object]) -> Mapping[str, object]:
    return _mapping((key, _freeze(value)) for key, value in items.items())


def _names(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _order(code: str) -> str:
    return code.strip().casefold()


# These are named electrical contacts, not families or interpretations of prose.
# Multiple rail domains (e.g. host_gnd / field_gnd) remain distinct.
_SUPPLY_NAMES = frozenset({"vdd", "vdda", "vddio", "vcc", "vbus", "vin", "vm", "vmot", "vmotor", "vplus", "supply"})
_RETURN_NAMES = frozenset({"gnd", "ground", "vss", "agnd", "dgnd", "pgnd", "0v", "return"})


def _power_name(name: str, names: frozenset[str]) -> bool:
    return name in names or any(token in names for token in name.split("_"))


# Reuse the allocator's bus vocabulary. Electrical interfaces that do not use
# that allocator have their own complete contact signatures below.
_I2C, _SPI, _UART, _CAN_CONTROLLER = (
    tuple(aliases for aliases, _ in FIXED_INTERFACES[interface])
    for interface in ("i2c_controller", "spi_controller", "uart", "can_controller")
)
_DATA_CONTACTS = {
    "i2c": _I2C,
    "spi": _SPI,
    "uart": ((*_UART[0], "txd", "txd0"), (*_UART[1], "rxd", "rxd0")),
    "can": (("canh", "can_h"), ("canl", "can_l")),
    "usb": (("usb_dp", "usb_plus"), ("usb_dm", "usb_minus")),
    "swd": (("swdio",), ("swclk", "swdclk", "swclk_boot0")),
    "updi": (("updi",),),
}


def _data_interfaces(ports: Iterable[str], external: tuple[str, ...]) -> set[str]:
    names = set(ports)
    return set(external).union(
        protocol for protocol, contacts in _DATA_CONTACTS.items()
        if all(names.intersection(aliases) for aliases in contacts)
    )


def _recipe_interfaces(definition: RecipeDefinition, capacity: Mapping[str, int]) -> tuple[str, ...]:
    directions = {port.name: port.direction for port in definition.ports}
    protocols = _data_interfaces(directions, definition.external_interface_protocols)
    drive = {"output", "bidirectional"}
    receive = {"input", "bidirectional"}
    fixed_roles = {
        "i2c_controller": (_I2C, ({"bidirectional"}, drive)),
        "spi_controller": (_SPI, (drive, drive, receive, drive)),
        "can_controller": (_CAN_CONTROLLER, (drive, receive)),
    }
    for interface, members in FIXED_INTERFACES.items():
        fixed = fixed_roles.get(interface)
        if fixed and all(
            any(directions.get(port) in allowed for port in aliases)
            for aliases, allowed in zip(*fixed, strict=True)
        ):
            # If the allocator owns the fixed mapping, prove the grouped pins
            # are usable below rather than treating the advertised port keys as pads.
            if not definition.fixed_port_pins:
                protocols.add(interface)
                continue
        if not all(capability in capacity for _, capability in members):
            continue
        requests = [
            PinAllocationRequest(id=aliases[0], net=aliases[0], capability=capability)
            for aliases, capability in members
        ]
        held = {}
        for aliases, _ in members:
            pads = {definition.fixed_port_pins[alias] for alias in aliases
                    if definition.fixed_port_pins and alias in definition.fixed_port_pins}
            if len(pads) > 1:
                break
            if pads:
                held[aliases[0]] = pads.pop()
        else:
            if held and len(held) != len(requests):
                # The allocator does not mix an incomplete fixed bus with its
                # nonfixed aliases in one interface request.
                continue
            try:
                allocate_pins(definition.allocatable_pins, requests, held=held)
            except PinAllocationError:
                continue
            protocols.add(interface)
    if "i2c" in protocols and any(directions.get(port) == "input" for port in _I2C[1]):
        protocols.add("i2c_target")
    for interface, pin in (("parallel_output", "output"), ("pwm", "pwm"), ("adc", "adc")):
        if pin in capacity:
            protocols.add(interface)
    return tuple(sorted(protocols))


def _part_voltage_ranges(part: ReviewedPart) -> Mapping[str, tuple[float, float]]:
    # The shared limit map handles supply domains whose names differ from the
    # port (e.g. motor_supply -> vm). Also retain exact named rail domains.
    ranges = {
        port: (low, high)
        for port, _, low, high in part_identity.reviewed_supply_port_limits(part)
        if low is not None and math.isfinite(low) and math.isfinite(high) and low <= high
    }
    for port in part.port_pins:
        low = part.operating_limits.get(f"{port}_min_v")
        high = part.operating_limits.get(f"{port}_max_v")
        if (
            isinstance(low, (int, float)) and not isinstance(low, bool)
            and isinstance(high, (int, float)) and not isinstance(high, bool)
            and math.isfinite(low) and math.isfinite(high) and low <= high
        ):
            ranges[port] = (float(low), float(high))
    return _mapping(ranges)


def _part(part: ReviewedPart) -> Capability:
    voltage_ranges = _part_voltage_ranges(part)
    ports = part.port_pins
    returns = tuple(port for port in ports if _power_name(port, _RETURN_NAMES))
    input_pin = part.power_transfer.get("from_pin")
    output_pin = part.power_transfer.get("to_pin")
    supplies = tuple(
        port for port, pin in ports.items()
        if port not in returns and (
            pin == input_pin or _power_name(port, _SUPPLY_NAMES)
            or (port in voltage_ranges and not port.startswith(("out", "vout")))
        )
    )
    directions = dict.fromkeys((*supplies, *returns), "power")
    directions.update((port, "output") for port, pin in ports.items() if pin == output_pin)
    protocols = _data_interfaces(ports, ())
    if "rs485-transceiver" in part.physical_features:
        protocols.add("rs485")
    return Capability(
        key=part.identity,
        kind="part",
        families=(part.family,),
        orders=(part.identity,),
        definition=part,
        selectable=part.is_portable_candidate,
        protocols=tuple(sorted(protocols)),
        features=part.physical_features | {part.family},
        directions=_mapping(directions),
        supplies=supplies,
        returns=returns,
        voltage_ranges=voltage_ranges,
        port_pins=_mapping(ports),
        operating_limits=_facts(part.operating_limits),
        current_feedback=_facts(part.current_feedback),
        power_transfer=_facts(part.power_transfer),
        bootstrap=_facts(part.bootstrap),
        support_network=_facts(part.support_network),
        function_keys=part.function_keys,
        sources=part.manufacturer_sources,
        qualified_component=(
            qualified_component(part.identity, part.symbol, part.footprint)
            if part.symbol and part.footprint else None
        ),
    )


# A composite's fixed active devices and physical carriers are known even if
# it uses a synthetic recipe selector. Do not advertise its matching networks,
# pull/bypass parts, protection discretes, or incidental programming controls
# as principal hardware choices.
_SUPPORT_ROLES = frozenset({"boot_button", "bootsel", "reset_button", "program_header", "enable_jumper", "esd"})
_SUPPORT_CLASSES = frozenset({"resistor", "capacitor", "inductor", "crystal", "diode"})


def _support_part(group: RecipeComponentGroup, records: tuple[ReviewedPart, ...]) -> bool:
    if group.role in _SUPPORT_ROLES:
        return True
    library, _, symbol = group.symbol.partition(":")
    if library == "Device" and (
        symbol.split("_", 1)[0] in {"R", "C", "L", "D", "Crystal", "Ferrite"}
    ):
        return True
    return any(
        name == kind or name.startswith(f"{kind}-") or name.endswith(f"-{kind}")
        for record in records for name in (*record.physical_features, record.family)
        for kind in _SUPPORT_CLASSES
    )


def _recipe_bindings(
    definition: RecipeDefinition,
    inventory: Mapping[str, tuple[ReviewedPart, ...]],
) -> dict[str, tuple[ReviewedPart, ...]]:
    selector = part_identity.reviewed_identity_for_order_code(definition.exact_part or "")
    bindings = {}
    primary = {}
    for group in definition.parts:
        if not group.assembly:
            continue
        order = _order(group.mpn) if group.mpn else selector
        if not order:
            continue
        identity = part_identity.reviewed_identity_for_order_code(order)
        records = tuple(
            part for part in inventory.get(identity, ())
            if (part.symbol, part.footprint) == (group.symbol, group.footprint)
        )
        if not group.mpn and not records:
            continue
        if identity == selector:
            primary[order] = records
        elif not _support_part(group, records):
            bindings[order] = records
    return primary or bindings


def _bound_parts(bindings: Mapping[str, tuple[ReviewedPart, ...]]) -> tuple[ReviewedPart, ...]:
    return tuple(part for records in bindings.values() for part in records)


def _features(parts: Iterable[ReviewedPart]) -> frozenset[str]:
    return frozenset(feature for part in parts for feature in (part.family, *part.physical_features))


def _recipe(
    registered: RegisteredRecipe, inventory: Mapping[str, tuple[ReviewedPart, ...]],
) -> Capability:
    definition = registered.definition
    bindings = _recipe_bindings(definition, inventory)
    parts = _bound_parts(bindings)
    power = tuple(port.name for port in definition.ports if port.direction == "power")
    returns = tuple(port for port in power if _power_name(port, _RETURN_NAMES))
    voltage_ranges = _mapping(
        (port.name, port.supply_voltage_range_v) for port in definition.ports
        if port.supply_voltage_range_v is not None
    )
    capacity = _mapping(allocatable_capability_counts(definition.allocatable_pins))
    return Capability(
        key=definition.recipe,
        kind="recipe",
        families=(definition.family,) if definition.family else (),
        orders=tuple(bindings),
        definition=definition,
        selectable=registered.selectable,
        protocols=_recipe_interfaces(definition, capacity),
        external_protocols=definition.external_interface_protocols,
        features=_features(parts),
        directions=_mapping((port.name, port.direction) for port in definition.ports),
        required=frozenset(port.name for port in definition.ports if port.required),
        supplies=tuple(
            port for port in power if port not in returns and (
                port == "input" or _power_name(port, _SUPPLY_NAMES)
                or port in voltage_ranges or port in definition.supply_current_reservations_a
            )
        ),
        returns=returns,
        capacity=capacity,
        voltage_ranges=voltage_ranges,
        reservations=_mapping(definition.supply_current_reservations_a),
        rated_output_current_a=definition.rated_output_current_a,
        pass_through=definition.pass_through,
        linear_regulator=definition.linear_regulator,
        full_input_reservation_ports=definition.full_input_reservation_ports,
        port_pins=_mapping(definition.fixed_port_pins or {}),
        default_ties=_mapping((port.name, port.default_tie) for port in definition.ports if port.default_tie is not None),
        parameter_keys=_names((*definition.parameter_defaults, *definition.allowed_parameters)),
        parameter_defaults=_mapping(definition.parameter_defaults),
        parameter_choices=_mapping(definition.allowed_parameters),
        electrical_assertions=_mapping((assertion.code, assertion.message) for assertion in definition.electrical_assertions),
        part_evidence=parts,
        sources=_names((
            *(document.url for document in definition.source_documents),
            *(url for part in parts for url in part.manufacturer_sources),
        )),
    )


def _lowerer_voltage_ranges(
    directions: Mapping[str, str],
    required: frozenset[str],
    choices: Mapping[str, tuple[JsonScalar, ...]],
) -> Mapping[str, tuple[float, float]]:
    """Explicit finite bounds in a registered circuit's parameter contract."""
    ranges = {}
    for port, direction in directions.items():
        if direction not in {"power", "input"}:
            continue
        domain = port.removesuffix("_input")
        minimum, maximum = f"{domain}_voltage_min_v", f"{domain}_voltage_max_v"
        if minimum not in required or maximum not in required:
            continue
        lows, highs = choices.get(minimum, ()), choices.get(maximum, ())
        if len(lows) != 1 or len(highs) != 1:
            continue
        low, high = lows[0], highs[0]
        if (
            isinstance(low, (int, float)) and not isinstance(low, bool)
            and isinstance(high, (int, float)) and not isinstance(high, bool)
            and math.isfinite(low) and math.isfinite(high) and low <= high
        ):
            ranges[port] = (float(low), float(high))
    return _mapping(ranges)


def _lowerer(
    lowerer: RegisteredLowerer,
    inventory: Mapping[str, tuple[ReviewedPart, ...]],
    vocabulary: frozenset[str],
) -> Capability:
    orders = _names(
        _order(code) for code in (lowerer.required_exact_part, lowerer.reviewed_exact_part, *lowerer.reviewed_exact_parts)
        if code
    )
    parts = tuple(
        part for order in orders
        for part in inventory.get(part_identity.reviewed_identity_for_order_code(order), ())
    )
    port_names = _names(
        name.lower() for name in (*lowerer.port_keys, *lowerer.required_port_keys,
                                  *(key for key, _ in lowerer.port_directions),
                                  *lowerer.supply_port_keys, *lowerer.reference_port_keys)
        if name.isidentifier()
    )
    directions = _mapping(
        (port, direction) for port in port_names
        if (direction := lowering.lowerer_port_direction(lowerer, port)) is not None
    )
    required_parameters = frozenset(lowerer.required_parameter_keys)
    parameter_choices = _mapping(lowerer.parameter_choices)
    voltage_ranges = _lowerer_voltage_ranges(directions, required_parameters, parameter_choices)
    returns = _names((*lowerer.reference_port_keys, *(port for port in directions if _power_name(port, _RETURN_NAMES))))
    supplies = _names((*lowerer.supply_port_keys, *(
        port for port in directions if port not in returns and directions[port] != "output"
        and (_power_name(port, _SUPPLY_NAMES) or port in voltage_ranges)
    )))
    protocols = _data_interfaces(directions, lowerer.external_interface_protocols)
    if lowerer.fixed_i2c_address is not None and "i2c" in protocols:
        protocols.add("i2c_target")
    features = _features(parts) | (lowerer.families & vocabulary) | {
        feature for feature in vocabulary
        if part_identity.lowerer_witnesses_physical_class(lowerer.lowerer_id, feature)
    }
    return Capability(
        key=lowerer.lowerer_id,
        kind="lowerer",
        families=tuple(sorted(lowerer.families)),
        orders=orders,
        selectable=True,
        definition=lowerer,
        protocols=tuple(sorted(protocols)),
        external_protocols=lowerer.external_interface_protocols,
        features=features,
        directions=directions,
        required=frozenset(lowerer.required_port_keys),
        supplies=supplies,
        returns=returns,
        voltage_ranges=voltage_ranges,
        port_patterns=lowerer.port_patterns,
        port_aliases=_mapping(lowerer.port_aliases),
        parameter_keys=lowerer.parameter_keys,
        parameter_choices=parameter_choices,
        required_parameters=required_parameters,
        parameter_constraints=lowerer.parameter_constraints,
        fixed_i2c_address=lowerer.fixed_i2c_address,
        part_evidence=parts,
        sources=_names(url for part in parts for url in part.manufacturer_sources),
    )


def qualified_component(order: str, symbol: str, footprint: str) -> ComponentProposal | None:
    """Get only current, independently reviewed device facts for an exact binding."""
    return component_qualification.COMPONENT_QUALIFICATIONS.qualified(ComponentBinding(order, symbol, footprint))


def component_qualification_digest(bindings: Iterable[tuple[str, str, str]]) -> str:
    """Fingerprint the qualification dependencies of emitted (order, symbol, footprint) tuples."""
    return component_qualification.COMPONENT_QUALIFICATIONS.dependency_digest(
        ComponentBinding(*binding) for binding in bindings
    )


def capabilities() -> tuple[Capability, ...]:
    """Snapshot all reviewed implementations, including pinned-only and identity-only entries.

    Exact identities may have multiple reviewed library pairs; those records
    stay separate and keep inventory precedence within their identity. Recipe
    and lowerer IDs are independently versioned and may overlap.
    """
    parts = part_identity.reviewed_inventory()
    grouped = defaultdict(list)
    for part in parts:
        grouped[part.identity].append(part)
    inventory = {identity: tuple(records) for identity, records in grouped.items()}
    vocabulary = part_identity.reviewed_feature_vocabulary() | frozenset(part.family for part in parts)
    # The active and published views intentionally omit historical registrations.
    registered = sorted(recipes._REGISTRY.values(), key=lambda row: row.definition.recipe)
    return (
        *(_recipe(row, inventory) for row in registered),
        *(_lowerer(row, inventory, vocabulary) for row in lowering.registered_lowerers()),
        *(_part(part) for part in sorted(parts, key=lambda part: part.identity)),
    )
