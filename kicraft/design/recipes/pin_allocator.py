"""Stable capability-based allocation for recipe-owned MCU application pins."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from kicraft.design.models import CircuitRequirement, RecipePinAllocation
from kicraft.design.recipe_versions import RP2040_RECIPE_IDS

from .models import RecipeAllocatablePin, RecipeDefinition


class PinAllocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    net: str
    capability: str
    group: str | None = None
    contiguous: bool = False
    allow_strapping: bool = False
    reset_control: str | None = None


class PinAllocationError(ValueError):
    """Typed deterministic allocation refusal, including inconclusive search."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        requirement_id: str | None = None,
        capability: str | None = None,
        count: int | None = None,
        evidence: list[str] | None = None,
    ):
        self.code = code
        self.requirement_id = requirement_id
        self.capability = capability
        self.count = count
        self.evidence = evidence or []
        super().__init__(f"{code}: {message}")

# Exact logical keys, in canonical-first order. Metadata and allocation share
# this vocabulary; device-fixed ports are not additional application pins.
FIXED_INTERFACES = {
    "i2c_controller": (
        (("sda", "i2c_sda"), "i2c-sda"),
        (("scl", "i2c_scl"), "i2c-scl"),
    ),
    "spi_controller": (
        (("sclk", "spi_sclk", "spi_sck"), "spi-sclk"),
        (("mosi", "spi_mosi"), "spi-mosi"),
        (("miso", "spi_miso"), "spi-miso"),
        (("cs", "spi_cs", "spi_cs0"), "spi-cs"),
    ),
    "uart": ((("tx", "uart_tx"), "uart-tx"), (("rx", "uart_rx"), "uart-rx")),
    "can_controller": ((("can_tx",), "can-tx"), (("can_rx",), "can-rx")),
}


def reviewed_fixed_spi_pads(definition: RecipeDefinition) -> tuple[str, ...] | None:
    """Return a reviewed fixed controller's distinct SCK, MOSI, MISO and CS pads."""
    fixed = definition.fixed_port_pins or {}
    qualified = {pin.pin: pin for pin in definition.allocatable_pins
                 if pin.role == "mcu" and not pin.reserved}
    pads = []
    for aliases, capability in FIXED_INTERFACES["spi_controller"]:
        candidates = {fixed[alias] for alias in aliases if alias in fixed}
        if len(candidates) != 1:
            return None
        number = candidates.pop()
        pad = qualified.get(number)
        if pad is None or capability not in pad.capabilities:
            return None
        pads.append(number)
    return tuple(pads) if len(set(pads)) == len(pads) else None


def spi_controller_nets(ports: dict[str, str]) -> tuple[str, ...] | None:
    """Clock, MOSI, MISO, chip select, and their common return."""
    nets = []
    for aliases, _ in FIXED_INTERFACES["spi_controller"]:
        bound = {ports[alias] for alias in aliases if ports.get(alias)}
        if len(bound) != 1:
            return None
        nets.append(bound.pop())
    if not (ground := ports.get("gnd")) or len({*nets, ground}) != len(nets) + 1:
        return None
    return (*nets, ground)


def canonical_fixed_i2c_port(definition: RecipeDefinition, name: str) -> str:
    """An I2C alias of a dedicated peripheral pad is not a second pad request."""
    fixed = definition.fixed_port_pins or {}
    for aliases, _ in FIXED_INTERFACES["i2c_controller"]:
        if name in aliases:
            return next((alias for alias in aliases if alias in fixed), name)
    return name


def peripheral_pin_lanes(definition: RecipeDefinition, interface: str) -> dict[str, int] | None:
    """Return pad-to-peripheral routing for the qualified muxes, not just pad functions."""
    if definition.recipe not in RP2040_RECIPE_IDS:
        return None
    # RP2040 datasheet §1.4.3: SPI0/SPI1 alternate every eight GPIOs,
    # I2C0/I2C1 every two. Pad capabilities still determine each signal's role.
    span = {"spi_controller": 8, "i2c_controller": 2}.get(interface)
    if span is None:
        return None
    return {
        pin.pin: pin.gpio // span % 2
        for pin in definition.allocatable_pins
        if pin.role == "mcu" and pin.gpio is not None
    }


def _interface_port_error(
    requirement: CircuitRequirement,
    interface: str,
    required: list[str],
    *,
    conflict: bool = False,
) -> PinAllocationError:
    evidence = [
        f"required_keys={required!r}",
        f"actual_bindings={dict(sorted(requirement.ports.items()))!r}",
    ]
    return PinAllocationError(
        "conflicting_interface_port" if conflict else "missing_interface_port",
        f"{interface}: {'conflicting aliases' if conflict else 'missing required binding'}; "
        + "; ".join(evidence),
        requirement_id=requirement.id,
        evidence=evidence,
    )


def _capability(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def _supports(pin: RecipeAllocatablePin, request: PinAllocationRequest) -> bool:
    wanted = _capability(request.capability)
    available = {_capability(value) for value in pin.capabilities}
    if pin.reserved or (pin.strapping and not request.allow_strapping):
        return False
    if request.reset_control == "external_low" and pin.reset_bias != "no_pull_up":
        return False
    if pin.input_only and wanted in {
        "gpio",
        "output",
        "pwm",
        "i2c-scl",
        "i2c-sda",
        "spi-sclk",
        "spi-mosi",
        "spi-cs",
        "uart-tx",
        "can-tx",
    }:
        return False
    return wanted in available or (wanted in {"input", "output"} and "gpio" in available)


def allocatable_capability_counts(pins: tuple[RecipeAllocatablePin, ...]) -> dict[str, int]:
    """Count legal default choices per capability, not jointly assignable capacity."""
    capabilities = {_capability(value) for pin in pins for value in pin.capabilities}
    if "gpio" in capabilities:
        capabilities.update(("input", "output"))
    counts = {}
    for capability in sorted(capabilities):
        request = PinAllocationRequest(id=capability, net=capability, capability=capability)
        count = len({pin.pin for pin in pins if _supports(pin, request)})
        if count:
            counts[capability] = count
    return counts


def _pin_key(pin: RecipeAllocatablePin) -> tuple[int, int, str]:
    return (
        1 if pin.strapping else 0,
        pin.gpio if pin.gpio is not None else 10_000,
        pin.pin,
    )


_PIN_SEARCH_LIMIT = 4096


def _request_key(request: PinAllocationRequest) -> tuple[str, int, str]:
    stem, separator, suffix = request.id.rpartition("_")
    if separator and suffix.isdigit():
        return stem, int(suffix), request.id
    return request.id, -1, request.id


def allocate_pins(
    pins: tuple[RecipeAllocatablePin, ...],
    requests: list[PinAllocationRequest],
    *,
    existing: list[RecipePinAllocation] | None = None,
    held: dict[str, str] | None = None,
    requirement_id: str | None = None,
    peripheral_lanes: dict[str, dict[str, int]] | None = None,
) -> list[RecipePinAllocation]:
    """Search pad ownership, contiguous windows and shared peripheral lanes together."""
    if not requests:
        return []
    if len({request.id for request in requests}) != len(requests):
        raise PinAllocationError(
            "duplicate_pin_request",
            "pin allocation request ids must be unique",
            requirement_id=requirement_id,
        )
    if len({request.net for request in requests}) != len(requests):
        raise PinAllocationError(
            "conflicting_pin_request",
            "each application net needs one MCU pin request; remove conflicting capability aliases",
            requirement_id=requirement_id,
        )
    existing_map = {allocation.net: allocation for allocation in existing or ()}
    pin_by_number = {pin.pin: pin for pin in pins}
    used: set[str] = set()
    assigned: dict[str, str] = {}
    groups: dict[str, list[PinAllocationRequest]] = defaultdict(list)
    for request in requests:
        groups[request.group or request.id].append(request)

    held = held or {}
    peripheral_lanes = peripheral_lanes or {}
    held_by_pin = {pin: net for net, pin in held.items()}

    def owner_evidence(request: PinAllocationRequest) -> str:
        owner = f"{requirement_id}.{request.id}" if requirement_id else request.id
        pad = held.get(request.net) or assigned.get(request.id)
        return f"owner={owner}; net={request.net}; capability={request.capability}" + (
            f"; pad={pad}" if pad is not None else ""
        )

    if len(held_by_pin) != len(held):
        raise PinAllocationError(
            "conflicting_pin_capability",
            "multiple nets request the same explicit pin",
            requirement_id=requirement_id,
            evidence=[
                owner_evidence(request)
                for request in sorted(requests, key=_request_key)
                if (number := held.get(request.net)) is not None
                and sum(pin == number for pin in held.values()) > 1
            ],
        )
    ordered_pins = sorted(pins, key=_pin_key)
    compatible: dict[str, tuple[str, ...]] = {}
    for request in requests:
        if (number := held.get(request.net)) is not None:
            pin = pin_by_number.get(number)
            if pin is None or not _supports(pin, request):
                raise PinAllocationError(
                    "conflicting_pin_capability",
                    f"net {request.net!r} cannot use explicitly requested pin {number!r} "
                    f"for {request.capability!r}",
                    requirement_id=requirement_id,
                    capability=request.capability,
                    evidence=[owner_evidence(request)],
                )
            compatible[request.id] = (number,)
        else:
            prior = existing_map.get(request.net)
            prior_pin = pin_by_number.get(prior.pin) if prior is not None else None
            if (
                prior_pin is not None
                and (owner := held_by_pin.get(prior_pin.pin)) is not None
                and _supports(prior_pin, request)
            ):
                raise PinAllocationError(
                    "conflicting_pin_capability",
                    f"net {owner!r} cannot use explicitly requested pin {prior_pin.pin!r}; "
                    f"it is held by the saved allocation for {request.net!r}",
                    requirement_id=requirement_id,
                    capability=request.capability,
                )
            compatible[request.id] = tuple(
                pin.pin for pin in ordered_pins
                if pin.pin not in held_by_pin and _supports(pin, request)
            )

    for group in groups.values():
        group.sort(key=_request_key)

    def infeasible(name: str, request: PinAllocationRequest) -> PinAllocationError:
        group = groups[name]
        routes = peripheral_lanes.get(name)
        blockers = {
            other.id for other in requests if (
                assigned.get(other.id) in compatible[request.id]
                or (
                    other.net != request.net
                    and (pad := held.get(other.net)) is not None
                    and request.net not in held
                    and _supports(pin_by_number[pad], request)
                )
            )
        }
        return PinAllocationError(
            "unsatisfied_pin_capability",
            f"no joint assignment; group {name!r} needs {len(group)} legal pins "
            f"including {request.capability!r}"
            + (" on one peripheral lane" if routes is not None else ""),
            requirement_id=requirement_id,
            capability=request.capability,
            count=len(group),
            evidence=[
                owner_evidence(other)
                for other in sorted(requests, key=_request_key)
                if other in group or other.id in blockers
            ] + (
                [
                    f"lanes[{member.id}]={sorted({routes[pad] for pad in compatible[member.id] if pad in routes})}"
                    for member in group
                ]
                if routes is not None else []
            ),
        )

    # Remove pin functions that cannot share a hardware peripheral with every
    # other signal in their bus, even before competing groups are placed.
    for name, routes in peripheral_lanes.items():
        group = groups[name]
        common = set.intersection(*(
            {routes[pad] for pad in compatible[request.id] if pad in routes}
            for request in group
        ))
        if not common:
            raise infeasible(name, group[0])
        for request in group:
            compatible[request.id] = tuple(
                pad for pad in compatible[request.id] if routes.get(pad) in common
            )

    by_gpio = {pin.gpio: pin.pin for pin in ordered_pins if pin.gpio is not None}
    contiguous_windows: dict[str, list[tuple[str, ...]]] = {}
    for group_name, group in groups.items():
        if not any(request.contiguous for request in group):
            continue
        routes = peripheral_lanes.get(group_name)
        windows = []
        for start in sorted(by_gpio):
            window = tuple(by_gpio.get(start + offset, "") for offset in range(len(group)))
            if (
                all(pin in compatible[request.id] for pin, request in zip(window, group, strict=True))
                and (routes is None or len({routes[pin] for pin in window}) == 1)
            ):
                windows.append(window)
        contiguous_windows[group_name] = windows

    # Reserve valid existing groups before any new request can consume their pins.
    pending: dict[str, list[PinAllocationRequest]] = {}
    for group_name in sorted(groups):
        group = groups[group_name]
        retained = tuple(
            prior.pin if (prior := existing_map.get(request.net)) else "" for request in group
        )
        if (
            len(set(retained)) == len(group)
            and all(
                pin not in used and pin in compatible[request.id]
                for request, pin in zip(group, retained, strict=True)
            )
            and (group_name not in contiguous_windows or retained in contiguous_windows[group_name])
            and (
                (routes := peripheral_lanes.get(group_name)) is None
                or len({routes[pin] for pin in retained}) == 1
            )
        ):
            used.update(retained)
            assigned.update((request.id, pin) for request, pin in zip(group, retained, strict=True))
        else:
            pending[group_name] = group

    # Prove oversubscribed capability pools before enumerating permutations of
    # interchangeable pads (e.g. many ADC channels after a fixed UART takes two).
    capacity_by_pool: dict[tuple[str, ...], int] = {}
    for name, group in pending.items():
        for request in group:
            pool = compatible[request.id]
            free = capacity_by_pool.get(pool)
            if free is None:
                free = sum(pin not in used for pin in pool)
            if not free:
                error = infeasible(name, request)
                error.evidence.extend(
                    owner_evidence(other)
                    for other in sorted(requests, key=_request_key)
                    if other not in group and compatible[other.id] == pool
                    and other.id not in assigned
                )
                raise error
            capacity_by_pool[pool] = free - 1

    remaining_steps = _PIN_SEARCH_LIMIT
    failure: PinAllocationError | None = None

    def try_choice(group: list[PinAllocationRequest]) -> None:
        nonlocal remaining_steps
        if not remaining_steps:
            raise PinAllocationError(
                "pin_allocation_inconclusive",
                f"pin allocation search reached its {_PIN_SEARCH_LIMIT}-choice limit",
                requirement_id=requirement_id,
                evidence=[f"search_limit={_PIN_SEARCH_LIMIT}", *map(owner_evidence, group)],
            )
        remaining_steps -= 1

    def assign_group(
        name: str, group: list[PinAllocationRequest], index: int = 0, lane: int | None = None,
    ) -> bool:
        nonlocal failure
        if index == len(group):
            return search()
        request = group[index]
        routes = peripheral_lanes.get(name)
        for pin in compatible[request.id]:
            if pin in used:
                continue
            choice_lane = routes[pin] if routes is not None else None
            if lane is not None and choice_lane != lane:
                continue
            try_choice(group)
            assigned[request.id] = pin
            used.add(pin)
            if assign_group(name, group, index + 1, choice_lane):
                return True
            used.remove(pin)
            del assigned[request.id]
        if failure is None:
            failure = infeasible(name, request)
        return False

    def available_windows(name: str) -> Iterator[tuple[str, ...]]:
        return (window for window in contiguous_windows[name] if used.isdisjoint(window))

    def scarcity(request: PinAllocationRequest) -> int:
        return sum(pin not in used for pin in compatible[request.id])

    def search() -> bool:
        nonlocal failure
        if not pending:
            return True
        # Try the most constrained group first, then backtrack within the joint budget.
        name = min(
            pending,
            key=lambda key: (
                sum(1 for _ in available_windows(key))
                if key in contiguous_windows
                else min(map(scarcity, pending[key])),
                -len(pending[key]),
                key,
            ),
        )
        group = pending.pop(name)
        if name in contiguous_windows:
            for window in available_windows(name):
                try_choice(group)
                used.update(window)
                assigned.update((request.id, pin) for request, pin in zip(group, window, strict=True))
                if search():
                    return True
                used.difference_update(window)
                for request in group:
                    del assigned[request.id]
            if failure is None:
                failure = infeasible(name, group[0])
        else:
            ordered = sorted(group, key=lambda request: (scarcity(request), _request_key(request)))
            if assign_group(name, ordered):
                return True
        pending[name] = group
        return False

    if not search():
        assert failure is not None
        raise failure
    return [
        RecipePinAllocation(net=request.net, pin=assigned[request.id], capability=request.capability)
        for request in sorted(requests, key=lambda request: request.net)
    ]


def requests_from_requirement(
    requirement: CircuitRequirement,
    *,
    fixed_ports: set[str] | frozenset[str] = frozenset(),
) -> list[PinAllocationRequest]:
    """Translate bounded architecture interfaces into exact capability requests."""
    requests: list[PinAllocationRequest] = []
    interfaces = set(requirement.interfaces)
    if "parallel_output" in interfaces:
        count = requirement.parameters.get("parallel_output_count")
        if not isinstance(count, int) or not 1 <= count <= 32:
            raise PinAllocationError(
                "invalid_parallel_output_count",
                "parallel_output_count must be an integer from 1 through 32",
                requirement_id=requirement.id,
            )
        for index in range(count):
            port = f"parallel_{index}"
            net = requirement.ports.get(port)
            if not net:
                raise _interface_port_error(
                    requirement, "parallel_output", [f"parallel_{i}" for i in range(count)]
                )
            requests.append(
                PinAllocationRequest(
                    id=port,
                    net=net,
                    capability="output",
                    group="parallel_output",
                    contiguous=True,
                )
            )
    for interface, members in FIXED_INTERFACES.items():
        if interface not in interfaces:
            continue
        if all(
            any(key in fixed_ports and requirement.ports.get(key) for key in keys)
            for keys, _ in members
        ) and not any(
            key not in fixed_ports and requirement.ports.get(key)
            for keys, _ in members
            for key in keys
        ):
            continue
        for keys, capability in members:
            # A recipe's programming UART and a separate application UART may
            # coexist. Do not reinterpret fixed device ports as application aliases.
            bindings = {
                key: requirement.ports[key]
                for key in keys
                if key not in fixed_ports and requirement.ports.get(key)
            }
            if len(set(bindings.values())) > 1:
                raise _interface_port_error(requirement, interface, list(keys), conflict=True)
            if not bindings:
                raise _interface_port_error(
                    requirement, interface, [" | ".join(names) for names, _ in members]
                )
            net = next(iter(bindings.values()))
            port = next(iter(bindings))
            requests.append(
                PinAllocationRequest(
                    id=port,
                    net=net,
                    capability=capability,
                    group=interface,
                )
            )
    for capability in ("input", "output", "touch"):
        requests.extend(
            PinAllocationRequest(id=name, net=net, capability=capability)
            for name, net in sorted(requirement.ports.items())
            if name == capability or name.startswith(f"{capability}_")
        )
    for interface, capability in (("pwm", "pwm"), ("adc", "adc")):
        if interface == "pwm" and interface not in interfaces:
            continue
        matching = sorted(
            (name, net)
            for name, net in requirement.ports.items()
            if name == interface or name.startswith(f"{interface}_")
        )
        if not matching and interface in interfaces:
            raise _interface_port_error(
                requirement, interface, [interface, f"{interface}_<id>"]
            )
        requests.extend(
            PinAllocationRequest(
                id=name,
                net=net,
                capability=capability,
            )
            for name, net in matching
        )
    return requests


_FIXED_PORT_CAPABILITIES = {
    "uart_tx": "uart-tx",
    "uart_rx": "uart-rx",
    "i2c_sda": "i2c-sda",
    "i2c_scl": "i2c-scl",
    "spi_sck": "spi-sclk",
    "spi_mosi": "spi-mosi",
    "spi_miso": "spi-miso",
    "spi_cs": "spi-cs",
    "spi_cs0": "spi-cs",
}


def allocate_requirement_pins(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    *,
    existing: list[RecipePinAllocation] | None = None,
    required_capabilities: dict[str, str] | None = None,
    required_reset_controls: dict[str, str] | None = None,
) -> list[RecipePinAllocation]:
    fixed_port_pins = definition.fixed_port_pins
    fixed_ports = (
        set(fixed_port_pins)
        if fixed_port_pins is not None
        else {port.name for port in definition.ports}
    )
    requests = [
        request
        for request in requests_from_requirement(requirement, fixed_ports=fixed_ports)
        if request.id not in fixed_ports
    ]
    pin_by_number = {pin.pin: pin for pin in definition.allocatable_pins}
    fixed_allocations: list[RecipePinAllocation] = []
    if fixed_port_pins is not None:
        for port, pin_number in sorted(fixed_port_pins.items()):
            net = requirement.ports.get(port)
            if not net:
                continue
            pin = pin_by_number.get(pin_number)
            capability = _FIXED_PORT_CAPABILITIES.get(port)
            if pin is None or capability is None or not _supports(
                pin,
                PinAllocationRequest(id=port, net=net, capability=capability),
            ):
                raise PinAllocationError(
                    "invalid_fixed_interface_pin",
                    f"fixed port {port!r} does not have its documented allocatable MCU pin",
                    requirement_id=requirement.id,
                    capability=capability,
                )
            fixed_allocations.append(
                RecipePinAllocation(net=net, pin=pin_number, capability=capability)
            )
        by_pin: dict[str, set[str]] = defaultdict(set)
        for allocation in fixed_allocations:
            by_pin[allocation.pin].add(allocation.net)
        conflicts = {pin: nets for pin, nets in by_pin.items() if len(nets) > 1}
        if conflicts:
            raise PinAllocationError(
                "conflicting_pin_capability",
                f"fixed MCU functions share a physical pad: {dict(conflicts)!r}",
                requirement_id=requirement.id,
            )
        existing_conflicts = {
            allocation.pin
            for allocation in existing or []
            for fixed in fixed_allocations
            if allocation.pin == fixed.pin and allocation.net != fixed.net
        }
        if existing_conflicts:
            raise PinAllocationError(
                "conflicting_pin_capability",
                f"existing allocation conflicts with fixed MCU interface pins {sorted(existing_conflicts)}",
                requirement_id=requirement.id,
            )
    reserved_pins = {allocation.pin for allocation in fixed_allocations}
    available_pins = tuple(
        pin for pin in definition.allocatable_pins if pin.pin not in reserved_pins
    )
    requested_nets = {request.net for request in requests}
    pins_by_gpio = {
        pin.gpio: pin for pin in definition.allocatable_pins
        if pin.gpio is not None and not pin.reserved
    }
    held: dict[str, str] = {}
    for port_name, net in sorted(requirement.ports.items()):
        match = re.fullmatch(r"gpio[_-]?(\d+)", port_name, re.IGNORECASE)
        if match is None or (fixed_port_pins is None and port_name in fixed_ports):
            continue
        pin = pins_by_gpio.get(int(match.group(1)))
        if pin is None or pin.pin in reserved_pins:
            raise PinAllocationError(
                "conflicting_pin_capability",
                f"explicit GPIO port {port_name!r} has no available physical pin",
                requirement_id=requirement.id,
                evidence=[
                    f"owner={requirement.id}.{port_name}; net={net}",
                    *(
                        f"owner={requirement.id}.{fixed_port}; net={requirement.ports[fixed_port]}; pad={pin.pin}"
                        for fixed_port, pad in sorted((fixed_port_pins or {}).items())
                        if pin is not None and pad == pin.pin and requirement.ports.get(fixed_port)
                    ),
                ],
            )
        previous = held.setdefault(net, pin.pin)
        if previous != pin.pin:
            raise PinAllocationError(
                "conflicting_pin_capability",
                f"net {net!r} names multiple explicit GPIO pins",
                requirement_id=requirement.id,
            )
        if net in requested_nets:
            continue
        requests.append(
            PinAllocationRequest(
                id=f"explicit_{port_name}",
                net=net,
                capability="gpio",
                allow_strapping=True,
            )
        )
        requested_nets.add(net)
    if required_capabilities:
        requests_by_net = {request.net: request for request in requests}
        fixed_by_net: dict[str, list[str]] = defaultdict(list)
        for allocation in [*(existing or []), *fixed_allocations]:
            fixed_by_net[allocation.net].append(allocation.pin)
        for port_name, net in requirement.ports.items():
            match = re.fullmatch(r"gpio[_-]?(\d+)", port_name, re.IGNORECASE)
            if match is not None:
                pin = pins_by_gpio.get(int(match.group(1)))
                fixed_by_net[net].append(pin.pin if pin is not None else "")
        for net, capability in required_capabilities.items():
            request = requests_by_net.get(net)
            if (
                request is None
                or not (
                    request.capability == capability
                    or (
                        capability in {"touch", "adc"}
                        and (
                            request.capability == "input"
                            or (request.capability == "gpio" and request.id.startswith("explicit_"))
                        )
                    )
                )
                or any(
                    prior.net == net
                    and prior.capability != capability
                    and not (capability in {"touch", "adc"} and prior.capability in {"input", "gpio"})
                    for prior in [*(existing or []), *fixed_allocations]
                )
            ):
                raise PinAllocationError(
                    "conflicting_pin_capability",
                    f"net {net!r} requires {capability!r} from its typed peer, "
                    "but its explicit MCU function is incompatible",
                    requirement_id=requirement.id,
                    capability=capability,
                )
            constrained = (
                request
                if request.capability == capability
                else request.model_copy(update={"capability": capability})
            )
            fixed = fixed_by_net.get(net, [])
            fixed_pins = set(fixed)
            if (
                len(fixed_pins) > 1
                or any(
                    pin_number not in pin_by_number
                    or not _supports(pin_by_number[pin_number], constrained)
                    for pin_number in fixed
                )
                or any(
                    other_net != net and fixed_pins.intersection(other_pins)
                    for other_net, other_pins in fixed_by_net.items()
                )
            ):
                raise PinAllocationError(
                    "conflicting_pin_capability",
                    f"net {net!r} requires {capability!r}, incompatible with fixed pins {fixed}; "
                    "repair the explicit pin assignment rather than silently reallocating it",
                    requirement_id=requirement.id,
                    capability=capability,
                )
            requests_by_net[net] = constrained
            if fixed:
                held[net] = fixed[0]
        requests = [requests_by_net[request.net] for request in requests]
    if required_reset_controls:
        requests_by_net = {request.net: request for request in requests}
        for net, control in required_reset_controls.items():
            request = requests_by_net.get(net)
            if control != "external_low" or request is None or request.capability not in {
                "gpio", "output", "pwm",
            }:
                raise PinAllocationError(
                    "unsupported_reset_control",
                    f"net {net!r} requires a documented reset-low-compatible MCU output; "
                    "bind it to an allocatable output and provide a qualified reset-bias contract",
                    requirement_id=requirement.id,
                )
            constrained = request.model_copy(update={"reset_control": control})
            explicit_pin = held.get(net)
            if explicit_pin is not None and not _supports(pin_by_number[explicit_pin], constrained):
                raise PinAllocationError(
                    "conflicting_reset_control",
                    f"net {net!r} explicitly selects pin {explicit_pin!r}, whose reset bias "
                    "does not establish compatibility with the external low bias; choose a "
                    "documented non-pull-up GPIO or a separately qualified circuit",
                    requirement_id=requirement.id,
                )
            if not any(_supports(pin, constrained) for pin in available_pins):
                raise PinAllocationError(
                    "unsupported_reset_control",
                    f"net {net!r} needs an externally low-biased output, but this MCU "
                    "has no available GPIO with documented reset pull-up absence; select "
                    "a qualified MCU or provide a separately qualified control circuit",
                    requirement_id=requirement.id,
                )
            requests_by_net[net] = constrained
        requests = [requests_by_net[request.net] for request in requests]
    peripheral_lanes = {
        group: lanes
        for group in sorted({request.group for request in requests if request.group})
        if (lanes := peripheral_pin_lanes(definition, group)) is not None
    }
    try:
        allocations = allocate_pins(
            available_pins,
            requests,
            existing=existing,
            held=held,
            requirement_id=requirement.id,
            peripheral_lanes=peripheral_lanes,
        )
    except PinAllocationError as exc:
        if not required_reset_controls or exc.code != "unsatisfied_pin_capability":
            raise
        # A newly introduced peer constraint may need a previously allocated
        # unconstrained signal's pad. Reallocate automatic assignments together;
        # explicit GPIO and fixed typed functions remain pinned.
        allocations = allocate_pins(
            available_pins, requests, held=held, requirement_id=requirement.id,
            peripheral_lanes=peripheral_lanes,
        )
    return sorted([*fixed_allocations, *allocations], key=lambda row: (row.net, row.pin))
