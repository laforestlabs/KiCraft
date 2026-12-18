"""Qualified, directly connected I²C targets. No layout or external cable assumptions."""
from __future__ import annotations

from math import fsum

from ..part_identity import reviewed_part
from ..qwiic import LOW_V, MIN_SINK_A, STANDARD_RISE_S, resistance_bounds


def strap_options(definition) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """Map low-to-high address bits through the actual recipe pins, not family names."""
    if not definition.exact_part or not any(p.default_tie == 'gnd' for p in definition.ports):
        return ()
    device = reviewed_part(definition.exact_part)
    if not device:
        return ()
    contract = device.support_network.get('address_strap', {})
    bits = contract.get('binary_ports')
    if not bits:
        return ()
    roles = [part.role for part in definition.parts if part.mpn == definition.exact_part]
    if len(roles) != 1:
        return ()
    pins = {p.pin: p.net for p in definition.pins if p.role == roles[0]}
    defaults = {p.name for p in definition.ports if p.direction == 'input' and p.default_tie == 'gnd'}
    if any(bit not in defaults or pins.get(device.port_pins[bit]) != bit for bit in bits):
        return ()
    if 'addresses' in contract:
        addresses = [contract['addresses'][role] for role in contract['straps']]
    else:
        addresses = range(contract['base'], contract['base'] + (1 << len(bits)))
    return tuple((address, tuple(port for i, port in enumerate(bits) if number & (1 << i)))
                 for number, address in enumerate(addresses))


def local_bias(definition, supply):
    """Bounds on each fitted line, or no proof if this is not a local bias pair."""
    bounds = []
    for line in ('sda', 'scl'):
        role = line + '_pullup'
        parts = [part for part in definition.parts if part.role == role]
        nets = [pin.net for pin in definition.pins if pin.role == role]
        if len(parts) != 1 or parts[0].quantity != 1 or sorted(nets) != sorted((supply, line)):
            return ()
        bounds.append(resistance_bounds(parts[0].value))
    return tuple(bounds)


class AddressExhausted(ValueError):
    """No distinct address assignment; not a power, bias or pin conflict."""


class SinkExhausted(ValueError):
    """Parallel pull-ups exceed the direct segment's sink capability."""


def allocate_bus(targets, voltage):
    """Assign distinct addresses, then check the parallel network at both tolerance limits.

    Each target carries a domain of (address, high straps) and two resistance intervals.
    Augmenting paths let a narrower domain displace a previous choice without a product search.
    """
    assigned = {}

    def place(index, seen):
        for address, high in targets[index][0]:
            if address in seen:
                continue
            seen.add(address)
            if address not in assigned or place(assigned[address][0], seen):
                assigned[address] = index, high
                return True
        return False

    # Prefer the lowest address on the first instance for symmetric devices.
    for index in reversed(range(len(targets))):
        if not place(index, set()):
            raise AddressExhausted('Shared I2C requires proven non-overlapping target addresses; '
                                   'the direct bus has no remaining legal strap. Use a separate qualified segment.')
    for line, name in enumerate(('SDA', 'SCL')):
        check_bias(name, [bias[line] for _, bias in targets], voltage)
    return {index: (address, high) for address, (index, high) in assigned.items()}


def check_bias(name, pulls, voltage):
    """Check one fitted line at the direct-bus operating limit."""
    if not pulls:
        raise ValueError(f'{name}: missing pull-up.')
    strong = fsum(1 / low for low, _ in pulls)
    weak = fsum(1 / high for _, high in pulls)
    if (voltage - LOW_V) * strong > MIN_SINK_A:
        raise SinkExhausted(f'{name}: parallel pull-ups exceed the 3 mA sink budget at {voltage:g} V.')
    if 0.8473 * 100e-12 / weak > STANDARD_RISE_S:
        raise ValueError(f'{name}: pull-ups cannot support 100 pF at standard speed.')
