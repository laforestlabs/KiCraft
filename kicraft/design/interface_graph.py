"""Lower local interface relationships to ordinary architecture intent.

No pin guessing: endpoint order is explicit, identical peer keys may be
inherited, and only a requested shared bus may broadcast to array members.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .architecture_intent import IntentSignal, _catalog, _resolve_port
from .lowering import registered_lowerers
from .models import BlockConnection
from .recipes.pin_allocator import FIXED_INTERFACES
from .recipes.registry import registered_recipes


class InterfaceEnd(BaseModel):
    model_config = ConfigDict(extra='forbid')
    owner: str = Field(description='Local requirement ID for the whole bank, never a block or net.')
    capability: Literal['input', 'output', 'pwm', 'adc', 'i2c_controller', 'contacts',
                        'required_inputs', 'required_outputs'] | None = Field(
        default=None, description='Request compiler allocation instead of specifying ports. Width comes from peers.')
    ports: list[str] = Field(default_factory=list, max_length=512, description=(
        'Ordered contact keys per member. Inclusive vector syntax: pin1..pin8. '
        'Omit on targets only to use the identical source keys.'))


class InterfaceLink(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(pattern=r'^[A-Za-z][A-Za-z0-9_]{0,47}$')
    signal_type: Literal['digital', 'analog', 'clock', 'bus', 'rf', 'other']
    mode: Literal['parallel', 'shared'] = 'parallel'
    source: InterfaceEnd
    targets: list[InterfaceEnd] = Field(min_length=1, max_length=256)
    rails: list[str] = Field(default_factory=list, max_length=32)


_VECTOR = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*?)(0|[1-9][0-9]{0,3})\.\.\1(0|[1-9][0-9]{0,3})')


def _keys(end):
    keys = []
    for key in end.ports:
        if '..' in key:
            span = _VECTOR.fullmatch(key)
            if not span or not 0 <= int(span[3]) - int(span[2]) < 512:
                raise ValueError(f'{end.owner}: invalid inclusive contact vector {key!r}')
            keys.extend(f'{span[1]}{i}' for i in range(int(span[2]), int(span[3]) + 1))
        else:
            keys.append(key)
        if len(keys) > 512:
            raise ValueError(f'{end.owner}: too many channels')
    return keys


def compile_links(parts, arrays, links, power):
    """Construct physical nets and project the same graph to functional blocks."""
    by_id = {row.id: row for row in parts}
    if len(by_id) != len(parts):
        raise ValueError('duplicate requirement in interface graph')
    groups = {name: [name] for name in by_id}
    for group in arrays:
        name = group.template.id
        if name in groups:
            raise ValueError(f'{name}: ambiguous array identity')
        groups[name] = [f'{name}{i}' for i in range(group.start, group.end + 1)]
    recipes = tuple(registered_recipes())
    lowerers = {family: row for row in registered_lowerers() for family in row.families}
    catalogs = {}
    occupied = {}
    edges = {}
    nets = []
    origins = []
    names = {'GND', 'NC', *(name.upper() for name in power.rails)}
    remaining = 4096

    def catalog_for(owner):
        if owner not in catalogs:
            catalogs[owner] = _catalog(by_id[owner], recipes, lowerers)
        return catalogs[owner]

    def allocate(end, width, source):
        capability = end.capability
        if not capability:
            return _keys(end)
        if capability in {'contacts', 'required_inputs', 'required_outputs'}:
            members = groups.get(end.owner)
            if end.ports or not members:
                raise ValueError(f'{end.owner}: expected a local bank without explicit ports')
            # Arrays are expanded from one template. contacts() still checks
            # every member for aliases, collisions and actual contact authority.
            owner = members[0]
            catalog = catalog_for(owner)
            if not catalog or catalog.source == 'declared':
                raise ValueError(f'{owner}: allocation requires a registered contact contract')
            if capability == 'contacts':
                if by_id[owner].role != 'connector' or not catalog.lowerer or not 1 <= width <= 512:
                    raise ValueError(f'{owner}: allocation requires a numbered connector and a known peer width')
                banks = 1 if link.mode == 'shared' and not source else len(members)
                if width % banks:
                    raise ValueError(f'{owner}: {width} lanes cannot be divided over {banks} identical connectors')
                keys = [f'pin{i+1}' for i in range(width // banks)]
                if not all((resolved := _resolve_port(by_id[owner], catalog, key))
                           and resolved[1] in {'bidirectional', 'passive'} for key in keys):
                    raise ValueError(f'{owner}: connector cannot expose this many numbered passive contacts')
                return keys
            direction = 'output' if source else 'input'
            if capability != f'required_{direction}s' or not catalog.recipe:
                raise ValueError(f'{owner}: requested bank does not match recipe direction')
            keys = [p.name for p in catalog.recipe.definition.ports
                    if p.direction == direction and p.required and not p.default_tie]
            if not keys:
                raise ValueError(f'{owner}: no required {direction} bank')
            return keys
        if end.ports or end.owner not in by_id:
            raise ValueError(f'{end.owner}: allocate on one local controller without explicit ports')
        catalog = catalog_for(end.owner)
        if (not catalog or not catalog.recipe or not catalog.recipe.definition.allocatable_pins
                or by_id[end.owner].role != 'mcu_core'):
            raise ValueError(f'{end.owner}: allocation requires a reviewed MCU with allocatable pins')
        if capability == 'i2c_controller':
            if not source or link.signal_type != 'bus' or link.mode != 'shared':
                raise ValueError('i2c_controller requires an explicit shared bus source')
            return [aliases[0] for aliases, _ in FIXED_INTERFACES[capability]]
        if source != (capability in {'output', 'pwm'}) or link.signal_type != (
            'analog' if capability == 'adc' else 'digital'
        ):
            raise ValueError(f'{end.owner}: incompatible allocation direction or signal type for {capability}')
        if not 1 <= width <= 512:
            raise ValueError(f'{link.id}: allocation needs a concrete peer bank of 1..512 channels')
        # Logical capabilities only. The recipe pin allocator owns pad selection,
        # exclusions, reset compatibility, fixed peripherals and capacity checks.
        return [f'{capability}_{link.id.lower()}_{i}' for i in range(width)]

    def contacts(end, keys):
        nonlocal remaining
        if end.owner not in groups or not keys:
            raise ValueError(f'{end.owner}: expected a local owner and nonempty source ports')
        owners = groups[end.owner]
        remaining -= len(owners) * len(keys)
        if remaining < 0:
            raise ValueError('interface graph exceeds 4096 contact bindings')
        result = []
        for owner in owners:
            part = by_id[owner]
            catalog = catalog_for(owner)
            for key in keys:
                resolved = catalog and _resolve_port(part, catalog, key)
                if not resolved:
                    choices = sorted(catalog.directions) if catalog else []
                    raise ValueError(f'{owner}.{key}: no such contact; fixed ports: {choices}')
                port, _ = resolved
                endpoint = f'{owner}.{port}'
                if endpoint in occupied:
                    raise ValueError(f'{endpoint}: already bound by {occupied[endpoint]}; use one shared link for fanout')
                occupied[endpoint] = link.id
                result.append(endpoint)
        return result

    def project(src, dst, kind, description):
        a = by_id[src.partition('.')[0]].functional_blocks
        b = by_id[dst.partition('.')[0]].functional_blocks
        if len(a) != 1 or len(b) != 1:
            raise ValueError(f'{src} to {dst}: expected one functional block per linked owner')
        if a != b:
            edges.setdefault((a[0], b[0], kind), description)

    seen = set()
    for index, link in enumerate(links):
        if link.id in seen:
            raise ValueError(f'{link.id}: duplicate link ID')
        seen.add(link.id)
        width = 0
        if link.source.capability in {'output', 'pwm', 'contacts'}:
            peer = next((end for end in link.targets if (end.ports and not end.capability)
                         or end.capability == 'required_inputs'), None)
            if peer is not None:
                width = len(allocate(peer, 0, False))
                if link.mode == 'parallel':
                    width *= len(groups.get(peer.owner, ()))
        keys = allocate(link.source, width, True)
        sources = contacts(link.source, keys)
        if len(nets) + len(sources) > 512:
            raise ValueError('more than 512 expanded signals')
        peers = [[] for _ in sources]
        for target in link.targets:
            target_keys = allocate(target, len(sources), False) if target.ports or target.capability else keys
            destinations = contacts(target, target_keys)
            if link.mode == 'shared':
                if len(sources) != len(keys) or len(target_keys) != len(keys):
                    raise ValueError(f'{link.id}: shared bus needs one source and matching per-member widths')
            elif len(destinations) != len(sources):
                raise ValueError(f'{link.id}: channel mismatch: {len(sources)} source, {len(destinations)} target; no implicit broadcast')
            for lane, dst in enumerate(destinations):
                channel = lane % len(sources)
                peers[channel].append(dst)
                project(sources[channel], dst, link.signal_type, link.id)
        for lane, src in enumerate(sources):
            name = link.id if len(sources) == 1 else f'{link.id}_{lane}'
            if name.upper() in names:
                raise ValueError(f'{name}: generated net shadows a rail or another link')
            names.add(name.upper())
            nets.append(IntentSignal(name=name, from_ref=src, to=peers[lane], rails=link.rails))
            origins.append(f'links.{index}')

    for part in parts:
        loads = [part.supply, *part.supply_bindings.values(), *part.ties.values()]
        for name in loads:
            rail = power.rails.get(name)
            if rail and rail.voltage and rail.from_ref and rail.from_ref.partition('.')[0] in by_id:
                project(rail.from_ref, part.id, 'power', name)
    connections = [BlockConnection(from_block=a, to_block=b, signal_type=kind, description=label)
                   for (a, b, kind), label in edges.items()]
    if len(connections) > 256:
        raise ValueError('more than 256 functional connections')
    return nets, connections, origins
