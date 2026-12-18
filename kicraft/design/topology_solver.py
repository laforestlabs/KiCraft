"""Discover local implementations from engineering services and registered contracts.

No project, provider or publication authority. A complete assignment is only a
candidate; the caller must compile it through the normal electrical gates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import fsum

from .capability_index import capabilities
from .lowering import lowerer_port_direction
from .models import BlockConnection
from .part_identity import (
    class_counts_contacts, lowerer_witnesses_physical_class, matches_emitted_part, reviewed_record_realizes_class,
)
from .power_range import INPUT_VOLTAGE_SUBJECTS, input_voltage_range_unqualified
from .recipes.i2c import AddressExhausted, SinkExhausted, allocate_bus, local_bias, strap_options
from .recipes.registry import registered_recipes
from .recipes.resolver import converter_electrical_candidates, converter_recipe_facts


@dataclass(frozen=True)
class Choice:
    key: str
    exact: str | None = None
    parameters: tuple = ()
    supply: str | None = None
    current: float | None = None
    ceiling: float | None = None
    protocols: tuple = ()
    contacts: tuple = ()
    addresses: tuple = ()
    bias: tuple = ()
    capacity: tuple = ()
    programming_header: str | None = None


@dataclass(frozen=True)
class Variable:
    owner: str
    function: str
    ids: tuple[str, ...]
    count: int
    choices: tuple[Choice, ...]


@dataclass(frozen=True)
class Conflict:
    owners: frozenset[str]
    reason: str


class ConstraintFailure(ValueError):
    def __init__(self, reason, *owners, bus_conflict=None):
        super().__init__(reason)
        self.conflict = Conflict(frozenset(owners), reason)
        self.bus_conflict = bus_conflict


SWITCH = 'tca9548a-i2c-switch@1'


# Direction and capacity are checked again using the actual recipe, not this
# role classification. These are services, not a catalog of designs.
_ROLES = {
    'dc_entry': ('power_input', 'power'), 'dc_delivery': ('connector', 'interface'),
    'regulation': ('regulator', 'power'), 'controller': ('mcu_core', 'process'),
    'digital_input': ('user_io', 'sense'), 'logic_indicator': ('driver', 'drive'),
    'power_indicator': ('driver', 'drive'), 'i2c_peripheral': ('sensor', 'sense'),
    'digital_output': ('connector', 'interface'), 'digital_input_bank': ('connector', 'interface'),
}


def _facts(ir):
    """Use normalized SI evidence; an unscoped voltage is not an inlet."""
    values = defaultdict(set)
    claims = defaultdict(list)
    axes = {**dict.fromkeys(INPUT_VOLTAGE_SUBJECTS, 'vin'),
            'output-voltage': 'vout', 'load-voltage': 'vout',
            'output-current': 'amps', 'load-current': 'amps'}
    for row in ir.limits:
        if row.strength not in {None, 'required'}:
            continue
        axis = axes.get(row.normalized_quantity)
        if not axis:
            if row.normalized_unit in {'V', 'A'}:
                return {}, {}
            continue
        if axis == 'vin' and row.relation == 'range':
            axis = 'vin_range'
        elif row.relation != 'equal' and not (axis == 'amps' and row.relation == 'minimum'):
            return {}, {}
        if row.normalized_unit != ('A' if axis == 'amps' else 'V'):
            return {}, {}
        values[axis].add(row.normalized_values)
        if row.id in ir.open_ids:
            claims[axis].append(row.id)
    if any(len(v) != 1 or min(v)[0] <= 0 for v in values.values()):
        raise ConstraintFailure('Conflicting or nonpositive electrical operating points; specify each domain separately.',
                                *(identifier for ids in claims.values() for identifier in ids))
    points = {k: next(iter(v)) for k, v in values.items()}
    bounds = points.pop('vin_range', None)
    levels = {k: v[0] for k, v in points.items()}
    if bounds is not None:
        nominal = levels.get('vin')
        claims['vin'].extend(claims.pop('vin_range', ()))
        if nominal is not None and not bounds[0] <= nominal <= bounds[1]:
            raise ConstraintFailure('The nominal input voltage is outside the required input voltage range.',
                                    *claims['vin'])
        levels['vin'] = bounds
    return levels, claims


def _matches(cap, demand):
    if demand is None:
        return True
    if demand.features.intersection(cap.features) or demand.component_class in cap.families:
        return True
    if cap.kind == 'lowerer':
        return lowerer_witnesses_physical_class(cap.key, demand.component_class)
    return False


def forced_constructors(ir):
    """Project singleton domains into a still-open network.

    A multi-device assembly may carry several orders. Only a principal
    selector that itself proves the user's order can force a constructor.
    Never use a supporting part to elect a whole circuit.
    """
    if not ir.named_parts or not ir.demands:
        return {}
    registry = [cap for cap in capabilities() if cap.kind == 'recipe' and cap.selectable
                and cap.definition.maturity == 'production' and cap.definition.family
                and cap.definition.exact_part]
    forced = {}
    for name in ir.named_parts:
        candidates = [cap for cap in registry if matches_emitted_part(name, cap.definition.exact_part)]
        pairs = [(d, cap) for d in ir.demands for cap in candidates if _matches(cap, d)]
        if len(pairs) != 1:
            continue
        demand, choice = pairs[0]
        if demand.id in forced and forced[demand.id] != choice:
            # One class can contain two different explicit orders. A single
            # template would erase that distinction.
            return {}
        forced[demand.id] = choice
    return forced


def _options(function, demand, registry, vin, rail, amps, obligations):
    if function == 'regulation':
        eligible = converter_electrical_candidates(
            registered_recipes(), input_bounds_v=vin if isinstance(vin, tuple) else (vin, vin),
            output_v=rail, bound_ports=dict(input='power', output='power', gnd='power'),
            obligations=obligations,
        )
        accepted = {c.key for c in registry if c.kind == 'recipe' and _matches(c, demand)}
        for part in eligible:
            facts = converter_recipe_facts(part)
            if (part.recipe in accepted and rail in facts['output_voltages_v']
                    and part.rated_output_current_a >= amps):
                yield Choice(part.recipe, part.exact_part, (('output_voltage', rail),), 'input',
                             ceiling=part.rated_output_current_a)
        return
    if function in {'power_indicator', 'logic_indicator'}:
        # The resistor constructor requires a reviewed diode with this pad map.
        # Bound the worst-case current using zero forward drop and 5% resistor tolerance.
        for cap in registry:
            if (cap.kind != 'lowerer' or not {'drive', 'gnd'} <= cap.required
                    or not {'rail_voltage', 'led_vf', 'target_current_ma'} <= set(cap.parameter_keys)):
                continue
            for item in registry:
                if (item.kind != 'part' or not reviewed_record_realizes_class(item.definition, demand.component_class)
                        or item.port_pins != {'anode': '2', 'cathode': '1'}):
                    continue
                vf = item.operating_limits.get('forward_voltage_v')
                rating = item.operating_limits.get('forward_current_ma')
                if not vf or not rating or not 0 < vf < rail <= 5.5:
                    continue
                worst = rail / ((rail - vf) * 0.95)
                if worst > min(4, rating):
                    continue
                yield Choice(cap.key, item.key.upper(), (('rail_voltage', rail), ('led_vf', vf),
                             ('target_current_ma', 1.0)), current=worst / 1000, contacts=('drive',))
        return
    for cap in registry:
        if cap.kind == 'part' or not _matches(cap, demand):
            continue
        if cap.kind == 'lowerer':
            definition = cap.definition
            if definition.required_parameter_keys:
                continue
            if function in {'dc_entry', 'dc_delivery'}:
                if all(lowerer_port_direction(definition, p) for p in ('positive', 'negative')):
                    yield Choice(cap.key, protocols=cap.external_protocols, contacts=('positive', 'negative'))
            elif function == 'digital_input' and {'signal', 'vdd', 'gnd'} == cap.required:
                if 'pull_policy' in cap.parameter_keys and 'voltage' in cap.parameter_keys:
                    yield Choice(cap.key, parameters=(('pull_policy', 'external'), ('voltage', rail)),
                                 supply='vdd', contacts=('signal',))
            elif function in {'digital_output', 'digital_input_bank'} and all(
                lowerer_port_direction(definition, p) for p in ('pin1', 'pin2')
            ):
                yield Choice(cap.key, contacts=('pin1', 'pin2'))
            continue
        definition = cap.definition
        if function == 'dc_entry':
            # A power-only receptacle, not a data device, PD controller or CC monitor.
            if (vin == 5 and 'usb-c' in cap.external_protocols and cap.required == {'vbus', 'gnd'}
                    and cap.directions.get('vbus') == 'power'):
                yield Choice(cap.key, definition.exact_part, protocols=cap.external_protocols,
                             contacts=('vbus', 'gnd'))
            continue
        if function not in {'controller', 'i2c_peripheral'}:
            continue
        if len(cap.voltage_ranges) != 1 or cap.required_parameters:
            continue
        supply, = cap.voltage_ranges
        low, high = cap.voltage_ranges[supply]
        if not low <= rail <= high:
            continue
        needed = cap.required - {supply, 'gnd'} - {p.name for p in definition.ports if p.default_tie}
        header = None
        addresses = bias = ()
        if function == 'controller':
            if not definition.allocatable_pins or needed or cap.parameter_defaults.get('logic_voltage_v', rail) != rail:
                continue
            header = next((part.value for part in definition.parts
                           if part.role in {'program_header', 'updi_header', 'swd_header'}), None)
            if not header:
                continue
            ports = ()
        else:
            if not {'sda', 'scl'} <= cap.directions.keys() or needed - {'sda', 'scl'}:
                continue
            ports = ('sda', 'scl')
            addresses = strap_options(definition)
            bias = local_bias(definition, supply)
            if not addresses or not bias:
                continue
        yield Choice(cap.key, definition.exact_part, supply=supply, current=cap.reservations.get(supply),
                     protocols=cap.external_protocols, contacts=ports, addresses=addresses, bias=bias,
                     capacity=tuple(cap.capacity.items()), programming_header=header)


def project_power(fragment):
    """A direct-drive LED takes both information and current from the same pad."""
    owners = {r.id: r.functional_blocks[0] for r in fragment.requirements}
    loads = {r.id for r in fragment.requirements if 'target_current_ma' in r.parameters}
    seen = set()
    for signal in fragment.signals:
        for endpoint in signal.peers():
            owner, _, port = endpoint.partition('.')
            if owner in loads and port == 'drive':
                pair = owners[signal.from_ref.partition('.')[0]], owners[owner]
                if pair not in seen:
                    seen.add(pair)
                    fragment.connections.append(BlockConnection(
                        from_block=pair[0], to_block=pair[1], signal_type='power',
                        description='Series-limited diode current sourced by controller outputs.'))


def _fit_channels(variables):
    required = Counter()
    for v in variables:
        if v.function in {'digital_input', 'digital_input_bank'}:
            required['input'] += v.count
        elif v.function in {'digital_output', 'logic_indicator'}:
            required['output'] += v.count
        elif v.function == 'i2c_peripheral':
            required['i2c-sda'] = required['i2c-scl'] = 1
    for i, v in enumerate(variables):
        if v.function != 'controller':
            continue
        legal = []
        for c in v.choices:
            capacity = dict(c.capacity)
            if all(capacity.get(k, 0) >= n for k, n in required.items()):
                legal.append(c)
        if not legal:
            raise ConstraintFailure(f'{v.owner}: no compatible controller provides {dict(required)}.', v.owner)
        # Pin overlap and reservations are adjudicated by the real pin allocator.
        legal.sort(key=lambda c: (dict(c.capacity).get('gpio', 0), c.key))
        variables[i] = replace(v, choices=tuple(legal))


def _switched_bus(targets, segments, switch, rail):
    from .recipes.tca9548a import SWITCH_ADDRESS, check_switched_bias

    upstream = local_bias(switch.definition, 'vdd')
    if not upstream:
        raise ValueError('Missing switch bias evidence.')
    bus = []
    for channel, size in enumerate(segments):
        group = targets[len(bus):len(bus) + size]
        addresses = allocate_bus(group, rail)
        for lane, name in enumerate(('SDA', 'SCL')):
            check_switched_bias(name, [upstream[lane]], [bias[lane] for _, bias in group], rail)
        for index in range(size):
            address, high = addresses[index]
            if address == SWITCH_ADDRESS:
                raise ValueError('Target aliases the upstream switch address.')
            bus.append((address, high, channel))
    return bus


def _bind(variables, choices, vin, rail, interface_ids, switch, segments):
    blocks, parts, links = [], [], []
    roles = {row.function: row.owner for row in variables}
    # Use deterministic local identifiers, independent of provider labels.
    ids = {v.owner: f'node_{n}_' for n, v in enumerate(variables)}
    source = roles['dc_entry']
    inlet = choices[source].contacts[0]
    rails = {'VIN': {'voltage': vin, 'from': f'{ids[source]}.{inlet}'}}
    load = 'VIN'
    if 'regulation' in roles:
        converter = roles['regulation']
        load = 'VOUT'
        rails[load] = {'voltage': rail, 'from': f'{ids[converter]}.output'}
    controller = ids[roles['controller']] if 'controller' in roles else None
    peripherals = []
    targets = [v for v in variables if v.function == 'i2c_peripheral']
    if targets:
        try:
            domains = [(choices[v.owner].addresses, choices[v.owner].bias)
                       for v in targets for _ in range(v.count)]
            if switch:
                bus = _switched_bus(domains, segments, switch, rail)
            else:
                assigned = allocate_bus(domains, rail)
                bus = [(*assigned[i], None) for i in range(len(domains))]
        except ValueError as exc:
            owners = [v.owner for v in targets]
            conflict = None
            if isinstance(exc, (AddressExhausted, SinkExhausted)) and not switch and rail == 3.3:
                kind = 'i2c_address_exhausted' if isinstance(exc, AddressExhausted) else 'i2c_sink_exhausted'
                conflict = kind, [dict(owner=v.owner, count=v.count, order=choices[v.owner].exact,
                                       addresses=[a for a, _ in choices[v.owner].addresses]) for v in targets]
            raise ConstraintFailure(f'{", ".join(owners)}: {exc}', *owners, bus_conflict=conflict) from exc
    conditions = []
    for index, v in enumerate(variables):
        choice = choices[v.owner]
        name = f'CIRCUIT {index + 1}'
        role, category = _ROLES[v.function]
        owned = [*v.ids, *interface_ids.get(v.owner, ())]
        blocks.append(dict(name=name, category=category, purpose=v.function.replace('_', ' '), obligation_ids=owned))
        part = dict(id=ids[v.owner], sheet=name, role=role, family=choice.key, instances=v.count,
                    functional_blocks=[name], obligation_ids=owned, parameters=dict(choice.parameters))
        if choice.exact:
            part['exact_part'] = choice.exact
        if choice.programming_header:
            conditions.append(f'{name}: use the {choice.programming_header} program header supplied by '
                              f'{choice.key}; match programmer levels to the {rail:g} V domain.')
        if choice.supply:
            part['supply_bindings'] = {choice.supply: 'VIN' if v.function == 'regulation' else load}
        if v.function == 'dc_entry':
            part['ties'] = {choice.contacts[1]: 'GND'}
        elif v.function == 'dc_delivery':
            part['ties'] = {choice.contacts[0]: load, choice.contacts[1]: 'GND'}
        elif v.function == 'power_indicator':
            part['ties'] = {'drive': load, 'gnd': 'GND'}
        elif v.function == 'i2c_peripheral':
            # Identical-part arrays share their ties. Materialize each target
            # separately so its actual pin map carries the chosen address.
            for n in range(1, v.count + 1):
                identifier = part['id'] if v.count == 1 else f"{part['id']}{n}"
                address, high, channel = bus[len(peripherals)]
                target = dict(part, id=identifier, instances=1)
                if high:
                    target['ties'] = {port: load for port in high}
                parts.append(target)
                peripherals.append({'owner': identifier})
                path = '' if channel is None else f'channel {channel}, '
                conditions.append(f'{identifier}: {path}I2C 7-bit address {address:#04x}.')
            continue
        elif v.function in {'digital_output', 'digital_input_bank', 'digital_input', 'logic_indicator'}:
            if len(choice.contacts) == 2:
                part['ties'] = {choice.contacts[1]: 'GND'}
            outgoing = v.function in {'logic_indicator', 'digital_output'}
            peer = {'owner': part['id'], 'ports': [choice.contacts[0]]}
            core = {'owner': controller, 'capability': 'output' if outgoing else 'input'}
            links.append(dict(id=f'CHANNEL_{index}', source=core if outgoing else peer,
                              targets=[peer if outgoing else core], signal_type='digital'))
        if v.function in {'power_indicator', 'logic_indicator'}:
            conditions.append(f'{name}: 1 mA nominal indicator target with E24 series limiting; check brightness and forward drop before use.')
        if v.function == 'digital_input':
            conditions.append(f'{name}: external pull for a defined idle state; account for polarity in firmware.')
        parts.append(part)
    if switch:
        name = 'BUS SELECT'
        blocks.append(dict(name=name, category='interface', purpose='Select independent I2C segments'))
        parts.append(dict(id='selector', sheet=name, role='bus_interface', family=switch.key,
                          exact_part=switch.definition.exact_part, functional_blocks=[name],
                          parameters={'channels': len(segments)}, supply_bindings={'vdd': load}))
        offset = 0
        for index, size in enumerate(segments):
            links.append(dict(id=f'SEGMENT_{index}', mode='shared', signal_type='bus',
                              source=dict(owner='selector', ports=[f'sd{index}', f'sc{index}']),
                              targets=[dict(row, ports=['sda', 'scl'])
                                       for row in peripherals[offset:offset + size]]))
            offset += size
        peripherals = [dict(owner='selector')]
        conditions.append('I2C switch 0x70: firmware must write all-off (0) then a one-hot mask '
                          '(1 << channel), each with STOP. Never enable multiple channels. '
                          'Include switch and upstream wiring in each active path capacitance budget.')
    if peripherals:
        conditions.append('I2C standard mode, 100 kHz with total bus capacitance at most 100 pF; '
                          'check rise time and pull-up loading before use.')
        links.append(dict(id='CONTROL', mode='shared', signal_type='bus',
                          source=dict(owner=controller, capability='i2c_controller'), targets=peripherals))
    return dict(blocks=blocks, requirements=parts, power=dict(rails=rails), links=links,
                operating_conditions=conditions, comms_protocols=['i2c'] if peripherals else [])


def solve(source, ir, validate, *, segments=None):
    """Finite-domain search. None means unknown engineering, not an invalid solution.

    Once a complete domain exists, failure is terminal, never permission to
    replace rejected circuitry with an unconstrained model proposal.
    """
    if not ir.services or any(s.function == 'independent' for s in ir.services):
        return None
    demands = {row.id: row for row in ir.demands}
    facts = {row.original_obligation_id: row for row in source.obligations if row.original_obligation_id in ir.open_ids}
    services = {s.owner: s.function for s in ir.services if s.owner in facts}
    if not services or not demands.keys() <= services.keys():
        return None
    if len(services) != len(ir.services):
        raise ConstraintFailure('Several electrical roles use the same obligation. Separate independent demands.')
    if len({s.owner for s in source.services}) != len(source.services):
        raise ConstraintFailure('Separate independent and connected electrical demands.')
    if source.evidence and source.evidence.contradictions:
        raise ConstraintFailure(source.evidence.contradictions[0].text)
    counts = Counter(services.values())
    if counts['dc_entry'] != 1 or counts['controller'] > 1 or counts['regulation'] > 1:
        return None
    if any(counts[f] for f in ('digital_input', 'logic_indicator', 'i2c_peripheral', 'digital_output', 'digital_input_bank')) and not counts['controller']:
        return None
    if any(k not in demands and (role != 'regulation' or facts[k].kind != 'conversion') for k, role in services.items()):
        return None
    if set(ir.unresolved).intersection(ir.open_ids):
        return None
    levels, claims = _facts(ir)
    if 'vin' not in levels:
        return None
    vin = levels['vin']
    vin_range = isinstance(vin, tuple)
    vin_low, vin_high = vin if vin_range else (vin, vin)
    range_scope = (' The input endpoint exceeds the deterministic ±24 V scope.'
                   if vin_range and max(abs(vin_low), abs(vin_high)) > 24 else '')
    if 'vout' not in levels:
        if vin_range:
            raise ConstraintFailure(input_voltage_range_unqualified(vin) + range_scope,
                                    *claims['vin'], *(o for o, f in services.items() if f == 'dc_entry'))
        if counts['regulation']:
            return None
    rail = levels.get('vout', vin)
    if rail != vin and not counts['regulation']:
        if counts['dc_delivery'] != 1 or ir.transfers:
            return None
        # A distinct required delivery voltage implies a conversion, not a
        # second external supply. Its implementation owns the output limits.
        services['derived.regulation'] = 'regulation'
        counts['regulation'] += 1
    if any(t.input_kind not in {'DC power', 'USB-C input power'} or t.output_kind != 'DC power'
           or t.behavior not in {'step down', 'step up', 'DC-DC conversion'} for t in ir.transfers):
        return None
    for transfer in ir.transfers:
        if ((transfer.behavior == 'step down' and vin_low <= rail)
                or (transfer.behavior == 'step up' and vin_high >= rail)):
            raise ConstraintFailure(f'{transfer.id}: conversion direction contradicts the input and output limits.',
                                    transfer.id, *claims['vin'], *claims['vout'])
    if 'amps' in levels and counts['dc_delivery'] != 1:
        return None
    if abs(rail) > 24 or (not vin_range and abs(vin) > 24):
        if vin_range:
            raise ConstraintFailure(f'Output rail {rail:g} V exceeds the deterministic ±24 V scope.' + range_scope,
                                    *claims['vin'], *claims['vout'])
        return None
    registry = tuple(c for c in capabilities() if c.selectable)
    claimed = set()
    variables = []
    for owner, function in sorted(services.items()):
        node = demands.get(owner)
        count = node.count if node else 1
        if node and class_counts_contacts(node.component_class):
            # These services expose a signal and its return. A request for
            # two terminal positions needs one housing, not two housings.
            if function not in {'dc_entry', 'dc_delivery', 'digital_output', 'digital_input_bank'}:
                return None
            if any(q.owner_id == owner and q.relation not in {'minimum', 'equal'} for q in ir.quantities):
                return None
            if node.exact_count is not None and node.exact_count % 2:
                return None
            count = (count + 1) // 2
        if count != 1 and function in {'controller', 'regulation', 'dc_entry'}:
            return None
        if not 1 <= count <= 256:
            raise ConstraintFailure(f'{owner}: device count outside the supported construction bound.', owner)
        ids = list(node.ids) if node else ([owner] if owner in facts else [])
        if function == 'dc_entry':
            ids.extend(claims.get('vin', ()))
        if function == 'regulation' or (function == 'dc_delivery' and not counts['regulation']):
            ids.extend(claims.get('vout', ()))
            ids.extend(claims.get('amps', ()))
        options = tuple(_options(function, node, registry, vin, rail, levels.get('amps', 0), source.obligations))
        if not options:
            if vin_range and function == 'regulation':
                raise ConstraintFailure(
                    f'{owner}: no reviewed converter covers the full {vin_low:g}–{vin_high:g} V input '
                    f'for {rail:g} V output at the stated load.' + range_scope, owner, *ids, *claims['vin'],
                )
            if vin_range and function == 'dc_entry':
                raise ConstraintFailure(
                    f'{owner}: no reviewed inlet covers the full {vin_low:g}–{vin_high:g} V input.' + range_scope,
                    owner, *claims['vin'],
                )
            return None
        variables.append(Variable(owner, function, tuple(dict.fromkeys(ids)), count, options))
        claimed.update(ids)
    if sum(v.count for v in variables) > 256:
        raise ConstraintFailure('Combined circuit requires more than 256 devices.')
    claimed.update(port.id for port in ir.interfaces)
    if any(key not in claimed and fact.kind not in {'negative', 'fabrication'} for key, fact in facts.items()):
        return None
    # Pin named orders before trying alternate implementations. An unrelated
    # name is not permission to pick a substitute or discard a qualifier.
    for name in ir.named_parts:
        options = {v.owner: tuple(c for c in v.choices if c.exact and matches_emitted_part(name, c.exact))
                   for v in variables}
        if not any(options.values()):
            if vin_range:
                regulator = next(v for v in variables if v.function == 'regulation')
                if any(c.kind == 'recipe' and _matches(c, demands.get(regulator.owner))
                       and matches_emitted_part(name, c.definition.exact_part or '') for c in registry):
                    raise ConstraintFailure(
                        f'Required {name} has no reviewed recipe covering the full {vin_low:g}–{vin_high:g} V '
                        f'input for {rail:g} V output at the stated load.' + range_scope,
                        regulator.owner, *regulator.ids, *claims['vin'],
                    )
            return None
        variables = [replace(v, choices=options[v.owner]) if options[v.owner] else v for v in variables]
    for v in variables:
        if v.function == 'regulation' and any(c.current is None for other in variables
                if other.function not in {'regulation', 'dc_entry', 'dc_delivery'} for c in other.choices):
            return None
    switch = None
    if segments is not None:
        count = sum(v.count for v in variables if v.function == 'i2c_peripheral')
        if (not 2 <= len(segments) <= 8 or any(type(n) is not int or not 1 <= n <= 2 for n in segments)
                or sum(segments) != count):
            raise ConstraintFailure('Use 2–8 channels with 1–2 targets each, preserving every target.')
        switch = next((c for c in registry if c.key == SWITCH), None)
        if rail != 3.3 or not switch or 'vdd' not in switch.reservations:
            raise ConstraintFailure('No qualified 3.3 V I2C switch with a bounded supply load.')
    _fit_channels(variables)
    order = sorted(variables, key=lambda v: (len(v.choices), v.owner))
    assignment = {}
    steps = 0

    def search(index, total=0):
        nonlocal steps
        if index == len(order):
            ports = defaultdict(list)
            for port in ir.interfaces:
                if port.id not in facts:
                    continue
                owners = [key for key, candidate in assignment.items() if port.protocol in candidate.protocols
                          and (services[key] != 'dc_entry' or candidate.contacts == ('vbus', 'gnd'))]
                if len(owners) != 1:
                    raise ConstraintFailure(f'{port.id}: expected one physical owner for {port.protocol}', *services)
                ports[owners[0]].append(port.id)
            if vin_range:
                regulator = next(v for v in variables if v.function == 'regulation')
                inlet = next(v for v in variables if v.function == 'dc_entry')
                converter = assignment[regulator.owner]
                raise ConstraintFailure(
                    f'{converter.key} covers the input endpoints and {total:g} A of required load fits '
                    f'its {converter.ceiling:g} A electrical ceiling. '
                    + input_voltage_range_unqualified(vin) + range_scope,
                    regulator.owner, inlet.owner, *regulator.ids, *claims['vin'],
                )
            raw = _bind(variables, assignment, vin, rail, ports, switch, segments)
            try:
                return validate(raw)
            except ValueError as exc:
                diagnostic = getattr(exc, 'diagnostic', {}) or {}
                findings = diagnostic.get('findings') or [diagnostic]
                owners = {row.get('requirement_id') for row in findings}
                responsible = {v.owner for n, v in enumerate(variables)
                               if any(key and key.startswith(f'node_{n}_') for key in owners)}
                # A multi-party or unattributed conflict must not prune a
                # viable sibling. Only backjump with explicit local evidence.
                if None in owners or not responsible:
                    responsible = set(services)
                raise ConstraintFailure(str(exc), *responsible) from exc
        variable = order[index]
        causes = set()
        last = None
        for choice in variable.choices:
            steps += 1
            if steps > 256:
                raise ConstraintFailure('Selection search inconclusive at 256 assignments; specify a narrower operating profile.')
            assignment[variable.owner] = choice
            try:
                powered = [v for v in variables if v.owner in assignment and assignment[v.owner].current is not None]
                total = fsum(assignment[v.owner].current * v.count for v in powered) + levels.get('amps', 0)
                if switch:
                    total += switch.reservations['vdd']
                for v in order[:index+1]:
                    part = assignment[v.owner]
                    if part.ceiling is not None and total > part.ceiling:
                        raise ConstraintFailure(f'{v.owner}: {total:g} A demand exceeds {part.key} ceiling {part.ceiling:g} A',
                                                v.owner, *(p.owner for p in powered))
                return search(index + 1, total)
            except ConstraintFailure as exc:
                if variable.owner not in exc.conflict.owners:
                    raise
                causes.update(exc.conflict.owners)
                last = exc
            finally:
                del assignment[variable.owner]
        raise ConstraintFailure(last.conflict.reason, *causes, bus_conflict=last.bus_conflict)

    return search(0)
