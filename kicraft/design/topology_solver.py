"""Discover local implementations from engineering services and registered contracts.

No project, provider or publication authority. A complete assignment is only a
candidate; the caller must compile it through the normal electrical gates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import fsum
import re

from .capability_index import capabilities
from .lowering import lowerer_port_direction
from .models import BlockConnection
from .part_identity import (
    class_counts_contacts, class_key, lowerer_witnesses_physical_class, matches_emitted_part,
    quantity_subject_binds, reviewed_part, reviewed_record_realizes_class,
)
from .power_range import INPUT_VOLTAGE_SUBJECTS, input_voltage_range_unqualified
from .recipes.i2c import AddressExhausted, SinkExhausted, allocate_bus, local_bias, strap_options
from .recipes.registry import registered_recipes
from .recipes.resolver import converter_electrical_candidates, converter_order, converter_recipe_facts
from .requirements import _CARDINAL, _brief_quantities, _clauses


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


_COUNT_TOKEN = rf"(?P<count>[1-9]\d{{0,2}}|{'|'.join(_CARDINAL)})"
_FIXED_VOLTS = r"(?:(?P<volts>\d+(?:\.\d+)?)\s*V\s+)?"
_DIRECTIVE = r"\s*(?:(?:provide|use|include|add|with|and)\s+)?"
_BRANCH_BANK = re.compile(
    rf"^{_DIRECTIVE}{_COUNT_TOKEN}\s+(?:independent|separate|non[- ]parallel(?:ed)?)\s+"
    rf"{_FIXED_VOLTS}(?:(?P<technology>buck|boost|linear|step[- ](?:up|down))\s+|(?:voltage|DC[- ]DC)\s+)?"
    r"(?:regulators?(?:\s+branches)?|converters?(?:\s+branches)?|regulated\s+branches)\b",
    re.I,
)
_PARALLEL = re.compile(
    r"\b(?:parallel(?:s|ed|ing)?|shar(?:e|es|ing)\s+(?:(?:a|the|one)\s+)?(?:common\s+)?output|"
    r"(?:wir(?:e|ed|ing)|ti(?:e|ed|ing)|connect(?:ed|ing)?)\s+(?:the\s+outputs?\s+)?together)\b",
    re.I,
)
_NO_PARALLEL = re.compile(
    r"\b(?:non[- ]|not\s+(?:be\s+)?|no\s+)parallel(?:ed|ing)?\b", re.I,
)
_ISOLATION = re.compile(r"\b(?:galvanic\w*|isolat(?:e[ds]?|ion|ing))\b", re.I)
_LAYOUT = re.compile(
    r"\b(?:(?:PCB|board|left|right|top|bottom) edge|edge of the (?:PCB|board)|edge bank|"
    r"wiring approach|keepout|component clearance|clearance to other components)\b",
    re.I,
)


def _stated_count(match):
    token = match['count'].casefold()
    return int(token) if token.isdecimal() else _CARDINAL[token]


@dataclass(frozen=True)
class _DeliveryBank:
    count: int
    regulator: str
    delivery: str
    outlet_ids: tuple[str, ...]
    stated_voltage: float | None
    technologies: frozenset[str]


def _delivery_bank(source, ir, services, demands):
    """Find one explicitly repeated, common-setpoint bank, or leave it open.

    Matched device counts do not imply independent outputs. Require a local
    declaration of branch topology and a separate count scoped to delivery,
    not an inlet or a contact count on one housing. Structured rows must
    agree; prose only disambiguates where the part vocabulary cannot.
    """
    roles = {f: o for o, f in services.items()}
    regulator, delivery = roles['regulation'], roles['dc_delivery']
    statements = (source.goal, *source.constraints)
    if regulator not in demands or delivery not in demands:
        return None
    node = demands[regulator]
    if node.count < 2:
        return None
    clauses = [clause for text in statements for _, sentence in _clauses(text)
               for clause in sentence.split(';') if clause.strip()]
    matches = []
    for clause in clauses:
        if not (match := _BRANCH_BANK.match(clause)):
            continue
        rest = _NO_PARALLEL.sub('', clause[match.end():]).strip(' \t,.!?')
        if rest:
            order = re.fullmatch(r"(?:using|with)\s+(\S+)", rest, re.I)
            if not order or not any(matches_emitted_part(name, order[1]) for name in ir.named_parts):
                return None
        matches.append(match)
    if not matches:
        return None
    if (any(_PARALLEL.search(_NO_PARALLEL.sub('', text)) or _ISOLATION.search(text) for text in statements)
            or any(_stated_count(m) != node.count for m in matches)):
        return None

    # The role modifies the connector class, independent of spelling and of
    # obligation identifiers. Match complete class words, with plural forms.
    component = demands[delivery].component_class
    noun = r"[- ]".join(re.escape(word) + r"s?" for word in class_key(component).split('-'))
    direction = r"outputs?|delivery|inputs?|inlets?"
    outlet = re.compile(
        rf"^{_DIRECTIVE}{_COUNT_TOKEN}\s+(?:(?:separate|dedicated|independent)\s+)?{_FIXED_VOLTS}"
        rf"(?:regulated\s+)?(?:DC\s+)?(?:(?P<role>{direction})\s+{noun}\b(?:\(s\))?|"
        rf"{noun}\b(?:\(s\))?\s+(?:(?:as|at|for)\s+(?:the\s+)?)?(?P<after>{direction})\b)",
        re.I,
    )
    terminals = [m for clause in clauses if (m := outlet.match(clause))]
    outputs, inlets = [], []
    for match in terminals:
        if (match['role'] or match['after']).casefold() in {'inputs', 'input', 'inlets', 'inlet'}:
            inlets.append(match)
            continue
        rest = match.string[match.end():]
        if rest.strip(' \t.,!?') and not re.fullmatch(
            r"[\s,]+one\s+per\s+(?:regulator|converter|branch)[\s.!?]*", rest, re.I,
        ):
            return None
        outputs.append(match)
    if not outputs or any(_stated_count(m) != node.count for m in outputs):
        return None
    text_levels = {float(m['volts']) for m in (*matches, *outputs) if m['volts']}
    if len(text_levels) > 1:
        return None

    owned = []
    for row in ir.quantities:
        if row.strength not in {None, 'required'} or not quantity_subject_binds(row.subject, component):
            continue
        if row.owner_id != delivery:
            # A bare class count on duplicate inlet/outlet classes can be
            # scoped by a unique counted outlet, never by the row ID or sort
            # order. Competing inlet statements or already-owned counts win.
            if (row.owner_id is not None or row.id not in ir.open_ids
                    or any(_stated_count(m) in row.values for m in inlets)
                    or row.values != (node.count,)):
                continue
            candidates = {o.original_obligation_id for o in source.obligations if o.kind == 'physical'
                          and quantity_subject_binds(row.subject, o.component_class)}
            if candidates != {roles['dc_entry'], delivery}:
                continue
        if (row.relation not in {'minimum', 'equal'} or row.values != (node.count,)
                or (row.relation == 'equal' and class_counts_contacts(component))):
            return None
        owned.append(row.id)
    if not owned:
        return None
    technologies = frozenset(class_key(m['technology']) for m in matches if m['technology'])
    return _DeliveryBank(node.count, regulator, delivery, tuple(owned), next(iter(text_levels), None), technologies)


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


_TECHNOLOGY_CLASSES = {
    'buck': ('buck-converter', 'buck-regulator'),
    'boost': ('boost-converter', 'boost-regulator', 'synchronous-boost-converter'),
    'linear': ('linear-regulator',),
}


def _matches_technologies(part, topology, technologies):
    for technology in technologies:
        if technology in {'step-up', 'step-down'}:
            if topology != technology:
                return False
        else:
            record = reviewed_part(order) if (order := converter_order(part)) else None
            if not any(reviewed_record_realizes_class(record, key) for key in _TECHNOLOGY_CLASSES[technology]):
                return False
    return True


def _options(function, demand, registry, vin, rail, amps, obligations, *, technologies=()):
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
                    and part.rated_output_current_a >= amps
                    and _matches_technologies(part, facts['topology'], technologies)):
                yield Choice(part.recipe, converter_order(part), (('output_voltage', rail),), 'input',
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


def _bind(variables, choices, vin, rail, interface_ids, switch, segments, branch_count, *, nets=None):
    blocks, parts, links = [], [], []
    roles = {row.function: row.owner for row in variables}
    # Use deterministic local identifiers, independent of provider labels.
    ids = {v.owner: f'node_{n}_' for n, v in enumerate(variables)}
    source = roles['dc_entry']
    inlet = choices[source].contacts[0]
    rails = {'VIN': {'voltage': vin, 'from': f'{ids[source]}.{inlet}'}}
    load = 'VIN'
    if nets:
        for owner, (_, output) in nets.items():
            if output:
                rails[output] = {'voltage': dict(choices[owner].parameters)['output_voltage'],
                                 'from': f'{ids[owner]}.output'}
    elif 'regulation' in roles:
        converter = ids[roles['regulation']]
        load = 'VOUT'
        if branch_count:
            for n in range(1, branch_count + 1):
                rails[f'{load}_{n}'] = {'voltage': rail, 'from': f'{converter}{n}.output'}
        else:
            rails[load] = {'voltage': rail, 'from': f'{converter}.output'}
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
    if branch_count:
        conditions.append('Keep the regulated outputs separate. Size the shared input source for the combined loads; '
                          'simultaneous output capacity is not established.')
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
            supply = 'VIN' if v.function == 'regulation' else load
            part['supply_bindings'] = {choice.supply: nets[v.owner][0] if nets else supply}
        if v.function == 'dc_entry':
            part['ties'] = {choice.contacts[1]: 'GND'}
        elif v.function == 'dc_delivery':
            if branch_count:
                for n in range(1, branch_count + 1):
                    parts.append(dict(part, id=f"{part['id']}{n}", instances=1,
                                      ties={choice.contacts[0]: f'{load}_{n}', choice.contacts[1]: 'GND'}))
                continue
            part['ties'] = {choice.contacts[0]: nets[v.owner][0] if nets else load, choice.contacts[1]: 'GND'}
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


def _power_assignment(source, ir, demands, services, validate):
    """Solve delivery services whose voltage and current have explicit owners."""
    from itertools import islice, product

    from .power_search import allocations, paths

    outlets = sorted((s for s in ir.services if s.function == 'dc_delivery'), key=lambda s: s.owner)
    entries = [owner for owner, function in services.items() if function == 'dc_entry']
    regulators = {owner for owner, function in services.items() if function == 'regulation'}
    transfers = {t.id: t for t in ir.transfers}
    if (len(entries) != 1 or not outlets or set(services) - demands.keys() - transfers.keys()
            or set(services.values()) - {'dc_entry', 'dc_delivery', 'regulation'}
            or ir.unresolved or ir.interfaces or not transfers.keys() <= regulators
            or any(d.count != 1 for d in demands.values())):
        raise ConstraintFailure('Provide one rated inlet and individually scoped power services.', *services)
    if ir.mechanical or any(_LAYOUT.search(text) or _ISOLATION.search(text) or
                            _PARALLEL.search(_NO_PARALLEL.sub('', text))
                            for text in (source.goal, *source.constraints)):
        raise ConstraintFailure('Placement, isolation or parallel power paths require separate proof.', *services)
    entry, = entries
    scoped = {key for s in outlets for key in (s.voltage_id, s.current_id)}
    limits = {q.id: q for q in ir.limits if q.strength in {None, 'required'}}
    ceilings = [q for q in limits.values() if q.normalized_quantity == 'input-current']
    if any(q.normalized_unit != 'A' or q.relation != 'maximum' or q.normalized_values[0] <= 0
           for q in ceilings):
        raise ConstraintFailure('Specify a positive input current ceiling.', entry)
    ceiling = min((q.normalized_values[0] for q in ceilings), default=None)
    inlet_limits = tuple(q for q in limits.values() if q.normalized_quantity in INPUT_VOLTAGE_SUBJECTS)
    levels, claims = _facts(replace(ir, limits=inlet_limits))
    if 'vin' not in levels or not claims['vin']:
        raise ConstraintFailure('Power paths require a declared input voltage.', entry)
    vin = levels['vin']
    if isinstance(vin, tuple):
        nominal = next((q.normalized_values[0] for q in inlet_limits if q.relation == 'equal'), fsum(vin) / 2)
        corners = vin[0], nominal, vin[1]
    else:
        corners = (vin, vin, vin)
    if corners[-1] > 24:
        raise ConstraintFailure('Input exceeds the deterministic ±24 V scope.', *claims['vin'])
    inlet_ids = (*demands[entry].ids, *claims['vin'], *(q.id for q in ceilings if q.id in ir.open_ids))
    claimed = {*inlet_ids, *scoped, *transfers, *(key for d in demands.values() for key in d.ids)}
    if None in scoped or not scoped <= ir.open_ids or ir.open_ids - claimed or set(limits) - claimed:
        raise ConstraintFailure('Bind each voltage and load to a delivery; additional limits need explicit proof.',
                                *services, *(ir.open_ids - claimed))
    groups = defaultdict(list)
    for outlet in outlets:
        v, a = limits.get(outlet.voltage_id), limits.get(outlet.current_id)
        if (not v or not a or v.normalized_quantity not in {'output-voltage', 'load-voltage', 'positive-rail-voltage'}
                or a.normalized_quantity not in {'output-current', 'load-current'}
                or v.normalized_unit != 'V' or a.normalized_unit != 'A' or v.relation != 'equal'
                or a.relation not in {'equal', 'minimum', 'range'}
                or not 0 < v.normalized_values[0] <= 24 or a.normalized_values[-1] <= 0):
            raise ConstraintFailure('Specify a fixed positive delivery voltage and a positive load demand.',
                                    outlet.owner, outlet.voltage_id, outlet.current_id)
        groups[outlet.regulator_id or f'derived.{outlet.owner}'].append(outlet)
    if regulators != {s.regulator_id for s in outlets if s.regulator_id}:
        raise ConstraintFailure('Bind every requested regulator to its delivery endpoint.', *regulators)
    registry = tuple(c for c in capabilities() if c.selectable)
    terminals = []
    for owner in (entry, *(s.owner for s in outlets)):
        options = tuple(c for c in _options(services[owner], demands[owner], registry, corners[1], None, 0, ())
                        if c.contacts == ('positive', 'negative'))
        if not options:
            raise ConstraintFailure('No reviewed DC terminal for this power service.', owner)
        terminals.append(Variable(owner, services[owner], inlet_ids if owner == entry else demands[owner].ids,
                                  1, options))
    domains = []
    for owner, loads in groups.items():
        voltages = {limits[s.voltage_id].normalized_values[0] for s in loads}
        if len(voltages) != 1:
            raise ConstraintFailure('Shared regulator has conflicting setpoints.', owner, *(s.owner for s in loads))
        volts, = voltages
        if transfer := transfers.get(owner):
            if (transfer.input_kind != 'DC power' or transfer.output_kind != 'DC power'
                    or transfer.behavior not in {'step down', 'step up', 'DC-DC conversion'}
                    or (transfer.behavior == 'step down' and corners[0] <= volts)
                    or (transfer.behavior == 'step up' and corners[2] >= volts)):
                raise ConstraintFailure('Conversion direction contradicts its delivery domain.', owner)
        demand = fsum(limits[s.current_id].normalized_values[-1] for s in loads)
        eligible = {c.key for c in registry if c.kind == 'recipe' and _matches(c, demands.get(owner))}
        choices = tuple(islice(paths(corners, volts, demand, eligible), 257))
        if len(choices) > 256:
            raise ConstraintFailure('Power search inconclusive: more than 256 candidate paths.', owner)
        if not choices:
            raise ConstraintFailure(f'{owner}: no reviewed path for {volts:g} V at {demand:g} A.',
                                    owner, *(s.current_id for s in loads))
        domains.append(choices)
    # A mandate that can occur in only one domain restricts that domain
    # before the search. Never obscure its real compiler/stock error with
    # diagnostics about later, unrelated orders.
    for name in ir.named_parts:
        matches = {
            index: eligible for index, options in enumerate(domains)
            if (eligible := tuple(path for path in options if any(
                matches_emitted_part(name, converter_order(stage.definition) or '') for stage in path
            )))
        }
        if not matches:
            raise ConstraintFailure(f'No feasible power path preserves required order {name}.', *services)
        if len(matches) == 1:
            index, = matches
            domains[index] = matches[index]
    last = None
    attempts = 0
    try:
        for selected in allocations(domains, ceiling):
            stages = [stage for path in selected for stage in path]
            if any(not any(matches_emitted_part(name, converter_order(stage.definition) or '') for stage in stages)
                   for name in ir.named_parts):
                last = last or 'No feasible path preserves all required order codes.'
                continue
            holds = sorted({hold for stage in stages for hold in stage.holds})
            if isinstance(vin, tuple):
                raise ConstraintFailure(input_voltage_range_unqualified(vin) + ' ' + '; '.join(holds), *inlet_ids)
            if any(c.kind == 'operating' and c.strength == 'required' for c in ir.constraints):
                raise ConstraintFailure('Operating requirements need whole-path proof. ' + '; '.join(holds), *services)
            nets, chosen = {}, {}
            variables = list(terminals)
            notes = []
            for n, ((owner, loads), path) in enumerate(zip(groups.items(), selected), 1):
                previous = 'VIN'
                for index, stage in enumerate(path):
                    final = index == len(path) - 1
                    node = owner if final else f'intermediate.{n}.{index}'
                    output = f'VOUT_{n}' if final else f'BUS_{n}_{index}'
                    definition = stage.definition
                    chosen[node] = Choice(definition.recipe, definition.exact_part,
                                          (('output_voltage', stage.output_v),), 'input')
                    ids = list(demands[node].ids) if node in demands else ([node] if node in transfers else [])
                    if final:
                        ids.extend(key for s in loads for key in (s.voltage_id, s.current_id))
                    variables.append(Variable(node, 'regulation', tuple(ids), 1, (chosen[node],)))
                    nets[node] = previous, output
                    notes.append(f'{previous} to {output}: {stage.load_a:g} A load, '
                                 f'{stage.input_a:g} A input, {stage.loss_w:g} W estimated loss.')
                    previous = output
                for s in loads:
                    nets[s.owner] = previous, None
            total = fsum(path[0].input_a for path in selected)
            for contacts in product(*(v.choices for v in terminals)):
                attempts += 1
                if attempts > 256:
                    raise ConstraintFailure('Power search inconclusive after 256 construction attempts.', *services)
                chosen.update((v.owner, choice) for v, choice in zip(terminals, contacts))
                raw = _bind(variables, chosen, corners[1], None, {}, None, None, 0, nets=nets)
                raw['operating_conditions'] = [
                    f'Common return. Simultaneous input planning estimate {total:g} A; '
                    'continuous operation requires separate qualification.',
                    ' '.join(notes), *(['Outstanding evidence: ' + '; '.join(holds)] if holds else []),
                ]
                try:
                    return validate(raw)
                except ValueError as exc:
                    last = str(exc)
    except ConstraintFailure:
        raise
    except ValueError as exc:
        raise ConstraintFailure(str(exc), *services) from exc
    raise ConstraintFailure(last or f'Combined input demand exceeds the {ceiling:g} A source ceiling.',
                            *services, *(q.id for q in ceilings))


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
    if any(s.voltage_id or s.current_id or s.regulator_id for s in ir.services):
        return _power_assignment(source, ir, demands, services, validate)
    if counts['dc_entry'] != 1 or counts['controller'] > 1 or counts['regulation'] > 1:
        return None
    if any(counts[f] for f in ('digital_input', 'logic_indicator', 'i2c_peripheral', 'digital_output', 'digital_input_bank')) and not counts['controller']:
        return None
    if any(k not in demands and (role != 'regulation' or facts[k].kind != 'conversion') for k, role in services.items()):
        return None
    bank = _delivery_bank(source, ir, services, demands) if counts['regulation'] == counts['dc_delivery'] == 1 else None
    unresolved = set(ir.unresolved).intersection(ir.open_ids)
    if bank:
        unresolved.difference_update(bank.outlet_ids)
    if unresolved:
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
    if bank:
        if bank.stated_voltage is not None and bank.stated_voltage != rail:
            raise ConstraintFailure('The independent branch setpoint contradicts the required output voltage.',
                                    bank.regulator, bank.delivery, *claims['vout'])
        if ('amps' in levels or set(counts).difference({'dc_entry', 'regulation', 'dc_delivery'})
                or segments is not None or any(q.unit == 'A' and q.strength == 'required'
                                               for q in _brief_quantities(source.goal))):
            raise ConstraintFailure('Assign external current and local loads to specific independent output branches.',
                                    *services, *claims['amps'])
        if source.constraints or ir.mechanical or _LAYOUT.search(source.goal):
            raise ConstraintFailure('The independent output bank requires proven placement for the stated board constraints.',
                                    bank.regulator, bank.delivery)
        if any(c.kind == 'operating' and c.strength == 'required' for c in ir.constraints):
            raise ConstraintFailure('The independent output bank requires proven coverage of its additional operating requirements.',
                                    bank.regulator, bank.delivery)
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
        if bank and owner == bank.delivery:
            count = bank.count
        elif node and class_counts_contacts(node.component_class):
            # These services expose a signal and its return. A request for
            # two terminal positions needs one housing, not two housings.
            if function not in {'dc_entry', 'dc_delivery', 'digital_output', 'digital_input_bank'}:
                return None
            if any(q.owner_id == owner and q.relation not in {'minimum', 'equal'} for q in ir.quantities):
                return None
            if node.exact_count is not None and node.exact_count % 2:
                return None
            count = (count + 1) // 2
        if count != 1 and (function in {'controller', 'dc_entry'} or (function == 'regulation' and not bank)):
            return None
        if not 1 <= count <= 256:
            raise ConstraintFailure(f'{owner}: device count outside the supported construction bound.', owner)
        ids = list(node.ids) if node else ([owner] if owner in facts else [])
        if bank and owner == bank.delivery:
            ids.extend(key for key in bank.outlet_ids if key in facts)
        if function == 'dc_entry':
            ids.extend(claims.get('vin', ()))
        if function == 'regulation' or (function == 'dc_delivery' and not counts['regulation']):
            ids.extend(claims.get('vout', ()))
            ids.extend(claims.get('amps', ()))
        technologies = bank.technologies if bank and owner == bank.regulator else ()
        options = tuple(_options(function, node, registry, vin, rail, levels.get('amps', 0), source.obligations,
                                 technologies=technologies))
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
            raw = _bind(variables, assignment, vin, rail, ports, switch, segments, bank.count if bank else 0)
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
