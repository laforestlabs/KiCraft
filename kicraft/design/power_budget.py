"""Nominal architecture planning only. Never a continuous-current qualification."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import fsum
from typing import Literal


@dataclass(frozen=True, slots=True)
class Transfer:
    owner: str
    source: str
    output: str
    kind: Literal['series', 'linear', 'switching']
    limit_a: float | None
    inclusive_input_a: float = 0.0


@dataclass(frozen=True, slots=True)
class Conflict:
    code: str
    message: str
    evidence: tuple[str, ...]


def propagate(
    volts: dict[str, float], direct: dict[str, list[float]],
    unknown: dict[str, set[str]], transfers: list[Transfer],
    unresolved_outputs: dict[str, list[str]] | None = None,
) -> tuple[dict[str, float], list[Conflict]]:
    """Settle each net after all of its child branches, independent of declaration order.

    `direct` is a consumable accumulator including bias and each input floor. Transfer only
    the excess over such a floor. Preserve the full standalone converter budget
    at board entry; an internal branch can use its bound downstream demand.
    """
    producers = defaultdict(list)
    children = defaultdict(int)
    for edge in transfers:
        producers[edge.output].append(edge)
        children[edge.source] += 1
    conflicts = []
    for net in unresolved_outputs or ():
        producers.setdefault(net, [])
    for net, edges in producers.items():
        unresolved = unresolved_outputs.get(net, ()) if unresolved_outputs else ()
        if len(edges) + len(unresolved) > 1:
            conflicts.append(Conflict(
                'architecture_power_rail_multiple_sources',
                f'Rail {net} has multiple power sources. Bind separate nets or a reviewed selector.',
                (net, *unresolved, *(edge.owner for edge in edges)),
            ))
    # Never divide a load between conflicting sources or claim a sum of ratings.
    if conflicts:
        return {}, conflicts
    pending = deque(net for net in volts if not children[net])
    totals = {}
    while pending:
        net = pending.popleft()
        demand = totals[net] = fsum(direct.get(net, ()))
        for edge in producers.get(net, ()):
            source = edge.source
            limit = edge.limit_a
            if edge.kind == 'series':
                if missing := unknown.get(net):
                    conflicts.append(Conflict(
                        'architecture_power_path_load_unspecified',
                        f'Series path {edge.owner} has a downstream consumer without '
                        'a reviewed current reservation or bounded external load.',
                        (net, *sorted(missing)),
                    ))
                if limit is None or demand >= limit - 1e-9:
                    conflicts.append(Conflict(
                        'architecture_power_path_capacity_insufficient',
                        f'Series path {edge.owner} must have reviewed capacity with positive '
                        f'margin above the {demand:g} A downstream planning reserve.',
                        (net, edge.owner),
                    ))
                current = demand
            else:
                if limit is None or demand > limit + 1e-9:
                    conflicts.append(Conflict(
                        'architecture_converter_capacity_insufficient',
                        f'Converter {edge.owner} on {net} needs {demand:g} A; '
                        + (f'the reviewed limit is {limit:g} A.' if limit is not None
                           else 'there is no reviewed output rating.'),
                        (net, edge.owner),
                    ))
                parent = producers.get(source)
                if not parent or not demand or unknown.get(net):
                    demand = max(demand, limit or 0.0)
                if edge.kind == 'linear':
                    current = demand * 1.05  # Bias allowance, not measured Iq.
                else:
                    protected = parent and parent[0].kind == 'series'
                    vin = volts[source] * (0.95 if protected else 1.0)
                    current = demand * volts[net] / (vin * 0.8)
            direct.setdefault(source, []).append(max(0.0, current - edge.inclusive_input_a))
            children[source] -= 1
            if not children[source]:
                pending.append(source)
    if len(totals) != len(volts):
        conflicts.append(Conflict(
            'architecture_power_path_cycle', 'Power paths must not form a cycle.',
            tuple(edge.owner for edge in transfers if edge.output not in totals),
        ))
    return totals, conflicts


def check_deliveries(intent, requirements, definitions, volts, owner_ids):
    """Rebuild scoped paths from actual bindings, not the solver's estimates or net labels."""
    from .models import QuantitativeObligation
    from .power_search import assess_path
    from .requirements import _obligation_quantity

    services = intent.get('services') or ()
    deliveries = [s for s in services if s.get('function') == 'dc_delivery' and s.get('voltage_id')]
    if not deliveries:
        return []
    claims = {row['original_obligation_id']: _obligation_quantity(QuantitativeObligation.model_validate(row))
              for row in intent.get('obligations', ()) if row.get('kind') == 'quantitative'}
    owners = defaultdict(list)
    producers = defaultdict(list)
    for req in requirements:
        for key in owner_ids(req):
            owners[key].append(req)
        if req.get('role') == 'regulator':
            producers[req['ports'].get('output')].append(req)

    def failure(message, *ids):
        return [Conflict('architecture_scoped_delivery_invalid', message, ids)]

    entries = [s['owner'] for s in services if s['function'] == 'dc_entry']
    if len(entries) != 1 or len(owners[entries[0]]) != 1:
        return failure('Expected exactly one bound power inlet.', *entries)
    entry = owners[entries[0]][0]
    inlet = entry['ports'].get('positive')
    ground = entry['ports'].get('negative')
    if not ground or inlet not in volts or inlet in producers or entry['role'] != 'power_input':
        return failure('Missing or multiply driven input domain.', entry['id'])
    for key, (subject, relation, values, unit) in claims.items():
        if subject in {'input-voltage', 'regulator-input-voltage'} and (
                unit != 'V' or relation != 'equal' or values[0] != volts[inlet]):
            return failure('Inlet does not establish the requested input voltage envelope.', key)
    groups = {}
    loads = defaultdict(list)
    visited = {entry['id']}
    for service in deliveries:
        owner = service['owner']
        voltage = service['voltage_id']
        current = service['current_id']
        regulator = service.get('regulator_id')
        if len(owners[owner]) != 1 or voltage not in claims or current not in claims:
            return failure('Missing delivery contact or quantitative evidence.', owner)
        connector = owners[owner][0]
        net = connector['ports'].get('positive')
        visited.add(connector['id'])
        if (connector['role'] != 'connector' or connector['ports'].get('negative') != ground
                or len(producers[net]) != 1 or volts.get(net) != claims[voltage][2][0]):
            return failure('Delivery voltage, source or return does not match the endpoint.', owner, voltage)
        producer = producers[net][0]
        if any(owners[key] != [producer] for key in (voltage, current, regulator) if key):
            return failure('Output contact is not fed by its assigned regulator.', owner, current)
        group = regulator or owner
        if groups.setdefault(net, group) != group:
            return failure('Independent deliveries must not share a driven net.', owner, net)
        loads[net].append(claims[current][2][-1])

    currents = []
    for net, demand in loads.items():
        stages = []
        while net != inlet:
            if len(producers[net]) != 1:
                return failure('Power path is disconnected or has competing producers.', net)
            req = producers[net][0]
            key = req['id']
            ports = req['ports']
            definition = definitions.get(key)
            source = ports.get('input')
            if key in visited or source not in volts or ports.get('gnd') != ground or not definition:
                return failure('Cyclic, shared or unreviewed conversion path or broken return.', key)
            visited.add(key)
            stages.append((definition, volts[net]))
            net = source
        try:
            path = assess_path((volts[inlet],) * 3, stages[::-1], fsum(demand))
        except ValueError as exc:
            return failure(str(exc), key)
        currents.append(path[0].input_a)
    unaccounted = sorted(r['id'] for r in requirements if r['id'] not in visited)
    if unaccounted:
        return failure('Additional circuits need a bound simultaneous power allocation.', *unaccounted)
    total = fsum(currents)
    for key, (subject, relation, values, unit) in claims.items():
        if subject == 'input-current' and (relation != 'maximum' or unit != 'A' or total > values[0] + 1e-9):
            return failure(f'Simultaneous source estimate {total:g} A does not fit the input limit.', key)
    return []
