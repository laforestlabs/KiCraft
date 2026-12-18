"""Fill only unowned electrical obligations. No workspace or commit authority."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice, zip_longest
import hashlib
import math
import re
import json

from pydantic import ValidationError

from kicraft.design.architecture_intent import (
    _APPLICATION_PREFIXES, _application_direction, _catalog, _reference_port_name,
    _resolve_port, _supply_port_name,
)
from kicraft.design.lowering import lowerer_port_direction, registered_lowerers
from kicraft.design.models import SHEET_NAME_RE, SHEET_STEM_RE
from kicraft.design.recipes import registered_recipes
from kicraft.design.recipes.pin_allocator import FIXED_INTERFACES, allocatable_capability_counts
from kicraft.design.recipes.resolver import converter_recipe_facts
from kicraft.design.stage_reference import (
    _principal_part_assembly_snapshot, architecture_lowerer_summaries, reviewed_class_options_block,
    standard_form_factor_block,
)
from kicraft.design.stage_semantics import diagnose_stage
from .composition import Fragment, LinkBindingError, bind_fragment, resolve_composition
from .proposal_recovery import UnitRecovery, named_order_losses, recovery_refusal, unaffected_part_losses
from .proposal_runtime import ProposalFailure
from .reviewed_filter import normalized_draft
from .spend_guard import BudgetExceeded, KillSwitchEngaged
from .stage_contracts import StageSchemaError, _validate_constructed_architecture
from .stage_work_units import (
    StageWorkUnit, UnitResolution, plan_stage_work_units, resolve_units, unit_candidate_fingerprint,
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _check_topology(state, brief):
    findings = [
        row.model_dump(exclude_none=True)
        for stage in ('functional_spec', 'architecture')
        for row in diagnose_stage(stage, brief=brief, upstream_state=state, candidate=state[stage])
        if row.severity in {'repair_required', 'fab_gate'}
    ]
    if findings:
        raise StageSchemaError(findings[0]['message'], diagnostic={
            'code': 'topology_semantics_invalid', 'findings': findings,
        })


def _topology_schema(open_ids):
    schema = Fragment.model_json_schema()
    defs = schema['$defs']
    sheet = defs['IntentSheet']['properties']
    sheet['name']['pattern'] = SHEET_NAME_RE.pattern
    sheet['stem']['pattern'] = SHEET_STEM_RE.pattern
    requirements = defs['ProposedPart']['properties']
    requirements['sheet'].update(pattern=SHEET_NAME_RE.pattern,
        description='Uppercase sheet name. The compiler creates this sheet from its implementing requirements.')
    requirements['family']['description'] = (
        'For a circuit recipe use its versioned recipe ID here. For a lowerer with one family '
        'use its lowerer ID. Otherwise name the published family or a novel hardware family.'
    )
    requirements['functional_blocks'].update(
        minItems=1, description='Exact name(s) of the local blocks implemented by this requirement.',
    )
    requirements['parameters']['description'] = (
        'Use the selected contract’s parameter_keys, required_parameter_keys, '
        'parameter_choices, defaults and constraints in references.'
    )
    requirements['ties']['description'] = 'Port key to an existing signal or rail name, or GND; not another port.'
    requirements['supply_bindings']['description'] = 'Published supply input port key to an existing rail name.'
    requirements['reference_bindings']['description'] = 'Published return port key to GND or a declared 0 V rail.'
    defs['IntentRail']['properties']['from']['description'] = (
        'Only an actual local requirement_id.port supplying this voltage. Never the rail name, GND or edge:. '
        'Omit for a reference; tie each inlet contact to its rail explicitly.'
    )
    # The provider describes interfaces, not either of the two derived graphs.
    for field, definition in [('signals', 'IntentSignal'), ('connections', 'BlockConnection')]:
        del schema['properties'][field], defs[definition]
    del schema['properties']['requirement_arrays'], defs['RequirementArray']
    schema['required'].append('links')
    schema['properties']['links']['description'] = (
        'Describe all external relationships between local circuits. Use [] only if no signal links are needed.'
    )
    defs['FunctionalBlock']['properties']['count']['minimum'] = 1
    for model in ('ProposedPart', 'FunctionalBlock'):
        obligations = defs[model]['properties']['obligation_ids']
        if open_ids:
            obligations['items']['enum'] = list(open_ids)
        else:
            obligations['maxItems'] = 0
    return schema


def _topology_feedback(exc):
    if diagnostic := getattr(exc, 'diagnostic', None):
        return diagnostic
    validation = exc if isinstance(exc, ValidationError) else exc.__cause__
    if isinstance(validation, ValidationError):
        return {'code': 'invalid_fragment', 'findings': [
            {
                'code': 'invalid_fragment_field',
                'message': (
                    f"{'.'.join(map(str, issue['loc'])) or '<fragment>'}: "
                    + ('Remove this undeclared field.' if issue['type'] == 'extra_forbidden' else issue['msg'])
                )[:400],
            }
            for issue in validation.errors(include_url=False, include_context=False, include_input=False)[:12]
        ]}
    return {'code': 'invalid_fragment', 'message': str(exc)[:800]}


def _findings(diagnostic):
    if nested := diagnostic.get('findings'):
        for row in nested:
            yield from _findings(row)
    else:
        yield diagnostic


def _request(runtime, stage, *, feedback, **kwargs):
    """Only response-format failures may be re-emitted without a parsed proposal."""
    correction = feedback
    rejected = set()
    while True:
        try:
            return runtime.request(stage, feedback=correction, **kwargs)
        except ProposalFailure as exc:
            if exc.correction is None:
                raise
            # A repeated parser/transport defect has no new actionable feedback.
            # Keep the original cause rather than spending the remaining calls.
            fingerprint = _digest(exc.correction)
            if fingerprint in rejected:
                raise ProposalFailure(exc.failure_kind, str(exc), feedback=feedback) from exc
            rejected.add(fingerprint)
            correction = exc.correction if feedback is None else {
                'code': 'invalid_proposal_response', 'findings': [exc.correction, feedback],
            }


class _TopologyPorts:
    """Resolve authored contacts through the compiler's actual registry selection."""

    def __init__(self, fragment):
        self.parts = {row.id: row for row in fragment.requirements}
        self.recipes = tuple(registered_recipes())
        self.lowerers = {family: row for row in registered_lowerers() for family in row.families}
        self.catalogs = {}

    def catalog(self, owner):
        if owner not in self.catalogs:
            self.catalogs[owner] = _catalog(self.parts[owner], self.recipes, self.lowerers)
        return self.catalogs[owner]

    def resolve(self, owner, port, *, normalize=False):
        if owner in self.parts and (catalog := self.catalog(owner)) is not None:
            return _resolve_port(self.parts[owner], catalog, port.lower().strip() if normalize else port)
        return None


class _RejectedGraph:
    """Colored incidence graph of the authored trial, after range expansion.

    Local labels are variables, not evidence. Port keys, claim IDs, net roles,
    direction, voltage, and construction parameters are not interchangeable.
    """

    def __init__(self, fragment, ports, selection):
        self.labels = []
        self.edges = []
        local = {
            'block': {row.name for row in fragment.blocks},
            'sheet': {row.name for row in fragment.sheets},
            'stem': {row.stem for row in fragment.sheets},
            'part': {row.id for row in fragment.requirements},
            'net': ({row.name for row in fragment.signals} | fragment.power.rails.keys()) - {'GND', 'NC'},
        }
        local['part'].difference_update(selection.protected)
        if base := selection.draft:
            local['block'].difference_update(row.name for row in base.spec.blocks)
            local['sheet'].difference_update(row.name for row in base.architecture.sheets)
            local['stem'].difference_update(row.stem for row in base.architecture.sheets)
            local['net'].difference_update(row.name for row in base.architecture.signals)
            local['net'].difference_update(base.architecture.power.rails)
        symbols = {}

        def reference(parent, role, kind, name):
            key = kind, name
            if key not in symbols:
                symbols[key] = self._node(('name', kind, None if name in local[kind] else name))
            target = symbols[key]
            self.edges[parent].append((role, target))
            self.edges[target].append((('inverse', *role), parent))

        def endpoint(parent, role, endpoint):
            owner, _, port = endpoint.partition('.')
            resolved = ports.resolve(owner, port, normalize=True)
            reference(parent, (role, resolved[0] if resolved else port), 'part', owner)

        for row in fragment.blocks:
            node = self._node(('block', row.category, row.count, tuple(sorted(row.obligation_ids))))
            reference(node, ('label',), 'block', row.name)
        for row in fragment.connections:
            node = self._node(('connection', row.signal_type))
            reference(node, ('from',), 'block', row.from_block)
            reference(node, ('to',), 'block', row.to_block)
        for row in fragment.sheets:
            node = self._node(('sheet', _digest(row.model_dump(exclude={'name', 'stem', 'function'}))))
            reference(node, ('label',), 'sheet', row.name)
            reference(node, ('stem',), 'stem', row.stem)
        for row in fragment.requirements:
            data = row.model_dump(mode='json', exclude={
                'id', 'sheet', 'functional_blocks', 'supply', 'ties', 'supply_bindings',
                'reference_bindings', 'declared_ports',
            })
            for key in ('interfaces', 'obligation_ids'):
                data[key].sort()
            node = self._node(('part', _digest(data)))
            reference(node, ('label',), 'part', row.id)
            reference(node, ('sheet',), 'sheet', row.sheet)
            for block in row.functional_blocks:
                reference(node, ('implements',), 'block', block)
            if row.supply is not None:
                reference(node, ('supply',), 'net', row.supply)
            for field in ('ties', 'supply_bindings', 'reference_bindings'):
                for port, net in getattr(row, field).items():
                    resolved = ports.resolve(row.id, port, normalize=field == 'ties')
                    reference(node, (field, resolved[0] if resolved else port), 'net', net)
            for port in row.declared_ports:
                claim = self._node(('declared_port', _digest(
                    port.model_dump(exclude={'supply_rail', 'reference_domain'}),
                )))
                reference(claim, ('owner',), 'part', row.id)
                for field in ('supply_rail', 'reference_domain'):
                    if (net := getattr(port, field)) is not None:
                        reference(claim, (field,), 'net', net)
        for row in fragment.signals:
            node = self._node(('signal',))
            reference(node, ('label',), 'net', row.name)
            endpoint(node, 'from', row.from_ref)
            for peer in row.peers():
                endpoint(node, 'to', peer)
            for rail in row.rails:
                reference(node, ('rail',), 'net', rail)
        for name, row in fragment.power.rails.items():
            node = self._node(('rail', _digest(row.voltage)))
            reference(node, ('label',), 'net', name)
            if row.from_ref is not None:
                endpoint(node, 'from', row.from_ref)
        self._node(('fragment', tuple(sorted(fragment.comms_protocols)),
                    tuple(sorted(fragment.operating_conditions))))

    def _node(self, label):
        node = len(self.labels)
        self.labels.append(label)
        self.edges.append([])
        return node

    def equivalent(self, other):
        if len(self.labels) != len(other.labels):
            return False
        # Refine both graphs together, then verify a bijection over the actual
        # edges. Equal neighborhood signatures alone do not prove equivalence.
        size = len(self.labels)
        edges = self.edges + [[(role, peer + size) for role, peer in row] for row in other.edges]
        colors = {}
        initial = [colors.setdefault(label, len(colors)) for label in self.labels + other.labels]

        def individualize(ranks, pivot, peers, color):
            for peer in peers:
                trial = ranks.copy()
                trial[pivot] = trial[peer + size] = color
                yield trial

        # Bound search on highly symmetric graphs; do not stop another trial
        # without a proof. Keep alternatives lazy instead of copying each branch.
        pending = [iter((initial,))]
        budget = size
        while pending and budget:
            if (ranks := next(pending[-1], None)) is None:
                pending.pop()
                continue
            budget -= 1
            while True:
                palette = {}
                refined = [
                    palette.setdefault((rank, tuple(sorted((role, ranks[peer]) for role, peer in row))),
                                       len(palette))
                    for rank, row in zip(ranks, edges)
                ]
                if Counter(refined[:size]) != Counter(refined[size:]):
                    break
                if len(palette) == len(set(ranks)):
                    left, right = defaultdict(list), defaultdict(list)
                    for node, (a, b) in enumerate(zip(refined[:size], refined[size:])):
                        left[a].append(node)
                        right[b].append(node)
                    pairs = {a: b for rank, nodes in left.items() for a, b in zip(nodes, right[rank])}
                    if all(
                        Counter((role, pairs[peer]) for role, peer in row) == Counter(other.edges[pairs[node]])
                        for node, row in enumerate(self.edges)
                    ):
                        return True
                    tied = [rank for rank, nodes in left.items() if len(nodes) > 1]
                    if tied:
                        rank = min(tied, key=lambda color: len(left[color]))
                        pending.append(individualize(refined, left[rank][0], right[rank], len(palette)))
                    break
                ranks = refined
        return False


def _merge(source, selection, fragment, brief, *, autonomous=False, switched=False):
    if not switched and any(r.family == 'tca9548a-i2c-switch' for r in fragment.requirements):
        raise ValueError('A bus switch requires a qualified segment allocation, not a free-form topology.')
    result = bind_fragment(source, selection, fragment)
    state = normalized_draft(source, result.draft)
    fragment.check_selections(state["architecture"])
    _check_topology(state, brief)
    # Reject an unowned block while the topology proposer can still repair
    # it. A later sheet-local BOM proposal has no authority to add owners.
    from kicraft.design.models import Architecture
    from kicraft.design.synthesis.validation import check_every_block_has_sheet
    ownership = check_every_block_has_sheet(result.draft.spec, Architecture.model_validate(state["architecture"]))
    if not ownership.ok:
        raise ValueError("; ".join(ownership.offenders or [ownership.message]))
    # Caller approval applies to the actual proposal, including otherwise implicit
    # rail and operating choices. Recompute from the fragment, never trust a flag.
    conditions = [*fragment.operating_conditions]
    if autonomous:
        # Conditions describe proposed limits only. They cannot waive an
        # acceptance gate, imply consent, or establish a customer measurement.
        for condition in conditions:
            if not condition.strip() or re.search(
                r"\b(?:waive[ds]?|approved|certified|guaranteed|verified|confirmed|"
                r"authorized|bypass|mains|ignore)\b", condition, re.I,
            ):
                raise ValueError("Use hypothetical bench limits only, without approvals or external claims.")
        for name, rail in fragment.power.rails.items():
            if not math.isfinite(rail.voltage) or abs(rail.voltage) > 24:
                raise ValueError(f"{name}: proposed rail outside autonomous low-voltage scope (±24 V).")
        conditions.extend(line for line in source.assumptions if line.endswith(" (defaulted)")
                          and "Reason:" in line and "affects presentation only" not in line)
    for name, rail in sorted(fragment.power.rails.items()):
        conditions.append(f'{name}: {rail.voltage:g} V from {rail.from_ref or "external source"}')
    if conditions:
        result = replace(result, question=selection.question or 'Confirm the proposed operating conditions?',
                         profile='\n'.join(filter(None, (selection.profile, *conditions))))
    return result


def _recipe_topology_contract(definition):
    # A null (or otherwise disallowed) default is not a usable choice. The
    # resolver tests the effective default against the enum after applying
    # explicit overrides, so expose those overrides as required inputs.
    defaults = definition.parameter_defaults
    choices = definition.allowed_parameters
    required = [key for key in defaults if key in choices and defaults[key] not in choices[key]]
    ports = definition.ports
    row = {
        'recipe': definition.recipe,
        'family': definition.family,
        'exact_part': definition.exact_part,
        'default_for_family': definition.default_for_family,
        'required_sheet_roles': definition.required_sheet_roles,
        'parameter_keys': list(defaults),
        'required_parameter_keys': required,
        'parameter_choices': choices,
        'parameter_defaults': {key: value for key, value in defaults.items() if key not in required},
        'required_parameter_example': {key: choices[key][0] for key in required if len(choices[key]) == 1},
        'port_directions': {port.name: port.direction for port in ports},
        'required_port_keys': [port.name for port in ports if port.required],
        'port_defaults': {port.name: port.default_tie for port in ports if port.default_tie is not None},
        'groundable_ports': [port.name for port in ports if port.allow_ground],
        'externally_biased_ports': {port.name: port.reset_control for port in ports if port.reset_control},
        'supply_voltage_ranges_v': {
            port.name: port.supply_voltage_range_v for port in ports if port.supply_voltage_range_v is not None
        },
        'rated_output_current_a': definition.rated_output_current_a,
        'supply_current_reservations_a': definition.supply_current_reservations_a,
        'conversion_operating_contract': converter_recipe_facts(definition),
        'external_interface_protocols': definition.external_interface_protocols,
        'recipe_owned_reset_aliases': definition.local_reset_aliases,
        'allocatable_capabilities': allocatable_capability_counts(definition.allocatable_pins),
        'allocatable_gpios': sorted({
            pin.gpio for pin in definition.allocatable_pins if pin.gpio is not None and not pin.reserved
        }),
        'principal_part_assembly_snapshot': _principal_part_assembly_snapshot(definition),
    }
    return {key: value for key, value in row.items() if value is not None and value}


def _lowerer_topology_contract(lowerer, summary):
    # port_keys can include descriptive text (not a legal endpoint). Keep its
    # guidance distinct from the exact keys and regex accepted by the compiler.
    names = dict.fromkeys((
        *lowerer.port_keys, *lowerer.required_port_keys, *(key for key, _ in lowerer.port_directions),
    ))
    ports = {
        name: direction for name in names
        if name.isidentifier() and (direction := lowerer_port_direction(lowerer, name)) is not None
    }
    row = {key: value for key, value in summary.items() if key not in {'port_keys', 'port_patterns'}}
    row['port_directions'] = ports
    if guidance := [key for key in lowerer.port_keys if key not in ports]:
        row['port_guidance'] = guidance
    if lowerer.port_patterns:
        row['port_patterns'] = dict(lowerer.port_patterns)
    choices = dict(lowerer.parameter_choices)
    if example := {
        key: choices[key][0] for key in lowerer.required_parameter_keys if len(choices.get(key, ())) == 1
    }:
        row['required_parameter_example'] = example
    if supplies := lowerer.supply_port_keys or tuple(key for key in ports if _supply_port_name(key)):
        row['supply_port_keys'] = supplies
    if references := lowerer.reference_port_keys or tuple(key for key in ports if _reference_port_name(key)):
        row['reference_port_keys'] = references
    return row


def _topology_references(data, open_ids):
    """Project the live registry, not versioned board publications or physical pads."""
    lowerers = {row.lowerer_id: row for row in registered_lowerers()}
    recipes = [registration.definition for registration in registered_recipes()
               if registration.definition.maturity == 'production']
    extras = {
        'circuit_lowerers': [
            _lowerer_topology_contract(lowerers[summary['lowerer']], summary)
            for summary in architecture_lowerer_summaries()
        ],
        'circuit_recipes': [
            _recipe_topology_contract(definition) for definition in recipes
        ],
        'allocatable_application_ports': {
            'patterns': {
                f'{prefix}_<id>': direction for prefix in _APPLICATION_PREFIXES
                if (direction := _application_direction(prefix)) is not None
            },
            'fixed_interfaces': {
                name: {keys[0]: capability for keys, capability in ports}
                for name, ports in FIXED_INTERFACES.items()
            },
        },
    }
    # A typed external interface can select a direct implementation by registry
    # identity. This is not a whitelist of composite implementation graphs.
    interfaces = {}
    for fact in data['obligations']:
        owner = fact['original_obligation_id']
        if owner not in open_ids or fact['kind'] != 'external_interface':
            continue
        protocol = fact['protocol']
        interfaces[owner] = {
            'protocol': protocol,
            'direct_recipe_ids': [
                recipe.recipe for recipe in recipes
                if protocol in recipe.external_interface_protocols
                and (required := {port.name for port in recipe.ports if port.required})
                and required <= {pin.net for pin in recipe.pins}
            ],
            'direct_lowerer_ids': [lowerer.lowerer_id for lowerer in lowerers.values()
                                   if protocol in lowerer.external_interface_protocols],
        }
    if interfaces:
        extras['external_interface_options'] = interfaces
    if standard := standard_form_factor_block(data):
        extras['standard_form_factor'] = standard
    if classes := reviewed_class_options_block(data):
        extras['reviewed_class_options'] = classes
    return extras


def _requirement_origins(raw):
    origins = {}
    for index, row in enumerate(raw['requirements']):
        count = row.get('instances', 1)
        if count == 1:
            origins[row['id']] = f'requirements.{index}'
        else:
            for number in range(1, count + 1):
                origins[f"{row['id']}{number}"] = f'requirements.{index}'
    for index, item in enumerate(raw.get('requirement_arrays', ())):
        for number in range(int(item['start']), int(item['end']) + 1):
            origins[f"{item['template']['id']}{number}"] = f'requirement_arrays.{index}.template'
    return origins


def _topology_repair_graph(fragment, findings, origins, ports):
    """Show rejected graph claims against the compiler's selected port catalogs.

    These are authored assignments, not inferred wiring or permission to bind
    any contact. The normal compiler still owns all rail and contact checks.
    """
    parts = ports.parts
    contacts = defaultdict(lambda: defaultdict(list))
    missing_endpoints = {}

    def bind(owner, port, field, net, path=None):
        claim = {'net': net, 'field': field}
        if path is not None:
            claim['signal_path'] = path
        if owner not in parts or not port:
            missing_endpoints.setdefault((owner, port), {
                **claim, 'endpoint': '.'.join(filter(None, (owner, port))),
            })
            return
        resolved = ports.resolve(owner, port, normalize=field in {'from', 'to', 'rail_source', 'ties'})
        key, direction = resolved if resolved else (port, None)
        contacts[owner][key].append({**claim, 'direction': direction})

    for row, path in zip(fragment.signals, fragment._signal_origins, strict=True):
        for field, endpoints in (('from', [row.from_ref]), ('to', row.peers())):
            for endpoint in endpoints:
                owner, _, port = endpoint.partition('.')
                bind(owner, port, field, row.name, path)
    for net, row in fragment.power.rails.items():
        if row.from_ref:
            owner, _, port = row.from_ref.partition('.')
            bind(owner, port, 'rail_source', net)
    for owner, row in parts.items():
        for field in ('ties', 'supply_bindings', 'reference_bindings'):
            for port, net in getattr(row, field).items():
                bind(owner, port, field, net)
        for claim in row.declared_ports:
            for field in ('supply_rail', 'reference_domain'):
                if (net := getattr(claim, field)) is not None:
                    bind(owner, claim.key, field, net)

    # One witness per source row avoids exploding a repeated range into the
    # prompt. Prefer requirements named by a blocking finding.
    owners = dict.fromkeys(
        owner for finding in findings
        if (owner := finding.get('requirement_id')) in parts
    )
    owners.update(dict.fromkeys(parts))
    visited = set()
    graph = []
    for owner in owners:
        path = origins[owner]
        if path in visited:
            continue
        if len(graph) == 12:
            break
        visited.add(path)
        part = parts[owner]
        catalog = ports.catalog(owner)
        row = {'requirement_id': owner, 'owner_path': path}
        if catalog:
            if catalog.recipe:
                row['contract'] = catalog.recipe.definition.recipe
            elif catalog.lowerer:
                row['contract'] = catalog.lowerer.lowerer_id
                if catalog.lowerer.port_patterns:
                    row['port_patterns'] = dict(catalog.lowerer.port_patterns)
            else:
                row['contract'] = 'declared'
            required = catalog.lowerer.required_port_keys if catalog.lowerer else catalog.required
            row['required_port_keys'] = sorted(required)
            row['port_directions'] = catalog.directions
        if part.supply:
            row['supply'] = part.supply
        if claimed := contacts.get(owner):
            row['authored_bindings'] = dict(islice(claimed.items(), 24))
        graph.append(row)
    return {
        'requirements': graph,
        'unknown_endpoints': list(islice(missing_endpoints.values(), 12)),
        'rails': {net: row.model_dump(by_alias=True, exclude_none=True)
                  for net, row in fragment.power.rails.items()},
    }


def _topology_repair_feedback(feedback, origins):
    """Focus feedback on repairable source rows, not expanded copies or wrapper prose."""
    rows = list(_findings(feedback))
    # Interleave distinct defect codes before reporting more of the same code.
    # A long invalid range must not bury missing parameters or supply defects.
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        owner = row.get('requirement_id')
        groups[row.get('code')][origins.get(owner, owner)].append(row)

    def interleave(groups):
        return (row for batch in zip_longest(*groups) for row in batch if row is not None)

    ordered = interleave(interleave(group.values()) for group in groups.values())
    findings = []
    for row in islice(ordered, 12):
        finding = {key: row[key] for key in ('code', 'requirement_id', 'sheet', 'recipe', 'severity') if key in row}
        if message := row.get('message'):
            finding['message'] = message[:600]
        if evidence := row.get('evidence'):
            if not isinstance(evidence, (list, tuple)):
                evidence = [evidence]
            details = []
            for item in evidence[:6]:
                encoded = item if isinstance(item, str) else json.dumps(item, separators=(',', ':'))
                details.append(item if len(encoded) <= 320 else encoded[:320])
            finding['evidence'] = details
        if target := origins.get(row.get('requirement_id')):
            finding['owner_path'] = target
        findings.append(finding)
    if 'findings' not in feedback:
        return findings[0]
    result = {'code': feedback['code'], 'findings': findings}
    if len(rows) > len(findings):
        result['additional_findings'] = len(rows) - len(findings)
    return result


def _complete_constructors(raw, forced):
    """Bind immutable selections before fragment expansion, including replay."""
    if not forced:
        return raw
    seen = set()

    def bind(part):
        if not isinstance(part, dict) or not isinstance(part.get('obligation_ids'), list):
            return part
        owners = [k for k in part['obligation_ids'] if isinstance(k, str) and k in forced]
        if not owners:
            return part
        if len(owners) != 1:
            raise ValueError('A forced constructor must have exactly one selected physical owner.')
        owner, = owners
        seen.add(owner)
        cap = forced[owner]
        if part.get('family') not in (None, cap.key, cap.definition.family):
            raise ValueError(f'{owner}: compiler owns {cap.key}; cannot replace it with {part.get("family")}.')
        if part.get('exact_part') not in (None, cap.definition.exact_part):
            raise ValueError(f'{owner}: compiler owns exact selector {cap.definition.exact_part}.')
        return {**part, 'family': cap.key}

    if not isinstance(raw.get('requirements'), list):
        return raw
    rows = [bind(row) for row in raw['requirements']]
    if missing := forced.keys() - seen:
        raise ValueError(f'Provide interface bindings for compiler-owned demands {sorted(missing)}.')
    return {**raw, 'requirements': rows}


def _arrange_bus(source, brief, failure, policy, runtime, pinned):
    """One local trial after exhausted direct assignment. No topology-edit authority."""
    from kicraft.design.topology_solver import SWITCH
    from .question_policy import permits_switched_bus

    if not failure.bus_conflict or policy == 'direct' or not permits_switched_bus(source, brief):
        raise failure
    kind, domains = failure.bus_conflict
    count = sum(target['count'] for target in domains)
    if not 3 <= count <= 16:
        raise failure
    context = dict(conflict=kind, service='i2c_peripheral', targets=domains,
                   eligible=[SWITCH], voltage_v=3.3, frequency_hz=100000, max_active_pf=100,
                   mode='one-hot, all-off between channels')
    if pinned is not None:
        saved = pinned.get('arrangement')
        if not isinstance(saved, dict) or saved.get('origin') not in ('proposal', 'solver'):
            raise ValueError('Missing saved I2C arrangement.')
        policy = saved['origin']
    if policy == 'solver':
        # All supported target domains have at least two possible addresses.
        # Two per branch minimizes channels without searching partitions.
        raw = dict(strategy=SWITCH, segments=[2] * (count // 2) + [1] * (count % 2))
    elif pinned is not None:
        raw = saved.get('choice')
    else:
        if policy != 'proposal' or runtime is None:
            raise ValueError('An explicit proposer is required for an assisted arrangement.')
        schema = dict(type='object', additionalProperties=False, required=['strategy', 'segments'],
                      properties=dict(strategy=dict(type='string', enum=[SWITCH]),
                                      segments=dict(type='array', minItems=2, maxItems=8,
                                                    items=dict(type='integer', minimum=1, maximum=2))))
        raw = runtime.request('architecture', scope='i2c_arrangement', schema=schema, context=context)
    if not isinstance(raw, dict) or set(raw) != {'strategy', 'segments'}:
        raise ProposalFailure('invalid_arrangement', 'Only strategy and ordered segment sizes are permitted.')
    if raw['strategy'] != SWITCH:
        raise ProposalFailure('qualification_required', 'Unqualified circuit or changed protocol; separate review required.')
    if not isinstance(raw['segments'], list):
        raise ProposalFailure('invalid_arrangement', 'Expected an array of target counts.')
    return dict(origin=policy, choice=raw, context_sha256=_digest(context))


def resolve_topology(source, brief, proposals, runtime=None, *, selection=None, autonomous=False,
                     project_root=None, arrangement_policy='solver'):
    """Restore accepted proposals without a model; never regenerate a failed proof."""
    selection = selection or resolve_composition(source)
    if selection.complete:
        if 'topology' in proposals or 'assignment' in proposals:
            raise ValueError('stale proposal overlaps compiler ownership')
        return selection
    from kicraft.design.engineering_ir import engineering_ir
    from kicraft.design.topology_solver import forced_constructors, project_power, solve

    ir = engineering_ir(source, selection.remaining)
    independent = {s.owner for s in ir.services if s.function == 'independent'}
    independent.update(key for d in ir.demands if d.id in independent for key in d.ids)
    active = ir
    if independent and selection.draft is None:
        active = engineering_ir(source, ir.open_ids - independent)

    pinned = proposals.get('assignment')
    accepted = {}
    arrangement = None

    def compile_assignment(candidate):
        fingerprint = {'digest': _digest([candidate, arrangement] if arrangement else candidate)}
        if arrangement:
            fingerprint['arrangement'] = arrangement
        if pinned is not None and pinned != fingerprint:
            raise ValueError('Saved selection no longer belongs to these engineering domains.')
        fragment = Fragment.model_validate(candidate)
        project_power(fragment)
        if active is not ir:
            # An explicitly separate open circuit cannot participate in this
            # assignment. Check the complete board again when it is supplied.
            local = source.model_copy(update={
                'obligations': [o for o in source.obligations if o.original_obligation_id in active.open_ids],
                'services': list(active.services),
            })
            result = _merge(local, selection, fragment, brief, autonomous=autonomous)
            return replace(result, synthesized=True,
                           protected=tuple(r.id for r in fragment.requirements),
                           remaining=tuple(k for k in selection.remaining if k in independent))
        result = replace(_merge(source, selection, fragment, brief, autonomous=autonomous,
                                switched=arrangement is not None), synthesized=True)
        if project_root is not None and pinned is None and 'topology' not in proposals:
            from .reviewed_filter import assess_reviewed

            assessment = assess_reviewed(source, project_root, selection=result, inventory=inventory)
            if assessment.errors:
                # Follow BOM ownership back to the selected constructor. A
                # failure is not a license to change a named part or a recipe.
                graph = json.loads(assessment.graph)
                by_ref = {part['ref']: [part['lowering_requirement_id']] for part in graph['parts']
                          if part.get('lowering_requirement_id')}
                for manifest in graph.get('recipe_ownership', ()):
                    for ref in manifest['refs']:
                        by_ref[ref] = manifest['requirement_ids']
                owners = {owner for error in assessment.errors
                          for owner in by_ref.get(error.partition(':')[0].split(' ')[0], ())}
                raise StageSchemaError(assessment.errors[0], diagnostic={
                    'code': 'construction_unavailable',
                    'findings': [{'requirement_id': owner} for owner in sorted(owners)],
                })
            accepted.update(fingerprint)
        elif arrangement and pinned is None:
            accepted.update(fingerprint)
        return result

    def assign():
        from kicraft.design.topology_solver import ConstraintFailure

        nonlocal arrangement
        try:
            return solve(source, active, compile_assignment)
        except ConstraintFailure as exc:
            if active is not ir or 'topology' in proposals or selection.draft:
                raise
            arrangement = _arrange_bus(source, brief, exc, arrangement_policy, runtime, pinned)
        return solve(source, active, compile_assignment, segments=arrangement['choice']['segments'])

    if project_root is not None and active.services and pinned is None:
        from kicraft.parts_library.inventory import InventoryContext

        with InventoryContext().session() as inventory:
            solved = assign()
    else:
        solved = assign()
    if pinned is not None and (solved is None or not solved.complete):
        raise ValueError('Saved selection no longer belongs to these engineering domains.')
    if solved is not None:
        if solved.complete:
            if 'topology' in proposals:
                raise ValueError('stale proposal overlaps synthesized circuitry')
            if accepted:
                proposals['assignment'] = accepted
            return solved
        selection = solved
        ir = engineering_ir(source, selection.remaining)
    forced = forced_constructors(ir)
    if 'topology' in proposals:
        fragment = Fragment.model_validate(_complete_constructors(proposals['topology'], forced))
        return _merge(source, selection, fragment, brief, autonomous=autonomous)
    if runtime is None:
        raise ValueError('unresolved proposal boundary')
    data = source.model_dump(exclude_none=True)
    from kicraft.design.models import obligation_requires_requirement_owner

    open_ids = set(selection.remaining)
    protected = None
    if base := selection.draft:
        # Names help avoid collisions; the sealed endpoints and implementation
        # of accepted work are not choices at this proposal boundary.
        protected = {
            'sheet_names': [sheet.name for sheet in base.architecture.sheets],
            'block_names': [block.name for block in base.spec.blocks],
            'signal_names': [signal.name for signal in base.architecture.signals],
            'rail_names': list(base.architecture.power.rails),
        }
    scope = {
        'must_bind_to_requirement': [
            row.original_obligation_id for row in source.obligations
            if row.original_obligation_id in open_ids and obligation_requires_requirement_owner(row)
        ],
        'unresolved_ids': selection.remaining,
        'intent': data,
        'reserved_obligation_ids': [
            row['original_obligation_id'] for row in data['obligations']
            if row['original_obligation_id'] not in open_ids
        ],
        'reserved_requirements': selection.protected,
        'protected': protected,
        'references': _topology_references(data, open_ids),
    }
    if ir.services:
        facts = ir.context()
        scope['engineering'] = {k: facts[k] for k in (
            'services', 'demands', 'sources', 'loads', 'quantities', 'limits', 'interfaces', 'unresolved'
        ) if facts[k]}
    if autonomous:
        scope["design_policy"] = (
            "Apply intent.assumptions as conditional design targets, not measured facts. "
            "Explicit requirements always win. Record concrete low-voltage bench limits and "
            "reasons in operating_conditions. No mains, approvals, substitutions or waivers. "
            "Rails must be within ±24 V. Retain all unowned obligations by exact ID."
        )
    schema = _topology_schema(selection.remaining)
    if forced:
        scope['compiler_assignments'] = {
            owner: {'recipe': cap.key, 'ports': dict(cap.directions),
                    'required_parameters': sorted(cap.required_parameters)}
            for owner, cap in forced.items()
        }
        scope['assignment_policy'] = (
            'These physical demands already have immutable constructors. Include each owner ID in '
            'the implementing requirement obligation_ids. Omit family and exact_part for these rows. '
            'Supply only their integration with unresolved circuitry. Other rows require family.'
        )
        part = schema['$defs']['ProposedPart']
        part['required'] = [key for key in part['required'] if key != 'family']
    feedback = None
    base_feedback = None
    malformed = set()
    rejected = defaultdict(list)
    while True:
        raw = _request(runtime, 'architecture', scope='topology', schema=schema,
                       context=scope, feedback=feedback)
        fragment = None
        try:
            fragment = Fragment.model_validate(_complete_constructors(raw, forced))
            candidate = _merge(source, selection, fragment, brief, autonomous=autonomous)
        except ValueError as exc:
            feedback = _topology_feedback(exc)
            if (feedback.get('requirement_id') in selection.protected
                    or any(row.get('requirement_id') in selection.protected for row in _findings(feedback))):
                raise
            if fragment is None:
                key = _digest(raw)
                repeated = key in malformed
                malformed.add(key)
            else:
                # Judge the proposal through all ordinary gates first. A label
                # change can be a real semantic fix, even when wiring is unchanged.
                defects = tuple(sorted(Counter((row.get('code') or '') for row in _findings(feedback)).items()))
                ports = _TopologyPorts(fragment)
                graph = _RejectedGraph(fragment, ports, selection)
                repeated = any(graph.equivalent(earlier) for earlier in rejected[defects])
                rejected[defects].append(graph)
            if repeated:
                raise ProposalFailure('proposal_no_progress', 'No progress on rejected topology.',
                                      feedback=feedback) from exc
            diagnostic = fragment
            if fragment is None and isinstance(exc, ValidationError) and raw.get('links'):
                # Preserve the whole typed edit base, not a partial graph. A
                # failed link has no nets to commit or compare for isomorphism.
                error = exc.errors(include_input=False)[0].get('ctx', {}).get('error')
                if (isinstance(error, LinkBindingError)
                        and len({link['id'] for link in raw['links']}) == len(raw['links'])):
                    diagnostic = error
                    ports = _TopologyPorts(diagnostic)
            origins = _requirement_origins(raw) if diagnostic is not None else {}
            feedback = _topology_repair_feedback(feedback, origins)
            if diagnostic is not None and len({
                r.id for r in diagnostic.requirements if r.id not in selection.protected
            }) == len(diagnostic.requirements):
                # Only a shape-valid trial can serve as a repair base. Keep
                # arrays unexpanded; never persist a trial until _merge passes.
                scope = {
                    **scope, 'rejected_fragment': raw,
                    'repair_graph': _topology_repair_graph(diagnostic, _findings(feedback), origins, ports),
                }
                properties = {**schema['properties'], 'links': {**schema['properties']['links'], 'minItems': 1}}
                for field, values in (
                    ('remove_requirement_ids', [row['id'] for row in raw['requirements']]),
                    ('remove_link_ids', [row['id'] for row in raw.get('links', ())]),
                ):
                    if values:
                        properties[field] = {'type': 'array', 'uniqueItems': True,
                                             'items': {'type': 'string', 'enum': list(dict.fromkeys(values))}}
                    else:
                        properties.pop(field, None)
                schema = {**schema, 'required': [], 'minProperties': 1, 'properties': properties}
                base_feedback = feedback
            elif base_feedback is not None:
                # A malformed edit never becomes the repair base. Preserve the
                # independent defects still present in the draft being patched.
                feedback = {
                    'code': 'topology_edit_not_applied',
                    'message': 'The last edit was invalid and not applied. Repair rejected_fragment, '
                               'including the prior defects; resend all intended changes.',
                    'findings': [feedback, base_feedback],
                }
            continue
        proposals['topology'] = raw
        return candidate


def _committed_model_parts(frontier: UnitResolution) -> dict[str, dict]:
    return {
        part['ref']: part for part in frontier.prompt_state['bom']['parts']
        if part.get('resolution_source') == 'llm' and part.get('resolution_id')
    }


def _wiring_bom_owner(unit: StageWorkUnit, parts: dict[str, dict]) -> str | None:
    owners = {parts.get(ref, {}).get('resolution_id') for ref in unit.refs}
    if len(owners) == 1:
        return owners.pop()
    return None


def _recovery_unit(state, baseline, recovery, protected) -> StageWorkUnit:
    owners = set(recovery.requirement_ids)
    pins = set(recovery.pins)
    refs = set(recovery.refs) | {ref for ref, _ in pins}
    if baseline.stage != 'wiring' or baseline.diagnostics or owners.intersection(protected):
        raise recovery_refusal('unattributed_build_repair', 'cannot assign build defect to a mutable requirement')
    candidates = (
        plan_stage_work_units('bom', state, {}) if recovery.owner_stage == 'bom' else baseline.units
    )
    mutable = [unit for unit in candidates if baseline.unit_sources.get(unit.unit_id) == 'llm']
    if owners:
        affected = [unit for unit in mutable if owners.issubset(unit.requirement_ids)]
        if len(affected) != 1:
            raise recovery_refusal('ambiguous_build_repair_scope', 'ambiguous build-repair scope',
                                   evidence=sorted(owners))
        mutable = affected
    if refs:
        parts = _committed_model_parts(baseline)
        if not refs.issubset(parts):
            raise recovery_refusal('unattributed_build_repair', 'cannot assign build defect to a mutable requirement',
                                   evidence=sorted(refs - parts.keys()))
        part_owners = {parts[ref]['resolution_id'] for ref in refs}
        if recovery.owner_stage == 'bom':
            mutable = [unit for unit in mutable if part_owners == {unit.unit_id}]
        else:
            mutable = [
                unit for unit in mutable
                if refs.issubset(unit.refs) and pins.issubset(unit.expected_pins)
                and part_owners == {_wiring_bom_owner(unit, parts)}
            ]
    if len(mutable) != 1:
        raise recovery_refusal(
            'contradictory_build_repair_scope' if owners and refs else 'ambiguous_build_repair_scope',
            'requirement and reference evidence must identify the same mutable unit' if owners and refs
            else 'ambiguous build-repair scope', evidence=sorted(owners | refs),
        )
    unit = mutable[0]
    if set(unit.requirement_ids).intersection(protected):
        raise recovery_refusal('immutable_work_unit', 'cannot assign build defect to a mutable requirement', unit)
    if baseline.graph is None:
        raise recovery_refusal('incomplete_build_repair_baseline', 'repair requires a complete accepted baseline', unit)
    return unit


def _restore_sibling_wiring(
    replaced: StageWorkUnit, baseline: UnitResolution, current: UnitResolution, trace: UnitRecovery,
) -> dict[str, dict]:
    """Rebind accepted sibling wiring across global reference renumbering."""
    previous_parts = _committed_model_parts(baseline)
    current_parts = _committed_model_parts(current)
    old_by_owner = defaultdict(list)
    new_by_owner = defaultdict(list)
    for part in previous_parts.values():
        old_by_owner[part['resolution_id']].append(part)
    for part in current_parts.values():
        new_by_owner[part['resolution_id']].append(part)
    new_by_pins = {
        frozenset(unit.expected_pins): unit
        for unit in current.units if unit.planned_resolution_source == 'llm'
    }
    remaps: dict[str, dict[str, str]] = {}
    restored: dict[str, dict] = {}
    for unit in baseline.units:
        if baseline.unit_sources.get(unit.unit_id) != 'llm':
            continue
        owner = _wiring_bom_owner(unit, previous_parts)
        if owner == replaced.unit_id:
            continue
        if owner not in baseline.accepted or baseline.accepted[owner] != current.accepted.get(owner):
            raise _remap_refusal(unit, 'BOM ownership or the accepted sibling proposal changed')
        if owner not in remaps:
            old = old_by_owner[owner]
            new = new_by_owner[owner]
            # The unchanged validated owner candidate proves the occurrence
            # order within its expansion. Each corresponding occurrence must
            # also have the same material identity and proven owner.
            if len(old) != len(new) or any(
                {key: value for key, value in before.items() if key != 'ref'}
                != {key: value for key, value in after.items() if key != 'ref'}
                for before, after in zip(old, new, strict=True)
            ):
                raise _remap_refusal(unit, 'expanded sibling part identity changed')
            remaps[owner] = {before['ref']: after['ref'] for before, after in zip(old, new, strict=True)}
        remap = remaps[owner]
        target = new_by_pins.get(frozenset((remap[ref], pin) for ref, pin in unit.expected_pins))
        if target is None or _wiring_bom_owner(target, current_parts) != owner:
            raise _remap_refusal(unit, 'new BOM does not prove the same exact pin scope')
        restored[target.unit_id] = {
            'pins': [{**pin, 'ref': remap[pin['ref']]} for pin in baseline.accepted[unit.unit_id]['pins']],
        }
        trace.receipt['rebindings'].append({
            'from_unit': unit.unit_id, 'to_unit': target.unit_id, 'bom_owner': owner,
            'ref_map': {ref: remap[ref] for ref in unit.refs},
            'before_fingerprint': unit_candidate_fingerprint(unit, baseline.accepted[unit.unit_id]),
            'after_fingerprint': unit_candidate_fingerprint(target, restored[target.unit_id]),
        })
    return restored


def _remap_refusal(unit: StageWorkUnit, detail: str) -> StageSchemaError:
    return recovery_refusal(
        'bom_repair_remap_unproven', f'cannot preserve previously accepted wiring: {detail}', unit,
    )


def _within_recovery(owner: StageWorkUnit, target: StageWorkUnit, current: UnitResolution) -> bool:
    if target.stage == owner.stage:
        return target == owner
    return (
        owner.stage == 'bom' and target.stage == 'wiring'
        and _wiring_bom_owner(target, _committed_model_parts(current)) == owner.unit_id
    )


def _graph_repair_unit(diagnostic: dict, current: UnitResolution, protected) -> StageWorkUnit | None:
    owners = {row.get('requirement_id') for row in _findings(diagnostic)}
    if None in owners or owners.intersection(protected):
        return None
    target = None
    for owner in owners:
        refs = {part['ref'] for part in current.graph['parts']
                if part.get('lowering_requirement_id') == owner}
        units = [unit for unit in current.units
                 if owner in unit.requirement_ids or refs.intersection(unit.refs)]
        if len(units) != 1 or current.unit_sources.get(units[0].unit_id) != 'llm':
            return None
        if target is not None and target != units[0]:
            return None
        target = units[0]
    return target


def _check_replacement(state, owner, recovery, baseline, current):
    if unit_candidate_fingerprint(owner, baseline.accepted[owner.unit_id]) == unit_candidate_fingerprint(
        owner, current.accepted[owner.unit_id],
    ):
        raise ProposalFailure('proposal_no_progress', f'{owner.unit_id}: repeated equivalent rejected proposal.')
    if owner.stage == 'bom':
        previous_parts, current_parts = _committed_model_parts(baseline), _committed_model_parts(current)
        losses = named_order_losses(state, owner, previous_parts, current_parts)
        if losses:
            raise recovery_refusal('named_order_changed', 'repair cannot remove or substitute an accepted named order',
                                   owner, evidence=losses)
        if recovery.refs and (losses := unaffected_part_losses(owner, recovery.refs, previous_parts, current_parts)):
            raise recovery_refusal('bom_assignment_outside_scope', 'repair changed unrelated components',
                                   owner, evidence=losses)
    elif recovery.refs or recovery.pins:
        scoped_pins = set(recovery.pins)
        whole_refs = set(recovery.refs) - {ref for ref, _ in scoped_pins}

        def unaffected(frontier):
            return {(pin['ref'], pin['pin']): pin for pin in frontier.accepted[owner.unit_id]['pins']
                    if pin['ref'] not in whole_refs and (pin['ref'], pin['pin']) not in scoped_pins}

        before, after = unaffected(baseline), unaffected(current)
        changed = [f'{ref}.{pin}' for ref, pin in sorted(before.keys() | after.keys())
                   if before.get((ref, pin)) != after.get((ref, pin))]
        if changed:
            raise recovery_refusal('wiring_assignment_outside_scope', 'repair changed unrelated contacts',
                                   owner, evidence=changed)


def resolve_proposals(source, selection, root, proposals, runtime, *, recovery=None, through='wiring', evidence=None):
    """Validate scoped trials without publication; optionally return a build recovery receipt."""
    trace = UnitRecovery(recovery, proposals.get('units', {})) if recovery is not None else None
    try:
        return _resolve_unit_proposals(source, selection, root, proposals, runtime, recovery, through, trace)
    except (BudgetExceeded, KillSwitchEngaged) as exc:
        if trace is not None:
            trace.stopped(exc)
            exc.proposal_recovery = trace.snapshot()
        raise
    except (ValueError, LookupError, OSError) as exc:
        if trace is not None:
            trace.stopped(exc)
        raise
    finally:
        if trace is not None and evidence is not None:
            evidence.append(trace.snapshot())


def _resolve_unit_proposals(source, selection, root, proposals, runtime, recovery, through, trace):
    state = normalized_draft(source, selection.draft)
    rejected = set()
    trial = dict(proposals.get('units', {}))
    feedback = None
    owner = None
    baseline = None
    replacement_checked = False
    preserved_wiring: set[str] = set()
    input_digest = None
    if trace is not None:
        input_digest = _digest(state)
        trace.receipt['input_sha256'] = input_digest
        if remedies := trace.terminal_remedies():
            trace.receipt['next_actions'] = remedies
            raise recovery_refusal('build_repair_not_authorized', '; '.join(remedies), evidence=recovery.evidence)
        if (recovery.kind != 'design_defect' or through != 'wiring'
                or (recovery.owner_stage, recovery.action) not in {('bom', 'backtrack_bom'), ('wiring', 'repair_wiring')}):
            raise recovery_refusal('build_repair_not_authorized', 'build evidence does not authorize a local electrical repair',
                                   evidence=recovery.evidence)
        if not (recovery.requirement_ids or recovery.refs or recovery.pins):
            raise recovery_refusal('unattributed_build_repair', 'cannot assign build defect to a mutable requirement')
        baseline = resolve_units(state, project_root=root, proposals=trial)
        owner = _recovery_unit(state, baseline, recovery, selection.protected)
        key = owner.unit_id
        feedback = trace.bind_owner(owner, baseline.accepted[key])
        rejected.add((key, unit_candidate_fingerprint(owner, trial.pop(key))))
        trace.receipt['preserved_units'] = sorted(
            unit_id for unit_id, source in baseline.unit_sources.items()
            if source != 'llm' or unit_id != key and (
                owner.stage != 'bom' or not unit_id.startswith('wiring-')
            )
        )
        if owner.stage == 'bom':
            # Old references are not valid until the replacement BOM has been validated.
            trial = {key: value for key, value in trial.items() if not key.startswith('wiring-')}
    while True:
        current = resolve_units(state, project_root=root, proposals=trial,
                                validate_bom_identity=bool(trial))
        guard = None
        if owner is not None and owner.unit_id in current.accepted and not replacement_checked:
            try:
                _check_replacement(state, owner, recovery, baseline, current)
            except StageSchemaError as exc:
                guard = exc.diagnostic
            else:
                replacement_checked = True
                if owner.stage == 'bom':
                    restored = _restore_sibling_wiring(owner, baseline, current, trace)
                    if restored:
                        trial.update(restored)
                        preserved_wiring.update(restored)
                        continue
        for diagnostic in current.diagnostics:
            if diagnostic.unit_id in preserved_wiring or diagnostic.code in {'immutable_work_unit', 'unknown_work_unit'}:
                raise StageSchemaError(diagnostic.message, diagnostic=diagnostic.model_dump(exclude_none=True))
        if guard is not None:
            unit, feedback = owner, guard
        elif through == 'bom' and current.stage == 'wiring':
            proposals['units'] = trial
            return current.prompt_state['bom']
        elif current.graph is not None:
            try:
                _validate_constructed_architecture(state['architecture'], state,
                    project_root=str(root), constructed=current.graph)
            except StageSchemaError as exc:
                # Combined failures must point to a uniquely owned mutable endpoint.
                if not exc.diagnostic:
                    raise
                unit = _graph_repair_unit(exc.diagnostic, current, selection.protected)
                if unit is None or owner is not None and not _within_recovery(owner, unit, current):
                    raise
                feedback = exc.diagnostic
            else:
                if trace is not None:
                    trace.accepted(trial)
                proposals['units'] = trial
                return
        else:
            if not current.remaining:
                raise ValueError('invalid work-unit ownership')
            unit = current.remaining[0]
            diagnostic = next((d for d in current.diagnostics if d.unit_id == unit.unit_id), None)
            if owner is not None and not _within_recovery(owner, unit, current):
                if diagnostic is not None:
                    raise StageSchemaError(diagnostic.message, diagnostic=diagnostic.model_dump(exclude_none=True))
                raise recovery_refusal('outside_build_repair_scope', 'unit is outside the responsible repair scope', unit)
            if diagnostic is not None:
                feedback = diagnostic.model_dump(exclude_none=True)
        key = unit.unit_id
        if key in trial:
            fingerprint = (key, unit_candidate_fingerprint(unit, trial[key]))
            if fingerprint in rejected:
                raise ProposalFailure('proposal_no_progress', f'{key}: repeated equivalent rejected proposal.',
                                      feedback=feedback)
            rejected.add(fingerprint)
            if trace is not None and trace.reject(unit, trial[key], feedback):
                raise ProposalFailure('proposal_repeated_defect', f'{key}: the same scoped defect repeated.',
                                      feedback=feedback)
        if runtime is None:
            if feedback:
                raise StageSchemaError(feedback['message'], diagnostic=feedback)
            raise ValueError(f'{key}: missing proposal')
        if input_digest is None:
            input_digest = _digest(state)
        context = {
            'input_digest': input_digest, 'requirement_ids': unit.requirement_ids,
            'immutable_siblings': sorted((current.accepted.keys() | preserved_wiring) - {key}),
        }
        if key in trial:
            context['rejected_unit'] = trial[key]
        elif unit == owner:
            context['rejected_unit'] = proposals['units'][key]
        if unit == owner and (recovery.refs or recovery.pins):
            pins = sorted(set(recovery.pins))
            context['repair_refs'] = sorted(set(recovery.refs) - {ref for ref, _ in pins})
            if pins:
                context['repair_pins'] = pins
            context['preserve_other_assignments'] = True
        if unit.stage == current.stage:
            prompt_state, extras, units = current.prompt_state, current.extras, current.units
        else:
            # A replacement BOM can pass local validation before the accepted
            # order guard rejects it. Correct the BOM, not its wiring frontier.
            prompt_state, extras = state, {}
            units = plan_stage_work_units(unit.stage, state, extras)
        kwargs = dict(schema={}, context=context, prompt_state=prompt_state, extras=extras,
                      unit_count=sum(u.planned_resolution_source != 'lowerer' for u in units))
        if trace is None:
            trial[key] = _request(runtime, unit.stage, scope=key, feedback=feedback, unit=unit, **kwargs)
        else:
            # A build repair may continue only after a newly diagnosed electrical
            # defect, not after a failed transport or a generic request to retry.
            trial[key] = trace.request(runtime, unit, feedback=feedback, **kwargs)
            if unit == owner:
                replacement_checked = False
        feedback = None