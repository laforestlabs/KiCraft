"""Fill only unowned electrical obligations. No workspace or commit authority."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import islice, zip_longest
import hashlib
import math
import re
import json

from pydantic import ValidationError

from kicraft.design.architecture_intent import (
    _APPLICATION_PREFIXES, _application_direction, _reference_port_name, _supply_port_name,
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
from .composition import Fragment, bind_fragment, resolve_composition
from .proposal_runtime import ProposalFailure
from .reviewed_filter import normalized_draft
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
    requirements = defs['IntentRequirement']['properties']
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
    definitions = defs['IntentSignal']['properties']
    definitions['from']['description'] = 'Local source as requirement_id.port_key (use the contract’s exact port key).'
    definitions['to']['description'] = (
        'Local peer(s) as requirement_id.port_key; never a block, net or protected endpoint. '
        'On a range, each peer and the source and name must contain exactly one {n}.'
    )
    defs['RequirementArray']['properties']['template']['description'] = (
        'Complete requirement template. Appends the decimal index to template.id; do not include {n} in id. '
        'Do not also declare the unindexed part in requirements. For one multi-pin terminal use a single '
        'requirement and index pin{n}, not a separate terminal for every contact.'
    )
    defs['FunctionalBlock']['properties']['count']['minimum'] = 1
    for model in ('IntentRequirement', 'FunctionalBlock'):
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


def _topology_fingerprint(raw, fragment):
    if fragment is None:
        # A malformed trial must be allowed to repair any field, including
        # names and identity references that are valid only in combination.
        return _digest(raw)
    value = fragment.model_dump(mode='json', by_alias=True, exclude_none=True)
    # Reject prose-only changes and row reordering, not fixes to sheet names,
    # links, counts, retained owners, or any other electrical contract field.
    for field, prose in (
        ('blocks', 'purpose'), ('connections', 'description'), ('sheets', 'function'),
        ('requirements', None), ('signals', None),
    ):
        value[field] = sorted(_digest({k: v for k, v in row.items() if k != prose})
                              for row in value[field])
    return _digest(value)


def _merge(source, selection, fragment, brief, *, autonomous=False):
    result = bind_fragment(source, selection, fragment)
    state = normalized_draft(source, result.draft)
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


def _topology_references(data):
    """Project the live registry, not versioned board publications or physical pads."""
    lowerers = {row.lowerer_id: row for row in registered_lowerers()}
    extras = {
        'circuit_lowerers': [
            _lowerer_topology_contract(lowerers[summary['lowerer']], summary)
            for summary in architecture_lowerer_summaries()
        ],
        'circuit_recipes': [
            _recipe_topology_contract(registration.definition)
            for registration in registered_recipes() if registration.definition.maturity == 'production'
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
    if standard := standard_form_factor_block(data):
        extras['standard_form_factor'] = standard
    if classes := reviewed_class_options_block(data):
        extras['reviewed_class_options'] = classes
    return extras


def _topology_repair_feedback(feedback, raw, fragment):
    """Focus feedback on repairable source rows, not expanded copies or wrapper prose."""
    origins = {}
    if fragment is not None:
        origins.update(
            (row['id'], f'requirements.{index}') for index, row in enumerate(raw['requirements'])
        )
        for index, item in enumerate(raw.get('requirement_arrays', ())):
            for number in range(int(item['start']), int(item['end']) + 1):
                origins[f"{item['template']['id']}{number}"] = f'requirement_arrays.{index}.template'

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


def resolve_topology(source, brief, proposals, runtime=None, *, selection=None, autonomous=False):
    """Restore accepted proposals without a model; never regenerate a failed proof."""
    selection = selection or resolve_composition(source)
    if selection.complete:
        if 'topology' in proposals:
            raise ValueError('stale proposal overlaps compiler ownership')
        return selection
    if 'topology' in proposals:
        return _merge(source, selection, Fragment.model_validate(proposals['topology']), brief,
                      autonomous=autonomous)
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
        'references': _topology_references(data),
    }
    if autonomous:
        scope["design_policy"] = (
            "Apply intent.assumptions as conditional design targets, not measured facts. "
            "Explicit requirements always win. Record concrete low-voltage bench limits and "
            "reasons in operating_conditions. No mains, approvals, substitutions or waivers. "
            "Rails must be within ±24 V. Retain all unowned obligations by exact ID."
        )
    schema = _topology_schema(selection.remaining)
    feedback = None
    base_feedback = None
    rejected = set()
    while True:
        raw = _request(runtime, 'architecture', scope='topology', schema=schema,
                       context=scope, feedback=feedback)
        fragment = None
        try:
            fragment = Fragment.model_validate(raw)
            candidate = _merge(source, selection, fragment, brief, autonomous=autonomous)
        except ValueError as exc:
            feedback = _topology_feedback(exc)
            if (feedback.get('requirement_id') in selection.protected
                    or any(row.get('requirement_id') in selection.protected for row in _findings(feedback))):
                raise
            key = _topology_fingerprint(raw, fragment)
            if key in rejected:
                raise ProposalFailure('proposal_no_progress', 'No progress on rejected topology.',
                                      feedback=feedback) from exc
            rejected.add(key)
            feedback = _topology_repair_feedback(feedback, raw, fragment)
            if fragment is not None and len({
                r.id for r in fragment.requirements if r.id not in selection.protected
            }) == len(fragment.requirements):
                # Only a shape-valid trial can serve as a repair base. Keep
                # arrays unexpanded; never persist a trial until _merge passes.
                scope = {**scope, 'rejected_fragment': raw}
                schema = {**schema, 'required': [], 'minProperties': 1, 'properties': {
                    **schema['properties'],
                    'remove_requirement_ids': {'type': 'array', 'uniqueItems': True,
                        'items': {'type': 'string', 'enum': [row['id'] for row in raw['requirements']]}},
                }}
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
    refs = set(recovery.refs)
    if (
        baseline.stage != 'wiring'
        or baseline.diagnostics
        or recovery.owner_stage not in {'bom', 'wiring'}
        or owners.intersection(protected)
    ):
        raise ValueError('cannot assign build defect to a mutable requirement')
    candidates = (
        plan_stage_work_units('bom', state, {}) if recovery.owner_stage == 'bom' else baseline.units
    )
    mutable = [unit for unit in candidates if baseline.unit_sources.get(unit.unit_id) == 'llm']
    if owners:
        affected = [unit for unit in mutable if owners.intersection(unit.requirement_ids)]
        if len(affected) != 1 or not owners.issubset(affected[0].requirement_ids):
            raise ValueError('ambiguous build-repair scope')
    else:
        parts = _committed_model_parts(baseline)
        if not refs or not refs.issubset(parts):
            raise ValueError('cannot assign build defect to a mutable requirement')
        part_owners = {parts[ref]['resolution_id'] for ref in refs}
        if recovery.owner_stage == 'bom':
            affected = [unit for unit in mutable if part_owners == {unit.unit_id}]
        else:
            affected = [
                unit for unit in mutable
                if refs.issubset(unit.refs) and part_owners == {_wiring_bom_owner(unit, parts)}
            ]
        if len(affected) != 1:
            raise ValueError('ambiguous build-repair scope')
    unit = affected[0]
    if set(unit.requirement_ids).intersection(protected):
        raise ValueError('cannot assign build defect to a mutable requirement')
    return unit


def _recovery_refusal(unit: StageWorkUnit, code: str, detail: str) -> StageSchemaError:
    message = f'{unit.unit_id}: {detail}'
    return StageSchemaError(message, diagnostic={
        'code': code,
        'severity': 'repair_required',
        'message': message,
        'unit_id': unit.unit_id,
        'sheet': unit.sheet,
        **({'requirement_id': unit.requirement_ids[0]} if len(unit.requirement_ids) == 1 else {}),
    })


def _restore_sibling_wiring(
    replaced: StageWorkUnit, baseline: UnitResolution, current: UnitResolution,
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
    return restored


def _remap_refusal(unit: StageWorkUnit, detail: str) -> StageSchemaError:
    return _recovery_refusal(
        unit, 'bom_repair_remap_unproven', f'cannot preserve previously accepted wiring: {detail}',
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


def resolve_proposals(source, selection, root, proposals, runtime, *, recovery=None, through='wiring'):
    """Validate trials against the same accepted siblings and immutable endpoints."""
    state = normalized_draft(source, selection.draft)
    rejected = set()
    trial = dict(proposals.get('units', {}))
    feedback = None
    owner = None
    recovery_feedback = None
    rebind_from = None
    preserved_wiring: set[str] = set()
    if recovery:
        if not (recovery.requirement_ids or recovery.refs):
            raise ValueError('cannot assign build defect to a mutable requirement')
        baseline = resolve_units(state, project_root=root, proposals=trial)
        owner = _recovery_unit(state, baseline, recovery, selection.protected)
        key = owner.unit_id
        rejected.add((key, unit_candidate_fingerprint(owner, trial.pop(key))))
        if owner.stage == 'bom':
            # No old reference is valid until the replacement BOM has been
            # validated. Hold untouched wiring off-trial until then.
            trial = {key: value for key, value in trial.items() if not key.startswith('wiring-')}
            rebind_from = baseline
        feedback = recovery_feedback = {
            'code': 'build_failure', 'message': 'A build check rejected this unit.',
            'evidence': recovery.evidence, 'unit_id': owner.unit_id,
        }
    while True:
        current = resolve_units(state, project_root=root, proposals=trial,
                                validate_bom_identity=bool(trial))
        if owner is not None and owner.unit_id in current.accepted:
            key = owner.unit_id
            if (key, unit_candidate_fingerprint(owner, trial[key])) in rejected:
                raise ProposalFailure('proposal_no_progress', f'{key}: repeated equivalent rejected proposal.',
                                      feedback=recovery_feedback)
            if rebind_from is not None and current.stage == 'wiring':
                restored = _restore_sibling_wiring(owner, rebind_from, current)
                rebind_from = None
                if restored:
                    trial.update(restored)
                    preserved_wiring.update(restored)
                    continue
        if preserved_wiring:
            for diagnostic in current.diagnostics:
                if diagnostic.unit_id in preserved_wiring:
                    raise StageSchemaError(diagnostic.message, diagnostic=diagnostic.model_dump(exclude_none=True))
        if through == 'bom' and current.stage == 'wiring':
            proposals['units'] = trial
            return current.prompt_state['bom']
        if current.graph is not None:
            try:
                _validate_constructed_architecture(state['architecture'], state,
                    project_root=str(root), constructed=current.graph)
            except StageSchemaError as exc:
                # Repair only a uniquely attributed model-owned endpoint. Never
                # turn an unscoped combined failure into a whole-graph redraft.
                if not exc.diagnostic:
                    raise
                unit = _graph_repair_unit(exc.diagnostic, current, selection.protected)
                if unit is None:
                    raise
                if owner is not None and not _within_recovery(owner, unit, current):
                    raise
                feedback = exc.diagnostic
            else:
                proposals["units"] = trial
                return
        else:
            ownership_error = next((d for d in current.diagnostics
                                    if d.code in {'immutable_work_unit', 'unknown_work_unit'}), None)
            if ownership_error is not None:
                raise StageSchemaError(ownership_error.message, diagnostic=ownership_error.model_dump(exclude_none=True))
            if not current.remaining:
                raise ValueError('invalid work-unit ownership')
            unit = current.remaining[0]
            if owner is not None and not _within_recovery(owner, unit, current):
                diagnostic = next((d for d in current.diagnostics if d.unit_id == unit.unit_id), None)
                if diagnostic is not None:
                    raise StageSchemaError(diagnostic.message, diagnostic=diagnostic.model_dump(exclude_none=True))
                raise _recovery_refusal(
                    unit, 'outside_build_repair_scope', 'unit is outside the responsible repair scope',
                )
            feedback = next((d.model_dump(exclude_none=True) for d in current.diagnostics
                             if d.unit_id == unit.unit_id), feedback)
        key = unit.unit_id
        if key in trial:
            fingerprint = (key, unit_candidate_fingerprint(unit, trial[key]))
            if fingerprint in rejected:
                raise ProposalFailure('proposal_no_progress', f'{key}: repeated equivalent rejected proposal.',
                                      feedback=feedback)
            rejected.add(fingerprint)
        if runtime is None:
            if feedback:
                raise StageSchemaError(feedback['message'], diagnostic=feedback)
            raise ValueError(f'{key}: missing proposal')
        # Stage units are local to a dependency-bound topology. A rejected trial
        # never replaces the previous candidate, or an unrelated accepted unit.
        trial[key] = _request(runtime, current.stage, scope=key, schema={},
            context={'input_digest': _digest(state), 'requirement_ids': unit.requirement_ids,
                     'immutable_siblings': sorted(current.accepted.keys() - {key}),
                     **({'rejected_unit': trial[key]} if key in trial else {})},
            feedback=feedback, unit=unit, prompt_state=current.prompt_state, extras=current.extras,
            unit_count=sum(u.planned_resolution_source != 'lowerer' for u in current.units))
        feedback = None