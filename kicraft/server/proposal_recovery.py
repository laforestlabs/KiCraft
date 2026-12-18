"""Evidence and metering for one build-triggered electrical repair transaction."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from .proposal_runtime import ProposalFailure
from .spend_guard import BudgetExceeded, KillSwitchEngaged
from .stage_contracts import StageSchemaError
from .stage_work_units import StageWorkUnit, unit_candidate_fingerprint


# Use detector identities, not instructions or keywords found in build prose.
_DETECTORS = {
    'allocation': {'9.19', '9.43', 'conflicting_pin_request', 'conflicting_pin_capability'},
    'incompatibility': {'9.10', '9.16', '9.17', '9.20', '9.25', '9.27', '9.34', '9.44', 'incompatible_converter',
                        'wrong_footprint', 'map_pair_conflict', 'named_order_changed', 'wiring_assignment_outside_scope',
                        'bom_assignment_outside_scope'},
    'missing_qualification': {'9.26', '9.28', '9.33', 'footprint_inventory', 'symbol_inventory',
                              'missing_qualification', 'unverified_converter_compatibility',
                              'missing_mcu_application_contract', 'input_voltage_range_unqualified',
                              'missing_requirement_implementation'},
    'ambiguity': {'ambiguous_build_repair_scope', 'contradictory_build_repair_scope',
                  'unattributed_build_repair', 'outside_build_repair_scope', 'bom_repair_remap_unproven'},
    'stock': {'stock_unavailable', 'order_unavailable', 'out_of_stock'},
    'placement': {'courtyards_overlap', 'placement_infeasible', 'malformed_board_geometry', 'empty_board'},
    'routing': {'unconnected', 'shorts', 'routing_infeasible'},
    'physical': {'keepout_intrusion', 'layout_failure', 'verification_failed', 'missing_refs'},
    'infeasibility': {'infeasible', 'unsatisfied_pin_capability', 'i2c_address_exhausted', 'i2c_sink_exhausted'},
    'unmet_obligation': {'9.11', '9.14', '9.21', '9.31', '9.42', 'physical_obligation_unfulfilled'},
    'bounded_search_exhaustion': {'pin_allocation_inconclusive', 'search_limit', 'search_exhausted',
                                  'unit_repair_exhausted', 'provider_call_budget_exhausted'},
}
_CATEGORY = {code: category for category, codes in _DETECTORS.items() for code in codes}
# These are not electrical proposal edits. In particular, routing DRC evidence
# does not grant a BOM substitution and a stock failure does not authorize a new order.
_TERMINAL_REMEDY = {
    'placement': 'review the affected placement region without changing the electrical design',
    'routing': 'review the affected routes without changing the electrical design',
    'physical': 'inspect the physical evidence; preserve the electrical design',
    'missing_qualification': 'qualify the existing choice or obtain an explicit new selection',
    'stock': 'refresh sourcing for the same order or obtain an explicit new selection',
    'infeasibility': 'review the conflicting constraints before changing an accepted decision',
    'bounded_search_exhaustion': 'review the bounded search evidence before authorizing another search',
}
_METERS = ('drafts', 'repair_attempts', 'cost_usd', 'uncertain_exposure_usd')


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _leaves(diagnostic):
    if nested := diagnostic.get('findings'):
        for row in nested:
            yield from _leaves(row)
    else:
        yield diagnostic


def _codes(diagnostic):
    yield diagnostic.get('code')
    yield from diagnostic.get('gate_codes', ())
    yield from (key.replace('-', '_') for key, values in (diagnostic.get('defects') or {}).items() if values)


def _classes(diagnostic):
    classified = {
        _CATEGORY[code] for finding in _leaves(diagnostic) for code in _codes(finding) if code in _CATEGORY
    }
    return sorted(classified) or ['unclassified']


def _diagnostic_identity(diagnostic):
    """Compare machine findings and their coordinates/evidence, not prose or row order."""
    return _sha(sorted(_sha({
        **{key: row[key] for key in ('unit_id', 'requirement_id', 'sheet', 'usb_context') if key in row},
        'codes': sorted(code for code in _codes(row) if code),
        'evidence': sorted({_sha(item) for item in row.get('evidence', ())}),
        'defects': {key: sorted({_sha(item) for item in items}) for key, items in (row.get('defects') or {}).items()},
    }) for row in _leaves(diagnostic)))


def _meters(runtime, stage):
    if stage not in runtime.stages:
        return dict.fromkeys(_METERS, 0)
    snapshot = runtime.measurements(stage)
    return {key: snapshot[key] for key in _METERS}


def _scope(unit):
    return {'stage': unit.stage, 'unit_id': unit.unit_id, 'sheet': unit.sheet,
            'requirement_ids': list(unit.requirement_ids), 'refs': list(unit.refs)}


class UnitRecovery:
    """One diagnostic trail. Never writes workspace files or grants edit authority."""

    def __init__(self, recovery, proposals):
        trigger = {
            'code': 'build_failure', 'message': recovery.reason, 'kind': recovery.kind,
            'action': recovery.action, 'owner_stage': recovery.owner_stage,
            'failure_fingerprint': recovery.fingerprint, 'requirement_ids': sorted(set(recovery.requirement_ids)),
            'refs': sorted(set(recovery.refs)), 'gate_codes': sorted(set(recovery.gate_codes)),
            'pins': [list(pin) for pin in sorted(set(recovery.pins))], 'evidence': list(recovery.evidence),
        }
        if findings := recovery.diagnostics or ((recovery.diagnostic,) if recovery.diagnostic else ()):
            trigger['findings'] = list(findings)
        trigger['classes'] = sorted(set(_classes(trigger)) | {
            _CATEGORY[code] for code in trigger['gate_codes'] if code in _CATEGORY
        })
        if len(trigger['classes']) > 1 and 'unclassified' in trigger['classes']:
            trigger['classes'].remove('unclassified')
        self.receipt = {
            'schema_version': 1, 'baseline_units_sha256': _sha(proposals), 'trigger': trigger,
            'allowed_remedies': [], 'attempts': [], 'validations': [], 'rebindings': [],
        }
        self._seen_findings: set[tuple[str, str]] = set()

    def terminal_remedies(self):
        return [_TERMINAL_REMEDY[key] for key in self.receipt['trigger']['classes'] if key in _TERMINAL_REMEDY]

    def bind_owner(self, unit: StageWorkUnit, before):
        self.receipt['owner'] = _scope(unit)
        self.receipt['baseline_candidate_fingerprint'] = unit_candidate_fingerprint(unit, before)
        self.receipt['allowed_remedies'] = [
            'revise the owning BOM unit and revalidate dependent wiring' if unit.stage == 'bom'
            else 'revise only the responsible wiring assignments',
        ]
        return {**self.receipt['trigger'], 'unit_id': unit.unit_id,
                'allowed_remedies': self.receipt['allowed_remedies']}

    def reject(self, unit, candidate, diagnostic):
        fingerprint = _diagnostic_identity(diagnostic)
        self.receipt['validations'].append({
            **_scope(unit), 'candidate_fingerprint': unit_candidate_fingerprint(unit, candidate),
            'diagnostic': diagnostic, 'classes': _classes(diagnostic), 'diagnostic_sha256': fingerprint,
        })
        key = unit.unit_id, fingerprint
        repeated = key in self._seen_findings
        self._seen_findings.add(key)
        return repeated

    def request(self, runtime, unit, *, feedback, **kwargs):
        before = _meters(runtime, unit.stage)
        row = {**_scope(unit), 'feedback_sha256': _sha(feedback)}
        self.receipt['attempts'].append(row)
        try:
            candidate = runtime.request(unit.stage, scope=unit.unit_id, feedback=feedback, unit=unit, **kwargs)
        except ProposalFailure as exc:
            row['failure_kind'] = exc.failure_kind
            if exc.correction:
                row['diagnostic'] = exc.correction
            raise
        except (BudgetExceeded, KillSwitchEngaged):
            row['failure_kind'] = 'budget_refused'
            raise
        else:
            row.update(candidate_sha256=_sha(candidate), candidate_fingerprint=unit_candidate_fingerprint(unit, candidate))
            return candidate
        finally:
            after = _meters(runtime, unit.stage)
            row.update({key: after[key] - value for key, value in before.items()})

    def accepted(self, trial):
        self.receipt.update(outcome='validated', result_units_sha256=_sha(trial))

    def stopped(self, exc):
        diagnostic = getattr(exc, 'diagnostic', None)
        failure_kind = getattr(exc, 'failure_kind', None)
        if isinstance(exc, (BudgetExceeded, KillSwitchEngaged)):
            failure_kind = 'budget_refused'
        terminal = {'code': (diagnostic or {}).get('code') or failure_kind or 'resolution_failed',
                    'message': str(exc)}
        terminal['classes'] = _classes(diagnostic or terminal)
        if diagnostic:
            terminal['diagnostic'] = diagnostic
        self.receipt.update(outcome='stopped', terminal=terminal)

    def snapshot(self):
        self.receipt['totals'] = {
            key: sum(row[key] for row in self.receipt['attempts']) for key in _METERS
        }
        return self.receipt


def recovery_refusal(code, detail, unit=None, *, evidence=()):
    message = f'{unit.unit_id}: {detail}' if unit else detail
    return StageSchemaError(message, diagnostic={
        'code': code, 'severity': 'repair_required', 'message': message, 'evidence': list(evidence),
        **({'unit_id': unit.unit_id, 'sheet': unit.sheet} if unit else {}),
        **({'requirement_id': unit.requirement_ids[0]} if unit and len(unit.requirement_ids) == 1 else {}),
    })


def unaffected_part_losses(unit, affected_refs, previous_parts, current_parts):
    """Find out-of-scope removals even when identical occurrences are renumbered."""
    def identity(part):
        return _sha({key: value for key, value in part.items() if key != 'ref'})

    remaining = Counter(identity(part) for part in current_parts.values() if part['resolution_id'] == unit.unit_id)
    missing = []
    for ref, part in previous_parts.items():
        if ref not in affected_refs and part['resolution_id'] == unit.unit_id:
            key = identity(part)
            if remaining[key]:
                remaining[key] -= 1
            else:
                missing.append(f"{ref}: {part.get('mpn') or part['value']}")
    return missing


def named_order_losses(state, unit, previous_parts, current_parts):
    """An accepted concrete named order cannot disappear from the responsible BOM unit."""
    from kicraft.design.part_identity import reviewed_part

    named = {name.strip().casefold() for name in state['intent'].get('named_parts', ())}
    named.update(row['exact_part'].strip().casefold() for row in state['architecture']['requirements']
                 if row['id'] in unit.requirement_ids and row.get('exact_part'))
    named.update(part.identity.casefold() for name in tuple(named) if (part := reviewed_part(name)))
    if not named:
        return []

    def counts(parts):
        return Counter((str(part['mpn']).strip().casefold(), part['symbol'], part['footprint'], part.get('assembly'))
                       for part in parts.values() if part['resolution_id'] == unit.unit_id
                       and str(part.get('mpn') or '').strip().casefold() in named)

    return [f'{order} ({symbol}, {footprint}): missing {quantity} accepted occurrence(s)'
            for (order, symbol, footprint, _), quantity in sorted(
                (counts(previous_parts) - counts(current_parts)).items(), key=lambda item: repr(item[0]),
            )]
