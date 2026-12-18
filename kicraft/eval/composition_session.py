"""Production session evidence for reviewed input and offline original intent replay."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import active_count
from unittest.mock import patch

from kicraft.design.models import BOM, ConversationState, IntentSlot
from kicraft.design.requirements import canonicalize_intent
from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.parts_library.inventory import ExactObservation, identity_key
from kicraft.parts_library.jlcparts import is_unsourceable_hardware
from kicraft.server import stage_runtime
from kicraft.server.electrical_session import CONFIRM, digest, graph_digest
from kicraft.server.proposal_runtime import ProposalFailure
from kicraft.server.session import read_state, run_session

from . import composition_witness
from .electrical_candidate import _sourcing_witness
from .electrical_interpretation import _key, score


_TARGETED_STOPS = {'reject', 'clarify', 'unsupported', 'inconclusive'}
_PROPOSAL_REQUIRED = 'offline_proposal_required'


def passed(case: dict, outcome: str, reason: str) -> bool:
    """Credit a verified construction, or the predeclared specific stop only."""
    expected = case['expected']
    if outcome == 'construct':
        return expected in {'construct', 'construct_or_stop'}
    if outcome not in _TARGETED_STOPS:
        return False
    stop = case.get('stop')
    return bool(stop and stop in reason and (
        expected == outcome or expected == 'construct_or_stop' and outcome != 'inconclusive'
    ))


def _replay_intent(root: Path, brief: str, text: str) -> tuple[dict, dict | None]:
    """Supply one recorded completion at the provider boundary, not a committed slot."""
    if active_count() != 1:
        raise RuntimeError('offline intent replay requires a single-threaded process')
    client = object()  # No methods that could reach a provider or the spend ledger.
    retained = None
    used = False

    def replay_facts(active_client, prepared, **kwargs):
        nonlocal used
        if active_client is not client or prepared.stage != 'intent' or used:
            raise ProposalFailure('offline_replay_exhausted', 'Only one recorded intent response is available.')
        used = True
        return stage_runtime.ProviderFacts(
            raw=text, finish='stop', rounds=None, tool_calls=None, cost_usd=0.0,
            had_content=True, loop_detected=False, collection_limit=None,
            loop_abort_reason=None, collection_counts={}, draft_ordinal=1,
        )

    def observe(event):
        nonlocal retained
        if candidate := event.get('candidate'):
            retained = candidate

    # The offline profiler and seccomp stay installed. Only this one local
    # response source differs; the normal parser, question policy and commit run.
    with patch.object(stage_runtime, 'call_stage_provider', replay_facts):
        result = run_session(root, brief, ['intent'], client=client, auto_default_questions=True,
                             max_retries=0, attempt_observer=observe)
    return result, read_state(root).get('intent') or result.get('partial_intent') or retained


def _divergence(reference: IntentSlot, actual: IntentSlot) -> dict:
    differences = score(reference, actual)

    def services(intent):
        owners = {fact.original_obligation_id: _key(fact) for fact in intent.obligations}
        return [(service, (owners.get(service.owner, service.owner), service.function))
                for service in intent.services]

    def unmatched(left, right):
        counts = Counter(key for _, key in right)
        out = []
        for service, key in left:
            if counts[key]:
                counts[key] -= 1
            else:
                out.append(service.model_dump())
        return sorted(out, key=lambda row: (row['owner'], row['function']))

    expected_services, saved_services = services(reference), services(actual)
    differences['missing_services'] = unmatched(expected_services, saved_services)
    differences['invented_services'] = unmatched(saved_services, expected_services)
    return {key: value for key, value in differences.items() if value}


def _stop_outcome(result: dict, reason: str, source: IntentSlot | None) -> str:
    if result['status'] == 'awaiting_input':
        return 'clarify'
    failure = result.get('failure_kind')
    if failure == _PROPOSAL_REQUIRED:
        return 'proposal_required'
    if failure in {'electrical_inconclusive', 'electrical_unavailable'} or any(text in reason for text in (
        'retail orderability for ', 'unverified supplier identity', 'offline catalog unavailable',
        'assembly inventory', 'insufficient stock', 'search inconclusive', 'verify retail stock',
        'not listed in the offline', 'no orderable catalog match',
    )):
        return 'inconclusive'
    if failure in {'electrical_unsupported', 'electrical_refusal'}:
        if any(text in reason for text in (
            'no compatible controller provides', 'unsatisfied_pin_capability', 'no joint assignment',
            'demand exceeds ', 'duplicate fixed address', 'Conflicting or nonpositive electrical operating points',
            'conversion direction contradicts',
        )) or (
            source is not None and source.evidence is not None
            and any(decision.text in reason for decision in source.evidence.contradictions)
        ):
            return 'reject'
        return 'unsupported'
    return 'unverified'


def _reason(result: dict) -> str:
    if questions := result.get('questions'):
        return '; '.join(question['text'] for question in questions)
    if message := result.get('message'):
        return message
    return next((stage['error'] for stage in reversed(result['results']) if stage.get('error')),
                result.get('failure_kind') or result['status'])


def _sourcing_proof(bom: BOM, graph: dict, receipt: dict) -> bool:
    sourcing = receipt['sourcing']
    part_bytes = json.dumps(graph['parts'], sort_keys=True, separators=(',', ':')).encode()
    if sha256(part_bytes).hexdigest() != sourcing['parts_digest']:
        return False
    rows = sourcing['parts']
    orders = {row['ref']: row for row in rows if row.get('kind') != 'accessory'}
    if len(orders) != len(bom.parts) or len(orders) != sum(row.get('kind') != 'accessory' for row in rows):
        return False
    quantities = Counter()
    for part in bom.parts:
        row = orders[part.ref]
        if not part.assembly:
            if row['verdict'] != 'excluded_not_assembled':
                return False
        elif is_unsourceable_hardware(part.footprint):
            if row['verdict'] != 'excluded_not_orderable' or part.lcsc:
                return False
        elif row['verdict'] != 'pass' or not part.lcsc or row['exact_lcsc'] != part.lcsc:
            return False
        else:
            quantities[part.lcsc] += 1
    # Reuse the existing accessory re-derivation; a fabricated copper feature
    # is explicitly excluded above, not mistaken for an orderable part.
    if not _sourcing_witness(graph, {**sourcing, 'parts': [
        row for row in rows if row.get('verdict') != 'excluded_not_orderable'
    ]}):
        return False
    for row in rows:
        if row.get('kind') == 'accessory':
            quantities[row['exact_lcsc']] += row['quantity']
    policy = sourcing['policy']
    for code, quantity in quantities.items():
        assembly, retail = sourcing['observations'][code]
        if not assembly or not retail or not ExactObservation(assembly, retail).proves_retail_order(code, assembly['model']):
            return False
        if (assembly['stock'] < max(policy['jlc_floor'], quantity)
                or retail['stock'] < max(policy['retail_automatic_floor'], retail['min_buy'], quantity)):
            return False
    return all(row['verdict'] != 'pass' or (
        identity_key(row['catalog_mpn']) == identity_key(sourcing['observations'][row['exact_lcsc']][0]['model'])
        and row['assembly_stock'] == sourcing['observations'][row['exact_lcsc']][0]['stock']
        and row['retail_stock'] == sourcing['observations'][row['exact_lcsc']][1]['stock']
        and row['retail_min_buy'] == sourcing['observations'][row['exact_lcsc']][1]['min_buy']
    ) for row in orders.values())


def _verify(case, brief, state, receipt):
    if (not receipt or receipt != state.get('electrical_plan') or receipt['brief'] != digest(brief)
            or state.get('wiring_complete') is not True
            or not all(state.get(stage) for stage in DESIGN_STAGES[:-1])
            or not all(state['stage_status'].get(stage, {}).get('ok') is True for stage in DESIGN_STAGES)):
        raise ValueError('incomplete Wiring transaction or receipt mismatch')
    bom = BOM.model_validate(state['bom'])
    graph = bom.model_dump()
    fingerprint = graph_digest(graph)
    if receipt['graph'] != fingerprint:
        raise ValueError('committed graph does not match the Wiring receipt')
    if not _sourcing_proof(bom, graph, receipt):
        raise ValueError('sourcing receipt does not prove exact orders and sufficient stock for this BOM')
    witness = composition_witness.witness(case, state['architecture'], graph)
    if not witness:
        raise ValueError('no independent contact evidence for the case')
    orders = {code: assembly['model']
              for code, (assembly, _) in receipt['sourcing']['observations'].items() if assembly}
    return fingerprint, witness, orders


def _route(state, source, brief, boundary, requested_proposal):
    proposals = (state.get('pending_revision') or state.get('electrical_plan') or {}).get('proposals', {})
    arrangement = proposals.get('assignment', {}).get('arrangement', {})
    if requested_proposal or proposals.get('topology') or arrangement.get('origin') == 'proposal':
        return 'proposal'
    if proposals.get('assignment'):
        return 'solver_assignment'
    if boundary == 'intent':
        return None
    if (state.get('electrical_plan') or {}).get('graph'):
        return 'reviewed_assembly'
    # A failed transaction intentionally does not retain a topology decision.
    # Distinguish closed composition from a stopped assignment by the same
    # deterministic dispatch predicate, not by an expected case label.
    from kicraft.server.composition import resolve_composition

    try:
        selection = resolve_composition(canonicalize_intent(source, brief))
    except ValueError:
        return None
    return 'reviewed_assembly' if selection.complete else 'solver_assignment'


def run_case(case: dict, root: Path, *, lane: str, observed: dict | None = None) -> dict:
    """Run in an empty, offline project with the caller's frozen inventory.

    Original observations are sanitized transcripts containing only
    ``stages.intent`` (JSON response text), bound by the raw brief's
    ``brief_sha256``. Reviewed cases may pin the exact ``reviewed_profile``
    that a curator has approved; the approval is never used in original replay.
    """
    if lane not in {'reviewed', 'original'}:
        raise ValueError(f'unknown session lane: {lane}')
    if lane == 'reviewed' and observed is not None:
        raise ValueError('saved original interpretations are accepted only in the original lane')
    reference = IntentSlot.model_validate(case['input'])
    brief = reference.goal
    row = dict(id=case['id'], family=case['family'], route=None, boundary='intent',
               outcome='unavailable', reason=None, graph_sha256=None, verified=False, passed=False,
               witness={}, orders={}, lane=lane, assisted=False, interpretation_divergence=None,
               wiring_committed=False, receipt_sha256=None, failure_kind=None)
    if lane == 'original':
        if observed is None:
            return {**row, 'reason': 'no sanitized original interpretation was retained'}
        if observed.get('brief_sha256') != sha256(brief.encode()).hexdigest():
            raise ValueError('saved interpretation is not bound to this brief')
        stages = observed.get('stages')
        if (set(observed) - {'brief_sha256', 'stages', 'stem'} or not isinstance(stages, dict)
                or set(stages) != {'intent'} or not isinstance(stages['intent'], str)):
            raise ValueError('saved interpretation must contain exactly one Intent response, no circuit proposals')
    (root / 'brief.txt').write_bytes(brief.encode())
    path = root / '.kicraft' / 'state.json'
    path.parent.mkdir()
    if lane == 'reviewed':
        path.write_text(ConversationState(intent=reference).model_dump_json())
        source = reference
        result = None
    else:
        result, intent = _replay_intent(root, brief, stages['intent'])
        if (result['status'] == 'failed' and not result.get('failure_kind')
                and intent and intent.get('questions') and not intent.get('goal')):
            # Ordinary questions can request a replacement draft instead of
            # parking. We have one recorded response, not a second attempt.
            questions = '; '.join(q['text'] for q in intent['questions'])
            return {**row, 'reason': f'No retained follow-up interpretation for: {questions}'}
        source = IntentSlot.model_validate(intent) if intent and 'goal' in intent else None
        if source is not None:
            row['interpretation_divergence'] = _divergence(reference, source)

    requested_proposal = False

    def no_proposal():
        nonlocal requested_proposal
        requested_proposal = True
        raise ProposalFailure(_PROPOSAL_REQUIRED, 'A topology proposal is required; none may be replayed.')

    def compile_wiring(answers=None):
        return run_session(root, brief, DESIGN_STAGES[1:], answers=answers, client_factory=no_proposal,
                           max_retries=0, auto_default_questions=lane == 'original')

    if result is None or result['status'] == 'ok':
        result = compile_wiring()
        if lane == 'reviewed' and case.get('reviewed_profile') and result['status'] == 'awaiting_input':
            question, = result['questions']
            if (question['stage'] == 'architecture' and CONFIRM in question['options']
                    and question['text'].partition('\n\nProposed operating conditions: ')[2] == case['reviewed_profile']):
                row['assisted'] = True
                result = compile_wiring([dict(text=question['text'], decision_id=question['decision_id'], answer=CONFIRM)])

    state = read_state(root)
    boundary = result['last_stage']
    row.update(boundary=boundary, route=_route(state, source, brief, boundary, requested_proposal))
    if result['status'] == 'ok':
        row['wiring_committed'] = state.get('wiring_complete') is True
        receipt = result.get('receipt')
        try:
            fingerprint, witness, orders = _verify(case, brief, state, receipt)
        except (ValueError, KeyError, NotImplementedError) as exc:
            row.update(boundary='witness', outcome='unverified', failure_kind='witness_invalid', reason=str(exc))
        else:
            row.update(graph_sha256=fingerprint, witness=witness, receipt_sha256=digest(receipt))
            if row['interpretation_divergence']:
                row.update(outcome='unverified', failure_kind='interpretation_divergence',
                           reason='interpretation diverged from the reviewed requirements')
            else:
                row.update(outcome='construct', reason='Wiring receipt, sourcing and independent contact evidence agree',
                           verified=True, orders=orders)
    else:
        reason = _reason(result).replace(str(root.resolve()), '<project>')
        row.update(outcome=_stop_outcome(result, reason, source), reason=reason,
                   failure_kind=result.get('failure_kind'))
    if row['interpretation_divergence']:
        row['boundary'] = 'intent'
    row['passed'] = not row['interpretation_divergence'] and passed(case, row['outcome'], row['reason'])
    return row
