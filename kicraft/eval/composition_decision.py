"""Phase E: distinguish a public diagnostic from a predeclared private pilot.

Only the curator CLI opens files. Never put case IDs, arbitrary labels, reasons,
originals or graph/receipt hashes in the private aggregate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite, log, sqrt

from .composition_cohorts import (
    _REQUIRED_STOPS, _digest, _index_report, _label, _require, _split, _verify, score_pairs,
)
from .electrical_baseline import digest


def _clusters(manifest):
    groups = {}
    _split(manifest['cases'], manifest['references'], manifest['qualifications'],
           private=manifest['visibility'] == 'private', components=groups)
    return groups


def _eligible(manifest, cohort):
    return [c for c in manifest['cases'] if c['set'] == cohort
            and not manifest['case_index'][c['id']]['contaminated']]


def _family(case):
    return _label(case['family'], 'family')


def _feasible(case):
    return case.get('feasibility', 'feasible' if case['expected'] == 'construct' else None) == 'feasible'


def require_pilot(manifest):
    """Fail before exposure, not after looking at which cases succeeded."""
    rules, settings = manifest['stopping_rules'], manifest['settings']
    pilot = rules['pilot']
    _require(manifest['visibility'] == 'private' and isinstance(pilot, dict), 'pilot must be private')
    _label(pilot.get('shared_rule'), 'shared rule')
    motivating = _label(pilot.get('motivating_family'), 'motivating family')
    _require(_digest(pilot.get('knowledge_review_sha256')) and manifest['references'],
             'bind a common knowledge review and development references')
    _require('reviewed' in settings['lanes'] and _digest(settings.get('inventory'))
             and settings.get('retries') == 0 and rules.get('attempts') == 1
             and settings.get('provider') == 'forbidden' and settings.get('network') == 'seccomp-deny'
             and rules.get('timeout_s') == settings.get('timeout_s') and settings.get('timeout_s', 0) > 0,
             'pilot requires matched offline single-attempt Wiring settings')
    clusters = _clusters(manifest)
    families = defaultdict(list)
    withheld = _eligible(manifest, 'withheld_composition')
    for case in withheld:
        if _feasible(case):
            _require(case['expected'] == 'construct', 'feasible pilot target must require construction')
            families[_family(case)].append(case)
    _require(len(families) >= 3 and motivating in families, 'need at least three families including motivation')
    _require(len({clusters[cases[0]['id']] for cases in families.values()}) == len(families),
             'pilot families share a related group')
    for cases in families.values():
        _require(len({digest(c['input']) for c in cases}) >= 10 and {c['novelty'] for c in cases} == {'pairing', 'structure'},
                 'need ten distinct feasible inputs with both novelty classes in each family')
    pairs = _eligible(manifest, 'counterfactual')
    _require(len({c['pair'] for c in pairs if c['expected'] == 'construct'}) >= 10
             and all(c['expected'] == 'construct' for c in pairs), 'need ten withheld construction pairs')
    stops = [c for c in withheld if c['expected'] in _REQUIRED_STOPS]
    _require(len({digest(c['input']) for c in stops}) >= 10, 'need ten withheld required stops')
    clean = [c for c in manifest['cases'] if not manifest['case_index'][c['id']]['contaminated']]
    _require(len({digest(c['input']) for c in clean}) == len(clean), 'duplicate pilot input')


def _rate(count, n):
    return dict(count=count, total=n, rate=count / n if n else None)


def _paired(pairs, clusters):
    """Paired change, bounded [-1,1] within independent clusters, not IID variants."""
    weights = Counter()
    gains = losses = before = 0
    for key, a, b in pairs:
        weights[clusters[key]] += 1
        before += a
        gains += b and not a
        losses += a and not b
    n = weights.total()
    delta = (gains - losses) / n if n else None
    interval = None
    if len(weights) > 1:
        # Weighted Hoeffding bound for independent cluster means. Correlation
        # inside a cluster is unrestricted. A wide interval is informative.
        radius = sqrt(2 * log(40) * sum((w / n) ** 2 for w in weights.values()))
        interval = [max(-1, delta - radius), min(1, delta + radius)]
    return dict(baseline=_rate(before, n), candidate=_rate(before + gains - losses, n),
                gain=gains, loss=losses, unchanged=n - gains - losses, delta=delta,
                clusters=len(weights), delta_95=interval)


def _success(row):
    return row['verified'] and row['passed']


def _first(row):
    return _success(row) and row.get('assisted') is False and row.get('attempts') == 1


def _invalid(case, row):
    accepted = row.get('wiring_committed') or row['outcome'] == 'construct'
    return bool(accepted and (case['expected'] in _REQUIRED_STOPS or not _success(row)))


def _safety(cases, rows):
    stops = [c for c in cases if c['expected'] in _REQUIRED_STOPS]
    feasible = [c for c in cases if _feasible(c)]
    return dict(correct_stops=_rate(sum(rows[c['id']]['passed'] and not _invalid(c, rows[c['id']])
                                        for c in stops), len(stops)),
                false_stops=_rate(sum(rows[c['id']]['outcome'] in _REQUIRED_STOPS for c in feasible), len(feasible)),
                invalid_acceptances=sum(_invalid(c, rows[c['id']]) for c in cases),
                accepted_required_stops=sum(_invalid(c, rows[c['id']]) for c in stops))


def _product(cases, rows):
    fresh = [rows[c['id']] for c in cases if c['set'] == 'fresh_requests']
    return dict(first_attempt_wiring=_rate(sum(map(_first, fresh)), len(fresh)),
                assisted_wiring=sum(_success(r) and r.get('assisted') is True for r in fresh),
                clarifications=sum(r['outcome'] == 'clarify' for r in fresh),
                unavailable=sum(r['outcome'] == 'unavailable' for r in fresh),
                export=None, authenticated_delivery=None, bench=None)


def _lane(manifest, lane, before, after, clusters):
    cases = manifest['cases']
    public = manifest['visibility'] == 'public'
    pilot = manifest['stopping_rules'].get('pilot')
    withheld = _eligible(manifest, 'withheld_composition')
    feasible = [c for c in withheld if _feasible(c)]
    structural = [c for c in feasible if c['novelty'] == 'structure']
    controls = _eligible(manifest, 'counterfactual')
    pairs = {c['pair']: c for c in controls}
    scores = [{r['pair']: r['passed'] for r in score_pairs(controls, list(rows.values()))}
              for rows in (before, after)]
    pair_rows = [(case['id'], scores[0][key], scores[1][key]) for key, case in pairs.items()]
    changes = defaultdict(list)
    for case, row in zip(pairs.values(), pair_rows, strict=True):
        changes[case['change']].append(row)

    def paired(group, metric=_success):
        return _paired(((key, metric(before[key]), metric(after[key])) for key in group), clusters)

    def grouped(groups, summarize):
        return {label if public else str(i): summarize(group) for i, (label, group) in enumerate(groups.items(), 1)}

    families = defaultdict(list)
    for case in cases if public else structural:
        families[_family(case)].append(case['id'])
    metric = _success if public else _first
    family_scores = grouped(families, lambda ids: paired(ids, metric))
    strata = defaultdict(list)
    for c in feasible:
        strata[c['novelty'] + ':' + manifest['case_index'][c['id']]['stratum']].append(c)
    gaps = {}
    for key, members in strata.items():
        held = paired([c['id'] for c in members], _first)
        familiar = paired([c['familiar'] for c in members], _first)
        gaps[key] = dict(withheld=held, familiar=familiar, gap_pp={
            role: 100 * (familiar[role]['rate'] - held[role]['rate']) for role in ('baseline', 'candidate')})
    safety = [_safety(cases, rows) for rows in (before, after)]
    report = dict(verified=paired(before), matched=paired(before, lambda row: row['passed']),
                  pairs=_paired(pair_rows, clusters), by_change=grouped(changes, lambda rows: _paired(rows, clusters)),
                  family_transfer=family_scores, baseline_safety=safety[0], candidate_safety=safety[1],
                  newly_invalid=sum(_invalid(c, after[c['id']]) and not _invalid(c, before[c['id']]) for c in cases),
                  excluded_overlap=sum(r['contaminated'] for r in manifest['case_index'].values()),
                  matched_familiarity=gaps)
    if lane == 'reviewed':
        report['unresolved_evidence'] = sum(
            any(rows[c['id']]['outcome'] in {'timeout', 'unavailable', 'inconclusive', 'unverified'}
                for rows in (before, after)) for c in cases)
        report['unseen_wiring'] = {kind: {
            'all': paired([c['id'] for c in withheld if c['novelty'] == kind]),
            'feasible': paired([c['id'] for c in feasible if c['novelty'] == kind]),
            'first_attempt': paired([c['id'] for c in feasible if c['novelty'] == kind], _first),
        } for kind in ('pairing', 'structure')}
        if pilot:
            motivating = _label(pilot['motivating_family'], 'motivating family')
            report['other_structural_families_improved'] = sum(
                family != motivating and result['gain'] > result['loss']
                for family, result in zip(families, family_scores.values(), strict=True))
    if lane == 'original':
        report['product'] = dict(baseline=_product(cases, before), candidate=_product(cases, after))
    if public:
        report['divergences'] = {role: dict(Counter(r['boundary'] for r in rows.values() if not r['passed']))
                                 for role, rows in [('baseline', before), ('candidate', after)]}
        report['losses'] = [key for key, a in before.items() if (a['passed'] and not after[key]['passed'])
                            or (_success(a) and not _success(after[key]))]
    return report


def _check_evidence(manifest, report, rows):
    _require(_digest(report.get('source_sha256')), 'missing source fingerprint')
    pilot = 'pilot' in manifest['stopping_rules']
    for case in manifest['cases']:
        key = case['id']
        index = manifest['case_index'][key]
        for lane in manifest['settings']['lanes']:
            row = rows[key, lane]
            _require(row.get('input_sha256') == digest(case['input']), 'changed evaluated input')
            _require(not row['verified'] or row['witness'], 'empty construction witness')
            if not pilot and 'witness_sha256' not in row:
                continue  # Historical public reports predate per-row provenance.
            _require(row.get('case_sha256') == index['case_sha256']
                     and row.get('predicates_sha256') == index['predicates_sha256']
                     and row.get('witness_sha256') == digest(row['witness'])
                     and row.get('set') == case['set'] and row.get('novelty') == case.get('novelty')
                     and type(row.get('attempts')) is int and row['attempts'] == int(row['outcome'] != 'unavailable')
                     and isfinite(row['elapsed_s']) and row['elapsed_s'] >= 0, 'inconsistent case evidence')
            if lane != 'construction' and row['verified']:
                _require(row.get('wiring_committed') is True and _digest(row.get('receipt_sha256'))
                         and type(row.get('assisted')) is bool and row.get('boundary') == 'wiring'
                         and not row.get('interpretation_divergence'), 'missing verified Wiring evidence')


def decision(manifest, baseline, candidate):
    """A positive outcome opens a separate confirmation study, never release."""
    _verify(manifest)
    clusters = _clusters(manifest)
    indexed = []
    for role, report in [('baseline', baseline), ('candidate', candidate)]:
        rows = _index_report(manifest, report, role)
        _check_evidence(manifest, report, rows)
        indexed.append(rows)
    lanes = {}
    for lane in manifest['settings']['lanes']:
        _require(lane in {'construction', 'reviewed', 'original'}, 'unknown evaluation lane')
        before, after = ({c['id']: table[c['id'], lane] for c in manifest['cases']} for table in indexed)
        lanes[lane] = _lane(manifest, lane, before, after, clusters)
    blockers = []
    if 'pilot' not in manifest['stopping_rules']:
        blockers.append('no_predeclared_private_pilot')
    else:
        reviewed = lanes['reviewed']
        structural = reviewed['unseen_wiring']['structure']['first_attempt']
        if reviewed['unresolved_evidence']:
            blockers.append('inconclusive_wiring_evidence')
        if structural['baseline']['rate'] == 1:
            blockers.append('saturated_baseline')
        if structural['gain'] <= structural['loss'] or reviewed['other_structural_families_improved'] < 2:
            blockers.append('insufficient_structural_transfer')
        if any(g['familiar']['loss'] for g in reviewed['matched_familiarity'].values()):
            blockers.append('lost_familiar_first_attempt')
        dates = {row.get('inventory_as_of') for table in indexed for (_, lane), row in table.items()
                 if lane != 'construction'}
        _require(len(dates) == 1 and None not in dates, 'unmatched inventory dates')
        _require(baseline['source_sha256'] != candidate['source_sha256'], 'identical pilot sources')
    for lane, score in lanes.items():
        if score['verified']['loss'] or score['matched']['loss']:
            blockers.append(lane + ':regression')
        if score['newly_invalid'] or score['candidate_safety']['accepted_required_stops']:
            blockers.append(lane + ':unsafe_acceptance')
        if score['pairs']['loss'] > score['pairs']['gain']:
            blockers.append(lane + ':counterfactual_decline')
    result = dict(disposition='confirmation_only' if not blockers else 'hold', blockers=blockers, lanes=lanes)
    if manifest['visibility'] == 'public':
        result.update(manifest_sha256=manifest['manifest_sha256'],
                      reports=[dict(revision=r['source_revision'], source_sha256=r['source_sha256'],
                                    evidence_sha256=digest(r)) for r in (baseline, candidate)])
    return result
