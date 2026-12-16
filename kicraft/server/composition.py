"""Resolve typed obligations into immutable circuit fragments and an open frontier.

Builders are electrical contracts, not routes through the session. A builder may
cover a strict subset. Only a validated expansion can own parts or pins.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import ModuleType
from collections import Counter
from itertools import combinations, islice
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kicraft.design import (
    reviewed_beacon, reviewed_dac, reviewed_distribution, reviewed_dualrail,
    reviewed_environment, reviewed_esp, reviewed_fanout, reviewed_highside, reviewed_ornament,
    reviewed_radio, reviewed_rs485, reviewed_servo, reviewed_usb_led,
)
from kicraft.design.architecture_intent import (
    ArchitectureIntent, IntentPower, IntentRequirement, IntentSheet, IntentSignal,
)
from kicraft.design.models import BlockConnection, FunctionalBlock, FunctionalSpec, IntentSlot
from kicraft.design.reviewed_composition import ReviewedDraft
from . import reviewed_can, reviewed_rp2040, reviewed_stm


# Each builder validates its own envelope. No ordering or successful lookup
# authorizes substitution, ignoring a fact, or writing the final architecture.
CONTRACTS = (
    reviewed_beacon, reviewed_can, reviewed_dac, reviewed_distribution,
    reviewed_dualrail, reviewed_environment, reviewed_esp, reviewed_fanout, reviewed_highside,
    reviewed_ornament, reviewed_radio, reviewed_rp2040, reviewed_rs485,
    reviewed_servo, reviewed_stm, reviewed_usb_led,
)


def fabrication_holds(architecture) -> tuple[str, ...]:
    """Derive holds from realized hardware, even for proposed compositions."""
    if not architecture:
        return ()
    families = {r.family for r in architecture.requirements}
    held = {
        'rp2040-usb-c-castellated': reviewed_rp2040,
        'fpc-connector': reviewed_fanout,
        'nrf52840-walsin-ble': reviewed_beacon,
        'protected-resistive-highside': reviewed_highside,
        'pca9685-servo-bank': reviewed_servo,
    }
    if 'usb-c-usb2-device' in families:
        held['stm32f103c8'] = reviewed_stm
    return tuple(sorted(contract.FABRICATION_HOLD for family, contract in held.items()
                        if family in families))


@dataclass(frozen=True)
class Composition:
    draft: ReviewedDraft | None
    remaining: tuple[str, ...]
    contracts: tuple[ModuleType, ...] = ()
    question: str | None = None
    profile: str | None = None
    protected: tuple[str, ...] = ()
    passive: str | None = None

    @property
    def complete(self):
        return self.draft is not None and not self.remaining


class RequirementArray(BaseModel):
    """Identical local parts with explicitly indexed identities, never inferred wiring."""
    model_config = ConfigDict(extra='forbid')
    template: IntentRequirement
    start: int = Field(ge=0, le=9999)
    end: int = Field(ge=0, le=9999)


class Fragment(BaseModel):
    """Provider surface: additive topology, no provenance or acceptance fields."""
    model_config = ConfigDict(extra='forbid')
    blocks: list[FunctionalBlock] = Field(min_length=1, max_length=64)
    connections: list[BlockConnection] = Field(default_factory=list, max_length=256)
    sheets: list[IntentSheet] = Field(min_length=1, max_length=64)
    requirements: list[IntentRequirement] = Field(min_length=1, max_length=256)
    requirement_arrays: list[RequirementArray] = Field(default_factory=list, max_length=64)
    signals: list[IntentSignal] = Field(default_factory=list, max_length=512)
    power: IntentPower = Field(default_factory=IntentPower)
    comms_protocols: list[str] = Field(default_factory=list, max_length=32)
    operating_conditions: list[str] = Field(default_factory=list, max_length=32)

    @field_validator('signals', mode='before')
    @classmethod
    def _array_references(cls, signals, info):
        """A whole-array reference in a matching range names its corresponding member.

        A scalar endpoint is never broadcast over different nets. Require an
        unambiguous array, identical bounds and an explicitly indexed net.
        """
        arrays = info.data.get('requirement_arrays')
        if not arrays or not isinstance(signals, list) or len(signals) > 512:
            return signals
        names = Counter(group.template.id for group in arrays)
        names.update(row.id for row in info.data.get('requirements', ()))
        # A template name may itself identify a concrete member of another
        # array. Never silently turn such a scalar endpoint into a range.
        if sum(max(0, group.end - group.start + 1) for group in arrays) > 256:
            raise ValueError('more than 256 requirements in arrays')
        names.update(f'{group.template.id}{n}' for group in arrays for n in range(group.start, group.end + 1))
        bounds = {group.template.id: (group.start, group.end)
                  for group in arrays if names[group.template.id] == 1}
        normalized = []
        for signal in signals:
            if not isinstance(signal, dict) or '{n}' not in str(signal.get('name', '')):
                normalized.append(signal)
                continue
            span = signal.get('start'), signal.get('end')

            def index(endpoint):
                if not isinstance(endpoint, str) or '{n}' in endpoint:
                    return endpoint
                owner, dot, port = endpoint.partition('.')
                if dot and bounds.get(owner) == span:
                    return f'{owner}{{n}}.{port}'
                return endpoint

            row = dict(signal)
            for key in ('from', 'from_ref', 'to'):
                if key in row:
                    value = row[key]
                    row[key] = [index(item) for item in value] if isinstance(value, list) else index(value)
            normalized.append(row)
        return normalized

    @model_validator(mode='after')
    def _expand(self):
        # Check physical size before allocating. Every concrete ID, ownership
        # claim and expanded net then goes through the ordinary sealed boundary.
        requirements = list(self.requirements)
        for group in self.requirement_arrays:
            if group.end < group.start or len(requirements) + group.end - group.start + 1 > 256:
                raise ValueError('invalid requirement array range or more than 256 requirements')
            fields = group.template.model_dump(exclude_none=True)
            for number in range(group.start, group.end + 1):
                fields['id'] = f'{group.template.id}{number}'
                requirements.append(IntentRequirement.model_validate(fields))
        if sum(1 if sig.start is None else sig.end - sig.start + 1 for sig in self.signals) > 512:
            raise ValueError('more than 512 expanded signals')
        self.requirements = requirements
        self.requirement_arrays = []
        self.signals = [row for sig in self.signals for row in sig.expanded()]
        return self


def _closed_fragment(source, draft, contract=None, passive=None):
    from .electrical_session import PROFILE, QUESTION
    if contract:
        question, profile = contract.QUESTION, contract.PROFILE
    elif passive == 'breakout':
        question = 'Which Type-C contact mapping should the passive headers expose?'
        profile = ('All 16 signal and rail groups on 2.54 mm headers; floating shell, '
                   'no CC termination or power negotiation')
    else:
        question, profile = QUESTION, PROFILE
    # The profile is a separate decision, not an inferred default in the
    # functional spec. Keep all other assumptions as normal semantic inputs.
    if profile in draft.spec.assumptions:
        draft = replace(draft, spec=draft.spec.model_copy(update={
            'assumptions': [text for text in draft.spec.assumptions if text != profile],
        }))
    ids = {o.original_obligation_id for o in draft.spec.obligations}
    return Composition(draft, tuple(o.original_obligation_id for o in source.obligations
                                    if o.original_obligation_id not in ids),
                       (contract,) if contract else (), question, profile,
                       tuple(r.id for r in draft.architecture.requirements), passive)


def resolve_composition(source: IntentSlot) -> Composition:
    """Enumerate qualified expansions; reserve their actual obligation ownership.

    Never project away operating, negative, order, count or geometric constraints.
    Additional independent physical demands can be proposed around a sealed block.
    """
    from .reviewed_filter import prepare_filter, prepare_passive
    from kicraft.design.supported_architecture import supported_architecture_intent, supported_functional_spec

    ids = tuple(o.original_obligation_id for o in source.obligations)
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate source obligation identity')
    # A legacy interpretation can carry *suggestions*. They stay in the
    # immutable source evidence and are explicitly superseded by a reviewed
    # profile, never treated as statements by the customer.
    explicit = [a for a in source.assumptions if not a.rstrip().casefold().endswith('(defaulted)')]
    inputs = source.model_copy(update={'assumptions': explicit})
    candidates = []
    failures = {}
    builders = [(m.prepare, m, None) for m in CONTRACTS]
    builders.extend([(prepare_filter, None, 'filter'), (prepare_passive, None, 'breakout')])
    physical = [o for o in source.obligations if o.kind == 'physical']
    # An adjustment and its mechanism must never become independent work.
    # Never omit competing instances of a class or a counted subject.
    from kicraft.design.part_identity import class_key, quantity_subject_binds
    coupled = {class_key(o.mechanism) for o in source.obligations if o.kind == 'adjustability'}
    classes = Counter(class_key(o.component_class) for o in physical)
    count_subjects = [o.subject for o in source.obligations if o.kind == 'quantity']
    separable = sorted(o.original_obligation_id for o in physical
                       if classes[class_key(o.component_class)] == 1
                       and class_key(o.component_class) not in coupled
                       and not any(quantity_subject_binds(subject, o.component_class) for subject in count_subjects))
    # Prefer maximal coverage. Search a complete tier or decline to guess;
    # never choose an assignment based on enumeration order.
    def projections():
        yield inputs, 0
        for n in range(1, min(len(physical), len(separable) + 1)):
            groups = list(islice(combinations(separable, n), 65))
            if len(groups) > 64:
                break
            for excluded in groups:
                obligations = [o for o in inputs.obligations if o.original_obligation_id not in excluded]
                yield inputs.model_copy(update={'obligations': obligations}), n

    for scope, uncovered in projections():
        if candidates and len(candidates[0].remaining) < uncovered:
            break
        for build, contract, passive in builders:
            try:
                draft = build(scope)
            except ValueError as exc:
                failures.setdefault(build, str(exc))
                continue
            candidates.append(_closed_fragment(source, draft, contract, passive))
    if candidates:
        if len(candidates) != 1:
            raise ValueError('ambiguous electrical assignment: competing ownership of source obligations')
        return candidates[0]
    # A refused protected construction is not unknown model work. The anchor
    # identifies a particular electrical function, not a board class.
    for fact in source.obligations:
        if (fact.kind == 'adjustability' and 'cutoff' in class_key(fact.parameter).split('-')
                and any(o.component_class == 'bnc-connector' for o in physical)):
            raise ValueError(failures[prepare_filter])
        if fact.kind == 'conversion':
            for module in (reviewed_highside, reviewed_usb_led):
                if module.claims_conversion(fact, inputs):
                    raise ValueError(failures[module.prepare])
            for module in (reviewed_rs485, reviewed_dac):
                if module.matches_conversion(fact):
                    raise ValueError(failures[module.prepare])
    if any(o.kind == 'quantitative' and class_key(o.quantity) in {'header-pitch', 'header-pin-pitch', 'pin-header-pitch'}
           for o in source.obligations) and any(
        o.component_class == 'usb-c-receptacle' for o in physical
    ) and all(o.component_class in {'usb-c-receptacle', 'pin-header'} for o in physical):
        raise ValueError(failures[prepare_passive])
    data = source.model_dump(exclude_none=True, exclude={'evidence'})
    spec = supported_functional_spec(data, brief=source.goal)
    if spec is not None:
        arch = supported_architecture_intent(data, spec, brief=source.goal)
        if arch is None:
            raise ValueError('inconsistent functional and electrical contract')
        draft = ReviewedDraft(FunctionalSpec.model_validate(spec), ArchitectureIntent.model_validate(arch))
        return Composition(draft, (), question='Confirm these operating conditions?',
                           profile='; '.join(draft.spec.assumptions) or 'Use the stated power and signal constraints.',
                           protected=tuple(r.id for r in draft.architecture.requirements))
    return Composition(None, ids)


# A question can move to the explicit operating-point review only if
# a complete reviewed construction offers a value for that decision.
# These describe topics, never values: the profile is the sole proposal.
_PROFILE_TOPICS = {
    "usb-role": r"usb[- ]?(?:type[- ]?)?c (?:port|connector|connection|interface|role|function)|role .{0,20}usb[- ]?c",
    "cutoff": r"cut[- ]?off[- ](?:frequency|range)",
    "supply": r"(?:supply|input|power[- ]source) voltage|voltage (?:range )?(?:must|should|will) (?:power|the board)|power input|supply source",
    "filter-loading": r"(?:input signal|source impedance|output[- ]load|load impedance)",
    "logic": r"logic (?:voltage|level)",
    "load": r"\bload\b",
    "output-current": r"(?:output|continuous|maximum|load) current|current .{0,30}(?:rail|output)",
    "load-voltage": r"(?:load|supply) voltage",
    "servo-supply-voltage": r"servo[- ](?:power[- ])?supply voltage",
    "emitter-duty": r"(?:led|lighting|flash).{0,40}(?:duty|pattern|behavio[u]?r|simultaneous|continuously)",
    "cell": r"coin[- ]cell (?:type|size|model)",
    "swd-pinout": r"\bswd (?:header )?pinout\b",
    "sensor-integration": r"\bwhere (?:should|must) .{1,35}sensor be located\b",
    "direction-control": r"\bde/re jumper\b",
    "span": r"analog output voltage",
    "mapping": r"(?:contact|pin) mapping|duplicated usb[- ]?c contacts",
}


def reviewed_question_offer(source: IntentSlot, questions: list[dict], *, selection=None) -> bool:
    """Identify a reviewed answer. Never treat a match as approval."""
    if not questions or not source.evidence or source.evidence.contradictions:
        return False
    try:
        selection = selection or resolve_composition(source)
    except ValueError:
        return False
    if not selection.complete or not selection.profile or not selection.question:
        return False
    offered = {key for module in selection.contracts for key in getattr(module, "PROFILE_DECISIONS", ())}
    if any(q.reason != "missing" or q.subject not in offered for q in source.evidence.unknowns):
        return False
    if selection.passive == "filter":
        offered.update(("cutoff", "filter-loading"))
    if selection.passive == "breakout":
        offered.add("mapping")
    for module in selection.contracts:
        if module in (reviewed_environment, reviewed_dualrail, reviewed_dac, reviewed_distribution,
                      reviewed_rp2040, reviewed_esp, reviewed_stm, reviewed_rs485, reviewed_radio):
            offered.add("supply")
        if module is reviewed_beacon:
            offered.add("cell")
        if module is reviewed_dac:
            offered.update(("span", "logic", "load"))
        if module is reviewed_stm:
            offered.add("swd-pinout")
        if module in (reviewed_esp, reviewed_environment):
            offered.add("sensor-integration")
        if module is reviewed_rs485:
            offered.add("direction-control")
    for question in questions:
        text = question["text"].casefold()
        if question.get("reconcile_target") or question.get("decision_id"):
            return False
        # Tags can only nominate a proposal. Do not let a mistagged
        # question authorize an uncovered interface or a substitution.
        if "pinout" in text and ("swd-pinout" not in offered or "pinout" in re.sub(
            r"\bswd (?:header )?pinout\b", "", text
        )):
            return False
        if text.count("?") > 1 or re.search(
            r"\b(?:conflict|incompatible|instead|replace|substitute|enclosure|waive|approve|"
            r"insulation|isolation|clearance|surge|certification|bandwidth|accuracy|tolerance)\b", text
        ):
            return False
        if topics := question.get("topics"):
            if not set(topics).issubset(offered):
                return False
            continue
        # A follow-up reminder to check equipment is not a second decision.
        prompt, _, reminder = text.partition("?")
        if reminder.strip() and not reminder.strip().startswith(("check ", "please check ")):
            return False
        prompt = re.sub(r"\b(?:power|supply|input) (?:source and voltage|voltage and source)\b",
                        "supply voltage", prompt)
        prompt = re.sub(r"\bcoin[- ]cell (?:type|size|model) or (?:type|size|model)\b", "coin-cell type", prompt)
        for clause in re.split(r"\b(?:and|or)\b|[,;]", prompt):
            if not any(re.search(pattern, clause) for key, pattern in _PROFILE_TOPICS.items() if key in offered):
                return False
    return True


def _implementation_owners(source, proposal):
    """Propagate a block claim only along a unique local implementation edge.

    This assigns responsibility for a proof, not proof itself. The same class,
    contact, coverage and graph checks apply as for an explicit claim.
    """
    from kicraft.design.models import obligation_requires_requirement_owner

    rows = proposal.requirements
    claimed = {key for row in rows for key in row.obligation_ids}
    missing = {fact.original_obligation_id: fact for fact in source.obligations
               if fact.original_obligation_id not in claimed and obligation_requires_requirement_owner(fact)}
    if not missing:
        return rows
    blocks = {}
    for block in proposal.blocks:
        for key in block.obligation_ids:
            if key in missing:
                blocks.setdefault(key, set()).add(block.name)
    additions = {}
    for key, functions in blocks.items():
        if len(functions) != 1:
            continue
        owners = [r for r in rows if functions.intersection(r.functional_blocks)]
        fact = missing[key]
        if fact.kind == "external_analog_source":
            # Only a connector can own the external source, never the ADC.
            owners = [r for r in owners if r.role == "connector"]
        elif len(owners) > 1 and fact.kind == "physical":
            from kicraft.design.part_identity import class_key
            feature = class_key(fact.component_class)
            owners = [r for r in owners if class_key(r.family) == feature]
        if len(owners) == 1:
            additions.setdefault(owners[0].id, []).append(key)
    if not additions:
        return rows
    return [r.model_copy(update={'obligation_ids': [*r.obligation_ids, *additions[r.id]]})
            if r.id in additions else r for r in rows]


def bind_fragment(source: IntentSlot, selection: Composition, proposal: Fragment) -> Composition:
    """Merge only the open region. Re-derive all pins, orders and witnesses later."""
    if selection.complete:
        raise ValueError('no unresolved requirements')
    owned = set(selection.remaining)
    blocks = {b.name for b in proposal.blocks}
    sheets = {s.name for s in proposal.sheets}
    counts = Counter(r.id for r in proposal.requirements)
    requirements = set(counts)
    collisions = sorted(key for key, count in counts.items() if count > 1 or key in selection.protected)
    if collisions:
        raise ValueError(f'duplicate or compiler-owned requirement: {collisions}; '
                         'do not repeat a template member in requirements')
    for block in proposal.blocks:
        if invalid := set(block.obligation_ids) - owned:
            raise ValueError(f'{block.name}: proposed block claims a protected fact or unknown ID: {sorted(invalid)}')
    issues = []
    for r in proposal.requirements:
        if invalid := set(r.obligation_ids) - owned:
            issues.append(f'{r.id}: unknown or protected obligation IDs {sorted(invalid)}; open IDs: {sorted(owned)}')
        if r.sheet not in sheets:
            issues.append(f'{r.id}: unknown sheet {r.sheet!r}; sheet names: {sorted(sheets)}')
        if not r.functional_blocks or not set(r.functional_blocks) <= blocks:
            issues.append(f'{r.id}: invalid functional_blocks {r.functional_blocks}; block names: {sorted(blocks)}')
        if len(issues) >= 6:
            break
    if issues:
        raise ValueError('implementation outside the proposal scope: ' + '; '.join(issues))
    base = selection.draft
    spec = base.spec if base else FunctionalSpec(blocks=[])
    arch = base.architecture if base else ArchitectureIntent(sheets=[], requirements=[])
    if sheets.intersection(s.name for s in arch.sheets) or blocks.intersection(b.name for b in spec.blocks):
        raise ValueError('proposed sheet or function overlaps accepted ownership')
    rails = arch.power.rails
    if set(proposal.power.rails) & rails.keys():
        raise ValueError('proposed rail redefines a protected supply')
    for signal in proposal.signals:
        endpoints = [signal.from_ref, *signal.peers()]
        for endpoint in endpoints:
            owner = endpoint.partition('.')[0]
            if owner in selection.protected:
                raise ValueError(f'{signal.name}: proposal cannot bind protected internal pins of {owner}')
            if owner not in requirements:
                raise ValueError(f'{signal.name}: unknown endpoint {endpoint!r}. Use a declared requirement ID '
                                 f'or expanded array member, never protected internal pins, blocks or nets. '
                                 f'Local IDs: {sorted(requirements)}')
    if base:
        if any(c.from_block not in blocks or c.to_block not in blocks for c in proposal.connections):
            raise ValueError('proposed logical connection to a sealed function')
        if any(rail.from_ref and rail.from_ref.partition('.')[0] not in requirements
               for rail in proposal.power.rails.values()):
            raise ValueError('proposed supply claims a protected generator')
        reserved = {s.name for s in arch.signals} | set(rails)
        if reserved.intersection(s.name for s in proposal.signals):
            raise ValueError('proposed net shadows a protected signal')
        for req in proposal.requirements:
            if reserved.intersection([req.supply, *req.supply_bindings.values(), *req.reference_bindings.values(), *req.ties.values()]):
                raise ValueError('unapproved load on a protected interface')
    combined = FunctionalSpec(blocks=[*spec.blocks, *proposal.blocks],
                              connections=[*spec.connections, *proposal.connections],
                              assumptions=[*spec.assumptions, *proposal.operating_conditions],
                              obligations=source.obligations)
    topology = ArchitectureIntent(
        sheets=[*arch.sheets, *proposal.sheets],
        requirements=[*arch.requirements, *_implementation_owners(source, proposal)],
        signals=[*arch.signals, *proposal.signals],
        power=IntentPower(rails={**rails, **proposal.power.rails}),
        mcu_present=arch.mcu_present or any(r.role == 'mcu_core' for r in proposal.requirements),
        topologies=arch.topologies, standard_form_factor=arch.standard_form_factor,
        comms_protocols=list(dict.fromkeys([*arch.comms_protocols, *proposal.comms_protocols])),
        obligations=source.obligations, assumptions=[*arch.assumptions, *proposal.operating_conditions],
    )
    return replace(selection, draft=ReviewedDraft(combined, topology), remaining=())
