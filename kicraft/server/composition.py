"""Resolve typed obligations into immutable circuit fragments and an open frontier.

Builders are electrical contracts, not routes through the session. A builder may
cover a strict subset. Only a validated expansion can own parts or pins.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations, islice
import re
from types import ModuleType

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from kicraft.design import (
    reviewed_beacon, reviewed_dac, reviewed_distribution, reviewed_dualrail,
    reviewed_environment, reviewed_esp, reviewed_fanout, reviewed_highside, reviewed_ornament,
    reviewed_radio, reviewed_rs485, reviewed_servo, reviewed_usb_led,
)
from kicraft.design.architecture_intent import (
    ArchitectureIntent, IntentPower, IntentRequirement, IntentSheet, IntentSignal,
    _catalog, _reference_port_name, _resolve_port, _supply_port_name,
)
from kicraft.design.interface_graph import InterfaceLink, compile_links
from kicraft.design.lowering import registered_lowerers
from kicraft.design.models import (
    BlockConnection, FunctionalBlock, FunctionalSpec, IntentSlot, is_power_or_ground_name,
    obligation_requires_requirement_owner,
)
from kicraft.design.part_identity import (
    lowerer_witnesses_physical_class, physical_inventory_record, reviewed_part,
    reviewed_record_realizes_class,
)
from kicraft.design.recipes.registry import registered_recipes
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
    holds = [contract.FABRICATION_HOLD for family, contract in held.items() if family in families]
    if 'tca9548a-i2c-switch' in families:
        holds.append('Switched I2C: verify one-hot firmware and measure each active path before fabrication.')
    regulated = {r.ports.get('output') for r in architecture.requirements if r.role == 'regulator'}
    if any(r.role == 'connector' and r.ports.get('positive') and r.ports['positive'] in regulated
           for r in architecture.requirements):
        holds.append('Regulated delivery: qualify simultaneous load, thermal rise, startup, transients '
                     'and protection on the installed power path before fabrication.')
    return tuple(sorted(holds))


@dataclass(frozen=True)
class Composition:
    draft: ReviewedDraft | None
    remaining: tuple[str, ...]
    contracts: tuple[ModuleType, ...] = ()
    question: str | None = None
    profile: str | None = None
    protected: tuple[str, ...] = ()
    passive: str | None = None
    synthesized: bool = False

    @property
    def complete(self):
        return self.draft is not None and not self.remaining


class ProposedPart(IntentRequirement):
    """The model may name a constructor instead of copying its selector fields."""

    family: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*(@[1-9][0-9]*)?$")
    instances: int = Field(default=1, ge=1, le=256, strict=True, exclude=True,
                           description='Total identical devices, not contacts. Use the same owner ID for the bank.')


class RequirementArray(BaseModel):
    """Identical local parts with explicitly indexed identities, never inferred wiring."""
    model_config = ConfigDict(extra='forbid')
    template: ProposedPart
    start: int = Field(ge=0, le=9999)
    end: int = Field(ge=0, le=9999)


class LinkBindingError(ValueError):
    """Typed parts available for diagnostics, never a publishable circuit."""

    def __init__(self, message, requirements, power):
        super().__init__(message)
        self.requirements = requirements
        self.power = power
        self.signals = ()
        self._signal_origins = ()


class Fragment(BaseModel):
    """Additive topology; obligation labels need not repeat a uniquely derivable owner."""
    model_config = ConfigDict(extra='forbid')
    blocks: list[FunctionalBlock] = Field(
        min_length=1, max_length=64,
        description='State the local functions. An obligation named by its implementing '
                    'requirement need not be repeated on its unique functional block.',
    )
    connections: list[BlockConnection] = Field(default_factory=list, max_length=256)
    sheets: list[IntentSheet] = Field(default_factory=list, min_length=1, max_length=64,
        description='Optional complete metadata for requirement-owned sheets only. Omit for automatic sheets.')
    _requested_recipes: dict[str, str] = PrivateAttr(default_factory=dict)
    _requested_lowerers: dict[str, str] = PrivateAttr(default_factory=dict)
    requirements: list[ProposedPart] = Field(
        min_length=1, max_length=256,
        description='State each part, its contract and the exact local blocks it implements. '
                    'Name obligation owners explicitly when the contract and membership '
                    'do not identify one unique implementation.',
    )
    requirement_arrays: list[RequirementArray] = Field(default_factory=list, max_length=64)
    signals: list[IntentSignal] = Field(default_factory=list, max_length=512)
    links: list[InterfaceLink] = Field(default_factory=list, max_length=512)
    _signal_origins: list[str] = PrivateAttr(default_factory=list)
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
        requirements = []
        groups = list(self.requirement_arrays)
        for row in self.requirements:
            if row.instances == 1:
                requirements.append(row)
            else:
                groups.append(RequirementArray(template=row.model_copy(update={'instances': 1}),
                                               start=1, end=row.instances))
        for group in groups:
            if group.template.instances != 1:
                raise ValueError('nested requirement replication is not allowed')
            if group.end < group.start or len(requirements) + group.end - group.start + 1 > 256:
                raise ValueError('invalid requirement array range or more than 256 requirements')
            fields = group.template.model_dump(exclude_none=True)
            for number in range(group.start, group.end + 1):
                fields['id'] = f'{group.template.id}{number}'
                requirements.append(ProposedPart.model_validate(fields))
        if sum(1 if sig.start is None else sig.end - sig.start + 1 for sig in self.signals) > 512:
            raise ValueError('more than 512 expanded signals')
        recipes = lowerers = None
        for i, row in enumerate(requirements):
            if '@' not in row.family:
                continue
            if recipes is None:
                recipes = {r.definition.recipe: r.definition for r in registered_recipes()
                           if r.definition.maturity == "production" and r.definition.family}
                lowerers = {r.lowerer_id: r for r in registered_lowerers()}
            definition = recipes.get(row.family)
            lowerer = lowerers.get(row.family)
            if definition and lowerer and not (
                definition.family in lowerer.families and definition.exact_part
                and definition.exact_part == (lowerer.required_exact_part or lowerer.reviewed_exact_part)
            ):
                raise ValueError(f"{row.id}: ambiguous constructor ID; specify its family instead")
            if definition:
                family = definition.family
                selector = definition.exact_part
                self._requested_recipes[row.id] = row.family
            elif lowerer:
                # A lowerer may also publish more specific variants. Its own
                # stem is a valid canonical choice only when registered as such.
                family = lowerer.lowerer_id.partition('@')[0]
                if family not in lowerer.families:
                    if len({name.replace('_', '-') for name in lowerer.families}) != 1:
                        raise ValueError(f"{row.id}: select one published family from {sorted(lowerer.families)}")
                    family = min(lowerer.families, key=lambda name: ('_' in name, name))
                selector = lowerer.required_exact_part
                self._requested_lowerers[row.id] = row.family
            else:
                raise ValueError(f"{row.id}: not an active selectable constructor: {row.family}")
            if selector and row.exact_part is not None and row.exact_part != selector:
                raise ValueError(f"{row.id}: explicit exact_part conflicts with {row.family}")
            requirements[i] = row.model_copy(update={
                'family': family, 'exact_part': selector or row.exact_part,
            })
        # A sheet without any implementation owner would become an unscoped
        # BOM request. Board facts must never authorize that extra circuitry.
        functions = {block.name: block.purpose for block in self.blocks}
        owners = {}
        for part in requirements:
            owners.setdefault(part.sheet, {}).update(
                (name, functions[name]) for name in part.functional_blocks if name in functions
            )
        overrides = {sheet.name: sheet for sheet in self.sheets}
        if len(overrides) != len(self.sheets) or len(owners) > 64:
            raise ValueError('duplicate sheet declaration or more than 64 owned sheets')
        if orphan := overrides.keys() - owners.keys():
            raise ValueError(f'{sorted(orphan)}: sheet has no electrical requirement; omit board-only sheets')
        if not overrides:
            for name, purposes in owners.items():
                self.sheets.append(IntentSheet(name=name, stem=name.replace(' ', '_'), role='circuit',
                                               function='; '.join(purposes.values())))
        if len({sheet.stem for sheet in self.sheets}) != len(self.sheets):
            raise ValueError('two electrical sheets use one file stem')
        if self.links or (not self.signals and not self.connections and self.power.rails):
            if self.signals or self.connections:
                raise ValueError('links own both physical signals and functional connections; do not also author either')
            try:
                self.signals, self.connections, self._signal_origins = compile_links(
                    requirements, groups, self.links, self.power,
                )
            except ValueError as exc:
                raise LinkBindingError(str(exc), requirements, self.power) from exc
            self.links = []
        else:
            expanded = []
            for index, signal in enumerate(self.signals):
                rows = signal.expanded()
                expanded.extend(rows)
                self._signal_origins.extend([f'signals.{index}'] * len(rows))
            self.signals = expanded
        self.requirements = requirements
        self.requirement_arrays = []
        return self


    def check_selections(self, architecture):
        if not self._requested_recipes and not self._requested_lowerers:
            return
        actual = {}
        for selection in architecture.get("recipe_selections", ()):
            for owner in selection["requirement_ids"]:
                actual.setdefault(owner, set()).add(selection["recipe"])
        for owner, recipe in self._requested_recipes.items():
            if actual.get(owner) != {recipe}:
                raise ValueError(f"{owner}: requested constructor {recipe} did not resolve unchanged")
        if self._requested_lowerers:
            families = {family: r.lowerer_id for r in registered_lowerers() for family in r.families}
            resolved = {row["id"]: families.get(row["family"]) for row in architecture["requirements"]}
            for owner, lowerer in self._requested_lowerers.items():
                if owner in actual or resolved.get(owner) != lowerer:
                    raise ValueError(f"{owner}: requested lowerer {lowerer} did not resolve unchanged")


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


def _bind_port(draft, scope, port):
    """Attach a port only to a unique, already implemented physical owner.

    The normal architecture, wiring and final physical checks still have to
    accept the claim. Never guess which connector or block the author meant.
    """
    from kicraft.design.reviewed_composition import composite_port

    arch = draft.architecture
    lowerers = {family: item for item in registered_lowerers() for family in item.families}
    recipes = registered_recipes()
    owners = []
    for row in arch.requirements:
        authority = _catalog(row, recipes, lowerers)
        if not authority:
            continue
        if composite_port(arch, row, port.protocol):
            owners.append(row)
        elif authority.recipe:
            definition = authority.recipe.definition
            required = {p.name for p in definition.ports if p.required}
            if (port.protocol in definition.external_interface_protocols
                    and required and required <= {pin.net for pin in definition.pins}):
                owners.append(row)
        elif authority.lowerer and port.protocol in authority.lowerer.external_interface_protocols:
            owners.append(row)
    if len(owners) != 1 or len(owners[0].functional_blocks) != 1:
        return None
    return _attach_fact(draft, scope, port, owners[0])


def _attach_fact(draft, scope, fact, owner):
    arch = draft.architecture
    block, = owner.functional_blocks
    if sum(b.name == block for b in draft.spec.blocks) != 1:
        return None

    def attach(row):
        return row.model_copy(update={"obligation_ids": [*row.obligation_ids, fact.original_obligation_id]})

    return ReviewedDraft(
        draft.spec.model_copy(update={
            "blocks": [attach(b) if b.name == block else b for b in draft.spec.blocks],
            "obligations": scope.obligations,
        }),
        arch.model_copy(update={
            "requirements": [attach(r) if r is owner else r for r in arch.requirements],
            "obligations": scope.obligations,
        }),
    )


def _contact_dimensions(scope):
    """Separate widths from part counts only when the physical owner is unique."""
    from kicraft.design.part_identity import class_key

    physical = [o for o in scope.obligations if o.kind == 'physical']
    dimensions = []
    for fact in scope.obligations:
        if fact.kind != 'quantitative' or fact.relation != 'equal':
            continue
        unit = class_key(fact.unit)
        if unit not in {'contact', 'position', 'pin'} or not fact.value.is_integer() or fact.value <= 0:
            continue
        subject, _, suffix = class_key(fact.quantity).rpartition('-')
        matches = [o for o in physical if class_key(o.component_class) == subject]
        if suffix == unit and subject and len(matches) <= 1:
            # A construction can own additional physical interfaces (e.g.
            # a supply inlet) without a separate part demand. Bind those
            # only by an exact local owner reference, never by width alone.
            dimensions.append((fact, matches[0] if matches else subject))
    return dimensions


def _bind_dimensions(draft, scope, dimensions):
    """An exact order and a complete contact inventory must witness each width."""
    from kicraft.design.part_identity import class_key

    for fact, physical in dimensions:
        if isinstance(physical, str):
            # A role may address a user-requested interface, not incidental
            # support hardware. Resolve before checking the width: a matching
            # number of pins must never disambiguate two requested ports.
            requested = {o.original_obligation_id for o in scope.obligations if o.kind == 'physical'}
            owners = [r for r in draft.architecture.requirements
                      if class_key(r.id) == physical or (
                          class_key(r.role) == physical and not requested.isdisjoint(r.obligation_ids)
                      )]
        else:
            owners = [r for r in draft.architecture.requirements
                      if physical.original_obligation_id in r.obligation_ids]
        if len(owners) != 1 or len(owners[0].functional_blocks) != 1:
            return None
        owner, = owners
        record = reviewed_part(owner.exact_part or '')
        if not record or not record.contacts:
            return None
        if not isinstance(physical, str) and not reviewed_record_realizes_class(record, physical.component_class):
            return None
        if len(set(record.contacts)) != fact.value:
            raise ValueError(f'{fact.original_obligation_id}: {record.identity} has '
                             f'{len(set(record.contacts))} contacts, not {fact.value:g}.')
        draft = _attach_fact(draft, scope, fact, owner)
        if draft is None:
            return None
    return draft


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
        before = len(candidates)
        for build, contract, passive in builders:
            try:
                draft = build(scope)
            except ValueError as exc:
                failures.setdefault(build, str(exc))
                continue
            candidates.append(_closed_fragment(source, draft, contract, passive))
        if len(candidates) != before:
            continue
        dimensions = _contact_dimensions(scope)
        if dimensions:
            widths = {fact.original_obligation_id for fact, _ in dimensions}
            core = scope.model_copy(update={'obligations': [
                o for o in scope.obligations if o.original_obligation_id not in widths
            ]})
            for build, contract, passive in builders:
                try:
                    draft = build(core)
                except ValueError:
                    continue
                if bound := _bind_dimensions(draft, scope, dimensions):
                    candidates.append(_closed_fragment(source, bound, contract, passive))
            if len(candidates) != before:
                continue
        # Interface claims can be independent of the core constructor. Keep
        # numerical limits, topology, exact parts and exclusions in the core.
        protocols = Counter(o.protocol for o in scope.obligations if o.kind == "external_interface")
        for port in scope.obligations:
            if port.kind != "external_interface" or protocols[port.protocol] != 1:
                continue
            core = scope.model_copy(update={"obligations": [o for o in scope.obligations if o is not port]})
            for build, contract, passive in builders:
                try:
                    draft = build(core)
                except ValueError:
                    continue
                if bound := _bind_port(draft, scope, port):
                    candidates.append(_closed_fragment(source, bound, contract, passive))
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


def _project_obligation_owners(
    source: IntentSlot, proposal: Fragment, open_ids: set[str],
) -> tuple[list[FunctionalBlock], list[IntentRequirement]]:
    """Complete missing labels along declared implementation edges, never write those edges.

    Ownership nominates the circuit responsible for proving a fact. It is not
    physical or electrical proof, and does not replace any of the later gates.
    """
    from kicraft.design.part_identity import class_key

    rows = {row.id: row for row in proposal.requirements}
    block_claims: dict[str, set[str]] = {}
    requirement_claims: dict[str, list[IntentRequirement]] = {}
    for block in proposal.blocks:
        for key in block.obligation_ids:
            block_claims.setdefault(key, set()).add(block.name)
    for row in rows.values():
        for key in row.obligation_ids:
            requirement_claims.setdefault(key, []).append(row)

    @cache
    def authorities():
        return registered_recipes(), {family: lowerer for lowerer in registered_lowerers()
                                      for family in lowerer.families}

    @cache
    def catalog(owner):
        return _catalog(rows[owner], *authorities())

    @cache
    def exact_record(owner):
        exact_part = rows[owner].exact_part
        return reviewed_part(exact_part) if exact_part else None

    def realizes_class(row, component_class):
        exact = exact_record(row.id)
        if exact is not None:
            return reviewed_record_realizes_class(exact, component_class)
        if class_key(row.family) == class_key(component_class):
            return True
        authority = catalog(row.id)
        if authority is None:
            return False
        if authority.lowerer is not None:
            lowerer = authority.lowerer
            primary = lowerer.required_exact_part or lowerer.reviewed_exact_part
            return (lowerer_witnesses_physical_class(lowerer.lowerer_id, component_class)
                    or (primary is not None and not row.exact_part
                        and reviewed_record_realizes_class(reviewed_part(primary), component_class)))
        if authority.recipe is None:
            return False
        definition = authority.recipe.definition
        if definition.exact_part and (primary := reviewed_part(definition.exact_part)) is not None:
            return reviewed_record_realizes_class(primary, component_class)
        return any(reviewed_record_realizes_class(
            physical_inventory_record(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint),
            component_class,
        ) for part in definition.parts if part.assembly)

    @cache
    def signal_port(endpoint):
        owner, sep, name = endpoint.partition('.')
        if not sep or owner not in rows or (authority := catalog(owner)) is None:
            return None
        row = rows[owner]
        resolved = _resolve_port(row, authority, name)
        if resolved is None:
            return None
        key, direction = resolved
        if (direction == 'power' or _supply_port_name(key) or _reference_port_name(key)
                or key in row.supply_bindings or key in row.reference_bindings
                or (authority.lowerer and key in (
                    *authority.lowerer.supply_port_keys, *authority.lowerer.reference_port_keys,
                )) or any(port.key == key and (port.supply_rail or port.reference_domain)
                          for port in row.declared_ports)):
            return None
        return owner, key, direction

    @cache
    def signal_evidence():
        ingress = set()
        ports = {}
        for signal in proposal.signals:
            if signal.name in proposal.power.rails or is_power_or_ground_name(signal.name):
                continue
            ends = [port for endpoint in (signal.from_ref, *signal.peers())
                    if (port := signal_port(endpoint)) is not None]
            if len({owner for owner, _, _ in ends}) < 2:
                continue
            for owner, key, direction in ends:
                ports.setdefault(owner, {})[key, signal.name] = direction
            start = signal_port(signal.from_ref)
            if start and rows[start[0]].role == 'connector' and start[2] != 'output':
                onboard = {direction for owner, _, direction in ends if rows[owner].role != 'connector'}
                if 'output' not in onboard and onboard & {'input', 'bidirectional'}:
                    ingress.add(start[0])
        return ingress, ports

    def implements(row, fact, within_block):
        match fact.kind:
            case 'physical':
                return realizes_class(row, fact.component_class)
            case 'adjustability' if within_block:
                return realizes_class(row, fact.mechanism)
            case 'quantitative' if within_block:
                # A stated limit belongs to the sole implementation of its
                # claimed function. It need not already be met to be retained
                # and checked; there is no typed association to pick among peers.
                return True
            case 'external_analog_source':
                return row.role == 'connector' and row.id in signal_evidence()[0]
            case 'external_interface':
                authority = catalog(row.id)
                if authority is None:
                    return False
                if authority.lowerer:
                    return fact.protocol in authority.lowerer.external_interface_protocols
                if authority.recipe:
                    definition = authority.recipe.definition
                    if fact.protocol in definition.external_interface_protocols:
                        required = {port.name for port in definition.ports if port.required}
                        return bool(required) and required <= {pin.net for pin in definition.pins}
                return False
            case 'conversion' if within_block and row.role != 'connector':
                # Directions can select the transfer circuit within an explicitly
                # claimed function, but cannot identify the requested behavior
                # of an unlabelled block or prove that the conversion works.
                authority = catalog(row.id)
                if authority is None or authority.source == 'declared':
                    return False
                directions = signal_evidence()[1].get(row.id, {})
                return any(direction in {'input', 'bidirectional'} and any(
                    other != key and other_net != net and out in {'output', 'bidirectional'}
                    for (other, other_net), out in directions.items()
                ) for (key, net), direction in directions.items())
            case _:
                return False

    block_additions = {}
    requirement_additions = {}
    for fact in source.obligations:
        key = fact.original_obligation_id
        if key not in open_ids or not obligation_requires_requirement_owner(fact):
            continue
        functions = block_claims.get(key)
        owners = requirement_claims.get(key)
        if owners is None:
            if functions and len(functions) != 1:
                continue
            candidates = (row for row in rows.values()
                          if (not functions or functions.intersection(row.functional_blocks))
                          and implements(row, fact, bool(functions)))
            owner = next(candidates, None)
            if owner is None or next(candidates, None) is not None:
                continue
            requirement_additions.setdefault(owner.id, []).append(key)
            owners = [owner]
        if not functions:
            memberships = {name for owner in owners for name in owner.functional_blocks}
            if len(memberships) == 1:
                block_additions.setdefault(next(iter(memberships)), []).append(key)

    def with_labels(row, labels):
        return row.model_copy(update={'obligation_ids': [*row.obligation_ids, *labels]}) if labels else row

    blocks = ([with_labels(block, block_additions.get(block.name)) for block in proposal.blocks]
              if block_additions else proposal.blocks)
    requirements = ([with_labels(row, requirement_additions.get(row.id)) for row in rows.values()]
                    if requirement_additions else proposal.requirements)
    return blocks, requirements


def _rail_edges(proposal):
    """Lower a two-ended port-to-rail edge into the same explicit tie as a direct binding.

    Never relabel another net, join rails, select an endpoint, or infer that a
    signal is safe to tie. The contract compiler must still validate each tie.
    """
    rails = {"GND", *proposal.power.rails}
    live = {net for r in proposal.requirements for net in r.ties.values()}
    counts = Counter(s.name for s in proposal.signals)
    by_id = {r.id: r for r in proposal.requirements}
    ties = {}
    keep = []
    for sig in proposal.signals:
        peers = sig.peers()
        if (len(peers) != 1 or sig.rails or sig.name in live or counts[sig.name] != 1
                or (sig.from_ref in rails) == (peers[0] in rails)):
            keep.append(sig)
            continue
        rail, endpoint = (sig.from_ref, peers[0]) if sig.from_ref in rails else (peers[0], sig.from_ref)
        owner, sep, port = endpoint.partition(".")
        if (not sep or not port or owner not in by_id or '.' in port or '.' in rail
                or (sig.name in rails and sig.name != rail)):
            keep.append(sig)
            continue
        part = by_id[owner]
        if owner not in ties:
            ties[owner] = dict(part.ties)
        if port in part.reference_bindings or port in part.supply_bindings or port in ties[owner]:
            raise ValueError(f"{endpoint}: explicit rail edge duplicates an existing binding")
        ties[owner][port] = rail
    if not ties:
        return proposal
    return proposal.model_copy(update={
        "signals": keep,
        "requirements": [r.model_copy(update={"ties": ties[r.id]}) if r.id in ties else r
                         for r in proposal.requirements],
    })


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
    proposal = _rail_edges(proposal)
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
    local_blocks, local_requirements = _project_obligation_owners(source, proposal, owned)
    combined = FunctionalSpec(blocks=[*spec.blocks, *local_blocks],
                              connections=[*spec.connections, *proposal.connections],
                              assumptions=[*spec.assumptions, *proposal.operating_conditions],
                              obligations=source.obligations)
    topology = ArchitectureIntent(
        sheets=[*arch.sheets, *proposal.sheets],
        requirements=[*arch.requirements, *local_requirements],
        signals=[*arch.signals, *proposal.signals],
        power=IntentPower(rails={**rails, **proposal.power.rails}),
        mcu_present=arch.mcu_present or any(r.role == 'mcu_core' for r in proposal.requirements),
        topologies=arch.topologies, standard_form_factor=arch.standard_form_factor,
        comms_protocols=list(dict.fromkeys([*arch.comms_protocols, *proposal.comms_protocols])),
        obligations=source.obligations, assumptions=[*arch.assumptions, *proposal.operating_conditions],
    )
    return replace(selection, draft=ReviewedDraft(combined, topology), remaining=())
