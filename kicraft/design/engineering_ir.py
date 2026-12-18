"""Project committed intent facts for discovery without granting build authority."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, fields, is_dataclass
from math import ceil, floor, isfinite
from typing import Literal

from pydantic import BaseModel

from .models import (
    ElectricalService,
    IntentSlot,
    RequirementEvidence,
    RequirementStrength,
    is_board_level_quantitative_obligation,
)
from .part_identity import (
    canonical_physical_features,
    class_is_not_a_part,
    non_part_obligation_row,
    off_board_source_class,
    package_descriptor_class,
    quantity_class_for,
    realizable_physical_features,
    reviewed_class_variants,
)
from .requirements import _obligation_quantity


Scalar = str | int | float | bool | None
Relation = Literal["equal", "minimum", "maximum", "greater_than", "less_than", "range", "alternatives"]


@dataclass(frozen=True, slots=True)
class Demand:
    id: str
    component_class: str
    count: int
    ids: tuple[str, ...]
    exact_count: int | None
    features: frozenset[str]


@dataclass(frozen=True, slots=True)
class Quantity:
    """An item count, whether or not it can be attributed to a physical demand."""

    id: str
    subject: str
    relation: Relation
    values: tuple[int | float, ...]
    owner_id: str | None
    strength: RequirementStrength | None = None


@dataclass(frozen=True, slots=True)
class Limit:
    id: str
    unit: str
    value: float | None
    relation: Relation
    quantity: str
    values: tuple[float, ...]
    normalized_quantity: str
    normalized_unit: str
    normalized_values: tuple[float, ...]
    board_level: bool = False
    strength: RequirementStrength | None = None


@dataclass(frozen=True, slots=True)
class Interface:
    id: str
    protocol: str


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    kind: Literal["external-analog", "off-board", "transfer-input"]
    subject: str | None = None
    minimum_v: float | None = None
    maximum_v: float | None = None
    may_drive_unpowered: bool | None = None
    source_impedance_ohm: float | None = None
    minimum_sample_rate_hz: float | None = None
    maximum_error_v: float | None = None


@dataclass(frozen=True, slots=True)
class Load:
    """The required downstream endpoint; no unstated rating or physical part."""

    id: str
    kind: Literal["external-interface", "transfer-output"]
    subject: str


@dataclass(frozen=True, slots=True)
class Transfer:
    id: str
    input_kind: str
    output_kind: str
    behavior: str


@dataclass(frozen=True, slots=True)
class Constraint:
    id: str
    kind: Literal["stated", "negative", "fabrication", "adjustability", "operating"]
    subject: str
    value: str | bool | None = None
    minimum: int | None = None
    unit: str | None = None
    strength: RequirementStrength | None = None


@dataclass(frozen=True, slots=True)
class Mechanical:
    shape: str
    corner_radius_mm: float | None
    chamfer_mm: float | None
    size_mm: float | None
    note: str | None
    standard: str | None


@dataclass(frozen=True, slots=True)
class Provenance:
    """Unchanged authority row, even when a projection is ambiguous or closed."""

    id: str
    kind: str
    fields: tuple[tuple[str, Scalar], ...]


@dataclass(frozen=True, slots=True)
class EngineeringIR:
    goal: str
    open_ids: frozenset[str]
    services: tuple[ElectricalService, ...]
    demands: tuple[Demand, ...]
    sources: tuple[Source, ...]
    loads: tuple[Load, ...]
    quantities: tuple[Quantity, ...]
    limits: tuple[Limit, ...]
    interfaces: tuple[Interface, ...]
    transfers: tuple[Transfer, ...]
    constraints: tuple[Constraint, ...]
    mechanical: Mechanical | None
    named_parts: tuple[str, ...]
    assumptions: tuple[str, ...]
    provenance: tuple[Provenance, ...]
    evidence: RequirementEvidence | None
    unresolved: tuple[str, ...]

    def context(self) -> dict:
        """Return detached JSON data with original rows, not a persistence format."""
        return _json_data(self)


def _json_data(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return {field.name: _json_data(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, tuple):
        return [_json_data(item) for item in value]
    return value


def _count(quantities: list[Quantity]) -> tuple[int, int | None, bool]:
    """Intersect required count bounds without interpreting conflicting claims as exact."""
    lower, upper, options = 1, None, None
    for quantity in quantities:
        first = quantity.values[0]
        relation = quantity.relation
        if relation in {"equal", "minimum", "range"}:
            lower = max(lower, ceil(first))
        elif relation == "greater_than":
            lower = max(lower, floor(first) + 1)
        if relation in {"equal", "maximum", "range", "less_than"}:
            high = ceil(first) - 1 if relation == "less_than" else floor(quantity.values[-1])
            upper = high if upper is None else min(upper, high)
        elif relation == "alternatives":
            integers = {int(value) for value in quantity.values if value == int(value)}
            options = integers if options is None else options & integers
    if options is not None:
        choices = {value for value in options if value >= lower and (upper is None or value <= upper)}
        if not choices:
            return lower, None, True
        lower = min(choices)
        return lower, lower if len(choices) == 1 else None, False
    return lower, lower if lower == upper else None, upper is not None and upper < lower


def engineering_ir(source: IntentSlot, open_ids: Collection[str]) -> EngineeringIR:
    """Use structured facts only; an open subset must not decide ambiguous ownership."""
    active = frozenset(open_ids)
    evidence = source.evidence
    ids = Counter(row.original_obligation_id for row in source.obligations)
    unresolved = {identifier for identifier in active if ids[identifier] != 1}
    physical: dict[str, str] = {}
    classes: list[str] = []
    quantities: list[Quantity] = []
    limits: list[Limit] = []
    sources: list[Source] = []
    loads: list[Load] = []
    interfaces: list[Interface] = []
    transfers: list[Transfer] = []
    constraints = [Constraint(f"intent.constraints.{index}", "stated", text) for index, text in enumerate(source.constraints)]
    provenance: list[Provenance] = []
    known_limits = set()
    scoped_limits = {
        ref for service in source.services for ref in (service.voltage_id, service.current_id) if ref is not None
    }
    known_protocols = set()
    exclusions = set()
    count_inputs = []

    for row in source.obligations:
        identifier = row.original_obligation_id
        data = row.model_dump(exclude={"kind", "original_obligation_id"})
        provenance.append(Provenance(identifier, row.kind, tuple(data.items())))
        unique = ids[identifier] == 1
        is_open = unique and identifier in active
        if row.kind == "physical":
            component = row.component_class
            if retyped := non_part_obligation_row({"kind": row.kind, "original_obligation_id": identifier, **data}):
                if retyped["kind"] == "negative":
                    exclusions.add(("physical_class", retyped["absent_class"]))
                    constraints.append(Constraint(identifier, "negative", retyped["absent_class"], "physical_class"))
                else:
                    constraints.append(Constraint(identifier, "fabrication", retyped["feature"]))
            elif off_board_source_class(component):
                if is_open:
                    sources.append(Source(identifier, "off-board", component))
            elif (class_is_not_a_part(component) or package_descriptor_class(component)) and not (
                realizable_physical_features(component) or reviewed_class_variants(component)
            ):
                if is_open:
                    unresolved.add(identifier)
            else:
                # Preserve duplicate class occurrences, even outside the open subset.
                classes.append(component)
                physical[component] = identifier
        elif row.kind == "quantity":
            if unique:
                values = (row.minimum,)
                known_limits.add((row.subject, "minimum", values, "items"))
                count_inputs.append((identifier, row.subject, "minimum", values, None))
        elif row.kind == "quantitative":
            subject, relation, normalized, unit = _obligation_quantity(row)
            board_level = is_board_level_quantitative_obligation(row)
            values = (row.minimum, row.maximum) if row.relation == "range" else (row.value,)
            if unique:
                known_limits.add((subject, relation, normalized, unit))
                if relation == "minimum" and identifier in scoped_limits:
                    # Canonical intent accepts a stated value as the matching
                    # minimum capability; do not project it again as an unowned limit.
                    known_limits.add((subject, "equal", normalized, unit))
                if unit == "items":
                    count_inputs.append((identifier, row.quantity, row.relation, values, None))
            if is_open or board_level:
                if not all(isfinite(value) for value in normalized):
                    unresolved.add(identifier)
                    unit, normalized = row.unit, values
                limits.append(Limit(
                    identifier, row.unit, row.value, row.relation, row.quantity, values,
                    subject, unit, normalized, board_level,
                ))
        elif row.kind == "external_interface":
            if ids[identifier] == 1:
                known_protocols.add(row.protocol)
            if is_open:
                interfaces.append(Interface(identifier, row.protocol))
                loads.append(Load(identifier, "external-interface", row.protocol))
        elif row.kind == "negative":
            exclusions.add(("physical_class", row.absent_class))
            constraints.append(Constraint(identifier, "negative", row.absent_class, "physical_class"))
        elif row.kind == "fabrication":
            constraints.append(Constraint(identifier, "fabrication", row.feature, minimum=row.minimum, unit=row.unit))
        elif is_open:
            if row.kind == "external_analog_source":
                sources.append(Source(identifier, "external-analog", minimum_v=row.minimum_v, maximum_v=row.maximum_v,
                                      may_drive_unpowered=row.may_drive_unpowered, source_impedance_ohm=row.source_impedance_ohm,
                                      minimum_sample_rate_hz=row.minimum_sample_rate_hz, maximum_error_v=row.maximum_error_v))
            elif row.kind == "conversion":
                transfers.append(Transfer(identifier, row.input_kind, row.output_kind, row.behavior))
                sources.append(Source(identifier, "transfer-input", row.input_kind))
                loads.append(Load(identifier, "transfer-output", row.output_kind))
            elif row.kind == "adjustability":
                constraints.append(Constraint(identifier, "adjustability", row.parameter, row.mechanism))
            else:
                unresolved.add(identifier)

    if evidence is not None:
        # Evidence IDs refer to tuple positions in the immutable evidence snapshot. Dots
        # deliberately keep these references outside the persisted obligation namespace.
        for index, part in enumerate(evidence.parts):
            identifier = f"evidence.parts.{index}"
            if part.kind == "unknown":
                unresolved.add(identifier)
            elif part.kind == "interface" and part.identity not in known_protocols:
                interfaces.append(Interface(identifier, part.identity))
        for index, quantity in enumerate(evidence.quantities):
            identifier = f"evidence.quantities.{index}"
            subject, relation, values, unit = quantity.subject, quantity.relation, quantity.values, quantity.unit
            if (subject, relation, values, unit) in known_limits:
                continue
            if unit == "items":
                count_inputs.append((identifier, subject, relation, values, quantity.strength))
            else:
                board_level = is_board_level_quantitative_obligation({"kind": "quantitative", "quantity": subject, "unit": unit})
                limits.append(Limit(
                    identifier, unit, values[0] if len(values) == 1 else None, relation, subject, values,
                    subject, unit, values, board_level, quantity.strength,
                ))
        for index, exclusion in enumerate(evidence.exclusions):
            if exclusion.strength != "inferred" or (exclusion.kind, exclusion.subject) not in exclusions:
                constraints.append(Constraint(f"evidence.exclusions.{index}", "negative", exclusion.subject,
                                              exclusion.kind, strength=exclusion.strength))
        for index, fact in enumerate(evidence.operating_facts):
            constraints.append(Constraint(f"evidence.operating_facts.{index}", "operating", fact.subject, fact.value,
                                          strength=fact.strength))
        unresolved.update(decision.decision_id for decision in (*evidence.unknowns, *evidence.contradictions))

    owned = defaultdict(list)
    for identifier, subject, relation, values, strength in count_inputs:
        component = quantity_class_for(subject, classes)
        candidate = physical.get(component) if component is not None else None
        owner = candidate if candidate is not None and ids[candidate] == 1 else None
        quantity = Quantity(identifier, subject, relation, values, owner, strength)
        if owner is not None and strength in {None, "required"}:
            owned[owner].append(quantity)
        if identifier in active or strength is not None:
            quantities.append(quantity)
            if owner is None or (identifier in active and owner not in active):
                unresolved.add(identifier)

    demands = []
    for row in source.obligations:
        identifier = row.original_obligation_id
        if row.kind != "physical" or identifier not in active or ids[identifier] != 1:
            continue
        component = row.component_class
        if component not in physical:
            continue
        counts = owned[identifier]
        count, exact, conflict = _count(counts)
        covered = (identifier, *(quantity.id for quantity in counts if quantity.id in active and quantity.strength is None))
        if conflict:
            unresolved.add(identifier)
            unresolved.update(quantity.id for quantity in counts)
        demands.append(Demand(identifier, component, count, covered, exact, canonical_physical_features(component)))

    services = tuple(service for service in source.services if service.owner in active)
    for service in services:
        # The open set must not turn a partially covered outlet into a generic
        # delivery. Keep the original references visible for binding/diagnosis.
        if any(ref is not None and ref not in active
               for ref in (service.voltage_id, service.current_id, service.regulator_id)):
            unresolved.add(service.owner)

    return EngineeringIR(
        goal=source.goal,
        open_ids=active,
        services=services,
        demands=tuple(demands),
        sources=tuple(sources),
        loads=tuple(loads),
        quantities=tuple(quantities),
        limits=tuple(limits),
        interfaces=tuple(interfaces),
        transfers=tuple(transfers),
        constraints=tuple(constraints),
        mechanical=Mechanical(**source.form_factor.model_dump()) if source.form_factor is not None else None,
        named_parts=tuple(source.named_parts),
        assumptions=tuple(source.assumptions),
        provenance=tuple(provenance),
        evidence=evidence,
        unresolved=tuple(sorted(unresolved)),
    )
