"""Per-invocation stage response contracts and response normalization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kicraft.design import models
from kicraft.design.lowering import lowerer_parameter_diagnostics
from kicraft.design.part_identity import is_part_family, matches_part_identity

from .config import (
    BOM_ARRAY_LIMIT,
    BOM_GROUP_LIMIT,
    BOM_NOTE_LIMIT,
    BOM_SHEET_PART_LIMIT,
    BOM_TOTAL_PART_LIMIT,
    STAGE_COLLECTION_BOUNDS,
    CollectionBound,
)
from .question_policy import normalize_question_options


# Canonical stage -> slot model, mirroring cli_app._apply_slot's owned-field map.
SLOT_MODEL = {
    "intent": models.IntentSlot,
    "functional_spec": models.FunctionalSpec,
    "architecture": models.Architecture,
    "bom": models.BOM,
}
# wiring is not a standalone slot model: it sets bom.connections + bom.no_connect_pins.
SUPPORTED_STAGES = (*SLOT_MODEL.keys(), "wiring")
# Full design order from a brief to a synthesizable state.
DESIGN_STAGES = ("intent", "functional_spec", "architecture", "bom", "wiring")


class ConnectedPinAssignment(BaseModel):
    """Final connected state for one component pin."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    pin: str
    net: str = Field(min_length=1)


class NoConnectPinAssignment(BaseModel):
    """Final intentionally-unconnected state for one component pin."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    pin: str
    no_connect: Literal[True]


PinAssignment = Annotated[
    ConnectedPinAssignment | NoConnectPinAssignment,
    Field(union_mode="left_to_right"),
]


class WiringStageResponse(BaseModel):
    """Model-facing wiring contract: one final assignment per pin."""

    model_config = ConfigDict(extra="forbid")

    pins: list[PinAssignment] = Field(max_length=5000)

    @model_validator(mode="after")
    def _pins_unique(self):
        seen: set[tuple[str, str]] = set()
        for assignment in self.pins:
            key = (assignment.ref, assignment.pin)
            if key in seen:
                raise ValueError(f"duplicate pin assignment {assignment.ref}.{assignment.pin}")
            seen.add(key)
        return self


class _Transfer(BaseModel):
    """An operator applied to typed domains, never a part or a recipe selector."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["transfer"]
    original_obligation_id: str
    source: Literal[
        "DC power", "USB-C input power", "battery power", "logic control", "logic inputs",
        "logic signals", "digital code", "analog signal", "analog voltage", "analog current",
        "sensor signal", "audio signal", "PWM", "FPC/FFC contacts", "header pins",
    ]
    operator: Literal[
        "transceive", "transceive with galvanic isolation", "unity gain buffering",
        "analog to digital conversion", "digital to analog conversion",
        "R-2R ladder with op-amp unity gain buffer", "constant current regulation",
        "DC-DC conversion", "isolated DC-DC conversion", "step down", "step up",
        "high side switching", "low side switching", "logic-controlled P-channel MOSFET high-side switching",
        "split power with independent per-port current limiting", "passive one-to-one connection",
        "passive low-pass filtering", "high-pass filtering", "amplification",
        "level shifting", "rectification", "pulse width modulation", "galvanic isolation",
    ]
    sink: Literal[
        "DC power", "positive and negative rails", "switched load power", "LED drive current",
        "USB-A power", "analog voltage", "analog current", "analog signal", "audio signal",
        "logic signals", "digital code", "RS-485 differential signals", "PWM", "header pins",
        "FPC/FFC contacts",
    ]


class _SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["source"]
    original_obligation_id: str
    ref: str


def _intent_operands(schema, operands):
    """Extend the provider grammar only. Durable consumers share the same typed IR."""
    from kicraft.design.lowering import registered_lowerers
    from kicraft.design.recipes import registered_recipes

    from kicraft.design import reviewed_dac, reviewed_servo

    protocols = {reviewed_dac.ANALOG_OUTPUT_PROTOCOL, *reviewed_servo.PWM_PROTOCOLS}
    protocols.update(protocol for lowerer in registered_lowerers() for protocol in lowerer.external_interface_protocols)
    protocols.update(protocol for registered in registered_recipes()
                     if registered.definition.maturity == "production"
                     for protocol in registered.definition.external_interface_protocols)
    port = schema["$defs"]["ExternalInterfaceObligation"]["properties"]["protocol"]
    port["description"] += (
        " Direct interface contracts: " + ", ".join(sorted(protocols))
        + ". Use the exact key only for that electrical function. Retain unlisted protocols as stated."
    )
    items = schema["properties"]["obligations"]["items"]
    for variant in (_Transfer, _SourceRef):
        definition = variant.model_json_schema()
        if variant is _SourceRef:
            if not operands:
                continue
            definition["properties"]["ref"]["enum"] = list(operands)
        fields = definition["properties"]
        kind = fields["kind"]["const"]
        fields["original_obligation_id"] = schema["$defs"]["PhysicalObligation"]["properties"][
            "original_obligation_id"
        ].copy()
        schema["$defs"][variant.__name__] = definition
        ref = f"#/$defs/{variant.__name__}"
        items["oneOf"].insert(0, {"$ref": ref})
        items["discriminator"]["mapping"][kind] = ref


def _project_operands(rows, operands, *, services=()):
    from collections import Counter

    # A source reference is a compiler-owned measurement, not a model
    # selection. Give it its own identity when a different row uses the
    # same label. Never coalesce facts or retarget a physical service.
    labels = Counter(row['original_obligation_id'] for row in rows if isinstance(row, dict)
                     and isinstance(row.get('original_obligation_id'), str))
    scoped_ids = {
        value
        for service in services
        if isinstance(service, dict) and any(service.get(field) is not None
                                             for field in ("voltage_id", "current_id", "regulator_id"))
        for field in ("owner", "voltage_id", "current_id", "regulator_id")
        if isinstance(value := service.get(field), str)
    }
    claimed = set()
    for row in rows:
        if isinstance(row, dict) and row.get("kind") == "source":
            selection = _SourceRef.model_validate(row)
            if selection.ref not in operands or selection.ref in claimed:
                raise ValueError(f"Unknown or repeated brief operand: {selection.ref}")
            claimed.add(selection.ref)
            fact = operands[selection.ref]["row"]
            name = selection.original_obligation_id
            if labels[name] > 1 and fact['kind'] == 'quantitative':
                if name in scoped_ids:
                    raise ValueError(f"Scoped service obligation ID must be unique: {name}")
                name = f'operand_{selection.ref}'
                while name in labels or name in scoped_ids:
                    name = f'{name}_'
                labels[name] = 1
            yield {**fact, "original_obligation_id": name}
        elif isinstance(row, dict) and row.get("kind") == "transfer":
            term = _Transfer.model_validate(row)
            yield dict(kind="conversion", original_obligation_id=term.original_obligation_id,
                       input_kind=term.source, output_kind=term.sink, behavior=term.operator)
        else:
            yield row


class IntentStageResponse(models.IntentSlot):
    model_config = ConfigDict(extra="forbid")

    project_stem: str = Field(pattern=r"^[A-Z0-9_]{1,32}$")


class Question(models.Question):
    """Provider classification hints; never answers or durable decision IDs."""

    topics: list[Literal[
        "supply", "usb-role", "logic", "span", "load", "output-current", "load-voltage",
        "cutoff", "filter-loading", "mapping", "cell", "emitter-duty", "servo-supply-voltage",
        "field-supply-source", "sensor-input-signal", "sensor-integration", "swd-pinout",
        "direction-control", "other",
    ]] = Field(default_factory=list, max_length=5, description=(
        "All operating choices asked about. Use other for any unlisted topic, "
        "external fact, safety qualification, contradiction or required substitution."
    ))


class StageQuestionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def _normalize_ordinary_question_options(self):
        for question in self.questions:
            if not question.text.strip():
                raise ValueError("a question needs non-blank text")
            if any(
                value is not None
                for value in (question.decision_id, question.answer, question.default_applied)
            ):
                raise ValueError("a provider cannot issue or answer a durable decision")
        self.questions = [
            question
            if question.reconcile_target == "bom"
            else question.model_copy(
                update={"options": normalize_question_options(question.options)}
            )
            for question in self.questions
        ]
        return self


class BomComponentGroup(BaseModel):
    """One component type expanded into deterministic references."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,71}$")
    reference_prefix: str = Field(pattern=r"^[A-Z]+$")
    quantity: int = Field(ge=1, le=BOM_SHEET_PART_LIMIT)
    value: str
    symbol: str = Field(pattern=r"^[A-Za-z0-9_.+-]+:[A-Za-z0-9_.+-]+$")
    footprint: str = Field(pattern=r"^[A-Za-z0-9_.+-]+:[A-Za-z0-9_.,+-]+$")
    sheet: str
    assembly: bool = True
    mpn: str | None = None
    datasheet: str | None = None
    sourcing_note: str | None = None
    accessories: tuple[models.BOMAccessory, ...] = ()
    side: Literal["front", "back"] | None = None


def _requirement_owns_protected_group(group: BomComponentGroup, requirements) -> bool:
    """Match an implementing component to its typed requirement, not just its label.

    BOM groups are model-facing and therefore cannot carry provenance.  Canonical
    :class:`~kicraft.design.models.BomPart` rows can: when a deterministic lowerer
    made such a row, re-derive that lowerer's artifact before treating its ownership
    stamp as evidence.  This makes a stamped FPC owner visible without allowing a
    model-authored ``recipe_id`` or ``resolution_id`` to waive physical identity.
    """

    def value(row, field: str):
        if isinstance(row, dict):
            return row.get(field)
        return getattr(row, field, None)

    def token(raw: object) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(raw).lower())

    def words(raw: object) -> set[str]:
        aliases = {
            "header": "connector",
            "receptacle": "connector",
            "socket": "connector",
            "terminal": "connector",
            "jumper": "switch",
        }
        return {
            aliases.get(word, word)
            for word in re.split(r"[^a-z0-9]+", str(raw).lower())
            if len(word) >= 2
        }

    def has_verified_lowerer_provenance(requirement) -> bool:
        if value(group, "resolution_source") != "lowerer":
            return False
        if value(group, "lowering_requirement_id") != value(requirement, "id"):
            return False
        lowerer_id = value(group, "resolution_id")
        if not lowerer_id:
            return False
        try:
            from kicraft.design.lowering import lower_requirement
            from kicraft.design.models import CircuitRequirement

            artifact = lower_requirement(CircuitRequirement.model_validate(requirement))
        except (TypeError, ValueError):
            return False
        if artifact is None or artifact.lowerer_id != lowerer_id:
            return False
        prefix = re.match(r"[A-Z]+", str(value(group, "ref") or ""))
        index = value(group, "lowering_index")
        if prefix is None or not isinstance(index, int):
            return False
        return any(
            candidate.reference_prefix == prefix.group()
            and value(group, "lowering_role") == candidate.role
            and 0 <= index < candidate.quantity
            and candidate.value == value(group, "value")
            and candidate.symbol == value(group, "symbol")
            and candidate.footprint == value(group, "footprint")
            and candidate.mpn == value(group, "mpn")
            and candidate.accessories == tuple(value(group, "accessories") or ())
            for candidate in artifact.groups
        )

    def has_verified_recipe_provenance(requirement) -> bool:
        if value(group, "resolution_source") != "recipe":
            return False
        recipe_id = value(group, "recipe_id")
        if not recipe_id or value(group, "resolution_id") != recipe_id:
            return False
        try:
            from kicraft.design.recipes.registry import get_recipe

            definition = get_recipe(str(recipe_id))
        except (KeyError, ValueError):
            return False
        role = value(group, "recipe_role")
        ref = str(value(group, "ref") or "")
        prefix = re.match(r"[A-Z]+", ref)
        if (
            not role
            or prefix is None
            or not any(
                candidate.role == role
                and candidate.reference_prefix == prefix.group()
                and candidate.value == value(group, "value")
                and candidate.symbol == value(group, "symbol")
                and candidate.footprint == value(group, "footprint")
                and candidate.mpn == value(group, "mpn")
                for candidate in definition.parts
            )
        ):
            return False
        exact_part = value(requirement, "exact_part")
        if exact_part:
            return bool(
                definition.exact_part
                and matches_part_identity(str(exact_part), definition.exact_part)
            )
        family = str(value(requirement, "family") or "")
        return bool(
            definition.family
            and family
            and (
                matches_part_identity(family, definition.exact_part or "")
                or token(family) == token(definition.family)
            )
        )

    from kicraft.design.recipes import registered_recipes

    physical_identity = group.mpn or group.value
    component_tokens = {token(physical_identity)} - {""}
    component_families = [
        words(registered.definition.family) - {"fixed", "minimal"}
        for registered in registered_recipes()
        if token(registered.definition.exact_part) in component_tokens
    ]
    for requirement in requirements or ():
        if has_verified_lowerer_provenance(requirement) or has_verified_recipe_provenance(
            requirement
        ):
            return True
        exact_part = value(requirement, "exact_part")
        if exact_part:
            if matches_part_identity(str(exact_part), physical_identity):
                return True
            # A matching group label or broad family cannot waive an explicit
            # physical identity, especially when the BOM declares another MPN.
            continue
        family_identity = str(value(requirement, "family") or "")
        if matches_part_identity(family_identity, physical_identity):
            return True
        if is_part_family(family_identity):
            # A typed product family needs verified concrete hardware. Neither
            # the family token itself nor a matching group label is a device.
            continue
        family_words = words(value(requirement, "family")) - {"fixed", "minimal", "selectable"}
        if family_words and any(
            family_words == family or family_words <= family for family in component_families
        ):
            return True
    return False


class BomArrayGroup(BaseModel):
    """Placement pattern covering every member of one component group."""

    model_config = ConfigDict(extra="forbid")

    group_id: str
    pattern: Literal["grid", "ring"] = "grid"
    rows: int | None = Field(default=None, gt=0)
    cols: int | None = Field(default=None, gt=0)
    pitch_mm: float | None = Field(default=None, gt=0)
    serpentine: bool = True
    radius_mm: float | None = Field(default=None, gt=0)
    start_angle_deg: float = 0.0


class BomStageResponse(BaseModel):
    """Model-facing BOM contract: exactly one group-first representation."""

    model_config = ConfigDict(extra="forbid")

    groups: list[BomComponentGroup] = Field(default_factory=list, max_length=BOM_GROUP_LIMIT)
    arrays: list[BomArrayGroup] = Field(default_factory=list, max_length=BOM_ARRAY_LIMIT)
    assumptions: list[str] = Field(default_factory=list, max_length=BOM_NOTE_LIMIT)
    substitutions: list[models.Substitution] = Field(
        default_factory=list,
        max_length=BOM_NOTE_LIMIT,
    )

    @model_validator(mode="after")
    def _ids_unique(self):
        ids = [group.id for group in self.groups]
        if len(ids) != len(set(ids)):
            raise ValueError("BOM group ids must be unique")
        array_groups = [array.group_id for array in self.arrays]
        if len(array_groups) != len(set(array_groups)):
            raise ValueError("a BOM group may appear in at most one array")
        unknown = set(array_groups) - set(ids)
        if unknown:
            raise ValueError(f"BOM arrays reference unknown groups: {sorted(unknown)}")
        return self


def _recipe_parts_with_identity(expansions, get_recipe) -> list[models.BomPart]:
    """Every recipe's parts, each carrying the curated identity the design named.

    §9.33 requires each ``Requirement.exact_part`` to appear in the BOM's own text or in
    its substitution/assumption ledger. A recipe's identity is not always the orderable
    part it ships (``HUB75-SN74HCT245`` ships ``SN74HCT245PWR-JSM``) and nothing was
    substituted — the recipe *is* the part — so the pairing is recorded on the part that
    carries the identity. Without it a BOM whose sheets are all recipe- or
    lowerer-covered has no provider call in which to write that ledger, and the gate
    fails a board that is in fact exactly what the architecture named.
    """
    parts: list[models.BomPart] = []
    for expansion in expansions:
        own = list(expansion.parts)
        parts.extend(own)
        try:
            definition = get_recipe(expansion.selection.recipe)
        except (KeyError, ValueError):
            continue
        identity = definition.exact_part
        if not identity or not own:
            continue
        if any(
            identity.lower() in f"{part.value} {part.mpn or ''} {part.sourcing_note or ''}".lower()
            for part in own
        ):
            continue
        tail = identity.lower().rsplit("-", 1)[-1]
        index = next(
            (
                position
                for position, part in enumerate(own)
                if tail and tail in f"{part.value} {part.mpn or ''}".lower()
            ),
            0,
        )
        carrier = own[index]
        parts[len(parts) - len(own) + index] = carrier.model_copy(
            update={
                "sourcing_note": (
                    f"curated recipe {expansion.selection.recipe} ships "
                    f"{carrier.value or carrier.mpn} for identity {identity}"
                )
            }
        )
    return parts


def _expand_bom_groups(
    payload: dict, prompt_state: dict | None = None
) -> tuple[
    BomStageResponse,
    list[models.BomPart],
    list[models.ArraySpec],
    dict[str, list[str]],
    list,
]:
    """Validate and deterministically allocate recipe and model-authored BOM groups."""
    response = BomStageResponse.model_validate(payload)
    total = sum(group.quantity for group in response.groups)
    if total > BOM_TOTAL_PART_LIMIT:
        raise ValueError(f"BOM has {total} parts; maximum is {BOM_TOTAL_PART_LIMIT}")

    from kicraft.design.recipes import (
        complete_unused_published_ports,
        expand_selections,
        protected_identity_matches,
    )
    from kicraft.design.recipes.registry import get_recipe, next_reference_numbers

    architecture = (prompt_state or {}).get("architecture") or {}
    trusted_lowering_groups = set((prompt_state or {}).get("_trusted_lowering_group_ids") or ())
    independent_lowering_groups = set(
        (prompt_state or {}).get("_independent_lowering_group_ids") or ()
    )
    # A recipe publishes every pin its part has, including ports this design never
    # bound (an STM32's PA11/PA12 when no USB data is wanted). Those pins are
    # unused, not signals that connect to nothing: complete them as no-connects
    # here, where the whole design's net namespace is known, so §9.15 still
    # refuses a genuinely orphaned authored signal.
    expansions = complete_unused_published_ports(
        expand_selections(architecture.get("recipe_selections") or []),
        architecture,
    )
    recipe_parts = _recipe_parts_with_identity(expansions, get_recipe)
    if not response.groups and not recipe_parts:
        raise ValueError("BOM must contain at least one component group or circuit-recipe part")
    recipe_identities = {
        (part.sheet, part.symbol.lower(), part.value.lower()) for part in recipe_parts
    }
    requirements = architecture.get("requirements") or []
    for group in response.groups:
        protected = protected_identity_matches(
            group.id,
            group.symbol,
            group.value,
            group.mpn,
        )
        if (
            protected
            and group.id not in trusted_lowering_groups
            and not _requirement_owns_protected_group(group, requirements)
        ):
            raise ValueError(
                "model_authored_protected_identity: "
                f"BOM group {group.id!r} contains {list(protected)!r}"
            )
        if (group.id not in independent_lowering_groups
                and (group.sheet, group.symbol.lower(), group.value.lower()) in recipe_identities):
            raise ValueError(f"BOM group {group.id!r} duplicates a locked circuit-recipe role")

    per_sheet: dict[str, int] = {}
    next_number = next_reference_numbers(recipe_parts)
    refs_by_group: dict[str, list[str]] = {}
    parts: list[models.BomPart] = list(recipe_parts)
    for group in response.groups:
        per_sheet[group.sheet] = per_sheet.get(group.sheet, 0) + group.quantity
        start = next_number.get(group.reference_prefix, 1)
        refs = [
            f"{group.reference_prefix}{number}" for number in range(start, start + group.quantity)
        ]
        next_number[group.reference_prefix] = start + group.quantity
        refs_by_group[group.id] = refs
        shared = group.model_dump(exclude={"id", "reference_prefix", "quantity"}, exclude_none=True)
        parts.extend(models.BomPart.model_validate({"ref": ref, **shared}) for ref in refs)

    oversized = {sheet: count for sheet, count in per_sheet.items() if count > BOM_SHEET_PART_LIMIT}
    if oversized:
        raise ValueError(f"BOM exceeds {BOM_SHEET_PART_LIMIT} parts on a sheet: {oversized}")
    arrays = [
        models.ArraySpec.model_validate(
            {
                "refs": refs_by_group[array.group_id],
                **array.model_dump(exclude={"group_id"}, exclude_none=True),
            }
        )
        for array in response.arrays
    ]
    return response, parts, arrays, refs_by_group, expansions


def _normalize_bom_stage_response(
    payload: dict, prompt_state: dict | None = None
) -> tuple[dict, int]:
    """Expand recipe parts first, then model component groups."""
    response, parts, arrays, _refs_by_group, expansions = _expand_bom_groups(payload, prompt_state)
    recipe_part_count = sum(len(expansion.parts) for expansion in expansions)
    canonical = models.BOM(
        parts=parts,
        arrays=arrays,
        assumptions=response.assumptions,
        substitutions=response.substitutions,
        connections=[
            connection for expansion in expansions for connection in expansion.connections
        ],
        no_connect_pins=[pin for expansion in expansions for pin in expansion.no_connect_pins],
        edge_interfaces=[
            interface for expansion in expansions for interface in expansion.edge_interfaces
        ],
        recipe_ownership=[expansion.ownership for expansion in expansions],
    )
    model_part_count = sum(group.quantity for group in response.groups)
    return canonical.model_dump(exclude_none=True), model_part_count + recipe_part_count


def _normalize_wiring_stage_response(payload: dict, prompt_state: dict) -> dict:
    """Merge project-owned assignments with immutable recipe wiring."""
    response = WiringStageResponse.model_validate(payload)
    bom = prompt_state.get("bom")
    if not isinstance(bom, dict):
        raise ValueError("wiring response requires a committed BOM")
    from kicraft.design.recipes import locked_no_connect_pins, locked_pin_assignments

    locked = locked_pin_assignments(bom)
    locked_no_connects = locked_no_connect_pins(bom)
    ref_sheets = {
        str(part.get("ref")): str(part.get("sheet"))
        for part in bom.get("parts") or []
        if isinstance(part, dict) and part.get("ref") and part.get("sheet")
    }
    grouped: dict[tuple[str, str], list[models.PinEndpoint]] = {}
    no_connect_pins: list[models.PinEndpoint] = [
        models.PinEndpoint(ref=ref, pin=pin) for ref, pin in sorted(locked_no_connects)
    ]
    for assignment in response.pins:
        if assignment.ref not in ref_sheets:
            raise ValueError(f"wiring references unknown component {assignment.ref!r}")
        if (assignment.ref, assignment.pin) in locked or (
            assignment.ref,
            assignment.pin,
        ) in locked_no_connects:
            raise ValueError(
                f"wiring attempted to overwrite recipe-owned pin {assignment.ref}.{assignment.pin}"
            )
        endpoint = models.PinEndpoint(ref=assignment.ref, pin=assignment.pin)
        if isinstance(assignment, NoConnectPinAssignment):
            no_connect_pins.append(endpoint)
            continue
        key = (ref_sheets[assignment.ref], assignment.net)
        grouped.setdefault(key, []).append(endpoint)
    for (ref, pin), net in locked.items():
        key = (ref_sheets[ref], net)
        grouped.setdefault(key, []).append(models.PinEndpoint(ref=ref, pin=pin))
    connections = [
        models.NetConnection(sheet=sheet, net_name=net, endpoints=endpoints)
        for (sheet, net), endpoints in grouped.items()
    ]
    return {
        "connections": [connection.model_dump() for connection in connections],
        "no_connect_pins": [endpoint.model_dump() for endpoint in no_connect_pins],
    }


def _is_free_form_object(schema: object) -> bool:
    """A map-typed object (``dict[str, X]``): keys are data, not a fixed shape."""
    return (
        isinstance(schema, dict)
        and schema.get("type") == "object"
        and "properties" not in schema
        and isinstance(schema.get("additionalProperties"), dict)
    )


def _strict_provider_schema(node):
    """Deep-copy a Pydantic JSON schema into OpenAI's strict structured-output form.

    OpenAI (and any endpoint that enforces ``strict: true``) demands that every
    fixed-shape object close itself with ``additionalProperties: false`` and list
    *every* property in ``required``. Pydantic omits fields that carry defaults,
    so the raw ``model_json_schema()`` is rejected verbatim (live 2026-09-12:
    HTTP 400 ``invalid_json_schema`` on the first luna intent call). Free-form
    maps stay open here so the prompt/property guard retain their real keys.
    They cannot be represented by OpenAI strict output; the architecture client
    uses JSON-object transport for that shape and keeps local schema validation.

    Root-level ``anyOf``/``oneOf``/``allOf`` are forbidden by OpenAI; the
    interactive contracts already express the slot/questions alternation as one
    object (see ``_response_schema``), so this only has to complete ``required``.

    ``oneOf`` is forbidden *anywhere* in a strict schema, and Pydantic emits it
    for every discriminated union (the typed ``RequirementObligation`` union is
    the one that reaches the intent/functional_spec/architecture slots). Its
    branches are disjoint by their literal ``kind`` discriminator, so the
    provider envelope rewrites ``oneOf`` to ``anyOf`` -- otherwise OpenAI 400s
    ``invalid_json_schema`` before the model ever runs.

    Only the provider envelope is transformed; ``StageResponseContract.schema``
    (prompt text, in-stream guard allowlist, tests) keeps the canonical schema.
    """
    if isinstance(node, list):
        return [_strict_provider_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict = {}
    for key, value in node.items():
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {
                name: _strict_provider_schema(subschema) for name, subschema in value.items()
            }
        elif key in ("items", "additionalProperties", "not", "contains"):
            out[key] = _strict_provider_schema(value)
        elif key in ("anyOf", "oneOf") and isinstance(value, list):
            # OpenAI strict structured outputs accept `anyOf` and reject `oneOf`.
            # Merge rather than overwrite so a node carrying both keys keeps every
            # branch (Pydantic never emits both; this only guards the merge).
            out.setdefault("anyOf", []).extend(_strict_provider_schema(item) for item in value)
        elif key in ("allOf", "prefixItems") and isinstance(value, list):
            out[key] = [_strict_provider_schema(item) for item in value]
        else:
            out[key] = value
    properties = out.get("properties")
    if isinstance(properties, dict):
        out["additionalProperties"] = False
        required = set(out.get("required") or [])
        for name, subschema in properties.items():
            if _is_free_form_object(subschema):
                required.discard(name)
            else:
                required.add(name)
        out["required"] = sorted(required)
    return out


def _json_response_format(name: str, schema: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": _strict_provider_schema(schema)},
    }


def _slot_response_schema(stage: str) -> dict:
    if stage == "intent":
        schema = IntentStageResponse.model_json_schema()
        schema["properties"].pop("evidence", None)
        # Evidence and its nested types are compiler records, not provider fields.
        definitions = schema.pop("$defs", {})
        pending = [schema]
        reachable = {}
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                ref = item.get("$ref", "").removeprefix("#/$defs/")
                if ref in definitions and ref not in reachable:
                    reachable[ref] = definitions[ref]
                    pending.append(definitions[ref])
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        if reachable:
            schema["$defs"] = reachable
        return schema
    if stage == "bom":
        return BomStageResponse.model_json_schema()
    if stage == "wiring":
        return WiringStageResponse.model_json_schema()
    if stage == "architecture":
        # The architecture stage asks for intent; the canonical shape (net names,
        # port bindings, endpoints, connector exposure) is derived from it
        # (`kicraft.design.architecture_intent`), never hand-written by the model.
        from kicraft.design.architecture_intent import ArchitectureIntent

        schema = ArchitectureIntent.model_json_schema()
        properties = schema["properties"]
        properties["requirements"]["minItems"] = 1
        if "requirements" not in schema.setdefault("required", []):
            schema["required"].append("requirements")
        requirement = schema["$defs"]["IntentRequirement"]
        requirement["properties"]["functional_blocks"]["minItems"] = 1
        if "functional_blocks" not in requirement.setdefault("required", []):
            requirement["required"].append("functional_blocks")
        return schema
    return SLOT_MODEL[stage].model_json_schema()


def _response_schema(stage: str) -> dict:
    """One object holding the slot plus an optional (possibly empty) ``questions``.

    OpenAI strict structured outputs reject ``anyOf``/``oneOf``/``allOf`` at the
    schema root and require every typed property in ``required``, so the
    interactive response is expressed as a single object: the slot fields plus
    ``questions``. An empty array is a complete slot; in intent a non-empty
    array parks the typed interpretation without committing it. Local decoding
    also accepts legacy questions-only replies.
    """
    slot_schema = dict(_slot_response_schema(stage))
    question = dict(StageQuestionResponse.model_json_schema())
    definitions = {
        **(slot_schema.pop("$defs", {}) or {}),
        **(question.pop("$defs", {}) or {}),
    }
    question_properties = definitions["Question"]["properties"]
    question_properties.pop("decision_id", None)
    if stage == "intent":
        question_properties.pop("answer", None)
        question_properties.pop("default_applied", None)
    else:
        question_properties.pop("topics", None)
    properties = dict(slot_schema.get("properties") or {})
    questions = dict((question.get("properties") or {}).get("questions") or {})
    questions["minItems"] = 0
    properties["questions"] = questions
    required = [*slot_schema.get("required", [])]
    if "questions" not in required:
        required.append("questions")
    schema = {**slot_schema, "type": "object", "properties": properties, "required": required}
    if definitions:
        schema["$defs"] = definitions
    return schema


@dataclass(frozen=True)
class StageResponseContract:
    stage: str
    schema: dict
    contract_name: str
    allow_questions: bool = True

    @property
    def response_format(self) -> dict:
        """The provider envelope, derived from the *current* ``schema``.

        A property (not a stored copy) so callers that tighten the schema after
        construction -- work units apply invocation-local collection bounds --
        send the same limits they enforce.
        """
        return _json_response_format(self.contract_name, self.schema)


def _architecture_sheet_names(prompt_state: dict) -> tuple[str, ...]:
    architecture = prompt_state.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("BOM response contract requires architecture object")
    sheets = architecture.get("sheets")
    if not isinstance(sheets, list) or not sheets:
        raise ValueError("BOM response contract requires nonempty architecture.sheets")
    names: list[str] = []
    for sheet in sheets:
        if not isinstance(sheet, dict):
            raise ValueError("architecture.sheets entries must be objects")
        name = sheet.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("architecture sheet names must be nonempty strings")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("architecture sheet names must be unique")
    return tuple(names)


def apply_collection_bounds(schema: dict, bounds: tuple[CollectionBound, ...]) -> None:
    """Constrain provider arrays without relaxing existing model or unit limits."""
    for variant in schema.get("anyOf") or [schema]:
        properties = variant.get("properties") or {}
        for bound in bounds:
            collection = properties.get(bound.field)
            if isinstance(collection, dict) and collection.get("type") == "array":
                collection["maxItems"] = min(collection.get("maxItems", bound.total), bound.total)


def build_stage_response_contract(
    stage: str,
    prompt_state: dict,
    *,
    bom_sheet: str | None = None,
    allow_questions: bool = True,
    wiring_refs: tuple[str, ...] | None = None,
) -> StageResponseContract:
    schema = _response_schema(stage) if allow_questions else _slot_response_schema(stage)
    if stage == "intent":
        _intent_operands(schema, prompt_state.get("_source_operands", {}))
    apply_collection_bounds(schema, STAGE_COLLECTION_BOUNDS.get(stage, ()))
    if stage in {"functional_spec", "architecture"}:
        # The immutable obligation rows are written once, by the stage that owns them, and the
        # compiler restores them here. The provider must not ask the model to copy a row it does
        # not own: it names owners by `original_obligation_id`, constrained to the committed ids
        # so an invented id cannot even be emitted.
        source_slots = ("intent",) if stage == "functional_spec" else ("intent", "functional_spec")
        source_ids = sorted(
            {
                str(row["original_obligation_id"])
                for slot in source_slots
                for row in (prompt_state.get(slot) or {}).get("obligations") or []
            }
        )
        for variant in schema.get("anyOf") or [schema]:
            properties = variant.get("properties") or {}
            properties.pop("obligations", None)
            variant["required"] = [
                name for name in variant.get("required") or [] if name != "obligations"
            ]
        if source_ids:
            container = "IntentRequirement" if stage == "architecture" else "FunctionalBlock"
            ids_schema = schema["$defs"][container]["properties"]["obligation_ids"]
            ids_schema["items"] = {"type": "string", "enum": source_ids}
    if stage == "architecture":
        functional_spec = prompt_state.get("functional_spec")
        if isinstance(functional_spec, dict):
            spec = models.FunctionalSpec.model_validate(functional_spec)
            names = [block.name for block in spec.blocks]
            if not names:
                raise ValueError("architecture response contract requires functional block names")
            ownership = schema["$defs"]["IntentRequirement"]["properties"]["functional_blocks"]
            ownership["items"]["enum"] = names
    if stage == "bom":
        architecture_names = _architecture_sheet_names(prompt_state)
        if bom_sheet is not None and bom_sheet not in architecture_names:
            raise ValueError(f"unknown BOM work-unit sheet {bom_sheet!r}")
        names = [bom_sheet] if bom_sheet is not None else list(architecture_names)
        definitions = schema.get("$defs")
        if not isinstance(definitions, dict):
            raise ValueError("BOM response schema is missing $defs")
        definition = definitions.get("BomComponentGroup")
        properties = definition.get("properties") if isinstance(definition, dict) else None
        sheet = properties.get("sheet") if isinstance(properties, dict) else None
        if not isinstance(sheet, dict):
            raise ValueError("BOM response schema is missing BomComponentGroup.sheet")
        sheet["enum"] = names
        architecture = prompt_state.get("architecture") or {}
        selections = [
            selection
            for selection in architecture.get("recipe_selections") or []
            if isinstance(selection, dict)
        ]
        recipe_sheets = {
            str(selected_sheet)
            for selection in selections
            for selected_sheet in (selection.get("sheets") or {}).values()
        }
        resolved_requirement_ids = {
            str(requirement_id)
            for selection in selections
            if bom_sheet is None or bom_sheet in (selection.get("sheets") or {}).values()
            for requirement_id in selection.get("requirement_ids") or []
        }
        unresolved_requirement_ids = {
            str(requirement_id)
            for requirement_id in architecture.get("unresolved_requirement_ids") or []
        }
        sheet_has_unresolved_requirement = any(
            isinstance(requirement, dict)
            and requirement.get("sheet") == bom_sheet
            and (
                str(requirement.get("id")) not in resolved_requirement_ids
                or str(requirement.get("id")) in unresolved_requirement_ids
            )
            for requirement in architecture.get("requirements") or []
        )
        require_groups = bom_sheet is not None and (
            bom_sheet not in recipe_sheets or sheet_has_unresolved_requirement
        )
        if require_groups:
            variants = schema.get("anyOf") or [schema]
            for variant in variants:
                variant_properties = (
                    variant.get("properties") if isinstance(variant, dict) else None
                )
                groups = (
                    variant_properties.get("groups")
                    if isinstance(variant_properties, dict)
                    else None
                )
                if not isinstance(groups, dict):
                    continue
                groups["minItems"] = 1
                required = list(variant.get("required") or [])
                if "groups" not in required:
                    required.append("groups")
                variant["required"] = required
    elif stage == "wiring" and wiring_refs is not None:
        definitions = schema.get("$defs")
        if not isinstance(definitions, dict):
            raise ValueError("wiring response schema is missing $defs")
        for name in ("ConnectedPinAssignment", "NoConnectPinAssignment"):
            definition = definitions.get(name)
            properties = definition.get("properties") if isinstance(definition, dict) else None
            ref = properties.get("ref") if isinstance(properties, dict) else None
            if not isinstance(ref, dict):
                raise ValueError(f"wiring response schema is missing {name}.ref")
            ref["enum"] = list(wiring_refs)
    version = 3 if stage in {"bom", "wiring"} else (2 if stage in {"architecture", "intent"} else 1)
    contract_name = f"kicraft_{stage}_response_v{version}"
    if not allow_questions:
        contract_name += "_noninteractive"
    return StageResponseContract(
        stage=stage,
        schema=schema,
        contract_name=contract_name,
        allow_questions=allow_questions,
    )


def schema_json(contract: StageResponseContract) -> str:
    return json.dumps(contract.schema)


class StageSchemaError(ValueError):
    def __init__(self, message: str, *, diagnostic: dict | None = None):
        self.diagnostic = diagnostic
        super().__init__(message)


def _normalize_non_part_obligation_rows(rows) -> list:
    """Retype only semantically proven non-part demands into the kind they really state.

    A demanded class that states a board fact -- an outline or shape, a mechanical hole, the
    board's own copper, its edge plating -- becomes a `fabrication` row, and a class that states
    the absence of a class becomes a `negative` row. Every genuine part class is passed through
    untouched.
    """
    from kicraft.design.part_identity import non_part_obligation_row

    normalized = []
    for row in rows or []:
        retyped = non_part_obligation_row(row)
        normalized.append(retyped if retyped is not None else row)
    return normalized


def normalize_non_part_obligations(payload: dict) -> dict:
    """Normalize non-part demands in source and requirement rows before ownership checks."""
    normalized = dict(payload)
    if "obligations" in normalized:
        normalized["obligations"] = _normalize_non_part_obligation_rows(
            normalized["obligations"]
        )
    requirements = normalized.get("requirements")
    if isinstance(requirements, list):
        normalized["requirements"] = [
            {
                **requirement,
                "obligations": _normalize_non_part_obligation_rows(
                    requirement.get("obligations")
                ),
            }
            if isinstance(requirement, dict) and "obligations" in requirement
            else requirement
            for requirement in requirements
        ]
    return normalized


def _canonical_obligations(rows) -> list[dict]:
    """Validate obligation rows and normalise them for comparison."""
    from pydantic import TypeAdapter

    adapter = TypeAdapter(list[models.RequirementObligation])
    return [
        row.model_dump(mode="json", exclude_none=True)
        for row in adapter.validate_python(_normalize_non_part_obligation_rows(rows))
    ]


def source_obligation_rows(prompt_state: dict, *, slots: tuple[str, ...]) -> list[dict]:
    """The typed obligations the named committed stages carry, in declaration order.

    Raises when two committed stages disagree about one obligation: that is a defect in the
    owning stage, not something a later stage can repair.
    """
    rows: list[dict] = []
    by_key: dict[tuple[str, str], dict] = {}
    for slot in slots:
        for row in _canonical_obligations((prompt_state.get(slot) or {}).get("obligations")):
            key = (row["kind"], row["original_obligation_id"])
            if key in by_key:
                if by_key[key] != row:
                    raise StageSchemaError(
                        f"source obligation {key!r} disagrees between committed stages",
                        diagnostic={
                            "code": "conflicting_source_obligation",
                            "message": "Committed source obligations disagree; repair the owning stage.",
                            "evidence": [by_key[key], row],
                        },
                    )
                continue
            by_key[key] = row
            rows.append(row)
    return rows


def restore_source_obligations(
    payload: dict, prompt_state: dict, *, stage: str = "architecture", replace: bool = False
) -> dict:
    """Write the stage's typed `obligations` from the committed intent/spec set.

    That list is the design's typed obligation set; a draft's job is to say *where* each row is
    implemented (by `original_obligation_id`), so the verbatim copy is the compiler's to write.
    What the draft has to get right — every committed row attached to the owner that implements
    it — is checked by `validate_obligation_retention` below.

    ``replace`` makes that ownership literal for a provider draft: the committed set *is* the
    list, including when it is empty. Without it a draft that invents top-level rows while the
    committed set is empty keeps them, and the architecture validator then refuses the draft for
    an obligation no requirement can own — a design-contract refusal the driver classified as
    `invalid_schema` (unusable provider output) instead of a repairable design defect (measured
    live: `listed_at_top_level_only=[('physical', 'mounting-holes')]` and `[('physical',
    'motor-connector')]`, non-part or unresolvable classes the draft should never have written).
    """
    slots = ("intent",) if stage == "functional_spec" else ("intent", "functional_spec")
    try:
        rows = source_obligation_rows(prompt_state, slots=slots)
    except ValueError:
        return payload  # an unreadable source row is reported by validate_obligation_retention
    if not rows:
        return {**payload, "obligations": []} if replace else payload
    return {**payload, "obligations": rows}


def _lowerer_physical_presence(requirement: dict, component_class: str) -> bool | None:
    """Proven presence/absence in a compiled circuit; unknown is never proven absence."""
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.part_identity import canonical_physical_features, physical_inventory_record

    wanted = canonical_physical_features(component_class)
    if not wanted:
        return None
    try:
        canonical_fields = models.CircuitRequirement.model_fields
        artifact = lower_requirement({
            key: value for key, value in requirement.items() if key in canonical_fields
        })
    except (TypeError, ValueError):
        return None
    if artifact is None:
        return None
    unknown = False
    for group in artifact.groups:
        record = physical_inventory_record(
            mpn=group.mpn, symbol=group.symbol, footprint=group.footprint
        )
        if record is None:
            unknown = True
        elif wanted & record.physical_features:
            return True
    return None if unknown else False


def _requirement_proves_physical_obligation(requirement: dict, component_class: str) -> bool:
    """Whether reviewed compiler evidence proves this requirement realizes one class."""
    from kicraft.design.part_identity import (
        canonical_physical_features,
        physical_inventory_record,
        reviewed_part,
    )
    from kicraft.design.recipes import registered_recipes

    wanted = canonical_physical_features(component_class)
    if not wanted:
        return False

    def realizes(*, mpn=None, symbol=None, footprint=None) -> bool:
        record = physical_inventory_record(mpn=mpn, symbol=symbol, footprint=footprint)
        return record is not None and bool(wanted & record.physical_features)

    exact_part = str(requirement.get("exact_part") or "").strip()
    exact_record = reviewed_part(exact_part) if exact_part else None
    if exact_record is not None:
        # A reviewed device's incidental support hardware is not a separately
        # requested physical interface (for example SWD is not an I2C header).
        # Explicit composition ownership is checked on its expanded circuit;
        # automatic ownership must identify the requested physical device itself.
        return bool(wanted & exact_record.physical_features)

    family = str(requirement.get("family") or "")
    for registered in registered_recipes():
        definition = registered.definition
        if definition.family != family or (
            exact_part
            and definition.exact_part
            and definition.exact_part.casefold() != exact_part.casefold()
        ):
            continue
        primary = reviewed_part(definition.exact_part) if definition.exact_part else None
        if primary is not None:
            if wanted & primary.physical_features:
                return True
            continue
        if any(
            realizes(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint)
            for part in definition.parts
        ):
            return True

    return _lowerer_physical_presence(requirement, component_class) is True


def physical_obligation_candidate_requirement_ids(payload: dict, row: dict) -> list[str]:
    """Sorted requirements whose reviewed recipe/lowerer evidence realizes one physical row."""
    component_class = str(row.get("component_class") or "")
    if row.get("kind") != "physical" or not component_class:
        return []
    return sorted(
        str(requirement.get("id"))
        for requirement in payload.get("requirements") or []
        if isinstance(requirement, dict)
        and _requirement_proves_physical_obligation(requirement, component_class)
    )


def attach_uniquely_provable_physical_obligations(
    payload: dict, prompt_state: dict, *, intent_shaped: bool = True
) -> dict:
    """Assign a unique reviewed physical owner, removing contradictory authored claims.

    The provider names owners by `obligation_ids`; a canonical payload already carries resolved
    `obligations` rows. Each shape is rewritten in its own vocabulary.
    Multiple possible owners stay ambiguous unless the draft already names a proven owner.
    In that case only claims disproven by a complete reviewed lowerer circuit are removed;
    unknown/model-owned circuits and the original board-wide quantities are unchanged.
    """
    try:
        source_rows = source_obligation_rows(prompt_state, slots=("intent", "functional_spec"))
    except (StageSchemaError, ValueError):
        return payload
    normalized = dict(payload)
    requirements = list(normalized.get("requirements") or [])
    functional_spec = prompt_state.get("functional_spec") or {}
    blocks = (functional_spec.get("blocks") or []) if isinstance(functional_spec, dict) else []
    derived_notes: list[str] = []
    for row in source_rows:
        if row["kind"] != "physical":
            continue
        identifier = str(row["original_obligation_id"])
        candidate_ids = physical_obligation_candidate_requirement_ids(normalized, row)
        # A reviewed part can satisfy several broad physical classes (a jumper
        # header is also a pin header), but that alone does not make it the
        # interface named by a different committed functional block. The
        # source spec, not the draft's own claims, names which blocks own this
        # obligation. An unproved generic carrier in that block must remain for
        # later construction/physical validation rather than being displaced by
        # a currently provable, unrelated part.
        owner_blocks = {
            str(block.get("name"))
            for block in blocks
            if isinstance(block, dict)
            and identifier in (block.get("obligation_ids") or [])
            and block.get("name")
        }
        if owner_blocks:
            candidate_ids = [
                candidate for candidate in candidate_ids
                if any(
                    isinstance(requirement, dict)
                    and requirement.get("id") == candidate
                    and owner_blocks.intersection(requirement.get("functional_blocks") or [])
                    for requirement in requirements
                )
            ]
        if not candidate_ids:
            continue
        unique_owner = len(candidate_ids) == 1
        claimed_ids = {
            requirement.get("id")
            for requirement in requirements
            if isinstance(requirement, dict)
            and (
                identifier in (requirement.get("obligation_ids") or [])
                if intent_shaped
                else any(
                    isinstance(item, dict)
                    and str(item.get("original_obligation_id")) == identifier
                    for item in requirement.get("obligations") or []
                )
            )
        }
        if not unique_owner and not claimed_ids.intersection(candidate_ids):
            continue
        changed = False
        for index, requirement in enumerate(requirements):
            if not isinstance(requirement, dict):
                continue
            requirement_id = requirement.get("id")
            if not unique_owner:
                if requirement_id not in claimed_ids or requirement_id in candidate_ids:
                    continue
                if _lowerer_physical_presence(requirement, row["component_class"]) is not False:
                    continue
            owns = unique_owner and requirement_id == candidate_ids[0]
            if intent_shaped:
                prior = [str(name) for name in requirement.get("obligation_ids") or []]
                retained = [name for name in prior if name != identifier]
                if owns:
                    retained.append(identifier)
                if retained != prior:
                    requirements[index] = {**requirement, "obligation_ids": retained}
                    changed = True
            else:
                prior = [item for item in requirement.get("obligations") or []]
                retained = [
                    item for item in prior
                    if not (
                        isinstance(item, dict)
                        and str(item.get("original_obligation_id")) == identifier
                    )
                ]
                if owns:
                    retained.append(row)
                if retained != prior:
                    requirements[index] = {**requirement, "obligations": retained}
                    changed = True
        if changed:
            if unique_owner:
                derived_notes.append(
                    f"{candidate_ids[0]}: physical obligation {identifier!r} "
                    "assigned to its unique reviewed physical owner (derived)"
                )
            else:
                derived_notes.append(
                    f"Physical obligation {identifier!r}: removed compiler-proven non-owner "
                    "claims; existing reviewed owners and board-wide quantities retained (derived)"
                )
    if not derived_notes:
        return normalized
    normalized["requirements"] = requirements
    normalized["assumptions"] = [*(normalized.get("assumptions") or []), *derived_notes]
    return normalized


def _unowned_owner_requiring_rows(payload: dict, prompt_state: dict) -> list[dict]:
    """Committed rows that require an owner and that no requirement names."""
    expected = {
        (row["kind"], row["original_obligation_id"]): row
        for row in source_obligation_rows(prompt_state, slots=("intent", "functional_spec"))
    }
    if not expected:
        return []
    claimed: set[str] = set()
    for requirement in payload.get("requirements") or []:
        if not isinstance(requirement, dict):
            continue
        claimed.update(str(name) for name in requirement.get("obligation_ids") or [])
        claimed.update(
            str(row.get("original_obligation_id"))
            for row in requirement.get("obligations") or []
            if isinstance(row, dict) and row.get("original_obligation_id")
        )
    return [
        row
        for row in expected.values()
        if row["original_obligation_id"] not in claimed
        and models.obligation_requires_requirement_owner(row)
    ]


def _ownership_refusal(
    exc: Exception, payload: dict, prompt_state: dict
) -> StageSchemaError | None:
    """Turn a validator's ownership refusal into the repairable contract diagnostic.

    The same defect is already reported by `validate_obligation_retention` when the payload is
    inspected there, but a row that survives into the derived model surfaces as a pydantic
    ``ValidationError`` instead, which the driver classifies as ``invalid_schema`` -- unusable
    provider output -- and answers with a generic re-emit rather than the targeted
    attach-this-obligation-to-that-requirement repair (measured live on two briefs that failed
    every campaign this way).
    """
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return None
    if not any(
        "obligations must be owned by a requirement" in str(row.get("msg") or "")
        for row in exc.errors()
    ):
        return None
    unowned = _unowned_owner_requiring_rows(payload, prompt_state)
    if not unowned:
        return None
    return StageSchemaError(
        "source obligations must be owned by a requirement",
        diagnostic={
            "code": "source_obligation_not_retained",
            "severity": "repair_required",
            "message": (
                "Name each committed obligation on the requirement that implements it through "
                "that requirement's `obligation_ids` (`original_obligation_id` values). The rows "
                "themselves are written by the compiler from the committed intent and functional "
                "spec, so never emit a row of your own."
            ),
            "evidence": unowned,
            "candidate_requirement_ids": {
                row[
                    "original_obligation_id"
                ]: physical_obligation_candidate_requirement_ids(payload, row)
                for row in unowned
                if row["kind"] == "physical"
            },
        },
    )


def _obligation_row_at(payload: object, loc) -> dict | None:
    """The draft row a validator's location names, when it sits in an obligation list.

    A discriminated-union row reports its tag as the location's last part (``obligations.13
    .quantitative``), so the walk stops at the first part the current node does not carry and
    answers with the row it already reached -- and only when it passed through an ``obligations``
    list, so a refusal of a slot field can never be read as one of a row.
    """
    node = payload
    row: dict | None = None
    in_obligations = False
    for part in loc or ():
        if isinstance(node, dict):
            if part not in node:
                return row if in_obligations else None
            node = node[part]
            in_obligations = in_obligations or part == "obligations"
        elif isinstance(node, list):
            if not isinstance(part, int) or not 0 <= part < len(node):
                return row if in_obligations else None
            node = node[part]
            row = node if in_obligations and isinstance(node, dict) else None
        else:
            return None
    return row


def _quantitative_shape_repair(row: dict) -> str:
    """The restatement one wrongly shaped ``quantitative`` row owes, and its home.

    A row that states no number at all is not a measurement: it is a set (an address set, a name
    or mode list, a strap table) the brief stated, and the slot's home for a stated interface or
    enumeration fact is `constraints`. A row that states a number in the wrong fields needs that
    number kept and the extra fields dropped.
    """
    identifier = str(row.get("original_obligation_id") or "<row>")
    stated = ", ".join(
        f"`{field}` {json.dumps(row[field])}"
        for field in ("value", "minimum", "maximum", "unit")
        if row.get(field) is not None
    )
    if all(row.get(field) is None for field in ("value", "minimum", "maximum")):
        repair = (
            "No number is stated, so this is not a measurement: keep the brief's own wording in "
            "`constraints` (the slot's home for a stated interface or enumeration fact) and "
            "delete the row. Never invent a value for a demand the brief does not measure."
        )
    else:
        repair = (
            "Keep the number the brief states in the field its `relation` publishes: `value` "
            "alone for `equal`, `minimum` or `maximum`, and ordered `minimum` and `maximum` "
            "alone for `range`."
        )
    return (
        f"`quantitative` obligation {identifier!r} ({row.get('quantity')!r}) states `relation` "
        f"{row.get('relation')!r} with {stated or 'no field'}: a `quantitative` row is ONE "
        f"numeric limit. {repair}"
    )


def _fabrication_shape_repair(row: dict) -> str:
    """The restatement a ``fabrication`` row owes when its `unit` states no `minimum`."""
    identifier = str(row.get("original_obligation_id") or "<row>")
    return (
        f"`fabrication` obligation {identifier!r} ({row.get('feature')!r}) states `unit` "
        f"{json.dumps(row.get('unit'))} and no `minimum`, so it states no limit: state the "
        "`minimum` the brief gives in that unit, or drop the `unit` -- the feature alone still "
        "demands the board carry it."
    )


#: Cross-field refusals of ONE obligation row that are a defect in the *design data* a draft
#: stated, not unusable provider output: the row's own content is in the wrong shape for the
#: `kind` it chose, so only its writer can restate it. Keyed by the wording each validator
#: publishes, with the row kind that wording belongs to and the restatement the row owes. A
#: refusal whose wording is absent here is left exactly as it was: a missing field, a bad
#: pattern, an unknown key, a wrong type and a bare list where a row belongs all still classify
#: as `invalid_schema`.
_OBLIGATION_SHAPE_REPAIRS = {
    "scalar quantitative obligation needs value only": ("quantitative", _quantitative_shape_repair),
    "range quantitative obligation needs ordered minimum and maximum": (
        "quantitative",
        _quantitative_shape_repair,
    ),
    "fabrication obligation unit needs a minimum": ("fabrication", _fabrication_shape_repair),
}


def _obligation_shape_refusal(exc: Exception, payload: dict) -> StageSchemaError | None:
    """Turn the obligation contract's refusal of a draft's design data into a repair request.

    Same defect class as `_ownership_refusal`: the draft is schema-shaped, but a row states design
    data its `kind` cannot carry, and the pydantic ``ValidationError`` would reach the driver as
    ``invalid_schema`` -- unusable provider output -- answered with a generic re-emit instead of
    the restatement only the writer can make. Measured live on the held-out brief
    `stm32-four-adc-usb`: the model stated the brief's four I2C addresses (0x48, 0x49, 0x4A, 0x4B)
    as a `quantitative` row with no numeric value, and all three trials of every campaign died at
    stage 1 with "1 validation error for IntentStageResponse\nobligations.13.quantitative\nValue
    error, scalar quantitative obligation needs value only". An address set is not a scalar
    measurement, so the row is refused -- repairably, and with the four addresses in the evidence
    so the correction the driver asks for cannot drop them. A refusal that names no such row is
    returned as ``None`` and stays a schema error.
    """
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return None
    findings: list[tuple[str, dict, str]] = []
    for error in exc.errors():
        # A `model_validator` failure is reported as "Value error, <raised message>", so the
        # published wording is matched inside the reported one (the `_ownership_refusal` shape).
        message = str(error.get("msg") or "")
        matched = next(
            (
                (kind, repair)
                for wording, (kind, repair) in _OBLIGATION_SHAPE_REPAIRS.items()
                if wording in message
            ),
            None,
        )
        if matched is None:
            continue
        kind, repair = matched
        loc = error.get("loc") or ()
        row = _obligation_row_at(payload, loc)
        if not isinstance(row, dict) or str(row.get("kind") or "") != kind:
            continue
        findings.append((".".join(str(part) for part in loc), row, repair(row)))
    if not findings:
        return None
    return StageSchemaError(
        "an obligation row states design data its kind cannot carry",
        diagnostic={
            "code": "invalid_obligation_shape",
            "severity": "repair_required",
            "message": " ".join(repair for _, _, repair in findings),
            "evidence": [
                f"{path}: {json.dumps(row, separators=(',', ':'), sort_keys=True)}"
                for path, row, _repair in findings
            ],
        },
    )


def validate_obligation_retention(stage: str, payload: dict, prompt_state: dict) -> None:
    """Reject a candidate whose ownership of the committed obligations cannot be honored.

    The rows themselves are compiler-written: `functional_spec` carries the committed intent set
    verbatim, and `architecture` writes its top-level list from the committed intent + spec. What
    a draft owns is *which* requirement or block claims each obligation, named by
    ``original_obligation_id``; the compiler resolves those ids to the committed rows.
    """
    if stage not in {"functional_spec", "architecture"}:
        return
    source_slots = ("intent",) if stage == "functional_spec" else ("intent", "functional_spec")
    expected = {
        (row["kind"], row["original_obligation_id"]): row
        for row in source_obligation_rows(prompt_state, slots=source_slots)
    }
    if not expected:
        return
    known_ids = {row["original_obligation_id"] for row in expected.values()}
    if stage == "functional_spec":
        owners = [
            block for block in payload.get("blocks") or [] if isinstance(block, dict)
        ]
    else:
        owners = [
            requirement
            for requirement in payload.get("requirements") or []
            if isinstance(requirement, dict)
        ]

    def _claimed_ids(owner: dict) -> set[str]:
        """Owner ids from either shape: the provider names `obligation_ids`, and the canonical
        slot the compiler writes carries the resolved rows themselves."""
        ids = {str(name) for name in owner.get("obligation_ids") or []}
        ids.update(
            str(row["original_obligation_id"])
            for row in owner.get("obligations") or []
            if isinstance(row, dict) and row.get("original_obligation_id")
        )
        return ids

    claimed = {identifier for owner in owners for identifier in _claimed_ids(owner)}
    unknown = sorted(claimed - known_ids)
    if unknown:
        raise StageSchemaError(
            "an obligation owner names an origin id no committed stage carries",
            diagnostic={
                "code": "unknown_source_obligation",
                "message": (
                    "`obligation_ids` must be the committed `original_obligation_id` values. The "
                    "row itself is written by the compiler, so name the id and never a copy of "
                    "the row."
                ),
                "evidence": unknown,
            },
        )
    if stage != "architecture":
        return
    # Only board-wide facts may remain ownerless. Quantitative rows qualify only when their
    # subject and unit prove they are board-outline geometry; electrical and part limits stay
    # on their realizing requirement.
    unowned = _unowned_owner_requiring_rows(payload, prompt_state)
    if unowned:
        raise StageSchemaError(
            "source obligations must be owned by a requirement",
            diagnostic={
                "code": "source_obligation_not_retained",
                "message": (
                    "Name each committed obligation on the requirement that implements it through "
                    "that requirement's `obligation_ids` (`original_obligation_id` values); the "
                    "architecture's top-level `obligations` list and the requirement rows are "
                    "written from the committed intent and functional spec by the compiler. "
                    "Several requirements may name the same id when the design implements one "
                    "obligation in more than one place. A `quantity`, `fabrication`, or `negative` "
                    "board-wide fact may stay at the top level. A `quantitative` row may do so only "
                    "when it explicitly measures a board/PCB outline in a geometric unit or names "
                    "the board's own build stack-up in `layers`/`plies`; electrical and part limits "
                    "need their realizing requirement."
                ),
                "evidence": unowned,
                "candidate_requirement_ids": {
                    row["original_obligation_id"]: physical_obligation_candidate_requirement_ids(
                        payload, row
                    )
                    for row in unowned
                    if row["kind"] == "physical"
                },
            },
        )


def _sheet_owns_usb_c_connector(sheet: dict) -> bool:
    """Distinguish a receptacle from sheets merely carrying its signals."""
    name = str(sheet.get("name") or "")
    function = str(sheet.get("function") or "")
    if re.search(r"\b(?:header|gpio|expansion)\b", name, re.I) or re.search(
        r"\b(?:mcu|microcontroller)\b|\b(?:pd|power delivery)\b.*\btrigger\b",
        function,
        re.I,
    ):
        return False
    usb = r"\b(?:usb[\s-]*c|type[\s-]*c)\b"
    return bool(
        re.search(usb, name, re.I)
        or re.search(usb + r"\s+(?:receptacle|connector|port)\b", function, re.I)
    )


def _validate_power_requirement_contracts(architecture: dict, prompt_state: dict) -> None:
    from kicraft.design.stage_semantics import architecture_power_requirement_diagnostics

    diagnostics = architecture_power_requirement_diagnostics(prompt_state, architecture)
    if diagnostics:
        message = " ".join(diagnostic.message for diagnostic in diagnostics)
        raise StageSchemaError(
            message,
            diagnostic={
                "code": "unrealizable_power_requirement",
                "message": message,
                "evidence": [
                    diagnostic.model_dump(exclude_none=True) for diagnostic in diagnostics
                ],
            },
        )


def _validate_converter_ratings(architecture: dict, prompt_state: dict) -> None:
    from kicraft.design.stage_semantics import architecture_converter_rating_diagnostics

    findings = architecture_converter_rating_diagnostics(architecture, prompt_state.get("intent"))
    if not findings:
        return
    first = findings[0]
    diagnostic = first.model_dump(exclude_none=True)
    if len(findings) > 1:
        diagnostic["findings"] = [row.model_dump(exclude_none=True) for row in findings]
    raise StageSchemaError(f"{first.code}: {first.message}", diagnostic=diagnostic)


def _validate_conversion_output_contracts(architecture: dict, prompt_state: dict) -> None:
    """Keep a recipe's resolved output from replacing a committed conversion target."""
    from kicraft.design.stage_semantics import architecture_conversion_output_diagnostics

    diagnostics = architecture_conversion_output_diagnostics(prompt_state, architecture)
    if not diagnostics:
        return
    message = " ".join(diagnostic.message for diagnostic in diagnostics)
    diagnostic = (
        diagnostics[0].model_dump(exclude_none=True)
        if len(diagnostics) == 1
        else {
            "code": "multiple_conversion_output_contracts",
            "message": message,
            "evidence": [
                row.model_dump(exclude_none=True) for row in diagnostics
            ],
        }
    )
    raise StageSchemaError(message, diagnostic=diagnostic)


def _validate_lowerer_parameter_contracts(architecture: models.Architecture) -> None:
    diagnostics = [
        diagnostic
        for requirement in architecture.requirements
        for diagnostic in lowerer_parameter_diagnostics(requirement)
    ]
    if not diagnostics:
        return
    evidence = []
    for diagnostic in diagnostics:
        value = "<missing>" if diagnostic.missing else repr(diagnostic.value)
        evidence.append(
            f"requirement {diagnostic.requirement_id!r} on sheet {diagnostic.sheet!r} "
            f"({diagnostic.family}, {diagnostic.lowerer_id}): "
            f"parameters.{diagnostic.parameter}={value}; "
            + (
                diagnostic.constraint
                if diagnostic.constraint
                else f"choices={list(diagnostic.choices)!r}"
            )
        )
    message = (
        "Invalid deterministic lowerer parameter contract. Supply explicit supported values "
        "before BOM; do not infer missing hardware policy or substitute pull direction for "
        "internal/external implementation. " + "; ".join(evidence)
    )
    raise StageSchemaError(
        message,
        diagnostic={
            "code": "invalid_lowerer_parameters",
            "message": message,
            "evidence": [diagnostic.model_dump(mode="json") for diagnostic in diagnostics],
        },
    )


def _apply_authoritative_standard_form_factor(payload: dict, prompt_state: dict) -> dict:
    """Map the original user-owned standard into the architecture response."""

    from kicraft.design.architecture_intent import apply_authoritative_standard_form_factor

    try:
        return apply_authoritative_standard_form_factor(payload, prompt_state.get("intent"))
    except ValueError as exc:
        candidate = payload.get("standard_form_factor")
        intent = prompt_state.get("intent")
        form_factor = intent.get("form_factor") if isinstance(intent, dict) else None
        standard = form_factor.get("standard") if isinstance(form_factor, dict) else None
        raise StageSchemaError(
            str(exc),
            diagnostic={
                "code": "contradictory_standard_form_factor",
                "message": str(exc),
                "evidence": [f"intent={standard}", f"architecture={candidate}"],
            },
        ) from exc


def _intent_shaped(payload: dict) -> bool:
    """An intent-shaped architecture answer: it declares signals and no canonical net list."""
    return "signals" in payload and "inter_sheet_nets" not in payload


def _aggregate_intent_diagnostic(exc, converter_findings=()) -> dict:
    """One durable row for a refusal that names several contract findings.

    A single finding is its own row. Two or more are wrapped, and the wrapper must still be a
    `StageDiagnostic`: an aggregate that named no severity and left the rows in ``evidence`` as
    bare dicts made *every* state saved after an architecture refusal with two or more defects
    fail ``ConversationState.model_validate`` (live runs KC-HPD3YF and KC-P4E2PH, 119 states in
    the corpus) -- so ``stage_driver replay`` could not open the runs it exists to iterate on.
    The wrapper keeps the findings as typed `findings` rows and repeats their headline text in
    ``evidence``, which is the shape every reader already accepts.
    """
    by_owner = {row.requirement_id: row for row in converter_findings}
    rows = [
        (by_owner.get(row.requirement_id, row)
         if row.code == "lowerer_supply_implementation_unreviewed" else row
         ).model_dump(exclude_none=True)
        for row in exc.diagnostics
    ]
    if len(rows) == 1:
        return rows[0]
    return {
        "code": "multiple_intent_contracts",
        "severity": "repair_required",
        "message": str(exc),
        "evidence": [f"{row.code}: {row.message}" for row in exc.diagnostics],
        "findings": rows,
    }


def _derive_intent_payload(
    payload: dict, functional_spec: object | None = None, intent: object | None = None,
) -> dict:
    """Intent slot -> canonical slot; every refusal is carried as one diagnostic.

    ``functional_spec`` is the committed spec slot, when there is one. A board
    feature the spec names as its own block (the prototyping pad field) has no
    architecture counterpart to claim it, so the derivation needs the spec to
    give the derived requirement that block's exact name; with no spec, or with
    no matching block, the derived requirement owns none.
    """
    from kicraft.design.architecture_intent import (
        ArchitectureIntentError,
        complete_architecture_payload,
        derive_architecture,
    )
    from kicraft.design.stage_semantics import complete_usb_socket_rail

    try:
        return derive_architecture(
            complete_architecture_payload(
                complete_usb_socket_rail(payload), intent=intent, functional_spec=functional_spec,
            ), functional_spec
        ).model_dump(exclude_none=True)
    except ArchitectureIntentError as exc:
        # A declared implementation can be refused before canonical rail checks.
        # For those same owners, surface any independently proven rating fault
        # and its qualified repair instead of the less specific lowerer refusal.
        unreviewed_supplies = {
            row.requirement_id for row in exc.diagnostics
            if row.code == "lowerer_supply_implementation_unreviewed"
        }
        converter_findings = ()
        if unreviewed_supplies:
            from kicraft.design.stage_semantics import architecture_converter_rating_diagnostics

            converter_findings = architecture_converter_rating_diagnostics({
                **payload,
                "requirements": [
                    row for row in payload.get("requirements", ())
                    if row.get("id") in unreviewed_supplies
                ],
            }, intent)
        diagnostic = _aggregate_intent_diagnostic(exc, converter_findings)
        message = f"{diagnostic['code']}: {diagnostic['message']}" if converter_findings else str(exc)
        raise StageSchemaError(message, diagnostic=diagnostic) from exc


def _schema_error_detail(exc: Exception) -> str:
    """Name the fix when a schema error is an unknown slot field.

    The provider schema is generated from the slot models, so an ``extra_forbidden`` error is a key
    the draft invented; the repair is to delete it, which the pydantic loc/message does not say.
    """
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        unknown = sorted(
            {
                ".".join(str(part) for part in row.get("loc") or ()) or "<root>"
                for row in exc.errors()
                if row.get("type") == "extra_forbidden"
            }
        )
        if unknown:
            return (
                f"{exc} — unknown slot field(s): {', '.join(unknown)}. The slot accepts only the "
                "fields the published schema lists: remove each unknown key (nested keys are named "
                "by their path) and re-emit."
            )
    return str(exc)


def _validate_constructed_architecture(
    architecture: dict, prompt_state: dict, *, project_root: str, constructed=None,
) -> models.BOM | None:
    """Return the validated composition, or None for a model-owned remainder."""
    _validate_converter_ratings(architecture, prompt_state)
    from pathlib import Path
    from kicraft.design.cli_app import (
        _symbol_footprint_pin_mismatches,
        _unresolved_footprints,
        _unresolved_symbols,
    )
    from kicraft.design.synthesis.validation import (
        CheckResult,
        check_bom_parts_reference_architecture_sheets,
        check_bom_size,
        check_capacitor_polarity_consistency,
        check_composed_wiring,
        check_sheets_have_parts,
    )
    from kicraft.design.usb_identity import USBContractError
    from .stage_work_units import (
        WorkUnitValidationError,
        probe_architecture_construction,
        unit_defect_diagnostic,
    )

    root = Path(project_root)
    try:
        if constructed is None:
            constructed = probe_architecture_construction({
                **prompt_state, "architecture": architecture,
            }, project_root=root)
    except USBContractError as exc:
        raise StageSchemaError(
            str(exc), diagnostic=exc.diagnostic.model_dump(exclude_none=True),
        ) from exc
    except WorkUnitValidationError as exc:
        raise StageSchemaError(
            str(exc), diagnostic=unit_defect_diagnostic(exc, str(exc)),
        ) from exc
    except ValueError as exc:
        raise StageSchemaError(str(exc), diagnostic={
            "code": "constructed_plan_invalid",
            "severity": "repair_required",
            "message": str(exc),
        }) from exc
    if constructed is None:
        return  # A genuine model-owned remainder is not a resolved composition.
    bom = models.BOM.model_validate(constructed)
    arch = models.Architecture.model_validate(architecture)
    checks = [
        check_bom_size(bom),
        check_capacitor_polarity_consistency(bom),
        check_sheets_have_parts(arch, bom),
        check_bom_parts_reference_architecture_sheets(arch, bom),
        *check_composed_wiring(arch, bom),
    ]
    for gate, offenders in (
        ("footprint_inventory", _unresolved_footprints(bom, root)),
        ("symbol_inventory", _unresolved_symbols(bom, root)),
        ("9.27", _symbol_footprint_pin_mismatches(bom, root)),
    ):
        checks.append(CheckResult(
            name=gate, ok=not offenders, message="constructed component inventory",
            offenders=offenders,
        ))
    failures = [check for check in checks if not check.ok]
    if not failures:
        return bom
    owners_by_ref: dict[str, set[str]] = {}
    for ownership in bom.recipe_ownership:
        for ref in ownership.refs:
            owners_by_ref.setdefault(ref, set()).update(ownership.requirement_ids)
    for part in bom.parts:
        if part.lowering_requirement_id:
            owners_by_ref.setdefault(part.ref, set()).add(part.lowering_requirement_id)
    findings = []
    for check in failures:
        if check.diagnostic is not None:
            findings.append(check.diagnostic.model_dump(exclude_none=True))
            continue
        affected = {
            owner
            for offender in check.offenders
            for ref in re.findall(r"\b[A-Z]+[0-9]+[A-Z0-9_-]*\b", offender)
            for owner in owners_by_ref.get(ref, ())
        }
        affected.update(
            requirement.id
            for requirement in arch.requirements
            if any(repr(requirement.id) in offender for offender in check.offenders)
        )
        gate = check.name.split()[0]
        findings.append({
            "code": "constructed_circuit_gate",
            "severity": "repair_required",
            "message": f"{check.name}: {check.message}",
            "gate_codes": [gate],
            "evidence": list(check.offenders),
            "candidate_requirement_ids": {gate: sorted(affected)},
            **({"requirement_id": next(iter(affected))} if len(affected) == 1 else {}),
        })
    message = "Constructed circuit violates " + "; ".join(check.name for check in failures)
    raise StageSchemaError(message, diagnostic={
        "code": "constructed_circuit_invalid",
        "severity": "repair_required",
        "message": message,
        "findings": findings,
    })


def _fold_legacy_requirement_obligations(payload: dict) -> dict:
    """Read a pre-cutover intent-shaped draft whose requirements carried resolved obligation rows.

    Ownership moved to `obligation_ids`: the row content is the committed stage's to write, and
    the provider schema no longer publishes a requirement-level `obligations` field. Recorded
    drafts and reference transcripts predate that, so their rows are read once for their
    `original_obligation_id` and dropped instead of refusing the whole candidate. A canonical
    payload is untouched: it is not intent-shaped and its rows are the compiler's own.
    """
    requirements = payload.get("requirements")
    if not isinstance(requirements, list):
        return payload
    changed = False
    folded: list = []
    for requirement in requirements:
        rows = requirement.get("obligations") if isinstance(requirement, dict) else None
        if not isinstance(rows, list) or not rows:
            folded.append(requirement)
            continue
        ids = [
            str(row["original_obligation_id"])
            for row in rows
            if isinstance(row, dict) and row.get("original_obligation_id")
        ]
        updated = {
            **requirement,
            "obligation_ids": list(
                dict.fromkeys([*[str(name) for name in requirement.get("obligation_ids") or []], *ids])
            ),
        }
        updated.pop("obligations", None)
        folded.append(updated)
        changed = True
    return {**payload, "requirements": folded} if changed else payload


def _normalize_stage_response(
    stage: str,
    payload: dict,
    prompt_state: dict,
) -> tuple[dict, int]:
    try:
        questions = payload.get("questions")
        question_payload = None
        if isinstance(questions, list) and questions:
            # Durable Question defaults are not claims made by the provider.
            question_payload = StageQuestionResponse.model_validate(
                {"questions": questions}
            ).model_dump(exclude_none=True, exclude_unset=True)
            if stage != "intent" or len(payload) == 1:
                return question_payload, 0
        if isinstance(questions, list):
            # The strict provider envelope requires the key on every answer, so a
            # slot response carries `questions: []`. It is not part of the slot.
            payload = {key: value for key, value in payload.items() if key != "questions"}
        if stage == "intent" and not isinstance(payload.get("obligations", []), list):
            raise ValueError("intent obligations must be an array")
        if stage == "intent" and payload.get("obligations"):
            services = payload.get("services")
            payload = {**payload, "obligations": list(_project_operands(
                payload["obligations"], prompt_state.get("_source_operands", {}),
                services=services if isinstance(services, list) else (),
            ))}
        payload = normalize_non_part_obligations(payload)
        intent_shaped = False
        if stage == "architecture":
            payload = _apply_authoritative_standard_form_factor(payload, prompt_state)
            intent_shaped = _intent_shaped(payload)
            if intent_shaped:
                payload = _fold_legacy_requirement_obligations(payload)
            payload = attach_uniquely_provable_physical_obligations(
                payload, prompt_state, intent_shaped=intent_shaped
            )
            # A provider draft's top-level list is the committed set, including when that set is
            # empty: a row the draft invented is not the design's, and it would otherwise be
            # refused later as an obligation no requirement can own.
            payload = restore_source_obligations(
                payload, prompt_state, stage=stage, replace=intent_shaped
            )
            if intent_shaped:
                # Deterministically construct safe support ownership before the
                # retention gate asks whether every source obligation has an owner.
                from kicraft.design.architecture_intent import complete_architecture_payload
                payload = complete_architecture_payload(
                    payload, intent=prompt_state.get("intent"),
                    functional_spec=prompt_state.get("functional_spec"),
                )
        elif stage == "functional_spec":
            # The spec's own `obligations` are the committed intent set, written here rather than
            # copied by the model; only the block→obligation ownership is the draft's.
            payload = restore_source_obligations(payload, prompt_state, stage=stage)
        validate_obligation_retention(stage, payload, prompt_state)
        if stage == "intent":
            if payload.get("evidence") is not None:
                raise ValueError("requirement evidence is assigned by the compiler")
            intent = IntentStageResponse.model_validate(payload).model_dump(exclude_none=True)
            if question_payload is not None:
                intent.update(question_payload)
            return intent, 0
        if stage == "architecture":
            # These are server-derived persisted fields, not provider claims. Rebuild
            # the mapping instead of popping: a caller that re-normalizes its own
            # previous result must not see it mutated out from under it.
            server_derived = (
                "recipe_resolution",
                "unresolved_requirement_ids",
                "protected_identities",
                "declared_interfaces",
                "power_output_header_contracts",
                "i2c_bus_contracts",
                "bench_power_contract",
            )
            payload = {key: value for key, value in payload.items() if key not in server_derived}
            if intent_shaped:
                # The answer states the design; the canonical shape (net names, port
                # bindings, endpoints, connector exposure) is derived from it here.
                try:
                    payload = _derive_intent_payload(
                        payload, prompt_state.get("functional_spec"), prompt_state.get("intent"),
                    )
                except Exception as exc:
                    refusal = _ownership_refusal(exc, payload, prompt_state)
                    if refusal is None:
                        raise
                    raise refusal from exc
                # Bound lowerers can now prove which physical parts they do not emit.
                payload = attach_uniquely_provable_physical_obligations(
                    payload, prompt_state, intent_shaped=False
                )
            try:
                response = models.Architecture.model_validate(payload)
            except Exception as exc:
                refusal = _ownership_refusal(exc, payload, prompt_state)
                if refusal is None:
                    raise
                raise refusal from exc
            from kicraft.design.usb_identity import canonicalize_usb_identity

            response = canonicalize_usb_identity(response, draft=True)
            _validate_lowerer_parameter_contracts(response)
            canonical = response.model_dump(exclude_none=True)
            _validate_power_requirement_contracts(canonical, prompt_state)
            from kicraft.design.recipes import (
                RecipeResolutionError,
                apply_architecture_recipe_resolution,
            )

            try:
                resolved = apply_architecture_recipe_resolution(
                    canonical,
                    prompt_state.get("intent") or {},
                )
            except RecipeResolutionError as exc:
                evidence = [row.model_dump(exclude_none=True) for row in exc.diagnostics]
                diagnostic = (
                    evidence[0]
                    if len(evidence) == 1
                    else {
                        "code": "multiple_recipe_contracts",
                        "severity": "repair_required",
                        "message": str(exc),
                        "evidence": [f"{row.code}: {row.message}" for row in exc.diagnostics],
                        "findings": evidence,
                    }
                )
                raise StageSchemaError(str(exc), diagnostic=diagnostic) from exc
            constructed_architecture = canonicalize_usb_identity(resolved).model_dump(exclude_none=True)
            _validate_converter_ratings(constructed_architecture, prompt_state)
            _validate_conversion_output_contracts(constructed_architecture, prompt_state)
            return constructed_architecture, 0
        if stage == "bom":
            return _normalize_bom_stage_response(payload, prompt_state)
        if stage == "wiring":
            return _normalize_wiring_stage_response(payload, prompt_state), 0
        return SLOT_MODEL[stage].model_validate(payload).model_dump(exclude_none=True), 0
    except StageSchemaError:
        raise
    except (TypeError, ValueError) as exc:
        refusal = _obligation_shape_refusal(exc, payload)
        if refusal is not None:
            raise refusal from exc
        diagnostic = getattr(exc, "diagnostic", None)
        raise StageSchemaError(
            _schema_error_detail(exc),
            diagnostic=(
                diagnostic.model_dump(exclude_none=True) if diagnostic is not None else None
            ),
        ) from exc


def _extract_json(text: str) -> dict:
    """Parse exactly ONE complete JSON object from ``text``.

    Tolerates optional markdown fences and leading/trailing whitespace, but NOT
    trailing prose or a second object: a complete object followed by
    non-whitespace is a malformed answer (the caller classifies it
    ``invalid_json``), never a silent success that drops content
    (bom-stage-programming-and-json-gaps plan).
    """
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    a = text.find("{")
    if a == -1:
        raise json.JSONDecodeError("no JSON object in reply", text, 0)
    obj, end = json.JSONDecoder().raw_decode(text[a:])
    if text[a + end :].strip():
        raise json.JSONDecodeError("trailing content after JSON object", text, a + end)
    return obj
