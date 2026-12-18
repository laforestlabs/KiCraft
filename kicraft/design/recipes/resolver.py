"""Architecture-time deterministic recipe resolution and protected-family blocking."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator

from pydantic import BaseModel, ConfigDict, Field

from kicraft.design.lowering import (
    LoweringArtifact,
    inspect_lowerer,
    lowerer_contract_diagnostic,
    lowerer_port_direction,
    registered_lowerers,
)
from kicraft.design.models import (
    Architecture,
    ExternalADCContract,
    CircuitRequirement,
    RecipeResolutionRecord,
    STM32G030_ADC_SOURCE_MAX_OHM,
    RecipeSelection,
    is_power_or_ground_name,
)
from kicraft.design.part_identity import (
    accepted_part_identities,
    canonical_physical_features,
    is_part_family,
    matches_emitted_part,
    matches_part_identity,
    physical_inventory_record,
    reviewed_part,
)
from kicraft.design.power_range import input_voltage_range_unqualified, required_input_voltage_ranges
from kicraft.design.recipe_versions import (
    K7803M_PRODUCTION_RECIPE,
    K7803M_REVERSE_BLOCKED_RECIPE,
    MCU_OWNED_USB_SERIES_RECIPES,
    RP2040_ACTIVE_RECIPE,
    RP2040_PINNED_RECIPE,
    RP2040_RECIPE_IDS,
)
from kicraft.design.synthesis.validation import _net_is_ground, _net_voltage, named_part_tokens

from .i2c import strap_options
from .models import RecipeDefinition, RegisteredRecipe
from .pin_allocator import (
    PinAllocationError,
    allocate_requirement_pins,
    canonical_fixed_i2c_port,
    reviewed_fixed_spi_pads,
)
from .registry import get_recipe, migrate_recipe_selections, protected_identities, registered_recipes
from .rp2040_minimal_v2 import effective_rp2040_definition
from .tca9548a import TCA9548A_I2C_SWITCH, switch_ports

_PROGRAMMING_PEER_PORTS = {
    "uart_tx": "rx",
    "uart_rx": "tx",
    "dtr_n": "dtr_n",
    "rts_n": "rts_n",
}

_ROM_UART_VARIANTS = {
    "esp32-s3-mini-1u-n4r2-minimal@2": "esp32-s3-mini-1u-n4r2-uart-minimal@2",
    "esp32-c3-mini-1-h4x-minimal@3": "esp32-c3-mini-1-h4x-uart-minimal@2",
}


def _rom_uart_variant_for(
    definition: RecipeDefinition, recipes: Iterable[RegisteredRecipe],
) -> RegisteredRecipe | None:
    recipe_id = _ROM_UART_VARIANTS.get(definition.recipe)
    return next((row for row in recipes if row.definition.recipe == recipe_id), None)


def _lowered_mpn_owns(requested: str, artifact: LoweringArtifact | None) -> bool:
    if artifact is None:
        return False
    return any(
        group.mpn and matches_emitted_part(requested, group.mpn)
        for group in artifact.groups
    ) or any(
        matches_emitted_part(requested.replace(" ", "-"), identity.replace(" ", "-"))
        for identity in artifact.named_part_identities
    )


def _identity(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


class ResolutionDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    requirement_id: str | None = None
    recipe: str | None = None
    sheet: str | None = None
    message: str
    evidence: list[str] = Field(default_factory=list)


class ResolutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selections: list[RecipeSelection] = Field(default_factory=list)
    exact_parts: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    unresolved_requirements: list[str] = Field(default_factory=list)
    blocking: list[ResolutionDiagnostic] = Field(default_factory=list)
    protected_identities: list[str] = Field(default_factory=list)
    records: list[RecipeResolutionRecord] = Field(default_factory=list)
    requirements: list[CircuitRequirement] = Field(default_factory=list)
    external_adc_contracts: list[ExternalADCContract] = Field(default_factory=list)


class RecipeResolutionError(ValueError):
    def __init__(self, diagnostics: list[ResolutionDiagnostic]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(f"{row.code}: {row.message}" for row in diagnostics))


def _output_current_demands(obligations: Iterable):
    for row in obligations:
        if row.kind != "quantitative" or row.relation == "maximum":
            continue
        quantity = re.sub(r"[_-]+", " ", row.quantity.casefold()).strip()
        if quantity != "rated current" and not re.search(
            r"\b(?:output|load)\s+current\b|\bsupply\s+current\s+capacity\b", quantity,
        ):
            continue
        if re.search(r"\b(?:inputs?|sources?|inductors?|switch(?:es)?|channels?|per|each)\b", quantity):
            continue
        scale = {"a": 1.0, "ma": 0.001}.get(row.unit.strip().lower())
        value = row.maximum if row.relation == "range" else row.value
        if scale is not None and value is not None:
            yield row, value, value * scale


def _power_output_current_diagnostics(
    definition: RecipeDefinition, requirement: CircuitRequirement,
) -> list[ResolutionDiagnostic]:
    """Compare only explicitly owned, whole-output load demands to the recipe rating."""
    rating = definition.rated_output_current_a
    if requirement.role != "regulator" or rating is None:
        return []
    output_ports = [port.name for port in definition.ports if re.fullmatch(r"output(?:[_-].+)?", port.name)]
    if output_ports != ["output"]:
        return []
    diagnostics = []
    for obligation, value, amps in _output_current_demands(requirement.obligations):
        if amps <= rating:
            continue
        diagnostics.append(ResolutionDiagnostic(
            code="recipe_output_current_exceeded",
            requirement_id=requirement.id,
            recipe=definition.recipe,
            sheet=requirement.sheet,
            message=f"requested output current exceeds recipe {definition.recipe}'s rated circuit output current",
            evidence=[
                f"obligation={obligation.original_obligation_id}",
                f"quantity={obligation.quantity!r}; relation={obligation.relation}",
                f"requested={value:g} {obligation.unit} ({amps:g} A)",
                f"rated_output_current_a={rating:g}",
            ],
        ))
    return diagnostics


def converter_order(definition: RecipeDefinition) -> str | None:
    """An exact selector or the unique reviewed active device of a local conversion circuit.

    Alternate setpoints can use the same silicon under different recipe selectors.
    A support part or a matching MPN on a different CAD pair is not that device.
    """
    if definition.exact_part:
        return definition.exact_part
    active = [part for part in definition.parts
              if part.assembly and part.role in {"regulator", "converter", "controller"}]
    if len(active) != 1:
        return None
    part, = active
    if part.quantity != 1 or not part.mpn or not physical_inventory_record(
        mpn=part.mpn, symbol=part.symbol, footprint=part.footprint,
    ):
        return None
    return part.mpn


def converter_recipe_facts(definition: RecipeDefinition) -> dict | None:
    """Whole-circuit evidence used both to qualify and advertise converters."""
    ports = {port.name: port for port in definition.ports}
    if definition.pass_through or not {"input", "output", "gnd"} <= ports.keys():
        return None
    main = next((part for part in definition.parts
                 if part.role in {"regulator", "converter", "controller"}), None)
    if main is None:
        return None
    record = reviewed_part(main.mpn) if main.mpn else None
    family = record.family if record else (definition.family or "")
    topology = None
    if "buck-boost" in family:
        topology = "buck-boost"
    elif "boost" in family or "boost" in definition.recipe:
        topology = "step-up"
    elif "buck" in family or "linear" in family or main.role == "regulator":
        topology = "step-down"
    outputs = definition.allowed_parameters.get(
        "output_voltage", (definition.parameter_defaults.get("output_voltage"),),
    )
    return {
        "input_operating_range_v": ports["input"].supply_voltage_range_v,
        "output_voltages_v": tuple(v for v in outputs if type(v) in (int, float)),
        "output_current_ceiling_a": definition.rated_output_current_a,
        "topology": topology,
    }


def _converter_direction_ok(topology: str | None, input_v: float, output_v: float) -> bool:
    if topology == "step-down":
        return input_v > output_v
    if topology == "step-up":
        return input_v < output_v
    return True


def qualified_converter_alternatives(
    recipes: Iterable[RegisteredRecipe], *, input_v: float, output_v: float,
    bound_ports: dict[str, str], obligations: Iterable = (),
    selected_recipe: str | None = None, mandated_part: str | None = None,
) -> list[RecipeDefinition]:
    return converter_electrical_candidates(
        recipes, input_bounds_v=(input_v, input_v), output_v=output_v, bound_ports=bound_ports,
        obligations=obligations, selected_recipe=selected_recipe, mandated_part=mandated_part,
    )


def converter_electrical_candidates(
    recipes: Iterable[RegisteredRecipe], *, input_bounds_v: tuple[float, float], output_v: float,
    bound_ports: dict[str, str], obligations: Iterable = (),
    selected_recipe: str | None = None, mandated_part: str | None = None,
) -> list[RecipeDefinition]:
    """Screen the full interval electrically; this does not qualify the installed power path."""
    low, high = input_bounds_v
    demand = max((amps for _, _, amps in _output_current_demands(obligations)), default=0)
    candidates = []
    for registered in recipes:
        definition = registered.definition
        if (
            not registered.selectable or definition.maturity != "production"
            or definition.recipe == selected_recipe
            or (mandated_part and not matches_emitted_part(mandated_part, converter_order(definition) or ""))
        ):
            continue
        facts = converter_recipe_facts(definition)
        if facts is None:
            continue
        ports = {port.name: port for port in definition.ports}
        if not all(name in ports and ports[name].direction == kind for name, kind in bound_ports.items()):
            continue
        if any(
            port.required and port.name not in bound_ports and port.default_tie not in bound_ports
            for port in ports.values()
        ):
            continue
        window = facts["input_operating_range_v"]
        ceiling = facts["output_current_ceiling_a"]
        topology = facts["topology"]
        limiting_input = high if topology == "step-up" else low
        if (
            window and window[0] <= low <= high <= window[1]
            and any(abs(v - output_v) <= 0.05 for v in facts["output_voltages_v"])
            and _converter_direction_ok(topology, limiting_input, output_v)
            and ceiling is not None and ceiling >= demand
        ):
            candidates.append(definition)
    return sorted(candidates, key=lambda row: row.recipe)


def _converter_compatibility_diagnostics(
    definition: RecipeDefinition, requirement: CircuitRequirement,
    architecture: Architecture, recipes: tuple[RegisteredRecipe, ...],
    user_named: Iterable[str] = (),
) -> list[ResolutionDiagnostic]:
    """Report incompatible selected converters without substituting another identity."""
    if requirement.role != "regulator":
        return []
    facts = converter_recipe_facts(definition)
    if facts is None:
        return []
    input_v = architecture.rail_voltages.get(requirement.ports.get("input", ""))
    output_v = architecture.rail_voltages.get(requirement.ports.get("output", ""))
    if input_v is None:
        input_v = requirement.parameters.get("input_voltage")
    if output_v is None:
        output_v = requirement.parameters.get("output_voltage")
    demand = max((amps for _, _, amps in _output_current_demands(requirement.obligations)), default=None)
    envelope = facts["input_operating_range_v"]
    rating = facts["output_current_ceiling_a"]
    actual_output = definition.parameter_defaults.get("output_voltage")
    requested = requirement.parameters.get("output_voltage")
    if requested in facts["output_voltages_v"]:
        actual_output = requested
    elif requested is None and output_v in facts["output_voltages_v"]:
        actual_output = output_v
    unverified = []
    if type(input_v) in (int, float) and envelope is None:
        unverified.append("input operating envelope is not reviewed")
    if type(output_v) in (int, float) and type(actual_output) not in (int, float):
        unverified.append("output voltage is not reviewed")
    if demand is not None and rating is None:
        unverified.append("output current rating is not reviewed")
    reasons = []
    if type(input_v) in (int, float) and envelope is not None and not envelope[0] <= input_v <= envelope[1]:
        reasons.append(f"input {input_v:g} V outside {envelope!r} V")
    if (
        type(input_v) in (int, float) and type(output_v) in (int, float)
        and not _converter_direction_ok(facts["topology"], input_v, output_v)
    ):
        reasons.append(f"input {input_v:g} V cannot produce {output_v:g} V with this {facts['topology']} circuit")
    if type(output_v) in (int, float) and type(actual_output) in (int, float) and abs(output_v - actual_output) > 0.05:
        reasons.append(f"requested output {output_v:g} V, recipe output {actual_output:g} V")
    if demand is not None and rating is not None and demand > rating:
        reasons.append(f"requested current {demand:g} A exceeds {rating:g} A")
    if not reasons and not unverified:
        return []
    candidates = []
    if type(input_v) in (int, float) and type(output_v) in (int, float):
        mandate = next(
            (name for name in user_named if matches_emitted_part(name, converter_order(definition) or "")),
            None,
        )
        candidates = qualified_converter_alternatives(
            recipes, input_v=input_v, output_v=output_v,
            bound_ports={port.name: port.direction for port in definition.ports
                         if port.name in requirement.ports},
            obligations=requirement.obligations, selected_recipe=definition.recipe,
            mandated_part=mandate,
        )
    return [ResolutionDiagnostic(
        code="incompatible_converter" if reasons else "unverified_converter_compatibility",
        requirement_id=requirement.id, recipe=definition.recipe, sheet=requirement.sheet,
        message="Selected converter cannot establish the stated operating contract; preserve the requested identity and repair the architecture.",
        evidence=[*reasons, *unverified, *(f"qualified_candidate={row.recipe}" for row in candidates)],
    )]


def _exact_selectors(recipe: RegisteredRecipe) -> set[str]:
    definition = recipe.definition
    return {
        _identity(value) for value in (definition.exact_part, *definition.identity_aliases) if value
    }


def _protected_selectors(recipe: RegisteredRecipe) -> set[str]:
    definition = recipe.definition
    return {
        _identity(value)
        for value in (
            definition.family,
            definition.exact_part,
            *definition.identity_aliases,
            *definition.protected_aliases,
        )
        if value
    }


def _recipe_requirement_choice(definition: RecipeDefinition) -> str:
    return (
        f"canonical choice: recipe={definition.recipe}; "
        f"family={definition.family}; exact_part={definition.exact_part}; "
        "ports=" + ",".join(port.name for port in definition.ports)
    )


def _recipe_edge_companion(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    requirements: list[CircuitRequirement],
    existing_requirement_ids: frozenset[str],
) -> tuple[str, CircuitRequirement] | None:
    """Return the synthetic edge header physically covered by recipe pads.

    An architecture edge opened from an MCU can initially appear as a generic
    pin-header requirement.  A recipe that already declares matching
    castellated pads is the physical implementation of that edge, not an
    additional header.  The match is intentionally narrow: the recipe must
    expose one edge sheet role, and the generated connector must carry only
    those edge nets for the same functional block.
    """
    edge_roles = {edge.role for edge in definition.edges}
    edge_sheet_roles = {part.sheet_role for part in definition.parts if part.role in edge_roles}
    if len(edge_sheet_roles) != 1 or not edge_sheet_roles <= set(definition.required_sheet_roles):
        return None
    edge_nets = {_identity(pin.net) for pin in definition.pins if pin.role in edge_roles}
    if not edge_nets:
        return None
    candidates = [
        candidate
        for candidate in requirements
        if candidate.id != requirement.id
        and candidate.id not in existing_requirement_ids
        and candidate.compiler_origin == "edge_connector"
        and candidate.role == "connector"
        and candidate.family == "pin-header"
        and candidate.sheet != requirement.sheet
        and candidate.exact_part is None
        and candidate.standard_stacking_role is None
        and not candidate.obligations
        and candidate.ports
        and set(candidate.functional_blocks) & set(requirement.functional_blocks)
        and {_identity(net) for net in candidate.ports.values()} <= edge_nets
    ]
    if len(candidates) != 1:
        return None
    return edge_sheet_roles.pop(), candidates[0]


def _coalesce_mcu_support_requirements(
    result: ResolutionResult,
    requirements: list[CircuitRequirement],
    definitions: dict[str, RecipeDefinition],
) -> None:
    """Attach proven support obligations to one identically configured MCU.

    A clock or flash requirement can describe a member of the MCU circuit,
    not another complete MCU. Identity alone is insufficient: the selected
    circuit, physical sheet map, parameters, external nets and pin allocation
    must agree, and reviewed non-MCU groups must implement every physical
    class. Ambiguous ownership remains an architecture error.
    """
    by_id = {requirement.id: requirement for requirement in requirements}

    def core_ids(selection: RecipeSelection) -> list[str]:
        return [
            identity
            for identity in selection.requirement_ids
            if by_id[identity].role == "mcu_core"
        ]

    cores = [selection for selection in result.selections if core_ids(selection)]
    retained = []
    for selection in result.selections:
        definition = definitions[selection.recipe]
        if "mcu" not in definition.required_sheet_roles or core_ids(selection):
            retained.append(selection)
            continue
        if len(selection.requirement_ids) != 1:
            retained.append(selection)
            continue
        requirement = by_id[selection.requirement_ids[0]]
        physical = [
            obligation
            for obligation in requirement.obligations
            if obligation.kind == "physical"
        ]
        if not physical:
            retained.append(selection)
            continue
        support_features: set[str] = set()
        core_features: set[str] = set()
        for group in definition.parts:
            record = physical_inventory_record(
                mpn=group.mpn, symbol=group.symbol, footprint=group.footprint
            )
            if record is not None:
                target = core_features if group.role == "mcu" else support_features
                target.update(record.physical_features)
        demands = [canonical_physical_features(row.component_class) for row in physical]
        if any(demand & core_features for demand in demands):
            # This requirement explicitly demands a processor, not merely
            # one of its support parts; never erase a second physical MCU.
            retained.append(selection)
            continue
        candidates = [
            core
            for core in cores
            if len(core_ids(core)) == 1
            and core.recipe == selection.recipe
            and core.sheets == selection.sheets
            and core.parameters == selection.parameters
            and core.port_bindings == selection.port_bindings
            and core.pin_allocations == selection.pin_allocations
            and by_id[core_ids(core)[0]].sheet == requirement.sheet
            and _identity(by_id[core_ids(core)[0]].exact_part)
            == _identity(requirement.exact_part)
        ]
        if (
            len(candidates) != 1
            or not all(demand & support_features for demand in demands)
            or requirement.interfaces
            or requirement.declared_interface is not None
            or requirement.standard_stacking_role is not None
        ):
            result.blocking.append(
                ResolutionDiagnostic(
                    code="mcu_support_owner_unproven",
                    requirement_id=requirement.id,
                    recipe=selection.recipe,
                    message=(
                        "MCU support hardware requires one matching physical core and "
                        "reviewed support groups; do not expand another MCU to satisfy it"
                    ),
                    evidence=[core.instance for core in candidates],
                )
            )
            result.unresolved_requirements.append(requirement.id)
            continue
        owner = candidates[0]
        owner.requirement_ids.extend(selection.requirement_ids)
        result.assumptions.append(
            f"{requirement.id}: support hardware is owned by MCU instance {owner.instance}"
        )
    result.selections = retained


def _fixed_lowerer_owns_part(requirement, lowerers, recipes) -> bool:
    """A fixed device in a different circuit is not a selector for that circuit."""
    builder = lowerers.get(requirement.family)
    return bool(
        builder and builder.required_exact_part and requirement.exact_part
        and builder.required_exact_part.casefold() == requirement.exact_part.casefold()
        and not _family_recipes(requirement.family, recipes)
    )


def _recipe_for_exact(
    identity: str | None,
    recipes: tuple[RegisteredRecipe, ...],
) -> RegisteredRecipe | None:
    token = _identity(identity) if identity else ""
    if not token:
        return None
    matches = [recipe for recipe in recipes if token in _exact_selectors(recipe)]
    if len(matches) > 1:
        raise ValueError(f"ambiguous exact recipe identity {identity!r}")
    return matches[0] if matches else None


def _recipe_containing_exact_part(requirement, family_matches, direct):
    """An explicit composite family may own a device with a different port contract."""
    exact = _identity(requirement.exact_part) if requirement.exact_part else None
    if exact is None:
        return None
    candidates = [
        recipe for recipe in family_matches
        if (
            recipe.definition.exact_part is None
            or (
                len(family_matches) == 1
                and _identity(requirement.family) == _identity(recipe.definition.family)
            )
        )
        and (
            direct is None
            or _identity(recipe.definition.family or "") != _identity(direct.definition.family or "")
        )
        and any(part.mpn and _identity(part.mpn) == exact for part in recipe.definition.parts)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _recipe_for_unique_family_prefix(
    identity: str | None,
    recipes: tuple[RegisteredRecipe, ...],
) -> RegisteredRecipe | None:
    token = _identity(identity) if identity else ""
    if len(token) < 5:
        return None
    matches = {
        recipe.definition.recipe: recipe
        for recipe in recipes
        if any(selector.startswith(token) for selector in _protected_selectors(recipe))
    }
    if len(matches) == 1:
        return next(iter(matches.values()))
    # A reviewed broad alias may deliberately name one default even when
    # several more specific S3 variants share its prefix. Exact order codes
    # and package aliases are resolved by _recipe_for_exact first.
    alias_defaults = [
        recipe for recipe in matches.values()
        if recipe.definition.default_for_family
        and token in {_identity(alias) for alias in recipe.definition.protected_aliases}
    ]
    if len(alias_defaults) == 1:
        return alias_defaults[0]
    # An exact family request may use its explicitly reviewed default ordering
    # code. A partial prefix or an exact variant never gains this fallback.
    if matches and all(
        _identity(recipe.definition.family or "") == token for recipe in matches.values()
    ):
        defaults = [recipe for recipe in matches.values() if recipe.definition.default_for_family]
        if len(defaults) == 1:
            return defaults[0]
    return None


def _is_mcu_recipe(recipe: RegisteredRecipe) -> bool:
    return "mcu" in recipe.definition.required_sheet_roles


def _family_recipes(
    family: str,
    recipes: tuple[RegisteredRecipe, ...],
) -> list[RegisteredRecipe]:
    token = _identity(family)
    matches = [
        recipe
        for recipe in recipes
        if recipe.definition.family and _identity(recipe.definition.family) == token
    ]
    if matches:
        return matches
    # A reviewed exact order code is also a valid construction selector. Share
    # this rule with the intent compiler; never broaden an unreviewed prefix.
    exact = _recipe_for_exact(family, recipes)
    return [exact] if exact is not None else []


_PIN_RECIPE_SEARCH_LIMIT = 8


def _pin_recipe_alternatives(
    family: str, preferred: RecipeDefinition, recipes: tuple[RegisteredRecipe, ...],
) -> Iterator[RegisteredRecipe]:
    """Same-family MCU recipes interchangeable at the architecture catalog boundary."""
    if (
        not preferred.allocatable_pins
        or not preferred.family
        or _identity(preferred.family) != _identity(family)
    ):
        return
    ports = {port.name: port for port in preferred.ports}
    fixed_keys = (preferred.fixed_port_pins or {}).keys()
    fixed_spi = reviewed_fixed_spi_pads(preferred) is not None
    for entry in sorted(_family_recipes(family, recipes), key=lambda row: row.definition.recipe):
        candidate = entry.definition
        if (
            candidate.recipe != preferred.recipe
            and candidate.exact_part
            and candidate.maturity == "production"
            and candidate.allocatable_pins
            and candidate.required_sheet_roles == preferred.required_sheet_roles
            and {port.name: port for port in candidate.ports} == ports
            and (candidate.fixed_port_pins is None) == (preferred.fixed_port_pins is None)
            and (candidate.fixed_port_pins or {}).keys() == fixed_keys
            and (reviewed_fixed_spi_pads(candidate) is not None) == fixed_spi
            and candidate.edges == preferred.edges
            and candidate.parameter_defaults == preferred.parameter_defaults
            and candidate.allowed_parameters == preferred.allowed_parameters
            and candidate.local_reset_aliases == preferred.local_reset_aliases
            and candidate.external_interface_protocols == preferred.external_interface_protocols
            and candidate.supply_current_reservations_a == preferred.supply_current_reservations_a
        ):
            yield entry


def _pin_candidate_preserves_obligations(
    requirement: CircuitRequirement, definition: RecipeDefinition,
) -> bool:
    for obligation in requirement.obligations:
        if obligation.kind == "external_interface":
            if obligation.protocol not in definition.external_interface_protocols:
                return False
        elif obligation.kind == "physical":
            features = set(canonical_physical_features(obligation.component_class))
            if not any(
                (record := physical_inventory_record(
                    mpn=part.mpn, symbol=part.symbol, footprint=part.footprint,
                )) is not None
                and features.intersection(record.physical_features)
                for part in definition.parts
            ):
                return False
        else:
            # A shared pin catalog is not evidence for other quantitative or
            # physical restrictions on the choice of silicon/package.
            return False
    return True


def _looks_protected(value: str, recipes: tuple[RegisteredRecipe, ...]) -> bool:
    token = _identity(value)
    return bool(
        token
        and any(
            selector in token or token in selector
            for recipe in recipes
            for selector in _protected_selectors(recipe)
            if len(selector) >= 5
        )
    )


def _looks_exact_variant(value: str) -> bool:
    lowered = value.lower()
    return bool(
        re.search(
            r"(?:mini[-_ ]?1|wroom|esp32[-_ ]?c3|c8t6|g030|tiny(?:402|412|1604|1614)|ch32v003)",
            lowered,
        )
    )


def _registered_identity_choices(
    identity: str,
    recipes: tuple[RegisteredRecipe, ...],
    *,
    limit: int = 6,
) -> list[str]:
    """Canonical choice lines for the registered families that share a name stem
    with ``identity``.

    A blocking ``unsupported_protected_variant`` must name what CAN be bound, not
    only what was refused — but dumping all ~35 registered families into the
    correction feedback buries the answer. Only the plausible candidates (same
    5-character identity stem) are offered, so a foreign ESP32-S3 order code is
    answered with the ESP32-S3 families and a truly unknown part with nothing.
    """
    stem = _identity(identity)[:5]
    if not stem:
        return []
    seen: dict[str, RegisteredRecipe] = {}
    for recipe in recipes:
        family = recipe.definition.family
        if not family or family in seen:
            continue
        if any(
            len(selector) >= 5 and selector[:5] == stem for selector in _protected_selectors(recipe)
        ):
            seen[family] = recipe
    return [_recipe_requirement_choice(recipe.definition) for recipe in list(seen.values())[:limit]]


def _mcu_sheet(architecture: Architecture) -> str | None:
    owners = [
        sheet.name
        for sheet in architecture.sheets
        if re.search(r"\b(?:mcu|microcontroller)\b", f"{sheet.name} {sheet.function}", re.I)
    ]
    return owners[0] if len(owners) == 1 else None


_USB_PORT_ALIASES = {
    "usb_dm": ("USB_DM", "USB_D-", "USB_D_N", "D-"),
    "usb_dp": ("USB_DP", "USB_D+", "USB_D_P", "D+"),
}

# Net-label aliases per semantic port. The port's own name is always accepted in
# addition to these (see _port_bindings), so an architecture may label a channel
# either bare ('OE') or as the connector signal ('HUB75_OE').
_HUB75_PORT_ALIASES = {
    "r0": ("HUB75_R0",),
    "g0": ("HUB75_G0",),
    "b0": ("HUB75_B0",),
    "r1": ("HUB75_R1",),
    "g1": ("HUB75_G1",),
    "b1": ("HUB75_B1",),
    "addr_a": ("HUB75_A",),
    "addr_b": ("HUB75_B",),
    "addr_c": ("HUB75_C",),
    "addr_d": ("HUB75_D",),
    "clk": ("HUB75_CLK", "HUB75_CLOCK"),
    "lat": ("HUB75_LAT", "HUB75_LATCH", "HUB75_STB"),
    "oe": ("HUB75_OE",),
}
_PORT_ALIASES = {**_USB_PORT_ALIASES, **_HUB75_PORT_ALIASES}


_MCU_FIXED_PORT_ALIASES = {
    "tx": "uart_tx",
    "rx": "uart_rx",
    "sda": "i2c_sda",
    "scl": "i2c_scl",
    "mosi": "spi_mosi",
    "miso": "spi_miso",
    "sck": "spi_sck",
    "cs": "spi_cs0",
}


def _net_identity(value: str) -> str:
    """Ignore naming separators without erasing electrical polarity."""
    return re.sub(r"[^a-z0-9+-]", "", value.lower())


def _net_by_tokens(architecture: Architecture, sheet: str, *tokens: str) -> str | None:
    wanted = {_net_identity(token) for token in tokens}
    matches = {
        net.name
        for net in architecture.inter_sheet_nets
        if _net_identity(net.name) in wanted
        and any(endpoint.sheet == sheet for endpoint in net.endpoints)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _supply_binding(architecture: Architecture, sheet: str) -> str | None:
    """Complete the conventional 3.3V logic supply only from unique rail evidence."""
    endpoint_nets = {
        net.name
        for net in architecture.inter_sheet_nets
        if any(endpoint.sheet == sheet for endpoint in net.endpoints)
    }
    candidates = {
        name
        for name in set(architecture.power_nets) | endpoint_nets
        if (
            abs(architecture.rail_voltages[name] - 3.3) <= 0.05
            if name in architecture.rail_voltages
            else bool(re.fullmatch(r"\+?(?:(?:vcc|vdd)[_-]?)?3(?:v3|\.3v)", name, re.I))
        )
        and not name.startswith("-")
    }
    owned = candidates & endpoint_nets
    if owned:
        candidates = owned
    return next(iter(candidates)) if len(candidates) == 1 else None


def _named_mcu_required(intent: dict, recipes: tuple[RegisteredRecipe, ...]) -> bool:
    return any(
        re.fullmatch(
            r"(?:attiny|atmega|stm32|esp32|rp20|rp23|nrf5|ch32)[a-z0-9]*", _identity(named)
        )
        or any(_is_mcu_recipe(recipe) for recipe in _family_recipes(named, recipes))
        for named in intent.get("named_parts") or []
    )


def _named_mcu_sheets(
    architecture: Architecture, recipes: tuple[RegisteredRecipe, ...]
) -> dict[str, RegisteredRecipe]:
    """Recognize a chip-domain owner, not a programming header mentioning it."""
    matches: dict[str, RegisteredRecipe] = {}
    mcu_recipes = tuple(recipe for recipe in recipes if _is_mcu_recipe(recipe))
    for sheet in architecture.sheets:
        text = f"{sheet.name} {sheet.function}"
        if not re.search(r"\b(?:mcu|microcontroller|controller)\b", text, re.I):
            continue
        candidates = {
            recipe.definition.recipe: recipe
            for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", text)
            if (
                recipe := _recipe_for_exact(token, mcu_recipes)
                or _recipe_for_unique_family_prefix(token, mcu_recipes)
            )
            is not None
        }
        if len(candidates) == 1:
            matches[sheet.name] = next(iter(candidates.values()))
    return matches


def _legacy_requirements(
    architecture: Architecture,
    intent: dict,
    recipes: tuple[RegisteredRecipe, ...],
) -> tuple[list[CircuitRequirement], list[ResolutionDiagnostic]]:
    if architecture.requirements:
        requirements = list(architecture.requirements)
        if (architecture.mcu_present or _named_mcu_required(intent, recipes)) and not any(
            row.role == "mcu_core" for row in requirements
        ):
            inferred, diagnostics = _legacy_requirements(
                architecture.model_copy(update={"requirements": []}),
                intent,
                tuple(recipe for recipe in recipes if _is_mcu_recipe(recipe)),
            )
            used_ids = {row.id for row in requirements}
            requirements.extend(row for row in inferred if row.id not in used_ids)
            return requirements, diagnostics
        return requirements, []
    named_parts = [str(value) for value in intent.get("named_parts") or []]
    architecture_text = " ".join(
        [
            *named_parts,
            *(f"{sheet.name} {sheet.function}" for sheet in architecture.sheets),
            *(f"{key} {value}" for key, value in architecture.topologies.items()),
        ]
    )
    candidates = named_parts or [architecture_text]
    requirements: list[CircuitRequirement] = []
    diagnostics: list[ResolutionDiagnostic] = []
    seen_recipes: set[str] = set()
    mcu_sheet = _mcu_sheet(architecture)
    for candidate in candidates:
        exact = _recipe_for_exact(candidate, recipes) or _recipe_for_unique_family_prefix(
            candidate, recipes
        )
        if exact is not None and exact.definition.recipe not in seen_recipes:
            sheet = mcu_sheet
            definition = exact.definition
            if not _is_mcu_recipe(exact):
                matching_sheets = [
                    row.name
                    for row in architecture.sheets
                    if any(
                        selector in _identity(f"{row.name} {row.function}")
                        for selector in _exact_selectors(exact)
                    )
                ]
                if len(matching_sheets) != 1:
                    diagnostics.append(
                        ResolutionDiagnostic(
                            code="missing_recipe_requirement",
                            recipe=definition.recipe,
                            message=f"named part {candidate!r} needs an explicit owning requirement and sheet",
                            evidence=[candidate, _recipe_requirement_choice(definition)],
                        )
                    )
                    continue
                sheet = matching_sheets[0]
            if sheet is None:
                diagnostics.append(
                    ResolutionDiagnostic(
                        code="missing_mcu_requirement",
                        recipe=definition.recipe,
                        message=f"named MCU {candidate!r} needs one explicit owning MCU sheet and requirement",
                        evidence=[candidate],
                    )
                )
                continue
            ports: dict[str, str] = {}
            ports["gnd"] = "GND"
            usb_dm = _net_by_tokens(architecture, sheet, *_USB_PORT_ALIASES["usb_dm"])
            usb_dp = _net_by_tokens(architecture, sheet, *_USB_PORT_ALIASES["usb_dp"])
            interfaces: list[str] = []
            if usb_dm and usb_dp:
                ports.update({"usb_dm": usb_dm, "usb_dp": usb_dp})
                interfaces.append("usb_device")
            requirements.append(
                CircuitRequirement(
                    id=f"auto_{definition.family or 'circuit'}".replace("-", "_"),
                    sheet=sheet,
                    role="mcu_core" if _is_mcu_recipe(exact) else "bus_interface",
                    family=definition.family or definition.recipe.rsplit("@", 1)[0],
                    exact_part=definition.exact_part,
                    ports=ports,
                    interfaces=interfaces,
                )
            )
            seen_recipes.add(definition.recipe)
            continue
        if _looks_protected(candidate, recipes) and _looks_exact_variant(candidate):
            diagnostics.append(
                ResolutionDiagnostic(
                    code="unsupported_protected_variant",
                    message=f"protected variant {candidate!r} has no verified recipe",
                    evidence=[candidate],
                )
            )
    if not requirements and _looks_protected(architecture_text, recipes) and mcu_sheet:
        family_defaults = [
            recipe
            for recipe in recipes
            if recipe.definition.default_for_family
            and any(
                selector in _identity(architecture_text)
                for selector in _protected_selectors(recipe)
            )
        ]
        if len(family_defaults) == 1:
            definition = family_defaults[0].definition
            requirements.append(
                CircuitRequirement(
                    id=f"auto_{definition.family}".replace("-", "_"),
                    sheet=mcu_sheet,
                    role="mcu_core",
                    family=definition.family or "mcu",
                    ports={"gnd": "GND"},
                )
            )
    return requirements, diagnostics


def _port_bindings(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
) -> tuple[dict[str, str], list[ResolutionDiagnostic]]:
    if definition.recipe == TCA9548A_I2C_SWITCH.recipe:
        return _switch_bindings(definition, requirement, architecture)
    declared = {port.name: port for port in definition.ports}
    addresses = strap_options(definition)
    strap_ports = {port for _, high_ports in addresses for port in high_ports}
    bindings = {name: net for name, net in requirement.ports.items() if name in declared}
    if definition.fixed_port_pins is not None:
        for alias, canonical in _MCU_FIXED_PORT_ALIASES.items():
            if canonical in declared and canonical not in bindings and alias in requirement.ports:
                bindings[canonical] = requirement.ports[alias]
    if "gnd" in declared:
        bindings.setdefault("gnd", "GND")
    if "vdd" in declared:
        vdd = _supply_binding(architecture, requirement.sheet)
        if vdd:
            bindings.setdefault("vdd", vdd)
    local_nets = {
        net.name: [
            endpoint.direction for endpoint in net.endpoints if endpoint.sheet == requirement.sheet
        ]
        for net in architecture.inter_sheet_nets
        if any(endpoint.sheet == requirement.sheet for endpoint in net.endpoints)
    }
    claimed_nets = set(requirement.ports.values()) | set(bindings.values())
    for port_name, port in declared.items():
        if port.direction == "power" or port_name in bindings or port_name in strap_ports:
            continue  # A strap uses its default or explicit tie, never an inferred signal.
        if "auto_reset" in definition.parameter_defaults and port_name in _PROGRAMMING_PEER_PORTS:
            continue  # Programming polarity needs explicit typed ownership, not label matching.
        # A net label is not ownership, and a peer's TX label is not our TX.
        candidates = sorted(
            net
            for net, directions in local_nets.items()
            if net not in claimed_nets and not (
                port.direction in {"input", "output"}
                and ("output" if port.direction == "input" else "input") in directions
            )
        )
        port_identity = _net_identity(port_name)
        aliases = {
            _net_identity(port_name),
            *(_net_identity(alias) for alias in _PORT_ALIASES.get(port_name, ())),
        }
        exact_matches = [net for net in candidates if _net_identity(net) in aliases]
        matches = exact_matches or [
            net
            for net in candidates
            if len(port_identity) >= 2
            and (
                _net_identity(net).endswith(port_identity)
                or _net_identity(net).startswith(port_identity)
            )
        ]
        if len(matches) == 1:
            bindings[port_name] = matches[0]
            claimed_nets.add(matches[0])
    for port_name, port in declared.items():
        if port.default_tie and port_name not in bindings:
            target = bindings.get(port.default_tie)
            if target:
                bindings[port_name] = target
    diagnostics: list[ResolutionDiagnostic] = []
    context = (
        f"requirement {requirement.id!r}, recipe {definition.recipe}, sheet {requirement.sheet!r}"
    )
    if strap_ports and (vdd := bindings.get("vdd")) is not None:
        gnd = bindings["gnd"]
        high = {port for port in strap_ports if bindings.get(port) == vdd}
        if (
            vdd == gnd
            or any(bindings.get(port) not in (vdd, gnd) for port in strap_ports)
            or not any(len(high) == len(ports) and high.issuperset(ports) for _, ports in addresses)
        ):
            diagnostics.append(ResolutionDiagnostic(
                code="invalid_i2c_address_strap",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message=f"{context}: address straps must select a reviewed address using "
                        f"only the local supply {vdd!r} and return {gnd!r}.",
                evidence=[f"{port}={bindings.get(port)!r}" for port in sorted(strap_ports)],
            ))
        if limits := declared["vdd"].supply_voltage_range_v:
            voltage = _bound_rail_voltage(architecture, vdd)
            low, high_v = limits
            if voltage is None or not low <= voltage <= high_v:
                diagnostics.append(ResolutionDiagnostic(
                    code="conflicting_recipe_supply",
                    requirement_id=requirement.id,
                    recipe=definition.recipe,
                    sheet=requirement.sheet,
                    message=f"{context}: vdd requires {low:g}–{high_v:g} V; "
                            f"the bound rail {vdd!r} has {voltage!r} V.",
                    evidence=[vdd],
                ))
    power_bindings = {
        name
        for name, net in bindings.items()
        if declared[name].direction == "power"
        or (declared[name].allow_ground and net == bindings.get("gnd"))
        # A port the recipe itself ties to another port's net is a recipe-owned tap on that net.
        or (
            declared[name].default_tie is not None
            and net == bindings.get(declared[name].default_tie)
        )
    }
    # Strap ports are already checked against their two exact local rails above.
    illegal_ties = {name: net for name, net in bindings.items()
                    if name not in power_bindings and name not in strap_ports
                    and net in architecture.power_nets}
    if illegal_ties:
        signal_power_nets = sorted(set(illegal_ties.values()))
        contacts = ", ".join(f"{requirement.id}.{name}={net}" for name, net in sorted(illegal_ties.items()))
        diagnostics.append(
            ResolutionDiagnostic(
                code="recipe_signal_in_power_nets",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message=(f"{context}: illegal signal-to-rail ties: {contacts}. Keep supply rails and returns. "
                         "Remove these ties and wire each signal to its actual peer, using an explicit "
                         "inter-sheet contract for crossings. Do not rename ground as a signal."),
                evidence=signal_power_nets,
            )
        )
    return dict(sorted(bindings.items())), diagnostics


def _switch_bindings(
    definition: RecipeDefinition, requirement: CircuitRequirement, architecture: Architecture,
) -> tuple[dict[str, str], list[ResolutionDiagnostic]]:
    """A switch channel and its rail must be bound by the composition, never guessed by label."""
    def blocked(code: str, message: str) -> tuple[dict[str, str], list[ResolutionDiagnostic]]:
        return {}, [ResolutionDiagnostic(
            code=code, requirement_id=requirement.id, recipe=definition.recipe,
            sheet=requirement.sheet, message=message,
        )]

    if (requirement.role != "bus_interface" or requirement.family != definition.family
            or (requirement.exact_part or "").casefold() != definition.exact_part.casefold()):
        return blocked(
            "unsupported_i2c_switch_requirement",
            "The switch requires an explicit bus_interface owner, tca9548a-i2c-switch family "
            "and the exact TCA9548APWR order code.",
        )
    unknown = requirement.parameters.keys() - definition.parameter_defaults.keys()
    if unknown:
        return blocked("conflicting_recipe_parameter", f"Unsupported switch parameters: {sorted(unknown)}.")
    try:
        switch_ports(requirement.parameters.get("channels"), requirement.ports)
    except ValueError as exc:
        return blocked("invalid_i2c_switch_bindings", str(exc))

    bindings = requirement.ports
    vdd, gnd = bindings["vdd"], bindings["gnd"]
    power_nets = set(architecture.power_nets)
    voltage = architecture.rail_voltages.get(vdd)
    if (voltage != 3.3 or not {vdd, gnd} <= power_nets or not _net_is_ground(gnd)
            or architecture.rail_voltages.get(gnd, 0.0) != 0.0):
        return blocked(
            "conflicting_recipe_supply",
            f"Switch requires a committed nominal 3.3 V supply and common return, "
            f"got {vdd!r}={voltage!r} V and return {gnd!r}.",
        )
    rails = power_nets | architecture.rail_voltages.keys()
    if any(net in rails or is_power_or_ground_name(net)
           for port, net in bindings.items() if port not in {"vdd", "gnd"}):
        return blocked("recipe_signal_in_power_nets", "Switch SDA/SCL contacts cannot be tied to rails.")
    return bindings, []


def _bound_rail_voltage(architecture: Architecture, net: str | None) -> float | None:
    if net is None:
        return None
    if net in architecture.rail_voltages:
        return architecture.rail_voltages[net]
    if net.startswith("-"):
        return None
    return _net_voltage(net)


_MCU_CORE_LOGIC_RAILS = {
    "RP2040": (1.62, 3.63, 3.3),
    "STM32G030F6P6": (2.0, 3.6, 3.3),
    "STM32G030K6T6": (2.0, 3.6, 3.3),
    "ATTINY1604-SSN": (1.8, 5.5, 3.3),
    "CH32V003F4P6": (2.7, 5.5, 3.3),
    "CH32V003F4U6": (2.7, 5.5, 3.3),
}


def _mcu_core_supply_diagnostics(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
    bindings: dict[str, str],
    parameters: dict,
) -> list[ResolutionDiagnostic]:
    """Require the documented logic rail for complete fixed MCU cores."""
    limits = _MCU_CORE_LOGIC_RAILS.get(definition.exact_part or "")
    if limits is None:
        return []
    minimum, maximum, configured = limits
    net = bindings.get("vdd")
    voltage = _bound_rail_voltage(architecture, net)
    parameter_voltage = parameters.get("logic_voltage_v")
    if (
        voltage is None
        or not math.isfinite(voltage)
        or voltage < minimum
        or voltage > maximum
        or parameter_voltage != configured
        or abs(voltage - configured) > 0.05
    ):
        return [
            ResolutionDiagnostic(
                code="conflicting_recipe_supply",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message=(
                    f"{definition.exact_part} core requires its documented {configured:g} V "
                    f"default logic rail; vdd={net!r}, voltage={voltage!r} V, "
                    f"recipe logic_voltage_v={parameter_voltage!r}. Do not connect it to "
                    "a source rail directly or silently retarget the core supply."
                ),
                evidence=[
                    f"vdd={net!r}",
                    f"voltage={voltage!r} V",
                    f"operating_range={minimum:g}–{maximum:g} V",
                    f"default_logic_voltage={configured:g} V",
                ],
            )
        ]
    return []


def _mcu_expansion_plan(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    parameters: dict,
) -> tuple[dict, CircuitRequirement, frozenset[str]]:
    """Select reviewed I²C expansions and protect the pads they consume."""
    if definition.exact_part not in {"STM32G030F6P6", "STM32G030K6T6", "ATTINY1604-SSN"}:
        return parameters, requirement, frozenset()
    ports = dict(requirement.ports)
    adc_ports = sorted(name for name in ports if re.fullmatch(r"adc(?:_\d+)?", name))
    output_ports = sorted(
        name for name in ports if re.fullmatch(r"(?:output|parallel)_\d+", name)
    )
    fixed = definition.fixed_port_pins or {}
    occupied = {
        pin for port, pin in fixed.items() if ports.get(port)
    }
    i2c_ports = ("i2c_sda", "i2c_scl")
    bus_pads = frozenset(fixed[port] for port in i2c_ports)

    def capacity(capability: str) -> int:
        return sum(
            capability in pin.capabilities and not pin.reserved
            and pin.pin not in occupied
            for pin in definition.allocatable_pins
        )

    ads = parameters.get("adc_expansion") == "ads1115x2" or (
        len(adc_ports) == 8 and len(adc_ports) > capacity("adc")
    )
    mcp = parameters.get("gpio_expansion") == "mcp23017" or (
        0 < len(output_ports) <= 16 and len(output_ports) > capacity("output")
    )
    if not (ads or mcp):
        return parameters, requirement, frozenset()
    occupied.update(bus_pads)
    # Either expansion can push the other endpoint bank past native capacity.
    ads |= len(adc_ports) == 8 and len(adc_ports) > capacity("adc")
    mcp |= 0 < len(output_ports) <= 16 and len(output_ports) > capacity("output")
    updated = dict(parameters)
    expanded_ports = set()
    expanded_interfaces = set()
    if ads:
        updated["adc_expansion"] = "ads1115x2"
        expanded_ports.update(adc_ports)
        expanded_interfaces.add("adc")
    if mcp:
        updated["gpio_expansion"] = "mcp23017"
        expanded_ports.update(output_ports)
        expanded_interfaces.add("parallel_output")
    return updated, requirement.model_copy(update={
        "ports": {name: net for name, net in ports.items() if name not in expanded_ports},
        "interfaces": [name for name in requirement.interfaces if name not in expanded_interfaces],
    }), frozenset(fixed[port] for port in i2c_ports if not ports.get(port))

def _complete_ch340c_supply_mode(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
) -> tuple[CircuitRequirement, list[ResolutionDiagnostic]]:
    """Validate physical USB VBUS and bridge UART-domain rails."""
    device = definition.exact_part or ""
    if device not in {"CH340C", "CP2102N"}:
        return requirement, []
    bindings, _diagnostics = _port_bindings(definition, requirement, architecture)
    net = bindings.get("vdd")
    voltage = _bound_rail_voltage(architecture, net)
    vbus = bindings.get("vbus")
    vbus_voltage = _bound_rail_voltage(architecture, vbus)
    explicit = requirement.parameters.get("supply_voltage")
    allowed_vdd = (3.3, 5.0) if device == "CH340C" else (3.3,)
    evidence = [
        f"{requirement.id} ({requirement.sheet}).ports.vdd={net!r}; voltage={voltage!r} V",
        f"{requirement.id} ({requirement.sheet}).ports.vbus={vbus!r}; voltage={vbus_voltage!r} V",
        f"{requirement.id}.parameters.supply_voltage={explicit!r}",
    ]
    error = None
    if vbus_voltage is None or not math.isfinite(vbus_voltage) or vbus_voltage != 5.0:
        error = f"{device} USB-C receptacle VBUS must bind a proven 5 V rail"
    elif voltage is None or not math.isfinite(voltage):
        error = f"{device} UART-domain supply voltage is unproven"
    elif voltage not in allowed_vdd:
        error = f"{device} bound UART-domain rail has no reviewed {allowed_vdd!r} operating mode"
    elif "supply_voltage" in requirement.parameters and (
        isinstance(explicit, bool)
        or not isinstance(explicit, (int, float))
        or not math.isfinite(explicit)
        or explicit not in allowed_vdd
        or explicit != voltage
    ):
        error = f"{device} explicit supply_voltage is unsupported or conflicts with its bound rail"
    if error is not None:
        return requirement, [
            ResolutionDiagnostic(
                code="conflicting_recipe_supply",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message=(
                    f"{error}: {'; '.join(evidence)}. Declare the actual rails and preserve "
                    "the bridge's USB VBUS and UART-domain separation; do not guess or move rails."
                ),
                evidence=evidence,
            )
        ]
    if "supply_voltage" in requirement.parameters:
        return requirement, []
    return requirement.model_copy(
        update={"parameters": {**requirement.parameters, "supply_voltage": voltage}}
    ), []


def _ch340c_esp32_domain_diagnostics(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
    recipes: tuple[RegisteredRecipe, ...],
) -> list[ResolutionDiagnostic]:
    """Check direct typed USB-UART conductors reaching a known ESP32."""
    if not (definition.exact_part or "").startswith("ESP32"):
        return []
    bindings, _diagnostics = _port_bindings(definition, requirement, architecture)
    mcu_rail = bindings.get("vdd")
    mcu_voltage = _bound_rail_voltage(architecture, mcu_rail)
    diagnostics = []
    for peer in architecture.requirements:
        exact = _recipe_for_exact(peer.exact_part or peer.family, recipes)
        matches = [exact] if exact is not None else _family_recipes(peer.family, recipes)
        if len(matches) != 1 or matches[0].definition.exact_part not in {"CH340C", "CP2102N"}:
            continue
        direct = {
            name: net
            for name, net in peer.ports.items()
            if name in {"tx", "rx"}
            and (
                (peer.sheet == requirement.sheet and net in bindings.values())
                or (
                    peer.sheet != requirement.sheet
                    and any(
                        row.name == net
                        and {requirement.sheet, peer.sheet} <= {ep.sheet for ep in row.endpoints}
                        for row in architecture.inter_sheet_nets
                    )
                )
            )
        }
        if not direct:
            continue
        peer_bindings, _peer_diagnostics = _port_bindings(matches[0].definition, peer, architecture)
        peer_rail = peer_bindings.get("vdd")
        peer_voltage = _bound_rail_voltage(architecture, peer_rail)
        if (
            mcu_rail is not None
            and peer_rail == mcu_rail
            and mcu_voltage == peer_voltage == 3.3
            and bindings.get("gnd") is not None
            and bindings["gnd"] == peer_bindings.get("gnd")
        ):
            continue
        bridge_device = matches[0].definition.exact_part
        evidence = [
            f"{peer.id} ({peer.sheet}, {bridge_device}).ports.vdd={peer_rail!r}; voltage={peer_voltage!r} V; "
            f"gnd={peer_bindings.get('gnd')!r}",
            f"{requirement.id} ({requirement.sheet}, {definition.exact_part}).ports.vdd="
            f"{mcu_rail!r}; voltage={mcu_voltage!r} V; gnd={bindings.get('gnd')!r}",
            *(
                f"direct conductor {net!r}: {peer.id}.ports.{name} and {requirement.id} "
                f"({requirement.sheet}); MCU bindings="
                f"{sorted(port for port, bound in bindings.items() if bound == net)!r}"
                for name, net in sorted(direct.items())
            ),
            f"{bridge_device} direct UART operation requires its VDD/VIO logic domain to match the MCU",
        ]
        if (definition.exact_part or "").startswith("ESP32-C3-MINI-1"):
            evidence.append(
                "Espressif ESP32-C3-MINI-1 datasheet v2.2 table 6-3: input high maximum "
                "VDD+0.3 V (3.6 V at VDD=3.3 V); "
                "https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf"
            )
        diagnostics.append(
            ResolutionDiagnostic(
                code="incompatible_programming_power_domain",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message=(
                    f"Direct {bridge_device}-to-ESP32 UART requires the reviewed common 3.3 V rail "
                    f"and common ground: {'; '.join(evidence)}. Explicitly choose a real common "
                    "3.3 V supply binding for both devices, or implement typed isolation/level "
                    "translation with distinct conductors on each side. Renaming signals or "
                    "correcting UART/GPIO ownership does not repair this electrical domain."
                ),
                evidence=evidence,
            )
        )
    return diagnostics


def _complete_typed_uart_peer(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
    recipes: tuple[RegisteredRecipe, ...],
) -> tuple[CircuitRequirement, list[ResolutionDiagnostic]]:
    """Cross a verified bridge UART only through its typed physical peer contract."""
    is_auto_reset_mcu = "auto_reset" in definition.parameter_defaults
    is_rp2040 = definition.exact_part == "RP2040"
    if requirement.role != "mcu_core" or not (is_auto_reset_mcu or is_rp2040):
        return requirement, []
    directions = {port.name: port.direction for port in definition.ports}
    uart_ports = {
        name for name in _PROGRAMMING_PEER_PORTS if name in directions
    }
    if not {"uart_tx", "uart_rx"} <= uart_ports:
        return requirement, []
    nets = {net.name: net for net in architecture.inter_sheet_nets}
    candidates: list[dict[str, str]] = []
    peer_contracts: list[str] = []
    errors: list[str] = []
    for peer in architecture.requirements:
        if peer.sheet == requirement.sheet or peer.role not in {"bus_interface", "programming"}:
            continue
        exact = _recipe_for_exact(peer.exact_part or peer.family, recipes)
        matches = [exact] if exact is not None else _family_recipes(peer.family, recipes)
        if len(matches) != 1:
            continue
        peer_directions = {port.name: port.direction for port in matches[0].definition.ports}
        if not {"usb_dm", "usb_dp"} <= peer_directions.keys() or not (
            peer_directions.get("tx") == "output" and peer_directions.get("rx") == "input"
        ):
            continue
        expected = {
            name: peer.ports[peer_name]
            for name, peer_name in _PROGRAMMING_PEER_PORTS.items()
            if name in uart_ports
            and peer_name in peer.ports
            and peer_directions.get(peer_name)
            == ("input" if directions[name] == "output" else "output")
        }
        local = {
            name: net
            for name, net in expected.items()
            if net in nets
            and {requirement.sheet, peer.sheet} <= {ep.sheet for ep in nets[net].endpoints}
        }
        if not local:
            continue
        for name, net in expected.items():
            peer_name = _PROGRAMMING_PEER_PORTS[name]
            mcu_port = f"{requirement.id}.ports.{name}"
            bridge_port = f"{peer.id}.ports.{peer_name}"
            source, sink = (
                (mcu_port, bridge_port) if directions[name] == "output" else (bridge_port, mcu_port)
            )
            peer_contracts.append(
                f"{mcu_port}={requirement.ports.get(name, '<unbound>')!r}; "
                f"{bridge_port}={net!r}; required {mcu_port}={net!r} "
                f"with {source} (output) -> {sink} (input)"
            )
        needed = (
            uart_ports
            if is_auto_reset_mcu and {"dtr_n", "rts_n"} & local.keys()
            else {"uart_tx", "uart_rx"}
        )
        missing = needed - local.keys()
        if missing:
            errors.append(
                f"{peer.id}: missing local typed UART ports {sorted(missing)}; "
                "bind each missing bridge port and declare its net on both "
                f"{peer.sheet!r} and {requirement.sheet!r} with the typed directions"
            )
            continue
        for name, net in local.items():
            for endpoint in nets[net].endpoints:
                wanted = (
                    directions[name]
                    if endpoint.sheet == requirement.sheet
                    else peer_directions[_PROGRAMMING_PEER_PORTS[name]]
                    if endpoint.sheet == peer.sheet
                    else None
                )
                if (
                    wanted
                    and endpoint.direction in {"input", "output"}
                    and endpoint.direction != wanted
                ):
                    errors.append(
                        f"{net}: {endpoint.sheet} direction {endpoint.direction} conflicts with typed {wanted}"
                    )
            if name in requirement.ports and requirement.ports[name] != net:
                errors.append(f"{name}: explicit MCU binding conflicts with bridge {peer.id}")
        candidates.append(local)
    if len(candidates) > 1:
        errors.append(
            "multiple local UART bridge peers; select one unambiguous typed contract"
        )
    ports = dict(requirement.ports)
    if len(candidates) == 1:
        ports.update(candidates[0])
    for name in uart_ports:
        net = nets.get(ports.get(name, ""))
        if net is not None and any(
            endpoint.sheet == requirement.sheet
            and endpoint.direction in {"input", "output"}
            and endpoint.direction != directions[name]
            for endpoint in net.endpoints
        ):
            errors.append(f"{name}: local endpoint conflicts with MCU {directions[name]} direction")
    uart_nets = {net for name, net in ports.items() if name in uart_ports}
    aliases = [
        name
        for name, net in requirement.ports.items()
        if name not in uart_ports and net in uart_nets
    ]
    if aliases:
        errors.append(
            f"typed UART bridge nets also request non-UART ports "
            f"{[f'{name}={requirement.ports[name]!r}' for name in sorted(aliases)]}; "
            "do not allocate bridge conductors to GPIO"
        )
    if len(uart_nets) != sum(name in ports for name in uart_ports):
        errors.append(
            "UART bridge ports alias the same net; give UART TX and UART RX distinct "
            "physical nets in both typed peers and their sheet endpoints"
        )
    parameters = dict(requirement.parameters)
    if is_auto_reset_mcu and {"dtr_n", "rts_n"} & ports.keys():
        if parameters.get("auto_reset") is False:
            errors.append(
                f"{requirement.id}.parameters.auto_reset=False conflicts with typed "
                f"dtr_n={ports.get('dtr_n', '<unbound>')!r}/"
                f"rts_n={ports.get('rts_n', '<unbound>')!r}; "
                "set auto_reset=True to implement these controls through the fixed reset circuit"
            )
        elif uart_ports <= ports.keys():
            parameters["auto_reset"] = True
    if errors:
        if peer_contracts:
            errors.append(
                "Repair the explicit bindings and sheet directions to agree with the typed "
                "physical connections: " + "; ".join(peer_contracts)
            )
        return requirement, [
            ResolutionDiagnostic(
                code="conflicting_programming_contract",
                requirement_id=requirement.id,
                recipe=definition.recipe,
                sheet=requirement.sheet,
                message="; ".join(errors),
                evidence=errors,
            )
        ]
    return requirement.model_copy(update={"ports": ports, "parameters": parameters}), []


def _rp2040_mode_diagnostics(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    parameters: dict,
    bindings: dict[str, str],
) -> list[ResolutionDiagnostic]:
    """Keep the native RP2040 PHY and SWD recovery declarations mutually exclusive."""
    if definition.exact_part != "RP2040":
        return []
    native_usb = parameters.get("native_usb")
    programming = parameters.get("programming")
    usb = {"usb_dm", "usb_dp"}.intersection(bindings)
    uart = {"uart_tx", "uart_rx"}.intersection(bindings)
    errors: list[str] = []
    if native_usb is True:
        if programming != "native_usb":
            errors.append("native_usb=True requires programming='native_usb'")
        if usb != {"usb_dm", "usb_dp"}:
            errors.append("native_usb=True requires both usb_dm and usb_dp bindings")
        elif (
            bindings["usb_dm"] == bindings["usb_dp"]
            or any(bindings[name] in {bindings.get("vdd"), bindings.get("gnd")} for name in usb)
        ):
            errors.append("native USB D-/D+ must be distinct from each other and supply rails")
    elif native_usb is False:
        if programming != "swd":
            errors.append("native_usb=False requires programming='swd'")
        if usb:
            errors.append("native_usb=False forbids RP2040 usb_dm/usb_dp bindings")
    else:
        errors.append(f"native_usb must be boolean, got {native_usb!r}")
    if uart and uart != {"uart_tx", "uart_rx"}:
        errors.append("a UART bridge requires the complete crossed uart_tx/uart_rx pair")
    if not errors:
        return []
    return [
        ResolutionDiagnostic(
            code="conflicting_programming_contract",
            requirement_id=requirement.id,
            recipe=definition.recipe,
            sheet=requirement.sheet,
            message="; ".join(errors),
            evidence=[
                *errors,
                f"native_usb={native_usb!r}",
                f"programming={programming!r}",
                *(f"{name}={bindings.get(name)!r}" for name in ("usb_dm", "usb_dp", "uart_tx", "uart_rx")),
            ],
        )
    ]


def _connected_between_sheets(
    architecture: Architecture, net: str, left: str, right: str,
) -> bool:
    return left == right or any(
        row.name == net and {left, right} <= {endpoint.sheet for endpoint in row.endpoints}
        for row in architecture.inter_sheet_nets
    )


def _complete_typed_mcu_interfaces(
    requirement: CircuitRequirement,
    architecture: Architecture,
    recipes: tuple[RegisteredRecipe, ...],
) -> tuple[CircuitRequirement, dict[str, str]]:
    """Constrain MCU functions from typed direct pads and verified CAN peers."""
    if requirement.role != "mcu_core":
        return requirement, {}
    peers = []
    required_capabilities: dict[str, str] = {}
    direct_pad_nets = {
        peer.ports["signal"]
        for peer in architecture.requirements
        if peer.role == "sensor"
        and peer.family == "touch-pad"
        and set(peer.ports) == {"signal"}
        and peer.exact_part is None
        and not peer.interfaces
    }
    for peer in architecture.requirements:
        if peer.sheet == requirement.sheet or peer.role != "bus_interface":
            continue
        matches = _family_recipes(peer.family, recipes)
        exact = _recipe_for_exact(peer.exact_part or peer.family, recipes)
        if exact is not None:
            matches = [exact]
        if len(matches) != 1 or not {"tx", "rx", "canh", "canl"} <= {
            port.name for port in matches[0].definition.ports
        }:
            continue
        peer_bindings, _diagnostics = _port_bindings(matches[0].definition, peer, architecture)
        if all(
            any(
                net.name == peer_bindings.get(port)
                and {requirement.sheet, peer.sheet} <= {ep.sheet for ep in net.endpoints}
                for net in architecture.inter_sheet_nets
            )
            for port in ("tx", "rx")
        ):
            required_capabilities.update(
                {
                    peer_bindings["tx"]: "can-tx",
                    peer_bindings["rx"]: "can-rx",
                }
            )
            peers.append(peer)
    # Both devices must bind the same conductor. A controller/front-end output
    # on another net, or a sheet/net label alone, proves no direct MCU sensor.
    for net in sorted(direct_pad_nets.intersection(requirement.ports.values())):
        required_capabilities[net] = "touch"
    analog_nets: set[str] = set()
    for peer in architecture.requirements:
        if peer.id == requirement.id:
            continue
        lowerer = next(
            (row for row in registered_lowerers() if peer.family in row.families),
            None,
        )
        analog = (
            bool(set(peer.interfaces) & {"adc", "analog", "analog_output"})
            or (lowerer is not None and "consumer_input_max_v" in lowerer.parameter_keys)
        )
        exact = _recipe_for_exact(peer.exact_part, recipes)
        if exact is not None and exact.definition.recipe == "ah49entr-g1-analog-hall@2":
            analog = True
        if peer.declared_interface is not None:
            analog_nets.update(
                peer.ports[row.key] for row in peer.declared_interface.ports
                if row.key in peer.ports and row.direction == "output"
                and re.search(r"\banalog(?:ue)?\b", row.function, re.I)
                and _connected_between_sheets(
                    architecture, peer.ports[row.key], requirement.sheet, peer.sheet
                )
            )
        if analog:
            analog_nets.update(
                net for port, net in peer.ports.items()
                if _connected_between_sheets(architecture, net, requirement.sheet, peer.sheet)
                and (
                    (lowerer is not None and lowerer_port_direction(lowerer, port) == "output")
                    or (peer.declared_interface is not None and any(
                        row.key == port and row.direction == "output"
                        for row in peer.declared_interface.ports
                    ))
                    or (peer.role == "sensor" and port == "out")
                )
            )
    for net in sorted(analog_nets.intersection(requirement.ports.values())):
        required_capabilities[net] = "adc"
    if len(peers) != 1 or not {"tx", "rx"} <= peers[0].ports.keys():
        return requirement, required_capabilities
    ports = dict(requirement.ports)
    expected = {"can_tx": peers[0].ports["tx"], "can_rx": peers[0].ports["rx"]}
    if any(name in ports and ports[name] != net for name, net in expected.items()):
        return requirement, required_capabilities
    ports.update(expected)
    return requirement.model_copy(
        update={
            "ports": ports,
            "interfaces": list(dict.fromkeys([*requirement.interfaces, "can_controller"])),
        }
    ), required_capabilities


def _complete_reset_control_peers(
    requirement: CircuitRequirement,
    architecture: Architecture,
    recipes: tuple[RegisteredRecipe, ...],
) -> tuple[CircuitRequirement, dict[str, str]]:
    """Find typed control requirements only on MCU-bound conductors."""
    if requirement.role != "mcu_core":
        return requirement, {}
    controls: dict[str, str] = {}
    for peer in architecture.requirements:
        if peer.id == requirement.id:
            continue
        exact = _recipe_for_exact(peer.exact_part or peer.family, recipes)
        matches = [exact] if exact is not None else _family_recipes(peer.family, recipes)
        if len(matches) != 1:
            continue
        definition = matches[0].definition
        if not any(port.reset_control is not None for port in definition.ports):
            continue
        bindings, _ = _port_bindings(definition, peer, architecture)
        for port in definition.ports:
            if port.reset_control is None:
                continue
            net = bindings.get(port.name)
            if not net or net not in requirement.ports.values():
                continue
            if peer.sheet != requirement.sheet and not any(
                row.name == net
                and {peer.sheet, requirement.sheet} <= {endpoint.sheet for endpoint in row.endpoints}
                for row in architecture.inter_sheet_nets
            ):
                continue
            controls[net] = port.reset_control
    return requirement, controls


def _unowned_endpoint_diagnostics(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
    bindings: dict[str, str],
    allocated_capabilities: dict[str, str],
    required_capabilities: dict[str, str],
) -> list[ResolutionDiagnostic]:
    owned = set(bindings.values()) | set(allocated_capabilities) | set(architecture.power_nets)
    # A separate typed block on the same sheet may implement a support circuit.
    owned.update(
        net
        for peer in architecture.requirements
        if peer.id != requirement.id and peer.sheet == requirement.sheet
        for net in peer.ports.values()
    )
    missing = sorted(
        {
            net.name
            for net in architecture.inter_sheet_nets
            if net.name not in owned and any(ep.sheet == requirement.sheet for ep in net.endpoints)
        }
        | {
            net
            for net, capability in required_capabilities.items()
            if allocated_capabilities.get(net) != capability
        }
    )
    if not missing:
        return []
    is_mcu = requirement.role == "mcu_core"
    return [
        ResolutionDiagnostic(
            code="missing_mcu_application_contract" if is_mcu else "unsupported_recipe_endpoint",
            requirement_id=requirement.id,
            recipe=definition.recipe,
            sheet=requirement.sheet,
            message=(
                f"requirement {requirement.id!r}, recipe {definition.recipe}, sheet {requirement.sheet!r}: "
                f"endpoints {missing} have no compatible physical recipe port or peripheral pin allocation. "
                + (
                    "Bind MCU ports and interfaces explicitly (can_controller: can_tx/can_rx; "
                    "output_<id>/input_<id> for digital I/O; touch_<id> requires verified touch capability). "
                    "Alternatively declare explicit tx/rx nets on one typed CAN transceiver peer. "
                    if is_mcu
                    else "Use the listed physical ports or declare the actual separate supporting circuit and its ports. "
                )
                + "Repair the device/interface contract; never drop committed nets or invent a chip pin."
            ),
            evidence=[
                *missing,
                *(
                    f"{net}: requires {capability}"
                    for net, capability in sorted(required_capabilities.items())
                ),
                "available_ports=" + ",".join(port.name for port in definition.ports),
                "available_capabilities="
                + ",".join(
                    sorted(
                        {
                            cap
                            for pin in definition.allocatable_pins
                            if not pin.reserved
                            for cap in pin.capabilities
                        }
                    )
                ),
            ],
        )
    ]


def _temt_ads_performance_diagnostics(
    result: ResolutionResult,
    definitions: dict[str, RecipeDefinition],
    architecture: Architecture,
) -> None:
    """Keep the reviewed TEMT6000/ADS1115 circuit within its evidence."""
    unverified_quantity = re.compile(
        r"\b(?:accuracy|accurate|precision|error|calibration|calibrated|"
        r"sampling|sample|response|settling|bandwidth|"
        r"independent[ _-]power|unpowered|illuminance|lux)\b",
        re.IGNORECASE,
    )
    requirements = {row.id: row for row in result.requirements}
    for selection in result.selections:
        definition = definitions[selection.recipe]
        if definition.exact_part != "ADS1115IDGSR":
            continue
        ain0 = next((
            selection.port_bindings[pin.net]
            for pin in definition.pins
            if pin.role == "device" and pin.pin == "4" and pin.net in selection.port_bindings
        ), None)
        if ain0 is None:
            continue
        owners = [requirements[key] for key in selection.requirement_ids if key in requirements]
        for sensor in result.requirements:
            if _identity(sensor.exact_part or "") != "temt6000x01":
                continue
            if sensor.ports.get("analog_out") != ain0 or not any(
                _connected_between_sheets(architecture, ain0, sensor.sheet, owner.sheet)
                for owner in owners
            ):
                continue
            related = [sensor, *owners]
            for row in result.requirements:
                if row in related:
                    continue
                if any(
                    net in row.ports.values()
                    and _connected_between_sheets(architecture, net, owner.sheet, row.sheet)
                    for owner in owners
                    for port, net in owner.ports.items()
                    if port in {"sda", "scl", "io0"}
                ):
                    related.append(row)
            unsupported = []
            for row in related:
                for obligation in row.obligations:
                    if obligation.kind == "quantitative" and unverified_quantity.search(
                        obligation.quantity.replace("_", " ")
                    ):
                        unsupported.append(obligation.original_obligation_id)
                    elif obligation.kind == "external_analog_source" and (
                        obligation.minimum_sample_rate_hz is not None
                        or obligation.maximum_error_v is not None
                        or obligation.may_drive_unpowered is True
                        or obligation.source_impedance_ohm is not None
                        or obligation.minimum_v is not None
                        or obligation.maximum_v is not None
                    ):
                        unsupported.append(obligation.original_obligation_id)
            if unsupported:
                result.blocking.append(ResolutionDiagnostic(
                    code="temt_ads_performance_unverified",
                    requirement_id=sensor.id, sheet=sensor.sheet, recipe=selection.recipe,
                    message=(
                        "The reviewed TEMT6000 to ADS1115 acquisition does not establish "
                        "precision, calibration, sample or settling rate, or independent "
                        "power guarantees; preserve the requirement and select a qualified path."
                    ),
                    evidence=sorted(set(unsupported)),
                ))
            result.assumptions.append(
                f"{sensor.id} to {selection.instance}: single-ended AIN0, ±4.096 V full-scale; "
                "wait at least 50 µs after stable supply before I²C. No precision, settling-rate, "
                "calibration, or independent-power guarantee."
            )


def _external_adc_contracts(
    result: ResolutionResult, definitions: dict[str, RecipeDefinition],
    existing_contracts: list[ExternalADCContract] | None = None,
    power_nets: Iterable[str] = (),
) -> None:
    """Bind exposed ADC ports only when their signal has no onboard producer."""
    existing = {
        (row.connector_requirement, row.connector_port, row.net)
        for row in existing_contracts or ()
    }
    outputs: dict[str, set[str]] = defaultdict(set)
    for producer in result.selections:
        for port in definitions[producer.recipe].ports:
            if port.direction == "output" and port.name in producer.port_bindings:
                outputs[producer.port_bindings[port.name]].add(
                    f"recipe {producer.instance}.{port.name} ({producer.recipe})"
                )
    lowerers = {
        family: lowerer
        for lowerer in registered_lowerers()
        for family in lowerer.families
    }
    for producer in result.requirements:
        lowerer = lowerers.get(producer.family)
        if producer.role == "connector" or lowerer is None:
            continue
        for port, net in producer.ports.items():
            if lowerer_port_direction(lowerer, port) == "output":
                outputs[net].add(f"lowerer {producer.id}.{port}")
    for producer in result.requirements:
        if producer.role == "connector" or producer.declared_interface is None:
            continue
        for port in producer.declared_interface.ports:
            if port.direction == "output" and port.key in producer.ports:
                outputs[producer.ports[port.key]].add(
                    f"requirement {producer.id}.{port.key}"
                )
    adc_nets = {
        allocation.net for selection in result.selections
        if definitions[selection.recipe].exact_part in {"STM32G030F6P6", "STM32G030K6T6"}
        for allocation in selection.pin_allocations if allocation.capability == "adc"
    }
    rails = set(power_nets)
    for connector in result.requirements:
        sources = [row for row in connector.obligations if row.kind == "external_analog_source"]
        if connector.role != "connector" or not sources:
            continue
        for port, net in connector.ports.items():
            if net in adc_nets or net in rails or is_power_or_ground_name(net):
                continue
            if outputs.get(net):
                result.blocking.append(ResolutionDiagnostic(
                    code="external_analog_driver_ownership_conflict",
                    requirement_id=connector.id, sheet=connector.sheet,
                    message=(
                        f"External analog source at connector {connector.id}.{port} "
                        f"on net {net!r} conflicts with an onboard output. Remove the "
                        "competing driver or reconcile the original source contract."
                    ),
                    evidence=sorted(outputs[net]) + [
                        f"source_obligation={row.original_obligation_id}" for row in sources
                    ],
                ))
    for selection in result.selections:
        definition = definitions[selection.recipe]
        if definition.exact_part not in {"STM32G030F6P6", "STM32G030K6T6"}:
            continue
        supply = selection.port_bindings.get("vdd")
        ground = selection.port_bindings.get("gnd")
        if not supply or not ground:
            continue
        for allocation in selection.pin_allocations:
            if allocation.capability != "adc":
                continue
            for connector in result.requirements:
                if connector.role != "connector" or allocation.net not in connector.ports.values():
                    continue
                sources = [row for row in connector.obligations if row.kind == "external_analog_source"]
                for port, net in connector.ports.items():
                    if net != allocation.net:
                        continue
                    declared = next(
                        (row for row in connector.declared_interface.ports if row.key == port),
                        None,
                    ) if connector.declared_interface else None
                    committed = (connector.id, port, net) in existing
                    if declared and declared.direction == "output" and (sources or committed):
                        result.blocking.append(ResolutionDiagnostic(
                            code="external_adc_scope_conflict",
                            requirement_id=connector.id, sheet=connector.sheet,
                            message=(
                                f"Connector {connector.id}.{port} on net {net!r} is declared "
                                "as an output but also has a committed external ADC source "
                                "contract. Preserve and reconcile the original interface."
                            ),
                            evidence=[row.original_obligation_id for row in sources],
                        ))
                    if declared and declared.direction == "output" and not sources and not committed:
                        # An explicitly declared monitor is not an external source.
                        continue
                    if outputs.get(net):
                        result.blocking.append(ResolutionDiagnostic(
                            code="external_adc_driver_ownership_conflict",
                            requirement_id=connector.id, sheet=connector.sheet,
                            message=(
                                f"Connector {connector.id}.{port} on net {net!r} is an "
                                "external ADC input (or has ambiguous scope), but an onboard "
                                "output also drives that net. Remove the competing producer "
                                "for an external input, or explicitly declare a genuine "
                                "onboard monitor output without an external-source contract."
                            ),
                            evidence=sorted(outputs[net]) + [
                                f"source_obligation={row.original_obligation_id}" for row in sources
                            ],
                        ))
                if outputs.get(allocation.net):
                    continue
                if connector.declared_interface and all(
                    any(p.key == key and p.direction == "output"
                        for p in connector.declared_interface.ports)
                    and not sources and (connector.id, key, net) not in existing
                    for key, net in connector.ports.items() if net == allocation.net
                ):
                    continue
                stated = [
                    row for row in connector.obligations
                    if row.kind == "quantitative"
                    and re.search(r"\b(?:adc|analog|signal|input)\b.*\bvoltage\b", row.quantity, re.I)
                ]
                if stated:
                    result.blocking.append(ResolutionDiagnostic(
                        code="external_adc_requirement_unverified",
                        requirement_id=connector.id, sheet=connector.sheet,
                        message="A stated external ADC voltage requirement needs a reviewed "
                                "conditioning circuit or explicit verification; the default "
                                "rail-relative input contract cannot replace it.",
                        evidence=[row.original_obligation_id for row in stated],
                    ))
                    continue
                sources = [row for row in connector.obligations if row.kind == "external_analog_source"]
                # DS12991 operating VDD minimum is 2.0 V; on these packages
                # VREF+ is VDD. Absolute bounds above that minimum cannot be
                # guaranteed against the actual rail, even on a nominal 3.3 V design.
                incompatible = [
                    row for row in sources
                    if (row.minimum_v is not None and not 0 <= row.minimum_v <= 2.0)
                    or (row.maximum_v is not None and not 0 <= row.maximum_v <= 2.0)
                    or row.may_drive_unpowered is True
                    or (row.source_impedance_ohm is not None
                        and row.source_impedance_ohm > STM32G030_ADC_SOURCE_MAX_OHM)
                    or row.minimum_sample_rate_hz is not None
                    or row.maximum_error_v is not None
                ]
                if incompatible:
                    result.blocking.append(ResolutionDiagnostic(
                        code="external_adc_requirement_unverified",
                        requirement_id=connector.id, sheet=connector.sheet,
                        message="The direct ADC input cannot establish the stated source "
                                "voltage, unpowered drive, source impedance, rate or error "
                                "requirement; a reviewed compatible interface is required.",
                        evidence=[row.original_obligation_id for row in incompatible],
                    ))
                    continue
                for port, net in connector.ports.items():
                    if net != allocation.net:
                        continue
                    contract = ExternalADCContract(
                        connector_requirement=connector.id, connector_port=port,
                        net=net, mcu_instance=selection.instance, mcu_pin=allocation.pin,
                        mcu_part=definition.exact_part, reference_net=ground,
                        supply_net=supply,
                        source_obligation_ids=[row.original_obligation_id for row in sources],
                        datasheet=next(part.datasheet for part in definition.parts if part.role == "mcu"),
                    )
                    result.external_adc_contracts.append(contract)
                    result.assumptions.append(
                        f"{connector.id}.{port} ({net}) directly drives {definition.exact_part} "
                        f"pin {allocation.pin}: external ADC input must stay between {ground} "
                        f"(VSSA) and the actual {supply} (VREF+/VDD), not 5 V tolerant. "
                        "When the MCU is unpowered or its rail is not valid, the source must "
                        "be high impedance and must not drive the input. The total Thevenin source "
                        f"impedance must be <= {contract.source_impedance_max_ohm:g} ohms; use "
                        f"{contract.resolution_bits}-bit ADC at {contract.adc_clock_min_hz / 1e6:g}–"
                        f"{contract.adc_clock_max_hz / 1e6:g} MHz and {contract.sample_cycles:g} "
                        f"sampling cycles. Enable BOOSTEN below {contract.boost_threshold_v:g} V "
                        "VDDA and disable it at or above that voltage; follow DS12991 startup "
                        "requirements and calibrate after power-up as recommended. Firmware to "
                        "configure this is not provided; no rate or accuracy is promised (defaulted)."
                    )
    for prior in existing_contracts or ():
        if prior not in result.external_adc_contracts:
            result.blocking.append(ResolutionDiagnostic(
                code="external_adc_contract_not_preserved",
                requirement_id=prior.connector_requirement,
                message=(
                    f"Committed external ADC contract {prior.connector_requirement}."
                    f"{prior.connector_port} on net {prior.net!r} cannot be reproduced "
                    "unchanged. Reconcile the upstream interface rather than dropping it."
                ),
                evidence=list(prior.source_obligation_ids),
            ))



def _reviewed_adc_contacts(
    selection: RecipeSelection, definition: RecipeDefinition,
) -> tuple[set[str], str | None, str | None]:
    """Resolve reviewed ADC contacts through the selected device's recipe pins."""
    record = reviewed_part(definition.exact_part or "")
    contract = record.support_network.get("analog_input") if record else None
    if not isinstance(contract, dict):
        return set(), None, None
    part_pins = {str(key).casefold(): str(value) for key, value in record.port_pins.items()}

    def contact(name: object) -> str | None:
        key = str(name).casefold()
        return part_pins.get("ground" if key == "gnd" else key)

    roles = {
        part.role for part in definition.parts
        if part.mpn and _identity(part.mpn) == _identity(definition.exact_part)
    }
    nets_by_pin = {
        pin.pin: selection.port_bindings[pin.net]
        for pin in definition.pins
        if pin.role in roles and pin.net in selection.port_bindings
    }
    signals = {
        nets_by_pin[number] for name in contract.get("pins", ())
        if (number := contact(name)) in nets_by_pin
    }
    return (
        signals,
        nets_by_pin.get(contact(contract.get("reference_pin"))),
        nets_by_pin.get(contact(contract.get("ground_pin"))),
    )


def _bind_analog_adc_limits(
    result: ResolutionResult,
    definitions: dict[str, RecipeDefinition],
    architecture: Architecture,
) -> None:
    """Constrain a bound analog producer by its actual reviewed ADC consumers."""
    producers = {
        family: lowerer
        for lowerer in registered_lowerers()
        if "consumer_input_max_v" in lowerer.parameter_keys
        for family in lowerer.families
    }
    if not any(row.family in producers for row in result.requirements):
        return
    consumers: list[tuple[str, tuple[str, ...], float | None, str | None, str | None]] = []
    for selection in result.selections:
        adc_nets = {
            row.net for row in selection.pin_allocations if row.capability == "adc"
        }
        definition = definitions[selection.recipe]
        physical_nets, reference, ground = _reviewed_adc_contacts(selection, definition)
        adc_nets.update(physical_nets)
        if not adc_nets:
            continue
        if physical_nets:
            record = reviewed_part(definition.exact_part or "")
            contract = record.support_network["analog_input"]
            reference_v = _bound_rail_voltage(architecture, reference)
            ground_v = _bound_rail_voltage(architecture, ground)
            if ground_v is None and ground and re.fullmatch(r"(?:gnd|ground|0v)", ground, re.I):
                ground_v = 0.0
            margin = contract.get("recommended_max_above_reference_v")
            minimum = contract.get("recommended_min_above_ground_v")
            maximum = (
                reference_v + margin
                if type(reference_v) in (int, float) and type(margin) in (int, float)
                and type(minimum) in (int, float) and minimum <= 0.0
                and ground_v == 0.0 else None
            )
        else:
            reference = selection.port_bindings.get("vdd")
            ground = selection.port_bindings.get("gnd")
            maximum = definition.parameter_defaults.get("consumer_input_max_v")
            stated = selection.parameters.get("consumer_input_max_v")
            if type(maximum) in (int, float) and type(stated) in (int, float):
                maximum = min(maximum, stated)
        if (
            type(maximum) not in (int, float)
            or not math.isfinite(maximum)
            or maximum <= 0
        ):
            maximum = None
        else:
            supply = _bound_rail_voltage(architecture, selection.port_bindings.get("vdd"))
            if supply is not None:
                maximum = min(maximum, supply)
        consumers.extend(
            (
                net,
                tuple(row.sheet for row in result.requirements
                      if row.id in selection.requirement_ids and net in row.ports.values()),
                maximum, reference, ground,
            )
            for net in adc_nets
        )
    for index, requirement in enumerate(result.requirements):
        lowerer = producers.get(requirement.family)
        if lowerer is None:
            continue
        outputs = {
            net for port, net in requirement.ports.items()
            if lowerer_port_direction(lowerer, port) == "output"
        }
        attached = [
            (net, maximum, reference, ground)
            for net, sheets, maximum, reference, ground in consumers
            if net in outputs and any(
                _connected_between_sheets(architecture, net, requirement.sheet, sheet)
                for sheet in sheets
            )
        ]
        unknown = {net for net, maximum, _reference, _ground in attached if maximum is None}
        if unknown:
            result.blocking.append(ResolutionDiagnostic(
                code="unverified_adc_input_range",
                requirement_id=requirement.id,
                sheet=requirement.sheet,
                message="An attached ADC has no reviewed analog input range.",
                evidence=sorted(unknown),
            ))
            continue
        incompatible_domains = {
            net for net, _maximum, reference, ground in attached
            if not reference or not ground or requirement.ports.get("vminus") != ground
        }
        if incompatible_domains:
            result.blocking.append(ResolutionDiagnostic(
                code="unqualified_analog_consumer_domain",
                requirement_id=requirement.id, sheet=requirement.sheet,
                message="Analog producer and ADC must share a reference ground.",
                evidence=sorted(incompatible_domains),
            ))
            continue
        bound = {net for net, _maximum, _reference, _ground in attached}
        if not bound:
            continue
        adc_maximum = min(value for _net, value, _reference, _ground in attached if value is not None)
        maximum = adc_maximum
        parameters = dict(requirement.parameters)
        if "consumer_input_max_v" in parameters:
            try:
                stated = float(parameters["consumer_input_max_v"])
            except (TypeError, ValueError):
                continue  # The original invalid lowerer parameter remains a refusal.
            if not math.isfinite(stated) or stated <= 0:
                result.blocking.append(ResolutionDiagnostic(
                    code="invalid_analog_consumer_limit",
                    requirement_id=requirement.id,
                    sheet=requirement.sheet,
                    message="The stated analog consumer limit must be finite and positive.",
                ))
                continue
            maximum = min(maximum, stated)
        parameters["consumer_input_max_v"] = maximum
        updated = requirement.model_copy(update={"parameters": parameters})
        result.requirements[index] = updated
        diagnostic = lowerer_contract_diagnostic(updated)
        if diagnostic is not None:
            message = diagnostic.message
            if (lowerer.lowerer_id == "temt6000-readout@1"
                    and parameters.get("analog_rail_v") == 3.3 and adc_maximum < 3.3):
                message += (
                    f" The 3.3 V light output cannot connect directly to this ADC "
                    f"(maximum {adc_maximum:g} V). Changing consumer_input_max_v does not lower "
                    "the physical voltage. If direct MCU ADC acquisition is not explicitly "
                    "required, the reviewed ads1115-i2c-adc@2 at 3.3 V is an offered alternative: "
                    "route the sensor only to its io0 analog input and read it from the MCU "
                    "over I2C, preserving its power, reference, pull-ups and firmware constraints. "
                    "Do not also leave the sensor tied to the MCU ADC, silently change an "
                    "explicit direct-ADC requirement, or claim unreviewed accuracy/sample rates."
                )
            result.blocking.append(ResolutionDiagnostic(
                code="unsupported_lowerer_contract",
                requirement_id=requirement.id,
                sheet=requirement.sheet,
                message=message,
                evidence=[
                    *diagnostic.evidence,
                    f"attached ADC maximum={adc_maximum:g} V; nets={sorted(bound)!r}",
                    f"actual_adc_input_max_v={adc_maximum:g}",
                    f"effective_input_limit_v={maximum:g}",
                ],
            ))
        result.assumptions.append(
            f"{requirement.id}: analog output constrained to the tightest reviewed/authored "
            f"input limit {maximum:g} V; explicit gain/range requirements retained (derived)"
        )


def _protected_motor_sources(
    architecture: Architecture,
    requirements: list[CircuitRequirement],
    recipes: tuple[RegisteredRecipe, ...],
) -> tuple[dict[str, CircuitRequirement], list[ResolutionDiagnostic]]:
    """Add reverse isolation only to a dedicated, qualified K78 motor branch."""
    protected = next(
        (row for row in recipes if row.definition.recipe == K7803M_REVERSE_BLOCKED_RECIPE),
        None,
    )
    if protected is None:
        return {}, []
    replacements: dict[str, CircuitRequirement] = {}
    diagnostics: list[ResolutionDiagnostic] = []
    for driver in requirements:
        matches = (
            [_recipe_for_exact(driver.exact_part, recipes)]
            if driver.exact_part else _family_recipes(driver.family, recipes)
        )
        if not any(row and row.definition.recipe == "drv8833-dual-motor@7" for row in matches):
            continue
        vm = driver.ports.get("vm")
        sources = [
            row for row in requirements
            if row.role == "regulator" and row.ports.get("output") == vm
        ] if vm else []
        k78 = [
            row for row in sources
            if (not row.exact_part or _identity(row.exact_part) == _identity("K7803M-1000R3"))
            and any(
                candidate.definition.recipe in {
                    K7803M_PRODUCTION_RECIPE, K7803M_REVERSE_BLOCKED_RECIPE,
                }
                for candidate in _family_recipes(row.family, recipes)
            )
        ]
        if not k78:
            continue
        source = k78[0]
        vin = architecture.rail_voltages.get(source.ports.get("input", ""))
        shared_logic = driver.ports.get("logic_vdd") == vm or any(
            row.role == "mcu_core" and row.ports.get("vdd") == vm
            for row in requirements
        )
        if (
            len(sources) != 1
            or architecture.rail_voltages.get(vm) != 3.3
            or vin is None or not 6.0 <= vin < 30.0
            or source.ports.get("gnd") != driver.ports.get("gnd")
            or shared_logic
        ):
            diagnostics.append(ResolutionDiagnostic(
                code="unqualified_motor_supply",
                requirement_id=driver.id,
                message=(
                    "The K7803 motor branch requires one dedicated 3.3 V source, "
                    "6 V <= input < 30 V and common ground; logic must remain on "
                    "a separate rail rather than be exposed to motor regeneration."
                ),
                evidence=[f"VM={vm}", f"VIN={vin}", f"shared_logic={shared_logic}"],
            ))
            continue
        replacements[source.id] = source.model_copy(update={"family": protected.definition.family})
    return replacements, diagnostics


def _analog_hall_requirement(
    requirement: CircuitRequirement, architecture: Architecture,
    result: ResolutionResult, definitions: dict[str, RecipeDefinition],
) -> bool:
    """Require typed analog intent or a selected, physically bound ADC contact."""
    interfaces = set(requirement.interfaces)
    if interfaces & {"digital", "digital_output", "gpio", "pulse", "hall-switch"}:
        return False
    if interfaces & {"adc", "analog", "analog_output"}:
        return True
    output = requirement.ports.get("out")
    if not output:
        return False
    for selection in result.selections:
        physical_nets, _reference, _ground = _reviewed_adc_contacts(
            selection, definitions[selection.recipe]
        )
        if output not in physical_nets and not any(
            allocation.net == output and allocation.capability == "adc"
            for allocation in selection.pin_allocations
        ):
            continue
        if any(
            peer.id in selection.requirement_ids and output in peer.ports.values()
            and _connected_between_sheets(architecture, output, requirement.sheet, peer.sheet)
            for peer in result.requirements
        ):
            return True
    return False


def _hall_supply_diagnostics(
    definition: RecipeDefinition,
    requirement: CircuitRequirement,
    architecture: Architecture,
    bindings: dict[str, str],
) -> list[ResolutionDiagnostic]:
    if definition.recipe != "ah49entr-g1-analog-hall@2":
        return []
    supply = architecture.rail_voltages.get(bindings.get("vdd", ""))
    ground = architecture.rail_voltages.get(bindings.get("gnd", ""))
    invalid = supply != 3.3 or ground != 0.0
    invalid |= bool(set(requirement.interfaces) & {"digital", "digital_output", "gpio", "pulse", "hall-switch"})
    invalid |= len({bindings.get(name) for name in ("vdd", "gnd", "out")}) != 3
    # Consumer function and domains are checked against physical selections
    # after all pin allocations, not against logical MCU port spelling.
    if not invalid:
        return []
    return [ResolutionDiagnostic(
        code="unqualified_hall_analog_domain",
        requirement_id=requirement.id,
        recipe=definition.recipe,
        message=(
            "The reviewed Hall acquisition profile requires distinct VDD/GND/OUT, "
            "an explicitly typed 3.3 V supply and 0 V ground, and MCU consumers "
            "on ADC ports in that same supply/reference domain."
        ),
        evidence=[f"{name}={net}" for name, net in sorted(bindings.items())],
    )]



def _hall_adc_diagnostics(
    result: ResolutionResult, definitions: dict[str, RecipeDefinition], architecture: Architecture,
) -> None:
    """Validate Hall consumers against their selected physical ADC contacts."""
    requirements = {row.id: row for row in result.requirements}
    for hall in result.selections:
        if hall.recipe != "ah49entr-g1-analog-hall@2":
            continue
        out = hall.port_bindings.get("out")
        for peer in result.selections:
            if peer is hall:
                continue
            if out is None or not any(
                _connected_between_sheets(architecture, out, left.sheet, right.sheet)
                for left in result.requirements
                if left.id in hall.requirement_ids and out in left.ports.values()
                for right in result.requirements
                if right.id in peer.requirement_ids and out in right.ports.values()
            ):
                continue
            definition = definitions[peer.recipe]
            owners = [requirements[key] for key in peer.requirement_ids if key in requirements]
            mcu_bound = any(row.role == "mcu_core" and out in row.ports.values() for row in owners)
            physical_nets, reference, ground = _reviewed_adc_contacts(peer, definition)
            ads_bound = out in physical_nets
            if not mcu_bound and not ads_bound:
                continue
            adc = ads_bound or any(
                row.net == out and row.capability == "adc" for row in peer.pin_allocations
            )
            same_domain = (
                (reference if ads_bound else peer.port_bindings.get("vdd")) == hall.port_bindings.get("vdd")
                and (ground if ads_bound else peer.port_bindings.get("gnd")) == hall.port_bindings.get("gnd")
            )
            if not adc or not same_domain:
                result.blocking.append(ResolutionDiagnostic(
                    code="unqualified_hall_analog_domain",
                    requirement_id=hall.requirement_ids[0],
                    recipe=hall.recipe,
                    message=(
                        "The Hall output requires a physically allocated ADC input "
                        "in the same supply and reference domain."
                    ),
                    evidence=[f"consumer={peer.instance}", f"net={out}",
                              f"adc={adc}", f"same_domain={same_domain}"],
                ))
                continue
            # The reviewed Hall contract specifies a ratiometric output but
            # does not establish a tighter magnetic-field-independent ceiling.
            # Conservatively require the consumer to tolerate the supply rail.
            supply_v = _bound_rail_voltage(architecture, hall.port_bindings.get("vdd"))
            if ads_bound:
                record = reviewed_part(definition.exact_part or "")
                contract = record.support_network.get("analog_input", {}) if record else {}
                reference_v = _bound_rail_voltage(architecture, reference)
                margin = contract.get("recommended_max_above_reference_v")
                minimum = contract.get("recommended_min_above_ground_v")
                maximum = (
                    reference_v + margin
                    if type(reference_v) in (int, float)
                    and type(margin) in (int, float)
                    and type(minimum) in (int, float) and minimum <= 0
                    else None
                )
            else:
                maximum = definition.parameter_defaults.get("consumer_input_max_v")
                stated = peer.parameters.get("consumer_input_max_v")
                if type(maximum) in (int, float) and type(stated) in (int, float):
                    maximum = min(maximum, stated)
            if (
                type(supply_v) not in (int, float)
                or type(maximum) not in (int, float)
                or not math.isfinite(maximum)
                or maximum < supply_v
            ):
                result.blocking.append(ResolutionDiagnostic(
                    code="unqualified_hall_analog_domain",
                    requirement_id=hall.requirement_ids[0],
                    recipe=hall.recipe,
                    message=(
                        "The Hall output's conservative supply-rail bound exceeds or lacks "
                        "the attached ADC's reviewed operating limit."
                    ),
                    evidence=[f"consumer={peer.instance}", f"net={out}",
                              f"hall_output_max_v={supply_v!r}",
                              f"adc_input_max_v={maximum!r}"],
                ))

def resolve_architecture_recipes(
    architecture: Architecture | dict,
    intent: dict | BaseModel | None = None,
    registry: Iterable[RegisteredRecipe] | None = None,
    *,
    allowed_maturities: frozenset[str] = frozenset({"production"}),
) -> ResolutionResult:
    """Resolve supported requirements stably; protected misses are blocking."""
    from kicraft.design.bench_power import BENCH_RECIPE, prepare_bench_power

    architecture_model = Architecture.model_validate(architecture)
    input_ranges = dict(required_input_voltage_ranges(architecture_model.obligations))
    range_owners = {}
    for requirement in architecture_model.requirements:
        for identifier, bounds in required_input_voltage_ranges(requirement.obligations):
            input_ranges[identifier] = bounds
            range_owners[identifier] = requirement
    if input_ranges:
        return ResolutionResult(blocking=[
            ResolutionDiagnostic(
                code="input_voltage_range_unqualified",
                requirement_id=owner.id if owner else None,
                sheet=owner.sheet if owner else None,
                message=input_voltage_range_unqualified(bounds),
                evidence=[f"obligation={identifier}"],
            )
            for identifier, bounds in input_ranges.items()
            for owner in (range_owners.get(identifier),)
        ], protected_identities=sorted(protected_identities()))
    architecture_model = prepare_bench_power(architecture_model, intent)
    architecture_model = architecture_model.model_copy(update={
        "recipe_selections": migrate_recipe_selections(architecture_model.recipe_selections),
    })
    intent_payload = (
        intent.model_dump(exclude_none=True)
        if isinstance(intent, BaseModel)
        else dict(intent or {})
    )
    # Retain exact user identities even when an older intent omitted classification.
    named_parts = list(intent_payload.get("named_parts") or [])
    supplied = {_identity(part) for part in named_parts}
    for token in named_part_tokens(
        [intent_payload.get("goal", ""), *(intent_payload.get("constraints") or [])]
    ).values():
        if _identity(token) not in supplied:
            named_parts.append(token)
            supplied.add(_identity(token))
    intent_payload["named_parts"] = named_parts
    recipes = tuple(registry) if registry is not None else registered_recipes()
    requirements, legacy_diagnostics = _legacy_requirements(
        architecture_model, intent_payload, recipes
    )
    result = ResolutionResult(
        blocking=list(legacy_diagnostics),
        protected_identities=sorted(protected_identities()),
    )
    used_ids = {row.id for row in requirements}
    # A typed architecture owns every core through its requirements. A sheet
    # can describe the MCU signals it exposes without carrying the chip.
    # Infer physical MCU instances from prose only in old sheet-only designs.
    legacy_mcu_sheets = (
        _named_mcu_sheets(architecture_model, recipes) if not architecture_model.requirements else {}
    )
    for sheet, recipe in legacy_mcu_sheets.items():
        if any(row.role == "mcu_core" and row.sheet == sheet for row in requirements):
            continue
        requirement_id = "auto_mcu_" + sheet.lower().replace(" ", "_")
        if requirement_id in used_ids:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="missing_mcu_requirement",
                    sheet=sheet,
                    message=f"named MCU on {sheet!r} needs an explicit mcu_core requirement with a unique id",
                )
            )
            continue
        requirements.append(
            CircuitRequirement(
                id=requirement_id,
                sheet=sheet,
                role="mcu_core",
                family=recipe.definition.family or "mcu",
                exact_part=recipe.definition.exact_part,
            )
        )
        used_ids.add(requirement_id)
    if (architecture_model.mcu_present or _named_mcu_required(intent_payload, recipes)) and not any(
        row.role == "mcu_core" for row in requirements
    ):
        result.blocking.append(
            ResolutionDiagnostic(
                code="missing_mcu_requirement",
                message=(
                    "The declared MCU or typed upstream MCU identity requires an explicit mcu_core "
                    "requirement on its implementing sheet; keep it model-owned when no verified recipe fits"
                ),
                evidence=[sheet.name for sheet in architecture_model.sheets],
            )
        )
    architecture_model = architecture_model.model_copy(update={"requirements": requirements})
    lowerers = {family: lowerer for lowerer in registered_lowerers() for family in lowerer.families}
    lowered: dict[str, LoweringArtifact] = {}
    for requirement in requirements:
        if _recipe_for_exact(requirement.exact_part, recipes) is not None and not (
            _fixed_lowerer_owns_part(requirement, lowerers, recipes)
        ):
            # An explicit reviewed construction is checked below as that
            # construction, not as a second builder sharing its family name.
            continue
        artifact, diagnostic = inspect_lowerer(requirement)
        if artifact is not None:
            lowered[requirement.id] = artifact
        if diagnostic is None:
            continue
        result.blocking.append(
            ResolutionDiagnostic(
                code="unsupported_lowerer_contract",
                requirement_id=requirement.id,
                sheet=requirement.sheet,
                message=diagnostic.message,
                evidence=diagnostic.evidence,
            )
        )
    user_named = [str(value) for value in intent_payload.get("named_parts") or []]
    for named in user_named:
        named_identity = _identity(named)
        named_is_concrete = reviewed_part(named) is not None
        selected = _recipe_for_exact(named, recipes) or _recipe_for_unique_family_prefix(
            named, recipes
        )
        if (
            selected is None
            and _looks_protected(named, recipes)
            and _looks_exact_variant(named)
            and not any(
                len(matches := _family_recipes(row.family, recipes)) == 1
                and any(
                    part.mpn and _identity(part.mpn) == named_identity
                    for part in matches[0].definition.parts
                )
                for row in requirements
            )
        ):
            result.blocking.append(
                ResolutionDiagnostic(
                    code="unsupported_protected_variant",
                    message=f"protected variant {named!r} has no verified recipe",
                    evidence=[named, *_registered_identity_choices(named, recipes)],
                )
            )
            continue
        if selected is None:
            # Unregistered parts remain model-owned, but an exact user token
            # still needs a typed owner rather than a mention in sheet prose.
            if not named_part_tokens([named]):
                continue
            owners = [
                row
                for row in requirements
                if _lowered_mpn_owns(named, lowered.get(row.id))
                or (
                    row.family not in lowerers
                    and (
                        matches_emitted_part(named, row.exact_part or row.family)
                        or (
                            # A typed architecture family owns the requested
                            # design block without pretending to be a BOM SKU.
                            row.exact_part is None
                            and is_part_family(named)
                            and _identity(row.family) == named_identity
                        )
                    )
                )
                or any(
                    selector.startswith(named_identity)
                    for recipe in _family_recipes(row.family, recipes)
                    for selector in _protected_selectors(recipe)
                )
                or any(
                    _identity(part.mpn or "") == _identity(named)
                    for recipe in _family_recipes(row.family, recipes)
                    for part in recipe.definition.parts
                )
            ]
        else:
            owners = [
                row
                for row in requirements
                if _lowered_mpn_owns(named, lowered.get(row.id))
                or (
                    row.family not in lowerers
                    and not named_is_concrete
                    and row.exact_part is not None
                    and matches_emitted_part(named, row.exact_part)
                )
                or (
                    row.family not in lowerers
                    and (
                        _recipe_for_exact(row.exact_part or row.family, recipes)
                        or _recipe_for_unique_family_prefix(row.exact_part or row.family, recipes)
                    )
                    == selected
                )
                or selected in _family_recipes(row.family, recipes)
                or any(
                    _identity(part.mpn or "") == _identity(named)
                    for recipe in _family_recipes(row.family, recipes)
                    for part in recipe.definition.parts
                )
            ]
        if not owners:
            choices = (
                [_recipe_requirement_choice(selected.definition)] if selected is not None else []
            )
            members = [
                part for part in accepted_part_identities(named)
                if matches_emitted_part(named, part)
            ]
            wrong_owners = [
                (row, actual, eligible)
                for row in requirements
                if (artifact := lowered.get(row.id)) is not None
                and (eligible := [
                    choice for choice in lowerers[row.family].reviewed_exact_parts
                    if matches_emitted_part(named, choice)
                ])
                and (actual := [
                    group.mpn for group in artifact.groups
                    if group.mpn in lowerers[row.family].reviewed_exact_parts
                ])
            ]
            if wrong_owners:
                result.blocking.extend(
                    ResolutionDiagnostic(
                        code="missing_recipe_requirement",
                        requirement_id=row.id,
                        sheet=row.sheet,
                        message=f"{row.id!r} emits {', '.join(actual)}, not requested {named!r}; "
                                f"eligible reviewed ordering code: {', '.join(eligible)}",
                        evidence=[named, *(f"actual_mpn={part}" for part in actual),
                                  *(f"eligible_reviewed_member={part}" for part in eligible)],
                    )
                    for row, actual, eligible in wrong_owners
                )
                continue
            result.blocking.append(
                ResolutionDiagnostic(
                    code="missing_recipe_requirement",
                    recipe=selected.definition.recipe if selected is not None else None,
                    message=f"named part {named!r} needs an explicit owning requirement and sheet",
                    evidence=[named, *choices, *(f"reviewed_member={part}" for part in members)],
                )
            )
    existing_by_requirement = {
        requirement_id: selection
        for selection in architecture_model.recipe_selections
        for requirement_id in selection.requirement_ids
    }
    output_nets: dict[str, list[str]] = defaultdict(list)

    motor_sources, motor_diagnostics = _protected_motor_sources(
        architecture_model, requirements, recipes
    )
    result.blocking.extend(motor_diagnostics)
    definitions = {recipe.definition.recipe: recipe.definition for recipe in recipes}

    def recipe_attempts() -> Iterator[tuple[CircuitRequirement, RegisteredRecipe | None]]:
        ordered = sorted(requirements, key=lambda item: (_identity(item.family) == "halleffect", item.id))
        for row in ordered:
            before = len(result.blocking)
            yield row, None
            if len(result.blocking) != before + 1 or row.role != "mcu_core":
                continue
            conflict = result.blocking[before]
            if (
                conflict.code not in {"unsatisfied_pin_capability", "unsupported_reset_control"}
                or conflict.recipe not in definitions
                or row.exact_part is not None
                or row.declared_interface is not None
                or row.id in existing_by_requirement
                or row.id in lowered
                # Pin evidence does not certify opaque restrictions.
                or intent_payload.get("constraints")
                or any(re.fullmatch(r"gpio[_-]?\d+", port, re.I) for port in row.ports)
                or any(
                    re.fullmatch(r"gpio[_-]?\d+", net.name, re.I)
                    and any(endpoint.sheet == row.sheet for endpoint in net.endpoints)
                    for net in architecture_model.inter_sheet_nets
                )
            ):
                continue
            preferred = definitions[conflict.recipe]
            preferred_parts = {_identity(part.mpn) for part in preferred.parts if part.mpn}
            if any(
                (
                    (exact := _recipe_for_exact(name, recipes)) is not None
                    and _identity(exact.definition.family) == _identity(row.family)
                )
                or _identity(name) in preferred_parts
                for name in user_named
            ):
                continue
            if "production" not in allowed_maturities:
                continue
            qualified = (
                candidate for candidate in _pin_recipe_alternatives(row.family, preferred, recipes)
                if _pin_candidate_preserves_obligations(row, candidate.definition)
            )
            inconclusive = None
            for index, candidate in enumerate(qualified):
                if index == _PIN_RECIPE_SEARCH_LIMIT:
                    inconclusive = ResolutionDiagnostic(
                        code="pin_allocation_inconclusive",
                        requirement_id=row.id,
                        recipe=preferred.recipe,
                        sheet=row.sheet,
                        message="Pin resource search reached its reviewed recipe candidate limit.",
                        evidence=[f"candidate_limit={_PIN_RECIPE_SEARCH_LIMIT}"],
                    )
                    break
                # Run the same qualification path. An alternate's diagnostics
                # are speculative until one passes or its search is inconclusive.
                attempt = len(result.blocking)
                yield row, candidate
                if len(result.blocking) == attempt:
                    del result.blocking[before]
                    inconclusive = None
                    break
                if inconclusive is None:
                    inconclusive = next(
                        (diagnostic for diagnostic in result.blocking[attempt:]
                         if diagnostic.code == "pin_allocation_inconclusive"),
                        None,
                    )
                del result.blocking[attempt:]
            if inconclusive is not None:
                result.blocking[before] = inconclusive

    for requirement, replacement in recipe_attempts():
        requirement = motor_sources.get(requirement.id, requirement)
        requirement, required_reset_controls = _complete_reset_control_peers(
            requirement, architecture_model, recipes
        )
        conflicting_mcus = [
            (net, peer.id)
            for net in required_reset_controls
            for peer in requirements
            if peer.id != requirement.id and peer.role == "mcu_core" and net in peer.ports.values()
        ]
        if conflicting_mcus:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="conflicting_reset_control_owner",
                    requirement_id=requirement.id,
                    message="Reset-biased control nets must have exactly one MCU owner.",
                    evidence=[f"{net}: {peer}" for net, peer in conflicting_mcus],
                )
            )
            continue
        family_matches = _family_recipes(requirement.family, recipes)
        if (
            _identity(requirement.family) == "halleffect"
            and not requirement.exact_part
            and not _analog_hall_requirement(requirement, architecture_model, result, definitions)
        ):
            family_matches = []
        sheet = next(
            (row for row in architecture_model.sheets if row.name == requirement.sheet),
            None,
        )
        requirement_context = _identity(
            " ".join(
                (
                    requirement.id,
                    requirement.family,
                    sheet.function if sheet is not None else "",
                    architecture_model.topologies.get(requirement.sheet, ""),
                )
            )
        )
        if not family_matches and requirement.role in {"mcu_core", "bus_interface"}:
            contextual_matches = [
                recipe
                for recipe in recipes
                if any(
                    len(selector) >= 4 and selector in requirement_context
                    for selector in _protected_selectors(recipe)
                )
            ]
            if len(contextual_matches) == 1:
                family_matches = contextual_matches
        user_exact = next(
            (
                recipe
                for named in user_named
                if (recipe := _recipe_for_exact(named, recipes)) is not None
                and recipe in family_matches
            ),
            None,
        )
        named_exact = next(
            (
                recipe
                for named in user_named
                if (recipe := _recipe_for_exact(named, recipes)) is not None
                and _is_mcu_recipe(recipe)
            ),
            None,
        )
        architecture_exact = _recipe_for_exact(
            requirement.exact_part, recipes
        ) or _recipe_for_unique_family_prefix(requirement.exact_part, recipes)
        if _fixed_lowerer_owns_part(requirement, lowerers, recipes):
            architecture_exact = None
        contained = _recipe_containing_exact_part(requirement, family_matches, architecture_exact)
        if (
            named_exact is not None
            and named_exact not in family_matches
            and requirement.role == "mcu_core"
            and not (
                contained is not None
                and architecture_exact == named_exact
                and _identity(contained.definition.family) == _identity(requirement.family)
                and any(
                    part.role == "mcu" and _identity(part.mpn) == _identity(requirement.exact_part)
                    for part in contained.definition.parts
                )
            )
            and not _lowered_mpn_owns(named_exact.definition.exact_part or "", lowered.get(requirement.id))
        ):
            result.blocking.append(
                ResolutionDiagnostic(
                    code="conflicting_exact_variant",
                    requirement_id=requirement.id,
                    message="user exact MCU part conflicts with architecture requirement family",
                    evidence=[
                        named_exact.definition.exact_part or named_exact.definition.recipe,
                        requirement.exact_part or requirement.family,
                    ],
                )
            )
            continue
        if user_exact and architecture_exact and user_exact != architecture_exact:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="conflicting_exact_variant",
                    requirement_id=requirement.id,
                    message="user and architecture exact parts select different recipes",
                    evidence=[
                        user_exact.definition.exact_part or user_exact.definition.recipe,
                        architecture_exact.definition.exact_part
                        or architecture_exact.definition.recipe,
                    ],
                )
            )
            continue
        if contained is not None:
            architecture_exact = contained
            if user_exact is not None and any(
                _identity(part.mpn) in {_identity(named) for named in user_named}
                for part in contained.definition.parts
                if part.mpn
            ):
                user_exact = contained
        selected = replacement or user_exact or architecture_exact
        artifact = lowered.get(requirement.id)
        lowerer_owns_exact = artifact is not None and any(
            group.mpn and _identity(group.mpn) == _identity(requirement.exact_part)
            for group in artifact.groups
        )
        assumption_rows: list[str] = []
        if replacement is not None:
            assumption_rows.append(
                f"{requirement.id}: selected {replacement.definition.exact_part} after the "
                "registered family default could not satisfy the required pin resources"
            )
        if (
            requirement.exact_part
            and selected is None
            and not lowerer_owns_exact
            and (family_matches or _looks_protected(requirement.exact_part, recipes))
        ):
            result.blocking.append(
                ResolutionDiagnostic(
                    code="unsupported_protected_variant",
                    requirement_id=requirement.id,
                    message=(
                        f"protected variant {requirement.exact_part!r} has no verified recipe"
                    ),
                    evidence=list(
                        dict.fromkeys(
                            [
                                requirement.exact_part,
                                *(
                                    _recipe_requirement_choice(row.definition)
                                    for row in family_matches
                                ),
                                *_registered_identity_choices(requirement.exact_part, recipes),
                            ]
                        )
                    ),
                )
            )
            continue
        if selected is None and family_matches:
            defaults = [recipe for recipe in family_matches if recipe.definition.default_for_family]
            if len(defaults) == 1:
                selected = defaults[0]
                assumption_rows.append(
                    f"{requirement.id}: selected {selected.definition.exact_part} as the registered family default"
                )
            elif len(family_matches) == 1:
                selected = family_matches[0]
                assumption_rows.append(
                    f"{requirement.id}: selected the only registered exact family variant"
                )
        if selected is None and required_reset_controls:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="unsupported_reset_control",
                    requirement_id=requirement.id,
                    message=(
                        "The MCU has no reviewed reset-bias profile for its externally "
                        "low-biased control outputs; select a qualified MCU or a separately "
                        "qualified control circuit."
                    ),
                    evidence=sorted(required_reset_controls),
                )
            )
            continue
        if selected is None:
            result.unresolved_requirements.append(requirement.id)
            continue
        existing_selection = existing_by_requirement.get(requirement.id)
        if (
            requirement.role == "mcu_core"
            and existing_selection is not None
            and existing_selection.recipe != selected.definition.recipe
            and existing_selection.recipe not in RP2040_RECIPE_IDS
            and (
                saved := next(
                    (row for row in _pin_recipe_alternatives(requirement.family, selected.definition, recipes)
                     if row.definition.recipe == existing_selection.recipe),
                    None,
                )
            ) is not None
        ):
            if user_exact is not None or requirement.exact_part is not None:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_saved_recipe_selection",
                    requirement_id=requirement.id,
                    recipe=existing_selection.recipe,
                    message="Saved MCU recipe conflicts with the required exact part.",
                ))
                continue
            selected = saved
            assumption_rows.clear()
        definition = selected.definition
        selected_exact_part = definition.exact_part
        if definition.recipe in {
            "esp32-s3-mini-1u-n4r2-minimal@2",
            "esp32-s3-mini-1u-n4r2-uart-minimal@2",
        }:
            requested = " ".join(str(value) for value in (
                intent_payload.get("goal", ""),
                *(intent_payload.get("constraints") or []),
                *(intent_payload.get("named_parts") or []),
                requirement.exact_part or "",
                *(obligation.model_dump_json() for obligation in requirement.obligations),
            ))
            memory = re.findall(r"\b(\d+)\s*[- ]?\s*(?:mi?b|mbytes?|megabytes?)\b", requested, re.I)
            radio = re.search(
                r"\b(?:wi[\s-]?fi|wireless|bluetooth|ble|pcb[\s-]*antenna|on[\s-]*board\s+antenna)\b",
                requested, re.I,
            )
            if radio or any(int(value) > 4 for value in memory):
                result.blocking.append(ResolutionDiagnostic(
                    code="s3u_requested_capability_unproven",
                    requirement_id=requirement.id,
                    recipe=definition.recipe,
                    message=(
                        "The S3-MINI-1U-N4R2 has 4 MB flash and no supplied external "
                        "antenna; it cannot silently satisfy larger memory or radio requirements."
                    ),
                    evidence=[requested],
                ))
                continue
        # Prefer a production-qualified UART construction for an otherwise
        # unconstrained module. Explicit recipe selections and USB contracts
        # retain their programming method and exact selected silicon.
        uart_variants = _ROM_UART_VARIANTS
        if existing_selection is not None and existing_selection.recipe in RP2040_RECIPE_IDS:
            if (existing_selection.recipe == RP2040_PINNED_RECIPE
                    and definition.recipe == RP2040_ACTIVE_RECIPE):
                # The active exact-part match protects the silicon identity, but
                # an already committed instance retains its versioned geometry.
                definition = get_recipe(RP2040_PINNED_RECIPE)
                definitions[definition.recipe] = definition
            if definition.recipe != existing_selection.recipe:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_saved_recipe_selection",
                    requirement_id=requirement.id,
                    recipe=existing_selection.recipe,
                    message="saved RP2040 selection conflicts with the requirement's selected recipe",
                ))
                continue
            if (
                set(existing_selection.sheets) != set(definition.required_sheet_roles)
                or existing_selection.sheets.get("mcu") != requirement.sheet
            ):
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_saved_recipe_selection",
                    requirement_id=requirement.id,
                    recipe=existing_selection.recipe,
                    message="saved RP2040 sheet ownership conflicts with the requirement",
                ))
                continue
            if "usb" in requirement.parameters:
                legacy_parameters = dict(requirement.parameters)
                legacy_usb = legacy_parameters.pop("usb")
                legacy_programming = legacy_parameters.get("programming", "bootsel")
                if (
                    legacy_usb is not True
                    or legacy_programming != "bootsel"
                    or legacy_parameters.get("native_usb", True) is not True
                ):
                    result.blocking.append(ResolutionDiagnostic(
                        code="conflicting_saved_recipe_selection",
                        requirement_id=requirement.id,
                        recipe=existing_selection.recipe,
                        message="legacy RP2040 requirement contradicts USB BOOTSEL programming",
                    ))
                    continue
                legacy_parameters["native_usb"] = True
                if "programming" in legacy_parameters:
                    legacy_parameters["programming"] = "native_usb"
                requirement = requirement.model_copy(update={"parameters": legacy_parameters})
            conflicts = [
                name for name, value in existing_selection.parameters.items()
                if name in requirement.parameters and requirement.parameters[name] != value
            ] + [
                name for name, value in existing_selection.port_bindings.items()
                if name in requirement.ports and requirement.ports[name] != value
            ]
            if conflicts:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_saved_recipe_selection",
                    requirement_id=requirement.id,
                    recipe=existing_selection.recipe,
                    message=f"saved recipe selection conflicts with requirement fields: {sorted(conflicts)}",
                ))
                continue
            requirement = requirement.model_copy(update={
                "parameters": {**existing_selection.parameters, **requirement.parameters},
                "ports": {**existing_selection.port_bindings, **requirement.ports},
            })
        variant = _rom_uart_variant_for(definition, recipes)
        uart_recipe = variant.definition.recipe if variant is not None else None
        explicit_uart = existing_selection is not None and existing_selection.recipe == uart_recipe
        direct_uart = definition.recipe in uart_variants.values()
        if direct_uart:
            usb_bindings, _ = _port_bindings(definition, requirement, architecture_model)
            usb_required = (
                {"usb_dm", "usb_dp"} & (
                    set(requirement.ports) | set(usb_bindings)
                    | set(existing_selection.port_bindings if existing_selection is not None else ())
                )
                or "usb_device" in requirement.interfaces
                or requirement.parameters.get("native_usb") is True
                or requirement.parameters.get("programming") == "native_usb"
            )
            if usb_required:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_programming_contract",
                    requirement_id=requirement.id,
                    recipe=definition.recipe,
                    message="A ROM-UART recipe cannot satisfy a native USB programming or USB port contract.",
                ))
                continue
        default_uart = (
            replacement is None
            and existing_selection is None
            and variant is not None
            and variant.definition.maturity == "production"
        )
        if variant is not None and (explicit_uart or default_uart):
            usb_bindings, _ = _port_bindings(definition, requirement, architecture_model)
            usb_required = (
                {"usb_dm", "usb_dp"} & (
                    set(requirement.ports) | set(usb_bindings)
                    | set(existing_selection.port_bindings if existing_selection is not None else ())
                )
                or "usb_device" in requirement.interfaces
                or requirement.parameters.get("native_usb") is True
                or requirement.parameters.get("programming") == "native_usb"
            )
            if usb_required and explicit_uart:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_programming_contract",
                    requirement_id=requirement.id,
                    recipe=existing_selection.recipe,
                    message="A ROM-UART recipe cannot satisfy a native USB programming or USB port contract.",
                ))
                continue
            if not usb_required:
                selected = variant
                definition = variant.definition
        # The same ordering code is sold by UMW and ST.  A named UMW device
        # cannot be fulfilled by this recipe's physically distinct ST bundle.
        if definition.recipe in {"usb-c-usb2-device@2", "ch340c-usb-uart@2", "cp2102n-usb-uart@2"}:
            requested = " ".join(
                str(value) for value in (
                    intent_payload.get("goal", ""),
                    *(intent_payload.get("constraints") or []),
                    *(intent_payload.get("named_parts") or []),
                    requirement.exact_part or "",
                )
            )
            if re.search(r"\bC2687116\b", requested, re.I) or (
                re.search(r"\bUMW\b", requested, re.I)
                and re.search(r"USBLC6[\s-]*2SC6", requested, re.I)
            ):
                result.blocking.append(
                    ResolutionDiagnostic(
                        code="unsupported_protected_variant",
                        requirement_id=requirement.id,
                        message="UMW USBLC6-2SC6 cannot be substituted by the ST USB protection bundle",
                        evidence=["UMW USBLC6-2SC6 C2687116", definition.recipe],
                    )
                )
                continue
        bench_scope = architecture_model.bench_power_contract
        review_admitted = (definition.recipe == BENCH_RECIPE and bench_scope is not None
                           and bench_scope.converter_requirement == requirement.id)
        if definition.maturity not in allowed_maturities and not review_admitted:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="protected_recipe_unavailable",
                    requirement_id=requirement.id,
                    message=(
                        f"recipe {definition.recipe} maturity {definition.maturity!r} "
                        "is disabled in this execution context"
                    ),
                    evidence=[definition.recipe, definition.maturity],
                )
            )
            continue
        result.blocking.extend(_converter_compatibility_diagnostics(
            definition, requirement, architecture_model, recipes, user_named
        ))
        current_diagnostics = _power_output_current_diagnostics(definition, requirement)
        if current_diagnostics:
            result.blocking.extend(current_diagnostics)
            continue
        requirement, programming_diagnostics = _complete_typed_uart_peer(
            definition, requirement, architecture_model, recipes
        )
        domain_diagnostics = _ch340c_esp32_domain_diagnostics(
            definition, requirement, architecture_model, recipes
        )
        if programming_diagnostics or domain_diagnostics:
            result.blocking.extend([*programming_diagnostics, *domain_diagnostics])
            continue
        requirement, supply_diagnostics = _complete_ch340c_supply_mode(
            definition, requirement, architecture_model
        )
        if supply_diagnostics:
            result.blocking.extend(supply_diagnostics)
            continue
        parameters = {
            **definition.parameter_defaults,
            **{
                name: requirement.parameters[name]
                for name in definition.parameter_defaults
                if name in requirement.parameters
            },
        }
        invalid_parameters = [
            name
            for name, choices in definition.allowed_parameters.items()
            if parameters.get(name) not in choices
        ]
        if invalid_parameters:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="conflicting_recipe_parameter",
                    requirement_id=requirement.id,
                    recipe=definition.recipe,
                    sheet=requirement.sheet,
                    message=f"recipe {definition.recipe} has unsupported parameter values: {invalid_parameters}",
                    evidence=[
                        f"{name}={parameters.get(name)!r}; allowed={definition.allowed_parameters[name]!r}"
                        for name in invalid_parameters
                    ],
                )
            )
            continue
        for name, value in definition.parameter_defaults.items():
            if name not in requirement.parameters:
                assumption_rows.append(
                    f"{requirement.id}: {name}={value!r} from registered circuit recipe"
                )
        if "native_usb" in definition.parameter_defaults and "usb_device" in requirement.interfaces:
            if requirement.parameters.get("native_usb") is False:
                result.blocking.append(
                    ResolutionDiagnostic(
                        code="conflicting_recipe_parameter",
                        requirement_id=requirement.id,
                        message="native_usb=False conflicts with required usb_device interface",
                        evidence=["native_usb", "usb_device"],
                    )
                )
                continue
            parameters["native_usb"] = True
        if definition.recipe in RP2040_RECIPE_IDS:
            try:
                definition = effective_rp2040_definition(definition, parameters, requirement.ports)
            except ValueError as exc:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_recipe_parameter",
                    requirement_id=requirement.id, recipe=definition.recipe,
                    sheet=requirement.sheet, message=str(exc),
                ))
                continue
        if requirement.role == "mcu_core" and definition.allocatable_pins:
            available_gpios = {
                pin.gpio
                for pin in definition.allocatable_pins
                if pin.gpio is not None and not pin.reserved
            }
            invalid_gpios = sorted(
                net.name
                for net in architecture_model.inter_sheet_nets
                if (match := re.fullmatch(r"GPIO[_-]?(\d+)", net.name, re.IGNORECASE))
                and int(match.group(1)) not in available_gpios
                and any(endpoint.sheet == requirement.sheet for endpoint in net.endpoints)
            )
            if invalid_gpios:
                result.blocking.append(
                    ResolutionDiagnostic(
                        code="unavailable_recipe_gpio",
                        requirement_id=requirement.id,
                        recipe=definition.recipe,
                        sheet=requirement.sheet,
                        message=(
                            f"requirement {requirement.id!r}, recipe {definition.recipe}, "
                            f"sheet {requirement.sheet!r}: GPIO contracts {invalid_gpios} "
                            "have no allocatable recipe pin; the reviewed allocatable GPIO set is "
                            f"{sorted(available_gpios)}. Correct ranges and typed peer pin bindings "
                            "to that set, or repair the device/interface choice if more signals "
                            "are required; do not silently drop required nets"
                        ),
                        evidence=[
                            *invalid_gpios,
                            "allocatable_gpios=" + ",".join(map(str, sorted(available_gpios))),
                        ],
                    )
                )
                continue
            inferred_ports = dict(requirement.ports)
            for net in architecture_model.inter_sheet_nets:
                match = re.fullmatch(r"GPIO[_-]?(\d+)", net.name, re.IGNORECASE)
                if (
                    match is not None
                    and int(match.group(1)) in available_gpios
                    and sum(
                        peer.role == "mcu_core"
                        and any(endpoint.sheet == peer.sheet for endpoint in net.endpoints)
                        for peer in requirements
                    ) == 1
                    and any(endpoint.sheet == requirement.sheet for endpoint in net.endpoints)
                ):
                    inferred_ports.setdefault(f"gpio{match.group(1)}", net.name)
            requirement = requirement.model_copy(update={"ports": inferred_ports})
        requirement, required_capabilities = _complete_typed_mcu_interfaces(
            requirement, architecture_model, recipes
        )
        requirement, required_reset_controls = _complete_reset_control_peers(
            requirement, architecture_model, recipes
        )
        conflicting_mcus = [
            (net, peer.id)
            for net in required_reset_controls
            for peer in requirements
            if peer.id != requirement.id and peer.role == "mcu_core" and net in peer.ports.values()
        ]
        if conflicting_mcus:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="conflicting_reset_control_owner",
                    requirement_id=requirement.id,
                    message="Reset-biased control nets must have exactly one MCU owner.",
                    evidence=[f"{net}: {peer}" for net, peer in conflicting_mcus],
                )
            )
            continue
        if "can_controller" in requirement.interfaces and parameters.get("can_remap"):
            assumption_rows.append(
                f"{requirement.id}: firmware must enable CAN remap {parameters['can_remap']}"
            )
        canonical_ports: dict[str, str] = {}
        alias_conflict = False
        for port, net in requirement.ports.items():
            canonical = canonical_fixed_i2c_port(definition, port)
            previous = canonical_ports.setdefault(canonical, net)
            if previous != net:
                result.blocking.append(ResolutionDiagnostic(
                    code="conflicting_interface_port",
                    requirement_id=requirement.id,
                    sheet=requirement.sheet,
                    recipe=definition.recipe,
                    message=f"I2C aliases for {canonical!r} select different nets {previous!r}, {net!r}",
                ))
                alias_conflict = True
                break
        if alias_conflict:
            continue
        if canonical_ports != requirement.ports:
            requirement = requirement.model_copy(update={"ports": canonical_ports})
        bindings, port_diagnostics = _port_bindings(definition, requirement, architecture_model)
        hall_diagnostics = _hall_supply_diagnostics(
            definition, requirement, architecture_model, bindings
        )
        if hall_diagnostics:
            result.blocking.extend(hall_diagnostics)
            continue
        mcu_supply_diagnostics = _mcu_core_supply_diagnostics(
            definition, requirement, architecture_model, bindings, parameters
        )
        if mcu_supply_diagnostics:
            result.blocking.extend(mcu_supply_diagnostics)
            continue
        if "auto_reset" in definition.parameter_defaults:
            programming = {
                name: bindings[name] for name in _PROGRAMMING_PEER_PORTS if name in bindings
            }
            incomplete = parameters["auto_reset"] and len(programming) != len(
                _PROGRAMMING_PEER_PORTS
            )
            disabled = not parameters["auto_reset"] and {"dtr_n", "rts_n"} & programming.keys()
            aliased = len(set(programming.values())) != len(programming)
            if incomplete or disabled or aliased:
                result.blocking.append(
                    ResolutionDiagnostic(
                        code="conflicting_programming_contract",
                        requirement_id=requirement.id,
                        recipe=definition.recipe,
                        sheet=requirement.sheet,
                        message=(
                            "Automatic reset requires auto_reset=True and four distinct typed "
                            "uart_tx, uart_rx, dtr_n, rts_n bindings; incomplete or aliased controls "
                            "cannot be wired directly to EN/BOOT or allocated to GPIO."
                        ),
                        evidence=[f"{name}={net}" for name, net in sorted(programming.items())],
                    )
                )
                continue
        if (
            "native_usb" in definition.parameter_defaults
            and {"usb_dm", "usb_dp"} <= set(bindings)
            and parameters.get("native_usb") is not False
        ):
            parameters["native_usb"] = True
        rp2040_diagnostics = _rp2040_mode_diagnostics(
            definition, requirement, parameters, bindings
        )
        if port_diagnostics or rp2040_diagnostics:
            result.blocking.extend([*port_diagnostics, *rp2040_diagnostics])
            continue
        existing = existing_by_requirement.get(requirement.id)
        effective_requirement = requirement.model_copy(
            update={"ports": {**requirement.ports, **bindings}}
        )
        parameters, allocation_requirement, internal_i2c_pads = _mcu_expansion_plan(
            definition, effective_requirement, parameters
        )
        if "uart" in requirement.interfaces:
            # A proved fixed UART already implements this interface. Only an
            # additional application tx/rx contract needs allocatable MCU pins.
            uart_ports = (
                ("uart_tx", "uart_rx")
                if requirement.role == "mcu_core" and not {"tx", "rx"} & requirement.ports.keys()
                else ("tx", "rx")
            )
            fixed_directions = {port.name: port.direction for port in definition.ports}
            if (
                all(
                    name in bindings and fixed_directions.get(name) == direction
                    for name, direction in zip(uart_ports, ("output", "input"), strict=True)
                )
                and bindings[uart_ports[0]] != bindings[uart_ports[1]]
                and not any(
                    endpoint.direction in {"input", "output"}
                    and endpoint.direction != fixed_directions[name]
                    for name in uart_ports
                    for net in architecture_model.inter_sheet_nets
                    if net.name == bindings[name]
                    for endpoint in net.endpoints
                    if endpoint.sheet == requirement.sheet
                )
            ):
                allocation_requirement = allocation_requirement.model_copy(
                    update={
                        "interfaces": [
                            name for name in allocation_requirement.interfaces if name != "uart"
                        ]
                    }
                )
        try:
            allocation_definition = definition
            if internal_i2c_pads:
                allocation_definition = definition.model_copy(update={
                    "allocatable_pins": tuple(
                        pin.model_copy(update={"reserved": True}) if pin.pin in internal_i2c_pads else pin
                        for pin in definition.allocatable_pins
                    ),
                })
            allocations = allocate_requirement_pins(
                allocation_definition,
                allocation_requirement,
                existing=(existing.pin_allocations if existing is not None else None),
                # CAN retains its endpoint-contract diagnostics; direct pads
                # additionally strengthen generic input allocation requests.
                required_capabilities={
                    net: capability
                    for net, capability in required_capabilities.items()
                    if capability in {"touch", "adc"}
                },
                required_reset_controls=required_reset_controls,
            )
        except PinAllocationError as exc:
            result.blocking.append(
                ResolutionDiagnostic(
                    code=exc.code,
                    requirement_id=requirement.id,
                    recipe=definition.recipe,
                    sheet=requirement.sheet,
                    message=str(exc),
                    evidence=exc.evidence
                    + [
                        value
                        for value in (exc.capability, str(exc.count) if exc.count else None)
                        if value
                    ],
                )
            )
            continue
        endpoint_diagnostics = _unowned_endpoint_diagnostics(
            definition,
            requirement,
            architecture_model,
            bindings,
            {allocation.net: allocation.capability for allocation in allocations},
            required_capabilities,
        )
        if endpoint_diagnostics:
            result.blocking.extend(endpoint_diagnostics)
            continue
        edge_companion = _recipe_edge_companion(
            definition,
            requirement,
            requirements,
            frozenset(existing_by_requirement),
        )
        sheet_map = {role: requirement.sheet for role in definition.required_sheet_roles}
        selection_requirement_ids = [requirement.id]
        if existing is not None and existing.recipe in RP2040_RECIPE_IDS:
            sheet_map = dict(existing.sheets)
            if requirement.role == "mcu_core" and definition.edges:
                selection_requirement_ids.extend(
                    row.id for row in requirements
                    if row.id in existing.requirement_ids
                    and row.id != requirement.id
                    and row.compiler_origin == "edge_connector"
                )
        if edge_companion is not None:
            edge_sheet_role, companion = edge_companion
            sheet_map[edge_sheet_role] = companion.sheet
            selection_requirement_ids.append(companion.id)
        selection = RecipeSelection(
            recipe=definition.recipe,
            instance=(existing.instance if existing is not None else requirement.id),
            sheets=sheet_map,
            parameters=parameters,
            port_bindings=bindings,
            requirement_ids=selection_requirement_ids,
            pin_allocations=allocations,
        )
        result.selections.append(selection)
        exact_part = definition.exact_part or selected_exact_part or requirement.exact_part
        if exact_part is not None:
            result.exact_parts[requirement.id] = exact_part
        result.assumptions.extend(assumption_rows)
        result.records.append(
            RecipeResolutionRecord(
                requirement_id=requirement.id,
                recipe=definition.recipe,
                exact_part=exact_part or definition.recipe,
                assumptions=assumption_rows,
            )
        )
        # Keep the selected converter's actual output in the canonical requirement.  The recipe
        # selection already carries all defaults, but conversion-obligation acceptance must compare
        # its output against the original request after resolution.
        resolved_parameters = dict(requirement.parameters)
        if "output_voltage" in parameters:
            resolved_parameters["output_voltage"] = parameters["output_voltage"]
        result.requirements.append(
            requirement.model_copy(
                update={
                    "exact_part": exact_part,
                    "family": (
                        definition.family or requirement.family
                        if _recipe_for_exact(requirement.family, recipes) is not None
                        else requirement.family
                    ),
                    "parameters": resolved_parameters,
                    "ports": {**requirement.ports, **bindings},
                    "declared_interface": (
                        None if definition.recipe == "ah49entr-g1-analog-hall@2"
                        else requirement.declared_interface
                    ),
                }
            )
        )
    _coalesce_mcu_support_requirements(result, requirements, definitions)
    # Resolved legacy drafts need the same single termination pair as intent-built designs.
    series_owners = {
        (row.port_bindings["usb_dm"], row.port_bindings["usb_dp"]): row.recipe
        for row in result.selections
        if row.recipe in MCU_OWNED_USB_SERIES_RECIPES
        and row.parameters.get("native_usb") is True
        and {"usb_dm", "usb_dp"} <= row.port_bindings.keys()
    }
    requirements_by_id = {row.id: row for row in requirements}
    for index, selection in enumerate(result.selections):
        if selection.recipe != "usb-c-usb2-device@2":
            continue
        pair = (selection.port_bindings.get("usb_dm"), selection.port_bindings.get("usb_dp"))
        owner = series_owners.get(pair)
        if not owner:
            continue
        requirement = requirements_by_id[selection.requirement_ids[0]]
        if requirement.parameters.get("series_resistors") is True:
            result.blocking.append(ResolutionDiagnostic(
                code="conflicting_recipe_parameter",
                requirement_id=requirement.id,
                recipe=selection.recipe,
                message=f"{owner} already owns USB termination; connector series_resistors=True would duplicate it",
            ))
            continue
        result.selections[index] = selection.model_copy(update={
            "parameters": {**selection.parameters, "series_resistors": False},
        })
        for position, resolved_requirement in enumerate(result.requirements):
            if resolved_requirement.id == requirement.id:
                result.requirements[position] = resolved_requirement.model_copy(update={
                    "parameters": {**resolved_requirement.parameters, "series_resistors": False},
                })
                break
        result.assumptions.append(
            f"{requirement.id}: connector USB series pair omitted because {owner} owns it"
        )
    # A USB-UART bridge is itself the one device-side USB PHY.  Native-USB MCU
    # pins may still implement UART programming, but MUST NOT share the bridge's
    # physical D+/D- pair: that would place two PHYs on one receptacle.
    bridge_phys = [
        selection
        for selection in result.selections
        if definitions[selection.recipe].exact_part in {"CH340C", "CP2102N"}
        and {"usb_dp", "usb_dm"}.intersection(selection.port_bindings)
    ]
    native_phys = [
        selection
        for selection in result.selections
        if "mcu" in definitions[selection.recipe].required_sheet_roles
        and {"usb_dp", "usb_dm"} <= set(selection.port_bindings)
    ]
    for bridge in bridge_phys:
        bridge_pair = (
            bridge.port_bindings.get("usb_dp"),
            bridge.port_bindings.get("usb_dm"),
        )
        for mcu in native_phys:
            shared = {net for net in bridge_pair if net}.intersection(
                (mcu.port_bindings["usb_dp"], mcu.port_bindings["usb_dm"])
            )
            if not shared:
                continue
            result.blocking.append(
                ResolutionDiagnostic(
                    code="usb_two_phy_pair",
                    requirement_id=bridge.requirement_ids[0] if bridge.requirement_ids else None,
                    recipe=bridge.recipe,
                    message=(
                        f"USB-UART bridge {bridge.instance!r} and native-USB MCU {mcu.instance!r} "
                        f"share USB data conductors {sorted(shared)!r}. Bind bridge UART to the MCU and "
                        "leave the MCU native USB PHY off this receptacle; do not erase either identity."
                    ),
                    evidence=[
                        f"bridge={bridge.recipe}:{bridge.instance}",
                        f"mcu={mcu.recipe}:{mcu.instance}",
                        f"usb_dp={bridge_pair[0]}",
                        f"usb_dm={bridge_pair[1]}",
                    ],
                )
            )

    # Each complete device recipe owns a physical receptacle. Two device-side
    # sockets cannot share data wires or directly parallel their host supplies.
    usb_devices = [
        selection
        for selection in result.selections
        if "vbus" in selection.port_bindings
        and any(
            (record := physical_inventory_record(
                mpn=group.mpn, symbol=group.symbol, footprint=group.footprint
            )) is not None
            and "usb-c-receptacle" in record.physical_features
            for group in definitions[selection.recipe].parts
        )
    ]
    for index, left in enumerate(usb_devices):
        for right in usb_devices[index + 1:]:
            left_data = {
                left.port_bindings[port] for port in ("usb_dp", "usb_dm")
                if port in left.port_bindings
            }
            right_data = {
                right.port_bindings[port] for port in ("usb_dp", "usb_dm")
                if port in right.port_bindings
            }
            shared_data = left_data & right_data
            shared_vbus = left.port_bindings["vbus"] == right.port_bindings["vbus"]
            if shared_data or shared_vbus:
                result.blocking.append(ResolutionDiagnostic(
                    code="usb_receptacle_ownership_collision",
                    requirement_id=right.requirement_ids[0] if right.requirement_ids else None,
                    recipe=right.recipe,
                    message=(
                        f"{left.instance!r} and {right.instance!r} each already own a USB-C "
                        "receptacle. Do not add a duplicate connector to an integrated bridge; "
                        "distinct USB interfaces need separate data pairs and separate VBUS "
                        "nets, with an explicit reviewed power-selection circuit if combined."
                    ),
                    evidence=[
                        f"shared_data={sorted(shared_data)!r}",
                        f"shared_vbus={left.port_bindings['vbus']!r}" if shared_vbus else "VBUS separate",
                    ],
                ))

    for selection in result.selections:
        for port in definitions[selection.recipe].ports:
            if port.direction == "output" and port.name in selection.port_bindings:
                output_nets[selection.port_bindings[port.name]].append(selection.instance)
    for net, owners in sorted(output_nets.items()):
        if len(owners) > 1:
            result.blocking.append(
                ResolutionDiagnostic(
                    code="recipe_output_port_collision",
                    message=f"multiple output-only recipe ports bind net {net!r}",
                    evidence=owners,
                )
            )
    result.selections.sort(key=lambda selection: (selection.recipe, selection.instance))
    resolved_requirements = {row.id: row for row in result.requirements}
    result.requirements = [resolved_requirements.get(row.id, row) for row in requirements]
    _hall_adc_diagnostics(result, definitions, architecture_model)
    _bind_analog_adc_limits(result, definitions, architecture_model)
    _temt_ads_performance_diagnostics(result, definitions, architecture_model)
    _external_adc_contracts(
        result, definitions, architecture_model.external_adc_contracts, architecture_model.power_nets,
    )
    result.records.sort(key=lambda record: record.requirement_id)
    selected_requirement_ids = {
        requirement_id
        for selection in result.selections
        for requirement_id in selection.requirement_ids
    }
    result.unresolved_requirements = sorted(
        set(result.unresolved_requirements) - selected_requirement_ids
    )
    # The same deviation note can be raised by the named-part pass and the
    # requirement pass; assumptions are a set-like ledger, not a log.
    result.assumptions = list(dict.fromkeys(result.assumptions))
    result.blocking.sort(
        key=lambda diagnostic: (
            diagnostic.code != "recipe_signal_in_power_nets",
            diagnostic.code,
            diagnostic.requirement_id or "",
        )
    )
    return result


def apply_architecture_recipe_resolution(
    architecture: Architecture | dict,
    intent: dict | BaseModel | None = None,
    *,
    allowed_maturities: frozenset[str] = frozenset({"production"}),
) -> Architecture:
    from kicraft.design.bench_power import prepare_bench_power

    architecture_model = prepare_bench_power(Architecture.model_validate(architecture), intent)
    result = resolve_architecture_recipes(
        architecture_model,
        intent,
        allowed_maturities=allowed_maturities,
    )
    if result.blocking:
        raise RecipeResolutionError(result.blocking)
    requirements = result.requirements
    verified_hall_ids = {
        key for selection in result.selections
        if selection.recipe == "ah49entr-g1-analog-hall@2"
        for key in selection.requirement_ids
    }
    from kicraft.design.qwiic import derive_qwiic_contracts

    resolved = architecture_model.model_copy(
        update={
            "mcu_present": architecture_model.mcu_present
            or any(row.role == "mcu_core" for row in requirements),
            "requirements": requirements,
            "recipe_selections": result.selections,
            "external_adc_contracts": result.external_adc_contracts,
            "recipe_resolution": result.records,
            "unresolved_requirement_ids": result.unresolved_requirements,
            "protected_identities": result.protected_identities,
            "declared_interfaces": [
                key for key in architecture_model.declared_interfaces if key not in verified_hall_ids
            ],
            "assumptions": list(
                dict.fromkeys([*architecture_model.assumptions, *result.assumptions])
            ),
        }
    )
    return derive_qwiic_contracts(resolved)
