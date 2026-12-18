"""The architecture stage's intent-shaped slot, and its deterministic derivation.

See `docs/plans/architecture-constructive-slot-2026-09-14.md`. The slot used to ask the model for
derived data: canonical net names, `requirements[].ports` values that had to equal those names, an
endpoint list per declared net, rail nets, and the connector exposure a signal needs. Every one of
those is a *consequence* of design intent, so the model now states only the intent and the compiler
derives the rest here:

  sheets[]        physical sheets (the model: there is no other source)
  requirements[]  the part per sheet: family, exact part, parameters, supply rail, and -- only for a
                  part with no curated recipe -- the interface the model claims it has
  signals[]       one entry per named application signal: source port, peer port(s), or `edge:`
  power.rails{}   rail name -> voltage, and the port that generates it

`derive_architecture` produces the canonical `Architecture` the rest of the pipeline already
consumes, shaped like a hand-written valid slot, so no downstream consumer changes. It refuses,
once and by name, only what it cannot derive from: an uncurated part whose interface nobody stated,
a port key that does not exist, a rail no part generates. Everything else -- net names, port
bindings, inter-sheet endpoints and directions, rail nets, board-edge connectors -- is written
once, here.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .analog_conditioner import conditioner_channel_count, conditioner_sensor_type
from .lowering import (
    DEFAULT_MOMENTARY_BUTTON,
    SPI_HEADER_PROTOCOL,
    _header_contact_bounds,
    _stated_contact_count,
    RegisteredLowerer,
    lowerer_contract_diagnostic,
    lowerer_canonical_port_name,
    lowerer_port_direction,
    lowerer_supports_external_interface,
    registered_lowerers,
    requires_power_output_header,
)
from .models import (
    SHEET_NAME_RE,
    SHEET_STEM_RE,
    Architecture,
    ArchitectureAdvisory,
    CircuitRequirement,
    CircuitRole,
    DeclaredInterfaceClaim,
    DeclaredInterfacePort,
    QuantitativeObligation,
    RequirementObligation,
    InterSheetNet,
    Sheet,
    PowerOutputHeaderContract,
    SheetPin,
    is_power_or_ground_name,
    obligation_requires_requirement_owner,
)
from .part_identity import class_key
from .power_range import input_voltage_range_unqualified, required_input_voltage_ranges
from .recipe_versions import MCU_OWNED_USB_SERIES_RECIPES
from .recipes.actuator_interfaces import A4988_COIL_PORTS, A4988_MODE_PORTS, STEPPER_MOTOR_OUTPUT_PROTOCOL
from .recipes.models import RegisteredRecipe
from .recipes.pin_allocator import (
    FIXED_INTERFACES, allocatable_capability_counts, canonical_fixed_i2c_port,
    reviewed_fixed_spi_pads, spi_controller_nets,
)
from kicraft.form_factors import get_template
from .recipes.wave_b_power import TPS54331_3V3_SHUNT_CONTROLS
from .recipes.registry import registered_recipes
from .recipes.resolver import (
    _PORT_ALIASES,
    _family_recipes,
    _fixed_lowerer_owns_part,
    _net_identity,
    _pin_recipe_alternatives,
    _recipe_containing_exact_part,
    _recipe_for_exact,
    _rom_uart_variant_for,
    qualified_converter_alternatives,
)
from .synthesis.board_features import (
    PROTOTYPING_AREA_FEATURE,
    PROTOTYPING_AREA_OBLIGATION_ID,
    has_prototyping_area,
    prototyping_area_requested,
)

EDGE_PREFIX = "edge:"
"""Signals whose peer is off the board: `"to": "edge:LED_STRING"`."""

GND_NET = "GND"

# The board fabricated from a `fabrication` obligation is a pad field, a thing no component
# class names and no pin draws a net through. Its whole shape is determined by the obligation,
# so the derivation writes the sheet, the requirement and the field's default geometry -- the
# same way it writes a board-edge connector from an `edge:` peer -- instead of asking the model
# for a part it cannot name. The obligation itself stays the design's own statement.
PROTOTYPING_AREA_SHEET_NAME = "PROTOTYPING AREA"
PROTOTYPING_AREA_SHEET_STEM = "PROTOTYPING_AREA"
PROTOTYPING_AREA_FAMILY = "prototyping-area"
PROTOTYPING_AREA_FUNCTION = (
    "Bare pad field the user solders through-hole parts into; no net, no part, board fabricated"
)
# The smallest field that is still a usable prototyping area, on the 2.54 mm breadboard pitch
# the lowerer drills. A brief rarely states a size, and the obligation records only the fact.
PROTOTYPING_AREA_PARAMETERS: dict[str, int | float] = {
    "rows": 5,
    "cols": 5,
    "pitch_mm": 2.54,
}


def _committed_block_names(functional_spec: object | None) -> list[str]:
    """The block names a committed `functional_spec` carries, in committed order.

    Accepts the slot as the committed mapping a stage state holds, or as a `FunctionalSpec`; a
    caller with neither (a derivation run on its own) passes nothing and gets no names.
    """
    if functional_spec is None:
        return []
    rows = (
        functional_spec.get("blocks")
        if isinstance(functional_spec, Mapping)
        else getattr(functional_spec, "blocks", None)
    )
    names: list[str] = []
    for row in rows or ():
        name = row.get("name") if isinstance(row, Mapping) else getattr(row, "name", None)
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _names_prototyping_area(name: str) -> bool:
    """Whether a slot name (a functional block, a sheet stem) names the pad field.

    The brief-level phrase rule (`kicraft.design.synthesis.board_features`) is the one canonical
    reading of "the user asked for a prototyping area"; a slot name is the same words with
    separators (`PROTOTYPING_AREA`, `PROTO BOARD`, `PAD_FIELD`), so it is read by that same rule
    rather than a second vocabulary that could drift away from it.
    """
    return prototyping_area_requested(name.replace("_", " ")) is not None


def _prototyping_area_block(functional_spec: object | None) -> str | None:
    """The committed functional block that asks for the pad field, or None.

    The derived requirement must claim the *exact* committed block name, or the block-coverage
    check reports that block unowned. The name only exists in the functional spec, so it is read
    off it rather than invented; the first block that names the field in committed order wins.
    """
    for name in _committed_block_names(functional_spec):
        if _names_prototyping_area(name):
            return name
    return None


def apply_authoritative_standard_form_factor(
    architecture_payload: dict,
    original_intent: object | None,
) -> dict:
    """Carry the user-owned standard into an architecture candidate.

    This boundary is shared by provider normalization and direct commits: a
    provider may omit a server-owned mechanical fact, but may not replace it.
    """

    form_factor = (
        original_intent.get("form_factor")
        if isinstance(original_intent, dict)
        else getattr(original_intent, "form_factor", None)
    )
    standard = (
        form_factor.get("standard")
        if isinstance(form_factor, dict)
        else getattr(form_factor, "standard", None)
    )
    if not isinstance(standard, str) or not standard.strip():
        return architecture_payload
    standard = standard.strip()
    candidate = architecture_payload.get("standard_form_factor")
    if candidate is not None and (
        not isinstance(candidate, str) or candidate.strip().casefold() != standard.casefold()
    ):
        raise ValueError(
            "architecture standard_form_factor contradicts the "
            "user-approved intent.form_factor.standard"
        )
    return {**architecture_payload, "standard_form_factor": standard}


_USB_DATA_PORTS = frozenset({"usb_dm", "usb_dp"})
_USB_DEVICE_CONNECTOR_FAMILY = "usb-c-usb2-device"
_USB_DEVICE_CONNECTOR_PART = "USB-C-USB2-DEVICE"
_USB_DEVICE_CONNECTOR_RECIPE = "usb-c-usb2-device@2"
# Reviewed native-USB families; connector completion follows the selected programming mode.
_NATIVE_USB_MCU_RECIPES = MCU_OWNED_USB_SERIES_RECIPES
_HEADER_FAMILY = "pin-header"
# Port a requirement's `supply` rail feeds, in preference order: a logic part its vdd, a motor
# driver its vm, a regulator its input, a socket its vbus.
_SUPPLY_PORTS = ("vdd", "vm", "vin", "vplus", "input", "vdd_5v", "vcc", "vbus", "supply")
# Supply/ground tokens a *qualified* pin name is built from (`vdd_logic`, `vbus_5v`, `gnd_field`).
_SUPPLY_TOKENS = ("vdd", "vcc", "vbus", "vin", "vm", "vplus", "supply", "positive")
# The ports that *are* a part's reference (return) connection. A qualified name (`gnd_field`,
# `vss_digital`) is still the reference; `negative`/`common` are not, because a terminal named
# that way is just as often a floating output pair (a relay contact, a motor return).
_REFERENCE_PORTS = ("gnd", "vss", "ground", "0v", "agnd", "dgnd")
_REFERENCE_TOKENS = ("gnd", "vss", "ground")
_USB_VBUS_RAIL_NAMES = ("VBUS", "+5V")
_APPLICATION_PREFIXES = ("input", "output", "touch", "parallel", "pwm", "adc", "gpio")
# Capability-prefixed application pins: the recipe does not enumerate them, the allocator does.
_SIGNAL_DIRECTIONS: tuple[tuple[str, str], ...] = (
    ("output", "output"),
    ("parallel", "output"),
    ("pwm", "output"),
    ("can_tx", "output"),
    ("mosi", "output"),
    ("sclk", "output"),
    ("cs", "output"),
    ("sda", "bidirectional"),
    ("scl", "bidirectional"),
    ("input", "input"),
    ("touch", "input"),
    ("adc", "input"),
    ("miso", "input"),
    ("can_rx", "input"),
    ("rx", "input"),
)
_SINK_DIRECTION = {
    "output": "input",
    "input": "output",
    "bidirectional": "bidirectional",
    "passive": "passive",
    "power": "bidirectional",
}


class IntentDeclaredPort(DeclaredInterfacePort):
    """One claimed pin of an uncurated part, retained as a canonical claim."""

    model_config = ConfigDict(extra="forbid")


class IntentSheet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    stem: str
    role: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    function: str
    from_library: str | None = None
    library_instance: int | None = None
    replication_group: str | None = None
    replication_instance: int | None = None

    @model_validator(mode="after")
    def _shape(self):
        if not SHEET_NAME_RE.match(self.name):
            raise ValueError(
                f"sheet name {self.name!r} must be uppercase letters/digits with spaces"
            )
        if not SHEET_STEM_RE.match(self.stem):
            raise ValueError(
                f"sheet stem {self.stem!r} must be uppercase letters/digits/underscores"
            )
        if (self.from_library is None) != (self.library_instance is None):
            raise ValueError("from_library and library_instance must both be set or both null")
        if (self.replication_group is None) != (self.replication_instance is None):
            raise ValueError(
                "replication_group and replication_instance must both be set or both null"
            )
        return self


class IntentRequirement(BaseModel):
    """The part that implements a block: identity, parameters, supply, and its interface claim."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    sheet: str
    role: CircuitRole
    family: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    exact_part: str | None = None
    parameters: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    # Rail this part is powered from: the compiler binds it to the recipe's supply port and makes
    # this sheet an endpoint of that rail.
    supply: str | None = None
    # Optional refinement for multi-supply devices. Unlike `supply`, these name the exact port
    # rather than the conventional one; the compiler derives the binding when they are absent,
    # and falls back to the family's published supply port when the named one does not exist.
    supply_bindings: dict[str, str] = Field(default_factory=dict)
    # Optional refinement for a part with several reference domains: port -> declared zero-volt
    # rail such as GND_LOGIC or GND_FIELD; names never merge domains. Absent, the family's own
    # reference port takes GND.
    reference_bindings: dict[str, str] = Field(default_factory=dict)
    # Role from an approved form-factor template. This is not a freeform
    # connector label: derivation checks its exact pin inventory and nets.
    standard_stacking_role: str | None = None
    # How the part is programmed when it is programmable (`native_usb`, `usb_uart_bridge`, `swd`,
    # `updi`, `bootsel`, `none`). Declared intent the design-level checks read back.
    programming: str | None = None
    interfaces: list[str] = Field(default_factory=list)
    functional_blocks: list[str] = Field(default_factory=list)
    # Port key -> declared net this part ties directly: a connector shell to GND, a spare input
    # held low, an enable pin fed from a rail. Design facts no signal names, still never invented
    # nets: the net must be a declared rail, GND, or a net a signal already names.
    ties: dict[str, str] = Field(default_factory=dict)
    # Only for a part with no curated recipe: the interface the model claims. Recorded as a claim.
    declared_ports: list[IntentDeclaredPort] = Field(default_factory=list)
    # The original typed obligations this requirement implements, named by
    # `original_obligation_id`. The row content is written once, by the stage that owns it, and
    # restored from there: the model states *which* requirement owns an obligation, never a copy
    # of the user's own fact.
    obligation_ids: list[str] = Field(default_factory=list)

    @field_validator("obligation_ids")
    @classmethod
    def _obligation_ids_unique(cls, ids: list[str]) -> list[str]:
        if any(not str(identifier).strip() for identifier in ids):
            raise ValueError("IntentRequirement.obligation_ids entries must be nonempty")
        if len(ids) != len(set(ids)):
            raise ValueError("IntentRequirement.obligation_ids must be unique")
        return ids


class IntentSignal(BaseModel):
    """One named application signal: its source port, its peers, and any rails a peer needs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    from_ref: str = Field(alias="from")
    to: str | list[str]
    # Rails an off-board peer needs on its connector (a 5 V LED string behind 3.3 V logic, say).
    rails: list[str] = Field(default_factory=list)
    # Optional compact range: with start/end set, `{n}` in name/from/to expands over the range.
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _range_complete(self):
        if (self.start is None) != (self.end is None):
            raise ValueError("signal start and end must both be set or both null")
        if self.start is not None:
            if self.end < self.start:
                raise ValueError("signal range end must be >= start")
            if self.end - self.start + 1 > 5000:
                raise ValueError("signal range expansion exceeds 5000 nets")
            for text in (self.name, self.from_ref, *self.peers()):
                if text.count("{n}") != 1:
                    raise ValueError(f"signal range {text!r} must contain exactly one '{{n}}'")
        return self

    def peers(self) -> list[str]:
        return [self.to] if isinstance(self.to, str) else list(self.to)

    def expanded(self) -> list[IntentSignal]:
        if self.start is None:
            return [self]
        return [
            self.model_copy(
                update={
                    "name": self.name.replace("{n}", str(number)),
                    "from_ref": self.from_ref.replace("{n}", str(number)),
                    "to": [peer.replace("{n}", str(number)) for peer in self.peers()],
                    "start": None,
                    "end": None,
                }
            )
            for number in range(self.start, self.end + 1)
        ]


class IntentRail(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    voltage: float
    # `<requirement_id>.<port>` generating the rail, or null: a rail whose source no part claims.
    # The design-level rail-source check reports the latter; the derivation never invents one.
    from_ref: str | None = Field(default=None, alias="from")


class IntentPower(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rails: dict[str, IntentRail] = Field(default_factory=dict)


class ArchitectureIntent(BaseModel):
    """The architecture stage's intent-shaped slot (see the module docstring)."""

    model_config = ConfigDict(extra="forbid")

    topologies: dict[str, str] = Field(default_factory=dict)
    comms_protocols: list[str] = Field(default_factory=list)
    mcu_present: bool = False
    sheets: list[IntentSheet]
    requirements: list[IntentRequirement]
    signals: list[IntentSignal] = Field(default_factory=list)
    power: IntentPower = Field(default_factory=IntentPower)
    assumptions: list[str] = Field(default_factory=list)
    # Standard template selected from the user-approved form-factor contract.
    # Only declared fixed connector roles of this template may use
    # `standard_stacking_role`.
    standard_form_factor: str | None = None
    # The architecture receives the original typed facts, not only prose
    # constraints; each one must have a requirement-local owner below.
    obligations: "list[RequirementObligation]" = Field(default_factory=list)

    @model_validator(mode="after")
    def _obligation_owners_resolve(self):
        """Every named obligation id must exist, and every owner-requiring fact must be claimed."""
        by_id = {row.original_obligation_id: row for row in self.obligations}
        if len(by_id) != len(self.obligations):
            raise ValueError(
                "ArchitectureIntent obligations must have a unique original_obligation_id"
            )
        unknown = sorted(
            {
                identifier
                for requirement in self.requirements
                for identifier in requirement.obligation_ids
                if identifier not in by_id
            }
        )
        if unknown:
            raise ValueError(
                "ArchitectureIntent requirement obligation_ids must name a committed "
                f"obligation; unknown_obligation_ids={unknown}"
            )
        claimed = {
            identifier
            for requirement in self.requirements
            for identifier in requirement.obligation_ids
        }
        # Board-wide counts, fabrication/negative facts, and evidence-backed board-outline
        # measurements are top-level facts. A quantitative component or electrical limit must
        # remain on the requirement that can prove it.
        unowned = sorted(
            row.original_obligation_id
            for row in self.obligations
            if obligation_requires_requirement_owner(row)
            and row.original_obligation_id not in claimed
        )
        if unowned:
            raise ValueError(
                "ArchitectureIntent obligations must be owned by a requirement: name each "
                "owner-requiring obligation in the implementing requirement's `obligation_ids`. "
                f"listed_at_top_level_only={unowned}"
            )
        for row in self.obligations:
            if row.kind == "external_analog_source" and not any(
                requirement.role == "connector"
                and row.original_obligation_id in requirement.obligation_ids
                for requirement in self.requirements
            ):
                raise ValueError(
                    "External analog source obligations must be owned by the physical signal "
                    f"connector: {row.original_obligation_id}"
                )
        # Distinct physical requirements demand distinct instances, even on one
        # sheet. If that lower bound proves a board-wide count, do not charge
        # the count again in every local BOM unit.
        from kicraft.design.part_identity import quantity_subject_binds

        owned_rows = {
            requirement.id: [by_id[identifier] for identifier in requirement.obligation_ids]
            for requirement in self.requirements
        }
        for quantity in self.obligations:
            if quantity.kind != "quantity":
                continue
            owners = [
                requirement
                for requirement in self.requirements
                if quantity in owned_rows[requirement.id]
                and any(
                    row.kind == "physical"
                    and quantity_subject_binds(quantity.subject, row.component_class)
                    for row in owned_rows[requirement.id]
                )
            ]
            instance_count = len(owners)
            if instance_count < quantity.minimum:
                continue
            for requirement in owners:
                requirement.obligation_ids = [
                    identifier
                    for identifier in requirement.obligation_ids
                    if identifier != quantity.original_obligation_id
                ]
            self.assumptions.append(
                f"{quantity.original_obligation_id}: its owners already require "
                f"{instance_count} distinct physical instances; "
                "the shared count is retained once at board level (derived)"
            )
        return self


class IntentDiagnostic(BaseModel):
    """One finding the derivation records: a blocking refusal, or a recorded advisory.

    ``severity`` is required-in-practice like ``StageDiagnostic.severity``, and each helper below
    states which kind of row it builds. Rows used to be stored without it, and a durable status
    carrying them could not be loaded back at all (119 saved states, live runs KC-HPD3YF and
    KC-P4E2PH among them).
    """

    model_config = ConfigDict(extra="forbid")

    code: str
    requirement_id: str | None = None
    sheet: str | None = None
    message: str
    evidence: list[str] = Field(default_factory=list)
    severity: Literal["advisory", "repair_required"] = "repair_required"


class ArchitectureIntentError(ValueError):
    def __init__(self, diagnostics: list[IntentDiagnostic]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(f"{row.code}: {row.message}" for row in diagnostics))


@dataclass(frozen=True)
class _Catalog:
    """Every port key one requirement may bind, and where that knowledge comes from."""

    directions: dict[str, str]
    source: Literal["recipe", "lowerer", "declared"]
    recipe: RegisteredRecipe | None = None
    lowerer: RegisteredLowerer | None = None
    open_ports: bool = False
    # Recipe ports the part cannot work without, and the ones a reviewed recipe allows tying to
    # ground when the design does not use them (a spare bus or address channel, a shell).
    required: frozenset[str] = frozenset()
    groundable: frozenset[str] = frozenset()
    #: Ports the recipe ties to another of its own ports when the design wires neither
    #: (`RecipePort.default_tie`): port name -> the port it is tied to.
    default_ties: Mapping[str, str] = field(default_factory=dict)

    @property
    def choices(self) -> str:
        concrete = ",".join(sorted(self.directions))
        if concrete:
            return concrete
        # A lowerer whose ports are a pattern (pin1..pinN) or a named set publishes its
        # contract in words, not concrete keys. Every port refusal embeds this menu, so an
        # empty "(none)" teaches the draft nothing about what it may declare.
        if self.lowerer is not None:
            described = "; ".join(
                [key for key in self.lowerer.port_keys if key]
                + [pattern for pattern, _direction in self.lowerer.port_patterns]
            )
            if described:
                return described
        return "(none)"


@dataclass(frozen=True)
class _SheetRef:
    """One resolved signal endpoint: its requirement, port key and declared direction."""

    requirement: IntentRequirement
    port: str
    direction: str


def _application_direction(name: str) -> str | None:
    """Direction of a capability-prefixed application port, or None when the name is not one."""
    for prefix, direction in _SIGNAL_DIRECTIONS:
        if name == prefix or name.startswith(f"{prefix}_"):
            return direction
    return None


def _allows_application_port(catalog: _Catalog, requirement: IntentRequirement, name: str) -> bool:
    """MCU application pins are capability-named, not enumerated by the recipe."""
    if not catalog.recipe or not catalog.recipe.definition.allocatable_pins:
        return False
    if any(name == prefix or name.startswith(f"{prefix}_") for prefix in _APPLICATION_PREFIXES):
        return True
    if re.fullmatch(r"gpio\d+", name):
        return True
    # A bus member key is a request for that bus: the interface list is derived from the
    # ports the design binds, so the key itself is what has to be checked here.
    return any(
        name in keys for members in FIXED_INTERFACES.values() for keys, _capability in members
    )


# Interfaces whose whole contract is "this many pins of this capability": the bound ports state
# them, so a declaration with no matching port is not a request.
_CAPABILITY_INTERFACES = frozenset({"parallel_output", "pwm", "adc"})


def _derived_interfaces(
    declared: list[str],
    bound: set[str],
    parameters: dict,
) -> list[str]:
    """The interface list a requirement's own bound ports imply.

    An interface is a *consequence* of the ports the design binds, the same way a net name is a
    consequence of a signal: an interface declared with no member port bound is not a request
    (the allocator would refuse the requirement for a binding the model never meant to make), and
    a bound member port needs its interface declared. `parallel_output` additionally carries the
    count its own `parallel_<i>` ports state.
    """
    derived = [
        name
        for name, members in FIXED_INTERFACES.items()
        if any(any(port in bound for port in keys) for keys, _capability in members)
    ]
    parallel = sorted(
        int(match.group(1)) for key in bound if (match := re.fullmatch(r"parallel_(\d+)", key))
    )
    if parallel:
        derived.append("parallel_output")
        if not isinstance(parameters.get("parallel_output_count"), int):
            parameters["parallel_output_count"] = parallel[-1] + 1
    for name, prefix in (("pwm", "pwm"), ("adc", "adc")):
        if any(key == prefix or key.startswith(f"{prefix}_") for key in bound):
            derived.append(name)
    for name in declared:
        if (
            name not in derived
            and name not in FIXED_INTERFACES
            and name not in _CAPABILITY_INTERFACES
        ):
            derived.append(name)
    return list(dict.fromkeys(derived))


def _direction(catalog: _Catalog, requirement: IntentRequirement, name: str) -> str | None:
    if name in catalog.directions:
        return catalog.directions[name]
    if catalog.lowerer is not None:
        return lowerer_port_direction(catalog.lowerer, name)
    if _allows_application_port(catalog, requirement, name):
        return _application_direction(name) or "output"
    return None


def _name_tokens(value: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", value.lower()) if token}


def _supply_port(catalog: _Catalog, rail: str) -> str | None:
    """The port a requirement's declared `supply` rail feeds, or None.

    Exact conventional names first (`vdd`, `vcc`, `vbus`, ...). A design that qualifies the pin
    (`vdd_logic`, `vbus_5v`) is still naming its supply: take the single qualified candidate, and
    when several exist let the rail's own name pick (`+5V_LOGIC` -> `vdd_logic`). Anything else
    stays a refusal — the compiler does not guess which pin takes the rail.
    """
    if catalog.lowerer is not None and catalog.lowerer.supply_port_keys:
        published = catalog.lowerer.supply_port_keys
        return published[0] if len(published) == 1 and published[0] in catalog.directions else None
    for name in _SUPPLY_PORTS:
        if name in catalog.directions:
            return name
    qualified = sorted(
        name
        for name in catalog.directions
        if any(name == token or name.startswith(f"{token}_") for token in _SUPPLY_TOKENS)
    )
    if len(qualified) == 1:
        return qualified[0]
    if qualified:
        rail_tokens = _name_tokens(rail)
        scored = [name for name in qualified if _name_tokens(name) & rail_tokens]
        if len(scored) == 1:
            return scored[0]
    return None


def _reference_port(catalog: _Catalog) -> str | None:
    """Return the family's single published reference, then conventional names.

    A lowerer's explicit return identity is authoritative even when its name
    (`vminus`, `sleeve`, `negative`) is not a conventional ground token.
    Ambiguous published references do not select a pin by guesswork.
    """
    if catalog.lowerer is not None:
        published = [
            port for port in catalog.lowerer.reference_port_keys
            if port in catalog.directions
        ]
        if len(published) == 1:
            return published[0]
    for name in _REFERENCE_PORTS:
        if name in catalog.directions:
            return name
    qualified = sorted(
        name
        for name in catalog.directions
        if any(name == token or name.startswith(f"{token}_") for token in _REFERENCE_TOKENS)
    )
    return qualified[0] if len(qualified) == 1 else None


def _regulator_reset_obligation(obligation: RequirementObligation) -> bool:
    from .part_identity import canonical_physical_features

    return (
        obligation.kind == "adjustability"
        and obligation.parameter.strip().casefold() == "regulator-reset"
        and "momentary-button" in canonical_physical_features(obligation.mechanism)
    )


def _adopt_regulator_reset(payload: dict, functional_spec: object | None) -> None:
    """Assign typed reset to a compatible, unambiguously selected local controller."""
    from .models import AdjustabilityObligation
    from .part_identity import canonical_physical_features

    resets = [
        obligation for row in payload.get("obligations") or ()
        if isinstance(row, dict) and row.get("kind") == "adjustability"
        and _regulator_reset_obligation(obligation := AdjustabilityObligation.model_validate(row))
    ]
    if len(resets) != 1:
        return
    reset_id = resets[0].original_obligation_id
    rows = [row for row in payload.get("requirements") or () if isinstance(row, dict)]
    owners = [row for row in rows if reset_id in (row.get("obligation_ids") or ())]
    if len(owners) > 1:
        return
    variant = TPS54331_3V3_SHUNT_CONTROLS
    rails = (payload.get("power") or {}).get("rails") or {}
    allowable_families = {"tps54331-adjustable", variant.family}
    candidates = []
    for target in rows:
        if (
            target.get("role") != "regulator" or target.get("family") not in allowable_families
            or str(target.get("exact_part") or "").casefold() not in {"", "tps54331ddar"}
            or "enable" in _referenced_ports(payload, target["id"])
            or any("enable" in (target.get(key) or {})
                   for key in ("supply_bindings", "reference_bindings"))
            or (target.get("parameters") or {}).get("reset_control") is False
            or (owners and owners[0].get("role") == "regulator" and target is not owners[0])
        ):
            continue
        source = rails.get(target.get("supply"))
        outputs = [rail for rail in rails.values() if isinstance(rail, dict)
                   and rail.get("from") == f"{target['id']}.output"]
        low, high = variant.ports[0].supply_voltage_range_v
        if (
            isinstance(source, dict) and source.get("from")
            and type(source.get("voltage")) in (int, float) and low <= source["voltage"] <= high
            and len(outputs) == 1 and outputs[0].get("voltage") == 3.3
        ):
            candidates.append(target)
    if len(candidates) != 1:
        return
    target = candidates[0]
    control = owners[0] if owners and owners[0] is not target else None
    if control is not None:
        physical = {row["original_obligation_id"] for row in payload["obligations"]
                    if row.get("kind") == "physical"
                    and "momentary-button" in canonical_physical_features(row.get("component_class", ""))}
        if (
            control.get("role") != "user_io" or control.get("family") != "switch-input"
            or _referenced_ports(payload, control["id"])
            or str(control.get("exact_part") or "").casefold() not in {"", "kmr232ngulclfs"}
            or any(control.get(key) for key in (
                "supply", "supply_bindings", "reference_bindings", "declared_ports",
                "parameters", "interfaces", "programming", "standard_stacking_role",
            ))
            or set(control.get("obligation_ids") or ()) - {reset_id} - physical
        ):
            return
    blocks = functional_spec.get("blocks", ()) if isinstance(functional_spec, Mapping) else (
        getattr(functional_spec, "blocks", ()) or ()
    )
    names = []
    for row in blocks:
        fields = row if isinstance(row, Mapping) else row.model_dump()
        if reset_id in (fields.get("obligation_ids") or ()):
            names.append(fields["name"])
    target.update(
        family=variant.family,
        parameters={**(target.get("parameters") or {}), "reset_control": True},
        obligation_ids=list(dict.fromkeys([
            *(target.get("obligation_ids") or ()), reset_id, *((control or {}).get("obligation_ids") or ()),
        ])),
        functional_blocks=list(dict.fromkeys([
            *(target.get("functional_blocks") or ()),
            *((control or {}).get("functional_blocks") or ()), *names,
        ])),
    )
    if control is not None:
        payload["requirements"].remove(control)
        if not any(row.get("sheet") == control.get("sheet") for row in payload["requirements"]):
            payload["sheets"] = [row for row in payload.get("sheets") or ()
                                 if row.get("name") != control.get("sheet") or row.get("from_library")]


def power_output_source_return_port(
    requirement: CircuitRequirement, port: str, *, catalog: _Catalog | None = None,
) -> str | None:
    """The published return for a reviewed DC supply output or entry contact."""
    if catalog is None:
        row = IntentRequirement(
            id=requirement.id, sheet=requirement.sheet, role=requirement.role,
            family=requirement.family, exact_part=requirement.exact_part,
        )
        lowerers = {family: lowerer for lowerer in registered_lowerers() for family in lowerer.families}
        catalog = _catalog(row, registered_recipes(), lowerers)
    if catalog is None:
        return None
    direction = catalog.directions.get(port)
    if catalog.lowerer is not None:
        direction = lowerer_port_direction(catalog.lowerer, port)
    if requirement.role == "power_input":
        if catalog.lowerer and catalog.lowerer.lowerer_id == "qwiic-i2c-connector@1" and port == "vcc":
            return "ground"
        if catalog.lowerer and catalog.lowerer.lowerer_id == "coin-cell-holder@1" and port == "positive":
            return "negative"
        if (
            catalog.lowerer is not None
            and catalog.lowerer.lowerer_id in {"pin-header@1", "screw-terminal@1"}
        ):
            return {"pin1": "pin2", "p1": "p2", "positive": "negative"}.get(port)
        if catalog.recipe is not None and port == "vbus" and direction == "power":
            return _reference_port(catalog)
    if requirement.role == "regulator" or (
        catalog.lowerer is not None
        and catalog.lowerer.lowerer_id == "fused-power-distribution@1"
    ):
        if direction == "output" or (direction == "power" and port == "output"):
            return _reference_port(catalog)
    return None


def _token(value) -> str:
    """Casefolded, punctuation-free token, for family comparisons."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


#: Lowerer parameters that mean nothing to a reviewed part's family.
_LOWERER_ONLY_PARAMETERS = ("rows", "gender")

#: The family the compiler uses for the USB socket it writes itself from a data pair sent to an
#: edge. A requirement declaring that family duplicates the socket.
_DERIVED_SOCKET_FAMILY = "usb-c-usb2-device"


def _referenced_ports(payload: dict, requirement_id: str) -> set[str]:
    """Every port of this requirement the draft names: in rails, signals and ties."""
    ports: set[str] = set()
    for row in ((payload.get("power") or {}).get("rails") or {}).values():
        text = str((row or {}).get("from") or "")
        if text.startswith(f"{requirement_id}."):
            ports.add(text.split(".", 1)[1])
    for signal in payload.get("signals") or []:
        if not isinstance(signal, dict):
            continue
        peers = signal.get("to")
        references = [signal.get("from"), *(peers if isinstance(peers, list) else [peers])]
        for reference in references:
            text = str(reference or "")
            if text.startswith(f"{requirement_id}."):
                ports.add(text.split(".", 1)[1])
    requirement = next(
        (row for row in payload.get("requirements") or []
         if isinstance(row, dict) and str(row.get("id")) == requirement_id),
        None,
    )
    ports.update(str(key) for key in (requirement or {}).get("ties") or {})
    return ports


def _signal_references(signal: dict) -> tuple:
    peers = signal.get("to")
    return (signal.get("from"), *(peers if isinstance(peers, list) else [peers]))


def _adopt_recipe_reset(payload: dict) -> None:
    """Assign a matched reset request to the recipe that already builds it."""
    from kicraft.design.part_identity import canonical_physical_features, quantity_subject_binds

    rows = [row for row in payload.get("requirements") or () if isinstance(row, dict)]
    signals = [row for row in payload.get("signals") or () if isinstance(row, dict)]
    by_id = {row.get("id"): row for row in rows}
    if len(by_id) != len(rows):
        return
    obligations = {row.get("original_obligation_id"): row
                   for row in payload.get("obligations") or () if isinstance(row, dict)}
    recipes = registered_recipes()
    for target in rows:
        if target.get("role") != "mcu_core" or not target.get("sheet"):
            continue
        catalog = _catalog(IntentRequirement.model_validate(target), recipes, {})
        if catalog is None or catalog.recipe is None:
            continue
        definition = catalog.recipe.definition
        aliases = {f"{target['id']}.{alias}" for alias in definition.local_reset_aliases}
        touching = [signal for signal in signals if aliases.intersection(_signal_references(signal))]
        if len(touching) != 1:
            continue
        signal = touching[0]
        refs = _signal_references(signal)
        switches = [
            row for ref in refs if isinstance(ref, str) and ref.endswith(".signal")
            if (row := by_id.get(ref.rsplit(".", 1)[0])) is not None
            and row.get("family") == "switch-input" and row.get("role") == "user_io"
        ]
        if len(refs) != 2 or len(switches) != 1 or signal.get("start") is not None:
            continue
        switch = switches[0]
        if (
            _referenced_ports(payload, switch["id"]) != {"signal"}
            or sum(f"{switch['id']}.signal" in _signal_references(row) for row in signals) != 1
            or any(switch.get(key) for key in (
                "ties", "supply_bindings", "reference_bindings", "interfaces",
                "programming", "declared_ports", "standard_stacking_role",
            ))
            or target.get("reference_bindings") or signal.get("rails")
            or switch.get("supply") not in (None, target.get("supply"))
        ):
            continue
        group = next(group for group in definition.parts if group.role == "reset_button")
        if switch.get("exact_part") and switch["exact_part"].casefold() != (group.mpn or "").casefold():
            continue
        params = switch.get("parameters") or {}
        rail = ((payload.get("power") or {}).get("rails") or {}).get(target.get("supply")) or {}
        if (
            params.keys() - {"active_level", "pull_policy", "resistance", "voltage"}
            or params.get("active_level", "low") != "low"
            or params.get("pull_policy", "external") != "external"
            or params.get("resistance", "10k") != "10k"
            or ("voltage" in params and params["voltage"] != rail.get("voltage"))
        ):
            continue
        ids = switch.get("obligation_ids") or []
        if any(
            not (
                row.get("kind") == "physical"
                and "momentary-button" in canonical_physical_features(row.get("component_class", ""))
                or row.get("kind") == "quantity" and row.get("minimum") == 1
                and quantity_subject_binds(row.get("subject", ""), "momentary-button")
            )
            for identifier in ids for row in (obligations.get(identifier, {}),)
        ):
            continue
        for key in ("functional_blocks", "obligation_ids"):
            target[key] = list(dict.fromkeys([*(target.get(key) or []), *(switch.get(key) or [])]))
        payload["requirements"].remove(switch)
        payload["signals"].remove(signal)
        switch_sheet = switch.get("sheet")
        if not any(row.get("sheet") == switch_sheet for row in payload["requirements"]):
            payload["sheets"] = [
                row for row in payload.get("sheets") or ()
                if row.get("name") != switch_sheet or row.get("from_library")
            ]


def _lowerer_families() -> frozenset[str]:
    """The generic lowerer families, which implement their own parts and not a reviewed one."""
    from kicraft.design.lowering import lowerer_summaries

    return frozenset(
        str(name).casefold()
        for row in lowerer_summaries()
        if isinstance(row, dict)
        for name in (row.get("families") or [])
    )


def _lowerer_realizes_exact_part(family: str, identity: str) -> bool:
    """Whether the lowerer that owns `family` builds this reviewed ordering code itself.

    A requirement may name a reviewed part whose own record class differs from the family that
    builds it: the `adjustable-rc-lowpass` composition is the reviewed builder of the
    `3296W-1-103LF` trimmer it carries, exactly as it publishes that code as its
    `reviewed_exact_part`. Rewriting such a requirement to the record's class
    (`trim-potentiometer`) would replace the composition that owns the part with a bare trimmer
    that rejects the composition's own parameters and publishes none of its ports (live
    rc-lowpass runs r13/r14/r15).

    A reviewed *device* can also be carried under more than one documented order-code spelling:
    the inventory keeps a record per spelling of Amphenol's 12401610E4 receptacle, and states
    those records are one part on one symbol/footprint pair. A requirement asserting either
    spelling names the part the published code builds, so it keeps that lowerer rather than
    being rewritten to the bare record's class (live usb-c-full-breakout runs consolidation_r7
    and consolidation_r15: the rewrite dropped `usb-c-breakout@1`, and the parts stage was left
    asking the model for a receptacle identity only the compiler can state).
    """
    from kicraft.design.part_identity import reviewed_part, reviewed_header_geometry
    from kicraft.design.lowering import registered_lowerers

    wanted = str(identity or "").strip()
    if not wanted:
        return False
    published = [
        str(code)
        for lowerer in registered_lowerers()
        if family in lowerer.families
        for code in (
            lowerer.required_exact_part,
            lowerer.reviewed_exact_part,
            *lowerer.reviewed_exact_parts,
        )
        if code
    ]
    if wanted.casefold() in {code.casefold() for code in published}:
        return True
    record = reviewed_part(wanted)
    if record is None:
        return False
    if any(
        family in lowerer.families and "pin-header" in lowerer.families
        for lowerer in registered_lowerers()
    ):
        return reviewed_header_geometry(record) is not None
    # One physical device is one reviewed class on one reviewed symbol/footprint pair; a record
    # that differs in either is a different part and never this lowerer's.
    return any(
        (published_record := reviewed_part(code)) is not None
        and published_record.family == record.family
        and (published_record.symbol, published_record.footprint)
        == (record.symbol, record.footprint)
        for code in published
    )




def _signal_ports_from_payload(payload: dict, requirement_id: str) -> list[tuple[str, str]]:
    """The unique requirement ports actually named by the draft's signals, in draft order."""
    ports: list[tuple[str, str]] = []
    seen: set[str] = set()
    for signal in payload.get("signals") or []:
        if not isinstance(signal, dict):
            continue
        peers = signal.get("to")
        references = [signal.get("from"), *(peers if isinstance(peers, list) else [peers])]
        for reference in references:
            text = str(reference or "")
            if not text.startswith(f"{requirement_id}."):
                continue
            key = text.split(".", 1)[1]
            if key in seen:
                continue
            seen.add(key)
            ports.append((key, str(signal.get("name") or "")))
    return ports


def _declared_ports_from_signals(payload: dict, requirement_id: str, contacts: tuple) -> list[dict]:
    """Declare only the real carrier contacts already named by draft signals.

    ``pinN`` is an explicit physical contact name, not an ordinal label the compiler may remap.
    Other names are permitted for a generic connector and take the reviewed contacts in signal
    order. Either form refuses to invent a contact the selected physical record does not carry.
    """
    named = _signal_ports_from_payload(payload, requirement_id)
    if not named:
        return []
    contact_set = {str(contact) for contact in contacts}
    explicit = [re.fullmatch(r"pin([1-9][0-9]*)", key) for key, _ in named]
    if all(explicit):
        pins = [match.group(1) for match in explicit if match is not None]
        if any(pin not in contact_set for pin in pins):
            return []
    else:
        if len(named) > len(contacts):
            return []
        pins = [str(contact) for contact in contacts[: len(named)]]
    return [
        {
            "key": key,
            "pin": pin,
            "direction": "passive",
            "function": f"carries {signal}",
        }
        for (key, signal), pin in zip(named, pins, strict=True)
    ]


def _numbered_carrier_width(payload: dict, requirement: dict) -> int:
    """Largest physical contact of a proven pinN → N interface, or zero."""
    keys = _referenced_ports(payload, str(requirement.get("id") or ""))
    for field in ("ports", "supply_bindings", "reference_bindings"):
        bindings = requirement.get(field)
        if isinstance(bindings, dict):
            keys.update(str(key) for key in bindings)
    declared = requirement.get("declared_ports")
    if declared:
        for port in declared:
            if not isinstance(port, dict):
                return 0
            key = str(port.get("key") or "")
            match = re.fullmatch(r"pin([1-9][0-9]*)", key)
            if match is None or str(port.get("pin")) != match[1]:
                return 0
            keys.add(key)
    width = 0
    for key in keys:
        match = re.fullmatch(r"pin([1-9][0-9]*)", key)
        if match is not None:
            width = max(width, int(match[1]))
        elif not declared:
            # Without an explicit identity map, mixed keys cannot prove one.
            return 0
    return width


def _required_carrier_contacts(payload: dict, requirement: dict) -> int:
    """Contact cardinality required by explicit interface evidence, never a default series size."""
    if width := _numbered_carrier_width(payload, requirement):
        return width
    declared = requirement.get("declared_ports")
    if isinstance(declared, list) and declared:
        keys = [str(row.get("key") or "") for row in declared if isinstance(row, dict)]
    else:
        keys = [key for key, _ in _signal_ports_from_payload(payload, str(requirement.get("id") or ""))]
    numbered = [re.fullmatch(r"pin([1-9][0-9]*)", key) for key in keys]
    if keys and all(numbered):
        return max(int(match.group(1)) for match in numbered if match is not None)
    return len(keys)


def _carrier_record_for_contacts(component_class: str, contacts: int):
    """The one reviewed generic carrier whose physical contact count meets the draft exactly."""
    if contacts < 1:
        return None
    from kicraft.design.part_identity import reviewed_parts_for_feature

    candidates = [
        part
        for part in reviewed_parts_for_feature(component_class)
        if len(part.contacts) == contacts
    ]
    return candidates[0] if len(candidates) == 1 else None


def _recipe_owns_enable_shunt(definition) -> bool:
    """Whether this recipe publishes its own selectable, ground-sinking control.

    The public ``enable`` port can name a recipe-private control node.  TPS61088
    deliberately shunts its eFuse's ``efuse_enable`` node, not a literal net
    named ``enable``.  Treat only a selectable two-pin jumper from such a
    private enable node to ground as recipe-owned; an arbitrary jumper or an
    externally driven control remains subject to the regular safety checks.
    """
    if (
        definition.parameter_defaults.get("enable_control") is not False
        or True not in definition.allowed_parameters.get("enable_control", ())
        or not any(port.name == "gnd" for port in definition.ports)
        or not any(group.role == "enable_jumper" for group in definition.parts)
    ):
        return False
    jumper_pins = {
        (pin.pin, pin.net)
        for pin in definition.pins
        if pin.role == "enable_jumper"
    }
    private_enable_nets = {
        net
        for pin, net in jumper_pins
        if pin == "1"
        and net in definition.internal_nets
        and (net == "enable" or net.endswith("_enable"))
    }
    if len(private_enable_nets) != 1:
        return False
    return jumper_pins == {("1", next(iter(private_enable_nets))), ("2", "gnd")}


def _adopt_authored_enable_headers(payload: dict) -> None:
    """Add the missing bias circuit to a dedicated, explicitly targeted EN header.

    A bare connector wired to EN does not establish either jumper state. Only the
    reviewed high-true devices below have a documented EN threshold and a safe
    grounded-off state; a maximum pin voltage alone is not enough to infer that.
    """
    from kicraft.design.part_identity import canonical_physical_features, class_key
    from kicraft.design.recipes.wave_b_power import enable_control_drive_range

    requirements = [row for row in payload.get("requirements") or [] if isinstance(row, dict)]
    obligations = {
        str(row.get("original_obligation_id") or ""): row
        for row in payload.get("obligations") or [] if isinstance(row, dict)
    }
    signals = [row for row in payload.get("signals") or [] if isinstance(row, dict)]
    rails = (payload.get("power") or {}).get("rails") or {}
    if not isinstance(rails, dict):
        return
    definitions = {
        definition.family: definition
        for registered in registered_recipes()
        if (definition := registered.definition).family
    }

    def endpoints(signal: dict) -> list[str]:
        peers = signal.get("to")
        return [str(signal.get("from") or ""), *(
            str(peer or "") for peer in (peers if isinstance(peers, list) else [peers])
        )]

    for header in requirements:
        if (
            header.get("family") != "jumper-header"
            or str(header.get("exact_part") or "").casefold() not in {"", "tsw-102-07-g-s"}
            or any(header.get(key) for key in (
                "parameters", "ties", "supply", "supply_bindings", "reference_bindings",
                "interfaces", "programming",
            ))
        ):
            continue
        declared = header.get("declared_ports") or []
        if declared and (
            len(declared) != 2
            or any(
                not isinstance(row, dict) or row.get("supply_rail") or row.get("reference_domain")
                for row in declared
            )
            or {(str(row.get("key") or ""), str(row.get("pin") or "")) for row in declared}
            != {("pin1", "1"), ("pin2", "2")}
        ):
            continue
        ids = [str(identifier) for identifier in header.get("obligation_ids") or []]
        controls = [
            obligations.get(identifier) for identifier in ids
            if (row := obligations.get(identifier))
            and row.get("kind") == "adjustability"
            and str(row.get("parameter") or "").strip().casefold()
            in {"enable", "power enable", "converter enable", "regulator enable"}
            and "jumper" in canonical_physical_features(class_key(str(row.get("mechanism") or "")))
        ]
        if len(controls) != 1 or any(
            identifier not in obligations
            or (
                obligations[identifier] is not controls[0]
                and not (
                    obligations[identifier].get("kind") == "physical"
                    and "jumper" in canonical_physical_features(
                        class_key(str(obligations[identifier].get("component_class") or ""))
                    )
                )
            )
            for identifier in ids
        ):
            continue
        header_id = str(header.get("id") or "")
        prefix = f"{header_id}."
        if any(
            isinstance(row, dict) and str(row.get("from") or "").startswith(prefix)
            for row in rails.values()
        ):
            continue
        touching = [signal for signal in signals if any(
            endpoint.startswith(prefix) for endpoint in endpoints(signal)
        )]
        if len(touching) != 1:
            continue
        signal = touching[0]
        if not signal.get("name") or sum(
            row.get("name") == signal["name"] for row in signals
        ) != 1:
            continue
        refs = endpoints(signal)
        if len(refs) != 2 or refs.count(f"{header_id}.pin1") != 1:
            continue
        target_ref = next(ref for ref in refs if ref != f"{header_id}.pin1")
        if not target_ref.endswith(".enable"):
            continue
        target_id = target_ref[:-len(".enable")]
        targets = [row for row in requirements if row.get("id") == target_id]
        if len(targets) != 1 or sum(target_ref in endpoints(row) for row in signals) != 1:
            continue
        target = targets[0]
        definition = definitions.get(str(target.get("family") or ""))
        if (
            definition is None
            or not any(port.name == "enable" for port in definition.ports)
            or _recipe_owns_enable_shunt(definition)
            or (target.get("ties") or {}).get("enable")
            or (
                target.get("exact_part")
                and str(target["exact_part"]).casefold()
                != str(definition.exact_part or "").casefold()
            )
        ):
            continue
        envelope = enable_control_drive_range(definition.recipe)
        supply = str(target.get("supply") or "")
        rail = rails.get(supply)
        if not envelope or not isinstance(rail, dict):
            continue
        voltage, source = rail.get("voltage"), str(rail.get("from") or "")
        if (
            type(voltage) not in (int, float)
            or not envelope[0] <= voltage <= envelope[1]
            or not source
            or source.startswith(f"{target_id}.")
        ):
            continue
        header.update({
            "family": "switch-input",
            "parameters": {"pull_policy": "external", "active_level": "high", "voltage": voltage},
            "supply": supply,
            "declared_ports": [],
        })
        if signal.get("from") == f"{header_id}.pin1":
            signal["from"] = f"{header_id}.signal"
        elif isinstance(signal.get("to"), list):
            signal["to"] = [
                f"{header_id}.signal" if ref == f"{header_id}.pin1" else ref
                for ref in signal["to"]
            ]
        else:
            signal["to"] = f"{header_id}.signal"


def _complete_enable_jumper_requirements(payload: dict) -> dict:
    """Complete an unwired enable jumper using one unambiguous reviewed converter.

    Retain recipe-owned sink shunts and only derive separate drive where the
    selected recipe documents safe high and low states. Existing signal
    connections, voltage selectors and ambiguous targets are not rewritten.
    """
    from kicraft.design.part_identity import canonical_physical_features, class_key
    from kicraft.design.recipes.registry import registered_recipes
    from kicraft.design.recipes.wave_b_power import enable_control_drive_range

    requirements = [
        row for row in payload.get("requirements") or [] if isinstance(row, dict)
    ]
    obligations = [
        row for row in payload.get("obligations") or [] if isinstance(row, dict)
    ]
    rails = (payload.get("power") or {}).get("rails") or {}
    signals = [row for row in payload.get("signals") or [] if isinstance(row, dict)]
    if not requirements or not obligations or not isinstance(rails, dict):
        return payload
    requirement_ids = {str(requirement.get("id") or "") for requirement in requirements}
    assigned_targets: set[str] = set()
    definitions = {
        definition.family: definition
        for registered in registered_recipes()
        if (definition := registered.definition).family
    }

    def _enable_is_explicit(requirement_id: str, requirement: dict) -> bool:
        return "enable" in _referenced_ports(payload, requirement_id) or any(
            "enable" in (requirement.get(key) or {})
            for key in ("supply_bindings", "reference_bindings")
        )

    for obligation in obligations:
        if (
            obligation.get("kind") != "adjustability"
            or "jumper"
            not in canonical_physical_features(class_key(str(obligation.get("mechanism") or "")))
            or str(obligation.get("parameter") or "").strip().casefold()
            not in {"enable", "power enable", "converter enable", "regulator enable"}
        ):
            continue
        obligation_id = str(obligation.get("original_obligation_id") or "")
        if not obligation_id:
            continue
        existing = [
            row for row in requirements if obligation_id in (row.get("obligation_ids") or [])
            and row.get("family") == "switch-input"
        ]
        if len(existing) > 1:
            continue
        control = existing[0] if existing else None
        if control is None and obligation_id in requirement_ids:
            continue
        control_params = (control or {}).get("parameters") or {}
        if control is not None and (
            _referenced_ports(payload, control["id"])
            or str(control.get("exact_part") or "").casefold() not in {"", "tsw-102-07-g-s"}
            or any(control.get(key) for key in (
                "supply_bindings", "reference_bindings", "declared_ports", "interfaces",
                "programming", "standard_stacking_role",
            ))
            or control_params.get("pull_policy", "external") != "external"
            or control_params.keys() - {"voltage", "pull_policy", "active_level", "resistance"}
        ):
            continue
        candidates = []
        for requirement in requirements:
            if requirement.get("id") in assigned_targets:
                continue
            definition = definitions.get(str(requirement.get("family") or ""))
            if definition is None:
                continue
            owns_shunt = _recipe_owns_enable_shunt(definition)
            if not owns_shunt and not any(port.name == "enable" for port in definition.ports):
                continue
            if (
                requirement.get("exact_part") and str(requirement["exact_part"]).casefold() not in {
                    str(definition.exact_part or "").casefold(),
                    *(str(part.mpn or "").casefold() for part in definition.parts
                      if part.role == "converter"),
                }
            ):
                continue
            supply = (
                str((control or {}).get("supply") or "") if not owns_shunt else ""
            ) or str(requirement.get("supply") or "")
            rail = rails.get(supply)
            envelope = enable_control_drive_range(definition.recipe)
            source = str(rail.get("from") or "") if isinstance(rail, dict) else ""
            voltage = rail.get("voltage") if isinstance(rail, dict) else None
            if (
                not source or type(voltage) not in (int, float) or voltage <= 0
                or source.startswith(f"{requirement.get('id')}.")
                or _enable_is_explicit(str(requirement.get("id") or ""), requirement)
                or (not owns_shunt and (
                    envelope is None or not envelope[0] <= voltage <= envelope[1]
                    or control_params.get("voltage", voltage) != voltage
                    or control_params.get("active_level", "high") != "high"
                ))
                or (owns_shunt and control is not None and (
                    control.get("exact_part") or control.get("supply") or control_params
                ))
            ):
                continue
            candidates.append((requirement, supply, owns_shunt))
        if len(candidates) != 1:
            continue
        target, control_rail, owns_shunt = candidates[0]
        physical_id = obligation_id.removesuffix("-control")
        physical = next(
            (
                row for row in obligations
                if row.get("original_obligation_id") == physical_id
                and row.get("kind") == "physical"
                and "jumper" in canonical_physical_features(class_key(str(row.get("component_class") or "")))
            ),
            None,
        ) if physical_id != obligation_id else None
        movable = {obligation_id, *([physical_id] if physical else [])}
        if control is not None:
            for identifier in control.get("obligation_ids") or ():
                physical = next((row for row in obligations if row.get("original_obligation_id")
                                 == identifier and row.get("kind") == "physical"), None)
                if physical and "jumper" in canonical_physical_features(
                    str(physical.get("component_class") or "")
                ):
                    movable.add(identifier)
            if set(control.get("obligation_ids") or ()) - movable:
                continue
        if any(
            requirement is not target and requirement is not control
            and movable.intersection(requirement.get("obligation_ids") or [])
            for requirement in requirements
        ):
            continue
        if owns_shunt:
            target["parameters"] = {
                **(target.get("parameters") or {}),
                "enable_control": True,
            }
            target["obligation_ids"] = list(dict.fromkeys([
                *(target.get("obligation_ids") or []), *sorted(movable),
            ]))
            assigned_targets.add(target["id"])
            if control is not None:
                target["functional_blocks"] = list(dict.fromkeys([
                    *(target.get("functional_blocks") or []), *(control.get("functional_blocks") or []),
                ]))
                requirements.remove(control)
                control_sheet = control.get("sheet")
                if not any(row.get("sheet") == control_sheet for row in requirements):
                    payload["sheets"] = [
                        row for row in payload.get("sheets") or ()
                        if row.get("name") != control_sheet or row.get("from_library")
                    ]
            continue
        target_id = str(target["id"])
        signal_name = f"{target_id.upper()}_ENABLE_JUMPER"
        if any(str(signal.get("name") or "") == signal_name for signal in signals):
            continue
        target["obligation_ids"] = [
            identifier for identifier in target.get("obligation_ids") or []
            if identifier not in movable
        ]
        if control is None:
            control = {
                "id": obligation_id, "sheet": target["sheet"],
                "role": "user_io", "family": "switch-input",
                "functional_blocks": list(target.get("functional_blocks") or []),
            }
            requirements.append(control)
        control.update({
            "parameters": {**control_params, "pull_policy": "external", "active_level": "high"},
            "supply": control_rail, "obligation_ids": sorted(movable),
        })
        signals.append(
            {
                "name": signal_name,
                "from": f"{control['id']}.signal",
                "to": f"{target_id}.enable",
            }
        )
        assigned_targets.add(target_id)
        requirement_ids.add(control["id"])
    payload["requirements"] = requirements
    payload["signals"] = signals
    return payload


def _adopt_carrier_families(payload: dict) -> dict:
    """Give a requirement the family its reviewed carrier answers to.

    The writer reaches for a generic lowerer (`pin-header`) for a class that has a reviewed
    carrier (`jst-xh-connector`), or names the reviewed exact part on that lowerer. Both are
    refused, and the parts stage may not change a family later (live walkthrough 2026-09-25:
    "lowerer pin-header@1 does not implement the exact part 'B2B-XH-A(LF)(SN)'", and the BOM
    exhausted its rounds on "missing-requirement-implementation=['motor_a']").
    """
    from kicraft.design.lowering import lowerer_family_for_class
    from kicraft.design.part_identity import canonical_physical_features, reviewed_part

    requirements = [row for row in payload.get("requirements") or [] if isinstance(row, dict)]
    if not requirements:
        return payload
    # The typed rows live once, on the payload's own top-level `obligations`; a requirement names
    # the ones it implements by `original_obligation_id`. A pre-cutover payload still carrying the
    # rows on the requirement itself is read the same way.
    source_rows = {
        str(row.get("original_obligation_id")): row
        for row in payload.get("obligations") or []
        if isinstance(row, dict) and row.get("original_obligation_id")
    }

    def _physical_obligations(requirement: dict) -> list[dict]:
        named = [
            row
            for identifier in requirement.get("obligation_ids") or []
            if isinstance((row := source_rows.get(str(identifier))), dict)
        ]
        copied = [
            row for row in requirement.get("obligations") or [] if isinstance(row, dict)
        ]
        return [*named, *copied]

    changed = False
    lowerers = _lowerer_families()
    generic_connector_classes = {"pin-header", "screw-terminal", "jst-connector", "jst-xh-connector", "jst-ph"}
    for requirement in requirements:
        family = str(requirement.get("family") or "")
        physical = [
            row for row in _physical_obligations(requirement)
            if row.get("kind") == "physical"
        ]
        if (
            family.casefold() in {
                "pin-header", "pin_header", "generic-header", "header",
                "analog-output-header", "analog_output_header",
                "spi-header", "spi_header", "i2c-header", "i2c_header",
            }
            and str(requirement.get("role") or "").casefold() == "connector"
            and physical
            and all(
                (features := canonical_physical_features(str(row.get("component_class") or "")))
                and features
                <= {"pin-header", "pin-socket"}
                for row in physical
            )
            and _numbered_carrier_width(payload, requirement)
            and (
                not requirement.get("exact_part")
                or _lowerer_realizes_exact_part("pin-header", str(requirement["exact_part"]))
            )
        ):
            # The committed physical class and explicit identity contact map own this
            # carrier. Do not relabel a generic header as an analog-output assembly,
            # erase rows/gender, or reinterpret a logical key as a different pad.
            if family.casefold() in {"analog-output-header", "analog_output_header"}:
                requirement["family"] = "pin-header"
            continue
        if family.casefold() not in lowerers:
            # A requirement that names a reviewed part *class* instead of the lowerer family that
            # builds it gets the family that owns the class's support parts -- the part is the
            # reviewed one either way, but only the family emits the series element the circuit
            # needs (a bare LED across the rail was the live 2026-09-25 shape).
            adopting = lowerer_family_for_class(family, requirement.get("parameters"))
            if adopting is not None and adopting != family:
                requirement["family"] = adopting
                changed = True
            # A curated family that names a reviewed part is the compiler's own business.
            continue
        exact = str(requirement.get("exact_part") or "").strip()
        record = reviewed_part(exact) if exact else None
        if (
            family == "switch-input"
            and exact.casefold() == "tsw-102-07-g-s"
            and any(
                obligation.get("kind") == "adjustability"
                and "jumper" in canonical_physical_features(
                    str(obligation.get("mechanism") or "")
                )
                for obligation in _physical_obligations(requirement)
            )
        ):
            # switch-input's jumper branch builds this exact reviewed header
            # together with its bias resistor and removable shunt. Its normal
            # reviewed_exact_parts list names momentary switches, not this
            # obligation-dependent implementation. Replacing the composition
            # with the bare connector drops the bias and its signal port.
            continue
        if record is not None and _lowerer_realizes_exact_part(family, record.identity):
            # This family's own lowerer builds exactly this reviewed part. The record's class is
            # not another spelling of the family, it is the bare part inside the composition the
            # lowerer already owns, so the family stays (and with it the ports and parameters
            # that composition publishes).
            continue
        target = None
        role = str(requirement.get("role") or "").casefold()
        record_is_generic_connector = bool(
            record is not None
            and generic_connector_classes & record.physical_features
        )
        if (
            record is not None
            and record.family
            and family != record.family
            # A lowerer whose own family vocabulary already denotes the named part's class *is* the
            # builder for it: the LED lowerer honours the reviewed LED identity and adds its series
            # resistor, so rewriting `status-led` to the part's own class (`led-0603`) dropped the
            # resistor and took §9.36 -- which keys on the lowerer family -- out of play (live
            # 2026-09-25). A lowerer that cannot answer the class still adopts the carrier's family.
            and record.family not in canonical_physical_features(family)
            and not (record_is_generic_connector and role == "mcu_core")
        ):
            target = record.family
        else:
            for obligation in _physical_obligations(requirement):
                if obligation.get("kind") != "physical" or role != "connector":
                    continue
                component_class = str(obligation.get("component_class") or "")
                # A count such as "JST connector pins" retains the carrier
                # class even when the physical obligation says only "connector".
                # This is a typed obligation on this owner, not brief matching.
                counts = [
                    QuantitativeObligation.model_validate(row)
                    for row in _physical_obligations(requirement)
                    if row.get("kind") == "quantitative"
                ]
                jst_width = _stated_contact_count([
                    row for row in counts
                    if canonical_physical_features(
                        str(row.quantity).casefold().strip()
                        .removesuffix(" pins").removesuffix(" contacts").removesuffix(" positions")
                    ) & {"jst-connector", "jst-xh-connector"}
                ])
                if (
                    jst_width and canonical_physical_features(component_class) <= {"connector"}
                    and family in {"pin-header", "pin_header", "header", "generic-header"}
                    and record is None
                ):
                    component_class = "jst-xh-connector"
                contacts = max(_required_carrier_contacts(payload, requirement),
                               _stated_contact_count(counts))
                carrier = _carrier_record_for_contacts(component_class, contacts)
                if carrier is None:
                    # A generic connector has no safe default width without all of the contact
                    # evidence. Leave it for the owning contract to refuse instead of choosing a
                    # two-contact carrier and inventing pin numbers that do not exist.
                    continue
                carrier_family = carrier.family
                if (
                    family != carrier_family
                    and carrier_family not in canonical_physical_features(family)
                ):
                    target = carrier_family
                    if record is None:
                        record = carrier
                    break
        if target is None or target == family:
            continue
        requirement["family"] = target
        parameters = dict(requirement.get("parameters") or {})
        for key in _LOWERER_ONLY_PARAMETERS:
            parameters.pop(key, None)
        requirement["parameters"] = parameters
        # Ordinal contact assignment is only valid for interchangeable connector
        # contacts, never the functional pins of an LED, MCU, or analog device.
        if (
            record is not None
            and generic_connector_classes & record.physical_features
            and role == "connector"
            and not requirement.get("declared_ports")
        ):
            declared = _declared_ports_from_signals(payload, str(requirement.get("id") or ""), record.contacts)
            if declared:
                requirement["declared_ports"] = declared
        changed = True
    return payload


def _unsourced_rail(payload: dict) -> str | None:
    """The one declared rail nothing on the board sources, or None when that is not unique."""
    rails = ((payload.get("power") or {}).get("rails") or {})
    candidates = sorted(
        str(name)
        for name, row in rails.items()
        if isinstance(row, dict) and not str(row.get("from") or "").strip()
    )
    return candidates[0] if len(candidates) == 1 else None


def _complete_terminal_returns(payload: dict) -> dict:
    """Give a screw terminal its return contact when the draft names only the live one.

    The compiler refuses a terminal whose contacts cannot be numbered, and a board input terminal
    has two: the live contact and the return. The return is the ground net, so it is a tie, and it
    keeps the spelling the draft already used ("positive" -> "negative", "pin1" -> "pin2").

    A board power input the draft never wired at all is the same statement one step earlier: the
    terminal names its reviewed ordering code (two contacts), the board declares the one rail
    nothing else sources, and a two-contact block's contacts are its live wire and its return. The
    contact pair is completed with those two names -- `positive` on that rail, `negative` on
    ground -- rather than refusing a design whose power entry the compiler already knows
    (live relay-quad r13: `power_input` declared `WJ126V-5.0-02P-14-00A` and no contacts).
    """
    from kicraft.design.part_identity import reviewed_part

    requirements = [row for row in payload.get("requirements") or [] if isinstance(row, dict)]
    for requirement in requirements:
        if "screw" not in _token(str(requirement.get("family") or "")):
            continue
        referenced = sorted(_referenced_ports(payload, str(requirement.get("id") or "")))
        if len(referenced) >= 2:
            continue
        if not referenced:
            record = reviewed_part(str(requirement.get("exact_part") or "").strip())
            role = _token(str(requirement.get("role") or ""))
            # The requirement's own declared supply outranks the board-level reading: a draft that
            # states which rail this entry feeds has already made the choice.
            rail = str(requirement.get("supply") or "").strip() or _unsourced_rail(payload)
            if (
                record is None
                or record.family != "screw-terminal"
                or len(record.contacts) != 2
                or "power" not in role
                or "input" not in role
                or not rail
            ):
                continue
            ties = dict(requirement.get("ties") or {})
            for port, net in (("positive", rail), ("negative", "GND")):
                ties.setdefault(port, net)
            requirement["ties"] = ties
            continue
        live = referenced[0]
        if live.startswith("pin") and live[3:].isdigit():
            return_key = f"pin{int(live[3:]) + 1}"
        elif live == "positive":
            return_key = "negative"
        else:
            continue
        ties = dict(requirement.get("ties") or {})
        if return_key in ties:
            continue
        ties[return_key] = "GND"
        requirement["ties"] = ties
    return payload


def _complete_explicit_input_sources(payload: dict) -> None:
    """Recover a rail source only from a unique, explicitly tied power-entry contact."""
    rails = (payload.get("power") or {}).get("rails") or {}
    if not isinstance(rails, dict):
        return
    candidates: dict[str, list[str]] = {}
    for requirement in payload.get("requirements") or []:
        if not isinstance(requirement, dict) or requirement.get("role") != "power_input":
            continue
        identifier = str(requirement.get("id") or "")
        for port, net in (requirement.get("ties") or {}).items():
            if (
                identifier
                and isinstance(net, str)
                and net in rails
                and str(port).casefold() not in {"gnd", "ground", "negative", "vss"}
            ):
                candidates.setdefault(str(net), []).append(f"{identifier}.{port}")
    for name, rail in rails.items():
        sources = candidates.get(str(name), [])
        if isinstance(rail, dict) and not rail.get("from") and len(sources) == 1:
            rail["from"] = sources[0]


def _complete_driver_logic_supplies(payload: dict) -> None:
    """Bind a driver's logic supply only to its directly connected MCU's stated rail."""
    requirements = [row for row in payload.get("requirements") or [] if isinstance(row, dict)]
    rails = ((payload.get("power") or {}).get("rails") or {})
    mcus = {str(row.get("id")): row for row in requirements if row.get("role") == "mcu_core"}
    for row in requirements:
        if row.get("family") != "dual-dc-motor-driver":
            continue
        explicit = row.get("supply_bindings") or {}
        if "logic_vdd" in explicit or "logic_vdd" in (row.get("ties") or {}):
            continue
        driver_id = str(row.get("id") or "")
        peers = set()
        for signal in payload.get("signals") or []:
            if not isinstance(signal, dict):
                continue
            targets = signal.get("to")
            refs = [signal.get("from"), *(targets if isinstance(targets, list) else [targets])]
            ids = {str(ref or "").partition(".")[0] for ref in refs}
            if driver_id in ids:
                peers.update(ids & mcus.keys())
        if len(peers) != 1:
            continue
        mcu = mcus[next(iter(peers))]
        mcu_supplies = (mcu.get("supply_bindings") or {})
        rail = mcu_supplies.get("vdd") or mcu.get("supply")
        stated_rails = {value for value in [mcu.get("supply"), *mcu_supplies.values()] if value}
        if rail in rails and stated_rails == {rail}:
            row["supply_bindings"] = {**explicit, "logic_vdd": rail}


def _complete_pd_power_paths(intent: ArchitectureIntent) -> ArchitectureIntent:
    """Separate each unambiguous reviewed PD entry from its board loads."""
    recipes = [r.definition for r in registered_recipes()
               if r.definition.recipe == "tps26631-pd-inrush-power-path@2"]
    if len(recipes) != 1:
        return intent
    path = recipes[0]
    rails = dict(intent.power.rails)
    requirements = list(intent.requirements)
    assumptions = list(intent.assumptions)
    sheets = list(intent.sheets)
    sources = [r for r in requirements if r.family in {
        "usb-pd-fixed-trigger", "usb-pd-selectable-trigger",
    }]
    for source in sources:
        matches = [(name, rail) for name, rail in rails.items()
                   if rail.from_ref == f"{source.id}.vbus" or
                   (name in {source.supply, source.supply_bindings.get("vbus")} and
                    rail.from_ref is not None and any(
                        r.family == "usb-c-pd-receptacle" and
                        rail.from_ref == f"{r.id}.vbus" for r in requirements))]
        if len(matches) != 1:
            continue
        name, rail = matches[0]
        # Keep authored paths authoritative, but their mere presence does not
        # protect board converters that still bypass them on the raw node.
        authored_paths = [
            r for r in requirements if r.family == path.family
            and (r.supply == name or r.supply_bindings.get("input") == name)
        ]
        if authored_paths:
            bypassed = [
                r.id for r in requirements if r.family in {"ap63203-3v3", "ap63205-5v"}
                and (r.supply == name or r.supply_bindings.get("input") == name)
            ]
            if bypassed:
                protected = [
                    net for net, candidate in rails.items()
                    if any(candidate.from_ref == f"{series.id}.output"
                           for series in authored_paths)
                ]
                raise ArchitectureIntentError([IntentDiagnostic(
                    code="pd_power_path_bypassed",
                    message=(
                        f"Board converters {', '.join(bypassed)} bypass the authored controlled "
                        f"PD path on raw rail {name!r}. Supply them from a rail sourced by "
                        "the path's output, not the raw input; power-good then controls "
                        "their enables. Authored power wiring is not silently changed."
                    ),
                    requirement_id=source.id,
                    evidence=[f"raw_rail={name}", f"protected_output_rails={protected}"],
                )])
            continue
        # A shared source node is ambiguous, never guess which source owns it.
        if sum(1 for r in sources if r.id != source.id and
               (r.supply == name or r.supply_bindings.get("vbus") == name)) > 0:
            continue
        raw = f"{name}_RAW"
        identifier = f"{source.id}_power_path"
        stem = re.sub(r"[^A-Z0-9_]", "_", identifier.upper())[:48]
        if (len(identifier) > 64 or raw in rails or any(r.id == identifier for r in requirements)
                or any(s.stem == stem or s.name == stem.replace("_", " ") for s in sheets)):
            continue
        rails[raw] = rail
        rails[name] = rail.model_copy(update={"from_ref": f"{identifier}.output"})
        # Only the PD controller and its PD-only receptacle are moved; programming
        # sockets and ordinary output headers retain their original bindings.
        updated = []
        for row in requirements:
            if row.id == source.id or (row.family == "usb-c-pd-receptacle" and
                                       (row.supply == name or
                                        row.supply_bindings.get("vbus") == name)):
                row = row.model_copy(update={
                    "supply": raw if row.supply == name else row.supply,
                    "supply_bindings": {k: raw if v == name else v
                                        for k, v in row.supply_bindings.items()},
                    "ties": {k: raw if k == "vbus" and v == name else v
                             for k, v in row.ties.items()},
                })
            updated.append(row)
        requirements = updated
        sheets.append(IntentSheet(name=stem.replace("_", " "), stem=stem,
                                  role="power_input",
                                  function="Controlled PD input power path"))
        requirements.append(IntentRequirement(
            id=identifier, sheet=stem.replace("_", " "), role="regulator", family=path.family,
            exact_part=path.exact_part, supply=raw,
            functional_blocks=list(source.functional_blocks),
        ))
        assumptions.append(
            f"{source.id}: at 5 V pre-negotiation {identifier} holds downstream loads off. "
            "The path has a conservative 3 mA input-current allowance; the CH224K VDD "
            "feed is bounded by 5.06 mA at 5 V including resistor tolerance, plus "
            "VBUS-sense current. The path adds "
            "0.1 uF nominal (0.11 uF maximum) raw capacitance, in addition to other "
            "raw-node capacitance. These are design assumptions, not measurements."
        )
    signals = list(intent.signals)
    for series in (row for row in requirements if row.family == path.family):
        outputs = [name for name, rail in rails.items()
                   if rail.from_ref == f"{series.id}.output"]
        if len(outputs) != 1:
            continue
        output = outputs[0]
        consumers = [
            row for row in requirements
            if row.family in {"ap63203-3v3", "ap63205-5v"}
            and (row.supply == output or row.supply_bindings.get("input") == output)
        ]
        if not consumers:
            continue
        pg_ref = f"{series.id}.power_good"
        existing = [signal for signal in signals if signal.from_ref == pg_ref]
        if len(existing) > 1:
            raise ArchitectureIntentError([IntentDiagnostic(
                code="pd_power_good_control_conflict",
                message=f"{pg_ref} has multiple authored control nets; combine them explicitly.",
                requirement_id=series.id,
            )])
        peers = set(existing[0].peers()) if existing else set()
        for consumer in consumers:
            enable = f"{consumer.id}.enable"
            conflicting = (
                "enable" in consumer.ties or "enable" in consumer.supply_bindings
                or "enable" in consumer.reference_bindings
                or any(enable in (signal.from_ref, *signal.peers())
                       and signal.from_ref != pg_ref for signal in signals)
            )
            if conflicting:
                raise ArchitectureIntentError([IntentDiagnostic(
                    code="pd_power_good_control_conflict",
                    message=(f"{enable} has an explicit control that cannot be combined "
                             f"with {pg_ref} without a reviewed hardware gate."),
                    requirement_id=consumer.id,
                )])
            peers.add(enable)
        if existing:
            index = signals.index(existing[0])
            signals[index] = existing[0].model_copy(update={"to": sorted(peers)})
        else:
            name = f"{series.id}_POWER_GOOD".upper().replace("-", "_")
            if name in rails or any(signal.name == name for signal in signals):
                raise ArchitectureIntentError([IntentDiagnostic(
                    code="pd_power_good_control_conflict",
                    message=f"Derived power-good net {name!r} collides with an authored net.",
                    requirement_id=series.id,
                )])
            signals.append(IntentSignal.model_validate({
                "name": name, "from": pg_ref, "to": sorted(peers),
            }))
    return intent.model_copy(update={
        "power": intent.power.model_copy(update={"rails": rails}),
        "requirements": requirements, "sheets": sheets, "assumptions": assumptions,
        "signals": signals,
    })


def _complete_ordinary_buttons(payload: dict, intent: object | None) -> None:
    """Instantiate the published button circuit for typed, ordinary user inputs."""
    from .part_identity import canonical_physical_features, reviewed_part, reviewed_record_realizes_class
    from .sourcing_policy import part_number_named

    if intent is None:
        return  # cannot distinguish a user pin from a proposed exact choice
    upstream = intent if isinstance(intent, Mapping) else intent.model_dump()
    named = list(upstream.get("named_parts") or ())
    statements = [upstream.get("goal", ""), *(upstream.get("constraints") or ())]
    hardware_words = {
        "package", "footprint", "mount", "through", "tht", "smd", "smt", "panel",
        "actuation", "force", "latching", "pole", "throw", "sealed", "height", "pitch",
        "dimensions", "normally", "life", "travel", "mechanical", "contact", "contacts",
    }
    control_words = {
        "button", "buttons", "pushbutton", "pushbuttons", "switch", "switches", "momentary", "tactile",
    }
    for statement in statements:
        tokens = _name_tokens(str(statement))
        if (
            tokens & hardware_words and tokens & control_words
            or tokens & {"package", "footprint", "tht", "smd", "smt", "sealed"}
            and not tokens & {"led", "connector", "regulator", "capacitor", "resistor"}
        ):
            return  # package/mechanical intent is not permission to choose a default
    if any((part := reviewed_part(str(name))) and "momentary-button" in part.physical_features
           for name in named):
        return
    obligations = {row.get("original_obligation_id"): row for row in payload.get("obligations") or ()
                   if isinstance(row, dict)}
    rails = (payload.get("power") or {}).get("rails") or {}
    signals = [row for row in payload.get("signals") or () if isinstance(row, dict)]
    default = reviewed_part(DEFAULT_MOMENTARY_BUTTON)
    if default is None:
        return
    text = " ".join(str(row) for row in statements)
    for row in payload.get("requirements") or ():
        if not isinstance(row, dict) or row.get("role") != "user_io":
            continue
        family = str(row.get("family") or "")
        if family != "switch-input" and canonical_physical_features(family) != {"momentary-button"}:
            continue
        owned = [obligations.get(identifier, {}) for identifier in row.get("obligation_ids") or ()]
        physical = [item["component_class"] for item in owned if item.get("kind") == "physical"]
        if (
            not any(canonical_physical_features(feature) == {"momentary-button"} for feature in physical)
            or any(not reviewed_record_realizes_class(default, feature) for feature in physical)
            or any(
                item.get("kind") not in {"physical", "quantity", "quantitative"}
                or (item.get("kind") == "quantitative" and
                    str(item.get("unit", "")).casefold() not in {"signal", "signals", "channel", "channels"})
                for item in owned
            )
        ):
            continue
        identifier = str(row.get("id") or "")
        exact = str(row.get("exact_part") or "")
        if (
            not identifier or (exact and part_number_named(exact, exact, named, text))
            or any(row.get(key) for key in ("declared_ports", "interfaces", "programming",
                                            "standard_stacking_role"))
            or _referenced_ports(payload, identifier) - {"signal", "vdd", "gnd"}
            or set(row.get("supply_bindings") or ()) - {"vdd"}
            or set(row.get("reference_bindings") or ()) - {"gnd"}
        ):
            continue
        params = row.get("parameters") or {}
        if (
            params.keys() - {"voltage", "active_level", "pull_policy", "resistance"}
            or params.get("pull_policy", "external") != "external"
            or params.get("active_level", "low") not in {"low", "high"}
        ):
            continue
        ref = f"{identifier}.signal"
        linked = [signal for signal in signals if ref in _signal_references(signal)]
        if len(linked) != 1 or not any(
            isinstance(peer, str) and peer != ref and not peer.startswith(f"{identifier}.")
            for peer in _signal_references(linked[0])
        ):
            continue
        fixed_supplies = {net for net in (row.get("supply"), (row.get("supply_bindings") or {}).get("vdd"),
                                         (row.get("ties") or {}).get("vdd")) if net is not None}
        for signal in signals:
            references = _signal_references(signal)
            if f"{identifier}.vdd" not in references:
                continue
            explicit = {
                net for net, rail in rails.items()
                if isinstance(rail, dict) and rail.get("from") in references
            }
            if len(explicit) != 1:
                fixed_supplies.add("")  # keep this unowned supply for the normal connection checks
            else:
                fixed_supplies.update(explicit)
        exposure = set(linked[0].get("rails") or ())
        if len(fixed_supplies) > 1:
            continue
        candidates = {
            net for net, rail in rails.items() if isinstance(rail, dict) and rail.get("from")
            and type(rail.get("voltage")) in (int, float) and 1.8 <= rail["voltage"] <= 5.5
            and params.get("voltage", rail["voltage"]) == rail["voltage"]
            and (net in fixed_supplies if fixed_supplies else not exposure or net in exposure)
        }
        if len(candidates) != 1:
            continue
        supply = next(iter(candidates))
        row.update(family="switch-input", exact_part=None, supply=supply)
        if exact and exact.casefold() != DEFAULT_MOMENTARY_BUTTON.casefold():
            payload.setdefault("assumptions", []).append(
                f"{identifier}: unconstrained momentary input uses the reviewed "
                f"{DEFAULT_MOMENTARY_BUTTON} circuit on {supply} instead of the draft's {exact} (derived)"
            )


def _complete_rated_regulator_output(payload: dict, intent: object | None) -> None:
    """Expose one explicitly rated conversion without choosing between ambiguous rails."""
    from .part_identity import reviewed_part
    from .recipes.resolver import _output_current_demands, converter_recipe_facts
    from .stage_semantics import _typed_output_voltage

    if not isinstance(intent, dict):
        return
    obligations = {row["original_obligation_id"]: row for row in intent.get("obligations") or ()
                   if isinstance(row, dict) and row.get("original_obligation_id")}
    requirements = [row for row in payload.get("requirements") or () if isinstance(row, dict)]
    rails = (payload.get("power") or {}).get("rails") or {}
    plans = []
    for row in requirements:
        if row.get("role") != "regulator":
            continue
        owned = [obligations[key] for key in row.get("obligation_ids") or () if key in obligations]
        volts = {_typed_output_voltage(obligation) for obligation in owned
                 if obligation.get("kind") == "conversion"}
        quantities = (QuantitativeObligation.model_validate(obligation) for obligation in owned
                      if obligation.get("kind") == "quantitative")
        amps = max((current for _, _, current in _output_current_demands(quantities)), default=0)
        if len(volts) != 1 or None in volts or amps <= 0:
            continue
        plans.append((row, volts.pop(), amps))
    if len(plans) != 1:
        return
    source, voltage, amps = plans[0]
    source_ref = f"{source['id']}.output"
    owners = [name for name, rail in rails.items()
              if isinstance(rail, dict) and rail.get("from") == source_ref]
    if len(owners) != 1 or rails[owners[0]].get("voltage") != voltage:
        return
    rail = owners[0]
    catalog = _catalog(IntentRequirement.model_validate(source), tuple(registered_recipes()), {})
    if catalog is None or catalog.recipe is None:
        return
    facts = converter_recipe_facts(catalog.recipe.definition)
    mpn = "WJ126V-5.0-02P-14-00A"
    terminal = reviewed_part(mpn)
    # The reviewed terminal asset is rated 250 V / 18 A; this is not a PCB
    # current-rating assertion. The converter must also cover the stated load.
    if (facts is None or voltage not in facts["output_voltages_v"]
            or not 0 < amps <= min(facts["output_current_ceiling_a"] or 0, 18)
            or not 0 < voltage <= 250 or terminal is None or len(terminal.contacts) != 2):
        return
    signals = [signal for signal in payload.get("signals") or () if isinstance(signal, dict)]
    reference = {value for key in ("ties", "reference_bindings")
                 if (value := (source.get(key) or {}).get("gnd")) is not None}
    if any(f"{source['id']}.gnd" in _signal_references(signal) for signal in signals):
        return
    if len(reference) > 1:
        return
    ground = next(iter(reference), GND_NET)
    if ground != GND_NET and (rails.get(ground) or {}).get("voltage") != 0:
        return
    connectors = {row["id"] for row in requirements if row.get("role") == "connector"}
    if any(
        row["id"] in connectors and (row.get("supply") == rail or any(
            rail in (row.get(key) or {}).values() for key in ("ties", "supply_bindings")
        )) for row in requirements
    ) or any(
        (signal.get("name") == rail or source_ref in _signal_references(signal))
        and any(isinstance(ref, str) and (ref.startswith("edge:") or
                ref.partition(".")[0] in connectors) for ref in _signal_references(signal))
        for signal in signals
    ):
        return
    base = f"{source['id'][:48]}_dc_out"
    used = {row["id"] for row in requirements}
    identifier = base
    for index in range(1, len(used) + 1):
        if identifier not in used:
            break
        identifier = f"{base}_{index}"
    payload["requirements"].append({
        "id": identifier, "sheet": source["sheet"], "role": "connector",
        "family": "screw-terminal", "exact_part": mpn,
        "ties": {"positive": rail, "negative": ground},
    })
    payload.setdefault("assumptions", []).append(
        f"{identifier}: rated {voltage:g} V output exposed on a reviewed two-position "
        f"terminal between {rail} and {ground} (derived)"
    )


def _complete_stepper_motor_output(payload: dict) -> None:
    """Fold duplicate generic motor terminal drafts into the reviewed carrier recipe."""
    obligations = {row["original_obligation_id"]: row for row in payload.get("obligations") or ()
                   if isinstance(row, dict) and row.get("original_obligation_id")}
    claims = {key for key, row in obligations.items()
              if row.get("kind") == "external_interface"
              and row.get("protocol") == STEPPER_MOTOR_OUTPUT_PROTOCOL}
    if not claims:
        return
    requirements = [row for row in payload.get("requirements") or () if isinstance(row, dict)]
    drivers = [row for row in requirements if row.get("family") == "a4988-driver-socket"]
    terminals = [row for row in requirements if row.get("role") == "connector"
                 and claims.intersection(row.get("obligation_ids") or ())]
    if len(drivers) != 1 or len(terminals) not in (1, 2):
        return
    (driver,) = drivers
    allowed = claims | {key for key, row in obligations.items()
                        if row.get("kind") == "physical" and row.get("component_class") == "screw-terminal"}
    if any(
        row.get("family") not in {"screw-terminal", "screw_terminal"}
        or set(row.get("obligation_ids") or ()) - allowed
        or any(row.get(key) for key in ("exact_part", "declared_ports", "ties", "supply",
                                      "supply_bindings", "reference_bindings", "standard_stacking_role",
                                      "programming", "interfaces"))
        or (row.get("parameters") or {}) not in ({}, {"rows": 1})
        for row in terminals
    ):
        return

    terminal_ids = {row["id"] for row in terminals}
    rails = (payload.get("power") or {}).get("rails") or {}
    if any(str(rail.get("from") or "").partition(".")[0] in terminal_ids for rail in rails.values()):
        return
    coils = {f"{driver['id']}.{port}": i for i, port in enumerate(A4988_COIL_PORTS)}
    consumed = []
    by_terminal: dict[str, dict[str, int]] = {}
    for signal in payload.get("signals") or ():
        references = _signal_references(signal)
        targets = [ref for ref in references
                   if isinstance(ref, str) and ref.partition(".")[0] in terminal_ids]
        if not targets:
            continue
        if (len(references) != 2 or len(targets) != 1 or signal.get("from") not in coils
                or signal.get("rails") or signal.get("start") is not None or signal.get("end") is not None):
            return
        identifier, _, pin = targets[0].partition(".")
        contacts = by_terminal.setdefault(identifier, {})
        if pin in contacts:
            return
        contacts[pin] = coils[signal["from"]]
        consumed.append(signal)
    if consumed:
        orders = sorted(sorted(contacts.values()) for contacts in by_terminal.values())
        if (by_terminal.keys() != terminal_ids or orders not in ([[0, 1, 2, 3]], [[0, 1], [2, 3]])
                or any(any(contacts.get(f"pin{i}") != index
                           for i, index in enumerate(sorted(contacts.values()), 1))
                       for contacts in by_terminal.values())):
            return
        names = {_net_identity(signal["name"]) for signal in consumed}
        retained = [row for row in payload["signals"] if row not in consumed]
        if len(names) != len(consumed) or any(_net_identity(row["name"]) in names for row in retained) or any(
            _net_identity(net) in names for row in requirements for key in
            ("ties", "supply_bindings", "reference_bindings") for net in (row.get(key) or {}).values()
        ) or any(_net_identity(net) in names for net in rails):
            return
        payload["signals"] = retained
    for key in ("functional_blocks", "obligation_ids"):
        driver[key] = list(dict.fromkeys((*(driver.get(key) or ()),
                                        *(value for row in terminals for value in row.get(key) or ()))))
    payload["requirements"] = [row for row in payload["requirements"] if row["id"] not in terminal_ids]


def complete_architecture_payload(
    payload: dict, *, intent: object | None = None, functional_spec: object | None = None,
) -> dict:
    """Complete reviewed support and remove duplicate power declarations."""

    if not isinstance(payload, dict):
        return payload
    payload = copy.deepcopy(payload)
    from .board_measurements import prune_board_measurement_requirements

    prune_board_measurement_requirements(payload, intent=intent, functional_spec=functional_spec)
    # Deterministic support requirements precede the same family/interface
    # checks that apply to authored components.
    _complete_explicit_input_sources(payload)
    _complete_driver_logic_supplies(payload)
    _adopt_recipe_reset(payload)
    _adopt_regulator_reset(payload, functional_spec)
    _adopt_authored_enable_headers(payload)
    _complete_enable_jumper_requirements(payload)
    _complete_ordinary_buttons(payload, intent)
    _adopt_carrier_families(payload)
    _complete_stepper_motor_output(payload)
    _complete_terminal_returns(payload)
    _complete_rated_regulator_output(payload, intent)
    requirements = [row for row in payload.get("requirements") or [] if isinstance(row, dict)]
    signals = [row for row in payload.get("signals") or [] if isinstance(row, dict)]
    if not requirements or not signals:
        return payload
    by_id = {str(row.get("id") or ""): row for row in requirements}
    recipes = tuple(registered_recipes())
    lowerers = {family: row for row in registered_lowerers() for family in row.families}
    catalogs = {}
    supply_ports: dict[str, str] = {}
    for requirement in requirements:
        catalog = (
            _catalog(IntentRequirement.model_validate(requirement), recipes, lowerers)
            if requirement.get("sheet") else None
        )
        catalogs[requirement["id"]] = catalog
        rail = requirement.get("supply")
        if rail and catalog is not None:
            port = _supply_port(catalog, rail)
            if port is not None:
                supply_ports[requirement["id"]] = port

    def _endpoint(reference) -> tuple[str, str] | None:
        text = str(reference)
        if text.startswith("edge:") or "." not in text:
            return None
        requirement_id, port = text.split(".", 1)
        return requirement_id, port

    def _peers(signal: dict) -> list[str]:
        peers = signal.get("to")
        rows = peers if isinstance(peers, list) else [peers]
        return [str(row) for row in rows if row is not None]

    # An authored power wire may name a connector-to-input connection while the
    # rail already owns its peer pin. Preserve that physical connection under
    # the rail's name, rather than creating a second signal net on the same pin.
    rails = (payload.get("power") or {}).get("rails") or {}
    bound_power: dict[str, set[str]] = {}
    for net, rail in rails.items():
        reference = rail.get("from") if isinstance(rail, dict) else None
        if reference:
            bound_power.setdefault(reference, set()).add(net)
    for identifier, requirement in by_id.items():
        catalog = catalogs.get(identifier)
        if catalog is None:
            continue
        bindings = dict(requirement.get("supply_bindings") or {})
        if requirement.get("supply") and identifier in supply_ports:
            bindings[supply_ports[identifier]] = requirement["supply"]
        for port, direction in catalog.directions.items():
            if direction != "power":
                continue
            nets = bound_power.setdefault(f"{identifier}.{port}", set())
            if _reference_port_name(port):
                nets.add(GND_NET)
            for net in (
                bindings.get(port), (requirement.get("ties") or {}).get(port),
                (requirement.get("reference_bindings") or {}).get(port),
            ):
                if net in rails or net == GND_NET:
                    nets.add(net)
    retained = []
    for signal in signals:
        references = [signal.get("from"), *_peers(signal)]
        endpoints = [_endpoint(reference) for reference in references]
        if not endpoints or any(
            endpoint is None or catalogs.get(endpoint[0]) is None
            or catalogs[endpoint[0]].directions.get(endpoint[1]) != "power"
            for endpoint in endpoints
        ):
            retained.append(signal)
            continue
        known = set().union(*(bound_power.get(reference, set()) for reference in references))
        net = next(iter(known)) if len(known) == 1 else None
        if net in (None, GND_NET) or (
            (signal.get("name") in rails or signal.get("name") == GND_NET) and signal["name"] != net
        ) or any(
            not bound_power.get(reference)
            and by_id[identifier].get("role") != "connector"
            and port != _supply_port(catalogs[identifier], net)
            for reference, (identifier, port) in zip(references, endpoints)
        ):
            retained.append(signal)
            continue
        for reference, (identifier, port) in zip(references, endpoints):
            if not bound_power.get(reference):
                by_id[identifier].setdefault("supply_bindings", {})[port] = net
                bound_power[reference] = {net}
    signals = retained
    payload["signals"] = signals

    def _duplicates_a_binding(reference: str) -> bool:
        parts = _endpoint(reference)
        if parts is None:
            return False
        requirement_id, port = parts
        requirement = by_id.get(requirement_id)
        if requirement is None:
            return False
        key = port.casefold()
        if _reference_port_name(key):
            return True
        # Only the port actually fed by `supply` is redundant. An amplifier's
        # `input` carries a signal while its `vdd` carries the supply.
        return key == supply_ports.get(requirement_id)

    kept: list[dict] = []

    def _rail_entry_the_signal_carries(signal: dict) -> tuple[str, str, str] | None:
        """(rail, requirement id, port) when this duplicate signal is a rail's only entry.

        A signal that restates a rail its peer requirement already declares is dropped -- unless
        that rail names no source of its own (`from` null), in which case this signal *is* how the
        rail reaches the board, and dropping it takes the contact with it. Live 2026-09-25: the
        host 5 V input contact of a header disappeared exactly this way, leaving the board's input
        rail with no physical source and nothing in the diagnostics to show for it.
        """
        rail: str | None = None
        for peer in _peers(signal):
            parts = _endpoint(peer)
            requirement = by_id.get(parts[0]) if parts else None
            if requirement is None:
                continue
            key = parts[1].casefold()
            if key == supply_ports.get(parts[0]):
                rail = str(requirement["supply"])
        if rail is None:
            return None
        declared = ((payload.get("power") or {}).get("rails") or {}).get(rail)
        if not isinstance(declared, dict) or declared.get("from"):
            return None
        source = _endpoint(signal.get("from"))
        if source is None or source[0] not in by_id:
            return None
        return rail, source[0], source[1]

    def _ground_contact_the_signal_returns(signal: dict) -> tuple[str, str] | None:
        """(requirement id, port) when this dropped duplicate signal *is* a contact's ground.

        A signal whose every peer is a return pin is that peer's own ground connection, so the
        signal statement is redundant -- but only for the peers. Its source is a real contact on
        the board (a connector's return screw, a switch's ground pin), and no other part of the
        design says what that contact carries. Dropping the signal therefore dropped the contact
        and left the part unbuildable (live servo-driver-16 runs r13/r14/r15: the power terminal's
        `negative` contact disappeared and the reviewed 2-contact terminal refused for declaring
        one contact). The tie keeps the one fact the signal stated.
        """
        parts = [_endpoint(peer) for peer in _peers(signal)]
        if not parts or any(part is None for part in parts):
            return None
        if not all(_reference_port_name(part[1].casefold()) for part in parts):
            return None
        source = _endpoint(signal.get("from"))
        if source is None or source[0] not in by_id:
            return None
        if _reference_port_name(source[1].casefold()) or _supply_port_name(source[1].casefold()):
            return None
        return source[0], source[1]

    dropped: list[str] = []
    rail_entries: list[tuple[str, str, str]] = []
    ground_entries: list[tuple[str, str]] = []
    for signal in signals:
        peers = _peers(signal)
        if peers and all(_duplicates_a_binding(peer) for peer in peers):
            entry = _rail_entry_the_signal_carries(signal)
            if entry is not None:
                rail_entries.append(entry)
            ground = _ground_contact_the_signal_returns(signal)
            if ground is not None:
                ground_entries.append(ground)
            dropped.append(str(signal.get("name") or ""))
            continue
        kept.append(signal)
    if not dropped and not any(
        isinstance(entry, dict)
        and (entry.get("supply_rail") or entry.get("reference_domain"))
        for row in requirements
        for entry in (row.get("declared_ports") or [])
    ):
        return payload

    carried = set()
    for signal in kept:
        for reference in [signal.get("from"), *_peers(signal)]:
            parts = _endpoint(reference) if reference is not None else None
            if parts is not None:
                carried.add((parts[0].casefold(), parts[1].casefold()))
    # A rail whose only entry was a signal that restated it keeps that contact: the tie names the
    # rail on the contact the signal named, which is the one statement the compiler cannot derive
    # from anywhere else. A contact a kept signal still names is left alone (the tie normalizer
    # would clear it and the compiler would refuse the two names on one pin).
    for rail, requirement_id, port in rail_entries:
        if (requirement_id.casefold(), port.casefold()) in carried:
            continue
        ties = by_id[requirement_id].setdefault("ties", {})
        if isinstance(ties, dict):
            ties.setdefault(port, rail)
    # The same rule for a return contact: the dropped signal named a real contact on the board and
    # the grounded peers it reached, so the contact keeps ground as its tie. A contact a kept signal
    # or a stated tie still names is left exactly as written.
    for requirement_id, port in ground_entries:
        requirement = by_id.get(requirement_id)
        if requirement is None or (requirement_id.casefold(), port.casefold()) in carried:
            continue
        ties = requirement.setdefault("ties", {})
        if isinstance(ties, dict):
            ties.setdefault(port, GND_NET)
    completed_requirements: list[dict] = []
    for requirement in requirements:
        declared = requirement.get("declared_ports")
        if not isinstance(declared, list):
            completed_requirements.append(requirement)
            continue
        requirement_id = str(requirement.get("id") or "").casefold()
        rows = []
        for entry in declared:
            if (
                isinstance(entry, dict)
                and (requirement_id, str(entry.get("key") or "").casefold()) in carried
                and (entry.get("supply_rail") or entry.get("reference_domain"))
            ):
                rows.append(
                    {
                        key: value
                        for key, value in entry.items()
                        if key not in ("supply_rail", "reference_domain")
                    }
                )
            else:
                rows.append(entry)
        completed_requirements.append({**requirement, "declared_ports": rows})
    completed = dict(payload)
    completed["signals"] = kept
    completed["requirements"] = completed_requirements
    # A dropped signal can prove which physical input contact sources a rail.
    # Preserve that fact only when it identifies one connector, never when
    # several entry contacts compete or the source is an internal signal.
    for rail in {entry[0] for entry in rail_entries}:
        entries = [
            (requirement_id, port)
            for name, requirement_id, port in rail_entries
            if name == rail and by_id[requirement_id].get("role") in {"connector", "power_input"}
            and (requirement_id.casefold(), port.casefold()) not in carried
        ]
        rail_row = ((completed.get("power") or {}).get("rails") or {}).get(rail)
        if len(entries) == 1 and isinstance(rail_row, dict) and not rail_row.get("from"):
            rail_row["from"] = f"{entries[0][0]}.{entries[0][1]}"
    _complete_enable_jumper_requirements(completed)
    return completed


def _supply_port_name(port: str) -> bool:
    """Whether a published port key *is* a supply input (`vdd`, `vbus_5v`)."""
    return any(port == token or port.startswith(f"{token}_") for token in _SUPPLY_TOKENS)


def _reference_port_name(port: str) -> bool:
    """Whether a published port key *is* the return (`gnd`, `gnd_field`)."""
    return port in _REFERENCE_PORTS or any(
        port.startswith(f"{token}_") for token in _REFERENCE_TOKENS
    )


def _catalog(
    requirement: IntentRequirement,
    recipes: tuple[RegisteredRecipe, ...],
    lowerers: dict[str, RegisteredLowerer],
) -> _Catalog | None:
    """One requirement's port vocabulary: curated recipe, lowerer family, or declared interface."""
    matches = list(_family_recipes(requirement.family, recipes))
    selected = _recipe_for_exact(requirement.exact_part, recipes)
    if selected and _fixed_lowerer_owns_part(requirement, lowerers, recipes):
        selected = None
    selected = _recipe_containing_exact_part(requirement, matches, selected) or selected
    if len(matches) == 1 and matches[0].definition.family == TPS54331_3V3_SHUNT_CONTROLS.family and (
        not requirement.exact_part or requirement.exact_part.casefold() == "tps54331ddar"
    ):
        selected = matches[0]
    if selected is not None and selected not in matches:
        matches.append(selected)
    if selected is None and matches:
        defaults = [recipe for recipe in matches if recipe.definition.default_for_family]
        selected = (
            defaults[0] if len(defaults) == 1 else (matches[0] if len(matches) == 1 else None)
        )
    if (
        selected is not None
        and requirement.role == "mcu_core"
        and requirement.programming in {"uart", "rom_uart"}
    ):
        variant = _rom_uart_variant_for(selected.definition, recipes)
        if variant is not None and variant.definition.maturity == "production":
            selected = variant
    if selected is not None:
        definition = selected.definition
        return _Catalog(
            directions={port.name: port.direction for port in definition.ports},
            source="recipe",
            recipe=selected,
            required=frozenset(port.name for port in definition.ports if port.required),
            groundable=frozenset(port.name for port in definition.ports if port.allow_ground),
            default_ties={
                port.name: port.default_tie
                for port in definition.ports
                if port.default_tie is not None
            },
        )
    if requirement.family in lowerers:
        lowerer = lowerers[requirement.family]
        names = {
            key.lower()
            for key in (
                *lowerer.port_keys,
                *lowerer.required_port_keys,
                *(key for key, _direction in lowerer.port_directions),
            )
            if key.isidentifier()
        }
        return _Catalog(
            directions={
                name: direction
                for name in names
                if (direction := lowerer_port_direction(lowerer, name)) is not None
            },
            source="lowerer",
            lowerer=lowerer,
        )
    if requirement.declared_ports:
        return _Catalog(
            directions={port.key: port.direction for port in requirement.declared_ports},
            source="declared",
        )
    return None


def _resolve_port(
    requirement: IntentRequirement, catalog: _Catalog, name: str
) -> tuple[str, str] | None:
    """The canonical (port key, direction) `name` denotes on this requirement, or None."""
    if catalog.recipe is not None:
        name = canonical_fixed_i2c_port(catalog.recipe.definition, name)
    if catalog.recipe is not None and name in catalog.recipe.definition.local_reset_aliases:
        return None  # a recipe-owned reset is never an allocatable application GPIO
    if catalog.lowerer is not None:
        name = lowerer_canonical_port_name(catalog.lowerer, name)
        if catalog.lowerer.lowerer_id == "reviewed-jst-xh-connector@1":
            claim = next((port for port in requirement.declared_ports if port.key == name), None)
            if claim is not None and claim.pin is not None:
                exact_contact = f"pin{claim.pin}"
                if lowerer_port_direction(catalog.lowerer, exact_contact) is None:
                    return None
                if lowerer_port_direction(catalog.lowerer, name) is not None and name != exact_contact:
                    return None
                return exact_contact, claim.direction
    direction = _direction(catalog, requirement, name)
    if direction is not None:
        return name, direction
    for port, aliases in _PORT_ALIASES.items():
        if port not in catalog.directions:
            continue
        if _net_identity(name) in {_net_identity(alias) for alias in (port, *aliases)}:
            return port, catalog.directions[port]
    return None


def _edge_label(target: str) -> str | None:
    if not target.startswith(EDGE_PREFIX):
        return None
    label = target[len(EDGE_PREFIX) :].strip().upper().replace(" ", "_").replace("-", "_")
    return label or None


#: Two rails sourced from one port are the same node when their voltages agree this closely; the
#: module already reads the USB 5 V rail with this tolerance.
_RAIL_ALIAS_TOLERANCE_V = 0.5


def _merge_alias_rails(
    intent: ArchitectureIntent,
) -> tuple[ArchitectureIntent, list[tuple[str, str, str]]]:
    """Collapse rails that name one node twice: same normalized source port, same voltage.

    ``{"VBUS": {"from": "usb.vbus", "voltage": 5.0}, "+5V": {"from": "usb.vbus", ...}}`` is one
    node declared twice, and a port carries one net: the second rail's bind is refused
    (`conflicting_port_binding`), so a model that keeps re-emitting the same draft never gets a
    different answer. The first-declared key wins, every alias key is dropped, and every rail
    reference is rewritten to it. Returns the merged intent plus one ``(alias, canonical,
    from_ref)`` row per collapsed alias, for the caller's advisory.

    Deliberately narrow: only rails that declare a source port are considered, their voltages
    must agree within `_RAIL_ALIAS_TOLERANCE_V`, and an alias a signal names is left alone (that
    conflict is the separate `signal_conflicts_with_rail` refusal). A rail-vs-signal conflict, a
    voltage conflict, and two genuinely different source ports refuse exactly as before.
    """
    by_source: dict[str, list[str]] = {}
    for name, rail in intent.power.rails.items():
        if rail.from_ref is None:
            continue
        by_source.setdefault(_net_identity(rail.from_ref), []).append(name)
    signal_names = {_net_identity(signal.name) for signal in intent.signals}
    aliases: dict[str, str] = {}
    merges: list[tuple[str, str, str]] = []
    for names in by_source.values():
        canonical = names[0]
        for alias in names[1:]:
            if _net_identity(alias) in signal_names:
                continue
            if (
                abs(intent.power.rails[alias].voltage - intent.power.rails[canonical].voltage)
                > _RAIL_ALIAS_TOLERANCE_V
            ):
                continue
            aliases[alias] = canonical
            merges.append(
                (alias, canonical, str(intent.power.rails[canonical].from_ref))
            )
    if not aliases:
        return intent, []

    def canonical(name: str | None) -> str | None:
        return aliases.get(name, name)

    def rewrite(mapping: dict[str, str]) -> dict[str, str]:
        return {key: canonical(value) for key, value in mapping.items()}

    requirements = [
        row.model_copy(
            update={
                "supply": canonical(row.supply),
                "supply_bindings": rewrite(row.supply_bindings),
                "reference_bindings": rewrite(row.reference_bindings),
                "ties": rewrite(row.ties),
                "declared_ports": [
                    port.model_copy(
                        update={
                            "supply_rail": canonical(port.supply_rail),
                            "reference_domain": canonical(port.reference_domain),
                        }
                    )
                    for port in row.declared_ports
                ],
            }
        )
        for row in intent.requirements
    ]
    signals = [
        signal.model_copy(update={"rails": [canonical(name) for name in signal.rails]})
        for signal in intent.signals
    ]
    return (
        intent.model_copy(
            update={
                "requirements": requirements,
                "signals": signals,
                "power": intent.power.model_copy(
                    update={
                        "rails": {
                            name: rail
                            for name, rail in intent.power.rails.items()
                            if name not in aliases
                        }
                    }
                ),
            }
        ),
        merges,
    )


def _append_data_logger_storage(
    intent: ArchitectureIntent, functional_spec: object | None,
) -> tuple[ArchitectureIntent, str | None]:
    """Complete a committed logger block using its MCU's already-declared I2C bus."""
    rows = (
        functional_spec.get("blocks")
        if isinstance(functional_spec, Mapping)
        else getattr(functional_spec, "blocks", ())
    )
    blocks = []
    for row in rows or ():
        data = row if isinstance(row, Mapping) else row.model_dump()
        if data.get("category") == "process" and re.search(
            r"\b(?:data[ -]?(?:logger|logging)|logged\s+(?:data|measurements|readings))\b",
            f"{data.get('name', '')} {data.get('purpose', '')}", re.I,
        ):
            blocks.append(data)
    if not blocks or any(row.family == "i2c-eeprom-256k" for row in intent.requirements):
        return intent, None
    if len(blocks) != 1:
        return intent, "Data-logger storage needs one unambiguous committed processing block."
    mcus = [row for row in intent.requirements if row.role == "mcu_core" and row.supply]
    if len(mcus) != 1:
        return intent, "Data-logger storage needs one declared MCU supply and I2C owner."
    mcu = mcus[0]
    grounds = set(mcu.reference_bindings.values()) or {GND_NET}
    if len(grounds) != 1:
        return intent, "Data-logger storage needs one declared MCU reference domain."
    signals = list(intent.signals)
    matched: dict[str, int] = {}
    for aliases, capability in FIXED_INTERFACES["i2c_controller"]:
        storage_port = capability.removeprefix("i2c-")
        references = {f"{mcu.id}.{alias}" for alias in aliases}
        hits = [
            index for index, signal in enumerate(signals)
            if references.intersection((signal.from_ref, *signal.peers()))
        ]
        if not hits or len({signals[index].name for index in hits}) != 1:
            return intent, f"Data-logger storage needs one unambiguous existing i2c_{storage_port} bus."
        matched[storage_port] = hits[0]
    if len({signals[index].name for index in matched.values()}) != 2:
        return intent, "Data-logger I2C data and clock must be distinct nets."
    storage_id = "data_logger_storage"
    sheet = IntentSheet(
        name="NONVOLATILE STORAGE", stem="NONVOLATILE_STORAGE", role="storage",
        function="Writable I2C nonvolatile storage for the committed data-logger block",
    )
    if any(row.id == storage_id for row in intent.requirements) or any(
        row.name == sheet.name or row.stem == sheet.stem for row in intent.sheets
    ):
        return intent, "Declare the existing storage owner explicitly as an I2C EEPROM requirement."
    block = blocks[0]
    requirement = IntentRequirement(
        id=storage_id, sheet=sheet.name, role="bus_interface", family="i2c-eeprom-256k",
        exact_part="24LC256T-I/SN", supply=mcu.supply,
        reference_bindings={"gnd": next(iter(grounds))},
        functional_blocks=[block["name"]],
    )
    for storage_port, index in matched.items():
        signal = signals[index]
        signals[index] = signal.model_copy(
            update={"to": [*signal.peers(), f"{storage_id}.{storage_port}"]},
        )
    return intent.model_copy(update={
        "sheets": [*intent.sheets, sheet],
        "requirements": [*intent.requirements, requirement],
        "signals": signals,
    }), None


CAN_INTERFACE_PROTOCOLS = frozenset({"can", "can-bus", "classical-can"})


def _claims_can_interface(intent: ArchitectureIntent, connector: IntentRequirement) -> bool:
    """The reviewed DE-9 uses its named CAN pins, not a generic serial mapping."""
    links = {(signal.from_ref, peer) for signal in intent.signals for peer in signal.peers()}
    return any(
        row.family == "can-node-3v3" and row.exact_part == "SN65HVD230"
        and {(f"{row.id}.canh", f"{connector.id}.can_h"),
             (f"{row.id}.canl", f"{connector.id}.can_l")} <= links
        for row in intent.requirements
    )


def derive_architecture(
    intent: ArchitectureIntent | dict,
    functional_spec: object | None = None,
) -> Architecture:
    """Turn an intent-shaped slot into the canonical `Architecture`.

    `functional_spec` is the committed functional-spec slot when the caller has it: a derived
    requirement claims the exact block that asked for it, and only that slot names the block.

    Raises `ArchitectureIntentError` carrying *every* blocking refusal at once, so a rejected draft
    names all the parts, ports and rails it could not derive wiring from in a single answer.
    """
    intent = ArchitectureIntent.model_validate(intent)
    range_diagnostics = []
    for identifier, bounds in required_input_voltage_ranges(intent.obligations):
        owner = next((row for row in intent.requirements if identifier in row.obligation_ids), None)
        range_diagnostics.append(IntentDiagnostic(
            code="input_voltage_range_unqualified",
            message=input_voltage_range_unqualified(bounds),
            requirement_id=owner.id if owner else None,
            sheet=owner.sheet if owner else None,
            evidence=[f"obligation={identifier}"],
        ))
    if range_diagnostics:
        raise ArchitectureIntentError(range_diagnostics)
    intent = _complete_pd_power_paths(intent.model_copy(deep=True))
    intent, storage_diagnostic = _append_data_logger_storage(intent, functional_spec)
    recipes = tuple(registered_recipes())
    lowerers = {family: row for row in registered_lowerers() for family in row.families}
    diagnostics: list[IntentDiagnostic] = []
    advisories: list[IntentDiagnostic] = []

    def _fail(code: str, message: str, **kw) -> None:
        diagnostics.append(IntentDiagnostic(code=code, message=message, **kw))
    if storage_diagnostic:
        _fail("data_logger_storage_contract", storage_diagnostic)

    def _advise(code: str, message: str, **kw) -> None:
        """Record a property that could not be *proven*; the design still compiles.

        RECORD half of the BLOCK-vs-RECORD bar (design-yield-recovery plan §4.3): the board is
        very likely fine, what is missing is proof. The row is carried on
        `Architecture.advisories` and mirrored into `assumptions`, so the artifact says what the
        board shipped with; it is never a refusal and never capped (plan D6).
        """
        row = IntentDiagnostic(code=code, message=message, severity="advisory", **kw)
        advisories.append(row)
        derived_notes.append(f"advisory [{code}]: {message}")

    # Statements the compiler derived rather than read off the draft, and the signal renames a
    # rail that owns a pin forced: both are carried into the review's assumptions.
    renamed: list[str] = []
    derived_notes: list[str] = []

    # One node declared twice (two rails from one source port) is normalized before anything
    # reads `intent.power.rails`, so the draft designs the board it described instead of being
    # refused for saying the same thing twice.
    intent, rail_merges = _merge_alias_rails(intent)
    for alias, canonical_rail, from_ref in rail_merges:
        _advise(
            "rail_alias_merged",
            f"rail {alias!r} is the same node as {canonical_rail!r} "
            f"(both declared from {from_ref!r}); the design carries one rail",
        )

    sheets = [
        Sheet(
            name=row.name,
            stem=row.stem,
            function=row.function,
            from_library=row.from_library,
            library_instance=row.library_instance,
            replication_group=row.replication_group,
            replication_instance=row.replication_instance,
        )
        for row in intent.sheets
    ]
    sheet_by_stem = {row.stem: row for row in sheets}
    sheet_names = {row.name for row in sheets}

    models_by_id: dict[str, IntentRequirement] = {}
    for row in intent.requirements:
        if row.id in models_by_id:
            _fail(
                "duplicate_requirement_id",
                f"requirement id {row.id!r} is declared twice",
                requirement_id=row.id,
            )
        models_by_id[row.id] = row
    # The immutable row content lives once, on the intent's own top-level obligations; a
    # requirement names the ones it implements. Every consumer below reads the resolved rows,
    # never a model-authored copy.
    obligations_by_id = {row.original_obligation_id: row for row in intent.obligations}

    def _owned_obligations(requirement: IntentRequirement) -> list[RequirementObligation]:
        return [
            obligations_by_id[identifier]
            for identifier in requirement.obligation_ids
            if identifier in obligations_by_id
        ]
    for row in intent.requirements:
        if row.sheet not in sheet_names:
            _fail(
                "unknown_requirement_sheet",
                f"requirement {row.id!r} names sheet {row.sheet!r}, which is not declared",
                requirement_id=row.id,
                sheet=row.sheet,
                evidence=sorted(sheet_names),
            )

    catalogs: dict[str, _Catalog] = {}
    requirements: dict[str, CircuitRequirement] = {}
    for row in intent.requirements:
        if row.sheet not in sheet_names:
            continue
        # A generic external-strip construction is not a promise of a particular
        # connector. Select the reviewed header variant only when the retained
        # physical obligation calls for it; do not replace a named real part.
        owned = _owned_obligations(row)
        physical = {
            obligation.component_class.casefold()
            for obligation in owned if obligation.kind == "physical"
        }
        if (
            row.family == "ws2812-external-strip"
            and row.exact_part in {None, "WS2812-EXTERNAL-STRIP"}
            and "pin-header" in physical
            and "screw-terminal" not in physical
        ):
            row = row.model_copy(update={
                "family": "ws2812-external-strip-header",
                "exact_part": "WS2812-EXTERNAL-STRIP-HEADER",
            })
            models_by_id[row.id] = row
            derived_notes.append(
                f"{row.id}: selected the reviewed WS2812 output with 3-pin header "
                "for the requested pin-header; header rating is 3 A per contact "
                "and actual supported load is limited by the complete power path (derived)"
            )
        catalog = _catalog(row, recipes, lowerers)
        for obligation in _owned_obligations(row):
            if obligation.kind != "external_interface":
                continue
            definition = catalog.recipe.definition if catalog and catalog.recipe else None
            required = [port.name for port in definition.ports if port.required] if definition else []
            wired = {pin.net for pin in definition.pins} if definition else set()
            recipe_witness = (
                definition is not None
                and obligation.protocol in definition.external_interface_protocols
                and bool(required)
                and set(required) <= wired
            )
            lowerer_witness = (
                catalog is not None and catalog.lowerer is not None
                and (
                    lowerer_supports_external_interface(row.family, obligation.protocol)
                    # An explicitly committed SPI claim is conditional on a fixed,
                    # reviewed controller; it is not a general header capability.
                    or (obligation.protocol == SPI_HEADER_PROTOCOL
                        and row.role == "connector" and not row.standard_stacking_role
                        and catalog.lowerer.lowerer_id == "pin-header@1")
                )
            )
            # A buffered voltage output spans its follower and off-board connector;
            # the header alone has no analog-output capability.
            from kicraft.design import reviewed_servo
            from kicraft.design.reviewed_composition import composite_port

            composite_witness = composite_port(intent, row, obligation.protocol)
            pwm_witness = (
                obligation.protocol in reviewed_servo.PWM_PROTOCOLS
                and reviewed_servo.claims_pwm_output(intent, row)
            )
            can_witness = (
                class_key(obligation.protocol) in CAN_INTERFACE_PROTOCOLS
                and row.role == "connector"
                and row.exact_part == "DS1034-09FUNSi44"
                and catalog is not None and catalog.lowerer is not None
                and catalog.lowerer.lowerer_id == "reviewed-de9-connector@1"
                and _claims_can_interface(intent, row)
            )
            # Lowerer contacts are checked after binding, then the delivered BOM
            # must witness the complete reviewed graph at the same physical gate.
            if not (recipe_witness or lowerer_witness or composite_witness or pwm_witness or can_witness):
                _fail(
                    "external_interface_unrealized",
                    f"requirement {row.id!r} must select a reviewed construction for "
                    f"external interface {obligation.protocol!r} with physically wired ports",
                    requirement_id=row.id,
                    sheet=row.sheet,
                )
            elif obligation.protocol == "addressable-led-string-unspecified":
                derived_notes.append(
                    f"{row.id}: unspecified addressable LED string protocol defaults to "
                    "WS2812; the original interface obligation remains unspecified (derived)"
                )
        if catalog and catalog.recipe and any(
            obligation.kind == "external_interface" for obligation in owned
        ):
            from kicraft.design.part_identity import reviewed_part

            definition = catalog.recipe.definition
            for connector_class in physical & {"pin-header", "screw-terminal"}:
                if not any(
                    (record := reviewed_part(part.mpn or part.value)) is not None
                    and connector_class in record.physical_features
                    and record.symbol == part.symbol and record.footprint == part.footprint
                    for part in definition.parts
                ):
                    _fail(
                        "external_interface_connector_unrealized",
                        f"requirement {row.id!r} must use a reviewed {connector_class} "
                        "in its external interface construction; a different connector "
                        "does not satisfy the physical obligation",
                        requirement_id=row.id,
                        sheet=row.sheet,
                    )
        if catalog is None:
            continue  # model-owned, or refused below once we know whether a signal needs its pins
        catalogs[row.id] = catalog
        declared_ports = list(row.declared_ports)
        if declared_ports and row.exact_part:
            from kicraft.design.part_identity import reviewed_part
            from kicraft.design.synthesis.symbol_pinout import lookup_pins

            record = reviewed_part(row.exact_part)
            # A declared contact belongs to the physical package, not schematic unit 1.
            pinout = lookup_pins(record.symbol, all_units=True) if record is not None else None
            symbol_pins = (pinout or {}).get("pins", [])
            if symbol_pins:
                numbers = {pin["number"] for pin in symbol_pins}
                stated_contacts = (
                    _stated_contact_count(_owned_obligations(row)) if row.role == "connector" else 0
                )
                if stated_contacts > len(numbers):
                    _fail(
                        "reviewed_part_insufficient_contacts",
                        (
                            f"requirement {row.id!r} retains a {stated_contacts}-contact "
                            f"obligation, but {row.exact_part!r}'s reviewed symbol "
                            f"{record.symbol!r} has only {len(numbers)} contacts. Its declared "
                            "interface may leave unused contacts unbound, but it cannot make "
                            "the exact part larger. Choose a real part that meets the retained "
                            "obligation; no family or exact part was substituted."
                        ),
                        requirement_id=row.id,
                        sheet=row.sheet,
                        evidence=[f"{pin['number']}={pin['name']}" for pin in symbol_pins],
                    )
                names: dict[str, set[str]] = {}
                for pin in symbol_pins:
                    names.setdefault(pin["name"], set()).add(pin["number"])
                invalid = []
                for index, port in enumerate(declared_ports):
                    if port.pin is None or port.pin in numbers:
                        continue
                    matches = names.get(port.pin, set())
                    if len(matches) == 1:
                        declared_ports[index] = port.model_copy(update={"pin": next(iter(matches))})
                    else:
                        invalid.append(f"{port.key}={port.pin}")
                if invalid:
                    _fail(
                        "declared_port_unknown_contact",
                        f"requirement {row.id!r} claims contacts {invalid} on "
                        f"{row.exact_part!r}, but its reviewed symbol {record.symbol!r} "
                        f"has only {sorted(numbers)}. Use actual contact numbers or unique "
                        "published pin names; choose a different real part if the required "
                        "contacts are absent. No family or exact part was substituted.",
                        requirement_id=row.id,
                        sheet=row.sheet,
                        evidence=[f"{pin['number']}={pin['name']}" for pin in symbol_pins],
                    )
        exact_part = row.exact_part
        if exact_part is None and catalog.recipe is not None:
            definition = catalog.recipe.definition
            # A family catalog proves the logical ports, not an exact part
            # commitment. Defer that decision when another reviewed MCU can
            # realize the same catalog with different pin resources.
            if row.role != "mcu_core" or not any(
                _pin_recipe_alternatives(row.family, definition, recipes)
            ):
                exact_part = definition.exact_part
        elif exact_part is None and catalog.lowerer is not None:
            exact_part = catalog.lowerer.reviewed_exact_part
        requirements[row.id] = CircuitRequirement(
            id=row.id,
            sheet=row.sheet,
            role=row.role,
            standard_stacking_role=row.standard_stacking_role,
            family=row.family,
            exact_part=exact_part,
            parameters=dict(row.parameters),
            interfaces=list(row.interfaces),
            functional_blocks=list(row.functional_blocks),
            declared_interface=(
                DeclaredInterfaceClaim(ports=declared_ports)
                if declared_ports
                else None
            ),
            obligations=_owned_obligations(row),
        )
    standard_port_bindings: dict[str, dict[str, str]] = {}
    # Requirements whose stacking pin/net map was refused: their authored `ties` are the same
    # wrong map, so reporting each net once more teaches nothing.
    refused_stacking: set[str] = set()
    stacking_requirements = [
        row for row in intent.requirements if row.standard_stacking_role is not None
    ]
    if intent.standard_form_factor is not None or stacking_requirements:
        template = get_template(intent.standard_form_factor)
        if template is None or not template.validated:
            _fail(
                "unsupported_standard_stacking_interface",
                "stacking headers require one approved, validated standard_form_factor template",
                evidence=[intent.standard_form_factor or "(none)"],
            )
        else:
            expected = {connector.role: connector for connector in template.fixed_connectors}
            actual = {row.standard_stacking_role: row for row in stacking_requirements}
            if len(actual) != len(stacking_requirements) or set(actual) != set(expected):
                _fail(
                    "incomplete_standard_stacking_interface",
                    (
                        f"standard {template.key!r} requires exactly its fixed connector roles; "
                        "do not replace them with a composite or arbitrary header"
                    ),
                    evidence=[*sorted(expected), *sorted(actual)],
                )
            # The four fixed connectors are ONE board interface, and the wiring stage may permute
            # which owner carries which template geometry, so their functional-block membership must
            # be identical: the proto-shield architecture gave the power connector an extra block
            # (that connector also serves POWER_INPUT) and the migration then refused the whole
            # netlist with "cannot redistribute standard ports across distinct functional owners".
            # Normalising to the block they all implement keeps the interface coherent; when they
            # agree on none, the refusal stays and names the disagreement.
            stacked = [requirements[row.id] for row in actual.values() if row.id in requirements]
            shared_blocks = (
                set.intersection(*(set(requirement.functional_blocks) for requirement in stacked))
                if stacked
                else set()
            )
            # Only an extra block that ANOTHER requirement still implements may be dropped:
            # a functional block with no implementation requirement is refused by the commit
            # ("functional block 'POWER_INPUT' has no implementation requirement on a sheet"),
            # so normalising must never orphan one. When the connector is that block's only
            # owner, its membership stays and the migration's own per-owner checks decide.
            orphans = {
                block
                for requirement in stacked
                for block in requirement.functional_blocks
                if block not in shared_blocks
                and not any(
                    block in other.functional_blocks
                    for other in requirements.values()
                    if other is not requirement
                )
            }
            if (
                shared_blocks
                and not orphans
                and any(
                    sorted(requirement.functional_blocks) != sorted(shared_blocks)
                    for requirement in stacked
                )
            ):
                for requirement in stacked:
                    requirement.functional_blocks = sorted(shared_blocks)
                derived_notes.append(
                    f"standard stacking connectors share the {sorted(shared_blocks)[0]!r} "
                    "interface block (derived)"
                )
            for role, connector in expected.items():
                row = actual.get(role)
                if row is None:
                    continue
                expected_ports = {
                    f"pin{index}": net for index, net in enumerate(connector.net_by_pin, start=1)
                }
                if (
                    row.id not in requirements
                    or row.role != "connector"
                    or row.family != "pin-header"
                    or row.exact_part is not None
                    or row.parameters != {"rows": 1, "gender": "female"}
                    or not row.functional_blocks
                ):
                    _fail(
                        "invalid_standard_stacking_owner",
                        (
                            f"stacking role {role!r} must be a generic female one-row pin-header "
                            "owned by an explicit stacking functional block"
                        ),
                        requirement_id=row.id,
                        sheet=row.sheet,
                    )
                    refused_stacking.add(row.id)
                    continue
                if row.ties and row.ties != expected_ports:
                    _fail(
                        "invalid_standard_stacking_pinmap",
                        f"stacking role {role!r} must use the template's exact pin/net map",
                        requirement_id=row.id,
                        sheet=row.sheet,
                        evidence=[f"{pin}={net}" for pin, net in expected_ports.items()],
                    )
                    refused_stacking.add(row.id)
                    continue
                if not row.ties:
                    # The template is the pin/net map; the role is the design statement. Derive the
                    # map the standard requires rather than asking for it back verbatim.
                    derived_notes.append(
                        f"{row.id}: stacking role {role!r} pinned from the "
                        f"{template.key!r} template (derived)"
                    )
                standard_port_bindings[row.id] = expected_ports

    signals = [row for item in intent.signals for row in item.expanded()]
    referenced = {row.from_ref.partition(".")[0] for row in signals}
    referenced |= {
        peer.partition(".")[0]
        for row in signals
        for peer in row.peers()
        if not peer.startswith(EDGE_PREFIX)
    }
    referenced |= {
        rail.from_ref.partition(".")[0]
        for rail in intent.power.rails.values()
        if rail.from_ref is not None
    }
    for requirement_id in sorted(referenced):
        if requirement_id in catalogs or requirement_id not in models_by_id:
            continue
        row = models_by_id[requirement_id]
        if row.declared_ports:
            continue
        # BLOCK, not RECORD, and measured rather than argued: with this downgraded the
        # requirement is not carried at all (no curated recipe, no declared interface, so it has
        # no catalog and never enters `requirements`), so the design ships with the part absent
        # from the netlist — and the obligation it owned then fails the ownership check one
        # validation later, under a message that no longer names the cause (2026-09-20: three of
        # three production drafts whose only advisory was this code died exactly that way). A
        # part with nothing implementing it is §4.1's BLOCK case, so the check that says so
        # stands; recording this class needs the architecture to carry an unverified interface
        # first, which is a move of its own.
        _fail(
            "unknown_part_refused",
            (
                f"requirement {row.id!r} ({row.family}"
                + (f", {row.exact_part}" if row.exact_part else "")
                + ") has no curated recipe and declares no interface; state the part's interface "
                "(`declared_ports`: one entry per pin function with a direction) so its wiring can "
                "be derived, or use a family with a curated recipe"
            ),
            requirement_id=row.id,
            sheet=row.sheet,
            evidence=[row.family, *([row.exact_part] if row.exact_part else [])],
        )

    # Endpoint bookkeeping: every port binding, with the direction it contributes to its net.
    bindings: dict[str, dict[str, str]] = {requirement_id: {} for requirement_id in requirements}
    endpoints: dict[str, list[tuple[str, str]]] = {}

    def _bind(requirement_id: str, port: str, net: str, direction: str, *, context: str) -> None:
        # A recipe's `power` port direction is not a sheet-boundary direction:
        # an endpoint that carries a rail on this sheet is bidirectional there.
        direction = "bidirectional" if direction == "power" else direction
        row = bindings.setdefault(requirement_id, {})
        existing = row.get(port)
        if existing is not None and existing != net:
            catalog = catalogs.get(requirement_id)
            # A supply or reference pin conflict has one repair, and it is not "bind another
            # port": the rail/ground already tied to this pin IS its net, so the duplicate
            # connection is what goes. Say that instead of sending the draft port-shopping.
            rail_bound = existing in intent.power.rails or existing == GND_NET
            if rail_bound and _supply_port_name(port):
                tail = (
                    f" and {existing!r} is the rail that feeds it: delete the connection that "
                    "duplicates the rail (a rail is distributed by declaring it under "
                    "power.rails, never by a second signal on the same pin)"
                )
            elif rail_bound and _reference_port_name(port):
                tail = (
                    f" and {existing!r} is the net tied to it: delete the connection that "
                    "duplicates it"
                )
            else:
                tail = (
                    ". For fan-out, keep ONE signal name and list every destination in its "
                    "`to` array. Independent signals need distinct real output contacts; "
                    "never move an output signal onto supply/reference contacts"
                    if direction == "output"
                    else ", so bind this connection to another of this requirement's ports"
                )
            _fail(
                "conflicting_port_binding",
                (
                    f"{context}: port {port!r} of {requirement_id!r} is already bound to "
                    f"{existing!r}, but this binding requests {net!r} — one port carries one net"
                    + tail
                    + (f" ({catalog.choices})" if catalog is not None else "")
                ),
                requirement_id=requirement_id,
                sheet=requirements[requirement_id].sheet,
                evidence=[
                    f"contact={requirement_id}.{port}", f"existing_net={existing}",
                    f"requested_net={net}", f"direction={direction}",
                ],
            )
            return
        bindings[requirement_id][port] = net
        sheet = requirements[requirement_id].sheet
        rows = endpoints.setdefault(net, [])
        # One sheet may touch a net more than one way (a driver and the connector it
        # feeds on the same sheet): keep each direction once, never merge them away.
        if (sheet, direction) not in rows:
            rows.append((sheet, direction))

    # A standard template's pin names are the HOST's labels (D5, A2, IOREF, RESET...), not
    # nets of this board: the shield only realizes a name when its own circuits use it (the
    # rails it draws from) or when another requirement already binds that net. Binding the
    # rest would put a template label on a net with a single pin, which is exactly the
    # dangling label §9.15 refuses -- and wiring an unused host pin to nothing is the honest
    # netlist. The port stays (a connector's physical size comes from its port count), so the
    # pin becomes a no-connect instead of disappearing from the header.
    realized_nets = {
        net
        for requirement_id, ports in bindings.items()
        if requirement_id not in standard_port_bindings
        for net in ports.values()
    }
    rail_names = set(intent.power.rails)
    # A curated core remains recipe-owned even when an author also publishes
    # package contacts.  Map only a validated declared contact that is exactly
    # one of the recipe primary-device supply/reference pins; the contact claim
    # itself remains on the requirement for later audit.
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "recipe" or catalog.recipe is None:
            continue
        model = models_by_id.get(requirement_id)
        if model is None or not model.declared_ports:
            continue
        primary_nets = {
            pin.pin: pin.net
            for pin in catalog.recipe.definition.pins
            if pin.role == "mcu" and pin.index == 0
        }
        supply = model.supply if model.supply in rail_names else (
            next(iter(rail_names)) if len(rail_names) == 1 else None
        )
        declared_primary_ports = {
            primary_nets.get(declared.pin or "")
            for declared in requirements[requirement_id].declared_interface.ports
        }
        if {"vdd", "gnd"} & declared_primary_ports:
            if supply is not None:
                _bind(requirement_id, "vdd", supply, "power", context="validated declared MCU supply interface")
            _bind(requirement_id, "gnd", GND_NET, "power", context="validated declared MCU supply interface")
        for declared in requirements[requirement_id].declared_interface.ports:
            recipe_port = primary_nets.get(declared.pin or "")
            if recipe_port == "gnd":
                _bind(requirement_id, "gnd", GND_NET, "power", context="validated declared MCU contact")
            elif recipe_port == "vdd" and supply is not None:
                _bind(requirement_id, "vdd", supply, "power", context="validated declared MCU contact")
    for requirement_id, ports in standard_port_bindings.items():
        for port, net in ports.items():
            # A power/ground pin of a standard shield IS that rail (the board is powered
            # through it), so it stays bound even when this design names its own rail
            # differently; only the signal labels are host-side names this board may never
            # realize.
            host_label = net != "NC" and not (
                net in realized_nets or net in rail_names or is_power_or_ground_name(net)
            )
            if net == "NC" or host_label:
                bindings[requirement_id][port] = "NC"
            else:
                _bind(
                    requirement_id,
                    port,
                    net,
                    "bidirectional",
                    context="standard stacking interface",
                )

    def _lookup(reference: str, *, context: str) -> _SheetRef | None:
        """`<requirement_id>.<port>`, any accepted alias -> the canonical endpoint."""
        requirement_id, separator, port_name = reference.partition(".")
        if not separator or not requirement_id or not port_name:
            _fail(
                "malformed_signal_ref",
                (
                    f"{context}: reference {reference!r} must be '<requirement_id>.<port>' or "
                    f"'{EDGE_PREFIX}<name>'"
                ),
            )
            return None
        if requirement_id not in models_by_id:
            # A reference may abbreviate the requirement it means (`hub` for `hub75`). Exactly
            # one declared id may match; an ambiguous or absent one stays a refusal.
            matches = [row.id for row in intent.requirements if row.id.startswith(requirement_id)]
            if len(matches) == 1:
                requirement_id = matches[0]
        requirement = requirements.get(requirement_id)
        if requirement is None:
            if requirement_id not in models_by_id:
                _fail(
                    "unknown_signal_requirement",
                    f"{context}: reference {reference!r} names an undeclared requirement",
                    requirement_id=requirement_id,
                    evidence=sorted(models_by_id),
                )
            return None  # a model-owned requirement already carries its own refusal, if any
        catalog = catalogs[requirement_id]
        resolved = _resolve_port(models_by_id[requirement_id], catalog, port_name.lower().strip())
        if resolved is None:
            _fail(
                "unknown_interface_port",
                (
                    f"{context}: {reference!r} names no port of requirement {requirement_id!r} "
                    f"({catalog.source} interface)"
                ),
                requirement_id=requirement_id,
                sheet=requirement.sheet,
                evidence=[f"ports={catalog.choices}", f"requested={port_name}"],
            )
            return None
        port, direction = resolved
        return _SheetRef(models_by_id[requirement_id], port, direction)

    # Connectors that expose a rail rather than draw from it (`supply` on a connector family).
    connector_rails: dict[str, str] = {}
    rail_source_contacts: dict[str, tuple[str, str]] = {}
    for net, rail in intent.power.rails.items():
        if rail.from_ref is None:
            continue
        source = _lookup(rail.from_ref, context=f"rail {net!r}")
        if source is None:
            continue
        _bind(source.requirement.id, source.port, net, "output", context=f"rail {net!r}")
        rail_source_contacts[net] = (source.requirement.id, source.port)

    for requirement_id, requirement in requirements.items():
        row = models_by_id[requirement_id]
        catalog = catalogs[requirement_id]
        # Which ports the design's own signals bind, before any statement about them is read.
        signal_ports = {
            resolved[0]
            for item in signals
            for peer in (item.from_ref, *item.peers())
            if peer.partition(".")[0] == requirement_id
            and (resolved := _resolve_port(row, catalog, peer.partition(".")[2])) is not None
        }
        # `supply_rail`/`reference_domain` on a declared port name the net the PIN IS TIED TO.
        # A draft that writes `reference_domain: GND` (and `supply_rail: <its own supply>`) on
        # every port means the *domain* the signal belongs to, and the field name cannot tell the
        # two meanings apart. Where the compiler already knows the owner it takes it and reports
        # the domain statement instead of refusing the draft for it:
        #   * a port the design's own signals bind belongs to that signal — and a rail that *feeds*
        #     the requirement (`supply`), or ground, is exactly a domain statement about it;
        #   * a port that *is* a supply input keeps its rail and drops the reference, which is the
        #     precedence this compiler already applies to `supply_bindings`.
        # A statement the compiler cannot place either way stays a refusal below, and an unrelated
        # net on a signal's pin stays `conflicting_port_binding` (two nets, one pin).
        domain_statements: set[str] = set()
        reference_dropped_by_supply: set[str] = set()
        for port in row.declared_ports:
            if _supply_port_name(port.key.casefold()) and port.supply_rail:
                if port.reference_domain:
                    reference_dropped_by_supply.add(port.key)
                continue
            if port.key not in signal_ports:
                continue
            if port.supply_rail and port.supply_rail == row.supply:
                domain_statements.add(port.key)
            elif port.reference_domain == GND_NET:
                domain_statements.add(port.key)
        for port in row.declared_ports:
            if port.key in reference_dropped_by_supply:
                derived_notes.append(
                    f"{requirement_id}.{port.key}: stated as both a supply input "
                    f"({port.supply_rail!r}) and a reference; the supply input owns the pin (derived)"
                )
            elif port.key in domain_statements and port.key not in bindings[requirement_id]:
                derived_notes.append(
                    f"{requirement_id}.{port.key}: stated "
                    + ", ".join(
                        statement
                        for statement in (
                            f"supply_rail={port.supply_rail!r}" if port.supply_rail else "",
                            f"reference_domain={port.reference_domain!r}"
                            if port.reference_domain
                            else "",
                        )
                        if statement
                    )
                    + " on a port the design's own signals bind: the signal owns the pin, and the "
                    "statement is its domain (derived)"
                )
        declared_supply = {
            port.key: port.supply_rail
            for port in row.declared_ports
            if port.supply_rail and port.key not in domain_statements
        }
        declared_references = {
            port.key: port.reference_domain
            for port in row.declared_ports
            if port.reference_domain
            and port.key not in domain_statements
            and port.key not in reference_dropped_by_supply
        }
        supply_bindings = {**declared_supply, **row.supply_bindings}
        stated_references = {**declared_references, **row.reference_bindings}
        # Both fields are optional refinements of a binding the compiler derives anyway. When one
        # draft states both for a pin, the supply input is the load-bearing fact (the pin is the
        # rail it draws from) and the reference statement is dropped, reported, never refused.
        reference_bindings = {
            port: net for port, net in stated_references.items() if port not in supply_bindings
        }
        for port in sorted(set(stated_references) - set(reference_bindings)):
            derived_notes.append(
                f"{requirement_id}.{port}: stated as both a supply input "
                f"({supply_bindings[port]!r}) and a reference; the supply input owns the pin (derived)"
            )
        if set(declared_supply) & set(row.supply_bindings) and any(
            declared_supply[port] != row.supply_bindings[port]
            for port in set(declared_supply) & set(row.supply_bindings)
        ):
            _fail(
                "conflicting_supply_binding",
                f"requirement {requirement_id!r} gives a declared port two supply rails",
                requirement_id=requirement_id,
                sheet=requirement.sheet,
            )
        if set(declared_references) & set(row.reference_bindings) and any(
            declared_references[port] != row.reference_bindings[port]
            for port in set(declared_references) & set(row.reference_bindings)
        ):
            _fail(
                "conflicting_reference_binding",
                f"requirement {requirement_id!r} gives a declared port two reference domains",
                requirement_id=requirement_id,
                sheet=requirement.sheet,
            )
        # What the compiler could not place above stays a refusal, so the misuse the field name
        # invites is still named where it is written: a pin is one net, and a statement the design
        # never attaches to a signal is a claim about the net the pin carries.
        for port in row.declared_ports:
            if port.key in domain_statements or port.key in reference_dropped_by_supply:
                continue  # the compiler placed this statement: the owner is known
            if port.supply_rail and port.reference_domain:
                _fail(
                    "declared_port_double_bound",
                    f"declared port {port.key!r} of {requirement_id!r} sets both supply_rail "
                    f"({port.supply_rail!r}) and reference_domain ({port.reference_domain!r}), but a pin "
                    "is tied to ONE net: keep only the net this pin is actually tied to, and leave "
                    "reference_domain null on a signal port",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                )
                continue
            if port.key in signal_ports and (port.supply_rail or port.reference_domain):
                _fail(
                    "declared_signal_port_tied",
                    f"declared port {port.key!r} of {requirement_id!r} carries a signal but sets "
                    f"supply_rail={port.supply_rail!r} / reference_domain={port.reference_domain!r}; "
                    "these name the net this PIN IS TIED TO (a supply input or a ground pin), not the "
                    "domain a signal is referenced to — leave both null on a signal port, or record a "
                    "genuinely strapped pin in `ties`",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                )
                continue
        reference_port = _reference_port(catalog)
        for port_name, net in sorted(reference_bindings.items()):
            if net != GND_NET and net not in rail_names:
                _fail(
                    "unknown_reference_domain",
                    f"reference port {port_name!r} of {requirement_id!r} names undeclared domain {net!r}",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=[GND_NET, *sorted(rail_names)],
                )
                continue
            if net != GND_NET and intent.power.rails[net].voltage != 0:
                _fail(
                    "reference_domain_not_zero_volt",
                    f"reference port {port_name!r} of {requirement_id!r} names non-zero rail {net!r}",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                )
                continue
            resolved = _resolve_port(row, catalog, port_name)
            if resolved is None:
                # The pin the draft named is not one the family publishes; the family's own
                # reference port is the pin it means, so the stated domain lands there instead of
                # refusing a name the compiler can derive.
                if reference_port is not None and reference_port not in bindings[requirement_id]:
                    _bind(
                        requirement_id,
                        reference_port,
                        net,
                        "bidirectional",
                        context="reference domain",
                    )
                    derived_notes.append(
                        f"{requirement_id}.{reference_port}: {net} (stated as {port_name!r}, "
                        "which the family does not publish) (derived)"
                    )
                continue
            _bind(requirement_id, resolved[0], net, resolved[1], context="reference domain")
        if reference_port is not None and reference_port not in bindings[requirement_id]:
            _bind(requirement_id, reference_port, GND_NET, "bidirectional", context="legacy ground")
        deferred_rails: list[tuple[str, str]] = []
        for port_name, rail in sorted(supply_bindings.items()):
            if rail not in rail_names:
                _fail(
                    "unknown_supply_rail",
                    f"supply port {port_name!r} of {requirement_id!r} names undeclared rail {rail!r}",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=sorted(rail_names),
                )
                continue
            resolved = _resolve_port(row, catalog, port_name)
            if resolved is None:
                # The rail is the intent and the pin name is bookkeeping: take the family's own
                # supply port for it below rather than refusing a name the compiler derives.
                deferred_rails.append((rail, port_name))
                continue
            _bind(requirement_id, resolved[0], rail, "input", context="explicit supply")
        if row.supply is not None:
            if row.supply not in rail_names:
                _fail(
                    "unknown_supply_rail",
                    (
                        f"requirement {requirement_id!r} declares supply {row.supply!r}, which is not "
                        "a declared rail under power.rails"
                    ),
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=sorted(rail_names),
                )
                continue
            if requirement.role == "connector":
                # A connector exposes the rail on its supply pin later, with its ground.
                connector_rails[requirement_id] = row.supply
            else:
                deferred_rails.append((row.supply, "supply"))
        for rail, stated in dict.fromkeys(deferred_rails):
            port = _supply_port(catalog, rail)
            if port is None:
                if catalog.lowerer is not None and len(catalog.lowerer.supply_port_keys) > 1:
                    _fail(
                        "ambiguous_supply_binding",
                        f"{requirement_id!r} publishes several supply contacts; use explicit "
                        f"supply_bindings for {list(catalog.lowerer.supply_port_keys)!r}, "
                        f"not an inferred shared {rail!r} rail.",
                        requirement_id=requirement_id, sheet=requirement.sheet,
                    )
                    continue
                # The family publishes no supply port at all: a status LED draws its current from
                # its own drive signal, not from a rail pin. Nothing is invented and nothing is
                # refused — the part simply has no pin on this rail.
                derived_notes.append(
                    f"{requirement_id}: declares supply {rail} ({stated}), but its "
                    f"{catalog.source} interface publishes no supply port ({catalog.choices}); "
                    "no pin bound (derived)"
                )
                continue
            bound = bindings[requirement_id].get(port)
            if bound is not None:
                # The authored binding owns the pin; a stated supply that would need the same pin
                # for another rail is reported rather than silently dropped.
                if bound != rail:
                    _fail(
                        "conflicting_port_binding",
                        f"{requirement_id}.{port} explicitly carries {bound!r}, but "
                        f"supply={rail!r} ({stated}) requests another rail on that contact.",
                        requirement_id=requirement_id, sheet=requirement.sheet,
                        evidence=[f"{port}={bound}", f"{stated}={rail}"],
                    )
                continue
            _bind(requirement_id, port, rail, "input", context="legacy supply")
            if stated != "supply":
                derived_notes.append(
                    f"{requirement_id}: supply {rail} stated on unpublished port {stated!r}; bound "
                    f"to the family's own {port} (derived)"
                )

    # A requirement that must be realized by a reviewed part may not pin an exact identity the
    # reviewed library does not hold: the BOM stage is deterministic for these requirements, so
    # it cannot repair the choice and refuses with "found 0 ... exact MPN/symbol/footprint
    # evidence" and no correction round left (the proto-shield runs answered the demanded
    # `voltage-regulator` with the familiar but unreviewed `AMS1117-3.3`). Refusing here keeps
    # the correction where the part is still being chosen, and the evidence names the reviewed
    # options. A class with no reviewed coverage at all is left alone: naming the exact part is
    # legitimately its only route.
    from kicraft.design.part_identity import (
        canonical_physical_features,
        reviewed_part,
        reviewed_parts_for_feature,
    )

    for requirement_id, requirement in requirements.items():
        exact = str(requirement.exact_part or "").strip()
        if not exact or reviewed_part(exact) is not None:
            continue
        for obligation in requirement.obligations:
            component_class = str(getattr(obligation, "component_class", "") or "").casefold()
            if obligation.kind != "physical" or not component_class:
                continue
            options = {
                part.identity: part
                for feature in canonical_physical_features(component_class)
                for part in reviewed_parts_for_feature(feature)
            }
            if not options:
                continue  # a class the library does not cover: the exact part is its route
            _advise(
                "unreviewed_exact_part",
                (
                    f"requirement {requirement_id!r} pins exact_part {exact!r}, which the reviewed "
                    f"library does not hold, while its {component_class!r} obligation must be "
                    "realized by a reviewed part; recorded (not refused) — the part is shipped as "
                    "chosen and the reviewed alternatives are listed for review"
                ),
                requirement_id=requirement_id,
                sheet=requirement.sheet,
                evidence=[f"exact_part={exact}", *sorted(options)],
            )
            break

    # A committed `fabrication` obligation naming the prototyping area is a board feature no
    # requirement can implement: it names no component class, owns no pin and draws no net, so a
    # model that states it as prose only leaves its sheet with nothing to build. The obligation is
    # the whole statement, so the sheet, the requirement that makes the field buildable, and the
    # field's default geometry are derived here -- deterministic input, deterministic output, the
    # same way a board-edge connector is written from an `edge:` peer. A model that already
    # declared the sheet or the requirement keeps exactly what it wrote, and a design whose
    # obligations never named the feature is untouched. The requirement carries no port: the pad
    # field shares no net with the circuit, and the obligation itself stays a top-level row
    # (`fabrication` owns no requirement).
    stated_obligations = [
        *intent.obligations,
        *(row for requirement in intent.requirements for row in _owned_obligations(requirement)),
    ]
    modelled_prototyping_area = any(
        row.id == PROTOTYPING_AREA_OBLIGATION_ID or row.family == PROTOTYPING_AREA_FAMILY
        for row in intent.requirements
    )
    if has_prototyping_area(stated_obligations) and not modelled_prototyping_area:
        sheet = sheet_by_stem.get(PROTOTYPING_AREA_SHEET_STEM)
        if sheet is None:
            sheet = Sheet(
                name=PROTOTYPING_AREA_SHEET_NAME,
                stem=PROTOTYPING_AREA_SHEET_STEM,
                function=PROTOTYPING_AREA_FUNCTION,
            )
            sheets.append(sheet)
            sheet_by_stem[sheet.stem] = sheet
            sheet_names.add(sheet.name)
        # The block that asked for the field is this requirement's implementation claim, so the
        # derivation claims its committed name rather than leaving the block unowned. A functional
        # spec that never emitted one leaves the list empty: no block name may be invented.
        block = _prototyping_area_block(functional_spec)
        requirements[PROTOTYPING_AREA_OBLIGATION_ID] = CircuitRequirement(
            id=PROTOTYPING_AREA_OBLIGATION_ID,
            sheet=sheet.name,
            role="user_io",
            family=PROTOTYPING_AREA_FAMILY,
            parameters=dict(PROTOTYPING_AREA_PARAMETERS),
            functional_blocks=[block] if block is not None else [],
        )
        bindings[PROTOTYPING_AREA_OBLIGATION_ID] = {}
        derived_notes.append(
            f"{PROTOTYPING_AREA_OBLIGATION_ID}: sheet {sheet.name!r} and a "
            f"{PROTOTYPING_AREA_PARAMETERS['rows']}x{PROTOTYPING_AREA_PARAMETERS['cols']} pad "
            f"field at {PROTOTYPING_AREA_PARAMETERS['pitch_mm']} mm derived from the committed "
            f"{PROTOTYPING_AREA_FEATURE!r} fabrication obligation (derived)"
        )
    elif has_prototyping_area(stated_obligations):
        # The model declared the field itself: its sheet, id and role are kept, but the field's
        # SIZE and its netless nature are the reviewed contract, not a free choice. A real run
        # asked for 10x15 (150 plated pads) and its board was the one the layout engine could not
        # route ("no routed parent board"), while the acceptance check asks for a usable field of
        # at least 25 positions. A port bound to the field is dropped for the same reason: the pad
        # field shares no net with the circuit, and no requirement can own one.
        for requirement_id, requirement in list(requirements.items()):
            # Only a requirement that IS the pad field (its family), never one that merely
            # reuses the obligation id while declaring some other family: that is a different
            # model choice, reported by the gates that own it.
            if requirement.family != PROTOTYPING_AREA_FAMILY:
                continue
            if dict(requirement.parameters) != dict(PROTOTYPING_AREA_PARAMETERS):
                requirement.parameters = dict(PROTOTYPING_AREA_PARAMETERS)
                derived_notes.append(
                    f"{requirement_id}: pad field set to the reviewed "
                    f"{PROTOTYPING_AREA_PARAMETERS['rows']}x{PROTOTYPING_AREA_PARAMETERS['cols']} "
                    f"at {PROTOTYPING_AREA_PARAMETERS['pitch_mm']} mm (derived)"
                )
            if requirement.ports or bindings.get(requirement_id):
                requirement.ports = {}
                bindings[requirement_id] = {}
                derived_notes.append(
                    f"{requirement_id}: pad field declares no port — a bare pad shares no net "
                    "with the circuit (derived)"
                )

    # Off-board peers: one connector per `edge:` label, carrying only what named it.
    edge_connectors: dict[str, tuple[str, str, list[str]]] = {}  # label -> (id, mode, rails)
    # A label that cannot be opened says so once: two signals asking for the same
    # impossible edge must not each repeat the same refusal.
    failed_edges: set[str] = set()

    def _open_edge(
        label: str, source: _SheetRef, requirement_id: str | None = None
    ) -> tuple[str, str] | None:
        existing = edge_connectors.get(label)
        if existing is not None:
            return existing[0], existing[1]
        if label in failed_edges:
            return None
        source_recipe = catalogs[source.requirement.id].recipe
        source_recipe_name = source_recipe.definition.recipe if source_recipe is not None else None
        mode = (
            "usb"
            if source.port in _USB_DATA_PORTS and source_recipe_name in _NATIVE_USB_MCU_RECIPES
            else "header"
        )
        if mode == "usb":
            vbus = _usb_vbus_rail(intent)
            reusable = [
                owner_id for owner_id, owner in requirements.items()
                if owner_id in models_by_id and models_by_id[owner_id].exact_part is None
                and catalogs[owner_id].recipe is not None
                and catalogs[owner_id].recipe.definition.recipe == "usb-c-5v-sink@2"
                and vbus is not None
                and (
                    bindings.get(owner_id, {}).get("vbus") == vbus
                    or intent.power.rails[vbus].from_ref == f"{owner_id}.vbus"
                )
            ]
            if len(reusable) == 1:
                owner_id = reusable[0]
                owner = requirements[owner_id]
                parameters = {
                    **owner.parameters,
                    "series_resistors": source_recipe_name not in MCU_OWNED_USB_SERIES_RECIPES,
                }
                requirements[owner_id] = owner.model_copy(update={
                    "family": _USB_DEVICE_CONNECTOR_FAMILY,
                    "exact_part": _USB_DEVICE_CONNECTOR_PART,
                    "parameters": parameters,
                    "functional_blocks": list(dict.fromkeys([
                        *owner.functional_blocks, *source.requirement.functional_blocks,
                    ])),
                })
                model = models_by_id[owner_id].model_copy(update={
                    "family": _USB_DEVICE_CONNECTOR_FAMILY, "parameters": parameters,
                })
                replacement_catalog = _catalog(model, recipes, lowerers)
                assert replacement_catalog is not None
                catalogs[owner_id] = replacement_catalog
                models_by_id[owner_id] = model
                edge_connectors[label] = (owner_id, mode, [])
                derived_notes.append(
                    f"{owner_id}: used the existing USB-C power receptacle for native USB "
                    "data, preserving its power contacts and requirement ownership (derived)"
                )
                return owner_id, mode
        sheet = sheet_by_stem.get(label)
        if sheet is None:
            sheet = Sheet(
                name=label.replace("_", " "),
                stem=label,
                function=f"Board-edge connector for {label.replace('_', ' ').title()}",
            )
            sheets.append(sheet)
            sheet_by_stem[label] = sheet
        # An edge label that names a sheet the model already declared puts the connector
        # there (the sheet owns that interface); a fresh label gets its own sheet.
        requirement_id = requirement_id or f"{source.requirement.id}_{label.lower()}"
        if requirement_id in requirements:
            _fail(
                "duplicate_edge_connector",
                f"edge {label!r} would need connector {requirement_id!r}, which already exists",
            )
            failed_edges.add(label)
            return None
        if mode == "usb":
            explicit_vbus = {
                rail
                for signal in intent.signals
                if signal.from_ref.rsplit(".", 1)[-1].lower() in _USB_DATA_PORTS
                and any(peer.startswith(EDGE_PREFIX) for peer in signal.peers())
                for rail in signal.rails
            }
            vbus = _usb_vbus_rail(intent)
            # Loads on an unsourced 5 V rail are not power sources: the new
            # receptacle may legitimately power them. A declared source or a
            # separate physical input/connector on that rail is different.
            source_owned = vbus is not None and (
                intent.power.rails[vbus].from_ref is not None
                or any(
                    (
                        owner.role == "power_input"
                        or owner.family in {
                            _USB_DEVICE_CONNECTOR_FAMILY,
                            "usb-c-power-sink",
                            "usb-c-pd-receptacle",
                        }
                    )
                    and vbus in bindings.get(owner_id, {}).values()
                    for owner_id, owner in requirements.items()
                )
            )
            if explicit_vbus and (vbus is None or source_owned):
                _fail(
                    "usb_connector_supply_unknown",
                    f"edge {label!r} needs a 5 V host rail not already sourced "
                    "by another supply or connector; do not join two power inputs.",
                    requirement_id=source.requirement.id,
                )
                failed_edges.add(label)
                return None
            if vbus is None or source_owned:
                vbus = f"{requirement_id.upper()}_VBUS"
                occupied = rail_names | {signal.name for signal in signals} | {GND_NET}
                while vbus in occupied:
                    vbus += "_HOST"
                intent.power.rails[vbus] = IntentRail(voltage=5.0)
                rail_names.add(vbus)
                derived_notes.append(
                    f"{requirement_id}: separate USB data receptacle uses isolated "
                    f"host-only 5 V rail {vbus} for its protection circuit; it does "
                    "not power the board or join the board supply (derived)"
                )
            catalogs[requirement_id] = _Catalog(
                directions=dict.fromkeys(("vbus", "gnd", "usb_dm", "usb_dp"), "bidirectional"),
                source="recipe",
            )
            requirements[requirement_id] = CircuitRequirement(
                id=requirement_id,
                sheet=sheet.name,
                role="connector",
                family=_USB_DEVICE_CONNECTOR_FAMILY,
                exact_part=_USB_DEVICE_CONNECTOR_PART,
                functional_blocks=list(source.requirement.functional_blocks),
                # A recipe that expands the MCU-side pair owns its termination;
                # socket must not add a second pair in series with the same lines.
                parameters=(
                    {"series_resistors": False}
                    if source_recipe_name in MCU_OWNED_USB_SERIES_RECIPES
                    else {}
                ),
            )
            _bind(requirement_id, "vbus", vbus, "input", context=f"edge {label!r}")
            _bind(requirement_id, "gnd", GND_NET, "bidirectional", context=f"edge {label!r}")
        else:
            catalogs[requirement_id] = _Catalog(directions={}, source="lowerer", open_ports=True)
            requirements[requirement_id] = CircuitRequirement(
                id=requirement_id,
                sheet=sheet.name,
                role="connector",
                family=_HEADER_FAMILY,
                compiler_origin="edge_connector",
                parameters={"rows": 1, "gender": "male"},
                functional_blocks=list(source.requirement.functional_blocks),
            )
        edge_connectors[label] = (requirement_id, mode, [])
        return requirement_id, mode

    def _next_pin(requirement_id: str) -> str:
        taken = bindings.setdefault(requirement_id, {})
        index = 1
        while f"pin{index}" in taken:
            index += 1
        return f"pin{index}"

    def _join_peers(
        signal: IntentSignal,
        source: _SheetRef,
        net: str,
        *,
        peer_direction: str | None = None,
        bind_edge_pins: bool = True,
    ) -> None:
        """Bind this signal's peers to `net`: a connector contact, or the peer's own port.

        `peer_direction` overrides the peer's own direction (a net that is a rail or ground lands
        bidirectional/input on the sheet it reaches); `bind_edge_pins` is false when the net
        already owns the connector — a rail is exposed by that connector's own pin plan.
        """
        for peer in signal.peers():
            label = _edge_label(peer)
            if label is not None:
                opened = _open_edge(label, source)
                if opened is None:
                    continue
                connector_id, mode = opened
                if not bind_edge_pins:
                    if net in rail_names:
                        edge_connectors[label][2].append(net)
                    continue
                if mode == "usb":
                    port = "usb_dm" if source.port == "usb_dm" else "usb_dp"
                    _bind(
                        connector_id,
                        port,
                        net,
                        "bidirectional",
                        context=f"signal {signal.name!r}",
                    )
                else:
                    _bind(
                        connector_id,
                        _next_pin(connector_id),
                        net,
                        _SINK_DIRECTION[source.direction],
                        context=f"signal {signal.name!r}",
                    )
                edge_connectors[label][2].extend(signal.rails)
                continue
            target = _lookup(peer, context=f"signal {signal.name!r}")
            if target is None:
                continue
            _bind(
                target.requirement.id,
                target.port,
                net,
                peer_direction or target.direction,
                context=f"signal {signal.name!r}",
            )

    for signal in signals:
        if _edge_label(signal.from_ref) is not None:
            peers = signal.peers()
            anchor = next((peer for peer in peers if _edge_label(peer) is None), None)
            if anchor is None:
                _fail(
                    "edge_signal_without_board_endpoint",
                    f"signal {signal.name!r} must connect an off-board source to a board port",
                )
                continue
            # Connectivity is undirected; pin direction belongs to the published port.
            # Anchor at the board input so the ordinary edge path creates its connector.
            signal = signal.model_copy(
                update={
                    "from_ref": anchor,
                    "to": [signal.from_ref, *(peer for peer in peers if peer != anchor)],
                }
            )
        source = _lookup(signal.from_ref, context=f"signal {signal.name!r}")
        if source is None:
            continue
        # Rails and ground retain their authoritative binding. Different named signals
        # must not be silently shorted by sharing a source port; intentional fanout
        # carries one named net to multiple peers.
        source_net = bindings.get(source.requirement.id, {}).get(source.port)
        if source_net in rail_names or source_net == GND_NET:
            if signal.name in rail_names and signal.name != source_net:
                _fail(
                    "signal_conflicts_with_rail",
                    (
                        f"signal {signal.name!r} leaves {signal.from_ref}, which the design already "
                        f"ties to rail {source_net!r}; one port cannot carry two rails"
                    ),
                    requirement_id=source.requirement.id,
                    sheet=source.requirement.sheet,
                )
                continue
            if source_net in rail_names and signal.name == GND_NET:
                _fail(
                    "signal_conflicts_with_rail",
                    (
                        f"signal {signal.name!r} leaves {signal.from_ref}, which the design already "
                        f"ties to rail {source_net!r}; a rail port is not a ground connection"
                    ),
                    requirement_id=source.requirement.id,
                    sheet=source.requirement.sheet,
                )
                continue
            if signal.name != source_net and source_net in rail_names:
                renamed.append(
                    f"{signal.name}: peers of {signal.from_ref} join rail {source_net} "
                    "(declared rail owns the net) (derived)"
                )
            _join_peers(
                signal,
                source,
                source_net,
                peer_direction="bidirectional" if source_net == GND_NET else "input",
                bind_edge_pins=False,
            )
            continue
        if source_net is not None:
            if signal.name in rail_names or signal.name == GND_NET:
                _fail(
                    "signal_conflicts_with_rail",
                    (
                        f"signal {signal.name!r} leaves {signal.from_ref}, which the design already "
                        f"ties to net {source_net!r}; a pin is one net, and a rail is wired from "
                        "`power.rails`, not from `signals`"
                    ),
                    requirement_id=source.requirement.id,
                    sheet=source.requirement.sheet,
                )
                continue
            if signal.name != source_net:
                _bind(
                    source.requirement.id,
                    source.port,
                    signal.name,
                    source.direction,
                    context=f"signal {signal.name!r}",
                )
                continue
            _join_peers(signal, source, source_net)
            continue
        if signal.name in rail_names or signal.name == GND_NET:
            # A connector contact that the design's own signal names after a declared net *is*
            # that net's exposure on the board: the compiler already models exactly this shape
            # when `power.rails[net].from_ref` names the connector pin, and the draft stating it
            # with a signal names a declared net on a pin it also named. Take it — the contact
            # carries the net and the signal's peers join it — instead of refusing the exposure
            # and then refusing the connector again for the contact the refusal left unbound.
            # Everywhere else a signal still may not *be* a rail.
            if source.requirement.role == "connector" and signal.name != GND_NET:
                _bind(
                    source.requirement.id,
                    source.port,
                    signal.name,
                    "input",
                    context=f"signal {signal.name!r}",
                )
                _join_peers(
                    signal,
                    source,
                    signal.name,
                    peer_direction="input",
                    bind_edge_pins=False,
                )
                derived_notes.append(
                    f"{source.requirement.id}.{source.port}: carries rail {signal.name!r} "
                    f"(named by signal {signal.name!r}) (derived)"
                )
                continue
            _fail(
                "signal_names_rail",
                (
                    f"signal {signal.name!r} is a declared rail; rails are wired from `power.rails` "
                    "and each requirement's `supply`, not from `signals`"
                ),
                requirement_id=source.requirement.id,
            )
            continue
        _bind(
            source.requirement.id,
            source.port,
            signal.name,
            source.direction,
            context=f"signal {signal.name!r}",
        )
        _join_peers(signal, source, signal.name)

    # A required recipe output nobody bound is, by the recipe's own contract, an output that
    # leaves the board (a WS2812 driver's `data_out` feeding the next LED). Name it after its own
    # requirement and port, expose it with the part's supply rail and ground, and say so: the net
    # is one the recipe requires, and its name is reported rather than silently chosen.
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "recipe" or catalog.recipe is None:
            continue
        supply = bindings.get(requirement_id, {}).get(
            next((name for name in _SUPPLY_PORTS if name in catalog.directions), "")
        )
        for port in sorted(catalog.required):
            if catalog.directions.get(port) != "output" or bindings.get(requirement_id, {}).get(
                port
            ):
                continue
            net = f"{requirement_id}_{port}".upper()
            if net in endpoints:
                _fail(
                    "derived_output_name_collision",
                    (
                        f"requirement {requirement_id!r} port {port!r} needs a net, but {net!r} is "
                        "already declared by the design; bind the port with a signal instead"
                    ),
                    requirement_id=requirement_id,
                    sheet=requirements[requirement_id].sheet,
                )
                continue
            source = _SheetRef(models_by_id[requirement_id], port, "output")
            label = f"{requirement_id}_{port}".upper()
            opened = _open_edge(label, source, f"{requirement_id}_{port}")
            if opened is None:
                continue
            connector_id, _mode = opened
            _bind(requirement_id, port, net, "output", context="derived output")
            _bind(
                connector_id,
                _next_pin(connector_id),
                net,
                "input",
                context=f"derived output {requirement_id}.{port}",
            )
            if supply:
                edge_connectors[label][2].append(supply)
            derived_notes.append(
                f"{requirement_id}.{port}: required output with no peer exposed as {net} on its own "
                "board-edge connector (derived)"
            )

    # Header connectors close their pin order with GND and the rails the peer asked for.
    for label, (connector_id, mode, rails) in edge_connectors.items():
        unknown_rails = sorted({rail for rail in rails if rail not in rail_names})
        if unknown_rails:
            _fail(
                "unknown_edge_rail",
                (
                    f"edge {label!r} names rails {unknown_rails} the architecture does not declare; "
                    "declare each one under power.rails or drop it from the signal"
                ),
                requirement_id=connector_id,
                evidence=sorted(rail_names),
            )
            continue
        # A connector the design named can carry signals, rails, or both: a signal whose source
        # port already carries a declared rail names the edge for that rail, so "no signal pins"
        # is not "empty" while there is a rail to expose. Only a connector with neither is empty.
        pinned = bindings.get(connector_id) or {}
        if not pinned and not rails:
            _fail(
                "empty_edge_connector",
                f"edge {label!r} was named by a signal that could not be resolved to a source port",
            )
            continue
        if mode == "usb":
            missing = sorted(port for port in _USB_DATA_PORTS if not pinned.get(port))
            if missing:
                _fail(
                    "incomplete_usb_edge",
                    (
                        f"edge {label!r} is a USB data connector but no signal bound {missing}; a "
                        "USB socket needs both usb_dm and usb_dp"
                    ),
                    requirement_id=connector_id,
                    evidence=sorted(pinned),
                )
            continue
        for net in [GND_NET, *dict.fromkeys(rails)]:
            port = f"pin{len(bindings.setdefault(connector_id, {})) + 1}"
            _bind(
                connector_id,
                port,
                net,
                "bidirectional" if net == GND_NET else "input",
                context=f"edge {label!r}",
            )

    # Ports the design ties to a declared net (ground, a rail, a signal's own net).
    signal_names = {row.name for row in signals}
    for requirement_id, requirement in requirements.items():
        model = models_by_id.get(requirement_id)
        if model is None:
            continue  # a connector the compiler built has no intent of its own
        if requirement_id in standard_port_bindings:
            continue  # exact template map was validated and bound above
        if requirement_id in refused_stacking:
            continue  # the pinmap refusal above already names this requirement's map
        for port_name, net in model.ties.items():
            catalog = catalogs[requirement_id]
            resolved = _resolve_port(model, catalog, port_name.lower().strip())
            if resolved is None:
                _fail(
                    "unknown_interface_port",
                    (
                        f"tie {port_name!r} of requirement {requirement_id!r} names no port of its "
                        f"{catalog.source} interface"
                    ),
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=[f"ports={catalog.choices}", f"requested={port_name}"],
                )
                continue
            if net != GND_NET and net not in rail_names and net not in signal_names:
                _fail(
                    "unknown_tie_net",
                    (
                        f"tie {port_name!r} of requirement {requirement_id!r} names net {net!r}, "
                        "which no rail, no ground and no signal declares"
                    ),
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=[GND_NET, *sorted(rail_names), *sorted(signal_names)],
                )
                continue
            _bind(
                requirement_id,
                resolved[0],
                net,
                resolved[1],
                context=f"tie {port_name!r}",
            )

    # "none" is not evidence of a physical programming path. The downstream
    # programming gate has no programming-disabled exemption, so refuse this
    # unsupported contract before committing the architecture.
    for requirement_id, catalog in sorted(catalogs.items()):
        if (
            catalog.recipe is None
            or catalog.recipe.definition.recipe not in _NATIVE_USB_MCU_RECIPES
            or catalog.recipe.definition.exact_part == "RP2040"
        ):
            continue
        requirement = requirements[requirement_id]
        model = models_by_id[requirement_id]
        parameters = requirement.parameters
        if (
            model.programming == "none"
            or parameters.get("programming") == "none"
            or (parameters.get("native_usb") is False
                and (model.programming or parameters.get("programming"))
                not in {"uart", "rom_uart", "usb_uart_bridge", "swd", "jtag"})
        ):
            _fail(
                "mcu_programming_access_required",
                f"requirement {requirement_id!r} disables native USB without a "
                "supported programming path. Select native_usb and provide its "
                "data connector, or declare and wire a supported alternative; "
                "an external programmer assertion is not a physical circuit.",
                requirement_id=requirement_id,
                sheet=requirement.sheet,
            )

    # A typed UART bridge carries RP2040 serial traffic, not its programming protocol.
    # Where no native USB pair or programming mode was requested, provide independent SWD
    # recovery instead of adding another USB PHY to the bridge's connector.
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.recipe is None or catalog.recipe.definition.exact_part != "RP2040":
            continue
        requirement = requirements[requirement_id]
        parameters = dict(requirement.parameters)
        model = models_by_id[requirement_id]
        requested_programming = model.programming
        if requested_programming not in {None, "swd", "native_usb", "bootsel"}:
            _fail(
                "unsupported_mcu_programming",
                "RP2040 UART carries application data, not ROM programming. Select swd "
                "for independent recovery with a USB-UART bridge, or native_usb/bootsel "
                "for its own USB programming connector.",
                requirement_id=requirement_id,
                sheet=requirement.sheet,
            )
            continue
        if requested_programming in {"swd", "native_usb", "bootsel"}:
            mode = "swd" if requested_programming == "swd" else "native_usb"
            if (
                parameters.get("programming", mode) != mode
                or parameters.get("native_usb", mode == "native_usb") is not (mode == "native_usb")
            ):
                _fail(
                    "conflicting_programming_contract",
                    "RP2040 programming intent conflicts with its explicit native_usb/programming parameters.",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                )
                continue
            parameters.setdefault("programming", mode)
            parameters.setdefault("native_usb", mode == "native_usb")
        bound = bindings.get(requirement_id, {})
        bridge_peers = []
        for peer_id, peer_catalog in catalogs.items():
            if peer_id == requirement_id or peer_catalog.recipe is None:
                continue
            peer_ports = {
                port.name: port.direction for port in peer_catalog.recipe.definition.ports
            }
            if not _USB_DATA_PORTS <= peer_ports.keys():
                continue
            if peer_ports.get("tx") != "output" or peer_ports.get("rx") != "input":
                continue
            peer_bound = bindings.get(peer_id, {})
            if (
                bound.get("uart_rx")
                and bound.get("uart_tx")
                and bound["uart_rx"] != bound["uart_tx"]
                and bound["uart_rx"] == peer_bound.get("tx")
                and bound["uart_tx"] == peer_bound.get("rx")
            ):
                bridge_peers.append(peer_id)
        if (
            requested_programming is None
            and "native_usb" not in parameters
            and "programming" not in parameters
            and not _USB_DATA_PORTS.intersection(bound)
            and len(bridge_peers) == 1
        ):
            parameters.update(native_usb=False, programming="swd")
            derived_notes.append(
                f"{requirement_id}: {bridge_peers[0]} carries UART data; selected independent "
                "SWD programming and left the RP2040 USB PHY disconnected (derived)"
            )
        if parameters.get("native_usb") is False:
            parameters.setdefault("programming", "swd")
        elif parameters.get("programming") == "swd":
            parameters.setdefault("native_usb", False)
        requirements[requirement_id] = requirement.model_copy(update={"parameters": parameters})

    # Complete the host supply of an integrated USB bridge only from an already
    # declared, unambiguous 5-V USB rail. Its logic supply remains independent.
    for requirement_id, catalog in sorted(catalogs.items()):
        if (
            catalog.recipe is None
            or catalog.recipe.definition.exact_part not in {"CH340C", "CP2102N"}
            or bindings.get(requirement_id, {}).get("vbus")
        ):
            continue
        vbus = _usb_vbus_rail(intent)
        if vbus is not None and abs(intent.power.rails[vbus].voltage - 5.0) < 1e-6:
            _bind(requirement_id, "vbus", vbus, "input", context="integrated USB host supply")
            derived_notes.append(
                f"{requirement_id}: integrated USB receptacle uses declared {vbus} "
                "at 5 V; its logic supply is unchanged (derived)"
            )

    # Complete a native programming connector only for a selected native-USB mode.
    # Authored USB bindings and connectors remain authoritative.
    if not any(row.family == _USB_DEVICE_CONNECTOR_FAMILY for row in requirements.values()):
        for requirement_id, catalog in sorted(catalogs.items()):
            if catalog.source != "recipe" or catalog.recipe is None:
                continue
            if catalog.recipe.definition.recipe not in _NATIVE_USB_MCU_RECIPES:
                continue
            if requirements[requirement_id].parameters.get("native_usb") is False:
                continue
            if all(bindings.get(requirement_id, {}).get(port) for port in _USB_DATA_PORTS):
                continue
            connector_id = f"{requirement_id}_usb"
            opened = _open_edge(
                connector_id.upper(),
                _SheetRef(models_by_id[requirement_id], "usb_dm", "bidirectional"),
                connector_id,
            )
            if opened is None:
                continue  # `_open_edge` named the missing 5 V rail it needs
            connector_id, _mode = opened
            for port, net in (("usb_dm", "USB_DM"), ("usb_dp", "USB_DP")):
                # A partially wired pair keeps the net the design chose for the line it did
                # state; only the line nothing wired gets the conventional name.
                already = bindings.get(requirement_id, {}).get(port)
                if already is None:
                    _bind(requirement_id, port, net, "bidirectional", context="derived USB data")
                    already = net
                _bind(connector_id, port, already, "bidirectional", context="derived USB data")
            derived_notes.append(
                f"{requirement_id}: native-USB MCU needs a data connector; bound "
                f"{_USB_DEVICE_CONNECTOR_RECIPE} ({connector_id}) (derived)"
            )

    # The HUB75 buffer is normally disabled in hardware. Only derive its active-high
    # control from the unique allocatable MCU actually driving its channel nets.
    # An authored control remains authoritative; a split/unknown owner requires repair.
    hub75_channels = {
        "r0", "g0", "b0", "r1", "g1", "b1", "addr_a", "addr_b",
        "addr_c", "addr_d", "clk", "lat", "oe",
    }
    for requirement_id, catalog in sorted(catalogs.items()):
        if (catalog.recipe is None or
                catalog.recipe.definition.recipe != "hub75-sn74hct245-interface@3" or
                bindings.get(requirement_id, {}).get("enable")):
            continue
        channel_nets = {
            net for port, net in bindings.get(requirement_id, {}).items()
            if port in hub75_channels and net != GND_NET and net not in rail_names
        }
        owners = {
            owner_id for owner_id, owner_catalog in catalogs.items()
            if owner_catalog.recipe is not None
            and owner_catalog.recipe.definition.allocatable_pins
            and any(net in channel_nets and _direction(
                owner_catalog, models_by_id[owner_id], port
            ) == "output" for port, net in bindings.get(owner_id, {}).items())
        }
        if len(owners) != 1:
            _fail(
                "hub75_enable_owner_ambiguous",
                f"requirement {requirement_id!r} needs an explicit enable signal: "
                "its HUB75 channels do not have one unique MCU owner",
                requirement_id=requirement_id,
                sheet=requirements[requirement_id].sheet,
                evidence=[f"channel_mcu_owners={','.join(sorted(owners)) or '(none)'}"],
            )
            continue
        owner = next(iter(owners))
        port = f"output_{requirement_id}_enable"
        net = f"{requirement_id}_BUFFER_ENABLE".upper()
        if port in bindings.get(owner, {}) or any(
            _net_identity(net) == _net_identity(existing)
            for existing in (*endpoints, *rail_names)
        ):
            _fail(
                "hub75_enable_binding_conflict",
                f"requirement {requirement_id!r} needs an explicit enable signal: "
                "the derived MCU port or net is already in use",
                requirement_id=requirement_id,
                sheet=requirements[requirement_id].sheet,
            )
            continue
        _bind(owner, port, net, "output", context="HUB75 buffer enable")
        _bind(requirement_id, "enable", net, "input", context="HUB75 buffer enable")
        derived_notes.append(
            f"{requirement_id}: {owner}.{port} controls the normally disabled HUB75 "
            "buffers; configure all panel signals before asserting enable (derived)"
        )

    # A required port the reviewed recipe allows grounding and the design does not use (HUB75's
    # spare address channel, a connector shell) is tied low here, once, instead of being asked for
    # and then validated: an unbound spare input floats, which is the defect, not the fix.
    for requirement_id, catalog in catalogs.items():
        if catalog.source != "recipe":
            continue
        for port in sorted(catalog.required & catalog.groundable):
            if bindings.get(requirement_id, {}).get(port):
                continue
            _bind(requirement_id, port, GND_NET, "bidirectional", context="unused port tie")
            derived_notes.append(f"{requirement_id}: unused {port} tied to {GND_NET} (derived)")

    # A connector closes its pin order with ground and the rails it exposes: the signals the
    # design bound first, then GND, then the rail the connector declares as its supply — on the
    # pin the family (or the model's declared interface) documents for it, when the design has
    # not already claimed that pin for something else.
    for requirement_id, rail in connector_rails.items():
        if requires_power_output_header(requirements[requirement_id]):
            continue  # the protocol derives the return from this rail's source below
        catalog = catalogs[requirement_id]
        if catalog.lowerer is not None and catalog.lowerer.lowerer_id == "reviewed-jst-xh-connector@1":
            continue  # XH carriers publish contact numbers, not a signal/power pin order.
        if not any(bound == GND_NET for bound in bindings.get(requirement_id, {}).values()):
            _bind(
                requirement_id,
                _next_pin(requirement_id),
                GND_NET,
                "bidirectional",
                context="connector ground",
            )
        pinned = bindings.get(requirement_id) or {}
        documented = _supply_port(catalogs[requirement_id], rail)
        port = documented if documented is not None and documented not in pinned else None
        _bind(
            requirement_id,
            port or _next_pin(requirement_id),
            rail,
            "input",
            context="connector supply",
        )

    # A Qwiic contact exposes the supply of its actual bus. Another equal-
    # voltage rail, an isolated return or partial bus wiring is not evidence.
    qwiic = "qwiic-i2c-connector@1"
    i2c_keys = tuple(aliases for aliases, _ in FIXED_INTERFACES["i2c_controller"])
    for connector_id, catalog in sorted(catalogs.items()):
        if catalog.lowerer is None or catalog.lowerer.lowerer_id != qwiic:
            continue
        bound = bindings[connector_id]
        sda, scl = bound.get("sda"), bound.get("scl")
        if (
            not sda or not scl or sda == scl
            or {sda, scl} & (rail_names | {GND_NET})
        ):
            continue
        domains: set[tuple[str, str]] = set()
        accessory_supplies: set[str] = set()
        for peer_id, peer in bindings.items():
            if peer_id == connector_id or (sda not in peer.values() and scl not in peer.values()):
                continue
            peer_catalog = catalogs[peer_id]
            if any(
                {peer[key] for key in aliases if key in peer} != {net}
                for aliases, net in zip(i2c_keys, (sda, scl), strict=True)
            ):
                break
            if peer_catalog.lowerer is not None:
                peer_lowerer = peer_catalog.lowerer.lowerer_id
                if peer_lowerer == qwiic and peer.get("ground") == bound.get("ground"):
                    if "vcc" in peer:
                        accessory_supplies.add(peer["vcc"])
                    continue
                if peer_lowerer == "i2c-pullups@1" and "vdd" in peer:
                    accessory_supplies.add(peer["vdd"])
                    continue
            if peer_catalog.recipe is None and peer_catalog.lowerer is None:
                break
            supplies = {
                peer.get(port) for port in peer_catalog.directions if _supply_port_name(port)
            }
            references = {
                peer.get(port) for port in peer_catalog.directions if _reference_port_name(port)
            }
            if len(supplies) != 1 or len(references) != 1:
                break
            (supply,), (reference,) = supplies, references
            if supply is None or reference is None:
                break
            domains.add((supply, reference))
        else:
            if len(domains) != 1:
                continue
            (rail, ground), = domains
            source = rail_source_contacts.get(rail)
            if (
                source is None or intent.power.rails[rail].voltage != 3.3
                or ground != bound.get("ground") or accessory_supplies - {rail}
            ):
                continue
            source_id, source_port = source
            return_port = power_output_source_return_port(
                requirements[source_id], source_port, catalog=catalogs[source_id],
            )
            if return_port is None or bindings[source_id].get(return_port) != ground:
                continue
            if "vcc" in bound:
                if bound["vcc"] != rail:
                    _fail(
                        "qwiic_bus_domain_conflict",
                        f"Qwiic VCC {bound['vcc']!r} does not match its bus supply {rail!r}",
                        requirement_id=connector_id,
                        sheet=requirements[connector_id].sheet,
                    )
            else:
                _bind(connector_id, "vcc", rail, "input", context="published Qwiic bus supply")
                derived_notes.append(
                    f"{connector_id}: Qwiic bus carries {rail} and its shared {ground} return (derived)"
                )

    # A lowerer publishes the contacts its own build code needs. Bind the ones the design's own
    # rails and references already answer before the contract check reads the port set: a published
    # supply contact takes the requirement's rail, a published reference contact takes ground.
    # Anything else stays unbound, and the contract diagnostic below names what is missing — the
    # compiler never invents a signal net for a port the model did not wire.
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "lowerer" or catalog.lowerer is None:
            continue
        model = models_by_id.get(requirement_id)
        if model is None:
            continue  # a connector the compiler built has no intent of its own
        rail = model.supply if model.supply in rail_names else None
        bound = bindings.setdefault(requirement_id, {})
        for key in catalog.lowerer.required_port_keys:
            port = key.lower()
            if port in bound or port not in catalog.directions:
                continue
            if _supply_port_name(port) and rail is not None:
                _bind(requirement_id, port, rail, "input", context="published supply port")
                derived_notes.append(f"{requirement_id}: published {port} carries {rail} (derived)")
            elif _reference_port_name(port) or port in catalog.lowerer.reference_port_keys:
                _bind(
                    requirement_id,
                    port,
                    GND_NET,
                    "bidirectional",
                    context="published reference port",
                )

    # A reviewed XH carrier can carry any contact assignment. For directly
    # exposed MCU signals, the actual controller return must be on a contact;
    # the number of spare contacts alone cannot establish its pinout.
    for connector_id, catalog in sorted(catalogs.items()):
        if catalog.lowerer is None or catalog.lowerer.lowerer_id != "reviewed-jst-xh-connector@1":
            continue
        bound = bindings[connector_id]
        contacts = set(bound.values())
        requested_supply = connector_rails.get(connector_id)
        if requested_supply is not None and requested_supply not in contacts:
            _fail(
                "jst_supply_contact_missing",
                f"JST connector {connector_id!r} declares supply {requested_supply!r}; bind it "
                "to its actual numbered contact. JST XH does not define a power pin order.",
                requirement_id=connector_id, sheet=requirements[connector_id].sheet,
            )
        signals_exposed = contacts - rail_names - {GND_NET}
        if not signals_exposed:
            continue
        references = {
            bindings[owner_id].get(_reference_port(owner_catalog))
            for owner_id, owner_catalog in catalogs.items()
            if requirements[owner_id].role == "mcu_core"
            and any(
                net in signals_exposed
                and _allows_application_port(owner_catalog, models_by_id[owner_id], port)
                for port, net in bindings[owner_id].items()
            )
        }
        if references and (None in references or len(references) != 1 or not references <= contacts):
            _fail(
                "jst_gpio_reference_missing",
                f"JST connector {connector_id!r} exposes MCU signals without their common "
                "reference. Bind the actual controller return to an explicit numbered contact; "
                "unused contacts may remain open. JST XH does not define a return pin order.",
                requirement_id=connector_id, sheet=requirements[connector_id].sheet,
                evidence=[f"contacts={bound!r}", f"controller_returns={sorted(map(str, references))}"],
            )

    power_output_header_contracts: list[PowerOutputHeaderContract] = []
    output_headers = [row for row in requirements.values() if requires_power_output_header(row)]
    if output_headers:
        supply_sources: dict[str, list[tuple[str, str, str, str | None]]] = {}
        for owner_id, catalog in catalogs.items():
            owner = requirements[owner_id]
            for port, rail in bindings[owner_id].items():
                if rail not in intent.power.rails or intent.power.rails[rail].voltage != 5.0:
                    continue
                reference_port = power_output_source_return_port(owner, port, catalog=catalog)
                if reference_port is not None:
                    supply_sources.setdefault(rail, []).append(
                        (owner_id, port, reference_port, bindings[owner_id].get(reference_port))
                    )
        for header in output_headers:
            catalog = catalogs[header.id]
            if catalog.lowerer is None or catalog.lowerer.lowerer_id != "pin-header@1":
                continue  # the external-interface gate already reports the wrong construction
            authored = bindings[header.id]
            requested_supply = connector_rails.get(header.id)
            candidates = []
            for rail, sources in supply_sources.items():
                if len(sources) != 1 or (requested_supply is not None and rail != requested_supply):
                    continue
                owner_id, port, reference_port, ground = sources[0]
                if (
                    rail_source_contacts.get(rail) != (owner_id, port)
                    or header.id == owner_id or ground is None
                    or (ground != GND_NET and not (
                        ground in intent.power.rails and intent.power.rails[ground].voltage == 0
                    ))
                    or not set(authored.values()) <= {rail, ground}
                ):
                    continue
                candidates.append(PowerOutputHeaderContract(
                    header_requirement=header.id, source_requirement=owner_id,
                    source_port=port, source_return_port=reference_port, rail=rail, ground=ground,
                ))
            if (
                header.role != "connector" or len(candidates) != 1
                or not authored.keys() <= {"pin1", "pin2"}
                or len(set(authored.values())) != len(authored)
            ):
                _fail(
                    "power_output_header_contract",
                    "A 5 V/GND output header requires exactly two contacts and a uniquely "
                    "sourced 5 V rail with its actual return. Select this header's rail "
                    "explicitly when more than one is available.",
                    requirement_id=header.id, sheet=header.sheet,
                    evidence=[f"ports={authored!r}", f"candidate_rails={[row.rail for row in candidates]}"],
                )
                continue
            contract = candidates[0]
            for contact, net in zip(
                (pin for pin in ("pin1", "pin2") if pin not in authored),
                (net for net in (contract.rail, contract.ground) if net not in authored.values()),
                strict=True,
            ):
                _bind(header.id, contact, net, "input" if net == contract.rail else "bidirectional",
                      context="published 5 V output header")
            power_output_header_contracts.append(contract)

    # An authored four-wire SPI bus is not a usable off-board interface without
    # its reference. Recognize it from the reviewed controller's published
    # capability ports, not from requirement ids, net names or sheet prose.
    from kicraft.design.part_identity import reviewed_part

    explicit_spi_controllers = []
    fixed_spi_controllers = set()
    interface = FIXED_INTERFACES["spi_controller"]
    spi_buses = {}
    for owner_id, owner_catalog in catalogs.items():
        if owner_catalog.recipe is None or requirements[owner_id].role != "mcu_core":
            continue
        controller = requirements[owner_id]
        definition = owner_catalog.recipe.definition
        capabilities = allocatable_capability_counts(definition.allocatable_pins)
        if reviewed_fixed_spi_pads(definition) is not None:
            fixed_spi_controllers.add(owner_id)
        if "spi_controller" in controller.interfaces and all(
            capability in capabilities for _, capability in interface
        ):
            explicit_spi_controllers.append((owner_id, owner_catalog, definition))
        bus = spi_controller_nets(bindings[owner_id])
        if bus is not None and not any(
            net in rail_names or is_power_or_ground_name(net) for net in bus[:-1]
        ):
            spi_buses[owner_id] = bus
    for requirement_id, catalog in sorted(catalogs.items()):
        requirement = requirements[requirement_id]
        if (
            catalog.lowerer is None or catalog.lowerer.lowerer_id != "pin-header@1"
            or requirement.role != "connector" or requirement.standard_stacking_role
        ):
            continue
        bound = bindings[requirement_id]
        typed = any(obligation.kind == "external_interface" and obligation.protocol == SPI_HEADER_PROTOCOL
                    for obligation in requirement.obligations)
        named_spi = requirement.family in {"spi-header", "spi_header"}
        if (typed or named_spi) and not bound:
            candidates = [row for row in explicit_spi_controllers if not typed or row[0] in fixed_spi_controllers]
            model = models_by_id.get(requirement_id)
            if len(candidates) != 1 or (model and model.declared_ports):
                _fail(
                    "spi_header_target_missing",
                    "Bind this SPI header to a specific reviewed controller "
                    f"{'with fixed SPI pins ' if typed else ''}"
                    "or select exactly one such controller's spi_controller interface.",
                    requirement_id=requirement_id, sheet=requirement.sheet,
                )
                continue
            owner_id, owner_catalog, definition = candidates[0]
            controller_ports = bindings[owner_id]
            ground = controller_ports.get("gnd")
            used_nets = {_net_identity(net) for net in (*endpoints, *rail_names)}
            contacts = []
            for aliases, capability in interface:
                existing = [key for key in aliases if key in controller_ports]
                fixed = [key for key in aliases if key in (definition.fixed_port_pins or {})]
                key = next(iter(existing or fixed), aliases[0])
                canonical_port = _resolve_port(models_by_id[owner_id], owner_catalog, key)
                suffix = capability.removeprefix("spi-")
                net = controller_ports.get(key) or f"{owner_id}_SPI_{suffix}".upper().replace("-", "_")
                if (
                    canonical_port is None or len({controller_ports[key] for key in existing}) > 1
                    or (key not in controller_ports and _net_identity(net) in used_nets)
                ):
                    break
                contacts.append((*canonical_port, net))
            if (
                len(contacts) != len(interface) or not ground
                or len({net for _, _, net in contacts} | {ground}) != len(interface) + 1
                or any(net in rail_names or is_power_or_ground_name(net) for _, _, net in contacts)
            ):
                _fail(
                    "spi_header_target_missing",
                    "The selected SPI controller does not supply an unambiguous bus and return.",
                    requirement_id=requirement_id, sheet=requirement.sheet,
                )
                continue
            for index, (port, direction, net) in enumerate(contacts, 1):
                _bind(owner_id, port, net, direction, context="published SPI header")
                _bind(requirement_id, f"pin{index}", net, _SINK_DIRECTION[direction],
                      context="published SPI header")
            spi_buses[owner_id] = (*[net for _, _, net in contacts], ground)
            derived_notes.append(f"{requirement_id}: instantiated the published SPI contact order "
                                 f"for {owner_id} (derived)")
        nets = set(bound.values())
        buses = [bus for owner, bus in spi_buses.items()
                 if (not typed or owner in fixed_spi_controllers) and set(bus[:-1]) <= nets]
        if (typed or named_spi) and (len(buses) != 1 or any(
            list(bound.values()).count(net) != 1 for net in buses[0][:-1]
        )):
            _fail(
                "spi_header_bus_unproven",
                "Bind four distinct numbered contacts to one reviewed controller's SPI signals"
                f"{' on fixed SPI pins' if typed else ''}.",
                requirement_id=requirement_id, sheet=requirement.sheet,
            )
            continue
        references = {bus[-1] for bus in buses}
        if len(references) != 1 or references <= nets:
            continue
        ground = next(iter(references))
        from .part_identity import reviewed_header_geometry

        record = reviewed_part(requirement.exact_part) if requirement.exact_part else None
        geometry = reviewed_header_geometry(record) if record else None
        rows = int(requirement.parameters.get("rows", geometry[0] if geometry else 1))
        _, maximum = _header_contact_bounds(requirement.obligations, rows=rows)
        if record is not None and record.contacts:
            width = len(record.contacts)
            maximum = width if maximum is None else min(maximum, width)
        model = models_by_id.get(requirement_id)
        declared = {port.key for port in model.declared_ports} if model is not None else set()
        used = bound.keys() | declared
        limit = len(used) + 1 if maximum is None else min(maximum, len(used) + 1)
        port = next(
            (key for index in range(1, limit + 1) if (key := f"pin{index}") not in used), None,
        )
        if port is None:
            _fail(
                "spi_header_reference_missing",
                f"SPI header {requirement_id!r} has no available contact for return {ground!r}; "
                "select an adequate carrier or bind the return explicitly.",
                requirement_id=requirement_id, sheet=requirement.sheet,
            )
            continue
        _bind(requirement_id, port, ground, "bidirectional", context="SPI header reference")
        derived_notes.append(f"{requirement_id}.{port}: SPI controller return {ground} (derived)")

    for requirement_id, catalog in catalogs.items():
        requirement = requirements[requirement_id]
        if catalog.recipe is None or catalog.recipe.definition.family != "a4988-driver-socket":
            continue
        has_motor_output = any(row.kind == "external_interface" and row.protocol == STEPPER_MOTOR_OUTPUT_PROTOCOL
                               for row in requirement.obligations)
        ports = (*A4988_MODE_PORTS, *A4988_COIL_PORTS) if has_motor_output else A4988_MODE_PORTS
        bound = bindings[requirement_id]
        used = {_net_identity(net) for net in endpoints} | {_net_identity(net) for net in rail_names}
        for port in ports:
            if port in bound:
                continue
            net = f"{requirement_id}_{port}".upper()
            if _net_identity(net) not in used:
                # Keep the mode inputs on their own nets: the carrier recipe already
                # pulls each one down through a resistor; a direct tie shorts it out.
                direction = "input" if port in A4988_MODE_PORTS else "output"
                _bind(requirement_id, port, net, direction, context="recipe-owned stepper wiring")
        if not has_motor_output:
            continue
        coils = [bound.get(port) for port in A4988_COIL_PORTS]
        if any(net is None or net in rail_names or is_power_or_ground_name(net) for net in coils) or len({
            _net_identity(net) for net in coils if net is not None
        }) != len(A4988_COIL_PORTS):
            _fail("stepper_motor_coils_unproven", "Motor terminals need four distinct, non-rail coil nets.",
                  requirement_id=requirement_id, sheet=requirement.sheet)

    # The writer binds consumer-side analog_out_<n> ports, supply and return.
    # Sensor nodes, return aliases and conditioned_<n> are compiler-owned.
    # In particular, an isolated conditioned node must never be exposed through
    # a second connector that bypasses the on-board switch. Missing consumers,
    # isolation supply or supervisor release remain contract failures.
    for requirement_id, requirement in sorted(requirements.items()):
        model = models_by_id.get(requirement_id)
        if (
            model is None
            or model.family.casefold().replace("_", "-") not in {
                "analog-conditioner",
                "sensor-conditioner",
            }
        ):
            continue
        channels = conditioner_channel_count(requirement.parameters)
        if channels is None:
            continue
        sensor = conditioner_sensor_type(requirement.parameters)
        bound = bindings.setdefault(requirement_id, {})
        analog_return = bound.get("vminus")
        if analog_return is not None:
            return_ports = [
                "analog_out_return",
                *(f"sensor_{index}_return" for index in range(1, channels + 1)),
            ]
            if sensor == "current-sense":
                return_ports.extend(
                    f"load_return_out_{index}" for index in range(1, channels + 1)
                )
            for port in return_ports:
                if port not in bound:
                    _bind(
                        requirement_id,
                        port,
                        analog_return,
                        "bidirectional",
                        context="analog conditioner return alias",
                    )
                    derived_notes.append(
                        f"{requirement_id}.{port}: shares {analog_return} with vminus "
                        "(analog conditioner topology) (derived)"
                    )
        for index in range(1, channels + 1):
            signal = f"sensor_{index}_signal"
            load_input = f"load_return_in_{index}"
            if sensor == "current-sense":
                if signal not in bound and load_input in bound:
                    _bind(
                        requirement_id,
                        signal,
                        bound[load_input],
                        "bidirectional",
                        context="current-sense conditioner input alias",
                    )
                    derived_notes.append(
                        f"{requirement_id}.{signal}: shares {bound[load_input]} with "
                        f"{load_input} (current-sense topology) (derived)"
                    )
                elif load_input not in bound and signal in bound:
                    _bind(
                        requirement_id,
                        load_input,
                        bound[signal],
                        "bidirectional",
                        context="current-sense conditioner input alias",
                    )
                    derived_notes.append(
                        f"{requirement_id}.{load_input}: shares {bound[signal]} with "
                        f"{signal} (current-sense topology) (derived)"
                    )
            elif signal not in bound:
                net = f"__KICRAFT_ANALOG__{requirement_id}__SENSOR_{index}"
                _bind(
                    requirement_id,
                    signal,
                    net,
                    "bidirectional",
                    context="on-board analog sensor output",
                )
                derived_notes.append(
                    f"{requirement_id}.{signal}: bound to on-board sensor node {net} "
                    "(analog conditioner topology) (derived)"
                )
        isolated = requirement.parameters.get("power_cycle_isolation") is True
        for index in range(1, channels + 1):
            conditioned = f"conditioned_{index}"
            output = f"analog_out_{index}"
            if conditioned in bound:
                continue
            if isolated:
                net = f"__KICRAFT_ANALOG__{requirement_id}__CONDITIONED_{index}"
                _bind(
                    requirement_id,
                    conditioned,
                    net,
                    "output",
                    context="isolated analog conditioner internal output",
                )
                derived_notes.append(
                    f"{requirement_id}.{conditioned}: bound to its on-board isolation input "
                    f"{net} (derived)"
                )
            elif output in bound:
                _bind(
                    requirement_id,
                    conditioned,
                    bound[output],
                    "output",
                    context="analog conditioner direct output alias",
                )
                derived_notes.append(
                    f"{requirement_id}.{conditioned}: shares {bound[output]} with "
                    f"{output} (analog conditioner topology) (derived)"
                )

    fixed_addresses: dict[tuple[str, str, int], list[str]] = {}
    for requirement_id, catalog in catalogs.items():
        if catalog.lowerer is None or (address := catalog.lowerer.fixed_i2c_address) is None:
            continue
        bound = bindings[requirement_id]
        if (sda := bound.get("sda")) and (scl := bound.get("scl")):
            fixed_addresses.setdefault((sda, scl, address), []).append(requirement_id)
    for (sda, scl, address), owners in sorted(fixed_addresses.items()):
        if len(owners) > 1:
            _fail(
                "fixed_i2c_address_collision",
                f"{', '.join(sorted(owners))} share fixed I2C address {address:#04x} "
                f"on {sda}/{scl}. Preserve the channel count using independent buses "
                "or a reviewed topology with independent addresses or analog channels.",
                evidence=sorted(owners),
            )

    # A port the reviewed recipe requires and nothing wired is a missing design statement, not
    # a bookkeeping slip: the part cannot work without it. Name it here, once, instead of
    # letting the part reach BOM expansion and fail on a port binding mismatch.
    # Registered lowerers own a finite published contract. Once all architecture
    # bindings exist, reject an invalid known contract here rather than treating
    # its deterministic coverage miss as model-owned BOM work.
    for requirement_id, requirement in sorted(requirements.items()):
        if requirement.family != "switch-input":
            continue
        jumper = any(
            obligation.kind == "adjustability"
            and "jumper" in canonical_physical_features(class_key(obligation.mechanism))
            for obligation in requirement.obligations
        )
        node = bindings[requirement_id].get("signal")
        if not jumper and node and not any(
            owner != requirement_id and node in ports.values()
            for owner, ports in bindings.items()
        ):
            _fail(
                "switch_signal_target_missing",
                f"switch {requirement_id!r} has no controlled input or exposed signal contact",
                requirement_id=requirement_id, sheet=requirement.sheet,
            )
        control_net = bindings.get(requirement_id, {}).get("vdd")
        rail = intent.power.rails.get(control_net) if control_net else None
        stated = requirement.parameters.get("voltage")
        if stated is not None and (
            type(stated) not in (int, float)
            or rail is None or rail.from_ref is None or stated != rail.voltage
        ):
            _fail(
                "unsafe_enable_jumper_control" if jumper else "switch_supply_voltage_mismatch",
                f"switch {requirement_id!r} voltage must match its sourced control rail",
                requirement_id=requirement_id, sheet=requirement.sheet,
                evidence=[f"declared_voltage={stated!r}",
                          f"control_voltage={getattr(rail, 'voltage', None)!r}"],
            )
            continue
        if stated is None and rail is not None and rail.from_ref and rail.voltage > 0:
            requirements[requirement_id] = requirement.model_copy(update={
                "parameters": {**requirement.parameters, "voltage": rail.voltage},
            })
            derived_notes.append(
                f"{requirement_id}: control voltage {rail.voltage:g} V from {control_net} (derived)"
            )
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "lowerer":
            continue
        candidate = requirements[requirement_id].model_copy(
            update={"ports": bindings.get(requirement_id, {})}
        )
        diagnostic = lowerer_contract_diagnostic(candidate)
        if diagnostic is not None:
            _fail(
                "unsupported_lowerer_contract",
                diagnostic.message,
                requirement_id=requirement_id,
                sheet=candidate.sheet,
                evidence=diagnostic.evidence,
            )

    # A published control port whose recipe declares a default tie is tied to the port it names
    # when the design does not wire it: the fleet's always-on regulator keeps EN on its input
    # rail and the follower's inverting input on its output, which is what the recipes emitted
    # before the port existed. A brief that asks for the controllable configuration binds the
    # port instead, and that binding wins.
    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "recipe":
            continue
        bound = bindings.setdefault(requirement_id, {})
        for port, target in sorted(catalog.default_ties.items()):
            if bound.get(port):
                continue
            net = bound.get(target)
            if net is None:
                continue  # the tie target is itself unwired: its own refusal names it
            _bind(requirement_id, port, net, "bidirectional", context="recipe default tie")
            derived_notes.append(f"{requirement_id}: {port} tied to {target} ({net}) (derived)")

    # A removable enable jumper is a circuit, not merely a two-pin connector. Its signal must
    # land on exactly one recipe-published EN input, and the shunt's selected level must be a
    # sourced logic rail inside that exact recipe's reviewed EN limit. This leaves an ordinary
    # switch-input free for buttons while refusing a raw 18/24 V rail or an invented target.
    from kicraft.design.recipes.wave_b_power import enable_control_drive_range

    for requirement_id, requirement in sorted(requirements.items()):
        if any(_regulator_reset_obligation(row) for row in requirement.obligations):
            catalog = catalogs[requirement_id]
            if (
                catalog.recipe is None
                or catalog.recipe.definition.recipe != TPS54331_3V3_SHUNT_CONTROLS.recipe
                or requirement.parameters.get("reset_control") is not True
            ):
                _fail(
                    "regulator_reset_unrealized",
                    "Regulator reset must hold the converter off and release it to restart. "
                    "Choose a compatible recipe-owned momentary inhibit circuit; a generic "
                    "button, spare output contact or GPIO does not reset a regulator.",
                    requirement_id=requirement_id, sheet=requirement.sheet,
                )
        mechanisms = {
            feature
            for obligation in requirement.obligations
            if obligation.kind == "adjustability"
            for feature in canonical_physical_features(class_key(obligation.mechanism))
        }
        if "jumper" not in mechanisms:
            continue
        owner_catalog = catalogs.get(requirement_id)
        if (
            owner_catalog is not None
            and owner_catalog.lowerer is not None
            and owner_catalog.lowerer.lowerer_id == "isolated-half-duplex-rs485@1"
            and requirement.role == "bus_interface"
            and not {"signal", "enable"} & bindings.get(requirement_id, {}).keys()
        ):
            # This lowerer has no externally driveable control. Its expansion
            # validates every adjustment and owns the shunt, pull and DE + /RE.
            continue
        if (
            owner_catalog is not None
            and owner_catalog.recipe is not None
            and _recipe_owns_enable_shunt(owner_catalog.recipe.definition)
            and requirement.parameters.get("enable_control") is True
        ):
            if bindings.get(requirement_id, {}).get("enable"):
                _fail(
                    "unsafe_enable_jumper_control",
                    "A recipe-owned EN-to-ground shunt must not also receive an external drive.",
                    requirement_id=requirement_id,
                    sheet=requirement.sheet,
                    evidence=[f"enable={bindings[requirement_id]['enable']}"],
                )
            continue
        bound = bindings.get(requirement_id, {})
        signal = bound.get("signal")
        control_rail = bound.get("vdd")
        targets = [
            (target_id, catalog)
            for target_id, catalog in catalogs.items()
            if catalog.source == "recipe"
            and "enable" in catalog.directions
            and bindings.get(target_id, {}).get("enable") == signal
        ]
        if not signal or len(targets) != 1:
            _fail(
                "enable_jumper_target_missing",
                (
                    f"jumper {requirement_id!r} must bind its signal to exactly one "
                    "recipe-published enable port"
                ),
                requirement_id=requirement_id,
                sheet=requirement.sheet,
                evidence=[
                    f"signal={signal!r}",
                    *[
                        f"{target_id}.enable"
                        for target_id, _catalog in targets
                    ],
                ],
            )
            continue
        target_id, target_catalog = targets[0]
        recipe = target_catalog.recipe.definition.recipe if target_catalog.recipe is not None else ""
        envelope = enable_control_drive_range(recipe)
        rail = intent.power.rails.get(control_rail) if control_rail else None
        control_source = str(rail.from_ref) if rail is not None and rail.from_ref is not None else ""
        self_powered = control_source.startswith(f"{target_id}.")
        peers = {
            (owner_id, port) for owner_id, ports in bindings.items()
            for port, net in ports.items() if net == signal
        }
        if (
            requirement.parameters.get("active_level") != "high"
            or rail is None
            or rail.from_ref is None
            or self_powered
            or envelope is None or not envelope[0] <= rail.voltage <= envelope[1]
            or bound.get("gnd") != bindings[target_id].get("gnd")
            or peers != {(requirement_id, "signal"), (target_id, "enable")}
        ):
            if recipe == "al8860-3w-power-led@2" and envelope is None:
                message = (
                    "AL8860 CTRL controls only the power LED, not the controller. "
                    "This recipe has no reviewed direct-drive jumper range. For LED-only "
                    "control, use a reviewed open-drain circuit; for controller enable, "
                    "use a reviewed circuit that switches or inhibits the controller."
                )
            elif self_powered:
                message = (
                    f"jumper {requirement_id!r} drives {target_id!r}.enable from "
                    f"{control_rail!r}, sourced by {control_source}. The converter cannot "
                    "start from its own switched output. Use an independent unswitched rail "
                    "within the reviewed EN limits or a reviewed input-biased enable circuit; "
                    "do not connect a high-voltage input directly to EN."
                )
            else:
                message = (
                    f"jumper {requirement_id!r} must drive {target_id!r}.enable high from a "
                    "sourced rail within that recipe's reviewed EN limits, with a common "
                    "return and no other drivers"
                )
            _fail(
                "unsafe_enable_jumper_control", message,
                requirement_id=requirement_id,
                sheet=requirement.sheet,
                evidence=[
                    f"target_recipe={recipe or '(none)'}",
                    f"control_rail={control_rail!r}",
                    f"control_source={control_source!r}",
                    f"control_voltage={getattr(rail, 'voltage', None)!r}",
                    f"enable_drive_range={envelope!r}",
                ],
            )

    # A selectable PD controller owns CC termination, not a physical receptacle.
    # Complete only an otherwise unowned, declared VBUS input; authored CC wiring
    # and existing sockets must remain the author's circuit, even when incomplete.
    from kicraft.design.part_identity import physical_inventory_record, reviewed_part

    pd_binding_notes: dict[str, list[str]] = {}
    authored_nets = {
        _net_identity(net)
        for net in (
            *endpoints,
            *intent.power.rails,
            *(signal.name for signal in signals),
            *(net for row in intent.requirements for net in row.ties.values()),
        )
    }
    for pd_id, catalog in sorted(tuple(catalogs.items())):
        if catalog.recipe is None or catalog.recipe.definition.recipe != "ch224k-pd-selectable@2":
            continue
        bound = bindings.get(pd_id, {})
        if any(bound.get(port) for port in ("cc1", "cc2")):
            pd_binding_notes[pd_id] = ["CC wiring is partially or fully authored; no socket was inferred"]
            continue
        vbus = bound.get("vbus")
        if vbus not in intent.power.rails:
            pd_binding_notes[pd_id] = ["VBUS must be bound to a rail declared under power.rails"]
            continue
        owners = []
        for owner_id, owner_catalog in catalogs.items():
            if bindings.get(owner_id, {}).get("vbus") != vbus:
                continue
            parts = owner_catalog.recipe.definition.parts if owner_catalog.recipe else ()
            direct = reviewed_part(requirements[owner_id].exact_part or "")
            if (
                direct is not None and "usb-c-receptacle" in direct.physical_features
            ) or any(
                (record := physical_inventory_record(
                    mpn=part.mpn, symbol=part.symbol, footprint=part.footprint
                )) is not None and "usb-c-receptacle" in record.physical_features
                for part in parts
            ):
                owners.append(owner_id)
        if owners:
            pd_binding_notes[pd_id] = [
                f"VBUS {vbus!r} already has receptacle ownership: {', '.join(sorted(owners))}; "
                "wire its CC ports explicitly"
            ]
            continue
        connector_id = f"{pd_id}_usb_c"
        cc_nets = (f"{pd_id}_CC1".upper(), f"{pd_id}_CC2".upper())
        conflicts = [
            name for name in (connector_id, *cc_nets)
            if name in models_by_id or name in requirements or _net_identity(name) in authored_nets
        ]
        if len(connector_id) > 64:
            conflicts.append(connector_id)
        if conflicts:
            _fail(
                "pd_receptacle_binding_conflict",
                f"requirement {pd_id!r} cannot add its PD receptacle: derived identity "
                f"{', '.join(repr(name) for name in conflicts)} conflicts with the design",
                requirement_id=pd_id,
                sheet=requirements[pd_id].sheet,
                evidence=[f"conflicting_identity={name}" for name in conflicts],
            )
            continue
        owner = requirements[pd_id]
        connector = IntentRequirement(
            id=connector_id, sheet=owner.sheet, role="connector",
            family="usb-c-pd-receptacle", exact_part="USB-C-PD-RECEPTACLE",
            functional_blocks=list(owner.functional_blocks),
        )
        connector_catalog = _catalog(connector, recipes, lowerers)
        assert connector_catalog is not None  # The reviewed construction is registered above.
        models_by_id[connector_id] = connector
        catalogs[connector_id] = connector_catalog
        requirements[connector_id] = CircuitRequirement(
            id=connector_id, sheet=owner.sheet, role="connector",
            family=connector.family, exact_part=connector.exact_part,
            functional_blocks=list(owner.functional_blocks),
        )
        for port, net in zip(("cc1", "cc2"), cc_nets):
            _bind(pd_id, port, net, "bidirectional", context="derived PD receptacle")
            _bind(connector_id, port, net, "bidirectional", context="derived PD receptacle")
        for port, net in (("vbus", vbus), ("gnd", GND_NET), ("shield", GND_NET)):
            _bind(connector_id, port, net, connector_catalog.directions[port],
                  context="derived PD receptacle")
        authored_nets.update(_net_identity(net) for net in cc_nets)
        derived_notes.append(
            f"{pd_id}: added same-sheet PD-only receptacle {connector_id}; its CC1/CC2 "
            f"connect to the controller, which owns CC termination, and VBUS carries {vbus} "
            "before and after negotiation (derived)"
        )

    # A declared voltage and a connection to a published supply input are
    # not a source. Report this before ERC flags or BOM work can hide it.
    usb_host_rails = {
        bindings[identifier].get("vbus")
        for identifier, owner in requirements.items()
        if owner.family in {_USB_DEVICE_CONNECTOR_FAMILY, "usb-c-pd-receptacle", "usb-c-power-sink"}
    }

    def _converter_hint(input_names, output_name, obligations=()) -> str:
        output_v = intent.power.rails[output_name].voltage
        hints = []
        for name in input_names:
            if name == output_name or name not in intent.power.rails:
                continue
            input_v = intent.power.rails[name].voltage
            options = qualified_converter_alternatives(
                recipes, input_v=input_v, output_v=output_v,
                bound_ports={"input": "power", "output": "power", "gnd": "power"},
                obligations=obligations,
            )
            if options:
                choices = ", ".join(f"{item.family} ({item.exact_part})" for item in options)
                hints.append(f"{name} ({input_v:g} V) → {output_v:g} V: {choices}")
        return (" Reviewed converter choices at the declared voltages: " + "; ".join(hints)
                + ". Check the full input range, headroom and load.") if hints else ""

    for identifier, catalog in sorted(catalogs.items()):
        if catalog.lowerer is None:
            continue
        for supply_port in catalog.lowerer.supply_port_keys:
            rail = bindings[identifier].get(supply_port)
            if rail not in intent.power.rails or rail in usb_host_rails:
                continue  # Missing or non-rail bindings are handled by the lowerer.
            source = rail_source_contacts.get(rail)
            load = f"{identifier}.{supply_port}"
            if source is not None:
                owner_id, port = source
                source_catalog = catalogs[owner_id]
                lowerer = source_catalog.lowerer
                owner = requirements[owner_id]
                # A terminal's positive contact is a source only at a reviewed
                # power entry with its matching return, not on an arbitrary load.
                entry_return = (
                    power_output_source_return_port(owner, port, catalog=source_catalog)
                    if owner.role == "power_input" and lowerer is not None else None
                )
                if (owner_id != identifier and port not in {"input", "vin"}
                        and (port == "vbus" or not _supply_port_name(port)
                             or (entry_return is not None and bindings[owner_id].get(entry_return) == GND_NET))
                        and (lowerer is None or port not in lowerer.supply_port_keys)):
                    if source_catalog.source == "declared":
                        inputs = bindings[owner_id]
                        _fail(
                            "lowerer_supply_implementation_unreviewed",
                            f"{load} takes {rail!r} from {owner_id}.{port}, "
                            f"but {owner.exact_part or owner.family!r} only has model-declared "
                            "ports; that does not establish a buildable power source. Preserve "
                            "the brief's source, protection and exact requirements. Select a "
                            "reviewed construction and bind its actual ports, or report the "
                            "unsupported requirement."
                            + _converter_hint((inputs.get("input") or inputs.get("vin"),),
                                              rail, owner.obligations),
                            requirement_id=owner_id,
                            sheet=owner.sheet,
                            evidence=[f"load={load}", f"rail={rail}", f"source={owner_id}.{port}"],
                        )
                    continue
            external_inputs = (
                name for name, (owner_id, _) in sorted(rail_source_contacts.items())
                if requirements[owner_id].role == "power_input"
            )
            _fail(
                "lowerer_supply_source_unspecified",
                f"{load} draws {intent.power.rails[rail].voltage:g} V from {rail!r}, but that "
                f"rail has no independent source contact. Bind power.rails[{rail!r}].from "
                "to the actual supply output or input connector contact. If the requested "
                "source voltage differs, add a compatible reviewed regulator fed by the "
                "requested source (after any required protection), not a second external "
                "supply or a load pin." + _converter_hint(external_inputs, rail),
                requirement_id=identifier,
                sheet=requirements[identifier].sheet,
                evidence=[f"load={load}", f"rail={rail}", f"source={source}"],
            )

    for requirement_id, catalog in sorted(catalogs.items()):
        if catalog.source != "recipe":
            continue
        bound = bindings.get(requirement_id, {})
        for port in sorted(catalog.required):
            if bound.get(port) or catalog.directions.get(port) == "output":
                continue  # a required output is exposed on its own edge connector above
            recipe = catalog.recipe.definition.recipe if catalog.recipe is not None else "recipe"
            _fail(
                "unbound_required_port",
                (
                    f"requirement {requirement_id!r} port {port!r} is required by {recipe} and "
                    "nothing wires it; state a signal that uses the port, or tie it to a declared "
                    "net"
                ),
                requirement_id=requirement_id,
                sheet=requirements[requirement_id].sheet,
                evidence=[f"ports={catalog.choices}", *pd_binding_notes.get(requirement_id, [])],
            )

    if diagnostics:
        raise ArchitectureIntentError(diagnostics)

    # `interfaces` follows the ports the design bound (see `_derived_interfaces`), so the
    # allocator is asked for exactly the interfaces this design actually uses.
    for requirement_id, requirement in requirements.items():
        model = models_by_id.get(requirement_id)
        if model is None or catalogs[requirement_id].source != "recipe":
            continue
        parameters = dict(requirement.parameters)
        interfaces = _derived_interfaces(
            list(requirement.interfaces), set(bindings.get(requirement_id, {})), parameters
        )
        requirements[requirement_id] = requirement.model_copy(
            update={"interfaces": interfaces, "parameters": parameters}
        )

    final_requirements = [
        requirements[requirement_id].model_copy(update={"ports": bindings[requirement_id]})
        for requirement_id in sorted(requirements)
    ]
    declared = sorted(
        requirement_id
        for requirement_id, catalog in catalogs.items()
        if catalog.source == "declared"
    )
    notes = [
        (
            f"{requirement_id}: interface declared by the model for {models_by_id[requirement_id].family}"
            + (
                f" ({models_by_id[requirement_id].exact_part})"
                if models_by_id[requirement_id].exact_part
                else ""
            )
            + "; its pin functions are a claim, not verified against a curated recipe (derived)"
        )
        for requirement_id in declared
    ]
    # A declared programming path is the design decision the checks look for in the slot's own
    # text; recording it here keeps the statement the model made instead of asking for it twice.
    notes.extend(
        f"{requirement_id}: programming and reset path {models_by_id[requirement_id].programming} "
        "(declared)"
        for requirement_id in sorted(models_by_id)
        if models_by_id[requirement_id].programming
    )
    return Architecture(
        topologies=dict(intent.topologies),
        rail_voltages={
            **{net: rail.voltage for net, rail in intent.power.rails.items()},
            GND_NET: 0.0,
        },
        comms_protocols=list(intent.comms_protocols),
        standard_form_factor=intent.standard_form_factor,
        mcu_present=intent.mcu_present,
        sheets=sheets,
        power_nets=[GND_NET, *sorted(rail_names)],
        inter_sheet_nets=_inter_sheet_nets(final_requirements, endpoints, rail_names),
        assumptions=[*intent.assumptions, *derived_notes, *renamed, *notes],
        advisories=[
            ArchitectureAdvisory(
                code=row.code,
                message=row.message,
                evidence=[
                    *([f"requirement={row.requirement_id}"] if row.requirement_id else []),
                    *([f"sheet={row.sheet}"] if row.sheet else []),
                    *row.evidence,
                ],
            )
            for row in advisories
        ],
        requirements=final_requirements,
        power_output_header_contracts=power_output_header_contracts,
        obligations=list(intent.obligations),
        declared_interfaces=declared,
    )


def _usb_vbus_rail(intent: ArchitectureIntent) -> str | None:
    """The 5 V rail a USB socket exposes, never a guess.

    Preference: the rail the board's own *USB* power input generates (that is the
    host's VBUS, exactly what a USB socket's VBUS pin carries), then a single rail
    named VBUS/+5V, then a single rail at ~5 V. Two candidates at any step mean the
    design has not said which rail the socket exposes, and the model is asked rather
    than guessed at.

    The board's other inputs are deliberately NOT candidates: a 12 V barrel jack or a
    screw terminal generating a rail is not a USB supply, and putting the jack's rail on
    a socket's VBUS describes a board that does not survive being plugged in (live run
    904's RP2040 brief is powered from 12 V DC). Such a design is refused with the rail
    it must declare instead.
    """
    usb_input_ids = {
        row.id
        for row in intent.requirements
        if row.role == "power_input" and "usb" in row.family.casefold()
    }
    from_input = [
        net
        for net, rail in intent.power.rails.items()
        if rail.from_ref and rail.from_ref.partition(".")[0] in usb_input_ids
    ]
    # A self-powered board may have both regulated +5V and the host's VBUS.
    # The USB data edge's explicit rail declaration disambiguates them without
    # joining the two supplies merely because their voltages happen to match.
    explicit = {
        name
        for signal in intent.signals
        if signal.from_ref.rsplit(".", 1)[-1].lower() in _USB_DATA_PORTS
        and any(peer.startswith(EDGE_PREFIX) for peer in signal.peers())
        for name in signal.rails
    }
    if explicit:
        if len(explicit) != 1:
            return None
        name = next(iter(explicit))
        rail = intent.power.rails.get(name)
        return name if rail is not None and abs(rail.voltage - 5.0) <= 0.5 else None
    if len(from_input) == 1:
        name = from_input[0]
        return name if abs(intent.power.rails[name].voltage - 5.0) <= 0.5 else None
    named = [name for name in _USB_VBUS_RAIL_NAMES if name in intent.power.rails]
    if len(named) == 1:
        name = named[0]
        return name if abs(intent.power.rails[name].voltage - 5.0) <= 0.5 else None
    volts = [name for name, rail in intent.power.rails.items() if abs(rail.voltage - 5.0) <= 0.5]
    return volts[0] if len(volts) == 1 else None


def _inter_sheet_nets(
    requirements: list[CircuitRequirement],
    endpoints: dict[str, list[tuple[str, str]]],
    rail_names: set[str],
) -> list[InterSheetNet]:
    """One record per net with ≥2 sheet endpoints, GND and rails first, in declaration order."""
    order = [GND_NET, *sorted(rail_names - {GND_NET})]
    order.extend(name for name in endpoints if name != GND_NET and name not in rail_names)
    return [
        InterSheetNet(
            name=name,
            endpoints=[SheetPin(sheet=sheet, direction=direction) for sheet, direction in rows],
        )
        for name in order
        if len(rows := endpoints.get(name, [])) >= 2
    ]


ArchitectureIntent.model_rebuild()
