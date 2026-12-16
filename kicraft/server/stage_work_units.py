"""Pure work-unit planning, validation, merging, and draft persistence."""

from __future__ import annotations
import hashlib
from functools import lru_cache
import json
import re

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Literal
from pathlib import Path

from pydantic import ValidationError

from kicraft.fsutil import atomic_write_text
from kicraft.design.models import StageDiagnostic, is_power_or_ground_name
from kicraft.design.recipes import locked_no_connect_pins, locked_pin_assignments
from kicraft.design.synthesis.symbol_pinout import canonical_symbol_id
from kicraft.parts_library.loader import PartManifestLookup
from .stage_contracts import (
    BomArrayGroup,
    BomComponentGroup,
    BomStageResponse,
    ConnectedPinAssignment,
    NoConnectPinAssignment,
    WiringStageResponse,
    _expand_bom_groups,
    _normalize_stage_response,
    _requirement_owns_protected_group,
    _sheet_owns_usb_c_connector,
    _validate_power_requirement_contracts,
)

WORK_UNIT_WIRING_PIN_LIMIT = 256
_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "sixteen": 16,
}


@dataclass(frozen=True)
class StageWorkUnit:
    """Immutable ownership boundary for one bounded BOM or wiring generation call."""

    unit_id: str
    stage: Literal["bom", "wiring"]
    sheet: str
    refs: tuple[str, ...] = ()
    expected_pins: tuple[tuple[str, str], ...] = ()
    requirement_ids: tuple[str, ...] = ()
    owned_roles: tuple[str, ...] = ()
    excluded_refs: tuple[str, ...] = ()
    excluded_pins: tuple[tuple[str, str], ...] = ()
    planned_resolution_source: str = "llm"
    recipe_ids: tuple[str, ...] = ()
    lowerer_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnitResolution:
    """Validated work and the current proposal frontier, without committing state."""

    stage: Literal["bom", "wiring"]
    prompt_state: dict
    extras: dict
    units: tuple[StageWorkUnit, ...]
    remaining: tuple[StageWorkUnit, ...]
    accepted: dict[str, dict]
    unit_sources: dict[str, str]
    diagnostics: tuple[StageDiagnostic, ...] = ()
    graph: dict | None = None


def _architecture_sheets(prompt_state: dict) -> tuple[str, ...]:
    architecture = prompt_state.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("work-unit planning requires architecture")
    sheets = architecture.get("sheets")
    if not isinstance(sheets, list) or not sheets:
        raise ValueError("work-unit planning requires nonempty architecture.sheets")
    names = tuple(
        str(sheet.get("name")) for sheet in sheets if isinstance(sheet, dict) and sheet.get("name")
    )
    if len(names) != len(sheets) or len(set(names)) != len(names):
        raise ValueError("architecture.sheets must contain unique named objects")
    return names


def _pin_numbers(info: object) -> tuple[str, ...]:
    if not isinstance(info, dict):
        return ()
    seen: set[str] = set()
    numbers: list[str] = []
    for pin in info.get("pins") or []:
        if not isinstance(pin, dict) or pin.get("number") is None:
            continue
        number = str(pin["number"])
        if number not in seen:
            seen.add(number)
            numbers.append(number)
    return tuple(numbers)


def _ref_pin_inventory(prompt_state: dict, extras: dict) -> dict[str, tuple[str, ...]]:
    """Return exact per-reference pin inventories, accepting legacy symbol-keyed extras."""
    bom = prompt_state.get("bom")
    if not isinstance(bom, dict):
        raise ValueError("wiring work-unit planning requires a committed BOM")
    pinouts = extras.get("symbol_pinouts")
    if not isinstance(pinouts, dict):
        raise ValueError("wiring work-unit planning requires extras.symbol_pinouts")
    inventory: dict[str, tuple[str, ...]] = {}
    for part in bom.get("parts") or []:
        if not isinstance(part, dict) or not part.get("ref"):
            continue
        ref = str(part["ref"])
        symbol = str(part.get("symbol") or "")
        info = pinouts.get(ref)
        if info is None:
            info = pinouts.get(symbol)
        inventory[ref] = _pin_numbers(info)
    return inventory


def _locked_pin_sets(
    prompt_state: dict, extras: dict
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    bom = prompt_state.get("bom")
    if not isinstance(bom, dict):
        return set(), set()
    connected = set(locked_pin_assignments(bom))
    no_connect = set(locked_no_connect_pins(bom))
    for row in extras.get("locked_pin_assignments") or extras.get("recipe_locked_pins") or []:
        if isinstance(row, dict) and row.get("ref") is not None and row.get("pin") is not None:
            connected.add((str(row["ref"]), str(row["pin"])))
    for row in extras.get("locked_no_connect_pins") or []:
        if isinstance(row, dict) and row.get("ref") is not None and row.get("pin") is not None:
            no_connect.add((str(row["ref"]), str(row["pin"])))
    return connected, no_connect


def _assert_wiring_unit_ownership(
    units: list[StageWorkUnit],
    inventory: dict[str, tuple[str, ...]],
    locked_connected: set[tuple[str, str]],
    locked_no_connect: set[tuple[str, str]],
) -> None:
    overlap = locked_connected & locked_no_connect
    if overlap:
        rendered = ", ".join(f"{ref}.{pin}" for ref, pin in sorted(overlap))
        raise ValueError(f"wiring pin ownership overlaps locked connection/no-connect: {rendered}")
    all_pins = {(ref, pin) for ref, pins in inventory.items() for pin in pins}
    locked = locked_connected | locked_no_connect
    unknown_locked = locked - all_pins
    # A missing inventory is a stage-prep concern. Do not reinterpret an empty
    # mocked/legacy inventory as proof that trusted deterministic pins are bad.
    if all_pins and unknown_locked:
        rendered = ", ".join(f"{ref}.{pin}" for ref, pin in sorted(unknown_locked))
        raise ValueError(f"locked wiring ownership references unknown pins: {rendered}")
    owners: dict[tuple[str, str], str] = {}
    for unit in units:
        for pin in unit.expected_pins:
            prior = owners.get(pin)
            if prior is not None:
                raise ValueError(
                    f"wiring pin ownership overlaps for {pin[0]}.{pin[1]}: {prior}, {unit.unit_id}"
                )
            owners[pin] = unit.unit_id
    missing = all_pins - locked - set(owners)
    extra = set(owners) - all_pins
    if missing or extra:
        detail = []
        if missing:
            detail.append(
                "unowned=" + ",".join(f"{ref}.{pin}" for ref, pin in sorted(missing)[:20])
            )
        if extra:
            detail.append("unknown=" + ",".join(f"{ref}.{pin}" for ref, pin in sorted(extra)[:20]))
        raise ValueError("wiring pin ownership is not exact: " + "; ".join(detail))


def _assert_deterministic_endpoints(
    units: list[StageWorkUnit],
    prompt_state: dict,
    extras: dict,
    inventory: dict[str, tuple[str, ...]],
) -> None:
    """Prove deterministic sheet contracts from assignments, never spare pins."""
    bom = prompt_state.get("bom") or {}
    ref_sheets = {
        str(part["ref"]): str(part.get("sheet") or "")
        for part in bom.get("parts") or []
        if isinstance(part, dict) and part.get("ref")
    }
    # A sheet with no wireable pins (e.g. mounting holes) cannot carry an
    # assignment at all: the wiring stage owns pins, not sheet labels. Enforcing
    # coverage there made any grounded mechanical sheet unrealizable.
    pinned_sheets = {
        str(part.get("sheet") or "")
        for part in bom.get("parts") or []
        if isinstance(part, dict) and part.get("ref") and inventory.get(str(part.get("ref")))
    }
    carried = {
        (ref_sheets.get(ref), net) for (ref, _pin), net in locked_pin_assignments(bom).items()
    }
    for row in extras.get("locked_pin_assignments") or extras.get("recipe_locked_pins") or []:
        if isinstance(row, dict) and row.get("net"):
            carried.add((ref_sheets.get(str(row.get("ref"))), str(row["net"])))
    model_sheets: set[str] = set()
    parts_by_ref = {
        str(part["ref"]): part
        for part in bom.get("parts") or []
        if isinstance(part, dict) and part.get("ref")
    }
    for unit in units:
        try:
            candidate = deterministic_wiring_candidate(unit, prompt_state, extras)
        except (TypeError, ValueError) as exc:
            raise _attributed_deterministic_error(unit, exc) from exc
        if candidate is not None:
            carried.update(
                (unit.sheet, str(row["net"]))
                for row in candidate.get("pins") or []
                if row.get("net")
            )
        elif unit.lowerer_ids:
            raise _attributed_deterministic_error(
                unit, ValueError("known lowerer wiring could not be rendered")
            )
        elif any(
            parts_by_ref[ref].get("resolution_source") != "recipe"
            and not (
                parts_by_ref[ref].get("resolution_source") == "lowerer"
                and parts_by_ref[ref].get("lowering_requirement_id")
                and parts_by_ref[ref].get("lowering_role")
            )
            for ref in unit.refs
        ):
            # A model-owned inventory is not proof of electrical realization.
            # Its assignments remain subject to unit and aggregate commit gates.
            model_sheets.add(unit.sheet)
    missing = []
    for net in (prompt_state.get("architecture") or {}).get("inter_sheet_nets") or []:
        if not isinstance(net, dict) or is_power_or_ground_name(str(net.get("name") or "")):
            # Power/ground crosses via global power symbols (and is covered by
            # §9.11 per-pin coverage), never by a model wiring assignment — the
            # same exemption §9.14 makes.
            continue
        for endpoint in net.get("endpoints") or []:
            sheet = str(endpoint.get("sheet") or "")
            name = str(net.get("name") or "")
            if (
                sheet in pinned_sheets
                and sheet not in model_sheets
                and (sheet, name) not in carried
            ):
                missing.append(f"{sheet}:{name}")
    if missing:
        raise ValueError(
            "deterministic_endpoint_unrealizable: no carrying assignment for "
            + ", ".join(sorted(set(missing)))
        )


def plan_stage_work_units(
    stage: str, prompt_state: dict, extras: dict
) -> tuple[StageWorkUnit, ...]:
    """Plan deterministic sheet-local BOM or bounded exact-pin wiring units."""
    architecture = prompt_state.get("architecture") or {}
    sheets = _architecture_sheets(prompt_state)
    if prompt_state.get("functional_spec") is not None:
        from kicraft.design.models import Architecture, FunctionalSpec
        from kicraft.design.synthesis.validation import check_every_block_has_sheet

        coverage = check_every_block_has_sheet(
            FunctionalSpec.model_validate(prompt_state["functional_spec"]),
            Architecture.model_validate(architecture),
        )
        if not coverage.ok:
            raise ValueError(
                "work-unit planning requires complete functional block ownership: "
                + "; ".join(coverage.offenders or [coverage.message])
            )
    if stage == "bom":
        _validate_power_requirement_contracts(architecture, prompt_state)
        requirements = [
            requirement
            for requirement in architecture.get("requirements") or []
            if isinstance(requirement, dict)
        ]
        if requirements:
            selected = {
                str(requirement_id)
                for selection in architecture.get("recipe_selections") or []
                if isinstance(selection, dict)
                for requirement_id in selection.get("requirement_ids") or []
            }
            recipe_ids_by_sheet: dict[str, set[str]] = {}
            for selection in architecture.get("recipe_selections") or []:
                if not isinstance(selection, dict):
                    continue
                for sheet in (selection.get("sheets") or {}).values():
                    recipe_ids_by_sheet.setdefault(str(sheet), set()).add(
                        str(selection.get("recipe"))
                    )
            from kicraft.design.lowering import lower_requirement
            from kicraft.design.models import CircuitRequirement

            # A requirement gets its own bounded unit only when a deterministic
            # lowerer can resolve it. A plain requirement (made-up family, no
            # lowerer) forced the model to invent parts from the requirement
            # alone, which it could not: those units came back empty and
            # exhausted the stage. Plain requirements roll up into ONE
            # sheet-scoped unit per sheet, where the model sees the sheet's
            # function text and can emit a coherent part set.
            determinable_ids: set[str] = set()
            lowerer_ids_by_requirement: dict[str, str | None] = {}
            for requirement in requirements:
                if str(requirement.get("id")) in selected:
                    continue
                requirement_id = str(requirement.get("id") or "<unknown>")
                try:
                    artifact = lower_requirement(CircuitRequirement.model_validate(requirement))
                except (TypeError, ValueError):
                    # Keep a known lowerer as compiler-owned work so its own
                    # attributed candidate validation reports the defect rather
                    # than silently turning it into a model-owned sheet.
                    determinable_ids.add(requirement_id)
                    lowerer_ids_by_requirement[requirement_id] = None
                    continue
                if artifact is not None:
                    determinable_ids.add(requirement_id)
                    lowerer_ids_by_requirement[requirement_id] = artifact.lowerer_id

            units: list[StageWorkUnit] = []
            for requirement in requirements:
                if str(requirement.get("id")) not in determinable_ids:
                    continue
                requirement_id = str(requirement["id"])
                sheet = str(requirement["sheet"])
                lowerer_id = lowerer_ids_by_requirement[requirement_id]
                units.append(
                    StageWorkUnit(
                        unit_id=f"bom-r{len(units):03d}",
                        stage="bom",
                        sheet=sheet,
                        requirement_ids=(requirement_id,),
                        owned_roles=(str(requirement["role"]),),
                        planned_resolution_source="lowerer",
                        recipe_ids=tuple(sorted(recipe_ids_by_sheet.get(sheet, set()))),
                        lowerer_ids=((lowerer_id,) if lowerer_id else ()),
                    )
                )

            plain_by_sheet: dict[str, list[dict]] = {}
            for requirement in requirements:
                requirement_id = str(requirement.get("id"))
                if requirement_id in selected or requirement_id in determinable_ids:
                    continue
                plain_by_sheet.setdefault(str(requirement["sheet"]), []).append(requirement)

            for sheet in sheets:
                sheet_requirements = plain_by_sheet.get(sheet, [])
                if sheet_requirements:
                    units.append(
                        StageWorkUnit(
                            unit_id=f"bom-s{len(units):03d}",
                            stage="bom",
                            sheet=sheet,
                            requirement_ids=tuple(str(req["id"]) for req in sheet_requirements),
                            owned_roles=tuple(
                                dict.fromkeys(str(req["role"]) for req in sheet_requirements)
                            ),
                            planned_resolution_source="llm",
                            recipe_ids=tuple(sorted(recipe_ids_by_sheet.get(sheet, set()))),
                        )
                    )
                elif sheet not in recipe_ids_by_sheet and not any(
                    unit.sheet == sheet for unit in units
                ):
                    units.append(
                        StageWorkUnit(
                            unit_id=f"bom-s{len(units):03d}",
                            stage="bom",
                            sheet=sheet,
                        )
                    )
            return tuple(units)
        return tuple(
            StageWorkUnit(
                unit_id=f"bom-s{index:03d}",
                stage="bom",
                sheet=sheet,
            )
            for index, sheet in enumerate(sheets)
        )
    if stage != "wiring":
        raise ValueError(f"work units are unsupported for stage {stage!r}")

    bom = prompt_state.get("bom")
    if not isinstance(bom, dict):
        raise ValueError("wiring work-unit planning requires a committed BOM")
    inventory = _ref_pin_inventory(prompt_state, extras)
    locked_connected, locked_no_connect = _locked_pin_sets(prompt_state, extras)
    locked = locked_connected | locked_no_connect
    bom_requirements = (
        {unit.unit_id: unit.requirement_ids for unit in plan_stage_work_units("bom", prompt_state, {})}
        if architecture.get("requirements") else {}
    )
    parts_by_sheet: dict[str, list[dict]] = {sheet: [] for sheet in sheets}
    for part in bom.get("parts") or []:
        if not isinstance(part, dict) or not part.get("ref"):
            continue
        sheet = str(part.get("sheet") or "")
        if sheet not in parts_by_sheet:
            raise ValueError(f"BOM ref {part['ref']!r} uses unknown architecture sheet {sheet!r}")
        parts_by_sheet[sheet].append(part)

    recipe_manifests = [
        manifest for manifest in bom.get("recipe_ownership") or [] if isinstance(manifest, dict)
    ]
    excluded_refs = tuple(
        sorted({str(ref) for manifest in recipe_manifests for ref in manifest.get("refs") or []})
    )
    recipe_ids = tuple(sorted({str(manifest.get("recipe")) for manifest in recipe_manifests}))
    units: list[StageWorkUnit] = []
    unit_index = 0
    for sheet in sheets:
        lowerer_buckets: dict[tuple[str, str], list[dict]] = {}
        ordinary_buckets: dict[str, list[dict]] = {}
        for part in parts_by_sheet[sheet]:
            if (
                part.get("resolution_source") == "lowerer"
                and part.get("resolution_id")
                and part.get("lowering_requirement_id")
            ):
                key = (
                    str(part["resolution_id"]),
                    str(part["lowering_requirement_id"]),
                )
                lowerer_buckets.setdefault(key, []).append(part)
            else:
                # Preserve the BOM work unit as the smallest proven ownership
                # boundary. Legacy parts without provenance share one sheet unit.
                resolution_id = str(part.get("resolution_id") or "__sheet__")
                ordinary_buckets.setdefault(resolution_id, []).append(part)
        batches = [
            (parts, lowerer_id, (requirement_id,))
            for (lowerer_id, requirement_id), parts in lowerer_buckets.items()
        ]
        batches.extend(
            (parts, None, bom_requirements.get(source_id, ()))
            for source_id, parts in ordinary_buckets.items()
        )

        for batch_parts, lowerer_id, requirement_ids in batches:
            pending_refs: list[str] = []
            pending_pins: list[tuple[str, str]] = []

            def flush() -> None:
                nonlocal unit_index
                if not pending_pins:
                    return
                units.append(
                    StageWorkUnit(
                        unit_id=f"wiring-u{unit_index:03d}",
                        stage="wiring",
                        sheet=sheet,
                        refs=tuple(pending_refs),
                        expected_pins=tuple(pending_pins),
                        excluded_refs=excluded_refs,
                        excluded_pins=tuple(sorted(locked)),
                        planned_resolution_source=("lowerer" if lowerer_id is not None else "llm"),
                        recipe_ids=recipe_ids,
                        lowerer_ids=((lowerer_id,) if lowerer_id is not None else ()),
                        requirement_ids=requirement_ids,
                    )
                )
                unit_index += 1
                pending_refs.clear()
                pending_pins.clear()

            for part in batch_parts:
                ref = str(part["ref"])
                ref_pins = [
                    (ref, pin) for pin in inventory.get(ref, ()) if (ref, pin) not in locked
                ]
                if not ref_pins:
                    continue
                if len(ref_pins) > WORK_UNIT_WIRING_PIN_LIMIT:
                    flush()
                    for start in range(
                        0,
                        len(ref_pins),
                        WORK_UNIT_WIRING_PIN_LIMIT,
                    ):
                        pin_slice = tuple(ref_pins[start : start + WORK_UNIT_WIRING_PIN_LIMIT])
                        units.append(
                            StageWorkUnit(
                                unit_id=f"wiring-u{unit_index:03d}",
                                stage="wiring",
                                sheet=sheet,
                                refs=(ref,),
                                expected_pins=pin_slice,
                                excluded_refs=excluded_refs,
                                excluded_pins=tuple(sorted(locked)),
                                planned_resolution_source=(
                                    "lowerer" if lowerer_id is not None else "llm"
                                ),
                                recipe_ids=recipe_ids,
                                lowerer_ids=((lowerer_id,) if lowerer_id is not None else ()),
                                requirement_ids=requirement_ids,
                            )
                        )
                        unit_index += 1
                    continue
                if pending_pins and len(pending_pins) + len(ref_pins) > WORK_UNIT_WIRING_PIN_LIMIT:
                    flush()
                pending_refs.append(ref)
                pending_pins.extend(ref_pins)
            flush()
    _assert_wiring_unit_ownership(
        units,
        inventory,
        locked_connected,
        locked_no_connect,
    )
    _assert_deterministic_endpoints(units, prompt_state, extras, inventory)
    return tuple(units)


class WorkUnitValidationError(ValueError):
    """A locally invalid unit candidate with all ownership defects attached."""

    def __init__(
        self, unit_id: str, defects: dict[str, list[str]], *, unit: StageWorkUnit | None = None,
    ):
        self.unit_id = unit_id
        self.defects = defects
        self.unit = unit
        detail = "; ".join(f"{name}={values[:12]!r}" for name, values in defects.items() if values)
        super().__init__(f"work unit {unit_id} invalid: {detail}")


def unit_defect_diagnostic(error: "WorkUnitValidationError", error_text: str) -> dict:
    """A unit refusal as a stage ``diagnostics`` row, in ``StageDiagnostic`` shape.

    The stage stamp falls back to the drive's bare ``diagnostic`` when it produced no
    ``diagnostics`` rows, and that row is typed: ``code``/``severity``/``message`` are
    required and extra keys are forbidden. A raw ``{unit_id, defects}`` map therefore made
    the whole state unreadable by ``ConversationState.model_validate`` -- every state saved
    after a BOM/wiring unit exhausted its repair loop, which is exactly the state an
    investigation replays and the state ``stage_driver replay`` exists to iterate on.

    The per-check offender lists move into ``evidence``, where a reader still sees which
    check failed and which groups the unit emitted.
    """
    offenders = [
        f"{check}: {'; '.join(str(row) for row in rows)}"
        for check, rows in sorted(error.defects.items())
        if rows
    ]
    primary = next(
        (check for check, rows in sorted(error.defects.items()) if rows), "unit_repair_exhausted"
    )
    return {
        "code": primary.replace("-", "_"),
        "severity": "repair_required",
        "message": error_text,
        "evidence": [f"unit {error.unit_id}", *offenders],
        # The machine-readable identity the callers and tests already read: the row is a
        # typed StageDiagnostic AND still names the unit and its per-check offenders.
        "unit_id": error.unit_id,
        "defects": error.defects,
        **({"sheet": error.unit.sheet} if error.unit else {}),
        **(
            {"requirement_id": error.unit.requirement_ids[0]}
            if error.unit and len(error.unit.requirement_ids) == 1 else {}
        ),
    }


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def _unit_requirement(unit: StageWorkUnit, prompt_state: dict):
    from kicraft.design.models import CircuitRequirement

    if len(unit.requirement_ids) != 1:
        return None
    requirement_id = unit.requirement_ids[0]
    for row in (prompt_state.get("architecture") or {}).get("requirements") or []:
        if isinstance(row, dict) and str(row.get("id")) == requirement_id:
            return CircuitRequirement.model_validate(row)
    return None


_HIROSE_FH12_05_PIN_COUNTS = {
    6,
    8,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    22,
    24,
    25,
    26,
    28,
    30,
    32,
    33,
    34,
    35,
    36,
    40,
    45,
    50,
    53,
}


def _requirement_needs_controller(requirement: dict) -> bool:
    return (
        str(requirement.get("role")) in {"mcu_core", "regulator"}
        or _identity_token(requirement.get("family"))
        in {"usbpdtrigger", "usbpdfixedtrigger", "usbpdselectabletrigger"}
        or "controller"
        in re.split(
            r"[^a-z0-9]+",
            f"{requirement.get('id', '')} {requirement.get('family', '')}".lower(),
        )
    )


def _required_physical_feature(requirement: dict) -> str | None:
    """Use typed families, never a sheet name or component-group label."""
    from kicraft.design.part_identity import (
        canonical_physical_features,
        class_key,
        reviewed_parts_for_feature,
    )

    declared_family = str(requirement.get("family") or "")
    if reviewed_parts_for_feature(declared_family):
        return declared_family
    family = _identity_token(requirement.get("family"))
    if family == "switchinput" and any(
        isinstance(obligation, dict)
        and obligation.get("kind") == "adjustability"
        and "jumper" in canonical_physical_features(
            class_key(str(obligation.get("mechanism") or ""))
        )
        for obligation in requirement.get("obligations") or []
    ):
        # The same lowerer owns two physical circuits: an ordinary button, or
        # a removable header shunt and its bias resistor. The committed typed
        # mechanism chooses which real physical part this gate must prove.
        return "jumper"
    if family in {
        "pinheader",
        "genericheader",
        "header",
        "spiheader",
        "gpioheader",
    }:
        return "header"
    if family == "fpcconnector":
        return "fpc"
    if family in {"switchinput", "button", "pushbutton", "bootbutton", "resetbutton"}:
        return "button"
    if family in {"voltageselectorswitch", "selectorswitch", "selector"}:
        return "selector"
    if family == "coincellholder":
        return "coin-cell-holder"
    return None


def _bundled_reviewed_record(group: BomComponentGroup):
    """The reviewed record for a group whose identity IS the curated bundle's.

    The parts loader resolves an MPN to a curated bundle whose symbol/footprint pair can
    differ from the reviewed record's name for the same device (KiCad-stock vs vendored
    easyeda). It is one MPN and one device, so the group must classify: otherwise the
    physical-obligation check reports a part the BOM did resolve as "requires 1 real
    <class>, found 0". The group's MPN is not trusted here -- the bundle manifest's own
    MPN selects the record, resolved through the same reviewed order-code equivalences
    ``physical_inventory_record`` uses. A bundle whose manifest names an equivalent
    spelling of a reviewed order code (the machine's ``max31855`` bundle names
    ``MAX31855KASA+T``, the tape-and-reel carrier of the reviewed ``MAX31855KASA+``) is
    otherwise left unclassifiable although the two are the same device.
    """
    from kicraft.design.part_identity import (
        reviewed_identity_for_order_code,
        reviewed_part,
    )

    library = (group.symbol or "").partition(":")[0]
    if not library:
        return None
    by_name, _by_mpn = _curated_part_indexes()
    loaded = by_name.get(library)
    if loaded is None:
        return None
    if group.symbol != f"{library}:{loaded.manifest.symbol_name}":
        return None
    if group.footprint != f"{library}:{loaded.manifest.footprint_name}":
        return None
    mpn = str(loaded.manifest.mpn or "").strip()
    if not mpn:
        return None
    return reviewed_part(reviewed_identity_for_order_code(mpn))


def _group_matches_requirement_identity(group: BomComponentGroup, requirement: dict) -> bool:
    """Match a reviewed exact_part through its complete physical record.

    ``exact_part`` may name the brief's unqualified device or family (``MAX31855``,
    ``STM32F103``) rather than the order code the library carries (``MAX31855KASA+``);
    both denote the same reviewed hardware, so every accepted concrete identity for that
    name is compared against the group's own resolved identity. A group that resolves to
    none of them is not this requirement's implementation, and a group with no reviewed
    record still needs the compiler's verified lowerer/recipe provenance.
    """
    from kicraft.design.part_identity import (
        accepted_part_identities,
        physical_inventory_record,
        reviewed_part,
    )

    exact_part = str(requirement.get("exact_part") or "").strip()
    if not exact_part:
        return _requirement_owns_protected_group(group, (requirement,))
    exact_reviewed = reviewed_part(exact_part)
    record = physical_inventory_record(
        mpn=group.mpn,
        symbol=group.symbol,
        footprint=group.footprint,
    ) or _bundled_reviewed_record(group)
    if exact_reviewed is not None:
        return record is not None and record.identity == exact_reviewed.identity
    accepted = {
        str(identity).casefold() for identity in accepted_part_identities(exact_part)
    }
    if record is not None and str(record.identity).casefold() in accepted:
        return True
    return _requirement_owns_protected_group(group, (requirement,))


def _keep_one_connector_group(
    groups: list[BomComponentGroup],
    unit: StageWorkUnit,
    prompt_state: dict,
) -> tuple[list[BomComponentGroup], int]:
    """Keep one connector group per connector requirement.

    A connector requirement is one physical connector; its declared ports are that connector's
    contacts. Live walkthrough (2026-09-25): each actuator sheet emitted two JST-XH parts (J4/J5
    and J6/J7) -- four connectors for a brief that names two -- because the requirement's two
    contacts read as two instances. The quantity gate is a minimum, so nothing refused it.
    """
    requirement_ids = tuple(getattr(unit, "requirement_ids", ()) or ())
    architecture_requirements = [
        row
        for row in (prompt_state.get("architecture") or {}).get("requirements") or []
        if isinstance(row, dict)
    ]
    if requirement_ids:
        requirements = {str(row.get("id")): row for row in architecture_requirements}
        roles = {str((requirements.get(rid) or {}).get("role") or "") for rid in requirement_ids}
    else:
        # A sheet-scoped unit carries no requirement ids: its sheet's requirements decide.
        sheet = str(getattr(unit, "sheet", "") or "")
        roles = {
            str(row.get("role") or "")
            for row in architecture_requirements
            if str(row.get("sheet") or "") == sheet
        }
    if roles != {"connector"}:
        return groups, 0
    # One group per connector *requirement*: a unit carrying two connector requirements (two
    # JST-XH headers on one sheet) needs both kept. The cap counts requirements, not parts, so the
    # actuator case stays right (one requirement that emitted two identical parts keeps one) while
    # a two-header sheet keeps its second header. Live seed-43 run (2026-09-25): the second
    # JST-XH group was dropped here, the count gate then refused the sheet as "requires 2 real
    # jst-xh-connector, found 1", and the parts stage spent six repairs on a board that was
    # already correct before failing.
    if requirement_ids:
        allowed = max(len(requirement_ids), 1)
    else:
        sheet = str(getattr(unit, "sheet", "") or "")
        allowed = max(
            sum(
                1
                for row in architecture_requirements
                if str(row.get("sheet") or "") == sheet
                and str(row.get("role") or "") == "connector"
            ),
            1,
        )
    kept: list[BomComponentGroup] = []
    seen: set[tuple[str, str]] = set()
    connectors_kept = 0
    for group in groups:
        connector_like = group.reference_prefix == "J"
        key = (str(group.symbol), str(group.footprint))
        if connector_like and key in seen and connectors_kept >= allowed:
            continue
        seen.add(key)
        if connector_like:
            connectors_kept += 1
        kept.append(group)
    return kept, len(groups) - len(kept)


def _adopt_reviewed_library_pair(group: BomComponentGroup) -> BomComponentGroup:
    """Use the reviewed record's own symbol/footprint for a group that names its part.

    The contract requires the curated pair verbatim, and the realization gate compares exactly
    that pair, so a group carrying the right MPN on a stock symbol or footprint counts as *no*
    implementation. Live walkthrough (2026-09-25): the parts unit emitted
    ``status_led=Device:LED mpn=LTST-C190KGKT`` with a pair the record does not publish, the
    gate reported "requires 1 real led, found 0" for seven repair rounds, and the reconciler
    could only recommend the binding it was not allowed to make. The MPN is the design's own
    source of truth for the part, so the pair comes from that record.
    """
    from kicraft.design.part_identity import reviewed_identity_for_order_code, reviewed_part

    if not group.mpn:
        return group
    record = reviewed_part(reviewed_identity_for_order_code(str(group.mpn)))
    if record is None or not record.is_portable_candidate:
        return group
    if (group.symbol, group.footprint) == (record.symbol, record.footprint):
        return group
    return group.model_copy(update={"symbol": record.symbol, "footprint": record.footprint})


def _group_has_physical_feature(group: BomComponentGroup, feature: str) -> bool:
    """Whether one BOM group implements a demanded physical class.

    A reviewed identity's own evidence is authoritative, even for a requested
    class without reviewed coverage: whether the record's reviewed family IS the
    class or a reviewed feature the class resolves to is one the record carries
    is the same question the §9.42 commit gate and the architecture family audit
    ask (:func:`reviewed_record_realizes_class`), so a demand can never be
    realized in one gate and unknown in the other. Only an unidentified part may
    use the existing real-part fallback; known hardware must not become an
    unrelated component merely because its MPN and library assets resolve.
    """
    from kicraft.design.part_identity import (
        has_reviewed_coverage,
        resolved_part_evidence,
        reviewed_record_realizes_class,
    )

    reviewed = _reviewed_record_for_group(group)
    if reviewed is not None:
        return reviewed_record_realizes_class(reviewed, feature)
    return not has_reviewed_coverage(feature) and resolved_part_evidence(
        mpn=group.mpn, symbol=group.symbol, footprint=group.footprint
    )


def _reviewed_record_for_group(group: BomComponentGroup):
    """The reviewed record a BOM group resolves to, or None when it is unidentified.

    One resolution shared by the physical-feature question and the realization-unit count, so
    a group can never implement a class in one and publish a different contact count in the
    other.
    """
    from kicraft.design.part_identity import physical_inventory_record

    reviewed = physical_inventory_record(
        mpn=group.mpn,
        symbol=group.symbol,
        footprint=group.footprint,
    )
    return reviewed if reviewed is not None else _bundled_reviewed_record(group)


def _group_realization_units(group: BomComponentGroup, feature: str) -> int:
    """How many units of ``feature`` this group realizes, in the class's own count unit.

    A multi-position terminal block realizes one unit per reviewed contact (a 9-position block
    is nine screw terminals), so a demand of N terminals is met by the block's positions and
    never by counting one part as N parts or N parts as one. Every other class realizes one
    unit per part. A group that does not implement the class realizes none.
    """
    from kicraft.design.part_identity import class_counts_contacts, reviewed_realization_units

    if not _group_has_physical_feature(group, feature):
        return 0
    if not class_counts_contacts(feature):
        return group.quantity
    return group.quantity * reviewed_realization_units(_reviewed_record_for_group(group), feature)


def _group_implements_controller(group: BomComponentGroup, requirement: dict) -> bool:
    if (
        group.reference_prefix != "U"
        or group.symbol.startswith(("Device:", "Connector", "Switch:", "Jumper:", "TestPoint:"))
        or group.footprint.startswith(
            (
                "Connector",
                "TerminalBlock",
                "Resistor_",
                "Capacitor_",
                "Button_Switch_",
                "TestPoint:",
            )
        )
    ):
        return False
    if _identity_token(requirement.get("family")) == "pdtriggercontroller":
        requirement = {**requirement, "family": "usb-pd-trigger"}
    # A label or substitution rationale is not evidence of controller identity.
    if _group_matches_requirement_identity(group.model_copy(update={"id": ""}), requirement):
        return True
    if requirement.get("exact_part"):
        return False
    from kicraft.design.part_identity import reviewed_part

    reviewed = reviewed_part(group.mpn or group.value)
    return bool(
        reviewed is not None
        and reviewed.family == str(requirement.get("family") or "").casefold()
        and reviewed.symbol == group.symbol
        and reviewed.footprint == group.footprint
        and (reviewed.power_transfer or reviewed.current_feedback)
    )


def _standard_connector_sheet_candidate(
    unit: StageWorkUnit,
    prompt_state: dict,
) -> dict | None:
    """Lower mechanically standard connector-only sheets without an LLM."""
    sheets = (prompt_state.get("architecture") or {}).get("sheets") or []
    target = next(
        (
            sheet
            for sheet in sheets
            if isinstance(sheet, dict) and str(sheet.get("name")) == unit.sheet
        ),
        None,
    )
    function = str((target or {}).get("function") or "")
    identity = function.lower()
    requirements = [
        row
        for row in (prompt_state.get("architecture") or {}).get("requirements") or []
        if isinstance(row, dict) and str(row.get("sheet")) == unit.sheet
    ]
    if any(
        _requirement_needs_controller(row)
        or _required_physical_feature(row) not in {None, "header"}
        for row in requirements
    ) or re.search(r"\bmcu\b|\bmicrocontroller\b", identity):
        # An ancillary connector, regulator, or passive bank cannot implement
        # a typed controller, button, selector, or battery-holder requirement.
        return None
    if re.search(r"\bdb[\s-]?9\b|\bd[\s-]?sub\b.*\b9\b", identity):
        return {
            "groups": [
                {
                    "id": "db9",
                    "reference_prefix": "J",
                    "quantity": 1,
                    "value": "DB9",
                    "symbol": "Connector_Generic:Conn_01x09",
                    "footprint": "Connector_Dsub:DSUB-9_Pins_EdgeMount_P2.77mm",
                    "sheet": unit.sheet,
                }
            ],
            "arrays": [],
            "assumptions": ["Used a stock KiCad 9-pin D-sub connector (defaulted)"],
            "substitutions": [],
        }
    if ("pd" in identity or "power delivery" in identity) and "trigger" in identity:
        # The verified CH224K recipe owns only a fixed 9 V PDO. A selectable
        # trigger needs its switch truth table modeled explicitly by this unit.
        return None
    if _sheet_owns_usb_c_connector(target or {}):
        from kicraft.design.recipes import get_recipe

        recipe_name = (
            "usb-c-usb2-device@2"
            if any(token in identity for token in ("data", "usb2", "usb 2", "esd"))
            else "usb-c-5v-sink@2"
        )
        definition = get_recipe(recipe_name)
        return {
            "groups": [
                {
                    "id": group.role,
                    "reference_prefix": group.reference_prefix,
                    "quantity": group.quantity,
                    "value": group.value,
                    "symbol": group.symbol,
                    "footprint": group.footprint,
                    "sheet": unit.sheet,
                    **({"mpn": group.mpn} if group.mpn else {}),
                }
                for group in definition.parts
            ],
            "arrays": [],
            "assumptions": [
                f"Used deterministic {definition.recipe} parts for the standard USB-C interface"
            ],
            "substitutions": [],
        }

    has_usb_a = bool(re.search(r"\busb(?:\s*|-)?a\b", identity))
    if "bnc" in identity and not any(token in identity for token in ("filter", "low-pass")):
        return {
            "groups": [
                {
                    "id": "bnc",
                    "reference_prefix": "J",
                    "quantity": 1,
                    "value": "BNC",
                    "symbol": "bnc-pcb-jack:KH-BNC50-3511",
                    "footprint": "bnc-pcb-jack:ANT-TH_KH-BNC50-3511",
                    "sheet": unit.sheet,
                    "mpn": "KH-BNC50-3511",
                }
            ],
            "arrays": [],
            "assumptions": ["Selected the curated 50 ohm PCB BNC jack (defaulted)"],
            "substitutions": [],
        }

    if has_usb_a:
        groups = [
            {
                "id": "usb_a_receptacle",
                "reference_prefix": "J",
                "quantity": 1,
                "value": "USB-A receptacle",
                "symbol": "Connector_Generic:Conn_01x04",
                "footprint": "Connector_USB:USB_A_Molex_67643_Horizontal",
                "sheet": unit.sheet,
            }
        ]
        if "current" in identity and ("limit" in identity or "switch" in identity):
            groups.extend(
                [
                    {
                        "id": "current_limit_switch",
                        "reference_prefix": "U",
                        "quantity": 1,
                        "value": "TPS2041B",
                        "symbol": "Power_Management:TPS2041B",
                        "footprint": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
                        "sheet": unit.sheet,
                    },
                    {
                        "id": "port_decoupling",
                        "reference_prefix": "C",
                        "quantity": 2,
                        "value": "1uF",
                        "symbol": "Device:C",
                        "footprint": "Capacitor_SMD:C_0603_1608Metric",
                        "sheet": unit.sheet,
                    },
                ]
            )
        if "led" in identity or "status" in identity:
            groups.extend(
                [
                    {
                        "id": "status_led",
                        "reference_prefix": "D",
                        "quantity": 1,
                        "value": "Green",
                        "symbol": "Device:LED",
                        "footprint": "LED_SMD:LED_0603_1608Metric",
                        "sheet": unit.sheet,
                    },
                    {
                        "id": "status_led_resistor",
                        "reference_prefix": "R",
                        "quantity": 1,
                        "value": "1k",
                        "symbol": "Device:R",
                        "footprint": "Resistor_SMD:R_0603_1608Metric",
                        "sheet": unit.sheet,
                    },
                ]
            )
        return {
            "groups": groups,
            "arrays": [],
            "assumptions": ["Used a stock USB-A receptacle and bounded port-power circuit"],
            "substitutions": [],
        }

    architecture_requirements = [
        row
        for row in (prompt_state.get("architecture") or {}).get("requirements") or []
        if isinstance(row, dict) and str(row.get("id")) in set(unit.requirement_ids)
    ]
    if "current" in identity and ("limit" in identity or "switch" in identity):
        return {
            "groups": [
                {
                    "id": "current_limit_switch",
                    "reference_prefix": "U",
                    "quantity": 1,
                    "value": "TPS2041B",
                    "symbol": "Power_Management:TPS2041B",
                    "footprint": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
                    "sheet": unit.sheet,
                },
                {
                    "id": "switch_decoupling",
                    "reference_prefix": "C",
                    "quantity": 2,
                    "value": "1uF",
                    "symbol": "Device:C",
                    "footprint": "Capacitor_SMD:C_0603_1608Metric",
                    "sheet": unit.sheet,
                },
            ],
            "arrays": [],
            "assumptions": ["Used a stock current-limited USB power switch (defaulted)"],
            "substitutions": [],
        }
    if "led" in identity:
        quantity = 3 if "leds" in identity else 1
        return {
            "groups": [
                {
                    "id": "status_led",
                    "reference_prefix": "D",
                    "quantity": quantity,
                    "value": "Green",
                    "symbol": "Device:LED",
                    "footprint": "LED_SMD:LED_0603_1608Metric",
                    "sheet": unit.sheet,
                },
                {
                    "id": "status_led_resistor",
                    "reference_prefix": "R",
                    "quantity": quantity,
                    "value": "1k",
                    "symbol": "Device:R",
                    "footprint": "Resistor_SMD:R_0603_1608Metric",
                    "sheet": unit.sheet,
                },
            ],
            "arrays": [],
            "assumptions": ["Used one current-limiting resistor per status LED (defaulted)"],
            "substitutions": [],
        }
    if (
        ("two-pin" in identity or "2-pin" in identity)
        and "power" in identity
        and "input" in identity
    ):
        return {
            "groups": [
                {
                    "id": "power_input",
                    "reference_prefix": "J",
                    "quantity": 1,
                    "value": "Power input",
                    "symbol": "Connector_Generic:Conn_01x02",
                    "footprint": (
                        "TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-2_1x02_P5.00mm_Horizontal"
                    ),
                    "sheet": unit.sheet,
                }
            ],
            "arrays": [],
            "assumptions": ["Used a stock two-pin power terminal (defaulted)"],
            "substitutions": [],
        }
    requirement_families = {_identity_token(row.get("family")) for row in architecture_requirements}
    if "qspiflash" in requirement_families or "qspi" in identity and "flash" in identity:
        return {
            "groups": [
                {
                    "id": "qspi_flash",
                    "reference_prefix": "U",
                    "quantity": 1,
                    "value": "W25Q16JVSS",
                    "symbol": "Memory_Flash:W25Q16JVSS",
                    "footprint": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
                    "sheet": unit.sheet,
                }
            ],
            "arrays": [],
            "assumptions": ["Selected a stock 16-Mbit QSPI NOR flash (defaulted)"],
            "substitutions": [],
        }
    if "ldo" in requirement_families or "ldo" in identity:
        return {
            "groups": [
                {
                    "id": "ldo_3v3",
                    "reference_prefix": "U",
                    "quantity": 1,
                    "value": "AP1117-33",
                    "symbol": "Regulator_Linear:AP1117-33",
                    "footprint": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
                    "sheet": unit.sheet,
                },
                {
                    "id": "ldo_caps",
                    "reference_prefix": "C",
                    "quantity": 2,
                    "value": "10uF",
                    "symbol": "Device:C",
                    "footprint": "Capacitor_SMD:C_0805_2012Metric",
                    "sheet": unit.sheet,
                },
            ],
            "arrays": [],
            "assumptions": ["Selected a stock fixed 3.3 V LDO implementation (defaulted)"],
            "substitutions": [],
        }
    gpio_requirement = next(
        (
            row
            for row in architecture_requirements
            if _identity_token(row.get("family")) == "gpioheader"
        ),
        None,
    )
    if gpio_requirement is not None:
        count = int((gpio_requirement.get("parameters") or {}).get("pins") or 0)
        if count == 0:
            dimension = re.search(r"(?<![0-9])(\d{1,2})\s*[x×]\s*(\d{1,2})(?![0-9])", identity)
            if dimension is not None:
                count = int(dimension.group(1)) * int(dimension.group(2))
        if 2 <= count <= 50 and count % 2 == 0:
            rows = count // 2
            return {
                "groups": [
                    {
                        "id": "gpio_header",
                        "reference_prefix": "J",
                        "quantity": 1,
                        "value": f"GPIO 2x{rows}",
                        "symbol": f"Connector_Generic:Conn_02x{rows:02d}_Odd_Even",
                        "footprint": (
                            f"Connector_PinHeader_2.54mm:PinHeader_2x{rows:02d}_P2.54mm_Vertical"
                        ),
                        "sheet": unit.sheet,
                    }
                ],
                "arrays": [],
                "assumptions": ["Used a stock two-row GPIO breakout connector (defaulted)"],
                "substitutions": [],
            }

    count_match = re.search(r"(?<![0-9])(\d{1,2})\s*(?:-|_|\s)?(?:pin|signals?)", identity)
    if count_match is None:
        count = sum(
            1
            for net in (prompt_state.get("architecture") or {}).get("inter_sheet_nets") or []
            if isinstance(net, dict)
            and any(
                isinstance(endpoint, dict) and endpoint.get("sheet") == unit.sheet
                for endpoint in net.get("endpoints") or []
            )
        )
    else:
        count = int(count_match.group(1))
    if not 1 <= count <= 53:
        return None
    has_fpc = "fpc" in identity or "ffc" in identity
    has_header = "header" in identity or "0.1-inch" in identity or "2.54mm" in identity
    groups: list[dict] = []
    if (
        has_fpc
        and count in _HIROSE_FH12_05_PIN_COUNTS
        and ("0.5" in identity or "0.50" in identity)
    ):
        groups.append(
            {
                "id": "fpc",
                "reference_prefix": "J",
                "quantity": 1,
                "value": f"FPC_{count:02d}_0.5mm",
                "symbol": f"Connector_Generic:Conn_01x{count:02d}",
                "footprint": (
                    "Connector_FFC-FPC:"
                    f"Hirose_FH12-{count}S-0.5SH_1x{count:02d}-1MP_P0.50mm_Horizontal"
                ),
                "sheet": unit.sheet,
            }
        )
    if has_header and count <= 50:
        groups.append(
            {
                "id": "header",
                "reference_prefix": "J",
                "quantity": 1,
                "value": f"Header_1x{count:02d}_2.54mm",
                "symbol": f"Connector_Generic:Conn_01x{count:02d}",
                "footprint": (
                    f"Connector_PinHeader_2.54mm:PinHeader_1x{count:02d}_P2.54mm_Vertical"
                ),
                "sheet": unit.sheet,
            }
        )
    if not groups:
        return None
    return {
        "groups": groups,
        "arrays": [],
        "assumptions": ["Used stock KiCad footprints for standard connectors (defaulted)"],
        "substitutions": [],
    }


def deterministic_bom_candidate(
    unit: StageWorkUnit,
    prompt_state: dict,
) -> dict | None:
    """Return deterministic BOM groups from a typed lowerer or standard sheet."""
    from kicraft.design.lowering import lower_requirement

    requirement = _unit_requirement(unit, prompt_state)
    if requirement is not None:
        try:
            artifact = lower_requirement(requirement)
        except (TypeError, ValueError) as exc:
            raise WorkUnitValidationError(
                unit.unit_id,
                {"deterministic-lowering": [f"{requirement.id}: {exc}"]},
            ) from exc
        if artifact is not None:
            return {
                "groups": [
                    {
                        "id": group.role,
                        "reference_prefix": group.reference_prefix,
                        "quantity": group.quantity,
                        "value": group.value,
                        "symbol": group.symbol,
                        "footprint": group.footprint,
                        "sheet": requirement.sheet,
                        **({"assembly": False} if not group.assembly else {}),
                        **({"mpn": group.mpn} if group.mpn else {}),
                        **({"datasheet": group.datasheet} if group.datasheet else {}),
                        **({"sourcing_note": group.sourcing_note} if group.sourcing_note else {}),
                        **({"accessories": [item.model_dump() for item in group.accessories]}
                           if group.accessories else {}),
                    }
                    for group in artifact.groups
                ],
                # A declared pattern is part of the deliverable (the pad field's
                # 2.54 mm grid), so it rides with the groups the lowerer owns.
                "arrays": [
                    {
                        "group_id": group.role,
                        **group.array.model_dump(exclude_none=True),
                    }
                    for group in artifact.groups
                    if group.array is not None
                ],
                "assumptions": list(artifact.assumptions),
                "substitutions": [],
                "_lowerer_id": artifact.lowerer_id,
                "_lowering_requirement_id": artifact.requirement_id,
                "_lowering_roles": {
                    group.role: {"lowering_role": group.role} for group in artifact.groups
                },
                "_calculations": [
                    calculation.model_dump(mode="json") for calculation in artifact.calculations
                ],
            }
        return None
    if unit.requirement_ids:
        # A prose-based sheet fallback cannot prove a typed contract, whether
        # its family is unknown or a registered lowerer declined its constraints.
        return None
    return _standard_connector_sheet_candidate(unit, prompt_state)


def _identity_token(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


@lru_cache(maxsize=1)
def _curated_part_indexes() -> tuple[dict[str, object], dict[str, object]]:
    from kicraft.parts_library import load_all_with_overrides

    active, _shadowed, _broken = load_all_with_overrides(project_root=None)
    by_name = {part.manifest.name: part for part in active}
    by_mpn: dict[str, object] = {}
    for part in active:
        mpn = part.manifest.mpn
        if mpn and mpn.strip().lower() not in _ABSENT_METADATA_SENTINELS:
            by_mpn.setdefault(_identity_token(mpn), part)
    return by_name, by_mpn


def _normalize_curated_group_identities(
    groups: list[BomComponentGroup],
) -> list[BomComponentGroup]:
    """Use reviewed physical pairs first, then curated defaults for other identities."""
    by_name, by_mpn = _curated_part_indexes()
    normalized: list[BomComponentGroup] = []
    for group in groups:
        original_symbol = group.symbol
        group = group.model_copy(update={"symbol": canonical_symbol_id(original_symbol)})
        selected_identities = {
            _identity_token(value)
            for value in ((group.mpn,) if group.mpn else (group.value,))
            if value
        }
        library = group.symbol.partition(":")[0]
        loaded = by_name.get(library)
        if loaded is not None and group.mpn:
            curated_mpn = _identity_token(getattr(loaded.manifest, "mpn", "") or "")
            if curated_mpn and _identity_token(group.mpn) != curated_mpn:
                # A library-name collision is not permission to replace an
                # explicitly selected device with a different part.
                loaded = None
        if loaded is None:
            loaded = next(
                (by_mpn[identity] for identity in selected_identities if identity in by_mpn),
                None,
            )
        if loaded is None and not group.mpn:
            loaded = next(
                (
                    part
                    for identity in selected_identities
                    for mpn, part in by_mpn.items()
                    if mpn and mpn in identity
                ),
                None,
            )
        if (
            loaded is None
            and not group.mpn
            and original_symbol.lower().startswith("potentiometer:")
        ):
            loaded = by_name.get("trim-pot-3296w-10k")
        identity_text = " ".join(
            str(value or "") for value in (group.id, group.value, group.symbol, group.footprint)
        ).lower()
        if loaded is None and not group.mpn and "bnc" in identity_text:
            loaded = by_name.get("bnc-pcb-jack")
        if loaded is None and not group.mpn and group.reference_prefix in {"J", "P"}:
            # Models often invent a library namespace for mechanically standard
            # connectors instead of using KiCad's stock generic symbol plus a
            # concrete stock footprint. Canonicalize only obvious invented
            # identities; preserve already-valid Connector_* selections.
            stock_connector_library = library.startswith("Connector")
            if not stock_connector_library and ("fpc" in identity_text or "ffc" in identity_text):
                pin_match = re.search(r"(?<![0-9])(\d{1,2})(?:pin|p)(?![0-9])", identity_text)
                if (
                    pin_match
                    and int(pin_match.group(1)) == 24
                    and ("0.5" in identity_text or "05mm" in _identity_token(identity_text))
                ):
                    group = group.model_copy(
                        update={
                            "symbol": "Connector_Generic:Conn_01x24",
                            "footprint": (
                                "Connector_FFC-FPC:"
                                "Hirose_FH12-24S-0.5SH_1x24-1MP_P0.50mm_Horizontal"
                            ),
                        }
                    )
                    normalized.append(group)
                    continue
            if not stock_connector_library and "header" in identity_text:
                pin_match = re.search(r"1x(\d{1,2})(?![0-9])", identity_text)
                if (
                    pin_match
                    and 1 <= int(pin_match.group(1)) <= 50
                    and ("2.54" in identity_text or "254mm" in _identity_token(identity_text))
                ):
                    pin_count = int(pin_match.group(1))
                    group = group.model_copy(
                        update={
                            "symbol": f"Connector_Generic:Conn_01x{pin_count:02d}",
                            "footprint": (
                                "Connector_PinHeader_2.54mm:"
                                f"PinHeader_1x{pin_count:02d}_P2.54mm_Vertical"
                            ),
                        }
                    )
                    normalized.append(group)
                    continue
        manifest = getattr(loaded, "manifest", None)
        if manifest is None:
            normalized.append(group)
            continue
        update = {
            "symbol": f"{manifest.name}:{manifest.symbol_name}",
            "footprint": f"{manifest.name}:{manifest.footprint_name}",
            # Preserve an already selected exact order-code spelling: lowerer
            # provenance is reconstructed from that same reviewed identity.
            "mpn": (group.mpn if group.mpn and _identity_token(group.mpn)
                    == _identity_token(manifest.mpn or "") else manifest.mpn),
        }
        lcsc = (manifest.sourcing or {}).get("lcsc")
        if lcsc:
            update["sourcing_note"] = f"LCSC {lcsc}"
        normalized.append(
            _adopt_reviewed_library_pair(
                group.model_copy(update=_normalize_bom_optional_metadata(update))
            )
        )
    return normalized


_ABSENT_METADATA_SENTINELS = {"", "n/a", "na", "none", "null", "unknown"}


def _normalize_bom_optional_metadata(raw_group: object) -> object:
    if not isinstance(raw_group, dict):
        return raw_group
    group = dict(raw_group)
    for field in ("mpn", "datasheet", "sourcing_note"):
        value = group.get(field)
        if isinstance(value, str) and value.strip().lower() in _ABSENT_METADATA_SENTINELS:
            group[field] = None
            continue
        if field == "mpn" and isinstance(value, str):
            # `mpn` is the manufacturer part number, or null. Models frequently
            # put a value description here ("47uH power inductor"), which the
            # §9.26 sourcing gate then rejects as a non-orderable MPN and turns
            # into a hard unit failure. A real order code may equal the value
            # (for example, a connector's printed MPN), so equality is not
            # descriptive evidence. Some exact catalog codes include spaces.
            if re.search(r"\s", value.strip()):
                from kicraft.design.part_identity import reviewed_part

                record = reviewed_part(value)
                group[field] = value.strip() if record and record.lcsc else None
    return group


def _bom_unit_identity_defects(
    groups: list[BomComponentGroup],
    project_root: Path,
) -> dict[str, list[str]]:
    """Run the aggregate BOM identity seams against one owning unit."""
    from kicraft.design.cli_app import (
        _symbol_footprint_pin_mismatches,
        _unresolved_footprints,
        _unresolved_symbols,
    )
    from kicraft.design.models import BOM, BomPart

    defects: dict[str, list[str]] = {
        "unresolved-footprint": [],
        "unresolved-symbol": [],
        "symbol-footprint-pad-mismatch": [],
    }

    def append_defect(
        key: str,
        group: BomComponentGroup,
        field: str,
        rejected_identifier: str,
        detail: str,
    ) -> None:
        if len(defects[key]) >= 8:
            return
        message, _, options = detail.partition(" -- real options: ")
        defects[key].append(
            json.dumps(
                {
                    "group_id": group.id,
                    "field": field,
                    "rejected_identifier": rejected_identifier,
                    "candidates": [value.strip() for value in options.split(",") if value.strip()][
                        :6
                    ],
                    "detail": message[:400],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    for group in groups:
        shared = group.model_dump(
            exclude={"id", "reference_prefix", "quantity"},
            exclude_none=True,
        )
        part = BomPart.model_validate({"ref": f"{group.reference_prefix}1", **shared})
        bom = BOM(parts=[part])
        for detail in _unresolved_footprints(bom, project_root):
            append_defect(
                "unresolved-footprint",
                group,
                "footprint",
                group.footprint,
                detail,
            )
        for detail in _unresolved_symbols(bom, project_root):
            append_defect(
                "unresolved-symbol",
                group,
                "symbol",
                group.symbol,
                detail,
            )
        for detail in _symbol_footprint_pin_mismatches(bom, project_root):
            append_defect(
                "symbol-footprint-pad-mismatch",
                group,
                "symbol_footprint_pair",
                f"{group.symbol}|{group.footprint}",
                detail,
            )
    return defects


def _validate_bom_unit_sourcing(
    groups: list[BomComponentGroup],
    project_root: Path,
    manifest_lookup: PartManifestLookup,
) -> tuple[list[BomComponentGroup], list[str]]:
    """Run §9.26 once per group and retain deterministic catalog pins."""
    from kicraft.design.cli_app import jlcparts, lcsc_retail
    from kicraft.design.models import BOM, BomPart
    from kicraft.design.sourcing_policy import verify_bom_sourcing
    from kicraft.parts_library.inventory import InventoryContext

    if not groups:
        return groups, []
    validated: list[BomComponentGroup] = []
    defects: list[str] = []
    with InventoryContext(catalog=jlcparts, storefront=lcsc_retail).session() as inventory:
        for group in groups:
            shared = group.model_dump(
                exclude={"id", "reference_prefix", "quantity"},
                exclude_none=True,
            )
            part = BomPart.model_validate({"ref": f"{group.reference_prefix}1", **shared})
            alternate_ids: dict[str, list[str]] = {}
            assessment = verify_bom_sourcing(
                BOM(parts=[part]), None, project_root, manifest_lookup=manifest_lookup,
                alternate_ids=alternate_ids, inventory=inventory,
            )
            if assessment.errors:
                for detail in assessment.errors[:8]:
                    defects.append(
                        json.dumps(
                            {
                                "group_id": group.id,
                                "field": "sourcing",
                                "rejected_identifier": group.mpn or group.value,
                                "candidates": alternate_ids.get(part.ref, []),
                                "detail": str(detail)[:600],
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    )
                continue
            (sourced,) = assessment.bom.parts
            validated.append(
                group.model_copy(update={"sourcing_note": sourced.sourcing_note or group.sourcing_note})
            )
    return (groups if defects else validated), defects


def _compiler_lowerer_matches(group: BomComponentGroup, requirements) -> list[tuple[dict, object]]:
    """Return compiler-produced lowerer artifacts exactly matching ``group``.

    The candidate has no authority to name provenance.  Equality against an
    artifact independently regenerated from the committed requirement is the
    only bridge from a model group to lowerer ownership.
    """
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement

    matches: list[tuple[dict, object]] = []
    for requirement in requirements:
        try:
            artifact = lower_requirement(CircuitRequirement.model_validate(requirement))
        except (TypeError, ValueError):
            continue
        if artifact is None:
            continue
        if any(
            candidate.reference_prefix == group.reference_prefix
            and candidate.quantity == group.quantity
            and candidate.value == group.value
            and candidate.symbol == group.symbol
            and candidate.footprint == group.footprint
            and candidate.mpn == group.mpn
            and candidate.accessories == group.accessories
            and str(requirement.get("sheet")) == group.sheet
            for candidate in artifact.groups
        ):
            matches.append((requirement, artifact))
    return matches


def _requirement_reviewed_records(requirement: dict) -> list:
    """The reviewed record(s) a requirement's own naming resolves to.

    ``exact_part`` may be the brief's unqualified device or family (``MAX31855``,
    ``STM32F103``), and the library carries only its reviewed order codes; both name the
    same hardware, so every accepted concrete identity is resolved to its record.
    """
    from kicraft.design.part_identity import accepted_part_identities, reviewed_part

    exact_part = str(requirement.get("exact_part") or "").strip()
    if not exact_part:
        return []
    record = reviewed_part(exact_part)
    if record is not None:
        return [record]
    return [
        member
        for member in (reviewed_part(identity) for identity in accepted_part_identities(exact_part))
        if member is not None
    ]


def _requirement_can_realize_class(requirement: dict, feature: str) -> bool:
    """Whether a requirement's own reviewed evidence can implement a physical class.

    The same capability question the architecture family audit asks: the requirement's
    family IS the class, a reviewed carrier of the class shares its family, or its pinned
    exact part resolves to a record that realizes the class. A requirement that answers
    False cannot grow that hardware however long its unit is repaired.
    """
    from kicraft.design.part_identity import (
        reviewed_parts_for_feature,
        reviewed_record_realizes_class,
    )

    family = str(requirement.get("family") or "").strip().casefold()
    key = str(feature or "").strip().casefold()
    if family and family == key:
        return True
    if family and any(part.family == family for part in reviewed_parts_for_feature(feature)):
        return True
    return any(
        reviewed_record_realizes_class(record, feature)
        for record in _requirement_reviewed_records(requirement)
    )


def _requirements_claiming_class(feature: str, compiler_requirements) -> set[str]:
    """The committed requirement ids that carry a physical obligation of one class."""
    return {
        str(row.get("id"))
        for row in compiler_requirements or ()
        if isinstance(row, dict)
        and any(
            isinstance(obligation, dict)
            and obligation.get("kind") == "physical"
            and str(obligation.get("component_class") or "") == feature
            for obligation in row.get("obligations") or []
        )
    }


def _class_is_owned_by_a_capable_sibling(requirement: dict, feature: str, compiler_requirements) -> bool:
    """Whether another requirement both claims ``feature`` and can realize it.

    The class then has a real owner, and this requirement's claim is the ownership
    defect: charging it here asks a unit to invent hardware its own family cannot build.
    The capable requirement's unit gate still enforces the demand, so nothing is waived
    design-wide -- live relay-quad (2026-09-29): the ULN2003 ``driver`` requirement carried
    the intent's mis-named ``relay`` obligation, and its unit exhausted its repair rounds
    asking for a part the board already builds on the four relay sheets.
    """
    requirement_id = str(requirement.get("id"))
    sibling_ids = _requirements_claiming_class(feature, compiler_requirements) - {requirement_id}
    return any(
        str(row.get("id")) in sibling_ids and _requirement_can_realize_class(row, feature)
        for row in compiler_requirements or ()
        if isinstance(row, dict)
    )


def _requirement_obligation_defects(
    requirements,
    groups: list[BomComponentGroup],
    *,
    trusted_lowerer_id: str | None = None,
    trusted_requirement_id: str | None = None,
    trusted_topology_proven: bool = False,
    compiler_requirements=(),
    decider=None,
    reconciliation_confidence: float = 0.7,
) -> dict:
    """Check physical obligations and claimed pins against implementing hardware.

    A lowerer witness applies only to the exact requirement it compiled, a
    registered physical class, and groups equal to the compiler's independently
    regenerated artifact. Model payload provenance is never supplied here; a
    lone transistor, a missing bias resistor, or a relabelled group cannot
    borrow topology evidence.
    """
    from kicraft.design.lowering import registered_lowerers
    from kicraft.design.synthesis.symbol_pinout import lookup_pins, normalize_pin_name
    from kicraft.design.part_identity import (
        class_counts_contacts,
        lowerer_witnesses_physical_class,
        quantity_subject_binds,
    )

    def lowerer_topology_required(requirement: dict, feature: str) -> bool:
        """Whether a registered lowerer is the only proof for this physical class."""
        family = str(requirement.get("family") or "")
        return any(
            family in lowerer.families
            and lowerer_witnesses_physical_class(lowerer.lowerer_id, feature)
            for lowerer in registered_lowerers()
        )

    def lowerer_witnesses(requirement: dict, obligation: dict) -> bool:
        return (
            trusted_topology_proven
            and trusted_lowerer_id is not None
            and trusted_requirement_id == str(requirement.get("id"))
            and lowerer_witnesses_physical_class(
                trusted_lowerer_id, str(obligation.get("component_class") or "")
            )
        )

    defects = {"physical-obligation-unfulfilled": [], "declared-interface-unrealized": []}
    # Classes the unit left unfulfilled and contacts it claimed under a name the symbol does not
    # publish: both are naming questions with a closed answer set (the emitted groups; the symbol's
    # own pins), so they are reconciled in one batch before the defects are returned.
    unfilled_classes: list[str] = []
    pending_claims: list[dict] = []
    consumed: dict[str, int] = {}
    # Classes whose design-wide count has already been compared (see below).
    counted: set[str] = set()
    for requirement in requirements:
        obligations = requirement.get("obligations") or []
        checked_features: set[str] = set()
        for obligation in obligations:
            if obligation.get("kind") != "physical":
                continue
            feature = obligation["component_class"]
            if feature in checked_features:
                continue
            checked_features.add(feature)
            minimum = max(
                (
                    row["minimum"]
                    for row in obligations
                    if row.get("kind") == "quantity"
                    and quantity_subject_binds(str(row.get("subject") or ""), feature)
                ),
                default=1,
            )
            topology_required = lowerer_topology_required(requirement, feature)
            total = sum(_group_realization_units(group, feature) for group in groups)
            outstanding = max(total - consumed.get(feature, 0), 0)
            witnessed = lowerer_witnesses(requirement, obligation)
            # A count the brief states once ("four 3.5 mm jacks") is one demand on the whole
            # *design*, and the architecture contract lets every requirement implementing the
            # class carry the same committed row: when requirements this unit does NOT own also
            # claim the class, each unit only owes its own instance, and the board-wide total is
            # compared where the whole BOM exists (§9.42 aggregate realization). Charging the
            # design total to one per-instance unit is unsatisfiable by construction -- the live
            # audio-jack unit `jack1` (2026-09-29) was refused "requires 4 real
            # audio-jack-3-5mm, found 1" although the brief's other three jack units each emit
            # their own jack. A class every claiming requirement of which is in this unit is the
            # unit's own demand, and its total is still compared below.
            claiming_ids = _requirements_claiming_class(feature, compiler_requirements)
            design_wide = minimum > 1 and bool(
                claiming_ids - {str(row.get("id")) for row in requirements}
            )
            if minimum > 1 and not design_wide and feature not in counted:
                # A count the brief states once ("two JST-XH connectors") is one demand on the
                # whole unit, and every requirement implementing the class may carry the same
                # committed row: compare it once against the groups the unit emitted, then each
                # requirement still needs a part of its own. Charging the count against every
                # requirement in turn made the later ones unsatisfiable -- the live seed-43 parts
                # stage was refused six times over a two-connector sheet, "requires 2 real
                # jst-xh-connector, found -1" among the readings, including for both correct
                # shapes (two single connectors, one group of two).
                counted.add(feature)
                needed, available = minimum, total
            else:
                needed, available = 1, outstanding
            if topology_required:
                # A lowerer topology represents one physical implementation, never a bag of
                # individually substitutable components. Its evidence is valid only for the
                # complete independently regenerated artifact that this requirement owns.
                available = int(witnessed)
            elif witnessed:
                available = max(available, 1)
            if available < needed:
                if (
                    not topology_required
                    and _class_is_owned_by_a_capable_sibling(
                        requirement, feature, compiler_requirements
                    )
                    and not _requirement_can_realize_class(requirement, feature)
                ):
                    # An ownership defect, not a parts defect: this requirement's own reviewed
                    # evidence cannot build the class, and another requirement both claims it
                    # and can. The capable requirement's own unit gate enforces the demand, so
                    # refusing this unit only burns repair rounds on hardware its family cannot
                    # realize.
                    continue
                # Name the groups the unit emitted, with the identity each one resolved to: the
                # repair (and the next diagnosis) needs to tell "the draft picked an unreviewed
                # part" from "the draft emitted no part at all".
                emitted = [
                    f"{group.id}={group.symbol} mpn={group.mpn or group.value}"
                    for group in groups[:8]
                ]
                if feature not in unfilled_classes:
                    unfilled_classes.append(feature)
                unit = " contact(s)" if class_counts_contacts(feature) else ""
                defects["physical-obligation-unfulfilled"].append(
                    f"{requirement['id']}:{obligation['original_obligation_id']}: "
                    f"requires {needed} real {feature}{unit}, found {available}"
                    + (
                        "; the unit emitted: " + " | ".join(emitted)
                        if emitted
                        else "; the unit emitted no groups"
                    )
                )
            consumed[feature] = consumed.get(feature, 0) + 1
        claim = requirement.get("declared_interface")
        if (
            not claim
            and requirement.get("role") == "connector"
            and (requirement.get("ports") or any(row.get("kind") == "quantitative" for row in obligations))
        ):
            from kicraft.design.lowering import lower_requirement
            from kicraft.design.models import CircuitRequirement

            artifact = lower_requirement(CircuitRequirement.model_validate(requirement))
            if artifact is not None and len(artifact.groups) == 1:
                # The compiler's connector geometry is just as binding as a
                # model-declared interface, including unused physical contacts.
                contacts = {str(pin.pin) for pin in artifact.pins}
                contacts.update(str(pin.pin) for pin in artifact.no_connects)
                claim = {"ports": [
                    {"key": f"pin{pin}", "pin": pin, "function": "connector contact"}
                    for pin in sorted(contacts)
                ]}
        if not claim:
            continue
        owners = [
            group
            for group in groups
            if _group_matches_requirement_identity(group.model_copy(update={"id": ""}), requirement)
        ]
        if not owners and not str(requirement.get("exact_part") or "").strip():
            # A requirement that names a physical *class* rather than a device owns any group
            # whose resolved reviewed record implements that class -- the same evidence the
            # obligation and missing-implementation halves of this check already read, so one
            # question has one answer. Without it the owner resolver compared the family token
            # against the group's MPN/value string and found nothing: held-out r3
            # `stm32-four-adc-usb` (2026-09-30) met `reset`'s `push-button` obligation with the
            # researched YZA-032-5.0W button yet reported "declared interface needs one
            # identified hardware owner", exhausting the unit's repair rounds. A requirement
            # that pins an exact part still resolves by identity only, so a named device is
            # never swapped for a different part of the same class.
            required_feature = _required_physical_feature(requirement)
            if required_feature is not None:
                owners = [
                    group
                    for group in groups
                    if _group_has_physical_feature(group, required_feature)
                ]
        declared_nets = {str(net) for net in (requirement.get("ports") or {}).values() if str(net)}
        for group in groups:
            if group in owners:
                continue
            if any(
                declared_nets and declared_nets <= {str(pin.net) for pin in artifact.pins}
                for _owner_requirement, artifact in _compiler_lowerer_matches(
                    group, compiler_requirements
                )
            ):
                owners.append(group)
        # Validate the pin map against one physical identity, not one grouping:
        # two identical single connectors and one quantity-two group publish
        # the same contacts. Distinct hardware identities remain ambiguous.
        identities = {(group.symbol, group.footprint, group.mpn) for group in owners}
        if len(identities) != 1 or any(group.quantity < 1 for group in owners):
            defects["declared-interface-unrealized"].append(
                f"{requirement['id']}: declared interface needs one identified hardware owner"
            )
            continue
        try:
            inventory = lookup_pins(owners[0].symbol, all_units=True)
        except (OSError, ValueError, KeyError) as exc:
            defects["declared-interface-unrealized"].append(
                f"{requirement['id']}:{owners[0].id}: pin inventory unavailable: {exc}"
            )
            continue
        pins = set(_pin_numbers(inventory))
        # A claim names a contact, and a symbol publishes two ways to name one: its number and its
        # name (`VIN` is pin 1 of the TPS5430DDA). Comparing a name against the number list refused
        # every claim a draft wrote by name — 30 of the 50 BOM defects in the 2026-09-19 baseline,
        # all of them correct statements about the part — so resolve the claim the same way the
        # synthesis side already does (`validation._declared_port_pin`), and only refuse a string
        # that is neither a pin number nor one unique pin name.
        by_name: dict[str, list[str]] = {}
        for pin in inventory.get("pins") or []:
            if not isinstance(pin, dict) or pin.get("number") is None:
                continue
            name = normalize_pin_name(str(pin.get("name") or "")).casefold()
            if name:
                by_name.setdefault(name, []).append(str(pin["number"]))
        # The symbol's own published contacts, number and name, so both refusals below tell the
        # draft exactly what it may state instead of only that its claim did not resolve.
        published = sorted(
            {
                str(pin["number"]): normalize_pin_name(str(pin.get("name") or ""))
                for pin in inventory.get("pins") or []
                if isinstance(pin, dict) and pin.get("number") is not None
            }.items()
        )
        for port in claim["ports"]:
            claimed = port.get("pin")
            if not claimed:
                # A declared interface is a claim about a real part, and the only thing that makes
                # the claim checkable is the contact it names: `declared_ports` entries without one
                # are refused by name instead of reading as "claimed pin None is not in <symbol>".
                defects["declared-interface-unrealized"].append(
                    f"{requirement['id']}:{port['key']}: claim states no pin number; name the "
                    f"actual contact of {owners[0].symbol} (available pins={sorted(pins)}; "
                    f"contacts={published}) so the claimed function can be verified"
                )
                continue
            claimant = str(claimed)
            if claimant in pins:
                continue
            named = by_name.get(normalize_pin_name(claimant).casefold()) or []
            if len(named) == 1:
                continue
            pending_claims.append(
                {
                    "requirement_id": str(requirement["id"]),
                    "key": str(port["key"]),
                    "function": str(port.get("function") or ""),
                    "symbol": str(owners[0].symbol),
                    "claimed": str(claimed),
                    "pins": sorted(str(pin) for pin in pins),
                    # The symbol's own published contacts, so the reading can be reasoned about
                    # (a pin number alone says nothing about which contact is the UART TX).
                    "contacts": published,
                }
            )
            defects["declared-interface-unrealized"].append(
                f"{requirement['id']}:{port['key']}: claimed pin {claimed!r} "
                f"is not in {owners[0].symbol}; available pins={sorted(pins)}; "
                f"contacts={published}"
                + (
                    f" (its name matches {sorted(named)}, so it is not a unique contact either)"
                    if len(named) > 1
                    else ""
                )
            )
    if decider is not None:
        from .reconciliation import reconcile_bom_classes, reconcile_declared_port_pins

        defects["physical-obligation-unfulfilled"].extend(
            reconcile_bom_classes(
                unfilled_classes,
                groups,
                decider=decider,
                confidence=reconciliation_confidence,
            )
        )
        defects["declared-interface-unrealized"].extend(
            reconcile_declared_port_pins(
                pending_claims,
                decider=decider,
                confidence=reconciliation_confidence,
            )
        )
    return defects


def _same_bom_group_construction(
    actual: list[BomComponentGroup], expected: list[BomComponentGroup],
) -> bool:
    # Sourcing preflight annotates the same physical construction. Its catalog
    # memo is retained as evidence, but cannot invalidate regenerated ownership.
    evidence_only = {"sourcing_note"}
    return len(actual) == len(expected) and all(
        left.model_dump(exclude=evidence_only) == right.model_dump(exclude=evidence_only)
        for left, right in zip(actual, expected)
    )


def _validate_bom_unit(
    unit: StageWorkUnit,
    payload: dict,
    prompt_state: dict,
    extras: dict,
    *,
    _allow_deterministic_fallback: bool = True,
    decider=None,
    reconciliation_confidence: float = 0.7,
    manifest_lookup: PartManifestLookup | None = None,
):
    from kicraft.design.synthesis.validation import _resistance_ohms

    authored = [
        BomComponentGroup.model_validate(_normalize_bom_optional_metadata(group))
        for group in (payload.get("groups") or [])
    ]
    groups = _normalize_curated_group_identities(
        [_adopt_reviewed_library_pair(group) for group in authored]
    )
    # Binding a known MPN to its reviewed CAD must not erase a conflict
    # before we decide whether an authored group is an exact duplicate.
    changed_pairs = {
        original.id for original, normalized in zip(authored, groups, strict=True)
        if (canonical_symbol_id(original.symbol).lower(), original.footprint.lower())
        != (normalized.symbol.lower(), normalized.footprint.lower())
    }
    groups, dropped_connectors = _keep_one_connector_group(groups, unit, prompt_state)
    assumptions = [str(value) for value in payload.get("assumptions") or []]
    if dropped_connectors:
        assumptions = [
            *assumptions,
            (
                f"one connector per connector requirement: {dropped_connectors} duplicate "
                "connector group(s) dropped from this unit (derived)"
            ),
        ]
    deterministic = deterministic_bom_candidate(unit, prompt_state)
    deterministic_groups = (
        _normalize_curated_group_identities(
            [
                BomComponentGroup.model_validate(_normalize_bom_optional_metadata(group))
                for group in deterministic["groups"]
            ]
        )
        if deterministic is not None
        else []
    )
    # Provenance is compiler-owned.  A model's private JSON keys cannot claim it;
    # at most an exact copy of the independently generated artifact earns the
    # artifact's evidence.
    used_deterministic_candidate = (
        deterministic is not None and _same_bom_group_construction(groups, deterministic_groups)
    )
    deterministic_arrays: list[dict] = []
    lowering_metadata: dict[str, object] = {}
    if not groups and deterministic is not None:
        groups = deterministic_groups
        used_deterministic_candidate = True
        assumptions.extend(str(value) for value in deterministic.get("assumptions") or [])
        deterministic_arrays = list(deterministic.get("arrays") or [])
    if used_deterministic_candidate and deterministic is not None:
        lowering_metadata = {
            key: value
            for key, value in deterministic.items()
            if key.startswith("_") and key != "_trusted_deterministic_candidate"
        }
    arrays = [BomArrayGroup.model_validate(array) for array in (payload.get("arrays") or [])]
    # A lowerer declares the pattern its own group is placed on (the pad field's
    # 2.54 mm grid) as part of the artifact. One array per group is the BOM
    # contract, so a pattern already declared for a group wins and the lowered
    # declaration only fills the groups the payload left uncovered.
    covered_by_payload = {array.group_id for array in arrays}
    arrays.extend(
        BomArrayGroup.model_validate(array)
        for array in deterministic_arrays
        if str(array.get("group_id")) not in covered_by_payload
    )
    group_ids = [group.id for group in groups]
    array_group_ids = [array.group_id for array in arrays]
    architecture = prompt_state.get("architecture") or {}
    from kicraft.design.recipes import expand_selections

    recipe_parts = [
        part
        for expansion in expand_selections(architecture.get("recipe_selections") or [])
        for part in expansion.parts
    ]
    recipe_identities = {
        (part.sheet, part.symbol.lower(), part.value.lower()) for part in recipe_parts
    }
    # Symbol/value equality does not imply shared ownership: a regenerated
    # lowerer can require its own physically distinct passive on another net.
    # Only model-authored surplus is eligible for recipe-duplicate pruning.
    exact_recipe_duplicates: set[str] = set()
    for group in groups:
        matching = [
            part
            for part in recipe_parts
            if part.sheet == group.sheet
            and part.symbol.lower() == group.symbol.lower()
            and part.value.lower() == group.value.lower()
        ]
        if (
            len(matching) == group.quantity
            and matching
            and group.id not in changed_pairs
            and all(
                part.footprint.lower() == group.footprint.lower()
                and (not group.mpn or (part.mpn or "").lower() == group.mpn.lower())
                and re.sub(r"[0-9].*$", "", part.ref) == group.reference_prefix
                for part in matching
            )
        ):
            exact_recipe_duplicates.add(group.id)
    if exact_recipe_duplicates and not used_deterministic_candidate:
        groups = [group for group in groups if group.id not in exact_recipe_duplicates]
        arrays = [array for array in arrays if array.group_id not in exact_recipe_duplicates]
    from kicraft.design.recipes import protected_identity_matches

    architecture_requirements = [
        row for row in architecture.get("requirements") or [] if isinstance(row, dict)
    ]
    unit_requirement_ids = set(unit.requirement_ids)
    unit_requirements = tuple(
        row for row in architecture_requirements if str(row.get("id")) in unit_requirement_ids
    )
    owned_physical_features = {
        feature
        for row in unit_requirements
        if (feature := _required_physical_feature(row)) is not None
    }
    sibling_physical_features = {
        feature
        for row in architecture_requirements
        if str(row.get("id")) not in unit_requirement_ids
        and (feature := _required_physical_feature(row)) is not None
    } - owned_physical_features
    requirement = unit_requirements[0] if len(unit_requirements) == 1 else None
    requirement_role = (
        requirement.get("role")
        if isinstance(requirement, dict)
        else getattr(requirement, "role", None)
    )
    connector_prefixes = {"J", "P"}
    # An independently regenerated compiler circuit owns every group it emits.
    # Prose about the sheet and unrelated connector requirements cannot remove
    # its jumper, programming header, or load terminals. Prune authored surplus only.
    target_sheet = next(
        (
            sheet
            for sheet in architecture.get("sheets") or []
            if isinstance(sheet, dict) and sheet.get("name") == unit.sheet
        ),
        {},
    )
    target_identity = str(target_sheet.get("function") or "").lower()
    target_owns_connector = bool(
        re.search(r"\b(?:connector|receptacle|header|terminal|usb|bnc|fpc|ffc)\b", target_identity)
    )
    if len(unit.requirement_ids) == 1 and not used_deterministic_candidate:
        if requirement_role == "connector":
            owned_group_ids = {
                group.id for group in groups if group.reference_prefix in connector_prefixes
            }
            if owned_group_ids:
                groups = [group for group in groups if group.id in owned_group_ids]
        elif (
            any(row.get("role") == "connector" for row in architecture_requirements)
            and not target_owns_connector
        ):
            non_connector_groups = [
                group for group in groups if group.reference_prefix not in connector_prefixes
            ]
            if non_connector_groups:
                groups = non_connector_groups
                retained_group_ids = {group.id for group in groups}
                arrays = [array for array in arrays if array.group_id in retained_group_ids]
    group_ids = [group.id for group in groups]
    array_group_ids = [array.group_id for array in arrays]
    protected_groups = [
        group.id
        for group in groups
        if (
            protected_identity_matches(group.id, group.symbol, group.value, group.mpn)
            and not used_deterministic_candidate
            and not any(
                _group_matches_requirement_identity(group, row) for row in unit_requirements
            )
            and not _compiler_lowerer_matches(group, unit_requirements)
        )
        # A trusted pipeline candidate *is* this unit's implementation, so a
        # group that merely carries a sibling requirement's physical feature is
        # not a model-authored surplus sibling.  Without this guard the servo
        # bank's own 1x03 groups (feature 'header', exactly like the sibling
        # edge header) were flagged, pruned and then reported as
        # model_authored_protected_identity, failing the unit.
        or (
            not used_deterministic_candidate
            and any(
                _group_has_physical_feature(group, feature) for feature in sibling_physical_features
            )
        )
    ]
    recipe_duplicate_groups = [
        group.id
        for group in groups
        if not used_deterministic_candidate
        and (group.sheet, group.symbol.lower(), group.value.lower()) in recipe_identities
    ]
    # A requirement-scoped unit sometimes redundantly emits a protected sibling
    # (for example a USB receptacle beside its PD controller). Another planned
    # unit owns that component. A surviving label or passive alone does not
    # prove the outstanding function; require physical/identity evidence for
    # every owned requirement before pruning surplus sibling hardware.
    discardable_protected = set(protected_groups) - set(recipe_duplicate_groups)
    retained_groups = (
        [group for group in groups if group.id not in discardable_protected]
        if discardable_protected
        else []
    )
    retained_implements_requirements = bool(retained_groups and unit_requirements) and all(
        any(
            (
                (feature := _required_physical_feature(row)) is not None
                and _group_has_physical_feature(group, feature)
            )
            or _group_matches_requirement_identity(group.model_copy(update={"id": ""}), row)
            for group in retained_groups
        )
        for row in unit_requirements
    )
    if discardable_protected and retained_implements_requirements:
        groups = retained_groups
        arrays = [array for array in arrays if array.group_id not in discardable_protected]
        protected_groups = [
            group_id for group_id in protected_groups if group_id not in discardable_protected
        ]
        group_ids = [group.id for group in groups]
        array_group_ids = [array.group_id for array in arrays]
    recipe_sheets = {part.sheet for part in recipe_parts}
    if (
        protected_groups
        and not recipe_duplicate_groups
        and len(groups) == len(protected_groups)
        and unit.sheet in recipe_sheets
    ):
        groups = []
        arrays = []
        protected_groups = []
        group_ids = []
        array_group_ids = []
    defects = {
        "wrong-sheet": [
            f"{group.id}:{group.sheet}" for group in groups if group.sheet != unit.sheet
        ],
        "duplicate-group": _duplicates(group_ids),
        "bad-array-reference": [
            group_id for group_id in array_group_ids if group_id not in set(group_ids)
        ]
        + [f"duplicate:{group_id}" for group_id in _duplicates(array_group_ids)],
        "recipe-duplicate": recipe_duplicate_groups,
        "model_authored_protected_identity": protected_groups,
        "missing-led-current-limiter": [
            str(row["id"])
            for row in unit_requirements
            if row.get("family") in {"led-current-resistor", "status-led"}
            and not any(
                group.symbol in {"Device:R", "Device:R_Small"}
                and _resistance_ohms(group.value) is not None
                for group in groups
            )
        ],
        "missing-requirement-implementation": [
            str(row["id"])
            for row in unit_requirements
            if (
                (feature := _required_physical_feature(row)) is not None
                and not any(_group_has_physical_feature(group, feature) for group in groups)
            )
            or (
                _requirement_needs_controller(row)
                and not any(_group_implements_controller(group, row) for group in groups)
            )
            or (
                row.get("exact_part")
                and lowering_metadata.get("_lowering_requirement_id") != row["id"]
                and not any(_group_matches_requirement_identity(group, row) for group in groups)
            )
        ],
        "empty-sheet": (
            [unit.sheet]
            if not groups and (unit.requirement_ids or unit.sheet not in recipe_sheets)
            else []
        ),
    }
    defects.update(
        _requirement_obligation_defects(
            unit_requirements,
            groups,
            decider=decider,
            reconciliation_confidence=reconciliation_confidence,
            trusted_lowerer_id=(
                str(lowering_metadata["_lowerer_id"])
                if used_deterministic_candidate and lowering_metadata.get("_lowerer_id")
                else None
            ),
            trusted_requirement_id=(
                str(lowering_metadata["_lowering_requirement_id"])
                if used_deterministic_candidate
                and lowering_metadata.get("_lowering_requirement_id")
                else None
            ),
            trusted_topology_proven=(
                used_deterministic_candidate and groups == deterministic_groups
            ),
            compiler_requirements=architecture_requirements,
        )
    )
    project_root = extras.get("_validation_project_root")
    if project_root:
        root = Path(str(project_root))
        identity_defects = _bom_unit_identity_defects(groups, root)
        defects.update(identity_defects)
        if not any(identity_defects.values()) and not extras.get("_validation_identity_only"):
            manifest_lookup = manifest_lookup or PartManifestLookup(root)
            groups, sourcing_defects = _validate_bom_unit_sourcing(groups, root, manifest_lookup)
            defects["unresolved-sourcing"] = sourcing_defects
    if any(defects.values()):
        # A typed lowerer already knows how to build this requirement. When the
        # model's attempt is defective and a deterministic candidate exists,
        # determinism wins: adopt the lowered groups instead of burning repair
        # turns (or failing the stage) on a part the pipeline can build itself.
        if not used_deterministic_candidate and _allow_deterministic_fallback:
            deterministic = deterministic_bom_candidate(unit, prompt_state)
            if deterministic is not None:
                return _validate_bom_unit(
                    unit,
                    deterministic,
                    prompt_state,
                    extras,
                    _allow_deterministic_fallback=False,
                    decider=decider,
                    reconciliation_confidence=reconciliation_confidence,
                    manifest_lookup=manifest_lookup,
                )
        raise WorkUnitValidationError(unit.unit_id, defects)
    return {
        "groups": [
            group.model_dump(exclude_none=True, exclude=set() if group.accessories else {"accessories"})
            for group in groups
        ],
        "arrays": [array.model_dump(exclude_none=True) for array in arrays],
        "assumptions": list(dict.fromkeys(assumptions)),
        "substitutions": list(payload.get("substitutions") or []),
        **lowering_metadata,
    }


def _natural_key(value: str) -> tuple:
    return tuple(
        int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", value)
    )


def _sheet_signal_nets(unit: StageWorkUnit, architecture: dict) -> list[dict]:
    power_nets = {str(value) for value in architecture.get("power_nets") or []}
    return [
        net
        for net in architecture.get("inter_sheet_nets") or []
        if isinstance(net, dict)
        and str(net.get("name")) not in power_nets
        and any(
            isinstance(endpoint, dict) and endpoint.get("sheet") == unit.sheet
            for endpoint in net.get("endpoints") or []
        )
    ]


def _standard_connector_wiring_candidate(
    unit: StageWorkUnit,
    prompt_state: dict,
    extras: dict,
) -> dict | None:
    if len(unit.refs) != 1 or not unit.expected_pins:
        return None
    ref = unit.refs[0]
    part = next(
        (
            row
            for row in (prompt_state.get("bom") or {}).get("parts") or []
            if isinstance(row, dict) and str(row.get("ref")) == ref
        ),
        None,
    )
    if part is None:
        return None
    symbol = str(part.get("symbol") or "").lower()
    architecture = prompt_state.get("architecture") or {}
    nets = [
        str(net.get("name"))
        for net in architecture.get("inter_sheet_nets") or []
        if isinstance(net, dict)
        and any(
            isinstance(endpoint, dict) and endpoint.get("sheet") == unit.sheet
            for endpoint in net.get("endpoints") or []
        )
    ]
    for requirement in architecture.get("requirements") or []:
        if not isinstance(requirement, dict) or requirement.get("sheet") != unit.sheet:
            continue
        for net in (requirement.get("ports") or {}).values():
            net_name = str(net)
            if net_name and net_name not in nets:
                nets.append(net_name)
    pins = sorted(
        (pin for owned_ref, pin in unit.expected_pins if owned_ref == ref),
        key=_natural_key,
    )
    if not nets and "connector_generic:conn_01x" in symbol:
        sheet_function = next(
            (
                str(sheet.get("function") or "").lower()
                for sheet in architecture.get("sheets") or []
                if isinstance(sheet, dict) and sheet.get("name") == unit.sheet
            ),
            "",
        )
        if ("fpc" in sheet_function or "ffc" in sheet_function) and "header" in sheet_function:
            nets = [f"SIG{index}" for index in range(1, len(pins) + 1)]
    candidate_pins: list[dict] = []
    is_generic_connector = (
        "connector_generic:conn_01x" in symbol or "connector_generic:conn_02x" in symbol
    )
    if is_generic_connector and len(nets) <= len(pins):
        candidate_pins = [{"ref": ref, "pin": pin, "net": net} for pin, net in zip(pins, nets)]
        candidate_pins.extend(
            {"ref": ref, "pin": pin, "no_connect": True} for pin in pins[len(candidate_pins) :]
        )
    elif "bnc" in symbol:
        signal = next((net for net in nets if net.upper() != "GND"), None)
        if signal is not None and "GND" in nets and "1" in pins:
            candidate_pins = [
                {"ref": ref, "pin": pin, "net": signal if pin == "1" else "GND"} for pin in pins
            ]
    if not candidate_pins:
        return None
    return _validate_wiring_unit(unit, {"pins": candidate_pins}, prompt_state, extras)


def deterministic_wiring_candidate(
    unit: StageWorkUnit,
    prompt_state: dict,
    extras: dict,
) -> dict | None:
    """Render wiring from the same typed artifact that created the BOM."""
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement

    bom = prompt_state.get("bom") or {}
    parts = [
        part
        for part in bom.get("parts") or []
        if isinstance(part, dict)
        and str(part.get("ref")) in unit.refs
        and part.get("resolution_source") == "lowerer"
    ]
    lowerer_ids = {str(part.get("resolution_id")) for part in parts}
    requirement_ids = {
        str(part.get("lowering_requirement_id"))
        for part in parts
        if part.get("lowering_requirement_id")
    }
    if len(lowerer_ids) != 1 or len(requirement_ids) != 1:
        return _standard_connector_wiring_candidate(unit, prompt_state, extras)
    requirement_id = next(iter(requirement_ids))
    requirement_row = next(
        (
            row
            for row in (prompt_state.get("architecture") or {}).get("requirements") or []
            if isinstance(row, dict) and str(row.get("id")) == requirement_id
        ),
        None,
    )
    if requirement_row is None:
        raise WorkUnitValidationError(
            unit.unit_id, {"deterministic-ownership": [f"unknown requirement {requirement_id}"]}
        )
    artifact = lower_requirement(CircuitRequirement.model_validate(requirement_row))
    if artifact is None or artifact.lowerer_id != next(iter(lowerer_ids)):
        raise WorkUnitValidationError(
            unit.unit_id,
            {"deterministic-ownership": [f"lowerer no longer implements {requirement_id}"]},
        )
    # A large artifact can span several units. Resolve every role against its
    # committed BOM owner before selecting this unit's complete references.
    artifact_parts = [
        part
        for part in bom.get("parts") or []
        if isinstance(part, dict)
        and part.get("resolution_source") == "lowerer"
        and part.get("resolution_id") == artifact.lowerer_id
        and part.get("lowering_requirement_id") == requirement_id
    ]
    refs = {
        (str(part.get("lowering_role")), int(part.get("lowering_index") or 0)): str(part["ref"])
        for part in artifact_parts
        if part.get("lowering_role")
    }
    expected_roles = {
        (group.role, index) for group in artifact.groups for index in range(group.quantity)
    }
    if set(refs) != expected_roles or len(refs) != len(artifact_parts):
        raise WorkUnitValidationError(
            unit.unit_id,
            {
                "deterministic-ownership": [
                    f"{requirement_id} requires one BOM owner per artifact role/index"
                ]
            },
        )
    locked_connected, locked_no_connect = _locked_pin_sets(prompt_state, extras)
    excluded = set(unit.excluded_pins) & (locked_connected | locked_no_connect)
    candidate = {
        "pins": [
            {
                "ref": refs[(pin.role, pin.index)],
                "pin": pin.pin,
                "net": pin.net,
            }
            for pin in artifact.pins
            if refs[(pin.role, pin.index)] in unit.refs
            and (refs[(pin.role, pin.index)], pin.pin) not in excluded
        ]
        + [
            {
                "ref": refs[(pin.role, pin.index)],
                "pin": pin.pin,
                "no_connect": True,
            }
            for pin in artifact.no_connects
            if refs[(pin.role, pin.index)] in unit.refs
            and (refs[(pin.role, pin.index)], pin.pin) not in excluded
        ]
    }
    # Missing inventory/ownership is a deterministic contradiction, not an
    # invitation to trim the artifact or retry a generic connector fallback.
    return _validate_wiring_unit(unit, candidate, prompt_state, extras)


def _validate_wiring_unit(
    unit: StageWorkUnit, payload: dict, prompt_state: dict, extras: dict
) -> dict:
    assignments: list[ConnectedPinAssignment | NoConnectPinAssignment] = []
    seen_rows: dict[tuple[str, str], dict] = {}
    conflicting_duplicates: list[str] = []
    for row in payload.get("pins") or []:
        model = (
            NoConnectPinAssignment
            if isinstance(row, dict) and "no_connect" in row
            else ConnectedPinAssignment
        )
        assignment = model.model_validate(row)
        key = (assignment.ref, assignment.pin)
        canonical = assignment.model_dump(exclude_none=True)
        prior = seen_rows.get(key)
        if prior == canonical:
            continue
        if prior is not None:
            conflicting_duplicates.append(f"{key[0]}.{key[1]}")
        seen_rows[key] = canonical
        assignments.append(assignment)
    observed = [(assignment.ref, assignment.pin) for assignment in assignments]
    expected = set(unit.expected_pins)
    observed_set = set(observed)
    bom = prompt_state.get("bom") or {}
    known_refs = {
        str(part["ref"])
        for part in bom.get("parts") or []
        if isinstance(part, dict) and part.get("ref") is not None
    }
    inventory = _ref_pin_inventory(prompt_state, extras)
    known_pins = {(ref, pin) for ref, pins in inventory.items() for pin in pins}
    locked_connected, locked_no_connect = _locked_pin_sets(prompt_state, extras)
    recipe_owned = locked_connected | locked_no_connect
    duplicate_keys = _duplicates([f"{ref}\0{pin}" for ref, pin in observed])
    defects = {
        "duplicate": list(
            dict.fromkeys(
                [key.replace("\0", ".") for key in duplicate_keys] + conflicting_duplicates
            )
        ),
        "missing": [
            f"{ref}.{pin}" for ref, pin in unit.expected_pins if (ref, pin) not in observed_set
        ],
        "unexpected": [f"{ref}.{pin}" for ref, pin in observed if (ref, pin) not in expected],
        "unknown-ref": [ref for ref, _pin in observed if ref not in known_refs],
        "unknown-pin": [
            f"{ref}.{pin}"
            for ref, pin in observed
            if ref in known_refs and (ref, pin) not in known_pins
        ],
        "recipe-owned": [f"{ref}.{pin}" for ref, pin in observed if (ref, pin) in recipe_owned],
    }
    for key, values in defects.items():
        defects[key] = list(dict.fromkeys(values))
    if any(defects.values()):
        defects["expected-pin-set"] = [f"{ref}.{pin}" for ref, pin in unit.expected_pins]
        defects["rejected-assignment-set"] = [
            json.dumps(row, sort_keys=True, separators=(",", ":")) for row in seen_rows.values()
        ]
        raise WorkUnitValidationError(unit.unit_id, defects)
    by_pin = {
        (assignment.ref, assignment.pin): assignment.model_dump(exclude_none=True)
        for assignment in assignments
    }
    return {"pins": [by_pin[pin] for pin in unit.expected_pins]}


def validate_unit_candidate(
    unit: StageWorkUnit,
    payload: dict,
    prompt_state: dict,
    extras: dict,
    *,
    decider=None,
    reconciliation_confidence: float = 0.7,
    manifest_lookup: PartManifestLookup | None = None,
) -> dict:
    """Validate one complete unit replacement before it can enter the aggregate."""
    if not isinstance(payload, dict):
        raise TypeError("work-unit payload must be an object")
    if unit.stage == "bom":
        return _validate_bom_unit(
            unit,
            payload,
            prompt_state,
            extras,
            decider=decider,
            reconciliation_confidence=reconciliation_confidence,
            manifest_lookup=manifest_lookup,
        )
    return _validate_wiring_unit(unit, payload, prompt_state, extras)


def _stable_dedupe(values: list) -> list:
    seen: set[str] = set()
    result: list = []
    for value in values:
        key = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def merge_bom_units(
    units: tuple[StageWorkUnit, ...],
    candidates: dict[str, dict],
    prompt_state: dict,
    *,
    trusted_unit_ids: frozenset[str] = frozenset(),
) -> tuple[dict, dict[str, str], dict[str, dict], frozenset[str], frozenset[str]]:
    """Merge sheet replacements and return unit/lowerer ref provenance."""
    groups: list[dict] = []
    arrays: list[dict] = []
    assumptions: list[str] = []
    substitutions: list[dict] = []
    group_to_unit: dict[str, str] = {}
    lowering_by_group: dict[str, dict] = {}
    independent_lowering_groups: set[str] = set()
    trusted_groups: set[str] = set()

    def normalized_groups(rows):
        return _normalize_curated_group_identities([
            BomComponentGroup.model_validate(_normalize_bom_optional_metadata(row))
            for row in rows
        ])

    for unit in units:
        if unit.stage != "bom":
            raise ValueError(f"cannot merge {unit.stage!r} unit into BOM")
        candidate = candidates.get(unit.unit_id)
        if candidate is None:
            raise ValueError(f"missing validated candidate for {unit.unit_id}")
        # A source label is not proof. Trust a compiler candidate only after
        # independently reconstructing its groups AND placement declarations.
        regenerated = deterministic_bom_candidate(unit, prompt_state)
        regenerated_matches = (
            regenerated is not None
            and _same_bom_group_construction(
                normalized_groups(candidate.get("groups") or []),
                normalized_groups(regenerated.get("groups") or []),
            )
            and [BomArrayGroup.model_validate(row) for row in candidate.get("arrays") or []]
            == [BomArrayGroup.model_validate(row) for row in regenerated.get("arrays") or []]
        )
        independently_lowered = bool(regenerated_matches and regenerated.get("_lowerer_id"))
        prefix = f"{unit.unit_id.removeprefix('bom-')}_"
        local_to_global: dict[str, str] = {}
        for group in candidate.get("groups") or []:
            local_id = str(group["id"])
            global_id = f"{prefix}{local_id}"
            local_to_global[local_id] = global_id
            group_to_unit[global_id] = unit.unit_id
            if independently_lowered:
                independent_lowering_groups.add(global_id)
            if independently_lowered or (regenerated_matches and unit.unit_id in trusted_unit_ids):
                trusted_groups.add(global_id)
            groups.append({**group, "id": global_id})
            role_metadata = (
                (regenerated.get("_lowering_roles") or {}).get(local_id)
                if independently_lowered else None
            )
            if role_metadata:
                lowering_by_group[global_id] = {
                    "resolution_id": str(regenerated["_lowerer_id"]),
                    "lowering_requirement_id": str(regenerated["_lowering_requirement_id"]),
                    **role_metadata,
                }
        for array in candidate.get("arrays") or []:
            local_group = str(array["group_id"])
            if local_group not in local_to_global:
                raise ValueError(
                    f"validated unit {unit.unit_id} has unknown array group {local_group!r}"
                )
            arrays.append({**array, "group_id": local_to_global[local_group]})
        assumptions.extend(candidate.get("assumptions") or [])
        substitutions.extend(candidate.get("substitutions") or [])
    merged = {
        "groups": groups,
        "arrays": arrays,
        "assumptions": _stable_dedupe(assumptions),
        "substitutions": _stable_dedupe(substitutions),
    }
    trusted_lowering_group_ids = frozenset(trusted_groups)
    validation_state = {
        **prompt_state,
        "_trusted_lowering_group_ids": trusted_lowering_group_ids,
        "_independent_lowering_group_ids": independent_lowering_groups,
    }
    _response, _parts, _arrays, refs_by_group, _expansions = _expand_bom_groups(
        merged, validation_state
    )
    ref_to_unit = {
        ref: group_to_unit[group_id] for group_id, refs in refs_by_group.items() for ref in refs
    }
    ref_to_lowering = {
        ref: {
            **lowering_by_group[group_id],
            "lowering_index": index,
        }
        for group_id, refs in refs_by_group.items()
        if group_id in lowering_by_group
        for index, ref in enumerate(refs)
    }
    return merged, ref_to_unit, ref_to_lowering, trusted_lowering_group_ids, frozenset(independent_lowering_groups)


def merge_wiring_units(
    units: tuple[StageWorkUnit, ...],
    candidates: dict[str, dict],
) -> tuple[
    dict,
    dict[tuple[str, str], str],
    dict[str, tuple[str, ...]],
]:
    """Merge exact pin replacements and reject overlapping unit ownership."""
    pin_to_unit: dict[tuple[str, str], str] = {}
    ref_to_unit_ids: dict[str, list[str]] = {}
    rows_by_pin: dict[tuple[str, str], dict] = {}
    for unit in units:
        if unit.stage != "wiring":
            raise ValueError(f"cannot merge {unit.stage!r} unit into wiring")
        candidate = candidates.get(unit.unit_id)
        if candidate is None:
            raise ValueError(f"missing validated candidate for {unit.unit_id}")
        rows = candidate.get("pins") or []
        candidate_by_pin = {(str(row["ref"]), str(row["pin"])): row for row in rows}
        if len(candidate_by_pin) != len(rows) or candidate_by_pin.keys() - set(unit.expected_pins):
            raise ValueError(f"validated unit {unit.unit_id} contains duplicate or unexpected pins")
        for pin in unit.expected_pins:
            prior = pin_to_unit.get(pin)
            if prior is not None:
                raise ValueError(
                    f"overlapping wiring ownership for {pin[0]}.{pin[1]}: {prior}, {unit.unit_id}"
                )
            if pin not in candidate_by_pin:
                raise ValueError(f"validated unit {unit.unit_id} is missing {pin[0]}.{pin[1]}")
            pin_to_unit[pin] = unit.unit_id
            rows_by_pin[pin] = candidate_by_pin[pin]
            ids = ref_to_unit_ids.setdefault(pin[0], [])
            if unit.unit_id not in ids:
                ids.append(unit.unit_id)
    pins = [rows_by_pin[pin] for unit in units for pin in unit.expected_pins]
    return (
        {"pins": pins},
        pin_to_unit,
        {ref: tuple(unit_ids) for ref, unit_ids in ref_to_unit_ids.items()},
    )


def aggregate_stage_work_units(
    stage: Literal["bom", "wiring"],
    units: tuple[StageWorkUnit, ...],
    candidates: dict[str, dict],
    prompt_state: dict,
    *,
    unit_sources: dict[str, str],
    project_root: Path | None = None,
) -> tuple[
    dict,
    dict[str, str],
    dict[tuple[str, str], str],
    dict[str, tuple[str, ...]],
    int,
]:
    """Merge validated units into the canonical stage payload and ownership maps."""
    if stage == "bom":
        (
            merged,
            ref_to_unit,
            ref_to_lowering,
            trusted_lowering_group_ids,
            independent_lowering_group_ids,
        ) = merge_bom_units(
            units,
            candidates,
            prompt_state,
            trusted_unit_ids=frozenset(
                unit_id for unit_id, source in unit_sources.items() if source == "lowerer"
            ),
        )
        normalized, expanded_component_count = _normalize_stage_response(
            stage,
            merged,
            {
                **prompt_state,
                "_trusted_lowering_group_ids": trusted_lowering_group_ids,
                "_independent_lowering_group_ids": independent_lowering_group_ids,
            },
        )
        verified_sources = {
            f"bom-{group_id.partition('_')[0]}" for group_id in trusted_lowering_group_ids
        }
        for part in normalized.get("parts") or []:
            if part.get("recipe_id"):
                continue
            unit_id = ref_to_unit.get(str(part.get("ref")))
            if unit_id:
                part["resolution_source"] = (
                    "lowerer" if unit_id in verified_sources
                    else "reuse" if unit_sources.get(unit_id) == "reuse" else "llm"
                )
                part["resolution_id"] = unit_id
                lowering = ref_to_lowering.get(str(part.get("ref")))
                if lowering:
                    part.update(lowering)
        if ref_to_lowering:
            # Known factory topology is part of BOM realization, not a promise
            # deferred until wiring. Leave model-owned pins for their own stage.
            wiring_state = {**prompt_state, "bom": normalized}
            # Verify sheet endpoints against every real part, not just the
            # lowerer-owned pins emitted in this pass.
            extras = _deterministic_wiring_extras(normalized, project_root=project_root)
            assignments = []
            for wiring_unit in plan_stage_work_units("wiring", wiring_state, extras):
                if not wiring_unit.lowerer_ids:
                    continue
                candidate = deterministic_wiring_candidate(wiring_unit, wiring_state, extras)
                if candidate is None:
                    raise WorkUnitValidationError(
                        wiring_unit.unit_id,
                        {"deterministic-ownership": ["known lowerer wiring could not be rendered"]},
                    )
                assignments.extend(candidate["pins"])
            wiring, _ = _normalize_stage_response(
                "wiring", {"pins": assignments}, wiring_state
            )
            normalized.update(wiring)
            parts_by_ref = {
                str(part["ref"]): part for part in normalized["parts"]
            }
            normalized["lowerer_ownership"] = [
                {
                    "ref": row["ref"],
                    "pin": row["pin"],
                    "net": row.get("net"),
                    "owner": "lowerer",
                    "owner_id": parts_by_ref[row["ref"]]["resolution_id"],
                    "requirement_id": parts_by_ref[row["ref"]]["lowering_requirement_id"],
                }
                for row in assignments
            ]
        return normalized, ref_to_unit, {}, {}, expanded_component_count

    merged, pin_to_unit, ref_to_unit_ids = merge_wiring_units(units, candidates)
    normalized, expanded_component_count = _normalize_stage_response(stage, merged, prompt_state)
    return normalized, {}, pin_to_unit, ref_to_unit_ids, expanded_component_count


def _deterministic_wiring_extras(bom: dict, *, project_root: Path | None) -> dict:
    """Build the same exact per-reference pin inventory as wiring stage preparation."""
    from kicraft.design.synthesis.symbol_pinout import SymbolNotFoundError, lookup_pins

    by_symbol: dict[str, dict] = {}
    pinouts: dict[str, dict] = {}
    for part in bom.get("parts") or []:
        if not isinstance(part, dict) or not part.get("ref"):
            continue
        ref = str(part["ref"])
        symbol = str(part.get("symbol") or "")
        if symbol not in by_symbol:
            try:
                info = lookup_pins(symbol, project_root=project_root, all_units=True)
            except (SymbolNotFoundError, ValueError) as exc:
                requirement_id = part.get("lowering_requirement_id")
                detail = f"{ref}: symbol {symbol!r} did not resolve ({exc})"
                if requirement_id:
                    detail = f"{requirement_id}: {detail}"
                raise WorkUnitValidationError(
                    f"wiring-inventory:{ref}", {"deterministic-inventory": [detail]}
                ) from exc
            if not info.get("pins"):
                if symbol.partition(":")[0] == "Mechanical":
                    by_symbol[symbol] = {}
                else:
                    requirement_id = part.get("lowering_requirement_id")
                    detail = f"{ref}: symbol {symbol!r} exposes no pins"
                    if requirement_id:
                        detail = f"{requirement_id}: {detail}"
                    raise WorkUnitValidationError(
                        f"wiring-inventory:{ref}", {"deterministic-inventory": [detail]}
                    )
            else:
                by_symbol[symbol] = info
        info = by_symbol[symbol]
        if info:
            pinouts[ref] = {**info, "symbol": symbol}
    return {"symbol_pinouts": pinouts}


def _attributed_deterministic_error(
    unit: StageWorkUnit, exc: WorkUnitValidationError | TypeError | ValueError
) -> WorkUnitValidationError:
    """Attach requirement ownership to a deterministic compiler refusal."""
    if isinstance(exc, WorkUnitValidationError):
        defects = {name: list(rows) for name, rows in exc.defects.items()}
    else:
        defects = {"deterministic-construction": [str(exc)]}
    if unit.requirement_ids:
        defects.setdefault("requirement-ids", list(unit.requirement_ids))
    return WorkUnitValidationError(unit.unit_id, defects, unit=unit)


def _validate_unit_proposal(
    unit: StageWorkUnit,
    payload: dict,
    prompt_state: dict,
    extras: dict,
    *,
    decider=None,
    manifest_lookup: PartManifestLookup | None = None,
) -> dict:
    if unit.stage == "wiring":
        if (
            not isinstance(payload, dict)
            or payload.keys() != {"pins"}
            or not isinstance(payload["pins"], list)
        ):
            payload = WiringStageResponse.model_validate(payload).model_dump()
        validated = _validate_wiring_unit(unit, payload, prompt_state, extras)
        if len(validated["pins"]) != len(payload["pins"]):
            WiringStageResponse.model_validate(payload)  # Exact duplicate rows are not proposals.
        return validated

    dto = BomStageResponse.model_validate(payload)
    wrong_sheet = [f"{group.id}:{group.sheet}" for group in dto.groups if group.sheet != unit.sheet]
    if wrong_sheet:
        raise WorkUnitValidationError(unit.unit_id, {"wrong-sheet": wrong_sheet})
    # Private provenance never enters the model DTO, and a refused proposal is
    # not permission to substitute a different (even deterministic) candidate.
    return _validate_bom_unit(
        unit,
        dto.model_dump(exclude_none=True),
        prompt_state,
        extras,
        _allow_deterministic_fallback=False,
        decider=decider,
        manifest_lookup=manifest_lookup,
    )


def _proposal_diagnostic(unit: StageWorkUnit, exc: ValueError | TypeError) -> StageDiagnostic:
    if isinstance(exc, WorkUnitValidationError):
        defects = exc.defects
    elif isinstance(exc, ValidationError):
        defects = {
            "invalid-proposal": [
                f"{'.'.join(map(str, issue['loc'])) or '<root>'}: {issue['msg']}"
                for issue in exc.errors(include_url=False, include_context=False, include_input=False)[:12]
            ],
        }
    else:
        defects = {"invalid-proposal": [str(exc)]}
    error = WorkUnitValidationError(unit.unit_id, defects, unit=unit)
    return StageDiagnostic.model_validate(unit_defect_diagnostic(error, str(error)))


def resolve_stage_units(
    stage: Literal["bom", "wiring"],
    prompt_state: dict,
    extras: dict,
    *,
    proposals: Mapping[str, dict] | None = None,
    decider=None,
    manifest_lookup: PartManifestLookup | None = None,
) -> UnitResolution:
    """Resolve one prepared stage; rejected proposals never replace accepted work.

    The result separates compiler refusals (raised), model proposal refusals
    (scoped diagnostics), and genuinely outstanding model work (remaining units).
    Only validated stage candidates enter ``accepted``; aggregation is the
    caller's existing stage-commit step.
    """
    units = plan_stage_work_units(stage, prompt_state, extras)
    accepted: dict[str, dict] = {}
    sources: dict[str, str] = {}
    remaining: list[StageWorkUnit] = []
    diagnostics: list[StageDiagnostic] = []
    proposals = proposals if proposals is not None else {}
    known = {unit.unit_id for unit in units}
    for unit_id in sorted(proposals.keys() - known):
        diagnostics.append(StageDiagnostic(
            code="unknown_work_unit",
            severity="repair_required",
            message=f"No {stage} work unit owns {unit_id!r}.",
            unit_id=unit_id,
        ))
    for unit in units:
        unit_id = unit.unit_id
        try:
            deterministic = (
                deterministic_bom_candidate(unit, prompt_state)
                if stage == "bom" else deterministic_wiring_candidate(unit, prompt_state, extras)
            )
            if deterministic is not None:
                accepted[unit_id] = validate_unit_candidate(
                    unit, deterministic, prompt_state, extras, manifest_lookup=manifest_lookup,
                )
                sources[unit_id] = "lowerer"
            elif unit.planned_resolution_source == "lowerer":
                raise ValueError("known lowerer work could not be rendered")
        except (TypeError, ValueError) as exc:
            raise _attributed_deterministic_error(unit, exc) from exc

        if deterministic is not None:
            if unit_id in proposals:
                diagnostics.append(StageDiagnostic(
                    code="immutable_work_unit",
                    severity="repair_required",
                    message=f"{unit_id} is compiler-owned and cannot be replaced.",
                    unit_id=unit_id,
                    sheet=unit.sheet,
                    requirement_id=unit.requirement_ids[0] if len(unit.requirement_ids) == 1 else None,
                ))
            continue
        if unit_id in proposals:
            try:
                accepted[unit_id] = _validate_unit_proposal(
                    unit, proposals[unit_id], prompt_state, extras,
                    decider=decider, manifest_lookup=manifest_lookup,
                )
                sources[unit_id] = "llm"
                continue
            except (TypeError, ValueError) as exc:
                diagnostics.append(_proposal_diagnostic(unit, exc))
        remaining.append(unit)
    return UnitResolution(
        stage, prompt_state, extras, units, tuple(remaining), accepted, sources, tuple(diagnostics),
    )


def resolve_units(
    prompt_state: dict,
    *,
    project_root: Path | None,
    proposals: Mapping[str, dict] | None = None,
    validate_bom_identity: bool = True,
) -> UnitResolution:
    """Construct a BOM/wiring graph or retain accepted units and the model frontier.

    Project-local CAD identity preflight does not consult suppliers; sourcing
    and final engineering gates remain the responsibility of the stage commit.
    """
    proposals = proposals if proposals is not None else {}
    # Wiring unit IDs and refs are established only after the entire BOM has
    # passed aggregation. Defer wiring proposals until that frontier exists.
    bom_proposals = {
        unit_id: payload for unit_id, payload in proposals.items() if not unit_id.startswith("wiring-")
    }
    bom_extras = (
        {"_validation_project_root": str(project_root), "_validation_identity_only": True}
        if validate_bom_identity and project_root is not None else {}
    )
    bom_resolution = resolve_stage_units("bom", prompt_state, bom_extras, proposals=bom_proposals)
    if bom_resolution.remaining or bom_resolution.diagnostics:
        return bom_resolution

    bom, *_ = aggregate_stage_work_units(
        "bom", bom_resolution.units, bom_resolution.accepted, prompt_state,
        unit_sources=bom_resolution.unit_sources, project_root=project_root,
    )
    wiring_state = {**prompt_state, "bom": bom}
    wiring_extras = _deterministic_wiring_extras(bom, project_root=project_root)
    wiring_resolution = resolve_stage_units(
        "wiring", wiring_state, wiring_extras,
        proposals={unit_id: payload for unit_id, payload in proposals.items() if unit_id not in bom_proposals},
    )
    graph = None
    if not wiring_resolution.remaining and not wiring_resolution.diagnostics:
        wiring, *_ = aggregate_stage_work_units(
            "wiring", wiring_resolution.units, wiring_resolution.accepted, wiring_state,
            unit_sources=wiring_resolution.unit_sources, project_root=project_root,
        )
        graph = {**bom, **wiring}
    return UnitResolution(
        stage="wiring", prompt_state=wiring_state, extras=wiring_extras,
        units=wiring_resolution.units, remaining=wiring_resolution.remaining,
        accepted={**bom_resolution.accepted, **wiring_resolution.accepted},
        unit_sources={**bom_resolution.unit_sources, **wiring_resolution.unit_sources},
        diagnostics=wiring_resolution.diagnostics, graph=graph,
    )


def probe_architecture_construction(
    prompt_state: dict, *, project_root: Path | None = None,
) -> dict | None:
    """Legacy architecture gate: require a completely deterministic graph."""
    return resolve_units(prompt_state, project_root=project_root, validate_bom_identity=False).graph


def route_work_unit_ids(
    evidence: object,
    units: tuple[StageWorkUnit, ...],
    *,
    ref_to_unit: dict[str, str] | None = None,
    pin_to_unit: dict[tuple[str, str], str] | None = None,
    ref_to_unit_ids: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Route structured ownership first; only unscoped legacy evidence uses prose."""
    def scopes(row: object):
        if isinstance(row, StageDiagnostic):
            row = row.model_dump(exclude_none=True)
        if isinstance(row, (list, tuple)):
            for child in row:
                yield from scopes(child)
        elif isinstance(row, dict):
            found_nested_scope = False
            for key in ("findings", "diagnostics", "diagnostic"):
                if key in row:
                    for child in scopes(row[key]):
                        found_nested_scope = True
                        yield child
            if not found_nested_scope and (
                any(row.get(key) for key in ("unit_id", "requirement_id", "sheet", "recipe"))
                or (row.get("usb_context") or {}).get("endpoints")
            ):
                yield row

    selected: set[str] = set()
    explicitly_scoped = False
    for row in scopes(evidence):
        explicitly_scoped = True
        if unit_id := row.get("unit_id"):
            selected.add(unit_id)
            continue
        endpoints = (row.get("usb_context") or {}).get("endpoints") or []
        requirement_id, sheet, recipe = (row.get(key) for key in ("requirement_id", "sheet", "recipe"))
        if recipe and not requirement_id and not endpoints:
            # Recipes compile outside the model-facing units. The recipes a
            # unit lists are immutable context, not parts that unit may edit.
            continue
        endpoint_owners: set[str] = set()
        for endpoint in endpoints:
            ref, pin = endpoint["ref"], endpoint["pin"]
            if pin_to_unit is not None:
                if owner := pin_to_unit.get((ref, pin)):
                    endpoint_owners.add(owner)
            elif ref_to_unit is not None:
                if owner := ref_to_unit.get(ref):
                    endpoint_owners.add(owner)
            else:
                endpoint_owners.update(
                    unit.unit_id for unit in units if (ref, pin) in unit.expected_pins
                )
        selected.update(
            unit.unit_id for unit in units
            if (not endpoints or unit.unit_id in endpoint_owners)
            and (not requirement_id or requirement_id in unit.requirement_ids)
            and (not sheet or sheet == unit.sheet)
            and (not recipe or recipe in unit.recipe_ids)
        )
    if explicitly_scoped:
        return tuple(unit.unit_id for unit in units if unit.unit_id in selected)

    text = json.dumps(evidence, sort_keys=True, default=str)

    def mentions(token: str) -> bool:
        return bool(
            re.search(
                rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])",
                text,
            )
        )

    def mentions_ref(token: str) -> bool:
        return bool(
            re.search(
                rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])(?!\.[A-Za-z0-9_-]+)",
                text,
            )
        )

    def mentions_sheet(sheet: str) -> bool:
        # Semantic evidence is lowercased upstream, while sheet names are
        # schema-forced UPPERCASE; separators also drift between space and
        # underscore. Normalize both so a typed sheet still routes its own
        # diagnostic instead of falling back to every unit.
        parts = [part for part in re.split(r"[\s_-]+", sheet.strip()) if part]
        if not parts:
            return False
        needle = r"[\s_-]+".join(re.escape(part) for part in parts)
        return bool(
            re.search(
                rf"(?<![A-Za-z0-9_-]){needle}(?![A-Za-z0-9_-])",
                text,
                re.IGNORECASE,
            )
        )

    for pin, unit_id in (pin_to_unit or {}).items():
        if mentions(f"{pin[0]}.{pin[1]}"):
            selected.add(unit_id)
    for ref, unit_id in (ref_to_unit or {}).items():
        if mentions_ref(ref):
            selected.add(unit_id)
    for ref, unit_ids in (ref_to_unit_ids or {}).items():
        if mentions_ref(ref):
            selected.update(unit_ids)
    for unit in units:
        if unit.sheet and mentions_sheet(unit.sheet):
            selected.add(unit.unit_id)
    if not selected:
        return tuple(unit.unit_id for unit in units)
    return tuple(unit.unit_id for unit in units if unit.unit_id in selected)


def unit_candidate_fingerprint(unit: StageWorkUnit, payload: object) -> str:
    """Identify a proposal's construction, including malformed trials before repair."""

    def encode(value: object) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def rows(key: str) -> list:
        if key not in payload:
            return []
        value = payload[key]
        return list(value) if isinstance(value, (list, tuple)) else [value]

    def row_shape(row: object, schema, *, exclude: set[str]) -> object:
        try:
            return schema.model_validate(row).model_dump(
                mode="json", exclude=exclude, exclude_none=True,
            )
        except ValidationError:
            if isinstance(row, dict):
                return {key: value for key, value in row.items() if key not in exclude}
            return row

    if not isinstance(payload, dict):
        construction = payload
    elif unit.stage == "wiring":
        construction = sorted({encode(pin) for pin in rows("pins")})
    else:
        groups = rows("groups")
        arrays_by_group: dict[str, list[str]] = {}
        orphan_arrays = []
        for array in rows("arrays"):
            group_id = array.get("group_id") if isinstance(array, dict) else None
            if not isinstance(group_id, str):
                orphan_arrays.append(encode(array))
                continue
            shape = row_shape(array, BomArrayGroup, exclude={"group_id"})
            arrays_by_group.setdefault(group_id, []).append(encode(shape))
        parts = []
        known_groups: set[str] = set()
        for group in groups:
            group_id = group.get("id") if isinstance(group, dict) else None
            physical = row_shape(group, BomComponentGroup, exclude={"id", "datasheet", "sourcing_note"})
            if isinstance(physical, dict) and isinstance(physical.get("accessories"), (list, tuple)):
                physical["accessories"] = sorted(map(encode, physical["accessories"]))
            if isinstance(group_id, str):
                known_groups.add(group_id)
                parts.append(encode([physical, sorted(arrays_by_group.get(group_id, ()))]))
            else:
                parts.append(encode([physical, group_id]))
        orphan_arrays.extend(
            encode([group_id, sorted(shapes)])
            for group_id, shapes in arrays_by_group.items() if group_id not in known_groups
        )
        construction = {
            "parts": sorted(parts),
            "orphan_arrays": sorted(orphan_arrays),
            "substitutions": sorted({
                encode([row.get("wanted"), row.get("got")] if isinstance(row, dict) else row)
                for row in rows("substitutions")
            }),
        }
    encoded = encode([unit.stage, unit.unit_id, construction]).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_draft_fingerprint(
    *,
    stage: str,
    brief: str,
    prompt_state: dict,
    answers,
    instruction,
    stage_spec_sha256: str,
    response_contract_names: tuple[str, ...],
    units: tuple[StageWorkUnit, ...],
    extras: dict,
) -> str:
    """Fingerprint every input capable of changing a validated unit candidate."""
    basis = {
        "stage": stage,
        "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "prompt_state": prompt_state,
        "answers": list(answers or []),
        "instruction": instruction,
        "stage_spec_sha256": stage_spec_sha256,
        "response_contract_names": list(response_contract_names),
        "work_units": [asdict(unit) for unit in units],
        "extras": extras,
    }
    encoded = json.dumps(
        basis,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StageDraftStore:
    """Atomic exact-fingerprint storage for validated model-facing unit candidates."""

    SCHEMA_VERSION = 1

    def __init__(self, state_path, stage: str):
        self.stage = stage
        self.path = Path(state_path).parent / "drafts" / f"{stage}-units.json"

    def load(
        self,
        fingerprint: str,
        units: tuple[StageWorkUnit, ...],
    ) -> dict[str, dict]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return {}
        descriptors = json.loads(json.dumps([asdict(unit) for unit in units]))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != self.SCHEMA_VERSION
            or payload.get("stage") != self.stage
            or payload.get("fingerprint") != fingerprint
            or payload.get("work_units") != descriptors
            or not isinstance(payload.get("candidates"), dict)
        ):
            return {}
        known = {unit.unit_id for unit in units}
        return {
            unit_id: candidate
            for unit_id, candidate in payload["candidates"].items()
            if unit_id in known and isinstance(candidate, dict)
        }

    def save(
        self,
        fingerprint: str,
        units: tuple[StageWorkUnit, ...],
        candidates: dict[str, dict],
    ) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "stage": self.stage,
            "fingerprint": fingerprint,
            "work_units": [asdict(unit) for unit in units],
            "candidates": {
                unit.unit_id: candidates[unit.unit_id]
                for unit in units
                if unit.unit_id in candidates
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            self.path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
        )

    def delete(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
