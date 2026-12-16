"""What to do about a part that is real but out of stock.

The owner's rule (2026-09-26): a board must still get made when one or two of its parts cannot be
bought today. Three outcomes, decided here so every caller decides them the same way:

- **keep** a part the brief names by its own order code. The owner may hold stock or have a second
  source, and only they can weigh that. A person is asked when one is watching; an auto-defaulted
  run keeps the part and records the shortfall so the board is not held up by it.
- **swap** a part the pipeline chose for a class the brief named only when a reviewed equivalent
  device in the same package is in stock. Sharing a family and package alone does not establish
  compatible ratings, values or pin functions.
- **keep, with the reason**, when no such carrier exists -- and name what a different package would
  offer, because that is the choice left.

The BOM verification below keeps those discretionary stock decisions separate
from exact supplier identity, reviewed orderability, and accessory ownership.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from kicraft.parts_library.inventory import (
    CATALOG_MAX_AGE_DAYS, ExactObservation, InventoryContext, assembly_floor as default_assembly_floor,
    identity_key,
)

if TYPE_CHECKING:
    from kicraft.design.models import Architecture, BOM, BomPart
    from kicraft.design.part_identity import SupplierManufacturer

#: The two actions. `ask` is not a third action: the decision to keep is the same, and whether a
#: person is asked about it depends on the run (see ``StockDecision.asked``).
KEEP = "keep"
SWAP = "swap"


@dataclass(frozen=True)
class StockDecision:
    """What to do about one out-of-stock part, and the sentence that explains it."""

    action: str
    named_in_brief: bool
    #: True when a person should be the one to decide: the brief named the part, so it is theirs.
    asked: bool
    #: The reviewed carrier to use instead, when the action is `swap`.
    alternative: object | None
    reason: str


def _identity_key(text: object) -> str:
    """Order codes compare on letters and digits alone: `SOP-8_L4.9` vs `SOP-8 L4.9` is one code."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").casefold())


def part_number_named(
    identity: str,
    mpn: str | None,
    named_parts: Iterable[str] = (),
    brief: str = "",
) -> bool:
    """Whether the brief calls out this part's own *order code* (not just its family).

    A brief that says "a CH32V003 development board" names a family: the pipeline is free to pick
    the variant, and its choice may be swapped. A brief that says "CH32V003J4M6" names the part,
    and that one belongs to the owner -- they may have it on the shelf.
    """
    keys = {_identity_key(identity), _identity_key(mpn)} - {""}
    if not keys:
        return False
    named = {_identity_key(name) for name in named_parts} - {""}
    if keys & named:
        return True
    text = _identity_key(brief)
    return any(key in text for key in keys) if text else False


def _footprint_leaf(footprint: object) -> str:
    """A footprint without its library prefix: the package, which is what pins depend on."""
    return str(footprint or "").partition(":")[2] or str(footprint or "")


def same_package(record, other) -> bool:
    """Whether two reviewed carriers are the same package with the same contacts.

    This checks physical compatibility only; callers must separately prove device equivalence.
    """
    return (
        _footprint_leaf(getattr(record, "footprint", "")) == _footprint_leaf(getattr(other, "footprint", ""))
        and tuple(getattr(record, "contacts", ()) or ()) == tuple(getattr(other, "contacts", ()) or ())
        and bool(getattr(record, "contacts", ()) or ())
    )


def swap_candidates(
    family: str,
    identity: str,
    *,
    in_stock: Callable[[object], bool],
    inventory: Iterable[object] | None = None,
) -> tuple[object, ...]:
    """In-stock reviewed carriers of ``family`` that share ``identity``'s package.

    A common family and footprint do not prove interchangeable devices. Only explicit reviewed
    order-code equivalence or a record's reviewed same-device/package/grade relation is accepted.
    """
    from kicraft.design.part_identity import (
        reviewed_identity_for_order_code, reviewed_inventory, reviewed_part,
    )

    key = str(family or "").strip().casefold()
    current = reviewed_part(identity)
    if not key or current is None:
        return ()
    rows = inventory if inventory is not None else reviewed_inventory()
    out = []
    for candidate in rows:
        if not getattr(candidate, "is_portable_candidate", False):
            continue
        if str(getattr(candidate, "family", "")).strip().casefold() != key:
            continue
        if getattr(candidate, "identity", "") == getattr(current, "identity", ""):
            continue
        if not same_package(current, candidate):
            continue
        current_id = str(getattr(current, "identity", "")).strip().casefold()
        candidate_id = str(getattr(candidate, "identity", "")).strip().casefold()
        current_limits = getattr(current, "operating_limits", {}) or {}
        candidate_limits = getattr(candidate, "operating_limits", {}) or {}
        equivalent = (
            reviewed_identity_for_order_code(current_id) == reviewed_identity_for_order_code(candidate_id)
            or str(current_limits.get("same_device_package_grade_as", "")).casefold() == candidate_id
            or str(candidate_limits.get("same_device_package_grade_as", "")).casefold() == current_id
        )
        if not equivalent:
            continue
        if in_stock(candidate):
            out.append(candidate)
    return tuple(sorted(out, key=lambda row: str(getattr(row, "identity", ""))))


def family_variants(family: str, identity: str) -> tuple[object, ...]:
    """Other reviewed carriers of the family in a different package."""
    from kicraft.design.part_identity import reviewed_inventory, reviewed_part

    key = str(family or "").strip().casefold()
    current = reviewed_part(identity)
    if not key:
        return ()
    return tuple(
        sorted(
            (
                row
                for row in reviewed_inventory()
                if str(getattr(row, "family", "")).strip().casefold() == key
                and getattr(row, "identity", "") != getattr(current, "identity", "")
                and (current is None or not same_package(current, row))
            ),
            key=lambda row: str(getattr(row, "identity", "")),
        )
    )


def stock_questions(
    parts: Iterable[object],
    *,
    named_parts: Iterable[str] = (),
    brief: str = "",
    stock: Callable[[str, object], tuple[bool, str]] | None = None,
    observations: Mapping[str, tuple[dict | None, dict | None]] | None = None,
    assembly_floor: int | None = None,
    retail_floor: int | None = None,
    catalog_age_days: float | None = None,
    limit: int = 2,
) -> list[dict]:
    """The pipeline's own question for a part the brief names that cannot be bought today.

    Only a part the brief calls out by its own order code is asked about: it is the owner's part,
    so they decide between keeping it (their own stock, a second source, a wait) and taking an
    in-stock variation this board can accept unchanged. Unnamed parts are the pipeline's own choice
    and never need an answer -- they are swapped or kept by :func:`decide`.

    Consume the sourcing pass's observations, never query a supplier here.
    Missing, stale or contradictory readings are not proof a named order is
    short. The part does not change unless the owner makes a new design choice.
    """
    if limit <= 0 or (stock is None and not observations):
        return []
    observations = observations or {}
    named_parts = tuple(named_parts)
    named_codes = {name.strip().upper() for name in named_parts}
    if assembly_floor is None:
        assembly_floor = default_assembly_floor()
    if retail_floor is None:
        from kicraft.parts_library.lcsc_retail import retail_floor as default_retail_floor

        retail_floor = default_retail_floor()

    def observed_stock(code: str, order_mpn: str | None) -> tuple[bool, str]:
        assembly, retail = observations.get(code, (None, None))
        evidence = ExactObservation(assembly, retail)
        if not identity_key(order_mpn) or evidence.identity_conflict(code, order_mpn):
            return True, ""
        if (
            assembly is not None and catalog_age_days is not None
            and 0 <= catalog_age_days <= CATALOG_MAX_AGE_DAYS
            and assembly.get("stock") is not None and assembly["stock"] < assembly_floor
        ):
            return False, f"listed with only {assembly['stock']} in JLCPCB assembly stock (< {assembly_floor})"
        if retail is not None and evidence.proves_retail_order(code, order_mpn):
            if retail["stock"] < max(retail["min_buy"], retail_floor):
                return False, (
                    f"out of stock at the lcsc.com retail storefront ({retail['stock']} available, "
                    f"min buy {retail['min_buy']})"
                )
        return True, ""

    def stocked_alternative(code, record):
        if stock is not None:
            return stock(code, record)[0]
        assembly, retail = observations.get(code, (None, None))
        return bool(
            assembly and retail and catalog_age_days is not None
            and 0 <= catalog_age_days <= CATALOG_MAX_AGE_DAYS
            and identity_key(assembly.get("model")) == identity_key(record.identity)
            and ExactObservation(assembly, retail).proves_retail_order(code, record.identity)
            and assembly["stock"] >= assembly_floor
            and retail["stock"] >= max(retail["min_buy"], retail_floor)
        )

    out: list[dict] = []
    asked_codes: set[str] = set()
    for part in parts:
        row = part if isinstance(part, Mapping) else vars(part)
        if row.get("assembly") is False:
            continue
        selected = _pinned_lcsc(row).strip().upper()
        if stock is None and selected not in observations:
            continue  # No selected order was observed for this BOM row.
        record = _reviewed_record_for(row)
        reviewed = str(getattr(record, "lcsc", None) or "").strip().upper()
        if selected and reviewed and selected != reviewed:
            continue  # The exact-order validator owns the identity conflict.
        cid = selected or reviewed
        if not cid or cid in asked_codes:
            continue
        if stock is None:
            assembly, retail = observations.get(cid, (None, None))
            if assembly is None and retail is None:
                continue
            identity = str(
                row.get("mpn") or getattr(record, "identity", None)
                or (assembly or {}).get("model") or (retail or {}).get("product_model") or ""
            ).strip()
        else:
            identity = str(row.get("mpn") or row.get("value") or "").strip()
        if not identity or not (
            part_number_named(identity, row.get("mpn"), named_parts, brief)
            or cid in named_codes or re.search(rf"\b{re.escape(cid)}\b", brief, re.IGNORECASE)
        ):
            continue
        ok, shortfall = stock(cid, record) if stock is not None else observed_stock(cid, identity)
        if ok:
            continue
        asked_codes.add(cid)
        # Only explicitly equivalent devices can replace this part without a design change.
        options = [f"Keep {identity} as designed"]
        if record is not None:
            for candidate in swap_candidates(
                str(getattr(record, "family", "") or ""),
                str(getattr(record, "identity", "") or identity),
                in_stock=lambda row2: stocked_alternative(str(getattr(row2, "lcsc", "") or ""), row2),
            )[:limit]:
                options.append(
                    f"Use {getattr(candidate, 'identity', '')} "
                    f"(LCSC {getattr(candidate, 'lcsc', '')}, in stock)"
                )
            for variant in family_variants(
                str(getattr(record, "family", "") or ""),
                str(getattr(record, "identity", "") or identity),
            )[:limit]:
                cid2 = str(getattr(variant, "lcsc", "") or "")
                if cid2 and stocked_alternative(cid2, variant):
                    options.append(
                        f"Change the design to {getattr(variant, 'identity', '')} "
                        f"(LCSC {cid2}) — a different package, so the design is opened again"
                    )
        options.append("Stop and let me supply or choose the part myself")
        out.append(
            {
                "text": (
                    f"{identity} (LCSC {cid}) is {shortfall}. The brief names this part, so it is "
                    "kept unless you say otherwise — do you want to build with it anyway, or "
                    "change it to something in stock?"
                ),
                "stage": "bom",
                "blocking": True,
                "material": True,
                "options": options[:4],
            }
        )
        if len(out) >= limit:
            break
    return out


def _pinned_lcsc(row: Mapping) -> str:
    """The C# a part pins in its sourcing note, if any."""
    from kicraft.design.synthesis.fab_export import extract_lcsc_pin

    return str(row.get("lcsc") or extract_lcsc_pin(str(row.get("sourcing_note") or "")) or "")


def _reviewed_record_for(row: Mapping):
    """The reviewed carrier a BOM row describes, or None."""
    from kicraft.design.part_identity import physical_inventory_record, reviewed_part

    record = physical_inventory_record(
        mpn=row.get("mpn"), symbol=row.get("symbol"), footprint=row.get("footprint")
    )
    if record is None:
        bundle = str(row.get("symbol") or "").partition(":")[0]
        if bundle:
            record = reviewed_part(bundle)
    return record


def decide(
    *,
    identity: str,
    mpn: str | None,
    family: str,
    shortfall: str,
    named_parts: Iterable[str] = (),
    brief: str = "",
    in_stock: Callable[[object], bool] = lambda _part: True,
    allow_swap: bool = True,
) -> StockDecision:
    """The keep-or-swap decision for one part, with the sentence that explains it.

    ``shortfall`` is the reading in plain words ("out of stock at the lcsc.com retail storefront
    (0 available, min buy 5)") and lands in the reason unchanged, so the record says what was
    measured rather than that something went wrong.
    """
    named = part_number_named(identity, mpn, named_parts, brief)
    if named:
        return StockDecision(
            action=KEEP,
            named_in_brief=True,
            asked=True,
            alternative=None,
            reason=(
                f"{identity} ({mpn or identity}) is {shortfall}; the brief names this part, so it is "
                "kept — source it separately or say the word and it becomes an in-stock variation"
            ),
        )
    if not allow_swap:
        return StockDecision(
            action=KEEP, named_in_brief=False, asked=False, alternative=None,
            reason=f"{identity} ({mpn or identity}) is {shortfall}; the exact order is retained",
        )
    alternatives = swap_candidates(family, identity, in_stock=in_stock)
    if alternatives:
        chosen = alternatives[0]
        return StockDecision(
            action=SWAP,
            named_in_brief=False,
            asked=False,
            alternative=chosen,
            reason=(
                f"{identity} ({mpn or identity}) is {shortfall}; the pipeline chose it for the "
                f"class the brief names, so {getattr(chosen, 'identity', '')} — the same package, "
                "in stock — takes its place (defaulted)"
            ),
        )
    variants = family_variants(family, identity)
    detail = (
        "; other reviewed variants of this family exist but in different packages "
        f"({', '.join(str(getattr(row, 'identity', '')) for row in variants)}), which changes the "
        "pins and is a design decision"
        if variants
        else "; the library holds no other reviewed variant in a different package"
    )
    return StockDecision(
        action=KEEP,
        named_in_brief=False,
        asked=False,
        alternative=None,
        reason=(
            f"{identity} ({mpn or identity}) is {shortfall} and the pipeline chose it for a class "
            f"the brief names, but no in-stock reviewed equivalent shares its package{detail}"
        ),
    )


def validate_bom_accessories(
    bom: BOM, architecture: Architecture | None, *, inventory: InventoryContext | None = None,
    strict: Collection[str] = (),
) -> tuple[list[str], list[dict]]:
    """Qualify non-PCB purchases and retain the lowerer's required accessories.

    Quantities are per owner, and catalog identity must match exactly: a shunt
    cannot be inferred from the header's MPN or silently disappear from its BOM.
    """
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.part_identity import reviewed_accessory

    if inventory is None:
        with InventoryContext().session() as inventory:
            return validate_bom_accessories(bom, architecture, inventory=inventory, strict=strict)
    requirements = {row.id: row for row in (getattr(architecture, "requirements", ()) or ())}
    errors: list[str] = []
    totals: dict[tuple[str, str], int] = {}
    owners: dict[tuple[str, str], list[dict]] = {}
    expansions = {}
    unlowerable = {}
    for requirement in requirements.values():
        try:
            artifact = lower_requirement(requirement)
        except (TypeError, ValueError) as exc:
            unlowerable[requirement.id] = str(exc)
            continue  # Other construction diagnostics own an unlowerable requirement.
        expansions[requirement.id] = artifact
        if artifact is None:
            continue
        for group in artifact.groups:
            if not group.accessories:
                continue
            matches = [
                part for part in bom.parts
                if part.resolution_source == "lowerer"
                and part.resolution_id == artifact.lowerer_id
                and part.lowering_requirement_id == requirement.id
                and part.lowering_role == group.role
                and part.mpn == group.mpn
                and part.symbol == group.symbol
                and part.footprint == group.footprint
            ]
            if len(matches) != group.quantity:
                errors.append(
                    f"{requirement.id}: required accessory-bearing {group.role} owners "
                    f"expected {group.quantity}, found {len(matches)}"
                )
    for part in bom.parts:
        accessories = tuple(part.accessories)
        if part.resolution_source == "lowerer" and part.lowering_requirement_id in requirements:
            if part.lowering_requirement_id in unlowerable:
                errors.append(
                    f"{part.ref}: cannot verify accessory ownership: "
                    f"{unlowerable[part.lowering_requirement_id]}"
                )
                continue
            artifact = expansions[part.lowering_requirement_id]
            if artifact is not None and artifact.lowerer_id == part.resolution_id:
                group = next((g for g in artifact.groups if g.role == part.lowering_role), None)
                if group is not None and tuple(group.accessories) != accessories:
                    errors.append(f"{part.ref}: required lowerer accessories do not match the BOM")
        for index, item in enumerate(accessories, 1):
            key = (item.lcsc.strip().upper(), identity_key(item.mpn))
            if not re.fullmatch(r"C[1-9]\d*", key[0]):
                errors.append(f"{part.ref}: invalid accessory LCSC code {item.lcsc!r}")
                continue
            totals[key] = totals.get(key, 0) + item.quantity
            owners.setdefault(key, []).append({
                "accessory_id": f"{part.ref}:A{index}", "owner_ref": part.ref,
                "quantity": item.quantity,
            })
    receipt: list[dict] = []
    for (lcsc, mpn), quantity in totals.items():
        evidence = inventory.exact(lcsc)
        row = evidence.assembly
        if row is None or identity_key(row.get("model")) != mpn:
            errors.append(f"{lcsc} ({mpn}): accessory is absent or has a different catalog MPN")
            continue
        stock = row.get("stock") or 0
        if stock < quantity:
            errors.append(f"{lcsc} ({mpn}): accessory stock {stock} is below quantity {quantity}")
            continue
        if conflict := evidence.identity_conflict(lcsc, mpn):
            errors.append(f"{lcsc} ({mpn}): accessory {conflict}")
            continue
        if any(owner["owner_ref"] in strict for owner in owners[(lcsc, mpn)]):
            reviewed = reviewed_accessory(lcsc)
            if (
                reviewed is None or reviewed.mpn != row["model"]
                or not _reviewed_identity_matches(evidence, lcsc, mpn, reviewed.manufacturer)
                or evidence.retail["manufacturer"] != reviewed.manufacturer.retail
            ):
                errors.append(f"{lcsc}: unverified accessory supplier identity or stale evidence")
                continue
            if not _reviewed_stock_available(evidence, inventory, quantity=quantity):
                errors.append(f"{lcsc}: insufficient stock for required accessory")
                continue
        retail = evidence.retail or {}
        receipt.append({
            "kind": "accessory", "exact_lcsc": lcsc, "catalog_mpn": row["model"],
            "quantity": quantity, "stock": stock, "owners": owners[(lcsc, mpn)],
            "retail_stock": retail.get("stock"), "retail_min_buy": retail.get("min_buy"),
        })
    return errors, receipt


def _reviewed_identity_matches(
    evidence: ExactObservation, code: str, mpn: str, manufacturer: SupplierManufacturer | None
) -> bool:
    assembly, retail = evidence.assembly, evidence.retail
    return bool(
        manufacturer and assembly and retail
        and identity_key(assembly.get("model")) == identity_key(mpn)
        and assembly.get("brand") == manufacturer.assembly
        and retail.get("product_code") == code
        and retail.get("product_model") == assembly["model"]
        and identity_key(retail.get("manufacturer")) == identity_key(manufacturer.retail)
    )


def _reviewed_stock_available(
    evidence: ExactObservation, inventory: InventoryContext, *, quantity: int = 0
) -> bool:
    assembly, retail = evidence.assembly, evidence.retail
    return bool(
        assembly and retail
        and assembly["stock"] >= max(inventory.assembly_floor, quantity)
        and retail["stock"] >= max(inventory.retail_floor, retail["min_buy"], quantity)
    )


def material_stock(observations: dict) -> dict:
    """Keep the entire observation except the separately verified sampling time."""
    return {
        code: (assembly, {k: v for k, v in retail.items() if k != "checked_at"} if retail else retail)
        for code, (assembly, retail) in observations.items()
    }


def _sampling_time(value):
    if not isinstance(value, str):
        return None
    try:
        sample = datetime.fromisoformat(value)
    except ValueError:
        return None
    return sample if sample.tzinfo is not None else None


def _same_or_renewed(before, after, timestamp):
    if before == after:
        return True
    if not isinstance(before, dict) or not isinstance(after, dict) or before.keys() != after.keys():
        return False
    if any(value != after[key] for key, value in before.items() if key != timestamp):
        return False
    earlier, later = _sampling_time(before.get(timestamp)), _sampling_time(after.get(timestamp))
    return earlier is not None and later is not None and earlier < later


def _observation_renewed(old, assembly, retail):
    return (
        isinstance(old, list) and len(old) == 2 and old[0] == assembly
        and _same_or_renewed(old[1], retail, "checked_at")
    )


def sourcing_renewed(before, after):
    """Compare a previously accepted receipt to a freshly validated one.

    Every field must match, except that supplier sampling times may advance.
    Retain both copies of the timestamps as audit evidence; neither can regress.
    """
    if not isinstance(before, dict) or not isinstance(after, dict) or before.keys() != after.keys():
        return False
    if any(value != after[key] for key, value in before.items() if key not in ("parts", "observations")):
        return False
    parts, stock = before.get("parts"), before.get("observations")
    return (
        isinstance(parts, list) and len(parts) == len(after["parts"])
        and all(_same_or_renewed(a, b, "retail_checked_at") for a, b in zip(parts, after["parts"], strict=True))
        and isinstance(stock, dict) and stock.keys() == after["observations"].keys()
        and all(
            _observation_renewed(stock[code], assembly, retail)
            for code, (assembly, retail) in after["observations"].items()
        )
    )


def stock_regressed(before, after):
    """Do not recommit an already approved design with a rolled-back reading."""
    if not isinstance(before, dict):
        return False
    for code, (_, retail) in after.items():
        old = before.get(code)
        if not (retail and isinstance(old, list) and len(old) == 2 and isinstance(old[1], dict)):
            continue
        earlier = _sampling_time(old[1].get("checked_at"))
        later = _sampling_time(retail.get("checked_at"))
        if earlier is not None and later is not None and earlier > later:
            return True
    return False


@dataclass(frozen=True)
class SourcingAssessment:
    bom: BOM
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    receipts: tuple[dict, ...]
    stock: dict[str, tuple[dict | None, dict | None]]
    inventory: dict


def verify_bom_sourcing(
    bom: BOM, architecture: Architecture | None, root: Path, *,
    strict: bool | Collection[str] = False,
    inventory: InventoryContext | None = None,
    named_parts: Iterable[str] = (), brief: str = "",
    approved_non_purchase: Callable[[BomPart], bool] | None = None,
    manifest_lookup=None, alternate_ids: dict[str, list[str]] | None = None,
) -> SourcingAssessment:
    """Verify merged procurement without editing the caller's graph.

    The caller adopts the projected BOM only after every gate accepts it.
    Strict refs must retain their reviewed order and physical pair and prove
    exact stock in both inventories. Other refs—including novel ones—must
    meet normal sourcing policy without being mistaken for reviewed parts.
    """
    from kicraft.design.cli_app import (
        _check_passive_array_mismatch, _resolve_bom_mpn_sourcing, _unresolved_lcsc,
    )
    from kicraft.parts_library.loader import PartManifestLookup
    from kicraft.design.part_identity import (
        order_mpn, physical_inventory_record, reviewed_supplier_manufacturer,
    )

    strict_refs = (
        frozenset(part.ref for part in bom.parts) if strict is True else frozenset(strict or ())
    )
    candidate = bom.model_copy(deep=True)
    strict_orders = {}
    errors = []
    for part in candidate.parts:
        if part.ref not in strict_refs:
            continue
        if not part.assembly and approved_non_purchase is not None and approved_non_purchase(part):
            continue
        mpn = order_mpn(part)
        record = physical_inventory_record(mpn=mpn, symbol=part.symbol, footprint=part.footprint)
        if (
            not part.assembly or record is None or not record.lcsc
            or (record.symbol, record.footprint) != (part.symbol, part.footprint)
            or (part.lcsc is not None and part.lcsc != record.lcsc)
        ):
            errors.append(f"{part.ref}: sourcing changed or lost {mpn} identity")
            continue
        strict_orders[part.ref] = (mpn or record.identity, record.lcsc)
        part.lcsc = record.lcsc

    receipts: list[dict] = []
    manifest_lookup = manifest_lookup or PartManifestLookup(root)
    with (inventory or InventoryContext()).session() as inventory:
        errors.extend(_unresolved_lcsc(candidate, root, manifest_lookup=manifest_lookup, inventory=inventory))
        sourcing_errors, warnings = _resolve_bom_mpn_sourcing(
            candidate, root, receipts, named_parts=named_parts, brief=brief,
            manifest_lookup=manifest_lookup, alternate_ids=alternate_ids,
            inventory=inventory, verify_identity=True,
        )
        errors.extend(sourcing_errors)
        errors.extend(
            f"9.28: {error}" for error in _check_passive_array_mismatch(
                candidate, root, manifest_lookup=manifest_lookup, inventory=inventory,
            )
        )
        accessory_errors, accessories = validate_bom_accessories(
            candidate, architecture, inventory=inventory, strict=strict_refs,
        )
        errors.extend(accessory_errors)
        age = inventory.catalog_age_days
        if strict_refs and (age is None or not 0 <= age <= CATALOG_MAX_AGE_DAYS):
            errors.append("missing or stale assembly inventory")
        by_ref = {row["ref"]: row for row in receipts}
        for ref, (mpn, code) in strict_orders.items():
            manufacturer = reviewed_supplier_manufacturer(code)
            evidence = inventory.exact(code)
            if not _reviewed_identity_matches(evidence, code, mpn, manufacturer):
                errors.append(f"{ref}: unverified supplier identity or stale evidence for {code}")
                continue
            assembly, retail = evidence.assembly, evidence.retail
            if not _reviewed_stock_available(evidence, inventory):
                errors.append(f"{mpn} ({code}): insufficient stock "
                              f"(assembly {assembly['stock']}, retail {retail['stock']})")
                continue
            receipt = by_ref.get(ref, {})
            if (
                receipt.get("verdict") != "pass"
                or receipt.get("exact_lcsc") != code
                or receipt.get("catalog_mpn") != assembly["model"]
            ):
                errors.append(f"{ref}: missing exact sourcing evidence for {code}")
        receipts.extend(accessories)
        codes = {row["exact_lcsc"] for row in receipts if "exact_lcsc" in row}
        codes.update(code for _, code in strict_orders.values())
        codes.update(
            code for p in candidate.parts for item in p.accessories
            if re.fullmatch(r"C[1-9]\d*", code := item.lcsc.strip().upper())
        )
        observations = {}
        for code in sorted(codes):
            evidence = inventory.exact(code)
            observations[code] = (evidence.assembly, evidence.retail)
        provenance = {
            **inventory.catalog_provenance,
            "as_of": inventory.as_of,
            "assembly_floor": inventory.assembly_floor,
            "retail_floor": inventory.retail_floor,
        }
    return SourcingAssessment(
        candidate, tuple(errors), tuple(warnings), tuple(receipts), observations, provenance,
    )
