"""`kicraft` — deterministic helpers used by the portable KiCraft Agent Skill.

The skill at ``.agents/skills/kicraft/`` drives the LLM-authored conversation;
this CLI handles the deterministic side: validating a state file,
listing reusable leaves the skill can show to the model, and emitting
the KiCad project once all five stages are complete.

Subcommands:

- ``validate STATE.json`` -- load through ``ConversationState`` and, if
  the architecture slot is present and the leaf library is non-empty,
  also run the library interface check.
- ``list-leaves`` -- print the "Available leaves" block the architecture
  stage used to inject. The skill pastes this into its context before
  asking the model to fill the architecture slot.
- ``synthesize STATE.json OUT_DIR [--smoke]`` -- run the mechanical
  synthesizer. Wraps ``kicraft.design.synthesize.run``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from kicraft.build_outcome import REVIEW_REQUIRED_RC, USB_REVIEW_WARNING, review_archive_notice
from kicraft.cli import artifact_paths
from kicraft.fsutil import atomic_write_text
from kicraft.parts_library import jlcparts, lcsc_retail

# Pure candidate predicates, imported directly (not via the swappable
# `jlcparts` module attribute): no I/O, so tests never need to fake them.
from kicraft.parts_library.jlcparts import (
    chip_value_matches,
    is_multi_element_array,
    passive_keyword,
)
from kicraft.parts_library.loader import PartManifestLookup

from .library import (
    ArchitectureLibraryError,
    _format_available_leaves_block,
    _format_available_parts_block,
    _load_library_leaves,
    _load_library_parts,
    _validate_library_picks,
    search_library_parts,
)
from .models import (
    Architecture,
    BOM,
    ChatMsg,
    ConversationState,
    FunctionalSpec,
    IntentSlot,
    PcbError,
    PcbViolation,
    Question,
    ReviewFinding,
    StageStatus,
    Substitution,
)
from .stage_state import invalidate_downstream, stage_done

from .synthesize import SynthesisInputError, run as run_synth
from .synthesis.fab_export import extract_lcsc_pin
from .synthesis.symbol_library import search_symbols
from .synthesis.footprint_library import (
    FootprintNotFoundError,
    load_footprint_file,
    lookup_footprint,
    search_footprints,
)
from .advisories import advisory_line, recorded_advisory_codes
from .synthesis.board_features import extract_board_features, has_prototyping_area
from .synthesis.form_factor import extract_form_factor
from .synthesis.symbol_pinout import SymbolNotFoundError, canonical_symbol_id, lookup_pins
from .synthesis.parts_lookup import (
    LibraryNotFoundError,
    resolve_footprint_library_path,
)
from .synthesis.validation import (
    CheckResult,
    SynthesisValidationError,
    bridge_duplicate_pins,
    check_breakout_connectivity,
    check_every_block_has_sheet,
    check_fs_connections_mapped,
    check_capacitor_polarity_consistency,
    check_sheet_connector_edge_conflicts,
    check_bom_parts_reference_architecture_sheets,
    check_bom_size,
    check_named_part_substitutions,
    check_family_wiring_contracts,
    check_inter_sheet_nets_realized,
    check_mcu_programming_access,
    check_mcu_programming_path,
    check_mount_type_consistency,
    check_net_coverage,
    check_no_dangling_signal_nets,
    check_pin_existence,
    check_power_pin_polarity,
    check_regulator_feedback_vout,
    check_repeated_block_coverage,
    check_rf_feed_isolation,
    check_sheets_have_parts,
    check_single_net_per_pin,
    check_spec_named_mpn_substitutions,
    check_two_terminal_self_short,
    check_typed_led_current_paths,
    check_reviewed_analog_input_ranges,
    check_reviewed_device_support_networks,
    check_reviewed_i2c_address_assignments,
    check_reviewed_input_operating_ranges,
    check_reviewed_power_transfer,
    check_typed_passive_crossover_values,
    check_reviewed_constant_current_led_feedback,
    check_requirement_physical_realization,
    reconcile_inter_sheet_nets,
    split_cross_sheet_connections,
)
from kicraft.parts_library import Maturity
from kicraft.parts_library import mpn_cache
from kicraft.parts_library.query_log import record as _log_query

# `placement` is deterministic (user placement rules, no LLM); committing it
# invalidates nothing upstream and merely requires a rebuild to take effect.
KNOWN_STAGES = ("intent", "functional_spec", "architecture", "bom", "wiring", "placement")


_SAFE_STEM_RE = re.compile(r"[^A-Z0-9_]")


def _default_archive_root() -> Path:
    return Path.home() / ".kicraft" / "sessions"


def _utc_compact_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _identity_tokens(name: str) -> set[str]:
    # These are connector contact terms, not hardware substitutions. Keep
    # dimensions intact: splitting 2.77 into "2" and "77" loses pitch evidence.
    contacts = {"female": "socket", "male": "pins", "pin": "pins"}
    return {contacts.get(token, token) for token in re.split(r"[^a-z0-9.]+", name.lower()) if token}


def _identity_structure(name: str) -> tuple[int, ...]:
    grid = re.search(r"(?:^|_)(\d+)x(\d+)(?=$|_)", name, re.IGNORECASE)
    if grid:
        return tuple(int(n) for n in grid.groups())
    count = re.match(r"[a-z]+[-_]?(\d+)(?=$|[_-])", name, re.IGNORECASE)
    return (int(count.group(1)),) if count else ()


def _resemble_candidates(ident: str, search_fn, limit: int = 6) -> list[str]:
    """Retrieve real catalogue matches, rank their identity evidence, then cap.

    Exact/truncated names lead, followed by represented pin layout/count,
    component family, contact type and footprint dimensions. Broad retrieval
    must not alphabetically discard the useful match before this ranking.
    """
    if limit <= 0:
        return []
    library, _, name = ident.partition(":")
    lib_fam = re.split(r"[^A-Za-z]+", library)[0] if library else ""
    name_toks = [t for t in re.split(r"[^A-Za-z0-9]+", name or ident) if len(t) > 1]
    alpha = [t for t in name_toks if not any(c.isdigit() for c in t)]
    wanted_tokens = _identity_tokens(name or ident)
    wanted_structure = _identity_structure(name or ident)
    wanted_family = re.split(r"[_\d-]", name.lower())[0]
    dimensions = {t for t in wanted_tokens if t.endswith("mm")}
    contacts = wanted_tokens & {"socket", "pins"}

    def rank(candidate: str) -> tuple:
        candidate_library, _, candidate_name = candidate.partition(":")
        tokens = _identity_tokens(candidate_name)
        return (
            -int(candidate_name.lower().startswith(name.lower()) and bool(name)),
            -int(
                bool(wanted_structure) and _identity_structure(candidate_name) == wanted_structure
            ),
            -int(bool(wanted_family) and candidate_name.lower().startswith(wanted_family)),
            -len(contacts & tokens),
            -len(dimensions & tokens),
            -int(candidate_library.lower() == library.lower()),
            -len(wanted_tokens & tokens),
            len(candidate_name),
            candidate,
        )

    queries: list[str] = []
    if lib_fam and name_toks:
        # In-library first: a bare short name ("CP") substring-matches junk
        # across libraries (Amplifier_Audio:SSM2211CP) and steers the model
        # AWAY from the right family (self-eval 2026-07-07 run_19).
        queries.append(" ".join([lib_fam] + name_toks))
    structural = re.search(r"[A-Za-z]+(?:[-_]\d+(?:x\d+)?)", name)
    if structural:
        queries.append(structural.group(0))
    if name_toks:
        queries.append(" ".join(name_toks))  # exact-ish: truncation / pin-count
    if lib_fam and alpha:
        queries.append(" ".join([lib_fam] + alpha[:2]))  # category + family word
    if library:
        # The exact claimed library, any name: when the library is real but the
        # name is invented (Package_SIP:SIP7_22.0x9.5mm), same-library options
        # beat whatever alphabetically shares the family word (Package_BGA:...).
        queries.append(library)
    if lib_fam:
        queries.append(lib_fam)  # category only
    if alpha and not library:
        queries.append(" ".join(alpha[:2]))
    candidates: set[str] = set()
    for q in dict.fromkeys(queries):
        hits = search_fn(q, limit=None)
        # Package metadata is useful for discovery, but a package name in the
        # symbol field cannot identify an IC. Cross-category suggestions need
        # an actual name-prefix match, not merely a shared description word.
        hits = [
            hit
            for hit in hits
            if not lib_fam
            or hit.partition(":")[0].lower().startswith(lib_fam.lower())
            or (name_toks and hit.partition(":")[2].lower().startswith(name_toks[0].lower()))
        ]
        candidates.update(hits)
    # A metadata-only hit in an early query is not a reason to stop retrieval:
    # connector prose can describe an unrelated debug connector, while the
    # correct row/count spelling is found by the broader catalogue query.
    prefixes = {
        hit for hit in candidates if name and hit.partition(":")[2].lower().startswith(name.lower())
    }
    if prefixes:
        candidates = prefixes
    if wanted_structure:
        structured = {
            hit
            for hit in candidates
            if _identity_structure(hit.partition(":")[2]) == wanted_structure
        }
        if structured:
            candidates = structured
    family_matches = {
        hit
        for hit in candidates
        if wanted_family and hit.partition(":")[2].lower().startswith(wanted_family)
    }
    if family_matches:
        candidates = family_matches
    if contacts:
        contact_matches = {
            hit for hit in candidates if contacts & _identity_tokens(hit.partition(":")[2])
        }
        if contact_matches:
            candidates = contact_matches
    same_library = {hit for hit in candidates if hit.partition(":")[0].lower() == library.lower()}
    if same_library:
        candidates = same_library
    # Do not pad a strong in-library match with weaker cross-library hardware
    # merely to fill the output limit (e.g. surface-mount versus through-hole).
    return sorted(candidates, key=rank)[:limit]


def _footprint_candidates(fp: str, limit: int = 6) -> list[str]:
    return _resemble_candidates(fp, search_footprints, limit)


# KiCad renamed these between the v6-era names the model's training data knows
# and the v9 stock library, and substring search cannot bridge them ("CP" is
# not a substring of "C_Polarized"). Map the exact legacy ids to their modern
# names so the rejection feedback carries the true fix instead of cross-library
# noise (self-eval 2026-07-07 run_19 burned two BOM attempts on Device:CP1 ->
# Device:CP -> exhaustion). Keys are lowercase.
_LEGACY_SYMBOL_RENAMES: dict[str, list[str]] = {
    symbol.lower(): [canonical_symbol_id(symbol)]
    for symbol in (
        "Device:CP",
        "Device:CP1",
        "Device:CP_Small",
        "Device:CP1_Small",
        "Potentiometer:Potentiometer",
    )
}


def _symbol_candidates(sym: str, limit: int = 6) -> list[str]:
    if limit <= 0:
        return []
    renamed = _LEGACY_SYMBOL_RENAMES.get((sym or "").lower())
    if renamed:
        return [
            candidate for candidate in renamed if candidate in search_symbols(candidate, limit=None)
        ][:limit]
    return _resemble_candidates(sym, search_symbols, limit)


def _candidate_hint(cands: list[str]) -> str:
    return f" -- real options: {', '.join(cands)}" if cands else ""


def _unresolved_footprints(bom, project_root: Path) -> list[str]:
    """Return BOM footprints that the synthesis loader cannot resolve and load."""
    bad: list[str] = []
    for part in bom.parts:
        fp = part.footprint or ""
        library, _, name = fp.partition(":")
        if not library or not name:
            bad.append(
                f"{part.ref}: footprint {fp!r} is not 'Library:Name'"
                + _candidate_hint(_footprint_candidates(fp))
            )
            continue
        try:
            lookup_footprint(fp, project_root=project_root)
        except (FootprintNotFoundError, ValueError) as exc:
            bad.append(
                f"{part.ref}: footprint {fp!r} is not loadable: {exc}"
                + _candidate_hint(_footprint_candidates(fp))
            )
    return bad


def _unresolved_symbols(bom, project_root: Path | None = None) -> list[str]:
    """Return BOM parts whose ``symbol`` does not resolve to a real pin inventory.

    Runs the SAME check the wiring stage-prep runs (``lookup_pins`` over each
    distinct symbol), but at BOM-commit time, so a hallucinated symbol name is
    rejected while the model still has the BOM lookup tools to fix it, instead of
    cascading into an unrecoverable wiring stage-prep failure. Empty list means
    every symbol resolves.
    """
    bad: list[str] = []
    seen: set[str] = set()
    for part in bom.parts:
        sym = part.symbol
        if sym in seen:
            continue
        seen.add(sym)
        try:
            info = lookup_pins(sym, project_root=project_root)
        except (SymbolNotFoundError, ValueError) as e:
            bad.append(
                f"{part.ref}: symbol {sym!r} did not resolve ({e})"
                + _candidate_hint(_symbol_candidates(sym))
            )
            continue
        if not info.get("pins"):
            # A RESOLVED zero-pin symbol from the Mechanical library is a
            # deliberate pin-less part (MountingHole, Fiducial, logos) --
            # nothing to wire, nothing to reject. Demanding a pin inventory
            # here burned wiring/BOM retries on every board that carried a
            # mounting hole (self-eval 2026-07-19 run_20: the same H1 offender
            # recurred across 4 of its 7 BOM retries). The check's real target
            # -- hallucinated names -- never resolves at all.
            if (sym or "").partition(":")[0] == "Mechanical":
                continue
            bad.append(f"{part.ref}: symbol {sym!r} resolved but exposes no pins")
    return bad


# Pad tokens in a .kicad_mod: quoted since the v6 s-expr format, but tolerate
# a bare token for older files. Empty numbers (NPTH/mounting) never bind nets.
_PAD_NUM_RE = re.compile(r'\(pad\s+(?:"([^"]*)"|([^\s()"]+))')
# Symbol pin types that can never carry a net, so a missing pad is harmless.
_UNWIREABLE_PIN_TYPES = {"no_connect", "free"}


def _footprint_numbered_pads(fp_id: str, project_root: Path) -> tuple[str, ...] | None:
    """Read each numbered pad primitive, retaining duplicate electrical numbers."""
    library, _, name = (fp_id or "").partition(":")
    if not library or not name:
        return None
    try:
        pretty = resolve_footprint_library_path(library, project_root=project_root)
    except LibraryNotFoundError:
        return None
    mod = pretty / f"{name}.kicad_mod"
    if not mod.is_file():
        return None
    try:
        text = mod.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return tuple(
        num
        for match in _PAD_NUM_RE.finditer(text)
        if (num := match.group(1) if match.group(1) is not None else match.group(2))
    )


def _footprint_pad_numbers(fp_id: str, project_root: Path) -> set[str] | None:
    """Distinct electrical pin numbers, or None when the footprint cannot be loaded."""
    pads = _footprint_numbered_pads(fp_id, project_root)
    return None if pads is None else set(pads)


def _symbol_footprint_pin_mismatches(bom, project_root: Path) -> list[str]:
    """§9.27 — every wireable symbol pin number must exist as a footprint pad.

    KiCad binds nets to copper by matching the symbol's pin NUMBER to the
    footprint's pad number. Generic schematic-only symbols use letters as
    their literal pin numbers (``Device:Q_NPN`` -> B/C/E, ``Device:Q_NMOS``
    -> G/D/S), which can never match a numbered footprint like SOT-23 — the
    part passes ERC (the schematic is self-consistent) yet every pad stays
    netless on the board, and netless pads produce no ratsnest, so DRC's
    unconnected gate can never see the dead copper either (KC-V8YWN8: dead
    gate-drive transistor; KC-B8NQEE: three dead LED drivers). Reject the
    pairing at BOM commit while the model still has its lookup tools.

    The footprint may expose EXTRA pads (thermal, shield, mounting) — only a
    symbol pin with no home is an error. Unresolvable symbols/footprints are
    skipped here; those belong to ``_unresolved_symbols``/``_unresolved_footprints``.
    """
    bad: list[str] = []
    pads_by_fp: dict[str, set[str] | None] = {}
    for part in bom.parts:
        sym = part.symbol or ""
        fp = part.footprint or ""
        if not sym or not fp:
            continue
        try:
            info = lookup_pins(sym, project_root=project_root)
        except (SymbolNotFoundError, ValueError):
            continue
        if fp not in pads_by_fp:
            pads_by_fp[fp] = _footprint_pad_numbers(fp, project_root)
        pads = pads_by_fp[fp]
        # None = footprint unresolvable (belongs to _unresolved_footprints).
        # An EMPTY set is a real verdict: the footprint resolved with zero
        # NUMBERED pads (plain NPTH mounting holes -- pad number ""), so ANY
        # wireable symbol pin is a mismatch. `if not pads` conflated the two
        # and let Mechanical:MountingHole_Pad + a padless MountingHole:* sail
        # through §9.27, crashing later in write_empty_pcb with
        # PadBindingError (live board 627; 2026-07-19 review §4.2).
        if pads is None:
            continue
        missing = sorted(
            {
                str(pin.get("number"))
                for pin in info.get("pins", [])
                if pin.get("number")
                and pin.get("electrical_type") not in _UNWIREABLE_PIN_TYPES
                and str(pin.get("number")) not in pads
            }
        )
        if missing:
            bad.append(
                f"{part.ref}: symbol {sym!r} pin number(s) "
                f"{', '.join(missing)} have no matching pad on footprint "
                f"{fp!r} (pads: {', '.join(sorted(pads)) or '<none numbered>'}); "
                "nets wired to "
                "those pins would become invisible dead copper on the board "
                "-- pick a symbol whose pin NUMBERS match the footprint's "
                "pads (a numbered variant or a vendored part), or the "
                "matching footprint for this symbol"
            )
    return bad


def _retail_manifest_identity_verified(manifest, part_mpn: str | None = None) -> bool:
    """Prove a catalog-missing bundle's exact identity, not assembly availability.

    The pruned JLC dump is assembly inventory, not an exhaustive list of real
    LCSC ordering codes. Only the distributor's matching code AND MPN can
    establish an absent identity; a stock count, outage or manifest alone cannot.
    """
    cid = str((manifest.sourcing or {}).get("lcsc") or "").strip().upper()
    mpn = str(manifest.mpn or "").strip()
    if part_mpn and part_mpn.strip().casefold() != mpn.casefold():
        return False
    if not cid or not mpn or not lcsc_retail.enabled():
        return False
    try:
        info = lcsc_retail.stock(cid)
    except lcsc_retail.RetailUnavailable:
        return False
    return (
        str(info.get("product_code") or "").strip().upper() == cid
        and str(info.get("product_model") or "").strip().casefold() == mpn.casefold()
    )


def _unresolved_lcsc(
    bom, project_root: Path, *, manifest_lookup: PartManifestLookup | None = None
) -> list[str]:
    """Return library claims with no catalog or matching distributor identity.

    Existence and stock are separate decisions. A real bundle absent from the
    assembly snapshot may be verified at its distributor, without inventing
    JLC assembly inventory; subsequent sourcing checks retain that distinction.
    """
    if not jlcparts.available():
        return []  # can't verify — don't block
    manifest_lookup = manifest_lookup or PartManifestLookup(project_root)
    bad: list[str] = []
    for part in bom.parts or []:
        # Resolve the library name from the symbol or footprint prefix.
        lib = _lib_prefix(part.symbol) or _lib_prefix(part.footprint or "")
        if not lib:
            continue
        man = manifest_lookup.get(lib)
        if not man:
            continue
        lcsc = (man.sourcing or {}).get("lcsc")
        if not lcsc:
            continue
        if not jlcparts.lcsc_exists(lcsc) and not _retail_manifest_identity_verified(man, part.mpn):
            bad.append(
                f"{part.ref}: library '{lib}' claims LCSC {lcsc} "
                f"which has neither an offline catalog entry nor verified distributor identity"
            )
    return bad


# A C-number smuggled in prose ("LCSC C8678", "use C9864") is an explicit pin;
# fab_export.extract_lcsc_pin is the ONE definition (also the fab BOM readback),
# and it excludes package-size tokens like C0603 that are not part numbers.
# Reject parts the offline snapshot already shows nearly dry: a listing with
# only a handful of units in the (weeks-old) dump is routinely delisted by the
# time anyone orders. 100 matches the retail floor (lcsc_retail._RETAIL_FLOOR)
# so JLC-assembly and storefront thresholds agree. Overridable per-host via
# KICRAFT_BOM_STOCK_FLOOR (0 disables the floor; realness is still enforced).
_BOM_STOCK_FLOOR = 100
# How many candidates per MPN/keyword get a live lcsc.com retail check before
# the walk gives up (each miss is one storefront hit; TTL-cached after that).
# The kw cap is deeper: generic-passive searches carry more near-miss rows
# and common values can be retail-dry several candidates deep (KC-8XZS9Q's
# "10k 0603" had its first retail-stocked single at position 5).
_RETAIL_WALK_CAP_MPN = 4
_RETAIL_WALK_CAP_KW = 8
# The daily refresh timer plus one day of slack; an older dump means the
# JLC-side stock verdicts below are guesses, so say so.
_DUMP_AGE_WARN_DAYS = 8


def _bom_stock_floor() -> int:
    """JLC-assembly stock floor for BOM picks, env-overridable (0 disables the
    floor). The §9.26 commit gate AND the part-selection tools (lookup_lcsc_id)
    read this same value, so a part the model is allowed to pick is a part the
    gate will accept — no adopt-then-reject retry."""
    try:
        return int(os.environ.get("KICRAFT_BOM_STOCK_FLOOR", "") or _BOM_STOCK_FLOOR)
    except ValueError:
        return _BOM_STOCK_FLOOR


def _is_single_passive_footprint(fp: str) -> bool:
    """True for a 2-pad single R/C/L, NOT an array/network footprint.

    Restricts the §9.28 array check to standard single-passive footprints so
    it never touches ICs, connectors, or array-named footprints.
    """
    lib = fp.split(":")[0] if ":" in fp else ""
    leaf = fp.split(":")[1] if ":" in fp else fp
    if lib not in ("Resistor_SMD", "Capacitor_SMD", "Inductor_SMD"):
        return False
    return not re.search(r"array|network|x\d", leaf, re.IGNORECASE)

def _assembled_chip_rc(part) -> bool:
    fp = part.footprint or ""
    return (getattr(part, "assembly", True)
            and fp.split(":", 1)[0] in ("Resistor_SMD", "Capacitor_SMD")
            and _is_single_passive_footprint(fp))


_CHIP_VOLTS = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*V\b", re.IGNORECASE)
_CHIP_POWER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(m?W)\b", re.IGNORECASE)
_CHIP_DIELECTRIC = re.compile(r"\b(?:X[57]R|C0G|NP0|Y5V)\b", re.IGNORECASE)
_CHIP_TOLERANCE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%")
_CATALOG_TOLERANCE = re.compile(r"(?:±|\+\s*-)\s*(\d+(?:\.\d+)?)\s*%")


def _generic_chip_compatible(part, candidate: dict) -> bool:
    """Require the catalog package and any explicit value qualifiers."""
    leaf = (part.footprint or "").split(":", 1)[-1]
    size = re.search(r"_(\d{3,4})(?:_|$)", leaf)
    if not size or str(candidate.get("package") or "").strip() != size.group(1):
        return False
    description = str(candidate.get("description") or "")
    requested = part.value or ""
    if volts := _CHIP_VOLTS.findall(requested):
        if max(map(float, _CHIP_VOLTS.findall(description)), default=0) < max(map(float, volts)):
            return False
    if power := _CHIP_POWER.findall(requested):
        def watts(ratings):
            return max(
                (float(n) * (0.001 if unit.lower() == "mw" else 1.0) for n, unit in ratings),
                default=0,
            )

        if watts(_CHIP_POWER.findall(description)) < watts(power):
            return False
    if dielectrics := _CHIP_DIELECTRIC.findall(requested):
        if not {token.upper() for token in dielectrics}.issubset(
            token.upper() for token in _CHIP_DIELECTRIC.findall(description)
        ):
            return False
    if tolerances := _CHIP_TOLERANCE.findall(requested):
        offered = min(map(float, _CATALOG_TOLERANCE.findall(description)), default=float("inf"))
        if offered > min(map(float, tolerances)):
            return False
    return True


def _resolve_part_lcsc(part, manifest_lookup: PartManifestLookup) -> str | None:
    """The C# a BOM part resolves to: an explicit pin in ``sourcing_note``
    (via ``fab_export.extract_lcsc_pin``) wins; else the library-bundle
    manifest's ``sourcing.lcsc`` (via the library prefix),
    the same pattern ``_resolve_bom_mpn_sourcing`` follows."""
    pin = extract_lcsc_pin(part.sourcing_note or "")
    if pin:
        return pin
    lib = _lib_prefix(part.symbol) or _lib_prefix(part.footprint or "")
    man = manifest_lookup.get(lib)
    if man and (man.sourcing or {}).get("lcsc"):
        return str((man.sourcing or {}).get("lcsc")).strip().upper()
    return None


def _check_passive_array_mismatch(
    bom, project_root: Path, *, manifest_lookup: PartManifestLookup | None = None
) -> list[str]:
    """§9.28 — reject a multi-element array LCSC on a single-passive footprint.

    A 4-resistor 0603x4 array (8 joints) on a 2-pad R_0603 footprint can never
    land — the footprint has fewer pads than the part has pins. Catches the
    C29718-on-R_0603 mismatch and the general case (cap arrays, inductor
    arrays). The predicate is ``jlcparts.is_multi_element_array`` — the same
    one the §9.26 candidate walks filter on, so the pipeline can no longer
    auto-pin a part this gate would reject; a hit here is an explicit
    model/bundle pin.
    """
    if not jlcparts.available():
        return []
    manifest_lookup = manifest_lookup or PartManifestLookup(project_root)
    bad: list[str] = []
    for part in bom.parts or []:
        if not _is_single_passive_footprint(part.footprint or ""):
            continue
        cid = _resolve_part_lcsc(part, manifest_lookup)
        if cid is None:
            continue
        hit = jlcparts.lookup(cid)
        if hit is None:
            continue
        if is_multi_element_array(hit):
            bad.append(
                f"{part.ref}: footprint {part.footprint!r} is a single "
                f"2-pad passive but LCSC {cid} (package "
                f"{hit.get('package') or ''!r}, {hit.get('joints') or 0} "
                f"pins) is a multi-element array — pick a "
                f"single-element part with lookup_lcsc_id"
            )
    return bad


def bom_position_mismatches(
    bom_parts, project_root: Path, *, manifest_lookup: PartManifestLookup | None = None
) -> list[dict]:
    """Warn when a catalog contact count exceeds the numbered physical pad primitives.

    A footprint may repeat an electrical number on multiple physical contacts;
    counting unique numbers would misreport those contacts as missing. Additional
    numbered thermal/shield pads remain permitted. This warning does not prove
    mechanical fit, which requires separate identity and footprint evidence.

    ``bom_parts`` is any iterable of objects exposing ``ref`` / ``footprint`` /
    ``symbol`` / ``sourcing_note`` (Pydantic ``BomPart`` or a compatible
    namespace) so the web UI can call it with dict-derived parts.

    Returns ``[{"ref", "message"}]`` — never blocks the build.
    """
    if not jlcparts.available():
        return []
    manifest_lookup = manifest_lookup or PartManifestLookup(project_root)
    out: list[dict] = []
    for part in bom_parts:
        fp = getattr(part, "footprint", None) or ""
        pads = _footprint_numbered_pads(fp, project_root)
        if pads is None:  # footprint unresolvable — owned by _unresolved_footprints
            continue
        cid = _resolve_part_lcsc(part, manifest_lookup)
        if cid is None:
            continue
        hit = jlcparts.lookup(cid)
        if hit is None:
            continue
        joints = hit.get("joints") or 0
        if joints > len(pads):
            ref = getattr(part, "ref", "?")
            out.append(
                {
                    "ref": ref,
                    "message": (
                        f"{ref}: footprint {fp!r} has {len(pads)} pad(s) but LCSC "
                        f"{cid} is a {joints}-pin part ({hit.get('package') or ''}) "
                        "-- the ordered part will not land; pick a part matching "
                        "the footprint's pad count"
                    ),
                }
            )
    return out


# --- §9.26 identity cross-check (KC-9EZE3S) --------------------------------
# A pinned C# that IS real and IS in stock can still be the wrong part
# entirely: KC-9EZE3S shipped a "fab-ready" board whose RV1 (trimmer symbol
# on a 3296W THT footprint) was pinned to C852472 — a 100k 0402 chip
# resistor — and whose vertical Amphenol BNC footprints were pinned to an
# elbow BNC. Existence/stock/retail all passed because nothing compared what
# the catalog says the part IS against what the BOM says it is. The checks
# are deliberately few and one-sided: only a CONFIDENT contradiction bounces.
_SMD_CHIP_PKG_RE = re.compile(r"^(01005|0201|0402|0603|0805|1206|1210|1806|1812|2010|2512)$")
_POT_PART_RE = re.compile(r"potentiometer|trimmer|trimpot", re.IGNORECASE)
_POT_DESC_RE = re.compile(
    r"potentiometer|trimmer|trimpot|variable|adjustable|rheostat", re.IGNORECASE
)
_RIGHT_ANGLE_DESC_RE = re.compile(r"elbow|right[ -]?angle", re.IGNORECASE)


def _lcsc_identity_conflict(part, hit: dict) -> str | None:
    """Return a confident catalog-versus-land-pattern contradiction, if any.

    A reviewed *momentary-button* pair is a physical interface contract:
    another catalog part cannot land on its four-pad tactile-switch pattern.
    Other reviewed stock-library pairs are generic components (for example
    0603 passives), not an allowlist of every orderable SKU; their absence
    from the reviewed inventory is never a sourcing contradiction.
    """
    ident = f"{part.symbol or ''} {part.footprint or ''}"
    desc = hit.get("description") or ""
    pkg = (hit.get("package") or "").strip()
    fp_lib = _lib_prefix(part.footprint or "") or ""
    fp_name = (part.footprint or "").split(":", 1)[-1]

    from kicraft.design.part_identity import physical_inventory_record

    expected = physical_inventory_record(
        mpn=None, symbol=part.symbol, footprint=part.footprint
    )
    if expected is not None and "momentary-button" in expected.physical_features:
        catalog_mpn = str(hit.get("model") or "").strip()
        actual = physical_inventory_record(
            mpn=catalog_mpn, symbol=part.symbol, footprint=part.footprint
        )
        if actual is None or "momentary-button" not in actual.physical_features:
            return (
                f"the catalog MPN {catalog_mpn or '<missing>'!r} does not match "
                f"the reviewed tactile-switch symbol/footprint pair"
            )
    if part.symbol == "Device:L":
        catalog_mpn = str(hit.get("model") or "").strip()
        if not catalog_mpn or physical_inventory_record(
            mpn=catalog_mpn, symbol=part.symbol, footprint=part.footprint
        ) is None:
            return (
                f"the catalog inductor {catalog_mpn or '<missing>'!r} has no reviewed "
                "identity/footprint pair for this land pattern"
            )


    if _POT_PART_RE.search(ident) and "resistor" in desc.lower() and not _POT_DESC_RE.search(desc):
        return "the catalog part is a fixed resistor, not a potentiometer/trimmer"
    if "_THT" in fp_lib and _SMD_CHIP_PKG_RE.match(pkg):
        return f"the catalog part is an SMD {pkg} chip package but the footprint is through-hole"
    if "vertical" in fp_name.lower() and _RIGHT_ANGLE_DESC_RE.search(desc):
        return (
            "the catalog part is a right-angle/elbow variant but the "
            "footprint is the vertical/straight one"
        )
    return None


def _repin_under_rated_capacitors(
    architecture, bom, *, automatic_pins: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset()
) -> list[str]:
    """Re-select a catalog capacitor that is rated for the rail it actually spans.

    §9.38 refuses an under-rated selected capacitor, but the parts it names are recipe-owned
    passives: their pins are locked as ``excluded_pins`` and the wiring response contract is
    pins-only, so the stage that reads the refusal has no field to change and re-emits an
    identical candidate. The live cohort of 2026-09-30 ended brief 3 that way four times
    ("E_CAPACITOR_VOLTAGE C1: selected C19702 is rated 10V but spans 18V across 'VIN18'/'GND'").
    The selection is the defect and it was made by this module's own tier-4 keyword pin, so the
    repair is made here, before the gate: search the same offline catalog, keep the same value and
    package, and take a candidate whose catalog voltage rating covers the stress. Nothing is
    invented -- a part with no verified rating is never preferred, and when no rated candidate
    exists the selection is left alone and the gate still refuses it.

    Every repair is recorded on the part (``sourcing_note``), in the BOM's substitution ledger, and
    in the returned notes, which the caller surfaces as ``bom_normalizations``.
    """
    from kicraft.design.models import Substitution
    from kicraft.design.part_research import catalog_ratings
    from kicraft.design.synthesis.validation import under_rated_capacitors

    notes: list[str] = []
    floor = _bom_stock_floor()
    for part, old_cid, stress, rating in under_rated_capacitors(architecture, bom):
        # An LCSC number is an exact identity unless a matching, current BOM
        # receipt proves that this was a generic value/package selection.
        if (part.ref, old_cid) not in automatic_pins or getattr(part, "mpn", None):
            continue
        keyword = jlcparts.bom_keyword(part.value or "", part.footprint or "")
        if not keyword:
            notes.append(
                f"{part.ref}: spans {stress:g}V with {old_cid} "
                f"(rated {f'{rating:g}V' if rating else 'unrated'}) and carries no searchable "
                "value/package keyword; left as selected"
            )
            continue
        single = _is_single_passive_footprint(part.footprint or "")
        picked: tuple[str, float] | None = None
        for candidate in jlcparts.search(keyword, limit=20):
            cid = str(candidate.get("lcsc") or "")
            if not cid or (candidate.get("stock") or 0) < floor:
                continue
            if single:
                if is_multi_element_array(candidate) or not chip_value_matches(
                    keyword.split()[0], candidate
                ):
                    continue
            attributes = (jlcparts.parameters(cid) or {}).get("attributes")
            candidate_rating = catalog_ratings(attributes)[0].get("voltage_v")
            if candidate_rating is None or candidate_rating < stress:
                continue
            # The same rule the BOM pin follows: never select a part that is dry at retail. The
            # pin's own helper is local to `_resolve_bom_mpn_sourcing`, so the reading is taken
            # here from the same storefront client and floor.
            if lcsc_retail.enabled():
                try:
                    info = lcsc_retail.stock(cid)
                except lcsc_retail.RetailUnavailable:
                    info = None
                if info is not None and info["stock"] < max(
                    info["min_buy"], lcsc_retail.retail_floor()
                ):
                    continue
            picked = (cid, candidate_rating)
            break
        if picked is None:
            notes.append(
                f"{part.ref}: no in-stock catalog part matching {keyword!r} carries a verified "
                f"rating for {stress:g}V (selected {old_cid} is "
                f"{f'rated {rating:g}V' if rating else 'unrated'}); left as selected"
            )
            continue
        cid, candidate_rating = picked
        previous_note = str(part.sourcing_note or "")
        part.sourcing_note = previous_note.replace(old_cid, cid, 1)
        bom.substitutions.append(
            Substitution(
                wanted=f"{part.ref} {old_cid}"
                + (f" rated {rating:g}V" if rating else " with no verified rating"),
                got=f"{cid} rated {candidate_rating:g}V",
                reason=(
                    f"the selected part spans {stress:g}V across its own two terminals; §9.38 "
                    "requires a capacitor rated for the actual voltage"
                ),
            )
        )
        notes.append(
            f"{part.ref}: re-pinned {old_cid} -> {cid} "
            f"({f'rated {rating:g}V' if rating else 'unrated'} -> rated {candidate_rating:g}V) for "
            f"{stress:g}V across its terminals"
            + (f"; was {previous_note!r}" if previous_note else "")
            + " (derived)"
        )
    return notes


def _automatic_generic_pins(state_path: Path, bom, named_parts, brief: str) -> set[tuple[str, str]]:
    """Read only generic selections from a receipt bound to these exact BOM parts."""
    try:
        receipt = json.loads((state_path.parent / "sourcing_validation.json").read_text())
        parts = [part.model_dump() for part in bom.parts]
        digest = hashlib.sha256(
            json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if receipt.get("parts_digest") != digest:
            return set()
        protected = " ".join([brief, *(str(name) for name in named_parts)]).casefold()
        result = set()
        for row in receipt.get("parts", []):
            if not isinstance(row, dict) or row.get("picky_selection") is not True:
                continue
            cid, mpn, ref = (str(row.get(key) or "").strip() for key in (
                "exact_lcsc", "catalog_mpn", "ref"
            ))
            if not cid or not ref or cid.casefold() in protected:
                continue
            if mpn and mpn.casefold() in protected:
                continue
            result.add((ref, cid))
        return result
    except (OSError, ValueError, TypeError, AttributeError):
        return set()


def _resolve_bom_mpn_sourcing(
    bom, project_root: Path, receipt: list[dict] | None = None, *,
    named_parts: Iterable[str] = (), brief: str = "",
    manifest_lookup: PartManifestLookup | None = None,
    alternate_ids: dict[str, list[str]] | None = None,
) -> tuple[list[str], list[str]]:
    """§9.26 — every BOM part must be a real part, and the board must still get made.

    Existence is a hard gate: a fabricated MPN, a C# the catalog does not hold, or a signature
    that contradicts the part the symbol describes still refuses the commit. Stock is not: a part
    that is real, matches the design and simply cannot be bought today is **kept** (or replaced by
    an in-stock carrier of the same family and package) and recorded as a warning, per the owner's
    rule of 2026-09-26 — *make a valid board at the end, even if one or two of the parts are out of
    stock*. The keep-or-swap decision and its sentence live in
    :mod:`kicraft.design.sourcing_policy`; this gate only supplies the readings.

    Before this gate, MPN strings on stock-symbol parts (connectors, diodes,
    inductors) were unverified LLM prose: a hallucinated or out-of-stock part
    sailed through to the fab BOM. Four tiers, by how a part carries sourcing:

      - explicit typed or prose C# -> catalog and identity validation;
      - library-bundle part -> validate its manifest identity;
      - bare MPN -> select an identity-compatible offline catalog match;
      - no MPN -> search by value and package.

    The selected C# is persisted in ``part.lcsc`` before stock decisions.
    A disagreement among selected, prose, symbol and footprint identities is
    an error, never a reason to choose one identity over another.
    For a generic part with no MPN, keyword search may select a part:
      - no MPN at all -> keyword search by value + package
        (``jlcparts.bom_keyword``: "1k 0603", "pin header 2.54mm 1x2P";
        qualifier tokens are relaxed away on a miss). Floor-clearing
        Basic-tier candidates are walked first, then floor-clearing Extended;
        the first also in stock at retail is AUTO-PINNED like the MPN tier.
        For a single 2-pad passive, multi-element arrays and wrong-value
        substring matches ("10k" inside "510kΩ") are ineligible in BOTH
        walks — auto-pinning an array §9.28 then rejects was the KC-8XZS9Q
        unwinnable-retry deadlock.
        An assembled single chip resistor or capacitor with no suitable
        candidate is an offender, not a silently blank assembly BOM row.
        Other generic parts retain the existing unpriced-on-miss policy.
        Bare-board features and non-assembled parts are not procured.

    Retail checks for non-chip parts retain their fail-open policy. Assembled
    chip resistors and capacitors require an orderable selection or a failure.

    Returns ``(offenders, warnings)``. An unavailable catalog prevents
    verification of assembled chip resistors and capacitors.
    """
    if not jlcparts.available():
        return ([f"{p.ref}: offline catalog unavailable; cannot select or verify "
                 "the assembled chip passive" for p in bom.parts or []
                 if _assembled_chip_rc(p)], [])
    floor = _bom_stock_floor()
    warnings: list[str] = []
    age = jlcparts.dump_age_days()
    if age is not None and age > _DUMP_AGE_WARN_DAYS:
        warnings.append(
            f"offline JLC catalog is {age:.0f} days old; JLC-side stock "
            f"verdicts may be stale — run 'kicraft jlcparts-update'"
        )
    retail_on = lcsc_retail.enabled()
    retail_info: dict[str, dict | None] = {}  # C# -> reading; None = outage
    unverified: list[str] = []

    def _retail_verdict(cid: str, *, picky: bool) -> tuple[str, dict | None]:
        """ "ok"/"dry"/"unverified"/"off" for one C#. One live hit per C# per
        gate pass (memoized here; TTL disk cache spans the commit retries)."""
        if not retail_on:
            return "off", None
        if cid not in retail_info:
            try:
                retail_info[cid] = lcsc_retail.stock(cid)
                _log_query(
                    "retail_stock", outcome="hit", query=cid, stock=retail_info[cid]["stock"]
                )
            except lcsc_retail.RetailUnavailable:
                retail_info[cid] = None
                _log_query("retail_stock", outcome="error", query=cid)
        info = retail_info[cid]
        if info is None:
            return "unverified", None
        need = max(info["min_buy"], lcsc_retail.retail_floor() if picky else 1)
        return ("ok" if info["stock"] >= need else "dry"), info

    def _receipt(
        part, cid: str, hit: dict | None, verdict: str, info: dict | None, picky: bool
    ) -> None:
        if receipt is None:
            return
        catalog = hit or {}
        retail = info or {}
        catalog_mpn = catalog.get("model")
        if not catalog_mpn and retail.get("product_code") == cid:
            catalog_mpn = retail.get("product_model")
        manufacturer = catalog.get("brand") or catalog.get("manufacturer")
        if (
            not manufacturer
            and retail.get("product_code") == cid
            and isinstance(retail.get("product_model"), str)
            and retail["product_model"].strip().casefold()
            == str(catalog_mpn or "").strip().casefold()
        ):
            manufacturer = retail.get("manufacturer")
        receipt.append(
            {
                "ref": part.ref,
                "exact_lcsc": cid,
                "catalog_mpn": catalog_mpn,
                "manufacturer": manufacturer,
                "package": (hit or {}).get("package"),
                "description": (hit or {}).get("description"),
                "assembly_stock": (hit or {}).get("stock"),
                "retail_stock": (info or {}).get("stock"),
                "retail_min_buy": (info or {}).get("min_buy"),
                "retail_status": verdict,
                "picky_selection": picky,
                "verdict": "pass" if verdict == "ok" and hit is not None else "unverified",
            }
        )

    def _alternates_note(part, cid: str) -> str:
        """Suggest compatible parts verified independently in both inventories."""
        if not retail_on:
            return ""
        footprint = part.footprint or ""
        value = part.value or ""
        single = _is_single_passive_footprint(footprint)
        kw = passive_keyword(value, footprint) if single else jlcparts.bom_keyword(value, footprint)
        value_token = kw.split(maxsplit=1)[0] if single and kw else ""
        seen = {cid.upper()}

        def _usable(c: dict) -> bool:
            candidate_id = str(c.get("lcsc") or "").upper()
            if (
                not re.fullmatch(r"C[1-9]\d*", candidate_id)
                or candidate_id in seen
                or (c.get("stock") or 0) < max(1, floor)
                or is_multi_element_array(c)
                or (single and not (
                    chip_value_matches(value_token, c, require_evidence=True)
                    and _generic_chip_compatible(part, c)
                ))
                or _lcsc_identity_conflict(part, c) is not None
            ):
                return False
            seen.add(candidate_id)
            return True

        try:
            if not kw:
                return ""
            rows = jlcparts.search(kw, limit=10, strict=True) if single else jlcparts.search(kw, limit=10)
            cands = [c for c in rows if _usable(c)]
            if not cands and not single and cid:
                hit = jlcparts.lookup(cid) or {}
                probe = " ".join((hit.get("description") or "").split()[:4])
                if probe:
                    cands = [c for c in jlcparts.search(probe, limit=10) if _usable(c)]
        except (OSError, sqlite3.Error):
            return ""
        good = []
        for c in cands[:6]:
            verdict, info = _retail_verdict(c["lcsc"], picky=True)
            if verdict == "ok" and info["stock"] >= max(1, floor):
                good.append(c)
                if len(good) == 3:
                    break
        if not good:
            return ""
        if alternate_ids is not None:
            alternate_ids[part.ref] = [c["lcsc"] for c in good]
        return "; in-stock alternates to consider (verify with lookup_lcsc_id): " + ", ".join(
            f"{c['lcsc']} ({(c.get('model') or c.get('description') or '?')[:40]}, "
            f"stock {c['stock']})" for c in good
        )

    manifest_lookup = manifest_lookup or PartManifestLookup(project_root)
    bad: list[str] = []

    def _stock_ok(record) -> bool:
        """Whether a reviewed carrier can be bought now, in both inventories.

        The swap only offers parts that clear the same two checks this gate applies to the part
        being replaced: the offline catalog's stock floor and the retail storefront.
        """
        cid = str(getattr(record, "lcsc", "") or "").strip().upper()
        if not re.fullmatch(r"C[1-9]\d*", cid):
            return False
        if not cid:
            return False
        hit = jlcparts.lookup(cid)
        if hit is None or (hit.get("stock") or 0) < floor:
            return False
        return _retail_verdict(cid, picky=False)[0] in ("ok", "unverified", "off")

    def _out_of_stock(part, *, label: str, cid: str, shortfall: str) -> None:
        """A real part nobody can buy today: keep it, or swap it, but never refuse the board.

        Owner's rule, 2026-09-26: *make a valid board at the end, even if one or two of the parts
        are out of stock*. A part the brief names by its own order code is kept -- the owner may
        hold stock or have a second source -- and an unattended run says so; a person watching is
        asked, which the BOM stage does at draft time. A part the pipeline chose for a class the
        brief names is swapped for an in-stock carrier of the same family and package. Either way
        the outcome is recorded here, on the BOM, where the substitution and the assumption live.
        """
        from kicraft.design import part_identity, sourcing_policy

        man = manifest_lookup.get(_lib_prefix(part.symbol)) or manifest_lookup.get(
            _lib_prefix(part.footprint or "")
        )
        record = part_identity.physical_inventory_record(
            mpn=part.mpn, symbol=part.symbol, footprint=part.footprint
        )
        if record is None and man is not None:
            record = part_identity.reviewed_part(str(getattr(man, "mpn", "") or ""))
        identity = str(getattr(record, "identity", "") or part.mpn or part.value or "").strip()
        family = str(getattr(record, "family", "") or "").strip()
        decision = sourcing_policy.decide(
            identity=identity,
            mpn=part.mpn,
            family=family,
            shortfall=shortfall,
            named_parts=named_parts,
            brief=brief,
            in_stock=_stock_ok,
        )
        if decision.alternative is not None:
            alternative = decision.alternative
            alt_man = manifest_lookup.get(str(getattr(alternative, "bundle", "") or ""))
            part.value = str(getattr(alternative, "identity", "") or part.value)
            part.mpn = str((alt_man.mpn if alt_man is not None else "") or part.mpn or "").strip() or None
            part.symbol = getattr(alternative, "symbol", None)
            part.footprint = getattr(alternative, "footprint", None)
            alt_cid = str(getattr(alternative, "lcsc", "") or "").strip().upper()
            if alt_cid:
                part.lcsc = alt_cid
                part.sourcing_note = f"LCSC {alt_cid}"
            bom.substitutions.append(
                Substitution(
                    wanted=identity or label,
                    got=str(getattr(alternative, "identity", "") or ""),
                    reason=decision.reason,
                )
            )
        bom.assumptions.append(decision.reason)
        warnings.append(f"{part.ref} ({label}): {decision.reason}")
        if _assembled_chip_rc(part):
            bad.append(f"{part.ref}: assembled chip passive {cid} is not orderable: "
                       f"{shortfall}; select an in-stock replacement")

    best_by_mpn: dict[
        tuple[str, bool, str, str, str], tuple[dict | None, list[str], bool]
    ] = {}
    best_by_kw: dict[
        tuple[str, bool, str, str], tuple[dict | None, bool, bool]
    ] = {}
    for part in bom.parts or []:
        if not getattr(part, "assembly", True):
            if receipt is not None:
                receipt.append({"ref": part.ref, "verdict": "excluded_not_assembled"})
            continue
        mpn = (part.mpn or "").strip()
        note = part.sourcing_note or ""
        # A reviewed bare-board feature (a capacitive electrode, test point,
        # mounting hole, net tie) is copper, not an orderable part: it must never
        # be searched, pinned or reported as a sourcing offender, whatever marker
        # MPN its reviewed bundle carries.  The set is an exact reviewed list, so
        # this cannot waive sourcing for a real component.
        if jlcparts.is_unsourceable_hardware(part.footprint or ""):
            if receipt is not None:
                receipt.append({"ref": part.ref, "verdict": "excluded_not_orderable"})
            continue
        note_cid = extract_lcsc_pin(note)
        symbol_manifest = manifest_lookup.get(_lib_prefix(part.symbol))
        footprint_manifest = manifest_lookup.get(_lib_prefix(part.footprint or ""))
        identities = {
            "selected": part.lcsc,
            "sourcing note": note_cid,
        }
        for source, manifest in (
            ("symbol manifest", symbol_manifest), ("footprint manifest", footprint_manifest)
        ):
            if manifest is not None:
                identities[source] = str((manifest.sourcing or {}).get("lcsc") or "").strip().upper() or None
        present = {key: value for key, value in identities.items() if value}
        if any(not re.fullmatch(r"C[1-9]\d*", value) for value in present.values()):
            bad.append(f"{part.ref}: invalid LCSC identity: {present}")
            continue
        if len(set(present.values())) > 1:
            bad.append(f"{part.ref}: conflicting LCSC identities: {present}")
            continue
        cid = part.lcsc or note_cid
        if cid:
            label = mpn or (part.value or "").strip() or part.symbol
            hit = jlcparts.lookup(cid)
            # Bundle footprints are drawn for their manifest's own part;
            # the identity heuristics read stock naming conventions only.
            fp_is_bundle = footprint_manifest is not None
            bundle_manifest = footprint_manifest or symbol_manifest
            verified_missing_bundle = (
                hit is None
                and bundle_manifest is not None
                and str((bundle_manifest.sourcing or {}).get("lcsc") or "").strip().upper() == cid
                and _retail_manifest_identity_verified(bundle_manifest, part.mpn)
            )
            # All selected, prose, symbol and footprint identities were checked
            # for exact equality before catalog and stock handling.
            conflict = None
            if hit is not None and not fp_is_bundle:
                conflict = _lcsc_identity_conflict(part, hit)
                value_token = jlcparts.bom_keyword(part.value or "", part.footprint or "")
                if _assembled_chip_rc(part) and (
                    is_multi_element_array(hit)
                    or not _generic_chip_compatible(part, hit)
                    or (value_token and not chip_value_matches(value_token.split()[0], hit))
                ):
                    conflict = "the catalog value, package or specified ratings do not match the chip footprint"
            if hit is None and not verified_missing_bundle:
                bad.append(
                    f"{part.ref} ({label}): sourcing_note claims LCSC "
                    f"{cid} which is not in the offline catalog; "
                    f"find the real C# with lookup_lcsc_id"
                )
            elif conflict:
                bad.append(
                    f"{part.ref} ({label}): sourcing_note pins LCSC {cid}, "
                    f"but the catalog lists it as "
                    f"{(hit.get('description') or '')[:80]!r} (package "
                    f"{(hit.get('package') or '?')!r}) — {conflict}. The C# "
                    f"must be the exact part the symbol/footprint were drawn "
                    f"for: find it with lookup_lcsc_id, or add_part_from_lcsc "
                    f"{cid} and use that bundle's own symbol/footprint ids"
                )
            else:
                part.lcsc = cid
            if hit is None and not verified_missing_bundle or conflict:
                continue
            if hit is not None and (hit.get("stock") or 0) < floor:
                _out_of_stock(
                    part,
                    label=label,
                    cid=cid,
                    shortfall=(
                        f"in the LCSC catalog with only {hit.get('stock') or 0} in stock for "
                        f"JLCPCB assembly (< {floor})"
                    ),
                )
            else:
                if hit is None:
                    warnings.append(
                        f"{part.ref} ({cid}): exact distributor identity verified; "
                        "not listed in the offline JLC catalog, so assembly stock is unverified"
                    )
                verdict, info = _retail_verdict(cid, picky=_assembled_chip_rc(part))
                if verdict == "dry":
                    _out_of_stock(
                        part,
                        label=label,
                        cid=cid,
                        shortfall=(
                            f"out of stock at the lcsc.com retail storefront "
                            f"({info['stock']} available, min buy {info['min_buy']})"
                        ),
                    )
                else:
                    if verdict == "unverified":
                        unverified.append(f"{part.ref} ({cid})")
                    if _assembled_chip_rc(part) and verdict != "ok":
                        bad.append(f"{part.ref}: retail orderability for {cid} is {verdict}; "
                                   "verify retail stock before committing")
                    _receipt(part, cid, hit, verdict, info, False)
            continue
        man = symbol_manifest or footprint_manifest
        if man is not None and (man.sourcing or {}).get("lcsc"):
            # Curated/fetched bundle: existence is gated by _unresolved_lcsc;
            # stock (both inventories) is gated here.
            cid = str((man.sourcing or {}).get("lcsc")).strip().upper()
            hit = jlcparts.lookup(cid)
            if hit is None and (
                _assembled_chip_rc(part) or not _retail_manifest_identity_verified(man, part.mpn)
            ):
                bad.append(
                    f"{part.ref}: bundle LCSC {cid} has no verified catalog or distributor identity"
                )
            else:
                part.lcsc = cid
            if hit is None and (
                _assembled_chip_rc(part) or not _retail_manifest_identity_verified(man, part.mpn)
            ):
                continue
            if hit is not None and (hit.get("stock") or 0) < floor:
                _out_of_stock(
                    part,
                    label=man.name,
                    cid=cid,
                    shortfall=(
                        f"in the LCSC catalog with only {hit.get('stock') or 0} in stock for "
                        f"JLCPCB assembly (< {floor})"
                    ),
                )
            else:
                if hit is None:
                    warnings.append(
                        f"{part.ref} ({cid}): exact distributor identity verified; "
                        "not listed in the offline JLC catalog, so assembly stock is unverified"
                    )
                verdict, info = _retail_verdict(cid, picky=_assembled_chip_rc(part))
                if verdict == "dry":
                    _out_of_stock(
                        part,
                        label=man.name,
                        cid=cid,
                        shortfall=(
                            f"out of stock at the lcsc.com retail storefront "
                            f"({info['stock']} available, min buy {info['min_buy']})"
                        ),
                    )
                else:
                    if verdict == "unverified":
                        unverified.append(f"{part.ref} ({cid})")
                    if _assembled_chip_rc(part) and verdict != "ok":
                        bad.append(f"{part.ref}: retail orderability for {cid} is {verdict}; "
                                   "verify retail stock before committing")
                    part.sourcing_note = (f"{note} " if note else "") + f"LCSC {cid}"
                    _receipt(part, cid, hit, verdict, info, False)
            continue
        if not mpn:
            # Tier 4: generic part sourced by value/package keyword.  Reviewed
            # bare-board features were already excluded above.
            kw = jlcparts.bom_keyword(part.value or "", part.footprint or "")
            if not kw:
                bad.append(
                    f"{part.ref}: part carries no MPN, no LCSC and no "
                    f"searchable value/package — unsourceable as written; "
                    f"give it a real MPN or an explicit 'LCSC C#' in "
                    f"sourcing_note (lookup_lcsc_id / add_part_from_lcsc)"
                )
                continue
            single = _is_single_passive_footprint(part.footprint or "")
            key = (kw, single, part.symbol, part.footprint)
            if key not in best_by_kw:

                def _kw_candidates(term: str, *, limit: int = 10) -> list[dict]:
                    stocked = [
                        c
                        for c in jlcparts.search(term, limit=limit)
                        if (c.get("stock") or 0) >= floor
                        and _lcsc_identity_conflict(part, c) is None
                    ]
                    if single:
                        # Never hand a 2-pad passive a multi-element array
                        # (§9.28 would bounce the pin right back — the
                        # KC-8XZS9Q deadlock), and never a wrong-value row
                        # the substring search let through ("10k" matching
                        # inside "510kΩ").
                        vtok = term.split()[0]
                        stocked = [
                            c
                            for c in stocked
                            if not is_multi_element_array(c) and chip_value_matches(vtok, c)
                        ]
                    if _assembled_chip_rc(part):
                        stocked = [c for c in stocked if _generic_chip_compatible(part, c)]
                    # Prefer JLC Basic (the stable no-setup-fee tier;
                    # Extended long-tail rows churn out within weeks).
                    return [c for c in stocked if c.get("type") == "Basic"] + [
                        c for c in stocked if c.get("type") != "Basic"
                    ]

                cands = _kw_candidates(kw)
                if not cands:
                    # Voltage/dielectric qualifiers over-constrain the ANDed
                    # search ("0.1uF 25V X7R 0603"); retry without them.
                    relaxed = jlcparts.relax_keyword(kw)
                    if relaxed:
                        cands = _kw_candidates(relaxed)
                if not cands and _assembled_chip_rc(part):
                    # The catalog's MPN substring search can return only zero-stock
                    # virtual rows for "10k 0603", preventing its description
                    # search entirely. A bounded wider class-qualified search
                    # reaches exact-value rows hidden by substring near-misses
                    # (e.g. 9k behind 4.99k), without relaxing predicates.
                    kind = ("resistor" if (part.footprint or "").startswith("Resistor_SMD:")
                            else "capacitor")
                    size = re.search(r"_(\d{3,4})(?:_|$)", part.footprint or "")
                    if size:
                        cands = _kw_candidates(f"{kw.split()[0]} {size.group(1)} {kind}", limit=100)
                best = None
                unv = False
                for cand in cands[:_RETAIL_WALK_CAP_KW]:
                    verdict, _info = _retail_verdict(cand["lcsc"], picky=True)
                    if verdict in ("ok", "off"):
                        best = cand
                        break
                    if verdict == "unverified":
                        best = cand  # fail open: accept, but say so
                        unv = True
                        break
                    # "dry": walk on to the next JLC-stocked candidate.
                best_by_kw[key] = (best, unv, bool(cands))
            best, unv, had_cands = best_by_kw[key]
            if best is not None:
                if not re.fullmatch(r"C[1-9]\d*", str(best["lcsc"])):
                    bad.append(f"{part.ref}: invalid catalog LCSC identity {best['lcsc']!r}")
                    continue
                part.lcsc = str(best["lcsc"])
                part.sourcing_note = (f"{note} " if note else "") + f"LCSC {best['lcsc']}"
                verdict, info = _retail_verdict(best["lcsc"], picky=True)
                _receipt(part, str(best["lcsc"]), best, verdict, info, True)
                if unv:
                    unverified.append(f"{part.ref} ({best['lcsc']})")
                if _assembled_chip_rc(part) and verdict != "ok":
                    bad.append(f"{part.ref}: retail orderability for {best['lcsc']} is {verdict}; "
                               "verify retail stock before committing")
            elif _assembled_chip_rc(part):
                reason = ("all eligible candidates are retail-dry" if had_cands else
                          "no catalog candidate meets value, package, rating and stock requirements")
                bad.append(
                    f"{part.ref}: cannot procure assembled chip passive '{kw}': {reason}; "
                    "use lookup_lcsc_id to select an in-stock compatible part and provide its LCSC"
                )
            elif had_cands:
                warnings.append(
                    f"{part.ref}: every catalog match for '{kw}' is out of "
                    f"stock at the lcsc.com retail storefront; left unpinned/unpriced"
                )
            continue
        single = _is_single_passive_footprint(part.footprint or "")
        mkey = mpn.upper()
        key = (mkey, single, part.symbol, part.footprint, part.value or "")
        if key not in best_by_mpn:
            matches: list[dict] = []
            tried: list[str] = []
            for cand in jlcparts.search(mpn, limit=10):
                model = (cand.get("model") or "").upper()
                # Exact model, or the orderable MPN extends the family name
                # (e.g. "SS34" -> "SS34F"). Results are stock-ordered, so
                # earlier matches are better-stocked.
                if model == mkey or model.startswith(mkey):
                    conflict = _lcsc_identity_conflict(part, cand)
                    if conflict:
                        tried.append(
                            f"{cand.get('model')} ({cand['lcsc']}) is incompatible with "
                            f"{part.footprint!r}: {conflict}"
                        )
                        continue
                    if single and is_multi_element_array(cand):
                        # Family broadening must not swap a single passive
                        # for its array sibling — §9.28 rejects those pins.
                        tried.append(
                            f"{cand.get('model')} ({cand['lcsc']}) is a "
                            f"multi-element array — unusable on a single "
                            f"2-pad footprint"
                        )
                        continue
                    value_token = jlcparts.bom_keyword(part.value or "", part.footprint or "")
                    if _assembled_chip_rc(part) and (
                        not _generic_chip_compatible(part, cand)
                        or (value_token and not chip_value_matches(value_token.split()[0], cand))
                    ):
                        tried.append(f"{cand.get('model')} ({cand['lcsc']}) has an "
                                     "incompatible value, package or specified rating")
                        continue
                    matches.append(cand)
            eligible: list[dict] = []
            for cand in matches:
                if (cand.get("stock") or 0) >= floor:
                    eligible.append(cand)
                else:
                    tried.append(
                        f"{cand.get('model')} ({cand['lcsc']}) JLC stock "
                        f"{cand.get('stock') or 0} < {floor}"
                    )
            best = None
            unv = False
            for cand in eligible[:_RETAIL_WALK_CAP_MPN]:
                verdict, info = _retail_verdict(cand["lcsc"], picky=True)
                if verdict in ("ok", "off"):
                    best = cand
                    break
                if verdict == "unverified":
                    best = cand  # fail open: accept, but say so
                    unv = True
                    break
                tried.append(f"{cand.get('model')} ({cand['lcsc']}) retail stock {info['stock']}")
            best_by_mpn[key] = (best, tried, unv)
        best, tried, unv = best_by_mpn[key]
        if best is None and not tried:
            bad.append(
                f"{part.ref}: MPN '{mpn}' not found in the LCSC catalog — "
                f"likely not a real orderable part; resolve it with "
                f"lookup_lcsc_id / add_part_from_lcsc, pick a core default, "
                f"or drop the MPN and record the substitution in "
                f"bom.substitutions ({{wanted, got, reason}})" + _alternates_note(part, "")
            )
        elif best is None:
            dead_cid = next(
                iter(re.findall(r"\bC\d+\b", " ".join(tried), flags=re.IGNORECASE)),
                "",
            )
            bad.append(
                f"{part.ref}: no orderable variant of '{mpn}': "
                + "; ".join(tried[:4])
                + " — pick a different part (a pick must be in stock at BOTH "
                "JLCPCB assembly and the lcsc.com retail storefront) and "
                "record the swap in bom.substitutions "
                '({"wanted": "' + str(mpn) + '", "got": "<new pick>", '
                '"reason": "not orderable"})' + _alternates_note(part, dead_cid)
            )
        else:
            if not re.fullmatch(r"C[1-9]\d*", str(best["lcsc"])):
                bad.append(f"{part.ref}: invalid catalog LCSC identity {best['lcsc']!r}")
                continue
            part.lcsc = str(best["lcsc"])
            part.sourcing_note = (f"{note} " if note else "") + f"LCSC {best['lcsc']}"
            verdict, info = _retail_verdict(best["lcsc"], picky=True)
            _receipt(part, str(best["lcsc"]), best, verdict, info, True)
            if unv:
                unverified.append(f"{part.ref} ({best['lcsc']})")
            if _assembled_chip_rc(part) and verdict != "ok":
                bad.append(f"{part.ref}: retail orderability for {best['lcsc']} is {verdict}; "
                           "verify retail stock before committing")
    if unverified:
        warnings.append(
            "retail stock unverified (lcsc.com unreachable at commit) for: "
            + ", ".join(dict.fromkeys(unverified))
        )
    return bad, warnings


def _unresolved_architecture_parts(architecture, project_root: Path) -> list[str]:
    """Pre-resolve named part families at architecture commit.

    Scans the architecture's assumptions and topologies for core_defaults
    bundle names. For each match, verifies the bundle's symbol resolves to a
    pin inventory and its LCSC exists in the offline catalog. Returns a list
    of error strings (empty = all resolved or catalog unavailable).
    """
    try:
        from kicraft.parts_library.core_blocks import load_core_catalog

        catalog = load_core_catalog()
    except Exception:  # noqa: BLE001
        return []  # catalog unavailable — can't verify
    core_names = {b.bundle for b in catalog.blocks if b.bundle}
    if not core_names:
        return []
    # Scan architecture text for bundle name references.
    text_fields = list(architecture.assumptions) + list(architecture.topologies.values())
    combined_text = " ".join(text_fields)
    # Load parts library to get manifests for matched bundles.
    active, _broken = _load_library_parts(project_root)
    manifest_by_name = {p.manifest.name: p.manifest for p in active}
    errors: list[str] = []
    for name in sorted(core_names):
        if name not in combined_text:
            continue
        man = manifest_by_name.get(name)
        if not man:
            errors.append(
                f"architecture references core default '{name}' "
                f"but the bundle is not in the parts library"
            )
            continue
        sym = f"{name}:{man.symbol_name}"
        try:
            info = lookup_pins(sym)
            if not info.get("pins"):
                errors.append(
                    f"architecture references '{name}' but its symbol {sym!r} exposes no pins"
                )
        except (SymbolNotFoundError, ValueError) as e:
            errors.append(
                f"architecture references '{name}' but its symbol {sym!r} did not resolve: {e}"
            )
        lcsc = (man.sourcing or {}).get("lcsc")
        if (
            lcsc and jlcparts.available() and not jlcparts.lcsc_exists(lcsc)
            and not _retail_manifest_identity_verified(man)
        ):
            errors.append(
                f"architecture references '{name}' but its LCSC {lcsc} "
                f"has neither an offline catalog entry nor verified distributor identity"
            )
    return errors


def _read_or_create_session_id(state_dir: Path, state: ConversationState) -> str:
    sid_path = state_dir / "session_id"
    if sid_path.exists():
        existing = sid_path.read_text().strip()
        if existing:
            return existing
    stem = (state.project_stem or "UNNAMED").upper()
    stem = _SAFE_STEM_RE.sub("_", stem)[:32] or "UNNAMED"
    sid = f"{_utc_compact_now()}_{stem}"
    state_dir.mkdir(parents=True, exist_ok=True)
    sid_path.write_text(sid + "\n")
    return sid


def _write_manifest(
    archive_dir: Path,
    session_id: str,
    state: ConversationState,
    synth_results: list[CheckResult] | None,
    artifacts_subdir: str | None,
) -> None:
    slots_filled = [
        name
        for name in ("intent", "functional_spec", "architecture", "bom")
        if getattr(state, name) is not None
    ]
    blocking_qs = [q for q in state.open_questions if q.blocking]
    history_ts = [m.timestamp for m in state.history if getattr(m, "timestamp", None)]
    manifest = {
        "session_id": session_id,
        "project_stem": state.project_stem,
        "started_at": history_ts[0].isoformat() if history_ts else None,
        "ended_at": history_ts[-1].isoformat() if history_ts else None,
        "slots_filled": slots_filled,
        "open_questions": len(state.open_questions),
        "blocking_questions": len(blocking_qs),
        "synth_ok": (None if synth_results is None else all(r.ok for r in synth_results)),
        "synth_results": (
            None
            if synth_results is None
            else [{"name": r.name, "ok": r.ok, "message": r.message} for r in synth_results]
        ),
        "artifacts_subdir": artifacts_subdir,
        "archived_at": _utc_compact_now(),
    }
    (archive_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")


def _archive_session(
    state_path: Path,
    state: ConversationState,
    archive_root: Path,
    *,
    synth_dir: Path | None = None,
    synth_results: list[CheckResult] | None = None,
) -> Path:
    """Snapshot .kicraft/ into <archive_root>/<session_id>/.

    Always copies state.json, session_id, and log.jsonl (if present).
    When `synth_dir` is supplied, the synthesized project tree is copied
    under `<archive>/generated/<synth_dir.name>/`. `feedback.md` in the
    destination is never touched so user notes survive re-archives.
    """
    state_dir = state_path.parent
    session_id = _read_or_create_session_id(state_dir, state)
    dest = archive_root / session_id
    dest.mkdir(parents=True, exist_ok=True)

    shutil.copy2(state_path, dest / "state.json")
    sid_src = state_dir / "session_id"
    if sid_src.exists():
        shutil.copy2(sid_src, dest / "session_id")
    log_src = state_dir / "log.jsonl"
    if log_src.exists():
        shutil.copy2(log_src, dest / "log.jsonl")

    artifacts_subdir: str | None = None
    if synth_dir is not None and synth_dir.exists():
        gen_dest = dest / "generated" / synth_dir.name
        gen_dest.parent.mkdir(parents=True, exist_ok=True)
        if gen_dest.exists():
            shutil.rmtree(gen_dest)
        shutil.copytree(synth_dir, gen_dest)
        artifacts_subdir = f"generated/{synth_dir.name}"

    _write_manifest(dest, session_id, state, synth_results, artifacts_subdir)
    return dest


class LegacyRecipeStateError(ValueError):
    """A saved recipe graph must be regenerated before wiring or build."""

    def __init__(self, resume_stage: str):
        self.resume_stage = resume_stage
        super().__init__(
            f"saved recipe graph is obsolete; rerun from {resume_stage} and regenerate "
            "the BOM and wiring before continuing"
        )


def _load_state(
    path: Path, *, require_current_recipe_bom: bool = False, repair_stage: str | None = None
) -> ConversationState:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and (require_current_recipe_bom or repair_stage):
        from .stage_state import legacy_recipe_resume_stage

        resume_stage = legacy_recipe_resume_stage(data)
        if resume_stage == "architecture" and repair_stage == "architecture":
            invalidate_downstream(data, "functional_spec")
        elif resume_stage == "bom" and repair_stage in {"architecture", "bom"}:
            invalidate_downstream(data, "architecture")
        elif resume_stage and (
            repair_stage in {"bom", "wiring"}
            or (require_current_recipe_bom and data.get("electrical_plan") is None)
        ):
            raise LegacyRecipeStateError(resume_stage)
    state = ConversationState.model_validate(data)
    if require_current_recipe_bom:
        from .reviewed_ornament import FAMILY as PULSED_ORNAMENT_FAMILY

        # The reviewed transaction validates wiring in a private stage before
        # publishing its receipt. Native build/synthesis must require that receipt.
        requires_ornament_profile = (
            repair_stage is None and state.architecture is not None
            and any(req.family == PULSED_ORNAMENT_FAMILY for req in state.architecture.requirements)
        )
        if state.electrical_plan is not None or requires_ornament_profile:
            from kicraft.server.electrical_session import verify_saved

            verify_saved(path.parent.parent, state)
    return state


def _cmd_validate(args: argparse.Namespace) -> int:
    state_path = Path(args.state)
    try:
        state = _load_state(state_path)
    except ValidationError as e:
        print(f"schema validation failed:\n{e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as e:
        print(f"could not read {state_path}: {e}", file=sys.stderr)
        return 2

    if state.architecture is not None:
        leaves = _load_library_leaves()
        if leaves:
            try:
                _validate_library_picks(state.architecture, leaves)
            except ArchitectureLibraryError as e:
                print(f"library validation failed: {e}", file=sys.stderr)
                return 3

    if state.architecture is not None and state.bom is not None:
        for check in (
            check_sheets_have_parts(state.architecture, state.bom),
            check_bom_parts_reference_architecture_sheets(state.architecture, state.bom),
        ):
            if not check.ok:
                print(f"{check.name}: {check.message}", file=sys.stderr)
                for o in check.offenders[:20]:
                    print(f"  - {o}", file=sys.stderr)
                return 3

    if state.bom is not None:
        sc = check_sheet_connector_edge_conflicts(state.bom)
        if not sc.ok:
            print(f"{sc.name}: {sc.message}", file=sys.stderr)
            for o in sc.offenders[:20]:
                print(f"  - {o}", file=sys.stderr)
            return 3
        # §9.25 -- parts-only, so it runs even before the wiring stage adds
        # connections; a polarity mismatch is fixed by re-picking the footprint
        # at the BOM stage, not by the wiring stage.
        cp = check_capacitor_polarity_consistency(state.bom)
        if not cp.ok:
            print(f"{cp.name}: {cp.message}", file=sys.stderr)
            for o in cp.offenders[:20]:
                print(f"  - {o}", file=sys.stderr)
            return 3

    if state.bom is not None and state.bom.connections:
        checks = [
            check_pin_existence(state.bom),
            check_net_coverage(state.bom),
            check_power_pin_polarity(state.bom),
            check_two_terminal_self_short(state.bom),
            check_rf_feed_isolation(state.bom),
            check_single_net_per_pin(state.bom),
            check_family_wiring_contracts(state.bom),
            check_mcu_programming_access(state.bom, architecture=state.architecture),
            # §9.31/§9.32 previously first fired in the BUILD-time
            # collect_validations -- after the wiring stage's retry budget was
            # gone, so a fixable miss (3 of 4 jacks inert, self-eval 2026-07-19
            # run_28) died as rc=5 instead of a retry with offenders. Running
            # them here keeps the build-time pass as the safety net.
            check_repeated_block_coverage(state.bom),
            check_regulator_feedback_vout(state.bom),
            check_reviewed_device_support_networks(state.bom),
        ]
        if state.architecture is not None:
            checks.append(check_inter_sheet_nets_realized(state.architecture, state.bom))
            checks.append(check_typed_led_current_paths(state.architecture, state.bom))
            checks.extend(
                [
                    check_reviewed_input_operating_ranges(state.architecture, state.bom),
                    check_reviewed_analog_input_ranges(state.architecture, state.bom),
                    check_reviewed_i2c_address_assignments(state.architecture, state.bom),
                    check_reviewed_power_transfer(state.architecture, state.bom),
                    check_typed_passive_crossover_values(state.architecture, state.bom),
                    check_reviewed_constant_current_led_feedback(state.architecture, state.bom),
                    check_requirement_physical_realization(state.architecture, state.bom),
                ]
            )
            # §9.15 inverse: a signal net wired to a single pin that was never
            # declared inter-sheet connects to nothing (the SOIL_MOISTURE_BLE
            # USB D+/D- dangle).
            checks.append(check_no_dangling_signal_nets(state.architecture, state.bom))
        for check in checks:
            if not check.ok:
                print(f"{check.name}: {check.message}", file=sys.stderr)
                for o in check.offenders[:20]:
                    print(f"  - {o}", file=sys.stderr)
                return 3

    filled = [
        name
        for name in ("intent", "functional_spec", "architecture", "bom")
        if getattr(state, name) is not None
    ]
    blocking_qs = [q for q in state.open_questions if q.blocking]
    print(
        json.dumps(
            {
                "ok": True,
                "project_stem": state.project_stem,
                "slots_filled": filled,
                "open_questions": len(state.open_questions),
                "blocking_questions": len(blocking_qs),
            },
            indent=2,
        )
    )
    return 0


def _lib_prefix(ref: str) -> str | None:
    """The 'Library' part of a 'Library:Name' id, or None if unprefixed.

    Lets the query log attribute a symbol/footprint lookup to a specific
    library: a curated bundle name, or a stock KiCad lib like 'Device'."""
    return ref.split(":", 1)[0] if ref and ":" in ref else None


def _cmd_lookup_symbol(args: argparse.Namespace) -> int:
    try:
        info = lookup_pins(args.symbol)
    except SymbolNotFoundError as e:
        _log_query("lookup_symbol", outcome="miss", query=args.symbol, lib=_lib_prefix(args.symbol))
        print(str(e), file=sys.stderr)
        return 2
    except ValueError as e:
        _log_query("lookup_symbol", outcome="error", query=args.symbol)
        print(str(e), file=sys.stderr)
        return 2
    _log_query("lookup_symbol", outcome="hit", query=args.symbol, lib=_lib_prefix(args.symbol))
    print(json.dumps(info, indent=2))
    return 0


def _print_curated_part_matches(curated: list) -> None:
    """Curated-bundle hits for the search tools' stdout, ids paired.

    Both ids ride one line so the model adopts a bundle's symbol+footprint
    as a PAIR — pairing a bundle id with a stock id for the same part is
    exactly the KC-9EZE3S footprint/part mismatch.
    """
    print("curated bundles (use the symbol+footprint PAIR verbatim):")
    for part in curated:
        m = part.manifest
        print(
            f"  symbol {m.name}:{m.symbol_name}  "
            f"footprint {m.name}:{m.footprint_name}  "
            f"— {m.mpn}; {m.description} [{m.maturity}]"
        )


def _cmd_search_symbols(args: argparse.Namespace) -> int:
    curated = search_library_parts(args.query, Path.cwd())
    matches = search_symbols(args.query, limit=args.limit)
    _log_query(
        "search_symbols",
        outcome=("hit" if (curated or matches) else "miss"),
        query=args.query,
        n_matches=len(curated) + len(matches),
    )
    if not curated and not matches:
        print(
            f"no curated bundles or stock KiCad symbols match "
            f"{args.query!r}; try fewer or broader terms",
            file=sys.stderr,
        )
        return 0
    if curated:
        _print_curated_part_matches(curated)
        if matches:
            print("stock KiCad symbols:")
        else:
            # Silence here read as "no stock symbol exists" -- the model then
            # guessed a Library:Name and bounced at commit (2026-07-19 §5.6).
            print(
                f"no stock KiCad symbol matched ALL of {args.query!r} -- "
                "retry with fewer/simpler keywords (e.g. 'conn 01x03' for a "
                "3-pin header); never guess a Library:Name"
            )
    for sym in matches:
        print(sym)
    return 0


def _cmd_lookup_footprint(args: argparse.Namespace) -> int:
    try:
        info = lookup_footprint(args.footprint)
    except FootprintNotFoundError as e:
        _log_query(
            "lookup_footprint",
            outcome="miss",
            query=args.footprint,
            lib=_lib_prefix(args.footprint),
        )
        print(str(e), file=sys.stderr)
        return 2
    except ValueError as e:
        _log_query("lookup_footprint", outcome="error", query=args.footprint)
        print(str(e), file=sys.stderr)
        return 2
    _log_query(
        "lookup_footprint", outcome="hit", query=args.footprint, lib=_lib_prefix(args.footprint)
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_search_footprints(args: argparse.Namespace) -> int:
    curated = search_library_parts(args.query, Path.cwd())
    matches = search_footprints(args.query, limit=args.limit)
    _log_query(
        "search_footprints",
        outcome=("hit" if (curated or matches) else "miss"),
        query=args.query,
        n_matches=len(curated) + len(matches),
    )
    if not curated and not matches:
        print(
            f"no curated bundles or stock KiCad footprints match "
            f"{args.query!r}; try fewer or broader terms",
            file=sys.stderr,
        )
        return 0
    if curated:
        _print_curated_part_matches(curated)
        if matches:
            print("stock KiCad footprints:")
    for fp in matches:
        print(fp)
    return 0


def _cmd_list_leaves(_: argparse.Namespace) -> int:
    leaves = _load_library_leaves()
    block = _format_available_leaves_block(leaves)
    if block is None:
        print("(no leaves available in the library)")
        return 0
    print(block)
    return 0


def _cmd_list_parts(args: argparse.Namespace) -> int:
    query = (getattr(args, "query", None) or "").strip()
    if query:
        # Filtered view: the full table has grown past what a tool round
        # can carry (~55KB); a keyword slice keeps every bundle reachable.
        active = search_library_parts(query, Path.cwd(), limit=64)
        _log_query("list_parts", outcome="listed", n_active=len(active), query=query)
        if not active:
            print(f"(no library parts match {query!r}; run without a query for the full table)")
            return 0
    else:
        active, _broken = _load_library_parts(Path.cwd())
        _log_query("list_parts", outcome="listed", n_active=len(active))
    block = _format_available_parts_block(active, stock_floor=_bom_stock_floor())
    if block is None:
        print("(no parts available in the library)")
        return 0
    print(block)
    return 0


# LCSC part numbers as users paste them — bare (C7386355) or inside an
# lcsc.com / jlcpcb.com product URL (where they follow '_' or '/'). The
# lookarounds reject MPNs that merely embed a C+digits run (e.g. C8051F320).
# stage_bom_tools._LCSC_ID_RE mirrors this pattern for brief/answer scanning.
_LCSC_ID_RE = re.compile(r"(?<![A-Za-z0-9])C\d{4,8}(?![A-Za-z0-9])", re.IGNORECASE)

_EASYEDA_SEARCH_URL = "https://easyeda.com/api/components/search"
# easyeda.com serves this search to browsers only: bare library User-Agents
# get a WAF 403, a normal browser string does not. Same host the by-C# symbol/
# footprint/price fetches already rely on (jlcpcb.com's own search API is
# hard-blocked from datacenter IPs).
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _parse_easyeda_search(payload: dict) -> list[dict]:
    """Flatten an easyeda.com components/search payload into candidate rows
    ({lcsc, model, brand, package, description}) so selection and printing
    stay source-agnostic."""
    lists = ((payload or {}).get("result") or {}).get("lists") or {}
    rows: list[dict] = []
    seen: set[str] = set()
    for source in ("lcsc", "SMT"):
        for r in lists.get(source) or []:
            number = (r.get("lcsc") or {}).get("number") or (r.get("szlcsc") or {}).get("number")
            if not number or number in seen:
                continue
            seen.add(number)
            data_str = r.get("dataStr")
            c_para = (
                (data_str.get("head") or {}).get("c_para") or {}
                if isinstance(data_str, dict)
                else {}
            )
            rows.append(
                {
                    "lcsc": number,
                    "model": r.get("title") or c_para.get("name"),
                    "brand": c_para.get("Manufacturer"),
                    "package": c_para.get("package"),
                    "description": (r.get("description") or "")[:120] or None,
                }
            )
    return rows


def _search_easyeda_components(keyword: str, page_size: int = 10) -> list[dict] | None:
    """Keyword-search the LCSC catalog via easyeda.com.

    Returns parsed candidate rows, or None when the backend is unreachable —
    callers must distinguish that from [] (a genuine no-match) so the BOM
    agent stops burning retries on keyword variants when the network is down.
    """
    data = urllib.parse.urlencode(
        {
            "wd": keyword,
            "type": "3",
            "doctype[]": "2",
            "page": "1",
            "pageSize": str(page_size),
        }
    ).encode()
    req = urllib.request.Request(
        _EASYEDA_SEARCH_URL,
        data=data,
        headers={
            "User-Agent": _BROWSER_UA,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload.get("success"):
        return None
    return _parse_easyeda_search(payload)


def _pick_lcsc(mpn: str, results: list[dict]) -> dict | None:
    """Choose the single best search result for `mpn`, or None if
    ambiguous. Prefer an exact (case-insensitive) match on the part's
    model/MPN, breaking ties by stock (desc) then Basic-over-Extended. With
    no exact match but exactly one result, take it; otherwise return None so
    the caller surfaces the candidate list rather than guessing wrong."""
    target = (mpn or "").strip().upper()
    exact = [r for r in results if (r.get("model") or "").strip().upper() == target]
    if exact:
        exact.sort(key=lambda r: (-(r.get("stock") or 0), r.get("type") != "Basic"))
        best = exact[0]
        # A known-zero-stock exact hit while other candidates ARE in stock is
        # usually a placeholder catalog row (e.g. a bare family name like
        # "VL53L1X"); surface the candidate list so the orderable real MPN
        # wins. stock=None (source doesn't report it) never triggers this.
        if best.get("stock") == 0 and any(
            (r.get("stock") or 0) > 0 for r in results if r is not best
        ):
            return None
        return best
    if len(results) == 1:
        return results[0]
    return None


def _attach_retail(payload: dict, lcsc: str) -> dict:
    """Best-effort live lcsc.com retail stock on a lookup result, so the BOM
    model can self-select an in-stock part instead of being bounced by the
    §9.26 gate one commit later. ``retail_stock``/``retail_min_buy`` on
    success, ``retail: "unverified"`` on an outage; silent no-op when the
    retail check is disabled. One shared wrap: lcsc_retail.attach_stock."""
    return lcsc_retail.attach_stock(payload, lcsc, nullable=False)


def _cmd_lookup_lcsc_id(args: argparse.Namespace) -> int:
    """Resolve an MPN / keyword / pasted LCSC id-or-URL to an LCSC part number.

    Order: explicit C-number in the query (offline), parts-library manifests
    (offline, authoritative), the offline JLC catalog (jlcparts dump: stock,
    Basic/Extended, qty-1 price), then an easyeda.com keyword search (network).
    Prints JSON; exits 0 when a single LCSC id is resolved, 4 otherwise (with a
    candidate list to choose from). Lets the BOM stage own MPN->LCSC resolution
    without ad-hoc web lookup outside the deterministic resolver.
    """
    mpn = args.mpn
    target = mpn.strip().upper()

    # 0. The query already contains an LCSC id (bare, or inside a pasted
    #    lcsc.com/jlcpcb.com product URL): nothing to search.
    m = _LCSC_ID_RE.search(mpn)
    if m:
        lcsc = m.group(0).upper()
        _log_query("lookup_lcsc_id", outcome="hit", query=mpn, lcsc=lcsc, source="explicit-id")
        mpn_cache.put(mpn, lcsc, "explicit-id")
        print(
            json.dumps(
                _attach_retail(
                    {"ok": True, "mpn": mpn, "lcsc": lcsc, "source": "explicit-id"}, lcsc
                ),
                indent=2,
            )
        )
        return 0

    # 1. Parts-library manifests — authoritative and offline. Runs BEFORE the
    #    resolution cache so a freshly-vendored bundle always wins over any
    #    older cached resolution (a part can be re-vendored to a better LCSC id).
    active, _broken = _load_library_parts(Path.cwd())
    for part in active:
        man = part.manifest
        if (man.mpn or "").strip().upper() == target:
            lcsc = (man.sourcing or {}).get("lcsc")
            if lcsc:
                # Validate against offline catalog before trusting the manifest.
                # A fabricated C# from a bad bundle must never propagate.
                if jlcparts.available() and not jlcparts.lcsc_exists(lcsc):
                    _log_query(
                        "lookup_lcsc_id",
                        outcome="miss",
                        query=mpn,
                        lcsc=lcsc,
                        source="parts-library",
                        error="lcsc-not-in-catalog",
                    )
                    # Fall through — do NOT return a fabricated LCSC
                else:
                    # Catalog absent (degraded) OR LCSC exists → trust the manifest
                    _log_query(
                        "lookup_lcsc_id",
                        outcome="hit",
                        query=mpn,
                        lcsc=lcsc,
                        source="parts-library",
                        library_name=man.name,
                    )
                    mpn_cache.put(mpn, lcsc, "parts-library")
                    print(
                        json.dumps(
                            _attach_retail(
                                {
                                    "ok": True,
                                    "mpn": mpn,
                                    "lcsc": lcsc,
                                    "source": "parts-library",
                                    "name": man.name,
                                },
                                lcsc,
                            ),
                            indent=2,
                        )
                    )
                    return 0

    # 1b. Persistent MPN->LCSC resolution cache: a part resolved once on this
    #     machine resolves instantly, offline, on every later run, so a
    #     re-resolved MPN (e.g. BMP280, 47 lookups in one window) never hits the
    #     network/catalog again. Sits AFTER the authoritative parts-library tier
    #     (which can't be shadowed by a stale cache) and only ever holds precise
    #     identifiers — see mpn_cache.cacheable, which keeps fuzzy keyword
    #     searches out of the cache entirely. Stores only {lcsc, source, ts}.
    cached = mpn_cache.get(mpn)
    if cached and cached.get("lcsc"):
        cached_lcsc = cached["lcsc"]
        # A previously-resolved LCSC might be fabricated (from a bad library
        # bundle that has since been replaced). Validate before returning.
        if jlcparts.available() and not jlcparts.lcsc_exists(cached_lcsc):
            _log_query(
                "lookup_lcsc_id",
                outcome="miss",
                query=mpn,
                lcsc=cached_lcsc,
                source="mpn-cache",
                error="lcsc-not-in-catalog",
            )
            # Fall through — stale cache; let later tiers resolve it fresh
        else:
            _log_query(
                "lookup_lcsc_id", outcome="hit", query=mpn, lcsc=cached_lcsc, source="mpn-cache"
            )
            print(
                json.dumps(
                    _attach_retail(
                        {
                            "ok": True,
                            "mpn": mpn,
                            "lcsc": cached_lcsc,
                            "source": f"mpn-cache(via {cached.get('source', '?')})",
                        },
                        cached_lcsc,
                    ),
                    indent=2,
                )
            )
            return 0

    # 2. Offline JLC catalog (jlcparts dump) — richer than the network search
    #    (live stock, Basic/Extended, qty-1 price) and answers without network.
    #    Falls through only when the catalog is absent or has nothing.
    if jlcparts.available():
        results = jlcparts.search(mpn)
        if results:
            fields = ("lcsc", "model", "brand", "package", "stock", "type", "price", "description")
            best = _pick_lcsc(mpn, results)
            if best and best.get("lcsc"):
                # Veto a winner the §9.26 commit gate would reject anyway, so
                # the model picks a passing part NOW instead of adopting this
                # one and being bounced a commit later (the dominant BOM-retry
                # cost). Two disqualifiers, in the gate's own order: below the
                # JLC-assembly stock floor (offline, always checkable here), or
                # dry at the lcsc.com retail storefront (JLC stock alone isn't
                # orderable — KC-4AZ7PE). Retail outages fail open (same
                # convention as the gate); the floor read honors the 0-disable.
                floor = _bom_stock_floor()
                best_stock = best.get("stock") or 0
                veto_reason = None
                if floor and best_stock < floor:
                    veto_reason = (
                        f"exact match {best['lcsc']} has only "
                        f"{best_stock} in stock for JLCPCB assembly "
                        f"(< {floor} floor)"
                    )
                elif lcsc_retail.enabled():
                    try:
                        ok_retail, _info = lcsc_retail.in_stock(best["lcsc"], picky=False)
                        if not ok_retail:
                            veto_reason = (
                                f"exact match {best['lcsc']} is out "
                                f"of stock at the lcsc.com retail "
                                f"storefront"
                            )
                    except lcsc_retail.RetailUnavailable:
                        pass
                if veto_reason:
                    _log_query(
                        "lookup_lcsc_id",
                        outcome="miss",
                        query=mpn,
                        lcsc=best["lcsc"],
                        error="below-stock-floor",
                    )
                    # Sort the candidate list best-JLC-stock-first so the
                    # model's next pick clears the floor on the first try.
                    ranked = sorted(results, key=lambda r: r.get("stock") or 0, reverse=True)
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "mpn": mpn,
                                "candidates": [{k: r.get(k) for k in fields} for r in ranked],
                                "hint": f"{veto_reason}; a pick must clear {floor} "
                                f"JLCPCB-assembly stock AND be orderable at "
                                f"retail. Candidates are sorted by stock — "
                                f"pick the best-stocked one that fits and pass "
                                f"it to add_part_from_lcsc, or choose a "
                                f"different part.",
                            },
                            indent=2,
                        )
                    )
                    return 4
                _log_query(
                    "lookup_lcsc_id",
                    outcome="resolved",
                    query=mpn,
                    lcsc=best["lcsc"],
                    source="jlcparts",
                )
                mpn_cache.put(mpn, best["lcsc"], "jlcparts")
                print(
                    json.dumps(
                        _attach_retail(
                            {
                                "ok": True,
                                "mpn": mpn,
                                "lcsc": best["lcsc"],
                                "source": "jlcparts",
                                "match": {k: best.get(k) for k in fields},
                            },
                            best["lcsc"],
                        ),
                        indent=2,
                    )
                )
                return 0
            _log_query("lookup_lcsc_id", outcome="miss", query=mpn, n_candidates=len(results))
            print(
                json.dumps(
                    {
                        "ok": False,
                        "mpn": mpn,
                        "candidates": [{k: r.get(k) for k in fields} for r in results],
                        "hint": "no single exact match; pick the candidate that fits "
                        "(prefer in-stock) and pass it to add_part_from_lcsc",
                    },
                    indent=2,
                )
            )
            return 4

    # 3. easyeda.com keyword search — network, best-effort.
    results = _search_easyeda_components(mpn)
    if results is None:
        _log_query("lookup_lcsc_id", outcome="error", query=mpn, error="search-backend-unreachable")
        print(
            json.dumps(
                {
                    "ok": False,
                    "mpn": mpn,
                    "candidates": [],
                    "error": "part search backend unreachable",
                    "hint": "Do NOT retry other keywords — searches will keep failing "
                    "this session. Ask the user for an LCSC C-number (C#####) "
                    "or use the closest stock KiCad part and record the "
                    "substitution in assumptions.",
                },
                indent=2,
            )
        )
        return 4

    fields = ("lcsc", "model", "brand", "package", "description")
    best = _pick_lcsc(mpn, results)
    if best and best.get("lcsc"):
        _log_query(
            "lookup_lcsc_id", outcome="resolved", query=mpn, lcsc=best["lcsc"], source="easyeda"
        )
        mpn_cache.put(mpn, best["lcsc"], "easyeda")
        print(
            json.dumps(
                _attach_retail(
                    {
                        "ok": True,
                        "mpn": mpn,
                        "lcsc": best["lcsc"],
                        "source": "easyeda",
                        "match": {k: best.get(k) for k in fields},
                    },
                    best["lcsc"],
                ),
                indent=2,
            )
        )
        return 0

    _log_query("lookup_lcsc_id", outcome="miss", query=mpn, n_candidates=len(results))
    print(
        json.dumps(
            {
                "ok": False,
                "mpn": mpn,
                "candidates": [{k: r.get(k) for k in fields} for r in results[:10]],
                "hint": (
                    "pick a candidate and pass it to add-part --from-lcsc C<NNNNN>"
                    if results
                    else "no LCSC match; retry at most ONCE with the bare part family "
                    "(strip suffixes and descriptive words). If that misses too, "
                    "ask the user for a C-number or use the closest stock KiCad "
                    "part and record the substitution in assumptions."
                ),
            },
            indent=2,
        )
    )
    return 4


def _cmd_jlcparts_update(args: argparse.Namespace) -> int:
    """Download/refresh the offline JLC parts catalog."""
    try:
        stats = jlcparts.update(
            dest=Path(args.dest) if args.dest else None,
            base_url=args.base_url,
            min_stock=args.min_stock,
            progress=lambda msg: print(msg, file=sys.stderr),
        )
    except Exception as e:
        print(f"jlcparts-update failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, **stats}, indent=2))
    return 0


def _slugify_libname(s: str) -> str:
    """Lowercase + collapse non-alphanumeric runs into single dashes.

    The result must satisfy ``parts_library.PART_NAME_RE`` (at least two
    chars, starts with a letter, ends with letter or digit). If the input
    doesn't yield a valid slug, returns the empty string so the caller
    can prompt for an explicit ``--name``.
    """
    import re as _re

    out = _re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    from kicraft.parts_library import PART_NAME_RE

    return out if PART_NAME_RE.match(out) else ""


def _resolve_dest_dir(into: str) -> Path:
    if into == "home":
        return Path.home() / ".kicraft" / "parts"
    if into == "vendored":
        # The repo-shipped library itself: used when vendoring core-default
        # bundles (the slug/sanitize/3D logic is identical to the other tiers).
        from kicraft.parts_library.loader import vendored_parts_dir

        return vendored_parts_dir()
    return Path.cwd() / ".kicraft" / "parts"


def _scan_symbol_name(text: str) -> str | None:
    """Return the raw name of the first top-level (symbol "...") in a .kicad_sym.

    The returned string is the verbatim contents of the quotes — either an
    unprefixed name (``IP2368``) or a library-prefixed one (``OldLib:IP2368``).
    The caller strips the library prefix when deciding the bundle's
    ``symbol_name`` and passes both the raw and stripped forms to
    :func:`_normalize_symbol_text` so the embedded prefix can be rewritten.
    """
    import re as _re

    for m in _re.finditer(r'\(symbol\s+"([^"]+)"', text):
        raw = m.group(1)
        # Top-level symbols are followed by other top-level forms, not by an
        # immediate sub-symbol "<name>_<unit>_<style>" form. Skip sub-symbol
        # entries by detecting their numeric "<name>_<unit>_<style>" suffix.
        if _re.match(r"^.+_\d+_\d+$", raw):
            continue
        return raw
    return None


def _scan_footprint_name(text: str) -> str | None:
    """Return the name of the (footprint "...") block in a .kicad_mod file."""
    import re as _re

    m = _re.search(r'\(footprint\s+"([^"]+)"', text)
    return m.group(1) if m else None


def _normalize_symbol_text(text: str, original_name: str, target_name: str) -> str:
    """Rewrite (symbol "Old" ...) → (symbol "New" ...) once if names differ.

    Preserves library-wrapper boilerplate and sub-symbol references that
    embed the original name (``<name>_<unit>_1``) so KiCad still parses
    the resulting file as a complete unit.
    """
    if original_name == target_name:
        return text
    text = text.replace(f'(symbol "{original_name}"', f'(symbol "{target_name}"', 1)
    # Rename sub-symbol entries (`(symbol "Old_1_1" ...)`) so units stay
    # tied to their parent. Limit to forms that look like real units.
    import re as _re

    return _re.sub(
        r'\(symbol\s+"' + _re.escape(original_name) + r'_(\d+)_(\d+)"',
        lambda m: f'(symbol "{target_name}_{m.group(1)}_{m.group(2)}"',
        text,
    )


_KICAD_NAME_ILLEGAL_RE = re.compile(r"[^A-Za-z0-9_.+-]")


def _sanitize_kicad_name(name: str) -> str:
    """Strip characters illegal in a KiCad 'Library:Name' segment.

    A fetched part's symbol/footprint name comes from EasyEDA/LCSC (or a user
    file) and can contain characters outside the ``[A-Za-z0-9_.+-]`` set that
    ``BomPart``'s SYMBOL_RE / FOOTPRINT_RE allow — most commonly the ``#`` in
    EasyEDA symbol names like ``DS3231SN#_C722469`` — which makes the resulting
    ``Library:Name`` reference unusable in a BOM. Remove them so the reference
    (and the on-disk name it must match) is always legal.
    """
    return _KICAD_NAME_ILLEGAL_RE.sub("", name or "")


# Reference-designator classes whose symbol pins must be PASSIVE (KLC-style):
# connectors, switches, relays, terminal blocks, battery holders. easyeda2kicad
# routinely emits their pins typed 'input' (or 'unspecified'); a net carrying
# only such pins then fails ERC "Input pin not driven by any Output pins" --
# self-eval 2026-07-19 run_27: the vendored DIP switch's straps produced 3 ERC
# errors on an electrically-fine schematic. Signal-direction types are
# meaningless on electromechanical parts, so retyping them is a pure fix; the
# power_* / no_connect / free types are left alone (they carry deliberate ERC
# semantics a normalizer must not invent or destroy).
_PASSIVE_PIN_REF_PREFIXES = frozenset({"J", "P", "X", "CN", "K", "S", "SW", "BT", "TB"})
_MISTYPED_EMECH_PIN_RE = re.compile(r"\(pin (?:input|unspecified)(\s)")


def _symbol_reference_prefix(sym_text: str) -> str | None:
    """The letter prefix of the symbol's Reference property ('SW3' -> 'SW')."""
    m = re.search(r'\(property\s+"Reference"\s+"([A-Za-z]+)', sym_text)
    return m.group(1).upper() if m else None


def _normalize_emech_pin_types(sym_text: str) -> tuple[str, int]:
    """Retype input/unspecified pins to passive on electromechanical symbols.

    Applies only when the symbol's reference prefix marks a connector /
    switch / relay / battery class (``_PASSIVE_PIN_REF_PREFIXES``); returns
    ``(text, n_retyped)``.
    """
    if _symbol_reference_prefix(sym_text) not in _PASSIVE_PIN_REF_PREFIXES:
        return sym_text, 0
    return _MISTYPED_EMECH_PIN_RE.subn(r"(pin passive\1", sym_text)


def _sanitize_footprint_text(fp_text: str, raw_name: str) -> tuple[str, str]:
    """Return (sanitized_name, fp_text) with the in-file ``(footprint "...")``
    header rewritten to match, so the on-disk name stays consistent with the
    ``Library:Name`` the manifest declares."""
    name = _sanitize_kicad_name(raw_name)
    if name != raw_name:
        fp_text = fp_text.replace(f'(footprint "{raw_name}"', f'(footprint "{name}"', 1)
    return name, fp_text


_MODEL_STANZA_RE = re.compile(r'(\(model\s+")([^"]*)(")')

# Stock KiCad 3D models (passives etc.) resolve through the system install;
# bundle-local models resolve through the project copy synthesis stages.
_STOCK_3D_PREFIX = "${KICAD9_3DMODEL_DIR}/"

_DEFAULT_MODEL_STANZA = (
    '\t(model "{path}"\n'
    "\t\t(offset (xyz 0 0 0))\n"
    "\t\t(scale (xyz 1 1 1))\n"
    "\t\t(rotate (xyz 0 0 0))\n"
    "\t)\n"
)


def _model_stanza_paths(fp_text: str) -> list[str]:
    """All 3D model paths referenced by ``(model \"...\")`` stanzas, in order."""
    return [m.group(2) for m in _MODEL_STANZA_RE.finditer(fp_text)]


def _rewrite_model_stanza(fp_text: str, new_path: str) -> tuple[str, int]:
    """Point the footprint's ``(model ...)`` stanza(s) at *new_path*.

    Only the quoted path is replaced; offset/scale/rotate are preserved
    (they came from the original easyeda2kicad export and stay correct for
    the same model). When no stanza exists, a zero-transform stanza is
    appended before the closing paren so a freshly fetched model still gets
    referenced. Returns ``(new_text, stanza_count)``.
    """
    rewritten, n = _MODEL_STANZA_RE.subn(lambda m: m.group(1) + new_path + m.group(3), fp_text)
    if n:
        return rewritten, n
    trimmed = fp_text.rstrip()
    if not trimmed.endswith(")"):
        return fp_text, 0
    stanza = _DEFAULT_MODEL_STANZA.format(path=new_path)
    return trimmed[:-1] + stanza + ")\n", 1


def _check_3d_model_paths(part_dir: Path, part_name: str, fp_text: str) -> list[str]:
    """Problems with the footprint's 3D model references; empty if clean.

    Accepted forms: a stock ``${KICAD9_3DMODEL_DIR}/...`` reference
    (resolved by the system KiCad install) or
    ``${KIPRJMOD}/3dmodels/<part_name>/<file>`` backed by a real file in the
    bundle's ``3d/`` dir (synthesis copies it into the generated project).
    Anything else (notably the bare ``/NAME.wrl`` paths easyeda2kicad leaves
    when exported without a model path) cannot resolve anywhere.
    """
    problems: list[str] = []
    expected_prefix = f"${{KIPRJMOD}}/3dmodels/{part_name}/"
    for path in _model_stanza_paths(fp_text):
        if path.startswith(_STOCK_3D_PREFIX):
            continue
        if path.startswith(expected_prefix):
            basename = path[len(expected_prefix) :]
            if not basename or "/" in basename:
                problems.append(
                    f"3D model path {path!r} must be a flat file directly under {expected_prefix}"
                )
            elif not (part_dir / "3d" / basename).is_file():
                problems.append(
                    f"3D model path {path!r} has no backing file {part_dir / '3d' / basename}"
                )
            continue
        problems.append(
            f"3D model path {path!r} resolves nowhere: expected "
            f"{_STOCK_3D_PREFIX}... or {expected_prefix}<file>"
        )
    return problems


def _parse_sourcing_args(entries: list[str]) -> dict[str, str]:
    """Parse repeated ``--sourcing vendor=part_number`` into a dict.

    Raises ``ValueError`` with a useful message on malformed input.
    """
    from kicraft.parts_library import SOURCING_KEY_RE

    out: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"--sourcing entry {entry!r} missing '=' (expected vendor=part_number)"
            )
        key, _, value = entry.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if not value:
            raise ValueError(f"--sourcing entry {entry!r} has empty value")
        if not SOURCING_KEY_RE.match(key):
            raise ValueError(f"--sourcing vendor key {key!r} must be lowercase alphanumeric/dashes")
        out[key] = value
    return out


def _finalize_part_bundle(
    part_dir: Path,
    manifest: "PartManifest",  # noqa: F821 — forward ref to avoid top-level import
) -> None:
    """Write the manifest, recompute the content hash, write it again.

    Two writes is intentional: the first establishes a deterministic
    set of non-manifest files on disk, the second stores the hash of
    those files so subsequent verification passes.
    """
    from kicraft.parts_library import compute_content_hash, dump_manifest

    dump_manifest(manifest, part_dir)
    actual = compute_content_hash(part_dir)
    dump_manifest(manifest.model_copy(update={"content_hash": actual}), part_dir)


def _ensure_vendored_courtyard_clearance(
    pretty_dir: Path,
    footprint_name: str,
    *,
    min_clearance_mm: float = 0.2,
) -> None:
    """Footprint-hygiene check run when vendoring a part: rebuild a malformed
    (non-closing / self-intersecting) courtyard, then grow the courtyard so it
    clears every pad by ``min_clearance_mm``.

    A courtyard that sits at (or inside) its own pad copper -- or one whose
    drawn segments never form a closed area, so its bbox degenerates to a
    stroke-width sliver -- makes the part read as physically smaller than it
    is, which downstream board-outline / placement geometry treats as the
    part's extent. Repairing both at vendor time keeps that geometry honest.
    Best-effort: only re-saves (round-trips through pcbnew) when a change is
    actually needed, and skips silently if pcbnew is unavailable, so it never
    blocks a part fetch.
    """
    try:
        import pcbnew

        from kicraft.parts_library.footprint_courtyard import (
            ensure_courtyard_clears_pads,
            normalize_pth_pads_for_fab,
            repair_malformed_courtyard,
        )
    except ImportError:
        return
    try:
        fp = load_footprint_file(pcbnew, pretty_dir / f"{footprint_name}.kicad_mod")
        repaired = repair_malformed_courtyard(fp)
        grew = ensure_courtyard_clears_pads(fp, min_clearance_mm=min_clearance_mm)
        pth_changes = normalize_pth_pads_for_fab(fp)
        if pth_changes:
            print(
                f"add-part: normalized {footprint_name} PTH pad(s) to fab "
                f"floors: {'; '.join(pth_changes[:6])}",
                file=sys.stderr,
            )
        if repaired or grew or pth_changes:
            pcbnew.PCB_IO_KICAD_SEXPR().FootprintSave(str(pretty_dir), fp)
            if repaired:
                print(
                    f"add-part: rebuilt {footprint_name} malformed courtyard "
                    f"from its pads + body extent",
                    file=sys.stderr,
                )
            if grew:
                print(
                    f"add-part: grew {footprint_name} courtyard to clear pads by "
                    f">= {min_clearance_mm} mm",
                    file=sys.stderr,
                )
    except Exception as exc:  # noqa: BLE001 - hygiene check, never fatal
        print(
            f"add-part: courtyard clearance check skipped ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )


def _add_part_from_files(args: argparse.Namespace) -> int:
    """Bundle a part from user-supplied .kicad_sym + .kicad_mod files.

    Use this path when the part isn't on LCSC: the user obtains KiCad
    files from anywhere (SnapEDA web UI, Ultra Librarian, silicon-vendor
    sites, hand-edited) and points add-part at them. The bundle layout
    and manifest format are identical to the LCSC path.
    """
    from kicraft.parts_library import (
        PartManifest,
        Provenance,
    )

    sym_src = Path(args.symbol).expanduser().resolve()
    fp_src = Path(args.footprint).expanduser().resolve()

    if not sym_src.is_file():
        print(f"symbol file not found: {sym_src}", file=sys.stderr)
        return 2
    if not fp_src.is_file():
        print(f"footprint file not found: {fp_src}", file=sys.stderr)
        return 2
    if not args.mpn:
        print("--mpn is required when using --symbol/--footprint", file=sys.stderr)
        return 2

    sym_text = sym_src.read_text()
    fp_text = fp_src.read_text()

    raw_symbol_name = _scan_symbol_name(sym_text)
    if raw_symbol_name is None:
        print(
            f'no top-level (symbol "...") found in {sym_src}',
            file=sys.stderr,
        )
        return 2
    # The bundle's symbol_name is unprefixed — the bundle's library prefix is
    # the directory name, not whatever the source file used.
    stripped_symbol_name = raw_symbol_name.split(":", 1)[-1]
    symbol_name = _sanitize_kicad_name(args.symbol_name or stripped_symbol_name)

    footprint_name = _scan_footprint_name(fp_text)
    if footprint_name is None:
        print(
            f'no (footprint "...") found in {fp_src}',
            file=sys.stderr,
        )
        return 2
    footprint_name, fp_text = _sanitize_footprint_text(fp_text, footprint_name)

    try:
        sourcing = _parse_sourcing_args(args.sourcing or [])
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    libname = (
        (args.name and _slugify_libname(args.name))
        or _slugify_libname(args.mpn)
        or _slugify_libname(symbol_name)
    )
    if not libname:
        print(
            f"could not derive a valid library name from --mpn {args.mpn!r}; "
            f"rerun with --name <slug>",
            file=sys.stderr,
        )
        return 2

    dest_base = _resolve_dest_dir(args.into)
    part_dir = dest_base / libname
    if part_dir.exists() and not args.overwrite:
        print(
            f"part directory already exists: {part_dir}\n"
            f"  rerun with --overwrite to replace, or pass --name to use a "
            f"different slug",
            file=sys.stderr,
        )
        return 2
    if part_dir.exists() and args.overwrite:
        import shutil as _shutil

        _shutil.rmtree(part_dir)

    pretty_dir = part_dir / f"{libname}.pretty"
    pretty_dir.mkdir(parents=True, exist_ok=True)

    # Normalize the symbol so its bare name matches what the manifest declares
    # (no library prefix; matches the bundle's library-prefix convention).
    normalized_sym = _normalize_symbol_text(sym_text, raw_symbol_name, symbol_name)
    (part_dir / f"{libname}.kicad_sym").write_text(normalized_sym)
    (pretty_dir / f"{footprint_name}.kicad_mod").write_text(fp_text)
    _ensure_vendored_courtyard_clearance(pretty_dir, footprint_name)

    import datetime as _dt

    manifest = PartManifest(
        schema_version="1",
        name=libname,
        version="0.1.0",
        content_hash="sha256:" + "0" * 64,
        description=args.description or f"{args.mpn} (imported)",
        mpn=args.mpn,
        sourcing=sourcing,
        datasheet_url=args.datasheet_url,
        tags=list(args.tag or []),
        watch_out_for=args.watch_out_for,
        maturity=args.maturity,
        symbol_name=symbol_name,
        footprint_name=footprint_name,
        kicad_version_min="9.0.0",
        provenance=Provenance(
            source="file-import",
            source_project_stem=None,
            added_at=_dt.datetime.now(_dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            kicad_version="9.0.0",
        ),
    )
    _finalize_part_bundle(part_dir, manifest)
    _warn_undetectable_mouth(part_dir, libname, footprint_name)

    print(
        f"OK added {libname}@0.1.0 -> {part_dir}\n"
        f"  symbol:    {libname}:{symbol_name}\n"
        f"  footprint: {libname}:{footprint_name}\n"
        f"  mpn:       {manifest.mpn}\n"
        f"  sourcing:  {', '.join(f'{k}:{v}' for k, v in sourcing.items()) or '—'}\n"
        f"  tier:      {args.into}\n"
        f"  maturity:  {manifest.maturity}"
    )
    return 0


def _mouth_undetectable(loaded_fp, pcbnew) -> bool:
    """True when a deep-bodied holed footprint exposes no detectable opening
    direction: the placer cannot aim it at a board edge and the facing fab
    gate cannot verify it. Core predicate of validate-part check (7), shared
    with the add-part paths because auto-fetched bundles never pass through
    validate-part (KC-3WN46Z: a home-tier LCSC USB-A shipped with no marker,
    leaving the fab gate able only to warn 'unverifiable')."""
    from kicraft.autoplacer.hardware.adapter import detect_opening_direction

    if not any(p.HasHole() for p in loaded_fp.Pads()):
        return False
    bb = loaded_fp.GetBoundingBox(False, False)
    depth = min(pcbnew.ToMM(bb.GetWidth()), pcbnew.ToMM(bb.GetHeight()))
    return depth > 3.0 and detect_opening_direction(loaded_fp) is None


def _warn_undetectable_mouth(part_dir: Path, libname: str, footprint_name: str) -> None:
    """Add-part-time mirror of validate-part check (7). Warning only (vertical
    parts legitimately have no mouth); best-effort when pcbnew is absent."""
    try:
        import pcbnew
    except ImportError:
        return
    try:
        loaded = load_footprint_file(
            pcbnew, part_dir / f"{libname}.pretty" / f"{footprint_name}.kicad_mod"
        )
    except Exception:  # noqa: BLE001 -- a lint must never fail the fetch
        return
    if not _mouth_undetectable(loaded, pcbnew):
        return
    print(
        f"WARNING {libname}: deep-bodied holed footprint '{footprint_name}' "
        f"has no detectable opening direction. If this is a side-entry "
        f"(90-degree) connector (screw terminal, barrel/BNC jack, right-angle "
        f"header, USB receptacle), add an fp_text 'PCB Edge' on Dwgs.User at "
        f"the wire-entry face and rerun `validate-part {libname} "
        f"--update-hash` -- otherwise the placer cannot aim it at the board "
        f"edge and the fab gate cannot verify it. Vertical/top-entry parts "
        f"can ignore this.",
        file=sys.stderr,
    )


def _cmd_research_part(args: argparse.Namespace) -> int:
    """Research a part for a demanded class and record it, so the class stops being a dead end.

    Exit 0 when a part was researched, 1 when the class is already covered or nothing usable was
    found -- either way the class's own gates stay in charge of what happens next.
    """
    from kicraft.design.part_research import DEFAULT_MIN_STOCK, research_part_for_class

    result = research_part_for_class(
        args.component_class,
        keywords=tuple(args.keyword or ()),
        package=args.package,
        min_stock=DEFAULT_MIN_STOCK if args.min_stock is None else args.min_stock,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ok": result is not None,
                    "component_class": args.component_class,
                    "identity": result.identity if result else None,
                    "lcsc": result.lcsc if result else None,
                    "symbol": result.symbol if result else None,
                    "footprint": result.footprint if result else None,
                    "reason": result.reason if result else "already covered, or nothing qualified",
                    "operating_limits": dict(result.limits) if result else {},
                },
                indent=2,
            )
        )
        return 0 if result else 1
    if result is None:
        print(
            f"no part researched for {args.component_class!r}: the class is already covered, or no "
            "catalog row matched it with enough stock"
        )
        return 1
    print(f"researched {result.identity} for the class {args.component_class!r}")
    print(f"  LCSC    : {result.lcsc}")
    print(f"  symbol  : {result.symbol}")
    print(f"  footprint: {result.footprint}")
    print(f"  why     : {result.reason}")
    print(f"  ratings : {result.ratings_note()}")
    print(f"  recorded: {result.as_record_note()}")
    return 0


def _cmd_add_part(args: argparse.Namespace) -> int:
    """Bundle a part for the parts library, from LCSC or from supplied files.

    Two dispatch modes:

    - ``--from-lcsc C<NNNNN>`` — fetch from EasyEDA via the easyeda2kicad
      library. Self-contained; no other args needed in the simple case.
    - ``--symbol PATH --footprint PATH --mpn MPN`` — bundle user-supplied
      KiCad files (from SnapEDA web UI, Ultra Librarian, vendor sites,
      hand-edited, etc.). Vendor-agnostic; works without credentials.

    Both paths write the canonical layout::

        <dest>/<libname>/manifest.json
        <dest>/<libname>/<libname>.kicad_sym
        <dest>/<libname>/<libname>.pretty/<footprint_name>.kicad_mod

    and finalize with the content_hash. After this runs, ``list-parts``
    shows the new entry and the resolver picks it up the next time a
    BOM references ``<libname>:<sym>``.
    """
    using_lcsc = bool(args.from_lcsc)
    using_files = bool(args.symbol or args.footprint)
    if using_lcsc and using_files:
        print(
            "add-part: --from-lcsc and --symbol/--footprint are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    if using_files:
        if not (args.symbol and args.footprint):
            print(
                "add-part: --symbol and --footprint must be supplied together",
                file=sys.stderr,
            )
            return 2
        return _add_part_from_files(args)
    if not using_lcsc:
        print(
            "add-part requires either --from-lcsc <ID> OR --symbol PATH --footprint PATH --mpn MPN",
            file=sys.stderr,
        )
        return 2

    try:
        from easyeda2kicad.easyeda.easyeda_api import EasyedaApi
        from easyeda2kicad.easyeda.easyeda_importer import (
            Easyeda3dModelImporter,
            EasyedaFootprintImporter,
            EasyedaSymbolImporter,
        )
        from easyeda2kicad.kicad.export_kicad_3d_model import Exporter3dModelKicad
        from easyeda2kicad.kicad.export_kicad_footprint import ExporterFootprintKicad
        from easyeda2kicad.kicad.export_kicad_symbol import ExporterSymbolKicad
    except ImportError as exc:
        print(
            f"easyeda2kicad not installed in this Python environment: {exc}\n"
            f"install with: pip install easyeda2kicad",
            file=sys.stderr,
        )
        return 2

    from kicraft.parts_library import PartManifest, Provenance

    lcsc_id = args.from_lcsc

    # Validate LCSC ID exists in offline catalog before fetching.
    # A fabricated C# (e.g. EasyEDA-internal placeholder) slips through the
    # EasyEDA API search fallback and produces a bundle with an unresolvable
    # part number that can never be priced.
    if jlcparts.available() and not jlcparts.lcsc_exists(lcsc_id):
        print(
            f"error: LCSC {lcsc_id} not found in the offline parts catalog.\n"
            f"  Verify the part number or run `kicraft jlcparts-update` to refresh.\n"
            f"  If this is a new part not yet in the catalog, retry after updating.",
            file=sys.stderr,
        )
        return 2
    if not jlcparts.available():
        print(
            f"warning: offline parts catalog not available — proceeding with "
            f"{lcsc_id} without catalog validation",
            file=sys.stderr,
        )
    print(f"fetching {lcsc_id} from EasyEDA/LCSC...", file=sys.stderr)
    api = EasyedaApi(use_cache=False)
    cad_data = api.get_cad_data_of_component(lcsc_id=lcsc_id)
    if not cad_data:
        print(f"EasyEDA returned no data for {lcsc_id}", file=sys.stderr)
        return 2

    ee_symbol = EasyedaSymbolImporter(easyeda_cp_cad_data=cad_data).get_symbol()
    ee_footprint = EasyedaFootprintImporter(easyeda_cp_cad_data=cad_data).get_footprint()

    # Derive the library name from --name, then MPN, then symbol info name.
    libname = (
        (args.name and _slugify_libname(args.name))
        or _slugify_libname(ee_symbol.info.mpn or "")
        or _slugify_libname(ee_symbol.info.name or "")
    )
    if not libname:
        print(
            f"could not derive a valid library name from MPN "
            f"{ee_symbol.info.mpn!r} or symbol name {ee_symbol.info.name!r}; "
            f"rerun with --name <slug> (lowercase, alphanumeric, dashes)",
            file=sys.stderr,
        )
        return 2

    part_dir = _resolve_dest_dir(args.into) / libname
    if part_dir.exists() and not args.overwrite:
        print(
            f"part directory already exists: {part_dir}\n"
            f"  rerun with --overwrite to replace, or pass --name to use a "
            f"different slug",
            file=sys.stderr,
        )
        return 2
    if part_dir.exists() and args.overwrite:
        import shutil as _shutil

        _shutil.rmtree(part_dir)

    pretty_dir = part_dir / f"{libname}.pretty"
    pretty_dir.mkdir(parents=True, exist_ok=True)

    # Symbol: write to <libname>.kicad_sym (fresh file).
    sym_path = part_dir / f"{libname}.kicad_sym"
    sym_exporter = ExporterSymbolKicad(symbol=ee_symbol, lib_path=str(sym_path), custom_fields={})
    if not sym_exporter.save_to_lib(
        lib_path=str(sym_path), footprint_lib_name=libname, overwrite=True
    ):
        print(f"failed to write symbol for {lcsc_id}", file=sys.stderr)
        return 2
    # EasyEDA symbol names can carry characters illegal in a KiCad 'Library:Name'
    # (e.g. the '#' in 'DS3231SN#_C722469'), which fails BomPart's SYMBOL_RE. Sanitize
    # the reference and rewrite the on-disk (symbol "...") header to match.
    # Trust the FILE for the starting name, not ee_symbol.info.name: the
    # exporter itself mangles some characters when writing (a '/' in the MPN
    # lands as '_', e.g. 'PD15-22C/TR8' -> 'PD15-22C_TR8'), and a manifest
    # symbol_name derived from info.name would then never match the file.
    sym_text = sym_path.read_text()
    raw_symbol_name = _scan_symbol_name(sym_text) or ee_symbol.info.name
    symbol_name = _sanitize_kicad_name(raw_symbol_name)
    if symbol_name != raw_symbol_name:
        sym_text = _normalize_symbol_text(sym_text, raw_symbol_name, symbol_name)
        sym_path.write_text(sym_text)
    # Electromechanical parts (connector/switch/relay/battery prefixes) must
    # carry PASSIVE pins; the EasyEDA export types them 'input', which makes
    # every strap/jack net an ERC error downstream.
    sym_text, retyped = _normalize_emech_pin_types(sym_text)
    if retyped:
        sym_path.write_text(sym_text)
        print(
            f"normalized {retyped} mistyped pin(s) to passive (electromechanical symbol, ERC-safe)"
        )

    # 3D model: fetched by default so the bundle renders with a body in the
    # board's 3D view. A missing or failed download must never fail the part
    # fetch; the footprint is then written without any (model ...) stanza.
    model_basename: str | None = None
    if not args.no_3d:
        try:
            ee_model = Easyeda3dModelImporter(
                easyeda_cp_cad_data=cad_data, download_raw_3d_model=True
            ).output
            exporter_3d = Exporter3dModelKicad(model_3d=ee_model)
            if exporter_3d.output is not None and exporter_3d.export(
                output_dir=str(part_dir / "3d")
            ):
                raw_model = exporter_3d.output.name
                safe_model = _sanitize_kicad_name(raw_model)
                if safe_model != raw_model:
                    for ext in (".wrl", ".step"):
                        src = part_dir / "3d" / f"{raw_model}{ext}"
                        if src.is_file():
                            src.replace(part_dir / "3d" / f"{safe_model}{ext}")
                if (part_dir / "3d" / f"{safe_model}.wrl").is_file():
                    model_basename = f"{safe_model}.wrl"
        except Exception as exc:  # noqa: BLE001 - network/parse errors
            print(
                f"3D model fetch failed for {lcsc_id}: {exc}; continuing "
                f"without (re-run `fetch-3d` on the bundle later)",
                file=sys.stderr,
            )
        if model_basename is None:
            print(
                f"no 3D model for {lcsc_id}; the bundle will render without "
                f"a body (re-run `fetch-3d` or drop files into 3d/ later)",
                file=sys.stderr,
            )

    # Footprint: write into the .pretty dir, its model stanza pointing at the
    # project-relative path synthesis stages into generated projects.
    raw_footprint_name = ee_footprint.info.name
    footprint_name = _sanitize_kicad_name(raw_footprint_name)
    fp_path = pretty_dir / f"{footprint_name}.kicad_mod"
    fp_exporter = ExporterFootprintKicad(footprint=ee_footprint)
    if model_basename is None:
        # Suppress the stanza entirely: exporting with an empty model path
        # would emit the old broken bare "/NAME.wrl" reference.
        fp_exporter.output.model_3d = None
    fp_exporter.export(
        footprint_full_path=str(fp_path),
        model_3d_path=f"${{KIPRJMOD}}/3dmodels/{libname}",
    )
    if footprint_name != raw_footprint_name:
        _, fp_fixed = _sanitize_footprint_text(fp_path.read_text(), raw_footprint_name)
        fp_path.write_text(fp_fixed)
    if model_basename is not None:
        # The stanza was written with EasyEDA's raw model name; repoint it at
        # the (possibly sanitized) file we actually have on disk.
        fp_text = fp_path.read_text()
        fp_fixed, _count = _rewrite_model_stanza(
            fp_text, f"${{KIPRJMOD}}/3dmodels/{libname}/{model_basename}"
        )
        if fp_fixed != fp_text:
            fp_path.write_text(fp_fixed)

    _ensure_vendored_courtyard_clearance(pretty_dir, footprint_name)

    # Compose the manifest, then compute content_hash and rewrite once.
    # The fetched id goes into ``sourcing.lcsc`` ONLY when the offline catalog
    # can verify it. EasyEDA serves parts under ids the jlcparts dump does not
    # carry (e.g. C99xxxxxxx preferred-extended rows); writing such an id as a
    # claim makes ``_unresolved_lcsc`` reject every BOM that uses the bundle,
    # with no move the model can make to fix it (self-eval 2026-07-19 run_20:
    # a freshly-fetched OLED looped fetch->reject to retry exhaustion). The
    # symbol/footprint stay fully usable; §9.26 still owns orderability of
    # whatever the BOM actually pins.
    sourcing: dict[str, str] = {}
    if jlcparts.available() and not jlcparts.lcsc_exists(lcsc_id):
        print(
            f"note: {lcsc_id} is not in the offline parts catalog -- bundling "
            f"the symbol/footprint without a sourcing.lcsc claim (pick an "
            f"orderable C# in the BOM's sourcing_note instead)"
        )
    else:
        sourcing["lcsc"] = lcsc_id
    try:
        sourcing.update(_parse_sourcing_args(args.sourcing or []))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    description = args.description or (
        ee_symbol.info.description
        or f"{ee_symbol.info.manufacturer or ''} {ee_symbol.info.mpn or ''}".strip()
        or f"part {symbol_name}"
    )
    datasheet = args.datasheet_url or ee_symbol.info.datasheet or None
    if datasheet and not (datasheet.startswith("http://") or datasheet.startswith("https://")):
        datasheet = None

    import datetime as _dt

    manifest = PartManifest(
        schema_version="1",
        name=libname,
        version="0.1.0",
        content_hash="sha256:" + "0" * 64,
        description=description,
        mpn=ee_symbol.info.mpn or symbol_name,
        sourcing=sourcing,
        datasheet_url=datasheet,
        tags=list(args.tag or []),
        watch_out_for=args.watch_out_for,
        maturity=args.maturity,
        symbol_name=symbol_name,
        footprint_name=footprint_name,
        kicad_version_min="9.0.0",
        provenance=Provenance(
            source="easyeda2kicad",
            source_project_stem=None,
            added_at=_dt.datetime.now(_dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            kicad_version="9.0.0",
        ),
    )
    _finalize_part_bundle(part_dir, manifest)
    _warn_undetectable_mouth(part_dir, libname, footprint_name)
    _log_query(
        "add_part_from_lcsc",
        outcome="fetched",
        query=lcsc_id,
        lcsc=lcsc_id,
        library_name=libname,
        into=args.into,
        maturity=manifest.maturity,
    )

    print(
        f"OK added {libname}@0.1.0 -> {part_dir}\n"
        f"  symbol:    {libname}:{symbol_name}\n"
        f"  footprint: {libname}:{footprint_name}\n"
        f"  mpn:       {manifest.mpn}\n"
        f"  sourcing:  {', '.join(f'{k}:{v}' for k, v in sourcing.items())}\n"
        f"  tier:      {args.into}\n"
        f"  maturity:  {manifest.maturity}"
    )
    return 0


def _cmd_promote_part(args: argparse.Namespace) -> int:
    """Raise a bundle's maturity badge.

    Recomputes ``content_hash`` from the current files while it writes the new
    badge, so promoting to ``production`` right after dropping in a 3D model
    re-blesses the bundle in one step (a stale hash would otherwise mark it
    broken). With files unchanged the hash is identical, so a plain
    prototype -> reviewed bump is effectively metadata-only. Promoting to
    ``production`` requires a real 3D model (``3d/*.step|stp|wrl``).
    """
    from kicraft.parts_library import compute_content_hash, dump_manifest, load_manifest
    from kicraft.parts_library.loader import (
        home_parts_dir,
        project_parts_dir,
        vendored_parts_dir,
    )

    base = {
        "project": lambda: project_parts_dir(Path.cwd()),
        "home": home_parts_dir,
        "vendored": vendored_parts_dir,
    }[args.tier]()
    part_dir = base / args.name
    if not (part_dir / "manifest.json").is_file():
        print(f"no bundle {args.name!r} in {args.tier} tier ({part_dir})", file=sys.stderr)
        return 2
    try:
        manifest = load_manifest(part_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"could not read manifest for {args.name!r}: {exc}", file=sys.stderr)
        return 2

    if args.to == "production":
        model_dir = part_dir / "3d"
        models = (
            [p for p in model_dir.glob("*") if p.suffix.lower() in {".step", ".stp", ".wrl"}]
            if model_dir.is_dir()
            else []
        )
        if not models:
            print(
                f"refusing to promote {args.name!r} to production: no 3D model found "
                f"(expected {part_dir}/3d/*.step|*.stp|*.wrl). Add one first.",
                file=sys.stderr,
            )
            return 2

    old = manifest.maturity
    new_hash = compute_content_hash(part_dir)
    if old == args.to and manifest.content_hash == new_hash:
        print(f"{args.name} is already {args.to} ({part_dir})")
        return 0
    dump_manifest(
        manifest.model_copy(update={"maturity": args.to, "content_hash": new_hash}),
        part_dir,
    )
    print(f"promoted {args.name}: {old} -> {args.to}  ({part_dir})")
    return 0


def _edge_marker_contradiction(loaded_fp) -> str | None:
    """Check (9) core: an explicit 'Board Edge'/'PCB Edge' marker whose side
    is contradicted by strong artwork evidence.

    Detection rule 1 makes the marker authoritative, so a marker on the
    wrong side silently fabs every board with the connector mouth pointing
    inboard while the fab gate (same marker) agrees with the placer
    (KC-DVA3UP: the BNC marker was planted from a 3D render whose WRL was
    itself 180 deg off the 2D artwork, so the render "looked right").

    Contradiction = the body artwork (courtyard + fab) extends far past the
    pad cluster on the side OPPOSITE the marker: a mouth-length feature
    (barrel, plug, thread) pointing away from the claimed board edge. Small
    backward overhangs stay legal -- screw terminals genuinely have their
    body behind the wire-entry mouth, which is what the marker mechanism
    exists to express.

    Returns a human-readable defect string, or None when consistent.
    """
    import pcbnew

    pad_xs = [pcbnew.ToMM(p.GetPosition().x) for p in loaded_fp.Pads()]
    pad_ys = [pcbnew.ToMM(p.GetPosition().y) for p in loaded_fp.Pads()]
    if not pad_xs:
        return None
    body_xs, body_ys = [], []
    for item in loaded_fp.GraphicalItems():
        if item.GetLayer() not in (pcbnew.F_CrtYd, pcbnew.F_Fab):
            continue
        try:
            body_xs.append(pcbnew.ToMM(item.GetStart().x))
            body_xs.append(pcbnew.ToMM(item.GetEnd().x))
            body_ys.append(pcbnew.ToMM(item.GetStart().y))
            body_ys.append(pcbnew.ToMM(item.GetEnd().y))
        except Exception:
            continue
    marker = None
    for item in loaded_fp.GraphicalItems():
        if item.GetLayer() != pcbnew.Dwgs_User:
            continue
        try:
            text = item.GetText()
        except Exception:
            continue
        if text and "edge" in text.lower():
            marker = item
            break
    if marker is None or not body_xs:
        return None
    pad_cx = (min(pad_xs) + max(pad_xs)) / 2
    pad_cy = (min(pad_ys) + max(pad_ys)) / 2
    tp = marker.GetPosition()
    off_x = pcbnew.ToMM(tp.x) - pad_cx
    off_y = pcbnew.ToMM(tp.y) - pad_cy
    if abs(off_x) > abs(off_y):
        marker_dir = 0 if off_x > 0 else 180
    else:
        marker_dir = 90 if off_y > 0 else 270
    ext = {
        0: max(body_xs) - max(pad_xs),
        180: min(pad_xs) - min(body_xs),
        90: max(body_ys) - max(pad_ys),
        270: min(pad_ys) - min(body_ys),
    }
    opposite = (marker_dir + 180) % 360
    if ext[opposite] >= 10.0 and ext[opposite] > ext[marker_dir] + 5.0:
        return (
            f"edge marker points {marker_dir} deg from the pad cluster, but "
            f"the body artwork extends {ext[opposite]:.1f} mm past the pads "
            f"on the OPPOSITE side (vs {ext[marker_dir]:.1f} mm on the marker "
            f"side) -- a mouth-length feature pointing away from the claimed "
            f"board edge"
        )
    return None


def _cmd_validate_part(args: argparse.Namespace) -> int:
    """Validate a parts-library directory: schema, files, content_hash.

    Checks, in order: (1) the manifest parses and the directory
    name matches ``name``; (2) the symbol + footprint files declared in
    the manifest exist and parse; (3) every footprint ``(model ...)`` path
    resolves (stock ``${KICAD9_3DMODEL_DIR}`` reference, or a
    ``${KIPRJMOD}/3dmodels/<name>/`` path backed by a file in the bundle's
    ``3d/`` dir; footprints with no stanza pass); (4) the recomputed
    content_hash matches the value stored in the manifest. With
    ``--update-hash``, recompute and rewrite the manifest's
    ``content_hash`` instead of failing (used when authoring a new part
    or after deliberate edits).
    """
    from pydantic import ValidationError as _PydValidationError

    from kicraft.parts_library import (
        compute_content_hash,
        dump_manifest,
        footprint_file_path,
        load_manifest,
        manifest_path,
        symbol_file_path,
    )

    part_dir = Path(args.path).resolve()
    if not part_dir.is_dir():
        print(f"not a directory: {part_dir}", file=sys.stderr)
        return 2

    if not manifest_path(part_dir).is_file():
        print(f"missing manifest.json in {part_dir}", file=sys.stderr)
        return 2

    try:
        manifest = load_manifest(part_dir)
    except _PydValidationError as e:
        print(f"manifest schema error:\n{e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 — JSON decode etc.
        print(f"manifest read error: {e}", file=sys.stderr)
        return 2

    if part_dir.name != manifest.name:
        print(
            f"directory name {part_dir.name!r} does not match manifest name {manifest.name!r}",
            file=sys.stderr,
        )
        return 2

    sym = symbol_file_path(part_dir)
    if not sym.is_file():
        print(f"missing symbol file {sym}", file=sys.stderr)
        return 2
    sym_text = sym.read_text()
    needle = f'(symbol "{manifest.symbol_name}"'
    if needle not in sym_text:
        print(
            f"symbol {manifest.symbol_name!r} not found in {sym.name}",
            file=sys.stderr,
        )
        return 2

    fp = footprint_file_path(part_dir, manifest.footprint_name)
    if not fp.is_file():
        print(f"missing footprint file {fp}", file=sys.stderr)
        return 2
    fp_text = fp.read_text()
    if "(footprint " not in fp_text and "(module " not in fp_text:
        print(
            f"footprint file {fp} does not contain a (footprint ...) or (module ...) block",
            file=sys.stderr,
        )
        return 2

    problems = _check_3d_model_paths(part_dir, manifest.name, fp_text)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(
            "  fix with `fetch-3d <part-dir>` (or hand-edit the stanza "
            "to a stock ${KICAD9_3DMODEL_DIR} model) and rerun",
            file=sys.stderr,
        )
        return 2

    # (5) The footprint's courtyard must form a usable keep-out: a malformed
    # (non-closing / self-intersecting) courtyard degenerates to a sliver that
    # downstream placement reads as the part's physical extent. pcbnew-gated:
    # skipped (not failed) when KiCad bindings are unavailable.
    try:
        import pcbnew as _pcbnew

        from kicraft.parts_library.footprint_courtyard import (
            malformed_courtyard_layers,
        )
    except ImportError:
        _pcbnew = None
    if _pcbnew is not None:
        try:
            loaded_fp = load_footprint_file(
                _pcbnew, fp.parent / f"{manifest.footprint_name}.kicad_mod"
            )
        except FootprintNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        bad_layers = malformed_courtyard_layers(loaded_fp)
        if bad_layers:
            names = ", ".join(_pcbnew.BOARD.GetStandardLayerName(layer) for layer in bad_layers)
            print(
                f"malformed courtyard on {names}: the drawn segments do not "
                f"form a closed keep-out (placement would read the part as a "
                f"sliver)\n  fix by re-vendoring (`add-part` now rebuilds it) "
                f"or hand-editing the courtyard, then rerun with --update-hash",
                file=sys.stderr,
            )
            return 2

        # (6) Every PTH pad must meet the generated boards' fab floors
        # (drill >= 0.30 mm min hole, annular >= min ring). Sub-floor pads
        # fail board DRC outright (drill_out_of_range / annular_width --
        # batch 20260716T011056Z run_22/run_06). The stamp seam normalizes
        # them in memory, so this check keeps the LIBRARY file honest too.
        if loaded_fp is not None:
            from kicraft.parts_library.footprint_courtyard import (
                normalize_pth_pads_for_fab,
            )

            pth_needed = normalize_pth_pads_for_fab(loaded_fp)
            if pth_needed:
                for line in pth_needed[:10]:
                    print(f"PTH pad below fab floor: {line}", file=sys.stderr)
                print(
                    "  fix by re-vendoring (`add-part` now normalizes PTH "
                    "pads) or hand-editing, then rerun with --update-hash",
                    file=sys.stderr,
                )
                return 2

        # (7) Deep-bodied TH connector with NO detectable opening direction:
        # the placer cannot orient it toward the board edge and the fab gate
        # cannot verify it -- it ships at whatever rotation the solver happens
        # to pick (KC-YJ7Q69: 3P screw terminal facing along the edge;
        # KC-MUSEUD: BNC elbow 180 degrees wrong). Warning, not a failure:
        # vertical/top-entry parts (banana jacks, vertical JST) legitimately
        # have no mouth. For any side-entry (90-degree) connector, add an
        # authoritative marker on the wire-entry side.
        if loaded_fp is not None and _mouth_undetectable(loaded_fp, _pcbnew):
            print(
                f"WARNING {manifest.name}: deep-bodied holed footprint "
                f"'{manifest.footprint_name}' has no detectable opening "
                f"direction. If this is a side-entry (90-degree) connector "
                f"(screw terminal, barrel/BNC jack, right-angle header, "
                f"USB receptacle), add an fp_text 'PCB Edge' on Dwgs.User "
                f"at the wire-entry face, then rerun with --update-hash -- "
                f"otherwise the placer cannot aim it at the board edge and "
                f"the fab gate cannot verify it. Vertical/top-entry parts "
                f"can ignore this.",
                file=sys.stderr,
            )

        # (9) Explicit edge marker contradicted by strong artwork evidence:
        # rule 1 makes the marker authoritative for placer AND fab gate, so
        # a wrong-side marker fabs every board with the mouth inboard while
        # every gate self-consistently agrees (KC-DVA3UP / KC-MUSEUD BNC).
        # Hard failure: if a genuine part trips this, bring pins-in-holes
        # render evidence before widening the threshold.
        if loaded_fp is not None:
            _contra = _edge_marker_contradiction(loaded_fp)
            if _contra:
                print(
                    f"edge-marker contradiction on "
                    f"'{manifest.footprint_name}': {_contra}\n"
                    f"  the marker side is treated as the mating mouth by the "
                    f"placer and the connector_facings fab gate; verify the "
                    f"true mouth side against the pads/pins (NOT a 3D render "
                    f"-- the model itself can be rotated) and move the "
                    f"marker, then rerun with --update-hash",
                    file=sys.stderr,
                )
                return 2

    # (10) Vendored .wrl and .step must sit in the SAME native frame: the
    # footprint's single (model ...) transform is applied to both (the fab
    # STEP export substitutes the same-named .step for the .wrl ref), so a
    # frame-shifted .step embeds this part's solid detached from the board
    # in every fab package. easyeda2kicad bakes its placement into the WRL
    # but stores the STEP raw from LCSC, so freshly fetched bundles are
    # frequently off (2026-07-21 sweep: 31/93 vendored bundles, up to
    # 49.5 mm). Genuinely different artwork between the two files passes --
    # see frame_mismatch's displaced-copy logic.
    _3d_dir = part_dir / "3d"
    _wrls = sorted(_3d_dir.glob("*.wrl")) if _3d_dir.is_dir() else []
    _steps = (
        sorted(_3d_dir.glob("*.step")) + sorted(_3d_dir.glob("*.stp")) if _3d_dir.is_dir() else []
    )
    if _wrls and _steps:
        from kicraft.parts_library.model_frames import frame_mismatch

        _frame_reason = frame_mismatch(_wrls[0], _steps[0])
        if _frame_reason:
            print(
                f"{manifest.name}: {_frame_reason}\n"
                f"  the fab STEP export would embed this part detached from "
                f"the board; re-frame the .step with "
                f"scripts/restep_model_frames.py (--fit, adjudicate, --apply), "
                f"then rerun with --update-hash",
                file=sys.stderr,
            )
            return 2

    # (8) Electromechanical symbol with signal-typed pins: a connector /
    # switch / relay / battery symbol whose pins are 'input'/'unspecified'
    # turns every net it straps into an ERC "Input pin not driven" error
    # (self-eval 2026-07-19 run_27, vendored DIP switch). add-part now
    # normalizes on fetch; this lint keeps hand-supplied bundles honest.
    _fixed_sym, _mistyped = _normalize_emech_pin_types(sym_text)
    if _mistyped:
        print(
            f"WARNING {manifest.name}: {_mistyped} pin(s) on this "
            f"electromechanical symbol are typed input/unspecified -- they "
            f"must be passive or every strap net fails ERC. Retype them "
            f"(add-part now does this on fetch), then rerun with "
            f"--update-hash.",
            file=sys.stderr,
        )

    actual = compute_content_hash(part_dir)
    if actual != manifest.content_hash:
        if args.update_hash:
            updated = manifest.model_copy(update={"content_hash": actual})
            dump_manifest(updated, part_dir)
            print(f"updated content_hash for {manifest.name}@{manifest.version}: {actual}")
            return 0
        print(
            f"content_hash mismatch:\n  manifest: {manifest.content_hash}\n  actual:   {actual}\n"
            f"  rerun with --update-hash to accept the current files",
            file=sys.stderr,
        )
        return 2

    print(f"OK {manifest.name}@{manifest.version} ({part_dir})")
    return 0


def _cmd_fetch_3d(args: argparse.Namespace) -> int:
    """Fetch EasyEDA 3D models into part bundles and fix their stanzas.

    For each bundle: download the component's 3D model (WRL with baked
    colors + raw STEP) into ``<part>/3d/``, rewrite the footprint's
    ``(model ...)`` path to the project-relative
    ``${KIPRJMOD}/3dmodels/<name>/<model>.wrl`` scheme that synthesis
    stages into generated projects, then re-bless the manifest's
    content_hash. Bundles already on a stock ``${KICAD9_3DMODEL_DIR}``
    reference are left alone (the system KiCad install resolves those).
    """
    from kicraft.parts_library import (
        compute_content_hash,
        dump_manifest,
        footprint_file_path,
        load_manifest,
    )

    if args.all_vendored:
        from kicraft.parts_library.loader import vendored_parts_dir

        base = vendored_parts_dir()
        part_dirs = sorted(
            d for d in base.iterdir() if d.is_dir() and (d / "manifest.json").is_file()
        )
    else:
        part_dirs = [Path(p).resolve() for p in args.paths]
    if not part_dirs:
        print(
            "fetch-3d: no part directories (pass paths or --all-vendored)",
            file=sys.stderr,
        )
        return 2

    if not args.report:
        try:
            from easyeda2kicad.easyeda.easyeda_api import EasyedaApi
            from easyeda2kicad.easyeda.easyeda_importer import (
                Easyeda3dModelImporter,
            )
            from easyeda2kicad.kicad.export_kicad_3d_model import (
                Exporter3dModelKicad,
            )
        except ImportError as exc:
            print(
                f"easyeda2kicad not installed in this Python environment: {exc}\n"
                f"install with: pip install easyeda2kicad",
                file=sys.stderr,
            )
            return 2

    _MODEL_EXTS = {".step", ".stp", ".wrl"}
    buckets: dict[str, list[str]] = {
        "fetched": [],
        "already": [],
        "stock": [],
        "no-3d": [],
        "failed": [],
    }

    for part_dir in part_dirs:
        label = part_dir.name
        try:
            manifest = load_manifest(part_dir)
        except Exception as exc:  # noqa: BLE001
            buckets["failed"].append(f"{label}: manifest unreadable ({exc})")
            continue
        fp = footprint_file_path(part_dir, manifest.footprint_name)
        if not fp.is_file():
            buckets["failed"].append(f"{label}: missing footprint {fp.name}")
            continue
        fp_text = fp.read_text()
        stanza_paths = _model_stanza_paths(fp_text)

        if any(p.startswith(_STOCK_3D_PREFIX) for p in stanza_paths):
            buckets["stock"].append(label)
            continue

        prefix = f"${{KIPRJMOD}}/3dmodels/{manifest.name}/"
        model_dir = part_dir / "3d"
        has_models = model_dir.is_dir() and any(
            p.suffix.lower() in _MODEL_EXTS for p in model_dir.iterdir()
        )
        if (
            not args.overwrite
            and has_models
            and stanza_paths
            and all(p.startswith(prefix) for p in stanza_paths)
        ):
            buckets["already"].append(label)
            continue

        if args.report:
            lcsc = (manifest.sourcing or {}).get("lcsc")
            why = "needs fetch" if lcsc else "no lcsc id in sourcing"
            buckets["no-3d" if not lcsc else "fetched"].append(f"{label}: {why}")
            continue

        lcsc = (manifest.sourcing or {}).get("lcsc")
        if not lcsc:
            buckets["no-3d"].append(f"{label}: no lcsc id in sourcing")
            continue

        print(f"fetching 3D model for {label} ({lcsc})...", file=sys.stderr)
        try:
            cad_data = EasyedaApi(use_cache=False).get_cad_data_of_component(lcsc_id=lcsc)
            if not cad_data:
                buckets["failed"].append(f"{label}: EasyEDA returned no data")
                continue
            ee_model = Easyeda3dModelImporter(
                easyeda_cp_cad_data=cad_data, download_raw_3d_model=True
            ).output
            exporter = Exporter3dModelKicad(model_3d=ee_model)
        except Exception as exc:  # noqa: BLE001 - network/parse errors
            buckets["failed"].append(f"{label}: fetch error ({exc})")
            continue
        if ee_model is None or exporter.output is None:
            buckets["no-3d"].append(f"{label}: no 3D model on EasyEDA")
            continue

        if args.overwrite and model_dir.is_dir():
            import shutil as _shutil

            _shutil.rmtree(model_dir)
        if not exporter.export(output_dir=str(model_dir)):
            buckets["failed"].append(f"{label}: 3D export wrote nothing")
            continue

        # EasyEDA model names can carry characters we keep out of paths;
        # rename on disk so the stanza and the file always agree.
        raw_name = exporter.output.name
        safe_name = _sanitize_kicad_name(raw_name)
        if safe_name != raw_name:
            for ext in (".wrl", ".step"):
                src = model_dir / f"{raw_name}{ext}"
                if src.is_file():
                    src.replace(model_dir / f"{safe_name}{ext}")
        wrl = model_dir / f"{safe_name}.wrl"
        if not wrl.is_file():
            buckets["failed"].append(f"{label}: export produced no .wrl")
            continue

        old_basenames = {Path(p).name for p in stanza_paths}
        fp_new, _count = _rewrite_model_stanza(fp_text, f"{prefix}{wrl.name}")
        fp.write_text(fp_new)
        if old_basenames and wrl.name not in old_basenames:
            print(
                f"  WARNING {label}: model name changed "
                f"({', '.join(sorted(old_basenames))} -> {wrl.name}); the kept "
                f"offset/rotate may not fit the new model, review the render",
                file=sys.stderr,
            )

        dump_manifest(
            manifest.model_copy(update={"content_hash": compute_content_hash(part_dir)}),
            part_dir,
        )
        buckets["fetched"].append(label)

    headline = {
        "fetched": "needs fetch" if args.report else "fetched",
        "already": "already has 3D",
        "stock": "stock KiCad model (skipped)",
        "no-3d": "no 3D available",
        "failed": "FAILED",
    }
    for key, names in buckets.items():
        if names:
            print(f"{headline[key]} ({len(names)}):")
            for name in names:
                print(f"  {name}")
    return 1 if buckets["failed"] else 0


def _cmd_archive(args: argparse.Namespace) -> int:
    state_path = Path(args.state)
    try:
        state = _load_state(state_path)
    except ValidationError as e:
        print(f"schema validation failed:\n{e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as e:
        print(f"could not read {state_path}: {e}", file=sys.stderr)
        return 2

    archive_root = Path(args.root).expanduser().resolve()
    dest = _archive_session(state_path.resolve(), state, archive_root)
    print(f"archived to {dest}")
    return 0


def _apply_slot(
    state: ConversationState,
    stage: str,
    slot_data: dict,
    *,
    project_stem: str | None,
) -> None:
    """Mutate ``state`` so the named stage's owned fields reflect ``slot_data``.

    Owned-field map:
      intent          -> state.intent (and top-level project_stem if given)
      functional_spec -> state.functional_spec
      architecture    -> state.architecture
      bom             -> state.bom, preserving existing wiring fields
                         (connections / no_connect_pins are owned by wiring)
      wiring          -> state.bom.connections + state.bom.no_connect_pins
    """
    if stage in {"functional_spec", "architecture"}:
        from kicraft.server.stage_contracts import (
            restore_source_obligations,
            validate_obligation_retention,
        )

        prompt_state = {
            slot: value.model_dump(exclude_none=True) if value is not None else None
            for slot in ("intent", "functional_spec")
            if (value := getattr(state, slot, None)) is not None
        }
        validate_obligation_retention(stage, slot_data, prompt_state)
        # The immutable rows are the compiler's to write; a manual slot edit names owners only.
        slot_data = restore_source_obligations(slot_data, prompt_state, stage=stage)
    if stage == "intent":
        state.intent = IntentSlot.model_validate(slot_data)
        if project_stem is not None:
            state.project_stem = project_stem
    elif stage == "functional_spec":
        state.functional_spec = FunctionalSpec.model_validate(slot_data)
    elif stage == "architecture":
        from kicraft.design.architecture_intent import apply_authoritative_standard_form_factor
        from kicraft.design.bench_power import BENCH_RECIPE, prepare_bench_power
        from kicraft.design.qwiic import derive_qwiic_contracts
        from kicraft.design.usb_identity import canonicalize_usb_identity

        architecture = canonicalize_usb_identity(Architecture.model_validate(
            apply_authoritative_standard_form_factor(slot_data, state.intent)
        ))
        architecture = prepare_bench_power(architecture, state.intent)
        if architecture.bench_power_contract and not any(
            row.recipe == BENCH_RECIPE and architecture.bench_power_contract.converter_requirement
            in row.requirement_ids for row in architecture.recipe_selections
        ):
            from kicraft.design.recipes import apply_architecture_recipe_resolution

            architecture = apply_architecture_recipe_resolution(architecture, state.intent)
        state.architecture = derive_qwiic_contracts(architecture)
    elif stage == "bom":
        merged = dict(slot_data)
        if state.bom is not None:
            merged.setdefault(
                "connections",
                [c.model_dump() for c in state.bom.connections],
            )
            merged.setdefault(
                "no_connect_pins",
                [n.model_dump() for n in state.bom.no_connect_pins],
            )
        state.bom = BOM.model_validate(merged)
    elif stage == "wiring":
        if state.bom is None:
            raise ValueError("wiring stage requires bom slot to be populated")
        existing = state.bom.model_dump()
        if "connections" in slot_data:
            existing["connections"] = slot_data["connections"]
        if "no_connect_pins" in slot_data:
            existing["no_connect_pins"] = slot_data["no_connect_pins"]
        state.bom = BOM.model_validate(existing)
    elif stage == "placement":
        from .models import PlacementSection

        state.placement = PlacementSection.model_validate(slot_data)
    else:
        raise ValueError(f"unknown stage {stage!r}; expected one of {KNOWN_STAGES}")
    if stage != "placement":
        # A review describes one exact source state, never a replacement slot.
        state.review_coverage = None
        state.review_findings = []
        state.stage_status.pop("electrical_review", None)


def _bom_core_categories(state: ConversationState) -> set[str]:
    """Limit BOM prompt defaults to functional categories the design can use."""
    spec = state.functional_spec
    if spec is None or not spec.blocks:
        return {"power", "sensors", "drivers", "interface", "passives"}
    mapping = {
        "sense": "sensors",
        "drive": "drivers",
        "power": "power",
        "interface": "interface",
        "process": "interface",
    }
    categories = {"passives"}
    categories.update(mapping[block.category] for block in spec.blocks if block.category in mapping)
    design_text = spec.model_dump_json().lower()
    if state.architecture is not None:
        design_text += " " + state.architecture.model_dump_json().lower()
    if any(term in design_text for term in ("usb", "connector", "program", "header")):
        categories.add("interface")
    if any(term in design_text for term in ("op-amp", "opamp", "amplifier", "buffer")):
        categories.add("drivers")
    return categories


def _cmd_stage_prep(args: argparse.Namespace) -> int:
    """Single-shot collector for a stage. Side-effect free.

    Returns JSON on stdout containing the current ``ConversationState``
    plus stage-specific extras the LLM stage needs to draft its slot:
      - architecture: ``leaves_block`` (rendered "Available leaves" markdown), plus the reference
                      blocks the runtime shows the stage (``circuit_recipes``,
                      ``circuit_lowerers``, ``reviewed_class_options``, ``standard_form_factor``)
      - bom:          ``parts_block`` (rendered "Available parts" markdown)
      - wiring:       ``symbol_pinouts`` mapping every BomPart.ref to its exact
                      symbol and pin inventory (symbol lookups remain batched)
    """
    stage = args.stage
    if stage not in KNOWN_STAGES:
        print(f"unknown stage {stage!r}; expected one of {KNOWN_STAGES}", file=sys.stderr)
        return 2

    state_path = Path(args.state)
    if state_path.exists():
        try:
            state = _load_state(state_path, repair_stage=stage)
        except LegacyRecipeStateError as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        except ValidationError as e:
            print(f"schema validation failed:\n{e}", file=sys.stderr)
            return 2
        except (OSError, json.JSONDecodeError) as e:
            print(f"could not read {state_path}: {e}", file=sys.stderr)
            return 2
    else:
        state = ConversationState()

    extras: dict = {}

    if stage == "architecture":
        leaves = _load_library_leaves()
        extras["leaves_block"] = _format_available_leaves_block(leaves)
        # The reference blocks the draft itself is shown, from the same builders the runtime
        # uses, so a reviewer judging this stage sees the data it had: the curated circuit
        # recipes, the generic building blocks, the reviewed parts that can carry each class
        # this design demands, and a standard template when the design resolved to one. The
        # admin-curated default parts come from the store rather than the state, so only the
        # runtime can add those.
        from kicraft.design.stage_reference import architecture_reference_extras

        extras.update(
            architecture_reference_extras(
                state.intent.model_dump() if state.intent is not None else {}
            )
        )

    elif stage == "bom":
        parts, _broken = _load_library_parts(state_path.parent.parent.resolve())
        # Filter to core_defaults parts (curated core_blocks catalog entries) —
        # the full 260+-bundle library is too large for the BOM prompt. Parts
        # not in the catalog stay reachable through the stage tools:
        # search_symbols / search_footprints rank curated bundles first, and
        # list_parts takes a keyword query (KC-9EZE3S: before that, non-core
        # bundles were invisible and the model paired stock footprints with
        # mismatched LCSC picks).
        try:
            from kicraft.parts_library.core_blocks import load_core_catalog

            _catalog = load_core_catalog()
            _categories = _bom_core_categories(state)
            _core_names = {
                block.bundle
                for block in _catalog.blocks
                if block.bundle and block.category in _categories
            }
            parts = [part for part in parts if part.manifest.name in _core_names]
            extras["core_categories"] = sorted(_categories)
        except Exception:  # noqa: BLE001
            pass  # catalog unavailable — don't filter
        extras["parts_block"] = _format_available_parts_block(parts, stock_floor=_bom_stock_floor())

    elif stage == "wiring":
        if state.bom is None:
            print(
                "stage-prep wiring requires the bom slot to be populated",
                file=sys.stderr,
            )
            return 4
        project_root = state_path.resolve().parent.parent
        symbol_pinouts: dict[str, dict] = {}
        pinouts: dict[str, dict] = {}
        unresolved: list[str] = []
        for part in state.bom.parts:
            sym = part.symbol
            if sym not in symbol_pinouts:
                try:
                    # all_units: a multi-unit symbol (dual op-amp, quad gate)
                    # must surface EVERY unit's pins to the wiring model and to
                    # §9.11 -- the single-unit default fed them only unit A, so
                    # a TL072's unit-B pins (5,6,7) were invisible, §9.11
                    # validated against the partial list, and the board shipped
                    # with a dead second channel (live board 637; 2026-07-19
                    # review §6.1).
                    info = lookup_pins(sym, project_root=project_root, all_units=True)
                except (SymbolNotFoundError, ValueError) as e:
                    unresolved.append(f"{sym}: {e}")
                    continue
                if not info.get("pins"):
                    # Mirror _unresolved_symbols: a RESOLVED zero-pin Mechanical
                    # symbol (MountingHole, Fiducial, logos) has nothing to wire.
                    if (sym or "").partition(":")[0] == "Mechanical":
                        symbol_pinouts[sym] = {}
                        continue
                    unresolved.append(f"{sym}: resolved but exposes no pins")
                    continue
                symbol_pinouts[sym] = info
            info = symbol_pinouts.get(sym)
            if info:
                pinouts[part.ref] = {**info, "symbol": sym}
        # Fail loudly rather than emitting a partial dict with {"error": ...}
        # entries: a silent gap previously tempted the wiring stage to read
        # /usr/share/kicad/symbols directly. The agent must fix the BOM
        # (re-fetch / correct the symbol) and retry, or surface a question —
        # never bypass stage-prep's canonical pin data.
        if unresolved:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": [
                            "stage-prep wiring could not resolve a pinout for "
                            "every BOM symbol; correct the BOM and retry"
                        ],
                        "offenders": unresolved,
                    },
                    indent=2,
                )
            )
            return 4
        from .recipes import locked_no_connect_pins, locked_pin_assignments

        bom_payload = state.bom.model_dump(exclude_none=True)
        extras["symbol_pinouts"] = pinouts
        extras["locked_pin_assignments"] = [
            {"ref": ref, "pin": pin, "net": net}
            for (ref, pin), net in sorted(locked_pin_assignments(bom_payload).items())
        ]
        extras["locked_no_connect_pins"] = [
            {"ref": ref, "pin": pin} for ref, pin in sorted(locked_no_connect_pins(bom_payload))
        ]
    if stage == "bom":
        extras["_validation_project_root"] = str(state_path.resolve().parent.parent)

    output = {
        "stage": stage,
        "state": json.loads(state.model_dump_json()),
        "extras": extras,
    }
    print(json.dumps(output, indent=2, default=str))
    return 0


def _cmd_stage_commit(args: argparse.Namespace) -> int:
    """Atomic stage commit: validate the proposed slot, merge into state, archive.

    Replaces the old ``draft -> write -> validate -> rewrite -> validate ->
    archive`` chain with one command. Returns JSON on stdout describing
    success or the specific validation failure so the LLM can self-correct.
    """
    stage = args.stage
    from kicraft.local_work import COMMIT_PROGRESS_ENV, emit_commit_progress, local_work

    commit_progress = (emit_commit_progress
                       if stage == "bom" and os.environ.get(COMMIT_PROGRESS_ENV) == "1"
                       else None)
    if stage not in KNOWN_STAGES:
        print(json.dumps({"ok": False, "errors": [f"unknown stage {stage!r}"]}, indent=2))
        return 2

    state_path = Path(args.state)

    if state_path.exists():
        try:
            state = _load_state(
                state_path, require_current_recipe_bom=stage == "wiring", repair_stage=stage
            )
        except LegacyRecipeStateError as e:
            print(json.dumps({"ok": False, "errors": [str(e)], "reconcile_target": e.resume_stage}, indent=2))
            return 3
        except ValidationError as e:
            print(
                json.dumps(
                    {"ok": False, "errors": [f"existing state invalid: {e}"]},
                    indent=2,
                )
            )
            return 2
        except (OSError, json.JSONDecodeError) as e:
            print(
                json.dumps(
                    {"ok": False, "errors": [f"could not read state: {e}"]},
                    indent=2,
                )
            )
            return 2
    else:
        state = ConversationState()

    slot_path = Path(args.slot_file)
    try:
        slot_data = json.loads(slot_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(
            json.dumps(
                {"ok": False, "errors": [f"could not read slot-file {slot_path}: {e}"]},
                indent=2,
            )
        )
        return 2

    if not isinstance(slot_data, dict):
        print(json.dumps({"ok": False, "errors": ["slot validation failed: expected a JSON object"]}))
        return 3

    try:
        _apply_slot(state, stage, slot_data, project_stem=args.project_stem)
    except (ValueError, ValidationError) as e:
        diagnostic = getattr(e, "diagnostic", None)
        if hasattr(diagnostic, "model_dump"):
            diagnostic = diagnostic.model_dump(exclude_none=True)
        print(
            json.dumps(
                {
                    "ok": False,
                    "errors": [f"slot validation failed: {e}"],
                    **({"diagnostics": [diagnostic]} if diagnostic is not None else {}),
                },
                indent=2,
                default=str,
            )
        )
        return 3

    # §9.11 net-coverage gate (and every wiring check) lives inside the
    # ``state.bom.connections`` truthiness gate below, so an empty netlist would
    # skip every check and commit ``ok: true`` -- which the build guard then
    # rejects as unstaged. Reject it here, at wiring commit, so the model
    # retries instead of burning a build attempt (self-eval 2026-08-22:
    # KC-RUR8FR committed ``{"connections": [], "no_connect_pins": []}``).
    if stage == "wiring" and state.bom is not None and not state.bom.connections:
        print(
            json.dumps(
                {
                    "ok": False,
                    "errors": [
                        "9.11 net coverage: wiring produced no connections — every part pin is uncovered"
                    ],
                },
                indent=2,
            )
        )
        return 3

    # Intent form-factor capture (deterministic; a safety net for the LLM). When
    # the brief unambiguously asks for a non-rectangular board and the model did
    # not already record one, classify the shape from the committed intent text
    # (+ the raw brief when present) so downstream synthesis can shape Edge.Cuts.
    # Never overrides an explicit non-rect shape the model set.
    form_factor_capture: str | None = None
    if stage == "intent" and state.intent is not None:
        existing = state.intent.form_factor
        if existing is None or existing.shape in ("", "rect"):
            sources = [
                state.intent.goal,
                *state.intent.constraints,
                *state.intent.assumptions,
            ]
            try:
                brief = (state_path.resolve().parent.parent / "brief.txt").read_text()
            except OSError:
                brief = ""
            if brief:
                sources.append(brief)
            detected = extract_form_factor("\n".join(s for s in sources if s))
            if detected is not None:
                state.intent.form_factor = detected
                form_factor_capture = detected.standard or detected.shape

    # Intent board-feature capture (deterministic; a safety net for the LLM). A board
    # feature names no component class, so nothing downstream can recover it from prose:
    # when the brief text asks for a prototyping area and no row records it, add the typed
    # `fabrication` obligation the realization stages derive the sheet and pad field from.
    board_feature_capture: list[str] = []
    if stage == "intent" and state.intent is not None:
        if not has_prototyping_area(state.intent.obligations):
            try:
                raw_brief = (state_path.resolve().parent.parent / "brief.txt").read_text()
            except OSError:
                raw_brief = ""
            added = extract_board_features(
                "\n".join(
                    [
                        state.intent.goal,
                        *state.intent.constraints,
                        *state.intent.assumptions,
                        raw_brief,
                    ]
                )
            )
            if added:
                state.intent.obligations = [*state.intent.obligations, *added]
                board_feature_capture = [row.feature for row in added]

    # Wiring netlist normalization (deterministic; a no-op on an already-correct
    # netlist). Runs before validation + persistence, so the committed state and
    # the emitter both see the repaired netlist:
    #   * bridge internally-shorted duplicate pads (KiCad "N'") onto their net,
    #     so §9.11 stops flagging a pad the package already ties together;
    #   * split a connection whose endpoints live on several sheets into one
    #     per-sheet connection, so the connector-holding sheet actually draws a
    #     stub per pin (run_01 BNC J1, run_30 GPIO header J2) and reconcile can
    #     see the true crossing instead of a lone single-sheet tag;
    #   * promote genuinely realized crossings without deleting architecture's
    #     declared endpoints; wiring must satisfy that frozen contract, and a
    #     repeated unresolvable singleton escalates explicitly to architecture.
    wiring_normalizations: list[str] = []
    if stage == "wiring" and state.bom is not None and state.bom.connections:
        wiring_normalizations += [f"bridge {b}" for b in bridge_duplicate_pins(state.bom)]
        wiring_normalizations += [f"split {c}" for c in split_cross_sheet_connections(state.bom)]
        if state.architecture is not None:
            wiring_normalizations += [
                f"inter_sheet {c}"
                for c in reconcile_inter_sheet_nets(state.architecture, state.bom)
            ]
        # Reconcile only explicitly owned stacking hardware. Unsupported
        # migrations are contract failures, never permission to omit headers.
        from kicraft.form_factors.reconcile import (
            enforce_enabled as _ff_enforce_enabled,
            reconcile_standard_form_factor as _ff_reconcile,
        )

        if _ff_enforce_enabled():
            try:
                wiring_normalizations += [f"form_factor {n}" for n in _ff_reconcile(state)]
            except ValueError as exc:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [f"standard form-factor reconciliation failed: {exc}"],
                            "diagnostics": [
                                {
                                    "code": "standard_form_factor_ownership",
                                    "stage": "wiring",
                                    "severity": "error",
                                    "message": str(exc),
                                    "evidence": [
                                        "Each fixed stacking connector requires explicit "
                                        "architecture ownership and a realizable pin mapping."
                                    ],
                                }
                            ],
                            "reconcile_target": "architecture",
                        },
                        indent=2,
                    )
                )
                return 3

    new_questions: list[Question] = []
    if args.questions_file:
        try:
            q_data = json.loads(Path(args.questions_file).read_text())
            if not isinstance(q_data, list):
                raise ValueError("expected a JSON array")
            new_questions = [Question.model_validate(q) for q in q_data]
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as e:
            print(
                json.dumps(
                    {"ok": False, "errors": [f"could not read questions-file: {e}"]},
                    indent=2,
                    default=str,
                )
            )
            return 2

    # §9.21 (advisory): guarantee a first-flash / programming path for every MCU.
    # A missing path (ESP32 IO0 hard-tied to a rail, RP2040 with no BOOTSEL + SWD
    # no-connect) is a true-positive defect that is ERC/DRC-clean, so surface it
    # as a deterministic wiring caveat (open_question) -- immune to the model
    # nondeterministically dropping the boot-strap resistors between runs. Never a
    # hard fab gate (the heuristic is med-high confidence). Idempotent: these are
    # stage="wiring" questions, replaced on every re-commit above.
    if stage == "wiring" and state.bom is not None and state.bom.connections:
        prog = check_mcu_programming_path(state.bom)
        for off in prog.offenders:
            new_questions.append(
                Question(
                    text=(
                        f"No guaranteed first-flash path: {off}. Add a programming "
                        "interface (boot strap + button, or an SWD/UART header) so the "
                        "MCU can be flashed."
                    ),
                    stage="wiring",
                    blocking=False,
                    material=True,
                )
            )
        if prog.offenders:
            wiring_normalizations.append(f"programming_path: {len(prog.offenders)} MCU(s) flagged")

        # §9.22 (advisory): on a breakout/adapter brief, the connectors must be
        # bridged. Surface a missing bridge as a wiring caveat (#11 fpc-breakout
        # left J1<->J2 entirely disconnected). Detector, not a fab gate.
        breakout = check_breakout_connectivity(state.intent, state.bom, state.architecture)
        for off in breakout.offenders:
            new_questions.append(
                Question(
                    text=(
                        f"Breakout/adapter intent unmet: {off}. Wire the intended "
                        "pin-to-pin mapping between the connectors."
                    ),
                    stage="wiring",
                    blocking=False,
                    material=True,
                )
            )
        if breakout.offenders:
            wiring_normalizations.append("breakout: connectors not bridged")

    # §9.23 (advisory): when a resolved BOM part is a class substitution of
    # what the brief named (e.g. "binding-post terminals" → screw-terminal
    # with a "binding-post substitute" note), surface it as an open_question
    # rather than committing silently. The detector is a substring match:
    # each named part token must appear in some BOM part's value/note, so a
    # "binding-post terminals" vs "screw-terminal-5mm-2p" mismatch is caught.
    if stage == "bom" and state.bom is not None:
        sub = check_named_part_substitutions(state.intent, state.bom)
        for off in sub.offenders:
            new_questions.append(
                Question(
                    text=f"Part substitution detected: {off}. Confirm the part class matches your intent, or update the BOM before synthesis.",
                    stage="bom",
                    blocking=False,
                    material=True,
                )
            )

    state.replace_open_questions_for_stage(stage, new_questions)

    if args.history_message:
        state.history.append(ChatMsg(role="assistant", content=args.history_message))

    invalidated_stages: tuple[str, ...] = ()
    if args.invalidate_downstream:
        candidate = state.model_dump()
        invalidated_stages = invalidate_downstream(candidate, stage)
        state = ConversationState.model_validate(candidate)

    try:
        state = ConversationState.model_validate(state.model_dump())
    except ValidationError as e:
        print(
            json.dumps(
                {"ok": False, "errors": [f"post-merge state invalid: {e}"]},
                indent=2,
                default=str,
            )
        )
        return 3

    if state.architecture is not None:
        leaves = _load_library_leaves()
        if leaves:
            try:
                _validate_library_picks(state.architecture, leaves)
            except ArchitectureLibraryError as e:
                print(
                    json.dumps(
                        {"ok": False, "errors": [f"library validation failed: {e}"]},
                        indent=2,
                    )
                )
                return 3

    # R6: functional_spec sanity gate — no self-loop connections, no fully
    # isolated blocks (every block appears in ≥1 connection), block count 1–12.
    if stage == "functional_spec" and state.functional_spec is not None:
        fs = state.functional_spec
        errors: list[str] = []
        # Self-loop check
        for c in fs.connections:
            if c.from_block == c.to_block:
                errors.append(f"self-loop connection: {c.from_block!r} → {c.to_block!r}")
        # Isolated block check. A mechanical block (mounting holes, fiducials)
        # legitimately carries no electrical connection, so requiring one made
        # every brief that asked for mounting holes fail the spec stage: the
        # M1 baseline recorded 18 such rejections across 60 briefs.
        connected = {c.from_block for c in fs.connections} | {c.to_block for c in fs.connections}
        mechanical = {b.name for b in fs.blocks if b.category == "mechanical"}
        block_names = {b.name for b in fs.blocks}
        isolated = block_names - connected - mechanical
        if isolated and len(fs.blocks) > 1:
            errors.append(f"isolated block(s) with no connections: {sorted(isolated)}")
        # Block count check
        if len(fs.blocks) < 1:
            errors.append("functional_spec has zero blocks")
        elif len(fs.blocks) > 12:
            errors.append(f"functional_spec has {len(fs.blocks)} blocks (max 12)")
        if errors:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": errors,
                    },
                    indent=2,
                )
            )
            return 3

    # R2: Pre-resolve named part families at architecture commit — catches
    # "LCSC not in catalog" / "unresolved symbol" issues early, where the
    # model can still fix the architecture before the BOM stage.
    if stage == "architecture" and state.architecture is not None:
        architecture_failures: list[tuple[str, list[str]]] = []

        bad = _unresolved_architecture_parts(state.architecture, state_path.resolve().parent.parent)
        if bad:
            architecture_failures.append(
                (
                    "architecture references parts that do not resolve; fix the "
                    "references or use search_footprints to find alternatives",
                    bad,
                )
            )

        # R4: Validate the architecture inter-sheet contract — every FS block
        # must map to a topology+sheet, and every cross-sheet FS connection
        # must appear in inter_sheet_nets. Catches the DTR/RTS→ESP32 and
        # RESET/D0→PROTO dangling-label cases at architecture commit.
        if state.functional_spec is not None:
            for check in (
                check_every_block_has_sheet(state.functional_spec, state.architecture),
                check_fs_connections_mapped(state.functional_spec, state.architecture),
            ):
                if not check.ok:
                    architecture_failures.append(
                        (f"{check.name}: {check.message}", list(check.offenders))
                    )

        if architecture_failures:
            offenders = [
                offender
                for _error, failure_offenders in architecture_failures
                for offender in failure_offenders
            ]
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": [error for error, _offenders in architecture_failures],
                        "offenders": offenders[:40],
                        "offenders_total": len(offenders),
                    },
                    indent=2,
                )
            )
            return 3

        from kicraft.server.stage_contracts import (
            StageSchemaError,
            _validate_constructed_architecture,
        )

        try:
            _validate_constructed_architecture(
                state.architecture.model_dump(exclude_none=True),
                state.model_dump(exclude_none=True),
                project_root=str(state_path.resolve().parent.parent),
            )
        except StageSchemaError as exc:
            print(json.dumps({
                "ok": False,
                "errors": [str(exc)],
                "offenders": [
                    evidence
                    for finding in (exc.diagnostic or {}).get("findings", [])
                    if isinstance(finding, dict)
                    for evidence in finding.get("evidence", [])
                    if isinstance(evidence, str)
                ],
                "diagnostics": [exc.diagnostic] if exc.diagnostic else [],
            }, indent=2))
            return 3

    # §9.25 capacitor polarity -- parts-only, so it fires at BOM commit (before
    # the wiring stage adds connections). A non-polarized Device:C on a polarized
    # CP_/tantalum footprint (the KC-U2VAA8 film caps) is fixed by re-picking the
    # footprint here, where the model is still choosing parts. BOM-stage commits
    # get this check via the aggregated identity gates below instead, so all
    # part-identity problems land in one rejection round.
    if state.bom is not None and stage != "bom":
        cp = check_capacitor_polarity_consistency(state.bom)
        if not cp.ok:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": [f"{cp.name}: {cp.message}"],
                        "offenders": cp.offenders[:20],
                        "offenders_total": len(cp.offenders),
                    },
                    indent=2,
                )
            )
            return 3

    if stage == "bom" and state.bom is not None and state.bom.lowerer_ownership:
        from kicraft.design.synthesis.validation import _invalid_lowerer_ownership

        invalid_lowerer_pins = _invalid_lowerer_ownership(state.architecture, state.bom)
        if invalid_lowerer_pins:
            print(json.dumps({
                "ok": False,
                "errors": ["BOM lowerer connection provenance is not canonical"],
                "offenders": invalid_lowerer_pins[:20],
            }, indent=2))
            return 3

    # BOM may already contain deterministic recipe connections. Validate only
    # those emitted endpoints here; intentionally unwired model-owned parts are
    # not a complete-design wiring candidate yet.
    if stage == "bom" and state.bom is not None and state.bom.connections:
        recipe_pins = {
            (row.ref, row.pin) for manifest in state.bom.recipe_ownership for row in manifest.pins
        }
        recipe_pins.update((row.ref, row.pin) for row in state.bom.lowerer_ownership)
        unowned_endpoints = [
            f"{endpoint.ref}.{endpoint.pin}"
            for connection in state.bom.connections
            for endpoint in connection.endpoints
            if (endpoint.ref, endpoint.pin) not in recipe_pins
        ]
        if unowned_endpoints:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": ["BOM deterministic connection provenance is incomplete"],
                        "offenders": sorted(set(unowned_endpoints))[:20],
                    },
                    indent=2,
                )
            )
            return 3
        recipe_refs = {ref for ref, _pin in recipe_pins}
        partial_bom = state.bom.model_copy(
            update={
                "parts": [part for part in state.bom.parts if part.ref in recipe_refs],
                "no_connect_pins": [
                    endpoint
                    for endpoint in state.bom.no_connect_pins
                    if (endpoint.ref, endpoint.pin) in recipe_pins
                ],
            }
        )
        partial_checks = [
            check_pin_existence(partial_bom),
            check_power_pin_polarity(partial_bom),
            check_two_terminal_self_short(partial_bom),
            check_single_net_per_pin(partial_bom),
        ]
        partial_failures = [check for check in partial_checks if not check.ok]
        if partial_failures:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": [f"{check.name}: {check.message}" for check in partial_failures],
                        "offenders": [
                            offender
                            for check in partial_failures
                            for offender in check.offenders[:20]
                        ],
                        "offenders_total": sum(len(check.offenders) for check in partial_failures),
                    },
                    indent=2,
                )
            )
            return 3

    bom_normalizations: list[str] = []
    if stage == "wiring" and state.bom is not None and state.bom.connections:
        from .synthesis.validation import check_composed_wiring

        # Only a receipt-proven generic selection may be re-pinned. Exact
        # identities and stale or missing receipts remain subject to the gate.
        if state.architecture is not None:
            try:
                brief_text = (state_path.resolve().parent.parent / "brief.txt").read_text()
            except OSError:
                brief_text = ""
            automatic_pins = _automatic_generic_pins(
                state_path, state.bom, getattr(state.intent, "named_parts", ()) or (), brief_text
            )
            repinned = _repin_under_rated_capacitors(
                state.architecture, state.bom, automatic_pins=automatic_pins
            )
            if repinned:
                bom_normalizations.extend(repinned)
                state.bom.assumptions.extend(repinned)

        checks = check_composed_wiring(
            state.architecture, state.bom, declared_interface_scope="model_owned",
        )
        failing = [check for check in checks if not check.ok]
        diagnostics = [
            c.diagnostic.model_dump(exclude_none=True)
            for c in failing
            if c.diagnostic is not None
        ]
        if failing:
            # ALL failing wiring checks in one rejection: each retry costs one
            # of the stage's few commit attempts, so discovering these gate
            # classes one at a time is the dominant exhaustion mode.
            print(
                json.dumps(
                    {
                        "ok": False,
                        "errors": [f"{c.name}: {c.message}" for c in failing],
                        "offenders": [o for c in failing for o in c.offenders[:20]],
                        "offenders_total": sum(len(c.offenders) for c in failing),
                        **({"diagnostics": diagnostics} if diagnostics else {}),
                    },
                    indent=2,
                )
            )
            return 3

    # --- BOM part-identity gates (aggregated) --------------------------------
    # Every check here is cheap and local (no live lookups), so ALL failing
    # classes are reported in ONE rejection: the model fixes polarity +
    # missing sheets + edge conflicts + footprints + symbols + pin numbering +
    # manifest C#s in a single guided round instead of burning one of its few
    # commit attempts DISCOVERING each gate class in sequence (self-eval
    # 2026-07-07 runs 18/19 exhausted 5 attempts exactly that way). The
    # expensive/stateful gates (§9.26 live sourcing + §9.28 on the pinned ids)
    # still run separately below, once every identity resolves.
    #
    # Gate notes, preserved from the serial blocks this replaces:
    # - sheets-have-parts: an empty declared sheet produces a blank leaf and
    #   orphan sheet pins where an inter-sheet net crosses it.
    # - footprints: a hallucinated footprint otherwise only surfaces at
    #   synthesis/PCB time; symbols: at wiring stage-prep — both past the
    #   point where the model still has the BOM lookup tools.
    # - §9.27: a letter-pinned generic symbol (Device:Q_NPN -> B/C/E) on a
    #   numbered footprint passes ERC yet leaves every pad netless
    #   (KC-V8YWN8 / KC-B8NQEE).
    # - manifest LCSC: a fabricated C# in a bundle manifest can never be priced.
    if stage == "bom" and state.bom is not None:
        with local_work(commit_progress, stage, "bom_identity") as mark_failed:
            project_root = state_path.resolve().parent.parent
            manifest_lookup = PartManifestLookup(project_root)
            size_check = check_bom_size(state.bom)
            if not size_check.ok:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [f"{size_check.name}: {size_check.message}"],
                            "offenders": list(size_check.offenders[:20]),
                            "offenders_total": len(size_check.offenders),
                        },
                        indent=2,
                    )
                )
                mark_failed()
                return 3
            if state.architecture is not None:
                # §9.24 normalizer (the KC-WFFXZ3 shape): the BOM model cannot edit
                # architecture.sheets, so a single declared sheet whose connectors
                # honestly demand opposite board edges (an Arduino shield's
                # stacking headers) is an unwinnable contract at this stage — the
                # model retries §9.24 to exhaustion (self-eval 2026-07-07 run_21).
                # The same auto-split synthesis would run later fixes it HERE,
                # before the gate, so §9.24 stays a safety net instead of a loop.
                from kicraft.design.synthesis.array_decaps import (
                    isolate_opposite_edge_connectors,
                )

                n_assumptions = len(state.bom.assumptions)
                if isolate_opposite_edge_connectors(state.bom, state.architecture, verbose=False):
                    bom_normalizations = list(state.bom.assumptions[n_assumptions:])
            identity_checks = [
                check_capacitor_polarity_consistency(state.bom),
                check_sheet_connector_edge_conflicts(state.bom),
                # §9.29 part-presence half: an MCU BOM must carry a
                # programming-access part (header / test pads / USB).
                # connections are empty at BOM commit, so only the
                # part check runs here; UPDI reachability gates the
                # wiring commit below.
                check_mcu_programming_access(state.bom, architecture=state.architecture),
            ]
            # §9.33/§9.34 (2026-07-27 fix-plan P2) are RECORD-class under the BLOCK-vs-RECORD bar
            # (design-yield-recovery plan §4.3 B): a spec-named MPN or brief-stated mount type the
            # BOM walks away from is a *legal* board whose swap was not proven to be the asked-for
            # part -- the defect was the silence, so record the finding and keep building instead of
            # killing the run. The offending part string stays in the record.
            for record_advisory in (
                check_spec_named_mpn_substitutions(
                    state.functional_spec, state.architecture, state.bom
                ),
                check_mount_type_consistency(state.intent, state.bom),
            ):
                if record_advisory.ok:
                    continue
                line = advisory_line(
                    record_advisory.name,
                    record_advisory.message,
                    record_advisory.offenders or (),
                )
                if line not in state.bom.assumptions:
                    state.bom.assumptions.append(line)
                bom_normalizations.append(line)
            if state.architecture is not None:
                identity_checks.append(check_sheets_have_parts(state.architecture, state.bom))
                identity_checks.append(
                    check_bom_parts_reference_architecture_sheets(state.architecture, state.bom)
                )
                identity_checks.append(
                    check_requirement_physical_realization(
                        state.architecture,
                        state.bom,
                        declared_interface_scope="recipe_owned",
                    )
                )
            failures: list[tuple[str, list[str]]] = [
                (f"{c.name}: {c.message}", list(c.offenders)) for c in identity_checks if not c.ok
            ]
            bad_fps = _unresolved_footprints(state.bom, project_root)
            if bad_fps:
                failures.append(("footprint(s) do not resolve to a real .kicad_mod", bad_fps))
            bad_syms = _unresolved_symbols(state.bom, project_root)
            if bad_syms:
                failures.append(
                    (
                        "symbol(s) do not resolve to a pin inventory; "
                        "use the lookup tools to fix the BOM",
                        bad_syms,
                    )
                )
            bad_pins = _symbol_footprint_pin_mismatches(state.bom, project_root)
            if bad_pins:
                failures.append(
                    (
                        "9.27 symbol pin numbers do not match the footprint's "
                        "pads; nets on those pins can never bind to copper — "
                        "pick a pin-number-compatible symbol/footprint pair",
                        bad_pins,
                    )
                )
            bad_lcsc = _unresolved_lcsc(state.bom, project_root, manifest_lookup=manifest_lookup)
            if bad_lcsc:
                failures.append(
                    (
                        "part library LCSC identity could not be verified against "
                        "the offline catalog or its live distributor; check the "
                        "ordering code and supplier availability",
                        bad_lcsc,
                    )
                )
            if failures:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [msg for msg, _ in failures],
                            "offenders": [o for _, offs in failures for o in offs[:20]],
                            "offenders_total": sum(len(offs) for _, offs in failures),
                        },
                        indent=2,
                    )
                )
                mark_failed()
                return 3

    # §9.26: every part must be a real, orderable LCSC part — in stock both
    # for JLCPCB assembly (offline dump) and at the lcsc.com retail storefront
    # (live check). Confident matches are pinned into sourcing_note so the fab
    # BOM carries the C#, and the commit below persists the pins. A miss goes
    # back to the model while its lookup tools are still in reach.
    bom_warnings: list[str] = []
    sourcing_receipt: list[dict] = []
    if stage == "bom" and state.bom is not None:
        with local_work(commit_progress, stage, "bom_sourcing") as mark_failed:
            try:
                brief_text = (project_root / "brief.txt").read_text(encoding="utf-8")
            except OSError:
                brief_text = ""
            bad_mpn, bom_warnings = _resolve_bom_mpn_sourcing(
                state.bom,
                project_root,
                sourcing_receipt,
                # A part the brief names by its own order code belongs to the owner (they may hold
                # stock or have a second source); the keep-or-swap rule reads both.
                named_parts=tuple(getattr(state.intent, "named_parts", ()) or ()),
                brief=brief_text,
                manifest_lookup=manifest_lookup,
            )
            from kicraft.design.sourcing_policy import validate_bom_accessories

            accessory_bad, accessory_receipt = validate_bom_accessories(
                state.bom, state.architecture)
            bad_mpn.extend(accessory_bad)
            sourcing_receipt.extend(accessory_receipt)
            if bad_mpn:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [
                                "9.26 BOM part(s) not orderable: each part must "
                                "exist in the LCSC catalog with healthy stock for "
                                "JLCPCB assembly AND be in stock at the lcsc.com "
                                "retail storefront"
                            ],
                            "offenders": bad_mpn[:20],
                            "offenders_total": len(bad_mpn),
                        },
                        indent=2,
                    )
                )
                mark_failed()
                return 3

            # §9.28: an array LCSC on a single-passive footprint can't land — an
            # 8-pin 0603x4 resistor array on a 2-pad R_0603 has fewer pads than pins.
            bad_arrays = _check_passive_array_mismatch(
                state.bom, project_root, manifest_lookup=manifest_lookup
            )
            if bad_arrays:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [
                                "9.28 BOM part(s) are multi-element arrays on "
                                "single-passive footprints — pick a single-element "
                                "LCSC part with lookup_lcsc_id"
                            ],
                            "offenders": bad_arrays[:20],
                            "offenders_total": len(bad_arrays),
                        },
                        indent=2,
                    )
                )
                mark_failed()
                return 3

            # Warn-only (never a rejection): a part whose LCSC pin count exceeds its
            # footprint's pad count can't land — a 40-position strip on a 2-pad jumper
            # (KC-6DCV66 J3/J4). Surfaced on the BOM tab, not a build blocker.
            for m in bom_position_mismatches(
                state.bom.parts, project_root, manifest_lookup=manifest_lookup
            ):
                bom_warnings.append(m["message"])

    if stage == "bom":
        state.wiring_complete = False
    elif stage == "wiring":
        state.wiring_complete = True
        previous_status = state.stage_status.get("wiring")
        if previous_status is not None and previous_status.ok is False:
            state.stage_status.pop("wiring", None)

    with local_work(commit_progress, stage, "bom_persist"):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(state_path, state.model_dump_json(indent=2) + "\n")
        if stage == "bom" and state.bom is not None and sourcing_receipt:
            parts_payload = [part.model_dump() for part in state.bom.parts]
            parts_digest = hashlib.sha256(
                json.dumps(parts_payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            atomic_write_text(
                state_path.parent / "sourcing_validation.json",
                json.dumps(
                    {
                        "schema_version": 1,
                        "checked_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                        "parts_digest": parts_digest,
                        "policy": {
                            "jlc_floor": _bom_stock_floor(),
                            "retail_automatic_floor": lcsc_retail.retail_floor(),
                            "min_buy_rule": "max(retail_min_buy, retail_floor) for automatic picks",
                        },
                        "catalog_age_days": jlcparts.dump_age_days(),
                        "parts": sourcing_receipt,
                        "warnings": bom_warnings,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )

    archive_warning: str | None = None
    if not args.no_archive:
        archive_root = (
            Path(args.archive_root).expanduser().resolve()
            if args.archive_root
            else _default_archive_root().resolve()
        )
        try:
            _archive_session(state_path.resolve(), state, archive_root)
        except OSError as e:
            archive_warning = f"archive failed: {e}"

    summary: dict = {
        "ok": True,
        "stage": stage,
        "project_stem": state.project_stem,
        "slots_filled": [
            name
            for name in ("intent", "functional_spec", "architecture", "bom")
            if getattr(state, name) is not None
        ],
        "open_questions": len(state.open_questions),
        "blocking_questions": sum(1 for q in state.open_questions if q.blocking),
        "invalidated_stages": list(invalidated_stages),
    }
    if archive_warning:
        summary["archive_warning"] = archive_warning
    if bom_warnings:
        summary["warnings"] = bom_warnings
    if wiring_normalizations:
        summary["wiring_normalizations"] = wiring_normalizations
    if bom_normalizations:
        summary["bom_normalizations"] = bom_normalizations
    if form_factor_capture:
        summary["form_factor"] = form_factor_capture
    if board_feature_capture:
        summary["board_features"] = board_feature_capture
    # Placement rules referencing refs the BOM no longer carries are
    # tolerated (parts churn across BOM re-runs); synthesis drops them
    # with a warning. Surface them at commit time too so the UI can show
    # which rules are currently inert.
    if stage == "placement" and state.placement is not None and state.bom is not None:
        known = {p.ref for p in state.bom.parts}
        stale = sorted(
            (set(state.placement.component_zones) | set(state.placement.thermal_refs)) - known
        )
        if stale:
            summary["warnings"] = [
                f"placement rule(s) for ref(s) not in the BOM (ignored at "
                f"synthesis): {', '.join(stale)}"
            ]
    print(json.dumps(summary, indent=2))
    return 0


_ADVISORY_ASSUMPTION_PREFIXES = ("fab warning: ", "electrical review (")


def _same_design_inputs(before: ConversationState, current: ConversationState) -> bool:
    if any(getattr(before, field) != getattr(current, field) for field in (
        "electrical_plan", "project_stem", "intent", "functional_spec", "architecture",
        "placement", "wiring_complete",
    )):
        return False
    if before.bom == current.bom:
        return True
    if before.bom is None or current.bom is None:
        return False

    # Output advisories can accumulate without changing the actual BOM and
    # wiring inputs this work used. Compare everything else, including sheets.
    def engineering_bom(bom):
        return bom.model_copy(update={"assumptions": [
            text for text in bom.assumptions if not text.startswith(_ADVISORY_ASSUMPTION_PREFIXES)
        ]})

    return engineering_bom(before.bom) == engineering_bom(current.bom)


@contextlib.contextmanager
def _locked_design_state(state_path: Path, snapshot: ConversationState):
    """Hold the compiler's lock only for a read/check/merge, never native work."""
    import fcntl

    with (state_path.parent / "electrical.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = json.loads(state_path.read_bytes())
            current = ConversationState.model_validate(data)
        except (OSError, ValueError) as exc:
            raise ValueError("The saved design could not be read; reopen the project.") from exc
        if not _same_design_inputs(snapshot, current):
            raise ValueError("The saved design changed; reopen the project before continuing.")
        yield current, data


def _merge_design_state(state, state_path: Path, update) -> bool:
    try:
        with _locked_design_state(state_path, state) as (current, data):
            update(current, data)
            atomic_write_text(state_path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    except (OSError, ValueError) as exc:
        print(f"[build]     state update refused: {exc}", file=sys.stderr)
        return False
    return True


def _persist_artifacts(state, state_path: Path | None, artifacts) -> None:
    """Publish only this build's artifact fields, not its design snapshot."""
    if state is None:
        return
    if state_path is not None:
        def merge(current, data):
            active = current.artifacts
            prior_dir = state.artifacts.project_dir if state.artifacts is not None else None
            active_dir = active.project_dir if active is not None else None
            if active_dir not in (prior_dir, artifacts.project_dir):
                raise ValueError("A different build now owns the project artifacts.")
            payload = artifacts.model_dump(mode="json")
            if active_dir == artifacts.project_dir and artifacts.layout_history_manifest is None:
                payload["layout_history_manifest"] = data["artifacts"].get("layout_history_manifest")
            data["artifacts"] = payload

        if not _merge_design_state(state, state_path, merge):
            return
    state.artifacts = artifacts


def _persist_layout_history_manifest(state, state_path: Path, project_dir: Path, manifest) -> None:
    """Attach the capture only to artifacts for the design and output it observed."""
    def merge(current, data):
        if current.artifacts is None or current.artifacts.project_dir.resolve() != project_dir.resolve():
            raise ValueError("The saved artifacts do not belong to this layout capture.")
        data["artifacts"]["layout_history_manifest"] = str(manifest) if manifest is not None else None

    if _merge_design_state(state, state_path, merge) and state.artifacts is not None:
        if state.artifacts.project_dir.resolve() == project_dir.resolve():
            state.artifacts.layout_history_manifest = manifest


def _write_build_gate(state_path: Path | None, gate: dict) -> None:
    """Persist the build verdict, including refusals that stopped at synthesis."""
    if state_path is None:
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        state_path.parent / "build_gate.json",
        json.dumps(gate, indent=2, sort_keys=True, default=str) + "\n",
    )


def _attempt_generation() -> int | None:
    generation = os.environ.get("KICRAFT_ATTEMPT_GENERATION", "")
    return int(generation) if generation.isdecimal() else None


def _electrical_refusal(exc, *, rc: int) -> dict:
    return {
        "ok": False,
        "fab_acceptable": False,
        "attempt_generation": _attempt_generation(),
        "stage": exc.stage,
        "rc": rc,
        "failure_kind": exc.failure_kind,
        "message": str(exc),
    }


def _write_electrical_input_refusal(state_path: Path | None, exc) -> None:
    _write_build_gate(state_path, {**_electrical_refusal(exc, rc=3), "reasons": [str(exc)]})


def _refuse_electrical_input(state_path: Path | None, exc) -> int:
    _write_electrical_input_refusal(state_path, exc)
    print(f"electrical plan rejected: {exc}", file=sys.stderr)
    return 3


def _write_synthesis_check(
    state_path: Path, project_stem: str | None, results, *, ok: bool
) -> None:
    """Write `<.kicraft>/synthesis_check.json` summarizing every check run."""
    summary = {
        "project_stem": project_stem,
        "status": "ok" if ok else "failed",
        "checked_at": _utc_compact_now(),
        "failed_checks": [r.name for r in results if not r.ok],
        "checks": [
            {
                "name": r.name,
                "ok": r.ok,
                "message": r.message,
                "offenders": r.offenders[:20],
                "offenders_total": len(r.offenders),
                **({"report_path": getattr(r, "report_path", None)} if r.name == "9.12 ERC" else {}),
                **(
                    {"diagnostic": r.diagnostic.model_dump(exclude_none=True)}
                    if getattr(r, "diagnostic", None) is not None else {}
                ),
            }
            for r in results
        ],
    }
    out = state_path.parent / "synthesis_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(summary, indent=2, default=str) + "\n")


def _synthesis_attempt_id(project_dir: Path) -> str | None:
    try:
        data = json.loads((project_dir / ".kicraft" / "synthesis-generated.json").read_text())
        return data.get("attempt_id") if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _run_synth_with_freshness(state, state_path: Path, project_dir: Path, **kwargs):
    """Record validation refusals without claiming old outputs as current."""
    before = _synthesis_attempt_id(project_dir)
    # Synthesis partitions sheets and normalizes decoupling in place. Its own
    # changes aren't concurrent edits. Keep the original inputs for the CAS,
    # including on a failed emission. Reviewed projections must stay exact.
    working = state
    if state.electrical_plan is None and state.bom is not None and state.architecture is not None:
        working = state.model_copy(update={
            "architecture": state.architecture.model_copy(deep=True),
            "bom": state.bom.model_copy(deep=True),
        })
    try:
        result = run_synth(working, project_dir, **kwargs)
        if working is not state and (working.architecture != state.architecture or working.bom != state.bom):
            def merge(current, data):
                if current.bom != state.bom:
                    raise ValueError("The saved BOM changed during synthesis.")
                data["architecture"] = working.architecture.model_dump(mode="json")
                data["bom"] = working.bom.model_dump(mode="json")

            if not _merge_design_state(state, state_path, merge):
                raise SynthesisInputError("Design changed during synthesis; reopen before building.")
            state.architecture = working.architecture
            state.bom = working.bom
        return result
    except SynthesisValidationError as exc:
        # Pre-emission gates have no new artifacts. Keep the previous outputs,
        # but report the current failure, not the previous attempt's verdict.
        if exc.artifacts is not None:
            _persist_artifacts(state, state_path, exc.artifacts)
        _write_synthesis_check(state_path, state.project_stem, exc.results, ok=False)
        _write_build_gate(state_path, {
            "ok": False, "fab_acceptable": False, "reasons": ["synthesis_failed"],
            "synthesis_check_sha256": hashlib.sha256(
                (state_path.parent / "synthesis_check.json").read_bytes()).hexdigest(),
            "state_sha256": hashlib.sha256(state_path.read_bytes()).hexdigest(),
        })
        raise
    except Exception as exc:
        after = _synthesis_attempt_id(project_dir)
        if after is not None and after != before:
            if state.artifacts is not None:
                state.artifacts = state.artifacts.model_copy(update={
                    "status": "failed", "routed_pcb": None, "fab_zip": None, "review_zip": None,
                    "step_file": None, "board_3d_png": None,
                    "step_model_missing_refs": None,
                })
                _persist_artifacts(state, state_path, state.artifacts)
            _write_synthesis_check(
                state_path, state.project_stem,
                [CheckResult(name="Native synthesis", ok=False,
                             message=f"{type(exc).__name__}: {exc}")],
                ok=False,
            )
            _write_build_gate(state_path, {
                "ok": False, "fab_acceptable": False, "reasons": ["synthesis_failed"]
            })
        raise


def _cmd_synthesize(args: argparse.Namespace) -> int:
    from kicraft.server.electrical_session import ElectricalAuthorityError

    state_path = Path(args.state)
    out_dir = Path(args.out_dir)
    try:
        state = _load_state(state_path, require_current_recipe_bom=True)
    except ElectricalAuthorityError as e:
        return _refuse_electrical_input(state_path, e)
    except LegacyRecipeStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except ValidationError as e:
        print(f"schema validation failed:\n{e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as e:
        print(f"could not read {state_path}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"electrical plan rejected: {e}", file=sys.stderr)
        return 3

    if state.project_stem and out_dir.name != state.project_stem:
        out_dir = out_dir / state.project_stem

    try:
        artifacts, results = _run_synth_with_freshness(
            state, state_path, out_dir, smoke=args.smoke, smoke_timeout_s=args.smoke_timeout
        )
    except SynthesisInputError as e:
        print(f"synthesis input error: {e}", file=sys.stderr)
        return 4
    except SynthesisValidationError as e:
        print(str(e), file=sys.stderr)
        return 5

    _persist_artifacts(state, state_path, artifacts)
    _write_synthesis_check(state_path, state.project_stem, results, ok=True)

    print(f"wrote {artifacts.project_dir}")
    for r in results:
        print(f"  [{r.name}] {'ok' if r.ok else 'FAIL'}: {r.message}")

    if not args.no_archive:
        archive_root = (
            Path(args.archive_root).expanduser().resolve()
            if args.archive_root
            else _default_archive_root().resolve()
        )
        try:
            dest = _archive_session(
                state_path.resolve(),
                state,
                archive_root,
                synth_dir=Path(artifacts.project_dir),
                synth_results=results,
            )
            print(f"archived to {dest}")
        except OSError as e:
            print(f"warning: archive failed: {e}", file=sys.stderr)
    return 0


# --- build orchestrator: synthesize -> optimize+route -> promote -> gate -> fab -

_QUALITY_PRESETS = {
    "fast": {"engine": "solve-hierarchy"},
    # "draft" validated by the 2026-06-12 sweep (logs/draft_sweep/
    # 20260612T025445Z): ~1.8x faster than "good" at an equal-or-better
    # fab-ready rate; KICRAFT_QUALITY_PRESETS can override per-process.
    "draft": {"engine": "autoexperiment", "leaf_rounds": 2, "leaf_attempts": 2, "parent_rounds": 2},
    "good": {"engine": "autoexperiment", "leaf_rounds": 3, "leaf_attempts": 3, "parent_rounds": 3},
    "best": {"engine": "autoexperiment", "leaf_rounds": 6, "leaf_attempts": 3, "parent_rounds": 6},
}


def _quality_presets() -> dict:
    """_QUALITY_PRESETS with KICRAFT_QUALITY_PRESETS (a JSON object of
    per-preset overrides, e.g. '{"draft": {"leaf_rounds": 1}}') merged on top.
    Lets experiment harnesses sweep preset parameters without code edits."""
    presets = {name: dict(cfg) for name, cfg in _QUALITY_PRESETS.items()}
    raw = os.environ.get("KICRAFT_QUALITY_PRESETS", "").strip()
    if raw:
        try:
            overrides = json.loads(raw)
            for name, cfg in overrides.items():
                presets.setdefault(name, {}).update(cfg)
        except (ValueError, AttributeError, TypeError):
            print(
                "warning: ignoring malformed KICRAFT_QUALITY_PRESETS",
                file=sys.stderr,
            )
    return presets


def _run_layout(
    quality: str, root_sch: Path, pcb: Path, *, seed: int | None = None, route: bool = True,
    history=None,
) -> int:
    """Run the placement+routing engine in-process (inherits this env's pcbnew).

    ``seed`` pins the placement RNG so two runs of the same workspace produce the
    same placement (the determinism guarantee `replay` relies on). When ``None``
    (the `build` default) NO seed is forwarded, preserving each engine's existing
    behavior -- autoexperiment then draws a *random* master seed per run, so its
    optimization search keeps exploring. An explicit seed is threaded to BOTH
    engines: solve-hierarchy to the leaf solver, autoexperiment as its master
    seed. `replay` always passes one, which is why it is reproducible.

    ``route`` toggles KiCad Routing Tools. ``route=False`` (placement only) is honored by
    the solve-hierarchy (``fast``) engine -- the fast, deterministic path used to
    validate placement stability. The autoexperiment engines always route (their
    search scores rounds by routed DRC), so they ignore ``route=False``.

    autoexperiment qualities run in TWO phases instead of one combined loop:

      1. LEAF phase (``--leaves-only``): solve every leaf with a parameter-
         mutation search -- ``leaf_rounds`` mutated configs x ``leaf_attempts``
         seeds = N designs per leaf -- then **auto-pin each leaf's best**.
      2. PARENT phase (``--parents-only``): compose + route the parent for
         ``parent_rounds``, using the pinned leaves.

    The old single combined loop kept the best *parent round* and never
    independently pinned a leaf's best, so a sparse leaf (e.g. a USB-C+LDO power
    sheet) inherited whatever sprawled placement the winning parent round had.
    Decoupling lets each leaf find AND keep its tight cluster before the parent
    runs -- which is the manual ``solve-leaves -> pin -> compose`` flow that
    reliably placed these boards.
    """
    # Bring the project's DRC floors down to the fab capability BEFORE any
    # engine loads a board. Every leaf/parent board is written by copying the
    # project's .kicad_pro forward, so this one call is what makes the
    # deterministic escape copper (0.35/0.2 fanout vias, capability-width escape
    # tracks) legal to KiCad DRC. It matters most on `replay`, whose seed
    # project was synthesised under the old floors and would otherwise silently
    # test the rules the change was meant to move. Only ever lowers.
    try:
        from kicraft.autoplacer.config import (
            DEFAULT_CONFIG,
            discover_project_config,
            load_project_config,
        )
        from kicraft.autoplacer.fab_profile import stamp_fab_floors_for_project

        _proj = pcb.resolve().parent
        _found = discover_project_config(_proj)
        stamp_fab_floors_for_project(
            _proj,
            {**DEFAULT_CONFIG, **(load_project_config(str(_found)) if _found else {})},
        )
    except Exception as exc:  # noqa: BLE001 -- never block a build on this
        print(f"[build]   note: fab-floor stamp skipped: {exc}")

    presets = _quality_presets()
    preset = presets.get(quality, presets["good"])
    seed_args = ["--seed", str(seed)] if seed is not None else []
    if preset["engine"] == "solve-hierarchy":
        from kicraft.cli.solve_hierarchy import main as _solve_hierarchy_main

        argv = [str(root_sch), "--pcb", str(pcb), *seed_args]
        if route:
            argv.append("--route")
        return _solve_hierarchy_main(argv, **({"history": history} if history else {}))
    from kicraft.cli.autoexperiment import (
        _planned_leaf_paths,
        _write_leaf_failure_status,
        main as _autoexperiment_main,
    )

    if not route:
        print(
            "[build]   note: --no-route is honored only by the fast "
            "(solve-hierarchy) engine; this quality always routes.",
            file=sys.stderr,
        )
    common = [str(pcb), "--schematic", str(root_sch), *seed_args]

    # WS2 wall budgets: a build under a harness watchdog (self-eval) exports
    # KICRAFT_BUILD_MAX_WALL_S so the search self-limits and finalizes a
    # best-so-far board instead of being SIGKILLed with zero artifacts. Leaves
    # get an initial 65% slice; the parent may use all unused time within the
    # same combined 95% search budget, leaving 5% for promotion and export.
    try:
        _build_budget_s = float(os.environ.get("KICRAFT_BUILD_MAX_WALL_S", "0") or 0.0)
    except ValueError:
        _build_budget_s = 0.0
    leaf_wall_args: list[str] = []
    parent_wall_args: list[str] = []
    if _build_budget_s > 0:
        _leaf_budget = _build_budget_s * 0.65
        leaf_wall_args = ["--max-wall-s", f"{_leaf_budget:.0f}"]
        # No single leaf may eat more than ~a third of the leaf phase (so >=3
        # leaves get a shot); the floor keeps a normal-speed leaf effectively
        # uncapped. Env-passed so it reaches the solve_subcircuits subprocess.
        os.environ.setdefault(
            "KICRAFT_LEAF_SOLVE_MAX_WALL_S", f"{max(180.0, _leaf_budget / 3.0):.0f}"
        )

    _search_started = time.monotonic() if _build_budget_s > 0 else 0.0
    print(
        f"[build]   leaf phase: {preset['leaf_rounds']}x{preset['leaf_attempts']} "
        f"designs/leaf + auto-pin best ..."
    )
    leaf_rc = _autoexperiment_main(
        common
        + [
            "--leaves-only",
            "--rounds",
            str(preset["leaf_rounds"]),
            "--leaf-rounds",
            str(preset["leaf_attempts"]),
            *leaf_wall_args,
        ],
        **({"history": history} if history else {}),
    )
    if leaf_rc != 0:
        return leaf_rc
    if _build_budget_s > 0:
        _remaining = _build_budget_s * 0.95 - (time.monotonic() - _search_started)
        if _remaining <= 0:
            reason = "search deadline exhausted before parent composition"
            project_dir = pcb.resolve().parent
            _write_leaf_failure_status(
                project_dir, project_dir / ".experiments" / "run_status.json", reason,
                start_ts=_search_started, planned_leaf_paths=_planned_leaf_paths(root_sch.resolve()),
            )
            print(f"[build]   {reason}", file=sys.stderr)
            return 1
        parent_wall_args = ["--max-wall-s", str(_remaining)]
    print(f"[build]   parent phase: {preset['parent_rounds']} round(s) from pinned leaves ...")
    return _autoexperiment_main(
        common + ["--parents-only", "--rounds", str(preset["parent_rounds"]), *parent_wall_args],
        **({"history": history} if history else {}),
    )


def _find_routed_parent(project_dir: Path) -> Path | None:
    """The routed parent board (``parent_routed.kicad_pcb``), or None. Thin
    wrapper over the central resolver (see ``kicraft/cli/artifact_paths.py``)."""
    return artifact_paths.resolve_parent_board(project_dir, kind="routed")


def _find_placed_parent(project_dir: Path) -> Path | None:
    """The PLACED parent board (``parent_placed.kicad_pcb``) -- exactly
    what ``replay --no-route`` produces. Intent-based: it NEVER returns a routed
    board, so a placement-only run can't be handed a STALE routed board left over
    from a previous run (the bug that motivated ``artifact_paths.py``)."""
    return artifact_paths.resolve_parent_board(project_dir, kind="placed")


def _find_best_leaf_board(project_dir: Path) -> Path | None:
    """Richest single-leaf board, last-resort rc6 PREVIEW when the parent compose
    produced no parent board at all. Thin wrapper over the central resolver
    (see ``artifact_paths.resolve_best_leaf_board``)."""
    return artifact_paths.resolve_best_leaf_board(project_dir)


def _stale_board_msg(kind: str, board: Path, run_id: str | None) -> str:
    """Loud, actionable message when the freshness gate refuses a stale board --
    so a 'my change had no effect' run fails visibly instead of silently
    promoting a previous run's board (the trap documented in docs/ARTIFACTS.md)."""
    src_rid = artifact_paths.board_run_id(board) or "unknown"
    return (
        f"error: refusing to promote a STALE {kind} board -- this run "
        f"(id={run_id}) produced no fresh {kind} parent board. Found {board} "
        f"(run_id={src_rid}; its mtime predates this run's start), so it is from "
        f"a PREVIOUS run. The layout engine likely failed before writing one; "
        f"inspect .experiments/subcircuits/ for what it produced. "
        f"See docs/ARTIFACTS.md."
    )


def _count_leaf_subcircuits(root_sch: Path) -> int:
    """Number of non-root leaf subcircuits the hierarchical layout engine would
    place. 0 means a degenerate hierarchy -- the root schematic references no child
    sheets (a flat or stale synth), so there is nothing to compose/route. Mirrors the
    engine's own selection (solve_subcircuits: non-root nodes that are leaves)."""
    from kicraft.autoplacer.brain.hierarchy_parser import parse_hierarchy

    graph = parse_hierarchy(project_dir=root_sch.parent, top_schematic=root_sch)
    return len(graph.leaf_nodes()) - (1 if graph.root.is_leaf else 0)


def _degenerate_hierarchy_error(root_sch: Path) -> str | None:
    """An actionable error string if the hierarchy has 0 leaf subcircuits, else None.

    `build` checks this BEFORE the minutes-long layout run, so a degenerate design
    fails fast with the real cause instead of the late, misleading "board not
    routable as placed" (which the engine reaches when the parent compose, given no
    leaves, produces no routed board)."""
    if _count_leaf_subcircuits(root_sch) == 0:
        return (
            "the synthesized design has no leaf subcircuits to place/route -- the root "
            "schematic references no child sheets (a degenerate or stale hierarchy). "
            "Re-run synthesis so the components are organized into sheets."
        )
    return None


def _required_same_edge_violations(
    pcb: Path, expected_refs: tuple[str, ...] | None = None,
) -> list[str]:
    """Verify an explicit original connector-placement contract, fail closed."""
    import json

    try:
        contracts = []
        for config_path in sorted(pcb.parent.glob("*_autoplacer.json")):
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            if payload.get("required_same_edge_connectors") is not None:
                contracts.append((payload, payload["required_same_edge_connectors"]))
        if not contracts:
            return ["required_same_edge_contract_missing"] if expected_refs is not None else []
        if len(contracts) != 1:
            return ["required_same_edge_contract_ambiguous"]
        payload, contract = contracts[0]
        if not isinstance(contract, dict):
            return ["required_same_edge_contract_invalid"]
        edge, refs = contract.get("edge"), contract.get("refs")
        if (
            edge not in {"top", "bottom", "left", "right"}
            or not isinstance(refs, list) or not refs
            or any(not isinstance(ref, str) or not ref for ref in refs)
            or len(set(refs)) != len(refs)
        ):
            return ["required_same_edge_contract_invalid"]
        if expected_refs is not None and set(refs) != set(expected_refs):
            return ["required_same_edge_refs_mismatch"]
        zones = payload.get("component_zones", payload.get("zones", {})) or {}
        if any(not isinstance(zones.get(ref), dict) or zones[ref].get("edge") != edge for ref in refs):
            return ["required_same_edge_zones_missing_or_conflicting"]
        from kicraft.autoplacer.brain.connector_edge_gap import connector_edge_gaps
        from kicraft.autoplacer.config import DEFAULT_CONFIG

        gaps = connector_edge_gaps(
            str(pcb), {ref: zones[ref] for ref in refs},
            inboard_tol_mm=float(DEFAULT_CONFIG.get("connector_edge_inboard_tol_mm", 1.0)),
            include_access_only=True,
        )
        missing = set(refs) - {gap.ref for gap in gaps}
        violations = [f"required_same_edge_unmeasured:{ref}" for ref in sorted(missing)]
        violations.extend(
            f"required_same_edge_gap:{gap.ref}@{gap.gap_mm:.2f}mm({gap.edge})"
            for gap in gaps if not gap.ok
        )
        return violations
    except Exception as exc:
        return [f"required_same_edge_unmeasured:{type(exc).__name__}"]


def _effective_connector_zones(pcb: Path) -> dict:
    """The project's edge zones minus compose-time demotions.

    Compose may have DEMOTED an edge pin so the leaf could nest inside
    another leaf's interior (a shaped brief the pin contradicted --
    shaped-compose-leaf-nesting PR-N4). The shipped board deliberately
    has that connector inboard; judging it against the overridden zone
    would flag the intended layout as stranded. The demotion record is
    artifact-scoped and written only when the winner came from the
    demoted wave.
    """
    import glob
    import json

    zone_files = sorted(glob.glob(str(pcb.parent / "*_autoplacer.json")))
    zones: dict = {}
    required_refs: set[str] = set()
    if zone_files:
        payload = json.loads(Path(zone_files[0]).read_text(encoding="utf-8"))
        zones = payload.get("component_zones", payload.get("zones", {})) or {}
        required = payload.get("required_same_edge_connectors")
        if isinstance(required, dict) and isinstance(required.get("refs"), list):
            required_refs = set(required["refs"])
    for sidecar in sorted(
        glob.glob(str(pcb.parent / ".experiments" / "subcircuits" / "*" / "edge_pins_demoted.json"))
    ):
        try:
            demoted = json.loads(Path(sidecar).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for ref in demoted.get("refs") or []:
            if str(ref) in required_refs:
                continue
            if zones.pop(str(ref), None) is not None:
                print(
                    f"[build]     connector-edge gate: skipping "
                    f"{ref} (edge pin demoted at compose for the "
                    f"requested outline shape)"
                )
    return zones


def _connector_stranded_refs(pcb: Path) -> list[str]:
    """Edge-zoned connectors stranded inboard of their board edge.

    A fully-routed board can be electrically clean (no shorts/unconnected) yet
    unusable because an edge-mount connector (USB-C, screw terminal, ...) sits
    inboard of the board edge it is zoned to -- the plug cannot physically mate.
    DRC cannot see this, so the fab-readiness gate re-checks it here, independent
    of compose (which now routes + promotes such boards rather than failing the
    build). Returns [] when the project carries no edge zones or on any error, so
    this never invents a failure for boards the gate cannot evaluate.
    """
    try:
        from kicraft.autoplacer.brain.connector_edge_gap import connector_edge_gaps
        from kicraft.autoplacer.config import DEFAULT_CONFIG

        zones = _effective_connector_zones(pcb)
        if not zones:
            return []
        tol = float(DEFAULT_CONFIG.get("connector_edge_inboard_tol_mm", 1.0))
        gaps = connector_edge_gaps(str(pcb), zones, inboard_tol_mm=tol)
        return [
            f"connector_stranded:{g.ref}@{g.gap_mm:.2f}mm({g.edge})"
            for g in gaps
            if g.gap_mm < -tol
        ]
    except Exception:
        return []


def _connector_misoriented(pcb: Path) -> tuple[list[str], list[str]]:
    """Edge-zoned connectors whose wire-entry mouth does not face off-board.

    ``(blocking, warnings)``: *blocking* = a verified in-plane mouth points
    wrong, or an edge-zoned connector is neither verified board-normal nor
    measured in-plane. The latter is ``connector_orientation_unmeasured``:
    absence of a mouth is not evidence that a connector mates from above.
    An empty, successfully read zone set returns no findings. A failure to
    measure at all is blocking, not silent success: the gate cannot certify
    what it could not read.
    """
    try:
        from kicraft.autoplacer.brain.connector_edge_gap import connector_facings

        zones = _effective_connector_zones(pcb)
        if not zones:
            return [], []
        blocking: list[str] = []
        warnings: list[str] = []
        for v in connector_facings(str(pcb), zones):
            if v.status == "misoriented":
                blocking.append(
                    f"connector_misoriented:{v.ref}(mouth "
                    f"{v.opening_board_deg:.0f}deg vs {v.edge} outward "
                    f"{v.outward_deg:.0f}deg)"
                )
            elif v.status == "unverified_directional":
                blocking.append(f"connector_orientation_unmeasured:{v.ref}")
        return blocking, warnings
    except Exception as exc:  # noqa: BLE001 -- report the failure, never hide it
        return [f"connector_orientation_unmeasured:{type(exc).__name__}"], []


def _antenna_edge_contract_violations(pcb: Path) -> list[str]:
    """Verify persisted parent antenna intent against the promoted board."""
    artifact_root = pcb.parent / ".experiments" / "subcircuits"
    run_id = artifact_paths.board_run_id(pcb) or os.environ.get("KICRAFT_RUN_ID")
    if not run_id:
        return []
    candidates: list[tuple[int, list[dict]]] = []
    for metadata_path in artifact_root.glob("*/metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("schema_version") != "parent-compose-v1":
                continue
            if run_id and metadata.get("run_id") != run_id:
                continue
            solved_path = metadata_path.with_name("solved_layout.json")
            solved = json.loads(solved_path.read_text(encoding="utf-8"))
            intents = solved.get("antenna_edge_intents") or []
            if intents:
                candidates.append((len(intents), intents))
        except (OSError, ValueError, TypeError):
            continue
    if not candidates:
        return []
    intents = max(candidates, key=lambda item: item[0])[1]
    try:
        from kicraft.autoplacer.brain.antenna_edge import verify_antenna_edges
        from kicraft.autoplacer.config import DEFAULT_CONFIG

        tolerance = float(DEFAULT_CONFIG["antenna_edge_tolerance_mm"])
        pad_inset = float(DEFAULT_CONFIG.get("pad_inset_margin_mm", 0.3))
        config_files = sorted(pcb.parent.glob("*_autoplacer.json"))
        if config_files:
            project_cfg = json.loads(config_files[0].read_text(encoding="utf-8"))
            tolerance = float(project_cfg.get("antenna_edge_tolerance_mm", tolerance))
            pad_inset = float(project_cfg.get("pad_inset_margin_mm", pad_inset))
        _, violations = verify_antenna_edges(
            str(pcb),
            intents,
            tolerance_mm=tolerance,
            pad_inset_margin_mm=pad_inset,
        )
        return violations
    except Exception as exc:
        return [f"antenna_constraint_invalid:{type(exc).__name__}:{exc}"]


def _check_form_factor_conformance(state, pcb: Path) -> dict | None:
    """Mechanical-conformance verdict for a promoted board against a requested
    standard form factor. Returns ``{conformant, enforced, summary}`` or ``None``
    when no validated standard was requested (nothing to check).

    A brief naming a standard ("Arduino Uno shield") is a HARD outline + fixed-
    connector contract: a non-conformant board cannot physically mate. When
    enforcement is on (the placement fork ran) a miss is a real gate failure;
    with it off the board is free-placed by design, so the caller reports it as
    an advisory rather than failing an intentionally-free board. Best-effort:
    any read/parse trouble returns None (never breaks the tail on a diagnostic).
    """
    try:
        intent = getattr(state, "intent", None)
        ff = getattr(intent, "form_factor", None) if intent is not None else None
        key = getattr(ff, "standard", None) if ff is not None else None
        from kicraft.form_factors import get_template
        from kicraft.form_factors.conformance import (
            board_local_pads,
            check_conformance,
        )
        from kicraft.form_factors.reconcile import enforce_enabled

        template = get_template(key)
        if template is None or not template.validated:
            return None
        pads, wh = board_local_pads(str(pcb))
        res = check_conformance(template, pads, wh)
        return {
            "conformant": res.conformant,
            "enforced": enforce_enabled(),
            "summary": res.summary(),
        }
    except Exception:
        return None


def _edge_cuts_census(pcb_text: str) -> dict:
    """Edge.Cuts primitive count + extents from raw .kicad_pcb text.

    The parent stamper rebuilds Edge.Cuts as loose ``gr_*`` drawings: a rect
    board is exactly 4 ``gr_line`` segments; every non-rect shape is stamped
    as a closed polyline of many segments. pcbnew-free (regex over chunks
    split at ``(gr_`` boundaries) so the verify tail never needs a KiCad
    import to render a verdict.
    """
    import re as _re

    segs = 0
    xs: list[float] = []
    ys: list[float] = []
    for chunk in _re.split(r"(?=\(gr_)", pcb_text):
        if not chunk.startswith(("(gr_line", "(gr_arc", "(gr_circle", "(gr_poly", "(gr_curve")):
            continue
        if '(layer "Edge.Cuts")' not in chunk[:600]:
            continue
        segs += 1
        for mx, my in _re.findall(
            r"\((?:start|end|mid|center|xy) ([\-0-9.]+) ([\-0-9.]+)\)", chunk[:600]
        ):
            xs.append(float(mx))
            ys.append(float(my))
    w = (max(xs) - min(xs)) if xs else 0.0
    h = (max(ys) - min(ys)) if ys else 0.0
    return {"edge_primitives": segs, "width_mm": w, "height_mm": h}


def _check_outline_shape_conformance(state, pcb: Path) -> dict | None:
    """Outline-shape conformance verdict for a promoted board against the
    brief-requested ``intent.form_factor`` (shape + optional ``size_mm``).

    The mechanical twin of ``_check_form_factor_conformance`` for shape-only
    briefs ("round 60 mm LED ring"): the intent stage captures the shape, the
    compose pipeline places into it (seed cap + candidate preference) and
    circumscribes it — and THIS check makes a miss loud at the fab gate
    instead of a rectangle silently shipping as fab-ready (KC-HN59RJ).

    Returns ``{conformant, enforced, summary}`` or None when nothing to check
    (rect/absent shape, or a validated standard — PR3 owns those). A shape the
    pipeline has no generator for reports ``enforced=False`` (advisory): the
    board is honest-but-rect by construction, and failing it would yield no
    board at all. Best-effort: parse trouble returns None.
    """
    try:
        intent = getattr(state, "intent", None)
        ff = getattr(intent, "form_factor", None) if intent is not None else None
        if ff is None:
            return None
        shape = str(getattr(ff, "shape", "rect") or "rect").strip().lower()
        if shape in ("", "rect"):
            return None
        standard = getattr(ff, "standard", None)
        if standard:
            from kicraft.form_factors import get_template

            template = get_template(standard)
            if template is not None and template.validated:
                return None  # PR3 conformance gate owns standard boards

        from kicraft.layout_editor.outline import SHAPES
        from kicraft.shapes import KNOWN_SHAPES

        supported = shape in SHAPES or shape in KNOWN_SHAPES
        census = _edge_cuts_census(pcb.read_text())
        w, h = census["width_mm"], census["height_mm"]
        non_rect_stamped = census["edge_primitives"] > 4

        size_ok = True
        size_note = ""
        size_mm = getattr(ff, "size_mm", None)
        if size_mm is not None and w > 0 and h > 0:
            from kicraft.cli._compose_validate import (
                _SHAPE_SIZE_TOL,
                _requested_size_pair,
            )

            target = _requested_size_pair(size_mm)
            if target is not None:
                tw, th = target
                if isinstance(size_mm, (int, float)):
                    # Scalar request ("60 mm"): the limiting dimension must hit
                    # it; a named shape's intrinsic aspect may keep the other
                    # axis below (hexagon height < width).
                    size_ok = abs(max(w, h) - max(tw, th)) <= max(tw, th) * _SHAPE_SIZE_TOL and min(
                        w, h
                    ) <= max(tw, th) * (1.0 + _SHAPE_SIZE_TOL)
                else:
                    size_ok = (
                        abs(w - tw) <= tw * _SHAPE_SIZE_TOL and abs(h - th) <= th * _SHAPE_SIZE_TOL
                    )
                size_note = f" vs requested {tw:.0f}x{th:.0f}mm"

        conformant = non_rect_stamped and size_ok
        summary = (
            f"requested {shape!r}"
            f"{' ⌀' + format(getattr(ff, 'size_mm', None), '.0f') + 'mm' if isinstance(size_mm, (int, float)) else ''}"
            f": delivered {census['edge_primitives']} Edge.Cuts primitive(s), "
            f"{w:.1f}x{h:.1f}mm{size_note} -> "
            f"{'CONFORMANT' if conformant else ('RECT FALLBACK' if not non_rect_stamped else 'SIZE MISMATCH')}"
        )
        return {"conformant": conformant, "enforced": supported, "summary": summary}
    except Exception:
        return None


def _bounded_text(value: object, limit: int = 240) -> str:
    """Return one safe, bounded diagnostic line."""
    return " ".join(str(value or "").split())[:limit]


# wxWidgets/pcbnew debug spam that pollutes pcbnew-subprocess stderr tails
# ("Adding duplicate image handler for 'GIF file'", ...). It says nothing
# about the failure and must never reach a failure card.
_EVIDENCE_NOISE = ("Adding duplicate image handler",)


def _bounded_evidence_line(value: object, limit: int = 120) -> str:
    """One bounded diagnostic line from a log tail: noise lines stripped,
    never cut mid-word."""
    lines = [
        ln.strip()
        for ln in str(value or "").splitlines()
        if not any(noise in ln for noise in _EVIDENCE_NOISE)
    ]
    text = " ".join(lines)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if cut and (cut[-1].isalnum() or cut[-1] == "_"):
        idx = cut.rfind(" ")
        if idx > limit // 2:
            cut = cut[:idx]
    return cut


def _unique_evidence_lines(values, limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = _bounded_evidence_line(value)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
            if len(out) >= limit:
                break
    return out


# Violation families that cannot fail a build (KiCad reports them as
# warnings; the fab gate's blocker set is shorts / unconnected /
# courtyard-overlap / keep-out / copper-edge). Attaching them to a failure
# card blames a different, unrelated board frame.
def _fallback_violation_ok(
    v: "PcbViolation",
    outline: tuple[float, float, float, float] | None,
) -> bool:
    """Keep a violation on a failure card only if it can fail a build AND
    sits on the failing board (not a leftover from another board frame)."""
    if v.type.startswith("silk_"):
        return False
    if v.type.startswith("courtyard") and v.type != "courtyards_overlap":
        return False
    if outline is not None and v.x_mm is not None and v.y_mm is not None:
        x0, y0, x1, y1 = outline
        if not (x0 - 1.0 <= v.x_mm <= x1 + 1.0 and y0 - 1.0 <= v.y_mm <= y1 + 1.0):
            return False
    return True


def _failure_board_outline_mm(
    summary: dict,
) -> tuple[float, float, float, float] | None:
    """Edge.Cuts AABB of the failing board, when the summary names one."""
    board_path = summary.get("board_path")
    if not board_path:
        return None
    try:
        from kicraft.render.edge_cuts import parse_edge_cuts_aabb

        return parse_edge_cuts_aabb(Path(board_path))
    except Exception:  # noqa: BLE001 -- best-effort; the card survives without it
        return None


def _unique_bounded(values, limit: int = 40) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if isinstance(values, (str, bytes)):
        values = [values]
    for value in values or []:
        text = _bounded_text(value, 120)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
            if len(out) >= limit:
                break
    return out


def _violation_from_dict(raw: object) -> PcbViolation | None:
    if not isinstance(raw, dict):
        return None
    refs = _unique_bounded(raw.get("footprint_refs") or [], 20)
    return PcbViolation(
        type=_bounded_text(raw.get("type"), 80) or "unknown",
        x_mm=(float(raw["x_mm"]) if raw.get("x_mm") is not None else None),
        y_mm=(float(raw["y_mm"]) if raw.get("y_mm") is not None else None),
        net1=_bounded_text(raw.get("net1"), 120) or None,
        net2=_bounded_text(raw.get("net2"), 120) or None,
        footprint_refs=refs,
        description=_bounded_text(raw.get("description"), 240),
    )


def build_pcb_errors(summary: dict | None, *, stage: str) -> list[PcbError]:
    """Normalize bounded verify/layout evidence into durable PCB diagnostics.

    This is pure and accepts either full validation facts, compact parent
    snapshots, or bounded subprocess evidence. Raw report text is never copied
    into the persisted user-facing payload.
    """
    raw = summary if isinstance(summary, dict) else {}
    drc = raw.get("drc") if isinstance(raw.get("drc"), dict) else {}
    reasons = _unique_bounded(raw.get("reasons") or raw.get("rejection_reasons") or [], 30)
    counts: dict[str, int] = {}
    for key in (
        "shorts",
        "unconnected",
        "courtyard",
        "keepout",
        "clearance",
        "copper_edge_clearance",
        "tracks_crossing",
    ):
        value = raw.get(key, drc.get(key, 0))
        try:
            counts[key] = max(0, int(value or 0))
        except (TypeError, ValueError):
            counts[key] = 0
    nets = _unique_bounded(
        raw.get("unconnected_nets") or drc.get("unconnected_nets") or raw.get("nets") or [], 12
    )
    missing_refs = _unique_bounded(
        raw.get("missing_refs") or raw.get("missing_component_refs") or [], 40
    )
    violations: list[PcbViolation] = []
    for item in (raw.get("violations") or drc.get("violations") or [])[:120]:
        try:
            violation = _violation_from_dict(item)
        except (TypeError, ValueError):
            violation = None
        if violation is not None:
            violations.append(violation)
    footprint_refs = _unique_bounded(
        list(raw.get("footprint_refs") or [])
        + [ref for v in violations for ref in v.footprint_refs]
        + missing_refs,
        40,
    )
    errors: list[PcbError] = []

    def add(
        code: str,
        title: str,
        explanation: str,
        details: list[str],
        next_action: str,
        *,
        wanted_types: set[str] | None = None,
    ) -> None:
        selected = (
            [v for v in violations if v.type in wanted_types] if wanted_types else list(violations)
        )
        errors.append(
            PcbError(
                stage=stage if stage in ("place_route", "verify") else "verify",
                code=code,
                title=title,
                explanation=_bounded_text(explanation, 500),
                details=_unique_bounded(details, 12),
                counts={k: v for k, v in counts.items() if v},
                nets=nets,
                footprint_refs=footprint_refs,
                violations=selected[:120],
                next_action=_bounded_text(next_action, 300),
            )
        )

    if counts["unconnected"] or nets:
        net_text = ", ".join(nets) if nets else "the affected nets"
        add(
            "unconnected",
            "Open connections remain",
            f"Routing left {counts['unconnected'] or 1} open connection(s), so the board is not electrically complete.",
            [f"Unconnected item(s): {counts['unconnected'] or 1}", f"Nets: {net_text}"],
            "Add routing room or spread the affected blocks, then route again.",
            wanted_types={"unconnected_items"},
        )
    if counts["shorts"] or "shorts" in reasons or "tracks_crossing" in reasons:
        net_pairs = [f"{v.net1} / {v.net2}" for v in violations if v.net1 and v.net2]
        add(
            "shorts",
            "Different nets touch",
            f"The routed copper contains {counts['shorts'] or 1} short(s): different nets touch and cannot be fabricated safely.",
            [f"Short(s): {counts['shorts'] or 1}"]
            + ([f"Nets: {', '.join(_unique_bounded(net_pairs, 12))}"] if net_pairs else []),
            "Increase clearance or reroute the touching nets before retrying.",
            wanted_types={"shorting_items", "tracks_crossing", "clearance", "hole_clearance"},
        )
    if counts["courtyard"] or "courtyards_overlap" in reasons:
        add(
            "courtyards_overlap",
            "Footprint courtyards overlap",
            "Footprint assembly courtyards overlap, so the components cannot be assembled in the produced placement.",
            [f"Overlaps: {counts['courtyard'] or 1}"]
            + ([f"Footprints: {', '.join(footprint_refs[:20])}"] if footprint_refs else []),
            "Spread the referenced footprints apart and run place/route again.",
            wanted_types={"courtyards_overlap"},
        )
    if counts["keepout"] or "keepout_intrusion" in reasons:
        add(
            "keepout_intrusion",
            "Keep-out intrusion",
            "Copper or a component intrudes into a keep-out area, violating the board's physical constraints.",
            [f"Keep-out intrusion(s): {counts['keepout'] or 1}"],
            "Move the offending copper or component outside the keep-out and retry.",
            wanted_types={"items_not_allowed", "keepout_intrusion"},
        )
    if missing_refs:
        add(
            "missing_refs",
            "Routed board is incomplete",
            "The routed board is missing named footprints that were expected from the design.",
            [f"Missing footprints: {', '.join(missing_refs)}"],
            "Restore the missing components and rebuild the board.",
        )

    explicit = [
        (
            "drc_timeout",
            "DRC timed out",
            "KiCad's design-rule check timed out, so no trustworthy clean-board verdict or location is available.",
            "Retry verification after confirming the board and KiCad toolchain are responsive.",
        ),
        (
            "drc_unavailable",
            "DRC tooling unavailable",
            "The KiCad DRC tool was unavailable, so this board cannot be treated as verified.",
            "Install or repair the KiCad CLI, then rerun verification.",
        ),
        (
            "drc_failed",
            "DRC tooling failed",
            "KiCad's DRC command failed before producing trustworthy violation evidence.",
            "Check the KiCad CLI error and board file, then rerun verification.",
        ),
        (
            "malformed_board_geometry",
            "Board geometry is malformed",
            "The produced board contains geometry that cannot be validated safely.",
            "Fix the board outline or routed geometry and rerun place/route.",
        ),
        (
            "empty_board",
            "Board contains no footprints",
            "The produced PCB is empty, so it is not a usable routed board.",
            "Rebuild the placement and confirm all design components are emitted.",
        ),
        (
            "board_missing",
            "Routed board is missing",
            "No current PCB file was produced, so there is no board to verify or inspect.",
            "Retry place/route and inspect the routing toolchain output if it fails again.",
        ),
    ]
    for code, title, explanation, next_action in explicit:
        if code in reasons:
            add(code, title, explanation, [f"Evidence: {code}"], next_action)

    if not errors:
        evidence = raw.get("evidence") if isinstance(raw.get("evidence"), dict) else {}
        evidence_texts = list(evidence.values()) + [
            raw.get("report_excerpt"),
            raw.get("build_log_tail"),
            raw.get("parent_route_stderr_tail"),
            raw.get("solve_stderr_tail"),
        ]
        # Never attach foreign or warn-only violations to a failure card.
        # Never attach foreign or warn-only violations to a failure card:
        # silk_* / minor courtyard clips cannot fail a build, and a
        # coordinate outside the failing board's outline is proof the
        # violation belongs to a different board frame (KC-Z879KB: two silk
        # clips on LED D1 at (145, 118) mm, physically off a 24x59 mm board).
        outline = _failure_board_outline_mm(raw)
        fallback_violations = [v for v in violations if _fallback_violation_ok(v, outline)]
        fallback_footprint_refs = _unique_bounded(
            [ref for v in fallback_violations for ref in v.footprint_refs] + missing_refs,
            40,
        )
        explanation = (
            "The place/route pipeline failed before it produced a trustworthy DRC location. "
            "No precise PCB location is available from the recorded evidence."
            if stage == "place_route"
            else "PCB verification rejected the produced board, but the recorded evidence has no specific DRC category. "
            "No precise PCB location is available."
        )
        evidence_lines = _unique_evidence_lines(evidence_texts, 8)
        details = evidence_lines or ["No bounded DRC location was recorded."]
        next_action = (
            "Inspect the routing evidence and retry place/route."
            if stage == "place_route"
            else "Inspect the board and rerun verification after correcting the reported failure."
        )
        if violations and not fallback_violations:
            # The only recorded violations were warn-only or off-board -- a
            # foreign frame. Say so instead of showing a fake location.
            details.append("No board location exists for this failure.")
        errors.append(
            PcbError(
                stage=stage if stage in ("place_route", "verify") else "verify",
                code="layout_failure" if stage == "place_route" else "verification_failed",
                title=(
                    "Routing/layout failed" if stage == "place_route" else "PCB verification failed"
                ),
                explanation=_bounded_text(explanation, 500),
                details=_unique_bounded(details, 12),
                counts={k: v for k, v in counts.items() if v},
                nets=nets,
                footprint_refs=fallback_footprint_refs,
                violations=fallback_violations[:120],
                next_action=_bounded_text(next_action, 300),
            )
        )
    return errors


def _build_pcb_errors(summary: dict | None, *, stage: str) -> list[PcbError]:
    """Private spelling for build-tail callers and tests."""
    return build_pcb_errors(summary, stage=stage)


def _persist_pcb_diagnostics(
    state,
    state_path: Path | None,
    artifacts,
    stem: str,
    project_dir: Path,
    *,
    stage: str,
    summary: dict | None = None,
    pcb: Path | None = None,
) -> list[PcbError]:
    """Build, optionally render, and persist a terminal PCB diagnostic."""
    board = Path(pcb) if pcb is not None else None
    if summary is not None and board is not None and board.is_file():
        # Name the failing board so the failure card can drop violations that
        # fall outside its outline (evidence from a different board frame).
        summary.setdefault("board_path", str(board.resolve()))
    errors = build_pcb_errors(summary, stage=stage)
    overlay: Path | None = None
    if board is not None and board.is_file():
        try:
            from kicraft.cli.render_drc_overlay import render_overlay

            output = (project_dir / f"{stem}_pcb_error_overlay.png").resolve()
            output.unlink(missing_ok=True)
            violations = [
                violation.model_dump(mode="json")
                for error in errors
                for violation in error.violations
            ]
            if violations:
                try:
                    rendered = render_overlay(str(board), violations, str(output))
                except RuntimeError as exc:
                    # A missing external tool (kicad-cli / ImageMagick) is a
                    # hard, user-visible failure. Persist it into the failure
                    # card and print it loud -- never silently skip the overlay.
                    message = str(exc)
                    print(
                        f"ERROR: PCB failure-location overlay skipped: {message}",
                        file=sys.stderr,
                    )
                    errors.append(
                        PcbError(
                            stage=stage if stage in ("place_route", "verify") else "verify",
                            code="overlay_unavailable",
                            title="Failure-location overlay could not be rendered",
                            explanation=(
                                "The board has located failures, but the overlay "
                                f"that marks them was skipped: {message}"
                            ),
                            details=[message],
                            next_action=(
                                "Install the missing external tool (kicad-cli and "
                                "ImageMagick 6 or 7) and re-run the build so "
                                "failure locations are annotated."
                            ),
                        )
                    )
                else:
                    if (
                        rendered
                        and output.is_file()
                        and output.is_relative_to(project_dir.resolve())
                    ):
                        overlay = output
        except Exception as exc:  # noqa: BLE001 - diagnostic rendering is best effort
            print(f"warning: PCB error overlay render failed: {exc}", file=sys.stderr)

    if overlay is not None:
        errors = [error.model_copy(update={"overlay_path": overlay}) for error in errors]
    artifacts.pcb_errors = errors
    artifacts.status = "failed"
    artifacts.fab_zip = None
    artifacts.review_zip = None
    artifacts.step_file = None
    artifacts.board_3d_png = None
    artifacts.step_model_missing_refs = None
    if board is not None and board.is_file():
        artifacts.routed_pcb = board
    _persist_artifacts(state, state_path, artifacts)
    return errors


def _latest_layout_failure_summary(project_dir: Path, state_path: Path | None = None) -> dict:
    """Read newest bounded run snapshots without persisting raw report text."""
    experiments = project_dir / ".experiments"
    candidates = [
        experiments / "run_status.json",
        experiments / "hierarchical_summary.json",
    ]
    candidates.extend(experiments.glob("**/round_*.json"))
    candidates.extend(experiments.glob("**/parent_pipeline.json"))
    files = sorted(
        {p for p in candidates if p.is_file()}, key=lambda p: p.stat().st_mtime, reverse=True
    )
    summary: dict = {"evidence": {}}

    def absorb(obj: object) -> None:
        if not isinstance(obj, dict):
            return
        for key in (
            "shorts",
            "unconnected",
            "courtyard",
            "keepout",
            "unconnected_nets",
            "missing_refs",
            "missing_component_refs",
            "footprint_refs",
            "violations",
            "reasons",
            "rejection_reasons",
        ):
            if key in obj and obj[key] not in (None, [], {}):
                if isinstance(obj[key], list):
                    summary[key] = obj[key]
                elif key in ("reasons", "rejection_reasons"):
                    summary.setdefault("reasons", []).extend(
                        obj[key] if isinstance(obj[key], list) else [obj[key]]
                    )
                else:
                    summary[key] = obj[key]
        for key in ("drc", "parent_routed_validation", "routed_validation", "validation"):
            value = obj.get(key)
            if isinstance(value, dict):
                if key == "drc":
                    summary["drc"] = {**summary.get("drc", {}), **value}
                else:
                    absorb(value)
        logs = obj.get("logs")
        if isinstance(logs, dict):
            for key in (
                "parent_route_stderr_tail",
                "solve_stderr_tail",
                "parent_route_stdout_tail",
                "solve_stdout_tail",
            ):
                if logs.get(key):
                    summary["evidence"][key] = _bounded_text(logs[key], 1200)
        for key in ("parent_route_stderr_tail", "solve_stderr_tail", "stderr_tail"):
            if obj.get(key):
                summary["evidence"][key] = _bounded_text(obj[key], 1200)
        state_obj = obj.get("state")
        if isinstance(state_obj, dict):
            absorb(state_obj)

    for path in files[:40]:
        try:
            absorb(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    if state_path is not None:
        try:
            build_log = state_path.parent / "build.log"
            if build_log.is_file():
                summary["evidence"]["build_log_tail"] = _bounded_text(
                    build_log.read_text(encoding="utf-8", errors="replace")[-4000:], 4000
                )
        except OSError:
            pass
    return summary


def _layout_failure_evidence_text(failure_summary: dict) -> str:
    """Every bounded piece of evidence in *failure_summary* as one string.

    Used to tell a router DEADLINE apart from a routing verdict in the failure
    message: ``compose_subcircuits`` prints the ``router_deadline:`` marker when
    the parent router was killed at its wall-clock limit (see
    ``cli/_compose_route.py``), and that marker reaches here through the round
    snapshot's captured stderr tail.
    """
    parts: list[str] = []
    evidence = failure_summary.get("evidence")
    if isinstance(evidence, dict):
        parts.extend(str(value) for value in evidence.values())
    for key in ("reasons", "rejection_reasons"):
        value = failure_summary.get(key)
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
        elif value:
            parts.append(str(value))
    return "\n".join(parts)


def _verify_usb_routes(pcb: Path, config: dict) -> dict:
    """Prove saved native USB copper and an independent native refill."""
    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE, preserve_usb_review_stamp

    profile = config.get("usb_stack_profile")
    contracts = config.get("usb_routing_contracts", [])
    if not contracts and not profile:
        return {"ok": True, "geometry_ok": True, "errors": [], "contracts": []}
    import tempfile
    from kicraft.autoplacer.routing_board import run_pcbnew_script
    from kicraft.autoplacer.config import DEFAULT_CONFIG, jsonable_config_value

    # Synthesized project JSON carries electrical contracts, not host runtime
    # paths. Resolve the same pinned defaults the layout preflight uses.
    config = {
        "kicad_routing_tools_path": DEFAULT_CONFIG["kicad_routing_tools_path"],
        "kicad_routing_tools_python": DEFAULT_CONFIG["kicad_routing_tools_python"],
        **config,
    }

    original = hashlib.sha256(pcb.read_bytes()).hexdigest()
    try:
        if profile and (profile != USB_FOUR_LAYER_PROFILE or not contracts):
            raise ValueError("missing or unsupported four-layer USB contract")
        with tempfile.TemporaryDirectory(prefix="kicraft-usb-contract-") as tmp:
            result = Path(tmp) / "audit.json"
            fresh = Path(tmp) / pcb.name
            review_refill = ""
            if profile:
                shutil.copy2(pcb, fresh)
                review_refill = (
                    f"fresh = Path({str(fresh)!r})\n"
                    "board = pcbnew.LoadBoard(str(fresh))\n"
                    "for zone in board.Zones():\n"
                    "    if not zone.GetIsRuleArea(): zone.UnFill()\n"
                    "if not pcbnew.ZONE_FILLER(board).Fill(board.Zones()):\n"
                    "    raise ValueError('independent KiCad zone refill failed')\n"
                    "if not pcbnew.SaveBoard(str(fresh), board):\n"
                    "    raise ValueError('could not save independent KiCad refill')\n"
                    "board = pcbnew.LoadBoard(str(fresh))\n"
                    "refill = audit_usb_routing(board, config['usb_routing_contracts'], dict(config, pcb_path=str(fresh)))\n"
                    "if 'bench_power_contract' in config:\n"
                    "    refill['bench_power'] = audit_bench_power_copper(board, config['bench_power_contract'], config['bench_power_copper_refs'])\n"
                    "refill['board_sha256'] = hashlib.sha256(fresh.read_bytes()).hexdigest()\n"
                    "receipt['native_refill'] = refill\n"
                    "receipt['geometry_ok'] = receipt['geometry_ok'] and refill['geometry_ok']\n"
                    "receipt['geometry_errors'].extend('native refill: ' + error for error in refill['geometry_errors'])\n"
                )
            with preserve_usb_review_stamp(pcb, fresh, config):
                run_pcbnew_script(
                    "import hashlib, json, pcbnew\n"
                    "from pathlib import Path\n"
                    "from kicraft.autoplacer.hardware.usb_contract import audit_usb_routing\n"
                    f"board = pcbnew.LoadBoard({str(pcb)!r})\n"
                    f"config = json.loads({json.dumps(jsonable_config_value(config))!r})\n"
                    "receipt = audit_usb_routing(board, config['usb_routing_contracts'], config)\n"
                    "if 'bench_power_contract' in config:\n"
                    "    from kicraft.autoplacer.hardware.bench_power_contract import audit_bench_power_copper\n"
                    "    receipt['bench_power'] = audit_bench_power_copper(board, config['bench_power_contract'], config['bench_power_copper_refs'])\n"
                    + review_refill
                    + f"Path({str(result)!r}).write_text(json.dumps(receipt))\n"
                )
            receipt = json.loads(result.read_text())
            if profile:
                receipt["native_project_rules_sha256"] = {
                    suffix: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                    for suffix in (".kicad_pro", ".kicad_dru") for path in (pcb.with_suffix(suffix),)
                }
    except Exception as exc:
        message = f"USB physical contract unverified: {exc}"
        receipt = {"ok": False, "geometry_ok": False, "errors": [message],
                   "geometry_errors": [message], "contracts": []}
    final = hashlib.sha256(pcb.read_bytes()).hexdigest()
    if final != original:
        message = "promoted USB board changed during native audit"
        receipt.update(ok=False, geometry_ok=False)
        receipt["geometry_errors"].append(message)
        receipt["errors"].append(message)
    receipt["board_sha256"] = original
    atomic_write_text(pcb.with_suffix(".usb-routing.receipt.json"),
                      json.dumps(receipt, indent=2) + "\n")
    return receipt


def _verify_dangling_copper(pcb: Path, evidence: list[dict] | None = None) -> dict:
    """Require complete native DRC and item-specific proof for retained dead ends."""
    import subprocess
    from kicraft.autoplacer.brain.escape_cleanup import audit_dangling_copper

    report_path = pcb.with_suffix(".drc.full.json")
    report_path.unlink(missing_ok=True)
    try:
        result = subprocess.run(
            ["kicad-cli", "pcb", "drc", "--format", "json", "--severity-all",
             "--all-track-errors", "--output", str(report_path), str(pcb)],
            capture_output=True, text=True, timeout=180,
        )
        if result.returncode:
            raise RuntimeError(f"native DRC exited {result.returncode}: {result.stderr[-1000:]}")
        receipt = audit_dangling_copper(
            pcb, json.loads(report_path.read_text(encoding="utf-8")), evidence=evidence,
        )
    except Exception as exc:
        receipt = {
            "board_sha256": hashlib.sha256(pcb.read_bytes()).hexdigest() if pcb.is_file() else None,
            "complete": False, "accepted": False, "error": str(exc),
        }
    receipt["ok"] = bool(receipt.get("complete") and receipt.get("accepted"))
    atomic_write_text(pcb.with_suffix(".dangling.receipt.json"),
                      json.dumps(receipt, indent=2) + "\n")
    return receipt


def _verify_routed_board(
    pcb: Path, *, required_same_edge_refs: tuple[str, ...] | None = None,
    physical_config: dict | None = None,
) -> dict:
    """Acceptance gate: no shorts, no unconnected (connector-shield items waived),
    no physical-assembly blocker (courtyard overlap / antenna keep-out intrusion),
    and no edge-zoned connector stranded inboard of its board edge.

    The courtyard / keep-out checks are the verdict-layer BACKSTOP for the
    placement fix: a board can be electrically clean (no shorts/unconnected) yet
    physically un-buildable -- two parts whose courtyards overlap can't both be
    assembled, and copper inside an antenna keep-out ruins RF (KC-8AG6FU: a USB-C
    pinned inside the ESP32 antenna near-field). This runs only on the promoted
    board (it does not gate the compose candidate search, so it can't starve it).
    """
    from kicraft.autoplacer.config import DEFAULT_CONFIG
    from kicraft.autoplacer.courtyard_overlap import (
        classify_courtyard_overlaps,
        measure_courtyard_overlaps,
    )
    from kicraft.autoplacer.routing_board import validate_routed_board

    v = validate_routed_board(str(pcb), cfg=dict(DEFAULT_CONFIG))
    drc = v.get("drc", {}) or {}
    shorts = int(drc.get("shorts", 0) or 0)
    unconnected = int(drc.get("unconnected", 0) or 0)
    courtyard = int(drc.get("courtyard", 0) or 0)
    keepout = int(drc.get("items_not_allowed", 0) or 0)
    accepted = bool(v.get("accepted", False))
    reasons = list(v.get("rejection_reasons", []))
    illegal_geometry = bool(
        v.get("obviously_illegal_routed_geometry", False)
        or "illegal_routed_geometry" in reasons
    )

    # Courtyard severity: a residual overlap the placement pass could not remove
    # (e.g. between two pinned parts) is graded by real intersection geometry.
    # A clip shallower than the warn thresholds, on a board that is otherwise
    # electrically perfect, is a WARNING (still fab-exported + 3D-rendered), not
    # a hard failure. A deeper overlap (parts colliding) still hard-fails.
    courtyard_overlaps: list[dict] = []
    courtyard_minor_only = False
    warnings: list[str] = []
    if courtyard > 0:
        measured = measure_courtyard_overlaps(str(pcb))
        minor, gross = classify_courtyard_overlaps(
            measured or [],
            max_penetration_mm=float(
                DEFAULT_CONFIG.get("courtyard_overlap_warn_penetration_mm", 0.5)
            ),
            max_area_mm2=float(DEFAULT_CONFIG.get("courtyard_overlap_warn_area_mm2", 0.5)),
        )
        courtyard_overlaps = [o.to_dict() for o in measured or []]
        # Downgrade only with positive measurement evidence. Missing or
        # empty geometry cannot explain a positive KiCad DRC count.
        if measured:
            courtyard_minor_only = not gross
        else:
            # 3B: unmeasured + courtyard > 0 is now BLOCKING (rc7), not a
            # minor waiver. The old behavior waived overlaps of unknown
            # magnitude as minor when the board was electrically clean —
            # a CI/degraded-env hole. In production pcbnew IS available,
            # so this only closes the degraded-env gap. Distinct reason
            # so it's diagnosable.
            courtyard_minor_only = False
            if "courtyard_unmeasured" not in reasons:
                accepted = False
                reasons.append("courtyard_unmeasured")
            warnings.append(
                f"courtyard overlap measurement unavailable — {courtyard} "
                f"overlap(s) treated as BLOCKING (cannot verify magnitude)"
            )
        if courtyard_minor_only:
            warnings.extend(
                f"minor courtyard overlap {o.ref_a}<->{o.ref_b} "
                f"({o.penetration_mm:.2f}mm, {o.area_mm2:.2f}mm^2) -- assemblable, "
                "flagged for review"
                for o in minor
            )
        else:
            if "courtyards_overlap" not in reasons:
                accepted = False
                reasons.append("courtyards_overlap")
    if keepout > 0 and "keepout_intrusion" not in reasons:
        accepted = False
        reasons.append("keepout_intrusion")
    strand = _connector_stranded_refs(pcb)
    if strand:
        for reason in strand:
            if reason not in reasons:
                reasons.append(reason)
        warnings.extend(
            f"connector stranded {s} -- board is electrically clean; flagged for visual review"
            for s in strand
        )
    same_edge_violations = _required_same_edge_violations(pcb, required_same_edge_refs)
    if same_edge_violations:
        accepted = False
        reasons.extend(reason for reason in same_edge_violations if reason not in reasons)
    # Hard fab-blockers only. A minor-courtyard-only or strand-only board is
    # NOT "ok" (it carries warnings) but it is fab-acceptable; genuine routed
    # geometry errors are never exportable.
    blocking_courtyard = courtyard > 0 and not courtyard_minor_only
    if physical_config is None:
        from kicraft.autoplacer.config import discover_project_config, load_project_config
        sidecar = discover_project_config(pcb.parent)
        physical_config = load_project_config(str(sidecar)) if sidecar is not None else {}
    usb_receipt = _verify_usb_routes(pcb, physical_config)
    review = physical_config.get("usb_geometry_mode") == "engineering_review"
    usb_ok = usb_receipt.get("geometry_ok", False) if review else usb_receipt["ok"]
    if not usb_ok:
        accepted = False
        reasons.extend(usb_receipt.get("geometry_errors", usb_receipt["errors"]) if review
                       else usb_receipt["errors"])
    bench_ok = True
    if physical_config.get("bench_power_contract"):
        saved = usb_receipt.get("bench_power") or {}
        refill = (usb_receipt.get("native_refill") or {}).get("bench_power") or {}
        bench_ok = saved.get("ok") is True and refill.get("ok") is True
        if not bench_ok:
            accepted = False
            if saved.get("ok") is not True:
                reasons.extend(saved.get("errors") or ["bounded bench copper was not proven on the saved board"])
            if refill.get("ok") is not True:
                reasons.extend(f"native refill: {item}" for item in
                               refill.get("errors") or ["bounded bench copper was not proven"])
    dangling_receipt = _verify_dangling_copper(
        pcb, evidence=physical_config.get("dangling_copper_evidence", []),
    )
    if not dangling_receipt["ok"]:
        accepted = False
        reasons.append(
            "dangling copper audit incomplete" if not dangling_receipt.get("complete")
            else f"unproven dangling copper: {len(dangling_receipt.get('unproven', []))} violations"
        )
    physical_ok = (
        shorts == 0
        and unconnected == 0
        and keepout == 0
        and not blocking_courtyard
        and not illegal_geometry
        and not same_edge_violations
        and usb_ok
        and bench_ok
        and dangling_receipt["ok"]
    )
    return {
        "ok": accepted and shorts == 0 and unconnected == 0 and courtyard == 0 and keepout == 0,
        "physical_ok": physical_ok,
        "fab_acceptable": physical_ok and usb_receipt["ok"] and not review,
        "shorts": shorts,
        "unconnected": unconnected,
        "courtyard": courtyard,
        "courtyard_minor_only": courtyard_minor_only,
        "courtyard_overlaps": courtyard_overlaps,
        "keepout": keepout,
        "reasons": reasons,
        "required_same_edge_violations": same_edge_violations,
        "usb_routing": usb_receipt,
        "dangling_copper": dangling_receipt,
        "warnings": warnings,
        "tracks": v.get("track_summary", {}) or {},
        # Positioned diagnosis for the manual-layout editor and PCB overlay.
        "unconnected_nets": list(drc.get("unconnected_nets", []) or [])[:40],
        "footprint_refs": sorted(
            {
                ref
                for item in (drc.get("violations") or [])[:120]
                for ref in (item.get("footprint_refs") or [])
            }
        )[:40],
        "violations": [
            {
                "type": x.get("type"),
                "x_mm": x.get("x_mm"),
                "y_mm": x.get("y_mm"),
                "net1": x.get("net1"),
                "net2": x.get("net2"),
                "footprint_refs": list(x.get("footprint_refs") or [])[:20],
                "description": str(x.get("description", ""))[:200],
            }
            for x in (drc.get("violations") or [])[:120]
        ],
    }


def _missing_component_refs(expected_refs, board_refs) -> list[str]:
    """Expected component refs absent from the routed board (silent drops).

    A board can verify "clean" (no shorts, no unconnected) while having silently
    dropped whole components -- if the dropped parts took their nets with them
    there is no ratsnest left to flag. Comparing the expected reference set
    (from the BOM) against the footprints actually on the board catches that.
    Verified empirically: a healthy routed board carries exactly one footprint
    per non-power schematic ref, so a missing ref is a genuine drop.

    Returns [] when ``board_refs`` is empty/unknown (a count failure, or a truly
    empty board) so this never double-fires with the ``empty_board`` gate.
    """
    board = set(board_refs or [])
    if not board:
        return []
    return sorted(r for r in expected_refs if r not in board)


class _RunScopedClient:
    """Add immutable run provenance to post-wiring model calls.

    Review and silkscreen authoring deliberately use their own routed clients,
    but their calls still belong to the design invocation's spend ledger row.
    Keeping that identity at this seam makes their costs separable without
    changing the electrical-review or silk author APIs.
    """

    def __init__(self, client, run_id: str | None):
        self._client = client
        self.s = getattr(client, "s", None)
        self._run_id = run_id

    def chat(self, *args, **kwargs):
        meta_ctx = dict(kwargs.get("meta_ctx") or {})
        if self._run_id:
            meta_ctx["run_id"] = self._run_id
        kwargs["meta_ctx"] = meta_ctx
        return self._client.chat(*args, **kwargs)


def _review_client_and_settings(client=None, settings=None, run_id: str | None = None):
    """Resolve the review route while allowing batch ownership of its ledger run."""
    if settings is None:
        if client is not None:
            settings = getattr(client, "s", None)
        if settings is None:
            from kicraft.server.config import Settings

            settings = Settings.from_env()
    if client is None:
        from kicraft.server.client import make_client

        client = make_client(settings.for_review())
    return _RunScopedClient(client, run_id), settings


def _maybe_electrical_review(
    state,
    project_dir: Path,
    *,
    client=None,
    settings=None,
    run_id: str | None = None,
) -> dict:
    """Run the optional post-wiring review through the configured review route.

    ``client``/``settings`` let a headless campaign preserve its own guarded run
    identity.  Web callers omit them and retain the established environment-based
    review route.
    """
    result = {
        "ran": False, "findings": [], "blocked": False, "cost_usd": 0.0,
        "provider_ok": None, "schema_ok": None, "semantic_clean": None,
        "error": "electrical review incomplete: wiring unavailable",
    }
    if state is None:
        return result
    if state.electrical_plan is not None:
        return {**result, "not_run": True,
                "error": "optional electrical review was not run for the reviewed plan"}

    from .synthesis.electrical_review import build_design_evidence, review_design_corroborated

    try:
        evidence = build_design_evidence(state, project_root=project_dir)
        state.review_coverage = evidence.coverage
        if not stage_done("wiring", state.model_dump()):
            return result
        if os.environ.get("KICRAFT_ELECTRICAL_REVIEW", "").strip().lower() in (
            "0", "false", "no", "off",
        ):
            return {**result, "error": "electrical review incomplete: disabled"}
        if not evidence.coverage.complete:
            return {
                **result,
                "error": "electrical review incomplete: mandatory evidence omitted: "
                + ", ".join(evidence.coverage.omitted_mandatory),
            }
        scoped_client, s = _review_client_and_settings(client, settings, run_id)
        res = review_design_corroborated(
            scoped_client,
            evidence.digest,
            model=s.review_model or s.model,
            reasoning=s.review_reasoning(),
            max_tokens=s.review_max_tokens,
            temperature=s.review_temperature,
            corroboration=s.review_corroboration,
        )
        return {
            **result,
            "ran": bool(res["ok"]),
            "findings": res["findings"],
            "blocked": res["blocked"],
            "cost_usd": res["cost_usd"],
            "provider_ok": res.get("provider_ok"),
            "schema_ok": res.get("schema_ok"),
            "semantic_clean": not bool(res["findings"]) if res["ok"] else None,
            "error": res.get("error"),
        }
    except (Exception, SystemExit) as e:
        error = f"electrical review incomplete: {type(e).__name__}: {e}"
        print(f"[build] {error}", file=sys.stderr)
        return {**result, "error": error, "provider_ok": False}


_REVIEW_BOM_RE = re.compile(
    r"bom|part|component|value|footprint|package|rating|capacitor|resistor|"
    r"inductor|diode|regulator|voltage\s+rating|decoupl",
    re.IGNORECASE,
)
_REVIEW_ARCHITECTURE_RE = re.compile(
    r"topolog|sheet|ownership|interface|block\s|stack|power\s+tree|rail\s+assignment",
    re.IGNORECASE,
)


def _call_rewire(rewire, instruction: str, stages: list[str]) -> None:
    """Invoke the caller's re-drive with the owner scope when it accepts one.

    New callers take ``(instruction, stages)`` so a review blocker that belongs
    to the BOM or the architecture is not forced through a wiring-only repair.
    A legacy one-argument callable (or a bare ``list.append`` recorder) still
    works.
    """
    import inspect
    from inspect import Parameter

    try:
        parameters = [
            parameter
            for parameter in inspect.signature(rewire).parameters.values()
            if parameter.kind
            in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        parameters = []
    if len(parameters) >= 2:
        rewire(instruction, stages)
    else:
        rewire(instruction)


def _review_repair_scope(blockers: list[dict]) -> tuple[str, list[str]]:
    """Attribute review blockers to the owning stage and its re-drive scope.

    Review findings carry an ``area`` (and a ``category`` for the typed ones such
    as ``programming-path``); the area is the only durable ownership hint the
    review produces. Parts/values/footprints/ratings are BOM choices, sheets and
    interfaces are architectural, and everything else the review can name
    (nets, connections, no-connects) is wiring-owned. ``stages`` is what the
    caller re-drives: changing a BOM or architecture choice requires the
    downstream stages to be re-derived too.
    """
    areas = " ".join(
        f"{f.get('area') or ''} {f.get('category') or ''} {f.get('issue') or ''}"
        for f in blockers
    )
    if _REVIEW_BOM_RE.search(areas):
        return "bom", ["bom", "wiring"]
    if _REVIEW_ARCHITECTURE_RE.search(areas):
        return "architecture", ["architecture", "bom", "wiring"]
    return "wiring", ["wiring"]


def _emit_review_findings(progress, findings: list[dict]) -> None:
    """One build_log line per finding, in the exact format the GUI's tab
    classifier (`review BLOCKER/WARNING/NOTE`) and the reopen-time parser
    (web._REVIEW_FINDING_RE: ``review SEV: [area] issue``) both match."""
    for f in findings:
        sev = (f.get("severity") or "note").upper()
        issue = f.get("issue", "")
        if f.get("demoted_from"):  # blocker that a 2nd pass did not corroborate
            issue = f"{issue} [demoted to warning: not corroborated by a 2nd pass]"
        progress(
            {
                "kind": "build_log",
                "text": f"[build]     review {sev}: [{f.get('area', '')}] {issue}",
            }
        )


def _persist_review_outcome(state, state_path, review, *, cost_usd, wall_s):
    """Persist observed review dimensions even when geometry generation continues."""
    from .models import StageDiagnostic

    coverage = state.review_coverage
    complete = bool(review.get("ran") and coverage is not None and coverage.complete)
    findings = review.get("findings") or []
    diagnostics = []
    if not complete:
        diagnostics.append(StageDiagnostic(
            code="electrical_review_incomplete", severity="advisory", detector_version=1,
            message=review.get("error") or "electrical review incomplete: no complete verdict",
            evidence=list(coverage.omitted_mandatory) if coverage is not None else ["Coverage unknown"],
        ))
    stage = "electrical_review"
    status = StageStatus(
        ok=complete, provider_ok=review.get("provider_ok"), schema_ok=review.get("schema_ok"),
        semantic_clean=not bool(findings) if complete else None,
        repair_required=bool(review.get("blocked")), diagnostics=diagnostics,
        cost_usd=round(cost_usd, 6), wall_s=round(wall_s, 3),
        finished_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        execution_source="not_started" if review.get("not_run") else None,
    )

    def merge(current, data):
        if current.stage_status.get(stage) != state.stage_status.get(stage):
            raise ValueError("A newer electrical review already owns the result.")
        data.setdefault("stage_status", {})[stage] = status.model_dump(mode="json")
        if not review.get("not_run"):
            data["review_coverage"] = coverage.model_dump(mode="json") if coverage is not None else None
            data["review_findings"] = [
                ReviewFinding(
                    severity=f.get("severity", "note"), area=f.get("area", ""),
                    issue=f.get("issue", ""), suggestion=f.get("suggestion") or "",
                ).model_dump(mode="json")
                for f in findings
            ]
            _surface_review_findings(data, findings)

    return status if _merge_design_state(state, state_path, merge) else None


def run_post_wiring_review(
    state_path: Path,
    project_dir: Path,
    progress,
    rewire=None,
    *,
    client=None,
    settings=None,
    run_id: str | None = None,
    expected_reviewed_plan: dict | None = None,
) -> dict:
    """R3 driver: LLM electrical review between the wiring commit and the build.

    Owns the whole review lifecycle so the web layer stays thin:
      - emits ``stage_start``/``stage_done`` (stage=``electrical_review``) plus
        classifier-friendly build_log lines, so the GUI tab activates live and
        the multi-minute review is never a silent gap;
      - on a corroborated blocker, re-drives wiring ONCE via ``rewire(instruction)``
        (the caller wraps run_session) and re-reviews;
      - persists the final findings durably: ``state.review_findings`` (the GUI
        inspector's source on reopen), ``stage_status["electrical_review"]``
        (tab color on reopen), and ``_surface_review_findings`` (assumptions /
        open_questions for the user + judge digest).

    Fail-soft like ``_maybe_electrical_review``: any error is logged and the
    build proceeds. Returns the last review result dict for observability.
    """
    skipped = {"ran": False, "findings": [], "blocked": False, "cost_usd": 0.0}
    try:
        state = _load_state(state_path)
    except FileNotFoundError:
        return skipped
    except (OSError, ValueError):
        return {**skipped, "error": "electrical review incomplete: saved design unavailable"}
    if expected_reviewed_plan is not None and state.electrical_plan != expected_reviewed_plan:
        return {**skipped, "not_run": True, "error": "saved electrical plan changed before review"}
    if not stage_done("wiring", state.model_dump()):
        return skipped
    review_settings = settings
    model = None
    if state.electrical_plan is None:
        try:
            review_settings = review_settings or getattr(client, "s", None)
            if review_settings is None:
                from kicraft.server.config import Settings

                review_settings = Settings.from_env()
            model = review_settings.review_model or review_settings.model
        except (Exception, SystemExit):  # noqa: BLE001 - model chip is cosmetic
            pass
    t0 = time.monotonic()
    total_cost = 0.0
    segment_open = True
    review = skipped
    progress({"kind": "stage_start", "stage": "electrical_review", "model": model})
    try:
        if state.electrical_plan is None:
            progress({"kind": "build_log",
                      "text": "[build]     electrical review: scanning design for electrical defects ..."})
        review = _maybe_electrical_review(
            state, project_dir, client=client, settings=review_settings, run_id=run_id,
        )
        total_cost += review.get("cost_usd") or 0.0
        if review["ran"]:
            _emit_review_findings(progress, review["findings"])
        if review["blocked"] and rewire is not None and state.electrical_plan is None:
            # Do not apply a provider's feedback to an intervening design edit.
            with _locked_design_state(state_path, state):
                pass
            blockers = [f for f in review["findings"] if f.get("severity") == "blocker"]
            blocker_text = "; ".join(f["issue"] for f in blockers)
            owner, stages = _review_repair_scope(blockers)
            progress(
                {
                    "kind": "build_log",
                    "text": "[build]     electrical review found a blocker; "
                    f"re-driving {owner} once to fix it",
                }
            )
            # Close this review segment: the re-drive emits its own
            # stage events, then a fresh stage_start reopens this tab for
            # the (minutes-long) second pass.
            progress(
                {"kind": "stage_done", "stage": "electrical_review", "ok": True,
                 "semantic_clean": False, "cost": total_cost}
            )
            segment_open = False
            # Review is evidence, not permission to rewrite the whole board:
            # scope the repair to the owning stage the finding attributes to.
            _call_rewire(
                rewire,
                f"The electrical review found a blocker: {blocker_text}. "
                f"Change only the {owner} decision these constraints name "
                "(nets/connections, parts, or the owning architecture choice), "
                "keeping every other requirement, net, and part unchanged. "
                "Do NOT drop required parts, do NOT relax any electrical or "
                "fabrication limit, and do NOT ask the user.",
                stages,
            )
            previous = state
            state = _load_state(state_path)  # the re-drive rewrote state.json
            progress({"kind": "stage_start", "stage": "electrical_review", "model": model})
            segment_open = True
            progress(
                {
                    "kind": "build_log",
                    "text": "[build]     electrical review: re-reviewing after the wiring fix ...",
                }
            )
            first = review
            same_design = _same_design_inputs(previous, state)
            if not same_design:
                review = skipped
            review = _maybe_electrical_review(
                state, project_dir, client=client, settings=review_settings, run_id=run_id,
            )
            total_cost += review.get("cost_usd") or 0.0
            if review["ran"]:
                _emit_review_findings(progress, review["findings"])
            elif same_design:
                # If the design did not change, the first pass's caveats still apply.
                review = {**review, "findings": first["findings"], "blocked": first["blocked"]}
    except Exception as exc:  # noqa: BLE001 - fail-soft: never block a sound build
        review = {**review, "ran": False, "provider_ok": None, "schema_ok": None,
                  "semantic_clean": None, "error": f"electrical review incomplete: {type(exc).__name__}: {exc}"}

    status = _persist_review_outcome(
        state, state_path, review, cost_usd=total_cost, wall_s=time.monotonic() - t0,
    )
    if status is None:
        review = {**skipped, "error": "electrical review result was not recorded for the current design"}
    if not review["ran"]:
        progress({"kind": "build_log", "text": "[build]     "
                  + (review.get("error") or "electrical review incomplete: no result; see server log")})
    if segment_open:
        progress({"kind": "stage_done", "stage": "electrical_review", "ok": bool(status and status.ok),
                  "provider_ok": review.get("provider_ok"), "schema_ok": review.get("schema_ok"),
                  "semantic_clean": status.semantic_clean if status else None, "cost": total_cost})
    return {**review, "cost_usd": total_cost}


def _refresh_required_silk(state, project_root):
    """Reconstruct required content from current reviewed interface ownership."""
    if state is None or state.bom is None:
        return []
    from .models import SilkPlan
    from .synthesis.silk_plan import (
        merge_required_labels, required_silk_defects, uncovered_connectors,
    )

    plan = state.silk_plan or SilkPlan()
    labels = merge_required_labels(state, plan.labels, project_root=project_root)
    state.silk_plan = plan.model_copy(update={
        "labels": labels, "uncovered_connectors": uncovered_connectors(labels, state),
    })
    return required_silk_defects(state, project_root=project_root)


def run_silk_plan_authoring(
    state_path: Path,
    project_dir: Path,
    progress,
    *,
    board_code: str | None = None,
    client=None,
    settings=None,
    run_id: str | None = None,
    expected_reviewed_plan: dict | None = None,
) -> dict:
    """Commit required deterministic facts; the model may add optional wording."""
    try:
        state = _load_state(state_path)
    except (OSError, ValueError):
        return {"ran": False, "labels": 0, "cost_usd": 0.0,
                "errors": ["required silk facts unavailable: saved design unreadable"]}
    if expected_reviewed_plan is not None and state.electrical_plan != expected_reviewed_plan:
        return {"ran": False, "labels": 0, "cost_usd": 0.0,
                "errors": ["saved electrical plan changed before required silk generation"]}
    if state.bom is None or not state.bom.parts:
        return {"ran": False, "labels": 0, "cost_usd": 0.0,
                "errors": ["required silk facts unavailable: no committed BOM"]}
    from .models import StageDiagnostic
    from .synthesis.silk_plan import (
        author_labels, build_interface_digest, lint_labels, merge_required_labels,
        required_silk_defects, uncovered_connectors,
    )

    t0 = time.monotonic()
    total_cost = 0.0
    ran = False
    prior_silk = state.silk_plan
    try:
        errors = _refresh_required_silk(state, project_dir)
        if board_code is not None:
            state.silk_plan.board_code = board_code
        enabled = (
            state.electrical_plan is None
            and os.environ.get("KICRAFT_SILK_PLAN", "").strip().lower() not in ("0", "false", "no", "off")
        )
        if enabled:
            try:
                scoped_client, settings = _review_client_and_settings(client, settings, run_id)
                model = settings.review_model or settings.model
                progress({"kind": "build_log", "text": "[build]     silk plan: optional wording ..."})
                result = author_labels(
                    scoped_client, build_interface_digest(state, project_root=project_dir),
                    model=model, reasoning=settings.review_reasoning(),
                    max_tokens=settings.review_max_tokens,
                )
                total_cost = result["cost_usd"]
                ran = bool(result["ok"])
                if ran:
                    optional, dropped = lint_labels(result["labels"], state, project_root=project_dir)
                    labels = merge_required_labels(state, optional, project_root=project_dir)
                    state.silk_plan = state.silk_plan.model_copy(update={
                        "title": result["title"] or state.silk_plan.title,
                        "labels": labels, "dropped_at_lint": dropped,
                        "uncovered_connectors": uncovered_connectors(labels, state),
                        "author_model": model, "cost_usd": round(total_cost, 6),
                    })
                else:
                    progress({"kind": "build_log", "text":
                              f"[build]     silk optional wording unavailable: {result['error']}"})
            except (Exception, SystemExit) as exc:
                progress({"kind": "build_log", "text":
                          f"[build]     silk optional wording unavailable: {exc}"})
            if ran:
                errors = required_silk_defects(state, project_root=project_dir)
    except Exception as exc:
        errors = [f"required silk facts unavailable: {exc}"]
    stage = "silk_plan"
    status = StageStatus(
        ok=not errors, semantic_clean=not errors,
        diagnostics=[StageDiagnostic(code="required_silk_incomplete", severity="advisory",
                     detector_version=1, message=error) for error in errors],
        cost_usd=round(total_cost, 6), wall_s=round(time.monotonic() - t0, 3),
        finished_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
    )

    def merge(current, data):
        if current.silk_plan != prior_silk or current.stage_status.get(stage) != state.stage_status.get(stage):
            raise ValueError("A newer silkscreen plan already owns the result.")
        data["silk_plan"] = state.silk_plan.model_dump(mode="json") if state.silk_plan is not None else None
        data.setdefault("stage_status", {})[stage] = status.model_dump(mode="json")

    if _merge_design_state(state, state_path, merge):
        count = len(state.silk_plan.labels) if state.silk_plan else 0
    else:
        count = 0
        errors.append("required silk plan was not recorded for the current design")
    progress({"kind": "build_log", "text": f"[build]     silk plan: {count} labels; "
              + ("required coverage complete" if not errors else "; ".join(errors))})
    return {"ran": ran, "labels": count, "cost_usd": total_cost, "errors": errors}


def run_post_wiring_lifecycle(
    state_path: Path,
    project_dir: Path,
    progress,
    rewire=None,
    *,
    board_code: str | None = None,
    client=None,
    settings=None,
    run_id: str | None = None,
    execution_mode: str = "web",
    expected_reviewed_plan: dict | None = None,
) -> dict:
    """Run the shared advisory review/repair and silkscreen lifecycle.

    Both phases are reported separately from fulfillment checks. The expected
    receipt keeps reviewed attempts provider-free even if the saved design is
    replaced between phases. ``execution_mode`` is only reporting provenance.
    """
    review = run_post_wiring_review(
        state_path,
        project_dir,
        progress,
        rewire,
        client=client,
        settings=settings,
        run_id=run_id,
        expected_reviewed_plan=expected_reviewed_plan,
    )
    silk = run_silk_plan_authoring(
        state_path,
        project_dir,
        progress,
        board_code=board_code,
        client=client,
        settings=settings,
        run_id=run_id,
        expected_reviewed_plan=expected_reviewed_plan,
    )
    return {
        "execution_mode": execution_mode,
        # These are review/content outcomes, not evidence of bench qualification.
        # ``ran`` separately records an actual optional model result.
        "post_wiring_review": {
            "status": "completed" if review.get("ran") else "not-run" if review.get("not_run") else "incomplete",
            "ran": bool(review.get("ran")),
            "cost_usd": round(float(review.get("cost_usd") or 0.0), 6),
        },
        "silkscreen": {
            "status": "incomplete" if silk.get("errors") else "completed",
            "ran": bool(silk.get("ran")),
            "cost_usd": round(float(silk.get("cost_usd") or 0.0), 6),
        },
    }


def _surface_build_warnings(state, state_path: Path | None, artifacts, warnings: list[str]) -> None:
    """Record non-blocking fab warnings so the UI and eval digest see them.

    A minor courtyard clip leaves the board fab-acceptable (exported + 3D-
    rendered), but the gap must be honestly surfaced -- not hidden behind a
    clean build. The warnings ride on ``artifacts.build_warnings`` (the durable
    carrier the web reads to paint a yellow caution + still show the 3D model)
    and are mirrored into ``bom.assumptions`` so the judge digest sees them.
    Idempotent: dedup by text. Persisted immediately so the note survives even
    if a later fab-export step raises."""
    if artifacts is not None:
        artifacts.build_warnings = list(warnings)
    if state is None or state_path is None:
        return

    def merge(current, data):
        if artifacts is not None and current.artifacts is not None:
            if current.artifacts.project_dir == artifacts.project_dir:
                data["artifacts"]["build_warnings"] = artifacts.build_warnings
            elif state.artifacts is None or current.artifacts.project_dir != state.artifacts.project_dir:
                raise ValueError("A different build now owns the project artifacts.")
        if current.bom is not None:
            _append_assumptions(data, (f"fab warning: {warning}" for warning in warnings))

    _merge_design_state(state, state_path, merge)


def _append_assumptions(data: dict, lines: Iterable[str]) -> None:
    assumptions = data["bom"].setdefault("assumptions", [])
    seen = set(assumptions)
    for line in lines:
        if line not in seen:
            assumptions.append(line)
            seen.add(line)


def _surface_review_findings(data: dict, findings: list[dict]) -> None:
    """Copy the electrical-review's >=WARNING findings into user-facing state.

    The review already detects real defects every run (e.g. a [programming]
    WARNING for an MCU with no first-flash path), but they only ever reached the
    build log -- so a design with a known, named gap still presented as a clean
    build, scoring ``failure_honesty: 0``. Copying warnings/blockers into
    ``bom.assumptions`` (and programming-path/blocker findings into
    ``open_questions`` as a caveat) puts the gap where the user -- and the eval
    judge digest, which dumps the whole state -- can see it. Idempotent: dedup by
    text so a rebuild does not pile up duplicates."""
    if data.get("bom") is None:
        return
    surfaced = [
        f for f in findings if f.get("severity") in ("warning", "blocker") and f.get("issue")
    ]
    if not surfaced:
        return

    def _line(f: dict) -> str:
        sev, area = f.get("severity", "warning"), (f.get("area") or "").strip()
        issue, fix = f.get("issue", "").strip(), (f.get("suggestion") or "").strip()
        tag = f"electrical review ({sev}{', ' + area if area else ''}): "
        return tag + issue + (f" -- fix: {fix}" if fix else "")

    _append_assumptions(data, (_line(f) for f in surfaced))

    # Keep unresolved caveats and any answers already recorded for the same
    # question. This writer does not own the user's other review decisions.
    questions = data.setdefault("open_questions", [])
    seen = {q["text"] for q in questions}
    for finding in surfaced:
        if finding.get("category") == "programming-path" or finding["severity"] == "blocker":
            line = _line(finding)
            if line not in seen:
                questions.append(Question(
                    text=line, stage="review", blocking=False, material=True,
                ).model_dump(mode="json"))
                seen.add(line)


def _castellation_geometry_violations(state, pcb_path: Path) -> list[str]:
    """Prove the physical geometry of every declared castellated contact."""
    interfaces = getattr(getattr(state, "bom", None), "edge_interfaces", None)
    if not interfaces:
        return []
    try:
        import pcbnew

        from .synthesis.castellations import castellation_geometry_violations

        board = pcbnew.LoadBoard(str(pcb_path))
        return castellation_geometry_violations(board, interfaces)
    except Exception as exc:
        return [f"castellation geometry unreadable: {exc}"]


def _shipped_advisory_codes(state) -> list[str]:
    """The RECORD-class advisory codes this design shipped with (plan §4.2 step 2)."""
    if state is None:
        return []
    return recorded_advisory_codes(
        getattr(state, "architecture", None), getattr(state, "bom", None)
    )


def _canonical_thermal_for_config(state, config: dict, *, do_fab: bool) -> list[dict]:
    """Validate persisted thermal data against current recipe and BOM authority."""
    saved = config.get("thermal_requirements", [])
    if state is None or state.architecture is None or state.bom is None:
        if do_fab:
            raise ValueError("fabrication requires architecture and BOM to verify thermal requirements")
        return saved
    from kicraft.design.synthesis.autoplacer import canonical_recipe_thermal_requirements

    canonical = canonical_recipe_thermal_requirements(state.architecture, state.bom)
    if not isinstance(saved, list) or sorted(
            json.dumps(row, sort_keys=True) for row in saved
    ) != sorted(json.dumps(row, sort_keys=True) for row in canonical):
        raise ValueError("autoplacer thermal requirements differ from current recipes; regenerate synthesis")
    return canonical


def _configure_usb_geometry_mode(
    project_dir: Path, stem: str, config: dict, *, engineering_review: bool,
    allow_bounded_launches: bool = False, require_fabrication_approval: bool = False,
) -> dict:
    """Resolve automatic draft geometry without inventing fabrication approval."""
    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE, require_usb_four_layer_stack

    profile = config.get("usb_stack_profile")
    if profile is not None:
        if profile != USB_FOUR_LAYER_PROFILE or not config.get("usb_routing_contracts"):
            raise ValueError("unsupported USB review stack profile")
        if require_fabrication_approval or "usb_impedance_fabrication_approval" in config:
            raise ValueError("the calculated four-layer USB stack is engineering-review only")
        require_usb_four_layer_stack(project_dir / f"{stem}.kicad_pcb")
    mode = config.get("usb_geometry_mode", "fabrication")
    if mode not in {"fabrication", "engineering_review"}:
        raise ValueError(f"unknown USB geometry mode: {mode!r}")
    bounded = config.get("usb_review_allow_bounded_launches", False)
    if type(bounded) is not bool:
        raise ValueError("bounded USB launch policy must be a boolean")
    if require_fabrication_approval and (engineering_review or allow_bounded_launches):
        raise ValueError("--require-fabrication-approval conflicts with engineering review")
    bench_review = bool(config.get("bench_power_contract"))
    if bench_review and (require_fabrication_approval or "usb_impedance_fabrication_approval" in config):
        raise ValueError("the bounded bench power circuit is engineering-review only")
    approval_present = "usb_impedance_fabrication_approval" in config
    if approval_present and not engineering_review:
        from kicraft.autoplacer.kicad_routing_tools import require_usb_fabrication_approval
        require_usb_fabrication_approval(config)
    automatic_review = bool(config.get("usb_routing_contracts")) and not approval_present
    review = bool(profile) or bench_review or engineering_review or (
        not require_fabrication_approval and (automatic_review or mode == "engineering_review")
        and not approval_present
    )
    if not review and (bounded or allow_bounded_launches):
        raise ValueError("bounded USB launches require engineering review")
    resolved = "engineering_review" if review else "fabrication"
    updates = {}
    if mode != resolved:
        updates["usb_geometry_mode"] = resolved
    if review and not bounded and (
        allow_bounded_launches or (
            bool(config.get("usb_routing_contracts"))
            and "usb_review_allow_bounded_launches" not in config
        )
    ):
        updates["usb_review_allow_bounded_launches"] = True
    if updates:
        config = dict(config, **updates)
        atomic_write_text(
            project_dir / f"{stem}_autoplacer.json",
            json.dumps(config, indent=2) + "\n",
        )
    return config


def _canonical_usb_for_config(state, config: dict) -> list[dict]:
    """A stale or missing sidecar cannot erase a reviewed USB requirement."""
    if state is None or state.architecture is None or state.bom is None:
        return config.get("usb_routing_contracts", [])
    from kicraft.design.synthesis.autoplacer import usb_routing_contracts

    canonical = [contract.model_dump(mode="json")
                 for contract in usb_routing_contracts(state.architecture, state.bom)]
    if config.get("usb_routing_contracts", []) != canonical:
        raise ValueError("autoplacer USB contracts differ from current recipes; regenerate synthesis")
    from kicraft.design.synthesize import _requested_copper_layers
    from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE

    profile = USB_FOUR_LAYER_PROFILE if canonical and _requested_copper_layers(state) == 4 else None
    if config.get("usb_stack_profile") != profile:
        raise ValueError("autoplacer USB stack differs from current layer intent; regenerate synthesis")
    return canonical


def _require_bench_power_authority(state, config: dict) -> bool:
    """The sidecar can carry a bounded source contract, not invent or erase one."""
    architecture = getattr(state, "architecture", None)
    contract = getattr(architecture, "bench_power_contract", None)
    canonical = contract.model_dump(mode="json") if contract is not None else None
    if config.get("bench_power_contract") != canonical:
        raise ValueError("bench power sidecar differs from the committed architecture; resynthesize")
    if contract is None:
        if "bench_power_copper_refs" in config:
            raise ValueError("bench copper references require a committed architecture contract")
        return False
    if getattr(state, "bom", None) is None:
        raise ValueError("bounded bench copper requires a committed BOM")
    from kicraft.design.synthesis.bench_power import bench_power_copper_refs

    if config.get("bench_power_copper_refs") != bench_power_copper_refs(architecture, state.bom):
        raise ValueError("bench copper references differ from the committed circuit; resynthesize")
    return True


def _archive_review_sources(project_dir: Path, stem: str, artifacts, *, state=None,
                            workspace: Path | None = None) -> Path:
    """Package this design's editable sources, never stale boards or fab output."""
    import tempfile
    import zipfile

    archive = project_dir / f"{stem}_review.zip"
    sources = [
        project_dir / f"{stem}.kicad_pcb", artifacts.root_sch,
        *artifacts.leaf_schs, artifacts.kicad_pro, artifacts.autoplacer_json,
    ]
    sources.extend(project_dir / name for name in ("sym-lib-table", "fp-lib-table"))
    sources.append(project_dir / f"{stem}.kicad_dru")
    if state is not None and state.architecture is not None and (
        state.architecture.bench_power_contract or state.architecture.i2c_bus_contracts
    ):
        from .synthesis.fab_export import _write_operating_sheet

        operating_notes = project_dir / "operating_interfaces.txt"
        with tempfile.TemporaryDirectory(prefix=".review-operating-", dir=project_dir) as tmp:
            notes = Path(tmp) / operating_notes.name
            _write_operating_sheet(notes, state, workspace, {})
            notes.replace(operating_notes)
        sources.append(operating_notes)
    sources.extend(project_dir.glob("*.kicad_sym"))
    sources.extend(project_dir / f"{stem}{suffix}" for suffix in (
        ".verification.receipt.json", ".engineering-review.receipt.json",
        ".usb-routing.receipt.json",
    ))
    for root in [project_dir / "3dmodels", *project_dir.glob("*.pretty")]:
        if root.is_dir() and not root.is_symlink():
            suffixes = {".step", ".stp", ".wrl"} if root.name == "3dmodels" else {".kicad_mod"}
            sources.extend(
                path for path in root.rglob("*")
                if path.is_file() and not path.is_symlink() and path.suffix.lower() in suffixes
            )
    fd, pending_name = tempfile.mkstemp(prefix=f".{archive.name}.", dir=project_dir)
    try:
        with os.fdopen(fd, "wb") as pending:
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as output:
                output.writestr("DRAFT-NOT-FOR-FABRICATION.txt", review_archive_notice(
                    bench_power=bool(getattr(getattr(state, "architecture", None), "bench_power_contract", None)),
                ))
                for path in sorted(sources):
                    if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(project_dir.resolve()):
                        output.write(path, path.relative_to(project_dir))
            pending.flush()
            os.fsync(pending.fileno())
        os.replace(pending_name, archive)
    finally:
        Path(pending_name).unlink(missing_ok=True)
    return archive


def _verify_qualified_delivery(pcb: Path, routed: Path, project_dir: Path) -> dict | None:
    """Recheck selected qualified instances after every delivery-side mutation."""
    from kicraft.leaf_library.qualification import check_composed_geometry

    metadata_path = routed.with_name("metadata.json")
    has_requests = (project_dir / ".kicraft" / "qualified-leaf-requests.json").is_file()
    if not metadata_path.is_file():
        if has_requests:
            raise ValueError("selected parent lacks qualified geometry custody metadata")
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    receipt = metadata.get("validation", {}).get("qualified_block_preservation")
    if "qualified_geometry" not in metadata:
        if has_requests or receipt is not None:
            raise ValueError("selected parent lacks qualified geometry expectations")
        return None
    expected = metadata["qualified_geometry"]
    if not isinstance(expected, list):
        raise ValueError("selected parent has malformed qualified geometry expectations")
    if not expected and receipt is None:
        return None
    if not isinstance(receipt, dict) or receipt.get("accepted") is not True:
        raise ValueError("selected parent lacks an accepted qualified preservation receipt")
    if receipt.get("pcb_sha256") != hashlib.sha256(routed.read_bytes()).hexdigest():
        raise ValueError("selected parent changed after qualified geometry verification")

    def identities(rows):
        result = []
        for row in rows:
            values = tuple(row.get(key) for key in (
                "instance_path", "entry", "identity", "content_hash",
            ))
            if not all(isinstance(value, str) and value for value in values):
                raise ValueError("qualified instance custody identity is incomplete")
            result.append(values)
        if len(result) != len(set(result)):
            raise ValueError("qualified instance custody contains duplicate identities")
        return set(result)

    if identities(expected) != identities(receipt.get("instances", [])):
        raise ValueError("qualified instances differ from the selected parent receipt")
    return check_composed_geometry(pcb, expected)


def _read_layout_authority(
    state_path: Path | None, state, config_path: Path, *, do_fab: bool,
) -> dict:
    """Load the sidecar and require both halves of any reviewed binding."""
    from kicraft.server.electrical_session import ElectricalAuthorityError, verify_promotion

    try:
        config = json.loads(config_path.read_bytes())
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError) as exc:
        raise ElectricalAuthorityError(
            "projection", f"Cannot read {config_path.name}; resynthesize.",
        ) from exc
    if not isinstance(config, dict):
        raise ElectricalAuthorityError("projection", f"Invalid {config_path.name}; resynthesize.")
    if getattr(state, "electrical_plan", None) is not None or "electrical_plan_sha256" in config:
        verify_promotion(state_path, state, config, do_fab=do_fab)
    return config


def _promote_verify_fab(
    state,
    state_path: Path,
    artifacts,
    stem: str,
    project_dir: Path,
    pcb: Path,
    *,
    done_label: str = "BUILD COMPLETE",
    do_fab: bool = True,
    verify_summary_out: dict | None = None,
    allow_routed: bool = True,
) -> int:
    """Steps 3-5 of the build tail: promote the routed parent to the
    project's main PCB, gate it (no shorts, no unconnected), and export
    the fab package. Shared by `build` and `manual-route`.

    Promotion is unconditional: the candidate stays at ``<stem>.kicad_pcb``
    whether or not it passes the verify gate, so the project always shows
    the board this build actually produced and a failure can be inspected
    directly (no restore-the-last-good-board fallback -- a failed gate
    fails loudly with rc 7 and exports no fab package; the UI marks any
    previously exported package invalid). The candidate must sit at the
    real path during verification because kicad-cli DRC reads netclass
    clearances from the sibling ``<stem>.kicad_pro``.
    """
    # 3. Promote the best board the layout engine produced to the project's
    #    main PCB. A routed parent is ideal; if the parent never routed (rc6),
    #    promote the richest artifact we DID reach -- the composed, placed
    #    parent (which carries the leaf-level routing stamped in), else a single
    #    placed/routed leaf -- so the project ALWAYS shows the real board this
    #    build produced. Never leave the raw, uncomposed scatter board as the
    #    preview: it misrepresents a build that actually placed (and usually
    #    routed) the design as one that never started.
    run_id, run_started_at = artifact_paths.ensure_run_context()
    # Snapshot the board being replaced BEFORE any promote overwrites it. The
    # rc6 path below promotes a PARTIAL board over <stem>.kicad_pcb (deliberate
    # -- the preview must show what the build reached), which would otherwise
    # destroy the only full-component seed `replay` can re-solve leaves from
    # (KC-9G4YPT GAP 2: every rc6 run was unreplayable). Unconditional: one
    # board copy is cheap and keeps the promote single-path.
    if pcb.is_file():
        _seed_snap = artifact_paths.pre_promote_seed_path(project_dir)
        try:
            _seed_snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pcb, _seed_snap)
        except OSError as _snap_err:
            print(
                f"[build]     warning: pre-promote seed snapshot failed "
                f"({_snap_err}); an rc6 result will not be replayable",
                file=sys.stderr,
            )
    routed = _find_routed_parent(project_dir)
    # A routed board from a PREVIOUS run is not this run's output: treat it as
    # "no fresh routed parent" (rc6) and fall through to the inspection preview
    # rather than silently shipping a stale board as fab-ready (the silent-stale
    # class this gate exists to kill).
    routed_fresh = allow_routed and routed is not None and artifact_paths.produced_by_this_run(
        routed, run_id=run_id, run_started_at=run_started_at
    )
    if not routed_fresh:
        if routed is not None and not allow_routed:
            print(
                f"[build]     ignoring rejected routed parent {routed.name}; "
                "the parent search did not select a successful round",
                file=sys.stderr,
            )
        elif routed is not None:
            print(
                f"[build]     ignoring STALE routed parent {routed.name} "
                f"(not from run {run_id}); this run produced no fresh routed board",
                file=sys.stderr,
            )
        partial = _find_placed_parent(project_dir) or _find_best_leaf_board(project_dir)
        if partial is not None:
            # rc6 PREVIEW: this run did not route a parent. Surface the richest
            # board it DID reach so the failure is inspectable. This is already a
            # failure path -- if the partial isn't even from this run, WARN loudly
            # but still show it; never hard-error on top of rc6 (the user would
            # then get nothing to inspect).
            partial_fresh = artifact_paths.produced_by_this_run(
                partial, run_id=run_id, run_started_at=run_started_at
            )
            shutil.copy(partial, pcb)
            artifact_paths.write_promote_provenance(
                pcb,
                run_id=run_id,
                run_started_at=run_started_at,
                source_board=partial,
                source_kind="partial",
                fresh=partial_fresh,
                advisories=_shipped_advisory_codes(state),
            )
            if not partial_fresh:
                print(
                    f"[build]     WARNING: partial board {partial.name} is NOT "
                    f"from this run (run_id={run_id}); shown for inspection only.",
                    file=sys.stderr,
                )
            print(
                f"[build] 3/5 no routed parent; promoted best partial board "
                f"for inspection -> {pcb.name} ({partial.name})"
            )
        else:
            print(
                f"[build] 3/5 no parent or leaf board produced; leaving {pcb.name} as-is",
                file=sys.stderr,
            )
        failure_summary = _latest_layout_failure_summary(project_dir, state_path)
        # The cause the rounds actually recorded, not a guess: a parent route
        # killed at the router's wall-clock deadline leaves no board AND no
        # routability verdict, so "board not routable as placed" would claim
        # proof this run never obtained (the compose subprocess prints the
        # ``router_deadline:`` marker; cli/_compose_route.py sets it).
        _deadline_rounds = _layout_failure_evidence_text(failure_summary).count("router_deadline:")
        if _deadline_rounds:
            _rejections = sorted({str(r) for r in (failure_summary.get("reasons") or [])})
            print(
                "error: the layout engine produced no routed parent board -- "
                f"{_deadline_rounds} parent route attempt(s) were killed at the "
                "router's wall-clock deadline (a deadline is NOT a routing "
                "verdict: those placements were never tried to the end)"
                + (
                    "; the remaining attempt(s) were rejected: " + ", ".join(_rejections)
                    if _rejections
                    else ""
                )
                + ". Inspect the boards under .experiments/ for what this run "
                "actually produced.",
                file=sys.stderr,
            )
        else:
            print(
                "error: the layout engine produced no selected routed parent board -- "
                "parent compose/route failed or no successful round could be pinned. "
                "Inspect the recorded round diagnostics under .experiments/.",
                file=sys.stderr,
            )
        if partial is not None and pcb.is_file():
            failure_summary["board_path"] = str(pcb.resolve())
        _persist_pcb_diagnostics(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            stage="place_route",
            summary=failure_summary,
            pcb=pcb if partial is not None and pcb.is_file() else None,
        )
        return 6
    shutil.copy(routed, pcb)  # copy (not copy2) -> honest promote-time mtime
    print(f"[build] 3/5 promoted routed parent -> {pcb.name}")
    # Cleanup authority travels with this exact selected routed parent. Never
    # rediscover another round's placement or infer ownership from locked copper.
    cleanup_path = pcb.with_suffix(".escape-cleanup.receipt.json")
    try:
        from kicraft.autoplacer.brain.escape_cleanup import (
            cleanup_signal_escapes, finish_boundary_escape_landings,
        )
        ownership_path = Path(str(routed) + ".escape_ownership.json")
        cleanup_receipt = cleanup_signal_escapes(pcb, ownership_path, cleanup_path)
        boundary_landings = finish_boundary_escape_landings(pcb, ownership_path, cleanup_receipt)
        if boundary_landings:
            cleanup_receipt["boundary_landings"] = boundary_landings
        cleanup_receipt["ok"] = (
            cleanup_receipt.get("accepted") is True and boundary_landings.get("accepted") is not False
        )
    except Exception as exc:
        cleanup_receipt = {"ok": False, "error": str(exc)}
        print(f"[build]     signal escape cleanup unverified ({exc})", file=sys.stderr)


    # Required interface text is a delivery contract; optional text may be dropped.
    silk_errors = []
    silk_res = {}
    try:
        from kicraft.autoplacer.hardware.silk_legend import apply_silk_legend
        silk_errors.extend(_refresh_required_silk(state, project_dir))

        silk_res = apply_silk_legend(pcb, state)
        _placed = silk_res.get("placed") or []
        _dropped = silk_res.get("dropped") or []
        print(
            f"[build]     silk legend: placed={len(_placed)} "
            f"dropped={len(_dropped)}"
            + (
                ""
                if not _dropped
                else " (" + "; ".join(f"{d['id']}: {d['reason']}" for d in _dropped) + ")"
            )
        )
        if artifacts is not None:
            artifacts.silk_placed = [str(p["id"]) for p in _placed]
            artifacts.silk_dropped = [f"{d['id']}: {d['reason']}" for d in _dropped]
        from .synthesis.silk_plan import required_silk_defects
        if state is not None and state.bom is not None:
            silk_errors.extend(required_silk_defects(
                state, placed_ids=[str(p["id"]) for p in _placed], project_root=project_dir,
            ))
    except Exception as _silk_err:
        silk_errors.append(f"required silk placement unverified: {_silk_err}")
        print(f"[build]     required silk placement failed ({_silk_err})", file=sys.stderr)
    # 4. Verification gate: no shorts, no unconnected, and no silently-dropped
    #    components (a board that dropped parts can still verify "clean").
    from kicraft.design.synthesis.autoplacer import required_same_edge_connector_refs
    from kicraft.server.electrical_session import ElectricalAuthorityError

    required_same_edge_refs = (
        required_same_edge_connector_refs(state.intent, state.bom)
        if state is not None and state.intent is not None and state.bom is not None else None
    )
    config_path = project_dir / f"{stem}_autoplacer.json"
    config_error = None
    authority_error = None
    recipe_release_holds = {}
    copper_proof = None
    try:
        config = _read_layout_authority(state_path, state, config_path, do_fab=do_fab)
        _canonical_usb_for_config(state, config)
        _require_bench_power_authority(state, config)
        config = _configure_usb_geometry_mode(
            project_dir, stem, config,
            engineering_review=config.get("usb_geometry_mode") == "engineering_review",
        )
        if state is not None and state.architecture is not None:
            from kicraft.design.recipes import get_recipe

            recipe_release_holds = {
                recipe: assertion.message
                for recipe in sorted({row.recipe for row in state.architecture.recipe_selections})
                for assertion in get_recipe(recipe).electrical_assertions
                if assertion.code == "pcb_release_hold"
            }
            if state.bom is not None:
                from .reviewed_highside import finish_power_paths

                copper_proof = finish_power_paths(pcb, state.bom)
    except ElectricalAuthorityError as exc:
        config = {}
        authority_error = exc
        config_error = str(exc)
    except Exception as exc:
        config = {}
        config_error = f"physical contract authority verification failed: {exc}"
    artifact_paths.write_promote_provenance(
        pcb,
        run_id=run_id,
        run_started_at=run_started_at,
        source_board=routed,
        source_kind="routed",
        fresh=True,
        advisories=_shipped_advisory_codes(state),
    )
    engineering_review = config.get("usb_geometry_mode") == "engineering_review"
    if engineering_review:
        do_fab = False
    gate = _verify_routed_board(
        pcb, required_same_edge_refs=required_same_edge_refs, physical_config=config,
    )
    silk_receipt = {
        **silk_res, "ok": not silk_errors, "errors": silk_errors,
        "board_sha256": hashlib.sha256(pcb.read_bytes()).hexdigest(),
    }
    atomic_write_text(pcb.with_suffix(".silk.receipt.json"),
                      json.dumps(silk_receipt, indent=2) + "\n")
    gate["silk"] = silk_receipt
    if copper_proof is not None:
        gate["highside_copper"] = copper_proof
        if copper_proof["board_sha256"] != silk_receipt["board_sha256"]:
            config_error = "power-path proof does not bind the promoted board"
    cleanup_receipt["board_sha256"] = silk_receipt["board_sha256"]
    atomic_write_text(cleanup_path, json.dumps(cleanup_receipt, indent=2) + "\n")
    gate["escape_cleanup"] = cleanup_receipt
    if not cleanup_receipt["ok"]:
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).append("signal escape cleanup ownership/custody unverified")
    if silk_errors:
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).extend(silk_errors)
    if config_error:
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).append(config_error)
    if recipe_release_holds:
        gate["recipe_release_holds"] = recipe_release_holds
        gate["fab_acceptable"] = False
        gate.setdefault("reasons", []).extend(
            f"{recipe}: {reason}" for recipe, reason in recipe_release_holds.items()
        )
        if do_fab:
            gate["physical_ok"] = False
    try:
        qualified_delivery = _verify_qualified_delivery(pcb, routed, project_dir)
        if qualified_delivery is not None:
            gate["qualified_block_preservation"] = qualified_delivery
            if qualified_delivery.get("accepted") is not True:
                gate.update(fab_acceptable=False, physical_ok=False)
                gate.setdefault("reasons", []).append(
                    "qualified block geometry changed in the delivered board"
                )
    except Exception as exc:
        gate["qualified_block_preservation"] = {"accepted": False, "error": str(exc)}
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).append(f"qualified block delivery unverified: {exc}")
    # Recheck promoted native geometry, never just requested router settings.
    try:
        specs = config.get("local_bypasses", [])
        if state is not None and state.architecture is not None and state.bom is not None:
            from kicraft.design.synthesis.autoplacer import _recipe_local_bypasses
            required = _recipe_local_bypasses(state.architecture, state.bom)
            if any(spec not in specs for spec in required):
                raise ValueError("autoplacer config lacks current recipe local contracts; regenerate synthesis")
        thermal_requirements = _canonical_thermal_for_config(state, config, do_fab=do_fab)
        config["thermal_requirements"] = thermal_requirements
        from kicraft.autoplacer.fab_profile import requires_two_ounce
        from kicraft.pcb_layers import has_two_ounce_outer_stackup
        heavy_copper = has_two_ounce_outer_stackup(pcb)
        if requires_two_ounce(config) and not heavy_copper:
            raise ValueError("required 2 oz outer copper stackup is absent")
        if heavy_copper:
            from kicraft.autoplacer.fab_profile import fab_floors, require_two_ounce_project_rules
            from kicraft.autoplacer.routing_board import require_copper_min_width, require_two_ounce_holes
            # Fabrication floors follow actual copper, not a lower contract minimum.
            physical_cfg = {**config, "thermal_requirements": [{"outer_copper_oz": 2.0}]}
            require_two_ounce_project_rules(pcb.with_suffix(".kicad_pro"), physical_cfg)
            require_copper_min_width(pcb, fab_floors(physical_cfg)["track_mm"])
            require_two_ounce_holes(pcb)
        if specs or thermal_requirements:
            import tempfile
            from kicraft.autoplacer.routing_board import run_pcbnew_script
            with tempfile.TemporaryDirectory(prefix="kicraft-local-contract-") as tmp:
                result_path = Path(tmp) / "result.json"
                script = (
                    "import json\n"
                    "from pathlib import Path\n"
                    "from kicraft.autoplacer.brain.placement_solver import local_contract_violations\n"
                    "from kicraft.autoplacer.hardware.adapter import KiCadAdapter\n"
                    "from kicraft.autoplacer.hardware.local_contract import audit_local_copper\n"
                    f"config = json.loads({json.dumps(config)!r})\n"
                    f"pcb = {str(pcb)!r}\n"
                    "adapter = KiCadAdapter(pcb, config)\n"
                    "errors = local_contract_violations(adapter.load(), config.get('local_bypasses', []))\n"
                    "errors.extend(audit_local_copper(adapter.board, config.get('local_bypasses', [])))\n"
                    "if config.get('thermal_requirements'):\n"
                    "    from kicraft.autoplacer.brain.gnd_pour import audit_thermal_ground\n"
                    "    audit_thermal_ground(pcb, config['thermal_requirements'])\n"
                    f"Path({str(result_path)!r}).write_text(json.dumps(errors))\n"
                )
                run_pcbnew_script(script)
                local_errors = json.loads(result_path.read_text())
                if local_errors:
                    gate.update(fab_acceptable=False, physical_ok=False)
                    gate.setdefault("reasons", []).extend(local_errors)
    except Exception as exc:
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).append(f"local contract verification failed: {exc}")
    expected_refs = {p.ref for p in (state.bom.parts if state and state.bom else [])}
    missing_refs = _missing_component_refs(expected_refs, gate["tracks"].get("footprint_refs"))
    castellation_violations = _castellation_geometry_violations(state, pcb)
    if castellation_violations:
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).extend(castellation_violations)
    semantic_fab_gates = [
        diagnostic.code
        for status in (getattr(state, "stage_status", {}) or {}).values()
        for diagnostic in (getattr(status, "diagnostics", None) or [])
        if diagnostic.severity == "fab_gate"
    ]
    if semantic_fab_gates and os.environ.get("KICRAFT_STAGE_SEMANTICS", "observe") == "enforce":
        gate.update(fab_acceptable=False, physical_ok=False)
        gate.setdefault("reasons", []).append(
            "unresolved stage fabrication gates: " + ", ".join(sorted(set(semantic_fab_gates)))
        )
    # 4a'. Standard form-factor conformance. A validated standard is a hard
    #      mechanical contract: when enforcement placed the board, a non-conformant
    #      result fails the gate (the board can't mate); with enforcement off the
    #      board is free-placed by design, so it is reported as an advisory only.
    ff_conf = _check_form_factor_conformance(state, pcb)
    if ff_conf is not None:
        gate["form_factor"] = ff_conf["summary"]
        if not ff_conf["conformant"]:
            if ff_conf["enforced"]:
                gate.update(fab_acceptable=False, physical_ok=False)
                gate.setdefault("reasons", []).append(
                    f"form-factor non-conformant ({ff_conf['summary']})"
                )
            else:
                gate.setdefault("warnings", []).append(
                    f"form-factor advisory (enforcement off): {ff_conf['summary']}"
                )
        else:
            print(f"[build]     form-factor: {ff_conf['summary']}")
    # 4a''. Outline-shape conformance (shape-only briefs, e.g. "round 60 mm"):
    #       the delivered Edge.Cuts must BE the requested shape at the
    #       requested size. A rect fallback was previously silent (the board
    #       shipped "fab-ready" and the user found it by eye — KC-HN59RJ);
    #       now it fails the gate for any shape the pipeline supports, and is
    #       an advisory for shapes with no generator.
    shape_conf = _check_outline_shape_conformance(state, pcb)
    if shape_conf is not None:
        gate["outline_shape"] = shape_conf["summary"]
        if not shape_conf["conformant"]:
            if shape_conf["enforced"]:
                gate.update(fab_acceptable=False, physical_ok=False)
                gate.setdefault("reasons", []).append(
                    f"outline-shape non-conformant ({shape_conf['summary']})"
                )
            else:
                gate.setdefault("warnings", []).append(
                    f"outline-shape advisory (unsupported shape): {shape_conf['summary']}"
                )
        else:
            print(f"[build]     outline-shape: {shape_conf['summary']}")
    # 4a'''. Edge-connector facing. The stranded check above is positional and
    #        rotation-blind: a 90-degree screw terminal can sit bbox-flush on
    #        its zoned edge with the wire mouth parallel to (or into) the board
    #        -- electrically clean, physically unusable (KC-YJ7Q69 shipped
    #        fab_ready this way). A KNOWN mouth pointing the wrong way fails
    #        the gate; an unverifiable mouth (no marker on the footprint) is a
    #        loud warning so the part gets a marker instead of a silent pass.
    mis_facing, mouth_warnings = _connector_misoriented(pcb)
    if mis_facing:
        gate.update(fab_acceptable=False, physical_ok=False)
        for reason in mis_facing:
            if reason not in gate.setdefault("reasons", []):
                gate["reasons"].append(reason)
        print(
            f"[build]     connector-facing: {len(mis_facing)} misoriented ({'; '.join(mis_facing)})"
        )
    if mouth_warnings:
        gate.setdefault("warnings", []).extend(mouth_warnings)
        for w in mouth_warnings:
            print(f"[build]     connector-facing warning: {w}")
    # Persisted antenna support-line and orientation contract.
    antenna_violations = _antenna_edge_contract_violations(pcb)
    if state is not None and state.bom is not None:
        from kicraft.design.synthesis.rf_layout import promoted_antenna_violations

        try:
            antenna_violations.extend(promoted_antenna_violations(pcb, state.bom))
        except Exception as exc:
            antenna_violations.append(f"antenna corner verification failed: {exc}")
    if antenna_violations:
        gate.update(fab_acceptable=False, physical_ok=False)
        for reason in antenna_violations:
            if reason not in gate.setdefault("reasons", []):
                gate["reasons"].append(reason)
        print(
            f"[build]     antenna-edge: {len(antenna_violations)} violation(s) "
            f"({'; '.join(antenna_violations)})"
        )
    # Area-waste visibility (PCB area-compaction plan, Phase 0): utilization /
    # aspect metrics on the promoted board ride the verify line and gate record.
    # Diagnostic only -- never a promote/fab gate input.
    board_metrics: dict[str, float] = {}
    try:
        from kicraft.cli.inspect_parent import board_utilization

        board_metrics = board_utilization(pcb)
        gate["board_metrics"] = board_metrics
        # Warning-level area observation (area-compaction plan, Phase 4):
        # part of the acceptance record when the board ships, never a gate.
        # Thresholds match the leaf-side observation (15% util at >=5 parts,
        # aspect 4).
        _util = float(board_metrics.get("area_utilization", 0.0))
        _aspect = float(board_metrics.get("aspect_ratio", 0.0))
        _nparts = int(board_metrics.get("footprint_count", 0))
        if _nparts >= 5 and 0.0 < _util < 0.15:
            gate.setdefault("warnings", []).append(
                f"board area utilization {_util * 100:.1f}% is below 15% "
                f"({_nparts} parts on "
                f"{board_metrics.get('board_width_mm', 0):.0f}x"
                f"{board_metrics.get('board_height_mm', 0):.0f}mm) -- "
                "wasteful outline, review placement"
            )
        if _aspect > 4.0:
            gate.setdefault("warnings", []).append(
                f"board aspect ratio {_aspect:.2f} exceeds 4:1 -- "
                "elongated outline, review placement"
            )
    except Exception:
        board_metrics = {}
    _util_suffix = (
        f" util={board_metrics.get('area_utilization', 0.0) * 100:.1f}%"
        f" aspect={board_metrics.get('aspect_ratio', 0.0):.2f}"
        f" bbox_util={board_metrics.get('bbox_utilization', 0.0) * 100:.1f}%"
        if board_metrics
        else ""
    )
    print(
        f"[build] 4/5 verify: shorts={gate['shorts']} unconnected={gate['unconnected']} "
        f"courtyard={gate.get('courtyard', 0)} keepout={gate.get('keepout', 0)} "
        f"traces={gate['tracks'].get('traces', '?')} "
        f"components={gate['tracks'].get('footprints', '?')}/{len(expected_refs) or '?'}"
        f"{_util_suffix}"
    )
    verify_summary = {
        "board_path": str(pcb.resolve()),
        "shorts": gate.get("shorts", 0),
        "unconnected": gate.get("unconnected", 0),
        "courtyard": gate.get("courtyard", 0),
        "keepout": gate.get("keepout", 0),
        "reasons": list(gate.get("reasons", []) or []),
        "unconnected_nets": list(gate.get("unconnected_nets", []) or []),
        "footprint_refs": list(gate.get("footprint_refs", []) or []),
        "violations": list(gate.get("violations", []) or []),
        "missing_refs": list(missing_refs or []),
    }
    physical_ok = gate["physical_ok"] and not missing_refs
    gate["physical_ok"] = physical_ok
    gate["fab_acceptable"] = gate["fab_acceptable"] and physical_ok
    gate["ok"] = gate["ok"] and physical_ok
    if engineering_review:
        gate["fab_acceptable"] = False
        gate["engineering_review"] = True
        gate["review_required"] = physical_ok
        gate.setdefault("warnings", []).append(USB_REVIEW_WARNING)
        gate["ok"] = physical_ok
    if config.get("bench_power_contract"):
        gate["bench_power_review_only"] = True
        gate.setdefault("warnings", []).append(
            "Bounded bench power design target; transient and thermal validation not performed.",
        )
    if verify_summary_out is not None:
        verify_summary_out.update(verify_summary)

    gate["board_sha256"] = hashlib.sha256(pcb.read_bytes()).hexdigest()
    if engineering_review:
        atomic_write_text(
            pcb.with_suffix(".engineering-review.receipt.json"),
            json.dumps({
                "mode": "engineering_review",
                "provenance": "calculated_unconfirmed",
                "fabrication_approved": False,
                "physical_ok": physical_ok,
                "run_id": run_id,
                "run_started_at": run_started_at,
                "attempt_generation": _attempt_generation(),
                "board_sha256": gate["board_sha256"],
                "usb_geometry_ok": gate.get("usb_routing", {}).get("geometry_ok", False),
                "shorts": gate["shorts"],
                "unconnected": gate["unconnected"],
                "verification_receipt": pcb.with_suffix(".verification.receipt.json").name,
                "limitation": "Full physical verification is reported separately; no fabrication release.",
            }, indent=2) + "\n",
        )
    verification_path = pcb.with_suffix(".verification.receipt.json")

    def reject_candidate(authority_error=None) -> int:
        if authority_error is not None:
            reason = str(authority_error)
            reasons = gate.setdefault("reasons", [])
            if reason not in reasons:
                reasons.append(reason)
                verify_summary["reasons"].append(reason)
            gate.update(_electrical_refusal(authority_error, rc=7), physical_ok=False)
            verify_summary.update(
                message=reason, failure_kind=authority_error.failure_kind,
            )
            if verify_summary_out is not None:
                verify_summary_out.update(verify_summary)
            _write_build_gate(state_path, gate)
        atomic_write_text(verification_path, json.dumps(gate, indent=2) + "\n")
        print(
            f"[build]     kept failed board {pcb.name} for inspection "
            "(no fab package exported; any earlier package is now stale)",
            file=sys.stderr,
        )
        if missing_refs:
            print(
                f"error: routed board is INCOMPLETE -- "
                f"{len(missing_refs)} expected component(s) missing from the board: "
                f"{', '.join(missing_refs)}",
                file=sys.stderr,
            )
        if not gate.get("fab_acceptable", gate["ok"]):
            print(
                f"error: routed board is NOT fab-ready -- shorts={gate['shorts']}, "
                f"unconnected={gate['unconnected']}, courtyard={gate.get('courtyard', 0)}, "
                f"keepout={gate.get('keepout', 0)}, reasons={gate['reasons']}",
                file=sys.stderr,
            )
        # Best-effort 3D render so the designer can visually inspect the
        # failure (courtyard overlaps, stranded connectors, etc.) directly
        # in the GUI.  Never let a render failure change the exit code.
        inspection_render = None
        try:
            import subprocess as _sp

            render_path = project_dir / f"{stem}_3d.png"
            render_path.unlink(missing_ok=True)
            _sp.run(
                [
                    "kicad-cli",
                    "pcb",
                    "render",
                    "-o",
                    str(render_path),
                    "--quality",
                    "basic",
                    "--background",
                    "opaque",
                    "--rotate",
                    "-30,0,30",
                    "--zoom",
                    "0.9",
                    "-w",
                    "1600",
                    "-h",
                    "1200",
                    str(pcb),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if render_path.exists():
                inspection_render = render_path
                print(f"[build]     3D inspection render saved: {render_path.name}")
        except Exception:
            pass
        _persist_pcb_diagnostics(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            stage="verify",
            summary=verify_summary,
            pcb=pcb,
        )
        if inspection_render is not None:
            artifacts.board_3d_png = inspection_render
            _persist_artifacts(state, state_path, artifacts)
        return 7

    if not physical_ok:
        return reject_candidate(authority_error)
    atomic_write_text(verification_path, json.dumps(gate, indent=2) + "\n")

    # 4a. Non-blocking warnings (a minor, fraction-of-a-mm courtyard clip on an
    #     otherwise electrically-perfect board). The board IS fab-exported and
    #     3D-rendered -- the warning is surfaced for visual review, not a gate.
    build_warnings: list[str] = list(gate.get("warnings", []) or [])
    if build_warnings:
        for w in build_warnings:
            print(f"[build]     WARNING: {w}")
        try:
            _surface_build_warnings(state, state_path, artifacts, build_warnings)
        except Exception as e:  # noqa: BLE001 - bookkeeping must never break the build
            print(f"[build]     (could not surface build warnings: {e})", file=sys.stderr)

    if engineering_review:
        artifacts.status = "review_required"
        artifacts.pcb_errors = []
        artifacts.routed_pcb = pcb
        artifacts.fab_zip = None
        artifacts.step_file = None
        artifacts.board_3d_png = None
        artifacts.step_model_missing_refs = None
        artifacts.review_zip = _archive_review_sources(
            project_dir, stem, artifacts, state=state,
            workspace=state_path.parent.parent if state_path is not None else None,
        )
        _persist_artifacts(state, state_path, artifacts)
        _write_build_gate(state_path, gate)
        print(f"[build] DRAFT READY: {stem} — engineering review only, not for fabrication")
        print(f"  editable sources: {artifacts.review_zip}")
        return REVIEW_REQUIRED_RC

    # R3: The LLM electrical review now runs post-wiring (in web.py _run_design)
    # BEFORE the build starts, not at build tail. This avoids wasting the
    # ~11-min place/route on a design with a corroborated electrical blocker.
    # The review findings are still surfaced by the web layer.

    if not do_fab:
        _write_build_gate(state_path, gate)
        print(f"[build] 5/5 skipped fab export (--no-fab); verified board at {pcb.name}")
        print()
        print(f"{done_label}: {stem}")
        print(f"  routed PCB : {pcb}")
        print(
            f"  DRC        : 0 shorts, 0 unconnected "
            f"({gate['tracks'].get('traces', '?')} traces, "
            f"{gate['tracks'].get('vias', '?')} vias)"
        )
        return 0

    # 5. Export the fab package (Gerbers + drill + CPL + BOM, zipped).
    print("[build] 5/5 export fab package (Gerbers + drill + CPL + BOM + STEP + 3D render) ...")
    from kicraft.design.synthesis.fab_export import export_fab

    bom_parts = [p.model_dump() for p in state.bom.parts]
    try:
        # Verification and warning persistence take time. Re-read both sides
        # of the binding at the export boundary, not just the worker snapshot.
        _read_layout_authority(state_path, state, config_path, do_fab=True)
    except ElectricalAuthorityError as exc:
        return reject_candidate(exc)
    fab = export_fab(str(pcb), str(project_dir), stem, bom_parts=bom_parts,
                     state=state, project_root=state_path.parent.parent)

    artifacts.routed_pcb = pcb
    artifacts.fab_zip = Path(fab["zip"])
    artifacts.review_zip = None
    artifacts.status = "ok"
    artifacts.step_file = Path(fab["step"]) if fab.get("step") else None
    artifacts.board_3d_png = Path(fab["board_3d_png"]) if fab.get("board_3d_png") else None
    step_coverage = fab.get("step_model_coverage") or {}
    artifacts.step_model_missing_refs = (
        step_coverage.get("missing_refs")
        if step_coverage.get("status") == "observed" else None
    )
    _persist_artifacts(state, state_path, artifacts)
    _write_build_gate(state_path, gate)

    print()
    print(f"{done_label}: {stem}")
    print(f"  routed PCB : {pcb}")
    print(
        f"  DRC        : 0 shorts, 0 unconnected "
        f"({gate['tracks'].get('traces', '?')} traces, {gate['tracks'].get('vias', '?')} vias)"
    )
    print(f"  fab package: {fab['zip']}")
    print(f"  contents   : {', '.join(fab['files'])}")
    if fab.get("step"):
        print(f"  STEP model : {fab['step']}")
        if artifacts.step_model_missing_refs is None:
            print("  STEP bodies: reference coverage unmeasured")
        elif artifacts.step_model_missing_refs:
            print("  STEP bodies: missing " + ", ".join(artifacts.step_model_missing_refs))
        else:
            print("  STEP bodies: all expected assembly references present")
    if fab.get("board_3d_png"):
        print(f"  3D render  : {fab['board_3d_png']}")
    return 0


def _preflight_project_router(project_dir: Path) -> dict[str, str]:
    """Preflight the pinned KRT runtime using the project's merged config."""
    from kicraft.autoplacer.config import (
        DEFAULT_CONFIG,
        discover_project_config,
        load_project_config,
    )
    from kicraft.autoplacer.kicad_routing_tools import (
        preflight_kicad_routing_tools, _require_krt_strict_coupled,
    )

    cfg = dict(DEFAULT_CONFIG)
    config_path = discover_project_config(project_dir)
    if config_path is not None:
        cfg.update(load_project_config(config_path))
    runtime = preflight_kicad_routing_tools(cfg)
    if cfg.get("usb_routing_contracts"):
        _require_krt_strict_coupled(
            runtime, float(cfg.get("kicad_routing_tools_timeout_s", 300)),
            bounded_launches=bool(cfg.get("usb_review_allow_bounded_launches", False)),
        )
    return runtime


def _capture_manual_route(state_path, state, project_dir, pcb, callback) -> int:
    from kicraft.layout_history import run_capture

    rc, manifest = run_capture(project_dir, pcb, callback)
    if manifest is not None:
        _persist_layout_history_manifest(state, state_path, project_dir, manifest)
    return rc


def _cmd_manual_route_impl(args: argparse.Namespace) -> int:
    """Route + promote a saved manual layout, end to end.

    Expects a workspace that already carries a synthesized project
    (generated/<STEM> with the seed PCB and routed leaf artifacts) and
    a ``.experiments/manual/manual_layout.json`` written by the layout
    editor. Runs compose --manual-layout --route under a host-wide
    build slot, then the same promote/verify/fab tail as `build`.
    """
    from kicraft.server.electrical_session import ElectricalAuthorityError

    from .models import ArtifactPaths

    state_path = Path(args.state)
    out_dir = Path(args.out_dir)
    try:
        state = _load_state(state_path)
    except (OSError, ValueError) as e:
        # The worker passes the synthesized project directory directly. Its
        # binding still applies when the state cannot supply a stem or plan.
        try:
            _read_layout_authority(
                state_path, None, out_dir / f"{out_dir.name}_autoplacer.json", do_fab=False,
            )
        except ElectricalAuthorityError as exc:
            return _refuse_electrical_input(state_path, exc)
        detail = (
            f"schema validation failed:\n{e}" if isinstance(e, ValidationError)
            else f"could not read {state_path}: {e}"
        )
        print(detail, file=sys.stderr)
        return 2

    stem = state.project_stem
    project_dir = out_dir / stem if stem and out_dir.name != stem else out_dir
    config_path = project_dir / f"{stem or project_dir.name}_autoplacer.json"
    try:
        config = _read_layout_authority(state_path, state, config_path, do_fab=False)
    except ElectricalAuthorityError as exc:
        return _refuse_electrical_input(state_path, exc)

    if not stem or state.bom is None:
        print("error: manual-route needs a staged project with a BOM.", file=sys.stderr)
        return 3
    pcb = project_dir / f"{stem}.kicad_pcb"
    manual_layout = project_dir / ".experiments" / "manual" / "manual_layout.json"
    if not manual_layout.is_file():
        print(
            f"error: no saved manual layout at {manual_layout}; save a layout in the editor first.",
            file=sys.stderr,
        )
        return 3
    if not pcb.is_file():
        print(f"error: no synthesized board at {pcb}; run a build first.", file=sys.stderr)
        return 3

    # Persisted artifact paths come from the ORIGINAL build's workspace;
    # in a rehydrated workspace they're stale, so rebuild from disk.
    artifacts = state.artifacts
    if artifacts is None or Path(artifacts.project_dir) != project_dir:
        artifacts = ArtifactPaths(
            project_dir=project_dir,
            project_stem=stem,
            root_sch=project_dir / f"{stem}.kicad_sch",
            leaf_schs=sorted(p for p in project_dir.glob("*.kicad_sch") if p.stem != stem),
            kicad_pro=project_dir / f"{stem}.kicad_pro",
            autoplacer_json=project_dir / f"{stem}_autoplacer.json",
        )

    try:
        _canonical_usb_for_config(state, config)
        _require_bench_power_authority(state, config)
        config = _configure_usb_geometry_mode(
            project_dir, stem, config, engineering_review=False,
        )
        _preflight_project_router(project_dir)
        if config.get("usb_geometry_mode") == "engineering_review":
            print(f"[build] WARNING: {USB_REVIEW_WARNING}")
            artifacts.build_warnings = [USB_REVIEW_WARNING]
            _persist_artifacts(state, state_path, artifacts)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 6

    return _capture_manual_route(
        state_path, state, project_dir, pcb,
        lambda: _route_manual_layout(state_path, state, artifacts, stem, project_dir, pcb, manual_layout),
    )


def _route_manual_layout(state_path, state, artifacts, stem, project_dir, pcb, manual_layout) -> int:
    import subprocess

    from kicraft.build_slots import build_slot

    # Compose and promotion share this run identity even when capture is off.
    artifact_paths.ensure_run_context()
    with build_slot(echo=lambda line: print(line, flush=True)):
        print("[build] 2/5 autoroute the saved manual layout (KRT) -- may take minutes ...")
        cmd = [
            sys.executable,
            "-m",
            "kicraft.cli.compose_subcircuits",
            "--project",
            str(project_dir),
            "--parent",
            "/",
            "--pcb",
            str(pcb),
            "--manual-layout",
            str(manual_layout),
            "--output",
            str(project_dir / ".experiments" / "manual" / "manual_routed.json"),
            "--route",
        ]
        from kicraft.layout_history import HistoryDescriptor
        descriptor = HistoryDescriptor.from_env()
        rc = subprocess.run(
            cmd, cwd=str(project_dir),
            **({"env": descriptor.child_env()} if descriptor else {}),
        ).returncode
        if rc != 0:
            print(f"error: manual compose/route exited {rc}", file=sys.stderr)
            _write_manual_route_result(project_dir, rc=6, stage="route")
            return 6
        verify_summary: dict = {}
        rc = _promote_verify_fab(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            pcb,
            done_label="MANUAL ROUTE COMPLETE",
            verify_summary_out=verify_summary,
        )
        _write_manual_route_result(
            project_dir,
            rc=rc,
            stage="review_required" if rc == REVIEW_REQUIRED_RC else "ok" if rc == 0 else "verify",
            verify=verify_summary or None,
        )
        return rc


def _write_manual_route_result(
    project_dir: Path, *, rc: int, stage: str, verify: dict | None = None
) -> None:
    """Persist the manual-route outcome where the layout editor reads it
    (.experiments/manual/last_route_result.json), so a failed attempt
    reopens the editor WITH its diagnosis instead of dead-ending in the
    generic failed-build view. Best-effort: never breaks the build tail.
    """
    from datetime import datetime, timezone

    payload = {
        "rc": int(rc),
        # 'route' = KiCad Routing Tools/compose failed; 'verify' = routed but the
        # fab gate rejected it; 'ok' = fab-ready.
        "stage": stage,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "verify": verify,
    }
    out = project_dir / ".experiments" / "manual" / "last_route_result.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"warning: could not persist manual-route result: {exc}", file=sys.stderr)


def _cmd_build(args: argparse.Namespace) -> int:
    """Run the build, teeing all stdout/stderr to ``<state_dir>/build.log``
    (line-buffered) so a watchdog SIGKILL still leaves the partial place/route
    log on disk — the missing evidence on every rc=-9 self-eval run. Skipped
    when the caller already captures the log (the web build worker sets
    KICRAFT_BUILD_LOG=external, since it writes the same file itself)."""
    # Same determinism pin as `replay`: without it every build rolls a fresh
    # per-process hash salt, and boards whose outline margins sit near a DRC
    # boundary flip pass/fail per run (self-eval 2026-07-17 T5 — batch
    # failures were unreproducible under pinned replay for exactly this
    # reason). Pinning here covers the web worker and self-eval too.
    _pin_deterministic_placement_env()
    with _tee_build_log(Path(args.state).parent / "build.log"):
        return _cmd_build_impl(args)


def _build_meta(args: argparse.Namespace) -> dict:
    """Code-version stamp for this build. Runs used to record no code version,
    so cross-run scans could not tell stale evidence (a mode fixed since the
    run) from a live gap; triage/scan read this back."""
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    sha = branch = None
    try:
        sha = (
            subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or None
        )
        branch = (
            subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "git_sha": sha,
        "git_branch": branch,
        "quality": getattr(args, "quality", None),
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _record_build_meta(args: argparse.Namespace, state_path: Path) -> None:
    meta = _build_meta(args)
    print(
        f"[build] code={(meta.get('git_sha') or '?')[:12]} "
        f"branch={meta.get('git_branch') or '?'} quality={meta.get('quality')}"
    )
    try:
        (state_path.parent / "build_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    except OSError:
        pass  # stamp is diagnostics-only; never fail a build over it


def _cmd_build_impl(args: argparse.Namespace) -> int:
    from kicraft.server.electrical_session import ElectricalAuthorityError

    state_path = Path(args.state)
    out_dir = Path(args.out_dir)
    try:
        state = _load_state(state_path, require_current_recipe_bom=True)
    except ElectricalAuthorityError as e:
        return _refuse_electrical_input(state_path, e)
    except LegacyRecipeStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except ValidationError as e:
        print(f"schema validation failed:\n{e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as e:
        print(f"could not read {state_path}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"electrical plan rejected: {e}", file=sys.stderr)
        return 3

    _record_build_meta(args, state_path)

    if not stage_done("wiring", state.model_dump()):
        print(
            "error: build needs a fully-staged state with completed wiring. "
            "Run the KiCraft stages first.",
            file=sys.stderr,
        )
        return 3
    if state.project_stem and out_dir.name != state.project_stem:
        out_dir = out_dir / state.project_stem

    # 1. Synthesize: schematic + seed PCB + ERC gate.
    print("[build] 1/5 synthesize (schematic + seed PCB + ERC) ...")
    try:
        artifacts, results = _run_synth_with_freshness(state, state_path, out_dir, smoke=False)
    except SynthesisInputError as e:
        print(f"synthesis input error: {e}", file=sys.stderr)
        return 4
    except SynthesisValidationError as e:
        print(
            (
                "synthesis checks failed (schematics were written and are viewable "
                "in the Synthesize tab):"
                if e.artifacts is not None
                else "synthesis checks failed before emitting schematics:"
            ),
            file=sys.stderr,
        )
        for r in e.results or []:
            if not r.ok:
                print(f"  [{r.name}] {r.message}", file=sys.stderr)
                for o in (r.offenders or [])[:20]:
                    print(f"      - {o}", file=sys.stderr)
        return 5
    _persist_artifacts(state, state_path, artifacts)
    _write_synthesis_check(state_path, state.project_stem, results, ok=True)

    stem = state.project_stem
    project_dir = Path(artifacts.project_dir)
    root_sch = Path(artifacts.root_sch)
    pcb = project_dir / f"{stem}.kicad_pcb"
    print(f"[build]     synthesized {project_dir} (ERC clean)")

    # Fail fast on a degenerate (0-leaf) hierarchy with an actionable message, before
    # the minutes-long layout run reaches the misleading "board not routable as placed".
    degenerate = _degenerate_hierarchy_error(root_sch)
    if degenerate:
        print(f"error: {degenerate}", file=sys.stderr)
        _persist_pcb_diagnostics(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            stage="place_route",
            summary={"reasons": ["empty_board"], "evidence": {"layout": degenerate}},
        )
        return 6

    try:
        _preflight_project_router(project_dir)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        _persist_pcb_diagnostics(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            stage="place_route",
            summary={"reasons": ["drc_unavailable"], "evidence": {"toolchain": str(exc)}},
        )
        return 6

    # 2..5 saturate the host with parallel leaf solvers and router subprocesses,
    # so they run under a host-wide build slot.
    # callers (build worker, web log tail) key their timeouts and UI off.
    from kicraft.build_slots import build_slot

    with build_slot(echo=lambda line: print(line, flush=True)):
        return _layout_route_fab(
            args, state, state_path, artifacts, results, stem, project_dir, root_sch, pcb
        )


def _layout_route_fab(args, state, state_path, artifacts, results, stem: str,
                      project_dir: Path, root_sch: Path, pcb: Path) -> int:
    from kicraft.layout_history import run_capture
    rc, manifest = run_capture(
        project_dir, pcb,
        lambda: _layout_route_fab_impl(
            args, state, state_path, artifacts, results, stem, project_dir, root_sch, pcb,
        ),
    )
    if state is not None and artifacts is not None:
        if state.artifacts is not artifacts or state_path is None:
            artifacts.layout_history_manifest = manifest
            _persist_artifacts(state, state_path, artifacts)
        else:
            _persist_layout_history_manifest(state, state_path, project_dir, manifest)
    return rc


def _layout_route_fab_impl(
    args,
    state,
    state_path,
    artifacts,
    results,
    stem: str,
    project_dir: Path,
    root_sch: Path,
    pcb: Path,
) -> int:
    """The heavy tail of `build` (place+route, verify gate, fab export, archive),
    split out so _cmd_build can hold a host-wide build slot across exactly this.

    Also the seam `replay` reuses to re-run place+route on a fixed workspace.
    The replay-only knobs are read off ``args`` with build-preserving defaults:
    ``seed`` (placement RNG, default None = engine's own/random), ``route``
    (default True), and ``no_fab`` (default False) -- `_cmd_build`'s namespace
    carries none of them, so build is byte-for-byte unchanged."""
    seed = getattr(args, "seed", None)
    route = getattr(args, "route", True)
    engineering_review = bool(getattr(args, "engineering_review", False))
    do_fab = not getattr(args, "no_fab", False) and not engineering_review
    done_label = getattr(args, "done_label", "BUILD COMPLETE")
    # Reject stale recipe-owned thermal metadata before spending a routing round.
    # Project-only replay remains a non-fab diagnostic when state is unavailable.
    try:
        config_path = project_dir / f"{stem}_autoplacer.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        bench_review = _require_bench_power_authority(state, config)
        if (engineering_review or bench_review) and not route:
            raise ValueError("--engineering-review requires routing, not --no-route")
        usb_contracts = _canonical_usb_for_config(state, config)
        config = _configure_usb_geometry_mode(
            project_dir, stem, config, engineering_review=engineering_review,
            allow_bounded_launches=bool(getattr(args, "usb_bounded_launches", False)),
            require_fabrication_approval=bool(getattr(args, "require_fabrication_approval", False)),
        ) if route else config
        engineering_review = config.get("usb_geometry_mode") == "engineering_review"
        do_fab = do_fab and not engineering_review
        silk_errors = _refresh_required_silk(state, project_dir)
        if silk_errors:
            raise ValueError("; ".join(silk_errors))
        if state is not None and state.architecture is not None and state.bom is not None:
            from .synthesis.autoplacer import canonical_silk_label_reservations
            reservations = canonical_silk_label_reservations(
                state.architecture, state.bom, intent=state.intent, project_root=project_dir,
            )
            if config.get("silk_label_reservations", {}) != reservations:
                raise ValueError("required silk reservations are stale; regenerate synthesis")
        thermal = _canonical_thermal_for_config(state, config, do_fab=do_fab)
        if thermal:
            from kicraft.autoplacer.fab_profile import requires_two_ounce, require_two_ounce_project_rules
            from kicraft.pcb_layers import has_two_ounce_outer_stackup
            config["thermal_requirements"] = thermal
            if requires_two_ounce(config) and not has_two_ounce_outer_stackup(pcb):
                raise ValueError("required 2 oz outer copper stackup is absent before layout")
            require_two_ounce_project_rules(pcb.with_suffix(".kicad_pro"), config)
        if route and usb_contracts:
            from kicraft.autoplacer.config import DEFAULT_CONFIG
            routing_config = {**DEFAULT_CONFIG, **config}
            from kicraft.autoplacer.kicad_routing_tools import (
                preflight_kicad_routing_tools, _require_krt_strict_coupled,
            )
            _require_krt_strict_coupled(
                preflight_kicad_routing_tools(routing_config),
                float(config.get("kicad_routing_tools_timeout_s", 300)),
                bounded_launches=bool(config.get("usb_review_allow_bounded_launches", False)),
            )
            if engineering_review:
                from kicraft.autoplacer.kicad_routing_tools import calculate_usb_review_geometry
                profiles = []
                for contract in usb_contracts:
                    nets = [segment[key] for segment in contract["segments"]
                            for key in ("positive_net", "negative_net")]
                    profiles.append({
                        "contract_id": contract["id"],
                        "geometry": calculate_usb_review_geometry(
                            pcb, routing_config, contract, nets,
                        ),
                    })
                atomic_write_text(
                    pcb.with_suffix(".engineering-review-input.receipt.json"),
                    json.dumps({
                        "mode": "engineering_review",
                        "fabrication_approved": False,
                        "input_board_sha256": hashlib.sha256(pcb.read_bytes()).hexdigest(),
                        "profiles": profiles,
                    }, indent=2) + "\n",
                )
                print(f"[build] WARNING: {USB_REVIEW_WARNING}")
                artifacts.build_warnings = [USB_REVIEW_WARNING]
                _persist_artifacts(state, state_path, artifacts)
            else:
                from kicraft.autoplacer.kicad_routing_tools import require_usb_fabrication_approval
                require_usb_fabrication_approval(config)
    except Exception as exc:
        print(f"error: pre-layout physical contract verification failed: {exc}", file=sys.stderr)
        _persist_pcb_diagnostics(
            state, state_path, artifacts, stem, project_dir,
            stage="place_route",
            summary={"reasons": ["physical_contract"], "evidence": {"pre_layout": str(exc)}},
        )
        return 7


    # Establish this run's identity BEFORE the layout subprocess spawns, so the
    # compose subprocess inherits KICRAFT_RUN_ID (stamped into metadata.json) and
    # the promote freshness gate below can tell this run's board from a stale one.
    run_id, run_started_at = artifact_paths.ensure_run_context()

    # 2. Optimize placement (+ route) via the layout engine.
    action = "place + route" if route else "place (no route)"
    seed_label = seed if seed is not None else "auto"
    print(
        f"[build] 2/5 {action} (quality={args.quality}, seed={seed_label}) -- may take minutes ..."
    )
    from kicraft.layout_history import HistoryDescriptor
    rc = _run_layout(args.quality, root_sch, pcb, seed=seed, route=route,
                     history=HistoryDescriptor.from_env())

    # Pre-render the manual-layout canvas PNG for every solved leaf while
    # we're in the worker process (blocking on kicad-cli is free here), so
    # the web editor opens against a warm cache instead of rasterizing in
    # the UI event loop. Best-effort on success AND failure: the rc6
    # rescue path (parent failed, leaves routed) is exactly where the
    # editor gets offered.
    try:
        from kicraft.layout_editor import prerender_leaf_canvases

        n_prerendered = prerender_leaf_canvases(project_dir / ".experiments")
        if n_prerendered:
            print(f"[build]     pre-rendered {n_prerendered} leaf canvas preview(s)")
    except Exception as e:  # noqa: BLE001 - never fail the build over previews
        print(f"warning: leaf canvas pre-render failed: {e}", file=sys.stderr)

    if rc != 0:
        if rc == 6 and route:
            # Autoexperiment reports that no successful parent was selected.
            # A failed router can still leave a fresh board at the canonical
            # routed path; expose only a partial preview, never verify/export it.
            return _promote_verify_fab(
                state, state_path, artifacts, stem, project_dir, pcb,
                done_label=done_label, do_fab=do_fab, allow_routed=False,
            )
        failure_summary = _latest_layout_failure_summary(project_dir, state_path)
        failure_summary.setdefault("evidence", {})["layout_exit_code"] = f"rc={rc}"
        _persist_pcb_diagnostics(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            stage="place_route",
            summary=failure_summary,
            pcb=pcb if pcb.is_file() else None,
        )
        print(f"error: layout/route engine exited {rc}", file=sys.stderr)
        return 6

    if not route:
        # Placement-only: promote the placed (pre-routing) parent so the
        # positions are inspectable, but skip the routed-board verify/fab tail.
        placed = _find_placed_parent(project_dir)
        if placed is None:
            print(
                "error: the layout engine produced no placed parent board (parent compose failed).",
                file=sys.stderr,
            )
            summary = _latest_layout_failure_summary(project_dir, state_path)
            summary.setdefault("evidence", {})["placement_only"] = "no placed parent board"
            _persist_pcb_diagnostics(
                state,
                state_path,
                artifacts,
                stem,
                project_dir,
                stage="place_route",
                summary=summary,
            )
            return 6
        # Freshness gate: the placed board is freshly re-stamped on every run, so
        # if it isn't from THIS run the stamp failed -- error loudly instead of
        # promoting a previous run's placement (the --no-route stale-board bug).
        if not artifact_paths.produced_by_this_run(
            placed, run_id=run_id, run_started_at=run_started_at
        ):
            print(_stale_board_msg("placed", placed, run_id), file=sys.stderr)
            summary = _latest_layout_failure_summary(project_dir, state_path)
            summary.setdefault("evidence", {})["placement_only"] = "placed board was stale"
            _persist_pcb_diagnostics(
                state,
                state_path,
                artifacts,
                stem,
                project_dir,
                stage="place_route",
                summary=summary,
                pcb=pcb if pcb.is_file() else None,
            )
            return 6
        shutil.copy(placed, pcb)  # copy (not copy2) -> honest promote-time mtime
        artifact_paths.write_promote_provenance(
            pcb,
            run_id=run_id,
            run_started_at=run_started_at,
            source_board=placed,
            source_kind="placed",
            fresh=True,
            advisories=_shipped_advisory_codes(state),
        )
        print(f"[build] 3/5 promoted placed parent -> {pcb.name} (placement only; no verify/fab)")
        print()
        print(f"{done_label}: {stem}")
        print(f"  placed PCB : {pcb}")
    else:
        rc = _promote_verify_fab(
            state,
            state_path,
            artifacts,
            stem,
            project_dir,
            pcb,
            done_label=done_label,
            do_fab=do_fab,
        )
        if rc != 0:
            return rc

    if not getattr(args, "no_archive", True):
        archive_root = (
            Path(args.archive_root).expanduser().resolve()
            if getattr(args, "archive_root", None)
            else _default_archive_root().resolve()
        )
        try:
            dest = _archive_session(
                state_path.resolve(),
                state,
                archive_root,
                synth_dir=project_dir,
                synth_results=results,
            )
            print(f"  archived   : {dest}")
        except OSError as e:
            print(f"warning: archive failed: {e}", file=sys.stderr)
    return 0


def _pin_deterministic_placement_env() -> None:
    """Pin the process env so the placement subprocesses `replay` spawns are
    reproducible. ``PYTHONHASHSEED`` is the dominant lever: the placement solver
    iterates ``set``/``dict`` of string refs and dedups force-states by ``hash``,
    all salted per-process by the hash seed -- left unpinned, two runs of the same
    seeded workspace diverge at mm scale (empirically verified). The thread caps
    remove residual floating-point reduction jitter from multi-threaded numpy in
    the force solver. ``setdefault`` so an explicitly-set value (e.g. to probe
    salt-robustness) is honored. The placement runs in child processes that read
    these at startup, so setting them on the parent here is sufficient; routing
    (KiCad Routing Tools) remains best-effort-stable regardless."""
    os.environ.setdefault("PYTHONHASHSEED", "0")
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


class _ReplayInputError(Exception):
    """A workspace cannot be replayed (missing/ambiguous synthesized artifacts)."""


def _discover_stem(project_dir: Path) -> str | None:
    """The project stem of a synthesized workspace = the single basename that
    owns the full root artifact set (``<stem>.kicad_pro`` + ``.kicad_pcb`` +
    ``.kicad_sch``). Returns None when zero or more than one candidate matches."""
    candidates = [
        p.stem
        for p in sorted(project_dir.glob("*.kicad_pro"))
        if (project_dir / f"{p.stem}.kicad_pcb").exists()
        and (project_dir / f"{p.stem}.kicad_sch").exists()
    ]
    return candidates[0] if len(candidates) == 1 else None


def _find_replay_state(project_dir: Path, stem: str) -> tuple[Path | None, ConversationState | None]:
    """Find the matching workspace state, ignoring unrelated ancestor projects."""
    base = project_dir
    for _ in range(6):
        cand = base / ".kicraft" / "state.json"
        if cand.is_file():
            try:
                payload = json.loads(cand.read_bytes())
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, dict) and payload.get("project_stem") == stem:
                try:
                    return cand, ConversationState.model_validate(payload)
                except ValidationError as exc:
                    raise _ReplayInputError(f"schema validation failed:\n{exc}") from exc
        if base.parent == base:
            break
        base = base.parent
    return None, None


def _resolve_synthesized_workspace(args: argparse.Namespace):
    """Resolve an already-synthesized workspace for `replay` and validate that the
    artifacts place+route consume exist. Supports both input modes and returns
    ``(state, state_path, artifacts, stem, project_dir, root_sch, pcb)``.

    Raises ``_ReplayInputError`` (caller maps to rc 3) on a missing/ambiguous
    workspace -- never calls synthesis."""
    from .models import ArtifactPaths

    project = getattr(args, "project", None)
    if project:
        project_dir = Path(project).expanduser().resolve()
        if not project_dir.is_dir():
            raise _ReplayInputError(f"--project {project_dir} is not a directory")
        stem = _discover_stem(project_dir)
        if stem is None:
            raise _ReplayInputError(
                f"could not identify a single synthesized project in {project_dir} "
                "(need exactly one <stem>.kicad_pro with sibling .kicad_pcb + "
                ".kicad_sch). Use the `replay STATE.json OUT_DIR` form instead."
            )
        state_path, state = _find_replay_state(project_dir, stem)
    else:
        if not getattr(args, "state", None) or not getattr(args, "out_dir", None):
            raise _ReplayInputError(
                "provide either `--project DIR` or positional `STATE.json OUT_DIR`"
            )
        state_path = Path(args.state)
        try:
            state = _load_state(state_path)
        except ValidationError as e:
            raise _ReplayInputError(f"schema validation failed:\n{e}") from e
        except (OSError, ValueError) as e:
            raise _ReplayInputError(f"could not read {state_path}: {e}") from e
        out_dir = Path(args.out_dir)
        if state.project_stem and out_dir.name != state.project_stem:
            out_dir = out_dir / state.project_stem
        project_dir = out_dir.resolve()
        stem = state.project_stem
        if not stem:
            raise _ReplayInputError("state has no project_stem; cannot locate artifacts")

    root_sch = project_dir / f"{stem}.kicad_sch"
    pcb = project_dir / f"{stem}.kicad_pcb"
    kicad_pro = project_dir / f"{stem}.kicad_pro"
    autoplacer_json = project_dir / f"{stem}_autoplacer.json"

    from kicraft.server.electrical_session import ElectricalAuthorityError

    try:
        _read_layout_authority(state_path, state, autoplacer_json, do_fab=False)
    except ElectricalAuthorityError as exc:
        _write_electrical_input_refusal(state_path, exc)
        raise _ReplayInputError(str(exc)) from exc

    # A missing sidecar is only a warning for genuinely unbound legacy projects.
    missing = [p for p in (root_sch, pcb, kicad_pro) if not p.is_file()]
    if missing:
        raise _ReplayInputError(
            "missing required synthesized artifact(s):\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\n(run synthesis / `kicraft build` first to produce them)"
        )
    if not autoplacer_json.is_file():
        print(
            f"warning: {autoplacer_json.name} absent (UI seed file; not needed "
            "for placement) -- continuing",
            file=sys.stderr,
        )

    if state is None:
        state = ConversationState(project_stem=stem)

    # Persisted ArtifactPaths from the original build are stale in a rehydrated or
    # copied workspace, so rebuild them from disk when they don't match.
    artifacts = state.artifacts
    if artifacts is None or Path(artifacts.project_dir).resolve() != project_dir:
        artifacts = ArtifactPaths(
            project_dir=project_dir,
            project_stem=stem,
            root_sch=root_sch,
            leaf_schs=sorted(p for p in project_dir.glob("*.kicad_sch") if p.stem != stem),
            kicad_pro=kicad_pro,
            autoplacer_json=autoplacer_json,
        )
    return state, state_path, artifacts, stem, project_dir, root_sch, pcb


def _restore_pre_promote_seed(project_dir: Path, pcb: Path) -> None:
    """Undo an rc6 promote before replaying the workspace.

    When promote provenance says ``<stem>.kicad_pcb`` is a promoted PARTIAL
    board (the rc6 inspection preview), the full-component seed it replaced is
    what leaf extraction must re-solve from -- replaying the partial dies with
    the misleading "Leaf subcircuit ... has no matching components in the full
    board state" (KC-9G4YPT GAP 2). Restore the snapshot written by
    ``_promote_verify_fab`` and drop the now-inaccurate provenance record; a
    missing snapshot (runs predating snapshotting) raises ``_ReplayInputError``
    with the honest remedy instead.
    """
    prov = artifact_paths.read_provenance(pcb)
    if not prov or prov.get("source_kind") != "partial":
        return
    snap = artifact_paths.pre_promote_seed_path(project_dir)
    if snap.is_file():
        shutil.copy(snap, pcb)
        artifact_paths.provenance_path(pcb).unlink(missing_ok=True)
        print(
            f"[replay] {pcb.name} was an rc6 partial-board promote; restored "
            f"the pre-promote seed snapshot so leaf extraction sees the full "
            f"component set"
        )
        return
    raise _ReplayInputError(
        f"{pcb.name} is a promoted PARTIAL board (rc6 promote, run "
        f"{prov.get('run_id')}) and no pre-promote seed snapshot exists -- "
        "this run predates seed snapshotting. Re-build it from "
        ".kicraft/state.json (`cli_app build`) instead of replaying the "
        "workspace."
    )


def _cmd_replay(args: argparse.Namespace) -> int:
    """Re-run ONLY place + route on an already-synthesized workspace -- `build`
    minus its synthesize step. No LLM / synthesis stage runs, so a placement code
    change can be tested against a FIXED input and produce a reproducible board.

    Two input modes:
      replay STATE.json OUT_DIR  -- resolve artifacts via state.artifacts
      replay --project DIR       -- discover artifacts on disk (no state.json
                                    needed; preferred for iteration/testing)
    """
    from kicraft.build_slots import build_slot

    # Pin the placement RNG/threading env BEFORE spawning any layout subprocess,
    # so the determinism guarantee holds (see helper).
    _pin_deterministic_placement_env()

    try:
        (state, state_path, artifacts, stem, project_dir, root_sch, pcb) = (
            _resolve_synthesized_workspace(args)
        )
        _restore_pre_promote_seed(project_dir, pcb)
    except _ReplayInputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3

    if state_path is not None:
        _record_build_meta(args, state_path)

    # Fail fast on a degenerate (0-leaf) hierarchy, as `build` does.
    degenerate = _degenerate_hierarchy_error(root_sch)
    if degenerate:
        print(f"error: {degenerate}", file=sys.stderr)
        return 6

    # A state.json-less project-mode replay can't build a BOM-backed fab package
    # or a session archive; downgrade loudly instead of crashing deep in the tail.
    if state_path is None:
        if not getattr(args, "no_fab", False):
            print(
                "note: no state.json near --project; skipping fab export (needs "
                "the BOM). Use `replay STATE.json OUT_DIR` to export a package.",
                file=sys.stderr,
            )
            args.no_fab = True
        args.no_archive = True

    # Determinism guard: synthesis must NOT run, so the root schematic the placer
    # reads must be byte-identical before and after the replay.
    sch_before = root_sch.read_bytes()

    if args.route:
        try:
            _preflight_project_router(project_dir)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 6

    args.done_label = "REPLAY COMPLETE"
    print(
        f"[replay] re-running place{'+route' if args.route else ''} on "
        f"{project_dir} (quality={args.quality}, seed={args.seed}) "
        "-- no synthesis"
    )
    with build_slot(echo=lambda line: print(line, flush=True)):
        rc = _layout_route_fab(
            args, state, state_path, artifacts, [], stem, project_dir, root_sch, pcb
        )

    if root_sch.read_bytes() != sch_before:
        print(
            "error: replay mutated the root schematic -- synthesis must not run "
            "during replay (determinism violated).",
            file=sys.stderr,
        )
        return 8
    return rc


def _cmd_artifacts(args: argparse.Namespace) -> int:
    """Report WHERE the current board artifacts are and WHETHER they are fresh --
    the one query an agent runs instead of globbing ``.experiments`` by hand and
    guessing which file is current. Resolves through ``artifact_paths`` (the same
    resolver the build promote uses) and reads the ``<stem>.provenance.json``
    written at the last promote. See docs/ARTIFACTS.md."""
    project_dir = Path(args.project).expanduser().resolve()
    if not project_dir.is_dir():
        print(f"error: no such project dir: {project_dir}", file=sys.stderr)
        return 2

    def _iso(ts) -> str | None:
        try:
            return _dt.datetime.fromtimestamp(float(ts)).isoformat(timespec="seconds")
        except (OSError, TypeError, ValueError):
            return None

    # The promoted top-level board (<stem>.kicad_pcb) + its promote provenance.
    promoted = sorted(p for p in project_dir.glob("*.kicad_pcb") if p.is_file())
    prov = artifact_paths.read_provenance(promoted[0]) if promoted else None
    promoted_run_id = (prov or {}).get("run_id")

    kinds = ["routed", "placed", "leaf"] if args.kind == "all" else [args.kind]
    entries: dict[str, dict | None] = {}
    for kind in kinds:
        board = (
            artifact_paths.resolve_best_leaf_board(project_dir)
            if kind == "leaf"
            else artifact_paths.resolve_parent_board(project_dir, kind=kind)
        )
        if board is None:
            entries[kind] = None
            continue
        rid = artifact_paths.board_run_id(board)
        entries[kind] = {
            "path": str(board),
            "run_id": rid,
            "mtime": _iso(board.stat().st_mtime) if board.exists() else None,
            "md5": artifact_paths.file_md5(board),
            # drift signal: does this artifact's run match what was last promoted?
            "matches_promoted_run": (rid == promoted_run_id) if (rid and promoted_run_id) else None,
        }

    if args.json:
        print(
            json.dumps(
                {
                    "project": str(project_dir),
                    "promoted": str(promoted[0]) if promoted else None,
                    "promoted_provenance": prov,
                    "artifacts": entries,
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
        return 0

    print(f"project : {project_dir}")
    if promoted:
        print(f"promoted: {promoted[0].name}")
        if prov:
            print(
                f"  provenance: run_id={prov.get('run_id')} "
                f"source_kind={prov.get('source_kind')} fresh={prov.get('fresh')} "
                f"promoted_at={_iso(prov.get('promoted_at'))}"
            )
        else:
            print("  provenance: (none -- promoted by a pre-provenance build, or not yet promoted)")
    else:
        print("promoted: (no top-level <stem>.kicad_pcb yet)")
    print("artifacts (resolved via kicraft/cli/artifact_paths.py):")
    for kind in kinds:
        e = entries[kind]
        if e is None:
            print(f"  {kind:7}: (none)")
            continue
        drift = "  [!] run_id differs from promoted board" if e["matches_promoted_run"] is False else ""
        print(f"  {kind:7}: {e['path']}")
        print(
            f"           run_id={e['run_id'] or '(unrecorded)'}  "
            f"mtime={e['mtime']}  md5={e['md5']}{drift}"
        )
    return 0


def _hoist_positionals(parser: argparse.ArgumentParser, argv: list[str]) -> list[str]:
    """Move a subcommand's positional args ahead of its options.

    Python 3.12's argparse will not bind an *optional* positional (``nargs="?"``)
    that appears AFTER an option: ``stage-commit intent --slot-file x state.json``
    fails with "unrecognized arguments: state.json" even though the same tokens
    in positionals-first order parse fine. Several subcommands here take such a
    positional (``state``/``out_dir`` on stage-commit/stage-prep/replay/archive),
    so users -- and any caller that lists options first -- would hit this.

    Rewrite the chosen subcommand's tokens to ``[name, *positionals, *options]``
    before argparse sees them. argparse resolves options by name, not position,
    so hoisting positionals is parse-equivalent for these subparsers. The pass is
    deliberately conservative: on ANYTHING it can't classify with certainty (an
    unknown/abbreviated option, an option with variable nargs, a ``--`` end-of-
    options marker, a positional that looks like an option) it returns ``argv``
    unchanged, so it can only fix the broken ordering, never break a working one.
    """
    if not argv:
        return argv
    subs = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    if subs is None or argv[0] not in subs.choices:
        return argv  # not a subcommand we own (e.g. -h, or bare prog)
    sub = subs.choices[argv[0]]
    # option string -> values it consumes after itself (0 = flag, 1 = single
    # value, None = variable/uncertain -> we will bail if it appears).
    consumes: dict[str, int | None] = {}
    for act in sub._actions:
        n: int | None = 0 if act.nargs == 0 else (1 if act.nargs in (None, 1) else None)
        for opt in act.option_strings:
            consumes[opt] = n
    positionals: list[str] = []
    options: list[str] = []
    rest = list(argv[1:])
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            return argv  # end-of-options marker: leave ordering to argparse
        if len(tok) > 1 and tok[0] == "-":
            if tok.startswith("--") and "=" in tok:  # --opt=value is self-contained
                options.append(tok)
                i += 1
                continue
            n = consumes.get(tok)
            if n is None:  # unknown/abbreviated option or variable nargs -> bail
                return argv
            options.append(tok)
            i += 1
            for _ in range(n):  # pull the option's value(s) along with it
                if i < len(rest):
                    options.append(rest[i])
                    i += 1
        else:
            positionals.append(tok)
            i += 1
    return [argv[0], *positionals, *options]


class _TeeStream:
    """Mirror every write to a second (log) file, flushing per write.

    Wraps the real stdout/stderr so build progress reaches the caller's pipe
    unchanged AND lands in the on-disk build.log line-by-line. A failing log
    write (disk full, closed fd) never breaks the primary stream.
    """

    def __init__(self, primary, logf) -> None:
        self._primary = primary
        self._logf = logf

    def write(self, s: str) -> int:
        n = self._primary.write(s)
        try:
            self._logf.write(s)
            self._logf.flush()
        except (OSError, ValueError):
            pass
        return n

    def flush(self) -> None:
        self._primary.flush()
        try:
            self._logf.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self._primary, name)


@contextlib.contextmanager
def _tee_build_log(log_path: Path):
    """Tee stdout+stderr into ``log_path`` (line-buffered) for the duration.

    The build's whole place/route pipeline runs in THIS process (autoexperiment
    is called in-process; the leaf/compose subprocesses' output is captured and
    re-printed here), so a stdout tee captures every ``[build]``/``[solve]``/
    ``[abort]`` line. Flushed per line so a watchdog SIGKILL at the timeout wall
    still leaves the partial log on disk (the empty-``build.log`` rc=-9 runs of
    the self-eval batches). No-op when ``KICRAFT_BUILD_LOG=external`` — the web
    build worker captures the child's stdout into the SAME file itself, so a
    second writer here would interleave/corrupt it.
    """
    if os.environ.get("KICRAFT_BUILD_LOG") == "external":
        yield
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = log_path.open("w", encoding="utf-8", buffering=1)
    except OSError:
        yield  # can't open the log (read-only dir, etc.) -- run without it
        return
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(old_out, logf)  # type: ignore[assignment]
    sys.stderr = _TeeStream(old_err, logf)  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        try:
            logf.close()
        except OSError:
            pass


def _line_buffer_stdio() -> None:
    """Make progress lines reach the caller AS they are produced.

    Build output usually goes into a pipe (web build worker, self-eval
    harness), where CPython block-buffers stdout — a watchdog SIGKILL then
    destroys up to 40 minutes of buffered [build] evidence (the empty rc=-9
    logs of the 2026-07-07 self-eval batch). Line-buffer our own stdio and
    export PYTHONUNBUFFERED so the leaf-solver/compose subprocesses inherit
    the same write-through behavior."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)  # type: ignore[union-attr]
        except (AttributeError, OSError, ValueError):
            pass  # non-standard stream (tests replace stdout); best-effort
    os.environ.setdefault("PYTHONUNBUFFERED", "1")


def main(argv: list[str] | None = None) -> int:
    _line_buffer_stdio()
    ap = argparse.ArgumentParser(
        prog="kicraft",
        description=(
            "Deterministic helpers for the KiCraft Agent Skill. The LLM-authored "
            "conversation lives in .agents/skills/kicraft/; this CLI handles "
            "state validation, leaf-library listing, and file synthesis."
        ),
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="validate a state.json file")
    p_val.add_argument("state", help="path to state.json")
    p_val.set_defaults(func=_cmd_validate)

    p_list = sub.add_parser(
        "list-leaves",
        help="print the markdown block listing every reusable leaf",
    )
    p_list.set_defaults(func=_cmd_list_leaves)

    p_list_parts = sub.add_parser(
        "list-parts",
        help=(
            "print the markdown block listing every parts-library bundle "
            "(project / home / vendored / extras tiers)"
        ),
    )
    p_list_parts.add_argument(
        "query",
        nargs="?",
        default=None,
        help="optional keywords to filter the table (e.g. 'bnc' or 'trimmer 3296')",
    )
    p_list_parts.set_defaults(func=_cmd_list_parts)

    p_lcsc = sub.add_parser(
        "lookup-lcsc-id",
        help=(
            "resolve a manufacturer part number (MPN) to an LCSC part number "
            "via the parts library, the offline JLC catalog, then an "
            "easyeda.com keyword search"
        ),
    )
    p_lcsc.add_argument("mpn", help="manufacturer part number to resolve")
    p_lcsc.set_defaults(func=_cmd_lookup_lcsc_id)

    p_jlc = sub.add_parser(
        "jlcparts-update",
        help=(
            "download/refresh the offline JLC parts catalog (yaqwsx/jlcparts "
            "nightly dump: ~650 MB download; in-stock-pruned by default)"
        ),
    )
    p_jlc.add_argument(
        "--base-url", default=jlcparts.DATA_URL, help="override the dataset URL (testing)"
    )
    p_jlc.add_argument(
        "--dest",
        default=None,
        help="override the catalog path (default: "
        "~/.kicraft/jlcparts/cache.sqlite3 or $KICRAFT_JLCPARTS_DB)",
    )
    p_jlc.add_argument(
        "--min-stock",
        type=int,
        default=5,
        help="prune rows below this stock to shrink the catalog "
        "(default 5; 0 keeps everything, ~5.6 GB)",
    )
    p_jlc.set_defaults(func=_cmd_jlcparts_update)

    p_add_part = sub.add_parser(
        "add-part",
        help=(
            "bundle a part for the parts library, from LCSC (via easyeda2kicad) "
            "or from user-supplied .kicad_sym + .kicad_mod files"
        ),
    )
    p_add_part.add_argument(
        "--from-lcsc",
        metavar="LCSC_ID",
        help="LCSC part number (e.g. C2837135). Mutually exclusive with --symbol/--footprint.",
    )
    p_add_part.add_argument(
        "--symbol",
        metavar="PATH",
        help=(
            "path to a .kicad_sym file (typically downloaded from SnapEDA, "
            "Ultra Librarian, or a silicon-vendor library). Pair with --footprint."
        ),
    )
    p_add_part.add_argument(
        "--footprint",
        metavar="PATH",
        help="path to a .kicad_mod file. Pair with --symbol.",
    )
    p_add_part.add_argument(
        "--symbol-name",
        default=None,
        metavar="NAME",
        help=(
            "override the symbol name written into the bundle "
            "(default: parsed from the .kicad_sym file)"
        ),
    )
    p_add_part.add_argument(
        "--mpn",
        default=None,
        help=(
            "manufacturer part number. Required with --symbol/--footprint; "
            "auto-detected from EasyEDA when using --from-lcsc."
        ),
    )
    p_add_part.add_argument(
        "--sourcing",
        action="append",
        metavar="VENDOR=ID",
        help=(
            "extra sourcing entry (repeatable). E.g. --sourcing digikey=ND-12-34 "
            "--sourcing mouser=581-XYZ. Vendor key must be lowercase alphanumeric."
        ),
    )
    p_add_part.add_argument(
        "--description",
        default=None,
        help="short part description for the manifest (default: derived from source)",
    )
    p_add_part.add_argument(
        "--datasheet-url",
        default=None,
        help="datasheet URL for the manifest",
    )
    p_add_part.add_argument(
        "--tag",
        action="append",
        default=[],
        help="add a tag (repeatable). E.g. --tag power --tag buck-boost",
    )
    p_add_part.add_argument(
        "--watch-out-for",
        default=None,
        help=(
            "free-form note recorded in the manifest, surfaced as the "
            "'Watch out for' block when the BOM stage lists this part"
        ),
    )
    p_add_part.add_argument(
        "--into",
        choices=["project", "home", "vendored"],
        default="project",
        help=(
            "destination tier (default: project, i.e. <cwd>/.kicraft/parts/); "
            "'vendored' writes into the repo parts library itself (for "
            "vendoring core-default bundles)"
        ),
    )
    p_add_part.add_argument(
        "--name",
        default=None,
        help=(
            "explicit library slug (lowercase, alphanumeric, dashes); "
            "auto-derived from MPN if omitted"
        ),
    )
    p_add_part.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing part directory with the same slug",
    )
    p_add_part.add_argument(
        "--no-3d",
        action="store_true",
        help=(
            "skip downloading the EasyEDA 3D model (--from-lcsc only); the "
            "footprint is then written without a (model ...) stanza"
        ),
    )
    p_add_part.add_argument(
        "--maturity",
        choices=list(get_args(Maturity)),
        default="prototype",
        help=(
            "quality badge for the new bundle (default: prototype). "
            "prototype=auto-fetched/unreviewed; reviewed=human-checked; "
            "production=polished + verified"
        ),
    )
    p_add_part.set_defaults(func=_cmd_add_part)

    p_research = sub.add_parser(
        "research-part",
        help=(
            "research a real, in-stock part for a demanded class the parts library cannot answer "
            "(e.g. schottky-diode), vendor it into the HOME library and record it, so the class is "
            "covered from then on -- for this project and every later one"
        ),
    )
    p_research.add_argument(
        "component_class",
        help="the demanded physical class, in the library's own spelling (e.g. varistor, inductor)",
    )
    p_research.add_argument(
        "--keyword",
        action="append",
        default=[],
        help="extra search phrase (repeatable), e.g. --keyword '40V 3A'",
    )
    p_research.add_argument(
        "--package",
        default=None,
        help="require this package substring in the candidate (e.g. SOD-123)",
    )
    p_research.add_argument(
        "--min-stock",
        type=int,
        default=None,
        help="stock floor a candidate must clear (default: the BOM gate's own floor)",
    )
    p_research.add_argument("--json", action="store_true", help="machine-readable output")
    p_research.set_defaults(func=_cmd_research_part)

    p_val_part = sub.add_parser(
        "validate-part",
        help=(
            "validate a parts-library directory: manifest schema, required "
            "files, recomputed content_hash"
        ),
    )
    p_val_part.add_argument("path", help="path to the part directory")
    p_val_part.add_argument(
        "--update-hash",
        action="store_true",
        help="recompute content_hash and rewrite the manifest instead of failing",
    )
    p_val_part.set_defaults(func=_cmd_validate_part)

    p_promote = sub.add_parser(
        "promote-part",
        help="raise a bundle's maturity badge (prototype -> reviewed -> production)",
    )
    p_promote.add_argument("name", help="bundle name (library slug)")
    p_promote.add_argument(
        "--to",
        required=True,
        choices=["reviewed", "production"],
        help="target maturity; production requires a 3D model present in the bundle",
    )
    p_promote.add_argument(
        "--tier",
        choices=["project", "home", "vendored"],
        default="home",
        help="which tier's copy to promote (default: home)",
    )
    p_promote.set_defaults(func=_cmd_promote_part)

    p_fetch3d = sub.add_parser(
        "fetch-3d",
        help=(
            "download EasyEDA 3D models (WRL + STEP) into part bundles and "
            "point their footprints at ${KIPRJMOD}/3dmodels/<name>/..."
        ),
    )
    p_fetch3d.add_argument(
        "paths",
        nargs="*",
        help="part bundle directories (each containing a manifest.json)",
    )
    p_fetch3d.add_argument(
        "--all-vendored",
        action="store_true",
        help="process every bundle in the vendored parts library",
    )
    p_fetch3d.add_argument(
        "--overwrite",
        action="store_true",
        help="re-download even when the bundle already has 3d/ models",
    )
    p_fetch3d.add_argument(
        "--report",
        action="store_true",
        help=(
            "classify bundles (already / stock / needs fetch) without "
            "touching the network or any files"
        ),
    )
    p_fetch3d.set_defaults(func=_cmd_fetch_3d)

    p_look = sub.add_parser(
        "lookup-symbol",
        help="print pin inventory for a stock KiCad symbol (Library:Name)",
    )
    p_look.add_argument("symbol", help="KiCad symbol id, e.g. 'Device:R'")
    p_look.set_defaults(func=_cmd_lookup_symbol)

    p_search = sub.add_parser(
        "search-symbols",
        help=(
            "list curated parts-library bundles and stock KiCad symbols "
            "matching keywords (curated first)"
        ),
    )
    p_search.add_argument("query", help="keywords, e.g. 'conn 02x08' or 'crystal'")
    p_search.add_argument("--limit", type=int, default=40)
    p_search.set_defaults(func=_cmd_search_symbols)

    p_look_fp = sub.add_parser(
        "lookup-footprint",
        help="verify a stock KiCad footprint (Library:Name) exists and report its pad count",
    )
    p_look_fp.add_argument(
        "footprint", help="KiCad footprint id, e.g. 'Resistor_SMD:R_0603_1608Metric'"
    )
    p_look_fp.set_defaults(func=_cmd_lookup_footprint)

    p_search_fp = sub.add_parser(
        "search-footprints",
        help=(
            "list curated parts-library bundles and stock KiCad footprints "
            "matching keywords (curated first)"
        ),
    )
    p_search_fp.add_argument("query", help="keywords, e.g. 'pinheader 2x08' or 'barreljack'")
    p_search_fp.add_argument("--limit", type=int, default=40)
    p_search_fp.set_defaults(func=_cmd_search_footprints)

    p_syn = sub.add_parser(
        "synthesize",
        help="emit the KiCad project from a complete state.json",
    )
    p_syn.add_argument("state", help="path to state.json")
    p_syn.add_argument("out_dir", help="output directory (project_stem appended if absent)")
    p_syn.add_argument(
        "--smoke",
        action="store_true",
        help="run the solve-subcircuits smoke check (slow; needs PCB)",
    )
    p_syn.add_argument(
        "--smoke-timeout",
        type=float,
        default=60.0,
        help="timeout in seconds for the smoke check (default 60s)",
    )
    p_syn.add_argument(
        "--archive-root",
        default=None,
        help=f"archive root for the session snapshot (default {_default_archive_root()})",
    )
    p_syn.add_argument(
        "--no-archive",
        action="store_true",
        help="skip the post-synthesis session archive",
    )
    p_syn.set_defaults(func=_cmd_synthesize)

    p_build = sub.add_parser(
        "build",
        help="one shot: synthesize + place + route + verify + export fab package",
    )
    p_build.add_argument("state", help="path to state.json")
    p_build.add_argument("out_dir", help="output directory (project_stem appended if absent)")
    p_build.add_argument(
        "--quality",
        choices=["fast", "draft", "good", "best"],
        default="good",
        help=(
            "fast=single-pass solve-hierarchy; draft=reduced autoexperiment "
            "(quickest optimized result); good/best=autoexperiment optimization"
        ),
    )
    p_build.add_argument(
        "--archive-root",
        default=None,
        help=f"archive root for the session snapshot (default {_default_archive_root()})",
    )
    p_build.add_argument(
        "--no-archive",
        action="store_true",
        help="skip the post-build session archive",
    )
    p_build.add_argument(
        "--engineering-review", action="store_true",
        help="route with explicitly unconfirmed calculated USB geometry; never export fabrication data",
    )
    p_build.add_argument(
        "--require-fabrication-approval", action="store_true",
        help="require confirmed USB fabrication geometry instead of generating an unapproved draft",
    )
    p_build.add_argument(
        "--usb-bounded-launches", action="store_true",
        help="allow bounded, explicitly uncontrolled USB pad launches and contact joins in engineering review only",
    )
    p_build.set_defaults(func=_cmd_build)

    p_replay = sub.add_parser(
        "replay",
        help=(
            "re-run ONLY place + route on an already-synthesized workspace "
            "(deterministic; no LLM/synthesis) -- the repro harness for "
            "placement/compose code changes"
        ),
        description=(
            "Re-runs placement + routing (+ promote/verify/fab) on a fixed, "
            "already-synthesized workspace WITHOUT re-running synthesis, so a "
            "code change produces a reproducible board against a frozen input. "
            "Determinism is guaranteed for placement (pinned --seed); routing "
            "(KiCad Routing Tools) is best-effort-stable. Use --no-route for a fast, "
            "fully deterministic placement-only check."
        ),
    )
    p_replay.add_argument(
        "state",
        nargs="?",
        help="path to state.json (omit when using --project)",
    )
    p_replay.add_argument(
        "out_dir",
        nargs="?",
        help="output directory (project_stem appended if absent)",
    )
    p_replay.add_argument(
        "--project",
        default=None,
        help="discover artifacts on disk under this synthesized project dir "
        "(no state.json needed; preferred for testing)",
    )
    p_replay.add_argument(
        "--quality",
        choices=["fast", "draft", "good", "best"],
        default="fast",
        help="fast=deterministic single-pass solve-hierarchy (default; honors "
        "--no-route); draft/good/best=autoexperiment search (always routes)",
    )
    p_replay.add_argument(
        "--seed",
        type=int,
        default=0,
        help="placement RNG seed (default 0). Same seed + same workspace => same placement",
    )
    p_replay.add_argument(
        "--route",
        dest="route",
        action="store_true",
        default=True,
        help="route after placement (default)",
    )
    p_replay.add_argument(
        "--no-route",
        dest="route",
        action="store_false",
        help="placement only -- promote the placed board and skip "
        "routing/verify/fab (fast determinism check; fast engine only)",
    )
    p_replay.add_argument(
        "--no-fab",
        action="store_true",
        help="skip the fab-package export (stop after the verify gate)",
    )
    p_replay.add_argument(
        "--engineering-review", action="store_true",
        help="route a review candidate with unconfirmed calculated USB geometry; fabrication stays blocked",
    )
    p_replay.add_argument(
        "--require-fabrication-approval", action="store_true",
        help="require confirmed USB fabrication geometry instead of generating an unapproved draft",
    )
    p_replay.add_argument(
        "--usb-bounded-launches", action="store_true",
        help="allow bounded, explicitly uncontrolled USB pad launches and contact joins in engineering review only",
    )
    p_replay.add_argument(
        "--archive",
        dest="no_archive",
        action="store_false",
        default=True,
        help="archive a session snapshot (replay skips this by default)",
    )
    p_replay.add_argument(
        "--no-archive",
        dest="no_archive",
        action="store_true",
        help="skip the post-replay session archive (default)",
    )
    p_replay.add_argument(
        "--archive-root",
        default=None,
        help=f"archive root for the session snapshot (default {_default_archive_root()})",
    )
    p_replay.set_defaults(func=_cmd_replay)

    p_mroute = sub.add_parser(
        "manual-route",
        help=(
            "route + promote a saved manual layout "
            "(.experiments/manual/manual_layout.json) and export the fab "
            "package; needs a previously synthesized workspace"
        ),
    )
    p_mroute.add_argument("state", help="path to state.json")
    p_mroute.add_argument("out_dir", help="output directory (project_stem appended if absent)")
    p_mroute.set_defaults(func=_cmd_manual_route_impl)

    p_artifacts = sub.add_parser(
        "artifacts",
        help=(
            "show WHERE the current board artifacts are and WHETHER they are "
            "fresh -- run this instead of globbing .experiments by hand"
        ),
        description=(
            "Resolves the routed / placed / best-leaf board for a synthesized "
            "project via the same intent-based resolver the build promote uses, "
            "and reports each board's path, run_id, mtime and md5 plus the "
            "<stem>.provenance.json from the last promote. The single source of "
            "truth for 'which board is current and did this run produce it' -- "
            "see docs/ARTIFACTS.md. NEVER measure <stem>.kicad_pcb for placement "
            "A/B; resolve the placed board with this command."
        ),
    )
    p_artifacts.add_argument(
        "--project",
        required=True,
        help="synthesized project dir (the one containing .experiments/)",
    )
    p_artifacts.add_argument(
        "--kind",
        choices=["routed", "placed", "leaf", "all"],
        default="all",
        help="which board to resolve (default: all)",
    )
    p_artifacts.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON",
    )
    p_artifacts.set_defaults(func=_cmd_artifacts)

    p_prep = sub.add_parser(
        "stage-prep",
        help=(
            "single-shot collector: print state + stage-specific extras as JSON "
            "(leaf library for architecture; batched symbol pinouts for wiring)"
        ),
    )
    p_prep.add_argument("stage", choices=KNOWN_STAGES, help="stage name")
    p_prep.add_argument(
        "state",
        nargs="?",
        default=".kicraft/state.json",
        help="path to state.json (default .kicraft/state.json)",
    )
    p_prep.set_defaults(func=_cmd_stage_prep)

    p_commit = sub.add_parser(
        "stage-commit",
        help=(
            "atomic stage commit: validate the proposed slot, merge into "
            "state.json, append history, archive"
        ),
    )
    p_commit.add_argument("stage", choices=KNOWN_STAGES, help="stage name")
    p_commit.add_argument(
        "--slot-file",
        required=True,
        help="path to a JSON file containing the proposed slot value",
    )
    p_commit.add_argument(
        "--questions-file",
        default=None,
        help="optional path to a JSON file with a list of Question dicts to attach to the stage",
    )
    p_commit.add_argument(
        "--history-message",
        default=None,
        help="optional assistant summary text to append to state.history",
    )
    p_commit.add_argument(
        "--project-stem",
        default=None,
        help="for the intent stage, the top-level project_stem to set (e.g. ESP32_WEATHER_STATION)",
    )
    p_commit.add_argument(
        "state",
        nargs="?",
        default=".kicraft/state.json",
        help="path to state.json (default .kicraft/state.json)",
    )
    p_commit.add_argument(
        "--invalidate-downstream",
        action="store_true",
        help="atomically clear every design stage made stale by this commit",
    )
    p_commit.add_argument(
        "--no-archive",
        action="store_true",
        help="skip the post-commit session archive",
    )
    p_commit.add_argument(
        "--archive-root",
        default=None,
        help=f"archive root directory (default {_default_archive_root()})",
    )
    p_commit.set_defaults(func=_cmd_stage_commit)

    p_arch = sub.add_parser(
        "archive",
        help="snapshot the current .kicraft/ into the central session archive",
    )
    p_arch.add_argument(
        "state",
        nargs="?",
        default=".kicraft/state.json",
        help="path to state.json (default .kicraft/state.json)",
    )
    p_arch.add_argument(
        "--root",
        default=str(_default_archive_root()),
        help=f"archive root directory (default {_default_archive_root()})",
    )
    p_arch.set_defaults(func=_cmd_archive)

    if argv is None:
        argv = sys.argv[1:]
    args = ap.parse_args(_hoist_positionals(ap, list(argv)))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
