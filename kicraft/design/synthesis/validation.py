"""Mechanical self-validation checks (§9 of the contract doc).

Each check is a pure function over the project directory contents. The
top-level `run_validations` aggregates §9.1-§9.6 and raises
`SynthesisValidationError` on any failure. §9.7 (solve-subcircuits smoke)
lives in its own function so callers can opt in or out.

The contract doc specifies these as shell one-liners — this is the Python
equivalent that the synthesis stage runs unconditionally before returning.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from uuid import uuid4
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping

from kicraft.design.recipe_versions import K7803M_REVERSE_BLOCKED_RECIPE
from kicraft.design.models import (
    GND_NET_PATTERNS,
    POWER_NET_PATTERNS,
    Architecture,
    BOM,
    BomPart,
    CircuitRequirement,
    FunctionalSpec,
    InterSheetNet,
    NetConnection,
    PinEndpoint,
    RecipeSelection,
    SheetPin,
    StageDiagnostic,
    is_power_or_ground_name,
    obligation_requires_requirement_owner,
)
from kicraft.design.part_identity import (
    quantity_subject_binds,
    reviewed_supply_port_limits,
)


REQUIRED_SCHEMATIC_VERSION = 20250114
VALID_PIN_DIRECTIONS = frozenset({"input", "output", "bidirectional", "passive"})

# Electrical types that are intentionally floating in the symbol — these
# don't have to appear in a NetConnection or no_connect_pins for §9.11 to
# pass. Net coverage is a real concern for signal/power pins, not for
# pins the symbol itself declares disconnected.
_COVERAGE_EXEMPT_ELECTRICAL_TYPES = frozenset({"no_connect", "free"})

_VERSION_RE = re.compile(r"\(version\s+(\d+)\)")
_PIN_RE = re.compile(r'^\s*\(pin\s+"[^"]+"\s+(\w+)', re.MULTILINE)
_SHEETFILE_RE = re.compile(r'\(property\s+"Sheetfile"\s+"([^"]+)"')
_REFERENCE_RE = re.compile(r'\(property\s+"Reference"\s+"([A-Z]+[0-9]+[A-Z0-9_-]*)"')
_INSTANCE_REF_RE = re.compile(r'\(property\s+"Reference"\s+"([^"]+)"')
_INSTANCE_FOOTPRINT_RE = re.compile(r'\(property\s+"Footprint"\s+"([^"]*)"')
_REAL_REF_RE = re.compile(r"^[A-Z]+[0-9]+[A-Z0-9_-]*$")


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str = ""
    offenders: list[str] = field(default_factory=list)
    report_path: str | None = None
    diagnostic: StageDiagnostic | None = None


class SynthesisValidationError(RuntimeError):
    """Aggregates one or more failed validation checks."""

    def __init__(self, failures: list[CheckResult], *, artifacts=None, results=None):
        self.failures = failures
        # artifacts: the ArtifactPaths for the files that WERE written (with
        # status="failed"); results: every check that ran (not only failures).
        # Both let the caller persist a useful record despite the failure.
        self.artifacts = artifacts
        self.results = results if results is not None else list(failures)
        lines = [f"synthesis validation failed ({len(failures)} check(s)):"]
        for f in failures:
            lines.append(f"  - {f.name}: {f.message}")
            for off in f.offenders[:10]:
                lines.append(f"      * {off}")
            if len(f.offenders) > 10:
                lines.append(f"      ... and {len(f.offenders) - 10} more")
        super().__init__("\n".join(lines))


# ---------- individual checks ----------


def check_schematic_version(project_dir: Path) -> CheckResult:
    """§9.1 — every .kicad_sch has version >= 20250114 (KiCad 9)."""
    bad: list[str] = []
    for sch in sorted(project_dir.glob("*.kicad_sch")):
        m = _VERSION_RE.search(sch.read_text())
        if not m:
            bad.append(f"{sch.name}: no (version ...) line")
            continue
        version = int(m.group(1))
        if version < REQUIRED_SCHEMATIC_VERSION:
            bad.append(f"{sch.name}: version {version} < {REQUIRED_SCHEMATIC_VERSION}")
    return CheckResult(
        name="9.1 schematic version",
        ok=not bad,
        message=("all schematics are KiCad 9" if not bad else f"{len(bad)} file(s) below KiCad 9"),
        offenders=bad,
    )


def _strip_lib_symbols_block(text: str) -> str:
    """Return `text` with any (lib_symbols ...) block(s) replaced by whitespace.

    Symbol library definitions inside `(lib_symbols ...)` often carry an empty
    `Footprint` property as the template default — KiCad expects the placed
    instance to override it. Only instance-level empties matter for §9.2.
    """
    out = text
    while True:
        idx = out.find("(lib_symbols")
        if idx == -1:
            return out
        from .symbol_library import _match_block

        try:
            end = idx + len(_match_block(out, idx))
        except ValueError:
            return out  # malformed; let other checks catch it
        out = out[:idx] + (" " * (end - idx)) + out[end:]


def _iter_symbol_instance_blocks(text: str):
    """Yield each `(symbol ...)` block at the file's top level (outside lib_symbols)."""
    stripped = _strip_lib_symbols_block(text)
    needle = "(symbol"
    pos = 0
    while True:
        idx = stripped.find(needle, pos)
        if idx == -1:
            return
        # Reject (symbol_instances ...), (symbol_lib_table ...), etc.
        next_ch = stripped[idx + len(needle)] if idx + len(needle) < len(stripped) else ""
        if next_ch not in " \t\n\r(":
            pos = idx + 1
            continue
        from .symbol_library import _match_block

        try:
            end = idx + len(_match_block(stripped, idx))
        except ValueError:
            return
        yield idx, stripped[idx:end]
        pos = end


def check_footprints_nonempty(project_dir: Path) -> CheckResult:
    """§9.2 — every placed component instance has a non-empty Footprint.

    Skips:
    - `(lib_symbols ...)` template definitions (their empty Footprint is the default
      that the placed instance overrides).
    - Power-flag pseudo-symbols (refs like `#PWR0042`, `#FLG...`) — they are net
      markers, not real components.
    """
    bad: list[str] = []
    for sch in sorted(project_dir.glob("*.kicad_sch")):
        text = sch.read_text()
        for offset, block in _iter_symbol_instance_blocks(text):
            ref_m = _INSTANCE_REF_RE.search(block)
            if not ref_m or not _REAL_REF_RE.match(ref_m.group(1)):
                continue  # power flag / pseudo-symbol
            fp_m = _INSTANCE_FOOTPRINT_RE.search(block)
            if fp_m is None or fp_m.group(1) == "":
                bad.append(f"{sch.name}:{ref_m.group(1)} empty/missing Footprint")
    return CheckResult(
        name="9.2 footprints non-empty",
        ok=not bad,
        message=("all Footprint properties populated" if not bad else "empty Footprint(s) found"),
        offenders=bad,
    )


def check_pin_directions(project_dir: Path) -> CheckResult:
    """§9.3 — every sheet pin has direction in {input,output,bidirectional,passive}."""
    bad: list[str] = []
    for sch in sorted(project_dir.glob("*.kicad_sch")):
        for m in _PIN_RE.finditer(sch.read_text()):
            direction = m.group(1)
            if direction not in VALID_PIN_DIRECTIONS:
                bad.append(f"{sch.name}: pin direction {direction!r}")
    return CheckResult(
        name="9.3 pin directions",
        ok=not bad,
        message=("all pin directions valid" if not bad else "invalid pin direction(s) found"),
        offenders=bad,
    )


def check_sheetfile_refs_resolve(project_dir: Path) -> CheckResult:
    """§9.4 — every Sheetfile property names a file that exists in the same dir."""
    bad: list[str] = []
    total = 0
    for sch in sorted(project_dir.glob("*.kicad_sch")):
        text = sch.read_text()
        for m in _SHEETFILE_RE.finditer(text):
            total += 1
            target = m.group(1)
            if not (project_dir / target).is_file():
                bad.append(f"{sch.name} references missing {target}")
    return CheckResult(
        name="9.4 Sheetfile refs resolve",
        ok=not bad,
        message=(
            f"all {total} Sheetfile ref(s) resolve"
            if not bad
            else f"{len(bad)} unresolved Sheetfile ref(s)"
        ),
        offenders=bad,
    )


def check_autoplacer_is_valid_json(project_dir: Path, project_stem: str) -> CheckResult:
    """§9.5 — `<PROJECT>_autoplacer.json` is parseable JSON."""
    path = project_dir / f"{project_stem}_autoplacer.json"
    if not path.is_file():
        return CheckResult(
            name="9.5 autoplacer.json is JSON",
            ok=False,
            message=f"{path.name} missing",
        )
    try:
        json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return CheckResult(
            name="9.5 autoplacer.json is JSON",
            ok=False,
            message=f"JSON parse error: {e}",
            offenders=[str(path)],
        )
    return CheckResult(name="9.5 autoplacer.json is JSON", ok=True, message=f"{path.name} parses")


def _collect_refs_from_schematics(project_dir: Path) -> set[str]:
    refs: set[str] = set()
    for sch in project_dir.glob("*.kicad_sch"):
        for m in _REFERENCE_RE.finditer(sch.read_text()):
            refs.add(m.group(1))
    return refs


def check_named_refs_exist(project_dir: Path, project_stem: str) -> CheckResult:
    """§9.6 — every ref named in autoplacer.json appears in some .kicad_sch."""
    cfg_path = project_dir / f"{project_stem}_autoplacer.json"
    if not cfg_path.is_file():
        return CheckResult(
            name="9.6 autoplacer refs in schematic",
            ok=False,
            message=f"{cfg_path.name} missing",
        )
    try:
        cfg = json.loads(cfg_path.read_text())
    except json.JSONDecodeError as e:
        return CheckResult(
            name="9.6 autoplacer refs in schematic",
            ok=False,
            message=f"autoplacer.json not parseable (see §9.5): {e}",
        )
    named: set[str] = set()
    for ic, members in cfg.get("ic_groups", {}).items():
        named.add(ic)
        named.update(members)
    named.update(cfg.get("thermal_refs", []))
    named.update(cfg.get("signal_flow_order", []))
    named.update(cfg.get("component_zones", {}).keys())

    refs_in_sch = _collect_refs_from_schematics(project_dir)
    missing = sorted(named - refs_in_sch)
    return CheckResult(
        name="9.6 autoplacer refs in schematic",
        ok=not missing,
        message=(
            f"all {len(named)} named ref(s) found in schematic"
            if not missing
            else f"{len(missing)} ref(s) not in any schematic"
        ),
        offenders=missing,
    )


# ---------- §9.7 ref uniqueness (leaf-library reuse + general hygiene) ----------


def check_refdes_uniqueness(project_dir: Path, project_stem: str) -> CheckResult:
    """§9.7 — every refdes is globally unique across schematic + autoplacer.

    Catches renumber-map bugs that would otherwise surface as silent
    refdes collisions between library-imported and from-scratch sheets.
    """
    import json as _json
    import re

    # Full REF_RE grammar (models.py): suffixed refs like D1A / J1-PWR are
    # exactly what leaf-library renumbering emits, so the duplicate scan must
    # see them too -- requiring the closing quote right after the digits left
    # the gate blind to collisions among suffixed refs.
    ref_re = re.compile(r'\(property\s+"Reference"\s+"([A-Z]+[0-9]+[A-Z0-9_-]*)"')
    ap_path = project_dir / f"{project_stem}_autoplacer.json"
    refs_by_origin: dict[str, list[str]] = {}

    for sch in sorted(project_dir.glob("*.kicad_sch")):
        if sch.name == f"{project_stem}.kicad_sch":
            continue  # root has no symbol refs in our emitter
        text = sch.read_text(encoding="utf-8")
        for ref in ref_re.findall(text):
            refs_by_origin.setdefault(ref, []).append(f"sch:{sch.name}")

    # Collect refs from autoplacer.json (ic_groups keys + members,
    # thermal_refs, signal_flow_order, component_zones keys).
    if ap_path.exists():
        try:
            ap = _json.loads(ap_path.read_text(encoding="utf-8"))
        except Exception:
            ap = {}
        for key in ("ic_groups", "group_labels", "component_zones"):
            d = ap.get(key, {})
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(k, str) and re.match(r"^[A-Z]+[0-9]+[A-Z0-9_-]*$", k):
                        refs_by_origin.setdefault(k, []).append(f"ap:{key}")
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str) and re.match(
                                r"^[A-Z]+[0-9]+[A-Z0-9_-]*$", item
                            ):
                                refs_by_origin.setdefault(item, []).append(f"ap:{key}:member")
        for key in ("thermal_refs", "signal_flow_order"):
            lst = ap.get(key, [])
            if isinstance(lst, list):
                for item in lst:
                    if isinstance(item, str) and re.match(r"^[A-Z]+[0-9]+[A-Z0-9_-]*$", item):
                        refs_by_origin.setdefault(item, []).append(f"ap:{key}")

    # Origins are recorded as a list of where the ref was *seen*; for
    # uniqueness, what matters is whether the SAME ref appears in two
    # different .kicad_sch files (the schematic side is the source of
    # truth for ref ownership). Autoplacer refs reference what should
    # be a unique sch ref, so they may legitimately appear N times for
    # one schematic ref.
    sch_origins_by_ref: dict[str, set[str]] = {}
    for ref, origins in refs_by_origin.items():
        for o in origins:
            if o.startswith("sch:"):
                sch_origins_by_ref.setdefault(ref, set()).add(o)
    collisions = [
        (ref, sorted(origins)) for ref, origins in sch_origins_by_ref.items() if len(origins) > 1
    ]
    if collisions:
        return CheckResult(
            name="9.7 refdes uniqueness",
            ok=False,
            message=f"{len(collisions)} ref(s) appear in multiple schematics",
            offenders=[f"{r}: {', '.join(o)}" for r, o in collisions],
        )
    return CheckResult(
        name="9.7 refdes uniqueness",
        ok=True,
        message=f"{len(sch_origins_by_ref)} unique refs across schematics",
    )


# ---------- §9.8 library interface match ----------


def check_library_interface_match(project_dir: Path, project_stem: str) -> CheckResult:
    """§9.8 — every library-backed sheet's hierarchical labels match
    the manifest's declared interface exactly.

    Failure mode: the leaf on disk was edited between architecture and
    synthesis, or the renumber/copy step corrupted the labels.
    """
    import json as _json
    import re

    ap_path = project_dir / f"{project_stem}_autoplacer.json"
    if not ap_path.exists():
        return CheckResult(
            name="9.8 library interface match",
            ok=True,
            message="no library_leaves (autoplacer.json absent)",
        )
    try:
        ap = _json.loads(ap_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CheckResult(
            name="9.8 library interface match",
            ok=False,
            message=f"could not parse autoplacer.json: {exc}",
        )
    library_leaves = ap.get("library_leaves") or {}
    if not isinstance(library_leaves, dict) or not library_leaves:
        return CheckResult(
            name="9.8 library interface match",
            ok=True,
            message="no library-backed sheets",
        )

    try:
        from kicraft.leaf_library import LeafLibrary
    except ImportError:
        return CheckResult(
            name="9.8 library interface match",
            ok=False,
            message="kicraft.leaf_library not importable",
        )

    lib = LeafLibrary.from_env()
    label_re = re.compile(r'\(hierarchical_label\s+"([A-Z][A-Z0-9_]*)"\s+\(shape\s+(\w+)\)')
    shape_to_direction = {
        "input": "input",
        "output": "output",
        "bidirectional": "bidirectional",
        "passive": "passive",
        "tri_state": "bidirectional",
    }

    mismatches: list[str] = []
    for sheet_name, entry in library_leaves.items():
        if not isinstance(entry, dict):
            continue
        slug = entry.get("source")
        if not isinstance(slug, str):
            continue
        leaf = lib.find(slug)
        if leaf is None:
            mismatches.append(f"{sheet_name}: leaf {slug} not loadable")
            continue
        # Find this sheet's stem from autoplacer.json or fall back to
        # scanning for a matching label set. The synthesis stage writes
        # the sheet's stem to <stem>.kicad_sch, but we don't have the
        # stem in library_leaves. Scan every leaf .kicad_sch and match.
        leaf_iface = {
            (lbl.name, lbl.direction) for lbl in leaf.manifest.interface.hierarchical_labels
        }
        # Find a sheet whose labels match -- since stems and sheet_uuid
        # are not in library_leaves we accept any leaf .kicad_sch whose
        # labels are a superset of the expected set.
        found = False
        for sch in sorted(project_dir.glob("*.kicad_sch")):
            if sch.name == f"{project_stem}.kicad_sch":
                continue
            text = sch.read_text(encoding="utf-8")
            labels = {
                (m.group(1), shape_to_direction.get(m.group(2), "passive"))
                for m in label_re.finditer(text)
            }
            if labels == leaf_iface:
                found = True
                break
        if not found:
            mismatches.append(
                f"{sheet_name}: no leaf .kicad_sch has interface {sorted(leaf_iface)}"
            )

    if mismatches:
        return CheckResult(
            name="9.8 library interface match",
            ok=False,
            message=f"{len(mismatches)} mismatch(es)",
            offenders=mismatches,
        )
    return CheckResult(
        name="9.8 library interface match",
        ok=True,
        message=f"{len(library_leaves)} library-backed sheet(s) match manifest",
    )


# ---------- §9.10 pin existence ----------


def check_pin_existence(bom) -> CheckResult:
    """§9.10 — every (ref, pin) in BOM.connections + no_connect_pins
    references a pin that actually exists on the part's KiCad symbol.

    Catches LLM pin-number hallucination at the wiring stage.
    """
    from .symbol_pinout import SymbolNotFoundError, lookup_pins

    bad: list[str] = []
    symbol_by_ref = {p.ref: p.symbol for p in bom.parts}
    pins_by_ref_cache: dict[str, set[str]] = {}

    def _pins_for_ref(ref: str) -> set[str] | None:
        if ref in pins_by_ref_cache:
            return pins_by_ref_cache[ref]
        sym = symbol_by_ref.get(ref)
        if sym is None:
            return None
        try:
            info = lookup_pins(sym, all_units=True)
        except (SymbolNotFoundError, ValueError) as exc:
            bad.append(f"{ref} ({sym}): {exc}")
            pins_by_ref_cache[ref] = set()
            return pins_by_ref_cache[ref]
        nums = {p["number"] for p in info["pins"]}
        pins_by_ref_cache[ref] = nums
        return nums

    def _check(ep, ctx: str) -> None:
        nums = _pins_for_ref(ep.ref)
        if nums is None:
            bad.append(f"{ctx}: ref {ep.ref!r} not in BOM.parts")
            return
        if ep.pin not in nums:
            bad.append(
                f"{ctx}: pin {ep.pin!r} not in symbol {symbol_by_ref[ep.ref]!r} "
                f"for {ep.ref} (known: {sorted(nums)[:8]}…)"
            )

    for c in bom.connections:
        for ep in c.endpoints:
            _check(ep, f"connection {c.net_name!r}")
    for ep in bom.no_connect_pins:
        _check(ep, "no_connect_pins")

    return CheckResult(
        name="9.10 pin existence",
        ok=not bad,
        message=("every endpoint pin exists in its symbol" if not bad else "missing pin(s)"),
        offenders=bad,
    )


# ---------- duplicate-pad (N') auto-bridge ----------


def _pin_base(number: str) -> str:
    """The terminal a (possibly primed) pin number belongs to.

    easyeda2kicad represents a terminal landed on several pads with the KiCad
    convention ``N``, ``N'``, ``N''`` — each prime is a *duplicate pad of the
    same internally-shorted terminal* (a 4-pad tactile switch: 1/1' are one
    leaf-frame contact, 2/2' the other). Stripping the trailing apostrophes
    yields the shared terminal key.
    """
    return number.rstrip("'")


def bridge_duplicate_pins(bom) -> list[str]:
    """Put every duplicate pad of an internally-shorted terminal on its net.

    A part whose symbol exposes ``N`` and ``N'`` has two pads the package shorts
    together; the net must reach both, but a wiring stage routinely wires only
    ``N`` and forgets ``N'`` — which §9.11 then (correctly) flags as an uncovered
    pin, sending the model whack-a-moling. Instead, copy the wired sibling's net
    onto every un-wired pad of the same terminal. This is always electrically
    correct (the pads are one node) and a no-op once the netlist covers them.

    A terminal whose pads are wired to *different* nets is left alone — that is a
    real short for the gates to surface, not a coverage gap to paper over; a pad
    the model explicitly marked ``no_connect`` is respected; and a terminal with
    no pad wired is left for §9.11 (we never invent a net).

    Mutates ``bom.connections`` in place; returns the ``ref.pin -> net`` bridges
    made, for logging.
    """
    from .symbol_pinout import SymbolNotFoundError, lookup_pins

    # ref -> {pin -> the connection that wires it}
    wired: dict[str, dict[str, NetConnection]] = defaultdict(dict)
    for c in bom.connections:
        for ep in c.endpoints:
            wired[ep.ref].setdefault(ep.pin, c)
    nc: dict[str, set[str]] = defaultdict(set)
    for ep in bom.no_connect_pins:
        nc[ep.ref].add(ep.pin)

    bridged: list[str] = []
    for part in bom.parts:
        try:
            info = lookup_pins(part.symbol, all_units=True)
        except (SymbolNotFoundError, ValueError):
            continue  # §9.11 reports unresolvable symbols
        groups: dict[str, list[str]] = defaultdict(list)
        for pin in info["pins"]:
            groups[_pin_base(pin["number"])].append(pin["number"])
        part_wired = wired[part.ref]
        part_nc = nc[part.ref]
        for nums in groups.values():
            if len(nums) < 2:
                continue  # single pad — nothing to bridge
            on_net = {n: part_wired[n] for n in nums if n in part_wired}
            if not on_net:
                continue  # terminal entirely unwired — not ours to invent a net
            if len({c.net_name for c in on_net.values()}) > 1:
                continue  # pads on different nets: a real short, leave it for the gates
            target = next(iter(on_net.values()))
            for n in nums:
                if n not in part_wired and n not in part_nc:
                    target.endpoints.append(PinEndpoint(ref=part.ref, pin=n))
                    part_wired[n] = target
                    bridged.append(f"{part.ref}.{n} -> {target.net_name}")
    return bridged


# ---------- §9.11 net coverage ----------


def check_net_coverage(bom) -> CheckResult:
    """§9.11 — every part pin defined by the symbol must appear in either a
    NetConnection.endpoints entry or in no_connect_pins. No silent drops.

    Pins whose electrical type is ``no_connect`` or ``free`` in the
    symbol are exempt — the symbol itself declares them disconnected.
    """
    from .symbol_pinout import SymbolNotFoundError, lookup_pins

    bad: list[str] = []
    connected: dict[str, set[str]] = {}
    for c in bom.connections:
        for ep in c.endpoints:
            connected.setdefault(ep.ref, set()).add(ep.pin)
    for ep in bom.no_connect_pins:
        connected.setdefault(ep.ref, set()).add(ep.pin)

    for part in bom.parts:
        try:
            info = lookup_pins(part.symbol, all_units=True)
        except (SymbolNotFoundError, ValueError) as exc:
            bad.append(f"{part.ref} ({part.symbol}): {exc}")
            continue
        accounted = connected.get(part.ref, set())
        for pin in info["pins"]:
            if pin["electrical_type"] in _COVERAGE_EXEMPT_ELECTRICAL_TYPES:
                continue
            if pin["number"] not in accounted:
                bad.append(
                    f"{part.ref}.{pin['number']} ({pin['name']!r}, "
                    f"{pin['electrical_type']}) not in connections or no_connect_pins"
                )

    return CheckResult(
        name="9.11 net coverage",
        ok=not bad,
        message=("every part pin accounted for" if not bad else "uncovered pin(s)"),
        offenders=bad,
    )


# ---------- §9.13 sheet population + §9.14 inter-sheet net coverage ----------
#
# Cross-stage model-data checks (architecture x bom) run at the BOM and wiring
# stage commits, so a weak model gets a precise retry signal BEFORE the
# schematic is emitted. Without them, an architecture inter-sheet net that the
# wiring stage never realizes is caught only by §9.12 ERC at synthesis time --
# "sheet pin <NET> has no matching hierarchical label inside the sheet" -- which
# aborts the build with no actionable per-stage feedback.


def check_collection_bounds(
    field: str,
    items: Iterable,
    *,
    total: int,
    per_group: int | None = None,
    group_key: Callable | None = None,
) -> CheckResult:
    """Check total and optional grouped cardinality for a response collection."""
    materialized = list(items)
    offenders: list[str] = []
    if len(materialized) > total:
        offenders.append(f"{field} total ({len(materialized)} items, > {total})")

    if per_group is not None:
        if group_key is None:
            raise ValueError("group_key is required when per_group is set")
        group_counts = Counter(str(group_key(item)) for item in materialized)
        over_groups = [(group, count) for group, count in group_counts.items() if count > per_group]
        for group, count in sorted(over_groups, key=lambda pair: (-pair[1], pair[0])):
            offenders.append(f"{group} ({count} items, > {per_group})")

    return CheckResult(
        name=f"collection bounds: {field}",
        ok=not offenders,
        message=(
            f"{field} cardinality is within configured bounds"
            if not offenders
            else f"{field} exceeds configured cardinality bounds"
        ),
        offenders=offenders,
    )


def check_bom_size(bom) -> CheckResult:
    """§9.35 — reject canonical BOM cardinality beyond commit limits."""
    from kicraft.server.config import BOM_SHEET_PART_LIMIT, BOM_TOTAL_PART_LIMIT

    result = check_collection_bounds(
        "parts",
        bom.parts,
        total=BOM_TOTAL_PART_LIMIT,
        per_group=BOM_SHEET_PART_LIMIT,
        group_key=lambda part: part.sheet,
    )
    return CheckResult(
        name="9.35 BOM emission bounds",
        ok=result.ok,
        message=result.message,
        offenders=result.offenders,
    )


def check_sheets_have_parts(architecture, bom) -> CheckResult:
    """§9.13 -- every from-scratch sheet has at least one BOM part.

    An architecture sheet with no parts emits a blank leaf; if any
    inter-sheet net routes through it, its sheet pins have no pin to land a
    hierarchical label on (the empty COIL DRIVER sheet on the wireless
    charger). Library-backed sheets (``from_library`` set) are exempt:
    their parts come from the leaf installer, and §9.8 checks their
    interface separately.
    """
    parts_per_sheet = Counter(p.sheet for p in bom.parts)
    bad = [
        f"{s.name!r} (stem {s.stem}) has no parts"
        for s in architecture.sheets
        if s.from_library is None and parts_per_sheet.get(s.name, 0) == 0
    ]
    return CheckResult(
        name="9.13 sheet population",
        ok=not bad,
        message=(
            "every from-scratch sheet has parts"
            if not bad
            else f"{len(bad)} sheet(s) declared in architecture but left empty by the BOM"
        ),
        offenders=bad,
    )


def bom_parts_on_unknown_sheets(architecture, bom) -> list[tuple[str, str]]:
    """Return BOM parts whose sheet is absent from the architecture."""
    sheet_names = {sheet.name for sheet in architecture.sheets}
    return [(part.ref, part.sheet) for part in bom.parts if part.sheet not in sheet_names]


def check_bom_parts_reference_architecture_sheets(architecture, bom) -> CheckResult:
    """§9.13 -- every BOM part belongs to a declared architecture sheet."""
    bad = bom_parts_on_unknown_sheets(architecture, bom)
    return CheckResult(
        name="9.13 BOM sheet references",
        ok=not bad,
        message=(
            "every BOM part references a declared architecture sheet"
            if not bad
            else "BOM part(s) reference undeclared architecture sheet(s)"
        ),
        offenders=[f"{ref} -> {sheet!r}" for ref, sheet in bad],
    )


def _reconciled_endpoints(sheets: set[str], declared) -> list[SheetPin]:
    """Endpoints for a reconciled inter-sheet net: declared sheets first (so
    their direction hints survive), then any newly-realized sheet as
    ``bidirectional`` (we have no per-sheet direction to infer)."""
    dir_by_sheet = {e.sheet: e.direction for e in declared.endpoints} if declared else {}
    ordered: list[str] = []
    if declared:
        ordered += [e.sheet for e in declared.endpoints if e.sheet in sheets]
    ordered += [s for s in sorted(sheets) if s not in ordered]
    return [SheetPin(sheet=s, direction=dir_by_sheet.get(s, "bidirectional")) for s in ordered]


def split_cross_sheet_connections(bom) -> list[str]:
    """Realize every connection on the sheet(s) its endpoints actually live on.

    A ``NetConnection`` carries a single ``sheet`` tag, but the wiring stage
    routinely lists endpoints whose parts are assigned (``BomPart.sheet``) to
    *other* sheets — a connector parked on a dedicated HEADER sheet but wired
    from the functional sheet's connection list (run_01's BNC ``J1``; run_30's
    2×10 GPIO header ``J2``). Two downstream failures follow, and they were the
    batch's #1 fab-blocker by breadth (`kicraft-erc-emitter-drops-label-stubs`):

      * ``route_sheet`` filters connections by ``c.sheet == sheet_name``, so the
        connector-holding sheet sees *zero* connections and draws no stub for
        any connector pin → every pin is ``pin_not_connected`` and its net's
        label ``label_dangling``. On the tagged sheet the foreign endpoints are
        silently dropped (their part isn't placed there).
      * :func:`reconcile_inter_sheet_nets` reads only ``c.sheet``, so a net that
        genuinely crosses sheets but sits in one single-sheet-tagged connection
        is never promoted to ``inter_sheet_nets`` — no hier label / sheet pin
        bridges the two sides even after the pins are drawn.

    Regroup each connection's endpoints by their part's sheet. A connection all
    on one sheet == its tag is untouched. Otherwise it is re-emitted as one
    per-sheet ``NetConnection`` (same ``net_name``): the connector sheet now
    draws a stub per pin, reconcile then sees the net on ≥2 sheets and promotes
    the signal ones (power/ground join globally through per-sheet power symbols,
    which reconcile leaves alone). Endpoints whose ref is unknown, or whose part
    sheet isn't a real sheet, stay on the original tag. §9.13 re-unifies the
    same-named halves (by name), so this never reads as a net merge. Mutates
    ``bom.connections`` in place; returns the changes made, for logging.
    """
    part_sheet = {p.ref: p.sheet for p in bom.parts}
    known_sheets = set(part_sheet.values())
    new_connections: list[NetConnection] = []
    changes: list[str] = []
    mutated = False
    for c in bom.connections:
        by_sheet: dict[str, list[PinEndpoint]] = defaultdict(list)
        for ep in c.endpoints:
            s = part_sheet.get(ep.ref, c.sheet)
            if s not in known_sheets:
                s = c.sheet
            by_sheet[s].append(ep)
        if len(by_sheet) == 1 and c.sheet in by_sheet:
            new_connections.append(c)
            continue
        mutated = True
        for s in sorted(by_sheet):
            new_connections.append(
                NetConnection(net_name=c.net_name, endpoints=by_sheet[s], sheet=s)
            )
        if len(by_sheet) > 1:
            changes.append(f"{c.net_name} {sorted(by_sheet)} (was tagged {c.sheet})")
        else:
            changes.append(f"{c.net_name} retagged {c.sheet}->{next(iter(by_sheet))}")
    if mutated:
        bom.connections = new_connections
    return changes


def reconcile_inter_sheet_nets(architecture, bom) -> list[str]:
    """Add wiring-proven crossings without weakening architecture contracts.

    Wiring may reveal a real crossing omitted by architecture, so a signal
    realized on two or more sheets is promoted deterministically. Declared
    crossings and endpoints are never removed: wiring owns connectivity, not
    architecture, and §9.14 must reject any declared endpoint it failed to
    realize.

    Mutates ``architecture.inter_sheet_nets`` in place and returns additions
    for logging.
    """
    known = {sheet.name for sheet in architecture.sheets}
    realized: dict[str, set[str]] = defaultdict(set)
    for connection in bom.connections:
        if connection.endpoints and connection.sheet in known:
            realized[connection.net_name].add(connection.sheet)

    declared = {net.name: net for net in architecture.inter_sheet_nets}
    changes: list[str] = []
    for name in sorted(realized):
        sheets = realized[name]
        if is_power_or_ground_name(name) or len(sheets) < 2:
            continue
        existing = declared.get(name)
        if existing is None:
            promoted = InterSheetNet(name=name, endpoints=_reconciled_endpoints(sheets, None))
            architecture.inter_sheet_nets.append(promoted)
            declared[name] = promoted
            changes.append(f"+{name} {sorted(sheets)} (realized, undeclared)")
            continue
        existing_sheets = {endpoint.sheet for endpoint in existing.endpoints}
        added_sheets = sheets - existing_sheets
        if not added_sheets:
            continue
        reconciled = {
            endpoint.sheet: endpoint for endpoint in _reconciled_endpoints(sheets, existing)
        }
        existing.endpoints.extend(reconciled[sheet] for sheet in sorted(added_sheets))
        changes.append(f"+{name} endpoints {sorted(added_sheets)} (realized, undeclared)")
    return changes


_PINLESS_MECHANICAL_SYMBOLS = frozenset(
    {
        "Mechanical:MountingHole",
        "Mechanical:Fiducial",
        "Mechanical:Heatsink",
    }
)


def pinless_mechanical_sheets(architecture, bom) -> set[str]:
    """Sheets populated only by KiCad no-pin mechanical symbols.

    Such a sheet cannot carry a hierarchical label, so an inter-sheet net
    endpoint there is unrealizable (a mounting hole is mechanical, not wired).
    The list is explicit: a ``*_Pad`` mounting hole DOES have a pin and must not
    be skipped.
    """
    by_sheet: dict[str, list] = defaultdict(list)
    for part in bom.parts:
        by_sheet[part.sheet].append(part)
    return {
        sheet.name
        for sheet in architecture.sheets
        if by_sheet.get(sheet.name)
        and all(str(part.symbol) in _PINLESS_MECHANICAL_SYMBOLS for part in by_sheet[sheet.name])
    }


def check_inter_sheet_nets_realized(architecture, bom) -> CheckResult:
    """§9.14 -- every SIGNAL inter-sheet net endpoint is realized by a
    same-named NetConnection in that sheet.

    The emitter draws a sheet pin on the parent for each signal (non-power)
    inter-sheet endpoint, and a matching hierarchical label inside the leaf
    only where a connection of that ``net_name`` wires a real pin in that
    sheet. An endpoint with no such connection leaves the sheet pin
    dangling -> KiCad ERC "sheet pin <NET> has no matching hierarchical
    label inside the sheet" (the PWM_H / PWM_L / COIL_OUT failures on the
    wireless charger).

    Power/ground inter-sheet nets are exempt: the emitter connects them via
    global power symbols in the leaves, not sheet pins (see
    ``emitter._emit_sheet_block``), so they never produce this ERC class;
    their per-pin coverage is enforced by §9.11 instead.
    """
    realized: dict[tuple[str, str], int] = defaultdict(int)
    for c in bom.connections:
        realized[(c.net_name, c.sheet)] += len(c.endpoints)
    pinless = pinless_mechanical_sheets(architecture, bom)
    bad: list[str] = []
    for net in architecture.inter_sheet_nets:
        if is_power_or_ground_name(net.name):
            continue
        for ep in net.endpoints:
            if ep.sheet in pinless:
                # A mechanical-only sheet has no pin to wire and no hierarchical
                # label to match; the endpoint is a modeling artifact, not a
                # missing connection.
                continue
            if realized.get((net.name, ep.sheet), 0) < 1:
                bad.append(
                    f"net {net.name!r} crosses into sheet {ep.sheet!r} but no "
                    f"connections[] entry wires it there (add net_name={net.name!r}, "
                    f"sheet={ep.sheet!r} with the pin that carries it)"
                )
    return CheckResult(
        name="9.14 inter-sheet net coverage",
        ok=not bad,
        message=(
            "every signal inter-sheet net is wired on both sides"
            if not bad
            else f"{len(bad)} inter-sheet endpoint(s) have a sheet pin but no hierarchical label"
        ),
        offenders=bad,
    )


def check_no_dangling_signal_nets(architecture, bom) -> CheckResult:
    """§9.15 -- every sheet-local SIGNAL net wires at least two distinct pins.

    The inverse of §9.14. §9.14 checks the forward direction (each *declared*
    inter-sheet net is realized on both sides); this catches the failure a weak
    wiring stage hits more often: a non-power net wired to a single pin that was
    never declared inter-sheet, so its label connects to nothing.

    That is exactly the SOIL_MOISTURE_BLE build failure -- the ESP32-S3's native
    USB D+/D- were split into four disjoint single-pin nets (USB_DP_POWER /
    USB_DN_POWER on the connector sheet, USB_DP_ESP32 / USB_DN_ESP32 on the MCU
    sheet), named inconsistently and absent from inter_sheet_nets. The emitter
    drew four hierarchical labels with nothing else on their nets -> four KiCad
    ERC "Label not connected to anything" errors that aborted the build with no
    per-stage signal (§9.12 ERC is slow, runs only after files are written, and
    does not say which pin or how to fix it).

    Exemptions, so the check flags only true orphans:
      - power/ground nets join globally via power symbols, so a lone pin still
        ties to the rail (their per-pin coverage is §9.11's job);
      - declared inter-sheet nets are owned by §9.14 -- they join across sheets,
        so a single local stub is correct (e.g. ANALOG_OUT: one pin on CAP
        SENSOR, one on ESP32).
    Everything else is sheet-local: a (net_name, sheet) wiring fewer than two
    distinct pins is a dangling label.

    Each offender carries the deterministic topology context built by
    :func:`_dangling_net_context` (pin function, proven series counterpart,
    same-sheet related-domain nets with translator-channel mates, declared
    inter-sheet names) so the wiring-correction pass sees candidate
    endpoints, not just the orphan. The appended text never changes the
    offender's identity: the lead clause's canonical ``REF.PIN`` stays the
    only pin token :func:`_offender_identity` can match.
    """
    inter_sheet_names = {n.name for n in architecture.inter_sheet_nets}
    local_pins: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c in bom.connections:
        if is_power_or_ground_name(c.net_name) or c.net_name in inter_sheet_names:
            continue
        for ep in c.endpoints:
            local_pins[(c.net_name, c.sheet)].append(f"{ep.ref}.{ep.pin}")
    # Context indexes, built once per call (never a per-offender scan of
    # bom.connections).
    info, pin_count = _pin_info_by_ref(bom)
    ref_identities = {part.ref: f"{part.symbol} {part.value}" for part in bom.parts}
    pin_nets: dict[tuple[str, str], set[str]] = defaultdict(set)
    net_endpoints: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    sheet_net_bases: dict[tuple[str, str], set[str]] = defaultdict(set)
    for c in bom.connections:
        for ep in c.endpoints:
            pin_nets[(ep.ref, ep.pin)].add(c.net_name)
            net_endpoints[c.net_name].add((c.sheet, ep.ref, ep.pin))
        if not is_power_or_ground_name(c.net_name):
            sheet_net_bases[(c.sheet, _net_domain_base(c.net_name))].add(c.net_name)
    inter_names = sorted(inter_sheet_names)
    bad: list[str] = []
    for (net, sheet), pins in sorted(local_pins.items()):
        if len(set(pins)) < 2:
            ref, _, pin = pins[0].rpartition(".")
            lead = (
                f"net {net!r} on sheet {sheet!r} wires only {pins[0]} and is "
                f"neither a power net nor a declared inter-sheet net, so it "
                f"connects to nothing (wire it to a second pin, mark it "
                f"no_connect, or declare an inter-sheet net to carry it to "
                f"another sheet)"
            )
            ctx = _dangling_net_context(
                net,
                sheet,
                ref,
                pin,
                info=info,
                pin_count=pin_count,
                ref_identities=ref_identities,
                pin_nets=pin_nets,
                net_endpoints=net_endpoints,
                sheet_net_bases=sheet_net_bases,
                inter_names=inter_names,
            )
            bad.append(f"{lead} -- {ctx}" if ctx else lead)
    return CheckResult(
        name="9.15 no dangling signal nets",
        ok=not bad,
        message=(
            "every sheet-local signal net wires >=2 pins"
            if not bad
            else f"{len(bad)} signal net(s) wire a single pin with nowhere to go"
        ),
        offenders=bad,
    )


# ---------- §9.16-§9.18 semantic wiring checks (pin function vs net role) ----------
#
# §9.10/§9.11 prove every endpoint pin EXISTS and is accounted for; they do not
# prove the model bound the right FUNCTION to the right net. Because a
# PinEndpoint addresses a pin by *number*, a weak wiring stage that ignores the
# pin-name table (extras.symbol_pinouts) can assign nets by geometric pin order
# and emit a netlist that is electrically legal -- ERC/DRC pass -- yet
# functionally wrong: reversed MCU power, a fuse shorted across its own
# terminals, an antenna feed tied to GND. These checks cross-read each part's
# symbol pin NAMES against the role of the net every pin lands on and fail the
# wiring commit with a precise, per-pin retry signal. All three are deliberately
# conservative -- they fire only on unambiguous contradictions -- so a
# correctly-wired design never trips them.

# Pin NAMES that denote a positive supply rail. Differential analog inputs
# (VIN+/VIN-/VINP/VINN) and bare numeric names ("0V", "5V" -- "0V" is the
# *ground* common on DC-DC modules) are intentionally excluded; only unambiguous
# supply names match, so the polarity check never trips on a correct connection.
_POS_SUPPLY_PIN_RE = re.compile(
    r"VDD(?!-)|VCC(?!-)"  # positive VDD/VCC + AVDD/DVDD/VDDA/VDDIO/VCCIO
    r"|^V(?:BAT|BUS|SYS|AA|IN|IO)$"  # exact supplies (VIN exact, not VIN-/VINP)
    r"|^V\+$|^VPLUS$",
    re.IGNORECASE,
)
# Pin NAMES that denote ground or the negative-most rail. "0V"/"0.0V" is the
# 0-volt common used by isolated DC-DC modules and is ground, not a rail.
_GND_PIN_RE = re.compile(
    r"GND|VSS"  # GND/AGND/DGND/PGND + VSS/AVSS/VSSA (substring)
    r"|^V(?:CC|DD)-$|^V-$|^VMINUS$|^VEE$|^0V$|^0\.0+V$",
    re.IGNORECASE,
)

# Negative supply net names are part of POWER_NET_PATTERNS because they must
# remain recognized as power globally, but they are not positive rails for the
# semantic polarity gate below.
_NEGATIVE_RAIL_NET_RE = re.compile(
    r"^(?:-\d+\.?\d*V|-\d+V\d+|VEE|VSS|VCC-|VDD-|VMINUS)$",
    re.IGNORECASE,
)

# Reference-designator prefixes of genuinely two-terminal parts: a 2-pin part of
# one of these classes with both pins on one net is shorted out / dead.
_TWO_TERMINAL_REF_PREFIXES = frozenset(
    {
        "R",
        "RV",
        "RT",
        "RP",
        "VR",  # resistors / pots / thermistors
        "C",  # capacitors
        "L",
        "FB",
        "FL",  # inductors / ferrite beads
        "D",
        "LED",
        "CR",
        "DZ",
        "TVS",  # diodes / LEDs / zeners / TVS
        "F",
        "FU",  # fuses
        "Y",
        "XTAL",  # 2-pin crystals / resonators
        "ANT",
        "AE",  # antennas
    }
)

_ANTENNA_REF_PREFIXES = frozenset({"ANT", "AE"})
# Antenna pin names that carry RF (must reach the feed line, never a rail/GND).
_RF_FEED_PIN_RE = re.compile(r"FEED|RF|^ANT", re.IGNORECASE)

_REF_ALPHA_RE = re.compile(r"^[A-Za-z]+")


def _ref_prefix(ref: str) -> str:
    m = _REF_ALPHA_RE.match(ref)
    return m.group(0).upper() if m else ""


def _net_is_ground(name: str) -> bool:
    s = name.lstrip("/")
    return any(p.search(s) for p in GND_NET_PATTERNS)


def _net_is_positive_rail(name: str) -> bool:
    s = name.lstrip("/")
    if _NEGATIVE_RAIL_NET_RE.fullmatch(s):
        return False
    return any(p.search(s) for p in POWER_NET_PATTERNS)


def _net_is_negative_rail(name: str) -> bool:
    return bool(_NEGATIVE_RAIL_NET_RE.fullmatch(name.lstrip("/")))


def _pin_info_by_ref(bom):
    """``({ref: {pin_number: {"name", "type"}}}, {ref: pin_count})``.

    Tolerant of unresolvable symbols (those are reported by §9.10/§9.11); such
    refs are simply absent, so the semantic checks skip them rather than
    double-reporting a missing symbol.
    """
    from .symbol_pinout import SymbolNotFoundError, lookup_pins

    info: dict[str, dict[str, dict]] = {}
    pin_count: dict[str, int] = {}
    for part in bom.parts:
        try:
            data = lookup_pins(part.symbol, all_units=True)
        except (SymbolNotFoundError, ValueError):
            continue
        info[part.ref] = {
            p["number"]: {
                "name": p.get("name") or "",
                "type": p.get("electrical_type") or "",
            }
            for p in data["pins"]
        }
        pin_count[part.ref] = len(data["pins"])
    return info, pin_count


def _nets_by_ref(bom):
    """``{ref: {pin_number: net_name}}`` over BOM.connections."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for c in bom.connections:
        for ep in c.endpoints:
            out[ep.ref][ep.pin] = c.net_name
    return out


def check_external_adc_driver_ownership(architecture, bom) -> CheckResult:
    """Check the wired graph, including model-owned parts, against external sources."""
    info, _ = _pin_info_by_ref(bom)
    parts = {part.ref: part for part in bom.parts if part.assembly}
    drivers: dict[str, set[str]] = defaultdict(set)
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            part = parts.get(endpoint.ref)
            if part is None:
                continue
            pin = info.get(endpoint.ref, {}).get(endpoint.pin, {})
            if pin.get("type") in {"output", "power_out", "open_collector", "open_emitter"}:
                drivers[connection.net_name].add(
                    f"{endpoint.ref}.{endpoint.pin} ({part.value or part.symbol}, "
                    f"{pin.get('name') or pin.get('type')})"
                )
    sources = {
        (row.connector_requirement, row.connector_port, row.net)
        for row in architecture.external_adc_contracts
    }
    rails = set(architecture.power_nets)
    for connector in architecture.requirements:
        if connector.role != "connector" or not any(
            row.kind == "external_analog_source" for row in connector.obligations
        ):
            continue
        sources.update(
            (connector.id, port, net) for port, net in connector.ports.items()
            if net not in rails and not is_power_or_ground_name(net)
        )
    bad = []
    for connector, port, net in sorted(sources):
        for driver in sorted(drivers.get(net, ())):
            bad.append(
                f"{connector}.{port} on net {net!r}: external analog source "
                f"conflicts with onboard driver {driver}"
            )
    return CheckResult(
        name="external analog driver ownership",
        ok=not bad,
        message=("external analog source nets have no onboard output driver" if not bad
                 else "external analog source shares a net with an onboard output; "
                      "remove the competing driver or reconcile the upstream interface"),
        offenders=bad,
    )


# ---------- §9.15 topology-safe offender context (KC-VKUT5H A1) ----------
#
# A bare "net X wires only REF.PIN" sentence did not let the wiring stage fix
# its dangling far sides: on KC-VKUT5H attempts 1-2 left the USB series
# resistors' far ends single even with generic series-path guidance, which
# described the shape but not the candidate destination pins. The context
# appended per offender is derived
# ONLY from the frozen BOM/architecture (deterministic, never a guess) and is
# topology-safe by construction: name similarity locates related context, it
# NEVER authorizes a merge. `HUB75_C` / `HUB75_C_5V` are the two intentional
# sides of a level translator; `USB_D_P` / `USB_D_N` are distinct differential
# lines; `UART0` / `UART1` differ by a bare numeric suffix that is never
# stripped.
#
# Signature invariant (tests/test_stage_driver_retry.py pins it): the lead
# clause's canonical {pins[0]} is the ONLY token in an offender that matches
# _offender_identity's REF.PIN / "REF pin N" pin regex; every contextual pin
# here is written "pin N of REF", which that regex cannot match. Never emit a
# dotted pin or a "<REF> pin" adjacency in the appended context.

_GENERIC_PIN_NAME_RE = re.compile(r"^(pin_?\d+|passive|unnamed)$", re.I)
_CHANNEL_PIN_RE = re.compile(r"^([AB])(\d+)$")

# The ONLY domain suffixes stripped for related-net lookup, and only one
# occurrence of one of them. Bare numeric / one-letter suffixes are never
# stripped, so UART0/UART1, LED1/LED2, USB_D_P/USB_D_N stay distinct.
_NET_DOMAIN_SUFFIXES = (
    "_5V",
    "_3V3",
    "_MCU",
    "_POWER",
    "_ESP32",
    "_ISO",
    "_LV",
    "_HV",
)


def _net_domain_base(name: str) -> str:
    u = name.upper()
    for suf in _NET_DOMAIN_SUFFIXES:
        if u.endswith(suf) and len(u) > len(suf):
            return u[: -len(suf)]
    return u


def _pin_function(info, ref: str, pin: str):
    """A non-trivial pin function for display, or None.

    Empty, numeric-only, bare-`~`, and generic Pin_N / passive names carry no
    identifying signal, so they are not reported.
    """
    nm = ((info.get(ref) or {}).get(pin) or {}).get("name") or ""
    core = nm.strip().strip("~{} ")
    if not core or core.isdigit() or _GENERIC_PIN_NAME_RE.match(core):
        return None
    return nm.strip()


def _pin_label(ref: str, pin: str, func=None) -> str:
    """Identity-safe contextual pin rendering (see the invariant above)."""
    return f"pin {pin} of {ref}" + (f" ({func})" if func else "")


def _endpoint_labels(refs, info, limit: int = 4) -> str:
    """Render up to ``limit`` (ref, pin) pairs as sorted identity-safe labels."""
    picked = sorted(set(refs))[:limit]
    return ", ".join(_pin_label(r, p, _pin_function(info, r, p)) for r, p in picked)


def _dangling_net_context(
    net: str,
    sheet: str,
    ref: str,
    pin: str,
    *,
    info,
    pin_count,
    ref_identities,
    pin_nets,
    net_endpoints,
    sheet_net_bases,
    inter_names,
) -> str:
    """Deterministic topology context for one §9.15 dangling endpoint."""
    bits: list[str] = []
    func = _pin_function(info, ref, pin)
    if func:
        bits.append(f"the wired endpoint is {_pin_label(ref, pin, func)}")

    # -- series branch: proven two-terminal part with a proven single-net other
    #    terminal (§9.17's exact pin-count invariant; anything ambiguous is
    #    omitted rather than guessed).
    if _ref_prefix(ref) in _TWO_TERMINAL_REF_PREFIXES and pin_count.get(ref) == 2:
        others = [p for p in info.get(ref, {}) if p != pin]
        other_nets = pin_nets.get((ref, others[0]), set()) if len(others) == 1 else set()
        if len(others) == 1 and len(other_nets) == 1:
            other = others[0]
            onet = next(iter(other_nets))
            dests = {(r, p) for (_s, r, p) in net_endpoints.get(onet, ()) if r != ref}
            kept_dests = set()
            rejected_dests: list[tuple[str, str, str]] = []
            for candidate_ref, candidate_pin in dests:
                candidate_func = _pin_function(info, candidate_ref, candidate_pin)
                matched = _match_known_signal_assignment(
                    ref_identities.get(candidate_ref),
                    onet,
                    candidate_func,
                )
                if matched is not None and candidate_func is not None and not matched[2]:
                    rejected_dests.append((candidate_ref, candidate_pin, matched[1][1]))
                else:
                    # Fail open when identity/function resolution is incomplete,
                    # and retain connectors/passives outside a known family.
                    kept_dests.add((candidate_ref, candidate_pin))
            other_func = _pin_function(info, ref, other)
            frag = (
                f"{ref} is a two-terminal series part whose other terminal "
                f"({_pin_label(ref, other, other_func)}) sits on net {onet!r}"
            )
            if kept_dests:
                frag += (
                    f"; candidate endpoints on that net: "
                    f"{_endpoint_labels(kept_dests, info)}. Keep each endpoint on the "
                    "side required by architecture direction and resolved pin function; "
                    "add or move the missing endpoint so both nets are complete. Do not "
                    "assume which side is source or destination"
                )
            else:
                frag += (
                    f" and {onet!r} has no proven function-compatible non-part endpoint. "
                    "Restore one compatible non-part endpoint on each side; do not assume "
                    "which side is source or destination"
                )
            frag += (
                f", keeping the two terminals of {ref} on different nets -- "
                f"never merge {onet!r} with {net!r}, and never put both "
                f"terminals of {ref} on one net (§9.17)"
            )
            if rejected_dests:
                rejected_labels = ", ".join(
                    _pin_label(r, p, _pin_function(info, r, p))
                    for r, p, _want in sorted(rejected_dests)
                )
                required = ", ".join(sorted({want for _r, _p, want in rejected_dests}))
                frag += (
                    f"; required fixed function: {required}. Rejected wrong-function "
                    f"candidate(s) {rejected_labels} cannot carry either accepted "
                    f"name variant {onet!r} or {net!r}"
                )
            bits.append(frag)

    # -- related-domain branch: same sheet, same base after stripping one
    #    explicit suffix. Reported as related context only -- the wording
    #    forbids the merge a naive reader would take from it.
    base = _net_domain_base(net)
    related = [n for n in sorted(sheet_net_bases.get((sheet, base), ())) if n != net]
    for rel in related[:4]:
        eps = sorted({(r, p) for (_s, r, p) in net_endpoints.get(rel, ())})
        frag = (
            f"related net {rel!r} on the same sheet carries "
            f"{_endpoint_labels(eps, info) if eps else 'no resolved pin'}"
        )
        # 74x245-style channel permutations are exposed deterministically:
        # an A<n> endpoint names the net its same-ref B<n> mate sits on
        # (and vice versa).
        mates = []
        for r, p in eps[:4]:
            fm = _pin_function(info, r, p)
            cm = _CHANNEL_PIN_RE.match(fm or "")
            if not cm:
                continue
            comp = f"{'B' if cm.group(1) == 'A' else 'A'}{cm.group(2)}"
            for q, pdata in (info.get(r) or {}).items():
                if q == p:
                    continue
                qname = (pdata.get("name") or "").strip().strip("~{} ")
                if _CHANNEL_PIN_RE.match(qname) and qname == comp:
                    for mnet in sorted(pin_nets.get((r, q), ())):
                        mates.append(
                            f"{_pin_label(r, p, fm)} has its channel mate "
                            f"{_pin_label(r, q, comp)} on net {mnet!r}"
                        )
        if mates:
            frag += "; " + "; ".join(sorted(set(mates))[:4])
        frag += (
            f" -- attach the missing destination on the correct side or "
            f"repair the channel assignment; do NOT merge {net!r} with "
            f"{rel!r} across the resistor/buffer/isolator/level-shifter "
            f"that separates them"
        )
        bits.append(frag)

    if inter_names:
        bits.append(
            "declared inter-sheet net names: "
            + ", ".join(inter_names[:8])
            + " -- reuse an exact one only if this signal must reach another sheet"
        )
    return "; ".join(bits)


def check_power_pin_polarity(bom) -> CheckResult:
    """§9.16 -- a supply pin's NAME must agree with the polarity of its net.

    A pin named VDD/VCC/VBAT/... wired to a ground net, or a GND/VSS/V- pin
    wired to a positive rail, is the reversed-power mistake a wiring stage makes
    when it binds pins by position instead of by name (the 8-channel DAQ board
    tied the MCU's VDD pin to GND and its VSS pin to +3V3). ERC cannot see it --
    both ends are valid power nets. Fires only when BOTH the pin name and the net
    polarity are unambiguous AND opposite, so a correctly-wired rail never trips.

    A reviewed logical supply selector may be strapped low. Its exact device
    and package evidence never exempt a real supply pin or an unknown part.
    """
    info, _ = _pin_info_by_ref(bom)
    bad: list[str] = []
    for c in bom.connections:
        net_gnd = _net_is_ground(c.net_name)
        net_pos = _net_is_positive_rail(c.net_name)
        net_negative = _net_is_negative_rail(c.net_name)
        if not (net_gnd or net_pos or net_negative):
            continue
        for ep in c.endpoints:
            pin = info.get(ep.ref, {}).get(ep.pin)
            if not pin:
                continue
            nm = pin["name"]
            pos_pin = bool(_POS_SUPPLY_PIN_RE.search(nm))
            gnd_pin = bool(_GND_PIN_RE.search(nm))
            if pos_pin == gnd_pin:  # neither, or ambiguously both -> skip
                continue
            if pos_pin and net_gnd:
                part = next((part for part in bom.parts if part.ref == ep.ref), None)
                record = _reviewed_identity_for_bom_part(part) if part is not None else None
                if record is not None and record.port_pins.get("external_vcc_select") == ep.pin:
                    continue  # manufacturer-defined logic-low selector, not a supply input
                if record is not None and record.family == "nrf52840":
                    from kicraft.design.reviewed_beacon import grounded_unused_vbus

                    if grounded_unused_vbus(part, ep.pin, bom):
                        continue  # Nordic configuration 6 deliberately grounds unused USB VBUS
                bad.append(
                    f"{ep.ref}.{ep.pin} (pin {nm!r}, a positive supply) is wired to "
                    f"ground net {c.net_name!r} -- power pins look reversed"
                )
            elif pos_pin and net_negative:
                bad.append(
                    f"{ep.ref}.{ep.pin} (pin {nm!r}, a positive supply) is wired to "
                    f"negative rail {c.net_name!r} -- power pins look reversed"
                )
            elif gnd_pin and net_pos:
                bad.append(
                    f"{ep.ref}.{ep.pin} (pin {nm!r}, a ground/negative pin) is wired to "
                    f"positive rail {c.net_name!r} -- power pins look reversed"
                )
    return CheckResult(
        name="9.16 power pin polarity",
        ok=not bad,
        message=(
            "supply pins agree with net polarity"
            if not bad
            else f"{len(bad)} supply pin(s) on the wrong-polarity net"
        ),
        offenders=bad,
    )


# ---------- §9.31 repeated-block coverage ----------

# Prefixes where an electrically-inert duplicate is essentially never
# intentional: connectors and human-interface parts. IC prefixes (U) are
# excluded on purpose -- an unused half of a dual op-amp is a legitimate spare.
_COVERAGE_REF_PREFIXES = frozenset({"J", "SW", "K", "LED", "D", "RV", "BT"})


def check_repeated_block_coverage(bom) -> CheckResult:
    """§9.31 — every instance of a repeated connector/HMI part must be wired.

    A brief that asks for N identical channels gets N identical parts; when
    only one is wired and the rest have every pin NC, the board silently ships
    with (N-1) dead channels (the four-jack audio buffer shipped fab-ready
    with 3 of 4 jacks electrically inert, batch 2026-07-17 run_28). ERC and
    §9.9 cannot see it: the NC declarations make the sheet "clean". Flag any
    part that (a) shares symbol+value+footprint with a WIRED sibling, and
    (b) itself has zero wired pins.
    """
    nets = _nets_by_ref(bom)
    groups: dict[tuple, list] = defaultdict(list)
    for part in bom.parts:
        if _ref_prefix(part.ref) not in _COVERAGE_REF_PREFIXES:
            continue
        groups[(part.symbol, part.value, part.footprint)].append(part)
    bad: list[str] = []
    for key, members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(members) < 2:
            continue
        wired = [p for p in members if len(nets.get(p.ref, {})) >= 2]
        if not wired:
            continue  # the whole group is unwired -> §9.9/§9.11 territory
        for p in members:
            if not nets.get(p.ref):
                bad.append(
                    f"{p.ref} ({p.symbol} {p.value or ''}): no pin is wired "
                    f"while identical sibling(s) "
                    f"{', '.join(w.ref for w in wired)} are -- a declared "
                    f"channel is electrically inert (wire it or remove it "
                    f"from the BOM; declaring its pins NC hides, not fixes, "
                    f"the missing channel)"
                )
    return CheckResult(
        name="9.31 repeated-block coverage",
        ok=not bad,
        message=(
            "every repeated connector/HMI instance is wired"
            if not bad
            else f"{len(bad)} repeated part(s) electrically inert"
        ),
        offenders=bad,
    )


# ---------- §9.32 regulator feedback divider ----------

# Feedback reference voltages for common adjustable regulators, keyed by MPN
# prefix (longest match wins). Only families we are SURE of are listed -- a
# missing entry means "not checked", never a guess. (The judge model
# hallucinated 0.8 V for the TPS5430's 1.221 V reference and wrongly failed a
# correct 3.3 V design in the 2026-07-17 batch -- this table is the antidote.)
_REGULATOR_VREF: dict[str, float] = {
    "TPS5430": 1.221,
    "TPS54331": 0.8,
    "TPS54231": 0.8,
    "TPS54160": 0.8,
    "TPS562": 0.768,
    "LM2596": 1.23,
    "LM2576": 1.23,
    "LM2675": 1.21,
    "MP1584": 0.8,
    "MP2315": 0.811,
    "XL4015": 1.25,
    "MT3608": 0.6,
}

_GND_NET_NAMES = frozenset({"GND", "AGND", "PGND", "DGND", "0V", "GNDA"})

_R_VALUE_RE = re.compile(
    r"^(\d+(?:\.\d+)?)\s*([kKmMrR]?)(?:\s*(?:Ω|ohm|Ohm|OHM))?(?=$|[\s,])"
)
_R_INFIX_RE = re.compile(r"^(\d+)([kKmMrR])(\d+)(?=$|[\s,])")  # 4k7 style
# '3V3' / '1V25' (digits around V) or '3.3V' / '12V' / '+5V' (decimal + V).
_NET_VOLTAGE_RE = re.compile(
    r"(?:^|[^0-9.])(\d{1,2})V(\d{1,2})?(?:$|[^0-9])"
    r"|(?:^|[^0-9])(\d{1,2}(?:\.\d{1,2})?)V(?:$|[^0-9])"
)

# EIA/KiCad convention: lowercase m is milli (a 100m current-sense shunt),
# uppercase M is mega. Milli-ohm parts can never form a sane feedback divider,
# but mis-reading one as 10^8 ohms picks WRONG dividers.
_R_SCALE = {"k": 1e3, "K": 1e3, "m": 1e-3, "M": 1e6, "r": 1.0, "R": 1.0, "": 1.0}


def _resistance_ohms(value: str) -> float | None:
    """Parse an unambiguous leading resistance; only a separated suffix may follow."""
    s = (value or "").strip()
    m = _R_INFIX_RE.match(s)
    if m:
        whole, mult, frac = m.groups()
        base = float(f"{whole}.{frac}")
    else:
        m2 = _R_VALUE_RE.match(s)
        if not m2:
            return None
        base = float(m2.group(1))
        mult = m2.group(2)
    ohms = base * _R_SCALE[mult]
    return ohms if ohms > 0 else None


def check_typed_led_current_paths(architecture, bom) -> CheckResult:
    """§9.36 — simple typed passive LED channels need forward bias and a limiter.

    Trace only resistors and explicit net scope. Unrelated LEDs, negative-rail
    indicators and active current-driver circuits are not inferred from labels.
    """
    requirements = [
        row
        for row in architecture.requirements
        if row.family in {"led-current-resistor", "status-led"}
    ]
    if not requirements:
        return CheckResult("9.36 typed LED current paths", True)
    global_nets = {
        "GND",
        *architecture.power_nets,
        *(n.name for n in architecture.inter_sheet_nets),
    }

    def scoped(sheet, net):
        return ("" if net in global_nets else sheet, net)

    nets = _nets_by_ref(bom)
    graph = defaultdict(list)
    for part in bom.parts:
        if part.symbol not in {"Device:R", "Device:R_Small"}:
            continue
        pins = nets.get(part.ref, {})
        if "1" not in pins or "2" not in pins:
            continue
        left, right = (scoped(part.sheet, pins[pin]) for pin in ("1", "2"))
        positive = _resistance_ohms(part.value) is not None
        graph[left].append((right, positive))
        graph[right].append((left, positive))

    def reachable(start, without_limiter=False):
        seen, pending = {start}, [start]
        while pending:
            for other, positive in graph.get(pending.pop(), ()):
                if other not in seen and not (without_limiter and positive):
                    seen.add(other)
                    pending.append(other)
        return seen

    info, _ = _pin_info_by_ref(bom)
    bad = []
    for requirement in requirements:
        ground = requirement.ports.get("gnd")
        if not ground:
            continue
        ground_key = scoped(requirement.sheet, ground)
        supply_names = set(architecture.power_nets) | {requirement.ports.get("vdd", "")}
        supplies = {
            scoped(requirement.sheet, net)
            for net in supply_names
            if net and _net_is_positive_rail(net)
        }
        drives = {
            scoped(requirement.sheet, net)
            for key, net in requirement.ports.items()
            if not _net_is_negative_rail(net)
            and (key == "drive" or (net != ground and net not in supply_names))
        }
        for part in bom.parts:
            if part.sheet != requirement.sheet or not part.symbol.startswith("Device:LED"):
                continue
            terminals = {
                pin["name"]: number
                for number, pin in info.get(part.ref, {}).items()
                if pin["name"] in {"A", "K"}
            }
            pins = nets.get(part.ref, {})
            if len(terminals) != 2 or any(number not in pins for number in terminals.values()):
                continue  # Pin existence/coverage own unresolved terminal evidence.
            anode, cathode = (scoped(part.sheet, pins[terminals[name]]) for name in ("A", "K"))
            a_reach, k_reach = reachable(anode), reachable(cathode)
            source = bool(a_reach & drives) and ground_key in k_reach
            sink = bool(k_reach & drives) and bool(a_reach & supplies)
            reversed_path = (bool(k_reach & drives) and ground_key in a_reach) or (
                bool(a_reach & drives) and bool(k_reach & supplies)
            )
            identity = f"{part.ref}.{terminals['A']} (A), {part.ref}.{terminals['K']} (K)"
            if reversed_path and not (source or sink):
                bad.append(
                    f"{identity} on sheet {part.sheet!r}: reversed LED in "
                    f"{requirement.id!r}; positive current must enter A and leave K"
                )
            elif source or sink:
                a_unlimited = reachable(anode, without_limiter=True)
                k_unlimited = reachable(cathode, without_limiter=True)
                bypass = (bool(a_unlimited & drives) and ground_key in k_unlimited) or (
                    bool(k_unlimited & drives) and bool(a_unlimited & supplies)
                )
                if bypass:
                    bad.append(
                        f"{identity} on sheet {part.sheet!r}: {requirement.id!r} has "
                        "a drive path without a proven positive series resistance; "
                        "0-ohm links and unknown values do not establish current limiting"
                    )
    return CheckResult(
        "9.36 typed LED current paths",
        not bad,
        "typed passive LED paths agree with polarity and current limiting"
        if not bad
        else f"{len(bad)} invalid typed LED path(s)",
        bad,
    )


def _net_voltage(net_name: str) -> float | None:
    """Parse a rail voltage out of a net name ('3V3', '1V25', '+5V',
    'VOUT_12.5V'). Returns None rather than a wrong number on anything
    ambiguous."""
    m = _NET_VOLTAGE_RE.search((net_name or "").upper())
    if not m:
        return None
    if m.group(1) is not None:
        whole, frac = m.group(1), m.group(2)
        return float(f"{whole}.{frac}") if frac else float(whole)
    return float(m.group(3))


def regulator_vout_facts(parts: list[dict], connections: list[dict]) -> list[dict]:
    """Deterministic Vout computation for known adjustable regulators.

    Dict-based so both the §9.32 gate and the eval digest can call it (the
    latter reads raw state.json). For each part whose MPN matches
    ``_REGULATOR_VREF``, locate the classic divider -- a mid net joining one
    regulator pin, resistor A (other pin on a non-ground rail net) and
    resistor B (other pin on ground) -- and compute
    ``vout = vref * (1 + Ra/Rb)``. Returns one fact dict per UNAMBIGUOUS
    divider found: {ref, mpn, vref, r_top_ref, r_top, r_bot_ref, r_bot,
    vout, rail_net, rail_v, ok}; ok is None when the rail net names no
    parseable target voltage. Ambiguous or unrecognized topologies produce
    no fact (never a guess).
    """
    nets: dict[str, dict[str, str]] = defaultdict(dict)
    for c in connections:
        for ep in c.get("endpoints") or []:
            nets[str(ep.get("ref"))][str(ep.get("pin"))] = str(c.get("net_name"))
    r_ohms = {
        str(p.get("ref")): _resistance_ohms(str(p.get("value") or ""))
        for p in parts
        if str(p.get("ref", "")).startswith("R")
    }
    facts: list[dict] = []
    for p in parts:
        mpn = str(p.get("mpn") or p.get("value") or "").upper()
        vref = next(
            (
                v
                for prefix, v in sorted(_REGULATOR_VREF.items(), key=lambda kv: -len(kv[0]))
                if mpn.startswith(prefix)
            ),
            None,
        )
        if vref is None:
            continue
        ref = str(p.get("ref"))
        reg_nets = set(nets.get(ref, {}).values())
        candidates: list[dict] = []
        for mid in sorted(reg_nets):
            if mid.upper() in _GND_NET_NAMES:
                continue
            # Resistors with one pin on the mid net.
            on_mid = [r for r, pins in nets.items() if r in r_ohms and mid in pins.values()]
            for r_top in on_mid:
                for r_bot in on_mid:
                    if r_top == r_bot:
                        continue
                    if r_ohms.get(r_top) is None or r_ohms.get(r_bot) is None:
                        continue
                    top_other = [n for pin, n in nets[r_top].items() if n != mid]
                    bot_other = [n for pin, n in nets[r_bot].items() if n != mid]
                    if len(top_other) != 1 or len(bot_other) != 1:
                        continue
                    if bot_other[0].upper() not in _GND_NET_NAMES:
                        continue
                    if top_other[0].upper() in _GND_NET_NAMES:
                        continue
                    rail = top_other[0]
                    vout = vref * (1.0 + r_ohms[r_top] / r_ohms[r_bot])
                    candidates.append(
                        {
                            "ref": ref,
                            "mpn": str(p.get("mpn") or ""),
                            "vref": vref,
                            "r_top_ref": r_top,
                            "r_top": r_ohms[r_top],
                            "r_bot_ref": r_bot,
                            "r_bot": r_ohms[r_bot],
                            "vout": round(vout, 3),
                            "rail_net": rail,
                            "rail_v": _net_voltage(rail),
                        }
                    )
        if len(candidates) != 1:
            continue  # none found, or ambiguous -- never guess
        fact = candidates[0]
        fact["ok"] = (
            None
            if fact["rail_v"] is None
            else abs(fact["vout"] - fact["rail_v"]) <= 0.10 * fact["rail_v"]
        )
        facts.append(fact)
    return facts


def check_regulator_feedback_vout(bom) -> CheckResult:
    """§9.32 — an adjustable regulator's feedback divider must produce the
    rail its output net names. Deterministic: known Vref x the wired divider.
    Only flags an UNAMBIGUOUS divider whose computed Vout misses a parseable
    rail-net voltage by >10% -- everything uncertain passes silently."""
    parts = [{"ref": p.ref, "mpn": getattr(p, "mpn", None), "value": p.value} for p in bom.parts]
    connections = [
        {
            "net_name": c.net_name,
            "endpoints": [{"ref": ep.ref, "pin": ep.pin} for ep in c.endpoints],
        }
        for c in bom.connections
    ]
    facts = regulator_vout_facts(parts, connections)
    bad = [
        f"{f['ref']} ({f['mpn']}, Vref {f['vref']}V): divider "
        f"{f['r_top_ref']}/{f['r_bot_ref']} = "
        f"{f['r_top']:.0f}/{f['r_bot']:.0f} ohm gives "
        f"Vout {f['vout']}V but the output net {f['rail_net']!r} names "
        f"{f['rail_v']}V -- fix the divider (R_top ~= "
        f"{f['r_bot'] * (f['rail_v'] / f['vref'] - 1.0):.0f} ohm for "
        f"{f['rail_v']}V)"
        for f in facts
        if f["ok"] is False
    ]
    return CheckResult(
        name="9.32 regulator feedback divider",
        ok=not bad,
        message=(
            "feedback dividers match their named rails"
            if not bad
            else f"{len(bad)} regulator divider(s) produce the wrong voltage"
        ),
        offenders=bad,
    )


def check_two_terminal_self_short(bom) -> CheckResult:
    """§9.17 -- a two-terminal part with both pins on one net is shorted out.

    A fuse, resistor, inductor, diode, or antenna whose two terminals land on
    the SAME net does nothing (the +/-12V board wired both ends of its input
    fuse AND its reverse-polarity diode across VIN, silently disabling all input
    protection). ERC passes because the net is otherwise valid. Only 2-pin parts
    of known two-terminal classes are considered, and only when BOTH pins are
    actually wired (a pin in no_connect_pins is not a short).
    """
    _, pin_count = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    for part in bom.parts:
        if pin_count.get(part.ref) != 2:
            continue
        if _ref_prefix(part.ref) not in _TWO_TERMINAL_REF_PREFIXES:
            continue
        wired = nets.get(part.ref, {})
        if len(wired) == 2 and len(set(wired.values())) == 1:
            bad.append(
                f"{part.ref} ({part.symbol}) has both terminals on net "
                f"{next(iter(set(wired.values())))!r} -- the part is shorted out "
                f"and does nothing"
            )
    return CheckResult(
        name="9.17 two-terminal self-short",
        ok=not bad,
        message=(
            "no two-terminal part shorts itself"
            if not bad
            else f"{len(bad)} two-terminal part(s) shorted across a single net"
        ),
        offenders=bad,
    )


def check_rf_feed_isolation(bom) -> CheckResult:
    """§9.18 -- an antenna's RF feed pin must not be tied to a rail or ground.

    A chip/PCB antenna whose feed pin lands on GND (or a power rail) cannot
    radiate (the nRF52 beacon shorted its antenna feed net to GND, so the
    radio's output never reached the antenna). ERC sees only a valid GND
    connection. Checks parts with an antenna refdes whose feed/RF-named pin sits
    on a ground or positive-rail net.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    for part in bom.parts:
        if _ref_prefix(part.ref) not in _ANTENNA_REF_PREFIXES:
            continue
        for num, pin in info.get(part.ref, {}).items():
            if not _RF_FEED_PIN_RE.search(pin["name"]):
                continue
            net = nets.get(part.ref, {}).get(num)
            if net and (_net_is_ground(net) or _net_is_positive_rail(net)):
                bad.append(
                    f"{part.ref}.{num} (antenna feed pin {pin['name']!r}) is tied to "
                    f"{net!r} -- the antenna cannot radiate"
                )
    return CheckResult(
        name="9.18 rf feed isolation",
        ok=not bad,
        message=(
            "antenna feed pins reach the RF line"
            if not bad
            else f"{len(bad)} antenna feed pin(s) tied to a rail/ground"
        ),
        offenders=bad,
    )


# ---------- §9.19 single net per pin (Layer 2) ----------


def check_single_net_per_pin(bom) -> CheckResult:
    """§9.19 -- every part pin belongs to exactly one net.

    A pin (ref, number) listed in two NetConnections with DIFFERENT net_names
    shorts those nets together -- an ERC/DRC-invisible defect, because the
    emitter merges the two labels into one valid net. This is the wiring stage's
    most common functional short: the DRV8833 VM pin on both VBAT and VCP_VM
    (shorting the motor rail and removing the charge-pump cap); the nRF52
    matching cap pin on both ANT_FEED and GND (grounding the antenna); the CH224K
    zener pin on both VBUS and GND. A net_name repeated across sheets (an
    inter-sheet net wired on each side) is fine -- only DISTINCT names on one pin
    short, and a pin is only ever on one sheet, so >1 distinct name is always
    wrong.
    """
    nets_for_pin: dict[tuple[str, str], set[str]] = defaultdict(set)
    for c in bom.connections:
        for ep in c.endpoints:
            nets_for_pin[(ep.ref, ep.pin)].add(c.net_name)
    bad = [
        f"{ref}.{pin} is wired to {len(names)} different nets "
        f"({', '.join(sorted(names))}) -- this shorts them together"
        for (ref, pin), names in sorted(nets_for_pin.items())
        if len(names) > 1
    ]
    return CheckResult(
        name="9.19 single net per pin",
        ok=not bad,
        message=(
            "every pin belongs to one net"
            if not bad
            else f"{len(bad)} pin(s) wired to multiple nets (shorted)"
        ),
        offenders=bad,
    )


# ---------- §9.20 part-family wiring contracts (Layer 2) ----------
#
# A datasheet-keyed rulebook that asserts pin ROLES by name for the single net a
# pin lands on -- catching a functional pin bound to the wrong (but single) net,
# which §9.16 (cross-polarity) and §9.19 (multi-net short) do not see (e.g. a
# flash VCC scrambled onto a data net, or a CAN transceiver's RS pin strapped to
# the rail = standby). Each contract matches a part by a regex over
# "<symbol> <value>" and lists (pin-name regex, role). Conservative: a pin not in
# connections (no_connect) is skipped, and the net-class tests accept any
# power-ish / ground-ish *name* (not just canonical rails), so a filtered or
# locally-named rail never trips it. Append-only -- add a family by adding a row.

_PWR_NET_TOKENS = (
    "VDD",
    "VCC",
    "VBAT",
    "VBUS",
    "VSYS",
    "VIN",
    "VOUT",
    "VREG",
    "VPP",
    "3V3",
    "5V",
    "1V8",
    "2V5",
    "12V",
)


def _net_looks_power(name: str) -> bool:
    s = name.lstrip("/").upper()
    return s.startswith("+") or _net_is_positive_rail(name) or any(t in s for t in _PWR_NET_TOKENS)


def _net_looks_ground(name: str) -> bool:
    s = name.lstrip("/").upper()
    return _net_is_ground(name) or "GND" in s or s in ("VSS", "0V")


@dataclass(frozen=True)
class _FamilyContract:
    name: str
    match: re.Pattern
    rules: tuple  # ((pin-name re.Pattern, role:str), ...)


# Roles: "rail" (must be on a supply), "ground" (must be on ground), "signal"
# (data/clock/CS line -- must NOT be on a rail or ground), "not_rail" (must NOT
# be on a positive rail; e.g. CAN RS high = standby).
_FAMILY_CONTRACTS: tuple[_FamilyContract, ...] = (
    _FamilyContract(
        name="spi_flash",
        match=re.compile(r"w25q|gd25|mx25|en25|s25fl|is25|at25q", re.I),
        rules=(
            (re.compile(r"^~?\{?VCC\}?~?$|^VDD$", re.I), "rail"),
            (re.compile(r"^GND$|^VSS$", re.I), "ground"),
            # IO0/IO1 (DI/DO), CLK and CS are data/clock/select in BOTH SPI and
            # QSPI modes; WP/HOLD (IO2/IO3) are excluded -- they are legitimately
            # tied to VCC in plain SPI mode.
            (
                re.compile(r"(^|[^0-9])IO[01]([^0-9]|$)|^DI$|^DO$|/IO[01]$|^CLK$|^SCK$|CS", re.I),
                "signal",
            ),
        ),
    ),
    _FamilyContract(
        name="can_transceiver",
        match=re.compile(r"sn65hvd|mcp255\d|tja10|65hvd2", re.I),
        rules=(
            (re.compile(r"^VCC$|^VDD$", re.I), "rail"),
            (re.compile(r"^GND$", re.I), "ground"),
            (re.compile(r"^RS$|^STB$|^/STB$|^S$", re.I), "not_rail"),
        ),
    ),
)


# Known SIGNAL nets whose functional pin is fixed by silicon, not by design
# choice (KC-VKUT5H A2). The frozen candidates of that board bound native USB
# D+/D- to arbitrary GPIOs (IO11/IO12, later IO13/IO14): §9.15 can be cleared
# by moving those same wrong endpoints across the series resistors, so only a
# deterministic function-level gate prevents a §9.15-clean but non-functional
# commit. Rules are name-based (never physical pin numbers), so a symbol with
# different numbering but correct function names still passes.
@dataclass(frozen=True)
class _SignalAssignment:
    name: str
    family: re.Pattern  # matches "<symbol> <value>"
    signals: tuple  # ((net-name re.Pattern, required pin-function substring, role), ...)


_USB_DOMAIN_SUFFIX = r"(?:[-_]?(?:5V|3V3|MCU|POWER|ESP32|ISO|LV|HV))?"
# (family regex, D- pin function, D+ pin function); case-insensitive. These
# reviewed families are factory-native-programmable over their own USB pair.
_NATIVE_USB_FAMILIES: tuple[tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"esp32[-_ ]?s3", re.I), "IO19", "IO20"),
    (re.compile(r"esp32[-_ ]?c3", re.I), "IO18", "IO19"),
    (re.compile(r"rp2040", re.I), "USB_DM", "USB_DP"),
)
_KNOWN_SIGNAL_ASSIGNMENTS: tuple[_SignalAssignment, ...] = tuple(
    _SignalAssignment(
        name=f"{re.sub(r'[^a-z0-9]', '', family.pattern.lower())}_native_usb",
        family=family,
        signals=(
            # Exact differential forms with ONE optional known domain suffix;
            # no loose substring matching (USB_P, USBD, USB_DPH are not D+).
            (re.compile(rf"^USB_D(?:\+|_?P){_USB_DOMAIN_SUFFIX}$", re.I), dp_pin, "D+"),
            (re.compile(rf"^USB_D(?:-|_?[NM]){_USB_DOMAIN_SUFFIX}$", re.I), dm_pin, "D-"),
        ),
    )
    for family, dm_pin, dp_pin in _NATIVE_USB_FAMILIES
)


def _match_known_signal_assignment(
    part_identity: str | None,
    net_name: str,
    pin_function: str | None,
) -> tuple[_SignalAssignment, tuple, bool] | None:
    """Return the fixed-signal rule matching ``part_identity``/``net_name``.

    The boolean reports whether the resolved pin function satisfies the rule.
    Missing identity or function information fails open at the caller.
    """
    if not part_identity:
        return None
    for assignment in _KNOWN_SIGNAL_ASSIGNMENTS:
        if not assignment.family.search(part_identity):
            continue
        for signal in assignment.signals:
            sig_re, want, _role = signal
            if sig_re.match(net_name):
                satisfies = pin_function is not None and want in pin_function.upper()
                return assignment, signal, satisfies
    return None


def _check_known_signal_assignments(part, info, nets) -> list[str]:
    """One _SignalAssignment pass for a single part (called from §9.20).

    Fires only when the net name unambiguously denotes the fixed-function
    signal AND the pin's resolvable function contradicts it; an unresolvable
    symbol, a missing USB-named net, or an ambiguous name fails open."""
    ident = f"{part.symbol} {part.value}"
    bad: list[str] = []
    pins = info.get(part.ref) or {}
    wired = nets.get(part.ref, {})
    for num, net in sorted(wired.items()):
        nm = (pins.get(num) or {}).get("name") or ""
        matched = _match_known_signal_assignment(ident, net, nm or None)
        if matched is None:
            continue
        assignment, signal, satisfies = matched
        sig_re, want, role = signal
        if satisfies or not nm.strip():
            continue
        # Name the concrete target so the correction is a move, not a
        # search: resolve the wanted function on THIS part's loaded symbol.
        # Only act on a unique match; report the target pin's current net.
        hits = sorted(q for q, pdata in pins.items() if want in (pdata.get("name") or "").upper())
        action = (
            f"Move this net's endpoint onto the pin whose function contains {want!r} "
            f"(native USB {role})"
        )
        target = ""
        if len(hits) == 1:
            q = hits[0]
            target = f" -- the correct endpoint is {_pin_label(part.ref, q, pins[q]['name'])}"
            cur = wired.get(q)
            if cur and cur != net:
                current_match = _match_known_signal_assignment(ident, cur, pins[q]["name"])
                if current_match is not None and current_match[1][0] is sig_re:
                    action = (
                        f"Keep the uniquely resolved required-function endpoint ({want}) "
                        f"on its existing USB net {cur!r}; remove "
                        f"{_pin_label(part.ref, num, nm)} from every accepted name "
                        f"for native USB {role}; do not merge {net!r} "
                        f"with {cur!r}; keep any proven series-part terminals on "
                        f"different nets. Connect the removed {nm!r} pin to a separately "
                        "named functional net only if another real endpoint requires "
                        "that function; otherwise mark it no_connect"
                    )
                    target += f", currently on accepted {role} net {cur!r}"
                else:
                    target += f", currently on net {cur!r} (swap the two)"
        bad.append(
            f"[{assignment.name}] {net!r} is a native USB "
            f"{role} data line (fixed silicon function), but it is wired "
            f"to {_pin_label(part.ref, num, nm)}. {action}{target}; "
            "do not substitute other GPIOs"
        )
    return bad


def check_family_wiring_contracts(bom) -> CheckResult:
    """§9.20 -- datasheet pin-role contracts for known part families.

    See the module comment above _FAMILY_CONTRACTS. Fires only on a wired pin
    that a family's datasheet says must (not) be on a rail/ground and is bound to
    a clearly-wrong net; correct and filtered rails pass. Also evaluates the
    fixed-function signal assignments (_KNOWN_SIGNAL_ASSIGNMENTS): a net that
    unambiguously names a silicon-fixed pin function (ESP32-S3 native USB
    D+/D-) must reach that exact functional pin.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    for part in bom.parts:
        bad.extend(_check_known_signal_assignments(part, info, nets))
    for part in bom.parts:
        ident = f"{part.symbol} {part.value}"
        for contract in _FAMILY_CONTRACTS:
            if not contract.match.search(ident):
                continue
            wired = nets.get(part.ref, {})
            for num, pdata in info.get(part.ref, {}).items():
                nm = pdata["name"]
                net = wired.get(num)
                if net is None:
                    continue
                for rule_re, role in contract.rules:
                    if not rule_re.search(nm):
                        continue
                    problem = None
                    if role == "rail" and not _net_looks_power(net):
                        problem = "must be on a supply rail"
                    elif role == "ground" and not _net_looks_ground(net):
                        problem = "must be on ground"
                    elif role == "signal" and (_net_is_ground(net) or _net_is_positive_rail(net)):
                        problem = "is a data/clock/CS line but sits on power/ground"
                    elif role == "not_rail" and _net_is_positive_rail(net):
                        problem = "must not be on a positive rail (that selects standby/wrong mode)"
                    if problem:
                        bad.append(
                            f"[{contract.name}] {part.ref}.{num} (pin {nm!r}) {problem} "
                            f"-- wired to {net!r}"
                        )
                    break  # one rule per pin
    return CheckResult(
        name="9.20 part-family wiring contracts",
        ok=not bad,
        message=(
            "family pin roles satisfied"
            if not bad
            else f"{len(bad)} pin(s) violate a part-family wiring contract"
        ),
        offenders=bad,
    )


# ---------- §9.37 reviewed electrical realization ----------
#
# These checks intentionally consume only typed architecture claims, direct
# component terminals, and manufacturer-reviewed device facts.  A net name,
# a capacitor on a nearby net, or graph reachability through a control pin is
# not evidence that energy can reach a load.

_CAP_VALUE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(p|n|u|µ|m)?(f|farad(?:s)?)?(?=$|[\s,])", re.I)
_INDUCTANCE_VALUE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(n|u|µ|m)?h(?=$|[\s,])", re.I)
_CAP_SCALE = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0}
_INDUCTANCE_SCALE = {"n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0}


def _capacitance_farads(value: str) -> float | None:
    """Parse an explicitly unit-bearing capacitor value, never guessing units."""
    match = _CAP_VALUE_RE.match((value or "").strip())
    if match is None:
        return None
    magnitude, prefix, unit = match.groups()
    if prefix is None and unit is None:
        return None
    capacitance = float(magnitude) * _CAP_SCALE[(prefix or "").lower()]
    return capacitance if capacitance > 0 else None


def _inductance_henries(value: str) -> float | None:
    """Parse a typed inductance value; bare ``510`` is intentionally unknown."""
    match = _INDUCTANCE_VALUE_RE.match((value or "").strip())
    if match is None:
        return None
    magnitude, prefix = match.groups()
    return float(magnitude) * _INDUCTANCE_SCALE[(prefix or "").lower()]


def _reviewed_fact_for_part(part) -> dict | None:
    """Return one exact reviewed identity; never infer one from a substring."""
    from kicraft.design.part_identity import reviewed_part

    identity = str(getattr(part, "mpn", None) or part.value or "").strip()
    if not identity:
        return None
    record = reviewed_part(identity)
    return vars(record) if record is not None else None


def _fact_number(fact: dict, *keys: str) -> float | None:
    for key in keys:
        value = fact.get(key)
        if isinstance(value, bool):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed == parsed and parsed not in (float("inf"), float("-inf")):
            return parsed
    return None


def _fact_pin_name(fact: dict, key: str) -> str | None:
    pins = fact.get("pins") or fact.get("port_pins") or {}
    value = pins.get(key) if isinstance(pins, dict) else None
    if value is None:
        aliases = {"vin": "input", "ph": "switch"}
        value = pins.get(aliases[key]) if isinstance(pins, dict) and key in aliases else None
    if value is None:
        value = fact.get(f"{key}_pin")
    return str(value).upper() if value is not None else None


# A reviewed record names its voltage input consistently, not identically: the
# port key may be `vin`/`input`, and a converter's return-referenced input is
# `input_positive`. The limits carry the same three spellings.
_INPUT_PORT_KEYS = ("vin", "input", "input_positive")
_INPUT_MIN_KEYS = ("vin_min_v", "input_min_v", "input_voltage_min_v")
_INPUT_MAX_KEYS = ("vin_max_v", "input_max_v", "input_voltage_max_v")


def _fact_input_pin_name(fact: dict) -> str | None:
    """The reviewed record's voltage-input pin, under any published spelling."""
    for key in _INPUT_PORT_KEYS:
        name = _fact_pin_name(fact, key)
        if name:
            return name
    return None


def _reviewed_name(fact: dict) -> str | None:
    """The reviewed record's own identity, for stage feedback that names the device."""
    return fact.get("identity") or fact.get("mpn")


def _pin_number_named(info: dict, ref: str, pin_name: str) -> str | None:
    pins = info.get(ref) or {}
    if pin_name in pins:
        return pin_name
    hits = [number for number, pin in pins.items() if pin["name"].upper() == pin_name]
    return hits[0] if len(hits) == 1 else None


def _two_terminal_part_nets(part, nets) -> tuple[str, str] | None:
    wired = list((nets.get(part.ref) or {}).values())
    return (wired[0], wired[1]) if len(wired) == 2 and wired[0] != wired[1] else None


def _reviewed_catch_diode_defects(part, fact, bom, info, nets) -> list[str]:
    """Prove the actual rectifier terminals and reviewed ratings, not recipe provenance."""
    support = (fact.get("support_network") or {}).get("catch_diode")
    if not isinstance(support, dict):
        return []
    device_pins = info.get(part.ref) or {}
    pin_nets = nets.get(part.ref) or {}

    def device_net(terminal: str) -> str | None:
        name = str(support.get(f"{terminal}_pin") or "")
        if not name:
            return None
        if name in device_pins:
            return pin_nets.get(name)
        pins = _pins_named(info, part.ref, name)
        if not pins:
            return None
        net = pin_nets.get(pins[0])
        if net and all(pin_nets.get(pin) == net for pin in pins):
            return net
        return None

    terminals = {terminal: device_net(terminal) for terminal in ("anode", "cathode")}
    if not all(terminals.values()) or terminals["anode"] == terminals["cathode"]:
        return [
            f"E_CATCH_DIODE_SUPPORT {part.ref}: required rectifier endpoints "
            "must resolve to distinct nets with all matching device pins connected"
        ]
    minimum_current = _fact_number(support, "minimum_forward_current_a")
    minimum_voltage = _fact_number(support, "minimum_reverse_voltage_v")
    for diode in bom.parts:
        if _ref_prefix(diode.ref) != "D":
            continue
        diode_nets = nets.get(diode.ref) or {}
        cathodes = _pins_named(info, diode.ref, "K") + _pins_named(info, diode.ref, "C")
        if (len(cathodes) != 1 or diode_nets.get(cathodes[0]) != terminals["cathode"]
                or diode_nets.get(_pin_number_named(info, diode.ref, "A")) != terminals["anode"]):
            continue
        if minimum_current is not None or minimum_voltage is not None:
            diode_fact = _reviewed_fact_for_part(diode)
            if diode_fact is None or diode_fact.get("family") != "schottky-diode":
                continue
            limits = diode_fact.get("operating_limits") or {}
            current = _fact_number(limits, "forward_current_a")
            voltage = _fact_number(limits, "reverse_voltage_v")
            if minimum_current is not None and (
                current is None or current < minimum_current
            ):
                continue
            if minimum_voltage is not None and (
                voltage is None or voltage < minimum_voltage
            ):
                continue
        return []
    return [
        f"E_CATCH_DIODE_SUPPORT {part.ref}: needs a correctly oriented rectifier "
        f"with anode at {terminals['anode']!r}, cathode at {terminals['cathode']!r}"
        + (
            f", reviewed forward current >= {minimum_current:g}A"
            if minimum_current is not None else ""
        )
        + (
            f", reviewed reverse voltage >= {minimum_voltage:g}V"
            if minimum_voltage is not None else ""
        )
    ]


def check_reviewed_device_support_networks(bom) -> CheckResult:
    """§9.37 — prove direct mandatory support networks for reviewed devices.

    Bootstrap capacitance and required rectifier topology are checked against
    the device's manufacturer-backed support record. Compiler ownership is not
    evidence that these actual parts, ratings, or connections are correct.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    for driver in bom.parts:
        if getattr(driver, "recipe_id", None) != "drv8833-dual-motor@7" or getattr(driver, "recipe_role", None) != "driver":
            continue
        pins = nets.get(driver.ref, {})
        vm, ground = pins.get("12"), pins.get("13")
        owned = {
            getattr(part, "recipe_role", None): part for part in bom.parts
            if getattr(part, "recipe_id", None) == driver.recipe_id
            and getattr(part, "recipe_instance", None) == driver.recipe_instance
        }
        for role, identity, minimum_voltage in (
            ("vm_bulk", "ucm1e101mcl1gs", 9.2),
            ("vm_decoupling", "cl10b104ko8nnnc", 9.2),
            ("vm_ceramic", "emk316bb7226ml-t", 9.2),
        ):
            cap = owned.get(role)
            record = _reviewed_identity_for_bom_part(cap) if cap is not None else None
            limits = record.operating_limits if record is not None else {}
            rating = limits.get("voltage_v", limits.get("voltage_max_v", 0))
            cap_pins = nets.get(cap.ref, {}) if cap is not None else {}
            if not (vm and ground and vm != ground and record is not None
                    and record.identity == identity and rating >= minimum_voltage
                    and cap_pins.get("1") == vm and cap_pins.get("2") == ground):
                bad.append(f"E_MOTOR_CLAMP_SUPPORT {driver.ref}: {role} must be the reviewed "
                           f"capacitor rated for the 9.2 V clamp, directly on VM and ground")
        tvs = owned.get("motor_tvs")
        tvs_record = _reviewed_identity_for_bom_part(tvs) if tvs is not None else None
        tvs_pins = nets.get(tvs.ref, {}) if tvs is not None else {}
        if not (tvs_record is not None and tvs_record.identity == "smbj5.0a-13-f"
                and tvs_pins.get("1") == vm and tvs_pins.get("2") == ground and vm and ground):
            bad.append(f"E_MOTOR_CLAMP_SUPPORT {driver.ref}: reviewed SMBJ5.0A must clamp VM to ground")
    for part in bom.parts:
        fact = _reviewed_fact_for_part(part)
        if fact is None:
            continue
        bad.extend(_reviewed_catch_diode_defects(part, fact, bom, info, nets))
        bootstrap = fact.get("bootstrap") or {}
        boot = (
            _fact_pin_name(fact, "boot") or str(bootstrap.get("positive_pin") or "").upper() or None
        )
        phase = (
            _fact_pin_name(fact, "ph") or str(bootstrap.get("negative_pin") or "").upper() or None
        )
        required_cap = _fact_number(fact, "bootstrap_capacitance_f")
        if required_cap is None:
            capacitance_uf = _fact_number(bootstrap, "capacitance_uf")
            required_cap = capacitance_uf * 1e-6 if capacitance_uf is not None else None
        if not (boot and phase and required_cap is not None):
            continue
        boot_number = _pin_number_named(info, part.ref, boot)
        phase_number = _pin_number_named(info, part.ref, phase)
        if boot_number is None or phase_number is None:
            bad.append(
                f"E_BOOTSTRAP_SUPPORT {part.ref}: reviewed {fact.get('mpn')!r} requires "
                f"distinct {boot}/ {phase} pin evidence, but the loaded symbol does not expose it"
            )
            continue
        boot_net = (nets.get(part.ref) or {}).get(boot_number)
        phase_net = (nets.get(part.ref) or {}).get(phase_number)
        if not boot_net or not phase_net:
            bad.append(
                f"E_BOOTSTRAP_SUPPORT {part.ref}.{boot_number}/{part.ref}.{phase_number}: "
                "BOOT and PH must both be wired to prove the required bootstrap loop"
            )
            continue
        if boot_net == phase_net:
            bad.append(
                f"E_BOOTSTRAP_SUPPORT {part.ref}: {boot} and {phase} share {boot_net!r}; "
                "they must be distinct nets bridged only by the bootstrap capacitor"
            )
            continue
        capacitors = []
        for candidate in bom.parts:
            if _ref_prefix(candidate.ref) != "C":
                continue
            pair = _two_terminal_part_nets(candidate, nets)
            if pair is not None and set(pair) == {boot_net, phase_net}:
                capacitors.append(candidate)
        if not capacitors:
            bad.append(
                f"E_BOOTSTRAP_SUPPORT {part.ref}: no capacitor directly spans "
                f"{boot} net {boot_net!r} and {phase} net {phase_net!r}"
            )
            continue
        tolerance = (
            _fact_number(fact, "bootstrap_capacitance_tolerance")
            or _fact_number(bootstrap, "capacitance_tolerance")
            or 0.20
        )
        if not any(
            (value := _capacitance_farads(candidate.value)) is not None
            and abs(value - required_cap) <= required_cap * tolerance
            for candidate in capacitors
        ):
            values = ", ".join(f"{candidate.ref}={candidate.value!r}" for candidate in capacitors)
            bad.append(
                f"E_BOOTSTRAP_SUPPORT {part.ref}: {values} span {boot}/{phase}, but "
                f"reviewed support requires {required_cap * 1e9:g}nF ±{tolerance * 100:g}%"
            )
    return CheckResult(
        "9.37 reviewed device support networks",
        not bad,
        "reviewed device support networks are directly realized"
        if not bad
        else f"{len(bad)} reviewed device support network(s) unproven",
        bad,
    )


def under_rated_capacitors(architecture, bom, nets=None) -> list[tuple[object, str, float, float | None]]:
    """`(part, lcsc, stress, rating)` for every selected capacitor under-rated for its DC rails.

    One reading, two callers. §9.38 refuses on it; the wiring commit repairs it deterministically
    first, because the part it names is a recipe-owned passive: its pins are locked and the wiring
    response contract is pins-only, so the stage that sees the refusal cannot change the part. The
    live cohort of 2026-09-30 hit exactly that four times ("E_CAPACITOR_VOLTAGE C1: selected
    C19702 is rated 10V but spans 18V across 'VIN18'/'GND'"): the draft re-emitted an identical
    candidate and the identical-rejection guard ended the stage.

    ``rating`` is ``None`` when neither the catalog nor an exact reviewed part supplies it.
    """
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.part_research import catalog_ratings
    from kicraft.design.synthesis.fab_export import extract_lcsc_pin
    from kicraft.parts_library import jlcparts

    if nets is None:
        nets = _nets_by_ref(bom)
    voltages = dict(getattr(architecture, "rail_voltages", {}) or {})
    if getattr(bom, "recipe_ownership", ()):
        info, _ = _pin_info_by_ref(bom)
        _, peaks = _recipe_supply_voltage_analysis(architecture, bom, info, nets, voltages)
        voltages.update(peaks)
    ratings: dict[str, float | None] = {}
    under: list[tuple[object, str, float, float | None]] = []
    for part in bom.parts:
        if _ref_prefix(part.ref) != "C":
            continue
        pair = _two_terminal_part_nets(part, nets)
        if pair is None:
            continue
        try:
            stress = abs(
                float(voltages[pair[0]])
                - float(voltages[pair[1]])
            )
        except (KeyError, TypeError, ValueError):
            continue  # AC/signal stress is not proved by a DC rail declaration.
        note_cid = extract_lcsc_pin(getattr(part, "sourcing_note", None) or "")
        cid = getattr(part, "lcsc", None) or note_cid
        if not cid or stress == 0:
            continue  # No selected catalog identity to compare.
        if note_cid is not None and note_cid != cid:
            under.append((part, cid, stress, None))
            continue
        if cid not in ratings:
            attributes = (jlcparts.parameters(cid) or {}).get("attributes")
            ratings[cid] = catalog_ratings(attributes)[0].get("voltage_v")
        rating = ratings[cid]
        if rating is None and (mpn := getattr(part, "mpn", None)):
            # An empty catalog parameter does not erase a manufacturer's rating
            # for the same selected order code and physical component.
            record = reviewed_part(mpn)
            if (
                record is not None and record.manufacturer_sources and record.lcsc == cid
                and getattr(part, "lcsc", None) in (None, cid)
                and record.symbol == part.symbol and record.footprint == getattr(part, "footprint", None)
            ):
                rating = _fact_number(record.operating_limits, "voltage_max_v")
                if (
                    rating is None and record.symbol in {"Device:C", "Device:C_Polarized"}
                    and _fact_number(record.operating_limits, "capacitance_uf") is not None
                ):
                    rating = _fact_number(record.operating_limits, "voltage_v")
        if rating is None or rating <= 0 or not stress <= rating:
            under.append((part, cid, stress, rating))
    return under


def _catalog_capacitor_voltage_defects(architecture, bom, nets) -> list[str]:
    """Check selected capacitors across two typed DC rails, not guessed signal peaks."""
    bad: list[str] = []
    for part, cid, stress, rating in under_rated_capacitors(architecture, bom, nets):
        pair = _two_terminal_part_nets(part, nets)
        if rating is None or rating <= 0:
            bad.append(
                f"E_CAPACITOR_VOLTAGE {part.ref}: selected {cid} has no verified voltage "
                f"rating for {stress:g}V across {pair[0]!r}/{pair[1]!r}"
            )
        else:
            bad.append(
                f"E_CAPACITOR_VOLTAGE {part.ref}: selected {cid} is rated {rating:g}V "
                f"but spans {stress:g}V across {pair[0]!r}/{pair[1]!r}; select a "
                "capacitor rated for the actual voltage before committing wiring"
            )
    return bad


def _reviewed_enable_defects(architecture, part, fact, bom, info, nets) -> list[str]:
    """Check static enable bias without treating a typical pull-up current as a guarantee."""
    contract = (fact.get("support_network") or {}).get("enable")
    if not isinstance(contract, dict):
        return []
    pin = _pin_number_named(info, part.ref, str(contract.get("pin") or "").upper())
    net = (nets.get(part.ref) or {}).get(pin)
    if pin is not None and net is None and contract.get("float_enables") is True:
        if any(
            endpoint.ref == part.ref and endpoint.pin == pin
            for endpoint in getattr(bom, "no_connect_pins", ())
        ):
            return []
    minimum = _fact_number(contract, "on_threshold_max_v")
    maximum = _fact_number(contract, "absolute_max_voltage_v")
    if pin is None or net is None or minimum is None or maximum is None:
        return [f"E_ENABLE_SUPPORT {part.ref}: enable state lacks reviewed pin/bias evidence"]
    voltage = _fact_number(architecture.rail_voltages, net)
    if voltage is not None:
        if minimum <= voltage <= maximum:
            return []
        return [
            f"E_ENABLE_SUPPORT {part.ref}.{pin}: static enable rail {net!r} is "
            f"{voltage:g}V; enabled operation requires {minimum:g}–{maximum:g}V"
        ]
    parts = {peer.ref: peer for peer in bom.parts}
    net_refs: dict[str, set[str]] = defaultdict(set)
    for ref, pins in nets.items():
        for node in pins.values():
            net_refs[node].add(ref)
    branches: list[tuple[float, float, float, bool]] = []
    local_shunts: set[str] | None = None
    private_enable = any(
        part.ref in manifest.refs and net in manifest.internal_nets
        for manifest in getattr(bom, "recipe_ownership", ())
    )

    def resistor_branch(ref):
        """Walk only unbranched, connected passive series elements to a known DC rail."""
        node = net
        visited = {net}
        low = high = 0.0
        reviewed = True
        while (resistor := parts.get(ref)) is not None and _ref_prefix(ref) == "R":
            pair = _two_terminal_part_nets(resistor, nets)
            nominal = _resistance_ohms(resistor.value)
            other = next((name for name in pair or () if name != node), None)
            if pair is None or nominal is None or node not in pair or other is None or other in visited:
                return None
            record = _reviewed_identity_for_bom_part(resistor)
            limits = record.operating_limits if record else {}
            tolerance = _fact_number(limits, "tolerance_fraction")
            if _fact_number(limits, "resistance_ohm") != nominal or not (
                tolerance is not None and 0 < tolerance < 1
            ):
                reviewed = False
                tolerance = 0.0  # legacy nominal low-voltage divider evidence
            low += nominal * (1 - tolerance)
            high += nominal * (1 + tolerance)
            source = _fact_number(architecture.rail_voltages, other)
            if source is not None:
                return source, low, high, reviewed
            peers = net_refs[other] - {ref}
            if len(peers) != 1:
                return None
            ref = next(iter(peers))
            node = other
            visited.add(node)
        return None

    for ref in sorted(net_refs[net] - {part.ref}):
        peer = parts.get(ref)
        if peer is None:
            break
        if any(
            pin_info.get("type") in {"output", "bidirectional", "open_collector", "open_emitter"}
            and (nets.get(peer.ref) or {}).get(number) == net
            for number, pin_info in (info.get(peer.ref) or {}).items()
        ):
            if private_enable:
                break  # a driver on a recipe-private bias node is not a published EN control
            # A controllable enable is not an always-on bias. Its operating modes
            # belong to the design; a low commanded state is not a broken supply.
            return []
        if _ref_prefix(peer.ref) == "C":
            continue  # A timing/bypass capacitor supplies no DC bias.
        if getattr(peer, "recipe_role", None) in {"reset_button", "enable_jumper"}:
            if local_shunts is None:
                local_shunts = set()
                for manifest in getattr(bom, "recipe_ownership", ()):
                    if part.ref not in manifest.refs:
                        continue
                    requirement = _recipe_requirement_context(architecture, bom, manifest)
                    for role in ("reset_button", "enable_jumper"):
                        if verified_regulator_shunt_controls(requirement, bom, reset=role == "reset_button"):
                            local_shunts.update(
                                ref for ref in manifest.refs
                                if ref in parts and parts[ref].recipe_role == role
                            )
            if ref in local_shunts:
                continue  # the reviewed open state is the state whose bias is proved here
        branch = resistor_branch(ref)
        if branch is None:
            break
        branches.append(branch)
    else:
        bound = _fact_number(contract, "bias_current_bound_a")
        if branches and all(source >= 0 for source, *_ in branches) and all(
            source <= maximum or (reviewed and bound is not None)
            for source, _, _, reviewed in branches
        ):
            # At the low threshold prove positive net current into EN; at the
            # high threshold prove negative. Choose the worst tolerance for
            # each branch's polarity independently, including signed pin current.
            pin_current = bound or 0.0
            low_margin = sum(
                (source - minimum) / (high if source >= minimum else low)
                for source, low, high, _ in branches
            )
            high_margin = sum(
                (maximum - source) / (high if source <= maximum else low)
                for source, low, high, _ in branches
            )
            if low_margin >= pin_current and high_margin >= pin_current:
                return []
        return [
            f"E_ENABLE_SUPPORT {part.ref}.{pin}: static enable bias on {net!r} "
            f"does not establish {minimum:g}–{maximum:g}V over the proved bias bounds"
        ]
    return [
        f"E_ENABLE_SUPPORT {part.ref}.{pin}: static enable network on {net!r} has unproven DC bias"
    ]


def _recipe_requirement_context(architecture, bom, manifest):
    """Use the actual architecture owner, or the expansion's immutable pin context."""
    from types import SimpleNamespace

    for requirement in getattr(architecture, "requirements", ()) or ():
        if requirement.id in manifest.requirement_ids:
            return requirement
    owned = [part for part in bom.parts if part.ref in manifest.refs]
    return SimpleNamespace(
        id=next(iter(manifest.requirement_ids), manifest.instance),
        sheet=owned[0].sheet if owned else "",
        ports=manifest.port_bindings, parameters={},
    )


def _qualified_recipe_pass_through_pairs(architecture, bom) -> tuple[list[tuple[str, str]], list[str]]:
    """A controlled series path preserves nominal voltage only after full pin proof."""
    from kicraft.design.recipes import get_recipe

    pairs, bad = [], []
    for manifest in getattr(bom, "recipe_ownership", ()) or ():
        try:
            definition = get_recipe(manifest.recipe)
        except (KeyError, ValueError):
            continue
        if not definition.pass_through:
            continue
        source = manifest.port_bindings.get("input")
        target = manifest.port_bindings.get("output")
        requirement = _recipe_requirement_context(architecture, bom, manifest)
        if (not source or not target or source == target
                or not _has_trusted_recipe_topology_witness(
                    requirement, bom, None, manifest=manifest,
                )):
            bad.append(
                f"E_POWER_PATH_UNPROVEN {manifest.instance}: controlled input-to-output "
                "path lacks its actual qualified support and pin graph"
            )
            continue
        pairs.append((source, target))
    return pairs, bad


def _reviewed_pass_through_rails(architecture, bom, info, nets) -> tuple[dict, list[str]]:
    """Infer nominal on-state rails only across explicitly reviewed non-converting paths.

    This is not a voltage-drop, current-delivery or thermal qualification. Converter
    switches, inductors, resistors and control connections cannot supply this evidence.
    """
    rails = dict(architecture.rail_voltages)
    graph: dict[str, set[str]] = defaultdict(set)
    pairs, errors = _qualified_recipe_pass_through_pairs(architecture, bom)
    for source, target in pairs:
        graph[source].add(target)
        graph[target].add(source)
    for part in bom.parts:
        fact = _reviewed_fact_for_part(part)
        transfer = (fact or {}).get("power_transfer") or {}
        if transfer.get("preserves_nominal_voltage") is not True:
            continue
        terminals = []
        for key in ("from_pin", "to_pin"):
            number = _pin_number_named(info, part.ref, str(transfer.get(key) or "").upper())
            terminals.append((nets.get(part.ref) or {}).get(number or ""))
        source, target = terminals
        if source and target and source != target:
            graph[source].add(target)
            graph[target].add(source)
    remaining = set(graph)
    while remaining:
        pending = [min(remaining)]
        component: set[str] = set()
        while pending:
            net = pending.pop()
            if net in component:
                continue
            component.add(net)
            pending.extend(graph[net] - component)
        remaining.difference_update(component)
        values = {
            voltage
            for net in component
            if (voltage := _fact_number(rails, net)) is not None
        }
        if len(values) > 1:
            declarations = ", ".join(
                f"{net}={rails[net]}V" for net in sorted(component) if net in rails
            )
            errors.append(
                "E_PASS_THROUGH_RAIL_CONFLICT: nominal rails disagree across reviewed "
                f"non-converting power paths: {declarations}"
            )
        elif values:
            voltage = next(iter(values))
            for net in component:
                rails.setdefault(net, voltage)
    return rails, errors


def _reviewed_resistor_fed_shunt_defects(part, fact, bom, nets, rails) -> list[str]:
    """Qualify a reviewed shunt using its actual series feed and local bypass.

    The source rail is not the IC's supply pin. Only the documented unloaded
    shunt topology is supported; other loads would invalidate the current proof.
    """
    spec = (fact.get("support_network") or {}).get("resistor_fed_shunt")
    if not isinstance(spec, dict):
        return []
    def fail(reason):
        return [f"E_SHUNT_SUPPLY {part.ref}: {reason}"]

    pins = nets.get(part.ref) or {}
    vdd = pins.get(str(spec["supply_pin"]))
    ground = pins.get(str(spec["ground_pin"]))
    sense = pins.get(str(spec["sense_pin"]))
    if not vdd or not ground or not sense or len({vdd, ground, sense}) != 3:
        return fail("supply, ground and sense require distinct connected nets")
    if str(ground).upper() not in _GND_NET_NAMES:
        return fail("shunt return is not a known ground net")
    resistors = [p for p in bom.parts if _ref_prefix(p.ref) == "R"
                 and getattr(p, "symbol", "") == "Device:R"]
    feeds = [p for p in resistors if vdd in (_two_terminal_part_nets(p, nets) or ())]
    if len(feeds) != 1:
        return fail("requires exactly one two-terminal VDD feed resistor")
    feed = feeds[0]
    ends = _two_terminal_part_nets(feed, nets)
    source = ends[0] if ends[1] == vdd else ends[1]
    voltage = _fact_number(rails, source)
    if voltage is None or not spec["source_min_v"] <= voltage <= spec["source_max_v"]:
        return fail(f"feed source {source!r} requires a typed {spec['source_min_v']:g}–{spec['source_max_v']:g} V rail")
    record = _reviewed_identity_for_bom_part(feed)
    from kicraft.design.synthesis.fab_export import extract_lcsc_pin

    selected = extract_lcsc_pin(getattr(feed, "sourcing_note", None) or "")
    if record is not None and selected is not None and selected != record.lcsc:
        return fail("selected feed sourcing identity contradicts its reviewed resistor rating")
    limits = record.operating_limits if record is not None else {}
    resistance = _fact_number(limits, "resistance_ohm")
    tolerance = _fact_number(limits, "tolerance_fraction")
    rated_power = _fact_number(limits, "power_w")
    if (
        resistance != spec["feed_ohm"] or _resistance_ohms(feed.value) != resistance
        or tolerance is None or not 0 <= tolerance <= spec["feed_tolerance"]
        or rated_power is None
    ):
        return fail("feed requires an identity-matched resistor with reviewed resistance, tolerance and power")
    minimum_r = resistance * (1 - tolerance)
    worst_current = (spec["source_max_v"] - spec["shunt_min_v"]) / minimum_r
    worst_power = worst_current ** 2 * minimum_r
    declared_power = re.search(r"(?:^|[\s,])(\d+(?:\.\d+)?)\s*W(?=$|[\s,])", str(feed.value), re.I)
    if (worst_current > spec["shunt_max_a"] or rated_power < worst_power
            or (declared_power is not None and float(declared_power.group(1)) < worst_power)):
        return fail(f"feed worst case {worst_current:.4g} A / {worst_power:.4g} W exceeds its shunt or selected resistor rating")
    sense_resistors = [p for p in resistors
                       if set(_two_terminal_part_nets(p, nets) or ()) == {source, sense}
                       and _resistance_ohms(p.value) == spec["sense_ohm"]]
    if len(sense_resistors) != 1:
        return fail("sense pin requires the reviewed resistor to the same source")
    bypasses = [p for p in bom.parts if _ref_prefix(p.ref) == "C"
                and str(getattr(p, "symbol", "")).startswith("Device:C")
                and set(_two_terminal_part_nets(p, nets) or ()) == {vdd, ground}
                and (cap := _capacitance_farads(p.value)) is not None
                and cap >= spec["bypass_f"]
                and (rating := re.search(r"(?:^|[\s,])(\d+(?:\.\d+)?)\s*V(?=$|[\s,])", str(p.value), re.I))
                and float(rating.group(1)) >= spec["shunt_max_v"]]
    if len(bypasses) != 1:
        return fail("requires a rated local bypass capacitor from VDD to ground")
    allowed = {(part.ref, str(spec["supply_pin"]))}
    allowed.update((feed.ref, pin) for pin, net in nets[feed.ref].items() if net == vdd)
    allowed.update((bypasses[0].ref, pin) for pin, net in nets[bypasses[0].ref].items() if net == vdd)
    if any((ref, pin) not in allowed for ref, pin_nets in nets.items()
           for pin, net in pin_nets.items() if net == vdd):
        return fail("additional VDD loads or alternate supply paths are unsupported")
    sense_allowed = {(part.ref, str(spec["sense_pin"]))}
    sense_allowed.update((sense_resistors[0].ref, pin)
                         for pin, net in nets[sense_resistors[0].ref].items() if net == sense)
    if any((ref, pin) not in sense_allowed for ref, pin_nets in nets.items()
           for pin, net in pin_nets.items() if net == sense):
        return fail("additional sense-pin connections are unsupported")
    return []


def _recipe_supply_voltage_analysis(
    architecture, bom, info, nets, rail_voltages,
) -> tuple[list[str], dict[str, float]]:
    """Check qualified circuit ports against actual connected rails, not ownership labels."""
    from kicraft.design.recipes import get_recipe
    from types import SimpleNamespace

    manifests = list(getattr(bom, "recipe_ownership", ()) or ())
    bad = []
    peak_rails = {}
    definitions = {}
    witnesses = {}

    def witness(manifest, definition):
        key = (manifest.recipe, manifest.instance)
        if key not in witnesses:
            req = _recipe_requirement_context(architecture, bom, manifest)
            witnesses[key] = _has_trusted_recipe_topology_witness(
                req, bom, None, manifest=manifest, architecture=architecture,
            )
        return witnesses[key]

    for manifest in manifests:
        try:
            definition = get_recipe(manifest.recipe)
        except (KeyError, ValueError):
            continue  # Unknown/obsolete ownership has its own commit gate.
        definitions[manifest.recipe] = definition
        if definition.family == "usb-c-power-sink":
            source = manifest.port_bindings.get("vbus")
            declared_rails = getattr(architecture, "rail_voltages", {}) or {}
            nominal = _fact_number(declared_rails, source) if source else None
            if nominal is not None and nominal != 5.0 and witness(manifest, definition):
                bad.append(
                    f"E_RECIPE_SUPPLY_RANGE {manifest.instance}.vbus: "
                    f"{source!r} is typed {nominal:g} V, but the fixed-Rd sink is nominally 5 V"
                )
            continue
        if definition.family not in {"usb-pd-selectable-trigger", "usb-pd-fixed-trigger"}:
            continue
        if not witness(manifest, definition):
            bad.append(f"E_RECIPE_SUPPLY_RANGE {manifest.instance}: PD source graph is unproven")
            continue
        options = definition.allowed_parameters.get("voltage_options", ())
        positions = [
            float(value) for value in re.findall(r"\d+(?:\.\d+)?", str(options[0]))
        ] if options else list(definition.allowed_parameters.get("output_voltage", ()))
        source = manifest.port_bindings.get("vbus")
        if source and len(positions) > 1:
            # The qualified selectable construction includes the 20 V position
            # and its 22 V source envelope. Propagate through proven pass elements.
            propagated, defects = _reviewed_pass_through_rails(
                SimpleNamespace(rail_voltages={source: max(positions) * 1.1}),
                bom, info, nets,
            )
            bad.extend(defects)
            for net, voltage in propagated.items():
                peak_rails[net] = max(peak_rails.get(net, voltage), voltage)

    qualified_instances = set()
    for manifest in manifests:
        definition = definitions.get(manifest.recipe)
        if definition is None:
            continue
        bounded = [port for port in definition.ports if port.supply_voltage_range_v is not None]
        if not bounded:
            continue
        key = (manifest.recipe, manifest.instance)
        qualified_instances.add(key)
        if not witness(manifest, definition):
            bad.append(f"E_RECIPE_SUPPLY_RANGE {manifest.instance}: actual supply graph is unproven")
            continue
        for port in bounded:
            net = manifest.port_bindings.get(port.name)
            nominal = rail_voltages.get(net)
            low, high = port.supply_voltage_range_v
            if nominal is None:
                bad.append(
                    f"E_RECIPE_SUPPLY_RANGE {manifest.instance}.{port.name}: "
                    f"actual supply {net!r} has no typed voltage"
                )
                continue
            for voltage in {nominal, peak_rails.get(net, nominal)}:
                if not low <= voltage <= high:
                    bad.append(
                        f"E_RECIPE_SUPPLY_RANGE {manifest.instance}.{port.name}: "
                        f"{net!r} reaches {voltage:g} V outside qualified circuit "
                        f"range {low:g}–{high:g} V"
                    )
    for part in bom.parts:
        recipe = getattr(part, "recipe_id", None)
        if not recipe:
            continue
        try:
            definition = definitions.get(recipe) or get_recipe(recipe)
        except (KeyError, ValueError):
            continue
        if (any(port.supply_voltage_range_v is not None for port in definition.ports)
                and (recipe, getattr(part, "recipe_instance", None)) not in qualified_instances):
            bad.append(f"E_RECIPE_SUPPLY_RANGE {part.ref}: bounded circuit lacks proven ownership")
    return bad, peak_rails


def check_reviewed_input_operating_ranges(architecture, bom) -> CheckResult:
    """§9.38 — compare typed rails with device and selected capacitor ratings."""
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    rail_voltages, bad = _reviewed_pass_through_rails(architecture, bom, info, nets)
    bad.extend(_catalog_capacitor_voltage_defects(architecture, bom, nets))
    recipe_bad, peak_rails = _recipe_supply_voltage_analysis(
        architecture, bom, info, nets, rail_voltages,
    )
    bad.extend(recipe_bad)
    from .bench_power import bench_power_defects

    bad.extend(bench_power_defects(architecture, bom, transfer=False))
    # A qualified fixed module also supplies internal recipe nets, which are
    # deliberately absent from architecture rail_voltages.
    for converter in bom.parts:
        if (getattr(converter, "recipe_id", None) != K7803M_REVERSE_BLOCKED_RECIPE
                or getattr(converter, "recipe_role", None) != "converter"):
            continue
        record = _reviewed_identity_for_bom_part(converter)
        pins = nets.get(converter.ref, {})
        source_v = rail_voltages.get(pins.get("1"))
        if (record is not None and record.identity == "k7803m-1000r3"
                and isinstance(source_v, (int, float)) and 6 <= source_v < 30 and pins.get("3")):
            rail_voltages.setdefault(pins["3"], 3.3)
    for part in bom.parts:
        if (getattr(part, "recipe_id", None) == "drv8833-dual-motor@7"
                and getattr(part, "recipe_role", None) == "driver"):
            vm = nets.get(part.ref, {}).get("12")
            voltage = rail_voltages.get(vm)
            if isinstance(voltage, (int, float)) and voltage > 5.0:
                bad.append(f"E_MOTOR_TVS_STANDOFF {part.ref}: VM {voltage:g} V exceeds "
                           "the fitted SMBJ5.0A's 5 V standoff")
        fact = _reviewed_fact_for_part(part)
        if fact is None:
            continue
        bad.extend(_reviewed_enable_defects(architecture, part, fact, bom, info, nets))
        bad.extend(_reviewed_resistor_fed_shunt_defects(part, fact, bom, nets, rail_voltages))
        limits = fact.get("operating_limits") or {}
        vin = _fact_input_pin_name(fact)
        vin_min = _fact_number(fact, *_INPUT_MIN_KEYS)
        vin_max = _fact_number(fact, *_INPUT_MAX_KEYS)
        if vin_min is None:
            vin_min = _fact_number(limits, *_INPUT_MIN_KEYS)
        if vin_max is None:
            vin_max = _fact_number(limits, *_INPUT_MAX_KEYS)
        # A record may rate its supply under a domain the input spellings above do not cover:
        # the DRV8833 publishes motor_supply_min_v/motor_supply_max_v against its `vm` pin, and
        # its record declares no vin/input character at all, so 18 V on VM used to be skipped
        # as "no voltage input to compare" and reached the board.
        domain = "VIN"
        if vin is None or vin_min is None or vin_max is None:
            for port_key, label, rated_min, rated_max in reviewed_supply_port_limits(fact):
                pin = _fact_pin_name(fact, port_key)
                if pin is None or rated_max is None:
                    continue
                vin, vin_min, vin_max, domain = pin, rated_min, rated_max, label.upper()
                break
        if vin is None and vin_min is None and vin_max is None:
            # The reviewed record declares no voltage-input character at all (a
            # MOSFET's drain/source, a bare pass element, a holder's terminals):
            # there is no input rail to compare, so no range is missing.
            continue
        if not (vin and vin_min is not None and vin_max is not None):
            bad.append(
                f"E_INPUT_OPERATING_RANGE {part.ref}: reviewed {_reviewed_name(fact)!r} "
                "declares a voltage input but lacks a complete input pin/minimum/maximum "
                "operating-range record"
            )
            continue
        number = _pin_number_named(info, part.ref, vin)
        actual_net = (nets.get(part.ref) or {}).get(number or "")
        if actual_net is None:
            bad.append(
                f"E_INPUT_OPERATING_RANGE {part.ref}: reviewed {_reviewed_name(fact)!r} "
                f"has no wired {vin} pin; actual input voltage is unproven"
            )
            continue
        raw_voltage = rail_voltages.get(actual_net)
        try:
            voltage = float(raw_voltage)
        except (TypeError, ValueError):
            voltage = None
        peak = peak_rails.get(actual_net, voltage)
        if voltage is None:
            bad.append(
                f"E_INPUT_OPERATING_RANGE {part.ref}.{number}: actual VIN net {actual_net!r} "
                "has no typed architecture rail_voltages value"
            )
        elif voltage < vin_min or max(voltage, peak) > vin_max:
            bad.append(
                f"E_INPUT_OPERATING_RANGE {part.ref}.{number}: {actual_net!r} is typed "
                f"{voltage:g}V (reviewed peak {peak:g}V), outside reviewed {_reviewed_name(fact)!r} {domain} range "
                f"{vin_min:g}–{vin_max:g}V"
            )
    return CheckResult(
        "9.38 reviewed input operating ranges",
        not bad,
        "typed rails are within available device and capacitor ratings"
        if not bad
        else f"{len(bad)} reviewed operating-range violation(s)",
        bad,
    )


# Reviewed feature vocabulary that marks an addressable I2C *peripheral*. The
# bus master's own I2C pins and a connector's `i2c-connector` feature carry no
# device address, so only these records take part in an address assignment.
_I2C_ADDRESSABLE_FEATURES = frozenset({
    "i2c-adc",
    "i2c-sensor",
    "i2c-gpio-expander",
    "i2c-pwm-driver",
    "i2c-oled-display",
})

_I2C_SWITCH_RECIPE = "tca9548a-i2c-switch@1"
_I2C_SWITCH_FAMILY = "tca9548a-i2c-switch"
_I2C_SEGMENT_TARGETS = {
    "bme280-i2c@1": "bme280",
    "24lc256-i2c-eeprom@2": "24lc256t-i/sn",
}


def _claims_i2c_switch(part: BomPart) -> bool:
    # A recognizable, incompatible order is still a switch claim, not proof of
    # a compatible package. In particular, dropping recipe tags cannot hide it.
    return any(
        (name or "").strip().split(":")[-1].casefold().startswith(("tca9548", "pca9548"))
        for name in (part.mpn, part.symbol, part.value)
    ) or (getattr(part, "footprint", None) or "").startswith("tca9548a:")


def _switched_i2c_target_address(part, reviewed, wired, vdd, ground, parameters):
    """Decode the qualified target's electrical mode and seven-bit address."""
    pins = reviewed.port_pins
    contract = reviewed.support_network["address_strap"]
    if mode := contract.get("mode_tie"):
        select, supply = (wired.get(pins[role]) for role in mode)
        if select != vdd or supply != vdd:
            raise ValueError(f"E_I2C_MODE_UNPROVEN {part.ref}: I2C select and VDDIO must be tied to VDD")
        (bit,) = contract["binary_ports"]
        strap = wired.get(pins[bit])
        address = contract["addresses"].get("ground" if strap == ground else "vddio" if strap == vdd else "")
    else:
        levels = [wired.get(pins[bit]) for bit in contract["binary_ports"]]
        address = (
            contract["base"] + sum(1 << i for i, net in enumerate(levels) if net == vdd)
            if all(net in (vdd, ground) for net in levels) else None
        )
    if address is None or parameters.get("i2c_address", address) != address:
        raise ValueError(f"E_I2C_ADDRESS_UNPROVEN {part.ref}: fitted address straps disagree with the qualified assignment")
    return address


def _switched_i2c_defects(architecture, bom, nets, switch_parts):
    """Reconstruct one bounded, one-hot switch from fitted contacts, not net labels."""
    requirements = getattr(architecture, "requirements", None) or ()
    switch_owners = [r for r in requirements if getattr(r, "family", None) == _I2C_SWITCH_FAMILY]
    selections = getattr(architecture, "recipe_selections", None) or ()
    manifests = getattr(bom, "recipe_ownership", None) or ()
    if not (switch_parts or switch_owners or any(
        row.recipe == _I2C_SWITCH_RECIPE for rows in (selections, manifests) for row in rows
    ) or any(getattr(p, "recipe_id", None) == _I2C_SWITCH_RECIPE for p in bom.parts)):
        return
    if len(switch_parts) != 1 or len(switch_owners) != 1:
        yield "E_I2C_SWITCH_OWNER: expected one qualified switch and one architecture owner"
        return

    from kicraft.design.architecture_intent import _reference_port_name, _supply_port_name
    from kicraft.design.qwiic import resistance_bounds
    from kicraft.design.recipes.tca9548a import SWITCH_ADDRESS, TCA9548A_I2C_SWITCH, check_switched_bias

    switch, = switch_parts
    owner, = switch_owners
    reviewed = _reviewed_identity_for_bom_part(switch)
    channels = owner.parameters.get("channels")
    if (owner.role != "bus_interface" or (owner.exact_part or "").casefold() != "tca9548apwr"
            or reviewed is None or reviewed.identity != "tca9548apwr"
            or not switch.assembly or type(channels) is not int or not 2 <= channels <= 8):
        yield f"E_I2C_SWITCH_OWNER {switch.ref}: needs a fitted TCA9548APWR and 2–8 qualified channels"
        return

    channel_ports = [(f"sd{n}", f"sc{n}") for n in range(8)]
    ports = ("sda", "scl"), *channel_ports[:channels]
    port_pins = reviewed.port_pins
    wired = nets.get(switch.ref, {})
    pairs = [tuple(wired.get(port_pins[port]) for port in pair) for pair in ports]
    line_nets = {net for pair in pairs for net in pair}
    vdd, ground, reset = (wired.get(port_pins[port]) for port in ("vdd", "gnd", "reset"))
    power = set(architecture.power_nets) | architecture.rail_voltages.keys()
    if (not vdd or not ground or vdd == ground or architecture.rail_voltages.get(vdd) != 3.3
            or not {vdd, ground} <= set(architecture.power_nets) or not _net_is_ground(ground)
            or architecture.rail_voltages.get(ground, 0.0) != 0.0):
        yield f"E_I2C_DOMAIN {switch.ref}: needs the committed 3.3 V supply and common ground"
        return
    if (None in line_nets or len(line_nets) != 2 * len(pairs) or not reset
            or reset in line_nets or any(
                line in power or is_power_or_ground_name(line) for line in (*line_nets, reset)
            )):
        yield f"E_I2C_SWITCH_TOPOLOGY {switch.ref}: upstream, channel and reset contacts need separate signal nets"
        return
    if any(wired.get(port_pins[f"a{n}"]) != ground for n in range(3)):
        yield f"E_I2C_ADDRESS_UNPROVEN {switch.ref}: A0–A2 must be grounded for {SWITCH_ADDRESS:#04x}"
        return

    by_ref = {part.ref: part for part in bom.parts}
    if len(by_ref) != len(bom.parts):
        yield "E_I2C_SWITCH_OWNER: ambiguous physical references"
        return
    contacts = defaultdict(Counter)
    line_contacts = defaultdict(set)
    for connection in bom.connections:
        for ep in connection.endpoints:
            contacts[ep.ref][ep.pin, connection.net_name, connection.sheet] += 1
            if connection.net_name in line_nets or connection.net_name == reset:
                line_contacts[connection.net_name].add((ep.ref, ep.pin, connection.sheet))
    for ep in bom.no_connect_pins:
        if ep.ref in by_ref:
            contacts[ep.ref][ep.pin, None, by_ref[ep.ref].sheet] += 1

    selected_by_owner = defaultdict(list)
    for selection in selections:
        for requirement_id in selection.requirement_ids:
            selected_by_owner[requirement_id].append(selection)
    manifests_by_instance = defaultdict(list)
    for manifest in manifests:
        manifests_by_instance[manifest.instance].append(manifest)

    def owned_recipe(requirement):
        rows = selected_by_owner[requirement.id]
        if len(rows) != 1 or rows[0].requirement_ids != [requirement.id]:
            return None
        selection, = rows
        rows = manifests_by_instance[selection.instance]
        if len(rows) != 1:
            return None
        manifest, = rows
        if (
            manifest.recipe != selection.recipe
            or manifest.requirement_ids != selection.requirement_ids
            or manifest.port_bindings != selection.port_bindings
            or manifest.pin_allocations != selection.pin_allocations
            or len(manifest.refs) != len(set(manifest.refs))
            or len(manifest.pins) != len({(p.ref, p.pin) for p in manifest.pins})
            or any(ref not in by_ref or not by_ref[ref].assembly for ref in manifest.refs)
        ):
            return None
        expected = defaultdict(Counter)
        for pin in manifest.pins:
            if pin.ref not in manifest.refs:
                return None
            expected[pin.ref][pin.pin, pin.net, by_ref[pin.ref].sheet] += 1
        if any(contacts[ref] != expected[ref] for ref in manifest.refs) or not (
            _has_trusted_recipe_topology_witness(
                requirement, bom, None, manifest=manifest, architecture=architecture,
                exact_owned_contacts=True,
            )
        ):
            return None
        return selection, manifest

    inactive = [port_pins[port] for pair in channel_ports[channels:] for port in pair]
    inactive_nc = {
        pin for (pin, net, sheet), count in contacts[switch.ref].items()
        if net is None and sheet == switch.sheet and count == 1
    }
    if any(pin in wired or pin not in inactive_nc for pin in inactive):
        yield f"E_I2C_SWITCH_CONTACT {switch.ref}: every unused channel contact must be explicitly NC"
        return
    switch_recipe = owned_recipe(owner)
    if (
        switch_recipe is None or switch_recipe[0].recipe != _I2C_SWITCH_RECIPE
        or switch_recipe[0].parameters != {"channels": channels}
        or owner.parameters != {"channels": channels}
        or switch.ref not in switch_recipe[1].refs
        or sum(row.recipe == _I2C_SWITCH_RECIPE for row in selections) != 1
        or sum(row.recipe == _I2C_SWITCH_RECIPE for row in manifests) != 1
    ):
        yield f"E_I2C_SWITCH_SUPPORT {switch.ref}: fitted switch, bypass, pull-ups and contacts must match the qualified recipe"
        return

    _, switch_manifest = switch_recipe
    if switch_manifest.assertions != [claim.code for claim in TCA9548A_I2C_SWITCH.electrical_assertions]:
        yield f"E_I2C_SWITCH_MODE {switch.ref}: missing qualified one-hot switching and active-path limits"
        return
    if line_contacts[reset] != {
        (pin.ref, pin.pin, by_ref[pin.ref].sheet) for pin in switch_manifest.pins if pin.net == reset
    }:
        yield f"E_I2C_SWITCH_CONTACT {switch.ref}: unexpected reset connection"
        return

    allowed = {
        line: {(switch.ref, port_pins[port], switch.sheet)}
        for logical, actual in zip(ports, pairs, strict=True)
        for port, line in zip(logical, actual, strict=True)
    }
    allowed[reset] = {(switch.ref, port_pins["reset"], switch.sheet)}
    upstream, *segments = pairs
    controllers = []
    for requirement in requirements:
        if requirement.role != "mcu_core":
            continue
        for selection in selected_by_owner[requirement.id]:
            try:
                pads = _qwiic_controller_pins(selection, *upstream)
            except (KeyError, ValueError):
                continue
            if all(len(p) == 1 for p in pads):
                controllers.append((requirement, pads))
    if len(controllers) != 1:
        yield f"E_I2C_SWITCH_CONTROLLER {switch.ref}: upstream needs one reviewed hardware I2C pair"
        return
    controller_owner, pads = controllers[0]
    controller_recipe = owned_recipe(controller_owner)
    mcus = [
        by_ref[ref] for ref in controller_recipe[1].refs if by_ref[ref].recipe_role == "mcu"
    ] if controller_recipe else []
    if len(mcus) != 1:
        yield f"E_I2C_SWITCH_CONTROLLER {controller_owner.id}: unproven fitted controller or pin assignment"
        return
    controller, = mcus
    bindings = controller_recipe[0].port_bindings
    if (
        {net for port, net in bindings.items() if _supply_port_name(port)} != {vdd}
        or {net for port, net in bindings.items() if _reference_port_name(port)} != {ground}
    ):
        yield f"E_I2C_DOMAIN {controller.ref}: controller must share the switch supply and ground"
        return
    for line, (pin,) in zip(upstream, pads, strict=True):
        allowed[line].add((controller.ref, pin, controller.sheet))

    segment_addresses = {pair: defaultdict(list) for pair in segments}
    for requirement in requirements:
        selected_target = any(
            s.recipe in _I2C_SEGMENT_TARGETS for s in selected_by_owner[requirement.id]
        )
        if (not selected_target
                and (requirement.exact_part or "").casefold() not in _I2C_SEGMENT_TARGETS.values()
                and requirement.family not in {"bme280", "i2c-eeprom-256k"}):
            continue
        target_recipe = owned_recipe(requirement) if selected_target else None
        if target_recipe is None:
            yield f"E_I2C_SWITCH_TARGET {requirement.id}: unproven fitted target, support or contact assignment"
            continue
        selection, manifest = target_recipe
        identity = _I2C_SEGMENT_TARGETS[selection.recipe]
        targets = [
            (by_ref[ref], record) for ref in manifest.refs
            if (by_ref[ref].mpn or "").casefold() == identity
            and (record := _reviewed_identity_for_bom_part(by_ref[ref])) is not None
            and record.identity == identity
        ]
        if len(targets) != 1:
            yield f"E_I2C_SWITCH_TARGET {requirement.id}: needs one exact reviewed target"
            continue
        (part, record), = targets
        pins = record.port_pins
        target_nets = nets[part.ref]
        pair = target_nets.get(pins["sda"]), target_nets.get(pins["scl"])
        if pair not in segment_addresses:
            yield f"E_I2C_SWITCH_TARGET {part.ref}: SDA/SCL must land on one downstream channel, in order"
            continue
        if (target_nets.get(pins["vdd"]), target_nets.get(pins["ground"])) != (vdd, ground):
            yield f"E_I2C_DOMAIN {part.ref}: target must share the switch supply and ground"
            continue
        try:
            address = _switched_i2c_target_address(part, record, target_nets, vdd, ground, requirement.parameters)
        except ValueError as exc:
            yield str(exc)
            continue
        segment_addresses[pair][address].append(part.ref)
        for line, port in zip(pair, ("sda", "scl"), strict=True):
            allowed[line].add((part.ref, pins[port], part.sheet))

    pulls = defaultdict(list)
    catalog = {}
    transfers = {net.name: {ep.sheet for ep in net.endpoints} for net in architecture.inter_sheet_nets}
    for line in sorted(allowed):
        actual = line_contacts[line]
        sheets = {sheet for _, _, sheet in actual}
        if len(sheets) > 1 and not sheets <= transfers.get(line, set()):
            yield f"E_I2C_SWITCH_TOPOLOGY {line}: the claimed signal has no joined hierarchy"
        for ref, pin, _ in sorted(actual - allowed[line]):
            part = by_ref.get(ref)
            # An additional fitted two-terminal pull is allowed, but its actual
            # parallel load must be paid by the selected path's active driver.
            if (part is None or not part.assembly or part.symbol not in {"Device:R", "Device:R_US"}
                    or len(contacts[ref]) != 2 or sum(contacts[ref].values()) != 2
                    or {pad for pad, _, _ in contacts[ref]} != {"1", "2"}
                    or {net for _, net, _ in contacts[ref]} != {line, vdd}
                    or {sheet for _, _, sheet in contacts[ref]} != {part.sheet}):
                yield f"E_I2C_SWITCH_CONTACT {ref}.{pin}: unexpected contact on {line}"
                continue
            try:
                bounds = resistance_bounds(part.value)
            except ValueError as exc:
                yield f"E_I2C_BIAS {ref}: {exc}"
                continue
            if part.lcsc:
                if part.lcsc not in catalog:
                    catalog[part.lcsc] = _qwiic_catalog_part(part.lcsc)
                if mismatch := _qwiic_catalog_mismatch(part, *catalog[part.lcsc], bounds):
                    yield f"E_I2C_BIAS {ref}: {mismatch}"
            pulls[line].append(bounds)

    for channel, pair in enumerate(segments):
        addresses = segment_addresses[pair]
        if not 1 <= sum(map(len, addresses.values())) <= 2:
            yield f"E_I2C_SWITCH_TOPOLOGY {switch.ref}: channel {channel} must carry 1–2 qualified targets"
        for address, refs in sorted(addresses.items()):
            if len(refs) > 1 or address == SWITCH_ADDRESS:
                yield (f"E_I2C_ADDRESS_COLLISION {switch.ref} channel {channel}: "
                       f"{', '.join(sorted(refs))} conflict at active address {address:#04x}")
        for root, line in zip(upstream, pair, strict=True):
            try:
                check_switched_bias(f"{switch.ref} channel {channel} {root}/{line}", pulls[root], pulls[line], 3.3)
            except ValueError as exc:
                yield f"E_I2C_BIAS {exc}"


# Reviewed feature vocabulary that marks a device with directly wired analog
# inputs, whose pin limits the reviewed record must publish for §9.44.
_ANALOG_INPUT_FEATURES = frozenset({"adc"})


def _requirement_parameters_by_ref(architecture, bom) -> dict[str, dict]:
    """The architecture requirement parameters that own each BOM reference.

    A device's declared address lives on the requirement that demands it (the
    recipe instance names that requirement), never on the part row, so the
    address assignment is read back from the architecture the design committed.
    """
    by_id = {
        requirement.id: requirement
        for requirement in (getattr(architecture, "requirements", None) or ())
    }
    owners: dict[str, set[str]] = defaultdict(set)
    for ownership in getattr(bom, "recipe_ownership", None) or ():
        for ref in ownership.refs:
            owners[ref].update(ownership.requirement_ids)
    for part in bom.parts:
        for requirement_id in (
            getattr(part, "recipe_instance", None),
            getattr(part, "lowering_requirement_id", None),
        ):
            if requirement_id:
                owners[part.ref].add(requirement_id)
    resolved: dict[str, dict] = {}
    for ref, requirement_ids in owners.items():
        parameters: dict = {}
        for requirement_id in sorted(requirement_ids):
            requirement = by_id.get(requirement_id)
            if requirement is None:
                continue
            parameters.update(getattr(requirement, "parameters", None) or {})
        resolved[ref] = parameters
    return resolved


def check_reviewed_i2c_address_assignments(architecture, bom) -> CheckResult:
    """§9.43 — one reviewed address per I2C device on a shared bus.

    An addressable peripheral answers at one address per strap its reviewed
    record supports, so two of them that share a bus and strap the same net
    cannot both be reached, and one bus can never carry more of a family than
    the record has straps. Both are read from the composed nets and the
    reviewed record; a device name or net name is never evidence.

    A device whose record declares no address-strap contract is not judged on
    a direct bus, but an addressable I2C device in that state is named as
    unproven. A reviewed switch additionally requires a complete fitted
    topology under its one-hot firmware contract.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    parameters_by_ref = _requirement_parameters_by_ref(architecture, bom)
    buses: dict[tuple[str, str], list[dict]] = defaultdict(list)
    gaps: list[str] = []
    direct = {}
    bad: list[str] = []
    switch_parts = []
    for part in bom.parts:
        if _claims_i2c_switch(part):
            switch_parts.append(part)
            continue
        fact = _reviewed_fact_for_part(part)
        if fact is None:
            continue
        wired = nets.get(part.ref) or {}
        sda = _pin_number_named(info, part.ref, _fact_pin_name(fact, "sda") or "SDA")
        scl = _pin_number_named(info, part.ref, _fact_pin_name(fact, "scl") or "SCL")
        sda_net = wired.get(sda) if sda else None
        scl_net = wired.get(scl) if scl else None
        if sda_net is None or scl_net is None:
            continue  # not wired to a bus: no address to collide with
        contract = (fact.get("support_network") or {}).get("address_strap")
        if not isinstance(contract, dict):
            if set(fact.get("physical_features") or ()) & _I2C_ADDRESSABLE_FEATURES:
                gaps.append(
                    f"E_I2C_ADDRESS_UNREVIEWED {part.ref}: reviewed "
                    f"{_reviewed_name(fact)!r} is an addressable I2C device but its record "
                    "declares no address-strap contract"
                )
            continue
        local = False
        if contract.get("binary_ports") and getattr(part, "recipe_id", None):
            from kicraft.design.recipes.i2c import strap_options
            from kicraft.design.recipes.registry import get_recipe

            try:
                definition = get_recipe(part.recipe_id)
            except (KeyError, ValueError):
                bad.append(f"E_I2C_DOMAIN {part.ref}: unrecognized target recipe")
                continue
            local = bool(strap_options(definition))
            if local:
                supply = wired.get(fact["port_pins"]["vdd"])
                if sda_net == scl_net:
                    bad.append(f"E_I2C_DOMAIN {part.ref}: SDA and SCL must be distinct")
                for line in (sda_net, scl_net):
                    if not supply or direct.setdefault(line, supply) != supply:
                        bad.append(f"E_I2C_DOMAIN {part.ref}: {line} does not share the target supply")
        if 'base' in contract and (bits := contract.get('binary_ports')):
            # Decode the physical contacts independently of recipe choices.
            # Distinct supply-net names are not distinct binary levels.
            pins = fact['port_pins']
            low, high = wired.get(pins['ground']), wired.get(pins['vdd'])
            levels = [wired.get(pins[bit]) for bit in bits]
            address = None
            if low and high and low != high and all(net in (low, high) for net in levels):
                address = contract['base'] + sum(1 << i for i, net in enumerate(levels) if net == high)
            buses[(sda_net, scl_net)].append({
                'ref': part.ref, 'identity': fact['identity'], 'address': address,
                'strap_net': f'0x{address:02x}' if address is not None else None,
                'straps': tuple(f'0x{contract["base"] + n:02x}' for n in range(1 << len(bits))),
            })
            continue
        straps = tuple(str(value) for value in (contract.get("straps") or ()))
        if not straps:
            gaps.append(
                f"E_I2C_ADDRESS_UNREVIEWED {part.ref}: reviewed {_reviewed_name(fact)!r} "
                "declares an address strap pin but no supported strap list"
            )
        pin = _pin_number_named(info, part.ref, str(contract.get("pin") or "").upper())
        declared = parameters_by_ref.get(part.ref) or {}
        strap_net = wired.get(pin) if pin else None
        address = declared.get("i2c_address")
        if mode := contract.get("mode_tie"):
            def port_net(role):
                return wired.get(_pin_number_named(info, part.ref, _fact_pin_name(fact, role) or ""))

            select, rail = map(port_net, mode)
            if not rail or select != rail:
                # A shared serial pad pair alone does not establish I2C mode.
                (bad if local else gaps).append(f"E_I2C_MODE_UNPROVEN {part.ref}: no fixed I2C mode tie")
                continue
            matches = [value for role, value in contract["addresses"].items()
                       if strap_net and port_net(role) == strap_net]
            if len(matches) != 1 or (address is not None and address != matches[0]):
                strap_net = None
            else:
                address = matches[0]
                # Different VDDIO nets still select the same address on a shared bus.
                strap_net = f"0x{address:02x}"
        buses[(sda_net, scl_net)].append({
            "ref": part.ref,
            "identity": str(
                fact.get("identity") or fact.get("family") or fact.get("mpn") or part.ref
            ),
            "strap_net": strap_net,
            "straps": straps,
            "address": address,
        })
    if architecture is not None or switch_parts:
        bad.extend(_switched_i2c_defects(architecture, bom, nets, switch_parts))
    if direct:
        bad.extend(_direct_bus_bias_defects(architecture, bom, nets, direct))
    for (sda_net, _scl_net), devices in sorted(buses.items()):
        by_identity: dict[str, list[dict]] = defaultdict(list)
        for device in devices:
            by_identity[device["identity"]].append(device)
        for identity, group in sorted(by_identity.items()):
            straps = sorted({strap for device in group for strap in device["straps"]})
            if straps and len(group) > len(straps):
                names = ", ".join(sorted(str(device["ref"]) for device in group))
                bad.append(
                    f"E_I2C_ADDRESS_CAPACITY {sda_net}: {len(group)} reviewed {identity!r} "
                    f"device(s) ({names}) share the bus, but the record supports only "
                    f"{len(straps)} distinct address strap(s) ({', '.join(straps)}), so at "
                    "least two must answer at the same address"
                )
            reached: dict[str, list[str]] = defaultdict(list)
            for device in group:
                if device["strap_net"] is None:
                    bad.append(
                        f"E_I2C_ADDRESS_UNPROVEN {device['ref']}: reviewed {identity!r} "
                        "declares an address strap pin, but it has no consistent supported tie, so "
                        "its address is unproven"
                    )
                    continue
                reached[str(device["strap_net"])].append(str(device["ref"]))
            for strap_net, refs in sorted(reached.items()):
                if len(refs) < 2:
                    continue
                declared_addresses = sorted({
                    str(device["address"])
                    for device in group
                    if str(device["strap_net"]) == strap_net and device["address"] is not None
                })
                where = f" (declared {', '.join(declared_addresses)})" if declared_addresses else ""
                bad.append(
                    f"E_I2C_ADDRESS_COLLISION {sda_net}: {', '.join(sorted(refs))} strap "
                    f"ADDR to {strap_net!r}{where}; reviewed {identity!r} answers at one "
                    "address per strap, so they cannot be reached independently"
                )
    message = (
        "every addressable I2C device on a shared bus has a distinct reviewed address"
        if not bad
        else f"{len(bad)} I2C address assignment defect(s)"
    )
    if gaps:
        message = f"{message}; {len(gaps)} device(s) without reviewed address data: " + "; ".join(gaps)
    return CheckResult("9.43 reviewed I2C address assignments", not bad, message, bad)


def _direct_bus_bias_defects(architecture, bom, nets, direct):
    """Count the actual parallel paths, including any not supplied by the targets."""
    from kicraft.design.qwiic import resistance_bounds
    from kicraft.design.recipes.i2c import check_bias

    pulls = defaultdict(list)
    catalog = {}
    for part in bom.parts:
        pins = nets.get(part.ref, {})
        if not part.assembly or not _qwiic_resistor(part):
            continue
        for line in direct.keys() & pins.values():
            if len(pins) != 2 or set(pins.values()) != {line, direct[line]}:
                yield f"E_I2C_BIAS {part.ref}: invalid resistor path on {line}"
                continue
            try:
                bounds = resistance_bounds(part.value)
            except ValueError as exc:
                yield f"E_I2C_BIAS {part.ref}: {exc}"
                continue
            if part.lcsc:
                if part.lcsc not in catalog:
                    catalog[part.lcsc] = _qwiic_catalog_part(part.lcsc)
                if mismatch := _qwiic_catalog_mismatch(part, *catalog[part.lcsc], bounds):
                    yield f"E_I2C_BIAS {part.ref}: {mismatch}"
            pulls[line].append(bounds)
    for line, supply in direct.items():
        voltage = architecture.rail_voltages.get(supply)
        if not voltage or voltage <= 0:
            yield f"E_I2C_DOMAIN {line}: missing positive supply voltage"
            continue
        try:
            check_bias(line, pulls[line], voltage)
        except ValueError as exc:
            yield f"E_I2C_BIAS {exc}"


def _qwiic_controller_pins(
    selection: RecipeSelection, sda: str, scl: str,
) -> tuple[set[str], set[str]]:
    """Resolve controller pads from reviewed logical contacts and allocations."""
    from kicraft.design.recipes.pin_allocator import FIXED_INTERFACES, peripheral_pin_lanes
    from kicraft.design.recipes.registry import get_recipe

    definition = get_recipe(selection.recipe)
    pads = []
    for (aliases, capability), net in zip(FIXED_INTERFACES["i2c_controller"], (sda, scl), strict=True):
        fixed = {
            pin for port, pin in (definition.fixed_port_pins or {}).items() if port in aliases
        }
        static = {
            spec.pin for spec in definition.pins
            if spec.role == "mcu" and spec.net in aliases
            and selection.port_bindings.get(spec.net) == net
        }
        static.update(
            pin for port, pin in (definition.fixed_port_pins or {}).items()
            if port in aliases and selection.port_bindings.get(port) == net
        )
        allocatable = {
            pin.pin for pin in definition.allocatable_pins if pin.role == "mcu"
            and capability in pin.capabilities and not pin.reserved and not pin.input_only
        }
        allocated = {
            row.pin for row in selection.pin_allocations
            if row.net == net and row.capability == capability and row.pin in allocatable
        }
        pins = static | allocated
        pads.append(pins if not fixed or pins == fixed else set())
    lanes = peripheral_pin_lanes(definition, "i2c_controller")
    if lanes is not None and all(len(group) == 1 for group in pads):
        sda_pad, scl_pad = (next(iter(group)) for group in pads)
        if sda_pad not in lanes or scl_pad not in lanes or lanes[sda_pad] != lanes[scl_pad]:
            return set(), set()
    return pads[0], pads[1]


def _qwiic_resistor(part: BomPart) -> bool:
    return (
        part.footprint.startswith(("Resistor_SMD:", "Resistor_THT:"))
        or _ref_prefix(part.ref) in {"R", "RN"}
        or (part.symbol.startswith("Device:") and (
            part.symbol == "Device:R" or part.symbol.startswith("Device:R_")
        ))
    )


def _qwiic_catalog_mismatch(
    part: BomPart, candidate: dict | None, parameters: dict | None,
    specified_bounds: tuple[float, float],
) -> str | None:
    from kicraft.design.qwiic import resistance_bounds
    from kicraft.parts_library.jlcparts import is_multi_element_array

    if candidate is None or parameters is None:
        return "no verified local catalog part and parametric record"
    package = re.search(r"_(\d{3,4})(?:_|$)", part.footprint.split(":", 1)[-1])
    if not package or candidate.get("package") != package[1] or is_multi_element_array(candidate):
        return "catalog package is not the reviewed single resistor footprint"
    attributes = parameters["attributes"]
    nominal = _resistance_ohms(str(attributes.get("Resistance", "")))
    if nominal is None or nominal != _resistance_ohms(part.value):
        return "catalog resistance does not match the fitted value"
    tolerance = re.fullmatch(r"±\s*(\d+(?:\.\d+)?)\s*%", str(attributes.get("Tolerance", "")).strip())
    if not tolerance or not 0 < float(tolerance[1]) <= 5:
        return "catalog initial tolerance is not verified"
    r_min, r_max = resistance_bounds(f"{nominal:g} {tolerance[1]}%")
    if r_min < specified_bounds[0] or r_max > specified_bounds[1]:
        return "catalog initial tolerance exceeds the planned component tolerance"
    # The review envelope reserves 0.5 percentage points for temperature.
    # 100 ppm/°C covers a 50 °C element-temperature change from characterization.
    tcr = re.fullmatch(
        r"±\s*(\d+(?:\.\d+)?)\s*ppm\s*/\s*(?:°C|℃|K)",
        str(attributes.get("Temperature Coefficient", "")).strip(), re.I,
    )
    if not tcr or float(tcr[1]) > 100:
        return "catalog temperature coefficient is outside the reviewed drift allowance"
    return None


def _qwiic_catalog_part(lcsc: str) -> tuple[dict | None, dict | None]:
    import sqlite3

    from kicraft.parts_library import jlcparts

    try:
        return jlcparts.lookup(lcsc), jlcparts.parameters(lcsc)
    except sqlite3.Error:
        return None, None


def check_qwiic_bus_contracts(architecture: Architecture, bom: BOM) -> CheckResult:
    """Reprove the reviewed bus against actual fitted parts, pad nets and ownership."""
    from kicraft.design.qwiic import (
        LOW_V, MIN_SINK_A, QWIIC_FAMILIES, STANDARD_RISE_S, QwiicContractError,
        derive_qwiic_contracts, is_i2c_bus_connector, resistance_bounds,
    )

    name = "External I2C bus contracts"

    def failed(message: str) -> CheckResult:
        return CheckResult(name, False, "External I2C bus construction is unproven", [message])

    rows = architecture.i2c_bus_contracts
    if not rows:
        if any(is_i2c_bus_connector(req) for req in architecture.requirements) or any(
            part.resolution_id == "qwiic-i2c-connector@1" for part in bom.parts
        ):
            return failed("E_QWIIC_CONTRACT_MISSING: reconstruct the architecture and regenerate BOM/wiring")
        return CheckResult(name, True, "No reviewed external I2C bus")

    try:
        compiled = derive_qwiic_contracts(architecture)
    except QwiicContractError as exc:
        return CheckResult(name, False, str(exc), diagnostic=exc.diagnostic)
    except (KeyError, ValueError) as exc:
        return failed(f"E_QWIIC_CONTRACT_INVALID: {exc}")
    if compiled.i2c_bus_contracts != rows or compiled.requirements != architecture.requirements:
        return failed("E_QWIIC_CONTRACT_CHANGED: compiled bus or bias owners differ; "
                      "recommit the architecture and regenerate BOM/wiring")

    from kicraft.design.lowering import verified_lowering
    from kicraft.design.recipes.registry import complete_unused_published_ports, expand_selections

    owners = {
        owner for row in rows for owner in
        (row.controller_requirement, *row.connector_requirements, *row.bias_owners)
    }
    owners.update(row.external_target_requirement for row in rows if row.external_target_requirement)
    requirements = {req.id: req for req in architecture.requirements if req.id in owners}
    by_ref = {part.ref: part for part in bom.parts}
    if len(by_ref) != len(bom.parts):
        return failed("E_QWIIC_OWNER_INVALID: duplicate BOM references")
    # Counters, not last-write-wins net maps: duplicate, crossed, NC+connected
    # and extra contacts must all fail, including on the controller's return pads.
    contacts: dict[str, Counter[tuple[str, str | None, str]]] = defaultdict(Counter)
    for connection in bom.connections:
        for ep in connection.endpoints:
            contacts[ep.ref][ep.pin, connection.net_name, connection.sheet] += 1
    for ep in bom.no_connect_pins:
        if ep.ref in by_ref:
            contacts[ep.ref][ep.pin, None, by_ref[ep.ref].sheet] += 1
    recipe_manifests = defaultdict(list)
    for manifest in bom.recipe_ownership:
        recipe_manifests[manifest.instance].append(manifest)
    lowerer_pins = defaultdict(Counter)
    for pin in bom.lowerer_ownership:
        lowerer_pins[pin.requirement_id][pin.ref, pin.pin, pin.net, pin.owner, pin.owner_id] += 1

    # The BOM allocates recipe references first, in architecture selection
    # order. Replay that exact expansion, including implicit no-connects.
    try:
        expansions = complete_unused_published_ports(
            (expansion for expansion in expand_selections(architecture.recipe_selections)
             if owners.intersection(expansion.selection.requirement_ids)),
            architecture,
        )
    except (KeyError, ValueError) as exc:
        return failed(f"E_QWIIC_OWNER_INVALID: {exc}")
    owner_parts: dict[str, list[BomPart]] = {}
    controller_selections = {}
    for expansion in expansions:
        selection = expansion.selection
        own = owners.intersection(selection.requirement_ids)
        manifests = recipe_manifests[selection.instance]
        if len(own) != 1 or own.intersection(owner_parts) or len(manifests) != 1:
            return failed(f"E_QWIIC_OWNER_INVALID: {selection.instance!r} has ambiguous recipe ownership")
        (owner,) = own
        (manifest,) = manifests
        expected = expansion.ownership
        if (
            manifest.recipe != expected.recipe
            or manifest.requirement_ids != expected.requirement_ids
            or Counter(manifest.refs) != Counter(expected.refs)
            or manifest.port_bindings != expected.port_bindings
            or manifest.pin_allocations != expected.pin_allocations
            or {(pin.ref, pin.pin): pin for pin in manifest.pins}
            != {(pin.ref, pin.pin): pin for pin in expected.pins}
            or len(manifest.pins) != len(expected.pins)
        ):
            return failed(f"E_QWIIC_OWNER_INVALID: {owner!r} recipe contact manifest differs")
        sheets = {part.ref: part.sheet for part in expansion.parts}
        expected_contacts = defaultdict(Counter)
        for pin in expected.pins:
            expected_contacts[pin.ref][pin.pin, pin.net, sheets[pin.ref]] += 1
        fitted = []
        for expected_part in expansion.parts:
            ref = expected_part.ref
            part = by_ref.get(ref)
            if part is None or any(
                getattr(part, field) != getattr(expected_part, field) for field in (
                    "resolution_source", "resolution_id", "recipe_id", "recipe_instance",
                    "recipe_role", "value", "symbol", "footprint", "mpn", "sheet", "assembly",
                )
            ):
                return failed(f"E_QWIIC_OWNER_INVALID: {owner!r} expected fitted {ref} "
                              f"({expected_part.recipe_role}, {expected_part.value})")
            wanted = expected_contacts[ref]
            if contacts[ref] != wanted:
                missing = sorted(f"{ref}.{pin}={net}" for pin, net, _ in wanted - contacts[ref])
                extra = sorted(f"{ref}.{pin}={net}" for pin, net, _ in contacts[ref] - wanted)
                return failed(f"E_QWIIC_CONTACT_INVALID: {owner!r} missing {missing[:6]}, "
                              f"unexpected {extra[:6]}")
            fitted.append(part)
        owner_parts[owner] = fitted
        controller_selections[owner] = selection

    for owner in sorted(owners - owner_parts.keys()):
        lowered = verified_lowering(requirements[owner], bom)
        if lowered is None:
            refs = [p.ref for p in bom.parts if p.lowering_requirement_id == owner]
            return failed(f"E_QWIIC_CONTACT_INVALID: {owner!r} fitted parts or contacts differ "
                          f"from its lowerer ({', '.join(refs) or 'no fitted refs'})")
        artifact, refs = lowered
        expected_pins = Counter(
            (refs[pin.role, pin.index], pin.pin, pin.net, "lowerer", artifact.lowerer_id)
            for pin in artifact.pins
        )
        expected_pins.update(
            (refs[pin.role, pin.index], pin.pin, None, "lowerer", artifact.lowerer_id)
            for pin in artifact.no_connects
        )
        if lowerer_pins[owner] != expected_pins:
            return failed(f"E_QWIIC_OWNER_INVALID: {owner!r} lowerer contact manifest differs")
        owner_parts[owner] = [by_ref[ref] for ref in refs.values()]

    transfers = {net.name: {ep.sheet for ep in net.endpoints} for net in architecture.inter_sheet_nets}
    catalog_parts: dict[str, tuple[dict | None, dict | None]] = {}
    for row in rows:
        lines = (row.sda, row.scl)
        owner = row.controller_requirement
        if row.external_target_requirement:
            # The host is off-board. Both the inlet and the target have already
            # passed canonical lowerer replay; also prove exclusive bus contacts.
            targets = [p for p in owner_parts[row.external_target_requirement] if p.lowering_role == "sensor"]
            inlet = owner_parts[owner]
            if (len(targets) != 1 or len(inlet) != 1 or inlet[0].resolution_id != "qwiic-i2c-connector@1"
                    or targets[0].resolution_id != "bme280-i2c-target@1"):
                return failed("E_QWIIC_TARGET_INVALID: missing host entry or target")
            sheets = {targets[0].sheet, inlet[0].sheet}
            if len(sheets) > 1 and any(not sheets <= transfers.get(line, set()) for line in lines):
                return failed("E_QWIIC_TARGET_INVALID: missing host-to-target hierarchy connection")
            allowed_refs = {p.ref for p in (*inlet, *owner_parts[row.external_target_requirement])}
            if any(ref not in allowed_refs and any(net == row.supply_net for _, net, _ in pins)
                   for ref, pins in contacts.items()):
                return failed("E_QWIIC_TARGET_INVALID: unreviewed load on host supply")
            wanted = Counter((str(pin), net, inlet[0].sheet) for pin, net in enumerate(
                (row.reference_net, row.supply_net, *lines), 1))
            if contacts[inlet[0].ref] != wanted:
                return failed("E_QWIIC_CONNECTOR_INVALID: host entry contact mismatch")
            for pin, line in zip(("3", "4"), lines, strict=True):
                actual = Counter((ref, number, sheet) for ref, pins in contacts.items()
                                 for number, net, sheet in pins.elements() if net == line)
                if actual != Counter((p.ref, pin, p.sheet) for p in (targets[0], inlet[0])):
                    return failed("E_QWIIC_TARGET_INVALID: expected a direct unshared SDA/SCL pair")
            continue
        selection = controller_selections.get(owner)
        controllers = [part for part in owner_parts[owner] if part.recipe_role == "mcu"]
        if selection is None or len(controllers) != 1:
            return failed(f"E_QWIIC_CONTROLLER_INVALID: {owner!r} needs one reviewed fitted controller")
        (controller,) = controllers
        controller_pins = defaultdict(set)
        for pin, net, _ in contacts[controller.ref]:
            controller_pins[net].add(pin)
        for line, expected in zip(lines, _qwiic_controller_pins(selection, *lines), strict=True):
            if len(expected) != 1 or controller_pins[line] != expected:
                return failed(f"E_QWIIC_CONTROLLER_INVALID: {controller.ref} lacks a unique "
                              f"reviewed assignment for {line!r}")
        if not all(controller_pins[net] for net in (row.supply_net, row.reference_net)):
            return failed(f"E_QWIIC_CONTROLLER_INVALID: {controller.ref} lacks the I2C supply or return")

        connector_refs = set()
        line_sheets = {controller.sheet}
        for connector in row.connector_requirements:
            fitted = owner_parts[connector]
            qwiic = requirements[connector].family in QWIIC_FAMILIES
            expected = "qwiic-i2c-connector@1" if qwiic else "pin-header@1"
            if len(fitted) != 1 or fitted[0].resolution_id != expected:
                return failed(f"E_QWIIC_CONNECTOR_INVALID: {connector!r} lacks its reviewed connector")
            (part,) = fitted
            if qwiic:
                wanted = Counter(
                    (pin, net, part.sheet) for pin, net in zip(
                        ("1", "2", "3", "4"), (row.reference_net, row.supply_net, *lines), strict=True
                    )
                )
                if contacts[part.ref] != wanted:
                    return failed(f"E_QWIIC_CONNECTOR_INVALID: {part.ref} must carry return, supply, "
                                  "SDA and SCL on contacts 1–4 respectively")
            connector_refs.add(part.ref)
            line_sheets.add(part.sheet)

        expected_bias = {
            part.ref: owner for owner in row.bias_owners for part in owner_parts[owner]
            if _qwiic_resistor(part)
        }
        bias = {line: [] for line in lines}
        bias_owners = set()
        bias_sheets = {line: set(line_sheets) for line in lines}
        for ref, pins in contacts.items():
            actual_nets = {net for _, net, _ in pins}
            touched = actual_nets.intersection(lines)
            if not touched:
                continue
            part = by_ref.get(ref)
            if part is None:
                return failed(f"E_QWIIC_CONTACT_INVALID: {ref} on {sorted(touched)} is not fitted")
            if ref != controller.ref and part.recipe_role == "mcu":
                return failed(f"E_QWIIC_CONTROLLER_INVALID: unplanned controller {ref} on {sorted(touched)}")
            if part.resolution_id == "qwiic-i2c-connector@1" and ref not in connector_refs:
                return failed(f"E_QWIIC_CONNECTOR_INVALID: unplanned port {ref} on {sorted(touched)}")
            if not _qwiic_resistor(part):
                continue
            if ref not in expected_bias:
                return failed(f"E_QWIIC_BIAS_UNPLANNED: {ref} across {sorted(touched)} "
                              "has no declared deterministic pull-up owner")
            if (
                not part.assembly or len(touched) != 1 or len(pins) != 2
                or {pin for pin, _, _ in pins} != {"1", "2"}
                or actual_nets != touched | {row.supply_net}
            ):
                return failed(f"E_QWIIC_BIAS_INVALID: {ref} needs one path from SDA or SCL to {row.supply_net!r}")
            (line,) = touched
            try:
                bounds = resistance_bounds(part.value)
            except ValueError as exc:
                return failed(f"E_QWIIC_BIAS_INVALID: {ref}: {exc}")
            # Construction probes have no sourcing result yet. If one exists,
            # a generic BOM specification cannot override the actual SKU.
            if part.lcsc:
                if part.lcsc not in catalog_parts:
                    catalog_parts[part.lcsc] = _qwiic_catalog_part(part.lcsc)
                if mismatch := _qwiic_catalog_mismatch(part, *catalog_parts[part.lcsc], bounds):
                    return failed(f"E_QWIIC_BIAS_CATALOG: {part.ref} {part.lcsc}: {mismatch}")
            bias[line].append(bounds)
            bias_owners.add(expected_bias[ref])
            bias_sheets[line].add(part.sheet)
        for line, sheets in bias_sheets.items():
            if len(sheets) > 1 and not sheets <= transfers.get(line, set()):
                return failed(f"E_QWIIC_CONTACT_INVALID: {line!r} has no joined hierarchy "
                              f"for {', '.join(sorted(sheets))}")

        if row.pullup_policy == "external":
            if any(bias.values()):
                return failed("E_QWIIC_BIAS_INVALID: external-only bus has fitted board pull-ups")
            continue
        if bias_owners != set(row.bias_owners) or not all(bias.values()):
            return failed(f"E_QWIIC_BIAS_INVALID: {lines!r} have missing fitted pull-up owners or paths")
        low = min(1 / math.fsum(1 / r_min for r_min, _ in pulls) for pulls in bias.values())
        high = max(1 / math.fsum(1 / r_max for _, r_max in pulls) for pulls in bias.values())
        if (
            low != row.resistance_min_ohm or high != row.resistance_max_ohm
            or low < (row.rail_max_v - LOW_V) / MIN_SINK_A
            or 0.8473 * high * row.capacitance_pf * 1e-12 > STANDARD_RISE_S
        ):
            return failed(f"E_QWIIC_BIAS_INVALID: {lines!r} fitted worst-case equivalent "
                          f"{low:g}–{high:g} Ω does not meet the declared bus envelope")
    return CheckResult(name, True, f"{len(rows)} reviewed external I2C bus contract(s) proven")


# A datasheet limit is compared against a typed rail: an input exactly at the
# absolute maximum is at the limit, not above it, so binary float arithmetic
# (3.3 + 0.3 == 3.5999999999999996) must not turn "at the rating" into a refusal.
_LIMIT_COMPARISON_TOLERANCE_V = 1e-6


def check_reviewed_analog_input_ranges(architecture, bom) -> CheckResult:
    """§9.44 — a direct analog input may not exceed the device's own supply.

    An ADC's PGA chooses a full-scale conversion range; it neither extends nor
    protects the pin. The reviewed record carries the input absolute-maximum
    margin against the device's own reference supply (and its return), so a
    typed rail above ``VDD + margin`` on an analog input is a contradiction no
    downstream choice can resolve.

    A device whose record declares no input-range contract is not judged, but an
    analog-input device in that state is named in the message rather than
    silently skipped.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    gaps: list[str] = []
    for part in bom.parts:
        fact = _reviewed_fact_for_part(part)
        if fact is None:
            continue
        contract = (fact.get("support_network") or {}).get("analog_input")
        if not isinstance(contract, dict):
            if set(fact.get("physical_features") or ()) & _ANALOG_INPUT_FEATURES:
                gaps.append(
                    f"E_ANALOG_INPUT_RANGE {part.ref}: reviewed {_reviewed_name(fact)!r} has "
                    "direct analog inputs but its record declares no input-range contract"
                )
            continue
        pin_names = tuple(str(name) for name in (contract.get("pins") or ()))
        if not pin_names:
            continue
        wired = nets.get(part.ref) or {}

        def _wired_voltage(pin_key: str) -> tuple[str | None, float | None]:
            number = _pin_number_named(info, part.ref, str(contract.get(pin_key) or "").upper())
            net = wired.get(number) if number else None
            if net is None:
                return None, None
            return net, _fact_number(architecture.rail_voltages, net)

        reference_net, reference_voltage = _wired_voltage("reference_pin")
        ground_net, ground_voltage = _wired_voltage("ground_pin")
        above = _fact_number(contract, "above_reference_margin_v")
        below = _fact_number(contract, "below_ground_margin_v")
        unproven = False
        for pin_name in pin_names:
            number = _pin_number_named(info, part.ref, pin_name.upper())
            if number is None:
                gaps.append(
                    f"E_ANALOG_INPUT_RANGE {part.ref}: reviewed {_reviewed_name(fact)!r} names "
                    f"input {pin_name} but the loaded symbol exposes no such pin"
                )
                continue
            net = wired.get(number)
            if net is None:
                continue
            voltage = _fact_number(architecture.rail_voltages, net)
            if voltage is None:
                continue  # an untyped analog signal is unknown, never guessed
            if reference_voltage is None or above is None or ground_voltage is None or below is None:
                unproven = True
                continue
            if voltage > reference_voltage + above + _LIMIT_COMPARISON_TOLERANCE_V:
                bad.append(
                    f"E_ANALOG_INPUT_RANGE {part.ref}.{number}: {pin_name} is wired to {net!r}, "
                    f"typed {voltage:g}V, on reviewed {_reviewed_name(fact)!r} whose supply "
                    f"{reference_net!r} is {reference_voltage:g}V; the input absolute maximum is "
                    f"{reference_voltage + above:g}V and the PGA full-scale setting is not input "
                    "protection"
                )
            elif voltage < ground_voltage - below - _LIMIT_COMPARISON_TOLERANCE_V:
                bad.append(
                    f"E_ANALOG_INPUT_RANGE {part.ref}.{number}: {pin_name} is wired to {net!r}, "
                    f"typed {voltage:g}V, below the {ground_net!r} return of reviewed "
                    f"{_reviewed_name(fact)!r} ({ground_voltage:g}V); the input absolute minimum "
                    f"is {ground_voltage - below:g}V"
                )
        if unproven:
            gaps.append(
                f"E_ANALOG_INPUT_RANGE {part.ref}: reviewed {_reviewed_name(fact)!r} has a typed "
                "analog input, but its supply/reference rail is not typed, so its input range is "
                "unproven"
            )
    message = (
        "every typed analog input is within the reviewed device input limits"
        if not bad
        else f"{len(bad)} analog input(s) outside the reviewed device input limits"
    )
    if gaps:
        message = f"{message}; {len(gaps)} device(s) with unproven input data: " + "; ".join(gaps)
    return CheckResult("9.44 reviewed analog input ranges", not bad, message, bad)


# The reference domain belongs to the port that *is* the return: a supply port
# already carries its rail, and the derivation refuses two nets on one port
# (`conflicting_port_binding`), so a rail-bound port can never also declare its
# domain. These are the published return ports of each side.
_INPUT_RETURN_PORT_KEYS = ("input_return", "input_negative", "gnd", "ground")
_OUTPUT_RETURN_PORT_KEYS = ("output_common", "output_return", "gnd_out")


def _requirement_reference_domain(
    requirement, port: str, *, returns: tuple[str, ...] = ()
) -> str | None:
    """The declared reference domain of one side of a requirement.

    An explicit domain on the checked port wins; otherwise the side's own return
    port carries it; otherwise the design's single ground is the reference. A
    design with no separate return port therefore keeps the common-return
    behaviour, and an isolated conversion must declare both sides explicitly.
    """
    claim = getattr(requirement, "declared_interface", None)
    if claim is not None:
        for key in (port, *returns):
            matches = [
                row.reference_domain
                for row in claim.ports
                if row.key == key and row.reference_domain
            ]
            if len(matches) == 1:
                return matches[0]
    else:
        # Reviewed lowerers bind returns directly; they have no model-authored
        # interface claim. Conflicting bindings are not a proven domain.
        domains = {requirement.ports[key] for key in returns if requirement.ports.get(key)}
        if domains:
            return next(iter(domains)) if len(domains) == 1 else None
    gnd = requirement.ports.get("gnd")
    return gnd if gnd else None


def _reviewed_transfer_edges(bom, info, nets) -> dict[str, set[str]]:
    """Direct energy-transfer edges, excluding C/R/control connectivity."""
    graph: dict[str, set[str]] = defaultdict(set)
    for part in bom.parts:
        # A series inductor is an explicitly conductive power element.  A
        # capacitor and a resistor (including a PD VDD feed) are never accepted
        # as a source-to-load transfer witness.
        if _ref_prefix(part.ref) == "L":
            pair = _two_terminal_part_nets(part, nets)
            if pair is not None:
                graph[pair[0]].add(pair[1])
                graph[pair[1]].add(pair[0])
        fact = _reviewed_fact_for_part(part)
        if fact is None:
            continue
        transfer = fact.get("power_transfer") or {}
        if not isinstance(transfer, dict):
            continue
        paths = transfer.get("paths")
        if not isinstance(paths, (list, tuple)):
            paths = (transfer,)
        for path in paths:
            if not isinstance(path, dict):
                continue
            source_name = str(path.get("from_pin") or "").upper() or _fact_pin_name(fact, "vin")
            dest_name = str(path.get("to_pin") or "").upper() or _fact_pin_name(fact, "ph")
            source_number = _pin_number_named(info, part.ref, source_name) if source_name else None
            dest_number = _pin_number_named(info, part.ref, dest_name) if dest_name else None
            source_net = (nets.get(part.ref) or {}).get(source_number or "")
            dest_net = (nets.get(part.ref) or {}).get(dest_number or "")
            if source_net and dest_net and source_net != dest_net:
                graph[source_net].add(dest_net)
                graph[dest_net].add(source_net)
    return graph


def _transfer_reaches(graph: dict[str, set[str]], source: str, load: str) -> bool:
    pending, seen = [source], {source}
    while pending:
        node = pending.pop()
        if node == load:
            return True
        for neighbor in graph.get(node, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return False


def _requirement_input_key(requirement, bom) -> str | None:
    """The requirement's input port key, under the reviewer's own spelling.

    Conventional keys first.  A reviewed device may name its input differently
    (`input_positive` for a return-referenced converter), so that published key is
    accepted when the requirement binds it.
    """
    ports = requirement.ports
    canonical = next((key for key in ("input", "vin", "vbus") if ports.get(key)), None)
    if canonical:
        return canonical
    published = {
        key
        for part in bom.parts
        if getattr(part, "sheet", None) == requirement.sheet
        if (fact := _reviewed_fact_for_part(part)) is not None
        for key in _INPUT_PORT_KEYS
        if key in (fact.get("pins") or fact.get("port_pins") or {})
    }
    return next(
        (key for key in _INPUT_PORT_KEYS if key in published and ports.get(key)),
        None,
    )


def _recipe_transfer_pairs(requirement, bom) -> list[tuple[str, str]]:
    """Input/output net pairs that a curated recipe transfers between, from the recipe itself.

    A reviewed recipe contributes a path only when its exact components and
    committed pin graph still realize the recipe, and its manifest binds the
    same input/output nets as this requirement.
    """
    from kicraft.design.recipes import get_recipe

    ports = requirement.ports or {}
    pairs: list[tuple[str, str]] = []
    for manifest in getattr(bom, "recipe_ownership", ()) or ():
        if requirement.id not in (getattr(manifest, "requirement_ids", ()) or ()):
            continue
        recipe_id = str(getattr(manifest, "recipe", "") or "")
        try:
            definition = get_recipe(recipe_id)
        except (KeyError, ValueError):
            continue
        names = {port.name for port in definition.ports}
        source_key = next((name for name in ("input", "vin", "vbus") if name in names), None)
        if source_key is None:
            continue
        bindings = getattr(manifest, "port_bindings", {}) or {}
        source_net = ports.get(source_key)
        if not source_net or bindings.get(source_key) != source_net:
            continue
        if not _has_trusted_recipe_topology_witness(requirement, bom, None, manifest=manifest):
            continue
        for key in ("output", "vout", "positive", "positive_output", "negative", "negative_output"):
            target_net = ports.get(key)
            if (key in names and target_net and target_net != source_net
                    and bindings.get(key) == target_net):
                pairs.append((source_net, target_net))
    return pairs


def _independent_receptacle_sources(architecture, bom, pd_requirement) -> set[str]:
    """Rails physically sourced by a different, fully witnessed input receptacle."""
    source_recipes = {
        "usb-c-usb2-device@2": "usb-c-usb2-device",
        "usb-c-5v-sink@2": "usb-c-power-sink",
        "usb-c-pd-receptacle@3": "usb-c-pd-receptacle",
    }
    sources: set[str] = set()
    input_key = _requirement_input_key(pd_requirement, bom)
    pd_input = pd_requirement.ports.get(input_key) if input_key else None
    for peer in architecture.requirements:
        if peer is pd_requirement:
            continue
        source = peer.ports.get("vbus")
        if not source or source == pd_input:
            continue
        for manifest in getattr(bom, "recipe_ownership", ()) or ():
            if (source_recipes.get(getattr(manifest, "recipe", None)) != peer.family.casefold()
                    or (getattr(manifest, "port_bindings", {}) or {}).get("vbus") != source):
                continue
            if _has_trusted_recipe_topology_witness(peer, bom, None, manifest=manifest):
                sources.add(source)
                break
    return sources


def check_reviewed_power_transfer(architecture, bom) -> CheckResult:
    """§9.39 — conversion obligations require a reviewed input-to-output path."""
    info, _ = _pin_info_by_ref(bom)
    graph = _reviewed_transfer_edges(bom, info, _nets_by_ref(bom))
    # Recipe-declared conversions are reviewed evidence too: add their paths before the walk.
    for requirement in architecture.requirements:
        for source_net, dest_net in _recipe_transfer_pairs(requirement, bom):
            graph[source_net].add(dest_net)
    bad: list[str] = []
    from .bench_power import bench_power_defects

    bad.extend(bench_power_defects(architecture, bom, transfer=True))
    nets = _nets_by_ref(bom)
    for requirement in architecture.requirements:
        if requirement.family.casefold() != "k7803m-3v3-reverse-blocked":
            continue
        manifests = [m for m in (getattr(bom, "recipe_ownership", ()) or ())
                     if requirement.id in (m.requirement_ids or ())
                     and m.recipe == K7803M_REVERSE_BLOCKED_RECIPE]
        if len(manifests) != 1 or not _has_trusted_recipe_topology_witness(
                requirement, bom, None, manifest=manifests[0]):
            bad.append(f"E_MOTOR_REVERSE_BOUNDARY {requirement.id}: protected source "
                       "requires the complete connected controller, FET and module topology")
            continue
        manifest = manifests[0]
        owned = [p for p in bom.parts if p.ref in manifest.refs]
        converter = next((p for p in owned if p.recipe_role == "converter"), None)
        fet = next((p for p in owned if p.recipe_role == "reverse_fet"), None)
        from kicraft.design.synthesis.fab_export import extract_lcsc_pin

        if fet is not None and extract_lcsc_pin(getattr(fet, "sourcing_note", None) or "") != "C15127":
            bad.append(f"E_MOTOR_REVERSE_BOUNDARY {requirement.id}: AO3401A must be the "
                       "reviewed AOS C15127, not an identically named device from another manufacturer")
        controller = next((p for p in owned if p.recipe_role == "reverse_controller"), None)
        if (controller is None or "4" in nets.get(controller.ref, {})
                or not any(ep.ref == controller.ref and ep.pin == "4"
                           for ep in (getattr(bom, "no_connect_pins", ()) or ()))):
            bad.append(f"E_MOTOR_REVERSE_BOUNDARY {requirement.id}: controller STAT must be open")
        raw = (nets.get(converter.ref) or {}).get("3") if converter else None
        output = requirement.ports.get("output")
        ground = requirement.ports.get("gnd")
        if not raw or not output or raw == output or fet is None:
            bad.append(f"E_MOTOR_REVERSE_BOUNDARY {requirement.id}: raw and protected rails must be distinct")
            continue
        # Ignore the controlled FET, and look for other conductive paths.  The
        # ordinary conversion walk intentionally ignores resistors and diodes;
        # here either can bypass the reverse boundary, even via several nets.
        other = bom.model_copy(update={"parts": [p for p in bom.parts if p.ref != fet.ref]})
        bypass = _reviewed_transfer_edges(other, info, nets)
        for part in other.parts:
            if _ref_prefix(part.ref) not in {"R", "D", "L", "F", "JP"}:
                continue
            pair = _two_terminal_part_nets(part, nets)
            if pair and ground not in pair:
                bypass[pair[0]].add(pair[1])
                bypass[pair[1]].add(pair[0])
        if ground:
            bypass.pop(ground, None)
            for peers in bypass.values():
                peers.discard(ground)
        if _transfer_reaches(bypass, raw, output):
            bad.append(f"E_MOTOR_REVERSE_BOUNDARY {requirement.id}: conductive path bypasses "
                       "the controlled FET between raw and protected output")
    for requirement in architecture.requirements:
        family = requirement.family.casefold()
        has_power_conversion = any(
            obligation.kind == "conversion"
            and str(getattr(obligation, "input_kind", "")).casefold() in {"power", "voltage"}
            and str(getattr(obligation, "output_kind", "")).casefold() in {"power", "voltage"}
            for obligation in requirement.obligations
        )
        is_reviewed_pd = family in {"usb-pd-fixed-trigger", "usb-pd-selectable-trigger"}
        if not (
            has_power_conversion
            or getattr(requirement, "role", None) == "regulator"
            or is_reviewed_pd
        ):
            continue
        if _claims_constant_current_led(architecture, requirement) and _constant_current_led_ports(
            architecture, requirement
        ):
            # §9.41 owns this loop. Its regulated LED node is reached through the
            # load's own series elements - the sense resistor, the return
            # inductor, and the LED itself - which are deliberately not generic
            # source-to-load transfer witnesses.
            continue
        input_key = _requirement_input_key(requirement, bom)
        input_net = requirement.ports.get(input_key) if input_key else None
        outputs = [
            (key, net)
            for key, net in requirement.ports.items()
            if net
            and key not in _OUTPUT_RETURN_PORT_KEYS
            and (
                key
                in {"output", "vout", "positive", "negative", "positive_output", "negative_output"}
                or "output" in key
            )
        ]
        if is_reviewed_pd:
            independent_sources = _independent_receptacle_sources(architecture, bom, requirement)
            # Propagate ownership only over reviewed transfer paths, never
            # merely because a downstream rail resembles an input's name.
            independent_rails = set(independent_sources)
            pending = list(independent_sources)
            while pending:
                for neighbor in graph.get(pending.pop(), ()):
                    if neighbor not in independent_rails:
                        independent_rails.add(neighbor)
                        pending.append(neighbor)
            outputs.extend(
                (f"{peer.id}:{key}", net)
                for peer in architecture.requirements
                if peer is not requirement
                for key, net in peer.ports.items()
                if net and net not in independent_rails
                and (_net_looks_power(net) or net == input_net)
            )
            # Unknown declared rails still need transfer evidence. Independent
            # input rails and their reviewed descendants have another source.
            outputs.extend(
                ("declared_power_rail", net)
                for net in architecture.power_nets
                if net != input_net
                and net not in independent_rails
                and not _net_is_ground(net)
                and re.search(r"vbus|vout|power", net, re.I)
            )
        if not input_net or not outputs:
            bad.append(
                f"E_POWER_TRANSFER {requirement.id!r}: power conversion/PD claim needs "
                "an actual input/vin/vbus binding and one or more explicit output bindings"
            )
            continue
        isolated_transfer = any(
            isinstance((fact := _reviewed_fact_for_part(part)), dict)
            and isinstance((transfer := fact.get("power_transfer")), dict)
            and (
                bool(transfer.get("isolated"))
                or any(
                    isinstance(path, dict) and path.get("isolated")
                    for path in (transfer.get("paths") or ())
                )
            )
            for part in bom.parts
            if part.sheet == requirement.sheet
        )
        input_domain = _requirement_reference_domain(
            requirement, input_key, returns=_INPUT_RETURN_PORT_KEYS
        )
        for output_key, output_net in outputs:
            output_domain = _requirement_reference_domain(
                requirement, output_key, returns=_OUTPUT_RETURN_PORT_KEYS
            )
            if isolated_transfer:
                if input_domain is None or output_domain is None or input_domain == output_domain:
                    bad.append(
                        f"E_REFERENCE_DOMAIN {requirement.id!r}: reviewed isolated "
                        "conversion requires distinct explicit input/output reference domains"
                    )
                    continue
            elif (
                input_domain is not None
                and output_domain is not None
                and input_domain != output_domain
            ):
                bad.append(
                    f"E_REFERENCE_DOMAIN {requirement.id!r}: input reference {input_domain!r} "
                    f"and output reference {output_domain!r} are distinct; a conversion cannot "
                    "claim a common return without a reviewed isolated-domain model"
                )
                continue
            if not _transfer_reaches(graph, input_net, output_net):
                bad.append(
                    f"E_POWER_TRANSFER {requirement.id!r}: no reviewed source-to-load transfer "
                    f"from {input_net!r} to {output_net!r}; capacitors, control pins, and "
                    "unreviewed placeholders are not power paths"
                )
    return CheckResult(
        "9.39 reviewed source-to-load power transfer",
        not bad,
        "every typed conversion has a reviewed source-to-load path"
        if not bad
        else f"{len(bad)} conversion path/domain contract(s) unproven",
        bad,
    )


def _quantitative_obligation(requirement, *names: str):
    wanted = tuple(name.lower() for name in names)
    matches = [
        obligation
        for obligation in requirement.obligations
        if obligation.kind == "quantitative"
        and any(name in obligation.quantity.lower() for name in wanted)
    ]
    return matches[0] if len(matches) == 1 else None


def _quantity_in(value, unit: str, scales: dict[str, float]) -> float | None:
    if value is None:
        return None
    scale = scales.get((unit or "").strip().lower())
    if scale is None:
        return None
    return value * scale


def check_typed_passive_crossover_values(architecture, bom) -> CheckResult:
    """§9.40 — prove typed first-order passive crossover branches.

    A low-pass inductor must directly join the declared input and low output.
    A high-pass branch, when declared, may use direct parallel capacitors or a
    two-capacitor series chain between its declared endpoints.
    """
    bad: list[str] = []
    for requirement in architecture.requirements:
        if "crossover" not in requirement.family:
            continue
        frequency = _quantitative_obligation(requirement, "cutoff", "frequency")
        impedance = _quantitative_obligation(requirement, "impedance", "load")
        cutoff_hz = (
            _quantity_in(frequency.value, frequency.unit, {"hz": 1.0, "khz": 1e3})
            if frequency is not None and frequency.relation == "equal"
            else None
        )
        load_ohm = (
            _quantity_in(impedance.value, impedance.unit, {"ohm": 1.0, "ω": 1.0, "Ω": 1.0})
            if impedance is not None and impedance.relation == "equal"
            else None
        )
        if cutoff_hz is None or load_ohm is None or cutoff_hz <= 0 or load_ohm <= 0:
            bad.append(
                f"E_PASSIVE_CROSSOVER {requirement.id!r}: require typed equal cutoff "
                "frequency (Hz/kHz) and load impedance (ohm) obligations"
            )
            continue
        input_net = requirement.ports.get("input")
        low_net = (
            requirement.ports.get("low")
            or requirement.ports.get("low_out")
            or requirement.ports.get("lowpass_output")
            or requirement.ports.get("woofer")
        )
        if not input_net or not low_net:
            bad.append(
                f"E_PASSIVE_CROSSOVER {requirement.id!r}: supported low-pass topology "
                "needs explicit input and low/low_out/lowpass_output/woofer ports"
            )
            continue
        candidates = [
            part
            for part in bom.parts
            if part.sheet == requirement.sheet
            and _ref_prefix(part.ref) == "L"
            and (_two_terminal_part_nets(part, _nets_by_ref(bom)) is not None)
            and set(_two_terminal_part_nets(part, _nets_by_ref(bom)) or ()) == {input_net, low_net}
        ]
        expected = load_ohm / (2.0 * 3.141592653589793 * cutoff_hz)
        values = [(part, _inductance_henries(part.value)) for part in candidates]
        if not any(
            inductance is not None and abs(inductance - expected) <= expected * 0.20
            for _, inductance in values
        ):
            rendered = ", ".join(f"{part.ref}={part.value!r}" for part, _ in values) or "none"
            bad.append(
                f"E_PASSIVE_CROSSOVER {requirement.id!r}: low-pass L between "
                f"{input_net!r}/{low_net!r} is {rendered}; {load_ohm:g}ohm at "
                f"{cutoff_hz:g}Hz requires {expected * 1e6:.0f}uH"
            )
        high_net = (
            requirement.ports.get("high")
            or requirement.ports.get("high_out")
            or requirement.ports.get("highpass_output")
            or requirement.ports.get("tweeter")
        )
        if high_net:
            capacitors = [
                (part, pair, _capacitance_farads(part.value))
                for part in bom.parts
                if part.sheet == requirement.sheet
                and _ref_prefix(part.ref) == "C"
                and (pair := _two_terminal_part_nets(part, _nets_by_ref(bom))) is not None
            ]
            expected_cap = 1.0 / (2.0 * 3.141592653589793 * load_ohm * cutoff_hz)
            direct_parallel = [
                (part, value)
                for part, pair, value in capacitors
                if value is not None and set(pair) == {input_net, high_net}
            ]
            equivalent_caps = (
                [
                    (
                        tuple(part for part, _ in direct_parallel),
                        sum(value for _, value in direct_parallel),
                    )
                ]
                if direct_parallel
                else []
            )
            for first, first_pair, first_value in capacitors:
                if first_value is None or input_net not in first_pair:
                    continue
                middle = first_pair[1] if first_pair[0] == input_net else first_pair[0]
                for second, second_pair, second_value in capacitors:
                    if second is first or second_value is None or middle not in second_pair:
                        continue
                    other = second_pair[1] if second_pair[0] == middle else second_pair[0]
                    if other == high_net:
                        equivalent_caps.append(
                            ((first, second), 1.0 / (1.0 / first_value + 1.0 / second_value))
                        )
            if not any(
                abs(equivalent - expected_cap) <= expected_cap * 0.20
                for _, equivalent in equivalent_caps
            ):
                rendered = (
                    ", ".join(
                        "+".join(f"{part.ref}={part.value!r}" for part in parts)
                        for parts, _ in equivalent_caps
                    )
                    or "none"
                )
                bad.append(
                    f"E_PASSIVE_CROSSOVER {requirement.id!r}: high-pass capacitors "
                    f"from {input_net!r} to {high_net!r} are {rendered}; {load_ohm:g}ohm "
                    f"at {cutoff_hz:g}Hz requires {expected_cap * 1e6:.3g}uF equivalent"
                )
    return CheckResult(
        "9.40 typed passive crossover values",
        not bad,
        "typed passive crossover low-pass values match their topology"
        if not bad
        else f"{len(bad)} passive crossover value/topology violation(s)",
        bad,
    )


def _reviewed_high_side_led_loop_contract(fact: dict) -> dict | None:
    """Normalize the complete source-backed high-side LED-current loop contract.

    This is deliberately a narrow, fail-closed bridge from reviewed part
    metadata to both schematic and artifact checks.  A controller which merely
    advertises a sense resistor is not a loop model.
    """
    feedback = fact.get("current_feedback")
    transfer = fact.get("power_transfer")
    support = fact.get("support_network")
    limits = fact.get("operating_limits")
    if not all(isinstance(item, dict) for item in (feedback, transfer, support, limits)):
        return None
    if feedback.get("topology") != "high_side_sense_low_side_switch":
        return None
    sense_pin = _fact_pin_name(feedback, "sense")
    reference_pin = _fact_pin_name(feedback, "reference")
    switch_pin = _fact_pin_name(fact, "switch")
    ground_pin = _fact_pin_name(fact, "ground")
    sense_voltage = _fact_number(feedback, "sense_voltage_v")
    tolerance = _fact_number(feedback, "sense_tolerance")
    continuous_current = _fact_number(limits, "continuous_output_a", "continuous_current_a")
    decoupling = support.get("input_decoupling")
    catch_diode = support.get("catch_diode")
    if not isinstance(decoupling, dict) or not isinstance(catch_diode, dict):
        return None
    decoupling_positive = str(decoupling.get("positive_pin") or "").upper() or None
    decoupling_negative = str(decoupling.get("negative_pin") or "").upper() or None
    decoupling_uf = _fact_number(decoupling, "capacitance_min_uf")
    diode_anode = str(catch_diode.get("anode_pin") or "").upper() or None
    diode_cathode = str(catch_diode.get("cathode_pin") or "").upper() or None
    if (
        not all(
            (
                sense_pin,
                reference_pin,
                switch_pin,
                ground_pin,
                decoupling_positive,
                decoupling_negative,
                diode_anode,
                diode_cathode,
            )
        )
        or sense_voltage is None
        or sense_voltage <= 0
        or tolerance is None
        or not 0 < tolerance < 1
        or continuous_current is None
        or continuous_current <= 0
        or decoupling_uf is None
        or decoupling_uf <= 0
        or str(transfer.get("from_pin") or "").upper() != switch_pin
        or str(transfer.get("to_pin") or "").upper() != ground_pin
        or decoupling_positive != reference_pin
        or decoupling_negative != ground_pin
        or diode_anode != switch_pin
        or diode_cathode != reference_pin
    ):
        return None
    return {
        "topology": feedback["topology"],
        "sense_pin": sense_pin,
        "reference_pin": reference_pin,
        "switch_pin": switch_pin,
        "ground_pin": ground_pin,
        "sense_voltage_v": sense_voltage,
        "sense_tolerance": tolerance,
        "continuous_current_a": continuous_current,
        "input_decoupling": {
            "positive_pin": decoupling_positive,
            "negative_pin": decoupling_negative,
            "capacitance_min_f": decoupling_uf * 1e-6,
        },
        "catch_diode": {"anode_pin": diode_anode, "cathode_pin": diode_cathode},
    }


def _pins_named(info: dict, ref: str, name: str) -> list[str]:
    """Return every physical pin with one reviewed logical name."""
    wanted = name.upper()
    return [
        number
        for number, data in (info.get(ref) or {}).items()
        if str(data.get("name") or "").upper() == wanted
    ]


def _constant_current_led_ports(architecture, requirement) -> dict[str, str] | None:
    """Bind the driver and explicit LED-output requirement ports, never a symbol."""
    input_net = requirement.ports.get("input") or requirement.ports.get("vin")
    gnd_net = requirement.ports.get("gnd") or requirement.ports.get("ground")
    anode_net = requirement.ports.get("led_anode") or requirement.ports.get("set")
    cathode_net = requirement.ports.get("led_cathode")
    if cathode_net is None and anode_net is not None:
        outputs = [
            peer
            for peer in architecture.requirements
            if peer is not requirement
            and peer.sheet == requirement.sheet
            and str(getattr(peer, "role", "")).casefold() == "connector"
            and peer.ports.get("positive") == anode_net
            and peer.ports.get("negative")
        ]
        if len(outputs) == 1:
            cathode_net = outputs[0].ports["negative"]
    if not all((input_net, gnd_net, anode_net, cathode_net)):
        return None
    return {
        "input": input_net,
        "gnd": gnd_net,
        "led_anode": anode_net,
        "led_cathode": cathode_net,
    }


def _has_reviewed_local_led(part) -> bool:
    """Only exact physical LED evidence may make an on-board load an LED."""
    record = _reviewed_identity_for_bom_part(part)
    return record is not None and any(
        "led" in feature.casefold() for feature in getattr(record, "physical_features", ())
    )


def _reviewed_constant_current_led_loop_errors(
    requirement, bom, info, nets, *, ports: dict[str, str] | None = None
) -> list[str]:
    """Return all unproven predicates for one typed LED-current requirement."""
    target = _quantitative_obligation(requirement, "current")
    target_a = (
        _quantity_in(target.value, target.unit, {"a": 1.0, "ma": 1e-3})
        if target is not None and target.relation == "equal"
        else None
    )
    has_conversion = any(obligation.kind == "conversion" for obligation in requirement.obligations)
    if ports is None:
        from types import SimpleNamespace

        ports = _constant_current_led_ports(
            SimpleNamespace(requirements=[requirement]), requirement
        )
    if target_a is None or target_a <= 0 or not has_conversion or ports is None:
        needs = []
        if target_a is None or target_a <= 0:
            needs.append("a positive equal current obligation in A or mA")
        if not has_conversion:
            needs.append("a conversion obligation")
        if ports is None:
            needs.append("explicit input/gnd/led_anode/led_cathode requirement ports")
        return [f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: needs {', '.join(needs)}"]
    supported = [
        (part, fact)
        for part in bom.parts
        if part.sheet == requirement.sheet
        if isinstance((fact := _reviewed_fact_for_part(part)), dict)
        if isinstance(fact.get("current_feedback"), dict)
        # Every reviewed record carries a (possibly empty) `current_feedback`
        # mapping; only one that declares its sense element models the loop. A
        # screw terminal or holder is not a current-feedback controller.
        and fact["current_feedback"].get("sense_pin")
    ]
    if len(supported) != 1:
        return [
            f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: typed {target_a:g}A "
            "constant-current delivery needs exactly one reviewed controller feedback model"
        ]
    controller, fact = supported[0]
    contract = _reviewed_high_side_led_loop_contract(fact)
    if contract is None:
        return [
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: reviewed feedback metadata must "
            "completely define the high_side_sense_low_side_switch loop"
        ]
    bad: list[str] = []
    if target_a > contract["continuous_current_a"]:
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: requested {target_a:g}A exceeds "
            f"reviewed continuous output {contract['continuous_current_a']:g}A"
        )
    if len({ports["input"], ports["gnd"], ports["led_anode"], ports["led_cathode"]}) != 4:
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: input, ground, and distinct "
            "LED anode/cathode requirement ports must be different nets"
        )
        return bad
    pin_nets = nets.get(controller.ref) or {}
    for label, pin_name, expected_net in (
        ("sense", contract["sense_pin"], ports["led_anode"]),
        ("source", contract["reference_pin"], ports["input"]),
    ):
        pins = _pins_named(info, controller.ref, pin_name)
        if len(pins) != 1 or pin_nets.get(pins[0]) != expected_net:
            bad.append(
                f"E_LED_CURRENT_FEEDBACK {controller.ref}: reviewed {label} pin {pin_name} "
                f"must be wired to {expected_net!r}"
            )
    switch_pins = _pins_named(info, controller.ref, contract["switch_pin"])
    ground_pins = _pins_named(info, controller.ref, contract["ground_pin"]) + _pins_named(
        info, controller.ref, "EP"
    )
    if not switch_pins:
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: reviewed switch pin inventory is absent"
        )
    switch_net = pin_nets.get(switch_pins[0]) if switch_pins else None
    if switch_pins and (
        not switch_net or any(pin_nets.get(pin) != switch_net for pin in switch_pins)
    ):
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: all parallel {contract['switch_pin']} "
            "pins must share one wired switch net"
        )
    if not ground_pins or any(pin_nets.get(pin) != ports["gnd"] for pin in ground_pins):
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: all reviewed GND/EP return pins "
            f"must be wired to {ports['gnd']!r}"
        )
    expected_r = contract["sense_voltage_v"] / target_a
    sense_resistors = [
        part
        for part in bom.parts
        if _ref_prefix(part.ref) == "R"
        and _two_terminal_part_nets(part, nets) is not None
        and set(_two_terminal_part_nets(part, nets) or ()) == {ports["led_anode"], ports["input"]}
    ]
    if not any(
        (value := _resistance_ohms(part.value)) is not None
        and abs(value - expected_r) <= expected_r * contract["sense_tolerance"]
        for part in sense_resistors
    ):
        values = ", ".join(f"{part.ref}={part.value!r}" for part in sense_resistors) or "none"
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: direct {contract['sense_pin']}/"
            f"{contract['reference_pin']} sense resistor is {values}; {target_a:g}A "
            f"requires {expected_r:g}ohm"
        )
    inductors = [
        part
        for part in bom.parts
        if _ref_prefix(part.ref) == "L"
        and _two_terminal_part_nets(part, nets) is not None
        and set(_two_terminal_part_nets(part, nets) or ()) == {ports["led_cathode"], switch_net}
    ]
    if not any(
        (value := _inductance_henries(part.value)) is not None and value > 0 for part in inductors
    ):
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: LED cathode {ports['led_cathode']!r} "
            f"needs a positive-valued return inductor to reviewed switch net {switch_net!r}"
        )
    if not any(
        _ref_prefix(part.ref) == "D"
        and (anode := _pin_number_named(info, part.ref, "A")) is not None
        and (cathode := _pin_number_named(info, part.ref, "K")) is not None
        and (part_nets := nets.get(part.ref) or {}).get(anode) == switch_net
        and part_nets.get(cathode) == ports["input"]
        for part in bom.parts
    ):
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: reviewed catch diode must be anode "
            f"at {switch_net!r} and cathode at {ports['input']!r}"
        )
    decoupling = contract["input_decoupling"]
    if not any(
        _ref_prefix(part.ref) == "C"
        and (pair := _two_terminal_part_nets(part, nets)) is not None
        and set(pair) == {ports["input"], ports["gnd"]}
        and (value := _capacitance_farads(part.value)) is not None
        and value >= decoupling["capacitance_min_f"]
        for part in bom.parts
    ):
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {controller.ref}: VIN/GND input decoupling needs at "
            f"least {decoupling['capacitance_min_f'] * 1e6:g}uF"
        )
    local_loads = [
        part
        for part in bom.parts
        if part.sheet == requirement.sheet
        and (anode := _pin_number_named(info, part.ref, "A")) is not None
        and (cathode := _pin_number_named(info, part.ref, "K")) is not None
        and (part_nets := nets.get(part.ref) or {}).get(anode) == ports["led_anode"]
        and part_nets.get(cathode) == ports["led_cathode"]
    ]
    if local_loads and not all(_has_reviewed_local_led(part) for part in local_loads):
        refs = ", ".join(part.ref for part in local_loads)
        bad.append(
            f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: {refs} bridge the requested "
            "LED terminals but lack exact reviewed LED physical identity"
        )
    return bad


def _claims_constant_current_led(architecture, requirement) -> bool:
    """Whether this requirement claims the reviewed constant-current LED loop.

    A named constant-current family is the claim itself.  Mild sheet prose
    ("LED driver, constant current") only counts when the requirement also states
    a typed current or conversion obligation, so a peer connector on the same
    sheet is never read as a driver.
    """
    if "constant-current" in requirement.family:
        return True
    topology = (getattr(architecture, "topologies", None) or {}).get(requirement.sheet, "")
    if "constant" not in topology.lower() or "current" not in topology.lower():
        return False
    return any(
        obligation.kind == "conversion"
        or (obligation.kind == "quantitative" and "current" in obligation.quantity.lower())
        for obligation in requirement.obligations
    )


def check_reviewed_constant_current_led_feedback(architecture, bom) -> CheckResult:
    """§9.41 — prove the complete reviewed constant-current LED power loop."""
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    bad: list[str] = []
    for requirement in architecture.requirements:
        if not _claims_constant_current_led(architecture, requirement):
            continue
        # Resolve external LED terminals from their explicit peer requirement
        # before invoking the reusable electrical predicate.
        ports = _constant_current_led_ports(architecture, requirement)
        if ports is None:
            bad.append(
                f"E_LED_CURRENT_FEEDBACK {requirement.id!r}: needs explicit input/gnd/"
                "led_anode/led_cathode requirement ports"
            )
            continue
        bad.extend(
            _reviewed_constant_current_led_loop_errors(requirement, bom, info, nets, ports=ports)
        )
    return CheckResult(
        "9.41 reviewed constant-current LED feedback",
        not bad,
        "typed constant-current LED power loops are completely realized"
        if not bad
        else f"{len(bad)} constant-current LED feedback contract(s) unproven",
        bad,
    )


def _reviewed_identity_for_bom_part(part):
    """Resolve physical evidence through the canonical fail-closed inventory."""
    from kicraft.design.part_identity import physical_inventory_record

    return physical_inventory_record(
        mpn=getattr(part, "mpn", None),
        symbol=getattr(part, "symbol", None),
        footprint=getattr(part, "footprint", None),
        datasheet=getattr(part, "datasheet", None),
        sourcing_note=getattr(part, "sourcing_note", None),
    )


def _declared_pin_selector(port) -> str | None:
    """The explicit pin selector a declared-interface port carries, else None."""
    return (
        getattr(port, "pin_selector", None)
        or getattr(port, "pin", None)
        or getattr(port, "pin_name", None)
    )


def _declared_port_pin(info, ref: str, port) -> str | None:
    """Resolve an explicit declared-interface selector, never port-name guessing."""
    selector = _declared_pin_selector(port)
    if selector is None:
        return None
    selector = str(selector)
    pins = info.get(ref) or {}
    if selector in pins:
        return selector
    hits = [number for number, data in pins.items() if data["name"] == selector]
    return hits[0] if len(hits) == 1 else None


def _part_is_deterministic_owned(bom, ref: str) -> bool:
    """Whether a recipe/lowerer expansion, not the model's group, owns ``ref``.

    Only those expansions contribute ``bom.connections`` (see
    ``_normalize_bom_stage_response``), so a declared interface can be proven
    from a pin/net comparison exactly when its implementing component is owned
    that way; the model-owned remainder is provable only once the wiring stage
    commits its own connections.
    """
    for manifest in bom.recipe_ownership or []:
        if ref in (getattr(manifest, "refs", None) or ()):
            return True
    for part in bom.parts:
        if part.ref == ref:
            return bool(getattr(part, "recipe_id", None)) or str(
                getattr(part, "resolution_source", "") or ""
            ) in {"recipe", "lowerer"}
    return False


def _part_names_exact_part(part, reviewed_record, exact_part: str | None) -> bool:
    """Whether a BOM part is the exact identity a requirement pinned."""
    from kicraft.design.part_identity import (
        matches_part_identity,
        reviewed_identity_for_order_code,
        reviewed_part,
    )

    if exact_part is None:
        return True
    if reviewed_record is not None:
        requested_record = reviewed_part(reviewed_identity_for_order_code(exact_part))
        if requested_record is not None:
            # A reviewed exact ordering code stays exact. Device/family member
            # matching below must not turn a documented deviation (for example,
            # a different flash capacity) into this requirement's owner.
            return requested_record.identity == reviewed_record.identity
        return matches_part_identity(exact_part, reviewed_record.identity)
    return str(getattr(part, "mpn", "") or "").casefold() == exact_part.casefold()


def _physical_requirement_parts(requirement, bom, reviewed, support_refs: set[str]):
    """Parts that can satisfy one requirement's physical obligations.

    An exact_part pins the principal component, not every supporting component
    of a deterministic circuit. Only refs owned by this requirement's committed
    recipe or independently reconstructed complete lowerer may supply support
    obligations. Model parts remain bound to exact_part evidence.
    """
    return [
        part
        for part in bom.parts
        if part.sheet == requirement.sheet
        and (
            part.ref in support_refs
            or _part_names_exact_part(part, reviewed.get(part.ref), requirement.exact_part)
        )
    ]


def _has_trusted_recipe_topology_witness(
    requirement, bom, component_class: str | None, *, manifest=None, architecture=None,
    exact_owned_contacts: bool = False,
) -> bool:
    """Reconstruct the selected recipe, then prove its exact parts and pin graph.

    Ownership labels alone are not evidence. Use the registered parameterized
    expander rather than its base definition: legitimate variants can add,
    remove, or rewire support parts, but their actual graph must still match.
    """
    from kicraft.design.models import RecipeSelection
    from kicraft.design.part_identity import lowerer_witnesses_physical_class
    from kicraft.design.recipes.registry import complete_unused_published_ports, expand_recipe, get_recipe

    manifests = [
        row
        for row in ([manifest] if manifest is not None
                    else getattr(bom, "recipe_ownership", ()) or ())
        if requirement.id in (getattr(row, "requirement_ids", ()) or ())
    ]
    nets: dict[tuple[str, str], set[str]] = defaultdict(set)
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            nets[(endpoint.ref, endpoint.pin)].add(connection.net_name)
    no_connects = {(ep.ref, ep.pin) for ep in (getattr(bom, "no_connect_pins", ()) or ())}

    def reference_order(part):
        return tuple(int(piece) if piece.isdigit() else piece
                     for piece in re.split(r"(\d+)", str(part.ref)))

    for manifest in manifests:
        recipe_id = str(getattr(manifest, "recipe", "") or "")
        if component_class is not None and not lowerer_witnesses_physical_class(
            recipe_id, component_class
        ):
            continue
        instance = str(getattr(manifest, "instance", "") or "")
        owned = [
            part for part in bom.parts
            if getattr(part, "resolution_source", None) == "recipe"
            and getattr(part, "recipe_id", None) == recipe_id
            and getattr(part, "recipe_instance", None) == instance
        ]
        if {part.ref for part in owned} != set(getattr(manifest, "refs", ()) or ()):
            continue
        try:
            definition = get_recipe(recipe_id)
            bindings = dict(getattr(manifest, "port_bindings", {}) or {})
            if any(
                requirement.ports.get(port.name) not in (None, bindings.get(port.name))
                for port in definition.ports
            ):
                continue
            canonical = expand_recipe(RecipeSelection(
                recipe=recipe_id, instance=instance,
                sheets={role: requirement.sheet for role in definition.required_sheet_roles},
                parameters={
                    key: value
                    for key, value in (getattr(requirement, "parameters", {}) or {}).items()
                    if key in definition.parameter_defaults
                },
                port_bindings=bindings, requirement_ids=[requirement.id],
                pin_allocations=list(getattr(manifest, "pin_allocations", ()) or ()),
            ))
            if architecture is not None:
                # Compare against the same deterministic no-connect completion
                # as the BOM compiler, using authored nets rather than BOM claims.
                canonical, = complete_unused_published_ports((canonical,), architecture)
        except (KeyError, ValueError):
            continue
        actual_roles: dict[str, list[object]] = defaultdict(list)
        expected_roles: dict[str, list[object]] = defaultdict(list)
        for part in owned:
            actual_roles[str(getattr(part, "recipe_role", "") or "")].append(part)
        for part in canonical.parts:
            expected_roles[part.recipe_role].append(part)
        if actual_roles.keys() != expected_roles.keys():
            continue
        ref_map: dict[str, str] = {}
        for role, expected_parts in expected_roles.items():
            actual_parts = sorted(actual_roles[role], key=reference_order)
            expected_parts = sorted(expected_parts, key=reference_order)
            if len(actual_parts) != len(expected_parts) or any(
                any(getattr(actual, field) != getattr(expected, field)
                    for field in ("value", "symbol", "footprint", "mpn", "sheet"))
                or (expected.accessories and getattr(actual, "accessories", ()) != expected.accessories)
                for actual, expected in zip(actual_parts, expected_parts)
            ):
                break
            ref_map.update((expected.ref, actual.ref)
                           for actual, expected in zip(actual_parts, expected_parts))
        else:
            owned_pins = {(str(row.ref), str(row.pin)): row
                          for row in getattr(manifest, "pins", ()) or ()}
            if exact_owned_contacts and len(owned_pins) != len(canonical.ownership.pins):
                continue
            for expected in canonical.ownership.pins:
                key = (ref_map[expected.ref], expected.pin)
                actual = owned_pins.get(key)
                if (
                    actual is None or actual.owner != expected.owner
                    or actual.owner_id != expected.owner_id
                    or actual.requirement_id != requirement.id
                    or actual.net != expected.net
                    or (expected.net is None and (key not in no_connects or key in nets))
                    or (expected.net is not None
                        and (nets.get(key) != {expected.net} or key in no_connects))
                ):
                    break
            else:
                return True
    return False


def _requires_trusted_lowerer_topology(requirement, component_class: str) -> bool:
    """Whether the registered lowerer is the only proof for this physical class."""
    from kicraft.design.lowering import registered_lowerers
    from kicraft.design.part_identity import lowerer_witnesses_physical_class

    family = str(getattr(requirement, "family", "") or "")
    return any(
        family in lowerer.families
        and lowerer_witnesses_physical_class(lowerer.lowerer_id, component_class)
        for lowerer in registered_lowerers()
    )


def _canonical_lowerer_refs(
    requirement, bom, *, component_class: str | None = None
) -> set[str]:
    """Refs proven by the complete canonical lowerer and its actual pin/net graph."""
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.part_identity import lowerer_witnesses_physical_class

    owned = [
        part
        for part in bom.parts
        if getattr(part, "resolution_source", None) == "lowerer"
        and getattr(part, "lowering_requirement_id", None) == requirement.id
    ]
    lowerer_ids = {str(getattr(part, "resolution_id", "") or "") for part in owned}
    if len(lowerer_ids) != 1:
        return set()
    (lowerer_id,) = lowerer_ids
    if component_class is not None and not lowerer_witnesses_physical_class(
        lowerer_id, component_class
    ):
        return set()
    try:
        artifact = lower_requirement(requirement)
    except ValueError:
        return set()
    if artifact is None or artifact.lowerer_id != lowerer_id:
        return set()
    expected = {
        (group.role, index): group for group in artifact.groups for index in range(group.quantity)
    }
    seen: dict[tuple[str, int], object] = {}
    for part in owned:
        role = getattr(part, "lowering_role", None)
        index = getattr(part, "lowering_index", None)
        key = (role, index)
        group = expected.get(key)
        prefix = re.match(r"[A-Z]+", str(getattr(part, "ref", "") or ""))
        if (
            group is None
            or not isinstance(index, int)
            or prefix is None
            or key in seen
            or group.reference_prefix != prefix.group()
            or group.value != getattr(part, "value", None)
            or group.symbol != getattr(part, "symbol", None)
            or group.footprint != getattr(part, "footprint", None)
            or group.assembly != getattr(part, "assembly", True)
            or (group.mpn is not None and group.mpn != getattr(part, "mpn", None))
        ):
            return set()
        seen[key] = part
    if set(seen) != set(expected):
        return set()
    nets = _nets_by_ref(bom)
    if not all(
        nets.get(str(seen[(pin.role, pin.index)].ref), {}).get(str(pin.pin)) == pin.net
        for pin in artifact.pins
    ):
        return set()
    return {str(part.ref) for part in owned}


def _invalid_lowerer_ownership(architecture, bom) -> list[str]:
    """Prove persisted lowerer pin ownership against the committed architecture."""
    from kicraft.design.lowering import lower_requirement

    requirements = {
        requirement.id: requirement for requirement in getattr(architecture, "requirements", ()) or ()
    }
    rows_by_requirement: dict[str, list] = defaultdict(list)
    for row in bom.lowerer_ownership:
        rows_by_requirement[row.requirement_id].append(row)
    invalid: list[str] = []
    for requirement_id, rows in rows_by_requirement.items():
        requirement = requirements.get(requirement_id)
        refs = {row.ref for row in rows}
        canonical_refs = _canonical_lowerer_refs(requirement, bom) if requirement else set()
        if not canonical_refs or not refs <= canonical_refs:
            invalid.extend(f"{row.ref}.{row.pin}" for row in rows)
            continue
        artifact = lower_requirement(requirement)
        parts = {part.ref: part for part in bom.parts if part.ref in canonical_refs}
        if any(part.sheet != requirement.sheet for part in parts.values()):
            invalid.extend(f"{row.ref}.{row.pin}" for row in rows)
            continue
        role_refs = {
            (part.lowering_role, part.lowering_index): part.ref for part in parts.values()
        }
        expected = {
            (role_refs[(pin.role, pin.index)], str(pin.pin), pin.net)
            for pin in artifact.pins
        } | {
            (role_refs[(pin.role, pin.index)], str(pin.pin), None)
            for pin in artifact.no_connects
        }
        declared = {(row.ref, row.pin, row.net) for row in rows}
        actual = {
            (endpoint.ref, endpoint.pin, connection.net_name, connection.sheet)
            for connection in bom.connections for endpoint in connection.endpoints
            if endpoint.ref in canonical_refs
        } | {
            (endpoint.ref, endpoint.pin, None, parts[endpoint.ref].sheet)
            for endpoint in bom.no_connect_pins if endpoint.ref in canonical_refs
        }
        expected_graph = {
            (ref, pin, net, parts[ref].sheet) for ref, pin, net in expected
        }
        if declared != expected or actual != expected_graph:
            invalid.extend(f"{row.ref}.{row.pin}" for row in rows)
    return sorted(set(invalid))


def _has_trusted_lowerer_topology_witness(requirement, bom, component_class: str) -> bool:
    """Prove one complete topology from canonical lowerer-owned BOM parts."""
    return bool(_canonical_lowerer_refs(requirement, bom, component_class=component_class))


def _has_trusted_topology_witness(requirement, bom, component_class: str) -> bool:
    """Whether a lowerer or recipe proves this complete physical topology."""
    return _has_trusted_lowerer_topology_witness(
        requirement, bom, component_class
    ) or _has_trusted_recipe_topology_witness(requirement, bom, component_class)


def _part_implements_physical_class(part, reviewed_record, component_class: str) -> bool:
    """Whether one BOM part implements a demanded physical class.

    A reviewed identity's family and features take precedence over generic
    real-part evidence, including when the requested class is unreviewed.
    Only a part without a reviewed identity can use the existing real-part
    fallback for an uncovered class.
    """
    from kicraft.design.part_identity import (
        has_reviewed_coverage,
        resolved_part_evidence,
        reviewed_record_realizes_class,
    )

    if reviewed_record is None:
        return not has_reviewed_coverage(component_class) and resolved_part_evidence(
            mpn=getattr(part, "mpn", None),
            symbol=getattr(part, "symbol", None),
            footprint=getattr(part, "footprint", None),
        )
    return reviewed_record_realizes_class(reviewed_record, component_class)


def _declared_pin_reaches_port_net(
    *,
    nets: Mapping[str, Mapping[str, str]],
    info: Mapping[str, Mapping[str, dict]],
    own_parts: Mapping[str, object],
    reviewed: Mapping[str, object],
    start_net: str | None,
    target_net: str,
    max_parts: int = 3,
) -> bool:
    """Whether a declared pin sits on the drive path to its port's net, past a series element.

    A series element between the pin and the port is *the same connection*: a power LED driven
    from a rail is wired rail → current-limiting resistor → anode → cathode → return, and whether
    the resistor sits before or after the LED changes nothing about the circuit or about the
    claim that this part's pin is driven from that rail. Comparing net names alone called that
    design a defect (owner, 2026-09-26: *"you could easily satisfy that if you wanted by moving
    the series resistor to after the LED but it doesnt matter … our system of checks … is erroring
    on a valid design over semantics"*).

    Only the requirement's **own** two-terminal parts count (`own_parts`: the parts it owns, its
    recipe's refs, or the same work unit as its interface part), so a claim wired to an unrelated
    net with no path of its own still fails.
    """
    if not start_net or not target_net:
        return False
    if start_net == target_net:
        return True
    edges: dict[str, set[str]] = {}
    for ref, part in own_parts.items():
        record = reviewed.get(ref)
        pins = sorted(str(number) for number in (info.get(ref) or {}))
        if record is None or len(getattr(record, "contacts", ()) or ()) != 2 or len(pins) != 2:
            continue  # only a reviewed two-terminal part carries a series connection
        wired = [nets.get(ref, {}).get(pin) for pin in pins]
        if not all(wired) or wired[0] == wired[1]:
            continue
        edges.setdefault(str(wired[0]), set()).add(str(wired[1]))
        edges.setdefault(str(wired[1]), set()).add(str(wired[0]))
    seen = {start_net}
    frontier = [(start_net, 0)]
    while frontier:
        net, used = frontier.pop(0)
        if used >= max_parts:
            continue
        for nxt in edges.get(net, ()):
            if nxt == target_net:
                return True
            if nxt not in seen:
                seen.add(nxt)
                frontier.append((nxt, used + 1))
    return False


def verified_regulator_shunt_controls(requirement, bom, *, reset: bool) -> bool:
    """Prove the real recipe-owned EN network before claiming control behavior."""
    from kicraft.design.recipes.wave_b_power import TPS54331_3V3_SHUNT_CONTROLS

    parameter = "reset_control" if reset else "enable_control"
    definition = TPS54331_3V3_SHUNT_CONTROLS
    if (
        requirement.role != "regulator" or requirement.family != definition.family
        or requirement.parameters.get(parameter) is not True
        or set(requirement.ports) != {"input", "output", "gnd"}
    ):
        return False
    return any(
        manifest.recipe == definition.recipe
        and _has_trusted_recipe_topology_witness(requirement, bom, None, manifest=manifest)
        for manifest in getattr(bom, "recipe_ownership", ())
        if requirement.id in manifest.requirement_ids
    )


def verified_power_output_header(architecture, bom, requirement) -> bool:
    """Recheck the compiled 5 V header contract against both complete BOM owners."""
    from kicraft.design.architecture_intent import power_output_source_return_port
    from kicraft.design.lowering import verified_lowering
    from kicraft.design.recipes.registry import get_recipe

    contracts = [
        row for row in getattr(architecture, "power_output_header_contracts", ())
        if row.header_requirement == requirement.id
    ]
    if len(contracts) != 1 or requirement.role != "connector":
        return False
    (contract,) = contracts
    if (
        set(requirement.ports) != {"pin1", "pin2"}
        or set(requirement.ports.values()) != {contract.rail, contract.ground}
        or architecture.rail_voltages.get(contract.rail) != 5.0
        or architecture.rail_voltages.get(contract.ground) != 0.0
    ):
        return False
    header = verified_lowering(requirement, bom)
    if header is None or header[0].lowerer_id != "pin-header@1":
        return False
    sources = [
        (owner, port, reference)
        for owner in architecture.requirements
        for port, net in owner.ports.items()
        if net == contract.rail
        and (reference := power_output_source_return_port(owner, port)) is not None
    ]
    if len(sources) != 1:
        return False
    (source, port, reference), = sources
    if (
        (source.id, port, reference)
        != (contract.source_requirement, contract.source_port, contract.source_return_port)
        or source.id == requirement.id or source.ports.get(reference) != contract.ground
    ):
        return False
    lowered = verified_lowering(source, bom)
    if lowered is not None:
        return {contract.rail, contract.ground} <= {pin.net for pin in lowered[0].pins}
    for manifest in getattr(bom, "recipe_ownership", ()):
        if source.id not in manifest.requirement_ids:
            continue
        try:
            definition = get_recipe(manifest.recipe)
        except (KeyError, ValueError):
            continue
        if (
            definition.family == source.family
            and (source.exact_part is None
                 or (definition.exact_part or "").casefold() == source.exact_part.casefold())
            and {contract.rail, contract.ground} <= {pin.net for pin in manifest.pins}
            and _has_trusted_recipe_topology_witness(source, bom, None, manifest=manifest)
        ):
            return True
    return False


def _verified_spi_header(architecture, requirement, bom, nets, *, fixed_only: bool) -> bool:
    """Prove the numbered contacts and a complete controller pin group in the BOM."""
    from kicraft.design.lowering import verified_lowering
    from kicraft.design.recipes.pin_allocator import (
        FIXED_INTERFACES, reviewed_fixed_spi_pads, spi_controller_nets,
    )
    from kicraft.design.recipes.registry import get_recipe

    if requirement.role != "connector" or requirement.standard_stacking_role:
        return False
    lowered = verified_lowering(requirement, bom)
    if lowered is None or lowered[0].lowerer_id != "pin-header@1":
        return False
    contacts = Counter(pin.net for pin in lowered[0].pins if pin.role == "connector")
    rails = set(architecture.power_nets) | architecture.rail_voltages.keys()
    matches = set()
    for owner in architecture.requirements:
        if owner.role != "mcu_core" or (bus := spi_controller_nets(owner.ports)) is None:
            continue
        *signals, ground = bus
        if not contacts[ground] or any(
            contacts[net] != 1 or net in rails or is_power_or_ground_name(net) for net in signals
        ):
            continue
        for manifest in bom.recipe_ownership:
            if owner.id not in manifest.requirement_ids or manifest.port_bindings.get("gnd") != ground:
                continue
            try:
                definition = get_recipe(manifest.recipe)
            except (KeyError, ValueError):
                continue
            if definition.family != owner.family or (
                owner.exact_part and (definition.exact_part or "").casefold() != owner.exact_part.casefold()
            ):
                continue
            fixed = reviewed_fixed_spi_pads(definition)
            if fixed is None and fixed_only:
                continue
            controllers = [part for part in bom.parts
                           if part.ref in manifest.refs and part.recipe_role == "mcu"]
            if len(controllers) != 1:
                continue
            wired = nets.get(controllers[0].ref) or {}
            if not any(
                pin.role == "mcu" and pin.net == "gnd" and wired.get(pin.pin) == ground
                for pin in definition.pins
            ):
                continue
            legal_pads = {pad.pin: pad for pad in definition.allocatable_pins
                          if pad.role == "mcu" and not pad.reserved}
            pads = []
            for index, ((aliases, capability), net) in enumerate(
                zip(FIXED_INTERFACES["spi_controller"], signals, strict=True)
            ):
                candidates = {
                    allocation.pin for allocation in manifest.pin_allocations
                    if allocation.net == net and allocation.capability == capability
                    and (pad := legal_pads.get(allocation.pin)) is not None
                    and capability in pad.capabilities and wired.get(allocation.pin) == net
                }
                if fixed is not None:
                    number = fixed[index]
                    if (wired.get(number) == net and any(
                        pin.role == "mcu" and pin.pin == number and pin.net in aliases
                        and manifest.port_bindings.get(pin.net) == net for pin in definition.pins
                    )):
                        candidates.add(number)
                    if candidates != {number}:
                        break
                if len(candidates) != 1:
                    break
                pads.append(candidates.pop())
            if len(set(pads)) != len(signals):
                continue
            # RP2040: GP0–7/16–23 expose SPI0; GP8–15/24–29 expose SPI1.
            if definition.family == "rp2040":
                gpios = [legal_pads[pad].gpio for pad in pads]
                if None in gpios or len({gpio // 8 % 2 for gpio in gpios if gpio is not None}) != 1:
                    continue
            if _has_trusted_recipe_topology_witness(owner, bom, None, manifest=manifest):
                matches.add(owner.id)
                break
        if len(matches) > 1:
            return False
    return bool(matches)


def _verified_can_interface(architecture, connector, bom) -> bool:
    from kicraft.design.lowering import verified_lowering

    if (
        connector.role != "connector" or (connector.exact_part or "").casefold() != "ds1034-09funsi44"
        or set(connector.ports) != {"can_h", "can_l", "gnd"}
    ):
        return False
    lowered = verified_lowering(connector, bom)
    if lowered is None or lowered[0].lowerer_id != "reviewed-de9-connector@1":
        return False
    high, low, ground = (connector.ports[key] for key in ("can_h", "can_l", "gnd"))
    phys = [
        row for row in architecture.requirements
        if row.family == "can-node-3v3" and row.exact_part == "SN65HVD230"
        and all(row.ports.get(key) == net for key, net in (("canh", high), ("canl", low), ("gnd", ground)))
    ]
    if len(phys) != 1:
        return False
    (phy,) = phys
    tx, rx, vdd = (phy.ports.get(key) for key in ("tx", "rx", "vdd"))
    if not all((tx, rx, vdd)) or len({tx, rx, vdd, high, low, ground}) != 6:
        return False
    if architecture.rail_voltages.get(vdd) != 3.3:
        return False
    cores = [
        row for row in architecture.requirements
        if row.family == "stm32f103c8" and row.exact_part == "STM32F103C8T6"
        and all(row.ports.get(key) == net for key, net in (("can_tx", tx), ("can_rx", rx),
                                                         ("gnd", ground), ("vdd", vdd)))
    ]
    if len(cores) != 1:
        return False
    (core,) = cores
    for requirement, recipe in ((phy, "sn65hvd230-can-node@2"), (core, "stm32f103c8t6-minimal@3")):
        manifests = [m for m in bom.recipe_ownership if m.recipe == recipe
                     and m.requirement_ids == [requirement.id]]
        if len(manifests) != 1 or not _has_trusted_recipe_topology_witness(
            requirement, bom, None, manifest=manifests[0], architecture=architecture,
        ):
            return False
        if requirement is core and {
            (pin.capability, pin.pin, pin.net) for pin in manifests[0].pin_allocations
            if pin.capability in {"can-rx", "can-tx"}
        } != {("can-rx", "45", rx), ("can-tx", "46", tx)}:
            return False
    crossings = {net.name: {endpoint.sheet for endpoint in net.endpoints}
                 for net in architecture.inter_sheet_nets}
    return all(
        a.sheet == b.sheet or {a.sheet, b.sheet} <= crossings.get(net, set())
        for a, b, net in ((core, phy, tx), (core, phy, rx), (phy, connector, high), (phy, connector, low))
    )


def _external_interface_has_construction_witness(architecture, requirement, bom, protocol: str, nets) -> bool:
    """Prove an external interface from a complete reviewed construction."""
    from kicraft.design import reviewed_dac, reviewed_servo
    from kicraft.design.architecture_intent import CAN_INTERFACE_PROTOCOLS
    from kicraft.design.lowering import (
        POWER_OUTPUT_HEADER_PROTOCOL,
        SPI_HEADER_PROTOCOL,
        lower_requirement,
        lowerer_supports_external_interface,
    )
    from kicraft.design.part_identity import class_key
    from kicraft.design.qwiic import I2C_HEADER_PROTOCOL
    from kicraft.design.recipes.actuator_interfaces import A4988_COIL_PORTS, STEPPER_MOTOR_OUTPUT_PROTOCOL
    from kicraft.design.recipes.registry import get_recipe
    from kicraft.design.recipes.usb_c_constant_current import EXTERNAL_LED_CURRENT
    from kicraft.design.usb_identity import DEVICE_RECIPE

    if protocol == "sensor-input-unspecified":
        from kicraft.design import reviewed_radio
        if requirement.id != "core" or not lowerer_supports_external_interface(requirement.family, protocol):
            return False
        try:
            reviewed_radio.verify(bom)
        except ValueError:
            return False
    from kicraft.design.usb_identity import USB_C_PORT_PROTOCOL
    if protocol == USB_C_PORT_PROTOCOL:
        from kicraft.design import reviewed_usb_led
        from kicraft.design.reviewed_composition import verify_breakout
        from kicraft.design.recipes.usb_c_constant_current import CURRENT_GRANTED_USB_C

        if requirement.family == "usb-c-breakout":
            if not _canonical_lowerer_refs(requirement, bom):
                return False
            try:
                verify_breakout(bom)
            except ValueError:
                return False
            return True
        if requirement.family == CURRENT_GRANTED_USB_C.family:
            if not any(manifest.recipe == CURRENT_GRANTED_USB_C.recipe
                       and requirement.id in manifest.requirement_ids
                       and _has_trusted_recipe_topology_witness(requirement, bom, None, manifest=manifest)
                       for manifest in bom.recipe_ownership):
                return False
            try:
                reviewed_usb_led.verify(bom)
            except ValueError:
                return False
            return True
    if protocol == "analog-signal" and requirement.family == "pin-header":
        return bool(_canonical_lowerer_refs(requirement, bom)) and reviewed_dac.verifies_output_port(
            architecture, requirement, bom,
        )
    if protocol == "analog-signal":
        signal, shield = (requirement.ports.get(port) for port in ("signal", "gnd"))
        if (not signal or shield != "GND" or signal in architecture.power_nets
                or signal in architecture.rail_voltages or is_power_or_ground_name(signal)):
            return False
        # The connector and network can be on separate sheets. Identical
        # local net names do not prove a crossing or an analog peer.
        if not any(
            peer.family == "adjustable-rc-lowpass" and peer.ports.get("gnd") == shield
            and signal in (peer.ports.get("input"), peer.ports.get("output"))
            and _canonical_lowerer_refs(peer, bom)
            and (peer.sheet == requirement.sheet or all(
                any(net.name == name and {peer.sheet, requirement.sheet} <= {ep.sheet for ep in net.endpoints}
                    for net in architecture.inter_sheet_nets)
                for name in (signal, shield)
            ))
            for peer in architecture.requirements
        ):
            return False
    if protocol == POWER_OUTPUT_HEADER_PROTOCOL:
        return verified_power_output_header(architecture, bom, requirement)
    if protocol == I2C_HEADER_PROTOCOL:
        return any(
            requirement.id in row.connector_requirements for row in architecture.i2c_bus_contracts
        ) and check_qwiic_bus_contracts(architecture, bom).ok
    if protocol == SPI_HEADER_PROTOCOL:
        return _verified_spi_header(architecture, requirement, bom, nets, fixed_only=True)
    if protocol == reviewed_dac.ANALOG_OUTPUT_PROTOCOL:
        return bool(_canonical_lowerer_refs(requirement, bom)) and reviewed_dac.verifies_output_port(
            architecture, requirement, bom,
        )
    if protocol in reviewed_servo.PWM_PROTOCOLS:
        return reviewed_servo.verifies_pwm_output(architecture, requirement, bom)
    if class_key(protocol) in CAN_INTERFACE_PROTOCOLS:
        return _verified_can_interface(architecture, requirement, bom)
    if protocol == STEPPER_MOTOR_OUTPUT_PROTOCOL:
        from kicraft.design.recipes.resolver import _net_identity

        coils = [requirement.ports.get(port) for port in A4988_COIL_PORTS]
        rails = set(architecture.power_nets) | architecture.rail_voltages.keys()
        if any(net is None or net in rails or is_power_or_ground_name(net) for net in coils) or len({
            _net_identity(net) for net in coils if net is not None
        }) != len(A4988_COIL_PORTS):
            return False

    if lowerer_supports_external_interface(requirement.family, protocol):
        refs = _canonical_lowerer_refs(requirement, bom)
        if refs:
            artifact = lower_requirement(requirement)
            parts = {part.ref: part for part in bom.parts if part.ref in refs}
            role_refs = {
                (part.lowering_role, part.lowering_index): part.ref
                for part in parts.values()
            }
            expected = {
                (role_refs[(pin.role, pin.index)], str(pin.pin), pin.net, requirement.sheet)
                for pin in artifact.pins
            } | {
                (role_refs[(pin.role, pin.index)], str(pin.pin), None, requirement.sheet)
                for pin in artifact.no_connects
            }
            actual = [
                (endpoint.ref, str(endpoint.pin), connection.net_name, connection.sheet)
                for connection in bom.connections for endpoint in connection.endpoints
                if endpoint.ref in refs
            ] + [
                (endpoint.ref, str(endpoint.pin), None, parts[endpoint.ref].sheet)
                for endpoint in bom.no_connect_pins if endpoint.ref in refs
            ]
            if (
                all(part.sheet == requirement.sheet for part in parts.values())
                and len(actual) == len(expected)
                and set(actual) == expected
            ):
                return True

    for manifest in getattr(bom, "recipe_ownership", ()) or ():
        if requirement.id not in (getattr(manifest, "requirement_ids", ()) or ()):
            continue
        try:
            definition = get_recipe(str(getattr(manifest, "recipe", "") or ""))
        except (KeyError, ValueError):
            continue
        if protocol not in definition.external_interface_protocols:
            continue
        if definition.family != requirement.family:
            continue
        if requirement.exact_part and (
            str(definition.exact_part or "").casefold() != requirement.exact_part.casefold()
        ):
            continue
        bindings = getattr(manifest, "port_bindings", {}) or {}
        required = [port.name for port in definition.ports if port.required]
        wired = {pin.net for pin in definition.pins}
        if not required or not set(required) <= wired:
            continue
        if not all(
            requirement.ports.get(port)
            and bindings.get(port) == requirement.ports[port]
            for port in required
        ):
            continue
        if not _has_trusted_recipe_topology_witness(requirement, bom, None, manifest=manifest):
            continue
        if definition.recipe == DEVICE_RECIPE:
            from .interface_facts import verified_usb_data

            selection = next((
                row for row in architecture.recipe_selections
                if row.recipe == manifest.recipe and row.instance == manifest.instance
            ), None)
            if selection is None or not verified_usb_data(architecture, bom, selection):
                continue
        if definition.recipe == EXTERNAL_LED_CURRENT.recipe:
            from kicraft.design.reviewed_usb_led import verifies_led_output

            if not verifies_led_output(architecture, requirement, bom, manifest):
                continue
        return True
    return False


def check_requirement_physical_realization(
    architecture, bom, *, declared_interface_scope: str = "all"
) -> CheckResult:
    """§9.42 — physical obligations and declared interfaces must be real BOM pins.

    A BOM group label or family-like value has no fulfillment authority. For a class the
    reviewed library covers, only an exact reviewed identity with its reviewed
    symbol/footprint pair can satisfy it; a class with no reviewed coverage at all is
    satisfied by a real resolved part instead (see
    :func:`_part_implements_physical_class`). The declared-interface half always needs an
    identity-matched component whose pin inventory resolves.

    ``declared_interface_scope`` splits the declared-interface half across the
    two stages that can prove it, because only recipe/lowerer expansions create
    BOM-stage connections: ``"recipe_owned"`` at BOM commit, ``"model_owned"``
    at wiring commit, ``"all"`` for build-time validation where both graphs are
    complete. A declared interface is never silently unchecked: each stage
    evaluates the half it can prove, with the same offenders.
    """
    from kicraft.design.part_identity import (
        class_counts_contacts,
        has_reviewed_coverage,
        reviewed_realization_units,
    )

    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    reviewed = {
        part.ref: record
        for part in bom.parts
        if (record := _reviewed_identity_for_bom_part(part)) is not None
    }
    support_refs_by_requirement: dict[str, set[str]] = defaultdict(set)
    for manifest in getattr(bom, "recipe_ownership", ()) or ():
        refs = {str(ref) for ref in (getattr(manifest, "refs", ()) or ())}
        for requirement_id in getattr(manifest, "requirement_ids", ()) or ():
            support_refs_by_requirement[str(requirement_id)].update(refs)
    requirements_by_id = {requirement.id: requirement for requirement in architecture.requirements}
    for requirement in architecture.requirements:
        if requirement.exact_part is None or not any(
            obligation.kind == "physical" for obligation in requirement.obligations
        ):
            continue
        canonical_refs = _canonical_lowerer_refs(requirement, bom)
        # Supporting parts never replace a missing or wrong pinned principal.
        if any(
            part.ref in canonical_refs
            and _part_names_exact_part(part, reviewed.get(part.ref), requirement.exact_part)
            for part in bom.parts
        ):
            support_refs_by_requirement[requirement.id].update(canonical_refs)
    quantity_owner_counts: Counter[tuple[str, str, str]] = Counter()
    for requirement in architecture.requirements:
        physical_classes = {
            obligation.component_class.casefold()
            for obligation in requirement.obligations
            if obligation.kind == "physical"
        }
        for obligation in requirement.obligations:
            if obligation.kind != "quantity":
                continue
            count_row = str(
                getattr(obligation, "original_obligation_id", None) or obligation.subject
            )
            for component_class in physical_classes:
                if quantity_subject_binds(obligation.subject, component_class):
                    quantity_owner_counts[
                        (requirement.sheet, component_class, count_row)
                    ] += 1


    from kicraft.design.architecture_intent import _regulator_reset_obligation
    from kicraft.design.lowering import SPI_HEADER_PROTOCOL

    bad: list[str] = []
    aggregate_demands: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for requirement in architecture.requirements:
        if (
            requirement.family in {"spi-header", "spi_header"}
            and not any(obligation.kind == "external_interface" and obligation.protocol == SPI_HEADER_PROTOCOL
                        for obligation in requirement.obligations)
            and not _verified_spi_header(architecture, requirement, bom, nets, fixed_only=False)
        ):
            bad.append(
                f"E_SPI_HEADER {requirement.id!r}: no reviewed controller pins and return "
                "wired to the numbered SPI header"
            )
        for obligation in requirement.obligations:
            if _regulator_reset_obligation(obligation) and not verified_regulator_shunt_controls(
                requirement, bom, reset=True
            ):
                bad.append(
                    f"E_REGULATOR_RESET {requirement.id!r}: missing reviewed momentary EN "
                    "inhibit and its independent input bias network"
                )
            if (
                obligation.kind == "external_interface"
                and not _external_interface_has_construction_witness(
                    architecture, requirement, bom, obligation.protocol, nets
                )
            ):
                bad.append(
                    f"E_EXTERNAL_INTERFACE {requirement.id!r}: no complete reviewed construction "
                    f"and wired port witness for external protocol {obligation.protocol!r}"
                )
        requirement_parts = _physical_requirement_parts(
            requirement,
            bom,
            reviewed,
            support_refs_by_requirement.get(requirement.id, set()),
        )
        physical_classes = {
            obligation.component_class.casefold()
            for obligation in requirement.obligations
            if obligation.kind == "physical"
        }
        local_demands = {component_class: 1 for component_class in physical_classes}
        count_rows: dict[str, str] = {}
        stated_counts: dict[str, int] = {}
        for obligation in requirement.obligations:
            if obligation.kind != "quantity":
                continue
            # A count binds to the class it names, whatever separator/plural form the
            # writer used; a subject that names no class in this requirement is reported
            # at the stage that wrote it (intent_quantity_subject_unbound), never
            # silently dropped.
            for component_class in local_demands:
                if quantity_subject_binds(obligation.subject, component_class):
                    stated_counts[component_class] = max(
                        stated_counts.get(component_class, 0), obligation.minimum
                    )
                    # A count on a position-array terminal class is a *contact* demand: the
                    # requirement still needs one implementing block of its own, and the count
                    # is charged once per sheet below, in the class's own count unit. The same
                    # holds for separate physical requirements that carry one original count row:
                    # each owns one instance while the aggregate enforces the stated total.
                    count_row = str(
                        getattr(obligation, "original_obligation_id", None)
                        or obligation.subject
                    )
                    if (
                        not class_counts_contacts(component_class)
                        and quantity_owner_counts[
                            (requirement.sheet, component_class, count_row)
                        ] == 1
                    ):
                        local_demands[component_class] = max(
                            local_demands[component_class], obligation.minimum
                        )
                    count_rows[component_class] = count_row
                    break
        for component_class, minimum in local_demands.items():
            topology_required = _requires_trusted_lowerer_topology(
                requirement, component_class
            )
            witness = _has_trusted_topology_witness(requirement, bom, component_class)
            if witness:
                matching = [requirement]
                realized = 1
            elif topology_required:
                # A registered topology is one physical implementation; a subset of its
                # lowerer-owned parts cannot be reclassified as independent proof.
                matching = []
                realized = 0
            else:
                matching = [
                    part
                    for part in requirement_parts
                    if _part_implements_physical_class(
                        part, reviewed.get(part.ref), component_class
                    )
                ]
                realized = sum(
                    reviewed_realization_units(reviewed.get(part.ref), component_class)
                    for part in matching
                )
            if realized < minimum:
                # "reviewed" only where the library could answer; a class it has never
                # covered is proven by a real resolved part instead.
                evidence = "reviewed" if has_reviewed_coverage(component_class) else "real"
                bad.append(
                    f"E_PHYSICAL_REALIZATION {requirement.id!r}: requires {minimum} {evidence} "
                    f"{component_class!r} physical part(s), found {realized} with exact "
                    "MPN/symbol/footprint evidence"
                )
            aggregate_demands[(requirement.sheet, component_class)].append(
                (
                    requirement.id,
                    stated_counts.get(component_class, minimum),
                    count_rows.get(component_class),
                )
            )
        claim = requirement.declared_interface
        if claim is None or not bom.connections:
            continue  # BOM commit proves identity; wiring owns pin/net evidence.

        interface_parts = [
            part
            for part in bom.parts
            if part.sheet == requirement.sheet
            and part.ref in info
            # A vendored bundle part carries no MPN, and its symbol/footprint pair *is* the
            # reviewed identity (the parts stage proves it and `reviewed` resolves it by pair).
            and (bool(getattr(part, "mpn", None)) or part.ref in reviewed)
            and bool(part.symbol)
            and bool(part.footprint)
            and _part_names_exact_part(part, reviewed.get(part.ref), requirement.exact_part)
        ]
        deterministic_owned = any(
            _part_is_deterministic_owned(bom, part.ref) for part in interface_parts
        )
        if declared_interface_scope == "recipe_owned" and not deterministic_owned:
            continue  # the wiring stage proves the model-owned half
        if declared_interface_scope == "model_owned" and deterministic_owned:
            continue  # the BOM stage already proved the expansion-owned half
        # One owning hardware family per declared interface.  A bank of
        # identical instances (two USB-A power outputs behind two identical load
        # switches) is a single owned family: every instance carries the same
        # identity, so the claimed port-to-pin map has to hold on one of its
        # instances.  Claiming one interface with several different
        # symbol/footprint/mpn triples stays refused, as does an interface with
        # no matching instance at all.
        owners = {
            (part.symbol, part.footprint, (part.mpn or "").casefold()) for part in interface_parts
        }
        if not interface_parts or len(owners) != 1:
            bad.append(
                f"E_DECLARED_INTERFACE {requirement.id!r}: needs exactly one "
                "identity-matched BOM component with resolved pin inventory"
            )
            continue
        for port in claim.ports:
            expected_net = requirement.ports.get(port.key)
            if expected_net is None:
                # A declared port with no bound net is a pin-inventory claim (a
                # converter's switch/boot/feedback pin), not a wiring claim: the
                # design never bound that port to a top-level net, so a
                # net-graph comparison has nothing to compare against. Only the
                # ports the requirement actually binds are checked.
                continue
            found = {
                part.ref: (nets.get(part.ref) or {}).get(
                    _declared_port_pin(info, part.ref, port) or ""
                )
                for part in interface_parts
            }
            if expected_net in found.values():
                continue
            # The claim is about the *connection*, not about which side of a series element the
            # pin happens to sit on: accept a declared pin that reaches the port's net through
            # this requirement's own parts. The interface part itself is one of them -- a power
            # LED is the load between its two pins, with the current-limiting resistor on either
            # side of it.
            units = {getattr(part, "resolution_id", None) for part in interface_parts} - {None}
            own_parts = {
                part.ref: part
                for part in bom.parts
                if part.ref in {candidate.ref for candidate in interface_parts}
                or part.ref in support_refs_by_requirement.get(requirement.id, set())
                or (units and getattr(part, "resolution_id", None) in units)
                or str(getattr(part, "lowering_requirement_id", "") or "") == requirement.id
            }
            if any(
                _declared_pin_reaches_port_net(
                    nets=nets,
                    info=info,
                    own_parts=own_parts,
                    reviewed=reviewed,
                    start_net=pin_net,
                    target_net=expected_net,
                )
                for pin_net in found.values()
            ):
                continue
            if len(found) == 1:
                (part_ref, actual_net) = next(iter(found.items()))
                bad.append(
                    f"E_DECLARED_INTERFACE {requirement.id!r}.{port.key}: expected "
                    f"{expected_net!r} on declared pin selector {_declared_pin_selector(port)!r} "
                    f"of {part_ref}, found {actual_net!r}"
                )
            else:
                bad.append(
                    f"E_DECLARED_INTERFACE {requirement.id!r}.{port.key}: expected "
                    f"{expected_net!r} on declared pin selector {_declared_pin_selector(port)!r} "
                    f"of one of {sorted(found)}, found {found}"
                )
    for (sheet, component_class), demand_rows in sorted(aggregate_demands.items()):
        # A count the brief states once is one demand on the sheet, even when several requirements
        # carry the same committed row -- the architecture contract allows one row on each
        # requirement that implements it, and "two JST-XH connectors" then demands two parts, not
        # four. Live commit (seed-43, 2026-09-25) refused this board with "jst1x2, jst2x2 demand 4
        # distinct part(s), but only 2 exact reviewed MPN/symbol/footprint realization(s) exist".
        distinct_counts: dict[str, int] = {}
        for _requirement_id, minimum, count_row in demand_rows:
            if count_row:
                distinct_counts[count_row] = max(distinct_counts.get(count_row, 0), minimum)
        # ...and never fewer parts than there are requirements claiming the class.
        demanded = max(sum(distinct_counts.values()), len(demand_rows))
        candidate_refs: set[str] = set()
        topology_witnesses = 0
        for requirement_id, _minimum, _count_row in demand_rows:
            requirement = requirements_by_id.get(requirement_id)
            if requirement is None:
                continue
            if _has_trusted_topology_witness(requirement, bom, component_class):
                topology_witnesses += 1
                continue
            if _requires_trusted_lowerer_topology(requirement, component_class):
                continue
            candidate_refs.update(
                part.ref
                for part in _physical_requirement_parts(
                    requirement,
                    bom,
                    reviewed,
                    support_refs_by_requirement.get(requirement_id, set()),
                )
                if _part_implements_physical_class(part, reviewed.get(part.ref), component_class)
            )
        available = topology_witnesses + sum(
            reviewed_realization_units(reviewed.get(ref), component_class)
            for ref in candidate_refs
        )
        if available < demanded:
            owners = ", ".join(
                f"{requirement_id}×{minimum}" for requirement_id, minimum, _row in demand_rows
            )
            evidence = "reviewed" if has_reviewed_coverage(component_class) else "real"
            unit = "contact(s)" if class_counts_contacts(component_class) else "part(s)"
            bad.append(
                f"E_PHYSICAL_REALIZATION {sheet!r}/{component_class!r}: {owners} demand "
                f"{demanded} distinct {unit}, but only {available} exact {evidence} "
                "MPN/symbol/footprint realization(s) exist"
            )
    return CheckResult(
        "9.42 requirement physical/interface realization",
        not bad,
        "physical obligations and declared interfaces have exact realized evidence"
        if not bad
        else f"{len(bad)} physical/interface realization contract(s) unproven",
        bad,
    )


# ---------- §9.21 MCU first-flash / programming path (advisory) ----------
#
# A programmable MCU with no way to enter its bootloader/debug interface is the
# `unprogrammable_mcu` defect -- a true positive in every self-eval case: an
# ESP32 with IO0/GPIO0 hard-tied to +3V3 (cannot be pulled LOW into download
# mode), an RP2040 with no BOOTSEL button AND SWD left no-connect. The netlist is
# ERC/DRC clean, so only a role-aware check sees it, and it is immune to the model
# nondeterministically deleting the boot-strap resistors between runs.
#
# This is ADVISORY: cli_app surfaces a failure as a wiring open_question (a
# fab-readiness caveat), NEVER as a hard synthesis-check failure -- the per-family
# heuristic is med-high confidence and a board can be flashed by other means
# (pogo pins, pre-programmed parts). It fails OPEN (no flag) whenever the pinout
# is unresolvable or a programming affordance plausibly exists, so a sound design
# never trips it.

_ESP_FAMILY_RE = re.compile(r"esp32|esp8266|esp32c|esp32s", re.I)
_RP2040_FAMILY_RE = re.compile(r"rp2040", re.I)
_GENERIC_MCU_RE = re.compile(
    r"stm32|atmega|attiny|atsam|samd\d|samc\d|samr\d|nrf52|nrf51|nrf53|"
    r"gd32|msp430|efm32|max32|apollo\d|hc32|ch32|py32",
    re.I,
)
_BOOT0_PIN_RE = re.compile(r"^(IO0|GPIO0|BOOT0?)$", re.I)
_SWD_PIN_RE = re.compile(r"SWCLK|SWDIO|^SWD$|^TCK$|^TMS$|^TDI$|^TDO$|JTAG", re.I)
_UPDI_PIN_RE = re.compile(r"UPDI", re.I)
_CH32_FAMILY_RE = re.compile(r"ch32", re.I)
_CH32_SWIO_PIN_RE = re.compile(r"SWIO", re.I)
_CH32_RESET_PIN_RE = re.compile(r"(?:N?RST|RESET)", re.I)
# A part whose symbol/value/sourcing_note names a programming interface --
# the physical access point a programmer clips or plugs onto.
_PROG_ACCESS_PART_RE = re.compile(
    r"updi|swd|swdio|jtag|icsp|\bisp\b|debug|prog|tag-?connect|tc2030|"
    r"wch[-_ ]?linke?|test[ _-]?(point|pad)",
    re.I,
)
_USB_PART_RE = re.compile(r"usb", re.I)


def _ref_prefix(ref: str) -> str:
    m = re.match(r"[A-Za-z]+", ref or "")
    return m.group(0).upper() if m else ""


def _esp_boot_problem(pins, wired):
    """ESP32/8266: the IO0/GPIO0 download-mode strap must be drivable LOW. A bare
    hard-tie to a positive rail is the documented unprogrammable case."""
    boot = [num for num, p in pins.items() if _BOOT0_PIN_RE.search(p["name"])]
    if not boot:
        return None  # pinout doesn't expose IO0 -> can't judge (fail open)
    for num in boot:
        net = wired.get(num)
        if net is None:
            continue  # NC handled by the family default; an unwired strap is rare
        if _net_is_positive_rail(net):
            return (
                f"IO0/GPIO0 (download-mode strap) is hard-tied to rail {net!r}; it "
                "cannot be pulled LOW to enter the ROM bootloader (needs a boot "
                "button/strap to GND)"
            )
    return None


def _rp2040_swd_access(bom, ref: str) -> bool:
    """Prove one physical SWD connector carries both RP2040 debug conductors."""
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    access = _programming_access_parts(bom)
    access_refs = {
        part.ref
        for part in access
        if _PROG_ACCESS_PART_RE.search(f"{part.symbol} {part.value} {part.sourcing_note or ''}")
    }
    mcu_pins = info.get(ref, {})
    swdio = [
        number
        for number, pin in mcu_pins.items()
        if re.search(r"SWDIO|^SWD$|TMS", pin["name"], re.I)
    ]
    swclk = [
        number for number, pin in mcu_pins.items() if re.search(r"SWCLK|TCK", pin["name"], re.I)
    ]
    wired = nets.get(ref, {})
    swdio_nets = {wired.get(number) for number in swdio if wired.get(number)}
    swclk_nets = {wired.get(number) for number in swclk if wired.get(number)}
    for access_ref in access_refs:
        access_nets = set(nets.get(access_ref, {}).values())
        has_signal_pair = bool(access_nets & swdio_nets) and bool(access_nets & swclk_nets)
        has_ground = any(_net_looks_ground(net) for net in access_nets)
        has_vtref = any(
            _net_is_positive_rail(net) or re.search(r"vtref|vref", net, re.I) for net in access_nets
        )
        if has_signal_pair and has_ground and has_vtref:
            return True
    return False


def _rp2040_boot_problem(pins, wired, nc, ref, bom):
    """Prove an RP2040 SWD or BOOTSEL path from the committed net graph."""
    if not bom.connections:
        return (
            "no programming graph is committed: SWDIO/SWCLK must reach one "
            "external interface or BOOTSEL must switch QSPI_CS to GND"
        )
    if _rp2040_swd_access(bom, ref):
        return None
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    cs_nets = {
        net
        for part in bom.parts
        if _RP2040_FAMILY_RE.search(f"{part.symbol} {part.value}")
        or re.search(r"qspi|flash|w25q", f"{part.symbol} {part.value}", re.I)
        for number, pin in info.get(part.ref, {}).items()
        if re.search(
            r"(?:qspi[_-]?)?(?:ss|cs)(?:_n)?$",
            re.sub(r"[^A-Za-z0-9]+", "_", pin["name"]).strip("_"),
            re.I,
        )
        for net in [nets.get(part.ref, {}).get(number)]
        if net
    }
    for part in bom.parts:
        if _ref_prefix(part.ref) not in {"SW", "S", "JP"}:
            continue
        switch_nets = set(nets.get(part.ref, {}).values())
        if not any(_net_looks_ground(net) for net in switch_nets):
            continue
        if switch_nets & cs_nets:
            return None
        if any(
            {first, second} <= switch_nets | cs_nets
            and ((first in switch_nets and second in cs_nets) or (second in switch_nets and first in cs_nets))
            for resistor in bom.parts
            if _ref_prefix(resistor.ref) in _USB_SERIES_REF_PREFIXES
            for first, second in [
                (
                    nets.get(resistor.ref, {}).get("1"),
                    nets.get(resistor.ref, {}).get("2"),
                )
            ]
            if first and second
        ):
            return None
    return (
        "no programming path: SWDIO and SWCLK do not reach the same external "
        "interface with GND/VTref, and no BOOTSEL switch connects QSPI_CS to GND"
    )


def _generic_mcu_problem(pins, wired, nc, ref):
    """Other MCUs: flag only the unambiguous case -- the part exposes a SWD/JTAG
    debug interface and EVERY one of those pins is left unconnected (no debug
    header). Conservative: an MCU with no recognizable debug pins is not judged."""
    swd = [num for num, p in pins.items() if _SWD_PIN_RE.search(p["name"])]
    if not swd:
        return None
    if any(wired.get(num) is not None and (ref, num) not in nc for num in swd):
        return None
    return (
        "the SWD/JTAG debug interface is left unconnected and no programming "
        "header is provided -- the MCU cannot be flashed"
    )


def check_mcu_programming_path(bom) -> CheckResult:
    """§9.21 (advisory) -- assert a reachable first-flash path for each MCU.

    See the section comment. Returns offenders as ``"<ref> (<part>): <reason>"``;
    the caller turns each into a wiring open_question. Never raises; unresolvable
    pinouts are skipped.
    """
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    nc = {(ep.ref, ep.pin) for ep in (bom.no_connect_pins or [])}
    bad: list[str] = []
    for part in bom.parts:
        ident = f"{part.symbol} {part.value}".strip()
        pins = info.get(part.ref, {})
        wired = nets.get(part.ref, {})
        if _ESP_FAMILY_RE.search(ident):
            problem = _esp_boot_problem(pins, wired)
        elif _RP2040_FAMILY_RE.search(ident):
            problem = _rp2040_boot_problem(pins, wired, nc, part.ref, bom)
        elif _GENERIC_MCU_RE.search(ident):
            problem = _generic_mcu_problem(pins, wired, nc, part.ref)
        else:
            continue
        if problem:
            bad.append(f"{part.ref} ({ident}): {problem}")
    return CheckResult(
        name="9.21 MCU programming path",
        ok=not bad,
        message=(
            "every MCU has a first-flash path"
            if not bad
            else f"{len(bad)} MCU(s) have no guaranteed programming path"
        ),
        offenders=bad,
    )


# Connector / access-point refs are never the controller even when their value
# names one: J1 "ESP32-S3 UART PROGRAM" is a header, not a second MCU.
_MCU_ACCESS_REF_PREFIXES = frozenset({"J", "P", "CN", "CONN", "X", "H", "TP"})


def _is_mcu_part(part) -> bool:
    if _ref_prefix(part.ref) in _MCU_ACCESS_REF_PREFIXES:
        return False
    ident = f"{part.symbol} {part.value}"
    return bool(
        _ESP_FAMILY_RE.search(ident)
        or _RP2040_FAMILY_RE.search(ident)
        or _GENERIC_MCU_RE.search(ident)
    )


def _programming_access_parts(bom) -> list:
    """Parts a programmer can physically reach: any TP test pad, or a
    connector-class part (J/P/CN, plus H which some designs use for pin
    headers -- keyword-gated, so H mounting holes never match) whose identity
    names a programming interface or USB (native-USB flash / UART-bridge
    designs)."""
    out = []
    for p in bom.parts:
        pref = _ref_prefix(p.ref)
        if pref == "TP":
            out.append(p)
            continue
        if pref not in ("J", "P", "CN", "H"):
            continue
        ident = f"{p.symbol} {p.value} {p.sourcing_note or ''}"
        if _PROG_ACCESS_PART_RE.search(ident) or _USB_PART_RE.search(ident):
            out.append(p)
    return out

def _ch32_wch_link_gaps(bom, mcus, access) -> list[str]:
    """Prove a named WCH-Link header carries the CH32 flash/recovery conductors.

    The general access-part check still permits a deliberately exposed test-pad
    programming path. A connector specifically labeled WCH-Link, however, makes
    a stronger, checkable claim: its SWIO, supply, return, and (where exposed)
    reset conductors must actually reach the MCU.
    """
    if not bom.connections:
        return []
    info, _ = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    gaps: list[str] = []
    for mcu in mcus:
        ident = f"{mcu.symbol} {mcu.value}"
        if not _CH32_FAMILY_RE.search(ident):
            continue
        headers = [
            part
            for part in access
            if _PROG_ACCESS_PART_RE.search(
                f"{part.symbol} {part.value} {getattr(part, 'sourcing_note', None) or ''}"
            )
            and re.search(
                r"wch[-_ ]?linke?",
                f"{part.symbol} {part.value} {getattr(part, 'sourcing_note', None) or ''}",
                re.I,
            )
        ]
        if not headers:
            continue
        pins = info.get(mcu.ref, {})
        wired = nets.get(mcu.ref, {})
        swio_pins = {
            number
            for number, pin in pins.items()
            if _CH32_SWIO_PIN_RE.search(pin["name"] or "")
        }
        vdd_pins = {
            number
            for number, pin in pins.items()
            if re.fullmatch(r"V(?:DD|CC)", pin["name"] or "", re.I)
        }
        ground_pins = {
            number
            for number, pin in pins.items()
            if re.fullmatch(r"V(?:SS|GND)|GND", pin["name"] or "", re.I)
        }
        reset_pins = {
            number
            for number, pin in pins.items()
            if _CH32_RESET_PIN_RE.fullmatch(pin["name"] or "")
        }
        if not swio_pins or not vdd_pins or not ground_pins:
            continue
        required = {
            "SWIO": {wired[number] for number in swio_pins if wired.get(number)},
            "VDD": {wired[number] for number in vdd_pins if wired.get(number)},
            "GND": {wired[number] for number in ground_pins if wired.get(number)},
        }
        if reset_pins:
            required["NRST"] = {
                wired[number] for number in reset_pins if wired.get(number)
            }
        missing_by_header: dict[str, list[str]] = {}
        for header in headers:
            header_nets = set(nets.get(header.ref, {}).values())
            missing = sorted(
                conductor
                for conductor, mcu_nets in required.items()
                if not (mcu_nets & header_nets)
            )
            if not missing:
                break
            missing_by_header[header.ref] = missing
        else:
            details = ", ".join(
                f"{ref} missing {', '.join(missing)}"
                for ref, missing in sorted(missing_by_header.items())
            )
            gaps.append(
                f"{mcu.ref} ({ident}): WCH-Link header must carry MCU SWIO, VDD, GND"
                + (", and NRST" if "NRST" in required else "")
                + f"; {details}"
            )
    return gaps


# Button/part identities for the family strap rules. Matched against
# "symbol value sourcing_note" like _PROG_ACCESS_PART_RE.
_STM32_FAMILY_RE = re.compile(r"stm32", re.I)
_BOOT_BUTTON_RE = re.compile(r"boot|io0\b|gpio0\b|io9\b|download|flash.?mode", re.I)
_RESET_BUTTON_RE = re.compile(r"reset|\brst\b|\ben\b|enable|\brun\b", re.I)
_USB_UART_BRIDGE_RE = re.compile(
    r"cp210\d|ch340|ch910\d|ft232|ftdi|pl2303|usb.?(?:to.?)?(?:uart|serial)|"
    r"uart.?bridge",
    re.I,
)


_ROM_UART_MODULE_PINS = {
    "esp32-s3-wroom-1": ("2", "1", "37", "36", "3", "27"),
    "esp32-s3-mini-1u-n4r2": ("3", "1", "39", "40", "45", "4"),
    "esp32-c3-mini-1-h4x": ("3", "1", "31", "30", "8", "23"),
}


def _rom_uart_module_pins(part):
    record = _reviewed_identity_for_bom_part(part)
    return _ROM_UART_MODULE_PINS.get(record.bundle) if record else None


def _rom_uart_headers(bom, info):
    """Only the explicitly named, physically resolved single-row header."""
    return [
        part for part in bom.parts
        if _ref_prefix(part.ref) in ("J", "P", "CN", "H")
        and getattr(part, "assembly", True)
        and (part.value or "").strip().upper() == "UART PROGRAM"
        and (part.symbol or "").lower() == "connector_generic:conn_01x06"
        and set(info.get(part.ref, {})) == set("123456")
    ]


def _rom_uart_programming_proven(bom, part, info=None, architecture=None):
    """Prove all six physical connections, including a fitted TX series link."""
    module_pins = _rom_uart_module_pins(part)
    if not module_pins or not bom.connections:
        return False
    if info is None:
        info, _ = _pin_info_by_ref(bom)
    if not set(module_pins) <= set(info.get(part.ref, {})):
        return False
    # A pin on multiple nets or an NC endpoint is not a physical connection.
    pin_nets = defaultdict(set)
    net_groups = defaultdict(list)
    for connection in bom.connections:
        net = connection.net_name
        if not net or not net.strip():
            continue
        net_groups[net].append(connection)
        for endpoint in connection.endpoints:
            pin_nets[(endpoint.ref, endpoint.pin)].add(net)
    nc = {(ep.ref, ep.pin) for ep in (bom.no_connect_pins or [])}
    if isinstance(architecture, dict):
        try:
            architecture = Architecture.model_validate(architecture)
        except (TypeError, ValueError):
            architecture = None
    def field(row, name, default=None):
        return row.get(name, default) if isinstance(row, dict) else getattr(row, name, default)

    part_sheets = {p.ref: getattr(p, "sheet", None) for p in bom.parts}
    declared = {
        field(row, "name"): {field(endpoint, "sheet") for endpoint in field(row, "endpoints", ())}
        for row in field(architecture, "inter_sheet_nets", ()) or ()
    }

    def unambiguous(net):
        groups = net_groups[net]
        if len(groups) == 1:
            return True
        sheets = [field(group, "sheet") for group in groups]
        if not all(sheets) or len(set(sheets)) != len(sheets):
            return False
        if any(
            part_sheets.get(endpoint.ref) != sheet
            for group, sheet in zip(groups, sheets)
            for endpoint in group.endpoints
        ):
            return False
        # Global power symbols join these exact names. Other crossings need
        # declared sheet endpoints; same spelling alone is not proof.
        return is_power_or_ground_name(net) or set(sheets) <= declared.get(net, set())

    def connected(ref, pin, net):
        return (
            (ref, pin) not in nc
            and pin_nets[(ref, pin)] == {net}
            and pin in info.get(ref, {})
        )

    def other_end(net, endpoint):
        pins = [(ep.ref, ep.pin) for group in net_groups[net] for ep in group.endpoints]
        if len(pins) != 2 or pins.count(endpoint) != 1:
            return None
        return pins[1] if pins[0] == endpoint else pins[0]

    def tx_series_link(mcu_endpoint, header_endpoint, mcu_net, header_net):
        # Only the reviewed, fitted 499 Ω damper is a valid substitute for
        # direct TX wiring. Neither side may share the net with other loads.
        inside = other_end(mcu_net, mcu_endpoint)
        outside = other_end(header_net, header_endpoint)
        if (inside is None or outside is None or inside[0] != outside[0]
                or {inside[1], outside[1]} != {"1", "2"}):
            return False
        resistor = next((p for p in bom.parts if p.ref == inside[0]), None)
        return bool(
            resistor is not None
            and _ref_prefix(resistor.ref) == "R"
            and getattr(resistor, "assembly", True)
            and (getattr(resistor, "mpn", None) or "").upper() == "RC0603FR-07499RL"
            and (resistor.value or "").strip().upper() == "499R"
            and (resistor.symbol or "").lower() == "device:r"
            and getattr(resistor, "footprint", None) == "Resistor_SMD:R_0603_1608Metric"
            and set(info.get(resistor.ref, {})) == {"1", "2"}
            and connected(*inside, mcu_net)
            and connected(*outside, header_net)
        )

    for header in _rom_uart_headers(bom, info):
        shared = []
        tx_mcu_net = None
        for header_pin, module_pin in zip("123456", module_pins):
            header_endpoint, mcu_endpoint = (header.ref, header_pin), (part.ref, module_pin)
            if any(ep in nc or len(pin_nets[ep]) != 1 for ep in (header_endpoint, mcu_endpoint)):
                break
            header_net = next(iter(pin_nets[header_endpoint]))
            mcu_net = next(iter(pin_nets[mcu_endpoint]))
            if not unambiguous(header_net):
                break
            if mcu_net != header_net:
                if (header_pin != "3" or not unambiguous(mcu_net)
                        or not tx_series_link(mcu_endpoint, header_endpoint, mcu_net, header_net)):
                    break
                tx_mcu_net = mcu_net
            elif header_pin == "3" and other_end(header_net, mcu_endpoint) != header_endpoint:
                break
            shared.append(header_net)
        if not (
            len(shared) == 6
            and len(set(shared)) == 6
            and tx_mcu_net not in shared
            and _net_is_positive_rail(shared[0])
            and _net_looks_ground(shared[1])
        ):
            continue
        vdd, ground = shared[:2]

        bypass = any(
            _ref_prefix(p.ref) == "C"
            and set(info.get(p.ref, {})) == {"1", "2"}
            and (
                (connected(p.ref, "1", vdd) and connected(p.ref, "2", ground))
                or (connected(p.ref, "2", vdd) and connected(p.ref, "1", ground))
            )
            for p in bom.parts
        )
        def connector_supplies(positive, negative):
            return any(
                p.ref not in (part.ref, header.ref)
                and getattr(p, "assembly", True)
                and str(getattr(p, "recipe_role", None) or "") != "program_header"
                and str(getattr(p, "value", None) or "").strip().upper() != "UART PROGRAM"
                and _ref_prefix(p.ref) in ("J", "P", "CN")
                and any(connected(p.ref, num, positive) for num in info.get(p.ref, {}))
                and any(connected(p.ref, num, negative) for num in info.get(p.ref, {}))
                for p in bom.parts
            )

        def reviewed_converter_supplies(p):
            record = _reviewed_identity_for_bom_part(p)
            if record is None or not getattr(p, "assembly", True):
                return False
            topology = record.support_network.get("topology")
            if topology not in {"integrated-buck", "buck-with-output-inductor"}:
                return False
            voltage = record.operating_limits.get("output_voltage_v")
            ports = record.port_pins
            input_pin, output_pin, ground_pin = (
                ports.get("input"), ports.get("output", ports.get("output_sense")),
                ports.get("ground", ports.get("power_ground")),
            )
            if (
                not isinstance(voltage, (int, float))
                or not 3.0 <= voltage <= 3.6
                or not input_pin or not output_pin or not ground_pin
                or not connected(p.ref, output_pin, vdd)
                or not connected(p.ref, ground_pin, ground)
                or len(pin_nets[(p.ref, input_pin)]) != 1
            ):
                return False
            input_net = next(iter(pin_nets[(p.ref, input_pin)]))
            def reference_cap(mpn, rail):
                return bool(mpn) and any(
                    _ref_prefix(cap.ref) == "C"
                    and getattr(cap, "assembly", True)
                    and (cap.mpn or "").casefold() == str(mpn).casefold()
                    and set(info.get(cap.ref, {})) == {"1", "2"}
                    and (
                        (connected(cap.ref, "1", rail) and connected(cap.ref, "2", ground))
                        or (connected(cap.ref, "2", rail) and connected(cap.ref, "1", ground))
                    )
                    for cap in bom.parts
                )

            if not (
                input_net not in (vdd, ground)
                and unambiguous(input_net)
                and connected(p.ref, input_pin, input_net)
                and any(reference_cap(mpn, input_net)
                        for mpn in record.support_network.get("reviewed_input_cap_mpns", ()))
                and reference_cap(record.support_network.get("reference_output_cap_mpn"), vdd)
            ):
                return False
            if topology == "buck-with-output-inductor":
                switch_pin = ports["switch_node"]
                switch_nets = pin_nets[(p.ref, switch_pin)]
                switch_net = next(iter(switch_nets)) if len(switch_nets) == 1 else None
                if (switch_net in (None, input_net, vdd, ground)
                        or not connected(p.ref, switch_pin, switch_net)):
                    return False
                endpoint = other_end(switch_net, (p.ref, switch_pin))
                if endpoint is None or endpoint[1] not in {"1", "2"}:
                    return False
                inductor = next((item for item in bom.parts if item.ref == endpoint[0]), None)
                fitted = (_reviewed_identity_for_bom_part(inductor)
                          if inductor and getattr(inductor, "assembly", True) else None)
                if (
                    fitted is None
                    or fitted.identity != record.support_network["reference_inductor_mpn"].casefold()
                    or not connected(*endpoint, switch_net)
                    or not connected(inductor.ref, "2" if endpoint[1] == "1" else "1", vdd)
                ):
                    return False
            if connector_supplies(input_net, ground):
                return True
            transfers, defects = _qualified_recipe_pass_through_pairs(architecture, bom)
            return not defects and any(
                target == input_net
                and upstream not in (vdd, ground)
                and unambiguous(upstream)
                and connector_supplies(upstream, ground)
                for upstream, target in transfers
            )

        # A power-output electrical type alone does not establish that its
        # source is powered.  The reviewed fixed-output converter alternative
        # must have a physical input connector and common return.
        source = connector_supplies(vdd, ground) or any(
            reviewed_converter_supplies(p)
            for p in bom.parts if p.ref not in (part.ref, header.ref)
        )
        if bypass and source:
            return True
    return False


def _rom_uart_candidate(bom, part):
    """BOM-stage eligibility only; this is not a wiring proof."""
    if not _rom_uart_module_pins(part):
        return False
    info, _ = _pin_info_by_ref(bom)
    return bool(_rom_uart_headers(bom, info))


def _rom_uart_available(bom, part, architecture=None):
    if not bom.connections:
        return _rom_uart_candidate(bom, part)
    return _rom_uart_programming_proven(bom, part, architecture=architecture)


def _family_strap_gaps(bom, mcus, access, architecture=None) -> list[str]:
    """Bootloader-strap families need more than "a USB connector exists".

    Returns one offender string per MCU whose family requirement is unmet;
    families outside the two rules (and unrecognizable parts) are never
    judged. Part-presence only -- runs at BOM commit, where the model can
    still ADD the missing button/header (wiring-level strap analysis stays
    §9.21's job).
    """

    def _ident(p) -> str:
        return f"{p.symbol} {p.value} {getattr(p, 'sourcing_note', None) or ''}"

    buttons = [p for p in bom.parts if _ref_prefix(p.ref) in ("SW", "S")]
    tps = [p for p in bom.parts if _ref_prefix(p.ref) == "TP"]
    swd_access = [p for p in access if _PROG_ACCESS_PART_RE.search(_ident(p))]
    bridge = any(_USB_UART_BRIDGE_RE.search(_ident(p)) for p in bom.parts)
    gaps: list[str] = []
    for part in mcus:
        ident = f"{part.symbol} {part.value}".strip()
        if _RP2040_FAMILY_RE.search(ident):
            if not (swd_access or buttons or len(tps) >= 2):
                gaps.append(
                    f"{part.ref} ({ident}): RP2040 cannot re-enter its USB "
                    "bootloader without holding BOOTSEL at reset -- add a "
                    "BOOTSEL button/jumper (SW ref), an SWD header (name "
                    "'SWD' in its value), or TP pads on SWD/BOOTSEL"
                )
        elif _ESP_FAMILY_RE.search(ident):
            has_boot = any(_BOOT_BUTTON_RE.search(_ident(p)) for p in buttons)
            has_reset = any(_RESET_BUTTON_RE.search(_ident(p)) for p in buttons)
            if not (bridge or (has_boot and has_reset) or len(tps) >= 2
                    or _rom_uart_available(bom, part, architecture)):
                gaps.append(
                    f"{part.ref} ({ident}): entering ESP32 download mode "
                    "needs the BOOT strap plus a reset -- add BOOT and "
                    "EN/RESET buttons (SW refs, named so), or a USB-UART "
                    "bridge with DTR/RTS auto-reset, or TP pads on the "
                    "straps"
                )
        elif _STM32_FAMILY_RE.search(ident):
            # STM32's ROM bootloader (USB-DFU and UART alike) is only entered
            # with BOOT0 pulled HIGH at reset, so "has a USB connector" is not
            # a programming story on its own -- self-eval 2026-07-27 run_24
            # shipped an STM32F042 whose assumed path was native-USB DFU with
            # no BOOT0 access part anywhere in the BOM (and died in reconcile
            # asking for exactly that). One TP suffices: BOOT0 to a pad,
            # reset by power cycle.
            has_boot = any(_BOOT_BUTTON_RE.search(_ident(p)) for p in buttons)
            if not (swd_access or bridge or has_boot or tps):
                gaps.append(
                    f"{part.ref} ({ident}): entering the STM32 ROM bootloader "
                    "(USB-DFU/UART) needs BOOT0 pulled HIGH at reset and no "
                    "other programming story exists -- add an SWD header "
                    "(name 'SWD'/'DEBUG' in its value), a BOOT0 button/jumper "
                    "(SW ref, named BOOT), or a TP test pad on BOOT0"
                )
    return gaps


_USB_CONNECTOR_DM_PIN_RE = re.compile(r"^(?:DN|DM|D-|USB_?DM|USB_D-)\d*$", re.I)
_USB_CONNECTOR_DP_PIN_RE = re.compile(r"^(?:DP|D\+|USB_?DP|USB_D\+)\d*$", re.I)
_USB_HEADER_IDENTITY_RE = re.compile(r"conn_01x|pinheader|pin header|\bheader\b", re.I)
_NATIVE_USB_OFFENDER_PREFIX = "native_usb_programming_required"
_USB_SERIES_REF_PREFIXES = frozenset({"R", "RV", "RT", "RP"})


def _usb_connector_pins(info, ref) -> tuple[list[str], list[str]]:
    """(D- pin numbers, D+ pin numbers) resolved from the symbol's pin names."""
    pins = info.get(ref) or {}
    dm = sorted(
        num for num, pin in pins.items() if _USB_CONNECTOR_DM_PIN_RE.match(pin["name"] or "")
    )
    dp = sorted(
        num for num, pin in pins.items() if _USB_CONNECTOR_DP_PIN_RE.match(pin["name"] or "")
    )
    return dm, dp


def _usb_data_connector_parts(bom, info) -> list:
    """Socket parts that expose both a D- and a D+ pin (not a header/bridge).

    A UART bridge (CH340/CP210x/FT232/...) also carries D-/D+ pins on its host
    side, but it is not a USB *data connector*: nothing plugs into it, and its
    device side speaks UART. It must never satisfy a native-USB programming
    contract.
    """
    out = []
    for part in bom.parts:
        if _ref_prefix(part.ref) not in (_CONNECTOR_PREFIXES | {"H"}):
            continue
        ident = f"{part.symbol} {part.value} {part.sourcing_note or ''}"
        if not _USB_PART_RE.search(ident) or _USB_HEADER_IDENTITY_RE.search(ident):
            continue
        if _USB_UART_BRIDGE_RE.search(ident):
            continue
        if part.ref not in info:
            out.append(part)  # unresolvable symbol: accept the USB identity
            continue
        dm, dp = _usb_connector_pins(info, part.ref)
        if dm and dp:
            out.append(part)
    return out


def _usb_series_other_pin(part, pin, info, nets) -> str | None:
    """The far pin of a real two-terminal series resistor, else None."""
    if _ref_prefix(part.ref) not in _USB_SERIES_REF_PREFIXES:
        return None
    pins = info.get(part.ref) or {}
    if len(pins) != 2:
        return None
    others = [num for num in pins if num != pin]
    if len(others) != 1:
        return None
    wired = nets.get(part.ref, {})
    if not wired.get(pin) or not wired.get(others[0]):
        return None
    if wired[pin] == wired[others[0]]:
        return None
    return others[0]


def _usb_feed_through_other_pin(part, pin) -> str | None:
    record = _reviewed_identity_for_bom_part(part)
    if record is None:
        return None
    for first, second in (record.support_network or {}).get("usb_feed_through_pairs", ()):
        if pin == first:
            return second
        if pin == second:
            return first
    return None


def _usb_reachable_pins(bom, info, nets, by_ref, start_pins) -> set[tuple[str, str]]:
    """Reachability over same-net copper and the two permitted series elements."""
    net_pins: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            net_pins[connection.net_name].append((endpoint.ref, endpoint.pin))
    reachable: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    stack = list(start_pins)
    while stack:
        ref, pin = stack.pop()
        if (ref, pin) in seen:
            continue
        seen.add((ref, pin))
        net = nets.get(ref, {}).get(pin)
        if not net:
            continue
        # Never bridge through a rail or ground: D-/D+ are signal conductors.
        if _net_looks_ground(net) or _net_is_positive_rail(net) or _net_looks_power(net):
            continue
        endpoints = net_pins.get(net, [])
        reachable.update(endpoints)
        for endpoint_ref, endpoint_pin in endpoints:
            part = by_ref.get(endpoint_ref)
            if part is None:
                continue
            other = _usb_series_other_pin(part, endpoint_pin, info, nets)
            if other is None:
                other = _usb_feed_through_other_pin(part, endpoint_pin)
            if other is not None:
                stack.append((endpoint_ref, other))
    return reachable


def _native_usb_programming_gaps(bom, mcus, architecture=None) -> list[str]:
    """§9.29 native-USB proof: each reviewed native MCU's D-/D+ must reach the
    correspondingly named pins of ONE physical USB data connector.

    Part-presence runs at BOM commit (before wiring); the reachability proof
    runs once connections exist. Net names never substitute for the physical
    pins, so renaming a net cannot fake a connection.
    """
    info, _pin_count = _pin_info_by_ref(bom)
    nets = _nets_by_ref(bom)
    by_ref = {part.ref: part for part in bom.parts}
    connectors = _usb_data_connector_parts(bom, info)
    gaps: list[str] = []
    for part in mcus:
        ident = f"{part.symbol} {part.value}".strip()
        family = next((row for row in _NATIVE_USB_FAMILIES if row[0].search(ident)), None)
        if family is None:
            continue
        if _rom_uart_available(bom, part, architecture):
            continue
        if _RP2040_FAMILY_RE.search(ident) and (
            _rp2040_swd_access(bom, part.ref)
            or (
                not bom.connections
                and any(
                    _PROG_ACCESS_PART_RE.search(
                        f"{access_part.symbol} {access_part.value} {access_part.sourcing_note or ''}"
                    )
                    for access_part in _programming_access_parts(bom)
                )
            )
        ):
            continue
        _family_re, dm_fn, dp_fn = family
        offender = f"{_NATIVE_USB_OFFENDER_PREFIX}:{part.ref}"
        if not bom.connections:
            if not connectors:
                gaps.append(
                    f"{offender} ({ident}): native USB programming needs one "
                    "physical USB data connector (a receptacle with real D-/D+ "
                    "pins); a header, UART bridge or power-only connector cannot "
                    "replace it"
                )
            continue
        pins = info.get(part.ref) or {}
        dm_pins = sorted(num for num, pin in pins.items() if dm_fn in (pin["name"] or "").upper())
        dp_pins = sorted(num for num, pin in pins.items() if dp_fn in (pin["name"] or "").upper())
        if not dm_pins or not dp_pins:
            gaps.append(
                f"{offender} ({ident}): the native USB {dm_fn}/{dp_fn} pins are "
                "unresolvable on this symbol; restore the reviewed device symbol"
            )
            continue
        wired = nets.get(part.ref, {})
        dm_net = next((wired[num] for num in dm_pins if wired.get(num)), None)
        dp_net = next((wired[num] for num in dp_pins if wired.get(num)), None)
        if dm_net is None or dp_net is None:
            gaps.append(
                f"{offender} ({ident}): {dm_fn}/{dp_fn} native USB data line is "
                "left open; both D- and D+ must reach the USB data connector"
            )
            continue
        if dm_net == dp_net:
            gaps.append(
                f"{offender} ({ident}): native USB D- and D+ share net "
                f"{dm_net!r}; the pair must stay distinct into the connector"
            )
            continue
        reachable_dm = _usb_reachable_pins(
            bom, info, nets, by_ref, [(part.ref, num) for num in dm_pins]
        )
        reachable_dp = _usb_reachable_pins(
            bom, info, nets, by_ref, [(part.ref, num) for num in dp_pins]
        )
        if reachable_dm & reachable_dp:
            gaps.append(
                f"{offender} ({ident}): native USB D- and D+ are shorted "
                "through a reviewed series path"
            )
            continue
        ok = False
        swapped = False
        for connector in connectors:
            connector_dm, connector_dp = _usb_connector_pins(info, connector.ref)
            if not (connector_dm and connector_dp):
                continue
            d_ok = any((connector.ref, num) in reachable_dm for num in connector_dm)
            p_ok = any((connector.ref, num) in reachable_dp for num in connector_dp)
            if d_ok and p_ok:
                ok = True
                break
            if any((connector.ref, num) in reachable_dm for num in connector_dp) or any(
                (connector.ref, num) in reachable_dp for num in connector_dm
            ):
                swapped = True
        if ok:
            continue
        reason = (
            "D- and D+ are swapped at the connector"
            if swapped
            else "no series path reaches a connector's corresponding pins (open "
            "line, wrong pin, or a path ending at a header/bridge)"
        )
        gaps.append(
            f"{offender} ({ident}): native USB D-/D+ do not both reach the "
            f"correspondingly named pins of one physical USB data connector -- {reason}"
        )
    return gaps


def check_mcu_programming_access(bom, architecture=None) -> CheckResult:
    """§9.29 (hard) -- an MCU board must be physically programmable.

    Two layers, matching what is statically decidable at each stage:

    * **Part presence** (works at BOM commit, before wiring): a BOM containing
      an MCU must also contain a programming-ACCESS part -- a programming
      header (UPDI/SWD/JTAG/ICSP, named as such), TP test pads, or a USB
      connector (native-USB or UART-bridge designs). KC-HN59RJ shipped an
      ATtiny412 whose UPDI had a pullup but no header or pad: electrically
      fine, physically unprogrammable -- and "pre-programmed" as a silent
      default is not an accepted answer; test pads cost nothing and satisfy
      even a "no connectors" brief.
    * **WCH-Link reachability** (runs once ``connections`` exist, at wiring
      commit): a header named for the CH32 WCH-Link path must carry SWIO, VDD,
      GND and, when exposed by the MCU package, NRST. Test-pad paths remain
      valid alternatives.

    * **UPDI reachability** (runs once ``connections`` exist, at wiring
      commit): a UPDI-programmed MCU's UPDI pin must share a net with one of
      those access parts. Wired-to-a-pullup-only is the observed failure
      mode; conservative for other families (SWD heuristics stay §9.21).
    * **Reviewed ESP32 ROM UART**: reviewed S3-MINI-1U-N4R2, S3-WROOM-1
      and C3-MINI-1-H4X modules may instead use a UART PROGRAM 1x6 header.
      Each header contact must reach its module contact on a distinct net;
      TX can use the exact fitted series resistor. The supply and return must
      reach a real power input with the required bypass and conversion path.
      Before wiring, the header is only a candidate and proves no connection.


    **Family strap/reset requirements** (part presence, BOM commit): "has a
    USB connector" is NOT a sufficient programming story for bootloader-strap
    families -- self-eval 2026-07-19 gated two boards at cap 50 on exactly
    this:

    * RP2040 (run_10): entering the ROM USB bootloader after first flash
      needs BOOTSEL held at reset -- without a BOOTSEL button/jumper or an
      SWD access part the board is one bad firmware away from a brick.
    * ESP32 family (run_30): entering download mode needs the BOOT strap +
      a reset, so the BOM must carry BOOT+EN/RESET buttons, or a USB-UART
      bridge (DTR/RTS auto-reset), or strap test pads.
    * STM32 (2026-07-27 run_24): the ROM bootloader (USB-DFU/UART) is only
      entered with BOOT0 HIGH at reset -- a BOM whose only story is native
      USB must also carry a BOOT0 affordance (button/jumper/TP) or SWD
      access.
    """
    mcus = [p for p in bom.parts if _is_mcu_part(p)]
    if not mcus:
        return CheckResult(name="9.29 MCU programming access", ok=True, message="no MCU in BOM")
    access = _programming_access_parts(bom)
    if not access:
        return CheckResult(
            name="9.29 MCU programming access",
            ok=False,
            message=(
                "the BOM has an MCU but NO programming-access part; add a "
                "programming header for the MCU's interface (3-pin UPDI header "
                "for ATtiny/AVR 0/1-series, 2x5 or 1x4 SWD header for "
                "STM32/nRF/RP2040 -- name the interface in the part's value) "
                "or, when the brief forbids connectors, TP test-pad parts on "
                "the programming pins; a USB connector also satisfies this for "
                "native-USB or UART-bridge designs"
            ),
            offenders=[f"{p.ref} ({p.symbol} {p.value})" for p in mcus],
        )
    bad: list[str] = []
    bad.extend(_family_strap_gaps(bom, mcus, access, architecture))
    bad.extend(_native_usb_programming_gaps(bom, mcus, architecture))
    bad.extend(_ch32_wch_link_gaps(bom, mcus, access))
    if bom.connections:
        from collections import defaultdict as _dd

        access_refs = {p.ref for p in access}
        info, _ = _pin_info_by_ref(bom)
        nets = _nets_by_ref(bom)
        refs_on_net: dict[str, set[str]] = _dd(set)
        for c in bom.connections:
            for ep in c.endpoints:
                refs_on_net[c.net_name].add(ep.ref)
        for part in mcus:
            pins = info.get(part.ref, {})
            wired = nets.get(part.ref, {})
            updi = [n for n, p in pins.items() if _UPDI_PIN_RE.search(p["name"])]
            if updi:
                reachable = any(
                    wired.get(n) and (refs_on_net.get(wired[n], set()) & access_refs) for n in updi
                )
                if not reachable:
                    bad.append(
                        f"{part.ref} ({part.symbol} {part.value}): UPDI pin "
                        f"{'/'.join(updi)} does not reach any programming-access "
                        f"part ({', '.join(sorted(access_refs))}); wire the UPDI "
                        "net to a header pin or test pad (keeping the existing "
                        "pullup is fine)"
                    )
            if _RP2040_FAMILY_RE.search(f"{part.symbol} {part.value}"):
                problem = _rp2040_boot_problem(pins, wired, set(), part.ref, bom)
                if problem:
                    bad.append(f"{part.ref} ({part.symbol} {part.value}): {problem}")
    return CheckResult(
        name="9.29 MCU programming access",
        ok=not bad,
        message=(
            ("programming access parts present; wiring remains unproven"
             if not bom.connections else "every MCU has a physical programming path")
            if not bad
            else f"{len(bad)} MCU(s) missing a workable programming/recovery "
            f"path (strap buttons, debug access, or reachability)"
        ),
        offenders=bad,
    )


def mcu_programming_facts(bom, architecture=None) -> dict | None:
    """Deterministic programming-path facts for the eval digest (2026-07-27
    fix-plan P2.5).

    The judge re-derived programmability from a digest that never carried the
    §9.29/§9.21 verdicts and over-fired ``unprogrammable_mcu`` on boards those
    checks deliberately accept (a BOOTSEL button + USB is the RP2040 ROM UF2
    path; a UPDI TP pad satisfies a no-connectors brief). Handing the judge
    the computed verdict pre-empts the guess, exactly like
    ``regulator_vout_facts``. Returns ``None`` when the BOM has no MCU."""
    mcus = [p for p in bom.parts if _is_mcu_part(p)]
    if not mcus:
        return None
    access = _programming_access_parts(bom)
    acc = check_mcu_programming_access(bom, architecture)
    path = check_mcu_programming_path(bom)
    return {
        "mcus": [f"{p.ref} ({p.symbol} {p.value})".strip() for p in mcus],
        "access_parts": [f"{p.ref} ({(p.value or p.symbol).strip()})" for p in access],
        "access_ok": acc.ok,
        "wiring_committed": bool(bom.connections),
        "rom_uart_proven": [
            p.ref for p in mcus if _rom_uart_programming_proven(bom, p, architecture=architecture)
        ],
        "access_problems": list(acc.offenders),
        "path_ok": path.ok,
        "path_problems": list(path.offenders),
    }


# ---------- §9.22 breakout / adapter intent (advisory) ----------
#
# A "breakout" or "adapter" board's whole job is to map one connector's pins onto
# another's, so at least one net must BRIDGE the two connectors. #11 fpc-breakout
# emitted 49 nets with NONE spanning both connectors -- J1 (FPC) and J2 (header)
# on mutually disconnected nets -- so the breakout did nothing. ERC/DRC are clean
# (every pin is on a legal net), so only an intent-aware check sees it.
#
# A DETECTOR, not a normalizer: the actual pin mapping is a synthesis-intent
# decision, not mechanically derivable. Advisory like §9.21 -- surfaced as a
# wiring open_question, never a hard fab gate -- and gated on a breakout/adapter
# brief with >=2 connectors, so a normal multi-connector board never trips it.

_BREAKOUT_RE = re.compile(
    r"break[- ]?out|breakout|adapter|adaptor|pass[- ]?through|fan[- ]?out", re.I
)
_CONNECTOR_PREFIXES = frozenset({"J", "P", "CN", "CONN", "X"})


def check_breakout_connectivity(intent, bom, architecture: Architecture | None = None) -> CheckResult:
    """§9.22 (advisory) -- on a breakout/adapter brief, at least one net must
    bridge the two connectors. See the section comment."""
    name = "9.22 breakout connectivity"
    if intent is None or bom is None or not bom.connections:
        return CheckResult(name=name, ok=True, message="not applicable")
    text = " ".join([intent.goal or ""] + list(getattr(intent, "constraints", []) or []))
    if not _BREAKOUT_RE.search(text):
        return CheckResult(name=name, ok=True, message="not a breakout/adapter brief")
    conns = {p.ref for p in bom.parts if _ref_prefix(p.ref) in _CONNECTOR_PREFIXES}
    if len(conns) < 2:
        return CheckResult(name=name, ok=True, message="fewer than two connectors")
    # A net has one connection row per sheet. Only merge those rows when
    # Architecture actually declares the crossing, never on label alone.
    crossings = {
        net.name: {ep.sheet for ep in net.endpoints}
        for net in (architecture.inter_sheet_nets if architecture else ())
    }
    members = defaultdict(set)
    for row in bom.connections:
        scope = None if row.sheet in crossings.get(row.net_name, ()) else row.sheet
        members[row.net_name, scope].update(ep.ref for ep in row.endpoints if ep.ref in conns)
    bridging = sum(len(refs) >= 2 for refs in members.values())
    if bridging == 0:
        # A conversion breakout must *not* short its analog output to a logic
        # input. Require the entire ladder and feedback path instead.
        if architecture and any(r.family == "mcp6001-follower" for r in architecture.requirements):
            from kicraft.design.reviewed_composition import verify_crossings
            from kicraft.design.reviewed_dac import verify
            try:
                verify_crossings(architecture, bom)
                verify(bom)
            except ValueError as exc:
                return CheckResult(name=name, ok=False, message="broken conversion path",
                                   offenders=[str(exc)])
            return CheckResult(name=name, ok=True, message="verified buffered ladder path")
        return CheckResult(
            name=name,
            ok=False,
            message="breakout/adapter brief but no net bridges the connectors",
            offenders=[
                f"connectors {sorted(conns)} share zero bridging nets -- the "
                "breakout's job (mapping one connector's pins to the other) is "
                "undone"
            ],
        )
    return CheckResult(name=name, ok=True, message=f"{bridging} net(s) bridge the connectors")


# ---------- §9.9 connectivity (Stage B) ----------


_LIB_ID_RE = re.compile(r'\(lib_id\s+"([^"]+)"')


@lru_cache(maxsize=512)
def _symbol_pin_count(symbol: str) -> int | None:
    """How many electrical pins a library symbol declares, or None if unresolved.

    None is deliberately NOT 0: a symbol this checkout cannot resolve has not
    been shown to be pinless, so it must not earn the exemption below."""
    from .symbol_pinout import lookup_pins

    try:
        return len(lookup_pins(symbol)["pins"])
    except Exception:  # noqa: BLE001 - any lookup failure means "unknown"
        return None


def check_connectivity(
    project_dir: Path, project_stem: str, *, board_fabricated: frozenset[str] = frozenset()
) -> CheckResult:
    """§9.9 — every leaf sheet with ≥2 component symbols must contain at
    least one ``(wire …)`` or at least one ``(symbol (lib_id "power:…")…)``
    instance. A leaf with components but zero electrical artifacts is a
    Stage-B regression (or a Stage-A pre-wiring snapshot, which is gated
    out by the caller).

    Two structural exemptions, both narrower than the rule they silence:

    ``board_fabricated`` lists the symbols of parts the BOM marks as board-fabricated
    (``assembly=False``): a leaf built only from those — the prototyping pad field — has no
    wires by design, because its pads ARE the user's own wiring surface. The exemption
    reads the BOM's own flag, never a name or a library prefix, so a leaf that is merely
    unwired is still reported.

    A leaf whose parts all declare **zero pins** (mounting holes and the like) is exempt
    for the same reason from the other direction: a part with no pin cannot be wired, so
    "0 wires" is that leaf's correct state rather than lost connectivity. The count comes
    from the symbol library, so it is a property of the part, not of its name."""
    bad: list[str] = []
    root_name = f"{project_stem}.kicad_sch"
    for sch in sorted(project_dir.glob("*.kicad_sch")):
        if sch.name == root_name:
            continue  # root has no components
        text = sch.read_text()
        components: list[str] = []
        power_symbols = 0
        for _offset, block in _iter_symbol_instance_blocks(text):
            lib_id_m = _LIB_ID_RE.search(block)
            if lib_id_m and lib_id_m.group(1).startswith("power:"):
                power_symbols += 1
            else:
                components.append(lib_id_m.group(1) if lib_id_m else "")
        if len(components) < 2:
            continue
        if components and all(symbol in board_fabricated for symbol in components):
            continue  # a bare board-fabricated field, wired by the user
        if components and all(_symbol_pin_count(symbol) == 0 for symbol in components):
            continue  # pinless mechanical parts: nothing to wire
        # Wire count (top-level only is fine — wires never appear inside
        # lib_symbols).
        wire_count = text.count("(wire")
        if wire_count == 0 and power_symbols == 0:
            bad.append(f"{sch.name}: {len(components)} components, 0 wires, 0 power symbols")
    return CheckResult(
        name="9.9 connectivity",
        ok=not bad,
        message=(
            "every leaf has wires or power symbols"
            if not bad
            else "leaf(s) without electrical connectivity"
        ),
        offenders=bad,
    )


# ---------- §9.12 ERC (Stage B) ----------


def check_erc(project_dir: Path, project_stem: str) -> CheckResult:
    """§9.12 — ``kicad-cli sch erc`` reports 0 errors.

    Skips gracefully when ``kicad-cli`` is not installed. Treats only
    severity=error as failing; warnings are tolerated per the spec's
    v1 non-goal of ERC zero-warnings.
    """
    root_sch = project_dir / f"{project_stem}.kicad_sch"
    if not root_sch.is_file():
        return CheckResult(name="9.12 ERC", ok=False, message=f"{root_sch.name} missing")
    canonical_report = project_dir / f"{project_stem}_erc.rpt"
    out_path = project_dir / f"{project_stem}.{uuid4().hex}_erc.rpt"
    try:
        proc = subprocess.run(
            [
                "kicad-cli",
                "sch",
                "erc",
                "--format",
                "json",
                "--output",
                str(out_path),
                str(root_sch),
            ],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
    except FileNotFoundError:
        return CheckResult(
            name="9.12 ERC",
            ok=True,
            message="kicad-cli not available; ERC skipped",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            name="9.12 ERC",
            ok=False,
            message="kicad-cli timed out after 60s",
        )
    if proc.returncode != 0:
        return CheckResult(
            name="9.12 ERC",
            ok=False,
            message=f"kicad-cli sch erc failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip()}",
        )


    if not out_path.exists():
        return CheckResult(
            name="9.12 ERC",
            ok=False,
            message=(f"kicad-cli sch erc exit {proc.returncode}; no report at {out_path.name}"),
        )
    report_text = out_path.read_text()
    error_lines: list[str] = []
    try:
        report = json.loads(report_text)
        sheets = report["sheets"]
        if not isinstance(sheets, list):
            raise ValueError("sheets must be a list")
        for sheet in sheets:
            violations = sheet["violations"]
            if not isinstance(violations, list):
                raise ValueError("violations must be a list")
            for v in violations:
                if str(v.get("severity", "")).lower() == "error":
                    desc = v.get("description", "")
                    error_lines.append(f"{sheet.get('path', '?')}: {desc}")
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError) as exc:
        return CheckResult(
            name="9.12 ERC",
            ok=False,
            message=f"invalid kicad-cli ERC JSON report: {exc}",
        )
    try:
        os.link(out_path, canonical_report)
    except FileExistsError:
        pass  # Preserve an existing report; this invocation has its own.


    if error_lines:
        return CheckResult(
            name="9.12 ERC",
            ok=False,
            message=f"{len(error_lines)} ERC error(s)",
            offenders=error_lines[:20],
            report_path=out_path.name,
        )
    return CheckResult(
        name="9.12 ERC", ok=True, message="ERC clean (0 errors)", report_path=out_path.name
    )


# ---------- §9.13 netlist faithfulness (Stage B) ----------


def _extract_netlist_groups(netlist_text: str) -> list[set[tuple[str, str]]]:
    """Parse a kicadsexpr netlist into one (ref, pin) set per net.

    Paren-scans each ``(net ...)`` block (escape-aware) and collects its
    ``(node (ref "..") (pin "..") ...)`` entries. Power-symbol pseudo-refs
    (``#PWR..``, ``#FLG..``) are dropped.
    """
    groups: list[set[tuple[str, str]]] = []
    node_re = re.compile(r'\(node\s+\(ref\s+"([^"]+)"\)\s+\(pin\s+"([^"]+)"\)')
    i = 0
    n = len(netlist_text)
    while True:
        start = netlist_text.find("(net ", i)
        if start == -1:
            break
        depth = 0
        in_str = False
        j = start
        while j < n:
            c = netlist_text[j]
            if in_str:
                if c == "\\":
                    j += 2
                    continue
                if c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        block = netlist_text[start : j + 1]
        pins = {(ref, pin) for ref, pin in node_re.findall(block) if not ref.startswith("#")}
        if pins:
            groups.append(pins)
        i = j + 1
    return groups


def _compare_netlist_to_bom(
    extracted: list[set[tuple[str, str]]], bom
) -> tuple[list[str], list[str], list[str]]:
    """Compare extracted (ref, pin) net groups against ``bom.connections``.

    Returns ``(merges, splits, lost)``: human-readable merge descriptions for
    extracted nets containing pins of bom nets that share neither a name
    nor an endpoint; split descriptions for one bom net whose wired pins
    scatter across >1 extracted net; and ``ref.pin`` strings for wired pins
    absent from every extracted net. Same-named connections are expected to
    unify (local labels per sheet, power symbols / hier labels across sheets),
    as are connections sharing an endpoint — anything beyond that landing
    in one extracted net is a merge the design never asked for, and anything
    less (a bom net in several extracted nets) is a stub the emitter dropped.
    """
    bom_refs = {p.ref for p in bom.parts}
    ep_group: dict[tuple[str, str], str] = {}
    parent: dict[str, str] = {}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_name: dict[str, str] = {}
    for c in bom.connections:
        key = f"{c.sheet}//{c.net_name}"
        parent.setdefault(key, key)
        if c.net_name in by_name:
            union(key, by_name[c.net_name])
        else:
            by_name[c.net_name] = key
        for ep in c.endpoints:
            e = (ep.ref, str(ep.pin))
            if e in ep_group:
                union(key, ep_group[e])
            ep_group[e] = key

    # Library-backed sheets carry parts the BOM never wired; restrict both
    # directions of the comparison to endpoints bom.connections knows.
    wired = set(ep_group)
    seen: set[tuple[str, str]] = set()
    merges: list[str] = []
    # Which extracted-net indices each bom net (union-find root) lands in, and
    # the known pins seen for that root — for the cohesion (split) check below.
    group_indices: dict[str, set[int]] = defaultdict(set)
    group_pins: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for idx, net_pins in enumerate(extracted):
        known = {e for e in net_pins if e in wired and e[0] in bom_refs}
        seen |= known
        nets_here = {find(ep_group[e]) for e in known}
        if len(nets_here) > 1:
            names = sorted({g.split("//", 1)[1] for g in nets_here})
            sample = sorted(f"{r}.{p}" for r, p in known)[:6]
            merges.append(f"nets {names} merged at pins {sample}")
        for e in known:
            root = find(ep_group[e])
            group_indices[root].add(idx)
            group_pins[root].add(e)

    # Cohesion: a bom net whose wired pins scatter across >1 extracted net was
    # not fully joined by the emitter. A dropped stub (a connector pin on a
    # sheet with no realized connection, an undeclared cross-sheet net) leaves
    # the pin on its own singleton auto-net -- present, so not "lost", and one
    # bom net, so not a "merge" -- yet electrically orphaned (pin_not_connected
    # + label_dangling). This is the class §9.11/§9.13's older checks could not
    # see; it is caught structurally here against the KiCad-extracted netlist.
    splits: list[str] = []
    for root, idxs in group_indices.items():
        if len(idxs) > 1:
            name = root.split("//", 1)[1]
            sample = sorted(f"{r}.{p}" for r, p in group_pins[root])[:8]
            splits.append(f"net {name!r} split across {len(idxs)} nets at pins {sample}")

    lost = sorted(f"{r}.{p}" for (r, p) in wired - seen if r in bom_refs)
    return merges, sorted(splits), lost


def check_netlist_faithfulness(project_dir: Path, project_stem: str, bom) -> CheckResult:
    """§9.13 — the KiCad-extracted netlist matches ``bom.connections``.

    ERC misses two classes of wiring corruption this catches directly:

    - **lost pins** — a wired pin absent from the extracted netlist. Seen
      when an unescaped quote corrupted a child sheet (KiCad loads it as
      empty: every part on it vanishes from netlist AND board) and when a
      de-collision pass abandoned a pin's stub.
    - **silent net merges** — pins of two BOM nets landing in ONE extracted
      net with no shared endpoint to justify it. Seen when a slid label
      landed on a foreign stub (ISP_MISO≡ISP_MOSI): two labels on one wire
      is legal KiCad, so ERC stays quiet while MISO is shorted to MOSI.
    - **cohesion splits** — one BOM net whose wired pins scatter across
      several extracted nets: the emitter drew no stub for a pin (a connector
      pin on a sheet with no realized connection, an undeclared cross-sheet
      net), leaving it on its own singleton auto-net. This is the
      pin_not_connected + label_dangling class that slipped past §9.11 (which
      only checks bom.connections, already correct) — a model cannot fake it,
      since it is measured against the KiCad-extracted netlist of what was
      actually emitted.
    """
    root_sch = project_dir / f"{project_stem}.kicad_sch"
    if not root_sch.is_file():
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=False,
            message=f"{root_sch.name} missing",
        )
    out_path = project_dir / f"{project_stem}.{uuid4().hex}_netlist_check.net"
    try:
        result = subprocess.run(
            [
                "kicad-cli",
                "sch",
                "export",
                "netlist",
                "--format",
                "kicadsexpr",
                "--output",
                str(out_path),
                str(root_sch),
            ],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
    except FileNotFoundError:
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=True,
            message="kicad-cli not available; netlist check skipped",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=False,
            message="kicad-cli timed out after 60s",
        )
    if result.returncode != 0:
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=False,
            message=f"kicad-cli netlist export failed (exit {result.returncode}): "
                    f"{result.stderr.strip()}",
        )
    if not out_path.exists():
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=False,
            message="kicad-cli produced no netlist",
        )
    extracted = _extract_netlist_groups(out_path.read_text())

    merges, splits, lost = _compare_netlist_to_bom(extracted, bom)
    offenders = merges + splits + [f"pin missing from netlist: {e}" for e in lost]
    if offenders:
        return CheckResult(
            name="9.13 netlist faithfulness",
            ok=False,
            message=(
                f"{len(merges)} unexpected net merge(s), "
                f"{len(splits)} dropped-stub split(s), "
                f"{len(lost)} wired pin(s) lost"
            ),
            offenders=offenders[:20],
        )
    out_path.unlink(missing_ok=True)
    n_wired = len({(ep.ref, str(ep.pin)) for c in bom.connections for ep in c.endpoints})
    return CheckResult(
        name="9.13 netlist faithfulness",
        ok=True,
        message=f"netlist matches bom.connections ({n_wired} wired pins)",
    )


# ---------- aggregator ----------


def collect_validations(
    project_dir: Path,
    project_stem: str,
    bom=None,
    architecture=None,
) -> list[CheckResult]:
    """Run §9.1-§9.12 and return ALL results (does not raise).

    When ``bom`` is provided AND has a non-empty ``connections`` list,
    §9.10 (pin existence), §9.11 (net coverage), §9.9 (connectivity),
    §9.12 (ERC) and §9.13 (netlist faithfulness) also run. The latter
    three are Stage-B checks that only make sense once schematic wires +
    power symbols are being emitted.
    """
    results = [
        check_schematic_version(project_dir),
        check_footprints_nonempty(project_dir),
        check_pin_directions(project_dir),
        check_sheetfile_refs_resolve(project_dir),
        check_autoplacer_is_valid_json(project_dir, project_stem),
        check_named_refs_exist(project_dir, project_stem),
        check_refdes_uniqueness(project_dir, project_stem),
        check_library_interface_match(project_dir, project_stem),
    ]
    if bom is not None and bom.connections:
        results.append(check_pin_existence(bom))
        results.append(check_net_coverage(bom))
        results.append(check_power_pin_polarity(bom))
        results.append(check_two_terminal_self_short(bom))
        results.append(check_repeated_block_coverage(bom))
        results.append(check_regulator_feedback_vout(bom))
        results.append(check_rf_feed_isolation(bom))
        results.append(check_single_net_per_pin(bom))
        results.append(check_family_wiring_contracts(bom))
        results.append(check_mcu_programming_access(bom, architecture))
        if architecture is not None:
            results.append(check_external_adc_driver_ownership(architecture, bom))
        results.append(
            check_connectivity(
                project_dir,
                project_stem,
                board_fabricated=frozenset(part.symbol for part in bom.parts if not part.assembly),
            )
        )
        results.append(check_erc(project_dir, project_stem))
        results.append(check_netlist_faithfulness(project_dir, project_stem, bom))
    return results


def run_validations(
    project_dir: Path,
    project_stem: str,
    bom=None,
    architecture=None,
) -> list[CheckResult]:
    """Run §9.1-§9.12 (see ``collect_validations``) and raise
    ``SynthesisValidationError`` if any check failed."""
    results = collect_validations(project_dir, project_stem, bom=bom, architecture=architecture)
    failures = [r for r in results if not r.ok]
    if failures:
        raise SynthesisValidationError(failures)
    return results


# ---------- §9.7 separate smoke (opt-in by caller) ----------


def run_solve_subcircuits_smoke(
    project_dir: Path, project_stem: str, timeout_s: float = 60.0
) -> CheckResult:
    """§9.7 — `solve-subcircuits <PROJECT>.kicad_sch` exits 0.

    Runs in a subprocess with a timeout. Returns a CheckResult; does NOT
    raise so the caller can decide to surface or skip.
    """
    root_sch = project_dir / f"{project_stem}.kicad_sch"
    if not root_sch.is_file():
        return CheckResult(
            name="9.7 solve-subcircuits smoke",
            ok=False,
            message=f"{root_sch.name} missing",
        )
    try:
        proc = subprocess.run(
            ["python", "-m", "kicraft.cli.solve_subcircuits", str(root_sch)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(project_dir),
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            name="9.7 solve-subcircuits smoke",
            ok=False,
            message=f"timed out after {timeout_s}s",
        )
    except FileNotFoundError as e:
        return CheckResult(
            name="9.7 solve-subcircuits smoke",
            ok=False,
            message=f"could not invoke python: {e}",
        )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).splitlines()[-5:]
        return CheckResult(
            name="9.7 solve-subcircuits smoke",
            ok=False,
            message=f"exit {proc.returncode}",
            offenders=tail,
        )
    return CheckResult(name="9.7 solve-subcircuits smoke", ok=True, message="exit 0")


# ---------------------------------------------------------------------------
# §9.23 — named-part substitution detection: when a resolved BOM part is a
# class substitution of what the brief named (e.g. "binding-post terminals"
# → screw-terminal-5mm-2p), surface it rather than silently committing.
# ---------------------------------------------------------------------------


def check_named_part_substitutions(intent, bom) -> CheckResult:
    """§9.23 (advisory) — detect BOM parts that silently substituted a named
    part from the intent.

    Each named part from ``intent.named_parts`` should appear (as a substring)
    in at least one BOM part's value, mpn, or sourcing_note. When a named part
    doesn't match anything, it was likely substituted with a different class
    of component — warn via open_question rather than committing silently.
    """
    name = "9.23 named-part substitution"
    if intent is None or bom is None:
        return CheckResult(name=name, ok=True, message="not applicable")
    named = list(getattr(intent, "named_parts", None) or [])
    if not named:
        return CheckResult(name=name, ok=True, message="no named parts in intent")
    parts_text = " ".join(
        f"{p.value} {p.mpn or ''} {p.sourcing_note or ''}" for p in (bom.parts or [])
    ).lower()
    from kicraft.design.part_identity import (
        class_key, lowerer_witnesses_physical_class, physical_inventory_record,
        reviewed_record_realizes_class,
    )

    offenders: list[str] = []
    servo_verified = None
    converter_verified = None
    dac_verified = None
    from kicraft.design import reviewed_radio
    from kicraft.design.reviewed_composition import breakout_header_descriptor, verify_breakout, verify_channel
    for np in named:
        np_lower = np.lower()
        key = class_key(np)
        if re.fullmatch(r"3\.5\s*mm (?:audio )?jacks?", np_lower):
            key = "audio-jack-3-5mm"
        if key in {"op-amp", "operational-amplifier", "resistor", "pin-header", "screw-terminal", "p-channel-mosfet",
                   "audio-jack-3-5mm",
                   "n-channel-mosfet"} and any(
            reviewed_record_realizes_class(
                physical_inventory_record(mpn=p.mpn, symbol=p.symbol, footprint=p.footprint), key,
            )
            for p in bom.parts if p.assembly
        ):
            continue
        # An order code alone cannot establish the interface. Require the
        # reviewed contact graph before treating a role as a named part.
        if key in {"trim-pot", "trim-potentiometer", "bnc", "bnc-connector"}:
            try:
                verify_channel(bom)
            except ValueError:
                pass
            else:
                continue
        from kicraft.design import reviewed_fanout
        if key in {"fpc-ffc-connector", "ffc-connector", "fpc-connector"} or reviewed_fanout.flex_descriptor(np):
            try:
                reviewed_fanout.verify(bom)
            except ValueError:
                pass
            else:
                continue
        if breakout_header_descriptor(np):
            try:
                if any(p.resolution_id == "fpc-connector@1" for p in bom.parts):
                    reviewed_fanout.verify(bom)
                else:
                    verify_breakout(bom)
            except ValueError:
                pass
            else:
                continue
        if any(np_lower == name.casefold() for name in reviewed_radio.INTERFACE_NAMES):
            try:
                reviewed_radio.verify(bom)
            except ValueError:
                pass
            else:
                continue
        flash_descriptor = key in {"qspi-flash", "qspi-flash-memory", "qspi-nor-flash"}
        if key == "swd-header" or flash_descriptor or key.endswith("crystal"):
            from kicraft.server import reviewed_rp2040, reviewed_stm

            if key == "swd-header" or reviewed_rp2040._matches_crystal_descriptor(np, 8):
                proof = reviewed_stm.verify
            elif flash_descriptor or reviewed_rp2040._matches_crystal_descriptor(np):
                proof = reviewed_rp2040.verify
            else:
                proof = None
            try:
                if proof is not None:
                    proof(bom)
                    continue
            except ValueError:
                pass
        if lowerer_witnesses_physical_class("r2r-ladder@1", np):
            if dac_verified is None:
                from kicraft.design.reviewed_dac import verify

                try:
                    verify(bom)
                except ValueError:
                    dac_verified = False
                else:
                    dac_verified = True
            if dac_verified:
                continue
        if np_lower in {"dc-dc converter", "screw terminals"}:
            if converter_verified is None:
                from kicraft.design.reviewed_dualrail import verify
                try:
                    verify(bom)
                except ValueError:
                    converter_verified = False
                else:
                    converter_verified = True
            if converter_verified:
                continue
        # Exact order codes alone do not describe a header's application.
        # Only accept the class claim when the actual powered channels prove it.
        if re.fullmatch(r"3[- ]pin servo headers?|power screw terminals?", np_lower):
            if servo_verified is None:
                from kicraft.design.reviewed_servo import verify
                try:
                    verify(bom)
                except ValueError:
                    servo_verified = False
                else:
                    servo_verified = True
            if servo_verified:
                continue
        if np_lower in {"usb-c", "usb-c receptacle", "usb-a", "usb-a receptacle", "db9", "de9",
                        "db9 connector", "de9 connector", "qwiic"}:
            # A connector may display only its order code. A USB controller,
            # cable note or an incompatible footprint is not a receptacle.
            feature = {"db9": "db9-connector", "de9": "db9-connector", "qwiic": "qwiic-connector"}.get(
                np_lower.split()[0], f"{np_lower.split()[0]}-receptacle"
            )
            if any(
                p.mpn
                and (part := physical_inventory_record(mpn=p.mpn, symbol=p.symbol, footprint=p.footprint))
                and feature in part.physical_features
                for p in bom.parts
            ):
                continue
        if np_lower not in parts_text:
            # Check a relaxed token-level match: every token of the named part
            # should appear somewhere in the parts corpus (e.g. "binding post"
            # tokens "binding" + "post" both appear, but "binding-post terminals"
            # vs "screw-terminal" — "terminals" appears but "binding" does not).
            tokens = [
                t for t in np_lower.replace("-", " ").replace("_", " ").split() if len(t) > 2
            ]  # skip short tokens like "a", "1u"
            missing = [t for t in tokens if t not in parts_text]
            if len(missing) >= len(tokens) // 2:
                offenders.append(
                    f"named part {np!r} not found in BOM values/notes (missing tokens: {missing})"
                )
    if offenders:
        return CheckResult(
            name=name,
            ok=False,
            message=f"{len(offenders)} named part(s) may have been substituted",
            offenders=offenders,
        )
    return CheckResult(name=name, ok=True, message="all named parts match BOM")


# ---------- §9.33 typed exact-part accountability (hard) ----------
#
# Exact identity is authoritative only when it crosses the architecture
# boundary in ``Requirement.exact_part``. Free-form functional-spec and
# architecture prose may explain a choice, but cannot silently create a new
# BOM identity contract.

# The head is case-insensitive (mixed-case MCU names: `ATtiny1614`, `esp32 C3`), and the tail
# accepts lower case so a directly-attached suffix survives (`atmega328p`). The tail stops at a
# hyphen that introduces a lower-case letter, because that is prose, not an order code: under
# the previous global IGNORECASE the tail swallowed the hyphenated English modifier after a part
# name, so "LM358-based" and "CH32V003-based" (live cohort 2026-09-26, seeds 52/53/56) became
# phantom named parts that no recipe could own and the architecture stage refused the board. A
# real upper-case order-code suffix (`-WROOM-1-N16R8`, `-TR`) stays whole.
_MPN_TOKEN_RE = re.compile(
    r"\b(?:(?i:ESP32[ _-][CS]\d|(?:ATtiny|ATmega)[ _-]?[0-9]{2,}|[A-Z]{2,4}[0-9]{2,}))"
    r"(?:[A-Za-z0-9.]|[-/](?=[A-Z0-9])|\+(?![0-9]))*",
)
_MPN_STOPWORD_RE = re.compile(
    r"^(?:USB|COM|GPIO|ADC|DAC|TIM|UART|USART|SPI|I2C|I2S|CAN|PWM|AIN|AOUT|"
    r"EXTI|REV|VER|LQFP|TQFP|QFN|DFN|SOIC|SOP|SSOP|TSSOP|MSOP|SOT|DIP|PDIP|"
    r"SOD|BGA|TO|IEC|ISO|AWG|PINS?|LEDS?|PCS|BITS?|MHZ|KHZ|HZ|MM|MIL|MA|MV|"
    r"VCC|VDD|VBAT|VBUS|VSYS|VOUT|VIN)[0-9]",
    re.IGNORECASE,
)

_NONCOMMITTAL_EXAMPLE_RE = re.compile(
    r"\((?:e\.?\s*g\.?|for example|such as)\b[^)]*\)",
    re.IGNORECASE,
)


def named_part_tokens(texts) -> dict[str, str]:
    """Return conservative normalized MPN/family tokens from arbitrary text."""
    out: dict[str, str] = {}
    for text in texts:
        text = _NONCOMMITTAL_EXAMPLE_RE.sub("", str(text))
        for match in _MPN_TOKEN_RE.finditer(text):
            token = match.group(0).rstrip(".-")
            if _MPN_STOPWORD_RE.match(token):
                continue
            out.setdefault(token.lower(), token)
    return out


def spec_named_tokens(functional_spec, architecture) -> dict[str, str]:
    """Return typed architecture exact-part tokens keyed by lowercase form."""
    del functional_spec
    if architecture is None:
        return {}
    exact_parts = [
        requirement.exact_part
        for requirement in (getattr(architecture, "requirements", None) or [])
        if getattr(requirement, "exact_part", None)
    ]
    return named_part_tokens(exact_parts)


# Compatibility for callers that imported the former private helper.
_spec_named_tokens = spec_named_tokens


def check_spec_named_mpn_substitutions(functional_spec, architecture, bom) -> CheckResult:
    """§9.33 (hard) -- every spec-named MPN is either in the BOM or in the
    ``bom.substitutions`` ledger. See the section comment."""
    name = "9.33 spec-named part accountability"
    if bom is None or (functional_spec is None and architecture is None):
        return CheckResult(name=name, ok=True, message="not applicable")
    tokens = spec_named_tokens(functional_spec, architecture)
    if not tokens:
        return CheckResult(name=name, ok=True, message="no spec-named MPNs to account for")
    parts_text = " ".join(
        f"{p.value} {p.mpn or ''} {p.sourcing_note or ''}" for p in (bom.parts or [])
    ).lower()
    surfaced = " ".join(
        [f"{s.wanted} {s.got} {s.reason}" for s in (getattr(bom, "substitutions", None) or [])]
        + list(bom.assumptions or [])
    ).lower()
    offenders = [
        f"spec/architecture names {orig!r} but the BOM neither ships it nor "
        f"records a substitution for it"
        for low, orig in sorted(tokens.items())
        if low not in parts_text and low not in surfaced
    ]
    if offenders:
        return CheckResult(
            name=name,
            ok=False,
            message=(
                f"{len(offenders)} spec-named part(s) silently missing from "
                "the BOM -- either use the named part, or add a "
                'bom.substitutions entry {"wanted": "<named part>", "got": '
                '"<shipped part>", "reason": "<why>"} so the swap is '
                "surfaced, not silent"
            ),
            offenders=offenders,
        )
    return CheckResult(name=name, ok=True, message="all spec-named parts shipped or ledgered")


# ---------- §9.34 brief-stated mount type (hard) ----------
#
# 2026-07-27 run_20: the brief said "SMT I2C OLED" and the BOM shipped a
# through-hole OLED (footprint OLED-TH_..._P2.54), unsurfaced -- a
# silent_substitution cap. When the USER's own words pin a mount type to a
# part, a contradicting footprint must be ledgered. Narrow by construction:
# only fires on an explicit SMT/SMD/through-hole qualifier in the intent
# text, only for parts the qualified noun actually matches, and only when
# the footprint classifies unambiguously.

_MOUNT_ASK_RE = re.compile(
    r"\b(?P<mount>SMT|SMD|surface[- ]?mount(?:ed)?|through[- ]?hole|THT)\b"
    r"[ ,]*(?P<noun>(?:[A-Za-z0-9/.+-]+ ?){1,3})",
    re.IGNORECASE,
)
_TH_FOOTPRINT_RE = re.compile(
    r"THT|(?:^|[_:-])TH(?:[_-])|Through.?Hole|_DIP|DIP-|Axial|Radial|P2\.54",
    re.IGNORECASE,
)
_SMD_FOOTPRINT_RE = re.compile(
    r"SMD|SMT|(?:^|[_:-])(?:0402|0603|0805|1206|1210|2512)(?:[_-]|$)|SOIC|"
    r"QFN|LQFP|TQFP|SOT|SSOP|TSSOP|MSOP|BGA|WLCSP|PLCC",
    re.IGNORECASE,
)
_MOUNT_NOUN_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "with",
        "for",
        "from",
        "into",
        "that",
        "this",
        "over",
        "under",
        "onto",
        "plus",
        "component",
        "components",
        "part",
        "parts",
        "device",
        "devices",
        "package",
        "packages",
        "only",
        "all",
        "version",
        "variant",
        "where",
        "possible",
        "preferred",
    }
)


def _mount_class(footprint: str) -> str | None:
    """ "th" / "smd" / None (unclassifiable -- never judged)."""
    th = bool(_TH_FOOTPRINT_RE.search(footprint or ""))
    smd = bool(_SMD_FOOTPRINT_RE.search(footprint or ""))
    if th == smd:
        return None
    return "th" if th else "smd"


def check_mount_type_consistency(intent, bom) -> CheckResult:
    """§9.34 (hard) -- a brief-stated SMT/through-hole qualifier must match
    the shipped footprint, or be ledgered. See the section comment."""
    name = "9.34 brief-stated mount type"
    if intent is None or bom is None:
        return CheckResult(name=name, ok=True, message="not applicable")
    text = " ".join(
        [getattr(intent, "goal", "") or ""]
        + list(getattr(intent, "constraints", None) or [])
        + list(getattr(intent, "named_parts", None) or [])
    )
    surfaced = " ".join(
        [f"{s.wanted} {s.got} {s.reason}" for s in (getattr(bom, "substitutions", None) or [])]
        + list(bom.assumptions or [])
    ).lower()
    offenders: list[str] = []
    for m in _MOUNT_ASK_RE.finditer(text):
        wanted = "smd" if m.group("mount")[:1].lower() == "s" else "th"
        nouns = [
            w.lower()
            for w in m.group("noun").split()
            if len(w) >= 3 and w.lower() not in _MOUNT_NOUN_STOPWORDS
        ]
        if not nouns:
            continue
        for p in bom.parts or []:
            ident = (f"{p.value} {p.symbol} {p.footprint} {p.sourcing_note or ''}").lower()
            hit = [n for n in nouns if n in ident]
            if not hit:
                continue
            got = _mount_class(p.footprint)
            if got is None or got == wanted:
                continue
            if any(n in surfaced for n in hit) or p.ref.lower() in surfaced:
                continue  # the deviation is on the record -- not silent
            offenders.append(
                f"{p.ref} ({p.value}): the brief asks for a "
                f"{'surface-mount' if wanted == 'smd' else 'through-hole'} "
                f"{' '.join(hit)} but footprint {p.footprint!r} is "
                f"{'through-hole' if got == 'th' else 'surface-mount'} -- "
                "use a matching footprint or record the deviation in "
                "bom.substitutions"
            )
    if offenders:
        return CheckResult(
            name=name,
            ok=False,
            message=(
                f"{len(offenders)} part(s) contradict a mount type the brief states explicitly"
            ),
            offenders=offenders,
        )
    return CheckResult(name=name, ok=True, message="no brief-stated mount-type contradictions")


# ---------- §9.24 opposite-edge connector conflict ----------

_OPPOSITE_EDGES = frozenset({frozenset({"top", "bottom"}), frozenset({"left", "right"})})


def check_sheet_connector_edge_conflicts(bom) -> CheckResult:
    """§9.24 — no sheet has edge-zoned connectors on opposite edges.

    A single rigid leaf can only satisfy one edge per axis.  Connectors
    zoned to opposite edges on one sheet guarantee one will strand inboard
    at compose time.  The synthesis stage auto-splits such sheets before
    they reach the BOM commit; this check is a safety net for any case
    the auto-split doesn't cover (e.g. sheet-name collisions).
    """
    ref_sheet: dict[str, str] = {}
    for p in bom.parts or []:
        if p.sheet and p.ref:
            ref_sheet[p.ref] = p.sheet

    sheet_edges: dict[str, set[str]] = defaultdict(set)
    for ref, zone in (bom.component_zones or {}).items():
        edge = zone.get("edge") if isinstance(zone, dict) else None
        sheet = ref_sheet.get(ref)
        if edge and sheet:
            sheet_edges[sheet].add(edge)

    offenders: list[str] = []
    for sheet, edges in sorted(sheet_edges.items()):
        for pair in _OPPOSITE_EDGES:
            if pair.issubset(edges):
                conflicting = sorted(
                    ref
                    for ref, zone in (bom.component_zones or {}).items()
                    if isinstance(zone, dict)
                    and zone.get("edge") in pair
                    and ref_sheet.get(ref) == sheet
                )
                offenders.append(
                    f"sheet {sheet!r} has connectors on opposite edges "
                    f"{sorted(pair)}: {', '.join(conflicting)}"
                )

    return CheckResult(
        name="9.24 no opposite-edge connectors on one sheet",
        ok=not offenders,
        message=(
            "every sheet has compatible edge zones"
            if not offenders
            else f"{len(offenders)} sheet(s) with opposite-edge connectors"
        ),
        offenders=offenders,
    )


# ---------- §9.25 capacitor symbol/footprint polarity consistency ----------
#
# KiCad's capacitor naming convention is unambiguous and machine-checkable:
#   symbol  Device:C*   -> NON-polarized (ceramic/film/etc.)
#   symbol  Device:CP*  -> POLARIZED (aluminium electrolytic / tantalum)
#   footprint  <lib>:C_*        -> NON-polarized
#   footprint  <lib>:CP_*       -> POLARIZED (has a + / cathode marking + a
#                                   physical orientation)
#   any Capacitor_Tantalum_*    -> POLARIZED
# A part whose symbol polarity disagrees with its footprint polarity is always
# wrong: a non-polarized ``Device:C`` on a polarized ``CP_Radial`` footprint (the
# KC-U2VAA8 speaker-crossover film caps -- the BOM stage picked an electrolytic
# can for a film cap) has no polarity to mark, and a ``Device:CP`` on a plain
# ``C_`` footprint loses the + marking. This is DRC/ERC-invisible (both are legal
# in isolation) but a real electrical/assembly defect, so it is gated at BOM
# commit where the model can still re-pick a matching footprint.


def _cap_symbol_polarity(symbol: str) -> str | None:
    """ "polarized" / "nonpolarized" for a KiCad capacitor symbol, else None.

    Classifies by the symbol NAME (the part after ``:``) using the C/CP
    convention. Returns None for anything that is not clearly a capacitor
    symbol, so the check never guesses on custom or unrelated symbols.
    """
    name = symbol.split(":", 1)[1] if ":" in symbol else symbol
    upper = name.upper()
    if upper.startswith("CP") or "POLAR" in upper:
        return "polarized"
    if name == "C" or name.startswith("C_"):
        return "nonpolarized"
    return None


def _cap_footprint_polarity(footprint: str) -> str | None:
    """ "polarized" / "nonpolarized" for a capacitor footprint, else None."""
    lib, _, name = footprint.partition(":")
    if "Tantalum" in lib:
        return "polarized"
    upper = name.upper()
    if upper.startswith("CP_") or "POLAR" in upper:
        return "polarized"
    if upper.startswith("C_"):
        return "nonpolarized"
    return None


def check_capacitor_polarity_consistency(bom) -> CheckResult:
    """§9.25 -- a capacitor's symbol polarity must match its footprint polarity.

    Fires only when BOTH the symbol and the footprint are unambiguously
    classified (KiCad C/CP naming, or a tantalum footprint) AND they disagree,
    so a correctly-paired part never trips and custom/odd names are skipped.
    """
    bad: list[str] = []
    for p in bom.parts or []:
        sym_pol = _cap_symbol_polarity(p.symbol or "")
        if sym_pol is None:
            continue  # not a recognized capacitor symbol
        fp_pol = _cap_footprint_polarity(p.footprint or "")
        if fp_pol is None:
            continue  # unrecognized footprint naming -- don't guess
        if sym_pol == fp_pol:
            continue
        if sym_pol == "nonpolarized":
            hint = (
                "a non-polarized cap must use a non-polarized (C_*) footprint, "
                "not a polarized CP_/tantalum one"
            )
        else:
            hint = (
                "a polarized cap needs a polarized (CP_*) footprint with a + "
                "marking, not a plain C_* one"
            )
        bad.append(
            f"{p.ref}: symbol {p.symbol!r} is {sym_pol} but footprint "
            f"{p.footprint!r} is {fp_pol} -- {hint}"
        )
    return CheckResult(
        name="9.25 capacitor polarity consistency",
        ok=not bad,
        message=(
            "capacitor symbol/footprint polarity agree"
            if not bad
            else f"{len(bad)} capacitor(s) with mismatched symbol/footprint polarity"
        ),
        offenders=bad,
    )


def _functional_block_sheets(
    functional_spec: FunctionalSpec, architecture
) -> tuple[dict[str, set[str]], list[str]]:
    """Resolve only explicit requirement ownership, retaining all owner sheets."""
    block_sheets: dict[str, set[str]] = {block.name: set() for block in functional_spec.blocks}
    sheet_names = {sheet.name for sheet in architecture.sheets}
    bad: list[str] = []
    # A `fabrication` row is a property of the board itself (a printed pad field, a thermal-via
    # field), never a user-visible function: the requirement derived from such a row implements no
    # functional block and no functional block implements it, so membership is not something it
    # can state. Requiring it would refuse every design whose intent carries the feature, so the
    # derived requirement is exempt -- and only that one: a requirement with no `fabrication` row
    # behind it still declares its block, so the gate cannot be cleared by leaving the field out.
    board_feature_ids = {
        row.original_obligation_id
        for row in (getattr(architecture, "obligations", None) or ())
        if row.kind == "fabrication"
    }
    # The same exemption, on the block side. A block whose every committed obligation is a
    # board-wide fact -- a `quantity`, `fabrication` or `negative` row, or a `quantitative` row
    # that measures the board outline or its stack-up (`obligation_requires_requirement_owner`,
    # the predicate the obligation-retention gate already uses) -- is realized by the board itself,
    # so no requirement can implement it: demanding one refuses a design the committed intent
    # legally declared (a brief's "two mounting holes" arrives as a `quantity` row with no part,
    # and the MOUNTING block then had no implementer at all -> every attempt refused). A block
    # carrying ANY obligation that needs a requirement owner is not exempt, so the gate still
    # refuses a block the architecture silently dropped; an id the architecture does not carry is
    # treated the same way (unprovable, not exempt).
    ownership_rows = {
        row.original_obligation_id: row
        for row in (getattr(architecture, "obligations", None) or ())
    }
    board_wide_blocks: set[str] = set()
    for block in functional_spec.blocks:
        ids = list(block.obligation_ids or ())
        if not ids or any(oid not in ownership_rows for oid in ids):
            continue
        if all(
            not obligation_requires_requirement_owner(ownership_rows[oid]) for oid in ids
        ):
            board_wide_blocks.add(block.name)
    if not architecture.requirements:
        bad.append("architecture has no implementation requirements")
    for requirement in architecture.requirements:
        if not requirement.functional_blocks and requirement.id not in board_feature_ids:
            bad.append(f"requirement {requirement.id!r} has no functional_blocks membership")
        if requirement.sheet not in sheet_names:
            bad.append(
                f"requirement {requirement.id!r} references unknown sheet {requirement.sheet!r}"
            )
        for name in requirement.functional_blocks:
            if name not in block_sheets:
                bad.append(f"requirement {requirement.id!r} references unknown block {name!r}")
            elif requirement.sheet in sheet_names:
                block_sheets[name].add(requirement.sheet)
    for name, sheets in block_sheets.items():
        if not sheets and name not in board_wide_blocks:
            bad.append(f"functional block {name!r} has no implementation requirement on a sheet")
    return block_sheets, bad


def check_every_block_has_sheet(functional_spec: FunctionalSpec, architecture) -> CheckResult:
    """Require explicit, complete block membership without prescribing sheet layout.

    Several requirements may implement one block; a composite requirement may
    implement several blocks, and all of them may share a sheet.
    """
    block_sheets, bad = _functional_block_sheets(functional_spec, architecture)
    return CheckResult(
        name="block-sheet mapping",
        ok=not bad,
        message=(
            f"all {len(block_sheets)} functional block(s) have explicit implementation requirements"
            if not bad
            else "; ".join(bad)
        ),
        offenders=bad,
    )


@dataclass
class _FunctionalAnalogPorts:
    contacts: set[str] = field(default_factory=set)
    egress_contacts: set[str] = field(default_factory=set)
    inputs: set[str] = field(default_factory=set)
    outputs: set[str] = field(default_factory=set)
    shunts: set[str] = field(default_factory=set)


def _functional_analog_ports(
    architecture: Architecture,
) -> tuple[dict[str, _FunctionalAnalogPorts], set[str]]:
    """Read public pins from the chosen construction, not from port or sheet prose."""
    from kicraft.design.analog_conditioner import (
        ANALOG_CONDITIONER_LOWERER,
        conditioner_sensor_type,
    )
    from kicraft.design.architecture_intent import _reference_port_name, _supply_port_name
    from kicraft.design.lowering import (
        lower_requirement,
        lowerer_canonical_port_name,
        lowerer_port_direction,
        registered_lowerers,
    )
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.recipes.registry import get_recipe

    rails = set(architecture.power_nets) | architecture.rail_voltages.keys()
    lowerers = {family: row for row in registered_lowerers() for family in row.families}
    selections = defaultdict(list)
    for selection in architecture.recipe_selections:
        for owner in selection.requirement_ids:
            selections[owner].append(selection)

    by_owner = {}
    for requirement in architecture.requirements:
        evidence = by_owner[requirement.id] = _FunctionalAnalogPorts()
        connector = requirement.role == "connector"
        external_source = any(row.kind == "external_analog_source" for row in requirement.obligations)
        ports = requirement.ports
        declared = (
            {port.key: port for port in requirement.declared_interface.ports}
            if requirement.declared_interface is not None else {}
        )
        for key, port in declared.items():
            if key in ports and (
                port.direction == "power" or port.supply_rail is not None
                or port.reference_domain is not None
            ):
                rails.add(ports[key])

        def record(key: str, net: str, direction: str, *, contact: bool = False) -> None:
            if direction == "power":
                rails.add(net)
            elif contact:
                if key not in declared or declared[key].direction not in {"output", "power"}:
                    evidence.contacts.add(net)
                if not external_source and (
                    declared[key].direction if key in declared else direction
                ) in {"output", "bidirectional", "passive"}:
                    evidence.egress_contacts.add(net)
            elif not connector:
                if direction == "input":
                    evidence.inputs.add(net)
                elif direction == "output":
                    evidence.outputs.add(net)

        if requirement.id in selections:
            for selection in selections[requirement.id]:
                try:
                    definition = get_recipe(selection.recipe)
                except (KeyError, ValueError):
                    continue  # An unknown selection cannot witness hardware.
                groups = {
                    part.role: part for part in definition.parts
                    if part.assembly and selection.sheets.get(part.sheet_role) == requirement.sheet
                }
                physical = {pin.net for pin in definition.pins if pin.role in groups}
                contacts = {
                    pin.net for pin in definition.pins
                    if pin.role in groups and groups[pin.role].reference_prefix in _CONNECTOR_PREFIXES
                }
                adc_pins = {
                    pin.pin for pin in definition.allocatable_pins
                    if pin.role in groups and not pin.reserved and "adc" in pin.capabilities
                }
                physical.update(
                    key for key, number in (definition.fixed_port_pins or {}).items()
                    if any(pin.pin == number and pin.role in groups for pin in definition.allocatable_pins)
                )
                for port in definition.ports:
                    net = selection.port_bindings.get(port.name)
                    if net is not None and net == ports.get(port.name) and port.name in physical:
                        record(port.name, net, port.direction, contact=connector and port.name in contacts)
                if not connector:
                    evidence.inputs.update(
                        allocation.net for allocation in selection.pin_allocations
                        if allocation.capability == "adc" and allocation.pin in adc_pins
                        and allocation.net in ports.values()
                    )
            continue

        lowerer = lowerers.get(requirement.family)
        if lowerer is not None:
            try:
                artifact = lower_requirement(requirement)
            except ValueError:
                continue  # A refused lowerer cannot fall back to an authored pin claim.
            wired = {pin.net for pin in artifact.pins}
            contact_roles = {
                group.role for group in artifact.groups
                if group.reference_prefix in _CONNECTOR_PREFIXES
            }
            contacts = {pin.net for pin in artifact.pins if pin.role in contact_roles}
            conditioner = lowerer is ANALOG_CONDITIONER_LOWERER
            for key, net in ports.items():
                canonical = lowerer_canonical_port_name(lowerer, key)
                direction = lowerer_port_direction(lowerer, canonical)
                if direction is None or net not in wired:
                    continue
                if (
                    canonical in lowerer.reference_port_keys or _reference_port_name(canonical)
                    or canonical in lowerer.supply_port_keys
                    or (not connector and _supply_port_name(canonical))
                    or (conditioner and canonical == "isolation_vdd")
                ):
                    rails.add(net)
                elif conditioner and direction == "input":
                    # The on-board conditioner publishes power and reset/isolation control,
                    # not an external amplifier input. Its sensor nodes are private.
                    continue
                elif (
                    conditioner and canonical.startswith("load_return_in_")
                    and conditioner_sensor_type(requirement.parameters) == "current-sense"
                ):
                    evidence.shunts.add(net)
                else:
                    record(key, net, direction, contact=connector and net in contacts)
            continue

        # An uncurated receiver may explicitly declare a signal input; pin inventory
        # and wiring subsequently verify that claim. A connector contact needs a
        # physical pin in the reviewed part's contact inventory even at this stage.
        reviewed = reviewed_part(requirement.exact_part) if connector and requirement.exact_part else None
        for key, port in declared.items():
            if key in ports:
                record(
                    key, ports[key], port.direction,
                    contact=bool(reviewed and reviewed.is_portable_candidate and port.pin in reviewed.contacts),
                )
    return by_owner, rails


def _has_functional_analog_ingress(
    sources: Iterable[CircuitRequirement], destinations: Iterable[CircuitRequirement], *,
    by_owner: dict[str, _FunctionalAnalogPorts], crossings: dict[str, set[str]],
    rails: set[str], driven: set[str],
) -> bool:
    for source in sources:
        source_ports = by_owner[source.id]
        external = source.role == "connector"
        nets = source_ports.contacts if external else source_ports.outputs
        for destination in destinations:
            if source.id == destination.id:
                continue
            destination_ports = by_owner[destination.id]
            for net in nets & (destination_ports.inputs | destination_ports.shunts):
                if net in rails or is_power_or_ground_name(net) or (external and net in driven):
                    continue
                sheets = crossings.get(net, ())
                if source.sheet == destination.sheet or (
                    source.sheet in sheets and destination.sheet in sheets
                ):
                    return True
    return False


def _has_functional_analog_egress(
    sources: Iterable[CircuitRequirement], destinations: Iterable[CircuitRequirement], *,
    by_owner: dict[str, _FunctionalAnalogPorts], crossings: dict[str, set[str]],
    blocked: set[str],
) -> bool:
    for source in sources:
        for destination in destinations:
            if source.id == destination.id:
                continue
            for net in (by_owner[source.id].outputs & by_owner[destination.id].egress_contacts) - blocked:
                if is_power_or_ground_name(net):
                    continue
                sheets = crossings.get(net, ())
                if source.sheet == destination.sheet or (source.sheet in sheets and destination.sheet in sheets):
                    return True
    return False


def check_fs_connections_mapped(functional_spec: FunctionalSpec, architecture) -> CheckResult:
    """Require explicit endpoint ownership and a sheet crossing for each signal.

    Power/ground may use global nets, but still require mapped block endpoints.
    Every declared net endpoint must bind its exact net through a requirement on
    that sheet. A shared bus may cover several pairs. Analog signals at a
    connector need a real contact and the correct on-board receiving input or
    driven output, including when both blocks share a sheet.
    """
    block_sheets, bad = _functional_block_sheets(functional_spec, architecture)
    bound_nets: dict[str, set[str]] = defaultdict(set)
    owners_by_block = defaultdict(list)
    known_sheets = {sheet.name for sheet in architecture.sheets}
    for requirement in architecture.requirements:
        bound_nets[requirement.sheet].update(requirement.ports.values())
        if requirement.sheet in known_sheets:
            for block in requirement.functional_blocks:
                owners_by_block[block].append(requirement)
    for net in architecture.inter_sheet_nets:
        for endpoint in net.endpoints:
            if net.name not in bound_nets.get(endpoint.sheet, set()):
                bad.append(
                    f"inter-sheet net {net.name!r} endpoint on sheet {endpoint.sheet!r} "
                    "has no requirement.ports value bound to that exact net name"
                )
    crossings = {
        net.name: {endpoint.sheet for endpoint in net.endpoints}
        for net in architecture.inter_sheet_nets
    }
    by_owner = None
    for conn in functional_spec.connections:
        from_sheets = block_sheets.get(conn.from_block, set())
        to_sheets = block_sheets.get(conn.to_block, set())
        if not from_sheets or not to_sheets:
            bad.append(
                f"connection {conn.from_block!r}→{conn.to_block!r} "
                f"({conn.signal_type}) has an unknown or unmapped block endpoint"
            )
            continue
        if conn.signal_type == "analog":
            sources = owners_by_block[conn.from_block]
            destinations = owners_by_block[conn.to_block]
            inputs = [owner for owner in sources if owner.role == "connector"]
            outputs = [owner for owner in destinations if owner.role == "connector"]
            if inputs or outputs:
                if by_owner is None:
                    by_owner, rails = _functional_analog_ports(architecture)
                    drivers = Counter(net for ports in by_owner.values() for net in ports.outputs)
                    driven = set(drivers)
                    egress_blocked = rails | {net for net, count in drivers.items() if count > 1}
                    for owner in architecture.requirements:
                        egress_blocked.update(by_owner[owner.id].shunts)
                        if owner.role == "connector" and any(
                            row.kind == "external_analog_source" for row in owner.obligations
                        ):
                            egress_blocked.update(owner.ports.values())
                explicit_input = any(row.kind == "external_analog_source"
                                     for owner in inputs for row in owner.obligations)
                if inputs and _has_functional_analog_ingress(
                    inputs if explicit_input else sources, destinations,
                    by_owner=by_owner, crossings=crossings, rails=rails, driven=driven,
                ):
                    continue
                if outputs and not explicit_input and (
                    not inputs or any(by_owner[source.id].outputs for source in sources)
                ):
                    if not _has_functional_analog_egress(
                        sources, outputs, by_owner=by_owner, crossings=crossings, blocked=egress_blocked,
                    ):
                        bad.append(
                            f"connection {conn.from_block!r}→{conn.to_block!r} (analog) has no "
                            "reviewed analog egress: bind a public driven output to a physical "
                            "destination connector contact on the same non-power net, with an "
                            "exact sheet crossing when the owners are on different sheets."
                        )
                    continue
                bad.append(
                    f"connection {conn.from_block!r}→{conn.to_block!r} (analog) has no "
                    "reviewed external analog ingress: bind a physical source connector "
                    "contact to a public receiving signal input on the destination owner, "
                    "on the same non-power net with an exact crossing if on different sheets. "
                    "If no reviewed path can meet the committed functional spec, revise the "
                    "upstream functional spec to reconcile the sensor source with the brief; "
                    "do not substitute a required device or replace an explicit off-board source."
                )
                continue
        if conn.signal_type in ("power", "ground") or from_sheets & to_sheets:
            continue
        covered = any(
            from_sheets & endpoints and to_sheets & endpoints for endpoints in crossings.values()
        )
        if not covered:
            bad.append(
                f"connection {conn.from_block!r}→{conn.to_block!r} "
                f"({conn.signal_type}) crosses sheets but has no inter_sheet_net"
            )
    return CheckResult(
        name="fs-connection mapping",
        ok=not bad,
        message=(
            "every functional connection has mapped endpoints and declared sheet crossings"
            if not bad
            else f"{len(bad)} functional connection mapping defect(s)"
        ),
        offenders=bad,
    )


def check_composed_wiring(
    architecture, bom, *, declared_interface_scope: str = "all"
) -> list[CheckResult]:
    """The same electrical/terminal gates at early construction and wiring commit."""
    checks = [
        check_pin_existence(bom),
        check_net_coverage(bom),
        check_power_pin_polarity(bom),
        check_two_terminal_self_short(bom),
        check_rf_feed_isolation(bom),
        check_single_net_per_pin(bom),
        check_family_wiring_contracts(bom),
        check_mcu_programming_access(bom, architecture),
        check_repeated_block_coverage(bom),
        check_regulator_feedback_vout(bom),
        check_reviewed_device_support_networks(bom),
    ]
    if architecture is not None:
        from kicraft.design.usb_identity import USBContractError
        from kicraft.design.synthesis.autoplacer import usb_routing_contracts

        try:
            usb_routing_contracts(architecture, bom)
        except USBContractError as exc:
            checks.append(CheckResult("USB routing contract", False, str(exc),
                                      diagnostic=exc.diagnostic))
        checks.extend([
            check_inter_sheet_nets_realized(architecture, bom),
            check_external_adc_driver_ownership(architecture, bom),
            check_typed_led_current_paths(architecture, bom),
            check_reviewed_input_operating_ranges(architecture, bom),
            check_reviewed_analog_input_ranges(architecture, bom),
            check_reviewed_i2c_address_assignments(architecture, bom),
            check_qwiic_bus_contracts(architecture, bom),
            check_reviewed_power_transfer(architecture, bom),
            check_typed_passive_crossover_values(architecture, bom),
            check_reviewed_constant_current_led_feedback(architecture, bom),
            check_requirement_physical_realization(
                architecture, bom, declared_interface_scope=declared_interface_scope,
            ),
            check_no_dangling_signal_nets(architecture, bom),
        ])
    return checks
