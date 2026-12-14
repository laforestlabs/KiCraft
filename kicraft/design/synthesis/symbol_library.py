"""Extract (symbol "Library:Name" ...) blocks from KiCad symbol libraries.

A leaf ``.kicad_sch`` file must contain a ``(lib_symbols ...)`` block
listing every symbol it references. KiCad expects those blocks to be
the exact text from the corresponding ``<Library>.kicad_sym`` file,
qualified with the library prefix (``Library:Name`` instead of bare
``Name``) and with any ``(extends ...)`` references resolved into a
self-contained block.

This module owns that extraction. Library discovery is delegated to
:mod:`kicraft.design.synthesis.parts_lookup`, which walks the
four-tier parts library before falling back to KiCad stock. Missing
libraries or symbols raise, not warn.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .parts_lookup import (
    DEFAULT_KICAD_SYMBOL_DIR,
    LibraryNotFoundError,
    resolve_symbol_library_path,
)


class SymbolNotFoundError(LookupError):
    """Raised when a KiCad symbol library is missing or the symbol isn't in it."""


# ---------- helpers ----------


def _match_block(text: str, start: int) -> str:
    """Return the parenthesized block beginning at the '(' at `start`.

    String-aware: parens inside quoted values (KiCad Description fields
    routinely contain unbalanced literal parens, e.g. the whole
    ``Conn_*_Row_Letter_Last`` family and ~300 STM32H5/H7 descriptions) must
    not count toward nesting depth -- the naive counter truncated 481 stock
    symbols mid-property, and ``lookup_pins`` then silently reported ZERO
    pins for them (2026-07-19 review §4.3). Handles ``\\"`` escapes.
    """
    if text[start] != "(":
        raise ValueError(f"expected '(' at position {start}, got {text[start]!r}")
    depth = 0
    in_string = False
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if in_string:
            if c == "\\":
                i += 2  # skip the escaped character (\" most importantly)
                continue
            if c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise ValueError("unmatched parenthesis while extracting symbol block")


def _find_symbol_start(text: str, name: str) -> int | None:
    """Locate `(symbol "<name>" ...)` in `text`. Returns the index of `(` or None."""
    needle = f'(symbol "{name}"'
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            return None
        # Verify the character after the name+quote is whitespace or another paren —
        # otherwise we matched a prefix (e.g. "C" matching "CP1").
        after = idx + len(needle)
        if after < len(text) and text[after] in " \t\n\r(":
            return idx
        pos = idx + 1


def _extract_properties(symbol_text: str) -> dict[str, str]:
    """Extract every top-level (property "Name" ...) block from a symbol's text."""
    props: dict[str, str] = {}
    i = 0
    while True:
        idx = symbol_text.find('(property "', i)
        if idx == -1:
            break
        name_start = idx + len('(property "')
        name_end = symbol_text.find('"', name_start)
        name = symbol_text[name_start:name_end]
        block = _match_block(symbol_text, idx)
        props[name] = block
        i = idx + len(block)
    return props


def _get_extends_base(symbol_text: str) -> str | None:
    """Return the base symbol name if `symbol_text` is an `(extends ...)` derivative."""
    m = re.search(r'\(extends "([^"]+)"\)', symbol_text)
    return m.group(1) if m else None


def _resolve_extends_chain(lib_text: str, symbol_name: str) -> str:
    """Resolve (extends ...) by inlining the base's graphics with the derived's properties.

    KiCad's stock libraries usually have a single level of extends; chains
    deeper than that are rare but supported here by recursion.
    """
    start = _find_symbol_start(lib_text, symbol_name)
    if start is None:
        raise SymbolNotFoundError(f"symbol {symbol_name!r} not found in library")
    derived = _match_block(lib_text, start)
    base_name = _get_extends_base(derived)
    if base_name is None:
        return derived

    base_resolved = _resolve_extends_chain(lib_text, base_name)
    # KiCad names a symbol's unit/body-style sub-symbols `<name>_<unit>_<body>`
    # and rejects the whole symbol (the embedded `(lib_symbols ...)` fails to
    # load, leaving the sheet empty) if a sub-symbol's prefix doesn't match the
    # parent. The inherited graphics carry the BASE name's sub-symbols
    # (e.g. `USBLC6-2P6_0_1`), so rename their prefix to the derived name.
    # Do this BEFORE renaming the header: while the header is still the exact
    # `(symbol "<base>"`, the `(symbol "<base>_` pattern can't match it — which
    # matters when the derived name itself begins with `<base>_` (e.g. the base
    # `C` and the derivative `C_Small`).
    merged = base_resolved.replace(f'(symbol "{base_name}_', f'(symbol "{symbol_name}_')
    # Now rename the base symbol header to the derived name. Use the exact bytes
    # `(symbol "<base_name>"` so we don't substring-match inside other symbols
    # in the chain.
    merged = merged.replace(f'(symbol "{base_name}"', f'(symbol "{symbol_name}"', 1)
    derived_props = _extract_properties(derived)
    merged_props = _extract_properties(merged)
    for prop_name, prop_block in derived_props.items():
        if prop_name in merged_props:
            merged = merged.replace(merged_props[prop_name], prop_block, 1)
    return merged


def _qualify_with_prefix(symbol_text: str, symbol_name: str, library: str) -> str:
    """Rewrite (symbol "Name" ...) to (symbol "Library:Name" ...) once."""
    return symbol_text.replace(f'(symbol "{symbol_name}"', f'(symbol "{library}:{symbol_name}"', 1)


# Reference-designator prefixes for device classes whose `input` pins can't be
# meaningfully ERC-policed in KiCraft. Parts imported from LCSC via easyeda2kicad
# inherit EasyEDA's careless pin metadata and routinely arrive typed `input`;
# KiCad's own stock symbols type real logic inputs `input` too (a MOSFET gate, an
# MCU RUN/RESET pin). KiCad ERC then demands an *Output* driver for every `input`
# pin and raises "Input pin not driven by any Output pins" (pin_not_driven) on any
# net that isn't power-flagged. But KiCraft types every driver pin Unspecified
# (the curated-library convention) or `passive` (post-normalization
# electromechanical parts), and KiCad counts NEITHER as an Output driver -- so a
# legitimately-driven input (a reset button on RUN, a GPIO on a gate) trips the
# check purely as an artifact of that convention. We retype `input` pins away at
# the embed choke point, by device class:
#
#   * Truly passive / electromechanical parts (`_PASSIVE_DEVICE_REF_PREFIXES`)
#     -- switches, discrete passives, relay coils, batteries, transducers -- have
#     no logic input and neither drive nor are driven, so `passive` is correct.
#   * Everything else -- connectors (a boundary to a possibly-active off-board
#     bus) AND active devices (ICs U/Q, transistors, crystals) -- becomes
#     `bidirectional`: it needs no driver yet satisfies a connected input, so it
#     never wrongly declares a live bus inert the way `passive` would. This can't
#     mask a genuinely floating pin -- a pin connected to nothing is caught by the
#     §9.11 net-coverage gate (pin type is irrelevant there), and a
#     wired-but-truly-undriven input is the electrical-review LLM's job, because
#     KiCad's Output-driver check is a false positive under KiCraft's convention.
#
# The device class is read from KiCraft's assigned instance refdes when available
# (authoritative: easyeda fills the symbol's intrinsic Reference with arbitrary
# strings like "Card"), falling back to the symbol's own Reference prefix.
_PASSIVE_DEVICE_REF_PREFIXES = frozenset(
    {
        "SW",
        "BTN",
        "PB",
        "KEY",  # switches / buttons
        "R",
        "RN",
        "RV",
        "RT",
        "RP",
        "VR",
        "POT",  # resistors / networks / thermistors / pots
        "C",  # capacitors
        "L",
        "FB",
        "FL",  # inductors / ferrite beads
        "D",
        "LED",
        "CR",
        "DZ",
        "TVS",  # diodes / LEDs / TVS
        "F",
        "FU",  # fuses
        "K",
        "RLY",
        "RL",
        "RY",  # relays (coil + contacts are passive)
        "SOL",
        "MTR",
        "M",  # solenoids / motors (passive loads)
        "BT",
        "BAT",
        "BATT",  # battery holders / cells (passive, per KiCad)
        "TP",  # test points
        "LS",
        "SP",
        "BZ",
        "MK",
        "MIC",  # transducers (speaker / buzzer / mic)
        "ANT",
        "AE",  # antennas
        "MH",  # mounting holes
    }
)

_REFERENCE_PROP_RE = re.compile(r'\(property\s+"Reference"\s+"([^"]*)"')
_REF_ALPHA_PREFIX_RE = re.compile(r"[A-Za-z]+")
_PIN_INPUT_RE = re.compile(r"(\(pin\s+)input\b")


def _ref_alpha_prefix(ref: str | None) -> str | None:
    """Uppercase alphabetic prefix of a refdes (``J2`` -> ``J``), or None."""
    if not ref:
        return None
    pm = _REF_ALPHA_PREFIX_RE.match(ref)
    return pm.group(0).upper() if pm else None


# Switch/phase node of a switching regulator — the pin that drives the
# inductor. Vendored/easyeda-imported regulator symbols routinely mistype it as
# `power_in` (it is an *output*), so KiCad ERC flags ``power_pin_not_driven`` on
# the legitimately-wired {SW, D, L} net. The pin must be typed `power_in` AND
# named exactly one of these tokens, so this can never touch a real power input.
_SWITCH_NODE_PIN_RE = re.compile(
    r"(\(pin\s+)power_in"
    r'(\s+\w+(?:\s*\([^()]*\))*?\s*\(name\s+"(?:PH|SW|LX|PHASE|SWITCH)")',
    re.IGNORECASE,
)


def _normalize_passive_device_pins(symbol_text: str, ref_prefix: str | None = None) -> str:
    """Retype a symbol's stray `input` pins so they can't trip ERC pin_not_driven.

    easyeda2kicad-imported parts (and stock KiCad symbols) type contacts `input`
    that, in KiCraft's all-``Unspecified``/``passive`` driver convention, have no
    Output driver on their net -- KiCad ERC then flags them ``pin_not_driven``
    ("Input pin not driven by any Output pins") even though the schematic is
    electrically fine. We retype them here, at the single embed choke point, by
    device class:

      * passive / electromechanical parts (:data:`_PASSIVE_DEVICE_REF_PREFIXES`)
        -> ``passive`` -- they neither drive nor are driven;
      * everything else -- connectors and active devices (ICs U/Q, transistors,
        crystals) -> ``bidirectional`` -- needs no driver, yet satisfies a
        connected input (KiCad's idiom for a boundary / legitimately-driven pin).

    Retyping active-device inputs is safe (KC-UFHJ42): a *truly* floating pin
    (connected to nothing) is caught by the §9.11 net-coverage gate regardless of
    pin type, and a wired-but-should-be-driven input is the electrical-review
    LLM's job -- KiCad's Output-driver check is a false positive here because
    KiCraft never types its drivers ``output``. See the module comment above.

    The device class is taken from KiCraft's assigned instance refdes
    (``ref_prefix``, e.g. ``U1``) when supplied -- it is authoritative, where
    easyeda fills the symbol's intrinsic ``Reference`` with arbitrary strings
    (a microSD socket arrives ``"Card"``). Falls back to the symbol's own
    Reference prefix otherwise. Only ``(pin input`` is matched, so ``power_in``
    pins (and the PWR_FLAG machinery that drives power nets) are never touched.
    """
    cls = _ref_alpha_prefix(ref_prefix)
    if cls is None:
        m = _REFERENCE_PROP_RE.search(symbol_text)
        cls = _ref_alpha_prefix(m.group(1)) if m else None
    # Compact imported diode bodies have no room for the two opposing
    # internal names. Keep numbers and polarity artwork; hide only A/C or A/K.
    if cls == "D" and "(pin_names" not in symbol_text:
        names = sorted(re.findall(r'\(name\s+"([^"]*)"', symbol_text))
        if names in (["A", "C"], ["A", "K"]):
            symbol_text = re.sub(r'^(\(symbol\s+"[^"]+")', r'\1 (pin_names (hide yes))', symbol_text)
    if cls in _PASSIVE_DEVICE_REF_PREFIXES:
        return _PIN_INPUT_RE.sub(r"\1passive", symbol_text)
    return _PIN_INPUT_RE.sub(r"\1bidirectional", symbol_text)


def _normalize_switch_node_pins(symbol_text: str) -> str:
    """Retype a regulator switch/phase node from `power_in` to `power_out`.

    The switch node (PH / SW / LX / PHASE / SWITCH) of a switching regulator
    drives the inductor — it is an *output*. Vendored and easyeda2kicad-imported
    regulator symbols routinely mistype it as ``power_in``; KiCad ERC then flags
    ``power_pin_not_driven`` on the correctly-wired switch net (self-eval #18,
    TPS54331 pin 8). Retyping it ``power_out`` at this single choke point fixes
    both the ``power_in`` type and an exact switch-node pin name, so it can never
    mistype a genuine power input (GND/EP/VIN stay ``power_in``).
    """
    return _SWITCH_NODE_PIN_RE.sub(r"\1power_out\2", symbol_text)


def _normalize_regulator_output_pins(symbol_text: str) -> str:
    """Retype easyeda2kicad's `power_in` regulator outputs to `power_out`.

    The VREG/VOUT pin of a linear regulator, and the VCP charge-pump pin of a
    stepper/motor driver, is an *output* from the regulator. Vendored and
    easyeda2kicad-imported symbols routinely mistype these as ``power_in``;
    KiCad ERC then flags ``power_pin_not_driven`` on the correctly-wired net
    (self-eval #27, A4988 VREG). Retyping it ``power_out`` at this single choke
    point fixes every regulator symbol, not just the one vendored part.
    The match requires both ``power_in`` type and a known regulator-output pin
    name, so it can never mistype a genuine power input (VIN stays ``power_in``).
    """
    _REGULATOR_OUTPUT_PIN_RE = re.compile(
        r"(\(pin\s+)power_in"
        r'(\s+\w+(?:\s*\([^()]*\))*?\s*\(name\s+"(?:VREG|VOUT|VCP|VREG_OUT|LDO_OUT)")',
        re.IGNORECASE,
    )
    return _REGULATOR_OUTPUT_PIN_RE.sub(r"\1power_out\2", symbol_text)


def _normalize_ic_pins(symbol_text: str) -> str:
    """Apply all IC-level pin-type normalizations in order."""
    return _normalize_regulator_output_pins(_normalize_switch_node_pins(symbol_text))


# ---------- public API ----------


def extract_symbol_block(
    library: str,
    symbol_name: str,
    project_root: Path | None = None,
    stock_dir: Path = DEFAULT_KICAD_SYMBOL_DIR,
    ref_prefix: str | None = None,
) -> str:
    """Return the fully-resolved, qualified `(symbol "Library:Name" ...)` text.

    The library prefix is resolved through the parts-library 4-tier
    search (project / home / vendored / extras) before falling back to
    ``stock_dir``. See :mod:`parts_lookup` for tier ordering.

    Args:
        library: KiCad library prefix (e.g. ``Device``, ``ip2368``).
        symbol_name: Symbol within that library (e.g. ``C``, ``IP2368``).
        project_root: Defaults to ``Path.cwd()``. Pass explicitly when
            invoking from a directory other than the KiCraft project.
        stock_dir: KiCad stock-library directory used as tier 5.
        ref_prefix: KiCraft's assigned instance refdes (e.g. ``J2``), used to
            classify the device for pin-type normalization. Authoritative over
            the symbol's intrinsic ``Reference`` (which easyeda fills with
            arbitrary strings). See :func:`_normalize_passive_device_pins`.

    Raises:
        SymbolNotFoundError: library file missing, or symbol not in it.
    """
    try:
        lib_path = resolve_symbol_library_path(
            library, project_root=project_root, stock_dir=stock_dir
        )
    except LibraryNotFoundError as exc:
        raise SymbolNotFoundError(str(exc)) from exc
    lib_text = lib_path.read_text()
    resolved = _resolve_extends_chain(lib_text, symbol_name)
    qualified = _qualify_with_prefix(resolved, symbol_name, library)
    return _normalize_ic_pins(_normalize_passive_device_pins(qualified, ref_prefix))


@lru_cache(maxsize=512)
def _searchable_symbols(lib: Path, mtime_ns: int, size: int) -> tuple[tuple[str, str], ...]:
    """Cache stock identities and their catalogue keywords until the file changes."""
    text = lib.read_text(encoding="utf-8", errors="ignore")
    rows: list[tuple[str, str]] = []
    symbol_id = ""
    terms: list[str] = []
    for match in re.finditer(
        r'\(symbol "([^"]+)"|\(property "(?:ki_keywords|Description)" "((?:[^"\\]|\\.)*)"',
        text,
    ):
        name, metadata = match.groups()
        if name is not None:
            if symbol_id:
                rows.append((symbol_id, " ".join(terms).lower()))
            symbol_id = "" if re.search(r"_\d+_\d+$", name) else f"{lib.stem}:{name}"
            terms = [symbol_id] if symbol_id else []
        elif symbol_id:
            terms.append(metadata)
    if symbol_id:
        rows.append((symbol_id, " ".join(terms).lower()))
    return tuple(rows)


def search_symbols(
    query: str,
    *,
    stock_dir: Path = DEFAULT_KICAD_SYMBOL_DIR,
    limit: int | None = 40,
) -> list[str]:
    """Return stock KiCad ids matching every query term in id/keywords/description.

    Lets a stage discover the correct symbol name by keyword instead of guessing
    it (e.g. ``"conn 02x08"`` -> ``Connector_Generic:Conn_02x08_Odd_Even``). KiCad
    unit / body-style sub-symbols (``<name>_<n>_<m>``) are skipped so only real
    top-level symbols are returned.
    ``limit=None`` retrieves all matches for relevance ranking by the caller.
    Catalogue text is cached per file version, not reparsed for each query.
    """
    term_alts = _symbol_query_terms(query)
    if not term_alts or not stock_dir.is_dir():
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for lib in sorted(stock_dir.glob("*.kicad_sym")):
        try:
            stat = lib.stat()
            rows = _searchable_symbols(lib, stat.st_mtime_ns, stat.st_size)
        except OSError:
            continue
        for sym_id, key in rows:
            if sym_id in seen or not all(any(alt in key for alt in alts) for alts in term_alts):
                continue
            seen.add(sym_id)
            matches.append(sym_id)
            if limit is not None and len(matches) >= limit:
                return matches
    return matches


# Connector-prose tokens that never appear in stock symbol NAMES (the symbol
# is Conn_01x03; "pin header 1x03 male" matched nothing and the model then
# guessed a nonexistent Library:Name -- 2026-07-19 review §5.6). Dropped from
# the query; when any is dropped, "conn" joins the terms so the search still
# lands in the connector families.
_SYMBOL_CONNECTOR_PROSE = frozenset(
    {
        "pin",
        "pins",
        "header",
        "male",
        "female",
        "socket",
        "plug",
        "vertical",
        "horizontal",
        "right",
        "angle",
        "smd",
        "tht",
        "through",
        "hole",
    }
)
_COUNT_RE = re.compile(r"^(\d+)x(\d+)$")


def _symbol_query_terms(query: str) -> list[tuple[str, ...]]:
    """Normalize a natural-language query into per-term alternative tuples.

    Each returned tuple is a set of acceptable substrings for one term (a
    symbol id matches when EVERY tuple has at least one hit). "1x03"-style
    counts also accept their zero-padded spelling ("01x03"), matching KiCad's
    naming. Falls back to the raw terms when normalization empties the list.
    """
    raw = [t.lower() for t in (query or "").split() if t.strip()]
    if not raw:
        return []
    kept: list[tuple[str, ...]] = []
    dropped_prose = False
    for t in raw:
        if t in _SYMBOL_CONNECTOR_PROSE:
            dropped_prose = True
            continue
        m = _COUNT_RE.match(t)
        if m:
            padded = f"{int(m.group(1)):02d}x{int(m.group(2)):02d}"
            kept.append((t, padded))
        else:
            kept.append((t,))
    if dropped_prose and not any("conn" in alts[0] for alts in kept):
        kept.append(("conn",))
    return kept or [(t,) for t in raw]


def build_lib_symbols_block(
    pairs: list[tuple[str, str]],
    project_root: Path | None = None,
    stock_dir: Path = DEFAULT_KICAD_SYMBOL_DIR,
    indent: str = "\t",
    ref_prefixes: dict[tuple[str, str], str] | None = None,
) -> str:
    """Build a complete `(lib_symbols ...)` block from a list of (library, name) pairs.

    Pairs are deduplicated; missing symbols raise SymbolNotFoundError before any
    output is produced (no partial blocks). ``ref_prefixes`` optionally maps a
    ``(library, name)`` pair to the assigned instance refdes (e.g. ``J2``) so
    pin-type normalization can classify the device authoritatively rather than
    trust easyeda's intrinsic ``Reference`` (see :func:`extract_symbol_block`).
    """
    unique: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        unique.append(pair)

    if not unique:
        return f"{indent}(lib_symbols)"

    ref_prefixes = ref_prefixes or {}
    blocks = [
        extract_symbol_block(
            lib,
            name,
            project_root=project_root,
            stock_dir=stock_dir,
            ref_prefix=ref_prefixes.get((lib, name)),
        )
        for lib, name in unique
    ]
    body = "\n".join(f"{indent}\t{b}" for b in blocks)
    return f"{indent}(lib_symbols\n{body}\n{indent})"
