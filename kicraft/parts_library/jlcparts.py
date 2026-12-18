"""Offline JLCPCB/LCSC parts catalog (the yaqwsx/jlcparts nightly dump).

jlcpcb.com's anonymous parts API is WAF-blocked from server IPs, so KiCraft
reads the same data from the jlcparts project's published SQLite dump instead:
7M+ LCSC parts with MPN, package, manufacturer, Basic/Extended tier, live
stock, and full quantity-ladder pricing — all answered offline.

``kicraft jlcparts-update`` downloads the dump (a split zip on the project's
GitHub Pages, ~650 MB compressed -> ~5.5 GB sqlite) and atomically swaps it
into place; readers open the DB per call, so a swap never breaks a running
server. When the DB is absent every reader degrades to "no data" and callers
fall through to their network paths.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import struct
import urllib.request
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from .inventory import observation_time

DATA_URL = "https://yaqwsx.github.io/jlcparts/data/"

_CANDIDATE_COLS = ("lcsc, mfr, package, manufacturer, library_type, stock, "
                   "price, description, joints")


# --------------------------------------------------------------------- reads

def db_path() -> Path:
    env = os.environ.get("KICRAFT_JLCPARTS_DB")
    return Path(env) if env else Path.home() / ".kicraft" / "jlcparts" / "cache.sqlite3"


@dataclass(frozen=True)
class AssemblySnapshot:
    connection: sqlite3.Connection | None
    size: int | None
    mtime_ns: int | None
    age_days: float | None

    def provenance(self) -> dict:
        return {"size": self.size, "mtime_ns": self.mtime_ns, "age_days": self.age_days}


_SNAPSHOT: ContextVar[AssemblySnapshot | None] = ContextVar("assembly_snapshot", default=None)


@contextmanager
def read_snapshot(*, as_of: float):
    """Keep a sourcing pass on one read-only dump, even across an atomic refresh."""
    active = _SNAPSHOT.get()
    if active is not None:
        yield active
        return
    path = db_path()
    try:
        stat = path.stat()
    except FileNotFoundError:
        stat = None
    connection = None
    if stat is not None and stat.st_size:
        connection = _open(path)
        try:
            actual = path.stat()
            if (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size) != (
                actual.st_dev, actual.st_ino, actual.st_mtime_ns, actual.st_size
            ):
                raise sqlite3.OperationalError("assembly catalog changed while opening its snapshot")
            connection.execute("BEGIN")
        except (OSError, sqlite3.Error):
            connection.close()
            raise
    snapshot = AssemblySnapshot(
        connection,
        stat.st_size if connection is not None else None,
        stat.st_mtime_ns if connection is not None else None,
        (as_of - stat.st_mtime) / 86400.0 if connection is not None else None,
    )
    token = _SNAPSHOT.set(snapshot)
    try:
        yield snapshot
    finally:
        _SNAPSHOT.reset(token)
        if connection is not None:
            connection.close()


def available() -> bool:
    snapshot = _SNAPSHOT.get()
    if snapshot is not None:
        return snapshot.connection is not None
    try:
        return db_path().stat().st_size > 0
    except OSError:
        return False


def dump_age_days() -> float | None:
    """Age of the offline dump in days (None when absent). Stock/listings in a
    weeks-old snapshot are routinely stale — KC-V8YWN8's cheapest 1k pick was
    delisted on live LCSC three weeks after the dump was built — so verifiers
    should show this next to any 'REAL/in stock' verdict, and hosts should
    re-run ``kicraft jlcparts-update`` on a schedule (daily: the §9.26 gate
    hard-blocks on this dump's JLC stock, and upstream publishes nightly)."""
    snapshot = _SNAPSHOT.get()
    if snapshot is not None:
        return snapshot.age_days
    try:
        return (observation_time() - db_path().stat().st_mtime) / 86400.0
    except OSError:
        return None


# Imperial chip size in a footprint leaf, e.g. the 0603 in "R_0603_1608Metric".
_FP_CHIP_SIZE_RE = re.compile(r"_(\d{3,4})(?:_|$)")
# KiCad pin-header footprint leaf, e.g. "PinHeader_1x02_P2.54mm_Vertical".
_FP_PIN_HEADER_RE = re.compile(r"PinHeader_(\d+)x(\d+)_P([\d.]+)mm", re.IGNORECASE)
# Board features that LOOK like BOM parts but are bare copper/holes — nothing
# to order, so sourcing checks must skip them rather than flag them.
_UNSOURCEABLE_FP_RE = re.compile(
    r"^(TestPoint|MountingHole|NetTie|Jumper|Fiducial|Symbol|Logo)",
    re.IGNORECASE,
)
# Qualifier tokens the ANDed description search chokes on: a real 0.1uF 0603
# is findable, but "0.1uF 25V X7R 0603" demands every token including the
# voltage/dielectric appear verbatim, which most catalog rows fail.
_KW_QUALIFIER_RE = re.compile(
    r"^(\d+(\.\d+)?V|X[57]R|C0G|NP0|Y5V|±?\d+(\.\d+)?%)$", re.IGNORECASE
)

# The stock TL3342 KiCad land pattern has one reviewed orderable mate.  RESET
# and BOOT are functional labels, not catalog search terms; use the physical
# pattern's manufacturer order code when a legacy/generic BOM omitted it.
_REVIEWED_FOOTPRINT_KEYWORDS = {
    "sw_spst_tl3342": "TL3342F260QG",
}



def is_unsourceable_hardware(footprint: str) -> bool:
    """True for reviewed bare-board features with no orderable part."""
    fp = footprint or ""
    if fp == "capacitive-touch-pad:TouchPad_12mm_Front_NoUnderlay":
        return True
    if fp == "prototyping-area:PrototypingPad_1.5mm_Drill0.8mm":
        return True
    lib, _, leaf = fp.partition(":")
    return bool(_UNSOURCEABLE_FP_RE.match(leaf or lib)
                or _UNSOURCEABLE_FP_RE.match(lib))


def bom_keyword(value: str, footprint: str) -> str | None:
    """The catalog search term for a generic (no-MPN, no-C#) BOM part.

    Generic passives search as ``<value> <size>`` ("1k 0603"). Known
    footprint families normalize to catalog terms or, where a reviewed land
    pattern has one exact orderable mate, its MPN. KiCad-ism values like
    "PinHeader_1x02" match NOTHING in the catalog — J2-class parts previously
    fell through pricing silently, ending up with no part number, no cost and
    no vendor link anywhere. µ/Ω spellings become the dump's ASCII (u / bare
    suffix), and mojibake from the pre-`d8fc7b3` SSE decode bug ("1ÂµF") is
    repaired.
    Returns None when the part has nothing searchable; callers should treat
    that as unsourceable rather than skipping it quietly.
    """
    fp_leaf = (footprint or "").split(":", 1)[-1]
    if keyword := _REVIEWED_FOOTPRINT_KEYWORDS.get(fp_leaf.casefold()):
        return keyword
    m = _FP_PIN_HEADER_RE.search(fp_leaf)
    if m:
        rows, cols, pitch = int(m.group(1)), int(m.group(2)), m.group(3)
        return f"pin header {pitch}mm {rows}x{cols}P"
    val = (value or "").strip()
    val = val.replace("Â", "").replace("µ", "u").replace("Ω", "")
    if val in ("0", "0R", "0 ohm"):
        val = "0R"  # zero-ohm links list as 0R00-style models
    size = _FP_CHIP_SIZE_RE.search(fp_leaf)
    terms = " ".join(t for t in (val, size.group(1) if size else "") if t)
    return terms or None


def _compact_passive_units(text: str) -> str:
    text = text.replace("µ", "u").replace("μ", "u")
    return re.sub(r"(?<=\d)\s+(?=(?:[pnum]?[fh]|[km]?Ω)\b)", "", text, flags=re.IGNORECASE)


def passive_keyword(value: str, footprint: str) -> str | None:
    """Search only for the passive's nominal value and footprint size."""
    value = _compact_passive_units(value).lstrip(" \t(,;")
    if re.match(r"0\s+ohms?\b", value, re.IGNORECASE):
        return bom_keyword("0R", footprint)
    token = re.split(r"[\s(),;]+", value, maxsplit=1)[0]
    return bom_keyword(token, footprint) if token else None


def relax_keyword(kw: str) -> str | None:
    """Drop qualifier tokens (voltage, dielectric, tolerance) from a keyword
    that matched nothing, e.g. "0.1uF 25V X7R 0603" -> "0.1uF 0603". Returns
    None when nothing would change (no retry worth making)."""
    kept = [t for t in kw.split() if not _KW_QUALIFIER_RE.match(t)]
    relaxed = " ".join(kept)
    return relaxed if kept and relaxed != kw else None


# LCSC's array naming convention embeds the element count in the package:
# "0603x4" = four resistors in one chip, 8 joints.
_ARRAY_PKG_RE = re.compile(r"\d{3,4}x\d+")


def is_multi_element_array(cand: dict) -> bool:
    """True when a candidate/lookup row is a multi-element passive array
    (resistor network, capacitor array). An array can never land on a single
    2-pad passive footprint — more pins than pads. Three signals, any one
    triggers: ``joints > 2``, an array-convention package ("0603x4"), or an
    "array" description. Shared by the §9.26 candidate walks (skip these for
    single-passive parts) and the §9.28 commit gate (reject one that slipped
    through an explicit pin) so both use one definition. KC-8XZS9Q died on
    the walk auto-pinning Basic array C29718 for a generic "10k 0603"."""
    joints = cand.get("joints") or 0
    pkg = cand.get("package") or ""
    desc = (cand.get("description") or "").lower()
    return joints > 2 or bool(_ARRAY_PKG_RE.search(pkg)) or "array" in desc


def chip_value_matches(value_token: str, cand: dict, *, require_evidence: bool = False) -> bool:
    """False when the candidate's text shows the chip-passive *value token*
    ONLY inside another number. ``search()`` ANDs substring LIKEs, so a
    "10k 0603" query also returns 510kΩ rows (the "10k" inside "510kΩ") —
    picking one would silently ship a wrong-value resistor. Rejects on
    evidence of a wrong value: the token occurs somewhere, but never with a
    clean numeric boundary (not preceded by a digit/dot, not followed by a
    digit). A row whose visible fields don't carry the token at all is kept
    — the candidate dict truncates descriptions, so absence isn't proof.
    For a verified alternate, require the catalog description to prove the
    value rather than inferring it from a truncated field or ordering code.
    """
    tok = (value_token or "").strip()
    if not tok:
        return not require_evidence
    if tok.casefold() in ("0r", "0", "0ohm", "0ω"):
        # MPNs embed "0R" in both jumper and nonzero resistance codes.
        # Only a standalone zero with an explicit ohm unit in the catalog
        # description establishes the value; stock is not a current rating.
        desc = str(cand.get("description") or "")
        return bool(re.search(
            r"(?<![\d.])0(?:\.0+)?\s*(?:Ω|ohms?\b|R(?![a-z\d]))",
            desc, re.IGNORECASE,
        ))
    # A manufacturer's ordering code is not the physical resistance. For
    # example, 22R occurs inside RC0603FR-0722RL but its description correctly
    # says 22Ω. Prefer an explicit unit-bearing catalog value over that substring.
    requested = re.fullmatch(r"(\d+(?:\.\d+)?)([rRkKmM]?)(?:Ω|ohms?)?", tok)
    if requested:
        scale = {"": 1.0, "r": 1.0, "R": 1.0, "k": 1e3, "K": 1e3,
                 "m": 1e-3, "M": 1e6}
        wanted = float(requested[1]) * scale[requested[2]]
        values = re.findall(
            r"(?<![\w.])(\d+(?:\.\d+)?)([kKmM]?)\s*(?:Ω|ohms?\b|R\b)",
            str(cand.get("description") or ""), re.IGNORECASE,
        )
        if values:
            return any(float(value) * scale[prefix] == wanted for value, prefix in values)
    if require_evidence:
        description = _compact_passive_units(str(cand.get("description") or ""))
        return bool(re.search(
            r"(?<![\w.])" + re.escape(tok) + r"(?![\w.])", description, re.IGNORECASE,
        ))
    hay = " ".join(str(cand.get(k) or "")
                   for k in ("model", "brand", "description", "package"))
    if tok.lower() not in hay.lower():
        return True  # can't judge from the visible fields — keep
    pat = re.compile(r"(?<![0-9.])" + re.escape(tok) + r"(?![0-9])",
                     re.IGNORECASE)
    return bool(pat.search(hay))


def _open(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _connect() -> sqlite3.Connection:
    snapshot = _SNAPSHOT.get()
    if snapshot is not None:
        assert snapshot.connection is not None
        return snapshot.connection
    return _open(db_path())


def _close(con: sqlite3.Connection) -> None:
    if _SNAPSHOT.get() is None:
        con.close()


def parse_ladder(price: str) -> list[dict]:
    """'1-9:4.817,10-29:4.27,1000-:3.16' -> [{'qty_from','qty_to','price'}, ...]
    (qty_to None = no upper bound). Malformed segments are skipped."""
    out = []
    for seg in (price or "").split(","):
        rng, _, val = seg.partition(":")
        lo, _, hi = rng.partition("-")
        try:
            out.append({"qty_from": int(lo), "qty_to": int(hi) if hi else None,
                        "price": float(val)})
        except ValueError:
            continue
    return out


def price_at(ladder: list[dict], qty: int) -> float | None:
    for step in ladder:
        if step["qty_from"] <= qty and (step["qty_to"] is None or qty <= step["qty_to"]):
            return step["price"]
    return None


def _candidate(row: sqlite3.Row) -> dict:
    ladder = parse_ladder(row["price"])
    desc = re.sub(r"\s+", " ", row["description"] or "").strip()
    return {
        "lcsc": f"C{row['lcsc']}",
        "model": row["mfr"] or None,
        "brand": row["manufacturer"] or None,
        "package": (row["package"] or None) if row["package"] != "-" else None,
        "stock": row["stock"],
        "joints": row["joints"],
        "type": "Basic" if row["library_type"] == "base" else "Extended",
        "price": price_at(ladder, 1),
        "description": desc[:200] or None,
    }


def _model_rows(con, query, limit):
    return con.execute(
        f"SELECT {_CANDIDATE_COLS} FROM jlc_components WHERE mfr = ? COLLATE NOCASE "
        "ORDER BY stock DESC, library_type ASC, lcsc ASC LIMIT ?", (query, limit),
    ).fetchall()


def exact_models(query: str, limit: int = 10) -> list[dict]:
    """Indexed order-code lookup. Zero stock is evidence, not a request to widen."""
    con = _connect()
    try:
        return [_candidate(row) for row in _model_rows(con, query, limit)]
    finally:
        _close(con)


def search(query: str, limit: int = 10, *, strict: bool = False) -> list[dict]:
    """Search the offline catalog, ordered in-stock-first.

    Strict searches require every original query word in the full catalog
    fields and never widen an MPN prefix. Use them when a returned query
    match is evidence for a part's identity or function.
    """
    q = (query or "").strip()
    if not q or not available():
        return []
    order = "ORDER BY stock DESC, library_type ASC, lcsc ASC LIMIT ?"
    sel = f"SELECT {_CANDIDATE_COLS} FROM jlc_components"
    if strict:
        terms = q.split()
        hay = (
            "(COALESCE(mfr, '') || ' ' || COALESCE(description, '') || ' ' "
            "|| COALESCE(manufacturer, '') || ' ' || COALESCE(package, ''))"
        )
        cond = " AND ".join(f"instr(lower({hay}), lower(?)) > 0" for _ in terms)
        con = _connect()
        try:
            rows = con.execute(f"{sel} WHERE {cond} {order}", [*terms, limit]).fetchall()
        finally:
            _close(con)
        return [_candidate(r) for r in rows]
    con = _connect()
    try:
        rows = _model_rows(con, q, limit)
        def _widen(seen: set, *, full_term_missed: bool = False) -> list:
            # A bare family name (e.g. "VL53L1X") often isn't a substring of
            # the orderable MPN (VL53L1CXV0FY/1): widen with progressively
            # shortened prefixes until in-stock rows appear; bounded to keep
            # worst-case scans cheap.
            start = len(q) - int(full_term_missed)
            for probe in (q[:n] for n in range(start, len(q) - 4, -1)):
                if len(probe) < 4:
                    break
                extra = con.execute(f"{sel} WHERE mfr LIKE ? {order}",
                                    (f"%{probe}%", limit)).fetchall()
                in_stock = [r for r in extra
                            if r["stock"] > 0 and r["lcsc"] not in seen]
                if in_stock:
                    return in_stock
            return []

        if rows and all(r["stock"] == 0 for r in rows):
            # An entirely out-of-stock exact hit is usually a placeholder row
            # for a family name; surface the orderable parts alongside it.
            rows = list(rows) + _widen({r["lcsc"] for r in rows})
            rows.sort(key=lambda r: -r["stock"])
        if not rows:
            rows = con.execute(f"{sel} WHERE mfr LIKE ? {order}",
                               (f"%{q}%", limit)).fetchall()
        if not rows:
            terms = [t for t in re.split(r"\s+", q) if len(t) >= 2]
            # A one-word query is a legitimate catalog question ("inductor", "varistor"): the
            # description carries the category even when no MPN does. Without this the class
            # searches ran to their MPN paths and returned nothing, so a part the catalog holds
            # thousands of looked unavailable (live 2026-09-25, part research for a demanded class).
            if terms and (len(terms) > 1 or len(terms[0]) >= 3):
                hay = "(mfr || ' ' || description || ' ' || manufacturer || ' ' || package)"
                cond = " AND ".join([f"{hay} LIKE ?"] * len(terms))
                rows = con.execute(f"{sel} WHERE {cond} {order}",
                                   [f"%{t}%" for t in terms] + [limit]).fetchall()
        if not rows and " " not in q and len(q) >= 5:
            # MPN-ish single token with no hit anywhere (a pruned catalog has
            # no placeholder rows to trigger the zero-stock path above).
            rows = _widen(set(), full_term_missed=True)
    finally:
        _close(con)
    return [_candidate(r) for r in rows]


def lookup(lcsc_id: str | int) -> dict | None:
    """One part by LCSC id ('C190004' or 190004), with its full price ladder."""
    if not available():
        return None
    try:
        num = int(str(lcsc_id).strip().upper().lstrip("C"))
    except ValueError:
        return None
    con = _connect()
    try:
        row = con.execute(
            f"SELECT {_CANDIDATE_COLS} FROM jlc_components WHERE lcsc = ?",
            (num,)).fetchone()
    finally:
        _close(con)
    if row is None:
        return None
    cand = _candidate(row)
    cand["ladder"] = parse_ladder(row["price"])
    return cand


def parameters(lcsc_id: str | int) -> dict | None:
    """One part's own parametric table, exactly as its catalog row publishes it.

    The dump carries LCSC's parametric fields per part (``attributes``, a JSON object keyed by
    the parameter's own name -- ``"Voltage - DC Reverse(Vr)"``: ``"40V"``). Nothing else in the
    pipeline reads them: sourcing needs stock and price, and the ratings a reviewed record may
    claim were, until now, read by hand from a datasheet. A part the pipeline researches for
    itself has no hand reading, so the catalog's own numbers are where its ratings can honestly
    come from -- quoted, never invented.

    Returns ``{"attributes": {...}, "datasheet": <url|None>}``. ``None`` when the part is absent,
    the id is not an LCSC id, or the installed dump predates the parameter columns (an older
    dump simply has no ratings to read, which the caller records as unverified)."""
    if not available():
        return None
    try:
        num = int(str(lcsc_id).strip().upper().lstrip("C"))
    except (ValueError, TypeError):
        return None
    con = _connect()
    try:
        row = con.execute(
            "SELECT attributes, datasheet FROM jlc_components WHERE lcsc = ?", (num,)
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    finally:
        _close(con)
    if row is None:
        return None
    try:
        attributes = json.loads(row["attributes"] or "{}")
    except (TypeError, ValueError):
        attributes = {}
    if not isinstance(attributes, dict):
        attributes = {}
    return {
        "attributes": {str(key): value for key, value in attributes.items()},
        "datasheet": row["datasheet"] or None,
    }


def lcsc_exists(lcsc: str) -> bool:
    """True if `lcsc` (e.g. 'C2837587' or '2837587') is in the offline catalog.

    Returns False when the catalog is absent, the id is non-numeric, or the
    part simply doesn't exist. Fast — one index-lookup SELECT."""
    if not available():
        return False
    try:
        num = int(str(lcsc).strip().upper().lstrip("C"))
    except (ValueError, TypeError):
        return False
    con = _connect()
    try:
        row = con.execute(
            "SELECT 1 FROM jlc_components WHERE lcsc=? LIMIT 1",             (num,)).fetchone()
    finally:
        _close(con)
    return row is not None


# ----------------------------------------------- split-zip (zip -s) extraction
# The dump ships as cache.z01..cache.zNN + cache.zip (the last volume, holding
# the central directory). Python's zipfile refuses multi-disk archives and the
# host has no zip/unzip/7z, so this is a minimal stdlib extractor: resolve each
# entry's absolute offset from the per-disk offsets + cumulative volume sizes,
# then stream-inflate. Handles the ZIP64 fields the >4 GiB sqlite needs.

class _SpanReader:
    """Seek/read across the concatenation of the volume files."""

    def __init__(self, paths: list[Path]):
        self._paths = paths
        self.sizes = [p.stat().st_size for p in paths]
        self._starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.total = sum(self.sizes)
        self._pos = 0

    def seek(self, pos: int) -> None:
        self._pos = pos

    def read(self, n: int) -> bytes:
        out = b""
        while n > 0 and self._pos < self.total:
            i = max(j for j, s in enumerate(self._starts) if s <= self._pos)
            local = self._pos - self._starts[i]
            with open(self._paths[i], "rb") as fh:
                fh.seek(local)
                chunk = fh.read(min(n, self.sizes[i] - local))
            if not chunk:
                break
            out += chunk
            self._pos += len(chunk)
            n -= len(chunk)
        return out


def _zip64_fields(extra: bytes, wanted: list[str], entry: dict) -> None:
    """Fill sentinel-valued `wanted` fields of `entry` from a ZIP64 extra block."""
    p = 0
    while p + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[p:p + 4])
        body = extra[p + 4:p + 4 + size]
        if tag == 0x0001:
            q = 0
            for field in wanted:
                width = 4 if field == "disk_start" else 8
                if q + width > len(body):
                    break
                entry[field] = int.from_bytes(body[q:q + width], "little")
                q += width
        p += 4 + size


def _central_directory(reader: _SpanReader) -> list[dict]:
    tail_len = min(reader.total, 66_000)
    reader.seek(reader.total - tail_len)
    tail = reader.read(tail_len)
    e = tail.rfind(b"PK\x05\x06")
    if e < 0:
        raise ValueError("no end-of-central-directory record (not a zip?)")
    _, cd_disk, _, n_total, _, cd_off = struct.unpack("<HHHHII", tail[e + 4:e + 20])
    starts = [sum(reader.sizes[:i]) for i in range(len(reader.sizes))]
    if 0xFFFF in (cd_disk, n_total) or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, e)
        if loc < 0:
            raise ValueError("ZIP64 sentinel without a ZIP64 locator")
        e64_disk, e64_off = struct.unpack("<IQ", tail[loc + 4:loc + 16])
        reader.seek(starts[e64_disk] + e64_off)
        e64 = reader.read(56)
        if e64[:4] != b"PK\x06\x06":
            raise ValueError("bad ZIP64 end-of-central-directory record")
        cd_disk = struct.unpack("<I", e64[20:24])[0]
        n_total = struct.unpack("<Q", e64[32:40])[0]
        cd_off = struct.unpack("<Q", e64[48:56])[0]

    reader.seek(starts[cd_disk] + cd_off)
    # The CD is tiny (one entry per member file); reading 1 MB is plenty.
    cd = reader.read(1 << 20)
    entries, p = [], 0
    for _ in range(n_total):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise ValueError("corrupt central directory")
        (_, _, _, method, _, _, _, csize, usize, nlen, elen, clen,
         disk_start, _, _, local_off) = struct.unpack("<HHHHHHIIIHHHHHII",
                                                      cd[p + 4:p + 46])
        entry = {"name": cd[p + 46:p + 46 + nlen].decode("utf-8"),
                 "method": method, "csize": csize, "usize": usize,
                 "disk_start": disk_start, "local_off": local_off}
        sentinel = {"usize": 0xFFFFFFFF, "csize": 0xFFFFFFFF,
                    "local_off": 0xFFFFFFFF, "disk_start": 0xFFFF}
        wanted = [f for f, s in sentinel.items() if entry[f] == s]
        if wanted:
            _zip64_fields(cd[p + 46 + nlen:p + 46 + nlen + elen], wanted, entry)
        entry["abs_off"] = starts[entry["disk_start"]] + entry["local_off"]
        entries.append(entry)
        p += 46 + nlen + elen + clen
    return entries


def extract_split_zip(volumes: list[Path], dest_dir: Path) -> list[Path]:
    """Extract every member of a (possibly split) zip into dest_dir.
    `volumes` must be in order (.z01, .z02, ..., .zip last)."""
    reader = _SpanReader(volumes)
    out_paths = []
    for entry in _central_directory(reader):
        reader.seek(entry["abs_off"])
        lh = reader.read(30)
        if lh[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header for {entry['name']}")
        nlen, elen = struct.unpack("<HH", lh[26:30])
        reader.seek(entry["abs_off"] + 30 + nlen + elen)
        out = dest_dir / Path(entry["name"]).name   # flat: no path traversal
        inflater = zlib.decompressobj(-15) if entry["method"] == 8 else None
        if inflater is None and entry["method"] != 0:
            raise ValueError(f"unsupported compression method {entry['method']}")
        remaining = entry["csize"]
        with open(out, "wb") as fh:
            while remaining > 0:
                chunk = reader.read(min(1 << 22, remaining))
                if not chunk:
                    raise ValueError(f"truncated archive at {entry['name']}")
                remaining -= len(chunk)
                fh.write(inflater.decompress(chunk) if inflater else chunk)
            if inflater:
                fh.write(inflater.flush())
        out_paths.append(out)
    return out_paths


# ------------------------------------------------------------------- updater

def _download(url: str, dest: Path) -> bool:
    """Fetch url -> dest. False (not an error) when the resource is absent
    (HTTP 404, or a missing file for file:// test URLs), which is how the
    volume probe finds the end of the .zNN series."""
    req = urllib.request.Request(url, headers={"User-Agent": "kicraft"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), FileNotFoundError):
            return False
        raise


def prune(db_file: Path, min_stock: int, progress=lambda msg: None) -> int:
    """Drop rows below *min_stock* and reclaim the space (VACUUM).

    The full dump is ~70% out-of-stock rows KiCraft can neither pick (the
    in-stock-first ranking skips them) nor order; pruning cuts the on-disk
    catalog to a fraction. Returns the number of rows removed.

    JLC **Basic**-tier rows are kept regardless of stock (a few hundred rows):
    deleting one turns a transient stock-out into a week-long hole in the
    catalog — C25804, THE canonical 10k 0603, vanished from a June dump this
    way, leaving a resistor array as the only Basic "10k 0603" match and
    killing KC-8XZS9Q. A kept dry row still can't be *picked* (the walks
    filter on stock), but it stays visible to lookup()/§9.28 and explicit
    pins bounce with an honest stock count instead of "not in the catalog".
    """
    con = sqlite3.connect(db_file)
    try:
        cur = con.execute(
            "DELETE FROM jlc_components WHERE stock < ? "
            "AND library_type <> 'base'", (min_stock,))
        removed = cur.rowcount
        # The dump also ships a 4M-row lcsc_components side table KiCraft
        # never reads; drop it wholesale before VACUUM reclaims its pages.
        con.execute("DROP TABLE IF EXISTS lcsc_components")
        con.commit()
        progress(f"pruned {removed:,} rows below stock {min_stock}; compacting...")
        con.execute("VACUUM")
    finally:
        con.close()
    return removed


def _installed_rows(dest: Path) -> int | None:
    """Row count of the catalog currently installed at *dest*, or None."""
    if not dest.is_file() or dest.stat().st_size == 0:
        return None
    try:
        con = sqlite3.connect(f"file:{dest}?mode=ro", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM jlc_components").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return None


def update(dest: Path | None = None, base_url: str = DATA_URL,
           min_stock: int = 5, progress=lambda msg: None) -> dict:
    """Download the jlcparts dump, extract, prune, index, atomically install.

    *min_stock*: rows with less stock are pruned (0 keeps everything).
    Returns {"db", "rows", "pruned", "bytes"}. Raises on any failure,
    leaving the previous catalog (if any) untouched.
    """
    dest = dest or db_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    installed_before = _installed_rows(dest)
    tmp = dest.parent / "update.tmp"
    tmp.mkdir(exist_ok=True)
    try:
        volumes = []
        for n in range(1, 100):
            name = f"cache.z{n:02d}"
            path = tmp / name
            if not _download(base_url + name, path):
                path.unlink(missing_ok=True)
                break
            volumes.append(path)
            progress(f"downloaded {name} ({path.stat().st_size / 1e6:.0f} MB)")
        last = tmp / "cache.zip"
        if not _download(base_url + "cache.zip", last):
            raise RuntimeError(f"{base_url}cache.zip not found")
        volumes.append(last)
        progress(f"downloaded cache.zip ({last.stat().st_size / 1e6:.0f} MB)")

        progress("extracting...")
        extracted = extract_split_zip(volumes, tmp)
        db_file = next((p for p in extracted if p.suffix == ".sqlite3"), None)
        if db_file is None:
            raise RuntimeError(f"no .sqlite3 member in the archive: {extracted}")

        con = sqlite3.connect(db_file)
        try:
            raw_rows = con.execute("SELECT COUNT(*) FROM jlc_components").fetchone()[0]
        finally:
            con.close()
        # Sanity-check the RAW dump (a heavily pruned but valid catalog must
        # not trip this) before mutating anything.
        if raw_rows < 100_000:
            raise RuntimeError(f"catalog looks wrong: only {raw_rows} components")

        if base_url == DATA_URL:
            from .assembly_refresh import build_snapshot

            # Project into a fresh file rather than DELETE/VACUUM the multi-GB
            # dump. Keep the complete catalog for an installed full snapshot.
            snapshot = tmp / "assembly.sqlite3"
            retained = build_snapshot(db_file, snapshot, min_stock=min_stock, progress=progress)
            db_file = snapshot
            removed = raw_rows - retained
        else:
            removed = prune(db_file, min_stock, progress) if min_stock > 0 else 0

        con = sqlite3.connect(db_file)
        try:
            rows = con.execute("SELECT COUNT(*) FROM jlc_components").fetchone()[0]
            progress(f"indexing {rows:,} components...")
            con.execute("CREATE INDEX IF NOT EXISTS idx_jlc_mfr "
                        "ON jlc_components(mfr COLLATE NOCASE)")
            con.commit()
        finally:
            con.close()

        size = db_file.stat().st_size
        # Upstream's dump is a split zip; when the volume parts are absent the last one alone
        # still extracts into a valid-looking sqlite file holding a fraction of the catalog
        # (every curated part then reads as "not in the offline catalog", and the §9.26 sourcing
        # gate refuses broad classes). Never replace a working catalog with a small remnant of
        # one: the previous catalog stays installed and the operator is told how to accept it.
        if (
            installed_before is not None
            and rows < installed_before // 2
            and os.environ.get("KICRAFT_JLCPARTS_ALLOW_SHRINK", "") != "1"
        ):
            raise RuntimeError(
                f"refusing to install a catalog with {rows:,} components over the installed "
                f"{installed_before:,}: the dump looks truncated (upstream's split volumes are "
                "missing, so only its last part was downloaded). The installed catalog is "
                "untouched; re-run with KICRAFT_JLCPARTS_ALLOW_SHRINK=1 to accept a smaller "
                "catalog on purpose."
            )
        os.replace(db_file, dest)
        progress(f"installed {dest} ({size / 1e9:.2f} GB, {rows:,} parts)")
        return {"db": str(dest), "rows": rows, "pruned": removed, "bytes": size}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
