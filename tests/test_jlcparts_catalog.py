"""Offline JLC catalog (jlcparts dump): reads, split-zip extraction, updater.

Everything runs against tiny fixture databases/archives in tmp_path — no
network, no real 5 GB catalog. The updater is exercised end-to-end over
file:// URLs.
"""
from __future__ import annotations

import io
import sqlite3
import zipfile
from pathlib import Path

import pytest

from kicraft.parts_library import jlcparts

_SCHEMA = """CREATE TABLE jlc_components (
    lcsc INTEGER PRIMARY KEY NOT NULL, mfr TEXT NOT NULL, package TEXT NOT NULL,
    manufacturer TEXT NOT NULL, library_type TEXT NOT NULL, stock INTEGER NOT NULL,
    price TEXT NOT NULL, description TEXT NOT NULL, joints INTEGER,
    attributes TEXT NOT NULL DEFAULT '{}', datasheet TEXT NOT NULL DEFAULT '')"""

_ROWS = [
    # lcsc, mfr, package, manufacturer, type, stock, price, description
    (190004, "VL53L1CXV0FY/1", "LGA-12(2.5x4.9)", "STMicroelectronics", "expand",
     5640, "1-9:4.817,10-29:4.2745,100-499:3.3492,1000-:3.1586",
     "4m I2C  LGA-12(2.5x4.9) Position Sensors ROHS"),
    (2924337, "VL53L1X", "LGA-12", "", "expand",
     0, "1-999:0.0007,1000-:0.0003", "LGA-12 New Arrivals ROHS"),
    (25744, "RC0805FR-07100KL", "0805", "YAGEO", "base",
     400000, "1-:0.0041", "100kOhm +-1% 0805 Chip Resistor ROHS"),
    (1525, "CL21B104KBCNNNC", "-", "Samsung", "base",
     900000, "1-:0.0046", "50V 100nF X7R +-10% 0805 MLCC ROHS"),
]

_PARAMETERS = {
    190004: '{"Voltage - Supply": "2.6V~3.5V", "Operating Temperature": "-40℃~+85℃"}',
    1525: '{"Capacitance": "100nF", "Voltage Rating": "50V"}',
}


@pytest.fixture
def catalog(tmp_path, monkeypatch) -> Path:
    db = tmp_path / "cache.sqlite3"
    con = sqlite3.connect(db)
    con.execute(_SCHEMA)
    con.execute("CREATE INDEX idx_jlc_mfr ON jlc_components(mfr COLLATE NOCASE)")
    con.executemany("INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)", _ROWS)
    con.executemany(
        "UPDATE jlc_components SET attributes=?, datasheet=? WHERE lcsc=?",
        [(attrs, f"https://example.invalid/C{lcsc}.pdf", lcsc)
         for lcsc, attrs in _PARAMETERS.items()],
    )
    con.commit()
    con.close()
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db))
    return db


# ------------------------------------------------------------------- reads

def test_unavailable_when_db_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(tmp_path / "nope.sqlite3"))
    assert jlcparts.available() is False
    assert jlcparts.search("VL53L1X") == []
    assert jlcparts.lookup("C190004") is None


def test_search_exact_mpn_and_candidate_shape(catalog):
    rows = jlcparts.search("vl53l1cxv0fy/1")          # case-insensitive exact
    assert [r["lcsc"] for r in rows] == ["C190004"]
    r = rows[0]
    assert r["model"] == "VL53L1CXV0FY/1"
    assert r["brand"] == "STMicroelectronics"
    assert r["type"] == "Extended"
    assert r["stock"] == 5640
    assert r["price"] == 4.817                          # qty-1 ladder price


def test_search_substring_orders_in_stock_first(catalog):
    rows = jlcparts.search("VL53L1")
    assert [r["lcsc"] for r in rows] == ["C190004", "C2924337"]  # stock desc


@pytest.mark.parametrize(("query", "ordered_ids", "mpn_probes"), [
    ("RC0805FR-07100KL", ["C25744"], []),
    ("ZERO47", ["C9401", "C9400"], ["%ZERO47%"]),
    ("SCOPEZ", ["C9402"], ["%SCOPEZ%", "%SCOPE%"]),
    ("QNOHIT", [], ["%QNOHIT%", "%QNOHI%", "%QNOH%"]),
    ("QE3X", ["C9319", "C9318", "C9317"], ["%QE3X%"]),
])
def test_only_known_full_term_miss_skips_a_widening_probe(catalog, monkeypatch, query,
                                                        ordered_ids, mpn_probes):
    with sqlite3.connect(catalog) as con:
        con.executemany(
            "INSERT INTO jlc_components "
            "(lcsc, mfr, package, manufacturer, library_type, stock, price, description) "
            "VALUES (?, ?, '0603', 'maker', ?, ?, '', 'fixture')",
            [(i, f"QE3X-{i}", "base" if i == 9319 else "expand", min(i, 9318))
             for i in range(9000, 9320)]
            + [(9400, "ZERO47", "base", 0), (9401, "XXZERO47-ALT", "expand", 50),
               (9402, "SCOPE55", "base", 40)],
        )
    trace = []
    connect = jlcparts._connect

    def tracing_connect():
        reader = connect()
        reader.set_trace_callback(trace.append)
        return reader

    monkeypatch.setattr(jlcparts, "_connect", tracing_connect)
    assert [row["lcsc"] for row in jlcparts.search(query, limit=3)] == ordered_ids
    assert [sql.split("WHERE mfr LIKE '", 1)[1].split("'", 1)[0]
            for sql in trace if "WHERE mfr LIKE '" in sql] == mpn_probes


def test_search_terms_fallback_over_description(catalog):
    rows = jlcparts.search("100nF 0805 X7R")
    assert [r["lcsc"] for r in rows] == ["C1525"]
    assert rows[0]["type"] == "Basic"
    assert rows[0]["package"] is None                   # '-' normalized to None

def test_strict_search_never_widens_and_requires_every_full_query_word(catalog):
    con = sqlite3.connect(catalog)
    con.execute(
        "INSERT INTO jlc_components "
        "(lcsc, mfr, package, manufacturer, library_type, stock, price, description) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (123, "VARIST-IC", "SOT-23", "Example", "base", 1000, "1-:0.1",
         "logic controller"),
    )
    con.commit()
    con.close()
    assert [row["lcsc"] for row in jlcparts.search("varistor")] == ["C123"]
    assert jlcparts.search("varistor", strict=True) == []
    assert [row["lcsc"] for row in jlcparts.search("100nF 0805 X7R", strict=True)] == ["C1525"]
    assert jlcparts.search("100nF absent", strict=True) == []
    assert {row["lcsc"] for row in jlcparts.search("%", strict=True)} == {"C25744", "C1525"}



def test_button_footprint_keyword_uses_its_reviewed_order_code():
    footprint = "Button_Switch_SMD:SW_SPST_TL3342"
    assert jlcparts.bom_keyword("RESET", footprint) == "TL3342F260QG"
    assert jlcparts.bom_keyword("BOOT", footprint) == "TL3342F260QG"


def test_is_multi_element_array_signals():
    # Any one signal triggers: joints, LCSC array package convention, or an
    # "array" description. A plain 2-joint chip passive is not an array.
    assert jlcparts.is_multi_element_array({"joints": 8})
    assert jlcparts.is_multi_element_array({"package": "0603x4"})
    assert jlcparts.is_multi_element_array(
        {"description": "10kΩ 4 0603x4 Resistor Networks, Arrays"})
    assert not jlcparts.is_multi_element_array(
        {"joints": 2, "package": "0603",
         "description": "100mW 10kΩ 75V Thick Film Resistor"})


def test_chip_value_matches_requires_clean_numeric_boundaries():
    # "10k" must not match inside "510kΩ" (the substring search does) and a
    # dotted value must not match a superstring ("4.7k" vs "14.7kΩ").
    assert jlcparts.chip_value_matches(
        "10k", {"description": "100mW 10kΩ 75V Thick Film Resistor"})
    assert not jlcparts.chip_value_matches(
        "10k", {"description": "100mW 510kΩ 75V Thick Film Resistor"})
    assert jlcparts.chip_value_matches("4.7k", {"description": "4.7kΩ 0603"})
    assert not jlcparts.chip_value_matches("4.7k", {"description": "14.7kΩ 0603"})
    # right boundary: "10" is not "105"
    assert not jlcparts.chip_value_matches("10", {"description": "105Ω 0603"})
    # matches any searched field, e.g. the model string
    assert jlcparts.chip_value_matches("100nF", {"model": "GRM188-100nF-X7R"})
    # a token absent from the visible fields is NOT evidence of a wrong
    # value (descriptions are truncated) — keep the row
    assert jlcparts.chip_value_matches("100nF", {"model": "CL10B104KB8NNNC"})
    # an empty token filters nothing
    assert jlcparts.chip_value_matches("", {"description": "whatever"})


@pytest.mark.parametrize("description, expected", [
    ("10 µF 1206 MLCC", True),
    ("110uF 1206 MLCC", False),
    ("1206 MLCC", False),
])
def test_verified_passive_value_comes_from_description(description, expected):
    keyword = jlcparts.passive_keyword(
        "10 µF (50 V; X7R), ±10%", "Capacitor_SMD:C_1206_3216Metric",
    )
    assert keyword == "10uF 1206"
    assert jlcparts.chip_value_matches(
        keyword.split()[0], {"model": "10uF-example", "description": description},
        require_evidence=True,
    ) is expected


@pytest.mark.parametrize("wanted,description,expected", [
    ("22R", "100mW 22Ω 75V ±1% 0603 Chip Resistor", True),
    ("22R", "100mW 222Ω 75V ±1% 0603 Chip Resistor", False),
    ("22R", "100mW 2.2Ω 75V ±1% 0603 Chip Resistor", False),
    ("22R", "100mW 22kΩ 75V ±1% 0603 Chip Resistor", False),
    ("10k", "100mW 10kΩ 75V ±1% 0603 Chip Resistor", True),
    ("10k", "100mW 510kΩ 75V ±1% 0603 Chip Resistor", False),
    ("1M", "1MΩ 0603 Chip Resistor", True),
    ("1m", "1MΩ 0603 Chip Resistor", False),
])
def test_resistance_uses_physical_value_not_incidental_order_code(wanted, description, expected):
    assert jlcparts.chip_value_matches(
        wanted, {"model": "RC0603FR-0722RL", "description": description}) is expected


def test_zero_ohm_requires_semantic_value_not_mpn_substrings():
    for description in ("0Ω 0603 Chip Resistor", "0 ohm", "0.0Ω"):
        assert jlcparts.chip_value_matches(
            "0R", {"model": "RC0603JR-070RL", "description": description})
    for description in ("30Ω", "10Ω", "100Ω", "0.1Ω"):
        assert not jlcparts.chip_value_matches(
            "0R", {"model": "RC0603JR-070RL", "description": description})
    assert not jlcparts.chip_value_matches("0R", {"model": "RC0603JR-070RL"})


def test_parse_ladder_and_price_at():
    ladder = jlcparts.parse_ladder("1-9:4.817,10-29:4.27,garbage,1000-:3.16")
    assert ladder == [{"qty_from": 1, "qty_to": 9, "price": 4.817},
                      {"qty_from": 10, "qty_to": 29, "price": 4.27},
                      {"qty_from": 1000, "qty_to": None, "price": 3.16}]
    assert jlcparts.price_at(ladder, 1) == 4.817
    assert jlcparts.price_at(ladder, 10) == 4.27
    assert jlcparts.price_at(ladder, 5000) == 3.16
    assert jlcparts.price_at(ladder, 50) is None        # gap in this ladder


def test_lookup_by_id_with_ladder(catalog):
    part = jlcparts.lookup("C190004")
    assert part["model"] == "VL53L1CXV0FY/1"
    assert part["ladder"][0]["price"] == 4.817
    assert jlcparts.lookup(190004)["lcsc"] == "C190004"
    assert jlcparts.lookup("C424242") is None
    assert jlcparts.lookup("not-an-id") is None


def test_parameters_reads_the_parts_own_parametric_table(catalog):
    """The catalog's own numbers, exactly as published — the only rating a researched part has."""
    read = jlcparts.parameters("C1525")
    assert read["attributes"]["Capacitance"] == "100nF"
    assert read["attributes"]["Voltage Rating"] == "50V"
    assert read["datasheet"] == "https://example.invalid/C1525.pdf"

    # A part with no parameters says so by having none, and an unknown part is None.
    assert jlcparts.parameters("C25744")["attributes"] == {}
    assert jlcparts.parameters("C424242") is None
    assert jlcparts.parameters("not-an-id") is None


def test_parameters_tolerates_a_dump_without_the_parameter_columns(tmp_path, monkeypatch):
    """An older dump has no parametric columns: no ratings to read, never a crash."""
    db = tmp_path / "old.sqlite3"
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE jlc_components (
        lcsc INTEGER PRIMARY KEY NOT NULL, mfr TEXT NOT NULL, package TEXT NOT NULL,
        manufacturer TEXT NOT NULL, library_type TEXT NOT NULL, stock INTEGER NOT NULL,
        price TEXT NOT NULL, description TEXT NOT NULL, joints INTEGER)""")
    con.execute("INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, "
                "stock, price, description) VALUES (190004, 'VL53L1CXV0FY/1', 'LGA-12', 'ST', "
                "'expand', 5640, '1-:4.8', 'ToF')")
    con.commit()
    con.close()
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db))

    assert jlcparts.lookup("C190004")["stock"] == 5640   # the dump still serves sourcing facts
    assert jlcparts.parameters("C190004") is None


# ------------------------------------------------- split-zip extraction

def _make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def _split(blob: bytes, tmp_path: Path, cuts: list[int]) -> list[Path]:
    """Chop blob at byte offsets into cache.z01..zNN + cache.zip (last)."""
    bounds = [0, *cuts, len(blob)]
    parts = [blob[a:b] for a, b in zip(bounds, bounds[1:])]
    paths = []
    for i, part in enumerate(parts):
        name = "cache.zip" if i == len(parts) - 1 else f"cache.z{i + 1:02d}"
        p = tmp_path / name
        p.write_bytes(part)
        paths.append(p)
    return paths


def test_extract_split_zip_multi_volume(tmp_path):
    members = {"cache.sqlite3": bytes(range(256)) * 4000, "note.txt": b"hi"}
    blob = _make_zip(members)
    vols = _split(blob, tmp_path, [len(blob) // 3, 2 * len(blob) // 3])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    outs = jlcparts.extract_split_zip(vols, out_dir)
    assert {p.name for p in outs} == set(members)
    for p in outs:
        assert p.read_bytes() == members[p.name]


def test_extract_single_volume(tmp_path):
    blob = _make_zip({"cache.sqlite3": b"x" * 10_000})
    p = tmp_path / "cache.zip"
    p.write_bytes(blob)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out,) = jlcparts.extract_split_zip([p], out_dir)
    assert out.read_bytes() == b"x" * 10_000


def test_extract_rejects_non_zip(tmp_path):
    p = tmp_path / "cache.zip"
    p.write_bytes(b"definitely not a zip" * 10)
    with pytest.raises(ValueError):
        jlcparts.extract_split_zip([p], tmp_path)


# ------------------------------------------------------------- updater

def test_update_end_to_end_over_file_urls_prunes_low_stock(tmp_path):
    # A plausible catalog: big enough to pass the row-count sanity check.
    # Even rows are in stock (7), odd rows are low stock (1) -> pruned.
    src_db = tmp_path / "src.sqlite3"
    con = sqlite3.connect(src_db)
    con.execute(_SCHEMA)
    con.executemany(
        "INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
        ((i, f"P{i}", "0805", "m", "expand", 7 if i % 2 == 0 else 1, "1-:0.01", "r")
         for i in range(100_002)))
    # A Basic-tier row caught on a dry night must SURVIVE the prune: deleting
    # it turns a transient stock-out into a week-long catalog hole (C25804,
    # the canonical 10k 0603, vanished this way and killed KC-8XZS9Q).
    con.execute(
        "INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
        (200_001, "0603WAF1002T5E", "0603", "UNI-ROYAL", "base", 0,
         "1-:0.002", "10kΩ 0603 Chip Resistor"))
    con.execute("CREATE TABLE lcsc_components (lcsc INTEGER PRIMARY KEY)")
    con.commit()
    con.close()

    site = tmp_path / "site"
    site.mkdir()
    blob = _make_zip({"cache.sqlite3": src_db.read_bytes()})
    _split(blob, site, [len(blob) // 2])               # cache.z01 + cache.zip

    dest = tmp_path / "installed" / "cache.sqlite3"
    msgs = []
    stats = jlcparts.update(dest=dest, base_url=site.as_uri() + "/",
                            progress=msgs.append)
    assert stats["rows"] == 50_002 and stats["pruned"] == 50_001
    con = sqlite3.connect(dest)
    assert con.execute("SELECT COUNT(*) FROM jlc_components").fetchone()[0] == 50_002
    assert con.execute(
        "SELECT MIN(stock) FROM jlc_components WHERE library_type <> 'base'"
    ).fetchone()[0] >= 5
    # the dry Basic row is still there, honestly out of stock
    assert con.execute(
        "SELECT stock FROM jlc_components WHERE lcsc = 200001"
    ).fetchone() == (0,)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    con.close()
    assert "idx_jlc_mfr" in names                       # exact-MPN lookups stay fast
    assert "lcsc_components" not in names               # unused side table dropped
    assert not (dest.parent / "update.tmp").exists()    # downloads cleaned up
    assert any("installed" in m for m in msgs)


def test_search_prefix_fallback_finds_family_in_pruned_catalog(tmp_path, monkeypatch):
    # A pruned catalog has no zero-stock placeholder row for "VL53L1X" at all;
    # the bare-family query must still surface the orderable MPN via the
    # bounded prefix fallback.
    db = tmp_path / "pruned.sqlite3"
    con = sqlite3.connect(db)
    con.execute(_SCHEMA)
    con.execute("INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
                (190004, "VL53L1CXV0FY/1", "LGA-12", "ST", "expand", 5640,
                 "1-:4.8", "ToF"))
    con.commit()
    con.close()
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db))
    rows = jlcparts.search("VL53L1X")
    assert [r["lcsc"] for r in rows] == ["C190004"]


def test_update_failure_leaves_existing_catalog(tmp_path):
    dest = tmp_path / "cache.sqlite3"
    dest.write_bytes(b"previous catalog")
    empty = tmp_path / "empty-site"
    empty.mkdir()
    with pytest.raises(Exception):
        jlcparts.update(dest=dest, base_url=empty.as_uri() + "/")
    assert dest.read_bytes() == b"previous catalog"


def test_search_widens_zero_stock_exact_hit_to_family(catalog):
    # "VL53L1X" exactly matches only the zero-stock placeholder; the widened
    # result set must surface the in-stock real MPN first.
    rows = jlcparts.search("VL53L1X")
    assert rows[0]["lcsc"] == "C190004" and rows[0]["stock"] == 5640
    assert {r["lcsc"] for r in rows} >= {"C190004", "C2924337"}


def test_update_refuses_a_truncated_dump_over_a_working_catalog(tmp_path, monkeypatch):
    """Upstream's split volumes can go missing; the last part alone must not win.

    On 2026-09-17 the nightly refresh downloaded only `cache.zip` (the last volume of upstream's
    split dump), installed 3,343 components over a 633,250-row catalog, and every curated part —
    the screw terminal's C8404, the canonical 10k 0603 — started reading as "not in the offline
    catalog". A working catalog must survive that, and the operator must be told how to accept a
    genuinely smaller one.
    """
    small = tmp_path / "small.sqlite3"
    con = sqlite3.connect(small)
    con.execute(_SCHEMA)
    # The raw dump clears the row-count sanity check; almost everything in it is dry, so the
    # pruned result is a fraction of the catalog that is installed.
    con.executemany(
        "INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
        (
            (i, f"P{i}", "0805", "m", "expand", 7 if i < 1_000 else 1, "1-:0.01", "r")
            for i in range(120_000)
        ),
    )
    con.commit()
    con.close()
    blob = _make_zip({"cache.sqlite3": small.read_bytes()})
    site = tmp_path / "site"
    site.mkdir()
    _split(blob, site, [len(blob) // 2])

    dest = tmp_path / "installed" / "cache.sqlite3"
    dest.parent.mkdir()
    working = tmp_path / "working.sqlite3"
    con = sqlite3.connect(working)
    con.execute(_SCHEMA)
    con.executemany(
        "INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
        ((i, f"G{i}", "0603", "m", "expand", 9, "1-:0.01", "r") for i in range(100_000)),
    )
    con.commit()
    con.close()
    dest.write_bytes(working.read_bytes())

    with pytest.raises(RuntimeError) as refused:
        jlcparts.update(dest=dest, base_url=site.as_uri() + "/")

    assert "truncated" in str(refused.value)
    con = sqlite3.connect(dest)
    assert con.execute("SELECT COUNT(*) FROM jlc_components").fetchone()[0] == 100_000
    con.close()

    # The escape hatch accepts a deliberately smaller catalog.
    monkeypatch.setenv("KICRAFT_JLCPARTS_ALLOW_SHRINK", "1")
    stats = jlcparts.update(
        dest=dest, base_url=site.as_uri() + "/", progress=lambda _msg: None
    )
    assert stats["rows"] == 1_000


def test_a_single_word_class_query_reaches_the_description(catalog, monkeypatch):
    """A one-word catalog question ("Varistors") must not come back empty.

    The description fallback only ran for multi-term queries, so a class search -- exactly what
    part research asks ("varistor", "inductor") -- walked the MPN paths and returned nothing, and a
    class the catalog holds thousands of parts for looked unavailable.
    """
    db = Path(jlcparts.db_path())
    con = sqlite3.connect(db)
    con.execute("INSERT INTO jlc_components (lcsc, mfr, package, manufacturer, library_type, "
                "stock, price, description) VALUES (?,?,?,?,?,?,?,?)",
                (8760, "10D471K", "插件,P=7.5mm", "VaristorCo", "expand", 211854, "1-:0.02",
                 "190pF 2.5kA 300V 385V 423V~517V 775V 插件,P=7.5mm Varistors ROHS"))
    con.commit()
    con.close()

    rows = jlcparts.search("varistor", limit=5)

    assert [r["lcsc"] for r in rows] == ["C8760"]
    assert rows[0]["stock"] == 211854
