"""§9.26 — _resolve_bom_mpn_sourcing: every BOM part must be a real part in
stock BOTH for JLCPCB assembly (offline jlcparts dump) AND at the lcsc.com
retail storefront (live lcsc_retail check).

Regression sources: KC-T6ERHM (J1/J2 shipped an out-of-stock terminal block;
MPN strings were unchecked LLM prose and the fab BOM's LCSC column shipped
blank) and KC-4AZ7PE (auto-picked 0603 passives had millions in the JLC dump
but 0 at the retail storefront — the two inventories are separate pools).
The gate verifies against the offline catalog + live retail and auto-pins
confident matches into sourcing_note (where fab_export reads the C#).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import kicraft.design.cli_app as cli_app
from kicraft.design.cli_app import (
    _check_passive_array_mismatch, _resolve_bom_mpn_sourcing,
)
from kicraft.design.models import BOM, BomPart
from kicraft.parts_library import jlcparts, loader
from kicraft.parts_library.lcsc_retail import RetailUnavailable


def _part(ref="D1", mpn="SS34", note=None, symbol="Device:D_Schottky",
          footprint="Diode_SMD:D_SMA"):
    return BomPart(ref=ref, value="x", symbol=symbol, footprint=footprint,
                   sheet="A", mpn=mpn, sourcing_note=note)


def _bom(*parts):
    return BOM(parts=list(parts), connections=[])


class _FakeCatalog:
    """Stands in for the jlcparts module: available + search + lookup. The
    pure keyword helpers delegate to the real module — they touch no I/O and
    the gate's tier-4 behavior depends on their real normalization."""

    def __init__(self, by_mpn=None, by_lcsc=None, up=True, age=None):
        self.by_mpn = by_mpn or {}
        self.by_lcsc = by_lcsc or {}
        self.up = up
        self.age = age

    def available(self):
        return self.up

    def dump_age_days(self):
        return self.age

    def search(self, query, limit=10, *, strict=False):
        return self.by_mpn.get(query.upper(), [])

    def lookup(self, lcsc_id):
        return self.by_lcsc.get(str(lcsc_id).upper())

    def lcsc_exists(self, lcsc_id):
        return self.lookup(lcsc_id) is not None

    @staticmethod
    def bom_keyword(value, footprint):
        from kicraft.parts_library.jlcparts import bom_keyword
        return bom_keyword(value, footprint)

    @staticmethod
    def relax_keyword(kw):
        from kicraft.parts_library.jlcparts import relax_keyword
        return relax_keyword(kw)

    @staticmethod
    def is_unsourceable_hardware(footprint):
        from kicraft.parts_library.jlcparts import is_unsourceable_hardware
        return is_unsourceable_hardware(footprint)


class _FakeRetail:
    """Stands in for the lcsc_retail module. Default: everything plentiful at
    retail, so tests that aren't about retail behave as before the check."""

    RetailUnavailable = RetailUnavailable

    def __init__(self, by_lcsc=None, up=True, on=True, default_stock=1_000_000):
        self.by_lcsc = by_lcsc or {}
        self.up = up
        self.on = on
        self.default_stock = default_stock
        self.calls: list[str] = []

    def enabled(self):
        return self.on

    def retail_floor(self):
        import os
        try:
            return int(os.environ.get("KICRAFT_BOM_RETAIL_STOCK_FLOOR", "")
                       or 100)
        except ValueError:
            return 100

    def stock(self, cid):
        cid = str(cid).upper()
        self.calls.append(cid)
        if not self.up:
            raise RetailUnavailable("storefront down")
        e = self.by_lcsc.get(cid, {"stock": self.default_stock, "min_buy": 1})
        return {"lcsc": cid, "stock": e["stock"],
                "min_buy": e.get("min_buy", 1), "checked_at": "t",
                "product_code": e.get("product_code"),
                "product_model": e.get("product_model"),
                "manufacturer": e.get("manufacturer")}

    def in_stock(self, cid, *, picky):
        info = self.stock(cid)
        need = max(info["min_buy"], self.retail_floor() if picky else 1)
        return info["stock"] >= need, info


def _install_manifests(monkeypatch, *manifests):
    by_name = {man.name: SimpleNamespace(manifest=man) for man in manifests}
    monkeypatch.setattr(loader, "_find_part", lambda name, tiers: by_name.get(name))


def _install(monkeypatch, catalog, retail=None):
    monkeypatch.setattr(cli_app, "jlcparts", catalog)
    monkeypatch.setattr(cli_app, "lcsc_retail", retail or _FakeRetail())
    # No library bundles in play: parts resolve purely by MPN in these tests.
    _install_manifests(monkeypatch)


def _install_dry_1206_alternates(monkeypatch, mode):
    def listing(cid, volts=50, dielectric="X7R", tolerance=10, *, value="10uF",
                package="1206", stock=1000, model="ALT-CAP", joints=2):
        return {
            "lcsc": cid, "model": model, "package": package, "stock": stock, "joints": joints,
            "description": f"{value} ({volts} V, {dielectric}); +-{tolerance}% {package} MLCC",
        }

    original = listing("C10", model="OLD-CAP", stock=1000 if mode in ("verified", "none") else 0)
    candidates = [
        listing("C11", dielectric="X5R"),
        listing("C12", volts=25),
        listing("C13", tolerance=20),
        listing("C14"),
        listing("C15", model="ALT-CAP C99"),
        listing("C16", package="0805"),
        listing("C17", joints=8),
        listing("C18", value="110uF"),
        listing("C19", stock=0),
        listing("C20"),
    ]
    retail = _FakeRetail(on=mode != "off", up=mode != "unverified", by_lcsc={
        "C10": {"stock": 0},
        "C14": {"stock": 99},
        "C15": {"stock": 109 if mode == "none" else 110, "min_buy": 110},
        "C20": {"stock": 100, "min_buy": 101},
    })
    monkeypatch.setenv("KICRAFT_BOM_STOCK_FLOOR", "0" if mode in ("verified", "none") else "100")
    monkeypatch.setenv("KICRAFT_BOM_RETAIL_STOCK_FLOOR", "100")
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "OLD-CAP": [original], "10UF 1206": candidates,
    }), retail)
    return "10 µF (50 V; X7R), +-10%, OLD-CAP"


@pytest.mark.parametrize("mode", ["verified", "none", "off", "unverified"])
def test_chip_alternates_require_matching_ratings_and_verified_stock(tmp_path, monkeypatch, mode):
    part = _part(ref="C1", mpn="OLD-CAP", symbol="Device:C",
                 footprint="Capacitor_SMD:C_1206_3216Metric")
    part.value = _install_dry_1206_alternates(monkeypatch, mode)
    alternates = {}
    bad, _ = _resolve_bom_mpn_sourcing(_bom(part), tmp_path, alternate_ids=alternates)
    failure, = bad
    assert "no orderable variant of 'OLD-CAP'" in failure
    assert part.mpn == "OLD-CAP" and part.lcsc is None and part.sourcing_note is None
    if mode == "verified":
        assert alternates == {"C1": ["C15"]}
        assert "C15 (ALT-CAP C99" in failure.partition("in-stock alternates")[2]
    else:
        assert not alternates
        assert "in-stock alternates" not in failure


def test_named_exact_order_shortage_does_not_suggest_a_substitute(tmp_path, monkeypatch):
    class Catalog(_FakeCatalog):
        def search(self, query, limit=10, *, strict=False):
            assert query == "SS34"
            return [dict(model="SS34", lcsc="C123", stock=0)]

    _install(monkeypatch, Catalog(by_lcsc={"C123": {"description": "other stocked family"}}))
    errors, _ = _resolve_bom_mpn_sourcing(_bom(_part()), tmp_path, verify_identity=True, named_parts=["SS34"])
    assert any("no orderable variant" in error and "C123" in error for error in errors)


def test_real_mpn_is_auto_pinned_into_sourcing_note(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "SS34": [{"lcsc": "C8678", "model": "SS34", "stock": 3941831}]}))
    p = _part()
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C8678"


def test_hallucinated_mpn_is_an_offender(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog())
    p = _part(mpn="TOTALLYFAKE-99")
    bad, warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "TOTALLYFAKE-99" in bad[0] and "not found" in bad[0]
    assert warns == []
    assert p.sourcing_note is None  # never pin what we couldn't verify



def test_low_stock_is_an_offender(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "SS34": [{"lcsc": "C8678", "model": "SS34", "stock": 49}]}))
    p = _part()
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1
    assert p.sourcing_note is None


def test_stock_floor_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("KICRAFT_BOM_STOCK_FLOOR", "10")
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "SRR1280-100M": [{"lcsc": "C2041557", "model": "SRR1280-100M", "stock": 49}]}))
    p = _part(ref="L1", mpn="SRR1280-100M")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C2041557"


def test_family_prefix_match_pins_the_orderable_variant(tmp_path, monkeypatch):
    # Stock-ordered results: the first model extending the family name wins.
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "SS34": [{"lcsc": "C407539", "model": "SS34F", "stock": 900000},
                 {"lcsc": "C8678", "model": "SS34", "stock": 100}]}))
    p = _part()
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C407539"


def test_explicit_sourcing_note_lcsc_is_verified_not_searched(tmp_path, monkeypatch):
    cat = _FakeCatalog(by_lcsc={"C9864": {"lcsc": "C9864", "model": "TPS5430DDAR",
                                          "stock": 148617}})
    _install(monkeypatch, cat)
    p = _part(ref="U1", mpn="TPS5430DDAR", note="LCSC C9864 (buck IC)")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C9864 (buck IC)"  # untouched


def test_fabricated_sourcing_note_lcsc_is_an_offender(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog())
    p = _part(ref="U1", mpn="TPS5430DDAR", note="LCSC C99999999")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "C99999999" in bad[0]


def test_mpnless_passive_with_no_match_is_an_offender(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog())
    p = _part(ref="C1", mpn=None, symbol="Device:C",
              footprint="Capacitor_SMD:C_0603_1608Metric")
    receipt = []
    bad, _ = _resolve_bom_mpn_sourcing(_bom(p), tmp_path, receipt)
    assert len(bad) == 1 and "C1" in bad[0] and "cannot procure" in bad[0]
    assert p.sourcing_note is None and receipt == []

# ------------------------------------------------- tier 4: keyword sourcing

def _kw_catalog(term, rows):
    # search() keys are upper-cased queries.
    return _FakeCatalog(by_mpn={term.upper(): rows})


def test_mpnless_passive_is_keyword_pinned(tmp_path, monkeypatch):
    _install(monkeypatch, _kw_catalog("100nF 0603", [
        {"lcsc": "C1590", "model": "CL10B104KB8NNNC", "stock": 5_000_000,
         "package": "0603", "type": "Basic"}]))
    p = _part(ref="C1", mpn=None, symbol="Device:C",
              footprint="Capacitor_SMD:C_0603_1608Metric")
    p.value = "100nF"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C1590"


def test_keyword_pick_prefers_basic_over_stocked_extended(tmp_path, monkeypatch):
    _install(monkeypatch, _kw_catalog("1k 0603", [
        {"lcsc": "C100001", "model": "CHURN", "stock": 2_000_000, "package": "0603", "type": "Extended"},
        {"lcsc": "C100002", "model": "0603WAF1001T5E", "stock": 900_000,
         "package": "0603", "type": "Basic"}]))
    p = _part(ref="R2", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "1k"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C100002"


def test_keyword_qualifiers_relax_on_miss(tmp_path, monkeypatch):
    # "0.1uF 25V X7R 0603" matches nothing; the relaxed "0.1uF 0603" must hit.
    _install(monkeypatch, _kw_catalog("0.1uF 0603", [
        {"lcsc": "C14663", "model": "CC0603KRX7R8BB104", "stock": 3_000_000,
         "description": "0.1uF 50V X7R", "package": "0603", "type": "Basic"}]))
    p = _part(ref="C2", mpn=None, symbol="Device:C",
              footprint="Capacitor_SMD:C_0603_1608Metric")
    p.value = "0.1uF 25V X7R"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C14663"


@pytest.mark.parametrize(("value", "model", "cid"), [
    ("10k", "0603WAF1002T5E", "C25804"),
    ("100k", "0603WAF1003T5E", "C25803"),
])
def test_stocked_description_rows_survive_dry_mpn_substring_shadow(
    tmp_path, monkeypatch, value, model, cid,
):
    # Real catalog shape: MPN substring hits exist, but all are virtual and
    # dry; the class-qualified description search has stocked physical chips.
    _install(monkeypatch, _FakeCatalog(by_mpn={
        f"{value} 0603".upper(): [
            {"lcsc": "C9900211269", "model": f"{value} 0603",
             "stock": 0, "package": "0603"}],
        f"{value} 0603 resistor".upper(): [
            {"lcsc": cid, "model": model, "stock": 1000, "package": "0603",
             "type": "Basic", "description": f"{value}Ω 75V 100mW ±1% Chip Resistor"}],
    }))
    p = _part(ref="R1", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = value
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path)[0] == []
    assert p.sourcing_note == f"LCSC {cid}"


def test_bounded_class_search_reaches_exact_value_after_substring_near_misses(
    tmp_path, monkeypatch,
):
    class LimitedCatalog(_FakeCatalog):
        def search(self, query, limit=10):
            return super().search(query, limit)[:limit]

    near = {"lcsc": "C23046", "model": "0603WAF4991T5E", "stock": 1000,
            "package": "0603", "description": "4.99kΩ 75V 100mW ±1% Chip Resistor"}
    exact = {"lcsc": "C49653600", "model": "GR0603F9KT5G00", "stock": 1000,
             "package": "0603", "description": "9kΩ 75V 100mW ±1% Chip Resistor"}
    _install(monkeypatch, LimitedCatalog(by_mpn={"9K 0603 RESISTOR": [near] * 58 + [exact]}))
    p = _part(ref="R1", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "9k 1%"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path)[0] == []
    assert p.sourcing_note == "LCSC C49653600"


def test_class_fallback_still_enforces_voltage_power_and_retail(tmp_path, monkeypatch):
    rows = [
        {"lcsc": "C1", "model": "0603WAF1002T5E", "stock": 1000,
         "package": "0603", "description": "10kΩ 25V 50mW Chip Resistor"},
        {"lcsc": "C2", "model": "0603WAF1002T5E", "stock": 1000,
         "package": "0603", "description": "10kΩ 75V 100mW Chip Resistor"},
    ]
    _install(monkeypatch, _kw_catalog("10k 0603 resistor", rows),
             _FakeRetail(by_lcsc={"C2": {"stock": 0}}))
    p = _part(ref="R1", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "10k 50V 100mW"
    bad, _ = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert bad and p.sourcing_note is None



def test_reviewed_power_bypass_capacitor_is_pinned_to_its_orderable_carrier(
    tmp_path, monkeypatch,
):
    from kicraft.design.recipes.wave_b_power import _catalog_cap

    group = _catalog_cap("bypass", "100nF 50V X7R")
    row = {"lcsc": "C1591", "model": "CL10B104KB8NNNC", "stock": 1000,
           "package": "0603", "description": "100nF 50V X7R ±10% 0603 MLCC"}
    _install(monkeypatch, _FakeCatalog(by_mpn={group.mpn: [row]}))
    p = BomPart(ref="C1", sheet="A", value=group.value, symbol=group.symbol,
                footprint=group.footprint, mpn=group.mpn)
    bad, _ = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert bad == []
    assert p.sourcing_note == "LCSC C1591"

def test_pin_header_kicadism_is_normalized_and_pinned(tmp_path, monkeypatch):
    # The J2 case: value "PinHeader_1x02" matches nothing; the footprint
    # normalizes to a term the catalog answers.
    _install(monkeypatch, _kw_catalog("pin header 2.54mm 1x2P", [
        {"lcsc": "C492401", "model": "PZ254V-11-02P", "stock": 1_486_041,
         "type": "Extended"}]))
    p = _part(ref="J2", mpn=None, symbol="Connector_Generic:Conn_01x02",
              footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical")
    p.value = "PinHeader_1x02"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C492401"


@pytest.mark.parametrize(
    ("ref", "symbol", "footprint"),
    [
        ("TP1", "Connector:TestPoint", "TestPoint:TestPoint_Pad_D1.5mm"),
        (
            "PAD1", "capacitive-touch-pad:CapacitiveTouchPad",
            "capacitive-touch-pad:TouchPad_12mm_Front_NoUnderlay",
        ),
    ],
)
def test_reviewed_bare_board_features_are_not_sourcing_offenders(tmp_path, monkeypatch, ref, symbol, footprint):
    _install(monkeypatch, _FakeCatalog())
    p = _part(ref=ref, mpn=None, symbol=symbol, footprint=footprint)
    p.value = "PCB copper electrode"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note is None


def test_bare_board_exemption_is_footprint_exact_not_family_based():
    """The skipped set is reviewed bare copper/holes, matched exactly.

    A real component drawn onto a bare-board library footprint is NOT exempt:
    the exemption must not degrade into a family/prefix match, or an unknown
    controller could ride a reviewed electrode footprint past sourcing. This
    asserts the exemption boundary itself.
    """
    assert jlcparts.is_unsourceable_hardware("capacitive-touch-pad:TouchPad_12mm_Front_NoUnderlay")
    assert jlcparts.is_unsourceable_hardware("TestPoint:TestPoint_Pad_D1.5mm")
    assert jlcparts.is_unsourceable_hardware("MountingHole:MountingHole_3.2mm_M3")
    assert not jlcparts.is_unsourceable_hardware("capacitive-touch-pad:UnknownController")


def test_part_with_nothing_searchable_is_an_offender(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog())
    p = _part(ref="X1", mpn=None, symbol="foo:bar", footprint="foo:bar")
    p.value = ""
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "X1" in bad[0] and "unsourceable" in bad[0]


def test_catalog_unavailable_fails_open(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog(up=False))
    p = _part(mpn="TOTALLYFAKE-99")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note is None


# ------------------------------------------------- library bundles (stock)

class _Man:
    name = "tps5430"
    mpn = "TPS5430DDAR"
    sourcing = {"lcsc": "C9864"}


def _install_bundle(monkeypatch, catalog, retail=None):
    _install(monkeypatch, catalog, retail)
    _install_manifests(monkeypatch, _Man())


def test_manifest_identity_shared_across_gates_but_retail_is_rechecked(tmp_path, monkeypatch):
    cid = "C9864"
    retail = _FakeRetail(by_lcsc={cid: {"stock": 20, "min_buy": 1}})
    _install(monkeypatch, _FakeCatalog(by_lcsc={
        cid: {"lcsc": cid, "model": "TPS5430DDAR", "stock": 148617, "joints": 3},
    }), retail)
    requested = []

    def find(name, tiers):
        requested.append(name)
        assert name == "tps5430"
        return SimpleNamespace(manifest=_Man())

    monkeypatch.setattr(loader, "_find_part", find)
    monkeypatch.setattr(cli_app, "_footprint_numbered_pads", lambda fp, root: ("1", "2"))
    lookup = loader.PartManifestLookup(tmp_path)
    bom = _bom(_bundle_part())
    assert cli_app._unresolved_lcsc(bom, tmp_path, manifest_lookup=lookup) == []
    warnings = cli_app.bom_position_mismatches(bom.parts, tmp_path, manifest_lookup=lookup)
    assert len(warnings) == 1 and "3-pin part" in warnings[0]["message"]
    assert _resolve_bom_mpn_sourcing(bom, tmp_path, manifest_lookup=lookup) == ([], [])
    assert requested == ["tps5430"]

    retail.by_lcsc[cid]["stock"] = 0
    bad, warnings = _resolve_bom_mpn_sourcing(_bom(_bundle_part()), tmp_path, manifest_lookup=lookup)
    assert not bad and len(warnings) == 1 and "retail storefront" in warnings[0]
    assert requested == ["tps5430"]
    assert retail.calls == [cid, cid]


def _bundle_part():
    return _part(ref="U1", mpn="TPS5430DDAR", symbol="tps5430:TPS5430DDAR",
                 footprint="tps5430:ESOP-8")


def test_library_bundle_low_jlc_stock_is_kept_and_recorded(tmp_path, monkeypatch):
    """A bundle part that is real but thin is kept: the board must still get made.

    Owner's rule, 2026-09-26 — *make a valid board at the end, even if one or two of the parts are
    out of stock*. Existence is still gated (by ``_unresolved_lcsc``); stock is now a recorded
    decision, so the offender list stays empty and the reading lands on the BOM's assumptions.
    """
    _install_bundle(monkeypatch, _FakeCatalog(by_lcsc={
        "C9864": {"lcsc": "C9864", "model": "TPS5430DDAR", "stock": 12}}))
    bom = _bom(_bundle_part())
    bad, warns = _resolve_bom_mpn_sourcing(bom, tmp_path)
    assert bad == []
    assert len(warns) == 1 and "tps5430" in warns[0] and "only 12" in warns[0]
    assert bom.parts[0].lcsc == "C9864"
    assert any("only 12" in row for row in bom.assumptions)


def test_library_bundle_retail_dry_is_kept_and_recorded(tmp_path, monkeypatch):
    _install_bundle(
        monkeypatch,
        _FakeCatalog(by_lcsc={
            "C9864": {"lcsc": "C9864", "model": "TPS5430DDAR", "stock": 148617}}),
        _FakeRetail(by_lcsc={"C9864": {"stock": 0, "min_buy": 1}}))
    bom = _bom(_bundle_part())
    bad, warns = _resolve_bom_mpn_sourcing(bom, tmp_path)
    assert bad == []
    assert len(warns) == 1 and "retail storefront" in warns[0]
    assert bom.parts[0].lcsc == "C9864"
    assert any("retail storefront" in row for row in bom.assumptions)


def test_shared_bundle_lcsc_is_live_checked_once(tmp_path, monkeypatch):
    retail = _FakeRetail()
    _install_bundle(monkeypatch, _FakeCatalog(by_lcsc={
        "C9864": {"lcsc": "C9864", "model": "TPS5430DDAR", "stock": 148617}}),
        retail)
    parts = [_bundle_part() for _ in range(5)]
    for i, p in enumerate(parts):
        p.ref = f"U{i + 1}"
    assert _resolve_bom_mpn_sourcing(_bom(*parts), tmp_path) == ([], [])
    assert retail.calls == ["C9864"]  # memoized per gate pass


# ------------------------------------------------- retail-dry picks (KC-4AZ7PE)

def test_explicit_pin_retail_dry_is_kept_and_names_both_inventories(tmp_path, monkeypatch):
    """The KC-4AZ7PE shape: millions in the JLC dump, 0 at the storefront.

    Out of stock is now a decision rather than a refusal (owner's rule, 2026-09-26). The part is
    kept, the reading names both inventories so the owner can see which one ran dry, and the choice
    is recorded on the BOM.
    """
    _install(monkeypatch,
             _FakeCatalog(by_lcsc={
                 "C25804": {"lcsc": "C25804", "model": "0603WAF1002T5E",
                            "stock": 7_612_043}}),
             _FakeRetail(by_lcsc={"C25804": {"stock": 0, "min_buy": 100}}))
    p = _part(ref="R1", mpn=None, note="LCSC C25804")
    bom = _bom(p)
    bad, warns = _resolve_bom_mpn_sourcing(bom, tmp_path)
    assert bad == []
    assert len(warns) == 1
    assert "retail storefront" in warns[0] and "0 available" in warns[0]
    assert bom.assumptions == [warns[0].split(": ", 1)[1]]


def test_an_unnamed_out_of_stock_bundle_part_is_swapped_for_an_in_stock_carrier(
    tmp_path, monkeypatch
):
    """A part the pipeline chose for a class the brief names gets replaced, not kept.

    Owner's rule, 2026-09-26: *stick with the out-of-stock part if it is specifically named in the
    brief, otherwise swap to an in-stock alternative*. The replacement must share the family and
    the package, so no pin the design already binds moves; the swap is recorded as a substitution
    (why the fab BOM differs from the draft) and as a '(defaulted)' assumption.
    """
    from kicraft.design import part_identity, sourcing_policy

    stale = part_identity.ReviewedPart(
        identity="led-a", family="led-0603", package="0603 LED",
        bundle="led-a", symbol="led-a:LED_0603_1608Metric",
        footprint="led-a:LED_0603_1608Metric", contacts=("1", "2"),
        physical_features=frozenset({"led-0603"}), lcsc="C1",
    )
    fresh = part_identity.ReviewedPart(
        identity="led-b", family="led-0603", package="0603 LED",
        bundle="led-b", symbol="led-b:LED_0603_1608Metric",
        footprint="led-b:LED_0603_1608Metric", contacts=("1", "2"),
        physical_features=frozenset({"led-0603"}), lcsc="C2",
    )
    monkeypatch.setattr(part_identity, "reviewed_inventory", lambda: (stale, fresh))
    monkeypatch.setattr(
        part_identity, "reviewed_part",
        lambda name: {stale.identity: stale, fresh.identity: fresh}.get(str(name).casefold()),
    )
    monkeypatch.setattr(
        part_identity, "physical_inventory_record",
        lambda **kwargs: stale if kwargs.get("mpn") == "LED-A" else None,
    )
    monkeypatch.setattr(sourcing_policy, "swap_candidates", lambda *a, **k: (fresh,))

    stale_manifest = SimpleNamespace(name="led-a", mpn="LED-A", sourcing={"lcsc": "C1"})
    fresh_manifest = SimpleNamespace(name="led-b", mpn="LED-B", sourcing={"lcsc": "C2"})

    _install(monkeypatch,
             _FakeCatalog(by_lcsc={
                 "C1": {"lcsc": "C1", "model": "LED-A", "stock": 500},
                 "C2": {"lcsc": "C2", "model": "LED-B", "stock": 500},
             }),
             _FakeRetail(by_lcsc={"C1": {"stock": 0, "min_buy": 5}}))
    _install_manifests(monkeypatch, stale_manifest, fresh_manifest)
    part = _part(ref="D1", mpn="LED-A", symbol="led-a:LED_0603_1608Metric",
                 footprint="led-a:LED_0603_1608Metric")
    bom = _bom(part)

    bad, warns = _resolve_bom_mpn_sourcing(bom, tmp_path, named_parts=("SOME-OTHER-PART",))

    assert bad == []
    assert "takes its place (defaulted)" in warns[0]
    assert (part.symbol, part.footprint) == (fresh.symbol, fresh.footprint)
    assert part.value == "led-b"
    assert part.mpn == "LED-B"  # alternative was not among the input part's bundle prefixes
    assert part.lcsc == "C2"
    assert bom.substitutions and bom.substitutions[0].got == "led-b"


def test_a_brief_named_part_is_never_swapped(tmp_path, monkeypatch):
    """The brief names the part, so it stays: the owner may have stock or a second source."""
    from kicraft.design import part_identity, sourcing_policy

    stale = part_identity.ReviewedPart(
        identity="led-a", family="led-0603", package="0603 LED",
        bundle="led-a", symbol="led-a:LED_0603_1608Metric",
        footprint="led-a:LED_0603_1608Metric", contacts=("1", "2"),
        physical_features=frozenset({"led-0603"}), lcsc="C1",
    )
    fresh = part_identity.ReviewedPart(
        identity="led-b", family="led-0603", package="0603 LED",
        bundle="led-b", symbol="led-b:LED_0603_1608Metric",
        footprint="led-b:LED_0603_1608Metric", contacts=("1", "2"),
        physical_features=frozenset({"led-0603"}), lcsc="C2",
    )
    monkeypatch.setattr(part_identity, "reviewed_inventory", lambda: (stale, fresh))
    monkeypatch.setattr(part_identity, "reviewed_part", lambda name: stale)
    monkeypatch.setattr(
        part_identity, "physical_inventory_record", lambda **kwargs: stale
    )
    monkeypatch.setattr(sourcing_policy, "swap_candidates", lambda *a, **k: (fresh,))

    stale_manifest = SimpleNamespace(name="led-a", mpn="LED-A", sourcing={"lcsc": "C1"})

    _install(monkeypatch,
             _FakeCatalog(by_lcsc={"C1": {"lcsc": "C1", "model": "LED-A", "stock": 500}}),
             _FakeRetail(by_lcsc={"C1": {"stock": 0, "min_buy": 5}}))
    _install_manifests(monkeypatch, stale_manifest)
    part = _part(ref="D1", mpn="LED-A", symbol="led-a:LED_0603_1608Metric",
                 footprint="led-a:LED_0603_1608Metric")
    bom = _bom(part)

    bad, warns = _resolve_bom_mpn_sourcing(bom, tmp_path, named_parts=("LED-A",))

    assert bad == []
    assert part.symbol == "led-a:LED_0603_1608Metric"
    assert bom.substitutions == []
    assert "the brief names this part" in warns[0]


def test_explicit_pin_low_retail_but_orderable_passes(tmp_path, monkeypatch):
    # Veto threshold is the listing's own min buy, not the picky floor: a
    # deliberately chosen niche part with 40 sellable units is orderable.
    _install(monkeypatch,
             _FakeCatalog(by_lcsc={
                 "C77": {"lcsc": "C77", "model": "NICHE-IC", "stock": 9000}}),
             _FakeRetail(by_lcsc={"C77": {"stock": 40, "min_buy": 1}}))
    p = _part(ref="U3", mpn=None, note="LCSC C77")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])


@pytest.mark.parametrize("retail_stock", [56, 0])
def test_reviewed_attiny1604_uses_its_exact_listing_and_actual_minimum_buy(
    tmp_path, monkeypatch, retail_stock,
):
    from kicraft.design.models import RecipeSelection
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.recipes.registry import expand_recipe

    monkeypatch.setenv("KICRAFT_BOM_STOCK_FLOOR", "100")
    monkeypatch.setenv("KICRAFT_BOM_RETAIL_STOCK_FLOOR", "100")
    expanded = expand_recipe(RecipeSelection(
        recipe="attiny1604-ssn-minimal@2", instance="controller",
        requirement_ids=["controller"], sheets={"mcu": "A"},
        port_bindings={"vdd": "+3V3", "gnd": "GND"},
    ))
    mcu = next(p for p in expanded.parts if p.recipe_role == "mcu")
    reviewed = reviewed_part(mcu.mpn)
    cid = reviewed.lcsc
    listing = {"lcsc": cid, "model": mcu.mpn, "brand": "Microchip", "stock": 159}
    _install(monkeypatch, _FakeCatalog(by_mpn={mcu.mpn: [listing]}, by_lcsc={cid: listing}),
             _FakeRetail(by_lcsc={cid: {"stock": retail_stock, "min_buy": 1}}))
    receipt = []
    bad, warnings = _resolve_bom_mpn_sourcing(
        _bom(mcu), tmp_path, named_parts=(mcu.mpn,), receipt=receipt,
    )
    if retail_stock:
        assert (bad, warnings) == ([], [])
        (witness,) = receipt
        assert (mcu.lcsc, witness["assembly_stock"], witness["retail_stock"],
                witness["verdict"]) == (cid, 159, retail_stock, "pass")
    else:
        assert not any(row["verdict"] == "pass" for row in receipt)
        assert any("0 available, min buy 1" in warning for warning in warnings)


@pytest.mark.parametrize("dielectric", ["X7R", "X5R"])
@pytest.mark.parametrize("recipe", ["ylptec-k7803m-1000r3@3", "k7803m-3v3-reverse-blocked@3"])
def test_k7803_production_capacitor_must_match_stocked_reviewed_listing(
    tmp_path, monkeypatch, recipe, dielectric,
):
    from kicraft.design.models import RecipeSelection
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.recipes.registry import expand_recipe

    expanded = expand_recipe(RecipeSelection(
        recipe=recipe, instance="logic", sheets={"power": "A"},
        requirement_ids=["logic"],
        port_bindings={"input": "VIN18", "output": "+3V3", "gnd": "GND"},
    ))
    capacitor = next(part for part in expanded.parts if part.recipe_role == "input_cap")
    record = reviewed_part(capacitor.mpn)
    listing = {
        "lcsc": record.lcsc, "model": capacitor.mpn, "stock": 336, "package": "1206",
        "description": f"10uF 50V {dielectric} ±10% 1206 Multilayer Ceramic Capacitors",
    }
    _install(monkeypatch, _FakeCatalog(by_lcsc={record.lcsc: listing}),
             _FakeRetail(by_lcsc={record.lcsc: {"stock": 2845, "min_buy": 1}}))
    receipt = []
    bad, warnings = _resolve_bom_mpn_sourcing(_bom(capacitor), tmp_path, receipt=receipt)
    if dielectric == "X7R":
        assert (bad, warnings) == ([], [])
        assert capacitor.lcsc == "C913957"
        assert receipt[0]["verdict"] == "pass"
    else:
        assert any("specified ratings" in error for error in bad)
        assert not receipt


def test_mpn_walk_skips_retail_dry_variant_to_next_in_stock(tmp_path, monkeypatch):
    _install(monkeypatch,
             _FakeCatalog(by_mpn={"SS34": [
                 {"lcsc": "C407539", "model": "SS34F", "stock": 900_000},
                 {"lcsc": "C8678", "model": "SS34", "stock": 800_000}]}),
             _FakeRetail(by_lcsc={"C407539": {"stock": 0, "min_buy": 1}}))
    p = _part()
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C8678"  # dry SS34F skipped, not bounced


def test_mpn_walk_exhausted_is_an_offender_enumerating_tries(tmp_path, monkeypatch):
    # SS34F clears the JLC floor but is retail-dry; SS34 (C8678) is below the
    # 100-unit JLC floor — so neither variant is orderable and the walk is
    # exhausted into an offender.
    _install(monkeypatch,
             _FakeCatalog(by_mpn={"SS34": [
                 {"lcsc": "C407539", "model": "SS34F", "stock": 900_000},
                 {"lcsc": "C8678", "model": "SS34", "stock": 50}]}),
             _FakeRetail(by_lcsc={"C407539": {"stock": 0, "min_buy": 1}}))
    p = _part()
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "no orderable variant" in bad[0]
    assert "SS34F" in bad[0] and "retail stock 0" in bad[0]
    assert "SS34 (C8678) JLC stock 50" in bad[0]
    assert p.sourcing_note is None

def test_mpn_walk_exhausted_suggests_orderable_keyword_alternative(tmp_path, monkeypatch):
    keyword = "CR2032 COIN CELL HOLDER 103"
    _install(
        monkeypatch,
        _FakeCatalog(
            by_mpn={
                "KEYSTONE 3034": [
                    {"lcsc": "C901", "model": "KEYSTONE 3034", "stock": 900_000}
                ],
                keyword: [
                    {"lcsc": "C902", "model": "BS-08-B2AA005", "stock": 3_000}
                ],
            }
        ),
        _FakeRetail(by_lcsc={"C901": {"stock": 0, "min_buy": 1}}),
    )
    holder = _part(
        ref="BT1",
        mpn="Keystone 3034",
        symbol="Device:Battery_Cell",
        footprint="Battery:BatteryHolder_Keystone_103_1x20mm",
    )
    holder.value = "CR2032 coin cell holder"

    bad, _warns = _resolve_bom_mpn_sourcing(_bom(holder), tmp_path)

    assert len(bad) == 1
    assert "in-stock alternates" in bad[0]
    assert "C902" in bad[0]


def test_kw_walk_picks_next_candidate_when_basic_is_retail_dry(tmp_path, monkeypatch):
    _install(monkeypatch,
             _kw_catalog("1k 0603", [
                 {"lcsc": "C100001", "model": "CHURN", "stock": 2_000_000,
                  "package": "0603", "type": "Extended"},
                 {"lcsc": "C100002", "model": "0603WAF1001T5E", "stock": 900_000,
                  "package": "0603", "type": "Basic"}]),
             _FakeRetail(by_lcsc={"C100002": {"stock": 0, "min_buy": 100}}))
    p = _part(ref="R2", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "1k"
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C100001"  # Basic preferred but dry → next


def test_kw_walk_exhausted_is_offender_not_blank(tmp_path, monkeypatch):
    retail = _FakeRetail(default_stock=0)  # everything dry at retail
    _install(monkeypatch,
             _kw_catalog("1k 0603", [
                 {"lcsc": "CBAS", "model": "0603WAF1001T5E", "stock": 900_000,
                  "package": "0603", "type": "Basic"}]),
             retail)
    p = _part(ref="R2", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "1k"
    bad, warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "R2" in bad[0] and "retail-dry" in bad[0]
    assert warns == []
    assert p.sourcing_note is None


def test_kw_walk_respects_the_live_check_cap(tmp_path, monkeypatch):
    rows = [{"lcsc": f"C{i}", "model": f"R{i}", "stock": 1_000_000,
             "package": "0603", "type": "Extended"} for i in range(10)]
    retail = _FakeRetail(default_stock=0)  # all dry → full walk
    _install(monkeypatch, _kw_catalog("1k 0603", rows), retail)
    p = _part(ref="R2", mpn=None, symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    p.value = "1k"
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and p.sourcing_note is None
    assert len(retail.calls) == cli_app._RETAIL_WALK_CAP_KW


def test_retail_outage_fails_open_with_a_warning(tmp_path, monkeypatch):
    _install(monkeypatch,
             _FakeCatalog(by_mpn={
                 "SS34": [{"lcsc": "C8678", "model": "SS34", "stock": 3_941_831}]}),
             _FakeRetail(up=False))
    p = _part()
    bad, warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert bad == []
    assert p.sourcing_note == "LCSC C8678"  # accepted, not bounced
    assert len(warns) == 1 and "unverified" in warns[0] and "C8678" in warns[0]


def test_retail_disabled_makes_zero_live_calls_and_no_warnings(
        tmp_path, monkeypatch):
    retail = _FakeRetail(on=False, default_stock=0)  # would be dry if consulted
    _install(monkeypatch,
             _FakeCatalog(by_mpn={
                 "SS34": [{"lcsc": "C8678", "model": "SS34", "stock": 3_941_831}]}),
             retail)
    p = _part()
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])
    assert p.sourcing_note == "LCSC C8678"
    assert retail.calls == []


def test_stale_dump_age_emits_a_warning(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog(by_mpn={
        "SS34": [{"lcsc": "C8678", "model": "SS34", "stock": 3_941_831}]},
        age=21.0))
    bad, warns = _resolve_bom_mpn_sourcing(_bom(_part()), tmp_path)
    assert bad == []
    assert any("21 days old" in w and "jlcparts-update" in w for w in warns)


# ------------------------------------------------- §9.28 array-on-passive

def test_array_lcsc_on_single_resistor_is_an_offender(tmp_path, monkeypatch):
    # §9.28: an 8-pin 0603x4 resistor array (C29718) on a 2-pad R_0603
    # footprint can never land — fewer pads than pins.
    _install(monkeypatch, _FakeCatalog(by_lcsc={
        "C29718": {"lcsc": "C29718", "package": "0603x4", "joints": 8,
                   "stock": 826216, "description": "10kΩ 4 RES ARRAY 0603x4"}}))
    p = _part(ref="R1", mpn=None, note="LCSC C29718", symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    bad = _check_passive_array_mismatch(_bom(p), tmp_path)
    assert len(bad) == 1
    assert "C29718" in bad[0] and "array" in bad[0]


def test_single_resistor_lcsc_passes(tmp_path, monkeypatch):
    # A genuine 2-joint 0603 resistor on R_0603 is not an array — no offender.
    _install(monkeypatch, _FakeCatalog(by_lcsc={
        "C25804": {"lcsc": "C25804", "package": "0603", "joints": 2,
                   "stock": 1000}}))
    p = _part(ref="R1", mpn=None, note="LCSC C25804", symbol="Device:R",
              footprint="Resistor_SMD:R_0603_1608Metric")
    assert _check_passive_array_mismatch(_bom(p), tmp_path) == []


# --------------------------------------- §9.26 walk vs arrays / wrong values
# KC-8XZS9Q: the tier-4 keyword walk auto-pinned the Basic 0603x4 resistor
# array C29718 for a generic "10k 0603" — §9.28 then rejected the pipeline's
# own pin, an unwinnable retry loop. The walk (kw AND MPN-family tiers) must
# never offer a multi-element array, or a wrong-value substring match
# ("10k" inside "510kΩ"), to a single 2-pad passive.

def _kw_row(lcsc, model, typ, stock, desc, joints=2, package="0603"):
    return {"lcsc": lcsc, "model": model, "brand": None, "package": package,
            "stock": stock, "joints": joints, "type": typ, "price": 0.001,
            "description": desc}


# The real "10k 0603" catalog top rows (stock-ordered), abridged.
_KW_10K_0603 = [
    _kw_row("C2930027", "FRC0603J103", "Extended", 2_042_275,
            "100mW 10kΩ 75V Thick Film Resistor ±5% 0603 Chip Resistor"),
    _kw_row("C2907178", "FRC0603J514", "Extended", 1_373_394,
            "100mW 510kΩ 75V Thick Film Resistor ±5% 0603 Chip Resistor"),
    _kw_row("C5126214", "FRH0603B1002TS", "Extended", 979_259,
            "100mW 10kΩ 75V Thick Film Resistor ±0.1% 0603 Chip Resistor"),
    _kw_row("C29718", "4D03WGJ0103T5E", "Basic", 826_216,
            "10kΩ 4 62.5mW 8 ±5% 0603x4 Resistor Networks, Arrays",
            joints=8, package="0603x4"),
    _kw_row("C23192", "0603WAF5103T5E", "Basic", 419_842,
            "100mW 510kΩ 75V Thick Film Resistor ±1% 0603 Chip Resistor"),
]


def _generic_10k(ref="R1"):
    return BomPart(ref=ref, value="10k", symbol="Device:R",
                   footprint="Resistor_SMD:R_0603_1608Metric", sheet="A")


def test_kw_walk_pins_a_true_single_never_the_array_or_a_wrong_value(
        tmp_path, monkeypatch):
    # Basic-first ranking would try C29718 (array) then C23192 (510kΩ) —
    # both ineligible. First true single C2930027 is retail-dry, so the
    # walk must land on C5126214, and §9.28 must agree with the pin.
    retail = _FakeRetail(by_lcsc={"C2930027": {"stock": 0}})
    _install(monkeypatch, _FakeCatalog(
        by_mpn={"10K 0603": _KW_10K_0603},
        by_lcsc={"C5126214": {"lcsc": "C5126214", "package": "0603",
                              "joints": 2, "stock": 979_259}}), retail)
    p = _generic_10k()
    bad, warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert (bad, warns) == ([], [])
    assert p.sourcing_note == "LCSC C5126214"
    # ineligible rows never even reached a retail check
    assert retail.calls == ["C2930027", "C5126214"]
    assert _check_passive_array_mismatch(_bom(p), tmp_path) == []


def test_kw_walk_all_matches_ineligible_is_offender(tmp_path, monkeypatch):
    # An array and a wrong-value row cannot satisfy an assembled resistor.
    _install(monkeypatch, _FakeCatalog(
        by_mpn={"10K 0603": [_KW_10K_0603[3], _KW_10K_0603[4]]}))
    p = _generic_10k()
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "R1" in bad[0]
    assert p.sourcing_note is None


def test_zero_ohm_selection_requires_single_exact_package_and_receipt(tmp_path, monkeypatch):
    rows = [
        _kw_row("C10", "RC0603FR-0710RL", "Basic", 5000, "10Ω 0603 Chip Resistor"),
        _kw_row("C11", "ARRAY0R", "Basic", 5000, "0Ω array", joints=8, package="0603x4"),
        _kw_row("C12", "OTHER0R", "Basic", 5000, "0Ω", package="0805"),
        _kw_row("C13", "LOW0R", "Basic", 1, "0Ω"),
        _kw_row("C95177", "RC0603JR-070RL", "Extended", 5000, "0Ω 0603 Chip Resistor"),
    ]
    retail = _FakeRetail()
    _install(monkeypatch, _kw_catalog("0R 0603", rows), retail)
    p = _generic_10k()
    p.value = "0R"
    receipt = []
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path, receipt) == ([], [])
    assert p.sourcing_note == "LCSC C95177"
    assert retail.calls == ["C95177"]
    assert len(receipt) == 1
    assert receipt[0]["ref"] == "R1" and receipt[0]["exact_lcsc"] == "C95177"
    assert receipt[0]["catalog_mpn"] == "RC0603JR-070RL"


def test_relaxed_search_does_not_waive_voltage_or_dielectric(tmp_path, monkeypatch):
    rows = [
        _kw_row("C1", "LOW", "Basic", 5000, "0.1uF 10V X7R"),
        _kw_row("C2", "WRONG", "Basic", 5000, "0.1uF 50V Y5V"),
        _kw_row("C3", "GOOD", "Extended", 5000, "0.1uF 50V X7R"),
    ]
    _install(monkeypatch, _kw_catalog("0.1uF 0603", rows))
    p = _part(ref="C1", mpn=None, symbol="Device:C",
              footprint="Capacitor_SMD:C_0603_1608Metric")
    p.value = "0.1uF 25V X7R"
    receipt = []
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path, receipt) == ([], [])
    assert p.sourcing_note == "LCSC C3" and receipt[0]["exact_lcsc"] == "C3"


def test_nonassembled_chip_passive_is_not_procured(tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog())
    p = _generic_10k()
    p.assembly = False
    receipt = []
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path, receipt) == ([], [])
    assert p.sourcing_note is None
    assert receipt == [{"ref": "R1", "verdict": "excluded_not_assembled"}]


def test_assembled_chip_requires_catalog_and_retail_evidence(tmp_path, monkeypatch):
    p = _generic_10k()
    _install(monkeypatch, _FakeCatalog(up=False))
    bad, _ = _resolve_bom_mpn_sourcing(_bom(p), tmp_path, [])
    assert len(bad) == 1 and "catalog unavailable" in bad[0]

    row = _kw_row("C25804", "0603WAF1002T5E", "Basic", 5000, "10kΩ 0603")
    _install(monkeypatch, _kw_catalog("10k 0603", [row]), _FakeRetail(on=False))
    receipt = []
    bad, _ = _resolve_bom_mpn_sourcing(_bom(p), tmp_path, receipt)
    assert len(bad) == 1 and "retail orderability" in bad[0]
    assert receipt[0]["exact_lcsc"] == "C25804"
    assert receipt[0]["verdict"] == "unverified"


def test_kw_walk_array_footprint_may_pin_an_array_part(tmp_path, monkeypatch):
    # A genuine resistor-array footprint is NOT a single passive: the array
    # part stays eligible (no over-filtering).
    _install(monkeypatch, _FakeCatalog(by_mpn={"10K": [_KW_10K_0603[3]]}))
    p = BomPart(ref="RN1", value="10k", symbol="Device:R_Network04",
                footprint="Resistor_SMD:R_Array_Convex_4x0603", sheet="A")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert bad == []
    assert p.sourcing_note == "LCSC C29718"


def test_mpn_family_walk_skips_array_sibling_on_single_passive(
        tmp_path, monkeypatch):
    # Family-prefix broadening must not swap a single passive for its
    # better-stocked array sibling.
    _install(monkeypatch, _FakeCatalog(by_mpn={"YC164": [
        _kw_row("C110924", "YC164-FR-0710KL", "Extended", 5_000_000,
                "10kΩ x4 RES ARRAY 0603x4", joints=8, package="0603x4"),
        _kw_row("C98220", "YC164S", "Extended", 2_000_000,
                "100mW 10kΩ 0603 Chip Resistor"),
    ]}))
    p = BomPart(ref="R1", value="10k", symbol="Device:R", mpn="YC164",
                footprint="Resistor_SMD:R_0603_1608Metric", sheet="A")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert bad == []
    assert p.sourcing_note == "LCSC C98220"


def test_mpn_only_array_variants_is_an_offender_that_says_why(
        tmp_path, monkeypatch):
    _install(monkeypatch, _FakeCatalog(by_mpn={"YC164": [
        _kw_row("C110924", "YC164-FR-0710KL", "Extended", 5_000_000,
                "10kΩ x4 RES ARRAY 0603x4", joints=8, package="0603x4"),
    ]}))
    p = BomPart(ref="R1", value="10k", symbol="Device:R", mpn="YC164",
                footprint="Resistor_SMD:R_0603_1608Metric", sheet="A")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "multi-element array" in bad[0]
    assert p.sourcing_note is None


# ------------------------------------- §9.26 identity cross-check (KC-9EZE3S)
# A pinned C# that is real and in stock can still be the WRONG PART: KC-9EZE3S
# shipped "fab-ready" with RV1 (trimmer symbol, 3296W THT footprint) pinned to
# C852472 — a 100k 0402 chip resistor (the value matched, the category didn't)
# — and vertical Amphenol BNC footprints pinned to an elbow BNC. The gate must
# compare what the catalog says the part IS against what the BOM claims.

_RV1_CHIP_RESISTOR = _kw_row(
    "C852472", "RT0402BRD07100KL", "Extended", 470_011,
    "-55℃~+155℃ 100kΩ 50V 62.5mW Thin Film Resistor ±0.1% 0402 "
    "Chip Resistor - Surface Mount ROHS", package="0402")

_ELBOW_BNC = _kw_row(
    "C2837587", "KH-BNC50-3511", "Extended", 8_954,
    "-55℃~+155℃ 1 3GHz 50Ω 9.5mm BNC Board Side Elbow Inner Bore 插件 "
    "Coaxial Connectors (RF) ROHS", package="插件")

_REAL_3296W_TRIMMER = _kw_row(
    "C5501675", "3296W-1-104", "Extended", 60_000,
    "100kΩ ±10% 3296W Trimmer Potentiometer Through Hole ROHS",
    package="插件", joints=3)


def test_chip_resistor_pinned_to_trimmer_footprint_is_an_offender(
        tmp_path, monkeypatch):
    # The KC-9EZE3S RV1: identity conflict must bounce even though the part
    # is real, floor-clearing, and retail-stocked.
    _install(monkeypatch, _FakeCatalog(by_lcsc={"C852472": _RV1_CHIP_RESISTOR}))
    p = _part(ref="RV1", mpn="", note="LCSC C852472",
              symbol="Device:R_Potentiometer_Trim",
              footprint="Potentiometer_THT:Potentiometer_Bourns_3296W_Vertical")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1
    assert "C852472" in bad[0]
    assert "fixed resistor" in bad[0] or "chip package" in bad[0]


def test_elbow_bnc_pinned_to_vertical_footprint_is_an_offender(
        tmp_path, monkeypatch):
    # The KC-9EZE3S J1/J2: a right-angle part cannot mount on the vertical
    # Amphenol footprint the BOM chose.
    _install(monkeypatch, _FakeCatalog(by_lcsc={"C2837587": _ELBOW_BNC}))
    p = _part(ref="J1", mpn="", note="LCSC C2837587",
              symbol="Connector:Conn_Coaxial",
              footprint="Connector_Coaxial:BNC_Amphenol_031-5539_Vertical")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1
    assert "C2837587" in bad[0] and "elbow" in bad[0].lower()


def test_matching_trimmer_pin_passes_identity(tmp_path, monkeypatch):
    # The pick the model was actually offered (Bourns 3296W-1-104): same
    # footprint, matching part — no offender.
    _install(monkeypatch,
             _FakeCatalog(by_lcsc={"C5501675": _REAL_3296W_TRIMMER}))
    p = _part(ref="RV1", mpn="", note="LCSC C5501675",
              symbol="Device:R_Potentiometer_Trim",
              footprint="Potentiometer_THT:Potentiometer_Bourns_3296W_Vertical")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])


def test_tht_pinheader_with_tht_package_passes_identity(tmp_path, monkeypatch):
    # "Vertical" in a footprint name must only conflict with an explicit
    # elbow/right-angle catalog description — a plain THT part is fine.
    row = _kw_row("C124375", "PZ254V-11-40P", "Extended", 500_000,
                  "2.54mm 1x40P male pin header Through Hole ROHS",
                  package="插件", joints=40)
    _install(monkeypatch, _FakeCatalog(by_lcsc={"C124375": row}))
    p = _part(ref="J3", mpn="", note="LCSC C124375",
              symbol="Connector_Generic:Conn_01x40",
              footprint=("Connector_PinHeader_2.54mm:"
                         "PinHeader_1x40_P2.54mm_Vertical"))
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])


def test_bundle_footprint_is_exempt_from_identity_heuristics(
        tmp_path, monkeypatch):
    # A curated bundle's footprint is drawn for its own part; bundle naming
    # (e.g. 'ANT-TH_KH-BNC50-3511') doesn't follow stock conventions, so the
    # heuristics must not read it. Same elbow part, bundle footprint: passes.
    manifest = SimpleNamespace(name="bnc-pcb-jack", sourcing={"lcsc": "C2837587"})

    _install(monkeypatch, _FakeCatalog(by_lcsc={"C2837587": _ELBOW_BNC}))
    _install_manifests(monkeypatch, manifest)
    p = _part(ref="J1", mpn="", note="LCSC C2837587",
              symbol="bnc-pcb-jack:KH-BNC50-3511",
              footprint="bnc-pcb-jack:ANT-TH_KH-BNC50-3511")
    assert _resolve_bom_mpn_sourcing(_bom(p), tmp_path) == ([], [])


def test_identity_conflict_outranks_stock_verdicts(tmp_path, monkeypatch):
    # A wrong part must bounce AS a wrong part, not as a stock problem —
    # here the wrong part is also below the JLC floor, and the identity
    # message must win (the stock message would send the model hunting for
    # a better-stocked wrong part).
    row = dict(_RV1_CHIP_RESISTOR, stock=3)
    _install(monkeypatch, _FakeCatalog(by_lcsc={"C852472": row}))
    p = _part(ref="RV1", mpn="", note="LCSC C852472",
              symbol="Device:R_Potentiometer_Trim",
              footprint="Potentiometer_THT:Potentiometer_Bourns_3296W_Vertical")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(p), tmp_path)
    assert len(bad) == 1 and "drawn for" in bad[0]


# ------------------------------------------------ reviewed button compatibility
# The stock SW_Push/TL3342 pair is a reviewed physical interface, not a generic
# two-terminal placeholder.  C2830235 is a resettable fuse and C3655801 is a
# VQFN-24 motor driver; neither may ever be pinned to a button BOM row.
_TL3342_FOOTPRINT = "Button_Switch_SMD:SW_SPST_TL3342"


def _button_part(ref="SW1", mpn=None, note=None, value="RESET"):
    return BomPart(
        ref=ref,
        value=value,
        symbol="Switch:SW_Push",
        footprint=_TL3342_FOOTPRINT,
        sheet="MCU",
        mpn=mpn,
        sourcing_note=note,
    )


def _button_row(lcsc, model, *, brand="E-Switch", joints=4, description="SMD tactile switch"):
    return {
        "lcsc": lcsc,
        "model": model,
        "brand": brand,
        "package": "SMD-4P5.2x5.2",
        "stock": 445,
        "joints": joints,
        "type": "Basic",
        "description": description,
    }


@pytest.mark.parametrize(
    ("lcsc", "row"),
    [
        (
            "C2830235",
            _button_row(
                "C2830235",
                "JK-nSMD005",
                brand="JK",
                joints=2,
                description="60V resettable fuse",
            ),
        ),
        (
            "C3655801",
            _button_row(
                "C3655801",
                "DRV8300DRGER",
                brand="Texas Instruments",
                joints=24,
                description="motor driver VQFN-24",
            ),
        ),
    ],
)
def test_prebound_non_button_lcsc_is_rejected_for_reviewed_button_pair(
    tmp_path, monkeypatch, lcsc, row
):
    _install(monkeypatch, _FakeCatalog(by_lcsc={lcsc: row}))
    bad, _warns = _resolve_bom_mpn_sourcing(
        _bom(_button_part(note=f"LCSC {lcsc}")), tmp_path
    )
    assert len(bad) == 1
    assert lcsc in bad[0]
    assert "reviewed" in bad[0]


def test_exact_mpn_walk_rejects_incompatible_button_variant(tmp_path, monkeypatch):
    # A prefix/family search can return another TL3342-labelled item.  Physical
    # compatibility, not string similarity, decides whether it can land here.
    wrong = _button_row(
        "C3655801",
        "TL3342-DRV",
        brand="Texas Instruments",
        joints=24,
        description="motor driver VQFN-24",
    )
    _install(monkeypatch, _FakeCatalog(by_mpn={"TL3342": [wrong]}))
    part = _button_part(mpn="TL3342")
    bad, _warns = _resolve_bom_mpn_sourcing(_bom(part), tmp_path)
    assert len(bad) == 1
    assert "incompatible" in bad[0]
    assert part.sourcing_note is None


def test_keyword_button_walk_filters_wrong_class_before_cache_or_retail(
    tmp_path, monkeypatch
):
    fuse = _button_row(
        "C2830235",
        "JK-nSMD005",
        brand="JK",
        joints=2,
        description="60V resettable fuse",
    )
    motor_driver = _button_row(
        "C3655801",
        "DRV8300DRGER",
        brand="Texas Instruments",
        joints=24,
        description="motor driver VQFN-24",
    )
    good = _button_row("C2886894", "TL3342F260QG")
    retail = _FakeRetail()
    _install(
        monkeypatch,
        _FakeCatalog(by_mpn={"TL3342F260QG": [fuse, motor_driver, good]}),
        retail,
    )
    reset = _button_part(ref="SW1")
    boot = _button_part(ref="SW2", value="BOOT")
    assert _resolve_bom_mpn_sourcing(_bom(reset, boot), tmp_path) == ([], [])
    assert reset.sourcing_note == boot.sourcing_note == "LCSC C2886894"
    assert retail.calls == ["C2886894"]


def test_matching_button_records_catalog_brand_in_passing_receipt(tmp_path, monkeypatch):
    good = _button_row("C2886894", "TL3342F260QG", brand="E-Switch")
    _install(monkeypatch, _FakeCatalog(by_mpn={"TL3342F260QG": [good]}))
    receipt: list[dict] = []
    part = _button_part(mpn="TL3342F260QG")
    assert _resolve_bom_mpn_sourcing(_bom(part), tmp_path, receipt) == ([], [])
    assert part.sourcing_note == "LCSC C2886894"
    assert receipt == [
        {
            "ref": "SW1",
            "exact_lcsc": "C2886894",
            "catalog_mpn": "TL3342F260QG",
            "manufacturer": "E-Switch",
            "package": "SMD-4P5.2x5.2",
            "description": "SMD tactile switch",
            "assembly_stock": 445,
            "retail_stock": 1_000_000,
            "retail_min_buy": 1,
            "retail_checked_at": "t",
            "retail_status": "ok",
            "picky_selection": True,
            "verdict": "pass",
        }
    ]


@pytest.mark.parametrize(
    ("part", "candidate"),
    [
        (
            BomPart(
                ref="R1",
                value="1k",
                symbol="Device:R",
                footprint="Resistor_SMD:R_0603_1608Metric",
                sheet="A",
                mpn="UNREVIEWED-R-0603",
            ),
            _kw_row(
                "C100003",
                "UNREVIEWED-R-0603",
                "Basic",
                2_000,
                "1k 0603 thick film resistor",
            ),
        ),
        (
            BomPart(
                ref="C1",
                value="100nF",
                symbol="Device:C",
                footprint="Capacitor_SMD:C_0603_1608Metric",
                sheet="A",
                mpn="UNREVIEWED-C-0603",
            ),
            _kw_row(
                "C100004",
                "UNREVIEWED-C-0603",
                "Basic",
                2_000,
                "100nF 0603 X7R capacitor",
            ),
        ),
    ],
)
def test_unreviewed_orderable_chip_passive_remains_sourceable(
    tmp_path, monkeypatch, part, candidate
):
    _install(monkeypatch, _FakeCatalog(by_mpn={part.mpn: [candidate]}))
    assert _resolve_bom_mpn_sourcing(_bom(part), tmp_path) == ([], [])
    assert part.sourcing_note == f"LCSC {candidate['lcsc']}"


@pytest.mark.parametrize(
    ("retail_code", "retail_model", "identified"),
    [
        ("C8404", "WJ126V-5.0-02P-14-00A", True),
        ("C8405", "WJ126V-5.0-02P-14-00A", False),
        ("C8404", "WJ126V-5.0-03P-14-00A", False),
    ],
)
def test_missing_manufacturer_requires_matching_retail_product_identity(
    tmp_path, monkeypatch, retail_code, retail_model, identified,
):
    from kicraft.design.part_identity import reviewed_part

    mpn = "WJ126V-5.0-02P-14-00A"
    record = reviewed_part(mpn)
    catalog = _FakeCatalog(by_lcsc={
        "C8404": {
            "lcsc": "C8404", "model": mpn, "brand": None,
            "stock": 5000, "package": "Through Hole,P=5mm",
            "description": "2P 5mm Screw Terminal",
        },
    })
    retail = _FakeRetail()
    monkeypatch.setattr(retail, "stock", lambda cid: {
        "lcsc": cid, "stock": 5000, "min_buy": 5,
        "product_code": retail_code, "product_model": retail_model,
        "manufacturer": "KANGNEX",
    })
    _install(monkeypatch, catalog, retail)
    receipts = []
    errors, _ = _resolve_bom_mpn_sourcing(
        _bom(_part(
            ref="J1", mpn=mpn, note="LCSC C8404",
            symbol=record.symbol, footprint=record.footprint,
        )),
        tmp_path, receipts,
    )
    assert errors == []
    assert (receipts[0]["manufacturer"] == "KANGNEX") is identified
    if not identified:
        assert receipts[0]["manufacturer"] is None


@pytest.mark.parametrize("already_pinned", [False, True])
def test_real_bundle_missing_assembly_snapshot_keeps_exact_identity_without_inventing_stock(
    tmp_path, monkeypatch, already_pinned,
):
    retail = _FakeRetail(by_lcsc={"C9864": {
        "stock": 123, "product_code": "C9864", "product_model": "TPS5430DDAR",
        "manufacturer": "Texas Instruments",
    }})
    _install_bundle(monkeypatch, _FakeCatalog(), retail)
    part = _bundle_part()
    if already_pinned:
        part.sourcing_note = "LCSC C9864"
    bom = _bom(part)
    assert cli_app._unresolved_lcsc(bom, tmp_path) == []
    receipts = []
    bad, warnings = _resolve_bom_mpn_sourcing(bom, tmp_path, receipts)
    assert bad == []
    assert part.mpn == "TPS5430DDAR" and part.sourcing_note == "LCSC C9864"
    assert part.lcsc == "C9864"
    assert any("assembly stock is unverified" in warning for warning in warnings)
    assert receipts[0]["assembly_stock"] is None
    assert receipts[0]["retail_stock"] == 123
    assert receipts[0]["manufacturer"] == "Texas Instruments"
    assert receipts[0]["verdict"] == "unverified"


@pytest.mark.parametrize(
    ("product_code", "product_model", "available", "enabled"),
    [
        ("C9865", "TPS5430DDAR", True, True),
        ("C9864", "TPS5431DDAR", True, True),
        (None, None, True, True),
        ("C9864", "TPS5430DDAR", False, True),
        ("C9864", "TPS5430DDAR", True, False),
    ],
)
def test_catalog_missing_bundle_requires_matching_live_code_and_exact_mpn(
    tmp_path, monkeypatch, product_code, product_model, available, enabled,
):
    retail = _FakeRetail(
        by_lcsc={"C9864": {
            "stock": 1_000_000, "product_code": product_code, "product_model": product_model,
        }},
        up=available, on=enabled,
    )
    _install_bundle(monkeypatch, _FakeCatalog(), retail)
    bom = _bom(_bundle_part())
    assert cli_app._unresolved_lcsc(bom, tmp_path)
    bad, _ = _resolve_bom_mpn_sourcing(bom, tmp_path)
    assert bad
    assert bom.parts[0].sourcing_note is None


def test_live_identity_does_not_convert_a_stockout_into_orderability(tmp_path, monkeypatch):
    retail = _FakeRetail(by_lcsc={"C9864": {
        "stock": 0, "product_code": "C9864", "product_model": "TPS5430DDAR",
    }})
    _install_bundle(monkeypatch, _FakeCatalog(), retail)
    bom = _bom(_bundle_part())
    assert cli_app._unresolved_lcsc(bom, tmp_path) == []
    receipts = []
    bad, warnings = _resolve_bom_mpn_sourcing(
        bom, tmp_path, receipts, named_parts=["TPS5430DDAR"],
    )
    assert bad == []  # Existing explicit-part stockout policy retains the real part.
    assert any("0 available" in warning for warning in warnings)
    assert any("0 available" in assumption for assumption in bom.assumptions)
    assert not any(row["verdict"] == "pass" for row in receipts)


def test_live_bundle_identity_does_not_authorize_a_different_bom_ordering_code(tmp_path, monkeypatch):
    retail = _FakeRetail(by_lcsc={"C9864": {
        "stock": 123, "product_code": "C9864", "product_model": "TPS5430DDAR",
    }})
    _install_bundle(monkeypatch, _FakeCatalog(), retail)
    part = _bundle_part()
    part.mpn = "TPS5431DDAR"
    bom = _bom(part)
    assert cli_app._unresolved_lcsc(bom, tmp_path)
    assert _resolve_bom_mpn_sourcing(bom, tmp_path)[0]


def test_lcsc_model_legacy_pin_and_strict_shape():
    from pydantic import ValidationError

    assert _part(note="LCSC C9864").lcsc == "C9864"
    with pytest.raises(ValidationError):
        BomPart(ref="U1", value="x", symbol="Device:R", footprint="Resistor_SMD:R_0603",
                sheet="A", lcsc="Cinvalid")


@pytest.mark.parametrize("source", ["typed", "note", "symbol", "footprint"])
def test_conflicting_catalog_identities_rejected(tmp_path, monkeypatch, source):
    _install_bundle(monkeypatch, _FakeCatalog(by_lcsc={
        "C9864": {"lcsc": "C9864", "model": "TPS5430DDAR", "stock": 10000},
        "C9999": {"lcsc": "C9999", "model": "OTHER", "stock": 10000},
    }))
    part = _bundle_part()
    part.lcsc = "C9864"
    part.sourcing_note = "LCSC C9864"
    if source == "typed":
        part.lcsc = "C9999"
    elif source == "note":
        part.sourcing_note = "LCSC C9999"
    else:
        other = SimpleNamespace(name="other", mpn="OTHER", sourcing={"lcsc": "C9999"})
        _install_manifests(monkeypatch, _Man(), other)
        if source == "symbol":
            part.symbol = "other:OTHER"
        else:
            part.footprint = "other:PACKAGE"
    bad, _ = _resolve_bom_mpn_sourcing(_bom(part), tmp_path)
    assert len(bad) == 1 and "conflicting LCSC identities" in bad[0]
