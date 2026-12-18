from __future__ import annotations

import json
import os
import sqlite3
import time

import pytest

from kicraft.design.models import BOM, BOMAccessory, BomPart
from kicraft.design.sourcing_policy import verify_bom_sourcing
from kicraft.parts_library import jlcparts, lcsc_retail
from kicraft.parts_library.inventory import AS_OF_ENV, InventoryContext


def _catalog(path, rows, timestamp):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE jlc_components (lcsc INTEGER PRIMARY KEY, mfr TEXT, package TEXT, "
            "manufacturer TEXT, library_type TEXT, stock INTEGER, price TEXT, description TEXT, "
            "joints INTEGER)"
        )
        conn.executemany(
            "INSERT INTO jlc_components VALUES (?,?,?,?,'expand',?,'1-:0.2',?,?)", rows
        )
    os.utime(path, (timestamp, timestamp))


def _reading(code, mpn, brand, timestamp, *, stock=1000, minimum=1):
    return {"schema_version": 1, "product_code": code, "product_model": mpn,
            "manufacturer": brand, "stock": stock, "min_buy": minimum, "ts": timestamp}


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    at = time.time() - 2_000
    monkeypatch.setenv(AS_OF_ENV, str(at))
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(tmp_path / "assembly.sqlite"))
    monkeypatch.setenv(lcsc_retail.ENV_PATH, str(tmp_path / "retail.json"))
    monkeypatch.setenv("KICRAFT_LCSC_RETAIL", "1")
    monkeypatch.setenv("KICRAFT_BOM_STOCK_FLOOR", "100")
    monkeypatch.setenv("KICRAFT_BOM_RETAIL_STOCK_FLOOR", "100")
    monkeypatch.setattr(lcsc_retail, "_fetch", lambda code: pytest.fail(f"network read: {code}"))
    return at


def test_exact_order_preserves_dry_match_without_family_widening(tmp_path, frozen):
    _catalog(jlcparts.db_path(), [(12, "A-101", "SMA", "A", 0, "Rectifier", 2),
                                  (13, "A-101F", "SMA", "A", 1000, "Rectifier", 2)], frozen - 10)
    with InventoryContext().session() as inventory:
        assert [(r["lcsc"], r["stock"]) for r in inventory.exact_models("a-101")] == [("C12", 0)]
        assert not inventory.exact_models("A-10")
        assert inventory.search("A-101")[0]["lcsc"] == "C13"


def test_frozen_pass_never_switches_assembly_dump_or_refreshes_retail(tmp_path, frozen):
    rows = [(12, "A-1", "SMA", "A", 101, "Rectifier", 2),
            (13, "B-2", "SMA", "B", 202, "Rectifier", 2)]
    _catalog(jlcparts.db_path(), rows, frozen - 120)
    replacement = tmp_path / "replacement.sqlite"
    _catalog(replacement, [(13, "B-2", "SMA", "B", 303, "Rectifier", 2)], frozen - 10)
    lcsc_retail.cache_path().write_text(json.dumps({
        "C12": _reading("C12", "A-1", "A", frozen - 20),
        "C13": _reading("C13", "B-2", "B", frozen + 1),
        "C14": _reading("C14", "B-3", "B", frozen - 901),
    }))
    with InventoryContext().session() as inventory:
        assert inventory.exact("C12").retail["product_model"] == "A-1"
        os.replace(replacement, jlcparts.db_path())
        assert inventory.lookup("C13")["stock"] == 202
        assert inventory.retail("C13") is None
        assert inventory.retail("C14") is None
        assert inventory.catalog_age_days == pytest.approx(120 / 86400)
    with InventoryContext().session() as inventory:
        assert inventory.lookup("C13")["stock"] == 303
        assert inventory.lookup("C12") is None


def test_new_live_pass_observes_cache_updates_without_mixing_existing_readings(tmp_path, monkeypatch):
    monkeypatch.setenv("KICRAFT_LLM_MODE", "live")
    monkeypatch.setenv("KICRAFT_LCSC_RETAIL", "1")
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(tmp_path / "unused.sqlite"))
    monkeypatch.setenv(lcsc_retail.ENV_PATH, str(tmp_path / "retail.json"))
    monkeypatch.delenv(AS_OF_ENV, raising=False)
    monkeypatch.setattr(lcsc_retail, "_fetch", lambda code: pytest.fail(f"network read: {code}"))
    now = time.time()
    records = {code: _reading(code, code, "A", now - 30) for code in ("C12", "C13")}
    lcsc_retail.cache_path().write_text(json.dumps(records))
    # The ordinary storefront client previously warmed a process cache that
    # would continue to shadow the newer record in the shared file.
    assert lcsc_retail.stock("C12")["stock"] == 1_000
    inventory = InventoryContext()
    with inventory.session():
        assert inventory.retail("C12")["stock"] == 1_000
        for code, old in records.items():
            lcsc_retail._save_disk(code, {**old, "ts": now - 10, "stock": 1_200})
        assert inventory.retail("C12")["stock"] == inventory.retail("C13")["stock"] == 1_000
    with inventory.session():
        assert inventory.retail("C12")["stock"] == inventory.retail("C13")["stock"] == 1_200
    assert lcsc_retail.stock("C12")["stock"] == 1_200


def test_retail_cache_serializes_read_merge_write_and_keeps_newer_observation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread

    monkeypatch.setenv(lcsc_retail.ENV_PATH, str(tmp_path / "retail.json"))
    monkeypatch.delenv(AS_OF_ENV, raising=False)
    first_read = Event()
    second_at_lock_or_done = Event()
    load = lcsc_retail._load_disk
    flock = lcsc_retail.fcntl.flock

    def load_then_pause_first_writer():
        data = load()
        if current_thread().name.endswith("_0"):
            first_read.set()
            assert second_at_lock_or_done.wait(5)
        return data

    def notify_and_lock(fd, operation):
        if current_thread().name.endswith("_1"):
            second_at_lock_or_done.set()
        return flock(fd, operation)

    monkeypatch.setattr(lcsc_retail, "_load_disk", load_then_pause_first_writer)
    monkeypatch.setattr(lcsc_retail.fcntl, "flock", notify_and_lock)
    now = time.time()
    first = _reading("C12", "A", "A", now - 20)
    second = _reading("C13", "B", "B", now - 10)

    def save_second():
        try:
            lcsc_retail._save_disk("C13", second)
        finally:
            # On the old unlocked path, writer two completed while writer
            # one was holding its stale copy of the cache.
            second_at_lock_or_done.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(lcsc_retail._save_disk, "C12", first)
        assert first_read.wait(5)
        b = pool.submit(save_second)
        a.result(timeout=5)
        b.result(timeout=5)

    older = {**second, "ts": now - 30, "stock": 600}
    lcsc_retail._save_disk("C13", older)
    assert lcsc_retail.read_cache() == {"C12": first, "C13": second}


def _parts():
    return BOM(parts=[
        BomPart(ref="R1", sheet="A", value="22R", symbol="Device:R",
                footprint="Resistor_SMD:R_0603_1608Metric", mpn="RC0603FR-0722RL"),
        BomPart(ref="D1", sheet="A", value="Rectifier", symbol="Device:D",
                footprint="Diode_SMD:D_SMA", mpn="NOVEL-71X"),
    ])


def _mixed_rows():
    return [(107701, "RC0603FR-0722RL", "0603", "YAGEO", 1_000, "22Ω 0603 resistor", 2),
            (5071, "NOVEL-71X", "SMA", "Example", 1_000, "Rectifier", 2)]


def test_mixed_graph_accepts_novel_exact_orders_but_checks_reviewed_manufacturers(tmp_path, frozen):
    _catalog(jlcparts.db_path(), _mixed_rows(), frozen - 120)
    stock = {"C107701": _reading("C107701", "RC0603FR-0722RL", "YAGEO", frozen),
             "C5071": _reading("C5071", "NOVEL-71X", "Example", frozen)}
    bom = _parts()
    before = bom.model_dump_json()
    result = verify_bom_sourcing(
        bom, None, tmp_path, strict={"R1"}, inventory=InventoryContext(cached_retail=stock)
    )
    assert not result.errors, result.errors
    assert bom.model_dump_json() == before
    assert {part.ref: part.lcsc for part in result.bom.parts} == {"R1": "C107701", "D1": "C5071"}
    assert {row["verdict"] for row in result.receipts} == {"pass"}
    stock["C107701"]["manufacturer"] = "Unverified brand"
    result = verify_bom_sourcing(
        bom, None, tmp_path, strict={"R1"}, inventory=InventoryContext(cached_retail=stock)
    )
    assert any("R1: unverified supplier identity" in error for error in result.errors)
    assert bom.model_dump_json() == before


def test_novel_selected_code_cannot_assert_a_different_mpn(tmp_path, frozen):
    _catalog(jlcparts.db_path(), _mixed_rows(), frozen - 120)
    bom = _parts()
    bom.parts = bom.parts[1:]
    bom.parts[0].lcsc = "C5071"
    bom.parts[0].mpn = "NOVEL-71"
    result = verify_bom_sourcing(bom, None, tmp_path, inventory=InventoryContext(cached_retail={}))
    assert any("NOVEL-71X" in error and "differs" in error for error in result.errors)
    assert bom.parts[0].mpn == "NOVEL-71" and bom.parts[0].lcsc == "C5071"


def test_strict_accessory_checks_total_quantity_across_owners(tmp_path, frozen):
    _catalog(jlcparts.db_path(), [*_mixed_rows(),
        (6680974, "SNT-100-BL-G", "Shunt", "Samtec", 1_000, "Shunt", 2),
    ], frozen - 120)
    stock = {"C107701": _reading("C107701", "RC0603FR-0722RL", "YAGEO", frozen),
             "C6680974": _reading("C6680974", "SNT-100-BL-G", "Samtec", frozen, stock=119)}
    first = _parts().parts[0]
    first.accessories = (BOMAccessory(mpn="SNT-100-BL-G", lcsc="C6680974", quantity=60),)
    second = first.model_copy(update={"ref": "R2"})
    bom = BOM(parts=[first, second])
    result = verify_bom_sourcing(
        bom, None, tmp_path, strict=True, inventory=InventoryContext(cached_retail=stock)
    )
    assert any("C6680974: insufficient stock for required accessory" in error for error in result.errors)
    stock["C6680974"]["stock"] = 120
    result = verify_bom_sourcing(
        bom, None, tmp_path, strict=True, inventory=InventoryContext(cached_retail=stock)
    )
    assert not result.errors, result.errors
    (receipt,) = [row for row in result.receipts if row.get("kind") == "accessory"]
    assert receipt["quantity"] == 120
    assert {owner["owner_ref"] for owner in receipt["owners"]} == {"R1", "R2"}
    from kicraft.eval.electrical_candidate import _sourcing_witness

    saved = bom.model_dump()
    proof = dict(parts=list(result.receipts), observations=result.stock,
                 policy=dict(jlc_floor=100, retail_automatic_floor=100))
    assert _sourcing_witness(saved, proof)
    receipt.pop('retail_stock')
    receipt.pop('retail_min_buy')
    assert _sourcing_witness(saved, proof)
    receipt['owners'][0]['owner_ref'] = 'missing'
    assert not _sourcing_witness(saved, proof)
    receipt['owners'][0]['owner_ref'] = 'R1'
    proof['observations']['C6680974'][1]['stock'] = 119
    assert not _sourcing_witness(saved, proof)