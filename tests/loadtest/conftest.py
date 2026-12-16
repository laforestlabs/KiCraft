from __future__ import annotations

import json
import sqlite3
import time

import pytest


@pytest.fixture
def reviewed_replay(tmp_path, monkeypatch):
    """Replay a witnessed interpretation against local supplier evidence only."""
    from kicraft.design.models import IntentSlot
    from kicraft.eval.electrical_baseline import inventory

    _, brief, facts, _, _ = next(inventory())
    intent = IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )
    transcript = {"stages": {"intent": json.dumps({
        **intent.model_dump(mode="json", exclude_none=True, exclude={"evidence"}),
        "project_stem": "REPLAY_RC",
        "questions": [],
    })}}

    orders = (
        (2837587, "KH-BNC50-3511", "Plugin", "Shenzhen Kinghelm Elec", None, None, 14497),
        (34846, "3296W-1-103LF", "SIP-3P,9.5x4.8mm", "BOURNS", "10kΩ 25 500mW ±10%", 3, 10341),
        (76626, "C2012C0G1H103JT000N", "0805", "TDK", "10nF 50V C0G ±5% 0805 MLCC", 2, 4447),
        (2167597, "C0805C103J5GACTU", "0805", "KEMET", None, None, 4),
    )
    db = tmp_path / "catalog.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE jlc_components (lcsc INTEGER PRIMARY KEY, mfr TEXT, package TEXT, "
            "manufacturer TEXT, description TEXT, joints INTEGER, library_type TEXT, stock INTEGER, "
            "price TEXT, attributes TEXT DEFAULT '{}', datasheet TEXT DEFAULT '')"
        )
        conn.executemany(
            "INSERT INTO jlc_components (lcsc,mfr,package,manufacturer,description,joints,stock,"
            "library_type) VALUES (?,?,?,?,?,?,?,'expand')", orders,
        )
        conn.execute(
            "UPDATE jlc_components SET attributes = ? WHERE lcsc = 76626",
            (json.dumps({
                "Capacitance": "10nF", "Temperature Coefficient": "C0G",
                "Tolerance": "±5%", "Voltage Rating": "50V",
            }),),
        )
    retail = tmp_path / "retail.json"
    observed = time.time()
    storefront = {
        2837587: ("kinghelm", 10186, 1),
        34846: ("BOURNS", 10301, 1),
        76626: ("TDK", 4440, 10),
        2167597: ("KEMET", 0, 5),
    }
    retail.write_text(json.dumps({
        f"C{code}": {
            "schema_version": 1, "ts": observed,
            "manufacturer": storefront[code][0], "stock": storefront[code][1],
            "min_buy": storefront[code][2], "product_code": f"C{code}", "product_model": mpn,
        }
        for code, mpn, *_ in orders
    }))
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db))
    monkeypatch.setenv("KICRAFT_LCSC_RETAIL_CACHE", str(retail))
    monkeypatch.setenv("KICRAFT_LCSC_RETAIL", "1")
    monkeypatch.setenv("KICRAFT_INVENTORY_AS_OF", str(observed))
    monkeypatch.setenv("KICRAFT_LLM_MODE", "replay")
    return brief, transcript
