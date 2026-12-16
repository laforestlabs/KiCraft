"""Bind reviewed assembly orders to dated JLCPCB product observations at refresh time."""
from __future__ import annotations

from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request

from .inventory import identity_key


def reviewed_codes():
    from kicraft.design.part_identity import reviewed_supplier_codes

    return reviewed_supplier_codes()


class UnlistedOrder(ValueError):
    """The supplier returned a product page with no listed component."""


def _detail(body: bytes, code: str) -> dict:
    # Product metadata and stock are repeated in separate Next.js payloads.
    # Parse the JSON only. Never evaluate scripts, join different codes, or use
    # recommendations, domestic inventory or presale limits as assembly stock.
    text = ''.join(json.loads(data)[1] for data in re.findall(
        r'self\.__next_f\.push\((\[1,.*?\])\)</script>', body.decode()))
    fields = ('componentCode', 'componentModelEn', 'componentBrandEn',
              'componentSpecificationEn', 'componentLibraryType', 'overseasStockCount')
    found = None
    for marker in re.finditer(r'"componentInfo":(?=\{)', text):
        info, _ = json.JSONDecoder().raw_decode(text[marker.end():])
        if info.get('componentCode') is None and info.get('componentModelEn') is None:
            raise UnlistedOrder(f'{code}: no public assembly listing')
        if info.get('componentCode') != code:
            raise ValueError(f'{code}: unexpected assembly order')
        if 'overseasStockCount' not in info:
            continue
        row = {key: info.get(key) for key in fields}
        if found is not None and found != row:
            raise ValueError(f'{code}: conflicting assembly details')
        found = row
    if found is None:
        raise ValueError(f'{code}: missing assembly observation')
    return found


def observe(code: str) -> dict:
    url = 'https://jlcpcb.com/partdetail/' + code
    with urllib.request.urlopen(url, timeout=12) as response:
        if response.status != 200:
            raise ValueError(f'{code}: incomplete assembly response')
        body = response.read(3_000_001)
        if len(body) > 3_000_000:
            raise ValueError(f'{code}: oversized assembly response')
        headers = response.headers
        age = max(0, int(headers.get('Age', '0')), int(headers.get('X-Cache-Age', '0')))
        observed = min(time.time(), parsedate_to_datetime(headers['Date']).timestamp()) - age
    return dict(url=url, observed=observed, sha256=hashlib.sha256(body).hexdigest(), detail=_detail(body, code))


def _apply(con, code, observation):
    detail = observation['detail']
    model, brand = detail['componentModelEn'], detail['componentBrandEn']
    stock, tier = detail['overseasStockCount'], detail['componentLibraryType']
    package = detail['componentSpecificationEn']
    observed = observation['observed']
    if (detail['componentCode'] != code or not 0 <= time.time() - observed <= 86400
            or any(not isinstance(v, str) or not v.strip() or v.startswith('$') for v in (model, brand, package))
            or tier not in ('base', 'expand') or type(stock) is not int or stock < 0):
        raise ValueError(f'{code}: invalid or stale assembly observation')
    number = int(code[1:])
    previous = con.execute('SELECT mfr FROM jlc_components WHERE lcsc=?', (number,)).fetchone()
    if previous and identity_key(previous[0]) != identity_key(model):
        raise ValueError(f'{code}: bulk and individual assembly orders disagree')
    # Keep existing prices, ratings and documentation only for the same MPN.
    # A listing missing from the bulk source has no evidence for those fields.
    con.execute('''INSERT INTO jlc_components(lcsc,mfr,manufacturer,package,library_type,stock,fetched_at)
                   VALUES (?,?,?,?,?,?,?) ON CONFLICT(lcsc) DO UPDATE SET
                   mfr=excluded.mfr, manufacturer=excluded.manufacturer, package=excluded.package,
                   library_type=excluded.library_type,stock=excluded.stock,fetched_at=excluded.fetched_at''',
                (number, model, brand, package, tier, stock, int(observed)))
    con.execute('INSERT INTO assembly_observations VALUES (?,?,?,?)',
                (number, observation['url'], observation['sha256'], observed))


def supplement_missing(con, progress, *, fetch=observe):
    """Recover holes in the upstream bulk feed, never substitute a different order."""
    from kicraft.design.part_identity import reviewed_inventory, reviewed_identity_for_order_code

    for part in reviewed_inventory():
        code = part.lcsc
        if not code or not part.is_portable_candidate or con.execute(
            'SELECT 1 FROM jlc_components WHERE lcsc=?', (int(code[1:]),)
        ).fetchone():
            continue
        time.sleep(0.4)
        try:
            observation = fetch(code)
        except UnlistedOrder as exc:
            progress(str(exc))
            continue
        model = observation['detail']['componentModelEn']
        if not model or reviewed_identity_for_order_code(model) != part.identity:
            progress(f'{code}: assembly model differs from reviewed part; not importing')
            continue
        _apply(con, code, observation)


def build_snapshot(source: Path, dest: Path, *, min_stock: int, progress, observations=None):
    """Create a private catalog. The updater enforces size checks and atomic publication."""
    if observations is None:
        observations = {}
        for code in reviewed_codes():
            if observations:
                time.sleep(0.4)
            observations[code] = observe(code)
    if set(observations) != set(reviewed_codes()):
        raise ValueError('incomplete reviewed order observations')
    progress(f'combining {len(observations)} dated assembly observations with supplier dump')
    dest.touch(exist_ok=False)
    con = sqlite3.connect(dest, uri=True)
    try:
        con.execute('ATTACH DATABASE ? AS bulk', (source.resolve().as_uri() + '?mode=ro',))
        con.execute('''CREATE TABLE jlc_components(lcsc INTEGER PRIMARY KEY, mfr TEXT, manufacturer TEXT,
                       package TEXT, library_type TEXT, stock INTEGER, fetched_at INTEGER, price TEXT,
                       description TEXT, joints INTEGER, attributes TEXT, datasheet TEXT)''')
        con.execute('''CREATE TABLE assembly_observations(lcsc INTEGER PRIMARY KEY, url TEXT,
                       sha256 TEXT, observed REAL)''')
        con.execute('''INSERT INTO jlc_components SELECT lcsc,mfr,manufacturer,package,library_type,stock,
                       fetched_at,price,description,joints,attributes,datasheet FROM bulk.jlc_components
                       WHERE stock >= ? OR library_type='base' ''', (min_stock,))
        retained = con.total_changes
        for code, obs in observations.items():
            _apply(con, code, obs)
        if not min_stock:
            supplement_missing(con, progress)
        con.commit()
        return retained
    finally:
        con.close()
