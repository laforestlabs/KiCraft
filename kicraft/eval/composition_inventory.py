"""One observation time per cohort. Readiness is not a replacement for the BOM gate."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

from kicraft.design.part_identity import reviewed_accessory, reviewed_supplier_manufacturer
from kicraft.design.sourcing_policy import _reviewed_identity_matches, _reviewed_stock_available
from kicraft.parts_library import jlcparts, lcsc_retail
from kicraft.parts_library.inventory import (
    AS_OF_ENV, CATALOG_MAX_AGE_DAYS, InventoryContext, observation_time,
)
from .electrical_candidate import sha


def preflight(orders: dict, inventory: InventoryContext) -> dict:
    """Probe a separately declared set of exact orders; never feed it into selection."""
    if not isinstance(orders, dict) or not orders:
        raise ValueError('provide a nonempty order set')
    rows = {}
    with inventory.session():
        age = inventory.catalog_age_days
        for code, request in sorted(orders.items()):
            if not re.fullmatch(r'C[1-9]\d*', code) or not isinstance(request, dict):
                raise ValueError('expected C-number mapped to an order')
            quantity = request.get('quantity', 1)
            mpn = request.get('mpn')
            if (not isinstance(mpn, str) or not mpn.strip() or type(quantity) is not int
                    or quantity <= 0 or set(request) - {'mpn', 'quantity'}):
                raise ValueError(f'invalid order for {code}')
            evidence = inventory.exact(code)
            assembly, retail = evidence.assembly, evidence.retail
            accessory = reviewed_accessory(code)
            manufacturer = accessory.manufacturer if accessory else reviewed_supplier_manufacturer(code)
            if age is None or not 0 <= age <= CATALOG_MAX_AGE_DAYS:
                status = 'missing_or_stale_catalog'
            elif not assembly or assembly.get('stock') is None:
                status = 'missing_assembly'
            elif not retail:
                status = 'missing_or_stale_retail'
            elif ((accessory and accessory.mpn != mpn)
                  or evidence.identity_conflict(code, mpn) or not evidence.proves_retail_order(code, mpn)
                  or (manufacturer and not _reviewed_identity_matches(evidence, code, mpn, manufacturer))):
                status = 'unverified_identity'
            elif not _reviewed_stock_available(evidence, inventory, quantity=quantity):
                status = 'below_floor'
            else:
                status = 'ready'
            rows[code] = dict(mpn=mpn, quantity=quantity, status=status,
                              manufacturer_reviewed=bool(manufacturer),
                              assembly_stock=(assembly or {}).get('stock'),
                              retail_stock=(retail or {}).get('stock'),
                              minimum_buy=(retail or {}).get('min_buy'),
                              checked_at=(retail or {}).get('checked_at'))
        return dict(orders=rows, ready=all(r['status'] == 'ready' for r in rows.values()),
                    assembly_floor=inventory.assembly_floor, retail_floor=inventory.retail_floor,
                    as_of=inventory.as_of, catalog=inventory.catalog_provenance)


@contextmanager
def snapshot(catalog: Path, retail: Path, as_of: float, orders: dict):
    """Pin the read transaction and retail map across all sessions, including resume."""
    catalog = catalog.resolve(strict=True)
    retail = retail.resolve(strict=True)
    if any(Path(str(catalog) + suffix).exists() for suffix in ('-wal', '-journal')):
        raise ValueError('use a standalone supplier snapshot, not a live database')
    before = catalog.stat()
    catalog_hash = sha(catalog)
    data = retail.read_bytes()
    retail_hash = hashlib.sha256(data).hexdigest()
    entries = json.loads(data)
    del data
    if not isinstance(entries, dict):
        raise ValueError('invalid retail snapshot')
    env = {'KICRAFT_JLCPARTS_DB': str(catalog), lcsc_retail.ENV_PATH: str(retail),
           AS_OF_ENV: str(as_of), 'KICRAFT_LCSC_RETAIL': '1'}
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        when = observation_time()
        with jlcparts.read_snapshot(as_of=when), lcsc_retail.frozen_observations(entries):
            report = preflight(orders, InventoryContext(as_of=when, cached_retail=entries))
            report.update(catalog_sha256=catalog_hash, retail_sha256=retail_hash)
            yield report
            after = catalog.stat()
            if (not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns or before.st_size != after.st_size):
                raise ValueError('catalog changed during evaluation')
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def checked_snapshot(catalog, retail, receipt):
    """Re-derive every preflight decision; never trust a caller-supplied ready flag."""
    orders = {code: {'mpn': r['mpn'], 'quantity': r['quantity']}
              for code, r in receipt['orders'].items()}
    with snapshot(catalog, retail, receipt['as_of'], orders) as current:
        if current != receipt:
            raise ValueError('supplier snapshot, policy or decision drift')
        if not current['ready']:
            raise ValueError('inconclusive preflight; do not run a stock-dependent comparison')
        yield


def main():
    from .electrical_offline import isolate

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('catalog', 'retail', 'orders', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--as-of', type=float, required=True, help='fixed Unix observation time')
    args = parser.parse_args()
    isolate()
    os.umask(0o077)
    orders = json.loads(args.orders.read_bytes())
    with snapshot(args.catalog, args.retail, args.as_of, orders) as report:
        ready = sum(row['status'] == 'ready' for row in report['orders'].values())
    with args.output.open('x') as file:
        json.dump(report, file, indent=2, sort_keys=True)
    print(f'{ready}/{len(orders)} orders ready at the pinned observation')
    if not report['ready']:
        raise SystemExit('incomplete supplier evidence')


if __name__ == '__main__':
    main()
