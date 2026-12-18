import json
import os

import pytest

from kicraft.eval.composition_inventory import checked_snapshot, snapshot
from kicraft.parts_library import jlcparts, lcsc_retail
from kicraft.parts_library.inventory import InventoryContext
from test_inventory import _catalog, _reading


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setenv('KICRAFT_JLCPARTS_DB', str(tmp_path / 'assembly.sqlite3'))
    monkeypatch.setenv(lcsc_retail.ENV_PATH, str(tmp_path / 'retail.json'))
    monkeypatch.setenv('KICRAFT_BOM_STOCK_FLOOR', '100')
    monkeypatch.setenv('KICRAFT_BOM_RETAIL_STOCK_FLOOR', '100')
    return 1_790_000_000


def test_preflight_single_clock_binds_stock_identity_and_moq(frozen):
    catalog, retail = jlcparts.db_path(), lcsc_retail.cache_path()
    orders = {f'C{i}': {'mpn': f'M{i}'} for i in range(10, 18)}
    _catalog(catalog, [(i, f'M{i}', '0603', 'Acme', 99 if i == 16 else 100, 'part', 2)
                       for i in range(10, 18)], frozen - 10)
    readings = {code: _reading(code, row['mpn'], 'Acme', frozen - 899, stock=100)
                for code, row in orders.items()}
    readings['C11']['ts'] = frozen - 900
    readings['C12']['ts'] = frozen + 1
    readings['C13']['min_buy'] = 101
    readings['C14']['product_model'] = 'substitution'
    readings['C15']['product_code'] = 'C10'
    orders['C17']['quantity'] = 101
    retail.write_text(json.dumps(readings))
    with snapshot(catalog, retail, frozen, orders) as result:
        assert not result['ready']
        assert {code: row['status'] for code, row in result['orders'].items()} == {
            'C10': 'ready', 'C11': 'missing_or_stale_retail', 'C12': 'missing_or_stale_retail',
            'C13': 'below_floor', 'C14': 'unverified_identity', 'C15': 'unverified_identity',
            'C16': 'below_floor', 'C17': 'below_floor',
        }
    with pytest.raises(ValueError, match='inconclusive'), checked_snapshot(catalog, retail, result):
        pytest.fail('stale stock admitted a session')


def test_same_bytes_with_changed_catalog_time_cannot_replay(frozen):
    catalog, retail = jlcparts.db_path(), lcsc_retail.cache_path()
    _catalog(catalog, [(12, 'A', '0603', 'Acme', 101, 'part', 2)], frozen - 5)
    retail.write_text(json.dumps({'C12': _reading('C12', 'A', 'Acme', frozen)}))
    orders = {'C12': {'mpn': 'A'}}
    with snapshot(catalog, retail, frozen, orders) as report:
        assert report['ready']
    with checked_snapshot(catalog, retail, report):
        with InventoryContext().session() as inventory:
            assert inventory.exact('C12').retail['stock'] == 1000
    old = frozen - 9 * 86400
    os.utime(catalog, (old, old))
    with snapshot(catalog, retail, frozen, orders) as stale:
        assert stale['orders']['C12']['status'] == 'missing_or_stale_catalog'
    with pytest.raises(ValueError, match='drift'), checked_snapshot(catalog, retail, report):
        pytest.fail('altered catalog metadata accepted')


def test_changed_retail_content_invalidates_even_if_still_above_floor(frozen):
    catalog, retail = jlcparts.db_path(), lcsc_retail.cache_path()
    _catalog(catalog, [(12, 'A', '0603', 'Acme', 101, 'part', 2)], frozen - 5)
    retail.write_text(json.dumps({'C12': _reading('C12', 'A', 'Acme', frozen)}))
    with snapshot(catalog, retail, frozen, {'C12': {'mpn': 'A'}}) as report:
        assert report['ready']
    retail.write_text(json.dumps({'C12': _reading('C12', 'A', 'Acme', frozen, stock=800)}))
    with pytest.raises(ValueError, match='drift'), checked_snapshot(catalog, retail, report):
        pytest.fail('different evidence accepted')
