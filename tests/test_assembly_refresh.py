import json
import sqlite3
import time

import pytest

from kicraft.parts_library import assembly_refresh as refresh, jlcparts


def _info(code, stock):
    return dict(componentCode=code, componentModelEn='ORIGINAL', componentBrandEn='Maker',
                componentSpecificationEn='0603', componentLibraryType='expand',
                overseasStockCount=stock, canPresaleNumber=9999)


def _page(*infos):
    data = json.dumps([{'componentInfo': info} for info in infos], separators=(',', ':'))
    return ('<script>self.__next_f.push(' + json.dumps([1, data], separators=(',', ':')) + ')</script>').encode()


def test_exact_listing_rejects_ambiguous_and_wrong_orders():
    info = _info('C1', 0)
    assert refresh._detail(_page({'componentCode': 'C1'}, info, info), 'C1')['overseasStockCount'] == 0
    for page in (_page(info, _info('C1', 4)), _page(_info('C2', 4)), b''):
        with pytest.raises(ValueError):
            refresh._detail(page, 'C1')


def test_supplier_projection_retains_unrelated_orders_and_reports_true_stock(tmp_path, monkeypatch):
    source = tmp_path / 'bulk.sqlite3'
    con = sqlite3.connect(source)
    con.execute('''CREATE TABLE jlc_components(lcsc INTEGER PRIMARY KEY, mfr, manufacturer,
        package, library_type, stock, fetched_at, price, description, joints, attributes, datasheet)''')
    con.executemany("INSERT INTO jlc_components(lcsc,mfr,stock,price) VALUES (?,?,?,?)",
                    [(1, 'ORIGINAL', 876, '1-:1.2'), (2, 'OTHER', 4, None)])
    con.commit()
    con.close()
    from kicraft.design import part_identity
    from types import SimpleNamespace

    monkeypatch.setattr(part_identity, 'reviewed_inventory', lambda: (
        SimpleNamespace(lcsc='C1', is_portable_candidate=True, identity='original'),
        SimpleNamespace(lcsc='C3', is_portable_candidate=True, identity='original'),
    ))
    monkeypatch.setattr(refresh, 'reviewed_codes', lambda: ('C1', 'C3'))
    observations = {code: dict(url='https://example.invalid/' + code, observed=time.time(), sha256='a' * 64,
                               detail=_info(code, stock)) for code, stock in [('C1', 0), ('C3', 13)]}
    dest = tmp_path / 'catalog.sqlite3'
    refresh.build_snapshot(source, dest, min_stock=0, progress=lambda _: None, observations=observations)
    monkeypatch.setenv('KICRAFT_JLCPARTS_DB', str(dest))
    assert jlcparts.lookup('C1')['stock'] == 0 and jlcparts.lookup('C1')['price'] == 1.2
    assert jlcparts.lookup('C2')['model'] == 'OTHER'
    assert jlcparts.lookup('C3')['stock'] == 13 and jlcparts.lookup('C3')['price'] is None
    assert jlcparts.lcsc_exists('C3')
    observations['C1']['detail']['componentModelEn'] = 'SUBSTITUTE'
    with pytest.raises(ValueError, match='disagree'):
        refresh.build_snapshot(source, tmp_path / 'wrong', min_stock=0, progress=lambda _: None,
                               observations=observations)
    observations['C1']['observed'] -= 90000
    with pytest.raises(ValueError, match='stale'):
        refresh.build_snapshot(source, tmp_path / 'stale', min_stock=0, progress=lambda _: None,
                               observations=observations)
