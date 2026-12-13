from __future__ import annotations

import json
import shutil

import pytest

from kicraft.design.models import BOMAccessory
from kicraft.design.recipes.registry import recipe_summaries
from kicraft.server import circuit_catalog as catalog

HALL = 'ah49entr-g1-analog-hall@1'


def test_catalog_covers_active_recipes():
    circuits = catalog.circuit_catalog()
    assert {c.recipe for c in circuits} == {r['recipe'] for r in recipe_summaries()}
    assert all(c.matches('  ') for c in circuits)
    assert [c.recipe for c in circuits if c.matches(' AH49ENTR  100nf ', 'sensor')] == [HALL]
    assert not any(c.matches('AH49ENTR 100nf', 'power') for c in circuits)
    for circuit in circuits:
        bom = catalog.reference_bom(circuit.expansion)
        assert len({p.ref for p in bom.parts}) == len(bom.parts)
        assert sum(len(r.refs) for r in catalog.bom_rows(circuit.expansion) if r.part.assembly) == circuit.component_count
        assert {p.sheet for p in bom.parts} == {'BLOCK'}
        assert set(circuit.expansion.selection.port_bindings.values()) <= {n.net_name for n in bom.connections}


def test_released_coverage():
    assert {p.name for p in catalog.PROJECTS.iterdir()} == {r['recipe'] for r in recipe_summaries()}
    for circuit in catalog.circuit_catalog():
        assert catalog.reference_assets(circuit) is not None, circuit.recipe


def test_custom_expansion_and_default_ties():
    assert catalog.get_circuit('rp2040-minimal@4') is None
    assert catalog.get_circuit('rp2040-minimal') is None
    rp = catalog.get_circuit('rp2040-minimal@5').expansion
    assert [p.ref for p in rp.parts if p.value == '27R'] == ['R4', 'R5']
    assert not rp.edge_interfaces and rp.parameters['breakout_style'] == 'none'
    assert set(rp.selection.sheets) == {'mcu', 'io'}
    assert {c.net_name for c in rp.connections} >= {'USB_DP', 'USB_DM'}
    assert next(r.refs for r in catalog.bom_rows(rp) if r.part.value == '100nF') == tuple(f'C{i}' for i in range(1, 9))

    def pins(recipe, net):
        c = catalog.get_circuit(recipe)
        return {(p.ref, p.pin) for n in c.expansion.connections if n.net_name == net for p in n.endpoints}

    assert {('U1', '1'), ('U1', '4')} <= pins('mcp6001-follower@1', 'OUTPUT')
    assert {('U1', pin) for pin in '1237'} <= pins('24lc256-i2c-eeprom@1', 'GND')


def test_quantities_keep_roles_features_and_accessories_separate():
    example = catalog.get_circuit(HALL).expansion
    accessory = BOMAccessory(mpn='shunt', lcsc='C1234', quantity=2)
    owner = example.parts[0].model_copy(update={'accessories': (accessory,)})
    other = owner.model_copy(update={'ref': 'U2'})
    different = owner.model_copy(update={'ref': 'U3', 'recipe_role': 'second_stage'})
    feature = owner.model_copy(update={'ref': 'F1', 'assembly': False, 'accessories': ()})
    rows = catalog.bom_rows(example.model_copy(update={'parts': [owner, different, other, feature]}))
    assert [r.refs for r in rows] == [('U1', 'U2'), ('U3',), ('F1',)]
    assert list(rows[0].accessories) == [(accessory, 4)]
    assert not rows[2].part.assembly


@pytest.mark.parametrize('fault', ['missing', 'swapped', 'stale', 'linked', 'malformed', 'stray'])
def test_assets_fail_closed_after_cache_hit(fault, tmp_path, monkeypatch):
    circuit = catalog.get_circuit(HALL)
    folder = tmp_path / HALL
    shutil.copytree(catalog.PROJECTS / HALL, folder)
    monkeypatch.setattr(catalog, 'PROJECTS', tmp_path)
    assets = catalog.reference_assets(circuit)
    assert assets is not None
    manifest = folder / catalog.MANIFEST
    if fault == 'missing':
        assets.board.unlink()
    elif fault == 'swapped':
        assets.board.write_bytes(assets.schematic.read_bytes())
    elif fault == 'stale':
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), example_sha256='0' * 64)))
    elif fault == 'linked':
        outside = assets.schematic.rename(tmp_path / 'other')
        assets.schematic.symlink_to(outside)
    elif fault == 'stray':
        (folder / 'extra').touch()
    else:
        manifest.write_text('[]')
    assert catalog.reference_assets(circuit) is None
    assert catalog.get_circuit(HALL) is circuit
