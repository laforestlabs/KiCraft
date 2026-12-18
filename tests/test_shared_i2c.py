"""Shared hardware I²C through the real composer, materializer and session gates."""
import json
import os
import sqlite3

import pytest

from kicraft.design.models import Architecture, ConversationState, IntentSlot
from kicraft.design.recipes.i2c import allocate_bus
from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.design.synthesis.validation import check_reviewed_i2c_address_assignments
from kicraft.design.topology_solver import ConstraintFailure
from kicraft.eval.composition_controls import _case, public_cases
from kicraft.eval.composition_witness import witness
from kicraft.parts_library import jlcparts, lcsc_retail
from kicraft.server.electrical_session import ElectricalAuthorityError, verify_saved
from kicraft.server.resolution import resolve_topology
from kicraft.server.reviewed_filter import _construct
from kicraft.server.session import run_session
import test_inventory

_stock = test_inventory.frozen


def _targets(**kwargs):
    return _case('bus', 'shared bus', controls='ATTINY1614-SSNR', **kwargs)


def _build(case, root):
    source = IntentSlot.model_validate(case['input'])
    assignment = resolve_topology(source, source.goal, {}, autonomous=True)
    assert assignment.synthesized and assignment.complete
    arch, bom = _construct(source, root, assignment.draft)
    facts = witness(case, arch, bom.model_dump(exclude_none=True))
    return Architecture.model_validate(arch), bom, facts['devices']


@pytest.mark.parametrize('controller', ['ATTINY412-SSN', 'ATTINY1614-SSNR'])
def test_mixed_addresses_survive_exact_order_and_pin_allocation(tmp_path, controller):
    case = _case('mixed', 'two families', controls=controller, bmes=1, eeproms=2)
    arch, bom, devices = _build(case, tmp_path)
    assert {e['address'] for e in devices['eeproms']} == {'0x50', '0x51'}
    assert [s['address'] for s in devices['sensors']] == ['0x76']
    assert check_reviewed_i2c_address_assignments(arch, bom).ok
    # Alter the copper, not the declared assignment. Both memories would ACK 0x50.
    eeprom = next(e['ref'] for e in devices['eeproms'] if e['address'] == '0x51')
    line, ep = next((line, ep) for line in bom.connections for ep in line.endpoints
                    if ep.ref == eeprom and ep.pin == '1')
    line.endpoints.remove(ep)
    next(n for n in bom.connections if n.net_name == 'GND').endpoints.append(ep)
    check = check_reviewed_i2c_address_assignments(arch, bom)
    assert not check.ok and any('E_I2C_ADDRESS_COLLISION' in item for item in check.offenders)


@pytest.mark.parametrize('controller', ['ATTINY412-SSN', 'ATTINY1614-SSNR'])
def test_sink_limited_bus_uses_only_permitted_segments(tmp_path, controller):
    case = _case('bias', 'distributed pull-ups', controls=controller, eeproms=5)
    case['input']['goal'] += ' Legal segments allowed.'
    source = IntentSlot.model_validate(case['input'])
    with pytest.raises(ConstraintFailure, match='sink budget'):
        resolve_topology(source, source.goal, {}, autonomous=True, arrangement_policy='direct')
    arch, bom, devices = _build(case, tmp_path)
    assert check_reviewed_i2c_address_assignments(arch, bom).ok
    assert len(devices['eeproms']) == 5
    assert len(devices['i2c_segments']) == 3
    assert all(0 < line['sink_current_upper_a'] <= .003 for segment in devices['i2c_segments'].values()
               for line in segment['selected_path_pullups'].values())


def test_second_sensor_changes_sdo_not_chip_select(tmp_path):
    arch, bom, devices = _build(_targets(bmes=2), tmp_path)
    assert {s['address'] for s in devices['sensors']} == {'0x76', '0x77'}
    assert check_reviewed_i2c_address_assignments(arch, bom).ok


@pytest.mark.parametrize(('params', 'reason', 'owner'), [
    ({'bmes': 3}, 'non-overlapping target addresses', 'environment'),
    ({'eeproms': 9}, 'non-overlapping target addresses', 'storage'),
    ({'eeproms': 3, 'vin': 5}, 'sink budget', 'storage'),
    ({'eeproms': 5}, 'sink budget', 'storage'),
])
def test_no_shared_address_or_electrical_capacity_is_not_proposal_work(params, reason, owner):
    source = IntentSlot.model_validate(_targets(**params)['input'])
    with pytest.raises(ConstraintFailure, match=reason) as stop:
        resolve_topology(source, source.goal + ' Use a single unswitched bus.', {}, autonomous=True)
    assert owner in stop.value.conflict.owners


def test_fixed_spi_and_twi_cannot_claim_the_same_attiny412_pads():
    from kicraft.design.models import CircuitRequirement
    from kicraft.design.recipes.pin_allocator import PinAllocationError, allocate_requirement_pins
    from kicraft.design.recipes.wave_a_mcus import ATTINY412_UPDI_MINIMAL

    requirement = CircuitRequirement(
        id='core', role='mcu_core', family='attiny412', sheet='CONTROL',
        ports=dict(i2c_sda='DATA', i2c_scl='CLOCK', spi_mosi='TX', spi_miso='RX',
                   spi_sck='SCK', spi_cs0='CS'),
    )
    with pytest.raises(PinAllocationError, match='share a physical pad'):
        allocate_requirement_pins(ATTINY412_UPDI_MINIMAL, requirement)


def test_actual_fitted_bias_is_rechecked_after_assignment(tmp_path):
    arch, bom, _ = _build(_targets(eeproms=2), tmp_path)
    resistor = next(part for part in bom.parts if part.recipe_role == 'sda_pullup')
    resistor.value = '470'
    result = check_reviewed_i2c_address_assignments(arch, bom)
    assert not result.ok and any('sink budget' in defect for defect in result.offenders)


def test_fixed_address_can_displace_an_earlier_flexible_target():
    bias = ((4500, 4900),) * 2
    flexible = ((0x50, ()), (0x51, ('a0',)))
    fixed = ((0x50, ()),)
    assert allocate_bus([(fixed, bias), (flexible, bias)], 3.3) == {0: (0x50, ()), 1: (0x51, ('a0',))}
    with pytest.raises(ValueError, match='non-overlapping'):
        allocate_bus([(fixed, bias)] * 2, 3.3)


def test_off_board_bus_parks_before_topology_or_inventory(tmp_path):
    case = next(c for c in public_cases() if c['id'] == 'E4')
    source = IntentSlot.model_validate(case['input'])
    path = tmp_path / '.kicraft' / 'state.json'
    path.parent.mkdir()
    path.write_text(ConversationState(intent=source).model_dump_json())
    result = run_session(tmp_path, source.goal, DESIGN_STAGES[1:], client_factory=lambda: pytest.fail('provider'))
    assert result['status'] == 'awaiting_input' and 'cable' in result['questions'][0]['text']
    assert not json.loads(path.read_text()).get('architecture')


@pytest.mark.parametrize('switched', [False, True])
def test_mixed_session_reopens_and_rejects_a_stale_assignment(tmp_path, _stock, switched):
    # Synthetic catalog, including a fixture-only header listing. Not supplier evidence.
    orders = [
        (8404, 'WJ126V-5.0-02P-14-00A', 'Plugin,P=5mm', 'Ningbo Kangnex Elec', 'Screw Terminal Blocks', 2, 'KANGNEX'),
        (5458, '24LC256T-I/SN', 'SOIC-8', 'Microchip Tech', '256Kbit EEPROM', 8, 'MICROCHIP'),
        (66501, 'CL10B104KO8NNNC', '0603', 'Samsung Electro-Mechanics', '100nF 16V X7R ±10% 0603 MLCC', 2, 'Samsung Electro-Mechanics'),
        (92489, 'BME280', 'LGA-8(2.5x2.5)', 'Bosch Sensortec', 'I2C SPI Temperature Humidity Sensor', 8, 'Bosch'),
        (99782, 'RC0603FR-074K7L', '0603', 'YAGEO', '100mW 4.7kΩ 75V Thick Film Resistor ±1% 0603', 2, 'YAGEO'),
        (127833, 'C0603C104K5RACTU', '0603', 'KEMET', '100nF 50V X7R ±10% 0603 MLCC', 2, 'KEMET'),
        (130026, 'TCA9548APWR', 'TSSOP-24', 'Texas Instruments', 'I2C bus switch', 24, 'TI(德州仪器)'),
        (481364, 'ATTINY1614-SSNR', 'SOIC-14', 'Microchip Tech', 'AVR Microcontroller', 14, 'MICROCHIP'),
        (9999999, '68000-404HLF', 'P=2.54mm', 'Amphenol', '1x4 vertical through-hole pin header', 4, 'Amphenol'),
    ]
    test_inventory._catalog(jlcparts.db_path(), [(n, mpn, pkg, maker, 1000, desc, pins)
                            for n, mpn, pkg, maker, desc, pins, _ in orders], _stock - 120)
    # The Wiring subprocess reads rated voltage from the parametric table,
    # not from free-text descriptions or the caller's memory.
    with sqlite3.connect(jlcparts.db_path()) as catalog:
        catalog.execute('ALTER TABLE jlc_components ADD COLUMN attributes TEXT')
        catalog.execute('ALTER TABLE jlc_components ADD COLUMN datasheet TEXT')
        catalog.executemany('UPDATE jlc_components SET attributes=? WHERE lcsc=?', [
            (json.dumps({'Voltage Rating': '50V'}), 127833),
            (json.dumps({'Voltage Rating': '16V'}), 66501),
            (json.dumps({'Resistance': '4.7kΩ', 'Tolerance': '±1%',
                         'Temperature Coefficient': '±100ppm/℃'}), 99782),
        ])
    os.utime(jlcparts.db_path(), (_stock - 120, _stock - 120))
    lcsc_retail.cache_path().write_text(json.dumps({
        f'C{n}': test_inventory._reading(f'C{n}', mpn, retail, _stock - 20)
        for n, mpn, *_, retail in orders
    }))
    case = _targets(bmes=4) if switched else _targets(eeproms=2, bmes=1)
    source = IntentSlot.model_validate(dict(case['input'], constraints=[case['input']['goal']]))
    root = tmp_path / 'project'
    path = root / '.kicraft' / 'state.json'
    path.parent.mkdir(parents=True)
    (root / 'brief.txt').write_text(source.goal)
    path.write_text(ConversationState(intent=source).model_dump_json())
    result = run_session(root, source.goal, DESIGN_STAGES[1:], auto_default_questions=True,
                         client_factory=lambda: pytest.fail('provider'))
    assert result['status'] == 'ok', result.get('message') or result.get('questions')
    state = ConversationState.model_validate_json(path.read_bytes())
    devices = witness(case, state.architecture.model_dump(exclude_none=True),
                      state.bom.model_dump(exclude_none=True))['devices']
    assignment = state.electrical_plan['proposals']['assignment']
    if switched:
        from kicraft.server.electrical_session import _check_authority
        assert len({(s['segment'], s['address']) for s in devices['sensors']}) == 4
        assert assignment['arrangement']['origin'] == 'solver'
        with pytest.raises(ElectricalAuthorityError, match='one-hot'):
            _check_authority(root, state, do_fab=True)
    else:
        assert {e['address'] for e in devices['eeproms']} == {'0x50', '0x51'}
        assert devices['sensors'][0]['address'] == '0x76'
    verify_saved(root, state)
    original = path.read_bytes()
    if switched:
        assignment['arrangement']['choice']['segments'] = [1, 1, 1, 1]
    else:
        assignment['digest'] = 'stale'
    with pytest.raises(ElectricalAuthorityError):
        verify_saved(root, state)
    assert path.read_bytes() == original
