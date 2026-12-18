"""Power planning on distinct nets; no supplier or inference calls."""

import pytest

from kicraft.design.power_budget import Transfer, propagate
from kicraft.design.stage_semantics import diagnose_stage


@pytest.mark.parametrize('reverse', [False, True])
def test_simultaneous_fanout_through_series_switching_and_linear_paths(reverse):
    volts = {'raw': 12, 'protected': 12, 'five': 5, 'a': 3.3, 'b': 3.3}
    edges = [
        Transfer('entry', 'raw', 'protected', 'series', 1.65),
        Transfer('buck', 'protected', 'five', 'switching', 1.5),
        Transfer('one', 'five', 'a', 'linear', 0.25),
        Transfer('two', 'five', 'b', 'switching', 0.6, 0.6),
    ]
    if reverse:
        edges.reverse()
    direct = {'raw': [0.003], 'five': [0.1, 0.6], 'a': [0.1, 0.1], 'b': [0.4]}
    totals, errors = propagate(volts, direct, {}, edges)
    assert not errors
    # Local + LDO with bias + inclusive buck floor; upstream loss only on buck.
    assert totals['five'] == pytest.approx(0.91)
    assert totals['raw'] == pytest.approx(0.003 + 0.91 * 5 / (12 * 0.95 * 0.8))


def test_full_input_floor_cannot_hide_overload_or_be_counted_twice():
    volts = {'raw': 5, 'protected': 5, 'logic': 3.3}
    edges = [Transfer('switch', 'raw', 'protected', 'series', 0.85),
             Transfer('buck', 'protected', 'logic', 'switching', 0.6, 0.6)]
    totals, conflicts = propagate(volts, {'protected': [0.6], 'logic': [1]}, {}, edges)
    assert totals['raw'] == pytest.approx(3.3 / (5 * 0.95 * 0.8))
    assert {c.code for c in conflicts} == {
        'architecture_converter_capacity_insufficient', 'architecture_power_path_capacity_insufficient',
    }


def _diagnose(rows):
    candidate = {
        'rail_voltages': {'in': 12, 'a': 5, 'b': 5, 'sw': 5},
        'requirements': [{'id': key, 'ports': ports, 'family': recipe.split('@')[0],
                          'role': 'regulator' if 'output' in ports else 'driver'}
                         for key, recipe, ports in rows],
        'recipe_resolution': [{'requirement_id': key, 'recipe': recipe}
                              for key, recipe, _ in rows if recipe],
    }
    return diagnose_stage('architecture', upstream_state={}, candidate=candidate, brief='')


@pytest.mark.parametrize('reverse', [False, True])
def test_registered_converters_cannot_borrow_current_from_equal_voltage_sibling(reverse):
    rows = [
        ('left', 'ap63205-5v@3', {'input': 'in', 'output': 'a'}),
        ('right', 'ap63205-5v@3', {'input': 'in', 'output': 'b'}),
        ('switch', 'tps22918-usb-bench-entry@1', {'input': 'a', 'output': 'sw'}),
        ('speaker', 'pam8302a-pwm-speaker@2', {'vdd': 'sw'}),
        ('local', 'pam8302a-pwm-speaker@2', {'vdd': 'a'}),
        ('other', 'pam8302a-pwm-speaker@2', {'vdd': 'b'}),
    ]
    code = 'architecture_converter_capacity_insufficient'
    assert not [d for d in _diagnose(rows) if d.code == code]
    rows[-1][2]['vdd'] = 'a'
    if reverse:
        rows.reverse()
    failure, = [d for d in _diagnose(rows) if d.code == code]
    assert '1.801 A' in failure.message and set(failure.evidence) == {'a', 'left'}


def test_delivered_output_is_added_once_to_local_load_and_not_treated_as_a_rating():
    regulator = {'id': 'buck', 'role': 'regulator', 'family': 'ap63205-5v',
                 'ports': {'input': 'in', 'output': 'a'}, 'obligation_ids': ['load']}
    candidate = {
        'rail_voltages': {'in': 12, 'a': 5},
        'requirements': [
            regulator,
            {'id': 'delivery', 'role': 'connector', 'ports': {'positive': 'a', 'negative': 'GND'}},
            {'id': 'speaker', 'family': 'pwm-passive-speaker-driver', 'ports': {'vdd': 'a'}},
        ],
        'recipe_resolution': [{'requirement_id': 'buck', 'recipe': 'ap63205-5v@3'},
                              {'requirement_id': 'speaker', 'recipe': 'pam8302a-pwm-speaker@2'}],
    }
    claim = dict(kind='quantitative', original_obligation_id='load', relation='minimum',
                 quantity='output current', value=900, unit='mA')
    state = {slot: {'obligations': [claim]} for slot in ('intent', 'functional_spec')}

    def failures():
        return [d for d in diagnose_stage('architecture', upstream_state=state, candidate=candidate, brief='')
                if d.code == 'architecture_converter_capacity_insufficient']

    assert not failures()
    claim['value'] = 1000
    failure, = failures()
    assert '1.6 A' in failure.message
    claim['quantity'] = 'rated current'
    assert not failures()


def test_mixed_cycle_parallel_sources_and_unbudgeted_consumers_stop_architecture():
    buck = ('buck', 'ap63205-5v@3', {'input': 'in', 'output': 'a'})
    switch = ('switch', 'tps22918-usb-bench-entry@1', {'input': 'a', 'output': 'sw'})
    for rows, expected in [
        ([buck, switch, ('unknown', '', {'vdd': 'sw'})], 'architecture_power_path_load_unspecified'),
        ([buck, ('unrated', '', {'input': 'in', 'output': 'a'})],
         'architecture_power_rail_multiple_sources'),
        ([buck, ('other', 'ap63205-5v@3', {'input': 'in', 'output': 'a'})],
         'architecture_power_rail_multiple_sources'),
        ([switch, ('ldo', 'ams1117-3v3@3', {'input': 'sw', 'output': 'a'})],
         'architecture_power_path_cycle'),
        ([('short', 'tps22918-usb-bench-entry@1', {'input': 'a', 'output': 'a'})],
         'architecture_power_path_cycle'),
    ]:
        assert expected in {d.code for d in _diagnose(rows) if d.severity == 'repair_required'}
