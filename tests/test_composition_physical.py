from copy import deepcopy
import subprocess
import sys

import pytest

from kicraft.eval.composition_physical import _inputs, _same_graph
from kicraft.eval.physical_contract_evidence import _mouth


def test_native_python_can_import_session_but_cannot_open_network_sockets():
    script = """
import subprocess, sys, signal
from kicraft.eval.composition_physical import isolate, _child_environment
isolate()
env = _child_environment()
subprocess.run([sys.executable, '-B', '-c', 'import kicraft.server.electrical_session'], env=env, check=True)
probe = subprocess.run([sys.executable, '-B', '-c', 'import socket; socket.socket()'], env=env)
assert probe.returncode == -signal.SIGSYS
"""
    subprocess.run([sys.executable, '-B', '-c', script], check=True)


def test_replay_cannot_promote_changed_or_new_graphs():
    manifest, _, frozen = _inputs()
    before = [r for r in frozen['cases'] if r['lane'] == 'reviewed']
    assert {r['id'] for r in before} == {case['id'] for case in manifest['cases']}
    for row in before:
        if not row['verified']:
            assert not _same_graph(row, dict(row, verified=True, passed=True, wiring_committed=True))
            continue
        assert _same_graph(row, deepcopy(row))
        for key in ('graph_sha256', 'orders', 'witness', 'assisted', 'lane'):
            assert not _same_graph(row, {**row, key: None})


@pytest.mark.parametrize(('angle', 'position'), [(0, (3.8, 10)), (90, (10, 16.2)),
                                                 (180, (16.2, 10)), (-90, (10, 3.8))])
def test_near_edge_is_not_enough_if_opening_faces_inward(angle, position):
    board = (0, 0, 20, 20)
    assert _mouth(board, position, angle, [])['ok']
    assert not _mouth(board, position, angle + 180, [])['ok']
    assert not _mouth(board, position, angle, [(-1, -1, 21, 21)])['ok']
