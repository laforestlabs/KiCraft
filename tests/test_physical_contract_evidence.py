from copy import deepcopy
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from shutil import copyfile, which
from zipfile import ZipFile

import pytest

pcbnew = pytest.importorskip('pcbnew')

from kicraft.design.models import BOM, RecipeSelection
from kicraft.design.recipes.registry import expand_recipe, get_recipe
from kicraft.design.synthesis.fab_export import export_fab
from kicraft.design.synthesis.parts_lookup import resolve_footprint_library_path
from kicraft.eval.composition_benchmark import _DOWNSTREAM_STAGES
from kicraft.eval.composition_physical import _audit, _inputs
from kicraft.eval.physical_archive_evidence import certify_archive_geometry
from kicraft.eval.physical_contract_evidence import audit_physical_board, freeze_physical_contract
from kicraft.eval.product_acceptance import _certify_drc, _certify_fabrication_archives
from kicraft.server.electrical_session import graph_digest


_REFERENCE = Path(__file__).resolve().parents[1] / 'kicraft/server/circuit_projects'


def _payload(recipe, bindings):
    definition = get_recipe(recipe)
    selection = RecipeSelection(recipe=recipe, instance='ref', port_bindings=bindings,
                                sheets={part.sheet_role: 'BLOCK' for part in definition.parts})
    expansion = expand_recipe(selection)
    bom = BOM(parts=expansion.parts, connections=expansion.connections,
              no_connect_pins=expansion.no_connect_pins, recipe_ownership=[expansion.ownership])
    architecture = dict(sheets=[dict(name='BLOCK', stem='BLOCK', function='reference fixture')],
                        recipe_selections=[selection.model_dump()], power_nets=list(bindings.values()),
                        inter_sheet_nets=[])
    return dict(bom=bom.model_dump(), architecture=architecture)


def _fixture(root, recipe):
    layout = root / 'generated/reference'
    layout.mkdir(parents=True)
    for suffix in ('.kicad_pcb', '.kicad_pro'):
        copyfile(_REFERENCE / recipe / f'reference{suffix}', layout / f'reference{suffix}')
    return layout / 'reference.kicad_pcb'


def _native_facts(root, pcb):
    return dict(delivered_board_path=str(pcb.relative_to(root)))


def _certify(root, pcb, archive):
    facts = dict(_native_facts(root, pcb), verified_export_paths=[str(archive.relative_to(root))])
    assert not _certify_fabrication_archives(root, facts, [])
    return facts['fabrication_archive_certification']


def _promoted_fixture(root, pcb, state, contract):
    # Isolate the audit boundary: the copied references are real native files;
    # these disposable records are not new evidence of earlier pipeline stages.
    metadata = root / '.kicraft'
    metadata.mkdir(exist_ok=True)
    state['artifacts'] = dict(project_dir=str(pcb.parent), routed_pcb=str(pcb))
    graph = graph_digest(state['bom'])
    state['electrical_plan'] = dict(graph=graph)
    (metadata / 'state.json').write_text(json.dumps(state))
    (metadata / 'build_gate.json').write_text(json.dumps(dict(
        board_sha256=sha256(pcb.read_bytes()).hexdigest(), physical_ok=True, ok=True, fab_acceptable=True,
    )))
    (metadata / 'synthesis_check.json').write_text(json.dumps(dict(status='ok', checks=[dict(name='erc', ok=True)])))
    config = pcb.with_name(f'{pcb.stem}_autoplacer.json')
    config.write_text(json.dumps(dict(local_bypasses=contract['local'], thermal_requirements=contract['thermal'])))
    row = dict(graph_sha256=graph, witness={}, build_rc=0, fulfilled=False,
               downstream=dict.fromkeys(_DOWNSTREAM_STAGES, 'unattempted'))
    return row, config


@pytest.mark.skipif(not which('kicad-cli'), reason='native KiCad CLI required')
@pytest.mark.parametrize(('recipe', 'bindings'), [
    ('ap63203-3v3@2', dict(input='VIN', gnd='GND', output='VOUT')),
    ('esp32-wroom-32e-minimal@2', dict(vdd='VDD', gnd='GND')),
])
def test_public_reference_contacts_survive_archive_and_must_keep_compiled_bindings(tmp_path, recipe, bindings):
    pcb = _fixture(tmp_path, recipe)
    state = _payload(recipe, bindings)
    contract = freeze_physical_contract(state, {})
    archive = Path(export_fab(str(pcb), str(pcb.parent), pcb.stem, include_3d=False)['zip'])
    row, config = _promoted_fixture(tmp_path, pcb, state, contract)
    _audit(tmp_path, row, contract)
    assert row['fulfilled'], row['inspection']
    assert all(0 < d['distance_mm'] <= d['limit_mm'] for d in row['inspection']['local_distances'])

    weakened = deepcopy(contract['local'])
    return_spec = next(spec for spec in weakened if 'ground_return' in spec)
    lost_ref = return_spec['bypass_ref']
    del return_spec['ground_return']
    config.write_text(json.dumps(dict(local_bypasses=weakened, thermal_requirements=contract['thermal'])))
    row['fulfilled'] = False
    _audit(tmp_path, row, contract)
    assert row['downstream']['drc'] == row['downstream']['export'] == 'pass'
    assert row['downstream']['routing'] == 'unverified'
    assert not row['fulfilled']
    assert row['physical_binding_errors'] == ['promoted layout binding changed: local_bypasses']
    assert any(d['member'] == lost_ref for d in row['inspection']['local_distances'])


@pytest.mark.skipif(not which('kicad-cli'), reason='native KiCad CLI required')
def test_reissued_receipt_cannot_certify_shifted_fabrication_profile_and_placement(tmp_path):
    pcb = _fixture(tmp_path, 'attiny412-updi-minimal@2')
    archive = Path(export_fab(str(pcb), str(pcb.parent), pcb.stem, include_3d=False)['zip'])
    assert certify_archive_geometry(tmp_path, pcb, _certify(tmp_path, pcb, archive))['status'] == 'pass'
    receipt = archive.with_suffix('.receipt.json')
    previous = json.loads(receipt.read_bytes())
    with ZipFile(archive) as zipped:
        job = json.loads(zipped.read(f'{pcb.stem}-job.gbrjob'))
        profile = next(row['Path'] for row in job['FilesAttributes'] if row['FileFunction'] == 'Profile')
        members = {info.filename: zipped.read(info) for info in zipped.infolist()}
    # Change a drawn coordinate only: the Gerber remains syntactically valid.
    coordinate = re.search(rb'(?m)^X(-?\d+)Y', members[profile])
    assert coordinate
    x = coordinate.group(1)
    members[profile] = (members[profile][:coordinate.start(1)] + str(int(x) + 1_000_000).encode()
                        + members[profile][coordinate.end(1):])
    cpl = f'{pcb.stem}-pos.csv'
    rows = list(csv.reader(StringIO(members[cpl].decode())))
    rotation = rows[0].index('Rot')
    rows[1][rotation] = str((float(rows[1][rotation]) + 180) % 360)
    cpl_output = StringIO()
    csv.writer(cpl_output).writerows(rows)
    members[cpl] = cpl_output.getvalue().encode()
    with ZipFile(archive, 'w') as zipped:
        for name, data in members.items():
            zipped.writestr(name, data)
    previous.update(archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                    files={name: sha256(data).hexdigest() for name, data in members.items()})
    receipt.write_text(json.dumps(previous))
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    result = certify_archive_geometry(tmp_path, pcb, _certify(tmp_path, pcb, archive))
    assert result['status'] == 'fail'
    assert result['archives'][0]['changed'] == sorted([profile, cpl])


def _point(x, y):
    return pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))


def _track(board, start, end, net, layer=pcbnew.F_Cu):
    track = pcbnew.PCB_TRACK(board)
    track.SetStart(start)
    track.SetEnd(end)
    track.SetLayer(layer)
    track.SetWidth(pcbnew.FromMM(0.4))
    track.SetNet(net)
    board.Add(track)


def _outline(board, corners):
    for a, b in zip(corners, corners[1:] + corners[:1]):
        edge = pcbnew.PCB_SHAPE(board)
        edge.SetShape(pcbnew.SHAPE_T_SEGMENT)
        edge.SetLayer(pcbnew.Edge_Cuts)
        edge.SetStart(_point(*a))
        edge.SetEnd(_point(*b))
        board.Add(edge)


def _return_fixture(path, plane, member_x=10.5):
    board = pcbnew.NewBoard(str(path))
    _outline(board, [(0, 0), (20, 0), (20, 20), (0, 20)])
    nets = {name: pcbnew.NETINFO_ITEM(board, name) for name in ('VDD', 'GND')}
    for net in nets.values():
        board.Add(net)
    for ref, x in (('U1', 8), ('C1', member_x)):
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(ref)
        fp.SetFPID(pcbnew.LIB_ID('Fixture', 'TwoPads'))
        fp.SetPosition(_point(x, 8))
        board.Add(fp)
        for number, (name, y) in enumerate(zip(nets, (8, 11)), 1):
            pad = pcbnew.PAD(fp)
            pad.SetNumber(str(number))
            pad.SetPosition(_point(x, y))
            pad.SetSize(_point(1, 1))
            pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            pad.SetLayerSet(pad.SMDMask())
            pad.SetNet(nets[name])
            fp.Add(pad)
    _track(board, _point(8, 8), _point(member_x, 8), nets['VDD'])
    if plane:
        zone = pcbnew.ZONE(board)
        zone.SetNet(nets['GND'])
        zone.SetLayer(pcbnew.F_Cu)
        zone.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
        poly = pcbnew.SHAPE_LINE_CHAIN()
        for x, y in ((6, 10), (13, 10), (13, 15), (6, 15)):
            poly.Append(pcbnew.FromMM(x), pcbnew.FromMM(y))
        poly.SetClosed(True)
        zone.Outline().AddOutline(poly)
        board.Add(zone)
        board.BuildConnectivity()
        assert pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    else:
        _track(board, _point(8, 11), _point(member_x, 11), nets['GND'])
    assert pcbnew.SaveBoard(str(path), board)


@pytest.mark.skipif(not which('kicad-cli'), reason='native KiCad CLI required')
def test_drc_clean_trace_is_not_required_local_plane_return(tmp_path):
    pcb = tmp_path / 'return.kicad_pcb'
    approved = dict(local=[dict(owner_ref='U1', bypass_ref='C1', pin_pairs=[['1', '1']],
                                max_distance_mm=3, ground_return=dict(owner_ref='U1', owner_pin='2',
                                                                      member_pin='2', net='GND',
                                                                      max_via_distance_mm=3))],
                    pins={ref: {'1': 'VDD', '2': 'GND'} for ref in ('U1', 'C1')},
                    parts=dict(U1='Fixture:TwoPads', C1='Fixture:TwoPads'),
                    access={}, rotations={}, bounds=None, unsupported=[], thermal=[])
    _return_fixture(pcb, plane=True)
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    measured = audit_physical_board(pcb, approved)
    assert measured['ok'], measured
    _return_fixture(pcb, plane=False)
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    mutation = audit_physical_board(pcb, approved)
    assert not mutation['ok'] and mutation['local_distances'] == measured['local_distances']
    assert not mutation['placement_errors']
    assert any('no shared filled ground region' in error for error in mutation['routing_errors'])

    _return_fixture(pcb, plane=True, member_x=12)
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    distant = audit_physical_board(pcb, approved)
    assert not distant['ok'] and not distant['routing_errors']
    assert distant['local_distances'][0]['distance_mm'] == 4
    assert any('pad distance 4.000 mm exceeds 3 mm' in error for error in distant['placement_errors'])


def _terminals(path, contract, *, rotate_inlet=False):
    board = pcbnew.NewBoard(str(path))
    _outline(board, [(0, 0), (40, 0), (40, 30), (0, 30)])
    nets = {name: pcbnew.NETINFO_ITEM(board, name) for name in ('VIN', 'GND')}
    for net in nets.values():
        board.Add(net)
    ends = {net: [] for net in nets}
    for ref, x in (('J1', 12), ('J2', 27)):
        library, item = contract['parts'][ref].split(':')
        fp = pcbnew.FootprintLoad(str(resolve_footprint_library_path(library)), item)
        fp.SetFPID(pcbnew.LIB_ID(library, item))
        fp.SetReference(ref)
        fp.SetPosition(_point(x, 26))
        fp.SetOrientationDegrees(270 if rotate_inlet and ref == 'J1' else 90)
        board.Add(fp)
        for pad in fp.Pads():
            net = contract['pins'][ref][pad.GetNumber()]
            pad.SetNet(nets[net])
            ends[net].append(pad.GetPosition())
    for name, y, layer in (('VIN', 23, pcbnew.F_Cu), ('GND', 28, pcbnew.B_Cu)):
        a, b = ends[name]
        u, v = _point(pcbnew.ToMM(a.x), y), _point(pcbnew.ToMM(b.x), y)
        for start, stop in ((a, u), (u, v), (v, b)):
            _track(board, start, stop, nets[name], layer)
    assert pcbnew.SaveBoard(str(path), board)


@pytest.mark.skipif(not which('kicad-cli'), reason='native KiCad CLI required')
def test_frozen_direct_delivery_contacts_do_not_prove_wire_access(tmp_path):
    manifest, _, frozen = _inputs()
    case = next(row for row in manifest['cases'] if row['id'] == 'D1')
    witness = next(row['witness'] for row in frozen['cases'] if row['id'] == 'D1' and row['lane'] == 'reviewed')
    refs = [witness['devices']['inlet'], *witness['devices']['delivery']]
    state = dict(
        intent={**case['input'], 'constraints': ['Place all connectors on the same board edge.']},
        architecture=dict(sheets=[dict(name='POWER', stem='POWER', function='direct distribution')],
                          power_nets=['VIN', 'GND'], inter_sheet_nets=[]),
        bom=dict(parts=[dict(ref=ref, value='WJ126V-5.0-02P-14-00A', symbol='Connector_Generic:Conn_01x02',
                             footprint='screw-terminal-5mm-2p:CONN-TH_WJ126V-5.0-2P', sheet='POWER')
                        for ref in refs],
                 connections=[dict(net_name=net, sheet='POWER',
                                   endpoints=[dict(ref=ref, pin=pin) for ref in refs])
                              for pin, net in (('1', 'VIN'), ('2', 'GND'))]),
    )
    contract = freeze_physical_contract(state, witness)
    pcb = tmp_path / 'terminals.kicad_pcb'
    _terminals(pcb, contract)
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    observed = audit_physical_board(pcb, contract)
    assert observed['ok'], observed
    assert observed['terminals']['J1']['access']['edge'] == 'bottom'
    assert observed['terminals']['J1']['access']['gap_mm'] == pytest.approx(0.2)

    _terminals(pcb, contract, rotate_inlet=True)
    assert not _certify_drc(tmp_path, _native_facts(tmp_path, pcb), [], timeout_s=10)
    mutation = audit_physical_board(pcb, contract)
    assert not mutation['ok'] and not mutation['routing_errors']
    assert mutation['terminals']['J1']['mapped'] and not mutation['terminals']['J1']['access']['ok']
    assert mutation['terminals']['J2']['access']['ok']
    assert len(mutation['placement_errors']) == 1 and 'J1: wire approach fails' in mutation['placement_errors'][0]
