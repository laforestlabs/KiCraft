"""Emit and verify the standalone circuit schematic, without generating PCB fixtures."""
from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid5
from xml.etree import ElementTree

from kicraft.autoplacer.brain.hierarchy_parser import _find_node, _find_nodes, _get_property, _parse_file
from kicraft.design.models import (
    Architecture,
    BOM,
    BomPart,
    InterSheetNet,
    NetConnection,
    PinEndpoint,
    PinDirection,
    Sheet,
    is_power_or_ground_name,
)
from kicraft.design.synthesis.emitter import emit_schematic
from kicraft.design.synthesis.router import power_symbol_for
from kicraft.design.synthesis.symbol_pinout import lookup_pins
from kicraft.design.synthesis.validation import (
    CheckResult,
    check_erc,
    check_net_coverage,
    check_netlist_faithfulness,
    check_pin_existence,
)
from kicraft.server.circuit_catalog import Circuit, reference_bom

_STEM = 'reference'
_BLOCK = 'BLOCK'
_BOUNDARY = 'BOUNDARY'


def _native_name(label: str) -> str:
    """KiCad uses the stock power-symbol value as the global net name."""
    if is_power_or_ground_name(label) and (symbol := power_symbol_for(label)):
        return symbol.split(':', 1)[1]
    return label


def _schematic_names(circuit: Circuit) -> dict[str, str]:
    selection = circuit.expansion.selection
    slug = circuit.recipe.rsplit('@', 1)[0].replace('-', '_')
    prefix = f'__KICRAFT_RECIPE__{slug}__{selection.instance}__'
    names = {c.net_name for c in circuit.expansion.connections} | set(selection.port_bindings.values())
    shortened = {name: name.removeprefix(prefix) for name in names}
    # A shortened private node such as vbus_sense must remain sheet-local;
    # a power-looking alias would emit global labels and join sibling blocks.
    for name, label in shortened.items():
        if name != label and is_power_or_ground_name(label):
            shortened[name] = f'local_{label}'
    original = {_native_name(name) for name in names}
    counts = Counter(_native_name(label) for label in shortened.values())
    return {name: label if counts[_native_name(label)] == 1 and _native_name(label) not in original else name
            for name, label in shortened.items()}


def _harness(circuit: Circuit) -> tuple[Architecture, BOM, dict[str, str]]:
    selection = circuit.expansion.selection
    bindings = selection.port_bindings
    ports = circuit.definition.ports
    power = {bindings[p.name] for p in ports if p.direction == 'power' and p.name in bindings}
    # Some recipes declare a grounded shield without a distinct power port.
    power.update(bindings[p.name] for p in ports if p.name == 'shield' and bindings.get(p.name) == 'GND')
    signals: dict[str, PinDirection] = {}
    for p in ports:
        net = bindings.get(p.name)
        if net is not None and net not in power and p.direction != 'power':
            previous = signals.setdefault(net, p.direction)
            if previous != p.direction:
                raise ValueError(f'{circuit.recipe}: conflicting port directions on {net}')

    sheets = [Sheet(name=_BLOCK, stem=_BLOCK, function=circuit.title)]
    if signals:
        sheets.append(Sheet(name=_BOUNDARY, stem=_BOUNDARY, function='Schematic validation interface'))
    architecture = Architecture(
        sheets=sheets,
        recipe_selections=[selection],
        power_nets=sorted(power),
        inter_sheet_nets=[
            InterSheetNet(name=net, endpoints=[
                {'sheet': _BLOCK, 'direction': direction},
                {'sheet': _BOUNDARY, 'direction': 'passive'},
            ])
            for net, direction in sorted(signals.items())
        ],
    )

    bom = reference_bom(circuit.expansion)
    names = _schematic_names(circuit)
    parts = list(bom.parts)
    connections = [c.model_copy(update={'net_name': names[c.net_name]}) for c in bom.connections]
    refs = {p.ref for p in parts}
    number = 1
    for net in sorted(signals):
        while f'TP{number}' in refs:
            number += 1
        ref = f'TP{number}'
        number += 1
        parts.append(BomPart(ref=ref, sheet=_BOUNDARY, value='TEST', symbol='Connector:TestPoint',
                             footprint='TestPoint:TestPoint_Pad_D1.0mm'))
        connections.append(NetConnection(sheet=_BOUNDARY, net_name=net,
                                         endpoints=[PinEndpoint(ref=ref, pin='1')]))
    return architecture, bom.model_copy(update={'parts': parts, 'connections': connections}), names


def _label_external_supplies(block: Path, architecture: Architecture, bom: BOM) -> None:
    # The emitter chooses stock symbols by name. A declared external supply
    # on a lone passive pin can instead come out as a dangling local label
    # (e.g. the DRV8833 fault pull-up rail). Publish the rail as a global
    # supply label at the same point; no witness pad or invented circuit.
    power = set(architecture.power_nets)
    labels = [re.escape(c.net_name) for c in bom.connections
              if c.net_name in power and len(c.endpoints) == 1
              and not is_power_or_ground_name(c.net_name)]
    if labels:
        text = block.read_text()
        updated = re.sub(r'(?m)^\t\(label ("(?:' + '|'.join(labels) + r')")$',
                         r'\t(global_label \1 (shape passive)', text)
        if updated != text:
            block.write_text(updated)


def _unit_pins(lib_id: str, unit: int) -> list[str]:
    return [p['number'] for p in lookup_pins(lib_id, all_units=True)['pins'] if p['unit'] == unit]


def _add_pin_instances(block: Path) -> None:
    # KiCad infers pins from the embedded library. KiCanvas paints only
    # explicitly instantiated pins; otherwise wires stop short of each body.
    def annotate(match: re.Match) -> str:
        text, library = match.group(0), match.group(1)
        if library.startswith('power:') or '\n\t\t(pin ' in text:
            return text
        unit = int(re.search(r'\(unit (\d+)\)', text)[1])
        symbol = UUID(re.search(r'\(uuid "([^"]+)"\)', text)[1])
        return text + ''.join(f'\t\t(pin "{n}" (uuid "{uuid5(symbol, n)}"))\n'
                              for n in _unit_pins(library, unit))

    text = block.read_text()
    block.write_text(re.sub(r'(?ms)^\t\(symbol\n\t\t\(lib_id "([^"]+)"\).*?(?=^\t\t\(instances\n)',
                            annotate, text))


def emit(circuit: Circuit, directory: Path) -> None:
    """Generate the root, actual BLOCK leaf and any schematic-only witnesses."""
    try:
        architecture, bom, _ = _harness(circuit)
        emit_schematic(directory, _STEM, architecture, bom, title=circuit.title)
        _label_external_supplies(directory / f'{_BLOCK}.kicad_sch', architecture, bom)
        _add_pin_instances(directory / f'{_BLOCK}.kicad_sch')
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f'{circuit.recipe}: schematic emission failed: {exc}') from exc


def _check_result(result: CheckResult) -> str | None:
    if not result.ok or 'skipped' in result.message.lower():
        return ': '.join((result.name, result.message, *result.offenders))
    return None


def _check_hierarchy(directory: Path, architecture: Architecture) -> None:
    root = _parse_file(directory / f'{_STEM}.kicad_sch')
    sheets = _find_nodes(root, 'sheet')
    expected = {(s.name, f'{s.stem}.kicad_sch') for s in architecture.sheets}
    actual = {(_get_property(s, 'Sheetname'), _get_property(s, 'Sheetfile')) for s in sheets}
    if actual != expected or len(sheets) != len(expected):
        raise ValueError(f'root sheet files do not match the reference: {actual}')
    ports = defaultdict(set)
    for net in architecture.inter_sheet_nets:
        for endpoint in net.endpoints:
            ports[endpoint.sheet].add((net.name, endpoint.direction))
    for sheet in sheets:
        name = _get_property(sheet, 'Sheetname')
        pins = [tuple(pin[1:3]) for pin in _find_nodes(sheet, 'pin')]
        if Counter(pins) != Counter(ports[name]):
            raise ValueError(f'{name}: hierarchy pin names or directions do not match the reference')
    for sheet in architecture.sheets:
        leaf = _parse_file(directory / f'{sheet.stem}.kicad_sch')
        if not leaf or leaf[0] != 'kicad_sch' or _find_nodes(leaf, 'sheet'):
            raise ValueError(f'{sheet.stem}.kicad_sch is not a standalone leaf')
        if sheet.stem == _BLOCK:
            for symbol in _find_nodes(leaf, 'symbol'):
                lib_id = _find_node(symbol, 'lib_id')[1]
                if lib_id.startswith('power:'):
                    continue
                unit = int(_find_node(symbol, 'unit')[1])
                pins = [p[1] for p in _find_nodes(symbol, 'pin')]
                if Counter(pins) != Counter(_unit_pins(lib_id, unit)):
                    raise ValueError(f'{lib_id}: incomplete viewer pin instances')


def _native_netlist(directory: Path) -> ElementTree.Element:
    output = directory / 'native.xml'
    proc = subprocess.run(
        ['kicad-cli', 'sch', 'export', 'netlist', '--format', 'kicadxml', '--output',
         str(output), str(directory / f'{_STEM}.kicad_sch')],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode:
        raise ValueError(f'KiCad XML netlist export failed ({proc.returncode}): {proc.stderr.strip()}')
    return ElementTree.parse(output).getroot()


def _native_failures(circuit: Circuit, bom: BOM, names: dict[str, str], root: ElementTree.Element) -> list[str]:
    failures = []
    parts = {}
    for comp in root.findall('./components/comp'):
        ref = comp.attrib['ref']
        if ref.startswith('#'):
            continue
        if ref in parts:
            failures.append(f'duplicate native component {ref}')
        lib = comp.find('libsource')
        sheet = comp.find('sheetpath')
        parts[ref] = (comp.findtext('value'), comp.findtext('footprint'),
                      f'{lib.get("lib")}:{lib.get("part")}' if lib is not None else None,
                      sheet.get('names') if sheet is not None else None)
    expected_parts = {p.ref: (p.value, p.footprint, p.symbol, f'/{p.sheet}/') for p in bom.parts}
    if parts.keys() != expected_parts.keys():
        failures.append(f'native component refs: missing {sorted(expected_parts.keys() - parts.keys())}, '
                        f'unexpected {sorted(parts.keys() - expected_parts.keys())}')
    for ref in sorted(parts.keys() & expected_parts.keys()):
        if parts[ref] != expected_parts[ref]:
            failures.append(f'{ref}: expected {expected_parts[ref]}, found {parts[ref]}')

    # Compare the original electrical groups. Only display names changed;
    # the only extra endpoints allowed are the named schematic witnesses.
    expected_nets = {c.net_name: {(p.ref, p.pin) for p in c.endpoints}
                     for c in circuit.expansion.connections}
    original_names = {label: name for name, label in names.items()}
    for c in bom.connections:
        if c.sheet == _BOUNDARY:
            expected_nets[original_names[c.net_name]].update((p.ref, p.pin) for p in c.endpoints)
    for name, label in names.items():
        alias = _native_name(label)
        if original_names.setdefault(alias, name) != name:
            failures.append(f'ambiguous native supply name {alias}')
    seen = defaultdict(list)
    for net in root.findall('./nets/net'):
        nodes = [(n.attrib['ref'], n.attrib['pin']) for n in net.findall('node')
                 if not n.attrib['ref'].startswith('#')]
        if not nodes:
            continue
        label = net.attrib['name'].removeprefix(f'/{_BLOCK}/').removeprefix('/')
        pins = set(nodes)
        if len(nodes) != len(pins):
            failures.append(f'duplicate native pins on {label}: {nodes}')
        if label in original_names:
            seen[original_names[label]].append(pins)
        else:
            failures.append(f'unexpected native net {label}: {sorted(pins)}')
    for name, expected in sorted(expected_nets.items()):
        actual = seen.get(name, [])
        if actual != [expected]:
            failures.append(f'net {name}: expected {sorted(expected)}, found {[sorted(p) for p in actual]}')
    return failures


def validate(circuit: Circuit, directory: Path) -> None:
    """Prove the existing files in scratch space, without changing the bundle."""
    architecture, bom, names = _harness(circuit)
    stems = [_STEM, *(s.stem for s in architecture.sheets)]
    failures = []
    try:
        with TemporaryDirectory(prefix='circuit-schematic-check-') as tmp:
            work = Path(tmp)
            for stem in stems:
                filename = f'{stem}.kicad_sch'
                source = directory / filename
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f'missing or invalid schematic: {filename}')
                shutil.copyfile(source, work / filename)
            boundary = directory / f'{_BOUNDARY}.kicad_sch'
            if _BOUNDARY not in stems and (boundary.is_symlink() or boundary.exists()):
                raise ValueError(f'unexpected {boundary.name}')
            _check_hierarchy(work, architecture)
            for result in (check_pin_existence(bom), check_net_coverage(bom), check_erc(work, _STEM),
                           check_netlist_faithfulness(work, _STEM, bom)):
                if problem := _check_result(result):
                    failures.append(problem)
            failures.extend(_native_failures(circuit, bom, names, _native_netlist(work)))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, ElementTree.ParseError, KeyError) as exc:
        failures.append(str(exc))
    if failures:
        raise ValueError(f'{circuit.recipe}: ' + '; '.join(failures))
