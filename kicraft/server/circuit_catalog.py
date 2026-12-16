"""Public, deterministic examples of selectable production recipes."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import stat
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

from kicraft.design.models import BOM, BomPart, RecipeSelection
from kicraft.design.recipe_versions import RP2040_ACTIVE_RECIPE
from kicraft.design.recipes import expand_recipe
from kicraft.design.recipes.models import RecipeDefinition, RecipeExpansion
from kicraft.design.recipes.registry import complete_unused_published_ports, published_recipes


def reference_example(definition: RecipeDefinition) -> RecipeExpansion:
    parameters = dict(definition.parameter_defaults)
    if (definition.recipe.startswith('esp32') and True in definition.allowed_parameters.get('native_usb', ())
            and not any(p.role == 'program_header' for p in definition.parts)):
        parameters['native_usb'] = True
    if definition.recipe == RP2040_ACTIVE_RECIPE:
        parameters['usb_receptacle'] = True
    required = {p.name for p in definition.ports if p.required}
    if parameters.get('native_usb') and not parameters.get('usb_receptacle'):
        required.update(('usb_dp', 'usb_dm'))
    if parameters.get('auto_reset'):
        required.update(('uart_tx', 'uart_rx', 'dtr_n', 'rts_n'))
    bindings = {}
    for port in definition.ports:
        if port.name == 'shield' and port.allow_ground:
            bindings[port.name] = 'GND'
        elif port.name in required:
            rails = {'input': 'VIN', 'output': 'VOUT'} if port.direction == 'power' else {}
            bindings[port.name] = rails.get(port.name, port.name.upper())
    selection = RecipeSelection(recipe=definition.recipe, instance='ref', parameters=parameters,
                                sheets=dict.fromkeys(definition.required_sheet_roles, 'BLOCK'),
                                port_bindings=bindings)
    declared = {'inter_sheet_nets': [{'name': n} for n in bindings.values()]}
    example, = complete_unused_published_ports([expand_recipe(selection)], declared)
    # TPS2113A STAT is an unused status output, not an external interface.
    # Complete only that known singleton as NC in this standalone configuration.
    if definition.recipe == 'dual-source-battery-power@2':
        status = '__KICRAFT_RECIPE__dual_source_battery_power__ref__mux_status'
        connection, = (c for c in example.connections if c.net_name == status)
        endpoint, = connection.endpoints
        example.connections.remove(connection)
        example.no_connect_pins.append(endpoint)
        example.ownership.internal_nets.remove(status)
        for pin in example.ownership.pins:
            if pin.net == status:
                pin.net = None
    nets = {c.net_name for c in example.connections}
    missing = set(bindings.values()) - nets
    if missing or required - bindings.keys():
        raise ValueError(f'{definition.recipe}: unrealized ports {missing}, {required - bindings.keys()}')
    pins = [(p.ref, p.pin, c.net_name) for c in example.connections for p in c.endpoints]
    pins.extend((p.ref, p.pin, None) for p in example.no_connect_pins)
    owned = [(p.ref, p.pin, p.net) for p in example.ownership.pins]
    if (len({(r, p) for r, p, _ in pins}) != len(pins) or len(owned) != len(pins)
            or set(owned) != set(pins) or {r for r, _, _ in pins} != {p.ref for p in example.parts}):
        raise ValueError(f'{definition.recipe}: inconsistent pin ownership')
    for c in example.connections:
        if not c.endpoints or (len(c.endpoints) == 1 and c.net_name not in bindings.values()):
            raise ValueError(f'{definition.recipe}: incomplete net {c.net_name}')
    return example


def reference_bom(example: RecipeExpansion) -> BOM:
    return BOM(parts=example.parts, connections=example.connections,
               no_connect_pins=example.no_connect_pins, edge_interfaces=example.edge_interfaces,
               recipe_ownership=[example.ownership])


@dataclass(frozen=True)
class BomRow:
    part: BomPart
    refs: tuple[str, ...]

    @property
    def accessories(self):
        for item in self.part.accessories:
            yield item, item.quantity * len(self.refs)


def bom_rows(example: RecipeExpansion) -> tuple[BomRow, ...]:
    groups: dict[str, list[BomPart]] = {}
    for part in example.parts:
        key = part.model_dump_json(exclude={'ref'})
        groups.setdefault(key, []).append(part)
    return tuple(BomRow(parts[0], tuple(p.ref for p in parts)) for parts in groups.values())


def port_net(example: RecipeExpansion, port) -> str | None:
    bindings = example.selection.port_bindings
    if port.name in bindings:
        return bindings[port.name]
    if port.default_tie in bindings:
        return bindings[port.default_tie]
    return next((c.net_name for c in example.connections if c.net_name == port.name), None)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Circuit:
    definition: RecipeDefinition
    expansion: RecipeExpansion
    title: str
    search_text: str

    @property
    def recipe(self) -> str:
        return self.definition.recipe

    @property
    def fingerprint(self) -> str:
        definition = self.definition.model_dump(mode='json')
        # An absent budget declaration leaves an existing reference contract unchanged.
        if not self.definition.full_input_reservation_ports:
            definition.pop('full_input_reservation_ports')
        return digest([definition, self.expansion.model_dump(mode='json')])

    @property
    def component_count(self) -> int:
        return sum(p.assembly for p in self.expansion.parts)

    def matches(self, query: str, role: str = '') -> bool:
        return (not role or role in self.definition.required_sheet_roles) and all(
            word in self.search_text for word in query.casefold().split())


def _circuit(d: RecipeDefinition) -> Circuit:
    example = reference_example(d)
    words = d.recipe.split('@')[0].replace('_', '-').split('-')
    title = ' '.join(w.upper() if any(c.isdigit() for c in w) or w in {
        'usb', 'uart', 'eeprom', 'led', 'swd', 'adc', 'spi', 'ldo', 'esd', 'rgb', 'dc', 'fet', 'mosfet',
        'ssn', 'ssnr', 'updi', 'pd', 'wroom', 'pwm', 'pmos', 'can', 'gpio'
    } else w.capitalize() for w in words)
    fields = [title, d.recipe, d.family, d.exact_part, *d.identity_aliases, *d.protected_aliases,
              *d.external_interface_protocols, *d.required_sheet_roles, *(p.name for p in d.ports)]
    for part in example.parts:
        fields.extend((part.value, part.mpn))
    return Circuit(d, example, title, ' '.join(filter(None, fields)).casefold())


@cache
def circuit_catalog() -> tuple[Circuit, ...]:
    return tuple(sorted((_circuit(r.definition) for r in published_recipes()
                         if r.definition.maturity == 'production'), key=lambda c: (c.title.casefold(), c.recipe)))


@cache
def _by_id() -> dict[str, Circuit]:
    return {c.recipe: c for c in circuit_catalog()}


def get_circuit(recipe_id: str) -> Circuit | None:
    return _by_id().get(recipe_id)


PROJECTS = Path(__file__).with_name('circuit_projects')
SCHEMATIC = 'BLOCK.kicad_sch'
BOARD = 'reference.kicad_pcb'
RULES = 'reference.kicad_pro'
MANIFEST = 'reference.json'


def power_nets(circuit: Circuit) -> set[str]:
    bindings = circuit.expansion.selection.port_bindings
    return {bindings[p.name] for p in circuit.definition.ports
            if p.direction == 'power' and p.name in bindings}


def project_files(circuit: Circuit) -> set[str]:
    names = {SCHEMATIC, BOARD, RULES, 'reference.kicad_sch'}
    if set(circuit.expansion.selection.port_bindings.values()) - power_nets(circuit):
        names.add('BOUNDARY.kicad_sch')
    return names


def file_hashes(circuit: Circuit, directory: Path) -> dict[str, str]:
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in sorted(project_files(circuit))}


@dataclass(frozen=True)
class ReferenceAssets:
    schematic: Path
    board: Path
    width_mm: float
    height_mm: float
    copper_layers: int


def validate_bundle(circuit: Circuit, directory: Path) -> ReferenceAssets:
    names = project_files(circuit) | {MANIFEST}
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} != names
            or not all(stat.S_ISREG((directory / name).lstat().st_mode) for name in names)):
        raise ValueError('unexpected, missing or linked files')
    data = json.loads((directory / MANIFEST).read_bytes())
    if not isinstance(data, dict) or set(data) != {
        'recipe', 'example_sha256', 'files', 'width_mm', 'height_mm', 'copper_layers'
    }:
        raise ValueError('invalid manifest')
    if data['recipe'] != circuit.recipe or data['example_sha256'] != circuit.fingerprint:
        raise ValueError('wrong or stale example')
    if data['files'] != file_hashes(circuit, directory):
        raise ValueError('file checksum mismatch')
    width, height, layers = data['width_mm'], data['height_mm'], data['copper_layers']
    if (not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (width, height))
            or type(layers) is not int or layers not in (2, 4)):
        raise ValueError('invalid board dimensions or stack')
    return ReferenceAssets(directory / SCHEMATIC, directory / BOARD, width, height, layers)


@lru_cache(maxsize=128)
def _validated(recipe: str, directory: Path, signature: tuple) -> ReferenceAssets:
    return validate_bundle(_by_id()[recipe], directory)


def reference_assets(circuit: Circuit) -> ReferenceAssets | None:
    directory = PROJECTS / circuit.recipe
    try:
        if PROJECTS.is_symlink() or directory.is_symlink():
            raise ValueError('linked project directory')
        signature = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                          for s in (p.lstat() for p in [directory, *sorted(directory.iterdir())]))
        return _validated(circuit.recipe, directory, signature)
    except (OSError, ValueError, OverflowError) as exc:
        logging.getLogger(__name__).warning('%s: reference files unavailable: %s', circuit.recipe, exc)
        return None
