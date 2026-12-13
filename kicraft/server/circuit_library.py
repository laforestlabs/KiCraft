"""Read-only circuit index and standalone reference detail cards."""
from __future__ import annotations

from urllib.parse import urlsplit

from nicegui import ui

from kicraft.parts_library import Tier
from . import circuit_catalog as catalog
from .kicanvas import KiCanvasSource, KiCanvasView
from .parts_catalog import get_part

_SURFACE = 'background:var(--kc-surface);border:1px solid var(--kc-border);overflow-wrap:anywhere'
_MUTED = 'color:#94a3b8'
_VIEWS = (('Schematic', 'schematic', catalog.SCHEMATIC), ('PCB layout', 'pcb', catalog.BOARD))


def _human(label: str) -> str:
    words = label.replace('_', ' ').replace('-', ' ').split()
    return ' '.join(word.upper() if word.lower() in {'mcu', 'io', 'usb', 'pcb', 'uart', 'i2c', 'spi', 'gpio'}
                    else word.capitalize() if index == 0 else word for index, word in enumerate(words))


def _parameter(name: str, value) -> str:
    unit = ''
    nominal = name.endswith('_nominal')
    name = name.removesuffix('_nominal')
    for suffix, symbol in (('_v', 'V'), ('_a', 'A'), ('_mm', 'mm'), ('_ohm', 'Ω'), ('_mhz', 'MHz'),
                           ('_ma', 'mA'), ('_uf', 'µF'), ('_w', 'W'), ('_mbit', 'Mbit')):
        if name.endswith(suffix):
            name = name.removesuffix(suffix)
            unit = ' ' + symbol
            break
    if name.endswith('_voltage'):
        unit = ' V'
    qualifier = ' (nominal)' if nominal else ''
    return f'{_human(name)}{qualifier}: {value}{unit}'


def _component_count(circuit: catalog.Circuit) -> str:
    count = circuit.component_count
    return f'{count} component' if count == 1 else f'{count} components'


def _fact(circuit: catalog.Circuit) -> str:
    d = circuit.definition
    if d.rated_output_current_a is not None:
        return f'{d.rated_output_current_a:g} A rated output'
    for name, value in circuit.expansion.parameters.items():
        if name.endswith(('_v', '_a', '_voltage')):
            return _parameter(name, value)
    for p in d.ports:
        if p.supply_voltage_range_v:
            low, high = p.supply_voltage_range_v
            return f'{p.name} {low:g}–{high:g} V'
    return ', '.join(d.external_interface_protocols)


def _identity(circuit: catalog.Circuit) -> str:
    d = circuit.definition
    values = {s.casefold(): s for s in (d.family, d.exact_part) if s}
    values.pop(circuit.title.casefold(), None)
    return ' · '.join(values.values())


def render_index() -> None:
    circuits = catalog.circuit_catalog()
    ui.label('Circuit library').classes('text-2xl font-bold text-white')
    ui.label('Explore one standard configuration of each circuit, with its schematic, layout and parts.').style(_MUTED)
    if not circuits:
        ui.label('No circuits are available right now.')
        return
    roles = sorted({role for c in circuits for role in c.definition.required_sheet_roles})
    with ui.row().classes('items-center gap-3 w-full'):
        search = ui.input('Search circuits').props('dense outlined clearable dark').style('flex:1 1 240px;min-width:0')
        role = ui.select({'': 'All', **{r: _human(r) for r in roles}}, label='Sheet role', value='') \
            .props('dense outlined dark').style('flex:0 1 180px;max-width:100%')
    count = ui.label().classes('text-sm').style(_MUTED)
    results = ui.column().classes('w-full gap-2')

    def render():
        results.clear()
        shown = [c for c in circuits if c.matches(search.value or '', role.value)]
        count.text = f'{len(shown)} of {len(circuits)} circuits'
        with results:
            if not shown:
                ui.label('No circuits match these filters.')
            for c in shown:
                d = c.definition
                with ui.link(target=f'/circuits/{c.recipe}').mark(c.recipe).classes(
                        'block w-full p-3 rounded no-underline hover:underline').style(_SURFACE):
                    with ui.row().classes('w-full items-center gap-2'):
                        ui.label(c.title).classes('font-bold text-white')
                        ui.badge('v' + c.recipe.split('@')[1], color='grey-8')
                        if d.exact_part and d.exact_part.casefold() not in c.title.casefold():
                            ui.label(d.exact_part).classes('text-sm').style(_MUTED)
                    info = [', '.join(map(_human, d.required_sheet_roles)), _component_count(c), _fact(c)]
                    ui.label(' · '.join(filter(None, info))).classes('text-sm').style(_MUTED)

    search.on_value_change(render)
    role.on_value_change(render)
    render()


def _document(title: str, url: str | None) -> None:
    if url:
        parsed = urlsplit(url)
        if parsed.scheme in {'https', 'http'} and parsed.hostname:
            ui.link(title, url, new_tab=True)
            return
    ui.label(title)


def _part_link(part) -> str | None:
    for token, attribute in ((part.symbol, 'symbol_name'), (part.footprint, 'footprint_name')):
        library, _, item = token.partition(':')
        bundle = get_part(library)
        if (bundle and bundle.tier == Tier.VENDORED and bundle.manifest.name == library
                and getattr(bundle.manifest, attribute) == item):
            return f'/parts/{library}'
    return None


def _bom(circuit: catalog.Circuit) -> None:
    rows = catalog.bom_rows(circuit.expansion)
    for assembled, heading in ((True, 'Assembly'), (False, 'PCB features (not assembled)')):
        group = [row for row in rows if row.part.assembly == assembled]
        if not group:
            continue
        ui.label(heading).classes('font-semibold')
        with ui.element('div').classes('w-full overflow-x-auto'), ui.element('table').classes(
                'w-full text-left text-sm').style('min-width:680px;table-layout:fixed'):
            with ui.element('thead'), ui.element('tr'):
                for name, width in [('Refs', 14), ('Qty', 7), ('Role', 18), ('Value', 17), ('Footprint', 24), ('Sourcing', 20)]:
                    with ui.element('th').classes('p-2').style(f'width:{width}%'):
                        ui.label(name).style(_MUTED)
            with ui.element('tbody'):
                for row in group:
                    part = row.part
                    with ui.element('tr').classes('align-top').style('border-top:1px solid var(--kc-border)'):
                        for value in (', '.join(row.refs), str(len(row.refs)), _human(part.recipe_role or 'component')):
                            with ui.element('td').classes('p-2'):
                                ui.label(value)
                        with ui.element('td').classes('p-2'):
                            if link := _part_link(part):
                                ui.link(part.value, link)
                            else:
                                ui.label(part.value)
                        with ui.element('td').classes('p-2'):
                            ui.label(part.footprint)
                        with ui.element('td').classes('p-2'):
                            if part.mpn or part.datasheet:
                                _document(part.mpn or 'Datasheet', part.datasheet)
                            if part.sourcing_note:
                                ui.label(part.sourcing_note)
    accessories = [(r.refs, a, qty) for r in rows for a, qty in r.accessories]
    if accessories:
        ui.label('Hand-fit accessories').classes('font-semibold')
        for refs, item, qty in accessories:
            _document(f'{qty} × {item.mpn} ({item.lcsc}) for {", ".join(refs)}', item.datasheet)


def _specifications(circuit: catalog.Circuit) -> None:
    d, example = circuit.definition, circuit.expansion
    if example.parameters:
        ui.label('Configuration').classes('font-semibold')
        ui.label(' · '.join(_parameter(k, v) for k, v in example.parameters.items() if v is not None))
    if d.rated_output_current_a is not None:
        ui.label(f'Rated output current: {d.rated_output_current_a:g} A')
    for name, current in d.supply_current_reservations_a.items():
        ui.label(f'Budget reservation ({name}): {current:g} A')
    if d.external_interface_protocols:
        ui.label('Protocols: ' + ', '.join(d.external_interface_protocols))
    if d.ports:
        ui.label('Ports').classes('font-semibold')
        for port in d.ports:
            net = catalog.port_net(example, port)
            text = f'{port.name} ({port.direction}) → {net or "Not exposed"}'
            if port.default_tie:
                text += f' · default tie to {port.default_tie}'
            if port.supply_voltage_range_v:
                low, high = port.supply_voltage_range_v
                text += f' · reviewed supply {low:g}–{high:g} V'
            ui.label(text)
    if {'usb_dp', 'usb_dm'} <= example.selection.port_bindings.keys():
        ui.label('USB data ends at these ports. A matching USB peer is required off this board.')
    if d.electrical_assertions:
        ui.label('Electrical requirements').classes('font-semibold')
        for assertion in d.electrical_assertions:
            ui.label(assertion.message)
    if d.placement_constraints:
        ui.label('Placement and routing targets').classes('font-semibold')
        for rule in d.placement_constraints:
            facts = [_human(rule.kind), rule.role, *(_parameter(k, v) for k, v in rule.parameters.items())]
            ui.label(' · '.join(filter(None, facts)))
    if d.source_documents:
        ui.label('Sources').classes('font-semibold')
        for source in d.source_documents:
            _document(' · '.join(filter(None, [source.title, source.revision, ', '.join(source.sections)])), source.url)


def _section(title: str, anchor: str):
    ui.link_target(anchor).style('scroll-margin-top:80px')
    ui.label(title).classes('text-lg font-bold text-white')


def render_detail(recipe_id: str) -> None:
    circuit = catalog.get_circuit(recipe_id)
    if not circuit:
        ui.label('Circuit not found').classes('text-2xl font-bold text-white')
        ui.link('Circuit library', '/circuits')
        return
    assets = catalog.reference_assets(circuit)
    ui.label(circuit.title).classes('text-2xl font-bold text-white')
    ui.label(circuit.recipe).classes('font-mono').style(_MUTED)
    info = [_identity(circuit), _component_count(circuit)]
    if assets:
        info.extend([f'{assets.width_mm:g} × {assets.height_mm:g} mm', f'{assets.copper_layers} layers'])
    ui.label(' · '.join(filter(None, info)))
    ui.label('Routed reference layout. Not fabrication approval.' if assets else 'Reference files unavailable').style(_MUTED)
    with ui.row().classes('gap-4'):
        if assets:
            for title, anchor, _ in _VIEWS:
                ui.link(title, '#' + anchor)
        ui.link('Bill of materials', '#bom')
        ui.link('Specifications', '#specs')
    if assets:
        for title, anchor, filename in _VIEWS:
            with ui.card().classes('w-full min-w-0 gap-2').style(_SURFACE):
                _section(title, anchor)
                url = f'/circuit-preview/{circuit.recipe}/{filename}'
                KiCanvasView([KiCanvasSource(url, filename)], height='', style='height:clamp(360px, 62vh, 720px)')
    with ui.card().classes('w-full min-w-0 gap-2').style(_SURFACE):
        _section('Bill of materials', 'bom')
        _bom(circuit)
    with ui.card().classes('w-full min-w-0 gap-2').style(_SURFACE):
        _section('Specifications', 'specs')
        _specifications(circuit)
