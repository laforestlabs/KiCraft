"""Passive numbered connector fanout, with independent endpoint proof."""
from __future__ import annotations

import re

from .architecture_intent import ArchitectureIntent
from .lowering import registered_lowerers
from .models import FunctionalSpec
from .part_identity import class_key, physical_inventory_record, reviewed_header_geometry, reviewed_part
from .reviewed_composition import ReviewedDraft, breakout_header_descriptor

QUESTION = 'Which contact side, header style and passive pin mapping should the breakout use?'
PROFILE = ('Bottom-contact flip-lock flex connector, one straight male 2.54 mm header row. '
           'One-to-one by pin number; check cable orientation and mating geometry before use. '
           'Continuity only; no powered operation or signal-integrity guarantee.')
FABRICATION_HOLD = 'Verify flex cable contact side, insertion clearance and pin numbering before fabrication.'
_FLEX = {'fpc-connector', 'ffc-connector', 'fpc-ffc-connector'}
_HEADER = {'pin-header', 'header'}


def flex_descriptor(name):
    """A dimensional description is not an order. Check both dimensions against the actual jack."""
    match = re.fullmatch(
        r'(\d+)[- ](?:pin|contact) (\d+(?:\.\d+)?)\s*mm[- ]pitch (?:FPC/FFC|FPC|FFC) connector',
        name, re.I,
    )
    if not match:
        return False
    jack = next(item for item in registered_lowerers() if 'fpc-connector' in item.families)
    record = reviewed_part(jack.reviewed_exact_part)
    pitch = re.search(r'(\d+(?:\.\d+)?) mm-pitch', record.package)
    return bool(pitch and int(match[1]) == len(record.contacts) and float(match[2]) == float(pitch[1]))


def check_constraints(text):
    if re.search(r'\b(?:top[- ]?(?:side|contact)|dual[- ]contact|female|socket|right[- ]angle|'
                 r'horizontal|double[- ]row|two[- ]row|mirror\w*|swap\w*|reverse\w*|remap\w*|'
                 r'impedance|differential|high[- ]speed|shielded|powered|strain relief|'
                 r'pin\s*\d+\s*(?:to|->|→)|no bottom|not bottom)\b', text, re.I):
        raise ValueError('Check mating orientation, pin assignment and operating constraints against the passive fanout.')


def prepare(source):
    if source.assumptions or source.form_factor or not re.search(r'\b(?:break[- ]?out|fan[- ]?out)\b', source.goal, re.I):
        raise ValueError('Requires passive breakout intent without additional operating or mechanical assumptions')
    check_constraints(' '.join([source.goal, *source.constraints]))
    if any(class_key(name) not in _FLEX | _HEADER and not breakout_header_descriptor(name) and not flex_descriptor(name)
           for name in source.named_parts):
        raise ValueError('A specified order requires independent mating review')
    ids = {'flex': [], 'header': []}
    seen = set()
    widths = {}
    for row in source.obligations:
        if row.kind in {'physical', 'quantity'}:
            key = class_key(row.component_class if row.kind == 'physical' else row.subject)
            if key not in _FLEX | _HEADER or (row.kind == 'quantity' and row.minimum != 1):
                raise ValueError('Expected one flex connector and one header')
            side = 'flex' if key in _FLEX else 'header'
            field = row.kind
        elif (row.kind == 'conversion'
              and re.fullmatch(r'(?:fpc-ffc|ffc|fpc)-(?:connector-)?(?:pin|contact)', class_key(row.input_kind))
              and re.fullmatch(r'(?:pin-)?header-(?:pin|position|contact)', class_key(row.output_kind))
              and re.fullmatch(
                  r'(?:(?:passive|direct)-)?(?:one-to-one|pin-for-pin)-(?:pin-|signal-)?'
                  r'(?:breakout|mapping|connection)(?:-preserving-pin-order)?'
                  r'|break-out-connector-(?:contact|pin)-to-corresponding-header-(?:position|pin)-in-order',
                  class_key(row.behavior))):
            # The complete contact graph, not the connector name, proves this claim.
            side, field = 'flex', 'mapping'
        elif row.kind == 'quantitative' and row.relation == 'equal':
            match = re.fullmatch(r'((?:pin-)?header|(?:(?:fpc-ffc|fpc|ffc)-)?connector)-(?:pin-|contact-)?(pitch|pin|contact|position|count|row)', class_key(row.quantity))
            if not match:
                raise ValueError('Unsupported connector dimension')
            side = 'header' if match[1].endswith('header') else 'flex'
            field = match[2]
            unit = class_key(row.unit)
            if field == 'pitch':
                pitch = row.value * {'mm': 1, 'inch': 25.4, 'in': 25.4, 'inches': 25.4}.get(row.unit.casefold(), 0)
                if abs(pitch - (2.54 if side == 'header' else 0.5)) > 1e-9:
                    raise ValueError('Connector pitch mismatch')
            elif field == 'row':
                if side != 'header' or unit != 'row' or row.value != 1:
                    raise ValueError('Requires one header row')
            else:
                if unit not in {'pin', 'contact', 'position'}:
                    raise ValueError('Unverified contact count unit')
                field = 'width'
                if not row.value.is_integer() or not 1 <= row.value <= 256:
                    raise ValueError('Connector width must be a positive whole contact count')
                widths[side] = int(row.value)
        else:
            raise ValueError(f'{row.original_obligation_id}: additional function beyond straight-through wiring')
        if (side, field) in seen:
            raise ValueError('Ambiguous connector multiplicity')
        seen.add((side, field))
        ids[side].append(row.original_obligation_id)
    if not {('flex', 'physical'), ('header', 'physical'), ('flex', 'pitch'), ('header', 'pitch'), ('flex', 'width')} <= seen:
        raise ValueError('Missing physical connector, pitch or contact count')
    jack = next(item for item in registered_lowerers() if 'fpc-connector' in item.families)
    width = widths['flex']
    if len(reviewed_part(jack.reviewed_exact_part).contacts) != width or widths.get('header', width) != width:
        raise ValueError('No matching one-to-one connector widths')
    spec = FunctionalSpec(blocks=[dict(name=side.upper(), purpose='Passive contacts', category='interface',
                                      obligation_ids=keys) for side, keys in ids.items()],
                          connections=[dict(from_block='FLEX', to_block='HEADER', signal_type='bus',
                                            description='Straight-through numbered contacts')], obligations=source.obligations)
    arch = ArchitectureIntent(
        sheets=[dict(name='FANOUT', stem='FANOUT', role='interface', function='Passive connector fanout')],
        requirements=[dict(id=side, sheet='FANOUT', role='connector', functional_blocks=[side.upper()],
                           obligation_ids=ids[side], **fields) for side, fields in (
                               ('flex', dict(family='fpc-connector', exact_part=jack.reviewed_exact_part, parameters={'pitch_mm': 0.5})),
                               ('header', dict(family='pin-header', parameters={'rows': 1, 'gender': 'male'})))],
        signals=[{'name': f'CONTACT_{i}', 'from': f'flex.pin{i}', 'to': f'header.pin{i}'} for i in range(1, width + 1)],
        obligations=source.obligations,
    )
    return ReviewedDraft(spec, arch)


def verify(bom):
    if len(bom.parts) != 2 or bom.no_connect_pins:
        raise ValueError('Expected exactly two fully connected parts')
    inventory = {}
    for part in bom.parts:
        record = physical_inventory_record(mpn=part.mpn, symbol=part.symbol, footprint=part.footprint)
        if not record or not part.mpn:
            raise ValueError('Unverified connector identity')
        if record.family == 'fpc-connector' and 'bottom-contact' in record.package:
            inventory['flex'] = part.ref, record.contacts
        elif reviewed_header_geometry(record) == (1, 'male'):
            inventory['header'] = part.ref, record.contacts
    if set(inventory) != {'flex', 'header'}:
        raise ValueError('Missing bottom-contact flex connector or straight header')
    flex, pins = inventory['flex']
    header, positions = inventory['header']
    expected = {frozenset(((flex, i), (header, i))) for i in pins}
    actual = {frozenset((p.ref, p.pin) for p in net.endpoints) for net in bom.connections}
    if (flex == header or set(pins) != set(positions) or expected != actual or len(actual) != len(bom.connections)
            or len({net.net_name for net in bom.connections}) != len(expected)
            or any(len(net.endpoints) != 2 for net in bom.connections)):
        raise ValueError('Missing, swapped or shorted breakout contacts')
