"""The copper stack a ``.kicad_pcb`` declares, read without importing pcbnew.

Two consumers need this fact outside a pcbnew process: the fab gerber layer list (a
``kicad-cli`` argument) and the router's ``--layers`` (the router runs as a subprocess). Both
read the board file so a design that asked for more than two copper layers is plotted and
routed on the stack it declared, instead of on a constant.
"""

from __future__ import annotations
from contextlib import contextmanager

import re
from pathlib import Path

#: Bytes read when scanning a board's head. A routed board's track list can run to megabytes
#: and the layer block is written before it.
_HEAD_BYTES = 16384

#: The layers signals keep on any stack: a board that carries planes inside routes on the
#: outer pair, which is what KiCraft's front/back copper bookkeeping can represent.
OUTER_COPPER_LAYERS = ("F.Cu", "B.Cu")
USB_FOUR_LAYER_PROFILE = "jlc04161h-3313-usb-review-v1"
_USB_FOUR_LAYER_COPPER = (("F.Cu", "signal"), ("In1.Cu", "power"),
                          ("In2.Cu", "power"), ("B.Cu", "signal"))
_COPPER_ROW = re.compile(r'^\(\s*\d+\s+"(F\.Cu|B\.Cu|In\d+\.Cu)"\s+(\w+)(?:\s|\))')

# Nominal fabrication data, not an asserted tolerance, order, or approval.
# Mask coating above trace (0.6 mil); KiCad 9 does not persist a mask epsilon.
_USB_STACK = (
    ("F.SilkS", "Top Silk Screen", None, None, None),
    ("F.Paste", "Top Solder Paste", None, None, None),
    ("F.Mask", "Top Solder Mask", 0.01524, None, None),
    ("F.Cu", "copper", 0.035, None, None),
    ("dielectric 1", "prepreg", 0.09940, "3313", 4.1),
    ("In1.Cu", "copper", 0.0152, None, None),
    ("dielectric 2", "core", 1.265, "FR4", 4.6),
    ("In2.Cu", "copper", 0.0152, None, None),
    ("dielectric 3", "prepreg", 0.09940, "3313", 4.1),
    ("B.Cu", "copper", 0.035, None, None),
    ("B.Mask", "Bottom Solder Mask", 0.01524, None, None),
    ("B.Paste", "Bottom Solder Paste", None, None, None),
    ("B.SilkS", "Bottom Silk Screen", None, None, None),
)


def _children(text: str):
    """Yield direct KiCad child expressions; never match text inside a quote."""
    head = re.match(r"\(\s*[^\s()]+", text)
    if head is None:
        raise ValueError("missing KiCad expression head")
    start = head.end()
    while start < len(text):
        if text[start].isspace():
            start += 1
        elif text[start] == '(':
            end = _sexpr_end(text, start)
            yield start, end
            start = end
        elif text[start] == ')':
            break
        elif text[start] == '"':
            quoted = re.match(r'"(?:[^"\\]|\\.)*"', text[start:], re.S)
            if quoted is None:
                raise ValueError("unterminated KiCad string")
            start += quoted.end()
        else:
            atom = re.match(r'[^\s()"]+', text[start:])
            start += atom.end()


def _child(text: str, name: str) -> tuple[int, int] | None:
    for start, end in _children(text):
        if re.match(rf"\(\s*{re.escape(name)}(?=\s|\))", text[start:end]):
            return start, end
    return None


def _block(text: str, name: str) -> str:
    if (span := _child(text, name)) is None:
        raise ValueError(f"missing native {name} expression")
    return text[slice(*span)]


def _layer_table(text: str) -> tuple[tuple[str, str], ...]:
    block = _block(text, "layers")
    return tuple(match.groups() for start, end in _children(block)
                 if (match := _COPPER_ROW.match(block[start:end])))


def declared_copper_layers(pcb_path: str | Path) -> list[str]:
    """Copper layers a board file declares, in stack order (F.Cu, In1..InN, B.Cu).

    Empty when the native table cannot be read; callers must treat it as unknown.
    """
    try:
        with open(pcb_path, encoding="utf-8", errors="replace") as handle:
            head = handle.read(_HEAD_BYTES)
        return [name for name, _ in _layer_table(head)]
    except (OSError, ValueError):
        return []


def _sexpr_end(text: str, start: int) -> int:
    """Return the end of a balanced KiCad expression, respecting quoted strings."""
    depth = 0
    quoted = escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if quoted:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced KiCad board expression")


def _stack_properties(expr: str) -> dict[str, str]:
    values = {}
    for start, end in _children(expr):
        match = re.fullmatch(r'\(\s*([^\s()]+)\s+(?:"([^"]*)"|([^\s()]+))\s*\)', expr[start:end])
        if match:
            key, quoted, atom = match.groups()
            if key in values:
                raise ValueError(f"duplicate native stack property {key}")
            values[key] = atom if quoted is None else quoted
    return values


def require_usb_four_layer_stack(pcb_path: str | Path) -> dict:
    """Fail closed on layer types, order and actual native dielectric/material widths."""
    with Path(pcb_path).open(encoding="utf-8") as handle:
        head = handle.read(_HEAD_BYTES)
    if _layer_table(head) != _USB_FOUR_LAYER_COPPER:
        raise ValueError("review USB requires F.Cu / In1.Cu GND / In2.Cu GND / B.Cu native layer table")
    if float(_stack_properties(_block(head, "general")).get("thickness", 0)) != 1.6:
        raise ValueError("review USB requires 1.6 mm nominal board thickness")
    stack = _block(_block(head, "setup"), "stackup")
    layers = []
    for start, end in _children(stack):
        expr = stack[start:end]
        if (name := re.match(r'^\(\s*layer\s+"([^"]+)"', expr)) is None:
            continue
        actual = _stack_properties(expr)
        layers.append((name[1], actual.get("type"), actual))
    if len(layers) != len(_USB_STACK):
        raise ValueError("incomplete review USB native material stack")
    normalized = []
    for (name, kind, thickness, material, epsilon), (actual_name, actual_kind, row) in zip(_USB_STACK, layers):
        if ((name, kind) != (actual_name, actual_kind)
                or (thickness is not None and float(row.get("thickness", 0)) != thickness)
                or (material is not None and row.get("material") != material)
                or (epsilon is not None and float(row.get("epsilon_r", 0)) != epsilon)):
            raise ValueError(f"native {actual_name} is incompatible with {USB_FOUR_LAYER_PROFILE} ({name})")
        normalized.append({"name": name, "type": kind, "thickness_mm": thickness,
                           "material": material, "epsilon_r": epsilon})
    return {"profile": USB_FOUR_LAYER_PROFILE, "board_thickness_mm": 1.6,
            "layers": normalized, "reference_by_signal_layer": {"F.Cu": "In1.Cu"}}


def stamp_usb_four_layer_stack(pcb_path: str | Path) -> None:
    """Stamp a new, un-routed native seed. Downstream boards must validate, not restamp."""
    path = Path(pcb_path)
    text = path.read_text(encoding="utf-8")
    if tuple(name for name, _ in _layer_table(text)) != tuple(name for name, _ in _USB_FOUR_LAYER_COPPER):
        raise ValueError("cannot stamp a non-four-layer USB native seed")
    layers_span = _child(text, "layers")
    layer_table = text[slice(*layers_span)]
    layer_table = re.sub(r'("In[12]\.Cu"\s+)\w+', r'\g<1>power', layer_table)
    text = text[:layers_span[0]] + layer_table + text[layers_span[1]:]
    setup_span = _child(text, "setup")
    if setup_span is None:
        raise ValueError("PCB has no setup block")
    setup = text[slice(*setup_span)]
    if _child(setup, "stackup") is not None:
        require_usb_four_layer_stack(path)
        return
    native = []
    for name, kind, thickness, material, epsilon in _USB_STACK:
        row = f'(layer "{name}" (type "{kind}")'
        if thickness is not None:
            row += f" (thickness {thickness:g})"
        if material is not None:
            row += f' (material "{material}")'
        if epsilon is not None:
            row += f" (epsilon_r {epsilon:g})"
        native.append(row + ")")
    stack = '\n\t\t(stackup\n\t\t\t' + '\n\t\t\t'.join(native) + (
        '\n\t\t\t(copper_finish "None") (dielectric_constraints no)\n\t\t)'
    )
    path.write_text(text[:setup_span[0] + len("(setup")] + stack
                    + text[setup_span[0] + len("(setup"):], encoding="utf-8")
    require_usb_four_layer_stack(path)


@contextmanager
def preserve_usb_review_stamp(source, output, config):
    """Bind every native stamp to the same validated stack and sibling rules."""
    if config.get("usb_stack_profile") != USB_FOUR_LAYER_PROFILE:
        yield
        return
    source, output = Path(source), Path(output)
    require_usb_four_layer_stack(source)
    rules = {}
    for suffix in (".kicad_pro", ".kicad_dru"):
        path = source.with_suffix(suffix)
        rules[suffix] = path.read_bytes() if path.is_file() else None
    if rules[".kicad_pro"] is None:
        raise ValueError(f"missing four-layer native rules {source.with_suffix('.kicad_pro')}")

    def restore():
        for suffix, payload in rules.items():
            path = output.with_suffix(suffix)
            if payload is None:
                path.unlink(missing_ok=True)
            elif not path.is_file() or path.read_bytes() != payload:
                path.write_bytes(payload)

    restore()
    try:
        yield
        require_usb_four_layer_stack(output)
    finally:
        restore()


def stamp_usb_two_layer_stack(pcb_path: str | Path) -> None:
    """Make the new two-layer seed's nominal stack explicit; this is not fab approval."""
    _set_nominal_outer_stackup(pcb_path, copper_mm=0.035, replace=False)


def set_two_ounce_outer_stackup(pcb_path: str | Path) -> None:
    """Declare 0.070 mm finished outer copper on a nominal 1.6 mm seed."""
    _set_nominal_outer_stackup(pcb_path, copper_mm=0.070, replace=True)


def _set_nominal_outer_stackup(pcb_path: str | Path, *, copper_mm: float, replace: bool) -> None:
    """KiCad's Python bindings don't expose stackup item setters."""
    path = Path(pcb_path)
    text = path.read_text(encoding="utf-8")
    layers = tuple(name for name, _ in _layer_table(text))
    four_layer = copper_mm == 0.070 and layers == ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
    if layers != OUTER_COPPER_LAYERS and not four_layer:
        raise ValueError("outer copper stackup requires a supported two- or four-layer board")
    if four_layer and float(_stack_properties(_block(text, "general")).get("thickness", 0)) != 1.6:
        raise ValueError("four-layer 2 oz stackup requires 1.6 mm nominal board thickness")
    setup = _child(text, "setup")
    if setup is None:
        raise ValueError("PCB has no setup block")
    block = text[slice(*setup)]
    existing = _child(block, "stackup")
    if existing is not None:
        if four_layer and not _has_two_ounce_outer_layers(block[slice(*existing)]):
            raise ValueError("four-layer 2 oz cannot replace a different explicit native stackup")
        if four_layer or not replace:
            return
    core_mm = 1.6 - 2 * (0.01 + copper_mm)
    front_inner = back_inner = ""
    core_number = 1
    if four_layer:
        # Nominal non-impedance FR4 stack, not a named laminate or impedance approval.
        # JLCPCB publishes four layers with 2 oz outer / 0.5 oz inner as a supported capability.
        # https://jlcpcb.com/features/4-layer-pcb
        prepreg, inner_mm = 0.2104, 0.0152
        core_mm -= 2 * (prepreg + inner_mm)
        core_number = 2
        front_inner = (
            f'  (layer "dielectric 1" (type "prepreg") (thickness {prepreg:g}) (material "FR4"))\n'
            f'  (layer "In1.Cu" (type "copper") (thickness {inner_mm:g}))\n'
        )
        back_inner = (
            f'  (layer "In2.Cu" (type "copper") (thickness {inner_mm:g}))\n'
            f'  (layer "dielectric 3" (type "prepreg") (thickness {prepreg:g}) (material "FR4"))\n'
        )
    stack = (
        '(stackup\n'
        '  (layer "F.SilkS" (type "Top Silk Screen"))\n'
        '  (layer "F.Paste" (type "Top Solder Paste"))\n'
        '  (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))\n'
        f'  (layer "F.Cu" (type "copper") (thickness {copper_mm:g}))\n'
        f'{front_inner}'
        f'  (layer "dielectric {core_number}" (type "core") (thickness {core_mm:g}) '
        '(material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))\n'
        f'{back_inner}'
        f'  (layer "B.Cu" (type "copper") (thickness {copper_mm:g}))\n'
        '  (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))\n'
        '  (layer "B.Paste" (type "Bottom Solder Paste"))\n'
        '  (layer "B.SilkS" (type "Bottom Silk Screen"))\n'
        '  (copper_finish "None") (dielectric_constraints no)\n'
        ')'
    )
    if existing is not None:
        block = block[:existing[0]] + stack + block[existing[1]:]
    else:
        block = block[:-1] + "\n  " + stack + "\n)"
    path.write_text(text[:setup[0]] + block + text[setup[1]:], encoding="utf-8")


def has_two_ounce_outer_stackup(pcb_path: str | Path) -> bool:
    text = Path(pcb_path).read_text(encoding="utf-8")
    match = re.search(r"\(stackup\s", text)
    if not match:
        return False
    return _has_two_ounce_outer_layers(text[match.start():_sexpr_end(text, match.start())])


def _has_two_ounce_outer_layers(block: str) -> bool:
    return all(re.search(
        rf'\(layer\s+"{re.escape(layer)}"\s+\(type\s+"copper"\)\s+'
        r'\(thickness\s+0\.0*7(?:0*)\s*\)', block
    ) for layer in OUTER_COPPER_LAYERS)
