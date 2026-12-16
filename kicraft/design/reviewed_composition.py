"""Typed proposals and cross-sheet connectivity for reviewed electrical blocks."""

import re
from dataclasses import dataclass
from collections import defaultdict

from .architecture_intent import ArchitectureIntent
from .models import Architecture, BOM, FunctionalSpec


@dataclass(frozen=True)
class ReviewedDraft:
    spec: FunctionalSpec
    architecture: ArchitectureIntent


def composite_port(intent, row, protocol):
    """A candidate graph owner, not authorization. Each proof runs on the actual BOM."""
    from . import reviewed_dac
    from .recipes.usb_c_constant_current import CURRENT_GRANTED_USB_C
    from .usb_identity import USB_C_PORT_PROTOCOL

    if protocol == USB_C_PORT_PROTOCOL:
        if row.family == CURRENT_GRANTED_USB_C.family and row.exact_part == CURRENT_GRANTED_USB_C.exact_part:
            return "current-granted-inlet"
        if row.family == "usb-c-breakout" and row.role == "connector":
            return "passive-fanout"
    if protocol in {reviewed_dac.ANALOG_OUTPUT_PROTOCOL, "analog-signal"} and reviewed_dac.claims_output_port(intent, row):
        return "buffered-output"
    return None


def package_pin_quantity(quantity: str, package: str, count: int) -> bool:
    """Recognize only MCU or matching package lead counts, never connector widths."""
    text = re.sub(r"[-_ ]+", " ", quantity.casefold())
    return bool(re.fullmatch(
        rf"(?:(?:mcu|microcontroller) package|(?:mcu |microcontroller )?{package.casefold()} "
        rf"{count}(?: package)?) (?:pins?|pin count|leads?|lead count)", text,
    ))


def verify_crossings(architecture: Architecture, bom: BOM) -> None:
    """A repeated local label is not a connection between two sheets."""
    declared = {n.name: {p.sheet for p in n.endpoints} for n in architecture.inter_sheet_nets}
    actual = defaultdict(set)
    for net in bom.connections:
        actual[net.net_name].add(net.sheet)
    for net, sheets in actual.items():
        if len(sheets) > 1 and net != "GND" and not sheets <= declared.get(net, set()):
            raise ValueError(f"{net}: unproven inter-sheet connection")


def verify_channel(bom):
    """Check actual paths without relying on net labels, refs, or the lowerer pin list."""
    from collections import Counter

    counts = Counter(p.mpn for p in bom.parts)
    if (
        counts.pop("KH-BNC50-3511", 0) != 2
        or counts.pop("3296W-1-103LF", 0) != 1
        or counts not in ({"C0805C103J5GACTU": 1}, {"C2012C0G1H103JT000N": 1})
        or bom.no_connect_pins
    ):
        raise ValueError("passive channel component count or identity changed")
    owners = {p.ref: (p.lowering_requirement_id, p.lowering_role) for p in bom.parts}
    members = {}
    sheets = {p.ref: p.sheet for p in bom.parts}
    for net in bom.connections:
        for p in net.endpoints:
            if sheets[p.ref] != net.sheet:
                raise ValueError("endpoint assigned to the wrong sheet")
            members.setdefault(net.net_name, []).append((*owners[p.ref], p.pin))
    actual = {frozenset(group) for group in members.values()}
    expected = {
        frozenset({("inlet", "bnc", "1"), ("filter", "trim_pot", "1")}),
        frozenset(
            {
                ("outlet", "bnc", "1"),
                ("filter", "trim_pot", "2"),
                ("filter", "trim_pot", "3"),
                ("filter", "capacitor", "1"),
            }
        ),
        frozenset(
            {
                ("filter", "capacitor", "2"),
                *((side, "bnc", pin) for side in ("inlet", "outlet") for pin in ("2", "3", "4")),
            }
        ),
    }
    if actual != expected or sum(map(len, members.values())) != 13:
        raise ValueError("incorrect signal path, wiper tie or shield return")
    locked = {(p.ref, p.pin, p.net) for p in bom.lowerer_ownership}
    connected = {(p.ref, p.pin, net.net_name) for net in bom.connections for p in net.endpoints}
    if locked != connected or len(locked) != 13:
        raise ValueError("canonical owner and connected endpoints differ")


def breakout_header_descriptor(name: str) -> bool:
    return bool(re.fullmatch(
        r'(?:0?\.10*[- ]?(?:in|inch)|2\.540*[- ]?mm)[- ](?:pin[- ])?headers?', name, re.I,
    ))


def verify_breakout(bom):
    """Amphenol drawing 12401610 rev C, page 1; do not trust signal names."""
    receptacles = [p for p in bom.parts if p.mpn == "12401610E4#2A"]
    headers = {
        p.ref
        for p in bom.parts
        if (p.mpn or "").upper() == "B-2100S04P-A110"
        and p.footprint == "Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical"
    }
    if len(receptacles) != 1 or len(headers) != 4 or len(bom.parts) != 5:
        raise ValueError("incorrect connector inventory")
    jack = receptacles[0].ref
    groups = [
        "A1 A12 B1 B12",
        "A4 A9 B4 B9",
        "A5",
        "B5",
        "A8",
        "B8",
        "A6 B6",
        "A7 B7",
        "A2",
        "A3",
        "B11",
        "B10",
        "B2",
        "B3",
        "A11",
        "A10",
    ]
    nets = {(p.ref, p.pin): n.net_name for n in bom.connections for p in n.endpoints}
    pads = {(ref, str(i)) for ref in headers for i in range(1, 5)}
    if len(nets) != 40 or {(p.ref, p.pin) for p in bom.no_connect_pins} != {(jack, "S1")}:
        raise ValueError("missing contacts or unreviewed shell connection")
    seen = set()
    for group in groups:
        values = {nets.get((jack, p)) for p in group.split()}
        if (
            len(values) != 1
            or None in values
            or seen & values
            or sum(nets.get(p) in values for p in pads) != 1
        ):
            raise ValueError("missing, shorted or duplicated Type-C group")
        seen.update(values)