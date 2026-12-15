"""A reviewed, low-speed R-2R DAC operating point."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from .reviewed_composition import ReviewedDraft

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.models import BOM, FunctionalSpec, IntentSlot
from kicraft.design.part_identity import reviewed_part


QUESTION = "What input logic levels, buffer supply, and output span and load should the DAC use?"
PROFILE = (
    "Eight low-impedance push-pull inputs at 0/3.3 V, sharing ground with an external regulated "
    "5 V supply; static or slowly changing codes; a ground-referenced resistive output load of at "
    "least 100 kΩ. Nominal full scale is 3.287 V, with neither exact zero nor 8-bit accuracy "
    "guaranteed. Logic header contacts 1–8 are D0 (LSB) through D7 (MSB); the four-contact header "
    "has 5 V input, ground, analog output, and a second shared ground, in that order."
)

_LOGIC = "PM254V-11-08-H85"
_IO = "B-2100S04P-A110"
_R = "RT0603BRD0710KL"
_2R = "RT0603BRD0720KL"
_AMP = "MCP6001T-I/OT"
_BYPASS = "CL10B104KO8NNNC"
_BITS = 8
_ORDERS = {_LOGIC: 1, _IO: 1, _R: _BITS - 1, _2R: _BITS + 1, _AMP: 1, _BYPASS: 1}


def _words(value: str) -> list[str]:
    return sorted(re.findall(r"[a-z0-9]+", value.casefold()))


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Construct the typed proposal only for the caller's reviewed operating point."""

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed DAC mechanical or operating constraint")
    if {p.casefold() for p in source.named_parts} - {p.casefold() for p in _ORDERS}:
        raise ValueError("no reviewed DAC implementation for the exact order")

    owners = {}
    for row in source.obligations:
        match row.kind:
            case "physical" if row.component_class in {"pin-header", "resistor-network", "op-amp"}:
                key = row.component_class
            case "quantity" if _words(row.subject) == ["header", "inputs", "logic", "on", "the"]:
                if row.minimum > _BITS:
                    raise ValueError(f"{row.original_obligation_id}: unsupported DAC input count")
                key = "inputs"
            case "conversion" if (
                _words(row.input_kind) == ["bits", "eight", "input", "logic"]
                and _words(row.output_kind) == ["amp", "analog", "buffered", "op", "voltage"]
                and _words(row.behavior)
                == [
                    "2r",
                    "amp",
                    "an",
                    "analog",
                    "buffer",
                    "conversion",
                    "digital",
                    "ladder",
                    "op",
                    "output",
                    "r",
                    "to",
                    "with",
                ]
            ):
                key = "conversion"
            case "negative" if row.absent_class == "microcontroller":
                key = "no_controller"
            case _:
                raise ValueError(f"{row.original_obligation_id}: unsupported DAC obligation")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: ambiguous DAC obligation {key!r}")
        owners[key] = row.original_obligation_id
    required = {"pin-header", "inputs", "resistor-network", "op-amp", "conversion"}
    if missing := required - owners.keys():
        raise ValueError(f"missing DAC obligations: {sorted(missing)}")

    logic_ids = [owners["pin-header"], owners["inputs"]]
    ladder_ids = [owners["resistor-network"], owners["conversion"]]
    buffer_ids = [owners["op-amp"], owners["conversion"]]
    spec = FunctionalSpec(
        blocks=[
            dict(
                name="LOGIC",
                category="interface",
                purpose="Eight logic input contacts",
                obligation_ids=logic_ids,
            ),
            dict(
                name="LADDER",
                category="process",
                purpose="Passive R-2R conversion",
                obligation_ids=ladder_ids,
            ),
            dict(
                name="BUFFER",
                category="drive",
                purpose="Unity-gain analog output buffer",
                obligation_ids=buffer_ids,
            ),
            dict(
                name="IO",
                category="interface",
                purpose="External 5 V input, analog output and returns",
            ),
        ],
        connections=[
            dict(from_block="LOGIC", to_block="LADDER", signal_type="bus", description="D0–D7"),
            dict(from_block="LADDER", to_block="BUFFER", signal_type="analog"),
            dict(from_block="BUFFER", to_block="IO", signal_type="analog"),
            dict(
                from_block="IO", to_block="BUFFER", signal_type="power", description="External 5 V"
            ),
            dict(from_block="IO", to_block="BUFFER", signal_type="ground"),
            dict(from_block="IO", to_block="LADDER", signal_type="ground"),
            dict(from_block="IO", to_block="LOGIC", signal_type="ground"),
        ],
        assumptions=[PROFILE],
        obligations=source.obligations,
    )
    return ReviewedDraft(
        spec,
        ArchitectureIntent(
            sheets=[
                dict(name="MAIN", stem="MAIN", role="main", function="Analog output buffer"),
                dict(name="LADDER", stem="LADDER", role="ladder", function="R-2R conversion"),
                dict(name="LOGIC", stem="LOGIC", role="logic", function="Eight logic inputs"),
                dict(
                    name="IO", stem="IO", role="interface", function="Power input and analog output"
                ),
            ],
            requirements=[
                dict(
                    id="logic",
                    sheet="LOGIC",
                    role="connector",
                    family="pin-header",
                    exact_part=_LOGIC,
                    functional_blocks=["LOGIC"],
                    obligation_ids=logic_ids,
                ),
                dict(
                    id="ladder",
                    sheet="LADDER",
                    role="analog_block",
                    family="r2r-ladder",
                    functional_blocks=["LADDER"],
                    obligation_ids=ladder_ids,
                    parameters=dict(
                        bits=_BITS,
                        r_value=10000,
                        two_r_value=20000,
                        series_exact_part=_R,
                        branch_exact_part=_2R,
                    ),
                    ties={"gnd": "GND"},
                ),
                dict(
                    id="buffer",
                    sheet="MAIN",
                    role="analog_block",
                    family="mcp6001-follower",
                    exact_part=_AMP,
                    functional_blocks=["BUFFER"],
                    obligation_ids=buffer_ids,
                    supply_bindings={"vdd": "VDD_5V"},
                ),
                dict(
                    id="io",
                    sheet="IO",
                    role="connector",
                    family="pin-header",
                    exact_part=_IO,
                    functional_blocks=["IO"],
                    ties={"pin2": "GND", "pin4": "GND"},
                ),
            ],
            power={"rails": {"VDD_5V": {"voltage": 5.0, "from": "io.pin1"}}},
            signals=[
                {"name": f"D{bit}", "from": f"logic.pin{bit + 1}", "to": f"ladder.bit{bit}"}
                for bit in range(_BITS)
            ]
            + [
                {"name": "LADDER_OUT", "from": "ladder.output", "to": "buffer.input"},
                {"name": "ANALOG_OUT", "from": "buffer.output", "to": "io.pin3"},
            ],
            assumptions=[PROFILE],
            obligations=source.obligations,
        ),
    )


def verify(bom: BOM) -> None:
    """Check the physical bit weights, real supply/return and unity feedback paths."""
    counts = Counter((p.mpn or "").casefold() for p in bom.parts)
    if counts != {mpn.casefold(): count for mpn, count in _ORDERS.items()} or bom.no_connect_pins:
        raise ValueError("incorrect DAC component orders/counts or unexpected no-connects")
    by_order = defaultdict(list)
    contacts = set()
    for part in bom.parts:
        order = reviewed_part(part.mpn)
        if (
            order is None
            or (part.symbol, part.footprint) != (order.symbol, order.footprint)
            or part.lcsc not in (None, order.lcsc)
        ):
            raise ValueError(f"incorrect DAC package or order for {part.ref}")
        by_order[part.mpn.casefold()].append(part.ref)
        contacts.update((part.ref, pin) for pin in order.contacts)

    nets = defaultdict(set)
    pin_net = {}
    sheets = {part.ref: part.sheet for part in bom.parts}
    for net in bom.connections:
        for endpoint in net.endpoints:
            contact = endpoint.ref, endpoint.pin
            if contact in pin_net or sheets.get(endpoint.ref) != net.sheet:
                raise ValueError("duplicated DAC contact or wrong sheet")
            pin_net[contact] = net.net_name
            nets[net.net_name].add(contact)
    if pin_net.keys() != contacts:
        raise ValueError("missing or unknown DAC contact")

    (logic,) = by_order[_LOGIC.casefold()]
    (io,) = by_order[_IO.casefold()]
    (amp,) = by_order[_AMP.casefold()]
    (bypass,) = by_order[_BYPASS.casefold()]
    if nets[pin_net[io, "1"]] != {(io, "1"), (amp, "5"), (bypass, "1")}:
        raise ValueError("incorrect DAC supply path to buffer and bypass")
    ground = pin_net[io, "2"]
    returns = {(io, "2"), (io, "4"), (amp, "2"), (bypass, "2")}
    if not returns <= nets[ground] or len(nets[ground]) != len(returns) + 1:
        raise ValueError("incorrect DAC common return")
    (termination,) = nets[ground] - returns
    if nets[pin_net[io, "3"]] != {(io, "3"), (amp, "1"), (amp, "4")}:
        raise ValueError("incorrect DAC analog egress or unity feedback")

    series = set(by_order[_R.casefold()])
    branches = set(by_order[_2R.casefold()])

    def other_net(contact):
        ref, pin = contact
        return pin_net[ref, "2" if pin == "1" else "1"]

    # Walk the resistor chain starting at the follower's non-inverting contact.
    # Names and resistor numbering are irrelevant; D7 has no series resistor ahead of it.
    node = pin_net[amp, "3"]
    for pad in range(_BITS, 0, -1):
        bit = logic, str(pad)
        peers = nets[pin_net[bit]] - {bit}
        if len(peers) != 1:
            raise ValueError(f"incorrect DAC bit contact D{pad - 1}")
        (branch,) = peers
        if branch[0] not in branches or other_net(branch) != node or pin_net[bit] == node:
            raise ValueError(f"incorrect DAC ladder bit weight for D{pad - 1}")
        branches.remove(branch[0])
        if pad == 1 and (branches != {termination[0]} or other_net(termination) != node):
            raise ValueError("incorrect DAC ladder ground termination")
        next_contacts = {contact for contact in nets[node] if contact[0] in series}
        if len(nets[node]) != 3 or len(next_contacts) != (pad > 1):
            raise ValueError("incorrect DAC ladder series chain")
        if pad > 1:
            (link,) = next_contacts
            series.remove(link[0])
            following = other_net(link)
            if following == node:
                raise ValueError("shorted DAC ladder series resistor")
            node = following
