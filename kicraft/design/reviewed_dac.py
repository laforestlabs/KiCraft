"""A reviewed, low-speed R-2R DAC operating point."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from .reviewed_composition import ReviewedDraft, verify_crossings

from kicraft.design.architecture_intent import ArchitectureIntent, IntentRequirement
from kicraft.design.models import (
    Architecture, BOM, CircuitRequirement, ConversionObligation, FunctionalSpec, IntentSlot,
)
from kicraft.design.part_identity import class_key, lowerer_witnesses_physical_class, reviewed_part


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
ANALOG_OUTPUT_PROTOCOL = "analog-voltage-output"
_LADDER_FAMILY = "r2r-ladder"

_WIDTH = rf"(?:{_BITS}|eight)"
_INPUTS = re.compile(
    rf"(?:(?P<width>{_WIDTH})(?: bit)? )?"
    r"(?:(?:digital )?logic (?:inputs?(?: bits?)?|bits?)|digital (?:inputs?|code)|digital logic(?: signals?)?)"
)
_OP_AMP = r"(?:op amp|operational amplifier)"
_ANALOG = r"analog (?:voltage(?: signal)?|signal)"
_BUFFER = (
    rf"{_OP_AMP} (?:buffered (?:analog )?output|"
    r"(?:unity gain )?(?:(?:output |voltage )?buffer(?:ing)?|voltage follower))"
)
_OUTPUT = re.compile(
    rf"(?:(?P<buffer>{_OP_AMP} buffered) )?(?:{_ANALOG}(?: output)?|analog output)"
    rf"(?P<buffered_by> buffered (?:by|with) (?:an? )?{_OP_AMP})?"
)
_LADDER = r"r ?2 ?r (?:resistor )?ladder"
_DAC = r"(?:dac|digital to analog (?:converter|conversion))"
_LADDER_METHOD = rf"(?:using|via|through) (?:an? )?{_LADDER}"
_LADDER_TOPOLOGY = re.compile(
    rf"(?:{_WIDTH} bits? )?(?:{_LADDER}(?: {_DAC}| conversion)?|{_DAC} {_LADDER_METHOD})"
)
_LADDER_TRANSFER = re.compile(
    rf"convert (?:the )?(?:{_WIDTH} )?(?:digital )?(?:logic inputs?(?: state)?|input code) "
    rf"(?:to (?:an? )?(?P<direct>.+) {_LADDER_METHOD}|{_LADDER_METHOD}(?: to (?:an? )?(?P<after>.+))?)"
)
_BUFFER_STAGE = re.compile(
    rf"(?: (?:with|followed by|and) (?:an? )?{_BUFFER}|"
    rf"(?: and|, then) buffer (?:(?:the )?(?:analog )?output|it) (?:using|with) (?:an? )?{_OP_AMP})$"
)
_CONTACT_COUNT = re.compile(
    r"(?:(?:logic input )?(?:pin )?header (?:pin|contact|position)s?(?: count)?|"
    r"(?:pin|contact|position)s? (?:of|on) (?:the )?(?:logic input )?(?:pin )?header)"
)


def _phrase(value: str) -> str:
    return " ".join(re.sub(r"[-‐‑–]", " ", value.casefold()).split())


def matches_conversion(row: ConversionObligation) -> bool:
    """Match the reviewed passive ladder with a voltage follower, not DACs in general."""
    output = _OUTPUT.fullmatch(_phrase(row.output_kind))
    if not output or not _INPUTS.fullmatch(_phrase(row.input_kind)):
        return False
    core = _phrase(row.behavior).removesuffix(".")
    buffer = _BUFFER_STAGE.search(core)
    if buffer:
        core = core[:buffer.start()]
    buffered = bool(buffer or output["buffer"] or output["buffered_by"])
    if _LADDER_TOPOLOGY.fullmatch(core) or re.fullmatch(rf"convert {_LADDER_METHOD}", core):
        return buffered
    if not (transfer := _LADDER_TRANSFER.fullmatch(core)):
        return False
    if target := transfer["direct"] or transfer["after"]:
        target_output = _OUTPUT.fullmatch(target)
        return bool(target_output and (buffered or target_output["buffer"] or target_output["buffered_by"]))
    return buffered


def _physical_key(component_class: str) -> str | None:
    key = class_key(component_class)
    if key == "pin-header":
        return key
    if key in {"op-amp", "operational-amplifier"}:
        return "op-amp"
    if key == "resistor" or lowerer_witnesses_physical_class("r2r-ladder@1", component_class):
        return "resistor-network"
    return None


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Construct the typed proposal only for the caller's reviewed operating point."""

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed DAC mechanical or operating constraint")
    orders = {p.casefold() for p in _ORDERS}
    owners = {}
    eight_inputs = False
    for row in source.obligations:
        match row.kind:
            case "physical" if (physical := _physical_key(row.component_class)):
                key = physical
            case "quantity" if class_key(row.subject) == "pin-header" and row.minimum == 1:
                key = "header-count"
            case "quantity" if _physical_key(row.subject) == "op-amp" and row.minimum == 1:
                key = "buffer-count"
            case "quantity" if re.fullmatch(
                r"(?:digital )?logic inputs?(?: (?:on|of) (?:the )?(?:pin )?header)?",
                _phrase(row.subject),
            ):
                if row.minimum > _BITS:
                    raise ValueError(f"{row.original_obligation_id}: unsupported DAC input count")
                eight_inputs |= row.minimum == _BITS
                key = "inputs"
            case "quantitative" if (
                _phrase(row.quantity) in {"logic inputs", "digital logic inputs", "logic input channels", "dac input bits"}
                and row.relation == "equal" and row.value == _BITS
                and class_key(row.unit) in {"input", "bit", "pin", "channel"}
            ):
                eight_inputs = True
                key = "inputs"
            case "quantitative" if (
                _CONTACT_COUNT.fullmatch(_phrase(row.quantity))
                and class_key(row.unit) in {"pin", "contact", "position"}
            ):
                minimum, maximum = (
                    (row.minimum, row.maximum) if row.relation == "range" else
                    (row.value if row.relation != "maximum" else None,
                     row.value if row.relation != "minimum" else None)
                )
                if (
                    any(bound < 1 or bound != round(bound)
                        for bound in (minimum, maximum) if bound is not None)
                    or (minimum is not None and minimum > _BITS)
                    or (maximum is not None and maximum < _BITS)
                ):
                    raise ValueError(f"{row.original_obligation_id}: unsupported DAC header contact count")
                eight_inputs |= minimum == _BITS
                key = "header-width"
            case "conversion" if matches_conversion(row):
                eight_inputs |= bool(_INPUTS.fullmatch(_phrase(row.input_kind))["width"])
                key = "conversion"
            case "external_interface" if row.protocol == ANALOG_OUTPUT_PROTOCOL:
                key = "output-interface"
            case "negative" if row.absent_class == "microcontroller":
                key = "no_controller"
            case _:
                raise ValueError(f"{row.original_obligation_id}: unsupported DAC obligation")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: ambiguous DAC obligation {key!r}")
        owners[key] = row.original_obligation_id
    # A typed R-2R ladder conversion already demands the resistor network.
    required = {"pin-header", "op-amp", "conversion"}
    if missing := required - owners.keys():
        raise ValueError(f"missing DAC obligations: {sorted(missing)}")
    if not eight_inputs or not ({"inputs", "header-width"} & owners.keys()):
        raise ValueError("missing DAC input count")
    if any(p.casefold() not in orders and _physical_key(p) not in (required | {"resistor-network"}) for p in source.named_parts):
        raise ValueError("no reviewed DAC implementation for the exact order")

    logic_ids = [owners[key] for key in ("pin-header", "header-count", "inputs", "header-width") if key in owners]
    ladder_ids = [owners[key] for key in ("resistor-network", "conversion") if key in owners]
    buffer_ids = [owners[key] for key in ("op-amp", "conversion", "buffer-count") if key in owners]
    io_ids = [owners["output-interface"]] if "output-interface" in owners else []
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
                obligation_ids=io_ids,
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
                    family=_LADDER_FAMILY,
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
                    obligation_ids=io_ids,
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


def claims_output_port(intent: ArchitectureIntent, connector: IntentRequirement) -> bool:
    """Permit this typed external interface only on the reviewed buffered connector."""
    if (connector.family, connector.role, (connector.exact_part or "").casefold()) != (
        "pin-header", "connector", _IO.casefold(),
    ):
        return False
    destination = f"{connector.id}.pin3"
    sources = {
        f"{row.id}.output" for row in intent.requirements
        if row.family == "mcp6001-follower" and (row.exact_part or "").casefold() == _AMP.casefold()
    }
    return any(
        signal.from_ref in sources and signal.peers() == [destination]
        for signal in intent.signals
    )


def verifies_output_port(architecture: Architecture, connector: CircuitRequirement, bom: BOM) -> bool:
    """Check the full ladder, follower and egress of this connector, including crossings."""
    egress = connector.ports.get("pin3")
    supply = connector.ports.get("pin1")
    ground = connector.ports.get("pin2")
    if (
        (connector.family, connector.role, (connector.exact_part or "").casefold()) !=
        ("pin-header", "connector", _IO.casefold())
        or not egress or not supply or not ground
        or connector.ports.get("pin4") != ground
        or architecture.rail_voltages.get(supply) != 5.0
    ):
        return False
    buffers = [
        row for row in architecture.requirements
        if row.family == "mcp6001-follower" and (row.exact_part or "").casefold() == _AMP.casefold()
        and row.ports.get("output") == egress and row.ports.get("vdd") == supply
        and row.ports.get("gnd") == ground and row.ports.get("input")
    ]
    if len(buffers) != 1:
        return False
    (buffer,) = buffers
    ladders = [
        row for row in architecture.requirements
        if row.family == _LADDER_FAMILY and row.ports.get("output") == buffer.ports["input"]
    ]
    if len(ladders) != 1:
        return False
    (ladder,) = ladders
    logic_headers = [
        row for row in architecture.requirements
        if row.family == "pin-header" and (row.exact_part or "").casefold() == _LOGIC.casefold()
        and all(
            (net := row.ports.get(f"pin{bit + 1}")) and net == ladder.ports.get(f"bit{bit}")
            for bit in range(_BITS)
        )
    ]
    if len(logic_headers) != 1:
        return False
    (logic,) = logic_headers

    # Verify just this DAC's region. Shared nets elsewhere do not establish any
    # of its paths, but a foreign attachment to the output itself is not part
    # of this reviewed profile and cannot be projected away.
    owners = {connector.id, ladder.id, logic.id}
    refs = {p.ref for p in bom.parts if p.lowering_requirement_id in owners}
    for manifest in bom.recipe_ownership:
        if buffer.id in manifest.requirement_ids:
            refs.update(manifest.refs)
    connections = []
    for net in bom.connections:
        endpoints = net.endpoints if net.net_name == egress else [
            p for p in net.endpoints if p.ref in refs
        ]
        if endpoints:
            connections.append(net.model_copy(update={"endpoints": endpoints}))
    region = bom.model_copy(update={
        "parts": [part for part in bom.parts if part.ref in refs],
        "connections": connections,
        "no_connect_pins": [p for p in bom.no_connect_pins if p.ref in refs],
    })
    try:
        verify_crossings(architecture, region)
        verify(region)
    except ValueError:
        return False
    return True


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
