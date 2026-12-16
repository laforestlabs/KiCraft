"""Opt-in, externally powered MAX485 half-duplex isolated bench link."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import TYPE_CHECKING

from .models import BOM, BOMAccessory, ConversionObligation, FunctionalSpec, IntentSlot
from .part_identity import canonical_physical_features, class_key, reviewed_part

if TYPE_CHECKING:
    from .lowering import LoweringArtifact, RegisteredLowerer
    from .models import CircuitRequirement, RequirementObligation
    from .reviewed_composition import ReviewedDraft


# Pending decisions answered only by explicit acceptance of this entire profile.
PROFILE_DECISIONS = frozenset(["field-supply-source"])
QUESTION = (
    "Should the isolation boundary separate the host logic and return from the RS-485 bus and "
    "field return? Can you confirm independent isolated 5 V supplies, 5 V host logic, and a "
    "short bench link with manual direction and external termination and bias, without an "
    "insulation or working-voltage rating?"
)
PROFILE = (
    "Hypothetical bench assessment only: two independent, externally isolated, regulated, "
    "current-limited SELV supplies, neither return bonded across the barrier. At the ICs both "
    "supplies must stay within 4.75–5.25 V including tolerance, wiring drop and ripple; "
    "allow at least 0.2 A per supply for the link. "
    "Host header pins 1–4: +5 V in, host return, host TX input, host RX output. Use 5 V "
    "push-pull host TX (≤0.4 V low, ≥4.0 V high, within host rails; sink ≥0.55 mA), and a "
    "5 V host RX input (VIL ≥0.8 V, VIH ≤3.5 V, ≤20 μA DC loading). "
    "Isolated power terminal pins 1–2: +5 V in and "
    "field return; bus terminal pins 1–3: MAX485 A (noninverting), B (inverting), field return. "
    "At 0–40 °C, test with both rails established, a ≤1 m twisted-pair point-to-point bench "
    "link and ≤9600 bit/s. The remote endpoint must share the field reference, not the host "
    "return. Provide cable termination and a single compatible idle-bias network externally "
    "as required: verify A−B ≥250 mV at the receiving end when all drivers are off and compliant "
    "driver loading with termination and bias connected. Do not assume open-input fail-safe "
    "also covers a terminated idle bus. Neither termination nor bias is populated on this board. "
    "With power off, remove the shunt to receive (default; bus driver high impedance), or "
    "fit it for transmit (bus driver enabled; receiver off and host RX held at idle high). "
    "In transmit mode the remote driver must be disabled before power is applied and remain "
    "disabled; host TX idles high. No live direction switching, automatic turnaround, hot "
    "plugging, or unpowered signaling. Keep both ground pins on each isolator side connected "
    "close to the package and keep each isolator bypass loop within the manufacturer's "
    "20 mm lead-length limit. Separately verify layout, startup, noise margins and bus behavior. "
    "This is signal-domain isolation, not a PCB "
    "insulation, working-voltage, protection, surge or safety rating."
)

_FAMILY = "isolated-half-duplex-rs485"
_LOWERER = f"{_FAMILY}@1"
_LINK = "link"
_PROFILE_KEY = "external-5v-manual-direction-bench"
_MAX485 = "MAX485ESA+T"
_ISOLATOR = "ADUM1301ARWZ-RL"
_JUMPER = "TSW-102-07-G-S"
_SHUNT = "SNT-100-BL-G"
_SHUNT_ORDER = "C6680974"
_CAP = "CL10B104KO8NNNC"
_RES = "0603WAF1002T5E"
_HOST_HEADER = "B-2100S04P-A110"
_FIELD_POWER = "WJ126V-5.0-02P-14-00A"
_BUS_TERMINAL = "WJ126V-5.0-03P-14-00A"
_ORDERS = {
    _MAX485: "C19738", _ISOLATOR: "C22261", _JUMPER: "C7402729", _CAP: "C66501",
    _RES: "C25804", _HOST_HEADER: "C124378", _FIELD_POWER: "C8404", _BUS_TERMINAL: "C8401",
}
_PORT_DIRECTIONS = (
    ("host_vdd", "input"), ("host_gnd", "passive"),
    ("field_vdd", "input"), ("field_gnd", "passive"),
    ("tx", "input"), ("rx", "output"), ("a", "bidirectional"), ("b", "bidirectional"),
)
_PORTS = tuple(port for port, _ in _PORT_DIRECTIONS)
_HOST_VDD, _HOST_GND = "+5V_HOST", "GND_HOST"
_FIELD_VDD, _FIELD_GND = "+5V_FIELD", "GND"
_LINK_CLASSES = ("rs485-transceiver", "digital-isolator", "jumper")
_LINK_FACTS = (*_LINK_CLASSES, "conversion", "direction", "interface", "jumper-count")
_BUS_FACTS = ("screw-terminal", "bus-contacts", "terminal-count", "terminal-width")
_BUS_CONTACTS = 3
_PROTOCOLS = ("rs-485", "rs485")
_TERMINAL = r"(?:screw-)?terminal(?:-block)?"
_BUS_SIDE = r"(?:rs-485(?:-bus|-line)?|bus|a-b-gnd)"
_CONTACT = r"(?:position|pin|contact)"
_TERMINAL_WIDTH = re.compile(
    rf"(?:(?P<qualifier>{_BUS_SIDE})-)?{_TERMINAL}-{_CONTACT}(?:-count)?"
    rf"|{_CONTACT}-(?:on|of)-(?:the-)?(?:(?P<property_qualifier>{_BUS_SIDE})-)?{_TERMINAL}"
)
_DE_RE = r"de(?:\s*[/&]\s*| and )[/!~]?re"
_DIRECTION = re.compile(
    rf"(?:(?:transceiver )?direction control|(?:rs-?485 )?transmit[/ ]receive direction|"
    rf"{_DE_RE}(?: (?:(?:enable|direction) )?control| (?:direction|mode) selection)?(?: configuration)?|"
    rf"driver(?:[ -]enable)?(?: and |\s*/\s*)receiver[ -]enables?"
    rf"(?: control)?(?: configuration)?(?: \({_DE_RE}\))?)"
)
_UART_SIGNALS = re.compile(
    r"host(?:-side)?-logic(?:-signal(?:ing)?)?|uart(?:-logic)?(?:-signal(?:ing)?)?"
    r"|(?:digital-)?logic(?:-side)?-signal(?:ing)?"
    r"|logic-(?:level-)?serial|logic-level-data|logic-level-(?:serial|transceiver|transmit-and-receive)-signal(?:ing)?"
)
_BUS_SIGNAL = re.compile(
    r"rs-485-a-b-signaling|(?:differential-rs-485|rs-485-differential)"
    r"(?:-a-b)?(?:-bus)?(?:-signal(?:ing)?)?"
)
_OPERATION = (
    r"(?:bidirectional )?(?:half[- ]duplex )?(?:max485 )?"
    r"(?:transceiv(?:e|ing)|transmit and receive serial data|transceiver (?:conversion|operation))"
)
_TRANSCEIVER_BEHAVIOR = re.compile(
    rf"{_OPERATION}(?:(?: (?:using|with) (?:the )?max485)| with galvanic isolation)?"
    r"|(?:bidirectional )?transmit/receive"
    rf"|galvanically isolated {_OPERATION}"
    rf"|{_OPERATION}; galvanic isolation required"
    r"|(?:bidirectional )?half[- ]duplex logic[- ]to[- ]differential signaling"
    r"|transceive signals through the rs-?485 transceiver"
    r"|max485 transceiver converts uart logic signaling to differential rs-?485 signaling;"
    r" de/re jumper configures driver and receiver control"
)
_ISOLATED_DOMAINS = re.compile(
    r"(?:the )?(?:host(?: logic)?|logic)(?: (?:side|domain))? and "
    r"(?:the )?(?:rs-?485(?: bus)?|bus|field)(?: (?:reference )?domains?| sides?)"
)
_PLAIN_BUS = r"rs-485(?:(?:-a-b)?-bus)?"
_TRANSFER_BUS = rf"(?:{_BUS_SIGNAL.pattern}|{_PLAIN_BUS})"
_UART_ENDPOINT = rf"(?:the-)?(?:{_UART_SIGNALS.pattern})"
_BUS_ENDPOINT = rf"(?:the-)?{_TRANSFER_BUS}"
_TRANSFER_ENDPOINTS = re.compile(rf"{_UART_ENDPOINT}-and-{_BUS_ENDPOINT}|{_BUS_ENDPOINT}-and-{_UART_ENDPOINT}")
# Role, reference prefix, exact MPN and schematic value.
_COMPONENTS = (
    ("transceiver", "U", _MAX485, _MAX485),
    ("isolator", "U", _ISOLATOR, _ISOLATOR),
    ("jumper", "J", _JUMPER, _JUMPER),
    ("host_bypass", "C", _CAP, "100nF"),
    ("field_bypass", "C", _CAP, "100nF"),
    ("bus_bypass", "C", _CAP, "100nF"),
    ("direction_pulldown", "R", _RES, "10k"),
    ("host_tx_pullup", "R", _RES, "10k"),
    ("field_ro_pullup", "R", _RES, "10k"),
)
_CONNECTORS = {"host": _HOST_HEADER, "field_power": _FIELD_POWER, "bus": _BUS_TERMINAL}


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _signal_key(text: str) -> str:
    return class_key(text).replace("rs485", "rs-485")


def matches_conversion(row: ConversionObligation) -> bool:
    if not (_UART_SIGNALS.fullmatch(_signal_key(row.input_kind))
            and _BUS_SIGNAL.fullmatch(_signal_key(row.output_kind))):
        return False
    behavior = _normalized(row.behavior).removesuffix(".")
    operation, separator, endpoints = behavior.partition(" between ")
    if not separator:
        return bool(_TRANSCEIVER_BEHAVIOR.fullmatch(operation))
    operation, _, isolation = operation.partition(" with ")
    if not re.fullmatch(_OPERATION, operation):
        return False
    if isolation:
        return isolation == "galvanic isolation" and bool(_ISOLATED_DOMAINS.fullmatch(endpoints))
    return bool(_TRANSFER_ENDPOINTS.fullmatch(_signal_key(endpoints.removesuffix(" with galvanic isolation"))))


def _fact_key(row: RequirementObligation) -> str | None:
    match row.kind:
        case "physical":
            features = canonical_physical_features(row.component_class)
            if "jumper-header" in features:
                return "jumper"
            for feature in (*_LINK_CLASSES, "pin-header"):
                if feature in features:
                    return feature
            if class_key(row.component_class) == "screw-terminal":
                return "screw-terminal"
        case "external_interface" if row.protocol in _PROTOCOLS:
            return "interface"
        case "quantity":
            features = canonical_physical_features(row.subject)
            if features & {"jumper", "jumper-header"} and row.minimum == 1:
                return "jumper-count"
            # Screw terminals count the individual screw contacts, not terminal blocks.
            if class_key(row.subject) == "screw-terminal" and row.minimum <= _BUS_CONTACTS:
                return "terminal-count"
            if (_signal_key(row.subject) == "rs-485-line-contact-on-the-screw-terminal"
                    and row.minimum <= _BUS_CONTACTS):
                return "bus-contacts"
        case "quantitative" if (
            (width := _TERMINAL_WIDTH.fullmatch(_signal_key(row.quantity)))
            and class_key(row.unit) in {"position", "pin", "contact"}
            and row.value == _BUS_CONTACTS
            and row.relation == "equal"
        ):
            if width["qualifier"] or width["property_qualifier"]:
                return "terminal-width"
            return "unqualified-terminal-width"
        case "conversion" if matches_conversion(row):
            return "conversion"
        case "adjustability" if (
            _DIRECTION.fullmatch(re.sub(r"[-_]+", " ", _normalized(row.parameter)).replace("rs 485", "rs485"))
            and ("jumper" in canonical_physical_features(row.mechanism)
                 or re.fullmatch(rf"{_DE_RE} jumper", _normalized(row.mechanism))
                 or class_key(row.mechanism) == "removable-shunt")
        ):
            return "direction"
    return None


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Project typed obligations for assessment only, not approval of PROFILE."""
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint for isolated RS-485")
    named = {part.strip().casefold() for part in source.named_parts}
    allowed = {"max485", _SHUNT.casefold(), *(mpn.casefold() for mpn in _ORDERS)}
    if not named <= allowed:
        raise ValueError("no reviewed isolated RS-485 implementation for the exact named part")

    owners = {}
    for row in source.obligations:
        key = _fact_key(row)
        if key is None:
            raise ValueError(f"{row.original_obligation_id}: unreviewed isolated RS-485 obligation or limit")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: ambiguous or repeated isolated RS-485 obligation")
        owners[key] = row.original_obligation_id
    width = owners.pop("unqualified-terminal-width", None)
    if unqualified := width or owners.get("terminal-count"):
        # The sole requested screw-terminal role is the bus, unless the caller also
        # specifies the field supply terminal. In that case require an explicit bus count.
        if "screw-terminal" not in owners or _FIELD_POWER.casefold() in named:
            raise ValueError(f"{unqualified}: ambiguous isolated RS-485 terminal positions")
    if width is not None:
        if "terminal-width" in owners:
            raise ValueError(f"{width}: ambiguous or repeated isolated RS-485 obligation")
        owners["terminal-width"] = width
    required = {'rs485-transceiver', 'conversion', 'direction'}
    # An explicit interface and device provide a second proof of the requested
    # function. Isolation and manual selection are proposed, not inferred ratings.
    if ('interface' in owners and ('jumper' in owners or 'direction' in owners) and 'screw-terminal' in owners
            and named & {'max485', _MAX485.casefold()}):
        required = set()
    if missing := required - owners.keys():
        raise ValueError(f"missing isolated RS-485 obligations: {sorted(missing)}")

    blocks = (
        ("HOST", "interface", "5 V host logic, power input and reference"),
        ("LINK", "process", "Isolated UART data path, MAX485 and manual direction selector"),
        ("FIELD SUPPLY", "power", "External isolated regulated 5 V input and reference"),
        ("BUS", "interface", "A, B and field reference on separate screw contacts"),
    )
    owned = {
        "HOST": [owners["pin-header"]] if "pin-header" in owners else [],
        "LINK": [owners[key] for key in _LINK_FACTS if key in owners],
        "FIELD SUPPLY": [],
        "BUS": [owners[key] for key in _BUS_FACTS if key in owners],
    }
    spec = FunctionalSpec(
        blocks=[dict(name=name, category=category, purpose=purpose, obligation_ids=owned[name])
                for name, category, purpose in blocks],
        connections=[
            dict(from_block="HOST", to_block="LINK", signal_type="digital", description="Host TX"),
            dict(from_block="LINK", to_block="HOST", signal_type="digital", description="Host RX"),
            dict(from_block="HOST", to_block="LINK", signal_type="power",
                 description="Host regulated supply and return"),
            dict(from_block="FIELD SUPPLY", to_block="LINK", signal_type="power",
                 description="Independent field supply and return"),
            dict(from_block="LINK", to_block="BUS", signal_type="bus",
                 description="Half-duplex A/B with field return"),
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    sheet = "ISOLATED LINK"
    return ReviewedDraft(spec, ArchitectureIntent(
        sheets=[dict(name=sheet, stem="ISOLATED_LINK", role="main",
                     function="Two-domain half-duplex RS-485 bench interface"),
                dict(name="HOST", stem="HOST", role="host", function="Logic and supply header"),
                dict(name="FIELD", stem="FIELD", role="field", function="Field supply input"),
                dict(name="BUS", stem="BUS", role="bus", function="A/B and field return")],
        requirements=[
            dict(id="host", sheet="HOST", family="pin-header", role="power_input", exact_part=_HOST_HEADER,
                 ties={"pin2": _HOST_GND}, functional_blocks=["HOST"], obligation_ids=owned["HOST"]),
            dict(id=_LINK, sheet=sheet, family=_FAMILY, role="bus_interface", exact_part=_MAX485,
                 parameters={"profile": _PROFILE_KEY}, functional_blocks=["LINK"],
                 obligation_ids=owned["LINK"], supply_bindings={"host_vdd": _HOST_VDD, "field_vdd": _FIELD_VDD},
                 reference_bindings={"host_gnd": _HOST_GND, "field_gnd": _FIELD_GND}),
            dict(id="field_power", sheet="FIELD", family="screw-terminal", role="power_input",
                 exact_part=_FIELD_POWER, ties={"negative": _FIELD_GND}, functional_blocks=["FIELD SUPPLY"]),
            dict(id="bus", sheet="BUS", family="screw-terminal", role="connector", exact_part=_BUS_TERMINAL,
                 ties={"pin3": _FIELD_GND}, functional_blocks=["BUS"], obligation_ids=owned["BUS"]),
        ],
        signals=[
            {"name": "HOST_TX", "from": "host.pin3", "to": "link.tx"},
            {"name": "HOST_RX", "from": "link.rx", "to": "host.pin4"},
            {"name": "RS485_A", "from": "link.a", "to": "bus.pin1"},
            {"name": "RS485_B", "from": "link.b", "to": "bus.pin2"},
        ],
        power={"rails": {
            _HOST_VDD: {"voltage": 5, "from": "host.pin1"}, _HOST_GND: {"voltage": 0},
            _FIELD_VDD: {"voltage": 5, "from": "field_power.positive"},
        }},
        obligations=source.obligations,
        assumptions=[PROFILE],
    ))


def _build(requirement: CircuitRequirement) -> LoweringArtifact | None:
    from .lowering import (
        LoweringCalculation, LoweringGroup, LoweringLocalBypass, LoweringNoConnect, LoweringPin,
        _artifact, _require_ports,
    )

    ports = _require_ports(requirement, _PORTS)
    if (
        ports is None or (requirement.exact_part or "").casefold() != _MAX485.casefold()
        or requirement.parameters != {"profile": _PROFILE_KEY}
    ):
        return None
    internal = tuple(f"__KICRAFT_RS485_{requirement.id.upper()}__{suffix}"
                     for suffix in ("DI", "RO", "DE_RE"))
    nets = {net.upper() for net in ports.values()}
    if len(nets) != len(_PORTS) or nets.intersection((*internal, "NC")):
        raise ValueError("isolated RS-485 needs separate nets for both supplies, returns and data paths")
    for row in requirement.obligations:
        if _fact_key(row) not in _LINK_FACTS:
            raise ValueError(f"{row.original_obligation_id}: unreviewed obligation on the isolated RS-485 link")

    hv, hg, fv, fg, tx, rx, a, b = (ports[k] for k in _PORTS)
    di, ro, direction = internal
    # ADuM1301 channels A/B travel host -> field; C travels field -> host.
    # Permanently enable both output banks, strap the unused input LOW and leave its output open.
    # The manual switch selects DE and /RE together locally: no isolator output can drive the strap.
    by_role = {
        "transceiver": {"1": ro, "2": direction, "3": direction, "4": di,
                        "5": fg, "6": a, "7": b, "8": fv},
        "isolator": {"1": hv, "2": hg, "3": tx, "4": hg, "5": rx, "7": hv, "8": hg,
                     "9": fg, "10": fv, "12": ro, "14": di, "15": fg, "16": fv},
        "jumper": {"1": direction, "2": fv},
        "host_bypass": {"1": hv, "2": hg},
        "field_bypass": {"1": fv, "2": fg},
        "bus_bypass": {"1": fv, "2": fg},
        "direction_pulldown": {"1": direction, "2": fg},
        "host_tx_pullup": {"1": hv, "2": tx},
        "field_ro_pullup": {"1": fv, "2": ro},
    }
    groups = []
    for role, prefix, mpn, value in _COMPONENTS:
        record = reviewed_part(mpn)
        code = _ORDERS[mpn]
        if record is None or record.lcsc != code:
            raise ValueError(f"missing exact reviewed isolated RS-485 part {mpn} ({code})")
        groups.append(LoweringGroup(
            role=role, reference_prefix=prefix, value=value, mpn=mpn,
            symbol=record.symbol, footprint=record.footprint, datasheet=record.manufacturer_sources[0],
            sourcing_note=f"LCSC {code}", accessories=(BOMAccessory(
                mpn=_SHUNT, lcsc=_SHUNT_ORDER, quantity=1,
                datasheet="https://www.lcsc.com/datasheet/C6680974.pdf",
            ),) if role == "jumper" else (),
        ))
    return _artifact(
        _LOWERER, requirement, tuple(groups),
        tuple(LoweringPin(role=role, pin=pin, net=net)
              for role, contacts in by_role.items() for pin, net in contacts.items()),
        no_connects=(
            LoweringNoConnect(role="isolator", pin="6", reason="Manufacturer no-connect"),
            LoweringNoConnect(role="isolator", pin="11", reason="Manufacturer no-connect"),
            LoweringNoConnect(role="isolator", pin="13", reason="Unused forward channel B output"),
        ),
        assumptions=(PROFILE,),
        calculations=(
            LoweringCalculation(
                output="manual_direction",
                equation="Open: V(DE and /RE) <= I_leak,total * Rmax; closed: V(DE and /RE) ≈ VDD2",
                inputs={"I_leak,total_uA": 4, "Rmax_ohm": 10100, "VDD2_min_V": 4.75,
                        "VIL,max_V": 0.8, "VIH,min_V": 2.0},
                chosen_value="Open ≤ 41 mV, receives only; closed near field VDD, transmits only",
                tolerance="Two MAX485 logic inputs at ≤2 μA each, 1% pull-down. Open is the default. "
                          "The closed shunt only supplies input leakage and pull-down current.",
            ),
            LoweringCalculation(
                output="receive_logic_margin",
                equation="NH = VOH,min - VIH,min; NL = VIL,max - VOL,max",
                inputs={"VOH,min_V": 3.5, "VOL,max_V": 0.4, "VIH,min_V": 2.0, "VIL,max_V": 0.8},
                chosen_value="MAX485 RO to ADuM1301 VIC: ≥1.5 V high and ≥0.4 V low DC margins",
                tolerance="MAX1487–MAX491 Rev. 10 DC characteristics and ADuM1300/1301 Rev. M Table 1. "
                          "ADuM input leakage and the pull-up load RO low by less than 0.55 mA.",
            ),
        ),
        local_bypasses=tuple(LoweringLocalBypass(
            owner_role=owner, bypass_role=bypass, power_pins=(vdd, "1"), ground_pins=(gnd, "2"),
            max_distance_mm=5,
        ) for owner, bypass, vdd, gnd in (
            ("isolator", "host_bypass", "1", "2"),
            ("isolator", "field_bypass", "16", "15"),
            ("transceiver", "bus_bypass", "8", "5"),
        )),
        named_part_identities=(_SHUNT,),
    )


def lowerer() -> RegisteredLowerer:
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        _LOWERER, frozenset({_FAMILY}), _build,
        external_interface_protocols=_PROTOCOLS,
        parameter_keys=("profile",), required_parameter_keys=("profile",),
        parameter_choices=(("profile", (_PROFILE_KEY,)),), required_exact_part=_MAX485,
        port_keys=_PORTS, required_port_keys=_PORTS, port_directions=_PORT_DIRECTIONS,
        supply_port_keys=("host_vdd", "field_vdd"), reference_port_keys=("host_gnd", "field_gnd"),
    )


def verify(bom: BOM) -> None:
    """Independently witness the complete contact partition and procured shunt."""
    orders = {(_LINK, role): (mpn, value, _LOWERER) for role, _, mpn, value in _COMPONENTS}
    orders.update({(name, "connector"): (mpn, mpn, "pin-header@1" if name == "host" else "screw-terminal@1")
                   for name, mpn in _CONNECTORS.items()})
    refs = {}
    parts = {}
    for part in bom.parts:
        owner = (part.lowering_requirement_id, part.lowering_role)
        if owner not in orders:
            raise ValueError(f"unexpected isolated RS-485 component owner: {owner}")
        role = owner[1] if owner[0] == _LINK else owner[0]
        if role in refs:
            raise ValueError(f"repeated isolated RS-485 component owner: {owner}")
        mpn, value, lowerer_id = orders[owner]
        record = reviewed_part(mpn)
        if (
            part.resolution_source != "lowerer" or part.resolution_id != lowerer_id
            or part.lowering_index != 0 or not part.assembly or record is None or record.lcsc != _ORDERS[mpn]
            or (part.mpn or "").casefold() != mpn.casefold() or part.value.casefold() != value.casefold()
            or (part.symbol, part.footprint) != (record.symbol, record.footprint)
            or (part.lcsc is not None and part.lcsc != _ORDERS[mpn])
        ):
            raise ValueError(f"incorrect isolated RS-485 component identity for {owner}: expected {mpn}")
        accessories = tuple((item.mpn, item.lcsc, item.quantity) for item in part.accessories)
        if accessories != (((_SHUNT, _SHUNT_ORDER, 1),) if role == "jumper" else ()):
            raise ValueError("exactly one SNT-100-BL-G shunt must belong to the direction jumper")
        refs[role] = part.ref
        parts[part.ref] = part
    if len(refs) != len(orders):
        raise ValueError("missing isolated RS-485 components")

    nets = {}
    members = defaultdict(set)
    for net in bom.connections:
        for contact in net.endpoints:
            pad = (contact.ref, contact.pin)
            if contact.ref not in parts or parts[contact.ref].sheet != net.sheet or pad in nets:
                raise ValueError(f"unknown, repeated or wrong-sheet isolated RS-485 contact: {pad}")
            nets[pad] = net.net_name
            members[net.net_name].add(pad)

    accounted = set()

    def connected(path, *contacts):
        pads = {(refs[role], pin) for role, pin in contacts}
        if members.get(nets.get(next(iter(pads)))) != pads:
            raise ValueError(f"incorrect {path} contact path")
        accounted.update(pads)

    # Use manufacturer pin numbers, not the lowering table or emitted port bindings.
    connected("host supply", ("host", "1"), ("isolator", "1"), ("isolator", "7"),
              ("host_bypass", "1"), ("host_tx_pullup", "1"))
    connected("host return and unused isolator input", ("host", "2"), ("isolator", "2"),
              ("isolator", "4"), ("isolator", "8"), ("host_bypass", "2"))
    connected("host TX into forward isolation channel", ("host", "3"), ("isolator", "3"),
              ("host_tx_pullup", "2"))
    connected("host RX from reverse isolation channel", ("host", "4"), ("isolator", "5"))
    connected("field supply and jumper high contact", ("field_power", "1"), ("isolator", "10"),
              ("isolator", "16"), ("transceiver", "8"), ("field_bypass", "1"), ("bus_bypass", "1"),
              ("jumper", "2"), ("field_ro_pullup", "1"))
    connected("field return", ("field_power", "2"), ("bus", "3"), ("isolator", "9"),
              ("isolator", "15"), ("transceiver", "5"), ("field_bypass", "2"), ("bus_bypass", "2"),
              ("direction_pulldown", "2"))
    connected("default receive and shunted transmit selection", ("jumper", "1"),
              ("direction_pulldown", "1"), ("transceiver", "2"), ("transceiver", "3"))
    connected("forward isolation channel to MAX485 DI", ("isolator", "14"), ("transceiver", "4"))
    connected("MAX485 RO to reverse channel with transmit idle pull-up", ("transceiver", "1"),
              ("isolator", "12"), ("field_ro_pullup", "2"))
    connected("RS-485 A", ("transceiver", "6"), ("bus", "1"))
    connected("RS-485 B", ("transceiver", "7"), ("bus", "2"))
    if nets.keys() != accounted:
        raise ValueError("unexpected additional isolated RS-485 contacts")
    ncs = {(refs["isolator"], pin) for pin in ("6", "11", "13")}
    if len(bom.no_connect_pins) != len(ncs) or {(p.ref, p.pin) for p in bom.no_connect_pins} != ncs:
        raise ValueError("incorrect isolated RS-485 no-connect contacts")
    for pad in ncs:
        nets[pad] = None
    pins = bom.lowerer_ownership
    if len(pins) != len(nets) or {(p.ref, p.pin): p.net for p in pins} != nets or any(
        p.owner != "lowerer" or p.owner_id != parts[p.ref].resolution_id
        or p.requirement_id != parts[p.ref].lowering_requirement_id for p in pins
    ):
        raise ValueError("canonical isolated RS-485 contact ownership differs from the connected graph")
