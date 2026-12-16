"""Two USB-A power-only outputs for a prequalified, dedicated 5 V source."""

from __future__ import annotations

import re

from typing import TYPE_CHECKING

from .models import BOM, FunctionalSpec, IntentSlot
from .part_identity import reviewed_part

if TYPE_CHECKING:
    from .lowering import LoweringArtifact, RegisteredLowerer
    from .models import CircuitRequirement
    from .reviewed_composition import ReviewedDraft


QUESTION = (
    "Can you confirm a dedicated 5 V, 3 A source and rated cable, power-only loads at up to "
    "650 mA per port, and LEDs indicating each port's switched voltage rather than faults?"
)
PROFILE = (
    "Engineering assessment only: use a dedicated, prequalified 5 V source and rated USB-C "
    "cable, guaranteed to supply 3 A with 4.75–5.25 V at the board in steady operation. "
    "The two passive CC pull-downs identify a sink; they neither measure available current "
    "nor negotiate USB PD. Do not use an arbitrary host, charger, or other supply and do not "
    "apply higher voltages. Use only static resistive loads up to 650 mA each (including load "
    "and supply tolerances), no external capacitance, inductance, or backfeed, at 0–40 °C ambient. "
    "Install cable and loads with the source disabled; no hot plugging. The source must provide "
    "controlled startup, overvoltage and overcurrent protection, and be qualified with both "
    "loads present for startup inrush, short-circuit transients, cable drop and ringing. "
    "Each green LED indicates voltage on its own switched output, not current, successful "
    "attachment, or fault status. The outputs are not regulated. All data and sideband contacts "
    "are unconnected; no USB data, charging protocol, or USB compliance is claimed. "
    "Current-limit headroom is a settled-current calculation, not a peak/inrush clamp. "
    "Verify thermal performance, copper capacity, connector fit, and transients on the actual board."
)

_FAMILY = "usb-a-power-only-distribution"
_LOWERER = f"{_FAMILY}@1"
_SINK_RECIPE = "usb-c-5v-sink@2"
_SINK = "power_input"
_DISTRIBUTION = "distribution"
_SHEET = "POWER DISTRIBUTION"
_VBUS = "USB_C_VBUS"
_GND = "GND"
_OUTPUT_PORTS = ("output_1", "output_2")
_OUTPUT_NETS = ("USB_A1_VBUS", "USB_A2_VBUS")
_PORTS = {"input": "input", "gnd": "bidirectional", **dict.fromkeys(_OUTPUT_PORTS, "output")}
_LOAD_A = 0.650
_SOURCE_A = 3.0
_MAX_V = 5.25
_RILIM_KOHM = 33
_RILIM_FRACTION = 0.02  # Allow ±1% initial tolerance plus temperature and drift.
_HOUSEKEEPING_A = 0.005  # Both switches, enable pins and CC terminations combined.
_PARAMETERS = {"source_voltage_v": 5, "source_current_a": _SOURCE_A,
               "load_per_port_a": _LOAD_A, "status": "switched-vbus"}
_SWITCH = "TPS2553DBVR"
# Role, reference prefix, exact manufacturer order, supplier order, schematic value.
_BRANCH_PARTS = (
    ("switch", "U", _SWITCH, "C55266", _SWITCH),
    ("output_connector", "J", "U-A-24SS-W-2", "C530629", "U-A-24SS-W-2"),
    ("current_set", "R", "RC0603FR-0733KL", "C126359", "33k 1%"),
    ("input_bypass", "C", "CC0805KKX7R0BB105", "C5370002", "1uF"),
    ("output_bypass", "C", "CL10B104KO8NNNC", "C66501", "100nF"),
    ("status_resistor", "R", "AC0603FR-071KL", "C116692", "1k"),
    ("status_led", "D", "LTST-C190KGKT", "C125094", "Green status LED"),
)
_SINK_PARTS = {
    "connector": ("TYPE-C-31-M-12", "C165948", "TYPE-C-31-M-12"),
    "cc_pulldown": ("RC0603FR-075K1L", "C105580", "5.1k 1%"),
}
_SINK_DATA_NC = ("A6", "A7", "B6", "B7", "A8", "B8")
_INPUT_CLASS = "usb-c-receptacle"
_PHYSICAL = {_INPUT_CLASS, "usb-a-connector", "status-led"}
_BRANCH_QUANTITIES = {"usb-a-connector", "independent current-limiting channels", "status-led"}
_CAPACITY = {_INPUT_CLASS: 1, **dict.fromkeys(_BRANCH_QUANTITIES, len(_OUTPUT_PORTS))}
_ALIASES = {"led": "status-led", "usb-c-connector": _INPUT_CLASS, "usb-a-receptacle": "usb-a-connector"}
_OUTPUT_PROTOCOLS = ("usb-a-power-output", "usb-a-host-power", "usb-a-power", "usb-a-host-power-output")


_USB_C = r"usb[- ](?:type[- ])?c"
_USB_A = r"usb[- ](?:type[- ])?a"
_TWO = r"(?:2|two|dual|a pair of)"
_POWER_INPUT = re.compile(rf"{_USB_C} (?:(?:dc )?power(?: input| source)?|input(?: power)?)")
_POWER_OUTPUT = re.compile(
    rf"{_TWO} (?:{_USB_A} (?:host[- ])?power(?:[- ]only)?|power[- ]only {_USB_A}) "
    rf"(?:outputs?|ports?|receptacles?)"
)
_BRANCH = rf"(?:{_USB_A} )?(?:power )?(?:output(?: port)?|port)"
_BOTH_BRANCHES = rf"(?:both |(?:the )?(?:{_TWO} )?){_BRANCH}s"
_EACH_BRANCH = rf"(?:each|every) {_BRANCH}"
_SPLIT_ACTION = (
    rf"(?:split|distribute|route|feed) (?:(?:(?:the )?input |{_USB_C} )?power )?"
    rf"(?:between|to|across|into) (?:{_BOTH_BRANCHES}|{_EACH_BRANCH})"
)
_CURRENT_LIMIT = r"current[- ]limit(?:ing|s)?"
_PER_BRANCH = r"per[- ](?:port|output(?: port)?)"
_INDEPENDENT = r"(?:independent|separate)"
_LIMIT_SCOPE = rf"(?:(?:on|for|at) {_EACH_BRANCH}|{_PER_BRANCH})"
_INDEPENDENT_LIMIT = (
    rf"(?:(?:{_INDEPENDENT}(?: {_PER_BRANCH})?|{_PER_BRANCH}) {_CURRENT_LIMIT}"
    rf"|(?:{_INDEPENDENT} )?{_CURRENT_LIMIT} (?:independently )?{_LIMIT_SCOPE}"
    rf"|limit (?:the )?current (?:independently )?{_LIMIT_SCOPE}"
    rf"|current[- ]limit {_EACH_BRANCH})"
)
_POWER_TRANSFER = re.compile(
    rf"{_SPLIT_ACTION}(?:(?:,? (?:with|and) |; ?){_INDEPENDENT_LIMIT}|,? each with {_CURRENT_LIMIT})"
)


def _words(text: str) -> str:
    return " ".join(text.casefold().replace("‑", "-").replace("–", "-").split()).rstrip(".")


def _limited_split(row):
    """Prove the source, two power destinations, transfer, and limiting separately."""
    if row.kind != "conversion":
        return False
    # Branch count is independently mandatory on the connector bank. A
    # transfer need not repeat it, but must still specify per-output protection.
    if (re.fullmatch(rf"{_USB_A} (?:(?:dc|host|port) )?power", _words(row.output_kind))
            and re.fullmatch(rf"(?:split|distribute) (?:input )?power with {_INDEPENDENT_LIMIT}",
                             _words(row.behavior))):
        return bool(_POWER_INPUT.fullmatch(_words(row.input_kind)))
    if (re.fullmatch(rf"{_USB_A} (?:(?:dc|host) )?power", _words(row.output_kind))
            and re.fullmatch(rf"(?:split|distribute)(?: (?:input )?power)? (?:to|into) {_TWO} "
                             rf"independently current[- ]limited {_BRANCH}s", _words(row.behavior))):
        return bool(_POWER_INPUT.fullmatch(_words(row.input_kind)))
    return bool(
        _POWER_INPUT.fullmatch(_words(row.input_kind))
        and (_POWER_OUTPUT.fullmatch(_words(row.output_kind)) or (
            re.fullmatch(rf"(?:{_TWO} )?{_USB_A} (?:(?:host|port|dc)[- ])?power", _words(row.output_kind))
            and re.search(rf"\b{_TWO} {_BRANCH}s\b", _words(row.behavior))
        ))
        and _POWER_TRANSFER.fullmatch(_words(row.behavior))
    )


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Resolve typed obligations for PROFILE, which still requires explicit approval."""
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint for USB power distribution")
    orders = [*(item[2:4] for item in _BRANCH_PARTS),
              *(item[:2] for item in _SINK_PARTS.values())]
    allowed = {"usb-c", "usb-a", *(value.casefold() for pair in orders for value in pair)}
    if any(part.strip().casefold() not in allowed for part in source.named_parts):
        raise ValueError("no reviewed USB power distribution implementation for the exact named part")

    owners = {}
    for row in source.obligations:
        # A general LED/connector demand may be implemented by the specific
        # hardware in this profile; it is not rewritten as that hardware.
        if row.kind == "physical" and (name := _ALIASES.get(row.component_class, row.component_class)) in _PHYSICAL:
            key = (row.kind, name)
        elif (row.kind == "quantity" and (name := _ALIASES.get(row.subject, row.subject)) in _CAPACITY
              and row.minimum <= _CAPACITY[name]):
            key = (row.kind, name)
        elif row.kind == "external_interface" and row.protocol in _OUTPUT_PROTOCOLS:
            key = (row.kind, "power-outputs")
        elif _limited_split(row):
            key = (row.kind, 'per-port')
        else:
            raise ValueError(f"{row.original_obligation_id}: unreviewed USB power distribution obligation")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: repeated USB power distribution obligation")
        owners[key] = row.original_obligation_id
    required = {
        *(("physical", name) for name in _PHYSICAL),
        *(("quantity", name) for name in _BRANCH_QUANTITIES),
    }
    # The same reviewed branches implement the external power-port obligation
    # even when the intent doesn't represent limiting as its own typed fact.
    if ("conversion", "per-port") in owners or ("external_interface", "power-outputs") in owners:
        required.remove(("quantity", "independent current-limiting channels"))
    # With no explicit indicator count the reviewed profile supplies one per
    # output. A stated count must still fit the independently verified bank.
    required.discard(("quantity", "status-led"))
    if missing := required - owners.keys():
        raise ValueError(f"missing USB power distribution obligations: {sorted(missing)}")

    input_keys = (("physical", _INPUT_CLASS), ("quantity", _INPUT_CLASS))
    input_ids = [owners[key] for key in input_keys if key in owners]
    output_ids = [owners[key] for key in sorted(key for key in owners if key not in input_keys)]
    input_block, output_block = "USB-C INPUT", "USB-A OUTPUTS"
    spec = FunctionalSpec(
        blocks=[
            dict(name=input_block, category="power", purpose="Dedicated 5 V source and return",
                 obligation_ids=input_ids),
            dict(name=output_block, category="interface",
                 purpose="Two independently limited power-only receptacles with switched-voltage indicators",
                 obligation_ids=output_ids),
        ],
        connections=[dict(from_block=input_block, to_block=output_block, signal_type="power",
                          description="Prequalified 5 V source and common return")],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, ArchitectureIntent(
        sheets=[dict(name=_SHEET, stem="POWER_DISTRIBUTION", role="main",
                     function="Two independently limited branches with a shared dedicated source"),
                dict(name="SINK", stem="SINK", role="sink", function="USB-C supply entry")],
        requirements=[
            dict(id=_SINK, family="usb-c-power-sink", sheet="SINK",
                 role="power_input", ties={"shield": _GND},
                 functional_blocks=[input_block], obligation_ids=input_ids),
            dict(id=_DISTRIBUTION, family=_FAMILY, exact_part=_SWITCH, sheet=_SHEET, role="driver",
                 parameters=_PARAMETERS, supply=_VBUS, ties={"gnd": _GND},
                 functional_blocks=[output_block], obligation_ids=output_ids),
        ],
        power={"rails": {
            _VBUS: {"voltage": 5, "from": f"{_SINK}.vbus"},
            **{net: {"voltage": 5, "from": f"{_DISTRIBUTION}.{port}"}
               for port, net in zip(_OUTPUT_PORTS, _OUTPUT_NETS)},
        }},
        obligations=source.obligations,
        assumptions=[PROFILE],
    ))


def _build(requirement: CircuitRequirement) -> LoweringArtifact | None:
    from .lowering import (
        LoweringCalculation, LoweringGroup, LoweringLocalBypass, LoweringNoConnect, LoweringPin,
        _artifact, _require_ports,
    )

    ports = _require_ports(requirement, tuple(_PORTS))
    if (
        not ports or requirement.parameters != _PARAMETERS
        or (requirement.exact_part or "").casefold() != _SWITCH.casefold()
    ):
        return None
    external_nets = set(ports.values())
    if ports["gnd"] != _GND or "NC" in external_nets or len(external_nets) != len(_PORTS):
        raise ValueError("USB power distribution requires a common GND and three separate power nets")
    groups = []
    for role, prefix, mpn, code, value in _BRANCH_PARTS:
        record = reviewed_part(mpn)
        if record is None or record.lcsc != code:
            raise ValueError(f"missing exact reviewed order {mpn} ({code})")
        groups.append(LoweringGroup(
            role=role, reference_prefix=prefix, quantity=len(_OUTPUT_PORTS), value=value, mpn=mpn,
            symbol=record.symbol, footprint=record.footprint, datasheet=record.manufacturer_sources[0],
            sourcing_note=f"LCSC {code}",
        ))
    pins, no_connects, bypasses = [], [], []
    vin, gnd = ports["input"], ports["gnd"]
    for index, port in enumerate(_OUTPUT_PORTS):
        vout = ports[port]
        stem = f"__KICRAFT_USB_POWER_{requirement.id.upper()}_{index + 1}__"
        ilim, led_anode = f"{stem}ILIM", f"{stem}LED"
        if {ilim, led_anode} & external_nets:
            raise ValueError("USB power distribution external net collides with a private branch net")
        # TI DBV: IN/GND/EN/FAULT/ILIM/OUT on pins 1–6. EN is active high.
        components = (
            ("switch", (("1", vin), ("2", gnd), ("3", vin), ("5", ilim), ("6", vout))),
            ("output_connector", (("1", vout), ("4", gnd), ("5", gnd), ("6", gnd))),
            ("current_set", (("1", ilim), ("2", gnd))),
            ("input_bypass", (("1", vin), ("2", gnd))),
            ("output_bypass", (("1", vout), ("2", gnd))),
            ("status_resistor", (("1", vout), ("2", led_anode))),
            ("status_led", (("1", gnd), ("2", led_anode))),
        )
        pins.extend(LoweringPin(role=role, index=index, pin=pin, net=net)
                    for role, contacts in components for pin, net in contacts)
        no_connects.append(LoweringNoConnect(role="switch", index=index, pin="4",
                                             reason="Open-drain FAULT is intentionally unused"))
        no_connects.extend(LoweringNoConnect(role="output_connector", index=index, pin=pin,
                                              reason="No USB data or charging signatures")
                           for pin in ("2", "3"))
        # TI requires ≥0.1 µF effective local IN bypass. OUT bypass is for this
        # static, no-hot-plug profile, not a reservoir for load steps.
        bypasses.extend(LoweringLocalBypass(owner_role="switch", owner_index=index, bypass_role=role,
                                            bypass_index=index, power_pins=(pin, "1"),
                                            ground_pins=("2", "2"), max_distance_mm=3)
                        for role, pin in (("input_bypass", "1"), ("output_bypass", "6")))

    # SLVS841E Eq. (1), IOS in mA and RILIM in kΩ. The LED is downstream of the
    # switch and consumes part of (not additional to) its maximum settled output current.
    ios_min_ma = 25230 / (_RILIM_KOHM * (1 + _RILIM_FRACTION)) ** 1.016
    ios_nom_ma = 23950 / _RILIM_KOHM ** 0.977
    ios_max_ma = 22980 / (_RILIM_KOHM * (1 - _RILIM_FRACTION)) ** 0.94
    led_max_a = _MAX_V / 990
    source_max_a = len(_OUTPUT_PORTS) * ios_max_ma / 1000 + _HOUSEKEEPING_A
    if (_LOAD_A + led_max_a >= ios_min_ma / 1000 or ios_max_ma >= 1200
            or source_max_a >= _SOURCE_A):
        raise ValueError("USB power distribution current-limit or source budget is outside its reviewed bounds")

    return _artifact(
        _LOWERER, requirement, tuple(groups), tuple(pins), no_connects=tuple(no_connects),
        local_bypasses=tuple(bypasses), assumptions=(PROFILE,), calculations=(
            LoweringCalculation(
                output="per_port_current_limit",
                equation="IOSmin = 25230 / Rmax^1.016; IOSnom = 23950 / Rnom^0.977; "
                         "IOSmax = 22980 / Rmin^0.94 (mA, R in kΩ)",
                inputs={"RILIM_kohm": _RILIM_KOHM, "effective_R_tolerance_fraction": _RILIM_FRACTION},
                chosen_value=f"{ios_min_ma:.1f} / {ios_nom_ma:.1f} / {ios_max_ma:.1f} mA min/typ/max",
                tolerance="TI SLVS841E Eq. (1) includes process/temperature; allow ±2% effective resistor variation.",
            ),
            LoweringCalculation(
                output="steady_state_branch_load",
                equation="Iload + ILED ≤ Iload + VINmax / RLEDmin < IOSmin",
                inputs={"load_a": _LOAD_A, "vin_max_v": _MAX_V, "rled_min_ohm": 990,
                        "ios_min_ma": ios_min_ma},
                chosen_value=f"{(_LOAD_A + led_max_a) * 1000:.2f} mA conservative load including the status LED",
                tolerance="Ignores LED forward voltage for a conservative upper bound.",
            ),
            LoweringCalculation(
                output="power_budget_margin_w",
                equation="Pmargin = VINmin * (Isource - (2 * IOSmax + Iaux))",
                inputs={"vin_min_v": 4.75, "source_a": _SOURCE_A, "ios_max_a": ios_max_ma / 1000,
                        "ports": len(_OUTPUT_PORTS), "housekeeping_a": _HOUSEKEEPING_A},
                chosen_value=f"{source_max_a:.3f} A calculated worst settled current; "
                             f"{4.75 * (_SOURCE_A - source_max_a):.2f} W source margin at 4.75 V",
                tolerance="Includes both limiting simultaneously. No peak, inrush or thermal qualification.",
            ),
        ),
    )


def lowerer() -> RegisteredLowerer:
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        _LOWERER, frozenset({_FAMILY}), _build,
        external_interface_protocols=_OUTPUT_PROTOCOLS,
        parameter_keys=tuple(_PARAMETERS), required_parameter_keys=tuple(_PARAMETERS),
        parameter_choices=tuple((key, (value,)) for key, value in _PARAMETERS.items()),
        port_keys=tuple(_PORTS), required_port_keys=tuple(_PORTS), port_directions=tuple(_PORTS.items()),
        reference_port_keys=("gnd",), supply_port_keys=("input",), required_exact_part=_SWITCH,
    )


def verify(bom: BOM) -> None:
    """Check exact component orders and physical contact partitions, not the expansion's net list."""
    from .synthesis.fab_export import extract_lcsc_pin

    branch_orders = {role: (mpn, code, value) for role, _, mpn, code, value in _BRANCH_PARTS}
    branches: list[dict[str, str]] = [{}, {}]
    connectors, resistors = [], set()
    by_ref = {}
    for part in bom.parts:
        if part.resolution_source == "recipe" and part.resolution_id == _SINK_RECIPE:
            role = part.recipe_role
            order = _SINK_PARTS.get(role)
            if role == "connector":
                connectors.append(part.ref)
            elif role == "cc_pulldown":
                resistors.add(part.ref)
        elif (part.resolution_source == "lowerer" and part.resolution_id == _LOWERER
              and part.lowering_requirement_id == _DISTRIBUTION
              and part.lowering_index in range(len(branches))):
            branch = branches[part.lowering_index]
            role = part.lowering_role
            if role in branch:
                raise ValueError(f"repeated USB power distribution component role: {role}")
            order = branch_orders.get(role)
            branch[role] = part.ref
        else:
            raise ValueError(f"unexpected USB power distribution component: {part.ref}")
        expected_sheet = "SINK" if part.resolution_source == "recipe" else _SHEET
        if order is None or part.ref in by_ref or part.sheet != expected_sheet:
            raise ValueError(f"unexpected USB power distribution component: {part.ref}")
        mpn, code, value = order
        record = reviewed_part(mpn)
        if (not part.assembly or not record or record.lcsc != code
            or (part.mpn or "").casefold() != mpn.casefold() or part.value != value
            or (part.symbol, part.footprint) != (record.symbol, record.footprint)
            or part.lcsc not in {None, code} or extract_lcsc_pin(part.sourcing_note or "") not in {None, code}):
            raise ValueError(f"incorrect USB power distribution identity for {part.ref}: expected {mpn} ({code})")
        by_ref[part.ref] = part
    if (len(connectors) != 1 or len(resistors) != 2
            or any(branch.keys() != branch_orders.keys() for branch in branches)):
        raise ValueError("missing USB power distribution components")
    recipe_refs = {connectors[0], *resistors}

    contacts = {}
    nets = {}
    segments = set()
    for net in bom.connections:
        segment = net.sheet, net.net_name
        if segment in segments or not net.endpoints:
            raise ValueError(f"repeated or empty USB power net: {net.net_name}")
        segments.add(segment)
        members = nets.setdefault(net.net_name, set())
        for endpoint in net.endpoints:
            contact = (endpoint.ref, endpoint.pin)
            if (endpoint.ref not in by_ref or contact in contacts
                    or by_ref[endpoint.ref].sheet != net.sheet):
                raise ValueError(f"unknown or repeated USB power contact: {contact}")
            contacts[contact] = net.net_name
            members.add(contact)

    def witness(net, expected, purpose):
        if nets.pop(net, None) != expected:
            raise ValueError(f"USB power distribution has an incorrect {purpose} contact path")

    connector = connectors[0]
    gnd = {(connector, pin) for pin in ("A1B12", "B1A12", "1", "2", "3", "4")}
    vin = {(connector, pin) for pin in ("A4B9", "B4A9")}
    no_connects = {(connector, pin) for pin in _SINK_DATA_NC}
    for cc in ("A5", "B5"):
        pad = (connector, cc)
        net = contacts.get(pad)
        terminations = {ref for ref in resistors if (ref, "1") in nets.get(net, ())}
        if len(terminations) != 1:
            raise ValueError(f"USB-C {cc} needs its own independent Rd termination")
        resistor = terminations.pop()
        resistors.remove(resistor)
        witness(net, {pad, (resistor, "1")}, f"USB-C {cc}")
        gnd.add((resistor, "2"))
    for vout, branch in zip(_OUTPUT_NETS, branches, strict=True):
        reg, output = branch["switch"], branch["output_connector"]
        rset, rin = branch["current_set"], branch["status_resistor"]
        ci, co, led = branch["input_bypass"], branch["output_bypass"], branch["status_led"]
        witness(vout, {(reg, "6"), (output, "1"), (co, "1"), (rin, "1")}, vout)
        witness(contacts.get((reg, "5")), {(reg, "5"), (rset, "1")}, "branch ILIM")
        witness(contacts.get((led, "2")), {(rin, "2"), (led, "2")}, "status LED anode")
        vin.update(((reg, "1"), (reg, "3"), (ci, "1")))
        gnd.update(((reg, "2"), (rset, "2"), (ci, "2"), (co, "2"), (led, "1"),
                    (output, "4"), (output, "5"), (output, "6")))
        no_connects.update(((reg, "4"), (output, "2"), (output, "3")))
    witness(_VBUS, vin, "common input power")
    witness(_GND, gnd, "ground and shells")
    observed_nc = {(ep.ref, ep.pin) for ep in bom.no_connect_pins}
    if nets or observed_nc != no_connects or len(bom.no_connect_pins) != len(no_connects):
        raise ValueError("unexpected USB power net or missing explicit no-connects")

    manifests = bom.recipe_ownership
    if (len(manifests) != 1 or manifests[0].recipe != _SINK_RECIPE
            or manifests[0].requirement_ids != [_SINK]
            or set(manifests[0].refs) != recipe_refs
            or manifests[0].port_bindings != {"vbus": _VBUS, "gnd": _GND, "shield": _GND}
            or any(by_ref[ref].recipe_id != _SINK_RECIPE
                   or by_ref[ref].recipe_instance != manifests[0].instance for ref in recipe_refs)):
        raise ValueError("incorrect canonical USB-C sink recipe ownership")
    observed = list(manifests[0].pins) + bom.lowerer_ownership
    contacts.update(dict.fromkeys(no_connects))
    if len(observed) != len(contacts) or {
        (pin.ref, pin.pin, pin.net, pin.owner, pin.owner_id, pin.requirement_id) for pin in observed
    } != {
        (ref, pin, net, part.resolution_source, part.resolution_id,
         _SINK if part.resolution_source == "recipe" else _DISTRIBUTION)
        for (ref, pin), net in contacts.items() for part in (by_ref[ref],)
    }:
        raise ValueError("canonical USB power contact ownership differs from the connected graph")
