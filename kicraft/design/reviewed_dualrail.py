"""Reviewed ReSine 24 V to isolated ±12 V converter and terminal composition."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from kicraft.design.models import BOM, CircuitRequirement, ConversionObligation, FunctionalSpec, IntentSlot
from kicraft.design.part_identity import class_key, quantity_subject_binds, reviewed_part
from kicraft.design.requirements import _obligation_quantity, _signed_rail_label_voltage

if TYPE_CHECKING:
    from kicraft.design.lowering import LoweringArtifact, RegisteredLowerer
    from kicraft.design.reviewed_composition import ReviewedDraft

# Pending decisions answered only by explicit acceptance of this entire profile.
PROFILE_DECISIONS = frozenset(["output-current"])
QUESTION = (
    "What input protection, operating voltage range, and balanced load on each isolated "
    "±12 V rail can you guarantee?"
)
PROFILE = (
    "Use a regulated external 24 V DC SELV supply (22.8–25.2 V in steady operation), rated "
    "at least 0.25 A continuously, with reverse-polarity, overvoltage, and overcurrent/short "
    "protection coordinated with the source wiring and startup inrush. Use natural convection "
    "at 0–40 °C ambient and connect with power off; no hot plugging. Each rail has an equal, "
    "continuously connected static load of 100 mA relative to the isolated output common "
    "(2.4 W nominal total); no unloaded, single-rail, asymmetric or dynamic-load operation. "
    "The module's rated load envelope is 12.5–125 mA per rail, not the approved board operating "
    "range. Limit external capacitance from each rail to isolated common to 47 µF including "
    "tolerance. Do not bond the isolated output common to the input return. "
    "The module's 1.5 kV DC isolation test is not a board working-voltage or safety rating. "
    "PCB spacing and routing, copper capacity, thermal derating, inrush, ripple and EMC require "
    "separate verification."
)

_FAMILY = "dual-output-dc-dc-converter"
_LOWERER = "resine-isolated-dual-rail@1"
_OUTPUT_FAMILY = "bipolar-dc-output-terminal"
_OUTPUT_LOWERER = f"{_OUTPUT_FAMILY}@1"
_OUTPUT_PROTOCOL = "screw-terminal-dc-power-output"
_OUTPUT_CONTACTS = ("pin1", "pin2", "pin3")
_MODULE = "WRA2412S-3WR2"
_INPUT_TERMINAL = "WJ126V-5.0-02P-14-00A"
_OUTPUT_TERMINAL = "WJ126V-5.0-03P-14-00A"
_LC_FILTER = "XAL7070-682MEC"
_INPUT_BULK = "RVT2A100M0607"
_INPUT_BYPASS = "CC0805KKX7R0BB105"
_RAW_BYPASS = "RVT1H220M0605 22UF 50V"
_OUTPUT_BULK = "UCM1E101MCL1GS"

_ORDERS = {
    _MODULE: "C20617261",
    _INPUT_TERMINAL: "C8404",
    _OUTPUT_TERMINAL: "C8401",
    _LC_FILTER: "C3911753",
    _INPUT_BULK: "C72482",
    _INPUT_BYPASS: "C5370002",
    _RAW_BYPASS: "C970664",
    _OUTPUT_BULK: "C729678",
}
_PARAMETERS = {"nominal_input_v": 24, "balanced_load_per_rail_ma": 100}
_PORT_DIRECTIONS = (
    ("input", "input"),
    ("input_return", "passive"),
    ("positive_output", "output"),
    ("output_return", "passive"),
    ("negative_output", "output"),
)
_PORTS = tuple(name for name, _ in _PORT_DIRECTIONS)
_VOLTAGES = {"input-voltage": 24, "positive-rail-voltage": 12, "negative-rail-voltage": -12}
_V = r"\s*(?:v|volts?)"
_JOIN = r"\s*(?:and|/|,|&)\s*"
_RAIL_MAGNITUDE = _VOLTAGES["positive-rail-voltage"]
_POS = rf"\+\s*{_RAIL_MAGNITUDE}"
_NEG = rf"-\s*{_RAIL_MAGNITUDE}"
_BIPOLAR = (
    rf"(?:{_POS}(?:{_V})?{_JOIN}{_NEG}{_V}|{_NEG}(?:{_V})?{_JOIN}{_POS}{_V}"
    rf"|(?:±|\+/\s*-|plus\s*/?\s*minus)\s*{_RAIL_MAGNITUDE}{_V}"
    rf"|(?:positive and negative|negative and positive) {_RAIL_MAGNITUDE}{_V})"
)
_RAILS = (
    rf"(?:dual |bipolar |(?:dual|bipolar) (?:dc )?(?:output )?rails at )?{_BIPOLAR}"
    r"(?: dc)?(?: dual[- ]rails?)?(?: outputs?)?(?: (?:supply )?rails?)?(?: supply)?"
)
_INPUT = rf'{_VOLTAGES["input-voltage"]}{_V}(?:\s*dc)?'
_RATED_INPUT = rf"{_INPUT}(?: (?:input(?: supply)?|supply))?"
_CONVERTER = r"(?:isolated )?dc\s*(?:-|/|to)\s*dc (?:converter|conversion)"
_INPUT_DESCRIPTION = re.compile(rf"{_RATED_INPUT}|(?:dc )?(?:power|voltage)")
_POLAR_RAILS = r"(?:dual )?(?:positive(?: and |/)negative|negative(?: and |/)positive)(?: dc)?(?: output| supply)? rails"
_BIPOLAR_OUTPUT = re.compile(
    rf"{_RAILS}|{_POLAR_RAILS}"
    r"|(?:bipolar|dual(?:[- ]rail)?) dc(?: (?:voltage|power|supply|outputs?|(?:output |voltage )?rails?))?"
)
_SOURCE_REFERENCE = rf"(?:(?:the )?(?:same )?input|(?:(?:a|the) )?{_RATED_INPUT})"
_RAIL_REFERENCE = rf"(?:{_RAILS}|{_POLAR_RAILS}|both (?:dc )?(?:output )?rails)"
_TRANSFER = re.compile(
    rf"(?:(?:convert|step down) (?:{_SOURCE_REFERENCE} )?(?:to|into) {_RAIL_REFERENCE}"
    rf"|(?:produce|provide|generate) {_RAIL_REFERENCE} from {_SOURCE_REFERENCE})"
    rf"(?: (?:using|with) (?:an? )?{_CONVERTER})?"
    rf"|{_CONVERTER}(?: from {_SOURCE_REFERENCE})? (?:to|into) {_RAIL_REFERENCE}"
)


def _words(text: str) -> str:
    return " ".join(text.casefold().replace("−", "-").replace("‑", "-").split()).rstrip(".")


def _matches_conversion(row: ConversionObligation) -> bool:
    """Bind the source and both outputs of DC conversion without requiring a part claim."""
    if not _INPUT_DESCRIPTION.fullmatch(_words(row.input_kind)):
        return False
    output, behavior = _words(row.output_kind), _words(row.behavior)
    bipolar = _BIPOLAR_OUTPUT.fullmatch(output)
    # Concrete values in prose must agree; generic port descriptions can rely
    # on the separately required nominal input and signed output obligations.
    return bool(
        (bipolar or output in {"power", "voltage"})
        and (_TRANSFER.fullmatch(behavior) or (bipolar and re.fullmatch(_CONVERTER, behavior)))
    )


def _internal_rails(requirement_id: str) -> dict[str, float]:
    """Nominal values at the three filter nodes, not drop or transient guarantees."""
    prefix = f"__KICRAFT_DUAL_RAIL_{requirement_id.upper()}__"
    return {f"{prefix}VIN": 24, f"{prefix}POS": 12, f"{prefix}NEG": -12}


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Compile the typed design only after the caller obtains profile approval."""
    from kicraft.design.architecture_intent import ArchitectureIntent
    from kicraft.design.reviewed_composition import ReviewedDraft

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint for the dual-rail supply")
    allowed = {
        "dc-dc converter", "screw terminals", *(mpn.casefold() for mpn in _ORDERS),
        *(code.casefold() for code in _ORDERS.values()),
    }
    if any(part.strip().casefold() not in allowed for part in source.named_parts):
        raise ValueError("no reviewed dual-rail implementation for the exact named part")

    if source.evidence and any(
        q.strength == "required" and (
            q.subject in {"output-current", "load-current"}
            or (q.subject in _VOLTAGES and (q.relation, q.values, q.unit) != ("equal", (_VOLTAGES[q.subject],), "V"))
        )
        for q in source.evidence.quantities
    ):
        raise ValueError("the stated operating limits do not match the reviewed dual-rail profile")

    owners = {}
    for row in source.obligations:
        match row.kind:
            case "conversion" if _matches_conversion(row):
                key = "conversion"
            case "quantitative":
                key, relation, values, unit = _obligation_quantity(row)
                if (re.fullmatch(r"(?:dc-)?output-rail(?:-count)?", key)
                        and (relation, values, class_key(unit)) == ("equal", (2,), "rail")):
                    key = "output-rail-count"
                else:
                    labeled = _signed_rail_label_voltage(row.quantity)
                    if (key not in _VOLTAGES or (relation, values, unit) != ("equal", (_VOLTAGES[key],), "V")
                            or (labeled is not None and values != (labeled,))):
                        raise ValueError(f"{row.original_obligation_id}: unreviewed dual-rail obligation or limit")
            case "physical" if row.component_class in {_FAMILY, "dc-dc-converter", "isolated-dc-dc-converter"}:
                key = "converter"
            case "physical" if row.component_class == "screw-terminal":
                key = "screw-terminal"
            case "quantity" if (quantity_subject_binds(row.subject, "screw-terminal")
                                and row.minimum <= len(_OUTPUT_CONTACTS)):
                key = "terminal-count"
            case "external_interface" if row.protocol == _OUTPUT_PROTOCOL:
                key = "power-output"
            case _:
                raise ValueError(f"{row.original_obligation_id}: unreviewed dual-rail obligation or limit")
        if key in owners and key not in _VOLTAGES:
            raise ValueError(f"{row.original_obligation_id}: repeated dual-rail obligation")
        # Spelling aliases of the same independently checked voltage can
        # coexist; preserve every original obligation identity on its owner.
        owners.setdefault(key, []).append(row.original_obligation_id)
    required = {"conversion", "screw-terminal", *_VOLTAGES}
    # A typed port voltage and the original source span together suffice.
    # Do not require a duplicate scalar or infer a rail from the profile.
    if (source.evidence and any(row.kind == "conversion" and re.fullmatch(
            _RATED_INPUT, _words(row.input_kind)) for row in source.obligations)
            and any(q.subject == "input-voltage" and q.source and q.strength == "required"
                    and q.relation == "equal" and q.unit == "V" and q.values == (_VOLTAGES["input-voltage"],)
                    for q in source.evidence.quantities)):
        required.discard("input-voltage")
    if missing := required - owners.keys():
        raise ValueError(f"missing dual-rail obligations: {sorted(missing)}")

    sheet = "DUAL RAIL"
    block_ids = {
        "DC INPUT": [],
        "CONVERTER": [id_ for key in ("conversion", *_VOLTAGES, "output-rail-count", "converter")
                      for id_ in owners.get(key, ())],
        "DC OUTPUT": [id_ for key in ("screw-terminal", "terminal-count", "power-output")
                      for id_ in owners.get(key, ())],
    }
    spec = FunctionalSpec(
        blocks=[
            dict(name=name, category=category, purpose=purpose, obligation_ids=block_ids[name])
            for name, category, purpose in (
                ("DC INPUT", "interface", "Protected external 24 V DC supply and return"),
                ("CONVERTER", "power", "Filter and convert to isolated positive and negative rails"),
                ("DC OUTPUT", "interface", "Positive, isolated common and negative screw contacts"),
            )
        ],
        connections=[
            dict(from_block="DC INPUT", to_block="CONVERTER", signal_type="power",
                 description="24 V DC with input return"),
            dict(from_block="CONVERTER", to_block="DC OUTPUT", signal_type="power",
                 description="Filtered ±12 V with a separate isolated common"),
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    vin, vin_ret, positive, isolated_com, negative = (
        "+24V_IN", "GND", "+12V_OUT", "ISO_COM", "-12V_OUT",
    )
    requirements = [
        dict(id="input_terminal", family="screw-terminal", exact_part=_INPUT_TERMINAL,
             sheet="DC INPUT", role="power_input", ties={"negative": vin_ret},
             functional_blocks=["DC INPUT"]),
        dict(id="converter", family=_FAMILY, exact_part=_MODULE, sheet=sheet, role="regulator",
             parameters=_PARAMETERS, ties={"input": vin, "input_return": vin_ret,
                                         "output_return": isolated_com},
             functional_blocks=["CONVERTER"], obligation_ids=block_ids["CONVERTER"]),
        dict(id="output_terminal", family=_OUTPUT_FAMILY if "power-output" in owners else "screw-terminal",
             exact_part=_OUTPUT_TERMINAL,
             sheet="DC OUTPUT", role="connector",
             ties={"pin1": positive, "pin2": isolated_com, "pin3": negative},
             functional_blocks=["DC OUTPUT"], obligation_ids=block_ids["DC OUTPUT"]),
    ]
    return ReviewedDraft(
        spec,
        ArchitectureIntent(
            sheets=[dict(name=sheet, stem="DUAL_RAIL", role="main",
                         function="Isolated DC/DC supply with input and output filters"),
                    dict(name="DC INPUT", stem="DC_INPUT", role="input", function="24 V input"),
                    dict(name="DC OUTPUT", stem="DC_OUTPUT", role="output", function="Bipolar output")],
            requirements=requirements,
            power={"rails": {
                vin: {"voltage": 24, "from": "input_terminal.positive"},
                positive: {"voltage": 12, "from": "converter.positive_output"},
                isolated_com: {"voltage": 0},
                negative: {"voltage": -12, "from": "converter.negative_output"},
                **{net: {"voltage": voltage} for net, voltage in _internal_rails("converter").items()},
            }},
            obligations=source.obligations,
            assumptions=[PROFILE],
        ),
    )


def _build(requirement: CircuitRequirement) -> LoweringArtifact | None:
    from kicraft.design.lowering import (
        LoweringCalculation, LoweringGroup, LoweringNoConnect, LoweringPin,
        _artifact, _require_ports,
    )

    ports = _require_ports(requirement, _PORTS)
    if (
        ports is None or (requirement.exact_part or "").casefold() != _MODULE.casefold()
        or requirement.parameters != _PARAMETERS
    ):
        return None
    rails = _internal_rails(requirement.id)
    external_nets = set(ports.values())
    if len(external_nets) != len(_PORTS) or rails.keys() & external_nets:
        raise ValueError("isolated dual-rail converter needs five separate external nets")
    vin, vin_ret, positive, isolated_com, negative = (ports[k] for k in _PORTS)
    filtered_vin, raw_positive, raw_negative = rails
    # ReSine WRA/BXXS-3WR2 Fig. 2: Cin1 is ahead of Lin and Cin2 is at VIN;
    # each dual output goes through Lout to its own Cout. Add the reviewed Cs
    # ripple bypasses at the raw rails and count them in the capacitive load.
    components = (
        ("device", "U", _MODULE, _MODULE, (
            ("1", vin_ret), ("2", filtered_vin), ("6", raw_positive),
            ("7", isolated_com), ("8", raw_negative),
        )),
        ("input_bulk", "C", _INPUT_BULK, "10uF", (("1", vin), ("2", vin_ret))),
        ("input_inductor", "L", _LC_FILTER, "6.8uH", (("1", vin), ("2", filtered_vin))),
        ("input_bypass", "C", _INPUT_BYPASS, "1uF", (("1", filtered_vin), ("2", vin_ret))),
        ("positive_bypass", "C", _RAW_BYPASS, "22uF", (("1", raw_positive), ("2", isolated_com))),
        ("negative_bypass", "C", _RAW_BYPASS, "22uF", (("1", isolated_com), ("2", raw_negative))),
        ("positive_inductor", "L", _LC_FILTER, "6.8uH", (("1", raw_positive), ("2", positive))),
        ("negative_inductor", "L", _LC_FILTER, "6.8uH", (("1", raw_negative), ("2", negative))),
        ("positive_bulk", "C", _OUTPUT_BULK, "100uF", (("1", positive), ("2", isolated_com))),
        ("negative_bulk", "C", _OUTPUT_BULK, "100uF", (("1", isolated_com), ("2", negative))),
    )
    groups, pins = [], []
    for role, ref_prefix, mpn, value, contacts in components:
        record = reviewed_part(mpn)
        code = _ORDERS[mpn]
        if record is None or record.lcsc != code:
            raise ValueError(f"missing exact reviewed order {mpn} ({code})")
        groups.append(LoweringGroup(
            role=role, reference_prefix=ref_prefix, value=value, mpn=mpn,
            symbol=record.symbol, footprint=record.footprint, datasheet=record.manufacturer_sources[0],
            sourcing_note=f"LCSC {code}",
        ))
        pins.extend(LoweringPin(role=role, pin=pin, net=net) for pin, net in contacts)
    return _artifact(
        _LOWERER, requirement, tuple(groups), tuple(pins),
        no_connects=(
            LoweringNoConnect(role="device", pin="3", reason="CTRL open enables the module"),
            LoweringNoConnect(role="device", pin="5", reason="NC: do not connect externally"),
        ),
        assumptions=(PROFILE,),
        calculations=(
            LoweringCalculation(
                output="nominal_total_output_power", equation="2 * |VOUT| * IOUT",
                inputs={"rail_v": 12, "load_per_rail_a": 0.1, "module_limit_w": 3},
                chosen_value="2.4 W nominal, 80% of 3 W module rating",
                tolerance="Static balanced load; does not establish board thermal limits",
            ),
            LoweringCalculation(
                output="capacitive_load_per_rail", equation="(Cs + Cout) * (1 + tolerance) + Cexternal",
                inputs={"cs_uf": 22, "cout_uf": 100, "tolerance": 0.2, "external_max_uf": 47,
                        "module_limit_uf": 470},
                chosen_value="193.4 µF maximum per rail",
                tolerance="Includes positive tolerance of onboard capacitors and maximum external capacitance",
            ),
        ),
    )


def lowerer() -> RegisteredLowerer:
    from kicraft.design.lowering import RegisteredLowerer

    return RegisteredLowerer(
        _LOWERER, frozenset({_FAMILY}), _build,
        parameter_keys=tuple(_PARAMETERS), required_parameter_keys=tuple(_PARAMETERS),
        parameter_choices=tuple((key, (value,)) for key, value in _PARAMETERS.items()),
        port_keys=_PORTS, required_port_keys=_PORTS, port_directions=_PORT_DIRECTIONS,
        supply_port_keys=("input",), required_exact_part=_MODULE,
    )


def _build_output_terminal(requirement: CircuitRequirement) -> LoweringArtifact | None:
    from kicraft.design.lowering import LoweringGroup, LoweringPin, _artifact, _require_ports

    ports = _require_ports(requirement, _OUTPUT_CONTACTS)
    if ports is None or (requirement.exact_part or "").casefold() != _OUTPUT_TERMINAL.casefold():
        return None
    if len(set(ports.values())) != len(_OUTPUT_CONTACTS) or "NC" in ports.values():
        raise ValueError("bipolar output requires separate positive, common and negative contacts")
    record = reviewed_part(_OUTPUT_TERMINAL)
    group = LoweringGroup(
        role="connector", reference_prefix="J", quantity=1, value=_OUTPUT_TERMINAL, mpn=_OUTPUT_TERMINAL,
        symbol=record.symbol, footprint=record.footprint,
    )
    pins = tuple(
        LoweringPin(role="connector", pin=str(index), net=ports[port])
        for index, port in enumerate(_OUTPUT_CONTACTS, 1)
    )
    return _artifact(_OUTPUT_LOWERER, requirement, (group,), pins)


def output_lowerer() -> RegisteredLowerer:
    from kicraft.design.lowering import RegisteredLowerer

    return RegisteredLowerer(
        _OUTPUT_LOWERER, frozenset({_OUTPUT_FAMILY}), _build_output_terminal,
        port_keys=_OUTPUT_CONTACTS, required_port_keys=_OUTPUT_CONTACTS,
        port_directions=tuple((port, "bidirectional") for port in _OUTPUT_CONTACTS),
        required_exact_part=_OUTPUT_TERMINAL, external_interface_protocols=(_OUTPUT_PROTOCOL,),
    )


def verify(bom: BOM) -> None:
    """Prove the physical contact sets and polarity, independently of lowerer bindings."""
    from kicraft.design.synthesis.fab_export import extract_lcsc_pin

    terminals = {"input_terminal": _INPUT_TERMINAL, "output_terminal": _OUTPUT_TERMINAL}
    expected = {
        **terminals,
        "device": _MODULE,
        "input_bulk": _INPUT_BULK,
        "input_bypass": _INPUT_BYPASS,
        "input_inductor": _LC_FILTER,
        "positive_bypass": _RAW_BYPASS,
        "negative_bypass": _RAW_BYPASS,
        "positive_inductor": _LC_FILTER,
        "negative_inductor": _LC_FILTER,
        "positive_bulk": _OUTPUT_BULK,
        "negative_bulk": _OUTPUT_BULK,
    }
    parts = {}
    by_ref = {}
    for part in bom.parts:
        owner = part.lowering_requirement_id
        if owner == "converter" and part.resolution_id == _LOWERER:
            role = part.lowering_role
        elif (
            owner in terminals and part.lowering_role == "connector"
            and (part.resolution_id == "screw-terminal@1"
                 or owner == "output_terminal" and part.resolution_id == _OUTPUT_LOWERER)
        ):
            role = owner
        else:
            raise ValueError(f"unexpected dual-rail component owner: {owner!r}")
        if role not in expected or role in parts or part.ref in by_ref:
            raise ValueError(f"unexpected or repeated dual-rail component role: {role!r}")
        mpn = expected[role]
        record = reviewed_part(mpn)
        code = _ORDERS[mpn]
        pinned = extract_lcsc_pin(part.sourcing_note or "")
        if (
            not part.assembly or not record or record.lcsc != code
            or (part.mpn or "").casefold() != mpn.casefold()
            or (part.symbol, part.footprint) != (record.symbol, record.footprint)
            or part.lcsc not in {None, code} or pinned not in {None, code}
        ):
            raise ValueError(f"incorrect dual-rail identity for {role}: expected {mpn} ({code})")
        parts[role] = part
        by_ref[part.ref] = part
    if parts.keys() != expected.keys():
        raise ValueError("missing dual-rail components")

    pad_nets = {}
    groups = {}
    segments = set()
    for net in bom.connections:
        segment = net.sheet, net.net_name
        if segment in segments or not net.endpoints:
            raise ValueError("repeated or empty dual-rail net segment")
        segments.add(segment)
        members = groups.setdefault(net.net_name, set())
        for endpoint in net.endpoints:
            pad = (endpoint.ref, endpoint.pin)
            part = by_ref.get(endpoint.ref)
            if part is None or part.sheet != net.sheet or pad in pad_nets:
                raise ValueError(f"unknown, repeated or wrong-sheet dual-rail contact: {pad}")
            pad_nets[pad] = net.net_name
            members.add(pad)
    actual = set(map(frozenset, groups.values()))

    paths = (
        ("input terminal / bulk capacitor", (("input_terminal", "1"), ("input_bulk", "1"),
                                             ("input_inductor", "1"))),
        ("filtered VIN", (("device", "2"), ("input_bypass", "1"), ("input_inductor", "2"))),
        ("input return", (("device", "1"), ("input_terminal", "2"), ("input_bulk", "2"),
                          ("input_bypass", "2"))),
        ("raw positive rail", (("device", "6"), ("positive_bypass", "1"), ("positive_inductor", "1"))),
        ("raw negative rail", (("device", "8"), ("negative_bypass", "2"), ("negative_inductor", "1"))),
        ("positive output terminal", (("output_terminal", "1"), ("positive_bulk", "1"),
                                       ("positive_inductor", "2"))),
        ("negative output terminal", (("output_terminal", "3"), ("negative_bulk", "2"),
                                       ("negative_inductor", "2"))),
        ("isolated output common", (("device", "7"), ("output_terminal", "2"), ("positive_bypass", "2"),
                                    ("negative_bypass", "1"), ("positive_bulk", "2"), ("negative_bulk", "1"))),
    )
    for description, contacts in paths:
        pads = frozenset((parts[role].ref, pin) for role, pin in contacts)
        if pads not in actual:
            raise ValueError(f"incorrect dual-rail {description} contact path")
    if len(groups) != len(paths):
        raise ValueError("additional or missing dual-rail connections")

    open_pads = {(parts["device"].ref, pin) for pin in ("3", "5")}
    observed_open = [(p.ref, p.pin) for p in bom.no_connect_pins]
    if len(observed_open) != len(open_pads) or set(observed_open) != open_pads:
        raise ValueError("converter CTRL and NC must be the only intentional no-connects")
    pad_nets.update(dict.fromkeys(open_pads))
    observed_ownership = {}
    for pin in bom.lowerer_ownership:
        part = by_ref.get(pin.ref)
        if (
            part is None or pin.owner != "lowerer" or pin.owner_id != part.resolution_id
            or pin.requirement_id != part.lowering_requirement_id
        ):
            raise ValueError("incorrect dual-rail contact ownership")
        observed_ownership[pin.ref, pin.pin] = pin.net
    if len(bom.lowerer_ownership) != len(pad_nets) or observed_ownership != pad_nets or bom.recipe_ownership:
        raise ValueError("canonical dual-rail contact ownership differs from the connected graph")
