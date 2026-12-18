"""A protected, static, resistive 15 V high-side switch; not a PCB ampacity claim."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import TYPE_CHECKING

from .models import BOM, ConversionObligation, FunctionalSpec, IntentSlot, QuantitativeObligation, QuantityObligation
from .part_identity import quantity_subject_binds, reviewed_part
from .requirements import _obligation_quantity

if TYPE_CHECKING:
    from .lowering import LoweringArtifact, RegisteredLowerer
    from .models import CircuitRequirement
    from .reviewed_composition import ReviewedDraft


# Pending decisions answered only by explicit acceptance of this entire profile.
PROFILE_DECISIONS = frozenset(["load-voltage"])
QUESTION = (
    "Can you confirm a protected 15 V supply, common-return 3.3 V logic, and an intermittent "
    "10 A resistive load with IEC-rated terminals (not 10 A UL)?"
)
FABRICATION_HOLD = "The assembled high-side current path has not been qualified for 10 A."
PROFILE = (
    "External regulated 15 V supply (14.75–15.25 V operating, 0–16 V at the board including "
    "transients), externally fused/current-limited and protected against reverse polarity; "
    "coordinate fault energy with the switch and wiring. The board does not provide that protection. "
    "Purely resistive load, no inrush, inductance, stored energy or output backfeed; at most 10 A "
    "including supply and load tolerances. Static on/off only: ≤1 s on, ≥9 s off, no PWM, ambient ≤40 °C. "
    "Active-high push-pull 3.3 V control sharing the supply return (2.9–3.6 V high into 4 mA, "
    "0–0.2 V low); open control defaults off in steady state. Hold control low while connecting "
    "or powering up. "
    "Supply, load and control screw terminals: positive/switch output/enable on pin 1, common return "
    "on pin 2. For the power terminals use the 18 A IEC rating and rated 2.5 mm² wire at 0.3 N·m; "
    "their 8 A UL rating does not qualify for 10 A. Verify PCB copper, drain-pad thermal layout, "
    "return paths, terminal temperature rise, absence of startup turn-on, switching transients "
    "and SOA on the actual board before operating at 10 A."
)

_FAMILY = "protected-resistive-highside"
_LOWERER = f"{_FAMILY}@1"
_PROFILE_KEY = "protected-15v-resistive-10a-static"
_PORTS = {"vin": "input", "enable": "input", "gnd": "bidirectional", "output": "output"}
_SWITCH = "switch"
_MAX_LOAD_A = 10
_NOMINAL_VIN = 15
_VIN = "+15V_PROTECTED"
_MOSFET = "AONR21357"
_ZENER = "BZT52C10"
_NPN = "MMBT3904LT1G"
_R1K = "AC0603FR-071KL"
_R10K = "0603WAF1002T5E"
_TERMINAL = "WJ126V-5.0-02P-14-00A"
# Role, reference prefix, catalogue order, supplier order and schematic value.
_SWITCH_PARTS = (
    ("pfet", "Q", _MOSFET, "C431196", _MOSFET),
    ("clamp", "D", _ZENER, "C173431", _ZENER),
    ("npn", "Q", _NPN, "C81464", _NPN),
    ("gate_pullup", "R", _R10K, "C25804", "10k"),
    ("gate_sink", "R", _R1K, "C116692", "1k"),
    ("collector_limit", "R", _R1K, "C116692", "1k"),
    ("base_drive", "R", _R1K, "C116692", "1k"),
    ("base_pulldown", "R", _R10K, "C25804", "10k"),
)
_TERMINALS = ("supply", "logic", "load")
_OUTPUT_PROTOCOL = "screw-terminal-dc-power-output"
_SWITCH_CLASSES = frozenset({"p-channel-mosfet", "thermal-pad", "npn-transistor", "zener-diode"})
_LOGIC_SIGNAL = r"logic(?: level)? (?:control(?: signal)?|signal)"
_HIGH_SIDE = r"high side (?:load )?"
_PFET = r"p channel mosfet"
_WITH_PFET = rf"(?:using|through|with) (?:an? |the )?{_PFET}"
_LOAD_POWER = r"(?:load power|power to (?:the )?load)"
_CONTROL_INPUT = re.compile(rf"{_LOGIC_SIGNAL}(?: and (?:load supply|supply power))?")
_SWITCHED_OUTPUT = re.compile(r"switched (?:dc )?(?P<high_side>high side )?(?:load )?(?:power|supply)")
_CONTROLLED_PATH = re.compile(
    rf"(?P<prefix>logic(?: level)? controlled )?(?P<path>.+?)"
    rf"(?P<suffix>,? controlled by (?:an? |the )?{_LOGIC_SIGNAL})?"
)
_PFET_SWITCHING = re.compile(
    rf"{_HIGH_SIDE}switching {_WITH_PFET}|{_PFET} {_HIGH_SIDE}switching"
    rf"|control (?:an? |the )?high side {_PFET} (?:(?:load )?switch|to switch {_LOAD_POWER})"
    rf"|use (?:an? |the )?{_PFET} in (?:an? |the )?{_HIGH_SIDE}switch topology"
)
_CONTROL_SWITCHING = re.compile(
    rf"logic(?: level)? control switches (?:the )?{_HIGH_SIDE}path {_WITH_PFET}"
    rf"|switch {_LOAD_POWER} on (?:the )?high side using (?:an? |the )?logic controlled {_PFET}"
    rf"|{_HIGH_SIDE}switching (?:with|using) (?:an? |the )?logic controlled {_PFET}"
)


def _matches_conversion(row: ConversionObligation, *, p_channel: bool) -> bool:
    source, output, behavior = (
        " ".join(re.sub(r"[-‐‑–]", " ", field.casefold()).split()).removesuffix(".")
        for field in (row.input_kind, row.output_kind, row.behavior)
    )
    if not (out := _SWITCHED_OUTPUT.fullmatch(output)):
        return False
    control = _CONTROLLED_PATH.fullmatch(behavior)
    if not control:
        return False
    path = control["path"]
    logic_switching = _CONTROL_SWITCHING.fullmatch(path)
    if not (_CONTROL_INPUT.fullmatch(source) or (
        source in {"dc power", "dc supply"} and (control["prefix"] or control["suffix"] or logic_switching)
    )):
        return False
    return bool(
        logic_switching or _PFET_SWITCHING.fullmatch(path)
        or (p_channel and re.fullmatch(rf"{_HIGH_SIDE}switching", path))
        or (out["high_side"] and re.fullmatch(rf"switch (?:the )?load {_WITH_PFET}", path))
    )


def matches_conversion(row: ConversionObligation) -> bool:
    """Match high-side P-channel switching without an independent physical selector."""
    return _matches_conversion(row, p_channel=False)


def _has_p_channel(obligations) -> bool:
    return any(row.kind == "physical" and row.component_class == "p-channel-mosfet" for row in obligations)


def claims_conversion(row: ConversionObligation, source: IntentSlot) -> bool:
    return _matches_conversion(row, p_channel=_has_p_channel(source.obligations))


def _matches_current(row: QuantitativeObligation, source: IntentSlot | None = None) -> bool:
    subject, relation, values, unit = _obligation_quantity(row)
    if (subject != "load-current" or unit != "A" or relation == "range"
            or not 0 < values[0] <= _MAX_LOAD_A):
        return False
    if source is None or relation != "maximum":
        return True
    # At intake, prove that the maximum is an operating condition on the
    # load, not an unsupported claim of active output current limiting.
    return source.evidence is not None and any(
        q.subject == subject and q.strength == "required" and q.source and q.unit == unit
        and q.values == values and q.relation in {"equal", "maximum"}
        for q in source.evidence.quantities
    )


def _qualified_switch_class(row, obligations):
    if row.component_class in _SWITCH_CLASSES:
        return row.component_class
    if row.component_class == "mosfet" and any(
        fact.kind == "conversion" and matches_conversion(fact) for fact in obligations
    ):
        return "p-channel-mosfet"
    return None


def _matches_fet_count(row: QuantityObligation) -> bool:
    return row.minimum == 1 and quantity_subject_binds(row.subject, "p-channel-mosfet")


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Compile the typed obligations after explicit approval of PROFILE."""
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint for the high-side switch")
    if source.evidence:
        for q in source.evidence.quantities:
            if q.strength != "required":
                continue
            if (q.subject in {"input-voltage", "load-voltage"}
                    and (q.relation, q.values, q.unit) != ("equal", (_NOMINAL_VIN,), "V")):
                raise ValueError("the reviewed high-side switch requires a nominal 15 V protected load supply")
            if q.subject == "load-current" and (
                max(q.values) > _MAX_LOAD_A or q.relation == "greater_than" and q.values[0] == _MAX_LOAD_A
            ):
                raise ValueError("the stated load current exceeds the reviewed high-side limit")
    parts = {"p-channel mosfet", _TERMINAL.casefold(), *(mpn.casefold() for _, _, mpn, _, _ in _SWITCH_PARTS)}
    if any(row.kind == "physical" and row.component_class == "screw-terminal" for row in source.obligations):
        parts.update(("screw terminal", "screw terminals"))
    if any(part.casefold() not in parts for part in source.named_parts):
        raise ValueError("no reviewed high-side implementation for the exact named part")

    owners = {}
    for row in source.obligations:
        match row.kind:
            case "physical" if row.component_class == "screw-terminal":
                key = row.component_class
            case "physical" if (component := _qualified_switch_class(row, source.obligations)):
                key = component
            case "fabrication" if row.feature in {"thermal-pad", "copper-area"} and row.minimum is None and row.unit is None:
                # Board-side obligation, not a claim discharged by the MOSFET.
                # Retained in the spec and covered by the current-path hold.
                key = "board-thermal-pad"
            case "conversion" if claims_conversion(row, source):
                key = "conversion"
            case "quantity" if _matches_fet_count(row):
                key = "mosfet-count"
            case "quantitative" if _matches_current(row, source):
                key = "load-current"
            case "external_interface" if row.protocol == _OUTPUT_PROTOCOL:
                key = "load-output"
            case _:
                raise ValueError(f"{row.original_obligation_id}: unreviewed high-side obligation or limit")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: ambiguous or repeated high-side obligation")
        owners[key] = row.original_obligation_id
    if missing := {"p-channel-mosfet", "conversion", "load-current"} - owners.keys():
        raise ValueError(f"missing high-side obligations: {sorted(missing)}")

    blocks = (
        ("SWITCH", "drive", "Clamped P-channel switch with default-off NPN gate drive", "main"),
        ("SUPPLY", "power", "Externally protected 15 V input and common return", "supply"),
        ("CONTROL", "interface", "Active-high 3.3 V control and common return", "control"),
        ("LOAD", "interface", "Switched output and return for a purely resistive load", "load"),
    )
    owned = {
        "SWITCH": [owners[key] for key in sorted(_SWITCH_CLASSES | {"conversion", "load-current", "mosfet-count"})
                   if key in owners],
        "SUPPLY": [],
        "CONTROL": [],
        "LOAD": [owners[key] for key in ("screw-terminal", "load-output") if key in owners],
    }
    spec = FunctionalSpec(
        blocks=[dict(name=name, category=category, purpose=purpose, obligation_ids=owned[name])
                for name, category, purpose, _ in blocks],
        connections=[
            dict(from_block="SUPPLY", to_block="SWITCH", signal_type="power",
                 description="Protected 15 V and common return"),
            dict(from_block="CONTROL", to_block="SWITCH", signal_type="digital",
                 description="Active-high switch enable with common return"),
            dict(from_block="SWITCH", to_block="LOAD", signal_type="power",
                 description="Switched resistive load power and common return"),
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, ArchitectureIntent(
        sheets=[dict(name=name, stem=name, role=role, function=purpose)
                for name, _, purpose, role in blocks],
        requirements=[
            dict(id=_SWITCH, family=_FAMILY, exact_part=_MOSFET, sheet="SWITCH", role="driver",
                 parameters={"profile": _PROFILE_KEY}, supply=_VIN, ties={"gnd": "GND"},
                 functional_blocks=["SWITCH"], obligation_ids=owned["SWITCH"]),
            dict(id="supply", family="screw-terminal", exact_part=_TERMINAL, sheet="SUPPLY",
                 role="power_input", ties={"negative": "GND"}, functional_blocks=["SUPPLY"]),
            dict(id="logic", family="screw-terminal", exact_part=_TERMINAL, sheet="CONTROL",
                 role="connector", ties={"pin2": "GND"}, functional_blocks=["CONTROL"]),
            dict(id="load", family="screw-terminal", exact_part=_TERMINAL, sheet="LOAD",
                 role="connector", ties={"pin2": "GND"}, functional_blocks=["LOAD"],
                 obligation_ids=owned["LOAD"]),
        ],
        signals=[
            {"name": "ENABLE", "from": "logic.pin1", "to": "switch.enable"},
            {"name": "SWITCHED_LOAD", "from": "switch.output", "to": "load.pin1"},
        ],
        power={"rails": {_VIN: {"voltage": _NOMINAL_VIN, "from": "supply.positive"}}},
        obligations=source.obligations,
        assumptions=[PROFILE],
    ))


def _build(requirement: CircuitRequirement) -> LoweringArtifact | None:
    from .lowering import LoweringCalculation, LoweringGroup, LoweringPin, _artifact, _require_ports

    ports = _require_ports(requirement, tuple(_PORTS))
    if (
        not ports
        or "NC" in ports.values()
        or len(set(ports.values())) != len(_PORTS)
        or (requirement.exact_part or "").casefold() != _MOSFET.casefold()
        or requirement.parameters != {"profile": _PROFILE_KEY}
    ):
        return None

    p_channel = _has_p_channel(requirement.obligations)
    for row in requirement.obligations:
        if (
            (row.kind == "conversion" and _matches_conversion(row, p_channel=p_channel))
            or (row.kind == "quantitative" and _matches_current(row))
            or (row.kind == "physical" and _qualified_switch_class(row, requirement.obligations))
        ):
            continue
        raise ValueError(f"{row.original_obligation_id}: unreviewed obligation on the high-side network")

    gate, sink, collector, base = (
        f"{requirement.id.upper()}_{node}" for node in ("GATE", "SINK", "COLLECTOR", "BASE")
    )
    if {gate, sink, collector, base}.intersection(ports.values()):
        return None
    vin, enable, gnd, output = (ports[key] for key in _PORTS)
    groups = []
    devices = {}
    for role, prefix, mpn, order, value in _SWITCH_PARTS:
        record = reviewed_part(mpn)
        if not record or record.lcsc != order:
            raise ValueError(f"missing reviewed high-side asset for {mpn} ({order})")
        devices[role] = record
        groups.append(LoweringGroup(
            role=role, reference_prefix=prefix, value=value, mpn=mpn,
            symbol=record.symbol, footprint=record.footprint,
            datasheet=record.manufacturer_sources[0], sourcing_note=f"LCSC {order}",
        ))
    fet, npn = devices["pfet"], devices["npn"]
    fet_map = fet.support_network
    pins = [
        *(LoweringPin(role="pfet", pin=pin, net=vin) for pin in fet_map["source_pins"]),
        *(LoweringPin(role="pfet", pin=pin, net=output) for pin in fet_map["drain_pins"]),
        LoweringPin(role="pfet", pin=fet.port_pins["gate"], net=gate),
        *(LoweringPin(role="npn", pin=npn.port_pins[port], net=net)
          for port, net in (("base", base), ("emitter", gnd), ("collector", collector))),
    ]
    # KiCad Device:D_Zener and Diode_SMD:D_SOD-123 contact 1 is cathode.
    for role, left, right in (
        ("clamp", vin, gate),
        ("gate_pullup", vin, gate),
        ("gate_sink", gate, sink),
        ("collector_limit", sink, collector),
        ("base_drive", enable, base),
        ("base_pulldown", base, gnd),
    ):
        pins.extend((LoweringPin(role=role, pin="1", net=left),
                     LoweringPin(role=role, pin="2", net=right)))

    return _artifact(
        _LOWERER, requirement, tuple(groups), tuple(pins), assumptions=(PROFILE,),
        calculations=(
            LoweringCalculation(
                output="driver_bias",
                equation="IB >= (VIHmin - VBEsat,max) / RBmax - VBEsat,max / RPDmin; "
                         "IC <= VINmax / (2 * RSINKmin)",
                inputs={"VIHmin_V": 2.9, "VBEsat,max_V": 0.95, "RBmax_ohm": 1010,
                        "RPDmin_ohm": 9900, "VINmax_V": 16, "RSINKmin_ohm": 990},
                chosen_value="IB ≥ 1.83 mA and IC ≤ 8.09 mA; forced beta < 5",
                tolerance="Includes 1% resistors and the protected 16 V ceiling; onsemi at 25 °C "
                          "specifies VCE(sat) ≤ 0.2 V at IC=10 mA, IB=1 mA.",
            ),
            LoweringCalculation(
                output="collector_series_resistor_power",
                equation="P(each) = VINmax² * R(each) / (R1 + R2)²",
                inputs={"VINmax_V": 16, "minimum_per_resistor_ohm": 990},
                chosen_value="≤65 mW per 0.1 W resistor even with the clamp shorted",
                tolerance="Worst voltage across both series resistors, not a switch fault/SOA rating.",
            ),
            LoweringCalculation(
                output="gate_drive",
                equation="At |VGS| = 7 V, (VINmin - 7 V - VCE) / (2 * RSINKmax) > "
                         "7 V / RPUmin + IZ(7 V)",
                inputs={"VINmin_V": 14.75, "VCE_budget_V": 0.3, "RSINKmax_ohm": 1010,
                        "RPUmin_ohm": 9900, "IZ_at_7V_max_uA_at_25C": 0.1},
                chosen_value="3.68 mA available vs 0.71 mA opposing at 7 V; drive margin "
                             "over the -4.5 V RDS(on) test point",
                tolerance="BZT52C10 is a nominal 10 V clamp at 5 mA, not a guaranteed 10 V "
                          "drive at this operating current. The external 16 V ceiling bounds "
                          "steady-state VDS and |VGS| below 30 V and 25 V respectively.",
            ),
            LoweringCalculation(
                output="conduction_loss_reference",
                equation="P = I² * RDS(on)",
                inputs={"load_A": 10, "rds_on_max_at_25C_minus_4p5V_ohm": 0.0123},
                chosen_value="1.23 W at the AOS 25 °C test point, not a hot-junction bound",
                tolerance="Not a thermal, switching SOA, or copper qualification; verify on the actual board.",
            ),
        ),
    )


def lowerer() -> RegisteredLowerer:
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        _LOWERER, frozenset({_FAMILY}), _build,
        parameter_keys=("profile",), port_keys=tuple(_PORTS), required_port_keys=tuple(_PORTS),
        parameter_choices=(("profile", (_PROFILE_KEY,)),), required_parameter_keys=("profile",),
        port_directions=tuple(_PORTS.items()), reference_port_keys=("gnd",),
        supply_port_keys=("vin",), required_exact_part=_MOSFET,
    )


def verify(bom: BOM) -> None:
    """Match exact orders and independently recover the entire contact partition."""
    orders = {(_SWITCH, role): (mpn, lcsc, value) for role, _, mpn, lcsc, value in _SWITCH_PARTS}
    orders.update({(terminal, "connector"): (_TERMINAL, "C8404", _TERMINAL)
                   for terminal in _TERMINALS})
    terminal = reviewed_part(_TERMINAL)
    if not terminal or terminal.operating_limits.get("current_a", 0) < _MAX_LOAD_A:
        raise ValueError("reviewed IEC screw-terminal ratings do not cover the load")

    refs = {}
    sheets = {}
    for part in bom.parts:
        owner = (part.lowering_requirement_id, part.lowering_role)
        if owner not in orders:
            raise ValueError(f"unexpected high-side component owner: {owner}")
        role = owner[0] if owner[1] == "connector" else owner[1]
        if role in refs:
            raise ValueError(f"repeated high-side component owner: {owner}")
        mpn, lcsc, value = orders[owner]
        record = reviewed_part(mpn)
        if (
            not part.assembly or not record or record.lcsc != lcsc
            or (part.mpn or "").casefold() != mpn.casefold()
            or part.value.casefold() != value.casefold()
            or (part.symbol, part.footprint) != (record.symbol, record.footprint)
            or (part.lcsc is not None and part.lcsc != lcsc)
        ):
            raise ValueError(f"incorrect high-side component identity for {owner}: expected {mpn}")
        refs[role] = part.ref
        sheets[part.ref] = part.sheet
    if len(refs) != len(orders) or bom.no_connect_pins:
        raise ValueError("missing high-side components or unreviewed no-connects")

    nets = {}
    members = defaultdict(set)
    for net in bom.connections:
        for endpoint in net.endpoints:
            pad = (endpoint.ref, endpoint.pin)
            if sheets.get(endpoint.ref) != net.sheet or pad in nets:
                raise ValueError(f"unknown, repeated or wrong-sheet high-side contact: {pad}")
            nets[pad] = net.net_name
            members[net.net_name].add(pad)

    accounted = set()

    def connected(description, *contacts):
        pads = {(refs[role], pin) for role, pin in contacts}
        if members.get(nets.get(next(iter(pads)))) != pads:
            raise ValueError(f"incorrect {description} contact path")
        accounted.update(pads)

    # Independent manufacturer/contact witness; do not use the lowerer's output or port map.
    connected("protected supply to MOSFET source and clamp cathode",
              ("supply", "1"), ("pfet", "1"), ("pfet", "2"), ("pfet", "3"), ("clamp", "1"),
              ("gate_pullup", "1"))
    connected("MOSFET drain and exposed thermal pad to load",
              ("load", "1"), *(("pfet", pin) for pin in ("5", "6", "7", "8", "9")))
    connected("gate clamp anode and pull paths", ("pfet", "4"), ("clamp", "2"),
              ("gate_pullup", "2"), ("gate_sink", "1"))
    connected("series collector current limit", ("gate_sink", "2"), ("collector_limit", "1"))
    connected("NPN collector gate sink", ("collector_limit", "2"), ("npn", "3"))
    connected("logic enable through base resistor", ("logic", "1"), ("base_drive", "1"))
    connected("NPN base drive and pull-down", ("base_drive", "2"), ("base_pulldown", "1"), ("npn", "1"))
    connected("common return and NPN emitter", ("supply", "2"), ("logic", "2"), ("load", "2"),
              ("npn", "2"), ("base_pulldown", "2"))
    if nets.keys() != accounted:
        raise ValueError("unexpected additional high-side contacts")
    pins = bom.lowerer_ownership
    if len(pins) != len(nets) or {(p.ref, p.pin): p.net for p in pins} != nets:
        raise ValueError("canonical high-side contact ownership differs from the connected graph")


def finish_power_paths(pcb, bom):
    """Only an intact owned power stage can authorize adding parallel copper."""
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from kicraft.autoplacer.routing_board import run_pcbnew_script

    if not any(p.resolution_id == _LOWERER for p in bom.parts):
        return None
    verify(bom)
    terminals = {p.lowering_requirement_id: p.ref for p in bom.parts
                 if p.lowering_role == "connector"}
    fet = next(p for p in bom.parts if p.lowering_role == "pfet")
    network = reviewed_part(fet.mpn).support_network
    contacts = {
        "source": tuple((fet.ref, pin) for pin in network["source_pins"]),
        "drain": tuple((fet.ref, pin) for pin in network["drain_pins"]),
        "supply_positive": (terminals["supply"], "1"),
        "load_positive": (terminals["load"], "1"),
        "returns": tuple((terminals[k], "2") for k in _TERMINALS),
    }
    with TemporaryDirectory(prefix="kicraft-power-path-") as tmp:
        result = Path(tmp) / "copper.json"
        run_pcbnew_script(
            "import json\n"
            "from pathlib import Path\n"
            "from kicraft.autoplacer.brain.highside_copper import HighsideCopperSpec, finish_highside_copper\n"
            f"proof = finish_highside_copper({str(pcb)!r}, HighsideCopperSpec(**{contacts!r}))\n"
            f"Path({str(result)!r}).write_text(json.dumps(proof))\n"
        )
        proof = json.loads(result.read_bytes())
        if proof.get("ok") is not True:
            raise ValueError("unverified source, drain or return copper")
        return proof
