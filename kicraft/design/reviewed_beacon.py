"""Normal-voltage nRF52840 BLE advertising board with a Walsin chip antenna."""

from __future__ import annotations

from collections import defaultdict

from .models import BOM, IntentSlot
from .part_identity import canonical_physical_features, class_key, reviewed_part

FABRICATION_HOLD = "The BLE antenna corner, RF routing and rated MCU evidence need qualification."
QUESTION = (
    "Can you use a primary CR2032 for low-duty-cycle BLE advertising at room temperature, "
    "with no battery-life or RF performance guarantee before testing?"
)
PROFILE = (
    "Prototype only: one correctly inserted 3 V primary lithium CR2032 (never rechargeable, "
    "no charging circuit), at 15–30 °C. BLE advertising only, at 0 dBm or less; use short, "
    "low-duty-cycle bursts. Qualify pulse sag with the chosen cell, including end of life; "
    "keep 2.0–3.3 V at the board during all operating transients. Battery life is not specified. "
    "Nordic QIAA normal-voltage configuration 6, both DC/DC regulators disabled, no USB or NFC, "
    "external 32 MHz and 32.768 kHz crystals. Configure P0.11 as an active-low input with "
    "firmware debounce and P0.18 as nRESET. SWD 1–6: VTref sense only, GND, SWDIO, SWCLK, "
    "nRESET, NC. Never power the board through the debugger. "
    "Use the Nordic QIAA matching and return layout, followed by a top-layer 50 Ω launch "
    "sized from the actual two-layer 1.2 mm stack. Treat the stocked 0.8 pF ±0.1 pF bin "
    "and the Walsin 6.8 nH series inductor as starting populations for bench tuning. "
    "Reserve the dimensioned 6 × 6 mm antenna corner on both copper layers; only the specified "
    "top feed, matching launch and isolated land may enter it. Keep the coin cell, holder, "
    "enclosure metal and other hardware clear. Check 0.7–1.3 µF effective capacitance at "
    "DEC4, crystal load and startup, then conducted match and harmonics with the installed "
    "cell and enclosure before RF use; "
    "range, radiated performance and regulatory compliance are not established."
)
_FAMILY = "nrf52840-walsin-ble"
_ID = _FAMILY + "@2"
_MCU = "NRF52840-QIAA-R"
_ANTENNA = "RFANT3216120A5T"
_HOLDER = "BS-07-A1BJ001"
_BUTTON = "TL3342F260QG"
_SWD = "68000-406HLF"
_BIAS = "0603WAF1002T5E"
_HFXO = "ECS-320-8-37B-CKY-TR"
_LFXO = "NX3215SA-32.768K-STD-MUA-9"
_HF_LOAD = "GJM1555C1H120FB01D"
_CAP100N = "CL05B104KO5NNNC"
_CAP1U = "CL10B105KA8NNNC"
_MODE = {"power_mode": "normal-ldo", "lf_clock": "lfxo", "antenna": _ANTENNA}
_CLASSES = frozenset({"bluetooth-le-soc", "chip-antenna", "coin-cell-holder", "pushbutton"})
_ADVERTISING_PROTOCOL = "ble"
_ORDERS = {
    _MCU: "C190794", _ANTENNA: "C127629", _HOLDER: "C2979167", _BUTTON: "C2886894",
    _SWD: "C178289", _BIAS: "C25804", _HFXO: "C2636238", _LFXO: "C519280",
    _HF_LOAD: "C161304", _CAP100N: "C1525", _CAP1U: "C29936",
    "CL10B475KQ8NQNC": "C107368", "GRM1555C1H101JA01D": "C77177",
    "CGA3E2C0G1H821JT0Y0N": "C694499", "GJM1555C1HR80BB01D": "C76915",
    "GCM1555C1HR50WA16D": "C2912277", "HP0402-4N7H-N": "C2903683",
    "LQG15HS6N8J02D": "C77110",
}


def prepare(source: IntentSlot):
    from .architecture_intent import ArchitectureIntent
    from .models import FunctionalSpec
    from .reviewed_composition import ReviewedDraft

    named = {part.casefold() for part in source.named_parts}
    device = {"nrf52840", _MCU.casefold()}
    allowed = device | {"cr2032", "chip antenna", "chip-antenna"} | {mpn.casefold() for mpn in _ORDERS}
    if source.assumptions or source.form_factor or named - allowed:
        raise ValueError("unreviewed beacon part, mechanical or operating constraint")

    physical = set()
    claims = {}
    for fact in source.obligations:
        if fact.kind == "physical":
            key = class_key(fact.component_class)
            if key in {"microcontroller", "nrf52840"} and named & device:
                key = "bluetooth-le-soc"
            if "momentary-button" in canonical_physical_features(key):
                key = "pushbutton"
            valid = key in _CLASSES
            physical.add(key)
        elif fact.kind == "quantity":
            key = class_key(fact.subject)
            if key in {"microcontroller", "nrf52840"} and named & device:
                key = "bluetooth-le-soc"
            if key == "user-button" or "momentary-button" in canonical_physical_features(key):
                key = "pushbutton"
            valid = key in _CLASSES and fact.minimum == 1
        elif fact.kind == "quantitative":
            key = "pushbutton"
            valid = (
                class_key(fact.quantity) in {"pushbutton", "push-button", "user-button"}
                and fact.relation == "equal" and fact.value == 1
                and class_key(fact.unit) in {"item", "button"}
            )
        elif fact.kind == "external_interface":
            key, valid = _ADVERTISING_PROTOCOL, fact.protocol == _ADVERTISING_PROTOCOL
        else:
            key, valid = "", False
        claim = (fact.kind, key)
        if not valid or claim in claims:
            raise ValueError(f"{fact.original_obligation_id}: incompatible or repeated beacon obligation")
        claims[claim] = fact.original_obligation_id
    # The same named device may be captured as an exact source mention
    # without a redundant generic MCU row. A model suggestion is not proof.
    if source.evidence and any(
        part.identity in named & device and part.strength == "required" and part.source
        for part in source.evidence.parts
    ):
        physical.add("bluetooth-le-soc")
    if physical != _CLASSES:
        raise ValueError("missing typed BLE, chip antenna, battery-holder or button obligation")
    core = [claims["physical", key] for key in ("bluetooth-le-soc", "chip-antenna", "pushbutton")
            if ("physical", key) in claims]
    core.extend(identifier for (kind, key), identifier in claims.items()
                if kind != "physical" and key != "coin-cell-holder")
    power = [claims[kind, "coin-cell-holder"] for kind in ("physical", "quantity")
             if (kind, "coin-cell-holder") in claims]
    spec = FunctionalSpec(
        blocks=[
            dict(name="BEACON", category="process", purpose="BLE advertising, matching, chip antenna and user button", obligation_ids=core),
            dict(name="CELL", category="power", purpose="Removable primary CR2032 with shared return", obligation_ids=power),
        ],
        connections=[dict(from_block="CELL", to_block="BEACON", signal_type="power", description="Nominal 3 V and common return")],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, ArchitectureIntent(
        sheets=[
            dict(name="BEACON", stem="BEACON", role="main", function="Low-power radio and RF launch"),
        ],
        requirements=[
            dict(id="core", role="mcu_core", family=_FAMILY, exact_part=_MCU,
                 parameters=_MODE, programming="swd", sheet="BEACON", functional_blocks=["BEACON"],
                 obligation_ids=core, supply_bindings={"vdd": "VBAT"}, ties={"gnd": "GND"}),
            dict(id="cell", role="power_input", family="coin-cell-holder", exact_part=_HOLDER,
                 parameters={"cell_format": "CR2032"}, sheet="BEACON", functional_blocks=["CELL"],
                 obligation_ids=power, ties={"negative": "GND"}),
        ],
        power={"rails": {"VBAT": {"voltage": 3.0, "from": "cell.positive"}}},
        obligations=source.obligations,
        assumptions=[PROFILE],
    ))


# Nordic PS v1.11 Fig. 223 / Table 81. The vendored exposed ground pad is 0
# (74 in the reference). DEC5 is populated so the design does not depend on
# a vendor lot's build suffix. The 0.8 pF bin is ±0.1 pF rather than ±10%;
# both Walsin and Nordic values are prototype tuning starts, not a match result.
_DEVICES = {
    "mcu": ("U", _MCU, _MCU, {
        "A22": "vdd", "B1": "vdd", "W1": "vdd", "AD14": "vdd", "AD23": "vdd", "Y2": "vdd",
        "B7": "gnd", "F23": "gnd", "0": "gnd", "AD2": "gnd",
        "C1": "dec1", "D23": "dec3", "B5": "dec46", "E24": "dec46", "N24": "dec5",
        "B24": "hfx_in", "A23": "hfx_out", "D2": "lfx_in", "F2": "lfx_out",
        "H23": "rf_ic", "T2": "button", "AC13": "reset", "AA24": "swclk", "AC24": "swdio",
    }),
    "antenna": ("AE", _ANTENNA, "Walsin 2.4 GHz ceramic antenna", {"1": "rf_feed"}),
    "button": ("SW", _BUTTON, "User button, active low", {"1": "button", "2": "gnd"}),
    "swd": ("J", _SWD, "SWD 1x06", {"1": "vdd", "2": "gnd", "3": "swdio", "4": "swclk", "5": "reset"}),
    "hfxo": ("X", _HFXO, "32 MHz, 8 pF", {"1": "hfx_in", "2": "gnd", "3": "hfx_out", "4": "gnd"}),
    "lfxo": ("X", _LFXO, "32.768 kHz, 9 pF", {"1": "lfx_in", "2": "lfx_out"}),
}
_PASSIVES = {
    "bulk": ("C", "CL10B475KQ8NQNC", "4.7uF", "vdd", "gnd"),
    "vdd_b1": ("C", _CAP1U, "1uF", "vdd", "gnd"),
    "vdd_a22": ("C", _CAP100N, "100nF", "vdd", "gnd"),
    "vdd_ad14": ("C", _CAP100N, "100nF", "vdd", "gnd"),
    "vdd_ad23": ("C", _CAP100N, "100nF", "vdd", "gnd"),
    "dec1": ("C", _CAP100N, "100nF", "dec1", "gnd"),
    "dec3": ("C", "GRM1555C1H101JA01D", "100pF", "dec3", "gnd"),
    "dec46": ("C", _CAP1U, "1uF", "dec46", "gnd"),
    "dec5": ("C", "CGA3E2C0G1H821JT0Y0N", "820pF", "dec5", "gnd"),
    "hfx_in": ("C", _HF_LOAD, "12pF", "hfx_in", "gnd"),
    "hfx_out": ("C", _HF_LOAD, "12pF", "hfx_out", "gnd"),
    "lfx_in": ("C", _HF_LOAD, "12pF", "lfx_in", "gnd"),
    "lfx_out": ("C", _HF_LOAD, "12pF", "lfx_out", "gnd"),
    "reset_bias": ("R", _BIAS, "10k", "vdd", "reset"),
    "button_bias": ("R", _BIAS, "10k", "vdd", "button"),
    "rf_shunt_ic": ("C", "GJM1555C1HR80BB01D", "0.8pF", "rf_ic", "gnd"),
    "rf_shunt_line": ("C", "GCM1555C1HR50WA16D", "0.5pF", "rf_line", "gnd"),
    "rf_series_ic": ("L", "HP0402-4N7H-N", "4.7nH", "rf_ic", "rf_line"),
    "launch": ("L", "LQG15HS6N8J02D", "6.8nH", "rf_line", "rf_feed"),
}


def _build(req):
    from .lowering import (
        LoweringGroup, LoweringLocalBypass, LoweringNoConnect, LoweringPin, _artifact, _require_ports,
    )

    ports = _require_ports(req, ("vdd", "gnd"))
    if not ports or req.parameters != _MODE or (req.exact_part or "").casefold() != _MCU.casefold():
        return None
    if ports["gnd"] != "GND" or ports["vdd"] == ports["gnd"]:
        raise ValueError("the beacon requires separate battery positive and common ground")
    groups, pins, unused = [], [], []
    devices = _DEVICES | {role: (prefix, mpn, value, {"1": a, "2": b})
                          for role, (prefix, mpn, value, a, b) in _PASSIVES.items()}
    for role, (prefix, mpn, value, contacts) in devices.items():
        record = reviewed_part(mpn)
        if not record or record.lcsc != _ORDERS[mpn] or not contacts.keys() <= set(record.contacts):
            raise ValueError(f"unverified beacon order or contact: {mpn}")
        groups.append(LoweringGroup(role=role, reference_prefix=prefix, mpn=mpn, value=value,
                                    symbol=record.symbol, footprint=record.footprint,
                                    datasheet=record.manufacturer_sources[0], sourcing_note=f"LCSC {record.lcsc}"))
        for pin in record.contacts:
            if (key := contacts.get(pin)) is None:
                unused.append(LoweringNoConnect(role=role, pin=pin, reason="Isolated land or unused interface contact"))
                continue
            net = ports.get(key, f"__KICRAFT_{req.id.upper()}__{key.upper()}")
            if key not in ports and net in ports.values():
                raise ValueError("external binding collides with a private beacon contact")
            pins.append(LoweringPin(role=role, pin=pin, net=net))
    return _artifact(
        _ID, req, tuple(groups), tuple(pins), no_connects=tuple(unused), assumptions=(PROFILE,),
        named_part_identities=("nRF52840",),
        local_bypasses=tuple(
            LoweringLocalBypass(owner_role="mcu", bypass_role=role, power_pins=(pin, "1"),
                                ground_pins=(ground, "2"), max_distance_mm=distance)
            for role, pin, ground, distance in (
                ("bulk", "W1", "0", 6), ("vdd_b1", "B1", "B7", 4), ("vdd_a22", "A22", "0", 4),
                ("vdd_ad14", "AD14", "0", 4), ("vdd_ad23", "AD23", "0", 4), ("dec1", "C1", "B7", 4),
                ("dec3", "D23", "F23", 3), ("dec46", "E24", "F23", 3), ("dec5", "N24", "F23", 4),
                ("rf_shunt_ic", "H23", "F23", 2),
            )
        ),
    )


def lowerer():
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        _ID, frozenset({_FAMILY}), _build, required_exact_part=_MCU,
        parameter_keys=tuple(_MODE), required_parameter_keys=tuple(_MODE),
        parameter_choices=tuple((key, (value,)) for key, value in _MODE.items()),
        port_keys=("vdd", "gnd"), required_port_keys=("vdd", "gnd"),
        port_directions=(("vdd", "input"), ("gnd", "bidirectional")),
        supply_port_keys=("vdd",), reference_port_keys=("gnd",),
        external_interface_protocols=(_ADVERTISING_PROTOCOL,),
    )


def grounded_unused_vbus(part, pin: str, bom: BOM) -> bool:
    """Nordic PS v1.11 Fig. 223: ground VBUS only with USB entirely unused."""
    record = reviewed_part(_MCU)
    if (pin != "AD2" or part.resolution_id != _ID or part.lowering_role != "mcu"
            or part.mpn != _MCU or (part.symbol, part.footprint) != (record.symbol, record.footprint)):
        return False
    usb_pins = {"AC5", "AD4", "AD6"}  # DECUSB, D−, D+
    return (
        usb_pins <= {p.pin for p in bom.no_connect_pins if p.ref == part.ref}
        and not any(p.ref == part.ref and p.pin in usb_pins
                    for net in bom.connections for p in net.endpoints)
    )


def bind_placement(bom: BOM):
    """The metal cell and antenna exclusion area belong to one physical island."""
    verify(bom)
    refs = {part.lowering_role: part.ref for part in bom.parts}
    bom.ic_groups[refs["mcu"]] = [refs["holder"], refs["antenna"]]


def board_geometry(architecture, bom, form_factor):
    if not any(req.family == _FAMILY for req in architecture.requirements):
        return None
    verify(bom)
    if form_factor is not None or len({part.sheet for part in bom.parts}) != 1:
        raise ValueError("the antenna launch requires its qualified rectangular board")
    refs = {part.lowering_role: part.ref for part in bom.parts}
    # Top view, millimetres relative to QIAA pin-0 centre. The two crystals
    # stay to the left and below the SoC, away from the upper RF corridor.
    local = {
        "mcu": (0, 0, 0),
        "rf_shunt_ic": (-1.25, -4.45, 180),
        "rf_series_ic": (1.0, -4.45, 0),
        "rf_shunt_line": (1.45, -6.0, 0),
        "dec3": (-3.52, -4.45, 180),
        "dec46": (-2.525, -6.15, 180),
        "dec5": (3.55, -5.4, 90),
        "vdd_ad23": (4.5, -2.6, 90),
        "vdd_ad14": (4.5, 0, 90),
        "vdd_a22": (-4.55, -1.6, 270),
        "vdd_b1": (-4.85, 2.10, 90),
        "dec1": (-2.3, 4.65, 0),
        "bulk": (1.8, 5.1, 0),
        "hfxo": (-7.15, -4.1, 0),
        "hfx_in": (-7.7, -1.4, 180),
        "hfx_out": (-7.7, -6.6, 180),
        "lfxo": (-1.2, 7.65, 180),
        "lfx_in": (-4.85, 7.65, 180),
        "lfx_out": (2.5, 7.65, 0),
        "reset_bias": (6.55, 3.45, 0),
        "button_bias": (0, 11.0, 0),
    }
    poses = {refs[role]: (45 + x, 10 + y, rotation)
             for role, (x, y, rotation) in local.items()}
    # Walsin V05 p.3: square keepout abuts both edges. Place the series
    # inductor just outside it; its pad 2 is 1.595 mm from the feed origin.
    poses.update({
        refs["antenna"]: (57.58, 1.74, 0),
        refs["launch"]: (52.82, 1.74, 0),
        refs["holder"]: (7, 38, 0),
        refs["swd"]: (51, 39, 90),
        refs["button"]: (40, 33, 0),
    })
    return {"shape": "rectangle", "outline": [(0, 0), (60, 0), (60, 56), (0, 56)],
            "positions": poses}


def verify(bom: BOM):
    """Independently witness contact membership without trusting net labels."""
    from .synthesis.fab_export import extract_lcsc_pin

    expected = {role: row[1] for role, row in (_DEVICES | _PASSIVES).items()} | {"holder": _HOLDER}
    refs = {}
    for part in bom.parts:
        role = part.lowering_role
        mpn = expected.pop(role, None)
        record = reviewed_part(mpn) if mpn else None
        if (not record or part.ref in refs or not part.assembly or part.mpn != mpn
                or part.lowering_requirement_id != ("cell" if role == "holder" else "core")
                or part.resolution_id != ("coin-cell-holder@1" if role == "holder" else _ID)
                or (part.symbol, part.footprint) != (record.symbol, record.footprint)
                or extract_lcsc_pin(part.sourcing_note or "") != _ORDERS[mpn]
                or part.lcsc not in (None, _ORDERS[mpn])):
            raise ValueError(f"wrong beacon order or ownership: {part.ref}")
        refs[part.ref] = role
    if expected:
        raise ValueError("missing beacon parts")

    groups = (
        "holder.1 mcu.A22 mcu.B1 mcu.W1 mcu.AD14 mcu.AD23 mcu.Y2 bulk.1 vdd_b1.1 vdd_a22.1 vdd_ad14.1 vdd_ad23.1 swd.1 reset_bias.1 button_bias.1",
        "holder.2 mcu.B7 mcu.F23 mcu.0 mcu.AD2 button.2 swd.2 hfxo.2 hfxo.4 bulk.2 vdd_b1.2 vdd_a22.2 vdd_ad14.2 vdd_ad23.2 dec1.2 dec3.2 dec46.2 dec5.2 hfx_in.2 hfx_out.2 lfx_in.2 lfx_out.2 rf_shunt_ic.2 rf_shunt_line.2",
        "mcu.C1 dec1.1", "mcu.D23 dec3.1", "mcu.B5 mcu.E24 dec46.1", "mcu.N24 dec5.1",
        "mcu.B24 hfxo.1 hfx_in.1", "mcu.A23 hfxo.3 hfx_out.1", "mcu.D2 lfxo.1 lfx_in.1", "mcu.F2 lfxo.2 lfx_out.1",
        "mcu.AC13 swd.5 reset_bias.2", "mcu.AA24 swd.4", "mcu.AC24 swd.3", "mcu.T2 button.1 button_bias.2",
        "mcu.H23 rf_shunt_ic.1 rf_series_ic.1", "rf_series_ic.2 rf_shunt_line.1 launch.1", "launch.2 antenna.1",
    )
    nets = defaultdict(set)
    for net in bom.connections:
        nets[net.net_name].update(f"{refs[p.ref]}.{p.pin}" for p in net.endpoints)
    expected_nets = {frozenset(row.split()) for row in groups}
    if len(nets) != len(groups) or set(map(frozenset, nets.values())) != expected_nets:
        raise ValueError("beacon supply, return, oscillator, user input, SWD or RF topology mismatch")
    connected = set().union(*expected_nets)
    unused = ({f"mcu.{pin}" for pin in reviewed_part(_MCU).contacts} - connected) | {"antenna.2", "swd.6"}
    if {f"{refs[p.ref]}.{p.pin}" for p in bom.no_connect_pins} != unused:
        raise ValueError("incorrect open beacon contacts")
