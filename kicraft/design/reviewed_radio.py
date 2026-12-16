"""STM32L031 SPI1, an independently powered 868 MHz module, and I2C1 sensor port."""

from __future__ import annotations

from collections import defaultdict
from .models import BOM, FunctionalSpec, IntentSlot
from .part_identity import reviewed_part

# Pending decisions answered only by explicit acceptance of this entire profile.
PROFILE_DECISIONS = frozenset(["radio-region","sensor-input-signal"])
QUESTION = "Can you use the 868 MHz module with two tracking 3.3 V regulators and a short 3.3 V I2C sensor cable?"
PROFILE = (
    "Conducted bench evaluation only, 868 MHz DL-RFM95, no regional or radiated operation approval. "
    "Use a rated 50 ohm load on the SMA. Two external protected tracking 3.3 V regulators, common "
    "return, separately rated 300 mA radio and 150 mA logic including a 20 mA maximum sensor. "
    "Both rails 3.20–3.40 V at pins including ripple, within 0.1 V of each other throughout sequencing, "
    "powered simultaneously; never backfeed through a programmer or sensor. No hot-plug. "
    "Sensor terminal 1–4: logic 3V3, GND, SDA, SCL; open drain 100 kHz, total bus ≤100 pF, "
    "3 mA sink, no external pulls. Internal HSI, SPI1 mode 0 ≤1 MHz. Configure radio reset open drain. "
    "SWD 1–6: VTref sense, ground, SWDIO, SWCLK, NRST, NC. Keep SWD active. "
    "Use a 1.57 mm edge, short 50 ohm trace, continuous return and ground stitching, no routing "
    "under the module. Check the SMA launch, impedance, supply transients and EMC separately."
)
_FAMILY = "stm32l031-spi-radio"
_ID = _FAMILY + "@1"
_MCU = "STM32L031K6T6"
_MODULE = "DL-RFM95-868M"
_POWER = "WJ126V-5.0-02P-14-00A"
_SENSOR = "WJ126V-5.0-04P-14-00A"
_CAP = "CL10B104KO8NNNC"
_BULK = "GRM31CR71E106KA12L"
_BIAS = "0603WAF1002T5E"
_PULL = "RC0603FR-075K1L"
_ORDERS = {
    _MCU: "C94085",
    _MODULE: "C2844472",
    _POWER: "C8404",
    _SENSOR: "C2931152",
    _CAP: "C66501",
    _BULK: "C77093",
    _BIAS: "C25804",
    _PULL: "C105580",
    "132289": "C3172723",
    "68000-406HLF": "C178289",
    "CC0805KKX7R0BB105": "C5370002",
}
_PORTS = ("vdd", "radio_vdd", "gnd", "sda", "scl")
_MODE = {"band_mhz": 868, "sensor_bus": "i2c1", "clock": "hsi"}
_CORE = ("microcontroller", "lora-radio-module", "sma-connector")


INTERFACE_NAMES = ("SX1276", "SX1276 module", "STM32L0", "STM32L0 MCU",
                   "SMA", "SMA antenna connector", "SMA connector", "screw-terminal sensor input")


def prepare(source: IntentSlot):
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    allowed = {"screw terminal", *(name.casefold() for name in (*INTERFACE_NAMES, *_ORDERS))}
    if (
        source.assumptions
        or source.form_factor
        or any(s.casefold() not in allowed for s in source.named_parts)
    ):
        raise ValueError("unreviewed radio package, mechanical or operating constraint")
    from .part_identity import canonical_physical_features, reviewed_part, reviewed_record_realizes_class

    hardware = {role: reviewed_part(order) for role, order in zip(
        (*_CORE, "screw-terminal"), (_MCU, _MODULE, "132289", _SENSOR), strict=True
    )}
    claims = {}
    roles = (*_CORE, "screw-terminal")
    for row in source.obligations:
        if row.kind == "external_interface" and row.protocol in {"lora", "sensor-input-unspecified"}:
            if ("external_interface", row.protocol) in claims:
                raise ValueError(f"{row.original_obligation_id}: repeated radio interface")
            claims["external_interface", row.protocol] = row.original_obligation_id
            continue
        if row.kind == "physical":
            name = row.component_class
        elif row.kind == "quantity" and row.minimum == 1:
            name = row.subject
        else:
            raise ValueError(f"{row.original_obligation_id}: incompatible radio requirement")
        features = canonical_physical_features(name)
        matches = [role for role in roles if features == canonical_physical_features(role)
                   or (features <= canonical_physical_features(role)
                       and reviewed_record_realizes_class(hardware[role], name))]
        if len(matches) != 1 or (row.kind, matches[0]) in claims:
            raise ValueError(f"{row.original_obligation_id}: incompatible or repeated radio requirement")
        claims[row.kind, matches[0]] = row.original_obligation_id
    if any(("physical", role) not in claims for role in roles):
        raise ValueError("missing typed radio, controller or sensor connector requirement")
    ids = {name: [claims[kind, role] for role in group for kind in ("physical", "quantity")
                  if (kind, role) in claims]
           for name, group in (("RADIO", _CORE), ("SENSOR", ("screw-terminal",)))}
    ids["RADIO"].extend(value for (kind, _), value in claims.items() if kind == "external_interface")
    spec = FunctionalSpec(
        blocks=[
            dict(name=name, category=category, purpose=purpose, obligation_ids=ids.get(name, []))
            for name, category, purpose in (
                ("RADIO", "process", "SPI controller, debug access and 868 MHz radio to SMA"),
                ("SENSOR", "interface", "Open-drain sensor input with power and common return"),
                ("LOGIC POWER", "power", "Regulated controller and sensor supply"),
                ("RF POWER", "power", "Dedicated regulated module supply"),
            )
        ],
        connections=[
            dict(from_block=name, to_block="RADIO", signal_type=kind, description=detail)
            for name, kind, detail in (
                ("LOGIC POWER", "power", "Controller supply"),
                ("RF POWER", "power", "Radio supply"),
                ("SENSOR", "bus", "I2C1 sensor data"),
            )
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    sheet = "RADIO NODE"
    return ReviewedDraft(
        spec,
        ArchitectureIntent(
            sheets=[
                dict(
                    name=sheet,
                    stem="RADIO_NODE",
                    role="main",
                    function="MCU, SPI radio and I2C sensor",
                ),
                *(
                    dict(name=name, stem=name.replace(" ", "_"), role=role, function=function)
                    for name, role, function in (
                        ("LOGIC POWER", "logic", "Regulated logic input"),
                        ("RF POWER", "rf", "Regulated radio input"),
                        ("SENSOR PORT", "sensor", "External I2C cable terminal"),
                    )
                ),
            ],
            requirements=[
                dict(
                    id="core",
                    role="mcu_core",
                    family=_FAMILY,
                    exact_part=_MCU,
                    programming="swd",
                    parameters=_MODE,
                    sheet=sheet,
                    functional_blocks=["RADIO"],
                    obligation_ids=ids["RADIO"],
                    supply_bindings={"vdd": "+3V3", "radio_vdd": "+3V3_RF"},
                    ties={"gnd": "GND"},
                ),
                *(
                    dict(
                        id=key,
                        role="power_input",
                        family="screw-terminal",
                        exact_part=_POWER,
                        ties={"negative": "GND"},
                        sheet=block,
                        functional_blocks=[block],
                    )
                    for key, block in (("logic", "LOGIC POWER"), ("rf", "RF POWER"))
                ),
                dict(
                    id="sensor",
                    role="connector",
                    family="screw-terminal",
                    exact_part=_SENSOR,
                    ties={"pin1": "+3V3", "pin2": "GND"},
                    sheet="SENSOR PORT",
                    functional_blocks=["SENSOR"],
                    obligation_ids=ids["SENSOR"],
                ),
            ],
            signals=[
                {"name": name, "from": "core." + name.lower(), "to": f"sensor.pin{pin}"}
                for name, pin in (("SDA", 3), ("SCL", 4))
            ],
            power={
                "rails": {
                    "+3V3": {"voltage": 3.3, "from": "logic.positive"},
                    "+3V3_RF": {"voltage": 3.3, "from": "rf.positive"},
                }
            },
            obligations=source.obligations,
            assumptions=[PROFILE],
        ),
    )


# ST DocID027063 Rev 4 tables 15/16 and Fig 13; DreamLNK V1.0 table 2.
_DEVICES = {
    "mcu": (
        "U",
        _MCU,
        {
            1: "vdd",
            4: "nrst",
            5: "vdd",
            10: "nss",
            11: "sck",
            12: "miso",
            13: "mosi",
            14: "reset",
            15: "dio0",
            16: "gnd",
            17: "vdd",
            18: "dio1",
            19: "dio2",
            23: "swdio",
            24: "swclk",
            29: "scl",
            30: "sda",
            31: "boot",
            32: "gnd",
        },
    ),
    "radio": (
        "U",
        _MODULE,
        {
            1: "gnd",
            2: "miso",
            3: "mosi",
            4: "sck",
            5: "nss",
            6: "reset",
            8: "gnd",
            9: "antenna",
            10: "gnd",
            13: "radio_vdd",
            14: "dio0",
            15: "dio1",
            16: "dio2",
        },
    ),
    "sma": ("J", "132289", {1: "antenna", 2: "gnd"}),
    "swd": ("J", "68000-406HLF", {1: "vdd", 2: "gnd", 3: "swdio", 4: "swclk", 5: "nrst"}),
}
_VALUES = {
    "swd": "SWD 1x06",
    "sma": "SMA 50 ohm end launch",
    "mcu": _MCU,
    "radio": "DL-RFM95-868M (SX1276)",
}
_PASSIVES = {
    "vdd1": (_CAP, "100nF", "vdd", "gnd"),
    "vdd2": (_CAP, "100nF", "vdd", "gnd"),
    "vdda": (_CAP, "100nF", "vdd", "gnd"),
    "analog_bulk": ("CC0805KKX7R0BB105", "1uF", "vdd", "gnd"),
    "logic_bulk": (_BULK, "10uF", "vdd", "gnd"),
    "rf_bulk": (_BULK, "10uF", "radio_vdd", "gnd"),
    "rf_bypass": (_CAP, "100nF", "radio_vdd", "gnd"),
    "reset_filter": (_CAP, "100nF", "nrst", "gnd"),
    "boot_bias": (_BIAS, "10k", "boot", "gnd"),
    "reset_bias": (_BIAS, "10k", "vdd", "nrst"),
    "select_bias": (_BIAS, "10k", "radio_vdd", "nss"),
    "data_pull": (_PULL, "5.1k", "vdd", "sda"),
    "clock_pull": (_PULL, "5.1k", "vdd", "scl"),
}


def _build(req):
    from .lowering import (
        LoweringCalculation,
        LoweringGroup,
        LoweringLocalBypass,
        LoweringNoConnect,
        LoweringPin,
        _artifact,
        _require_ports,
    )

    ports = _require_ports(req, _PORTS)
    if not ports or req.parameters != _MODE or (req.exact_part or "").casefold() != _MCU.casefold():
        return None
    if len(set(ports.values())) != len(_PORTS) or ports["gnd"] != "GND":
        raise ValueError("radio requires common return and separate supply and bus contacts")
    groups, pins, nc = [], [], []
    devices = dict(_DEVICES)
    for role, (mpn, _, a, b) in _PASSIVES.items():
        devices[role] = ("R" if mpn in {_BIAS, _PULL} else "C", mpn, {1: a, 2: b})
    for role, (prefix, mpn, contacts) in devices.items():
        record = reviewed_part(mpn)
        if not record or record.lcsc != _ORDERS[mpn]:
            raise ValueError(f"unverified radio order: {mpn}")
        groups.append(
            LoweringGroup(
                role=role,
                reference_prefix=prefix,
                mpn=mpn,
                value=_PASSIVES[role][1] if role in _PASSIVES else _VALUES[role],
                symbol=record.symbol,
                footprint=record.footprint,
                datasheet=record.manufacturer_sources[0],
                sourcing_note=f"LCSC {record.lcsc}",
            )
        )
        for pin in record.contacts:
            key = contacts.get(int(pin))
            if key is None:
                nc.append(
                    LoweringNoConnect(
                        role=role, pin=pin, reason="Unused GPIO, DIO or spare debug contact"
                    )
                )
                continue
            net = ports.get(key, f"__KICRAFT_{req.id.upper()}__{key.upper()}")
            if key not in ports and net in ports.values():
                raise ValueError("external binding collides with a private radio contact")
            pins.append(LoweringPin(role=role, pin=pin, net=net))
    return _artifact(
        _ID,
        req,
        tuple(groups),
        tuple(pins),
        no_connects=tuple(nc),
        assumptions=(PROFILE,),
        named_part_identities=INTERFACE_NAMES,
        local_bypasses=tuple(
            LoweringLocalBypass(
                owner_role=owner,
                bypass_role=cap,
                power_pins=(p, "1"),
                ground_pins=(g, "2"),
                max_distance_mm=6,
            )
            for owner, cap, p, g in (
                ("mcu", "vdd1", "1", "32"),
                ("mcu", "vdd2", "17", "16"),
                ("mcu", "vdda", "5", "32"),
                ("radio", "rf_bypass", "13", "10"),
            )
        ),
        calculations=(
            LoweringCalculation(
                output="sensor_rise_time",
                equation="tr=0.8473 Rmax Cbus",
                inputs={"r_max_ohm": 5202, "total_capacitance_pf": 100},
                chosen_value="441 ns < 1000 ns",
                tolerance="2% total resistance allowance; worst pull current below 0.69 mA at 3.40 V",
            ),
        ),
    )


def lowerer():
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        _ID,
        frozenset({_FAMILY}),
        _build,
        required_exact_part=_MCU,
        parameter_keys=tuple(_MODE),
        required_parameter_keys=tuple(_MODE),
        parameter_choices=tuple((k, (v,)) for k, v in _MODE.items()),
        port_keys=_PORTS,
        required_port_keys=_PORTS,
        external_interface_protocols=("lora", "sensor-input-unspecified"),
        port_directions=tuple(
            (key, "input" if key in ("vdd", "radio_vdd") else "bidirectional") for key in _PORTS
        ),
        supply_port_keys=("vdd", "radio_vdd"),
        reference_port_keys=("gnd",),
    )


def verify(bom: BOM):
    """Reconstruct actual nets without using labels, lowerer pins or the MCU port map."""
    from .synthesis.fab_export import extract_lcsc_pin

    expected = {k: v[1] for k, v in _DEVICES.items()} | {k: v[0] for k, v in _PASSIVES.items()}
    expected.update(logic=_POWER, rf=_POWER, sensor=_SENSOR)
    refs = {}
    for p in bom.parts:
        role = p.lowering_role if p.lowering_requirement_id == "core" else p.lowering_requirement_id
        mpn = expected.pop(role, None)
        record = reviewed_part(mpn) if mpn else None
        if (
            not record
            or p.ref in refs
            or not p.assembly
            or p.mpn != mpn
            or (p.symbol, p.footprint) != (record.symbol, record.footprint)
            or extract_lcsc_pin(p.sourcing_note or "") != _ORDERS[mpn]
            or p.lcsc not in (None, _ORDERS[mpn])
            or p.resolution_id
            != (_ID if p.lowering_requirement_id == "core" else "screw-terminal@1")
        ):
            raise ValueError(f"wrong radio order or ownership: {p.ref}")
        refs[p.ref] = role
    if expected:
        raise ValueError("missing radio parts")
    nets = defaultdict(set)
    for net in bom.connections:
        for p in net.endpoints:
            nets[net.net_name].add(f"{refs[p.ref]}.{p.pin}")

    def group(s):
        return frozenset(s.split())

    groups = [
        "logic.1 sensor.1 mcu.1 mcu.5 mcu.17 swd.1 vdd1.1 vdd2.1 vdda.1 analog_bulk.1 logic_bulk.1 reset_bias.1 data_pull.1 clock_pull.1",
        "rf.1 radio.13 rf_bypass.1 rf_bulk.1 select_bias.1",
        "logic.2 rf.2 sensor.2 mcu.16 mcu.32 swd.2 radio.1 radio.8 radio.10 sma.2 vdd1.2 vdd2.2 vdda.2 analog_bulk.2 logic_bulk.2 rf_bulk.2 rf_bypass.2 reset_filter.2 boot_bias.2",
        "mcu.23 swd.3",
        "mcu.24 swd.4",
        "mcu.4 swd.5 reset_filter.1 reset_bias.2",
        "mcu.31 boot_bias.1",
        "mcu.29 sensor.4 clock_pull.2",
        "mcu.30 sensor.3 data_pull.2",
        "radio.9 sma.1",
        "mcu.10 radio.5 select_bias.2",
        "mcu.11 radio.4",
        "mcu.12 radio.2",
        "mcu.13 radio.3",
        "mcu.14 radio.6",
        "mcu.15 radio.14",
        "mcu.18 radio.15",
        "mcu.19 radio.16",
    ]
    if len(nets) != len(groups) or set(map(frozenset, nets.values())) != set(map(group, groups)):
        raise ValueError("radio, SPI, supply, programming or sensor contact mismatch")
    unused = group(
        "swd.6 radio.7 radio.11 radio.12 mcu.2 mcu.3 mcu.6 mcu.7 mcu.8 mcu.9 mcu.20 mcu.21 mcu.22 mcu.25 mcu.26 mcu.27 mcu.28"
    )
    if {f"{refs[p.ref]}.{p.pin}" for p in bom.no_connect_pins} != unused:
        raise ValueError("incorrect unused radio or MCU contacts")
