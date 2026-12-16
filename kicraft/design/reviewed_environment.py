"""BME280 in I²C mode, powered from a regulated host, Bosch Fig. 17."""

from collections import Counter

from .models import BOM, FunctionalSpec, IntentSlot
from .part_identity import class_key, reviewed_part
from .qwiic import I2C_HEADER_PROTOCOL

QUESTION = (
    "Can the Qwiic host supply regulated 3.3 V and both pull-ups, with address 0x76 available?"
)
PROFILE = (
    "Qwiic host supplies 3.20–3.40 V at the board, common return and at least 15 mA. "
    "Host controller with external 4.7 kΩ ±5% effective pull-ups to the same rail, "
    "100 kHz maximum, ≤100 pF total per line. No hot insertion or 5 V. "
    "One BME280 at 0x76; CSB high, SDO low. Green LED indicates supply presence. "
    "Keep the sensor vent clear of coating, moisture and heat from the power indicator."
)
FAMILY = "bme280-i2c-target"
ID = FAMILY + "@1"
_JST = "SM04B-SRSS-TB(LF)(SN)"
_PARTS = {
    "sensor": ("U", "BME280", "C92489", "BME280"),
    "core_bypass": ("C", "CL10B104KO8NNNC", "C66501", "100nF"),
    "io_bypass": ("C", "CL10B104KO8NNNC", "C66501", "100nF"),
    "indicator": ("D", "LTST-C190KGKT", "C125094", "Green power LED"),
    "limit": ("R", "AC0603FR-071KL", "C116692", "1k"),
}
_PORTS = {"vdd": "input", "gnd": "bidirectional", "sda": "bidirectional", "scl": "input"}


def prepare(source: IntentSlot):
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    if source.assumptions or any(
        n.casefold() not in {"qwiic", "bme280", _JST.casefold()} for n in source.named_parts
    ):
        raise ValueError("unreviewed sensor order or operating assumption")
    form = source.form_factor
    if form and (form.shape != "hexagon" or form.standard or form.size_mm is not None
                 or form.corner_radius_mm is not None or form.chamfer_mm is not None):
        raise ValueError("unreviewed sensor mechanics")
    roles = {"environmental-sensor", "qwiic-connector", "indicator-led"}
    aliases = {"led": "indicator-led", "power-led": "indicator-led", "qwiic-header": "qwiic-connector"}
    physical = set()
    claims = {}
    for row in source.obligations:
        if row.kind in {"physical", "quantity"}:
            key = class_key(row.component_class if row.kind == "physical" else row.subject)
            key = aliases.get(key, key)
            valid = key in roles and (row.kind == "physical" or row.minimum == 1)
            if row.kind == "physical":
                physical.add(key)
        elif row.kind == "external_interface":
            key, valid = "qwiic-connector", row.protocol == I2C_HEADER_PROTOCOL
        elif row.kind == "fabrication":
            key = "outline"
            valid = (form is not None and row.feature in {"hexagonal-board-outline", "hexagonal-outline"}
                     and row.minimum is None)
        else:
            key, valid = "", False
        claim = (row.kind, key)
        if not valid or claim in claims:
            raise ValueError(f"{row.original_obligation_id}: unreviewed or repeated sensor obligation")
        claims[claim] = row.original_obligation_id
    if physical != roles:
        raise ValueError("expected one Qwiic port, sensor and indicator")
    port = [claims["physical", "qwiic-connector"]]
    sensor = [claims["physical", key] for key in ("environmental-sensor", "indicator-led")]
    for (kind, key), identifier in claims.items():
        if kind not in {"physical", "fabrication"}:
            (port if key == "qwiic-connector" else sensor).append(identifier)
    spec = FunctionalSpec(
        blocks=[
            dict(
                name="HOST",
                category="interface",
                purpose="Qwiic input for power and host I2C",
                obligation_ids=port,
            ),
            dict(
                name="SENSOR",
                category="process",
                purpose="Temperature, humidity, pressure and supply indication",
                obligation_ids=sensor,
            ),
        ],
        connections=[
            dict(from_block="HOST", to_block="SENSOR", signal_type=kind, description=desc)
            for kind, desc in [("power", "Regulated 3.3 V"), ("bus", "I2C Standard-mode")]
        ],
        assumptions=[PROFILE],
        obligations=source.obligations,
    )
    arch = ArchitectureIntent(
        sheets=[
            dict(name="SENSOR", role="main", stem="SENSOR", function="Qwiic sensor target"),
            dict(name="HOST", role="host", stem="HOST", function="Qwiic bus and supply entry"),
        ],
        requirements=[
            dict(
                id="host",
                sheet="HOST",
                role="power_input",
                family="qwiic-header",
                exact_part=_JST,
                parameters={"pullup_policy": "external", "bus_capacitance_pf": 100},
                ties={"ground": "GND"},
                functional_blocks=["HOST"],
                obligation_ids=port,
            ),
            dict(
                id="target",
                sheet="SENSOR",
                role="sensor",
                family=FAMILY,
                exact_part="BME280",
                supply="+3V3",
                ties={"gnd": "GND"},
                functional_blocks=["SENSOR"],
                obligation_ids=sensor,
            ),
        ],
        signals=[
            {"name": k.upper(), "from": "host." + k, "to": "target." + k} for k in ("sda", "scl")
        ],
        power={"rails": {"+3V3": {"voltage": 3.3, "from": "host.vcc"}}},
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, arch)


def _build(req):
    from .lowering import (
        LoweringGroup,
        LoweringPin,
        LoweringLocalBypass,
        LoweringCalculation,
        _artifact,
        _require_ports,
    )

    ports = _require_ports(req, tuple(_PORTS))
    if not ports or req.parameters or (req.exact_part or "").casefold() != "bme280":
        return None
    led = f"__KICRAFT_{req.id.upper()}__LED"
    if len(set(ports.values()) | {led}) != 5 or ports["gnd"] != "GND":
        raise ValueError("BME280 needs distinct rails, data, clock and indicator")
    v, g = ports["vdd"], ports["gnd"]
    contacts = {
        "sensor": (g, v, ports["sda"], ports["scl"], g, v, g, v),
        "core_bypass": (v, g),
        "io_bypass": (v, g),
        "indicator": (g, led),
        "limit": (v, led),
    }
    groups = []
    pins = []
    for role, (prefix, mpn, order, value) in _PARTS.items():
        record = reviewed_part(mpn)
        if not record or record.lcsc != order:
            raise ValueError("invalid sensor order " + mpn)
        groups.append(
            LoweringGroup(
                role=role,
                reference_prefix=prefix,
                mpn=mpn,
                symbol=record.symbol,
                footprint=record.footprint,
                value=value,
                datasheet=record.manufacturer_sources[0],
                sourcing_note="LCSC " + order,
            )
        )
        pins.extend(
            LoweringPin(role=role, pin=str(i), net=n) for i, n in enumerate(contacts[role], 1)
        )
    return _artifact(
        ID,
        req,
        tuple(groups),
        tuple(pins),
        local_bypasses=tuple(
            LoweringLocalBypass(
                owner_role="sensor",
                bypass_role=role,
                power_pins=(power, "1"),
                ground_pins=(ground, "2"),
                max_distance_mm=3,
            )
            for role, power, ground in [("core_bypass", "8", "7"), ("io_bypass", "6", "1")]
        ),
        calculations=(
            LoweringCalculation(
                output="host_pullups",
                equation="tr = 0.8473 Rmax Cbus",
                inputs={"Rmax": 4935, "Cbus_pf": 100},
                chosen_value="419 ns maximum, below 1 us",
                tolerance="4.7 kΩ ±5%; ≤0.77 mA per line even at zero low voltage. Indicator ≤3.44 mA at 990 Ω.",
            ),
        ),
    )


def lowerer():
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(
        ID,
        frozenset({FAMILY}),
        _build,
        required_exact_part="BME280",
        port_keys=tuple(_PORTS),
        required_port_keys=tuple(_PORTS),
        port_directions=tuple(_PORTS.items()),
        supply_port_keys=("vdd",),
        reference_port_keys=("gnd",),
    )


def verify(bom: BOM):
    expected = {k: (v[1], v[2]) for k, v in _PARTS.items()} | {"connector": (_JST, "C160404")}
    roles = {}
    for p in bom.parts:
        role = p.lowering_role
        if role not in expected or p.ref in roles:
            raise ValueError("unexpected sensor component")
        mpn, order = expected.pop(role)
        record = reviewed_part(mpn)
        if (
            not p.assembly
            or p.mpn != mpn
            or p.lcsc not in (None, order)
            or (p.symbol, p.footprint) != (record.symbol, record.footprint)
        ):
            raise ValueError("wrong sensor order or package")
        roles[p.ref] = role
    groups = [
        "connector.1 sensor.1 sensor.5 sensor.7 core_bypass.2 io_bypass.2 indicator.1",
        "connector.2 sensor.2 sensor.6 sensor.8 core_bypass.1 io_bypass.1 limit.1",
        "connector.3 sensor.3",
        "connector.4 sensor.4",
        "limit.2 indicator.2",
    ]
    sheets = {p.ref: p.sheet for p in bom.parts}
    members = {}
    segments = set()
    for net in bom.connections:
        key = net.sheet, net.net_name
        if key in segments or not net.endpoints:
            raise ValueError("repeated or empty sensor net segment")
        segments.add(key)
        for ep in net.endpoints:
            if sheets.get(ep.ref) != net.sheet:
                raise ValueError("wrong-sheet sensor contact")
            members.setdefault(net.net_name, []).append(f"{roles.get(ep.ref)}.{ep.pin}")
    actual = Counter(tuple(sorted(group)) for group in members.values())
    if (
        expected
        or bom.no_connect_pins
        or len({n.net_name for n in bom.connections}) != len(groups)
        or actual != Counter(tuple(sorted(g.split())) for g in groups)
    ):
        raise ValueError("BME280 contact, address, decoupling or LED mismatch")
