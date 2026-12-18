"""Electrical composition for the explicitly reviewed PCA9685 servo profile."""

from __future__ import annotations

from collections import defaultdict

from kicraft.design.architecture_intent import ArchitectureIntent, IntentRequirement
from kicraft.design.models import Architecture, BOM, CircuitRequirement, FunctionalSpec, IntentSlot, QuantityObligation
from kicraft.design.part_identity import (
    canonical_physical_features,
    class_key,
    quantity_subject_binds,
    reviewed_part,
)

from .reviewed_composition import ReviewedDraft, verify_crossings


# Pending decisions answered only by explicit acceptance of this entire profile.
PROFILE_DECISIONS = frozenset(["servo-supply-voltage"])
QUESTION = (
    "Which servo supply, current limits, servo pinout and powered I²C host should this board use?"
)
# At maximum 3.465 V and resistor tolerance extremes, a 0.4 V low draws at
# most 1.47 mA, and a 200 pF bus rises in at most 392 ns (0.8473 * R * C).
FABRICATION_HOLD = "Servo header edge access has not been verified on the assembled board."
PROFILE = (
    "External protected 5 V servo supply, 8 A maximum combined and 0.5 A maximum per servo, "
    "including simultaneous start and stall; locally bulk-decoupled supply and rated harness. "
    "Sixteen 2.54 mm male headers: GND, 5 V, 3.3 V-compatible PWM. "
    "Separately powered 3.3 V ±5% I²C host with a common return: GND, 3.3 V logic input, SDA, SCL; "
    "host supplies PCA9685 logic power and the only pull-up pair (2.2 kΩ ±5% to the same 3.3 V rail, "
    "≤100 kHz, ≤200 pF total bus capacitance). Reserve 0x40 and power-on All Call 0x70. "
    "Keep the logic rail powered whenever SDA or SCL is driven. "
    "PCB copper, return-current routing, thermal limits and board-edge placement require separate verification."
)

_DRIVER = "PCA9685PW,118"
_DECOUPLING = "CL10B104KO8NNNC"
_TERMINAL = "WJ126V-5.0-02P-14-00A"
_HOST_HEADER = "B-2100S04P-A110"
_SERVO_HEADER = "B-2100S03P-A110"
_CHANNELS = 16
_SERVO_RAIL = "+5V_SERVO"
_LOGIC_RAIL = "+3V3"
_RECIPE = "pca9685-servo-bank@2"
PWM_PROTOCOLS = frozenset({"servo-pwm", "hobby-servo-pwm", "servo-control", "servo-control-and-power", "servo-control-pwm"})


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Compile the typed obligations after the caller obtains explicit profile approval."""

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint for the servo bank")
    driver_names = {"pca9685", _DRIVER.casefold()}
    exact = driver_names | {mpn.casefold() for mpn in (_DECOUPLING, _TERMINAL, _HOST_HEADER, _SERVO_HEADER)}
    names = {part.strip().casefold() for part in source.named_parts}
    if any(part not in exact and class_key(part) not in {"3-pin-servo-header", "power-screw-terminal"}
           for part in names):
        raise ValueError("no reviewed servo implementation for the exact named part")

    owners = {}
    driver_class = None
    driver_count: QuantityObligation | None = None
    counts = {
        "pwm-driver": (1, "driver-count"),
        "pin-header": (_CHANNELS, "header-count"),
        "screw-terminal": (1, "terminal-count"),
    }
    for row in source.obligations:
        key = None
        match row.kind:
            case "physical":
                features = canonical_physical_features(row.component_class) & counts.keys()
                if len(features) == 1:
                    key, = features
                    if key == "pwm-driver":
                        driver_class = row.component_class
            case "quantity":
                features = canonical_physical_features(row.subject) & counts.keys()
                if len(features) == 1:
                    role, = features
                    expected, claim = counts[role]
                    if row.minimum == expected:
                        key = claim
                        if role == "pwm-driver":
                            driver_count = row
            case "external_interface" if row.protocol in PWM_PROTOCOLS:
                key = "pwm-interface"
            case "conversion" if (
                names & driver_names
                and class_key(row.input_kind.replace("²", "2")) in {"i2c", "i2c-control", "i2c-command", "control-data"}
                and class_key(row.output_kind) in {"servo-pwm", "servo-pwm-signal", "servo-pwm-pulse", "servo-control-pwm"}
                and class_key(row.behavior) in {
                    "pca9685-based-generation-of-servo-control-pwm", "generate-servo-pwm",
                    "generate-servo-pwm-signal", "convert-i2c-command-to-servo-pwm",
                    f"generate-{_CHANNELS}-channel-pwm-control-signal-for-servo",
                    "generate-pwm-control-signal-for-servo",
                    "pca9685-generate-servo-control-pwm",
                    "pca9685-generate-servo-control-pwm-output",
                    f"generate-servo-control-pwm-across-{_CHANNELS}-channel-using-the-pca9685",
                }
            ):
                key = "pwm-conversion"
            case "quantitative" if row.relation == "equal":
                quantity, unit = class_key(row.quantity), class_key(row.unit)
                if (quantity in {"pin-per-servo-header", "contact-per-servo-header",
                                 "servo-header-pin-per-header", "servo-header-pin", "header-pin", "header-contact"}
                        and unit in {"pin", "contact", "pin-header", "contact-header"} and row.value == 3
                        and (unit in {"pin", "contact"} or "/" in row.unit)):
                    key = "contact-count"
                elif (quantity in {"driver-channel", "servo-channel", "servo-control-channel", "pwm-channel",
                                   "servo-driver-channel", "pwm-driver-channel"}
                      and unit == "channel" and row.value == _CHANNELS):
                    key = "channel-count"
        if key is None:
            raise ValueError(f"{row.original_obligation_id}: unreviewed servo obligation or count")
        if key in owners:
            raise ValueError(f"{row.original_obligation_id}: ambiguous or repeated servo obligation")
        owners[key] = row.original_obligation_id
    required = {"pin-header", "screw-terminal", "header-count", "contact-count"}
    if not names & driver_names:
        required.add("pwm-driver")
    if missing := required - owners.keys():
        raise ValueError(f"missing servo obligations: {sorted(missing)}")
    if driver_count is not None and (
        driver_class is None or not quantity_subject_binds(driver_count.subject, driver_class)
    ):
        raise ValueError(f"{driver_count.original_obligation_id}: expected a matching physical PWM driver obligation")

    block_ids = {
        "PWM": [owners[key] for key in ("pwm-driver", "driver-count", "channel-count", "pwm-interface",
                                        "pwm-conversion") if key in owners],
        "SERVO POWER": [owners[key] for key in ("screw-terminal", "terminal-count") if key in owners],
        "HOST": [],
        "OUTPUTS": [owners[key] for key in ("pin-header", "header-count", "contact-count")],
    }
    specs = (
        ("PWM", "drive", "PCA9685 PWM control and local logic decoupling"),
        ("SERVO POWER", "power", "External protected 5 V supply and common return"),
        ("HOST", "interface", "External I2C control, 3.3 V logic supply and return"),
        ("OUTPUTS", "interface", "Servo header contacts; arrange along a board edge"),
    )
    buses = (
        ("HOST", "PWM", "bus", "Host SDA and SCL"),
        ("HOST", "PWM", "power", "Separate 3.3 V logic power"),
        ("PWM", "OUTPUTS", "digital", "Sixteen independent 3.3 V PWM signals"),
        ("SERVO POWER", "OUTPUTS", "power", "5 V servo supply and return; no load through PCA9685"),
    )
    spec = FunctionalSpec(
        blocks=[
            dict(
                name=name,
                category=category,
                purpose=purpose,
                obligation_ids=block_ids[name],
                count=_CHANNELS if name == "OUTPUTS" else 1,
            )
            for name, category, purpose in specs
        ],
        connections=[
            dict(from_block=start, to_block=end, signal_type=kind, description=description)
            for start, end, kind, description in buses
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    sheets = [
        dict(name=name, stem=name.replace(" ", "_"), role=role, function=purpose)
        for (name, _, purpose), role in zip(
            specs[:3], ("main", "servo_power", "host"), strict=True
        )
    ]
    sheets.extend(
        dict(name=f"OUTPUT {i}", stem=f"OUTPUT_{i}", role=f"output_{i}", function=f"Servo {i}")
        for i in range(_CHANNELS)
    )
    requirements = [
        dict(
            id="pca",
            family="pca9685-servo-bank",
            exact_part=_DRIVER,
            sheet="PWM",
            role="driver",
            supply=_LOGIC_RAIL,
            ties={"gnd": "GND"},
            functional_blocks=["PWM"],
            obligation_ids=block_ids["PWM"],
        ),
        dict(
            id="servo_power",
            family="screw-terminal",
            exact_part=_TERMINAL,
            sheet="SERVO POWER",
            role="power_input",
            ties={"negative": "GND"},
            functional_blocks=["SERVO POWER"],
            obligation_ids=block_ids["SERVO POWER"],
        ),
        dict(
            id="host",
            family="pin-header",
            exact_part=_HOST_HEADER,
            sheet="HOST",
            role="power_input",
            ties={"pin1": "GND"},
            functional_blocks=["HOST"],
        ),
        *(
            dict(
                id=f"servo{index}",
                family="pin-header",
                exact_part=_SERVO_HEADER,
                sheet=f"OUTPUT {index}",
                role="connector",
                ties={"pin1": "GND", "pin2": _SERVO_RAIL},
                functional_blocks=["OUTPUTS"],
                obligation_ids=block_ids["OUTPUTS"],
            )
            for index in range(_CHANNELS)
        ),
    ]
    return ReviewedDraft(
        spec,
        ArchitectureIntent(
            sheets=sheets,
            requirements=requirements,
            signals=[
                {"name": "SDA", "from": "host.pin3", "to": "pca.sda"},
                {"name": "SCL", "from": "host.pin4", "to": "pca.scl"},
                {
                    "name": "PWM_{n}",
                    "from": "pca.io{n}",
                    "to": "servo{n}.pin3",
                    "start": 0,
                    "end": _CHANNELS - 1,
                },
            ],
            comms_protocols=["i2c"],
            power={
                "rails": {
                    _SERVO_RAIL: {"voltage": 5.0, "from": "servo_power.positive"},
                    _LOGIC_RAIL: {"voltage": 3.3, "from": "host.pin2"},
                }
            },
            obligations=source.obligations,
            assumptions=[PROFILE],
        ),
    )


def claims_pwm_output(intent: ArchitectureIntent, driver: IntentRequirement) -> bool:
    """A driver may claim the bank only when it declares each numbered egress."""
    if (driver.id, driver.family, driver.exact_part) != ("pca", "pca9685-servo-bank", _DRIVER):
        return False
    headers = {
        row.id for row in intent.requirements
        if row.family == "pin-header" and row.role == "connector" and row.exact_part == _SERVO_HEADER
    }
    expected = {
        (f"{driver.id}.io{i}", f"servo{i}.pin3")
        for i in range(_CHANNELS) if f"servo{i}" in headers
    }
    if len(expected) != _CHANNELS:
        return False
    actual = {
        (signal.from_ref, peer)
        for item in intent.signals for signal in item.expanded()
        if signal.from_ref.startswith(f"{driver.id}.io")
        for peer in signal.peers()
    }
    return actual == expected


def verifies_pwm_output(architecture: Architecture, driver: CircuitRequirement, bom: BOM) -> bool:
    """Prove all sixteen powered PWM connectors on their committed owner and pins."""
    if (driver.id, driver.family, driver.exact_part) != ("pca", "pca9685-servo-bank", _DRIVER):
        return False
    manifests = [m for m in bom.recipe_ownership
                 if m.recipe == _RECIPE and m.requirement_ids == [driver.id]]
    if len(manifests) != 1:
        return False
    (manifest,) = manifests
    if any(driver.ports.get(port) != manifest.port_bindings.get(port)
           or not driver.ports.get(port)
           for port in ("vdd", "gnd", "sda", "scl", *(f"io{i}" for i in range(_CHANNELS)))):
        return False
    power = next((row for row in architecture.requirements if row.id == "servo_power"), None)
    if (
        power is None or architecture.rail_voltages.get(power.ports.get("positive")) != 5.0
        or architecture.rail_voltages.get(driver.ports["vdd"]) != 3.3
    ):
        return False

    connector_ids = {"host", power.id, *(f"servo{i}" for i in range(_CHANNELS))}
    refs = set(manifest.refs) | {
        p.ref for p in bom.parts if p.lowering_requirement_id in connector_ids
    }
    lowerer_pins = [p for p in bom.lowerer_ownership if p.ref in refs]
    protected_nets = {p.net for p in (*manifest.pins, *lowerer_pins)} - {driver.ports["gnd"]}
    connections = []
    for net in bom.connections:
        # Unrelated circuits may share the common return, not the protected signal or supply.
        endpoints = [p for p in net.endpoints if p.ref in refs]
        if net.net_name in protected_nets and len(endpoints) != len(net.endpoints):
            return False
        if endpoints:
            connections.append(net.model_copy(update={"endpoints": endpoints}))
    region = bom.model_copy(update={
        "parts": [p for p in bom.parts if p.ref in refs],
        "connections": connections,
        "no_connect_pins": [p for p in bom.no_connect_pins if p.ref in refs],
        "recipe_ownership": manifests,
        "lowerer_ownership": lowerer_pins,
    })
    try:
        verify_crossings(architecture, region)
        verify(region)
    except ValueError:
        return False
    return True


def output_edges(bom: BOM) -> dict[str, str]:
    """Keep both eight-channel banks accessible from the perimeter."""
    if not any(part.recipe_id == _RECIPE for part in bom.parts):
        return {}
    headers = {p.lowering_requirement_id: p.ref for p in bom.parts
               if (p.mpn or "").casefold() == _SERVO_HEADER.casefold()}
    if set(headers) != {f"servo{i}" for i in range(_CHANNELS)}:
        return {}
    verify(bom)
    return {headers[f"servo{i}"]: "left" if i < _CHANNELS // 2 else "right"
            for i in range(_CHANNELS)}


def verify(bom: BOM) -> None:
    """Require the reviewed physical contacts and their paths, independently of net labels."""
    expected_orders = {
        "pca": _DRIVER,
        "decoupling": _DECOUPLING,
        "host": _HOST_HEADER,
        "servo_power": _TERMINAL,
        **{f"servo{index}": _SERVO_HEADER for index in range(_CHANNELS)},
    }
    records = {mpn: reviewed_part(mpn) for mpn in set(expected_orders.values())}
    terminal = records[_TERMINAL]
    header = records[_SERVO_HEADER]
    if not (
        terminal
        and terminal.operating_limits.get("voltage_v", 0) >= 5
        and terminal.operating_limits.get("current_a", 0) >= 8
        and header
        and header.operating_limits.get("current_a", 0) >= 0.5
    ):
        raise ValueError("reviewed servo connector ratings do not support the 5 V / 8 A profile")
    part_by_owner = {}
    for part in bom.parts:
        owner = part.lowering_requirement_id
        if part.recipe_id == _RECIPE:
            owner = "pca" if part.recipe_role == "device" else part.recipe_role
        if owner in part_by_owner or owner not in expected_orders:
            raise ValueError(f"unexpected or repeated servo component owner: {owner!r}")
        mpn = expected_orders[owner]
        record = records[mpn]
        if (
            not part.assembly
            or not record
            or (part.mpn or "").casefold() != mpn.casefold()
            or (part.symbol, part.footprint) != (record.symbol, record.footprint)
            or (part.lcsc is not None and part.lcsc != record.lcsc)
        ):
            raise ValueError(f"incorrect servo component identity for {owner}: expected {mpn}")
        part_by_owner[owner] = part
    if part_by_owner.keys() != expected_orders.keys() or bom.no_connect_pins:
        raise ValueError("missing servo components or unreviewed no-connects")

    sheets = {part.ref: part.sheet for part in part_by_owner.values()}
    nets = {}
    members = defaultdict(set)
    for net in bom.connections:
        for endpoint in net.endpoints:
            pad = (endpoint.ref, endpoint.pin)
            if sheets.get(endpoint.ref) != net.sheet or pad in nets:
                raise ValueError(f"unknown, repeated or wrong-sheet servo contact: {pad}")
            nets[pad] = net.net_name
            members[net.net_name].add(pad)

    def connected(description, *contacts):
        pads = {(part_by_owner[owner].ref, pin) for owner, pin in contacts}
        net = nets.get(next(iter(pads)))
        if net is None or members[net] != pads:
            raise ValueError(f"incorrect {description} contact path")

    connected("host 3.3 V logic power", ("host", "2"), ("pca", "28"), ("decoupling", "1"))
    connected("host I2C SDA", ("host", "3"), ("pca", "27"))
    connected("host I2C SCL", ("host", "4"), ("pca", "26"))
    connected(
        "5 V servo power",
        ("servo_power", "1"),
        *((f"servo{index}", "2") for index in range(_CHANNELS)),
    )
    connected(
        "common return and PCA9685 address/enable/clock straps",
        ("host", "1"),
        ("servo_power", "2"),
        ("decoupling", "2"),
        *(("pca", pin) for pin in ("1", "2", "3", "4", "5", "14", "23", "24", "25")),
        *((f"servo{index}", "1") for index in range(_CHANNELS)),
    )
    # PCA9685 package: LED0–7 at pads 6–13, LED8–15 at 15–22.
    for index, pin in enumerate((*range(6, 14), *range(15, 23))):
        connected(f"PWM {index}", ("pca", str(pin)), (f"servo{index}", "3"))
    if len(nets) != 28 + 2 + 4 + 2 + 3 * _CHANNELS:
        raise ValueError("unexpected additional servo contact")

    recipe_pins = [
        pin
        for manifest in bom.recipe_ownership
        if manifest.recipe == _RECIPE and manifest.requirement_ids == ["pca"]
        for pin in manifest.pins
    ]
    pins = [*recipe_pins, *bom.lowerer_ownership]
    if len(pins) != len(nets) or {(p.ref, p.pin): p.net for p in pins} != nets:
        raise ValueError("canonical servo contact ownership differs from the connected graph")
