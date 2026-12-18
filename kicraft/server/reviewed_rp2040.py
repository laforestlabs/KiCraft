"""USB-powered RP2040 with a new castellated GPIO pinout, not a drop-in module."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import Decimal
from typing import TYPE_CHECKING

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.models import BOM, FunctionalSpec, IntentSlot
from kicraft.design.part_identity import canonical_physical_features, class_key
from kicraft.design.recipes.rp2040_castellated import RP2040_CASTELLATED
from kicraft.design.recipes.wave_b_power import MCP1700_3V3, USB_C_USB2_DEVICE
from kicraft.design.usb_identity import USB2_DEVICE_PROTOCOL, USB_C_PORT_PROTOCOL

if TYPE_CHECKING:
    from kicraft.design.reviewed_composition import ReviewedDraft

FABRICATION_HOLD = "RP2040 placement, USB routing and plated edge banks need physical qualification."
PROFILE_DECISIONS = ("usb-role",)
QUESTION = (
    "Should USB-C supply the board and carry native USB data, and may we choose the "
    "castellated pinout, or is a particular mating footprint required?"
)
PROFILE = (
    "USB-C is the sole 5 V supply and native full-speed programming port. Two 2.54 mm "
    "edge banks expose GPIO0–29 and four grounds; no drop-in footprint, external supply or USB PD."
)
_OPERATING_LIMITS = (
    "Use 3.3 V logic only; do not power the board through its GPIO. The GPIO banks are for "
    "high-impedance loads; keep the entire 3.3 V rail under 75 mA sustained at 15–40 °C. "
    "Honor default USB power and suspend limits in firmware; verify current, flash start-up, "
    "USB inrush, oscillator and impedance on the finished board. Hold BOOTSEL while releasing "
    "RESET to enter the ROM USB loader. No USB compliance or mating board qualification."
)


_CLOCK_SCALE = {"Hz": 1_000_000, "kHz": 1000, "MHz": 1}
_CLOCK_MAGNITUDES = {unit: factor * 12 for unit, factor in _CLOCK_SCALE.items()}


def _matches_crystal_descriptor(name: str, mhz: int = 12) -> bool:
    # Only a generic crystal description at the very same frequency is not an order code.
    # Keep SI prefix case: 12 mHz is not 12 MHz.
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(Hz|kHz|MHz)\s+(?i:crystal)", name)
    return match is not None and Decimal(match[1]) == mhz * _CLOCK_SCALE[match[2]]


def prepare(source: IntentSlot) -> ReviewedDraft:
    from kicraft.design.reviewed_composition import ReviewedDraft, package_pin_quantity

    if source.form_factor is not None or source.assumptions:
        raise ValueError("specific RP2040 mating/operating constraints require a separate review")
    names = {name.strip() for name in source.named_parts}
    if not any(name.casefold() == "rp2040" for name in names):
        raise ValueError("the castellated profile requires an RP2040")
    physical = {"microcontroller", "flash-memory", "usb-c-receptacle", "crystal"}
    owners = {}
    for fact in source.obligations:
        key = None
        if fact.kind == "physical":
            features = canonical_physical_features(fact.component_class) & physical
            if len(features) == 1:
                key = next(iter(features))
        elif fact.kind == "fabrication" and fact.feature == "castellated-edge":
            if fact.minimum is not None:
                raise ValueError(f"{fact.original_obligation_id}: unreviewed castellation count constraint")
            key = "edge"
        elif fact.kind == "external_interface" and fact.protocol in {
            USB2_DEVICE_PROTOCOL, USB_C_PORT_PROTOCOL,
        }:
            key = "usb-interface"
        elif fact.kind == "quantity":
            features = canonical_physical_features(fact.subject) & physical
            if len(features) == 1:
                feature, = features
                if fact.minimum > 1:
                    raise ValueError(f"{fact.original_obligation_id}: unsupported {feature} count")
                key = f"{feature}-count"
        elif fact.kind == "quantitative" and package_pin_quantity(fact.quantity, "QFN", 56):
            # The 56 numbered package leads exclude the exposed center pad;
            # verify() separately proves that pad's grounded connection.
            if fact.relation != "equal" or fact.value != 56 or fact.unit.casefold() not in {"pin", "pins"}:
                raise ValueError(f"{fact.original_obligation_id}: the reviewed MCU is QFN-56")
            key = "package-pin-count"
        elif fact.kind == "quantitative" and fact.quantity.casefold() == "crystal frequency":
            if fact.relation != "equal" or fact.value != _CLOCK_MAGNITUDES.get(fact.unit.strip()):
                raise ValueError(f"{fact.original_obligation_id}: the RP2040 profile requires 12 MHz")
            key = "frequency"
        if key is None or key in owners:
            raise ValueError(f"{fact.original_obligation_id}: unsupported or repeated RP2040 obligation")
        owners[key] = fact.original_obligation_id
    if missing := (physical | {"edge", "frequency"}) - owners.keys():
        raise ValueError(f"missing RP2040 obligations: {sorted(missing)}")

    core, usb, ldo = RP2040_CASTELLATED, USB_C_USB2_DEVICE, MCP1700_3V3
    orders = {p.mpn.casefold() for recipe in (core, usb, ldo) for p in recipe.parts
              if p.mpn and not (recipe is usb and p.role == "usb_series")}
    descriptors = {"usb-c", "usb-c-connector", "usb-c-receptacle",
                   "qspi-flash", "qspi-flash-memory", "qspi-nor-flash"}
    if any(name.casefold() not in orders and class_key(name) not in descriptors
           and not _matches_crystal_descriptor(name) for name in names):
        raise ValueError("no reviewed RP2040 implementation for the requested exact order")

    core_ids = [owners[k] for k in (
        "microcontroller", "flash-memory", "crystal", "frequency", "edge", "package-pin-count",
        "microcontroller-count", "flash-memory-count", "crystal-count",
    ) if k in owners]
    usb_ids = [owners[k] for k in ("usb-c-receptacle", "usb-interface", "usb-c-receptacle-count")
               if k in owners]
    spec = FunctionalSpec(
        blocks=[
            dict(name="CORE", category="process", purpose="RP2040 with QSPI, 12 MHz clock and castellated GPIO", obligation_ids=core_ids),
            dict(name="USB", category="interface", purpose="USB-C full-speed data and sole power input", obligation_ids=usb_ids),
            dict(name="POWER", category="power", purpose="Regulated 3.3 V for the RP2040 and QSPI flash"),
        ],
        connections=[
            dict(from_block="USB", to_block="POWER", signal_type="power", description="5 V VBUS"),
            dict(from_block="POWER", to_block="CORE", signal_type="power", description="3.3 V"),
            dict(from_block="USB", to_block="CORE", signal_type="bus", description="USB D+/D−"),
        ],
        obligations=source.obligations,
    )
    architecture = ArchitectureIntent(
        mcu_present=True,
        comms_protocols=["USB"],
        sheets=[
            dict(name="CORE", stem="CORE", role="mcu", function="RP2040, 12 MHz, boot flash and castellated GPIO"),
            dict(name="USB", stem="USB", role="power", function="USB-C port and ESD protection"),
            dict(name="SUPPLY", stem="SUPPLY", role="regulator", function="3.3 V regulation"),
        ],
        requirements=[
            dict(
                id="core", sheet="CORE", role="mcu_core", family=core.family, exact_part="RP2040",
                supply="+3V3", programming="native_usb", interfaces=["usb_device"],
                functional_blocks=["CORE"], obligation_ids=core_ids,
            ),
            dict(
                id="usb", sheet="USB", role="power_input", family=usb.family, exact_part=usb.exact_part,
                parameters={"series_resistors": False}, ties={"shield": "GND"},
                functional_blocks=["USB"], obligation_ids=usb_ids,
            ),
            dict(
                id="ldo", sheet="SUPPLY", role="regulator", family=ldo.family, exact_part=ldo.exact_part,
                supply="VBUS", functional_blocks=["POWER"],
            ),
        ],
        signals=[
            {"name": f"USB_{pol.upper()}", "from": f"usb.usb_{pol}", "to": f"core.usb_{pol}"}
            for pol in ("dp", "dm")
        ],
        power={"rails": {
            "VBUS": {"voltage": 5.0, "from": "usb.vbus"},
            "+3V3": {"voltage": 3.3, "from": "ldo.output"},
        }},
        obligations=source.obligations,
        assumptions=[PROFILE, _OPERATING_LIMITS],
    )
    return ReviewedDraft(spec, architecture)


def verify(bom: BOM) -> None:
    """Check physical contacts independently of the recipe's logical net labels."""
    orders = defaultdict(list)
    parts = {part.ref: part for part in bom.parts}
    for part in bom.parts:
        orders[(part.mpn or "").casefold()].append(part)
    nets = {}
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            key = (endpoint.ref, endpoint.pin)
            if key in nets:
                raise ValueError("duplicate RP2040 contact assignment")
            nets[key] = connection.net_name
    witnessed = set()

    def contact(ref, numbers):
        return {(ref, pin) for pin in numbers.split()}

    def one(mpn):
        matches = orders[mpn.casefold()]
        if len(matches) != 1:
            raise ValueError(f"expected one {mpn}")
        return matches[0].ref

    def path(label, *groups):
        endpoints = set().union(*(contact(ref, pins) for ref, pins in groups))
        found = {nets.get(key) for key in endpoints}
        if len(found) != 1 or None in found:
            raise ValueError(f"incorrect RP2040 {label} contacts")
        witnessed.update(endpoints)
        return found.pop()

    def branches(mpn, pairs):
        actual = Counter()
        for part in orders[mpn.casefold()]:
            p1, p2 = (part.ref, "1"), (part.ref, "2")
            actual[frozenset((nets.get(p1), nets.get(p2)))] += 1
            witnessed.update((p1, p2))
        if actual != Counter(map(frozenset, pairs)):
            raise ValueError(f"incorrect RP2040 {mpn} branches")

    mcu = one("RP2040")
    flash = one("W25Q32JVSSIQ")
    xtal = one("ABM8-272-T3")
    jack = one("TYPE-C-31-M-12")
    esd = one("USBLC6-2SC6")
    ldo = one("MCP1700T-3302E/TT")
    if parts[mcu].footprint != "Package_DFN_QFN:QFN-56-1EP_7x7mm_P0.4mm_EP3.2x3.2mm":
        raise ValueError("RP2040 requires its QFN-56 and grounded exposed pad")
    if parts[flash].footprint != "Package_SO:SOIC-8_5.3x5.3mm_P1.27mm":
        raise ValueError("W25Q32JVSSIQ requires the SS 208-mil SOIC-8")
    sides = {row.side: row for row in bom.edge_interfaces}
    if len(bom.edge_interfaces) != 2 or set(sides) != {"left", "right"} or any(
        row.pitch_mm != 2.54 or len(row.refs) != 17 for row in sides.values()
    ):
        raise ValueError("expected two 17-contact castellation banks on opposite edges at 2.54 mm")
    left, right = sides["left"].refs, sides["right"].refs
    pads = left + right
    if len(orders[""]) != len(set(pads)) or any(
        parts[ref].assembly or parts[ref].mpn or parts[ref].lcsc or
        (parts[ref].symbol, parts[ref].footprint) != (
            "castellated-pad-2p54:Conn_01x01", "castellated-pad-2p54:Castellated_Pad_2.54mm",
        ) for ref in pads
    ):
        raise ValueError("castellated GPIO must use distinct fabricated plated contacts")
    gnd = path("return", (mcu, "19 57"), (flash, "4"), (xtal, "2 4"), (ldo, "1"),
               (jack, "A1B12 B1A12 1 2 3 4"), (esd, "2"),
               *((ref, "1") for ref in left[:2] + right[-2:]))
    vbus = path("VBUS", (jack, "A4B9 B4A9"), (ldo, "3"), (esd, "5"))
    vdd = path("3.3 V", (ldo, "2"), (mcu, "1 10 22 33 42 43 44 48 49"), (flash, "8"))
    dvdd = path("1.1 V", (mcu, "23 45 50"))
    qspi = [path("QSPI", (mcu, cp), (flash, fp)) for cp, fp in (
        ("56", "1"), ("55", "2"), ("54", "3"), ("53", "5"), ("52", "6"), ("51", "7"),
    )]
    xin = path("XIN", (mcu, "20"), (xtal, "1"))
    xout_raw = path("XOUT driver", (mcu, "21"))
    xout = path("XOUT load", (xtal, "3"))
    run = path("RUN", (mcu, "26"))
    buttons = orders["kmr232ngulclfs"]
    if len(buttons) != 2:
        raise ValueError("expected separate BOOTSEL and RESET contacts")
    boot = [nets.get((p.ref, "1")) for p in buttons if nets.get((p.ref, "1")) != run]
    if len(boot) != 1 or boot[0] is None or any(nets.get((p.ref, "2")) != gnd for p in buttons):
        raise ValueError("BOOTSEL and RESET must have independent signals and grounded returns")
    boot = boot[0]
    for button in buttons:
        witnessed.update(contact(button.ref, "1 2"))
    cc1 = path("CC1", (jack, "A5"))
    cc2 = path("CC2", (jack, "B5"))
    dm_conn = path("reversible D−", (jack, "A7 B7"), (esd, "1"))
    dp_conn = path("reversible D+", (jack, "A6 B6"), (esd, "3"))
    dm_esd = path("protected D−", (esd, "6"))
    dp_esd = path("protected D+", (esd, "4"))
    dm_phy = path("PHY D−", (mcu, "46"))
    dp_phy = path("PHY D+", (mcu, "47"))
    gpio = [path(f"GPIO{index}", (mcu, str(pin)), (ref, "1")) for index, (pin, ref) in enumerate(zip(
        (*range(2, 10), *range(11, 19), *range(27, 33), *range(34, 42)), left[2:] + right[:15], strict=True,
    ))]
    nodes = (gnd, vbus, vdd, dvdd, *qspi, xin, xout_raw, xout, run, boot, cc1, cc2,
             dm_conn, dp_conn, dm_esd, dp_esd, dm_phy, dp_phy, *gpio)
    if len(set(nodes)) != len(nodes):
        raise ValueError("shorted RP2040 supply, control or signal")
    opens = [(p.ref, p.pin) for p in bom.no_connect_pins]
    if len(opens) != 4 or set(opens) != contact(mcu, "24 25") | contact(jack, "A8 B8") or set(opens) & nets.keys():
        raise ValueError("incorrect RP2040 SWD or USB-C SBU no-connects")
    branches("RC0402FR-071KL", [(qspi[0], boot), (xout_raw, xout)])
    branches("RC0402FR-0710KL", [(vdd, qspi[0]), (vdd, run)])
    branches("GRM155R71C104KA88D", [(vdd, gnd)] * 9 + [(dvdd, gnd)] * 2)
    branches("CC0805KKX7R0BB105", [(vdd, gnd), (dvdd, gnd)])
    branches("GRM21BR71C106KE51L", [(vdd, gnd)])
    branches("GRM1555C1H150FA01D", [(xin, gnd), (xout, gnd)])
    branches("CL10A225KO8NNNC", [(vbus, gnd)])
    branches("GRM31CR71H475KA12L", [(vdd, gnd)])
    branches("CL10B104KB8NNNC", [(vbus, gnd)])
    branches("RC0603FR-075K1L", [(cc1, gnd), (cc2, gnd)])
    branches("RT0402FRE0727RL", [(dm_phy, dm_esd), (dp_phy, dp_esd)])
    if witnessed != nets.keys() or {ref for ref, _pin in witnessed} != parts.keys():
        raise ValueError("unexpected part or wired contact outside the reviewed RP2040 topology")
