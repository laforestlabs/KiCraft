"""Reviewed USB-bus-powered STM32F103 HSE and SWD composition."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.lowering import DEFAULT_MOMENTARY_BUTTON
from kicraft.design.models import BOM, FunctionalSpec, IntentSlot
from kicraft.design.part_identity import canonical_physical_features, class_key, reviewed_part
from kicraft.design.recipes.wave_a_mcus import STM32F103C8T6_MINIMAL
from kicraft.design.recipes.wave_b_power import MCP1700_3V3, USB_C_USB2_DEVICE
from kicraft.design.usb_identity import USB2_DEVICE_PROTOCOL, USB_C_PORT_PROTOCOL

if TYPE_CHECKING:
    from kicraft.design.reviewed_composition import ReviewedDraft

FABRICATION_HOLD = "STM32 USB launch requires a qualified coupled route through the ESD device."
PROFILE_DECISIONS = ("usb-role",)
QUESTION = "Should USB-C be the sole 5 V power source and also carry native full-speed USB data?"
PROFILE = (
    "USB-C supplies 5 V and native full-speed USB data; no USB PD, alternate power or external "
    "loads. SWD header pins 1–6: SWDIO, SWCLK, NRST, BOOT0, GND, VTref (sense only)."
)
_OPERATING_LIMITS = (
    "Use Default USB Power only, with total sustained 3.3 V load ≤75 mA at 15–40 °C. "
    "Do not drive SWD when VTref is unpowered. Hold BOOT while releasing RESET to request "
    "the system memory boot mode. The full-speed attach pull-up is fixed; USB firmware "
    "must derive a 48 MHz USB clock from the 8 MHz HSE. No USB bootloader or compliance "
    "qualification is implied."
)


def prepare(source: IntentSlot) -> ReviewedDraft:
    """Build the explicit profile from reviewed typed facts, never from brief text."""
    from kicraft.design.reviewed_composition import ReviewedDraft, package_pin_quantity

    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed STM32 mechanical or operating constraint")
    physical = {"microcontroller", "usb-c-receptacle", "crystal", "pin-header", "momentary-button"}
    owners = {}
    button_features = reviewed_part(DEFAULT_MOMENTARY_BUTTON).physical_features

    def roles(component):
        features = canonical_physical_features(component)
        if "tactile-switch" in features & button_features:
            return {"momentary-button"}
        return features & physical

    for fact in source.obligations:
        if fact.kind == "physical":
            features = roles(fact.component_class)
            key = next(iter(features)) if len(features) == 1 else None
        elif fact.kind == "quantitative" and fact.quantity.casefold() == "crystal frequency":
            if fact.relation != "equal" or (fact.value, fact.unit.strip()) not in {
                (8, "MHz"), (8000, "kHz"), (8_000_000, "Hz"),
            }:
                raise ValueError(f"{fact.original_obligation_id}: HSE requires 8 MHz")
            key = "frequency"
        elif fact.kind == "quantitative" and package_pin_quantity(fact.quantity, "LQFP", 48):
            if fact.relation != "equal" or fact.value != 48 or fact.unit.casefold() not in {"pin", "pins"}:
                raise ValueError(f"{fact.original_obligation_id}: the reviewed MCU is LQFP-48")
            key = "package-pin-count"
        elif fact.kind == "external_interface":
            if fact.protocol == "swd":
                key = "swd"
            elif fact.protocol in {USB2_DEVICE_PROTOCOL, USB_C_PORT_PROTOCOL}:
                key = "usb-interface"
            else:
                key = None
        elif fact.kind == "quantity":
            features = roles(fact.subject)
            key = None
            if len(features) == 1:
                feature, = features
                if feature == "momentary-button" and fact.minimum != 2:
                    raise ValueError(f"{fact.original_obligation_id}: unsupported button count")
                if feature != "momentary-button" and fact.minimum > 1:
                    raise ValueError(f"{fact.original_obligation_id}: unsupported {feature} count")
                key = f"{feature}-count"
        else:
            key = None
        if key is None or key in owners:
            raise ValueError(
                f"{fact.original_obligation_id}: unsupported or repeated STM32 obligation"
            )
        owners[key] = fact.original_obligation_id
    if missing := (physical | {"frequency", "momentary-button-count"}) - owners.keys():
        raise ValueError(f"missing STM32 obligations: {sorted(missing)}")

    core, usb, ldo = STM32F103C8T6_MINIMAL, USB_C_USB2_DEVICE, MCP1700_3V3
    exact = {DEFAULT_MOMENTARY_BUTTON, ldo.exact_part, "RC0603FR-071K5L"}
    exact.update(group.mpn for recipe in (core, usb, ldo) for group in recipe.parts if group.mpn)
    mcu_names = {"stm32f103", core.exact_part.casefold()}
    allowed = mcu_names | {mpn.casefold() for mpn in exact}
    descriptors = {"usb-c", "usb-c-connector", "usb-c-receptacle"}
    if "swd" in owners:
        descriptors.add("swd-header")
    names = {name.strip().casefold() for name in source.named_parts}
    from .reviewed_rp2040 import _matches_crystal_descriptor
    if any(name.strip().casefold() not in allowed and class_key(name) not in descriptors
           and not _matches_crystal_descriptor(name.strip(), 8) for name in source.named_parts):
        raise ValueError("no reviewed STM32 implementation for the requested exact order")
    if not names & mcu_names:
        raise ValueError("the reviewed STM32 profile requires an STM32F103")

    cpu_ids = [owners[key] for key in (
        "microcontroller", "crystal", "frequency", "pin-header", "microcontroller-count",
        "crystal-count", "pin-header-count", "package-pin-count", "swd",
    ) if key in owners]
    usb_ids = [owners[key] for key in ("usb-c-receptacle", "usb-c-receptacle-count", "usb-interface")
               if key in owners]
    button_ids = [owners[key] for key in ("momentary-button", "momentary-button-count")]
    spec = FunctionalSpec(
        blocks=[
            dict(
                name="CORE",
                category="process",
                purpose="STM32F103, 8 MHz HSE and SWD access",
                obligation_ids=cpu_ids,
            ),
            dict(
                name="USB",
                category="interface",
                purpose="USB-C full-speed data and sole power input",
                obligation_ids=usb_ids,
            ),
            dict(
                name="POWER", category="power", purpose="Regulated 3.3 V for the STM32 and controls"
            ),
            dict(
                name="CONTROLS",
                category="interface",
                purpose="Separate boot and reset pushbuttons",
                obligation_ids=button_ids,
            ),
        ],
        connections=[
            dict(from_block="USB", to_block="POWER", signal_type="power", description="5 V VBUS"),
            dict(from_block="POWER", to_block="CORE", signal_type="power", description="3.3 V"),
            dict(from_block="USB", to_block="CORE", signal_type="bus", description="USB D+/D−"),
            dict(
                from_block="CONTROLS",
                to_block="CORE",
                signal_type="digital",
                description="BOOT0 and NRST",
            ),
        ],
        obligations=source.obligations,
    )
    architecture = ArchitectureIntent(
        mcu_present=True,
        comms_protocols=["USB"],
        sheets=[
            dict(name="CORE", stem="CORE", role="mcu", function="STM32, HSE and SWD"),
            dict(
                name="USB",
                stem="USB",
                role="power",
                function="USB-C power entry and full-speed data",
            ),
            dict(name="LDO", stem="LDO", role="regulator", function="Logic supply"),
            dict(name="BOOT", stem="BOOT", role="boot", function="Boot select"),
            dict(name="RESET", stem="RESET", role="reset", function="Manual reset"),
        ],
        requirements=[
            dict(
                id="core",
                sheet="CORE",
                role="mcu_core",
                family=core.family,
                exact_part=core.exact_part,
                supply="+3V3",
                programming="swd",
                interfaces=["usb_device"],
                functional_blocks=["CORE"],
                obligation_ids=cpu_ids,
            ),
            dict(
                id="usb",
                sheet="USB",
                role="power_input",
                family=usb.family,
                exact_part=usb.exact_part,
                parameters={"series_resistors": True},
                ties={"shield": "GND"},
                functional_blocks=["USB"],
                obligation_ids=usb_ids,
            ),
            dict(
                id="ldo",
                sheet="LDO",
                role="regulator",
                family=ldo.family,
                exact_part=ldo.exact_part,
                supply="VBUS",
                functional_blocks=["POWER"],
            ),
            *(
                dict(
                    id=name,
                    sheet=name.upper(),
                    role="user_io",
                    family="switch-input",
                    exact_part=DEFAULT_MOMENTARY_BUTTON,
                    supply="+3V3",
                    # The MCU already supplies the external bias resistors.
                    parameters={"active_level": level, "pull_policy": "internal", "voltage": 3.3},
                    functional_blocks=["CONTROLS"],
                    obligation_ids=button_ids,
                )
                for name, level in (("boot", "high"), ("reset", "low"))
            ),
        ],
        signals=[
            {"name": name, "from": start, "to": end}
            for name, start, end in (
                ("USB_DP", "usb.usb_dp", "core.usb_dp"),
                ("USB_DM", "usb.usb_dm", "core.usb_dm"),
                ("BOOT0", "boot.signal", "core.boot0"),
                ("NRST", "reset.signal", "core.nrst"),
            )
        ],
        power={
            "rails": {
                "VBUS": {"voltage": 5.0, "from": "usb.vbus"},
                "+3V3": {"voltage": 3.3, "from": "ldo.output"},
            }
        },
        obligations=source.obligations,
        assumptions=[PROFILE, _OPERATING_LIMITS],
    )
    return ReviewedDraft(spec, architecture)


def verify(bom: BOM) -> None:
    """Prove contact topology, separately from footprint and sourcing gates."""
    parts = defaultdict(list)
    for part in bom.parts:
        parts[(part.mpn or "").casefold()].append(part)
    nets = {}
    witnessed = set()
    for connection in bom.connections:
        for endpoint in connection.endpoints:
            key = endpoint.ref, endpoint.pin
            if key in nets:
                raise ValueError("duplicate STM32 contact assignment")
            nets[key] = connection.net_name
    open_pins = {(p.ref, p.pin) for p in bom.no_connect_pins}
    if open_pins & nets.keys():
        raise ValueError("STM32 contact marked both connected and open")

    def one(mpn):
        matches = parts[mpn.casefold()]
        if len(matches) != 1:
            raise ValueError(f"expected one {mpn}")
        return matches[0]

    def contacts(ref, pins):
        return {(ref, pin) for pin in pins.split()}

    def path(label, expected):
        joined = {nets.get(p) for p in expected}
        if len(joined) != 1 or None in joined:
            raise ValueError(f"incorrect {label} contacts")
        witnessed.update(expected)
        return joined.pop()

    def branches(components, pairs, label):
        actual = Counter()
        for part in components:
            pins = contacts(part.ref, "1 2")
            actual[frozenset(nets.get(p) for p in pins)] += 1
            witnessed.update(pins)
        if actual != Counter(map(frozenset, pairs)):
            raise ValueError(f"incorrect {label} branches")

    def by_order(mpn, pairs, label):
        branches(parts[mpn.casefold()], pairs, label)

    cpu = one("STM32F103C8T6")
    esd = one("USBLC6-2SC6")
    if cpu.footprint != "stm32f103c8t6:LQFP-48_L7.0-W7.0-P0.50-LS9.0-BL":
        raise ValueError("STM32 MCU is not the LQFP-48 package")
    if esd.symbol != "st-usblc6-2sc6:USBLC6-2SC6" or esd.lcsc not in (None, "C7519"):
        raise ValueError("incorrect USB ESD device identity")
    mcu, esd = cpu.ref, esd.ref
    jack = one("TYPE-C-31-M-12").ref
    reg = one("MCP1700T-3302E/TT").ref
    swd = one("68000-406HLF").ref
    crystal = one("X32258MSB4SI").ref

    gnd = path(
        "return",
        contacts(jack, "A1B12 B1A12 1 2 3 4")
        | contacts(mcu, "8 23 35 47")
        | contacts(esd, "2")
        | contacts(reg, "1")
        | contacts(swd, "5")
        | contacts(crystal, "2 4"),
    )
    vbus = path("USB VBUS", contacts(jack, "A4B9 B4A9") | contacts(reg, "3") | contacts(esd, "5"))
    vdd = path(
        "regulated 3.3 V and VTref",
        contacts(reg, "2") | contacts(swd, "6") | contacts(mcu, "1 9 24 36 48"),
    )
    swdio = path("SWDIO", contacts(mcu, "34") | contacts(swd, "1"))
    swclk = path("SWCLK", contacts(mcu, "37") | contacts(swd, "2"))
    boot0 = path("BOOT0", contacts(mcu, "44") | contacts(swd, "4"))
    boot1 = path("BOOT1", contacts(mcu, "20"))
    nrst = path("NRST", contacts(mcu, "7") | contacts(swd, "3"))
    hse_in = path("HSE input", contacts(mcu, "5") | contacts(crystal, "1"))
    hse_out = path("HSE output", contacts(mcu, "6") | contacts(crystal, "3"))
    cc1 = path("CC1", contacts(jack, "A5"))
    cc2 = path("CC2", contacts(jack, "B5"))
    conn_dp = path("USB receptacle D+", contacts(jack, "A6 B6") | contacts(esd, "3"))
    conn_dm = path("USB receptacle D−", contacts(jack, "A7 B7") | contacts(esd, "1"))
    esd_dp = path("USB ESD D+", contacts(esd, "4"))
    esd_dm = path("USB ESD D−", contacts(esd, "6"))
    mcu_dp = path("USB MCU D+", contacts(mcu, "33"))
    mcu_dm = path("USB MCU D−", contacts(mcu, "32"))
    nodes = (
        gnd,
        vbus,
        vdd,
        swdio,
        swclk,
        boot0,
        boot1,
        nrst,
        hse_in,
        hse_out,
        cc1,
        cc2,
        conn_dp,
        conn_dm,
        esd_dp,
        esd_dm,
        mcu_dp,
        mcu_dm,
    )
    if len(set(nodes)) != len(nodes):
        raise ValueError("shorted STM32 signal, clock, control or supply")
    if not contacts(jack, "A8 B8") <= open_pins:
        raise ValueError("unused USB-C SBU contacts must be open")

    by_order(
        DEFAULT_MOMENTARY_BUTTON, [(boot0, vdd), (nrst, gnd)], "separate boot and reset switches"
    )
    by_order("RC0603FR-0710KL", [(boot0, gnd), (boot1, gnd), (nrst, vdd)], "boot and reset bias")
    by_order("CL10B104KO8NNNC", [(vdd, gnd)] * 5 + [(nrst, gnd)], "MCU decoupling and reset")
    by_order("C0603C330J5GACTU", [(hse_in, gnd), (hse_out, gnd)], "HSE loading")
    by_order("GRM21BR71A106KE51L", [(vdd, gnd)], "digital bulk bypass")
    by_order("CC0805KKX7R0BB105", [(vdd, gnd)], "analog bulk bypass")
    by_order("CL10A225KO8NNNC", [(vbus, gnd)], "regulator input bypass")
    by_order("GRM31CR71H475KA12L", [(vdd, gnd)], "regulator output bypass")
    by_order("CL10B104KB8NNNC", [(vbus, gnd)], "ESD clamp bypass")
    by_order("RC0603FR-075K1L", [(cc1, gnd), (cc2, gnd)], "independent Type-C Rd")
    by_order("RC0603FR-071K5L", [(mcu_dp, vdd)], "full-speed D+ attach pull-up")
    branches(
        (p for p in bom.parts if p.symbol == "Device:R" and p.value == "22R"),
        [(esd_dp, mcu_dp), (esd_dm, mcu_dm)],
        "USB 22 Ω series",
    )
    if witnessed != nets.keys():
        raise ValueError("unexpected connected contact outside the reviewed STM32 topology")
