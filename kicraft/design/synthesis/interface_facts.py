"""Provider-independent interface facts tied to deterministic ownership and wiring.

Only facts proved by the selected recipes/lowerers and the committed endpoints
are returned. Unrelated design prose is not a source of ratings.
"""
from __future__ import annotations

import math
import re

from kicraft.design.lowering import requires_power_output_header, verified_lowering
from kicraft.design.models import BenchPowerContract, I2CBusContract
from kicraft.design.part_identity import reviewed_part
from kicraft.design.qwiic import LOW_V, MIN_SINK_A, STANDARD_RISE_S
from kicraft.design.recipe_versions import RP2040_CASTELLATED_RECIPE, RP2040_RECIPE_IDS
from kicraft.design.recipes.esp32_environment import ESP32_S3_ENV_UART
from kicraft.design.recipes.registry import complete_unused_published_ports, expand_recipe, get_recipe
from kicraft.design.recipes.usb_c_constant_current import CURRENT_GRANTED_USB_C, EXTERNAL_LED_CURRENT
from kicraft.design.recipes.wave_a_mcus import STM32G030F6P6_MINIMAL, STM32G030K6T6_MINIMAL
from kicraft.design.recipes.wave_b_power import TPS54331_3V3_SHUNT_CONTROLS
from kicraft.design.recipes.wave_c_interfaces import CH340C_USB_UART
from kicraft.design.usb_identity import DATA_PORTS, DEVICE_RECIPE, native_usb_pins

from .bench_power import BenchPowerEvidence, reviewed_bench_power


_STM32G030_SWD_RECIPES = frozenset({STM32G030F6P6_MINIMAL.recipe, STM32G030K6T6_MINIMAL.recipe})


def _qwiic_operating_notes(contract: I2CBusContract, *, interface: str = "Qwiic") -> list[str]:
    if contract.external_target_requirement:
        from kicraft.design.reviewed_environment import PROFILE

        return [PROFILE]
    # Report a conservative load: rounding to nearest could exceed the
    # reduced limit calculated for weaker, already-owned pull-ups.
    capacitance = math.floor(contract.capacitance_pf)
    required_min = (contract.rail_max_v - LOW_V) / MIN_SINK_A
    domain = f"{contract.supply_net} with shared {contract.reference_net} return"
    notes = [
        f"Controller {contract.controller_requirement}: 3.3 V I2C Standard-mode up to "
        f"{contract.speed_hz / 1000:g} kHz and {capacitance} pF total per line "
        "(board, cables and attached devices combined).",
        f"Use open-drain devices that sink at least 3 mA at 0.4 V; "
        f"pull-up sizing assumes at most {contract.rail_max_v:g} V on {contract.supply_net}.",
    ]
    if contract.pullup_policy == "external":
        required_max = STANDARD_RISE_S / (0.8473 * contract.capacitance_pf * 1e-12)
        notes.append(
            "External bias required on the assembled bus: pull up both SDA and SCL "
            f"to {domain}. Keep total equivalent resistance per line between "
            f"{math.ceil(required_min)} and {math.floor(required_max)} ohms."
        )
    else:
        actual_min, actual_max = contract.resistance_min_ohm, contract.resistance_max_ohm
        assert actual_min is not None and actual_max is not None
        notes.append(
            f"On-board pull-ups on both lines to {domain}, owned by "
            f"{', '.join(contract.bias_owners)}: {math.floor(actual_min)} to "
            f"{math.ceil(actual_max)} ohms equivalent per line."
        )
        if actual_min > required_min:
            parallel_min = math.ceil(1 / (1 / required_min - 1 / actual_min))
            notes.append(
                f"If peripherals add parallel pull-ups, tie them to {domain} only; "
                f"their combined equivalent resistance must be at least {parallel_min} ohms "
                "per line at worst case."
            )
        else:
            notes.append("Do not add parallel pull-ups; on-board bias uses the sink current budget.")
    notes.extend([
        "Resistance bounds include initial tolerance and a 0.5 percentage-point temperature allowance.",
        f"No dedicated {interface} ESD protection; connect with power off under controlled handling.",
    ])
    return notes


def _bench_power_operating_notes(
    contract: BenchPowerContract, proof: BenchPowerEvidence,
) -> list[str]:
    vin = f"{proof.terminal_ref}.1 and {proof.converter_ref}.1"
    ambient = f"{contract.ambient_min_c:g}–{contract.ambient_max_c:g} °C"
    ports = " and ".join(proof.accessory_refs)
    current_ma = round(1000 * (contract.mcu_reserve_a + contract.overhead_reserve_a
                               + contract.accessory_total_a))
    overhead_ma = math.ceil(proof.overhead_a * 100_000) / 100
    return [
        f"Correct-polarity regulated {contract.nominal_v:g} V DC: "
        f"{contract.steady_min_v:g}–{contract.steady_max_v:g} V steady and no excursion "
        f"above {contract.peak_v:g} V at {vin}, including turn-on.",
        f"Set a {contract.source_current_limit_a:g} A current limit at the 24 V source. "
        f"Use short 18–22 AWG copper supply/return leads rated for that limit; "
        f"the source and loads share {contract.reference_net}.",
        "Connect and disconnect de-energized. No reverse wiring, live mating, long inductive leads, "
        "peripheral reverse feed or field surge use. There is no dedicated VIN reverse/surge protection.",
        f"{proof.converter_ref} is the 11.6 × 7.5 × 10.2 mm through-hole SIP-3; allow that height "
        "and a through-hole assembly step. USB VBUS is separate from VIN and 3V3.",
        f"{proof.input_cap_ref} is 10 µF/50 V and {proof.output_cap_ref} is 22 µF/16 V, both X7R. "
        "The 33 µF input electrolytic required from 30 V is not fitted. "
        "Rated voltage is not effective capacitance under DC bias; verify startup.",
        f"3V3 design allocation: {contract.mcu_reserve_a * 1000:g} mA reserved for {proof.mcu_ref}, "
        f"{contract.overhead_reserve_a * 1000:g} mA for LED and bias (calculated ≤{overhead_ma:g} mA), "
        f"{contract.accessory_total_a * 1000:g} mA combined for {ports} "
        f"and ≤{contract.accessory_max_each_a * 1000:g} mA at either port, including GPIO-source load. "
        "GPIO pins are logic, not power outputs.",
        f"{current_ma:g} mA simultaneous; {contract.rail_limit_a * 1000 - current_ma:g} mA "
        f"headroom to the module's {contract.rail_limit_a:.2f} A rating for load excursions/inrush. "
        f"Added peripheral capacitance ≤{contract.added_capacitance_uf:g} µF combined, "
        "connected with power off. The vendor's 2200 µF startup ceiling is not an inrush rating.",
        "Copper targets (not proved by the pin graph): local feed and return pairs on F.Cu, "
        "pad centers ≤4.5 mm, traces ≤6 mm and ≥0.50 mm, no vias on the local links; "
        "SIP.2 bonded to inner ground. Verify the ≥0.50 mm shared 3V3 trunk and downstream paths and returns.",
        f"Engineering review only at {ambient} local ambient with natural convection. "
        "The module's 1 A rating is not guaranteed board capability. No assembly or fabrication authorization.",
        "Unresolved hardware performance: the module datasheet allows ±3% DC accuracy, "
        "120 mVpp ripple and 230 mV load-step deviation. Static margin does not prove radio-burst operation.",
        "Bench acceptance not performed: start and stop at 22.8, 24 and 25.2 V at minimum and "
        "maximum allocated load; repeat with representative radio/load steps and maximum permitted "
        "added capacitance, and run full load at 40 °C.",
        f"Scope terminal and converter VIN; probe VDD relative to local ground at {proof.mcu_ref} "
        f"and both accessory contacts ({contract.output_min_v:g}–{contract.output_max_v:g} V "
        "operating target). Verify CHIP_PU stays low ≥50 µs after stable power and no reset or hiccup.",
    ]


def reviewed_interface_facts(state, project_root=None) -> list[dict]:
    bom = getattr(state, "bom", None)
    arch = getattr(state, "architecture", None)
    if not bom or not arch:
        return []
    bench_contract = arch.bench_power_contract
    bench = reviewed_bench_power(arch, bom) if bench_contract else None
    qwiic_by_connector = {}
    if arch.i2c_bus_contracts:
        from .validation import check_qwiic_bus_contracts

        if bench or check_qwiic_bus_contracts(arch, bom).ok:
            qwiic_by_connector = {
                req_id: contract
                for contract in arch.i2c_bus_contracts
                for req_id in contract.connector_requirements
            }
    parts = {p.ref: p for p in bom.parts}
    selections = {(s.recipe, s.instance): s for s in arch.recipe_selections}
    actual = {}
    for connection in bom.connections:
        for ep in connection.endpoints:
            actual.setdefault((ep.ref, str(ep.pin)), set()).add(connection.net_name)
    facts = []
    owners = {(o.recipe, o.instance): o for o in bom.recipe_ownership}
    expansions = {}
    no_connects = {(pin.ref, str(pin.pin)) for pin in bom.no_connect_pins}
    led_ports = {
        (s.port_bindings.get("led_anode"), s.port_bindings.get("led_cathode"))
        for s in arch.recipe_selections if s.recipe == EXTERNAL_LED_CURRENT.recipe
    }
    led_verified = False
    if led_ports:
        from kicraft.design.reviewed_usb_led import verify
        from .validation import check_reviewed_constant_current_led_feedback

        try:
            verify(bom)
        except ValueError:
            pass
        else:
            led_verified = check_reviewed_constant_current_led_feedback(arch, bom).ok

    def verified(owner, selection, part, definition, *, pins=None):
        key = (selection.recipe, selection.instance)
        if key not in expansions:
            try:
                expansions[key], = complete_unused_published_ports([expand_recipe(selection)], arch)
            except ValueError:
                expansions[key] = None
        canonical = expansions[key]
        if canonical is None or part.ref not in owner.refs:
            return False
        owned = {(p.ref, str(p.pin)): p for p in owner.pins}
        for expected_part in canonical.parts:
            if expected_part.recipe_role != part.recipe_role or any(
                getattr(part, field) != getattr(expected_part, field)
                for field in ("symbol", "footprint", "value", "mpn")
            ):
                continue
            expected = [p for p in canonical.ownership.pins if p.ref == expected_part.ref
                        and (pins is None or str(p.pin) in pins)]
            if pins is not None and {str(p.pin) for p in expected} != pins:
                continue
            if expected and all(
                (record := owned.get(identity := (part.ref, str(pin.pin)))) is not None
                and (record.owner, record.owner_id, record.net) == (pin.owner, pin.owner_id, pin.net)
                and actual.get(identity, set()) == (set() if pin.net is None else {pin.net})
                and (identity in no_connects) == (pin.net is None)
                for pin in expected
            ):
                return True
        return False

    def role_parts(owner, selection, role):
        return [parts[r] for r in owner.refs if r in parts
                and parts[r].recipe_role == role
                and parts[r].recipe_id == selection.recipe
                and parts[r].recipe_instance == selection.instance]

    def verified_roles(owner, selection, definition, roles, *, pins=None):
        for role in roles:
            matches = role_parts(owner, selection, role)
            if len(matches) != 1 or not verified(owner, selection, matches[0], definition, pins=pins):
                return False
        return True

    def audio_estimate_proven(owner, selection, definition):
        roles = ("amplifier", "speaker_header", "pwm_series", "pwm_shunt",
                 "pwm_filter", "input_coupling", "reference_coupling",
                 "bead_positive", "bead_negative", "output_filter_positive",
                 "output_filter_negative")
        if not verified_roles(owner, selection, definition, roles):
            return False
        pwm = selection.port_bindings.get("pwm")
        for source in arch.recipe_selections:
            source_owner = owners.get((source.recipe, source.instance))
            if not source_owner or not source.recipe.startswith("esp32-s3-wroom-1-"):
                continue
            source_parts = [parts[r] for r in source_owner.refs if r in parts
                            and parts[r].recipe_role == "mcu"]
            if len(source_parts) != 1:
                continue
            try:
                source_definition = get_recipe(source.recipe)
            except ValueError:
                continue
            if not verified(source_owner, source, source_parts[0], source_definition):
                continue
            if not any(a.net == pwm and a.capability in {"output", "pwm"}
                       and actual.get((source_parts[0].ref, a.pin)) == {pwm}
                       for a in source_owner.pin_allocations):
                continue
            rail = source.port_bindings.get("vdd")
            for regulator in arch.recipe_selections:
                reg_owner = owners.get((regulator.recipe, regulator.instance))
                if (regulator.recipe == "ap63203-3v3@2" and reg_owner
                        and regulator.port_bindings.get("output") == rail
                        and regulator.parameters.get("output_voltage", get_recipe(regulator.recipe).parameter_defaults.get("output_voltage")) == 3.3
                        and reg_owner.port_bindings == regulator.port_bindings
                        and verified_roles(reg_owner, regulator, get_recipe(regulator.recipe),
                                           ("converter", "inductor"))):
                    return True
        return False


    def verified_usb_5v_sink(owner, selection, connector, definition):
        ground = selection.port_bindings.get("gnd")
        if (not ground or arch.rail_voltages.get(ground, 0) != 0
                or arch.rail_voltages.get(selection.port_bindings.get("vbus")) != 5.0):
            return False
        rd_parts = role_parts(owner, selection, "cc_pulldown")
        cc = {net for pin in ("A5", "B5") for net in actual.get((connector.ref, pin), ())}
        if len(cc) != 2 or len(rd_parts) != 2:
            return False
        termination = {
            net for rd in rd_parts
            if verified(owner, selection, rd, definition) and actual.get((rd.ref, "2")) == {ground}
            for net in actual.get((rd.ref, "1"), ())
        }
        return termination == cc

    def verified_usb_data(selection):
        from .autoplacer import usb_routing_contracts

        # A silk fact is local to one interface. Use the schematic contract
        # compiler on its selections, but keep the whole BOM so shared nets
        # and unrelated contacts on this pair are still rejected.
        members = [selection]
        requirements = []
        if selection.recipe == DEVICE_RECIPE:
            data_nets = {selection.port_bindings[k] for k in DATA_PORTS if k in selection.port_bindings}
            phys = native_usb_pins()
            members.extend(s for s in arch.recipe_selections if s.recipe in phys
                           and data_nets.intersection(s.port_bindings.get(k) for k in DATA_PORTS))
            requirement_ids = {req_id for s in members for req_id in s.requirement_ids}
            requirements = [r for r in arch.requirements if r.id in requirement_ids
                            or data_nets.intersection(r.ports.values())]
            if arch.requirements and not requirements:
                return False
        scoped = arch.model_copy(update={"recipe_selections": members, "requirements": requirements})
        try:
            return bool(usb_routing_contracts(scoped, bom))
        except ValueError:
            return False


    def verified_ch340c_supply(owner, selection, definition):
        supply = selection.parameters.get("supply_voltage", definition.parameter_defaults["supply_voltage"])
        return (
            arch.rail_voltages.get(selection.port_bindings.get("vdd")) == supply
            and verified_roles(owner, selection, definition, ("decoupling", "v3_cap"))
            and verified_roles(owner, selection, definition, ("bridge",), pins={"1", "4", "16"})
        )


    def pin_map(owner, ref, names):
        owned = {str(p.pin): p.net for p in owner.pins if p.ref == ref and p.net is not None}
        return [{"pin": pin, "text": text, "net": owned[pin]}
                for pin, text in names if pin in owned]

    def add_fact(ref, kind, lines, pins, source, *, notes=(), **extra):
        label_id = f"required:{ref}:{kind}"
        facts.append({
            "ref": ref, "kind": kind, "title": lines[0], "lines": lines,
            "pins": pins, "notes": list(notes), "source": source,
            "required_label_ids": [label_id, *(f"{label_id}:pins:{p['pin']}" for p in pins)],
            **extra,
        })

    for part in bom.parts:
        key = (part.recipe_id, part.recipe_instance)
        owner, selection = owners.get(key), selections.get(key)
        if not owner or not selection or owner.port_bindings != selection.port_bindings:
            continue
        try:
            definition = get_recipe(selection.recipe)
        except ValueError:
            continue
        recipe, role = key[0], part.recipe_role
        uart_header = recipe == CH340C_USB_UART.recipe and role == "program_header"
        if not verified(owner, selection, part, definition, pins={"1", "3", "4"} if uart_header else None):
            continue
        kind = None
        lines, names, notes, extra = [], [], [], {}
        if recipe == "ch224k-pd-trigger@3" and role == "connector":
            if not verified_roles(owner, selection, definition, ("controller", "config", "vdd_feed", "vbus_sense")):
                continue
            voltage = selection.parameters.get("output_voltage", definition.parameter_defaults.get("output_voltage"))
            if voltage not in definition.allowed_parameters.get("output_voltage", ()):
                continue
            kind, lines = "pd_power", [f"USB PD {voltage:g}V IN"]
            extra["voltage_v"] = voltage
        elif recipe == CURRENT_GRANTED_USB_C.recipe and role == "receptacle":
            if not led_verified or arch.rail_voltages.get(selection.port_bindings.get("vout")) != 5.0:
                continue
            kind, lines = "usb_power", ["USB-C 5V IN"]
            extra["voltage_v"] = 5.0
            notes = ["Requires 5 V Type-C current advertisement of 1.5 A or 3 A; no USB data or PD."]
        elif recipe == "usb-c-5v-sink@2" and role == "connector":
            if not verified_usb_5v_sink(owner, selection, part, definition):
                continue
            kind, lines = "usb_power", ["USB 5V IN"]
            extra["voltage_v"] = 5.0
        elif recipe == CH340C_USB_UART.recipe and role == "connector":
            if (not verified_usb_5v_sink(owner, selection, part, definition)
                    or not verified_roles(owner, selection, definition, ("esd",))
                    or not verified_ch340c_supply(owner, selection, definition)
                    or not verified_usb_data(selection)):
                continue
            kind, lines = "usb_serial", ["USB SERIAL"]
        elif uart_header:
            bindings = selection.port_bindings
            tx, rx = bindings.get("tx"), bindings.get("rx")
            if (not tx or not rx or tx == rx
                    or any(net in (tx, rx) for port, net in bindings.items() if port not in {"tx", "rx"})
                    or not verified_ch340c_supply(owner, selection, definition)
                    or not verified_roles(owner, selection, definition, ("bridge",), pins={"2", "3"})):
                continue
            kind, lines = "uart", ["UART"]
            names = [("1", "GND"), ("3", "TXD"), ("4", "RXD")]
            if verified(owner, selection, part, definition, pins={"2"}):
                names.insert(1, ("2", "VDD"))
            for port, header_pin, bridge_pin, text in (
                ("dtr_n", "5", "13", "DTR#"), ("rts_n", "6", "14", "RTS#"),
            ):
                if (port in bindings and verified(owner, selection, part, definition, pins={header_pin})
                        and verified_roles(owner, selection, definition, ("bridge",), pins={bridge_pin})):
                    names.append((header_pin, text))
            notes = ["TXD and RXD are named from the USB-to-serial bridge's perspective."]
        elif recipe == DEVICE_RECIPE and role == "connector":
            if not verified_usb_data(selection):
                continue
            vbus = selection.port_bindings.get("vbus")
            power_ports = {o.port_bindings.get(port) for o in bom.recipe_ownership
                           if o.recipe != recipe for port in ("input", "vdd", "vdd_5v", "vbus")}
            if not vbus:
                continue
            if vbus in power_ports:
                supplies = [s for s in arch.recipe_selections if s.recipe == "mcp1700-3v3@4"
                            and s.port_bindings.get("input") == vbus]
                if len(supplies) != 1 or not verified_usb_5v_sink(owner, selection, part, definition):
                    continue
                supply = supplies[0]
                regulator = owners.get((supply.recipe, supply.instance))
                if (not regulator or regulator.port_bindings != supply.port_bindings
                        or supply.port_bindings.get("gnd") != selection.port_bindings.get("gnd")
                        or arch.rail_voltages.get(supply.port_bindings.get("output")) != 3.3
                        or not verified_roles(regulator, supply, get_recipe(supply.recipe),
                                              ("regulator", "input_cap", "output_cap"))):
                    continue
                kind, lines = "usb_power", ["USB 5V / DATA"]
                extra["voltage_v"] = 5.0
            else:
                kind, lines = "usb_programming", ["USB PROGRAM", "BOARD POWER SEPARATE"]
                notes = ["Programming USB is data only; power the board separately."]
        elif recipe in {"hub75-sn74hct245-interface@3", "led-matrix-hub75-interface@2"} and role == "connector":
            kind, lines, names = "hub75", ["HUB75"], [("1", "1 R0")]
            notes = ["Panel power is external; connect the common signal ground."]
        elif recipe in {"ws2812-external-strip-interface@2", "ws2812-external-strip-header-interface@2"} and role == "connector":
            if not verified_roles(owner, selection, definition, ("level_shifter", "series_resistor")):
                continue
            kind, lines, names = "led_output", ["LED"], [("1", "+5V"), ("2", "DATA"), ("3", "GND")]
            supply = selection.port_bindings.get("vdd_5v")
            for s in arch.recipe_selections:
                reg_owner = owners.get((s.recipe, s.instance))
                if (s.recipe == "ap63205-5v@3" and s.port_bindings.get("output") == supply
                        and s.parameters.get("output_voltage", get_recipe(s.recipe).parameter_defaults.get("output_voltage")) == 5 and reg_owner
                        and reg_owner.port_bindings == s.port_bindings
                        and verified_roles(reg_owner, s, get_recipe(s.recipe), ("converter", "inductor"))):
                    extra["voltage_v"] = 5
                    break
            if "voltage_v" not in extra:
                continue
            current = selection.parameters.get("external_load_current_a", definition.parameter_defaults.get("external_load_current_a"))
            if current not in definition.allowed_parameters.get("external_load_current_a", ()):
                continue
            extra["current_a"] = current
            lines.append(f"{current:g}A ASSUMED")
            notes = ["External LED current is a design allocation, not a measured capability or a verified copper rating."]
        elif recipe == "pam8302a-pwm-speaker@2" and role == "speaker_header":
            if not verified_roles(owner, selection, definition, ("amplifier", "bead_positive", "bead_negative")):
                continue
            impedance = selection.parameters.get("speaker_impedance_ohm", definition.parameter_defaults.get("speaker_impedance_ohm"))
            if impedance not in definition.allowed_parameters.get("speaker_impedance_ohm", ()):
                continue
            kind, lines, names = "speaker", [f"SPKR {impedance:g}ohm FLOAT"], [("1", "SPK+"), ("2", "SPK-")]
            extra["impedance_ohm"] = impedance
            notes = ["Bridge-tied speaker output: neither terminal may be grounded.", "Delivered audio power is not measured."]
            estimate = selection.parameters.get("estimated_low_frequency_output_w", definition.parameter_defaults.get("estimated_low_frequency_output_w"))
            if (estimate in definition.allowed_parameters.get("estimated_low_frequency_output_w", ())
                    and audio_estimate_proven(owner, selection, definition)):
                extra["estimated_low_frequency_output_w"] = estimate
                notes.append(f"Estimated low-frequency output {estimate:g} W into {impedance:g} ohm; unmeasured.")
        elif role in {"boot_button", "reset_button"} and definition.family in {
            "esp32-c3-mini-1-module", "esp32-s3-module", "esp32-s3-wroom-1-module",
            ESP32_S3_ENV_UART.family,
        }:
            if not verified_roles(owner, selection, definition, ("mcu",)):
                continue
            kind = "boot" if role == "boot_button" else "reset"
            lines = [kind.upper()]
        elif recipe == ESP32_S3_ENV_UART.recipe and role == "program_header":
            from kicraft.design.reviewed_esp import PROFILE
            from .validation import _rom_uart_programming_proven

            core = role_parts(owner, selection, "mcu")
            if (
                len(core) != 1
                or not verified_roles(owner, selection, definition, (
                    "mcu", "reset_button", "boot_button", "uart_tx_series",
                ))
                or not _rom_uart_programming_proven(bom, core[0], architecture=arch)
            ):
                continue
            kind, lines = "programming", ["3V3 UART"]
            names = list(zip("123456", ("VTREF", "GND", "TX", "RX", "EN", "BOOT")))
            notes = [
                PROFILE,
                "Pin 1 is voltage sense only. Cross target TX/RX at the programmer. "
                "With board power on, hold BOOT, pulse RESET, then release BOOT.",
            ]
        elif recipe == "stm32f103c8t6-minimal@3" and role == "program_header":
            if not verified_roles(owner, selection, definition, ("mcu", "boot0_pulldown", "reset_pullup")):
                continue
            kind, lines = "programming", ["SWD"]
            names = list(zip("123456", ("SWDIO", "SWCLK", "NRST", "BOOT0", "GND", "VTREF")))
        elif recipe == "sn65hvd230-can-node@2" and role == "termination_jumper":
            if not verified_roles(owner, selection, definition, ("transceiver", "termination")):
                continue
            kind, lines = "jumper", ["TERM"]
        elif role == "updi_header":
            support = ("updi_pullup",) if any(
                group.role == "updi_pullup" for group in definition.parts
            ) else ()
            if not verified_roles(owner, selection, definition, ("mcu", *support)):
                continue
            labels = {"vdd": "VDD", "updi": "UPDI", "gnd": "GND"}
            contacts = [p for p in definition.pins if p.role == role]
            if len(contacts) != len(labels) or {p.net for p in contacts} != labels.keys():
                continue
            kind, lines = "programming", ["UPDI"]
            names = [(pin.pin, labels[pin.net]) for pin in contacts]
        elif recipe in {"ch32v003f4p6-minimal@2", "ch32v003f4u6-minimal@2"}:
            if not verified_roles(owner, selection, definition,
                                  ("mcu", "program_header", "reset_button", "reset_pullup")):
                continue
            if role == "program_header":
                kind, lines = "programming", ["WCH-LINK"]
                names = [("1", "VDD"), ("2", "GND"), ("3", "SWIO"), ("4", "NRST")]
            elif role == "reset_button":
                kind, lines = "reset", ["RESET"]
        elif recipe in _STM32G030_SWD_RECIPES and role in {"reset_button", "swd_header"}:
            support = ("mcu", "reset_capacitor", "reset_pullup")
            if role == "swd_header":
                support += ("reset_button", "boot0_pulldown")
            if not verified_roles(owner, selection, definition, support):
                continue
            if role == "reset_button":
                kind, lines = "reset", ["RESET"]
            else:
                labels = {
                    "vdd": "VTREF", "gnd": "GND", "swdio": "SWDIO",
                    "swclk_boot0": "SWCLK", "nrst": "NRST",
                }
                contacts = [pin for pin in definition.pins if pin.role == role]
                if len(contacts) != len(labels) or {pin.net for pin in contacts} != labels.keys():
                    continue
                kind, lines = "programming", ["SWD"]
                names = [(pin.pin, labels[pin.net]) for pin in contacts]
                notes = ["Contact 6 is intentionally not connected."]
        elif recipe == RP2040_CASTELLATED_RECIPE or recipe in RP2040_RECIPE_IDS:
            if role == "bootsel":
                if not verified_roles(owner, selection, definition, ("mcu", "flash", "bootsel_resistor")):
                    continue
                kind, lines = "boot", ["BOOTSEL"]
            elif role in {"reset_button", "swd_header"}:
                if not verified_roles(owner, selection, definition, ("mcu", "reset_button", "reset_pullup")):
                    continue
                if role == "reset_button":
                    kind, lines = "reset", ["RESET"]
                elif selection.parameters.get("programming") == "swd" and (
                    selection.parameters.get("native_usb") is False
                ):
                    kind, lines = "programming", ["SWD"]
                    names = [("1", "VTREF"), ("2", "GND"), ("3", "SWDIO"), ("4", "SWCLK"), ("5", "RUN")]
                    notes = ["Contact 6 is intentionally not connected."]
        elif recipe == TPS54331_3V3_SHUNT_CONTROLS.recipe and role in {"reset_button", "enable_jumper"}:
            from .validation import verified_regulator_shunt_controls

            reset = role == "reset_button"
            matches = [req for req in arch.requirements if req.id in owner.requirement_ids
                       and verified_regulator_shunt_controls(req, bom, reset=reset)]
            if len(matches) != 1:
                continue
            kind, lines = ("reset", ["RESET"]) if reset else ("enable", ["FIT TO DISABLE"])
        elif role == "enable_jumper" and recipe.startswith(("tps54331-", "tps61088-")):
            target = "output_limiter" if recipe.startswith("tps61088-") else "converter"
            if not verified_roles(owner, selection, definition, (target,)):
                continue
            kind, lines = "enable", ["FIT TO DISABLE"]
        if not kind:
            continue
        pins = pin_map(owner, part.ref, names)
        if len(pins) != len(names):
            continue
        add_fact(part.ref, kind, lines, pins,
                 {"recipe": recipe, "instance": selection.instance,
                  "requirement_ids": list(owner.requirement_ids)}, notes=notes, **extra)

    def reviewed_gpio_contacts():
        from .electrical_review import _pin_names

        result: dict[str, set[tuple[str, str, str]]] = {}
        for selection in arch.recipe_selections:
            owner = owners.get((selection.recipe, selection.instance))
            if (
                owner is None or owner.port_bindings != selection.port_bindings
                or owner.pin_allocations != selection.pin_allocations
                or not (ground := selection.port_bindings.get("gnd"))
                or not selection.pin_allocations
            ):
                continue
            try:
                definition = get_recipe(selection.recipe)
            except ValueError:
                continue
            if not verified_roles(owner, selection, definition, ("mcu",)):
                continue
            mcu = next(parts[ref] for ref in owner.refs if ref in parts
                       and parts[ref].recipe_role == "mcu"
                       and parts[ref].recipe_id == selection.recipe
                       and parts[ref].recipe_instance == selection.instance)
            pin_names = _pin_names(mcu.symbol, project_root)
            for allocation in selection.pin_allocations:
                if (
                    allocation.capability not in {"gpio", "input", "output"}
                    or actual.get((mcu.ref, allocation.pin)) != {allocation.net}
                ):
                    continue
                label = pin_names.get(allocation.pin, "")
                # Only a simple native GPIO designator is legible as a pin label.
                if not re.fullmatch(r"(?:GPIO\d{1,3}|P[A-Z]\d{1,2})", label):
                    label = ""
                result.setdefault(allocation.net, set()).add(
                    (f"{mcu.ref}.{allocation.pin}", label, ground)
                )
        return result

    gpio_contacts = None

    connector_titles = {
        "pin-header@1": ("header", "SIGNAL HEADER"),
        "reviewed-jst-xh-connector@1": ("jst", "JST XH"),
        "screw-terminal@1": ("terminal", "TERMINAL"),
    }
    for requirement in arch.requirements:
        proof = verified_lowering(requirement, bom)
        if proof is None:
            continue
        artifact, refs = proof
        source = {"lowerer": artifact.lowerer_id, "instance": requirement.id,
                  "requirement_ids": [requirement.id]}
        for (role, index), ref in refs.items():
            owned = {pin.pin: pin.net for pin in artifact.pins
                     if (pin.role, pin.index) == (role, index)}
            names = []
            notes = ()
            if requires_power_output_header(requirement):
                from .validation import verified_power_output_header

                if not verified_power_output_header(arch, bom, requirement):
                    continue
                kind, title = "power_output", "5V OUT"
                names = [(pin, "5V" if arch.rail_voltages[net] == 5.0 else "GND")
                         for pin, net in owned.items()]
            elif artifact.lowerer_id == "reviewed-de9-connector@1" and set(requirement.ports) == {"can_h", "can_l", "gnd"}:
                kind, title = "connector", "CAN"
                names = [("2", "CANL"), ("3", "GND"), ("7", "CANH")]
            elif artifact.lowerer_id == "reviewed-connector@1" and requirement.role == "power_input":
                # verified_lowering has matched the reviewed jack and its complete contact graph.
                contacts = reviewed_part(parts[ref].mpn).port_pins
                tip, sleeve = contacts["tip"], contacts["sleeve"]
                if not (arch.rail_voltages.get(owned[tip], 0) > 0
                        and arch.rail_voltages.get(owned[sleeve]) == 0):
                    continue
                kind, title = "power_input", "DC IN"
                names = [(tip, "CENTER+"), (sleeve, "SLEEVE-")]
            elif (
                artifact.lowerer_id == "pin-header@1" and role == "connector"
                and (bus := qwiic_by_connector.get(requirement.id)) is not None
            ):
                kind, title = "i2c", "I2C"
                labels = {bus.sda: "SDA", bus.scl: "SCL",
                          bus.supply_net: "3V3", bus.reference_net: "GND"}
                names = [(pin, labels[net]) for pin, net in owned.items() if net in labels]
                notes = _qwiic_operating_notes(bus, interface="I2C header")
            elif (
                artifact.lowerer_id == "screw-terminal@1" and role == "connector"
                and (owned.get("1"), owned.get("2")) in led_ports
            ):
                if not led_verified:
                    continue
                kind, title = "led_output", "LED 1A NOM"
                names = [("1", "A+"), ("2", "K-")]
                notes = ("Floating LED terminals; neither contact is ground. Connect an externally heatsinked LED before power-on.",)
            elif artifact.lowerer_id in connector_titles and role == "connector" and owned:
                kind, title = connector_titles[artifact.lowerer_id]
                bench_input = bench if bench_contract and bench and ref == bench.terminal_ref else None
                if requirement.role == "power_input":
                    kind, title = "power_input", "POWER IN"
                    if bench_input:
                        notes = _bench_power_operating_notes(bench_contract, bench_input)
                if kind == "jst":
                    if gpio_contacts is None:
                        gpio_contacts = reviewed_gpio_contacts()
                    grounds = {ground for net in owned.values()
                               for _, _, ground in gpio_contacts.get(net, ())}
                    if grounds and (len(grounds) != 1 or not grounds <= set(owned.values())):
                        continue  # a legacy GPIO carrier without its return is not an interface
                for pin, net in owned.items():
                    if bench_input and net == bench_contract.input_net:
                        names.append((pin, f"+{bench_contract.nominal_v:g}V"))
                    elif net == "GND" or (bench_input and net == bench_contract.reference_net):
                        names.append((pin, "GND"))
                    elif net in arch.rail_voltages and arch.rail_voltages[net] > 0:
                        names.append((pin, f"{arch.rail_voltages[net]:g}V"))
                    elif (kind == "jst" and gpio_contacts is not None
                          and len(rows := gpio_contacts.get(net, ())) == 1
                          and (label := next(iter(rows))[1])):
                        names.append((pin, label))
                    elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]{0,7}", net):
                        names.append((pin, net.upper()))
                    elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*", net):
                        # Keep the exact connection name in the off-board pin
                        # facts; the PCB can identify an otherwise long net by
                        # its unambiguous physical contact number.
                        names.append((pin, f"PIN {pin}"))
            elif artifact.lowerer_id == "usb-a-power-only-distribution@1" and role == "output_connector":
                if not all((ref, pin) in no_connects for pin in ("2", "3")):
                    continue
                kind, title = "power_output", f"POWER OUT {index + 1}"
                notes = ("Power only; no data or charging negotiation.",)
            elif artifact.lowerer_id == "isolated-half-duplex-rs485@1" and role == "jumper":
                kind, title = "direction", "FIT TX / OPEN RX"
                notes = ("Select direction with power off. Do not enable two bus drivers.",)
            elif artifact.lowerer_id == "stm32l031-spi-radio@1" and role == "swd":
                kind, title = "programming", "SWD"
                names = [("1", "VTREF"), ("2", "GND"), ("3", "SWDIO"), ("4", "SWCLK"), ("5", "NRST")]
            elif artifact.lowerer_id == "nrf52840-walsin-ble@2" and role == "button":
                kind, title = "button", "USER"
                notes = ("Active low, with debounce in firmware.",)
            elif artifact.lowerer_id == "coin-cell-pulsed-emitter-array@1" and role == "program":
                kind, title = "programming", "UPDI"
                names = [("1", "VDD"), ("2", "UPDI"), ("3", "GND")]
                notes = ("Remove the primary cell before applying programmer power.",)
            elif artifact.lowerer_id == "nrf52840-walsin-ble@2" and role == "swd":
                kind, title = "programming", "SWD"
                names = [("1", "VTREF"), ("2", "GND"), ("3", "SWDIO"), ("4", "SWCLK"), ("5", "NRST")]
                notes = ("VTREF is sense only; no debugger power. Contact 6 is unconnected.",)
            elif artifact.lowerer_id == "coin-cell-holder@1" and role == "holder":
                if arch.rail_voltages.get(owned["1"]) != 3.0 or owned["2"] != "GND":
                    continue
                kind, title = "power_input", "CR2032"
                names = [("1", "+"), ("2", "-")]
                notes = ("Primary CR2032 only; observe polarity. Cell supplied separately.",)
            elif artifact.lowerer_id == "stm32l031-spi-radio@1" and role == "sma":
                kind, title = "coax", "RF"
                notes = ("Antenna port. Verify the launch and return before use.",)
            elif artifact.lowerer_id == "usb-c-breakout@1" and role == "connector":
                if len(owned) != 24 or (ref,"S1") not in no_connects:
                    continue
                add_fact(ref, "breakout", ["USB-C"], [], source,
                         notes=("Passive contacts only; no termination or negotiated power.",))
                continue
            elif artifact.lowerer_id == "bnc-connector@1" and role == "bnc":
                # The jack itself has no direction. Derive it from an independently
                # reconstructed receiver/driver with a common shield return.
                directions = {
                    direction
                    for peer in arch.requirements
                    if peer.family == "adjustable-rc-lowpass"
                    and peer.ports.get("gnd") == owned["2"]
                    and verified_lowering(peer, bom) is not None
                    for direction in ("input", "output")
                    if peer.ports.get(direction) == owned["1"]
                }
                if len(directions) != 1 or owned["1"] == owned["2"]:
                    continue
                kind = "coax"
                title = "IN" if "input" in directions else "OUT"
                notes = ("Centre contact: signal; shield: common return. No termination fitted.",)
            elif artifact.lowerer_id == "relay-output@2" and role == "relay_contact_terminal":
                # verified_lowering proved this terminal and its matched physical
                # relay, including the contact graph. No load rating is inferred.
                kind, title = "relay_output", f"RELAY {index + 1}"
                names = [("1", "COM"), ("2", "NO"), ("3", "NC")]
            elif artifact.lowerer_id == "qwiic-i2c-connector@1" and role == "connector":
                kind, title = "qwiic", "I2C / QWIIC"
                if arch.rail_voltages.get(requirement.ports.get("vcc")) != 3.3:
                    continue
                names = [("1", "GND"), ("2", "3V3"), ("3", "SDA"), ("4", "SCL")]
                if contract := qwiic_by_connector.get(requirement.id):
                    notes = _qwiic_operating_notes(contract)
            elif artifact.lowerer_id == "switch-input@1" and role == "jumper":
                kind, title = "enable", "FIT TO ENABLE"
            elif artifact.lowerer_id == "switch-input@1" and role == "switch":
                kind, title = "button", "BUTTON"
            else:
                continue
            if (role == "connector" and not names) or any(pin not in owned for pin, _ in names):
                continue
            add_fact(ref, kind, [title],
                     [{"pin": pin, "text": name, "net": owned[pin]} for pin, name in names],
                     source, notes=notes)
    return facts
