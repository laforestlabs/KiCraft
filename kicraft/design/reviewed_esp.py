"""Reviewed power-only USB-C WROOM-1 and BME280 bench sensor."""

import re
from collections import Counter, defaultdict

from .architecture_intent import ArchitectureIntent
from .models import BOM, FunctionalSpec, IntentSlot
from .part_identity import class_key, reviewed_part
from .recipes.esp32_environment import ESP32_S3_ENV_UART, MODULE, USB_BENCH_BUCK, USB_BENCH_ENTRY
from .recipes.wave_b_power import USB_C_5V_SINK
from .reviewed_composition import ReviewedDraft
from .usb_identity import USB_C_PORT_PROTOCOL

PROFILE_DECISIONS = ("usb-role",)
QUESTION = (
    "Can USB-C be power-only from a dedicated 5 V, 1.5 A Type-C supply, with a separate "
    "3.3 V UART programmer? If the connector must carry data or use arbitrary USB hosts, "
    "the reviewed bench profile does not apply."
)
PROFILE = (
    "Bench sensor: dedicated regulated, current-limited 5 V Type-C supply advertised at "
    "1.5 A, 4.75–5.25 V at the board steady state, never above 5.5 V including transients. "
    "Use only a qualified dedicated supply and cable; no arbitrary host, USB data, PD, "
    "external loads, alternate feed or USB compliance claim. Slew-controlled VBUS feeds "
    "a synchronous 3.3 V buck; 0.60 A design budget, 0.50 A reserved for the module and "
    "10 mA for sensor, LED and bias; 15–40 °C local ambient in still air. Confirm rise time, "
    "EN sequencing, burst droop, inrush and thermals before use. Program through the "
    "3.3 V UART0 header with manual BOOT/RESET, not through USB-C; never drive or feed "
    "the unpowered board. Use onboard I2C at 100 kHz, BME280 address 0x76; GPIO4 drives "
    "the active-high status LED. Leave the sensor port unobstructed and away from heat. "
    "Overhang the ESP32 module antenna at the PCB edge and keep 15 mm clear of other "
    "hardware, metal and cables around the antenna; verify the installed RF performance."
)

_CLASSES = frozenset({"microcontroller", "environmental-sensor", "usb-c-receptacle", "status-led"})
_USB = USB_C_5V_SINK
_CORE = ESP32_S3_ENV_UART
_POWER = USB_BENCH_BUCK
_ENTRY = USB_BENCH_ENTRY
_USB_DATA = re.compile(
    r"\bUSB(?:[- ]?(?:type[- ]?)?[AC]\b)?\s+"
    r"(?:(?:port|connector|interface)\s+)?"
    r"(?:(?:is|be|must|should|can|also|used|for|with|carry|carries|provides?|supports?|both)\s+)*"
    r"(?:(?:\d+\s*V\s+)?(?:power|charging)\s+and\s+)?"
    r"(?:data|programming|DFU|CDC|serial|communications?|debug(?:ging)?)\b"
    r"|\b(?:data(?: transfer)?|program(?:mable|med|ming)?|flash(?:able|ed|ing)?|debug(?:gable|ged|ging)?|"
    r"communications?)\s+(?:and power\s+)?(?:over|via|through|using)\s+(?:the\s+)?USB\b",
    re.I,
)
_USB_NEGATED = re.compile(r"\b(?:no|without|not|never|disable)\s+(?:(?:any|the|use|of|for)\s+)*$", re.I)


def _requires_usb_data(source: IntentSlot) -> bool:
    # A separately stated user constraint must not disappear just because the
    # typed interface only describes the connector. A negated data role is
    # compatible with the power-only prototype.
    return any(
        not _USB_NEGATED.search(statement[:match.start()])
        for statement in (source.goal, *source.constraints)
        for match in _USB_DATA.finditer(statement)
    )


def prepare(source: IntentSlot) -> ReviewedDraft:
    orders = {p.mpn.casefold() for d in (_USB, _CORE, _POWER, _ENTRY) for p in d.parts}
    if source.assumptions or source.form_factor or any(
        n.casefold() not in {"esp32-s3", "usb-c", *orders} for n in source.named_parts
    ):
        raise ValueError("unreviewed ESP32 sensor order, mechanics or operating constraint")
    if _requires_usb_data(source):
        raise ValueError("USB data or programming is incompatible with the reviewed power-only sink")
    aliases = {"usb-c-connector": "usb-c-receptacle", "led": "status-led"}
    physical = set()
    claims = {}
    for fact in source.obligations:
        if fact.kind in {"physical", "quantity"}:
            key = fact.component_class if fact.kind == "physical" else fact.subject
            if key not in _CLASSES:
                key = class_key(key)
            key = aliases.get(key, key)
            valid = key in _CLASSES and (fact.kind == "physical" or fact.minimum == 1)
            if fact.kind == "physical":
                physical.add(key)
        elif fact.kind == "external_interface":
            # The unqualified connector designation permits the witnessed sink;
            # it does not prove a data or PD claim. The bench profile still needs consent.
            key, valid = "usb-c-receptacle", fact.protocol == USB_C_PORT_PROTOCOL
        else:
            key, valid = "", False
        claim = (fact.kind, key)
        if not valid or claim in claims:
            raise ValueError(f"{fact.original_obligation_id}: unsupported or repeated ESP32 requirement")
        claims[claim] = fact.original_obligation_id
    if physical != _CLASSES:
        raise ValueError("expected one ESP32-S3, BME280, Type-C input and status LED")
    usb_ids = [claims["physical", "usb-c-receptacle"]]
    node_ids = [claims["physical", key] for key in ("microcontroller", "environmental-sensor", "status-led")]
    for (kind, key), identifier in claims.items():
        if kind != "physical":
            (usb_ids if key == "usb-c-receptacle" else node_ids).append(identifier)
    spec = FunctionalSpec(
        blocks=[
            dict(name="USB POWER", category="interface", purpose="Power-only USB-C sink",
                 obligation_ids=usb_ids),
            dict(name="REGULATION", category="power", purpose="Controlled VBUS entry and regulated 3.3 V supply"),
            dict(name="SENSOR NODE", category="process",
                 purpose="ESP32-S3 with BME280, controllable status LED and ROM UART access",
                 obligation_ids=node_ids),
        ],
        connections=[
            dict(from_block="USB POWER", to_block="REGULATION", signal_type="power",
                 description="5 V and common return"),
            dict(from_block="REGULATION", to_block="SENSOR NODE", signal_type="power",
                 description="Regulated 3.3 V and common return"),
            dict(from_block="REGULATION", to_block="SENSOR NODE", signal_type="digital",
                 description="Power-good release of module enable"),
        ],
        obligations=source.obligations,
        assumptions=[PROFILE, "The reviewed bench implementation uses controlled power entry and a synchronous 3.3 V buck regulator."],
    )
    arch = ArchitectureIntent(
        mcu_present=True,
        sheets=[
            dict(name="USB", stem="USB", role="usb", function="Power-only USB-C input"),
            dict(name="ENTRY", stem="ENTRY", role="power_input", function="Controlled VBUS ramp"),
            dict(name="BUCK", stem="BUCK", role="power", function="Synchronous 3.3 V buck"),
            dict(name="NODE", stem="NODE", role="mcu", function="ESP32 environmental node"),
        ],
        requirements=[
            dict(id="usb", role="power_input", sheet="USB", family=_USB.family,
                 exact_part=_USB.exact_part, ties={"shield": "GND"},
                 functional_blocks=["USB POWER"], obligation_ids=usb_ids),
            dict(id="entry", role="regulator", sheet="ENTRY", family=_ENTRY.family,
                 exact_part=_ENTRY.exact_part, supply="VBUS", functional_blocks=["REGULATION"]),
            dict(id="buck", role="regulator", sheet="BUCK", family=_POWER.family,
                 exact_part=_POWER.exact_part, supply="+5V_SW", functional_blocks=["REGULATION"]),
            dict(id="node", role="mcu_core", sheet="NODE", family=_CORE.family,
                 exact_part=MODULE, supply="+3V3", programming="rom_uart",
                 functional_blocks=["SENSOR NODE"], obligation_ids=node_ids),
        ],
        signals=[dict(name="POWER_GOOD", **{"from": "buck.power_good", "to": "node.enable_hold"})],
        power={"rails": {
            "VBUS": {"voltage": 5.0, "from": "usb.vbus"},
            "+5V_SW": {"voltage": 5.0, "from": "entry.output"},
            "+3V3": {"voltage": 3.3, "from": "buck.output"},
        }},
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, arch)


# Contact-level witness independent of the recipe pins and emitted references.
# Include all contacts, strap sources, power-good/reset, and exactly one LED path.
_NETS = (
    "connector.A4B9 connector.B4A9 entry_switch.1 entry_switch.3 vbus_bypass.1",
    "connector.A5 cc_pulldown.1",
    "connector.B5 cc_pulldown.1",
    "entry_switch.4 slew_cap.1",
    "entry_switch.6 converter.2 converter.3 input_cap.1",
    "converter.7 inductor.1",
    "inductor.2 converter.6 output_cap.1 mcu.2 bulk_decoupling.1 local_decoupling.1 "
    "en_pullup.1 boot_pullup.1 program_header.1 sensor.2 sensor.6 sensor.8 "
    "sensor_vdd.1 sensor_vddio.1 sda_pull.1 scl_pull.1",
    "connector.A1B12 connector.B1A12 connector.1 connector.2 connector.3 connector.4 "
    "cc_pulldown.2 cc_pulldown.2 vbus_bypass.2 entry_switch.2 slew_cap.2 input_cap.2 "
    "converter.1 converter.4 converter.5 converter.9 output_cap.2 mcu.1 mcu.40 mcu.41 "
    "bulk_decoupling.2 local_decoupling.2 en_capacitor.2 reset_button.2 boot_button.2 "
    "program_header.2 jtag_strap.2 download_strap.2 sensor.1 sensor.5 sensor.7 "
    "sensor_vdd.2 sensor_vddio.2 indicator.1",
    "converter.8 mcu.3 reset_button.1 en_pullup.2 en_capacitor.1 program_header.5",
    "mcu.27 boot_pullup.2 boot_button.1 program_header.6",
    "mcu.15 jtag_strap.1",
    "mcu.16 download_strap.1",
    "mcu.37 uart_tx_series.1",
    "uart_tx_series.2 program_header.3",
    "mcu.36 program_header.4",
    "mcu.5 sensor.3 sda_pull.2",
    "mcu.6 sensor.4 scl_pull.2",
    "mcu.4 led_limit.1",
    "led_limit.2 indicator.2",
)
_NC = (
    "entry_switch.5 connector.A6 connector.A7 connector.A8 connector.B6 connector.B7 connector.B8 "
    "mcu.7 mcu.8 mcu.9 mcu.10 mcu.11 mcu.12 mcu.13 mcu.14 mcu.17 mcu.18 mcu.19 "
    "mcu.20 mcu.21 mcu.22 mcu.23 mcu.24 mcu.25 mcu.26 mcu.28 mcu.29 mcu.30 "
    "mcu.31 mcu.32 mcu.33 mcu.34 mcu.35 mcu.38 mcu.39"
)


def verify(bom: BOM) -> None:
    expected = {
        (recipe.recipe, group.role): (group.mpn, group.quantity)
        for recipe in (_USB, _CORE, _POWER, _ENTRY) for group in recipe.parts
    }
    refs = {}
    count = Counter()
    for p in bom.parts:
        key = (p.recipe_id, p.recipe_role)
        order = expected.get(key)
        record = reviewed_part(order[0]) if order else None
        if (
            record is None or not p.assembly or p.ref in refs or p.mpn != order[0]
            or p.lcsc not in (None, record.lcsc)
            or (p.symbol, p.footprint) != (record.symbol, record.footprint)
        ):
            raise ValueError(f"wrong order or package on ESP32 sensor board: {p.ref}")
        refs[p.ref] = p.recipe_role
        count[key] += 1
    if count != Counter({key: qty for key, (_, qty) in expected.items()}):
        raise ValueError("missing or duplicate ESP32 sensor board component")
    graph = defaultdict(list)
    seen = set()
    for net in bom.connections:
        for ep in net.endpoints:
            key = (ep.ref, ep.pin)
            if key in seen or ep.ref not in refs:
                raise ValueError("duplicated or unknown ESP32 contact")
            seen.add(key)
            graph[net.net_name].append(f"{refs[ep.ref]}.{ep.pin}")
    if (
        Counter(tuple(sorted(group)) for group in graph.values())
        != Counter(tuple(sorted(group.split())) for group in _NETS)
        or sorted(f"{refs.get(ep.ref)}.{ep.pin}" for ep in bom.no_connect_pins) != sorted(_NC.split())
        or seen.intersection((ep.ref, ep.pin) for ep in bom.no_connect_pins)
    ):
        raise ValueError("incorrect USB, regulation, EN, ROM UART, I2C, status LED or NC path")
