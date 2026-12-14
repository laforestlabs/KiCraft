"""Reviewed ESP32-S3-MINI-1-N8 module core recipe.

The module pin table is from Espressif ESP32-S3-MINI-1/MINI-1U Datasheet v1.7,
Table 3-1. Power, CHIP_PU RC, GPIO0 boot, and USB series networks follow the
Espressif ESP32-S3 Hardware Design Guidelines schematic checklist.
"""

from __future__ import annotations

from .models import (
    RecipeAllocatablePin as AllocatablePin,
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as PlacementConstraint,
    RecipePort as Port,
    RecipeSourceDocument as SourceDocument,
    ResolvedRecipeSelection,
    usb_pair_placement,
)
from .registry import expand_static_definition
from .wave_a_mcus import _ESP_CAPACITORS, _ESP_USB_HOST, _esp_en_placement

_RECIPE_ID = "esp32-s3-mini-1-minimal@2"
_MODULE_DATASHEET = (
    "https://www.espressif.com/sites/default/files/documentation/"
    "esp32-s3-mini-1_mini-1u_datasheet_en.pdf"
)
_GUIDELINES = (
    "https://docs.espressif.com/projects/esp-hardware-design-guidelines/"
    "en/latest/esp32s3/schematic-checklist.html"
)
_S3_SOC_DATASHEET = "https://documentation.espressif.com/esp32-s3_datasheet_en.pdf"


_GPIO_TO_PIN = {
    0: "4",
    1: "5",
    2: "6",
    3: "7",
    **{gpio: str(gpio + 4) for gpio in range(4, 22)},
    26: "26",
    47: "27",
    33: "28",
    34: "29",
    48: "30",
    35: "31",
    36: "32",
    37: "33",
    38: "34",
    39: "35",
    40: "36",
    41: "37",
    42: "38",
    43: "39",
    44: "40",
    45: "41",
    46: "44",
}
_STRAPPING_GPIOS = {0, 3, 45, 46}
_FIXED_GPIO = {0, 3, 19, 20, 43, 44, 45, 46}
_GROUND_PINS = (
    "1",
    "2",
    "42",
    "43",
    *(str(number) for number in range(46, 66)),
)


def _capabilities(gpio: int) -> tuple[str, ...]:
    values = [
        "gpio",
        "input",
        "output",
        "pwm",
        "i2c-sda",
        "i2c-scl",
        "spi-sclk",
        "spi-mosi",
        "spi-miso",
        "spi-cs",
        "uart-tx",
        "uart-rx",
        "interrupt",
    ]
    if 1 <= gpio <= 20:
        values.append("adc")
    if 1 <= gpio <= 14:
        values.append("touch")
    return tuple(values)


ESP32_S3_MINI_1_MINIMAL = RecipeDefinition(
    recipe=_RECIPE_ID,
    family="esp32-s3-module",
    exact_part="ESP32-S3-MINI-1-N8",
    default_for_family=False,
    maturity="production",
    identity_aliases=(
        "ESP32-S3-MINI-1",
        "ESP32-S3-MINI-1-N8",
        "esp32-s3-mini-1:ESP32-S3-MINI-1-N8",
    ),
    protected_aliases=(),
    required_sheet_roles=("mcu",),
    supply_current_reservations_a={"vdd": 0.5},
    parameter_defaults={"native_usb": True, "consumer_input_max_v": 2.9},
    allowed_parameters={"native_usb": (True,), "consumer_input_max_v": (2.9,)},
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.0, 3.6)),
        Port(name="gnd", direction="power"),
        Port(name="usb_dm", direction="bidirectional"),
        Port(name="usb_dp", direction="bidirectional"),
    ),
    internal_nets=(
        "en_rc",
        "boot_gpio0",
        "usb_dm_raw",
        "usb_dp_raw",
    ),
    parts=(
        Group(
            role="mcu",
            reference_prefix="U",
            value="ESP32-S3-MINI-1-N8",
            symbol="esp32-s3-mini-1:ESP32-S3-MINI-1-N8",
            footprint="esp32-s3-mini-1:BULETM-SMD_ESP32-S3-MINI-1-N8",
            sheet_role="mcu",
            mpn="ESP32-S3-MINI-1-N8",
            datasheet=_MODULE_DATASHEET,
        ),
        *_ESP_CAPACITORS,
        Group(
            role="en_pullup",
            reference_prefix="R",
            value="10k",
            symbol="Device:R",
            footprint="Resistor_SMD:R_0603_1608Metric",
            sheet_role="mcu",
        ),
        Group(
            role="boot_pullup",
            reference_prefix="R",
            value="10k",
            symbol="Device:R",
            footprint="Resistor_SMD:R_0603_1608Metric",
            sheet_role="mcu",
        ),
        Group(
            role="reset_button",
            reference_prefix="SW",
            value="RESET",
            symbol="kmr232ngulclfs:KMR232NGULCLFS",
            footprint="kmr232ngulclfs:KMR232NGULCLFS",
            sheet_role="mcu",
            mpn="KMR232NGULCLFS",
        ),
        Group(
            role="boot_button",
            reference_prefix="SW",
            value="BOOT",
            symbol="kmr232ngulclfs:KMR232NGULCLFS",
            footprint="kmr232ngulclfs:KMR232NGULCLFS",
            sheet_role="mcu",
            mpn="KMR232NGULCLFS",
        ),
    ),
    pins=(
        Pin(role="mcu", pin="3", net="vdd"),
        *(Pin(role="mcu", pin=pin, net="gnd") for pin in _GROUND_PINS),
        Pin(role="mcu", pin="45", net="en_rc"),
        Pin(role="mcu", pin="4", net="boot_gpio0"),
        Pin(role="bulk_decoupling", pin="1", net="vdd"),
        Pin(role="bulk_decoupling", pin="2", net="gnd"),
        Pin(role="local_decoupling", pin="1", net="vdd"),
        Pin(role="local_decoupling", pin="2", net="gnd"),
        Pin(role="en_capacitor", pin="1", net="en_rc"),
        Pin(role="en_capacitor", pin="2", net="gnd"),
        Pin(role="en_pullup", pin="1", net="vdd"),
        Pin(role="en_pullup", pin="2", net="en_rc"),
        Pin(role="boot_pullup", pin="1", net="vdd"),
        Pin(role="boot_pullup", pin="2", net="boot_gpio0"),
        Pin(role="reset_button", pin="1", net="en_rc"),
        Pin(role="reset_button", pin="2", net="gnd"),
        Pin(role="boot_button", pin="1", net="boot_gpio0"),
        Pin(role="boot_button", pin="2", net="gnd"),
    ),
    no_connects=(
        NoConnect(role="mcu", pin="7"),
        NoConnect(role="mcu", pin="39"),
        NoConnect(role="mcu", pin="40"),
        NoConnect(role="mcu", pin="41"),
        NoConnect(role="mcu", pin="44"),
    ),
    allocatable_pins=tuple(
        AllocatablePin(
            role="mcu",
            pin=pin,
            gpio=gpio,
            capabilities=_capabilities(gpio),
            strapping=gpio in _STRAPPING_GPIOS,
            reserved=gpio in _FIXED_GPIO,
        )
        for gpio, pin in sorted(_GPIO_TO_PIN.items())
        if gpio not in _FIXED_GPIO
    ),
    placement_constraints=(
        PlacementConstraint(
            kind="antenna_keepout",
            role="mcu",
            parameters={"antenna_edge": "module_top", "copper_keepout": True},
        ),
        _esp_en_placement("45", "43"),
        usb_pair_placement("mcu"),
        *(PlacementConstraint(kind="owned_pin_local", role=role, parameters={
            "anchor_role": "mcu", "owner_pin": "3", "member_pin": "1",
            "plane_owner_pin": "1", "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0, "max_mm": 3.0,
        }) for role in ("bulk_decoupling", "local_decoupling")),
    ),
    electrical_assertions=(
        Assertion(
            code="esp32_s3_supply_3v3",
            message="VDD must be 3.0 V through 3.6 V with at least 500 mA available",
        ),
        Assertion(
            code="esp32_s3_en_rc",
            message="EN is held by the reviewed 10 kOhm / 1 uF reset network",
        ),
        Assertion(
            code="esp32_s3_boot_access",
            message="GPIO0 and EN have physical BOOT and RESET access",
        ),
        Assertion(
            code="esp32_s3_programming_access",
            message=_ESP_USB_HOST,
        ),
        Assertion(
            code="mcu_antenna_integration",
            message="Preserve the antenna overhang and no-copper keepout; allow 15 mm "
                    "clearance in the enclosure and validate installed RF performance.",
        ),
    ),
    source_documents=(
        SourceDocument(
            url=_MODULE_DATASHEET,
            title="ESP32-S3-MINI-1 & MINI-1U Datasheet",
            revision="v1.7",
            reviewed_date="2026-09-09",
            sections=("3 Pin Definitions", "4 Boot Configurations", "11 PCB Layout Recommendations"),
        ),
        SourceDocument(
            url=_GUIDELINES,
            title="ESP32-S3 Hardware Design Guidelines: Schematic Checklist",
            revision="latest reviewed 2026-09-09",
            reviewed_date="2026-09-09",
            sections=("Power Supply", "Chip Power-up and Reset Timing", "Strapping Pins", "USB"),
        ),
        SourceDocument(
            url=_S3_SOC_DATASHEET,
            title="ESP32-S3 Series Datasheet",
            revision="current",
            reviewed_date="2026-10-11",
            sections=("5.2.2.1 SAR ADC", "ADC Calibration Results: ATTEN3 effective measurement range"),
        ),
    ),
)


def expand_esp32_s3_mini_1(
    resolved: ResolvedRecipeSelection,
):
    """Materialize the native-USB series pair and no-connect unallocated GPIOs."""
    selection = resolved.selection
    parts = list(ESP32_S3_MINI_1_MINIMAL.parts)
    pins = list(ESP32_S3_MINI_1_MINIMAL.pins)
    no_connects = list(ESP32_S3_MINI_1_MINIMAL.no_connects)
    parts.extend(
        [
            Group(
                role="usb_dm_series",
                reference_prefix="R",
                value="22R",
                mpn="RC0402FR-0722RL",
                symbol="Device:R",
                footprint="Resistor_SMD:R_0402_1005Metric",
                sheet_role="mcu",
            ),
            Group(
                role="usb_dp_series",
                reference_prefix="R",
                value="22R",
                mpn="RC0402FR-0722RL",
                symbol="Device:R",
                footprint="Resistor_SMD:R_0402_1005Metric",
                sheet_role="mcu",
            ),
        ]
    )
    pins.extend(
        [
            Pin(role="mcu", pin="23", net="usb_dm_raw"),
            Pin(role="usb_dm_series", pin="1", net="usb_dm_raw"),
            Pin(role="usb_dm_series", pin="2", net="usb_dm"),
            Pin(role="mcu", pin="24", net="usb_dp_raw"),
            Pin(role="usb_dp_series", pin="1", net="usb_dp_raw"),
            Pin(role="usb_dp_series", pin="2", net="usb_dp"),
        ]
    )
    allocated = {allocation.pin for allocation in selection.pin_allocations}
    fixed = {pin.pin for pin in pins if pin.role == "mcu"}
    already_no_connect = {
        pin.pin for pin in no_connects if pin.role == "mcu"
    }
    no_connects.extend(
        NoConnect(role="mcu", pin=pin.pin)
        for pin in ESP32_S3_MINI_1_MINIMAL.allocatable_pins
        if pin.pin not in allocated | fixed | already_no_connect
    )
    definition = ESP32_S3_MINI_1_MINIMAL.model_copy(
        update={
            "parts": tuple(parts),
            "pins": tuple(pins),
            "no_connects": tuple(no_connects),
        }
    )
    return expand_static_definition(definition, resolved)
