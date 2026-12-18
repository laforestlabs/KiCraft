"""USB-C bench supply and a WROOM environmental controller with ROM UART."""

from kicraft.design.part_identity import reviewed_part

from .models import (
    RecipeDefinition,
    RecipeComponentGroup as Group,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NC,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)
from .wave_a_mcus import (
    ESP32_S3_WROOM_1_MINIMAL,
    _esp_uart_programming,
    _esp_uart_programming_pins,
    _esp_uart_series,
)

MODULE = ESP32_S3_WROOM_1_MINIMAL.exact_part
SWITCH = "TPS22918DBVR"
BUCK = "TPS62162DSGR"
_DATE = "2026-12-15"


def _part(sheet_role, role, prefix, mpn, value):
    part = reviewed_part(mpn)
    return Group(
        role=role, reference_prefix=prefix, mpn=mpn, value=value, sheet_role=sheet_role,
        symbol=part.symbol, footprint=part.footprint, datasheet=part.manufacturer_sources[0],
        sourcing_note=f"LCSC {part.lcsc}",
    )


def _pins(role, nets):
    return tuple(Pin(role=role, pin=str(index), net=net)
                 for index, net in enumerate(nets, 1) if net is not None)


def _source(mpn, revision, *sections):
    return Source(url=reviewed_part(mpn).manufacturer_sources[0], title=mpn,
                  revision=revision, reviewed_date=_DATE, sections=sections)


def _bypass(role, anchor, power, ground):
    return Placement(kind="owned_pin_local", role=role, parameters={
        "anchor_role": anchor, "owner_pin": power, "member_pin": "1", "max_mm": 3.0,
        "plane_owner_pin": ground, "plane_member_pin": "2", "plane_net": "gnd",
        "max_plane_via_mm": 3.0,
    })


# SLVSD76C §8.3.3 and Fig. 23: slew only, not overcurrent or reversal protection.
USB_BENCH_ENTRY = RecipeDefinition(
    recipe="tps22918-usb-bench-entry@1",
    family="tps22918-usb-bench-entry",
    exact_part=SWITCH,
    maturity="production",
    required_sheet_roles=("power",),
    pass_through=True,
    rated_output_current_a=1.0,
    supply_current_reservations_a={"input": 0.001},
    ports=(
        Port(name="input", direction="power", supply_voltage_range_v=(4.75, 5.25)),
        Port(name="output", direction="power"),
        Port(name="gnd", direction="power"),
    ),
    internal_nets=("slew",),
    parts=tuple(_part("power", *part) for part in (
        ("entry_switch", "U", SWITCH, SWITCH),
        ("vbus_bypass", "C", "CL10A105KA8NNNC", "1uF"),
        ("slew_cap", "C", "GRM1885C1H102JA01D", "1nF"),
    )),
    pins=(
        *_pins("entry_switch", ("input", "gnd", "input", "slew", None, "output")),
        *_pins("vbus_bypass", ("input", "gnd")),
        *_pins("slew_cap", ("slew", "gnd")),
    ),
    no_connects=(NC(role="entry_switch", pin="5"),),  # QOD disabled; no output-side source.
    placement_constraints=(
        _bypass("vbus_bypass", "entry_switch", "1", "2"),
        _bypass("slew_cap", "entry_switch", "4", "2"),
    ),
    electrical_assertions=(
        Assertion(code="usb_bench_vbus_ramp", message=(
            "Only the 1 µF bypass is placed directly on VBUS. The 1 nF C0G CT gives a typical "
            "2.54 ms rise at 5 V per TI Table 2, about 17 mA for the 11 µF worst nominal-tolerance "
            "downstream input capacitance alone (10%–90%). This excludes buck startup/load current. "
            "ON follows VBUS; check actual source turn-on, current transient, power-good and rise "
            "time at both line limits. No USB compliance, current detection, reverse blocking "
            "or stand-alone overcurrent protection is implied."
        )),
    ),
    source_documents=(
        _source(SWITCH, "SLVSD76C", "§8.3.3", "Figure 23", "DBV0006A land pattern"),
    ),
)

# TI SLVSAM2E: fixed 3.3 V §8.2 Fig. 6, Table 2 (2.2 uH / 22 uF), §11 and DSG0008A.
USB_BENCH_BUCK = RecipeDefinition(
    recipe="tps62162-usb-bench-buck@2",
    family="tps62162-usb-bench-buck",
    exact_part=BUCK,
    maturity="production",
    required_sheet_roles=("power",),
    rated_output_current_a=0.6,
    supply_current_reservations_a={"input": 0.6},
    # Includes conversion losses: 0.6 A × 3.399 V / (4.6 V × 75%) < 0.6 A.
    full_input_reservation_ports=("input",),
    parameter_defaults={"output_voltage": 3.3},
    allowed_parameters={"output_voltage": (3.3,)},
    ports=(
        Port(name="input", direction="power", supply_voltage_range_v=(4.6, 5.25)),
        Port(name="output", direction="power"),
        Port(name="gnd", direction="power"),
        Port(name="power_good", direction="output"),
    ),
    internal_nets=("switch_node",),
    parts=tuple(_part("power", *part) for part in (
        ("converter", "U", BUCK, BUCK),
        ("inductor", "L", "FXL0630-2R2-M", "2.2uH"),
        ("input_cap", "C", "CL21A106KAYNNNE", "10uF"),
        ("output_cap", "C", "EMK316BB7226ML-T", "22uF"),
    )),
    pins=(
        *_pins("converter", ("gnd", "input", "input", "gnd", "gnd",
                              "output", "switch_node", "power_good", "gnd")),
        *_pins("inductor", ("switch_node", "output")),
        *_pins("input_cap", ("input", "gnd")),
        *_pins("output_cap", ("output", "gnd")),
    ),
    placement_constraints=(
        Placement(kind="power_loop", role="converter", parameters={"minimize_loop_area": True}),
        _bypass("input_cap", "converter", "2", "1"),
        _bypass("output_cap", "converter", "6", "4"),
        Placement(kind="owned_pin_local", role="inductor", parameters={
            "anchor_role": "converter", "owner_pin": "7", "member_pin": "1",
            "max_mm": 3.5, "max_route_length_mm": 5.0, "min_route_width_mm": 0.35,
        }),
    ),
    electrical_assertions=(
        Assertion(code="usb_bench_buck_envelope", message=(
            "4.6–5.25 V at buck VIN after switch drop, dedicated current-limited 5 V supply, no PD/high voltage, "
            "no alternate power. 600 mA 3.3 V design envelope, derated below the TI 1 A IC. "
            "At 75% assumed efficiency, 3.399 V and 600 mA imply 0.68 W and a 42 °C "
            "rise with the JEDEC 61.8 °C/W model. These are design targets, not characterized "
            "minima or an as-built thermal rating. Ground pins 1/4, FB and exposed pad 9; "
            "use the solid exposed-pad land, ground plane and manufacturer short-loop layout. "
            "Fan ground vias outside the solderable pad; do not use open vias under the stencil. "
            "Route VOS directly to the output capacitor away from SW. Check bias-dependent "
            "capacitance, short-loop layout, load-step stability and maximum temperature in hardware."
        )),
    ),
    source_documents=(
        _source(BUCK, "SLVSAM2E", "Figure 6", "Tables 2–4", "§11", "DSG0008A land pattern"),
        _source("FXL0630-2R2-M", "FXL series", "FXL0630 land pattern", "FXL0630-2R2-M electrical row"),
        _source("EMK316BB7226ML-T", "current", "Rated voltage", "DC bias characteristics"),
    ),
)

# Actual module pads from Espressif v1.8 §3, straps §4 and peripheral schematic §9.
# GPIO4 is a status output; GPIO5 and GPIO6 are independent open-drain lines.
_BASE = ESP32_S3_WROOM_1_MINIMAL
_UART_USAGE = (
    "Six-pin ROM UART: 3.3 V sense ONLY, GND, target TX through 499 ohms, "
    "target RX, EN and GPIO0. Use powered 3.3 V UART with common return, "
    "TX/RX crossed. No programmer drive into an unpowered board and no "
    "power through the header. Hold BOOT while pulsing RESET for the ROM loader."
)
_CORE_ORDERS = {
    "bulk_decoupling": "GRM188R60J226MEA0D",
    "en_capacitor": "CL05A105KA5NQNC",
    "en_pullup": "0603WAF1002T5E",
    "boot_pullup": "0603WAF1002T5E",
}
_extra = (
    ("jtag_strap", "R", "0603WAF1002T5E", "10k"),
    ("download_strap", "R", "0603WAF1002T5E", "10k"),
    ("sensor", "U", "BME280", "BME280"),
    ("sensor_vdd", "C", "CL10B104KO8NNNC", "100nF"),
    ("sensor_vddio", "C", "CL10B104KO8NNNC", "100nF"),
    ("sda_pull", "R", "RC0603FR-075K1L", "5.1k"),
    ("scl_pull", "R", "RC0603FR-075K1L", "5.1k"),
    ("indicator", "D", "LTST-C190KGKT", "Green status LED"),
    ("led_limit", "R", "AC0603FR-071KL", "1k"),
)

ESP32_S3_ENV_UART = _BASE.model_copy(update={
    "recipe": "esp32-s3-wroom-1-environment-uart@1",
    "family": "esp32-s3-wroom-1-environment-uart",
    # The shared order remains the base recipe's exact selector. This qualified
    # construction is selected by its explicit family and contains that order.
    "exact_part": None,
    "protected_aliases": (),
    "identity_aliases": (),
    "parameter_defaults": {},
    "allowed_parameters": {},
    "ports": (
        *(p for p in _BASE.ports if p.name in {"vdd", "gnd"}),
        Port(name="enable_hold", direction="input"),
    ),
    "supply_current_reservations_a": {"vdd": 0.51},
    "internal_nets": ("boot", "uart_tx_raw", "uart_tx", "uart_rx", "jtag", "download",
                      "sda", "scl", "led_gpio", "led"),
    "parts": (
        *(_part("mcu", p.role, p.reference_prefix, _CORE_ORDERS[p.role], p.value)
          if p.role in _CORE_ORDERS else p for p in _BASE.parts),
        *(group.model_copy(update={"sourcing_note": _UART_USAGE})
          if group.role == "program_header" else group
          for group in _esp_uart_programming(_esp_uart_series("499R", "RC0603FR-07499RL"))),
        *(_part("mcu", *part) for part in _extra),
    ),
    "pins": (
        *(p.model_copy(update={"net": "enable_hold"}) if p.net == "en" else p for p in _BASE.pins),
        *(p.model_copy(update={"net": "enable_hold"}) if p.net == "en" else p
          for p in _esp_uart_programming_pins("37", "36")),
        *(Pin(role="mcu", pin=pin, net=net) for pin, net in (
            ("4", "led_gpio"), ("5", "sda"), ("6", "scl"), ("15", "jtag"), ("16", "download"),
        )),
        *_pins("jtag_strap", ("jtag", "gnd")),
        *_pins("download_strap", ("download", "gnd")),
        *_pins("sensor", ("gnd", "vdd", "sda", "scl", "gnd", "vdd", "gnd", "vdd")),
        *_pins("sensor_vdd", ("vdd", "gnd")),
        *_pins("sensor_vddio", ("vdd", "gnd")),
        *_pins("sda_pull", ("vdd", "sda")),
        *_pins("scl_pull", ("vdd", "scl")),
        *_pins("indicator", ("gnd", "led")),
        *_pins("led_limit", ("led_gpio", "led")),
    ),
    "no_connects": (*_BASE.no_connects, NC(role="mcu", pin="13"), NC(role="mcu", pin="14")),
    "allocatable_pins": tuple(p for p in _BASE.allocatable_pins
                              if p.pin not in {"4", "5", "6", "15", "16"}),
    "placement_constraints": (
        *(p for p in _BASE.placement_constraints if p.kind != "usb_differential_pair"),
        _bypass("sensor_vdd", "sensor", "8", "7"),
        _bypass("sensor_vddio", "sensor", "6", "1"),
    ),
    "electrical_assertions": (
        *(a for a in _BASE.electrical_assertions if a.code != "mcu_programming_access"),
        Assertion(code="esp32_env_rom_uart", message=(
            f"{_UART_USAGE} GPIO46 and GPIO3 have independent low straps. Leave "
            "GPIO45 on its internal default. Buck open-drain power good holds EN low; 10 kΩ/1 µF "
            "delays release. Verify EN low for at least 50 µs after supply stability and reset duration."
        )),
        Assertion(code="esp32_env_i2c_led", message=(
            "Bosch Fig. 17: CSB high, SDO low, address 0x76, local 100 nF at each supply. Use GPIO5 "
            "SDA and GPIO6 SCL open drain, 100 kHz maximum and ≤100 pF; 5.1 kΩ ±1% gives "
            "approximately 437 ns rise time at 100 pF (1 µs budget). Green LED is active high from "
            "GPIO4 at no more than 3.64 mA even neglecting forward drop. Keep the sensor vent open "
            "and thermally separate it from converter, module and LED."
        )),
    ),
    "source_documents": (
        *_BASE.source_documents,
        _source("BME280", "BST-BME280-DS001-24", "§5.1", "§6.2", "Figure 17"),
        _source("68000-406HLF", "DC", "BERGSTIK II six-position land pattern"),
    ),
})
