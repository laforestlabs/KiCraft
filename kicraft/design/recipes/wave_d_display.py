"""Production display and external-LED circuit recipes.

Defaults are intentionally finite: one common-cathode CC56-12EWA module
is driven by one MAX7219; the matrix interface serves A–D HUB75 panels.
Firmware scan rate, optical brightness, external-strip current,
and heatsink performance remain board-integration/physical-validation concerns.
"""
from __future__ import annotations

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

from .wave_c_interfaces import HUB75_SN74HCT245_INTERFACE, _JSM_HCT245_DATASHEET, _interface_cap

_R = ("Device:R", "Resistor_SMD:R_0603_1608Metric")


def _part(role: str, prefix: str, value: str, symbol: str, footprint: str, *, quantity: int = 1, mpn: str | None = None, datasheet: str | None = None) -> Group:
    return Group(role=role, reference_prefix=prefix, value=value, symbol=symbol, footprint=footprint, sheet_role="interface", quantity=quantity, mpn=mpn, datasheet=datasheet)


def _recipe(*, recipe: str, family: str, exact: str, ports: tuple[Port, ...], internal: tuple[str, ...], parts: tuple[Group, ...], pins: tuple[Pin, ...], source: Source, assertions: tuple[Assertion, ...], no_connects: tuple[NoConnect, ...] = (), parameters: dict | None = None, allowed: dict | None = None, aliases: tuple[str, ...] = (), default: bool = False) -> RecipeDefinition:
    return RecipeDefinition(recipe=recipe, family=family, exact_part=exact, default_for_family=default, maturity="production", protected_aliases=(family, exact, *aliases), identity_aliases=(exact, *aliases), required_sheet_roles=("interface",), parameter_defaults=parameters or {}, allowed_parameters=allowed or {}, ports=ports, internal_nets=internal, parts=parts, pins=pins, no_connects=no_connects, electrical_assertions=assertions, source_documents=(source,))


# A board-side three-contact connector is deliberately used here rather than an
# onboard WS2812: the external strip is the requested load.  The finite default
# is translated through a 5 V SN74HCT245 with a 330 ohm source resistor
# and local shifter bypass. The host separately budgets and protects the strip.
_STRIP_POWER_AND_SEQUENCE = (
    "Budget 0.25 A maximum strip draw plus 0.02 A for the buffer. Provide branch "
    "current limiting, reverse-polarity and cable transient protection as needed, "
    "and 500–1000 uF rated at least 10 V at the strip power-entry terminals; "
    "qualify source inrush with that bulk. Connect ground first and remove it last. "
    "Keep DATA low or high-impedance until both 5 V rails are stable; do not drive "
    "either unpowered end. Use the actual strip revision's timings and check pulses "
    "at DIN with the intended cable and return. The connector current rating is not a strip rating."
)
WS2812_EXTERNAL_STRIP = _recipe(
    recipe="ws2812-external-strip-interface@2", family="ws2812-external-strip",
    exact="WS2812-EXTERNAL-STRIP",
    aliases=("WS2812 addressable LED strip",),
    parameters={"external_load_current_a": 0.25},
    allowed={"external_load_current_a": (0.25,)},
    ports=(Port(name="vdd_5v", direction="power", supply_voltage_range_v=(4.75, 5.25)), Port(name="gnd", direction="power"), Port(name="data_in", direction="input")),
    internal=("data_shifted", "data_series"),
    parts=(
        _part("connector", "J", "WJ126V-5.0-3P", "screw-terminal-5mm-3p:WJ126V-5.0-3P", "screw-terminal-5mm-3p:CONN-TH_3P-P5.00_WJ126V-5.0-3P", mpn="WJ126V-5.0-03P-14-00A"),
        _part("level_shifter", "U", "SN74HCT245PWR-JSM", "sn74hct245:SN74HCT245PWR-JSM", "sn74hct245:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL", mpn="SN74HCT245PWR-JSM", datasheet=_JSM_HCT245_DATASHEET),
        _part("series_resistor", "R", "330R", *_R, mpn="RC0603FR-07330RL"),
        _interface_cap("decoupling", "100nF 16V X7R"),
        _part("input_pulldown", "R", "100k", *_R, mpn="RC0603FR-07100KL"),
    ),
    pins=(
        Pin(role="connector", pin="1", net="vdd_5v"), Pin(role="connector", pin="2", net="data_series"), Pin(role="connector", pin="3", net="gnd"),
        Pin(role="level_shifter", pin="20", net="vdd_5v"), Pin(role="level_shifter", pin="10", net="gnd"), Pin(role="level_shifter", pin="1", net="vdd_5v"), Pin(role="level_shifter", pin="19", net="gnd"), Pin(role="level_shifter", pin="2", net="data_in"), Pin(role="level_shifter", pin="18", net="data_shifted"),
        *(Pin(role="level_shifter", pin=str(pin), net="gnd") for pin in range(3, 10)),
        Pin(role="series_resistor", pin="1", net="data_shifted"), Pin(role="series_resistor", pin="2", net="data_series"), Pin(role="decoupling", pin="1", net="vdd_5v"), Pin(role="decoupling", pin="2", net="gnd"),
        Pin(role="input_pulldown", pin="1", net="data_in"), Pin(role="input_pulldown", pin="2", net="gnd"),
    ),
    no_connects=tuple(NoConnect(role="level_shifter", pin=str(pin)) for pin in range(11, 18)),
    source=Source(url="https://datasheet.lcsc.com/datasheet/pdf/bc8264a6d62c958a89e25ec8cc82b690.pdf?productCode=C2761795", title="Worldsemi WS2812B V5", revision="V5", reviewed_date="2026-10-11", sections=("Typical Application Circuit", "Cascade Method", "Electrical Characteristics")),
    assertions=(
        Assertion(code="ws2812_external_strip_output",
                  message="J1.1 = 5 V, J1.2 = strip DIN, J1.3 = GND. Use the marked terminal order and supplier wire/torque limits."),
        Assertion(code="ws2812_strip_power_and_sequence", message=_STRIP_POWER_AND_SEQUENCE),
    ),
    default=True,
).model_copy(update={
    "external_interface_protocols": ("ws2812", "addressable-led-string-unspecified"),
    "placement_constraints": (
        Placement(kind="owned_pin_local", role="decoupling", parameters={
            "anchor_role": "level_shifter", "owner_pin": "20", "member_pin": "1",
            "max_mm": 3.0, "max_route_length_mm": 6.0, "min_route_width_mm": 0.2,
            "plane_owner_pin": "10", "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }),
    ),
    # Buffer allocation only; account separately for the external strip load.
    "supply_current_reservations_a": {"vdd_5v": 0.02},
})

# The original screw-terminal construction remains available for existing designs.
# This distinct reviewed variant exposes the same buffered path on a purchased
# three-position 2.54 mm header, rated 3 A per contact by its reviewed catalog.
WS2812_EXTERNAL_STRIP_HEADER = WS2812_EXTERNAL_STRIP.model_copy(update={
    "recipe": "ws2812-external-strip-header-interface@2",
    "family": "ws2812-external-strip-header",
    "exact_part": "WS2812-EXTERNAL-STRIP-HEADER",
    "default_for_family": True,
    "protected_aliases": ("ws2812-external-strip-header", "WS2812-EXTERNAL-STRIP-HEADER"),
    "identity_aliases": ("WS2812-EXTERNAL-STRIP-HEADER",),
    "parts": (
        _part("connector", "J", "2.54-1*3p针", "Connector_Generic:Conn_01x03",
              "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
              mpn="2.54-1*3p针"),
        *WS2812_EXTERNAL_STRIP.parts[1:],
    ),
    "electrical_assertions": (
        Assertion(code="ws2812_external_strip_output",
                  message="J1.1 = 5 V, J1.2 = strip DIN, J1.3 = GND. This unkeyed connector can reverse 5 V and GND. Polarize the mating harness or prevent reversal mechanically; verify the cable against the board pin labels before energizing."),
        Assertion(code="ws2812_strip_power_and_sequence", message=_STRIP_POWER_AND_SEQUENCE),
    ),
})


# AL8860 typical buck loop: VIN -> 0.100 ohm sense resistor -> LED anode ->
# LED cathode -> inductor -> SW.  The sense resistor yields 1.0 A nominal.
# LED pad 3 is the emitter thermal pad/cathode land and shares that copper.
POWER_LED_AL8860 = _recipe(
    recipe="al8860-3w-power-led@2", family="3w-power-led", exact="AL8860-3W-POWER-LED",
    aliases=("3 W power LED",),
    ports=(Port(name="vin", direction="power", supply_voltage_range_v=(9.0, 12.0)), Port(name="gnd", direction="power"), Port(name="enable", direction="input")),
    internal=("led_cathode", "switch", "set"),
    parts=(
        _part("driver", "U", "AL8860MP-13", "al8860:AL8860MP-13", "al8860:MSOP-8_L3.0-W3.0-P0.65-LS4.9-BL-EP1.8", mpn="AL8860MP-13"),
        _part("emitter", "D", "JNJ-LTJW0115W120/63MIL/6500-7000K", "jnj-ltjw0115w120-63mil-6500-7000k:JNJ-LTJW0115W120_63MIL_6500-7000K", "jnj-ltjw0115w120-63mil-6500-7000k:LED-SMD_3P-L3.5-W3.5-RD-C", mpn="JNJ-LTJW0115W120/63MIL/6500-7000K"),
        _part("inductor", "L", "47uH XAL7070-473MEC", "Device:L", "xal7070:XAL7070-472MEC", mpn="XAL7070-473MEC",
              datasheet="https://www.coilcraft.com/getmedia/1ba55433-bcc8-4838-9b21-382f497e12e0/xal7070.pdf"),
        _part("catch_diode", "D", "B340A-13-F 40V 3A", "Device:D_Schottky", "Diode_SMD:D_SMA", mpn="B340A-13-F",
              datasheet="https://www.diodes.com/assets/Datasheets/B340A.pdf"),
        _part("sense", "R", "0.1R 1%", "Device:R", "Resistor_SMD:R_2512_6332Metric", mpn="RL2512FK-070R1L"),
        _part("input_bulk", "C", "22uF 25V X7R", "Device:C", "Capacitor_SMD:C_1210_3225Metric",
              mpn="GRM32ER71E226KE15L", quantity=2),
        _interface_cap("decoupling", "100nF 25V X7R"),
    ),
    pins=(
        Pin(role="driver", pin="1", net="set"), Pin(role="driver", pin="2", net="gnd"), Pin(role="driver", pin="3", net="gnd"), Pin(role="driver", pin="4", net="enable"), Pin(role="driver", pin="5", net="switch"), Pin(role="driver", pin="6", net="switch"), Pin(role="driver", pin="8", net="vin"), Pin(role="driver", pin="9", net="gnd"),
        Pin(role="emitter", pin="1", net="led_cathode"), Pin(role="emitter", pin="2", net="set"), Pin(role="emitter", pin="3", net="led_cathode"), Pin(role="inductor", pin="1", net="led_cathode"), Pin(role="inductor", pin="2", net="switch"), Pin(role="catch_diode", pin="1", net="vin"), Pin(role="catch_diode", pin="2", net="switch"), Pin(role="sense", pin="1", net="vin"), Pin(role="sense", pin="2", net="set"),
        *(Pin(role="input_bulk", index=i, pin=pin, net=net) for i in range(2)
          for pin, net in (("1", "vin"), ("2", "gnd"))),
        Pin(role="decoupling", pin="1", net="vin"), Pin(role="decoupling", pin="2", net="gnd"),
    ),
    no_connects=(NoConnect(role="driver", pin="7"),),
    source=Source(url="https://www.diodes.com/datasheet/download/AL8860.pdf", title="Diodes AL8860", revision="current", reviewed_date="2026-10-11", sections=("Typical Application Circuit", "Current Setting", "Thermal Considerations")),
    assertions=(
        Assertion(code="power_led_constant_current",
                  message="9–12 V regulated at the board; suppress plug-in surges upstream. R1 gives 1.0 A nominal (approximately 0.95–1.05 A including sense and resistor tolerances). Use separate VIN and SET pickups at the R1 pads; return catch-diode and LED power separately. Use full-scale 2.5–5.0 V CTRL or an open drain to turn off below 0.2 V; never connect CTRL to VIN. Keep at least 10 uF effective local input ceramic at high line, including all bias, tolerance and temperature losses."),
        Assertion(code="power_led_thermal_interface",
                  message="D1's cathode-connected thermal land is brought to back copper by off-pad plated vias. Couple the exposed backside spreader to an external heatsink with electrically insulating thermal interface material; it is not ground. Do not operate at 1 A without the heatsink. Design the complete junction-to-ambient path below (105 °C minus worst ambient) / 4.2 W; qualify junction temperature, switch ringing and current at hot/cold LED voltage and both input limits."),
    ), default=True,
).model_copy(update={
    "supply_current_reservations_a": {"vin": 0.8},
    "placement_constraints": (
        Placement(kind="thermal_current_path", role="driver", parameters={
            "independent_review_required": True, "copper_area_required": True,
        }),
        *(Placement(kind="owned_pin_local", role=role, parameters={
            "anchor_role": "driver", "owner_pin": "8", "member_pin": "1", "member_index": 0,
            "max_mm": 3.0, "plane_owner_pin": "3", "plane_member_pin": "2",
            "plane_net": "gnd", "max_plane_via_mm": 3.0,
        }) for role in ("decoupling", "input_bulk")),
    ),
})


_SEGMENTS = (("A", "14"), ("B", "16"), ("C", "20"), ("D", "23"), ("E", "21"), ("F", "15"), ("G", "17"), ("DP", "22"))
# CC56-12EWA: shared segment anodes A..G, DP and four independent cathodes.
_DISPLAY_SEGMENTS = ("11", "7", "4", "2", "1", "10", "5", "3")
_DISPLAY_CATHODES = ("12", "9", "8", "6")
MAX7219_FOUR_DIGIT = _recipe(
    recipe="max7219-four-digit-seven-segment@3", family="four-digit-seven-segment", exact="MAX7219-4DIGIT-CC",
    aliases=("4-digit 7-segment display",),
    ports=(Port(name="vdd_5v", direction="power", supply_voltage_range_v=(4.75, 5.25)), Port(name="gnd", direction="power"), Port(name="din", direction="input"), Port(name="clk", direction="input"), Port(name="load", direction="input"), Port(name="dout", direction="output", required=False)),
    internal=tuple([f"seg_{name.lower()}" for name, _ in _SEGMENTS] + [f"digit_{n}" for n in range(4)] + ["iset", "serial_din", "serial_clk", "serial_load"]),
    parts=(
        _part("driver", "U", "MAX7219CWG+", "Driver_LED:MAX7219", "Package_SO:SOIC-24W_7.5x15.4mm_P1.27mm", mpn="MAX7219CWG+"),
        _part("level_shifter", "U", "SN74HCT245PWR-JSM", "sn74hct245:SN74HCT245PWR-JSM", "sn74hct245:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL", mpn="SN74HCT245PWR-JSM"),
        _part("display", "DS", "CC56-12EWA", "Display_Character:CC56-12EWA", "Display_7Segment:CA56-12EWA", mpn="CC56-12EWA"),
        _part("iset", "R", "27k 1%", *_R, mpn="RC0603FR-0727KL"),
        _interface_cap("decoupling", "100nF 16V X7R"),
        _part("bulk", "C", "10uF 16V electrolytic", "Device:C_Polarized",
              "Capacitor_SMD:CP_Elec_4x5.8", mpn="EEEFK1C100R",
              datasheet="https://industrial.panasonic.com/ww/products/pt/aluminum-cap-smd/models/EEEFK1C100R"),
        _interface_cap("shifter_decoupling", "100nF 16V X7R"),
        _part("input_pulldown", "R", "100k", *_R, mpn="RC0603FR-07100KL", quantity=3),
    ),
    pins=(
        Pin(role="driver", pin="1", net="serial_din"), Pin(role="driver", pin="2", net="digit_0"), Pin(role="driver", pin="4", net="gnd"), Pin(role="driver", pin="6", net="digit_2"), Pin(role="driver", pin="7", net="digit_3"), Pin(role="driver", pin="9", net="gnd"), Pin(role="driver", pin="11", net="digit_1"), Pin(role="driver", pin="12", net="serial_load"), Pin(role="driver", pin="13", net="serial_clk"), Pin(role="driver", pin="14", net="seg_a"), Pin(role="driver", pin="15", net="seg_f"), Pin(role="driver", pin="16", net="seg_b"), Pin(role="driver", pin="17", net="seg_g"), Pin(role="driver", pin="18", net="iset"), Pin(role="driver", pin="19", net="vdd_5v"), Pin(role="driver", pin="20", net="seg_c"), Pin(role="driver", pin="21", net="seg_e"), Pin(role="driver", pin="22", net="seg_dp"), Pin(role="driver", pin="23", net="seg_d"), Pin(role="driver", pin="24", net="dout"),
        Pin(role="level_shifter", pin="20", net="vdd_5v"), Pin(role="level_shifter", pin="10", net="gnd"), Pin(role="level_shifter", pin="1", net="vdd_5v"), Pin(role="level_shifter", pin="19", net="gnd"), Pin(role="level_shifter", pin="2", net="din"), Pin(role="level_shifter", pin="18", net="serial_din"), Pin(role="level_shifter", pin="3", net="clk"), Pin(role="level_shifter", pin="17", net="serial_clk"), Pin(role="level_shifter", pin="4", net="load"), Pin(role="level_shifter", pin="16", net="serial_load"),
        *(Pin(role="level_shifter", pin=str(pin), net="gnd") for pin in range(5, 10)),
        *(Pin(role="display", pin=pin, net=f"seg_{segment.lower()}")
          for (segment, _), pin in zip(_SEGMENTS, _DISPLAY_SEGMENTS, strict=True)),
        *(Pin(role="display", pin=pin, net=f"digit_{i}") for i, pin in enumerate(_DISPLAY_CATHODES)),
        Pin(role="iset", pin="1", net="vdd_5v"), Pin(role="iset", pin="2", net="iset"),
        *(Pin(role=role, pin=pin, net=net) for role in ("decoupling", "bulk", "shifter_decoupling")
          for pin, net in (("1", "vdd_5v"), ("2", "gnd"))),
        *(Pin(role="input_pulldown", index=i, pin=pin, net=net) for i, name in enumerate(("din", "clk", "load"))
          for pin, net in (("1", name), ("2", "gnd"))),
    ),
    no_connects=(
        NoConnect(role="driver", pin="3"), NoConnect(role="driver", pin="5"),
        NoConnect(role="driver", pin="8"), NoConnect(role="driver", pin="10"),
        *(NoConnect(role="level_shifter", pin=str(pin)) for pin in range(11, 16)),
    ),
    source=Source(url="https://www.analog.com/media/en/technical-documentation/data-sheets/max7219-max7221.pdf", title="Analog Devices MAX7219/MAX7221", revision="Rev 6", reviewed_date="2026-12-14", sections=("Pin Configuration", "Serial Interface", "Selecting RSET Resistor", "Typical Application Circuit")),
    assertions=(
        Assertion(code="four_distinct_digit_channels", message="DIG0–DIG3 drive CC1–CC4 on one common-cathode CC56-12EWA. Set scan limit to 3, configure decode, clear display test and start at low intensity before leaving shutdown. Use 1 MHz or slower initially and validate setup and timing before any increase. DOUT is in the 5 V domain."),
        Assertion(code="display_power_and_assembly", message="Allow 0.25 A at 5 V for a full pattern including decimal points. 27k gives roughly 20–22 mA peak per segment at nominal conditions, not a guaranteed LED current. Check hot display current derating, driver temperature, reverse-bias margin and supply transients. Use selective or hand soldering for the module, or keep its body at least 5 mm from board edges for Kingbright's wave solder process."),
    ), default=True,
).model_copy(update={
    "supply_current_reservations_a": {"vdd_5v": 0.25},
    "placement_constraints": tuple(
        Placement(kind="owned_pin_local", role=role, parameters={
            "anchor_role": anchor, "owner_pin": power_pin, "member_pin": "1", "max_mm": 3.0,
            "plane_owner_pin": ground_pin, "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }) for role, anchor, power_pin, ground_pin in (
            ("decoupling", "driver", "19", "9"), ("bulk", "driver", "19", "9"),
            ("shifter_decoupling", "level_shifter", "20", "10"),
        )
    ),
})

# The unspecified matrix family uses the same reset-blanked A–D interface.
LED_MATRIX_HUB75 = HUB75_SN74HCT245_INTERFACE.model_copy(update={
    "recipe": "led-matrix-hub75-interface@2",
    "family": "led-matrix",
    "exact_part": "HUB75-LED-MATRIX",
    "default_for_family": True,
    "protected_aliases": ("led-matrix", "HUB75-LED-MATRIX", "LED matrix"),
    "identity_aliases": ("HUB75-LED-MATRIX",),
    # Keep the dedicated HUB75 recipe the unique protocol-based selection.
    "external_interface_protocols": (),
})

def expand_max7219_four_digit(resolved):
    """Do not leave a physical serial-output pin on an invented net."""
    from .registry import expand_static_definition

    definition = MAX7219_FOUR_DIGIT
    if "dout" not in resolved.selection.port_bindings:
        definition = definition.model_copy(
            update={
                "pins": tuple(
                    pin for pin in definition.pins
                    if not (pin.role == "driver" and pin.pin == "24")
                ),
                "no_connects": (
                    *definition.no_connects,
                    NoConnect(role="driver", pin="24"),
                ),
            }
        )
    return expand_static_definition(definition, resolved)


WAVE_D_DISPLAY_RECIPES = (
    WS2812_EXTERNAL_STRIP, WS2812_EXTERNAL_STRIP_HEADER,
    POWER_LED_AL8860, MAX7219_FOUR_DIGIT, LED_MATRIX_HUB75,
)
