"""Current-advertised 5 V USB-C entry and switched 1 A external LED output."""

from ..part_identity import reviewed_part
from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NC,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

ENTRY_PROFILE = "type-c-rp-1p5a-or-3a"
LED_PROFILE = "external-single-led-low-vf-1a"
TERMINAL = "WJ126V-5.0-02P-14-00A"


def _part(role, prefix, mpn, value=None, *, sheet_role="main"):
    part = reviewed_part(mpn)
    if not part or not part.is_portable_candidate or not part.lcsc:
        raise ValueError(f"Missing exact electrical assets for {mpn}")
    return Group(role=role, reference_prefix=prefix, value=value or mpn,
                 symbol=part.symbol, footprint=part.footprint, mpn=mpn,
                 sheet_role=sheet_role, datasheet=part.manufacturer_sources[0],
                 sourcing_note=f"LCSC {part.lcsc}")


def _source(mpn, title, revision, *sections):
    return Source(url=reviewed_part(mpn).manufacturer_sources[0], title=title,
                  revision=revision, reviewed_date="2026-12-15", sections=sections)


def _pins(role, contacts):
    return tuple(Pin(role=role, pin=str(pin), net=net) for pin, net in contacts)


def _passive_pins(role, positive, negative):
    return _pins(role, ((1, positive), (2, negative)))


def _bypass(role, owner, supply_pin, supply_net):
    return Placement(kind="owned_bypass", role=role, parameters={
        "anchor_role": owner, "anchor_power_pin": str(supply_pin), "power_net": supply_net,
        "ground_net": "gnd", "max_mm": 3.0,
    })


def _reservoir(role, owner, supply_pin, return_pin, max_mm):
    # A 1210 reservoir spans the width of the regulator. Keep its positive
    # land local and require a verified plane return at both ends of the loop.
    return Placement(kind="owned_pin_local", role=role, parameters={
        "anchor_role": owner, "owner_pin": supply_pin, "member_pin": "1", "max_mm": max_mm,
        "plane_owner_pin": return_pin, "plane_member_pin": "2", "plane_net": "gnd",
        "max_plane_via_mm": 2.0,
    })


# The FUSB303B's OUT1 is high-impedance at default current or unattached. A
# P-channel FET with a gate-source pull-up and an EN pull-down therefore has
# no turn-on path until OUT1 actually sinks. Bulk is behind the eFuse, not on
# raw VBUS. The detector and the eFuse sense the unchanged connector voltage.
_ENTRY_IC = (
    ("detector", ((1, "cc1"), (2, "cc2"), (3, "sink_strap"), (4, "raw"),
                  (7, "grant_n"), (10, "gnd"), (11, "gnd"), (12, "logic"))),
    ("bias", ((1, "raw"), (2, "gnd"), (5, "logic"))),
    ("gate", ((1, "grant_n"), (2, "logic"), (3, "enable"))),
    ("efuse", ((1, "enable"), (2, "ovlo"), (3, "pg"), (4, "pgth"), (5, "raw"),
               (6, "vout"), (7, "slew"), (8, "gnd"), (9, "limit"), (10, "timer"))),
    ("buffer", ((2, "pg"), (3, "gnd"), (4, "power_good"), (5, "logic"))),
)
_ENTRY_PASSIVES = (
    ("sink_strap", "R", "RC0603FR-07887KL", "887k 1%", "sink_strap", "gnd"),
    ("gate_pullup", "R", "RC0603FR-0710KL", "10k 1%", "grant_n", "logic"),
    ("enable_pulldown", "R", "RC0603FR-0710KL", "10k 1%", "enable", "gnd"),
    ("ov_top", "R", "RC0603FR-0737K4L", "37.4k 1%", "raw", "ovlo"),
    ("ov_bottom", "R", "RC0603FR-0710KL", "10k 1%", "ovlo", "gnd"),
    ("pg_top", "R", "RC0603FR-0729K4L", "29.4k 1%", "vout", "pgth"),
    ("pg_bottom", "R", "RC0603FR-0710KL", "10k 1%", "pgth", "gnd"),
    ("pg_pullup", "R", "RC0603FR-0710KL", "10k 1%", "logic", "pg"),
    ("limit", "R", "RC0603FR-072K67L", "2.67k 1%", "limit", "gnd"),
    ("slew", "C", "GRM1885C1H472JA01D", "4.7nF 50V C0G", "slew", "gnd"),
    ("timer", "C", "GRM1885C1H472JA01D", "4.7nF 50V C0G", "timer", "gnd"),
    ("bias_in", "C", "GRM31CR71H225KA88L", "2.2uF 50V X7R", "raw", "gnd"),
    ("efuse_in", "C", "GRM188R71H104KA93D", "100nF 50V X7R", "raw", "gnd"),
    ("bias_out", "C", "CGA6P3X7R1E226MT000N", "22uF 25V X7R", "logic", "gnd"),
    ("detector_bypass", "C", "GRM188R71H104KA93D", "100nF 50V X7R", "logic", "gnd"),
    ("buffer_bypass", "C", "GRM188R71H104KA93D", "100nF 50V X7R", "logic", "gnd"),
)

CURRENT_GRANTED_USB_C = RecipeDefinition(
    recipe="usb-c-rp-gated-5v-source@2", family="usb-c-current-granted-power-input",
    exact_part="USB-C-RP-GATED-5V", maturity="production", required_sheet_roles=("main",),
    parameter_defaults={"operating_profile": None},
    allowed_parameters={"operating_profile": (ENTRY_PROFILE,)},
    rated_output_current_a=1.0,
    ports=(Port(name="vout", direction="power"), Port(name="gnd", direction="power"),
           Port(name="logic", direction="power"), Port(name="power_good", direction="output")),
    internal_nets=("raw", "cc1", "cc2", "sink_strap", "grant_n", "enable", "ovlo",
                   "pg", "pgth", "slew", "limit", "timer"),
    parts=(
        _part("receptacle", "J", "TYPE-C-31-M-12"),
        _part("detector", "U", "FUSB303BTMX"),
        _part("bias", "U", "TPS70933DBVR"),
        _part("gate", "Q", "AO3401A"),
        _part("efuse", "U", "TPS259474LRPWR"),
        _part("buffer", "U", "SN74LVC1G17DCKR"),
        *(_part(role, prefix, mpn, value) for role, prefix, mpn, value, _, _ in _ENTRY_PASSIVES),
    ),
    pins=(
        *_pins("receptacle", (("A4B9", "raw"), ("B4A9", "raw"), ("A5", "cc1"), ("B5", "cc2"),
                               ("A1B12", "gnd"), ("B1A12", "gnd"),
                               *((pin, "gnd") for pin in (1, 2, 3, 4)))),
        *(pin for role, contacts in _ENTRY_IC for pin in _pins(role, contacts)),
        *(pin for role, _, _, _, a, b in _ENTRY_PASSIVES for pin in _passive_pins(role, a, b)),
    ),
    no_connects=tuple(NC(role=role, pin=pin) for role, pins in (
        ("receptacle", ("A6", "A7", "A8", "B6", "B7", "B8")),
        ("detector", ("5", "6", "8", "9")), ("bias", ("3", "4")), ("buffer", ("1",)),
    ) for pin in pins),
    placement_constraints=(
        _bypass("efuse_in", "efuse", 5, "raw"), _bypass("bias_in", "bias", 1, "raw"),
        _reservoir("bias_out", "bias", "5", "2", 3.0), _bypass("detector_bypass", "detector", 12, "logic"),
        _bypass("buffer_bypass", "buffer", 5, "logic"),
    ),
    source_documents=(
        _source("FUSB303BTMX", "onsemi FUSB303B/D", "3", "Fig. 2", "Tables 1, 4–6, 9", "Case 722AG"),
        _source("TPS259474LRPWR", "TI TPS25947", "SLVSFC9C", "Tables 4-1 and 6.5", "7.3.3", "7.3.5", "7.3.11", "RPW0010A"),
        _source("TPS70933DBVR", "TI TPS709", "SBVS186H", "Tables 5-1 and 6.3", "8.1.1", "DBV0005A"),
        _source("SN74LVC1G17DCKR", "TI SN74LVC1G17", "current", "Pin functions and switching thresholds", "DCK0005A"),
    ),
    electrical_assertions=(
        Assertion(code="usb_c_rp_grant", message=(
            "Both CC contacts go directly to the FUSB303B; no external Rd, PD messaging or USB data. "
            "PORT is strapped low through 887 kΩ and ADDR/ORIENT is open for hardware sink GPIO mode. "
            "Only attached 1.5 A or 3 A Rp pulls OUT1 low to enable the eFuse. Unattached, default "
            "advertisement and loss of Rp leave EN pulled down and the 44 µF load bulk isolated. "
            "The 3.3 V bias alone remains powered; allow less than 10 mA settled housekeeping. "
            "Verify attach, downgrade and disconnect with both cable orientations and with USB-A-to-C.")),
        Assertion(code="usb_c_vbus_window", message=(
            "Regulate only from 4.95–5.25 V measured loaded at the receptacle. The 37.4k/10k "
            "OVLO divider gives about 5.5–5.9 V rising cutoff and 5.0–5.4 V recovery; unplug if a "
            "source remains above the actual recovery threshold. This is cutoff, not a VBUS clamp. "
            "The raw side does not request elevated voltage; steady 9–20 V on VBUS alone is isolated "
            "from the LED load if raw excursions stay within 0–22 V. No arbitrary hot-plug, IEC ESD, "
            "or fault-rating claim; verify actual source ringing and limit the stated raw excursion.")),
        Assertion(code="usb_c_led_switch_startup", message=(
            "4.7 nF dVdt gives a typical 0.426 V/ms rising slew and about 23 mA bulk inrush for "
            "53 µF. The nominal 2.67 kΩ ILM circuit-breaker threshold is 1.25 A; 4.7 nF ITIMER "
            "blanks approximately 4 ms typical before latch-off. It is neither a pulse current "
            "bound nor a substitute for current advertisement. PG has a 29.4k/10k output sense "
            "divider, about 4.58–4.91 V rising, and also waits for the internal switch to be "
            "fully enhanced. A 3.3 V Schmitt buffer drives CTRL instead of relying on PG VOL at "
            "an analog shutdown threshold. The TPS709 EN is intentionally open (internal pull-up); "
            "its 22 µF output capacitor is behind the regulator, not initial raw VBUS capacitance.")),
    ),
)

_LED_PASSIVES = (
    ("sense", "R", "WSL2512R1000FEA", "0.100R 1%", "vin", "led_anode"),
    ("inductor", "L", "SRP1265A-470M", "47uH", "led_cathode", "switch"),
    ("catch", "D", "B340A-13-F", "B340A-13-F", "vin", "switch"),
    ("bulk", "C", "CGA6P3X7R1E226MT000N", "22uF 25V X7R", "vin", "gnd"),
    ("bulk_second", "C", "CGA6P3X7R1E226MT000N", "22uF 25V X7R", "vin", "gnd"),
    ("bypass", "C", "GRM188R71H104KA93D", "100nF 50V X7R", "vin", "gnd"),
)

EXTERNAL_LED_CURRENT = RecipeDefinition(
    recipe="al8860-external-led-current@2", family="external-led-constant-current",
    exact_part="AL8860-EXTERNAL-LED-CURRENT", maturity="production", required_sheet_roles=("power",),
    parameter_defaults={"operating_profile": None},
    allowed_parameters={"operating_profile": (LED_PROFILE,)},
    external_interface_protocols=('constant-current-led-output',),
    supply_current_reservations_a={"vin": 1.0},
    ports=(Port(name="vin", direction="power", supply_voltage_range_v=(4.80, 5.25)),
           Port(name="gnd", direction="power"), Port(name="enable", direction="input"),
           Port(name="led_anode", direction="output"), Port(name="led_cathode", direction="input")),
    internal_nets=("switch",),
    parts=(_part("driver", "U", "AL8860MP-13", sheet_role="power"),
           *(_part(role, prefix, mpn, value, sheet_role="power")
             for role, prefix, mpn, value, _, _ in _LED_PASSIVES)),
    pins=(
        *_pins("driver", ((1, "led_anode"), (2, "gnd"), (3, "gnd"), (4, "enable"),
                           (5, "switch"), (6, "switch"), (8, "vin"), (9, "gnd"))),
        *(pin for role, _, _, _, a, b in _LED_PASSIVES for pin in _passive_pins(role, a, b)),
    ),
    no_connects=(NC(role="driver", pin="7"),),
    placement_constraints=(
        _bypass("bypass", "driver", 8, "vin"),
        _reservoir("bulk", "driver", "8", "9", 3.0),
        _reservoir("bulk_second", "driver", "8", "9", 4.0),
        Placement(kind="power_loop", role="driver", parameters={"minimize_loop_area": True}),
        Placement(kind="thermal_current_path", role="driver", parameters={
            "independent_review_required": True, "copper_area_required": True,
            "outer_copper_oz": 2.0, "dual_layer_ground": True,
            "local_radius_mm": 5.0, "minimum_local_ground_area_mm2": 10.0,
        }),
    ),
    source_documents=(
        _source("AL8860MP-13", "Diodes AL8860", "DS39014 Rev. 9-2", "Typical Application Circuit", "Electrical Characteristics", "Inductor Selection", "Thermal Information"),
        _source("SRP1265A-470M", "Bourns SRP1265A Series", "current", "Electrical specifications", "Saturation and temperature-rise curves", "Land pattern"),
        _source("B340A-13-F", "Diodes B320A–B360A", "DS30891 Rev. 20-2", "Electrical characteristics", "Suggested Pad Layout"),
    ),
    electrical_assertions=(
        Assertion(code="al8860_led_current_and_headroom", message=(
            "VIN–SET = 100 mV nominal; 0.100 Ω sets nominal 1 A (0.950–1.051 A using 96–104 mV "
            "and ±1% at 25 °C; temperature and measured switching error are additional). "
            "The datasheet's typical 40% peak-to-peak ripple gives about 1.26 A peak at the high "
            "setpoint. The 47 µH ±20% coil gives 37.6 µH at zero bias at the initial lower limit. "
            "Bourns quotes 90 mΩ maximum DCR at 25 °C, 6.5 A for 40 °C rise and 9.5 A at 20% "
            "inductance drop, not guaranteed application limits. Reserve 150 mV for input switch, "
            "wiring and ripple. At 4.80–5.25 V driver input, VF 1.9–2.6 V and nominal switch "
            "loss, the calculated duty stays inside the 25–75% recommended envelope. Confirm "
            "duty, hot DCR, ripple and peak over actual LED and board temperature. Do not use "
            "series LEDs or an LED of unknown forward voltage. Neither LED contact is ground.")),
        Assertion(code="al8860_heat_spreading", message=(
            "Use separate Kelvin pickups to VIN and SET at the current-sense resistor, a small SW "
            "island to the catch diode and inductor, and at least 10 µF effective input bypass at "
            "VIN after voltage, temperature and tolerance derating. Solder pad 9 to ground; spread "
            "in 2 oz copper on both outer layers with same-net off-paste thermal vias, at least "
            "10 mm² connected ground fill in a 5 mm radius per layer. This is a copper geometry "
            "constraint, not a junction-temperature rating; the manufacturer θJA uses a larger "
            "board. Verify driver, catch diode, coil and terminal losses at ambient on a built "
            "unit. Provide the LED its own external heatsink and do not hot-plug or backfeed it.")),
    ),
)
