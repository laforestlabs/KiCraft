"""TPSM63606RDLR 5 V host-to-3.3 V schematic reference, held for PCB review.

A 3 A external load is the design ceiling, not a released PCB rating or an
input-source rating. No USB current entitlement or output backfeed is assumed.
"""

from kicraft.design.models import BOMAccessory

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

_TI = "https://www.ti.com/lit/ds/symlink/tpsm63606.pdf"
_EVM = "https://www.ti.com/lit/ug/slvuc93/slvuc93.pdf"
_AOS = "https://www.aosmd.com/sites/default/files/res/datasheets/AONR21357.pdf"
_JST = "https://www.jst.com/wp-content/uploads/2025/06/eXH.pdf"
_REVIEWED = "2026-12-13"


def _r(role: str, value: str, suffix: str, lcsc: str | None = None) -> Group:
    mpn = f"RC0603{suffix}L"
    return Group(
        role=role, reference_prefix="R", value=value, symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric", sheet_role="power", mpn=mpn,
        datasheet=f"https://yageogroup.com/download/specsheet/{mpn}",
        sourcing_note=f"LCSC {lcsc}" if lcsc else None,
    )


def _ceramic_pair(role: str, value: str, mpn: str, lcsc: str) -> Group:
    return Group(
        role=role, reference_prefix="C", quantity=2, value=value, symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric", sheet_role="power", mpn=mpn,
        datasheet=_EVM, sourcing_note=f"LCSC {lcsc}; exact TI EVM BOM item",
    )


def _two_terminal(role: str, first: str, second: str, *, quantity: int = 1):
    return (
        Pin(role=role, index=index, pin=pin, net=net)
        for index in range(quantity)
        for pin, net in (("1", first), ("2", second))
    )


TPSM63606_POWER = RecipeDefinition(
    recipe="tpsm63606-power@1",
    family="tpsm63606-power",
    exact_part="TPSM63606RDLR",
    protected_aliases=("TPSM63606RDLR", "TPSM63606"),
    identity_aliases=("TPSM63606",),
    maturity="experimental",
    rated_output_current_a=3.0,
    supply_current_reservations_a={"input": 3.0},
    required_sheet_roles=("power",),
    parameter_defaults={"output_voltage": 3.3},
    allowed_parameters={"output_voltage": (3.3,)},
    ports=(
        Port(name="input", direction="power", supply_voltage_range_v=(4.75, 5.25)),
        Port(name="gnd", direction="power"),
        Port(name="output", direction="power"),
    ),
    internal_nets=("protected_vin", "enable_feed", "enable", "boot", "rboot", "fb", "rt", "led_a"),
    parts=(
        Group(
            role="regulator", reference_prefix="U", value="TPSM63606RDLR",
            symbol="tpsm63606rdlr:TPSM63606RDLR", footprint="tpsm63606rdlr:RDL0020A",
            sheet_role="power", mpn="TPSM63606RDLR", datasheet=_TI, sourcing_note="LCSC C5219325",
        ),
        Group(
            role="reverse_mosfet", reference_prefix="Q", value="AONR21357",
            symbol="aonr21357:AONR21357", footprint="aonr21357:DFN-8_L3.0-W3.0-P0.65-BL",
            sheet_role="power", mpn="AONR21357", datasheet=_AOS, sourcing_note="LCSC C431196",
        ),
        _r("protected_bleed", "1k 1%", "FR-071K", "C22548"),
        Group(
            role="enable_jumper", reference_prefix="JP", value="OUTPUT ENABLE (FIT SHUNT)",
            symbol="Connector_Generic:Conn_01x02",
            footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
            sheet_role="power", mpn="TSW-102-07-G-S",
            datasheet="https://www.samtec.com/products/tsw-102-07-g-s",
            accessories=(BOMAccessory(
                mpn="SNT-100-BL-G", lcsc="C6680974", datasheet="https://www.lcsc.com/datasheet/C6680974.pdf",
            ),),
            sourcing_note="Supply the removable shunt separately; output is disabled when the shunt is absent.",
        ),
        _r("enable_high", "20k 1%", "FR-0720K", "C105575"),
        _r("enable_low", "10k 1%", "FR-0710K", "C98220"),
        _ceramic_pair("cin1", "10uF 50V X7R", "GRM32ER71H106KA12L", "C77102"),
        _ceramic_pair("cin2", "10uF 50V X7R", "GRM32ER71H106KA12L", "C77102"),
        Group(
            role="input_bulk", reference_prefix="C", value="100uF 50V input damping",
            symbol="Device:C_Polarized", footprint="Capacitor_SMD:CP_Elec_8x10.5",
            sheet_role="power", mpn="UUD1H101MNL1GS", datasheet=_EVM,
            sourcing_note="LCSC C116241; Nichicon 8 mm diameter, 10 mm nominal length, TI EVM BOM item",
        ),
        _ceramic_pair("cout1", "47uF 16V X6S", "GRM32EC81C476ME15L", "C521068"),
        _ceramic_pair("cout2", "47uF 16V X6S", "GRM32EC81C476ME15L", "C521068"),
        _r("boot_link", "0R", "JR-070R", "C95177"),
        _r("frequency", "17.4k 1%", "FR-0717K4", "C185365"),
        _r("feedback_high", "23.2k 1%", "FR-0723K2"),
        _r("feedback_low", "10k 1%", "FR-0710K", "C98220"),
        Group(
            role="feedforward", reference_prefix="C", value="47pF 50V C0G",
            symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric",
            sheet_role="power", mpn="CL10C470JB8NNNC",
            datasheet="https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579707064697999360",
        ),
        _r("indicator_resistor", "1k 1%", "FR-071K", "C22548"),
        Group(
            role="output_indicator", reference_prefix="D", value="3.3V OUTPUT",
            symbol="Device:LED", footprint="LED_SMD:LED_0603_1608Metric", sheet_role="power",
            mpn="LTST-C190KGKT", sourcing_note="LCSC C125094",
        ),
        Group(
            role="output_connector", reference_prefix="J", value="3V3 OUT / GND",
            symbol="Connector_Generic:Conn_01x04",
            footprint="Connector_JST:JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical",
            sheet_role="power", mpn="B4B-XH-A(LF)(SN)", datasheet=_JST,
            accessories=(
                BOMAccessory(mpn="XHP-4", lcsc="C144403", datasheet=_JST),
                BOMAccessory(mpn="SXH-001T-P0.6", lcsc="C140573", quantity=2, datasheet=_JST),
            ),
            sourcing_note="LCSC C144395; crimp both populated contacts using AWG22; 3 A is the XH rating, not extra margin.",
        ),
    ),
    pins=(
        # The body diode conducts only from raw input to protected VIN. All D/S pads participate.
        *(Pin(role="reverse_mosfet", pin=p, net="input") for p in ("5", "6", "7", "8", "9")),
        *(Pin(role="reverse_mosfet", pin=p, net="protected_vin") for p in ("1", "2", "3")),
        Pin(role="reverse_mosfet", pin="4", net="gnd"),
        *_two_terminal("protected_bleed", "protected_vin", "gnd"),
        *_two_terminal("enable_jumper", "protected_vin", "enable_feed"),
        *_two_terminal("enable_high", "enable_feed", "enable"),
        *_two_terminal("enable_low", "enable", "gnd"),
        *(Pin(role="regulator", pin=p, net="protected_vin") for p in ("1", "16")),
        *(Pin(role="regulator", pin=p, net="output") for p in ("5", "8", "9")),
        # The two AGND and four PGND terminals are distinct. TI §11.1 requires the
        # AGND branches to meet PGND at pad 19, not across the input/output return loops.
        *(Pin(role="regulator", pin=p, net="gnd") for p in ("6", "11", "17", "18", "19", "20")),
        Pin(role="regulator", pin="3", net="boot"),
        Pin(role="regulator", pin="4", net="rboot"),
        Pin(role="regulator", pin="10", net="fb"),
        Pin(role="regulator", pin="12", net="rt"),
        Pin(role="regulator", pin="14", net="enable"),
        *_two_terminal("cin1", "protected_vin", "gnd", quantity=2),
        *_two_terminal("cin2", "protected_vin", "gnd", quantity=2),
        *_two_terminal("input_bulk", "protected_vin", "gnd"),
        *_two_terminal("cout1", "output", "gnd", quantity=2),
        *_two_terminal("cout2", "output", "gnd", quantity=2),
        *_two_terminal("boot_link", "boot", "rboot"),
        *_two_terminal("frequency", "rt", "gnd"),
        *_two_terminal("feedback_high", "output", "fb"),
        *_two_terminal("feedback_low", "fb", "gnd"),
        *_two_terminal("feedforward", "output", "fb"),
        *_two_terminal("indicator_resistor", "output", "led_a"),
        *_two_terminal("output_indicator", "gnd", "led_a"),  # KiCad LED: 1=K, 2=A
        *_two_terminal("output_connector", "output", "gnd"),
    ),
    no_connects=(
        *(NoConnect(role="regulator", pin=p) for p in ("2", "7", "13", "15")),
        *(NoConnect(role="output_connector", pin=p) for p in ("3", "4")),
    ),
    electrical_assertions=(
        Assertion(code="cold_reverse_polarity", message=(
            "A cold, unpowered board blocks a steady reversed 5.25 V inlet with the P-channel body diode "
            "reverse-biased. The independent protector is not a powered reverse-transfer or output backfeed block."
        )),
        Assertion(code="hardware_enable_defaults_off", message=(
            "The pull-down holds EN low when the removable shunt opens only the protected-input bias feed; "
            "no load current goes through the shunt. The indicator senses output voltage, not PGOOD."
        )),
        Assertion(code="dual_power_loops", message=(
            "Route both VIN and VOUT pad pairs and their symmetric capacitor returns. Bond AGND pins 6/11 "
            "to PGND 19 under the module with feedback and RT referenced locally to AGND."
        )),
        Assertion(code="pcb_release_hold", message=(
            "Schematic reference only. Do not release fab until local input/output loops, return planes, "
            "power/thermal vias, trace/connector current path and thermal/transient behavior at 3 A have "
            "been verified on the actual board and specified AWG22 harness."
        )),
    ),
    source_documents=(
        Source(url=_TI, title="TI TPSM63606 synchronous buck power module", revision="SLVSGB4B",
               reviewed_date=_REVIEWED, sections=("Table 6-1", "§7.4–7.5", "Table 8-1", "§§8.3, 10, 11", "RDL0020A 4226416/B")),
        Source(url=_EVM, title="TI TPSM63606(S) evaluation module user’s guide", revision="SLVUC93",
               reviewed_date=_REVIEWED, sections=("Fig. 5-12", "Fig. 6-1", "Table 6-1", "Figs. 6-4–6-10")),
        Source(url="https://www.ti.com/lit/zip/SLVRBI7", title="TI TPSM63606 EVM Altium drawings and Gerbers",
               revision="SLVRBI7 / BSR175A", reviewed_date=_REVIEWED),
        Source(url=_AOS, title="AOS AONR21357 P-channel MOSFET", revision="2.1",
               reviewed_date=_REVIEWED, sections=("Electrical Characteristics", "Package pinout")),
        Source(url=_JST, title="JST XH wire-to-board connector", revision="eXH",
               reviewed_date=_REVIEWED, sections=("Specifications", "Contact", "Housing", "Top entry header")),
    ),
)
