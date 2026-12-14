"""Wave-C bus and driver recipes. Safety-sensitive drivers remain canary."""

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
    usb_pair_placement,
)
from .wave_b_power import _catalog_cap

_DATE = "2026-09-09"
_C = ("Device:C", "Capacitor_SMD:C_0603_1608Metric")
_R = ("Device:R", "Resistor_SMD:R_0603_1608Metric")


def _part(
    role: str,
    prefix: str,
    value: str,
    symbol: str,
    footprint: str,
    *,
    quantity: int = 1,
    mpn: str | None = None,
    datasheet: str | None = None,
) -> Group:
    return Group(
        role=role,
        reference_prefix=prefix,
        value=value,
        symbol=symbol,
        footprint=footprint,
        sheet_role="interface",
        quantity=quantity,
        mpn=mpn,
        datasheet=datasheet,
    )


def _passive(role: str, prefix: str, value: str, quantity: int = 1) -> Group:
    symbol, footprint = _C if prefix == "C" else _R
    return _part(role, prefix, value, symbol, footprint, quantity=quantity)


def _interface_cap(role: str, value: str, quantity: int = 1) -> Group:
    return _catalog_cap(role, value, quantity).model_copy(update={"sheet_role": "interface"})


def _recipe(
    *,
    recipe: str,
    family: str,
    exact: str,
    ports: tuple[Port, ...],
    internal: tuple[str, ...],
    parts: tuple[Group, ...],
    pins: tuple[Pin, ...],
    source: str | Source,
    assertions: tuple[Assertion, ...],
    no_connects: tuple[NoConnect, ...] = (),
    parameters: dict | None = None,
    allowed: dict | None = None,
    aliases: tuple[str, ...] = (),
    safety: bool = False,
) -> RecipeDefinition:
    constraints = [
        Placement(kind="decoupling_proximity", role=parts[0].role, parameters={"max_mm": 3.0})
    ]
    if safety:
        constraints.append(
            Placement(
                kind="thermal_current_path",
                role=parts[0].role,
                parameters={"independent_review_required": True},
            )
        )
    return RecipeDefinition(
        recipe=recipe,
        family=family,
        exact_part=exact,
        maturity="production",
        protected_aliases=(family, exact, *aliases),
        identity_aliases=(exact, *aliases),
        required_sheet_roles=("interface",),
        parameter_defaults=parameters or {},
        allowed_parameters=allowed or {},
        ports=ports,
        internal_nets=internal,
        parts=parts,
        pins=pins,
        no_connects=no_connects,
        placement_constraints=tuple(constraints),
        electrical_assertions=assertions,
        source_documents=(
            source
            if isinstance(source, Source)
            else Source(
                url=source,
                title=f"{exact} data sheet",
                revision="current",
                reviewed_date=_DATE,
                sections=("Pin Functions", "Typical Application", "Layout Guidelines"),
            ),
        ),
    )


_TERMINATION = _part("termination", "R", "120R", "Device:R", "Resistor_SMD:R_1206_3216Metric", mpn="RC1206FR-07120RL")
_TERMINATION_LINK = _part(
    "termination_jumper",
    "JP",
    "TERM",
    "Jumper:SolderJumper_2_Open",
    "Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm",
).model_copy(update={"assembly": False})


SN65HVD230_CAN_NODE = _recipe(
    recipe="sn65hvd230-can-node@2",
    family="can-node-3v3",
    exact="SN65HVD230",
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.0, 3.6)),
        Port(name="gnd", direction="power"),
        Port(name="tx", direction="input"),
        Port(name="rx", direction="output"),
        Port(name="canh", direction="bidirectional"),
        Port(name="canl", direction="bidirectional"),
        Port(name="stby", direction="input", required=False),
    ),
    internal=("can_term",),
    parts=(
        _part(
            "transceiver",
            "U",
            "SN65HVD230",
            "Interface_CAN_LIN:SN65HVD230",
            "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            mpn="SN65HVD230DR",
        ),
        _part("decoupling", "C", "100nF", *_C, mpn="CL10B104KO8NNNC"),
        _part("slope_resistor", "R", "10k", *_R, mpn="RC0603FR-0710KL"),
        _TERMINATION,
        _TERMINATION_LINK,
    ),
    pins=(
        Pin(role="transceiver", pin="1", net="tx"),
        Pin(role="transceiver", pin="4", net="rx"),
        Pin(role="transceiver", pin="3", net="vdd"),
        Pin(role="transceiver", pin="2", net="gnd"),
        Pin(role="transceiver", pin="7", net="canh"),
        Pin(role="transceiver", pin="6", net="canl"),
        Pin(role="transceiver", pin="8", net="stby"),
        Pin(role="decoupling", pin="1", net="vdd"),
        Pin(role="decoupling", pin="2", net="gnd"),
        Pin(role="slope_resistor", pin="1", net="stby"),
        Pin(role="slope_resistor", pin="2", net="gnd"),
        Pin(role="termination", pin="1", net="canh"),
        Pin(role="termination", pin="2", net="can_term"),
        Pin(role="termination_jumper", pin="1", net="can_term"),
        Pin(role="termination_jumper", pin="2", net="canl"),
    ),
    no_connects=(
        NoConnect(
            role="transceiver",
            pin="5",
            # Unused VCC/2 reference output, not a ground pin.
        ),
    ),
    source="https://www.ti.com/lit/ds/symlink/sn65hvd230.pdf",
    assertions=(
        Assertion(
            code="can_switchable_termination",
            message="Bridge JP1 only at a cable end. STBY high is listen-only; drive low for full speed, release for slope control. Use 3.3 V logic and hold TX recessive through reset. Check fault dissipation and external protection.",
        ),
    ),
)

MAX3485_RS485_NODE = _recipe(
    recipe="max3485-rs485-node@2",
    family="rs485-node-3v3",
    exact="MAX3485",
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.0, 3.6)),
        Port(name="gnd", direction="power"),
        Port(name="tx", direction="input"),
        Port(name="rx", direction="output"),
        Port(name="de", direction="input"),
        Port(name="re_n", direction="input"),
        Port(name="a", direction="bidirectional"),
        Port(name="b", direction="bidirectional"),
    ),
    internal=("rs485_term",),
    parts=(
        _part(
            "transceiver",
            "U",
            "MAX3485",
            "Interface_UART:MAX3485",
            "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            mpn="MAX3485ESA+T",
        ),
        _part("decoupling", "C", "100nF", *_C, mpn="CL10B104KO8NNNC"),
        _TERMINATION,
        _TERMINATION_LINK,
        _part("driver_disable", "R", "10k", *_R, mpn="RC0603FR-0710KL"),
    ),
    pins=(
        Pin(role="transceiver", pin="1", net="rx"),
        Pin(role="transceiver", pin="2", net="re_n"),
        Pin(role="transceiver", pin="3", net="de"),
        Pin(role="transceiver", pin="4", net="tx"),
        Pin(role="transceiver", pin="8", net="vdd"),
        Pin(role="transceiver", pin="5", net="gnd"),
        Pin(role="transceiver", pin="6", net="a"),
        Pin(role="transceiver", pin="7", net="b"),
        Pin(role="decoupling", pin="1", net="vdd"),
        Pin(role="decoupling", pin="2", net="gnd"),
        Pin(role="termination", pin="1", net="a"),
        Pin(role="termination", pin="2", net="rs485_term"),
        Pin(role="termination_jumper", pin="1", net="rs485_term"),
        Pin(role="termination_jumper", pin="2", net="b"),
        Pin(role="driver_disable", pin="1", net="de"),
        Pin(role="driver_disable", pin="2", net="gnd"),
    ),
    source="https://www.analog.com/media/en/technical-documentation/data-sheets/MAX3483-MAX3491.pdf",
    assertions=(
        Assertion(
            code="rs485_termination_policy",
            message="Leave JP1 open except at a cable end. DE defaults low; provide bus idle bias at one point for terminated links. Check common mode, protection, fault power and receiver thresholds.",
        ),
    ),
)

DRV8833_DUAL_MOTOR = _recipe(
    recipe="drv8833-dual-motor@7",
    family="dual-dc-motor-driver",
    exact="DRV8833PWPR",
    safety=True,
    ports=(
        Port(name="vm", direction="power", supply_voltage_range_v=(2.7, 5.0)),
        Port(name="logic_vdd", direction="power", supply_voltage_range_v=(2.7, 5.0)),
        Port(name="gnd", direction="power"),
        *(
            Port(name=name, direction="input", reset_control="external_low")
            for name in ("ain1", "ain2", "bin1", "bin2", "sleep_n")
        ),
        Port(name="fault_n", direction="output"),
        *(Port(name=name, direction="output") for name in ("aout1", "aout2", "bout1", "bout2")),
    ),
    internal=("vcp", "vint"),
    parts=(
        _part(
            "driver",
            "U",
            "DRV8833PWPR",
            "drv8833:DRV8833PWP",
            "drv8833:TSSOP-16_L5.0-W4.4-P0.65-LS6.4-BL-EP",
            mpn="DRV8833PWPR",
        ),
        _part("vm_bulk", "C", "100uF 25V, UCM1E101MCL1GS", "Device:C_Polarized",
              "Capacitor_SMD:CP_Elec_6.3x5.8", mpn="UCM1E101MCL1GS",
              datasheet="https://www.nichicon.com/getmedia/f527b3ab-1197-491e-9b2c-7ca4b61e1e20/e-ucm5-11.pdf").model_copy(update={"sourcing_note": "LCSC C729678"}),
        _catalog_cap("vm_ceramic", "22uF 16V X7R").model_copy(
            update={"sheet_role": "interface"}),
        _part("vm_decoupling", "C", "100nF 16V X7R, CL10B104KO8NNNC", "Device:C",
              "Capacitor_SMD:C_0603_1608Metric", mpn="CL10B104KO8NNNC").model_copy(update={"sourcing_note": "LCSC C66501"}),
        _part("vcp_cap", "C", "10nF", "Device:C", "Capacitor_SMD:C_0402_1005Metric", mpn="GRM155R71H103KA88D"),
        _part("vint_cap", "C", "2.2uF", "Device:C", "Capacitor_SMD:C_0402_1005Metric", mpn="CL05A225KP5NSNC"),
        _part("control_pulldown", "R", "100k", *_R, quantity=5, mpn="RC0603FR-07100KL"),
        _part("fault_pullup", "R", "10k", *_R, mpn="RC0603FR-0710KL"),
        _part(
            "motor_terminal", "J", "WJ126V-5.0-2P",
            "screw-terminal-5mm-2p:WJ126V-5.0-2P",
            "screw-terminal-5mm-2p:CONN-TH_WJ126V-5.0-2P",
            quantity=2, mpn="WJ126V-5.0-02P-14-00A",
        ),
        _part("motor_tvs", "D", "SMBJ5.0A-13-F", "diodes-smbj5-0a:SMBJ5.0A-13-F", "diodes-smbj5-0a:SMB_L4.6-W3.6-LS5.3-RD", mpn="SMBJ5.0A-13-F"),
    ),
    pins=(
        Pin(role="driver", pin="1", net="sleep_n"),
        Pin(role="driver", pin="2", net="aout1"),
        Pin(role="driver", pin="3", net="gnd"),
        Pin(role="driver", pin="4", net="aout2"),
        Pin(role="driver", pin="5", net="bout2"),
        Pin(role="driver", pin="6", net="gnd"),
        Pin(role="driver", pin="7", net="bout1"),
        Pin(role="driver", pin="8", net="fault_n"),
        Pin(role="fault_pullup", pin="1", net="fault_n"),
        Pin(role="fault_pullup", pin="2", net="logic_vdd"),
        Pin(role="driver", pin="9", net="bin1"),
        Pin(role="driver", pin="10", net="bin2"),
        Pin(role="driver", pin="11", net="vcp"),
        Pin(role="driver", pin="12", net="vm"),
        Pin(role="driver", pin="13", net="gnd"),
        Pin(role="driver", pin="14", net="vint"),
        Pin(role="driver", pin="15", net="ain2"),
        Pin(role="driver", pin="16", net="ain1"),
        Pin(role="driver", pin="17", net="gnd"),
        *(
            Pin(role=role, pin="1", net=net)
            for role, net in (
                ("vm_bulk", "vm"),
                ("vm_ceramic", "vm"),
                ("vm_decoupling", "vm"),
                ("vcp_cap", "vcp"),
                ("vint_cap", "vint"),
            )
        ),
        *(
            Pin(role=role, pin="2", net="gnd")
            for role in ("vm_bulk", "vm_ceramic", "vm_decoupling", "vint_cap")
        ),
        Pin(role="vcp_cap", pin="2", net="vm"),
        Pin(role="control_pulldown", index=0, pin="1", net="ain1"),
        Pin(role="control_pulldown", index=1, pin="1", net="ain2"),
        Pin(role="control_pulldown", index=2, pin="1", net="bin1"),
        Pin(role="control_pulldown", index=3, pin="1", net="bin2"),
        Pin(role="control_pulldown", index=4, pin="1", net="sleep_n"),
        *(Pin(role="control_pulldown", index=index, pin="2", net="gnd") for index in range(5)),
        Pin(role="motor_terminal", index=0, pin="1", net="aout1"),
        Pin(role="motor_terminal", index=0, pin="2", net="aout2"),
        Pin(role="motor_terminal", index=1, pin="1", net="bout1"),
        Pin(role="motor_terminal", index=1, pin="2", net="bout2"),
        Pin(role="motor_tvs", pin="1", net="vm"),
        Pin(role="motor_tvs", pin="2", net="gnd"),
    ),
    source=Source(
        url="https://www.ti.com/lit/ds/symlink/drv8833.pdf",
        title="DRV8833 data sheet",
        revision="current",
        reviewed_date="2026-11-05",
        sections=("Pin Functions", "Power Supply Recommendations", "Layout Guidelines"),
    ),
    assertions=(
        Assertion(
            code="motor_current_thermal_bound",
            message="AISEN and BISEN are grounded directly, so winding current regulation is not provided. The exposed pad requires grounded thermal copper; this ordinary-fab footprint has no in-pad vias. Motor stall current, copper area, dissipation, and bulk capacitance require independent review; the package current rating is not a board current guarantee",
        ),
        Assertion(
            code="motor_clamp_and_bulk_envelope",
            message="SMBJ5.0A has 5 V standoff and 9.2 V maximum clamp only at its specified pulse current and waveform. Nominal VM must not exceed 5 V. The 100 uF 25 V bulk, 22 uF 16 V X7R ceramic and 100 nF 16 V bypass cover that specified clamp voltage, not unlimited motor energy. The VM ceramic implements the data-sheet nominal minimum 10 uF local bypass; no delivery-MPN effective-capacitance minimum is asserted. Capacitor bias, ripple and lifetime, TVS pulse energy, repeated events, and the motor and source's transient response require independent validation.",
        ),
    ),
)
DRV8833_DUAL_MOTOR = DRV8833_DUAL_MOTOR.model_copy(update={
    "placement_constraints": DRV8833_DUAL_MOTOR.placement_constraints + tuple(
        Placement(kind="owned_bypass", role=role, parameters={
            "anchor_role": "driver", "power_net": power, "ground_net": return_net,
            "max_mm": 3.0,
            **({"max_route_length_mm": 3.5, "min_route_width_mm": 0.35}
               if role == "vm_decoupling" else {}),
        })
        for role, power, return_net in (
            ("vm_ceramic", "vm", "gnd"),
            ("vm_decoupling", "vm", "gnd"),
            ("vcp_cap", "vcp", "vm"),
            ("vint_cap", "vint", "gnd"),
        )
    ) + tuple(
        Placement(kind="owned_pin_local", role="motor_terminal", parameters={
            "anchor_role": "driver", "owner_pin": pin, "member_index": index,
            "member_pin": contact, "max_mm": 18.0, "current_carrying": True,
            "max_route_length_mm": 20.0, "min_route_width_mm": 0.35,
        }) for pin, index, contact in (("2", 0, "1"), ("4", 0, "2"), ("7", 1, "1"), ("5", 1, "2"))
    ),
})



def _i2c_device(
    *,
    recipe: str,
    family: str,
    exact: str,
    symbol: str,
    footprint: str,
    datasheet: str,
    power_pin: str,
    ground_pin: str,
    sda_pin: str,
    scl_pin: str,
    io_pins: tuple[str, ...],
    address_pins: tuple[str, ...],
    interrupt_pin: str | None = None,
    address_strap_parameter: str | None = None,
    supply_range: tuple[float, float] | None = None,
    limits: str = "",
) -> RecipeDefinition:
    ports = [
        Port(name="vdd", direction="power", supply_voltage_range_v=supply_range),
        Port(name="gnd", direction="power"),
        Port(name="sda", direction="bidirectional"),
        Port(name="scl", direction="input"),
    ]
    pins = [
        Pin(role="device", pin=power_pin, net="vdd"),
        Pin(role="device", pin=ground_pin, net="gnd"),
        Pin(role="device", pin=sda_pin, net="sda"),
        Pin(role="device", pin=scl_pin, net="scl"),
        Pin(role="decoupling", pin="1", net="vdd"),
        Pin(role="decoupling", pin="2", net="gnd"),
    ]
    for i, pin in enumerate(io_pins):
        ports.append(Port(name=f"io{i}", direction="bidirectional"))
        pins.append(Pin(role="device", pin=pin, net=f"io{i}"))
    for pin in address_pins:
        # A strap that can be moved off ground is parameter-controlled; the pin's
        # net then resolves to the chosen declared rail/port, which is what makes
        # two instances of the same device answer at distinct addresses.
        net = f"@parameter:{address_strap_parameter}" if address_strap_parameter else "gnd"
        pins.append(Pin(role="device", pin=pin, net=net))
    if interrupt_pin:
        ports.append(Port(name="interrupt", direction="output", required=False))
        pins.append(Pin(role="device", pin=interrupt_pin, net="interrupt"))
    address_strap = (
        {
            "parameters": {address_strap_parameter: "gnd"},
            "allowed": {address_strap_parameter: ("gnd", "vdd", "sda", "scl")},
        }
        if address_strap_parameter
        else {}
    )
    return _recipe(
        recipe=recipe,
        family=family,
        exact=exact,
        ports=tuple(ports),
        internal=(),
        parts=(
            _part("device", "U", exact, symbol, footprint, mpn=exact),
            _part("decoupling", "C", "100nF", *_C, mpn="CL10B104KO8NNNC"),
        ),
        pins=tuple(pins),
        source=datasheet,
        assertions=(
            Assertion(
                code="i2c_address_owned",
                message="Host provides pull-ups to a compatible bus rail; check aggregate bus capacitance and sink current. " + limits,
            ),
        ),
        **address_strap,
    )


_PCA9685_SERVO_LOGIC = _i2c_device(
    recipe="pca9685-servo-bank@2",
    family="pca9685-servo-bank",
    exact="PCA9685PW,118",
    symbol="pca9685:PCA9685PW118",
    footprint="pca9685:TSSOP-28_L9.7-W4.4-P0.65-LS6.4-TL",
    datasheet="https://www.nxp.com/docs/en/data-sheet/PCA9685.pdf",
    power_pin="28",
    ground_pin="14",
    sda_pin="27",
    scl_pin="26",
    io_pins=(
        "6",
        "7",
        "8",
        "9",
        "10",
        "11",
        "12",
        "13",
        "15",
        "16",
        "17",
        "18",
        "19",
        "20",
        "21",
        "22",
    ),
    address_pins=("1", "2", "3", "4", "5", "24"),
)
PCA9685_SERVO_BANK = _PCA9685_SERVO_LOGIC.model_copy(update={
    "ports": tuple(
        port.model_copy(update={"direction": "output"}) if port.name.startswith("io")
        else port.model_copy(update={"supply_voltage_range_v": (3.135, 3.465)})
        if port.name == "vdd" else port
        for port in _PCA9685_SERVO_LOGIC.ports
    ),
    "parts": (
        _PCA9685_SERVO_LOGIC.parts[0],
        _interface_cap("decoupling", "100nF 16V X7R"),
    ),
    "pins": (*_PCA9685_SERVO_LOGIC.pins,
             Pin(role="device", pin="23", net="gnd"),  # /OE: always enabled
             Pin(role="device", pin="25", net="gnd")),  # EXTCLK: use internal clock
    "placement_constraints": (
        Placement(kind="owned_pin_local", role="decoupling", parameters={
            "anchor_role": "device", "owner_pin": "28", "member_pin": "1", "max_mm": 3.0,
            "plane_owner_pin": "14", "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }),
    ),
    "electrical_assertions": (
        Assertion(code="i2c_address_owned",
                  message="A0–A5 are strapped low for 7-bit address 0x40; power-on All Call 0x70 also responds. No pull-ups are fitted: the host must provide one effective pair to the common 3.3 V logic rail, sized for bus capacitance, rise time and every device's sink current. Do not use 3.3 V pull-ups against a 5 V PCA9685 supply."),
        Assertion(code="servo_logic_only",
                  message="IO0–IO15 are 3.3 V PWM outputs only. /OE is tied low; this is not an independent disable. Outputs start low; configure MODE and the frame frequency for the servo before issuing position pulses. Verify the servo's input threshold. Use a separate protected servo supply, bulk capacitance and wiring sized for simultaneous startup/stall current, with a low-impedance common reference; keep servo current out of the logic return."),
    ),
})
TCA9555_GPIO_EXPANDER = _i2c_device(
    recipe="tca9555-gpio-expander@2",
    family="tca9555-gpio-expander",
    exact="TCA9555PWR(UMW)",
    symbol="tca9555:TCA9555PWR",
    footprint="tca9555:TSSOP-24_L7.8-W4.4-P0.65-LS6.4-BL",
    datasheet="https://www.umw-ic.com/static/pdf/0995f6b3049043568fc58630057cfef1.pdf",
    supply_range=(1.65, 5.5),
    limits="UMW device at 0x20; use logic loads. Check per-bank and aggregate VDD/GND current before driving multiple outputs.",
    power_pin="24",
    ground_pin="12",
    sda_pin="23",
    scl_pin="22",
    io_pins=(
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "10",
        "11",
        "13",
        "14",
        "15",
        "16",
        "17",
        "18",
        "19",
        "20",
    ),
    address_pins=("21", "2", "3"),
    interrupt_pin="1",
)
ADS1115_I2C_ADC = _i2c_device(
    recipe="ads1115-i2c-adc@2",
    family="ads1115-i2c-adc",
    exact="ADS1115IDGSR",
    supply_range=(2.0, 5.5),
    limits="Keep each input within GND–VDD regardless of PGA range. Verify source impedance, filter settling and analog return at the chosen data rate.",
    symbol="ads1115:ADS1115IDGSR",
    footprint="ads1115:MSOP-10_L3.0-W3.0-P0.50-LS5.0-BL",
    datasheet="https://www.ti.com/lit/ds/symlink/ads1115.pdf",
    power_pin="8",
    ground_pin="3",
    sda_pin="9",
    scl_pin="10",
    io_pins=("4", "5", "6", "7"),
    address_pins=("1",),
    address_strap_parameter="address_strap",
    interrupt_pin="2",
)
ADS1115_I2C_ADC = ADS1115_I2C_ADC.model_copy(update={
    # TI ADS1115 datasheet §10.1: unused analog inputs may be tied to GND.
    "ports": tuple(
        port.model_copy(update={"allow_ground": True})
        if port.name in {"io1", "io2", "io3"} else port
        for port in ADS1115_I2C_ADC.ports
    ),
})

# HUB75 A–D (16-pin IDC) in connector-pin order. Pins 4, 8 and 16 are
# ground; none can carry HUB75E's fifth address. The second bank's spare
# inputs are grounded and its spare outputs are open.
_HUB75_SIGNALS = (
    ("r0", 1), ("g0", 2), ("b0", 3),
    ("r1", 5), ("g1", 6), ("b1", 7),
    ("addr_a", 9), ("addr_b", 10), ("addr_c", 11), ("addr_d", 12),
    ("clk", 13), ("lat", 14), ("oe", 15),
)
# A panel with at most three address bits can omit D at the controller.
_HUB75_GROUND_TIED_SIGNALS = frozenset({"addr_d"})
_HUB75_GROUND_PINS = (4, 8, 16)
_JSM_HCT245_DATASHEET = "https://atta.szlcsc.com/upload/public/pdf/source/20260122/2FC10E69EEB64608250641D4B8B25A6D.pdf"
HUB75_SN74HCT245_INTERFACE = _recipe(
    recipe="hub75-sn74hct245-interface@3",
    family="hub75-level-shift-interface",
    exact="HUB75-SN74HCT245",
    ports=(
        Port(name="vdd_5v", direction="power", supply_voltage_range_v=(4.5, 5.5)),
        Port(name="gnd", direction="power"),
        Port(name="enable", direction="input", reset_control="external_low"),
        # Semantic channel names, so a model can bind the interface it declared
        # (HUB75_OE, HUB75_CLK, …) by name instead of guessing input0..input11.
        *(
            Port(
                name=name,
                direction="input",
                allow_ground=name in _HUB75_GROUND_TIED_SIGNALS,
            )
            for name, _pin in _HUB75_SIGNALS
        ),
    ),
    internal=tuple(f"shifted{i}" for i in range(len(_HUB75_SIGNALS))) + (
        "buffer_oe_n", "enable_base",
    ),

    parts=(
        _part(
            "level_shifter",
            "U",
            "SN74HCT245PWR-JSM",
            "sn74hct245:SN74HCT245PWR-JSM",
            "sn74hct245:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL",
            quantity=2,
            mpn="SN74HCT245PWR-JSM",
            datasheet=_JSM_HCT245_DATASHEET,
        ),
        _part(
            "connector",
            "J",
            "HUB75",
            "dc3-2p54-16pas:DC3-2.54-16PAS",
            "dc3-2p54-16pas:IDC-TH_16P-P2.54_C3406",
            mpn="DC3-2.54-16PAS",
        ),
        _interface_cap("decoupling", "100nF 16V X7R", 2),
        # onsemi SOT-23: B=1, E=2, C=3. LCSC C81464 stocks this exact MPN.
        _part(
            "enable_transistor", "Q", "MMBT3904", "Transistor_BJT:MMBT3904",
            "Package_TO_SOT_SMD:SOT-23", mpn="MMBT3904LT1G",
            datasheet="https://www.onsemi.com/pdf/datasheet/mmbt3904lt1-d.pdf",
        ),
        _passive("enable_base_resistor", "R", "4.7k"),
        _passive("enable_base_pulldown", "R", "100k"),
        _passive("buffer_oe_pullup", "R", "10k"),
        _passive("panel_oe_pullup", "R", "10k"),
        _passive("input_pulldown", "R", "100k", len(_HUB75_SIGNALS)),
    ),
    pins=(
        *(Pin(role="level_shifter", index=u, pin="20", net="vdd_5v") for u in range(2)),
        *(Pin(role="level_shifter", index=u, pin="10", net="gnd") for u in range(2)),
        *(Pin(role="level_shifter", index=u, pin="1", net="vdd_5v") for u in range(2)),
        *(Pin(role="level_shifter", index=u, pin="19", net="buffer_oe_n") for u in range(2)),
        *(Pin(role="decoupling", index=u, pin="1", net="vdd_5v") for u in range(2)),
        *(Pin(role="decoupling", index=u, pin="2", net="gnd") for u in range(2)),
        Pin(role="enable_transistor", pin="1", net="enable_base"),
        Pin(role="enable_transistor", pin="2", net="gnd"),
        Pin(role="enable_transistor", pin="3", net="buffer_oe_n"),
        Pin(role="enable_base_resistor", pin="1", net="enable"),
        Pin(role="enable_base_resistor", pin="2", net="enable_base"),
        Pin(role="enable_base_pulldown", pin="1", net="enable_base"),
        Pin(role="enable_base_pulldown", pin="2", net="gnd"),
        Pin(role="buffer_oe_pullup", pin="1", net="vdd_5v"),
        Pin(role="buffer_oe_pullup", pin="2", net="buffer_oe_n"),
        Pin(role="panel_oe_pullup", pin="1", net="vdd_5v"),
        Pin(role="panel_oe_pullup", pin="2", net="shifted12"),
        *(Pin(role="input_pulldown", index=i, pin="1", net=name)
          for i, (name, _pin) in enumerate(_HUB75_SIGNALS)),
        *(Pin(role="input_pulldown", index=i, pin="2", net="gnd")
          for i in range(len(_HUB75_SIGNALS))),
        *(
            pin
            for i, (name, connector_pin) in enumerate(_HUB75_SIGNALS)
            for pin in (
                Pin(role="level_shifter", index=i // 8, pin=str(2 + i % 8), net=name),
                Pin(role="level_shifter", index=i // 8, pin=str(18 - i % 8), net=f"shifted{i}"),
                Pin(role="connector", pin=str(connector_pin), net=f"shifted{i}"),
            )
        ),
        *(Pin(role="connector", pin=str(pin), net="gnd") for pin in _HUB75_GROUND_PINS),
        *(Pin(role="level_shifter", index=1, pin=str(pin), net="gnd") for pin in (7, 8, 9)),
    ),
    no_connects=tuple(
        NoConnect(role="level_shifter", index=1, pin=str(pin))
        for pin in (11, 12, 13)
    ),
    source=_JSM_HCT245_DATASHEET,
    assertions=(
        Assertion(
            code="hub75_level_translation",
            message=(
                "Thirteen 3.3 V to 5 V HCT channels for compatible A–D HUB75 panels "
                "(conventional two-row panels up to 1/16 scan). No E signal: not HUB75E or "
                "conventional 1/32 scan. Confirm the exact panel pinout, logic thresholds, "
                "ribbon orientation and timing at the panel. The ribbon carries no panel "
                "supply; use separate rated panel power with a low-impedance shared reference."
            ),
        ),
        Assertion(
            code="hub75_reset_disable",
            message=(
                "The 5 V pull-up disables both HCT outputs until the 3.3 V enable "
                "drives the NPN; panel OE is pulled high while disabled. Firmware "
                "must first drive panel OE high, configure RGB, address, CLK and LAT, "
                "and enable only while both rails are stable. Disable before either rail "
                "is removed; do not drive an unpowered panel or unpowered buffer. Verify "
                "the 10k blanking pull-up against the panel input and test startup/cable timing. "
                "At 3.3 V the 4.7k base drive is approximately 0.53 mA; the "
                "10k collector pull-up draws at most 0.55 mA at 5.5 V. HCT VIH is 2 V "
                "and VIL is 0.8 V at 4.5–5.5 V. No 5 V pull-up reaches an MCU pin."
            ),
        ),
    ),
).model_copy(update={
    "external_interface_protocols": ("hub75",),
    "placement_constraints": tuple(
        Placement(kind="owned_pin_local", role="decoupling", parameters={
            "anchor_role": "level_shifter", "anchor_index": index, "member_index": index,
            "owner_pin": "20", "member_pin": "1", "max_mm": 3.0,
            "max_route_length_mm": 6.0, "min_route_width_mm": 0.2,
            "plane_owner_pin": "10", "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }) for index in range(2)
    ),
    "source_documents": (
        Source(
            url=_JSM_HCT245_DATASHEET,
            title="JSMSEMI SN74HCT245PWR-JSM octal bus transceiver",
            revision="V1.0", reviewed_date="2026-12-14",
            sections=("Recommended operating conditions", "Electrical characteristics", "Function table"),
        ),
        Source(
            url="https://www.onsemi.com/pdf/datasheet/mmbt3904lt1-d.pdf",
            title="onsemi MMBT3904L NPN transistor",
            revision="Rev 15", reviewed_date="2026-09-11",
            sections=("SOT-23: base 1, emitter 2, collector 3", "Electrical characteristics"),
        ),
    ),
    # Controller-side logic allocation only; the panel has its own power budget.
    "supply_current_reservations_a": {"vdd_5v": 0.1},
})

_WS2812_OUTPUT_BANK_PIXELS = 16


def ws2812_output_reservation_a(quantity: int) -> float:
    """Reserve 60 mA/pixel plus 20 mA of buffer and planning margin."""
    return 0.02 + 0.06 * quantity


WS2812_OUTPUT = _recipe(
    recipe="ws2812-output@2",
    family="ws2812-output",
    exact="WS2812B-B/T",
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=(4.75, 5.25)),
        Port(name="gnd", direction="power"),
        Port(name="data_in", direction="input"),
        Port(name="data_out", direction="output", required=False),
    ),
    internal=("data_shifted", "data_series"),
    parameters={"quantity": 1},
    allowed={"quantity": tuple(range(1, 501))},
    parts=(
        _part(
            "led",
            "D",
            "WS2812B-B/T",
            "ws2812b:WS2812B-B_W",
            "ws2812b:LED-SMD_4P-L5.0-W5.0-TL_WS2812B-B",
            mpn="WS2812B-B/T",
        ),
        _part(
            "level_shifter", "U", "SN74AHCT1G125DBVR",
            "74xGxx:74AHCT1G125", "Package_TO_SOT_SMD:SOT-23-5",
            mpn="SN74AHCT1G125DBVR",
        ),
        _interface_cap("decoupling", "100nF 16V X7R"),
        _interface_cap("buffer_decoupling", "100nF 16V X7R"),
        _passive("data_pulldown", "R", "100k"),
        _passive("series_resistor", "R", "330R"),
        _part("bulk", "C", "22uF 25V X7R", "Device:C", "Capacitor_SMD:C_1210_3225Metric",
              mpn="GRM32ER71E226KE15L"),
    ),
    pins=(
        Pin(role="led", pin="1", net="vdd"),
        Pin(role="led", pin="2", net="data_out"),
        Pin(role="led", pin="3", net="gnd"),
        Pin(role="led", pin="4", net="data_series"),
        Pin(role="level_shifter", pin="1", net="gnd"),
        Pin(role="level_shifter", pin="2", net="data_in"),
        Pin(role="level_shifter", pin="3", net="gnd"),
        Pin(role="level_shifter", pin="4", net="data_shifted"),
        Pin(role="level_shifter", pin="5", net="vdd"),
        Pin(role="buffer_decoupling", pin="1", net="vdd"),
        Pin(role="buffer_decoupling", pin="2", net="gnd"),
        Pin(role="data_pulldown", pin="1", net="data_in"),
        Pin(role="data_pulldown", pin="2", net="gnd"),
        Pin(role="series_resistor", pin="1", net="data_shifted"),
        Pin(role="series_resistor", pin="2", net="data_series"),
        Pin(role="decoupling", pin="1", net="vdd"),
        Pin(role="decoupling", pin="2", net="gnd"),
        Pin(role="bulk", pin="1", net="vdd"),
        Pin(role="bulk", pin="2", net="gnd"),
    ),
    source=Source(
        url="https://datasheet.lcsc.com/datasheet/pdf/bc8264a6d62c958a89e25ec8cc82b690.pdf?productCode=C2761795",
        title="Worldsemi WS2812B V5",
        revision="V5",
        reviewed_date="2026-09-16",
        sections=("PIN Function", "Cascade Method", "Typical Application Circuit"),
    ),
    assertions=(
        Assertion(
            code="ws2812_logic_level",
            message="SN74AHCT1G125 regenerates TTL-compatible controller data at the LED supply. "
            "Use 5 V ±5% at every LED, a controller VOH >= 2.0 V / VOL <= 0.8 V "
            "and input transitions <= 20 ns/V. DOUT is a 5 V domain, not a generic 3.3 V input. "
            "Hold DATA low through power-up/down and use the fitted V5 revision and timing.",
        ),
        Assertion(
            code="ws2812_power_distribution",
            message="Allow 60 mA per pixel for full-white/startup plus 20 mA for the buffer "
            "and planning margin; this is not a measured current. Place the respective 100 nF "
            "at each LED and buffer; retain at least 10 uF effective per 16-pixel-or-smaller bank "
            "at 5.25 V after tolerance, DC bias and temperature. Route a separate supply and return "
            "branch from the protected source to each bank's bulk capacitor; do not daisy-chain power "
            "through pixel pads or use a data cable to carry load current. Size copper, injection "
            "protection and source against loaded voltage drop, turn-on and temperature. "
            "Verify the assembled array; neither the one-pixel reference nor a brightness cap qualifies it.",
        ),
    ),
).model_copy(update={"supply_current_reservations_a": {"vdd": ws2812_output_reservation_a(1)}})

CH340C_USB_UART = _recipe(
    recipe="ch340c-usb-uart@2",
    family="usb-uart-bridge",
    exact="CH340C",
    aliases=("CH340C USB-UART bridge",),
    ports=(
        Port(name="vbus", direction="power", supply_voltage_range_v=(4.4, 5.25)),
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.15, 5.3)),
        Port(name="gnd", direction="power"),
        Port(name="usb_dp", direction="bidirectional", required=False),
        Port(name="usb_dm", direction="bidirectional", required=False),
        Port(name="tx", direction="output"),
        Port(name="rx", direction="input"),
        Port(name="dtr_n", direction="output", required=False),
        Port(name="rts_n", direction="output", required=False),
    ),
    parameters={"supply_voltage": 3.3},
    allowed={"supply_voltage": (3.3, 5.0)},
    internal=("usb_dp", "usb_dm", "cc1", "cc2", "dp_conn", "dm_conn", "bridge_vcc"),
    parts=(
        _part("bridge", "U", "CH340C", "ch340c:CH340C", "ch340c:SOP-16_L10.0-W3.9-P1.27-LS6.0-BL", mpn="CH340C"),
        _part("connector", "J", "TYPE-C-31-M-12", "usb-c-16p:TYPE-C-31-M-12", "usb-c-16p:USB-C_SMD-TYPE-C-31-M-12_1", mpn="TYPE-C-31-M-12"),
        _part("esd", "U", "USBLC6-2SC6", "st-usblc6-2sc6:USBLC6-2SC6", "st-usblc6-2sc6:SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL", mpn="USBLC6-2SC6"),
        _part("cc_pulldown", "R", "5.1k 1%", "Device:R", _R[1], quantity=2, mpn="RC0603FR-075K1L"),
        _passive("decoupling", "C", "100nF"),
        _passive("v3_cap", "C", "100nF"),
        _part("program_header", "J", "UART-PROG", "Connector_Generic:Conn_01x06", "Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical"),
        _part("attach_switch", "U", "TPS22948DCKR", "tps22948dckr:TPS22948DCKR",
              "tps22948dckr:SC-70-6_L2.0-W1.3-P0.65-LS2.1-BR", mpn="TPS22948DCKR",
              datasheet="https://www.ti.com/lit/ds/symlink/tps22948.pdf"),
        _passive("attach_pulldown", "R", "100k"),
        _passive("supply_discharge", "R", "4.7k"),
        _passive("switch_input_bypass", "C", "1uF 10V X7R"),
        _passive("vbus_clamp_bypass", "C", "100nF 50V X7R"),
    ),
    pins=(
        Pin(role="bridge", pin="1", net="gnd"), Pin(role="bridge", pin="2", net="tx"),
        Pin(role="bridge", pin="3", net="rx"), Pin(role="bridge", pin="4", net="bridge_vcc"),
        Pin(role="bridge", pin="5", net="usb_dp"), Pin(role="bridge", pin="6", net="usb_dm"),
        Pin(role="bridge", pin="13", net="dtr_n"), Pin(role="bridge", pin="14", net="rts_n"),
        Pin(role="bridge", pin="16", net="bridge_vcc"),
        Pin(role="connector", pin="A4B9", net="vbus"), Pin(role="connector", pin="B4A9", net="vbus"),
        Pin(role="connector", pin="A1B12", net="gnd"), Pin(role="connector", pin="B1A12", net="gnd"),
        Pin(role="connector", pin="A5", net="cc1"), Pin(role="connector", pin="B5", net="cc2"),
        Pin(role="connector", pin="A6", net="dp_conn"), Pin(role="connector", pin="B6", net="dp_conn"),
        Pin(role="connector", pin="A7", net="dm_conn"), Pin(role="connector", pin="B7", net="dm_conn"),
        *(Pin(role="connector", pin=str(pin), net="gnd") for pin in range(1, 5)),
        Pin(role="cc_pulldown", index=0, pin="1", net="cc1"), Pin(role="cc_pulldown", index=0, pin="2", net="gnd"),
        Pin(role="cc_pulldown", index=1, pin="1", net="cc2"), Pin(role="cc_pulldown", index=1, pin="2", net="gnd"),
        Pin(role="esd", pin="1", net="dm_conn"), Pin(role="esd", pin="3", net="dp_conn"),
        Pin(role="esd", pin="2", net="gnd"), Pin(role="esd", pin="5", net="vbus"),
        Pin(role="esd", pin="6", net="usb_dm"), Pin(role="esd", pin="4", net="usb_dp"),
        Pin(role="decoupling", pin="1", net="bridge_vcc"), Pin(role="decoupling", pin="2", net="gnd"),
        Pin(role="v3_cap", pin="1", net="bridge_vcc"), Pin(role="v3_cap", pin="2", net="gnd"),
        Pin(role="attach_switch", pin="1", net="vdd"), Pin(role="attach_switch", pin="2", net="gnd"),
        Pin(role="attach_switch", pin="3", net="vbus"), Pin(role="attach_switch", pin="6", net="bridge_vcc"),
        Pin(role="attach_pulldown", pin="1", net="vbus"), Pin(role="attach_pulldown", pin="2", net="gnd"),
        Pin(role="supply_discharge", pin="1", net="bridge_vcc"), Pin(role="supply_discharge", pin="2", net="gnd"),
        Pin(role="switch_input_bypass", pin="1", net="vdd"), Pin(role="switch_input_bypass", pin="2", net="gnd"),
        Pin(role="vbus_clamp_bypass", pin="1", net="vbus"), Pin(role="vbus_clamp_bypass", pin="2", net="gnd"),
        Pin(role="program_header", pin="1", net="gnd"), Pin(role="program_header", pin="2", net="vdd"),
        Pin(role="program_header", pin="3", net="tx"), Pin(role="program_header", pin="4", net="rx"),
        Pin(role="program_header", pin="5", net="dtr_n"), Pin(role="program_header", pin="6", net="rts_n"),
    ),
    no_connects=(
        *(NoConnect(role="bridge", pin=pin) for pin in ("7", "8", "9", "10", "11", "12", "15")),
        NoConnect(role="connector", pin="A8"), NoConnect(role="connector", pin="B8"),
        NoConnect(role="attach_switch", pin="4"), NoConnect(role="attach_switch", pin="5"),
    ),
    source=Source(
        url="https://www.wch-ic.com/downloads/CH340DS1_PDF.html",
        title="CH340 data sheet", revision="3D", reviewed_date="2026-10-11",
        sections=("5.1 Clock, Reset, Power, Connection", "6.2 5V Electrical Parameters", "6.3 3.3V Electrical Parameters", "7.6 Connect to MCU Serial Port, Unified Power Supply", "7.7 Connect to MCU, Supply Power to Each, and Prevent Flooding in Both Directions"),
    ),
    assertions=(Assertion(code="usb_uart_complete_device", message="Actual 5 V connector VBUS enables the CH340C supply switch; do not substitute an always-on rail or connect negotiated PD VBUS. The UART header VDD is an external supply input, not a USB regulator output. Allow for switch drop: use 3.15–3.6 V in 3.3 V mode or 4.05–5.3 V in 5 V mode. With an independently powered UART peer, use power-off isolation unless it can be guaranteed that neither device drives the other while it is off. The 3.3 V reference ties V3 to switched VCC; 5 V mode needs different artwork with V3 isolated and bypassed. Verify attach/detach and both plug orientations."),),
)
CH340C_USB_UART = CH340C_USB_UART.model_copy(update={
    "external_interface_protocols": ("usb",),
    "supply_current_reservations_a": {"vdd": 0.025, "vbus": 0.001},
    "placement_constraints": (*CH340C_USB_UART.placement_constraints, usb_pair_placement("bridge")),
    "source_documents": (*CH340C_USB_UART.source_documents, Source(
        url="https://www.ti.com/lit/ds/symlink/tps22948.pdf",
        title="TI TPS22948 load switch", revision="SLVSEZ7A", reviewed_date="2026-12-14",
        sections=("5 Pin Configuration", "6.3 Recommended Operating Conditions", "8.3.5 ON Pin", "10 Power Supply Recommendations"),
    )),
})


def expand_ch340c_usb_uart(resolved):
    """Select the manufacturer's V3 topology without changing external rails."""
    from .registry import expand_static_definition

    definition = CH340C_USB_UART
    supply_voltage = resolved.parameters["supply_voltage"]
    if supply_voltage == 5.0:
        definition = definition.model_copy(
            update={
                "internal_nets": (*definition.internal_nets, "v3"),
                "pins": tuple(
                    pin.model_copy(update={"net": "v3"})
                    if (pin.role, pin.pin) in {("bridge", "4"), ("v3_cap", "1")}
                    else pin
                    for pin in definition.pins
                ),
            }
        )
    elif supply_voltage != 3.3:
        raise ValueError(f"recipe {definition.recipe} supply_voltage must be 3.3 or 5.0")
    optional = {
        "dtr_n": (("bridge", "13"), ("program_header", "5")),
        "rts_n": (("bridge", "14"), ("program_header", "6")),
    }
    absent = tuple(
        pin
        for port, pins in optional.items()
        if port not in resolved.selection.port_bindings
        for pin in pins
    )
    if absent:
        absent_pins = set(absent)
        definition = definition.model_copy(
            update={
                "pins": tuple(
                    pin for pin in definition.pins
                    if (pin.role, pin.pin) not in absent_pins
                ),
                "no_connects": (
                    *definition.no_connects,
                    *(NoConnect(role=role, pin=pin) for role, pin in absent),
                ),
            }
        )
    return expand_static_definition(definition, resolved)


def ws2812_output_definition(quantity: int, *, export_data_out: bool) -> RecipeDefinition:
    """Realize local power banks and a data chain with just one outward DOUT."""
    if type(quantity) is not int or not 1 <= quantity <= 500:
        raise ValueError("ws2812-output quantity must be an integer from 1 to 500")
    definition = WS2812_OUTPUT
    cascade = tuple(f"pixel_{index}_data" for index in range(1, quantity))
    bank_anchors = range(0, quantity, _WS2812_OUTPUT_BANK_PIXELS)
    pins = [
        pin for pin in definition.pins if pin.role not in {"led", "decoupling", "bulk"}
    ]
    pins.extend(
        Pin(role="bulk", index=index, pin=pin, net=net)
        for index in range(len(bank_anchors))
        for pin, net in (("1", "vdd"), ("2", "gnd"))
    )
    for index in range(quantity):
        pins.extend(
            (
                Pin(role="led", index=index, pin="1", net="vdd"),
                Pin(role="led", index=index, pin="3", net="gnd"),
                Pin(
                    role="led", index=index, pin="4",
                    net="data_series" if index == 0 else cascade[index - 1],
                ),
                Pin(role="decoupling", index=index, pin="1", net="vdd"),
                Pin(role="decoupling", index=index, pin="2", net="gnd"),
            )
        )
        if index < quantity - 1:
            pins.append(Pin(role="led", index=index, pin="2", net=cascade[index]))
        elif export_data_out:
            pins.append(Pin(role="led", index=index, pin="2", net="data_out"))
    no_connects = (
        ()
        if export_data_out
        else (NoConnect(role="led", index=quantity - 1, pin="2"),)
    )
    reservation = ws2812_output_reservation_a(quantity)
    quantities = {"led": quantity, "decoupling": quantity, "bulk": len(bank_anchors)}
    return definition.model_copy(update={
        "parts": tuple(
            group.model_copy(update={"quantity": count})
            if (count := quantities.get(group.role)) is not None else group
            for group in definition.parts
        ),
        "pins": tuple(pins),
        "internal_nets": (*definition.internal_nets, *cascade),
        "no_connects": no_connects,
        "supply_current_reservations_a": {"vdd": reservation},
        "electrical_assertions": (*definition.electrical_assertions, Assertion(
            code="ws2812_bank_current",
            message=(f"{quantity} pixel(s), {len(bank_anchors)} power bank(s): "
                     f"reserve {reservation:.2f} A on VDD before source headroom."),
        )),
        "placement_constraints": (
            Placement(kind="owned_pin_local", role="buffer_decoupling", parameters={
                "anchor_role": "level_shifter", "owner_pin": "5", "member_pin": "1",
                "max_mm": 3.0, "plane_owner_pin": "3", "plane_member_pin": "2",
                "plane_net": "gnd", "max_plane_via_mm": 3.0,
            }),
            *(Placement(kind="owned_pin_local", role=role, parameters={
                "anchor_role": "led", "anchor_index": anchor, "member_index": index,
                "owner_pin": "1", "member_pin": "1", "max_mm": maximum,
                "plane_owner_pin": "3", "plane_member_pin": "2",
                "plane_net": "gnd", "max_plane_via_mm": 3.0,
            }) for role, indices, maximum in (
                ("decoupling", range(quantity), 3.0), ("bulk", bank_anchors, 8.0)
            ) for index, anchor in enumerate(indices)),
        ),
    })


def expand_ws2812_output(resolved):
    from .registry import expand_static_definition

    definition = ws2812_output_definition(
        resolved.parameters["quantity"],
        export_data_out="data_out" in resolved.selection.port_bindings,
    )
    return expand_static_definition(definition, resolved)


WAVE_C_INTERFACE_RECIPES = (
    SN65HVD230_CAN_NODE,
    MAX3485_RS485_NODE,
    DRV8833_DUAL_MOTOR,
    PCA9685_SERVO_BANK,
    TCA9555_GPIO_EXPANDER,
    ADS1115_I2C_ADC,
    HUB75_SN74HCT245_INTERFACE,
    WS2812_OUTPUT,
    CH340C_USB_UART,
)
