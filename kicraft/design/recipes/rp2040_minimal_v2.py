"""RP2040 minimal recipe on the composable port and ownership contract."""

from kicraft.design.recipe_versions import RP2040_ACTIVE_RECIPE, RP2040_PINNED_RECIPE

from .models import (
    RecipeComponentGroup as Group,
    RecipeAllocatablePin as AllocatablePin,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as PlacementConstraint,
    RecipePort as Port,
    RecipeSourceDocument as SourceDocument,
    usb_pair_placement,
)
from .rp2040_minimal import RP2040_CORE


_INTERNAL_NETS = (
    "QSPI_CS",
    "QSPI_SCLK",
    "QSPI_SD0",
    "QSPI_SD1",
    "QSPI_SD2",
    "QSPI_SD3",
    "XIN",
    "XOUT_RAW",
    "XOUT",
    "DVDD_1V1",
    "bootsel",
    "run",
    "swdio",
    "swclk",
)
RP2040_USB_PINS = ("46", "47")
_SWD_PINS = ("24", "25")
_UART_PINS = {"uart_tx": "2", "uart_rx": "3"}
_CASTELLATION_ROLES = frozenset({"cast_left", "cast_right"})


RP2040_MINIMAL_V3: RecipeDefinition = RP2040_CORE.model_copy(
    update={
        "recipe": "rp2040-minimal@3",
        "family": "rp2040",
        "exact_part": "RP2040",
        "default_for_family": True,
        "maturity": "production",
        "identity_aliases": (
            "RP2040",
            "MCU_RaspberryPi:RP2040",
        ),
        "protected_aliases": ("Raspberry Pi RP2040",),
        "parameter_defaults": {
            "native_usb": True,
            "programming": "native_usb",
            "flash_mbit": 16,
            "logic_voltage_v": 3.3,
            "consumer_input_max_v": 3.3,
            "gpio_exposed": 30,
        },
        "allowed_parameters": {
            "native_usb": (True, False),
            "programming": ("native_usb", "swd"),
            "flash_mbit": (16,),
            "logic_voltage_v": (3.3,),
            "consumer_input_max_v": (3.3,),
            "gpio_exposed": tuple(range(31)),
        },
        "ports": (
            Port(name="vdd", direction="power"),
            Port(name="gnd", direction="power"),
            Port(name="usb_dm", direction="bidirectional", required=False),
            Port(name="usb_dp", direction="bidirectional", required=False),
            Port(name="uart_tx", direction="output", required=False),
            Port(name="uart_rx", direction="input", required=False),
            *(
                Port(name=f"gpio{index}", direction="bidirectional", required=False)
                for index in range(30)
            ),
        ),
        "internal_nets": _INTERNAL_NETS,
        "pins": tuple(
            pin.model_copy(
                update={
                    "net": (
                        "vdd"
                        if pin.net == "3V3"
                        else "gnd"
                        if pin.net == "GND"
                        else "usb_dm"
                        if pin.net == "USB_DM"
                        else "usb_dp"
                        if pin.net == "USB_DP"
                        else pin.net.lower()
                        if pin.net.startswith("GPIO")
                        else pin.net
                    )
                }
            )
            for pin in RP2040_CORE.pins
        ),
        "placement_constraints": (
            usb_pair_placement("mcu"),
            PlacementConstraint(
                kind="decoupling_proximity",
                role="io_decoupling",
                parameters={"anchor_role": "mcu", "max_mm": 3.0},
            ),
            PlacementConstraint(
                kind="crystal_proximity",
                role="crystal",
                parameters={"anchor_role": "mcu", "max_mm": 8.0},
            ),
        ),
        "electrical_assertions": (
            Assertion(
                code="rp2040_bootsel_access",
                message="QSPI chip select reaches ground only through the physical 1 kΩ BOOTSEL path",
            ),
            Assertion(
                code="rp2040_native_usb_programming",
                message="When native_usb is enabled, RP2040 USB D-/D+ reach one physical USB data connector.",
            ),
            Assertion(
                code="rp2040_swd_recovery",
                message="When native_usb is disabled, SWDIO, SWCLK, RUN, VTREF, and ground reach a physical SWD header.",
            ),
        ),
        "source_documents": (
            SourceDocument(
                url="https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf",
                title="RP2040 Datasheet",
                revision="build-date 2025-02-20",
                reviewed_date="2026-10-11",
                sections=("1.4.2 Pin Descriptions", "1.4.3 GPIO Functions", "2.3.3 Debug", "2.7 Boot Sequence", "2.9 Power Supplies", "4.2 UART"),
            ),
            SourceDocument(
                url="https://datasheets.raspberrypi.com/rp2040/hardware-design-with-rp2040.pdf",
                title="Hardware design with RP2040",
                revision="release 2, build-date 2026-08-20",
                reviewed_date="2026-10-11",
                sections=("2.1 Power", "2.2 Flash storage", "2.3 Crystal oscillator", "2.4.1 USB", "3.3.2 Debug – SWD"),
            ),
            SourceDocument(
                url="https://abracon.com/datasheets/ABM8-272-T3.pdf",
                title="ABM8-272-T3 crystal specifications and mechanical dimensions",
                revision="Drawing 456603 revision B, 2024-09-16",
                reviewed_date="2026-09-11",
                sections=("Key Electrical Specifications", "Mechanical Dimensions"),
            ),
        ),
    }
)

RP2040_MINIMAL_V4: RecipeDefinition = RP2040_MINIMAL_V3.model_copy(update={
    "recipe": RP2040_PINNED_RECIPE,
    "allocatable_pins": tuple(
        AllocatablePin(
            role="mcu", pin=pin.pin, gpio=int(pin.net[4:]),
            capabilities=(
                "gpio", "pwm",
                "i2c-sda" if int(pin.net[4:]) % 2 == 0 else "i2c-scl",
                ("spi-miso", "spi-cs", "spi-sclk", "spi-mosi")[int(pin.net[4:]) % 4],
                *(("uart-tx",) if int(pin.net[4:]) % 4 == 0 else ()),
                *(("uart-rx",) if int(pin.net[4:]) % 4 == 1 else ()),
                *(("adc",) if int(pin.net[4:]) >= 26 else ()),
            ),
        )
        for pin in RP2040_MINIMAL_V3.pins
        if pin.role == "mcu" and pin.net.startswith("gpio") and pin.net[4:].isdigit()
    ),
    "fixed_port_pins": _UART_PINS,
})

_FLASH_MPN = "W25Q16RVCSJQ"
_FLASH_SOURCE = (
    "https://www.winbond.com/hq/product/code-storage-flash/qspi-nor/w25q-rv"
    "?__locale=en&partNo=W25Q16RVCSJQ"
)
_AP2112_SOURCE = "https://www.diodes.com/assets/Datasheets/AP2112.pdf"


def _capacitor(role, value, mpn, package="0402_1005"):
    return Group(
        role=role, reference_prefix="C", value=value, mpn=mpn, symbol="Device:C",
        footprint=f"Capacitor_SMD:C_{package}Metric", sheet_role="mcu",
    )


_BYPASS_100NF = "GRM155R71C104KA88D"  # X7R, 16 V, ±10%.
_BYPASS_1UF = "GRM188R71C105KA12D"  # X7R, 16 V, ±10%.
_V6_UPDATED_PARTS = {
    "flash": {
        "value": _FLASH_MPN, "mpn": _FLASH_MPN, "datasheet": _FLASH_SOURCE,
        "sourcing_note": (
            "For first bring-up, select Pico SDK boot2_generic_03h (single SPI). For "
            "Quad XIP use an RV-aware boot2 that preserves factory QE or writes SR2 "
            "with 0x31; do not use the JV two-byte 0x01 status write. Qualify cold "
            "boot and XIP with the final firmware; 133 MHz is a flash-device rating."
        ),
    },
    "io_decoupling": {"mpn": _BYPASS_100NF},
    "dvdd_decoupling": {
        "mpn": _BYPASS_1UF, "footprint": "Capacitor_SMD:C_0603_1608Metric",
    },
    "bulk_decoupling": {
        "mpn": "GRM21BR71C106KE51L",
        "sourcing_note": "10 µF nominal, X7R, 16 V; check effective capacitance at 3.3 V.",
    },
    "xin_cap": {"mpn": "GRM1555C1H150FA01D"},  # C0G, 50 V, ±1%.
    "xout_cap": {"mpn": "GRM1555C1H150FA01D"},
}

_V6_EXTRA_PARTS = (
    _capacitor("vreg_input_bypass", "1uF", _BYPASS_1UF, "0603_1608"),
    _capacitor("dvdd_23_bypass", "100nF", _BYPASS_100NF),
    _capacitor("dvdd_50_bypass", "100nF", _BYPASS_100NF),
    _capacitor("flash_bypass", "100nF", _BYPASS_100NF),
    Group(
        role="flash_cs_pullup", reference_prefix="R", value="10k", symbol="Device:R",
        footprint="Resistor_SMD:R_0402_1005Metric", sheet_role="mcu",
    ),
)

_V6_EXTRA_PINS = (
    *(pin for role, rail in (
        ("vreg_input_bypass", "vdd"), ("dvdd_23_bypass", "DVDD_1V1"),
        ("dvdd_50_bypass", "DVDD_1V1"), ("flash_bypass", "vdd"),
    ) for pin in (Pin(role=role, pin="1", net=rail), Pin(role=role, pin="2", net="gnd"))),
    Pin(role="flash_cs_pullup", pin="1", net="vdd"),
    Pin(role="flash_cs_pullup", pin="2", net="QSPI_CS"),
)


def _local(role, anchor, pin, contact="1", *, index=0, max_mm=3.0,
           width=0.18, ground_pin=None):
    parameters = {
        "anchor_role": anchor, "owner_pin": pin, "member_pin": contact,
        "member_index": index, "max_mm": max_mm, "max_route_length_mm": max_mm,
        "min_route_width_mm": width,
    }
    if ground_pin is not None:
        parameters.update(
            plane_owner_pin=ground_pin, plane_member_pin="2", plane_net="gnd",
            max_plane_via_mm=1.0,
        )
    return PlacementConstraint(kind="owned_pin_local", role=role, parameters=parameters)


_V6_LOCAL = (
    *(_local("io_decoupling", "mcu", pin, index=i, ground_pin="57")
      for i, pin in enumerate(("1", "10", "22", "33", "42", "49", "43", "48"))),
    _local("vreg_input_bypass", "mcu", "44", ground_pin="57"),
    _local("dvdd_decoupling", "mcu", "45", ground_pin="57"),
    _local("dvdd_23_bypass", "mcu", "23", ground_pin="57"),
    _local("dvdd_50_bypass", "mcu", "50", ground_pin="57"),
    _local("flash_bypass", "flash", "8", ground_pin="4"),
    _local("flash_cs_pullup", "flash", "1", "2", width=0.15),
    _local("bootsel_resistor", "flash", "1", width=0.15),
    _local("crystal", "mcu", "20", max_mm=4.0, width=0.15),
    _local("xout_resistor", "mcu", "21", max_mm=2.5, width=0.15),
    _local("crystal", "xout_resistor", "2", "3", max_mm=4.0, width=0.15),
    _local("xin_cap", "crystal", "1", max_mm=2.5, width=0.15),
    _local("xout_cap", "crystal", "3", max_mm=2.5, width=0.15),
)

# Optional bus-powered reference assembly; when absent the host still owns
# the receptacle and feeds the 3.3 V rail, just as in the integrated core.
_USB_RECEPTACLE_PARTS = (
    Group(
        role="usb_receptacle", reference_prefix="J", value="USB Micro-B", mpn="1050170001",
        symbol="Connector:USB_B_Micro", sheet_role="mcu",
        footprint="Connector_USB:USB_Micro-B_Molex-105017-0001",
        datasheet="https://www.molex.com/en-us/products/part-detail/1050170001",
    ),
    Group(
        role="usb_esd", reference_prefix="U", value="USBLC6-2SC6", mpn="USBLC6-2SC6",
        symbol="st-usblc6-2sc6:USBLC6-2SC6", sheet_role="mcu",
        footprint="st-usblc6-2sc6:SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL",
        datasheet="https://www.st.com/resource/en/datasheet/usblc6-2.pdf",
    ),
    Group(
        role="usb_regulator", reference_prefix="U", value="AP2112K-3.3",
        mpn="AP2112K-3.3TRG1", symbol="Regulator_Linear:AP2112K-3.3",
        footprint="Package_TO_SOT_SMD:SOT-23-5", sheet_role="mcu",
        datasheet=_AP2112_SOURCE,
        sourcing_note=(
            "USB bus powered: VDD is the regulator output in this mode. "
            "Do not attach a second power source or a load to VDD; limit total USB "
            "current to the negotiated budget and check inrush and suspend current."
        ),
    ),
    _capacitor("vbus_bypass", "2.2uF", "GRM188R71C225KE15D", "0603_1608"),
)
_USB_RECEPTACLE_NETS = ("VBUS", "vdd", "usb_dm", "usb_dp", "dm_conn", "dp_conn")
_USB_RECEPTACLE_PINS = (
    *(Pin(role=role, pin=pin, net=net) for role, pins in (
        ("usb_receptacle", (
            ("1", "VBUS"), ("2", "dm_conn"), ("3", "dp_conn"),
            ("5", "gnd"), ("6", "gnd"),
        )),
        ("usb_esd", (
            ("1", "dm_conn"), ("2", "gnd"), ("3", "dp_conn"), ("4", "usb_dp"),
            ("5", "VBUS"), ("6", "usb_dm"),
        )),
        ("usb_regulator", (("1", "VBUS"), ("2", "gnd"), ("3", "VBUS"), ("5", "vdd"))),
        ("vbus_bypass", (("1", "VBUS"), ("2", "gnd"))),
    ) for pin, net in pins),
)


_RP2040_MINIMAL_V6_CASTELLATED = RP2040_MINIMAL_V4.model_copy(update={
    "recipe": RP2040_ACTIVE_RECIPE,
    "parameter_defaults": {
        **RP2040_MINIMAL_V4.parameter_defaults, "breakout_style": "none", "usb_receptacle": False,
    },
    "allowed_parameters": {
        **RP2040_MINIMAL_V4.allowed_parameters,
        "breakout_style": ("none", "castellated"),
        "usb_receptacle": (True, False),
    },
    "parts": (
        *(p.model_copy(update=_V6_UPDATED_PARTS[p.role]) if p.role in _V6_UPDATED_PARTS else p
          for p in RP2040_MINIMAL_V4.parts),
        *_V6_EXTRA_PARTS,
    ),
    "pins": (*RP2040_MINIMAL_V4.pins, *_V6_EXTRA_PINS),
    "ports": tuple(
        p.model_copy(update={"required": False, "supply_voltage_range_v": (3.135, 3.6)})
        if p.name == "vdd" else p
        for p in RP2040_MINIMAL_V4.ports
    ),
    "placement_constraints": (
        *(r for r in RP2040_MINIMAL_V4.placement_constraints if r.kind != "decoupling_proximity"),
        *_V6_LOCAL,
    ),
    "electrical_assertions": (
        *RP2040_MINIMAL_V4.electrical_assertions,
        Assertion(code="rp2040_reference_assembly", message=(
            "The four-layer reference requires two-sided assembly and resin-filled, "
            "planarized and copper-capped vias under exposed pad 57. Tenting alone is "
            "not sufficient. Verify oscillator startup, flash boot and USB impedance "
            "on the finished stackup."
        )),
    ),
    "source_documents": (
        *RP2040_MINIMAL_V4.source_documents,
        SourceDocument(
            url=_FLASH_SOURCE, title="Winbond W25Q16RVCSJQ", revision="Industrial status P",
            reviewed_date="2026-12-14", sections=("Product Spec",),
        ),
        SourceDocument(
            url="https://www.anglia.com/registration/pcn_ptn/docs/ptn/PTNW25Q16J280126%20(2).pdf",
            title="Winbond W25Q16/32JV to W25Q16/32RV migration guide",
            revision="AN0000070 rev 1.2 / Z200-PCN-DM202601-03-A", reviewed_date="2026-12-14",
            sections=("2. Status register writes", "4.2 Part Number Comparison", "4.3 Status Register Comparison"),
        ),
    ),
})

RP2040_MINIMAL_V6: RecipeDefinition = _RP2040_MINIMAL_V6_CASTELLATED.model_copy(update={
    "parts": tuple(part for part in _RP2040_MINIMAL_V6_CASTELLATED.parts if part.role not in _CASTELLATION_ROLES),
    "pins": tuple(pin for pin in _RP2040_MINIMAL_V6_CASTELLATED.pins if pin.role not in _CASTELLATION_ROLES),
    "edges": (),
})


def _gpio_index(net):
    return int(net[4:]) if net.startswith("gpio") and net[4:].isdigit() else None


def effective_rp2040_definition(definition, parameters, bindings):
    """Select the physical boundary and reserve the same GPIOs for allocation and expansion."""
    if definition.recipe == RP2040_ACTIVE_RECIPE and parameters["breakout_style"] == "castellated":
        definition = _RP2040_MINIMAL_V6_CASTELLATED
    exposed = parameters["gpio_exposed"]
    if type(exposed) is not int or not 0 <= exposed <= 30:
        raise ValueError(f"recipe {definition.recipe} gpio_exposed must be an integer from 0 to 30")
    bound_uart = {"uart_tx", "uart_rx"}.intersection(bindings)
    if bound_uart and bound_uart != {"uart_tx", "uart_rx"}:
        raise ValueError(f"recipe {definition.recipe} UART bridge mode requires uart_tx and uart_rx together")
    if bound_uart and ({"gpio0", "gpio1"}.intersection(bindings) or exposed != 30):
        raise ValueError(
            f"recipe {definition.recipe} UART bridge mode requires all GPIOs exposed and reserves GPIO0/GPIO1"
        )
    return definition.model_copy(update={
        "allocatable_pins": tuple(pin for pin in definition.allocatable_pins if pin.gpio < exposed),
        "fixed_port_pins": {
            port: pin for port, pin in _UART_PINS.items()
            if any(p.pin == pin and p.gpio < exposed for p in definition.allocatable_pins)
        },
    })



def expand_rp2040_minimal(resolved):
    """Materialize either native USB recovery or a physically complete SWD recovery path."""
    from .registry import expand_static_definition, get_recipe

    bindings = resolved.selection.port_bindings
    definition = effective_rp2040_definition(
        get_recipe(resolved.selection.recipe), resolved.parameters, bindings
    )
    castellated = bool(definition.edges)
    exposed = resolved.parameters["gpio_exposed"]
    unavailable = sorted(
        name for name in bindings
        if (gpio := _gpio_index(name)) is not None and gpio >= exposed
    )
    if unavailable:
        raise ValueError(f"recipe {definition.recipe} binds unexposed GPIOs: {unavailable}")
    if exposed < 30:
        removed = [
            pin for pin in definition.pins
            if (gpio := _gpio_index(pin.net)) is not None and gpio >= exposed
        ]
        definition = definition.model_copy(update={
            "pins": tuple(pin for pin in definition.pins if pin not in removed),
            "no_connects": (*definition.no_connects, *(
                NoConnect(role=pin.role, index=pin.index, pin=pin.pin)
                for pin in removed
            )),
        })
    native_usb = resolved.parameters["native_usb"]
    programming = resolved.parameters["programming"]
    receptacle = resolved.parameters.get("usb_receptacle", False)
    usb_ports = {"usb_dm", "usb_dp"}
    bound_usb = usb_ports.intersection(bindings)
    if receptacle:
        if not native_usb or castellated:
            raise ValueError(f"recipe {definition.recipe} USB receptacle requires native USB without castellations")
        if bound_usb or "vdd" in bindings:
            raise ValueError(f"recipe {definition.recipe} bus-powered USB receptacle owns VDD and both USB data nets")
    elif "vdd" not in bindings:
        raise ValueError(f"recipe {definition.recipe} requires a regulated 3.3 V VDD binding")
    if bound_usb and bound_usb != {"usb_dm", "usb_dp"}:
        raise ValueError(f"recipe {definition.recipe} requires usb_dm and usb_dp together")
    if bound_usb and (
        bindings["usb_dm"] == bindings["usb_dp"]
        or any(bindings[name] in {bindings.get("vdd"), bindings.get("gnd")} for name in bound_usb)
    ):
        raise ValueError(f"recipe {definition.recipe} has shorted USB data or supply nets")
    bound_uart = {"uart_tx", "uart_rx"}.intersection(bindings)
    if bound_uart:
        definition = definition.model_copy(
            update={
                "pins": (
                    *(
                        pin for pin in definition.pins
                        if not (
                            (pin.role == "mcu" and pin.pin in _UART_PINS.values())
                            or (pin.role == "cast_left" and pin.index in {2, 3})
                        )
                    ),
                    *(Pin(role="mcu", pin=pin, net=port) for port, pin in _UART_PINS.items()),
                ),
                "no_connects": (
                    *definition.no_connects,
                    *(NoConnect(role="cast_left", index=index, pin="1")
                      for index in (2, 3) if castellated),
                ),
            }
        )
    # The allocator owns selected MCU pads. In castellated mode the duplicate
    # contact remains recipe-owned and follows the same conductor.
    allocations = {
        allocation.pin: allocation.net for allocation in resolved.selection.pin_allocations
    }
    gpio_nets = {
        f"gpio{pin.gpio}": allocations[pin.pin]
        for pin in definition.allocatable_pins if pin.pin in allocations
    }
    definition = definition.model_copy(update={
        "pins": tuple(
            pin.model_copy(update={"net": gpio_nets[pin.net]})
            if pin.role in _CASTELLATION_ROLES and pin.net in gpio_nets else pin
            for pin in definition.pins
            if not (pin.role == "mcu" and pin.pin in allocations)
            # Without a breakout, an unbound GPIO isn't connected to anything.
            # Keep it allocatable and let the allocator own the unused pad's NC.
            and (castellated or _gpio_index(pin.net) is None or pin.net in bindings)
        ),
    })
    if native_usb:
        if programming != "native_usb" or (not receptacle and bound_usb != usb_ports):
            raise ValueError(
                f"recipe {definition.recipe} native USB requires programming='native_usb' and a complete USB pair"
            )
        # Raspberry Pi hardware guide §2.4.1 requires 27-ohm termination at
        # the MCU, not the generic USB receptacle's 22-ohm pair.
        raw_usb = dict(zip(RP2040_USB_PINS, ("usb_dm_raw", "usb_dp_raw")))
        definition = definition.model_copy(update={
            "internal_nets": (*definition.internal_nets, *raw_usb.values()),
            "parts": (
                *definition.parts,
                *(Group(
                    role=f"{port}_series", reference_prefix="R", value="27R",
                    symbol="Device:R",
                    footprint=(
                        "Resistor_SMD:R_0402_1005Metric" if definition.recipe == RP2040_ACTIVE_RECIPE
                        else "Resistor_SMD:R_0603_1608Metric"
                    ),
                    sheet_role="mcu",
                    mpn="RC0402FR-0727RL" if definition.recipe == RP2040_ACTIVE_RECIPE else None,
                ) for port in ("usb_dm", "usb_dp")),
            ),
            "pins": (
                *(pin.model_copy(update={"net": raw_usb[pin.pin]})
                  if pin.role == "mcu" and pin.pin in raw_usb else pin
                  for pin in definition.pins),
                *(pin for port in ("usb_dm", "usb_dp") for pin in (
                    Pin(role=f"{port}_series", pin="1", net=f"{port}_raw"),
                    Pin(role=f"{port}_series", pin="2", net=port),
                )),
            ),
        })
        if receptacle:
            definition = definition.model_copy(update={
                "ports": tuple(port for port in definition.ports
                               if port.name not in usb_ports and port.name != "vdd"),
                "internal_nets": (*definition.internal_nets, *_USB_RECEPTACLE_NETS),
                "parts": (*definition.parts, *_USB_RECEPTACLE_PARTS),
                "pins": (*definition.pins, *_USB_RECEPTACLE_PINS),
                "no_connects": (
                    *definition.no_connects, NoConnect(role="usb_receptacle", pin="4"),
                    NoConnect(role="usb_regulator", pin="4"),
                ),
            })
        return expand_static_definition(definition, resolved)
    if programming != "swd":
        raise ValueError(
            f"recipe {definition.recipe} native_usb=False requires programming='swd'"
        )
    if bound_usb:
        raise ValueError(
            f"recipe {definition.recipe} native_usb=False cannot bind the RP2040 USB PHY"
        )

    pins = [
        pin
        for pin in definition.pins
        if not (
            (pin.role == "mcu" and pin.pin in RP2040_USB_PINS)
            or (pin.role == "cast_right" and pin.index in {15, 16})
        )
    ]
    pins.extend(
        (
            Pin(role="mcu", pin="24", net="swclk"),
            Pin(role="mcu", pin="25", net="swdio"),
            Pin(role="swd_header", pin="1", net="vdd"),
            Pin(role="swd_header", pin="2", net="gnd"),
            Pin(role="swd_header", pin="3", net="swdio"),
            Pin(role="swd_header", pin="4", net="swclk"),
            Pin(role="swd_header", pin="5", net="run"),
        )
    )
    no_connects = [
        pin
        for pin in definition.no_connects
        if not (pin.role == "mcu" and pin.pin in _SWD_PINS)
    ]
    no_connects.extend(
        (
            NoConnect(role="mcu", pin="46"),
            NoConnect(role="mcu", pin="47"),
            *(NoConnect(role="cast_right", index=index, pin="1")
              for index in (15, 16) if castellated),
            NoConnect(role="swd_header", pin="6"),
        )
    )
    return expand_static_definition(
        definition.model_copy(
            update={
                "parts": (
                    *definition.parts,
                    Group(
                        role="swd_header",
                        reference_prefix="J",
                        value="SWD",
                        symbol="Connector_Generic:Conn_01x06",
                        footprint="Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical",
                        sheet_role="mcu",
                    ),
                ),
                "pins": tuple(pins),
                "no_connects": tuple(no_connects),
            }
        ),
        resolved,
    )
