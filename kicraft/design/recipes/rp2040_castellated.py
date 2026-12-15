"""RP2040 reference core with native USB and two fabricated GPIO banks."""

from kicraft.design.recipe_versions import RP2040_CASTELLATED_RECIPE

from .models import (
    RecipeComponentGroup as Group,
    RecipeElectricalAssertion as Assertion,
    RecipePinSpec as Pin,
    RecipePort as Port,
    RecipeSourceDocument as SourceDocument,
)
from .rp2040_minimal_v2 import _RP2040_MINIMAL_V6_CASTELLATED, _local

FLASH = "W25Q32JVSSIQ"
FLASH_SOURCE = "https://www.lcsc.com/datasheet/C179173.pdf"
VREG_CAP = "CC0805KKX7R0BB105"
USB_SERIES = "RT0402FRE0727RL"
QSPI_CONTACTS = (("56", "1"), ("55", "2"), ("54", "3"), ("53", "5"), ("52", "6"), ("51", "7"))

_BASE = _RP2040_MINIMAL_V6_CASTELLATED
_OVERRIDES = {
    "flash": dict(value=FLASH, mpn=FLASH, datasheet=FLASH_SOURCE, sourcing_note=(
        "32 Mbit SS 208-mil SOIC-8; select a W25Q32JV-compatible RP2040 boot2 and set "
        "firmware flash size to 4 MiB. Use a conservative SPI clock until write, erase, "
        "cold boot and XIP have been verified on the assembled board."
    )),
    **{role: dict(mpn=VREG_CAP, footprint="Capacitor_SMD:C_0805_2012Metric")
       for role in ("dvdd_decoupling", "vreg_input_bypass")},
    **{role: dict(mpn="RC0402FR-071KL") for role in ("xout_resistor", "bootsel_resistor")},
    **{role: dict(mpn="RC0402FR-0710KL") for role in ("reset_pullup", "flash_cs_pullup")},
}


def _series(port):
    return Group(
        role=f"{port}_series", reference_prefix="R", value="27R", symbol="Device:R",
        footprint="Resistor_SMD:R_0402_1005Metric", sheet_role="mcu", mpn=USB_SERIES,
    )


def _pin_net(pin):
    if pin.role == "mcu" and pin.net in ("usb_dm", "usb_dp"):
        return f"{pin.net}_raw"
    if pin.role in ("cast_left", "cast_right") and pin.net in ("usb_dm", "usb_dp", "vdd"):
        # The USB receptacle is the only USB interface and supplies the board.
        # Edge contacts not used for GPIO are grounded, never USB stubs or power outputs.
        return "gnd"
    return pin.net


RP2040_CASTELLATED = _BASE.model_copy(update={
    "recipe": RP2040_CASTELLATED_RECIPE,
    "family": "rp2040-usb-c-castellated",
    # This composite is selected by its circuit family, not by the bare silicon identity.
    "exact_part": None,
    "identity_aliases": (),
    "protected_aliases": (),
    "parameter_defaults": {},
    "allowed_parameters": {},
    "ports": (
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.135, 3.6)),
        Port(name="gnd", direction="power"),
        Port(name="usb_dm", direction="bidirectional"),
        Port(name="usb_dp", direction="bidirectional"),
    ),
    "internal_nets": (
        *_BASE.internal_nets, "usb_dm_raw", "usb_dp_raw", *(f"gpio{i}" for i in range(30)),
    ),
    "allocatable_pins": (),
    "fixed_port_pins": {},
    "parts": (
        *(group.model_copy(update=_OVERRIDES[group.role]) if group.role in _OVERRIDES else group
          for group in _BASE.parts),
        *(_series(port) for port in ("usb_dm", "usb_dp")),
    ),
    "pins": (
        *(pin.model_copy(update={"net": net}) if (net := _pin_net(pin)) != pin.net else pin
          for pin in _BASE.pins),
        *(pin for port in ("usb_dm", "usb_dp") for pin in (
            Pin(role=f"{port}_series", pin="1", net=f"{port}_raw"),
            Pin(role=f"{port}_series", pin="2", net=port),
        )),
    ),
    "placement_constraints": (
        *_BASE.placement_constraints,
        *(_local("flash", "mcu", mcu, flash, max_mm=12.0, width=0.15)
          for mcu, flash in QSPI_CONTACTS),
        _local("usb_dm_series", "mcu", "46", max_mm=2.5, width=0.15),
        _local("usb_dp_series", "mcu", "47", max_mm=2.5, width=0.15),
    ),
    "electrical_assertions": (
        *_BASE.electrical_assertions[:2],
        Assertion(code="rp2040_castellated_assembly", message=(
            "Use a four-layer stack with a continuous ground reference, provision two-sided "
            "assembly and fill, planarize and cap any vias in the exposed pad. Place both "
            "1 μF X7R VREG capacitors at their owning RP2040 pins; verify the datasheet VREG "
            "capacitance and ESR window over bias, tolerance, aging and temperature. "
            "Specify plated half-holes at both declared edge datums in the fabrication order. "
            "The 1.0 mm drill and 2.54 mm pitch are compatible with the reviewed 0.5 mm minimum "
            "hole diameter and hole-to-hole clearance; use a board at least 0.6 mm thick. "
            "Verify USB impedance, "
            "oscillator start-up and flash boot on the actual stackup."
        )),
    ),
    "source_documents": (
        *_BASE.source_documents[:3],
        SourceDocument(
            url=FLASH_SOURCE, title="Winbond W25Q32JV 3 V 32 Mbit Serial Flash Memory",
            revision="G, 2018-03-27", reviewed_date="2026-12-15",
            sections=("3. Pin Configurations", "9. Electrical Characteristics", "10.2 SOIC-8 SS", "11. Ordering Information"),
        ),
        SourceDocument(
            url="https://jlcpcb.com/capabilities/pcb-capabilities",
            title="PCB Manufacturing Capabilities", revision="2026-12-15",
            reviewed_date="2026-12-15", sections=("Min. Castellated Holes",),
        ),
    ),
})
