"""Local Bosch BME280 I²C target on a shared 3.3 V logic rail."""
from __future__ import annotations

from kicraft.design.part_identity import reviewed_part

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

_SENSOR = reviewed_part("BME280")
_BYPASSES = (("core_bypass", "8", "7"), ("io_bypass", "6", "1"))
_PULLUPS = (("sda_pullup", "sda"), ("scl_pullup", "scl"))

BME280_I2C = RecipeDefinition(
    recipe="bme280-i2c@1",
    family="bme280",
    exact_part="BME280",
    default_for_family=True,
    maturity="production",
    required_sheet_roles=("sensor",),
    # The 714 µA measurement peak and worst-case simultaneous pull-up load
    # (<1.5 mA at the rail maximum) fit in this planning allocation.
    supply_current_reservations_a={"vdd": 0.003},
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=(3.135, 3.465)),
        Port(name="gnd", direction="power"),
        Port(name="sda", direction="bidirectional"),
        Port(name="scl", direction="input"),
        Port(name="sdo", direction="input", required=False, default_tie="gnd"),
    ),
    parts=(
        Group(
            role="sensor", reference_prefix="U", value="BME280", mpn="BME280",
            symbol=_SENSOR.symbol, footprint=_SENSOR.footprint, sheet_role="sensor",
            datasheet=_SENSOR.manufacturer_sources[0], sourcing_note=f"LCSC {_SENSOR.lcsc}",
        ),
        *(Group(
            role=role, reference_prefix="C", value="100nF", mpn="CL10B104KO8NNNC",
            symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric", sheet_role="sensor",
            sourcing_note="LCSC C66501",
        ) for role, _, _ in _BYPASSES),
        *(Group(
            role=role, reference_prefix="R", value="4.7k", mpn="RC0603FR-074K7L",
            symbol="Device:R", footprint="Resistor_SMD:R_0603_1608Metric", sheet_role="sensor",
        ) for role, _ in _PULLUPS),
    ),
    pins=(
        Pin(role="sensor", pin="1", net="gnd"),
        Pin(role="sensor", pin="2", net="vdd"),  # CSB high from power-on selects I²C.
        Pin(role="sensor", pin="3", net="sda"),
        Pin(role="sensor", pin="4", net="scl"),
        Pin(role="sensor", pin="5", net="sdo"),
        Pin(role="sensor", pin="6", net="vdd"),  # VDDIO
        Pin(role="sensor", pin="7", net="gnd"),
        Pin(role="sensor", pin="8", net="vdd"),  # VDD
        *(Pin(role=role, pin=pin, net=net) for role, _, _ in _BYPASSES
          for pin, net in (("1", "vdd"), ("2", "gnd"))),
        *(Pin(role=role, pin=pin, net=net) for role, signal in _PULLUPS
          for pin, net in (("1", "vdd"), ("2", signal))),
    ),
    placement_constraints=tuple(
        Placement(kind="owned_pin_local", role=role, parameters={
            "anchor_role": "sensor", "owner_pin": power, "member_pin": "1", "max_mm": 3.0,
            "plane_owner_pin": ground, "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }) for role, power, ground in _BYPASSES
    ),
    electrical_assertions=(
        Assertion(code="bme280_i2c_mode_and_address", message=(
            "CSB is hard-wired to VDDIO. Strap SDO to GND for 7-bit address 0x76 (default) "
            "or VDDIO for 0x77; never leave it floating. Keep VDD and VDDIO on the same "
            "regulated 3.3 V rail with independent 100 nF bypasses and both ground pads returned."
        )),
        Assertion(code="bme280_i2c_pullups", message=(
            "SDA and SCL each have a local 4.7 kΩ ±1% pull-up to VDDIO. At 100 kHz, "
            "100 pF per line and one pull-up, the worst-case RC rise time is about 403 ns "
            "(1 µs limit). Recompute rise time and low-state sink current when pulls are "
            "paralleled. Use the same logic rail and do not drive an unpowered sensor."
        )),
    ),
    source_documents=(
        Source(
            url=_SENSOR.manufacturer_sources[0], title="Bosch Sensortec BME280 data sheet",
            revision="BST-BME280-DS001-24, rev. 1.24", reviewed_date="2026-12-18",
            sections=("§1.1 Table 1", "§6.1–6.2", "§6.4 Tables 32–33", "§7.1 Table 35", "§7.2 Fig. 17"),
        ),
    ),
)
