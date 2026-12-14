"""Reviewed actuator carrier recipes whose geometry is a board interface."""
from __future__ import annotations

from kicraft.design.models import BOMAccessory

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

STEPPER_MOTOR_OUTPUT_PROTOCOL = "stepper-motor-output"
A4988_MODE_PORTS = ("ms1", "ms2", "ms3")
A4988_COIL_PORTS = ("coil_1a", "coil_1b", "coil_2a", "coil_2b")


_A4988_SOCKET = RecipeDefinition(
    recipe="a4988-carrier-socket@2",
    family="a4988-driver-socket",
    exact_part="a4988-carrier-socket",
    maturity="production",
    protected_aliases=("A4988 driver socket", "A4988 carrier socket"),
    identity_aliases=("A4988 carrier socket",),
    required_sheet_roles=("interface",),
    external_interface_protocols=(STEPPER_MOTOR_OUTPUT_PROTOCOL,),
    ports=tuple(
        Port(
            name=name, direction=direction,
            supply_voltage_range_v={"vmotor": (8.0, 24.0), "vdd": (3.0, 5.5)}.get(name),
        )
        for name, direction in (
            ("vmotor", "power"), ("vdd", "power"), ("gnd", "power"),
            ("enable_n", "input"), *((port, "input") for port in A4988_MODE_PORTS),
            ("reset_n", "input"), ("sleep_n", "input"), ("step", "input"), ("dir", "input"),
            *((port, "output") for port in A4988_COIL_PORTS),
        )
    ),
    parts=(
        Group(role="carrier_socket", reference_prefix="J", value="A4988 carrier socket", symbol="a4988-carrier-socket:A4988_CARRIER_SOCKET", footprint="a4988-carrier-socket:A4988_CARRIER_SOCKET_POLolu_1182", sheet_role="interface",
              datasheet="https://www.pololu.com/product-info-merged/1182",
              assembly=False,
              accessories=(BOMAccessory(
                  mpn="2.54-1*8P母环保", lcsc="C27438", quantity=2,
                  datasheet="https://www.lcsc.com/product-detail/C27438.html",
              ),),
              sourcing_note="Hand-fit two BOOMELE 3 A, 8.5 mm tall receptacles 12.70 mm apart. "
                            "Supply the Pololu #1182 carrier with 0.025 inch square pins separately."),
        Group(role="motor_terminal", reference_prefix="J", value="WJ126V-5.0-4P", symbol="screw-terminal-5mm-4p:WJ126V-5.0-4P", footprint="screw-terminal-5mm-4p:CONN-TH_4P-P5.00_WJ126V-5.0-4P-1", sheet_role="interface", mpn="WJ126V-5.0-04P-14-00A"),
        Group(role="vm_bulk", reference_prefix="C", value="100uF 50V", symbol="Device:C_Polarized", footprint="Capacitor_THT:CP_Radial_D8.0mm_P3.50mm", sheet_role="interface",
              mpn="EEU-FR1H101", datasheet="https://industrial.panasonic.com/ww/products/pt/aluminum-cap-lead/models/EEUFR1H101",
              sourcing_note="Polar aluminum, 8 x 11.5 mm. At 100 kHz: 870 mA RMS rated ripple, 61 mOhm max impedance. Check actual ripple spectrum and temperature."),
        Group(role="vm_decoupling", reference_prefix="C", value="100nF 50V", symbol="Device:C", footprint="Capacitor_SMD:C_0805_2012Metric", sheet_role="interface", mpn="GRM21BR71H104KA01L"),
        Group(role="enable_pullup", reference_prefix="R", value="4.7k", mpn="RC0603FR-074K7L", symbol="Device:R", footprint="Resistor_SMD:R_0603_1608Metric", sheet_role="interface"),
        Group(role="control_pulldown", reference_prefix="R", value="4.7k", mpn="RC0603FR-074K7L", symbol="Device:R", footprint="Resistor_SMD:R_0603_1608Metric", sheet_role="interface", quantity=5),
    ),
    pins=(
        *(Pin(role="carrier_socket", pin=str(index), net=net) for index, net in enumerate(("enable_n", "ms1", "ms2", "ms3", "reset_n", "sleep_n", "step", "dir", "gnd", "vdd", "coil_1b", "coil_1a", "coil_2a", "coil_2b", "gnd", "vmotor"), 1)),
        Pin(role="motor_terminal", pin="1", net="coil_1a"), Pin(role="motor_terminal", pin="2", net="coil_1b"), Pin(role="motor_terminal", pin="3", net="coil_2a"), Pin(role="motor_terminal", pin="4", net="coil_2b"),
        Pin(role="vm_bulk", pin="1", net="vmotor"), Pin(role="vm_bulk", pin="2", net="gnd"), Pin(role="vm_decoupling", pin="1", net="vmotor"), Pin(role="vm_decoupling", pin="2", net="gnd"),
        Pin(role="enable_pullup", pin="1", net="vdd"), Pin(role="enable_pullup", pin="2", net="enable_n"),
        *(Pin(role="control_pulldown", index=index, pin="1", net=net) for index, net in enumerate(("ms1", "ms2", "ms3", "reset_n", "sleep_n"))),
        *(Pin(role="control_pulldown", index=index, pin="2", net="gnd") for index in range(5)),
    ),
    placement_constraints=(
        Placement(kind="carrier_keepout", role="carrier_socket", parameters={"width_mm": 15.2, "length_mm": 20.3, "row_pitch_mm": 12.70}),
        *(Placement(kind="owned_pin_local", role=role, parameters={
            "anchor_role": "carrier_socket", "owner_pin": owner, "member_pin": member,
            "current_carrying": True, "max_mm": length, "max_route_length_mm": length,
            "min_route_width_mm": width, "min_net_width_mm": 1.0 if owner == "16" else width,
        }) for role, owner, member, length, width in (
            ("motor_terminal", "12", "1", 16, 1.2), ("motor_terminal", "11", "2", 16, 1.2),
            ("motor_terminal", "13", "3", 16, 1.2), ("motor_terminal", "14", "4", 16, 1.2),
            ("vm_bulk", "16", "1", 10, 1.5), ("vm_decoupling", "16", "1", 3, 1.0),
        )),
    ),
    electrical_assertions=(
        Assertion(code="carrier_socket_not_bare_ic", message=(
            "Fit a Pololu 1182-compatible carrier, not a bare A4988. The 4.7 kOhm pulls hold "
            "ENABLE high and RESET and SLEEP low at startup. Match VDD to controller logic "
            "(VIH ≥ 0.7 × VDD). Drive STEP and DIR before waking."
        )),
        Assertion(code="motor_supply", message=(
            "Set the current limit to at most 1 A/phase, less if required by cooling. Supply "
            "8–24 V; keep transients below 35 V. Check damping, regeneration and the entire "
            "upstream feed and return, not just the local 1.5 mm bulk-capacitor connection."
        )),
    ),
    source_documents=(Source(url="https://www.pololu.com/product-info-merged/1182", title="Pololu A4988 stepper motor driver carrier", revision="current", reviewed_date="2026-10-11", sections=("Pinout", "Dimensions", "Power connections")),),
)

WAVE_F_ACTUATOR_RECIPES = (_A4988_SOCKET,)
