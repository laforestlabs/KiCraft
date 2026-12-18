"""The intent-shaped architecture slot and its derivation.

Covers `docs/plans/architecture-constructive-slot-2026-09-14.md`: the derivation writes the
bookkeeping the model used to hand-write (net names, port bindings, endpoints and directions,
board-edge connectors), and refuses only what it cannot derive from. The reference case is the
real board the diagnosis was measured on (`KC-WGJ6XE`): its intent-shaped slot commits through the
real architecture normalization with zero blocking diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kicraft.design.architecture_intent import (
    ArchitectureIntent,
    ArchitectureIntentError,
    derive_architecture,
)
from kicraft.server.stage_contracts import _normalize_stage_response
from kicraft.server import stage_runtime as stage_driver_mod

REPO = Path(__file__).resolve().parents[1]




def _hub75_intent() -> dict:
    """The reference board's intent: USB-C 5 V in, ESP32-S3, HUB75 display, LED and speaker out."""
    return {
        "topologies": {
            "POWER": "Synchronous buck converter, VBUS to 3.3V at 1 A",
            "MCU": "ESP32-S3-WROOM-1-N8R8 native-USB controller",
        },
        "comms_protocols": ["USB 2.0 FS", "HUB75"],
        "mcu_present": True,
        "power": {
            "rails": {
                "VBUS": {"voltage": 5.0, "from": "usb_power.vbus"},
                "+3V3": {"voltage": 3.3, "from": "buck.output"},
            }
        },
        "sheets": [
            {
                "name": "USB INPUT",
                "stem": "USB_INPUT",
                "role": "power_input",
                "function": "Accept USB-C power.",
            },
            {
                "name": "POWER",
                "stem": "POWER",
                "role": "regulator",
                "function": "Synchronous buck converter regulating VBUS to 3.3V at 1 A for the logic rail.",
            },
            {
                "name": "MCU",
                "stem": "MCU",
                "role": "mcu",
                "function": "Run firmware and generate the interface signals.",
            },
            {
                "name": "HUB75",
                "stem": "HUB75",
                "role": "display",
                "function": "Level-shift the HUB75 display interface.",
            },
            {
                "name": "LED",
                "stem": "LED",
                "role": "driver",
                "function": "Drive the addressable LED string data line.",
            },
        ],
        "requirements": [
            {
                "id": "usb_power",
                "sheet": "USB INPUT",
                "role": "power_input",
                "family": "usb-c-power-sink",
                "functional_blocks": ["USB_C_PD_INPUT"],
            },
            {
                "id": "buck",
                "sheet": "POWER",
                "role": "regulator",
                "family": "tlv62569-3v3",
                "supply": "VBUS",
                "functional_blocks": ["POWER_DISTRIBUTION"],
            },
            {
                "id": "esp32",
                "sheet": "MCU",
                "role": "mcu_core",
                "family": "esp32-s3-wroom-1-module",
                "exact_part": "ESP32-S3-WROOM-1-N8R8",
                "supply": "+3V3",
                "programming": "native_usb",
                "functional_blocks": ["ESP32_S3_CONTROLLER"],
            },
            {
                "id": "hub75",
                "sheet": "HUB75",
                "role": "bus_interface",
                "family": "hub75-level-shift-interface",
                "supply": "VBUS",
                "functional_blocks": ["HUB75_DISPLAY_INTERFACE"],
            },
            {
                "id": "led",
                "sheet": "LED",
                "role": "driver",
                "family": "ws2812-output",
                "supply": "VBUS",
                "functional_blocks": ["ADDRESSABLE_LED_OUTPUT"],
            },
        ],
        "signals": [
            {"name": "USB_D_P", "from": "esp32.usb_dp", "to": "edge:USB_DATA"},
            {"name": "USB_D_N", "from": "esp32.usb_dm", "to": "edge:USB_DATA"},
            {
                "name": "HUB75_R{n}",
                "from": "esp32.output_hub75_r{n}",
                "to": "hub75.r{n}",
                "start": 0,
                "end": 1,
            },
            {
                "name": "HUB75_G{n}",
                "from": "esp32.output_hub75_g{n}",
                "to": "hub75.g{n}",
                "start": 0,
                "end": 1,
            },
            {
                "name": "HUB75_B{n}",
                "from": "esp32.output_hub75_b{n}",
                "to": "hub75.b{n}",
                "start": 0,
                "end": 1,
            },
            {"name": "HUB75_ADDR", "from": "esp32.output_hub75_a", "to": "hub75.addr_a"},
            {"name": "HUB75_ADDR_B", "from": "esp32.output_hub75_b", "to": "hub75.addr_b"},
            {"name": "HUB75_ADDR_C", "from": "esp32.output_hub75_c", "to": "hub75.addr_c"},
            {"name": "HUB75_CLK", "from": "esp32.output_hub75_clk", "to": "hub75.clk"},
            {"name": "HUB75_LAT", "from": "esp32.output_hub75_lat", "to": "hub75.lat"},
            {"name": "HUB75_OE", "from": "esp32.output_hub75_oe", "to": "hub75.oe"},
            {"name": "LED_DATA", "from": "esp32.output_led", "to": "led.data_in"},
            {
                "name": "LED_OUT",
                "from": "led.data_out",
                "to": "edge:LED_STRING",
                "rails": ["VBUS"],
            },
            {"name": "SPEAKER_PWM", "from": "esp32.output_pwm0", "to": "edge:SPEAKER"},
        ],
        "assumptions": ["USB-C input is a 5 V sink using standard CC pull-downs (defaulted)"],
    }


def _half_usb_pair_intent() -> dict:
    """The reference intent with the USB_D_N line landing on a test header, not the socket.

    The USB socket therefore receives only `usb_dp`: the one defect is an incomplete data
    connector. `esp32.usb_dm` is still wired (to the header), so the draft trips exactly
    that one refusal rather than the required-port gate reporting the same missing signal
    a second time.
    """
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "USB TEST",
            "stem": "USB_TEST",
            "role": "connector",
            "function": "USB data test points.",
        }
    )
    intent["requirements"].append(
        {
            "id": "usb_test",
            "sheet": "USB TEST",
            "role": "connector",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "male"},
            "functional_blocks": ["USB_C_PD_INPUT"],
        }
    )
    intent["signals"] = [
        {**row, "to": "usb_test.pin1"} if row["name"] == "USB_D_N" else row
        for row in intent["signals"]
    ]
    return intent


def _requirement(architecture, requirement_id: str):
    return next(row for row in architecture.requirements if row.id == requirement_id)


def _net(architecture, name: str):
    return next(row for row in architecture.inter_sheet_nets if row.name == name)


def test_native_usb_reuses_the_existing_power_receptacle():
    from kicraft.design.recipes import expand_recipe
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution

    architecture = apply_architecture_recipe_resolution(derive_architecture(_hub75_intent()))
    selections = architecture.recipe_selections
    sockets = [
        part for selection in selections for part in expand_recipe(selection).parts
        if part.mpn == "TYPE-C-31-M-12"
    ]
    assert len(sockets) == 1
    power = next(row for row in selections if "usb_power" in row.requirement_ids)
    mcu = next(row for row in selections if "esp32" in row.requirement_ids)
    assert power.port_bindings["vbus"] == "VBUS"
    assert power.port_bindings["usb_dp"] == mcu.port_bindings["usb_dp"]
    assert power.port_bindings["usb_dm"] == mcu.port_bindings["usb_dm"]


@pytest.mark.parametrize(
    ("rail_name", "voltage", "usb_source", "expected"),
    [
        ("VBUS", 12.0, False, None),
        ("VBUS", 5.0, False, "VBUS"),
        ("USB_INPUT", 12.0, True, None),
        ("USB_INPUT", 5.0, True, "USB_INPUT"),
        ("+5V", 3.3, False, None),
        ("+5V", 5.0, False, "+5V"),
    ],
)
def test_usb_vbus_selection_checks_voltage_for_named_and_usb_source_rails(
    rail_name, voltage, usb_source, expected,
):
    from kicraft.design.architecture_intent import _usb_vbus_rail

    intent = ArchitectureIntent.model_validate({
        "sheets": [],
        "requirements": (
            [{"id": "usb", "sheet": "POWER", "role": "power_input", "family": "usb-c"}]
            if usb_source else []
        ),
        "power": {"rails": {
            rail_name: {"voltage": voltage, "from": "usb.vbus" if usb_source else None},
        }},
    })
    assert _usb_vbus_rail(intent) == expected





def test_signal_endpoints_are_bound_and_directed_on_both_sheets():
    architecture = derive_architecture(_hub75_intent())
    hub75 = _requirement(architecture, "hub75")
    esp32 = _requirement(architecture, "esp32")
    assert esp32.ports["output_hub75_r0"] == "HUB75_R0"
    assert hub75.ports["r0"] == "HUB75_R0"
    assert [(row.sheet, row.direction) for row in _net(architecture, "HUB75_R0").endpoints] == [
        ("MCU", "output"),
        ("HUB75", "input"),
    ]
    assert {
        _requirement(architecture, requirement_id).compiler_origin
        for requirement_id in ("esp32_speaker", "led_led_string")
    } == {"edge_connector"}


def test_ranges_expand_to_one_net_per_index():
    architecture = derive_architecture(_hub75_intent())
    names = {row.name for row in architecture.inter_sheet_nets}
    assert {"HUB75_R0", "HUB75_R1", "HUB75_B0", "HUB75_B1"} <= names


def test_unused_groundable_recipe_port_is_tied_low():
    """`hub75.addr_d` is a spare address channel on a 1/16-scan panel: tied, not rejected."""
    architecture = derive_architecture(_hub75_intent())
    assert _requirement(architecture, "hub75").ports["addr_d"] == "GND"
    assert any("addr_d tied to GND" in row for row in architecture.assumptions)


def test_an_unbound_enable_port_is_tied_to_the_input_rail():
    """A `_buck` regulator with nothing wired to `enable` keeps EN on its input rail.

    The fleet's always-on regulator wires EN to VIN in the emitted circuit; publishing the control
    port must not change that default, so the compiler derives the tie the recipe declares.
    """
    architecture = derive_architecture(_hub75_intent())
    assert _requirement(architecture, "buck").ports["enable"] == "VBUS"
    assert any("enable tied to input (VBUS) (derived)" in row for row in architecture.assumptions)


def test_enable_jumper_binds_one_reviewed_regulator_enable_from_a_safe_logic_rail():
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "enable_jumper",
            "sheet": "POWER",
            "role": "user_io",
            "family": "switch-input",
            "parameters": {"pull_policy": "external", "active_level": "high"},
            "supply": "VBUS",
            "obligation_ids": ["enable_jumper"],
        }
    )
    intent["obligations"] = [
        {
            "kind": "adjustability",
            "original_obligation_id": "enable_jumper",
            "parameter": "enable",
            "mechanism": "jumper",
        }
    ]
    intent["signals"].append(
        {"name": "BUCK_ENABLE", "from": "enable_jumper.signal", "to": "buck.enable"}
    )

    architecture = derive_architecture(intent)

    assert _requirement(architecture, "enable_jumper").ports == {
        "signal": "BUCK_ENABLE",
        "vdd": "VBUS",
        "gnd": "GND",
    }
    assert _requirement(architecture, "buck").ports["enable"] == "BUCK_ENABLE"
    from kicraft.design.lowering import lower_requirement

    artifact = lower_requirement(_requirement(architecture, "enable_jumper"))
    assert {(pin.role, pin.pin, pin.net) for pin in artifact.pins} >= {
        ("jumper", "1", "BUCK_ENABLE"),
        ("jumper", "2", "VBUS"),
    }


@pytest.mark.parametrize(("supply", "reason"), [
    ("VIN18", "within that recipe's reviewed EN limits"),
    ("+3V3", "cannot start from its own switched output"),
])
def test_enable_jumper_rejects_high_voltage_or_self_powered_control_rail(supply, reason):
    intent = _hub75_intent()
    intent["power"]["rails"]["VIN18"] = {"voltage": 18.0, "from": "usb_power.vbus"}
    intent["requirements"].append(
        {
            "id": "enable_jumper",
            "sheet": "POWER",
            "role": "user_io",
            "family": "switch-input",
            "parameters": {"pull_policy": "external", "active_level": "high"},
            "supply": supply,
            "obligation_ids": ["enable_jumper"],
        }
    )
    intent["obligations"] = [
        {
            "kind": "adjustability",
            "original_obligation_id": "enable_jumper",
            "parameter": "enable",
            "mechanism": "jumper",
        }
    ]
    intent["signals"].append(
        {"name": "BUCK_ENABLE", "from": "enable_jumper.signal", "to": "buck.enable"}
    )

    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    diagnostic = next(row for row in rejected.value.diagnostics if row.code == "unsafe_enable_jumper_control")
    assert reason in diagnostic.message
    if supply == "+3V3":
        assert "control_source='buck.output'" in diagnostic.evidence


def test_unowned_enable_jumper_obligation_produces_one_safe_targeted_control_circuit():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _hub75_intent()
    intent["obligations"] = [
        {
            "kind": "adjustability",
            "original_obligation_id": "enable_jumper",
            "parameter": "enable",
            "mechanism": "jumper",
        }
    ]

    completed = complete_architecture_payload(intent)

    jumper = next(row for row in completed["requirements"] if row["id"] == "enable_jumper")
    assert jumper["family"] == "switch-input"
    assert jumper["sheet"] == "POWER"
    assert jumper["supply"] == "VBUS"
    assert jumper["parameters"] == {"pull_policy": "external", "active_level": "high"}
    assert jumper["obligation_ids"] == ["enable_jumper"]
    assert completed["signals"][-1] == {
        "name": "BUCK_ENABLE_JUMPER",
        "from": "enable_jumper.signal",
        "to": "buck.enable",
    }

    architecture = derive_architecture(completed)
    assert _requirement(architecture, "buck").ports["enable"] == "BUCK_ENABLE_JUMPER"


def test_existing_unwired_enable_owner_is_completed_without_creating_a_second_jumper():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _hub75_intent()
    intent["obligations"] = [{
        "kind": "adjustability", "original_obligation_id": "power-enable",
        "parameter": "enable", "mechanism": "jumper",
    }]
    intent["requirements"].append({
        "id": "control", "sheet": "POWER", "role": "user_io", "family": "switch-input",
        "supply": "VBUS", "obligation_ids": ["power-enable"],
    })
    completed = complete_architecture_payload(intent)
    assert completed["signals"][-1] == {
        "name": "BUCK_ENABLE_JUMPER", "from": "control.signal", "to": "buck.enable",
    }
    architecture = derive_architecture(completed)
    assert _requirement(architecture, "control").ports["signal"] == "BUCK_ENABLE_JUMPER"
    assert not any(row.id == "power-enable" for row in architecture.requirements)

    intent["requirements"].append({
        "id": "other_buck", "sheet": "POWER", "role": "regulator",
        "family": "tlv62569-3v3", "supply": "VBUS",
    })
    assert not any(row.get("from") == "control.signal"
                   for row in complete_architecture_payload(intent)["signals"])


def test_known_reset_request_is_owned_by_real_recipe_reset_instead_of_gpio():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _one_part_intent({
        "id": "core", "role": "mcu_core", "family": "ch32v003", "supply": "VLOGIC",
    })
    intent["mcu_present"] = True
    intent["power"]["rails"] = {"VLOGIC": {"voltage": 3.3, "from": "input.pin1"}}
    intent["requirements"][0]["ties"]["pin1"] = "VLOGIC"
    intent["requirements"].append({
        "id": "control", "sheet": "PART", "role": "user_io", "family": "switch-input",
        "supply": "VLOGIC", "obligation_ids": ["reset"], "functional_blocks": ["RESET"],
    })
    intent["obligations"] = [{
        "kind": "physical", "original_obligation_id": "reset", "component_class": "push-button",
    }]
    intent["signals"] = [{"name": "REQUEST", "from": "control.signal", "to": "core.input_reset"}]
    completed = complete_architecture_payload(intent)
    compiled = derive_architecture(completed)
    core = _requirement(compiled, "core")
    assert "input_reset" not in core.ports
    assert [row.original_obligation_id for row in core.obligations] == ["reset"]
    assert core.functional_blocks == ["THE_PART", "RESET"]
    assert not any(row.id == "control" for row in compiled.requirements)
    with pytest.raises(ArchitectureIntentError, match="input_reset"):
        derive_architecture(intent)


def _spi_header_intent(family, mode):
    intent = _one_part_intent({
        "id": "core", "role": "mcu_core", "family": family, "supply": "VLOGIC",
    })
    intent["power"]["rails"] = {"VLOGIC": {"voltage": 3.3, "from": "input.pin1"}}
    intent["requirements"][0]["ties"]["pin1"] = "VLOGIC"
    intent["mcu_present"] = True
    intent["sheets"].append({
        "name": "SPI INTERFACE", "stem": "SPI_INTERFACE", "role": "interface",
        "function": "Expose the reviewed controller's SPI signals.",
    })
    intent["requirements"].append({
        "id": "spi", "sheet": "SPI INTERFACE", "role": "connector", "family": "spi-header",
    })
    intent["signals"] = [
        {"name": key.upper(), "from": f"core.{key}", "to": f"spi.pin{pin}"}
        for pin, key in enumerate(("spi_sck", "spi_mosi", "spi_miso", "spi_cs0"), 1)
    ]
    if mode != "legacy":
        intent["requirements"][-1].update(family="pin-header", obligation_ids=["spi_output"])
        intent["obligations"] = [{
            "kind": "external_interface", "original_obligation_id": "spi_output", "protocol": "spi",
        }]
    if family in {"esp32-s3-module", "rp2040"} or mode == "typed-automatic":
        intent["requirements"][1]["interfaces"] = ["spi_controller"]
    if mode == "typed-automatic":
        intent["signals"] = []
    return intent


@pytest.mark.parametrize(("family", "mode"), [
    ("ch32v003", "legacy"), ("ch32v003", "typed"), ("ch32v003", "typed-automatic"),
    ("stm32g0", "typed"), ("stm32g0", "typed-automatic"), ("esp32-s3-module", "legacy"),
])
def test_spi_header_exposes_the_verified_controllers_reference(family, mode):
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.stage_work_units import probe_architecture_construction

    intent = _spi_header_intent(family, mode)
    resolved = apply_architecture_recipe_resolution(derive_architecture(intent))
    assert _requirement(resolved, "spi").ports["pin5"] == "GND"
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": resolved.model_dump(mode="json"),
    }))
    result = check_requirement_physical_realization(resolved, bom)
    assert result.ok, result.offenders
    header = next(part for part in bom.parts if part.lowering_requirement_id == "spi")
    controller = next(part for part in bom.parts if part.recipe_role == "mcu")
    header_ports = _requirement(resolved, "spi").ports
    diagnostic = "E_SPI_HEADER 'spi'" if mode == "legacy" else "E_EXTERNAL_INTERFACE 'spi'"
    for net, part in ((header_ports["pin5"], header), (header_ports["pin1"], controller)):
        broken = bom.model_copy(deep=True)
        for connection in broken.connections:
            if connection.net_name == net:
                connection.endpoints = [ep for ep in connection.endpoints if ep.ref != part.ref]
        assert any(diagnostic in item for item in
                   check_requirement_physical_realization(resolved, broken).offenders)

    intent["requirements"][-1]["exact_part"] = "B-2100S04P-A110"
    with pytest.raises(ArchitectureIntentError, match="spi_header_reference_missing"):
        derive_architecture(intent)


@pytest.mark.parametrize("forced, mixed", [(False, False), (True, False), (True, True)])
def test_legacy_rp2040_spi_header_requires_one_physical_peripheral(forced, mixed):
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution, get_recipe
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.stage_work_units import probe_architecture_construction

    intent = _spi_header_intent("rp2040", "legacy")
    architecture = derive_architecture(intent)
    if forced:
        # GP0/GP4 belong to GPIO owners. The first free MISO is now
        # SPI1 on GP8, but the first legal clock, MOSI, and CS are on
        # SPI0. Both complete peripheral lanes are still individually possible.
        _requirement(architecture, "core").ports.update(gpio0="GPIO0", gpio4="GPIO4")
    architecture = apply_architecture_recipe_resolution(architecture)
    if mixed:
        (selection,) = [row for row in architecture.recipe_selections if "core" in row.requirement_ids]
        definition = get_recipe(selection.recipe)
        (clock,) = [row for row in selection.pin_allocations if row.capability == "spi-sclk"]
        original = next(pad for pad in definition.allocatable_pins if pad.pin == clock.pin)
        clock.pin = next(pad.pin for pad in definition.allocatable_pins
                         if "spi-sclk" in pad.capabilities and pad.gpio // 8 % 2 != original.gpio // 8 % 2)
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    result = check_requirement_physical_realization(architecture, bom)
    if mixed:
        assert any("E_SPI_HEADER 'spi'" in row for row in result.offenders)
    else:
        assert result.ok, result.offenders
        if forced:
            header = next(part for part in bom.parts if part.lowering_requirement_id == "spi")
            mcu = next(part for part in bom.parts if part.recipe_role == "mcu")
            flash = next(part for part in bom.parts if part.recipe_role == "flash")
            nets = {
                (ep.ref, ep.pin): connection.net_name
                for connection in bom.connections for ep in connection.endpoints
            }
            for contact, pad, net in (
                ("1", "13", "SPI_SCK"), ("2", "14", "SPI_MOSI"),
                ("3", "11", "SPI_MISO"), ("4", "12", "SPI_CS0"), ("5", "57", "GND"),
            ):
                assert nets[header.ref, contact] == nets[mcu.ref, pad] == net
            assert nets[mcu.ref, "56"] == nets[flash.ref, "1"]


def test_rp2040_spi_explicit_cross_lane_pads_report_both_owners():
    from kicraft.design.recipes.resolver import resolve_architecture_recipes

    architecture = derive_architecture(_spi_header_intent("rp2040", "legacy"))
    core = _requirement(architecture, "core")
    core.ports.update(gpio10=core.ports["spi_sck"], gpio1=core.ports["spi_cs0"])
    result = resolve_architecture_recipes(architecture)
    (diagnostic,) = [row for row in result.blocking if row.requirement_id == "core"]
    assert diagnostic.code == "unsatisfied_pin_capability"
    assert {
        "owner=core.spi_sck; net=SPI_SCK; capability=spi-sclk; pad=13",
        "owner=core.spi_cs0; net=SPI_CS0; capability=spi-cs; pad=3",
    } <= set(diagnostic.evidence)
    assert not any("core" in selection.requirement_ids for selection in result.selections)


def test_typed_spi_header_does_not_extend_to_allocated_rp2040_pins():
    intent = _spi_header_intent("rp2040", "typed")
    with pytest.raises(ArchitectureIntentError, match="spi_header_bus_unproven"):
        derive_architecture(intent)


@pytest.mark.parametrize("family", ["push-button", "switch-input"])
def test_ordinary_button_uses_committed_interface_and_reviewed_default(family):
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.lowering import lower_requirement

    payload = _one_part_intent({
        "id": "control", "role": "user_io", "family": family,
        "exact_part": "YZA-032-5.0W", "obligation_ids": ["button", "channels"],
    })
    payload["signals"] = [
        {"name": "ACTUATE", "from": "control.signal", "to": "edge:OUTPUT", "rails": ["+5V"]},
    ]
    payload["obligations"] = [
        {"kind": "physical", "original_obligation_id": "button", "component_class": "push-button"},
        {"kind": "quantitative", "original_obligation_id": "channels", "quantity": "button signals",
         "unit": "signals", "relation": "equal", "value": 1},
    ]
    user = {"goal": "Expose a biased button signal.", "named_parts": [], "constraints": []}
    completed = complete_architecture_payload(payload, intent=user)
    control = _requirement(derive_architecture(completed), "control")
    assert control.family == "switch-input" and control.exact_part is None
    assert control.ports == {"signal": "ACTUATE", "vdd": "+5V", "gnd": "GND"}
    artifact = lower_requirement(control)
    assert next(group.mpn for group in artifact.groups if group.role == "switch") == "KMR232NGULCLFS"
    assert {(pin.role, pin.net) for pin in artifact.pins} == {
        ("switch", "ACTUATE"), ("switch", "GND"), ("pullup", "ACTUATE"), ("pullup", "+5V"),
    }
    assert any("instead of the draft's YZA-032-5.0W" in note for note in completed["assumptions"])

    for bound_intent in (
        {**user, "named_parts": ["YZA-032-5.0W"]},
        {**user, "constraints": ["Use through-hole panel-mount push-buttons."]},
    ):
        retained = complete_architecture_payload(payload, intent=bound_intent)
        original = next(row for row in retained["requirements"] if row["id"] == "control")
        assert original["exact_part"] == "YZA-032-5.0W"

    payload["signals"].append({"name": "OTHER", "from": "input.pin2", "to": "control.contact3"})
    retained = complete_architecture_payload(payload, intent=user)
    original = next(row for row in retained["requirements"] if row["id"] == "control")
    assert original["exact_part"] == "YZA-032-5.0W"


@pytest.mark.parametrize("mode", ["recipe-owned", "split-draft", "wrong-contact"])
def test_stepper_motor_outputs_follow_the_reviewed_socket_and_terminal(mode):
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.validation import (
        check_composed_wiring, check_requirement_physical_realization, check_reviewed_input_operating_ranges,
    )
    from kicraft.server.stage_work_units import probe_architecture_construction

    part = {
        "id": "motor", "role": "driver", "family": "a4988-driver-socket",
        "ties": {"vdd": "+5V", "vmotor": "VMOTOR"},
        "obligation_ids": ["motor_output", "terminals"] if mode == "recipe-owned" else [],
    }
    intent = _one_part_intent(part, signals=[
        {"name": "STEP", "from": "input.pin4", "to": "motor.step"},
        {"name": "DIR", "from": "input.pin5", "to": "motor.dir"},
        {"name": "ENABLE_N", "from": "input.pin6", "to": "motor.enable_n"},
        {"name": "RESET_N", "from": "input.pin7", "to": "motor.reset_n"},
        {"name": "SLEEP_N", "from": "input.pin8", "to": "motor.sleep_n"},
    ])
    intent["sheets"][1].update(role="interface", function="Motor carrier and contacts.")
    intent["requirements"][0]["ties"]["pin3"] = "VMOTOR"
    intent["power"]["rails"]["VMOTOR"] = {"voltage": 12.0, "from": "input.pin3"}
    intent["obligations"] = [
        {"kind": "external_interface", "original_obligation_id": "motor_output",
         "protocol": "stepper-motor-output"},
        {"kind": "physical", "original_obligation_id": "terminals", "component_class": "screw-terminal"},
    ]
    if mode != "recipe-owned":
        for terminal, pair in (("a", ("coil_1a", "coil_1b")), ("b", ("coil_2a", "coil_2b"))):
            intent["requirements"].append({
                "id": terminal, "sheet": "PART", "role": "connector", "family": "screw-terminal",
                "obligation_ids": ["motor_output", "terminals"], "functional_blocks": ["MOTOR_OUT"],
            })
            for pin, coil in enumerate(pair, 1):
                if mode == "wrong-contact" and terminal == "b" and pin == 2:
                    pin = 3
                intent["signals"].append({
                    "name": f"MOTOR_{coil.upper()}", "from": f"motor.{coil}",
                    "to": f"{terminal}.pin{pin}",
                })
    completed = complete_architecture_payload(intent)
    if mode == "wrong-contact":
        with pytest.raises(ArchitectureIntentError, match="external_interface_unrealized"):
            derive_architecture(completed)
        return

    architecture = apply_architecture_recipe_resolution(derive_architecture(completed))
    driver = _requirement(architecture, "motor")
    if mode == "split-draft":
        assert driver.functional_blocks == ["THE_PART", "MOTOR_OUT"]
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    assert not {check.name: check.offenders for check in check_composed_wiring(architecture, bom) if not check.ok}
    (term,) = [p for p in bom.parts if p.recipe_role == "motor_terminal"]
    (socket,) = [p for p in bom.parts if p.recipe_role == "carrier_socket"]
    nets = {(p.ref, p.pin): c.net_name for c in bom.connections for p in c.endpoints}
    motor_nets = [nets[term.ref, str(i)] for i in range(1, 5)]
    assert len(set(motor_nets)) == 4
    assert motor_nets == [nets[socket.ref, str(i)] for i in (12, 11, 13, 14)]
    rated = check_reviewed_input_operating_ranges(architecture, bom)
    assert not any(".vmotor" in item for item in rated.offenders)
    architecture.rail_voltages["VMOTOR"] = 7.4
    low_voltage = check_reviewed_input_operating_ranges(architecture, bom)
    assert any("motor.vmotor" in item and "outside" in item for item in low_voltage.offenders)
    coil = next(c for c in bom.connections if c.net_name == motor_nets[0])
    coil.endpoints = [p for p in coil.endpoints if p.ref != term.ref]
    assert any("E_EXTERNAL_INTERFACE 'motor'" in item
               for item in check_requirement_physical_realization(architecture, bom).offenders)


def test_fixed_address_peripherals_cannot_share_an_i2c_bus():
    intent = _one_part_intent({
        "id": "core", "role": "mcu_core", "family": "ch32v003", "supply": "VLOGIC",
    })
    intent["power"]["rails"] = {"VLOGIC": {"voltage": 3.3, "from": "input.pin1"}}
    intent["requirements"][0]["ties"]["pin1"] = "VLOGIC"
    intent["mcu_present"] = True
    intent["requirements"].extend(
        {"id": sensor, "sheet": "PART", "role": "sensor",
         "family": "tmp102-temperature", "supply": "VLOGIC"}
        for sensor in ("first", "second")
    )
    intent["signals"] = [
        {"name": f"BUS_{key.upper()}", "from": f"core.i2c_{key}",
         "to": [f"first.{key}", f"second.{key}"]}
        for key in ("sda", "scl")
    ]
    with pytest.raises(ArchitectureIntentError, match="share fixed I2C address 0x48"):
        derive_architecture(intent)


def test_unwired_jst_obligation_keeps_its_carrier_and_reports_missing_function():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _one_part_intent({
        "id": "aux", "role": "connector", "family": "pin-header",
        "obligation_ids": ["aux", "aux-width"],
    })
    intent["obligations"] = [
        {"kind": "physical", "original_obligation_id": "aux", "component_class": "connector"},
        {"kind": "quantitative", "original_obligation_id": "aux-width",
         "quantity": "JST connector pins", "unit": "pins", "relation": "equal", "value": 4},
    ]
    completed = complete_architecture_payload(intent)
    aux = next(row for row in completed["requirements"] if row["id"] == "aux")
    assert aux["family"] == "jst-xh-connector"
    with pytest.raises(ArchitectureIntentError, match="reviewed-jst-xh-connector@1"):
        derive_architecture(completed)


def _two_power_output_headers():
    return {
        "sheets": [
            {"name": "SUPPLY A", "stem": "SUPPLY_A", "role": "power_input", "function": "Supply A"},
            {"name": "SUPPLY B", "stem": "SUPPLY_B", "role": "power_input", "function": "Supply B"},
        ],
        "requirements": [
            row for side in ("a", "b") for row in (
                {"id": f"usb_{side}", "sheet": f"SUPPLY {side.upper()}", "role": "power_input",
                 "family": "usb-c-power-sink"},
                {"id": f"header_{side}", "sheet": f"SUPPLY {side.upper()}", "role": "connector",
                 "family": "pin-header", "obligation_ids": ["power-output"]},
            )
        ],
        "signals": [
            {"name": f"OUTPUT_{side.upper()}", "from": f"usb_{side}.vbus",
             "to": f"header_{side}.pin1"}
            for side in ("a", "b")
        ],
        "power": {"rails": {
            f"V_{side.upper()}": {"voltage": 5.0, "from": f"usb_{side}.vbus"}
            for side in ("a", "b")
        }},
        "obligations": [{
            "kind": "external_interface", "original_obligation_id": "power-output",
            "protocol": "5v-gnd-output-header",
        }],
    }


def test_power_output_headers_complete_separate_rails_and_prove_both_bom_owners():
    from kicraft.design.models import BOM, ConversationState
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.stage_work_units import probe_architecture_construction

    architecture = apply_architecture_recipe_resolution(derive_architecture(_two_power_output_headers()))
    assert [(_requirement(architecture, f"header_{side}").ports) for side in ("a", "b")] == [
        {"pin1": "V_A", "pin2": "GND"}, {"pin1": "V_B", "pin2": "GND"},
    ]
    assert [(row.source_requirement, row.rail) for row in architecture.power_output_header_contracts] == [
        ("usb_a", "V_A"), ("usb_b", "V_B"),
    ]
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    check = check_requirement_physical_realization
    assert check(architecture, bom).ok
    state = ConversationState(architecture=architecture, bom=bom)
    facts = [row for row in reviewed_interface_facts(state) if row["kind"] == "power_output"]
    assert {row["title"] for row in facts} == {"5V OUT"}
    assert {pin["net"] for row in facts for pin in row["pins"]} == {"V_A", "V_B", "GND"}

    bad_header = bom.model_copy(deep=True)
    header = next(part for part in bad_header.parts if part.lowering_requirement_id == "header_a")
    va = next(net for net in bad_header.connections if net.net_name == "V_A"
              and any(ep.ref == header.ref for ep in net.endpoints))
    va.endpoints = [ep for ep in va.endpoints if ep.ref != header.ref]
    assert any("E_EXTERNAL_INTERFACE 'header_a'" in row
               for row in check(architecture, bad_header).offenders)

    bad_source = bom.model_copy(deep=True)
    usb = next(part for part in bad_source.parts
               if part.recipe_instance == "usb_a" and part.recipe_role == "connector")
    va = next(net for net in bad_source.connections if net.net_name == "V_A"
              and any((ep.ref, ep.pin) == (usb.ref, "A4B9") for ep in net.endpoints))
    va.endpoints = [ep for ep in va.endpoints if (ep.ref, ep.pin) != (usb.ref, "A4B9")]
    defects = check(architecture, bad_source).offenders
    assert any("E_EXTERNAL_INTERFACE 'header_a'" in row for row in defects)
    assert not any("E_EXTERNAL_INTERFACE 'header_b'" in row for row in defects)


@pytest.mark.parametrize("fault", ["ambiguous", "wrong_voltage", "wrong_return", "extra_contact",
                                  "duplicate_source"])
def test_power_output_headers_refuse_unproven_or_incompatible_contacts(fault):
    intent = _two_power_output_headers()
    header = next(row for row in intent["requirements"] if row["id"] == "header_a")
    rails = intent["power"]["rails"]
    if fault == "ambiguous":
        intent["signals"].pop(0)
    elif fault == "wrong_voltage":
        rails["V_A"]["voltage"] = 4.0
    elif fault == "wrong_return":
        rails["ANOTHER_RETURN"] = {"voltage": 0}
        header["ties"] = {"pin2": "ANOTHER_RETURN"}
    elif fault == "extra_contact":
        header["ties"] = {"pin3": "GND"}
    else:
        rails.pop("V_B")
        usb = next(row for row in intent["requirements"] if row["id"] == "usb_b")
        usb["ties"] = {"vbus": "V_A"}
    with pytest.raises(ArchitectureIntentError, match="power_output_header_contract"):
        derive_architecture(intent)


def test_regulator_reset_and_enable_are_owned_locally_with_verified_bom():
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.validation import (
        check_requirement_physical_realization, check_reviewed_input_operating_ranges,
    )
    from kicraft.server.stage_work_units import probe_architecture_construction

    payload = _high_voltage_enable_intent()
    payload["power"]["rails"] = {
        "VIN": {"voltage": 24.0, "from": "input.positive"},
        "VOUT": {"voltage": 3.3, "from": "buck.output"},
    }
    buck = next(row for row in payload["requirements"] if row["id"] == "buck")
    buck.update(family="tps54331-adjustable", supply="VIN", exact_part="TPS54331DDAR")
    output = next(row for row in payload["requirements"] if row["id"] == "output")
    output["ties"]["positive"] = "VOUT"
    payload["obligations"].extend([
        {"kind": "adjustability", "original_obligation_id": "shutdown",
         "parameter": "regulator-reset", "mechanism": "momentary-button"},
        {"kind": "physical", "original_obligation_id": "reset-switch",
         "component_class": "push-button"},
    ])
    payload["requirements"].append({
        "id": "reset", "sheet": "POWER", "role": "user_io", "family": "switch-input",
        "obligation_ids": ["shutdown", "reset-switch"], "functional_blocks": ["RESET"],
    })
    completed = complete_architecture_payload(payload)
    architecture = apply_architecture_recipe_resolution(derive_architecture(completed))
    buck = _requirement(architecture, "buck")
    assert buck.family == "tps54331-3v3-shunt-controls"
    assert buck.parameters["reset_control"] is True and buck.parameters["enable_control"] is True
    assert "enable" not in buck.ports and not any(row.id == "reset" for row in architecture.requirements)
    assert {row.original_obligation_id for row in buck.obligations} == {
        "shutdown", "reset-switch", "enable_jumper",
    }
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    assert check_requirement_physical_realization(architecture, bom).ok
    support = check_reviewed_input_operating_ranges(architecture, bom)
    assert support.ok, support.offenders
    broken = bom.model_copy(deep=True)
    series_resistor = next(part for part in broken.parts if part.recipe_role == "enable_bias_top")
    source = next(row for row in broken.connections if row.net_name == "VIN"
                  and any(ep.ref == series_resistor.ref for ep in row.endpoints))
    source.endpoints = [ep for ep in source.endpoints if ep.ref != series_resistor.ref]
    support = check_reviewed_input_operating_ranges(architecture, broken)
    assert any("E_ENABLE_SUPPORT" in row for row in support.offenders)
    reset = next(part for part in bom.parts if part.recipe_role == "reset_button")
    signal = next(row for row in bom.connections
                  if any(ep.ref == reset.ref and ep.pin == "1" for ep in row.endpoints))
    signal.endpoints = [ep for ep in signal.endpoints if ep.ref != reset.ref]
    assert any("E_REGULATOR_RESET" in row
               for row in check_requirement_physical_realization(architecture, bom).offenders)

    payload["signals"].append({"name": "NOT_A_RESET", "from": "reset.signal", "to": "edge:SPARE"})
    with pytest.raises(ArchitectureIntentError, match="regulator_reset_unrealized"):
        derive_architecture(complete_architecture_payload(payload))


def test_misowned_physical_enable_jumper_is_separate_from_converter():
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.lowering import lower_requirement

    intent = _hub75_intent()
    buck = next(row for row in intent["requirements"] if row["id"] == "buck")
    buck["obligation_ids"] = ["enable", "enable-control"]
    intent["obligations"] = [
        {"kind": "physical", "original_obligation_id": "enable", "component_class": "jumper"},
        {"kind": "adjustability", "original_obligation_id": "enable-control",
         "parameter": "enable", "mechanism": "jumper"},
    ]
    completed = complete_architecture_payload(intent)
    assert "enable" not in next(row for row in completed["requirements"] if row["id"] == "buck")["obligation_ids"]
    assert buck["obligation_ids"] == ["enable", "enable-control"]
    architecture = derive_architecture(completed)
    control = _requirement(architecture, "enable-control")
    assert {row.original_obligation_id for row in control.obligations} == {"enable", "enable-control"}
    assert _requirement(architecture, "buck").ports["enable"] == control.ports["signal"]
    artifact = lower_requirement(control)
    assert {(pin.role, pin.net) for pin in artifact.pins} >= {
        ("jumper", control.ports["signal"]), ("jumper", "VBUS"),
        ("pulldown", "GND"), ("pulldown", control.ports["signal"]),
    }


def _high_voltage_enable_intent() -> dict:
    return {
        "topologies": {"POWER": "18 V input to 12 V output buck converter"},
        "mcu_present": False,
        "power": {"rails": {
            "VIN18": {"voltage": 18.0, "from": "input.positive"},
            "VOUT12": {"voltage": 12.0, "from": "buck.output"},
        }},
        "sheets": [{
            "name": "POWER", "stem": "POWER", "role": "regulator",
            "function": "Supply 12 V from 18 V with an enable jumper.",
        }],
        "requirements": [
            {
                "id": "input", "sheet": "POWER", "role": "power_input",
                "family": "screw-terminal", "exact_part": "WJ126V-5.0-02P-14-00A",
                "ties": {"negative": "GND"},
            },
            {
                "id": "buck", "sheet": "POWER", "role": "regulator",
                "family": "tps54331-12v-1a", "supply": "VIN18",
            },
            {
                "id": "output", "sheet": "POWER", "role": "connector",
                "family": "screw-terminal", "exact_part": "WJ126V-5.0-02P-14-00A",
                "ties": {"positive": "VOUT12", "negative": "GND"},
            },
        ],
        "signals": [],
        "obligations": [{
            "kind": "adjustability", "original_obligation_id": "enable_jumper",
            "parameter": "enable", "mechanism": "jumper",
        }],
    }


def _rated_regulator_intent():
    payload = _high_voltage_enable_intent()
    payload["obligations"] = [
        {"kind": "conversion", "original_obligation_id": "conversion",
         "input_kind": "18 V DC", "output_kind": "12 V DC", "behavior": "Regulate the output"},
        {"kind": "quantitative", "original_obligation_id": "output-rating",
         "quantity": "rated output current", "unit": "mA", "relation": "minimum", "value": 650},
    ]
    next(row for row in payload["requirements"] if row["id"] == "buck")["obligation_ids"] = [
        "conversion", "output-rating",
    ]
    return payload


@pytest.mark.parametrize("authored", [False, True], ids=["derived-terminal", "existing-terminal"])
def test_rated_regulator_has_one_accessible_output_in_the_generated_bom(authored):
    from kicraft.design.models import Architecture, BOM, ConversationState
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.design.synthesis.validation import check_composed_wiring
    from kicraft.server.stage_contracts import _normalize_stage_response
    from kicraft.server.stage_work_units import probe_architecture_construction

    payload = _rated_regulator_intent()
    if not authored:
        payload["requirements"] = [r for r in payload["requirements"] if r["id"] != "output"]
    upstream = {"intent": {"obligations": payload["obligations"]}}
    normalized, _ = _normalize_stage_response("architecture", payload, upstream)
    architecture = Architecture.model_validate(normalized)
    bom = BOM.model_validate(probe_architecture_construction({**upstream, "architecture": normalized}))
    assert not [result for result in check_composed_wiring(architecture, bom) if not result.ok]
    (terminal,) = [part for part in bom.parts if part.lowering_requirement_id in {"buck_dc_out", "output"}]
    assert terminal.mpn == "WJ126V-5.0-02P-14-00A"
    assert terminal.lowering_requirement_id == ("output" if authored else "buck_dc_out")
    pins = {ep.pin: con.net_name for con in bom.connections for ep in con.endpoints
            if ep.ref == terminal.ref}
    assert pins == {"1": "VOUT12", "2": "GND"}
    facts = reviewed_interface_facts(ConversationState(architecture=architecture, bom=bom))
    (fact,) = [row for row in facts if row["ref"] == terminal.ref]
    assert {pin["net"] for pin in fact["pins"]} == {"VOUT12", "GND"}


@pytest.mark.parametrize("fault", ["unrated", "ambiguous-rail", "above-rating"])
def test_rated_regulator_completion_never_guesses_a_load_connection(fault):
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = _rated_regulator_intent()
    payload["requirements"] = [row for row in payload["requirements"] if row["id"] != "output"]
    if fault == "unrated":
        payload["obligations"].pop()
        next(row for row in payload["requirements"] if row["id"] == "buck")["obligation_ids"] = ["conversion"]
    elif fault == "ambiguous-rail":
        payload["power"]["rails"]["OTHER12"] = {"voltage": 12.0, "from": "buck.output"}
    else:
        payload["obligations"][-1]["value"] = 8_000
    completed = complete_architecture_payload(payload, intent={"obligations": payload["obligations"]})
    assert {row["id"] for row in completed["requirements"] if row["family"] == "screw-terminal"} == {"input"}


@pytest.mark.parametrize(("quantity", "milliamps", "reject"), [
    ("rated current", 3000, True),
    ("rated current", 650, False),
    ("rated input current", 3000, False),
])
def test_converter_checks_only_its_owned_output_current_rating(quantity, milliamps, reject):
    from kicraft.design.recipes.resolver import resolve_architecture_recipes

    payload = _rated_regulator_intent()
    payload["obligations"][-1].update(quantity=quantity, value=milliamps)
    result = resolve_architecture_recipes(derive_architecture(payload))

    if reject:
        (diagnostic,) = [row for row in result.blocking
                         if row.requirement_id == "buck" and row.code == "incompatible_converter"]
        assert "requested current 3 A exceeds 1 A" in diagnostic.evidence
    else:
        assert not result.blocking
        assert any(row.requirement_ids == ["buck"] for row in result.selections)


def test_high_voltage_enable_uses_converter_bias_and_ground_shunt():
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.recipes import apply_architecture_recipe_resolution, expand_recipe

    completed = complete_architecture_payload(_high_voltage_enable_intent())
    architecture = derive_architecture(completed)
    buck = _requirement(architecture, "buck")
    assert buck.parameters["enable_control"] is True
    assert "enable" not in buck.ports
    resolved = apply_architecture_recipe_resolution(architecture)
    selection = next(row for row in resolved.recipe_selections if "buck" in row.requirement_ids)
    expansion = expand_recipe(selection)
    parts = {part.recipe_role: part for part in expansion.parts}
    nets = {
        (endpoint.ref, endpoint.pin): connection.net_name
        for connection in expansion.connections
        for endpoint in connection.endpoints
    }
    enable = nets[(parts["converter"].ref, "3")]
    assert nets[(parts["enable_jumper"].ref, "2")] == "GND"
    assert nets[(parts["enable_jumper"].ref, "1")] == enable
    assert enable not in {"VIN18", "VOUT12", "GND"}



def test_tps61088_private_efuse_enable_shunt_is_not_replaced_by_external_control():
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.recipes import apply_architecture_recipe_resolution, expand_recipe

    intent = _high_voltage_enable_intent()
    intent["topologies"]["POWER"] = "2S input to 12 V boost converter"
    intent["power"]["rails"] = {
        "VBAT": {"voltage": 7.4, "from": "input.positive"},
        "VOUT12": {"voltage": 12.0, "from": "boost.output"},
    }
    boost = next(row for row in intent["requirements"] if row["id"] == "buck")
    boost.update({"id": "boost", "family": "tps61088-2s-12v-1a", "supply": "VBAT"})
    completed = complete_architecture_payload(intent)

    completed_boost = next(row for row in completed["requirements"] if row["id"] == "boost")
    assert completed_boost["parameters"]["enable_control"] is True
    assert completed_boost["obligation_ids"] == ["enable_jumper"]
    assert not any(row["id"] == "enable_jumper" for row in completed["requirements"])
    assert not completed["signals"]

    architecture = derive_architecture(completed)
    assert "enable" not in _requirement(architecture, "boost").ports
    resolved = apply_architecture_recipe_resolution(architecture)
    selection = next(row for row in resolved.recipe_selections if "boost" in row.requirement_ids)
    expansion = expand_recipe(selection)
    parts = {part.recipe_role: part for part in expansion.parts}
    nets = {
        (endpoint.ref, endpoint.pin): connection.net_name
        for connection in expansion.connections
        for endpoint in connection.endpoints
    }
    efuse_enable = nets[(parts["enable_jumper"].ref, "1")]
    assert efuse_enable == nets[(parts["output_limiter"].ref, "14")]
    assert efuse_enable not in {"VBAT", "VOUT12", "GND"}
    assert nets[(parts["enable_jumper"].ref, "2")] == "GND"


def test_voltage_selection_jumper_is_not_rewritten_as_enable_control():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _high_voltage_enable_intent()
    intent["obligations"][0]["parameter"] = "output voltage"
    completed = complete_architecture_payload(intent)
    buck = next(row for row in completed["requirements"] if row["id"] == "buck")
    assert buck.get("parameters", {}).get("enable_control") is not True
    assert "enable_jumper" not in buck.get("obligation_ids", [])


def test_owned_enable_shunt_rejects_an_external_high_voltage_drive():
    intent = _high_voltage_enable_intent()
    buck = next(row for row in intent["requirements"] if row["id"] == "buck")
    buck["parameters"] = {"enable_control": True}
    buck["obligation_ids"] = ["enable_jumper"]
    buck["ties"] = {"enable": "VIN18"}
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    assert "unsafe_enable_jumper_control" in {row.code for row in rejected.value.diagnostics}




def test_off_board_signal_gets_a_connector_holding_its_signal_gnd_and_rails():
    architecture = derive_architecture(_hub75_intent())
    led_string = _requirement(architecture, "led_led_string")
    assert led_string.role == "connector"
    assert led_string.ports == {"pin1": "LED_OUT", "pin2": "GND", "pin3": "VBUS"}
    speaker = _requirement(architecture, "esp32_speaker")
    assert speaker.ports == {"pin1": "SPEAKER_PWM", "pin2": "GND"}


def test_signal_restating_a_rail_connection_joins_the_rail():
    """A model that both declares a rail and names the same wire is not refused for it."""
    intent = _hub75_intent()
    intent["signals"] = [
        *intent["signals"],
        {"name": "VBUS_IN", "from": "usb_power.vbus", "to": "buck.input"},
    ]
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "buck").ports["input"] == "VBUS"
    assert not any(row.name == "VBUS_IN" for row in architecture.inter_sheet_nets)
    assert any("join rail VBUS" in row for row in architecture.assumptions)


def test_signal_restating_a_rail_at_the_edge_exposes_the_rail():
    """The same statement pointed off-board gets a connector carrying that rail, not a crash.

    The canary (`r2r-dac`, 2026-09-15) hit `KeyError: 'logic_power_power_input'` here: this
    branch opens the edge connector without binding a signal to it, and the close-out loop
    indexed `bindings[connector_id]` directly.
    """
    intent = _hub75_intent()
    intent["signals"] = [
        *intent["signals"],
        {"name": "VBUS_IN", "from": "usb_power.vbus", "to": "edge:POWER_INPUT"},
    ]
    architecture = derive_architecture(intent)
    connector = _requirement(architecture, "usb_power_power_input")
    assert connector.sheet == "POWER INPUT"
    assert sorted(connector.ports) == ["pin1", "pin2"]
    assert connector.ports["pin1"] == "GND"
    assert connector.ports["pin2"] == "VBUS"
    # The rail the connector exposes gains this sheet as an endpoint (direction input:
    # a header that carries the rail out is fed by it).
    assert ("POWER INPUT", "input") in [
        (row.sheet, row.direction) for row in _net(architecture, "VBUS").endpoints
    ]


def test_edge_label_naming_a_declared_sheet_puts_the_connector_there():
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "SPEAKER",
            "stem": "SPEAKER",
            "role": "connector",
            "function": "Speaker output connector.",
        }
    )
    intent["signals"] = [
        row if row["name"] != "SPEAKER_PWM" else {**row, "to": "edge:SPEAKER"}
        for row in intent["signals"]
    ]
    architecture = derive_architecture(intent)
    speaker = next(
        row
        for row in architecture.requirements
        if row.sheet == "SPEAKER" and row.role == "connector"
    )
    assert speaker.ports == {"pin1": "SPEAKER_PWM", "pin2": "GND"}
    assert [(row.sheet, row.direction) for row in _net(architecture, "SPEAKER_PWM").endpoints] == [
        ("MCU", "output"),
        ("SPEAKER", "input"),
    ]


def test_interfaces_follow_the_ports_the_design_bound():
    """A declared interface with no bound member is not a request, and a bound member implies one."""
    intent = _hub75_intent()
    intent["requirements"] = [
        {**row, "interfaces": ["parallel_output", "pwm", "i2c_controller"]}
        if row["id"] == "esp32"
        else row
        for row in intent["requirements"]
    ]
    architecture = derive_architecture(intent)
    mcu = _requirement(architecture, "esp32")
    # The MCU bound `output_*` pins only: no bus was requested, so no bus is asked of the allocator.
    assert mcu.interfaces == []
    assert "parallel_output_count" not in mcu.parameters

    intent["requirements"] = [
        {**row, "interfaces": ["i2c_controller"]} if row["id"] == "esp32" else row
        for row in intent["requirements"]
    ]
    intent["signals"] = [
        *intent["signals"],
        {"name": "I2C_SDA", "from": "esp32.sda", "to": "esp32.scl"},
    ]
    # `sda`/`scl` bound on an allocatable recipe are an I2C request even before the bus is
    # complete; the interface follows the ports, and the resolver still reports an idle bus.
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "esp32").interfaces == ["i2c_controller"]


def test_parallel_output_count_comes_from_the_bound_ports():
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "LED BANK",
            "stem": "LED_BANK",
            "role": "connector",
            "function": "Three-channel LED output bank.",
        }
    )
    intent["requirements"] = [
        {**row, "interfaces": ["parallel_output"]} if row["id"] == "esp32" else row
        for row in intent["requirements"]
    ] + [
        {
            "id": "led_bank",
            "sheet": "LED BANK",
            "role": "connector",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "male"},
            "functional_blocks": ["ADDRESSABLE_LED_OUTPUT"],
        }
    ]
    intent["signals"] = [
        {"name": f"LED_{n}", "from": f"esp32.parallel_{n}", "to": f"led_bank.pin{n + 1}"}
        for n in range(3)
    ] + intent["signals"]
    architecture = derive_architecture(intent)
    mcu = _requirement(architecture, "esp32")
    assert mcu.parameters["parallel_output_count"] == 3
    assert mcu.interfaces == ["parallel_output"]


def test_connector_supply_exposes_the_rail_on_a_pin():
    """A connector does not draw from a rail, it exposes one — the pin is derived, not refused."""
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "LED STRING",
            "stem": "LED_STRING",
            "role": "connector",
            "function": "Addressable LED string output connector.",
        }
    )
    intent["requirements"].append(
        {
            "id": "led_string",
            "sheet": "LED STRING",
            "role": "connector",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "male"},
            "supply": "VBUS",
            "functional_blocks": ["ADDRESSABLE_LED_OUTPUT"],
        }
    )
    intent["signals"] = [
        row if row["name"] != "LED_DATA" else {**row, "to": ["led.data_in", "led_string.pin1"]}
        for row in intent["signals"]
    ]
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "led_string").ports == {
        "pin1": "LED_DATA",
        "pin2": "GND",
        "pin3": "VBUS",
    }


def test_abbreviated_requirement_reference_resolves_when_unambiguous():
    intent = _hub75_intent()
    intent["signals"] = [
        {**row, "to": ["hub.addr_b"]} if row["name"] == "HUB75_ADDR_B" else row
        for row in intent["signals"]
    ]
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "hub75").ports["addr_b"] == "HUB75_ADDR_B"

    ambiguous = _hub75_intent()
    ambiguous["sheets"].append(
        {
            "name": "LED STRING",
            "stem": "LED_STRING",
            "role": "connector",
            "function": "Addressable LED string output connector.",
        }
    )
    ambiguous["requirements"].append(
        {
            "id": "led_string",
            "sheet": "LED STRING",
            "role": "connector",
            # A genuinely model-owned family: this test is about the abbreviated
            # reference, and a known lowerer here would add its own (real)
            # contract diagnostic, so the assertion would name two causes at once.
            "family": "led-string-output",
            "functional_blocks": ["ADDRESSABLE_LED_OUTPUT"],
        }
    )
    ambiguous["signals"] = [
        {**row, "to": ["le.pin1"]} if row["name"] == "SPEAKER_PWM" else row
        for row in ambiguous["signals"]
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(ambiguous)
    assert [row.code for row in excinfo.value.diagnostics] == ["unknown_signal_requirement"]


def test_signal_restating_a_ground_connection_joins_ground():
    """Wiring ground explicitly is redundant, not a contradiction."""
    intent = _hub75_intent()
    intent["signals"] = [
        *intent["signals"],
        {"name": "MCU_GND", "from": "esp32.gnd", "to": ["hub75.gnd", "edge:SPEAKER"]},
    ]
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "hub75").ports["gnd"] == "GND"
    assert not any(row.name == "MCU_GND" for row in architecture.inter_sheet_nets)


def test_optional_continuation_output_is_exposed_only_when_a_peer_exists():
    """A chain driver's continuation output is optional, not invented.

    The WS2812 recipe marks `data_out` optional because a chain's last pixel
    legitimately leaves DOUT unconnected (the round-ring reference relies on it).
    The architecture must therefore expose it only when the intent declares a
    peer — and then bind it to that peer's net, never to a made-up connector.
    """
    base = _hub75_intent()
    with_peer = derive_architecture(base)
    led = _requirement(with_peer, "led")
    assert led.ports["data_out"] == "LED_OUT"
    assert [(row.sheet, row.direction) for row in _net(with_peer, "LED_OUT").endpoints] == [
        ("LED", "output"),
        ("LED STRING", "input"),
    ]

    without_peer = _hub75_intent()
    without_peer["signals"] = [row for row in without_peer["signals"] if row["name"] != "LED_OUT"]
    architecture = derive_architecture(without_peer)
    assert set(_requirement(architecture, "led").ports) == {"vdd", "gnd", "data_in"}
    # No connector is invented for an output the intent never declared.
    assert not any(row.id == "led_data_out" for row in architecture.requirements)


def test_half_a_usb_pair_is_refused():
    intent = _hub75_intent()
    intent["signals"] = [row for row in intent["signals"] if row["name"] != "USB_D_N"]
    with pytest.raises(ArchitectureIntentError):
        derive_architecture(intent)


def test_port_that_does_not_exist_is_refused_with_the_valid_ones():
    intent = _hub75_intent()
    intent["signals"] = [
        *intent["signals"],
        # HUB75's '245 interface has r0/r1, not a third colour channel.
        {"name": "HUB75_R2", "from": "hub75.r2", "to": "esp32.output_pwm1"},
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    diagnostic = excinfo.value.diagnostics[0]
    assert diagnostic.code == "unknown_interface_port"
    assert "requested=r2" in diagnostic.evidence
    assert "r0" in diagnostic.evidence[0]


def test_supply_must_name_a_declared_rail():
    intent = _hub75_intent()
    intent["requirements"] = [
        {**row, "supply": "+3V3"} if row["id"] == "hub75" else row for row in intent["requirements"]
    ]
    # `+3V3` exists, so the failure has to come from a rail nobody declared.
    intent["power"]["rails"].pop("+3V3")
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    codes = {row.code for row in excinfo.value.diagnostics}
    assert "unknown_supply_rail" in codes


def test_uncurated_part_without_a_declared_interface_is_refused_once():
    """Without a recipe or declared interface, do not commit a missing part."""
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "SENSOR",
            "stem": "SENSOR",
            "role": "sensor",
            "function": "Read temperature and humidity.",
        }
    )
    intent["requirements"].append(
        {
            "id": "bme",
            "sheet": "SENSOR",
            "role": "sensor",
            "family": "bme680",
            "exact_part": "BME680",
            "supply": "+3V3",
            "functional_blocks": ["SENSOR"],
        }
    )
    intent["requirements"] = [
        {**row, "interfaces": ["i2c_controller"]} if row["id"] == "esp32" else row
        for row in intent["requirements"]
    ]
    intent["signals"] += [
        {"name": "I2C_SDA", "from": "esp32.sda", "to": "bme.sda"},
        {"name": "I2C_SCL", "from": "esp32.scl", "to": "bme.scl"},
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    assert [row.code for row in excinfo.value.diagnostics] == ["unknown_part_refused"]
    assert "bme680" in excinfo.value.diagnostics[0].message

    for row in intent["requirements"]:
        if row["id"] == "bme":
            row["declared_ports"] = [
                {"key": "vdd", "direction": "power", "function": "3.3 V supply"},
                {"key": "gnd", "direction": "power", "function": "ground"},
                {"key": "sda", "direction": "bidirectional", "function": "I2C data"},
                {"key": "scl", "direction": "input", "function": "I2C clock"},
            ]
    architecture = derive_architecture(intent)
    assert architecture.declared_interfaces == ["bme"]
    assert [row.code for row in architecture.advisories] == []
    assert _requirement(architecture, "bme").ports == {
        "gnd": "GND",
        "vdd": "+3V3",
        "sda": "I2C_SDA",
        "scl": "I2C_SCL",
    }




def test_generic_named_mcu_keeps_a_reviewed_explicit_member_instead_of_the_default():
    from kicraft.design.recipes.resolver import resolve_architecture_recipes

    architecture = derive_architecture(_hub75_intent())
    resolved = resolve_architecture_recipes(architecture, {"named_parts": ["ESP32-S3"]})
    assert not resolved.blocking
    assert resolved.exact_parts["esp32"] == "ESP32-S3-WROOM-1-N8R8"
    for incompatible in ("ESP32-C3", "ESP32-S3-MINI-1U-N4R2"):
        rejected = resolve_architecture_recipes(architecture, {"named_parts": [incompatible]})
        assert any(row.code == "missing_recipe_requirement" for row in rejected.blocking)






def test_external_load_current_diagnostic_does_not_invent_a_rating():
    """The load current is an upstream fact, not an architecture default."""
    from kicraft.design.stage_semantics import diagnose_stage, external_load_budget_stated
    from kicraft.server.stage_contracts import _normalize_stage_response

    state = {"intent": {
        "goal": "a USB-C ESP32-S3 HUB75 controller and LED string",
        "constraints": [], "named_parts": [],
        "inferred_expertise": "intermediate", "assumptions": [],
    }, "functional_spec": {"blocks": [
        {"name": "USB_C_PD_INPUT", "category": "power", "purpose": "Accept USB-C 5 V power."},
        {"name": "POWER_DISTRIBUTION", "category": "power", "purpose": "Supply the 3.3 V logic rail."},
        {"name": "ESP32_S3_CONTROLLER", "category": "process", "purpose": "Control the display and LEDs."},
        {"name": "HUB75_DISPLAY_INTERFACE", "category": "interface", "purpose": "Drive a HUB75 display."},
        {"name": "ADDRESSABLE_LED_OUTPUT", "category": "drive", "purpose": "Supply and drive an external LED string."},
    ], "connections": [
        {"from_block": "USB_C_PD_INPUT", "to_block": "HUB75_DISPLAY_INTERFACE",
         "signal_type": "power", "description": "5 V power for the external display."},
        {"from_block": "USB_C_PD_INPUT", "to_block": "ADDRESSABLE_LED_OUTPUT",
         "signal_type": "power", "description": "5 V power for the external LED string."},
    ]}}
    brief = state["intent"]["goal"]
    slot, _ = _normalize_stage_response("architecture", _hub75_intent(), {})
    codes = {finding.code for finding in diagnose_stage(
        "architecture", brief=brief, upstream_state=state, candidate=slot,
    )}
    assert "architecture_external_load_current_unspecified" in codes
    assert not external_load_budget_stated(brief)
    assert external_load_budget_stated(f"{brief} drawing 2 A at 5 V")


def test_intent_slot_rejects_unknown_fields_and_partial_ranges():
    with pytest.raises(ValueError):
        ArchitectureIntent.model_validate({**_hub75_intent(), "power_nets": ["VBUS"]})
    intent = _hub75_intent()
    intent["signals"] = [
        *intent["signals"],
        {"name": "X{n}", "from": "a.b{n}", "to": "c.d", "start": 0},
    ]
    with pytest.raises(ValueError):
        ArchitectureIntent.model_validate(intent)


def test_declared_interface_supply_binds_the_pin_it_names():
    """A declared interface that names its supply pin `vcc` (not `vdd`) still takes the rail.

    The canary (2026-09-15, `rs485-terminal`, `thermocouple-amp`, `lora-node`) refused four
    briefs whose interfaces name `vcc`; the rail lookup only knew `vdd`/`vm`/`vin`/`input`.
    """
    intent = _hub75_intent()
    intent["requirements"] = [
        (
            {
                **row,
                "declared_ports": [
                    {"key": "vcc", "direction": "power", "function": "5 V input"},
                    {"key": "gnd", "direction": "power", "function": "ground"},
                ],
            }
            if row["id"] == "usb_power"
            else row
        )
        for row in intent["requirements"]
    ]
    intent["requirements"].append(
        {
            "id": "xcvr",
            "sheet": "MCU",
            "role": "bus_interface",
            "family": "transceiver",
            "supply": "VBUS",
            "declared_ports": [
                {"key": "vcc", "direction": "power", "function": "logic supply"},
                {"key": "gnd", "direction": "power", "function": "ground"},
                {"key": "a", "direction": "bidirectional", "function": "bus A"},
            ],
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "xcvr").ports == {"vcc": "VBUS", "gnd": "GND"}


def test_lowerer_family_supply_uses_the_keys_the_family_publishes():
    """A lowerer family publishes its own port keys; a rail binds to the supply one.

    The canary (2026-09-15, `esp32-s3-sensor` and eight more) refused requirements whose family
    is a lowerer, because the derivation treated every lowerer as an empty open vocabulary.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "servo_power",
            "sheet": "HUB75",
            "role": "connector",
            "family": "connector-bank",
            "parameters": {"channels": 1},
            "supply": "VBUS",
            "functional_blocks": ["HUB75_DISPLAY_INTERFACE"],
        }
    )
    intent["signals"].append(
        {"name": "SERVO", "from": "esp32.output_servo", "to": "servo_power.signal0"}
    )
    architecture = derive_architecture(intent)
    ports = _requirement(architecture, "servo_power").ports
    assert ports["vdd"] == "VBUS"
    assert ports["gnd"] == "GND"


def test_qualified_supply_pin_is_picked_by_the_rail_name():
    """Two qualified supply pins on one interface: the rail's own name decides.

    The canary (2026-09-15, `rs485-terminal`) refused an isolator declaring `+5V_LOGIC` whose
    interface names `vdd_logic` and `vdd_field` — neither is a bare `vdd`.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "logic_reg",
            "sheet": "POWER",
            "role": "regulator",
            "family": "tlv62569-3v3",
            "supply": "VBUS",
            "functional_blocks": ["POWER_DISTRIBUTION"],
        }
    )
    intent["power"]["rails"]["+5V_LOGIC"] = {"voltage": 3.3, "from": "logic_reg.output"}
    intent["requirements"].append(
        {
            "id": "isolator",
            "sheet": "MCU",
            "role": "bus_interface",
            "family": "isolator",
            "supply": "+5V_LOGIC",
            "declared_ports": [
                {"key": "vdd_logic", "direction": "power", "function": "logic-side supply"},
                {"key": "vdd_field", "direction": "power", "function": "field-side supply"},
                {"key": "logic_tx", "direction": "output", "function": "logic-side transmit"},
            ],
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    architecture = derive_architecture(intent)
    ports = _requirement(architecture, "isolator").ports
    assert ports["vdd_logic"] == "+5V_LOGIC"
    assert "vdd_field" not in ports


def test_declared_interface_persists_explicit_isolated_supply_and_reference_domains():
    intent = _hub75_intent()
    intent["power"]["rails"].update(
        {
            "GND_LOGIC": {"voltage": 0.0},
            "GND_FIELD": {"voltage": 0.0},
        }
    )
    intent["requirements"].append(
        {
            "id": "max31855",
            "sheet": "MCU",
            "role": "sensor",
            "family": "max31855",
            "exact_part": "MAX31855KASA+",
            "supply_bindings": {"vdd": "+3V3"},
            "reference_bindings": {"gnd_logic": "GND_LOGIC", "gnd_field": "GND_FIELD"},
            "declared_ports": [
                {
                    "key": "vdd",
                    "pin": "4",
                    "direction": "power",
                    "function": "logic supply",
                    "supply_rail": "+3V3",
                },
                {
                    "key": "gnd_logic",
                    "pin": "2",
                    "direction": "power",
                    "function": "logic reference",
                    "reference_domain": "GND_LOGIC",
                },
                {
                    "key": "gnd_field",
                    "pin": "1",
                    "direction": "power",
                    "function": "thermocouple reference",
                    "reference_domain": "GND_FIELD",
                },
                {"key": "sck", "pin": "5", "direction": "input", "function": "SPI clock"},
            ],
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )

    requirement = _requirement(derive_architecture(intent), "max31855")

    assert requirement.ports == {
        "vdd": "+3V3",
        "gnd_logic": "GND_LOGIC",
        "gnd_field": "GND_FIELD",
    }
    assert requirement.declared_interface is not None
    assert {port.key: port.pin for port in requirement.declared_interface.ports}["sck"] == "5"


def test_declared_interface_refuses_conflicting_per_port_supply_domains():
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "isolator",
            "sheet": "MCU",
            "role": "bus_interface",
            "family": "isolator",
            "supply_bindings": {"vdd_logic": "+3V3"},
            "declared_ports": [
                {
                    "key": "vdd_logic",
                    "pin": "1",
                    "direction": "power",
                    "function": "logic supply",
                    "supply_rail": "VBUS",
                }
            ],
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )

    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)

    assert "conflicting_supply_binding" in {row.code for row in rejected.value.diagnostics}


def test_valid_status_led_uses_only_its_published_drive_and_reference_ports():
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "status",
            "sheet": "MCU",
            "role": "driver",
            "family": "status-led",
            "parameters": {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 2},
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    intent["signals"].append(
        {"name": "STATUS", "from": "esp32.output_status", "to": "status.drive"}
    )

    requirement = _requirement(derive_architecture(intent), "status")

    assert requirement.ports == {"drive": "STATUS", "gnd": "GND"}


def test_typed_original_obligation_must_be_owned_and_persists_on_requirement():
    intent = _hub75_intent()
    obligation = {
        "kind": "physical",
        "original_obligation_id": "status_led",
        "component_class": "status-led",
    }
    intent["obligations"] = [obligation]
    next(row for row in intent["requirements"] if row["id"] == "led")["obligation_ids"] = [
        "status_led"
    ]

    architecture = derive_architecture(intent)
    requirement = _requirement(architecture, "led")

    assert architecture.obligations[0].model_dump() == obligation
    assert requirement.obligations[0].model_dump() == obligation


def test_quantitative_obligations_reject_nonfinite_values():
    from kicraft.design.models import QuantitativeObligation

    with pytest.raises(ValueError):
        QuantitativeObligation(
            kind="quantitative",
            original_obligation_id="supply_current",
            quantity="output current",
            relation="minimum",
            value=float("nan"),
            unit="A",
        )


def test_approved_uno_template_requires_and_constructs_each_explicit_stacking_owner():
    from kicraft.form_factors import get_template

    template = get_template("arduino_uno_shield")
    assert template is not None and template.validated
    intent = _hub75_intent()
    intent["standard_form_factor"] = template.key
    intent["sheets"].append(
        {
            "name": "UNO HEADERS",
            "stem": "UNO_HEADERS",
            "role": "connector",
            "function": "Arduino Uno shield stacking interface.",
        }
    )
    for connector in template.fixed_connectors:
        intent["requirements"].append(
            {
                "id": f"uno_{connector.role}",
                "sheet": "UNO HEADERS",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "standard_stacking_role": connector.role,
                "ties": {
                    f"pin{index}": net for index, net in enumerate(connector.net_by_pin, start=1)
                },
                "functional_blocks": ["UNO_HOST_INTERFACE"],
            }
        )

    architecture = derive_architecture(intent)

    owned = {
        requirement.standard_stacking_role: requirement
        for requirement in architecture.requirements
        if requirement.standard_stacking_role
    }
    assert set(owned) == {connector.role for connector in template.fixed_connectors}
    assert owned["power"].ports["pin6"] == "GND"
    assert owned["power"].ports["pin1"] == "NC"


def test_unused_template_pin_names_become_no_connects_not_nets():
    """A template pin name is the HOST's label, not a net of this board.

    The four headers carry the template's full 32-pin map (SCL, SDA, AREF, D13..D0,
    A0..A5, IOREF, RESET), while a shield that never uses those signals realizes only the
    rails it draws from. Binding the rest would put a host label on a net with a single
    pin -- exactly the dangling label §9.15 refuses, and what stopped the proto-shield
    brief from wiring ("deterministic wiring binds a singleton signal without a declared
    architecture endpoint"). The pin stays on the connector (its physical size comes from
    the port count) and becomes a no-connect.
    """
    from kicraft.form_factors import get_template

    template = get_template("arduino_uno_shield")
    intent = _hub75_intent()
    intent["standard_form_factor"] = template.key
    intent["sheets"].append(
        {
            "name": "UNO HEADERS",
            "stem": "UNO_HEADERS",
            "role": "connector",
            "function": "Arduino Uno shield stacking interface.",
        }
    )
    for connector in template.fixed_connectors:
        intent["requirements"].append(
            {
                "id": f"uno_{connector.role}",
                "sheet": "UNO HEADERS",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "standard_stacking_role": connector.role,
                "functional_blocks": ["UNO_HOST_INTERFACE"],
            }
        )

    architecture = derive_architecture(intent)
    owned = {
        requirement.standard_stacking_role: requirement
        for requirement in architecture.requirements
        if requirement.standard_stacking_role
    }
    # Host signal labels nobody on this board drives: no-connect, never a one-pin net.
    for role, pins in (
        ("digital_high", ("pin1", "pin2", "pin3", "pin5")),
        ("digital_low", ("pin1", "pin2")),
        ("analog", ("pin1", "pin6")),
    ):
        for pin in pins:
            assert owned[role].ports[pin] == "NC", (role, pin, owned[role].ports[pin])
    # The rails the shield draws from stay bound, and ground stays ground.
    assert owned["digital_high"].ports["pin4"] == "GND"
    assert owned["power"].ports["pin4"] == "+3V3"
    assert owned["power"].ports["pin5"] == "+5V"
    assert owned["power"].ports["pin1"] == "NC"
    # The connector is still the template's own size (the ports carry every pin).
    assert len(owned["digital_high"].ports) == 10
    assert len(owned["analog"].ports) == 6


def _declared_port_misuse_intent(
    *, vdd_both: bool, sig_reference: bool, spare_both: bool = False
) -> dict:
    """The reference intent plus one uncurated part carrying declared ports."""
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "SENSOR",
            "stem": "SENSOR",
            "role": "analog_block",
            "function": "Condition a sensor signal.",
        }
    )
    vdd = {"key": "vdd", "direction": "power", "function": "3.3 V supply", "supply_rail": "+3V3"}
    if vdd_both:
        vdd["reference_domain"] = "GND"
    sig = {"key": "sig", "direction": "output", "function": "conditioned output"}
    if sig_reference:
        sig["reference_domain"] = "GND"
    # A pin the design neither powers nor wires: a stated rail *and* a stated reference are
    # two claims about one net, with no signal to arbitrate them.
    spare = {"key": "spare", "direction": "input", "function": "unused input"}
    if spare_both:
        spare["supply_rail"] = "+3V3"
        spare["reference_domain"] = "GND"
    intent["requirements"].append(
        {
            "id": "sensor_af",
            "sheet": "SENSOR",
            "role": "analog_block",
            "family": "uncurated-sensor-frontend",
            "declared_ports": [
                vdd,
                {
                    "key": "gnd",
                    "direction": "power",
                    "function": "ground",
                    "reference_domain": "GND",
                },
                {
                    "key": "csb",
                    "direction": "input",
                    "function": "chip select, tied high",
                    "supply_rail": "+3V3",
                },
                sig,
                *([spare] if spare_both else []),
            ],
        }
    )
    intent["signals"].append({"name": "SENSOR_SIG", "from": "sensor_af.sig", "to": "edge:SENSOR"})
    return intent


def test_declared_port_domain_statement_on_a_signal_port_is_derived():
    """`reference_domain: GND` on a signal port is the signal's domain, not the pin's tie.

    A model commonly writes reference_domain='GND' (and supply_rail=<its own supply>) on
    every declared port meaning "ground-referenced" / "belongs to the 3V3 domain". The field
    name cannot tell that apart from the net the pin is tied to, and the design's own signals
    already state the pin's net, so the compiler takes the signal and records the statement
    instead of failing the run for it (moves 1a-1b of the yield-recovery plan).
    """
    intent = _declared_port_misuse_intent(vdd_both=True, sig_reference=True)
    architecture = derive_architecture(intent)
    requirement = next(row for row in architecture.requirements if row.id == "sensor_af")
    assert requirement.ports["sig"] == "SENSOR_SIG"
    notes = "\n".join(architecture.assumptions)
    assert "the signal owns the pin" in notes
    assert "the supply input owns the pin" in notes


def test_declared_port_tie_misuse_is_still_refused_when_unplaceable():
    """What the compiler cannot place stays a refusal, named where it is written.

    A pin the design neither powers nor wires, carrying a rail *and* a reference, is two
    claims about one net with no signal to arbitrate: that stays `declared_port_double_bound`.
    """
    intent = _declared_port_misuse_intent(vdd_both=False, sig_reference=False, spare_both=True)
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    codes = {row.code for row in excinfo.value.diagnostics}
    assert "declared_port_double_bound" in codes


def test_declared_port_unrelated_domain_on_a_signal_port_is_still_refused():
    """A net that is not the requirement's own supply or ground is a different statement.

    The derive covers the domain statement about the rail that feeds the requirement. A signal
    port pinned to some other domain is not that, so `declared_signal_port_tied` still names it.
    """
    intent = _declared_port_misuse_intent(vdd_both=False, sig_reference=False)
    intent["power"]["rails"]["GND_LOGIC"] = {"voltage": 0.0}
    sensor = next(row for row in intent["requirements"] if row["id"] == "sensor_af")
    sig = next(port for port in sensor["declared_ports"] if port["key"] == "sig")
    sig["reference_domain"] = "GND_LOGIC"
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    codes = {row.code for row in excinfo.value.diagnostics}
    assert "declared_signal_port_tied" in codes


def test_declared_port_tie_on_supply_ground_and_strap_pins_is_legal():
    """The field's real meaning: the supply pin, the ground pin, and a strapped pin.

    `vdd` carries its rail, `gnd` is tied to its reference, and `csb` is a signal pin
    held at the rail — none of these is the misuse, so the guard must not fire.
    """
    intent = _declared_port_misuse_intent(vdd_both=False, sig_reference=False)
    try:
        derive_architecture(intent)
    except ArchitectureIntentError as exc:
        codes = {row.code for row in exc.value.diagnostics}
        assert "declared_port_double_bound" not in codes
        assert "declared_signal_port_tied" not in codes


def test_obligation_ownership_refusal_names_the_fix():
    """An obligation listed only at the top level must be refused with an actionable message.

    The draft has to be repairable from the error alone: name the obligation and the
    invariant (the implementing requirement names the committed row's id in
    `obligation_ids`), not just "ownership mismatch", which the model cannot act on.
    """
    from pydantic import ValidationError

    intent = _hub75_intent()
    intent["obligations"] = [
        {
            "kind": "physical",
            "original_obligation_id": "single-sensor-input",
            "component_class": "single-sensor-input",
        }
    ]
    with pytest.raises(ValidationError) as excinfo:
        derive_architecture(intent)
    message = str(excinfo.value)
    assert "single-sensor-input" in message
    assert "listed_at_top_level_only" in message
    assert "obligation_ids" in message


def test_two_rails_from_one_source_port_merge_into_one_node():
    """`VBUS` and `+5V` declared from one port are one rail, not a conflict.

    The beacon draft (frozen replay `curR-b3`) declared both from `usb.vbus`. A port carries one
    net, so the second rail's bind refused `conflicting_port_binding` and the model re-emitted the
    same draft on every attempt. One node declared twice is normalized instead.
    """
    intent = _hub75_intent()
    intent["power"]["rails"]["+5V"] = {"voltage": 5.0, "from": "usb_power.vbus"}
    next(row for row in intent["requirements"] if row["id"] == "hub75")["supply"] = "+5V"
    next(row for row in intent["requirements"] if row["id"] == "led")["supply_bindings"] = {
        "vdd": "+5V"
    }

    architecture = derive_architecture(intent)

    assert architecture.power_nets == ["GND", "+3V3", "VBUS"]
    assert _requirement(architecture, "hub75").ports["vdd_5v"] == "VBUS"
    assert _requirement(architecture, "led").ports["vdd"] == "VBUS"
    assert [row.message for row in architecture.advisories if row.code == "rail_alias_merged"] == [
        "rail '+5V' is the same node as 'VBUS' (both declared from 'usb_power.vbus'); "
        "the design carries one rail"
    ]


def test_declared_supply_rail_named_by_the_alias_is_rewritten():
    """An alias reachable through a declared port's `supply_rail` is rewritten too.

    `supply_rail` on a declared port feeds the same supply-binding table as `supply_bindings`;
    leaving the alias there would swap the merge for an `unknown_supply_rail` refusal.
    """
    intent = _declared_port_misuse_intent(vdd_both=False, sig_reference=False)
    intent["power"]["rails"]["+5V"] = {"voltage": 5.0, "from": "usb_power.vbus"}
    csb = next(
        port
        for port in intent["requirements"][-1]["declared_ports"]
        if port["key"] == "csb"
    )
    csb["supply_rail"] = "+5V"

    architecture = derive_architecture(intent)

    assert next(row for row in architecture.requirements if row.id == "sensor_af").ports[
        "csb"
    ] == "VBUS"


def test_two_rails_from_one_port_at_different_voltages_still_refuse():
    """Voltage is the merge's boundary: 5 V and 3.3 V off one port are two different nodes."""
    intent = _hub75_intent()
    intent["power"]["rails"]["+5V"] = {"voltage": 3.3, "from": "usb_power.vbus"}

    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)

    row = next(d for d in excinfo.value.diagnostics if d.code == "conflicting_port_binding")
    assert "rail '+5V'" in row.message


def test_a_signal_named_after_the_alias_keeps_the_rail_declaration():
    """A rail a signal carries the name of is never collapsed: that conflict is its own refusal."""
    intent = _hub75_intent()
    intent["power"]["rails"]["+5V"] = {"voltage": 5.0, "from": "usb_power.vbus"}
    intent["signals"] = [
        {**row, "name": "+5V"} if row["name"] == "USB_D_P" else row for row in intent["signals"]
    ]

    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)

    codes = {row.code for row in excinfo.value.diagnostics}
    assert "conflicting_port_binding" in codes  # the duplicate rail bind is untouched
    assert "signal_names_rail" in codes


def test_independent_signals_cannot_share_a_single_input_port():
    """A switch input cannot receive two independently controlled MCU nets."""
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "SW",
            "stem": "SW",
            "role": "user_io",
            "function": "Microstep select switches.",
        }
    )
    intent["requirements"].append(
        {
            "id": "microstep",
            "sheet": "SW",
            "role": "user_io",
            "family": "switch-input",
            "parameters": {"pull_policy": "internal"},
            "functional_blocks": ["MICROSTEP_SELECT"],
        }
    )
    intent["signals"] = [
        *intent["signals"],
        {"name": "MS1", "from": "esp32.gpio4", "to": "microstep.signal"},
        {"name": "MS2", "from": "esp32.gpio5", "to": "microstep.signal"},
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    row = next(d for d in excinfo.value.diagnostics if d.code == "conflicting_port_binding")
    assert row.requirement_id == "microstep"


def test_pattern_lowerer_port_refusal_prints_its_contract_not_none():
    """A pattern lowerer publishes words, not keys; the menu must not read "(none)".

    Every port refusal embeds the requirement's port menu. For a family whose ports
    are a pattern (screw-terminal's pinN/pN), an empty menu teaches the draft nothing.
    """
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "TERM",
            "stem": "TERM",
            "role": "connector",
            "function": "Sensor terminal.",
        }
    )
    intent["requirements"].append(
        {
            "id": "sensor_term",
            "sheet": "TERM",
            "role": "connector",
            "family": "screw-terminal",
            "functional_blocks": ["SENSOR_INPUT"],
        }
    )
    intent["signals"] = [
        *intent["signals"],
        {"name": "SENSOR_ADC", "from": "esp32.gpio6", "to": "sensor_term.nope"},
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)
    rows = [d for d in excinfo.value.diagnostics if d.code == "unknown_interface_port"]
    assert rows, [d.code for d in excinfo.value.diagnostics]
    assert "(none)" not in rows[0].evidence[0]
    assert "pin" in rows[0].evidence[0].lower()


def test_lowerer_supply_without_a_published_port_is_derived_not_refused():
    """A status LED draws its current from its own `drive` signal, not from a rail pin.

    The canary (2026-09-17, `esp32-s3-sensor`, `chamfered-badge`, `star-ornament`) refused
    twelve drafts with `unsupported_supply_port` because the lowerer publishes no supply
    contact. The rail is the intent and it lands on drive/gnd; nothing else is invented, and
    the derivation says so in the assumptions.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "status",
            "sheet": "MCU",
            "role": "driver",
            "family": "status-led",
            "parameters": {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 2},
            "supply": "+3V3",
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    intent["signals"].append(
        {"name": "STATUS", "from": "esp32.output_status", "to": "status.drive"}
    )

    architecture = derive_architecture(intent)

    assert _requirement(architecture, "status").ports == {"drive": "STATUS", "gnd": "GND"}
    assert any(
        "status" in note and "publishes no supply port" in note for note in architecture.assumptions
    )


def test_published_lowerer_supply_contact_takes_the_declared_rail():
    """A lowerer that publishes `vdd` gets its rail there without the model binding it.

    The port set a lowerer's own build code needs is the compiler's to complete: the rail a
    requirement declares lands on the published supply contact, so `unbound_required_port`
    and the contract check read a document the model never wrote.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "pullups",
            "sheet": "MCU",
            "role": "bus_interface",
            "family": "i2c-pullups",
            "parameters": {"speed_hz": 400000, "bus_capacitance_pf": 50, "voltage": 3.3},
            "supply": "+3V3",
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    intent["signals"].extend(
        [
            {"name": "SDA", "from": "esp32.sda", "to": "pullups.sda"},
            {"name": "SCL", "from": "esp32.scl", "to": "pullups.scl"},
        ]
    )

    ports = _requirement(derive_architecture(intent), "pullups").ports

    assert ports["vdd"] == "+3V3"
    assert ports["sda"] == "SDA" and ports["scl"] == "SCL"


def test_unpublished_authored_supply_port_falls_back_to_the_family_port():
    """A rail named on a port the family does not publish still reaches the part.

    `supply_bindings` is an optional refinement: when the named pin is not one the family
    publishes, the rail is bound to the family's own supply port instead of refusing the
    draft for a name the compiler can derive.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "pullups",
            "sheet": "MCU",
            "role": "bus_interface",
            "family": "i2c-pullups",
            "supply_bindings": {"vdd_logic": "+3V3"},
            "parameters": {"speed_hz": 400000, "bus_capacitance_pf": 50, "voltage": 3.3},
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    intent["signals"].extend(
        [
            {"name": "SDA", "from": "esp32.sda", "to": "pullups.sda"},
            {"name": "SCL", "from": "esp32.scl", "to": "pullups.scl"},
        ]
    )

    ports = _requirement(derive_architecture(intent), "pullups").ports

    assert ports["vdd"] == "+3V3"
    assert "vdd_logic" not in ports


def _intent_with_programming_header() -> dict:
    intent = _hub75_intent()
    intent["sheets"].append(
        {
            "name": "SWD",
            "stem": "SWD",
            "role": "programming",
            "function": "Programming header.",
        }
    )
    intent["requirements"].append(
        {
            "id": "swd",
            "sheet": "SWD",
            "role": "programming",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "male"},
            "functional_blocks": ["ESP32_S3_CONTROLLER"],
        }
    )
    return intent


@pytest.mark.parametrize("source_port", ["gpio7", "output_0"])
def test_independent_signals_cannot_share_a_source_port(source_port):
    intent = _intent_with_programming_header()
    intent["signals"].extend(
        [
            {"name": "SWD_CLK", "from": f"esp32.{source_port}", "to": "swd.pin1"},
            {"name": "SWD_DIO", "from": f"esp32.{source_port}", "to": "swd.pin2"},
        ]
    )

    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(intent)

    assert any(
        row.code == "conflicting_port_binding" and row.requirement_id == "esp32"
        for row in excinfo.value.diagnostics
    )


def test_one_signal_can_fan_out_from_one_source_port():
    intent = _intent_with_programming_header()
    intent["signals"].append(
        {"name": "SHARED_CLOCK", "from": "esp32.output_0", "to": ["swd.pin1", "swd.pin2"]}
    )

    architecture = derive_architecture(intent)

    assert _requirement(architecture, "esp32").ports["output_0"] == "SHARED_CLOCK"
    assert _requirement(architecture, "swd").ports == {
        "pin1": "SHARED_CLOCK",
        "pin2": "SHARED_CLOCK",
    }


def test_standard_stacking_pinmap_is_derived_from_the_template():
    """The template owns the pin/net map; the role is the design statement.

    The canary (2026-09-17, `proto-shield`, `snowman-ornament`) refused three stacking
    connectors for a map the approved template already fixes, then reported every net in
    that map a second time. The map is derived; a *different* authored map is still refused.
    """
    from kicraft.form_factors import get_template

    template = get_template("arduino_uno_shield")
    intent = _hub75_intent()
    intent["standard_form_factor"] = template.key
    intent["sheets"].append(
        {
            "name": "UNO HEADERS",
            "stem": "UNO_HEADERS",
            "role": "connector",
            "function": "Arduino Uno shield stacking interface.",
        }
    )
    for connector in template.fixed_connectors:
        intent["requirements"].append(
            {
                "id": f"uno_{connector.role}",
                "sheet": "UNO HEADERS",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "standard_stacking_role": connector.role,
                "functional_blocks": ["UNO_HOST_INTERFACE"],
            }
        )

    architecture = derive_architecture(intent)
    owned = {
        requirement.standard_stacking_role: requirement
        for requirement in architecture.requirements
        if requirement.standard_stacking_role
    }
    assert owned["power"].ports["pin6"] == "GND"
    assert owned["power"].ports["pin1"] == "NC"

    wrong = _hub75_intent()
    wrong["standard_form_factor"] = template.key
    wrong["sheets"] = [*wrong["sheets"], *intent["sheets"][-1:]]
    wrong["requirements"] = [
        *wrong["requirements"],
        *[
            {**row, "ties": {"pin1": "GND"}}
            for row in intent["requirements"]
            if row.get("standard_stacking_role") == "power"
        ],
    ]
    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(wrong)
    assert "invalid_standard_stacking_pinmap" in {d.code for d in excinfo.value.diagnostics}


def test_architecture_top_level_obligations_are_written_from_the_committed_set():
    """The top-level list is the committed set; the draft states ownership only.

    The canary (2026-09-17, `r2r-dac`, `round-led-ring`, `rounded-c3-devboard`,
    `snowman-ornament`) refused six drafts per run for an obligation list the compiler can
    write. The draft's job is to name the committed id on the requirement that implements
    it; the row itself is never the draft's copy to get right.
    """
    obligation = {
        "kind": "physical",
        "original_obligation_id": "status-led",
        "component_class": "status-led",
    }
    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [obligation]},
        "functional_spec": {"obligations": [obligation]},
    }
    intent = _hub75_intent()
    next(row for row in intent["requirements"] if row["id"] == "led")["obligation_ids"] = [
        "status-led"
    ]

    payload, _expanded = _normalize_stage_response("architecture", intent, prompt_state)

    assert payload["obligations"] == [obligation]
    restored = next(row for row in payload["requirements"] if row["id"] == "led")
    assert restored["obligations"] == [obligation]
    # The parsed architecture the stage commits agrees with the payload it was built from.
    from kicraft.design.models import Architecture

    assert (
        Architecture.model_validate(payload)
        .obligations[0]
        .model_dump(mode="json", exclude_none=True)
        == obligation
    )


def test_committed_obligation_with_no_implementing_requirement_is_refused():
    """An obligation nobody owns cannot be derived: the refusal names the fix.

    The direction that *is* derivable (the draft only attaches rows) is written by the
    compiler; this is the one the draft has to get right.
    """
    from kicraft.server.stage_contracts import StageSchemaError

    obligation = {
        "kind": "physical",
        "original_obligation_id": "status-led",
        "component_class": "status-led",
    }
    prompt_state = {"intent": {"goal": "reference board", "obligations": [obligation]}}

    with pytest.raises(StageSchemaError) as rejected:
        _normalize_stage_response("architecture", _hub75_intent(), prompt_state)

    assert rejected.value.diagnostic["code"] == "source_obligation_not_retained"
    assert rejected.value.diagnostic["evidence"] == [obligation]


def test_unknown_slot_field_names_itself_and_the_fix():
    """An invented key must be repairable from the refusal alone.

    The provider schema is generated from the slot models, so an `extra_forbidden` error is a
    key the draft invented; the pydantic text names the key but not the repair.
    """
    from kicraft.server.stage_contracts import StageSchemaError

    intent = _hub75_intent()
    intent["questions_asked"] = ["Which LED colour?"]

    with pytest.raises(StageSchemaError) as rejected:
        _normalize_stage_response("architecture", intent, {"intent": {}, "functional_spec": {}})

    message = str(rejected.value)
    assert "questions_asked" in message
    assert "remove each unknown key" in message


def test_quantity_obligation_may_stand_alone_at_the_top_level():
    """A count over the whole design is not an implementation claim.

    The canary (2026-09-17, `rc-lowpass-bnc`, 2 BNC jacks + a trim pot) attached the physical rows
    to their parts and left `two-bnc-connectors-count` at the top level: two jacks are two
    requirements, so no single one implements the count. Refusing it cost the whole design.
    """
    quantity = {
        "kind": "quantity",
        "original_obligation_id": "two-bnc-connectors-count",
        "subject": "bnc connectors",
        "minimum": 2,
    }
    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [quantity]},
        "functional_spec": {"obligations": [quantity]},
    }

    payload, _expanded = _normalize_stage_response("architecture", _hub75_intent(), prompt_state)

    assert payload["obligations"] == [quantity]
    assert not any(row.get("obligations") for row in payload["requirements"])


@pytest.mark.parametrize("group_kind", ["shared", "distinct", None])
@pytest.mark.parametrize("instances,subject,same_sheet", [
    (4, "relay", False), (3, "relay", False), (4, "pin-header", False), (4, "relay", True),
])
def test_distributed_physical_instances_prove_only_their_shared_count(
    instances, subject, same_sheet, group_kind,
):
    from kicraft.server.stage_work_units import (
        BomComponentGroup, _requirement_obligation_defects,
    )

    physical = {"kind": "physical", "original_obligation_id": "relay",
                "component_class": "relay"}
    quantity = {"kind": "quantity", "original_obligation_id": "count",
                "subject": subject, "minimum": 4}
    intent = ArchitectureIntent.model_validate({
        "obligations": [physical, quantity],
        "sheets": [
            {"name": f"RELAY {i}", "stem": f"RELAY_{i}", "role": "driver",
             "function": "One relay channel",
             "replication_group": (
                 "RELAYS" if group_kind == "shared" else f"RELAY_{i}" if group_kind else None
             ),
             "replication_instance": i if group_kind else None}
            for i in range(1, instances + 1)
        ],
        "requirements": [
            {"id": f"relay{i}", "sheet": "RELAY 1" if same_sheet else f"RELAY {i}", "role": "driver",
             "family": "srd-05vdc-sl-c", "exact_part": "SRD-05VDC-SL-C",
             "obligation_ids": ["relay", "count"]}
            for i in range(1, instances + 1)
        ],
    })
    assert next(row.minimum for row in intent.obligations if row.kind == "quantity") == 4
    rows_by_id = {row.original_obligation_id: row for row in intent.obligations}
    for requirement in intent.requirements:
        group = BomComponentGroup(
            id="relay", sheet=requirement.sheet, reference_prefix="K", quantity=1,
            value="SRD-05VDC-SL-C", mpn="SRD-05VDC-SL-C",
            symbol="srd-05vdc-sl-c:SRD-05VDC-SL-C",
            footprint="srd-05vdc-sl-c:RELAY-TH_SRD-XXVDC-XL-C",
        )
        # The physical check reads resolved rows, exactly as the compiled requirement carries
        # them; the intent names ids, so resolve them here the way `derive_architecture` does.
        resolved = {
            **requirement.model_dump(),
            "obligations": [
                rows_by_id[name].model_dump(mode="json", exclude_none=True)
                for name in requirement.obligation_ids
            ],
        }
        if instances == 4 and subject == "relay":
            # Distinct owners demand distinct instances even on one sheet; the
            # original count remains at board level, never multiplied locally.
            assert "count" not in requirement.obligation_ids
            assert not _requirement_obligation_defects(
                [resolved], [group]
            )["physical-obligation-unfulfilled"]
            assert _requirement_obligation_defects(
                [resolved], []
            )["physical-obligation-unfulfilled"]
        else:
            # Too few instances or an unrelated class cannot discharge this count: the
            # requirement still owns the shared quantity row.
            assert "count" in requirement.obligation_ids

def test_one_obligation_may_be_implemented_by_several_requirements():
    """Three binding posts are three requirements, each claiming the one binding-post obligation.

    The canary (2026-09-17, `speaker-crossover`) attached the same row to all three connectors and
    was refused as a duplicate owner. The rows are identical, so ownership is unambiguous; the BOM
    unit counts the groups per requirement.
    """
    obligation = {
        "kind": "physical",
        "original_obligation_id": "binding_post_terminal",
        "component_class": "binding-post-terminal",
    }
    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [obligation]},
        "functional_spec": {"obligations": [obligation]},
    }
    intent = _hub75_intent()
    intent["obligations"] = [obligation]
    intent["sheets"].append(
        {
            "name": "OUT",
            "stem": "OUT",
            "role": "connector",
            "function": "Speaker output terminals.",
        }
    )
    for index in (1, 2, 3):
        intent["requirements"].append(
            {
                "id": f"post_{index}",
                "sheet": "OUT",
                "role": "connector",
                "family": "binding-post",
                "obligation_ids": ["binding_post_terminal"],
                "declared_ports": [
                    {
                        "key": "signal",
                        "pin": str(index),
                        "direction": "bidirectional",
                        "function": "speaker output contact",
                    }
                ],
                "functional_blocks": ["ESP32_S3_CONTROLLER"],
            }
        )

    payload, _expanded = _normalize_stage_response("architecture", intent, prompt_state)

    owning = [row["id"] for row in payload["requirements"] if row.get("obligations")]
    assert owning == ["post_1", "post_2", "post_3"]
    assert payload["obligations"] == [obligation]


# A board fabrication feature and an absent class: the two obligations that are not parts. The
# raw rows spell the feature/class the way a brief does, so the canonicalising validator is
# exercised too.
_FABRICATION_OBLIGATION = {
    "kind": "fabrication",
    "original_obligation_id": "copper_heatsink_area",
    "feature": "Copper_Area",
    "minimum": 300,
    "unit": "mm2",
}
_FABRICATION_CANONICAL = {**_FABRICATION_OBLIGATION, "feature": "copper-area"}
_NEGATIVE_OBLIGATION = {
    "kind": "negative",
    "original_obligation_id": "no_microcontroller",
    "absent_class": "Microcontroller",
}
_NEGATIVE_CANONICAL = {**_NEGATIVE_OBLIGATION, "absent_class": "microcontroller"}
# The live row from KC-CTBW6M (project 44/917) and KC-9FPA59 (project 1/919): a four-layer
# stack-up the intent stage reads out of the brief, which no requirement can implement.
_STACKUP_OBLIGATION = {
    "kind": "quantitative",
    "original_obligation_id": "pcb-layer-count",
    "quantity": "PCB copper layers",
    "relation": "equal",
    "value": 4.0,
    "unit": "layers",
}


@pytest.mark.parametrize(
    "obligation, canonical",
    [
        pytest.param(_FABRICATION_OBLIGATION, _FABRICATION_CANONICAL, id="fabrication"),
        pytest.param(_NEGATIVE_OBLIGATION, _NEGATIVE_CANONICAL, id="negative"),
        pytest.param(_STACKUP_OBLIGATION, _STACKUP_OBLIGATION, id="stackup"),
    ],
)
def test_board_fact_obligation_commits_with_no_owning_requirement(obligation, canonical):
    """A printed board feature, an absent class, and a build stack-up are board-level facts.

    The canary (2026-09-17, `led-cc-driver`, `star-ornament`, `buck-3a`, `thermocouple-amp`)
    turned "printed copper area as a heatsink" and "no microcontroller" into `physical`
    obligations with a component class no BOM line can ever be, so
    `physical-obligation-unfulfilled` refused those designs forever. The stack-up row above is the
    live KC-CTBW6M / KC-9FPA59 refusal: a four-layer board names no requirement, so requiring one
    refuses the design.
    """
    from kicraft.design.models import Architecture

    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [obligation]},
        "functional_spec": {"obligations": [obligation]},
    }

    payload, _expanded = _normalize_stage_response("architecture", _hub75_intent(), prompt_state)

    assert payload["obligations"] == [canonical]
    # No requirement implements it, and the architecture stage commits it that way.
    assert not any(row.get("obligations") for row in payload["requirements"])
    assert (
        Architecture.model_validate(payload)
        .obligations[0]
        .model_dump(mode="json", exclude_none=True)
        == canonical
    )


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            {
                "kind": "quantitative",
                "original_obligation_id": "input_voltage",
                "quantity": "input voltage",
                "relation": "equal",
                "value": 5.0,
                "unit": "V",
            },
            id="input-voltage",
        ),
        pytest.param(
            {
                "kind": "quantitative",
                "original_obligation_id": "display_layers",
                "quantity": "display layers",
                "relation": "equal",
                "value": 4.0,
                "unit": "layers",
            },
            id="part-layer-count",
        ),
    ],
)
def test_a_part_limit_quantitative_row_still_needs_an_owner(row):
    """The stack-up exemption is a board/PCB subject, not any row spelled in `layers`.

    A supply voltage is electrical and a display's layer count belongs to the display: neither is
    a property of the printed board, so the retention gate must still refuse both ownerless. This
    is the negative control that proves the new shape does not widen the exemption.
    """
    from kicraft.server.stage_contracts import StageSchemaError, validate_obligation_retention

    with pytest.raises(StageSchemaError) as refused:
        validate_obligation_retention(
            "architecture",
            {},
            {
                "intent": {"obligations": [row]},
                "functional_spec": {"obligations": [row]},
            },
        )

    assert refused.value.diagnostic["code"] == "source_obligation_not_retained"
    assert refused.value.diagnostic["evidence"] == [row]


def test_a_board_stackup_row_is_board_level_and_an_outline_row_still_is():
    """The predicate admits both board shapes and refuses a part limit spelled in the same unit."""
    from kicraft.design.models import is_board_level_quantitative_obligation

    def quantitative(quantity: str, unit: str) -> dict:
        return {
            "kind": "quantitative",
            "original_obligation_id": "row",
            "quantity": quantity,
            "relation": "equal",
            "value": 4.0,
            "unit": unit,
        }

    assert is_board_level_quantitative_obligation(quantitative("PCB copper layers", "layers"))
    assert is_board_level_quantitative_obligation(quantitative("four layer PCB stack-up", "layers"))
    # The original outline shape is unchanged.
    assert is_board_level_quantitative_obligation(quantitative("PCB copper thickness", "mm"))
    assert not is_board_level_quantitative_obligation(quantitative("header pitch", "inch"))
    # Live cohort 2026-09-26, seed 54: the brief's "under 100 x 100 mm" reached the intent as
    # "board maximum dimension" in mm, and this predicate refused it as an ownerless part limit.
    assert is_board_level_quantitative_obligation(quantitative("board maximum dimension", "mm"))
    assert is_board_level_quantitative_obligation(quantitative("board size", "mm"))
    # Live cohort 2026-09-30: the same brief reached the intent as the plural "board dimensions"
    # in mm and was refused; the board/PCB subject guard keeps the plural safe to admit.
    assert is_board_level_quantitative_obligation(quantitative("board dimensions", "mm"))
    assert is_board_level_quantitative_obligation(quantitative("board outline", "mm"))
    # The board/PCB subject guard still holds: a part's own dimension is not board-level.
    assert not is_board_level_quantitative_obligation(quantitative("component dimension", "mm"))


def test_board_fact_obligations_survive_intent_to_architecture_verbatim():
    """Retention is keyed by `(kind, original_obligation_id)`, so the new kinds flow through.

    Measured with the real helpers rather than assumed: the intent row is canonicalised once,
    `restore_source_obligations` writes the top-level list from the committed set, a spec draft
    that carries no row (or a shortened copy) commits the committed set anyway, and two committed
    stages that disagree about one row are still refused.
    """
    from kicraft.server.stage_contracts import (
        StageSchemaError,
        restore_source_obligations,
        validate_obligation_retention,
    )

    rows = [_FABRICATION_CANONICAL, _NEGATIVE_CANONICAL]
    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [*rows]},
        "functional_spec": {"obligations": [*rows]},
    }

    restored = restore_source_obligations({}, {"intent": prompt_state["intent"]})
    assert restored["obligations"] == rows

    spec = {
        "blocks": [{"name": "DRIVER", "category": "drive", "purpose": "Drive the LED string."}],
        "obligations": [*rows],
    }
    committed, _expanded = _normalize_stage_response(
        "functional_spec", spec, {"intent": prompt_state["intent"]}
    )
    assert committed["obligations"] == rows

    # The rows are the compiler's to write: a draft that copies only its own shortened list
    # (or none at all) commits the committed set rather than a paraphrase of it.
    repaired, _expanded = _normalize_stage_response(
        "functional_spec",
        {**spec, "obligations": rows[:1]},
        {"intent": prompt_state["intent"]},
    )
    assert repaired["obligations"] == rows

    # The refusal that remains is a real disagreement between committed stages, not a draft
    # that dropped or paraphrased a row. The architecture stage reads both committed slots, so
    # that is where two stages disagreeing about one row is caught.
    conflicting = {
        "intent": {"goal": "reference board", "obligations": [*rows]},
        "functional_spec": {
            "obligations": [
                {**_FABRICATION_CANONICAL, "minimum": 400},
                _NEGATIVE_CANONICAL,
            ]
        },
    }
    with pytest.raises(StageSchemaError) as conflicted:
        _normalize_stage_response("architecture", _hub75_intent(), conflicting)
    assert conflicted.value.diagnostic["code"] == "conflicting_source_obligation"
    # Neither row needs a requirement, in the retention check or in the committed architecture.
    validate_obligation_retention("architecture", {}, prompt_state)

    payload, _expanded = _normalize_stage_response("architecture", _hub75_intent(), prompt_state)

    assert payload["obligations"] == rows
    assert not any(row.get("obligations") for row in payload["requirements"])


def test_fabrication_obligation_limit_needs_a_minimum():
    """A unit with no minimum states no limit: the model refuses the meaningless row."""
    from kicraft.design.models import FabricationObligation

    with pytest.raises(ValueError):
        FabricationObligation(
            kind="fabrication",
            original_obligation_id="copper_heatsink_area",
            feature="copper-area",
            unit="mm2",
        )


def test_ownership_exemption_is_per_row_and_does_not_shield_a_physical_row():
    """A `fabrication` row beside an unowned `physical` row does not excuse the physical one."""
    from kicraft.server.stage_contracts import StageSchemaError

    physical = {
        "kind": "physical",
        "original_obligation_id": "status_led",
        "component_class": "status-led",
    }
    prompt_state = {
        "intent": {
            "goal": "reference board",
            "obligations": [physical, _FABRICATION_CANONICAL],
        },
        "functional_spec": {"obligations": [physical, _FABRICATION_CANONICAL]},
    }
    intent = _hub75_intent()
    next(row for row in intent["requirements"] if row["id"] == "led")["obligation_ids"] = [
        "status_led"
    ]

    payload, _expanded = _normalize_stage_response("architecture", intent, prompt_state)

    assert payload["obligations"] == [physical, _FABRICATION_CANONICAL]
    assert [row["id"] for row in payload["requirements"] if row.get("obligations")] == ["led"]

    for row in intent["requirements"]:
        row.pop("obligation_ids", None)
    with pytest.raises(StageSchemaError) as refused:
        _normalize_stage_response("architecture", intent, prompt_state)
    assert refused.value.diagnostic["evidence"] == [physical]


def test_board_outline_measurement_may_stand_alone_but_electrical_limit_may_not():
    """Only a geometric board fact is ownerless; V/A/Hz limits remain implementation claims."""
    from kicraft.server.stage_contracts import StageSchemaError

    board_diameter = {
        "kind": "quantitative",
        "original_obligation_id": "board_diameter",
        "quantity": "board diameter",
        "relation": "maximum",
        "value": 60,
        "unit": "mm",
    }
    prompt_state = {
        "intent": {"goal": "reference board", "obligations": [board_diameter]},
        "functional_spec": {"obligations": [board_diameter]},
    }
    payload, _expanded = _normalize_stage_response("architecture", _hub75_intent(), prompt_state)
    assert payload["obligations"] == [board_diameter]
    assert not any(row.get("obligations") for row in payload["requirements"])

    output_voltage = {
        "kind": "quantitative",
        "original_obligation_id": "output_voltage",
        "quantity": "output voltage",
        "relation": "equal",
        "value": 3.3,
        "unit": "V",
    }
    with pytest.raises(StageSchemaError) as rejected:
        _normalize_stage_response(
            "architecture",
            _hub75_intent(),
            {
                "intent": {"goal": "reference board", "obligations": [output_voltage]},
                "functional_spec": {"obligations": [output_voltage]},
            },
        )
    assert rejected.value.diagnostic["evidence"] == [output_voltage]

    implementing_intent = _hub75_intent()
    implementing_intent["obligations"] = [output_voltage]
    next(row for row in implementing_intent["requirements"] if row["id"] == "buck")[
        "obligation_ids"
    ] = ["output_voltage"]
    retained, _expanded = _normalize_stage_response(
        "architecture",
        implementing_intent,
        {
            "intent": {"goal": "reference board", "obligations": [output_voltage]},
            "functional_spec": {"obligations": [output_voltage]},
        },
    )
    assert next(row for row in retained["requirements"] if row["id"] == "buck")["obligations"] == [
        output_voltage
    ]


def test_board_outline_is_normalized_from_semantic_evidence_not_shape_word():
    """A board outline becomes fabrication; a realizable mounting hole remains physical."""
    from kicraft.design.stage_semantics import complete_intent_classification
    from kicraft.server.stage_contracts import normalize_non_part_obligations

    outline = {
        "kind": "physical",
        "original_obligation_id": "snowman_outline",
        "component_class": "snowman-shaped-board",
    }
    mounting_hole = {
        "kind": "physical",
        "original_obligation_id": "mounting_hole",
        "component_class": "mounting-hole",
    }
    normalized = complete_intent_classification(
        "A snowman-shaped board.", {"obligations": [outline, mounting_hole]}
    )
    assert normalized["obligations"] == [
        {
            "kind": "fabrication",
            "original_obligation_id": "snowman_outline",
            "feature": "snowman-shaped-board",
        },
        mounting_hole,
    ]
    # The compiler also repairs legacy source rows before source comparison.
    assert (
        normalize_non_part_obligations({"obligations": [outline, mounting_hole]})[
            "obligations"
        ]
        == normalized["obligations"]
    )


def test_only_unique_reviewed_physical_owner_is_attached():
    """Reviewed evidence can repair omitted ownership, but never chooses between candidates."""
    from kicraft.server.stage_contracts import (
        attach_uniquely_provable_physical_obligations,
        physical_obligation_candidate_requirement_ids,
    )

    obligation = {
        "kind": "physical",
        "original_obligation_id": "warm_white_led",
        "component_class": "warm-white-led",
    }
    source = {
        "intent": {"obligations": [obligation]},
        "functional_spec": {"obligations": [obligation]},
    }
    exact_led = "E6C0805WWAY1UDA(1.1T M)"
    unique = attach_uniquely_provable_physical_obligations(
        {"requirements": [{"id": "indicator", "exact_part": exact_led}]},
        source,
    )
    assert unique["requirements"][0]["obligation_ids"] == ["warm_white_led"]

    ambiguous = {
        "requirements": [
            {"id": "indicator_a", "exact_part": exact_led},
            {"id": "indicator_b", "exact_part": exact_led},
        ]
    }
    assert physical_obligation_candidate_requirement_ids(ambiguous, obligation) == [
        "indicator_a",
        "indicator_b",
    ]
    assert attach_uniquely_provable_physical_obligations(ambiguous, source) == ambiguous

    from kicraft.server.stage_contracts import StageSchemaError, validate_obligation_retention

    with pytest.raises(StageSchemaError) as rejected:
        validate_obligation_retention("architecture", ambiguous, source)
    assert rejected.value.diagnostic["candidate_requirement_ids"] == {
        "warm_white_led": ["indicator_a", "indicator_b"]
    }


def test_unique_connector_owner_replaces_duplicate_mcu_claim_without_mutating_input():
    from copy import deepcopy
    from kicraft.server.stage_contracts import (
        attach_uniquely_provable_physical_obligations,
        physical_obligation_candidate_requirement_ids,
    )

    obligation = {
        "kind": "physical", "original_obligation_id": "i2c_header",
        "component_class": "pin-header",
    }
    payload = {"requirements": [
        {
            "id": "rp2040", "sheet": "CONTROL", "role": "mcu_core",
            "family": "rp2040", "exact_part": "RP2040",
            "obligation_ids": ["i2c_header"],
        },
        {
            "id": "i2c_header", "sheet": "INTERFACE", "role": "connector",
            "family": "pin-header",
            "ports": {"pin1": "3V3", "pin2": "GND", "pin3": "SDA", "pin4": "SCL"},
            "obligation_ids": ["i2c_header"],
        },
    ]}
    source = {"intent": {"obligations": [obligation]}}
    original = deepcopy(payload)
    assert physical_obligation_candidate_requirement_ids(payload, obligation) == ["i2c_header"]
    normalized = attach_uniquely_provable_physical_obligations(payload, source)
    assert normalized["requirements"][0]["obligation_ids"] == []
    assert normalized["requirements"][1]["obligation_ids"] == ["i2c_header"]
    assert payload == original
    assert attach_uniquely_provable_physical_obligations(normalized, source) == normalized


@pytest.mark.parametrize(
    ("family", "terminals_claimed", "driver_claim_retained"),
    [
        ("fused-power-distribution", True, False),
        ("unreviewed-distribution-device", True, True),
        ("fused-power-distribution", False, True),
    ],
)
def test_multiple_terminal_owners_do_not_require_a_phantom_driver_connector(
    family, terminals_claimed, driver_claim_retained
):
    from copy import deepcopy
    from kicraft.server.stage_contracts import attach_uniquely_provable_physical_obligations

    physical = {
        "kind": "physical", "original_obligation_id": "output-terminals",
        "component_class": "screw-terminal",
    }
    quantity = {
        "kind": "quantity", "original_obligation_id": "output-count",
        "subject": "screw-terminal", "minimum": 2,
    }
    payload = {
        "obligations": [physical, quantity],
        "requirements": [
            {
                "id": "distribution", "sheet": "DISTRIBUTION", "role": "power_input",
                "family": family,
                "parameters": {"channels": 2, "input_voltage_v": 5.0, "source_current_a": 0.5},
                "ports": {"input": "VBUS", "gnd": "GND", "output1": "OUT1", "output2": "OUT2"},
                "obligations": [physical],
            },
            *(
                {
                    "id": f"terminal_{index}", "sheet": f"OUTPUT {index}", "role": "connector",
                    "family": "screw-terminal", "exact_part": "WJ126V-5.0-02P-14-00A",
                    "ports": {"positive": f"OUT{index}", "negative": "GND"},
                    "obligations": [physical] if terminals_claimed else [],
                }
                for index in (1, 2)
            ),
        ],
    }
    original = deepcopy(payload)
    source = {"intent": {"obligations": [physical, quantity]}}
    normalized = attach_uniquely_provable_physical_obligations(
        payload, source, intent_shaped=False
    )
    assert normalized["requirements"][0]["obligations"] == (
        [physical] if driver_claim_retained else []
    )
    assert all(
        row["obligations"] == ([physical] if terminals_claimed else [])
        for row in normalized["requirements"][1:]
    )
    assert normalized["obligations"] == [physical, quantity]
    assert payload == original


@pytest.mark.parametrize("exact_part", [None, "STM32F103C8T6"])
def test_incidental_programming_header_is_not_an_automatic_external_header_owner(exact_part):
    from kicraft.server.stage_contracts import (
        attach_uniquely_provable_physical_obligations,
        physical_obligation_candidate_requirement_ids,
    )

    obligation = {
        "kind": "physical", "original_obligation_id": "external_i2c_header",
        "component_class": "pin-header",
    }
    payload = {"requirements": [{
        "id": "controller", "sheet": "CONTROL", "role": "mcu_core",
        "family": "stm32f103c8", "exact_part": exact_part,
    }]}
    assert physical_obligation_candidate_requirement_ids(payload, obligation) == []
    assert attach_uniquely_provable_physical_obligations(
        payload, {"intent": {"obligations": [obligation]}},
    ) == payload


def test_unique_physical_owner_is_attached_before_architecture_commit():
    """The architecture normalizer uses the same evidence-backed attachment path."""
    obligation = {
        "kind": "physical",
        "original_obligation_id": "microcontroller",
        "component_class": "microcontroller",
    }
    payload, _expanded = _normalize_stage_response(
        "architecture",
        _hub75_intent(),
        {
            "intent": {"obligations": [obligation]},
            "functional_spec": {"obligations": [obligation]},
        },
    )
    assert next(row for row in payload["requirements"] if row["id"] == "esp32")["obligations"] == [
        obligation
    ]


_PROTOTYPING_AREA_OBLIGATION = {
    "kind": "fabrication",
    "original_obligation_id": "prototyping_area",
    "feature": "prototyping-area",
}


def _prototyping_area_intent() -> dict:
    """A brief whose only stated board feature is the pad field: no part, no net, no signal."""
    return {
        "mcu_present": False,
        "sheets": [],
        "requirements": [],
        "signals": [],
        "obligations": [dict(_PROTOTYPING_AREA_OBLIGATION)],
    }


def _prototyping_area_spec(name: str = "PROTOTYPING AREA") -> dict:
    return {
        "blocks": [
            {
                "name": name,
                "category": "interface",
                "purpose": "Bare pad field the user solders through-hole parts into.",
                "count": 1,
            }
        ],
        "connections": [],
    }


def test_fabrication_obligation_derives_the_prototyping_area_sheet_and_requirement():
    """A `fabrication` obligation is the whole statement; the derivation writes the rest.

    The measured failure: the brief asks for a prototyping area, the model records it as an
    adjective, and every later stage has nothing to build -- a sheet with no requirement dies at
    BOM (empty sheet) and a part the model invents from prose dies at the architecture gates.
    Here the field is the only thing the board has: the spec declares no block for it (it must
    not -- a block is a user-visible function), so the derived requirement owns none.
    """
    from kicraft.design.models import Architecture, FunctionalSpec
    from kicraft.design.synthesis.validation import (
        check_every_block_has_sheet,
        check_fs_connections_mapped,
    )

    spec = {"blocks": [], "connections": []}
    architecture = derive_architecture(_prototyping_area_intent(), spec)

    sheet = next(row for row in architecture.sheets if row.stem == "PROTOTYPING_AREA")
    assert sheet.name == "PROTOTYPING AREA"
    assert "solders" in sheet.function

    requirement = _requirement(architecture, "prototyping_area")
    assert requirement.sheet == "PROTOTYPING AREA"
    assert requirement.role == "user_io"
    assert requirement.family == "prototyping-area"
    assert requirement.parameters == {"rows": 5, "cols": 5, "pitch_mm": 2.54}
    assert requirement.ports == {}
    assert requirement.functional_blocks == []
    # The row is a board-level fact: `fabrication` is ownership-exempt and owns no requirement.
    assert requirement.obligations == []
    assert [row.model_dump(exclude_none=True) for row in architecture.obligations] == [
        _PROTOTYPING_AREA_OBLIGATION
    ]
    assert any(
        row.startswith("prototyping_area:") and row.endswith("(derived)")
        for row in architecture.assumptions
    )

    # The gates the architecture stage commits on (`cli_app.py` R4) pass with no block owning the
    # field: the board's own `fabrication` row is the exemption from block membership, and the
    # field binds no net to cross a sheet with. The real normalization keeps the requirement.
    functional_spec = FunctionalSpec.model_validate(spec)
    assert check_every_block_has_sheet(functional_spec, architecture).ok
    assert check_fs_connections_mapped(functional_spec, architecture).ok
    payload, _expanded = _normalize_stage_response(
        "architecture",
        architecture.model_dump(exclude_none=True),
        {"intent": _prototyping_area_intent(), "functional_spec": spec},
    )
    committed = Architecture.model_validate(payload)
    assert [row.id for row in committed.requirements] == ["prototyping_area"]
    # No recipe is invented for a board feature, and the requirement itself resolves to the
    # deterministic pad-field lowerer: its sheet is BOM work with a known build rather than an
    # empty sheet the model would have to invent parts for.
    assert committed.unresolved_requirement_ids == ["prototyping_area"]
    assert committed.recipe_selections == []
    from kicraft.design.lowering import lower_requirement

    assert lower_requirement(_requirement(committed, "prototyping_area")) is not None


def test_prototyping_area_requirement_claims_the_committed_block_that_asked_for_it():
    """No block is expected by default; one is claimed only if a spec declares it anyway.

    The functional spec must not declare a block for the pad field (it is a board feature, not a
    user-visible function), so the derived requirement owns no block in the normal case. The
    matching is kept for the spec that declares one anyway: the requirement must then claim that
    block's exact name, or the block-coverage gate reports it unowned.
    """
    from kicraft.design.models import FunctionalSpec

    matched = derive_architecture(_prototyping_area_intent(), _prototyping_area_spec("PROTO BOARD"))
    assert _requirement(matched, "prototyping_area").functional_blocks == ["PROTO BOARD"]

    # The committed slot reaches the derivation as a mapping or as its own model.
    committed = FunctionalSpec.model_validate(_prototyping_area_spec("PAD_FIELD"))
    assert _requirement(
        derive_architecture(_prototyping_area_intent(), committed), "prototyping_area"
    ).functional_blocks == ["PAD_FIELD"]

    for spec in (None, _prototyping_area_spec("POWER INPUT"), {"blocks": []}):
        architecture = derive_architecture(_prototyping_area_intent(), spec)
        assert _requirement(architecture, "prototyping_area").functional_blocks == []


def test_derived_pad_field_clears_the_commit_gates_with_no_spec_block():
    """The default shape: no block for the field, and R4 still commits the board.

    A `fabrication` row is a property of the board, so the derived requirement implements no
    functional block and claims none; `check_every_block_has_sheet` exempts exactly that case
    (keyed by the row's obligation id) while every other requirement still declares its block.
    """
    from kicraft.design.models import FunctionalSpec
    from kicraft.design.synthesis.validation import (
        check_every_block_has_sheet,
        check_fs_connections_mapped,
    )

    intent = _hub75_intent()
    intent["obligations"] = [dict(_PROTOTYPING_AREA_OBLIGATION)]
    spec = {
        "blocks": [
            {"name": name, "category": "interface", "purpose": "Stated function.", "count": 1}
            for name in (
                "ESP32_S3_CONTROLLER",
                "POWER_DISTRIBUTION",
                "HUB75_DISPLAY_INTERFACE",
                "ADDRESSABLE_LED_OUTPUT",
                "USB_C_PD_INPUT",
            )
        ],
        "connections": [],
    }

    architecture = derive_architecture(intent, spec)

    assert _requirement(architecture, "prototyping_area").functional_blocks == []
    functional_spec = FunctionalSpec.model_validate(spec)
    assert check_every_block_has_sheet(functional_spec, architecture).ok
    assert check_fs_connections_mapped(functional_spec, architecture).ok


def test_a_requirement_owned_fabrication_row_still_derives_the_pad_field():
    """`fabrication` may ride a requirement (it is ownership-exempt); the fact still counts."""
    intent = _hub75_intent()
    intent["obligations"] = [dict(_PROTOTYPING_AREA_OBLIGATION)]
    next(row for row in intent["requirements"] if row["id"] == "led")["obligation_ids"] = [
        "prototyping_area"
    ]

    architecture = derive_architecture(intent, _prototyping_area_spec())

    assert _requirement(architecture, "prototyping_area").sheet == "PROTOTYPING AREA"


def test_second_derivation_pass_does_not_duplicate_the_prototyping_area():
    """The derivation is a pure function of the obligation, and a declared field is left alone."""
    spec = _prototyping_area_spec()
    first = derive_architecture(_prototyping_area_intent(), spec)
    second = derive_architecture(_prototyping_area_intent(), spec)
    assert first.model_dump() == second.model_dump()
    assert [row.stem for row in first.sheets] == ["PROTOTYPING_AREA"]

    # A model that stated the feature itself -- its own sheet prose, its own family, its own
    # ports -- keeps every one of those. The guard reads the id and the family, so no second
    # requirement and no second sheet appear at all.
    declared = {
        "sheets": [
            {
                "name": "PROTO AREA",
                "stem": "PROTOTYPING_AREA",
                "role": "user_io",
                "function": "Pad field the user solders into (model text).",
            }
        ],
        "requirements": [
            {
                "id": "prototyping_area",
                "sheet": "PROTO AREA",
                "role": "user_io",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "male"},
                "functional_blocks": ["PROTOTYPING AREA"],
                "ties": {"pin1": "GND"},
            }
        ],
        "signals": [],
        "obligations": [dict(_PROTOTYPING_AREA_OBLIGATION)],
    }
    architecture = derive_architecture(declared, spec)

    assert [row.stem for row in architecture.sheets] == ["PROTOTYPING_AREA"]
    assert architecture.sheets[0].function == "Pad field the user solders into (model text)."
    requirement = _requirement(architecture, "prototyping_area")
    assert requirement.sheet == "PROTO AREA"
    assert requirement.family == "pin-header"
    assert requirement.parameters == {"rows": 1, "gender": "male"}
    assert requirement.ports == {"pin1": "GND"}
    assert not any("derived from the committed" in row for row in architecture.assumptions)


def test_declared_prototyping_area_sheet_is_reused_not_duplicated():
    """A model-declared sheet keeps its prose; only the missing requirement is derived onto it."""
    intent = _prototyping_area_intent()
    intent["sheets"] = [
        {
            "name": "PROTO AREA",
            "stem": "PROTOTYPING_AREA",
            "role": "user_io",
            "function": "Pad field the user solders into (model text).",
        }
    ]

    architecture = derive_architecture(intent, _prototyping_area_spec())

    assert [row.stem for row in architecture.sheets] == ["PROTOTYPING_AREA"]
    assert architecture.sheets[0].function == "Pad field the user solders into (model text)."
    assert _requirement(architecture, "prototyping_area").sheet == "PROTO AREA"


def test_intent_without_the_fabrication_obligation_derives_no_prototyping_area():
    """A design that never named the feature is untouched, even when a spec block names it."""
    with_block = derive_architecture(_hub75_intent(), _prototyping_area_spec())

    assert with_block.model_dump() == derive_architecture(_hub75_intent()).model_dump()
    assert not any(row.stem == "PROTOTYPING_AREA" for row in with_block.sheets)
    assert not any(row.id == "prototyping_area" for row in with_block.requirements)


def test_unreviewed_exact_part_for_a_covered_class_is_recorded_with_its_options():
    """§4.3 A RECORD class: the part is shipped as chosen, with the reviewed options listed.

    The proto-shield runs answered the demanded `voltage-regulator` class with the familiar but
    unreviewed `AMS1117-3.3`. The board is buildable and very likely correct, so the choice is
    recorded on the artifact — with the reviewed identities that would have proven it — instead
    of killing the run (design-yield-recovery plan §4.3 A; measured as a null while it stayed a
    refusal, because every run it rescued died one stage later).
    """
    intent = _hub75_intent()
    buck = next(row for row in intent["requirements"] if row["id"] == "buck")
    buck["exact_part"] = "AMS1117-3.3"
    intent["obligations"] = [
        {
            "kind": "physical",
            "original_obligation_id": "regulator",
            "component_class": "voltage-regulator",
        }
    ]
    buck["obligation_ids"] = ["regulator"]
    architecture = derive_architecture(intent)
    recorded = [a for a in architecture.advisories if a.code == "unreviewed_exact_part"]
    assert len(recorded) == 1
    # The reviewed options travel with the note, so a reviewer can act on it in one step.
    assert "me6211c33m5g-n" in recorded[0].evidence
    assert "ap2112k-3.3trg1" in recorded[0].evidence
    assert next(r for r in architecture.requirements if r.id == "buck").exact_part == "AMS1117-3.3"

    # The reviewed identity for the same class passes untouched, with nothing to record.
    buck["exact_part"] = "ME6211C33M5G-N"
    architecture = derive_architecture(intent)
    assert (
        next(r for r in architecture.requirements if r.id == "buck").exact_part == "ME6211C33M5G-N"
    )
    assert [a.code for a in architecture.advisories] == []


def test_model_declared_pad_field_is_normalized_to_the_reviewed_default():
    """The pad field's size and its netless nature are the reviewed contract.

    A real run declared 10x15 (150 plated pads) and its board was the one the layout engine
    could not route, while the acceptance check asks for a usable field of >=25 positions.
    The model keeps its sheet, id and role; the size and the empty port set are derived.
    """
    intent = _hub75_intent()
    intent["obligations"] = [
        {
            "kind": "fabrication",
            "original_obligation_id": "prototyping_area",
            "feature": "prototyping-area",
        }
    ]
    intent["sheets"].append(
        {"name": "PROTO FIELD", "stem": "PROTO_FIELD", "role": "interface", "function": "Pads."}
    )
    intent["requirements"].append(
        {
            "id": "prototyping_area",
            "sheet": "PROTO FIELD",
            "role": "connector",
            "family": "prototyping-area",
            "parameters": {"rows": 10, "cols": 15, "pitch_mm": 2.54},
            "functional_blocks": ["POWER_DISTRIBUTION"],
        }
    )
    architecture = derive_architecture(intent)
    field = next(r for r in architecture.requirements if r.id == "prototyping_area")
    assert field.parameters == {"rows": 5, "cols": 5, "pitch_mm": 2.54}
    assert field.ports == {}
    assert field.sheet == "PROTO FIELD"  # the model's own sheet is kept


def test_stacking_owners_share_one_interface_block():
    """An extra block on one connector is dropped only when something else still owns it.

    The wiring stage may permute which owner carries which template geometry, so connectors
    that agree on one interface block are normalised to it -- but a block NO requirement
    would still implement must not be dropped, because the architecture commit refuses a
    functional block with no implementation requirement
    ("functional block 'POWER_INPUT' has no implementation requirement on a sheet").
    """
    from kicraft.form_factors import get_template

    template = get_template("arduino_uno_shield")
    intent = _hub75_intent()
    intent["standard_form_factor"] = template.key
    intent["sheets"].append(
        {
            "name": "UNO HEADERS",
            "stem": "UNO_HEADERS",
            "role": "connector",
            "function": "Arduino Uno shield stacking interface.",
        }
    )
    for connector in template.fixed_connectors:
        blocks = ["UNO_HOST_INTERFACE"]
        if connector.role == "power":
            blocks.append("POWER_DISTRIBUTION")  # the deviation
        intent["requirements"].append(
            {
                "id": f"uno_{connector.role}",
                "sheet": "UNO HEADERS",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "standard_stacking_role": connector.role,
                "functional_blocks": blocks,
            }
        )

    # `POWER_DISTRIBUTION` is also owned by the buck requirement in this fixture, so the
    # connectors normalise to the interface block they all implement.
    architecture = derive_architecture(intent)
    owned = {
        requirement.standard_stacking_role: requirement
        for requirement in architecture.requirements
        if requirement.standard_stacking_role
    }
    assert set(owned) == {c.role for c in template.fixed_connectors}
    assert {tuple(sorted(r.functional_blocks)) for r in owned.values()} == {("UNO_HOST_INTERFACE",)}

    # A block NO other requirement implements must survive, or it would be left with no
    # implementation requirement at all -- which the architecture commit refuses.
    alone = _hub75_intent()
    alone["standard_form_factor"] = template.key
    alone["sheets"].append(
        {
            "name": "UNO HEADERS",
            "stem": "UNO_HEADERS",
            "role": "connector",
            "function": "Arduino Uno shield stacking interface.",
        }
    )
    for connector in template.fixed_connectors:
        blocks = ["UNO_HOST_INTERFACE"]
        if connector.role == "power":
            blocks.append("HOST_POWER_ENTRY")
        alone["requirements"].append(
            {
                "id": f"uno_{connector.role}",
                "sheet": "UNO HEADERS",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "standard_stacking_role": connector.role,
                "functional_blocks": blocks,
            }
        )
    kept = derive_architecture(alone)
    owned = {
        requirement.standard_stacking_role: requirement
        for requirement in kept.requirements
        if requirement.standard_stacking_role
    }
    assert tuple(sorted(owned["power"].functional_blocks)) == (
        "HOST_POWER_ENTRY",
        "UNO_HOST_INTERFACE",
    )


def _one_part_intent(requirement: dict, signals: list[dict] | None = None) -> dict:
    """The smallest intent that can carry one lowerer-family part of its own."""
    return {
        "topologies": {"POWER": "5 V input header"},
        "comms_protocols": [],
        "mcu_present": False,
        "power": {"rails": {"+5V": {"voltage": 5.0, "from": "input.pin1"}}},
        "sheets": [
            {
                "name": "INPUT",
                "stem": "INPUT",
                "role": "connector",
                "function": "5 V input header.",
            },
            {
                "name": "PART",
                "stem": "PART",
                "role": "analog_block",
                "function": "The part under test.",
            },
        ],
        "requirements": [
            {
                "id": "input",
                "sheet": "INPUT",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "male"},
                "ties": {"pin1": "+5V", "pin2": "GND"},
                "functional_blocks": ["POWER_IN"],
            },
            {"sheet": "PART", "functional_blocks": ["THE_PART"], **requirement},
        ],
        "signals": signals or [],
        "assumptions": [],
    }


@pytest.mark.parametrize("restriction", [None, "exact", "named", "saved", "constraint", "limit"])
def test_unpinned_mcu_family_uses_compatible_recipe_only_for_pin_shortfall(restriction, monkeypatch):
    from kicraft.design.recipes import resolver

    payload = _one_part_intent(
        {"id": "mcu", "role": "mcu_core", "family": "stm32g0", "supply": "+3V3"},
        [
            {"name": f"PWM_{index}", "from": f"mcu.pwm_{index}", "to": "edge:CONTROLS"}
            for index in range(4)
        ],
    )
    payload["power"]["rails"] = {"+3V3": {"voltage": 3.3, "from": "input.pin1"}}
    payload["requirements"][0]["ties"]["pin1"] = "+3V3"
    preferred = "STM32G030K6T6"
    other = "STM32G030F6P6"
    if restriction == "exact":
        payload["requirements"][1]["exact_part"] = preferred
    architecture = derive_architecture(payload)
    intent = None
    if restriction == "named":
        intent = {"named_parts": [preferred]}
    elif restriction == "constraint":
        intent = {"constraints": ["The MCU must use a 32-lead package."]}
    elif restriction == "limit":
        monkeypatch.setattr(resolver, "_PIN_RECIPE_SEARCH_LIMIT", 0)
    elif restriction in {None, "saved"}:
        three_outputs = derive_architecture({**payload, "signals": payload["signals"][:3]})
        baseline = resolver.resolve_architecture_recipes(three_outputs)
        assert not baseline.blocking
        assert baseline.exact_parts["mcu"] == preferred
        if restriction == "saved":
            architecture.recipe_selections = baseline.selections

    result = resolver.resolve_architecture_recipes(architecture, intent)
    if restriction is None:
        assert not result.blocking
        assert result.exact_parts["mcu"] == other
        selection = next(row for row in result.selections if "mcu" in row.requirement_ids)
        assert {row.net for row in selection.pin_allocations} == {f"PWM_{i}" for i in range(4)}
        assert len({row.pin for row in selection.pin_allocations}) == 4
        # Replaying the family contract with the saved solution cannot move it
        # back to the registry default even after the fourth PWM is removed.
        three_outputs.recipe_selections = [selection]
        replayed = resolver.resolve_architecture_recipes(three_outputs)
        assert not replayed.blocking
        assert replayed.exact_parts["mcu"] == other
        assert {row.net: row.pin for row in replayed.selections[0].pin_allocations} == {
            row.net: row.pin for row in selection.pin_allocations if row.net != "PWM_3"
        }
    else:
        assert "mcu" not in result.exact_parts
        expected = "pin_allocation_inconclusive" if restriction == "limit" else "unsatisfied_pin_capability"
        assert {row.code for row in result.blocking} == {expected}


@pytest.mark.parametrize("selector,expected", [("4", "4"), ("VDD", "4"), ("VSS", "5")])
def test_reviewed_declared_contact_preserves_unique_published_selectors(selector, expected):
    intent = _one_part_intent({
        "id": "mcu", "role": "mcu_core", "family": "stm32g0",
        "exact_part": "STM32G030F6P6",
        "declared_ports": [
            {"key": "supply", "direction": "power", "function": "Supply", "pin": selector},
        ],
    })
    result = derive_architecture(intent)
    mcu = next(row for row in result.requirements if row.id == "mcu")
    assert mcu.declared_interface.ports[0].pin == expected


def test_reviewed_declared_contact_rejects_nonexistent_package_pin():
    intent = _one_part_intent({
        "id": "mcu", "role": "mcu_core", "family": "stm32g0",
        "exact_part": "STM32G030F6P6",
        "declared_ports": [
            {"key": "signal", "direction": "output", "function": "Signal", "pin": "21"},
        ],
    })
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(intent)
    diagnostic = next(d for d in exc.value.diagnostics if d.code == "declared_port_unknown_contact")
    assert diagnostic.requirement_id == "mcu"
    assert "4=VDD" in diagnostic.evidence
    assert "5=VSS" in diagnostic.evidence


@pytest.mark.parametrize("selector", ["5", "9", "+"])
def test_reviewed_multi_unit_package_contacts_in_architecture_response(selector):
    from kicraft.server.stage_contracts import StageSchemaError

    intent = _one_part_intent({
        "id": "amp", "role": "analog_block", "family": "op-amp",
        "exact_part": "MCP6002-I/SN",
        "declared_ports": [
            {"key": key, "direction": direction, "function": key, "pin": pin}
            for key, direction, pin in [
                ("in_b", "input", selector),
                ("fb_b", "input", "6"),
                ("out_b", "output", "7"),
                ("vdd", "power", "8"),
                ("gnd", "power", "V-"),
            ]
        ],
    })
    if selector != "5":
        with pytest.raises(StageSchemaError) as exc:
            _normalize_stage_response("architecture", intent, {})
        diagnostic = exc.value.diagnostic
        assert diagnostic["code"] == "declared_port_unknown_contact"
        assert f"in_b={selector}" in diagnostic["message"]
        assert all(f"{key}=" not in diagnostic["message"] for key in ("fb_b", "out_b", "vdd", "gnd"))
        return

    canonical, _ = _normalize_stage_response("architecture", intent, {})
    amp = next(row for row in canonical["requirements"] if row["id"] == "amp")
    assert {port["key"]: port["pin"] for port in amp["declared_interface"]["ports"]} == {
        "in_b": "5", "fb_b": "6", "out_b": "7", "vdd": "8", "gnd": "4",
    }


@pytest.mark.parametrize(
    ("selector", "expected"),
    [("COIL_A", "1"), ("COIL_B", "4"), ("COM", "5"), ("NC", "3"), ("NO", "2")],
)
def test_relay_function_names_resolve_to_real_coil_and_switched_contacts(selector, expected):
    architecture = derive_architecture(_one_part_intent({
        "id": "relay", "role": "driver", "family": "relay",
        "exact_part": "SRD-05VDC-SL-C",
        "declared_ports": [
            {"key": "contact", "direction": "passive", "function": selector, "pin": selector},
        ],
    }))
    relay = _requirement(architecture, "relay")
    assert relay.declared_interface.ports[0].pin == expected


def _reviewed_connector_intent(
    *,
    family: str,
    exact_part: str,
    quantity: str,
    relation: str = "equal",
    value: float = 4.0,
) -> dict:
    obligation = {
        "kind": "quantitative",
        "original_obligation_id": "connector-contact-count",
        "quantity": quantity,
        "relation": relation,
        "value": value,
        "unit": "pins",
    }
    intent = _one_part_intent(
        {
            "id": "connector",
            "role": "connector",
            "family": family,
            "exact_part": exact_part,
            "ties": {"pin1": "+5V", "pin2": "GND"},
            "declared_ports": [
                {
                    "key": "pin1",
                    "pin": "1",
                    "direction": "passive",
                    "function": "first external contact",
                },
                {
                    "key": "pin2",
                    "pin": "2",
                    "direction": "passive",
                    "function": "second external contact",
                },
            ],
            "obligation_ids": ["connector-contact-count"],
        }
    )
    intent["obligations"] = [obligation]
    return intent


@pytest.mark.parametrize("relation", ["equal", "minimum"])
def test_reviewed_two_contact_connector_cannot_satisfy_four_contact_obligation(relation):
    intent = _reviewed_connector_intent(
        family="jst-xh-connector",
        exact_part="B2B-XH-A(LF)(SN)",
        quantity="connector contacts",
        relation=relation,
    )

    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(intent)

    diagnostic = next(
        row for row in exc.value.diagnostics if row.code == "reviewed_part_insufficient_contacts"
    )
    assert diagnostic.requirement_id == "connector"
    assert "B2B-XH-A" in diagnostic.message


@pytest.mark.parametrize("relation", ["equal", "minimum"])
def test_reviewed_four_contact_connector_allows_unused_contacts(relation):
    architecture = derive_architecture(
        _reviewed_connector_intent(
            family="jst-xh-connector",
            exact_part="B4B-XH-A(LF)(SN)",
            quantity="connector contacts",
            relation=relation,
        )
    )

    connector = _requirement(architecture, "connector")
    assert [port.pin for port in connector.declared_interface.ports] == ["1", "2"]


def test_jst_gpio_requires_the_controllers_return_and_labels_the_allocated_pad():
    from kicraft.design.models import BOM, ConversationState
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.electrical_review import _pin_names
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.server.stage_work_units import probe_architecture_construction

    intent = _one_part_intent({
        "id": "core", "role": "mcu_core", "family": "ch32v003", "supply": "VLOGIC",
    })
    intent["mcu_present"] = True
    intent["power"]["rails"] = {"VLOGIC": {"voltage": 3.3, "from": "input.pin1"}}
    intent["requirements"][0]["ties"]["pin1"] = "VLOGIC"
    header = {
        "id": "jst", "sheet": "PART", "role": "connector", "family": "jst-xh-connector",
        "exact_part": "B4B-XH-A(LF)(SN)", "supply": "VLOGIC",
    }
    intent["requirements"].append(header)
    intent["signals"] = [{"name": "EXPOSED_GPIO_SIGNAL", "from": "core.output_test",
                          "to": "jst.pin3"}]
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    assert {"jst_gpio_reference_missing", "jst_supply_contact_missing"} <= {
        row.code for row in rejected.value.diagnostics
    }

    header["ties"] = {"pin2": "GND", "pin4": "VLOGIC"}
    arch = apply_architecture_recipe_resolution(derive_architecture(intent))
    assert _requirement(arch, "jst").ports == {
        "pin2": "GND", "pin3": "EXPOSED_GPIO_SIGNAL", "pin4": "VLOGIC",
    }
    bom = BOM.model_validate(probe_architecture_construction({"architecture": arch.model_dump()}))
    connector = next(p for p in bom.parts if p.lowering_requirement_id == "jst")
    assert (connector.ref, "1") in {(pin.ref, pin.pin) for pin in bom.no_connect_pins}
    mcu = next(p for p in bom.parts if p.recipe_role == "mcu")
    (allocation,) = arch.recipe_selections[0].pin_allocations
    fact = next(row for row in reviewed_interface_facts(ConversationState(architecture=arch, bom=bom))
                if row["ref"] == connector.ref)
    assert {pin["pin"]: pin["text"] for pin in fact["pins"]} == {
        "2": "GND", "3": _pin_names(mcu.symbol, None)[allocation.pin], "4": "3.3V",
    }


def test_qwiic_function_cannot_be_realized_with_only_generic_unused_contacts():
    payload = _reviewed_connector_intent(
        family="qwiic-i2c-connector",
        exact_part="SM04B-SRSS-TB",
        quantity="connector contacts",
    )
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    assert "unsupported_lowerer_contract" in {row.code for row in exc.value.diagnostics}


@pytest.mark.parametrize("split", (None, "supply", "return", "bus"))
def test_qwiic_supply_follows_actual_shared_i2c_domain(split):
    intent = _hub75_intent()
    intent["power"]["rails"].update({
        "AUX3V3": {"voltage": 3.3, "from": "aux.output"},
        "ISOLATED_GND": {"voltage": 0.0},
    })
    intent["requirements"].extend([
        {"id": "aux", "sheet": "POWER", "role": "regulator",
         "family": "tlv62569-3v3", "supply": "VBUS"},
        {"id": "qwiic", "sheet": "MCU", "role": "connector", "family": "qwiic-i2c-connector"},
        {"id": "storage", "sheet": "MCU", "role": "sensor", "family": "i2c-eeprom-256k",
         "supply": "AUX3V3" if split == "supply" else "+3V3"},
    ])
    if split == "return":
        intent["requirements"][-1]["reference_bindings"] = {"gnd": "ISOLATED_GND"}
    intent["signals"].extend([
        {"name": "DATA", "from": "esp32.sda", "to": ["storage.sda", "qwiic.sda"]},
        {"name": "CLOCK", "from": "esp32.scl", "to": ["storage.scl", "qwiic.scl"]},
    ])
    if split == "bus":
        intent["signals"][-1]["to"] = ["qwiic.scl"]
    if split is not None:
        with pytest.raises(ArchitectureIntentError) as exc:
            derive_architecture(intent)
        assert any(
            row.code == "unsupported_lowerer_contract" and row.requirement_id == "qwiic"
            for row in exc.value.diagnostics
        )
        return
    compiled = derive_architecture(intent)
    assert _requirement(compiled, "qwiic").ports == {
        "sda": "DATA", "scl": "CLOCK", "ground": "GND", "vcc": "+3V3",
    }


@pytest.mark.parametrize("quantity,unit", [
    ("input voltage", "V"), ("connector pin voltage", "V"), ("contact current", "mA"),
])
def test_noncontact_quantitative_obligation_does_not_constrain_reviewed_connector_size(quantity, unit):
    intent = _reviewed_connector_intent(
        family="jst-xh-connector",
        exact_part="B2B-XH-A(LF)(SN)",
        quantity=quantity,
        value=5.0,
    )
    intent["obligations"][0]["unit"] = unit
    architecture = derive_architecture(intent)

    assert _requirement(architecture, "connector").exact_part == "B2B-XH-A(LF)(SN)"


def test_published_return_contact_is_answered_with_the_design_ground():
    """A lowerer's return contact is a fact about the part, not a statement to extract.

    A coin cell's `negative` is the return of the reviewed part, so the design's own ground
    answers it: the compiler binds the published return instead of refusing the run for the
    one contact the draft did not restate (move 1a). The draft binds `positive` itself.
    """
    intent = _one_part_intent(
        {
            "id": "battery",
            "role": "power_input",
            "family": "coin-cell-holder",
            "parameters": {"cell_format": "CR2032"},
            "exact_part": "BS-07-A1BJ001",
            "ties": {},
        },
        [{"name": "VBAT", "from": "battery.positive", "to": "edge:VBAT_OUT"}],
    )
    architecture = derive_architecture(intent)
    battery = _requirement(architecture, "battery")
    assert battery.ports["positive"] == "VBAT"
    assert battery.ports["negative"] == "GND"


def test_connector_contact_naming_a_declared_rail_binds_that_rail():
    """A connector pin a signal names after a declared rail is that rail's exposure.

    The compiler already derives this shape when `power.rails[net].from_ref` names the pin;
    a draft that states it with a signal names a declared net on a pin it also named, so the
    contact carries the rail instead of the run dying on the signal and then again on the
    contact the refusal left unbound.
    """
    intent = _one_part_intent(
        {
            "id": "host",
            "role": "connector",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "female"},
        },
        [{"name": "+5V", "from": "host.pin1", "to": "edge:RAIL_OUT"}],
    )
    intent["power"]["rails"]["+5V"]["from"] = "host.pin2"
    architecture = derive_architecture(intent)
    host = _requirement(architecture, "host")
    assert host.ports["pin1"] == "+5V"
    assert any("carries rail '+5V'" in row for row in architecture.assumptions)


def test_duplicate_power_statements_are_dropped_before_the_compiler_refuses_them():
    """A refusal at decode costs a whole ladder round; the duplicate statement is mechanical.

    Live walkthrough (2026-09-25, seed 37): one draft failed outright after five rejections,
    two of them "signal 'MOTOR_SUPPLY': port 'vm' of 'hbridge' is already bound to
    'MOTOR_VOLTAGE'" and "signal 'GND_INPUT': port 'gnd' of 'reg' is already bound to 'GND'".
    """
    import copy

    from kicraft.design.architecture_intent import (
        complete_architecture_payload,
        derive_architecture,
    )

    payload = _hub75_intent()
    # The compiler accepts this design as it stands.
    assert derive_architecture(payload, None) is not None

    mcu = next(
        row for row in payload["requirements"] if str(row.get("role")) == "mcu_core"
    )
    duplicated = copy.deepcopy(payload)
    duplicated["signals"] = [
        *duplicated["signals"],
        # Restates the supply the rail already feeds...
        {"name": "MCU_SUPPLY", "from": "input.positive", "to": f"{mcu['id']}.vdd"},
        # ...and a return pin, which is implicit on every part.
        {"name": "MCU_GND", "from": "input.positive", "to": f"{mcu['id']}.gnd"},
    ]

    completed = complete_architecture_payload(duplicated)

    names = [row["name"] for row in completed["signals"]]
    assert names == [row["name"] for row in payload["signals"]]
    assert [row for row in names if row in [s["name"] for s in payload["signals"]]] == [
        row["name"] for row in payload["signals"]
    ]
    # The writer's payload is untouched, and the design still derives.
    assert len(duplicated["signals"]) == len(payload["signals"]) + 2
    assert derive_architecture(completed, None) is not None


def test_power_completion_preserves_an_amplifiers_signal_input():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = _one_part_intent(
        {"id": "amp", "role": "analog_block", "family": "mcp6001-follower",
         "supply": "+5V"},
        [
            {"name": "SENSOR_IN", "from": "input.pin3", "to": "amp.input"},
            {"name": "AMPLIFIED_OUT", "from": "amp.output", "to": "input.pin4"},
            {"name": "AMP_SUPPLY", "from": "input.pin1", "to": "amp.vdd"},
        ],
    )
    architecture = derive_architecture(complete_architecture_payload(payload))
    amp = _requirement(architecture, "amp")
    header = _requirement(architecture, "input")
    assert amp.ports["input"] == header.ports["pin3"] == "SENSOR_IN"
    assert amp.ports["output"] == header.ports["pin4"] == "AMPLIFIED_OUT"
    assert amp.ports["vdd"] == header.ports["pin1"] == "+5V"


@pytest.mark.parametrize("peers", ["amp.input", ["amp.input", "input.pin3"]])
def test_off_board_source_connects_to_analog_input_and_all_peers(peers):
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = _one_part_intent(
        {"id": "amp", "role": "analog_block", "family": "mcp6001-follower",
         "supply": "+5V"},
        [
            {"name": "SENSE_IN", "from": "edge:SENSE_INPUT", "to": peers},
            {"name": "SENSE_OUT", "from": "amp.output", "to": "edge:SENSE_OUTPUT"},
        ],
    )
    architecture = derive_architecture(complete_architecture_payload(payload))
    amp = _requirement(architecture, "amp")
    source = _requirement(architecture, "amp_sense_input")
    sink = _requirement(architecture, "amp_sense_output")
    assert source.ports["pin1"] == amp.ports["input"] == "SENSE_IN"
    assert sink.ports["pin1"] == amp.ports["output"] == "SENSE_OUT"
    if isinstance(peers, list):
        assert _requirement(architecture, "input").ports["pin3"] == "SENSE_IN"
    net = next(row for row in architecture.inter_sheet_nets if row.name == "SENSE_IN")
    assert {(row.sheet, row.direction) for row in net.endpoints} >= {
        ("PART", "input"), ("SENSE INPUT", "output"),
    }


def test_off_board_signal_requires_a_board_endpoint():
    payload = _one_part_intent(
        {"id": "amp", "role": "analog_block", "family": "mcp6001-follower",
         "supply": "+5V"},
        [{"name": "UNOWNED", "from": "edge:SOURCE", "to": "edge:SINK"}],
    )
    with pytest.raises(ArchitectureIntentError, match="edge_signal_without_board_endpoint"):
        derive_architecture(payload)

def test_named_switch_keeps_source_ports_and_shared_signal_contact():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = _one_part_intent(
        {"id": "button", "role": "user_io", "family": "switch-input",
         "exact_part": "TL3342F260QG", "supply": "+5V"},
        [
            {"name": "BUTTON_SUPPLY", "from": "input.pin1", "to": "button.vdd"},
            {"name": "BUTTON_SIGNAL", "from": "button.signal", "to": ["input.pin3", "input.pin4"]},
        ],
    )
    architecture = derive_architecture(complete_architecture_payload(payload))
    button = _requirement(architecture, "button")
    header = _requirement(architecture, "input")
    assert button.ports["signal"] == header.ports["pin3"] == header.ports["pin4"]
    assert button.ports["vdd"] == "+5V"


def test_a_tie_field_on_a_port_that_carries_a_signal_is_cleared():
    """The signal is what names that net; the tie field names a second one on the same pin."""
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [
            {"id": "mcu", "role": "mcu_core", "family": "esp32-c3-mini-1-module"},
            {
                "id": "sense",
                "role": "sensor",
                "family": "temperature-sensor",
                "declared_ports": [
                    {
                        "key": "out",
                        "pin": "1",
                        "direction": "output",
                        "function": "reading",
                        "supply_rail": "VIN18",
                        "reference_domain": "GND",
                    }
                ],
            },
        ],
        "signals": [{"name": "SENSOR_OUT", "from": "mcu.output_1", "to": "sense.out"}],
    }

    completed = complete_architecture_payload(payload)

    entry = completed["requirements"][1]["declared_ports"][0]
    assert "supply_rail" not in entry and "reference_domain" not in entry
    assert entry["function"] == "reading"
    assert payload["requirements"][1]["declared_ports"][0]["supply_rail"] == "VIN18"




def test_generic_jst_carrier_uses_the_declared_four_contact_interface():
    """A generic JST request gets the reviewed four-contact XH carrier, never Qwiic or a 2-pin XH."""
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [{
            "id": "host_jst",
            "role": "connector",
            "family": "pin-header",
            "parameters": {"rows": 1, "gender": "female"},
            "obligation_ids": ["host_jst"],
        }],
        "obligations": [{
            "kind": "physical",
            "original_obligation_id": "host_jst",
            "component_class": "jst-connector",
        }],
        "signals": [
            {"name": f"SIGNAL_{index}", "from": f"host_jst.pin{index}", "to": f"mcu.io{index}"}
            for index in range(1, 5)
        ],
    }

    completed = complete_architecture_payload(payload)

    connector = completed["requirements"][0]
    assert connector["family"] == "jst-xh-connector"
    assert connector["parameters"] == {}
    assert [(row["key"], row["pin"]) for row in connector["declared_ports"]] == [
        ("pin1", "1"), ("pin2", "2"), ("pin3", "3"), ("pin4", "4"),
    ]


def test_explicit_qwiic_interface_and_mpn_are_not_repurposed_as_a_generic_jst_carrier():
    from copy import deepcopy

    from kicraft.design.architecture_intent import complete_architecture_payload

    qwiic = {
        "id": "qwiic",
        "role": "connector",
        "family": "qwiic-i2c-connector",
        "exact_part": "SM04B-SRSS-TB(LF)(SN)",
        "declared_ports": [
            {"key": "ground", "pin": "1", "direction": "passive", "function": "ground"},
            {"key": "vcc", "pin": "2", "direction": "passive", "function": "3V3"},
            {"key": "sda", "pin": "3", "direction": "passive", "function": "I2C data"},
            {"key": "scl", "pin": "4", "direction": "passive", "function": "I2C clock"},
        ],
    }
    payload = {"requirements": [deepcopy(qwiic)], "signals": []}

    completed = complete_architecture_payload(payload)

    assert completed["requirements"] == [qwiic]


def test_generic_connector_adoption_never_rewrites_a_nonconnector_requirement():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [{
            "id": "mcu",
            "role": "mcu_core",
            "family": "pin-header",
            "exact_part": "B4B-XH-A(LF)(SN)",
            "parameters": {"rows": 1, "gender": "female"},
        }],
        "signals": [],
    }

    completed = complete_architecture_payload(payload)

    assert completed["requirements"][0]["family"] == "pin-header"
    assert completed["requirements"][0]["exact_part"] == "B4B-XH-A(LF)(SN)"

def test_a_named_reviewed_part_on_a_lowerer_family_adopts_that_parts_family():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [
            {"id": "motor_a", "role": "connector", "family": "pin-header",
             "exact_part": "B2B-XH-A(LF)(SN)", "parameters": {"rows": 1, "gender": "female"}}
        ],
        "signals": [{"name": "MOTOR_A1", "from": "hbridge.aout1", "to": "motor_a.pin1"}],
    }
    completed = complete_architecture_payload(payload)
    connector = completed["requirements"][0]
    assert connector["family"] == "jst-xh-connector"
    assert connector["parameters"] == {}
    assert connector["declared_ports"][0]["pin"] == "1"


def test_a_terminal_spelled_positive_gets_its_negative_return():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [{"id": "power_in", "role": "power_input", "family": "screw-terminal"}],
        "signals": [{"name": "VIN", "from": "power_in.positive", "to": "reg.input"}],
    }
    completed = complete_architecture_payload(payload)
    assert completed["requirements"][0]["ties"] == {"negative": "GND"}


def test_a_lowerer_family_is_replaced_by_the_reviewed_carriers_family():
    """The writer's generic connector family cannot implement a demanded class that has a carrier.

    Live walkthrough (2026-09-25): `lowerer pin-header@1 does not implement the exact part
    'B2B-XH-A(LF)(SN)'` on every attempt, and the BOM then exhausted its rounds on
    `missing-requirement-implementation=['motor_a']`, because the parts stage may not reopen a
    family. The carrier's own family is adopted, the lowerer-only parameters go, and the
    interface is built from the signals the draft already sends.
    """
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "power": {"rails": {"+18V": {"voltage": 18.0, "from": "power_in.pin1"}}},
        "requirements": [
            {"id": "power_in", "role": "power_input", "family": "screw-terminal",
             "parameters": {"rows": 1}},
            {"id": "motor_a", "role": "connector", "family": "pin-header",
             "parameters": {"rows": 1, "gender": "female"},
             "obligation_ids": ["xh"]},
        ],
        "obligations": [
            {"kind": "physical", "original_obligation_id": "xh",
             "component_class": "jst-xh-connector"}
        ],
        "signals": [
            {"name": "MOTOR_A1", "from": "hbridge.aout1", "to": "motor_a.pin1"},
            {"name": "MOTOR_A2", "from": "hbridge.aout2", "to": "motor_a.pin2"},
        ],
    }

    completed = complete_architecture_payload(payload)

    connector = completed["requirements"][1]
    assert connector["family"] == "jst-xh-connector"
    assert connector["parameters"] == {}          # lowerer-only keys dropped
    assert connector["declared_ports"] == [
        {"key": "pin1", "pin": "1", "direction": "passive", "function": "carries MOTOR_A1"},
        {"key": "pin2", "pin": "2", "direction": "passive", "function": "carries MOTOR_A2"},
    ]
    # The terminal's missing return is completed in the spelling the draft used.
    assert completed["requirements"][0]["ties"] == {"pin2": "GND"}



def test_a_duplicate_supply_signal_keeps_the_contact_that_feeds_the_rail():
    """A rail that names no source of its own is entered through the contact the duplicate named.

    Live architecture draft 2026-09-25 (5 V to 3.3 V converter): the host 5 V input was written as
    a signal from the header contact to the protection block's supply port, and that rail (`+5V`)
    has `from: null`. The duplicate-statement normalizer dropped the whole signal, so the header
    kept only its 3.3 V contact, the board's input rail was left with no physical source, and
    nothing in the diagnostics said so.
    """
    from kicraft.design.architecture_intent import (
        complete_architecture_payload,
        derive_architecture,
    )
    import copy

    payload = {
        "sheets": [{"name": "POWER", "stem": "POWER", "role": "power",
                    "function": "Conversion and indicator"}],
        "power": {
            "rails": {
                "+5V": {"voltage": 5.0, "from": None},
                "+3V3": {"voltage": 3.3, "from": "regulator.output"},
            }
        },
        "requirements": [
            {"id": "host_header", "sheet": "POWER", "role": "connector", "family": "pin-header",
             "parameters": {"rows": 1, "gender": "female"}, "ties": {}},
            {"id": "protection", "sheet": "POWER", "role": "power_input",
             "family": "reverse-polarity-pmos", "supply": "+5V", "ties": {}},
            {"id": "regulator", "sheet": "POWER", "role": "regulator", "family": "me6211-3v3",
             "supply": "+5V", "ties": {}},
        ],
        "signals": [
            {"name": "HOST_5V", "from": "host_header.pin1", "to": "protection.input"},
            {"name": "PROTECTED_5V", "from": "protection.output", "to": "regulator.input"},
            {"name": "OUTPUT_3V3", "from": "regulator.output", "to": "host_header.pin2"},
        ],
    }

    # Taken before the normalizer runs: it edits the requirement rows it is handed.
    sourced = copy.deepcopy(payload)
    sourced["power"]["rails"]["+5V"]["from"] = "protection.output"

    completed = complete_architecture_payload(payload)
    header = next(row for row in completed["requirements"] if row["id"] == "host_header")
    assert header["ties"] == {"pin1": "+5V"}
    assert "HOST_5V" not in [row["name"] for row in completed["signals"]]

    ports = {row.id: row.ports for row in derive_architecture(completed, None).requirements}
    assert ports["host_header"]["pin1"] == "+5V"
    assert ports["protection"]["input"] == "+5V"

    # A rail that names its own source keeps today's drop: the signal really is the duplicate.
    assert next(
        row for row in complete_architecture_payload(sourced)["requirements"]
        if row["id"] == "host_header"
    ).get("ties", {}) == {}


@pytest.mark.parametrize("role", ["user_io", "connector"])
def test_carrier_adoption_does_not_assign_functional_led_pins_by_signal_order(role):
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "requirements": [{
            "id": "indicator", "sheet": "POWER", "role": role,
            "family": "pin-header", "exact_part": "LTST-C190KGKT",
            "parameters": {"rail_voltage": 5.0, "led_vf": 2.0, "target_current_ma": 5.0},
        }],
        "signals": [
            {"name": "USB_5V", "from": "input.vbus", "to": "indicator.drive"},
            {"name": "LED_RETURN", "from": "input.gnd", "to": "indicator.gnd"},
        ],
    }
    requirement = complete_architecture_payload(payload)["requirements"][0]
    # These ports belong to the LED-plus-resistor circuit. Assigning contact
    # 1 to drive and contact 2 to ground would invent a bare LED pinout.
    assert not requirement.get("declared_ports")


def test_a_lowerer_that_denotes_the_named_part_keeps_its_family():
    """The block that owns the support parts must survive naming the part it builds.

    Live architecture draft 2026-09-25 (5 V to 3.3 V converter): the writer named the reviewed
    lowerer family `status-led` *and* the reviewed LED `LTST-C190KGKT` -- exactly what the reference
    data asks for. The carrier-family rewrite replaced `status-led` with the part's own class
    (`led-0603`), which emits a bare LED with no series resistor and takes §9.36 (the typed LED
    current-path gate, keyed on the lowerer family) out of play. The audit caught the bare LED at
    0.98 confidence and two repair rounds could not talk the writer out of the family it had
    chosen, because the rewrite happened after the writer's answer.
    """
    from kicraft.design.architecture_intent import complete_architecture_payload

    def _payload(family: str, exact: str) -> dict:
        return {
            "requirements": [
                {
                    "id": "indicator",
                    "sheet": "POWER",
                    "role": "user_io",
                    "family": family,
                    "exact_part": exact,
                    "parameters": {
                        "rail_voltage": 3.3,
                        "led_vf": 2.0,
                        "target_current_ma": 2.0,
                        "color": "green",
                    },
                    "obligation_ids": ["led"],
                }
            ],
            "obligations": [
                {"kind": "physical", "original_obligation_id": "led", "component_class": "led"}
            ],
            "signals": [],
        }

    kept = complete_architecture_payload(_payload("status-led", "LTST-C190KGKT"))
    assert kept["requirements"][0]["family"] == "status-led"
    assert kept["requirements"][0]["exact_part"] == "LTST-C190KGKT"

    # A lowerer that cannot answer the named part's class still adopts the carrier's family.
    replaced = complete_architecture_payload(_payload("pin-header", "B2B-XH-A(LF)(SN)"))
    assert replaced["requirements"][0]["family"] == "jst-xh-connector"


def _with_power_terminal(*, role: str, exact_part: str, referenced: bool) -> dict:
    """The hub75 reference intent plus a board power terminal on its own declared rail.

    `referenced` wires the terminal's live contact to a rail that names no other source, which is
    how a board states its own power entry; without it the draft never names the terminal's
    contacts at all. Both shapes are the ones the measured campaigns wrote (relay-quad r13 and
    servo-driver-16 r13/r14/r15).
    """
    intent = _hub75_intent()
    intent["power"]["rails"]["VIN24"] = {"voltage": 24.0, "from": None}
    intent["requirements"].append(
        {
            "id": "power_terminal",
            "sheet": "POWER",
            "role": role,
            "family": "screw-terminal",
            "exact_part": exact_part,
            "parameters": {"rows": 1},
            "functional_blocks": ["POWER_DISTRIBUTION"],
        }
    )
    if referenced:
        intent["power"]["rails"]["VIN24"]["from"] = "power_terminal.positive"
        intent["signals"].append(
            {
                "name": "VIN_RETURN",
                "from": "power_terminal.negative",
                "to": "buck.gnd",
            }
        )
    return intent


def test_power_input_terminal_is_completed_from_its_reviewed_two_contact_part():
    from kicraft.design.architecture_intent import complete_architecture_payload

    """A power entry the draft never wired is derived, not refused.

    The breaker's own record: relay-quad r13 declared `power_input` with the reviewed two-contact
    ordering code `WJ126V-5.0-02P-14-00A` and no contacts at all. The two contacts a two-position
    block has are its live wire and its return, and the board declares the one rail nothing else
    sources, so the contact set is derived from what the draft already states.
    """
    architecture = derive_architecture(
        complete_architecture_payload(
            _with_power_terminal(
                role="power_input", exact_part="WJ126V-5.0-02P-14-00A", referenced=False
            )
        )
    )
    assert _requirement(architecture, "power_terminal").ports == {
        "positive": "VIN24",
        "negative": "GND",
    }


def test_an_unwired_terminal_that_is_not_a_power_input_is_still_refused():
    """The completion is the power entry's, not every unwired two-contact block's.

    A signal terminal's contacts carry signals the draft never named, so there is nothing to
    derive them from: the refusal stands.
    """
    from kicraft.design.architecture_intent import complete_architecture_payload

    with pytest.raises(ArchitectureIntentError, match="unsupported_lowerer_contract"):
        derive_architecture(
            complete_architecture_payload(
                _with_power_terminal(
                    role="connector", exact_part="WJ126V-5.0-02P-14-00A", referenced=False
                )
            )
        )


def test_an_unwired_power_terminal_with_a_three_contact_part_is_still_refused():
    """Two contacts are the pair a two-position block has; three are a choice the draft owes.

    Which relay contact lands on which screw is the designer's statement, not the compiler's, so
    the three-contact reviewed part stays refused (relay-quad r14 declared exactly that).
    """
    from kicraft.design.architecture_intent import complete_architecture_payload

    with pytest.raises(ArchitectureIntentError, match="unsupported_lowerer_contract"):
        derive_architecture(
            complete_architecture_payload(
                _with_power_terminal(
                    role="power_input", exact_part="WJ126V-5.0-03P-14-00A", referenced=False
                )
            )
        )


def test_a_dropped_ground_restatement_keeps_its_contact_tie():
    """The signal that says "this contact is the return" survives its own de-duplication.

    `VIN_RETURN` runs from the terminal's `negative` contact to a part's own ground pin, so the
    statement is the ground binding the peer already has -- and the only place the design says
    what the terminal's return contact carries. De-duplicating it without the tie dropped the
    contact (servo-driver-16 r13/r14/r15 left the reviewed two-contact terminal declaring one).
    """
    from kicraft.design.architecture_intent import complete_architecture_payload

    architecture = derive_architecture(
        complete_architecture_payload(
            _with_power_terminal(
                role="power_input", exact_part="WJ126V-5.0-02P-14-00A", referenced=True
            )
        )
    )
    assert _requirement(architecture, "power_terminal").ports == {
        "positive": "VIN24",
        "negative": "GND",
    }


def test_a_composition_that_owns_the_named_reviewed_part_keeps_its_family():
    """`adjustable-rc-lowpass` builds the `3296W-1-103LF` it publishes, so it keeps it.

    The breaker's record: rc-lowpass-bnc r13/r14/r15 declared the reviewed composition (the
    trimmer plus its 10 nF capacitor) and named the reviewed trimmer's own ordering code. The
    carrier-family rewrite replaced the composition with the bare `trim-potentiometer`, which
    publishes none of the composition's ports and accepts none of its parameters — the draft was
    then refused for the ports the rewrite itself had taken away.
    """
    intent = _hub75_intent()
    intent["requirements"].append(
        {
            "id": "filter",
            "sheet": "POWER",
            "role": "analog_block",
            "family": "adjustable-rc-lowpass",
            "exact_part": "3296W-1-103LF",
            "parameters": {"capacitance_f": 1e-08, "capacitor_exact_part": "C0805C103J5GACTU"},
            "functional_blocks": ["POWER_DISTRIBUTION"],
        }
    )
    intent["signals"].append(
        {"name": "FILTER_IN", "from": "esp32.output_dac", "to": "filter.input"}
    )
    intent["signals"].append(
        {"name": "FILTER_OUT", "from": "filter.output", "to": "edge:FILTERED"}
    )
    architecture = derive_architecture(intent)
    filter_requirement = _requirement(architecture, "filter")
    assert filter_requirement.family == "adjustable-rc-lowpass"
    assert set(filter_requirement.ports) == {"input", "output", "gnd"}


def _receptacle_intent(exact_part: str) -> dict:
    """A breakout sheet whose receptacle requirement names one reviewed order code."""
    return {
        "sheets": [
            {
                "name": "USB INTERFACE",
                "stem": "USB_INTERFACE",
                "role": "interface",
                "function": "Expose the USB-C receptacle to 0.1-inch headers.",
            }
        ],
        "requirements": [
            {
                "id": "usb",
                "sheet": "USB INTERFACE",
                "role": "connector",
                "family": "usb-c-breakout",
                "exact_part": exact_part,
                "ports": {
                    "vbus": "VBUS",
                    "gnd": "GND",
                    "cc1": "CC1",
                    "cc2": "CC2",
                    "tx1p": "TX1P",
                    "tx1n": "TX1N",
                    "rx1p": "RX1P",
                    "rx1n": "RX1N",
                },
                "obligation_ids": ["usb_c_receptacle"],
            }
        ],
        "obligations": [
            {
                "kind": "physical",
                "original_obligation_id": "usb_c_receptacle",
                "component_class": "usb-c-receptacle",
            }
        ],
    }


@pytest.mark.parametrize("exact_part", ["12401610e4#2a", "12401610e4-2a"])
def test_a_receptacle_requirement_keeps_the_lowerer_that_builds_its_named_part(exact_part):
    """`usb-c-breakout@1` builds the reviewed receptacle, so the family is not rewritten away.

    The parts stage may not change a family later, and the carrier-family rewrite replaced
    `usb-c-breakout` with the bare record's class (`usb-c-receptacle`), which no lowerer answers
    to. The requirement then became model-owned work at the parts stage, and the only shape the
    gates accept is the reviewed symbol/footprint pair no part catalogue exposes: live
    usb-c-full-breakout runs consolidation_r15 (code `12401610e4#2a`) and consolidation_r7 (the
    hyphen spelling) each exhausted the unit on `model_authored_protected_identity` instead of
    committing the receptacle the compiler was always going to write.
    """
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement

    completed = complete_architecture_payload(_receptacle_intent(exact_part))
    (requirement,) = completed["requirements"]
    assert requirement["family"] == "usb-c-breakout"
    artifact = lower_requirement(
        CircuitRequirement.model_validate(
            {key: value for key, value in requirement.items() if key in CircuitRequirement.model_fields}
        )
    )
    assert artifact is not None
    assert artifact.lowerer_id == "usb-c-breakout@1"
    (group,) = artifact.groups
    assert (group.symbol, group.footprint) == (
        "Connector:USB_C_Receptacle",
        "Connector_USB:USB_C_Receptacle_Amphenol_12401610E4-2A",
    )


def test_a_requirement_naming_another_reviewed_connector_still_adopts_its_family():
    """Only the part this build places keeps the family; another connector is still rewritten.

    The rewrite exists so a demanded class reaches the carrier that implements it, and it stays
    as narrow as the lowerer's own published code: naming a different reviewed receptacle does
    not make `usb-c-breakout@1` its builder.
    """
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement

    completed = complete_architecture_payload(_receptacle_intent("TYPE-C-31-M-12"))
    (requirement,) = completed["requirements"]
    assert requirement["family"] == "usb-c-receptacle"
    assert (
        lower_requirement(
            CircuitRequirement.model_validate(
                {
                    key: value
                    for key, value in requirement.items()
                    if key in CircuitRequirement.model_fields
                }
            )
        )
        is None
    )


@pytest.mark.parametrize(
    ("bridge_part", "programming", "parameters", "accepted", "explicit_vbus"),
    [
        ("CH340C", None, {}, True, True),
        ("CP2102N", None, {}, True, True),
        ("CH340C", "swd", {}, True, True),
        ("CH340C", "usb_uart_bridge", {}, False, True),
        ("CH340C", "swd", {"native_usb": True}, False, True),
        ("CH340C", None, {}, True, False),
        ("CP2102N", None, {}, True, False),
    ],
)
def test_rp2040_serial_bridge_preserves_one_usb_socket_and_independent_recovery(
    bridge_part, programming, parameters, accepted, explicit_vbus
):
    from copy import deepcopy
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution

    payload = {
        "topologies": {"MCU": "RP2040 serial communication"},
        "comms_protocols": ["UART"],
        "mcu_present": True,
        "power": {"rails": {
            "VBUS": {"voltage": 5.0, "from": "bridge.vbus" if explicit_vbus else None},
            "+3V3": {"voltage": 3.3, "from": "buck.output"},
        }},
        "sheets": [
            {"name": "POWER", "stem": "POWER", "role": "regulator", "function": "Logic supply"},
            {"name": "MCU", "stem": "MCU", "role": "mcu", "function": "RP2040 controller"},
            {"name": "BRIDGE", "stem": "BRIDGE", "role": "interface", "function": "USB serial"},
        ],
        "requirements": [
            {"id": "buck", "sheet": "POWER", "role": "regulator",
             "family": "ap63203-3v3", "supply": "VBUS"},
            {"id": "mcu", "sheet": "MCU", "role": "mcu_core", "family": "rp2040",
             "exact_part": "RP2040", "supply": "+3V3",
             "programming": programming, "parameters": parameters},
            {"id": "bridge", "sheet": "BRIDGE", "role": "bus_interface",
             "family": "usb-uart-bridge", "exact_part": bridge_part, "supply": "+3V3",
             "supply_bindings": {"vbus": "VBUS"} if explicit_vbus else {}},
        ],
        "signals": [
            {"name": "HOST_TO_MCU", "from": "bridge.tx", "to": "mcu.uart_rx"},
            {"name": "MCU_TO_HOST", "from": "mcu.uart_tx", "to": "bridge.rx"},
        ],
    }
    original = deepcopy(payload)
    if not accepted:
        with pytest.raises(ArchitectureIntentError):
            derive_architecture(payload)
        assert payload == original
        return

    architecture = apply_architecture_recipe_resolution(derive_architecture(payload))
    bom, _ = _normalize_stage_response(
        "bom", {"groups": [], "arrays": []}, {"architecture": architecture.model_dump()}
    )
    assert sum(part.get("mpn") == "TYPE-C-31-M-12" for part in bom["parts"]) == 1
    core = next(row for row in architecture.recipe_selections if row.requirement_ids == ["mcu"])
    bridge = next(row for row in architecture.recipe_selections if row.requirement_ids == ["bridge"])
    assert bridge.port_bindings["vbus"] == "VBUS"
    assert bridge.port_bindings["vdd"] == "+3V3"
    assert not {"usb_dm", "usb_dp"}.intersection(core.port_bindings)
    assert any(part.get("recipe_role") == "swd_header" for part in bom["parts"])
    assert payload == original


def _reset_afe_intent(
    *,
    amplifier: str,
    sensor: str,
    channels: int,
    output_family: str,
    output_contacts: int,
    source_voltage: float = 5.0,
    trim: bool = False,
):
    """Typed composition shared by the three original reset-bearing analog briefs."""
    sheets = [
        {"name": "HOST INPUT", "stem": "HOST_INPUT", "role": "connector", "function": "Host-side 5 V input."},
        {"name": "ANALOG", "stem": "ANALOG", "role": "analog", "function": "Condition and isolate the analog channels."},
        {"name": "OUTPUT", "stem": "OUTPUT", "role": "connector", "function": "Requested analog output connector."},
    ]
    output_ties = (
        {"pin2": "GND", "pin4": "GND"}
        if output_family == "screw-terminal" and output_contacts == 4
        else {
            f"pin{contact}": "GND"
            for contact in range(channels + 1, output_contacts + 1)
        }
    )
    requirements = [
        {
            "id": "analog_reset",
            "sheet": "ANALOG",
            "role": "power_input",
            "family": "analog-power-cycle-reset",
            "parameters": {"rail_voltage_v": 5.0, "source_current_a": 0.5},
            "supply": "+5_HOST",
        },
        {
            "id": "afe",
            "sheet": "ANALOG",
            "role": "analog_block",
            "family": "analog-conditioner",
            "exact_part": amplifier,
            "parameters": {
                "sensor_type": sensor,
                "channel_count": channels,
                "analog_rail_v": 5.0,
                "power_cycle_isolation": True,
                "trim": trim,
            },
            "supply": "+5_ANALOG",
            "supply_bindings": {"isolation_vdd": "+5_HOST"},
        },
        {
            "id": "output",
            "sheet": "OUTPUT",
            "role": "connector",
            "family": output_family,
            "parameters": {"rows": 1, "gender": "male"} if output_family == "pin-header" else {"rows": 1},
            "ties": output_ties,
        },
    ]
    power = {"rails": {"+5_ANALOG": {"voltage": 5.0, "from": "analog_reset.output"}}}
    if source_voltage == 5.0:
        requirements.insert(
            0,
            {
                "id": "host",
                "sheet": "HOST INPUT",
                "role": "connector",
                "family": "pin-header",
                "parameters": {"rows": 1, "gender": "female"},
                "ties": {"pin2": "GND"},
            },
        )
        power["rails"]["+5_HOST"] = {"voltage": 5.0, "from": "host.pin1"}
    else:
        sheets[0] = {"name": "POWER INPUT", "stem": "POWER_INPUT", "role": "power_input", "function": "24 V DC source terminal."}
        requirements[0:0] = [
            {
                "id": "power_in",
                "sheet": "POWER INPUT",
                "role": "power_input",
                "family": "screw-terminal",
                "parameters": {"rows": 1},
                "ties": {"negative": "GND"},
            },
            {
                "id": "buck",
                "sheet": "POWER INPUT",
                "role": "regulator",
                "family": "ap63205-5v",
                "exact_part": "AP63205WU-7",
                "supply": "VIN24",
            },
        ]
        power["rails"].update(
            {
                "VIN24": {"voltage": source_voltage, "from": "power_in.positive"},
                "+5_HOST": {"voltage": 5.0, "from": "buck.output"},
            }
        )
    if sensor == "humidity":
        requirements.append(
            {
                "id": "status_led",
                "sheet": "ANALOG",
                "role": "user_io",
                "family": "status-led",
                "parameters": {
                    "rail_voltage": 5.0,
                    "led_vf": 2.0,
                    "target_current_ma": 2.0,
                },
                "ties": {"drive": "+5_HOST", "gnd": "GND"},
            }
        )
    signals = [
        {
            "name": "ISOLATION_RELEASE",
            "from": "analog_reset.isolation_enable",
            "to": "afe.isolation_enable",
        },
        *[
            {
                "name": f"ANALOG_OUT_{index}",
                "from": f"afe.analog_out_{index}",
                "to": f"output.pin{index if output_family == 'pin-header' else index * 2 - 1}",
            }
            for index in range(1, channels + 1)
        ],
    ]
    if sensor == "current-sense":
        sheets = [row for row in sheets if row["name"] != "OUTPUT"]
        sheets.extend(
            [
                {"name": "JST CHANNEL 1", "stem": "JST_CHANNEL_1", "role": "connector", "function": "Channel 1 current interface."},
                {"name": "JST CHANNEL 2", "stem": "JST_CHANNEL_2", "role": "connector", "function": "Channel 2 current interface."},
            ]
        )
        requirements = [row for row in requirements if row["id"] != "output"]
        signals = [signals[0]]
        for index in range(1, channels + 1):
            requirements.append(
                {
                    "id": f"jst{index}",
                    "sheet": f"JST CHANNEL {index}",
                    "role": "connector",
                    "family": "jst-xh-connector",
                    "exact_part": "B4B-XH-A(LF)(SN)",
                    "ties": {"pin2": "GND", "pin4": "GND"},
                }
            )
            signals.extend(
                [
                    {
                        "name": f"LOAD_RETURN_{index}",
                        "from": f"jst{index}.pin1",
                        "to": f"afe.load_return_in_{index}",
                    },
                    {
                        "name": f"CURRENT_OUT_{index}",
                        "from": f"afe.analog_out_{index}",
                        "to": f"jst{index}.pin3",
                    },
                ]
            )
    return {
        "topologies": {"ANALOG": "5 V switched analog conditioner with supervisor-controlled output isolation"},
        "mcu_present": False,
        "sheets": sheets,
        "requirements": requirements,
        "signals": signals,
        "power": power,
    }




@pytest.mark.parametrize(
    "source,reviewed",
    [(None, False), ("afe.vplus", False), ("buck.output", False), ("buck.output", True)],
)
def test_conditioner_needs_a_buildable_independent_positive_supply(source, reviewed):
    payload = _reset_afe_intent(
        amplifier="TLV9062IDR", sensor="ambient-light", channels=1,
        output_family="screw-terminal", output_contacts=2, source_voltage=24.0,
        trim=True,
    )
    payload["requirements"] = [
        row for row in payload["requirements"] if row["id"] != "analog_reset"
    ]
    afe = next(row for row in payload["requirements"] if row["id"] == "afe")
    afe["supply"] = "+5_HOST"
    afe["parameters"].pop("power_cycle_isolation")
    afe.pop("supply_bindings")
    payload["signals"] = [
        row for row in payload["signals"] if row["name"] != "ISOLATION_RELEASE"
    ]
    rails = payload["power"]["rails"]
    del rails["+5_ANALOG"]
    rails["+5_HOST"]["from"] = source
    if source == "buck.output" and not reviewed:
        buck = next(row for row in payload["requirements"] if row["id"] == "buck")
        buck.update(
            family="custom-5v-buck", exact_part="ModelDeclaredConverter",
            declared_ports=[
                {"key": "input", "direction": "power", "function": "Converter supply"},
                {"key": "output", "direction": "output", "function": "5 V DC output"},
                {"key": "gnd", "direction": "power", "function": "Supply return"},
            ],
        )
        rails["VIN24"]["voltage"] = 7.4
        with pytest.raises(ArchitectureIntentError) as raised:
            derive_architecture(payload)
        failure, = raised.value.diagnostics
        assert failure.code == "lowerer_supply_implementation_unreviewed"
        assert failure.requirement_id == "buck"
        assert "ap63205-5v (AP63205WU-7)" in failure.message
        return
    if source != "buck.output":
        payload["requirements"] = [
            row for row in payload["requirements"] if row["id"] != "buck"
        ]
        with pytest.raises(ArchitectureIntentError) as raised:
            derive_architecture(payload)
        failure, = raised.value.diagnostics
        assert failure.code == "lowerer_supply_source_unspecified"
        assert failure.requirement_id == "afe"
        assert "+5_HOST" in failure.message
    else:
        design = derive_architecture(payload)
        requirements = {row.id: row for row in design.requirements}
        assert requirements["afe"].ports["vplus"] == requirements["buck"].ports["output"]
        assert requirements["buck"].ports["input"] == requirements["power_in"].ports["positive"]


def test_bare_dual_opamp_does_not_bypass_the_conditioner_contract():
    payload = _reset_afe_intent(
        amplifier="MCP6002-I/SN",
        sensor="ambient-light",
        channels=4,
        output_family="pin-header",
        output_contacts=6,
    )
    next(row for row in payload["requirements"] if row["id"] == "afe")["family"] = (
        "dual-operational-amplifier"
    )

    with pytest.raises(ArchitectureIntentError) as excinfo:
        derive_architecture(payload)

    assert [row.code for row in excinfo.value.diagnostics] == ["unknown_part_refused"]


def test_conditioner_internal_output_cannot_bypass_the_owned_isolation_switch():
    payload = _reset_afe_intent(
        amplifier="MCP6002-I/SN", sensor="ambient-light", channels=2,
        output_family="pin-header", output_contacts=4,
    )
    signal = next(row for row in payload["signals"] if row["from"] == "afe.analog_out_1")
    signal["from"] = "afe.conditioned_1"
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    assert any(
        row.code == "unknown_interface_port" and row.requirement_id == "afe"
        for row in exc.value.diagnostics
    )


def test_single_channel_current_breakout_constructs_requested_interfaces():
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.stage_reference import architecture_lowerer_summaries
    from kicraft.design.synthesis.validation import check_composed_wiring
    from kicraft.eval.analog_artifact_evidence import analog_conditioner_facts
    from kicraft.server.stage_work_units import probe_architecture_construction

    conditioner = next(row for row in architecture_lowerer_summaries()
                       if row["lowerer"] == "analog-conditioner@1")
    (count,) = [value for value in conditioner["parameter_choices"]["channel_count"]
                if type(value) is int and value == 1]
    obligations = [
        {"kind": "physical", "original_obligation_id": name, "component_class": component_class}
        for name, component_class in (
            ("host-power-header", "pin-header"), ("ch32v003", "microcontroller"),
            ("spi-header", "pin-header"), ("jst-connector", "jst-connector"),
        )
    ]
    upstream = {
        "intent": {"goal": "Single low-side current measurement with SPI breakout", "obligations": obligations},
        "functional_spec": {
            "obligations": obligations,
            "blocks": [
                {"name": "HOST_POWER", "category": "power", "purpose": "Supply 5 V",
                 "obligation_ids": ["host-power-header"]},
                {"name": "PROCESSING", "category": "process", "purpose": "Sample and expose SPI",
                 "obligation_ids": ["ch32v003", "spi-header"]},
                {"name": "CURRENT_SENSING", "category": "sense", "count": 1, "purpose": "Measure one current",
                 "obligation_ids": ["jst-connector"]},
            ],
            "connections": [{"from_block": "CURRENT_SENSING", "to_block": "PROCESSING",
                             "signal_type": "analog", "description": "Current measurement"}],
        },
    }
    payload = {
        "mcu_present": True,
        "sheets": [
            {"name": "POWER", "stem": "POWER", "role": "power", "function": "Host 5 V and 3.3 V regulation"},
            {"name": "PROCESSING", "stem": "PROCESSING", "role": "mcu", "function": "Sample current and expose SPI"},
            {"name": "CURRENT SENSING", "stem": "CURRENT_SENSING", "role": "sensor", "function": "Low-side current measurement"},
        ],
        "requirements": [
            {"id": "host", "sheet": "POWER", "role": "power_input", "family": "pin-header",
             "parameters": {"rows": 1, "gender": "male"}, "ties": {"pin2": "GND"},
             "functional_blocks": ["HOST_POWER"], "obligation_ids": ["host-power-header"]},
            {"id": "regulator", "sheet": "POWER", "role": "regulator", "family": "me6211-3v3",
             "exact_part": "ME6211C33M5G-N", "supply": "+5V", "functional_blocks": ["HOST_POWER"]},
            {"id": "mcu", "sheet": "PROCESSING", "role": "mcu_core", "family": "ch32v003",
             "exact_part": "CH32V003F4P6", "supply": "+3V3", "interfaces": ["spi_controller"],
             "programming": "none", "functional_blocks": ["PROCESSING"], "obligation_ids": ["ch32v003"]},
            {"id": "sense", "sheet": "CURRENT SENSING", "role": "analog_block", "family": "analog-conditioner",
             "exact_part": "MCP6002-I/SN", "supply": "+5V",
             "functional_blocks": ["CURRENT_SENSING"],
             "parameters": {"channel_count": count, "sensor_type": "current-sense", "analog_rail_v": 5.0, "trim": False}},
            {"id": "spi_header", "sheet": "PROCESSING", "role": "connector", "family": "pin-header",
             "parameters": {"rows": 1, "gender": "male"}, "ties": {"pin6": "GND"},
             "functional_blocks": ["PROCESSING"], "obligation_ids": ["spi-header"]},
            {"id": "jst", "sheet": "CURRENT SENSING", "role": "connector", "family": "jst-xh-connector",
             "exact_part": "B4B-XH-A(LF)(SN)", "ties": {"pin2": "GND"},
             "functional_blocks": ["CURRENT_SENSING"], "obligation_ids": ["jst-connector"]},
        ],
        "signals": [
            {"name": "SENSE_OUT_1", "from": "sense.analog_out_1", "to": "mcu.adc_0"},
            {"name": "SENSE_SHUNT_IN_1", "from": "jst.pin1", "to": "sense.load_return_in_1"},
            {"name": "SPI_SCK", "from": "mcu.spi_sck", "to": "spi_header.pin1"},
            {"name": "SPI_MOSI", "from": "mcu.spi_mosi", "to": "spi_header.pin2"},
            {"name": "SPI_MISO", "from": "mcu.spi_miso", "to": "spi_header.pin3"},
            {"name": "SPI_CS", "from": "mcu.spi_cs0", "to": "spi_header.pin4"},
            {"name": "SPI_3V3", "from": "regulator.output", "to": "spi_header.pin5"},
        ],
        "power": {"rails": {
            "+5V": {"voltage": 5.0, "from": "host.pin1"},
            "+3V3": {"voltage": 3.3, "from": "regulator.output"},
        }},
    }
    normalized, _ = _normalize_stage_response("architecture", payload, upstream)
    architecture = Architecture.model_validate(normalized)
    bom = BOM.model_validate(probe_architecture_construction({**upstream, "architecture": normalized}))
    assert not [check for check in check_composed_wiring(architecture, bom) if not check.ok]

    pad_nets = {(ep.ref, ep.pin): net.net_name for net in bom.connections for ep in net.endpoints}

    def pads(part):
        return {pin: net for (ref, pin), net in pad_nets.items() if ref == part.ref}

    (amp,) = [p for p in bom.parts if p.mpn == "MCP6002-I/SN"]
    (shunt,) = [p for p in bom.parts if p.mpn == "WSL2512R1000FEA"]
    (bypass,) = [p for p in bom.parts if p.lowering_requirement_id == "sense"
                 and p.lowering_role == "amplifier_decoupling"]
    (jst,) = [p for p in bom.parts if p.lowering_requirement_id == "jst"]
    (host,) = [p for p in bom.parts if p.lowering_requirement_id == "host"]
    (spi,) = [p for p in bom.parts if p.lowering_requirement_id == "spi_header"]
    (mcu_selection,) = [s for s in architecture.recipe_selections if "mcu" in s.requirement_ids]
    (mcu,) = [p for p in bom.parts if p.recipe_instance == mcu_selection.instance and p.recipe_role == "mcu"]
    (adc,) = [a for a in mcu_selection.pin_allocations if a.capability == "adc"]
    (regulator_selection,) = [s for s in architecture.recipe_selections if "regulator" in s.requirement_ids]
    (regulator,) = [p for p in bom.parts if p.recipe_instance == regulator_selection.instance
                    and p.mpn == "ME6211C33M5G-N"]

    assert amp.lowering_requirement_id == shunt.lowering_requirement_id == "sense"
    assert reviewed_part(shunt.mpn).operating_limits["resistance_ohm"] == 0.1
    assert bypass.value == "100nF" and pads(bypass) == {"1": "+5V", "2": "GND"}
    assert jst.mpn.casefold() == "b4b-xh-a(lf)(sn)"
    assert pads(jst) == pads(shunt) == {"1": "SENSE_SHUNT_IN_1", "2": "GND"}
    assert {ep.pin for ep in bom.no_connect_pins if ep.ref == jst.ref} == {"3", "4"}
    assert tuple(pad_nets[amp.ref, pin] for pin in ("3", "4", "5", "8")) == (
        "SENSE_SHUNT_IN_1", "GND", "GND", "+5V",
    )
    assert mcu.mpn == "CH32V003F4P6"
    assert pad_nets[amp.ref, "1"] == pad_nets[mcu.ref, adc.pin] == adc.net == "SENSE_OUT_1"
    idle = pad_nets[amp.ref, "7"]
    assert {pad for pad, net in pad_nets.items() if net == idle} == {(amp.ref, "6"), (amp.ref, "7")}

    assert pads(host) == {"1": "+5V", "2": "GND"}
    assert pad_nets[regulator.ref, "1"] == "+5V"
    assert pad_nets[regulator.ref, "5"] == "+3V3"
    header = _requirement(architecture, "spi_header")
    assert header.family == "pin-header" and header.parameters == {"rows": 1, "gender": "male"}
    assert header.declared_interface is None
    assert spi.resolution_id == "pin-header@1"
    spi_nets = ("SPI_SCK", "SPI_MOSI", "SPI_MISO", "SPI_CS")
    assert pads(spi) == dict(zip("123456", (*spi_nets, "+3V3", "GND"), strict=True))
    # SPI1 SCK/MOSI/MISO and software chip select on PC0, leaving PC1 for I²C SDA.
    assert tuple(pad_nets[mcu.ref, pin] for pin in ("15", "16", "17", "10")) == spi_nets

    sense = _requirement(architecture, "sense")
    assert {key: net for key, net in sense.ports.items() if key.startswith("analog_out_")
            and key != "analog_out_return"} == {"analog_out_1": "SENSE_OUT_1"}
    assert sense.parameters["consumer_input_max_v"] == 3.3
    artifact = lower_requirement(sense)
    assert next(c.chosen_value for c in artifact.calculations if c.output == "maximum_output_v") == "2.471V"
    voltages = {"GND": 0.0, **architecture.rail_voltages}

    def supply_voltage(high, low):
        return voltages[high] - voltages[low] if high in voltages and low in voltages else None

    facts = analog_conditioner_facts(
        [part.model_dump() for part in bom.parts], {}, pad_nets,
        state={"architecture": normalized}, supply_voltage=supply_voltage,
    )
    assert facts["analog_output_nets"] == ["SENSE_OUT_1"]
    assert facts["gates"]["external_current_sense_conditioning_function"] == "pass"
    assert facts["gates"].get("external_current_sense_channel_count_2") != "pass"


def test_temt6000_reference_parameter_derives_its_required_return_binding():
    """`reference_v=GND` describes the return; it cannot leave vminus floating."""
    architecture = derive_architecture(
        _one_part_intent(
            {
                "id": "light",
                "role": "sensor",
                "family": "ambient-light-sensor",
                "exact_part": "TEMT6000X01",
                "supply": "+5V",
                "parameters": {
                    "analog_rail_v": 5.0,
                    "consumer_input_max_v": 5.0,
                    "reference_v": "GND",
                },
            },
            signals=[
                {
                    "name": "LIGHT_ADC",
                    "from": "light.analog_out",
                    "to": "input.pin3",
                }
            ],
        )
    )

    assert _requirement(architecture, "light").ports == {
        "vplus": "+5V",
        "vminus": "GND",
        "analog_out": "LIGHT_ADC",
    }


def test_conditioner_supply_return_cannot_become_an_external_sensor_signal():
    payload = _reset_afe_intent(
        amplifier="MCP6002-I/SN", sensor="ambient-light", channels=2,
        output_family="pin-header", output_contacts=4,
    )
    payload["signals"].append({
        "name": "EXTERNAL_SENSOR_SIGNAL",
        "from": "host.pin3",
        "to": "afe.vminus",
    })

    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)

    assert any(
        row.requirement_id == "afe" and row.code == "conflicting_port_binding"
        for row in exc.value.diagnostics
    )

@pytest.mark.parametrize(
    ("family", "protocol", "input_port", "ports"),
    [
        ("ws2812-external-strip", "ws2812", "data_in",
         {"vdd_5v": "+5V", "gnd": "GND", "data_in": "DATA"}),
        ("pwm-passive-speaker-driver", "passive-speaker-power-output", "pwm",
         {"vdd": "+5V", "gnd": "GND", "pwm": "DATA"}),
    ],
)
def test_external_interface_requires_reviewed_construction_and_bound_ports(
    family, protocol, input_port, ports,
):
    intent = _one_part_intent({
        "id": "load", "role": "driver", "family": family,
        "supply": "+5V", "obligation_ids": ["external_load"],
    }, signals=[{"name": "DATA", "from": "input.pin3", "to": f"load.{input_port}"}])
    intent["obligations"] = [{
        "kind": "external_interface", "original_obligation_id": "external_load",
        "protocol": protocol,
    }]
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "load").ports == ports
    intent["obligations"][0]["protocol"] = "unsupported-protocol"
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(intent)
    assert any(row.code == "external_interface_unrealized" for row in exc.value.diagnostics)


def test_ch340c_usb_bridge_satisfies_external_usb_obligation():
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.stage_reference import reviewed_class_options_block
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.stage_work_units import probe_architecture_construction

    intent = _one_part_intent({
        "id": "bridge", "role": "bus_interface", "family": "usb-uart-bridge",
        "exact_part": "CH340C", "ties": {"vdd": "+5V", "gnd": "GND"},
        "obligation_ids": ["usb_port"],
    }, signals=[
        {"name": "BRIDGE_TX", "from": "bridge.tx", "to": "input.pin3"},
        {"name": "BRIDGE_RX", "from": "input.pin4", "to": "bridge.rx"},
    ])
    intent["power"]["rails"]["USB5V"] = {"voltage": 5.0, "from": "bridge.vbus"}
    intent["obligations"] = [{
        "kind": "external_interface", "original_obligation_id": "usb_port", "protocol": "usb",
    }]
    assert (
        "assign obligation usb_port to family usb-uart-bridge (ch340c-usb-uart@2)"
        in reviewed_class_options_block(intent)
    )

    architecture = apply_architecture_recipe_resolution(derive_architecture(intent))
    selection, = [s for s in architecture.recipe_selections if "bridge" in s.requirement_ids]
    assert selection.port_bindings == {
        "vbus": "USB5V", "vdd": "+5V", "gnd": "GND", "tx": "BRIDGE_TX", "rx": "BRIDGE_RX",
    }
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    assert check_requirement_physical_realization(architecture, bom).ok

    connector = next(p.ref for p in bom.parts
                     if p.recipe_id == selection.recipe and p.recipe_role == "connector")
    data = next(c for c in bom.connections
                if any(ep.ref == connector and ep.pin == "A6" for ep in c.endpoints))
    data.endpoints = [ep for ep in data.endpoints if (ep.ref, ep.pin) != (connector, "A6")]
    refused = check_requirement_physical_realization(architecture, bom)
    assert any("E_EXTERNAL_INTERFACE 'bridge'" in row for row in refused.offenders)


def test_dc_power_screw_terminal_needs_a_reviewed_wired_pair():
    from kicraft.design.models import BOM
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.stage_work_units import probe_architecture_construction

    intent = _one_part_intent({
        "id": "output", "role": "connector", "family": "screw-terminal",
        "ties": {"negative": "GND"}, "obligation_ids": ["power_output", "terminal"],
    }, signals=[{"name": "+5V", "from": "input.pin1", "to": "output.positive"}])
    intent["obligations"] = [
        {"kind": "external_interface", "original_obligation_id": "power_output",
         "protocol": "screw-terminal-dc-power-output"},
        {"kind": "physical", "original_obligation_id": "terminal",
         "component_class": "screw-terminal"},
    ]
    architecture = apply_architecture_recipe_resolution(derive_architecture(intent))
    assert _requirement(architecture, "output").ports == {"positive": "+5V", "negative": "GND"}
    bom = BOM.model_validate(probe_architecture_construction({
        "architecture": architecture.model_dump(mode="json"),
    }))
    terminal = next(part for part in bom.parts if part.lowering_requirement_id == "output")
    assert terminal.mpn == "WJ126V-5.0-02P-14-00A"
    assert check_requirement_physical_realization(architecture, bom).ok

    power_net = next(net for net in bom.connections
                     if net.net_name == "+5V" and any(pin.ref == terminal.ref for pin in net.endpoints))
    power_net.endpoints = [pin for pin in power_net.endpoints if pin.ref != terminal.ref]
    assert any("E_EXTERNAL_INTERFACE 'output'" in row
               for row in check_requirement_physical_realization(architecture, bom).offenders)

    output = intent["requirements"][-1]
    for invalid_fields in ({"ties": {"negative": "+5V"}},
                           {"exact_part": "WJ126V-5.0-03P-14-00A"}):
        intent["requirements"][-1] = {**output, **invalid_fields}
        with pytest.raises(ArchitectureIntentError, match="distinct wired power and return"):
            derive_architecture(intent)


def test_unspecified_external_strip_selects_header_variant_and_preserves_obligation():
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution
    from kicraft.design.recipes.registry import expand_recipe, get_recipe

    intent = _one_part_intent({
        "id": "strip", "role": "driver", "family": "ws2812-external-strip",
        "exact_part": "WS2812-EXTERNAL-STRIP", "supply": "+5V",
        "obligation_ids": ["load", "header"],
    }, signals=[{"name": "DATA", "from": "input.pin3", "to": "strip.data_in"}])
    intent["obligations"] = [
        {"kind": "external_interface", "original_obligation_id": "load",
         "protocol": "addressable-led-string"},
        {"kind": "physical", "original_obligation_id": "header", "component_class": "pin-header"},
    ]
    architecture = apply_architecture_recipe_resolution(derive_architecture(intent))
    strip = _requirement(architecture, "strip")
    assert strip.ports == {"vdd_5v": "+5V", "gnd": "GND", "data_in": "DATA"}
    assert next(o for o in strip.obligations if o.kind == "external_interface").protocol == (
        "addressable-led-string-unspecified"
    )
    selection = next(s for s in architecture.recipe_selections if "strip" in s.requirement_ids)
    assert selection.recipe == "ws2812-external-strip-header-interface@2"
    recipe = get_recipe(selection.recipe)
    header = next(part for part in recipe.parts if part.role == "connector")
    assert header.mpn == "2.54-1*3p针"
    assert header.footprint == "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical"
    assert {(pin.pin, pin.net) for pin in recipe.pins if pin.role == "connector"} == {
        ("1", "vdd_5v"), ("2", "data_series"), ("3", "gnd"),
    }
    assert any(part.mpn == header.mpn for part in expand_recipe(selection).parts)

    # Neither an onboard pixel circuit nor conflicting connector obligations
    # can become proof merely by owning the original external-load fact.
    intent["requirements"][-1]["family"] = "ws2812-output"
    intent["requirements"][-1].pop("exact_part")
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    assert any(d.code == "external_interface_unrealized" for d in rejected.value.diagnostics)


def test_external_strip_rejects_conflicting_header_and_terminal_obligations():
    intent = _one_part_intent({
        "id": "strip", "role": "driver", "family": "ws2812-external-strip",
        "supply": "+5V", "obligation_ids": ["load", "header", "terminal"],
    }, signals=[{"name": "DATA", "from": "input.pin3", "to": "strip.data_in"}])
    intent["obligations"] = [
        {"kind": "external_interface", "original_obligation_id": "load",
         "protocol": "addressable-led-string-unspecified"},
        {"kind": "physical", "original_obligation_id": "header", "component_class": "pin-header"},
        {"kind": "physical", "original_obligation_id": "terminal", "component_class": "screw-terminal"},
    ]
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    assert any(d.code == "external_interface_connector_unrealized" for d in rejected.value.diagnostics)


def test_unspecified_external_strip_keeps_explicit_screw_terminal_construction():
    from kicraft.design.recipes.resolver import apply_architecture_recipe_resolution
    from kicraft.design.recipes.registry import get_recipe

    intent = _one_part_intent({
        "id": "strip", "role": "driver", "family": "ws2812-external-strip",
        "exact_part": "WS2812-EXTERNAL-STRIP", "supply": "+5V",
        "obligation_ids": ["load", "terminal"],
    }, signals=[{"name": "DATA", "from": "input.pin3", "to": "strip.data_in"}])
    intent["obligations"] = [
        {"kind": "external_interface", "original_obligation_id": "load",
         "protocol": "addressable-led-string-unspecified"},
        {"kind": "physical", "original_obligation_id": "terminal", "component_class": "screw-terminal"},
    ]
    architecture = apply_architecture_recipe_resolution(derive_architecture(intent))
    selection = next(s for s in architecture.recipe_selections if "strip" in s.requirement_ids)
    assert selection.recipe == "ws2812-external-strip-interface@2"
    assert next(p for p in get_recipe(selection.recipe).parts if p.role == "connector").mpn == (
        "WJ126V-5.0-03P-14-00A"
    )


def test_native_usb_cannot_be_disabled_by_unsubstantiated_programming_none():
    intent = _hub75_intent()
    mcu = next(row for row in intent["requirements"] if row["id"] == "esp32")
    mcu.update(exact_part="ESP32-S3-WROOM-1-N16R8", programming="none",
               parameters={"native_usb": False})
    intent["signals"] = [row for row in intent["signals"] if not row["name"].startswith("USB_D_")]
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(intent)
    assert any(d.code == "mcu_programming_access_required" for d in rejected.value.diagnostics)


def test_derived_separate_native_usb_socket_has_host_only_vbus():
    intent = _hub75_intent()
    mcu = next(row for row in intent["requirements"] if row["id"] == "esp32")
    mcu["exact_part"] = "ESP32-S3-WROOM-1-N16R8"
    intent["signals"] = [row for row in intent["signals"] if not row["name"].startswith("USB_D_")]
    # A separately powered board has no reusable 5 V USB power receptacle.
    intent["requirements"][0].update(family="usb-pd-fixed-trigger", exact_part="CH224K")
    intent["power"]["rails"]["VBUS"]["voltage"] = 9.0
    architecture = derive_architecture(intent)
    core = _requirement(architecture, "esp32")
    socket = _requirement(architecture, "esp32_usb")
    assert core.ports["usb_dm"] == socket.ports["usb_dm"]
    assert core.ports["usb_dp"] == socket.ports["usb_dp"]
    assert socket.ports["vbus"] != "VBUS"
    assert architecture.rail_voltages[socket.ports["vbus"]] == 5.0
    assert all(socket.ports["vbus"] not in row.ports.values()
               for row in architecture.requirements if row.id != socket.id)


@pytest.mark.parametrize("explicit", [False, True])
def test_native_usb_data_receptacle_can_supply_unsourced_board_rail(explicit):
    intent = _hub75_intent()
    intent["requirements"] = [row for row in intent["requirements"] if row["id"] != "usb_power"]
    intent["power"]["rails"]["VBUS"]["from"] = None
    if explicit:
        for signal in intent["signals"]:
            if signal["name"].startswith("USB_D_"):
                signal["rails"] = ["VBUS"]
    else:
        intent["signals"] = [
            row for row in intent["signals"] if not row["name"].startswith("USB_D_")
        ]
    architecture = derive_architecture(intent)
    socket = next(row for row in architecture.requirements if row.family == "usb-c-usb2-device")
    assert socket.ports["vbus"] == "VBUS"
    assert _requirement(architecture, "buck").ports["input"] == "VBUS"
    assert socket.ports["usb_dm"] == _requirement(architecture, "esp32").ports["usb_dm"]
    assert socket.ports["usb_dp"] == _requirement(architecture, "esp32").ports["usb_dp"]


def test_explicit_input_contact_supplies_unsourced_rail_but_ambiguous_inputs_do_not():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "power": {"rails": {"VBAT": {"voltage": 7.4, "from": None}}},
        "requirements": [
            {"id": "battery", "role": "power_input", "family": "screw-terminal",
             "ties": {"positive": "VBAT", "negative": "GND"}},
        ],
    }
    completed = complete_architecture_payload(payload)
    assert completed["power"]["rails"]["VBAT"]["from"] == "battery.positive"
    completed["power"]["rails"]["VBAT"]["from"] = None
    completed["requirements"].append({
        "id": "other", "role": "power_input", "family": "screw-terminal",
        "ties": {"positive": "VBAT", "negative": "GND"},
    })
    assert complete_architecture_payload(completed)["power"]["rails"]["VBAT"]["from"] is None

def test_connector_signal_preserves_source_before_enable_control_is_completed():
    from kicraft.design.architecture_intent import complete_architecture_payload

    intent = _one_part_intent({
        "id": "buck", "role": "regulator", "family": "tlv62569-3v3",
        "supply": "+5V", "obligation_ids": ["enable", "enable-control"],
    }, signals=[{"name": "HOST", "from": "input.pin1", "to": "buck.input"}])
    intent["power"]["rails"]["+5V"]["from"] = None
    intent["obligations"] = [
        {"kind": "physical", "original_obligation_id": "enable", "component_class": "jumper"},
        {"kind": "adjustability", "original_obligation_id": "enable-control",
         "parameter": "enable", "mechanism": "jumper"},
    ]
    completed = complete_architecture_payload(intent)
    assert completed["power"]["rails"]["+5V"]["from"] == "input.pin1"
    control = next(row for row in completed["requirements"] if row["id"] == "enable-control")
    assert set(control["obligation_ids"]) == {"enable", "enable-control"}
    assert any(row["from"] == "enable-control.signal" and row["to"] == "buck.enable"
               for row in completed["signals"])


def test_motor_logic_supply_uses_connected_mcu_rail_not_motor_supply():
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = {
        "power": {"rails": {"VBAT": {"voltage": 6}, "LOGIC": {"voltage": 3.3}}},
        "requirements": [
            {"id": "mcu", "sheet": "MCU", "role": "mcu_core",
             "family": "esp32-s3-wroom-1-module", "supply": "LOGIC"},
            {"id": "drv", "sheet": "MOTOR", "role": "driver",
             "family": "dual-dc-motor-driver", "supply": "VBAT"},
        ],
        "signals": [{"name": "CMD", "from": "mcu.output_cmd", "to": "drv.ain1"}],
    }
    completed = complete_architecture_payload(payload)
    assert completed["requirements"][1]["supply_bindings"]["logic_vdd"] == "LOGIC"
    completed["requirements"][1].pop("supply_bindings")
    completed["requirements"].append({"id": "mcu2", "sheet": "MCU2", "role": "mcu_core",
                                       "family": "esp32-s3-wroom-1-module", "supply": "VBAT"})
    completed["signals"].append({"name": "CMD2", "from": "mcu2.output_cmd", "to": "drv.ain2"})
    assert "logic_vdd" not in complete_architecture_payload(completed)["requirements"][1].get("supply_bindings", {})


def _external_adc_resolution(obligations=()):
    from kicraft.design.models import CircuitRequirement, RecipeSelection
    from kicraft.design.recipes.resolver import ResolutionResult, _external_adc_contracts
    from kicraft.design.recipes.wave_a_mcus import STM32G030K6T6_MINIMAL

    requirement = CircuitRequirement(
        id="term", sheet="INPUT", role="connector", family="screw-terminal",
        ports={"positive": "ANALOG", "negative": "GND"}, obligations=list(obligations),
    )
    selection = RecipeSelection(
        recipe=STM32G030K6T6_MINIMAL.recipe, instance="core", sheets={"mcu": "MCU"},
        port_bindings={"vdd": "VLOGIC", "gnd": "GND", "adc_0": "ANALOG"},
        pin_allocations=[{"net": "ANALOG", "pin": "7", "capability": "adc"}],
    )
    result = ResolutionResult(requirements=[requirement], selections=[selection])
    _external_adc_contracts(result, {selection.recipe: STM32G030K6T6_MINIMAL})
    return result


def test_external_adc_bound_to_reviewed_pin_and_actual_rails():
    result = _external_adc_resolution()
    assert not result.blocking
    contract, = result.external_adc_contracts
    assert (contract.connector_requirement, contract.connector_port, contract.net) == (
        "term", "positive", "ANALOG",
    )
    assert (contract.mcu_instance, contract.mcu_pin, contract.reference_net, contract.supply_net) == (
        "core", "7", "GND", "VLOGIC",
    )


@pytest.mark.parametrize("source", [
    {"minimum_v": -0.01}, {"minimum_v": 2.01}, {"maximum_v": 2.01},
    {"may_drive_unpowered": True}, {"minimum_sample_rate_hz": 1000},
    {"maximum_error_v": 0.01}, {"source_impedance_ohm": 1000.01},
])
def test_explicit_adc_requirements_are_not_replaced_by_default(source):
    result = _external_adc_resolution(obligations=[{
        "kind": "external_analog_source", "original_obligation_id": "source", **source,
    }])
    assert any(row.code == "external_adc_requirement_unverified" for row in result.blocking)


@pytest.mark.parametrize("source_impedance", [0, 1000])
def test_external_adc_compatible_stated_source_is_retained(source_impedance):
    result = _external_adc_resolution(obligations=[{
        "kind": "external_analog_source", "original_obligation_id": "source",
        "minimum_v": 0, "maximum_v": 2, "may_drive_unpowered": False,
        "source_impedance_ohm": source_impedance,
    }])
    assert not result.blocking
    assert result.external_adc_contracts[0].source_obligation_ids == ["source"]


def test_external_adc_typed_voltage_requirement_is_not_replaced():
    result = _external_adc_resolution(obligations=[{
        "kind": "quantitative", "original_obligation_id": "signal-voltage",
        "quantity": "signal voltage", "relation": "maximum", "value": 5, "unit": "V",
    }])
    assert any(row.code == "external_adc_requirement_unverified" for row in result.blocking)


def test_external_adc_notes_bind_actual_wiring_and_refuse_missing_endpoint(tmp_path):
    from kicraft.design.models import Architecture, BOM, BomPart, NetConnection, Sheet
    from kicraft.design.synthesis.emitter import _emit_root, _external_adc_notes

    result = _external_adc_resolution()
    architecture = Architecture(
        sheets=[Sheet(name="INPUT", stem="INPUT", function="External analog source"),
                Sheet(name="MCU", stem="MCU", function="ADC acquisition")],
        power_nets=["VLOGIC", "GND"], inter_sheet_nets=[],
        requirements=result.requirements, external_adc_contracts=result.external_adc_contracts,
    )
    bom = BOM.model_construct(
        parts=[
            BomPart(ref="J3", value="terminal", symbol="Connector:Test", footprint="Test:Test",
                    sheet="INPUT", lowering_requirement_id="term"),
            BomPart(ref="U2", value="mcu", symbol="MCU:Test", footprint="Test:Test",
                    sheet="MCU", recipe_instance="core", recipe_role="mcu"),
        ],
        connections=[
            NetConnection(net_name="ANALOG", sheet="INPUT", endpoints=[{"ref": "J3", "pin": "1"}]),
            NetConnection(net_name="ANALOG", sheet="MCU", endpoints=[{"ref": "U2", "pin": "7"}]),
        ],
    )
    notes = _external_adc_notes(architecture, bom)
    assert len(notes) == 1 and all(item in notes[0] for item in ("J3.1", "U2.7", "ANALOG", "VLOGIC"))
    root = _emit_root("TEST", tmp_path, [], architecture, bom, "TEST")
    assert all(item in root.read_text() for item in ("J3.1", "U2.7", "ANALOG", "VLOGIC"))
    bom.connections[1].endpoints[0].pin = "8"
    with pytest.raises(ValueError):
        _external_adc_notes(architecture, bom)
    bom.connections[1].endpoints[0].pin = "7"
    bom.connections.pop()
    with pytest.raises(ValueError):
        _external_adc_notes(architecture, bom)


def test_external_adc_contract_survives_recipe_resolution():
    from kicraft.design.models import Architecture, CircuitRequirement
    from kicraft.design.recipes import apply_architecture_recipe_resolution

    architecture = Architecture(
        mcu_present=True, rail_voltages={"+3V3": 3.3, "GND": 0.0},
        power_nets=["+3V3", "GND"],
        sheets=[
            {"name": "INPUT", "stem": "INPUT", "function": "External signal"},
            {"name": "MCU", "stem": "MCU", "function": "ADC"},
        ],
        inter_sheet_nets=[{"name": "ANALOG", "endpoints": [
            {"sheet": "INPUT", "direction": "output"},
            {"sheet": "MCU", "direction": "input"},
        ]}],
        requirements=[
            CircuitRequirement(id="term", sheet="INPUT", role="connector",
                               family="screw-terminal",
                               ports={"positive": "ANALOG", "negative": "GND"}),
            CircuitRequirement(id="mcu", sheet="MCU", role="mcu_core", family="stm32g0",
                               exact_part="STM32G030K6T6", interfaces=["adc"],
                               ports={"vdd": "+3V3", "gnd": "GND", "adc_0": "ANALOG"}),
        ],
    )
    resolved = apply_architecture_recipe_resolution(architecture, {"goal": "5 V host supply"})
    contract, = resolved.external_adc_contracts
    assert contract.net == "ANALOG"
    assert contract.mcu_pin == next(
        pin.pin for selection in resolved.recipe_selections for pin in selection.pin_allocations
        if pin.net == "ANALOG" and pin.capability == "adc"
    )
    assert Architecture.model_validate(resolved.model_dump()).external_adc_contracts == [contract]
    from kicraft.design.recipes import RecipeResolutionError

    stated = architecture.model_dump()
    source = {"kind": "external_analog_source", "original_obligation_id": "sensor",
              "maximum_v": 5.0, "may_drive_unpowered": True}
    stated["requirements"][0]["obligations"] = [source]
    stated["obligations"] = [source]
    with pytest.raises(RecipeResolutionError) as exc:
        apply_architecture_recipe_resolution(stated, {"goal": "5 V host supply"})
    assert any(row.code == "external_adc_requirement_unverified" for row in exc.value.diagnostics)


@pytest.mark.parametrize("conditions", [
    {},
    {"minimum_v": 0.0, "maximum_v": 5.0, "may_drive_unpowered": True,
     "source_impedance_ohm": 12000.0, "minimum_sample_rate_hz": 500.0},
])
def test_external_analog_source_is_restored_verbatim_across_stages(conditions):
    from kicraft.design.models import IntentSlot
    from kicraft.server.stage_contracts import restore_source_obligations

    source = {"kind": "external_analog_source", "original_obligation_id": "sensor-input", **conditions}
    intent = IntentSlot(goal="sensor interface", obligations=[source]).model_dump(exclude_none=True)
    spec = restore_source_obligations({"blocks": []}, {"intent": intent}, stage="functional_spec")
    arch = restore_source_obligations({}, {"intent": intent, "functional_spec": spec})
    assert spec["obligations"] == [source]
    assert arch["obligations"] == [source]


def test_external_analog_source_requires_connector_owner():
    source = {"kind": "external_analog_source", "original_obligation_id": "sensor",
              "maximum_v": 5.0}
    payload = _one_part_intent({
        "id": "core", "role": "mcu_core", "family": "stm32g0",
        "obligation_ids": ["sensor"],
    })
    payload["obligations"] = [source]
    with pytest.raises(ValueError, match="physical signal connector"):
        ArchitectureIntent.model_validate(payload)


def _selectable_pd_intent() -> dict:
    return {
        "topologies": {"POWER": "Selectable USB PD input"}, "mcu_present": False,
        "power": {"rails": {"PD9V": {"voltage": 9, "from": "pd.vbus"}}},
        "sheets": [{"name": "POWER", "stem": "POWER", "role": "power_input",
                    "function": "PD power input"}],
        "requirements": [{"id": "pd", "sheet": "POWER", "role": "power_input",
                          "family": "usb-pd-selectable-trigger",
                          "functional_blocks": ["POWER_INPUT"]}],
        "signals": [], "assumptions": [],
    }


def _pd_expanded_endpoints(architecture) -> dict:
    from kicraft.design.recipes import expand_recipe
    result = {}
    for selection in architecture.recipe_selections:
        expanded = expand_recipe(selection)
        parts = {part.ref: part for part in expanded.parts}
        for connection in expanded.connections:
            result.setdefault(connection.net_name, set()).update(
                (parts[ep.ref].mpn, parts[ep.ref].recipe_role, ep.pin)
                for ep in connection.endpoints
            )
    return result


def test_selectable_pd_completion_owns_real_cc_contacts_and_is_idempotent():
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    from kicraft.design.architecture_intent import complete_architecture_payload
    from types import SimpleNamespace
    from kicraft.design.synthesis.validation import check_every_block_has_sheet
    payload = _selectable_pd_intent()
    once = complete_architecture_payload(payload)
    twice = complete_architecture_payload(once)
    architectures = [
        apply_architecture_recipe_resolution(derive_architecture(value))
        for value in (once, twice)
    ]
    functional_spec = SimpleNamespace(
        blocks=[SimpleNamespace(name="POWER_INPUT", obligation_ids=[])],
    )
    for architecture in architectures:
        mapping = check_every_block_has_sheet(functional_spec, architecture)
        assert mapping.ok, mapping.offenders
    path = _requirement(architectures[0], "pd_power_path")
    assert path.sheet in {sheet.name for sheet in architectures[0].sheets}
    assert any(selection.recipe == "tps26631-pd-inrush-power-path@2"
               and "pd_power_path" in selection.requirement_ids
               for selection in architectures[0].recipe_selections)
    assert path.ports["input"] == "PD9V_RAW"
    assert path.ports["output"] == "PD9V"
    endpoints = _pd_expanded_endpoints(architectures[0])
    assert endpoints == _pd_expanded_endpoints(architectures[1])
    assert endpoints["PD_CC1"] == {
        ("CH224K", "controller", "7"), ("USB4085-GF-A", "connector", "A5"),
    }
    assert endpoints["PD_CC2"] == {
        ("CH224K", "controller", "6"), ("USB4085-GF-A", "connector", "B5"),
    }
    assert {("USB4085-GF-A", "connector", pin) for pin in ("A4", "A9", "B4", "B9")} <= endpoints["PD9V_RAW"]
    socket = _requirement(architectures[0], "pd_usb_c")
    assert socket.sheet == "POWER" and socket.functional_blocks == ["POWER_INPUT"]
    assert socket.ports["gnd"] == socket.ports["shield"] == "GND"


@pytest.mark.parametrize("collision", ["requirement", "signal", "rail"])
def test_selectable_pd_completion_refuses_authored_identity_collisions(collision):
    payload = _selectable_pd_intent()
    if collision == "requirement":
        payload["requirements"].append({
            "id": "pd_usb_c", "sheet": "POWER", "role": "connector", "family": "pin-header",
        })
    elif collision == "rail":
        payload["power"]["rails"]["PD_CC1"] = {"voltage": 3.3}
    else:
        payload["signals"].append({"name": "PD_CC1", "from": "pd.gnd", "to": "edge:TEST"})
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    assert any(row.code == "pd_receptacle_binding_conflict" and row.requirement_id == "pd"
               for row in exc.value.diagnostics)


@pytest.mark.parametrize("authored_cc", [False, True])
def test_selectable_pd_does_not_override_existing_socket_or_partial_cc(authored_cc):
    payload = _selectable_pd_intent()
    payload["requirements"].append({
        "id": "socket", "sheet": "POWER", "role": "connector",
        "family": "usb-c-pd-receptacle", "supply": "PD9V",
    })
    if authored_cc:
        payload["signals"].append(
            {"name": "AUTHORED_CC1", "from": "pd.cc1", "to": "socket.cc1"}
        )
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    missing = [row for row in exc.value.diagnostics if row.code == "unbound_required_port"]
    assert any(row.requirement_id == "pd" and "'cc2'" in row.message for row in missing)
    assert not any(row.requirement_id == "pd_usb_c" for row in exc.value.diagnostics)
    assert any("authored" in item or "ownership" in item for row in missing for item in row.evidence)


def test_selectable_pd_missing_vbus_remains_unbound():
    payload = _selectable_pd_intent()
    payload["power"]["rails"] = {}
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    assert any(row.code == "unbound_required_port" and "'cc1'" in row.message
               and any("VBUS" in item for item in row.evidence) for row in exc.value.diagnostics)


def test_multiple_independent_pd_inputs_receive_separate_receptacles():
    payload = _selectable_pd_intent()
    payload["requirements"].append({
        **payload["requirements"][0], "id": "pd_aux",
    })
    payload["power"]["rails"]["PD_AUX"] = {"voltage": 9, "from": "pd_aux.vbus"}
    architecture = derive_architecture(payload)
    assert _requirement(architecture, "pd_usb_c").ports["vbus"] == "PD9V_RAW"
    assert _requirement(architecture, "pd_aux_usb_c").ports["vbus"] == "PD_AUX_RAW"
    assert _requirement(architecture, "pd_power_path").ports["output"] == "PD9V"
    assert _requirement(architecture, "pd_aux_power_path").ports["output"] == "PD_AUX"
    assert _requirement(architecture, "pd").ports["cc1"] == "PD_CC1"
    assert _requirement(architecture, "pd_aux").ports["cc1"] == "PD_AUX_CC1"

def test_pd_path_completion_does_not_mutate_input_and_preserves_load_rail():
    import copy
    from kicraft.design.architecture_intent import complete_architecture_payload

    payload = _selectable_pd_intent()
    payload["sheets"].append({"name": "BUCK", "stem": "BUCK", "role": "regulator",
                              "function": "Regulator"})
    payload["requirements"].append({"id": "buck", "sheet": "BUCK", "role": "regulator",
                                    "family": "ap63205-5v", "supply": "PD9V"})
    payload["power"]["rails"]["+5V"] = {"voltage": 5, "from": "buck.output"}
    before = copy.deepcopy(payload)
    complete_architecture_payload(payload)
    architecture = derive_architecture(payload)
    assert payload == before
    assert _requirement(architecture, "buck").ports["input"] == "PD9V"
    assert _requirement(architecture, "pd").ports["vbus"] == "PD9V_RAW"
    assert _requirement(architecture, "pd_power_path").ports["output"] == "PD9V"
    pg = _requirement(architecture, "pd_power_path").ports["power_good"]
    assert _requirement(architecture, "buck").ports["enable"] == pg
    assert pg not in {"PD9V", "PD9V_RAW"}
    payload["requirements"][-1]["ties"] = {"enable": "PD9V"}
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(payload)
    assert any(d.code == "pd_power_good_control_conflict" for d in exc.value.diagnostics)


def test_explicit_pd_path_is_not_duplicated():
    payload = _selectable_pd_intent()
    payload["sheets"].append({"name": "PATH", "stem": "PATH", "role": "power_input",
                              "function": "Controlled entry"})
    payload["requirements"].append({
        "id": "explicit_path", "sheet": "PATH", "role": "regulator",
        "family": "tps26631-pd-power-path", "supply": "PD9V",
    })
    payload["power"]["rails"]["PROTECTED"] = {
        "voltage": 9, "from": "explicit_path.output",
    }
    payload["sheets"].append({
        "name": "BUCK", "stem": "BUCK", "role": "regulator", "function": "Board supply",
    })
    payload["requirements"].append({
        "id": "buck", "sheet": "BUCK", "role": "regulator",
        "family": "ap63205-5v", "supply": "PD9V",
    })
    payload["power"]["rails"]["+5V"] = {"voltage": 5, "from": "buck.output"}
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(payload)
    assert any(row.code == "pd_power_path_bypassed" for row in rejected.value.diagnostics)
    payload["requirements"][-1]["supply"] = "PROTECTED"
    architecture = derive_architecture(payload)
    paths = [row for row in architecture.requirements
             if row.family == "tps26631-pd-power-path"]
    assert [row.id for row in paths] == ["explicit_path"]
    assert paths[0].ports["input"] == "PD9V"
    assert paths[0].ports["output"] == "PROTECTED"
    assert _requirement(architecture, "buck").ports["input"] == "PROTECTED"
    assert _requirement(architecture, "buck").ports["enable"] == paths[0].ports["power_good"]




def test_n16r8_pd_power_and_native_usb_keep_three_power_domains_separate():
    from kicraft.design.recipes import apply_architecture_recipe_resolution
    payload = _hub75_intent()
    payload["requirements"][0].update(
        id="pd", family="usb-pd-selectable-trigger",
    )
    payload["requirements"][1].update(family="ap63203-3v3", supply="PD9V")
    payload["requirements"][2]["exact_part"] = "ESP32-S3-WROOM-1-N16R8"
    payload["requirements"][3]["supply"] = "+5V"
    payload["requirements"][4]["supply"] = "+5V"
    payload["requirements"].append({
        "id": "buck5", "sheet": "POWER", "role": "regulator",
        "family": "ap63205-5v", "supply": "PD9V",
    })
    payload["power"]["rails"] = {
        "PD9V": {"voltage": 9, "from": "pd.vbus"},
        "VBUS": {"voltage": 5},
        "+5V": {"voltage": 5, "from": "buck5.output"},
        "+3V3": {"voltage": 3.3, "from": "buck.output"},
    }
    for signal in payload["signals"]:
        if signal["from"].endswith((".usb_dp", ".usb_dm")):
            signal["rails"] = ["VBUS"]
        elif signal.get("rails"):
            signal["rails"] = ["+5V"]
    architecture = apply_architecture_recipe_resolution(derive_architecture(payload))
    from kicraft.design.recipes import expand_recipe
    domains = {name: set() for name in ("VBUS", "PD9V", "+5V")}
    for selection in architecture.recipe_selections:
        for connection in expand_recipe(selection).connections:
            if connection.net_name in domains:
                domains[connection.net_name].update(
                    (selection.instance, ep.ref, ep.pin) for ep in connection.endpoints
                )
    assert all(domains.values())
    assert all(domains[left].isdisjoint(domains[right])
               for left, right in (("VBUS", "PD9V"), ("VBUS", "+5V"), ("PD9V", "+5V")))
    assert _requirement(architecture, "pd_usb_c").ports["vbus"] == "PD9V_RAW"
    assert _requirement(architecture, "pd_power_path").ports["input"] == "PD9V_RAW"
    assert _requirement(architecture, "pd_power_path").ports["output"] == "PD9V"
    pg = _requirement(architecture, "pd_power_path").ports["power_good"]
    assert _requirement(architecture, "buck").ports["enable"] == pg
    assert _requirement(architecture, "buck5").ports["enable"] == pg
    programming = next(row for row in architecture.requirements
                       if row.family == "usb-c-usb2-device")
    assert programming.ports["vbus"] == "VBUS"
    for signal in payload["signals"]:
        if signal["from"].endswith((".usb_dp", ".usb_dm")):
            signal["rails"] = []
    implicit = derive_architecture(payload)
    implicit_socket = next(row for row in implicit.requirements
                           if row.family == "usb-c-usb2-device")
    assert implicit_socket.ports["vbus"] not in {"PD9V", "+5V"}
    assert implicit.rail_voltages[implicit_socket.ports["vbus"]] == 5.0
    assert all(implicit_socket.ports["vbus"] not in row.ports.values()
               for row in implicit.requirements if row.id != implicit_socket.id)


def test_historical_pd_witness_normalization_retains_one_socket_and_exact_mcu():
    from kicraft.design.models import Architecture
    from kicraft.design.recipes import expand_recipe
    from kicraft.server.stage_contracts import StageSchemaError
    from kicraft.design.recipes.resolver import resolve_architecture_recipes

    fixture = json.loads(
        (REPO / "tests/fixtures/stage_reliability/kc_mva3xh_failures.json").read_text()
    )
    prompt_state = {"intent": fixture["intent"], "functional_spec": fixture["functional_spec"]}
    candidate = json.loads(fixture["architecture_answer"])
    with pytest.raises(StageSchemaError):
        _normalize_stage_response("architecture", candidate, prompt_state)
    assert any(row.get("exact_part") == "ESP32-S3-WROOM-1-N8R8"
               for row in candidate["requirements"])
    sibling = derive_architecture(_hub75_intent())
    rejected = resolve_architecture_recipes(
        sibling, {"named_parts": ["ESP32-S3-WROOM-1-N16R8"]}
    )
    assert rejected.blocking
    assert not any("esp32" in selection.requirement_ids for selection in rejected.selections)
    # Only this explicit test transformation is authorized; the archived answer
    # and its other choices stay intact.
    for row in candidate["requirements"]:
        if row.get("exact_part") == "ESP32-S3-WROOM-1-N8R8":
            row["exact_part"] = "ESP32-S3-WROOM-1-N16R8"
    once, _ = _normalize_stage_response("architecture", candidate, prompt_state)
    twice, _ = _normalize_stage_response("architecture", once, prompt_state)
    a, b = (Architecture.model_validate(value) for value in (once, twice))
    assert _pd_expanded_endpoints(a) == _pd_expanded_endpoints(b)
    assert [row.id for row in a.requirements if row.family == "usb-c-pd-receptacle"] == ["pd_usb_c"]
    assert [row.id for row in b.requirements if row.family == "usb-c-pd-receptacle"] == ["pd_usb_c"]
    cores = [part.mpn for selection in b.recipe_selections
             for part in expand_recipe(selection).parts if part.recipe_role == "mcu"]
    assert cores == ["ESP32-S3-WROOM-1-N16R8"]


def test_hub75_enable_is_allocated_on_the_channel_owner_with_n16r8():
    from kicraft.design.recipes import apply_architecture_recipe_resolution, expand_recipe

    intent = _hub75_intent()
    next(r for r in intent["requirements"] if r["id"] == "esp32")["exact_part"] = (
        "ESP32-S3-WROOM-1-N16R8")
    intent["obligations"] = [{
        "kind": "external_interface", "original_obligation_id": "panel", "protocol": "hub75",
    }]
    next(r for r in intent["requirements"] if r["id"] == "hub75")["obligation_ids"] = ["panel"]
    resolved = apply_architecture_recipe_resolution(derive_architecture(intent))
    net = _requirement(resolved, "hub75").ports["enable"]
    assert _requirement(resolved, "esp32").ports["output_hub75_enable"] == net
    selection = next(s for s in resolved.recipe_selections if "esp32" in s.requirement_ids)
    allocation = next(a for a in selection.pin_allocations if a.net == net)
    assert allocation.pin not in {"28", "29", "30"}
    from kicraft.design.recipes import get_recipe
    mcu_definition = get_recipe(selection.recipe)
    assert next(p for p in mcu_definition.allocatable_pins
                if p.pin == allocation.pin).reset_bias == "no_pull_up"
    expanded = expand_recipe(selection)
    mcu = next(p for p in expanded.parts if p.recipe_role == "mcu")
    assert mcu.mpn == "ESP32-S3-WROOM-1-N16R8"
    assert any(c.net_name == net and any(e.ref == mcu.ref and e.pin == allocation.pin
               for e in c.endpoints) for c in expanded.connections)


def test_hub75_enable_authored_binding_wins():
    intent = _hub75_intent()
    intent["signals"].append({
        "name": "EXPLICIT_ENABLE", "from": "esp32.output_explicit_enable",
        "to": "hub75.enable",
    })
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "hub75").ports["enable"] == "EXPLICIT_ENABLE"
    assert _requirement(architecture, "esp32").ports["output_explicit_enable"] == "EXPLICIT_ENABLE"
    assert "output_hub75_enable" not in _requirement(architecture, "esp32").ports


def test_hub75_enable_owner_is_the_driver_not_the_first_mcu():
    intent = _hub75_intent()
    second = dict(next(r for r in intent["requirements"] if r["id"] == "esp32"))
    second["id"] = "aaa_other_mcu"
    intent["requirements"].insert(0, second)
    architecture = derive_architecture(intent)
    assert _requirement(architecture, "esp32").ports["output_hub75_enable"] == (
        _requirement(architecture, "hub75").ports["enable"])
    assert "output_hub75_enable" not in _requirement(architecture, "aaa_other_mcu").ports


def test_hub75_split_mcu_channel_ownership_requires_explicit_enable():
    intent = _hub75_intent()
    second = dict(next(r for r in intent["requirements"] if r["id"] == "esp32"))
    second["id"] = "second_mcu"
    intent["requirements"].append(second)
    next(s for s in intent["signals"] if s["name"] == "HUB75_CLK")["from"] = (
        "second_mcu.output_hub75_clk")
    with pytest.raises(ArchitectureIntentError) as exc:
        derive_architecture(intent)
    assert any(d.code == "hub75_enable_owner_ambiguous" for d in exc.value.diagnostics)


@pytest.mark.parametrize("socket_supply", [None, "OTHER", "REFERENCE_GND", "WIRE_GND"])
def test_authored_pd_vbus_wire_preserves_the_one_actual_source_domain(socket_supply):
    from kicraft.design.architecture_intent import complete_architecture_payload
    from kicraft.design.recipes import apply_architecture_recipe_resolution

    payload = _selectable_pd_intent()
    socket = {"id": "socket", "sheet": "POWER", "role": "connector",
              "family": "usb-c-pd-receptacle"}
    if socket_supply == "OTHER":
        socket["supply"] = socket_supply
        payload["power"]["rails"]["OTHER"] = {"voltage": 5.0}
    elif socket_supply == "REFERENCE_GND":
        socket["reference_bindings"] = {"vbus": "GND"}
    payload["requirements"].append(socket)
    payload["signals"] = [
        {"name": "PD_CC1", "from": "socket.cc1", "to": "pd.cc1"},
        {"name": "PD_CC2", "from": "socket.cc2", "to": "pd.cc2"},
        {"name": "GND" if socket_supply == "WIRE_GND" else "PD_RECEPTACLE_VBUS",
         "from": "socket.vbus", "to": "pd.vbus"},
    ]
    completed = complete_architecture_payload(payload)
    if socket_supply:
        with pytest.raises(ArchitectureIntentError):
            derive_architecture(completed)
        return
    architecture = apply_architecture_recipe_resolution(derive_architecture(completed))
    raw = _requirement(architecture, "pd").ports["vbus"]
    path = _requirement(architecture, "pd_power_path")
    assert _requirement(architecture, "socket").ports["vbus"] == path.ports["input"] == raw
    assert path.ports["output"] != raw
    endpoints = _pd_expanded_endpoints(architecture)
    assert {("USB4085-GF-A", "connector", pin) for pin in ("A4", "A9", "B4", "B9")} <= endpoints[raw]
    assert {("TPS26631RGER", "efuse", pin) for pin in ("1", "2", "5")} <= endpoints[raw]


def _relay_supply_intent():
    requirement = {
        "id": "relay_bank", "role": "driver", "family": "relay-output",
        "parameters": {"channel_count": 2, "motor_voltage_v": 5.0},
        "supply": "+5V",
    }
    signals = [
        {"name": f"CTRL{number}", "from": f"input.pin{number + 2}",
         "to": f"relay_bank.control_{number}"}
        for number in (1, 2)
    ]
    signals.extend(
        {"name": f"CONTACT_{number}_{contact.upper()}",
         "from": f"relay_bank.relay_{number}_{contact}", "to": f"input.pin{pin}"}
        for pin, (number, contact) in enumerate(
            ((number, contact) for number in (1, 2)
             for contact in ("common", "normally_open", "normally_closed")), start=5,
        )
    )
    return _one_part_intent(requirement, signals)


def test_relay_declared_supply_reaches_actual_driver_and_coils():
    from kicraft.design.lowering import lower_requirement

    architecture = derive_architecture(_relay_supply_intent())
    relay = _requirement(architecture, "relay_bank")
    artifact = lower_requirement(relay)
    assert relay.ports["vmotor"] == "+5V"
    assert {(pin.role, pin.pin, pin.net) for pin in artifact.pins
            if (pin.role, pin.pin) in {("driver", "9"), ("relay", "1")}} == {
                ("driver", "9", "+5V"), ("relay", "1", "+5V"),
            }
    assert {pin.net for pin in artifact.pins if pin.role == "relay_contact_terminal"} == {
        f"CONTACT_{number}_{contact.upper()}"
        for number in (1, 2) for contact in ("common", "normally_open", "normally_closed")
    }
    assert len(architecture.requirements) == 2


def test_relay_coils_cannot_draw_from_an_unsourced_declared_rail():
    payload = _relay_supply_intent()
    payload["requirements"][0]["role"] = "power_input"
    payload["requirements"][0]["ties"]["pin1"] = "+18V"
    rails = payload["power"]["rails"]
    rails["+18V"] = {"voltage": 18.0, "from": "input.pin1"}
    rails["+5V"]["from"] = None
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(payload)
    (failure,) = rejected.value.diagnostics
    assert failure.code == "lowerer_supply_source_unspecified"
    assert "relay_bank.vmotor" in failure.message
    assert "ap63205-5v (AP63205WU-7)" in failure.message

    payload["requirements"].append({
        "id": "coil_regulator", "sheet": "INPUT", "role": "regulator", "family": "ap63205-5v",
        "exact_part": "AP63205WU-7", "supply": "+18V",
    })
    rails["+5V"]["from"] = "coil_regulator.output"
    architecture = derive_architecture(payload)
    regulator = _requirement(architecture, "coil_regulator")
    assert regulator.ports["input"] == _requirement(architecture, "input").ports["pin1"]
    assert regulator.ports["output"] == _requirement(architecture, "relay_bank").ports["vmotor"]


def test_relay_explicit_supply_conflict_retains_both_rail_bindings():
    payload = _relay_supply_intent()
    payload["power"]["rails"]["OTHER5V"] = {"voltage": 5.0, "from": "input.pin11"}
    payload["requirements"][1]["supply_bindings"] = {"vmotor": "OTHER5V"}
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(payload)
    conflict = next(row for row in rejected.value.diagnostics
                    if row.code == "conflicting_port_binding")
    assert "OTHER5V" in conflict.message and "+5V" in conflict.message


def test_barrel_aliases_resolve_one_physical_contact_and_reviewed_default():
    from kicraft.design.lowering import lower_requirement

    payload = _one_part_intent({
        "id": "jack", "role": "connector", "family": "barrel-jack",
        "ties": {"tip": "+5V", "positive": "+5V", "sleeve": "GND"},
    })
    jack = _requirement(derive_architecture(payload), "jack")
    artifact = lower_requirement(jack)
    assert jack.exact_part == "DC005"
    assert jack.ports == {"positive": "+5V", "gnd": "GND"}
    assert {group.mpn for group in artifact.groups} == {"DC005"}
    assert len(artifact.pins) == 2 and len(artifact.no_connects) == 1
    payload["requirements"][1]["ties"]["positive"] = "GND"
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(payload)
    assert any(row.code == "conflicting_port_binding"
               and "+5V" in row.message and "GND" in row.message
               for row in rejected.value.diagnostics)
