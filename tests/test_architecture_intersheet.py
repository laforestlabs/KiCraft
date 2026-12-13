"""Unit tests for the R4 architecture inter-sheet contract checks.

Covers ``check_every_block_has_sheet`` and ``check_fs_connections_mapped`` in
``kicraft.design.synthesis.validation`` — the deterministic architecture-stage
gates that catch cross-sheet functional_spec connections never declared as
inter-sheet nets (the historical DTR/RTS->ESP32 and RESET/D0->PROTO defects)
and architectures that silently omit functional blocks.
"""

import pytest

from kicraft.design.models import (
    Architecture,
    BlockConnection,
    CircuitRequirement,
    DeclaredInterfaceClaim,
    ExternalAnalogSourceObligation,
    FabricationObligation,
    FunctionalBlock,
    FunctionalSpec,
    InterSheetNet,
    PhysicalObligation,
    QuantityObligation,
    RecipeSelection,
    Sheet,
    SheetPin,
)
from kicraft.design.synthesis.validation import (
    check_every_block_has_sheet,
    check_fs_connections_mapped,
)


def _fs(*blocks, connections=None):
    return FunctionalSpec(blocks=list(blocks), connections=list(connections or []))


def _arch(sheets, inter_sheet_nets=None, requirements=(), obligations=()):
    return Architecture(
        sheets=list(sheets),
        power_nets=[],
        inter_sheet_nets=list(inter_sheet_nets or []),
        requirements=list(requirements),
        obligations=list(obligations),
    )


def _requirement(id, sheet, *blocks, ports=None, obligations=None):
    return CircuitRequirement(
        id=id,
        sheet=sheet,
        role="connector",
        family="header",
        functional_blocks=list(blocks),
        ports=ports or {},
        obligations=list(obligations or ()),
    )


# ---------------------------------------------------------------------------
# check_every_block_has_sheet
# ---------------------------------------------------------------------------


def test_block_has_sheet_ok():
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="POWER", category="power", purpose="rail"),
    )
    arch = _arch(
        [
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="POWER", stem="POWER", function="rail"),
        ],
        requirements=[
            _requirement("mcu", "MCU", "MCU"),
            _requirement("power", "POWER", "POWER"),
        ],
    )
    result = check_every_block_has_sheet(fs, arch)
    assert result.ok is True
    assert result.offenders == []


def test_block_has_sheet_zero_sheets():
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="POWER", category="power", purpose="rail"),
    )
    arch = _arch([])
    result = check_every_block_has_sheet(fs, arch)
    assert result.ok is False
    assert any("MCU" in offender for offender in result.offenders)
    assert any("POWER" in offender for offender in result.offenders)


def test_board_feature_requirement_needs_no_functional_block():
    """A `fabrication` obligation derives a requirement no functional block can own.

    The proto-shield shape: the intent carries `fabrication`/`prototyping-area`, the compiler
    derives the PROTOTYPING AREA sheet and its pad-field requirement from that row, and the
    functional spec declares no block for the field at all -- a block is a user-visible function
    and bare pads carry no signal of their own. Requiring membership would refuse the board the
    brief asked for, at both R4 gates.
    """
    arch = _arch(
        [
            Sheet(name="POWER", stem="POWER", function="rail"),
            Sheet(name="PROTOTYPING AREA", stem="PROTOTYPING_AREA", function="pad field"),
        ],
        requirements=[
            _requirement("power", "POWER", "POWER"),
            CircuitRequirement(
                id="prototyping_area",
                sheet="PROTOTYPING AREA",
                role="user_io",
                family="prototyping-area",
                parameters={"rows": 5, "cols": 5, "pitch_mm": 2.54},
            ),
        ],
        obligations=[
            FabricationObligation(
                kind="fabrication",
                original_obligation_id="prototyping_area",
                feature="prototyping-area",
            )
        ],
    )
    fs = _fs(FunctionalBlock(name="POWER", category="power", purpose="rail"))

    assert check_every_block_has_sheet(fs, arch).ok is True
    assert check_fs_connections_mapped(fs, arch).ok is True


def test_board_wide_block_needs_no_implementing_requirement():
    """A block whose every obligation is a board-wide fact is realized by the board itself.

    The live shape (a beacon brief's "two mounting holes" arriving as a `quantity` row with no
    part): the functional spec declares a MOUNTING block owning only that row, no requirement can
    implement it, and every architecture attempt was refused with "functional block 'MOUNTING'
    has no implementation requirement on a sheet" -- the design died at the stage. The
    obligation-retention gate already exempts those rows via
    ``obligation_requires_requirement_owner``; this gate now reads the same predicate.
    """
    fs = _fs(
        FunctionalBlock(
            name="POWER", category="power", purpose="rail", obligation_ids=["usb-connector"]
        ),
        FunctionalBlock(
            name="MOUNTING",
            category="mechanical",
            purpose="two mounting holes",
            count=2,
            obligation_ids=["mounting-holes"],
        ),
        FunctionalBlock(
            name="PAD_FIELD", category="mechanical", purpose="solder pad field",
            obligation_ids=["pad-field"],
        ),
    )
    arch = _arch(
        [Sheet(name="POWER", stem="POWER", function="rail")],
        requirements=[
            _requirement(
                "power",
                "POWER",
                "POWER",
                obligations=[
                    PhysicalObligation(
                        kind="physical",
                        original_obligation_id="usb-connector",
                        component_class="usb-connector",
                    )
                ],
            )
        ],
        obligations=[
            PhysicalObligation(
                kind="physical",
                original_obligation_id="usb-connector",
                component_class="usb-connector",
            ),
            QuantityObligation(
                kind="quantity",
                original_obligation_id="mounting-holes",
                subject="mounting-holes",
                minimum=2,
            ),
            FabricationObligation(
                kind="fabrication",
                original_obligation_id="pad-field",
                feature="prototyping-area",
            ),
        ],
    )

    result = check_every_block_has_sheet(fs, arch)
    assert result.ok is True, result.offenders


def test_block_without_a_board_wide_obligation_is_still_refused():
    """The exemption is keyed on the committed rows, never on a block's name or category.

    An unimplemented block keeps today's refusal whenever its rows are not board-wide facts: no
    `obligation_ids` at all (nothing realizes it), and an id the architecture does not carry
    (unprovable) are both refused, so the gate cannot be cleared by declaring a block and
    leaving the work out.
    """
    fs = _fs(
        FunctionalBlock(
            name="POWER", category="power", purpose="rail", obligation_ids=["usb-connector"]
        ),
        FunctionalBlock(name="GHOST", category="process", purpose="undeclared function"),
        FunctionalBlock(
            name="STRAY", category="process", purpose="cites a row nobody carries",
            obligation_ids=["missing-obligation"],
        ),
    )
    arch = _arch(
        [Sheet(name="POWER", stem="POWER", function="rail")],
        requirements=[
            _requirement(
                "power",
                "POWER",
                "POWER",
                obligations=[
                    PhysicalObligation(
                        kind="physical",
                        original_obligation_id="usb-connector",
                        component_class="usb-connector",
                    )
                ],
            )
        ],
        obligations=[
            PhysicalObligation(
                kind="physical",
                original_obligation_id="usb-connector",
                component_class="usb-connector",
            ),
        ],
    )

    result = check_every_block_has_sheet(fs, arch)
    assert result.ok is False
    assert any("'GHOST'" in offender for offender in result.offenders), result.offenders
    assert any("'STRAY'" in offender for offender in result.offenders), result.offenders


def test_only_the_board_feature_row_excuses_block_membership():
    """The exemption is keyed by the `fabrication` row, never by an empty block list.

    A requirement with no such row behind it keeps exactly the refusal it has today, so the
    gate cannot be cleared by simply leaving `functional_blocks` out -- and a `fabrication` row
    with another obligation id is a different fact that excuses nothing.
    """

    def offenders(obligation_ids: tuple[str, ...]) -> list[str]:
        return check_every_block_has_sheet(
            _fs(),
            _arch(
                [Sheet(name="PROTOTYPING AREA", stem="PROTOTYPING_AREA", function="pad field")],
                requirements=[
                    CircuitRequirement(
                        id="prototyping_area",
                        sheet="PROTOTYPING AREA",
                        role="user_io",
                        family="prototyping-area",
                    )
                ],
                obligations=[
                    FabricationObligation(
                        kind="fabrication",
                        original_obligation_id=source,
                        feature="prototyping-area",
                    )
                    for source in obligation_ids
                ],
            ),
        ).offenders

    missing = ["requirement 'prototyping_area' has no functional_blocks membership"]
    assert offenders(()) == missing
    assert offenders(("copper_pour_area",)) == missing
    assert offenders(("prototyping_area",)) == []


# ---------------------------------------------------------------------------
# check_fs_connections_mapped
# ---------------------------------------------------------------------------


def test_fs_connections_mapped_cross_sheet_unmapped():
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="PROGRAMMER", category="interface", purpose="prog"),
        connections=[
            BlockConnection(
                from_block="MCU",
                to_block="PROGRAMMER",
                signal_type="digital",
                description="UART",
            ),
        ],
    )
    arch = _arch(
        [
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="PROGRAMMER", stem="PROGRAMMER", function="prog"),
        ],
        # No inter_sheet_net declares the MCU<->PROGRAMMER crossing.
        inter_sheet_nets=[],
        requirements=[
            _requirement("mcu", "MCU", "MCU"),
            _requirement("programmer", "PROGRAMMER", "PROGRAMMER"),
        ],
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok is False
    joined = " ".join(result.offenders)
    assert "MCU" in joined
    assert "PROGRAMMER" in joined


def test_fs_connections_mapped_cross_sheet_covered():
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="PROGRAMMER", category="interface", purpose="prog"),
        connections=[
            BlockConnection(
                from_block="MCU",
                to_block="PROGRAMMER",
                signal_type="digital",
                description="UART",
            ),
        ],
    )
    arch = _arch(
        [
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="PROGRAMMER", stem="PROGRAMMER", function="prog"),
        ],
        inter_sheet_nets=[
            InterSheetNet(
                name="UART",
                endpoints=[
                    SheetPin(sheet="MCU", direction="bidirectional"),
                    SheetPin(sheet="PROGRAMMER", direction="bidirectional"),
                ],
            ),
        ],
        requirements=[
            _requirement("mcu", "MCU", "MCU", ports={"uart": "UART"}),
            _requirement("programmer", "PROGRAMMER", "PROGRAMMER", ports={"uart": "UART"}),
        ],
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok is True
    assert result.offenders == []


def test_fs_connections_mapped_shared_bus_covers_pairwise_connections():
    """A single inter_sheet_net declared across 3+ sheets (a shared bus, e.g.
    I2C over MCU/SENSOR/DISPLAY) covers every pairwise functional-spec
    connection between its endpoints. The gate used to require an EXACT
    2-sheet endpoint match, bouncing this correct architecture forever."""
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="SENSOR", category="sense", purpose="sensor"),
        FunctionalBlock(name="DISPLAY", category="interface", purpose="display"),
        connections=[
            BlockConnection(
                from_block="MCU", to_block="SENSOR", signal_type="digital", description="I2C"
            ),
            BlockConnection(
                from_block="MCU", to_block="DISPLAY", signal_type="digital", description="I2C"
            ),
        ],
    )
    arch = _arch(
        [
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="SENSOR", stem="SENSOR", function="sensor"),
            Sheet(name="DISPLAY", stem="DISPLAY", function="display"),
        ],
        inter_sheet_nets=[
            InterSheetNet(
                name="I2C_SDA",
                endpoints=[
                    SheetPin(sheet="MCU", direction="bidirectional"),
                    SheetPin(sheet="SENSOR", direction="bidirectional"),
                    SheetPin(sheet="DISPLAY", direction="bidirectional"),
                ],
            ),
        ],
        requirements=[
            _requirement("mcu", "MCU", "MCU", ports={"sda": "I2C_SDA"}),
            _requirement("sensor", "SENSOR", "SENSOR", ports={"sda": "I2C_SDA"}),
            _requirement("display", "DISPLAY", "DISPLAY", ports={"sda": "I2C_SDA"}),
        ],
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok is True
    assert result.offenders == []


def test_fs_connections_mapped_power_exempt():
    fs = _fs(
        FunctionalBlock(name="MCU", category="process", purpose="mcu"),
        FunctionalBlock(name="POWER", category="power", purpose="rail"),
        connections=[
            BlockConnection(
                from_block="POWER",
                to_block="MCU",
                signal_type="power",
                description="+3V3 rail",
            ),
        ],
    )
    arch = _arch(
        [
            Sheet(name="MCU", stem="MCU", function="mcu"),
            Sheet(name="POWER", stem="POWER", function="rail"),
        ],
        # No inter_sheet_net — power/ground are exempt (global power symbols).
        inter_sheet_nets=[],
        requirements=[
            _requirement("mcu", "MCU", "MCU"),
            _requirement("power", "POWER", "POWER"),
        ],
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok is True
    assert result.offenders == []


def test_merged_usb_and_header_requirements_cover_both_functions():
    fs = _fs(
        FunctionalBlock(name="USB_C_RECEPTACLE", category="interface", purpose="USB receptacle"),
        FunctionalBlock(name="BREAKOUT_HEADER", category="interface", purpose="Expose all signals"),
        connections=[
            BlockConnection(
                from_block="USB_C_RECEPTACLE", to_block="BREAKOUT_HEADER", signal_type="digital"
            )
        ],
    )
    arch = _arch(
        [Sheet(name="MAIN", stem="MAIN", function="USB receptacle and breakout header")],
        requirements=[
            CircuitRequirement(
                id="usb",
                sheet="MAIN",
                role="connector",
                family="usb-c-breakout",
                functional_blocks=["USB_C_RECEPTACLE"],
                ports={"vbus": "VBUS", "gnd": "GND", "cc1": "CC1", "sbu1": "SBU1"},
            ),
            _requirement("header", "MAIN", "BREAKOUT_HEADER"),
        ],
    )
    assert check_every_block_has_sheet(fs, arch).ok
    assert check_fs_connections_mapped(fs, arch).ok

    # The recipe-populated merged sheet cannot hide the omitted header.
    arch.requirements.pop()
    assert not check_every_block_has_sheet(fs, arch).ok
    assert not check_fs_connections_mapped(fs, arch).ok


def test_sheet_names_and_prose_do_not_create_block_membership():
    fs = _fs(FunctionalBlock(name="PD_TRIGGER", category="process", purpose="PD negotiation"))
    arch = _arch([Sheet(name="PD TRIGGER", stem="PD_TRIGGER", function="PD negotiation")])
    assert not check_every_block_has_sheet(fs, arch).ok
    arch.requirements = [_requirement("pd", "PD TRIGGER")]
    assert not check_every_block_has_sheet(fs, arch).ok
    arch.requirements[0].functional_blocks = ["PD_TRIGGER"]
    assert check_every_block_has_sheet(fs, arch).ok
    arch.requirements.append(_requirement("unknown", "PD TRIGGER", "PD"))
    assert not check_every_block_has_sheet(fs, arch).ok


def test_composite_and_multiple_owners_use_explicit_cross_sheet_relation():
    fs = _fs(
        FunctionalBlock(name="CONTROL", category="process", purpose="Control"),
        FunctionalBlock(name="POWER", category="power", purpose="Power"),
        FunctionalBlock(name="IO", category="interface", purpose="User IO"),
        connections=[BlockConnection(from_block="CONTROL", to_block="IO", signal_type="digital")],
    )
    arch = _arch(
        [
            Sheet(name="CORE", stem="CORE", function="Composite circuit"),
            Sheet(name="AUX", stem="AUX", function="Additional control"),
            Sheet(name="PORTS", stem="PORTS", function="User connections"),
        ],
        requirements=[
            _requirement("composite", "CORE", "CONTROL", "POWER"),
            _requirement("aux", "AUX", "CONTROL", ports={"tx": "DATA"}),
            _requirement("io", "PORTS", "IO", ports={"rx": "DATA"}),
        ],
        inter_sheet_nets=[
            InterSheetNet(
                name="DATA",
                endpoints=[
                    SheetPin(sheet="AUX", direction="output"),
                    SheetPin(sheet="PORTS", direction="input"),
                ],
            )
        ],
    )
    assert check_every_block_has_sheet(fs, arch).ok
    assert check_fs_connections_mapped(fs, arch).ok
    arch.inter_sheet_nets.clear()
    assert not check_fs_connections_mapped(fs, arch).ok


def test_connection_gate_rejects_unknown_or_unmapped_power_endpoints():
    fs = _fs(
        FunctionalBlock(name="SOURCE", category="power", purpose="Source"),
        FunctionalBlock(name="LOAD", category="process", purpose="Load"),
        connections=[BlockConnection(from_block="SOURCE", to_block="LOAD", signal_type="power")],
    )
    arch = _arch(
        [Sheet(name="MAIN", stem="MAIN", function="Power and load")],
        requirements=[_requirement("source", "MAIN", "SOURCE")],
    )
    assert not check_fs_connections_mapped(fs, arch).ok
    arch.requirements.append(_requirement("load", "MAIN", "LOAD"))
    assert check_fs_connections_mapped(fs, arch).ok
    # Protect callers that receive a constructed/modified model, too.
    fs.connections[0].to_block = "UNKNOWN"
    assert not check_fs_connections_mapped(fs, arch).ok


def test_recipe_resolved_usb_sink_does_not_cover_breakout_functional_spec():
    # Reduced gate inputs from round3/round4: one populated sheet, one
    # inferred/resolved sink requirement, no explicit ownership for either block.
    fs = _fs(
        FunctionalBlock(name="USB_C_RECEPTACLE", category="interface", purpose="USB connector"),
        FunctionalBlock(name="HEADER_BREAKOUT", category="interface", purpose="Breakout headers"),
        connections=[
            BlockConnection(
                from_block="USB_C_RECEPTACLE", to_block="HEADER_BREAKOUT", signal_type="bus"
            )
        ],
    )
    arch = Architecture.model_validate(
        {
            "sheets": [
                {
                    "name": "USB C BREAKOUT",
                    "stem": "USB_C_BREAKOUT",
                    "function": "USB-C receptacle and breakout headers",
                }
            ],
            "power_nets": ["VBUS", "GND"],
            "inter_sheet_nets": [],
            "requirements": [
                {
                    "id": "auto_usb_c_usb_c_breakout",
                    "sheet": "USB C BREAKOUT",
                    "role": "power_input",
                    "family": "usb-c-power-sink",
                    "exact_part": "USB-C-5V-SINK",
                    "ports": {"gnd": "GND", "vbus": "VBUS"},
                }
            ],
            "recipe_selections": [
                {
                    "recipe": "usb-c-5v-sink@1",
                    "instance": "auto_usb_c_usb_c_breakout",
                    "sheets": {"power": "USB C BREAKOUT"},
                    "requirement_ids": ["auto_usb_c_usb_c_breakout"],
                }
            ],
        }
    )
    assert not check_every_block_has_sheet(fs, arch).ok
    assert not check_fs_connections_mapped(fs, arch).ok


def test_empty_pd_architecture_does_not_cover_committed_functions():
    # Reduced round4 gate inputs, not a modified historical live state.
    fs = _fs(
        FunctionalBlock(name="USB_C_INPUT", category="interface", purpose="USB input"),
        FunctionalBlock(name="PD_NEGOTIATION", category="process", purpose="PD controller"),
        FunctionalBlock(name="VOLTAGE_SELECT", category="sense", purpose="Selection switch"),
        FunctionalBlock(name="OUTPUT_POWER", category="power", purpose="Load connection"),
        connections=[
            BlockConnection(
                from_block="USB_C_INPUT", to_block="PD_NEGOTIATION", signal_type="digital"
            ),
            BlockConnection(from_block="USB_C_INPUT", to_block="OUTPUT_POWER", signal_type="power"),
        ],
    )
    arch = _arch(
        [
            Sheet(
                name="PD TRIGGER", stem="PD_TRIGGER", function="USB-C PD negotiation and power path"
            )
        ]
    )
    assert not check_every_block_has_sheet(fs, arch).ok
    assert not check_fs_connections_mapped(fs, arch).ok


def test_usb_declared_endpoints_require_net_values_on_recipe_and_model_owned_sheets():
    fs = _fs(
        FunctionalBlock(name="USB", category="interface", purpose="USB receptacle"),
        FunctionalBlock(name="HEADER", category="interface", purpose="Breakout header"),
        connections=[BlockConnection(from_block="USB", to_block="HEADER", signal_type="bus")],
    )
    net_names = ("VBUS", "GND", "CC1", "CC2", "SBU1", "SBU2", "D_P", "D_N")
    directions = {
        name.lower(): "power" if name == "VBUS" else "ground" if name == "GND" else "bidirectional"
        for name in net_names
    }
    arch = _arch(
        [
            Sheet(name="USB", stem="USB", function="USB connector"),
            Sheet(name="HEADER", stem="HEADER", function="Breakout header"),
        ],
        requirements=[
            CircuitRequirement(
                id="usb",
                sheet="USB",
                role="power_input",
                family="usb-c-power-sink",
                functional_blocks=["USB"],
                ports=directions,
            ),
            _requirement("header", "HEADER", "HEADER", ports=directions),
        ],
        inter_sheet_nets=[
            InterSheetNet(
                name=name,
                endpoints=[
                    SheetPin(sheet=sheet, direction="bidirectional") for sheet in ("USB", "HEADER")
                ],
            )
            for name in net_names
        ],
    )
    arch.recipe_selections = [
        RecipeSelection(
            recipe="usb-c-5v-sink@1",
            instance="usb",
            sheets={"power": "USB"},
            requirement_ids=["usb"],
            port_bindings={"gnd": "GND", "vbus": "VBUS"},
        )
    ]
    # Both functions are owned, but Round5's direction-valued bindings wire none
    # of the declared nets. Power and ground declarations are contracts, too.
    assert check_every_block_has_sheet(fs, arch).ok
    rejected = check_fs_connections_mapped(fs, arch)
    assert not rejected.ok
    for name in net_names:
        for sheet in ("USB", "HEADER"):
            assert any(
                repr(name) in item and f"sheet {sheet!r}" in item for item in rejected.offenders
            )

    arch.requirements[0].ports = {name.lower(): name for name in net_names}
    rejected = check_fs_connections_mapped(fs, arch)
    assert not rejected.ok
    assert all("sheet 'HEADER'" in item for item in rejected.offenders)

    # Multiple model-owned requirements may jointly implement the same sheet.
    arch.requirements[1].ports = {name.lower(): name for name in net_names[:4]}
    arch.requirements.append(
        _requirement(
            "header_signals",
            "HEADER",
            "HEADER",
            ports={name.lower(): name for name in net_names[4:]},
        )
    )
    assert check_fs_connections_mapped(fs, arch).ok
    arch.requirements[2].ports["d_p"] = "d_p"
    assert not check_fs_connections_mapped(fs, arch).ok


def test_direction_words_are_valid_net_names_when_explicitly_bound():
    fs = _fs(FunctionalBlock(name="IO", category="interface", purpose="IO"))
    arch = _arch(
        [
            Sheet(name="A", stem="A", function="Source"),
            Sheet(name="B", stem="B", function="Receiver"),
        ],
        requirements=[
            _requirement("a", "A", "IO", ports={"tx": "input", "local": "output"}),
            _requirement("b", "B", "IO", ports={"rx": "input"}),
        ],
        inter_sheet_nets=[
            InterSheetNet(
                name="input",
                endpoints=[
                    SheetPin(sheet="A", direction="output"),
                    SheetPin(sheet="B", direction="input"),
                ],
            )
        ],
    )
    assert check_fs_connections_mapped(fs, arch).ok


def _analog_crossing(net):
    return InterSheetNet(
        name=net, endpoints=[
            SheetPin(sheet="SOURCE", direction="output"),
            SheetPin(sheet="RECEIVER", direction="input"),
        ],
    )


def _external_analog_case(*, same_sheet=False):
    fs = _fs(
        FunctionalBlock(name="HEADER", category="interface", purpose="Accept external signal"),
        FunctionalBlock(name="BUFFER", category="process", purpose="Buffer external signal"),
        connections=[BlockConnection(from_block="HEADER", to_block="BUFFER", signal_type="analog")],
    )
    receiver = "SOURCE" if same_sheet else "RECEIVER"
    header = _requirement("header", "SOURCE", "HEADER", ports={"pin1": "SIGNAL", "pin2": "GND"})
    follower = CircuitRequirement(
        id="follower", sheet=receiver, role="analog_block", family="mcp6001-follower",
        exact_part="MCP6001T-I/OT", functional_blocks=["BUFFER"],
        ports={"input": "SIGNAL", "output": "BUFFERED", "feedback": "BUFFERED",
               "vdd": "+5V", "gnd": "GND"},
    )
    arch = _arch(
        [Sheet(name=name, stem=name, function=name) for name in dict.fromkeys(("SOURCE", receiver))],
        [] if same_sheet else [_analog_crossing("SIGNAL")],
        requirements=[header, follower],
    )
    arch.recipe_selections = [
        RecipeSelection(
            recipe="mcp6001-follower@1", instance="follower", sheets={"power": receiver},
            requirement_ids=["follower"], port_bindings=dict(follower.ports),
        )
    ]
    return fs, arch


@pytest.mark.parametrize("same_sheet", (False, True))
@pytest.mark.parametrize("explicit_source", (False, True))
def test_external_analog_ingress_accepts_follower_input(same_sheet, explicit_source):
    fs, arch = _external_analog_case(same_sheet=same_sheet)
    if explicit_source:
        arch.requirements[0].obligations.append(ExternalAnalogSourceObligation(
            kind="external_analog_source", original_obligation_id="external-input",
        ))
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok, result.offenders


@pytest.mark.parametrize("fault", (
    "output_only", "feedback_short", "missing_crossing", "power_rail", "reference_domain",
    "fake_contact", "unrelated_source", "unrelated_receiver", "same_sheet_unrelated_receiver",
))
def test_external_analog_ingress_rejects_false_witnesses(fault):
    fs, arch = _external_analog_case(same_sheet=fault == "same_sheet_unrelated_receiver")
    header, follower = arch.requirements
    selection, = arch.recipe_selections
    if fault == "output_only":
        header.ports["pin1"] = "BUFFERED"
        arch.inter_sheet_nets = [_analog_crossing("BUFFERED")]
    elif fault == "feedback_short":
        follower.ports.update(output="SIGNAL", feedback="SIGNAL")
        selection.port_bindings.update(output="SIGNAL", feedback="SIGNAL")
    elif fault == "missing_crossing":
        header.ports["pin2"] = "BUFFERED"
        arch.inter_sheet_nets = [_analog_crossing("BUFFERED")]
    elif fault == "power_rail":
        arch.rail_voltages["SIGNAL"] = 5
    elif fault == "reference_domain":
        arch.requirements.append(CircuitRequirement(
            id="reference", sheet="RECEIVER", role="analog_block", family="declared-analog",
            functional_blocks=["BUFFER"], ports={"reference": "SIGNAL"},
            declared_interface={"ports": [
                {"key": "reference", "direction": "input", "function": "Reference",
                 "reference_domain": "SIGNAL", "pin": "2"},
            ]},
        ))
    elif fault == "fake_contact":
        header.ports = {"input": "SIGNAL", "pin2": "GND"}
    else:
        witness, block = (header, "HEADER") if fault == "unrelated_source" else (follower, "BUFFER")
        witness.functional_blocks = ["OTHER"]
        fs.blocks.append(FunctionalBlock(name="OTHER", category="process", purpose="Unrelated"))
        arch.requirements.append(_requirement("other", witness.sheet, block, ports={"stub": "GND"}))
    result = check_fs_connections_mapped(fs, arch)
    assert not result.ok
    assert any("'HEADER'→'BUFFER' (analog) has no reviewed external analog ingress" in offender
               for offender in result.offenders)


def _conditioner(sensor_type="ambient-light"):
    sensor_net = "LOAD_RETURN" if sensor_type == "current-sense" else "ONBOARD_SENSOR"
    requirement = CircuitRequirement(
        id="conditioner", sheet="RECEIVER", role="analog_block", family="analog-conditioner",
        exact_part="MCP6002-I/SN", functional_blocks=["BUFFER"],
        parameters={"channel_count": 1, "sensor_type": sensor_type, "analog_rail_v": 5.0,
                    "trim": sensor_type == "ambient-light", "amplifier_exact_part": "MCP6002-I/SN"},
        ports={"vplus": "+5V", "vminus": "GND", "analog_out_1": "BUFFERED",
               "analog_out_return": "GND", "conditioned_1": "BUFFERED",
               "sensor_1_signal": sensor_net, "sensor_1_return": "GND"},
    )
    if sensor_type == "current-sense":
        requirement.ports.update(load_return_in_1=sensor_net, load_return_out_1="GND")
    return requirement


@pytest.mark.parametrize("other_port", ("analog_out_1", "sensor_1_signal"))
def test_external_analog_ingress_rejects_onboard_conditioner_with_upstream_revision(other_port):
    from kicraft.design.lowering import lower_requirement

    fs, arch = _external_analog_case()
    header = arch.requirements[0]
    conditioner = _conditioner()
    arch.requirements[1] = conditioner
    arch.recipe_selections.clear()
    # The otherwise real construction only exposes an output, and neither it
    # nor the compiler-wired on-board sensor node can witness an external input.
    assert lower_requirement(conditioner) is not None
    header.ports["pin1"] = conditioner.ports[other_port]
    arch.inter_sheet_nets = [_analog_crossing(header.ports["pin1"])]
    fs.connections.append(BlockConnection(from_block="BUFFER", to_block="HEADER", signal_type="analog"))
    result = check_fs_connections_mapped(fs, arch)
    assert not result.ok
    ingress, *other_offenders = result.offenders
    assert "'HEADER'→'BUFFER'" in ingress and "revise the upstream functional spec" in ingress
    if other_port == "sensor_1_signal":
        egress, = other_offenders
        assert "'BUFFER'→'HEADER' (analog)" in egress
    else:
        assert not other_offenders


def test_external_analog_ingress_accepts_allocated_adc_not_generic_gpio():
    from kicraft.design.recipes import apply_architecture_recipe_resolution

    fs, arch = _external_analog_case()
    arch.recipe_selections.clear()
    arch.power_nets = ["+3V3", "GND"]
    arch.rail_voltages = {"+3V3": 3.3, "GND": 0.0}
    arch.requirements[1] = CircuitRequirement(
        id="mcu", sheet="RECEIVER", role="mcu_core", family="stm32g0", exact_part="STM32G030K6T6",
        interfaces=["adc"], functional_blocks=["BUFFER"],
        ports={"vdd": "+3V3", "gnd": "GND", "adc_0": "SIGNAL"},
    )
    resolved = apply_architecture_recipe_resolution(arch, {"goal": "Digitize an external signal"})
    result = check_fs_connections_mapped(fs, resolved)
    assert result.ok, result.offenders
    for selection in resolved.recipe_selections:
        for allocation in selection.pin_allocations:
            if allocation.net == "SIGNAL":
                allocation.capability = "input"
    assert not check_fs_connections_mapped(fs, resolved).ok


def test_external_analog_ingress_accepts_a_declared_signal_input_not_just_a_port_name():
    fs, arch = _external_analog_case()
    arch.recipe_selections.clear()
    requirement = arch.requirements[1] = CircuitRequirement(
        id="receiver", sheet="RECEIVER", role="analog_block", family="declared-analog",
        functional_blocks=["BUFFER"], ports={"input": "SIGNAL"},
        declared_interface={"ports": [
            {"key": "input", "direction": "input", "function": "Analog signal input", "pin": "3"},
        ]},
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok, result.offenders
    requirement.declared_interface = None
    assert not check_fs_connections_mapped(fs, arch).ok


def test_external_analog_ingress_preserves_passive_rc_input():
    fs, arch = _external_analog_case()
    arch.recipe_selections.clear()
    arch.requirements[0] = CircuitRequirement(
        id="bnc", sheet="SOURCE", role="connector", family="bnc-connector",
        functional_blocks=["HEADER"], ports={"signal": "SIGNAL", "gnd": "GND"},
    )
    arch.requirements[1] = CircuitRequirement(
        id="filter", sheet="RECEIVER", role="analog_block", family="rc-lowpass",
        functional_blocks=["BUFFER"], ports={"input": "SIGNAL", "output": "FILTERED", "gnd": "GND"},
        parameters={"resistance_ohm": 10_000, "cutoff_hz": 1591.5},
    )
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok, result.offenders


def test_external_analog_ingress_allows_passive_current_sense_shunt_contact():
    fs, arch = _external_analog_case()
    arch.recipe_selections.clear()
    arch.requirements[0].ports["pin1"] = "LOAD_RETURN"
    arch.requirements[1] = _conditioner("current-sense")
    arch.inter_sheet_nets = [InterSheetNet(name="LOAD_RETURN", endpoints=[
        SheetPin(sheet="SOURCE", direction="passive"),
        SheetPin(sheet="RECEIVER", direction="passive"),
    ])]
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok, result.offenders


def _current_sense_output_case(*, channels=1, same_sheet=False):
    source, destination = "CURRENT_SENSE_CHANNEL", "OUTPUT_HEADER"
    fs = _fs(
        FunctionalBlock(name=source, category="process", purpose="Measure load current"),
        FunctionalBlock(name=destination, category="interface", purpose="Expose analog outputs"),
        connections=[BlockConnection(from_block=source, to_block=destination, signal_type="analog")],
    )
    conditioner = _conditioner("current-sense")
    conditioner.sheet = "SOURCE"
    conditioner.exact_part = "LM358DR"
    conditioner.functional_blocks = [source]
    conditioner.parameters.update(channel_count=channels, amplifier_exact_part="LM358DR")
    load_pins = {}
    output_pins = {}
    for channel in range(1, channels + 1):
        load_net, output_net = f"LOAD_{channel}", f"SENSE_{channel}"
        load_pins[f"pin{channel}"] = load_net
        output_pins[f"pin{channel}"] = output_net
        conditioner.ports.update({
            f"load_return_in_{channel}": load_net,
            f"load_return_out_{channel}": "GND",
            f"sensor_{channel}_signal": load_net,
            f"sensor_{channel}_return": "GND",
            f"analog_out_{channel}": output_net,
            f"conditioned_{channel}": output_net,
        })
    load = _requirement("load", "SOURCE", source, ports=load_pins)
    sheet = "SOURCE" if same_sheet else "RECEIVER"
    header = _requirement("output", sheet, destination, ports={**output_pins, "pin6": "GND"})
    arch = _arch(
        [Sheet(name=name, stem=name, function=name) for name in dict.fromkeys(("SOURCE", sheet))],
        [] if same_sheet else [
            InterSheetNet(name=net, endpoints=[
                SheetPin(sheet="SOURCE", direction="output"),
                SheetPin(sheet=sheet, direction="bidirectional"),
            ])
            for net in output_pins.values()
        ],
        requirements=[conditioner, load, header],
    )
    return fs, arch


@pytest.mark.parametrize(("same_sheet", "declared"), [(False, False), (True, False), (False, True)])
def test_current_sense_output_reaches_six_pin_header(same_sheet, declared):
    fs, arch = _current_sense_output_case(channels=4, same_sheet=same_sheet)
    if declared:
        arch.requirements[-1].declared_interface = DeclaredInterfaceClaim(ports=[
            {"key": f"pin{n}", "direction": "output", "function": "Analog output", "pin": str(n)}
            for n in range(1, 5)
        ])
    result = check_fs_connections_mapped(fs, arch)
    assert result.ok, result.offenders


@pytest.mark.parametrize("fault", (
    "missing_crossing", "wrong_net_crossing", "wrong_sheet_crossing", "fake_contact",
    "unrelated_source", "unrelated_destination", "shunt_not_output", "rail_short", "two_drivers",
    "declared_input", "external_source_destination", "external_source_on_net",
))
def test_current_sense_output_rejects_false_witnesses(fault):
    fs, arch = _current_sense_output_case()
    conditioner, load, header = arch.requirements
    signal = "SENSE_1"
    if fault == "missing_crossing":
        arch.inter_sheet_nets.clear()
    elif fault == "wrong_net_crossing":
        arch.inter_sheet_nets = [_analog_crossing("GND")]
    elif fault == "wrong_sheet_crossing":
        arch.sheets.append(Sheet(name="OTHER", stem="OTHER", function="Unrelated sheet"))
        arch.requirements.append(_requirement("other_header", "OTHER", "OUTPUT_HEADER",
                                              ports={"signal": signal, "pin2": "GND"}))
        arch.inter_sheet_nets[0].endpoints[-1].sheet = "OTHER"
    elif fault == "fake_contact":
        header.ports["signal"] = header.ports.pop("pin1")
    elif fault == "unrelated_source":
        fs.blocks.append(FunctionalBlock(name="OTHER", category="process", purpose="Unrelated"))
        conditioner.functional_blocks = ["OTHER"]
    elif fault == "unrelated_destination":
        fs.blocks.append(FunctionalBlock(name="OTHER", category="interface", purpose="Unrelated"))
        header.functional_blocks = ["OTHER"]
        arch.requirements.append(_requirement("other_header", header.sheet, "OUTPUT_HEADER",
                                              ports={"pin1": "GND", "pin2": "NC"}))
    elif fault == "shunt_not_output":
        header.ports["pin1"] = load.ports["pin1"]
        arch.inter_sheet_nets = [_analog_crossing(load.ports["pin1"])]
    elif fault == "rail_short":
        arch.rail_voltages[signal] = 3.3
    elif fault == "two_drivers":
        second = conditioner.model_copy(update={
            "id": "second",
            "ports": {**conditioner.ports, "load_return_in_1": "SECOND_LOAD",
                      "sensor_1_signal": "SECOND_LOAD"},
        })
        arch.requirements.append(second)
    elif fault == "declared_input":
        header.declared_interface = DeclaredInterfaceClaim(ports=[
            {"key": "pin1", "direction": "input", "function": "Off-board signal input", "pin": "1"},
        ])
    else:
        external = header
        if fault == "external_source_on_net":
            fs.blocks.append(FunctionalBlock(name="OTHER", category="interface", purpose="External sensor"))
            external = _requirement("external", "SOURCE", "OTHER",
                                    ports={"pin1": signal, "pin2": "GND"})
            arch.requirements.append(external)
        external.obligations.append(ExternalAnalogSourceObligation(
            kind="external_analog_source", original_obligation_id="external-input",
        ))
    result = check_fs_connections_mapped(fs, arch)
    assert not result.ok
    assert any("'CURRENT_SENSE_CHANNEL'→'OUTPUT_HEADER' (analog)" in offender
               for offender in result.offenders)


def test_explicit_source_owner_cannot_substitute_its_current_sense_output():
    fs, arch = _current_sense_output_case()
    _, load, _ = arch.requirements
    load.obligations = [ExternalAnalogSourceObligation(
        kind="external_analog_source", original_obligation_id="external-input",
    )]
    result = check_fs_connections_mapped(fs, arch)
    assert not result.ok
    assert any("'CURRENT_SENSE_CHANNEL'→'OUTPUT_HEADER' (analog)" in offender
               for offender in result.offenders)


def _measurement_case():
    obligations = [
        {"kind": "quantitative", "original_obligation_id": "width",
         "quantity": "board width", "unit": "mm", "relation": "maximum", "value": 100},
        {"kind": "quantitative", "original_obligation_id": "height",
         "quantity": "board height", "unit": "mm", "relation": "maximum", "value": 100},
        {"kind": "quantitative", "original_obligation_id": "layers",
         "quantity": "copper layers", "unit": "layers", "relation": "equal", "value": 4},
        {"kind": "physical", "original_obligation_id": "usb",
         "component_class": "usb-c-connector"},
        {"kind": "physical", "original_obligation_id": "terminal",
         "component_class": "screw-terminal"},
        {"kind": "quantity", "original_obligation_id": "terminal_count",
         "subject": "screw-terminal", "minimum": 2},
    ]
    fs = {"blocks": [{"name": "BOARD_OUTLINE", "obligation_ids": ["width", "height", "layers"]}],
          "connections": []}
    payload = {
        "sheets": [{"name": "OUTLINE", "stem": "OUTLINE", "role": "other",
                    "function": "board dimensions"}],
        "requirements": [{"id": "outline", "sheet": "OUTLINE", "role": "connector",
                          "family": "pin-header", "parameters": {"rows": 1, "gender": "female"},
                          "functional_blocks": ["BOARD_OUTLINE"]}],
        "signals": [], "power": {"rails": {}}, "obligations": obligations,
    }
    return payload, {"obligations": obligations}, fs


def test_board_measurement_placeholder_pruning_preserves_obligations():
    from copy import deepcopy

    from kicraft.design.board_measurements import prune_board_measurement_requirements

    payload, intent, fs = _measurement_case()
    obligations = deepcopy(payload["obligations"])
    prune_board_measurement_requirements(payload, intent=intent, functional_spec=fs)
    assert payload["requirements"] == []
    assert payload["sheets"] == []
    assert payload["obligations"] == obligations
    prune_board_measurement_requirements(payload, intent=intent, functional_spec=fs)
    assert payload["requirements"] == []


def test_board_measurement_pruning_retains_physical_or_ambiguous_candidates():
    from copy import deepcopy

    from kicraft.design.board_measurements import prune_board_measurement_requirements

    for change in (
        lambda p, i, f: p["requirements"][0].update(exact_part="some-part"),
        lambda p, i, f: p["requirements"][0].update(supply="+3V3"),
        lambda p, i, f: p["requirements"][0].update(interfaces=["i2c"]),
        lambda p, i, f: p["requirements"][0].update(programming="swd"),
        lambda p, i, f: p["signals"].append({"from": "outline.pin1", "to": "mcu.gpio1"}),
        lambda p, i, f: p["power"]["rails"].update(VIN={"from": "outline.pin1"}),
        lambda p, i, f: i["obligations"].append(
            {"kind": "physical", "original_obligation_id": "header", "component_class": "pin-header"}
        ),
        lambda p, i, f: f["blocks"][0]["obligation_ids"].append("missing"),
        lambda p, i, f: f["blocks"][0]["obligation_ids"].append("usb"),
        lambda p, i, f: f["connections"].append({"from_block": "BOARD_OUTLINE", "to_block": "MCU"}),
        lambda p, i, f: p["requirements"].append(deepcopy(p["requirements"][0])),
    ):
        payload, intent, fs = _measurement_case()
        change(payload, intent, fs)
        before = deepcopy(payload)
        prune_board_measurement_requirements(payload, intent=intent, functional_spec=fs)
        assert payload == before


def test_board_measurement_pruning_keeps_replicated_sheet():
    from kicraft.design.board_measurements import prune_board_measurement_requirements

    payload, intent, fs = _measurement_case()
    payload["sheets"][0].update(replication_group="copy", replication_instance=1)
    prune_board_measurement_requirements(payload, intent=intent, functional_spec=fs)
    assert not payload["requirements"]
    assert len(payload["sheets"]) == 1


def test_board_measurement_block_requires_unique_resolved_board_facts():
    from kicraft.design.models import board_measurement_block

    payload, _, fs = _measurement_case()
    block = fs["blocks"][0]
    rows = payload["obligations"]
    assert board_measurement_block(block, rows)
    assert not board_measurement_block({"obligation_ids": []}, rows)
    assert not board_measurement_block({"obligation_ids": ["width", "width"]}, rows)
    assert not board_measurement_block({"obligation_ids": ["missing"]}, rows)
    assert not board_measurement_block(block, [*rows, rows[0]])
    for quantity, unit in (("component count", "count"), ("connector pitch", "mm"),
                           ("mounting holes", "count"), ("board voltage", "V")):
        row = {"kind": "quantitative", "original_obligation_id": "other",
               "quantity": quantity, "unit": unit}
        assert not board_measurement_block({"obligation_ids": ["other"]}, [row])
