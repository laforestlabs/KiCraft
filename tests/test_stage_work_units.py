import json

from dataclasses import FrozenInstanceError

import pytest

from kicraft.server.stage_work_units import (
    StageDraftStore,
    StageWorkUnit,
    WorkUnitValidationError,
    aggregate_stage_work_units,
    deterministic_bom_candidate,
    deterministic_wiring_candidate,
    merge_bom_units,
    merge_wiring_units,
    plan_stage_work_units,
    probe_architecture_construction,
    resolve_units,
    route_work_unit_ids,
    stage_draft_fingerprint,
    unit_candidate_fingerprint,
    validate_unit_candidate,
)
from kicraft.design.models import StageDiagnostic, USBContext
from kicraft.server.stage_contracts import BomComponentGroup


def test_bom_group_contract_rejects_unqualified_footprint():
    payload = _group("pd_controller", "A", prefix="U")
    payload["footprint"] = "QFN-32-1EP_5x5mm_P0.5mm_EP3.1x3.1mm"

    with pytest.raises(ValueError, match="footprint"):
        BomComponentGroup.model_validate(payload)


def _state(parts=None):
    return {
        "architecture": {
            "sheets": [{"name": "A"}, {"name": "B"}],
            "recipe_selections": [],
            "power_nets": [],
            "inter_sheet_nets": [],
        },
        "bom": {"parts": parts or []},
    }


def _pinout(count):
    return {"pins": [{"number": str(index)} for index in range(1, count + 1)]}


def _group(group_id, sheet, prefix="R", quantity=1):
    return {
        "id": group_id,
        "reference_prefix": prefix,
        "quantity": quantity,
        "value": "1k",
        "symbol": "Device:R",
        "footprint": "Resistor_SMD:R_0603_1608Metric",
        "sheet": sheet,
    }



def test_bom_unit_resolves_curated_bundle_from_prefixed_mpn():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("trim_pot", "A", prefix="RV"),
                "value": "100k trimmer",
                "mpn": "Bourns 3296W-1-103LF",
                "symbol": "Potentiometer:Potentiometer",
                "footprint": "Potentiometer_SMD:Potentiometer_Bourns_3314J_Vertical",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, _state(), {})

    assert validated["groups"][0]["symbol"] == "trim-pot-3296w-10k:3296W-1-103LF"
    assert validated["groups"][0]["footprint"] == "trim-pot-3296w-10k:RES-ADJ-TH_3296W"


def test_bom_unit_normalizes_known_legacy_potentiometer_symbol():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("trim_pot", "A", prefix="RV"),
                "mpn": "Bourns 3314J-1-104E",
                "symbol": "Potentiometer:Potentiometer_Bourns_3314J",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, _state(), {})

    assert validated["groups"][0]["symbol"] == "trim-pot-3296w-10k:3296W-1-103LF"
    assert validated["groups"][0]["footprint"] == "trim-pot-3296w-10k:RES-ADJ-TH_3296W"
    assert validated["groups"][0]["mpn"] == "3296W-1-103LF"


def test_bom_unit_normalizes_invented_standard_connector_libraries():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("fpc_connector", "A", prefix="J"),
                "value": "FFC_CONNECTOR_24P_0.5MM",
                "symbol": "FPC_24PIN_0.5MM_SMT:FFC_CONNECTOR_24P_0.5MM",
                "footprint": "FPC_24PIN_0.5MM_SMT:FFC_CONNECTOR_24P_0.5MM",
            },
            {
                **_group("header_1x24", "A", prefix="J"),
                "value": "HEADER_1X24_2.54MM",
                "symbol": "HEADER_1X24_2.54MM:HEADER_1X24_2.54MM",
                "footprint": "HEADER_1X24_2.54MM:HEADER_1X24_2.54MM",
            },
        ]
    }

    validated = validate_unit_candidate(unit, payload, _state(), {})

    assert [(group["symbol"], group["footprint"]) for group in validated["groups"]] == [
        (
            "Connector_Generic:Conn_01x24",
            "Connector_FFC-FPC:Hirose_FH12-24S-0.5SH_1x24-1MP_P0.50mm_Horizontal",
        ),
        (
            "Connector_Generic:Conn_01x24",
            "Connector_PinHeader_2.54mm:PinHeader_1x24_P2.54mm_Vertical",
        ),
    ]


def test_empty_standard_connector_sheets_lower_deterministically():
    state = _state()
    state["architecture"]["sheets"] = [
        {
            "name": "FPC CONNECTOR",
            "function": "24-pin 0.5mm-pitch FPC/FFC connector for external cable",
        },
        {
            "name": "HEADER",
            "function": "0.1-inch header row exposing all 24 signals",
        },
    ]

    fpc = validate_unit_candidate(
        StageWorkUnit("bom-s000", "bom", "FPC CONNECTOR"),
        {"groups": []},
        state,
        {},
    )
    header = validate_unit_candidate(
        StageWorkUnit("bom-s001", "bom", "HEADER"),
        {"groups": []},
        state,
        {},
    )

    assert fpc["groups"][0]["footprint"] == (
        "Connector_FFC-FPC:Hirose_FH12-24S-0.5SH_1x24-1MP_P0.50mm_Horizontal"
    )
    assert header["groups"][0]["footprint"] == (
        "Connector_PinHeader_2.54mm:PinHeader_1x24_P2.54mm_Vertical"
    )


@pytest.mark.parametrize(
    ("function", "expected_ids"),
    [
        (
            "USB-C receptacle with CC pull-downs, providing 5V VBUS and GND",
            {"connector", "cc_pulldown"},
        ),
        (
            "USB-C connector with ESD protection and VBUS detection",
            {"connector", "cc_pulldown", "esd", "usb_series", "vbus_clamp_bypass"},
        ),
    ],
)
def test_empty_usb_c_sheets_lower_to_standard_recipe_parts(function, expected_ids):
    state = _state()
    state["architecture"]["sheets"] = [{"name": "USB INPUT", "function": function}]

    candidate = validate_unit_candidate(
        StageWorkUnit("bom-s000", "bom", "USB INPUT"),
        {"groups": []},
        state,
        {},
    )

    assert {group["id"] for group in candidate["groups"]} == expected_ids
    assert all(group["sheet"] == "USB INPUT" for group in candidate["groups"])


def test_usb_signal_header_is_not_replaced_with_a_receptacle():
    state = _state()
    state["architecture"]["sheets"] = [
        {
            "name": "HEADER BREAKOUT",
            "function": "24-pin header exposing USB-C connector signals and VBUS",
        }
    ]

    candidate = validate_unit_candidate(
        StageWorkUnit("bom-s000", "bom", "HEADER BREAKOUT"),
        {"groups": []},
        state,
        {},
    )

    assert [(group["symbol"], group["footprint"]) for group in candidate["groups"]] == [
        (
            "Connector_Generic:Conn_01x24",
            "Connector_PinHeader_2.54mm:PinHeader_1x24_P2.54mm_Vertical",
        )
    ]


def test_standard_power_terminal_resolves_installed_identity(tmp_path):
    from kicraft.server.stage_work_units import _bom_unit_identity_defects

    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "POWER INPUT", "function": "Two-pin power input terminal"}
    ]
    candidate = deterministic_bom_candidate(StageWorkUnit("bom-s000", "bom", "POWER INPUT"), state)
    groups = [BomComponentGroup.model_validate(group) for group in candidate["groups"]]

    assert _bom_unit_identity_defects(groups, tmp_path) == {
        "unresolved-footprint": [],
        "unresolved-symbol": [],
        "symbol-footprint-pad-mismatch": [],
    }


def test_selectable_usb_pd_trigger_stays_model_owned():
    state = _state()
    state["architecture"]["sheets"] = [
        {
            "name": "PD",
            "function": "USB-C PD trigger with switch-selectable output voltage",
        }
    ]

    candidate = deterministic_bom_candidate(
        StageWorkUnit("bom-s000", "bom", "PD"),
        state,
    )

    assert candidate is None


def test_typed_pd_power_input_is_not_captured_by_connector_sheet_lowerer():
    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "PD", "function": "USB-C receptacle and power interface"}
    ]
    state["architecture"]["requirements"] = [
        {
            "id": "power_controller",
            "sheet": "PD",
            "role": "power_input",
            "family": "usb-pd-trigger",
            "parameters": {"supported_voltages": "9V,12V,20V"},
            "ports": {"cc1": "CC1", "cc2": "CC2", "vbus_out": "VBUS"},
        }
    ]

    (unit,) = plan_stage_work_units("bom", state, {})

    assert unit.requirement_ids == ("power_controller",)
    assert deterministic_bom_candidate(unit, state) is None


def test_mcu_sheet_cannot_be_replaced_by_ancillary_ldo():
    state = _state()
    state["architecture"]["sheets"] = [
        {
            "name": "CORE",
            "function": "Module with integrated MCU, USB transceiver, and 3.3V LDO regulator.",
        }
    ]

    (unit,) = plan_stage_work_units("bom", state, {})

    assert deterministic_bom_candidate(unit, state) is None


def test_typed_mcu_cannot_be_replaced_by_ancillary_ldo_without_prose_hint():
    from kicraft.design.models import CircuitRequirement

    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "CORE", "function": "Processing module with integrated 3.3V LDO regulator"}
    ]
    state["architecture"]["requirements"] = [
        CircuitRequirement(
            id="processing", sheet="CORE", role="mcu_core", family="custom-processing-module"
        ).model_dump(mode="json")
    ]
    (unit,) = plan_stage_work_units("bom", state, {})

    assert deterministic_bom_candidate(unit, state) is None
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": [_group("ldo_caps", "CORE")]}, state, {})
    assert caught.value.defects["missing-requirement-implementation"] == ["processing"]


@pytest.mark.parametrize(
    ("function", "expected_id"),
    [
        ("Per-port current limiting power switch with overcurrent flag", "current_limit_switch"),
        ("Status LEDs for power present and overcurrent indication", "status_led"),
        ("Two-pin external +3V3 and GND power input", "power_input"),
    ],
)
def test_common_standalone_sheets_lower_deterministically(function, expected_id):
    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": function}]

    candidate = validate_unit_candidate(
        StageWorkUnit("bom-s000", "bom", "A"),
        {"groups": []},
        state,
        {},
    )

    assert expected_id in {group["id"] for group in candidate["groups"]}


def test_standard_connectors_wire_from_ordered_sheet_interfaces():
    state = _state([{"ref": "J1", "sheet": "A", "symbol": "Connector_Generic:Conn_01x03"}])
    state["architecture"]["inter_sheet_nets"] = [
        {
            "name": name,
            "endpoints": [
                {"sheet": "A", "direction": "passive"},
                {"sheet": "B", "direction": "passive"},
            ],
        }
        for name in ("SIG1", "SIG2", "SIG3")
    ]
    state["bom"]["parts"][0]["resolution_source"] = "lowerer"
    unit = StageWorkUnit(
        "wiring-u000",
        "wiring",
        "A",
        ("J1",),
        (("J1", "1"), ("J1", "2"), ("J1", "3")),
    )

    candidate = deterministic_wiring_candidate(
        unit,
        state,
        {"symbol_pinouts": {"J1": _pinout(3)}},
    )

    assert [row["net"] for row in candidate["pins"]] == ["SIG1", "SIG2", "SIG3"]


def test_bnc_wiring_grounds_every_shell_pin():
    state = _state([{"ref": "J1", "sheet": "A", "symbol": "bnc-pcb-jack:KH-BNC50-3511"}])
    state["architecture"]["power_nets"] = ["GND"]
    state["architecture"]["inter_sheet_nets"] = [
        {
            "name": name,
            "endpoints": [
                {"sheet": "A", "direction": "passive"},
                {"sheet": "B", "direction": "passive"},
            ],
        }
        for name in ("SIG", "GND")
    ]
    state["bom"]["parts"][0]["resolution_source"] = "lowerer"
    unit = StageWorkUnit(
        "wiring-u000",
        "wiring",
        "A",
        ("J1",),
        tuple(("J1", str(pin)) for pin in range(1, 5)),
    )

    candidate = deterministic_wiring_candidate(
        unit,
        state,
        {"symbol_pinouts": {"J1": _pinout(4)}},
    )

    assert [row["net"] for row in candidate["pins"]] == ["SIG", "GND", "GND", "GND"]


def test_combined_fpc_header_sheet_wires_matching_internal_signals():
    state = _state([{"ref": "J1", "sheet": "A", "symbol": "Connector_Generic:Conn_01x03"}])
    state["architecture"]["sheets"] = [{"name": "A", "function": "FPC breakout to matching header"}]
    state["bom"]["parts"][0]["resolution_source"] = "lowerer"
    unit = StageWorkUnit(
        "wiring-u000",
        "wiring",
        "A",
        ("J1",),
        (("J1", "1"), ("J1", "2"), ("J1", "3")),
    )

    candidate = deterministic_wiring_candidate(
        unit,
        state,
        {"symbol_pinouts": {"J1": _pinout(3)}},
    )

    assert [row["net"] for row in candidate["pins"]] == ["SIG1", "SIG2", "SIG3"]


def test_bom_connector_unit_discards_sibling_circuit_groups():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "input_connector",
            "sheet": "A",
            "role": "connector",
            "family": "bnc_connector",
        },
        {
            "id": "filter",
            "sheet": "A",
            "role": "analog_block",
            "family": "rc_filter",
        },
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("input_connector",),
        owned_roles=("connector",),
    )
    payload = {
        "groups": [
            _group("input", "A", prefix="J"),
            _group("filter_resistor", "A"),
            _group("filter_capacitor", "A", prefix="C"),
        ]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert [group["id"] for group in validated["groups"]] == ["input"]




def test_units_are_immutable_and_bom_follows_architecture_order():
    units = plan_stage_work_units("bom", _state(), {})
    assert [(unit.unit_id, unit.sheet) for unit in units] == [
        ("bom-s000", "A"),
        ("bom-s001", "B"),
    ]
    with pytest.raises(FrozenInstanceError):
        units[0].sheet = "B"


def test_wiring_packs_complete_refs_at_256_pin_boundary():
    parts = [
        {"ref": "U1", "sheet": "A", "symbol": "X:U"},
        {"ref": "U2", "sheet": "A", "symbol": "X:U"},
        {"ref": "R1", "sheet": "A", "symbol": "X:R"},
    ]
    units = plan_stage_work_units(
        "wiring",
        _state(parts),
        {"symbol_pinouts": {"U1": _pinout(128), "U2": _pinout(128), "R1": _pinout(1)}},
    )
    assert [len(unit.expected_pins) for unit in units] == [256, 1]
    assert units[0].refs == ("U1", "U2")
    assert units[1].refs == ("R1",)


def test_wiring_slices_only_an_oversized_ref():
    parts = [
        {"ref": "U1", "sheet": "A", "symbol": "X:U"},
        {"ref": "R1", "sheet": "A", "symbol": "X:R"},
    ]
    units = plan_stage_work_units(
        "wiring",
        _state(parts),
        {"symbol_pinouts": {"U1": _pinout(300), "R1": _pinout(2)}},
    )
    assert [len(unit.expected_pins) for unit in units] == [256, 44, 2]
    assert units[0].refs == units[1].refs == ("U1",)
    assert units[2].refs == ("R1",)


def test_recipe_connected_and_no_connect_pins_are_excluded():
    parts = [{"ref": "U1", "sheet": "A", "symbol": "X:U"}]
    units = plan_stage_work_units(
        "wiring",
        _state(parts),
        {
            "symbol_pinouts": {"U1": _pinout(4)},
            "locked_pin_assignments": [{"ref": "U1", "pin": "1", "net": "GND"}],
            "locked_no_connect_pins": [{"ref": "U1", "pin": "4"}],
        },
    )
    assert units[0].expected_pins == (("U1", "2"), ("U1", "3"))


def test_bom_validation_aggregates_all_owned_defect_classes():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    group = _group("r", "B")
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {"groups": [group, group], "arrays": [{"group_id": "missing"}]},
            _state(),
            {},
        )
    defects = caught.value.defects
    assert defects["wrong-sheet"] == ["r:B", "r:B"]
    assert defects["duplicate-group"] == ["r"]
    assert defects["bad-array-reference"] == ["missing"]


def test_bom_validation_rejects_an_unpopulated_nonrecipe_sheet():
    unit = StageWorkUnit("bom-s000", "bom", "A")

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": [], "arrays": []}, _state(), {})

    assert caught.value.defects["empty-sheet"] == ["A"]


def test_wiring_validation_reports_exact_coverage_and_ownership_defects():
    state = _state([{"ref": "U1", "sheet": "A", "symbol": "X:U"}])
    extras = {
        "symbol_pinouts": {"U1": _pinout(3)},
        "locked_pin_assignments": [{"ref": "U1", "pin": "1", "net": "GND"}],
    }
    unit = StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"), ("U1", "2")))
    payload = {
        "pins": [
            {"ref": "U1", "pin": "1", "net": "A"},
            {"ref": "U1", "pin": "1", "net": "B"},
            {"ref": "U1", "pin": "9", "net": "C"},
            {"ref": "X1", "pin": "1", "no_connect": True},
        ]
    }
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, payload, state, extras)
    defects = caught.value.defects
    assert defects["duplicate"] == ["U1.1"]
    assert defects["missing"] == ["U1.2"]
    assert defects["unexpected"] == ["U1.9", "X1.1"]
    assert defects["unknown-ref"] == ["X1"]
    assert defects["unknown-pin"] == ["U1.9"]
    assert defects["recipe-owned"] == ["U1.1"]


def test_bom_merge_rewrites_ids_arrays_and_stably_deduplicates():
    state = _state()
    units = plan_stage_work_units("bom", state, {})
    candidates = {
        "bom-s000": {
            "groups": [_group("res", "A")],
            "arrays": [{"group_id": "res", "pattern": "grid", "rows": 1, "cols": 1}],
            "assumptions": ["shared (defaulted)"],
            "substitutions": [],
        },
        "bom-s001": {
            "groups": [_group("res", "B")],
            "arrays": [],
            "assumptions": ["shared (defaulted)"],
            "substitutions": [],
        },
    }
    merged, refs, lowering, trusted_groups, _ = merge_bom_units(units, candidates, state)
    assert [group["id"] for group in merged["groups"]] == ["s000_res", "s001_res"]
    assert merged["arrays"][0]["group_id"] == "s000_res"
    assert merged["assumptions"] == ["shared (defaulted)"]
    assert trusted_groups == frozenset()
    assert refs == {"R1": "bom-s000", "R2": "bom-s001"}
    assert lowering == {}


def test_wiring_merge_orders_pins_and_routes_exact_offenders():
    units = (
        StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"),)),
        StageWorkUnit("wiring-u001", "wiring", "B", ("U10",), (("U10", "1"),)),
    )
    candidates = {
        "wiring-u000": {"pins": [{"ref": "U1", "pin": "1", "net": "A"}]},
        "wiring-u001": {"pins": [{"ref": "U10", "pin": "1", "net": "B"}]},
    }

    merged, pins, refs = merge_wiring_units(units, candidates)
    assert [row["ref"] for row in merged["pins"]] == ["U1", "U10"]
    assert route_work_unit_ids(
        {"offenders": ["U10.1"]}, units, pin_to_unit=pins, ref_to_unit_ids=refs
    ) == ("wiring-u001",)
    assert route_work_unit_ids({"errors": ["unscoped"]}, units) == (
        "wiring-u000",
        "wiring-u001",
    )


def test_route_work_unit_ids_matches_sheet_case_insensitively():
    units = (
        StageWorkUnit("bom-s000", "bom", "AMPLIFIER INPUT"),
        StageWorkUnit("bom-s001", "bom", "HIGH PASS FILTER"),
    )
    # Semantic diagnostics lowercase evidence; the sheet name is schema-forced
    # uppercase. The owning unit must still be targeted, not the fallback set.
    evidence = [
        {"message": "no active amplifier on its input sheet", "evidence": ["amplifier input"]}
    ]
    assert route_work_unit_ids(evidence, units) == ("bom-s000",)


def test_exact_pin_offender_routes_only_its_slice_of_an_oversized_ref():
    units = (
        StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"),)),
        StageWorkUnit("wiring-u001", "wiring", "A", ("U1",), (("U1", "299"),)),
    )
    candidates = {
        "wiring-u000": {"pins": [{"ref": "U1", "pin": "1", "net": "A"}]},
        "wiring-u001": {"pins": [{"ref": "U1", "pin": "299", "net": "B"}]},
    }
    _merged, pins, refs = merge_wiring_units(units, candidates)

    assert route_work_unit_ids(
        {"offenders": ["U1.299"]},
        units,
        pin_to_unit=pins,
        ref_to_unit_ids=refs,
    ) == ("wiring-u001",)


def test_overlapping_wiring_ownership_is_rejected():
    units = (
        StageWorkUnit("a", "wiring", "A", ("U1",), (("U1", "1"),)),
        StageWorkUnit("b", "wiring", "A", ("U1",), (("U1", "1"),)),
    )
    candidates = {
        unit.unit_id: {"pins": [{"ref": "U1", "pin": "1", "net": unit.unit_id}]} for unit in units
    }
    with pytest.raises(ValueError, match="overlapping wiring ownership"):
        merge_wiring_units(units, candidates)


def test_checkpoint_resume_invalidation_and_corruption(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text("{}")
    units = (StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"),)),)
    candidate = {"wiring-u000": {"pins": [{"ref": "U1", "pin": "1", "net": "A"}]}}
    fingerprint = stage_draft_fingerprint(
        stage="wiring",
        brief="brief",
        prompt_state={"upstream": 1},
        answers=None,
        instruction=None,
        stage_spec_sha256="spec",
        response_contract_names=("v3",),
        units=units,
        extras={"pinouts": 1},
    )
    store = StageDraftStore(state_path, "wiring")
    store.save(fingerprint, units, candidate)
    assert store.load(fingerprint, units) == candidate
    assert store.load("changed", units) == {}
    store.path.write_text("{broken")
    assert store.load(fingerprint, units) == {}


def test_replacing_one_candidate_preserves_unaffected_unit():
    units = (
        StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"),)),
        StageWorkUnit("wiring-u001", "wiring", "B", ("R1",), (("R1", "1"),)),
    )
    candidates = {
        "wiring-u000": {"pins": [{"ref": "U1", "pin": "1", "net": "OLD"}]},
        "wiring-u001": {"pins": [{"ref": "R1", "pin": "1", "net": "STABLE"}]},
    }
    first, _, _ = merge_wiring_units(units, candidates)
    candidates["wiring-u000"] = {"pins": [{"ref": "U1", "pin": "1", "net": "NEW"}]}
    second, _, _ = merge_wiring_units(units, candidates)
    assert (
        first["pins"][1]
        == second["pins"][1]
        == {
            "ref": "R1",
            "pin": "1",
            "net": "STABLE",
        }
    )


def test_recipe_complete_requirement_omits_bom_work_unit():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "mcu_core",
            "sheet": "A",
            "role": "mcu_core",
            "family": "esp32-s3-module",
        }
    ]
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "esp32-s3-mini-1-minimal@2",
            "instance": "mcu_core",
            "sheets": {"mcu": "A"},
            "requirement_ids": ["mcu_core"],
        }
    ]
    units = plan_stage_work_units("bom", state, {})
    assert all("mcu_core" not in unit.requirement_ids for unit in units)
    assert [unit.sheet for unit in units] == ["B"]


def test_recipe_part_role_does_not_own_an_unselected_requirement():
    state = _state()
    state["architecture"]["requirements"] = [
        {"id": "mcu", "sheet": "A", "role": "mcu_core", "family": "rp2040"},
        {"id": "xtal", "sheet": "A", "role": "analog_block", "family": "crystal"},
    ]
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "rp2040-minimal@4",
            "instance": "mcu",
            "sheets": {"mcu": "A", "io": "A"},
            "requirement_ids": ["mcu"],
        }
    ]

    units = plan_stage_work_units("bom", state, {})

    assert [unit.requirement_ids for unit in units if unit.sheet == "A"] == [("xtal",)]


def test_recipe_internal_role_id_does_not_own_an_unselected_requirement():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "mcu",
            "sheet": "A",
            "role": "mcu_core",
            "family": "stm32f103c8",
        },
        {
            "id": "hse_crystal",
            "sheet": "A",
            "role": "analog_block",
            "family": "crystal",
        },
    ]
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "stm32f103c8t6-minimal@2",
            "instance": "mcu",
            "sheets": {"mcu": "A"},
            "requirement_ids": ["mcu"],
        }
    ]

    units = plan_stage_work_units("bom", state, {})

    assert [unit.requirement_ids for unit in units if unit.sheet == "A"] == [("hse_crystal",)]


def test_mixed_recipe_sheet_plans_only_unresolved_role():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "mcu_core",
            "sheet": "A",
            "role": "mcu_core",
            "family": "esp32-s3-module",
        },
        {
            "id": "novel_analog",
            "sheet": "A",
            "role": "analog_block",
            "family": "application-specific",
        },
    ]
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "esp32-s3-mini-1-minimal@2",
            "instance": "mcu_core",
            "sheets": {"mcu": "A"},
            "requirement_ids": ["mcu_core"],
        }
    ]
    units = plan_stage_work_units("bom", state, {})
    # Sheet A: the recipe-owned mcu_core is omitted, its plain sibling rolls up
    # into a sheet unit. Sheet B: uncovered, gets its own sheet unit.
    assert len(units) == 2
    assert units[0].requirement_ids == ("novel_analog",)
    assert units[0].owned_roles == ("analog_block",)
    assert units[0].recipe_ids == ("esp32-s3-mini-1-minimal@2",)
    assert units[1].sheet == "B"


def test_bom_unit_rejects_protected_identity_before_merge():
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("novel_analog",),
    )
    payload = {
        "groups": [
            {
                "id": "esp32_s3_support",
                "reference_prefix": "C",
                "quantity": 1,
                "value": "100nF",
                "symbol": "Device:C",
                "footprint": "Capacitor_SMD:C_0603_1608Metric",
                "sheet": "A",
            }
        ]
    }
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, payload, _state(), {})
    assert caught.value.defects["model_authored_protected_identity"] == ["esp32_s3_support"]


def test_generic_power_input_cannot_claim_unselected_registered_regulator():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "power_input",
            "sheet": "A",
            "role": "power_input",
            "family": "power-input",
            "parameters": {"input_voltage": 5.0, "output_voltage": 3.3},
            "ports": {"gnd": "GND", "output": "+3V3"},
        }
    ]
    # The saved CAN candidate remains invalid even if an old persisted plan
    # reaches validation: registered identities are protected globally, not
    # merely when another selected recipe happens to own this component.
    unit = StageWorkUnit("bom-s002", "bom", "A", requirement_ids=("power_input",))
    regulator = {
        **_group("ldo_3v3", "A", prefix="U"),
        "value": "AMS1117-3.3",
        "mpn": "AMS1117-3.3",
        "symbol": "Regulator_Linear:AMS1117-3.3",
        "footprint": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
    }
    with pytest.raises(WorkUnitValidationError) as rejected:
        validate_unit_candidate(unit, {"groups": [regulator]}, state, {})
    assert rejected.value.defects["model_authored_protected_identity"] == ["ldo_3v3"]


def test_bom_unit_allows_owned_protected_identity():
    # A protected class is realized by reviewed hardware: the requirement names the
    # reviewed 16-pin receptacle identity and the group is that pair, so ownership is
    # physical rather than a matching group label.
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "usb_c_receptacle",
            "sheet": "A",
            "role": "connector",
            "family": "usb_c_receptacle",
            "exact_part": "TYPE-C-31-M-12",
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("usb_c_receptacle",),
        owned_roles=("connector",),
    )
    payload = {
        "groups": [
            {
                "id": "usb_c_receptacle",
                "reference_prefix": "J",
                "quantity": 1,
                "value": "TYPE-C-31-M-12",
                "mpn": "TYPE-C-31-M-12",
                "symbol": "usb-c-16p:TYPE-C-31-M-12",
                "footprint": "usb-c-16p:USB-C_SMD-TYPE-C-31-M-12_1",
                "sheet": "A",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert validated["groups"][0]["id"] == "usb_c_receptacle"
    assert validated["groups"][0]["symbol"] == "usb-c-16p:TYPE-C-31-M-12"


def test_bom_unit_allows_owned_protected_identity_words():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "pd_trigger_controller",
            "sheet": "A",
            "role": "bus_interface",
            "family": "pd_trigger_controller",
            "exact_part": "CH224K",
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("pd_trigger_controller",),
        owned_roles=("bus_interface",),
    )
    payload = {
        "groups": [
            {
                "id": "pd_controller",
                "reference_prefix": "U",
                "quantity": 1,
                "value": "CH224K",
                "symbol": "ch224k:CH224K",
                "footprint": "ch224k:SOT-23-6_WRONG",
                "sheet": "A",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert validated["groups"][0]["footprint"] == ("ch224k:ESSOP-10_L4.9-W3.9-P1.0-LS6.0-TL-EP")


def test_bom_unit_rejects_parts_that_do_not_implement_owned_requirement():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "pd_trigger_controller",
            "sheet": "A",
            "role": "bus_interface",
            "family": "pd_trigger_controller",
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("pd_trigger_controller",),
        owned_roles=("bus_interface",),
    )
    payload = {
        "groups": [
            {
                "id": "support_resistor",
                "reference_prefix": "R",
                "quantity": 1,
                "value": "10k",
                "symbol": "Device:R",
                "footprint": "Resistor_SMD:R_0603_1608Metric",
                "sheet": "A",
            }
        ]
    }

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, payload, state, {})

    assert caught.value.defects["missing-requirement-implementation"] == ["pd_trigger_controller"]






def test_typed_coin_cell_holder_replaces_a_welded_cell_footprint():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "battery",
            "sheet": "A",
            "role": "power_input",
            "family": "coin-cell-holder",
            "parameters": {"cell_format": "CR2032"},
            "ports": {"positive": "VBAT", "negative": "GND"},
        }
    ]
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("battery",))
    validated = validate_unit_candidate(
        unit,
        {
            "groups": [
                {
                    **_group("battery_holder", "A", prefix="BT"),
                    "value": "CR2032",
                    "symbol": "Device:Battery_Cell",
                    "footprint": "Battery:Battery_Panasonic_CR2032-HFN_Horizontal_CircularHoles",
                }
            ]
        },
        state,
        {},
    )
    # The typed lowerer owns this requirement: the model's welded-cell footprint
    # is discarded in favour of the real curated holder.
    holder = validated["groups"][0]
    assert holder["footprint"].startswith("Battery:BatteryHolder_")
    assert holder["mpn"] == "BS-07-A1BJ001"


def _battery_power_state():
    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "A", "function": "Battery and voltage conditioning"}
    ]
    state["architecture"]["requirements"] = [
        {
            "id": "battery",
            "sheet": "A",
            "role": "power_input",
            "family": "coin-cell-holder",
            "parameters": {"cell_format": "CR2032"},
            "ports": {"positive": "VBAT", "negative": "GND"},
        },
        {
            "id": "power_conversion",
            "sheet": "A",
            "role": "regulator",
            "family": "direct-battery-rail",
            "functional_blocks": ["POWER_CONVERSION"],
            "ports": {"input": "VBAT", "output": "VCC", "ground": "GND"},
        },
    ]
    return state


@pytest.mark.parametrize(
    ("mpn", "footprint", "defect"),
    [
        (
            "BS-07-A1BJ001",
            "Battery:BatteryHolder_MYOUNG_BS-07-A1BJ001_CR2032",
            "model_authored_protected_identity",
        ),
        # An unreviewed holder is not recognized as any requirement's hardware, so
        # it is refused as the unimplemented regulator rather than as a sibling
        # substitution. Either way it never becomes the converter.
        (
            "Keystone3034",
            "Battery:BatteryHolder_Keystone_3034_1x20mm",
            "missing-requirement-implementation",
        ),
    ],
)
@pytest.mark.parametrize("with_support_passive", [False, True])
def test_regulator_unit_rejects_sibling_coin_cell_holder_substitution(
    mpn, footprint, defect, with_support_passive
):
    state = _battery_power_state()
    unit = StageWorkUnit("bom-s001", "bom", "A", requirement_ids=("power_conversion",))
    holder = {
        **_group("power_conversion", "A", prefix="BT"),
        "value": "CR2032 holder",
        "mpn": mpn,
        "symbol": "Device:Battery_Cell",
        "footprint": footprint,
    }
    groups = [holder]
    if with_support_passive:
        # Even an owned-looking label cannot turn an ancillary resistor into
        # the implementation that makes sibling pruning safe.
        groups.append(_group("power_conversion_support", "A"))

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": groups}, state, {})

    assert caught.value.defects[defect] == ["power_conversion"]


def test_coin_cell_holder_unit_accepts_own_feature_despite_sibling_holder():
    state = _battery_power_state()
    state["architecture"]["requirements"].append(
        {
            "id": "backup_battery",
            "sheet": "A",
            "role": "power_input",
            "family": "coin-cell-holder",
            "parameters": {"cell_format": "CR2032"},
            "ports": {"positive": "BACKUP", "negative": "GND"},
        }
    )
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("battery",))
    holder = {
        **_group("primary_cell", "A", prefix="BT"),
        "value": "CR2032 holder",
        "mpn": "BS-07-A1BJ001",
        "symbol": "Device:Battery_Cell",
        "footprint": "Battery:BatteryHolder_MYOUNG_BS-07-A1BJ001_CR2032",
    }

    validated = validate_unit_candidate(unit, {"groups": [holder]}, state, {})

    assert [group["id"] for group in validated["groups"]] == ["primary_cell"]


def test_regulator_unit_prunes_sibling_holder_only_with_owned_implementation():
    state = _battery_power_state()
    state["architecture"]["requirements"][1].update(
        {"family": "ldo", "exact_part": "MCP1700T-2502E/TT"}
    )
    unit = StageWorkUnit("bom-s001", "bom", "A", requirement_ids=("power_conversion",))
    regulator = {
        **_group("voltage_conditioner", "A", prefix="U"),
        "value": "MCP1700T-2502E/TT",
        "mpn": "MCP1700T-2502E/TT",
        "symbol": "Regulator_Linear:MCP1700-2502E_SOT23",
        "footprint": "Package_TO_SOT_SMD:SOT-23",
    }
    holder = {
        **_group("extra_holder", "A", prefix="BT"),
        "value": "CR2032 holder",
        "mpn": "BS-07-A1BJ001",
        "symbol": "Device:Battery_Cell",
        "footprint": "Battery:BatteryHolder_MYOUNG_BS-07-A1BJ001_CR2032",
    }
    decoupling = {
        **_group("output_decoupling", "A", prefix="C"),
        "value": "1uF",
        "symbol": "Device:C",
        "footprint": "Capacitor_SMD:C_0603_1608Metric",
    }

    validated = validate_unit_candidate(
        unit, {"groups": [regulator, holder, decoupling]}, state, {}
    )

    assert {group["id"] for group in validated["groups"]} == {
        "voltage_conditioner",
        "output_decoupling",
    }


def test_regulator_unit_rejects_empty_direct_battery_rail():
    state = _battery_power_state()
    unit = StageWorkUnit("bom-s001", "bom", "A", requirement_ids=("power_conversion",))

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": []}, state, {})

    assert caught.value.defects["empty-sheet"] == ["A"]


@pytest.mark.parametrize("with_sibling", [False, True])
def test_typed_pd_requirement_rejects_ancillary_only_bom_at_origin(with_sibling):
    from kicraft.design.models import CircuitRequirement

    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "A", "function": "USB-C receptacle with PD trigger negotiating 9/12/20 V"}
    ]
    requirements = [
        CircuitRequirement(
            id="pd_trigger_negotiation",
            sheet="A",
            role="power_input",
            family="usb-pd-trigger",
            parameters={"voltages": "9,12,20"},
            ports={"vbus": "VBUS", "cc1": "CC1", "cc2": "CC2"},
        ).model_dump(mode="json")
    ]
    if with_sibling:
        requirements.append(
            CircuitRequirement(
                id="bulk_filter", sheet="A", role="analog_block", family="custom-filter"
            ).model_dump(mode="json")
        )
    state["architecture"]["requirements"] = requirements
    (unit,) = plan_stage_work_units("bom", state, {})
    payload = {
        "groups": [
            _group("pd_trigger_negotiation", "A"),
            {
                **_group("bulk_filter", "A", prefix="C"),
                "value": "10uF",
                "symbol": "Device:C",
                "footprint": "Capacitor_SMD:C_0603_1608Metric",
            },
        ]
    }

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, payload, state, {})

    assert caught.value.defects["missing-requirement-implementation"] == ["pd_trigger_negotiation"]


def test_typed_pd_requirement_preserves_actual_controller_identity():
    from kicraft.design.models import CircuitRequirement

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "PD negotiation"}]
    state["architecture"]["requirements"] = [
        CircuitRequirement(
            id="pd_trigger_negotiation",
            sheet="A",
            role="power_input",
            family="usb-pd-trigger",
            parameters={"voltages": "9,12,20"},
        ).model_dump(mode="json")
    ]
    (unit,) = plan_stage_work_units("bom", state, {})
    payload = {
        "groups": [
            {
                **_group("negotiator", "A", prefix="U"),
                "value": "CH224K",
                "mpn": "CH224K",
                "symbol": "ch224k:CH224K",
                "footprint": "ch224k:ESSOP-10_L4.9-W3.9-P1.0-LS6.0-TL-EP",
            },
            _group("configuration_resistor", "A"),
        ]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert {group["id"] for group in validated["groups"]} == {
        "negotiator",
        "configuration_resistor",
    }


def test_bom_unit_accepts_connector_terminal_synonym():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "output_connector",
            "sheet": "A",
            "role": "connector",
            "family": "output_connector",
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("output_connector",),
        owned_roles=("connector",),
    )

    validated = validate_unit_candidate(
        unit,
        {"groups": [_group("output_terminal", "A", prefix="J")]},
        state,
        {},
    )

    assert validated["groups"][0]["id"] == "output_terminal"


def test_bom_unit_discards_only_unowned_protected_sibling():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "pd_trigger_controller",
            "sheet": "A",
            "role": "bus_interface",
            "family": "pd_trigger_controller",
            "exact_part": "TPS25730",
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("pd_trigger_controller",),
        owned_roles=("bus_interface",),
    )
    payload = {
        "groups": [
            {
                "id": "pd_controller",
                "reference_prefix": "U",
                "quantity": 1,
                "value": "TPS25730",
                "symbol": "Test:TPS25730",
                "footprint": "Test:TPS25730",
                "sheet": "A",
            },
            {
                "id": "usb_c_receptacle",
                "reference_prefix": "J",
                "quantity": 1,
                "value": "USB_C_Receptacle_HRO_TYPE-C-31-M-12",
                "symbol": "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
                "footprint": "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
                "sheet": "A",
            },
        ]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert [group["id"] for group in validated["groups"]] == ["pd_controller"]


def test_bom_unit_prunes_exact_recipe_duplicate_but_rejects_conflict():
    state = _state()
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "esp32-s3-mini-1-minimal@2",
            "instance": "mcu_core",
            "sheets": {"mcu": "A"},
            "port_bindings": {
                "gnd": "GND",
                "vdd": "+3V3",
                "usb_dm": "USB_D_N",
                "usb_dp": "USB_D_P",
            },
            "requirement_ids": ["mcu_core"],
        }
    ]
    unit = StageWorkUnit(
        "bom-r000",
        "bom",
        "A",
        requirement_ids=("novel_analog",),
    )
    duplicate = {
        "id": "duplicate_bulk_capacitor",
        "reference_prefix": "C",
        "quantity": 1,
        "value": "22uF",
        "mpn": "GRM188R60J226MEA0D",
        "symbol": "Device:C",
        "footprint": "Capacitor_SMD:C_0603_1608Metric",
        "sheet": "A",
    }

    owned = _group("novel_filter", "A")
    validated = validate_unit_candidate(
        unit,
        {"groups": [duplicate, owned]},
        state,
        {},
    )
    assert [group["id"] for group in validated["groups"]] == ["novel_filter"]

    conflict = {**duplicate, "footprint": "Capacitor_SMD:C_0805_2012Metric"}
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": [conflict, owned], "_trusted_deterministic_candidate": True}, state, {})
    assert caught.value.defects["recipe-duplicate"] == ["duplicate_bulk_capacitor"]


def test_independent_lowerers_keep_same_value_recipe_parts_and_wiring():
    state = _state()
    state["architecture"].update({
        "sheets": [{"name": "A"}],
        "mcu_present": True,
        "power_nets": ["+3V3", "GND"],
        "requirements": [
            {"id": "mcu_core", "sheet": "A", "role": "mcu_core",
             "family": "esp32-s3-module", "exact_part": "ESP32-S3-MINI-1-N8",
             "ports": {"vdd": "+3V3", "gnd": "GND", "usb_dm": "USB_DM", "usb_dp": "USB_DP"}},
            {"id": "button", "sheet": "A", "role": "user_io", "family": "switch-input",
             "parameters": {"pull_policy": "external", "active_level": "low"},
             "ports": {"signal": "BUTTON", "vdd": "+3V3", "gnd": "GND"}},
            {"id": "sensor", "sheet": "A", "role": "sensor", "family": "tmp102-temperature",
             "ports": {"sda": "SDA", "scl": "SCL", "vdd": "+3V3", "gnd": "GND"}},
        ],
        "recipe_selections": [{
            "recipe": "esp32-s3-mini-1-minimal@2", "instance": "mcu_core",
            "sheets": {"mcu": "A"}, "requirement_ids": ["mcu_core"],
            "port_bindings": {"vdd": "+3V3", "gnd": "GND", "usb_dm": "USB_DM", "usb_dp": "USB_DP"},
            "pin_allocations": [
                {"net": "BUTTON", "pin": "8", "capability": "input"},
                {"net": "SCL", "pin": "5", "capability": "i2c-scl"},
                {"net": "SDA", "pin": "6", "capability": "i2c-sda"},
            ],
        }],
    })
    # Two 10k recipe resistors trigger the conflict heuristic; one recipe
    # 100nF capacitor triggers its exact-quantity silent-pruning branch.
    for requirement_id, required_role in (("button", "pullup"), ("sensor", "bypass")):
        unit = StageWorkUnit(f"bom-{requirement_id}", "bom", "A", requirement_ids=(requirement_id,))
        candidate = deterministic_bom_candidate(unit, state)
        validated = validate_unit_candidate(unit, candidate, state, {})
        assert required_role in {group["id"] for group in validated["groups"]}

    compiled = probe_architecture_construction(state)
    assert compiled is not None
    button_pullup = next(p for p in compiled["parts"]
                         if p.get("lowering_requirement_id") == "button" and p.get("lowering_role") == "pullup")
    core_pullups = [p for p in compiled["parts"] if p.get("recipe_instance") == "mcu_core"
                    and p.get("recipe_role") in {"boot_pullup", "en_pullup"}]
    assert len(core_pullups) == 2 and all(p["value"] == button_pullup["value"] == "10k" for p in core_pullups)
    nets = {(endpoint["ref"], endpoint["pin"]): connection["net_name"]
            for connection in compiled["connections"] for endpoint in connection["endpoints"]}
    assert nets[button_pullup["ref"], "1"] == "+3V3"
    assert nets[button_pullup["ref"], "2"] == "BUTTON"
    assert {nets[p["ref"], "2"] for p in core_pullups}.isdisjoint({"BUTTON"})


def test_aggregate_refuses_spoofed_lowering_metadata_for_recipe_duplicate():
    state = _state()
    state["architecture"]["recipe_selections"] = [{
        "recipe": "esp32-s3-mini-1-minimal@2", "instance": "core",
        "sheets": {"mcu": "A"},
        "port_bindings": {"vdd": "+3V3", "gnd": "GND", "usb_dm": "DM", "usb_dp": "DP"},
    }]
    unit = StageWorkUnit("bom-r099", "bom", "A", requirement_ids=("invented",))
    fake = {
        "groups": [{**_group("bypass", "A", prefix="C"), "symbol": "Device:C",
                    "value": "100nF", "footprint": "Capacitor_SMD:C_0603_1608Metric"}],
        "_lowering_roles": {"bypass": {"lowering_role": "bypass"}},
        "_lowerer_id": "forged@1", "_lowering_requirement_id": "invented",
    }
    with pytest.raises(ValueError, match="duplicates a locked circuit-recipe role"):
        merge_bom_units((unit,), {unit.unit_id: fake}, state, trusted_unit_ids=frozenset({unit.unit_id}))


def test_bom_unit_returns_bounded_structured_identity_defect(tmp_path, monkeypatch):
    from kicraft.design import cli_app

    monkeypatch.setattr(
        cli_app,
        "_unresolved_footprints",
        lambda bom, project_root: [
            "U1: footprint 'Test:Missing' is not loadable"
            " -- real options: Package_SO:SOIC-8, Package_DIP:DIP-8"
        ],
    )
    monkeypatch.setattr(cli_app, "_unresolved_symbols", lambda bom, project_root: [])
    monkeypatch.setattr(
        cli_app,
        "_symbol_footprint_pin_mismatches",
        lambda bom, project_root: [],
    )
    unit = StageWorkUnit("bom-s000", "bom", "A")
    group = {
        "id": "novel_ic",
        "reference_prefix": "U",
        "quantity": 1,
        "value": "NOVEL",
        "symbol": "Test:Novel",
        "footprint": "Test:Missing",
        "sheet": "A",
    }

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {"groups": [group]},
            _state(),
            {"_validation_project_root": str(tmp_path)},
        )

    defect = json.loads(caught.value.defects["unresolved-footprint"][0])
    assert defect == {
        "candidates": ["Package_SO:SOIC-8", "Package_DIP:DIP-8"],
        "detail": "U1: footprint 'Test:Missing' is not loadable",
        "field": "footprint",
        "group_id": "novel_ic",
        "rejected_identifier": "Test:Missing",
    }


def test_bom_unit_routes_sourcing_failure_and_pins_to_owning_group(tmp_path, monkeypatch):
    from test_bom_mpn_sourcing_gate import _install_dry_1206_alternates

    unit = StageWorkUnit("bom-s000", "bom", "A")
    group = {
        **_group("input_cap", "A", prefix="C"),
        "value": _install_dry_1206_alternates(monkeypatch, "verified"),
        "mpn": "OLD-CAP",
        "symbol": "Device:C",
        "footprint": "Capacitor_SMD:C_1206_3216Metric",
    }
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {"groups": [group]},
            _state(),
            {"_validation_project_root": str(tmp_path)},
        )
    defect = json.loads(caught.value.defects["unresolved-sourcing"][0])
    assert defect["group_id"] == "input_cap"
    assert defect["field"] == "sourcing"
    assert defect["rejected_identifier"] == "OLD-CAP"
    assert defect["candidates"] == ["C15"]



def test_sourced_native_button_retains_physical_connections():
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.synthesis.validation import (
        check_net_coverage, check_requirement_physical_realization,
    )

    state = _state()
    state["architecture"].update({
        "sheets": [{"name": "A", "stem": "A", "function": "Button input"}],
        "power_nets": ["+3V3", "GND"],
        "requirements": [{
            "id": "button", "sheet": "A", "role": "user_io",
            "family": "switch-input", "exact_part": "KMR232NGULCLFS",
            "parameters": {"pull_policy": "external", "active_level": "low", "voltage": 3.3},
            "ports": {"signal": "BUTTON", "vdd": "+3V3", "gnd": "GND"},
            "obligations": [{
                "kind": "physical", "original_obligation_id": "button",
                "component_class": "push-button",
            }],
        }],
    })
    (unit,) = plan_stage_work_units("bom", state, {})
    candidate = deterministic_bom_candidate(unit, state)
    validated = validate_unit_candidate(unit, candidate, state, {})
    for group in validated["groups"]:
        group["sourcing_note"] = "Exact catalog part checked during sourcing preflight"
    compiled, *_ = aggregate_stage_work_units(
        "bom", (unit,), {unit.unit_id: validated}, state,
        unit_sources={unit.unit_id: "lowerer"},
    )
    result = check_requirement_physical_realization(
        Architecture.model_validate(state["architecture"]), BOM.model_validate(compiled),
        declared_interface_scope="recipe_owned",
    )
    assert result.ok, result.offenders
    coverage = check_net_coverage(BOM.model_validate(compiled))
    assert coverage.ok, coverage.offenders


def test_bom_unit_omits_absent_metadata_sentinels():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("resistor", "A"),
                "value": "1k signal termination",
                "mpn": "N/A",
                "datasheet": "unknown",
                "sourcing_note": "none",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, _state(), {})

    assert "mpn" not in validated["groups"][0]
    assert "datasheet" not in validated["groups"][0]
    assert "sourcing_note" not in validated["groups"][0]
    assert validated["groups"][0]["symbol"] == "Device:R"
    assert validated["groups"][0]["footprint"] == "Resistor_SMD:R_0603_1608Metric"


def test_bom_value_descriptions_are_not_treated_as_mpns():
    # Models put a value description in `mpn` ("47uH power inductor"); the §9.26
    # sourcing gate rejects that as a non-orderable MPN and hard-fails the unit,
    # so a description (whitespace / identical to the value) is dropped instead.
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("inductor", "A"),
                "value": "47uH",
                "mpn": "47uH power inductor",
                "sourcing_note": "keep me",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, _state(), {})

    assert "mpn" not in validated["groups"][0]
    assert validated["groups"][0]["sourcing_note"] == "keep me"

    kept = validate_unit_candidate(
        unit,
        {"groups": [{**_group("resistor", "A"), "value": "1k", "mpn": "RC0603FR-071KL"}]},
        _state(),
        {},
    )
    assert kept["groups"][0]["mpn"] == "RC0603FR-071KL"


@pytest.mark.parametrize("matching_inventory", [True, False])
def test_curated_terminal_resolves_its_explicit_manufacturer_identity(
    tmp_path, monkeypatch, matching_inventory,
):
    from test_bom_mpn_sourcing_gate import _FakeCatalog, _FakeRetail
    from kicraft.design import cli_app

    exact_order = "WJ126V-5.0-02P-14-00A"
    observed_order = exact_order if matching_inventory else "WJ126V-5.0-03P-14-00A"
    catalog = _FakeCatalog(by_lcsc={"C8404": {
        "lcsc": "C8404", "model": observed_order, "brand": "KANGNEX",
        "stock": 5000, "package": "Through Hole,P=5mm",
        "description": "2P 5mm Screw Terminal",
    }})
    retail = _FakeRetail(by_lcsc={"C8404": {
        "stock": 5000, "min_buy": 5, "product_code": "C8404",
        "product_model": exact_order, "manufacturer": "KANGNEX",
    }})
    monkeypatch.setattr(cli_app, "jlcparts", catalog)
    monkeypatch.setattr(cli_app, "lcsc_retail", retail)
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("terminal", "A", prefix="J"),
                "value": "2-pin screw terminal",
                "mpn": exact_order,
                "symbol": "Connector_Generic:Conn_01x02",
                "footprint": "TerminalBlock:TerminalBlock_bornier-2_P5.08mm",
            }
        ]
    }
    extras = {"_validation_project_root": str(tmp_path)}
    if not matching_inventory:
        with pytest.raises(WorkUnitValidationError, match="assembly MPN"):
            validate_unit_candidate(unit, payload, _state(), extras)
        return

    validated = validate_unit_candidate(unit, payload, _state(), extras)
    group = validated["groups"][0]
    assert group["symbol"].startswith("screw-terminal-5mm-2p:")
    assert group["footprint"].startswith("screw-terminal-5mm-2p:")
    assert group["mpn"] == exact_order
    assert group["sourcing_note"] == "LCSC C8404"


def test_terminal_normalization_preserves_real_contact_count(tmp_path):
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("terminal", "A", prefix="J"),
                "value": "ScrewTerminal_1x03",
                "symbol": "Connector:Screw_Terminal_01x03",
                "footprint": (
                    "TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-3_1x03_P5.00mm_Horizontal"
                ),
            }
        ]
    }
    validated = validate_unit_candidate(
        unit, payload, _state(), {"_validation_project_root": str(tmp_path)}
    )
    assert {pin["number"] for pin in lookup_pins(validated["groups"][0]["symbol"])["pins"]} == {
        "1",
        "2",
        "3",
    }


def test_curated_namespace_cannot_replace_an_explicitly_selected_device(monkeypatch):
    from types import SimpleNamespace

    from kicraft.server.stage_contracts import _requirement_owns_protected_group
    from kicraft.server import stage_work_units

    conflicting = SimpleNamespace(
        manifest=SimpleNamespace(
            name="Sensor",
            symbol_name="BME280",
            footprint_name="Bosch_LGA-8_2.5x2.5mm_P0.65mm",
            mpn="K2-1102DP-C4SW-04",
            sourcing={},
        )
    )
    monkeypatch.setattr(
        stage_work_units,
        "_curated_part_indexes",
        lambda: ({"Sensor": conflicting}, {}),
    )
    group = BomComponentGroup.model_validate(
        {
            **_group("sensor", "A", prefix="U"),
            "value": "BME280",
            "mpn": "BME280",
            "symbol": "Sensor:BME280",
            "footprint": "Package_LGA:Bosch_LGA-8_2.5x2.5mm_P0.65mm",
        }
    )
    normalized = stage_work_units._normalize_curated_group_identities([group])[0]
    assert _requirement_owns_protected_group(normalized, [{"exact_part": "BME280"}])


def test_curated_prefix_cannot_change_an_explicit_order_code(monkeypatch):
    from types import SimpleNamespace

    from kicraft.server import stage_work_units

    carrier = SimpleNamespace(
        manifest=SimpleNamespace(
            name="nrf52840",
            symbol_name="NRF52840-QIAA-R",
            footprint_name="aQFN-73",
            mpn="NRF52840-QIAA-R",
            sourcing={"lcsc": "C190794"},
        )
    )
    monkeypatch.setattr(
        stage_work_units,
        "_curated_part_indexes",
        lambda: ({"nrf52840": carrier}, {"nrf52840qiaar": carrier}),
    )
    group = BomComponentGroup.model_validate(
        {
            **_group("radio", "A", prefix="U"),
            "value": "NRF52840-QIAA-R7",
            "mpn": "NRF52840-QIAA-R7",
            "symbol": "nrf52840:NRF52840-QIAA-R",
            "footprint": "nrf52840:aQFN-73",
        }
    )
    normalized = stage_work_units._normalize_curated_group_identities([group])[0]
    assert normalized.mpn == "NRF52840-QIAA-R7"
    assert normalized.sourcing_note == group.sourcing_note


def test_curated_generic_pad_preserves_absent_manufacturer_identity(tmp_path):
    unit = StageWorkUnit("bom-s000", "bom", "A")
    payload = {
        "groups": [
            {
                **_group("pad", "A", prefix="J"),
                "value": "CASTELLATED PAD",
                "symbol": "castellated-pad-2p54:Conn_01x01",
                "footprint": "castellated-pad-2p54:Castellated_Pad_2.54mm",
            }
        ]
    }

    validated = validate_unit_candidate(
        unit, payload, _state(), {"_validation_project_root": str(tmp_path)}
    )

    assert validated["groups"][0]["symbol"] == payload["groups"][0]["symbol"]
    assert "mpn" not in validated["groups"][0]


def test_wiring_unit_deduplicates_only_identical_assignments():
    state = _state([{"ref": "R1", "sheet": "A", "symbol": "Device:R"}])
    unit = StageWorkUnit(
        "wiring-u000",
        "wiring",
        "A",
        refs=("R1",),
        expected_pins=(("R1", "1"),),
    )
    extras = {"symbol_pinouts": {"R1": _pinout(1)}}

    validated = validate_unit_candidate(
        unit,
        {
            "pins": [
                {"ref": "R1", "pin": "1", "net": "SIG"},
                {"ref": "R1", "pin": "1", "net": "SIG"},
            ]
        },
        state,
        extras,
    )

    assert validated["pins"] == [{"ref": "R1", "pin": "1", "net": "SIG"}]
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {
                "pins": [
                    {"ref": "R1", "pin": "1", "net": "SIG"},
                    {"ref": "R1", "pin": "1", "net": "OTHER"},
                ]
            },
            state,
            extras,
        )
    assert caught.value.defects["duplicate"] == ["R1.1"]
    assert caught.value.defects["expected-pin-set"] == ["R1.1"]
    assert caught.value.defects["rejected-assignment-set"] == [
        '{"net":"OTHER","pin":"1","ref":"R1"}'
    ]


def test_wiring_planner_preserves_bom_unit_boundaries():
    parts = [
        {
            "ref": ref,
            "sheet": "A",
            "symbol": "Device:R",
            "resolution_id": resolution_id,
        }
        for ref, resolution_id in (
            ("R1", "bom-s000"),
            ("R2", "bom-s000"),
            ("R3", "bom-s001"),
        )
    ]
    state = _state(parts)
    extras = {"symbol_pinouts": {part["ref"]: _pinout(2) for part in parts}}

    units = plan_stage_work_units("wiring", state, extras)

    assert [unit.refs for unit in units] == [("R1", "R2"), ("R3",)]


def test_wiring_planner_rejects_overlapping_locked_ownership():
    state = _state([{"ref": "R1", "sheet": "A", "symbol": "Device:R"}])
    extras = {
        "symbol_pinouts": {"R1": _pinout(2)},
        "locked_pin_assignments": [{"ref": "R1", "pin": "1", "net": "GND"}],
        "locked_no_connect_pins": [{"ref": "R1", "pin": "1"}],
    }

    with pytest.raises(ValueError, match="overlaps locked"):
        plan_stage_work_units("wiring", state, extras)


def test_deterministic_sheet_missing_signal_fails_during_wiring_planning():
    state = _state(
        [
            {"ref": "U1", "sheet": "A", "symbol": "X:U", "resolution_source": "recipe"},
            {"ref": "J1", "sheet": "B", "symbol": "X:J", "resolution_source": "llm"},
        ]
    )
    state["architecture"]["inter_sheet_nets"] = [
        {"name": "USB_D_P", "endpoints": [{"sheet": "A"}, {"sheet": "B"}]}
    ]
    state["bom"]["recipe_ownership"] = [
        {
            "recipe": "core",
            "refs": ["U1"],
            "pins": [
                {"ref": "U1", "pin": "1", "net": "GND"},
                {"ref": "U1", "pin": "2", "net": None},
            ],
        }
    ]
    extras = {"symbol_pinouts": {"U1": _pinout(2), "J1": _pinout(2)}}

    with pytest.raises(ValueError, match="deterministic_endpoint_unrealizable.*A:USB_D_P"):
        plan_stage_work_units("wiring", state, extras)


def test_bom_only_lowerer_pins_remain_model_owned_for_wiring():
    state = _state(
        [
            {
                "ref": "J1",
                "sheet": "A",
                "symbol": "usb-type-c-16p:TYPE-C-31-M-12",
                "resolution_source": "lowerer",
            },
            {"ref": "J2", "sheet": "B", "symbol": "X:J", "resolution_source": "llm"},
        ]
    )
    state["architecture"]["inter_sheet_nets"] = [
        {"name": "SEL_1", "endpoints": [{"sheet": "A"}, {"sheet": "B"}]}
    ]
    extras = {"symbol_pinouts": {"J1": _pinout(16), "J2": _pinout(3)}}

    units = plan_stage_work_units("wiring", state, extras)

    assert units[0].planned_resolution_source == "llm"
    assert units[0].expected_pins == tuple(("J1", str(pin)) for pin in range(1, 17))
    assert deterministic_wiring_candidate(units[0], state, extras) is None




@pytest.mark.parametrize("membership", [[], ["USB_C_RECEPTACLE"]])
def test_recipe_covered_merged_sheet_rejects_missing_functional_ownership(membership):
    state = _state()
    state["functional_spec"] = {
        "blocks": [
            {"name": "USB_C_RECEPTACLE", "category": "interface", "purpose": "USB breakout"},
            {"name": "BREAKOUT_HEADER", "category": "interface", "purpose": "Expose USB pins"},
        ]
    }
    state["architecture"].update(
        sheets=[
            {
                "name": "USB BREAKOUT",
                "stem": "USB_BREAKOUT",
                "function": "USB-C receptacle and signal breakout header",
            }
        ],
        requirements=[
            {
                "id": "usb",
                "sheet": "USB BREAKOUT",
                "role": "power_input",
                "family": "usb-c-power-sink",
                "functional_blocks": membership,
            }
        ],
        recipe_selections=[
            {
                "recipe": "usb-c-5v-sink@2",
                "instance": "usb",
                "sheets": {"power": "USB BREAKOUT"},
                "port_bindings": {"vbus": "VBUS", "gnd": "GND"},
                "requirement_ids": ["usb"],
            }
        ],
    )

    with pytest.raises(ValueError, match="BREAKOUT_HEADER"):
        plan_stage_work_units("bom", state, {})






def test_unused_required_header_contacts_cannot_disappear():
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    requirement = {
        "id": "header", "sheet": "A", "role": "connector", "family": "pin-header",
        "parameters": {"rows": 1, "gender": "male"},
        "ports": {"pin1": "SIGNAL", "pin2": "GND"},
        "obligations": [{
            "kind": "quantitative", "original_obligation_id": "contacts",
            "quantity": "header pins", "relation": "minimum", "value": 8, "unit": "count",
        }],
    }
    for contacts in (2, 8):
        group = BomComponentGroup.model_validate({
            **_group("header", "A", prefix="J"),
            "value": f"PinHeader_1x{contacts:02d}",
            "symbol": f"Connector_Generic:Conn_01x{contacts:02d}",
            "footprint": f"Connector_PinHeader_2.54mm:PinHeader_1x{contacts:02d}_P2.54mm_Vertical",
        })
        errors = _requirement_obligation_defects(
            [requirement], [group], compiler_requirements=[requirement]
        )
        if contacts == 2:
            assert {key for key, value in errors.items() if value} == {"declared-interface-unrealized"}
        else:
            assert errors == {"physical-obligation-unfulfilled": [], "declared-interface-unrealized": []}


def test_fpc_header_misimplementation_recovers_real_24_contact_connector():
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.synthesis.symbol_pinout import lookup_pins

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "FPC breakout"}]
    state["architecture"]["requirements"] = [
        {
            "id": "fpc_connector",
            "sheet": "A",
            "role": "connector",
            "family": "fpc-connector",
            "parameters": {"pitch_mm": 0.5},
            "ports": {f"pin{index}": f"NET{index}" for index in range(1, 25)},
        }
    ]
    (unit,) = plan_stage_work_units("bom", state, {})
    header_group = {
        **_group("header", "A", prefix="J"),
        "value": "PinHeader_1x24",
        "symbol": "Connector_Generic:Conn_01x24",
        "footprint": "Connector_PinHeader_2.54mm:PinHeader_1x24_P2.54mm_Vertical",
    }
    validated = validate_unit_candidate(unit, {"groups": [header_group]}, state, {})
    actual = validated["groups"]
    reviewed = reviewed_part("KH-FG0.5-H2.0-24PIN")
    assert [(group["symbol"], group["footprint"], group["quantity"]) for group in actual] == [
        (reviewed.symbol, reviewed.footprint, 1)
    ]
    assert {pin["number"] for pin in lookup_pins(actual[0]["symbol"])["pins"]} == {
        str(pin) for pin in range(1, 25)
    }


@pytest.mark.parametrize("multiple_requirements", [False, True])
def test_model_owned_header_constraints_cannot_fall_back_to_sheet_prose(multiple_requirements):
    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "8-pin breakout header"}]
    state["architecture"]["requirements"] = [
        {
            "id": "header",
            "sheet": "A",
            "role": "connector",
            "family": "breakout-header",
            "parameters": {"pin_count": 10},
            "ports": {"vbus": "VBUS", "ground": "GND"},
        }
    ]
    if multiple_requirements:
        state["architecture"]["requirements"].append(
            {"id": "socket", "sheet": "A", "role": "connector", "family": "custom-socket"}
        )
    (unit,) = plan_stage_work_units("bom", state, {})

    assert deterministic_bom_candidate(unit, state) is None
    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(unit, {"groups": []}, state, {})
    assert caught.value.defects["empty-sheet"] == ["A"]


@pytest.mark.parametrize(
    "family", ["usb-pd-trigger", "usb-pd-fixed-trigger", "usb-pd-selectable-trigger"]
)
def test_pd_controller_label_and_substitution_cannot_turn_a_header_into_an_ic(family):
    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "Selectable supply"}]
    state["architecture"]["requirements"] = [
        {"id": "control", "sheet": "A", "role": "power_input", "family": family}
    ]
    (unit,) = plan_stage_work_units("bom", state, {})
    assert deterministic_bom_candidate(unit, state) is None

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {
                "groups": [
                    {
                        **_group("control", "A", prefix="U"),
                        "value": "PD controller replacement",
                        "symbol": "Connector_Generic:Conn_01x02",
                        "footprint": "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
                    }
                ],
                "substitutions": [
                    {
                        "wanted": "PD controller",
                        "got": "2-pin header",
                        "reason": "Controller implementation placeholder",
                    }
                ],
                "_lowering_requirement_id": "control",
            },
            state,
            {},
        )

    assert caught.value.defects["missing-requirement-implementation"] == ["control"]


def test_a_count_two_requirements_share_is_one_demand_not_two():
    """The brief's own count is one demand on the unit, not one per requirement carrying it.

    Live seed-43 run (2026-09-25): a sheet carried two JST-XH connector requirements -- each
    carrying the intent's "two JST-XH connectors" row, which the architecture contract allows --
    and the parts stage refused all six of its repairs. Two single connectors read
    "jst2: requires 2 real jst-xh-connector, found 0" and one group of two read "found -1",
    because the count was charged against each requirement in turn; the stage then failed with
    ``unit_repair_exhausted`` and the run stopped there.
    """
    from kicraft.design.part_identity import reviewed_part

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "Two external connectors"}]
    obligations = [
        {"kind": "physical", "original_obligation_id": "jst", "component_class": "jst-xh-connector"},
        {"kind": "quantity", "original_obligation_id": "two_jst", "subject": "jst-xh connector",
         "minimum": 2},
    ]
    state["architecture"]["requirements"] = [
        {"id": "jst1", "sheet": "A", "role": "connector", "family": "jst-xh-connector",
         "obligations": [dict(row) for row in obligations]},
        {"id": "jst2", "sheet": "A", "role": "connector", "family": "jst-xh-connector",
         "obligations": [dict(row) for row in obligations]},
    ]
    unit = StageWorkUnit("bom-s003", "bom", "A", requirement_ids=("jst1", "jst2"))
    part = reviewed_part("B2B-XH-A(LF)(SN)")
    assert part is not None

    def connectors(*counts: int) -> dict:
        return {
            "groups": [
                {
                    **_group(f"connector{index}", "A", prefix="J", quantity=count),
                    "value": "B2B-XH-A(LF)(SN)",
                    "mpn": "B2B-XH-A(LF)(SN)",
                    "symbol": part.symbol,
                    "footprint": part.footprint,
                }
                for index, count in enumerate(counts, start=1)
            ]
        }

    # The two ways a two-connector sheet is written are the same board.
    assert validate_unit_candidate(unit, connectors(2), state, {})["groups"][0]["quantity"] == 2
    assert len(validate_unit_candidate(unit, connectors(1, 1), state, {})["groups"]) == 2

    # One connector for a two-connector demand is still refused, and the count reads as one.
    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(unit, connectors(1), state, {})
    rows = refused.value.defects["physical-obligation-unfulfilled"]
    assert any("requires 2 real jst-xh-connector, found 1" in row for row in rows)
    assert not any("found -" in row for row in rows)


def test_physical_obligation_requires_real_connector_class_and_count():
    from kicraft.design.part_identity import reviewed_part

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "Input and output connectors"}]
    state["architecture"]["requirements"] = [
        {
            "id": "panel",
            "sheet": "A",
            "role": "connector",
            "family": "custom-input-panel",
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "bnc",
                    "component_class": "bnc-connector",
                },
                {
                    "kind": "quantity",
                    "original_obligation_id": "bnc_count",
                    "subject": "bnc-connector",
                    "minimum": 2,
                },
            ],
        }
    ]
    unit = StageWorkUnit("bom-panel", "bom", "A", requirement_ids=("panel",))
    part = reviewed_part("KH-BNC50-3511")
    group = {
        **_group("coaxial", "A", prefix="J"),
        "quantity": 2,
        "value": "KH-BNC50-3511",
        "mpn": "KH-BNC50-3511",
        "symbol": part.symbol,
        "footprint": part.footprint,
    }
    assert (
        validate_unit_candidate(unit, {"groups": [group]}, state, {})["groups"][0]["quantity"] == 2
    )
    for changed in (
        {**group, "quantity": 1},
        {
            **group,
            "mpn": None,
            "value": "header",
            "symbol": "Connector_Generic:Conn_01x02",
            "footprint": "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
        },
    ):
        with pytest.raises(WorkUnitValidationError) as rejected:
            validate_unit_candidate(unit, {"groups": [changed]}, state, {})
        assert rejected.value.defects["physical-obligation-unfulfilled"]


def _usb_breakout_wiring_state():
    from kicraft.design.lowering import lower_requirement

    requirement = {
        "id": "usb",
        "sheet": "A",
        "role": "connector",
        "family": "usb-c-breakout",
        "ports": {"vbus": "VBUS", "gnd": "GND"},
    }
    artifact = lower_requirement(requirement)
    state = _state(
        [
            {
                "ref": "J1",
                "sheet": "A",
                "symbol": artifact.groups[0].symbol,
                "resolution_source": "lowerer",
                "resolution_id": artifact.lowerer_id,
                "lowering_requirement_id": "usb",
                "lowering_role": "connector",
            }
        ]
    )
    state["architecture"]["requirements"] = [requirement]
    pins = tuple(("J1", pin.pin) for pin in (*artifact.pins, *artifact.no_connects))
    extras = {"symbol_pinouts": {"J1": {"pins": [{"number": pin} for _, pin in pins]}}}
    return state, extras, pins


@pytest.mark.parametrize("omitted_pin", ["A4B9", "A5"])
def test_deterministic_wiring_rejects_dropped_connections_and_no_connects(omitted_pin):
    state, extras, pins = _usb_breakout_wiring_state()
    expected = tuple(pin for pin in pins if pin != ("J1", omitted_pin))
    unit = StageWorkUnit("wiring-u000", "wiring", "A", refs=("J1",), expected_pins=expected)

    with pytest.raises(WorkUnitValidationError) as caught:
        deterministic_wiring_candidate(unit, state, extras)

    assert caught.value.defects["unexpected"] == [f"J1.{omitted_pin}"]


def test_deterministic_wiring_preserves_excluded_recipe_connections_and_no_connects():
    state, extras, pins = _usb_breakout_wiring_state()
    extras["locked_pin_assignments"] = [{"ref": "J1", "pin": "A4B9", "net": "VBUS"}]
    extras["locked_no_connect_pins"] = [{"ref": "J1", "pin": "A5"}]
    (unit,) = plan_stage_work_units("wiring", state, extras)

    candidate = deterministic_wiring_candidate(unit, state, extras)
    rows = {(row["ref"], row["pin"]): row for row in candidate["pins"]}

    assert set(rows) == set(pins) - {("J1", "A4B9"), ("J1", "A5")}
    assert rows[("J1", "B4A9")]["net"] == "VBUS"
    assert rows[("J1", "B5")]["no_connect"] is True


def test_model_owned_led_unit_cannot_use_zero_ohm_current_limiters():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "led",
            "sheet": "A",
            "role": "driver",
            "family": "led-current-resistor",
            "parameters": {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 5},
            "ports": {"drive": "LED_DRIVE", "gnd": "GND"},
        }
    ]
    unit = StageWorkUnit("bom-s000", "bom", "A", requirement_ids=("led",))
    payload = {
        "groups": [
            {
                **_group("led", "A", prefix="D"),
                "value": "LED",
                "symbol": "Device:LED",
                "footprint": "LED_SMD:LED_0805_2012Metric",
            },
            {**_group("limiter", "A"), "value": "0R"},
        ]
    }
    # The typed lowerer owns this requirement: a 0R model limiter is discarded
    # and the computed nonzero limiter is adopted instead.
    validated = validate_unit_candidate(unit, payload, state, {})
    assert sorted(group["id"] for group in validated["groups"]) == ["led", "resistor"]
    resistor = next(group for group in validated["groups"] if group["id"] == "resistor")
    assert resistor["value"] == "270R"

    payload["groups"][1]["value"] = "270R"
    validated = validate_unit_candidate(unit, payload, state, {})
    assert (
        next(group for group in validated["groups"] if group["id"] == "limiter")["value"] == "270R"
    )


def test_pipeline_authored_bank_is_not_wiped_as_a_sibling_header():
    """A trusted lowerer bank is its own requirement's implementation.

    The servo bank's stock 1x03 groups carry the same 'header' physical feature
    the derived edge pin-header demands on the same recipe sheet, so the unit
    discarded every group and failed ``empty-sheet`` instead of committing the
    bank the lowerer had already built.
    """
    state = _state()
    state["architecture"]["requirements"] = [
        {"id": "mcu_core", "sheet": "A", "role": "mcu_core", "family": "esp32-s3-module"},
        {
            "id": "bank",
            "sheet": "A",
            "role": "connector",
            "family": "servo-connector-bank",
            "parameters": {"channels": 16},
            "ports": {
                "gnd": "GND",
                "vdd": "+5V_SERVO",
                **{f"signal{index}": f"PWM{index}" for index in range(16)},
            },
        },
        {
            "id": "edge",
            "sheet": "A",
            "role": "connector",
            "family": "pin-header",
            "ports": {"pin1": "I2C_SDA", "pin2": "I2C_SCL"},
        },
    ]
    state["architecture"]["recipe_selections"] = [
        {
            "recipe": "esp32-s3-mini-1-minimal@2",
            "instance": "mcu_core",
            "sheets": {"mcu": "A"},
            "requirement_ids": ["mcu_core"],
            "port_bindings": {
                "vdd": "+3V3",
                "gnd": "GND",
                "usb_dm": "USB_DM",
                "usb_dp": "USB_DP",
            },
        }
    ]
    unit = StageWorkUnit("bom-r001", "bom", "A", requirement_ids=("bank",))
    from kicraft.server.stage_work_units import deterministic_bom_candidate

    payload = deterministic_bom_candidate(unit, state)

    validated = validate_unit_candidate(unit, payload, state, {})

    headers = [
        group for group in validated["groups"] if group["symbol"] == "Connector_Generic:Conn_01x03"
    ]
    assert sum(group["quantity"] for group in headers) == 16


def _group_for(identity: str):
    from kicraft.design import part_identity
    from kicraft.design.part_identity import reviewed_part
    from kicraft.server.stage_contracts import BomComponentGroup

    rec = reviewed_part(identity) or next(
        (
            row
            for row in part_identity._STANDARD_LIBRARY_PARTS
            if row.identity.casefold() == identity.casefold()
        ),
        None,
    )
    return BomComponentGroup(
        id="g",
        sheet="MAIN",
        reference_prefix="J",
        quantity=1,
        value=rec.identity,
        symbol=rec.symbol,
        footprint=rec.footprint,
        mpn=rec.identity,
    )


def test_reviewed_regulator_cannot_satisfy_a_jumper_requirement():
    from kicraft.design.models import BomPart
    from kicraft.design.synthesis.validation import (
        _part_implements_physical_class,
        _reviewed_identity_for_bom_part,
    )
    from kicraft.server.stage_work_units import _group_has_physical_feature

    group = _group_for("ap63203wu-7")
    part = BomPart(
        ref="U1", sheet=group.sheet, value=group.value, mpn=group.mpn,
        symbol=group.symbol, footprint=group.footprint,
    )
    reviewed = _reviewed_identity_for_bom_part(part)
    assert _group_has_physical_feature(group, "buck-converter")
    assert _part_implements_physical_class(part, reviewed, "buck-converter")
    assert not _group_has_physical_feature(group, "jumper")
    assert not _part_implements_physical_class(part, reviewed, "jumper")


def test_obligation_class_aliases_match_the_reviewed_feature_vocabulary():
    """Obligation classes the model names must reach the reviewed feature vocabulary.

    Only verified pairs are aliased: `usb-connector` is a USB-A part, so it must NOT
    satisfy a USB-C demand.
    """
    from kicraft.server.stage_work_units import _group_has_physical_feature

    usb_c = _group_for("12401610e4#2a")  # feature: usb-c-receptacle
    usb_a = _group_for("u-a-24ss-w-2")  # feature: usb-connector (USB-A)
    assert _group_has_physical_feature(usb_c, "usb-c-connector") is True
    assert _group_has_physical_feature(usb_a, "usb-c-connector") is False
    assert (
        _group_has_physical_feature(_group_for("kh-fg0.5-h2.0-24pin"), "fpc-ffc-connector") is True
    )
    assert _group_has_physical_feature(_group_for("ams1117-5.0"), "voltage-regulator-ic") is True
    # Classes the 2026-09-17 canary demanded under a second spelling of a reviewed class.
    assert _group_has_physical_feature(_group_for("tl3342f260qg"), "momentary-pushbutton") is True
    assert _group_has_physical_feature(_group_for("tl3342f260qg"), "pushbutton") is True
    assert _group_has_physical_feature(_group_for("ltst-c190kgkt"), "led") is True
    assert _group_has_physical_feature(_group_for("u-a-24ss-w-2"), "usb-a-connector") is True
    assert (
        _group_has_physical_feature(_group_for("wj126v-5.0-02p-14-00a"), "power-screw-terminal")
        is True
    )
    # A reviewed 5.00 mm terminal block IS a power connector (LCSC Terminal Blocks,
    # 250 V / 18 A): demanding the generic `power-connector` class for a DC input must
    # not be satisfiable only by the single JST PH record that carries that role.
    assert (
        _group_has_physical_feature(_group_for("wj126v-5.0-02p-14-00a"), "power-connector")
        is True
    )
    assert (
        _group_has_physical_feature(_group_for("wj126v-5.0-04p-14-00a"), "power-connector")
        is True
    )
    # A barrel jack is the corpus's other DC input shape, and both spellings the
    # model uses must reach the one reviewed, catalogued jack (DC005, C431533).
    # Sharing `power-connector` does not make a terminal block a barrel jack.
    assert _group_has_physical_feature(_group_for("dc005"), "barrel-jack-connector") is True
    assert _group_has_physical_feature(_group_for("dc005"), "barrel-jack") is True
    assert _group_has_physical_feature(_group_for("dc005"), "power-connector") is True
    assert (
        _group_has_physical_feature(_group_for("wj126v-5.0-02p-14-00a"), "barrel-jack-connector")
        is False
    )
    # The role stays a role: a part that carries no power path must not answer it.
    assert _group_has_physical_feature(_group_for("grm188r71c104ka01d"), "power-connector") is False
    assert _group_has_physical_feature(_group_for("tps5430ddar"), "buck-converter-ic") is True
    assert _group_has_physical_feature(_group_for("max31855kasa+"), "thermocouple-input") is True
    assert _group_has_physical_feature(_group_for("aonr21357"), "high-side-load-switch") is True
    assert _group_has_physical_feature(_group_for("pc817c-s"), "opto-isolator") is True
    assert _group_has_physical_feature(_group_for("dl-rfm95-868m"), "lora-radio-module") is True
    assert _group_has_physical_feature(_group_for("ltst-c190kgkt"), "status-led") is True
    assert _group_has_physical_feature(_group_for("e6c0805wway1uda(1.1t m)"), "power-led") is True
    # An addressable LED is not an indicator LED, and a digital isolator is not an optocoupler.
    assert _group_has_physical_feature(_group_for("ws2812b-b/t"), "status-led") is False
    assert _group_has_physical_feature(_group_for("adum1301arwz-rl"), "opto-isolator") is False


def _terminal_requirement(contacts: int, minimum: int, **kwargs):
    """A screw-terminal requirement declaring ``contacts`` numbered contacts."""
    from kicraft.design.models import CircuitRequirement

    return CircuitRequirement(
        id="terminals",
        sheet="ANALOG INPUTS",
        role="connector",
        family="screw-terminal",
        parameters={"rows": 1},
        ports={f"pin{i}": ("GND" if i == contacts else f"AIN{i}") for i in range(1, contacts + 1)},
        obligations=[
            {
                "kind": "physical",
                "original_obligation_id": "screw-terminal",
                "component_class": "screw-terminal",
            },
            {
                "kind": "quantity",
                "original_obligation_id": "eight-input-terminals",
                "subject": "screw-terminal",
                "minimum": minimum,
            },
        ],
        **kwargs,
    )


def _lowered_terminal_group(requirement):
    """The BOM group the screw-terminal lowerer emits for one requirement."""
    from kicraft.design.lowering import lower_requirement
    from kicraft.server.stage_contracts import BomComponentGroup

    artifact = lower_requirement(requirement)
    assert artifact is not None
    group = artifact.groups[0]
    return BomComponentGroup(
        id=group.role,
        sheet=requirement.sheet,
        reference_prefix=group.reference_prefix,
        quantity=group.quantity,
        value=group.value,
        symbol=group.symbol,
        footprint=group.footprint,
        **({"mpn": group.mpn} if group.mpn else {}),
    )


def test_a_multi_position_terminal_realizes_one_terminal_per_contact():
    """Count exposed contacts across sourced blocks, not connector bodies."""
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    nine = _terminal_requirement(9, 9)
    payload = nine.model_dump()
    nine_group = _lowered_terminal_group(nine)

    assert _requirement_obligation_defects(
        [payload], [nine_group], compiler_requirements=[payload]
    ) == {
        "physical-obligation-unfulfilled": [],
        "declared-interface-unrealized": [],
    }

    from kicraft.server.stage_work_units import _group_realization_units
    four_group = _lowered_terminal_group(_terminal_requirement(4, 4))
    assert four_group.quantity == 2
    assert _group_realization_units(four_group, "screw-terminal") == 4
    reserved_group = _lowered_terminal_group(_terminal_requirement(8, 9))
    assert _group_realization_units(reserved_group, "screw-terminal") >= 9

    # Construct a genuinely eight-position bank: a nine-position obligation now
    # reserves the extra position instead of silently building too few contacts.
    eight_group = _lowered_terminal_group(_terminal_requirement(8, 8))
    defects = _requirement_obligation_defects([payload], [eight_group])
    assert (defects == {
        "physical-obligation-unfulfilled": [],
        "declared-interface-unrealized": [],
    }) is False

    # The same block DOES realize an eight-contact demand: the count is the block's positions.
    eight = _terminal_requirement(8, 8)
    assert _requirement_obligation_defects(
        [eight.model_dump()], [eight_group], compiler_requirements=[eight.model_dump()]
    ) == {"physical-obligation-unfulfilled": [], "declared-interface-unrealized": []}

    # A composition of reviewed blocks -- 4+4+2 positions across three requirements, the
    # shape the recorded r2 architecture committed -- realizes the same nine contacts.
    def composed_requirement(rid: str, contacts: int, nets: tuple[str, ...]):
        from kicraft.design.models import CircuitRequirement

        return CircuitRequirement(
            id=rid,
            sheet="ANALOG INPUTS",
            role="connector",
            family="screw-terminal",
            exact_part=f"WJ126V-5.0-{contacts:02d}P-14-00A",
            parameters={"rows": 1},
            ports={f"pin{i}": net for i, net in enumerate(nets, 1)},
            obligations=[
                {
                    "kind": "physical",
                    "original_obligation_id": "screw-terminals",
                    "component_class": "screw-terminal",
                },
                {
                    "kind": "quantity",
                    "original_obligation_id": "eight-input-terminals",
                    "subject": "screw-terminal",
                    "minimum": 9,
                },
            ],
        )

    composed_requirements = [
        composed_requirement("terminals_a", 4, ("ANALOG_0", "ANALOG_1", "ANALOG_2", "ANALOG_3")),
        composed_requirement("terminals_b", 4, ("ANALOG_4", "ANALOG_5", "ANALOG_6", "ANALOG_7")),
        composed_requirement("terminals_ground", 2, ("ANALOG_GND", "GND")),
    ]
    composed_payloads = [row.model_dump() for row in composed_requirements]
    composed_groups = [_lowered_terminal_group(row) for row in composed_requirements]
    assert _requirement_obligation_defects(
        composed_payloads, composed_groups, compiler_requirements=composed_payloads
    ) == {
        "physical-obligation-unfulfilled": [],
        "declared-interface-unrealized": [],
    }

    # ...but a composition that exposes only eight contacts is still refused.
    short = _requirement_obligation_defects(
        composed_payloads[:2], composed_groups[:2], compiler_requirements=composed_payloads[:2]
    )
    assert any(
        "requires 9 real screw-terminal contact(s), found 8" in row
        for row in short["physical-obligation-unfulfilled"]
    )


def test_a_sixteen_input_terminal_demand_is_realizable_as_a_composition():
    """The STM32 brief's sixteen analog inputs plus ground need 4+4+4+4+2 positions.

    A single block is bounded by the reviewed contract (WJ126V-5.0-04P carries four, the
    KiCad-stock MKDS-1,5 1x02..1x12 carries at most twelve), so the realizable shape for the
    sixteen-input board is several reviewed blocks whose positions sum to at least the
    seventeen contacts the brief demands. The count is in contacts, so the composition passes.
    """
    from kicraft.design.models import CircuitRequirement
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    def requirement(rid: str, contacts: int, nets: tuple[str, ...], minimum: int):
        return CircuitRequirement(
            id=rid,
            sheet="ANALOG INPUTS",
            role="connector",
            family="screw-terminal",
            exact_part=f"WJ126V-5.0-{contacts:02d}P-14-00A",
            parameters={"rows": 1},
            ports={f"pin{i}": net for i, net in enumerate(nets, 1)},
            obligations=[
                {
                    "kind": "physical",
                    "original_obligation_id": "screw-terminals",
                    "component_class": "screw-terminal",
                },
                {
                    "kind": "quantity",
                    "original_obligation_id": "sixteen-input-terminals",
                    "subject": "screw-terminal",
                    "minimum": minimum,
                },
            ],
        )

    requirements = [
        requirement("terminals_a", 4, ("AIN1", "AIN2", "AIN3", "AIN4"), 17),
        requirement("terminals_b", 4, ("AIN5", "AIN6", "AIN7", "AIN8"), 17),
        requirement("terminals_c", 4, ("AIN9", "AIN10", "AIN11", "AIN12"), 17),
        requirement("terminals_d", 4, ("AIN13", "AIN14", "AIN15", "AIN16"), 17),
        requirement("terminals_ground", 2, ("ANALOG_GND", "GND"), 17),
    ]
    payloads = [row.model_dump() for row in requirements]
    groups = [_lowered_terminal_group(row) for row in requirements]
    assert _requirement_obligation_defects(
        payloads, groups, compiler_requirements=payloads
    ) == {"physical-obligation-unfulfilled": [], "declared-interface-unrealized": []}


def test_one_terminal_requirement_wide_than_its_block_composes_the_same_reviewed_part():
    """A single requirement's wider demand is met by several copies of the block it pinned.

    Held-out r3 `rp2040-dual-adc-usb` (2026-09-30): the draft declared ONE `terminals`
    requirement with eight contacts and pinned the four-position WJ126V-5.0-04P, so the
    lowerer refused "carries 4 contacts and this requirement declares 8" and the run died
    with `unsupported_lowerer_contract` after four attempts. The pinned reviewed block IS the
    unit: eight contacts are two blocks, and the one group it lowers to publishes both (the
    same `quantity=N` vocabulary `test-points@1` already uses). A demand the composition does
    not cover is still refused.
    """
    from kicraft.design.models import CircuitRequirement
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    def requirement(contacts: int, minimum: int, exact_part: str, nets: tuple[str, ...]):
        return CircuitRequirement(
            id="terminals",
            sheet="ANALOG INPUTS",
            role="connector",
            family="screw-terminal",
            exact_part=exact_part,
            parameters={"rows": 1},
            ports={f"pin{i}": net for i, net in enumerate(nets, 1)},
            obligations=[
                {
                    "kind": "physical",
                    "original_obligation_id": "screw-terminals",
                    "component_class": "screw-terminal",
                },
                {
                    "kind": "quantity",
                    "original_obligation_id": "eight-input-terminals",
                    "subject": "screw-terminal",
                    "minimum": minimum,
                },
            ],
        )

    eight = requirement(
        8, 8, "WJ126V-5.0-04P-14-00A", ("GND", *(f"AIN{i}" for i in range(7)))
    )
    group = _lowered_terminal_group(eight)
    assert group.quantity == 2
    assert _requirement_obligation_defects(
        [eight.model_dump()], [group], compiler_requirements=[eight.model_dump()]
    ) == {"physical-obligation-unfulfilled": [], "declared-interface-unrealized": []}

    # The composition covers the declared contacts and no more: a count the block does not
    # expose is still short, so the arithmetic was not loosened into "any terminal will do".
    short = requirement(4, 8, "WJ126V-5.0-04P-14-00A", ("GND", "A", "B", "C"))
    defects = _requirement_obligation_defects(
        [short.model_dump()],
        [_lowered_terminal_group(short)],
        compiler_requirements=[short.model_dump()],
    )
    assert any(
        "requires 8 real screw-terminal contact(s), found 4" in row
        for row in defects["physical-obligation-unfulfilled"]
    )


def test_a_part_count_class_still_counts_parts_not_contacts():
    """Only a position-array terminal class counts contacts: two connectors are two parts.

    The same reviewed-contact arithmetic must not leak into a class whose unit is the whole
    part -- two JST-XH connectors are two connectors, not their four contacts. `power-connector`
    is a role a barrel jack carries too, so it counts parts even when a terminal block answers
    it; the terminal classes proper (`screw-terminal`, `terminal-block`, `screw-clamp-terminal`)
    count contacts.
    """
    from kicraft.server.stage_work_units import _group_realization_units

    jst = _group_for("b2b-xh-a(lf)(sn)")
    assert _group_realization_units(jst, "jst-xh-connector") == 1
    assert _group_realization_units(_group_for("wj126v-5.0-04p-14-00a"), "screw-terminal") == 4
    assert _group_realization_units(_group_for("wj126v-5.0-04p-14-00a"), "terminal-block") == 4
    assert _group_realization_units(_group_for("wj126v-5.0-02p-14-00a"), "power-connector") == 1
    assert _group_realization_units(jst, "screw-terminal") == 0


def _reviewed_bom_group(
    identity: str,
    *,
    group_id: str,
    sheet: str,
    prefix: str = "U",
    quantity: int = 1,
    **overrides,
) -> dict:
    """A BOM payload group naming a real reviewed part, for the real gate to resolve."""
    from kicraft.design.part_identity import reviewed_part

    record = reviewed_part(identity)
    return {
        "id": group_id,
        "sheet": sheet,
        "reference_prefix": prefix,
        "quantity": quantity,
        "value": record.identity,
        "symbol": record.symbol,
        "footprint": record.footprint,
        "mpn": record.identity,
        **overrides,
    }


def _bom_state(requirements, *, sheets=("A",)):
    state = _state()
    state["architecture"]["sheets"] = [{"name": name} for name in sheets]
    state["architecture"]["requirements"] = list(requirements)
    return state


def _physical(requirement_id, component_class):
    return {
        "kind": "physical",
        "original_obligation_id": requirement_id,
        "component_class": component_class,
    }


def test_mosfet_demand_is_realized_by_the_reviewed_p_channel_mosfet():
    """(a) matching: a `mosfet` obligation is the reviewed P-channel MOSFET's own class.

    Live highside-switch-10a (2026-09-29): requirement `switch` (family `p-channel-mosfet`)
    claimed the class `mosfet`; its unit emitted the reviewed AONR21357, whose reviewed family
    is `p-channel-highside-mosfet` and whose reviews features include `p-channel-mosfet`, and
    the gate refused it as "requires 1 real mosfet, found 0" until the class reached the
    record's own vocabulary.
    """
    requirement = {
        "id": "switch",
        "sheet": "A",
        "role": "driver",
        "family": "p-channel-mosfet",
        # The requirement pins the reviewed implementation so the demand's own identity is
        # unambiguous; AONR21357 is also a production recipe's exact part, which would
        # otherwise raise the unrelated `model_authored_protected_identity` question.
        "exact_part": "AONR21357",
        "obligations": [_physical("p_channel_mosfet", "mosfet")],
    }
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("switch",))
    payload = {"groups": [_reviewed_bom_group("aonr21357", group_id="load_switch", sheet="A")]}

    validated = validate_unit_candidate(unit, payload, _bom_state([requirement]), {})

    assert validated["groups"][0]["symbol"] == "aonr21357:AONR21357"
    # A part of another class is still refused: the class reaches the record's own evidence,
    # never a nearby component.
    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(
            unit,
            {"groups": [_group("resistor", "A", quantity=1)]},
            _bom_state([requirement]),
            {},
        )
    assert any(
        "requires 1 real mosfet, found 0" in row
        for row in refused.value.defects["physical-obligation-unfulfilled"]
    )


def test_current_limiting_circuit_demand_is_realized_by_the_reviewed_load_switch():
    """(a) matching: a third spelling of the reviewed current-limited-power-switch class.

    Live usb-a-power-splitter (2026-09-29): requirement `port_one_limiter` (family
    `usb-port-current-limiter`) claimed `current-limiting-circuit`; its unit emitted the
    reviewed TPS2553DBVR plus the ILIM resistor and was refused "requires 1 real
    current-limiting-circuit, found 0".
    """
    requirement = {
        "id": "port_one_limiter",
        "sheet": "A",
        "role": "driver",
        "family": "usb-port-current-limiter",
        "obligations": [_physical("per-port-current-limiting", "current-limiting-circuit")],
    }
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("port_one_limiter",))
    payload = {
        "groups": [
            _reviewed_bom_group("tps2553dbvr", group_id="current_limiter", sheet="A"),
            _group("limit_set_resistor", "A", prefix="R", quantity=1),
        ]
    }

    validated = validate_unit_candidate(unit, payload, _bom_state([requirement]), {})

    assert {group["symbol"] for group in validated["groups"]} == {
        "tps2553dbvr:TPS2553DBVR",
        "Device:R",
    }
    # Without the limiter itself the unit is still refused.
    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(
            unit,
            {"groups": [_group("limit_set_resistor", "A", prefix="R", quantity=1)]},
            _bom_state([requirement]),
            {},
        )
    assert any(
        "requires 1 real current-limiting-circuit, found 0" in row
        for row in refused.value.defects["physical-obligation-unfulfilled"]
    )


def test_a_device_named_exact_part_owns_its_reviewed_order_code():
    """(a) matching: `exact_part` `MAX31855` is the reviewed order code `MAX31855KASA+`.

    Live thermocouple-amp (2026-09-29): requirement `max31855` pinned the brief's
    unqualified device as `MAX31855` and the unit emitted the reviewed
    ``MAX31855KASA+`` order code and library pair. Its complete physical
    identity must own the declared interface.
    """
    requirement = {
        "id": "max31855",
        "sheet": "A",
        "role": "sensor",
        "family": "max31855",
        "exact_part": "MAX31855",
        "ports": {
            "tc_plus": "TC_PLUS",
            "tc_minus": "TC_MINUS",
            "sclk": "SPI_SCLK",
            "so": "SPI_MISO",
            "gnd": "GND",
        },
        # The contacts the emitted symbol publishes by number (the display names ``V_{CC}``
        # and ``~{CS}`` are the naming reconciliation's question, not this demand's ownership).
        "declared_interface": {
            "ports": [
                {"key": "tc_plus", "direction": "input", "pin": "T+", "function": "Thermocouple positive input"},
                {"key": "tc_minus", "direction": "input", "pin": "T-", "function": "Thermocouple negative input"},
                {"key": "sclk", "direction": "input", "pin": "SCK", "function": "SPI clock input"},
                {"key": "so", "direction": "output", "pin": "SO", "function": "SPI serial data output"},
                {"key": "gnd", "direction": "power", "pin": "GND", "function": "Ground reference"},
            ]
        },
        "obligations": [
            {
                "kind": "conversion",
                "original_obligation_id": "thermocouple_to_spi",
                "input_kind": "K-type thermocouple signal",
                "output_kind": "SPI digital data",
                "behavior": "Digitize the K-type thermocouple signal and provide it over SPI.",
            }
        ],
    }
    unit = StageWorkUnit("bom-s000", "bom", "A", requirement_ids=("max31855",))
    # The reviewed order code and its library pair identify the hardware.
    payload = {
        "groups": [
            {
                "id": "converter",
                "sheet": "A",
                "reference_prefix": "U",
                "quantity": 1,
                "value": "MAX31855KASA",
                "symbol": "Sensor_Temperature:MAX31855KASA",
                "mpn": "MAX31855KASA+",
                "footprint": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            }
        ]
    }

    validated = validate_unit_candidate(unit, payload, _bom_state([requirement]), {})

    assert validated["groups"][0]["symbol"] == "Sensor_Temperature:MAX31855KASA"
    # Another part does not own the declared interface.
    wrong = {
        "groups": [
            _reviewed_bom_group("mcp6001t-i/ot", group_id="converter", sheet="A")
        ]
    }
    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(unit, wrong, _bom_state([requirement]), {})
    assert any(
        "declared interface needs one identified hardware owner" in row
        for row in refused.value.defects["declared-interface-unrealized"]
    )


def _relay_channel(requirement_id: str, sheet: str) -> dict:
    return {
        "id": requirement_id,
        "sheet": sheet,
        "role": "driver",
        "family": "srd-05vdc-sl-c",
        "exact_part": "SRD-05VDC-SL-C",
        "obligations": [_physical("relay", "relay")],
    }


def test_a_relay_demand_on_the_uln2003_driver_unit_is_owned_by_the_relay_units():
    """(b) ownership: a complete ULN2003 actuator requirement cannot build relay contacts it claims.

    The driver is an actual four-channel ULN2003ADR/5 V actuator contract,
    including independent control and coil endpoints.  Its accidental `relay`
    obligation is reassigned to the four actual relay requirements rather than
    weakening the complete lowerer's contract or treating an isolated IC as a
    circuit.
    """
    driver = {
        "id": "driver",
        "sheet": "A",
        "role": "driver",
        "family": "uln2003",
        "exact_part": "ULN2003ADR",
        "parameters": {
            "channel_count": 4,
            "motor_voltage_v": 5.0,
            "load_current_a": 0.10,
        },
        "ports": {
            "vmotor": "VMOTOR",
            "gnd": "GND",
            **{
                key: value
                for index in range(1, 5)
                for key, value in (
                    (f"control_{index}", f"RELAY_CTRL_{index}"),
                    (f"load_{index}_positive", "VMOTOR"),
                    (f"load_{index}_negative", f"RELAY_COIL_{index}"),
                )
            },
        },
        "obligations": [_physical("uln2003_driver", "relay")],
    }
    siblings = [_relay_channel(f"relay{index}", f"R{index}") for index in range(1, 5)]
    state = _bom_state([driver, *siblings], sheets=("A", "R1", "R2", "R3", "R4"))
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("driver",))
    payload = {"groups": [_reviewed_bom_group("uln2003adr", group_id="driver", sheet="A")]}

    validated = validate_unit_candidate(unit, payload, state, {})

    assert validated["groups"][0]["symbol"] == "uln2003adr:ULN2003ADR"
    # The capable owner's unit is still refused when it emits no relay.
    relay_unit = StageWorkUnit("bom-r001", "bom", "R1", requirement_ids=("relay1",))
    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(
            relay_unit,
            {"groups": [_group("resistor", "R1", quantity=1)]},
            state,
            {},
        )
    assert any(
        "relay1:relay: requires 1 real relay, found 0" in row
        for row in refused.value.defects["physical-obligation-unfulfilled"]
    )
    # With no capable owner anywhere in the design the demand stays a refusal.
    no_owner = _bom_state(
        [
            driver,
            {
                **driver,
                "id": "relay2",
                "sheet": "R2",
                "obligations": [_physical("relay2", "relay")],
            },
        ],
        sheets=("A", "R2"),
    )
    with pytest.raises(WorkUnitValidationError):
        validate_unit_candidate(unit, payload, no_owner, {})


def _audio_jack(requirement_id: str, sheet: str, *, counted: bool) -> dict:
    obligations = [_physical("four-audio-jacks", "audio-jack-3-5mm")]
    if counted:
        obligations.append(
            {
                "kind": "quantity",
                "original_obligation_id": "four-jacks",
                "subject": "audio-jack-3-5mm",
                "minimum": 4,
            }
        )
    return {
        "id": requirement_id,
        "sheet": sheet,
        "role": "connector",
        "family": "audio-jack",
        "exact_part": "SJ1-3533NG",
        "ports": {
            "tip": f"{requirement_id.upper()}_TIP",
            "sleeve": f"{requirement_id.upper()}_RETURN",
            "ring": f"{requirement_id.upper()}_RING",
        },
        "obligations": obligations,
    }


def test_a_design_wide_jack_count_is_not_charged_to_one_per_instance_unit():
    """(b) ownership: "four 3.5 mm jacks" is one board-wide count, not one per jack unit.

    Live audio-jack-buffer (2026-09-29): the intent's `four-jacks` row was carried by
    requirement `jack1` alone while `jack2`..`jack4` each implement the same class; the
    single-jack unit was refused "requires 4 real audio-jack-3-5mm, found 1" for a board
    whose other three jack units each emit their own SJ1-3533NG. The unit owes its own
    instance; the board-wide total is compared where the whole BOM exists (§9.42).
    """
    requirements = [_audio_jack("jack1", "A", counted=True)]
    requirements.extend(_audio_jack(f"jack{index}", f"J{index}", counted=False) for index in range(2, 5))
    state = _bom_state(requirements, sheets=("A", "J2", "J3", "J4"))
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("jack1",))
    payload = {
        "groups": [_reviewed_bom_group("sj1-3533ng", group_id="audio_jack", sheet="A", prefix="J")]
    }

    validated = validate_unit_candidate(unit, payload, state, {})

    assert validated["groups"][0]["symbol"] == "sj1-3533ng:SJ1-3533NG"
    # A count no unit shares stays the unit's own demand: one jack for four is refused.
    solo = _bom_state([_audio_jack("jacks", "A", counted=True)], sheets=("A",))
    solo_unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("jacks",))
    with pytest.raises(WorkUnitValidationError) as refused_solo:
        validate_unit_candidate(solo_unit, payload, solo, {})
    assert any(
        "requires 4 real audio-jack-3-5mm, found 1" in row
        for row in refused_solo.value.defects["physical-obligation-unfulfilled"]
    )


def test_a_design_wide_count_still_refuses_a_unit_that_emits_no_realizing_part():
    """The board-wide exception never waives the part itself.

    A class four requirements share is each unit's own instance, but a unit that emits no
    part realizing the class is refused exactly as before. ``bnc-connector`` has no
    deterministic lowerer, so the empty payload is not rescued by the compiler.
    """
    requirements = [
        {
            "id": f"panel{index}",
            "sheet": "A",
            "role": "connector",
            "family": "custom-input-panel",
            "obligations": [_physical("bnc", "bnc-connector")]
            + (
                [
                    {
                        "kind": "quantity",
                        "original_obligation_id": "four_bnc",
                        "subject": "bnc-connector",
                        "minimum": 4,
                    }
                ]
                if index == 1
                else []
            ),
        }
        for index in range(1, 5)
    ]
    state = _bom_state(requirements, sheets=("A",))
    unit = StageWorkUnit("bom-s000", "bom", "A", requirement_ids=("panel1",))

    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(unit, {"groups": []}, state, {})

    assert any(
        "requires 1 real bnc-connector, found 0" in row
        for row in refused.value.defects["physical-obligation-unfulfilled"]
    )


def test_a_role_class_no_reviewed_part_carries_stays_refused():
    """(c) coverage gap: `solder-jumper` is a part class no reviewed record carries.

    The CAN-termination reference asks for a `SolderJumper_2_Open`; the library's header and
    connector records are a different physical class, so the demand is an honest gap and a real
    part of another class must not satisfy it.
    """
    from kicraft.design.part_identity import realizable_physical_features

    assert realizable_physical_features("solder-jumper") == frozenset()
    requirement = {
        "id": "jumper_cfg",
        "sheet": "A",
        "role": "connector",
        "family": "solder-jumper",
        "obligations": [_physical("solder-jumper", "solder-jumper")],
    }
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("jumper_cfg",))
    payload = {
        "groups": [
            {
                "id": "connector",
                "sheet": "A",
                "reference_prefix": "J",
                "quantity": 1,
                "value": "PinSocket_1x04",
                "symbol": "Connector_Generic:Conn_01x04",
                "footprint": "Connector_PinSocket_2.54mm:PinSocket_1x04_P2.54mm_Vertical",
            }
        ]
    }

    with pytest.raises(WorkUnitValidationError) as refused:
        validate_unit_candidate(unit, payload, _bom_state([requirement]), {})

    assert any(
        "jumper_cfg:solder-jumper: requires 1 real solder-jumper, found 0" in row
        for row in refused.value.defects["physical-obligation-unfulfilled"]
    )


def test_unit_refusal_is_written_as_a_loadable_stage_diagnostic():
    """A unit-stage refusal must survive a state round trip.

    The stage stamp falls back to the drive's bare ``diagnostic`` when a stage produced no
    ``diagnostics`` rows, and that row is typed (``code``/``severity``/``message`` required,
    extra keys forbidden). The raw ``{unit_id, defects}`` map therefore made every state
    saved after a BOM/wiring unit exhausted its repair loop unreadable by
    ``ConversationState`` -- so ``stage_driver replay`` could not open exactly the runs it
    exists to iterate on, and neither could any other validated reader.
    """
    from kicraft.design.models import ConversationState, StageDiagnostic
    from kicraft.server.stage_work_units import WorkUnitValidationError, unit_defect_diagnostic

    error = WorkUnitValidationError(
        "bom-r000",
        {
            "physical-obligation-unfulfilled": [
                "input:dc_input: requires 1 real power-connector, found 0"
            ],
            "empty-sheet": [],
        },
    )
    row = unit_defect_diagnostic(error, str(error))
    diag = StageDiagnostic.model_validate(row)
    # The failing check is the row's code, and the offender text stays readable.
    assert diag.code == "physical_obligation_unfulfilled"
    assert diag.severity == "repair_required"
    assert "power-connector" in diag.message
    assert "input:dc_input: requires 1 real power-connector, found 0" in " ".join(diag.evidence)
    assert "unit bom-r000" in diag.evidence
    # ...and a state carrying it still loads.
    state = ConversationState.model_validate(
        {"stage_status": {"bom": {"diagnostics": [row], "ok": False}}}
    )
    reloaded = ConversationState.model_validate(state.model_dump())
    assert reloaded.stage_status["bom"].diagnostics[0].code == "physical_obligation_unfulfilled"


def test_lowerer_physical_witness_is_explicit_and_requirement_bound():
    requirement = {
        "id": "ladder", "sheet": "DAC", "role": "analog_block", "family": "r2r-ladder",
        "parameters": {"bits": 2, "r_value": 10000, "two_r_value": 20000},
        "ports": {"bit0": "BIT0", "bit1": "BIT1", "output": "OUT", "gnd": "GND"},
        "obligations": [_physical("ladder", "resistor-network")],
    }
    state = _bom_state([requirement], sheets=("DAC",))
    (unit,) = plan_stage_work_units("bom", state, {})
    candidate = deterministic_bom_candidate(unit, state)
    validate_unit_candidate(unit, candidate, state, {})

    incomplete = json.loads(json.dumps(candidate))
    incomplete["groups"][-1]["quantity"] -= 1
    repaired = validate_unit_candidate(unit, incomplete, state, {})
    expected_branch_quantity = next(
        group["quantity"] for group in candidate["groups"] if group["id"] == "branch"
    )
    assert next(
        group["quantity"] for group in repaired["groups"] if group["id"] == "branch"
    ) == expected_branch_quantity

    for obligations in (
        [_physical("ladder", "binding-post-terminal")],
        [*requirement["obligations"], {"kind": "quantity", "original_obligation_id": "two-ladders", "subject": "resistor-network", "minimum": 2}],
    ):
        changed = _bom_state([{**requirement, "obligations": obligations}], sheets=("DAC",))
        (changed_unit,) = plan_stage_work_units("bom", changed, {})
        with pytest.raises(WorkUnitValidationError) as caught:
            validate_unit_candidate(changed_unit, candidate, changed, {})
        assert caught.value.defects["physical-obligation-unfulfilled"]


@pytest.mark.parametrize("role", ["driver", "power_input"])
def test_compiled_distribution_keeps_its_enable_jumper_beside_separate_output_connectors(role):
    from kicraft.design.part_identity import physical_inventory_record, reviewed_record_realizes_class

    distribution = {
        "id": "distribution", "sheet": "POWER", "role": role,
        "family": "fused-power-distribution",
        "parameters": {
            "channels": 2, "input_voltage_v": 5.0, "source_current_a": 0.5,
            "enable_jumper": True,
        },
        "ports": {"input": "VBUS", "gnd": "GND", "output1": "OUT1", "output2": "OUT2"},
        "obligations": [_physical("enable", "jumper")],
    }
    output = {
        "id": "output", "sheet": "OUTPUT", "role": "connector",
        "family": "screw-terminal", "exact_part": "WJ126V-5.0-02P-14-00A",
        "ports": {"pin1": "OUT1", "pin2": "GND"},
    }
    state = _bom_state([distribution, output], sheets=("POWER", "OUTPUT"))
    state["architecture"]["sheets"][0]["function"] = "Distribute power and provide user enable control"
    unit = next(unit for unit in plan_stage_work_units("bom", state, {}) if "distribution" in unit.requirement_ids)
    result = validate_unit_candidate(unit, deterministic_bom_candidate(unit, state), state, {})
    realized_jumpers = 0
    for group in result["groups"]:
        record = physical_inventory_record(
            mpn=group.get("mpn"), symbol=group["symbol"], footprint=group["footprint"],
        )
        if reviewed_record_realizes_class(record, "jumper"):
            realized_jumpers += group["quantity"]
    assert realized_jumpers == 1


def test_fused_distribution_witness_requires_every_compiled_branch():
    requirement = {
        "id": "distribution", "sheet": "POWER", "role": "power_input",
        "family": "fused-power-distribution",
        "parameters": {"channels": 2, "input_voltage_v": 7.4, "source_current_a": 0.5},
        "ports": {"input": "BAT", "gnd": "GND", "output1": "OUT1", "output2": "OUT2"},
        "obligations": [_physical("fused-outputs", "fused-power-distribution")],
    }
    state = _bom_state([requirement], sheets=("POWER",))
    (unit,) = plan_stage_work_units("bom", state, {})
    candidate = deterministic_bom_candidate(unit, state)
    validate_unit_candidate(unit, candidate, state, {})
    broken = json.loads(json.dumps(candidate))
    branch_fuses = next(
        group for group in broken["groups"] if group["mpn"] == "MF-MSMF050/30X-2"
    )
    branch_fuses["quantity"] = 1
    repaired = validate_unit_candidate(unit, broken, state, {})
    expected_branch_quantity = next(
        group["quantity"]
        for group in candidate["groups"]
        if group.get("mpn") == "MF-MSMF050/30X-2"
    )
    assert next(
        group["quantity"]
        for group in repaired["groups"]
        if group.get("mpn") == "MF-MSMF050/30X-2"
    ) == expected_branch_quantity

    from kicraft.design.models import BOM, Architecture, CircuitRequirement, Sheet
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    architecture = Architecture(
        sheets=[Sheet(name="POWER", stem="POWER", function="fused distribution")],
        power_nets=[],
        inter_sheet_nets=[],
        requirements=[CircuitRequirement.model_validate(requirement)],
    )
    bom = BOM.model_validate(
        probe_architecture_construction(
            {"architecture": architecture.model_dump(mode="json"), "bom": {"parts": []}}
        )
    )
    assert check_requirement_physical_realization(architecture, bom).ok
    partial = bom.model_copy(
        update={
            "parts": [
                part
                for part in bom.parts
                if not (part.lowering_role == "branch_fuse" and part.lowering_index == 1)
            ]
        }
    )
    assert not check_requirement_physical_realization(architecture, partial).ok


def test_resistance_parser_accepts_separated_tolerance_and_rating_suffixes():
    from kicraft.design.synthesis.validation import _resistance_ohms

    assert _resistance_ohms("10k 1%") == 10_000
    assert _resistance_ohms("5.9k 1%") == 5_900
    assert _resistance_ohms("4k7 1% 0.1W") == 4_700
    assert _resistance_ohms("1kΩ, 1%") == 1_000
    assert _resistance_ohms("10k±1%") is None
    assert _resistance_ohms("10kfoo") is None
    assert _resistance_ohms("3V3") is None


def test_model_private_lowerer_metadata_cannot_satisfy_a_physical_obligation():
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "terminal",
            "sheet": "A",
            "role": "connector",
            "family": "unlowered-terminal",
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "thermocouple",
                    "component_class": "thermocouple-input",
                }
            ],
        }
    ]
    unit = StageWorkUnit("bom-r000", "bom", "A", requirement_ids=("terminal",))
    group = {
        **_group("terminal", "A", prefix="J"),
        "value": "WJ126V-5.0-2P",
        "mpn": "WJ126V-5.0-02P-14-00A",
        "symbol": "screw-terminal-5mm-2p:WJ126V-5.0-2P",
        "footprint": "screw-terminal-5mm-2p:CONN-TH_WJ126V-5.0-2P",
    }

    with pytest.raises(WorkUnitValidationError) as caught:
        validate_unit_candidate(
            unit,
            {
                "groups": [group],
                "_lowerer_id": "screw-terminal@1",
                "_lowering_requirement_id": "terminal",
            },
            state,
            {},
        )

    assert caught.value.defects["physical-obligation-unfulfilled"]


def test_binding_post_order_code_is_an_exact_declared_owner():
    from kicraft.server.stage_work_units import _group_matches_requirement_identity

    requirement = {"id": "terminal", "exact_part": "keystone-8734"}
    binding_post = BomComponentGroup(
        id="terminal",
        sheet="INPUT",
        reference_prefix="J",
        quantity=1,
        value="Keystone 8734",
        symbol="keystone-8734-binding-post:Keystone_8734",
        footprint="keystone-8734-binding-post:Keystone_8734",
        mpn="8734",
    )

    assert _group_matches_requirement_identity(binding_post, requirement)
    assert not _group_matches_requirement_identity(
        binding_post.model_copy(
            update={
                "symbol": "Connector_Generic:Conn_01x01",
                "footprint": "Connector_PinSocket_2.54mm:PinSocket_1x01_P2.54mm_Vertical",
            }
        ),
        requirement,
    )


def test_declared_interface_accepts_only_a_compiler_matched_fpc_owner():
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    fpc = {
        "id": "fpc",
        "sheet": "BREAKOUT",
        "role": "connector",
        "family": "fpc-connector",
        "parameters": {"pitch_mm": 0.5},
        "ports": {f"pin{index}": f"NET{index}" for index in range(1, 25)},
    }
    breakout = {
        "id": "breakout",
        "ports": {f"contact{index}": f"NET{index}" for index in range(1, 25)},
        "obligations": [],
        "declared_interface": {
            "ports": [{"key": "contact1", "pin": "1", "direction": "bidirectional"}]
        },
    }
    artifact = lower_requirement(CircuitRequirement.model_validate(fpc))
    assert artifact is not None
    lowered = artifact.groups[0]
    owner = BomComponentGroup(
        id="fpc",
        sheet="BREAKOUT",
        reference_prefix=lowered.reference_prefix,
        quantity=lowered.quantity,
        value=lowered.value,
        symbol=lowered.symbol,
        footprint=lowered.footprint,
        mpn=lowered.mpn,
    )

    assert (
        _requirement_obligation_defects([breakout], [owner], compiler_requirements=[fpc])[
            "declared-interface-unrealized"
        ]
        == []
    )
    assert _requirement_obligation_defects(
        [breakout], [owner.model_copy(update={"mpn": "WRONG"})], compiler_requirements=[fpc]
    )["declared-interface-unrealized"] == [
        "breakout: declared interface needs one identified hardware owner"
    ]


@pytest.mark.parametrize("identity", ["TL3342F260QG", "KMR232NGULCLFS"])
def test_a_class_family_requirement_owns_the_reviewed_part_that_implements_it(identity):
    """Class ownership follows reviewed hardware, not a machine-local import cache."""
    from kicraft.server.stage_work_units import _requirement_obligation_defects
    from kicraft.design.part_identity import reviewed_part

    record = reviewed_part(identity)

    reset = {
        "id": "reset",
        "sheet": "MCU",
        "role": "user_io",
        "family": "push-button",
        "exact_part": None,
        "ports": {"signal": "RESET_N"},
        "obligations": [
            {"kind": "physical", "original_obligation_id": "reset-button",
             "component_class": "push-button"}
        ],
        "declared_interface": {
            "ports": [{"key": "signal", "pin": "1", "direction": "passive"}]
        },
    }

    def button(**overrides):
        fields = {
            "id": "reset_button",
            "sheet": "MCU",
            "reference_prefix": "SW",
            "quantity": 1,
            "value": record.identity,
            "symbol": record.symbol,
            "footprint": record.footprint,
            "mpn": record.identity,
            **overrides,
        }
        return BomComponentGroup(**fields)

    assert _requirement_obligation_defects([reset], [button()]) == {
        "physical-obligation-unfulfilled": [],
        "declared-interface-unrealized": [],
    }

    # A group whose symbol/footprint resolve to no reviewed record does not implement the class,
    # so there is still no identified owner.
    unreviewed = button(
        value="reset button",
        symbol="Switch:SW_Push",
        footprint="Button_Switch_SMD:SW_Push_1P1T_NO_E-Switch_TL3301NxxxxxG",
        mpn=None,
    )
    assert _requirement_obligation_defects([reset], [unreviewed])[
        "declared-interface-unrealized"
    ]

    # A requirement that pins a device keeps identity-only resolution: a different part of the
    # same class must not be adopted as the named device's implementation.
    pinned = {**reset, "exact_part": "S2B-PH-SM4-TB(LF)(SN)"}
    assert _requirement_obligation_defects([pinned], [button()])[
        "declared-interface-unrealized"
    ]


def test_a_claimed_pin_name_resolves_against_the_symbols_own_published_contacts():
    """A claim that states the name its datasheet uses resolves to that one published contact.

    Live `thermocouple-amp` (2026-09-30, three campaigns apart): the MAX31855 requirement's
    declared interface claimed `cs` on pin `'CS'` and `vcc` on pin `'3V'`. The symbol
    (`Sensor_Temperature:MAX31855KASA`) publishes `~{CS}` and `V_{CC}`, so an exact comparison
    refused both, the unit exhausted its repair rounds, and the design never delivered. The
    symbol's own markup is now folded for comparison -- a normalization of the name the part
    publishes, never a guess at a different contact -- and a claim that still resolves to
    nothing is refused with the published contact set named, so the repair is mechanical.
    """
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    def requirement(pin: str | None, key: str = "cs", family: str = "thermocouple-converter"):
        return {
            "id": "max31855",
            "sheet": "SENSOR",
            "role": "sensor",
            "family": family,
            "exact_part": None,
            "ports": {"vcc": "+3V3"},
            "obligations": [
                {"kind": "physical", "original_obligation_id": family,
                 "component_class": family}
            ],
            "declared_interface": {
                "ports": [{"key": key, "pin": pin, "direction": "passive",
                           "function": "carries the signal"}]
            },
        }

    converter = BomComponentGroup(
        id="max31855",
        sheet="SENSOR",
        reference_prefix="U",
        quantity=1,
        value="MAX31855KASA+",
        symbol="Sensor_Temperature:MAX31855KASA",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        mpn="MAX31855KASA+",
    )
    published = (
        "contacts=[('1', 'GND'), ('2', 'T-'), ('3', 'T+'), ('4', 'VCC'), "
        "('5', 'SCK'), ('6', 'CS'), ('7', 'SO'), ('8', 'NC')]"
    )

    for pin, key in (("6", "cs"), ("CS", "cs"), ("~{CS}", "cs"), ("VCC", "vcc")):
        assert _requirement_obligation_defects([requirement(pin, key)], [converter])[
            "declared-interface-unrealized"
        ] == [], (pin, key)

    # A rail voltage is not a published contact: still refused, and the refusal names the
    # contacts the draft may state instead.
    refused = _requirement_obligation_defects([requirement("3V", "vcc")], [converter])[
        "declared-interface-unrealized"
    ]
    assert len(refused) == 1 and "claimed pin '3V' is not in" in refused[0]
    assert published in refused[0]

    absent = _requirement_obligation_defects([requirement(None, "vcc")], [converter])[
        "declared-interface-unrealized"
    ]
    assert len(absent) == 1 and "claim states no pin number" in absent[0]
    assert published in absent[0]

    # A name two published contacts share is still ambiguous and refused, markup or not.
    resistor = BomComponentGroup(
        id="r1",
        sheet="SENSOR",
        reference_prefix="R",
        quantity=1,
        value="10k",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
    )
    ambiguous = _requirement_obligation_defects(
        [requirement("~", "load", family="resistor-0603")], [resistor]
    )["declared-interface-unrealized"]
    assert len(ambiguous) == 1 and "is not a unique contact either" in ambiguous[0]


def test_declared_interface_uses_every_unit_of_one_physical_amplifier():
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    amplifier = BomComponentGroup(
        id="amplifier",
        sheet="ANALOG",
        reference_prefix="U",
        quantity=1,
        value="LM358",
        mpn="LM358",
        symbol="Amplifier_Operational:LM358",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
    )
    requirement = {
        "id": "amplifier",
        "family": "lm358",
        "exact_part": "LM358",
        "obligations": [],
        "declared_interface": {
            "ports": [
                {"key": "b_noninverting", "pin": "5", "direction": "input"},
                {"key": "b_inverting", "pin": "6", "direction": "input"},
                {"key": "b_output", "pin": "7", "direction": "output"},
                {"key": "imaginary", "pin": "9", "direction": "input"},
            ]
        },
    }
    defects = _requirement_obligation_defects([requirement], [amplifier])[
        "declared-interface-unrealized"
    ]
    assert len(defects) == 1
    assert "amplifier:imaginary:" in defects[0]





def test_pin_less_declared_interface_claim_is_refused_by_name(monkeypatch):
    """A claim without a pin number cannot be verified; say that, not "pin None".

    The canary (2026-09-17, `lora-node`) reported `mcu:vdd: claimed pin None is not in
    stm32l031…`, which reads as a wrong pin rather than a missing one, while the stage skill
    asked for a claim with no pin at all.
    """
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    symbol = _group_for("stm32l031k6t6").symbol
    requirement = {
        "id": "mcu",
        "family": "stm32l0-mcu",
        "exact_part": "STM32L031K6T6",
        "obligations": [],
        "declared_interface": {
            "ports": [
                {"key": "vdd", "direction": "power", "function": "logic supply"},
                {"key": "pa9", "pin": "99", "direction": "output", "function": "uart tx"},
            ]
        },
    }
    group = _group_for("stm32l031k6t6")

    defects = _requirement_obligation_defects([requirement], [group])[
        "declared-interface-unrealized"
    ]

    assert any("vdd" in row and "states no pin number" in row for row in defects), defects
    assert any("pa9" in row and "claimed pin '99'" in row for row in defects), defects
    assert not any("claimed pin None" in row for row in defects)
    assert symbol


def test_declared_interface_claim_may_name_a_pin_by_its_symbol_name(monkeypatch):
    """A symbol names a contact twice; a claim may use either name.

    The 2026-09-19 baseline's BOM deaths were dominated by correct claims read as wrong pins:
    a draft wrote `pin: "VIN"` for the TPS5430DDA or `"VDD"` for the MCP23017-E_SO, the check
    compared that against the symbol's pin *numbers* and refused every one of them. The
    synthesis side already resolves a claimed selector against the pin names
    (`validation._declared_port_pin`); the BOM realization check must too, and refuse only a
    string that is neither a number nor one unique pin name.
    """
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    group = BomComponentGroup(
        id="mcp",
        sheet="GPIO",
        reference_prefix="U",
        quantity=1,
        value="MCP23017T-E/SS",
        symbol="mcp23017t-e-ss:MCP23017T-E_SS",
        footprint="mcp23017t-e-ss:SSOP-28_L10.2-W5.3-P0.65-LS7.8-BL",
        mpn="MCP23017T-E/SS",
    )
    requirement = {
        "id": "mcp23017",
        "family": "mcp23017",
        "exact_part": "MCP23017T-E/SS",
        "obligations": [],
        "declared_interface": {
            "ports": [
                {"key": "vdd", "pin": "VDD", "direction": "power", "function": "logic supply"},
                {"key": "gnd", "pin": "9", "direction": "power", "function": "ground"},
                # `RESET` IS this symbol's own published name for pin 18 (`~{RESET}`), so the
                # markup-folded comparison resolves it; only a string that names no contact at
                # all is refused.
                {"key": "reset", "pin": "NRESET", "direction": "input", "function": "not a pin"},
            ]
        },
    }

    defects = _requirement_obligation_defects([requirement], [group])[
        "declared-interface-unrealized"
    ]

    assert not any("vdd" in row for row in defects), defects
    assert not any("gnd" in row for row in defects), defects
    assert any("reset" in row and "claimed pin 'NRESET'" in row for row in defects), defects


@pytest.mark.parametrize("split_groups", [False, True])
def test_identical_connector_grouping_preserves_pin_and_quantity_checks(split_groups):
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    group = BomComponentGroup(
        id="sensor_jst", sheet="INTERFACE", reference_prefix="J", quantity=2,
        value="B2B-XH-A(LF)(SN)", mpn="B2B-XH-A(LF)(SN)",
        symbol="b2b-xh-a-lf-sn:B2B-XH-A",
        footprint="b2b-xh-a-lf-sn:CONN-TH_B2B-XH-A-LF-SN",
    )
    groups = [
        group.model_copy(update={"quantity": 1}),
        group.model_copy(update={"id": "output_jst", "quantity": 1}),
    ] if split_groups else [group]
    requirement = {
        "id": "sensor", "family": "jst-xh-connector",
        "exact_part": "B2B-XH-A(LF)(SN)",
        "obligations": [
            {"kind": "physical", "original_obligation_id": "jst",
             "component_class": "jst-xh-connector"},
            {"kind": "quantity", "original_obligation_id": "jst-count",
             "subject": "jst-xh-connector", "minimum": 2},
        ],
        "declared_interface": {
            "ports": [{"key": "signal", "pin": "1", "direction": "passive"}],
        },
    }
    assert _requirement_obligation_defects([requirement], groups) == {
        "physical-obligation-unfulfilled": [], "declared-interface-unrealized": [],
    }
    requirement["declared_interface"]["ports"][0]["pin"] = "3"
    defects = _requirement_obligation_defects([requirement], groups)
    assert any("claimed pin '3'" in row for row in defects["declared-interface-unrealized"])
    short = _requirement_obligation_defects(
        [requirement], [group.model_copy(update={"quantity": 1})],
    )
    assert any("requires 2 real" in row for row in short["physical-obligation-unfulfilled"])





def test_board_fact_obligations_are_not_bom_component_demands():
    """A fabrication feature and an absent class never demand a BOM group.

    The demand side reads `physical` rows only (the plan's Phase D step 3). A `negative` row
    naming a class the unit *does* emit must not be reported either: as an unowned demand it
    would read "requires 1 real <class>, found 1", and no group can ever implement an absence.
    """
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    requirement = {
        "id": "led_driver",
        "family": "led-cc-driver",
        "obligations": [
            {
                "kind": "fabrication",
                "original_obligation_id": "copper_heatsink_area",
                "feature": "copper-area",
                "minimum": 300,
                "unit": "mm2",
            },
            {
                "kind": "negative",
                "original_obligation_id": "no_microcontroller",
                "absent_class": "usb-c-receptacle",
            },
        ],
    }
    # The group is a reviewed usb-c-receptacle: exactly the class the negative row forbids.
    present = _group_for("12401610e4#2a")

    defects = _requirement_obligation_defects([requirement], [present])

    assert defects == {
        "physical-obligation-unfulfilled": [],
        "declared-interface-unrealized": [],
    }


def _usb_breakout_state():
    """One family-backed requirement (typed lowerer) with a declared part obligation."""
    state = _state()
    state["architecture"]["requirements"] = [
        {
            "id": "usb",
            "sheet": "A",
            "role": "connector",
            "family": "usb-c-breakout",
            "ports": {"vbus": "VBUS", "gnd": "GND"},
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "usb-c-input",
                    "component_class": "usb-c-receptacle",
                }
            ],
        }
    ]
    return state


def _usb_breakout_unit():
    return StageWorkUnit("bom-usb", "bom", "A", requirement_ids=("usb",))


def _unreviewed_usb_receptacle():
    return {
        **_group("usb_c", "A", prefix="J"),
        "value": "USB_C_Receptacle_USB2.0_16P",
        "symbol": "Connector:USB_C_Receptacle_USB2.0_16P",
        "footprint": "Connector_USB:USB_C_Receptacle_USB2.0_16P_P2.50mm",
    }


def _lowered_usb_receptacle():
    from kicraft.design.lowering import lower_requirement

    group = lower_requirement(
        {
            "id": "usb",
            "sheet": "A",
            "role": "connector",
            "family": "usb-c-breakout",
            "ports": {"vbus": "VBUS", "gnd": "GND"},
        }
    ).groups[0]
    return {
        **_group("usb_c", "A", prefix=group.reference_prefix),
        "value": group.value,
        "symbol": group.symbol,
        "footprint": group.footprint,
        "mpn": group.mpn,
    }


def test_real_usb_lowerer_candidate_keeps_an_mpn_equal_to_its_value():
    """A deterministic USB artifact must not lose its true order code in cleanup."""
    unit = _usb_breakout_unit()
    state = _usb_breakout_state()
    state["architecture"]["requirements"][0]["exact_part"] = "12401610E4#2A"
    candidate = deterministic_bom_candidate(unit, state)

    assert candidate is not None
    expected = candidate["groups"][0]
    assert expected["mpn"] == expected["value"] == "12401610E4#2A"

    validated = validate_unit_candidate(unit, candidate, state, {})

    assert validated["groups"][0]["mpn"] == expected["mpn"]


@pytest.mark.parametrize("exact_part", ["12401610e4#2a", "12401610e4-2a"])
def test_breakout_receptacle_requirement_is_compiler_owned_work(exact_part):
    """The recorded shape: the breakout's receptacle is the compiler's, not the model's.

    usb-c-full-breakout runs consolidation_r15 (code `12401610e4#2a`) and consolidation_r7 (the
    hyphen spelling) planned this requirement as an *llm* unit, so the parts stage asked the model
    to author the one reviewed receptacle identity no part catalogue exposes: the unreviewed
    candidate failed `missing-requirement-implementation` + `physical-obligation-unfulfilled`,
    and the reviewed `TYPE-C-31-M-12` substitution failed `model_authored_protected_identity` --
    a refusal that names no reachable shape, so the unit exhausted its repairs and the brief
    never delivered. The family rewrite dropped `usb-c-breakout@1`; with it kept, the same state
    plans the requirement as a lowerer unit and compiles both stages without a provider.
    """
    state = _probe_usb_breakout_state()
    requirement = state["architecture"]["requirements"][0]
    requirement["exact_part"] = exact_part
    requirement["ports"] = {"vbus": "VBUS", "gnd": "GND", "cc1": "CC1", "cc2": "CC2"}
    requirement["obligations"] = [_physical("usb_c_receptacle", "usb-c-receptacle")]

    (unit,) = plan_stage_work_units("bom", state, {})
    assert unit.requirement_ids == ("usb",)
    assert unit.planned_resolution_source == "lowerer"
    assert unit.lowerer_ids == ("usb-c-breakout@1",)

    candidate = deterministic_bom_candidate(unit, state)
    assert candidate is not None
    (group,) = validate_unit_candidate(unit, candidate, state, {})["groups"]
    assert (group["symbol"], group["footprint"]) == (
        "Connector:USB_C_Receptacle",
        "Connector_USB:USB_C_Receptacle_Amphenol_12401610E4-2A",
    )
    # The design's own spelling of the one reviewed device is carried.
    assert group["mpn"] == exact_part.upper()

    # The receptacle's pins are the compiler's too: the whole brief compiles with no provider.
    probed = probe_architecture_construction(state)
    assert probed is not None
    assert {part["ref"] for part in probed["parts"]} == {"J1"}


def test_a_model_receptacle_still_cannot_take_the_recipe_owned_identity():
    """Negative control: the rule stays narrow -- only the pinned reviewed part is owned.

    The pin that fixes this brief must not become a licence for a model-authored group to take
    over an identity a reviewed recipe owns (here `TYPE-C-31-M-12`, the USB-C sink connector), nor
    to substitute a different reviewed part for the one the requirement names.
    """
    from kicraft.design.recipes import protected_identity_matches
    from kicraft.server.stage_contracts import (
        BomComponentGroup,
        _requirement_owns_protected_group,
    )

    requirement = {
        "id": "usb",
        "role": "connector",
        "family": "usb-c-breakout",
        "exact_part": "12401610e4#2a",
    }
    substitution = BomComponentGroup.model_validate(
        {
            "id": "usb_c_receptacle",
            "reference_prefix": "J",
            "quantity": 1,
            "value": "12401610e4#2a USB-C full-contact receptacle",
            "symbol": "usb-c-16p:TYPE-C-31-M-12",
            "footprint": "usb-c-16p:USB-C_SMD-TYPE-C-31-M-12_1",
            "sheet": "A",
            "mpn": "TYPE-C-31-M-12",
        }
    )
    assert protected_identity_matches(substitution.mpn, substitution.symbol)
    assert not _requirement_owns_protected_group(substitution, [requirement])

    # The requirement does own its own pinned reviewed receptacle, and nothing else.
    pinned = _group_for("12401610e4#2a")
    assert _requirement_owns_protected_group(pinned, [requirement])
    assert not _requirement_owns_protected_group(
        pinned, [{**requirement, "exact_part": "USB4085-GF-A"}]
    )


def test_canonical_r2r_realization_requires_the_complete_lowered_topology():
    from kicraft.design.models import BOM, Architecture, CircuitRequirement, Sheet
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    requirement = CircuitRequirement.model_validate(
        {
            "id": "r2r",
            "sheet": "DAC",
            "role": "analog_block",
            "family": "r2r-ladder",
            "parameters": {"bits": 2, "r_value": 10000, "two_r_value": 20000},
            "ports": {"bit0": "BIT0", "bit1": "BIT1", "output": "OUT", "gnd": "GND"},
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "r2r-network",
                    "component_class": "resistor-network",
                }
            ],
        }
    )
    architecture = Architecture(
        sheets=[Sheet(name="DAC", stem="DAC", function="R-2R DAC")],
        power_nets=[],
        inter_sheet_nets=[],
        requirements=[requirement],
    )

    compiled = probe_architecture_construction(
        {"architecture": architecture.model_dump(mode="json"), "bom": {"parts": []}}
    )
    bom = BOM.model_validate(compiled)
    assert check_requirement_physical_realization(architecture, bom).ok
    assert not check_requirement_physical_realization(
        architecture, bom.model_copy(update={"parts": bom.parts[:-1]})
    ).ok
    assert not check_requirement_physical_realization(
        architecture, bom.model_copy(update={"connections": []})
    ).ok
    assert not check_requirement_physical_realization(
        architecture,
        bom.model_copy(update={"parts": [
            *bom.parts[:-1], bom.parts[-1].model_copy(update={"resolution_source": "llm"})
        ]}),
    ).ok


def test_physical_obligation_count_binds_through_the_writers_spelling():
    """Two BNC jacks asked for as "BNC connectors" are still two BNC jacks.

    The count row is prose and the class is kebab-case; 613 of 634 committed intents spelled
    them differently, so the exact-string comparison dropped the count and one jack passed.
    """
    from kicraft.design.part_identity import reviewed_part

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "Input and output connectors"}]
    state["architecture"]["requirements"] = [
        {
            "id": "panel",
            "sheet": "A",
            "role": "connector",
            "family": "custom-input-panel",
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "bnc",
                    "component_class": "bnc-connector",
                },
                {
                    "kind": "quantity",
                    "original_obligation_id": "bnc_count",
                    "subject": "BNC connectors",
                    "minimum": 2,
                },
            ],
        }
    ]
    unit = StageWorkUnit("bom-panel", "bom", "A", requirement_ids=("panel",))
    part = reviewed_part("KH-BNC50-3511")
    group = {
        **_group("coaxial", "A", prefix="J"),
        "quantity": 2,
        "value": "KH-BNC50-3511",
        "mpn": "KH-BNC50-3511",
        "symbol": part.symbol,
        "footprint": part.footprint,
    }

    assert (
        validate_unit_candidate(unit, {"groups": [group]}, state, {})["groups"][0]["quantity"] == 2
    )
    with pytest.raises(WorkUnitValidationError):
        validate_unit_candidate(unit, {"groups": [{**group, "quantity": 1}]}, state, {})




def test_a_refused_part_class_gets_a_typed_recommendation_from_the_decider():
    """The repair feedback names the group when exactly one group is the confident reading."""
    from kicraft.server.decision_layer import Answer

    state = _state()
    state["architecture"]["sheets"] = [{"name": "A", "function": "Resistor ladder"}]
    state["architecture"]["requirements"] = [
        {
            "id": "ladder",
            "sheet": "A",
            "role": "analog_block",
            "family": "custom-ladder",
            "obligations": [
                {
                    "kind": "physical",
                    "original_obligation_id": "post",
                    "component_class": "binding-post-terminal",
                }
            ],
        }
    ]
    unit = StageWorkUnit("bom-ladder", "bom", "A", requirement_ids=("ladder",))
    groups = [
        {
            **_group("series", "A", prefix="R"),
            "quantity": 7,
            "value": "10k",
            "symbol": "Device:R",
            "footprint": "Resistor_SMD:R_0603_1608Metric",
        },
        {
            **_group("branch", "A", prefix="R"),
            "quantity": 9,
            "value": "20k",
            "symbol": "Device:R",
            "footprint": "Resistor_SMD:R_0603_1608Metric",
        },
    ]

    # Without a decider the refusal is unchanged: no recommendation is invented.
    with pytest.raises(WorkUnitValidationError) as plain:
        validate_unit_candidate(unit, {"groups": groups}, state, {})
    assert plain.value.defects["physical-obligation-unfulfilled"]
    assert not any("bind the group" in row for row in plain.value.defects["physical-obligation-unfulfilled"])

    def decider(_state, questions):
        return {
            question.key: Answer(
                key=question.key,
                kind=question.kind,
                value=("series" in question.prompt),
                confidence=0.9,
            )
            for question in questions
        }

    with pytest.raises(WorkUnitValidationError) as answered:
        validate_unit_candidate(unit, {"groups": groups}, state, {}, decider=decider)
    rows = answered.value.defects["physical-obligation-unfulfilled"]
    assert any("binding-post-terminal" in row and "series" in row for row in rows), rows


def test_a_claimed_contact_the_symbol_does_not_publish_gets_a_recommendation():
    """A claim naming no published contact gets the reading, so the correction round is precise."""
    from kicraft.server.decision_layer import Answer
    from kicraft.server.stage_work_units import _requirement_obligation_defects

    requirement = {
        "id": "mcu",
        "family": "stm32l0-mcu",
        "exact_part": "STM32L031K6T6",
        "obligations": [],
        "declared_interface": {
            "ports": [{"key": "pa9", "pin": "99", "direction": "output", "function": "uart tx"}]
        },
    }
    group = _group_for("stm32l031k6t6")
    plain = _requirement_obligation_defects([requirement], [group])["declared-interface-unrealized"]
    assert plain and not any("reads as contact" in row for row in plain)

    def decider(_state, questions):
        return {
            question.key: Answer(
                key=question.key,
                kind=question.kind,
                value="1",
                confidence=0.9,
            )
            for question in questions
        }

    rows = _requirement_obligation_defects([requirement], [group], decider=decider)[
        "declared-interface-unrealized"
    ]
    assert any("reads as contact '1'" in row for row in rows), rows


def test_a_group_naming_a_reviewed_part_adopts_that_records_pair():
    """The gate compares the curated pair verbatim, so the pair comes from the record.

    Live walkthrough (2026-09-25): `status_led=Device:LED mpn=LTST-C190KGKT` with a pair the
    record does not publish reported "requires 1 real led, found 0" for seven repair rounds.
    """
    from kicraft.design.part_identity import reviewed_part
    from kicraft.server.stage_work_units import BomComponentGroup, _adopt_reviewed_library_pair

    record = reviewed_part("LTST-C190KGKT")
    group = BomComponentGroup.model_validate(
        {
            "id": "status_led",
            "reference_prefix": "D",
            "quantity": 1,
            "value": "green",
            "sheet": "STATUS INDICATOR",
            "symbol": "Device:LED",
            "footprint": "Device:LED",
            "mpn": "LTST-C190KGKT",
        }
    )
    adopted = _adopt_reviewed_library_pair(group)
    assert (adopted.symbol, adopted.footprint) == (record.symbol, record.footprint)

    # A group whose pair is already the record's, or whose MPN is unknown, is untouched.
    already = group.model_copy(update={"symbol": record.symbol, "footprint": record.footprint})
    assert _adopt_reviewed_library_pair(already) is already
    unknown = group.model_copy(update={"mpn": "NOT-A-REAL-MPN"})
    assert _adopt_reviewed_library_pair(unknown) is unknown


def test_a_connector_requirement_keeps_one_connector_group():
    """Its ports are the connector's contacts, not instances of it.

    Live walkthrough (2026-09-25): each actuator sheet emitted two JST-XH parts, four connectors
    for a brief that names two.
    """
    from kicraft.server.stage_work_units import BomComponentGroup, _keep_one_connector_group

    unit = StageWorkUnit("bom-r001", "bom", "ACTUATOR CONNECTOR 1", requirement_ids=("motor_a",))
    prompt_state = {"architecture": {"requirements": [{"id": "motor_a", "role": "connector"}]}}

    def group(group_id: str) -> BomComponentGroup:
        return BomComponentGroup.model_validate(
            {
                "id": group_id,
                "reference_prefix": "J",
                "quantity": 1,
                "value": "B2B-XH-A(LF)(SN)",
                "symbol": "b2b-xh-a-lf-sn:B2B-XH-A",
                "footprint": "b2b-xh-a-lf-sn:CONN-TH_B2B-XH-A-LF-SN",
                "sheet": "ACTUATOR CONNECTOR 1",
                "mpn": "B2B-XH-A(LF)(SN)",
            }
        )

    kept, dropped = _keep_one_connector_group([group("a"), group("b")], unit, prompt_state)
    assert [row.id for row in kept] == ["a"] and dropped == 1

    # A unit with several identical passives is untouched: only connector groups are deduplicated.
    resistor = BomComponentGroup.model_validate(
        {
            "id": "c1",
            "reference_prefix": "C",
            "quantity": 2,
            "value": "100nF",
            "symbol": "Device:C",
            "footprint": "Capacitor_SMD:C_0603_1608Metric",
            "sheet": "ACTUATOR CONNECTOR 1",
        }
    )
    regulator_unit = StageWorkUnit(
        "bom-s005", "bom", "REG", requirement_ids=("reg",)
    )
    assert _keep_one_connector_group(
        [resistor, resistor.model_copy(update={"id": "c2"})],
        regulator_unit,
        {"architecture": {"requirements": [{"id": "reg", "role": "regulator"}]}},
    )[1] == 0


def test_a_sheet_scoped_connector_unit_keeps_one_connector_too():
    """Units for a sheet with a single connector requirement carry no requirement ids."""
    from kicraft.server.stage_work_units import BomComponentGroup, _keep_one_connector_group

    unit = StageWorkUnit("bom-s002", "bom", "ACTUATOR CONNECTOR 1")
    prompt_state = {
        "architecture": {
            "requirements": [
                {"id": "motor_a", "role": "connector", "sheet": "ACTUATOR CONNECTOR 1"}
            ]
        }
    }
    group = BomComponentGroup.model_validate(
        {
            "id": "motor_a",
            "reference_prefix": "J",
            "quantity": 1,
            "value": "B2B-XH-A(LF)(SN)",
            "symbol": "b2b-xh-a-lf-sn:B2B-XH-A",
            "footprint": "b2b-xh-a-lf-sn:CONN-TH_B2B-XH-A-LF-SN",
            "sheet": "ACTUATOR CONNECTOR 1",
            "mpn": "B2B-XH-A(LF)(SN)",
        }
    )
    kept, dropped = _keep_one_connector_group(
        [group, group.model_copy(update={"id": "motor_a_2"})], unit, prompt_state
    )
    assert [row.id for row in kept] == ["motor_a"] and dropped == 1


def test_aggregate_stage_work_units_normalizes_provenance_and_owner_maps():
    state = _state()
    state["architecture"]["sheets"] = [{"name": "A"}]
    unit = StageWorkUnit("bom-s000", "bom", "A")
    candidate = validate_unit_candidate(unit, {"groups": [_group("bias", "A")]}, state, {})

    normalized, ref_to_unit, pin_to_unit, ref_to_unit_ids, expanded = aggregate_stage_work_units(
        "bom",
        (unit,),
        {unit.unit_id: candidate},
        state,
        unit_sources={unit.unit_id: "llm"},
    )

    assert expanded == 1
    assert pin_to_unit == ref_to_unit_ids == {}
    assert ref_to_unit == {"R1": unit.unit_id}
    part = normalized["parts"][0]
    assert part["ref"] == "R1"
    assert part["sheet"] == "A"
    assert part["resolution_source"] == "llm"
    assert part["resolution_id"] == unit.unit_id


def _probe_usb_breakout_state():
    state = _usb_breakout_state()
    state["architecture"].update(
        sheets=[{"name": "BREAKOUT", "function": "USB-C breakout"}],
        power_nets=["VBUS", "GND"],
        inter_sheet_nets=[],
    )
    state["architecture"]["requirements"][0]["sheet"] = "BREAKOUT"
    return state


def test_bom_lowerer_plan_declares_executable_lowerer_provenance():
    state = _probe_usb_breakout_state()

    (unit,) = plan_stage_work_units("bom", state, {})
    candidate = deterministic_bom_candidate(unit, state)

    assert candidate is not None
    assert unit.planned_resolution_source == "lowerer"
    assert unit.lowerer_ids == (candidate["_lowerer_id"],)


def test_probe_architecture_construction_composes_recipe_and_lowerer_without_mutation():
    state = _probe_usb_breakout_state()
    state["architecture"].update(
        sheets=[
            {"name": "POWER", "function": "USB-C 5V power input"},
            {"name": "BREAKOUT", "function": "USB-C breakout"},
        ],
        requirements=[
            {
                "id": "sink",
                "sheet": "POWER",
                "role": "power_input",
                "family": "usb-c-power-sink",
                "ports": {"vbus": "VBUS", "gnd": "GND"},
            },
            state["architecture"]["requirements"][0],
        ],
        recipe_selections=[
            {
                "recipe": "usb-c-5v-sink@2",
                "instance": "sink",
                "sheets": {"power": "POWER"},
                "port_bindings": {"vbus": "VBUS", "gnd": "GND"},
                "requirement_ids": ["sink"],
            }
        ],
    )
    before = json.loads(json.dumps(state))

    probed = probe_architecture_construction(state)

    assert probed is not None
    assert state == before
    assert any(part.get("recipe_id") for part in probed["parts"])
    assert {
        part.get("lowering_requirement_id")
        for part in probed["parts"]
        if part.get("resolution_source") == "lowerer"
    } == {"usb"}
    assert "connections" in probed and "no_connect_pins" in probed
    recipe_pins = {
        (row["ref"], row["pin"]): row.get("net")
        for manifest in probed["recipe_ownership"] for row in manifest["pins"]
    }
    lowerer_pins = {
        (row["ref"], row["pin"]): row.get("net")
        for row in probed["lowerer_ownership"]
    }
    assert recipe_pins and lowerer_pins
    assert recipe_pins.keys().isdisjoint(lowerer_pins)
    connected = {
        (endpoint["ref"], endpoint["pin"]): connection["net_name"]
        for connection in probed["connections"] for endpoint in connection["endpoints"]
    }
    assert all(connected[pin] == net for pin, net in recipe_pins.items() if net is not None)
    assert all(connected[pin] == net for pin, net in lowerer_pins.items() if net is not None)


@pytest.mark.parametrize("contacts", [2, 6])
def test_validated_header_retains_canonical_pin_graph_through_bom_aggregation(contacts):
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.synthesis.validation import _invalid_lowerer_ownership

    state = _state()
    state["architecture"]["sheets"] = [
        {"name": "A", "stem": "A", "function": "Expose the declared connector contacts"}]
    state["architecture"]["requirements"] = [{
        "id": "header", "sheet": "A", "role": "connector", "family": "pin-header",
        "parameters": {"rows": 1, "gender": "male"},
        "ports": {f"pin{i}": f"SIGNAL_{i}" for i in range(1, contacts + 1)},
    }]
    units = plan_stage_work_units("bom", state, {})
    candidates = {
        unit.unit_id: validate_unit_candidate(
            unit, deterministic_bom_candidate(unit, state), state, {})
        for unit in units
    }
    payload, *_ = aggregate_stage_work_units(
        "bom", units, candidates, state,
        unit_sources={unit.unit_id: "lowerer" for unit in units})
    bom = BOM.model_validate(payload)
    architecture = Architecture.model_validate(state["architecture"])
    assert _invalid_lowerer_ownership(architecture, bom) == []
    actual = {
        (endpoint.ref, endpoint.pin): connection.net_name
        for connection in bom.connections for endpoint in connection.endpoints
    }
    assert actual == {
        (bom.parts[0].ref, str(i)): f"SIGNAL_{i}" for i in range(1, contacts + 1)}
    bom.connections[0].net_name = "WRONG_NET"
    assert _invalid_lowerer_ownership(architecture, bom) == [
        f"{bom.parts[0].ref}.{i}" for i in range(1, contacts + 1)]


@pytest.mark.parametrize("case", ["mixed-sheet", "wrong-sheet", "project-local"])
def test_hall_bom_inventory_preserves_model_owned_wiring(case, tmp_path, monkeypatch, capsys):
    from shutil import copyfile
    from types import SimpleNamespace

    from kicraft.design.cli_app import _cmd_stage_prep, _unresolved_symbols
    from kicraft.design.models import Architecture, BOM
    from kicraft.design.synthesis.symbol_library import DEFAULT_KICAD_SYMBOL_DIR
    from kicraft.design.synthesis.validation import check_inter_sheet_nets_realized

    project = tmp_path / "project"
    metadata = project / ".kicraft"
    metadata.mkdir(parents=True)
    elsewhere = tmp_path / "process-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    library = "Amplifier_Operational"
    if case == "project-local":
        library = "hall-local"
        bundle = metadata / "parts" / library
        bundle.mkdir(parents=True)
        copyfile(
            DEFAULT_KICAD_SYMBOL_DIR / "Amplifier_Operational.kicad_sym",
            bundle / f"{library}.kicad_sym",
        )

    state = _state()
    state["architecture"].update(
        sheets=[
            {"name": "A", "stem": "A", "function": "Hall amplifier and trim"},
            {"name": "B", "stem": "B", "function": "Hall input header"},
        ],
        power_nets=["+3V3", "GND"],
        inter_sheet_nets=[{
            "name": "HALL_IN",
            "endpoints": [{"sheet": "B", "direction": "output"},
                          {"sheet": "A", "direction": "input"}],
        }],
        requirements=[
            {
                "id": "trim", "sheet": "A", "role": "user_io",
                "family": "trim-potentiometer", "exact_part": "3296W-1-103LF",
                "ports": {"end_a": "HALL_OUT", "wiper": "FEEDBACK"},
            },
            {
                "id": "header", "sheet": "B", "role": "connector", "family": "pin-header",
                "parameters": {"rows": 1, "gender": "male"},
                "ports": {"pin1": "HALL_IN", "pin2": "GND"},
            },
            {
                "id": "amp", "sheet": "B" if case == "wrong-sheet" else "A",
                "role": "analog_block", "family": "op-amp", "exact_part": "TLV9062IDR",
                "ports": {"input_noninv": "HALL_IN", "input_inv": "FEEDBACK", "output": "HALL_OUT"},
            },
        ],
    )
    units = plan_stage_work_units("bom", state, {})
    candidates, sources = {}, {}
    for unit in units:
        draft = deterministic_bom_candidate(unit, state)
        sources[unit.unit_id] = "lowerer" if draft is not None else "llm"
        if draft is None:
            draft = {"groups": [{
                **_group("amp", unit.sheet, prefix="U"),
                "mpn": "TLV9062IDR", "value": "TLV9062IDR",
                "symbol": f"{library}:TLV9062",
                "footprint": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            }]}
        candidates[unit.unit_id] = validate_unit_candidate(unit, draft, state, {})

    if case == "wrong-sheet":
        with pytest.raises(ValueError, match="deterministic_endpoint_unrealizable.*A:HALL_IN"):
            aggregate_stage_work_units(
                "bom", units, candidates, state, unit_sources=sources, project_root=project,
            )
        return

    bom, *_ = aggregate_stage_work_units(
        "bom", units, candidates, state, unit_sources=sources, project_root=project,
    )
    trimmer = next(part["ref"] for part in bom["parts"] if part["mpn"] == "3296W-1-103LF")
    amp = next(part["ref"] for part in bom["parts"] if part["mpn"] == "TLV9062IDR")
    locked = {(row["ref"], row["pin"]): row.get("net") for row in bom["lowerer_ownership"]}
    assert {pin: net for (ref, pin), net in locked.items() if ref == trimmer} == {
        "1": "HALL_OUT", "2": "FEEDBACK", "3": None,
    }
    assert not _unresolved_symbols(BOM.model_validate(bom), project)
    assert all(ref != amp for ref, _ in locked)

    wiring_state = {**state, "bom": bom}
    state_path = metadata / "state.json"
    state_path.write_text(json.dumps(wiring_state))
    assert _cmd_stage_prep(SimpleNamespace(stage="wiring", state=state_path)) == 0
    extras = json.loads(capsys.readouterr().out)["extras"]
    (unit,) = plan_stage_work_units("wiring", wiring_state, extras)
    assert set(unit.expected_pins) == {(amp, str(pin)) for pin in range(1, 9)}
    nets = ("HALL_OUT", "FEEDBACK", "HALL_IN", "GND", "GND", "LOOP_B", "LOOP_B", "+3V3")
    pins = [{"ref": amp, "pin": str(pin), "net": net} for pin, net in enumerate(nets, 1)]
    candidate = validate_unit_candidate(unit, {"pins": pins}, wiring_state, extras)
    wiring, *_ = aggregate_stage_work_units(
        "wiring", (unit,), {unit.unit_id: candidate}, wiring_state,
        unit_sources={unit.unit_id: "llm"}, project_root=project,
    )
    realized = BOM.model_validate({**bom, **wiring})
    architecture = Architecture.model_validate(state["architecture"])
    assert check_inter_sheet_nets_realized(architecture, realized).ok
    realized.connections = [
        conn for conn in realized.connections if (conn.sheet, conn.net_name) != ("A", "HALL_IN")
    ]
    result = check_inter_sheet_nets_realized(architecture, realized)
    assert not result.ok
    assert result.name.startswith("9.14")
    assert any("'HALL_IN' crosses into sheet 'A'" in offender for offender in result.offenders)


def test_lowerer_bom_ownership_drives_wiring_normalization_and_locks():
    from kicraft.design.models import BOM
    from kicraft.server.stage_contracts import _normalize_stage_response

    state = _probe_usb_breakout_state()
    units = plan_stage_work_units("bom", state, {})
    candidates = {
        unit.unit_id: validate_unit_candidate(
            unit, deterministic_bom_candidate(unit, state), state, {}
        )
        for unit in units
    }
    bom, _, _, _, _ = aggregate_stage_work_units(
        "bom", units, candidates, state,
        unit_sources={unit.unit_id: "lowerer" for unit in units},
    )
    BOM.model_validate(bom)
    # A purported lowerer pin must belong to the actual lowerer part and
    # requirement, not merely carry a plausible ownership label.
    for defect in ("model_part", "recipe_part", "wrong_owner", "wrong_requirement",
                   "missing_requirement", "missing_role"):
        forged = json.loads(json.dumps(bom))
        row = forged["lowerer_ownership"][0]
        part = next(part for part in forged["parts"] if part["ref"] == row["ref"])
        if defect == "model_part":
            part["resolution_source"] = "llm"
        elif defect == "recipe_part":
            part["resolution_source"] = "recipe"
        elif defect == "wrong_owner":
            row["owner_id"] = "different-lowerer@1"
        elif defect == "wrong_requirement":
            row["requirement_id"] = "other-requirement"
        elif defect == "missing_requirement":
            row["requirement_id"] = None
        else:
            part["lowering_role"] = None
        with pytest.raises(ValueError):
            BOM.model_validate(forged)
    endpoints = {
        (endpoint["ref"], endpoint["pin"]): connection["net_name"]
        for connection in bom["connections"] for endpoint in connection["endpoints"]
    }
    normalized, _ = _normalize_stage_response("wiring", {"pins": []}, {**state, "bom": bom})
    assert {
        (connection["sheet"], connection["net_name"], endpoint["ref"], endpoint["pin"])
        for connection in normalized["connections"] for endpoint in connection["endpoints"]
    } == {
        (connection["sheet"], connection["net_name"], endpoint["ref"], endpoint["pin"])
        for connection in bom["connections"] for endpoint in connection["endpoints"]
    }
    assert {(row["ref"], row["pin"]) for row in normalized["no_connect_pins"]} == {
        (row["ref"], row["pin"]) for row in bom["no_connect_pins"]
    }
    ref, pin = next(iter(endpoints))
    with pytest.raises(ValueError):
        _normalize_stage_response(
            "wiring", {"pins": [{"ref": ref, "pin": pin, "net": "OTHER"}]},
            {**state, "bom": bom},
        )


def test_probe_architecture_construction_composes_recipe_only_without_mutation():
    state = _state()
    state["architecture"].update(
        sheets=[{"name": "POWER", "function": "USB-C 5V power input"}],
        requirements=[
            {
                "id": "sink",
                "sheet": "POWER",
                "role": "power_input",
                "family": "usb-c-power-sink",
                "ports": {"vbus": "VBUS", "gnd": "GND"},
            }
        ],
        power_nets=["VBUS", "GND"],
        recipe_selections=[
            {
                "recipe": "usb-c-5v-sink@2",
                "instance": "sink",
                "sheets": {"power": "POWER"},
                "port_bindings": {"vbus": "VBUS", "gnd": "GND"},
                "requirement_ids": ["sink"],
            }
        ],
    )
    before = json.loads(json.dumps(state))

    probed = probe_architecture_construction(state)

    assert probed is not None
    assert state == before
    assert probed["parts"] and all(part.get("recipe_id") for part in probed["parts"])
    assert "connections" in probed and "no_connect_pins" in probed


def test_probe_architecture_construction_handles_repeated_lowerer_instances_in_isolation():
    state = _probe_usb_breakout_state()
    second = json.loads(json.dumps(state["architecture"]["requirements"][0]))
    second.update(
        id="usb_b",
        sheet="BREAKOUT B",
        ports={"vbus": "VBUS_B", "gnd": "GND"},
    )
    state["architecture"].update(
        sheets=[
            {"name": "BREAKOUT A", "function": "USB-C breakout"},
            {"name": "BREAKOUT B", "function": "USB-C breakout"},
        ],
        requirements=[
            {**state["architecture"]["requirements"][0], "sheet": "BREAKOUT A"},
            second,
        ],
        power_nets=["VBUS", "VBUS_B", "GND"],
    )
    before = json.loads(json.dumps(state))

    probed = probe_architecture_construction(state)

    assert probed is not None
    assert state == before
    assert {
        (part["sheet"], part["lowering_requirement_id"])
        for part in probed["parts"]
        if part.get("resolution_source") == "lowerer"
    } == {("BREAKOUT A", "usb"), ("BREAKOUT B", "usb_b")}


def test_probe_architecture_construction_returns_none_only_for_model_owned_remainder():
    state = _state()
    state["architecture"].update(
        sheets=[{"name": "A", "function": "unreviewed bespoke circuit"}],
        requirements=[
            {
                "id": "bespoke",
                "sheet": "A",
                "role": "user_io",
                "family": "bespoke-unreviewed-family",
            }
        ],
    )

    assert probe_architecture_construction(state) is None


def test_probe_rejects_partial_deterministic_wiring_instead_of_returning_none(monkeypatch):
    from kicraft.server import stage_work_units

    original = stage_work_units.deterministic_wiring_candidate

    def incomplete(unit, prompt_state, extras):
        candidate = original(unit, prompt_state, extras)
        if candidate and candidate["pins"]:
            return {"pins": candidate["pins"][1:]}
        return candidate

    monkeypatch.setattr(stage_work_units, "deterministic_wiring_candidate", incomplete)

    with pytest.raises(WorkUnitValidationError) as caught:
        probe_architecture_construction(_probe_usb_breakout_state())

    assert caught.value.defects["missing"]
    assert caught.value.defects["requirement-ids"] == ["usb"]
    assert caught.value.unit.sheet == "BREAKOUT"


def _mixed_resolution_state(*sheets):
    state = _probe_usb_breakout_state()
    for sheet in sheets:
        state["architecture"]["sheets"].append({"name": sheet, "function": "Novel passive load"})
        state["architecture"]["requirements"].append({
            "id": sheet.lower(), "sheet": sheet, "role": "analog_block",
            "family": "bespoke-passive-network",
        })
    return state


def test_resolve_units_composes_the_bom_and_exact_wiring_frontiers():
    state = _mixed_resolution_state("LOAD")
    before = json.loads(json.dumps(state))
    bom_frontier = resolve_units(state, project_root=None)
    assert bom_frontier.stage == "bom"
    (load_unit,) = bom_frontier.remaining
    assert load_unit.requirement_ids == ("load",)
    (usb_unit,) = bom_frontier.accepted
    assert bom_frontier.unit_sources[usb_unit] == "lowerer"

    bom_proposal = {load_unit.unit_id: {"groups": [_group("load", "LOAD", quantity=2)]}}
    wiring_frontier = resolve_units(state, project_root=None, proposals=bom_proposal)
    assert wiring_frontier.stage == "wiring"
    assert wiring_frontier.accepted[usb_unit] == bom_frontier.accepted[usb_unit]
    assert wiring_frontier.unit_sources[load_unit.unit_id] == "llm"
    (wiring_unit,) = wiring_frontier.remaining
    assert wiring_unit.requirement_ids == ("load",)
    assert set(wiring_unit.expected_pins) == {("R1", "1"), ("R1", "2"), ("R2", "1"), ("R2", "2")}
    assert "symbol_pinouts" in wiring_frontier.extras
    assert wiring_frontier.graph is None
    pins = [
        {"ref": ref, "pin": pin, "net": "VBUS" if pin == "1" else "GND"}
        for ref, pin in wiring_unit.expected_pins
    ]

    merged = resolve_units(
        state, project_root=None, proposals={**bom_proposal, wiring_unit.unit_id: {"pins": pins}},
    )
    assert not merged.remaining and not merged.diagnostics
    assert state == before
    assert merged.graph["lowerer_ownership"] == wiring_frontier.prompt_state["bom"]["lowerer_ownership"]
    model_graph = {
        (endpoint["ref"], endpoint["pin"]): connection["net_name"]
        for connection in merged.graph["connections"] if connection["sheet"] == "LOAD"
        for endpoint in connection["endpoints"]
    }
    assert model_graph == {(row["ref"], row["pin"]): row["net"] for row in pins}


@pytest.mark.parametrize("forgery", ["compiler-unit", "foreign-sheet", "private-field"])
def test_resolve_units_refuses_forged_bom_ownership_and_preserves_siblings(forgery):
    state = _mixed_resolution_state("LOAD", "SENSE")
    frontier = resolve_units(state, project_root=None)
    (compiler_id,) = frontier.accepted
    load, sense = frontier.remaining
    proposals = {load.unit_id: {"groups": [_group("load", "LOAD")]}}
    bad_id, bad_group = sense.unit_id, _group("sense", "SENSE")
    if forgery == "compiler-unit":
        bad_id = compiler_id
        bad_group["sheet"] = "BREAKOUT"
    elif forgery == "foreign-sheet":
        bad_group["sheet"] = "LOAD"
    else:
        bad_group["resolution_source"] = "lowerer"
    proposals[bad_id] = {"groups": [bad_group]}

    rejected = resolve_units(state, project_root=None, proposals=proposals)

    (diagnostic,) = rejected.diagnostics
    assert diagnostic.unit_id == bad_id
    assert diagnostic.code == {
        "compiler-unit": "immutable_work_unit",
        "foreign-sheet": "wrong_sheet",
        "private-field": "invalid_proposal",
    }[forgery]
    assert rejected.graph is None
    assert rejected.remaining == (sense,)
    assert rejected.accepted[compiler_id] == frontier.accepted[compiler_id]
    assert rejected.accepted[load.unit_id]["groups"][0]["sheet"] == "LOAD"
    assert route_work_unit_ids(rejected.diagnostics, rejected.units) == (bad_id,)


def test_resolve_units_refuses_wiring_over_compiler_pins():
    state = _mixed_resolution_state("LOAD")
    (load,) = resolve_units(state, project_root=None).remaining
    proposal = {load.unit_id: {"groups": [_group("load", "LOAD")]}}
    frontier = resolve_units(state, project_root=None, proposals=proposal)
    (wiring,) = frontier.remaining
    locked = frontier.prompt_state["bom"]["lowerer_ownership"][0]
    stolen = {"ref": locked["ref"], "pin": locked["pin"], "net": "WRONG"}
    pins = [{"ref": ref, "pin": pin, "net": "GND"} for ref, pin in wiring.expected_pins]

    refused = resolve_units(
        state, project_root=None, proposals={**proposal, wiring.unit_id: {"pins": [*pins, stolen]}},
    )
    assert refused.graph is None
    assert refused.remaining == (wiring,)
    assert refused.accepted == frontier.accepted
    (diagnostic,) = refused.diagnostics
    assert diagnostic.unit_id == wiring.unit_id
    assert diagnostic.defects["recipe-owned"] == [f"{locked['ref']}.{locked['pin']}"]


def test_resolve_units_surfaces_compiler_defects_after_an_earlier_model_unit(monkeypatch):
    from kicraft.server import stage_work_units

    def construct(unit, _state):
        if unit.sheet == "B":
            raise ValueError("impossible reviewed circuit")
        return None

    monkeypatch.setattr(stage_work_units, "deterministic_bom_candidate", construct)

    with pytest.raises(WorkUnitValidationError, match="impossible reviewed circuit") as error:
        resolve_units(_state(), project_root=None)

    assert error.value.unit_id == "bom-s001"
    assert error.value.unit.sheet == "B"


def test_typed_diagnostic_scope_cannot_route_to_a_sibling_named_in_prose():
    units = (
        StageWorkUnit("bom-r000", "bom", "CONTROL", requirement_ids=("driver",)),
        StageWorkUnit("bom-s001", "bom", "CONTROL", requirement_ids=("novel",)),
        StageWorkUnit("bom-s002", "bom", "SUPPORT", requirement_ids=("sense",)),
    )
    finding = StageDiagnostic(
        code="missing_part", requirement_id="driver", sheet="CONTROL",
        message="See also the SUPPORT circuitry and bom-s001 for context",
    )
    outer = StageDiagnostic(
        code="aggregate_refusal", sheet="CONTROL", message="See findings", findings=[finding],
    )

    assert route_work_unit_ids({"diagnostics": [outer.model_dump()]}, units) == ("bom-r000",)
    mismatched = finding.model_copy(update={"requirement_id": "invented"})
    assert route_work_unit_ids(mismatched, units) == ()


def test_typed_recipe_diagnostic_does_not_target_adjacent_model_work():
    unit = StageWorkUnit("bom-s001", "bom", "CONTROL", recipe_ids=("known-recipe@1",))
    finding = StageDiagnostic(
        code="recipe_contract_failed", recipe="known-recipe@1", sheet="CONTROL",
        message="An immutable recipe endpoint could not be realized.",
    )
    assert route_work_unit_ids(finding, (unit,)) == ()


def test_typed_diagnostic_pin_routes_to_only_the_exact_owner():
    units = (
        StageWorkUnit("wiring-u000", "wiring", "A", ("U1",), (("U1", "1"),)),
        StageWorkUnit("wiring-u001", "wiring", "A", ("U1",), (("U1", "2"),)),
    )
    diagnostic = StageDiagnostic(
        code="usb_contract_failed", sheet="A", message="Scope U1 without widening to all its pins",
        usb_context=USBContext(instance="usb", endpoints=[{"ref": "U1", "pin": "2"}]),
    )
    assert route_work_unit_ids(diagnostic, units) == ("wiring-u001",)
    # No model unit owns this pin when the canonical allocation locked it.
    assert route_work_unit_ids(diagnostic, units, pin_to_unit={("U1", "1"): "wiring-u000"}) == ()


def test_unit_candidate_fingerprint_distinguishes_physical_edits_not_bom_presentation():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    resistor, another = _group("load", "A", quantity=2), _group("bias", "A")
    original = {
        "groups": [resistor, another],
        "arrays": [{"group_id": "load", "cols": 2, "pitch_mm": 2.54}],
        "assumptions": ["original wording"],
    }
    rephrased = {
        "groups": [another, {**resistor, "id": "load_bank", "sourcing_note": "new wording"}],
        "arrays": [{**original["arrays"][0], "group_id": "load_bank"}],
        "assumptions": ["different wording"],
    }
    fingerprint = unit_candidate_fingerprint(unit, original)
    assert fingerprint == unit_candidate_fingerprint(unit, rephrased)
    assert fingerprint != unit_candidate_fingerprint(
        unit, {**original, "arrays": [{**original["arrays"][0], "group_id": "bias"}]},
    )
    assert fingerprint != unit_candidate_fingerprint(
        unit, {**original, "groups": [{**resistor, "value": "2k"}, another]},
    )


def test_unit_candidate_fingerprint_retains_malformed_proposals_for_repair():
    unit = StageWorkUnit("bom-s000", "bom", "A")
    rejected = {"groups": [{"sheet": "A", "symbol": "absent"}], "arrays": [{"rows": 2}]}
    equivalent = {**rejected, "assumptions": ["a different explanation"]}
    corrected = {**rejected, "groups": [_group("real", "A")], "arrays": []}

    assert unit_candidate_fingerprint(unit, rejected) == unit_candidate_fingerprint(unit, equivalent)
    assert unit_candidate_fingerprint(unit, rejected) != unit_candidate_fingerprint(unit, corrected)


def test_unit_candidate_fingerprint_distinguishes_wiring_edits_not_pin_order():
    unit = StageWorkUnit("wiring-u000", "wiring", "A")
    connected = {"ref": "U1", "pin": "1", "net": "INPUT"}
    disconnected = {"ref": "U1", "pin": "2", "no_connect": True}
    fingerprint = unit_candidate_fingerprint(unit, {"pins": [connected, disconnected]})
    assert fingerprint == unit_candidate_fingerprint(unit, {"pins": [disconnected, connected]})
    assert fingerprint != unit_candidate_fingerprint(
        unit, {"pins": [connected, {"ref": "U1", "pin": "2", "net": "GND"}]},
    )


