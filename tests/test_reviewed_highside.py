import pytest

from kicraft.design.lowering import inspect_lowerer
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.reviewed_composition import verify_crossings
from kicraft.design.reviewed_highside import matches_conversion, prepare, verify
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_requirement_physical_realization,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def reviewed_intent():
    _, _, facts, _, _ = next(
        row for row in inventory()
        if any(o.get("component_class") == "p-channel-mosfet" for o in row[2]["obligations"])
    )
    source = IntentSlot(
        goal="A logic-controlled switch for an external resistive load",
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    for index, obligation in enumerate(source.obligations):
        obligation.original_obligation_id = f"reviewed-fact-{index}"
    source.obligations.reverse()
    source.named_parts = ["AONR21357", "MMBT3904LT1G", "BZT52C10"]
    return source


def test_switch_function_requires_explicit_gate_control_and_topology(reviewed_intent, tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    source = reviewed_intent.model_copy(deep=True)
    source.obligations = [row for row in source.obligations if row.kind != "conversion"]
    current = next(row for row in source.obligations if row.kind == "quantitative")
    current.quantity = "load current"
    current.relation = "minimum"
    with pytest.raises(ValueError, match="conversion"):
        prepare(canonicalize_intent(source, "P-channel MOSFET for a 10 A load"))
    brief = "Logic-controlled P-channel MOSFET as a high-side switch for a 10 A load"
    normalized = canonicalize_intent(source, brief)
    assert canonicalize_intent(normalized, brief) == normalized
    _, bom = _construct(normalized, tmp_path, prepare(normalized))
    verify(bom)


@pytest.fixture(scope="module")
def constructed(reviewed_intent, tmp_path_factory):
    draft = prepare(reviewed_intent)
    raw, bom = _construct(reviewed_intent, tmp_path_factory.mktemp("highside"), draft)
    return draft, Architecture.model_validate(raw), bom


@pytest.fixture
def candidate_bom(constructed):
    return constructed[2].model_copy(deep=True)


def test_reviewed_highside_has_real_load_and_control_paths(reviewed_intent, constructed):
    draft, architecture, bom = constructed
    verify_crossings(architecture, bom)
    verify(bom)
    mapping = check_fs_connections_mapped(draft.spec, architecture)
    assert mapping.ok, mapping.offenders
    req = {row.id: row for row in architecture.requirements}
    switch = req["switch"]
    assert switch.ports["vin"] == req["supply"].ports["positive"]
    assert architecture.rail_voltages[switch.ports["vin"]] == 15
    assert switch.ports["enable"] == req["logic"].ports["pin1"]
    assert switch.ports["output"] == req["load"].ports["pin1"]
    assert switch.ports["output"] != switch.ports["vin"]
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in reviewed_intent.obligations
    }
    assert any(row.kind == "conversion" and matches_conversion(row) for row in switch.obligations)
    assert {row.component_class for row in req["load"].obligations if row.kind == "physical"} == {
        "screw-terminal"
    }


@pytest.mark.parametrize(
    ("owner", "role", "pins", "diagnostic"),
    [
        ("switch", "pfet", ("1", "5"), "MOSFET source"),
        ("switch", "pfet", ("4", "9"), "exposed thermal pad"),
        ("switch", "clamp", ("1", "2"), "clamp cathode"),
        ("switch", "npn", ("1", "3"), "NPN collector"),
        ("supply", "connector", ("1", "2"), "protected supply"),
        ("logic", "connector", ("1", "2"), "logic enable"),
        ("load", "connector", ("1", "2"), "thermal pad to load"),
    ],
)
def test_witness_rejects_wrong_pin_mappings(candidate_bom, owner, role, pins, diagnostic):
    ref = next(p.ref for p in candidate_bom.parts
               if p.lowering_requirement_id == owner and p.lowering_role == role)
    left, right = [p for net in candidate_bom.connections for p in net.endpoints
                   if p.ref == ref and p.pin in pins]
    left.pin, right.pin = right.pin, left.pin
    with pytest.raises(ValueError, match=diagnostic):
        verify(candidate_bom)


def test_witness_rejects_disconnected_base_pulldown(candidate_bom):
    ref = next(part.ref for part in candidate_bom.parts if part.lowering_role == "base_pulldown")
    for net in candidate_bom.connections:
        net.endpoints = [pin for pin in net.endpoints if (pin.ref, pin.pin) != (ref, "1")]
    with pytest.raises(ValueError, match="base drive and pull-down"):
        verify(candidate_bom)


def test_witness_rejects_other_npn_with_same_footprint(candidate_bom):
    npn = next(part for part in candidate_bom.parts if part.lowering_role == "npn")
    npn.mpn = "MMBT3904"
    with pytest.raises(ValueError, match="expected MMBT3904LT1G"):
        verify(candidate_bom)


def test_grounded_switched_output_current_keeps_the_review_and_thermal_hold(reviewed_intent, tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    from kicraft.design.reviewed_highside import FABRICATION_HOLD, PROFILE
    from kicraft.server.composition import fabrication_holds, resolve_composition
    from kicraft.server.question_policy import validate_profile

    source = reviewed_intent.model_copy(deep=True)
    current = next(row for row in source.obligations if row.kind == "quantitative")
    current.quantity, current.relation, current.unit, current.value = "output current", "maximum", "mA", 10000
    brief = "A logic-controlled P-channel MOSFET high-side load switch drives a 10 A resistive load."
    normalized = canonicalize_intent(source, brief)
    selection = resolve_composition(normalized)
    assert selection.complete and selection.question and selection.profile == PROFILE
    raw, bom = _construct(normalized, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    switch = next(req for req in architecture.requirements if req.id == "switch")
    assert current.original_obligation_id in {row.original_obligation_id for row in switch.obligations}
    verify(bom)
    assert FABRICATION_HOLD in fabrication_holds(architecture)
    with pytest.raises(ValueError, match="intermittent and resistive"):
        validate_profile(normalized, selection, brief + " Run continuously.")
    with pytest.raises(ValueError, match="15 V protected load supply"):
        prepare(canonicalize_intent(source, brief + " The input voltage is 24 V."))

    # The same provider row, with no brief-backed load current, cannot
    # claim a reviewed implementation or an active current limit.
    with pytest.raises(ValueError, match=current.original_obligation_id):
        prepare(canonicalize_intent(source, "A high-side load switch with current limiting."))

    current.quantity, current.relation, current.value = "load current", "minimum", 5000
    with pytest.raises(ValueError, match="load current exceeds"):
        prepare(canonicalize_intent(source, brief.replace("10 A", "11 A")))


def test_refuses_high_current_and_unreviewed_conversion(reviewed_intent):
    source = reviewed_intent.model_copy(deep=True)
    current = next(row for row in source.obligations if row.kind == "quantitative")
    current.value = 11
    with pytest.raises(ValueError, match="unreviewed high-side obligation or limit"):
        prepare(source)
    current.value = 10
    path = next(row for row in source.obligations if row.kind == "conversion")
    path.behavior += " for an inductive motor"
    with pytest.raises(ValueError, match="unreviewed high-side obligation or limit"):
        prepare(source)


@pytest.mark.parametrize(("source_kind", "output_kind", "behavior", "component_class"), [
    ("DC supply", "switched DC load supply", "High-side switching controlled by a logic signal", "p-channel-mosfet"),
    ("DC power", "switched DC power", "High-side switching with a logic-controlled P-channel MOSFET", "p-channel-mosfet"),
    ("dc-power", "switched-dc-power", "Logic-controlled high-side switching using a P-channel MOSFET", "mosfet"),
    ("logic-level control signal", "switched load power",
     "Logic control switches the high-side load path using a P-channel MOSFET.", "p-channel-mosfet"),
    ("logic control", "switched load power", "Control the high-side P-channel MOSFET to switch load power", "p-channel-mosfet"),
    ("logic signal", "switched load power", "Switch load power on the high side using a logic-controlled P-channel MOSFET.", "p-channel-mosfet"),
])
def test_typed_pfet_count_and_switching_control_are_preserved(
    reviewed_intent, source_kind, output_kind, behavior, component_class, tmp_path,
):
    data = reviewed_intent.model_dump()
    transfer = next(row for row in data["obligations"] if row["kind"] == "conversion")
    transfer.update(input_kind=source_kind, output_kind=output_kind, behavior=behavior)
    fet = next(row for row in data["obligations"] if row.get("component_class") == "p-channel-mosfet")
    fet["component_class"] = component_class
    data["obligations"].append(dict(kind="quantity", original_obligation_id="fet-count", subject="P-channel MOSFETs", minimum=1))
    source = IntentSlot.model_validate(data)
    raw, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    architecture = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(architecture, bom).ok
    switch = next(row for row in architecture.requirements if row.id == "switch")
    assert transfer["original_obligation_id"] in {row.original_obligation_id for row in switch.obligations}
    assert next(row for row in architecture.obligations if row.original_obligation_id == "fet-count") == source.obligations[-1]
    source.obligations[-1].minimum = 2
    with pytest.raises(ValueError, match="fet-count"):
        prepare(source)


def test_separate_pfet_does_not_supply_missing_logic_control(reviewed_intent):
    source = reviewed_intent.model_copy(deep=True)
    transfer = next(row for row in source.obligations if row.kind == "conversion")
    transfer.input_kind = "DC supply"
    transfer.output_kind = "switched DC load supply"
    transfer.behavior = "High-side switching"
    with pytest.raises(ValueError, match=transfer.original_obligation_id):
        prepare(source)
    transfer.behavior = "High-side switching controlled by a logic signal"
    next(row for row in source.obligations if getattr(row, "component_class", "") == "p-channel-mosfet").component_class = "mosfet"
    with pytest.raises(ValueError, match="unreviewed high-side obligation"):
        prepare(source)


@pytest.mark.parametrize("behavior", [
    "Logic-controlled N-channel MOSFET high-side switching",
    "Logic-controlled P-channel MOSFET low-side switching",
])
def test_logic_control_signal_does_not_waive_switch_topology(reviewed_intent, behavior):
    source = reviewed_intent.model_copy(deep=True)
    conversion = next(row for row in source.obligations if row.kind == "conversion")
    conversion.input_kind, conversion.behavior = "logic control signal", behavior
    with pytest.raises(ValueError, match=conversion.original_obligation_id):
        prepare(source)


def test_wrong_exact_part_cannot_use_reviewed_architecture(reviewed_intent, tmp_path):
    source = reviewed_intent.model_copy(deep=True)
    source.named_parts = ["AO3401A"]
    with pytest.raises(ValueError, match="exact named part"):
        prepare(source)

    draft = prepare(reviewed_intent)
    req = next(row for row in draft.architecture.requirements if row.id == "switch")
    req.exact_part = "AO3401A"
    with pytest.raises(ValueError, match=r"switch.*AO3401A"):
        _construct(source, tmp_path, draft)


def test_refuses_unapproved_or_bypassed_lowering(constructed):
    _, architecture, _ = constructed
    req = next(row for row in architecture.requirements if row.id == "switch")
    for altered in (
        req.model_copy(update={"parameters": {}}),
        req.model_copy(update={"ports": {**req.ports, "output": req.ports["vin"]}}),
    ):
        artifact, rejection = inspect_lowerer(altered)
        assert artifact is None and rejection is not None


@pytest.mark.parametrize(("input_kind", "behavior"), [
    ("logic control", "Logic-controlled high-side switching using a P-channel MOSFET"),
    ("logic control signal", "Logic-controlled P-channel MOSFET high-side switching"),
    ("logic control signal", "Control a high-side P-channel MOSFET load switch."),
    ("logic control signal", "High-side switching using a P-channel MOSFET"),
])
@pytest.mark.parametrize("feature", ["thermal-pad", "copper-area"])
def test_logic_input_does_not_waive_thermal_hold(reviewed_intent, input_kind, behavior, tmp_path, feature):
    from kicraft.server.composition import resolve_composition, fabrication_holds
    from kicraft.design.reviewed_highside import FABRICATION_HOLD

    data = reviewed_intent.model_dump(mode="json")
    data["named_parts"] = ["P-channel MOSFET"]
    for fact in data["obligations"]:
        if fact["kind"] == "conversion":
            fact.update(input_kind=input_kind, behavior=behavior)
        if fact["kind"] == "quantitative":
            fact.update(quantity="load current", relation="equal", value=10)
    data["obligations"].extend([
        dict(kind="external_interface", original_obligation_id="output", protocol="screw-terminal-dc-power-output"),
        dict(kind="fabrication", original_obligation_id="copper", feature=feature),
    ])
    intent = IntentSlot.model_validate(data)
    selection = resolve_composition(intent)
    assert selection.complete and selection.question
    raw, bom = _construct(intent, tmp_path, selection.draft)
    verify(bom)
    architecture = Architecture.model_validate(raw)
    assert FABRICATION_HOLD in fabrication_holds(architecture)
    from kicraft.design.synthesis.validation import check_named_part_substitutions
    assert check_named_part_substitutions(intent, bom).ok
    assert not check_named_part_substitutions(
        intent.model_copy(update={"named_parts": ["N-channel MOSFET"]}), bom
    ).ok
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in intent.obligations
    }
    load = next(req for req in architecture.requirements if req.id == "load")
    assert any(row.original_obligation_id == "output" for row in load.obligations)
    assert check_requirement_physical_realization(architecture, bom).ok
    terminal = next(p for p in bom.parts if p.lowering_requirement_id == load.id)
    net = next(net for net in bom.connections if net.net_name == load.ports["pin1"] and net.sheet == terminal.sheet)
    net.endpoints = [ep for ep in net.endpoints if ep.ref != terminal.ref]
    assert any(f"E_EXTERNAL_INTERFACE {load.id!r}" in row
               for row in check_requirement_physical_realization(architecture, bom).offenders)