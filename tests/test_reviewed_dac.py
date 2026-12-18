import pytest

from kicraft.design.models import Architecture, IntentSlot
from kicraft.eval.electrical_baseline import inventory
from kicraft.design.reviewed_dac import prepare, verify
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct


@pytest.fixture
def intent():
    _, brief, facts, _, _ = next(row for row in inventory() if row[0]["slug"] == "r2r-dac")
    return IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )


@pytest.fixture
def contact_count_intent(intent):
    raw = intent.model_dump()
    raw["goal"] = "Convert header logic into a buffered voltage."
    raw["named_parts"] = ["R-2R resistor ladder", "op-amp"]
    for index, row in enumerate(raw["obligations"]):
        if row["kind"] == "quantity":
            raw["obligations"][index] = dict(
                kind="quantitative",
                original_obligation_id=row["original_obligation_id"],
                quantity="header pins",
                relation="equal",
                value=8,
                unit="pins",
            )
        elif row.get("component_class") == "resistor-network":
            row["component_class"] = "resistor"
        elif row["kind"] == "conversion":
            row.update(
                input_kind="digital logic inputs",
                output_kind="analog voltage",
                behavior="R-2R resistor-ladder DAC with op-amp-buffered output",
            )
    raw["obligations"].append(dict(
        kind="external_interface",
        original_obligation_id="analog-output",
        protocol="analog-voltage-output",
    ))
    return IntentSlot.model_validate(raw)


def test_external_port_ownership_is_derived_from_the_complete_output_path(contact_count_intent, tmp_path):
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    contact_count_intent.obligations[-1].protocol = "analog-signal"
    selection = resolve_composition(contact_count_intent)
    assert selection.complete
    raw, bom = _construct(contact_count_intent, tmp_path, selection.draft)
    arch = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(arch, bom).ok
    io = next(r for r in arch.requirements if r.id == "io")
    assert any(claim.original_obligation_id == "analog-output" for claim in io.obligations)
    io.ports["pin3"] = io.ports["pin1"]
    assert any("E_EXTERNAL_INTERFACE 'io'" in row for row in check_requirement_physical_realization(arch, bom).offenders)


@pytest.mark.parametrize("quantity,unit", [("logic inputs", "inputs"), ("logic input channels", "channels")])
def test_typed_ladder_proves_network_and_exact_logic_width(contact_count_intent, tmp_path, quantity, unit):
    data = contact_count_intent.model_dump()
    data['obligations'] = [row for row in data['obligations'] if row.get('component_class') != 'resistor']
    data['obligations'].append(dict(kind='quantitative', quantity=quantity, unit=unit, value=8,
                                    relation='equal', original_obligation_id='width'))
    conversion = next(row for row in data['obligations'] if row['kind'] == 'conversion')
    conversion.update(behavior='R-2R resistor ladder with an op-amp-buffered output')
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].value = 7
    with pytest.raises(ValueError):
        prepare(source)


def test_buffer_quantity_and_bit_width_require_physical_owners(contact_count_intent, tmp_path):
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    data = contact_count_intent.model_dump()
    data["obligations"].extend([
        dict(kind="quantitative", quantity="DAC input bits", relation="equal", unit="bits", value=8,
             original_obligation_id="width"),
        dict(kind="quantity", subject="op-amp", minimum=1, original_obligation_id="followers"),
    ])
    source = IntentSlot.model_validate(data)
    raw, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    assert check_requirement_physical_realization(Architecture.model_validate(raw), bom).ok
    source.obligations[-1].minimum = 2
    with pytest.raises(ValueError, match="followers"):
        prepare(source)


@pytest.mark.parametrize("inputs", ["digital logic", "digital logic signals"])
def test_ladder_action_requires_explicit_unity_buffer_and_consistent_width(contact_count_intent, tmp_path, inputs):
    row = next(r for r in contact_count_intent.obligations if r.kind == "conversion")
    row.input_kind = inputs
    if inputs.endswith("signals"):
        row.output_kind = "analog voltage signal"
        count = next(r for r in contact_count_intent.obligations if r.kind == "quantitative")
        count.quantity, count.unit = "logic input channels", "inputs"
    row.behavior = "Convert 8 logic inputs via an R-2R ladder and buffer the output with an operational amplifier."
    _, bom = _construct(contact_count_intent, tmp_path, prepare(contact_count_intent))
    verify(bom)
    row.behavior = row.behavior.replace("8 logic", "6 logic")
    with pytest.raises(ValueError, match="unsupported DAC"):
        prepare(contact_count_intent)


def _part(bom, mpn):
    return next(part for part in bom.parts if part.mpn.casefold() == mpn.casefold())


def _contact(bom, mpn, pad):
    ref = _part(bom, mpn).ref
    return next(
        (net, end)
        for net in bom.connections
        for end in net.endpoints
        if (end.ref, end.pin) == (ref, pad)
    )


@pytest.mark.parametrize(
    ("output", "behavior"),
    [
        ("analog voltage", "R-2R resistor-ladder digital-to-analog conversion with op-amp buffering"),
        ("analog voltage", "Eight-bit R-2R resistor-ladder digital-to-analog conversion with op-amp buffering"),
        ("analog voltage", "Convert the logic inputs using an R-2R resistor ladder and buffer the analog output with an op-amp."),
        ("analog voltage", "Convert the logic-input state through an R-2R resistor ladder to an op-amp-buffered analog output."),
        ("analog voltage", "R-2R resistor ladder followed by op-amp buffering"),
        ("analog voltage", "Convert using an R-2R resistor ladder followed by op-amp buffering."),
        ("analog voltage", "Convert the logic inputs to an analog voltage using an R-2R resistor ladder, "
                           "then buffer the output with an op-amp."),
        ("Analog voltage output buffered by an operational amplifier", "Digital-to-analog conversion via an R2R ladder"),
    ],
)
def test_conversion_facts_keep_the_ladder_and_output_buffer_in_series(output, behavior, tmp_path):
    source = IntentSlot(
        goal="A buffered analog breakout",
        obligations=[
            dict(kind="physical", original_obligation_id="connector", component_class="pin-header"),
            dict(kind="physical", original_obligation_id="amplifier", component_class="op-amp"),
            dict(kind="quantitative", original_obligation_id="width", quantity="header pins",
                 relation="equal", value=8, unit="pins"),
            dict(kind="conversion", original_obligation_id="signal-path", input_kind="digital logic inputs",
                 output_kind=output, behavior=behavior),
            dict(kind="negative", original_obligation_id="no-controller", absent_class="microcontroller"),
        ],
    )
    selection = resolve_composition(source)
    assert selection.complete and selection.profile
    raw, bom = _construct(source, tmp_path, selection.draft)
    verify(bom)
    architecture = Architecture.model_validate(raw)
    conversion = next(row for row in source.obligations if row.kind == "conversion")
    assert {req.family for req in architecture.requirements if conversion in req.obligations} == {
        "r2r-ladder", "mcp6001-follower",
    }
    ladder, _ = _contact(bom, "MCP6001T-I/OT", "3")
    output_net, _ = _contact(bom, "B-2100S04P-A110", "3")
    assert ladder.net_name != output_net.net_name
    assert _contact(bom, "MCP6001T-I/OT", "1")[0].net_name == output_net.net_name


def test_conversion_bridge_needs_an_intact_crossing(intent, tmp_path):
    from kicraft.design.synthesis.validation import check_breakout_connectivity

    raw, bom = _construct(intent, tmp_path, prepare(intent))
    architecture = Architecture.model_validate(raw)
    assert check_breakout_connectivity(intent, bom, architecture).ok
    architecture.inter_sheet_nets.clear()
    assert not check_breakout_connectivity(intent, bom, architecture).ok


def test_reviewed_dac_constructs_under_typed_facts(intent, tmp_path):
    intent.goal = "A reviewed analog conversion channel"
    for i, fact in enumerate(intent.obligations):
        fact.original_obligation_id = f"fact-{i}"
    intent.obligations.reverse()
    intent.named_parts.extend(["MCP6001T-I/OT", "RT0603BRD0720KL"])
    architecture, bom = _construct(intent, tmp_path, prepare(intent))
    verify(bom)
    vdd, _ = _contact(bom, "MCP6001T-I/OT", "5")
    assert architecture["rail_voltages"][vdd.net_name] == 5.0


@pytest.mark.parametrize("relation", ["equal", "minimum"])
def test_header_contact_width_owns_eight_inputs_and_buffered_egress(contact_count_intent, tmp_path, relation):
    from kicraft.design.synthesis.validation import (
        check_named_part_substitutions, check_requirement_physical_realization,
    )

    next(row for row in contact_count_intent.obligations if row.kind == "quantitative").relation = relation
    raw, bom = _construct(contact_count_intent, tmp_path, prepare(contact_count_intent))
    verify(bom)
    assert check_named_part_substitutions(contact_count_intent, bom).ok
    architecture = Architecture.model_validate(raw)
    logic = next(r for r in architecture.requirements if r.exact_part == "PM254V-11-08-H85")
    assert [row.value for row in logic.obligations if row.kind == "quantitative"] == [8]
    assert len({
        _contact(bom, "PM254V-11-08-H85", str(pad))[0].net_name for pad in range(1, 9)
    }) == 8

    output, feedback = _contact(bom, "MCP6001T-I/OT", "4")
    assert _contact(bom, "B-2100S04P-A110", "3")[0].net_name == output.net_name
    ladder, _ = _contact(bom, "MCP6001T-I/OT", "3")
    output.endpoints.remove(feedback)
    ladder.endpoints.append(feedback)
    bad = check_requirement_physical_realization(architecture, bom)
    assert any("E_EXTERNAL_INTERFACE" in offender for offender in bad.offenders)


@pytest.mark.parametrize(
    "kind, updates, reason",
    [
        ("quantitative", {"value": 7}, "header contact count"),
        ("quantitative", {"value": 7.5}, "header contact count"),
        ("quantitative", {"relation": "maximum"}, "missing DAC input count"),
        ("quantitative", {"quantity": "analog output header pins"}, "unsupported DAC obligation"),
        ("quantitative", {"unit": "headers"}, "unsupported DAC obligation"),
        ("conversion", {"input_kind": "four digital logic inputs"}, "unsupported DAC obligation"),
        ("conversion", {"output_kind": "analog current"}, "unsupported DAC obligation"),
        ("conversion", {"behavior": "R-2R ladder DAC with op-amp gain of two"}, "unsupported DAC obligation"),
        ("conversion", {"behavior": "Six-bit R-2R ladder DAC with op-amp buffering"}, "unsupported DAC obligation"),
        ("conversion", {"behavior": "Convert the logic input state through an R-2R ladder to an op-amp-buffered analog current"},
         "unsupported DAC obligation"),
        ("conversion", {"behavior": "R-2R resistor ladder analog-to-digital conversion with op-amp buffering"},
         "unsupported DAC obligation"),
        ("conversion", {"behavior": "R-2R resistor ladder DAC with op-amp buffering at gain of two"},
         "unsupported DAC obligation"),
        ("conversion", {"behavior": "R-2R ladder DAC"}, "unsupported DAC obligation"),
        ("conversion", {"behavior": "R-2R ladder DAC", "output_kind": "analog voltage buffered by a transistor"},
         "unsupported DAC obligation"),
        ("external_interface", {"protocol": "balanced-analog-output"}, "unsupported DAC obligation"),
    ],
)
def test_dac_does_not_erase_distinct_requirements(contact_count_intent, kind, updates, reason):
    raw = contact_count_intent.model_dump()
    next(row for row in raw["obligations"] if row["kind"] == kind).update(updates)
    with pytest.raises(ValueError, match=reason):
        prepare(IntentSlot.model_validate(raw))


def test_header_quantity_is_separate_from_its_width(contact_count_intent, tmp_path):
    data = contact_count_intent.model_dump()
    data["obligations"].append(dict(kind="quantity", original_obligation_id="header-count",
                                    subject="pin-header", minimum=1))
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].minimum = 3
    with pytest.raises(ValueError, match="header-count"):
        prepare(source)


def test_requested_hct_input_buffer_is_not_covered_by_the_op_amp(contact_count_intent):
    raw = contact_count_intent.model_dump()
    raw["obligations"].append(dict(kind="physical", original_obligation_id="logic-buffer",
                                    component_class="hct-buffer"))
    selection = resolve_composition(IntentSlot.model_validate(raw))
    assert not selection.complete
    assert "logic-buffer" in selection.remaining


def test_dac_does_not_infer_input_width_from_an_interface(contact_count_intent):
    contact_count_intent.obligations = [
        row for row in contact_count_intent.obligations if row.kind != "quantitative"
    ]
    with pytest.raises(ValueError, match="missing DAC input count"):
        prepare(contact_count_intent)


def test_plain_header_cannot_claim_a_buffered_output(contact_count_intent, tmp_path):
    draft = prepare(contact_count_intent)
    output = next(signal for signal in draft.architecture.signals if signal.to == "io.pin3")
    output.from_ref = "ladder.output"
    with pytest.raises(ValueError, match="reviewed construction.*analog-voltage-output"):
        _construct(contact_count_intent, tmp_path, draft)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("bit-order", "bit weight"),
        ("supply-polarity", "supply"),
        ("ground-return", "common return"),
        ("feedback", "feedback"),
        ("termination", "ground termination"),
    ],
)
def test_witnesses_reject_electrical_damage(intent, tmp_path, fault, reason):
    _, bom = _construct(intent, tmp_path, prepare(intent))
    match fault:
        case "bit-order":
            _, lsb = _contact(bom, "PM254V-11-08-H85", "1")
            _, msb = _contact(bom, "PM254V-11-08-H85", "8")
            lsb.pin, msb.pin = msb.pin, lsb.pin
        case "supply-polarity":
            _, power = _contact(bom, "B-2100S04P-A110", "1")
            _, ground = _contact(bom, "B-2100S04P-A110", "2")
            power.pin, ground.pin = ground.pin, power.pin
        case "ground-return":
            output, _ = _contact(bom, "B-2100S04P-A110", "3")
            ground, shared_return = _contact(bom, "B-2100S04P-A110", "4")
            ground.endpoints.remove(shared_return)
            output.endpoints.append(shared_return)
        case "feedback":
            output, inverting = _contact(bom, "MCP6001T-I/OT", "4")
            ladder, _ = _contact(bom, "MCP6001T-I/OT", "3")
            output.endpoints.remove(inverting)
            ladder.endpoints.append(inverting)
        case "termination":
            # Leave one end grounded but lift the connection to the LSB node.
            ground, _ = _contact(bom, "B-2100S04P-A110", "2")
            shunt_refs = {part.ref for part in bom.parts if part.mpn == "RT0603BRD0720KL"}
            termination = next(
                end
                for net in bom.connections
                if net.net_name == ground.net_name
                for end in net.endpoints
                if end.ref in shunt_refs
            )
            ladder_net, lifted = next(
                (net, end)
                for net in bom.connections
                for end in net.endpoints
                if end.ref == termination.ref and end.pin != termination.pin
            )
            ladder_net.endpoints.remove(lifted)
            bom.connections.append(
                ladder_net.model_copy(
                    update={"net_name": "OPEN_TERMINATION", "endpoints": [lifted]},
                )
            )
    with pytest.raises(ValueError, match=reason):
        verify(bom)


def test_dac_refuses_unreviewed_supply_width_and_order(intent):
    supply = intent.model_dump()
    supply["obligations"].append(
        dict(
            kind="quantitative",
            original_obligation_id="supply",
            quantity="buffer supply voltage",
            relation="equal",
            value=3.3,
            unit="V",
        )
    )
    with pytest.raises(ValueError, match="supply: unsupported"):
        prepare(IntentSlot.model_validate(supply))
    next(row for row in intent.obligations if row.kind == "quantity").minimum = 9
    with pytest.raises(ValueError, match="input count"):
        prepare(intent)
    next(row for row in intent.obligations if row.kind == "quantity").minimum = 8
    intent.named_parts.append("LM358DR")
    with pytest.raises(ValueError, match="exact order"):
        prepare(intent)
