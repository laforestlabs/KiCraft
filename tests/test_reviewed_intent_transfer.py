from __future__ import annotations

import pytest

from kicraft.design import reviewed_beacon, reviewed_environment, reviewed_esp, reviewed_ornament
from kicraft.design.models import IntentSlot, obligation_requires_requirement_owner
from kicraft.design.requirements import canonicalize_intent
from kicraft.design.stage_semantics import diagnose_stage
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct


def _physical(identity, component_class):
    return {"kind": "physical", "original_obligation_id": identity, "component_class": component_class}


def _count(identity, subject, count):
    return {"kind": "quantity", "original_obligation_id": identity, "subject": subject, "minimum": count}


def _port(identity, protocol):
    return {"kind": "external_interface", "original_obligation_id": identity, "protocol": protocol}


def _source(brief, names, *rows):
    return canonicalize_intent(IntentSlot(goal=brief, named_parts=names, obligations=rows), brief)


def test_source_operands_bind_without_retyping_exact_part_or_supply(tmp_path):
    from kicraft.design.requirements import source_operands
    from kicraft.server.stage_contracts import build_stage_response_contract, _normalize_stage_response

    brief = "Use an ESP32-S3, a BME280, USB-C and an LED."
    facts = source_operands(brief)
    refs = {fact["text"]: key for key, fact in facts.items()}
    state = {"_source_operands": facts}
    contract = build_stage_response_contract("intent", state)
    assert set(contract.schema["$defs"]["_SourceRef"]["properties"]["ref"]["enum"]) == set(facts)
    assert "USB-C" not in refs  # protocol name alone does not prove hardware
    rows = [dict(kind="source", ref=refs[name], original_obligation_id=label)
            for name, label in [("ESP32-S3", "controller"), ("BME280", "sense")]]
    assert "LED" not in refs
    raw = dict(project_stem="ENV", goal=brief, named_parts=["ESP32-S3", "BME280", "USB-C"],
               obligations=[*rows, _physical("inlet", "usb-c-connector"), _physical("lamp", "led")])
    decoded, _ = _normalize_stage_response("intent", raw, state)
    source = canonicalize_intent(IntentSlot.model_validate(decoded), brief)
    assert raw["obligations"][1]["kind"] == "source"
    assert source.obligations[1].component_class == "environmental-sensor"
    assert "BME280" in source.named_parts
    selection = resolve_composition(source)
    assert selection.contracts == (reviewed_esp,)
    _, bom = _construct(source, tmp_path, selection.draft)
    reviewed_esp.verify(bom)


def test_operand_limits_exclude_preferences_and_cannot_be_overwritten():
    from kicraft.design.requirements import source_operands
    from kicraft.server.stage_contracts import _normalize_stage_response, StageSchemaError

    operands = source_operands("A 12 V input. Prefer a BME280. No LEDs.")
    assert all(f["row"]["kind"] != "physical" for f in operands.values())
    ref, = operands
    state = {"_source_operands": operands}
    row = dict(kind="source", original_obligation_id="supply", ref=ref)
    raw = dict(project_stem="DC", goal="Supply", obligations=[row])
    decoded, _ = _normalize_stage_response("intent", raw, state)
    bound, = decoded["obligations"]
    assert (bound["relation"], bound["value"], bound["unit"]) == ("equal", 12, "V")
    for invalid in ([dict(row, ref="unknown")], [dict(row, value=24)], [row, dict(row, original_obligation_id="extra")]):
        with pytest.raises(StageSchemaError):
            _normalize_stage_response("intent", dict(raw, obligations=invalid), state)


def test_typed_transfer_is_not_authority_to_rewrite_ports_or_drop_a_qualifier():
    from kicraft.design.reviewed_rs485 import matches_conversion
    from kicraft.server.stage_contracts import _normalize_stage_response, StageSchemaError

    def decode(term):
        data, _ = _normalize_stage_response("intent", dict(
            project_stem="LINK", goal="Isolated port", obligations=[term],
        ), {})
        return IntentSlot.model_validate(data).obligations[0]

    term = dict(kind="transfer", original_obligation_id="bus", source="logic signals",
                operator="transceive with galvanic isolation", sink="RS-485 differential signals")
    link = decode(term)
    assert matches_conversion(link) and "galvanic isolation" in link.behavior
    dac = decode(dict(term, source="digital code", sink="analog voltage",
                      operator="R-2R ladder with op-amp unity gain buffer"))
    candidate = {"obligations": [_physical("output", "op-amp"), dac.model_dump()]}
    assert not any(row.code == "intent_demanded_class_omitted" for row in diagnose_stage(
        "intent", brief="An op-amp buffered output", upstream_state={}, candidate=candidate,
    ))
    assert not matches_conversion(decode(dict(term, sink="audio signal")))
    with pytest.raises(StageSchemaError):
        decode(dict(term, mode="full duplex"))
    novel = dict(kind="conversion", original_obligation_id="custom", input_kind="optical pulses",
                 output_kind="time codes", behavior="measure intervals on both edges")
    assert decode(novel).model_dump() == novel


def test_transceiver_module_role_requires_independent_package_evidence():
    rows = [_physical("radio", "rf-transceiver-module"), _count("quantity", "rf-transceiver-module", 1)]
    source = _source("Use one SX1276 module.", ["SX1276"], *rows)
    assert source.obligations[0].component_class == source.obligations[1].subject == "radio-module"
    for brief in ("Use an SX1276.", "Use an SX1276 with another module.", "Prefer an SX1276 module."):
        unknown = _source(brief, ["SX1276"], *rows)
        assert unknown.obligations[0].component_class == "rf-transceiver-module"


def test_adjustment_inside_filter_conversion_still_requires_the_actual_trimmer(tmp_path):
    source = _source("Adjustable passive low-pass filter.", ["BNC"],
                     _physical("connectors", "bnc-connector"), _count("pair", "bnc-connector", 2),
                     _physical("trim", "trim-potentiometer"),
                     dict(kind="conversion", original_obligation_id="response", input_kind="analog signal",
                          output_kind="analog signal", behavior="Passive RC low-pass filtering with trim-pot adjustable cutoff"))
    selection = resolve_composition(source)
    assert selection.complete and selection.passive == "filter"
    _, bom = _construct(source, tmp_path, selection.draft)
    from kicraft.design.reviewed_composition import verify_channel
    verify_channel(bom)
    source.obligations.pop(2)
    assert not resolve_composition(source).complete


def _beacon():
    return _source(
        "nRF52840 advertising beacon with one push-button, a coin-cell holder and a chip antenna.",
        ["nRF52840", "chip antenna"],
        _physical("control", "microcontroller"), _physical("antenna", "chip-antenna"),
        _physical("battery", "coin-cell-holder"), _physical("button", "push-button"),
        _count("button-count", "push-button", 1),
        {"kind": "quantitative", "original_obligation_id": "exact-button-count", "quantity": "push-buttons",
         "relation": "equal", "value": 1, "unit": "items"},
    )


def _environment():
    return _source(
        "Put a BME280 on a hexagonal PCB with I2C over a Qwiic header and a power LED.",
        ["Qwiic", "BME280"], _physical("sensor", "environmental-sensor"), _count("sensor-count", "environmental-sensor", 1),
        _physical("host", "qwiic-connector"), _port("host-i2c", "i2c"), _physical("light", "led"),
        _count("light-count", "led", 1),
    )


def _esp():
    return _source(
        "An ESP32-S3 takes temperature and humidity from a BME280. Add USB-C and a status LED.",
        ["ESP32-S3", "BME280", "USB-C"], _physical("control", "microcontroller"),
        _count("control-count", "microcontroller", 1), _physical("sensor", "environmental-sensor"),
        _count("sensor-count", "environmental-sensor", 1), _physical("usb-socket", "usb-c-connector"),
        _count("usb-count", "usb-c-connector", 1), _port("usb-port", "usb-c"),
        _physical("light", "led"), _count("light-count", "led", 1),
    )


def test_device_mention_does_not_need_duplicate_generic_row_and_counts_stay_local(tmp_path):
    source = _source(
        "Use an nRF52840 with one chip antenna, a coin-cell holder and a pushbutton.",
        ["nRF52840"], _physical("antenna", "chip-antenna"), _count("radiators", "chip-antenna", 1),
        _physical("battery", "coin-cell-holder"), _count("holders", "coin-cell-holder", 1),
        _physical("switch", "pushbutton"),
    )
    draft = reviewed_beacon.prepare(source)
    raw, bom = _construct(source, tmp_path, draft)
    reviewed_beacon.verify(bom)
    owners = {o["original_obligation_id"]: r["id"] for r in raw["requirements"]
              for o in r.get("obligations", [])}
    assert owners["antenna"] == "core" and owners["battery"] == "cell"
    assert {row["original_obligation_id"] for row in raw["obligations"]
            if row["kind"] == "quantity"} == {"radiators", "holders"}
    counts = {identifier: block.name for block in draft.spec.blocks for identifier in block.obligation_ids}
    assert counts["radiators"] == "BEACON" and counts["holders"] == "CELL"
    with pytest.raises(ValueError, match="missing typed"):
        reviewed_beacon.prepare(source.model_copy(update={"evidence": None}))
    source.obligations[1].minimum = 2
    with pytest.raises(ValueError, match="radiators"):
        reviewed_beacon.prepare(source)


def test_outline_synonym_needs_matching_mechanical_proof(tmp_path):
    source = _environment()
    source.obligations.append(IntentSlot(goal="outline", obligations=[
        dict(kind="fabrication", feature="hexagonal-outline", original_obligation_id="outline"),
    ]).obligations[0])
    _, bom = _construct(source, tmp_path, reviewed_environment.prepare(source))
    reviewed_environment.verify(bom)
    with pytest.raises(ValueError, match="outline"):
        reviewed_environment.prepare(source.model_copy(update={"form_factor": None}))


def test_compound_profile_question_requires_coverage_of_every_decision():
    from kicraft.server.composition import reviewed_question_offer

    source = _esp()
    assert reviewed_question_offer(source, [{"text": "What role should USB-C serve and what supply voltage is needed?"}])
    for suffix in ("and which protection device is required?", "or what connector pinout is needed?",
                   "and which supply voltage tolerance applies?", "? Also change the enclosure."):
        assert not reviewed_question_offer(source, [{"text": "What USB-C role is needed " + suffix}])


def test_power_source_is_not_an_extra_component_around_a_protected_cell_supply(tmp_path):
    source = _ornament("star", 5)
    source = source.model_copy(update={"obligations": [*source.obligations,
        IntentSlot(goal="battery", obligations=[_physical("supply", "battery")]).obligations[0]]})
    unresolved = canonicalize_intent(source, source.goal)
    assert "cell-interface" in {q.subject for q in unresolved.evidence.unknowns}
    assert unresolved.obligations[-1].component_class == "battery"
    assert resolve_composition(unresolved).remaining == ("supply",)
    from kicraft.server.question_policy import autonomous_cell_mate
    automatic, log = autonomous_cell_mate(unresolved, source.goal)
    assert automatic.obligations[-1].original_obligation_id == "supply"
    assert automatic.obligations[-1].component_class == "coin-cell-holder"
    assert "fit the cell separately" in log[0]
    assert unresolved.obligations[-1].component_class == "battery"
    assert autonomous_cell_mate(unresolved, source.goal + " Wired external power only.") == (unresolved, [])
    answered = canonicalize_intent(source, source.goal + "\nFit an onboard coin-cell holder.")
    assert answered.obligations[-1].component_class == "coin-cell-holder"
    assert answered.obligations[-1].original_obligation_id == "supply"
    assert not any(q.subject == "cell-interface" for q in answered.evidence.unknowns)
    selection = resolve_composition(answered)
    assert selection.complete and selection.question == reviewed_ornament.QUESTION
    _, bom = _construct(answered, tmp_path, selection.draft)
    reviewed_ornament.verify(bom)
    wired = canonicalize_intent(source, source.goal + " Use leads, no coin-cell holder.")
    assert next(o for o in wired.obligations if o.original_obligation_id == "supply").component_class == "battery"
    assert any(o.kind == "negative" and o.absent_class == "coin-cell-holder" for o in wired.obligations)


def _ornament(shape, count):
    layout = "five warm-white LEDs, one per tip" if shape == "star" else "warm-white LEDs in the head, body and base"
    mechanical = ({"kind": "fabrication", "feature": "hang-hole", "original_obligation_id": "hanger"},) if shape == "star" else (
        _physical("holder", "coin-cell-holder"),
    )
    return _source(
        f"Make a {shape}-shaped ornament with {layout}. An ATtiny402 drives the LEDs from a CR2032.",
        ["ATtiny402", "CR2032"], _physical("controller", "microcontroller"), _physical("emitters", "led"),
        _count("emitter-count", "led", count), *mechanical,
    )


@pytest.mark.parametrize(("make", "contract", "interface", "owner"), [
    (_beacon, reviewed_beacon, "exact-button-count", "core"),
    (_environment, reviewed_environment, "host-i2c", "host"),
    (_esp, reviewed_esp, "usb-port", "usb"),
    (lambda: _ornament("star", 5), reviewed_ornament, "emitters", "emitters"),
    (lambda: _ornament("snowman", 3), reviewed_ornament, "holder", "emitters"),
])
def test_replayed_typed_variants_retain_all_facts_and_realize_owned_interface(make, contract, interface, owner, tmp_path):
    source = make()
    result = resolve_composition(source)
    assert result.complete and result.contracts == (contract,)
    assert result.question == contract.QUESTION and result.profile == contract.PROFILE
    draft = result.draft
    assert draft.spec.obligations == draft.architecture.obligations == source.obligations
    spec_ids = [identifier for block in draft.spec.blocks for identifier in block.obligation_ids]
    assert sorted(spec_ids) == sorted(row.original_obligation_id for row in source.obligations)
    raw, bom = _construct(source, tmp_path, draft)
    assert {row["original_obligation_id"] for row in raw["obligations"]} == {
        row.original_obligation_id for row in source.obligations
    }
    owners = {obligation["original_obligation_id"]: row["id"] for row in raw["requirements"]
              for obligation in row.get("obligations", ())}
    assert owners[interface] == owner
    assert all(row.original_obligation_id in owners for row in source.obligations
               if obligation_requires_requirement_owner(row))
    contract.verify(bom)
    upstream = {"intent": source.model_dump()}
    spec = draft.spec.model_dump()
    assert not [finding for finding in diagnose_stage(
        "functional_spec", brief=source.goal, upstream_state=upstream, candidate=spec
    ) if finding.severity == "repair_required"]
    upstream["functional_spec"] = spec
    assert not [finding for finding in diagnose_stage(
        "architecture", brief=source.goal, upstream_state=upstream, candidate=raw
    ) if finding.severity == "repair_required"]


@pytest.mark.parametrize("constraint", [
    "Provide USB-C for both power and programming.",
    "Flash via USB-C.",
    "The board must be programmable over USB-C.",
    "The USB-C port must carry data.",
    "USB data is required.",
    "Provide data and power over USB-C.",
])
def test_textual_usb_data_requirement_blocks_power_only_witness(constraint):
    source = _esp().model_copy(update={"constraints": [constraint]})
    with pytest.raises(ValueError, match="USB data or programming"):
        reviewed_esp.prepare(source)


def test_explicit_nondata_usb_port_still_requires_power_only_consent():
    source = _esp().model_copy(update={"constraints": ["Use USB-C for power only, no USB data."]})
    result = resolve_composition(source)
    assert result.contracts == (reviewed_esp,)
    assert "power-only" in result.question and "no arbitrary host" in result.profile
    assert next(r for r in result.draft.architecture.requirements if r.id == "node").programming == "rom_uart"


@pytest.mark.parametrize(("make", "contract", "identity", "change"), [
    (_esp, reviewed_esp, "usb-port", {"protocol": "usb 2.0 device"}),
    (_esp, reviewed_esp, "control-count", {"minimum": 2}),
    (_environment, reviewed_environment, "host-i2c", {"protocol": "spi"}),
    (_beacon, reviewed_beacon, "exact-button-count", {"value": 2}),
    (lambda: _ornament("star", 5), reviewed_ornament, "hanger", {"minimum": 2}),
    (lambda: _ornament("snowman", 3), reviewed_ornament, "emitter-count", {"minimum": 4}),
])
def test_builders_refuse_additional_demands_the_witness_cannot_prove(make, contract, identity, change):
    source = make()
    for index, row in enumerate(source.obligations):
        if row.original_obligation_id == identity:
            source.obligations[index] = row.model_copy(update=change)
            break
    with pytest.raises(ValueError, match=identity):
        contract.prepare(source)


def test_generic_ornament_led_does_not_establish_color_or_unqualified_controller():
    source = _ornament("star", 5)
    no_color = source.model_copy(update={"evidence": None})
    with pytest.raises(ValueError, match="emitters"):
        reviewed_ornament.prepare(no_color)
    other_order = source.model_copy(update={"named_parts": ["ATtiny402-SSN", "CR2032"]})
    with pytest.raises(ValueError, match="order"):
        reviewed_ornament.prepare(other_order)


def test_series_capacity_sums_independent_full_input_reservations(tmp_path):
    source = _esp()
    draft = reviewed_esp.prepare(source)
    raw, _ = _construct(source, tmp_path, draft)
    upstream = {"intent": source.model_dump(), "functional_spec": draft.spec.model_dump()}

    def overloads(candidate):
        return [finding for finding in diagnose_stage(
            "architecture", brief=source.goal, upstream_state=upstream, candidate=candidate,
        ) if finding.code == "architecture_power_path_capacity_insufficient"]

    assert not overloads(raw)
    buck = next(row for row in raw["requirements"] if row["id"] == "buck")
    other = {**buck, "id": "other-buck", "ports": {**buck["ports"], "output": "+3V3_OTHER"}}
    overloaded = {
        **raw, "requirements": [*raw["requirements"], other],
        "rail_voltages": {**raw["rail_voltages"], "+3V3_OTHER": 3.3},
    }
    finding, = overloads(overloaded)
    assert "1.2 A" in finding.message and "+5v_sw" in finding.evidence


def test_explicit_profile_assumption_is_not_discarded_by_builder():
    source = _beacon().model_copy(update={"assumptions": ["Must use a rechargeable LIR2032."]})
    with pytest.raises(ValueError, match="operating constraint"):
        reviewed_beacon.prepare(source)
