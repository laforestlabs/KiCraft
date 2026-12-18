from __future__ import annotations

import pytest
from pydantic import ValidationError

from kicraft.design.models import ConversationState, IntentSlot, QuantitativeObligation
from kicraft.design.requirements import canonicalize_intent, requirement_questions


def _intent(**fields):
    return IntentSlot(goal="Make the requested board", **fields)


def _questions(brief, source=None):
    return {question.decision_id for question in requirement_questions(source or _intent(), brief)}


@pytest.mark.parametrize("current", ["1 A", "1000 mA"])
def test_external_output_load_is_scoped_to_its_terminal(current):
    source = _intent(obligations=[dict(kind="quantitative", original_obligation_id="amps",
                                      quantity="output current", relation="minimum", value=1, unit="A")])
    brief = f"5 V input; 3.3 V output screw terminal(s) with at least {current} external load."
    assert "intent.output-current" not in _questions(brief, source)
    assert "intent.output-current" in _questions(brief.replace("output", "input"), source)


def test_selector_owns_description_only_when_supported_by_its_registered_mate():
    name = "CR2032 coin cell"
    source = _intent(named_parts=[name])
    intent = canonicalize_intent(source, f"Powered by a {name}.")
    assert intent.named_parts == ["CR2032"]
    assert any(p.source and p.source.text == "CR2032" for p in intent.evidence.parts)
    assert canonicalize_intent(intent, f"Powered by a {name}.") == intent
    for specific in ("CR2032 rechargeable coin cell", "CR2032 coin cell holder",
                     "CR2032 lithium", "CR2032-XL"):
        assert specific in canonicalize_intent(_intent(named_parts=[specific]), f"Use {specific}.").named_parts


def test_redundant_family_role_is_not_an_extra_order():
    source = _intent(named_parts=["STM32 MCU", "STM32F103C8T6"],
                     obligations=[dict(kind="physical", original_obligation_id="cpu", component_class="microcontroller")])
    brief = "Use an STM32 MCU, specifically STM32F103C8T6."
    normalized = canonicalize_intent(source, brief)
    assert set(normalized.named_parts) == {"STM32", "STM32F103C8T6"}
    assert canonicalize_intent(normalized, brief) == normalized


@pytest.mark.parametrize("protocol", ["constant-current-power-led-output", "constant-current-led-power-output"])
def test_protocol_normalization_needs_grounded_load_and_preserves_owner(protocol):
    source = _intent(obligations=[dict(kind="external_interface", original_obligation_id="sink", protocol=protocol)])
    normalized = canonicalize_intent(source, "Drive one power LED at constant current.")
    assert [(o.original_obligation_id, o.protocol) for o in normalized.obligations] == [
        ("sink", "constant-current-led-output")]
    assert canonicalize_intent(source, "Drive a load.").obligations[0].protocol == protocol


def test_stepper_output_alias_needs_an_explicit_motor():
    source = _intent(obligations=[dict(kind="external_interface", original_obligation_id="coil",
                                       protocol="stepper-motor-power-output")])
    assert canonicalize_intent(source, "A stepper motor controller").obligations[0].protocol == "stepper-motor-output"
    assert canonicalize_intent(source, "A DC power output").obligations == source.obligations


def test_motor_terminal_direction_is_a_decision_not_a_measured_supply():
    from kicraft.server.question_policy import autonomous_assumptions

    source = _intent(obligations=[
        dict(kind="physical", original_obligation_id="input", component_class="screw-terminal"),
        dict(kind="quantitative", original_obligation_id="rail", quantity="input voltage",
             relation="equal", value=18, unit="V"),
    ])
    brief = "Motor driver, separate controls, an 18 V screw terminal."
    normalized = canonicalize_intent(source, brief)
    assert {(q.subject, q.strength) for q in normalized.evidence.quantities if q.unit == "V"} == {
        ("terminal-voltage", "required"), ("input-voltage", "inferred")}
    assert any("18 V" in line and "current-limited DC" in line for line in autonomous_assumptions(normalized, []))
    for alternative in ("24 V screw terminal", "18 V screw terminal rated for 2 A", "18 V screw terminal output"):
        with pytest.raises(ValueError, match="input voltage"):
            autonomous_assumptions(canonicalize_intent(source, brief.replace("18 V screw terminal", alternative)), [])


def test_terminal_role_reuses_the_explicit_voltage_not_a_provider_yes():
    from kicraft.server.question_policy import autonomous_assumptions
    source = _intent(obligations=[dict(kind="physical", original_obligation_id="terminal", component_class="screw-terminal")])
    normalized = canonicalize_intent(source, "Stepper motor driver with an 18 V screw terminal.")
    question = {"text": "Is the 18 V screw terminal a motor supply input?", "topics": ["supply"],
                "options": ["Yes", "No"]}
    lines = autonomous_assumptions(normalized, [question])
    assert "current-limited DC" in lines[-1] and "Yes" not in lines[-1]
    shared = dict(question, text="Is the 18 V screw terminal the board's power input?")
    assert "current-limited DC" in autonomous_assumptions(normalized, [shared])[-1]
    with pytest.raises(ValueError, match="No bounded"):
        autonomous_assumptions(normalized, [dict(shared, topics=["supply", "logic"])])
    with pytest.raises(ValueError, match="No bounded"):
        autonomous_assumptions(normalized, [{**question, "text": "Is the 24 V screw terminal a motor supply input?"}])


def test_qwiic_alias_preserves_the_required_connector():
    source = _intent(obligations=[dict(kind="external_interface", original_obligation_id="bus", protocol="i2c-qwiic")])
    assert canonicalize_intent(source, "Qwiic header").obligations == source.obligations
    raw = source.model_dump()
    raw["obligations"].append(dict(kind="physical", original_obligation_id="device", component_class="qwiic-connector"))
    normalized = canonicalize_intent(IntentSlot.model_validate(raw), "Qwiic header")
    assert normalized.obligations[0].protocol == "i2c" and normalized.obligations[1].component_class == "qwiic-connector"


def test_controller_usb_role_requires_real_evidence_not_a_connector():
    source = _intent(obligations=[dict(kind="physical", component_class="mcu", original_obligation_id="main")])
    brief = "A controller board with USB Type-C and expansion headers."
    assert _questions(brief, source) == {"intent.usb-role"}
    assert not _questions(brief + "\nBoth power and data.", source)
    assert not _questions("A controller programmed via USB-C for data.", source)
    assert not _questions("A controller without USB-C.", source)
    assert not _questions("A controller powered from USB-C.", source)
    assert not _questions("A USB-C socket breakout.")


def test_cell_load_retains_package_and_requires_a_duty_choice():
    source = _intent(obligations=[
        dict(kind="physical", component_class="led", original_obligation_id="light"),
        dict(kind="quantity", subject="led", minimum=3, original_obligation_id="amount"),
    ])
    brief = "A CR2025 supplies three 0805 LEDs."
    normalized = canonicalize_intent(source, brief)
    assert normalized.obligations[0].component_class == normalized.obligations[1].subject == "led-0805"
    assert _questions(brief, source) == {"intent.emitter-duty"}
    assert not _questions(brief + " They can run one at a time.", source)
    assert not _questions("USB powered LEDs without a coin cell.", source)
    assert not _questions("CR2025 holder and no LEDs.")
    mixed = canonicalize_intent(source, brief + " Add two other LEDs on the panel.")
    assert mixed.obligations[1].subject == "led"


def test_exact_orders_and_nonphysical_names_survive_roundtrip():
    brief = (
        "Use an STM32L0 MCU, MAX31855KASA+T thermocouple amplifier, and PCA9685PW,118. "
        "Expose I²C on Qwiic and USB-C; a CR2032 powers the board. "
        "Use MPN QP-77/12+ for the switch."
    )
    source = _intent(named_parts=["MAX31855KASA+T", "PCA9685PW,118", "I²C"])
    intent = canonicalize_intent(source, brief)
    facts = {part.name: part for part in intent.evidence.parts}
    assert facts["MAX31855KASA+T"].kind == "exact_order"
    assert facts["PCA9685PW,118"].kind == "exact_order"
    assert facts["QP-77/12+"].kind == "exact_order"
    assert facts["STM32L0"].kind == "family"
    assert facts["CR2032"].kind == "device"
    assert facts["CR2032"].physical_class is None
    assert all(facts[name].kind == "interface" and facts[name].physical_class is None
               for name in ("I²C", "Qwiic", "USB-C"))
    for fact in intent.evidence.parts:
        span = fact.source
        assert brief[span.start:span.end] == span.text == fact.name
    with pytest.raises(ValidationError, match="frozen"):
        facts["MAX31855KASA+T"].source.start = 0
    assert "QP-77/12+" in intent.named_parts
    assert ConversationState.model_validate_json(ConversationState(intent=intent).model_dump_json()).intent == intent
    assert canonicalize_intent(intent, brief) == intent
    assert source.named_parts == ["MAX31855KASA+T", "PCA9685PW,118", "I²C"]


def test_explicit_header_standard_does_not_change_a_separate_header():
    source = _intent(obligations=[
        dict(kind="physical", component_class="pin-header", original_obligation_id="port"),
        dict(kind="quantity", subject="pin-header", original_obligation_id="count", minimum=1),
    ])
    for brief, expected in (("One Qwiic header", "qwiic-connector"),
                            ("Qwiic header and separate header", "pin-header"),
                            ("Pin header without Qwiic", "pin-header")):
        port, count = canonicalize_intent(source, brief).obligations
        assert port.component_class == count.subject == expected


def test_connector_class_does_not_widen_protocol_or_guess_gender():
    source = _intent(obligations=[dict(kind="physical", original_obligation_id="usb", component_class="usb-c-connector")])
    ambiguous = canonicalize_intent(source, "Use USB-C for power.")
    explicit = canonicalize_intent(source, "Use a USB-C receptacle for power.")
    assert ambiguous.obligations[0].component_class == "usb-c-connector"
    assert explicit.obligations[0].component_class == "usb-c-receptacle"
    assert explicit.obligations[0].original_obligation_id == "usb"
    assert not requirement_questions(ambiguous, "Use USB-C for power.")


@pytest.mark.parametrize(('unit', 'magnitude'), [('mHz', .001), ('MHz', 1e6), ('mV', .001), ('MV', 1e6), ('mA', .001), ('MA', 1e6)])
def test_si_prefix_case_is_engineering_evidence(unit, magnitude):
    intent = canonicalize_intent(_intent(), f'Input signal: 1 {unit}.')
    assert [row.values for row in intent.evidence.quantities] == [(magnitude,)]


def test_dimensions_keep_units_value_and_strength_without_copying_part_pitch_to_board():
    brief = "Use a 30 × 2.5 cm PCB outline with 0.1-inch headers. Prefer a 25 mm board height."
    intent = canonicalize_intent(_intent(), brief)
    quantities = {(q.subject, q.strength): q for q in intent.evidence.quantities}
    assert quantities["board-width", "required"].values == (300,)
    assert quantities["board-height", "required"].values == (25,)
    assert quantities["board-height", "preferred"].values == (25,)
    assert quantities["header-pitch", "required"].values == (2.54,)
    assert quantities["header-pitch", "required"].source.text == "0.1-inch"
    assert {(r.quantity, r.value, r.unit) for r in intent.obligations} == {
        ("board width", 300, "mm"), ("board height", 25, "mm"),
    }
    assert canonicalize_intent(intent, brief) == intent


def test_named_component_exclusion_is_never_a_positive_order():
    brief = "No microcontroller and no BME280. Use ATtiny1614 with six 0805 LEDs."
    intent = canonicalize_intent(_intent(named_parts=["BME280", "ATtiny1614"]), brief)
    assert intent.named_parts == ["ATtiny1614"]
    exclusions = {(row.kind, row.subject) for row in intent.evidence.exclusions}
    assert exclusions == {("physical_class", "microcontroller"), ("identity", "bme280")}
    assert next(row for row in intent.evidence.quantities if row.subject == "led-0805").values == (6,)
    assert _questions(brief, intent) == {"intent.exclude-microcontroller"}


@pytest.mark.parametrize(("brief", "missing"), [
    ("A passive two-way speaker crossover for 8 ohm speakers.", {"intent.crossover-frequency"}),
    ("A passive two-way speaker crossover for 8 ohm speakers at 2 kHz.", set()),
    ("A high-side MOSFET load switch driving a 10 A load.", {"intent.load-voltage"}),
    ("A 24 V input to a high-side MOSFET load switch driving a 10 A load.", set()),
    ("A servo driver with a power input.", {"intent.servo-supply-voltage"}),
    ("A servo driver with a 5–6 V servo supply.", set()),
    ("An isolated RS-485 transceiver with external field-side power.", set()),
    ("An isolated RS-485 transceiver.", {"intent.field-supply-source"}),
    ("LoRa in the United States at 915 MHz, with a digital screw-terminal sensor input.", set()),
    ("A stepper motor controller with an A4988. The 12 V input powers the motor.", set()),
    ("A USB-C PD trigger with switchable 9 V, 12 V, or 20 V outputs.", {"intent.output-current"}),
    ("A USB-C PD trigger with switchable 9 V, 12 V, or 20 V outputs. Required output current 500 mA.", set()),
    ("A relay board. Relay contacts: 30 VDC, 5 A maximum.", set()),
    ("A USB-C input to a dual USB-A power splitter with per-port current limiting.", set()),
    ("An off-board sensor via I2C.", {"intent.i2c-cable-loading"}),
    ("An I²C sensor on a remote board, cable up to 10 cm, inside the enclosure.",
     {"intent.i2c-cable-loading"}),
    ("Remote I2C sensor. Cable 10 cm, maximum 80 pF, inside the enclosure.", set()),
    ("I2C with no external off-board targets.", set()),
])
def test_clarification_only_when_a_material_fact_is_missing(brief, missing):
    assert _questions(brief) == missing


@pytest.mark.parametrize("value,unit,grounded", [
    (18, "V DC", True), (18000, "mVDC", True), (18, "VAC", False), (18, "V RMS", False),
])
def test_voltage_qualifiers_do_not_conflate_dc_with_ac(value, unit, grounded):
    source = _intent(obligations=[dict(kind="quantitative", original_obligation_id="supply",
                                       quantity="input voltage", relation="equal", value=value, unit=unit)])
    evidence = canonicalize_intent(source, "Use an 18 V input.").evidence
    assert bool(evidence.unknowns) is not grounded


def test_fixed_regulator_target_does_not_turn_connector_or_rating_into_output():
    slot = _intent(obligations=[dict(kind="quantitative", original_obligation_id="target",
                                     quantity="output voltage", relation="equal", value=3.3, unit="V")])
    assert not _questions("Board with an onboard SMT 3.3 V regulator.", slot)
    for label in ("3.3 V screw terminal", "maximum 3.3 V regulator", "3.3 V regulator input"):
        assert "intent.output-voltage" in _questions(label, slot)


def test_distinct_supply_roles_and_switch_choices_do_not_conflict():
    brief = "USB-C PD trigger with 5 V logic supply and switch-selectable 9 V, 12 V, or 20 V output. Output current is at least 0.5 A."
    evidence = canonicalize_intent(_intent(), brief).evidence
    quantities = {row.subject: row for row in evidence.quantities}
    assert quantities["logic-supply-voltage"].values == (5,)
    assert quantities["output-voltage"].relation == "alternatives"
    assert quantities["output-voltage"].values == (9, 12, 20)
    assert quantities["output-current"].relation == "minimum"
    assert not evidence.contradictions
    assert not evidence.unknowns


@pytest.mark.parametrize("selection", ("9/12/20 V", "9, 12, or 20 V", "9 V, 12 V, 20 V"))
def test_compact_voltage_selections_are_not_conflicting_setpoints(selection):
    source = _intent(obligations=[
        dict(kind="quantitative", original_obligation_id=f"selection-{v}", quantity="output voltage",
             relation="equal", value=v, unit="V") for v in (9, 12, 20)
    ])
    brief = f"A USB PD trigger with switch-selectable {selection} output. Output current is 2 A."
    evidence = canonicalize_intent(source, brief).evidence
    assert not evidence.contradictions
    assert not evidence.unknowns
    assert next(row for row in evidence.quantities if row.subject == "output-voltage").values == (9, 12, 20)


def test_unbacked_power_off_safety_assumption_is_not_an_operating_fact():
    source = _intent(obligations=[dict(
        kind="external_analog_source", original_obligation_id="source", may_drive_unpowered=False,
    )])
    bare = "Read an external analog input."
    assert _questions(bare, source) == {"intent.external-signal-power-off"}
    proven = "Read an external analog input. The source is disconnected while the board is off."
    assert not _questions(proven, source)
    evidence = canonicalize_intent(source, proven).evidence
    condition = evidence.operating_facts[0]
    assert condition.value is False and condition.strength == "required"
    assert proven[condition.source.start:condition.source.end] == condition.source.text


def test_quantitative_conflicts_preserve_original_obligation():
    source = _intent(obligations=[QuantitativeObligation(
        kind="quantitative", original_obligation_id="v", quantity="input voltage", relation="equal", value=50, unit="V",
    )])
    brief = "Build a circuit with an input voltage of 5000 mV and output voltage of 3.3 V."
    fixed = canonicalize_intent(source, brief)
    assert fixed.obligations[0] == source.obligations[0]
    assert _questions(brief, fixed) == {"intent.input-voltage"}
    assert _questions("Input voltage is 5 V. Input voltage is 12 V.", source) == {"intent.input-voltage"}
    inferred = canonicalize_intent(source, "Build a circuit from an external supply.").evidence.unknowns
    assert [(row.decision_id, row.reason) for row in inferred] == [("intent.input-voltage", "unsafe_inference")]


def test_conflicting_component_count_is_not_reduced_by_normalization():
    source = _intent(obligations=[dict(
        kind="quantity", original_obligation_id="bncs", subject="bnc-connector", minimum=3,
    )])
    brief = "A passive filter with two BNC connectors."
    normalized = canonicalize_intent(source, brief)
    assert normalized.obligations[0] == source.obligations[0]
    assert _questions(brief, normalized) == {"intent.bnc-connector"}


def test_preferred_order_stays_evidence_and_strict_quantity_is_not_inclusive():
    brief = "Prefer MPN ZX-88/2. Board width must be less than 30 mm. Board width is exactly 30 mm."
    normalized = canonicalize_intent(_intent(named_parts=["ZX-88/2"]), brief)
    assert normalized.named_parts == []
    assert [(part.name, part.strength) for part in normalized.evidence.parts] == [
        ("ZX-88/2", "preferred"),
    ]
    assert {(quantity.relation, quantity.values) for quantity in normalized.evidence.quantities} == {
        ("less_than", (30,)), ("equal", (30,)),
    }
    assert _questions(brief, normalized) == {"intent.board-width"}


def test_omitted_header_pitch_uses_only_the_single_stated_dimension():
    source = _intent(obligations=[dict(kind="physical", original_obligation_id="host", component_class="pin-header")])
    normalized = canonicalize_intent(source, "Route the signals to 0.1-inch headers.")
    pitch = normalized.obligations[-1]
    assert (pitch.quantity, pitch.value, pitch.unit) == ("header pitch", 2.54, "mm")
    assert canonicalize_intent(normalized, "Route the signals to 0.1-inch headers.") == normalized
    assert canonicalize_intent(source, "Use pin headers.").obligations == source.obligations


def test_single_power_domain_requires_explicit_inlet_not_just_connector():
    source = _intent(obligations=[
        dict(kind="physical", original_obligation_id="connector", component_class="usb-c-connector"),
        dict(kind="conversion", original_obligation_id="regulation", input_kind="DC power",
             output_kind="analog voltage", behavior="regulation"),
    ])
    for brief in ("A USB-C connector", "USB-C input or battery", "USB-C input and another USB-C input",
                  "A USB-C input and a 12 V screw terminal"):
        assert canonicalize_intent(source, brief).obligations[1].input_kind == "DC power"
    resolved = canonicalize_intent(source, "USB-C input.")
    assert resolved.obligations[1].input_kind == "USB-C input power"
    assert resolved.obligations[1].original_obligation_id == "regulation"
    assert source.obligations[1].input_kind == "DC power"
    as_interface = _intent(obligations=[
        dict(kind="external_interface", original_obligation_id="entry", protocol="usb-c"),
        source.obligations[1],
    ])
    rebound = canonicalize_intent(as_interface, "USB-C input.")
    assert rebound.obligations[1].input_kind == "USB-C input power"
    assert rebound.obligations[0].original_obligation_id == "entry"
    assert any(o.kind == "physical" and o.component_class == "usb-c-connector" for o in rebound.obligations)


def test_generic_usb_protocol_requires_an_unambiguous_connector():
    source = _intent(obligations=[
        dict(kind="physical", original_obligation_id="jack", component_class="usb-c-connector"),
        dict(kind="external_interface", original_obligation_id="port", protocol="usb"),
    ])
    assert canonicalize_intent(source, "Use USB-C.").obligations[-1].protocol == "usb-c"
    for brief in ("USB-C and USB-A", "USB-C host", "USB-C PD", "USB-C for data"):
        assert canonicalize_intent(source, brief).obligations[-1].protocol == "usb"


def test_package_family_cannot_be_overwritten_by_a_lead_count():
    source = _intent(obligations=[dict(kind="quantitative", original_obligation_id="package",
                     quantity="QFN package pins", relation="equal", unit="pins", value=48)])
    assert canonicalize_intent(source, "QFN-48").obligations[0].quantity == "QFN-48 package pins"
    for brief in ("LQFP-48", "QFN-32", "QFN-48 and QFN-32"):
        assert canonicalize_intent(source, brief).obligations == source.obligations


def test_device_package_and_connector_dimensions_keep_separate_roles():
    brief = "Use STM32F103 (LQFP-48) on a 60 x 45 mm PCB; break out the signals to a 2x10 0.1-inch GPIO header."
    normalized = canonicalize_intent(_intent(), brief)
    device = next(part for part in normalized.evidence.parts if part.name == "STM32F103")
    assert device.package == "LQFP-48"
    assert brief[device.package_source.start:device.package_source.end] == "LQFP-48"
    dimensions = {row.subject: row.values for row in normalized.evidence.quantities}
    assert dimensions == {
        "board-width": (60,), "board-height": (45,), "header-row": (2,),
        "header-column": (10,), "header-pin": (20,), "header-pitch": (2.54,),
    }


def test_ratings_refuse_incompatible_named_converter_without_substituting_it():
    brief = "A 5 V to 3.3 V 3 A buck converter board (TPS5430) with screw terminals."
    fixed = canonicalize_intent(_intent(), brief)
    assert fixed.named_parts == ["TPS5430"]
    assert {(row.subject, row.values) for row in fixed.evidence.quantities} >= {
        ("input-voltage", (5,)), ("output-voltage", (3.3,)), ("output-current", (3,)),
    }
    assert [(row.decision_id, row.reason) for row in fixed.evidence.contradictions] == [
        ("intent.regulator-input-voltage", "contradiction"),
    ]
    assert not _questions(brief.replace("5 V to", "12 V to"))


@pytest.mark.parametrize("wording", [
    "The high-side load switch drives a 10 A load.",
    "The high-side switch drives a 10000 mA load.",
])
def test_switch_output_current_is_grounded_in_the_switched_load(wording):
    source = _intent(obligations=[dict(
        kind="quantitative", original_obligation_id="current", quantity="output current",
        relation="maximum", value=10, unit="A",
    )])
    normalized = canonicalize_intent(source, wording)
    (row,) = normalized.obligations
    assert (row.original_obligation_id, row.quantity, row.relation, row.value) == ("current", "load current", "maximum", 10)
    assert "intent.output-current" not in _questions(wording, normalized)
    assert not normalized.evidence.contradictions
    assert canonicalize_intent(normalized, wording) == normalized

    conflict = canonicalize_intent(source, "The high-side switch drives an 11 A load.")
    (decision,) = conflict.evidence.contradictions
    assert decision.subject == "load-current"
    assert decision.sources[0].text == "11 A"
    assert conflict.obligations[0].value == 10


@pytest.mark.parametrize("wording", [
    "The converter drives a 10 A load.",
    "Use a high-side switch for control and a separate adapter for a 10 A load.",
    "The high-side switch drives a 10 A load. Auxiliary output current is 4 A.",
    "The high-side switch drives a 10 A load. Limit the output current to 8 A.",
])
def test_a_load_rating_does_not_ground_an_unrelated_output_current(wording):
    source = _intent(obligations=[dict(
        kind="quantitative", original_obligation_id="aux", quantity="output current",
        relation="equal", value=10, unit="A",
    )])
    normalized = canonicalize_intent(source, wording)
    assert normalized.obligations[0] == source.obligations[0]
    assert "intent.output-current" in _questions(wording, normalized)


@pytest.mark.parametrize(("brief", "negative"), [
    ("Use a plus/minus 12 V dual-rail supply from a 24 V input using a DC-DC converter.", -12),
    ("DC-DC conversion from 24 V to +12 V and −5 V output rails.", -5),
    ("Generate -12000 mV / +12 V output rails from a 24 V input using a DC/DC converter.", -12),
    ("Use a 24 VDC to ±12 V DC-DC converter.", -12),
])
def test_directed_bipolar_conversion_transfers_omitted_quantities(brief, negative):
    transfer = dict(kind="conversion", original_obligation_id="transfer", input_kind="DC voltage",
                    output_kind="dual-rail DC voltage", behavior="DC-DC conversion")
    normalized = canonicalize_intent(_intent(obligations=[transfer]), brief)
    assert normalized.obligations[0].model_dump() == transfer
    assert {(r.quantity, r.value, r.unit) for r in normalized.obligations[1:]} == {
        ("input voltage", 24, "V"), ("positive rail voltage", 12, "V"), ("negative rail voltage", negative, "V"),
    }
    for q in normalized.evidence.quantities:
        assert q.strength == "required" and brief[q.source.start:q.source.end] == q.source.text
    assert canonicalize_intent(normalized, brief) == normalized


def test_bipolar_input_and_voltage_tolerance_do_not_establish_output_rails():
    brief = "Use a DC-DC converter with ±12 V input. The output voltage is 3.3 V ± 0.1 V."
    normalized = canonicalize_intent(_intent(obligations=[dict(
        kind="conversion", original_obligation_id="convert", input_kind="power",
        output_kind="power", behavior="DC-DC conversion",
    )]), brief)
    assert not any(q.subject in {"positive-rail-voltage", "negative-rail-voltage"}
                   for q in normalized.evidence.quantities)
    assert not any(row.kind == "quantitative" for row in normalized.obligations)


def test_repeated_polarity_has_a_contradiction_not_a_replaced_voltage():
    brief = "Use ±12 V dual-rail supply from a 24 V input using a DC-DC converter. Negative output is −5 V."
    source = _intent(obligations=[dict(
        kind="quantitative", original_obligation_id="neg", quantity="negative output rail voltage",
        relation="equal", value=-12, unit="V",
    )])
    normalized = canonicalize_intent(source, brief)
    assert normalized.obligations == source.obligations
    assert [q.subject for q in normalized.evidence.contradictions] == ["negative-rail-voltage"]


def test_converter_current_does_not_bind_to_later_input_connector():
    brief = "18 V to 9 V 2 A buck converter with input and output terminals"
    source = _intent(obligations=[dict(kind="quantitative", original_obligation_id="rating",
                                      quantity="output current", relation="equal", value=2, unit="A")])
    evidence = canonicalize_intent(source, brief).evidence
    assert [(q.subject, q.values) for q in evidence.quantities if q.unit == "A"] == [("output-current", (2,))]
    assert not any(q.subject == "output-current" for q in evidence.unknowns)