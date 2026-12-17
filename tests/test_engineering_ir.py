import json
from dataclasses import FrozenInstanceError

import pytest

from kicraft.design.engineering_ir import engineering_ir
from kicraft.design.models import IntentSlot


def _physical(identifier, component):
    return dict(kind="physical", original_obligation_id=identifier, component_class=component)


def _count(identifier, subject, minimum):
    return dict(kind="quantity", original_obligation_id=identifier, subject=subject, minimum=minimum)


def _limit(identifier, quantity, relation, unit, **bounds):
    return dict(kind="quantitative", original_obligation_id=identifier, quantity=quantity,
                relation=relation, unit=unit, **bounds)


def test_exact_item_count_keeps_owned_minimum_and_ignores_preferences():
    intent = IntentSlot(goal="Indicate power", obligations=[
        _physical("lights", "0805 LEDs"), _count("light-count", "0805 led", 2),
    ], evidence={"quantities": [
        dict(subject="led-0805", relation="equal", values=(4,), unit="items", strength="required"),
        dict(subject="led-0805", relation="equal", values=(6,), unit="items", strength="preferred"),
    ]})
    ir = engineering_ir(intent, {"lights", "light-count"})
    (demand,) = ir.demands
    assert (demand.id, demand.count, demand.exact_count) == ("lights", 4, 4)
    assert demand.ids == ("lights", "light-count")
    assert demand.features == {"led-0805"}
    assert ir.unresolved == ()


def test_open_subset_cannot_make_ambiguous_counts_ownable():
    intent = IntentSlot(goal="Expose two banks", obligations=[
        _physical("first-bank", "pin-header"), _physical("other-bank", "pin-header"),
        _count("bank-count", "pin headers", 3), _count("pin-count", "pins on the pin header", 8),
    ])
    ir = engineering_ir(intent, {"first-bank", "bank-count", "pin-count", "missing-id"})
    (demand,) = ir.demands
    assert (demand.count, demand.exact_count, demand.ids) == (1, None, ("first-bank",))
    assert set(ir.unresolved) == {"bank-count", "pin-count", "missing-id"}
    assert [(q.id, q.owner_id, q.values) for q in ir.quantities] == [
        ("bank-count", None, (3,)), ("pin-count", None, (8,)),
    ]
    assert {fact.id for fact in ir.provenance} == {"first-bank", "other-bank", "bank-count", "pin-count"}


def test_count_ownership_preserves_exact_class_before_aliases():
    intent = IntentSlot(goal="Use separate adjustments", obligations=[
        _physical("coarse", "trim-pot"), _physical("fine", "trim-potentiometer"),
        _count("coarse-count", "trim-pot", 2),
    ], services=[dict(owner="coarse", function="digital_input"), dict(owner="fine", function="digital_input")])
    ir = engineering_ir(intent, {"coarse", "coarse-count"})
    assert {d.id: (d.count, d.ids) for d in ir.demands} == {"coarse": (2, ("coarse", "coarse-count"))}
    assert [(s.owner, s.function) for s in ir.services] == [("coarse", "digital_input")]


def test_incompatible_counts_stay_unresolved_instead_of_selecting_an_exact_count():
    intent = IntentSlot(goal="Drive LEDs", obligations=[
        _physical("lights", "led"), _count("at-least-three", "led", 3),
        _limit("exactly-two", "led", "equal", "items", value=2),
    ])
    ir = engineering_ir(intent, {"lights", "at-least-three", "exactly-two"})
    assert set(ir.unresolved) == {"lights", "at-least-three", "exactly-two"}
    assert ir.demands[0].exact_count is None
    assert {q.id: q.values for q in ir.quantities} == {"exactly-two": (2,), "at-least-three": (3,)}


def test_global_exclusions_and_mechanics_never_become_demands():
    intent = IntentSlot(goal="A passive round board", constraints=["No tall parts"], named_parts=["Exact-ABC"],
                        form_factor={"shape": "circle", "size_mm": 24, "note": "round board"}, obligations=[
        _physical("legacy-exclusion", "no microcontroller"),
        dict(kind="negative", original_obligation_id="no-sockets", absent_class="bnc-connector"),
        dict(kind="fabrication", original_obligation_id="copper", feature="copper-area", minimum=8, unit="mm2"),
        _limit("diameter", "board diameter", "maximum", "mm", value=24),
    ], evidence={"parts": [
        dict(kind="exact_order", name="Exact-ABC", identity="exact-abc", package="QFN-24", strength="required",
             source=dict(start=0, end=9, text="Exact-ABC")),
    ], "exclusions": [dict(kind="identity", subject="other-abc", strength="required")]})
    ir = engineering_ir(intent, {"legacy-exclusion"})
    assert ir.demands == ()
    assert {(c.subject, c.value) for c in ir.constraints if c.kind == "negative"} == {
        ("microcontroller", "physical_class"), ("bnc-connector", "physical_class"), ("other-abc", "identity"),
    }
    assert [(c.subject, c.minimum, c.unit) for c in ir.constraints if c.kind == "fabrication"] == [
        ("copper-area", 8, "mm2"),
    ]
    assert ir.mechanical.shape == "circle" and ir.mechanical.size_mm == 24
    (limit,) = ir.limits
    assert (limit.id, limit.relation, limit.unit, limit.value, limit.board_level) == ("diameter", "maximum", "mm", 24, True)

    context = ir.context()
    assert json.loads(json.dumps(context, allow_nan=False)) == context
    assert context["evidence"]["parts"][0]["package"] == "QFN-24"
    assert context["evidence"]["parts"][0]["source"]["text"] == "Exact-ABC"
    assert context["named_parts"] == ["Exact-ABC"]
    assert any(c["subject"] == "No tall parts" for c in context["constraints"])
    context["named_parts"].append("invented")
    intent.named_parts.clear()
    intent.form_factor.size_mm = 12
    assert ir.named_parts == ("Exact-ABC",) and ir.mechanical.size_mm == 24
    with pytest.raises(FrozenInstanceError):
        limit.value = 12


def test_sources_transfers_loads_and_evidence_limits_preserve_operands():
    intent = IntentSlot(goal="Scale a signal for acquisition", obligations=[
        _physical("battery", "battery-pack"),
        dict(kind="external_analog_source", original_obligation_id="sensor", minimum_v=-3, maximum_v=3,
             may_drive_unpowered=False, source_impedance_ohm=200),
        dict(kind="conversion", original_obligation_id="scale", input_kind="sensor voltage",
             output_kind="ADC voltage", behavior="Scale and offset"),
        dict(kind="external_interface", original_obligation_id="output", protocol="uart"),
        _limit("adc", "ADC window", "range", "mV", minimum=100, maximum=2400),
    ], evidence={"quantities": [
        dict(subject="sample-rate", relation="alternatives", values=(1000, 5000), unit="Hz", strength="required"),
    ], "unknowns": [dict(decision_id="intent.clock", subject="clock", reason="missing", text="Which clock source?")]})
    ir = engineering_ir(intent, {row.original_obligation_id for row in intent.obligations})
    assert ir.demands == ()
    sources = {s.id: s for s in ir.sources}
    assert sources["battery"].kind == "off-board"
    assert (sources["sensor"].minimum_v, sources["sensor"].maximum_v, sources["sensor"].may_drive_unpowered) == (-3, 3, False)
    (transfer,) = ir.transfers
    assert sources["scale"].subject == transfer.input_kind == "sensor voltage"
    assert {(load.id, load.subject) for load in ir.loads} == {("scale", "ADC voltage"), ("output", "uart")}
    assert [(interface.id, interface.protocol) for interface in ir.interfaces] == [("output", "uart")]
    assert {(limit.id, limit.relation, limit.unit, limit.value, limit.values) for limit in ir.limits} == {
        ("adc", "range", "mV", None, (100, 2400)),
        ("evidence.quantities.0", "alternatives", "Hz", None, (1000, 5000)),
    }
    assert {(limit.normalized_quantity, limit.normalized_unit, limit.normalized_values) for limit in ir.limits} == {
        ("adc-window", "V", (0.1, 2.4)),
        ("sample-rate", "Hz", (1000, 5000)),
    }
    assert ir.unresolved == ("intent.clock",)
