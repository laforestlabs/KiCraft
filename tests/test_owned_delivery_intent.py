from __future__ import annotations

import pytest
from pydantic import ValidationError

from kicraft.design.engineering_ir import engineering_ir
from kicraft.design.models import ConversationState, ElectricalService, IntentSlot
from kicraft.design.requirements import canonicalize_intent, source_operands
from kicraft.server.stage_contracts import StageSchemaError, _normalize_stage_response


_BRIEF = (
    "Use a 12 V input on a screw terminal. Maximum input current is 2 amperes. "
    "A regulator feeds the sensor screw-terminal output. "
    "The sensor output voltage is 3300 mV and its output current is 400 mA. "
    "A step-down converter feeds the fan screw-terminal output. "
    "The fan output voltage is 5 V and its output current is 800 mA."
)


def _physical(identifier, component_class):
    return dict(kind="physical", original_obligation_id=identifier, component_class=component_class)


def _service(owner, function, **scope):
    return dict(owner=owner, function=function, **scope)


def _provider_draft(brief=_BRIEF):
    operands = source_operands(brief)
    refs = {operand["text"]: ref for ref, operand in operands.items()}
    rows = [
        _physical("inlet", "screw-terminal"),
        _physical("sensor_outlet", "screw-terminal"),
        _physical("fan_outlet", "screw-terminal"),
        _physical("sensor_supply", "voltage-regulator"),
        dict(kind="transfer", original_obligation_id="fan_supply", source="DC power",
             operator="step down", sink="DC power"),
    ]
    rows.extend(dict(kind="source", original_obligation_id=identifier, ref=refs[text]) for identifier, text in (
        ("input_voltage", "12 V"), ("input_ceiling", "2 amperes"),
        ("sensor_rail", "3300 mV"), ("sensor_load", "400 mA"),
        ("fan_rail", "5 V"), ("fan_load", "800 mA"),
    ))
    return dict(project_stem="SENSOR_FAN_SUPPLY", goal=brief, obligations=rows, services=[
        _service("inlet", "dc_entry"),
        _service("sensor_outlet", "dc_delivery", voltage_id="sensor_rail", current_id="sensor_load",
                 regulator_id="sensor_supply"),
        _service("fan_outlet", "dc_delivery", voltage_id="fan_rail", current_id="fan_load",
                 regulator_id="fan_supply"),
        _service("sensor_supply", "regulation"),
        _service("fan_supply", "regulation"),
    ]), {"_source_operands": operands}


def _decoded_draft():
    draft, state = _provider_draft()
    decoded, _ = _normalize_stage_response("intent", draft, state)
    return decoded


def test_mixed_deliveries_survive_interpretation_normalization_and_restore():
    source = canonicalize_intent(IntentSlot.model_validate(_decoded_draft()), _BRIEF)
    assert not source.evidence.contradictions
    assert not source.evidence.unknowns
    assert canonicalize_intent(source, _BRIEF) == source

    saved = ConversationState(intent=source).model_dump_json()
    restored = ConversationState.model_validate_json(saved).intent
    assert restored == source
    ir = engineering_ir(restored, {row.original_obligation_id for row in restored.obligations})
    assert not ir.unresolved
    assert {d.id for d in ir.demands if d.component_class == "screw-terminal"} == {
        "inlet", "sensor_outlet", "fan_outlet",
    }
    limits = {row.id: row for row in ir.limits}
    assert (limits["input_ceiling"].normalized_quantity, limits["input_ceiling"].relation,
            limits["input_ceiling"].normalized_values) == ("input-current", "maximum", (2,))
    assert {
        delivery.owner: (delivery.regulator_id, limits[delivery.voltage_id].normalized_values[0],
                         limits[delivery.current_id].normalized_values[0])
        for delivery in ir.services if delivery.function == "dc_delivery"
    } == {
        "sensor_outlet": ("sensor_supply", 3.3, 0.4),
        "fan_outlet": ("fan_supply", 5, 0.8),
    }
    assert [(t.id, t.behavior) for t in ir.transfers] == [("fan_supply", "step down")]

    partial = engineering_ir(restored, ir.open_ids - {"fan_load"})
    assert all(row.id != "fan_load" for row in partial.limits)
    assert "fan_outlet" in partial.unresolved
    assert next(row for row in partial.services if row.owner == "fan_outlet").current_id == "fan_load"


def test_shared_regulator_keeps_distinct_deliveries_and_same_setpoint_limits():
    data = _decoded_draft()
    fan = next(row for row in data["services"] if row["owner"] == "fan_outlet")
    fan["regulator_id"] = "sensor_supply"
    fan_rail = next(row for row in data["obligations"] if row["original_obligation_id"] == "fan_rail")
    fan_rail["value"] = 3.3
    data["obligations"] = [row for row in data["obligations"] if row["original_obligation_id"] != "fan_supply"]
    data["services"] = [row for row in data["services"] if row["owner"] != "fan_supply"]
    brief = _BRIEF.replace("A step-down converter", "The same regulator").replace("5 V", "3.3 V")
    source = canonicalize_intent(IntentSlot.model_validate(data), brief)
    ir = engineering_ir(source, {row.original_obligation_id for row in source.obligations})
    delivery = [row for row in ir.services if row.function == "dc_delivery"]
    voltages = {row.id: row.normalized_values for row in ir.limits if row.normalized_quantity == "output-voltage"}
    assert not ir.unresolved
    assert {row.regulator_id for row in delivery} == {"sensor_supply"}
    assert {row.voltage_id: voltages[row.voltage_id] for row in delivery} == {"sensor_rail": (3.3,), "fan_rail": (3.3,)}
    assert {row.current_id for row in delivery} == {"sensor_load", "fan_load"}


def test_scope_cannot_hide_an_unclaimed_brief_conflict_or_invent_a_limit():
    data = _decoded_draft()
    source = IntentSlot.model_validate(data)
    conflict = canonicalize_intent(source, _BRIEF + " The sensor output voltage is 4 V.")
    assert {item.subject for item in conflict.evidence.contradictions} == {"output-voltage"}

    next(row for row in data["obligations"] if row["original_obligation_id"] == "fan_load")["value"] = 0.9
    unsupported = canonicalize_intent(IntentSlot.model_validate(data), _BRIEF)
    assert {item.decision_id for item in unsupported.evidence.unknowns} == {"intent.output-current.fan_outlet"}
    assert any(item.subject == "output-current" for item in unsupported.evidence.contradictions)


def test_unscoped_legacy_rows_have_no_new_serialized_keys_or_conflict_exemption():
    data = _decoded_draft()
    data["services"] = [{"owner": row["owner"], "function": row["function"]} for row in data["services"]]
    existing = IntentSlot.model_validate(data)
    assert existing.model_dump()["services"] == data["services"]
    assert existing.model_dump(mode="json")["services"] == data["services"]
    assert ElectricalService(owner="inlet", function="dc_entry", voltage_id=None).model_dump() == data["services"][0]
    normalized = canonicalize_intent(existing, _BRIEF)
    assert {item.subject for item in normalized.evidence.contradictions} == {"output-voltage", "output-current"}


@pytest.mark.parametrize(("update", "message"), [
    (dict(current_id=None), "requires both voltage_id and current_id"),
    (dict(voltage_id=None, current_id=None), "requires both voltage_id and current_id"),
    (dict(function="dc_entry"), "only for dc_delivery"),
    (dict(voltage_id="missing"), "reference one quantitative obligation"),
    (dict(voltage_id="inlet"), "reference one quantitative obligation"),
    (dict(voltage_id="input_voltage"), "delivery V limit"),
    (dict(current_id="input_ceiling"), "delivery A limit"),
    (dict(current_id="fan_load"), "belongs to more than one service"),
    (dict(regulator_id="fan_outlet"), "reference one regulation service owner"),
    (dict(owner="sensor_rail"), "needs one physical owner"),
])
def test_invalid_delivery_claims_are_refused_by_the_persisted_intent_model(update, message):
    data = _decoded_draft()
    sensor = next(row for row in data["services"] if row["owner"] == "sensor_outlet")
    sensor.update(update)
    with pytest.raises(ValidationError, match=message):
        IntentSlot.model_validate(data)


def test_stated_load_supports_one_minimum_without_creating_an_unowned_duplicate():
    data = _decoded_draft()
    fan = next(row for row in data["services"] if row["owner"] == "fan_outlet")
    fan["regulator_id"] = None
    fan_load = next(row for row in data["obligations"] if row["original_obligation_id"] == "fan_load")
    fan_load["relation"] = "minimum"
    brief = _BRIEF.replace("The fan output voltage is 5 V and its output current is 800 mA.",
                           "The fan uses a 5 V output for an 800 mA load.")
    source = canonicalize_intent(IntentSlot.model_validate(data), brief)
    service = next(row for row in source.model_dump(mode="json")["services"] if row["owner"] == "fan_outlet")
    assert "regulator_id" not in service
    ir = engineering_ir(source, {row.original_obligation_id for row in source.obligations})
    assert not ir.unresolved
    assert {(q.id, q.relation, q.normalized_values) for q in ir.limits if q.normalized_quantity == "output-current"} == {
        ("sensor_load", "equal", (0.4,)), ("fan_load", "minimum", (0.8,)),
    }


@pytest.mark.parametrize("statement", [
    "Maximum input current is 1.5 amperes.",
    "Input current limit: 1500 mA.",
    "Input current must not exceed 1500 mA.",
    "Limit total input current to 1500 mA.",
])
def test_input_current_ceilings_project_as_maximum_supply_draw(statement):
    (operand,) = source_operands(statement).values()
    response, _ = _normalize_stage_response("intent", dict(
        project_stem="SUPPLY_LIMIT", goal="Limit supply draw",
        obligations=[dict(kind="source", original_obligation_id="ceiling", ref="q0")],
    ), {"_source_operands": {"q0": operand}})
    source = canonicalize_intent(IntentSlot.model_validate(response), statement)
    (limit,) = engineering_ir(source, {"ceiling"}).limits
    assert (limit.normalized_quantity, limit.relation, limit.normalized_values) == ("input-current", "maximum", (1.5,))


def test_source_operand_collision_cannot_repoint_a_scoped_limit():
    draft, state = _provider_draft()
    # Legacy operand projection can rename a colliding numeric operand. Here
    # doing so could silently bind the outlet to the wrong measurement.
    draft["obligations"].append(dict(kind="quantitative", original_obligation_id="fan_load",
                                      quantity="output current", relation="equal", value=1.8, unit="A"))
    with pytest.raises(StageSchemaError, match="Scoped service obligation ID must be unique: fan_load"):
        _normalize_stage_response("intent", draft, state)
