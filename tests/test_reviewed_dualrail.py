import pytest

from kicraft.design.lowering import inspect_lowerer
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.reviewed_dualrail import prepare, verify
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_named_part_substitutions,
    check_reviewed_power_transfer,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def reviewed_intent():
    _, _, facts, _, _ = next(
        row for row in inventory()
        if any(o.get("quantity") == "negative output rail voltage" for o in row[2]["obligations"])
    )
    source = IntentSlot(
        goal="Regulated positive and negative rails from a DC supply",
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    for index, obligation in enumerate(source.obligations):
        obligation.original_obligation_id = f"supply-fact-{index}"
    source.obligations.reverse()
    return source


@pytest.fixture(scope="module")
def constructed(reviewed_intent, tmp_path_factory):
    draft = prepare(reviewed_intent)
    raw, bom = _construct(reviewed_intent, tmp_path_factory.mktemp("dualrail"), draft)
    return draft, Architecture.model_validate(raw), bom


@pytest.fixture
def candidate_bom(constructed):
    return constructed[2].model_copy(deep=True)


def test_reviewed_dualrail_projects_isolated_signed_rails(reviewed_intent, constructed):
    draft, architecture, bom = constructed
    verify(bom)
    assert check_fs_connections_mapped(draft.spec, architecture).ok
    assert check_reviewed_power_transfer(architecture, bom).ok
    assert check_named_part_substitutions(reviewed_intent, bom).ok
    reqs = {req.id: req for req in architecture.requirements}
    converter = reqs["converter"].ports
    input_terminal = reqs["input_terminal"].ports
    output_terminal = reqs["output_terminal"].ports
    assert input_terminal["positive"] == converter["input"]
    assert input_terminal["negative"] == converter["input_return"]
    assert output_terminal == {
        "pin1": converter["positive_output"],
        "pin2": converter["output_return"],
        "pin3": converter["negative_output"],
    }
    assert input_terminal["negative"] != output_terminal["pin2"]
    for port, expected in (("input", 24), ("positive_output", 12), ("negative_output", -12)):
        assert architecture.rail_voltages[converter[port]] == expected
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in reviewed_intent.obligations
    }
    assert {row.kind for row in reqs["converter"].obligations} == {"conversion", "quantitative"}
    assert {row.kind for row in reqs["output_terminal"].obligations} == {"physical"}


@pytest.mark.parametrize(
    ("role", "pins", "diagnostic"),
    [
        ("input_terminal", ("1", "2"), "input terminal / bulk capacitor"),
        ("input_bulk", ("1", "2"), "input terminal / bulk capacitor"),
        ("input_bypass", ("1", "2"), "filtered VIN"),
        ("positive_bypass", ("1", "2"), "raw positive rail"),
        ("negative_bypass", ("1", "2"), "raw negative rail"),
        ("positive_bulk", ("1", "2"), "positive output terminal"),
        ("negative_bulk", ("1", "2"), "negative output terminal"),
        ("output_terminal", ("1", "3"), "positive output terminal"),
    ],
)
def test_witness_refuses_swapped_contacts(candidate_bom, role, pins, diagnostic):
    ref = next(p.ref for p in candidate_bom.parts
               if p.lowering_role == role or p.lowering_requirement_id == role)
    left, right = [ep for net in candidate_bom.connections for ep in net.endpoints
                   if ep.ref == ref and ep.pin in pins]
    left.pin, right.pin = right.pin, left.pin
    with pytest.raises(ValueError, match=diagnostic):
        verify(candidate_bom)


def test_witness_refuses_bonding_the_input_and_output_returns(candidate_bom):
    ref = next(p.ref for p in candidate_bom.parts if p.lowering_role == "device")
    vin_ret, isolated_com = [
        next(net for net in candidate_bom.connections
             if any(ep.ref == ref and ep.pin == pin for ep in net.endpoints))
        for pin in ("1", "7")
    ]
    vin_ret.endpoints.extend(isolated_com.endpoints)
    candidate_bom.connections.remove(isolated_com)
    with pytest.raises(ValueError, match="input return contact path"):
        verify(candidate_bom)


def test_witness_refuses_driving_ctrl(candidate_bom):
    ctrl = next(ep for ep in candidate_bom.no_connect_pins if ep.pin == "3")
    vin = next(net for net in candidate_bom.connections
               if any(ep.ref == ctrl.ref and ep.pin == "2" for ep in net.endpoints))
    candidate_bom.no_connect_pins.remove(ctrl)
    vin.endpoints.append(ctrl)
    with pytest.raises(ValueError, match="filtered VIN contact path"):
        verify(candidate_bom)


def test_open_output_filter_fails_the_real_power_transfer_gate(constructed, candidate_bom):
    negative_inductor = next(p.ref for p in candidate_bom.parts if p.lowering_role == "negative_inductor")
    filtered_output = next(
        net for net in candidate_bom.connections
        if any(ep.ref == negative_inductor and ep.pin == "2" for ep in net.endpoints)
    )
    filtered_output.endpoints = [ep for ep in filtered_output.endpoints if ep.ref != negative_inductor]
    assert not check_reviewed_power_transfer(constructed[1], candidate_bom).ok
    with pytest.raises(ValueError, match="negative output terminal contact path"):
        verify(candidate_bom)


def test_witness_refuses_wrong_exact_order(candidate_bom):
    capacitor = next(p for p in candidate_bom.parts if p.lowering_role == "input_bulk")
    capacitor.lcsc = "C970659"
    with pytest.raises(ValueError, match="C72482"):
        verify(candidate_bom)


def test_module_rating_does_not_widen_the_compiled_board_profile(constructed):
    converter = next(req for req in constructed[1].requirements if req.id == "converter")
    candidate = converter.model_copy(update={
        "parameters": {**converter.parameters, "balanced_load_per_rail_ma": 125},
    })
    artifact, diagnostic = inspect_lowerer(candidate)
    assert artifact is None
    assert "balanced_load_per_rail_ma" in diagnostic.message


def test_unreviewed_voltage_or_order_is_not_substituted(reviewed_intent):
    intent = reviewed_intent.model_copy(deep=True)
    voltage = next(row for row in intent.obligations
                   if row.kind == "quantitative" and row.quantity == "positive output rail voltage")
    voltage.value = 15
    with pytest.raises(ValueError, match="unreviewed dual-rail obligation or limit"):
        prepare(intent)
    voltage.value = 12
    intent.named_parts.append("WRA2415S-3WR2")
    with pytest.raises(ValueError, match="exact named part"):
        prepare(intent)
