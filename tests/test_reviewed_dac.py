import pytest

from kicraft.design.models import IntentSlot
from kicraft.eval.electrical_baseline import inventory
from kicraft.design.reviewed_dac import prepare, verify
from kicraft.server.reviewed_filter import _construct


@pytest.fixture
def intent():
    _, brief, facts, _, _ = next(row for row in inventory() if row[0]["slug"] == "r2r-dac")
    return IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )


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


def test_conversion_bridge_needs_an_intact_crossing(intent, tmp_path):
    from kicraft.design.models import Architecture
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
