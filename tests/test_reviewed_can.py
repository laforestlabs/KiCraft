import pytest

from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.synthesis.validation import check_requirement_physical_realization
from kicraft.server.reviewed_can import prepare, verify
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def source():
    return IntentSlot(
        goal="A bench controller with selectable CAN termination",
        named_parts=["SN65HVD230", "STM32", "DB9"],
        obligations=[
            *[
                dict(original_obligation_id=f"part-{i}", kind="physical", component_class=c)
                for i, c in enumerate(("can-transceiver", "microcontroller", "db9-connector"))
            ],
            dict(
                original_obligation_id="control",
                kind="adjustability",
                parameter="CAN termination",
                mechanism="switch",
            ),
        ],
    )


@pytest.fixture(scope="module")
def graph(source, tmp_path_factory):
    _, bom = _construct(source, tmp_path_factory.mktemp("bus"), prepare(source))
    verify(bom)
    return bom


@pytest.mark.parametrize(
    "mpn,a,b",
    [
        ("SN65HVD230DR", "6", "7"),
        ("STM32F103C8T6", "45", "46"),
        ("DS1034-09FUNSI44", "2", "3"),
        ("68000-406HLF", "5", "6"),
    ],
)
def test_refuses_crossed_contacts(graph, mpn, a, b):
    bom = graph.model_copy(deep=True)
    ref = next(p.ref for p in bom.parts if (p.mpn or "").upper() == mpn)
    for n in bom.connections:
        for ep in n.endpoints:
            if ep.ref == ref:
                ep.pin = {a: b, b: a}.get(ep.pin, ep.pin)
    with pytest.raises(ValueError, match="CAN contact"):
        verify(bom)


def test_rejects_permanently_terminated_bus(graph):
    bom = graph.model_copy(deep=True)
    link = next(p for p in bom.parts if p.recipe_role == "termination_jumper")
    a, b = [n for n in bom.connections if any(ep.ref == link.ref for ep in n.endpoints)]
    b.net_name = a.net_name
    with pytest.raises(ValueError, match="shorted"):
        verify(bom)


@pytest.mark.parametrize(("protocol", "mechanism"), [
    ("can", "user-switchable control"), ("classical-can", "switch"),
    ("can", "switchable; mechanism unspecified"),
    ("can", "user-switchable; control method unspecified"),
    ("can", "user-selectable on/off control"),
    ("can", "user-selectable enable/disable"),
])
def test_can_port_and_termination_count_own_their_actual_circuits(source, tmp_path, protocol, mechanism):
    facts = source.model_dump()["obligations"]
    if protocol == "can":
        facts[-1].update(parameter="bus-termination-enabled-state", mechanism=mechanism)
    else:
        facts[-1]["parameter"] = "bus-termination-enabled"
    variant = IntentSlot.model_validate({
        **source.model_dump(),
        "obligations": [
            *facts,
            dict(kind="external_interface", original_obligation_id="external-bus", protocol=protocol),
            dict(kind="conversion", original_obligation_id="transmission", input_kind="MCU logic",
                 output_kind="CAN differential signals", behavior="Transceiver-mediated CAN signaling"),
            dict(kind="quantity", original_obligation_id="port-count", subject="db9-connector", minimum=1),
            dict(kind="physical", original_obligation_id="resistor", component_class="termination-resistor"),
            dict(kind="quantity", original_obligation_id="resistor-count", subject="termination-resistor", minimum=1),
        ],
    })
    draft = prepare(variant)
    raw, bom = _construct(variant, tmp_path, draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert set(row.original_obligation_id for row in architecture.obligations) == {
        row.original_obligation_id for row in variant.obligations
    }
    owned = {row.original_obligation_id: req.id for req in architecture.requirements for row in req.obligations}
    assert owned["external-bus"] == "socket"
    assert owned["control"] == owned["resistor"] == "phy"
    assert owned["transmission"] == "phy"
    assert check_requirement_physical_realization(architecture, bom).ok

    # The correctly pinned socket alone is not enough: break the controller's
    # TX contact while leaving the PHY and DE-9 untouched.
    mcu = next(part for part in bom.parts if part.mpn == "STM32F103C8T6")
    contact = next(p for net in bom.connections for p in net.endpoints if p.ref == mcu.ref and p.pin == "46")
    contact.pin = "45"
    result = check_requirement_physical_realization(architecture, bom)
    assert any(f"external protocol {protocol!r}" in row for row in result.offenders)


@pytest.mark.parametrize("fact", [
    dict(kind="external_interface", protocol="can-fd"),
    dict(kind="quantity", subject="db9-connector", minimum=2),
    dict(kind="physical", component_class="switch"),
])
def test_can_rejects_unsupported_protocol_counts_and_fitted_controls(source, fact):
    facts = [*source.obligations, dict(original_obligation_id="requested", **fact)]
    variant = IntentSlot.model_validate({**source.model_dump(), "obligations": facts})
    with pytest.raises(ValueError, match="requested:"):
        prepare(variant)


@pytest.mark.parametrize("mechanism", ["user-selectable on/off DIP switch", "automatic on/off control"])
def test_can_cannot_use_a_solder_link_for_a_specified_or_automatic_control(source, mechanism):
    facts = source.model_dump()["obligations"]
    facts[-1].update(parameter="CAN bus termination", mechanism=mechanism)
    with pytest.raises(ValueError, match="control: unreviewed"):
        prepare(IntentSlot.model_validate({**source.model_dump(), "obligations": facts}))


def test_no_substitute_or_implicit_power(source):
    for override in [{"named_parts": ["SN65HVD231"]}, {"assumptions": ["5 V only"]}]:
        with pytest.raises(ValueError, match="unreviewed"):
            prepare(source.model_copy(update=override))
