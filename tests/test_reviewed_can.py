import pytest

from kicraft.design.models import IntentSlot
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


def test_no_substitute_or_implicit_power(source):
    for override in [{"named_parts": ["SN65HVD231"]}, {"assumptions": ["5 V only"]}]:
        with pytest.raises(ValueError, match="unreviewed"):
            prepare(source.model_copy(update=override))
