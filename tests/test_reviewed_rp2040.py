import json

import pytest

from kicraft.design.models import Architecture, ConversationState, IntentSlot, SilkPlan
from kicraft.design.synthesis.autoplacer import usb_routing_contracts, write_autoplacer_json
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.silk_plan import required_labels, required_silk_defects
from kicraft.eval.mcu_artifact_evidence import mcu_circuit_facts
from kicraft.server.electrical_session import graph_digest
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct
from kicraft.server.reviewed_rp2040 import prepare, verify


def rp_source():
    return IntentSlot(
        goal="Make a USB-C RP2040 module with a 12 MHz crystal, QSPI flash and castellated GPIO.",
        named_parts=["RP2040"],
        obligations=[
            *[dict(kind="physical", original_obligation_id=owner, component_class=kind)
              for owner, kind in (("cpu", "microcontroller"), ("flash", "qspi-flash"),
                                  ("usb-jack", "usb-c-receptacle"), ("oscillator", "crystal"))],
            dict(kind="quantitative", original_obligation_id="clock", quantity="crystal frequency",
                 relation="equal", value=12, unit="MHz"),
            dict(kind="fabrication", original_obligation_id="edge", feature="castellated-edge"),
        ],
    )


@pytest.fixture(scope="module")
def assembled(tmp_path_factory):
    source = rp_source()
    architecture, bom = _construct(source, tmp_path_factory.mktemp("rp2040"), prepare(source))
    return Architecture.model_validate(architecture), bom


def test_rp2040_spells_out_usb_and_mating_choice():
    source = rp_source()
    question = resolve_composition(source).question
    assert "mating footprint" in question and "native USB data" in question
    with pytest.raises(ValueError, match="requested exact order"):
        prepare(source.model_copy(update={"named_parts": ["RP2040", "W25Q16JVSSIQ"]}))


@pytest.mark.parametrize("mutation", ["flash-contact", "flash-package", "regulator-bypass", "usb-polarity", "gpio-order", "assembled-pad"])
def test_rp2040_refuses_wrong_physical_topology(assembled, mutation):
    _, bom = assembled
    verify(bom)
    bom = bom.model_copy(deep=True)

    def part(role):
        return next(p for p in bom.parts if p.recipe_role == role)

    def swap(ref, pins):
        for conn in bom.connections:
            for ep in conn.endpoints:
                if ep.ref == ref and ep.pin in pins:
                    ep.pin = pins[ep.pin]

    if mutation == "flash-contact":
        swap(part("flash").ref, {"5": "2", "2": "5"})
    elif mutation == "flash-package":
        part("flash").footprint = "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm"
    elif mutation == "regulator-bypass":
        cap = part("dvdd_decoupling")
        bom.parts.remove(cap)
        for conn in bom.connections:
            conn.endpoints = [ep for ep in conn.endpoints if ep.ref != cap.ref]
    elif mutation == "usb-polarity":
        swap(part("esd").ref, {"4": "6", "6": "4"})
    elif mutation == "gpio-order":
        refs = next(row.refs for row in bom.edge_interfaces if row.side == "left")
        refs[2], refs[3] = refs[3], refs[2]
    else:
        part("cast_left").assembly = True
    with pytest.raises(ValueError, match="RP2040|Winbond|W25Q32|castellated"):
        verify(bom)


def test_mating_order_is_bound_even_if_pin_to_net_graph_is_unchanged(assembled):
    from kicraft.server.electrical_session import _layout_digest, graph_digest

    _, original = assembled
    changed = original.model_copy(deep=True)
    bank = changed.edge_interfaces[0]
    bank.refs[0], bank.refs[1] = bank.refs[1], bank.refs[0]
    assert graph_digest(changed.model_dump()) == graph_digest(original.model_dump())
    assert _layout_digest(changed) != _layout_digest(original)


def test_rp2040_synthesis_preserves_approved_sheets_and_verified_controls(assembled, tmp_path):
    architecture, bom = assembled
    assert isolate_owned_blocks(bom.model_copy(deep=True), architecture.model_copy(deep=True)) == []
    state = ConversationState(architecture=architecture, bom=bom)
    state.silk_plan = SilkPlan(labels=required_labels(state, tmp_path))
    assert {"BOOTSEL", "RESET"} <= {label.text for label in state.silk_plan.labels}
    assert required_silk_defects(state, project_root=tmp_path) == []


def test_rp2040_artifact_witness_requires_flash_clock_and_reversible_usb(assembled):
    _, bom = assembled
    parts = [p.model_dump() for p in bom.parts]
    by_role = {p.recipe_role: p.ref for p in bom.parts}
    nets = {(ep.ref, ep.pin): net.net_name for net in bom.connections for ep in net.endpoints}
    required = {"qspi_flash", "crystal_12mhz", "usb_c", "rp2040_native_usb_complete_core"}
    assert required <= mcu_circuit_facts(parts, {}, nets)["net_paths"].keys()
    for role, contact, witness in (
        ("flash", "7", "qspi_flash"),
        ("crystal", "3", "crystal_12mhz"),
        ("connector", "B7", "usb_c"),
    ):
        broken = dict(nets)
        del broken[by_role[role], contact]
        facts = mcu_circuit_facts(parts, {}, broken)["net_paths"]
        assert witness not in facts
        assert "rp2040_native_usb_complete_core" not in facts


def test_rp2040_native_config_preserves_physical_bank_and_signal_constraints(assembled, tmp_path):
    architecture, bom = assembled
    contracts = usb_routing_contracts(architecture, bom)
    path = write_autoplacer_json(tmp_path, "module", architecture, bom, usb_contracts=contracts)
    config = json.loads(path.read_text())
    pairs = config["usb_routing_contracts"][0]["segments"]
    assert len(pairs) == 3
    assert pairs[-1]["positive_to"][0]["pin"] == "47"
    assert pairs[-1]["negative_to"][0]["pin"] == "46"
    edges = config["edge_interfaces"]
    assert {(row["side"], row["pitch_mm"], len(row["refs"])) for row in edges} == {
        ("left", 2.54, 17), ("right", 2.54, 17),
    }
    assert all(row["exact_edge_datum"] for row in edges)
    assert not {ep["ref"] for pair in pairs for key in (
        "positive_from", "negative_from", "positive_to", "negative_to",
    ) for ep in pair[key]} & {ref for row in edges for ref in row["refs"]}
    ref_for = {p.recipe_role: p.ref for p in bom.parts}
    local = config["local_bypasses"]
    assert {
        tuple(rule["pin_pairs"][0]) for rule in local
        if (rule["owner_ref"], rule["bypass_ref"]) == (ref_for["mcu"], ref_for["flash"])
    } == {("56", "1"), ("55", "2"), ("54", "3"), ("53", "5"), ("52", "6"), ("51", "7")}
    for rule in local:
        if rule["bypass_ref"] == ref_for["vreg_input_bypass"]:
            assert rule["ground_return"]["owner_pin"] == "57"
            break
    else:
        pytest.fail("VREG input bypass lost its local return")

    payload = bom.model_dump()
    original = graph_digest(payload)
    payload["edge_interfaces"][0]["pitch_mm"] = 2.0
    assert graph_digest(payload) != original
