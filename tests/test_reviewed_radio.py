from types import SimpleNamespace

import pytest

from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.reviewed_radio import prepare, verify
from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
from kicraft.design.synthesis.validation import check_mcu_programming_access
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def source():
    return IntentSlot(
        goal="Conducted evaluation of an SPI radio and I2C sensor",
        named_parts=["STM32L0", "SX1276", "SMA"],
        obligations=[
            dict(kind="physical", component_class=feature, original_obligation_id=f"fact-{i}")
            for i, feature in enumerate(
                ("screw-terminal", "sma-connector", "microcontroller", "lora-radio-module")
            )
        ],
    )


@pytest.fixture(scope="module")
def circuit(source, tmp_path_factory):
    raw, bom = _construct(source, tmp_path_factory.mktemp("radio"), prepare(source))
    return SimpleNamespace(architecture=Architecture.model_validate(raw), bom=bom)


def test_module_role_uses_selected_hardware_evidence(source, tmp_path):
    from kicraft.design.synthesis.validation import check_requirement_physical_realization

    typed = source.model_copy(deep=True)
    module = typed.obligations[-1]
    module.component_class = "sx1276-module"
    raw, bom = _construct(typed, tmp_path, prepare(typed))
    verify(bom)
    assert check_requirement_physical_realization(Architecture.model_validate(raw), bom).ok
    module.component_class = "sx1276-ic"
    with pytest.raises(ValueError, match="incompatible"):
        prepare(typed)


def test_conducted_radio_programming_and_rf_ports(circuit):
    from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks

    # A build-time sheet transfer would invalidate the approved graph and inventory.
    assert not isolate_owned_blocks(circuit.bom.model_copy(deep=True), circuit.architecture.model_copy(deep=True))
    verify(circuit.bom)
    assert check_mcu_programming_access(circuit.bom, circuit.architecture).ok
    marks = {fact["ref"]: fact["lines"] for fact in reviewed_interface_facts(circuit)}
    refs = {p.lowering_role: p.ref for p in circuit.bom.parts}
    assert marks[refs["sma"]] == ["RF"]
    assert marks[refs["swd"]] == ["SWD"]


@pytest.mark.parametrize(
    "role,a,b",
    [
        ("radio", "2", "3"),
        ("mcu", "29", "30"),
        ("swd", "3", "4"),
        ("radio", "9", "10"),
        ("radio", "13", "1"),
    ],
)
def test_radio_does_not_accept_contact_swaps(circuit, role, a, b):
    bom = circuit.bom.model_copy(deep=True)
    ref = next(p.ref for p in bom.parts if p.lowering_role == role)
    for net in bom.connections:
        for endpoint in net.endpoints:
            if endpoint.ref == ref:
                endpoint.pin = {a: b, b: a}.get(endpoint.pin, endpoint.pin)
    with pytest.raises(ValueError, match="contact mismatch"):
        verify(bom)


def test_radio_does_not_share_regulators_or_substitute_bands(circuit, source):
    bom = circuit.bom.model_copy(deep=True)
    pins = {p.lowering_role: p.ref for p in bom.parts}
    rails = {
        ep.ref: n
        for n in bom.connections
        for ep in n.endpoints
        if (ep.ref, ep.pin) in {(pins["radio"], "13"), (pins["mcu"], "1")}
    }
    logic, rf = rails[pins["mcu"]], rails[pins["radio"]]
    assert logic.net_name != rf.net_name
    rf.net_name = logic.net_name
    with pytest.raises(ValueError, match="contact mismatch"):
        verify(bom)
    with pytest.raises(ValueError, match="unreviewed"):
        prepare(source.model_copy(update={"named_parts": ["DL-RFM95-915M"]}))


def test_unspecified_sensor_requires_the_reviewed_cable_contacts(source, tmp_path):
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    data = source.model_dump()
    data["obligations"].append(dict(kind="external_interface", original_obligation_id="field",
                                    protocol="sensor-input-unspecified"))
    intent = IntentSlot.model_validate(data)
    raw, bom = _construct(intent, tmp_path, prepare(intent))
    arch = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(arch, bom).ok
    connector = next(p for p in bom.parts if p.lowering_requirement_id == "sensor")
    next(ep for n in bom.connections for ep in n.endpoints if ep.ref == connector.ref and ep.pin == "4").pin = "3"
    assert not check_requirement_physical_realization(arch, bom).ok


def test_lora_physical_interface_needs_the_actual_rf_path(source, tmp_path):
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    data = source.model_dump()
    data["obligations"].append(dict(kind="external_interface", original_obligation_id="air", protocol="lora"))
    intent = IntentSlot.model_validate(data)
    raw, bom = _construct(intent, tmp_path, prepare(intent))
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert check_requirement_physical_realization(architecture, bom).ok
    radio = next(p for p in bom.parts if p.lowering_role == "radio")
    pin = next(ep for n in bom.connections for ep in n.endpoints if ep.ref == radio.ref and ep.pin == "13")
    pin.pin = "1"
    assert not check_requirement_physical_realization(architecture, bom).ok
    intent.obligations[-1].protocol = "lorawan"
    with pytest.raises(ValueError, match="incompatible"):
        prepare(intent)


def test_one_radio_per_explicit_role_preserves_both_claims(source, tmp_path):
    data = source.model_dump(mode="json")
    data["named_parts"] = ["SX1276 module", "SMA antenna connector", "STM32L0 MCU",
                           "screw-terminal sensor input"]
    data["obligations"][-1]["component_class"] = "radio-module"
    data["obligations"] += [dict(kind="quantity", subject=o["component_class"], minimum=1,
                                  original_obligation_id="count-" + o["original_obligation_id"])
                            for o in data["obligations"]]
    from kicraft.server.composition import resolve_composition

    intent = IntentSlot.model_validate(data)
    composition = resolve_composition(intent)
    assert composition.complete
    draft = composition.draft
    _, bom = _construct(intent, tmp_path, draft)
    verify(bom)
    from kicraft.design.synthesis.validation import check_named_part_substitutions
    assert check_named_part_substitutions(intent, bom).ok
    broken = bom.model_copy(deep=True)
    sensor = next(p.ref for p in broken.parts if p.lowering_requirement_id == "sensor")
    for net in broken.connections:
        for ep in net.endpoints:
            if ep.ref == sensor:
                ep.pin = {"3": "4", "4": "3"}.get(ep.pin, ep.pin)
    result = check_named_part_substitutions(intent, broken)
    assert not result.ok
    assert any("screw-terminal sensor input" in item for item in result.offenders)
    assert {i for block in draft.spec.blocks for i in block.obligation_ids} == {
        fact.original_obligation_id for fact in intent.obligations}
    intent.obligations[-1].minimum = 2
    with pytest.raises(ValueError):
        prepare(intent)