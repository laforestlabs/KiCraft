import pytest
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.qwiic import derive_qwiic_contracts, QwiicContractError
from kicraft.design.reviewed_environment import prepare, verify
from kicraft.design.synthesis.validation import check_qwiic_bus_contracts
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def circuit(tmp_path_factory):
    intent = IntentSlot(
        goal="A humidity sensor on a host powered bus",
        named_parts=["Qwiic", "BME280"],
        obligations=[
            dict(kind="physical", original_obligation_id=f"feature-{i}", component_class=feature)
            for i, feature in enumerate(
                ("indicator-led", "environmental-sensor", "qwiic-connector")
            )
        ],
    )
    raw, bom = _construct(intent, tmp_path_factory.mktemp("qwiic"), prepare(intent))
    verify(bom)
    return Architecture.model_validate(raw), bom


def test_address_requires_sdo_strapped_to_a_device_rail(circuit):
    from kicraft.design.synthesis.validation import check_reviewed_i2c_address_assignments

    arch, source = circuit
    bom = source.model_copy(deep=True)
    sensor = next(p.ref for p in bom.parts if p.lowering_role == "sensor")
    result = check_reviewed_i2c_address_assignments(arch, bom)
    assert result.ok and "UNREVIEWED" not in result.message
    ground, strap = next(
        (net, ep)
        for net in bom.connections
        for ep in net.endpoints
        if ep.ref == sensor and ep.pin == "5"
    )
    ground.endpoints.remove(strap)
    sda = next(net for net in bom.connections if net.net_name == arch.i2c_bus_contracts[0].sda)
    sda.endpoints.append(strap)
    assert not check_reviewed_i2c_address_assignments(arch, bom).ok


@pytest.mark.parametrize("missing", ["sda", "scl"])
def test_partitioned_host_needs_both_hierarchy_links(circuit, missing):
    from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks

    arch, bom = (obj.model_copy(deep=True) for obj in circuit)
    assert not isolate_owned_blocks(bom, arch)
    assert check_qwiic_bus_contracts(arch, bom).ok
    line = getattr(arch.i2c_bus_contracts[0], missing)
    arch.inter_sheet_nets = [net for net in arch.inter_sheet_nets if net.name != line]
    assert not check_qwiic_bus_contracts(arch, bom).ok


def test_host_inlet_requires_one_external_controller(circuit):
    arch, bom = circuit
    assert check_qwiic_bus_contracts(arch, bom).ok
    (row,) = arch.i2c_bus_contracts
    assert row.controller_requirement in row.connector_requirements
    assert row.pullup_policy == "external" and not row.bias_owners
    for change in ({"pullup_policy": "board"}, {"bus_capacitance_pf": 400}):
        invalid = arch.model_copy(deep=True)
        inlet = next(r for r in invalid.requirements if r.id == row.controller_requirement)
        inlet.parameters.update(change)
        with pytest.raises(QwiicContractError):
            derive_qwiic_contracts(invalid)


@pytest.mark.parametrize(
    "role,a,b",
    [
        ("connector", "1", "2"),
        ("sensor", "3", "4"),
        ("sensor", "2", "5"),
        ("sensor", "7", "8"),
        ("indicator", "1", "2"),
    ],
)
def test_host_power_and_target_contacts_are_not_interchangeable(circuit, role, a, b):
    arch, source = circuit
    bom = source.model_copy(deep=True)
    ref = next(p.ref for p in bom.parts if p.lowering_role == role)
    for net in bom.connections:
        for ep in net.endpoints:
            if ep.ref == ref:
                ep.pin = {a: b, b: a}.get(ep.pin, ep.pin)
    assert not check_qwiic_bus_contracts(arch, bom).ok
    with pytest.raises(ValueError, match="mismatch"):
        verify(bom)
