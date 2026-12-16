import pytest

from kicraft.design.lowering import lower_requirement
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.reviewed_distribution import prepare, verify
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_requirement_physical_realization,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def reviewed_intent():
    _, _, facts, _, _ = next(
        row for row in inventory()
        if any(o.get("subject") == "independent current-limiting channels" for o in row[2]["obligations"])
    )
    source = IntentSlot(
        goal="Two power-only receptacles on a single dedicated supply",
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    for index, obligation in enumerate(source.obligations):
        obligation.original_obligation_id = f"input-fact-{index}"
    source.obligations.reverse()
    return source


@pytest.fixture(scope="module")
def constructed(reviewed_intent, tmp_path_factory):
    draft = prepare(reviewed_intent)
    raw, bom = _construct(reviewed_intent, tmp_path_factory.mktemp("distribution"), draft)
    return draft, Architecture.model_validate(raw), bom


@pytest.fixture
def candidate_bom(constructed):
    return constructed[2].model_copy(deep=True)


def _branch_ref(bom, role, index=0):
    return next(p.ref for p in bom.parts if p.lowering_role == role and p.lowering_index == index)


def _net_at(bom, ref, pin):
    return next(net for net in bom.connections if any(ep.ref == ref and ep.pin == pin for ep in net.endpoints))


def test_real_construction_preserves_port_ownership_and_source_budget(reviewed_intent, constructed):
    draft, architecture, bom = constructed
    verify(bom)
    assert check_fs_connections_mapped(draft.spec, architecture).ok
    assert check_requirement_physical_realization(architecture, bom).ok
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in reviewed_intent.obligations
    }
    sink = next(req for req in architecture.requirements if req.role == "power_input")
    distribution = next(req for req in architecture.requirements if req.role == "driver")
    assert sink.ports["vbus"] == distribution.ports["input"]
    assert architecture.rail_voltages[distribution.ports["input"]] == 5
    assert {row.component_class for row in sink.obligations} == {"usb-c-receptacle"}
    assert {row.subject for row in distribution.obligations if row.kind == "quantity"} == {
        "usb-a-connector", "status-led", "independent current-limiting channels",
    }
    assert _net_at(bom, _branch_ref(bom, "switch", 0), "6") is not _net_at(
        bom, _branch_ref(bom, "switch", 1), "6",
    )
    artifact = lower_requirement(distribution)
    limits = {row.output: row.inputs for row in artifact.calculations}
    load = limits["steady_state_branch_load"]
    budget = limits["power_budget_margin_w"]
    assert load["load_a"] + load["vin_max_v"] / load["rled_min_ohm"] < load["ios_min_ma"] / 1000
    assert load["ios_min_ma"] == pytest.approx(708.55, abs=0.01)
    assert budget["ios_max_a"] == pytest.approx(0.87538, abs=0.00001)
    assert budget["ports"] * budget["ios_max_a"] + budget["housekeeping_a"] < budget["source_a"] == 3


def test_two_branches_cannot_share_a_limiter(candidate_bom):
    first = _net_at(candidate_bom, _branch_ref(candidate_bom, "switch", 0), "6")
    second = _net_at(candidate_bom, _branch_ref(candidate_bom, "switch", 1), "6")
    first.endpoints.extend(second.endpoints)
    candidate_bom.connections.remove(second)
    with pytest.raises(ValueError, match="USB_A1_VBUS contact path"):
        verify(candidate_bom)


@pytest.mark.parametrize(("role", "pins", "error"), [
    ("switch", ("1", "6"), "USB_A1_VBUS contact path"),
    ("status_led", ("1", "2"), "status LED anode"),
    ("input_bypass", ("1", "2"), "common input power"),
])
def test_wrong_physical_contacts_are_refused(candidate_bom, role, pins, error):
    ref = _branch_ref(candidate_bom, role)
    left, right = [ep for net in candidate_bom.connections for ep in net.endpoints
                   if ep.ref == ref and ep.pin in pins]
    left.pin, right.pin = right.pin, left.pin
    with pytest.raises(ValueError, match=error):
        verify(candidate_bom)


def test_grounded_shell_cannot_be_omitted(candidate_bom):
    ref = _branch_ref(candidate_bom, "output_connector")
    ground = _net_at(candidate_bom, ref, "6")
    ground.endpoints[:] = [ep for ep in ground.endpoints if (ep.ref, ep.pin) != (ref, "6")]
    with pytest.raises(ValueError, match="ground and shells"):
        verify(candidate_bom)


def test_input_cc_terminations_cannot_be_combined(candidate_bom):
    ref = next(p.ref for p in candidate_bom.parts if p.recipe_role == "connector")
    left, right = (_net_at(candidate_bom, ref, cc) for cc in ("A5", "B5"))
    left.endpoints.extend(right.endpoints)
    candidate_bom.connections.remove(right)
    with pytest.raises(ValueError, match="independent Rd termination"):
        verify(candidate_bom)


def test_data_no_connect_cannot_be_omitted(candidate_bom):
    ref = _branch_ref(candidate_bom, "output_connector")
    data_nc = next(p for p in candidate_bom.no_connect_pins if (p.ref, p.pin) == (ref, "2"))
    candidate_bom.no_connect_pins.remove(data_nc)
    with pytest.raises(ValueError, match="explicit no-connects"):
        verify(candidate_bom)


def test_wrong_exact_limit_resistor_is_refused(candidate_bom):
    ref = _branch_ref(candidate_bom, "current_set")
    part = next(p for p in candidate_bom.parts if p.ref == ref)
    part.mpn, part.lcsc = "RC0603FR-0736KL", "C114619"
    with pytest.raises(ValueError, match="RC0603FR-0733KL"):
        verify(candidate_bom)


def test_real_constructor_refuses_unqualified_source(reviewed_intent, tmp_path):
    draft = prepare(reviewed_intent)
    req = next(req for req in draft.architecture.requirements if req.role == "driver")
    req.parameters["source_current_a"] = 1.5
    with pytest.raises(ValueError, match="source_current_a"):
        _construct(reviewed_intent, tmp_path, draft)


def _host_power_intent(reviewed_intent, protocol):
    source = reviewed_intent.model_dump()
    aliases = {"usb-c-receptacle": "usb-c-connector", "status-led": "led"}
    facts = []
    for row in source["obligations"]:
        if row.get("subject") == "independent current-limiting channels":
            continue
        for key in ("component_class", "subject"):
            if row.get(key) in aliases:
                row[key] = aliases[row[key]]
        facts.append(row)
    facts.extend([
        dict(kind="quantity", original_obligation_id="input-count", subject="usb-c-connector", minimum=1),
        dict(kind="external_interface", original_obligation_id="output", protocol=protocol),
    ])
    return IntentSlot.model_validate({**source, "obligations": facts})


@pytest.mark.parametrize(("protocol", "input_kind", "output_kind", "behavior"), [
    ("usb-a-power-output", "USB-C power", "USB-A power",
     "Split to two ports with independent per-port current limiting"),
    ("usb-a-power", "USB-C power", "USB-A power", "Split power with independent per-port current limiting"),
    ("usb-a-host-power", "USB-C input power", "USB-A port power",
     "Distribute input power to two outputs with independent per-port current limiting"),
    ("usb-a-host-power", "USB-C power", "USB-A host power",
     "Distribute input power to two independently current-limited outputs."),
    ("usb-a-power-output", "USB-C DC power", "USB-A DC power",
     "Split to two independently current-limited outputs"),
    ("usb-a-host-power", "USB-C power", "USB-A host power",
     "Distribute input power to two output ports with independent per-port current limiting"),
    ("usb-a-host-power-output", "USB-C power input", "dual USB-A host-power outputs",
     "Distribute input power to two outputs, each with current limiting."),
    ("usb-a-host-power-output", "USB-C input", "Two USB-A power outputs",
     "Split power between the two outputs with independent per-port current limiting."),
    ("usb-a-host-power", "USB-C input", "Two USB-A power outputs",
     "Split power between the two outputs with independent per-port current limiting."),
    ("usb-a-power-output", "USB-C power", "two USB-A host-power outputs",
     "Distribute input power to both outputs with current limiting on each port"),
    ("usb-a-power", "USB Type-C input power", "a pair of USB Type-A power-only ports",
     "Route USB Type-C power to each USB-A port; limit current for every output port."),
    ("usb-a-power-output", "USB-C power source", "2 power-only USB-A ports",
     "Distribute power to both USB-A power outputs with separate current limits per output."),
])
def test_power_only_interface_has_two_independent_constructed_ports(
    reviewed_intent, protocol, input_kind, output_kind, behavior, tmp_path,
):
    source = _host_power_intent(reviewed_intent, protocol)
    source = IntentSlot.model_validate({
        **source.model_dump(),
        "obligations": [*(o.model_dump() for o in source.obligations),
                        dict(kind="conversion", original_obligation_id="distribution",
                             input_kind=input_kind, output_kind=output_kind, behavior=behavior)],
    })
    selection = resolve_composition(source)
    assert selection.complete and selection.profile
    raw, bom = _construct(source, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert check_requirement_physical_realization(architecture, bom).ok
    driver = next(req for req in architecture.requirements if req.role == "driver")
    sink = next(req for req in architecture.requirements if req.role == "power_input")
    assert next(row.protocol for row in driver.obligations if row.kind == "external_interface") == protocol
    assert next(row for row in driver.obligations if row.kind == "conversion") == source.obligations[-1]
    assert {row.component_class for row in sink.obligations if row.kind == "physical"} == {"usb-c-connector"}
    assert len([part for part in bom.parts if part.recipe_role == "connector"]) == 1
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in source.obligations
    }
    # With a power contact removed, the canonical external-port witness must fail.
    ref = _branch_ref(bom, "output_connector", 1)
    net = _net_at(bom, ref, "1")
    net.endpoints = [ep for ep in net.endpoints if ep.ref != ref]
    assert any(f"E_EXTERNAL_INTERFACE {driver.id!r}" in row
               for row in check_requirement_physical_realization(architecture, bom).offenders)


@pytest.mark.parametrize("protocol", ["usb-a-host-data", "usb-a-bc1.2-charging"])
def test_data_or_negotiated_charging_cannot_use_power_only_branches(reviewed_intent, protocol):
    with pytest.raises(ValueError, match="output: unreviewed"):
        prepare(_host_power_intent(reviewed_intent, protocol))


@pytest.mark.parametrize(("input_kind", "output_kind", "behavior"), [
    ("USB-C data input", "two USB-A power outputs",
     "Distribute input power to both outputs with current limiting on each port"),
    ("USB-C power", "two USB-A host data and power outputs",
     "Distribute input power to both outputs with current limiting on each port"),
    ("USB-C power", "three USB-A power outputs",
     "Distribute input power to both outputs with current limiting on each port"),
    ("USB-C power", "two USB-A power outputs",
     "Distribute input power to both outputs with a shared current limiter"),
    ("USB-C power", "two USB-A power outputs",
     "Distribute input power to both outputs with current limiting on the input port"),
    ("USB-C power", "two USB-A power outputs",
     "Distribute input power to both outputs with current limiting on each port and connect data"),
])
def test_conversion_refuses_unsupported_source_output_or_limiting(reviewed_intent, input_kind, output_kind, behavior):
    intent = _host_power_intent(reviewed_intent, "usb-a-power-output")
    intent = IntentSlot.model_validate({
        **intent.model_dump(),
        "obligations": [*(o.model_dump() for o in intent.obligations),
                        dict(kind="conversion", original_obligation_id="distribution",
                             input_kind=input_kind, output_kind=output_kind, behavior=behavior)],
    })
    with pytest.raises(ValueError, match="distribution: unreviewed"):
        prepare(intent)


def test_second_input_does_not_compile(reviewed_intent):
    intent = _host_power_intent(reviewed_intent, "usb-a-power")
    next(row for row in intent.obligations if row.original_obligation_id == "input-count").minimum = 2
    with pytest.raises(ValueError, match="input-count: unreviewed"):
        prepare(intent)


def test_third_output_does_not_compile(reviewed_intent):
    intent = reviewed_intent.model_copy(deep=True)
    row = next(o for o in intent.obligations if o.kind == "quantity" and o.subject == "usb-a-connector")
    row.minimum = 3
    with pytest.raises(ValueError, match=row.original_obligation_id):
        prepare(intent)
