import pytest

from kicraft.design.models import Architecture, IntentSlot, QuantitativeObligation
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_requirement_physical_realization,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct
from kicraft.design.reviewed_servo import prepare, verify


@pytest.fixture(scope="module")
def reviewed_intent():
    _, _, facts, _, _ = next(
        row
        for row in inventory()
        if any(o.get("component_class") == "pwm-driver" for o in row[2]["obligations"])
    )
    source = IntentSlot(
        goal="Reviewed external power and host interfaces for a PWM bank",
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    for index, obligation in enumerate(source.obligations):
        obligation.original_obligation_id = f"reviewed-fact-{index}"
    source.obligations.reverse()
    return source


@pytest.fixture
def counted_bank(reviewed_intent):
    intent = reviewed_intent.model_copy(deep=True)
    intent.named_parts = ["PCA9685"]
    intent.obligations = [
        row for row in intent.obligations
        if row.kind != "physical" or row.component_class != "pwm-driver"
    ]
    return IntentSlot.model_validate({
        **intent.model_dump(),
        "obligations": [
            *intent.obligations,
            QuantitativeObligation(
                kind="quantitative", original_obligation_id="channels", quantity="driver channels",
                relation="equal", value=16, unit="channels",
            ),
            dict(kind="quantity", original_obligation_id="power-entry", subject="screw-terminal", minimum=1),
            dict(kind="external_interface", original_obligation_id="outputs", protocol="servo-pwm"),
        ],
    })


@pytest.mark.parametrize("behavior", [
    "Generate servo PWM", "Generate 16-channel PWM control signals for servos",
    "PCA9685 generates servo-control PWM", "Generate servo-control PWM across 16 channels using the PCA9685",
    "PCA9685 generates servo-control PWM outputs",
])
def test_pwm_conversion_requires_the_reviewed_control_bus(counted_bank, tmp_path, behavior):
    from kicraft.design.models import ConversionObligation

    conversion = ConversionObligation(kind="conversion", original_obligation_id="command",
                                      input_kind="I²C commands", output_kind="servo PWM signals",
                                      behavior=behavior)
    counted_bank.obligations.append(conversion)
    draft = prepare(counted_bank)
    raw, bom = _construct(counted_bank, tmp_path, draft)
    verify(bom)
    assert check_requirement_physical_realization(Architecture.model_validate(raw), bom).ok
    assert "command" in next(row for row in draft.architecture.requirements if row.id == "pca").obligation_ids
    conversion.input_kind = "SPI"
    with pytest.raises(ValueError, match="command"):
        prepare(counted_bank)


def test_header_role_is_preserved_by_an_independent_pwm_requirement(counted_bank, tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    for row in counted_bank.obligations:
        if getattr(row, "component_class", "") == "pin-header":
            row.component_class = "servo-header"
        if getattr(row, "subject", "") == "pin-header":
            row.subject = "servo-header"
    source = canonicalize_intent(counted_bank, counted_bank.goal)
    raw, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    assert check_requirement_physical_realization(Architecture.model_validate(raw), bom).ok
    counted_bank.obligations = [r for r in counted_bank.obligations if r.kind != "external_interface"]
    assert any(getattr(row, "component_class", "") == "servo-header"
               for row in canonicalize_intent(counted_bank, counted_bank.goal).obligations)


def test_named_controller_establishes_pwm_without_guessing_from_header_count(counted_bank):
    from kicraft.design.requirements import canonicalize_intent

    source = canonicalize_intent(counted_bank, "Driver with PCA9685, separate servo and logic supplies")
    assert any(p.physical_class == "pwm-driver" and p.source and p.source.text == "PCA9685"
               for p in source.evidence.parts)


@pytest.mark.parametrize("protocol", ["servo-pwm", "servo-control", "hobby-servo-pwm", "servo-control-and-power", "servo-control-pwm"])
def test_named_driver_and_channel_count_build_the_powered_pwm_bank(counted_bank, tmp_path, protocol):
    next(row for row in counted_bank.obligations if row.kind == "external_interface").protocol = protocol
    counted_bank = _with_driver_count(counted_bank, 1)
    selection = resolve_composition(counted_bank)
    assert selection.complete and "Which servo supply" in selection.question
    raw, bom = _construct(counted_bank, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    physical = check_requirement_physical_realization(architecture, bom)
    assert physical.ok, physical.offenders
    driver = next(req for req in architecture.requirements if req.id == "pca")
    assert {row.original_obligation_id for row in driver.obligations} == {"driver", "channels", "outputs"}
    assert {"driver-count", "power-entry"} <= {row.original_obligation_id for row in architecture.obligations}
    blocks = {block.name: block for block in selection.draft.spec.blocks}
    assert "driver-count" in blocks["PWM"].obligation_ids
    assert "power-entry" in blocks["SERVO POWER"].obligation_ids

    # An exact header and correctly named nets do not prove an output if the
    # last channel's signal lands on its power contact.
    header = next(part for part in bom.parts if part.lowering_requirement_id == "servo15")
    for net in bom.connections:
        for contact in net.endpoints:
            if contact.ref == header.ref:
                contact.pin = {"2": "3", "3": "2"}.get(contact.pin, contact.pin)
    physical = check_requirement_physical_realization(architecture, bom)
    assert any(f"external protocol {protocol!r}" in row for row in physical.offenders)


def _with_driver_count(source, minimum, *, physical=True):
    driver = "pwm-controller-ic"
    return IntentSlot.model_validate({
        **source.model_dump(),
        "obligations": [
            *source.obligations,
            *([dict(kind="physical", original_obligation_id="driver", component_class=driver)] if physical else []),
            dict(kind="quantity", original_obligation_id="driver-count", subject=driver, minimum=minimum),
        ],
    })


@pytest.mark.parametrize(("minimum", "physical"), [(2, True), (1, False)])
def test_does_not_infer_extra_or_unbound_drivers(counted_bank, minimum, physical):
    with pytest.raises(ValueError, match="driver-count:"):
        prepare(_with_driver_count(counted_bank, minimum, physical=physical))


@pytest.mark.parametrize(
    ("attribute", "value"), [("value", 15), ("unit", "pins"), ("relation", "maximum")],
)
def test_incompatible_channel_claim_is_not_consumed(counted_bank, attribute, value):
    setattr(next(row for row in counted_bank.obligations if row.original_obligation_id == "channels"),
            attribute, value)
    with pytest.raises(ValueError, match="channels: unreviewed"):
        prepare(counted_bank)


@pytest.mark.parametrize(("identity", "field", "value"), [
    ("power-entry", "minimum", 2),
    ("outputs", "protocol", "dshot"),
])
def test_rejects_non_equivalent_power_entry_and_output_protocol(counted_bank, identity, field, value):
    setattr(next(row for row in counted_bank.obligations if row.original_obligation_id == identity), field, value)
    with pytest.raises(ValueError, match=identity):
        prepare(counted_bank)


def test_does_not_infer_driver_from_connector_and_channel_counts(counted_bank):
    counted_bank.named_parts.clear()
    # A generic servo control port does not imply a PWM chip or rule out
    # a serial smart-servo controller.
    next(row for row in counted_bank.obligations if row.kind == "external_interface").protocol = "servo-control"
    with pytest.raises(ValueError, match="missing servo obligations.*pwm-driver"):
        prepare(counted_bank)


@pytest.fixture(scope="module")
def constructed(reviewed_intent, tmp_path_factory):
    draft = prepare(reviewed_intent)
    raw, bom = _construct(reviewed_intent, tmp_path_factory.mktemp("servo"), draft)
    return draft, Architecture.model_validate(raw), bom


@pytest.fixture
def candidate_bom(constructed):
    return constructed[2].model_copy(deep=True)


def test_named_servo_header_needs_real_pwm_and_power(reviewed_intent, candidate_bom):
    from kicraft.design.synthesis.validation import check_named_part_substitutions

    assert check_named_part_substitutions(reviewed_intent, candidate_bom).ok
    candidate_bom.connections.clear()
    assert not check_named_part_substitutions(reviewed_intent, candidate_bom).ok


def test_reviewed_servo_bank_has_separate_rail_sources_and_typed_owners(
    reviewed_intent, constructed
):
    draft, architecture, bom = constructed
    verify(bom)
    assert check_fs_connections_mapped(draft.spec, architecture).ok
    by_owner = {req.id: req for req in architecture.requirements}
    logic_net = by_owner["pca"].ports["vdd"]
    assert logic_net == by_owner["host"].ports["pin2"]
    assert architecture.rail_voltages[logic_net] == 3.3
    servo_net = by_owner["servo_power"].ports["positive"]
    assert architecture.rail_voltages[servo_net] == 5.0
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in reviewed_intent.obligations
    }
    # The compiler retains quantity at board level once 16 distinct owners
    # prove it, rather than charging 16 copies on each 1x03 requirement.
    local_ids = {
        row.original_obligation_id for row in reviewed_intent.obligations if row.kind != "quantity"
    }
    assert {
        row.original_obligation_id for req in by_owner.values() for row in req.obligations
    } == local_ids
    header_ids = {
        row.original_obligation_id
        for row in reviewed_intent.obligations
        if row.kind == "quantitative"
        or (row.kind == "physical" and row.component_class == "pin-header")
    }
    assert (
        sum(
            {row.original_obligation_id for row in req.obligations} == header_ids
            for req in by_owner.values()
        )
        == 16
    )


@pytest.mark.parametrize(
    ("part", "pins", "diagnostic"),
    [
        ("host", ("2", "3"), "host 3.3 V logic power"),
        ("host", ("3", "4"), "host I2C SDA"),
        ("servo15", ("2", "3"), "5 V servo power"),
        ("servo_power", ("1", "2"), "5 V servo power"),
    ],
)
def test_witness_detects_swapped_contacts(candidate_bom, part, pins, diagnostic):
    ref = next(p.ref for p in candidate_bom.parts if p.lowering_requirement_id == part)
    left, right = [
        endpoint
        for net in candidate_bom.connections
        for endpoint in net.endpoints
        if endpoint.ref == ref and endpoint.pin in pins
    ]
    left.pin, right.pin = right.pin, left.pin
    with pytest.raises(ValueError, match=diagnostic):
        verify(candidate_bom)


def test_witness_detects_swapped_pwm_channels(candidate_bom):
    refs = {p.ref for p in candidate_bom.parts if p.lowering_requirement_id in {"servo5", "servo6"}}
    left, right = [
        net for net in candidate_bom.connections
        if any(ep.ref in refs and ep.pin == "3" for ep in net.endpoints)
    ]
    left.net_name, right.net_name = right.net_name, left.net_name
    with pytest.raises(ValueError, match="PWM 5"):
        verify(candidate_bom)


def test_unreviewed_channel_count_or_mating_part_is_not_substituted(reviewed_intent):
    intent = reviewed_intent.model_copy(deep=True)
    width = next(row for row in intent.obligations if row.kind == "quantitative")
    width.value = 4
    with pytest.raises(ValueError, match="obligation or count"):
        prepare(intent)
    width.value = 3
    count = next(row for row in intent.obligations if row.kind == "quantity")
    count.minimum = 17
    with pytest.raises(ValueError, match="obligation or count"):
        prepare(intent)
    count.minimum = 16
    intent.named_parts.append("PM254V-11-03-H85")
    with pytest.raises(ValueError, match="exact named part"):
        prepare(intent)
