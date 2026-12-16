import pytest

from kicraft.design.lowering import inspect_lowerer
from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.reviewed_dualrail import prepare, verify
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_named_part_substitutions,
    check_requirement_physical_realization,
    check_reviewed_power_transfer,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.composition import resolve_composition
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


@pytest.mark.parametrize(("input_kind", "output_kind", "behavior", "physical_converter"), [
    ("24 V DC input", "dual +12 V and -12 V DC rails", "DC-DC conversion", False),
    ("24 V DC input", "dual DC rails", "DC-DC conversion to +12 V and -12 V", False),
    ("24 V DC", "dual DC voltage rails", "DC-DC conversion to +12 V and -12 V", False),
    ("24 V input", "dual positive/negative DC rails", "DC-DC conversion to +12 V and -12 V rails", True),
    ("24 V input", "dual-rail DC voltage",
     "Convert the input to +12 V and -12 V output rails using a DC-DC converter.", False),
    ("24 V input", "+12 V and −12 V dual-rail supply",
     "Convert the input to positive and negative 12 V rails using a DC-DC converter.", True),
    ("24 V input", "±12 V DC output rails", "Generate ±12 V from 24 VDC using DC to DC conversion.", False),
    ("24 V input", "+12 and −12 V DC output rails", "Convert the input to both output rails.", False),
    ("24 V input", "negative and positive 12 V output rails", "Generate ±12 V from 24 VDC.", False),
    ("24 V DC supply", "-12 volts & +12 volts DC rails",
     "Provide both output rails from the 24 V input using an isolated DC/DC converter.", False),
    ("24 V DC", "dual +12 V/-12 V DC rails", "Convert the input to positive and negative supply rails", False),
    ("24 V input", "dual rails at +12 V and −12 V", "DC-DC conversion", False),
    ("24 V input", "+12 V and −12 V dual rails", "Convert the input to positive and negative 12 V supply rails.", True),
])
def test_bipolar_interface_is_proven_by_its_three_contact_terminal(
    reviewed_intent, input_kind, output_kind, behavior, physical_converter, tmp_path,
):
    source = reviewed_intent.model_dump()
    if not physical_converter:
        source["named_parts"] = []
    source["assumptions"] = ["Input connection: one 2-position screw terminal (defaulted)"]
    for row in source["obligations"]:
        if row["kind"] == "conversion":
            row.update(input_kind=input_kind, output_kind=output_kind, behavior=behavior)
        elif row["kind"] == "quantitative":
            row["quantity"] = row["quantity"].removeprefix("dc ").replace(" rail ", " ")
    if physical_converter:
        source["obligations"].append(
            dict(kind="physical", original_obligation_id="converter-part", component_class="dc-dc-converter")
        )
    source["obligations"].append(
        dict(kind="external_interface", original_obligation_id="bipolar-out", protocol="screw-terminal-dc-power-output")
    )
    intent = IntentSlot.model_validate(source)
    selection = resolve_composition(intent)
    assert selection.complete and selection.profile
    raw, bom = _construct(intent, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert check_requirement_physical_realization(architecture, bom).ok
    assert check_reviewed_power_transfer(architecture, bom).ok
    (converter,) = (req for req in architecture.requirements if req.family == "dual-output-dc-dc-converter")
    (module,) = (part for part in bom.parts if part.lowering_role == "device")
    assert module.mpn == converter.exact_part == "WRA2412S-3WR2"
    assert any(row.kind == "conversion" for row in converter.obligations)
    assert any(row.kind == "physical" for row in converter.obligations) == physical_converter
    output = next(req for req in architecture.requirements if req.id == "output_terminal")
    terminal = next(p for p in bom.parts if p.lowering_requirement_id == output.id)
    assert [architecture.rail_voltages[output.ports[f"pin{i}"]] for i in range(1, 4)] == [12, 0, -12]
    assert any(row.original_obligation_id == "bipolar-out" for row in output.obligations)
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in intent.obligations
    }
    net = next(net for net in bom.connections if any(ep.ref == terminal.ref and ep.pin == "3" for ep in net.endpoints))
    net.endpoints = [ep for ep in net.endpoints if ep.ref != terminal.ref]
    assert any(f"E_EXTERNAL_INTERFACE {output.id!r}" in row
               for row in check_requirement_physical_realization(architecture, bom).offenders)


def test_equivalent_rail_quantities_and_terminal_contacts_keep_their_owners(reviewed_intent, tmp_path):
    source = reviewed_intent.model_dump()
    source["obligations"].extend([
        dict(kind="quantitative", original_obligation_id="nominal", quantity="nominal input voltage",
             relation="equal", value=24_000, unit="mV"),
        dict(kind="quantitative", original_obligation_id="rails", quantity="output rails",
             relation="equal", value=2, unit="rails"),
        dict(kind="quantity", original_obligation_id="contacts", subject="screw terminals", minimum=2),
    ])
    source = IntentSlot.model_validate(source)
    raw, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    architecture = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(architecture, bom).ok
    owners = {req.id: {row.original_obligation_id for row in req.obligations} for req in architecture.requirements}
    assert {"nominal", "rails"} <= owners["converter"]
    assert "contacts" in owners["output_terminal"]

    for id_, attribute, wrong in (("nominal", "value", 12000), ("rails", "value", 3), ("contacts", "minimum", 4)):
        incompatible = source.model_copy(deep=True)
        setattr(next(row for row in incompatible.obligations if row.original_obligation_id == id_), attribute, wrong)
        with pytest.raises(ValueError, match=id_):
            prepare(incompatible)


@pytest.mark.parametrize(("output_kind", "negative"), [
    ("±12 V DC output rails", -12),
    ("+12 and −12 V", -12),
    ("−12 / +12 V", -12),
    ("negative and positive 12 volts", -12),
    ("−5 V / +12 V", -5),
])
def test_explicit_signed_output_requires_both_rails_at_their_own_contacts(output_kind, negative):
    from kicraft.design.stage_semantics import architecture_conversion_output_diagnostics

    source = {"intent": {"obligations": [dict(
        kind="conversion", original_obligation_id="bipolar", output_kind=output_kind,
    )]}}
    converter = dict(id="converter", obligation_ids=["bipolar"])
    candidate = {
        "rail_voltages": {"pos": 12, "neg": negative, "com": 0},
        "requirements": [converter],
    }
    converter["ports"] = {"positive_output": "pos", "negative_output": "neg", "output_return": "com"}
    assert not architecture_conversion_output_diagnostics(source, candidate)
    for conflicting in (
        {"positive_output": "neg", "negative_output": "pos"},
        {"positive_output": "pos"},
    ):
        converter["ports"] = {**conflicting, "output_return": "com"}
        (diagnostic,) = architecture_conversion_output_diagnostics(source, candidate)
        assert diagnostic.code == "architecture_conversion_output_mismatch"
        assert f"no output contact at {negative:g} v" in diagnostic.evidence[0]


@pytest.mark.parametrize(("input_kind", "output_kind", "behavior"), [
    ("24 V DC input", "dual-rail DC output", "convert the input to +12 V only"),
    ("24 V DC input", "dual-rail DC output", "provide both output rails and bond common to input ground"),
    ("24 V DC input", "dual-rail DC output", "convert to +12 V and -5 V rails"),
    ("12 V DC input", "dual-rail DC output", "convert to +12 V and -12 V rails"),
    ("24 V DC input", "+12 V and +12 V supply", "convert to +12 V and -12 V rails"),
    ("24 V DC input", "dual-rail DC output", "convert to ±12 V using a non-isolated DC-DC converter"),
])
def test_dualrail_conversion_does_not_discard_incompatible_behavior(reviewed_intent, input_kind, output_kind, behavior):
    source = reviewed_intent.model_copy(deep=True)
    row = next(row for row in source.obligations if row.kind == "conversion")
    row.input_kind, row.output_kind, row.behavior = input_kind, output_kind, behavior
    with pytest.raises(ValueError, match=row.original_obligation_id):
        prepare(source)


def test_reviewed_transfer_uses_grounded_missing_ports_without_inventing_them(reviewed_intent):
    from kicraft.design.requirements import canonicalize_intent

    source = reviewed_intent.model_copy(deep=True)
    source.obligations = [row for row in source.obligations if row.kind != "quantitative"]
    transfer = next(row for row in source.obligations if row.kind == "conversion")
    transfer.input_kind = "24 V DC input"
    transfer.output_kind = "dual-rail DC output"
    transfer.behavior = "DC-DC conversion to +12 V and −12 V"
    brief = "A plus/minus 12 V dual-rail supply from a 24 V input using a DC-DC converter."
    normalized = canonicalize_intent(source, brief)
    draft = prepare(normalized)
    owner = next(row for row in draft.architecture.requirements if row.id == "converter")
    assert {row.value for row in draft.spec.obligations
            if row.kind == "quantitative" and row.original_obligation_id in owner.obligation_ids} == {24, 12, -12}
    assert transfer.original_obligation_id in owner.obligation_ids

    for unsupported in (
        "A 12 V dual-rail supply from a 24 V input using a DC-DC converter.",
        "DC-DC conversion from 24 V to +12 V and −5 V.",
        brief + " Each output rail must supply 150 mA.",
    ):
        with pytest.raises(ValueError, match="missing dual-rail obligations|operating limits"):
            prepare(canonicalize_intent(source, unsupported))

    transfer.behavior += " and bond the isolated common to input return"
    with pytest.raises(ValueError, match=transfer.original_obligation_id):
        prepare(canonicalize_intent(source, brief))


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
