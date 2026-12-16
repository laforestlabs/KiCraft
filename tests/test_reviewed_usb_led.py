import pytest

from kicraft.design.models import Architecture, ConversationState, IntentSlot, PinEndpoint, SilkPlan
from kicraft.design.reviewed_usb_led import prepare, verify
from kicraft.design.synthesis.autoplacer import canonical_recipe_thermal_requirements
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.validation import (
    _pin_info_by_ref,
    check_requirement_physical_realization,
    check_reviewed_constant_current_led_feedback,
)
from kicraft.eval.electrical_artifact_evidence import _reviewed_led_current_loop
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def request_slot():
    return IntentSlot(
        goal="Drive one high-power LED from a Type-C receptacle at a nominal ampere",
        named_parts=["USB-C"],
        obligations=[
            dict(kind="physical", original_obligation_id="source", component_class="usb-c-receptacle"),
            dict(kind="conversion", original_obligation_id="loop", input_kind="USB-C power",
                 output_kind="constant current for one power LED", behavior="regulate the current through one power LED"),
            dict(kind="quantitative", original_obligation_id="setpoint", quantity="LED constant-current setpoint",
                 relation="equal", value=1000, unit="mA"),
            dict(kind="fabrication", original_obligation_id="heat", feature="heatsink-copper-area"),
            dict(kind="negative", original_obligation_id="controller", absent_class="microcontroller"),
        ],
    )


@pytest.fixture(scope="module")
def compiled(request_slot, tmp_path_factory):
    root = tmp_path_factory.mktemp("usb-c-led")
    arch, bom = _construct(request_slot, root, prepare(request_slot))
    verify(bom)
    return Architecture.model_validate(arch), bom


def _ref(bom, role):
    if role == "terminal":
        return next(p.ref for p in bom.parts if p.resolution_id == "screw-terminal@1")
    return next(p.ref for p in bom.parts if p.recipe_role == role)


def _observed(bom):
    pins, _ = _pin_info_by_ref(bom)
    names = {(ref, p): pin["name"] for ref, by_number in pins.items() for p, pin in by_number.items()}
    nets = {(ep.ref, ep.pin): row.net_name for row in bom.connections for ep in row.endpoints}
    parts = [part.model_dump() for part in bom.parts]
    return parts, names, nets


def test_nominal_current_and_heatsink_survive_owned_sheet_isolation(compiled):
    arch, bom = (item.model_copy(deep=True) for item in compiled)
    assert isolate_owned_blocks(bom, arch) == []
    assert check_reviewed_constant_current_led_feedback(arch, bom).ok
    assert _reviewed_led_current_loop(*_observed(bom)) == pytest.approx(1)
    rule, = canonical_recipe_thermal_requirements(arch, bom)
    assert rule["owner_ref"] == _ref(bom, "driver")
    assert "9" in rule["ground_pins"]
    assert rule["ground_layers"] == ["F.Cu", "B.Cu"]


@pytest.mark.parametrize("role,pin,other_role,other_pin", [
    ("detector", "5", "detector", "10"),  # Wrong strapping would activate I²C.
    ("detector", "7", "detector", "8"),  # OUT2 is not the ≥1.5 A permission.
    ("detector", "2", "detector", "1"),  # Reversed plugs still need a distinct CC path.
    ("efuse", "1", "bias", "5"),        # Raw logic power bypasses Rp permission.
    ("efuse", "2", "efuse", "8"),       # Defeats overvoltage cutoff.
    ("driver", "8", "efuse", "5"),      # Bypasses protected output.
    ("driver", "4", "bias", "5"),       # Bypasses power-good sequencing.
    ("driver", "9", "driver", "5"),     # Thermal land cannot spread the switch node.
    ("terminal", "2", "driver", "3"),   # LED return must stay floating, not ground.
])
def test_graph_mutations_block_wiring_and_delivered_current(compiled, role, pin, other_role, other_pin):
    _, source = compiled
    bom = source.model_copy(deep=True)
    contact = PinEndpoint(ref=_ref(bom, role), pin=pin)
    target = PinEndpoint(ref=_ref(bom, other_role), pin=other_pin)
    target_sheet = next(p.sheet for p in bom.parts if p.ref == contact.ref)
    dest = next((net for net in bom.connections if target in net.endpoints), None)
    if dest is None:
        wrong_pin = next(net for net in bom.connections if contact in net.endpoints)
        wrong_pin.endpoints = [target if ep == contact else ep for ep in wrong_pin.endpoints]
    else:
        for net in bom.connections:
            net.endpoints = [ep for ep in net.endpoints if ep != contact]
        local = next((net for net in bom.connections if net.net_name == dest.net_name and net.sheet == target_sheet), None)
        if local is None:
            bom.connections.append(dest.model_copy(update={"sheet": target_sheet, "endpoints": [contact]}))
        else:
            local.endpoints.append(contact)
        bom.no_connect_pins = [ep for ep in bom.no_connect_pins if ep != contact]
    with pytest.raises(ValueError, match="connection|unconnected|merged"):
        verify(bom)
    assert _reviewed_led_current_loop(*_observed(bom)) is None


def test_required_labels_show_power_input_and_floating_led_polarity_only_when_proven(compiled):
    from kicraft.design.synthesis.silk_plan import required_labels, required_silk_defects

    arch, bom = (item.model_copy(deep=True) for item in compiled)
    state = ConversationState(architecture=arch, bom=bom)
    labels = required_labels(state)
    state.silk_plan = SilkPlan(labels=labels)
    assert not required_silk_defects(state)
    inlet, outlet = _ref(bom, "receptacle"), _ref(bom, "terminal")
    assert [(label.text, label.required) for label in labels if label.anchor.ref == inlet] == [
        ("USB-C 5V IN", True)
    ]
    assert {(pin.pin, pin.text) for label in labels if label.anchor.ref == outlet for pin in label.pins} == {
        ("1", "A+"), ("2", "K-"),
    }
    grant = PinEndpoint(ref=_ref(bom, "detector"), pin="7")
    net = next(net for net in bom.connections if grant in net.endpoints)
    net.endpoints.remove(grant)
    assert not any(label.anchor.ref in {inlet, outlet} for label in required_labels(state))
    assert f"required silk {inlet}: interface function not verified" in required_silk_defects(state)


@pytest.mark.parametrize(("output_kind", "behavior", "quantity"), [
    ("power LED drive", "provide constant current", "LED drive current"),
    ("single high-power LED current", "Deliver constant-current drive for one LED at 1000 mA.", "LED drive current"),
    ("power LED drive", "Provide constant-current drive.", "output current"),
])
def test_equivalent_led_drive_claims_use_the_constructed_current_loop(
    request_slot, output_kind, behavior, quantity, tmp_path,
):
    source = request_slot.model_copy(deep=True)
    for row in source.obligations:
        if row.kind == "physical":
            row.component_class = "usb-c-connector"
        elif row.kind == "conversion":
            row.input_kind, row.output_kind, row.behavior = "USB-C power input", output_kind, behavior
        elif row.kind == "quantitative":
            row.quantity, row.value, row.unit = quantity, 1, "A"
        elif row.kind == "fabrication":
            row.feature = "copper-area"
    selection = resolve_composition(source)
    assert selection.complete and selection.profile
    raw, bom = _construct(source, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(architecture, bom).ok
    assert check_reviewed_constant_current_led_feedback(architecture, bom).ok
    driver = next(req for req in architecture.requirements if req.id == "driver")
    assert {row.original_obligation_id: row for row in driver.obligations} == {
        row.original_obligation_id: row for row in source.obligations
        if row.original_obligation_id in {"loop", "setpoint"}
    }
    assert _reviewed_led_current_loop(*_observed(bom)) == pytest.approx(1)
    verify(bom)


@pytest.mark.parametrize("behavior", ["provide constant voltage", "provide constant current at 2 A",
                                     "drive two power LEDs with constant current"])
def test_led_drive_conversion_rejects_incompatible_behavior(request_slot, behavior):
    source = request_slot.model_copy(deep=True)
    next(row for row in source.obligations if row.kind == "quantitative").quantity = "output current"
    next(row for row in source.obligations if row.kind == "conversion").behavior = behavior
    with pytest.raises(ValueError, match="loop: unsupported"):
        prepare(source)


def test_lookalike_inductor_is_refused(compiled):
    _, source = compiled
    bom = source.model_copy(deep=True)
    inductor = next(p for p in bom.parts if p.recipe_role == "inductor")
    inductor.mpn, inductor.lcsc = "FXL1040-470-M", "C475919"
    with pytest.raises(ValueError, match="Unreviewed order"):
        verify(bom)
    assert _reviewed_led_current_loop(*_observed(bom)) is None


@pytest.mark.parametrize(("quantity", "relation", "value"), [
    ("output current", "equal", 900),
    ("output current", "maximum", 1000),
    ("input current", "equal", 1000),
])
def test_non_equivalent_current_claim_is_refused(request_slot, quantity, relation, value):
    slot = request_slot.model_copy(deep=True)
    setpoint = next(fact for fact in slot.obligations if fact.kind == "quantitative")
    setpoint.quantity, setpoint.relation, setpoint.value = quantity, relation, value
    with pytest.raises(ValueError, match="setpoint: unsupported"):
        prepare(slot)
