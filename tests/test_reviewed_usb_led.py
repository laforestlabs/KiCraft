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


def test_interface_projection_requires_real_current_grant_contacts(request_slot, tmp_path):
    data = request_slot.model_dump()
    data["obligations"].append(dict(kind="external_interface", original_obligation_id="inlet", protocol="usb-c"))
    source = IntentSlot.model_validate(data)
    selection = resolve_composition(source)
    assert selection.complete
    raw, bom = _construct(source, tmp_path, selection.draft)
    arch = Architecture.model_validate(raw)
    assert [row.id for row in arch.requirements for claim in row.obligations
            if claim.original_obligation_id == "inlet"] == ["input"]
    assert check_requirement_physical_realization(arch, bom).ok
    detector = _ref(bom, "detector")
    next(ep for n in bom.connections for ep in n.endpoints if ep.ref == detector and ep.pin == "1").pin = "5"
    assert any("E_EXTERNAL_INTERFACE 'input'" in row
               for row in check_requirement_physical_realization(arch, bom).offenders)
    source.obligations[-1].protocol = "usb-pd"
    with pytest.raises(ValueError, match="inlet"):
        resolve_composition(source)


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


@pytest.mark.parametrize(("input_kind", "output_kind", "behavior", "quantity"), [
    ("USB-C input power", "LED drive current", "Regulate current to 1 A for one power LED.", "LED drive current"),
    ("USB-C power", "constant-current power-LED drive",
     "Regulate input power to drive one power LED at 1000 mA constant current.", "LED output current"),
    ("USB-C input power", "constant-current power LED drive", "Drive a single power LED at constant current.",
     "LED drive current"),
    ("USB Type‑C input", "single high-power LED current",
     "Deliver constant-current drive for one LED at 1000 mA.", "power LED drive-current setpoint"),
    ("USB-C electrical input", "LED current", "Regulate current to a constant 1 A for one power LED", "LED output current"),
    ("USB-C power", "constant current to one external LED",
     "Drive one external LED with a constant current of 1 A.", "output current"),
    ("USB-C DC power", "LED current", "Regulate the output to constant current.", "LED current"),
    ("USB-C DC", "LED current", "Provide a constant-current output of 1 A for a single power LED.", "LED current"),
    ("USB DC power", "LED load current", "Regulate input power to constant current for one power LED.", "LED load current"),
    ("USB-C input power", "LED current", "Regulate the output current to 1 A.", "output current"),
    ("USB-C DC", "constant-current LED drive", "Drive one power LED at 1 A", "LED current"),
    ("USB-C DC power", "constant-current power-LED drive", "Regulate LED drive current", "LED drive current"),
    ("USB power", "LED current", "constant-current regulation", "LED output current"),
    ("USB-C DC power", "LED current", "Regulate output as constant current for a power LED", "LED output current"),
    ("USB-C electrical power", "LED current", "Regulate current to drive one power LED at 1 A.", "output current"),
])
def test_equivalent_led_drive_claims_use_the_constructed_current_loop(
    request_slot, input_kind, output_kind, behavior, quantity, tmp_path,
):
    source = request_slot.model_copy(deep=True)
    for row in source.obligations:
        if row.kind == "physical":
            row.component_class = "usb-c-connector"
        elif row.kind == "conversion":
            row.input_kind, row.output_kind, row.behavior = input_kind, output_kind, behavior
        elif row.kind == "quantitative":
            row.quantity, row.value, row.unit = quantity, 1, "A"
        elif row.kind == "fabrication":
            row.feature = "copper-area"
    source = IntentSlot.model_validate({
        **source.model_dump(),
        "obligations": [
            dict(kind="quantity", original_obligation_id="one-inlet", subject="usb-c-connector", minimum=1),
            *(o.model_dump() for o in source.obligations),
            dict(kind="external_interface", original_obligation_id="load-output", protocol="constant-current-led-output"),
        ],
    })
    selection = resolve_composition(source)
    assert selection.complete and selection.profile
    raw, bom = _construct(source, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(architecture, bom).ok
    assert check_reviewed_constant_current_led_feedback(architecture, bom).ok
    by_id = {row.original_obligation_id: row for row in source.obligations}
    requirements = {req.id: req for req in architecture.requirements}
    assert {row.original_obligation_id: row for row in requirements["driver"].obligations} == {
        key: by_id[key] for key in ("loop", "setpoint", "load-output")
    }
    # One owned physical receptacle already proves this lower bound; the
    # architecture retains that original count once at board level.
    assert list(requirements["input"].obligations) == [by_id["source"]]
    input_block = next(block for block in selection.draft.spec.blocks if block.name == "USB C SOURCE")
    assert set(input_block.obligation_ids) == {"source", "one-inlet"}
    assert next(row for row in architecture.obligations if row.kind == "quantity") == by_id["one-inlet"]
    assert sum(part.recipe_role == "receptacle" for part in bom.parts) == 1
    assert _reviewed_led_current_loop(*_observed(bom)) == pytest.approx(1)
    verify(bom)

    terminal = PinEndpoint(ref=_ref(bom, "terminal"), pin="2")
    next(net for net in bom.connections if terminal in net.endpoints).endpoints.remove(terminal)
    assert any(
        "E_EXTERNAL_INTERFACE 'driver'" in offender
        for offender in check_requirement_physical_realization(architecture, bom).offenders
    )
    with pytest.raises(ValueError, match="Open or wrong USB-C LED connection"):
        verify(bom)
    assert _reviewed_led_current_loop(*_observed(bom)) is None


@pytest.mark.parametrize("behavior", [
    "provide constant voltage",
    "provide constant current at 2 A",
    "Regulate current to 2 A for a power LED",
    "drive one LED at a constant current of 900 mA",
    "drive two power LEDs with constant current",
    "Provide a constant-current output of 900 mA for a single power LED.",
    "Regulate the output to constant current for an onboard power LED.",
])
def test_led_drive_conversion_rejects_incompatible_behavior(request_slot, behavior):
    source = request_slot.model_copy(deep=True)
    next(row for row in source.obligations if row.kind == "quantitative").quantity = "output current"
    next(row for row in source.obligations if row.kind == "conversion").behavior = behavior
    with pytest.raises(ValueError, match="loop: unsupported"):
        prepare(source)


@pytest.mark.parametrize(("kind", "fields"), [
    ("quantity", {"subject": "usb-c-connector", "minimum": 2}),
    ("quantity", {"subject": "usb-c-connector pins", "minimum": 1}),
    ("external_interface", {"protocol": "constant-voltage-led-output"}),
])
def test_unproven_connector_count_or_output_is_refused(request_slot, kind, fields):
    source = IntentSlot.model_validate({
        **request_slot.model_dump(),
        "obligations": [*(o.model_dump() for o in request_slot.obligations),
                        dict(kind=kind, original_obligation_id="unproven", **fields)],
    })
    with pytest.raises(ValueError, match="unproven: unsupported"):
        prepare(source)


@pytest.mark.parametrize("input_kind", ["USB-C data", "USB-A DC power", "USB-C PD power"])
def test_led_conversion_requires_compatible_power_input(request_slot, input_kind):
    source = request_slot.model_copy(deep=True)
    next(row for row in source.obligations if row.kind == "conversion").input_kind = input_kind
    with pytest.raises(ValueError, match="loop: unsupported"):
        prepare(source)


@pytest.mark.parametrize("output_kind", ["constant-voltage power LED drive", "constant current for two power LEDs",
                                         "constant current for an onboard power LED"])
def test_led_conversion_refuses_wrong_output(request_slot, output_kind):
    source = request_slot.model_copy(deep=True)
    next(row for row in source.obligations if row.kind == "conversion").output_kind = output_kind
    with pytest.raises(ValueError, match="loop: unsupported"):
        prepare(source)


@pytest.mark.parametrize("count_name", ["LED count", "power LEDs", "power LED load"])
def test_constant_current_interface_and_explicit_load_prove_the_function(request_slot, tmp_path, count_name):
    data = request_slot.model_dump()
    data["obligations"] = [o for o in data["obligations"] if o["kind"] != "conversion"]
    data["obligations"].extend([
        dict(kind="external_interface", original_obligation_id="load", protocol="constant-current-led-output"),
        dict(kind="quantitative", quantity=count_name, relation="equal", value=1, unit="LEDs",
             original_obligation_id="count"),
    ])
    from kicraft.design.requirements import canonicalize_intent
    raw = IntentSlot.model_validate(data)
    with pytest.raises(ValueError, match="conversion"):
        prepare(canonicalize_intent(raw, "One power LED with USB-C for data only"))
    source = canonicalize_intent(raw, "Constant-current driver for one power LED with USB-C input")
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    next(row for row in source.obligations if row.original_obligation_id == "count").value = 2
    with pytest.raises(ValueError, match="count"):
        prepare(source)


@pytest.mark.parametrize("conversion", [True, False])
def test_regulated_driver_current_is_not_an_input_limit(request_slot, tmp_path, conversion):
    from kicraft.design.requirements import canonicalize_intent, requirement_questions
    source = request_slot.model_copy(deep=True)
    current = next(o for o in source.obligations if o.kind == "quantitative")
    current.quantity = "output current"
    if conversion:
        next(o for o in source.obligations if o.kind == "conversion").behavior = "Regulate current to one power LED"
    else:
        source.obligations = [o for o in source.obligations if o.kind != "conversion"]
    brief = "A 1 A constant-current driver for one power LED, USB-C input"
    normalized = canonicalize_intent(source, brief)
    assert not requirement_questions(normalized, brief)
    _, bom = _construct(normalized, tmp_path, prepare(normalized))
    verify(bom)
    assert requirement_questions(source, "USB-C input current 1 A, constant-current driver for one power LED")


def test_stated_inlet_and_power_conversion_do_not_authorize_a_cable_substitution(request_slot, tmp_path):
    from kicraft.design.requirements import canonicalize_intent
    source = request_slot.model_copy(deep=True)
    source.obligations = [row for row in source.obligations if row.kind != "physical"]
    conversion = next(o for o in source.obligations if o.kind == "conversion")
    conversion.behavior = "Regulate input power to drive one power LED at constant current."
    normalized = canonicalize_intent(source, "USB-C power input for an LED regulator")
    _, bom = _construct(normalized, tmp_path, prepare(normalized))
    verify(bom)
    assert canonicalize_intent(normalized, "USB-C power input for an LED regulator") == normalized
    for brief in ("USB-C power input via captive cable", "USB-C for data only", "No USB-C input"):
        with pytest.raises(ValueError, match="connector"):
            prepare(canonicalize_intent(source, brief))


def test_output_count_is_not_a_substitute_for_load_count(request_slot, tmp_path):
    data = request_slot.model_dump()
    data["obligations"].extend([
        dict(kind="quantitative", original_obligation_id="loads", quantity="LED loads", relation="equal", value=1, unit="LED"),
        dict(kind="quantitative", original_obligation_id="outputs", quantity="power LED outputs", relation="equal", value=1, unit="outputs"),
    ])
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].value = 2
    with pytest.raises(ValueError, match="outputs"):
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
