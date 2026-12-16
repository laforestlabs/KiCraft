import pytest

from kicraft.design.models import Architecture, IntentSlot, RecipeSelection
from kicraft.design.recipes import expand_recipe
from kicraft.design.synthesis.validation import check_requirement_physical_realization
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct
from kicraft.server.reviewed_stm import prepare, verify


@pytest.fixture(scope="module")
def original_intent():
    _, brief, facts, _, _ = next(c for c in inventory() if c[0]["slug"] == "stm32-min")
    return IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )


@pytest.fixture
def intent(original_intent):
    return original_intent.model_copy(deep=True)


@pytest.fixture(scope="module")
def constructed(original_intent, tmp_path_factory):
    raw, bom = _construct(
        original_intent, tmp_path_factory.mktemp("stm"), prepare(original_intent)
    )
    return Architecture.model_validate(raw), bom


@pytest.fixture
def compiled(constructed):
    return constructed[1].model_copy(deep=True)


def test_released_stm_core_has_reviewed_parts_and_topology(constructed):
    architecture, bom = constructed
    verify(bom)
    core = next(selection for selection in architecture.recipe_selections if selection.instance == "core")
    assert core.recipe == "stm32f103c8t6-minimal@3"
    parts = {p.recipe_role: p for p in bom.parts if p.recipe_instance == core.instance}
    assert (parts["program_header"].mpn, parts["program_header"].footprint) == (
        "68000-406HLF", "amphenol-68000-406hlf:HDR-TH_6P-P2.54-V-M-1",
    )
    assert (parts["analog_bulk"].mpn, parts["analog_bulk"].footprint) == (
        "CC0805KKX7R0BB105", "Capacitor_SMD:C_0805_2012Metric",
    )
    assert {part.footprint for part in bom.parts if part.mpn == "CL10B104KO8NNNC"} == {
        "Capacitor_SMD:C_0603_1608Metric",
    }


def test_usb_power_mark_requires_both_cc_terminations(constructed, compiled):
    from types import SimpleNamespace
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts

    state = SimpleNamespace(architecture=constructed[0], bom=compiled)
    connector = next(p.ref for p in compiled.parts if p.recipe_role == "connector")
    assert any(f["ref"] == connector and f["voltage_v"] == 5 for f in reviewed_interface_facts(state))
    rd = next(p for p in compiled.parts if p.recipe_role == "cc_pulldown")
    rd.value = "10k"
    assert not any(f["ref"] == connector for f in reviewed_interface_facts(state))


def test_rejects_old_swd_header_land(constructed, compiled):
    architecture, _ = constructed
    header = next(p for p in compiled.parts if p.mpn == "68000-406HLF")
    header.footprint = "Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical"

    finding = check_requirement_physical_realization(architecture, compiled)

    assert not finding.ok
    assert any("'pin-header'" in row and "found 0" in row for row in finding.offenders)


def test_pinned_v2_expands_its_original_parts_by_exact_id():
    expansion = expand_recipe(RecipeSelection(
        recipe="stm32f103c8t6-minimal@2",
        instance="core",
        sheets={"mcu": "CORE"},
        port_bindings={"vdd": "+3V3", "gnd": "GND"},
    ))
    parts = {p.recipe_role: p for p in expansion.parts}
    assert parts["program_header"].footprint == (
        "Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical"
    )
    assert parts["analog_bulk"].mpn == "GRM188R71C105KA12D"
    assert parts["analog_bulk"].footprint == "Capacitor_SMD:C_0603_1608Metric"
    assert parts["decoupling"].mpn == parts["reset_capacitor"].mpn == "C0603C104K5RACTU"


def test_equivalent_reviewed_input_has_same_witnesses(intent, tmp_path):
    intent.goal = "Reviewed native USB development target"
    intent.named_parts = ["STM32F103C8T6", "TYPE-C-31-M-12", "X32258MSB4SI"]
    for i, obligation in enumerate(reversed(intent.obligations)):
        obligation.original_obligation_id = f"fact-{i}"
    intent.obligations.reverse()
    _, bom = _construct(intent, tmp_path, prepare(intent))
    verify(bom)


def test_named_clock_requires_the_actual_frequency_and_crystal_graph(intent, tmp_path):
    from kicraft.design.synthesis.validation import check_named_part_substitutions

    intent.named_parts = ["STM32F103", "8 MHz crystal"]
    _, bom = _construct(intent, tmp_path, prepare(intent))
    assert check_named_part_substitutions(intent, bom).ok
    for wrong in ("8 mHz crystal", "12 MHz crystal", "8 MHz crystal XYZ"):
        intent.named_parts = ["STM32F103", wrong]
        with pytest.raises(ValueError, match="exact order"):
            prepare(intent)


@pytest.mark.parametrize("button_class", ["push-button", "tactile-switch"])
def test_stm_live_connector_and_button_classes_construct_with_usb_decision(intent, tmp_path, button_class):
    intent.named_parts = ["STM32F103", "USB-C"]
    intent.obligations = IntentSlot(obligations=[
        *[
            dict(kind="physical", original_obligation_id=f"physical-{component}", component_class=component)
            for component in ("microcontroller", "usb-c-connector", "crystal", "pin-header", button_class)
        ],
        *[
            dict(kind="quantity", original_obligation_id=f"count-{subject}", subject=subject, minimum=minimum)
            for subject, minimum in (("microcontroller", 1), ("usb-c-connector", 1), ("crystal", 1),
                                     ("pin-header", 1), (button_class, 2))
        ],
        dict(kind="quantitative", original_obligation_id="clock", quantity="crystal frequency",
             relation="equal", value=8, unit="MHz"),
        dict(kind="external_interface", original_obligation_id="debug", protocol="swd"),
    ], goal=intent.goal).obligations
    selection = resolve_composition(intent)
    assert selection.complete and "sole 5 V power source" in selection.question
    raw, bom = _construct(intent, tmp_path, selection.draft)
    verify(bom)
    result = check_requirement_physical_realization(Architecture.model_validate(raw), bom)
    assert result.ok, result.offenders


def test_swd_descriptor_and_package_pin_count_must_have_matching_owners(intent, tmp_path):
    from kicraft.design.models import QuantitativeObligation, ExternalInterfaceObligation
    intent.named_parts.append("SWD header")
    if not any(f.kind == "external_interface" and f.protocol == "swd" for f in intent.obligations):
        intent.obligations.append(ExternalInterfaceObligation(
            kind="external_interface", original_obligation_id="debug", protocol="swd"))
    intent.obligations = [f for f in intent.obligations if f.kind != "quantitative" or "package" not in f.quantity]
    count = QuantitativeObligation(kind="quantitative", original_obligation_id="pins",
                                   quantity="MCU package pin count", relation="equal", value=48, unit="pins")
    intent.obligations.append(count)
    _, bom = _construct(intent, tmp_path, prepare(intent))
    verify(bom)
    from kicraft.design.synthesis.validation import check_named_part_substitutions
    assert check_named_part_substitutions(intent, bom).ok
    bom.connections.clear()
    assert not check_named_part_substitutions(intent, bom).ok
    count.value = 64
    with pytest.raises(ValueError, match="LQFP-48"):
        prepare(intent)


def test_does_not_choose_stm32f103_from_an_unnamed_microcontroller(intent):
    intent.named_parts = ["USB-C"]
    with pytest.raises(ValueError, match="requires an STM32F103"):
        prepare(intent)


@pytest.mark.parametrize(
    ("order", "kind", "attribute", "value", "error"),
    [
        ("STM32F103RCT6", None, None, None, "exact order"),
        (None, "quantitative", "value", 12, "HSE requires 8 MHz"),
        (None, "quantitative", "unit", "mHz", "HSE requires 8 MHz"),
        (None, "quantity", "minimum", 3, "unsupported button count"),
    ],
)
def test_refuses_conflicting_identity_or_envelope(intent, order, kind, attribute, value, error):
    if order:
        intent.named_parts = [order, "USB-C"]
    else:
        setattr(next(fact for fact in intent.obligations if fact.kind == kind), attribute, value)
    with pytest.raises(ValueError, match=error):
        prepare(intent)


def _exchange_contacts(bom, mpn, left, right):
    ref = next(p.ref for p in bom.parts if p.mpn == mpn)
    endpoints = {p.pin: p for row in bom.connections for p in row.endpoints if p.ref == ref}
    endpoints[left].pin, endpoints[right].pin = right, left


@pytest.mark.parametrize(
    ("mpn", "left", "right", "error"),
    [
        ("TYPE-C-31-M-12", "A6", "A7", "USB receptacle D\\+"),
        ("STM32F103C8T6", "32", "33", "attach pull-up"),
        ("STM32F103C8T6", "44", "7", "BOOT0"),
        ("68000-406HLF", "1", "2", "SWDIO"),
        ("X32258MSB4SI", "1", "3", "HSE input"),
        ("MCP1700T-3302E/TT", "2", "3", "USB VBUS"),
    ],
)
def test_rejects_wrong_contacts(compiled, mpn, left, right, error):
    _exchange_contacts(compiled, mpn, left, right)
    with pytest.raises(ValueError, match=error):
        verify(compiled)


def test_mcu_bypass_and_usb_clamp_orders_are_not_interchangeable(compiled):
    bypass = next(p for p in compiled.parts if p.recipe_role == "decoupling"
                  and p.mpn == "CL10B104KO8NNNC")
    clamp = next(p for p in compiled.parts if p.mpn == "CL10B104KB8NNNC")
    bypass.mpn, clamp.mpn = clamp.mpn, bypass.mpn

    with pytest.raises(ValueError, match="MCU decoupling and reset"):
        verify(compiled)


def test_topology_witness_does_not_depend_on_net_names(compiled):
    renamed = {}
    for row in compiled.connections:
        row.net_name = renamed.setdefault(row.net_name, f"NET_{len(renamed)}")
    verify(compiled)


def test_reset_button_must_ground_nrst_not_just_exist(compiled):
    mcu = next(p.ref for p in compiled.parts if p.mpn == "STM32F103C8T6")
    buttons = {p.ref for p in compiled.parts if p.mpn == "KMR232NGULCLFS"}
    reset_net = next(
        row.net_name
        for row in compiled.connections
        if any(ep.ref == mcu and ep.pin == "7" for ep in row.endpoints)
    )
    reset_switch = next(
        ep.ref
        for row in compiled.connections
        if row.net_name == reset_net
        for ep in row.endpoints
        if ep.ref in buttons
    )
    for row in compiled.connections:
        row.endpoints = [ep for ep in row.endpoints if (ep.ref, ep.pin) != (reset_switch, "2")]
    with pytest.raises(ValueError, match="separate boot and reset switches"):
        verify(compiled)
