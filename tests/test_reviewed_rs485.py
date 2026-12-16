import pytest

from kicraft.design.lowering import inspect_lowerer
from kicraft.design.models import Architecture, IntentSlot, QuantitativeObligation, QuantityObligation
from kicraft.design.reviewed_composition import verify_crossings
from kicraft.design.reviewed_rs485 import prepare, verify
from kicraft.design.synthesis.validation import (
    check_fs_connections_mapped,
    check_requirement_physical_realization,
)
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.composition import resolve_composition
from kicraft.server.reviewed_filter import _construct


@pytest.fixture(scope="module")
def intent():
    _, _, facts, _, _ = next(
        row for row in inventory()
        if any(o.get("component_class") == "rs485-transceiver" for o in row[2]["obligations"])
    )
    source = IntentSlot(
        goal="An isolated half-duplex link with a manual direction selector",
        **{key: facts[key] for key in ("named_parts", "constraints", "obligations")},
    )
    for index, row in enumerate(source.obligations):
        row.original_obligation_id = f"fact-{index}"
    source.obligations.reverse()
    return source


@pytest.fixture
def uart_intent():
    return IntentSlot(
        goal="An isolated MAX485 link with A/B/GND screw connections and a DE/RE shunt",
        named_parts=["MAX485"],
        obligations=[
            dict(kind="physical", original_obligation_id="bus", component_class="screw-terminal"),
            dict(kind="physical", original_obligation_id="selector", component_class="jumper"),
            dict(kind="external_interface", original_obligation_id="interface", protocol="rs-485"),
            dict(kind="conversion", original_obligation_id="uart-link",
                 input_kind="UART logic signals", output_kind="differential RS-485 signaling",
                 behavior="Transceive between UART logic signals and differential RS-485 signaling"),
        ],
    )


@pytest.fixture
def terminal_intent():
    return IntentSlot(
        goal="An isolated MAX485 link with a manual jumper and A/B/GND contacts",
        named_parts=["MAX485"],
        obligations=[
            dict(kind="external_interface", original_obligation_id="port", protocol="rs-485"),
            dict(kind="physical", original_obligation_id="connector", component_class="screw-terminal"),
            dict(kind="quantitative", original_obligation_id="contacts", quantity="terminal positions",
                 relation="equal", value=3, unit="positions"),
            dict(kind="physical", original_obligation_id="selector", component_class="jumper"),
            dict(kind="quantity", original_obligation_id="selector-count", subject="jumper", minimum=1),
            dict(kind="adjustability", original_obligation_id="control", parameter="DE/RE control configuration",
                 mechanism="jumper"),
        ],
    )


@pytest.mark.parametrize(
    ("quantity", "parameter", "mechanism", "named_field_terminal"),
    [
        ("terminal positions", "DE/RE control configuration", "jumper", False),
        ("terminal positions", "transceiver direction control", "jumper", False),
        ("terminal positions", "rs-485-transmit-receive-direction", "DE/RE jumper", False),
        ("contacts on the RS485 bus screw terminal", "DE and /RE direction selection", "removable jumper", True),
    ],
)
def test_terminal_and_enable_facts_bind_to_their_wired_owners(
    terminal_intent, tmp_path, quantity, parameter, mechanism, named_field_terminal,
):
    if named_field_terminal:
        terminal_intent.named_parts.append("WJ126V-5.0-02P-14-00A")
    width = next(row for row in terminal_intent.obligations if row.kind == "quantitative")
    control = next(row for row in terminal_intent.obligations if row.kind == "adjustability")
    width.quantity, control.parameter, control.mechanism = quantity, parameter, mechanism
    selection = resolve_composition(terminal_intent)
    assert selection.complete and selection.profile
    raw, bom = _construct(terminal_intent, tmp_path, selection.draft)
    verify(bom)
    architecture = Architecture.model_validate(raw)
    assert {req.id for req in architecture.requirements if width in req.obligations} == {"bus"}
    assert {req.id for req in architecture.requirements if control in req.obligations} == {"link"}
    pins = _contact_nets(bom)
    bus, field = (_part(bom, "connector", role).ref for role in ("bus", "field_power"))
    chip, jumper = (_part(bom, role).ref for role in ("transceiver", "jumper"))
    assert [pins[bus, pin] for pin in ("1", "2", "3")] == [pins[chip, pin] for pin in ("6", "7", "5")]
    assert pins[bus, "3"] == pins[field, "2"]
    assert pins[jumper, "1"] == pins[chip, "2"] == pins[chip, "3"] != pins[jumper, "2"]


@pytest.mark.parametrize(
    ("kind", "changes", "offender"),
    [
        ("quantitative", {"quantity": "field supply terminal positions"}, "contacts"),
        ("quantitative", {"quantity": "terminal blocks", "unit": "blocks"}, "contacts"),
        ("quantitative", {"value": 2}, "contacts"),
        ("quantitative", {"value": 3.5}, "contacts"),
        ("physical", {"component_class": "power-screw-terminal"}, "connector"),
        ("adjustability", {"parameter": "Independent DE and /RE control"}, "control"),
        ("adjustability", {"parameter": "DE/RE switching delay configuration"}, "control"),
        ("adjustability", {"parameter": "Driver enable control (DE)"}, "control"),
        ("adjustability", {"mechanism": "solder jumper"}, "control"),
    ],
)
def test_terminal_profile_rejects_different_roles_or_controls(terminal_intent, kind, changes, offender):
    raw = terminal_intent.model_dump()
    next(row for row in raw["obligations"] if row["kind"] == kind).update(changes)
    source = IntentSlot.model_validate(raw)
    with pytest.raises(ValueError, match=rf"{offender}: unreviewed"):
        prepare(source)
    assert not resolve_composition(source).complete


@pytest.mark.parametrize("exact", [True, False])
def test_unqualified_terminal_width_requires_an_unambiguous_bus_connector(terminal_intent, exact):
    if not exact:
        raw = terminal_intent.model_dump()
        width = next(row for row in raw["obligations"] if row["kind"] == "quantitative")
        width.clear()
        width.update(kind="quantity", original_obligation_id="contacts", subject="screw terminals", minimum=3)
        terminal_intent = IntentSlot.model_validate(raw)
    with_field = terminal_intent.model_copy(update={"named_parts": ["MAX485", "WJ126V-5.0-02P-14-00A"]})
    without_connector = terminal_intent.model_copy(update={
        "obligations": [row for row in terminal_intent.obligations if row.original_obligation_id != "connector"],
    })
    for source in (with_field, without_connector):
        with pytest.raises(ValueError, match="contacts: ambiguous isolated RS-485 terminal positions"):
            prepare(source)
        assert not resolve_composition(source).complete


def test_direction_jumper_header_is_not_a_generic_host_connector(terminal_intent, tmp_path):
    for row in terminal_intent.obligations:
        if getattr(row, "component_class", "") == "jumper":
            row.component_class = "jumper-header"
        if getattr(row, "subject", "") == "jumper":
            row.subject = "jumper-header"
    selection = resolve_composition(terminal_intent)
    raw, bom = _construct(terminal_intent, tmp_path, selection.draft)
    verify(bom)
    assert check_requirement_physical_realization(Architecture.model_validate(raw), bom).ok


@pytest.mark.parametrize(("input_kind", "output_kind", "behavior"), [
    ("UART logic signals", "differential RS-485 signaling",
     "Transceive between UART logic signals and differential RS-485 signaling"),
    ("UART logic signals", "differential RS-485 bus",
     "Bidirectional half-duplex logic-to-differential signaling"),
    ("logic-level serial signals", "RS-485 differential signals", "transceiver conversion"),
    ("logic serial", "RS-485 differential", "Transceive between logic serial and RS-485 with galvanic isolation."),
    ("UART logic", "RS-485 differential", "Bidirectional transceiving with galvanic isolation"),
    ("logic-level data", "RS-485 differential bus", "galvanically isolated transceiving"),
    ("logic-level serial", "differential RS-485", "Half-duplex transceiving; galvanic isolation required."),
    ("UART logic signals", "RS-485 differential signals", "bidirectional transmit/receive"),
    ("logic-level serial", "differential RS-485",
     "Transmit and receive serial data between logic-side signals and the RS-485 bus."),
    ("digital logic signals", "differential RS-485 signals",
     "Bidirectional transceiver conversion between logic-side signals and the RS-485 bus"),
    ("logic-level serial signals", "differential RS-485 signals",
     "Transceiver operation between logic-level serial signals and the RS-485 A/B bus"),
    ("logic-level transceiver signals", "RS-485 differential signaling",
     "MAX485 transceiving with galvanic isolation between logic and bus sides"),
    ("logic-level serial signaling", "RS-485 differential signaling", "Transceiver conversion using MAX485"),
    ("logic-level transmit and receive signals", "RS-485 differential signaling",
     "Transceive between the RS-485 bus and logic-level transmit and receive signals"),
])
def test_uart_transceive_has_a_wired_isolated_profile(uart_intent, tmp_path, input_kind, output_kind, behavior):
    conversion = uart_intent.obligations[-1]
    conversion.input_kind, conversion.output_kind, conversion.behavior = input_kind, output_kind, behavior
    uart_intent.obligations.append(QuantityObligation(
        kind="quantity", original_obligation_id="bus-contacts", subject="screw terminals", minimum=3,
    ))
    selection = resolve_composition(uart_intent)
    assert selection.complete and "isolation boundary" in selection.question
    raw, bom = _construct(uart_intent, tmp_path, selection.draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    physical = check_requirement_physical_realization(architecture, bom)
    assert physical.ok, physical.offenders
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in uart_intent.obligations
    }
    assert {req.id for req in architecture.requirements if conversion in req.obligations} == {"link"}


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("output_kind", "differential RS-422 signaling"),
        ("behavior", "Full-duplex logic-to-differential signaling"),
        ("behavior", "Half-duplex logic-to-differential signaling with automatic direction"),
        ("behavior", "Transmit between UART logic signals and differential RS-485 signaling"),
        ("behavior", "Transceive between UART logic signals and differential RS-485 signaling with automatic direction"),
        ("behavior", "Bidirectional transceiver conversion between logic-side signals and the RS-485 bus with automatic direction"),
        ("behavior", "MAX485 transceiving with galvanic isolation between logic and bus sides with bonded grounds"),
        ("behavior", "Transceiver conversion using MAX232"),
    ],
)
def test_does_not_infer_unsupported_conversion(uart_intent, attribute, value):
    setattr(next(row for row in uart_intent.obligations if row.kind == "conversion"), attribute, value)
    with pytest.raises(ValueError, match="uart-link: unreviewed"):
        prepare(uart_intent)


def test_does_not_count_field_power_as_rs485_bus_contacts(uart_intent):
    uart_intent.obligations.append(QuantityObligation(
        kind="quantity", original_obligation_id="bus-contacts", subject="screw-terminal", minimum=4,
    ))
    with pytest.raises(ValueError, match="bus-contacts: unreviewed"):
        prepare(uart_intent)


@pytest.fixture(scope="module")
def constructed(intent, tmp_path_factory):
    draft = prepare(intent)
    raw, bom = _construct(intent, tmp_path_factory.mktemp("isolated-link"), draft)
    return draft, Architecture.model_validate(raw), bom


@pytest.fixture
def bom(constructed):
    return constructed[2].model_copy(deep=True)


def _part(bom, role, requirement="link"):
    return next(p for p in bom.parts if (p.lowering_requirement_id, p.lowering_role) == (requirement, role))


def _contact_nets(bom):
    return {(pin.ref, pin.pin): net.net_name for net in bom.connections for pin in net.endpoints}


def test_real_construction_preserves_separate_supplies_and_obligations(intent, constructed):
    draft, architecture, bom = constructed
    verify_crossings(architecture, bom)
    verify(bom)
    mapping = check_fs_connections_mapped(draft.spec, architecture)
    assert mapping.ok, mapping.offenders
    req = {row.id: row for row in architecture.requirements}
    link, host, field, bus = (req[key].ports for key in ("link", "host", "field_power", "bus"))
    assert link["host_vdd"] == host["pin1"] and link["host_gnd"] == host["pin2"]
    assert link["field_vdd"] == field["positive"] and link["field_gnd"] == field["negative"] == bus["pin3"]
    assert len({link[key] for key in ("host_vdd", "host_gnd", "field_vdd", "field_gnd")}) == 4
    assert link["field_gnd"] == "GND"
    assert [architecture.rail_voltages[link[key]] for key in ("host_vdd", "host_gnd", "field_vdd")] == [5, 0, 5]
    assert link["tx"] == host["pin3"] and link["rx"] == host["pin4"]
    assert link["a"] == bus["pin1"] and link["b"] == bus["pin2"]
    assert {row.original_obligation_id: row for row in architecture.obligations} == {
        row.original_obligation_id: row for row in intent.obligations
    }


def test_installed_shunt_selects_transmit_without_strapping_an_active_output(constructed):
    _, _, bom = constructed
    nets = _contact_nets(bom)
    jumper = _part(bom, "jumper")
    transceiver = _part(bom, "transceiver")
    pulldown = _part(bom, "direction_pulldown")
    field = _part(bom, "connector", "field_power")
    assert (jumper.mpn, jumper.lcsc) == ("TSW-102-07-G-S", "C7402729")
    assert [(a.mpn, a.lcsc, a.quantity) for a in jumper.accessories] == [("SNT-100-BL-G", "C6680974", 1)]
    assert not any(p.mpn == "SNT-100-BL-G" for p in bom.parts)
    direction = nets[jumper.ref, "1"]
    assert {pad for pad, net in nets.items() if net == direction} == {
        (jumper.ref, "1"), (transceiver.ref, "2"), (transceiver.ref, "3"), (pulldown.ref, "1"),
    }
    assert nets[pulldown.ref, "2"] == nets[field.ref, "2"]
    assert pulldown.mpn == "0603WAF1002T5E"
    assert nets[jumper.ref, "2"] == nets[field.ref, "1"] != direction
    isolator = _part(bom, "isolator")
    ro_pullup = _part(bom, "field_ro_pullup")
    assert nets[ro_pullup.ref, "1"] == nets[field.ref, "1"]
    assert nets[ro_pullup.ref, "2"] == nets[transceiver.ref, "1"] == nets[isolator.ref, "12"]
    assert {(pin.ref, pin.pin) for pin in bom.no_connect_pins} == {
        (isolator.ref, "6"), (isolator.ref, "11"), (isolator.ref, "13"),
    }


@pytest.mark.parametrize(
    ("requirement", "role", "pins", "error"),
    [
        ("host", "connector", ("3", "4"), "host TX"),
        ("field_power", "connector", ("1", "2"), "field supply"),
        ("bus", "connector", ("1", "2"), "RS-485 A"),
        ("link", "isolator", ("12", "14"), "isolation channel to MAX485 DI"),
        ("link", "isolator", ("7", "10"), "host supply"),
        ("link", "jumper", ("1", "2"), "field supply and jumper"),
        ("link", "direction_pulldown", ("1", "2"), "field return"),
        ("link", "field_ro_pullup", ("1", "2"), "field supply"),
    ],
)
def test_wrong_contacts_are_rejected(bom, requirement, role, pins, error):
    ref = _part(bom, role, requirement).ref
    contacts = [pin for net in bom.connections for pin in net.endpoints if pin.ref == ref and pin.pin in pins]
    left, right = contacts
    left.pin, right.pin = right.pin, left.pin
    with pytest.raises(ValueError, match=error):
        verify(bom)


def test_bonded_returns_are_rejected(bom):
    host, field = (_part(bom, "connector", key).ref for key in ("host", "field_power"))
    host_return, field_return = (
        next(net for net in bom.connections if any((p.ref, p.pin) == (ref, "2") for p in net.endpoints))
        for ref in (host, field)
    )
    for segment in bom.connections:
        if segment.net_name == host_return.net_name:
            segment.net_name = field_return.net_name
    with pytest.raises(ValueError, match="host return"):
        verify(bom)


def test_missing_field_bypass_is_rejected(bom):
    bom.parts.remove(_part(bom, "field_bypass"))
    with pytest.raises(ValueError, match="missing isolated RS-485 components"):
        verify(bom)


def test_other_max485_order_is_rejected(bom):
    _part(bom, "transceiver").mpn = "MAX485ESA+"
    with pytest.raises(ValueError, match=r"expected MAX485ESA\+T"):
        verify(bom)


def test_missing_shunt_is_rejected(bom):
    _part(bom, "jumper").accessories = ()
    with pytest.raises(ValueError, match="one SNT-100-BL-G shunt"):
        verify(bom)


def test_wrong_no_connect_contact_is_rejected(bom):
    next(pin for pin in bom.no_connect_pins if pin.pin == "13").pin = "12"
    with pytest.raises(ValueError, match="no-connect contacts"):
        verify(bom)


def test_refuses_a_working_voltage_claim_or_incompatible_jumper_control(intent):
    source = intent.model_copy(deep=True)
    source.obligations.append(QuantitativeObligation(
        kind="quantitative", original_obligation_id="working-voltage", quantity="isolation working voltage",
        relation="minimum", unit="V", value=500,
    ))
    with pytest.raises(ValueError, match="working-voltage: unreviewed"):
        prepare(source)
    source.obligations.pop()
    direction = next(row for row in source.obligations if row.kind == "adjustability")
    direction.mechanism = "automatic turnaround"
    with pytest.raises(ValueError, match="unreviewed isolated RS-485 obligation"):
        prepare(source)


def test_constructs_with_exact_named_orders_including_nonplaceable_shunt(intent, tmp_path):
    source = intent.model_copy(update={"named_parts": [
        "MAX485ESA+T", "ADUM1301ARWZ-RL", "B-2100S04P-A110", "WJ126V-5.0-02P-14-00A",
        "WJ126V-5.0-03P-14-00A", "TSW-102-07-G-S", "SNT-100-BL-G",
    ]})
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)


def test_refuses_exact_other_carriers_and_absence_of_profile(intent, constructed):
    source = intent.model_copy(update={"named_parts": ["MAX485ESA+"]})
    with pytest.raises(ValueError, match="exact named part"):
        prepare(source)

    link = next(req for req in constructed[1].requirements if req.id == "link")
    for incompatible in (
        link.model_copy(update={"parameters": {}}),
        link.model_copy(update={"ports": {**link.ports, "field_vdd": link.ports["host_vdd"]}}),
        link.model_copy(update={"ports": {**link.ports, "field_gnd": link.ports["host_gnd"].lower()}}),
    ):
        artifact, rejection = inspect_lowerer(incompatible)
        assert artifact is None and rejection is not None
