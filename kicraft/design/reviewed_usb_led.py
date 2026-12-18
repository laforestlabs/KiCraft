"""Opt-in envelope for one external, low-forward-voltage power LED."""

from collections import Counter
from decimal import Decimal
import re

from .models import (
    Architecture, BOM, CircuitRequirement, ConversionObligation, FunctionalSpec, IntentSlot, RecipeOwnershipManifest,
)
from .part_identity import physical_inventory_record, quantity_subject_binds, reviewed_part
from .recipes.usb_c_constant_current import CURRENT_GRANTED_USB_C, ENTRY_PROFILE, EXTERNAL_LED_CURRENT, LED_PROFILE, TERMINAL

QUESTION = (
    "Is the single LED on-board or external, and what is its forward voltage over current and "
    "temperature? Can the USB-C source and cable deliver 4.95–5.25 V at the board while "
    "advertising 1.5 A or 3 A at 5 V, without Power Delivery?"
)
PROFILE = (
    "Use one external LED with 1.9–2.6 V forward voltage over the operating current ripple and "
    "temperature, a 1 A nominal setpoint, a separate LED heatsink and short leads on the ± "
    "terminal (neither contact is ground). Connect the LED before applying power. Operate "
    "from 4.95–5.25 V loaded at the USB-C receptacle with a compliant C-to-C cable and a "
    "source advertising 1.5 A or 3 A at 5 V. No Power Delivery is requested: the load stays "
    "off on default-current/legacy sources. Input cutoff protects against elevated VBUS "
    "alone within the stated 0–22 V raw excursion limit; it is not a surge or USB compliance "
    "rating. Lay out two-sided 2 oz ground spreading for the driver and verify temperatures, "
    "startup, and actual current on the assembled board."
)


_USB_CONNECTORS = frozenset({"usb-c-receptacle", "usb-c-connector"})
_USB_POWER = re.compile(
    r"usb[- ](?:type[- ])?c (?:(?:electrical |dc )?(?:input(?: power)?|power(?: input)?)|dc)",
    re.I,
)
_USB_DC = re.compile(r"usb (?:dc )?(?:input )?power", re.I)
_LED_LOAD = r"(?:(?:1|one|a(?: single)?|single) )?(?:external )?(?:(?:high[- ])?power[- ])?led"
_CC = r"constant[- ]current"
_LED_OUTPUT = re.compile(
    rf"{_CC}(?: (?:drive|output))? (?:for|to) {_LED_LOAD}"
    rf"|{_CC} {_LED_LOAD} output"
    rf"|(?:{_CC} )?{_LED_LOAD} (?:drive(?: current)?|(?:load )?current|{_CC} (?:drive|output))",
    re.I,
)
_LED_DRIVE = re.compile(
    rf"(?:provide|deliver|supply|regulate) (?:a )?{_CC}(?: drive| output)?"
    rf"(?: (?:for|to|through) {_LED_LOAD})?"
    rf"|{_CC} (?:drive|regulation)(?: for {_LED_LOAD})?"
    rf"|regulate (?:the )?(?:output|input power) (?:to|as) (?:a )?{_CC}(?: for {_LED_LOAD})?"
    rf"|regulate (?:the )?(?:{_LED_LOAD} (?:drive )?current|current (?:through|to) {_LED_LOAD})"
    rf"|(?:regulate input power to )?drive {_LED_LOAD} (?:at|with) (?:a )?(?:regulated )?{_CC}",
    re.I,
)
_CURRENT_TARGET = r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mA|A)"
_PROSE_CURRENT = re.compile(
    rf"(?P<drive>.+)(?i: at|(?<=current) of|(?<=output) of) {_CURRENT_TARGET}"
    rf"(?P<load>(?i: (?:for|to|through) {_LED_LOAD}))?"
)
_REGULATE_TO_CURRENT = re.compile(
    rf"(?i:regulate (?:the )?(?:(?:(?:output|{_LED_LOAD}(?: drive| load)?) )?current to(?: a constant)?"
    rf"|output to (?:a )?constant)) {_CURRENT_TARGET}(?i: for {_LED_LOAD})?"
)
_CURRENT_SUBJECT = re.compile(
    rf"(?:constant(?: current)? )?(?:output|{_LED_LOAD}(?: drive| load| output| constant)?) current(?: setpoint)?",
    re.I,
)
_SETPOINTS = {"A": 1, "mA": 1000}


def _words(text: str) -> str:
    return " ".join(text.replace("‑", "-").replace("–", "-").split()).rstrip(".")


def matches_conversion(row: ConversionObligation, *, type_c_input: bool = False) -> bool:
    """Prove USB power and LED regulation; a typed inlet can supply the connector type."""
    source = _words(row.input_kind)
    if not (_USB_POWER.fullmatch(source) or (type_c_input and _USB_DC.fullmatch(source))):
        return False
    if not _LED_OUTPUT.fullmatch(_words(row.output_kind)):
        return False
    drive = _words(row.behavior)
    # Any setpoint repeated by conversion prose must agree with the independent current.
    if target := _REGULATE_TO_CURRENT.fullmatch(drive) or re.fullmatch(
        rf"(?i:(?:regulate input power to )?drive {_LED_LOAD} at) {_CURRENT_TARGET} (?i:{_CC})", drive,
    ):
        return Decimal(target["value"]) == _SETPOINTS[target["unit"]]
    if setting := _PROSE_CURRENT.fullmatch(drive):
        if Decimal(setting["value"]) != _SETPOINTS[setting["unit"]]:
            return False
        drive = setting["drive"] + (setting["load"] or "")
        if re.fullmatch(rf"(?:regulate current to )?drive {_LED_LOAD}", drive, re.I):
            return bool(re.search(_CC, row.output_kind, re.I) or re.match("regulate current", drive, re.I))
    return _LED_DRIVE.fullmatch(drive) is not None


def claims_conversion(row: ConversionObligation, source: IntentSlot) -> bool:
    return matches_conversion(row, type_c_input=any(
        fact.kind == "physical" and fact.component_class in _USB_CONNECTORS for fact in source.obligations
    ))


def prepare(source: IntentSlot):
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    orders = {TERMINAL.casefold(), "usb-c", reviewed_part(TERMINAL).lcsc.casefold()}
    for definition in (CURRENT_GRANTED_USB_C, EXTERNAL_LED_CURRENT):
        for part in definition.parts:
            orders.update((part.mpn.casefold(), reviewed_part(part.mpn).lcsc.casefold()))
    if source.form_factor is not None or source.assumptions:
        raise ValueError("Unreviewed mechanical or operating constraint for USB-C LED drive")
    if any(part.strip().casefold() not in orders for part in source.named_parts):
        raise ValueError("No reviewed LED driver implements that exact named order")
    claims = {}
    input_class = next((row.component_class for row in source.obligations
                        if row.kind == "physical" and row.component_class in _USB_CONNECTORS), None)
    for row in source.obligations:
        match row.kind:
            case "physical" if row.component_class in _USB_CONNECTORS:
                key = "connector"
            case "quantity" if (
                input_class is not None and row.minimum == 1 and quantity_subject_binds(row.subject, input_class)
            ):
                key = "connector_count"
            case "conversion" if claims_conversion(row, source):
                key = "conversion"
            # The required single-output conversion supplies the load context
            # when the current is typed as "output current" without a load name.
            case "quantitative" if (
                _CURRENT_SUBJECT.fullmatch(_words(row.quantity).replace("-", " "))
                and row.relation == "equal"
                and row.value == _SETPOINTS.get(row.unit.strip())
            ):
                key = "setpoint"
            case 'quantitative' if (re.fullmatch(r"(?:external )?(?:power )?led (?:loads?|(?:load )?count|driven)|power leds(?: driven)?",
                                                 row.quantity.casefold())
                                    and row.relation == 'equal' and row.value == 1
                                    and row.unit.casefold() in {'led', 'leds', 'items', 'load', 'loads'}):
                key = 'load_count'
            case 'quantitative' if (re.fullmatch(r"(?:power )?led outputs?(?: count)?", row.quantity, re.I)
                                    and row.relation == 'equal' and row.value == 1
                                    and row.unit.casefold() in {'output', 'outputs', 'channel', 'channels'}):
                key = 'output_count'
            case 'external_interface' if row.protocol == 'constant-current-led-output':
                key = 'output'
            case 'fabrication' if row.feature in {'heatsink-copper-area', 'copper-area'} and row.minimum is None:
                key = "heatsink"
            case "negative" if row.absent_class == "microcontroller":
                key = "no_mcu"
            case _:
                raise ValueError(f"{row.original_obligation_id}: unsupported USB-C LED obligation or limit")
        if key in claims:
            raise ValueError(f"{row.original_obligation_id}: repeated USB-C LED obligation")
        claims[key] = row.original_obligation_id
    if missing := {"connector", "conversion", "setpoint", "heatsink", "no_mcu"} - claims.keys():
        raise ValueError(f"Missing USB-C LED obligations: {sorted(missing)}")

    source_block, led_block, connector_block = "USB C SOURCE", "LED DRIVE", "LED TERMINAL"
    owned_source = [claims[key] for key in ("connector", "connector_count") if key in claims]
    owned_led = [claims[key] for key in ('conversion', 'setpoint', 'load_count', 'output_count', 'output') if key in claims]
    return ReviewedDraft(
        FunctionalSpec(
            blocks=[
                dict(name=source_block, category="power", purpose="Detect an adequate Type-C current advertisement and protect the power path", obligation_ids=owned_source),
                dict(name=led_block, category="drive", purpose="Drive one external low-forward-voltage LED at 1 A nominal", obligation_ids=owned_led),
                dict(name=connector_block, category="interface", purpose="Floating output for one external LED"),
            ],
            connections=[
                dict(from_block=source_block, to_block=led_block, signal_type="power", description="Gated VBUS, ready signal, and common return"),
                dict(from_block=led_block, to_block=connector_block, signal_type="power", description="LED anode and switched current return"),
            ],
            obligations=source.obligations, assumptions=[PROFILE],
        ),
        ArchitectureIntent(
            sheets=[
                dict(name=source_block, stem="USB_C_SOURCE", role="main", function="Protected USB-C input"),
                dict(name=led_block, stem="LED_DRIVE", role="power", function="External LED current regulation"),
                dict(name=connector_block, stem="LED_TERMINAL", role="interface", function="Floating LED interface"),
            ],
            requirements=[
                dict(id="input", sheet=source_block, role="power_input", family=CURRENT_GRANTED_USB_C.family,
                     exact_part=CURRENT_GRANTED_USB_C.exact_part, parameters={"operating_profile": ENTRY_PROFILE},
                     ties={"gnd": "GND"}, functional_blocks=[source_block], obligation_ids=owned_source),
                dict(id="driver", sheet=led_block, role="driver", family=EXTERNAL_LED_CURRENT.family,
                     exact_part=EXTERNAL_LED_CURRENT.exact_part, parameters={"operating_profile": LED_PROFILE},
                     supply="VBUS_PROTECTED", ties={"gnd": "GND"},
                     functional_blocks=[led_block], obligation_ids=owned_led),
                dict(id="load", sheet=connector_block, role="connector", family="screw-terminal", exact_part=TERMINAL,
                     functional_blocks=[connector_block]),
            ],
            signals=[
                {"name": "LED_ENABLE", "from": "input.power_good", "to": "driver.enable"},
                {"name": "LED_ANODE", "from": "driver.led_anode", "to": "load.positive"},
                {"name": "LED_CATHODE", "from": "load.negative", "to": "driver.led_cathode"},
            ],
            power={"rails": {
                "VBUS_PROTECTED": {"voltage": 5.0, "from": "input.vout"},
                "USB_BIAS_3V3": {"voltage": 3.3, "from": "input.logic"},
            }},
            obligations=source.obligations, assumptions=[PROFILE],
        ),
    )


def _roles(parts, definition):
    """Find each exact reviewed order on observed footprints, not just role names."""
    expected = {p.role: p for p in definition.parts}
    roles = {}
    for part in parts:
        if part.get("recipe_id") != definition.recipe:
            continue
        role = part.get("recipe_role")
        if role in roles or role not in expected:
            raise ValueError(f"Unexpected or duplicated {definition.family} role {role!r}")
        group = expected[role]
        record = physical_inventory_record(mpn=part.get("mpn"), symbol=part.get("symbol"), footprint=part.get("footprint"))
        if (record is None or (record.identity, record.lcsc, part.get("value")) !=
                (group.mpn.casefold(), part.get("lcsc"), group.value)):
            raise ValueError(f"Unreviewed order or value for {definition.family} role {role}")
        roles[role] = part["ref"]
    if roles.keys() != expected.keys():
        raise ValueError(f"Missing {definition.family} roles: {sorted(expected.keys() - roles.keys())}")
    return roles


def _partition(roles, nets, partitions):
    """Verify exact contact groups by connectivity, independent of net names."""
    found = set()
    for endpoints in partitions:
        expected = {nets.get((roles[role], str(pin))) for role, pin in endpoints}
        if len(expected) != 1 or not (name := expected.pop()) or name == "NC":
            raise ValueError(f"Open or wrong USB-C LED connection: {endpoints}")
        if name in found:
            raise ValueError("Unintentionally merged USB-C LED nets")
        found.add(name)


# Independently reviewed contact groups, including the only three connections
# between entry and switcher. A wrongly merged private net must fail even when
# both blocks would look internally complete if inspected in isolation.
_CONTACT_GROUPS = (
    # Raw VBUS; protected output; common ground and grounded exposed pad; CTRL.
    (("receptacle", "A4B9"), ("receptacle", "B4A9"), ("detector", 4), ("efuse", 5), ("bias", 1),
     ("ov_top", 1), ("efuse_in", 1), ("bias_in", 1)),
    (("efuse", 6), ("pg_top", 1), ("driver", 8), ("sense", 1), ("catch", 1),
     ("bulk", 1), ("bulk_second", 1), ("bypass", 1)),
    (("receptacle", "A1B12"), ("receptacle", "B1A12"), ("receptacle", 1), ("receptacle", 2),
     ("receptacle", 3), ("receptacle", 4), ("detector", 10), ("detector", 11),
     ("bias", 2), ("buffer", 3), ("efuse", 8), ("bias_in", 2), ("efuse_in", 2), ("bias_out", 2),
     ("detector_bypass", 2), ("buffer_bypass", 2), ("enable_pulldown", 2), ("sink_strap", 2),
     ("ov_bottom", 2), ("pg_bottom", 2), ("limit", 2), ("slew", 2), ("timer", 2),
     ("driver", 2), ("driver", 3), ("driver", 9), ("bulk", 2), ("bulk_second", 2), ("bypass", 2)),
    (("buffer", 4), ("driver", 4)),
    # Rp detection and hardware-controlled eFuse.
    (("receptacle", "A5"), ("detector", 1)), (("receptacle", "B5"), ("detector", 2)),
    (("detector", 3), ("sink_strap", 1)), (("detector", 7), ("gate", 1), ("gate_pullup", 1)),
    (("bias", 5), ("gate", 2), ("detector", 12), ("buffer", 5), ("gate_pullup", 2), ("pg_pullup", 1),
     ("bias_out", 1), ("detector_bypass", 1), ("buffer_bypass", 1)),
    (("gate", 3), ("efuse", 1), ("enable_pulldown", 1)), (("efuse", 3), ("buffer", 2), ("pg_pullup", 2)),
    (("efuse", 2), ("ov_top", 2), ("ov_bottom", 1)), (("efuse", 4), ("pg_top", 2), ("pg_bottom", 1)),
    (("efuse", 7), ("slew", 1)), (("efuse", 9), ("limit", 1)), (("efuse", 10), ("timer", 1)),
    # Dedicated LED anode, falling-current loop, and isolated cathode terminal.
    (("driver", 1), ("sense", 2), ("terminal", 1)),
    (("driver", 5), ("driver", 6), ("catch", 2), ("inductor", 2)), (("inductor", 1), ("terminal", 2)),
)


def verify_observed(parts, nets, *, no_connects=None):
    """Prove the selected orders, operating straps and actual terminal graph."""
    roles = _roles(parts, CURRENT_GRANTED_USB_C) | _roles(parts, EXTERNAL_LED_CURRENT)
    terminal = [
        part for part in parts if part.get("mpn") == TERMINAL and part.get("lcsc") == "C8404"
        and part.get("resolution_id") == "screw-terminal@1"
    ]
    if len(terminal) != 1 or len(parts) != len(roles) + 1:
        raise ValueError("Expected one exact floating terminal and no outside parts in the USB-C LED network")
    part = terminal[0]
    record = physical_inventory_record(mpn=part["mpn"], symbol=part.get("symbol"), footprint=part.get("footprint"))
    if not record or record.lcsc != "C8404":
        raise ValueError("Unreviewed LED output terminal")
    roles["terminal"] = part["ref"]
    _partition(roles, nets, _CONTACT_GROUPS)

    # An ADDR short would silently select I²C and defeat the current output
    # truth table. Accept a native singleton NC net, not a tied contact.
    members = Counter(nets.values())
    for role, pin in (
        ("detector", "5"), ("detector", "6"), ("detector", "8"), ("detector", "9"),
        ("bias", "3"), ("bias", "4"), ("buffer", "1"), ("driver", "7"),
        *(("receptacle", pin) for pin in ("A6", "A7", "A8", "B6", "B7", "B8")),
    ):
        endpoint = (roles[role], pin)
        if (no_connects is not None and endpoint not in no_connects) or members[nets.get(endpoint)] > 1:
            raise ValueError(f"{role}.{pin} must remain unconnected")


def verifies_led_output(
    architecture: Architecture, driver: CircuitRequirement, bom: BOM, manifest: RecipeOwnershipManifest,
) -> bool:
    """Prove the floating contacts outside the already witnessed driver recipe."""
    anode, cathode = (driver.ports.get(port) for port in ("led_anode", "led_cathode"))
    if not anode or not cathode or anode == cathode:
        return False
    terminals = [
        row.id for row in architecture.requirements
        if row.role == "connector" and row.family == "screw-terminal" and row.exact_part == TERMINAL
        and row.ports.get("positive") == anode and row.ports.get("negative") == cathode
    ]
    entries = [
        row for row in bom.recipe_ownership
        if row.recipe == CURRENT_GRANTED_USB_C.recipe
        and all(row.port_bindings.get(source_port) == driver.ports.get(load_port) for source_port, load_port in (
            ("vout", "vin"), ("power_good", "enable"), ("gnd", "gnd"),
        ))
    ]
    if len(terminals) != 1 or len(entries) != 1:
        return False
    refs = set(manifest.refs) | set(entries[0].refs)
    refs.update(part.ref for part in bom.parts if part.lowering_requirement_id == terminals[0])
    try:
        _verify_network(bom, refs=refs, external_nets=(anode, cathode))
    except ValueError:
        return False
    return True


def _verify_network(bom: BOM, *, refs: set[str] | None = None, external_nets: tuple[str, ...] = ()) -> None:
    nets = {}
    for connection in bom.connections:
        for ep in connection.endpoints:
            if refs is not None and ep.ref not in refs:
                if connection.net_name in external_nets:
                    raise ValueError("An unrelated part is attached to the floating LED output")
                continue
            key = (ep.ref, ep.pin)
            if key in nets:
                raise ValueError(f"{ep.ref}.{ep.pin} belongs to multiple nets")
            nets[key] = connection.net_name
    verify_observed(
        [part.model_dump() for part in bom.parts if refs is None or part.ref in refs], nets,
        no_connects={(p.ref, p.pin) for p in bom.no_connect_pins if refs is None or p.ref in refs},
    )


def verify(bom: BOM) -> None:
    """Prove the protected source, switcher, thermal return and floating terminal."""
    _verify_network(bom)
