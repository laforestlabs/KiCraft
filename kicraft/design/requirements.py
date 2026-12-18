"""Evidence-backed Intent normalization; never selects or approves a circuit."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import combinations

from pydantic import TypeAdapter

from .models import (
    ConversionObligation,
    IntentSlot,
    NegativeObligation,
    PhysicalObligation,
    QuantitativeObligation,
    Question,
    RequirementDecision,
    RequirementEvidence,
    RequirementExclusion,
    RequirementObligation,
    RequirementOperatingFact,
    RequirementPart,
    RequirementQuantity,
    RequirementSourceSpan,
)
from .part_identity import (
    accepted_part_identities,
    canonical_physical_features,
    class_key,
    is_part_family,
    non_part_obligation_row,
    off_board_source_class,
    reviewed_identity_for_order_code,
    reviewed_inventory,
)
from .synthesis.form_factor import extract_form_factor


# Interface terms never imply that a particular connector, receptacle, or IC is present.
_INTERFACES = {
    "usb-c": "usb-c", "usb-type-c": "usb-c", "type-c": "usb-c", "usb-a": "usb-a",
    "usb-pd": "usb-pd", "usb-c-pd": "usb-pd", "usb-power-delivery": "usb-pd",
    "i2c": "i2c", "i²c": "i2c", "spi": "spi", "swd": "swd", "can": "can",
    "rs-485": "rs-485", "rs485": "rs-485", "rs-232": "rs-232", "rs232": "rs-232",
    "uart": "uart", "qwiic": "qwiic", "lora": "lora", "ble": "ble",
}
# Physical equivalence, not the larger set of parts that may satisfy a class.
_ROLE = {
    "mcu": "microcontroller", "microcontrollers": "microcontroller",
    "push-button": "pushbutton", "trim-pot": "trim-potentiometer",
    "usb-type-c-receptacle": "usb-c-receptacle", "usb-c-female-connector": "usb-c-receptacle",
    "usb-type-c-connector": "usb-c-connector", "ffc-fpc-connector": "ffc-connector",
    "fpc-ffc-connector": "ffc-connector", "fpc-connector": "ffc-connector",
}
_CLASSES = {
    "microcontroller": r"(?:microcontrollers?|MCUs?)",
    "active-part": r"active (?:parts?|components?)",
    "edge-connector": r"edge connectors?",
    "bnc-connector": r"BNC(?: (?:connectors?|jacks?))?",
    "usb-c-receptacle": r"(?:USB[- ]?(?:type[- ]?)?C|type[- ]C) (?:female connectors?|receptacles?)",
    "usb-c-plug": r"(?:USB[- ]?(?:type[- ]?)?C|type[- ]C) (?:male connectors?|plugs?)",
    "usb-c-connector": r"(?:USB[- ]?(?:type[- ]?)?C|type[- ]C) connectors?",
    "usb-a-connector": r"USB[- ]?A (?:connectors?|ports?)",
    "ffc-connector": r"(?:FPC/FFC|FFC/FPC|FPC|FFC) connectors?",
    "pin-header": r"(?:pin|GPIO|[0-9.]+\s*[- ]\s*(?:inch|mm)) headers?",
    "screw-terminal": r"screw[- ]terminals?",
    "coin-cell-holder": r"coin[- ]cell holders?",
    "trim-potentiometer": r"trim[- ]?pot(?:entiometer)?s?",
    "pushbutton": r"push[- ]?buttons?",
    "audio-jack-3-5mm": r"3\.5\s*[- ]?mm\s+(?:audio )?jacks?",
    "crystal": r"crystals?",
    "warm-white-led": r"warm[- ]white LEDs?",
    "led-0805": r"0805 LEDs?",
    "led": r"LEDs?",
}
_CLASS_MATCH = re.compile(
    r"(?<![\w-])(?:" + "|".join(
        f"(?P<{key.replace('-', '_')}>{pattern})" for key, pattern in _CLASSES.items()
    ) + r")(?![\w-])", re.I,
)
_INTERFACE_KEYS = {key.replace("-", ""): value for key, value in _INTERFACES.items()}
_INTERFACE_MATCH = re.compile(
    r"(?<![\w/-])(?:" + "|".join(
        r"(?-i:CAN)|can(?=\s+bus\b)" if token == "can" else re.escape(token).replace(r"\-", "[- ]?")
        for token in sorted(_INTERFACES, key=len, reverse=True)
    ) + r")(?![\w/-])", re.I,
)
_ORDER_TOKEN = re.compile(r"(?<![\w/+-])[A-Za-z0-9]+(?:[./,-][A-Za-z0-9]+)*\+?[A-Za-z0-9]*(?![\w/+-])")
_EXACT_CUE = re.compile(
    r"(?i)\b(?:MPN|(?:manufacturer )?part (?:number|no\.?)|order(?:ing)? (?:code|number))"
    r"\s*(?:[:=#]\s*|\s+)['\"]?([A-Za-z0-9][A-Za-z0-9.\-/+,]*[A-Za-z0-9+])"
)
_NEGATION = re.compile(
    r"\b(?:no|without|exclude|excluding|forbid)\s+"
    r"(?:(?:any|an?|the|onboard|on-board|external)\s+)*(?:MPN\s*[:#]?\s*)?$", re.I,
)
_PACKAGE = re.compile(r"[\s(,]*(?P<package>(?:LQFP|TQFP|QFN|DFN|SOIC|SSOP|TSSOP|SOT|DIP|BGA)[- ]\d{2,3})(?![\w-])", re.I)
_PREFERENCE = re.compile(r"\b(?:prefer(?:ably|red)?|ideally|if possible|optional(?:ly)?)\b", re.I)
_BOUNDARY = re.compile(r"(?<=[.;!?])\s+|[\r\n]+")


def _span(brief: str, start: int, end: int) -> RequirementSourceSpan:
    return RequirementSourceSpan(start=start, end=end, text=brief[start:end])


def _clauses(brief: str):
    start = 0
    for match in _BOUNDARY.finditer(brief):
        yield start, brief[start:match.start()]
        start = match.end()
    yield start, brief[start:]


def _strength(prefix: str):
    return "preferred" if _PREFERENCE.search(re.split(r"[,;]|\bbut\b", prefix, flags=re.I)[-1]) else "required"


def _role(value: str) -> str:
    key = class_key(value)
    return _ROLE.get(key, key)


@lru_cache(maxsize=1)
def _inventory():
    return {part.identity: part for part in reviewed_inventory()}


def _identity(name: str, *, exact: bool = False):
    key = name.casefold().strip()
    order = reviewed_identity_for_order_code(key)
    record = _inventory().get(order)
    members = accepted_part_identities(key)
    if not exact and key in {"bme280", "cr2032"}:
        # A Bosch device and a standardized battery type, not package/order selectors.
        return "device", key, record.family if record is not None else None
    if exact or (record is not None and (order != key or not members or (record.lcsc and key not in members))):
        kind, records = "exact_order", (record,) if record is not None else ()
    elif is_part_family(key) or members:
        kind = "family" if is_part_family(key) else "device"
        records = tuple(_inventory()[item] for item in members if item in _inventory())
    elif record is not None:
        kind, records = "device", (record,)
    else:
        interface = _INTERFACE_KEYS.get(re.sub(r"[- ]", "", key))
        if interface:
            return "interface", interface, None
        return "unknown", key, None
    # A broad family may cover different packages/functions. Only a feature
    # shared by all eligible records is evidence for a common physical class.
    features = set.intersection(*(set(item.physical_features) for item in records)) if records else set()
    if "microcontroller" in features:
        role = "microcontroller"
    elif "pwm-driver" in features:
        # Bus-specific variants still explicitly identify a PWM controller.
        role = "pwm-driver"
    elif len({item.family for item in records}) == 1 and records[0].family in features:
        role = records[0].family
    else:
        role = next(iter(features)) if len(features) == 1 else None
    # Keep the requested order spelling; the inventory alias is only lookup evidence.
    return kind, key, role


@lru_cache(maxsize=1)
def _external_media():
    """Map external format identities to the media their registered holders accept."""
    roles = defaultdict(set)
    for record in _inventory().values():
        if record.family.endswith("-holder") and (fmt := record.operating_limits.get("cell_format")):
            roles[str(fmt).casefold()].add(record.family.removesuffix("-holder"))
    return roles


def _described_selector(parts, source):
    """A longer, unclassified span may describe a selector at the same offset.

    Only consume a complete descriptor independently proven by the inventory.
    Keep the original selector and its source span, not a synthetic order.
    """
    selectors = {
        part.source.start: part for part in parts
        if part.kind in {"device", "family"} and part.strength == "required" and part.source
    }
    if not selectors:
        return set()
    claims = {feature for row in source.obligations if row.kind == "physical"
              for feature in canonical_physical_features(row.component_class)}
    described = set()
    for part in parts:
        if part.kind != "unknown" or not part.source or part.strength != "required":
            continue
        selected = selectors.get(part.source.start)
        if not selected or selected.package or selected.source.end >= part.source.end:
            continue
        suffix = part.source.text[len(selected.source.text):]
        if not suffix[0].isspace() or not re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+)*", suffix.strip()):
            continue
        descriptor = suffix.strip().casefold().replace(" ", "-")
        annotation = next((p for p in parts if p.kind == "physical_class" and p.source
                           and p.source.end == part.source.end and p.source.text == suffix.strip()
                           and p.strength == "required"), None)
        if (descriptor in _external_media().get(selected.identity, ())
                or (annotation and annotation.physical_class in claims
                    and (selected.physical_class == annotation.physical_class
                         or (selected.kind == "family" and selected.physical_class is None
                             and annotation.physical_class == "microcontroller")))):
            described.add(part.name.casefold())
    return described


def _parts(source: IntentSlot, brief: str):
    parts: list[RequirementPart] = []
    excluded: list[RequirementExclusion] = []
    discovered: list[str] = []
    recorded: set[tuple] = set()
    excluded_names: set[str] = set()

    def add(name, kind, identity, role, offset=None, prefix=""):
        strength = "inferred" if offset is None else _strength(prefix)
        span = _span(brief, offset, offset + len(name)) if offset is not None else None
        negative = _NEGATION.search(prefix)
        if negative and kind != "interface":
            excluded_names.add(name.casefold())
            start = offset - len(prefix) + negative.start()
            excluded.append(RequirementExclusion(
                subject=identity, kind="physical_class" if kind == "physical_class" else "identity",
                strength=strength, source=_span(brief, start, span.end),
            ))
            return
        if negative:
            return
        coord = (kind, identity, offset)
        if coord not in recorded:
            recorded.add(coord)
            package = None
            package_span = None
            if span and kind in {"exact_order", "device", "family"} and (match := _PACKAGE.match(brief, span.end)):
                package = match["package"].upper().replace(" ", "-")
                package_span = _span(brief, *match.span("package"))
            parts.append(RequirementPart(kind=kind, identity=identity, name=name, physical_class=role,
                package=package, package_source=package_span, strength=strength, source=span))
            if kind in {"exact_order", "device", "family"} and strength == "required":
                discovered.append(name)

    for start, clause in _clauses(brief):
        orders = {match.start(1) for match in _EXACT_CUE.finditer(clause)}
        for match in _ORDER_TOKEN.finditer(clause):
            name = match[0]
            if match.start() not in orders and not any(char.isdigit() for char in name):
                continue
            kind, identity, role = _identity(name, exact=match.start() in orders)
            if kind in {"exact_order", "device", "family"}:
                add(name, kind, identity, role, start + match.start(), clause[:match.start()])
        for match in _CLASS_MATCH.finditer(clause):
            role = match.lastgroup.replace("_", "-")
            add(match[0], "physical_class", role, role, start + match.start(), clause[:match.start()])
        for match in _INTERFACE_MATCH.finditer(clause):
            name = match[0]
            compact = re.sub(r"[- ]", "", name.casefold())
            add(name, "interface", _INTERFACE_KEYS[compact], None, start + match.start(), clause[:match.start()])
        for name in source.named_parts:
            match = re.search(r"(?<![\w/+-])" + re.escape(name) + r"(?![\w/+-])", clause, re.I)
            if match is None or not name.strip():
                continue
            kind, identity, role = _identity(match[0], exact=match.start() in orders)
            if kind == "unknown" and (physical := _CLASS_MATCH.fullmatch(match[0])):
                identity = role = physical.lastgroup.replace("_", "-")
                kind = "physical_class"
            add(match[0], kind, identity, role, start + match.start(), clause[:match.start()])

    supported = {part.name.casefold() for part in parts}
    required = {part.name.casefold() for part in parts if part.strength == "required"}
    names = [name for name in source.named_parts if name.casefold() in required or
             (name.casefold() not in supported and name.casefold() not in excluded_names)]
    if redundant := _described_selector(parts, source):
        names = [name for name in names if name.casefold() not in redundant]
        parts[:] = [part for part in parts if part.kind != "unknown" or part.name.casefold() not in redundant]
    for name in names:
        if name.casefold() not in supported and name.strip():
            add(name, *_identity(name))
    seen_names = {name.casefold() for name in names}
    for name in discovered:
        if name.casefold() not in seen_names:
            names.append(name)
            seen_names.add(name.casefold())
    parts.sort(key=lambda part: part.source.start if part.source else len(brief))
    return tuple(parts), tuple(dict.fromkeys(excluded)), names


# Use decimal conversion before storing floats: 0.1 in and 2.54 mm compare equal.
_UNITS = {
    "v": ("V", "1"), "vdc": ("V", "1"), "a": ("A", "1"), "hz": ("Hz", "1"),
    "mm": ("mm", "1"), "cm": ("mm", "10"), "m": ("mm", "1000"), "in": ("mm", "25.4"),
    "inch": ("mm", "25.4"), "inches": ("mm", "25.4"), "mil": ("mm", "0.0254"),
    '"': ("mm", "25.4"), "ohm": ("ohm", "1"), "ohms": ("ohm", "1"), "ω": ("ohm", "1"),
    "kohm": ("ohm", "1000"), "kω": ("ohm", "1000"),
    "volt": ("V", "1"), "volts": ("V", "1"),
    "amp": ("A", "1"), "amps": ("A", "1"), "ampere": ("A", "1"), "amperes": ("A", "1"),
}
_PREFIX = {"m": "1e-3", "M": "1e6", "k": "1e3", "G": "1e9", "µ": "1e-6", "μ": "1e-6", "u": "1e-6"}
_UNIT = r"(?:VDC|volts?|amp(?:ere)?s?|[mkMGµu]?(?:V|A|Hz)|mm|cm|inch(?:es)?|in|mil|k?ohms?|k?Ω|\")"
_MAGNITUDE = r"(?:\d{1,12}(?:\.\d{1,12})?|\.\d{1,12})"
_NUMBER = rf"[+−-]?{_MAGNITUDE}"
_SCALAR = re.compile(rf"(?<![\w.+/-])(?P<number>{_NUMBER})\s*-?\s*(?P<unit>{_UNIT})(?![\w/])", re.I)
_VOLTAGE_UNIT = r"VDC|[mkMGµu]?V|volts?"
_SYMMETRIC_RAILS = re.compile(
    rf"(?<![\w.])(?:±|\+/\s*[-−]|\bplus\s*(?:/|\s)\s*minus\b"
    rf"|\b(?:positive\s+and\s+negative|negative\s+and\s+positive)\b)"
    rf"\s*(?P<magnitude>{_MAGNITUDE})\s*(?P<unit>{_VOLTAGE_UNIT})(?!\w)", re.I,
)
_SIGNED_RAILS = re.compile(
    rf"(?<![\w.+−-])(?P<sign_a>[+−-])\s*(?P<a>{_MAGNITUDE})"
    rf"(?:\s*(?P<unit_a>{_VOLTAGE_UNIT})(?!\w))?\s*(?:and\b|[/,&])\s*"
    rf"(?P<sign_b>[+−-])\s*(?P<b>{_MAGNITUDE})\s*(?P<unit_b>{_VOLTAGE_UNIT})(?!\w)", re.I,
)
_RAIL_ROLE = r"(?P<polarity>positive|negative)[- ]+(?:output[- ]+)?(?:rail(?:[- ]+voltage)?|voltage|output)"
_SIGNED_RAIL_LABEL = re.compile(
    rf"(?P<number>[+−-]\s*{_MAGNITUDE})\s*(?P<unit>{_VOLTAGE_UNIT})\s+(?:output\s+)?rail\s+voltage", re.I,
)
_RANGE = re.compile(
    rf"(?<![\w.+/-])(?P<lo>{_NUMBER})(?:\s*(?P<lo_unit>{_UNIT})(?!\w))?\s*"
    rf"(?:to\s+|[→–—-]\s*)(?P<hi>{_NUMBER})\s*(?P<unit>{_UNIT})(?!\w)", re.I,
)
_CONVERTER = r"\b(?:buck|boost|step[- ](?:down|up)|converter|regulator|conversion)\b"
_DC_CONVERSION = re.compile(r"\bdc\s*(?:[-‑/]|to)\s*dc\s+(?:converter|conversion)\b", re.I)
_HIGH_SIDE = re.compile(r"\bhigh[-‑ ]side\s+(?:load\s+)?switch\b", re.I)
_CHOICES = re.compile(
    rf"(?<![\w.+/-])(?:{_NUMBER}(?:\s*{_UNIT}(?!\w))?\s*(?:,?\s*\bor\b|/|,)\s*)+"
    rf"{_NUMBER}\s*(?P<unit>{_UNIT})(?!\w)", re.I,
)
_CHOICE_VALUE = re.compile(rf"(?P<number>{_NUMBER})(?:\s*(?P<unit>{_UNIT})(?!\w))?", re.I)
_DIMENSIONS = re.compile(
    rf"(?<![\w.])(?P<width>{_NUMBER})(?:\s*(?P<width_unit>mm|cm|in(?:ch(?:es)?)?|mil))?\s*[x×]\s*"
    rf"(?P<height>{_NUMBER})\s*(?P<unit>mm|cm|in(?:ch(?:es)?)?|mil)(?![\w-])", re.I,
)
_CARDINAL = dict(zip(
    "zero one single two dual three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split(),
    (0, 1, 1, 2, 2, *range(3, 17)),
))
_COUNT = re.compile(r"(?<![\w.])(?P<count>\d{1,8}|" + "|".join(_CARDINAL) + r")[- ]+$", re.I)
_HEADER_GRID = re.compile(r"\b([1-9]\d?)\s*[x×]\s*([1-9]\d?)\b(?=[^,;]{0,26}\bheaders?\b)", re.I)
_CONTACT_COUNT = re.compile(r"\b(\d{1,4})\s*[- ]\s*(?:pin|position|contact)\b(?=[^,;]{0,26}\b(?:headers?|connectors?|terminals?)\b)", re.I)


def _unit_scale(unit):
    # Keep the original unit on the obligation. A DC qualifier changes
    # neither the SI prefix nor magnitude; never collapse RMS or AC to DC.
    if direct := re.fullmatch(r"([muµkM]?[VA])\s*(?i:DC)", unit.strip()):
        unit = direct[1]
    # SI prefixes are case-sensitive even when the base unit isn't.
    if unit[:1] in _PREFIX and unit[1:].casefold() in {"v", "a", "hz"}:
        return _UNITS[unit[1:].casefold()][0], _PREFIX[unit[0]]
    return _UNITS.get(unit.casefold(), (unit, "1"))


def _amount(number, unit):
    standard, factor = _unit_scale(unit)
    return float(Decimal(str(number).replace("−", "-")) * Decimal(factor)), standard


def _subject(unit: str, clause: str, start: int, end: int):
    # Local labels bind to a measurement. Wider context identifies the simple
    # single-purpose cases but must not turn every V into a source supply rating.
    before = clause[:start].casefold()
    after = clause[end:].casefold()
    near = before[-66:] + " " + after[:66]
    if unit == "mm":
        if re.search(r"\bpitch\b", before[-23:] + " " + after[:20]):
            if re.search(r"fpc|ffc", before[-35:] + " " + after[:32]):
                return "ffc-connector-pitch"
            return "header-pitch" if "header" in near else "pitch"
        if re.match(r"\s*[- ]*(?:(?:pin|gpio|servo) )?headers?\b", after):
            return "header-pitch"
        if re.search(r"(?:\bboard\b|\bpcb\b|\boutline\b|\bdiameter\b|\bcoaster\b)", near):
            if re.search(r"\b(?:diameter|round|circular)\b|[⌀ø]", near):
                return "board-diameter"
            for axis, words in (("width", "width|wide"), ("height", "height|high")):
                if re.search(rf"\b(?:{words})\b", before[-24:] + " " + after[:23]):
                    return f"board-{axis}"
        return "length"
    if unit == "Hz":
        for subject, words in (("crossover-frequency", "crossover"), ("cutoff-frequency", "cutoff|low-pass"),
                               ("crystal-frequency", "crystal"), ("radio-frequency", "lora|radio|rf"),
                               ("sample-rate", "sampling|sample rate|samples")):
            if re.search(rf"\b(?:{words})\b", near):
                return subject
        return "frequency"
    if unit == "ohm":
        if re.search(r"\b(?:speakers?|woofers?|tweeters?|crossover)\b", near):
            return "speaker-impedance"
        if "source impedance" in near:
            return "source-impedance"
        return "resistance"
    if unit not in {"V", "A"}:
        return unit
    what = "voltage" if unit == "V" else "current"
    # Commas delimit unlike rails, except a list already consumed as one span.
    left = re.split(r"[,;]", before)[-1][-56:]
    right = re.split(r"[,;]|\band\b", after)[0][:48]
    # Labels on a following connector or cooling feature do not qualify
    # a preceding converter rating ("2 A boost with input terminals").
    right = re.split(r"\b(?:with|featuring|including|from)\b", right)[0]
    if unit == "V" and (rail := (
        re.search(rf"\b{_RAIL_ROLE}\s*(?:is|of|at|must be|=|:)?\s*$", left)
        or re.match(rf"\s*{_RAIL_ROLE}\b", right)
    )):
        return f"{rail['polarity']}-rail-voltage"
    # The external load of an explicitly labelled output is its delivered
    # current. A standalone load, input rating or switched load is not.
    if (unit == "A" and re.match(r"\s*(?:external )?load\b", right)
            and re.search(r"\boutputs?(?: screw)?(?: terminals?(?:\(s\))?)?\s+"
                          r"(?:with|delivering|supplying|for)\s+(?:(?:a|an|the)\s+)?(?:at least\s+)?$", left)):
        return "output-current"
    labels = (
        ("relay-contact", r"relay contact|switched|switching load|contact ratings?"),
        ("servo-supply", r"servo (?:power|supply|voltage)|(?:power|supply) (?:for |to )?servos?"),
        ("motor-supply", r"motor (?:power|supply|voltage)|(?:power|supply) (?:for |to )?motors?"),
        ("logic-supply", r"logic (?:supply|power|rail|voltage)"),
        ("analog-input", r"analog (?:input|signal|source)|adc (?:input|range)"),
        ("regulator-input", r"regulator input|converter input|\bvin\b"),
        ("input", r"\binput(?: voltage| current)?\b|powered from"),
        ("output", r"\boutputs?(?: voltage| current)?\b|per rail"),
        ("load", r"\bload\b"),
    )
    candidates = []
    for index, (label, pattern) in enumerate(labels):
        candidates.extend((len(left) - match.end(), index, label) for match in re.finditer(pattern, left))
        candidates.extend((match.start(), index, label) for match in re.finditer(pattern, right))
    if candidates:
        return f"{min(candidates)[2]}-{what}"
    # A voltage directly modifying a fixed regulator is the target rail,
    # not evidence for the input rating. Never infer direction from a bare
    # connector, or treat a maximum rating as a setpoint.
    if unit == "V" and re.match(r"\s+(?:linear |buck |ldo )?(?:voltage )?regulator\b", right) and not re.search(
        r"\b(?:maximum|max|rated|up to|adjustable|input|vin)\b", left,
    ) and not re.search(r"\b(?:rated|rating|maximum|max|adjustable)\b", right):
        return "output-voltage"
    # A current directly qualifying a constant-current driver is the
    # regulated output. An input limit or a connector rating is not.
    if unit == "A" and re.match(r"\s*constant[- ]current (?:led )?driver\b", right):
        return "output-current"
    if unit == "V" and re.match(r"\s*(?:dc\s+)?screw[- ]terminal\b", right):
        return "terminal-voltage"
    if re.search(r"\brelay (?:contacts?|outputs?)\b", near):
        return f"relay-contact-{what}"
    if what == "current" and re.search(r"\b(?:output|load|per rail|each rail)\b", near):
        return "output-current"
    return what


_INPUT_CURRENT_CEILING = re.compile(
    r"\b(?:max(?:imum)? (?:total )?input current|(?:total )?input current (?:limit|ceiling|maximum)"
    r"|(?:total )?input current (?:must |shall )?not exceed|limit (?:total )?input current to)"
    r"\s*(?:(?:is|of)\s*)?[:=]?\s*$", re.I,
)


def _relation(prefix: str, suffix: str):
    if re.search(r"\b(?:at least|minimum(?: of)?|no less than)\s*$|(?:≥|>=)\s*$", prefix, re.I):
        return "minimum"
    if re.search(r"\b(?:up to|at most|maximum(?: of)?|no more than)\s*$|(?:≤|<=)\s*$", prefix, re.I) or re.match(r"\s*(?:max(?:imum)?|peak)\b", suffix, re.I):
        return "maximum"
    if re.search(r"\b(?:greater than|more than|above)\s*$|>\s*$", prefix, re.I):
        return "greater_than"
    if re.search(r"\b(?:less than|under|below)\s*$|<\s*$", prefix, re.I):
        return "less_than"
    return "equal"


def _brief_quantities(brief: str):
    quantities = []
    for offset, clause in _clauses(brief):
        used: list[tuple[int, int]] = []

        def available(match):
            return all(match.end() <= start or match.start() >= end for start, end in used)

        def emit(match, subject, relation, values, unit):
            used.append(match.span())
            quantities.append(RequirementQuantity(
                subject=subject, relation=relation, values=values, unit=unit,
                source=_span(brief, offset + match.start(), offset + match.end()),
                strength=_strength(clause[:match.start()]),
            ))

        for match in _DIMENSIONS.finditer(clause):
            before, after = clause[:match.start()], clause[match.end():]
            board = re.search(
                r"\b(?:board|pcb|outline)(?: dimensions| size| footprint)?\s*(?::|of|is|at)?\s*$", before, re.I
            ) or re.match(r"\s*(?:(?:rectangular|square) )?(?:board|pcb|outline)\b", after, re.I)
            package = re.search(r"\b(?:package|component|footprint)\s*(?::|of)?\s*$", before, re.I) or re.match(
                r"\s*(?:package|component|footprint|pads?)\b", after, re.I
            )
            prefix = "board" if board and not package else "package" if package else "object"
            w, unit = _amount(match["width"], match["width_unit"] or match["unit"])
            h, _ = _amount(match["height"], match["unit"])
            emit(match, f"{prefix}-width", "equal", (w,), unit)
            emit(match, f"{prefix}-height", "equal", (h,), unit)

        # A simultaneous signed pair is not a selectable rail or a range.
        # A bipolar signal at a labeled input is not evidence of output rails.
        rail_spans = []
        for pattern in (_SYMMETRIC_RAILS, _SIGNED_RAILS):
            for match in pattern.finditer(clause):
                if not available(match):
                    continue
                prefix, suffix = clause[:match.start()], clause[match.end():]
                if (re.search(r"\b(?:input(?: voltage| range)?|selectable|one of)\s*(?:is|of|:|=)?\s*$", prefix, re.I)
                        or re.match(r"\s*(?:analog\s+)?input\b", suffix, re.I)
                        or re.search(rf"\d\s*(?:{_VOLTAGE_UNIT})\s*$", prefix, re.I)):
                    continue
                if pattern is _SYMMETRIC_RAILS:
                    magnitude, unit = _amount(match["magnitude"], match["unit"])
                    if magnitude <= 0:
                        continue
                    positive, negative = magnitude, -magnitude
                else:
                    a, unit = _amount(match["sign_a"] + match["a"], match["unit_a"] or match["unit_b"])
                    b, other_unit = _amount(match["sign_b"] + match["b"], match["unit_b"])
                    positive, negative = max(a, b), min(a, b)
                    if unit != other_unit or not negative < 0 < positive:
                        continue
                relation = _relation(prefix, suffix)
                # A symmetric magnitude bound reverses inequality on the negative rail.
                opposite = {"minimum": "maximum", "maximum": "minimum",
                            "greater_than": "less_than", "less_than": "greater_than"}
                emit(match, "positive-rail-voltage", relation, (positive,), unit)
                emit(match, "negative-rail-voltage", opposite.get(relation, relation), (negative,), unit)
                rail_spans.append(match.span())

        for match in _CHOICES.finditer(clause):
            if not re.search(r"/|\bor\b", match[0], re.I) and not re.search(
                r"\b(?:switch[- ]selectable|selectable|settings?|one of)\b", clause, re.I
            ):
                continue
            choices = [_amount(item["number"], item["unit"] or match["unit"])
                       for item in _CHOICE_VALUE.finditer(match[0])]
            if available(match) and len({unit for _, unit in choices}) == 1 and len({value for value, _ in choices}) > 1:
                unit = choices[0][1]
                emit(match, _subject(unit, clause, *match.span()), "alternatives", tuple(value for value, _ in choices), unit)

        for match in _RANGE.finditer(clause):
            if not available(match):
                continue
            lo, unit = _amount(match["lo"], match["lo_unit"] or match["unit"])
            hi, hi_unit = _amount(match["hi"], match["unit"])
            after = clause[match.end():].lstrip().casefold()
            # A-to-B conversion specifies an input and an output, not a range.
            before = clause[:match.start()]
            conversion = re.search(r"\bto\b|→", match[0], re.I) and (
                re.search(_CONVERTER, after[:55], re.I)
                or (re.search(r"\bfrom\s*$", before, re.I) and re.search(_CONVERTER, before, re.I))
            ) and not re.match(r"(?:input|output|range|supply)\b", after)
            if unit != hi_unit:
                continue
            if conversion and unit == "V":
                emit(match, "input-voltage", "equal", (lo,), unit)
                emit(match, "output-voltage", "equal", (hi,), unit)
            elif lo <= hi:
                emit(match, _subject(unit, clause, *match.span()), "range", (lo, hi), unit)

        bipolar_dc = rail_spans and _DC_CONVERSION.search(clause)
        for match in _SCALAR.finditer(clause):
            if not available(match):
                continue
            value, unit = _amount(match["number"], match["unit"])
            subject = _subject(unit, clause, *match.span())
            prefix, suffix = clause[:match.start()], clause[match.end():]
            if unit == "V" and bipolar_dc and any(
                re.fullmatch(r"\s*(?:dc\s+)?(?:input(?: supply)?\s+)?(?:to|into|→)\s*",
                             clause[match.end():start], re.I)
                or re.fullmatch(r"\s*(?:(?:dc\s+)?(?:output\s+)?(?:rails?|supply)\s+)?from\s+(?:an?\s+|the\s+)?",
                                clause[end:match.start()], re.I)
                for start, end in rail_spans
            ):
                subject = "input-voltage"
            if subject == "current" and re.search(r"\b(?:buck|boost|step[- ](?:down|up))\b", suffix[:32], re.I) and any(
                quantity.subject == "output-voltage" and quantity.source.start >= offset for quantity in quantities
            ):
                subject = "output-current"
            relation = _relation(prefix, suffix)
            if relation == "equal" and subject == "input-current" and _INPUT_CURRENT_CEILING.search(prefix):
                relation = "maximum"
            emit(match, subject, relation, (value,), unit)

        for match in _HEADER_GRID.finditer(clause):
            if available(match):
                rows, columns = map(int, match.groups())
                emit(match, "header-row", "equal", (rows,), "rows")
                emit(match, "header-column", "equal", (columns,), "columns")
                emit(match, "header-pin", "equal", (rows * columns,), "pins")
        for match in _CONTACT_COUNT.finditer(clause):
            if available(match):
                context = clause[match.end():match.end() + 28].casefold()
                prefix = "ffc-connector" if re.search(r"\b(?:fpc|ffc)\b", context) else "header" if "header" in context else "connector"
                emit(match, f"{prefix}-pin", "equal", (int(match[1]),), "pins")

        for match in re.finditer(r"\b([1-9][0-9]?)S(?=\s+(?:Li[- ]?ion\s+|LiPo\s+)?(?:battery|pack)\b)", clause, re.I):
            emit(match, "battery-series-cell", "equal", (int(match[1]),), "cells")

        for match in _CLASS_MATCH.finditer(clause):
            prefix = clause[:match.start()]
            if count := _COUNT.search(prefix):
                word = count["count"].casefold()
                # A zero-padded designator (e.g. an EIA case size) is not
                # independent evidence of a piece count. Preserve its spelling.
                if len(word) > 1 and word.startswith("0"):
                    continue
                value = int(word) if word.isdigit() else _CARDINAL[word]
                quantity_start = count.start() + offset
                quantities.append(RequirementQuantity(
                    subject=match.lastgroup.replace("_", "-"), unit="items", values=(value,),
                    relation=_relation(prefix[:count.start()], clause[match.end():]),
                    strength=_strength(prefix[:count.start()]),
                    source=_span(brief, quantity_start, offset + match.end()),
                ))
    return quantities


_SUBJECT_ALIASES = {
    "power-input-voltage": "input-voltage", "power-supply-voltage": "input-voltage",
    "maximum-input-current": "input-current", "input-current-limit": "input-current",
    "input-current-ceiling": "input-current", "total-input-current": "input-current",
    "continuous-output-current": "output-current", "maximum-output-current": "output-current",
    "switched-load-current": "load-current", "load-current-capability": "load-current",
    "switched-load-current-capability": "load-current", "load-current-capacity": "load-current",
    "dc-input-voltage": "input-voltage", "dc-input-rail-voltage": "input-voltage",
    "input-rail-voltage": "input-voltage", "nominal-input-voltage": "input-voltage",
    "positive-output-voltage": "positive-rail-voltage",
    "positive-output-rail-voltage": "positive-rail-voltage",
    "negative-output-voltage": "negative-rail-voltage",
    "negative-output-rail-voltage": "negative-rail-voltage",
    "board-outline-width": "board-width", "pcb-width": "board-width",
    "board-outline-height": "board-height", "pcb-height": "board-height",
    "pcb-diameter": "board-diameter", "outline-diameter": "board-diameter",
    "fpc-ffc-connector-pitch": "ffc-connector-pitch",
    "fpc-ffc-connector-contact": "ffc-connector-pin", "ffc-connector-contact": "ffc-connector-pin",
}
_GEOMETRY = {"board-width", "board-height", "board-diameter"}
_SENSITIVE = {
    "input-voltage", "output-voltage", "input-current", "output-current", "load-voltage", "load-current",
    "positive-rail-voltage", "negative-rail-voltage",
    "relay-contact-voltage", "relay-contact-current", "servo-supply-voltage", "servo-supply-current",
    "motor-supply-voltage", "motor-supply-current", "analog-input-voltage", "speaker-impedance",
}
_ADAPTER = TypeAdapter(RequirementObligation)


def _signed_rail_label_voltage(label: str) -> float | None:
    if match := _SIGNED_RAIL_LABEL.fullmatch(label.strip()):
        return _amount(re.sub(r"\s+", "", match["number"]), match["unit"])[0]
    return None


def _obligation_quantity(obligation):
    if obligation.kind == "quantity":
        return _role(obligation.subject), "minimum", (float(obligation.minimum),), "items"
    if obligation.kind != "quantitative":
        return None
    key = _role(obligation.quantity)
    key = key.removeprefix("dc-") if key.startswith(("dc-positive-", "dc-negative-")) else key
    subject = _SUBJECT_ALIASES.get(key, key)
    if (labeled_voltage := _signed_rail_label_voltage(obligation.quantity)) is not None and labeled_voltage:
        subject = "positive-rail-voltage" if labeled_voltage > 0 else "negative-rail-voltage"
    raw = (obligation.minimum, obligation.maximum) if obligation.relation == "range" else (obligation.value,)
    values = tuple(_amount(value, obligation.unit)[0] for value in raw)
    unit = _unit_scale(obligation.unit)[0]
    return subject, obligation.relation, values, unit


def _matches_quantity(row, relation, values, *, allow_choices=True, switched_load=False):
    return (
        row.values == values and (
            row.relation == relation or row.relation == "equal" and (
                relation == "minimum" or (switched_load and relation == "maximum")
            )
        )
        or allow_choices and relation == "equal" and row.relation == "alternatives" and values[0] in row.values
    )


def _bounds(relation, values):
    if relation in {"maximum", "less_than"}:
        return float("-inf"), values[0]
    if relation in {"minimum", "greater_than"}:
        return values[0], float("inf")
    return min(values), max(values)


def _clash(first, second):
    lo, hi = _bounds(second.relation, second.values)
    if first.relation == "alternatives":
        if second.relation == "alternatives":
            return set(first.values).isdisjoint(second.values)
        return not any(lo <= value <= hi and not (
            (value == lo and second.relation == "greater_than") or (value == hi and second.relation == "less_than")
        ) for value in first.values)
    if second.relation == "alternatives":
        return _clash(second, first)
    other_lo, other_hi = _bounds(first.relation, first.values)
    return (
        hi < other_lo or other_hi < lo
        or (hi == other_lo and (second.relation == "less_than" or first.relation == "greater_than"))
        or (other_hi == lo and (first.relation == "less_than" or second.relation == "greater_than"))
    )


def _decision(subject, reason, text, *spans, owner=None):
    key = subject if owner is None else f"{subject}.{owner}"
    return RequirementDecision(decision_id=f"intent.{key}", subject=subject, reason=reason,
                               text=text, sources=tuple(dict.fromkeys(span for span in spans if span)))


def _number_label(quantity):
    joiner = " or " if quantity.relation == "alternatives" else "–"
    return joiner.join(f"{value:g}" for value in quantity.values) + f" {quantity.unit}"


def _operating_facts(brief: str):
    facts = []
    for subject, options in {
        "motor-supply-source": {
            "board-input": r"(?:board input|battery|\d+(?:\.\d+)?\s*V (?:input|supply|screw[- ]terminal)) (?:also )?(?:supplies|feeds|powers) (?:the )?motor(?:s| power| drivers?)?\b|\bmotor(?:s| drivers?)? (?:powered|supplied) (?:directly )?(?:by|from) (?:the )?(?:board input|battery|\d+(?:\.\d+)?\s*V)",
            "separate": r"(?:separate|dedicated|external) motor (?:power|supply|rail)|\bmotor(?:s| drivers?)? (?:powered|supplied) (?:by|from) (?:a )?(?:separate|dedicated|external) (?:power )?(?:supply|rail)",
        },
        "field-supply-source": {
            "onboard": r"\b(?:onboard|on-board) isolated (?:DC[- ]DC|power supply|converter)|\b(?:generate|provide) (?:the )?isolated (?:field[- ]side )?(?:rail|power|supply) (?:onboard|on-board)",
            "external": r"\bexternal (?:isolated )?field[- ]side (?:isolated )?(?:\d+(?:\.\d+)?\s*V )?(?:rail|supply|power)|\bexternal isolated (?:rail|supply|power)|\bfield[- ]side (?:rail|power|supply) (?:is )?(?:externally supplied|provided externally)",
        },
        "radio-region": {
            "EU": r"\b(?:EU868|EU433|Europe(?:an Union)?|EU(?: region| market))\b",
            "US": r"\b(?:US915|FCC(?: region| rules)?|United States|US(?: region| market))\b",
            "AU": r"\b(?:AU915|Australia)\b",
            "AS923": r"\bAS923(?:-[1-4])?\b",
            "IN865": r"\bIN865\b",
        },
        "external-signal-power-off": {
            True: r"\b(?:external |analog )?(?:input|source|signal) (?:may|can|will) (?:remain |be )?(?:driv(?:e|en)|active|present) (?:while|when) (?:the )?board (?:is )?(?:off|unpowered)\b|\b(?:input|source|signal) (?:may|can|will) drive (?:an? |the )?(?:unpowered|powered[- ]off) board\b",
            False: r"\b(?:input|source|signal) (?:is )?(?:disconnected|absent|inactive) (?:while|when) (?:the )?board (?:is )?(?:off|unpowered)\b",
        },
    }.items():
        for value, pattern in options.items():
            for match in re.finditer(pattern, brief, re.I):
                if _NEGATION.search(brief[max(0, match.start() - 25):match.start()]):
                    continue
                facts.append(RequirementOperatingFact(subject=subject, value=value,
                    strength=_strength(brief[max(0, match.start() - 25):match.start()]),
                    source=_span(brief, *match.span())))
    return tuple(sorted(facts, key=lambda fact: fact.source.start))


def _missing_decisions(brief, quantities, facts):
    bound = {item.subject for item in (*quantities, *facts) if item.strength == "required"}
    rules = (
        (r"\b(?:speaker\s+crossover|(?:passive|two[- ]way)\b[^.;]*\bcrossover)\b",
         ("crossover-frequency", "What crossover frequency should the speaker network target?", {"crossover-frequency"}),
         ("speaker-impedance", "What nominal speaker impedance should the crossover be designed for?", {"speaker-impedance"})),
        (r"\b(?:PD|power delivery)\s+trigger\b",
         ("output-current", "What continuous output current is required at the selected USB-PD voltages?", {"output-current", "load-current"})),
        (r"\bisolated\b[^.;]*\b(?:RS[- ]?485|RS[- ]?422)\b|\b(?:RS[- ]?485|RS[- ]?422)\b[^.;]*\b(?:galvanic(?:ally)? isolat|isolated)\b",
         ("field-supply-source", "Should the isolated field-side supply be provided externally or generated on the board?", {"field-supply-source"})),
        (r"\bLoRa\b",
          ("radio-region", "In which country or regulatory region will the LoRa device operate?", {"radio-region"})),
        (r"\bhigh[- ]side\b[^.;]*\b(?:load switch|MOSFET)\b",
         ("load-voltage", "What is the DC supply voltage or range for the switched load?", {"load-voltage", "input-voltage"})),
        (r"\b(?:dual[- ]rail|split[- ]rail)\s+(?:power )?supply\b",
         ("output-current", "What maximum output current is required on each supply rail?", {"output-current", "load-current"})),
        (r"\brelay\s+(?:board|module|outputs?)\b",
         ("relay-contact-voltage", "What maximum voltage must each relay contact switch?", {"relay-contact-voltage", "load-voltage"}),
         ("relay-contact-current", "What maximum current must each relay contact switch?", {"relay-contact-current", "load-current"})),
        (r"\bservo\b[^.;]*\b(?:driver|controller|headers?)\b",
         ("servo-supply-voltage", "What voltage or range should the servo power rail accept?", {"servo-supply-voltage"})),
        (r"\b(?:stepper motor \w+|motor drivers?)\b[^.;]*\b(?:supply|battery|power input|\d+\s*V screw terminal)\b|\b(?:battery|power input)\b[^.;]*\bmotor drivers?\b",
         ("motor-supply-source", "Should the motor driver use the stated board power input or a separate motor supply?", {"motor-supply-source"})),
    )
    for trigger, *decisions in rules:
        match = re.search(trigger, brief, re.I)
        if match is None:
            continue
        for subject, text, alternatives in decisions:
            if not alternatives & bound:
                yield _decision(subject, "missing", text, _span(brief, *match.span()))
    # An onboard RC envelope cannot be applied to an unknown cable. Rebuild
    # this decision from user evidence, never an interpreter's proposed answer.
    for offset, clause in _clauses(brief):
        remote = re.search(r"\b(?:off[- ]?board|remote|cabled)\b", clause, re.I)
        if not remote or not re.search(r"\bi[²2]c\b", clause, re.I) or _NEGATION.search(clause[:remote.start()]):
            continue
        limits = (r"\b\d+(?:\.\d+)?\s*(?:mm|cm|m|meters?|metres?)\b",
                  r"\b\d+(?:\.\d+)?\s*(?:pF|nF)\b",
                  r"\b(?:inside|outside|internal|external|enclosed|exposed|indoor|outdoor)\b")
        if not all(re.search(pattern, brief, re.I) for pattern in limits):
            yield _decision("i2c-cable-loading", "missing",
                            "What are the maximum I2C cable length and capacitance, and will it run outside the enclosure?",
                            _span(brief, offset + remote.start(), offset + remote.end()))
        break
    if (match := re.search(r"\bLoRa\b[^.;]*\bscrew[- ]terminal sensor input\b", brief, re.I)) and not re.search(
        r"\b(?:analog|digital|contact closure|4\s*[-–]\s*20\s*mA|[01]\s*[-–]\s*10\s*V|I2C|SPI|RS[- ]?485|thermocouple)\b",
        brief, re.I,
    ):
        yield _decision("sensor-input-signal", "missing", "What sensor signal should the screw-terminal input accept?",
                        _span(brief, *match.span()))
    if (match := re.search(r"\baudio\b[^.;]*\bjacks\b[^.;]*\bbuffer\b", brief, re.I)) and any(
        row.subject == "audio-jack-3-5mm" and row.values[0] > 2 for row in quantities
    ) and not re.search(r"\b(?:input jacks?|output jacks?|jacks? (?:are |as )?(?:inputs?|outputs?)|"
                        r"(?:one|two|three|four|\d+) (?:stereo |mono )?(?:inputs?|outputs?))\b", brief, re.I):
        yield _decision("audio-jack-assignment", "missing", "Which of the audio jacks are inputs and which are outputs?",
                        _span(brief, *match.span()))


def _switched_load_current(brief, rows):
    # The switched branch and its load carry the same current. Require
    # that the load was actually described as driven by this switch.
    for offset, clause in _clauses(brief):
        switch = _HIGH_SIDE.search(clause)
        if not switch or _NEGATION.search(clause[:switch.start()]):
            continue
        for q in rows:
            if not offset + switch.end() <= q.source.start < offset + len(clause):
                continue
            link = clause[switch.end():q.source.start - offset]
            if not re.search(r"\band\b", link, re.I) and re.search(
                r"\b(?:for|driv(?:e|es|ing)|power(?:s|ing))\s+(?:(?:an?|the)\s+)?$", link, re.I,
            ):
                return True
    return False


def _bipolar_transfer(brief, explicit):
    """Find an explicitly directed DC conversion with all three voltage roles."""
    roles = ("input-voltage", "positive-rail-voltage", "negative-rail-voltage")
    ports = []
    for role in roles:
        rows = explicit.get((role, "V"), ())
        if len({(q.relation, q.values) for q in rows}) != 1 or rows[0].relation != "equal":
            return None
        ports.append(rows[0])
    source, positive, negative = ports
    if not source.values[0] > 0 or not negative.values[0] < 0 < positive.values[0]:
        return None
    for offset, clause in _clauses(brief):
        if not all(offset <= q.source.start < offset + len(clause) for q in ports):
            continue
        converter = _DC_CONVERSION.search(clause)
        if not converter or _strength(clause[:converter.start()]) != "required":
            continue
        output_start = min(positive.source.start, negative.source.start) - offset
        output_end = max(positive.source.end, negative.source.end) - offset
        if source.source.end <= output_start + offset:
            directed = re.search(r"\b(?:to|into)\b|→", clause[source.source.end - offset:output_start], re.I)
        else:
            directed = re.search(r"\bfrom\b", clause[output_end:source.source.start - offset], re.I)
        if directed:
            return ports
    return None


def _rating_conflicts(parts, quantities, brief):
    for part in parts:
        if part.kind not in {"exact_order", "device", "family"} or part.strength != "required" or part.source is None:
            continue
        order = reviewed_identity_for_order_code(part.identity)
        records = [_inventory().get(order)] if part.kind == "exact_order" else [
            _inventory().get(key) for key in accepted_part_identities(part.identity) or (order,)
        ]
        if not records or any(record is None or "vin_min_v" not in record.operating_limits or
                              "vin_max_v" not in record.operating_limits for record in records):
            continue
        for quantity in quantities:
            if quantity.subject not in {"input-voltage", "regulator-input-voltage"} or quantity.strength != "required":
                continue
            # Do not attach a board supply rating to an arbitrary IC. Require
            # that the named converter and supply belong to one local claim.
            same_clause = any(base <= part.source.start < base + len(clause) and
                              base <= quantity.source.start < base + len(clause) and
                              re.search(r"\b(?:buck|boost|converter|regulator|vin)\b", clause, re.I)
                              for base, clause in _clauses(brief))
            if not same_clause:
                continue
            lo, hi = _bounds(quantity.relation, quantity.values)
            if quantity.relation in {"minimum", "maximum", "greater_than", "less_than"}:
                # A one-sided constraint is not a demand to span an infinite domain.
                # The downstream electrical envelope must still be selected and proven.
                continue
            envelopes = [(item.operating_limits["vin_min_v"], item.operating_limits["vin_max_v"]) for item in records]
            if all(lo < minimum or hi > maximum for minimum, maximum in envelopes):
                yield _decision("regulator-input-voltage", "contradiction",
                    f"The stated {_number_label(quantity)} input is outside the reviewed operating range for {part.name}. Should the input requirement or the specified part change?",
                    part.source, quantity.source)


def source_operands(brief: str) -> dict[str, dict]:
    """Index only projectable hard facts, before asking for an interpretation.

    An occurrence does not establish board membership. The interpreter selects
    operands; it may not edit their dimensions, parts or comparison direction.
    Re-scan the original brief at commit for provenance and contradiction checks.
    """
    parts, exclusions, _ = _parts(IntentSlot(goal=brief), brief)
    excluded = {row.subject for row in exclusions}
    operands = {}
    for part in parts:
        # An untyped noun may denote external equipment. Only offer a selector
        # for an identified device; keep its placement an explicit choice.
        if (part.kind == "physical_class" or part.strength != "required" or not part.source or not part.physical_class
                or part.identity in excluded or part.physical_class in excluded):
            continue
        row = dict(kind="physical", component_class=part.physical_class)
        operands[f"p{part.source.start}"] = {"text": part.source.text, "row": row}
    for index, q in enumerate(_brief_quantities(brief)):
        if (q.strength != "required" or not q.source
                or q.relation not in {"equal", "minimum", "maximum", "range"}):
            continue
        limits = (dict(minimum=q.values[0], maximum=q.values[1]) if q.relation == "range"
                  else dict(value=q.values[0]))
        row = dict(kind="quantitative", quantity=q.subject.replace("-", " "),
                   unit=q.unit, relation=q.relation, **limits)
        operands[f"q{index}"] = {"text": q.source.text, "row": row}
    return operands


def canonicalize_intent(source: IntentSlot, brief: str) -> IntentSlot:
    """Normalize provable facts; keep exact orders and persisted obligation IDs intact.

    Legacy/provider rows are an interpretation, never independent evidence about
    a numeric operating point. Missing facts stay missing. An ambiguity about
    circuit topology or a default's safety is not resolved by this pass.
    """
    parts, exclusions, names = _parts(source, brief)
    quantities = _brief_quantities(brief)
    facts = _operating_facts(brief)
    unknowns = {item.decision_id: item for item in _missing_decisions(brief, quantities, facts)}
    contradictions = {}
    explicit = defaultdict(list)
    preferred = defaultdict(list)
    for quantity in quantities:
        (explicit if quantity.strength == "required" else preferred)[quantity.subject, quantity.unit].append(quantity)
    loads = explicit.get(("load-current", "A"))
    switched_load = (loads and not (explicit.get(("output-current", "A")) or preferred.get(("output-current", "A")))
                     and _switched_load_current(brief, loads))

    # A connector rating is not an input direction. On a motor controller
    # with a single unnamed terminal rail, expose the choice of using it as
    # the dedicated motor supply. Do not promote a proposal to source evidence.
    terminal = explicit.get(("terminal-voltage", "V"), ())
    motor_entry = (
        len(terminal) == 1 and terminal[0].relation == "equal" and 0 < terminal[0].values[0] <= 24
        and "intent.motor-supply-source" in unknowns
        and sum(q.unit == "V" for q in quantities) == 1
        and not re.search(r"\b(?:output|rated|max(?:imum)?|limit|AC|signal|battery|not|without)\b", brief, re.I)
        and sum(o.kind == "physical" and _role(o.component_class) == "screw-terminal" for o in source.obligations) == 1
    )
    if motor_entry:
        item = _decision("terminal-supply-role", "missing",
            f"Should the {_number_label(terminal[0])} screw terminal feed the motor supply?", terminal[0].source)
        unknowns[item.decision_id] = item
    # A controller and Type-C socket do not establish a USB data path
    # or a board supply. Require a role before requesting a topology.
    usb = re.search(r"\bUSB[- ]?(?:type[- ]?)?C\b", brief, re.I)
    if usb and any(row.kind == "physical" and _role(row.component_class) == "microcontroller"
                   for row in source.obligations) and not _NEGATION.search(
                       brief[max(0, usb.start()-25):usb.start()]
                   ) and not re.search(
        r"\b(?:USB[- ]?(?:type[- ]?)?C|Type[- ]C|USB)\b(?:[- ](?:port|connector|receptacle))?"
        r"(?: (?:is|provides?|for|to|must|also|carry|supply|both|board|the)){0,4}[- :]+"
        r"(?:power(?:ed|s)?(?! LED)|charging|supply|host|device|sink|source|data|programming|serial|PD|VBUS|breakout|debug)\b"
        r"|\b(?:power(?:ed)?|charging|data|programming|programmable|flash|debug)\s+(?:only\s+)?"
        r"(?:over|via|using|from|through|by)\s+(?:the\s+)?USB"
        r"|(?:^|\n)\s*(?:both\s+)?(?:power[- ]only|data[- ]only|power and data|data and power)\b",
        brief, re.I,
    ):
        item = _decision("usb-role", "missing",
            "Should USB-C supply power only, carry data only, provide both, or serve another role?",
            _span(brief, *usb.span()))
        unknowns[item.decision_id] = item

    # The number of emitters alone cannot establish the peak or average
    # battery drain. An approved pulse profile can supply this decision.
    emitters = [part for part in parts if part.strength == "required"
                and part.physical_class in {"led", "led-0805", "warm-white-led"}]
    cell = re.search(r"\b(?:CR\d{4}|coin[- ]cell)\b", brief, re.I)
    if cell and emitters and not _NEGATION.search(brief[max(0, cell.start()-25):cell.start()]) and not re.search(
        r"\b(?:continuously|continuous (?:illumination|light|operation|LEDs?)|steady[- ]on|always[- ]on|"
        r"one at a time|flashing|flash intermittently|blink(?:ing)?|pulsed LEDs?|intermittent(?:ly)?|"
        r"externally powered LEDs?)\b|\d+\s*%\s*duty|\bLEDs?\s+(?:are\s+)?(?:powered|supplied)\s+"
        r"(?:by|from)\s+(?:an? )?(?:external|separate|USB)", brief, re.I,
    ):
        item = _decision("emitter-duty", "missing",
            "Must the LEDs run continuously, or can they flash intermittently? "
            "If they use a separate supply rather than the coin cell, specify it.",
            _span(brief, *cell.span()), emitters[0].source)
        unknowns[item.decision_id] = item

    # Keep all measurements in evidence, but do not compare two as a single
    # output when their matching typed claims belong to disjoint deliveries.
    delivery_ids = {
        identifier: service.owner
        for service in source.services if service.voltage_id is not None
        for identifier in (service.voltage_id, service.current_id)
    }
    scoped_claims = defaultdict(list)
    for obligation in source.obligations:
        if obligation.original_obligation_id in delivery_ids:
            subject, relation, values, unit = _obligation_quantity(obligation)
            scoped_claims[subject, unit].append((delivery_ids[obligation.original_obligation_id], relation, values))

    # Compare like quantities only, not numbers from different electrical roles
    # or unnamed components. Equality for switch selections is not a single setpoint.
    for (subject, unit), rows in explicit.items():
        if len(rows) < 2 or unit == "items" or subject in {
            "length", "voltage", "terminal-voltage", "current", "resistance", "frequency", "pitch",
            "object-width", "object-height", "package-width", "package-height",
        }:
            continue
        claims = scoped_claims.get((subject, unit), ())
        owners = {
            row: {owner for owner, relation, values in claims
                  if _matches_quantity(row, relation, values, allow_choices=False)}
            for row in rows
        } if claims else {}
        for first, second in combinations(rows, 2):
            if owners.get(first) and owners.get(second) and owners[first].isdisjoint(owners[second]):
                continue
            if _clash(first, second):
                label = subject.replace("-", " ")
                item = _decision(subject, "contradiction",
                    f"The brief gives conflicting {label} requirements ({_number_label(first)} and {_number_label(second)}). Which should apply?",
                    first.source, second.source)
                contradictions.setdefault(item.decision_id, item)

    for first, second in combinations(facts, 2):
        if first.subject == second.subject and first.value != second.value and first.strength == second.strength == "required" and first.subject != "radio-region":
            label = first.subject.replace("-", " ")
            item = _decision(first.subject, "contradiction", f"The brief gives conflicting instructions for {label}. Which should apply?", first.source, second.source)
            contradictions.setdefault(item.decision_id, item)

    for item in _rating_conflicts(parts, quantities, brief):
        contradictions.setdefault(item.decision_id, item)

    source_drive = next((row.may_drive_unpowered for row in source.obligations
                         if row.kind == "external_analog_source" and row.may_drive_unpowered is not None), None)
    if source_drive is not None:
        subject = "external-signal-power-off"
        backed = [fact for fact in facts if fact.subject == subject and fact.strength == "required"]
        if not backed:
            facts += (RequirementOperatingFact(subject=subject, value=source_drive, strength="inferred"),)
            if brief.strip():
                item = _decision(subject, "unsafe_inference",
                    "Can the external signal remain connected and active while the board is unpowered?")
                unknowns.setdefault(item.decision_id, item)
        elif all(fact.value != source_drive for fact in backed):
            item = _decision(subject, "contradiction",
                "The brief and the interpreted requirement disagree on whether the external signal can drive an unpowered board. Which condition must the design support?",
                *(fact.source for fact in backed))
            contradictions.setdefault(item.decision_id, item)

    for exclusion in exclusions:
        if exclusion.strength != "required":
            continue
        for part in parts:
            if part.strength != "required":
                continue
            if exclusion.kind == "identity":
                conflict = reviewed_identity_for_order_code(part.identity) == reviewed_identity_for_order_code(exclusion.subject)
            else:
                conflict = part.physical_class == exclusion.subject
            if conflict:
                item = _decision(f"exclude-{exclusion.subject}", "contradiction",
                    f"The brief both asks for {part.name} and excludes {exclusion.subject.replace('-', ' ')}. Which requirement should apply?",
                    exclusion.source, part.source)
                contradictions.setdefault(item.decision_id, item)
                break

    # A single unambiguous package applies to its quantity as well as
    # the part class. Never assign the package of one LED bank to another.
    led_package = len(emitters) == 1 and emitters[0].physical_class == "led-0805" and not any(
        row.kind == "physical" and "led" in _role(row.component_class).split("-")
        and _role(row.component_class) not in {"led", "led-0805"} for row in source.obligations
    )
    # A separately supplied cell cannot be a placed part. Bind its board
    # interface only when the user actually specified the mate.
    sources = [row for row in source.obligations
               if cell and row.kind == "physical" and off_board_source_class(row.component_class)]
    cell_holder = re.search(r"\b(?:CR\d{4}|coin[- ]cell)(?:\s+coin[- ]cell)?\s+holder\b", brief, re.I)
    if cell_holder and _NEGATION.search(brief[max(0, cell_holder.start()-25):cell_holder.start()]):
        cell_holder = None
    # An explicitly named connector standard is more precise than a generic
    # interpretation, but cannot subsume a separate generic header request.
    qwiic_header = (
        bool(re.search(r"\bqwiic[- ]header\b", brief, re.I))
        and len(re.findall(r"\bheaders?\b", brief, re.I)) == 1
        and not re.search(r"\b(?:no|without|not|optional|instead of)\b[^,.;]*\bqwiic\b", brief, re.I)
        and sum(row.kind == "physical" and "header" in class_key(row.component_class)
                for row in source.obligations) == 1
    )
    # A typed actuator channel count or explicit PWM interface preserves the
    # role independently of the header. Never merge separate header banks.
    servo_bank = (
        any((row.kind == "external_interface" and row.protocol == "servo-pwm")
            or (row.kind == "quantitative" and class_key(row.quantity) in {"servo-channel", "servo-driver-channel"}
                and row.relation == "equal" and class_key(row.unit) == "channel")
            for row in source.obligations)
        and any(row.kind == "physical" and class_key(row.component_class) == "servo-header"
                for row in source.obligations)
        and not any(row.kind == "physical" and "header" in class_key(row.component_class)
                    and class_key(row.component_class) != "servo-header" for row in source.obligations)
    )
    # A device name used as a component class is still retained as an order
    # constraint. Resolve its role only from required, span-backed evidence.
    requested = {n.casefold() for n in names}
    device_roles = {class_key(p.name): p.physical_class for p in parts if p.source
                    and p.strength == "required" and p.kind in {"device", "exact_order"}
                    and p.physical_class and p.name.casefold() in requested}
    # Keep a service's exact reviewed class when it already names a physical
    # feature. Widening it to the family also detaches its quantity subject.
    service_owners = {service.owner for service in source.services}
    # Only narrow a generic transceiver if a single explicit reviewed
    # transceiver module is named. Never reinterpret a bare RF chip as a module.
    radio_module = (
        any(part.kind in {"device", "exact_order"} and part.strength == "required" and part.source
            and part.physical_class in canonical_physical_features("radio-module")
            and re.match(r"\s+module\b", brief[part.source.end:], re.I) for part in parts)
        and sum(o.kind == "physical" and "module" in class_key(o.component_class).split("-")
                for o in source.obligations) == 1
        and not re.search(r"\b(?:other|second|another|additional|separate|without|no)\b[^.;]*\bmodule\b", brief, re.I)
    )
    packages = re.findall(r"\b(QFN|LQFP)[- ]?(\d{1,4})\b", brief, re.I)
    package_subjects = {"package-pin", "package-pin-count"}
    if len(packages) == 1:
        qualifiers = {packages[0][0].casefold()}
        qualifiers.update(key for key, role in device_roles.items() if role == "microcontroller")
        package_subjects.update(f"{key}-package-{unit}" for key in qualifiers for unit in ("pin", "pin-count"))
    obligations = []
    for obligation in source.obligations:
        if obligation.kind == "physical":
            retyped = non_part_obligation_row(obligation.model_dump())
            key = _role(obligation.component_class)
            if retyped is not None:
                obligation = _ADAPTER.validate_python(retyped)
            elif cell and len(sources) == 1 and obligation is sources[0] and key in {
                "battery", "cell", "coin-cell", "coin-cell-battery", cell.group().casefold(),
                f"{cell.group().casefold()}-battery",
            }:
                if cell_holder and not any(row.kind == "physical" and _role(row.component_class) == "coin-cell-holder"
                                           for row in source.obligations):
                    obligation = obligation.model_copy(update={"component_class": "coin-cell-holder"})
                elif not cell_holder and not re.search(r"\b(?:connector|leads?|cable|solder tabs?)\b", brief, re.I):
                    item = _decision("cell-interface", "missing",
                        "How should the coin cell connect to the board: an onboard coin-cell holder, "
                        "a wired connection, or a specified connector?", _span(brief, *cell.span()))
                    unknowns[item.decision_id] = item
            elif radio_module and key == "rf-transceiver-module":
                obligation = obligation.model_copy(update={"component_class": "radio-module"})
            elif key in device_roles and device_roles[key] != key:
                record = _inventory().get(key)
                if (obligation.original_obligation_id not in service_owners
                        or not record or key not in record.physical_features):
                    obligation = obligation.model_copy(update={"component_class": device_roles[key]})
            elif qwiic_header and key == "pin-header":
                obligation = obligation.model_copy(update={"component_class": "qwiic-connector"})
            elif servo_bank and key == "servo-header":
                obligation = obligation.model_copy(update={"component_class": "pin-header"})
            elif key == "led" and led_package:
                obligation = obligation.model_copy(update={"component_class": "led-0805"})
            elif key in _ROLE.values() and key != obligation.component_class:
                obligation = obligation.model_copy(update={"component_class": key})
            elif key == "usb-c-connector" and any(
                part.physical_class == "usb-c-receptacle" and part.strength == "required" for part in parts
            ) and not any(part.physical_class in {"usb-c-connector", "usb-c-plug"} for part in parts):
                obligation = obligation.model_copy(update={"component_class": "usb-c-receptacle"})
        elif (obligation.kind == "quantitative" and len(packages) == 1
              and class_key(obligation.quantity) in package_subjects
              and obligation.relation == "equal" and obligation.value == int(packages[0][1])):
            obligation = obligation.model_copy(update={"quantity": "-".join(packages[0]) + " package pins"})
        elif obligation.kind in {"quantity", "negative"}:
            field = "subject" if obligation.kind == "quantity" else "absent_class"
            value = getattr(obligation, field)
            key = _role(value)
            if obligation.kind == "quantity" and radio_module and key == "rf-transceiver-module":
                obligation = obligation.model_copy(update={field: "radio-module"})
            elif obligation.kind == "quantity" and qwiic_header and key == "pin-header":
                obligation = obligation.model_copy(update={field: "qwiic-connector"})
            elif obligation.kind == "quantity" and servo_bank and key == "servo-header":
                obligation = obligation.model_copy(update={field: "pin-header"})
            elif obligation.kind == "quantity" and key == "led" and led_package:
                obligation = obligation.model_copy(update={field: "led-0805"})
            elif key in _ROLE.values() and key != value:
                obligation = obligation.model_copy(update={field: key})
        elif (obligation.kind == "external_interface" and obligation.protocol == "usb"
              and len(re.findall(r"\busb\b", brief, re.I)) == 1
              and re.search(r"\busb[- ](?:type[- ])?c\b", brief, re.I)
              and not re.search(r"\b(?:host|PD|OTG|data|charging|power[- ]only|superspeed)\b", brief, re.I)
              and sum(row.kind == "physical" and class_key(row.component_class).startswith("usb-")
                      for row in source.obligations) == 1
              and any(row.kind == "physical" and class_key(row.component_class) in {"usb-c-connector", "usb-c-receptacle"}
                      for row in source.obligations)):
            obligation = obligation.model_copy(update={"protocol": "usb-c"})
        elif (obligation.kind == "external_interface" and obligation.protocol in {"i2c-qwiic", "qwiic-i2c"}
              and any(o.kind == "physical" and class_key(o.component_class) in {"qwiic-connector", "qwiic-header"}
                      for o in source.obligations)
              and re.search(r"\bqwiic\b", brief, re.I)):
            obligation = obligation.model_copy(update={"protocol": "i2c"})
        elif (obligation.kind == "external_interface" and obligation.protocol in {
                "stepper-motor-power-output", "stepper-motor-phase-output"}
              and re.search(r"\bstepper[- ]motor\b", brief, re.I)):
            obligation = obligation.model_copy(update={"protocol": "stepper-motor-output"})
        elif obligation.kind == "external_interface" and obligation.protocol in {
            "constant-current-power-led-output", "constant-current-led-power-output",
        }:
            # "Power LED" describes the load, not a different contact protocol.
            # Require independent evidence for the load type before canonicalizing.
            if re.search(r"\bpower[- ]led\b", brief, re.I):
                obligation = obligation.model_copy(update={"protocol": "constant-current-led-output"})
        if obligation.kind == "negative" and not any(row.subject == _role(obligation.absent_class) for row in exclusions):
            exclusions += (RequirementExclusion(subject=_role(obligation.absent_class), kind="physical_class", strength="inferred"),)

        if observed := _obligation_quantity(obligation):
            subject, relation, values, unit = observed
            delivery = delivery_ids.get(obligation.original_obligation_id)
            if (not delivery and switched_load and unit == "A" and obligation.kind == "quantitative"
                    and class_key(obligation.quantity) in {"output-current", "maximum-output-current"}):
                subject = "load-current"
                obligation = obligation.model_copy(update={"quantity": "load current"})
            matches = explicit.get((subject, unit), ())
            compatible = any(_matches_quantity(
                row, relation, values, allow_choices=not delivery,
                switched_load=not delivery and subject == "load-current" and switched_load,
            ) for row in matches)
            if not compatible:
                interpreted = RequirementQuantity(subject=subject, relation=relation, values=values,
                                                   unit=unit, strength="inferred")
                quantities.append(interpreted)
                disagrees = (
                    matches and len({(row.relation, row.values) for row in matches}) == 1
                    and _clash(matches[0], interpreted)
                )
                if delivery and brief.strip():
                    label = subject.replace("-", " ")
                    if disagrees:
                        item = _decision(subject, "contradiction",
                            f"The brief states {_number_label(matches[0])} for {label}, but delivery "
                            f"{delivery} claims {_number_label(interpreted)}. Which limit should apply?",
                            *(row.source for row in matches), owner=delivery)
                        contradictions.setdefault(item.decision_id, item)
                    else:
                        item = _decision(subject, "unsafe_inference",
                            f"What {label} should delivery {delivery} support? "
                            f"The brief does not establish the interpreted limit of {_number_label(interpreted)}.",
                            *(row.source for row in matches), owner=delivery)
                        unknowns.setdefault(item.decision_id, item)
                elif disagrees:
                    label = subject.replace("-", " ")
                    item = _decision(subject, "contradiction",
                        f"The brief states {_number_label(matches[0])} for {label}, but the interpreted requirement is {_number_label(interpreted)}. Which requirement should apply?",
                        matches[0].source)
                    contradictions.setdefault(item.decision_id, item)
                if not delivery and brief.strip() and not matches and not preferred.get((subject, unit)) and subject in _SENSITIVE and (
                    subject != "output-current" or not re.search(r"\bper[- ]port current limit", brief, re.I)
                ):
                    label = subject.replace("-", " ")
                    if (motor_entry and subject in {"input-voltage", "motor-supply-voltage"}
                            and relation == "equal" and unit == "V" and values == terminal[0].values):
                        item = unknowns["intent.terminal-supply-role"]
                    else:
                        item = _decision(subject, "unsafe_inference",
                            f"What {label} should the design support? The interpreted value was not established by the brief.")
                    unknowns.setdefault(item.decision_id, item)
        obligations.append(obligation)

    ids = {row.original_obligation_id for row in obligations}

    def new_id(subject):
        base = f"brief-{subject}"[:58]
        candidate = base
        counter = 2
        while candidate in ids:
            candidate = f"{base}-{counter}"
            counter += 1
        ids.add(candidate)
        return candidate

    # Project an explicit dimension even if the interpreter kept only the
    # connector. Do not attribute a pitch to several unrelated banks.
    pitches = explicit.get(("header-pitch", "mm"), ())
    if (len(pitches) == 1 and pitches[0].relation == "equal"
            and sum(row.kind == "physical" and "header" in class_key(row.component_class)
                    for row in obligations) == 1
            and any(row.kind == "physical" and class_key(row.component_class) == "pin-header"
                    for row in obligations)
            and not any(row.kind == "quantitative" and "pitch" in class_key(row.quantity)
                        and "header" in class_key(row.quantity) for row in obligations)):
        obligations.append(QuantitativeObligation(
            kind="quantitative", original_obligation_id=new_id("header-pitch"), quantity="header pitch",
            relation="equal", value=pitches[0].values[0], unit="mm",
        ))

    # Restore a stated inlet omitted by the interpreter, without guessing
    # receptacle gender, PD negotiation or an available source current.
    type_c_input = (
        re.search(r"\busb[- ](?:type[- ])?c (?:power )?input\b", brief, re.I)
        and not re.search(r"\b(?:no usb|not|without|data[- ]only|alternate input|battery|cable|pigtail)\b", brief, re.I)
    )

    # Resolve an underspecified transfer domain only against a unique
    # independently stated inlet. Connector presence alone cannot fix direction.
    transfers = [row for row in obligations if row.kind == "conversion"]
    physical = [row.component_class for row in obligations if row.kind == "physical"]
    if (type_c_input and len(transfers) == 1 and transfers[0].input_kind == "DC power"
            and (physical in (["usb-c-connector"], ["usb-c-receptacle"]) or
                 (not physical and any(row.kind == "external_interface" and row.protocol == "usb-c"
                                       for row in obligations)))
            and sum(p.kind == "interface" and p.identity == "usb-c" for p in parts) == 1
            and not any(q.unit == "V" for q in quantities)
            and not any(p.physical_class and ("connector" in p.physical_class or "terminal" in p.physical_class)
                        and not p.physical_class.startswith("usb-") for p in parts)
            and all(fact.protocol == "usb-c" or fact.protocol.endswith("-output")
                    for fact in obligations if fact.kind == "external_interface")):
        index = obligations.index(transfers[0])
        obligations[index] = transfers[0].model_copy(update={"input_kind": "USB-C input power"})

    # The typed output establishes regulation, not the input source. Require
    # explicit input wording as well; a receptacle alone could carry data.
    if (not any(row.kind == "conversion" for row in obligations)
            and any((row.kind == "external_interface" and row.protocol == "constant-current-led-output")
                    or (row.kind == "quantitative" and class_key(row.quantity) in {
                        "led-current", "led-drive-current", "output-current",
                    }
                        and row.relation == "equal" and row.unit in {"A", "mA"})
                    for row in obligations)
            and type_c_input
            and re.search(r"\bconstant[- ]current (?:driver|drive) for (?:a single|one) (?:power )?led\b",
                          brief, re.I)):
        obligations.append(ConversionObligation(
            kind="conversion", original_obligation_id=new_id("current-regulation"),
            input_kind="USB-C input power", output_kind="LED drive current",
            behavior="Provide constant current for one LED",
        ))

    if (type_c_input and any(row.kind == "conversion" and class_key(row.input_kind) in {
            "usb-c-power", "usb-c-input-power", "usb-c-dc-power",
    } for row in obligations) and not any(
        (row.kind == "physical" and class_key(row.component_class).startswith("usb-"))
        or (row.kind == "negative" and "usb" in class_key(row.absent_class))
        for row in obligations
    )):
        obligations.append(PhysicalObligation(kind="physical", original_obligation_id=new_id("type-c-inlet"),
                                             component_class="usb-c-connector"))

    # Preserve an explicit switching function when interpretation retained the
    # transistor, but omitted the conversion. A transistor alone is not a switch.
    if (not any(row.kind == "conversion" for row in obligations)
            and any(row.kind == "physical" and row.component_class == "p-channel-mosfet" for row in obligations)
            and re.search(r"\bhigh[- ]side (?:load )?switch\b", brief, re.I)
            and re.search(r"\blogic[- ]controlled p[- ]channel mosfet\b", brief, re.I)
            and not re.search(r"\b(?:not|without|no|low[- ]side|PWM|inductive|motor)\b", brief, re.I)):
        obligations.append(ConversionObligation(
            kind="conversion", original_obligation_id=new_id("switching"),
            input_kind="logic control", output_kind="switched load power",
            behavior="Logic-controlled P-channel MOSFET high-side switching",
        ))

    if any(
        row.kind == "conversion" and (
            _DC_CONVERSION.search(row.behavior)
            or _SIGNED_RAILS.search(row.output_kind)
            or _SYMMETRIC_RAILS.search(row.output_kind)
        )
        for row in obligations
    ) and (ports := _bipolar_transfer(brief, explicit)):
        occupied = {quantity[0] for row in obligations if (quantity := _obligation_quantity(row))}
        # Keep existing interpretations (including disagreements) and their
        # identities. Fill only an omitted port from its own required span.
        for port in ports:
            if port.subject not in occupied:
                obligations.append(QuantitativeObligation(
                    kind="quantitative", original_obligation_id=new_id(port.subject),
                    quantity=port.subject.replace("-", " "), relation="equal",
                    value=port.values[0], unit=port.unit,
                ))

    # Preserve hard geometry and clear physical exclusions for consumers of
    # ordinary obligation rows, too. Other evidence adds no unreviewed demand.
    for subject in sorted(_GEOMETRY):
        rows = explicit.get((subject, "mm"), ())
        if len({(row.relation, row.values) for row in rows}) != 1 or any(
            row.kind == "quantitative" and _obligation_quantity(row)[0] == subject for row in obligations
        ):
            continue
        row = rows[0]
        if row.relation in {"alternatives", "less_than", "greater_than"}:
            continue
        limits = {"minimum": row.values[0], "maximum": row.values[1]} if row.relation == "range" else {"value": row.values[0]}
        obligations.append(QuantitativeObligation(kind="quantitative", original_obligation_id=new_id(subject),
            quantity=subject.replace("-", " "), relation=row.relation, unit="mm", **limits))
    for exclusion in exclusions:
        if exclusion.kind == "physical_class" and exclusion.strength == "required" and not any(
            row.kind == "negative" and _role(row.absent_class) == exclusion.subject for row in obligations
        ):
            obligations.append(NegativeObligation(kind="negative", original_obligation_id=new_id(f"no-{exclusion.subject}"),
                                                  absent_class=exclusion.subject))

    shape = source.form_factor or extract_form_factor(brief)
    evidence = RequirementEvidence(
        parts=parts, quantities=tuple(sorted(dict.fromkeys(quantities), key=lambda row: row.source.start if row.source else len(brief))),
        exclusions=exclusions, operating_facts=facts,
        unknowns=tuple(item for key, item in unknowns.items() if key not in contradictions),
        contradictions=tuple(contradictions.values()),
    )
    return source.model_copy(update={"named_parts": names, "obligations": obligations, "form_factor": shape, "evidence": evidence})


def requirement_questions(source: IntentSlot, brief: str) -> list[Question]:
    """Ask each unresolved material decision once, before any design choice."""
    evidence = canonicalize_intent(source, brief).evidence
    assert evidence is not None
    return [Question(stage="intent", decision_id=item.decision_id, text=item.text, blocking=True)
            for item in (*evidence.contradictions, *evidence.unknowns)]
