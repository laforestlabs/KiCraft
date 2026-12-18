"""A common-ground bench CAN endpoint, with a removable solder termination."""

import re
from collections import Counter, defaultdict

from kicraft.design.architecture_intent import ArchitectureIntent, CAN_INTERFACE_PROTOCOLS
from kicraft.design.models import BOM, FunctionalSpec, IntentSlot
from kicraft.design.part_identity import canonical_physical_features, class_key, reviewed_part
from kicraft.design.reviewed_composition import ReviewedDraft

QUESTION = "Can the node use a female CiA 303-1 DE-9, removable solder termination and separate regulated 3.3 V bench power?"
PROFILE = (
    "Non-isolated bench CAN, female DE-9: 2 CANL, 3 common ground, 7 CANH; no cable power. "
    "Use common ground and an external protected 3.3 V supply (3.20–3.40 V including ripple, "
    "250 mA available, current limit 300 mA), terminal 1 positive, 2 return. No hot-plug, "
    "field transients, external loads or vehicle use. Power off to bridge TERM only at a bus "
    "end; remove solder to open. Two 120 ohm end terminations total. Short twisted pair, "
    "≤125 kbit/s. Remap CAN1 to PB8 RX and PB9 TX, use 8 MHz HSE, keep TX recessive at "
    "startup. SWD 1–6: SWDIO, SWCLK, NRST, BOOT0, ground, VTref sense only."
)


_TERMINATION_PARAMETER = re.compile(r"(?:can-(?:bus-)?|bus-)termination(?:-enabled(?:-state|-or-disabled)?)?")
_MANUAL_TERMINATION = re.compile(
    r"(?:user-)?(?:selectable|switchable)(?:-on-off|-enable-disable)?(?:-termination)?(?:-control)?"
    r"(?:-(?:control-)?(?:mechanism|method)-unspecified)?"
)


def prepare(source: IntentSlot) -> ReviewedDraft:
    allowed = {
        "stm32",
        "stm32f103",
        "stm32f103c8t6",
        "sn65hvd230",
        "sn65hvd230dr",
        "db9",
        "de9",
        "db9 connector",
        "de9 connector",
        "ds1034-09funsi44",
        "rc1206fr-07120rl",
    }
    if (
        source.form_factor
        or source.assumptions
        or any(p.casefold() not in allowed for p in source.named_parts)
    ):
        raise ValueError("unreviewed CAN configuration or exact order")
    socket = reviewed_part("DS1034-09FUNSi44")
    resistor = reviewed_part("RC1206FR-07120RL")
    classes = {
        "microcontroller": {"microcontroller"},
        "can-transceiver": {"can-transceiver"},
        "db9-connector": socket.physical_features,
        "termination-resistor": resistor.physical_features,
    }
    blocks = {"microcontroller": "CORE", "can-transceiver": "PHY", "db9-connector": "BUS",
              "termination-resistor": "PHY", "termination": "PHY", "conversion": "PHY", "interface": "BUS"}
    claims = {}
    for fact in source.obligations:
        if fact.kind in {"physical", "quantity"}:
            subject = fact.component_class if fact.kind == "physical" else fact.subject
            features = canonical_physical_features(subject)
            matches = [key for key, classes_for_role in classes.items() if features & classes_for_role]
            if len(matches) != 1:
                reason = (
                    "a solder link does not provide a fitted switch"
                    if class_key(subject) == "switch"
                    else f"no reviewed CAN physical {subject}"
                )
                raise ValueError(f"{fact.original_obligation_id}: {reason}")
            key = matches[0]
            if fact.kind == "quantity" and fact.minimum != 1:
                raise ValueError(f"{fact.original_obligation_id}: unsupported CAN {key} count")
        elif (
            fact.kind == "adjustability"
            and _TERMINATION_PARAMETER.fullmatch(class_key(fact.parameter))
            and ((mechanism := class_key(fact.mechanism)) in {"switch", "solder-link", "solder-jumper"}
                 or _MANUAL_TERMINATION.fullmatch(mechanism))
        ):
            key = "termination"
        elif (fact.kind == "conversion"
              and class_key(fact.input_kind) in {"mcu-logic", "microcontroller-logic", "can-logic-signal"}
              and class_key(fact.output_kind) in {"can-differential-signal", "differential-can-signal"}
              and class_key(fact.behavior) in {
                  "transceiver-mediated-can-signaling", "can-transceiver-operation", "can-transceiving",
              }):
            key = "conversion"
        elif fact.kind == "external_interface" and class_key(fact.protocol) in CAN_INTERFACE_PROTOCOLS:
            key = "interface"
        else:
            raise ValueError(f"{fact.original_obligation_id}: unreviewed CAN control or interface")
        claim = (fact.kind, key)
        if claim in claims:
            raise ValueError(f"{fact.original_obligation_id}: repeated CAN requirement")
        claims[claim] = fact.original_obligation_id
    if not {
        ("physical", "microcontroller"), ("physical", "can-transceiver"),
        ("physical", "db9-connector"), ("adjustability", "termination"),
    } <= claims.keys():
        raise ValueError("expected one controller, transceiver, switchable terminator and DE-9")
    if ("quantity", "termination-resistor") in claims and ("physical", "termination-resistor") not in claims:
        raise ValueError("expected a physical termination resistor obligation for the resistor count")
    ids = {block: [identifier for (_, key), identifier in claims.items() if blocks[key] == block]
           for block in ("CORE", "PHY", "BUS")}
    spec = FunctionalSpec(
        blocks=[
            dict(name=name, category=category, purpose=purpose, obligation_ids=ids.get(name, []))
            for name, category, purpose in (
                ("CORE", "process", "CAN controller with SWD and 8 MHz clock"),
                ("PHY", "interface", "3.3 V transceiver with switchable 120 ohm termination"),
                ("BUS", "interface", "Female DE-9 with CAN ground"),
                ("POWER", "power", "External regulated 3.3 V input"),
            )
        ],
        connections=[
            dict(from_block=a, to_block=b, signal_type=typ, description=desc)
            for a, b, typ, desc in (
                ("CORE", "PHY", "bus", "CAN controller TX and RX"),
                ("PHY", "BUS", "bus", "CANH and CANL"),
                ("POWER", "CORE", "power", "Controller power"),
                ("POWER", "PHY", "power", "Transceiver power"),
            )
        ],
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    architecture = ArchitectureIntent(
        sheets=[
            dict(name=name, stem=name, role=role, function=purpose)
            for name, role, purpose in [
                ("CORE", "main", "CAN controller and supply"),
                ("BUS", "interface", "CAN transceiver with termination"),
                ("SOCKET", "socket", "CAN DE-9"),
                ("SUPPLY", "supply", "Regulated supply entry"),
            ]
        ],
        requirements=[
            dict(
                id="core",
                sheet="CORE",
                role="mcu_core",
                family="stm32f103c8",
                exact_part="STM32F103C8T6",
                programming="swd",
                interfaces=["can_controller"],
                supply="+3V3",
                functional_blocks=["CORE"],
                obligation_ids=ids["CORE"],
            ),
            dict(
                id="phy",
                sheet="BUS",
                role="bus_interface",
                family="can-node-3v3",
                exact_part="SN65HVD230",
                supply="+3V3",
                functional_blocks=["PHY"],
                obligation_ids=ids["PHY"],
            ),
            dict(
                id="socket",
                sheet="SOCKET",
                role="connector",
                family="db9-connector",
                exact_part="DS1034-09FUNSi44",
                ties={"gnd": "GND"},
                functional_blocks=["BUS"],
                obligation_ids=ids["BUS"],
            ),
            dict(
                id="power",
                sheet="SUPPLY",
                role="power_input",
                family="screw-terminal",
                exact_part="WJ126V-5.0-02P-14-00A",
                ties={"negative": "GND"},
                functional_blocks=["POWER"],
            ),
        ],
        signals=[
            {"name": name, "from": a, "to": b}
            for name, a, b in [
                ("CAN_TX", "core.can_tx", "phy.tx"),
                ("CAN_RX", "phy.rx", "core.can_rx"),
                ("CANH", "phy.canh", "socket.can_h"),
                ("CANL", "phy.canl", "socket.can_l"),
            ]
        ],
        power={"rails": {"+3V3": {"voltage": 3.3, "from": "power.positive"}}},
        obligations=source.obligations,
        assumptions=[PROFILE],
    )
    return ReviewedDraft(spec, architecture)


def verify(bom: BOM) -> None:
    """Prove the complete network by physical contacts, without net-name hints."""
    grouped = defaultdict(list)
    for p in bom.parts:
        grouped[(p.mpn or "").casefold()].append(p)

    def unique(mpn):
        parts = grouped[mpn.casefold()]
        if len(parts) != 1:
            raise ValueError(f"expected one CAN component: {mpn}")
        return parts[0].ref

    m = unique("STM32F103C8T6")
    t = unique("SN65HVD230DR")
    j = unique("DS1034-09FUNSi44")
    p = unique("WJ126V-5.0-02P-14-00A")
    h = unique("68000-406HLF")
    y = unique("X32258MSB4SI")
    r = unique("RC1206FR-07120RL")
    s = unique("")
    if not is_termination_link(grouped[""][0]):
        raise ValueError("incorrect CAN termination control")
    wired = {}
    for n in bom.connections:
        for ep in n.endpoints:
            key = ep.ref, ep.pin
            if key in wired:
                raise ValueError("duplicate CAN contact")
            wired[key] = n.net_name
    nc = {(ep.ref, ep.pin) for ep in bom.no_connect_pins}
    if nc & wired.keys() or not {(t, "5"), *((j, k) for k in "145689")} <= nc:
        raise ValueError("incorrect CAN reference or spare DE-9 pin")
    used = set()
    seen = set()

    def path(*contacts):
        nets = {wired.get((ref, str(pin))) for ref, pin in contacts}
        if len(nets) != 1 or None in nets or seen & nets:
            raise ValueError("missing or shorted CAN contact")
        seen.update(nets)
        used.update((ref, str(pin)) for ref, pin in contacts)
        return nets.pop()

    v = path((p, 1), (t, 3), (h, 6), *((m, k) for k in (1, 9, 24, 36, 48)))
    g = path((p, 2), (t, 2), (h, 5), (j, 3), (y, 2), (y, 4), *((m, k) for k in (8, 23, 35, 47)))
    path((m, 46), (t, 1))
    path((m, 45), (t, 4))
    path((t, 7), (j, 7), (r, 1))
    path((t, 6), (j, 2), (s, 2))
    path((r, 2), (s, 1))
    path((m, 34), (h, 1))
    path((m, 37), (h, 2))
    reset = path((m, 7), (h, 3))
    boot = path((m, 44), (h, 4))
    strap = path((m, 20))
    rs = path((t, 8))
    xin = path((m, 5), (y, 1))
    xout = path((m, 6), (y, 3))

    def branches(mpn, pairs):
        actual = Counter()
        for part in grouped[mpn.casefold()]:
            pins = [(part.ref, "1"), (part.ref, "2")]
            used.update(pins)
            actual[frozenset(wired.get(pin) for pin in pins)] += 1
        if actual != Counter(map(frozenset, pairs)):
            raise ValueError(f"incorrect CAN branches: {mpn}")

    branches("RC0603FR-0710KL", [(rs, g), (boot, g), (strap, g), (reset, v)])
    branches("C0603C330J5GACTU", [(xin, g), (xout, g)])
    branches("CL10B104KO8NNNC", [(v, g)] * 6 + [(reset, g)])
    branches("GRM21BR71A106KE51L", [(v, g)])
    branches("CC0805KKX7R0BB105", [(v, g)])
    if used != wired.keys() or {ref for ref, _ in used} != {part.ref for part in bom.parts}:
        raise ValueError("extra CAN branch")


def is_termination_link(part):
    return (
        not part.assembly
        and not part.mpn
        and not part.lcsc
        and part.recipe_id == "sn65hvd230-can-node@2"
        and part.recipe_role == "termination_jumper"
        and part.symbol == "Jumper:SolderJumper_2_Open"
        and part.footprint == "Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm"
    )
