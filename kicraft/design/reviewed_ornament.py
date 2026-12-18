"""Ballasted CR2032 source and MCU-clocked capacitive doubler for dim ornaments."""

import re
from collections import Counter

from .models import BOM, ConversionObligation, FunctionalSpec, IntentSlot
from .part_identity import canonical_physical_features, class_key, reviewed_part

FAMILY = "coin-cell-pulsed-emitter-array"
PROFILE_DECISIONS = ("emitter-duty",)
REMOVABLE_CELLS = frozenset({"cr2032"})
ID = FAMILY + "@1"
QUESTION = (
    "Is a dim, simultaneous flash (not continuous illumination) acceptable, with a fresh "
    "CR2032, a separately programmed ATtiny402 and prototype brightness and battery checks?"
)
PROFILE = (
    "Dim decorative flash only; no guaranteed brightness, animation, runtime or full cell "
    "discharge. Fit a correctly oriented Panasonic CR2032 separately (3.30 V maximum, "
    "20–30 °C). The 18 kΩ supply ballast limits cell current to 0.186 mA even at startup "
    "or a short downstream. Remove the cell and independently power VDD at 3.0–3.3 V "
    "for programming via UPDI; preserve the UPDI fuse and never power the header with the "
    "cell installed. Firmware not supplied: arrange low-power sleep, clock ≤1 MHz, keep "
    "PA7 low while PA6 is low and charging the flying capacitor, then bring PA6 high before "
    "asserting PA7. Turn PA7 off before returning PA6 low. Start only with VDD ≥3.15 V; "
    "at most one 0.5 ms flash per second, with ≥100 ms recharge; verify VDD stays ≥3.0 V "
    "throughout the pulse. Measure ≤5 µA sleep current, ≥80 µF reservoir, ≥3.3 µF "
    "flying capacitance at operating bias, and while lit verify PA7 ≥2.5 V, BOOST ≥4.0 V "
    "and acceptable visibility. The LED data sheet bins light output only at 5 mA."
)
_LED = "CT-1005UNWC-P4-D"
_COUNTS = {"star": 5, "snowman": 3}
_SECTIONS = re.compile(r"(?:stacked(?:-led|-ornament|-snowman)?|ornament|snowman)-section")
_CONTROLLER = "ATTINY402-SSNR"
_HOLDER = "BS-07-A1BJ001"
_HEADER = "B-2100S03P-A110"
# Separate role names give the optical layout stable semantic witnesses even
# after schematic normalization has chosen its own reference designators.
_ORDERS = {
    "holder": ("BT", _HOLDER, "C2979167", "CR2032 holder"),
    "ballast": ("R", "RC0603FR-0718KL", "C114610", "18k"),
    "reservoir_a": ("C", "CL32A107MQVNNNE", "C49066", "100uF"),
    "reservoir_b": ("C", "CL32A107MQVNNNE", "C49066", "100uF"),
    "controller": ("U", _CONTROLLER, "C616056", "ATtiny402"),
    "bypass": ("C", "CL10B104KO8NNNC", "C66501", "100nF"),
    "program": ("J", _HEADER, "C124376", "UPDI"),
    "pump_limit": ("R", "RC0603FR-071K5L", "C114668", "1.5k"),
    "flying": ("C", "CL21A106KAYNNNE", "C15850", "10uF"),
    "rectifier": ("D", "MBR0520LT1G", "C23848", "Schottky clamp"),
    "switch": ("Q", "AO3400A", "C20917", "LED return switch"),
    "gate_bias": ("R", "RC0603FR-07100KL", "C14675", "100k"),
}
_LED_ORDER = ("D", _LED, "C54741550", "Warm white")
_LIMIT_ORDER = ("R", "RC0603FR-0747KL", "C105579", "47k")
_NCS = ("4", "5", "7")
_HOLE = "kicad-mounting-hole-3.2mm-m3"
_CELL_DATA = "https://energy.panasonic.com/dam/master/pdf/en/datasheet/lithium/CR2032_Datasheet_EN.pdf"


def _matches_conversion(row: ConversionObligation, shape: str) -> bool:
    source = class_key(row.input_kind)
    battery_power = source in {
        "battery-power", "battery-electrical-energy", "cr2032-dc-power",
        "electrical-energy-from-cr2032-coin-cell", "electrical-power",
    }
    if not battery_power and source not in {"microcontroller-control", "microcontroller-output-signal", "digital-control"}:
        return False
    output = class_key(row.output_kind)
    if output in {"light", "visible-light"} and battery_power and class_key(row.behavior) == "attiny402-controlled-warm-white-led-illumination":
        return True
    if output not in {"visible-light", "warm-white-light", "warm-white-led-light", "led-current"}:
        return False

    # These describe the reviewed source, controller and optical load only.
    # Full-match the behavior so a duty, brightness or animation demand cannot
    # be absorbed by an otherwise compatible conversion.
    behavior = " ".join(row.behavior.casefold().split()).removesuffix(".")
    count, layout = (
        ("5|five", r"at (?:the )?star points") if shape == "star"
        else ("3|three", r"in (?:3|three) stacked sections")
    )
    return bool(re.fullmatch(
        rf"attiny402 drives (?:(?:{count}) )?warm[- ]white leds(?: {layout})?"
        rf"|emit warm[- ]white light from (?:{count}) leds under attiny402 control", behavior,
    )) or (battery_power and (
        (output in {"warm-white-light", "warm-white-led-light"}
         and behavior in {"attiny402-controlled illumination", "attiny402-driven led illumination"})
        or (shape == "snowman" and re.fullmatch(
            r"attiny402-controlled leds in (?:the )?(?:3|three) sections", behavior,
        ) is not None)
    ))


def prepare(source: IntentSlot):
    from .architecture_intent import ArchitectureIntent
    from .reviewed_composition import ReviewedDraft

    form = source.form_factor
    if (not form or form.shape not in _COUNTS or form.standard or form.size_mm is not None
            or form.corner_radius_mm is not None or form.chamfer_mm is not None):
        raise ValueError("requires the approved star or snowman contour and unconstrained size")
    named = {n.casefold() for n in source.named_parts}
    controllers = {"attiny402", _CONTROLLER.casefold()}
    if source.assumptions or named - (controllers | {"cr2032", _LED.casefold(), _HOLDER.casefold()}):
        raise ValueError("unreviewed emitter order, controller order, cell or envelope")
    grounded = tuple(part for part in (source.evidence.parts if source.evidence else ())
                     if part.strength == "required" and part.source is not None)
    warm_white = _LED.casefold() in named or any(part.physical_class == "warm-white-led" for part in grounded)
    # A required, source-backed device can identify the existing controller
    # even when the interpretation does not repeat it as a physical row.
    grounded_controller = any(
        part.kind in {"device", "exact_order"} and part.identity in controllers
        and part.physical_class == "microcontroller" for part in grounded
    )

    def is_emitter(component):
        features = canonical_physical_features(component)
        return "warm-white-led" in features or (class_key(component) == "led" and warm_white)

    claims = {}
    fabrication = set()
    for row in source.obligations:
        if row.kind == "physical":
            key = class_key(row.component_class)
            if key == "microcontroller" and named & controllers:
                key = "attiny402"
            elif is_emitter(row.component_class):
                key = "warm-white-led"
            elif "coin-cell-holder" in canonical_physical_features(row.component_class):
                key = "coin-cell-holder"
            valid = key in {"warm-white-led", "attiny402", "coin-cell-holder"}
        elif row.kind == "quantity" and class_key(row.subject) == "microcontroller":
            key, valid = "controller-count", row.minimum == 1
        elif row.kind == "quantity" and is_emitter(row.subject):
            key, valid = "emitters", row.minimum == _COUNTS[form.shape]
        elif row.kind == "quantity" and "coin-cell-holder" in canonical_physical_features(row.subject):
            key, valid = "holder-count", row.minimum == 1
        elif row.kind == "conversion":
            key, valid = "conversion", _matches_conversion(row, form.shape)
        elif (form.shape == "snowman" and row.kind == "quantitative" and row.relation == "equal"
              and class_key(row.unit) == "section"
              and (class_key(row.quantity) == class_key(row.unit)
                   or _SECTIONS.fullmatch(class_key(row.quantity)))):
            key, valid = "sections", row.value == _COUNTS[form.shape]
        elif row.kind == "quantitative" and row.relation == "equal":
            key = "exact-emitters"
            valid = (
                row.value == _COUNTS[form.shape] and is_emitter(row.quantity)
                and (class_key(row.unit) == "led" or (
                    row.unit == "items" and source.evidence and any(
                        q.source and q.strength == "required" and q.relation == "equal"
                        and q.unit == row.unit and q.values == (row.value,)
                        and class_key(q.subject) == class_key(row.quantity)
                        for q in source.evidence.quantities
                    )
                ))
            )
        elif row.kind == "fabrication" and row.feature in {
            "board-outline", f"{form.shape}-outline", f"{form.shape}-shaped-outline", f"{form.shape}-shaped-board-outline",
        }:
            key, valid = "contour", row.minimum is None
        elif row.kind == "fabrication" and row.feature == "hang-hole":
            key = "hole"
            valid = row.minimum in {None, 1} and (row.unit is None or class_key(row.unit) == "hole")
        else:
            key, valid = "", False
        if not valid or key in claims:
            raise ValueError(f"{row.original_obligation_id}: unreviewed or duplicate ornament constraint")
        claims[key] = row.original_obligation_id
        if row.kind == "fabrication":
            fabrication.add(row.original_obligation_id)
    if "warm-white-led" not in claims or not {"emitters", "exact-emitters"} & claims.keys():
        raise ValueError("missing the reviewed emitter count")
    if "attiny402" not in claims and not grounded_controller:
        raise ValueError("missing the reviewed ornament controller")
    if "controller-count" in claims and "attiny402" not in claims:
        raise ValueError("expected a physical controller obligation for the controller count")
    if "holder-count" in claims and "coin-cell-holder" not in claims:
        raise ValueError("expected a physical coin-cell-holder obligation for the holder count")
    owners = list(claims.values())
    cell = [claims[key] for key in ("coin-cell-holder", "holder-count") if key in claims]
    spec = FunctionalSpec(
        blocks=[
            dict(name="CELL", category="power", purpose="Removable CR2032 battery, supply ballast and reservoir",
                 obligation_ids=cell),
            dict(name="ORNAMENT", category="drive", purpose=(
                "Capacitively doubled warm-white flash, isolated switched LED cathodes and UPDI programming"
            ), obligation_ids=[identifier for identifier in owners if identifier not in cell]),
        ],
        connections=[dict(from_block="CELL", to_block="ORNAMENT", signal_type="power",
                          description="Buffered cell supply and common return within the reviewed emitter circuit")],
        assumptions=[PROFILE], obligations=source.obligations,
    )
    arch = ArchitectureIntent(
        mcu_present=True,
        sheets=[dict(name="ORNAMENT", stem="ORNAMENT", role="mcu", function="ATtiny402 pulsed emitter array")],
        requirements=[dict(
            id="emitters", sheet="ORNAMENT", family=FAMILY, role="mcu_core", programming="updi",
            exact_part=_CONTROLLER, parameters={"shape": form.shape}, ties={"gnd": "GND"},
            functional_blocks=["CELL", "ORNAMENT"],
            obligation_ids=[identifier for identifier in owners if identifier not in fabrication],
        )],
        power={"rails": {"VDD_CELL_BUFFERED": {"voltage": 3.15, "from": "emitters.vdd"}}},
        assumptions=[PROFILE], obligations=source.obligations,
    )
    return ReviewedDraft(spec, arch)


def _orders(count):
    return _ORDERS | {f"led_{i}": _LED_ORDER for i in range(count)} | {
        f"limit_{i}": _LIMIT_ORDER for i in range(count)
    }


def _build(req):
    from .lowering import (
        LoweringCalculation, LoweringGroup, LoweringLocalBypass,
        LoweringNoConnect, LoweringPin, _artifact,
    )

    shape = req.parameters.get("shape")
    if (set(req.parameters) != {"shape"} or shape not in _COUNTS or req.exact_part != _CONTROLLER
            or set(req.ports) != {"gnd", "vdd"} or req.ports["gnd"] != "GND"):
        return None
    for row in req.obligations:
        if row.kind == "conversion" and not _matches_conversion(row, shape):
            raise ValueError(f"{row.original_obligation_id}: unreviewed ornament conversion")
    count = _COUNTS[shape]
    cell, boost, sw, pa6, pa7, clock, updi = (
        f"__KICRAFT_{req.id.upper()}__{name}" for name in
        ("CELL", "BOOST", "SINK", "PA6", "PA7", "CLOCK", "UPDI")
    )
    vdd, g = req.ports["vdd"], req.ports["gnd"]
    if vdd == g or vdd.startswith("__KICRAFT_"):
        return None
    pins = {
        "holder": {"1": cell, "2": g},
        "ballast": {"1": cell, "2": vdd},
        "reservoir_a": {"1": vdd, "2": g},
        "reservoir_b": {"1": vdd, "2": g},
        "controller": {"1": vdd, "2": pa6, "3": pa7, "6": updi, "8": g},
        "bypass": {"1": vdd, "2": g},
        "program": {"1": vdd, "2": updi, "3": g},
        "pump_limit": {"1": pa6, "2": clock},
        "flying": {"1": clock, "2": boost},
        "rectifier": {"1": boost, "2": vdd},
        "switch": {"1": pa7, "2": g, "3": sw},
        "gate_bias": {"1": pa7, "2": g},
    }
    groups = []
    for role, (prefix, mpn, code, value) in _orders(count).items():
        record = reviewed_part(mpn)
        if not record or record.lcsc != code:
            raise ValueError(f"unqualified ornament order: {mpn}")
        groups.append(LoweringGroup(
            role=role, reference_prefix=prefix, mpn=mpn, value=value,
            symbol=record.symbol, footprint=record.footprint,
            sourcing_note="LCSC " + code, datasheet=record.manufacturer_sources[0],
        ))
    hole = reviewed_part(_HOLE)
    groups.append(LoweringGroup(role="hang_hole", reference_prefix="H", value="3.2mm NPTH hanger",
                                symbol=hole.symbol, footprint=hole.footprint, assembly=False))
    for i in range(count):
        branch = f"{boost}_{i}"
        pins[f"limit_{i}"] = {"1": boost, "2": branch}
        pins[f"led_{i}"] = {"1": sw, "2": branch}
    return _artifact(
        ID, req, tuple(groups), tuple(LoweringPin(role=role, pin=pin, net=net)
                                    for role, contacts in pins.items() for pin, net in contacts.items()),
        no_connects=tuple(LoweringNoConnect(role="controller", pin=p, reason="Unused GPIO") for p in _NCS),
        named_part_identities=("CR2032",), assumptions=(PROFILE,),
        local_bypasses=(LoweringLocalBypass(owner_role="controller", bypass_role="bypass",
                                         power_pins=("1", "1"), ground_pins=("8", "2"), max_distance_mm=3),),
        calculations=(
            LoweringCalculation(output="cell_peak", equation="I = Vcell,max/Rballast,min",
                inputs={"Vcell,max": 3.30, "Rballast,min": 17811,
                        "reference_continuous_drain_mA": .20, "cell_datasheet": _CELL_DATA},
                chosen_value="0.186 mA maximum",
                tolerance="1% initial plus 100 ppm/°C over ±5°C. Limit holds with empty reservoirs or a downstream short; remove the cell before externally powering VDD."),
            LoweringCalculation(output="emitter_peak", equation="I <= (2 Vcell,max)/Rbranch,min",
                inputs={"Vcell,max": 3.30, "Rbranch,min": 46506.5, "emitters": count},
                chosen_value=f"0.142 mA per emitter, {count * 0.142:.3f} mA total maximum",
                tolerance="Shorted-emitter upper bound; never extrapolate 5 mA optical bin to this current."),
            LoweringCalculation(output="pump_contact", equation="I <= Vcell,max/Rclock,min",
                inputs={"Vcell,max": 3.30, "Rclock,min": 1484.25}, chosen_value="2.23 mA peak",
                tolerance="Rail ≥3.0 V under pulse; measured gate high ≥2.5 V, boost ≥4.0 V and LED visibility required."),
            LoweringCalculation(output="reservoir", equation="Q = Ceff × (Vstart - Vmin)",
                inputs={"Ceff_uF": 80, "Vstart": 3.15, "Vmin": 3.0}, chosen_value="12 µC total burst budget",
                tolerance="Reserve includes MCU wakeup, flying-capacitor refresh and the emitters. Prove loaded rail droop and usable light on the prototype."),
        ),
    )


def lowerer():
    from .lowering import RegisteredLowerer

    return RegisteredLowerer(ID, frozenset({FAMILY}), _build, required_exact_part=_CONTROLLER,
                             port_keys=("gnd", "vdd"), required_port_keys=("gnd", "vdd"),
                             port_directions=(("gnd", "bidirectional"), ("vdd", "output")),
                             reference_port_keys=("gnd",),
                             parameter_keys=("shape",), required_parameter_keys=("shape",),
                             parameter_choices=(("shape", tuple(_COUNTS)),))


def verify(bom: BOM):
    count = sum((p.lowering_role or "").startswith("led_") for p in bom.parts)
    expected = _orders(count)
    actual = {}
    hole = None
    for part in bom.parts:
        role = part.lowering_role
        if role == "hang_hole" and hole is None and is_hanger(part):
            hole = part.ref
            continue
        order = expected.pop(role, None)
        if order is None or not part.assembly:
            raise ValueError("unexpected ornament role")
        _, mpn, lcsc, _ = order
        record = reviewed_part(mpn)
        if ((part.symbol, part.footprint, part.mpn) != (record.symbol, record.footprint, mpn)
                or part.lcsc not in (None, lcsc)):
            raise ValueError(f"wrong ornament order or contact pattern: {role}")
        actual[part.ref] = role
    groups = [
        "holder.1 ballast.1", "controller.1 program.1 rectifier.2 ballast.2 reservoir_a.1 reservoir_b.1 bypass.1",
        "holder.2 controller.8 program.3 reservoir_a.2 reservoir_b.2 bypass.2 switch.2 gate_bias.2",
        "controller.6 program.2", "controller.2 pump_limit.1", "pump_limit.2 flying.1",
        "controller.3 switch.1 gate_bias.1",
        "flying.2 rectifier.1 " + " ".join(f"limit_{i}.1" for i in range(count)),
        "switch.3 " + " ".join(f"led_{i}.1" for i in range(count)),
        *(f"limit_{i}.2 led_{i}.2" for i in range(count)),
    ]
    observed = Counter(tuple(sorted(f"{actual.get(ep.ref)}.{ep.pin}" for ep in net.endpoints))
                       for net in bom.connections)
    if (count not in _COUNTS.values() or expected or not hole
            or observed != Counter(tuple(sorted(s.split())) for s in groups)
            or len({n.net_name for n in bom.connections}) != len(groups)
            or {(actual.get(ep.ref), ep.pin) for ep in bom.no_connect_pins} != {("controller", p) for p in _NCS}):
        raise ValueError("ornament power, pump, branch or programming contact mismatch")


def is_hanger(part):
    hole = reviewed_part(_HOLE)
    return (
        not part.assembly and not part.mpn and not part.lcsc
        and part.resolution_id == ID and part.lowering_role == "hang_hole"
        and (part.symbol, part.footprint) == (hole.symbol, hole.footprint)
    )
