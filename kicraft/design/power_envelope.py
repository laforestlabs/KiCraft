"""Assess converter-pin operating corners without qualifying an installed power path.

Recipe voltage windows and circuit load ceilings screen DC compatibility. The
corner calculations are planning estimates, not upper bounds on actual input
current, loss or temperature. A recipe's nominal rating, reference PCB, or
component protection cannot close the installed-circuit evidence holds.
"""

from dataclasses import dataclass
from math import inf, isfinite

from .recipe_versions import K7803M_PRODUCTION_RECIPE
from .recipes.models import RecipeDefinition
from .recipes.resolver import converter_recipe_facts


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    input_v: float
    input_a: float
    loss_w: float


@dataclass(frozen=True, slots=True)
class EnvelopeAssessment:
    holds: tuple[str, ...]
    input_a: float
    loss_w: float
    compatible: bool
    points: tuple[OperatingPoint, ...] = ()
    evidence: tuple[str, ...] = ()

    @property
    def qualified(self) -> bool:
        return self.compatible and not self.holds


@dataclass(frozen=True, slots=True)
class _ThermalReview:
    ambient_max_c: float
    junction_max_c: float | None = None
    reference_theta_ja: float | None = None
    ceiling_w: float | None = None


@dataclass(frozen=True, slots=True)
class _Review:
    source: str
    output_bounds_v: tuple[float | None, float | None] = (None, None)
    efficiency_assumption: float | None = None
    typical_bias_a: float | None = None
    linear_loss_output_v: float | None = None
    thermal: _ThermalReview | None = None
    startup_limit: str | None = None
    protection_limit: str | None = None


# Scoped to the exact reviewed circuit revision, not a board template, voltage
# label, or silicon family. These are the numbers retained in the corresponding
# recipe assertions and their cited manufacturer data. Static setpoint limits
# do not include ripple, transients, or delivery-path drop. For the ME6211 and
# MCP1700, 3.2 V is the low-side planning point implied by the review's rounded
# high-line pass loss, not a published guaranteed output minimum.
_NO_AP_INPUT_PROTECTION = "No hot-plug/surge or reverse-input protection is fitted."
_REVIEWS = {
    "ap63203-3v3@2": _Review(
        "Diodes AP63203 application/EVM (recipe ap63203_support_bounds)",
        output_bounds_v=(None, 3.33),
        protection_limit=_NO_AP_INPUT_PROTECTION,
    ),
    "ap63205-5v@3": _Review(
        "Diodes AP63205 application/EVM (recipe ap63205_support_bounds)",
        output_bounds_v=(None, 5.05),
        protection_limit=_NO_AP_INPUT_PROTECTION,
    ),
    "tlv62569-3v3@4": _Review(
        "TI TLV62569 reference and 1% divider (recipe tlv62569_operating_conditions)",
        output_bounds_v=(3.208, 3.450),
    ),
    "tps54331-adjustable@5": _Review(
        "TI SLVS839H and 1% divider (recipe tps54331_3v3_current_and_setpoint)",
        output_bounds_v=(3.154, 3.487),
    ),
    "tps54331-12v-1a@3": _Review(
        "TI SLVS839H and 1% divider (recipe tps54331_12v_feedback_setpoint)",
        output_bounds_v=(11.37, 12.65),
    ),
    "me6211-3v3@3": _Review(
        "Microne ME6211 V14 and recipe ldo_thermal_derating; nominal bias from the part manifest",
        typical_bias_a=40e-6,
        linear_loss_output_v=3.2,
        thermal=_ThermalReview(ambient_max_c=40.0, ceiling_w=0.30),
        protection_limit="Do not externally drive VOUT; CE must not float or exceed VIN + 0.3 V.",
    ),
    "mcp1700-3v3@4": _Review(
        "Microchip DS20001826F and recipe ldo_thermal_derating",
        linear_loss_output_v=3.2,
        thermal=_ThermalReview(ambient_max_c=40.0, junction_max_c=125.0, reference_theta_ja=212.0),
        protection_limit="Do not back-drive VOUT; thermal shutdown is not a continuous-load rating.",
    ),
    "ams1117-3v3@3": _Review(
        "Advanced Monolithic DS1117 and recipe ldo_thermal_derating",
        thermal=_ThermalReview(ambient_max_c=40.0, junction_max_c=125.0, ceiling_w=1.2),
        protection_limit="Do not back-drive VOUT.",
    ),
    "tps62162-usb-bench-buck@2": _Review(
        "TI SLVSAM2E and recipe usb_bench_buck_envelope",
        efficiency_assumption=0.75,
        output_bounds_v=(None, 3.399),
        protection_limit="Requires the reviewed current-limited 5 V source; no alternate power.",
    ),
    "tps61088-2s-12v-1a@2": _Review(
        "TI TPS61088 and the reviewed 2S recipe calculation", efficiency_assumption=0.75,
    ),
    "tps61088-host5-12v-1a@2": _Review(
        "TI TPS61088 and the reviewed host recipe calculation", efficiency_assumption=0.75,
    ),
    "lm2577t-adj-12v-boost@2": _Review(
        "TI LM2577 and recipe lm2577_500ma_power_path", output_bounds_v=(11.557, 12.456),
        efficiency_assumption=0.75,
    ),
    "lm2577t-adj-2s-12v-boost@2": _Review(
        "TI LM2577 and recipe lm2577_2s_input_envelope", output_bounds_v=(11.557, 12.456),
        efficiency_assumption=0.75,
    ),
    "tps552892-12v-2a@2": _Review(
        "TI SLVSH28A and recipe tps552892_bounded_current_and_source",
        efficiency_assumption=0.85,
        startup_limit="The reviewed static rising threshold is at most 8.52 V; it does not bound ramp or recovery.",
        protection_limit="IC OVP near 23.5 V is not a 12 V load clamp.",
    ),
    "tps552892-5v-2a@2": _Review(
        "TI SLVSH28A and recipe tps552892_bounded_current_and_source",
        efficiency_assumption=0.85,
        startup_limit="The reviewed static rising threshold is at most 4.47 V; it does not bound ramp or recovery.",
        protection_limit="IC OVP near 23.5 V is not a 5 V load clamp.",
    ),
    K7803M_PRODUCTION_RECIPE: _Review(
        "YLPTEC controlled C22749779 drawing (recipe k7803m_support_and_thermal)",
        startup_limit="The reviewed total startup output capacitance budget is 680 µF, including tolerance.",
        protection_limit="No live mating, input reversal, surge or output paralleling qualification.",
    ),
    "tpsm63606-power@1": _Review(
        "TI SLVSGB4B and 3.3 V host reference (tpsm63606rdlr engineering_evidence.json)",
        output_bounds_v=(3.24, 3.40),
        startup_limit="The module requires 3.95 V at its own VIN pins to start; inlet voltage is not module VIN.",
        protection_limit="The fitted MOSFET only blocks cold steady-state inlet reversal down to −5.25 V, "
        "not powered reversal or output backfeed.",
    ),
}

_CORNER_NAMES = ("minimum", "nominal", "maximum")


def _corners_where(input_v, predicate) -> str:
    return ", ".join(
        f"{name} {voltage:g} V"
        for name, voltage in zip(_CORNER_NAMES, input_v)
        if predicate(voltage)
    )


def _output_corners(bounds: tuple[float | None, float | None], nominal_v: float) -> tuple[float, float, float]:
    low, high = bounds
    return (
        min(low, nominal_v) if low is not None else nominal_v,
        nominal_v,
        max(high, nominal_v) if high is not None else nominal_v,
    )


def output_corners(definition: RecipeDefinition, output_v: float) -> tuple[float, float, float]:
    """Planning-only static VOUT corners, with nominal substituted for missing endpoints."""
    review = _REVIEWS.get(definition.recipe)
    return _output_corners(review.output_bounds_v if review else (None, None), output_v)


def assess(
    definition: RecipeDefinition, *, input_v: tuple[float, float, float], output_v: float, load_a: float,
) -> EnvelopeAssessment:
    """Screen and estimate at (minimum, nominal, maximum) VIN and simultaneous load.

    The caller owns source/transfer losses before the converter, input reservation
    floors, downstream allocations, and installed startup and protection evidence.
    `compatible` is only a DC planning screen; a qualification claim must check
    `qualified` and independently close whole-path holds.
    """
    lo, nom, hi = input_v
    if not all(isfinite(v) for v in (lo, nom, hi, output_v, load_a)) or not (
        0 < lo <= nom <= hi and output_v > 0 and load_a >= 0
    ):
        return EnvelopeAssessment(
            ("Expected finite ordered positive VIN corners, positive output voltage and nonnegative load.",),
            inf, inf, False,
        )
    facts = converter_recipe_facts(definition)
    if facts is None:
        return EnvelopeAssessment(("No reviewed converter transfer for this circuit.",), inf, inf, False)

    blockers = []
    window = facts["input_operating_range_v"]
    if window is None:
        blockers.append("No reviewed circuit input voltage range.")
    elif outside := _corners_where(input_v, lambda v: not window[0] <= v <= window[1]):
        blockers.append(f"Input corner(s) {outside} outside the reviewed {window[0]:g}–{window[1]:g} V circuit window.")
    if not any(abs(v - output_v) <= 0.05 for v in facts["output_voltages_v"]):
        blockers.append(f"No reviewed {output_v:g} V output setpoint.")
    limit = facts["output_current_ceiling_a"]
    if limit is None:
        blockers.append("No reviewed circuit output current ceiling.")
    elif load_a > limit + 1e-9:
        blockers.append(f"Requested {load_a:g} A exceeds the reviewed circuit ceiling {limit:g} A.")

    review = _REVIEWS.get(definition.recipe)
    evidence = [review.source] if review else []
    bounds = review.output_bounds_v if review else (None, None)
    out_lo, _, out_hi = _output_corners(bounds, output_v)
    topology = "step-down" if definition.linear_regulator else facts["topology"]
    if topology == "step-down":
        if dropout := _corners_where(input_v, lambda v: v <= out_hi):
            blockers.append(f"Step-down headroom absent at {dropout} for {out_hi:g} V static output.")
    elif topology == "step-up":
        if dropout := _corners_where(input_v, lambda v: v >= out_lo):
            blockers.append(f"Step-up headroom absent at {dropout} for {out_lo:g} V static output.")
    elif topology != "buck-boost":
        blockers.append("No reviewed converter topology to screen input/output headroom.")

    holds = []
    if None in bounds:
        holds.append(
            "Output tolerance: a full static output interval is not qualified; "
            "a missing endpoint uses nominal for planning only."
        )
    if definition.linear_regulator:
        # Bias flows to ground, so all of VIN (not VIN−VOUT) heats the die
        # through that path. Keep an allowance even at light or zero load.
        typical_bias = review.typical_bias_a if review else None
        bias = (
            max(typical_bias, 0.05 * load_a) if typical_bias is not None
            else 0.05 * max(load_a, limit or 0.0)
        )
        current = load_a + bias
        loss_output_v = out_lo
        if review and review.linear_loss_output_v is not None:
            loss_output_v = min(out_lo, review.linear_loss_output_v)
        points = tuple(
            OperatingPoint(v, current, max(0.0, v - loss_output_v) * load_a + v * bias)
            for v in input_v
        )
        holds.append(
            f"Linear regulation: {bias:g} A is a planning bias allowance; no qualified ground-current "
            "and low-side output bounds across line, load and temperature."
        )
    else:
        eta = (review.efficiency_assumption if review else None) or 0.80
        output_w = out_hi * load_a
        input_w = output_w / eta
        loss_w = input_w - output_w
        points = tuple(OperatingPoint(v, input_w / v, loss_w) for v in input_v)
        holds.append(
            f"Efficiency: {eta:.0%} is a planning assumption, not a qualified minimum across VIN, "
            "load and temperature; idle draw is not bounded."
        )

    worst_loss = max(point.loss_w for point in points)
    thermal = review.thermal if review else None
    if thermal:
        if thermal.ceiling_w is not None:
            evidence.append(
                f"The reviewed device ceiling is {thermal.ceiling_w:g} W, not an assembled thermal limit."
            )
            if worst_loss >= thermal.ceiling_w:
                blockers.append(
                    f"Estimated {worst_loss:.3g} W reaches or exceeds the reviewed {thermal.ceiling_w:g} W device ceiling."
                )
        if thermal.junction_max_c is not None and worst_loss > 0:
            theta_max = (thermal.junction_max_c - thermal.ambient_max_c) / worst_loss
            evidence.append(
                f"At {thermal.ambient_max_c:g} °C ambient and {worst_loss:.3g} W planned loss, assembled "
                f"θJA must stay below about {theta_max:.3g} °C/W to keep junction below {thermal.junction_max_c:g} °C."
            )
        if thermal.reference_theta_ja is not None:
            reference_tj = thermal.ambient_max_c + worst_loss * thermal.reference_theta_ja
            evidence.append(
                f"The {thermal.reference_theta_ja:g} °C/W JEDEC reference gives about {reference_tj:.1f} °C junction; "
                "it does not describe the installed board."
            )
    holds.extend((
        "Thermal: installed ambient, derating and temperature rise at worst-case dissipation are not established.",
        "Startup/inrush: source ramp, enable sequencing, prebias, startup into the connected capacitance "
        "and restart/fallback are not established."
        + (f" {review.startup_limit}" if review and review.startup_limit else ""),
        "Transient: peak load, biased capacitance, line/load response and delivery ripple are not established.",
        "Protection: no installed fault, reverse-polarity/backfeed or hot-plug/surge envelope."
        + (f" {review.protection_limit}" if review and review.protection_limit else ""),
    ))
    return EnvelopeAssessment(
        (*blockers, *holds), max(point.input_a for point in points), worst_loss,
        not blockers, points, tuple(evidence),
    )
