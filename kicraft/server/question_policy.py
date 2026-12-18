"""Dependency-free clarification contract shared with the pinned native runner."""

import re

QUESTION_OPTIONS_INSTRUCTION = (
    "Ask one decision per question, at most three questions. Supply 2–4 distinct, "
    "concise choices in options, with the recommended default first. Keep freeform "
    "answers possible. Never repeat an already answered question. If missing "
    "information is a physical fact rather than a preference, recommend obtaining "
    "that fact rather than inventing it."
)


def normalize_question_options(raw_options) -> list[str]:
    if not isinstance(raw_options, list) or any(not isinstance(o, str) for o in raw_options):
        raise ValueError("Clarification questions require at least two distinct options.")
    options = []
    for raw in raw_options:
        option = raw.strip()[:200]
        if option and option not in options:
            options.append(option)
        if len(options) == 4:
            break
    if len(options) < 2:
        raise ValueError("Clarification questions require at least two distinct options.")
    return options


# These are selectable interface proposals, never source measurements.
# Preserve supplied options on older projects and on reviewed decisions.
_INTERFACE_OPTIONS = {
    "intent.usb-role": ["USB-C for power only", "USB-C for data only", "USB-C for both power and data"],
    "intent.cell-interface": ["Onboard coin-cell holder", "Wired connection", "Specify a connector"],
    "intent.emitter-duty": ["Flash intermittently", "Continuous illumination", "Separate LED supply"],
    "intent.field-supply-source": ["External isolated supply", "Onboard isolated converter"],
}


# Design targets for an unspecified interface, not ratings of real equipment.
# Keep the operating restriction with the value through proposal and replay.
_ENGINEERING_DEFAULTS = {
    "usb-role": "USB-C sink, 5 V power only, no PD or data; stay within default USB power",
    "cell-interface": "Onboard holder for the specified removable cell; no charging",
    "emitter-duty": "Intermittent operation, one emitter at a time, ≤1% duty per emitter; check pulse current",
    "field-supply-source": "Independent external isolated field supply; no working-voltage rating",
    "output-current": "Limit external loads to 100 mA per output; require overcurrent protection",
    "load-voltage": "12 V regulated DC, resistive loads only; exclude inductive transients",
    "servo-supply-voltage": "Separate regulated 5 V servo supply; size for combined stall current",
    "motor-supply-source": "Separate current-limited motor power from logic; preserve specified supply voltage",
    "terminal-supply-role": "Use the stated terminal voltage as the current-limited DC motor supply input, separate from logic",
    "relay-contact-voltage": "12 V DC resistive loads only; no mains switching",
    "relay-contact-current": "100 mA per contact maximum; fuse externally",
    "speaker-impedance": "8 ohm nominal resistive test loads; verify actual impedance before use",
    "crossover-frequency": "2 kHz nominal crossover; verify both drivers cover the overlap",
    "sensor-input-signal": "Dry contact to local return; never apply external voltage",
    "audio-jack-assignment": "One mono input, remaining jacks parallel mono line outputs; high-impedance loads only",
    "radio-region": "Bench operation into a matched dummy load only; no radiated operation authorized",
}


def engineering_default(subject: str) -> str | None:
    return _ENGINEERING_DEFAULTS.get(subject)


def design_assumption(text: str, choice: str, rationale: str, implication: str) -> str:
    return f"{text} → {choice}. Reason: {rationale}. Limit: {implication} (defaulted)"


def permits_switched_bus(source, brief: str) -> bool:
    """A controller bus doesn't imply permission to time-share or add switching.

    Only the bound brief can grant this choice. An inferred assumption, proposal
    or default cannot overrule exclusions or a direct/simultaneous requirement.
    """
    if (any(o.kind == 'negative' for o in source.obligations)
            or source.evidence and (source.evidence.exclusions or source.evidence.contradictions)):
        return False
    terms = (r'(?:(?:i[²2]c|bus)[- ])?(?:segments?|segmentation|mux(?:es)?|multiplexers?)'
             r'|(?:i[²2]c|bus)[- ]switch(?:es|ing)?')
    if not re.search(
        rf'\b(?:(?:{terms}) (?:is |are )?(?:allowed|permitted|acceptable|ok)|'
        rf'(?:allow|permit|may use|can use|use) (?:an? )?(?:{terms}))\b', brief, re.I,
    ):
        return False
    constraints = '\n'.join([brief, source.goal, *source.constraints])
    return not re.search(
        r"\b(?:no|not|never|without|avoid|forbid\w*|prohibit\w*|disallow\w*|don.t|cannot|can.t|"
        r"direct(?:ly)?|unswitched|simultaneous\w*|concurrent\w*|parallel|off[- ]?board|external cable|"
        r"same (?:physical )?(?:i[²2]c )?bus|(?:single|one) (?:shared )?(?:i[²2]c )?(?:segment|bus)|"
        r"spi|fast[- ]mode|(?!100\s*khz)\d+(?:\.\d+)?\s*[km]?hz|"
        r"(?!100\s*pf)\d+(?:\.\d+)?\s*pf)\b", constraints, re.I,
    )


def validate_profile(source, selection, brief: str) -> None:
    """Reject incompatible use even if the interpreter omitted it from obligations."""
    from .composition import (
        reviewed_dualrail, reviewed_environment, reviewed_esp, reviewed_fanout, reviewed_highside, reviewed_ornament, reviewed_radio,
        reviewed_rp2040, reviewed_rs485, reviewed_stm,
    )

    contracts = set(selection.contracts)
    facts = {fact.subject: fact.value for fact in source.evidence.operating_facts
             if fact.strength == "required"}
    if reviewed_highside in contracts and re.search(
        r"\b(?:continuous(?:ly)?|always[- ]on|inductive|PWM|motor|solenoid|inrush)\b", brief, re.I,
    ):
        raise ValueError("Reviewed high-side operation is intermittent and resistive only; no PWM or inrush.")
    requirements = selection.draft.architecture.requirements
    if reviewed_fanout in contracts or any(r.family == "fpc-connector" for r in requirements):
        reviewed_fanout.check_constraints(brief)
    if any(q.subject == "terminal-supply-role" for q in source.evidence.unknowns):
        expected, = (q.values[0] for q in source.evidence.quantities
                     if q.subject == "terminal-voltage" and q.strength == "required")
        entries = {r.id for r in requirements if r.family == "screw-terminal" and r.role == "power_input"}
        rails = selection.draft.architecture.power.rails
        if not any(rail.voltage == expected and rail.from_ref and rail.from_ref.partition(".")[0] in entries
                   for rail in rails.values()):
            raise ValueError(f"Declare the {expected:g} V supply rail from the motor power input screw terminal.")
    if reviewed_dualrail in contracts:
        bonds = re.finditer(
            r"\b(?:non[- ]?isolated|(?:shared|common) input and output (?:ground|return)|"
            r"(?:bond|connect|tie|short|bonded|connected|tied|shorted) (?:the )?(input|output) "
            r"(?:common|ground|return) to (?:the )?(?!\1\b)(?:input|output) (?:common|ground|return))\b",
            brief, re.I,
        )
        if any(not re.search(r"\b(?:not|no|never|without|don't)\s+$", brief[:m.start()], re.I) for m in bonds):
            raise ValueError("The reviewed isolated supply requires separate input and output returns.")
    if reviewed_rs485 in contracts and facts.get("field-supply-source") == "onboard":
        raise ValueError("The reviewed isolation circuit needs two independent external supplies.")
    if reviewed_radio in contracts and ("radio-region" in facts or re.search(
        r"\b(?:outdoor|radiated operation|over[- ]the[- ]air|long[- ]range deployment)\b", brief, re.I
    )):
        raise ValueError("Only conducted bench evaluation is covered; regional operation needs RF review.")
    if reviewed_ornament in contracts and re.search(
        r"\b(?:continuously|continuous illumination|steady[- ]on|always[- ]on|one at a time)\b", brief, re.I
    ):
        raise ValueError("The reviewed cell circuit supports simultaneous brief flashes only.")
    if contracts & {reviewed_stm, reviewed_rp2040} and re.search(
        r"\b(?:power[- ]only|data[- ]only|no (?:USB )?(?:data|VBUS)|USB[- ]C host)\b", brief, re.I
    ):
        raise ValueError("The reviewed USB device requires both VBUS power and data.")
    if reviewed_esp in contracts and re.search(
        r"\b(?:USB(?:[- ]C)? (?:data|programming|serial)|(?:program|debug|flash)(?:ming)? via USB)\b",
        brief, re.I,
    ):
        raise ValueError("The reviewed USB-C input is power only; programming is via UART.")
    if reviewed_environment in contracts and re.search(r"\b5(?:\.0+)?\s*V\b", brief):
        raise ValueError("The reviewed sensor requires a 3.3 V host, not a 5 V connection.")
    if selection.passive == "filter" and re.search(
        r"\b50\s*(?:Ω|ohms?)\s*(?:terminat|match|load)|\bterminat\w* (?:in |at )?50\s*(?:Ω|ohms?)",
        brief, re.I,
    ):
        raise ValueError("The reviewed passive filter requires a high-impedance load, not 50 Ω termination.")
    if selection.passive == "breakout" and re.search(
        r"\b(?:USB4|USB 3\.\d|[0-9]+\s*(?:Gbps|Gbit/s)|impedance[- ]controlled)\b", brief, re.I,
    ):
        raise ValueError("The passive fanout proves contact continuity, not high-speed performance.")


def _header_target(source, question, brief):
    """Offer a custom harness only for an unconstrained, new signal header."""
    if not brief or not re.search(r"\bheader\b", brief, re.I):
        return None
    if re.search(r"\b(?:mate|mating|match|existing|compatible|keyed|standard|shrouded|"
                 r"socket|female|pitch|footprint|pinout|pin order|cable|harness|adapter|"
                 r"reserved|fixed|power|supply|battery|motor|load|shield|voltage)\b"
                 r"|\d\s*(?:[- ]?pins?|mm|inch|V|A|[x×]\s*\d)", brief, re.I):
        return None
    if not re.search(r"\bheader\b", question["text"], re.I) or not re.search(
        r"\b(?:pinout|pin order|pin assignment)\b", question["text"], re.I,
    ):
        return None
    if not any(o.kind == "external_interface" and o.protocol.casefold() in {"spi", "uart", "i2c"}
               for o in source.obligations):
        return None
    for option in question.get("options", ()):
        if match := re.fullmatch(
            r"1\s*[x×]\s*([2-9]|1[0-9]|20),\s*2\.54\s*mm(?: pitch)?[;,]\s*specify pin order\.?", option, re.I,
        ):
            return f"1×{match[1]} 2.54 mm signal header; assign pin order in the wiring map for a new harness"
    return None


def autonomous_cell_mate(source, brief):
    """Assign a board-side mate, not an installed battery or a charging circuit."""
    from kicraft.design.requirements import canonicalize_intent

    decision = next((q for q in source.evidence.unknowns if q.subject == "cell-interface"), None)
    if not decision or re.search(
        r"\b(?:without|no|not|external|off[- ]board|wired|charging|rechargeable|soldered|tabs?|wires?|holder|socket)\b",
        brief, re.I,
    ):
        return source, []
    cells = [row for row in source.obligations if row.kind == "physical"
             and row.component_class in {"battery", "cell", "coin-cell", "coin-cell-battery"}]
    orders = re.findall(r"\bCR\d{4}\b", brief, re.I)
    if len(cells) != 1 or len(orders) != 1:
        return source, []
    replacement = cells[0].model_copy(update={"component_class": "coin-cell-holder"})
    trial = source.model_copy(update={"obligations": [
        replacement if row is cells[0] else row for row in source.obligations
    ]})
    from .composition import resolve_composition

    trial = canonicalize_intent(trial, brief)
    selection = resolve_composition(trial)
    if not selection.complete or not any(
        orders[0].casefold() in getattr(contract, "REMOVABLE_CELLS", ()) for contract in selection.contracts
    ):
        return source, []
    return trial, [design_assumption(
        decision.text, engineering_default(decision.subject), "the reviewed supply includes a matching holder",
        "fit the cell separately and verify polarity before use",
    )]


def autonomous_assumptions(source, questions: list[dict], *, brief: str = "") -> list[str]:
    """Select design conditions, never supply answers to the evidence parser."""
    from .composition import resolve_composition, reviewed_question_offer

    evidence = source.evidence
    if any(" → " in line and "Reason:" in line for line in source.assumptions):
        raise ValueError("The interpretation cannot issue a compiler decision; state operating limits explicitly.")
    conflicts = [*evidence.contradictions, *(q for q in evidence.unknowns if q.reason != "missing")]
    if conflicts:
        raise ValueError(" ".join(q.text for q in conflicts))
    for question in questions:
        if question.get("reconcile_target") or re.search(
            r"\b(?:waive|waiver|override|purchase|order now|authorize|approve|ignore|bypass)\b",
            question["text"], re.I,
        ):
            raise ValueError(f"Separate authorization required: {question['text']}")
    if not questions and not evidence.unknowns:
        return []
    selection = resolve_composition(source)
    covered = {key for module in selection.contracts for key in getattr(module, "PROFILE_DECISIONS", ())}
    lines = []
    for decision in evidence.unknowns:
        if decision.subject in covered:
            continue
        value = engineering_default(decision.subject)
        if not value or selection.complete:
            raise ValueError(f"No verified interface default. {decision.text}")
        lines.append(design_assumption(decision.text, value, "bounded bench design target",
                                       "verify the actual interface against this limit before use"))
    if selection.complete and selection.profile:
        # A provider's menu cannot replace the envelope of a closed circuit.
        # Unspecified performance outside it is explicitly not promised.
        for question in questions:
            if reviewed_question_offer(source, [question], selection=selection):
                reason = "the qualified circuit defines this operating point"
            else:
                reason = "only the reviewed circuit envelope is supported"
            lines.append(design_assumption(question["text"], "Use the reviewed operating profile",
                                           reason, "no additional performance or compatibility claims"))
        return lines
    for question in questions:
        options = question.get("options", ())
        if not options or question.get("reconcile_target"):
            raise ValueError(f"No usable design recommendation. {question['text']}")
        # The compiler's bounded target takes precedence over competing suggestions.
        topics = set(question.get("topics") or ())
        if "supply" in topics and any(q.subject == "terminal-supply-role" for q in evidence.unknowns):
            # Reuse only a question about that same terminal and voltage.
            # A logic supply or phase-current question is a different decision.
            voltage, = (q.values[0] for q in evidence.quantities
                        if q.subject == "terminal-voltage" and q.strength == "required")
            text = question["text"]
            if (re.search(r"\bscrew[- ]terminal\b", text, re.I)
                    and topics == {"supply"}
                    and not re.search(r"\b(?:logic|current|AC|output|battery)\b", text, re.I)
                    and {float(v) for v in re.findall(r"(?<![-.\d])(\d+(?:\.\d+)?)\s*V\b", text, re.I)} == {voltage}):
                topics.add("terminal-supply-role")
        matches = [q for q in evidence.unknowns if q.subject in topics and q.subject not in covered]
        if matches:
            # A generic category such as "load" must not let the model replace
            # an already selected duty cycle with a contradictory second one.
            lines.append(design_assumption(
                question["text"], "; ".join(engineering_default(q.subject) for q in matches),
                "retain the same bounded design target for this interface",
                "no additional operating conditions are authorized",
            ))
            continue
        else:
            choice = next((option for option in options if not re.search(
                r"^(?:yes|no|other|unknown|not sure|TBD)\b|\b(?:check|verify|consult|specify|confirm|"
                r"ask|unsure|waive|ignore|replace|substitute|approve|purchase|mains|unlimited)\b",
                option, re.I,
            )), None)
        if not choice:
            if target := _header_target(source, question, brief):
                lines.append(design_assumption(question["text"], target,
                    "no existing mating pattern requested", "check each pin before connecting; no host compatibility claim"))
                continue
            raise ValueError(f"No bounded design value. {question['text']}")
        lines.append(design_assumption(question["text"], choice,
            "recommended interface target for the proposed circuit",
            "conditional on validation; verify equipment compatibility separately"))
    return lines


def question_options(question: dict) -> list[str]:
    raw = question.get("options") or _INTERFACE_OPTIONS.get(question.get("decision_id"))
    if not raw and (key := question.get("decision_id")) and key.startswith("intent."):
        default = engineering_default(key.removeprefix("intent."))
        if default:
            raw = [default, "Specify another operating point"]
    try:
        return normalize_question_options(raw)
    except ValueError:
        return []


def preference_default(question: dict) -> str | None:
    """A provider's material flag alone cannot authorize an engineering choice."""
    if question.get("material") is not False:
        return None
    choice = suggested_answer(question)
    if not choice:
        return None
    text = question["text"].casefold()
    if not re.search(r"\b(?:legend|silkscreen|silk screen|mask colou?r|font|label style|project name|title|naming)\b", text):
        return None
    if re.search(r"\b(?:rating|pinout|polarity|voltage|current|clearance|safety|warning|certification|"
                 r"substitut\w*|approval|consent|waiver|footprint|package|part number)\b", text + " " + choice.casefold()):
        return None
    return choice


def suggested_answer(question: dict) -> str | None:
    """First bounded choice, never a decision, supplier waiver or user answer."""
    if question.get("reconcile_target") or question.get("stage") != "intent":
        return None
    if key := question.get("decision_id"):
        if key not in _INTERFACE_OPTIONS and not engineering_default(key.removeprefix("intent.")):
            return None
    choices = question_options(question)
    return choices[0] if choices else None
