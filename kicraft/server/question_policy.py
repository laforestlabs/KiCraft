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


def question_options(question: dict) -> list[str]:
    raw = question.get("options") or _INTERFACE_OPTIONS.get(question.get("decision_id"))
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
    if question.get("decision_id") and question["decision_id"] not in _INTERFACE_OPTIONS:
        return None
    choices = question_options(question)
    return choices[0] if choices else None
