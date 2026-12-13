"""Reviewed single-channel current-sense composition, not a previous project."""
from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import ValidationError

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.models import FunctionalSpec, IntentSlot


_AMPLIFIERS = {
    "tlv9062": "TLV9062IDR",
    "tlv9062idr": "TLV9062IDR",
    "mcp6002": "MCP6002-I/SN",
    "mcp6002-i/sn": "MCP6002-I/SN",
    "lm358": "LM358DR",
    "lm358dr": "LM358DR",
}
# The original brief is the eligibility boundary. Unknown text (notably extra
# channels, transfer/rating limits or a different pinout) needs a fresh design.
_FEATURES = (
    r"current[- ]sens(?:e|ing)(?:[- ]conditioning)?",
    r"12\s*v(?:olts?)?\s+dc",
    r"barrel[- ]jack",
    r"4[- ]pins?\s+jst(?:[- ]xh)?\s+connector",
    r"power[- ]led",
    r"reset[- ]button",
)
_AMPLIFIER = re.compile(r"\b(tlv9062(?:idr)?|mcp6002(?:-i/sn)?|lm358(?:dr)?)\b")
_LIMIT = re.compile(r"\b(?:under|below)\s+(\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*"
                    r"(\d+(?:\.\d+)?)\s*mm\b")
_FILLER = frozenset("a an the and with using use based on board add include build design make "
                    "create precision conditioning power input via through powered from dc "
                    "one single channel dimensions size pcb kept".split())
_ELECTRONIC_OWNERS = {
    "op-amp": "SENSE",
    "operational-amplifier": "SENSE",
    "barrel-jack": "INPUT",
    "barrel-jack-connector": "INPUT",
    "jst-connector": "CONNECTOR",
    "jst-xh-connector": "CONNECTOR",
    "led": "INDICATOR",
    "light-emitting-diode": "INDICATOR",
    "push-button": "RESET",
    "pushbutton": "RESET",
    "tactile-switch": "RESET",
}
_BOARD_AXES = {
    "board width": (0,), "board height": (1,),
    "each board dimension": (0, 1), "board dimensions": (0, 1),
}
_BLOCKS = (
    ("INPUT", "power", "Regulate barrel-jack input to 5 V"),
    ("RESET", "power", "Power-cycle the analog rail and isolate the output"),
    ("SENSE", "sense", "Condition one low-side current measurement"),
    ("CONNECTOR", "interface", "Expose input, return and conditioned output"),
    ("INDICATOR", "interface", "Indicate input power"),
)
_ASSUMPTIONS = [
    "Reviewed 5 V current-sense circuit: low-side shunt, conditioned analog output, "
    "and supervised power-cycle reset. JST-XH contacts are shunt input, ground, "
    "conditioned output, and ground. No external loads are powered by the interface.",
]


def _brief_contract(brief: str) -> tuple[str, tuple[float, float] | None] | None:
    text = " ".join(brief.casefold().split())
    matches = _AMPLIFIER.findall(text)
    if len(matches) != 1:
        return None
    text = _AMPLIFIER.sub(" ", text)
    for feature in _FEATURES:
        text, count = re.subn(rf"\b{feature}\b", " ", text)
        if count != 1:
            return None
    sizes = _LIMIT.findall(text)
    if len(sizes) > 1:
        return None
    size = (float(sizes[0][0]), float(sizes[0][1])) if sizes else None
    if size and min(size) < 100:
        return None
    if set(re.findall(r"[a-z]+|\d+", _LIMIT.sub(" ", text))) - _FILLER:
        return None
    return _AMPLIFIERS[matches[0]], size


@dataclass(frozen=True)
class CurrentSensePlan:
    amplifier: str
    obligations: list[dict]
    owners: dict[str, list[str]]

    def spec(self) -> dict:
        blocks = [
            {"name": name, "category": category, "purpose": purpose,
             "obligation_ids": self.owners[name]}
            for name, category, purpose in _BLOCKS
        ]
        if self.owners["BOARD"]:
            blocks.append({"name": "BOARD", "category": "mechanical",
                           "purpose": "Respect the board dimensions", "obligation_ids": self.owners["BOARD"]})
        connections = [
            {"from_block": src, "to_block": dst, "signal_type": kind, "description": description}
            for src, dst, kind, description in (
                ("INPUT", "RESET", "power", "5 V unswitched"),
                ("RESET", "SENSE", "power", "5 V switched analog supply"),
                ("INPUT", "INDICATOR", "power", "5 V indicator supply"),
                ("CONNECTOR", "SENSE", "analog", "Low-side shunt input"),
                ("SENSE", "CONNECTOR", "analog", "Conditioned output"),
            )
        ]
        return FunctionalSpec.model_validate({
            "blocks": blocks, "connections": connections,
            "obligations": self.obligations,
        }).model_dump()

    def architecture(self) -> dict:
        def part(identifier, block, role, family, **fields):
            return {"id": identifier, "sheet": block, "role": role, "family": family,
                    "functional_blocks": [block], "obligation_ids": self.owners[block], **fields}

        requirements = [
            part("jack", "INPUT", "power_input", "barrel-jack", exact_part="DC005", ties={"gnd": "GND"}),
            part("buck", "INPUT", "regulator", "ap63205-5v", exact_part="AP63205WU-7",
                 supply="+12V", obligation_ids=[]),
            part("reset", "RESET", "power_input", "analog-power-cycle-reset", supply="+5V",
                 parameters={"rail_voltage_v": 5.0, "source_current_a": 0.5}),
            part("sense", "SENSE", "analog_block", "analog-conditioner", exact_part=self.amplifier,
                 supply="VDD_ANALOG", supply_bindings={"isolation_vdd": "+5V"}, parameters={
                     "sensor_type": "current-sense", "channel_count": 1, "analog_rail_v": 5.0,
                     "power_cycle_isolation": True, "trim": False,
                 }),
            part("jst", "CONNECTOR", "connector", "jst-xh-connector",
                 exact_part="B4B-XH-A(LF)(SN)", ties={"pin2": "GND", "pin4": "GND"}),
            part("led", "INDICATOR", "user_io", "status-led",
                 parameters={"rail_voltage": 5.0, "led_vf": 2.0, "target_current_ma": 2.0},
                 ties={"drive": "+5V", "gnd": "GND"}),
        ]
        sheets = [
            {"name": name, "stem": name, "role": category, "function": purpose}
            for name, category, purpose in _BLOCKS
        ]
        return ArchitectureIntent.model_validate({
            "sheets": sheets, "requirements": requirements, "mcu_present": False,
            "signals": [
                {"name": name, "from": src, "to": dst}
                for name, src, dst in (
                    ("ISOLATION_RELEASE", "reset.isolation_enable", "sense.isolation_enable"),
                    ("LOAD_RETURN", "jst.pin1", "sense.load_return_in_1"),
                    ("CURRENT_OUT", "sense.analog_out_1", "jst.pin3"),
                )
            ],
            "power": {"rails": {
                "+12V": {"voltage": 12.0, "from": "jack.positive"},
                "+5V": {"voltage": 5.0, "from": "buck.output"},
                "VDD_ANALOG": {"voltage": 5.0, "from": "reset.output"},
            }},
            "obligations": self.obligations, "assumptions": _ASSUMPTIONS,
        }).model_dump(by_alias=True)


def current_sense_plan(intent: dict, brief: str) -> CurrentSensePlan | None:
    contract = _brief_contract(brief)
    if contract is None or not isinstance(intent, dict) or set(intent) - set(IntentSlot.model_fields):
        return None
    try:
        source = IntentSlot.model_validate(intent)
    except ValidationError:
        return None
    amplifier, size = contract
    if source.form_factor is not None:
        return None
    named = {part.casefold().strip() for part in source.named_parts} - {"jst", "jst-xh"}
    if not named or {_AMPLIFIERS.get(part) for part in named} != {amplifier}:
        return None
    owners: dict[str, list[str]] = {
        name: [] for name in ("INPUT", "RESET", "SENSE", "CONNECTOR", "INDICATOR", "BOARD")
    }
    axes_seen = set()
    voltage_seen = pins_seen = False
    for row in source.obligations:
        owner = None
        if row.kind == "physical":
            owner = _ELECTRONIC_OWNERS.get(row.component_class)
        elif row.kind == "quantity" and row.minimum == 1:
            owner = _ELECTRONIC_OWNERS.get(row.subject)
        elif row.kind == "conversion" and (
            row.input_kind.casefold() == "current-sense signal"
            and row.output_kind.casefold() == "conditioned current-sense signal"
            and not re.search(r"\d", row.behavior)
        ):
            owner = "SENSE"
        elif row.kind == "quantitative":
            quantity, unit = row.quantity.casefold(), row.unit.casefold()
            axes = _BOARD_AXES.get(quantity)
            if quantity in {"input voltage", "dc input voltage", "nominal input voltage", "supply voltage"}:
                if row.relation == "equal" and row.value == 12 and unit in {"v", "vdc", "v dc"}:
                    owner = "INPUT"
                    voltage_seen = True
            elif quantity in {"jst connector pins", "connector pins", "jst pin count"}:
                if row.relation == "equal" and row.value == 4 and unit == "pins":
                    owner = "CONNECTOR"
                    pins_seen = True
            elif axes and size and row.relation == "maximum" and unit == "mm":
                if all(row.value == size[axis] for axis in axes):
                    owner = "BOARD"
                    axes_seen.update(axes)
        if owner is None:
            return None
        owners[owner].append(row.original_obligation_id)
    if not (voltage_seen and pins_seen and owners["RESET"] and owners["INDICATOR"]):
        return None
    if size and axes_seen != {0, 1}:
        return None
    return CurrentSensePlan(amplifier, [row.model_dump() for row in source.obligations], owners)
