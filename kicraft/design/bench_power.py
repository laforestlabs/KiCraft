"""Finite, review-only source and delivery allocation for the 24 V development circuit."""
from __future__ import annotations

import re

from .models import Architecture, BenchPowerContract, StageDiagnostic, board_copper_layers
from .qwiic import QWIIC_FAMILIES

BENCH_FAMILY = "ylptec-k7803m-3v3-bench-1a"
BENCH_RECIPE = BENCH_FAMILY + "@1"
_DEFAULT_BUCK_FAMILIES = frozenset({
    "voltage-regulator", "buck", "buck-converter", "step-down-converter",
    "tps54331-3v3-shunt-controls",
})
_OPERATING_RESTRICTIONS = (
    "Regulated 24 V bench source, 22.8–25.2 V steady and at most 27 V at turn-on or during operation.",
    "Limit the 24 V source to 1 A; connect and disconnect only when de-energized, correct polarity and common return.",
    "No reverse connection, live mating, long inductive leads, reverse feed, or field surge use.",
)


class BenchPowerError(ValueError):
    def __init__(self, requirement, detail):
        super().__init__(f"{requirement.id}: {detail}")
        self.diagnostic = StageDiagnostic(code="bench_power_envelope_conflict", message=str(self),
                                          severity="repair_required", requirement_id=requirement.id,
                                          sheet=requirement.sheet)


def _intent_row(intent):
    return intent.model_dump() if hasattr(intent, "model_dump") else dict(intent or {})


def _typed_bounds(architecture, requirement_ids):
    seen = set()
    for requirement in architecture.requirements:
        if requirement.id not in requirement_ids:
            continue
        for row in requirement.obligations:
            if row.kind != "quantitative" or row.original_obligation_id in seen:
                continue
            seen.add(row.original_obligation_id)
            quantity = re.sub(r"[-_]+", " ", row.quantity.casefold())
            unit = row.unit.strip().casefold().replace("μ", "u").replace("µ", "u")
            low, high = (row.minimum, row.maximum) if row.relation == "range" else (
                (row.value, None) if row.relation == "minimum" else
                (None, row.value) if row.relation == "maximum" else (row.value, row.value)
            )
            yield quantity, unit, low, high, row.original_obligation_id, requirement.id


def _validate_declared_envelope(architecture, contract, source, converter):
    port_ids = set(contract.accessory_requirements)
    for quantity, unit, low, high, label, owner in _typed_bounds(
        architecture, {contract.input_requirement, contract.converter_requirement, *port_ids},
    ):
        if unit in {"v", "volt", "volts"} and owner == source.id:
            if re.search(r"\b(peak|surge|transient)\b", quantity):
                envelope = (0.0, contract.peak_v)
            elif re.search(r"\b(range|steady|minimum|maximum)\b", quantity):
                envelope = (contract.steady_min_v, contract.steady_max_v)
            elif "voltage" in quantity:
                envelope = (contract.nominal_v, contract.nominal_v)
            else:
                continue
        elif unit in {"°c", "degc", "c", "celsius"} and "ambient" in quantity:
            envelope = (contract.ambient_min_c, contract.ambient_max_c)
        elif unit in {"a", "ma"} and "current" in quantity:
            scale = 1 if unit == "a" else 1e-3
            low = low * scale if low is not None else None
            high = high * scale if high is not None else None
            envelope = (0.0, contract.source_current_limit_a if owner == source.id else
                        contract.accessory_max_each_a if owner in port_ids else
                        contract.rail_limit_a)
        elif unit == "uf" and "capacitance" in quantity and owner in port_ids:
            envelope = (0.0, contract.added_capacitance_uf)
        else:
            continue
        if any(value is not None and not envelope[0] <= value <= envelope[1]
               for value in (low, high)):
            raise BenchPowerError(converter, f"{label!r} exceeds this reviewed bench envelope {envelope!r}")


def prepare_bench_power(architecture: Architecture, intent=None) -> Architecture:
    """Select this family only for its proven entry, load, and construction scope.

    User-named alternatives stay explicit. A previously defaulted converter is
    not an identity request, but live controls, SMT-only requirements or a
    nonmatching electrical topology do not authorize replacing it.
    """
    from .part_identity import reviewed_part

    intent = _intent_row(intent)
    requirements = architecture.requirements
    named_converters = [record for name in intent.get("named_parts") or ()
                        if (record := reviewed_part(name)) and "voltage-regulator" in record.physical_features]
    constraints = " ".join(str(item) for item in intent.get("constraints", []))
    constraints += " " + " ".join(row.feature for row in architecture.obligations if row.kind == "fabrication")
    smt_only = bool(re.search(r"\b(?:smt|smd|surface[- ]mount)[- ]only\b|\bno[- ](?:tht|through[- ]hole)\b",
                              constraints, re.I))
    nonstandard_copper = bool(re.search(r"\b(?:2|3|4)[ -]?oz\b|\bheavy[- ]copper\b", constraints, re.I))
    stronger_environment = bool(re.search(
        r"\b(?:industrial|field)[- ]surge\b|\b(?:hot|live)[- ](?:plug|mat(?:e|ing))\b|"
        r"\breverse[- ]polarity[- ]protect(?:ion|ed)\b", constraints, re.I,
    ))
    chosen = None
    replacement = None
    for converter in (row for row in requirements if row.role == "regulator"):
        explicit_bench = converter.family == BENCH_FAMILY
        if not explicit_bench and converter.family not in _DEFAULT_BUCK_FAMILIES:
            continue
        explicitly_pinned = not explicit_bench and bool(converter.exact_part or named_converters)
        vin, supply, ground = (converter.ports.get(key) for key in ("input", "output", "gnd"))
        source = [row for row in requirements if row.role == "power_input"
                  and row.family == "screw-terminal" and row.ports.get("positive") == vin
                  and row.ports.get("negative") == ground]
        controller = [row for row in requirements if row.role == "mcu_core"
                      and row.family == "esp32-s3-module"
                      and row.exact_part == "ESP32-S3-MINI-1-N8"
                      and row.parameters.get("native_usb") is True
                      and row.ports.get("vdd") == supply and row.ports.get("gnd") == ground]
        qwiic = [row for row in requirements if row.family in QWIIC_FAMILIES
                 and row.ports.get("vcc") == supply and row.ports.get("ground") == ground]
        header = [row for row in requirements if row.family == "pin-header" and row.role == "connector"
                  and len(row.ports) == 6 and row.ports.get("pin5") == ground
                  and row.ports.get("pin6") == supply]
        usb = [row for row in requirements if row.family == "usb-c-usb2-device"
               and row.ports.get("gnd") == ground and row.ports.get("vbus")
               and row.ports["vbus"] not in {vin, supply, ground}]
        led = [row for row in requirements if row.family == "status-led"
               and row.ports.get("gnd") == ground]
        known = {
            converter.id, *(row.id for row in (*source, *controller, *qwiic, *header, *usb, *led)),
        }
        extra_powered = any(
            ({vin, supply} & set(row.ports.values())) and row.id not in known
            and row.family != "i2c-pullups" for row in requirements
        )
        reset = any(any(row.kind == "physical" and row.component_class in {"push-button", "reset-button"}
                        for row in req.obligations) for req in controller)
        four = board_copper_layers([*architecture.obligations, *(intent.get("obligations") or [])]) == 4
        scope = (vin and supply and ground and len({vin, supply, ground}) == 3
                 and architecture.rail_voltages.get(vin) == 24.0 and architecture.rail_voltages.get(supply) == 3.3
                 and all(len(rows) == 1 for rows in (source, controller, qwiic, header, usb, led))
                 and not extra_powered and reset and four)
        controls = (set(converter.ports) - {"input", "gnd", "output"}
                    or any(converter.parameters.get(key) for key in ("enable_control", "reset_control")))
        if scope and stronger_environment:
            raise BenchPowerError(converter, "the requested environment needs coordinated source protection; "
                                  "this restricted development circuit has no reverse/surge rating")
        if explicitly_pinned:
            continue
        if not scope or controls or smt_only or nonstandard_copper:
            if explicit_bench:
                raise BenchPowerError(converter, "the bench converter needs this reviewed 24 V-to-3.3 V "
                                      "four-layer through-hole composition without converter enable/reset")
            continue
        if explicit_bench and converter.exact_part not in (None, "K7803M-1000R3"):
            raise BenchPowerError(converter, "a different explicit converter cannot use the bench module profile")
        if named_converters and any(row.identity != "k7803m-1000r3" for row in named_converters):
            raise BenchPowerError(converter, "the explicit converter conflicts with the bench module profile")
        if chosen is not None:
            raise BenchPowerError(converter, "multiple independent sources cannot use one bench delivery contract")
        chosen = BenchPowerContract(
            input_requirement=source[0].id, converter_requirement=converter.id,
            mcu_requirement=controller[0].id, accessory_requirements=sorted((qwiic[0].id, header[0].id)),
            input_net=vin, supply_net=supply, reference_net=ground,
            nominal_v=24, steady_min_v=22.8, steady_max_v=25.2, peak_v=27,
            connection_mode="power_off", source_current_limit_a=1.0, ambient_min_c=15, ambient_max_c=40,
            mcu_reserve_a=0.600, overhead_reserve_a=0.010, accessory_total_a=0.300,
            accessory_max_each_a=0.150, added_capacitance_uf=100, rail_limit_a=1.0,
            output_min_v=3.05, output_max_v=3.55,
        )
        _validate_declared_envelope(architecture, chosen, source[0], converter)
        parameters = dict(converter.parameters)
        if converter.family == "tps54331-3v3-shunt-controls":
            for key in ("enable_control", "reset_control"):
                if parameters.get(key) is False:
                    del parameters[key]
        replacement = converter.model_copy(update={
            "family": BENCH_FAMILY, "exact_part": None, "parameters": parameters,
        })

    if chosen is None:
        return architecture if architecture.bench_power_contract is None else architecture.model_copy(
            update={"bench_power_contract": None},
        )
    # These are explanatory labels on the replaced default, not input requirements.
    # Do not let them contradict the reviewed operating allocation.
    topologies = {key: (
        "24 V bench input to 3.3 V via K7803M-1000R3; four-layer engineering-review PCB"
        if re.search(r"\b24\s*V\b.*\b3[.]3\s*V\b.*\b0[.]5\s*A\b", value, re.I) else value
    ) for key, value in architecture.topologies.items()}
    sheets = [
        sheet.model_copy(update={"function": re.sub(
            r"\bat 0[.]5\s*A\b", "within the bounded bench load allocation", sheet.function, flags=re.I,
        )}) if sheet.stem == replacement.sheet else sheet
        for sheet in architecture.sheets
    ]
    assumptions = [line for line in architecture.assumptions
                   if not (line.rstrip().endswith("(defaulted)") and re.search(r"\bTPS54331\b", line, re.I))]
    return architecture.model_copy(update={
        "bench_power_contract": chosen,
        "requirements": [replacement if row.id == chosen.converter_requirement else row for row in requirements],
        "recipe_selections": [s for s in architecture.recipe_selections
                              if chosen.converter_requirement not in s.requirement_ids or s.recipe == BENCH_RECIPE],
        "topologies": topologies,
        "sheets": sheets,
        "assumptions": list(dict.fromkeys([*assumptions, *_OPERATING_RESTRICTIONS])),
    })
