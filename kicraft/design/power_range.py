"""Required DC input envelopes, separate from nominal rail voltages."""

from collections.abc import Iterable, Iterator

from .models import RequirementObligation
from .requirements import _obligation_quantity

INPUT_VOLTAGE_SUBJECTS = frozenset({"input-voltage", "regulator-input-voltage"})


def required_input_voltage_ranges(
    obligations: Iterable[RequirementObligation],
) -> Iterator[tuple[str, tuple[float, float]]]:
    for row in obligations:
        if row.kind != "quantitative" or row.relation != "range":
            continue
        subject, _, values, unit = _obligation_quantity(row)
        if subject in INPUT_VOLTAGE_SUBJECTS and unit == "V":
            low, high = values
            yield row.original_obligation_id, (low, high)


def input_voltage_range_unqualified(bounds: tuple[float, float]) -> str:
    low, high = bounds
    return (
        f"The required {low:g}–{high:g} V input range lacks whole-path qualification: "
        "the rated inlet and connected loads, steady-state protection conditions, "
        "and worst-case dissipation under the full load must be established together. "
        "A single nominal voltage does not satisfy this requirement."
    )
