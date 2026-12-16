from kicraft.design.models import IntentSlot
from kicraft.eval.electrical_interpretation import score


def test_different_units_and_duplicate_facts_are_not_independent_witnesses():
    voltage = dict(kind="quantitative", quantity="supply", relation="equal", value=3.3, unit="V")
    reference = IntentSlot(
        goal="Supply", obligations=[dict(voltage, original_obligation_id="rail")]
    )
    extracted = IntentSlot(
        goal="Supply",
        obligations=[
            dict(voltage, original_obligation_id="input", value=3300, unit="mV"),
            dict(voltage, original_obligation_id="extra", value=5000, unit="mV"),
        ],
    )
    result = score(reference, extracted)
    assert not result["missing"]
    assert result["invented"] == ["extra"]
    assert result["contradictions"] == [["rail", "extra"]]


def test_compatible_bounds_are_not_equal_or_contradictory():
    def voltage(direction, value):
        return IntentSlot(
            goal="Voltage",
            obligations=[
                dict(
                    kind="quantitative",
                    quantity="rail",
                    original_obligation_id="rail",
                    relation=direction,
                    value=value,
                    unit="V",
                )
            ],
        )

    result = score(voltage("minimum", 3), voltage("maximum", 4))
    assert result["missing"] == result["invented"] == ["rail"]
    assert not result["contradictions"]


def test_case_sensitive_si_prefixes_are_not_merged():
    def load(unit):
        return IntentSlot(goal="Load", obligations=[dict(
            kind="quantitative", original_obligation_id="current",
            quantity="output current", relation="equal", value=5, unit=unit,
        )])

    result = score(load("mA"), load("MA"))
    assert result["missing"] == result["invented"] == ["current"]


def test_reversing_a_component_exclusion_is_a_contradiction():
    reference = IntentSlot(
        goal="Passive",
        obligations=[
            dict(kind="negative", absent_class="microcontroller", original_obligation_id="passive")
        ],
    )
    extracted = IntentSlot(
        goal="Passive",
        obligations=[
            dict(kind="physical", component_class="microcontroller", original_obligation_id="cpu")
        ],
    )
    assert score(reference, extracted)["contradictions"] == [["passive", "cpu"]]
