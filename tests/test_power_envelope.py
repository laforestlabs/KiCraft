import pytest

from kicraft.design.power_envelope import assess, output_corners
from kicraft.design.recipe_versions import K7803M_PRODUCTION_RECIPE
from kicraft.design.recipes.registry import get_recipe


def test_switcher_plans_for_low_line_but_does_not_qualify_a_range():
    result = assess(get_recipe("ap63203-3v3@2"), input_v=(4.3, 12.0, 28.0), output_v=3.3, load_a=1.0)
    assert result.compatible and not result.qualified
    # Use the reviewed high static setpoint, not the nominal 3.3 V or the source's nominal voltage.
    assert [p.input_a for p in result.points] == pytest.approx([3.33 / (0.8 * v) for v in (4.3, 12.0, 28.0)])
    assert result.input_a == pytest.approx(3.33 / (0.8 * 4.3))
    assert result.loss_w == pytest.approx(3.33 * (1 / 0.8 - 1))
    assert {hold.split(":", 1)[0] for hold in result.holds} >= {
        "Efficiency", "Thermal", "Startup/inrush", "Transient", "Protection",
    }
    assert any("No hot-plug/surge or reverse-input protection is fitted" in hold for hold in result.holds)


@pytest.mark.parametrize(("vin", "point"), [((4.29, 12.0, 28.0), "minimum"), ((4.3, 12.0, 28.01), "maximum")])
def test_nominal_voltage_cannot_hide_an_unreviewed_line_corner(vin, point):
    result = assess(get_recipe("ap63203-3v3@2"), input_v=vin, output_v=3.3, load_a=0.1)
    assert not result.compatible and not result.qualified
    assert any(point in hold and "circuit window" in hold for hold in result.holds)


def test_inconsistent_nominal_corner_is_not_an_envelope():
    result = assess(get_recipe("ap63203-3v3@2"), input_v=(4.3, 30.0, 28.0), output_v=3.3, load_a=0.1)
    assert not result.compatible and not result.qualified
    assert "ordered" in result.holds[0]


def test_output_corners_retain_known_static_tolerances_and_disclose_missing_bounds():
    buck = get_recipe("ap63203-3v3@2")
    assert output_corners(buck, 3.3) == (3.3, 3.3, 3.33)
    assessment = assess(buck, input_v=(4.3, 12.0, 28.0), output_v=3.3, load_a=0.4)
    assert any(h.startswith("Output tolerance:") for h in assessment.holds)

    buck = get_recipe("tlv62569-3v3@4")
    assert output_corners(buck, 3.3) == (3.208, 3.3, 3.450)
    assessment = assess(buck, input_v=(4.5, 5.0, 5.5), output_v=3.3, load_a=0.4)
    assert not any(h.startswith("Output tolerance:") for h in assessment.holds)
    assert not assessment.qualified


def test_regulated_setpoint_is_not_a_passthrough_label():
    definition = get_recipe("ap63205-5v@3")
    low_line = assess(definition, input_v=(5.0, 7.0, 9.0), output_v=5.0, load_a=0.5)
    wrong_output = assess(definition, input_v=(6.0, 7.0, 9.0), output_v=3.3, load_a=0.5)
    assert not low_line.compatible and any("headroom absent at minimum 5 V" in h for h in low_line.holds)
    assert not wrong_output.compatible and any("3.3 V output setpoint" in h for h in wrong_output.holds)


def test_linear_bias_is_drawn_from_input_and_dissipated_at_full_vin():
    result = assess(get_recipe("mcp1700-3v3@4"), input_v=(4.3, 5.0, 6.0), output_v=3.3, load_a=0.075)
    assert result.compatible and not result.qualified
    assert result.input_a == pytest.approx(0.07875)
    # Both the pass loss and ground-current loss increase with VIN.
    assert [p.loss_w for p in result.points] == pytest.approx([
        (v - 3.2) * 0.075 + v * 0.00375 for v in (4.3, 5.0, 6.0)
    ])
    assert result.loss_w == pytest.approx(0.2325)
    assert any("assembled θJA must stay below about 366 °C/W" in item for item in result.evidence)
    assert any("212 °C/W JEDEC reference" in item and "89.3 °C" in item for item in result.evidence)
    assert any("installed ambient" in hold for hold in result.holds)


def test_linear_idle_planning_counts_bias_without_claiming_a_limit():
    result = assess(get_recipe("me6211-3v3@3"), input_v=(4.3, 5.0, 6.0), output_v=3.3, load_a=0.0)
    assert result.compatible and not result.qualified
    assert result.input_a == pytest.approx(40e-6)
    assert result.loss_w == pytest.approx(6 * 40e-6)
    assert any("no qualified ground-current" in hold for hold in result.holds)


def test_package_headline_does_not_override_derated_circuit_limits():
    result = assess(get_recipe("me6211-3v3@3"), input_v=(4.3, 5.0, 6.0), output_v=3.3, load_a=0.12)
    assert not result.compatible
    assert any("circuit ceiling 0.05 A" in hold for hold in result.holds)
    assert any("0.3 W device ceiling" in hold for hold in result.holds)


def test_recipe_efficiency_assumption_is_not_a_source_reservation_or_a_guarantee():
    definition = get_recipe("tps62162-usb-bench-buck@2")
    result = assess(definition, input_v=(4.6, 5.0, 5.25), output_v=3.3, load_a=0.6)
    assert result.compatible and not result.qualified
    assert result.input_a == pytest.approx(3.399 * 0.6 / (4.6 * 0.75))
    assert result.input_a < definition.supply_current_reservations_a["input"]
    assert any("75% is a planning assumption" in hold for hold in result.holds)


def test_step_up_uses_the_lowest_source_and_checks_high_line_headroom():
    boost = get_recipe("lm2577t-adj-2s-12v-boost@2")
    result = assess(boost, input_v=(6.0, 7.4, 8.4), output_v=12.0, load_a=0.5)
    invalid = assess(boost, input_v=(6.0, 7.4, 11.7), output_v=12.0, load_a=0.5)
    assert result.compatible and not result.qualified
    assert result.input_a == pytest.approx(12.456 * 0.5 / (6.0 * 0.75))
    assert not invalid.compatible and any("Step-up headroom absent at maximum" in h for h in invalid.holds)


def test_reviewed_four_switch_converter_can_cross_its_setpoint():
    result = assess(
        get_recipe("tps552892-5v-2a@2"), input_v=(4.75, 5.0, 5.25), output_v=5.0, load_a=2.0,
    )
    assert result.compatible and not result.qualified
    assert result.input_a == pytest.approx(10.0 / (4.75 * 0.85))
    assert any("4.47 V" in hold and "ramp or recovery" in hold for hold in result.holds)
    assert any("not a 5 V load clamp" in hold for hold in result.holds)


def test_module_requires_startup_evidence_and_the_fitted_high_line_network():
    definition = get_recipe(K7803M_PRODUCTION_RECIPE)
    result = assess(definition, input_v=(6.0, 24.0, 29.9), output_v=3.3, load_a=0.5)
    high_line = assess(definition, input_v=(6.0, 24.0, 30.0), output_v=3.3, load_a=0.5)
    assert result.compatible and not result.qualified
    assert any("Startup/inrush" in hold and "680 µF" in hold for hold in result.holds)
    assert not high_line.compatible and any("maximum 30 V" in hold for hold in high_line.holds)
