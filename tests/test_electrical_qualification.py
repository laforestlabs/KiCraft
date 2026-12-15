import pytest

from kicraft.design.lowering import lower_requirement
from kicraft.eval.electrical_qualification import (
    envelope,
    pilot_requests,
    receipt_key,
    stock_status,
    verify_expansion,
)


def test_precision_ladder_requires_both_matching_orders():
    from kicraft.eval.electrical_qualification import verify_ladder

    params = dict(
        bits=8, r=10000, series_exact_part="RT0603BRD0710KL", branch_exact_part="RT0603BRD0720KL"
    )
    request = dict(
        id="ladder",
        sheet="MAIN",
        role="analog_block",
        family="r2r-ladder",
        ports={"digital_inputs": "D0-D7", "analog_output": "OUT"},
        parameters=params,
    )
    ladder = lower_requirement(request)
    verify_ladder(ladder, 8)
    assert [(g.quantity, g.mpn) for g in ladder.groups] == [
        (7, "RT0603BRD0710KL"),
        (9, "RT0603BRD0720KL"),
    ]
    for changed in (
        dict(r=1000),
        dict(two_r_value=21000),
        dict(branch_exact_part="RT0603BRD0710KL"),
        dict(series_exact_part=None),
    ):
        with pytest.raises(ValueError, match="lowerer"):
            lower_requirement({**request, "parameters": params | changed})


def test_controls_and_envelope():
    result = envelope()
    assert result["thermocouple"] == {
        "2.9": False,
        "3": True,
        "3.3": True,
        "3.6": True,
        "3.7": False,
    }
    for request, roles in zip(pilot_requests(), [("bnc",), ("trim_pot", "capacitor")], strict=True):
        verify_expansion(lower_requirement(request), roles)


@pytest.mark.parametrize("damage", ["missing_capacitor", "lookalike", "contact", "connection"])
def test_corrupt_expansion(damage):
    artifact = lower_requirement(pilot_requests()[1])
    if damage == "missing_capacitor":
        artifact.groups = artifact.groups[:1]
    elif damage == "lookalike":
        artifact.groups[1].mpn = "C0805C103K5GACTU"
    elif damage == "contact":
        artifact.pins[0].pin = "2"
    else:
        artifact.pins[-1].net = "IN"
    with pytest.raises(ValueError, match="component set|identity|connection"):
        verify_expansion(artifact, ("trim_pot", "capacitor"))


def test_stock_evidence_not_interchangeable():
    assert stock_status(None, 0, 900, 100) == "missing"
    assert stock_status({"stock": 0}, 0, 900, 100) == "insufficient"
    assert stock_status({"stock": 99}, 899, 900, 100) == "insufficient"
    assert stock_status({"stock": 100}, 899, 900, 100) == "available"
    assert stock_status({"stock": 100}, 900, 900, 100) == "stale"
    assert stock_status({"stock": 0}, 901, 900, 100) == "stale"


def test_each_evidence_change_invalidates_receipt():
    prior = dict(
        implementation="filter@1", assets="drawing-A", rules="1", stock="a", fabrication="profile-A"
    )
    key = receipt_key(**prior)
    for field in prior:
        assert receipt_key(**{**prior, field: "changed"}) != key
