"""Architecture must distinguish regulator EN from a power LED's CTRL pin."""

import pytest

from kicraft.design.architecture_intent import ArchitectureIntentError, derive_architecture
from kicraft.design.models import BOM
from kicraft.design.recipes import apply_architecture_recipe_resolution
from kicraft.server.stage_work_units import probe_architecture_construction


def _host_power_intent(*, control_rail: str, target: str) -> dict:
    requirements = [
        {
            "id": "host", "sheet": "POWER", "role": "power_input", "family": "pin-header",
            "parameters": {"rows": 1, "gender": "male"},
            "ties": {"pin1": "+5V", "pin2": "GND"},
        },
        {
            "id": "buck", "sheet": "POWER", "role": "regulator", "family": "tlv62569-3v3",
            "supply": "+5V",
        },
        {
            "id": "enable_jumper", "sheet": "POWER", "role": "user_io", "family": "switch-input",
            "supply": control_rail, "parameters": {"pull_policy": "external", "active_level": "high"},
            "obligation_ids": ["enable-control"],
        },
    ]
    if target == "power_led":
        requirements.append({
            "id": "power_led", "sheet": "POWER", "role": "driver", "family": "3w-power-led",
            "exact_part": "AL8860-3W-POWER-LED", "supply": "+5V",
        })
    return {
        "topologies": {"POWER": "Host power and removable enable jumper"},
        "mcu_present": False,
        "power": {"rails": {
            "+5V": {"voltage": 5.0, "from": "host.pin1"},
            "+3V3": {"voltage": 3.3, "from": "buck.output"},
        }},
        "sheets": [{
            "name": "POWER", "stem": "POWER", "role": "regulator", "function": "Host power and logic supply.",
        }],
        "requirements": requirements,
        "signals": [{"name": "ENABLE", "from": "enable_jumper.signal", "to": f"{target}.enable"}],
        "obligations": [{
            "kind": "adjustability", "original_obligation_id": "enable-control",
            "parameter": "enable", "mechanism": "jumper",
        }],
    }


@pytest.mark.parametrize(("rail", "voltage"), [("+3V3", 3.3), ("+5V", 5.0)])
def test_al8860_direct_rail_jumper_is_refused_with_ctrl_specific_guidance(rail, voltage):
    with pytest.raises(ArchitectureIntentError) as rejected:
        derive_architecture(_host_power_intent(control_rail=rail, target="power_led"))

    (diagnostic,) = [row for row in rejected.value.diagnostics if row.code == "unsafe_enable_jumper_control"]
    assert diagnostic.requirement_id == "enable_jumper"
    assert {"target_recipe=al8860-3w-power-led@1", f"control_voltage={voltage}"} <= set(diagnostic.evidence)
    assert "CTRL" in diagnostic.message
    assert "open-drain" in diagnostic.message


def test_independently_sourced_jumper_still_builds_regulator_enable_and_default_off_pull(tmp_path):
    architecture = apply_architecture_recipe_resolution(
        derive_architecture(_host_power_intent(control_rail="+5V", target="buck"))
    )
    bom = BOM.model_validate(probe_architecture_construction(
        {"architecture": architecture.model_dump(mode="json")}, project_root=tmp_path,
    ))
    (host,) = [part for part in bom.parts if part.lowering_requirement_id == "host"]
    (jumper,) = [part for part in bom.parts if part.lowering_role == "jumper"]
    (pulldown,) = [part for part in bom.parts if part.lowering_role == "pulldown"]
    (regulator,) = [part for part in bom.parts if part.mpn == "TLV62569DBVR"]
    nets = {(ep.ref, ep.pin): row.net_name for row in bom.connections for ep in row.endpoints}

    assert jumper.mpn == "TSW-102-07-G-S"
    assert nets[host.ref, "1"] == nets[jumper.ref, "2"] == nets[regulator.ref, "4"] == "+5V"
    assert nets[jumper.ref, "1"] == nets[pulldown.ref, "2"] == nets[regulator.ref, "1"] == "ENABLE"
    assert nets[pulldown.ref, "1"] == nets[regulator.ref, "2"] == "GND"
