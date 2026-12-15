import pytest

from kicraft.design.bench_power import prepare_bench_power
from kicraft.design.models import BOM, ConversationState, PinEndpoint
from kicraft.design.qwiic import derive_qwiic_contracts
from kicraft.design.recipes import apply_architecture_recipe_resolution
from kicraft.design.synthesis.bench_power import bench_power_defects, reviewed_bench_power
from kicraft.design.synthesis.emitter import _reviewed_operating_notes
from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
from kicraft.design.synthesis.silk_plan import required_labels
from kicraft.server.stage_work_units import probe_architecture_construction
from test_bench_power_selection import bench_architecture


@pytest.fixture(scope="module")
def composed_bench():
    arch = bench_architecture()
    mcu = arch.requirements[2]
    mcu.ports.update({"sda": "SDA", "scl": "SCL", "output_led": "OUT",
                      **{f"output_aux_{i}": f"OUT{i}" for i in range(1, 5)}})
    mcu.interfaces = ["i2c_controller", "usb_device"]
    led = next(r for r in arch.requirements if r.family == "status-led")
    led.parameters.update(rail_voltage=3.3, led_vf=2.0, target_current_ma=2.0)
    arch = derive_qwiic_contracts(apply_architecture_recipe_resolution(prepare_bench_power(arch)))
    return arch, BOM.model_validate(probe_architecture_construction({"architecture": arch.model_dump()}))


def test_bench_notes_report_graph_and_unperformed_procedure_off_silk(composed_bench):
    from kicraft.server.web import _project_assurance

    arch, bom = composed_bench
    assert bench_power_defects(arch, bom, transfer=False) == []
    assert bench_power_defects(arch, bom, transfer=True) == []
    evidence = reviewed_bench_power(arch, bom)
    assert 0.009 < evidence.overhead_a < 0.010
    state = ConversationState(architecture=arch, bom=bom, wiring_complete=True)
    (fact,) = [row for row in reviewed_interface_facts(state) if row["kind"] == "power_input"]
    assert fact["ref"] == evidence.terminal_ref
    assert fact["pins"] == [{"pin": "1", "text": "+24V", "net": "VIN24"},
                            {"pin": "2", "text": "GND", "net": "GND"}]
    notes = " ".join(fact["notes"])
    for detail in ("27 V", "910 mA simultaneous", "90 mA headroom", "≤150 mA", "≤100 µF",
                   "Bench acceptance not performed", "CHIP_PU stays low ≥50 µs"):
        assert detail in notes
    assert any("120 mVpp ripple" in row for row in _reviewed_operating_notes(arch, bom))
    labels = [label for label in required_labels(state) if label.anchor.ref == fact["ref"]]
    assert [label.text for label in labels] == ["POWER IN", ""]
    assurance = _project_assurance(status="done", derived={"wiring": "done"},
                                   signals={"state": state.model_dump(mode="json")})
    assert any("Bench acceptance not performed" in row for row in assurance["assumptions"])
    assert any("have not been measured" in row for row in assurance["limitations"])


@pytest.mark.parametrize(("field", "value", "transfer", "diagnostic"), [
    ("peak_v", 27.001, False, "27 V peak"),
    ("accessory_total_a", 0.301, True, "300 mA accessories"),
    ("overhead_reserve_a", 0.001, True, "beyond the 1 mA reserve"),
    ("added_capacitance_uf", 101, True, "100 µF added"),
])
def test_bench_envelope_is_reproved(composed_bench, field, value, transfer, diagnostic):
    arch, bom = composed_bench
    broken = arch.model_copy(update={"bench_power_contract": arch.bench_power_contract.model_copy(
        update={field: value},
    )})
    assert diagnostic in bench_power_defects(broken, bom, transfer=transfer)[0]
    assert reviewed_bench_power(broken, bom) is None


@pytest.mark.parametrize(("owner", "pin", "from_net", "to_net", "transfer"), [
    ("source", "1", "VIN24", "+3V3", False),
    ("input_cap", "2", "GND", "+3V3", False),
    ("aux", "5", "GND", "VBUS", True),
    ("esd", "5", "VBUS", "+3V3", True),
    ("vbus_clamp_bypass", "1", "VBUS", "VIN24", False),
    ("vbus_clamp_bypass", "1", "VBUS", "+3V3", True),
    ("vbus_clamp_bypass", "2", "GND", "+3V3", True),
])
def test_bench_rejects_tampered_actual_contacts(composed_bench, owner, pin, from_net, to_net, transfer):
    arch, bom = composed_bench
    broken = bom.model_copy(deep=True)
    part = next(p for p in broken.parts if owner in (p.recipe_role, p.lowering_requirement_id))
    endpoint = PinEndpoint(ref=part.ref, pin=pin)
    next(n for n in broken.connections if n.net_name == from_net and endpoint in n.endpoints).endpoints.remove(endpoint)
    next(n for n in broken.connections if n.net_name == to_net).endpoints.append(endpoint)
    assert bench_power_defects(arch, broken, transfer=transfer)
    if transfer:
        assert bench_power_defects(arch, broken, transfer=False) == []
    assert not any(fact["notes"] for fact in reviewed_interface_facts(
        ConversationState(architecture=arch, bom=broken)
    ) if fact["kind"] == "power_input")


@pytest.mark.parametrize("changes", [
    {"assembly": False}, {"mpn": "CL10B104KB8NNND"}, {"lcsc": "C385906"},
    {"symbol": "Device:R"}, {"footprint": "Capacitor_SMD:C_0805_2012Metric"},
    {"value": "10nF"}, {"lcsc": None, "sourcing_note": "LCSC C385906"},
    {"lcsc": "C1591", "sourcing_note": "LCSC C385906"},
])
def test_bench_rejects_changed_clamp_bypass(composed_bench, changes):
    arch, bom = composed_bench
    broken = bom.model_copy(deep=True)
    cap = next(p for p in broken.parts if p.recipe_role == "vbus_clamp_bypass")
    for field, value in changes.items():
        setattr(cap, field, value)
    assert reviewed_bench_power(arch, broken) is None


@pytest.mark.parametrize("extra", [True, False])
def test_bench_rejects_extra_vbus_contact_or_open_return(composed_bench, extra):
    arch, bom = composed_bench
    broken = bom.model_copy(deep=True)
    cap = next(p for p in broken.parts if p.recipe_role == "vbus_clamp_bypass")
    if extra:
        next(n for n in broken.connections if n.net_name == "VBUS").endpoints.append(
            PinEndpoint(ref="C999", pin="1"))
    else:
        next(n for n in broken.connections if n.net_name == "GND").endpoints.remove(
            PinEndpoint(ref=cap.ref, pin="2"))
    assert reviewed_bench_power(arch, broken) is None


def test_bench_rejects_mismatched_fitted_capacitor_catalog_identity(composed_bench):
    arch, bom = composed_bench
    broken = bom.model_copy(deep=True)
    next(part for part in broken.parts if part.recipe_role == "input_cap").lcsc = "C385906"
    assert "selected catalog ID conflicts" in bench_power_defects(arch, broken, transfer=False)[0]


def test_bench_profile_cannot_outlive_compiler_contract(composed_bench):
    arch, bom = composed_bench
    legacy = arch.model_copy(update={"bench_power_contract": None})
    assert "reconstruct architecture" in bench_power_defects(legacy, bom, transfer=False)[0]


def test_bench_release_config_is_bound_to_the_verified_contact_refs(composed_bench):
    from types import SimpleNamespace
    from kicraft.design.cli_app import _require_bench_power_authority
    from kicraft.design.synthesis.bench_power import bench_power_copper_refs

    arch, bom = composed_bench
    state = SimpleNamespace(architecture=arch, bom=bom)
    refs = bench_power_copper_refs(arch, bom)
    config = {"bench_power_contract": arch.bench_power_contract.model_dump(mode="json"),
              "bench_power_copper_refs": refs}
    assert _require_bench_power_authority(state, config)
    with pytest.raises(ValueError, match="references differ"):
        _require_bench_power_authority(state, dict(config, bench_power_copper_refs=dict(refs, module=refs["mcu"])))
