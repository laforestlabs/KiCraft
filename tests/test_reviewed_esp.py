from pathlib import Path

import pytest

from kicraft.design.models import Architecture, ConversationState, IntentSlot, PinEndpoint
from kicraft.design.reviewed_esp import prepare, verify
from kicraft.design.synthesis.autoplacer import _recipe_local_bypasses
from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.silk_plan import required_labels
from kicraft.design.synthesis.validation import check_mcu_programming_access
from kicraft.server.reviewed_filter import _construct

_ROOT = Path(__file__).resolve().parents[1]


def _intent(module="ESP32-S3-WROOM-1-N8R8"):
    return IntentSlot(
        goal="Build a USB-C powered environmental recorder and status indicator",
        named_parts=[module, "BME280", "USB-C"],
        obligations=[
            dict(kind="physical", component_class=kind, original_obligation_id=kind)
            for kind in ("microcontroller", "environmental-sensor", "usb-c-receptacle", "status-led")
        ],
    )


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    source = _intent()
    architecture, bom = _construct(source, tmp_path_factory.mktemp("esp"), prepare(source))
    return Architecture.model_validate(architecture), bom


def test_explicit_unqualified_module_is_not_replaced():
    with pytest.raises(ValueError, match="unreviewed ESP32 sensor order"):
        prepare(_intent("ESP32-S3-WROOM-1-N16R8"))


def test_boot_reset_uart_are_labelled_only_with_real_paths(compiled):
    arch, bom = compiled
    refs = {p.recipe_role: p.ref for p in bom.parts}
    state = ConversationState(architecture=arch, bom=bom)
    labels = {label.anchor.ref: label.text for label in required_labels(state) if label.text}
    assert labels[refs["boot_button"]] == "BOOT"
    assert labels[refs["reset_button"]] == "RESET"
    assert labels[refs["connector"]] == "USB 5V IN"
    uart, = (fact for fact in reviewed_interface_facts(state) if fact["ref"] == refs["program_header"])
    assert [pin["text"] for pin in uart["pins"]] == ["VTREF", "GND", "TX", "RX", "EN", "BOOT"]

    damaged = bom.model_copy(deep=True)
    tx = PinEndpoint(ref=refs["program_header"], pin="3")
    wire = next(n for n in damaged.connections if tx in n.endpoints)
    wire.endpoints.remove(tx)
    assert not check_mcu_programming_access(damaged, arch).ok
    assert refs["program_header"] not in {
        fact["ref"] for fact in reviewed_interface_facts(ConversationState(architecture=arch, bom=damaged))
    }


def test_real_buck_inductor_required_for_uart_supply(compiled):
    arch, bom = compiled
    assert check_mcu_programming_access(bom, arch).ok
    damaged = bom.model_copy(deep=True)
    next(p for p in damaged.parts if p.recipe_role == "inductor").assembly = False
    assert not check_mcu_programming_access(damaged, arch).ok


@pytest.mark.parametrize("role,pin", [("sensor", "5"), ("led_limit", "1"), ("entry_switch", "4")])
def test_no_disconnected_contacts_in_sensor_status_or_inrush_support(compiled, role, pin):
    _, bom = compiled
    damaged = bom.model_copy(deep=True)
    part = next(p for p in damaged.parts if p.recipe_role == role)
    endpoint = PinEndpoint(ref=part.ref, pin=pin)
    next(n for n in damaged.connections if endpoint in n.endpoints).endpoints.remove(endpoint)
    with pytest.raises(ValueError, match="incorrect USB, regulation"):
        verify(damaged)


def test_layout_preserves_sheet_owners_and_sensor_bypass_pad_pairs(compiled):
    arch, bom = (obj.model_copy(deep=True) for obj in compiled)
    assert isolate_owned_blocks(bom, arch) == []
    roles = {p.ref: p.recipe_role for p in bom.parts}
    spec = {roles[row["bypass_ref"]]: row for row in _recipe_local_bypasses(arch, bom)}
    for role, power, ground in (("sensor_vdd", "8", "7"), ("sensor_vddio", "6", "1")):
        row = spec[role]
        assert roles[row["owner_ref"]] == "sensor"
        assert row["pin_pairs"] == [[power, "1"]]
        assert row["ground_return"]["owner_pin"] == ground
    assert roles[spec["inductor"]["owner_ref"]] == "converter"
    assert spec["inductor"]["pin_pairs"] == [["7", "1"]]


def test_wroom_keeps_all_copper_and_components_out_on_four_layers(compiled, tmp_path):
    pcbnew = pytest.importorskip("pcbnew")
    from kicraft.autoplacer.hardware.keepout_extract import review_esp_antenna_keepout
    from kicraft.design.synthesis.kicad_pcb_stub import write_empty_pcb

    _, bom = compiled
    ref = next(p.ref for p in bom.parts if p.recipe_role == "mcu")
    path = write_empty_pcb(tmp_path, "sensor", bom, project_root=_ROOT, copper_layers=4)
    board = pcbnew.LoadBoard(str(path))
    fp = next(p for p in board.GetFootprints() if p.GetReference() == ref)
    zone, = (z for z in fp.Zones() if z.GetIsRuleArea())
    assert set(zone.GetLayerSet().Seq()) == {pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu}
    assert zone.GetDoNotAllowFootprints() and zone.GetDoNotAllowPads()
    zone.SetDoNotAllowPads(False)
    with pytest.raises(ValueError, match="reviewed ESP antenna rule area"):
        review_esp_antenna_keepout(board)
