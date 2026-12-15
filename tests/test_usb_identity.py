import pytest

from kicraft.design.models import Architecture, BOM
from kicraft.design.recipes import expand_selections
from kicraft.design.synthesis.autoplacer import usb_routing_contracts
from kicraft.design.usb_identity import USBContractError, canonicalize_usb_identity


def circuit(p, n):
    pair = {"usb_dp": p, "usb_dm": n, "gnd": "GND"}
    return Architecture.model_validate({
        "sheets": [{"name": name, "stem": name, "function": name} for name in ("MCU", "USB")],
        "power_nets": ["GND", "+3V3", "VBUS"],
        "inter_sheet_nets": [
            {"name": net, "endpoints": [{"sheet": sheet, "direction": "bidirectional"}
                                        for sheet in ("MCU", "USB")]}
            for net in (p, n)
        ],
        "requirements": [
            {"id": "core", "sheet": "MCU", "role": "mcu_core", "family": "esp32-s3-module",
             "exact_part": "ESP32-S3-MINI-1", "ports": {**pair, "vdd": "+3V3"},
             "parameters": {"native_usb": True}},
            {"id": "socket", "sheet": "USB", "role": "connector", "family": "usb-c-usb2-device",
             "ports": {**pair, "vbus": "VBUS"}, "parameters": {"series_resistors": False}},
        ],
        "recipe_selections": [
            {"recipe": "esp32-s3-mini-1-minimal@2", "instance": "core", "sheets": {"mcu": "MCU"},
             "port_bindings": {**pair, "vdd": "+3V3"}, "parameters": {"native_usb": True},
             "requirement_ids": ["core"]},
            {"recipe": "usb-c-usb2-device@2", "instance": "usb-front", "sheets": {"power": "USB"},
             "port_bindings": {**pair, "vbus": "VBUS"}, "parameters": {"series_resistors": False},
             "requirement_ids": ["socket"]},
        ],
    })


def expand(arch):
    expansions = expand_selections(arch.recipe_selections)
    return BOM(parts=[part for row in expansions for part in row.parts],
               connections=[net for row in expansions for net in row.connections],
               recipe_ownership=[row.ownership for row in expansions])


@pytest.mark.parametrize(("original", "expected"), [
    (("USB_D_PLUS", "USB_D_MINUS"), ("USB_USB_FRONT_DP", "USB_USB_FRONT_DM")),
    (("DATA+", "DATA-"), ("USB_USB_FRONT_DP", "USB_USB_FRONT_DM")),
    (("USB_DP", "USB_DM"), ("USB_DP", "USB_DM")),
])
@pytest.mark.parametrize("selection_only", [False, True])
def test_usb_identity_reaches_owned_copper_chain(original, expected, selection_only):
    draft = circuit(*original)
    if selection_only:
        draft.requirements = []
        for selection in draft.recipe_selections:
            selection.requirement_ids = []
    arch = canonicalize_usb_identity(draft)
    assert canonicalize_usb_identity(arch) == arch
    assert [row.name for row in arch.inter_sheet_nets] == list(expected)
    for requirement in arch.requirements:
        assert (requirement.ports["usb_dp"], requirement.ports["usb_dm"]) == expected
    contract, = usb_routing_contracts(arch, expand(arch))
    conn, public, phy = contract.segments
    assert [row.id for row in contract.segments] == [
        "connector_esd", "connector_mcu_series", "series_mcu"]
    assert (public.positive_net, public.negative_net) == expected
    assert [ep.pin for ep in conn.positive_from + conn.negative_from] == ["A6", "B6", "A7", "B7"]
    assert [ep.pin for ep in conn.positive_to + conn.negative_to] == ["3", "1"]
    assert [ep.pin for ep in phy.positive_to + phy.negative_to] == ["24", "23"]
    assert conn.positive_net.endswith("usb_conn_DP")
    assert phy.positive_net.endswith("usb_raw_DP")
    assert draft.recipe_selections[0].port_bindings["usb_dp"] == original[0]


def test_inferred_esp32_pair_reaches_router_with_one_termination_pair():
    from kicraft.server.stage_contracts import _normalize_stage_response

    draft = circuit("USB_D_P", "USB_D_N")
    draft.recipe_selections = []
    core, socket = draft.requirements
    core.ports = {"vdd": "+3V3", "gnd": "GND"}
    socket.parameters = {}
    result, _ = _normalize_stage_response("architecture", draft.model_dump(exclude_none=True), {})
    arch = Architecture.model_validate(result)
    contract, = usb_routing_contracts(arch, expand(arch))
    assert [s.id for s in contract.segments] == ["connector_esd", "connector_mcu_series", "series_mcu"]
    assert (contract.segments[1].positive_net, contract.segments[1].negative_net) == (
        "USB_SOCKET_DP", "USB_SOCKET_DM",
    )


def test_draft_without_a_resolvable_phy_cannot_be_committed():
    from kicraft.server.stage_contracts import StageSchemaError, _normalize_stage_response

    draft = circuit("USB_D_P", "USB_D_N")
    draft.recipe_selections = []
    draft.requirements = draft.requirements[1:]
    with pytest.raises(StageSchemaError, match="expected exactly one reviewed native PHY"):
        _normalize_stage_response("architecture", draft.model_dump(exclude_none=True), {})


@pytest.mark.parametrize("recipe", ["stm32f103c8t6-minimal@2", "stm32f103c8t6-minimal@3"])
def test_stm32f103_keeps_existing_connector_owned_series_and_fixed_phy_contacts(recipe):
    from kicraft.design.recipes import apply_architecture_recipe_resolution

    draft = circuit("USB_D_PLUS", "USB_D_MINUS")
    draft.recipe_selections = []
    core, socket = draft.requirements
    core.family = "stm32f103c8"
    core.exact_part = "STM32F103C8T6"
    core.parameters = {}
    socket.parameters = {"series_resistors": True}
    arch = apply_architecture_recipe_resolution(canonicalize_usb_identity(draft))
    phy = next(selection for selection in arch.recipe_selections if selection.instance == "core")
    phy.recipe = recipe
    arch = canonicalize_usb_identity(arch)
    bom = expand(arch)
    [usb] = usb_routing_contracts(arch, bom)
    assert [segment.id for segment in usb.segments] == [
        "connector_esd", "esd_connector_series", "connector_mcu",
    ]
    mcu = next(part for part in bom.parts if part.mpn == "STM32F103C8T6")
    main = usb.segments[-1]
    assert (main.positive_net, main.negative_net) == ("USB_SOCKET_DP", "USB_SOCKET_DM")
    assert [(ep.ref, ep.pin) for ep in main.positive_to + main.negative_to] == [
        (mcu.ref, "33"), (mcu.ref, "32"),
    ]
    assert [next(part.recipe_instance for part in bom.parts if part.ref == ep.ref)
            for ep in main.positive_from + main.negative_from] == ["socket", "socket"]
    pullup = next(part for part in bom.parts if part.recipe_role == "usb_attach_pullup")
    pullup_nets = {ep.pin: net.net_name for net in bom.connections
                   for ep in net.endpoints if ep.ref == pullup.ref}
    assert pullup_nets == {"1": "+3V3", "2": main.positive_net}

    pullup.value = "15k"
    with pytest.raises(USBContractError, match="USB role usb_attach_pullup identity changed"):
        usb_routing_contracts(arch, bom)


@pytest.mark.parametrize(("damage", "code"), [
    ("rail", "usb_contract_binding_mismatch"),
    ("other_half", "usb_contract_binding_mismatch"),
    ("selection", "usb_contract_binding_mismatch"),
    ("polarity", "usb_contract_binding_mismatch"),
    ("reference", "usb_contract_binding_mismatch"),
    ("half", "incomplete_usb_edge"),
    ("unsafe", "usb_contract_binding_mismatch"),
    ("second_phy", "usb_contract_binding_mismatch"),
])
def test_usb_identity_refuses_ambiguous_ownership(damage, code):
    arch = circuit("USB_D_PLUS", "USB_D_MINUS")
    arch.recipe_selections = []
    core, connector = arch.requirements
    if damage == "rail":
        arch.power_nets.append(core.ports["usb_dp"])
    elif damage == "other_half":
        core.ports["aux"] = "USB_SOCKET_DN"
    elif damage == "selection":
        arch.recipe_selections = circuit("USB_DP", "USB_DM").recipe_selections
    elif damage == "polarity":
        core.ports["usb_dp"], core.ports["usb_dm"] = core.ports["usb_dm"], core.ports["usb_dp"]
    elif damage == "reference":
        core.ports["gnd"] = "OTHER_GND"
    elif damage == "half":
        del connector.ports["usb_dm"]
    elif damage == "unsafe":
        core.ports["usb_dm"] = connector.ports["usb_dm"] = "USB_*"
    else:
        arch.requirements.append(core.model_copy(update={"id": "another_core"}))
    with pytest.raises(USBContractError) as raised:
        canonicalize_usb_identity(arch)
    assert raised.value.diagnostic.code == code
    assert raised.value.diagnostic.usb_context.instance


def test_pre_cutover_expanded_pair_refuses_implicit_renaming():
    draft = circuit("USB_D_PLUS", "USB_D_MINUS")
    with pytest.raises(USBContractError) as raised:
        usb_routing_contracts(draft, expand(draft))
    diagnostic = raised.value.diagnostic
    assert diagnostic.code == "usb_contract_rebuild_required"
    assert diagnostic.usb_context.negative_net == "USB_D_MINUS"
    assert "reconstruct from architecture" in diagnostic.message


@pytest.mark.parametrize(("breakage", "kind", "owner"), [
    ("pin", "compiler_defect", "compiler"),
    ("binding", "design_defect", "architecture"),
    ("old", "architecture_rebuild_required", "architecture"),
])
def test_native_build_preserves_usb_owner_and_never_reuses_an_older_check(
    tmp_path, capsys, breakage, kind, owner,
):
    import json

    from kicraft.design.cli_app import main
    from kicraft.design.models import ConversationState
    from kicraft.server.session import run_build_recovery

    arch = (circuit("USB_D_PLUS", "USB_D_MINUS") if breakage == "old"
            else circuit("USB_DP", "USB_DM"))
    bom = expand(arch)
    if breakage == "pin":
        connection = next(row for row in bom.connections if row.net_name == "USB_DP")
        connection.net_name = "BROKEN_DP"
    elif breakage == "binding":
        arch.recipe_selections[0].port_bindings["usb_dm"] = "USB_DP"
        arch.requirements[0].ports["usb_dm"] = "USB_DP"
    state = ConversationState(
        project_stem="NATIVE_USB", intent={"goal": "USB demonstration"},
        functional_spec={"blocks": []}, architecture=arch, bom=bom, wiring_complete=True,
    )
    report = tmp_path / ".kicraft"
    report.mkdir()
    state_path = report / "state.json"
    state_path.write_text(state.model_dump_json())
    out = tmp_path / "generated"
    old_root = out / "NATIVE_USB" / "NATIVE_USB.kicad_sch"
    old_root.parent.mkdir(parents=True)
    old_root.write_bytes(b"schematic from previous attempt")
    events = []
    builds = []

    def build():
        rc = main(["build", str(state_path), str(out), "--engineering-review", "--no-archive"])
        builds.append(rc)
        return rc

    def no_redrive(*_):
        raise AssertionError("this test did not authorize a provider revision")

    result = run_build_recovery(
        tmp_path, "USB demonstration", build, progress=events.append,
        redrive=no_redrive, max_attempts=0,
    )
    assert builds == [5]
    check = json.loads((report / "synthesis_check.json").read_text())
    diagnostic = check["checks"][0]["diagnostic"]
    cause = result["cause"]
    assert (cause["kind"], cause["stage"], cause["owner_stage"]) == (kind, "synthesize", owner)
    assert cause["diagnostic"] == diagnostic
    [notice] = [row for row in events if row["kind"] == "recovery_action"]
    assert notice["diagnostic"] == diagnostic
    assert notice["owner_stage"] == owner
    assert notice["stage"] == "synthesize"
    assert old_root.read_bytes() == b"schematic from previous attempt"
    assert not list(out.rglob("*.kicad_pcb"))
    assert not json.loads((report / "build_gate.json").read_text())["ok"]
    assert "schematics were written" not in capsys.readouterr().err

    abort = run_build_recovery(tmp_path, "USB demonstration", lambda: 1, redrive=no_redrive)
    assert abort["failure_kind"] == "infrastructure"
    assert not abort.get("cause")
