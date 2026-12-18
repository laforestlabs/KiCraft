"""Offline, natural-brief-to-committed-graph check of a new mixed composition."""

import json
from collections import deque
from pathlib import Path

import pytest

from kicraft.design.models import ConversationState
from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.parts_library import jlcparts, lcsc_retail
from kicraft.server.electrical_session import CONFIRM, ElectricalAuthorityError, verify_saved
from kicraft.server.session import run_session
from kicraft.server.stage_meter import chat_dispatched, draft_completed
from test_inventory import _catalog, _reading, frozen  # noqa: F401 - pytest fixture


_BRIEF = (
    "Build a passive RC low-pass for analog signals, with exactly two BNC jacks "
    "and a trim pot to adjust the cutoff frequency. On the same board include "
    "a separate continuity-check coupon: exposed test pads joined only to each "
    "other, with no connection to the filter. No microcontroller."
)


def _intent():
    return {
        "goal": _BRIEF,
        "project_stem": "FILTER_COUPON",
        "named_parts": ["BNC"],
        "constraints": [
            "Exactly two BNC jacks; passive and no microcontroller.",
            "A trim potentiometer adjusts the low-pass cutoff frequency.",
            "The linked continuity test pads are electrically isolated from the filter.",
        ],
        "obligations": [
            {"kind": "physical", "original_obligation_id": "coax", "component_class": "bnc-connector"},
            {"kind": "quantity", "original_obligation_id": "coax_count", "subject": "bnc-connector", "minimum": 2},
            {"kind": "physical", "original_obligation_id": "trimmer", "component_class": "trim-potentiometer"},
            {"kind": "adjustability", "original_obligation_id": "cutoff", "parameter": "cutoff frequency",
             "mechanism": "trim potentiometer"},
            {"kind": "conversion", "original_obligation_id": "filtering", "input_kind": "analog signal",
             "output_kind": "filtered analog low-pass signal", "behavior": "passive RC low-pass filtering"},
            {"kind": "negative", "original_obligation_id": "passive", "absent_class": "microcontroller"},
            {"kind": "physical", "original_obligation_id": "coupon", "component_class": "test-point"},
        ],
    }


def _fragment(requirement_id="continuity_source"):
    return {
        "blocks": [
            {"name": "PROBE SEND", "category": "interface",
             "purpose": "Exposed probe pad for injecting a continuity check"},
            {"name": "PROBE RETURN", "category": "interface",
             "purpose": "Exposed peer pad for observing continuity"},
        ],
        "connections": [{"from_block": "PROBE SEND", "to_block": "PROBE RETURN",
                         "signal_type": "analog", "description": "Isolated copper continuity link"}],
        "sheets": [{"name": "CONTINUITY", "stem": "CONTINUITY", "role": "coupon",
                    "function": "Two linked probe pads isolated from the filter"}],
        "requirements": [{
            "id": ident, "sheet": "CONTINUITY", "role": "user_io",
            "family": "test-point", "functional_blocks": [block],
            "declared_ports": [{"key": "probe", "pin": "1", "direction": "passive",
                                "function": "Continuity probe contact"}],
            "obligation_ids": obligations,
        } for ident, block, obligations in (
            (requirement_id, "PROBE SEND", ["coupon"]),
            ("continuity_return", "PROBE RETURN", []),
        )],
        "signals": [{"name": "COUPON_LOOP", "from": f"{requirement_id}.probe",
                     "to": "continuity_return.probe"}],
    }


def test_compiler_binds_versioned_array_without_allowing_retargeting():
    from kicraft.server.composition import Fragment

    raw = _fragment()
    template = raw["requirements"].pop()
    template.update(family="mcp1700-3v3@4", role="regulator", declared_ports=[])
    raw["requirement_arrays"] = [dict(template=template, start=1, end=2)]
    raw["signals"] = []
    fragment = Fragment.model_validate(raw)
    a, b = fragment.requirements[1:]
    assert a.family == b.family and "@" not in a.family
    assert a.exact_part == b.exact_part and a.exact_part
    assert template["family"] == "mcp1700-3v3@4" and "exact_part" not in template
    selected = [{"recipe": template["family"], "requirement_ids": [row.id]} for row in (a, b)]
    fragment.check_selections({"recipe_selections": selected})
    selected[1]["recipe"] = "mcp1700-3v3@3"
    with pytest.raises(ValueError, match="did not resolve unchanged"):
        fragment.check_selections({"recipe_selections": selected})
    template["exact_part"] = "different-order"
    with pytest.raises(ValueError, match="conflicts"):
        Fragment.model_validate(raw)
    template.pop("exact_part")
    template["family"] = "mcp1700-3v3@3"
    with pytest.raises(ValueError, match="not an active"):
        Fragment.model_validate(raw)


def test_constructors_without_exact_selector_retain_identity_and_check_expansion():
    from kicraft.server.composition import Fragment

    raw = _fragment()
    first, second = raw["requirements"]
    first.update(family="ch224k-pd-selectable@2", role="power_input")
    second.update(family="screw-terminal@1", role="connector", exact_part="WJ126V-5.0-02P-14-00A")
    parts = Fragment.model_validate(raw)
    pd, terminal = parts.requirements
    assert pd.family == "usb-pd-selectable-trigger" and pd.exact_part is None
    assert terminal.family == "screw-terminal" and terminal.exact_part == second["exact_part"]
    selections = [{"recipe": first["family"], "requirement_ids": [pd.id]}]
    state = {"requirements": [pd.model_dump(), terminal.model_dump()], "recipe_selections": selections}
    parts.check_selections(state)
    state["requirements"][-1]["family"] = "pin-header"
    with pytest.raises(ValueError, match="lowerer"):
        parts.check_selections(state)


def test_shared_registry_identity_resolves_once_and_still_requires_selection():
    from kicraft.server.composition import Fragment

    raw = _fragment()
    raw["requirements"][0].update(family="a4988-carrier-socket@2", role="driver")
    proposal = Fragment.model_validate(raw)
    driver = proposal.requirements[0]
    assert (driver.family, driver.exact_part) == ("a4988-driver-socket", "a4988-carrier-socket")
    with pytest.raises(ValueError, match="did not resolve"):
        proposal.check_selections({"recipe_selections": []})


def test_explicit_rail_edges_bind_without_overwriting_or_inventing_nets():
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot(goal="Return path", obligations=[])
    raw = _fragment()
    contact = raw["requirements"][0]
    contact.update(family="pin-header@1", role="connector", obligation_ids=[], declared_ports=[])
    raw["signals"] = [{"name": "RETURN", "from": "continuity_source.pin1", "to": "GND"}]
    proposal = Fragment.model_validate(raw)
    owner = resolve_composition(source)
    bound = bind_fragment(source, owner, proposal).draft.architecture
    assert bound.requirements[0].family == "pin-header"
    assert bound.requirements[0].ties == {"pin1": "GND"} and not bound.signals
    assert proposal.signals and not proposal.requirements[0].ties
    contact["ties"] = {"pin1": "VCC"}
    with pytest.raises(ValueError, match="duplicates an existing binding"):
        bind_fragment(source, owner, Fragment.model_validate(raw))
    raw["signals"][0]["to"] = "UNDECLARED"
    with pytest.raises(ValueError, match="unknown endpoint"):
        bind_fragment(source, owner, Fragment.model_validate(raw))


def test_matching_array_owner_expands_without_broadcast_or_inventing_members():
    from kicraft.server.composition import Fragment

    raw = _fragment()
    member = raw["requirements"].pop()
    raw["requirement_arrays"] = [dict(template=member, start=2, end=4)]
    signal = {"name": "PROBE{n}", "from": "continuity_source.pin{n}",
              "to": ["continuity_return.probe"], "start": 2, "end": 4}
    raw["signals"] = [signal]
    expanded = Fragment.model_validate(raw)
    assert [row.peers() for row in expanded.signals] == [
        ["continuity_return2.probe"], ["continuity_return3.probe"], ["continuity_return4.probe"]]
    assert signal["to"] == ["continuity_return.probe"]
    signal["end"] = 5
    with pytest.raises(ValueError, match="exactly one"):
        Fragment.model_validate(raw)
    signal["end"] = 4
    raw["requirement_arrays"].append(dict(template={**member, "id": "continuity_return2"}, start=2, end=4))
    signal["to"] = ["continuity_return2.probe"]
    with pytest.raises(ValueError, match="exactly one"):
        Fragment.model_validate(raw)
    raw["requirement_arrays"].pop()
    signal["to"] = ["continuity_return.probe"]
    raw["requirements"].append(member)
    with pytest.raises(ValueError, match="exactly one"):
        Fragment.model_validate(raw)


@pytest.mark.parametrize("source_port", ["pin1", "not_a_contact"])
def test_signal_source_owner_uses_the_wired_contact_contract(source_port):
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot(goal="Analog measurement", obligations=[
        dict(kind="external_analog_source", original_obligation_id="field"),
        dict(kind="physical", original_obligation_id="connector", component_class="screw-terminal")])
    raw = _fragment()
    raw["blocks"][0]["obligation_ids"] = ["field", "connector"]
    adc, terminal = raw["requirements"]
    adc.update(role="sensor", family="adc", obligation_ids=[], declared_ports=[
        {"key": "probe", "pin": "1", "direction": "input", "function": "ADC input"},
    ])
    terminal.update(role="connector", family="screw-terminal", functional_blocks=["PROBE SEND"])
    raw["signals"] = [{"name": "FIELD", "from": f"continuity_return.{source_port}",
                       "to": "continuity_source.probe"}]
    proposal = Fragment.model_validate(raw)
    selection = resolve_composition(source)
    if source_port != "pin1":
        with pytest.raises(ValueError, match=r"listed_at_top_level_only=\['field'\]"):
            bind_fragment(source, selection, proposal)
        return
    result = bind_fragment(source, selection, proposal)
    assert [r.obligation_ids for r in result.draft.architecture.requirements] == [[], ["field", "connector"]]
    assert result.draft.architecture.signals == proposal.signals
    assert not proposal.requirements[1].obligation_ids


@pytest.mark.parametrize("ambiguity", [None, "another_part", "another_block", "missing_carrier"])
def test_open_physical_fact_projects_only_to_a_unique_compatible_implementation(ambiguity):
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot(goal="Manual input", obligations=[
        dict(kind="physical", original_obligation_id="button", component_class="pushbutton")])
    raw = _fragment()
    first, second = raw["requirements"]
    first.update(family="switch-input", obligation_ids=[])
    raw["signals"] = []
    if ambiguity is None:
        # No obligation labels at either level. Neither its ID nor its block prose
        # names the button, but switch-input publishes its reviewed physical witness.
        result = bind_fragment(source, resolve_composition(source), Fragment.model_validate(raw))
        assert [b.obligation_ids for b in result.draft.spec.blocks] == [["button"], []]
        assert [r.obligation_ids for r in result.draft.architecture.requirements] == [["button"], []]
        assert result.draft.architecture.signals == []
        return
    raw["blocks"][0]["obligation_ids"] = ["button"]
    if ambiguity == "another_part":
        second.update(family="switch-input", functional_blocks=["PROBE SEND"])
    elif ambiguity == "another_block":
        raw["blocks"][1]["obligation_ids"] = ["button"]
    else:
        first["family"] = "test-point"
        second["family"] = "switch-input"  # Compatible, but outside the claimed block.
    with pytest.raises(ValueError, match=r"listed_at_top_level_only=\['button'\]"):
        bind_fragment(source, resolve_composition(source), Fragment.model_validate(raw))


def test_requirement_claim_does_not_choose_between_its_blocks():
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot.model_validate(_intent())
    raw = _fragment()
    raw["requirements"][0]["functional_blocks"].append("PROBE RETURN")
    selection = resolve_composition(source)
    result = bind_fragment(source, selection, Fragment.model_validate(raw))
    assert [b.obligation_ids for b in result.draft.spec.blocks[-2:]] == [[], []]
    assert result.draft.architecture.requirements[-2].obligation_ids == ["coupon"]
    assert result.draft.spec.blocks[:-2] == selection.draft.spec.blocks
    assert result.draft.architecture.requirements[:-2] == selection.draft.architecture.requirements


@pytest.mark.parametrize("output_net", ["distinct", "missing", "shorted"])
def test_conversion_owner_uses_existing_reviewed_signal_ports(output_net):
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Composition, Fragment, bind_fragment

    source = IntentSlot(goal="Condition an input waveform", obligations=[
        dict(kind="conversion", original_obligation_id="transfer", input_kind="analog voltage",
             output_kind="filtered analog voltage", behavior="Suppress high-frequency noise")])
    raw = _fragment()
    raw["blocks"][0]["obligation_ids"] = ["transfer"]
    raw["requirements"][0]["obligation_ids"] = []
    raw["requirements"].append({
        "id": "conditioning_network", "sheet": "CONTINUITY", "role": "analog_block",
        "family": "adjustable-rc-lowpass", "functional_blocks": ["PROBE SEND"],
    })
    raw["signals"] = [
        {"name": "IN", "from": "continuity_source.probe", "to": "conditioning_network.input"},
    ]
    if output_net == "distinct":
        raw["signals"].append(
            {"name": "OUT", "from": "conditioning_network.output", "to": "continuity_return.probe"})
    elif output_net == "shorted":
        raw["signals"][0]["to"] = ["conditioning_network.input", "conditioning_network.output"]
    proposal = Fragment.model_validate(raw)
    selection = Composition(None, ("transfer",))
    if output_net != "distinct":
        with pytest.raises(ValueError, match=r"listed_at_top_level_only=\['transfer'\]"):
            bind_fragment(source, selection, proposal)
        return
    result = bind_fragment(source, selection, proposal)
    assert [r.obligation_ids for r in result.draft.architecture.requirements] == [[], [], ["transfer"]]
    assert result.draft.architecture.signals == proposal.signals


@pytest.mark.parametrize("family", ["ws2812-external-strip", "test-point"])
def test_external_interface_ownership_requires_reviewed_protocol_authority(family):
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Composition, Fragment, bind_fragment

    source = IntentSlot(goal="Drive an off-board light string", obligations=[
        dict(kind="external_interface", original_obligation_id="output", protocol="ws2812")])
    raw = _fragment()
    raw["requirements"][0].update(family=family, interfaces=["ws2812"], obligation_ids=[])
    raw["signals"] = []
    proposal = Fragment.model_validate(raw)
    selection = Composition(None, ("output",))
    if family == "test-point":
        with pytest.raises(ValueError, match=r"listed_at_top_level_only=\['output'\]"):
            bind_fragment(source, selection, proposal)
        return
    result = bind_fragment(source, selection, proposal)
    assert [r.obligation_ids for r in result.draft.architecture.requirements] == [["output"], []]
    assert [b.obligation_ids for b in result.draft.spec.blocks] == [["output"], []]


def test_scope_error_identifies_each_bad_reference_and_available_names():
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot.model_validate(_intent())
    raw = _fragment()
    raw["requirements"][0].update(sheet="MISSING", functional_blocks=["BAD BLOCK"], obligation_ids=["coax"])
    with pytest.raises(ValueError) as caught:
        bind_fragment(source, resolve_composition(source), Fragment.model_validate(raw))
    assert all(name in str(caught.value) for name in ("coax", "coupon", "MISSING", "CONTINUITY", "BAD BLOCK", "PROBE SEND"))


def test_missing_labels_do_not_authorize_a_protected_endpoint():
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition

    source = IntentSlot.model_validate(_intent())
    selection = resolve_composition(source)
    raw = _fragment()
    raw["signals"][0]["to"] = f"{selection.protected[0]}.signal"
    with pytest.raises(ValueError, match="cannot bind protected internal pins"):
        bind_fragment(source, selection, Fragment.model_validate(raw))


def _coupon_bom():
    return {"groups": [{
        "id": "probe", "reference_prefix": "TP", "quantity": 2, "value": "Continuity pad",
        "symbol": "Connector:TestPoint", "footprint": "TestPoint:TestPoint_Pad_D1.0mm",
        "sheet": "CONTINUITY", "assembly": False,
    }]}


def _coupon_wiring(context, *, steal_filter_pin=False):
    assert context["unit_sheet"] == "CONTINUITY"
    assert {tuple(pin) for pin in context["expected_pins"]} == {("TP1", "1"), ("TP2", "1")}
    pins = [{"ref": ref, "pin": pin, "net": "COUPON_LOOP"} for ref, pin in context["expected_pins"]]
    if steal_filter_pin:
        pins.append({"ref": "J1", "pin": "1", "net": "COUPON_LOOP"})
    return {"pins": pins}


class _ScriptedClient:
    """Replace only provider I/O; all sessions, validation and commits remain real."""

    def __init__(self, *responses):
        self.responses = deque(responses)
        self.calls = []

    def chat(self, messages, *, meta_ctx, **_kwargs):
        assert self.responses, f"unexpected provider request: {meta_ctx}"
        stage, response = self.responses.popleft()
        prompt = messages[-1]["content"]
        assert meta_ctx["stage"] == stage, prompt[-800:]
        self.calls.append((meta_ctx, prompt))
        chat_dispatched()
        draft_completed()
        return {
            "text": json.dumps(response(meta_ctx) if callable(response) else response),
            "finish_reason": "stop", "cost_usd": 0.0,
        }

    def chat_with_tools(self, messages, tools, executor, **kwargs):
        return {**self.chat(messages, **kwargs), "rounds": 1, "tool_calls": 0}


@pytest.fixture
def mixed_workspace(tmp_path, frozen):
    # Real stock readers in both the caller and the CLI child see these same dated files.
    rows = [
        (2837587, "KH-BNC50-3511", "Through Hole", "Shenzhen Kinghelm Elec", 1000, "BNC Jack", 4),
        (34846, "3296W-1-103LF", "Through Hole", "BOURNS", 1000, "10kΩ Trimmer Potentiometer", 3),
        (76626, "C2012C0G1H103JT000N", "0805", "TDK", 1000, "10nF 50V C0G 0805 MLCC", 2),
        (2167597, "C0805C103J5GACTU", "0805", "KEMET", 1000, "10nF 50V C0G 0805 MLCC", 2),
    ]
    _catalog(jlcparts.db_path(), rows, frozen - 120)
    lcsc_retail.cache_path().write_text(json.dumps({
        f"C{code}": _reading(f"C{code}", mpn, retail_maker, frozen - 20)
        for (code, mpn, *_), retail_maker in zip(rows, ("Kinghelm", "BOURNS", "TDK", "KEMET"), strict=True)
    }))
    return tmp_path / "continuity-filter"


def test_autonomous_mixed_session_commits_and_replays_without_human_answers(mixed_workspace):
    client = _ScriptedClient(("intent", _intent()), ("architecture", _fragment()),
                             ("bom", _coupon_bom()), ("wiring", _coupon_wiring))
    result = run_session(mixed_workspace, _BRIEF, DESIGN_STAGES, client=client, auto_default_questions=True)
    assert result["status"] == "ok", result
    state = json.loads(Path(result["state_path"]).read_bytes())
    assert all(state["stage_status"][stage]["ok"] for stage in DESIGN_STAGES)
    assert state["electrical_plan"]["decisions"][0]["source"] == "autonomous"
    assert not state.get("intent_answers") and not state.get("open_questions")
    replay = run_session(mixed_workspace, _BRIEF, ["wiring"], auto_default_questions=True,
                         client_factory=lambda: pytest.fail("replay contacted model"))
    assert replay["status"] == "ok" and replay["receipt"]["graph"] == result["receipt"]["graph"]


def test_stock_refusal_keeps_approved_graph_and_reports_bom_without_a_dispatch(mixed_workspace):
    from kicraft.server.session import BuildFailure

    client = _ScriptedClient(("intent", _intent()), ("architecture", _fragment()),
                             ("bom", _coupon_bom()), ("wiring", _coupon_wiring))
    approved = run_session(mixed_workspace, _BRIEF, DESIGN_STAGES, client=client, auto_default_questions=True)
    assert approved["status"] == "ok"
    path = Path(approved["state_path"])
    saved = path.read_bytes()
    failure = BuildFailure("design_defect", "backtrack_bom", "bom", "stock", "Order unavailable",
                           gate_codes=("out_of_stock",), refs=("TP1",))
    result = run_session(mixed_workspace, _BRIEF, ["bom", "wiring"], recovery=failure,
                         auto_default_questions=True, client_factory=lambda: pytest.fail("stock is not edit authority"))
    assert result["status"] == "failed" and not result["retryable"]
    assert result["last_stage"] == result["results"][-1]["stage"] == "bom"
    assert result["results"][-1]["diagnostics"][0]["code"] == "build_repair_not_authorized"
    assert result["proposal_recovery"]["attempts"] == []
    assert result["proposal_recovery"]["trigger"]["classes"] == ["stock"]
    assert path.read_bytes() == saved


def test_mixed_session_preserves_reviewed_filter_and_commits_only_after_consent(mixed_workspace):
    client = _ScriptedClient(
        ("intent", _intent()),
        ("architecture", _fragment("filter")),  # Attempt to replace a reviewed requirement.
        ("architecture", _fragment()),
        ("bom", _coupon_bom()),
        ("wiring", lambda context: _coupon_wiring(context, steal_filter_pin=True)),
        ("wiring", _coupon_wiring),
    )
    parked = run_session(mixed_workspace, _BRIEF, DESIGN_STAGES, client=client)
    assert parked["status"] == "awaiting_input", (
        parked, client.calls[-1][1].partition("DEFECTS TO REPAIR IN THIS PROPOSAL (JSON):")[2],
    )
    path = Path(parked["state_path"])
    assert (mixed_workspace / "brief.txt").read_text() == _BRIEF
    durable = ConversationState.model_validate_json(path.read_bytes())
    assert durable.architecture is None and durable.bom is None
    assert [ctx["stage"] for ctx, _ in client.calls] == ["intent", "architecture", "architecture"]
    assert "compiler-owned requirement" in client.calls[-1][1]

    (question,) = parked["questions"]
    assert question["blocking"] and CONFIRM in question["options"]
    assert question["answer"] is None
    pending = path.read_bytes()
    stale = run_session(
        mixed_workspace, _BRIEF, DESIGN_STAGES, client=client,
        answers=[{"decision_id": "unrelated-approval", "text": question["text"], "answer": CONFIRM}],
    )
    assert stale["failure_kind"] == "electrical_conflict"
    assert path.read_bytes() == pending and len(client.calls) == 3

    result = run_session(
        mixed_workspace, _BRIEF, DESIGN_STAGES, client=client,
        answers=[{"decision_id": question["decision_id"], "text": question["text"], "answer": CONFIRM}],
    )
    assert result["status"] == "ok", result
    assert not client.responses
    assert "recipe-owned" in client.calls[-1][1] and "J1.1" in client.calls[-1][1]
    assert [ctx["unit_sheet"] for ctx, _ in client.calls if ctx["stage"] in {"bom", "wiring"}] == [
        "CONTINUITY", "CONTINUITY", "CONTINUITY",
    ]
    assert [row["stage"] for row in result["results"]] == list(DESIGN_STAGES)

    committed = path.read_bytes()
    state = ConversationState.model_validate_json(committed)
    assert all(state.stage_status[stage].ok for stage in DESIGN_STAGES)
    assert {part.lowering_requirement_id for part in state.bom.parts if part.resolution_source == "lowerer"} == {
        "inlet", "outlet", "filter",
    }
    model_parts = [part for part in state.bom.parts if part.resolution_source == "llm"]
    assert {part.ref for part in model_parts} == {"TP1", "TP2"}
    assert all(not part.assembly and part.lcsc is None for part in model_parts)
    (coupon_net,) = [net for net in state.bom.connections if net.sheet == "CONTINUITY"]
    assert coupon_net.net_name == "COUPON_LOOP"
    assert {(ep.ref, ep.pin) for ep in coupon_net.endpoints} == {("TP1", "1"), ("TP2", "1")}
    inlet = next(part for part in state.bom.parts if part.lowering_requirement_id == "inlet")
    assert any(net.net_name == "ANALOG_IN" and (inlet.ref, "1") in {
        (ep.ref, ep.pin) for ep in net.endpoints
    } for net in state.bom.connections)
    verify_saved(mixed_workspace, state)

    tampered = state.model_copy(deep=True)
    moved = next(net for net in tampered.bom.connections if net.sheet == "CONTINUITY")
    moved.endpoints[0].ref = inlet.ref
    with pytest.raises(ElectricalAuthorityError, match="stale"):
        verify_saved(mixed_workspace, tampered)
    assert path.read_bytes() == committed

    def no_provider():
        pytest.fail("verified mixed session replay should not acquire a provider")

    resumed = run_session(mixed_workspace, _BRIEF, DESIGN_STAGES, client_factory=no_provider)
    assert resumed["status"] == "ok", resumed
    assert resumed["results"] == [] and resumed["receipt"] == result["receipt"]
    assert path.read_bytes() == committed


def test_milestone_resume_does_not_spend_on_later_units(mixed_workspace):
    client = _ScriptedClient(('intent', _intent()), ('architecture', _fragment()))
    first = run_session(mixed_workspace, _BRIEF, DESIGN_STAGES[:3], client=client)
    question, = first['questions']
    answer = dict(text=question['text'], decision_id=question['decision_id'], answer=CONFIRM)
    path = Path(first['state_path'])
    out = run_session(mixed_workspace, _BRIEF, ['architecture'], answers=[answer], client=client)
    assert out['status'] == 'ok', out
    prepared = ConversationState.model_validate_json(path.read_bytes())
    assert prepared.architecture and prepared.bom is None
    assert prepared.stage_status['architecture'].drafts == 1
    assert out['results'][-1]['execution_source'] == 'reused'
    with pytest.raises(ElectricalAuthorityError):
        verify_saved(mixed_workspace, prepared)
    client.responses.append(('bom', _coupon_bom()))
    out = run_session(mixed_workspace, _BRIEF, ['bom'], client=client)
    assert out['status'] == 'ok', out
    placed = ConversationState.model_validate_json(path.read_bytes())
    assert placed.bom and not placed.wiring_complete and not placed.electrical_plan.get('graph')
    client.responses.append(('wiring', _coupon_wiring))
    out = run_session(mixed_workspace, _BRIEF, ['wiring'], client=client)
    assert out['status'] == 'ok', out
    assert [ctx['stage'] for ctx, _ in client.calls] == ['intent', 'architecture', 'bom', 'wiring']
    verify_saved(mixed_workspace, ConversationState.model_validate_json(path.read_bytes()))