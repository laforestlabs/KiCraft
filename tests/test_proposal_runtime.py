import json
import re

import pytest
import requests

from kicraft.design.models import IntentSlot
from kicraft.server.proposal_runtime import ProposalFailure, ProposalRuntime
from kicraft.server.resolution import resolve_topology
from kicraft.server.spend_guard import BudgetExceeded
from kicraft.server.stage_meter import chat_dispatched, draft_completed, settle_post
from kicraft.server.stage_work_units import StageWorkUnit


_SCHEMA = {
    "type": "object",
    "properties": {"topology_id": {"type": "string", "enum": ["filtered"]}},
}


class _Provider:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []
        self.guard = self
        self.attempts = []
        self.stages = []

    def record_stage(self, **row):
        self.stages.append(row)

    def record_stage_attempt(self, **row):
        self.attempts.append(row)

    def settle_reservation(self, *args, **kwargs):
        pass

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        reply = next(self.replies)
        if isinstance(reply, BudgetExceeded):
            raise reply
        chat_dispatched()
        if isinstance(reply, Exception):
            raise reply
        settle_post(self.guard, "fixture", "fixture", 10, 7, 0.004, meta=kwargs["meta_ctx"])
        draft_completed()
        return {
            "finish_reason": "stop", "cost_usd": 0.004,
            "last_call_settled_cost_usd": 0.004, "usage": {"prompt_tokens": 10},
            **(reply if isinstance(reply, dict) else {"text": reply}),
        }

    def chat_with_tools(self, messages, tools, executor, **kwargs):
        return {**self.chat(messages, tools=tools, executor=executor, **kwargs),
                "rounds": 2, "tool_calls": 1}


def _runtime(tmp_path, client_factory, *, events=None, traces=None):
    return ProposalRuntime(
        client_factory, tmp_path, "Design a sensor carrier", run_id="compile-1",
        progress=events.append if events is not None else None, max_tokens=4096, max_retries=2,
        attempt_observer=traces.append if traces is not None else None, core_defaults=None,
    )


def _topology(runtime, *, scope="sensor input", feedback=None):
    return runtime.request("architecture", scope=scope, schema=_SCHEMA,
                           context={"requirement_id": "sense"}, feedback=feedback)


def test_topology_uses_fragment_contract_and_leaves_validation_to_compiler(tmp_path):
    provider = _Provider('{"topology_id":"not-allowed","private":"unvalidated draft"}')
    events, traces = [], []

    def factory():
        return provider

    runtime = _runtime(tmp_path, factory, events=events, traces=traces)
    assert _topology(runtime) == {"topology_id": "not-allowed", "private": "unvalidated draft"}
    runtime.finish("architecture", False, "contract_rejected")
    call, = provider.calls
    contract = call["response_format"]["json_schema"]
    assert contract["schema"]["properties"] == _SCHEMA["properties"]
    assert contract["schema"]["required"] == ["topology_id"]
    assert "requirement_id" in call["messages"][1]["content"]
    assert "Draft the 'architecture' slot" not in call["messages"][0]["content"]
    assert call["meta_ctx"]["stage"] == "architecture"
    assert runtime.stages == ("architecture",)
    measurement = runtime.measurements("architecture")
    attempt, = provider.attempts
    ledger, = provider.stages
    dispatch, = events
    trace, = traces
    assert ledger["failure_kind"] == "contract_rejected" and ledger["ok"] is False
    assert measurement["cost_usd"] == attempt["cost_usd"] == ledger["cost_usd"] == 0.004
    assert measurement["drafts"] == 1 and measurement["provider_ok"] is True
    assert len({row["stage_drive_id"] for row in (measurement, attempt, ledger, dispatch)}) == 1
    assert trace["candidate"] is None
    assert not any(tmp_path.iterdir())


def test_scoped_bom_and_wiring_use_unit_schema_limits_and_tools(tmp_path):
    provider = _Provider('{"groups":[],"questions":[]}', '{"pins":[]}')
    runtime = _runtime(tmp_path, lambda: provider)
    prompt_state = {
        "architecture": {"sheets": [
            {"name": "SENSOR", "function": "signal conditioning"},
            {"name": "SUPPLY", "function": "unrelated regulator context"},
        ]},
        "bom": {"parts": [
            {"ref": "R1", "value": "10k"}, {"ref": "R2", "value": "unrelated resistor"},
        ]},
    }
    bom = StageWorkUnit("bom-s000", "bom", "SENSOR")
    wiring = StageWorkUnit("wiring-s000", "wiring", "SENSOR", refs=("R1",),
                          expected_pins=(("R1", "1"), ("R1", "2")))
    assert runtime.request(
        "bom", scope=bom.unit_id, schema={}, context={}, unit=bom,
        prompt_state=prompt_state, unit_count=3,
    ) == {"groups": []}
    assert runtime.request(
        "wiring", scope=wiring.unit_id, schema={}, context={}, unit=wiring,
        prompt_state=prompt_state, extras={"symbol_pinouts": {"R1": {"1": "PASSIVE"}}},
    ) == {"pins": []}
    bom_call, wiring_call = provider.calls
    bom_schema = bom_call["response_format"]["json_schema"]["schema"]
    assert "questions" not in bom_schema["properties"]
    groups = bom_schema["properties"]["groups"]
    assert groups["minItems"] == 1
    group_bound = next(bound for bound in bom_call["collection_bounds"] if bound.field == "groups")
    assert groups["maxItems"] == group_bound.total
    assert bom_schema["$defs"]["BomComponentGroup"]["properties"]["sheet"]["enum"] == ["SENSOR"]
    assert bom_call["max_tokens"] == 2048 and bom_call["max_rounds"] == 2
    assert {tool["function"]["name"] for tool in bom_call["tools"]} >= {"lookup_symbol"}
    assert "unrelated regulator context" not in bom_call["messages"][1]["content"]
    assert runtime.measurements("bom")["tool_calls"] == 1
    assert "tools" not in wiring_call
    wiring_schema = wiring_call["response_format"]["json_schema"]["schema"]
    assert "questions" not in wiring_schema["properties"]
    assert wiring_schema["properties"]["pins"]["maxItems"] == 2
    assert wiring_schema["$defs"]["ConnectedPinAssignment"]["properties"]["ref"]["enum"] == ["R1"]
    assert "unrelated resistor" not in wiring_call["messages"][1]["content"]


def test_equivalent_correction_terminates_without_extra_dispatch(tmp_path):
    provider = _Provider('{"b":2,"a":1}', '{"a":1, "b":2}', '{"a":1,"b":2}')
    runtime = _runtime(tmp_path, lambda: provider)
    _topology(runtime)
    with pytest.raises(ProposalFailure) as exc:
        _topology(runtime, feedback={"code": "unknown_topology"})
    assert exc.value.failure_kind == "proposal_no_progress"
    assert len(provider.calls) == 2
    assert "unknown_topology" in provider.calls[1]["messages"][1]["content"]
    assert runtime.measurements("architecture")["repair_attempts"] == 1
    assert provider.attempts[-1]["outcome"] == "proposal_no_progress"
    assert _topology(runtime, scope="sensor output") == {"a": 1, "b": 2}


def test_topology_does_not_expand_existing_architecture_budget(tmp_path):
    provider = _Provider(*(json.dumps({"topology_id": n}) for n in range(4)))
    runtime = _runtime(tmp_path, lambda: provider)
    for index in range(4):
        _topology(runtime, scope=f"requirement-{index}")
    with pytest.raises(ProposalFailure) as exc:
        _topology(runtime, scope="fifth-requirement")
    assert exc.value.failure_kind == "provider_call_budget_exhausted"
    assert len(provider.calls) == 4


def _header_fragment(last_pin, *, name="TEST HEADER", stem="TEST_HEADER"):
    return {
        "blocks": [{
            "name": "Test access", "category": "interface", "purpose": "Expose test contacts",
            "obligation_ids": ["header", "width"],
        }],
        "sheets": [{"name": name, "stem": stem, "role": "interface", "function": "Test access"}],
        "requirements": [{
            "id": "header", "sheet": name, "role": "connector", "family": "pin-header",
            "functional_blocks": ["Test access"], "obligation_ids": ["header", "width"],
            "parameters": {"rows": 2}, "ties": {"pin1": "GND", f"pin{last_pin}": "GND"},
        }],
    }


@pytest.fixture
def header_source():
    return IntentSlot(goal="Expose ground on a 4-contact two-row test header.", obligations=[
        {"kind": "physical", "original_obligation_id": "header", "component_class": "pin-header"},
        {"kind": "quantitative", "original_obligation_id": "width", "quantity": "header contact count",
         "relation": "equal", "value": 4, "unit": "contacts"},
    ])


def test_autonomous_replay_rejects_approval_claims(header_source):
    proposal = {**_header_fragment(4), "operating_conditions": ["Equipment verified and approved"]}
    with pytest.raises(ValueError, match="hypothetical bench"):
        resolve_topology(header_source, header_source.goal, {"topology": proposal}, autonomous=True)


def test_array_expansion_precedes_sealed_ownership_and_range_limits(header_source):
    from kicraft.server.composition import Fragment, bind_fragment, resolve_composition
    from dataclasses import replace

    raw = _header_fragment(4)
    raw['requirement_arrays'] = [dict(template={**raw['requirements'][0], 'id': 'probe', 'obligation_ids': []},
                                      start=2, end=4)]
    raw['signals'] = [{'name': 'LINK{n}', 'from': 'header.pin{n}', 'to': 'probe{n}.pin2', 'start': 2, 'end': 4}]
    fragment = Fragment.model_validate(raw)
    selection = resolve_composition(header_source)
    graph = bind_fragment(header_source, selection, fragment).draft.architecture
    assert [r.id for r in graph.requirements] == ['header', 'probe2', 'probe3', 'probe4']
    assert [s.peers() for s in graph.signals] == [['probe2.pin2'], ['probe3.pin2'], ['probe4.pin2']]
    with pytest.raises(ValueError, match='compiler-owned'):
        bind_fragment(header_source, replace(selection, protected=('probe3',)), fragment)
    raw['signals'][0]['end'] = 5
    with pytest.raises(ValueError, match='protected internal pins'):
        bind_fragment(header_source, selection, Fragment.model_validate(raw))
    raw['requirement_arrays'][0]['end'] = 300
    with pytest.raises(ValueError, match='256'):
        Fragment.model_validate(raw)


def test_unique_function_owner_inherits_proof_but_not_a_contact_waiver(header_source):
    draft = _header_fragment(4)
    del draft["requirements"][0]["obligation_ids"]
    accepted = resolve_topology(header_source, header_source.goal, {"topology": draft})
    assert accepted.draft.architecture.requirements[0].obligation_ids == ["header", "width"]
    assert "obligation_ids" not in draft["requirements"][0]
    draft["requirements"][0]["ties"]["pin5"] = "GND"
    with pytest.raises(ValueError, match="4-contact"):
        resolve_topology(header_source, header_source.goal, {"topology": draft})


def test_shared_block_cannot_choose_an_implementation_owner(header_source):
    draft = _header_fragment(4)
    row = draft["requirements"][0]
    del row["obligation_ids"]
    draft["requirements"].append(dict(row, id="other"))
    with pytest.raises(ValueError, match="listed_at_top_level_only"):
        resolve_topology(header_source, header_source.goal, {"topology": draft})


def test_topology_repairs_orphan_block_before_accepting_proposal(tmp_path, header_source):
    invalid = _header_fragment(4)
    invalid["blocks"].append(dict(name="Unowned", category="interface", purpose="Extra access"))
    fixed = _header_fragment(4)
    provider = _Provider(json.dumps(invalid), json.dumps(fixed))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and proposals["topology"] == fixed
    assert "Unowned" in provider.calls[1]["messages"][1]["content"]


def test_topology_corrects_shape_and_wire_format_within_same_scope(tmp_path, header_source):
    fixed = _header_fragment(4)
    provider = _Provider(
        json.dumps(_header_fragment(4, name="Test Header", stem="test_header")),
        {"text": '{"requirements":[{"count', "finish_reason": "collection_limit",
         "collection_limit": {"limit_scope": "property", "field": "$.requirements[0]", "property": "count"}},
        {"text": '{"blocks":[{"name":"Test access"', "finish_reason": "length"},
        json.dumps(fixed),
    )
    runtime = _runtime(tmp_path, lambda: provider)
    proposals = {}
    accepted = resolve_topology(header_source, header_source.goal, proposals, runtime)
    assert accepted.complete and proposals == {"topology": fixed}
    first, second, third, fourth = provider.calls
    sheets = first["response_format"]["json_schema"]["schema"]["$defs"]["IntentSheet"]["properties"]
    assert re.fullmatch(sheets["name"]["pattern"], "TEST HEADER")
    assert not re.fullmatch(sheets["name"]["pattern"], "Test Header")
    assert re.fullmatch(sheets["stem"]["pattern"], "TEST_HEADER")
    assert not re.fullmatch(sheets["stem"]["pattern"], "test_header")
    assert "sheets.0: Value error, sheet name 'Test Header'" in second["messages"][1]["content"]
    assert "input_value" not in second["messages"][1]["content"]
    assert "$.requirements[0].count" in third["messages"][1]["content"]
    assert "close the JSON object" in fourth["messages"][1]["content"]
    assert "sheet name 'Test Header'" in fourth["messages"][1]["content"]
    assert {call["max_tokens"] for call in provider.calls} == {first["max_tokens"]}
    assert runtime.measurements("architecture")["repair_attempts"] == 3


def _topology_prompt(call):
    scope, _, feedback = call["messages"][1]["content"].partition(
        "\n\nDEFECTS TO REPAIR IN THIS PROPOSAL (JSON):\n"
    )
    return json.loads(scope.split("\n\nPROPOSAL CONTEXT (JSON):\n", 1)[1]), (
        json.loads(feedback) if feedback else None
    )


def test_topology_references_include_active_recipe_profiles_and_typed_contact_contracts(tmp_path, header_source):
    provider = _Provider(json.dumps(_header_fragment(4)))
    resolve_topology(header_source, header_source.goal, {}, _runtime(tmp_path, lambda: provider))
    context, _ = _topology_prompt(provider.calls[0])
    refs = context["references"]
    recipes = {row["recipe"]: row for row in refs["circuit_recipes"]}
    # The active external-LED recipe is not a published standalone board.
    profile = recipes["al8860-external-led-current@2"]
    assert profile["required_parameter_keys"] == ["operating_profile"]
    assert profile["required_parameter_example"] == {"operating_profile": "external-single-led-low-vf-1a"}
    assert "operating_profile" not in profile.get("parameter_defaults", {})
    assert set(profile["required_port_keys"]) == {"vin", "gnd", "enable", "led_anode", "led_cathode"}
    assert profile["supply_voltage_ranges_v"]["vin"] == [4.8, 5.25]
    assert "mcp1700-3v3@3" not in recipes and "mcp1700-3v3@4" in recipes
    assert not any({"allocatable_pins", "owned_parts", "fixed_port_pins"}.intersection(row)
                   for row in recipes.values())
    lowerers = {row["lowerer"]: row for row in refs["circuit_lowerers"]}
    rs485 = lowerers["isolated-half-duplex-rs485@1"]
    assert rs485["supply_port_keys"] == ["host_vdd", "field_vdd"]
    assert rs485["reference_port_keys"] == ["host_gnd", "field_gnd"]
    assert rs485["port_directions"]["tx"] == "input" and rs485["port_directions"]["rx"] == "output"
    pin_pattern, = lowerers["pin-header@1"]["port_patterns"]
    assert re.fullmatch(pin_pattern, "pin4") and not re.fullmatch(pin_pattern, "pin0")


@pytest.mark.parametrize(("protocol", "expected_recipe"), [
    ("hub75", "hub75-sn74hct245-interface@3"),
    ("unpublished-hub75-like-interface", None),
])
def test_topology_offers_only_registered_direct_protocol_implementations(
    tmp_path, header_source, protocol, expected_recipe,
):
    source = IntentSlot.model_validate({
        **header_source.model_dump(),
        "obligations": [
            *(fact.model_dump() for fact in header_source.obligations),
            {"kind": "external_interface", "original_obligation_id": "load", "protocol": protocol},
        ],
    })
    bad = _header_fragment(4)
    bad["blocks"][0]["obligation_ids"].append("load")
    bad["requirements"][0]["obligation_ids"].append("load")
    provider = _Provider(json.dumps(bad), json.dumps(bad))
    proposals = {}
    with pytest.raises(ProposalFailure, match="must select a reviewed construction"):
        resolve_topology(source, source.goal, proposals, _runtime(tmp_path, lambda: provider))
    initial, _ = _topology_prompt(provider.calls[0])
    options = initial["references"]["external_interface_options"]["load"]
    if expected_recipe:
        assert expected_recipe in options["direct_recipe_ids"]
    else:
        assert options["direct_recipe_ids"] == [] and options["direct_lowerer_ids"] == []
    assert not proposals


def test_array_repair_fixes_range_and_lowerer_contract_at_origin(tmp_path, header_source):
    bad = _header_fragment(4)
    template = {
        "id": "led", "sheet": "TEST HEADER", "role": "driver", "family": "status-led",
        "functional_blocks": ["Test access"], "parameters": {"rail_voltage": 3.3, "led_vf": 2.0},
    }
    bad["requirement_arrays"] = [{"template": template, "start": 2, "end": 3}]
    signal = {"name": "LIGHT{n}", "from": "header.pin{n}", "to": "led{n}.drive", "start": 2, "end": 3}
    bad["signals"] = [{**signal, "to": "undeclared.drive"}]
    invalid_ports = {**bad, "signals": [{**signal, "to": "led{n}.anode"}]}
    corrected = {
        "requirement_arrays": [{**bad["requirement_arrays"][0], "template": {
            **template, "parameters": {**template["parameters"], "target_current_ma": 2.0},
        }}],
        "signals": [signal],
    }
    provider = _Provider(*(json.dumps(row) for row in (
        bad, invalid_ports, {"signals": [signal]}, {"requirement_arrays": corrected["requirement_arrays"]},
    )))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete
    assert [(row.name, row.peers()) for row in result.draft.architecture.signals] == [
        ("LIGHT2", ["led2.drive"]), ("LIGHT3", ["led3.drive"]),
    ]
    assert proposals["topology"] == {**bad, **corrected}
    assert resolve_topology(header_source, header_source.goal, proposals) == result
    _, shape = _topology_prompt(provider.calls[1])
    assert "signals.0" in shape["findings"][0]["message"] and "{n}" in shape["findings"][0]["message"]
    _, electrical = _topology_prompt(provider.calls[2])
    assert any(row.get("owner_path") == "requirement_arrays.0.template" and "anode" in row["message"]
               for row in electrical["findings"])
    context, parameters = _topology_prompt(provider.calls[3])
    assert context["rejected_fragment"]["signals"] == [signal]
    assert any(row.get("owner_path") == "requirement_arrays.0.template"
               and "target_current_ma=<missing>" in row["message"] for row in parameters["findings"])


def test_repeated_array_faults_do_not_crowd_out_independent_contact_feedback(tmp_path, header_source):
    bad = _header_fragment(5)
    bad["requirement_arrays"] = [{
        "template": {
            "id": "led", "sheet": "TEST HEADER", "role": "driver", "family": "status-led",
            "functional_blocks": ["Test access"],
            "parameters": {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 2.0},
        },
        "start": 1, "end": 16,
    }]
    bad["signals"] = [{
        "name": "LIGHT", "from": "header.pin2", "to": [f"led{n}.anode" for n in range(1, 17)],
    }]
    corrected = {
        "requirements": _header_fragment(4)["requirements"],
        "signals": [{**bad["signals"][0], "to": [f"led{n}.drive" for n in range(1, 17)]}],
    }
    provider = _Provider(json.dumps(bad), json.dumps(corrected))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and proposals["topology"] == {**bad, **corrected}
    _, feedback = _topology_prompt(provider.calls[1])
    assert feedback["additional_findings"] > 0
    assert any("pin5 exceeds the retained 4-contact header limit" in row["message"]
               for row in feedback["findings"])
    assert any(row.get("owner_path") == "requirement_arrays.0.template" and "anode" in row["message"]
               for row in feedback["findings"])


def test_malformed_edit_preserves_prior_electrical_feedback_and_repair_base(tmp_path, header_source):
    bad = _header_fragment(5)
    fixed = _header_fragment(4)
    provider = _Provider(*(json.dumps(row) for row in (
        bad, {"sheets": []}, {"requirements": fixed["requirements"]},
    )))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and proposals["topology"] == fixed
    context, feedback = _topology_prompt(provider.calls[2])
    assert context["rejected_fragment"] == bad
    assert feedback["code"] == "topology_edit_not_applied"
    assert "sheets" in json.dumps(feedback) and "pin5 exceeds the retained 4-contact header limit" in json.dumps(feedback)


def test_structured_power_diagnostics_retain_the_failure_instead_of_raising_type_error():
    exc = ProposalFailure("reasoning_loop", feedback={
        "message": "Power path requires separate contacts",
        "evidence": [{"requirement_id": "regulator", "ports": ["input", "output"]}, "missing source"],
    })
    assert exc.failure_kind == "reasoning_loop"
    assert "reasoning limit" in str(exc)
    assert "regulator" in str(exc) and "missing source" in str(exc)


def test_repeated_envelope_defect_retains_cause_without_exhaustion(tmp_path, header_source):
    provider = _Provider("not JSON", "still not JSON")
    runtime = _runtime(tmp_path, lambda: provider)
    with pytest.raises(ProposalFailure) as stopped:
        resolve_topology(header_source, header_source.goal, {}, runtime)
    assert stopped.value.failure_kind == "invalid_json"
    assert len(provider.calls) == 2


def test_row_repair_retains_untouched_siblings_and_rejects_duplicate_edits():
    from kicraft.server.proposal_runtime import _repair_fragment

    base = {"requirements": [{"id": "source"}, {"id": "load"}, {"id": "obsolete"}]}
    edit = {"requirements": [{"id": "load", "supply": "VDD"}], "remove_requirement_ids": ["obsolete"]}
    assert _repair_fragment(base, edit) == {"requirements": [{"id": "source"}, {"id": "load", "supply": "VDD"}]}
    assert base["requirements"] == [{"id": "source"}, {"id": "load"}, {"id": "obsolete"}]
    with pytest.raises(ValueError, match="unique"):
        _repair_fragment(base, {"requirements": [{"id": "load"}, {"id": "load"}]})
    with pytest.raises(ValueError, match="existing"):
        _repair_fragment(base, {"remove_requirement_ids": ["protected"]})


def _indicator_trial():
    draft = _header_fragment(1)
    template = {
        "id": "lamp", "sheet": "TEST HEADER", "role": "driver", "family": "status-led",
        "functional_blocks": ["Test access"],
        "parameters": {"rail_voltage": 3.3, "led_vf": 2.0, "target_current_ma": 2.0},
    }
    draft["requirement_arrays"] = [{"template": template, "start": 1, "end": 2}]
    draft["signals"] = [
        {"name": "FIRST", "from": "header.pin3", "to": "lamp1.drive"},
        {"name": "SECOND", "from": "header.pin5", "to": "lamp2.drive"},
    ]
    return draft


def _linked_bank():
    draft = _indicator_trial()
    del draft["signals"]
    draft["links"] = [{
        "id": "INDICATION", "signal_type": "digital",
        "source": {"owner": "header", "ports": ["pin2..pin3"]},
        "targets": [{"owner": "lamp", "ports": ["drive"]}],
    }]
    return draft


def test_compiler_creates_only_owned_sheets_and_does_not_request_unowned_bom(tmp_path, header_source):
    draft = _header_fragment(4)
    del draft["sheets"]
    result = resolve_topology(header_source, header_source.goal, {"topology": draft})
    sheet, = result.draft.architecture.sheets
    assert (sheet.name, sheet.stem, sheet.function) == ("TEST HEADER", "TEST_HEADER", "Expose test contacts")
    extra = dict(name="BOARD", stem="BOARD", role="mechanical", function="Outline")
    provider = _Provider(json.dumps({**draft, "sheets": [extra]}), json.dumps(draft))
    proposals = {}
    assert resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider)) == result
    assert proposals == {"topology": draft}
    assert "no electrical requirement" in provider.calls[1]["messages"][1]["content"]


def test_explicit_ground_rail_cannot_duplicate_crossing():
    from kicraft.design.architecture_intent import _inter_sheet_nets
    endpoints = {"GND": [("INPUT", "bidirectional"), ("OUTPUT", "bidirectional")],
                 "DATA": [("INPUT", "output"), ("OUTPUT", "input")]}
    rows = _inter_sheet_nets([], endpoints, {"GND"})
    assert [row.name for row in rows] == ["GND", "DATA"]
    assert {p.sheet for p in rows[0].endpoints} == {"INPUT", "OUTPUT"}


def test_interface_bank_generates_graph_repairs_and_replays(tmp_path, header_source):
    draft = _linked_bank()
    group, = draft.pop("requirement_arrays")
    draft["requirements"].append({**group["template"], "instances": 2})
    link = draft["links"][0]
    bad = {**draft, "links": [{**link, "source": {"owner": "header", "ports": ["pin4..pin5"]}}]}
    provider = _Provider(json.dumps(bad), json.dumps({"links": [link]}))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and proposals["topology"] == draft
    assert [(row.from_ref, row.peers()) for row in result.draft.architecture.signals] == [
        ("header.pin2", ["lamp1.drive"]), ("header.pin3", ["lamp2.drive"]),
    ]
    context, _ = _topology_prompt(provider.calls[1])
    header = next(r for r in context["repair_graph"]["requirements"] if r["requirement_id"] == "header")
    assert header["authored_bindings"]["pin5"][0]["signal_path"] == "links.0"
    lamp = next(r for r in context["repair_graph"]["requirements"] if r["requirement_id"] == "lamp1")
    assert lamp["owner_path"] == "requirements.1"
    assert resolve_topology(header_source, header_source.goal, proposals) == result


@pytest.mark.parametrize("count", [True, 0, 256, 257, 2.5])
def test_invalid_or_oversized_replication_never_discards_a_part(count):
    from kicraft.server.composition import Fragment
    draft = _linked_bank()
    group, = draft.pop("requirement_arrays")
    draft["requirements"].append({**group["template"], "instances": count})
    with pytest.raises(ValueError, match="instances|256 requirements"):
        Fragment.model_validate(draft)


def _allocated_bank():
    draft = _linked_bank()
    group, = draft.pop("requirement_arrays")
    draft["requirements"] = [
        dict(id="core", family="attiny412-updi-minimal@2", role="mcu_core",
             sheet="TEST HEADER", functional_blocks=["Test access"]),
        {**group["template"], "instances": 3},
    ]
    draft["links"][0]["source"] = {"owner": "core", "capability": "output"}
    return draft


def test_contact_failure_preserves_sibling_links_and_cannot_publish_diagnostic_view(tmp_path, header_source):
    draft = _indicator_trial()
    del draft["signals"]
    draft["links"] = [
        dict(id=f"LINK{i}", signal_type="digital", source=dict(owner="header", ports=[f"pin{i+1}"]),
             targets=[dict(owner=f"lamp{i}", ports=["drive"])]) for i in (1, 2)
    ]
    first, second = draft["links"]
    wrong = {**second, "targets": [dict(owner="lamp2", ports=["bogus"])]}
    bad = {**draft, "links": [first, wrong]}
    provider = _Provider(json.dumps(bad), json.dumps({"links": [second]}))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert proposals == {"topology": draft}
    assert [s.peers() for s in result.draft.architecture.signals] == [["lamp1.drive"], ["lamp2.drive"]]
    context, _ = _topology_prompt(provider.calls[1])
    assert context["rejected_fragment"]["links"] == [first, wrong]
    with pytest.raises(ValueError, match="bogus"):
        resolve_topology(header_source, header_source.goal, {"topology": bad})


def test_allocator_derives_channel_demand_without_named_pads():
    from kicraft.server.composition import Fragment
    draft = _allocated_bank()
    compiled = Fragment.model_validate(draft)
    assert [(s.from_ref, s.peers()) for s in compiled.signals] == [
        (f"core.output_indication_{n}", [f"lamp{n+1}.drive"]) for n in range(3)]
    draft["links"][0]["mode"] = "shared"
    net, = Fragment.model_validate(draft).signals
    assert net.peers() == ["lamp1.drive", "lamp2.drive", "lamp3.drive"]


def test_shared_controller_bus_is_synthesized_from_registered_interfaces():
    from kicraft.server.composition import Fragment
    draft = _allocated_bank()
    draft["requirements"][1].update(family="ads1115-i2c-adc@2", instances=2, role="sensor", parameters={})
    draft["links"] = [dict(id="HOST", mode="shared", signal_type="bus",
                           source=dict(owner="core", capability="i2c_controller"),
                           targets=[dict(owner="lamp")])]
    graph = Fragment.model_validate(draft)
    assert [(s.from_ref, s.peers()) for s in graph.signals] == [
        (f"core.i2c_{port}", [f"lamp1.{port}", f"lamp2.{port}"]) for port in ("sda", "scl")]
    draft["links"][0]["mode"] = "parallel"
    with pytest.raises(ValueError, match="shared bus"):
        Fragment.model_validate(draft)


@pytest.mark.parametrize("change", [
    {"ports": ["gpio1"]}, {"capability": "input"}, {"capability": "adc"}, {"owner": "lamp1"},
])
def test_capabilities_cannot_override_pads_direction_or_ownership(change):
    from kicraft.server.composition import Fragment
    draft = _allocated_bank()
    draft["links"][0]["source"].update(change)
    with pytest.raises(ValueError, match="allocat"):
        Fragment.model_validate(draft)


def test_shared_interface_preserves_separate_lanes_and_projects_power():
    from kicraft.server.composition import Fragment
    draft = _linked_bank()
    draft["blocks"].append(dict(name="Remote", category="interface", purpose="External peers"))
    draft["requirement_arrays"][0]["template"] = {
        **draft["requirements"][0], "id": "remote", "functional_blocks": ["Remote"],
        "ties": {"pin1": "GND", "pin4": "VDD"},
    }
    draft["links"][0].update(mode="shared", targets=[{"owner": "remote"}])
    draft["power"] = {"rails": {"VDD": {"from": "header.pin4", "voltage": 3.3}}}
    compiled = Fragment.model_validate(draft)
    assert [s.peers() for s in compiled.signals] == [
        ["remote1.pin2", "remote2.pin2"], ["remote1.pin3", "remote2.pin3"],
    ]
    assert [(c.from_block, c.to_block, c.signal_type) for c in compiled.connections] == [
        ("Test access", "Remote", "digital"), ("Test access", "Remote", "power"),
    ]


@pytest.mark.parametrize(("ports", "reason"), [
    (["pin2"], "channel mismatch"), (["pin2..pin1"], "invalid inclusive"),
    (["pin2..pin5130"], "invalid inclusive"), (["pin2", "pin2"], "already bound"),
    (["pin2", "pin0"], "no such contact"),
])
def test_interface_graph_rejects_ambiguous_or_overlapping_channels(ports, reason):
    from kicraft.server.composition import Fragment
    draft = _linked_bank()
    draft["links"][0]["source"]["ports"] = ports
    with pytest.raises(ValueError, match=reason):
        Fragment.model_validate(draft)


def test_links_cannot_override_a_compiled_graph_or_bridge_a_sealed_region():
    from kicraft.server.composition import Fragment
    draft = _linked_bank()
    with pytest.raises(ValueError, match="links own"):
        Fragment.model_validate({**draft, "signals": _indicator_trial()["signals"]})
    draft["links"][0]["source"]["owner"] = "nonlocal"
    with pytest.raises(ValueError, match="local owner"):
        Fragment.model_validate(draft)


def test_topology_stops_reordered_and_renamed_invalid_graph_after_array_expansion(tmp_path, header_source):
    draft = _indicator_trial()
    renamed = _header_fragment(1, name="ACCESS", stem="ACCESS")
    renamed["blocks"][0].update(name="Bench connectors", purpose="Different commentary")
    renamed["requirements"][0].update(id="connector", functional_blocks=["Bench connectors"])
    template = draft["requirement_arrays"][0]["template"]
    renamed["requirements"] = [
        {**template, "id": key, "sheet": "ACCESS", "functional_blocks": ["Bench connectors"]}
        for key in ("indicator_b", "indicator_a")
    ] + renamed["requirements"]
    renamed["requirement_arrays"] = []
    renamed["signals"] = [
        {"name": "ALTERNATE_B", "from": "connector.PIN5", "to": ["indicator_b.drive"]},
        {"name": "ALTERNATE_A", "from": "connector.pin3", "to": ["indicator_a.drive"]},
    ]
    renamed["remove_requirement_ids"] = ["header"]
    renamed["remove_signal_names"] = ["FIRST", "SECOND"]
    provider = _Provider(json.dumps(draft), json.dumps(renamed))
    proposals = {}
    with pytest.raises(ProposalFailure) as stopped:
        resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert stopped.value.failure_kind == "proposal_no_progress"
    assert "pin5 exceeds the retained 4-contact header limit" in str(stopped.value)
    assert len(provider.calls) == 2 and not proposals


def test_topology_contact_repair_changes_only_the_affected_signal(tmp_path, header_source):
    draft = _indicator_trial()
    first, bad = draft["signals"]
    provider = _Provider(
        json.dumps(draft),
        json.dumps({"signals": [{**bad, "from": "header.pin6"}]}),
        json.dumps({"signals": [{**bad, "from": "header.pin2"}]}),
    )
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and len(provider.calls) == 3
    assert proposals["topology"]["signals"] == [first, {**bad, "from": "header.pin2"}]
    assert resolve_topology(header_source, header_source.goal, proposals) == result
    context, feedback = _topology_prompt(provider.calls[1])
    contact = next(row for row in context["repair_graph"]["requirements"] if row["requirement_id"] == "header")
    assert contact["contract"] == "pin-header@1"
    assert contact["authored_bindings"]["pin5"] == [
        {"net": "SECOND", "field": "from", "signal_path": "signals.1", "direction": "bidirectional"},
    ]
    assert contact["authored_bindings"]["pin1"][0]["net"] == "GND"
    assert "pin5 exceeds the retained 4-contact header limit" in json.dumps(feedback)
    _, next_feedback = _topology_prompt(provider.calls[2])
    assert "pin6 exceeds the retained 4-contact header limit" in json.dumps(next_feedback)


def test_signal_repair_cannot_delete_a_net_outside_the_proposal():
    from kicraft.server.proposal_runtime import _repair_fragment

    base = {"signals": [{"name": "LOCAL", "from": "a.pin1", "to": "b.pin1"}]}
    with pytest.raises(ValueError, match="existing open signals"):
        _repair_fragment(base, {"remove_signal_names": ["SEALED"]})
    with pytest.raises(ValueError, match="not marked for removal"):
        _repair_fragment(base, {
            "remove_signal_names": ["LOCAL"], "signals": [{**base["signals"][0], "from": "a.pin2"}],
        })
    assert base["signals"][0]["from"] == "a.pin1"


def test_section_repair_preserves_unaffected_fields_and_replays_full_trial(tmp_path, header_source):
    bad = _header_fragment(5)
    fixed = _header_fragment(4)
    provider = _Provider(json.dumps(bad), json.dumps({"requirements": fixed["requirements"]}))
    proposals = {}
    result = resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert result.complete and proposals == {"topology": fixed}
    assert resolve_topology(header_source, header_source.goal, proposals) == result
    assert '"rejected_fragment":' in provider.calls[1]["messages"][1]["content"]
    assert "pin5" in provider.calls[1]["messages"][1]["content"]


def test_repair_cannot_clear_mandatory_sections_or_repeat_bad_graph(tmp_path, header_source):
    bad = _header_fragment(5)
    provider = _Provider(json.dumps(bad), '{"sheets":[]}', json.dumps({"requirements": bad["requirements"]}))
    proposals = {}
    with pytest.raises(ProposalFailure) as stopped:
        resolve_topology(header_source, header_source.goal, proposals, _runtime(tmp_path, lambda: provider))
    assert stopped.value.failure_kind == "proposal_no_progress"
    assert len(provider.calls) == 3 and not proposals


def test_topology_exhaustion_names_latest_contract_and_contact_limit(tmp_path, header_source):
    provider = _Provider(*(json.dumps(_header_fragment(pin)) for pin in range(5, 9)))
    runtime = _runtime(tmp_path, lambda: provider)
    proposals = {}
    with pytest.raises(ProposalFailure) as stopped:
        resolve_topology(header_source, header_source.goal, proposals, runtime)
    assert stopped.value.failure_kind == "provider_call_budget_exhausted"
    assert "pin8 exceeds the retained 4-contact header limit" in str(stopped.value)
    feedback = provider.calls[1]["messages"][1]["content"]
    assert "pin5 exceeds the retained 4-contact header limit" in feedback
    assert '"requirement_id":"header"' in feedback
    assert "parameter_choices" in feedback
    assert len(provider.calls) == 4 and not proposals


@pytest.mark.parametrize(("reply", "kind"), [
    ("not JSON", "invalid_json"),
    (requests.exceptions.Timeout("private upstream detail"), "transport_timeout"),
    ({"text": '{"topology_id":"filtered"}', "finish_reason": "collection_limit",
      "collection_limit": {"limit_scope": "property", "property": "forbidden"}}, "invalid_schema"),
    ({"reasoning": '{"topology_id":"filtered"}', "finish_reason": "length"}, "reasoning_loop"),
])
def test_terminal_provider_failure_is_typed_and_not_retried(tmp_path, reply, kind):
    provider = _Provider(reply)
    runtime = _runtime(tmp_path, lambda: provider)
    with pytest.raises(ProposalFailure) as exc:
        _topology(runtime)
    assert exc.value.failure_kind == kind
    assert "private upstream detail" not in str(exc.value)
    assert len(provider.calls) == 1
    assert provider.attempts[0]["outcome"] == kind


def test_budget_refusal_propagates_and_does_not_count_as_dispatch(tmp_path):
    refusal = BudgetExceeded("cannot admit call", run_id="compile-1")
    provider = _Provider(refusal)
    events = []
    runtime = _runtime(tmp_path, lambda: provider, events=events)
    with pytest.raises(BudgetExceeded) as exc:
        _topology(runtime)
    assert exc.value is refusal
    runtime.finish("architecture", False, "budget_refused")
    stage, = provider.stages
    event, = events
    assert stage["ok"] is None and stage["failure_kind"] == "budget_refused"
    assert stage["drafts"] == event["drafts"] == 0
    assert stage["cost_usd"] == event["cost_usd"] == 0
    assert event["kind"] == "stage_usage"
    assert not provider.attempts
