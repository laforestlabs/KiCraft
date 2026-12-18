"""Responsible-unit BOM repair must preserve typed obligations and accepted siblings."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json

import pytest

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.cli_app import main
from kicraft.design.models import FunctionalSpec, IntentSlot
from kicraft.design.part_identity import reviewed_part
from kicraft.design.reviewed_composition import ReviewedDraft
from kicraft.server.composition import Composition
from kicraft.server.proposal_runtime import ProposalFailure, ProposalRuntime
from kicraft.server.resolution import resolve_proposals
from kicraft.server.reviewed_filter import normalized_draft
from kicraft.server.session import BuildFailure
from kicraft.server.spend_guard import BudgetExceeded
from kicraft.server.stage_contracts import StageSchemaError
from kicraft.server.stage_meter import chat_dispatched, draft_completed, mark_post_uncertain, settle_post
from kicraft.server.stage_work_units import resolve_units, route_work_unit_ids


# Archived wiring questions are evidence, not authority to mutate a BOM.
RUN_10 = (
    "The RP2040 (U2) VREG_VOUT (pin 45) requires a 1uF capacitor to GND; the "
    "BOM does not have a dedicated cap for this pin. Add one 1uF 0402/0603 "
    "capacitor on the RP2040 sheet, connected between VREG_VOUT and GND, "
    "clustered with U2."
)
RUN_18 = (
    "The TPS54160 (U1) and U2 each require a feedback voltage divider "
    "resistor from VSENSE (pin7) to GND. The BOM has the top resistors R1 "
    "(140k) and R4 (150k) but is missing the bottom resistors. Add two 10k "
    "resistors (0402/0603) on the DC DC CONVERTER sheet."
)
RUN_22 = (
    "The TPS54331 (U1) needs a 0.1µF capacitor between BOOT (pin1) and "
    "PH (pin8) for bootstrapping, and a 10k resistor and 0.1µF capacitor "
    "in series from COMP (pin6) to GND for compensation. Each DRV8833 (U3, "
    "U4) needs a 0.1µF capacitor between VCP (pin11) and VM (pin12) for "
    "charge pump decoupling. Add these components on the BUCK 3V3 and MOTOR "
    "DRIVER sheets, clustered with the respective ICs."
)
RUN_639 = (
    "The design requires a 40MHz crystal (X1) with two 18pF load capacitors "
    "(C8, C9), three additional 100nF decoupling capacitors (C10, C11, C12), "
    "and an antenna connection via a 0-ohm resistor (R7) and a u.FL "
    "connector (J3) on the ESP32 C3 sheet."
)
RUN_22_FB = (
    "The TPS54331 (U2) on BUCK 3V3 requires a feedback voltage divider from "
    "+3V3 to VSENSE (pin 5). The BOM has only a top resistor R3 (12k). Add a "
    "bottom resistor (e.g., 3.9k, typical for 3.3V output) on the BUCK 3V3 "
    "sheet, connected between VSENSE and GND."
)
RUN_24_BOOT0 = (
    "The STM32F042 (U2) needs a 10k resistor (R6) between BOOT0 (pin 1) and "
    "GND, and a test point (TP1, a single pad) connected to BOOT0 for "
    "entering DFU mode. Add these to the MCU sheet, clustered with U2."
)
RUN_24_TERMINALS = (
    "The design needs 8 analog input channels (AIN0_ADC1 through AIN3_ADC1 "
    "and AIN0_ADC2 through AIN3_ADC2), but the BOM has only 4 x 2-pin screw "
    "terminals (J2-J5) on the INPUT TERMINAL sheet. Add 4 more 2-pin screw "
    "terminals."
)
RUN_08_REPLACE = (
    "Replace U1 (ADuM1301ARWZ) with two ADuM1201ARZ (U1A and U1B) on the "
    "DIGITAL ISOLATOR sheet. Add two 100nF decoupling capacitors (C8 and C9) "
    "on the same sheet for the second isolator's VDD1 and VDD2 supplies."
)
RUN_718 = (
    "The nRF52840 (U1) needs a decoupling capacitor on DCCH (pin AB2) and a "
    "pull-up resistor on nRESET (pin AC13). The BOM lacks these components. "
    "Add a 4.7uF 0402/0603 capacitor (C21) between DCCH (pin AB2) and VDD, "
    "and a 10k resistor (R2) between nRESET (pin AC13) and VDD, on the MAIN "
    "sheet."
)
RUN_719 = (
    "Add a 10k resistor (R2) on MCU sheet for BOOT0 pull-down to GND, and "
    "add a 1k resistor (R3) and 100nF cap (C13) on MCU sheet for sensor "
    "input RC filter (series R from J3 pin1 to U2 PA0, cap from U2 PA0 to "
    "GND)."
)


def _reviewed_group(order, group_id, sheet, prefix, *, value=None, quantity=1):
    part = reviewed_part(order)
    return {
        "id": group_id, "sheet": sheet, "quantity": quantity, "reference_prefix": prefix,
        "value": value or order, "mpn": order, "symbol": part.symbol, "footprint": part.footprint,
    }


def _terminals(quantity):
    return _reviewed_group("WJ126V-5.0-04P-14-00A", "terminals", "INPUT TERMINAL", "J", quantity=quantity)


def _bias(sheet):
    return _reviewed_group("ERJ-3EKF1002V", "bias", sheet, "R", value="10k")


def _cap(sheet):
    return _reviewed_group("GRM188R71C104KA01D", "bypass", sheet, "C", value="100nF")


def _point():
    return _reviewed_group("kicad-testpoint-pad-d1mm", "probe", "MCU", "TP", value="Test point")


def _header():
    return _reviewed_group("B-2100S04P-A110", "access", "MCU", "J")


def _board(*, control_obligations):
    """A typed two-unit draft with independent terminal and control requirements."""
    owners = {
        "panel": ("INPUT TERMINAL", "Expose eight contacts", [
            {"kind": "physical", "original_obligation_id": "terminals", "component_class": "screw-terminal"},
            {"kind": "quantity", "original_obligation_id": "eight-contacts", "subject": "screw-terminal", "minimum": 8},
        ]),
        "control": ("MCU", "Passive bias, bypass and probe", [
            {"kind": "physical", "original_obligation_id": identifier, "component_class": feature}
            for identifier, feature in control_obligations
        ]),
    }
    source = IntentSlot(goal="Build a passive test panel with a bias and probe network", obligations=[
        row for _, _, rows in owners.values() for row in rows
    ])
    blocks, sheets, requirements = [], [], []
    for requirement, (sheet, purpose, obligations) in owners.items():
        ids = [row["original_obligation_id"] for row in obligations]
        name = requirement.upper()
        blocks.append({
            "name": name, "category": "interface" if requirement == "panel" else "sense",
            "purpose": purpose, "obligation_ids": ids,
        })
        sheets.append({"name": sheet, "stem": sheet.replace(" ", "_"), "role": "analog_block", "function": purpose})
        requirements.append({
            "id": requirement, "sheet": sheet, "role": "analog_block", "family": f"bespoke-{requirement}",
            "functional_blocks": [name], "obligation_ids": ids,
            "exact_part": "WJ126V-5.0-04P-14-00A" if requirement == "panel" else "B-2100S04P-A110",
            "declared_ports": [
                {"key": "pin1", "direction": "passive", "function": "Reference", "pin": "1"},
                {"key": "pin2", "direction": "passive", "function": "Test node", "pin": "2"},
            ],
            "ties": {"pin1": "GND"},
        })
    draft = ReviewedDraft(
        FunctionalSpec(blocks=blocks, obligations=source.obligations),
        ArchitectureIntent(
            sheets=sheets, requirements=requirements, obligations=source.obligations,
            signals=[{"name": "SENSE", "from": "panel.pin2", "to": "control.pin2"}],
        ),
    )
    selection = Composition(draft, ())
    state = normalized_draft(source, draft)
    frontier = resolve_units(state, project_root=None)
    scoped = {unit.requirement_ids[0]: unit.unit_id for unit in frontier.remaining}
    valid_bom = {
        scoped["panel"]: {"groups": [_terminals(2)]},
        scoped["control"]: {"groups": [_header(), _bias("MCU"), _cap("MCU"), _point()]},
    }
    return source, selection, state, scoped, valid_bom


@pytest.fixture
def board():
    return _board(control_obligations=(("bias", "resistor"), ("bypass", "capacitor"), ("probe", "test-point")))


def _failure(evidence, *, owners=(), refs=()):
    return BuildFailure(
        kind="design_defect", action="backtrack_bom", owner_stage="bom", fingerprint="missing-hardware",
        reason="The BOM omits required hardware", evidence=(evidence,), requirement_ids=owners, refs=refs,
    )


class _Replies:
    """In-process transport only; the runtime owns budgets, feedback and contracts."""

    def __init__(self, replies, *, settlements=()):
        self.replies = iter(replies)
        self.settlements = iter(settlements)
        self.calls = []

    def settle_reservation(self, reservation, model, in_tok, out_tok, cost, *, meta):
        pass

    def mark_uncertain(self, reservation, minimum):
        pass

    def chat(self, messages, **kwargs):
        self.calls.append((kwargs["meta_ctx"], messages[1]["content"]))
        result = next(self.replies)
        if isinstance(result, BaseException):
            raise result
        chat_dispatched()
        settled, uncertain = next(self.settlements, (0.0, 0.0))
        reservation = str(len(self.calls))
        if settled:
            settle_post(self, reservation, "local-test", 10, 10, settled, meta={})
        if uncertain:
            mark_post_uncertain(self, reservation, uncertain)
        draft_completed()
        return {
            "text": json.dumps(result), "finish_reason": "stop", "cost_usd": settled,
            "usage": {"prompt_tokens": 10},
        }

    def chat_with_tools(self, messages, tools, executor, **kwargs):
        return self.chat(messages, **kwargs)


def _runtime(root, source, *replies, settlements=()):
    provider = _Replies(replies, settlements=settlements)
    runtime = ProposalRuntime(
        lambda: provider, root, source.goal, progress=None, run_id="unit-repair", max_tokens=2048,
        max_retries=1, attempt_observer=None, core_defaults=None,
    )
    return runtime, provider.calls


@pytest.mark.parametrize("text", [
    pytest.param(RUN_10, id="dedicated-vreg-cap"),
    pytest.param(RUN_18, id="two-feedback-resistors"),
    pytest.param(RUN_22, id="ambiguous-cross-sheet"),
    pytest.param(RUN_639, id="mixed-crystal-rf-and-passives"),
    pytest.param(RUN_22_FB, id="descriptive-plus-proposed-resistor"),
    pytest.param(RUN_24_BOOT0, id="boot-resistor-and-test-point"),
    pytest.param(RUN_24_TERMINALS, id="eight-terminal-contacts"),
    pytest.param(RUN_08_REPLACE, id="isolator-replacement"),
    pytest.param(RUN_718, id="partially-fulfilled-passives"),
    pytest.param(RUN_719, id="adjacent-values-and-donors"),
    pytest.param("Add a bottom resistor (e.g., 3.3k to 4.7k) on the BUCK 3V3 sheet.", id="prose-range"),
    pytest.param("connect the positive terminal of C3 to GND", id="pin-not-part"),
    pytest.param("the flux capacitor is sad", id="unparseable"),
])
def test_archived_bom_words_without_typed_owner_cannot_repair_any_unit(board, tmp_path, text):
    source, selection, _, _, valid_bom = board
    proposals = {"units": deepcopy(valid_bom)}
    runtime, calls = _runtime(tmp_path, source)

    with pytest.raises(ValueError, match="cannot assign build defect to a mutable requirement"):
        resolve_proposals(source, selection, tmp_path, proposals, runtime, recovery=_failure(text))

    assert proposals["units"] == valid_bom
    assert not calls


def test_typed_bom_recovery_refuses_combined_owners(board, tmp_path):
    source, selection, _, _, valid_bom = board
    proposals = {"units": deepcopy(valid_bom)}
    runtime, calls = _runtime(tmp_path, source)

    with pytest.raises(ValueError, match="ambiguous build-repair scope"):
        resolve_proposals(
            source, selection, tmp_path, proposals, runtime,
            recovery=_failure(RUN_22, owners=("panel", "control")),
        )

    assert proposals["units"] == valid_bom
    assert not calls


@pytest.mark.parametrize("missing", ["terminals", "bias", "bypass", "probe"])
def test_partial_bom_does_not_unlock_wiring_or_borrow_other_unit_parts(board, missing):
    _, _, state, units, valid_bom = board
    target = "panel" if missing == "terminals" else "control"
    sibling = "control" if target == "panel" else "panel"
    proposals = deepcopy(valid_bom)
    if target == "panel":
        proposals[units[target]]["groups"] = [_terminals(1)]
    else:
        missing_group, = (group for group in valid_bom[units[target]]["groups"] if group["id"] == missing)
        proposals[units[target]]["groups"] = [
            group for group in proposals[units[target]]["groups"] if group["id"] != missing
        ]
        # A donor of the exact same value/part is accepted on its own sheet;
        # it cannot satisfy a different unit's requirement.
        proposals[units[sibling]]["groups"].append({**missing_group, "sheet": "INPUT TERMINAL"})

    resolved = resolve_units(state, project_root=None, proposals=proposals)
    assert resolved.stage == "bom" and resolved.graph is None
    (unit,) = resolved.remaining
    assert unit.unit_id == units[target] and unit.requirement_ids == (target,)
    (diagnostic,) = resolved.diagnostics
    assert diagnostic.code == "physical_obligation_unfulfilled"
    assert diagnostic.requirement_id == target
    assert any(f"{target}:{missing}:" in line for line in diagnostic.defects["physical-obligation-unfulfilled"])
    assert route_work_unit_ids(resolved.diagnostics, resolved.units) == (units[target],)
    assert units[sibling] in resolved.accepted and units[target] not in resolved.accepted
    assert resolve_units(state, project_root=None, proposals=valid_bom).stage == "wiring"


def test_equivalent_unfulfilled_draft_stops_without_another_dispatch(board, tmp_path):
    source, selection, _, units, valid_bom = board
    panel, control = units["panel"], units["control"]
    groups = [_terminals(1), _bias("INPUT TERMINAL")]
    proposals = {"units": {**valid_bom, panel: {"groups": groups}}}
    before = deepcopy(proposals)
    reworded = {"groups": [
        {**group, "id": f"renamed_{index}", "sourcing_note": "A different description"}
        for index, group in enumerate(reversed(groups))
    ]}
    runtime, calls = _runtime(tmp_path, source, reworded)

    with pytest.raises(ValueError, match="repeated equivalent rejected proposal"):
        resolve_proposals(source, selection, tmp_path, proposals, runtime)

    ((context, prompt),) = calls
    assert context["proposal_scope"] == panel and context["draft_purpose"] == "corrective"
    assert "requires 8 real screw-terminal contact(s), found 4" in prompt
    assert control in prompt  # accepted sibling, not another repair target
    assert proposals == before


def test_distinct_incomplete_revisions_hit_the_real_unit_limit_not_a_redraft(board, tmp_path):
    source, selection, _, units, valid_bom = board
    panel, control = units["panel"], units["control"]
    proposals = {"units": {control: valid_bom[control]}}
    before = deepcopy(proposals)
    # Change actual parts, not wording, while leaving the same terminal deficit.
    # With one configured repair round, the existing BOM scope cap admits five drafts.
    retries = [{"groups": [_terminals(1), {
        "id": "unrelated", "sheet": "INPUT TERMINAL", "quantity": index,
        "reference_prefix": "R", "value": "10k", "symbol": "Device:R",
        "footprint": "Resistor_SMD:R_0603_1608Metric",
    }]} for index in range(1, 6)]
    runtime, calls = _runtime(tmp_path, source, *retries)

    with pytest.raises(ProposalFailure) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime)

    assert stopped.value.failure_kind == "unit_repair_exhausted"
    assert "requires 8 real screw-terminal contact(s), found 4" in str(stopped.value)
    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [("bom", panel)] * 5
    assert all("requires 8 real screw-terminal contact(s), found 4" in prompt for _, prompt in calls[1:])
    assert proposals == before


def _wiring_for_frontier(frontier):
    proposals = {}
    for unit in frontier.remaining:
        assignments = []
        for ref, pin in unit.expected_pins:
            row = {"ref": ref, "pin": pin}
            if ref.startswith("J"):
                if pin == "1":
                    row["net"] = "GND"
                elif pin == "2":
                    row["net"] = "SENSE"
                else:
                    row["no_connect"] = True
            else:
                row["net"] = "GND" if pin == "2" else "SENSE"
            assignments.append(row)
        proposals[unit.unit_id] = {"pins": assignments}
    return proposals


def test_typed_bom_recovery_revisits_only_responsible_bom_and_its_wiring(tmp_path):
    source, selection, state, units, valid_bom = _board(control_obligations=(("access", "pin-header"),))
    panel, control = units["panel"], units["control"]
    baseline = resolve_units(state, project_root=tmp_path, proposals=valid_bom)
    wiring = _wiring_for_frontier(baseline)
    wiring_ids = {unit.requirement_ids[0]: unit.unit_id for unit in baseline.remaining}
    proposals = {"units": deepcopy({**valid_bom, **wiring})}

    # Adding another capacitor cannot excuse dropping the required header.
    # Only the complete responsible-unit correction can wire.
    complete = {"groups": [
        {**group, "quantity": 2} if group["id"] == "bypass" else group
        for group in valid_bom[control]["groups"]
    ]}
    partial = {"groups": [group for group in complete["groups"] if group["id"] != "access"]}
    next_frontier = resolve_units(
        state, project_root=tmp_path, proposals={panel: valid_bom[panel], control: complete},
    )
    revised_wiring = _wiring_for_frontier(next_frontier)
    runtime, calls = _runtime(tmp_path, source, partial, complete, revised_wiring[wiring_ids["control"]])
    recovery = _failure("The control bypass network needs an additional capacitor.", owners=("control",))

    resolve_proposals(source, selection, tmp_path, proposals, runtime, recovery=recovery)

    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [
        ("bom", control), ("bom", control), ("wiring", wiring_ids["control"]),
    ]
    assert "build_failure" in calls[0][1]
    assert "requires 1 real pin-header, found 0" in calls[1][1]
    assert proposals["units"][panel] == valid_bom[panel]
    assert proposals["units"][wiring_ids["panel"]] == wiring[wiring_ids["panel"]]
    final = resolve_units(state, project_root=tmp_path, proposals=proposals["units"])
    assert final.graph is not None
    bypass_mpn = _cap("MCU")["mpn"]
    assert sum(
        part["sheet"] == "MCU" and part.get("mpn") == bypass_mpn for part in final.graph["parts"]
    ) == 2


def test_recovery_from_owned_ref_rebinds_sibling_wiring_without_a_redraft(tmp_path):
    source, selection, state, units, valid_bom = _board(control_obligations=(("access", "pin-header"),))
    panel, control = units["panel"], units["control"]
    baseline = resolve_units(state, project_root=tmp_path, proposals=valid_bom)
    wiring = _wiring_for_frontier(baseline)
    prior_wiring_units = {unit.requirement_ids[0]: unit for unit in baseline.remaining}
    panel_unit = prior_wiring_units["panel"]
    prior_control = prior_wiring_units["control"]
    proposals = {"units": deepcopy({**valid_bom, **wiring})}
    before = deepcopy(proposals)
    correction = {"groups": [_terminals(3)]}
    rebuilt = resolve_units(
        state, project_root=tmp_path, proposals={**valid_bom, panel: correction},
    )
    revised = _wiring_for_frontier(rebuilt)
    new_control = next(unit for unit in rebuilt.remaining if unit.requirement_ids == ("control",))
    old_header, = (ref for ref in prior_control.refs if ref.startswith("J"))
    new_header, = (ref for ref in new_control.refs if ref.startswith("J"))
    assert old_header != new_header  # Same prefix, new refs after the extra terminal.

    # An unowned ref is not permission to repair the unit named by the note.
    runtime, calls = _runtime(tmp_path, source)
    with pytest.raises(ValueError, match="cannot assign build defect to a mutable requirement"):
        resolve_proposals(
            source, selection, tmp_path, proposals, runtime,
            recovery=_failure(RUN_24_TERMINALS, refs=("J999",)),
        )
    assert proposals == before and not calls

    runtime, calls = _runtime(tmp_path, source, correction, revised[panel_unit.unit_id],
                              settlements=((0.03, 0.0), (0.0, 0.07)))
    evidence = []
    resolve_proposals(
        source, selection, tmp_path, proposals, runtime,
        recovery=_failure(RUN_24_TERMINALS, refs=(panel_unit.refs[0],)), evidence=evidence,
    )

    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [
        ("bom", panel), ("wiring", panel_unit.unit_id),
    ]
    assert proposals["units"][control] == valid_bom[control]
    prior_pins = wiring[prior_control.unit_id]["pins"]
    rebound = proposals["units"][new_control.unit_id]["pins"]
    assert {(pin["ref"], pin["pin"], pin.get("net")) for pin in rebound} == {
        (new_header if pin["ref"] == old_header else pin["ref"], pin["pin"], pin.get("net"))
        for pin in prior_pins
    }
    (receipt,) = evidence
    assert receipt["outcome"] == "validated" and receipt["owner"]["unit_id"] == panel
    assert receipt["rebindings"][0]["ref_map"][old_header] == new_header
    assert receipt["totals"] == {"drafts": 2, "repair_attempts": 1, "cost_usd": 0.03,
                                  "uncertain_exposure_usd": 0.07}
    for payload, field in ((before["units"], "baseline_units_sha256"), (proposals["units"], "result_units_sha256")):
        assert receipt[field] == hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Pure replay proves that neither the receipt nor the resolver acquired
    # another provider call, and that the rebound pins pass the same gates.
    committed = deepcopy(proposals)
    resolve_proposals(source, selection, tmp_path, proposals, None)
    assert proposals == committed


def test_recovery_requires_all_owner_coordinates_to_agree(tmp_path):
    source, selection, state, _, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    panel = next(unit for unit in frontier.remaining if unit.requirement_ids == ("panel",))
    runtime, calls = _runtime(tmp_path, source)
    evidence = []

    with pytest.raises(StageSchemaError) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence,
                          recovery=_failure(RUN_24_TERMINALS, owners=("control",), refs=(panel.refs[0],)))

    assert stopped.value.diagnostic["code"] == "contradictory_build_repair_scope"
    assert evidence[0]["terminal"]["classes"] == ["ambiguity"]
    assert evidence[0]["attempts"] == [] and not calls
    assert proposals == before


@pytest.mark.parametrize(("code", "category"), [
    ("courtyards_overlap", "placement"), ("unconnected", "routing"), ("stock_unavailable", "stock"),
    ("missing_qualification", "missing_qualification"), ("pin_allocation_inconclusive", "bounded_search_exhaustion"),
    ("unsatisfied_pin_capability", "infeasibility"),
])
def test_non_electrical_or_unproven_defects_cannot_replace_a_local_bom(tmp_path, code, category):
    source, selection, state, _, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    failure = replace(_failure("measured count: 3", owners=("control",)), diagnostics=(
        {"code": code, "message": "The gate refused", "evidence": ["measured count: 3"]},
    ))
    runtime, calls = _runtime(tmp_path, source)
    evidence = []

    with pytest.raises(StageSchemaError) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, recovery=failure, evidence=evidence)

    assert stopped.value.diagnostic["code"] == "build_repair_not_authorized"
    assert evidence[0]["trigger"]["classes"] == [category]
    assert evidence[0]["trigger"]["findings"][0]["evidence"] == ["measured count: 3"]
    assert evidence[0]["next_actions"] and evidence[0]["allowed_remedies"] == []
    assert proposals == before and not calls


def test_repeated_deficit_with_distinct_candidates_stops_and_accounts_all_calls(tmp_path):
    source, selection, state, units, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    rejected = [
        {"groups": [_terminals(1), {**_bias("INPUT TERMINAL"), "quantity": quantity}]}
        for quantity in (1, 2)
    ]
    failure = _failure(RUN_24_TERMINALS, owners=("panel",))
    settlements = ((0.01, 0.0), (0.0, 0.10))
    runtime, calls = _runtime(tmp_path, source, *rejected, settlements=settlements)
    evidence = []

    with pytest.raises(ProposalFailure) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence, recovery=failure)

    assert stopped.value.failure_kind == "proposal_repeated_defect"
    assert [meta["proposal_scope"] for meta, _ in calls] == [units["panel"], units["panel"]]
    (receipt,) = evidence
    one, two = receipt["validations"]
    assert one["candidate_fingerprint"] != two["candidate_fingerprint"]
    assert one["diagnostic_sha256"] == two["diagnostic_sha256"]
    assert "requires 8 real screw-terminal contact(s), found 4" in one["diagnostic"]["message"]
    assert receipt["totals"] == {"drafts": 2, "repair_attempts": 2, "cost_usd": 0.01,
                                  "uncertain_exposure_usd": 0.10}
    assert proposals == before
    replayed = []
    runtime, _ = _runtime(tmp_path, source, *rejected, settlements=settlements)
    with pytest.raises(ProposalFailure) as replay:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=replayed, recovery=failure)
    assert replay.value.failure_kind == stopped.value.failure_kind
    assert replayed == evidence


def test_recovery_cannot_reduce_accepted_named_order_even_when_locally_valid(tmp_path):
    source, selection, _, units, bom = _board(control_obligations=(("access", "pin-header"),))
    source = source.model_copy(update={"named_parts": [_terminals(3)["mpn"]]})
    state = normalized_draft(source, selection.draft)
    panel = units["panel"]
    bom[panel] = {"groups": [_terminals(3)]}
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    candidates = [{"groups": [_terminals(2), {**_bias("INPUT TERMINAL"), "quantity": quantity}]}
                  for quantity in (1, 2)]
    assert all(resolve_units(state, project_root=tmp_path, proposals={**bom, panel: candidate}).stage == "wiring"
               for candidate in candidates)
    runtime, calls = _runtime(tmp_path, source, *candidates)
    evidence = []

    with pytest.raises(ProposalFailure) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence,
                          recovery=_failure("The panel needs one local repair.", owners=("panel",)))

    assert stopped.value.failure_kind == "proposal_repeated_defect"
    assert [meta["stage"] for meta, _ in calls] == ["bom", "bom"]
    assert evidence[0]["validations"][0]["diagnostic"]["code"] == "named_order_changed"
    assert proposals == before


def test_wiring_recovery_preserves_other_contacts_in_the_same_unit(tmp_path):
    source, selection, state, _, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    wiring = _wiring_for_frontier(frontier)
    panel = next(unit for unit in frontier.remaining if unit.requirement_ids == ("panel",))
    ref, sibling_ref = panel.refs
    key = panel.unit_id
    proposals = {"units": {**bom, **wiring}}
    functionally_local = {"pins": [
        {"ref": ref, "pin": "3", "net": "GND"} if (pin["ref"], pin["pin"]) == (ref, "3") else pin
        for pin in wiring[key]["pins"]
    ]}
    unrelated_change = {"pins": [
        {"ref": pin["ref"], "pin": pin["pin"], "net": "GND"}
        if (pin["ref"], pin["pin"]) in {(ref, "4"), (sibling_ref, "3")} else pin
        for pin in functionally_local["pins"]
    ]}
    runtime, calls = _runtime(tmp_path, source, unrelated_change, functionally_local)
    evidence = []
    failure = replace(_failure("Local panel contact has no return.", refs=(ref,)),
                      action="repair_wiring", owner_stage="wiring", gate_codes=("9.11",), pins=((ref, "3"),))

    resolve_proposals(source, selection, tmp_path, proposals, runtime, recovery=failure, evidence=evidence)

    assert [meta["proposal_scope"] for meta, _ in calls] == [key, key]
    assert set(evidence[0]["validations"][0]["diagnostic"]["evidence"]) == {f"{ref}.4", f"{sibling_ref}.3"}
    for unit_id, payload in {**bom, **wiring}.items():
        if unit_id != key:
            assert proposals["units"][unit_id] == payload
    result = resolve_units(state, project_root=tmp_path, proposals=proposals["units"])
    assert {"ref": sibling_ref, "pin": "3"} in result.graph["no_connect_pins"]
    assert {"ref": ref, "pin": "3"} in next(
        row for row in result.graph["connections"] if row["net_name"] == "GND" and row["sheet"] == panel.sheet
    )["endpoints"]


def test_bom_recovery_preserves_unrelated_parts_inside_the_owner(tmp_path):
    source, selection, state, units, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    wiring = _wiring_for_frontier(frontier)
    proposals = {"units": {**bom, **wiring}}
    owner_ref, = (part["ref"] for part in frontier.prompt_state["bom"]["parts"] if part.get("mpn") == _cap("MCU")["mpn"])
    control = units["control"]
    repair = {"groups": [
        {**group, "quantity": 2} if group["id"] == "bypass" else group for group in bom[control]["groups"]
    ]}
    sibling_removed = {"groups": [group for group in repair["groups"] if group["id"] != "bias"]}
    rebuilt = resolve_units(state, project_root=tmp_path, proposals={**bom, control: repair})
    wiring_control = next(unit for unit in rebuilt.remaining if unit.requirement_ids == ("control",))
    runtime, calls = _runtime(tmp_path, source, sibling_removed, repair, _wiring_for_frontier(rebuilt)[wiring_control.unit_id])
    evidence = []

    resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence,
                      recovery=_failure("Local bypass needs another capacitor.", refs=(owner_ref,)))

    assert [meta["proposal_scope"] for meta, _ in calls] == [control, control, wiring_control.unit_id]
    assert evidence[0]["validations"][0]["diagnostic"]["code"] == "bom_assignment_outside_scope"
    result = resolve_units(state, project_root=tmp_path, proposals=proposals["units"])
    parts = result.graph["parts"]
    assert sum(part.get("mpn") == _cap("MCU")["mpn"] for part in parts) == 2
    assert any(part.get("mpn") == _bias("MCU")["mpn"] for part in parts)


def test_runtime_budget_refusal_keeps_prior_spend_without_dispatching_again(tmp_path):
    source, selection, state, _, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    runtime, _ = _runtime(tmp_path, source, {"groups": [_terminals(1)]},
                          BudgetExceeded("project limit"), settlements=((0.02, 0.0),))
    evidence = []

    with pytest.raises(BudgetExceeded) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence,
                          recovery=_failure(RUN_24_TERMINALS, owners=("panel",)))

    (receipt,) = evidence
    assert stopped.value.proposal_recovery == receipt
    assert receipt["terminal"]["code"] == "budget_refused"
    assert [attempt["drafts"] for attempt in receipt["attempts"]] == [1, 0]
    assert receipt["totals"]["cost_usd"] == 0.02
    assert proposals == before


def test_invalid_response_cannot_request_a_generic_build_repair_retry(tmp_path):
    source, selection, state, _, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    runtime, calls = _runtime(tmp_path, source, "not a JSON object", settlements=((0.02, 0.0),))
    evidence = []

    with pytest.raises(ProposalFailure) as stopped:
        resolve_proposals(source, selection, tmp_path, proposals, runtime, evidence=evidence,
                          recovery=_failure(RUN_24_TERMINALS, owners=("panel",)))

    assert stopped.value.correction is not None and len(calls) == 1
    assert evidence[0]["attempts"][0]["failure_kind"] == stopped.value.failure_kind
    assert evidence[0]["totals"]["cost_usd"] == 0.02
    assert proposals == before


def test_equivalent_bom_recovery_stops_before_rewiring(tmp_path):
    source, selection, state, units, bom = _board(control_obligations=(("access", "pin-header"),))
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    proposals = {"units": {**bom, **_wiring_for_frontier(frontier)}}
    before = deepcopy(proposals)
    panel = units["panel"]
    equivalent = {"groups": [{**_terminals(2), "id": "renamed"}]}
    runtime, calls = _runtime(tmp_path, source, equivalent)

    with pytest.raises(ValueError, match="repeated equivalent rejected proposal"):
        resolve_proposals(
            source, selection, tmp_path, proposals, runtime,
            recovery=_failure(RUN_24_TERMINALS, owners=("panel",)),
        )

    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [("bom", panel)]
    assert proposals == before


def test_aggregate_sibling_defect_does_not_expand_a_typed_recovery(board, tmp_path):
    source, selection, state, units, bom = board
    panel = units["panel"]
    frontier = resolve_units(state, project_root=tmp_path, proposals=bom)
    wiring = _wiring_for_frontier(frontier)
    original = {"units": {**bom, **wiring}}
    before = deepcopy(original)
    correction = {"groups": [_terminals(3)]}
    rebuilt = resolve_units(state, project_root=tmp_path, proposals={**bom, panel: correction})
    owner = next(unit for unit in rebuilt.remaining if unit.requirement_ids == ("panel",))
    runtime, calls = _runtime(tmp_path, source, correction, _wiring_for_frontier(rebuilt)[owner.unit_id])

    # These older trials passed their local gates, but the aggregate gate does
    # not count model support components as witnesses for the exact header.
    with pytest.raises(StageSchemaError) as stopped:
        resolve_proposals(
            source, selection, tmp_path, original, runtime,
            recovery=_failure(RUN_24_TERMINALS, owners=("panel",)),
        )

    diagnostic = stopped.value.diagnostic
    assert diagnostic["code"] == "constructed_circuit_invalid"
    assert {row.get("requirement_id") for row in diagnostic["findings"]} == {"control"}
    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [
        ("bom", panel), ("wiring", owner.unit_id),
    ]
    assert original == before


def test_bom_boundary_returns_validated_bom_without_a_wiring_request(board, tmp_path):
    source, selection, _, units, valid_bom = board
    panel, control = units["panel"], units["control"]
    proposals = {"units": {panel: valid_bom[panel]}}
    runtime, calls = _runtime(tmp_path, source, valid_bom[control])

    bom = resolve_proposals(source, selection, tmp_path, proposals, runtime, through="bom")

    assert proposals["units"] == valid_bom
    assert [(meta["stage"], meta["proposal_scope"]) for meta, _ in calls] == [("bom", control)]
    assert {part["resolution_id"] for part in bom["parts"]} == {panel, control}
    assert not bom["connections"]


def test_wiring_commit_rejects_empty_netlist(tmp_path, capsys):
    # 719's death: the wiring stage committed {"connections": [],
    # "no_connect_pins": []} as ok:true because every wiring check is gated
    # behind a non-empty connections list. An empty netlist must now reject at
    # wiring commit (retry), not at build time (rc3).
    kdir = tmp_path / ".kicraft"
    kdir.mkdir(parents=True, exist_ok=True)
    state_path = kdir / "state.json"
    state_path.write_text(json.dumps({
        "bom": {
            "parts": [{
                "ref": "R1", "value": "10k", "symbol": "Device:R",
                "footprint": "Resistor_SMD:R_0603_1608Metric", "sheet": "MAIN",
                "mpn": None, "datasheet": None, "sourcing_note": None,
                "side": None, "source_leaf": None,
            }],
        },
    }))
    slot = tmp_path / "wiring_slot.json"
    slot.write_text(json.dumps({"connections": [], "no_connect_pins": []}))
    rc = main([
        "stage-commit", "wiring",
        "--slot-file", str(slot),
        "--no-archive",
        str(state_path),
    ])
    out = capsys.readouterr().out
    payload = json.loads(out) if out.strip() else {}
    assert rc != 0
    assert payload.get("ok") is False
