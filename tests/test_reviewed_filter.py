from copy import deepcopy

import pytest

from kicraft.design.models import IntentSlot
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.reviewed_filter import prepare_filter, preflight_filter
from kicraft.eval.electrical_pilot import verify_channel


@pytest.fixture
def pilot():
    _, brief, facts, _, _ = next(inventory())
    return IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )


def test_neighbor_and_envelope(pilot):
    source = deepcopy(pilot)
    source.named_parts.append("3296W-1-103LF")
    source.goal = "Reviewed analog channel"
    for i, row in enumerate(source.obligations):
        row.original_obligation_id = f"fact-{i}"
    source.obligations.reverse()
    for intent in [pilot, source]:
        draft = prepare_filter(intent)
        assert draft.spec.blocks[0].count == 2
        assert len(draft.architecture.signals) == 2
        assert {o.original_obligation_id for o in draft.architecture.obligations} == {
            o.original_obligation_id for o in intent.obligations
        }
    source.named_parts[-1] = "3296W-1-104LF"
    with pytest.raises(ValueError, match="exact"):
        prepare_filter(source)


def test_direct_contact_map_and_substitution(tmp_path):
    from kicraft.server.reviewed_filter import prepare_passive, _construct
    from kicraft.eval.electrical_pilot import verify_breakout
    from kicraft.design.synthesis.validation import check_named_part_substitutions

    _, brief, facts, _, _ = next(c for c in inventory() if c[0]["slug"] == "usb-c-full-breakout")
    source = IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )
    source.goal = "Passive test adapter"
    source.obligations.reverse()
    _, bom = _construct(source, tmp_path, prepare_passive(source))
    verify_breakout(bom)
    assert check_named_part_substitutions(source, bom).ok
    jack = next(p for p in bom.parts if p.mpn == "12401610E4#2A")
    jack.footprint = "Connector_Generic:Conn_01x04"
    assert not check_named_part_substitutions(source, bom).ok
    contact = next(p for net in bom.connections for p in net.endpoints if p.pin == "B7")
    contact.pin = "A7"
    with pytest.raises(ValueError, match="contact"):
        verify_breakout(bom)
    next(o for o in source.obligations if o.kind == "quantitative").value = 0.05
    with pytest.raises(ValueError, match="witness"):
        prepare_passive(source)


def test_open_shield_and_wrong_wiper_are_detected(pilot, tmp_path):
    bom = preflight_filter(pilot, tmp_path)
    verify_channel(bom)
    for role, pin in [("bnc", "4"), ("trim_pot", "2")]:
        ref = next(p.ref for p in bom.parts if p.lowering_role == role)
        endpoint = next(
            p for net in bom.connections for p in net.endpoints if p.ref == ref and p.pin == pin
        )
        endpoint.pin = "9"
        with pytest.raises(ValueError, match="signal path"):
            verify_channel(bom)
        endpoint.pin = pin


def test_filter_egress_requires_the_connected_output_jack(pilot, tmp_path):
    from kicraft.design.models import Architecture
    from kicraft.design.synthesis.validation import check_fs_connections_mapped
    from kicraft.server.reviewed_filter import _construct

    draft = prepare_filter(pilot, capacitor="C2012C0G1H103JT000N")
    architecture, bom = _construct(pilot, tmp_path, draft)
    verify_channel(bom)
    actual = Architecture.model_validate(architecture)
    assert check_fs_connections_mapped(draft.spec, actual).ok
    from kicraft.design.synthesis.validation import check_breakout_connectivity

    assert check_breakout_connectivity(pilot, bom, actual).ok
    assert not check_breakout_connectivity(pilot, bom).ok
    next(r for r in actual.requirements if r.id == "outlet").ports["signal"] = "GND"
    assert not check_fs_connections_mapped(draft.spec, actual).ok


def test_coax_labels_require_both_ends_of_the_passive_network(pilot, tmp_path):
    from kicraft.design.models import ConversationState
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.server.reviewed_filter import _construct

    arch, bom = _construct(pilot, tmp_path, prepare_filter(pilot))
    state = ConversationState(architecture=arch, bom=bom)
    titles = {row["ref"]: row["title"] for row in reviewed_interface_facts(state)}
    assert {
        part.lowering_requirement_id: titles[part.ref]
        for part in bom.parts
        if part.lowering_role == "bnc"
    } == {"inlet": "IN", "outlet": "OUT"}
    pot = next(p.ref for p in bom.parts if p.lowering_role == "trim_pot")
    next(
        ep for net in bom.connections for ep in net.endpoints if ep.ref == pot and ep.pin == "2"
    ).pin = "9"
    assert not reviewed_interface_facts(state)


def test_named_capacitor_cannot_be_replaced(pilot):
    pilot.named_parts.append("C0805C103J5GACTU")
    with pytest.raises(ValueError, match="exact timing order"):
        prepare_filter(pilot, capacitor="C2012C0G1H103JT000N")


def test_extra_channel_is_not_silently_discarded(pilot):
    next(row for row in pilot.obligations if row.kind == "quantity").minimum = 3
    with pytest.raises(ValueError, match="count"):
        prepare_filter(pilot)


def test_reviewed_decisions_are_not_auto_defaulted_or_retried(pilot, tmp_path, monkeypatch):
    import json
    from kicraft.design.models import ConversationState
    from kicraft.server import session
    from kicraft.server.electrical_session import QUESTION

    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot, electrical_plan={}).model_dump_json())

    def run(answers=None):
        return session.run_session(
            tmp_path, pilot.goal, ["architecture"], answers=answers, auto_default_questions=True
        )

    monkeypatch.setattr(session, "drive_chain", lambda *a, **kw: pytest.fail("provider fallback"))
    assert run()["status"] == "awaiting_input"
    saved = path.read_bytes()
    assert json.loads(saved)["open_questions"][0]["answer"] is None
    assert run()["status"] == "awaiting_input"
    reject = [{"text": QUESTION, "answer": "matched 50 ohm"}]
    first = run(reject)
    assert not first["retryable"] and first["failure_kind"] == "electrical_conflict"
    assert first["signature"] == run(reject)["signature"]
    assert path.read_bytes() == saved


def test_material_user_question_precedes_operating_point_even_with_defaults(pilot, tmp_path):
    from kicraft.design.models import ConversationState, Question
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.server.session import run_session

    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    question = Question(text="Which input impedance?", stage="intent", blocking=True)
    path.write_text(ConversationState(intent=pilot, open_questions=[question]).model_dump_json())
    before = path.read_bytes()
    result = run_session(tmp_path, pilot.goal, DESIGN_STAGES, auto_default_questions=True)
    assert result["status"] == "awaiting_input" and result["questions"] == [question.model_dump()]
    assert path.read_bytes() == before


def test_interrupted_decision_write_preserves_existing_intent(pilot, tmp_path, monkeypatch):
    import os
    from kicraft.design.models import ConversationState
    from kicraft.server.session import run_session

    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot, electrical_plan={}).model_dump_json())
    original = path.read_bytes()

    def interrupt(src, dst):
        assert dst == path
        raise InterruptedError()

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(InterruptedError):
        run_session(tmp_path, pilot.goal, ["architecture"])
    assert path.read_bytes() == original


def test_reviewed_promotion_refuses_detached_or_changed_receipts(tmp_path):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import digest, verify_promotion

    state = ConversationState(electrical_plan={"graph": "approved"})
    config = {"electrical_plan_sha256": digest(state.electrical_plan)}
    path = tmp_path / "state.json"
    path.write_text(ConversationState().model_dump_json())
    with pytest.raises(ValueError, match="Missing or changed"):
        verify_promotion(path, None, config, do_fab=True)
    with pytest.raises(ValueError, match="Missing or changed"):
        verify_promotion(path, state, {}, do_fab=True)
    with pytest.raises(ValueError, match="changed while routing"):
        verify_promotion(path, state, config, do_fab=True)


def test_reviewed_scope_changes_with_ports_or_stock(pilot, tmp_path):
    from kicraft.server.electrical_session import resume_scope, digest, PROFILE
    from kicraft.server.reviewed_filter import _construct
    from kicraft.design.models import Architecture

    draft = prepare_filter(pilot)
    arch, bom = _construct(pilot, tmp_path, draft)
    expected = dict(
        requirements=digest(pilot.model_dump()),
        spec=digest(draft.spec.model_dump()),
        architecture=digest(Architecture.model_validate(arch).model_dump()),
        profile=PROFILE,
        inventory="next",
    )
    state = dict(
        electrical_plan={**expected, "inventory": "old"},
        functional_spec=draft.spec.model_dump(),
        architecture=arch,
        bom=bom.model_dump(),
    )
    assert resume_scope(state, expected) == "bom"
    state["architecture"]["requirements"][0]["ports"]["input"] = "ANOTHER_SOURCE"
    assert resume_scope(state, expected) == "architecture"
