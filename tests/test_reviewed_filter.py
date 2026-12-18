from copy import deepcopy
import json

import pytest

from kicraft.design.models import IntentSlot, QuantityObligation
from kicraft.eval.electrical_baseline import inventory
from kicraft.server.reviewed_filter import prepare_filter, preflight_filter
from kicraft.design.reviewed_composition import verify_channel


@pytest.fixture
def pilot():
    _, brief, facts, _, _ = next(inventory())
    return IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )


def test_control_in_conversion_proves_trim_but_not_an_unstated_mechanism(pilot, tmp_path):
    pilot.obligations = [row for row in pilot.obligations if row.kind != "adjustability"]
    conversion = next(row for row in pilot.obligations if row.kind == "conversion")
    conversion.behavior = "Passive RC low-pass filtering with cutoff frequency controlled by a trim potentiometer"
    verify_channel(preflight_filter(pilot, tmp_path))
    conversion.behavior = "Passive RC low-pass filtering"
    with pytest.raises(ValueError, match="adjustment"):
        prepare_filter(pilot)


def test_analog_port_requires_a_wired_signal_and_shield(pilot, tmp_path):
    from kicraft.design.models import Architecture, ExternalInterfaceObligation
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.reviewed_filter import _construct

    pilot.obligations.append(ExternalInterfaceObligation(
        kind="external_interface", original_obligation_id="port", protocol="analog-signal"))
    raw, bom = _construct(pilot, tmp_path, prepare_filter(pilot))
    arch = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(arch, bom).ok
    connector = next(req for req in arch.requirements if req.id == "outlet")
    assert pilot.obligations[-1] in connector.obligations
    broken = arch.model_copy(deep=True)
    broken.inter_sheet_nets = [n for n in broken.inter_sheet_nets if n.name != connector.ports["signal"]]
    assert not check_requirement_physical_realization(broken, bom).ok
    connector.ports["signal"] = "GND"
    assert not check_requirement_physical_realization(arch, bom).ok


def test_component_descriptors_are_not_exact_orders(pilot, tmp_path):
    from kicraft.design.synthesis.validation import check_named_part_substitutions
    pilot.named_parts = ['BNC connector', 'trim potentiometer']
    bom = preflight_filter(pilot, tmp_path)
    verify_channel(bom)
    pilot.named_parts.append("trim pot")
    assert check_named_part_substitutions(pilot, bom).ok
    bom.connections.clear()
    assert not check_named_part_substitutions(pilot, bom).ok
    pilot.named_parts.append('BNC connector 75 ohm')
    with pytest.raises(ValueError, match='exact order'):
        prepare_filter(pilot)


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


@pytest.mark.parametrize("behavior", [
    "passively low-pass filter the input signal",
    "Passive lowpass filtering of the analog input",
    "Passive RC network attenuates higher frequencies above its adjustable cutoff frequency.",
    "Passive RC low-pass filtering with cutoff frequency set by the trim potentiometer.",
])
def test_passive_filter_equivalence_constructs_the_same_channel(pilot, tmp_path, behavior):
    pilot.goal = "A passive adjustable analog channel"
    conversion = next(row for row in pilot.obligations if row.kind == "conversion")
    conversion.output_kind = "analog signal"
    conversion.behavior = behavior
    pilot.obligations.append(QuantityObligation(
        kind="quantity", original_obligation_id="trimmer-count",
        subject="trim potentiometers", minimum=1,
    ))
    verify_channel(preflight_filter(pilot, tmp_path))


@pytest.mark.parametrize("field, incompatible", [
    ("behavior", "actively low-pass filter the input signal"),
    ("behavior", "passively high-pass filter the input signal"),
    ("behavior", "passively low-pass filter the input signal with a 50 ohm termination"),
    ("output_kind", "digitized low-pass-filtered signal"),
])
def test_filter_does_not_erase_distinct_requirements(pilot, field, incompatible):
    conversion = next(row for row in pilot.obligations if row.kind == "conversion")
    setattr(conversion, field, incompatible)
    with pytest.raises(ValueError, match="unsupported filter obligation"):
        prepare_filter(pilot)


def test_passive_interface_proof_requires_every_exposed_contact(tmp_path):
    from kicraft.design.models import Architecture
    from kicraft.design.synthesis.validation import check_requirement_physical_realization
    from kicraft.server.composition import resolve_composition
    from kicraft.server.reviewed_filter import _construct

    source = IntentSlot(goal="Expose contacts", obligations=[
        dict(kind="physical", original_obligation_id="inlet", component_class="usb-c-receptacle"),
        dict(kind="physical", original_obligation_id="bank", component_class="pin-header"),
        dict(kind="quantitative", original_obligation_id="pitch", quantity="header pitch",
             relation="equal", value=2.54, unit="mm"),
        dict(kind="external_interface", original_obligation_id="port", protocol="usb-c"),
    ])
    choice = resolve_composition(source)
    assert choice.complete
    raw, bom = _construct(source, tmp_path, choice.draft)
    arch = Architecture.model_validate(raw)
    assert check_requirement_physical_realization(arch, bom).ok
    next(ep for net in bom.connections for ep in net.endpoints if ep.pin == "B7").pin = "A7"
    assert any("E_EXTERNAL_INTERFACE 'receptacle'" in row
               for row in check_requirement_physical_realization(arch, bom).offenders)
    source.obligations[-1].protocol = "usb-pd"
    with pytest.raises(ValueError, match="port"):
        resolve_composition(source)


def test_direct_contact_map_and_substitution(tmp_path):
    from kicraft.server.reviewed_filter import prepare_passive, _construct
    from kicraft.design.reviewed_composition import verify_breakout
    from kicraft.design.synthesis.validation import check_named_part_substitutions

    _, brief, facts, _, _ = next(c for c in inventory() if c[0]["slug"] == "usb-c-full-breakout")
    source = IntentSlot(
        goal=brief, **{key: facts[key] for key in ("named_parts", "constraints", "obligations")}
    )
    source.goal = "Passive test adapter"
    source.named_parts.append("0.1-inch headers")
    source.obligations.reverse()
    count = QuantityObligation(kind="quantity", subject="usb-c-receptacle",
                               minimum=2, original_obligation_id="ports")
    source.obligations.append(count)
    with pytest.raises(ValueError, match="no passive breakout witness"):
        prepare_passive(source)
    count.minimum = 1
    draft = prepare_passive(source)
    assert count in draft.architecture.obligations
    _, bom = _construct(source, tmp_path, draft)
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


def test_straight_numbered_fanout_requires_matching_geometry_and_every_contact(tmp_path, monkeypatch):
    from test_inventory import _catalog, _reading
    from kicraft.design.sourcing_policy import verify_bom_sourcing
    from kicraft.parts_library.inventory import InventoryContext
    import time
    from kicraft.design import reviewed_fanout
    from kicraft.design.synthesis.validation import check_named_part_substitutions
    from kicraft.server.reviewed_filter import _construct
    from kicraft.server.composition import resolve_composition

    source = IntentSlot(goal="Passive breakout for a flex cable", named_parts=["FPC/FFC connector", "0.1-inch header"],
        obligations=[
            dict(kind="conversion", original_obligation_id="routing", input_kind="FPC/FFC connector pins",
                 output_kind="header positions", behavior="Direct one-to-one pin breakout"),
            dict(kind="physical", component_class="ffc-connector", original_obligation_id="flex"),
            dict(kind="physical", component_class="pin-header", original_obligation_id="carrier"),
            *[dict(kind="quantitative", original_obligation_id=key, quantity=name, relation="equal",
                   value=value, unit=unit) for key, name, value, unit in [
                ("width", "FPC/FFC connector pins", 24, "pins"), ("pitch", "connector pitch", 0.5, "mm"),
                ("carrier_pitch", "header pin pitch", 0.1, "inch"), ("contacts", "header contacts", 24, "contacts"),
            ]],
        ])
    selection = resolve_composition(source)
    assert selection.complete and reviewed_fanout in selection.contracts
    _, bom = _construct(source, tmp_path, selection.draft)
    reviewed_fanout.verify(bom)
    assert check_named_part_substitutions(source, bom).ok
    source.obligations[0].input_kind = "FPC/FFC contacts"
    source.obligations[0].behavior = "passive one-to-one connection"
    source.named_parts[0] = "24-pin 0.5 mm-pitch FPC/FFC connector"
    assert resolve_composition(source).complete and check_named_part_substitutions(source, bom).ok
    invalid = source.model_copy(update={"named_parts": ["24-pin 1.0 mm-pitch FPC/FFC connector"]})
    with pytest.raises(ValueError, match="independent mating"):
        reviewed_fanout.prepare(invalid)
    assert not check_named_part_substitutions(invalid, bom).ok
    at = time.time() - 60
    database = tmp_path / 'contacts.sqlite'
    monkeypatch.setenv('KICRAFT_JLCPARTS_DB', str(database))
    orders = [(2797213, 'KH-FG0.5-H2.0-24PIN', 'Shenzhen Kinghelm Elec', 'kinghelm'),
              (7430380, 'DS1021-1x24SF11-B', 'CONNFLY Elec', 'CONNFLY Elec')]
    _catalog(database, [(cid, mpn, 'connector', brand, 400, mpn, 24) for cid, mpn, brand, _ in orders], at)
    stock = {f'C{cid}': _reading(f'C{cid}', mpn, retail, at) for cid, mpn, _, retail in orders}

    def source_errors():
        return verify_bom_sourcing(bom, None, tmp_path, strict=True,
                                   inventory=InventoryContext(as_of=at, cached_retail=stock)).errors

    assert not source_errors()
    from kicraft.server.electrical_session import assets
    purchased = verify_bom_sourcing(bom, None, tmp_path, strict=True,
                                    inventory=InventoryContext(as_of=at, cached_retail=stock)).bom
    assert assets(tmp_path, purchased, strict=True)
    stock['C2797213']['manufacturer'] = 'unconfirmed'
    assert any('unverified supplier identity' in error for error in source_errors())
    first, second = [net.endpoints[0] for net in bom.connections[:2]]
    first.pin, second.pin = second.pin, first.pin
    with pytest.raises(ValueError, match="swapped"):
        reviewed_fanout.verify(bom)
    with pytest.raises(ValueError, match="orientation"):
        reviewed_fanout.check_constraints("Top-contact cable required")
    source.obligations[-1].value = 20
    with pytest.raises(ValueError, match="width"):
        reviewed_fanout.prepare(source)


def test_generic_unsourced_hardware_is_a_bom_refusal_not_a_compiler_crash(pilot, tmp_path):
    from kicraft.server.electrical_session import assets, ElectricalAuthorityError

    bom = preflight_filter(pilot, tmp_path)
    connector = next(p for p in bom.parts if p.lowering_role == "bnc")
    connector.lcsc = None
    with pytest.raises(ElectricalAuthorityError, match="sourceable exact order") as rejected:
        assets(tmp_path, bom, strict=False)
    assert rejected.value.stage == "bom"
    assert rejected.value.failure_kind == "electrical_unavailable"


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


def test_unrelated_intent_has_open_frontier(tmp_path):
    from kicraft.server.composition import resolve_composition

    unrelated = IntentSlot(
        goal="Power another board from USB-C",
        named_parts=["USB-C"],
        obligations=[dict(kind="physical", original_obligation_id="usb",
                          component_class="usb-c-receptacle")],
    )
    frontier = resolve_composition(unrelated)
    assert frontier.remaining == ('usb',) and not frontier.complete
    assert not frontier.protected


@pytest.mark.parametrize(
    ("refusal", "message"),
    [
        ("orders", "conflicting exact timing orders"),
        ("count", "incompatible connector count"),
        ("incomplete", "missing filter obligations"),
    ],
)
def test_claimed_rejections_never_become_model_work(pilot, tmp_path, refusal, message):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import compile_plan

    count = next(o for o in pilot.obligations if o.kind == "quantity")
    if refusal == "orders":
        pilot.named_parts.extend(["C2012C0G1H103JT000N", "C0805C103J5GACTU"])
    elif refusal == "count":
        count.minimum = 3
    else:
        pilot.obligations.remove(count)
    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    original = path.read_bytes()
    result = compile_plan(tmp_path, pilot.goal, json.loads(original), None)
    assert result["reviewed"] and result["failure_kind"] == "electrical_unsupported"
    assert message in result["message"]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("slug", "facts_to_display"),
    [
        ("rc-lowpass-bnc", ["At least 2 × bnc-connector", "Exclude microcontroller", "Named component: BNC"]),
        ("usb-c-full-breakout", ["header pitch: equal 0.1 in"]),
        ("hex-env-sensor", ["Board form factor: shape: hexagon"]),
    ],
)
def test_decision_displays_typed_facts(slug, facts_to_display, tmp_path):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import CONFIRM, compile_plan
    from kicraft.server.composition import resolve_composition

    _, brief, facts, _, shape = next(c for c in inventory() if c[0]["slug"] == slug)
    # Keep quantities, units, and outline exclusively in their typed fields.
    intent = IntentSlot(goal=brief, named_parts=facts["named_parts"], obligations=facts["obligations"],
                        form_factor={"shape": shape} if shape else None)
    state = ConversationState(intent=intent).model_dump(mode="json")
    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    path.write_text(json.dumps(state))
    result = compile_plan(tmp_path, brief, state, None)
    assert result["reviewed"] and result["status"] == "awaiting_input"
    (question,) = result["questions"]
    assert question["answer"] is None and CONFIRM in question["options"]
    assert resolve_composition(intent).profile in question["text"]
    for fact in facts_to_display:
        assert fact in question["text"]


def test_reviewed_brief_matches_exact_utf8_and_does_not_replace_bound_input(pilot, tmp_path):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import CONFIRM, compile_plan, digest

    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    bound = "Circuit à vérifier\r\nNo active load."
    input_path = tmp_path / "brief.txt"
    input_path.write_bytes(bound.encode())
    parked = compile_plan(tmp_path, bound, json.loads(path.read_bytes()))
    (question,) = parked["questions"]
    original = path.read_bytes()
    assert json.loads(original)["electrical_plan"]["brief"] == digest(bound)

    modified = bound.replace("\r\n", "\n")
    for caller_brief in (modified, bound):
        if caller_brief == bound:
            input_path.write_bytes(modified.encode())
        result = compile_plan(
            tmp_path, caller_brief, json.loads(original),
            answers=[{"text": question["text"], "answer": CONFIRM}],
        )
        assert (result["failure_kind"], result["retry_action"]) == (
            "electrical_conflict", "new_from_brief",
        )
        assert path.read_bytes() == original


@pytest.fixture
def reviewed_workspace(pilot, tmp_path, monkeypatch):
    import sqlite3

    from kicraft.design.models import ConversationState
    from kicraft.parts_library import lcsc_retail

    assembly_rows = [
        (2837587, "KH-BNC50-3511", "Through Hole", "Shenzhen Kinghelm Elec", "BNC Jack", 4),
        (34846, "3296W-1-103LF", "Through Hole", "BOURNS", "10kΩ Trimmer Potentiometer", 3),
        (76626, "C2012C0G1H103JT000N", "0805", "TDK", "10nF 50V C0G 0805 MLCC", 2),
        (2167597, "C0805C103J5GACTU", "0805", "KEMET", "10nF 50V C0G 0805 MLCC", 2),
    ]
    db_path = tmp_path / "catalog.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE jlc_components (lcsc INTEGER PRIMARY KEY, mfr TEXT, package TEXT, "
            "manufacturer TEXT, library_type TEXT, stock INTEGER, price TEXT, description TEXT, "
            "joints INTEGER, attributes TEXT DEFAULT '{}', datasheet TEXT DEFAULT '')"
        )
        db.executemany(
            "INSERT INTO jlc_components (lcsc,mfr,package,manufacturer,description,joints,"
            "library_type,stock,price) VALUES (?,?,?,?,?,?,'expand',1000,'1-:0.2')",
            assembly_rows,
        )
    retail = {
        f"C{code}": dict(product_code=f"C{code}", lcsc=f"C{code}", stock=1000, min_buy=1,
                         product_model=mpn, manufacturer=brand)
        for (code, mpn, _, maker, _, _), brand in zip(
            assembly_rows, ("Kinghelm", "BOURNS", "TDK", "KEMET"), strict=True
        )
    }
    monkeypatch.setenv("KICRAFT_JLCPARTS_DB", str(db_path))
    monkeypatch.setattr(lcsc_retail, "enabled", lambda: True)
    monkeypatch.setattr(lcsc_retail, "stock", retail.__getitem__)
    root = tmp_path / "workspace"
    path = root / ".kicraft/state.json"
    path.parent.mkdir(parents=True)
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    return root, path


@pytest.fixture
def in_process_commits(monkeypatch):
    from contextlib import redirect_stdout
    from io import StringIO

    from kicraft.design.cli_app import main
    from kicraft.server import electrical_session

    # Run the real commit validator with the same local observations as preflight,
    # without child process startup for every stage.
    def commit(stage, payload, staged, brief, project_stem, workspace):
        slot = staged.with_name("slot.json")
        slot.write_text(json.dumps(payload))
        monkeypatch.chdir(workspace)
        with redirect_stdout(StringIO()) as output:
            rc = main([
                "stage-commit", stage, str(staged), "--slot-file", str(slot), "--no-archive",
                "--project-stem", project_stem or "REVIEWED",
            ])
        return rc == 0, json.loads(output.getvalue())

    monkeypatch.setattr(electrical_session, "commit_stage", commit)
    return commit


def _approve(root, path, goal):
    from kicraft.server.electrical_session import CONFIRM, compile_plan

    parked = compile_plan(root, goal, json.loads(path.read_bytes()))
    (question,) = parked["questions"]
    result = compile_plan(
        root, goal, json.loads(path.read_bytes()),
        answers=[{"text": question["text"], "answer": CONFIRM}],
    )
    assert result["status"] == "ok", result.get("message")
    return result


def test_engineering_pilot_commits_only_after_explicit_confirmation(
    reviewed_workspace, in_process_commits, pilot,
):
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.eval.electrical_pilot import probe_project

    root, _ = reviewed_workspace
    project = root / "pilot"
    project.mkdir()
    witness = {}
    result = probe_project(pilot, project, witness)
    assert result["status"] == "ok", result.get("message")
    assert witness["committed_stages"] == list(DESIGN_STAGES)
    assert witness["resumed"] and witness["engineering_profile"] == result["receipt"]["profile"]


@pytest.mark.parametrize("old_digest", [None, "0" * 64])
def test_missing_or_changed_component_qualification_blocks_saved_wiring(
    reviewed_workspace, in_process_commits, pilot, old_digest,
):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import ElectricalAuthorityError, verify_saved

    root, path = reviewed_workspace
    _approve(root, path, pilot.goal)
    durable = ConversationState.model_validate_json(path.read_bytes())
    if old_digest is None:
        durable.electrical_plan.pop("component_qualification")
    else:
        durable.electrical_plan["component_qualification"] = old_digest
    path.write_text(durable.model_dump_json())
    with pytest.raises(ElectricalAuthorityError, match="stale") as refusal:
        verify_saved(root, durable)
    assert refusal.value.stage == "bom"


def test_layout_receipt_refresh_reuses_consent_and_does_not_recommit_unchanged_state(
    reviewed_workspace, in_process_commits, pilot,
):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import (
        ElectricalAuthorityError, compile_plan, digest, verify_saved,
    )

    root, path = reviewed_workspace
    fresh = _approve(root, path, pilot.goal)
    durable = ConversationState.model_validate_json(path.read_bytes())
    legacy_bom = durable.bom.model_dump(mode="json", exclude={"connections", "no_connect_pins"})
    durable.electrical_plan["layout"] = digest(legacy_bom)
    path.write_text(durable.model_dump_json())
    with pytest.raises(ElectricalAuthorityError, match="stale") as refusal:
        verify_saved(root, durable)
    assert refusal.value.stage == "bom"

    refreshed = compile_plan(root, pilot.goal, json.loads(path.read_bytes()), autonomous=True)
    assert refreshed["status"] == "ok", refreshed.get("message")
    assert refreshed["receipt"] == fresh["receipt"]
    assert [row["stage"] for row in refreshed["results"]] == ["bom", "wiring"]
    original = path.read_bytes()
    resumed = compile_plan(root, pilot.goal, json.loads(original))
    assert resumed["status"] == "ok" and resumed["results"] == []
    assert path.read_bytes() == original


def test_autonomous_pending_profile_keeps_a_distinct_build_receipt(
    reviewed_workspace, in_process_commits, pilot,
):
    from kicraft.design.models import ConversationState
    from kicraft.server import electrical_session as electrical

    root, path = reviewed_workspace
    initial = path.read_bytes()
    parked = electrical.compile_plan(root, pilot.goal, json.loads(initial))
    (question,) = parked["questions"]
    pending = path.read_bytes()
    other_point = [{"text": question["text"], "decision_id": question["decision_id"], "answer": "50 Ω"}]
    rejected = electrical.compile_plan(root, pilot.goal, json.loads(pending), answers=other_point, autonomous=True)
    assert rejected["failure_kind"] == "electrical_conflict"
    assert path.read_bytes() == pending

    published = electrical.compile_plan(root, pilot.goal, json.loads(pending), autonomous=True)
    assert published["status"] == "ok", published.get("message")
    receipt = published["receipt"]
    (decision,) = receipt["decisions"]
    assert decision["id"] != question["decision_id"]
    assert decision["source"] == "autonomous" and decision["answer"] == receipt["profile"]
    assert "not authorization to manufacture" in decision["implications"]
    original = path.read_bytes()
    approved = ConversationState.model_validate_json(original)
    assert not approved.open_questions
    config = {"electrical_plan_sha256": electrical.digest(receipt)}
    electrical.verify_promotion(path, approved, config, do_fab=False)
    replay = electrical.compile_plan(root, pilot.goal, json.loads(original))
    assert replay["status"] == "ok" and replay["results"] == []
    assert path.read_bytes() == original

    approved.electrical_plan["decisions"] = [{"id": question["decision_id"], "answer": electrical.CONFIRM}]
    forged = approved.model_dump_json()
    path.write_text(forged)
    config = {"electrical_plan_sha256": electrical.digest(approved.electrical_plan)}
    with pytest.raises(electrical.ElectricalAuthorityError, match="operating decision is stale"):
        electrical.verify_promotion(path, approved, config, do_fab=False)
    rejected = electrical.compile_plan(root, pilot.goal, json.loads(forged), autonomous=True)
    assert rejected["failure_kind"] == "electrical_conflict"
    assert path.read_text() == forged


def test_autonomous_pending_decision_refuses_changed_intent(pilot, tmp_path):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import compile_plan

    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    parked = compile_plan(tmp_path, pilot.goal, json.loads(path.read_bytes()))
    assert parked["status"] == "awaiting_input"
    stale = json.loads(path.read_bytes())
    stale["intent"]["constraints"].append("Use the existing bench fixture.")
    path.write_text(json.dumps(stale))
    before = path.read_bytes()
    rejected = compile_plan(tmp_path, pilot.goal, stale, autonomous=True)
    assert rejected["failure_kind"] == "electrical_conflict" and not rejected["questions"]
    assert path.read_bytes() == before


def test_autonomous_compiler_does_not_default_a_named_order_shortfall(reviewed_workspace, pilot):
    import os
    import sqlite3

    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import compile_plan

    root, path = reviewed_workspace
    pilot.named_parts.append("C2012C0G1H103JT000N")
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    before = path.read_bytes()
    with sqlite3.connect(os.environ["KICRAFT_JLCPARTS_DB"]) as db:
        db.execute("UPDATE jlc_components SET stock = 0 WHERE lcsc = 76626")
    result = compile_plan(root, pilot.goal, json.loads(before), autonomous=True)
    assert result["failure_kind"] == "electrical_unavailable" and result["last_stage"] == "bom"
    assert "C2012C0G1H103JT000N" in result["message"] and result["questions"] is None
    assert path.read_bytes() == before


def test_renewed_consent_preserves_old_approval_until_atomic_success(
    reviewed_workspace, in_process_commits, pilot, monkeypatch,
):
    from kicraft.design.models import ConversationState, Question
    from kicraft.server import electrical_session as electrical

    root, path = reviewed_workspace
    previous = _approve(root, path, pilot.goal)["receipt"]
    state = ConversationState.model_validate_json(path.read_bytes())
    independent = Question(text="Use the bench's BNC fixture?", stage="intent", blocking=True)
    state.open_questions.append(independent)
    path.write_text(state.model_dump_json())
    original = path.read_bytes()
    parked = electrical.compile_plan(root, pilot.goal, json.loads(original))
    assert parked["questions"] == [independent.model_dump()] and parked["reviewed"]
    assert path.read_bytes() == original

    # A successful Intent answer is staged separately by the session. The
    # resulting changed interpretation needs its own explicit confirmation.
    state.open_questions[0].answer = "Yes"
    state.intent.named_parts.append("3296W-1-103LF")
    updated = state.model_dump(mode="json")
    parked = electrical.compile_plan(
        root, pilot.goal, updated, original_state=json.loads(original),
    )
    (superseded,) = parked["questions"]
    old_pending = json.loads(path.read_bytes())
    assert old_pending["architecture"] == updated["architecture"]
    assert old_pending["bom"] == updated["bom"]
    assert {
        key: value for key, value in old_pending["electrical_plan"].items()
        if key != "pending_requirements"
    } == previous
    with pytest.raises(electrical.ElectricalAuthorityError, match="unresolved"):
        electrical.verify_saved(root, ConversationState.model_validate(old_pending))

    state = deepcopy(old_pending)
    state["intent"]["constraints"].append("Use the bench fixture.")
    renewed = electrical.compile_plan(root, pilot.goal, state, original_state=old_pending)
    (question,) = renewed["questions"]
    assert question["text"] != superseded["text"]
    original = path.read_bytes()
    state = json.loads(original)
    assert state["open_questions"] == [updated["open_questions"][0], question]
    assert electrical.compile_plan(root, pilot.goal, state)["questions"] == [question]
    assert path.read_bytes() == original

    stale = electrical.compile_plan(
        root, pilot.goal, state, answers=[{"text": superseded["text"], "answer": electrical.CONFIRM}],
    )
    assert stale["failure_kind"] == "electrical_conflict" and stale["retry_action"] is None
    alternate = electrical.compile_plan(
        root, pilot.goal, state, answers=[{"text": question["text"], "answer": "50 Ω load"}],
    )
    assert alternate["retry_action"] == "new_from_brief" and not alternate["retryable"]
    assert path.read_bytes() == original

    answers = [{"text": question["text"], "answer": electrical.CONFIRM}]
    with monkeypatch.context() as failure:
        stock = electrical.assess_reviewed(root=root, source=IntentSlot.model_validate(state["intent"]))
        from dataclasses import replace

        failure.setattr(
            electrical, "assess_reviewed",
            lambda *a, **kw: replace(stock, errors=("fixture: insufficient stock",)),
        )
        refused = electrical.compile_plan(root, pilot.goal, state, answers=answers)
        assert refused["failure_kind"] == "electrical_unavailable"
        assert path.read_bytes() == original
    approved = electrical.compile_plan(root, pilot.goal, state, answers=answers)
    assert approved["status"] == "ok", approved.get("message")
    published = json.loads(path.read_bytes())
    assert published["electrical_plan"] == approved["receipt"]
    assert "pending_requirements" not in published["electrical_plan"]
    assert published["open_questions"] == updated["open_questions"]


def test_native_authority_rechecks_questions_added_during_verification(
    reviewed_workspace, in_process_commits, pilot, monkeypatch,
):
    from kicraft.design.models import ConversationState, Question
    from kicraft.server import electrical_session as electrical

    root, path = reviewed_workspace
    _approve(root, path, pilot.goal)
    snapshot = ConversationState.model_validate_json(path.read_bytes())
    config = dict(electrical_plan_sha256=electrical.digest(snapshot.electrical_plan))
    electrical.verify_promotion(path, snapshot, config, do_fab=True)
    verify = electrical.verify_saved

    def verify_then_require_user_input(root, saved):
        verify(root, saved)
        saved.open_questions.append(Question(
            stage="wiring", text="Change the confirmation requirements?", material=True,
        ))
        path.write_text(saved.model_dump_json())

    monkeypatch.setattr(electrical, "verify_saved", verify_then_require_user_input)
    with pytest.raises(electrical.ElectricalAuthorityError, match="outstanding") as refusal:
        electrical.verify_promotion(path, snapshot, config, do_fab=True)
    assert refusal.value.stage == "wiring"
    assert refusal.value.failure_kind == "electrical_conflict"


@pytest.mark.parametrize("change", ["renewal", "older", "stock", "minimum", "identity", "expired", "assembly"])
def test_reviewed_publication_requires_current_materially_unchanged_inventory(
    reviewed_workspace, in_process_commits, pilot, monkeypatch, change,
):
    import os
    import sqlite3
    import time
    from datetime import datetime, timezone

    from kicraft.design.models import ConversationState
    from kicraft.fsutil import atomic_write_text
    from kicraft.parts_library import lcsc_retail
    from kicraft.parts_library.inventory import AS_OF_ENV
    from kicraft.server import electrical_session as electrical

    root, path = reviewed_workspace
    now = time.time()
    code = "C2837587"
    retail = {
        code: dict(lcsc_retail.stock(code), ts=now - 30, schema_version=1)
        for code in ("C2837587", "C34846", "C76626", "C2167597")
    }
    cache = root / "retail.json"
    monkeypatch.setenv("KICRAFT_LLM_MODE", "live")
    monkeypatch.setenv(lcsc_retail.ENV_PATH, str(cache))
    monkeypatch.delenv(AS_OF_ENV, raising=False)

    def unavailable(code):
        raise lcsc_retail.RetailUnavailable(code)

    monkeypatch.setattr(lcsc_retail, "stock", unavailable)
    atomic_write_text(cache, json.dumps(retail))
    initial_observation = dict(retail[code])

    def update_supplier(stage, payload, staged, *args, **kwargs):
        ok, result = in_process_commits(stage, payload, staged, *args, **kwargs)
        if stage == "wiring" and ok:
            if change == "assembly":
                with sqlite3.connect(os.environ["KICRAFT_JLCPARTS_DB"]) as db:
                    db.execute("UPDATE jlc_components SET stock = 995 WHERE lcsc = 2837587")
            else:
                update = {
                    "renewal": {"ts": now - 10},
                    "older": {"ts": now - 40},
                    "stock": {"ts": now - 10, "stock": 995},
                    "minimum": {"ts": now - 10, "min_buy": 4},
                    "identity": {"ts": now - 10, "manufacturer": "Different manufacturer"},
                    "expired": {"ts": now - 901},
                }[change]
                retail[code].update(update)
                atomic_write_text(cache, json.dumps(retail))
        return ok, result

    monkeypatch.setattr(electrical, "commit_stage", update_supplier)
    parked = electrical.compile_plan(root, pilot.goal, json.loads(path.read_bytes()))
    original = path.read_bytes()
    result = electrical.compile_plan(
        root, pilot.goal, json.loads(original),
        answers=[{"text": parked["questions"][0]["text"], "answer": electrical.CONFIRM}],
    )
    if change != "renewal":
        assert path.read_bytes() == original
        if change in {"identity", "expired"}:
            assert result["failure_kind"] == "electrical_inconclusive"
        else:
            assert result["failure_kind"] == "electrical_conflict"
            assert "sourcing" in result["message"]
        return

    assert result["status"] == "ok", result.get("message")
    approved = path.read_bytes()
    state = ConversationState.model_validate_json(approved)
    assert state.electrical_plan == result["receipt"]
    proof = result["receipt"]["sourcing"]
    expected = datetime.fromtimestamp(retail[code]["ts"], timezone.utc).isoformat()
    assert proof["observations"][code][1]["checked_at"] == expected
    assert next(row for row in proof["parts"] if row.get("exact_lcsc") == code)["retail_checked_at"] == expected

    config = {"electrical_plan_sha256": electrical.digest(state.electrical_plan)}
    retail[code]["ts"] = now - 5
    atomic_write_text(cache, json.dumps(retail))
    electrical.verify_promotion(path, state, config, do_fab=False)

    retail[code] = initial_observation
    atomic_write_text(cache, json.dumps(retail))
    with pytest.raises(electrical.ElectricalAuthorityError, match="electrical plan is stale"):
        electrical.verify_promotion(path, state, config, do_fab=False)
    refused = electrical.compile_plan(root, pilot.goal, json.loads(approved))
    assert refused["failure_kind"] == "electrical_conflict" and refused["last_stage"] == "bom"
    assert path.read_bytes() == approved


def test_final_wiring_projection_cannot_move_a_net_to_another_sheet(
    reviewed_workspace, in_process_commits, pilot, monkeypatch,
):
    from kicraft.server import electrical_session as electrical

    root, path = reviewed_workspace

    def change_sheet(stage, slot, staged, *args, **kwargs):
        ok, result = in_process_commits(stage, slot, staged, *args, **kwargs)
        if stage == "wiring" and ok:
            state = json.loads(staged.read_bytes())
            connection = state["bom"]["connections"][0]
            connection["sheet"] = next(
                p["sheet"] for p in state["bom"]["parts"] if p["sheet"] != connection["sheet"]
            )
            staged.write_text(json.dumps(state))
        return ok, result

    monkeypatch.setattr(electrical, "commit_stage", change_sheet)
    parked = electrical.compile_plan(root, pilot.goal, json.loads(path.read_bytes()))
    original = path.read_bytes()
    result = electrical.compile_plan(
        root, pilot.goal, json.loads(original),
        answers=[{"text": parked["questions"][0]["text"], "answer": electrical.CONFIRM}],
    )
    assert (result["failure_kind"], result["last_stage"]) == ("electrical_projection", "wiring")
    assert path.read_bytes() == original


def test_extra_channel_is_not_silently_discarded(pilot):
    next(row for row in pilot.obligations if row.kind == "quantity").minimum = 3
    with pytest.raises(ValueError, match="count"):
        prepare_filter(pilot)


def test_disabled_defaults_keep_reviewed_decisions_interactive(pilot, tmp_path, monkeypatch):
    import json
    from kicraft.design.models import ConversationState
    from kicraft.server import session
    from kicraft.server.electrical_session import QUESTION

    path = tmp_path / ".kicraft" / "state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot, electrical_plan={}).model_dump_json())

    def run(answers=None):
        return session.run_session(
            tmp_path, pilot.goal, ["architecture"], answers=answers, auto_default_questions=False
        )

    monkeypatch.setattr(session, "drive_stage", lambda *a, **kw: pytest.fail("provider fallback"))
    assert run()["status"] == "awaiting_input"
    saved = path.read_bytes()
    assert json.loads(saved)["open_questions"][0]["answer"] is None
    assert run()["status"] == "awaiting_input"
    reject = [{"text": QUESTION, "answer": "matched 50 ohm"}]
    first = run(reject)
    assert not first["retryable"] and first["failure_kind"] == "electrical_conflict"
    assert first["signature"] == run(reject)["signature"]
    assert path.read_bytes() == saved


def test_saved_intent_offers_before_client_under_unattended_policy(pilot, tmp_path, monkeypatch):
    from kicraft.design.models import ConversationState
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.server import client, session
    from kicraft.server.stage_runtime import NONINTERACTIVE_DEFAULTS_INSTRUCTION

    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot).model_dump_json())
    monkeypatch.setattr(client, "make_client", lambda: pytest.fail("unexpected client"))
    result = session.run_session(tmp_path, pilot.goal, DESIGN_STAGES[1:],
                                 instruction=NONINTERACTIVE_DEFAULTS_INSTRUCTION)
    assert result["reviewed"] and result["status"] == "awaiting_input"
    assert result["questions"][0]["answer"] is None
    conflict = session.run_session(tmp_path, pilot.goal, DESIGN_STAGES, instruction="Change load")
    assert conflict["failure_kind"] == "electrical_conflict"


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
    assert result["failure_kind"] == "electrical_unsupported" and result["questions"] is None
    assert result["last_stage"] == "intent" and question.text in result["message"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("plan", [None, {"profile": "Previously reviewed"}])
def test_non_interpretation_questions_on_reviewed_claims_need_support(pilot, tmp_path, plan):
    from kicraft.design.models import ConversationState, Question
    from kicraft.server.electrical_session import compile_plan

    question = Question(
        text="A material question for engineering support.", stage="architecture", blocking=True,
    )
    path = tmp_path / ".kicraft/state.json"
    path.parent.mkdir()
    path.write_text(ConversationState(intent=pilot, electrical_plan=plan,
                                      open_questions=[question]).model_dump_json())
    original = path.read_bytes()
    state = json.loads(original)
    result = (
        compile_plan(tmp_path, pilot.goal, state)
    )
    assert result["reviewed"] and result["failure_kind"] == "electrical_projection"
    assert result["last_stage"] == "architecture" and not result["retryable"]
    assert question.text in result["message"]
    assert path.read_bytes() == original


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
    from kicraft.server.electrical_session import resume_scope, digest, PROFILE, graph_digest, _layout_digest
    from kicraft.server.reviewed_filter import _construct
    from kicraft.design.models import Architecture

    draft = prepare_filter(pilot)
    arch, bom = _construct(pilot, tmp_path, draft)
    expected = dict(
        requirements=digest(pilot.model_dump()),
        spec=digest(draft.spec.model_dump()),
        architecture=digest(Architecture.model_validate(arch).model_dump()),
        profile=PROFILE,
        graph=graph_digest(bom.model_dump()),
        layout=_layout_digest(bom),
        inventory="next",
    )
    state = dict(
        electrical_plan={**expected, "inventory": "old"},
        intent=pilot.model_dump(),
        functional_spec=draft.spec.model_dump(),
        architecture=arch,
        bom=bom.model_dump(),
    )
    assert resume_scope(state, expected) == "bom"
    wrong_sheet = deepcopy(state)
    connection = wrong_sheet["bom"]["connections"][0]
    connection["sheet"] = next(
        p["sheet"] for p in wrong_sheet["bom"]["parts"] if p["sheet"] != connection["sheet"]
    )
    wrong_sheet["electrical_plan"] = expected
    assert resume_scope(wrong_sheet, expected) == "bom"
    wrong_name = deepcopy(state)
    wrong_name["bom"]["connections"][0]["net_name"] = "OTHER_NET"
    assert resume_scope(wrong_name, expected) == "architecture"
    state["architecture"]["requirements"][0]["ports"]["input"] = "ANOTHER_SOURCE"
    assert resume_scope(state, expected) == "architecture"
