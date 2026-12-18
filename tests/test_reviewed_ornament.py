import pytest

from kicraft.design.models import Architecture, IntentSlot
from kicraft.design.requirements import canonicalize_intent
from kicraft.design.reviewed_ornament import prepare, verify
from kicraft.design.synthesis.ornament_geometry import approved_geometry
from kicraft.design.synthesis.sheet_partition import isolate_owned_blocks
from kicraft.design.synthesis.validation import check_requirement_physical_realization
from kicraft.server.reviewed_filter import _construct


def _intent(shape, count):
    return IntentSlot(
        goal="Cell-powered decoration",
        named_parts=["ATtiny402", "CR2032"], form_factor={"shape": shape},
        obligations=[
            dict(kind="physical", original_obligation_id="controller", component_class="attiny402"),
            dict(kind="physical", original_obligation_id="emitters", component_class="warm-white-led"),
            dict(kind="quantity", original_obligation_id="count", subject="warm-white-led", minimum=count),
            dict(kind="fabrication", original_obligation_id="geometry", feature=f"{shape}-shaped-board-outline"),
            dict(kind="fabrication", original_obligation_id="hole", feature="hang-hole", minimum=1),
        ],
    )


@pytest.fixture(scope="module")
def star(tmp_path_factory):
    source = _intent("star", 5)
    raw, bom = _construct(source, tmp_path_factory.mktemp("star"), prepare(source))
    verify(bom)
    return source, Architecture.model_validate(raw), bom


def test_program_header_silk_requires_actual_updi(star):
    from kicraft.design.models import ConversationState, SilkPlan
    from kicraft.design.synthesis.interface_facts import reviewed_interface_facts
    from kicraft.design.synthesis.silk_plan import required_labels, required_silk_defects

    source, arch, original = star
    state = ConversationState(intent=source, architecture=arch, bom=original.model_copy(deep=True))
    header = next(p.ref for p in state.bom.parts if p.lowering_role == "program")
    fact, = [f for f in reviewed_interface_facts(state) if f["ref"] == header]
    assert [p["text"] for p in fact["pins"]] == ["VDD", "UPDI", "GND"]
    state.silk_plan = SilkPlan(labels=required_labels(state))
    assert not required_silk_defects(state)
    contact = next(ep for net in state.bom.connections for ep in net.endpoints
                   if ep.ref == header and ep.pin == "2")
    contact.pin = "1"
    assert not [f for f in reviewed_interface_facts(state) if f["ref"] == header]


@pytest.mark.parametrize("role,pin,target", [
    ("rectifier", "1", ("rectifier", "2")),       # rectifier flipped onto the cell side
    ("flying", "2", ("holder", "1")),           # no doubled node reaches emitter branches
    ("led_0", "1", ("switch", "2")),            # emitter leaks when the return switch opens
    ("controller", "1", ("holder", "1")),       # current ballast bypassed
    ("program", "2", ("program", "3")),         # UPDI pulled down instead of exposed
])
def test_open_or_miswired_pump_branch_is_rejected(star, role, pin, target):
    _, _, original = star
    bom = original.model_copy(deep=True)
    refs = {p.lowering_role: p.ref for p in bom.parts}
    contacts = {(ep.ref, ep.pin): (net, ep) for net in bom.connections for ep in net.endpoints}
    old_net, endpoint = contacts[refs[role], pin]
    target_net, _ = contacts[refs[target[0]], target[1]]
    old_net.endpoints.remove(endpoint)
    target_net.endpoints.append(endpoint)
    with pytest.raises(ValueError, match="contact mismatch"):
        verify(bom)


def test_projected_item_count_needs_matching_required_source(tmp_path):
    from kicraft.design.requirements import canonicalize_intent, source_operands

    brief = "Put five warm-white LEDs on the board."
    data = _intent("star", 5).model_dump()
    row, = [v["row"] for v in source_operands(brief).values() if v["row"]["kind"] == "quantitative"]
    data["obligations"][2] = dict(row, original_obligation_id="emitters_count")
    source = IntentSlot.model_validate(data)
    with pytest.raises(ValueError, match="emitters_count"):
        prepare(source)
    grounded = canonicalize_intent(source, brief)
    _, bom = _construct(grounded, tmp_path, prepare(grounded))
    verify(bom)
    with pytest.raises(ValueError, match="emitters_count"):
        prepare(canonicalize_intent(source, "Put six warm-white LEDs on the board."))


def test_controller_count_needs_its_physical_witness(tmp_path):
    data = _intent("star", 5).model_dump()
    data["obligations"][0]["component_class"] = "microcontroller"
    data["obligations"].append(dict(kind="quantity", original_obligation_id="controllers",
                                     subject="microcontroller", minimum=1))
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].minimum = 2
    with pytest.raises(ValueError, match="controllers"):
        prepare(source)


def test_layout_cannot_claim_more_emitters_or_substitute_exact_controller():
    with pytest.raises(ValueError, match="constraint"):
        prepare(_intent("star", 6))
    source = _intent("snowman", 3)
    source.named_parts = ["CR2032", "ATTINY402-SSN"]
    with pytest.raises(ValueError, match="controller order"):
        prepare(source)


@pytest.mark.parametrize("quantity", ["sections", "stacked sections", "stacked LED sections", "stacked ornament sections"])
def test_sections_are_not_an_extra_emitter_count(tmp_path, quantity):
    source = _intent("snowman", 3)
    source.obligations[3].feature = "snowman-outline"
    data = source.model_dump()
    data["obligations"].append(dict(kind="quantitative", quantity=quantity, value=3,
                                    original_obligation_id="sections", relation="equal", unit="sections"))
    source = IntentSlot.model_validate(data)
    _, bom = _construct(source, tmp_path, prepare(source))
    verify(bom)
    source.obligations[-1].value = 4
    with pytest.raises(ValueError, match="sections"):
        prepare(source)


@pytest.fixture
def without_controller_row():
    source = _intent("snowman", 3)
    source.obligations = [row for row in source.obligations if row.original_obligation_id != "controller"]
    source.obligations[0].component_class = "led"
    source.obligations[1].subject = "led"
    return source


def test_source_backed_controller_without_a_redundant_physical_row(without_controller_row, tmp_path):
    source = canonicalize_intent(
        without_controller_row, "A CR2032 decoration with warm-white LEDs driven by an ATtiny402.",
    )
    draft = prepare(source)
    _, bom = _construct(source, tmp_path, draft)
    verify(bom)
    assert [p.mpn for p in bom.parts if p.lowering_role == "controller"] == ["ATTINY402-SSNR"]
    assert {row.original_obligation_id for row in draft.architecture.obligations} == {
        row.original_obligation_id for row in source.obligations
    }


@pytest.mark.parametrize("shape,count,input_kind,output_kind,behavior", [
    ("star", 5, "digital control", "LED current", "ATtiny402 drives five warm-white LEDs"),
    ("star", 5, "electrical power", "visible light", "Emit warm-white light from five LEDs under ATtiny402 control"),
    ("star", 5, "microcontroller-control", "visible-light",
     "ATtiny402 drives five warm-white LEDs at the star points"),
    ("star", 5, "microcontroller output signals", "visible light",
     "ATtiny402 drives five warm-white LEDs"),
    ("snowman", 3, "battery power", "visible light",
     "ATtiny402 drives warm-white LEDs in three stacked sections"),
    ("snowman", 3, "battery electrical energy", "warm-white light", "ATtiny402-driven LED illumination"),
    ("snowman", 3, "battery power", "light", "ATtiny402-controlled warm-white LED illumination"),
    ("snowman", 3, "CR2032 DC power", "warm-white LED light",
     "ATtiny402-controlled illumination"),
    ("snowman", 3, "electrical energy from CR2032 coin cell", "warm-white light",
     "ATtiny402-controlled LEDs in the three sections"),
])
def test_ornament_conversion_has_the_reviewed_circuit(tmp_path, shape, count, input_kind,
                                                      output_kind, behavior):
    source = _intent(shape, count)
    obligations = source.model_dump()["obligations"][1:]
    obligations[0]["component_class"] = obligations[1]["subject"] = "led"
    source = canonicalize_intent(
        IntentSlot.model_validate({**source.model_dump(), "obligations": obligations}),
        f"A {shape} ornament with warm-white LEDs driven by an ATtiny402 and powered by a CR2032.",
    )
    _, baseline = _construct(source, tmp_path, prepare(source))
    obligations.append(dict(kind="conversion", original_obligation_id="light",
                            input_kind=input_kind, output_kind=output_kind, behavior=behavior))
    variant = IntentSlot.model_validate({**source.model_dump(), "obligations": obligations})
    raw, bom = _construct(variant, tmp_path, prepare(variant))
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert [(req.id, row) for req in architecture.requirements for row in req.obligations
            if row.kind == "conversion"] == [("emitters", variant.obligations[-1])]
    assert bom.parts == baseline.parts
    assert bom.connections == baseline.connections
    assert bom.no_connect_pins == baseline.no_connect_pins


@pytest.mark.parametrize("input_kind,output_kind,behavior", [
    ("USB power", "visible light", "ATtiny402 drives five warm-white LEDs"),
    ("battery power", "infrared light", "ATtiny402 drives five warm-white LEDs"),
    ("battery power", "visible light", "ATtiny402 drives six warm-white LEDs"),
    ("battery power", "visible light", "ATtiny402 drives five warm-white LEDs one at a time"),
    ("battery power", "visible light", "ATtiny402 drives warm-white LEDs in three stacked sections"),
])
def test_ornament_conversion_cannot_claim_another_operating_mode(input_kind, output_kind, behavior):
    source = _intent("star", 5)
    data = source.model_dump()
    data["obligations"].append(dict(kind="conversion", original_obligation_id="light",
                                    input_kind=input_kind, output_kind=output_kind, behavior=behavior))
    with pytest.raises(ValueError, match="light: unreviewed"):
        prepare(IntentSlot.model_validate(data))


def test_ornament_does_not_infer_a_controller_from_unbacked_names(without_controller_row):
    source = canonicalize_intent(without_controller_row, "A CR2032 decoration with warm-white LEDs.")
    with pytest.raises(ValueError, match="missing the reviewed ornament controller"):
        prepare(source)


def test_ornament_proves_exact_emitter_count_without_bom_claims_for_geometry(tmp_path):
    source = _intent("star", 5)
    facts = source.model_dump()["obligations"]
    facts[2] = dict(kind="quantitative", original_obligation_id="count", quantity="warm-white LEDs",
                    relation="equal", value=5, unit="LEDs")
    facts[3]["feature"] = "star-shaped-outline"
    facts[4]["unit"] = "hole"
    facts.extend([
        dict(kind="physical", original_obligation_id="holder", component_class="cr2032-holder"),
        dict(kind="quantity", original_obligation_id="holder-count", subject="cr2032-holder", minimum=1),
    ])
    variant = IntentSlot.model_validate({**source.model_dump(), "obligations": facts})
    draft = prepare(variant)
    raw, bom = _construct(variant, tmp_path, draft)
    architecture = Architecture.model_validate(raw)
    verify(bom)
    assert check_requirement_physical_realization(architecture, bom).ok
    assert any(row.kind == "quantitative" and row.original_obligation_id == "count"
               for row in architecture.requirements[0].obligations)
    assert {row.original_obligation_id for row in architecture.obligations if row.kind == "fabrication"} == {
        "geometry", "hole",
    }
    assert not any(row.kind == "fabrication" for req in architecture.requirements for row in req.obligations)
    assert sum((part.lowering_role or "").startswith("led_") for part in bom.parts) == 5


@pytest.mark.parametrize("fact", [
    dict(kind="physical", component_class="coin-cell-battery"),
    dict(kind="fabrication", feature="snowman-shaped-outline"),
    dict(kind="quantity", subject="coin-cell-holder", minimum=2),
])
def test_ornament_does_not_substitute_for_offboard_source_or_unmatched_geometry(fact):
    source = _intent("star", 5)
    facts = [*source.obligations, dict(original_obligation_id="requested", **fact)]
    variant = IntentSlot.model_validate({**source.model_dump(), "obligations": facts})
    with pytest.raises(ValueError, match="requested:"):
        prepare(variant)


def test_native_build_demands_the_user_approved_profile(star, tmp_path):
    from kicraft.design.cli_app import _load_state
    from kicraft.design.models import ConversationState

    source, arch, bom = star
    path = tmp_path / "state.json"
    path.write_text(ConversationState(intent=source, architecture=arch, bom=bom).model_dump_json())
    with pytest.raises(ValueError, match="Review the unresolved electrical operating point"):
        _load_state(path, require_current_recipe_bom=True)


@pytest.mark.parametrize("shape,count", [("star", 5), ("snowman", 3)])
def test_native_geometry_has_distinct_emitters_and_a_real_top_drill(star, tmp_path, shape, count):
    pcbnew = pytest.importorskip("pcbnew")
    from kicraft.autoplacer.brain.fixed_board import FixedBoard
    from kicraft.autoplacer.hardware.adapter import KiCadAdapter
    from kicraft.design.synthesis.parts_lookup import resolve_footprint_library_path
    from kicraft.eval.geometry_artifact_evidence import extract_geometry_facts

    if shape == "star":
        source, arch, bom = star
    else:
        source = _intent(shape, count)
        raw, bom = _construct(source, tmp_path, prepare(source))
        arch = Architecture.model_validate(raw)
    assert not isolate_owned_blocks(bom.model_copy(deep=True), arch.model_copy(deep=True))
    spec = approved_geometry(arch, bom, source.form_factor)
    from types import SimpleNamespace
    from kicraft.autoplacer.brain.leaf_geometry import repair_leaf_placement_legality

    cfg = {"fixed_board": spec, "placement_clearance_mm": 0.4}
    path = tmp_path / "unplaced.kicad_pcb"
    board = pcbnew.BOARD()
    for part in bom.parts:
        lib, name = part.footprint.split(":")
        directory = resolve_footprint_library_path(lib, project_root=tmp_path)
        fp = pcbnew.FootprintLoad(str(directory), name)
        fp.SetReference(part.ref)
        fp.SetValue(part.value)
        fp.SetFPID(pcbnew.LIB_ID(lib, name))
        board.Add(fp)
    pcbnew.SaveBoard(str(path), board)
    adapter = KiCadAdapter(str(path), config=cfg)
    state = adapter.load()
    fixed = FixedBoard.from_config(cfg)
    fixed.apply(state)
    repaired, legality = repair_leaf_placement_legality(
        SimpleNamespace(local_state=state), state.components, cfg
    )
    assert legality["resolved"], legality
    fixed.offset(repaired)
    path = tmp_path / "placed.kicad_pcb"
    adapter.stamp_subcircuit_board(state, str(path))
    evidence = extract_geometry_facts(
        tmp_path, {"bom": bom.model_dump()}, pcbnew.LoadBoard(str(path)), {"slug": f"{shape}-ornament"}
    )
    assert evidence["outline"]["shape"] == shape
    assert evidence["geometry_counts"]["hang_hole"] == 1
    assert evidence["geometry_diagnostics"]["mounting_holes"][0]["drill_mm"] == 3.2
    if shape == "star":
        assert evidence["gates"]["star_point_led_placement"] == "pass"
        assert len(evidence["geometry_diagnostics"]["star_leds"]["tip_leds"]) == count
    else:
        assert set(evidence["snowman_led_sections"]) == {"head", "body", "base"}
    ref = next(p.ref for p in bom.parts if p.lowering_role == "led_0")
    state.components[ref].pos.x += 1
    with pytest.raises(ValueError, match="placement changed"):
        fixed.translated_outline(state.components)
