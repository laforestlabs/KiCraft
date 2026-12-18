"""Atomic electrical compilation with separate reviewed and autonomous authority."""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kicraft.design.models import (
    Architecture, BOM, ConversationState, FunctionalSpec, IntentSlot, Question,
)
from kicraft.design.stage_state import (
    DESIGN_STAGES,
    stage_done,
    legacy_recipe_resume_stage,
    invalidate_downstream,
)
from kicraft.fsutil import atomic_write_text
from .reviewed_filter import assess_reviewed, normalized_draft, projections
from .composition import fabrication_holds
from .resolution import resolve_topology, resolve_proposals
from kicraft.design.requirements import canonicalize_intent
from .question_policy import engineering_default, validate_profile
from .stage_meter import StageMeter
from .stage_state_io import commit_stage, stamp_stage_status

PROFILE = (
    "High-impedance load, low-impedance source; no 50 Ω termination. "
    "Nominal unloaded cutoff range 1.59–159.2 kHz for 10 kΩ down to 100 Ω and 10 nF. "
    "Component tolerances and source/load impedances shift these endpoints."
)
QUESTION = "Which source, load and cutoff requirement should the passive filter use?"
CONFIRM = "I confirm these requirements and operating conditions"
_OTHER_POINT = "Other operating point"
_PROFILE_CHOICE = "Use the reviewed operating profile"


class ElectricalAuthorityError(ValueError):
    """A typed refusal at the reviewed native authority boundary."""

    def __init__(self, kind, message, *, stage="architecture"):
        super().__init__(message)
        self.failure_kind = f"electrical_{kind}"
        self.stage = stage


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def graph_digest(bom):
    from collections import defaultdict

    pins = defaultdict(list)
    for net in bom["connections"]:
        for p in net["endpoints"]:
            pins[p["ref"]].append((p["pin"], net["net_name"]))
    for p in bom.get("no_connect_pins", []):
        pins[p["ref"]].append((p["pin"], None))
    owners = defaultdict(list)
    manifests = bom.get("recipe_ownership", [])
    for p in [*bom.get("lowerer_ownership", []), *(p for m in manifests for p in m["pins"])]:
        owners[p["ref"]].append((p["pin"], p["owner"], p["owner_id"], p.get("requirement_id")))
    parts = []
    for part in bom["parts"]:
        identity = [part.get(k) for k in ("sheet", "symbol", "footprint", "mpn", "lcsc", "value")]
        if part.get("accessories"):
            identity.append(
                sorted(
                    (item["mpn"], item["lcsc"], item["quantity"]) for item in part["accessories"]
                )
            )
        parts.append([identity, sorted(pins[part["ref"]]), sorted(owners[part["ref"]])])
    ordered = sorted(parts, key=json.dumps)
    if not bom.get("edge_interfaces"):
        return digest(ordered)
    by_ref = dict(zip((p["ref"] for p in bom["parts"]), parts, strict=True))
    edges = [
        (edge["side"], edge["pitch_mm"], edge["behavior"], [by_ref[ref] for ref in edge["refs"]])
        for edge in bom["edge_interfaces"]
    ]
    return digest([ordered, sorted(edges, key=json.dumps)])


def assets(root, bom, *, strict=True, sourced=()):
    from kicraft.parts_library.jlcparts import is_unsourceable_hardware
    from .reviewed_can import is_termination_link
    from .reviewed_filter import is_fabricated_edge_contact
    from kicraft.design.part_identity import order_mpn
    from kicraft.design import part_identity, reviewed_ornament
    from kicraft.design.synthesis.parts_lookup import (
        resolve_footprint_library_path,
        resolve_symbol_library_path,
    )

    catalog = json.loads(Path(part_identity.__file__).with_name("filter_assets.json").read_text())
    verified = {}
    orders = {row['ref']: row['exact_lcsc'] for row in sourced
              if row.get('verdict') == 'pass' and row.get('catalog_mpn') and row.get('exact_lcsc')}
    edge_refs = {ref for row in bom.edge_interfaces for ref in row.refs}
    for p in bom.parts:
        for accessory in p.accessories:
            verified[accessory.lcsc] = (catalog[accessory.lcsc] if strict else digest(accessory.model_dump()))
        lib, _ = p.symbol.split(":")
        fp, name = p.footprint.split(":")
        sym = resolve_symbol_library_path(lib, project_root=root)
        pad = resolve_footprint_library_path(fp, project_root=root) / (name + ".kicad_mod")
        link = is_termination_link(p)
        record = part_identity.physical_inventory_record(
            mpn=order_mpn(p), symbol=p.symbol, footprint=p.footprint
        )
        hanger = reviewed_ornament.is_hanger(p)
        bare = (
            not p.assembly and not p.mpn and not p.lcsc and not p.accessories
            and record is not None and not record.lcsc and is_unsourceable_hardware(p.footprint)
        )
        fabricated = bare or link or hanger or is_fabricated_edge_contact(p, edge_refs)
        # A standard passive land establishes geometry only. Its exact order
        # must instead be proven by the sourcing receipt for this very ref.
        calculated = (not strict and record and record.bundle == 'kicad-standard' and not record.lcsc
                      and not order_mpn(p) and p.lowering_requirement_id and orders.get(p.ref) == p.lcsc)
        if not fabricated and (not p.lcsc or (strict and not record)
                               or (record and record.lcsc != p.lcsc and not calculated)):
            raise ElectricalAuthorityError(
                "unavailable",
                f"Unqualified physical identity: {p.ref} ({p.value}, {p.footprint}). "
                "Specify a sourceable exact order with a verified symbol and footprint.",
                stage="bom",
            )
        files = (
            {sym.name: sym, pad.name: pad}
            if link or hanger or (not strict and not record) or (record and record.bundle == "kicad-standard")
            else {
                (f"{lib}/{sym.name}" if lib == fp else sym.name): sym,
                f"{fp}/{fp}.pretty/{pad.name}": pad,
                f"{fp}/manifest.json": pad.parent.parent / "manifest.json",
            }
        )
        for key, path in files.items():
            with path.open("rb") as stream:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            if (strict or key in catalog) and catalog.get(key) != value:
                raise ValueError(f"Unqualified library asset: {key}")
            verified[key] = value
        if not fabricated:
            verified[p.lcsc] = catalog[p.lcsc] if strict else digest([p.mpn, p.symbol, p.footprint])
    return digest(verified)


def _layout_digest(bom):
    # The electrical digest deliberately ignores placement and reference
    # numbering. A changed edge order or physical binding still invalidates
    # approval, even when the pin-to-net partition did not change.
    physical = bom.model_dump(mode="json", exclude={"connections", "no_connect_pins"})
    physical["connections"] = sorted(
        (row.sheet, row.net_name, sorted((ep.ref, ep.pin) for ep in row.endpoints))
        for row in bom.connections
    )
    physical['no_connect_pins'] = sorted((p.ref, p.pin) for p in bom.no_connect_pins)
    # _surface_build_warnings mirrors output advisories into assumptions.
    # They are not placement requests; keep the actual operating assumptions.
    physical["assumptions"] = [
        text for text in physical["assumptions"]
        if not text.startswith(("fab warning: ", "electrical review ("))
    ]
    return digest(physical)


def _receipt(root, source, selection, result, brief, proposals, decisions):
    from . import composition, resolution
    from kicraft.design import requirements, stage_semantics
    spec = selection.draft.spec
    from kicraft.design import cli_app, component_qualification, lowering, sourcing_policy, part_identity
    from kicraft.design.capability_index import component_qualification_digest
    from kicraft.design.reviewed_beacon import board_geometry
    from kicraft.design.synthesis.ornament_geometry import approved_geometry
    from kicraft.parts_library import inventory, lcsc_retail

    bom = BOM.model_validate_json(result.graph)
    architecture = Architecture.model_validate_json(result.architecture)
    geometry = (approved_geometry(architecture, bom, source.form_factor)
                or board_geometry(architecture, bom, source.form_factor))
    versions = sorted(
        {p.resolution_id for p in bom.parts if p.resolution_id}
        | {manifest.recipe for manifest in bom.recipe_ownership}
    )
    from kicraft.design.synthesis import validation
    from . import reviewed_filter, stage_contracts, stage_work_units
    from kicraft.design import (
        architecture_intent, power_budget, power_envelope, power_range, power_search, reviewed_composition,
    )
    from kicraft.design.recipes import resolver

    implementations = [
        lowering, part_identity, component_qualification, sourcing_policy, cli_app, inventory, lcsc_retail,
        validation, reviewed_filter, architecture_intent, reviewed_composition,
        stage_contracts, stage_work_units, resolver, power_budget, power_envelope, power_range, power_search,
    ]
    implementations.extend((composition, resolution, requirements, stage_semantics, *selection.contracts))
    if selection.synthesized or proposals.get('topology'):
        from kicraft.design import capability_index, engineering_ir, interface_graph, topology_solver

        implementations.extend((capability_index, engineering_ir, interface_graph, topology_solver))
    if 'i2c' in architecture.comms_protocols:
        from kicraft.design import qwiic
        from kicraft.design.recipes import i2c, pin_allocator

        implementations.extend((i2c, qwiic, pin_allocator))
    switched = 'arrangement' in proposals.get('assignment', {})
    if switched:
        from kicraft.design.recipes import tca9548a

        implementations.append(tca9548a)
    if switched or _autonomous_decision(decisions):
        from . import question_policy

        implementations.append(question_policy)
    rules = [hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in implementations]
    from kicraft.design.recipes.registry import get_recipe

    rules.extend(
        digest(get_recipe(recipe).model_dump(mode="json"))
        for recipe in sorted({m.recipe for m in bom.recipe_ownership})
    )
    provenance = result.inventory
    observations = json.loads(result.stock)
    jlc_floor = provenance["assembly_floor"]
    retail_floor = provenance["retail_floor"]
    return dict(
        brief=digest(brief),
        schema_version=2,
        profile=selection.profile or 'Explicit source requirements only',
        proposals=proposals,
        holds=list(fabrication_holds(architecture)),
        decisions=decisions,
        requirements=digest(source.model_dump()),
        spec=digest(spec.model_dump()),
        architecture=digest(architecture.model_dump()),
        graph=graph_digest(bom.model_dump()),
        component_qualification=component_qualification_digest(
            (p.mpn, p.symbol, p.footprint) for p in bom.parts if p.mpn
        ),
        layout=_layout_digest(bom),
        versions=versions,
        assets=assets(root, bom, strict=not (selection.synthesized or proposals.get("topology")),
                      sourced=json.loads(result.receipts) if selection.synthesized else ()),
        policy=digest([rules, jlc_floor, retail_floor]),
        inventory=digest([
            {k: provenance.get(k) for k in ('mtime_ns', 'size')},
            sourcing_policy.material_stock(observations),
        ]),
        **({"fixed_board": digest(geometry)} if geometry else {}),
        sourcing=dict(
            schema_version=1,
            parts_digest=hashlib.sha256(
                json.dumps(
                    [p.model_dump() for p in bom.parts], sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest(),
            parts=json.loads(result.receipts),
            policy=dict(
                jlc_floor=jlc_floor,
                retail_automatic_floor=retail_floor,
            ),
            observations=observations,
        ),
    )


def _receipt_changes(previous, current):
    from kicraft.design.sourcing_policy import sourcing_renewed

    missing = object()
    return sorted(
        key for key in previous.keys() | current.keys()
        if previous.get(key, missing) != current.get(key, missing)
        and not (key == "sourcing" and sourcing_renewed(previous.get(key), current.get(key)))
    )


def resume_scope(state, expected):
    old = state.get("electrical_plan")
    if (
        not old
        or not state.get("intent")
        or old.get("requirements") != expected["requirements"]
        or digest(IntentSlot.model_validate(state["intent"]).model_dump()) != expected["requirements"]
    ):
        return "intent"
    if (
        not state.get("functional_spec")
        or digest(FunctionalSpec.model_validate(state["functional_spec"]).model_dump())
        != expected["spec"]
    ):
        return "functional_spec"
    migration = legacy_recipe_resume_stage(state)
    if (
        migration == "architecture"
        or not state.get("architecture")
        or old.get("profile") != expected["profile"]
    ):
        return "architecture"
    if (
        old.get("architecture") != expected["architecture"]
        or digest(Architecture.model_validate(state["architecture"]).model_dump())
        != expected["architecture"]
    ):
        return "architecture"
    if not state.get("bom"):
        return "bom"
    saved = BOM.model_validate(state["bom"])
    if old.get("graph") != expected["graph"] or graph_digest(saved.model_dump()) != expected["graph"]:
        return "architecture"
    if migration == "bom" or _receipt_changes(old, expected) or _layout_digest(saved) != expected["layout"]:
        return "bom"
    return None if stage_done("wiring", state) else "wiring"


def _bound_brief(root, source):
    try:
        # In particular, do not normalize CRLF to LF when checking the receipt.
        return (root / "brief.txt").read_bytes().decode("utf-8")
    except FileNotFoundError:
        # Direct offline projects can bind exactly to the interpreted goal.
        return source.goal
    except (OSError, UnicodeError) as exc:
        raise ElectricalAuthorityError("projection", "Could not read the bound brief.", stage="intent") from exc


def _check_authority(root, state, *, do_fab=False):
    plan = state.electrical_plan or {}
    if state.intent is None or not plan.get('profile') or not plan.get('graph') or 'pending_requirements' in plan:
        raise ElectricalAuthorityError("conflict", "Review the unresolved electrical operating point before building.")
    for question in state.open_questions:
        if not question.answer and (question.blocking or question.material):
            raise ElectricalAuthorityError(
                "conflict", "Resolve outstanding electrical questions before building.",
                stage=question.stage,
            )
    brief = _bound_brief(root, state.intent)
    if digest(brief) != plan.get("brief"):
        raise ElectricalAuthorityError("conflict", "The bound brief changed. Start a new design.", stage="intent")
    if do_fab:
        if holds := fabrication_holds(state.architecture):
            raise ElectricalAuthorityError("conflict", "; ".join(holds))
    return brief


def _assessment_failure(result):
    if all("insufficient stock" in e for e in result.errors):
        return "unavailable", f"{result.errors[0]}. Review the required order."
    return "inconclusive", f"{result.errors[0]}. Refresh both supplier records."


def _evidence_text(brief, state):
    return '\n'.join([brief, *(q['answer'] for key in ('intent_answers', 'open_questions')
                              for q in state.get(key, []) if q.get('stage') == 'intent' and q.get('answer'))])


def _pending_stock_question(source, brief, result, requirements, retained_questions):
    from kicraft.design.sourcing_policy import stock_questions

    inventory = result.inventory or {}
    for row in stock_questions(
        BOM.model_validate_json(result.graph).parts, named_parts=source.named_parts, brief=brief,
        observations=json.loads(result.stock), assembly_floor=inventory.get('assembly_floor'),
        retail_floor=inventory.get('retail_floor'), catalog_age_days=inventory.get('age_days'),
    ):
        key = 'stock:' + digest([requirements, row])
        if not any(q.get('decision_id') == key and q.get('answer') == row['options'][0]
                   for q in retained_questions):
            return Question(**row, decision_id=key).model_dump()
    return None


def verify_saved(root, state):
    """Verify current questions and brief, then rederive the graph from reviewed intent."""
    brief = _check_authority(root, state)
    try:
        from .composition import resolve_composition

        plan = state.electrical_plan
        source = state.intent
        snapshot = state.model_dump()
        evidence = _evidence_text(brief, snapshot)
        if plan.get('schema_version') == 2 and canonicalize_intent(source, evidence) != source:
            raise ElectricalAuthorityError('conflict', 'The interpretation evidence is stale.', stage='intent')
        proposals = plan_proposals(plan)
        autonomous = _autonomous_decision(plan.get('decisions'))
        selection = resolve_composition(source)
        if autonomous and (missing := _uncovered_decisions(source, selection, autonomous=True)):
            raise ElectricalAuthorityError('conflict', missing[0].text, stage='intent')
        selection = resolve_topology(source, brief, proposals, selection=selection, autonomous=autonomous)
        if autonomous:
            validate_profile(source, selection, brief)
        decisions = _profile_decisions(source, brief, selection, proposals, autonomous=autonomous)
        if plan.get('decisions') != decisions or (
            autonomous and (not decisions or _profile_note(selection) not in source.assumptions)
        ):
            raise ElectricalAuthorityError('conflict', 'The electrical operating decision is stale.')
        result = assess_reviewed(source, root, selection=selection, proposals=proposals.get('units'))
        if result.errors:
            raise ElectricalAuthorityError(*_assessment_failure(result))
        if question := _pending_stock_question(source, brief, result, plan['requirements'], snapshot['open_questions']):
            raise ElectricalAuthorityError('unavailable', question['text'], stage='bom')
        expected = _receipt(root, source, selection, result, brief, proposals, decisions)
        start = resume_scope(snapshot, expected)
    except ElectricalAuthorityError:
        raise
    except (ValueError, LookupError, OSError) as exc:
        raise ElectricalAuthorityError("compiler", str(exc)) from exc
    if start is not None:
        raise ElectricalAuthorityError(
            "conflict", "The electrical plan is stale. Resume the reviewed session before building.",
            stage=start,
        )


def verify_promotion(state_path, state, config, *, do_fab):
    """Recheck fresh durable authority at the shared build, replay and manual gate."""
    plan = getattr(state, "electrical_plan", None)
    if not plan or config.get("electrical_plan_sha256") != digest(plan):
        raise ElectricalAuthorityError("conflict", "Missing or changed approved electrical plan; resynthesize.")

    if state_path is None:
        raise ElectricalAuthorityError("projection", "Missing saved electrical design.")
    root = state_path.parent.parent

    def current():
        try:
            saved = ConversationState.model_validate_json(state_path.read_bytes())
        except (OSError, ValueError) as exc:
            raise ElectricalAuthorityError("projection", "Could not read the saved electrical design.") from exc
        if saved.electrical_plan != plan:
            raise ElectricalAuthorityError("conflict", "The saved electrical design changed while routing.")
        _check_authority(root, saved, do_fab=do_fab)
        try:
            start = resume_scope(saved.model_dump(), plan)
        except (KeyError, ValueError) as exc:
            raise ElectricalAuthorityError("projection", "Invalid saved electrical receipt.") from exc
        if start:
            raise ElectricalAuthorityError(
                "conflict", "The saved electrical design changed while routing.", stage=start
            )
        return saved

    verified = current()
    verify_saved(root, verified)
    # Supplier and compiler checks take time. Do not return authority if a
    # question, slot, or brief changed while they ran.
    latest = current()
    if latest.open_questions != verified.open_questions or latest.intent_answers != verified.intent_answers:
        raise ElectricalAuthorityError("conflict", "The electrical decision evidence changed while routing.")


def _stop(path, kind, message, progress, *, stage="architecture", retry_action=None):
    message = f"{message} Saved design unchanged."
    failure = "electrical_" + kind
    if progress:
        progress(
            dict(
                kind="stage_done",
                stage=stage,
                ok=False,
                error=message,
                failure_kind=failure,
                retryable=False,
            )
        )
    return dict(
        status="failed",
        last_stage=stage,
        results=[],
        guard=None,
        questions=None,
        retryable=False,
        retry_action=retry_action,
        failure_kind=failure,
        reviewed=True,
        state_path=str(path),
        message=message,
        signature=digest([stage, failure, message]),
    )


def _compiler_question(question):
    return (
        question.get("stage") == "architecture"
        and question.get("blocking") is True
        and question.get("options") == [CONFIRM, _OTHER_POINT]
    )


def reviewed_user_questions(state):
    """Return unresolved user requirements, excluding the compiler consent prompt."""
    pending = (state.get("electrical_plan") or {}).get("pending_requirements")
    return sorted(
        (
            q for q in state.get("open_questions", [])
            if not q.get("answer")
            and (q.get("material", True) or q.get("blocking"))
            and not (pending and _compiler_question(q))
        ),
        key=lambda q: q["stage"] != "intent",
    )


def _decision_prompt(source, question, profile):
    requirements = []
    for fact in source.obligations:
        match fact.kind:
            case "physical":
                text = f"Include {fact.component_class}."
            case "quantity":
                text = f"At least {fact.minimum} × {fact.subject}."
            case "negative":
                text = f"Exclude {fact.absent_class}."
            case "quantitative":
                limit = (
                    f"{fact.minimum}–{fact.maximum}" if fact.relation == "range"
                    else str(fact.value)
                )
                text = f"{fact.quantity}: {fact.relation} {limit} {fact.unit}."
            case _:
                fields = fact.model_dump(exclude_none=True, exclude={"kind", "original_obligation_id"})
                text = f"{fact.kind.replace('_', ' ').capitalize()}: " + "; ".join(
                    f"{name.replace('_', ' ')}: {value}" for name, value in fields.items()
                )
        requirements.append(text)
    if source.evidence:
        requirements.extend(q.text for q in source.evidence.unknowns)
    requirements.extend(source.constraints)
    requirements.extend(f"Named component: {part}" for part in source.named_parts)
    for assumption in source.assumptions:
        prefix = ('Unapproved interpretation suggestion, superseded by the conditions below'
                  if assumption.rstrip().casefold().endswith('(defaulted)') else 'Assumption')
        requirements.append(f'{prefix}: {assumption}')
    if source.form_factor:
        fields = source.form_factor.model_dump(exclude_none=True)
        requirements.append("Board form factor: " + "; ".join(
            f"{name.removesuffix('_mm').replace('_', ' ')}: {value}"
            + (" mm" if name.endswith("_mm") else "")
            for name, value in fields.items()
        ))
    facts = "\n".join(f"- {text}" for text in requirements)
    return (
        f"{question}\n\nInterpreted goal: {source.goal}\n\n"
        f"Interpreted requirements:\n{facts}\n\nProposed operating conditions: {profile}"
    )


def plan_proposals(plan):
    proposals = (plan or {}).get('proposals', {})
    if not isinstance(proposals, dict) or set(proposals) - {'topology', 'units', 'assignment'} or not all(
        isinstance(value, dict) for value in proposals.values()
    ):
        raise ValueError('invalid persisted proposal shape')
    return json.loads(json.dumps(proposals))


def _decision_id(source, brief, selection, proposals, *, autonomous=False):
    evidence = [brief, source.model_dump(), selection.question, selection.profile, proposals.get('topology')]
    if selection.synthesized:
        evidence.append(proposals.get('assignment'))
    if autonomous:
        evidence.append('autonomous-operating-profile-v1')
    return digest(evidence)


def _autonomous_decision(decisions):
    return isinstance(decisions, list) and any(
        isinstance(row, dict) and row.get('source') == 'autonomous' for row in decisions
    )


def _profile_note(selection):
    return f"{selection.question} → {_PROFILE_CHOICE} (defaulted)"


def _profile_decisions(source, brief, selection, proposals, *, autonomous=False):
    if not selection.profile:
        return []
    key = _decision_id(source, brief, selection, proposals, autonomous=autonomous)
    if not autonomous:
        return [dict(id=key, answer=CONFIRM)]
    scope = "the validated circuit proposal" if proposals.get('topology') else "the reviewed circuit"
    if selection.synthesized:
        scope = "the synthesized circuitry and any validated extensions"
    return [dict(
        id=key, answer=selection.profile, source='autonomous',
        rationale=f"The project opted into bounded design defaults. These are the operating conditions for {scope}.",
        implications="Verify these conditions for the intended setup before use. This is not authorization to manufacture.",
    )]


def _uncovered_decisions(source, selection, *, autonomous):
    offered = {key for module in selection.contracts for key in getattr(module, 'PROFILE_DECISIONS', ())}

    def covered(decision):
        if decision.reason != 'missing':
            return False
        if decision.subject in offered:
            return True
        if not autonomous or selection.complete or not (choice := engineering_default(decision.subject)):
            return False
        return any(note.startswith(f"{decision.text} → {choice}. Reason: ") and note.endswith(" (defaulted)")
                   for note in source.assumptions)

    return [*source.evidence.contradictions, *(q for q in source.evidence.unknowns if not covered(q))]


def _autonomous_partial_projection(state):
    projection = {}
    if spec := state.get('functional_spec'):
        projection['spec'] = digest(FunctionalSpec.model_validate(spec).model_dump())
    if architecture := state.get('architecture'):
        projection['architecture'] = digest(Architecture.model_validate(architecture).model_dump())
    if bom := state.get('bom'):
        projection['layout'] = _layout_digest(BOM.model_validate(bom))
    return projection


def _autonomous_projection_current(state, plan):
    try:
        if plan.get('graph'):
            return resume_scope(state, plan) is None
        return _autonomous_partial_projection(state) == {
            key: plan[key] for key in ('spec', 'architecture', 'layout') if key in plan
        }
    except (KeyError, ValueError):
        return False


def compile_plan(root, brief, state, answers=None, instruction=None, progress=None, *,
                 original_state=None, runtime=None, target='wiring', recovery=None, autonomous=False):
    """Serialize reviewed writers, stage under the same asset root, publish state once."""
    path = root / ".kicraft" / "state.json"

    recovery_evidence = []

    def with_recovery(outcome):
        if recovery_evidence:
            outcome['proposal_recovery'] = recovery_evidence[0]
        return outcome

    def stop(kind, message, **kwargs):
        return with_recovery(_stop(path, kind, message, progress, **kwargs))

    with (path.parent / "electrical.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = path.read_bytes()
        durable = json.loads(original)
        if durable != (state if original_state is None else original_state):
            return stop("conflict", "Project changed. Reopen before continuing.")

        fcntl.flock(lock, fcntl.LOCK_UN)

        def publish(candidate):
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.read_bytes() != original or _bound_brief(root, source) != brief:
                raise ElectricalAuthorityError('conflict', 'Project changed before publication.')
            if candidate != durable:
                atomic_write_text(path, json.dumps(candidate, indent=2) + "\n")

        def park(question, candidate):
            try:
                publish(candidate)
            except ElectricalAuthorityError as exc:
                return stop('conflict', str(exc), stage=question['stage'])
            return with_recovery(dict(
                status="awaiting_input", results=[], questions=[question],
                last_stage=question["stage"], guard=None, retryable=False,
                reviewed=True, state_path=str(path),
            ))

        try:
            source = IntentSlot.model_validate(state.get("intent"))
            previous = state.get("electrical_plan") or {}
            saved_decisions = previous.get("decisions")
            saved_autonomous = _autonomous_decision(saved_decisions)
            bound = _bound_brief(root, source)
            brief_hash = digest(bound)
            if instruction or bound != brief or previous.get("brief", brief_hash) != brief_hash:
                return stop(
                    "conflict", "Review the changed requirements in a new design.",
                    stage="intent", retry_action="new_from_brief",
                )
            if (earlier := reviewed_user_questions(state)) and earlier[0].get('stage') == 'bom' and (
                earlier[0].get('decision_id') or ''
            ).startswith('stock:'):
                question = earlier[0]
                if not answers:
                    if autonomous or saved_autonomous:
                        return stop('unavailable', f"{question['text']} Review the exact order.", stage='bom')
                    return park(question, state)
                if len(answers) != 1 or answers[0].get('text') != question['text'] or (
                    answers[0].get('decision_id', question['decision_id']) != question['decision_id']
                ):
                    return stop('conflict', 'Reopen the current stock question.', stage='bom')
                if answers[0].get('answer') != question['options'][0]:
                    return stop('conflict', 'Changing an exact order requires a revised brief.',
                                stage='bom', retry_action='new_from_brief')
                state = {**state, 'open_questions': [
                    {**q, 'answer': answers[0]['answer']} if q == question else q
                    for q in state['open_questions']]}
                answers = None
            if earlier := reviewed_user_questions(state):
                question = earlier[0]
                if question["stage"] != "intent":
                    return stop(
                        "projection",
                        f"An unresolved {question['stage']} question needs support: {question['text']}",
                        stage=question["stage"],
                    )
                if autonomous or saved_autonomous:
                    return stop('unsupported', question['text'], stage='intent', retry_action='new_from_brief')
                return park(question, state)
            raw = source
            evidence = _evidence_text(brief, state)
            source = canonicalize_intent(source, evidence)
            if autonomous or saved_autonomous:
                facts = source.evidence
                if blockers := [*facts.contradictions, *(q for q in facts.unknowns if q.reason != 'missing')]:
                    return stop('unsupported', blockers[0].text, stage='intent', retry_action='new_from_brief')
            state = {**state, 'intent': source.model_dump(mode='json', exclude_none=True)}
            requirements = digest(source.model_dump())
            pending = previous.get("pending_requirements")
            if not answers and saved_autonomous and pending is None and (
                previous.get('requirements') != requirements or not _autonomous_projection_current(state, previous)
            ):
                return stop('conflict', 'The autonomous electrical decision is stale. Reopen or start a new design.')
            if autonomous and not answers and 'pending_requirements' in previous and pending != requirements:
                return stop('conflict', 'The electrical decision changed. Review it in a new design.',
                            retry_action='new_from_brief')
            from .composition import resolve_composition
            selection = resolve_composition(source)
            saved_profile = bool(previous.get('profile') and (
                previous.get('graph') or saved_decisions
            ))
            apply_defaults = not answers and (
                saved_autonomous or autonomous and not saved_profile
            )
            missing = _uncovered_decisions(source, selection, autonomous=apply_defaults)
            if missing:
                if autonomous or saved_autonomous:
                    return stop('unsupported', missing[0].text, stage='intent', retry_action='new_from_brief')
                rows = [Question(stage="intent", decision_id=q.decision_id, text=q.text, blocking=True).model_dump()
                        for q in missing]
                return park(rows[0], {**state, 'open_questions': [*state.get('open_questions', []), *rows]})
            revision = state.get('pending_revision') or {}
            if revision.get('requirements') == requirements:
                proposals = plan_proposals(revision)
            elif previous.get('requirements') == requirements:
                proposals = plan_proposals(previous)
            else:
                proposals = {}
            saved_metrics = dict(revision.get('measurements', {})) if revision.get('requirements') == requirements else {}
            selection = resolve_topology(source, brief, proposals, runtime, selection=selection,
                                         autonomous=apply_defaults, project_root=root)
            if apply_defaults:
                validate_profile(source, selection, brief)
            draft = selection.draft
            profile = selection.profile
            decision_id = _decision_id(source, brief, selection, proposals)
            prompt = _decision_prompt(source, selection.question, profile) if profile else None
        except ElectricalAuthorityError as exc:
            return stop("projection", str(exc), stage=exc.stage)
        except ValueError as exc:
            if getattr(exc, 'failure_kind', None):
                return {**stop('proposal', str(exc)), 'failure_kind': exc.failure_kind}
            return stop("unsupported", f"{exc}. Review the conflicting requirement or exact order.")
        compiler_questions = [q for q in state.get("open_questions", []) if pending and _compiler_question(q)]
        retained_questions = [q for q in state.get("open_questions", []) if q not in compiler_questions]
        current_question = len(compiler_questions) == 1 and (
            compiler_questions[0].get("text") == prompt and not compiler_questions[0].get("answer")
            and compiler_questions[0].get("decision_id") == decision_id
        )
        decisions = _profile_decisions(source, brief, selection, proposals)
        requirements_match = previous.get('requirements') == requirements or (
            'schema_version' not in previous and previous.get('requirements') == digest(
                raw.model_dump(exclude={'evidence'})
            ) and raw.model_dump(exclude={'evidence'}) == source.model_dump(exclude={'evidence'})
        )
        confirmed = (
            "pending_requirements" not in previous
            and previous.get("brief") == brief_hash and requirements_match
            and previous.get("profile") == (profile or 'Explicit source requirements only')
            and saved_profile
            and (previous.get('schema_version') is None or saved_decisions == decisions)
        )
        if answers:
            if (
                not profile or pending != requirements
                or answers[0].get("decision_id", decision_id) != decision_id
                or previous.get("brief") != brief_hash
                or len(answers) != 1
                or answers[0].get("text") != prompt
                or not current_question
            ):
                return stop("conflict", "The electrical decision changed. Reopen before answering.")
            answer = answers[0].get("answer")
            if answer != CONFIRM:
                if not answer or not answer.strip():
                    return stop("conflict", "An explicit electrical decision is required.")
                return stop(
                    "conflict", "The requested operating point needs a separately reviewed network.",
                    retry_action="new_from_brief",
                )
            confirmed = True
        elif saved_autonomous and pending is None:
            decisions = _profile_decisions(source, brief, selection, proposals, autonomous=True)
            if (
                not profile or not requirements_match or previous.get('schema_version') != 2
                or previous.get('profile') != profile or saved_decisions != decisions
                or _profile_note(selection) not in source.assumptions
            ):
                return stop('conflict', 'The autonomous electrical decision is stale. Reopen or start a new design.')
            confirmed = True
        elif autonomous and not confirmed:
            if saved_profile or (
                'pending_requirements' in previous and (
                    pending != requirements or not current_question
                )
            ):
                return stop('conflict', 'The electrical decision changed. Review it in a new design.',
                            retry_action='new_from_brief')
            if profile:
                note = _profile_note(selection)
                if note not in source.assumptions:
                    source = source.model_copy(update={'assumptions': [*source.assumptions, note]})
                    state = {**state, 'intent': source.model_dump(mode='json', exclude_none=True)}
                    requirements = digest(source.model_dump())
                decisions = _profile_decisions(source, brief, selection, proposals, autonomous=True)
            confirmed = True

        def pending_revision():
            metrics = dict(saved_metrics)
            if runtime:
                metrics.update({stage: runtime.measurements(stage) for stage in runtime.stages})
            return dict(requirements=requirements, proposals=proposals, measurements=metrics)

        def partial_receipt():
            return dict(schema_version=2, brief=brief_hash, requirements=requirements, proposals=proposals,
                        profile=profile or 'Explicit source requirements only',
                        decisions=decisions)

        if profile and not confirmed:
            question = Question(
                text=prompt, stage="architecture", blocking=True, decision_id=decision_id, options=[CONFIRM, _OTHER_POINT],
            ).model_dump()
            return park(question, {
                **state,
                "electrical_plan": {**previous, "brief": brief_hash, "pending_requirements": requirements},
                'pending_revision': pending_revision(),
                "open_questions": [*retained_questions, question],
            })
        try:
            if recovery and not proposals.get('units'):
                return stop('compiler', 'No replaceable model-owned work unit owns this defect.',
                            stage=recovery.owner_stage or 'wiring')
            def assess():
                return assess_reviewed(source, root, selection=selection, proposals=proposals.get('units'))
            result = None
            if target == 'wiring':
                if proposals.get('topology'):
                    resolve_proposals(source, selection, root, proposals, runtime, recovery=recovery,
                                      evidence=recovery_evidence)
                result = assess()
                if stock_question := _pending_stock_question(source, brief, result, requirements, retained_questions):
                    if autonomous or saved_autonomous:
                        return stop('unavailable', f"{stock_question['text']} Review the exact order.", stage='bom')
                    return park(stock_question, {**state, 'electrical_plan': partial_receipt(),
                        'pending_revision': pending_revision(), 'open_questions': [*retained_questions, stock_question]})
            if result is not None and result.errors:
                return {
                    **stop(*_assessment_failure(result)),
                    "eliminations": [*result.eliminated, *result.errors],
                }
            if result is None:
                if previous.get('graph'):
                    return stop('conflict', 'Cannot truncate a published design.')
                prepared = normalized_draft(source, draft)
                projected = [('architecture', prepared['architecture'])]
                if target == 'bom':
                    bom = resolve_proposals(source, selection, root, proposals, runtime, through='bom')
                    invalidate_downstream({'bom': bom}, 'bom')
                    projected.append(('bom', bom))
                receipt = partial_receipt()
                start = 'intent'
            else:
                from kicraft.design.sourcing_policy import stock_regressed

                receipt = _receipt(root, source, selection, result, brief, proposals, decisions)
                old_sourcing = previous.get("sourcing")
                if isinstance(old_sourcing, dict) and stock_regressed(
                    old_sourcing.get("observations"), receipt["sourcing"]["observations"],
                ):
                    return stop("conflict", "Retail evidence predates the saved design. Refresh supplier records.",
                                stage="bom")
                start = resume_scope(state, receipt)
                projected = projections(result)
            if start is None:
                if path.read_bytes() != original or _bound_brief(root, source) != brief:
                    return stop("conflict", "Project or evidence changed. Reopen before continuing.")
                return with_recovery(_success(path, previous, [], result))
            candidate = {
                **state,
                "open_questions": retained_questions,
                "artifacts": None,
                "silk_plan": None,
                "electrical_plan": None,
                "pending_revision": None,
            }
            # invalidate_downstream mutates nested state. Never touch caller-owned structures.
            candidate = json.loads(json.dumps(candidate))
            index = DESIGN_STAGES.index(start)
            if index:
                invalidate_downstream(candidate, DESIGN_STAGES[index - 1])
            else:
                invalidate_downstream(candidate, "intent")
            with TemporaryDirectory(dir=root, prefix=".electrical-") as tmp:
                staged = Path(tmp) / "state.json"
                staged.write_text(json.dumps(candidate))
                committed = []
                slots = [
                    ("intent", source.model_dump(exclude_none=True)),
                    ("functional_spec", draft.spec.model_dump(exclude_none=True)),
                    *projected,
                ]
                for stage, payload in slots[index:DESIGN_STAGES.index(target) + 1]:
                    from kicraft.design.stage_semantics import diagnose_stage
                    findings = diagnose_stage(stage, brief=brief, upstream_state=candidate, candidate=payload)
                    severe = [f for f in findings if f.severity in {'repair_required', 'fab_gate'}]
                    if severe:
                        return {**stop('semantic', severe[0].message, stage=stage),
                                'diagnostics': [f.model_dump(exclude_none=True) for f in findings]}
                    ok, output = commit_stage(
                        stage,
                        payload,
                        staged,
                        brief,
                        project_stem=state.get("project_stem"),
                        workspace=root,
                    )
                    if not ok:
                        return stop(
                            "projection", f"{stage}: {output['errors'][0]}. Report this compiler error.",
                            stage=stage,
                        )
                    # Preserve the original interpretation's spend and provenance.
                    # Publish no intermediate status until the whole transaction passes.
                    if stage != "intent" or not state.get("stage_status", {}).get("intent"):
                        metrics = (runtime.measurements(stage) if runtime and stage in runtime.stages
                                   else saved_metrics.get(stage) or StageMeter().snapshot(execution_source='deterministic'))
                        if stage in {'architecture', 'bom', 'wiring'} and (stage in saved_metrics or runtime and stage in runtime.stages):
                            metrics['execution_source'] = 'mixed'
                        stamp_stage_status(staged, stage, True, schema_ok=True,
                            semantic_clean=not findings, fab_safe=False if receipt.get('holds') else (True if result else None),
                            diagnostics=[f.model_dump(exclude_none=True) for f in findings], **metrics)
                    candidate = json.loads(staged.read_bytes())
                    committed.append(stage)
                    if stage == "wiring":
                        saved_bom = BOM.model_validate(candidate["bom"])
                        if (
                            graph_digest(saved_bom.model_dump()) != receipt["graph"]
                            or _layout_digest(saved_bom) != receipt["layout"]
                        ):
                            return stop(
                                "projection", "Wiring changed the accepted graph or layout.",
                                stage="wiring",
                            )
                    if (
                        stage == "architecture" and result is not None
                        and digest(
                            Architecture.model_validate(candidate["architecture"]).model_dump()
                        )
                        != receipt["architecture"]
                    ):
                        return stop("projection", "Architecture changed the accepted contracts.")
                unresolved = next(
                    (
                        q
                        for q in candidate.get("open_questions", [])
                        if not q.get("answer") and (q.get("material", True) or q.get("blocking"))
                    ),
                    None,
                )
                if unresolved:
                    return stop("projection", unresolved["text"], stage=unresolved["stage"])
                # Stage ownership can discard old questions at recommit. Retain
                # the previous answers, excluding the consumed compiler prompt.
                candidate["open_questions"].extend(
                    q for q in retained_questions if q not in candidate["open_questions"]
                )
                if IntentSlot.model_validate(candidate["intent"]) != source:
                    return stop("projection", "The interpreted requirements changed.", stage="intent")
                if target != 'wiring':
                    if _autonomous_decision(decisions):
                        receipt.update(_autonomous_partial_projection(candidate))
                    candidate['pending_revision'] = pending_revision()
                    candidate['electrical_plan'] = receipt
                    publish(candidate)
                    return {**_success(path, None, committed, None), 'last_stage': target,
                            'results': [dict(stage=k, commit_ok=True, **candidate['stage_status'][k]) for k in committed]}
                candidate["electrical_plan"] = receipt
                if incomplete := resume_scope(candidate, receipt):
                    return stop("projection", "The projection is incomplete or changed.", stage=incomplete)
                refreshed = assess()
                if path.read_bytes() != original or _bound_brief(root, source) != brief:
                    return stop("conflict", "Project or brief changed. Reopen before continuing.")
                if refreshed.errors:
                    return stop(*_assessment_failure(refreshed), stage="bom")
                current = _receipt(root, source, selection, refreshed, brief, proposals, decisions)
                if changed := _receipt_changes(receipt, current):
                    return stop("conflict", f"Electrical evidence changed ({', '.join(changed)}). "
                                "Reopen before continuing.")
                # The fence accepts only material equality and nonregressing
                # supplier readings. Publish the complete, freshly checked proof.
                receipt = candidate["electrical_plan"] = current
                publish(candidate)
            if progress:
                for stage in committed:
                    if stage != "intent" or not state.get("stage_status", {}).get("intent"):
                        metrics = candidate['stage_status'][stage]
                        progress(dict(kind='stage_done', stage=stage, ok=True,
                                      cost=metrics.get('cost_usd', 0.0),
                                      execution_source=metrics.get('execution_source', 'deterministic')))
            outcome = _success(path, receipt, committed, result)
            outcome['results'] = [dict(stage=stage, commit_ok=True, **candidate['stage_status'][stage])
                                  for stage in committed]
            return with_recovery(outcome)
        except ElectricalAuthorityError as exc:
            if exc.failure_kind == "electrical_unavailable":
                return stop("unavailable", str(exc), stage=exc.stage, retry_action="new_from_brief")
            return stop("projection", str(exc), stage=exc.stage)
        except (ValueError, LookupError, OSError) as exc:
            if recovery_evidence and recovery_evidence[0]['outcome'] == 'stopped':
                receipt = recovery_evidence[0]
                stage = receipt.get('owner', {}).get('stage') or recovery.owner_stage or 'wiring'
                failure = stop('recovery', str(exc), stage=stage)
                if diagnostic := receipt['terminal'].get('diagnostic'):
                    failure['diagnostics'] = [diagnostic]
                if kind := getattr(exc, 'failure_kind', None):
                    failure['failure_kind'] = kind
                return failure
            if getattr(exc, 'failure_kind', None):
                stage = runtime.stages[-1] if runtime and runtime.stages else 'architecture'
                return {**stop('proposal', str(exc), stage=stage), 'failure_kind': exc.failure_kind}
            failure = stop("compiler", f"{exc}. Report this compiler error.")
            diagnostic = getattr(exc, "diagnostic", None) or {}
            if diagnostic.get("code") == "constructed_circuit_invalid":
                failure["eliminations"] = [
                    evidence
                    for finding in diagnostic["findings"]
                    for evidence in finding.get("evidence", ())
                ]
            return failure


def _success(path, receipt, committed, result):
    return dict(
        status="ok",
        reviewed=True,
        last_stage="wiring",
        guard=None,
        questions=None,
        state_path=str(path),
        results=[dict(stage=s, commit_ok=True, execution_source="deterministic") for s in committed],
        receipt=receipt,
        eliminations=list(result.eliminated) if result else [],
    )