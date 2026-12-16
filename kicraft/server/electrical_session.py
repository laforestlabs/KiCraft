"""Single staged transaction for compiled and proposed circuits. Never infer consent."""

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
from kicraft.design.requirements import canonicalize_intent, requirement_questions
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


def assets(root, bom, *, strict=True):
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
        if not fabricated and (not p.lcsc or (strict and not record) or (record and record.lcsc != p.lcsc)):
            raise ValueError(f"Unqualified physical identity: {p.ref}")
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


def _receipt(root, source, selection, result, brief, proposals):
    from . import composition, resolution
    from kicraft.design import requirements, stage_semantics
    spec = selection.draft.spec
    from kicraft.design import cli_app, lowering, sourcing_policy, part_identity
    from kicraft.design.reviewed_beacon import board_geometry
    from kicraft.design.synthesis.ornament_geometry import approved_geometry
    from kicraft.parts_library import lcsc_retail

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
    from kicraft.design import architecture_intent, reviewed_composition

    implementations = [
        lowering, part_identity, sourcing_policy, cli_app, lcsc_retail,
        validation, reviewed_filter, architecture_intent, reviewed_composition,
        stage_contracts, stage_work_units,
    ]
    implementations.extend((composition, resolution, requirements, stage_semantics, *selection.contracts))
    rules = [hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in implementations]
    from kicraft.design.recipes.registry import get_recipe

    rules.extend(
        digest(get_recipe(recipe).model_dump(mode="json"))
        for recipe in sorted({m.recipe for m in bom.recipe_ownership})
    )
    return dict(
        brief=digest(brief),
        schema_version=2,
        profile=selection.profile or 'Explicit source requirements only',
        proposals=proposals,
        holds=list(fabrication_holds(architecture)),
        decisions=([dict(id=_decision_id(source, brief, selection, proposals), answer=CONFIRM)]
                   if selection.profile else []),
        requirements=digest(source.model_dump()),
        spec=digest(spec.model_dump()),
        architecture=digest(architecture.model_dump()),
        graph=graph_digest(bom.model_dump()),
        layout=_layout_digest(bom),
        versions=versions,
        assets=assets(root, bom, strict=not proposals.get("topology")),
        policy=digest([rules, cli_app._bom_stock_floor(), lcsc_retail.retail_floor()]),
        inventory=digest([{k: (result.inventory or {}).get(k) for k in ('mtime_ns', 'size')}, result.stock]),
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
                jlc_floor=cli_app._bom_stock_floor(),
                retail_automatic_floor=lcsc_retail.retail_floor(),
            ),
            observations=json.loads(result.stock),
        ),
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
    if migration == "bom" or old != expected or _layout_digest(saved) != expected["layout"]:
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


def verify_saved(root, state):
    """Verify current questions and brief, then rederive the graph from reviewed intent."""
    brief = _check_authority(root, state)
    try:
        if state.electrical_plan.get('schema_version') == 2 and canonicalize_intent(
            state.intent, _evidence_text(brief, state.model_dump())
        ) != state.intent:
            raise ElectricalAuthorityError('conflict', 'The interpretation evidence is stale.', stage='intent')
        proposals = plan_proposals(state.electrical_plan)
        selection = resolve_topology(state.intent, brief, proposals)
        result = assess_reviewed(state.intent, root, selection=selection, proposals=proposals.get('units'))
        if result.errors:
            raise ElectricalAuthorityError(*_assessment_failure(result))
        expected = _receipt(root, state.intent, selection, result, brief, proposals)
        start = resume_scope(state.model_dump(), expected)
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

    verify_saved(root, current())
    # Supplier and compiler checks take time. Do not return authority if a
    # question, slot, or brief changed while they ran.
    current()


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
    if not isinstance(proposals, dict) or set(proposals) - {'topology', 'units'} or not all(
        isinstance(value, dict) for value in proposals.values()
    ):
        raise ValueError('invalid persisted proposal shape')
    return json.loads(json.dumps(proposals))


def _decision_id(source, brief, selection, proposals):
    return digest([brief, source.model_dump(), selection.question, selection.profile, proposals.get('topology')])


def compile_plan(root, brief, state, answers=None, instruction=None, progress=None, *,
                 original_state=None, runtime=None, target='wiring', recovery=None):
    """Serialize reviewed writers, stage under the same asset root, publish state once."""
    path = root / ".kicraft" / "state.json"

    def stop(kind, message, **kwargs):
        return _stop(path, kind, message, progress, **kwargs)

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
            return dict(
                status="awaiting_input", results=[], questions=[question],
                last_stage=question["stage"], guard=None, retryable=False,
                reviewed=True, state_path=str(path),
            )

        try:
            source = IntentSlot.model_validate(state.get("intent"))
            previous = state.get("electrical_plan") or {}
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
                return park(question, state)
            raw = source
            evidence = _evidence_text(brief, state)
            source = canonicalize_intent(source, evidence)
            state = {**state, 'intent': source.model_dump(mode='json', exclude_none=True)}
            from .composition import resolve_composition
            selection = resolve_composition(source)
            # A reviewed profile can propose (never infer) answers to missing
            # parameters. Contradictions and unsafe inferences remain blocking.
            offered = {key for module in selection.contracts for key in getattr(module, 'PROFILE_DECISIONS', ())}
            covered = {q.decision_id for q in source.evidence.unknowns
                       if q.reason == 'missing' and q.subject in offered}
            missing = [q for q in requirement_questions(source, evidence) if q.decision_id not in covered]
            if missing:
                rows = [q.model_dump() for q in missing]
                return park(rows[0], {**state, 'open_questions': [*state.get('open_questions', []), *rows]})
            requirements = digest(source.model_dump())
            revision = state.get('pending_revision') or {}
            if revision.get('requirements') == requirements:
                proposals = plan_proposals(revision)
            elif previous.get('requirements') == requirements:
                proposals = plan_proposals(previous)
            else:
                proposals = {}
            saved_metrics = dict(revision.get('measurements', {})) if revision.get('requirements') == requirements else {}
            selection = resolve_topology(source, brief, proposals, runtime, selection=selection)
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
        pending = previous.get("pending_requirements")
        retained_questions = [
            q for q in state.get("open_questions", []) if not (pending and _compiler_question(q))
        ]
        confirmed = not profile or (
            "pending_requirements" not in previous
            and previous.get("brief") == brief_hash
            and (previous.get('requirements') == requirements or (
                'schema_version' not in previous and previous.get('requirements') == digest(
                    raw.model_dump(exclude={'evidence'})
                ) and raw.model_dump(exclude={'evidence'}) == source.model_dump(exclude={'evidence'})
            ))
            and (previous.get('schema_version') is None or previous.get('decisions') == [
                dict(id=decision_id, answer=CONFIRM)])
            and previous.get("profile") == profile
            and bool(previous.get("graph") or previous.get("decisions"))
        )
        if answers:
            if (
                not profile or pending != requirements
                or answers[0].get("decision_id", decision_id) != decision_id
                or previous.get("brief") != brief_hash
                or len(answers) != 1
                or answers[0].get("text") != prompt
                or not any(
                    _compiler_question(q) and q.get("text") == prompt and not q.get("answer")
                    and q.get("decision_id") == decision_id
                    for q in state.get("open_questions", [])
                )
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
        def pending_revision():
            metrics = dict(saved_metrics)
            if runtime:
                metrics.update({stage: runtime.measurements(stage) for stage in runtime.stages})
            return dict(requirements=requirements, proposals=proposals, measurements=metrics)

        def partial_receipt():
            return dict(schema_version=2, brief=brief_hash, requirements=requirements, proposals=proposals,
                        profile=profile or 'Explicit source requirements only',
                        decisions=[dict(id=decision_id, answer=CONFIRM)] if profile else [])

        if not confirmed:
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
                return stop('compiler', 'No replaceable model-owned work unit owns this defect.')
            def assess():
                return assess_reviewed(source, root, selection=selection, proposals=proposals.get('units'))
            result = None
            if target == 'wiring':
                if proposals.get('topology'):
                    resolve_proposals(source, selection, root, proposals, runtime, recovery=recovery)
                result = assess()
                from kicraft.design.sourcing_policy import stock_questions
                inventory = result.inventory or {}
                questions = stock_questions(
                    BOM.model_validate_json(result.graph).parts, named_parts=source.named_parts, brief=brief,
                    observations=json.loads(result.stock), assembly_floor=inventory.get('assembly_floor'),
                    retail_floor=inventory.get('retail_floor'), catalog_age_days=inventory.get('age_days'),
                )
                for row in questions:
                    key = 'stock:' + digest([requirements, row])
                    if any(q.get('decision_id') == key and q.get('answer') == row['options'][0]
                           for q in retained_questions):
                        continue
                    stock_question = Question(**row, decision_id=key).model_dump()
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
                receipt = _receipt(root, source, selection, result, brief, proposals)
                start = resume_scope(state, receipt)
                projected = projections(result)
            if start is None:
                if path.read_bytes() != original or _bound_brief(root, source) != brief:
                    return stop("conflict", "Project or evidence changed. Reopen before continuing.")
                return _success(path, receipt, [], result)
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
                if target != 'wiring':
                    candidate['pending_revision'] = pending_revision()
                    candidate['electrical_plan'] = receipt
                    publish(candidate)
                    return {**_success(path, None, committed, None), 'last_stage': target,
                            'results': [dict(stage=k, commit_ok=True, **candidate['stage_status'][k]) for k in committed]}
                candidate["electrical_plan"] = receipt
                if IntentSlot.model_validate(candidate["intent"]) != source:
                    return stop("projection", "The interpreted requirements changed.", stage="intent")
                if incomplete := resume_scope(candidate, receipt):
                    return stop("projection", "The projection is incomplete or changed.", stage=incomplete)
                refreshed = assess()
                if (
                    path.read_bytes() != original
                    or _bound_brief(root, source) != brief
                    or refreshed.errors
                    or _receipt(root, source, selection, refreshed, brief, proposals) != receipt
                ):
                    return stop("conflict", "Project or evidence changed. Reopen before continuing.")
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
            return outcome
        except ElectricalAuthorityError as exc:
            return stop("projection", str(exc), stage=exc.stage)
        except (ValueError, LookupError, OSError) as exc:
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