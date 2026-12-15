"""Explicit, provider-free session for reviewed intent. Never infer opt-in from prose."""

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
from .reviewed_filter import (
    active_capability,
    assess_reviewed,
    claims_reviewed,
    prepare_reviewed,
    projections,
    is_breakout,
)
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


def operating_point(source):
    if capability := active_capability(source):
        return capability.QUESTION, capability.PROFILE
    if is_breakout(source):
        return (
            "Which Type-C contact mapping should the passive headers expose?",
            "All 16 signal and rail groups on 2.54 mm headers; floating shell, no CC termination or power negotiation",
        )
    return QUESTION, PROFILE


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


def assets(root, bom):
    from .reviewed_can import is_termination_link
    from .reviewed_filter import _order_mpn, is_fabricated_edge_contact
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
            verified[accessory.lcsc] = catalog[accessory.lcsc]
        if p.lcsc in verified:
            continue
        lib, _ = p.symbol.split(":")
        fp, name = p.footprint.split(":")
        sym = resolve_symbol_library_path(lib, project_root=root)
        pad = resolve_footprint_library_path(fp, project_root=root) / (name + ".kicad_mod")
        link = is_termination_link(p)
        record = part_identity.physical_inventory_record(
            mpn=_order_mpn(p), symbol=p.symbol, footprint=p.footprint
        )
        hanger = reviewed_ornament.is_hanger(p)
        fabricated = link or hanger or is_fabricated_edge_contact(p, edge_refs)
        if not fabricated and (not record or not p.lcsc or record.lcsc != p.lcsc):
            raise ValueError(f"Unqualified physical identity: {p.ref}")
        files = (
            {sym.name: sym, pad.name: pad}
            if link or hanger or (record and record.bundle == "kicad-standard")
            else {
                (f"{lib}/{sym.name}" if lib == fp else sym.name): sym,
                f"{fp}/{fp}.pretty/{pad.name}": pad,
                f"{fp}/manifest.json": pad.parent.parent / "manifest.json",
            }
        )
        for key, path in files.items():
            with path.open("rb") as stream:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            if catalog.get(key) != value:
                raise ValueError(f"Unqualified library asset: {key}")
            verified[key] = value
        if not fabricated:
            verified[p.lcsc] = catalog[p.lcsc]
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
    # _surface_build_warnings mirrors output advisories into assumptions.
    # They are not placement requests; keep the actual operating assumptions.
    physical["assumptions"] = [
        text for text in physical["assumptions"]
        if not text.startswith(("fab warning: ", "electrical review ("))
    ]
    return digest(physical)


def _receipt(root, source, spec, result, brief):
    from kicraft.design import cli_app, lowering, sourcing_policy, part_identity
    from kicraft.design.reviewed_beacon import board_geometry
    from kicraft.design.synthesis.ornament_geometry import approved_geometry
    from kicraft.parts_library import jlcparts, lcsc_retail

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
    if capability := active_capability(source):
        implementations.append(capability)
    rules = [hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in implementations]
    from kicraft.design.recipes.registry import get_recipe

    rules.extend(
        digest(get_recipe(recipe).model_dump(mode="json"))
        for recipe in sorted({m.recipe for m in bom.recipe_ownership})
    )
    return dict(
        brief=digest(brief),
        profile=operating_point(source)[1],
        requirements=digest(source.model_dump()),
        spec=digest(spec.model_dump()),
        architecture=digest(architecture.model_dump()),
        graph=graph_digest(bom.model_dump()),
        layout=_layout_digest(bom),
        versions=versions,
        assets=assets(root, bom),
        policy=digest([rules, cli_app._bom_stock_floor(), lcsc_retail.retail_floor()]),
        inventory=digest([jlcparts.db_path().stat().st_mtime_ns, result.stock]),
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
    if state.intent is None or not plan.get("profile") or "pending_requirements" in plan:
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
        capability = active_capability(state.intent)
        if hold := getattr(capability, "FABRICATION_HOLD", None):
            raise ElectricalAuthorityError("conflict", hold)
    return brief


def _assessment_failure(result):
    if all("insufficient stock" in e for e in result.errors):
        return "unavailable", f"{result.errors[0]}. Review the required order."
    return "inconclusive", f"{result.errors[0]}. Refresh both supplier records."


def verify_saved(root, state):
    """Verify current questions and brief, then rederive the graph from reviewed intent."""
    brief = _check_authority(root, state)
    try:
        draft = prepare_reviewed(state.intent)
        result = assess_reviewed(state.intent, root)
        if result.errors:
            raise ElectricalAuthorityError(*_assessment_failure(result))
        expected = _receipt(root, state.intent, draft.spec, result, brief)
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
    requirements.extend(source.constraints)
    requirements.extend(f"Named component: {part}" for part in source.named_parts)
    requirements.extend(f"Assumption: {assumption}" for assumption in source.assumptions)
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


def offer_reviewed(root, brief, state, progress):
    """Leave unclaimed or legacy designs alone; never fall back on a rejected claim."""
    if (not state.get("intent") or state.get("functional_spec") or state.get("architecture")
            or state.get("bom")):
        return None
    try:
        source = IntentSlot.model_validate(state["intent"])
    except ValueError:
        # Old authored data can predate the typed intent contract.
        return None
    if claims_reviewed(source):
        return compile_reviewed(root, brief, state, progress=progress)
    return None


def compile_reviewed(root, brief, state, answers=None, instruction=None, progress=None, *,
                     original_state=None):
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

        def publish(candidate):
            if candidate != durable:
                atomic_write_text(path, json.dumps(candidate, indent=2) + "\n")

        def park(question, candidate):
            publish(candidate)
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
            if earlier := reviewed_user_questions(state):
                question = earlier[0]
                if question["stage"] != "intent":
                    return stop(
                        "projection",
                        f"An unresolved {question['stage']} question needs support: {question['text']}",
                        stage=question["stage"],
                    )
                return park(question, state)
            draft = prepare_reviewed(source)
            question_text, profile = operating_point(source)
            prompt = _decision_prompt(source, question_text, profile)
        except ElectricalAuthorityError as exc:
            return stop("projection", str(exc), stage=exc.stage)
        except ValueError as exc:
            return stop("unsupported", f"{exc}. Review the conflicting requirement or exact order.")
        requirements = digest(source.model_dump())
        pending = previous.get("pending_requirements")
        retained_questions = [
            q for q in state.get("open_questions", []) if not (pending and _compiler_question(q))
        ]
        confirmed = (
            "pending_requirements" not in previous
            and previous.get("brief") == brief_hash
            and previous.get("requirements") == requirements
            and previous.get("profile") == profile
            and bool(previous.get("graph"))
        )
        if answers:
            if (
                pending != requirements
                or previous.get("brief") != brief_hash
                or len(answers) != 1
                or answers[0].get("text") != prompt
                or not any(
                    _compiler_question(q) and q.get("text") == prompt and not q.get("answer")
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
        if not confirmed:
            question = Question(
                text=prompt, stage="architecture", blocking=True, options=[CONFIRM, _OTHER_POINT],
            ).model_dump()
            return park(question, {
                **state,
                "electrical_plan": {**previous, "brief": brief_hash, "pending_requirements": requirements},
                "open_questions": [*retained_questions, question],
            })
        try:
            result = assess_reviewed(source, root)
            if result.errors:
                return {
                    **stop(*_assessment_failure(result)),
                    "eliminations": [*result.eliminated, *result.errors],
                }
            receipt = _receipt(root, source, draft.spec, result, brief)
            start = resume_scope(state, receipt)
            if start is None:
                if path.read_bytes() != original or _bound_brief(root, source) != brief:
                    return stop("conflict", "Project or evidence changed. Reopen before continuing.")
                publish(state)
                return _success(path, receipt, [], result)
            candidate = {
                **state,
                "open_questions": retained_questions,
                "artifacts": None,
                "silk_plan": None,
                "electrical_plan": None,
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
                    *projections(result),
                ]
                for stage, payload in slots[index:]:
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
                        stamp_stage_status(
                            staged, stage, True, schema_ok=True,
                            **StageMeter().snapshot(execution_source="deterministic"),
                        )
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
                        stage == "architecture"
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
                candidate["electrical_plan"] = receipt
                if IntentSlot.model_validate(candidate["intent"]) != source:
                    return stop("projection", "The interpreted requirements changed.", stage="intent")
                if incomplete := resume_scope(candidate, receipt):
                    return stop("projection", "The projection is incomplete or changed.", stage=incomplete)
                refreshed = assess_reviewed(source, root)
                if (
                    path.read_bytes() != original
                    or _bound_brief(root, source) != brief
                    or refreshed.errors
                    or _receipt(root, source, draft.spec, refreshed, brief) != receipt
                ):
                    return stop("conflict", "Project or evidence changed. Reopen before continuing.")
                publish(candidate)
            if progress:
                for stage in committed:
                    if stage != "intent" or not state.get("stage_status", {}).get("intent"):
                        progress(dict(kind="stage_done", stage=stage, ok=True, cost=0.0,
                                      execution_source="deterministic"))
            return _success(path, receipt, committed, result)
        except ElectricalAuthorityError as exc:
            return stop("projection", str(exc), stage=exc.stage)
        except (ValueError, LookupError, OSError) as exc:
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
        eliminations=list(result.eliminated),
    )
