"""Explicit, provider-free session for reviewed intent. Never infer opt-in from prose."""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kicraft.design.models import Architecture, BOM, FunctionalSpec, IntentSlot, Question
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
    from . import reviewed_filter
    from kicraft.design import architecture_intent, reviewed_composition

    implementations = [
        lowering, part_identity, sourcing_policy, cli_app, lcsc_retail,
        validation, reviewed_filter, architecture_intent, reviewed_composition,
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
    old = state["electrical_plan"]
    if not old or old.get("requirements") != expected["requirements"]:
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
        digest(Architecture.model_validate(state["architecture"]).model_dump())
        != expected["architecture"]
    ):
        return "architecture"
    if migration == "bom" or not state.get("bom") or old != expected:
        return "bom"
    saved = BOM.model_validate(state["bom"])
    if graph_digest(saved.model_dump()) != expected["graph"]:
        return "architecture"
    if _layout_digest(saved) != expected["layout"]:
        return "bom"
    return None if stage_done("wiring", state) else "wiring"


def verify_saved(root, state):
    """Never use a persisted graph, even one with matching hashes, as a solver input."""
    if state.intent is None or not state.electrical_plan:
        raise ValueError("Review the unresolved electrical operating point before building.")
    draft = prepare_reviewed(state.intent)
    result = assess_reviewed(state.intent, root)
    if result.errors:
        raise ValueError(result.errors[0])
    brief_path = root / "brief.txt"
    brief = brief_path.read_text(encoding="utf-8") if brief_path.is_file() else state.intent.goal
    expected = _receipt(root, state.intent, draft.spec, result, brief)
    if resume_scope(state.model_dump(), expected) is not None:
        raise ValueError(
            "The electrical plan is stale. Resume the reviewed session before building."
        )


def verify_promotion(state_path, state, config, *, do_fab):
    """Recheck authority at the shared build, replay and manual promotion gate."""
    plan = getattr(state, "electrical_plan", None)
    if not plan or config.get("electrical_plan_sha256") != digest(plan):
        raise ValueError("Missing or changed approved electrical plan; resynthesize.")
    saved = json.loads(state_path.read_bytes())
    if saved.get("electrical_plan") != plan or resume_scope(saved, plan) is not None:
        raise ValueError("The saved electrical design changed while routing.")
    verify_saved(state_path.parent.parent, state)
    if do_fab:
        if any(q.blocking or q.material for q in state.open_questions if not q.answer):
            raise ValueError("Resolve outstanding electrical questions before fabrication.")
        capability = active_capability(state.intent)
        if hold := getattr(capability, "FABRICATION_HOLD", None):
            raise ValueError(hold)


def _stop(kind, message, progress, *, stage="architecture"):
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
        retry_action=None,
        failure_kind=failure,
        message=message,
        signature=digest([stage, failure, message]),
    )


def offer_reviewed(root, brief, state, progress):
    """Only offer a complete reviewed composition, never infer user consent."""
    if (not state.get("intent") or state.get("functional_spec") or state.get("architecture")
            or state.get("bom") or not brief):
        return None
    try:
        source = IntentSlot.model_validate(state["intent"])
        prepare_reviewed(source)
    except ValueError:
        # No qualified match: leave the ordinary design workflow unchanged.
        return None
    return compile_reviewed(root, brief, state, progress=progress)


def compile_reviewed(root, brief, state, answers=None, instruction=None, progress=None):
    """Serialize reviewed writers, stage under the same asset root, publish state once."""
    path = root / ".kicraft" / "state.json"
    with (path.parent / "electrical.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = path.read_bytes()
        if json.loads(original) != state:
            return _stop("conflict", "Project changed. Reopen before continuing.", progress)
        try:
            source = IntentSlot.model_validate(state.get("intent"))
            draft = prepare_reviewed(source)
            question_text, profile = operating_point(source)
            prompt = (
                f"{question_text}\n\nInterpreted goal: {source.goal}\n"
                f"Requirements: {'; '.join(source.constraints + source.named_parts)}\n\n"
                f"Proposed operating conditions: {profile}"
            )
        except ValueError as exc:
            return _stop(
                "unsupported",
                f"{exc}. Review the conflicting requirement or exact order.",
                progress,
            )
        previous = state.get("electrical_plan") or {}
        brief_hash = digest(brief)
        if instruction or previous.get("brief", brief_hash) != brief_hash:
            return _stop("conflict", "Review the changed requirements before compiling.", progress)
        decision = (
            previous.get("profile")
            if previous.get("requirements") == digest(source.model_dump())
            else None
        )
        pending = [
            q
            for q in state.get("open_questions", [])
            if q.get("text") != prompt
            and not q.get("answer")
            and (q.get("material", True) or q.get("blocking"))
        ]
        if pending:
            return dict(
                status="awaiting_input",
                results=[],
                questions=pending[:1],
                last_stage=pending[0]["stage"],
                guard=None,
                retryable=False,
            )
        if answers:
            if (answers != [{"text": prompt, "answer": CONFIRM}]
                    or previous.get("pending_requirements") != digest(source.model_dump())
                    or not any(q.get("text") == prompt and q.get("blocking")
                               for q in state.get("open_questions", []))):
                return _stop(
                    "conflict",
                    "The requested operating point needs a separately reviewed network.",
                    progress,
                )
            decision = profile
        if decision != profile:
            question = Question(
                text=prompt,
                stage="architecture",
                blocking=True,
                options=[CONFIRM, "Other operating point"],
            ).model_dump()
            if not state.get("architecture") and state.get("open_questions") != [question]:
                atomic_write_text(
                    path,
                    json.dumps(
                        {
                            **state,
                            "electrical_plan": {
                                "brief": brief_hash,
                                "pending_requirements": digest(source.model_dump()),
                            },
                            "open_questions": [
                                *(
                                    q
                                    for q in state.get("open_questions", [])
                                    if q.get("text") != prompt
                                ),
                                question,
                            ],
                        },
                        indent=2,
                    ),
                )
            return dict(
                status="awaiting_input",
                results=[],
                questions=[question],
                last_stage="architecture",
                guard=None,
                retryable=False,
            )
        try:
            result = assess_reviewed(source, root)
            if result.errors:
                kind = (
                    "unavailable"
                    if all("insufficient stock" in e for e in result.errors)
                    else "inconclusive"
                )
                action = (
                    "Review the required order."
                    if kind == "unavailable"
                    else "Refresh both supplier records."
                )
                return {
                    **_stop(kind, result.errors[0] + ". " + action, progress),
                    "eliminations": [*result.eliminated, *result.errors],
                }
            receipt = _receipt(root, source, draft.spec, result, brief)
            start = resume_scope(state, receipt)
            if start is None:
                return _success(path, receipt, [], result)
            candidate = {
                **state,
                "open_questions": [
                    q for q in state.get("open_questions", []) if q.get("text") != prompt
                ],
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
                        return _stop(
                            "projection",
                            f"{stage}: {output['errors'][0]}. Report this compiler error.",
                            progress,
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
                    if (
                        stage in ("bom", "wiring")
                        and graph_digest(BOM.model_validate(candidate["bom"]).model_dump())
                        != receipt["graph"]
                    ):
                        raise ValueError(f"{stage} projection changed the accepted graph")
                    if (
                        stage == "architecture"
                        and digest(
                            Architecture.model_validate(candidate["architecture"]).model_dump()
                        )
                        != receipt["architecture"]
                    ):
                        raise ValueError("Architecture projection changed the accepted contracts")
                unresolved = next(
                    (
                        q
                        for q in candidate.get("open_questions", [])
                        if not q.get("answer") and (q.get("material", True) or q.get("blocking"))
                    ),
                    None,
                )
                if unresolved:
                    return _stop(
                        "projection", unresolved["text"], progress, stage=unresolved["stage"]
                    )
                candidate["electrical_plan"] = receipt
                if (
                    IntentSlot.model_validate(candidate["intent"]) != source
                    or resume_scope(candidate, receipt) is not None
                ):
                    raise ValueError("incomplete or changed projection")
                refreshed = assess_reviewed(source, root)
                if (
                    path.read_bytes() != original
                    or refreshed.errors
                    or _receipt(root, source, draft.spec, refreshed, brief) != receipt
                ):
                    return _stop(
                        "conflict",
                        "Project or evidence changed. Reopen before continuing.",
                        progress,
                    )
                atomic_write_text(path, json.dumps(candidate, indent=2) + "\n")
            if progress:
                for stage in committed:
                    if stage != "intent" or not state.get("stage_status", {}).get("intent"):
                        progress(dict(kind="stage_done", stage=stage, ok=True, cost=0.0,
                                      execution_source="deterministic"))
            return _success(path, receipt, committed, result)
        except (ValueError, LookupError) as exc:
            failure = _stop("compiler", f"{exc}. Report this compiler error.", progress)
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
        last_stage="wiring",
        guard=None,
        questions=None,
        state_path=str(path),
        results=[dict(stage=s, commit_ok=True, execution_source="deterministic") for s in committed],
        receipt=receipt,
        eliminations=list(result.eliminated),
    )
