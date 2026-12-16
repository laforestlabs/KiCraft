"""Run in a fresh, credential-free checkout with an empty HOME.

    python -B -m kicraft.eval.electrical_baseline report.json [--compare earlier.json]

IntentSlot is the reviewed input. Runtime's supported_functional_spec and
supported_architecture_intent are the only native early drafts. None normally
enters call_stage_provider (chat/tools, reasoning fallback, serialization and
semantic repair). Do not enter the driver, optional audit or reconciliation.
Stage normalization completes ArchitectureIntent, derives ports and resolves
recipes. CLI commit binds ownership and probes complete construction. A probe
can return None for model-owned work; therefore drive the real units separately
and require both CLI commits, including §9.26, accessories and pin coverage.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from .electrical_offline import isolate

ROOT = Path(__file__).parent / "corpora" / "electrical_v1"
STAGES = ("intent", "functional_spec", "architecture", "bom", "wiring")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkout_revision():
    """Identify the checkout containing this runner, never the caller's cwd."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        timeout=10,
    ).strip()


def inventory():
    from kicraft.eval.acceptance_contracts import contracts
    from kicraft.tuning.benchmark import BENCHMARK_PROMPTS, ORIGINAL_BENCHMARK_CORPUS_VERSION

    manifest = json.loads((ROOT / "manifest.json").read_text())
    version = ORIGINAL_BENCHMARK_CORPUS_VERSION
    cases = manifest["cases"]
    if manifest["version"] != version or len(cases) != 34:
        raise ValueError("original version or count changed")
    inputs = {}
    for name in ("first", "last"):
        data = json.loads((ROOT / f"{name}.json").read_text())
        if inputs.keys() & data.keys():
            raise ValueError("duplicate fixture")
        inputs.update(data)
    predicates = contracts(version)
    for row, entry, slug in zip(cases, BENCHMARK_PROMPTS, inputs, strict=True):
        contract = predicates[slug]
        brief = entry["brief"]
        if (
            entry["slug"] != slug
            or row["slug"] != slug
            or contract["index"] != row["index"]
            or row["brief_sha256"] != hashlib.sha256(brief.encode()).hexdigest()
            or row["predicates_sha256"] != digest(contract["obligations"])
            or row["support"] != contract["feasibility"]["status"]
            or row["sourcing"] != contract["sourceability"]["status"]
            or row["fixture_sha256"] != digest(inputs[slug])
        ):
            raise ValueError(f"frozen case drift: {slug}")
        yield row, brief, inputs[slug], contract, entry.get("outline_shape")


def commit(root, stage, candidate):
    from kicraft.design.cli_app import _cmd_stage_commit

    state = root / "design" / "state.json"
    state.parent.mkdir(exist_ok=True)
    slot = root / "slot.json"
    slot.write_text(json.dumps(candidate))
    with redirect_stdout(io.StringIO()) as stream:
        result = _cmd_stage_commit(
            argparse.Namespace(
                stage=stage,
                state=state,
                slot_file=slot,
                project_stem="offline",
                questions_file=None,
                history_message=None,
                invalidate_downstream=False,
                no_archive=True,
            )
        )
    response = json.loads(stream.getvalue())
    if result or not response["ok"]:
        raise ValueError("; ".join(response["errors"]))
    return json.loads(state.read_text())


def units(stage, state, root, row):
    from kicraft.server import stage_work_units as work

    extras = (
        {} if stage == "bom" else work._deterministic_wiring_extras(state["bom"], project_root=root)
    )
    plan = work.plan_stage_work_units(stage, state, extras)
    candidates = {}
    for unit in plan:
        row["owner"] = unit.unit_id
        if stage == "bom":
            draft = work.deterministic_bom_candidate(unit, state)
            if draft is not None:
                draft["_trusted_deterministic_candidate"] = True
        else:
            draft = work.deterministic_wiring_candidate(unit, state, extras)
        if draft is None:
            return None
        candidates[unit.unit_id] = work.validate_unit_candidate(unit, draft, state, extras)
    return work.aggregate_stage_work_units(
        stage,
        plan,
        candidates,
        state,
        unit_sources=dict.fromkeys(candidates, "lowerer"),
        project_root=root,
    )[0]


def evaluate(frozen, brief, fixture, contract, outline_shape):
    from kicraft.server.electrical_session import graph_digest
    from kicraft.design.models import IntentSlot
    from kicraft.design.supported_architecture import (
        supported_architecture_intent,
        supported_functional_spec,
    )
    from kicraft.server.stage_contracts import _normalize_stage_response

    start = time.monotonic()
    intent = IntentSlot(
        goal=brief,
        form_factor={"shape": outline_shape} if outline_shape else None,
        **{k: fixture[k] for k in ("named_parts", "constraints", "obligations")},
    )
    ids = [o.original_obligation_id for o in intent.obligations]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"invalid obligation IDs: {frozen['slug']}")
    row = dict(
        frozen,
        stages={},
        provider_attempts=0,
        graph_sha256=None,
        selected_versions=[],
        obligation_ids=ids,
        violated_ids=[],
        eliminations=[],
        questions=fixture["questions"],
        procurement="unknown_no_snapshot",
        independent_checks={o["id"]: "unverified" for o in contract["obligations"]},
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "brief.txt").write_text(brief)
        state = {}
        for stage in STAGES:
            row.update(boundary=stage, owner=stage)
            source = (
                "reviewed"
                if stage == "intent"
                else "native"
                if stage in STAGES[1:3]
                else "work_units"
            )
            row["stages"][stage] = dict(source=source, status="rejected")
            try:
                if stage == "intent":
                    draft = intent.model_dump(exclude_none=True)
                elif frozen["support"] == "specification_conflict":
                    row.update(
                        outcome="incompatible",
                        owner="operating_limits",
                        boundary="requirements",
                        reason=contract["feasibility"]["reason"],
                        violated_ids=[contract["obligations"][0]["id"]],
                    )
                    del row["stages"][stage]
                    break
                elif stage == "functional_spec":
                    draft = supported_functional_spec(state["intent"], brief=brief)
                elif stage == "architecture":
                    draft = supported_architecture_intent(
                        state["intent"], state["functional_spec"], brief=brief
                    )
                else:
                    draft = units(stage, state, root, row)
                if draft is None:
                    row["stages"][stage]["status"] = "model_owned"
                    row.update(
                        outcome="coverage_gap",
                        reason="No native draft; stopped before provider dispatch",
                    )
                    break
                if stage in STAGES[1:3]:
                    draft, _ = _normalize_stage_response(stage, draft, state)
                state = commit(root, stage, draft)
            except ValueError as exc:
                detail = str(exc).replace(str(root), "<project>")
                row.update(
                    outcome="missing_evidence"
                    if "catalog unavailable" in detail
                    else "validation_failed",
                    reason=detail,
                    eliminations=[detail],
                )
                break
            row["stages"][stage]["status"] = "committed"
            if stage == "architecture":
                row["selected_versions"] = [
                    s["recipe"] for s in state["architecture"].get("recipe_selections", [])
                ]
        else:
            row.update(
                boundary=None,
                owner=None,
                outcome="validated_wiring",
                graph_sha256=graph_digest(state["bom"]),
            )
    row["elapsed_s"] = time.monotonic() - start
    return row


def controls():
    from kicraft.design.models import IntentSlot
    from kicraft.design.supported_architecture import supported_functional_spec

    results = {}
    for label, voltage in [
        ("compatible", 24),
        ("outside_envelope", 30),
        ("ambiguous_source", None),
    ]:
        goal = (
            "Build an ESP32-C3 board with two relays, screw terminals, power LED and reset button"
        )
        facts = [
            dict(kind="quantity", subject="relay", minimum=2, original_obligation_id="channels")
        ]
        if voltage is not None:
            goal += f" and {voltage} V input"
            facts.append(
                dict(
                    kind="quantitative",
                    quantity="input voltage",
                    relation="equal",
                    value=voltage,
                    unit="V",
                    original_obligation_id="supply",
                )
            )
        else:
            goal += " with battery and host power"
        source = IntentSlot(goal=goal, obligations=facts, named_parts=["ESP32-C3"])
        accepted = supported_functional_spec(source.model_dump(), brief=goal) is not None
        if accepted != (label == "compatible"):
            raise ValueError(f"unexpected native disposition: {label}")
        results[label] = "constructed" if accepted else "declined_without_diagnostic"
    return results


def compare(before, after):
    for a, b in zip(before["cases"], after["cases"], strict=True):
        for key in sorted(a.keys() | b.keys()):
            if key != "elapsed_s" and a.get(key) != b.get(key):
                return f"{a['slug']}.{key}"
    return None if before["controls"] == after["controls"] else "controls"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    isolate()
    revision = checkout_revision()
    from kicraft.parts_library import jlcparts, lcsc_retail

    if jlcparts.available() or lcsc_retail.cache_path().exists() or Path(".env").exists():
        raise SystemExit("baseline requires clean checkout and empty offline catalog home")
    cases = [evaluate(*case) for case in inventory()]
    supported = [r for r in cases if r["support"] == "reviewed_feasible"]
    summary = dict(
        total=len(cases),
        supported=len(supported),
        validated=sum(bool(r["graph_sha256"]) for r in cases),
        validated_supported=sum(bool(r["graph_sha256"]) for r in supported),
        procurement_verified=0,
        provider_attempts=sum(r["provider_attempts"] for r in cases),
        by_owner=Counter(r["owner"] for r in cases if r["owner"]),
    )
    report = dict(
        source_revision=revision,
        corpus="electrical_v1",
        manifest_sha256=hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inventory=None,
        qualification=None,
        settings={"network": "seccomp-deny", "provider": "forbidden", "retries": 0},
        cases=cases,
        controls=controls(),
        summary=summary,
    )
    difference = compare(json.loads(args.compare.read_text()), report) if args.compare else None
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(summary, sort_keys=True))
    if difference:
        raise SystemExit(f"first difference: {difference}")


if __name__ == "__main__":
    main()
