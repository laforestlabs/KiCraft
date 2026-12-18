"""Paired offline comparison; --native keeps first-attempt build workspaces private."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .electrical_baseline import (
    ROOT, STAGES, checkout_revision, compare, controls, digest, evaluate, inventory,
)
from .electrical_offline import isolate
from .electrical_pilot import probe_project
from kicraft.parts_library.inventory import AS_OF_ENV, CATALOG_MAX_AGE_DAYS, InventoryContext, observation_time
from kicraft.parts_library.lcsc_retail import frozen_observations


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def coverage_evidence(source):
    """Record only what the approved identity inventory proves; not an impossibility claim."""
    from kicraft.design.part_identity import reviewed_parts_for_feature
    evidence = {}
    with InventoryContext().session() as stock:
        age = stock.catalog_age_days
        for fact in source.obligations:
            if fact.kind != "physical":
                continue
            readings = []
            for choice in reviewed_parts_for_feature(fact.component_class):
                code = choice.lcsc
                entry = dict(
                    order=code,
                    identity=choice.identity,
                    status="no reviewed order" if not code else "unknown",
                )
                readings.append(entry)
                if not code or age is None or not 0 <= age <= CATALOG_MAX_AGE_DAYS:
                    continue
                exact = stock.exact(code)
                if (not exact.assembly or exact.identity_conflict(code, choice.identity)
                        or not exact.proves_retail_order(code, choice.identity)):
                    continue
                assembly, retail = exact.assembly, exact.retail
                low = assembly["stock"] < stock.assembly_floor or retail["stock"] < max(
                    stock.assembly_floor, stock.retail_floor, retail["min_buy"]
                )
                entry.update(
                    assembly=assembly["stock"],
                    retail=retail["stock"],
                    checked_at=retail["checked_at"],
                    status="below floor" if low else "counts only",
                )
            evidence[fact.original_obligation_id] = dict(feature=fact.component_class, choices=readings)
    return evidence


def publication(root):
    """Bind the promoted board, schematic hierarchy and ZIP to the product manifest."""
    from zipfile import ZipFile

    from kicraft.design.models import BOM
    from kicraft.server.electrical_session import _layout_digest, graph_digest

    state = json.loads((root / ".kicraft/state.json").read_bytes())
    approval = state["electrical_plan"]
    if graph_digest(state["bom"]) != approval["graph"]:
        raise ValueError("native build changed the approved electrical graph")
    if "layout" in approval and _layout_digest(BOM.model_validate(state["bom"])) != approval["layout"]:
        raise ValueError("native build changed the approved layout")
    manifest = root / "eval/product_acceptance.json"
    items = json.loads(manifest.read_bytes())["artifacts"]
    entries = {root / p["path"]: p["sha256"] for p in items}
    if len(entries) != len(items):
        raise ValueError("duplicate manifest path")
    (board,) = (root / "generated").glob("*/*.kicad_pcb")
    (archive,) = board.parent.glob("*_fab_*.zip")
    verify = board.with_suffix(".verification.receipt.json")
    export = archive.with_suffix(".receipt.json")
    sheets = sorted(board.parent.glob("*.kicad_sch"))
    if board.with_suffix(".kicad_sch") not in sheets:
        raise ValueError("missing root schematic")
    bound = {}
    for path in [board, archive, verify, export, *sheets]:
        value = sha(path)
        if entries.get(path) != "sha256:" + value:
            raise ValueError(f"manifest mismatch: {path.name}")
        bound[path.name] = value
    fabrication = json.loads(export.read_bytes())
    route = json.loads(verify.read_bytes())
    drc = json.loads((root / "eval/product_drc_report.json").read_bytes())
    if "protected-resistive-highside@1" in approval["versions"]:
        copper = route.get("highside_copper") or {}
        if (copper.get("ok") is not True or copper.get("board_sha256") != bound[board.name]
                or copper.get("refill", {}).get("ok") is not True):
            raise ValueError("missing board-bound high-side copper and refill proof")
    if (
        fabrication["board"] != board.name
        or fabrication["archive"] != archive.name
        or route["board_sha256"] != bound[board.name]
        or fabrication["board_sha256"] != bound[board.name]
        or fabrication["archive_sha256"] != bound[archive.name]
        or not route["ok"]
        or not route["physical_ok"]
        or not route["fab_acceptable"]
        or route["unconnected"]
        or route["shorts"]
        or drc["unconnected_items"]
        or any(v["severity"] == "error" for v in drc["violations"])
    ):
        raise ValueError("route, export or DRC mismatch")
    with ZipFile(archive) as package:
        files = fabrication["files"]
        if sorted(files) != sorted(package.namelist()):
            raise ValueError("archive members differ")
        for member, expected in files.items():
            with package.open(member) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"archive hash mismatch: {member}")
    return dict(
        manifest=sha(manifest), files=bound, archive_members=len(files), unconnected=0, shorts=0
    )


def native(root, row, contract):
    from .artifact_evidence import generate_artifact_evidence
    from .product_acceptance import evaluate_product

    start = time.monotonic()
    state = root / ".kicraft/state.json"
    output = root / "generated"
    with (root / "native.log").open("xb") as log:
        rc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "kicraft.design.cli_app",
                "build",
                str(state),
                str(output),
                "--quality",
                "fast",
                "--no-archive",
            ],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode
    evidence = generate_artifact_evidence(root, row["slug"], build_rc=rc, design_committed=True)
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2))
    original = "sha256:" + row["brief_sha256"]
    execution = sha(root / "brief.txt")
    if execution != row["brief_sha256"]:
        raise ValueError("native project is not bound to its original brief")
    record = dict(
        slug=row["slug"],
        design_status="ok",
        design_committed=True,
        original_brief_hash=original,
        execution_brief_hash="sha256:" + execution,
        manual_intervention=False,
        clarification_assisted=True,
        park_rounds=1,
        build_rc=rc,
        duration_s=row["elapsed_s"] + time.monotonic() - start,
    )
    # This offline lane has no spend ledger. Do not synthesize a ledger entry or
    # treat an explicitly supplied engineering profile as unaided delivery.
    product = evaluate_product(
        root,
        record,
        contract["obligations"],
        dict(max_cost_usd=0.01, max_duration_s=600, max_park_rounds=1, build_timeout_s=60),
    )
    facts = evidence["artifact_facts"]
    checks = root / ".kicraft/synthesis_check.json"
    from kicraft.server.electrical_session import graph_digest

    graph_unchanged = graph_digest(json.loads(state.read_bytes())["bom"]) == row["graph_sha256"]
    return dict(
        build_rc=rc,
        first_log_sha256=sha(root / "native.log"),
        synthesis=json.loads(checks.read_bytes()).get("status") if checks.exists() else None,
        gates=evidence["common_gates"],
        board_loaded=facts.get("board_loaded"),
        fabrication=evidence["fabrication"],
        graph_unchanged=graph_unchanged,
        publication=publication(root) if graph_unchanged and evidence["fabrication"]["status"] == "pass" else None,
        fulfilment=evidence["software_fulfillment"],
        predicates={k: v["status"] for k, v in evidence["obligations"].items()},
        delivery="not_observed",
        physical_test="not_observed",
        product=product,
    )


def _sourcing_witness(bom, sourcing):
    """Check board verdicts and rederive accessory purchases from the same snapshot."""
    parts = sourcing.get('parts') or []
    orders = [p for p in parts if p.get('kind') != 'accessory']
    if not any(p.get('verdict') == 'pass' for p in orders) or any(
        p.get('verdict') not in {'pass', 'excluded_not_assembled'} for p in orders
    ):
        return False
    accessories = [p for p in parts if p.get('kind') == 'accessory']
    if not accessories and not any(p.get('accessories') for p in bom['parts']):
        return True
    from types import SimpleNamespace
    from kicraft.design.models import BOM
    from kicraft.design.sourcing_policy import validate_bom_accessories
    from kicraft.parts_library.inventory import ExactObservation

    observations = sourcing.get('observations') or {}
    policy = sourcing.get('policy') or {}
    try:
        inventory = SimpleNamespace(
            assembly_floor=policy['jlc_floor'], retail_floor=policy['retail_automatic_floor'],
            exact=lambda code: ExactObservation(*observations[code]),
        )
        parsed = BOM.model_validate(bom)
        errors, verified = validate_bom_accessories(
            parsed, None, inventory=inventory, strict={part.ref for part in parsed.parts},
        )
    except (ValueError, KeyError, TypeError):
        return False
    # Historical receipts predate retail columns. Both readings are still
    # required above, including retail identity, MOQ and the original floors.
    if errors or len(verified) != len(accessories):
        return False
    for saved, proof in zip(accessories, verified, strict=True):
        if 'retail_stock' not in saved and 'retail_min_buy' not in saved:
            proof.pop('retail_stock')
            proof.pop('retail_min_buy')
        if saved != proof:
            return False
    return True


def witness_passed(row, state_path, brief):
    """A typed electrical milestone is not product, physical, or unaided success."""
    if (
        row.get("outcome") != "validated_wiring"
        or row.get("procurement") != "verified"
        or row.get("committed_stages") != list(STAGES)
        or not row.get("resumed")
        or not row.get("engineering_checks")
        or row.get("provider_attempts") != 0
        or row.get("losses")
        or not state_path.is_file()
    ):
        return False
    from kicraft.server.electrical_session import graph_digest

    state = json.loads(state_path.read_bytes())
    receipt = row.get("receipt") or {}
    return (
        all(state.get(stage) for stage in STAGES[:-1])
        and state.get("wiring_complete") is True
        and all((state.get("stage_status") or {}).get(stage, {}).get("ok") is True for stage in STAGES)
        and _sourcing_witness(state['bom'], receipt.get('sourcing') or {})
        and state.get("electrical_plan") == receipt
        and receipt.get("brief") == digest(brief)
        and receipt.get("graph") == row.get("graph_sha256") == graph_digest(state["bom"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "catalog", "retail", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--as-of", type=float, help="original Unix observation time of archived stock")
    parser.add_argument("--previous", type=Path, help="Check preservation of earlier electrical witnesses")
    args = parser.parse_args()
    isolate()
    out = args.output.resolve()
    out.mkdir(mode=0o700)
    os.environ["KICRAFT_JLCPARTS_DB"] = str(args.catalog.resolve(strict=True))
    os.environ["KICRAFT_LCSC_RETAIL_CACHE"] = str(args.retail.resolve(strict=True))
    if args.as_of is not None:
        os.environ[AS_OF_ENV] = str(args.as_of)
    as_of = observation_time() if AS_OF_ENV in os.environ else None
    from kicraft.design.models import IntentSlot
    from kicraft.server.composition import resolve_composition
    from .self_eval import _source_fingerprint

    source_revision, source_fingerprint = checkout_revision(), _source_fingerprint()
    if source_fingerprint == "unknown":
        raise ValueError("candidate source fingerprint unavailable")
    base = json.loads(args.baseline.read_bytes())
    rows = []
    if base["manifest_sha256"] != sha(ROOT / "manifest.json") or len(base["cases"]) != 34:
        raise ValueError("unpaired baseline")
    gaps = defaultdict(set)
    built = []
    with frozen_observations(json.loads(args.retail.read_bytes())):
        for old, case in zip(base["cases"], inventory(), strict=True):
            frozen, brief, req, contract, shape = case
            if any(old[k] != v for k, v in frozen.items()):
                raise ValueError("case identity drift")
            row = evaluate(*case)
            rows.append(row)
            row["baseline"] = {
                k: old.get(k) for k in ("stages", "outcome", "boundary", "reason", "graph_sha256")
            }
            if row["outcome"] != "coverage_gap" and row["support"] != "reviewed_feasible":
                continue
            source = IntentSlot(
                goal=brief,
                form_factor={"shape": shape} if shape else None,
                **{key: req[key] for key in ("constraints", "obligations", "named_parts")},
            )
            try:
                selection = resolve_composition(source)
                if not selection.complete:
                    raise ValueError("Unresolved obligations: " + ", ".join(selection.remaining))
            except ValueError as exc:
                row["eliminations"].append(str(exc))
                row["inventory_evidence"] = proof = coverage_evidence(source)
                row["missing_contracts"] = sorted({v["feature"] for v in proof.values()})
                # Preserve independently proven sourcing failures even when a
                # material question takes precedence as the first boundary.
                unavailable = {
                    obligation: v["feature"]
                    for obligation, v in proof.items()
                    if v["choices"] and all(r["status"] == "below floor" for r in v["choices"])
                }
                row["violated_ids"].extend(unavailable)
                row["procurement"] = (
                    "below_floor_in_reviewed_inventory" if unavailable else "unverified"
                )
                if unavailable:
                    row["eliminations"].append(
                        "No in-policy reviewed orders for " + ", ".join(unavailable.values())
                    )
                if row["questions"]:
                    row.update(
                        owner="requirements",
                        reason=row["questions"][0],
                        outcome="needs_clarification",
                    )
                elif unavailable:
                    row.update(
                        owner="sourcing", reason=row["eliminations"][-1], outcome="unavailable"
                    )
                else:
                    row.update(
                        owner="composition",
                        reason="No qualified composition for "
                        + ", ".join(
                            row["missing_contracts"] or [o.kind for o in source.obligations]
                        ),
                    )
                for key in row["missing_contracts"]:
                    gaps[key].add(row["slug"])
                continue
            start = time.monotonic()
            root = out / row["slug"]
            root.mkdir()
            result = probe_project(source, root, row, brief=brief)
            row["elapsed_s"] += time.monotonic() - start
            row["eliminations"] = result.get("eliminations", [])
            if result["status"] != "ok":
                questions = result.get("questions") or []
                row.update(
                    outcome=result.get("failure_kind") or result["status"],
                    reason=result.get("message") or (questions[0]["text"] if questions else None),
                    boundary=result["last_stage"],
                    owner="requirements" if result["status"] == "awaiting_input" else "reviewed_compiler",
                )
                continue
            if row["committed_stages"] != list(STAGES):
                raise RuntimeError("partial electrical projection")
            row.update(
                outcome="validated_wiring",
                reason="reviewed engineering scenario, not user confirmation",
                selected_versions=row["receipt"]["versions"],
                stages={
                    s: dict(
                        source="reviewed" if s == "intent" else "deterministic", status="committed"
                    )
                    for s in STAGES
                },
                owner=None,
                boundary="wiring",
                procurement="verified",
            )
            built.append((root, row, contract))
    for row, old in zip(rows, base["cases"], strict=True):
        row["gains"] = [
            s
            for s in STAGES
            if row["stages"].get(s, {}).get("status") == "committed"
            and old["stages"].get(s, {}).get("status") != "committed"
        ]
        row["losses"] = [
            s
            for s in STAGES
            if old["stages"].get(s, {}).get("status") == "committed"
            and row["stages"].get(s, {}).get("status") != "committed"
        ]
        row["losses"] += [
            k
            for k, v in old["independent_checks"].items()
            if v == "pass" and row["independent_checks"].get(k) != "pass"
        ]
    supported = [
        r for r, (_, brief, *_) in zip(rows, inventory(), strict=True)
        if r["support"] == "reviewed_feasible"
        and witness_passed(r, out / r["slug"] / ".kicraft/state.json", brief)
    ]
    summary = dict(
        total=len(rows),
        supported=sum(r["support"] == "reviewed_feasible" for r in rows),
        validated=len(built),
        validated_supported=len(supported),
        sourceable=sum(r["procurement"] == "verified" for r in rows),
        losses=sum(bool(r["losses"]) for r in rows),
        provider_attempts=sum(r["provider_attempts"] for r in rows),
        stage_gains={s: sum(s in r["gains"] for r in rows) for s in STAGES},
        stage_losses={s: sum(s in r["losses"] for r in rows) for s in STAGES},
        dispositions={
            k: sum(r["outcome"] == k for r in rows) for k in sorted({r["outcome"] for r in rows})
        },
    )
    report = dict(
        cases=rows,
        controls=controls(),
        summary=summary,
        baseline_sha256=sha(args.baseline),
        source_revision=source_revision,
        source_fingerprint=source_fingerprint,
        baseline_source_revision=base["source_revision"],
        settings={"network": "seccomp-deny", "provider": "forbidden", "retries": 0},
        manifest_sha256=base["manifest_sha256"],
        stock=[sha(args.catalog), sha(args.retail)],
        inventory_as_of=as_of,
        inventory_freshness="not_tested_currently" if as_of is not None else "run_time_only",
        qualification=sha(Path(__file__).parents[1] / "design/filter_assets.json"),
        affected_families={
            k: sorted(v) for k, v in sorted(gaps.items(), key=lambda x: (-len(x[1]), x[0]))
        },
    )
    if args.previous:
        previous = json.loads(args.previous.read_bytes())
        for prior, row in zip(previous["cases"], rows, strict=True):
            if prior["fixture_sha256"] != row["fixture_sha256"]:
                raise ValueError("unpaired previous candidate")
            if prior["graph_sha256"]:
                if not row["graph_sha256"] or not set(prior["engineering_checks"]) <= set(
                    row.get("engineering_checks", ())
                ):
                    row["losses"].append("prior electrical witnesses")
                    summary["losses"] += 1
    if (checkout_revision(), _source_fingerprint()) != (source_revision, source_fingerprint):
        raise SystemExit("candidate source changed during qualification")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(summary, flush=True)
    if args.compare:
        difference = compare(json.loads(args.compare.read_bytes()), report)
        if difference:
            raise SystemExit("first difference: " + difference)
    if summary["losses"] or summary["provider_attempts"] or base["controls"] != report["controls"]:
        raise SystemExit("regression or changed controls")
    if summary["supported"] != 18 or summary["validated_supported"] != 18:
        raise SystemExit(f"incomplete typed qualification: {summary['validated_supported']}/18")
    if args.native:
        for root, row, contract in built:
            result = native(root, row, contract)
            (root / "outcomes.json").write_text(json.dumps(result, indent=2))
            print(row["slug"], result["build_rc"], result["gates"], result["fabrication"]["status"])


if __name__ == "__main__":
    main()
