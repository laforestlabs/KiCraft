"""Frozen, resumable per-stage reliability campaign and exact release gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from kicraft.cli.web_cost_report import STAGE_METRIC_FIELDS, STAGE_YIELD_FIELDS, load_stage_attempts
from kicraft.design.recipes import recipe_summaries
from kicraft.design.stage_semantics import DETECTOR_VERSION
from kicraft.design.stage_state import DESIGN_STAGES as STAGES
from kicraft.fsutil import atomic_write_text
from kicraft.server.client import make_client
from kicraft.server.session import read_state, run_session

CAMPAIGN_SCHEMA_VERSION = 1
_EXECUTION_PIPELINE = "unified_session"
CAMPAIGN_FLOOR = 306
CLAIM_MINIMUM = 299
_FORBIDDEN_FIELDS = {
    "brief",
    "messages",
    "reasoning",
    "answer",
    "candidate",
    "response",
    "tool_output",
}


def exact_zero_failure_lower_bound(n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 0.0
    return alpha ** (1.0 / n)


def statistical_release_gate(
    rows: list[dict],
    *,
    baseline_p95_cost: float | None = None,
    baseline_p95_wall_s: float | None = None,
) -> dict:
    valid = [row for row in rows if row.get("valid", True)]
    n = len(valid)

    def availability(row):
        if row.get("stage_drive_id"):
            return row.get("provider_ok")
        return not str(row.get("failure_kind") or "").startswith(("provider_", "transport_"))

    available = [value for row in valid if (value := availability(row)) is not None]
    provider_failures = available.count(False)
    yield_metrics = {}
    for field in STAGE_YIELD_FIELDS:
        measured = [row[field] for row in valid if isinstance(row.get(field), bool)]
        yield_metrics[field] = {"numerator": measured.count(True), "denominator": len(measured)}
    commit_failures = sum(not row.get("commit_ok", False) for row in valid)
    semantic_failures = sum(row.get("semantic_clean") is not True for row in valid)
    unlogged = sum(bool(row.get("unlogged_defects")) for row in valid)
    fab_escapes = sum(bool(row.get("fab_gate_escape")) for row in valid)
    continuation_failures = sum(
        bool(row.get("advisory_only")) and not row.get("commit_ok", False) for row in valid
    )

    def percentile(values, fraction):
        values = sorted(float(value) for value in values if value is not None)
        if not values:
            return None
        return values[min(len(values) - 1, max(0, int((len(values) - 1) * fraction + 0.999999)))]

    p95_cost = percentile((row.get("cost_usd") for row in valid), 0.95)
    p95_wall = percentile((row.get("wall_s") for row in valid), 0.95)
    cost_ok = baseline_p95_cost is None or (
        p95_cost is not None and p95_cost <= baseline_p95_cost * 1.10
    )
    wall_ok = baseline_p95_wall_s is None or (
        p95_wall is not None and p95_wall <= baseline_p95_wall_s * 1.10
    )
    gates = {
        "sample_size": n >= CLAIM_MINIMUM,
        "provider_availability": bool(available) and provider_failures == 0,
        "commit_availability": commit_failures == 0,
        "semantic_reliability": semantic_failures == 0,
        "corpus_expectations": unlogged == 0,
        "fab_gate_containment": fab_escapes == 0,
        "advisory_continuation": continuation_failures == 0,
        "cost_regression": cost_ok,
        "latency_regression": wall_ok,
    }
    return {
        "n": n,
        "zero_failure_lower_bound": exact_zero_failure_lower_bound(n),
        "provider_observed": len(available),
        "provider_zero_failure_lower_bound": (
            exact_zero_failure_lower_bound(len(available)) if available and not provider_failures else None
        ),
        **yield_metrics,
        "failures": {
            "provider": provider_failures,
            "commit": commit_failures,
            "semantic": semantic_failures,
            "unlogged": unlogged,
            "fab_gate_escape": fab_escapes,
            "advisory_continuation": continuation_failures,
        },
        "p95_cost_usd": p95_cost,
        "p95_wall_s": p95_wall,
        "gates": gates,
        "passed": all(gates.values()),
    }


def _canonical_hash(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def load_corpus(path: Path) -> dict:
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    if corpus.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError("stage reliability corpus schema version mismatch")
    raw_cases = corpus.get("cases") or []
    templates = corpus.get("upstream_templates") or {}
    identities = [str(case.get("id")) for case in raw_cases]
    if len(identities) != len(set(identities)):
        raise ValueError("stage reliability corpus contains duplicate case IDs")
    counts = defaultdict(int)
    cases = []
    for raw_case in raw_cases:
        expected_hash = raw_case.get("input_hash")
        actual_hash = _canonical_hash(
            {key: value for key, value in raw_case.items() if key != "input_hash"}
        )
        if expected_hash != actual_hash:
            raise ValueError(f"case {raw_case.get('id')!r} input hash mismatch")
        case = dict(raw_case)
        template_id = case.pop("upstream_template", None)
        if template_id is not None:
            if template_id not in templates:
                raise ValueError(f"case {case.get('id')!r} has unknown upstream template")
            case["upstream_state"] = templates[template_id]
        if case.get("stage") not in STAGES:
            raise ValueError(f"unknown stage in case {case.get('id')!r}")
        counts[case["stage"]] += 1
        cases.append(case)
    for stage in STAGES:
        if counts[stage] < CAMPAIGN_FLOOR:
            raise ValueError(f"stage {stage} has {counts[stage]} cases; requires {CAMPAIGN_FLOOR}")
    manifest = corpus.get("manifest") or {}
    if int(manifest.get("detector_version", -1)) != DETECTOR_VERSION:
        raise ValueError("detector version drift")
    return {**corpus, "cases": cases, "_source_hash": _canonical_hash(corpus)}


def _validate_execution_manifest(corpus: dict, client) -> None:
    manifest = corpus.get("manifest") or {}
    settings = getattr(client, "s", None)
    if settings is not None:
        if manifest.get("model") != settings.model:
            raise ValueError("campaign model drift")
        if list(manifest.get("provider_order") or []) != list(settings.provider_order):
            raise ValueError("campaign provider order drift")
    expected_recipes = sorted(manifest.get("recipe_versions") or [])
    actual_recipes = sorted(row["recipe"] for row in recipe_summaries())
    if expected_recipes != actual_recipes:
        raise ValueError("campaign recipe version drift")
    if not isinstance(manifest.get("spend_envelope_usd"), (int, float)):
        raise ValueError("campaign spend envelope is not pinned")


def _assert_redacted_results(results: dict) -> None:
    for case_id, row in results.items():
        leaked = _FORBIDDEN_FIELDS & set(row)
        if leaked:
            raise ValueError(
                f"campaign result {case_id!r} contains private fields: {sorted(leaked)}"
            )


def run_campaign(corpus_path: Path, output_dir: Path, *, client=None) -> dict:
    corpus = load_corpus(corpus_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.json"
    completed = {}
    if checkpoint.is_file():
        checkpoint_doc = json.loads(checkpoint.read_text(encoding="utf-8"))
        if checkpoint_doc.get("corpus_hash") != corpus["_source_hash"]:
            raise ValueError("campaign checkpoint corpus identity mismatch")
        if checkpoint_doc.get("execution_pipeline") != _EXECUTION_PIPELINE:
            raise ValueError("campaign checkpoint uses a different execution pipeline; use a new output directory")
        completed = checkpoint_doc.get("results", {})
        _assert_redacted_results(completed)
    client = client or make_client()
    _validate_execution_manifest(corpus, client)
    for case in corpus["cases"]:
        case_id = case["id"]
        if case_id in completed:
            continue
        workspace = output_dir / "work" / case_id
        workspace.mkdir(parents=True, exist_ok=True)
        state_path = workspace / ".kicraft" / "state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        upstream = case.get("upstream_state") or {}
        atomic_write_text(state_path, json.dumps(upstream, indent=2) + "\n")
        atomic_write_text(workspace / "brief.txt", case["brief"])
        started = time.monotonic()
        outcome = run_session(
            workspace,
            case["brief"],
            [case["stage"]],
            client=client,
            run_id=case_id,
            auto_default_questions=False,
        )
        wall_s = time.monotonic() - started
        rows = outcome["results"]
        result = next((row for row in reversed(rows) if row["stage"] == case["stage"]), {})
        state = read_state(workspace)
        status = (state.get("stage_status") or {}).get(case["stage"], {})
        prior_status = (upstream.get("stage_status") or {}).get(case["stage"], {})
        if not result.get("commit_ok") and status == prior_status:
            status = result
        observed = {row.get("code") for row in status.get("diagnostics") or []}
        expected = set(case.get("expected_diagnostic_codes") or [])
        ledger_path = getattr(getattr(client, "guard", None), "path", None)
        stage_drive_id = result.get("stage_drive_id")
        attempt_rows = []
        if ledger_path is not None:
            attempt_rows = [
                row
                for row in load_stage_attempts(ledger_path)
                if row.get("run_id") == case_id and row.get("stage") == case["stage"]
                and (not stage_drive_id or row.get("stage_drive_id") == stage_drive_id)
            ]
        completed[case_id] = {
            "id": case_id,
            "stage": case["stage"],
            "commit_ok": outcome["status"] == "ok" and result.get("commit_ok") is True,
            **{field: result.get(field) for field in STAGE_METRIC_FIELDS},
            "failure_kind": outcome.get("failure_kind") or result.get("failure_kind"),
            "semantic_clean": status.get("semantic_clean"),
            "diagnostic_codes": sorted(observed),
            "unlogged_defects": sorted(expected - observed),
            "fab_gate_escape": bool(
                any(row.get("severity") == "fab_gate" for row in status.get("diagnostics") or [])
                and status.get("fab_safe") is not False
            ),
            "advisory_only": bool(status.get("diagnostics"))
            and all(row.get("severity") == "advisory" for row in status.get("diagnostics") or []),
            "attempt_count": len(attempt_rows) if ledger_path is not None else None,
            "cost_usd": sum(row.get("cost_usd") or 0.0 for row in rows),
            "wall_s": wall_s,
            "valid": (
                ledger_path is None
                or bool(attempt_rows)
                or (not result and outcome["status"] in {"failed", "awaiting_input"})
                or (
                    bool(stage_drive_id) and not any(
                        result.get(field) for field in ("drafts", "audit_calls", "reconciliation_calls")
                    )
                )
            ),
        }
        _assert_redacted_results({case_id: completed[case_id]})
        spent = sum(float(row.get("cost_usd") or 0.0) for row in completed.values())
        if spent > float(corpus["manifest"]["spend_envelope_usd"]):
            raise ValueError("campaign spend envelope exceeded")
        atomic_write_text(
            checkpoint,
            json.dumps({
                "corpus_hash": corpus["_source_hash"],
                "execution_pipeline": _EXECUTION_PIPELINE,
                "results": completed,
            }, indent=2) + "\n",
        )
    by_stage = {
        stage: statistical_release_gate(
            [row for row in completed.values() if row["stage"] == stage]
        )
        for stage in STAGES
    }
    report = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "corpus_hash": corpus["_source_hash"],
        "execution_pipeline": _EXECUTION_PIPELINE,
        "results": completed,
        "release_gates": by_stage,
    }
    atomic_write_text(output_dir / "report.json", json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv and effective_argv[0] == "surprise-me":
        from kicraft.eval.surprise_campaign import main as surprise_main

        return surprise_main(effective_argv[1:])
    parser = argparse.ArgumentParser(description="Run the frozen per-stage reliability campaign")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).with_name("stage_reliability_corpus.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("stage-reliability-results"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the frozen corpus without provider calls",
    )
    args = parser.parse_args(argv)
    if args.check:
        corpus = load_corpus(args.corpus)
        print(f"valid corpus: {len(corpus['cases'])} cases sha256={corpus['_source_hash']}")
        return 0
    report = run_campaign(args.corpus, args.output)
    print(json.dumps(report["release_gates"], indent=2))
    return 0 if all(row["passed"] for row in report["release_gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
