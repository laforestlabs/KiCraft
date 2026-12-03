#!/usr/bin/env python3
"""Summarize the web server's real OpenRouter spend from its spend ledger.

This is the web counterpart to ``kicraft/cli/token_report.py`` (which estimates
cost from supported agent transcripts for the portable skill path). The web app
records the *actual* billed cost of every model call into the SQLite spend ledger
(``~/.kicraft/spend_ledger.db``) via ``kicraft.server.spend_guard``. Newer rows
carry a structured JSON ``meta`` (run_id / stage / attempt / provider /
cached_tokens / finish_reason); older rows carry a bare phase string and are
still summarized (grouped by a time-gap fallback).

It answers the questions that matter for keeping the hosted service cheap:

  * what did each design run cost, broken down by stage?
  * is prompt caching actually engaging (cache hit-rate > 0)?
  * which backend served each call, and did any call exceed a price ceiling
    (the non-deterministic provider-routing spike that pinning is meant to kill)?

Pure stdlib (sqlite3 + json), so it has no kicraft/pcbnew/pydantic imports.

    web-cost-report                         # ~/.kicraft/spend_ledger.db, by run
    web-cost-report /path/to/ledger.db --by stage
    web-cost-report --since 2026-06-04 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

DEFAULT_LEDGER = Path.home() / ".kicraft" / "spend_ledger.db"
# A call whose implied input price exceeds this ($/Mtok) is flagged as a routing
# spike: deepseek-v4-flash's cheap backends bill ~0.02-0.13/Mtok, so anything
# well above that means OpenRouter routed to a premium (and non-caching) backend.
DEFAULT_SPIKE_THRESHOLD = 0.50
_GAP_SECONDS = 300  # legacy rows (no run_id): a >5min gap starts a new run

STAGE_COUNT_FIELDS = ("drafts", "repair_attempts", "audit_calls", "reconciliation_calls")
STAGE_YIELD_FIELDS = ("provider_ok", "first_draft_accepted", "reader_contract_clean")
STAGE_METRIC_FIELDS = (
    "stage_drive_id", "execution_source", *STAGE_COUNT_FIELDS, *STAGE_YIELD_FIELDS,
    "uncertain_exposure_usd",
)


def _parse_meta(meta) -> dict:
    """A ledger ``meta`` cell -> dict. JSON object as-is; bare string -> {phase}."""
    if isinstance(meta, str) and meta[:1] == "{":
        try:
            d = json.loads(meta)
            if isinstance(d, dict):
                return d
        except json.JSONDecodeError:
            pass
    return {"phase": meta or ""}


def load_rows(db_path, since=None) -> list[dict]:
    """Rows from the ledger as dicts with the meta pre-parsed, oldest first."""
    conn = sqlite3.connect(str(db_path))
    try:
        q = "SELECT id, ts, model, input_tokens, output_tokens, cost_usd, meta FROM spend"
        params: tuple = ()
        if since:
            q += " WHERE ts >= ?"
            params = (since,)
        q += " ORDER BY ts"
        cur = conn.execute(q, params)
        rows = []
        for rid, ts, model, intok, outtok, cost, meta in cur.fetchall():
            m = _parse_meta(meta)
            rows.append(
                {
                    "id": rid,
                    "ts": ts,
                    "model": model,
                    "input_tokens": int(intok or 0),
                    "output_tokens": int(outtok or 0),
                    "cost_usd": float(cost or 0.0),
                    "meta": m,
                    "cached_tokens": int(m.get("cached_tokens") or 0),
                    "provider": m.get("provider") or "?",
                    "stage": m.get("stage") or m.get("phase") or "?",
                }
            )
        return rows
    finally:
        conn.close()


def _run_key(row, fallback_idx) -> str:
    rid = row["meta"].get("run_id")
    return str(rid) if rid else fallback_idx


def _assign_runs(rows) -> None:
    """Set row['run'] from meta.run_id, or a time-gap cluster id for legacy rows.

    Legacy rows (no run_id) are grouped by a >5min gap and share the cluster's
    START timestamp as the label, so one run is not split into many."""
    prev_ts = None
    legacy_n = 0
    legacy_label = "legacy#0"
    for r in rows:
        ts = datetime.fromisoformat(r["ts"])
        if r["meta"].get("run_id"):
            r["run"] = str(r["meta"]["run_id"])
        else:
            if prev_ts is None or (ts - prev_ts).total_seconds() > _GAP_SECONDS:
                legacy_n += 1
                legacy_label = f"legacy#{legacy_n} ({r['ts'][:16]})"
            r["run"] = legacy_label
        prev_ts = ts


def _bucket():
    return {
        "calls": 0,
        "input": 0,
        "output": 0,
        "cached": 0,
        "cost": 0.0,
        "spikes": 0,
        "truncations": 0,
    }


def _add(b, r, spike_threshold):
    b["calls"] += 1
    b["input"] += r["input_tokens"]
    b["output"] += r["output_tokens"]
    b["cached"] += r["cached_tokens"]
    b["cost"] += r["cost_usd"]
    if (
        r["input_tokens"]
        and (r["cost_usd"] / r["input_tokens"] * 1e6) > spike_threshold
        and r["output_tokens"] < 400
    ):
        b["spikes"] += 1
    if r["meta"].get("finish_reason") == "length":
        b["truncations"] += 1


def summarize(rows, spike_threshold=DEFAULT_SPIKE_THRESHOLD) -> dict:
    """Aggregate the ledger rows into all-time totals + per-run/stage/provider."""
    _assign_runs(rows)
    runs: dict = defaultdict(_bucket)
    run_stage: dict = defaultdict(lambda: defaultdict(_bucket))
    providers: dict = defaultdict(_bucket)
    total = _bucket()
    for r in rows:
        _add(total, r, spike_threshold)
        _add(runs[r["run"]], r, spike_threshold)
        _add(run_stage[r["run"]][r["stage"]], r, spike_threshold)
        _add(providers[r["provider"]], r, spike_threshold)
    return {
        "total": total,
        "runs": dict(runs),
        "run_stage": {k: dict(v) for k, v in run_stage.items()},
        "providers": dict(providers),
        "spike_threshold": spike_threshold,
        "n_rows": len(rows),
    }


def _hit_rate(b) -> float:
    return (b["cached"] / b["input"] * 100.0) if b["input"] else 0.0


def format_report(summary, by="run") -> str:
    t = summary["total"]
    out = []
    out.append("=" * 72)
    out.append("  KiCraft web spend  ({} calls, {} runs)".format(t["calls"], len(summary["runs"])))
    out.append("=" * 72)
    out.append("  Total cost     ${:.4f}".format(t["cost"]))
    out.append(
        "  Input tokens   {:>14,}   (cache hit-rate {:.1f}%)".format(t["input"], _hit_rate(t))
    )
    out.append("  Output tokens  {:>14,}".format(t["output"]))
    out.append(
        "  Price spikes   {:>14}   (calls > ${:.2f}/Mtok input)".format(
            t["spikes"], summary["spike_threshold"]
        )
    )
    out.append("  Truncations    {:>14}   (output hit the token cap)".format(t["truncations"]))

    if by in ("provider", "all"):
        out.append("  " + "-" * 68)
        out.append("  By provider:")
        for prov, b in sorted(summary["providers"].items(), key=lambda kv: -kv[1]["cost"]):
            out.append(
                "    {:<18} ${:>8.4f}  {:>4} calls  hit {:>5.1f}%  spikes {}".format(
                    str(prov)[:18], b["cost"], b["calls"], _hit_rate(b), b["spikes"]
                )
            )

    if by in ("run", "stage", "all"):
        out.append("  " + "-" * 68)
        out.append("  By run:")
        for run, b in sorted(summary["runs"].items(), key=lambda kv: -kv[1]["cost"]):
            out.append(
                "    {:<26} ${:>8.4f}  {:>4} calls  hit {:>5.1f}%  spk {}  trunc {}".format(
                    str(run)[:26],
                    b["cost"],
                    b["calls"],
                    _hit_rate(b),
                    b["spikes"],
                    b["truncations"],
                )
            )
            if by in ("stage", "all"):
                for stage, sb in sorted(
                    summary["run_stage"][run].items(), key=lambda kv: -kv[1]["cost"]
                ):
                    out.append(
                        "        {:<22} ${:>8.4f}  {:>3} calls  in {:>8,}  hit {:>5.1f}%".format(
                            str(stage)[:22], sb["cost"], sb["calls"], sb["input"], _hit_rate(sb)
                        )
                    )
    out.append("")
    return "\n".join(out)


def load_stage_runs(db_path, since=None) -> list[dict]:
    """Load per-drive resources, including non-terminal drives (``ok=None``).

    Optional columns absent from an old ledger read as unknown, not zeros.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(stage_runs)")}
        if not cols:  # no stage_runs table on this ledger
            return []
        optional = (
            "failure_kind",
            "emitted_collection_count",
            "expanded_component_count",
            "work_units",
            "reused_work_units",
            "aggregate_repair_rounds",
            *STAGE_METRIC_FIELDS,
        )
        base = [
            "ts",
            "run_id",
            "stage",
            "ok",
            "attempts",
            "rounds",
            "tool_calls",
            "wall_s",
            "cpu_s",
            "cost_usd",
        ]
        projection = base + [name if name in cols else f"NULL AS {name}" for name in optional]
        q = f"SELECT {', '.join(projection)} FROM stage_runs"
        params: tuple = ()
        if since:
            q += " WHERE ts >= ?"
            params = (since,)
        q += " ORDER BY ts, id"
        rows = []
        for values in conn.execute(q, params).fetchall():
            row = dict(zip((*base, *optional), values, strict=True))
            for field in ("ok", *STAGE_YIELD_FIELDS):
                if row[field] is not None:
                    row[field] = bool(row[field])
            rows.append(row)
        return rows
    except sqlite3.OperationalError:  # no stage_runs table on this ledger
        return []
    finally:
        conn.close()


def load_stage_attempts(db_path, since=None) -> list[dict]:
    """Load redacted provider-call outcomes; absent on legacy ledgers."""
    conn = sqlite3.connect(str(db_path))
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(stage_attempts)")]
        if not cols:
            return []
        selected = [
            name
            for name in (
                "ts",
                "run_id",
                "stage_drive_id",
                "stage",
                "attempt",
                "call_mode",
                "model",
                "provider",
                "finish_reason",
                "outcome",
                "http_status",
                "stream_error_code",
                "reasoning_mode",
                "error_code",
                "request_id",
                "wall_s",
                "input_tokens",
                "output_tokens",
                "cost_usd",
                "diagnostic_codes",
                "unit_id",
                "unit_attempt",
                "aggregate_round",
                "commit_gate_codes",
                "offender_count",
                "rejection_signature",
                "provider_profile",
                "fallback_reason",
                "candidate_retained",
                "reasoning_failure_kind",
            )
            if name in cols
        ]
        query = f"SELECT {', '.join(selected)} FROM stage_attempts"
        params: tuple = ()
        if since:
            query += " WHERE ts >= ?"
            params = (since,)
        query += " ORDER BY ts, id"
        rows = []
        for values in conn.execute(query, params):
            row = dict(zip(selected, values))
            row.setdefault("stage_drive_id", None)
            for field in ("diagnostic_codes", "commit_gate_codes"):
                try:
                    row[field] = json.loads(row.get(field) or "[]")
                except (json.JSONDecodeError, TypeError):
                    row[field] = []
            if row.get("candidate_retained") is not None:
                row["candidate_retained"] = bool(row["candidate_retained"])
            rows.append(row)
        return rows
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _attempt_cost_bucket() -> dict:
    return {"calls": 0, "cost": 0.0}


def _add_attempt(bucket: dict, row: dict) -> None:
    if row.get("call_mode") != "deterministic_commit":
        bucket["calls"] += 1
    bucket["cost"] += float(row.get("cost_usd") or 0.0)


def summarize_stage_attempts(rows: list[dict]) -> dict:
    """Rank redacted paid outcomes and deterministic rejection causes."""
    dimensions: dict[str, dict] = defaultdict(_attempt_cost_bucket)
    stage_profile: dict[str, dict] = defaultdict(_attempt_cost_bucket)
    outcomes: dict[str, dict] = defaultdict(_attempt_cost_bucket)
    gates: dict[str, dict] = defaultdict(lambda: {"rejections": 0, "repair_calls": 0, "cost": 0.0})
    signatures: dict[tuple[str, str, str], dict] = {}
    work_unit_passes: dict[str, dict] = defaultdict(
        lambda: {"attempts": 0, "successes": 0, "cost": 0.0}
    )
    total_provider_cost = 0.0
    for row in rows:
        run = str(row.get("run_id") or "?")
        stage = str(row.get("stage") or "?")
        profile = str(row.get("provider_profile") or "custom")
        mode = str(row.get("call_mode") or "?")
        outcome = str(row.get("outcome") or "?")
        dimension = "|".join((run, stage, profile, mode, outcome))
        _add_attempt(dimensions[dimension], row)
        _add_attempt(stage_profile[f"{stage}|{profile}"], row)
        _add_attempt(outcomes[outcome], row)
        cost = float(row.get("cost_usd") or 0.0)
        total_provider_cost += cost
        gate_codes = row.get("commit_gate_codes") or []
        for gate in gate_codes:
            bucket = gates[str(gate)]
            if outcome in {"commit_rejected", "commit_process_failed"}:
                bucket["rejections"] += 1
            elif mode != "deterministic_commit":
                bucket["repair_calls"] += 1
            bucket["cost"] += cost
        signature = row.get("rejection_signature")
        if signature:
            key = (run, stage, str(signature))
            bucket = signatures.setdefault(
                key,
                {
                    "run_id": run,
                    "stage": stage,
                    "signature": str(signature),
                    "occurrences": 0,
                    "cost": 0.0,
                    "gate_codes": list(gate_codes),
                },
            )
            bucket["occurrences"] += 1
            bucket["cost"] += cost
        unit_id = row.get("unit_id")
        if unit_id and mode != "deterministic_commit" and row.get("candidate_retained") is not None:
            aggregate_round = row.get("aggregate_round")
            unit_attempt = int(row.get("unit_attempt") or 1)
            if aggregate_round is not None:
                pass_name = "aggregate_repair"
            elif unit_attempt > 1:
                pass_name = "repair"
            else:
                pass_name = "first"
            bucket = work_unit_passes[f"{stage}|{pass_name}"]
            bucket["attempts"] += 1
            bucket["successes"] += int(bool(row.get("candidate_retained")))
            bucket["cost"] += cost
    for bucket in work_unit_passes.values():
        bucket["success_rate"] = (
            bucket["successes"] / bucket["attempts"] if bucket["attempts"] else 0.0
        )
    repeated = sorted(
        (bucket for bucket in signatures.values() if bucket["occurrences"] > 1),
        key=lambda bucket: (-bucket["cost"], -bucket["occurrences"], bucket["signature"]),
    )
    return {
        "provider_cost_usd": total_provider_cost,
        "by_full_dimension": dict(dimensions),
        "by_stage_profile": dict(stage_profile),
        "by_terminal_outcome": dict(outcomes),
        "commit_gates": dict(sorted(gates.items(), key=lambda item: (-item[1]["cost"], item[0]))),
        "repeated_rejection_signatures": repeated,
        "work_unit_passes": dict(work_unit_passes),
    }


def format_stage_attempts(summary: dict) -> str:
    if not summary.get("by_full_dimension"):
        return ""
    out = ["", "  " + "-" * 68, "  Provider POST trace by stage/profile:"]
    for key, bucket in sorted(
        summary["by_stage_profile"].items(),
        key=lambda item: (-item[1]["cost"], item[0]),
    ):
        out.append(f"    {key:<30} ${bucket['cost']:>8.4f}  {bucket['calls']:>4} calls")
    if summary["commit_gates"]:
        out.append("  Commit rejection gates:")
        for gate, bucket in list(summary["commit_gates"].items())[:12]:
            out.append(
                f"    {gate:<20} ${bucket['cost']:>8.4f}  "
                f"{bucket['rejections']:>4} rejects  {bucket['repair_calls']:>4} repairs"
            )
    out.append("  Provider POST trace by outcome:")
    for key, bucket in sorted(
        summary["by_terminal_outcome"].items(),
        key=lambda item: (-item[1]["cost"], item[0]),
    ):
        out.append(f"    {key:<30} ${bucket['cost']:>8.4f}  {bucket['calls']:>4} calls")
    if summary["work_unit_passes"]:
        out.append("  Work-unit passes:")
        for key, bucket in sorted(summary["work_unit_passes"].items()):
            out.append(
                f"    {key:<30} ${bucket['cost']:>8.4f}  "
                f"{bucket['successes']}/{bucket['attempts']} retained "
                f"({bucket['success_rate']:.1%})"
            )
    repeated = summary.get("repeated_rejection_signatures") or []
    if repeated:
        out.append("  Repeated rejection signatures:")
        for bucket in repeated[:12]:
            out.append(
                f"    {bucket['run_id']:<20} {bucket['stage']:<12} "
                f"{bucket['signature'][:12]}  x{bucket['occurrences']}  "
                f"${bucket['cost']:.4f}"
            )
    return "\n".join(out)


def summarize_stage_runs(rows) -> dict:
    """Aggregate resource usage and yield from observed facts only.

    Historical generic attempts do not describe design drafts. Non-terminal
    drives still contribute resources but not terminal success/failure.
    """
    agg: dict[str, dict] = {}
    for r in rows:
        s = agg.setdefault(
            r["stage"],
            {
                "n": 0,
                "wall_s": 0.0,
                "cpu_s": 0.0,
                "cost": 0.0,
                "rounds": 0,
                "tool_calls": 0,
                **dict.fromkeys((*STAGE_COUNT_FIELDS, "uncertain_exposure_usd")),
                **{
                    field: {"numerator": 0, "denominator": 0}
                    for field in STAGE_YIELD_FIELDS
                },
                "execution_sources": {},
                "terminal": 0,
                "fails": 0,
                "failure_kinds": {},
            },
        )
        s["n"] += 1
        s["wall_s"] += r["wall_s"] or 0.0
        s["cpu_s"] += r["cpu_s"] or 0.0
        s["cost"] += r["cost_usd"] or 0.0
        s["rounds"] += r["rounds"] or 0
        s["tool_calls"] += r["tool_calls"] or 0
        for field in (*STAGE_COUNT_FIELDS, "uncertain_exposure_usd"):
            if r.get(field) is not None:
                s[field] = (s[field] or 0) + r[field]
        for field in STAGE_YIELD_FIELDS:
            if isinstance(r.get(field), bool):
                s[field]["numerator"] += int(r[field])
                s[field]["denominator"] += 1
        source = r.get("execution_source")
        if source is not None:
            s["execution_sources"][source] = s["execution_sources"].get(source, 0) + 1
        if r["ok"] is not None:
            s["terminal"] += 1
        if r["ok"] is False:
            s["fails"] += 1
            kind = r.get("failure_kind")
            if kind:
                s["failure_kinds"][kind] = s["failure_kinds"].get(kind, 0) + 1
    return agg


def format_stage_runs(rows) -> str:
    agg = summarize_stage_runs(rows)
    if not agg:
        return ""
    out = [
        "",
        "  " + "-" * 68,
        "  By stage (wall / CPU / LLM cost / tool rounds, all runs):",
        "    {:<14} {:>4} {:>9} {:>8} {:>9} {:>6} {:>6} {:>4}".format(
            "stage", "n", "wall_s", "cpu_s", "cost", "rounds", "tools", "fail"
        ),
    ]
    for stage, s in sorted(agg.items(), key=lambda kv: -kv[1]["wall_s"]):
        cpu_pct = (s["cpu_s"] / s["wall_s"] * 100.0) if s["wall_s"] else 0.0
        out.append(
            "    {:<14} {:>4} {:>9.1f} {:>8.2f} {:>9.4f} {:>6} {:>6} {:>3}".format(
                str(stage)[:14],
                s["n"],
                s["wall_s"],
                s["cpu_s"],
                s["cost"],
                s["rounds"] or "-",
                s["tool_calls"] or "-",
                s["fails"],
            )
        )
        out.append(
            "      {:<14} cpu/wall {:.0f}%  mean wall {:.1f}s".format(
                "", cpu_pct, (s["wall_s"] / s["n"]) if s["n"] else 0.0
            )
        )
        if s["drafts"] is not None:
            counts = "  ".join(f"{name}={s[name]}" for name in STAGE_COUNT_FIELDS)
            sources = ", ".join(f"{k}={v}" for k, v in sorted(s["execution_sources"].items()))
            out.append(f"      {counts}  ({sources})")
            out.append(
                "      " + "  ".join(
                    f"{name}={s[name]['numerator']}/{s[name]['denominator']}"
                    if s[name]["denominator"] else f"{name}=n/a"
                    for name in STAGE_YIELD_FIELDS
                )
            )
            if s["uncertain_exposure_usd"] is not None:
                out.append(f"      uncertain exposure: ${s['uncertain_exposure_usd']:.6f}")
        kinds = s["failure_kinds"]
        if kinds:
            out.append(
                "      {:<14} failure kinds: {}".format(
                    "", ", ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
                )
            )
    out.append(
        "    note: cpu_s is process-global (RUSAGE_CHILDREN) and reliable "
        "only when designs run serially; wall_s is always accurate."
    )
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Summarize the web server's OpenRouter spend ledger by "
        "run / stage / provider, with cache hit-rate and price-spike flags."
    )
    ap.add_argument(
        "ledger",
        nargs="?",
        default=str(DEFAULT_LEDGER),
        help=f"path to spend_ledger.db (default: {DEFAULT_LEDGER})",
    )
    ap.add_argument(
        "--by",
        choices=["run", "stage", "provider", "all"],
        default="run",
        help="grouping detail (default: run)",
    )
    ap.add_argument(
        "--since",
        metavar="ISO_TS",
        help="only count calls at/after this ISO timestamp (e.g. 2026-06-04)",
    )
    ap.add_argument(
        "--spike-threshold",
        type=float,
        default=DEFAULT_SPIKE_THRESHOLD,
        help="flag calls whose input $/Mtok exceeds this (default 0.50)",
    )
    ap.add_argument("--json", action="store_true", help="emit the summary as JSON")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.ledger):
        print(f"error: ledger not found: {args.ledger}", file=sys.stderr)
        return 2
    rows = load_rows(args.ledger, since=args.since)
    stage_runs = load_stage_runs(args.ledger, since=args.since)
    attempt_rows = load_stage_attempts(args.ledger, since=args.since)
    if not (rows or stage_runs or attempt_rows):
        print("no spend or stage rows found" + (f" since {args.since}" if args.since else ""),
              file=sys.stderr)
        return 0
    summary = summarize(rows, spike_threshold=args.spike_threshold)
    summary["stage_runs"] = summarize_stage_runs(stage_runs)
    stage_attempts = summarize_stage_attempts(attempt_rows)
    summary["stage_attempts"] = stage_attempts
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(format_report(summary, by=args.by))
        extra = format_stage_runs(stage_runs)
        if extra:
            print(extra)
        attempt_report = format_stage_attempts(stage_attempts)
        if attempt_report:
            print(attempt_report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
