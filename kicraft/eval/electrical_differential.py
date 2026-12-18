"""Compare BASE's typed control, deployed observations, and candidate offline replay.

Run electrical_baseline from the BASE checkout first. Then run electrical_candidate
and this module from the candidate checkout under an empty HOME. Use the snapshot
paths and observation time recorded by the retained qualification, not today's stock.
No provider stream or clarification answer is synthesized from a committed slot.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .electrical_baseline import ROOT, STAGES, checkout_revision, compare, digest, inventory
from .electrical_candidate import sha, witness_passed
from .electrical_interpretation import score
from .electrical_offline import OfflineViolation, isolate

BASE = "50caa9de4abebd2da980272676d6f556f3cc3761"
DEPLOYED = "c2e405086a95fab533b997b1b47855391628bda1"
SETTINGS = {"network": "seccomp-deny", "provider": "forbidden", "retries": 0}


class RetainedEvidence:
    """Read only files enumerated by the custody manifest and verify their bytes."""

    def __init__(self, root, integrity):
        self.root = root.resolve(strict=True)
        self.hashes = {}
        for line in integrity.read_text().splitlines():
            value, name = line.split(maxsplit=1)
            name = Path(name)
            if (not re.fullmatch(r"[0-9a-f]{64}", value) or name.is_absolute()
                    or ".." in name.parts or name in self.hashes):
                raise ValueError("invalid retained integrity manifest")
            self.hashes[name] = value

    def _resolve(self, name):
        name = Path(name)
        path = (self.root / name).resolve(strict=True)
        if name not in self.hashes or not path.is_relative_to(self.root):
            raise ValueError(f"unbound retained artifact: {name}")
        return path, self.hashes[name]

    @staticmethod
    def _verify(name, actual, expected):
        if actual != expected:
            raise ValueError(f"altered retained artifact: {name}")

    def path(self, name):
        path, expected = self._resolve(name)
        self._verify(name, sha(path), expected)
        return path

    def bytes(self, name):
        path, expected = self._resolve(name)
        data = path.read_bytes()
        self._verify(name, hashlib.sha256(data).hexdigest(), expected)
        return data

    def json(self, name):
        return json.loads(self.bytes(name))


def _case_key(row):
    return row["index"], row["slug"]


def _binding(identity, brief, campaign_case, execution, run, saved_brief):
    expected = "sha256:" + digest(brief)
    if (
        any(_case_key(row) != _case_key(identity) for row in (campaign_case, execution, run))
        or hashlib.sha256(saved_brief).hexdigest() != identity["brief_sha256"]
        or saved_brief != brief.encode("utf-8")
        or campaign_case["brief_hash"] != expected
        or execution["execution_brief"] != brief
        or execution["original_brief_hash"] != expected
        or execution["execution_brief_hash"] != expected
        or execution["consent"] != []
        or run["original_brief_hash"] != expected
        or run["execution_brief_hash"] != expected
    ):
        raise ValueError(f"retained brief binding differs: {identity['slug']}")


def _stages(state):
    stamps = state.get("stage_status") or {}
    return {
        stage: {
            "committed": bool(state.get("wiring_complete") if stage == "wiring" else state.get(stage)),
            "status_ok": stamps.get(stage, {}).get("ok"),
            "source": stamps.get(stage, {}).get("execution_source"),
            "saved_fingerprint": digest(state["bom" if stage == "wiring" else stage])
            if (state.get("wiring_complete") if stage == "wiring" else state.get(stage)) else None,
        }
        for stage in STAGES
    }


def _questions(questions):
    return [
        dict(stage=q.get("stage"), blocking=q.get("blocking"), material=q.get("material"),
             answered=q.get("answer") is not None, fingerprint=digest(q))
        for q in questions
    ]


def _units(data, stage):
    planned = {unit["unit_id"]: unit for unit in data["work_units"]}
    if (data["stage"] != stage or len(planned) != len(data["work_units"])
            or any(unit["stage"] != stage for unit in planned.values())
            or not data["candidates"].keys() <= planned.keys()):
        raise ValueError(f"invalid retained {stage} work-unit snapshot")
    return [
        dict(id=unit_id, requirements=unit["requirement_ids"],
             planned_source=unit["planned_resolution_source"],
             accepted_fingerprint=digest(data["candidates"][unit_id])
             if unit_id in data["candidates"] else None)
        for unit_id, unit in planned.items()
    ]


def _deployed(evidence, root, state, run):
    graph = None
    if state.get("wiring_complete"):
        from kicraft.server.electrical_session import graph_digest

        graph = graph_digest(state["bom"])
    events_path = root / "events.jsonl"
    events = [json.loads(line) for line in evidence.bytes(events_path).splitlines()]
    stages = _stages(state)
    questions = _questions(state.get("open_questions") or [])
    if run["design_status"] == "parked" and not any(
        q["material"] and not q["answered"] for q in questions
    ):
        raise ValueError(f"missing material park: {run['slug']}")
    drafts = {}
    for stage in ("bom", "wiring"):
        name = root / f".kicraft/drafts/{stage}-units.json"
        if name in evidence.hashes:
            drafts[stage] = _units(evidence.json(name), stage)
    if run["design_committed"] != all(s["committed"] for s in stages.values()):
        raise ValueError(f"retained state disagrees with commit status: {run['slug']}")
    return dict(
        status=run["design_status"], boundary=run["failed_stage"],
        failure=run["design_failure_kind"], failure_codes=run["failure_codes"],
        terminal_diagnostic=(run.get("terminal_diagnostic") or {}).get("code"),
        stages=stages, parks=questions, park_rounds=run["park_rounds"], units=drafts,
        stage_events=[dict(stage=e.get("stage"), ok=e.get("ok"), source=e.get("execution_source"),
                           failure=e.get("failure_kind"))
                      for e in events if e["kind"] == "stage_done"],
        unit_events=[dict(kind=e["kind"], stage=e.get("stage"), unit=e.get("unit_id"),
                          source=e.get("source"), attempt=e.get("provider_attempt"),
                          aggregate_round=e.get("aggregate_round"))
                     for e in events if e["kind"] in {"work_unit_plan", "work_unit_done"}],
        decoded_count=sum(e["kind"] == "candidate_decoded" for e in events),
        raw_provider_responses="unavailable",
        saved_graph=graph,
        historical_delivery=run["delivery_status"],
        events_sha256=evidence.hashes[events_path],
    )


class _UnretainedProvider(OfflineViolation):
    """Candidate needs a model at a boundary for which no response is retained."""


def _replay(brief, saved):
    if not saved.get("intent"):
        return dict(status="unavailable", boundary="intent", failure="no_committed_intent")

    from kicraft.design.models import ConversationState
    from kicraft.server.session import run_session
    from kicraft.server.electrical_session import graph_digest

    def stop():
        raise _UnretainedProvider("no retained provider response")

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / ".kicraft/state.json"
        path.parent.mkdir()
        (root / "brief.txt").write_bytes(brief.encode("utf-8"))
        # Persist exactly the saved interpretation, not downstream proposals tied
        # to a different stage plan. Questions from later stages are observations.
        state = ConversationState(intent=saved["intent"]).model_dump(mode="json")
        if stamp := (saved.get("stage_status") or {}).get("intent"):
            state["stage_status"] = {"intent": stamp}
        path.write_text(json.dumps(state))
        try:
            result = run_session(root, brief, STAGES[1:], auto_default_questions=False,
                                 client_factory=stop)
        except _UnretainedProvider:
            result = {"status": "unavailable", "failure_kind": "unretained_provider_response"}
        state = json.loads(path.read_bytes())
    stages = _stages(state)
    return dict(
        status=result["status"], boundary=result.get("last_stage"), failure=result.get("failure_kind"),
        stages=stages,
        first_uncommitted_milestone=next((s for s in STAGES if not stages[s]["committed"]), None),
        parks=_questions(result.get("questions") or state.get("open_questions") or []),
        graph=graph_digest(state["bom"]) if state.get("wiring_complete") else None,
    )


def _base_failures(evidence, logs):
    groups = []
    for name in logs:
        failed = re.findall(r"^FAILED (tests/\S+)", evidence.bytes(name).decode(), flags=re.MULTILINE)
        groups.append(dict(log=name, sha256=evidence.hashes[Path(name)], failures=failed))
    tests = [test for group in groups for test in group["failures"]]
    if len(tests) != 5 or len(set(tests)) != 5:
        raise ValueError("expected five distinct retained BASE test failures")
    return groups


def differential(args, evidence):
    from kicraft.design.models import IntentSlot
    from .self_eval import _source_fingerprint

    catalog, retail = (evidence.path(args.stock / name) for name in ("db.sqlite3", "all.json"))
    stock = [sha(catalog), sha(retail)]
    authority = evidence.json(args.proof / "authority.json")
    observed_at = authority["checked"]
    if not math.isfinite(observed_at) or observed_at <= 0:
        raise ValueError("invalid frozen inventory observation time")
    os.environ.update(KICRAFT_JLCPARTS_DB=str(catalog), KICRAFT_LCSC_RETAIL_CACHE=str(retail),
                      KICRAFT_INVENTORY_AS_OF=str(observed_at))
    manifest = evidence.json(args.canary / "campaign_manifest.json")["immutable"]
    summary = evidence.json(args.canary / "summary.json")
    prior_path = args.proof / "a/report.json"
    replicate_path = args.proof / "b/report.json"
    prior = evidence.json(prior_path)
    replicate = evidence.json(replicate_path)
    base, candidate = (json.loads(path.read_bytes()) for path in (args.baseline, args.candidate))
    revision, fingerprint = checkout_revision(), _source_fingerprint()
    source = manifest["source_fingerprint"]
    frozen = sha(ROOT / "manifest.json")
    checks = {
        "BASE revision": base["source_revision"] == BASE and candidate["baseline_source_revision"] == BASE,
        "deployed campaign revision": manifest["code_revision"] == DEPLOYED and re.fullmatch(r"sha256:[0-9a-f]{64}", source),
        "deployed campaign source": summary["source_unchanged"]
        and summary["source_fingerprint_start"] == summary["source_fingerprint_end"] == source,
        "candidate revision": candidate["source_revision"] == revision
        and candidate["source_fingerprint"] == fingerprint != "unknown",
        "frozen corpus": all(r["manifest_sha256"] == frozen for r in (base, candidate, prior, replicate)),
        "paired retained qualification": compare(prior, replicate) is None,
        "BASE report": candidate["baseline_sha256"] == sha(args.baseline),
        "offline settings": candidate["settings"] == base["settings"] == SETTINGS,
        "inventory snapshot": candidate["stock"] == prior["stock"] == replicate["stock"] == stock,
        "inventory observation time": candidate.get("inventory_as_of") == observed_at,
    }
    if mismatches := [check for check, passed in checks.items() if not passed]:
        raise ValueError("unpaired retained evidence: " + ", ".join(mismatches))
    logs = _base_failures(evidence, args.base_log)
    rows = []
    for case, original, execution, run, b, d, c in zip(
        inventory(), manifest["corpus"], manifest["execution_corpus"], summary["runs"],
        base["cases"], prior["cases"], candidate["cases"], strict=True,
    ):
        ident, brief, fixture, _, shape = case
        slug = ident["slug"]
        if any(any(r.get(key) != value for key, value in ident.items()) for r in (b, d, c)):
            raise ValueError(f"unpaired fixture: {slug}")
        root = args.canary / f"run_{ident['index']:02d}_{slug}"
        _binding(ident, brief, original, execution, run, evidence.bytes(root / "brief.txt"))
        state_rel = root / ".kicraft/state.json"
        state = evidence.json(state_rel)
        interpretation = None
        if state.get("intent"):
            reference = IntentSlot(goal=brief, form_factor={"shape": shape} if shape else None,
                                   **{key: fixture[key] for key in ("constraints", "named_parts", "obligations")})
            interpretation = score(reference, IntentSlot.model_validate(state["intent"]))
        typed = None
        if ident["support"] == "reviewed_feasible":
            deployed_state = args.proof / "a" / slug / ".kicraft/state.json"
            candidate_state = args.candidate.parent / slug / ".kicraft/state.json"
            deployed_replicate = args.proof / "b" / slug / ".kicraft/state.json"
            prior_witness = (
                witness_passed(d, evidence.path(deployed_state), brief)
                and witness_passed(d, evidence.path(deployed_replicate), brief)
            )
            candidate_witness = (
                witness_passed(c, candidate_state, brief)
                and (candidate_state.parents[1] / "brief.txt").read_bytes() == brief.encode("utf-8")
            )
            hold = authority["holds"].get(slug)
            hold_preserved = hold is None or hold in (c.get("receipt") or {}).get("holds", ())
            typed = dict(
                retained_pass=prior_witness, candidate_pass=candidate_witness,
                graph_unchanged=d["graph_sha256"] == c["graph_sha256"],
                lost_checks=sorted(set(d["engineering_checks"]) - set(c.get("engineering_checks", ()))),
                physical_hold=hold, hold_preserved=hold_preserved,
                native_build="not_retested", product_success="not_observed", consent="scenario_only",
            )
        deployed = _deployed(evidence, root, state, run)
        replay = _replay(brief, state)
        d_stages = {s for s, result in deployed["stages"].items() if result["committed"]}
        c_stages = {s for s, result in replay.get("stages", {}).items() if result["committed"]}
        rows.append(dict(
            ident, B=dict(typed_control={key: b[key] for key in ("outcome", "boundary", "stages", "provider_attempts")},
                          original_provider_responses="unavailable"),
            D=deployed, C=replay, typed_witness=typed, interpretation=interpretation,
            committed_stage_differences=dict(
                newly_observed=[s for s in STAGES if s in c_stages - d_stages],
                not_reproduced=[s for s in STAGES if s in d_stages - c_stages],
            ),
            deployed_state_sha256=evidence.hashes[state_rel],
        ))
    if (checkout_revision(), _source_fingerprint()) != (revision, fingerprint):
        raise ValueError("candidate source changed during replay")
    witnesses = [r["typed_witness"] for r in rows if r["typed_witness"] is not None]
    passed = sum(
        w["retained_pass"] and w["candidate_pass"] and not w["lost_checks"] and w["hold_preserved"]
        for w in witnesses
    )
    return dict(
        revisions={"B": BASE, "D": DEPLOYED, "C": revision, "C_fingerprint": fingerprint,
                   "D_fingerprint": source, "prior_typed_report_claimed_revision": prior["source_revision"]},
        inventory=dict(sha256=stock, observed_at=observed_at, catalog_mtime=catalog.stat().st_mtime,
                       current_freshness="not_tested"),
        input_hashes=dict(corpus=frozen, custody_manifest=sha(args.integrity), baseline=sha(args.baseline),
                          candidate=sha(args.candidate),
                          prior_typed=[evidence.hashes[path] for path in (prior_path, replicate_path)]),
        preserved_base_failures=logs, settings=SETTINGS, provider_attempts=0, cases=rows,
        summary=dict(briefs=len(rows), typed_required=len(witnesses), typed_passed=passed,
                     typed_graph_changes=sum(not w["graph_unchanged"] for w in witnesses),
                     fabrication_holds_lost=sum(not w["hold_preserved"] for w in witnesses),
                     deployed=Counter(r["D"]["status"] for r in rows),
                     candidate_replay=Counter(r["C"]["status"] for r in rows)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "integrity", "baseline", "candidate", "output", "canary", "proof", "stock"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--base-log", action="append", required=True, help="paths relative to --evidence")
    args = parser.parse_args()
    isolate()
    report = differential(args, RetainedEvidence(args.evidence, args.integrity))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report["summary"], sort_keys=True))
    if report["summary"]["typed_passed"] != 18 or report["summary"]["typed_required"] != 18:
        raise SystemExit("incomplete typed qualification; see differential report")


if __name__ == "__main__":
    main()
