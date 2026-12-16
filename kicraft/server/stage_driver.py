"""Command-line interface for design sessions and isolated diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from kicraft.build_outcome import REVIEW_REQUIRED_RC
from kicraft.design.stage_state import DESIGN_STAGES, stage_done
from kicraft.fsutil import atomic_write_text

from .session import read_state, run_session
from .stage_meter import StageMeterSnapshot
from .stage_pipeline import assumption_review, drive_replay, make_budget_client, run_pipeline
from .storage import _state_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="kicraft.stage_driver",
        description="Drive KiCraft design stages through the capped gateway.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run", help="drive the LLM design stages (optionally + build) from a brief"
    )
    p_run.add_argument("--brief", required=True, help="the user's project description")
    p_run.add_argument("--workspace", required=True, help="project dir (holds .kicraft/state.json)")
    p_run.add_argument(
        "--stages", default=",".join(DESIGN_STAGES), help="comma-separated stages in order"
    )
    p_run.add_argument("--max-tokens", type=int, default=4096)
    p_run.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="self-correction attempts per stage after a rejected commit",
    )
    p_run.add_argument(
        "--budget", type=float, default=0.25, help="per-run USD cap on LLM spend (default $0.25)"
    )
    p_run.add_argument(
        "--no-build",
        action="store_true",
        help="stop after the LLM stages (skip the deterministic build)",
    )
    p_run.add_argument("--quality", choices=["fast", "draft", "good", "best"], default="good")
    p_run.set_defaults(func=_cmd_run)

    p_replay = sub.add_parser(
        "replay", help="re-run ONE LLM stage from a frozen, committed state.json"
    )
    p_replay.add_argument("--state", required=True, help="path to a committed state.json")
    p_replay.add_argument(
        "--stage", required=True, choices=DESIGN_STAGES, help="milestone to replay"
    )
    p_replay.add_argument("--max-retries", type=int, default=2)
    p_replay.add_argument("--budget", type=float, default=0.25)
    p_replay.add_argument(
        "--trace-jsonl",
        help="write sanitized normalized provider attempts and commit results as JSONL",
    )
    p_replay.set_defaults(func=_cmd_replay)

    p_draft = sub.add_parser(
        "debug-draft", help="inspect one design milestone against a private workspace copy"
    )
    p_draft.add_argument("--workspace", required=True)
    p_draft.add_argument("--stage", required=True, choices=DESIGN_STAGES)
    p_draft.add_argument("--brief-file", required=True)
    p_draft.add_argument("--instruction-file")
    p_draft.add_argument("--answers-file")
    p_draft.add_argument("--budget", type=float, default=0.25)
    p_draft.add_argument("--max-tokens", type=int, default=4096)
    p_draft.add_argument("--max-retries", type=int, default=2)
    p_draft.set_defaults(func=_cmd_debug_draft)

    for parser in (p_run, p_replay, p_draft):
        parser.add_argument(
            "--auto-default-questions",
            action="store_true",
            default=None,
            help="allow bounded design defaults, not missing facts, stock exceptions or manufacture",
        )

    args = ap.parse_args(argv)
    return args.func(args)


def _cmd_run(args) -> int:
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in DESIGN_STAGES]
    if not stages or bad:
        print(f"expected one or more supported stages: {list(DESIGN_STAGES)}; got {stages}",
              file=sys.stderr)
        return 2
    print(f"driving {stages} (LLM budget ${args.budget:.2f}) for: {args.brief!r}\n")
    out = run_pipeline(
        args.brief,
        Path(args.workspace),
        stages=stages,
        budget_usd=args.budget,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        build=not args.no_build,
        quality=args.quality,
        on_stage=_print_stage,
        auto_default_questions=args.auto_default_questions,
    )
    _print_session_outcome(out, automatic=args.auto_default_questions)
    build_rc = out["build_rc"]
    build_incomplete = build_rc is not None and build_rc != 0
    if args.auto_default_questions and build_incomplete:
        recovery = out["build_recovery"]
        if build_rc == REVIEW_REQUIRED_RC:
            print("\nBuild requires review; not ready for manufacture.")
        else:
            print(f"\nBuild recovery: {recovery['status']}")
            _print_failure(recovery)
    print(f"\ncommitted stages: {'all' if out['all_committed'] else 'partial/failed'}")
    print(f"build rc: {build_rc if build_rc is not None else 'skipped'}")
    guard = out.get("guard")
    if guard:
        print(
            f"total spent: ${guard['spent_total_usd']:.6f}  "
            f"(today remaining ${guard['daily_remaining_usd']:.4f})"
        )
    else:
        print("total spent: unavailable")
    print(f"state: {out['state_path']}")
    return int(not out["all_committed"] or bool(args.auto_default_questions and build_incomplete))


def _print_stage(result: dict) -> None:
    cost = result.get("cost_usd")
    cstr = f"${cost:.6f}" if isinstance(cost, (int, float)) else "n/a"
    tag = "ok  " if result.get("commit_ok") else "park" if result.get("needs_input") else "FAIL"
    if result.get("drafts") is not None:
        usage = (
            f"{result.get('execution_source')} drafts={result['drafts']} "
            f"repairs={result.get('repair_attempts')} audits={result.get('audit_calls')} "
            f"reconciliations={result.get('reconciliation_calls')}"
        )
    else:
        usage = f"legacy attempts={result['attempts']}" if result.get("attempts") is not None else ""
    extra = "".join(
        f" {label}={result[key]}" for key, label in (("rounds", "rounds"), ("tool_calls", "tools"))
        if result.get(key) is not None
    )
    line = f"  [{tag}] {result['stage']:<16} cost={cstr}{'  ' + usage if usage else ''}{extra}"
    if not result.get("commit_ok") and (error := result.get("error") or result.get("commit")):
        line += f"\n         -> {error}"
    if not result.get("commit_ok") and result.get("reply_head"):
        line += f"\n         reply_head: {result['reply_head']!r}"
    print(line)


def _print_questions(questions, *, automatic: bool = False) -> None:
    if automatic:
        print("\nCannot proceed automatically; an explicit answer is required:")
    else:
        print("\nparked on a question for the user:")
    for question in questions or ():
        print(f"  Q: {question.get('text')}")
        for option in question.get("options") or ():
            print(f"     - {option}")


def _print_failure(out: dict) -> None:
    if kind := out.get("failure_kind"):
        stage = out.get("last_stage")
        print(f"\nFailure{' at ' + stage if stage else ''}: {kind}")
    if message := out.get("message"):
        print(f"\n{message}")
    if action := out.get("retry_action"):
        print(f"Next action: {action.replace('_', ' ')}.")
    if questions := out.get("questions"):
        _print_questions(questions, automatic=True)


def _print_session_outcome(out: dict, *, automatic: bool | None) -> None:
    if automatic:
        if assumptions := out.get("assumptions"):
            print("\nDesign assumptions to review:")
            for assumption in assumptions:
                print(f"  - {assumption}")
        if decisions := out.get("autonomous_decisions"):
            print("\nAutomatically selected operating decisions to review:")
            for decision in decisions:
                print(f"  - {decision['id']}: {decision['answer']}")
                print(f"    Rationale: {decision['rationale']}")
                print(f"    Implications: {decision['implications']}")
        if out.get("status") in ("failed", "awaiting_input"):
            _print_failure(out)
    elif out.get("status") == "awaiting_input":
        _print_questions(out.get("questions"))
    elif out.get("status") == "failed" and out.get("message"):
        print(f"\n{out['message']}")


class _JsonlAttemptTrace:
    """Synchronous sanitized replay trace; each call is durable before returning."""

    def __init__(self, path: str):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")

    def __call__(self, record: dict) -> None:
        self._file.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _cmd_replay(args) -> int:
    print(f"replaying stage {args.stage!r} from {args.state!r} (LLM budget ${args.budget:.2f})\n")
    trace = None
    try:
        trace = _JsonlAttemptTrace(args.trace_jsonl) if args.trace_jsonl else None
        out = drive_replay(
            args.state,
            args.stage,
            budget_usd=args.budget,
            max_retries=args.max_retries,
            attempt_observer=trace,
            on_stage=_print_stage,
            auto_default_questions=args.auto_default_questions,
        )
    except OSError as exc:
        print(f"could not write replay trace: {exc}", file=sys.stderr)
        return 2
    finally:
        if trace is not None:
            trace.close()
    if "error" in out:
        print(f"replay failed: {out['error']}", file=sys.stderr)
        if trace is not None:
            print(f"trace: {trace.path}")
        return 2
    _print_session_outcome(out, automatic=args.auto_default_questions)
    if out.get("brief_source") == "intent.goal":
        print("Original brief unavailable; replay used the recorded intent goal.")
    print(f"\nworkspace: {out['workspace']}  (source state untouched)")
    print(f"state: {out['state_path']}")
    if trace is not None:
        print(f"trace: {trace.path}")
    return 0 if out["all_committed"] else 1


def _read_optional_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _debug_artifact_path(workspace: Path, stage: str) -> Path:
    return workspace / ".kicraft" / "debug" / f"{stage}.json"


def _write_debug_artifact(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(artifact, indent=2) + "\n")


def _read_text_file(path: str, label: str) -> str:
    try:
        return Path(path).read_bytes().decode("utf-8")
    except OSError as exc:
        raise ValueError(f"could not read {label} {path}: {exc}") from exc


def _read_answers_file(path: str | None) -> list[dict]:
    if path is None:
        return []
    text = _read_text_file(path, "answers-file")
    try:
        answers = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"answers-file must contain valid JSON: {exc}") from exc
    if not isinstance(answers, list) or any(
        not isinstance(answer, dict)
        or set(answer) != {"text", "answer"}
        or not isinstance(answer["text"], str)
        or not isinstance(answer["answer"], str)
        for answer in answers
    ):
        raise ValueError("answers-file must be a JSON list of {text, answer} string objects")
    return answers


def _cmd_debug_draft(args) -> int:
    try:
        if args.budget <= 0:
            raise ValueError("--budget must be greater than zero")
        if args.max_tokens <= 0:
            raise ValueError("--max-tokens must be greater than zero")
        if args.max_retries < 0:
            raise ValueError("--max-retries must be nonnegative")
        workspace = Path(args.workspace).resolve()
        basis = _read_optional_bytes(_state_path(workspace))
        bound = _read_optional_bytes(workspace / "brief.txt")
        basis_sha256 = hashlib.sha256(basis).hexdigest() if basis is not None else "absent"
        brief = _read_text_file(args.brief_file, "brief-file")
        instruction = (
            _read_text_file(args.instruction_file, "instruction-file")
            if args.instruction_file
            else None
        )
        answers = _read_answers_file(args.answers_file)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"could not read workspace snapshot: {exc}", file=sys.stderr)
        return 2

    events: list[dict] = []
    review = {}
    try:
        with TemporaryDirectory(prefix="kc-debug-") as tmp:
            shadow = Path(tmp)
            if basis is not None:
                state_path = _state_path(shadow)
                state_path.parent.mkdir()
                state_path.write_bytes(basis)
            if bound is not None:
                (shadow / "brief.txt").write_bytes(bound)
            outcome = run_session(
                shadow,
                brief,
                [args.stage],
                client_factory=lambda: make_budget_client(args.budget),
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
                progress=events.append,
                answers=answers or None,
                instruction=instruction,
                review_before_commit=True,
                auto_default_questions=args.auto_default_questions,
            )
            result = next(
                (row for row in reversed(outcome["results"]) if row["stage"] == args.stage),
                {"stage": args.stage, "commit_ok": False},
            )
            if outcome["status"] == "ok" or args.auto_default_questions:
                state = read_state(shadow)
            if outcome["status"] == "ok":
                slot = state.get(args.stage)
                if args.stage == "wiring" and (bom := state.get("bom")):
                    slot = {key: bom.get(key, []) for key in ("connections", "no_connect_pins")}
                if slot is not None and stage_done(args.stage, state):
                    status = (state.get("stage_status") or {}).get(args.stage, {})
                    result = {**status, **result, "commit_ok": True, "slot": slot}
            if args.auto_default_questions:
                review = assumption_review(
                    state, intent_draft=result.get("slot") if args.stage == "intent" else None,
                )
        if outcome["status"] == "awaiting_input":
            result = {**result, "needs_input": True, "questions": outcome["questions"]}
        elif outcome["status"] == "failed" and outcome.get("message"):
            result = {**result, "error": outcome["message"]}
        if args.auto_default_questions:
            for key in ("failure_kind", "retry_action"):
                if outcome.get(key):
                    result[key] = outcome[key]
    except Exception as exc:  # provider/config/runtime failures become durable evidence
        usage = next((event for event in reversed(events) if event.get("kind") == "stage_usage"), {})
        result = {
            "stage": args.stage,
            "commit_ok": False,
            **{key: usage[key] for key in StageMeterSnapshot.__annotations__ if key in usage},
            "error": f"{type(exc).__name__}: {exc}",
        }

    if result.get("needs_input"):
        status = "needs_input"
    elif result.get("needs_review"):
        status = "needs_review"
    elif result.get("commit_ok") and not result.get("error"):
        status = "validated_snapshot"
    else:
        status = "failed"
    artifact_path = _debug_artifact_path(workspace, args.stage)
    artifact = {
        "version": 1,
        "status": status,
        "stage": args.stage,
        "basis_sha256": basis_sha256,
        "brief": brief,
        "instruction": instruction,
        "answers": answers,
        "result": result,
        "events": events,
        **review,
    }
    try:
        _write_debug_artifact(artifact_path, artifact)
    except OSError as exc:
        print(f"could not write debug artifact: {exc}", file=sys.stderr)
        return 2

    summary = {
        "artifact": str(artifact_path),
        "status": status,
        "stage": args.stage,
        "cost_usd": result.get("cost_usd", 0.0),
        "attempts": result.get("attempts", 0),
        "question_count": len(result.get("questions") or []),
        "diagnostic_count": len(result.get("diagnostics") or []),
        **review,
    }
    if args.auto_default_questions:
        summary.update({key: result[key] for key in ("error", "failure_kind", "retry_action")
                        if result.get(key)})
    print(json.dumps(summary, separators=(",", ":")))
    return int(status == "failed" or bool(args.auto_default_questions and status == "needs_input"))


if __name__ == "__main__":
    sys.exit(main())
