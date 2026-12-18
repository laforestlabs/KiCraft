"""Run the reviewed passive pilot against an explicit pair of offline inventory files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .electrical_baseline import inventory
from .electrical_offline import isolate
from kicraft.parts_library.lcsc_retail import frozen_observations


from kicraft.design.reviewed_composition import verify_breakout, verify_channel


def probe_project(intent, root, row, *, brief=None):
    """Exercise opt-in session, question, transaction and revalidated resume."""
    from kicraft.design.models import BOM, ConversationState
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.server.electrical_session import CONFIRM, graph_digest
    from kicraft.server.composition import resolve_composition
    from kicraft.server.session import run_session

    path = root / ".kicraft" / "state.json"
    path.parent.mkdir()
    brief = intent.goal if brief is None else brief
    (root / "brief.txt").write_bytes(brief.encode())
    state = ConversationState(intent=intent)
    path.write_text(state.model_dump_json())

    def _no_proposal():
        raise ValueError("unresolved proposal boundary in deterministic qualification")

    def run(answers=None):
        return run_session(
            root, brief, DESIGN_STAGES[1:], answers=answers, auto_default_questions=False,
            client_factory=_no_proposal
        )

    parked = run()
    row["committed_stages"] = []
    if parked["status"] == "failed":
        return parked
    if parked["status"] != "awaiting_input" or not parked["questions"][0]["blocking"]:
        raise RuntimeError("missing operating-point decision")
    saved = path.read_bytes()
    # This is an explicit engineering scenario, not an inferred user answer.
    if parked['questions'][0]['stage'] != 'architecture':
        return parked
    selection = resolve_composition(ConversationState.model_validate_json(saved).intent)
    prompt, profile = selection.question, selection.profile
    row["engineering_profile"] = profile
    question = parked["questions"][0]
    if prompt not in question["text"] or profile not in question["text"] or CONFIRM not in question["options"]:
        raise RuntimeError("operating point not presented for approval")
    result = run([{"text": question["text"], "answer": CONFIRM}])
    if result["status"] != "ok":
        if path.read_bytes() != saved:
            raise RuntimeError("rejected session modified state")
        row["saved_bytes_unchanged"] = True
        return result
    saved = path.read_bytes()
    state = json.loads(saved)
    actual = BOM.model_validate(state["bom"])
    if selection.contracts:
        for contract in selection.contracts:
            contract.verify(actual)
        row["engineering_checks"] = [
            "exact_orders",
            "contact_count",
            "source_load",
            "active_network",
            "ownership",
            "resume",
        ]
    elif selection.passive == "breakout":
        verify_breakout(actual)
        row["engineering_checks"] = [
            "exact_orders",
            "16_distinct_groups",
            "floating_shell",
            "header_pitch",
            "resume",
        ]
    else:
        verify_channel(actual)
        row["engineering_checks"] = [
            "exact_orders",
            "contact_count",
            "source_load",
            "shield_returns",
            "wiper_tie",
            "ownership",
            "resume",
        ]
    receipt = result["receipt"]
    if receipt["graph"] != graph_digest(actual.model_dump()):
        raise RuntimeError("committed wiring diverged from accepted electrical graph")
    resumed = run()
    if resumed.get("receipt") != receipt or resumed["results"] or path.read_bytes() != saved:
        raise RuntimeError("non-idempotent resumed project")
    row.update(
        committed_stages=[s["stage"] for s in result["results"]],
        architecture_committed=True,
        graph_sha256=receipt["graph"],
        receipt=receipt,
        resumed=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--retail", type=Path, required=True)
    args = parser.parse_args()
    isolate()
    os.environ["KICRAFT_JLCPARTS_DB"] = str(args.catalog.resolve(strict=True))
    os.environ["KICRAFT_LCSC_RETAIL_CACHE"] = str(args.retail.resolve(strict=True))
    from kicraft.design.models import IntentSlot

    frozen, brief, facts, _, _ = next(
        row for row in inventory() if row[0]["slug"] == "rc-lowpass-bnc"
    )
    results = []
    with frozen_observations(json.loads(args.retail.read_text())):
        for label, order in [
            ("original", None),
            ("exact_neighbor", "3296W-1-103LF"),
            ("exact_unavailable", "C0805C103J5GACTU"),
            ("incompatible", "3296W-1-104LF"),
        ]:
            intent = IntentSlot(
                goal=brief,
                obligations=facts["obligations"],
                constraints=facts["constraints"],
                named_parts=facts["named_parts"] + ([order] if order else []),
            )
            row = dict(
                case=label,
                extra_order=order,
                provider_attempts=0,
                architecture_committed=False,
                questions=facts["questions"],
            )
            with TemporaryDirectory() as tmp:
                try:
                    assessment = probe_project(intent, Path(tmp), row)
                except ValueError as exc:
                    row.update(
                        outcome="rejected",
                        reason=str(exc).replace(tmp, "<project>"),
                        diagnostic=getattr(exc, "diagnostic", None),
                    )
                else:
                    row.update(
                        outcome=assessment.get("failure_kind") or "validated_wiring",
                        reason=assessment.get("message"),
                        eliminated=assessment.get("eliminations", []),
                    )
            results.append(row)
    with args.output.open("x") as stream:
        json.dump(dict(input=frozen, results=results), stream, indent=2)
    for row in results:
        print(row["case"], row["outcome"], row.get("reason", ""))


if __name__ == "__main__":
    main()
