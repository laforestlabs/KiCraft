"""Run the reviewed passive pilot against an explicit pair of offline inventory files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .electrical_baseline import inventory
from .electrical_offline import isolate
from .electrical_qualification import cached_retail


def verify_channel(bom):
    """Check actual paths without relying on net labels, refs, or the lowerer pin list."""
    from collections import Counter

    counts = Counter(p.mpn for p in bom.parts)
    if (
        counts.pop("KH-BNC50-3511", 0) != 2
        or counts.pop("3296W-1-103LF", 0) != 1
        or counts not in ({"C0805C103J5GACTU": 1}, {"C2012C0G1H103JT000N": 1})
        or bom.no_connect_pins
    ):
        raise ValueError("passive channel component count or identity changed")
    owners = {p.ref: (p.lowering_requirement_id, p.lowering_role) for p in bom.parts}
    members = {}
    sheets = {p.ref: p.sheet for p in bom.parts}
    for net in bom.connections:
        for p in net.endpoints:
            if sheets[p.ref] != net.sheet:
                raise ValueError("endpoint assigned to the wrong sheet")
            members.setdefault(net.net_name, []).append((*owners[p.ref], p.pin))
    actual = {frozenset(group) for group in members.values()}
    expected = {
        frozenset({("inlet", "bnc", "1"), ("filter", "trim_pot", "1")}),
        frozenset(
            {
                ("outlet", "bnc", "1"),
                ("filter", "trim_pot", "2"),
                ("filter", "trim_pot", "3"),
                ("filter", "capacitor", "1"),
            }
        ),
        frozenset(
            {
                ("filter", "capacitor", "2"),
                *((side, "bnc", pin) for side in ("inlet", "outlet") for pin in ("2", "3", "4")),
            }
        ),
    }
    if actual != expected or sum(map(len, members.values())) != 13:
        raise ValueError("incorrect signal path, wiper tie or shield return")
    locked = {(p.ref, p.pin, p.net) for p in bom.lowerer_ownership}
    connected = {(p.ref, p.pin, net.net_name) for net in bom.connections for p in net.endpoints}
    if locked != connected or len(locked) != 13:
        raise ValueError("canonical owner and connected endpoints differ")


def verify_breakout(bom):
    """Amphenol drawing 12401610 rev C, page 1; do not trust signal names."""
    receptacles = [p for p in bom.parts if p.mpn == "12401610E4#2A"]
    headers = {
        p.ref
        for p in bom.parts
        if p.mpn.upper() == "B-2100S04P-A110"
        and p.footprint == "Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical"
    }
    if len(receptacles) != 1 or len(headers) != 4 or len(bom.parts) != 5:
        raise ValueError("incorrect connector inventory")
    jack = receptacles[0].ref
    groups = [
        "A1 A12 B1 B12",
        "A4 A9 B4 B9",
        "A5",
        "B5",
        "A8",
        "B8",
        "A6 B6",
        "A7 B7",
        "A2",
        "A3",
        "B11",
        "B10",
        "B2",
        "B3",
        "A11",
        "A10",
    ]
    nets = {(p.ref, p.pin): n.net_name for n in bom.connections for p in n.endpoints}
    pads = {(ref, str(i)) for ref in headers for i in range(1, 5)}
    if len(nets) != 40 or {(p.ref, p.pin) for p in bom.no_connect_pins} != {(jack, "S1")}:
        raise ValueError("missing contacts or unreviewed shell connection")
    seen = set()
    for group in groups:
        values = {nets.get((jack, p)) for p in group.split()}
        if (
            len(values) != 1
            or None in values
            or seen & values
            or sum(nets.get(p) in values for p in pads) != 1
        ):
            raise ValueError("missing, shorted or duplicated Type-C group")
        seen.update(values)


def probe_project(intent, root, row):
    """Exercise opt-in session, question, transaction and revalidated resume."""
    from kicraft.design.models import BOM, ConversationState
    from kicraft.design.stage_state import DESIGN_STAGES
    from kicraft.server.electrical_session import CONFIRM, operating_point, graph_digest
    from kicraft.server.reviewed_filter import active_capability, is_breakout, prepare_reviewed
    from kicraft.server.session import run_session

    path = root / ".kicraft" / "state.json"
    path.parent.mkdir()
    state = ConversationState(intent=intent)
    try:
        prepare_reviewed(intent)
    except ValueError:
        # Explicit negative probes must stop at the compiler boundary, never
        # request an experimental model design for an unsupported interpretation.
        state.electrical_plan = {}
    path.write_text(state.model_dump_json())

    def run(answers=None):
        return run_session(
            root, intent.goal, DESIGN_STAGES[1:], answers=answers, auto_default_questions=True
        )

    parked = run()
    row["committed_stages"] = []
    if parked["status"] == "failed":
        return parked
    if parked["status"] != "awaiting_input" or not parked["questions"][0]["blocking"]:
        raise RuntimeError("missing operating-point decision")
    saved = path.read_bytes()
    # This is an explicit engineering scenario, not an inferred user answer.
    prompt, profile = operating_point(intent)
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
    if capability := active_capability(intent):
        capability.verify(actual)
        row["engineering_checks"] = [
            "exact_orders",
            "contact_count",
            "source_load",
            "active_network",
            "ownership",
            "resume",
        ]
    elif is_breakout(intent):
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
    with cached_retail(json.loads(args.retail.read_text())):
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
