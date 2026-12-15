"""Compare sanitized IntentSlot snapshots only after an independently paired milestone.

No model dispatch or brief reconstruction. The input goal must be byte-identical
with one frozen prompt; the report contains identifiers and digests, not prose.
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .electrical_baseline import ROOT, STAGES, compare, controls, digest, inventory
from .electrical_candidate import sha
from .electrical_offline import isolate
from .electrical_pilot import probe_project
from .electrical_qualification import cached_retail


def _bounds(fact):
    # Do not lowercase units: mA and MA are not interchangeable.
    units = {"MHz": ("Hz", 6), "kHz": ("Hz", 3), "mV": ("V", -3), "mA": ("A", -3)}
    unit, exponent = units.get(fact.unit, (fact.unit, 0))
    low = fact.minimum if fact.relation == "range" else fact.value
    high = fact.maximum if fact.relation == "range" else fact.value
    return (
        unit,
        Decimal("-Infinity") if fact.relation == "maximum" else Decimal(str(low)).scaleb(exponent),
        Decimal("Infinity") if fact.relation == "minimum" else Decimal(str(high)).scaleb(exponent),
    )


def _key(fact):
    if fact.kind == "quantitative":
        return fact.kind, fact.quantity.casefold(), _bounds(fact)
    return digest(fact.model_dump(exclude={"original_obligation_id"}, exclude_none=True))


def _conflict(first, second):
    if {first.kind, second.kind} == {"negative", "physical"}:
        positive, negative = (first, second) if first.kind == "physical" else (second, first)
        return positive.component_class == negative.absent_class
    if first.kind != second.kind:
        return False
    # Changed limits are kept separate from contradictions: e.g. >=5 does
    # not contradict >=3. Only disjoint intervals with known units conflict.
    if first.kind != "quantitative" or first.quantity.casefold() != second.quantity.casefold():
        return False
    unit, low, high = _bounds(first)
    other_unit, other_low, other_high = _bounds(second)
    return unit == other_unit and (high < other_low or other_high < low)


def score(reference, observed):
    """Match facts one to one, independent of extraction IDs and ordering."""

    def unmatched(left, right):
        counts = Counter(map(_key, right))
        for fact in left:
            key = _key(fact)
            if counts[key]:
                counts[key] -= 1
            else:
                yield fact

    missing = list(unmatched(reference.obligations, observed.obligations))
    invented = list(unmatched(observed.obligations, reference.obligations))
    conflicts = [
        [a.original_obligation_id, b.original_obligation_id]
        for a in reference.obligations
        for b in invented
        if _conflict(a, b)
    ]
    required = Counter(name.casefold() for name in reference.named_parts)
    extracted = Counter(name.casefold() for name in observed.named_parts)
    return dict(
        missing=[f.original_obligation_id for f in missing],
        invented=[f.original_obligation_id for f in invented],
        contradictions=conflicts,
        missing_named_parts=sum((required - extracted).values()),
        extra_named_parts=sum((extracted - required).values()),
        changed_form_factor=reference.form_factor != observed.form_factor,
    )


def checked_pair(first, second, baseline, stock):
    from kicraft.design.models import ConversationState
    from kicraft.server.electrical_session import graph_digest

    if first.samefile(second):
        raise ValueError("two independent workspaces required")
    reports = [json.loads(path.read_bytes()) for path in (first, second)]
    a, b = reports
    if mismatched := compare(a, b):
        raise ValueError(f"first difference: {mismatched}")
    frozen = list(inventory())
    original = json.loads(baseline.read_bytes())
    expected = controls()
    for report, path in zip(reports, (first, second), strict=True):
        if (
            report["stock"] != stock
            or report["baseline_sha256"] != sha(baseline)
            or report["controls"] != expected
            or expected != original["controls"]
            or report["manifest_sha256"] != sha(ROOT / "manifest.json")
            or report["summary"]["provider_attempts"]
            or report["summary"]["losses"]
        ):
            raise ValueError("incompatible evidence or regression")
        for row, (identity, *_), old in zip(
            report["cases"], frozen, original["cases"], strict=True
        ):
            if (
                any(row[k] != v or old[k] != v for k, v in identity.items())
                or row["provider_attempts"]
                or row["losses"]
            ):
                raise ValueError("case identity or witness changed")
            if row["support"] != "reviewed_feasible":
                continue
            if (
                row["outcome"] != "validated_wiring"
                or row["procurement"] != "verified"
                or row["committed_stages"] != list(STAGES)
                or not row["resumed"]
            ):
                raise ValueError(f"milestone incomplete: {row['slug']}")
            state_path = path.parent / row["slug"] / ".kicraft/state.json"
            state = ConversationState.model_validate_json(state_path.read_bytes())
            if (
                not state.bom
                or not row["graph_sha256"]
                or row["receipt"] != state.electrical_plan
                or graph_digest(state.bom.model_dump()) != row["graph_sha256"]
                or row["receipt"]["graph"] != row["graph_sha256"]
            ):
                raise ValueError(f"saved graph differs: {row['slug']}")
    return {r["brief_sha256"]: r for r in a["cases"]}


def _run(source):
    with TemporaryDirectory() as tmp:
        row = {}
        result = probe_project(source, Path(tmp), row)
        return dict(
            status=result["status"],
            boundary=result.get("last_stage"),
            failure_kind=result.get("failure_kind"),
            graph=row.get("graph_sha256"),
            stages=row["committed_stages"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "baseline", "catalog", "retail", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("saved", type=Path, nargs="+")
    args = parser.parse_args()
    isolate()
    from kicraft.design.models import IntentSlot

    os.environ["KICRAFT_JLCPARTS_DB"] = str(args.catalog.resolve(strict=True))
    os.environ["KICRAFT_LCSC_RETAIL_CACHE"] = str(args.retail.resolve(strict=True))
    stock = [sha(args.catalog), sha(args.retail)]
    pair = checked_pair(args.first, args.second, args.baseline, stock)
    frozen = {f["brief_sha256"]: (brief, req, shape) for f, brief, req, _, shape in inventory()}
    samples = []
    with cached_retail(json.loads(args.retail.read_bytes())):
        for path in args.saved:
            saved = IntentSlot.model_validate_json(path.read_bytes())
            key = hashlib.sha256(saved.goal.encode()).hexdigest()
            if key not in frozen or pair[key]["support"] != "reviewed_feasible":
                raise ValueError("saved input is not an exact supported brief")
            brief, req, shape = frozen[key]
            reference = IntentSlot(
                goal=brief,
                form_factor={"shape": shape} if shape else None,
                **{k: req[k] for k in ("constraints", "obligations", "named_parts")},
            )
            differences = score(reference, saved)
            reviewed = _run(reference)
            if reviewed["graph"] != pair[key]["graph_sha256"]:
                raise ValueError("reviewed control no longer reproduces")
            observed = _run(saved)
            first = (
                "intent"
                if any(differences.values())
                else next(
                    (s for s in STAGES if s not in observed["stages"]),
                    "wiring" if observed["graph"] != reviewed["graph"] else None,
                )
            )
            samples.append(
                dict(
                    brief_sha256=key,
                    saved_sha256=sha(path),
                    score=differences,
                    reviewed=reviewed,
                    observed=observed,
                    first_divergence=first,
                )
            )
    with args.output.open("x") as out:
        json.dump(
            dict(
                samples=samples,
                stock=stock,
                provider_attempts=0,
                reports=[sha(args.first), sha(args.second)],
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
