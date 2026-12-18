"""Compare sanitized IntentSlot snapshots only after an independently paired milestone.

No model dispatch or brief reconstruction. The saved project's brief.txt must
match one frozen prompt. IntentSlot.goal may be a paraphrase.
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
from .electrical_candidate import sha, witness_passed
from .electrical_offline import isolate
from .electrical_pilot import probe_project
from kicraft.parts_library.inventory import AS_OF_ENV, observation_time
from kicraft.parts_library.lcsc_retail import frozen_observations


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
    reference_constraints = Counter(" ".join(item.split()).casefold() for item in reference.constraints)
    observed_constraints = Counter(" ".join(item.split()).casefold() for item in observed.constraints)
    return dict(
        missing=[f.original_obligation_id for f in missing],
        invented=[f.original_obligation_id for f in invented],
        contradictions=conflicts,
        missing_named_parts=sum((required - extracted).values()),
        extra_named_parts=sum((extracted - required).values()),
        unmatched_reviewed_constraints=sum((reference_constraints - observed_constraints).values()),
        unmatched_saved_constraints=sum((observed_constraints - reference_constraints).values()),
        changed_form_factor=reference.form_factor != observed.form_factor,
    )


def checked_pair(first, second, baseline, stock):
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
        for row, (identity, brief, *_), old in zip(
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
            state_path = path.parent / row["slug"] / ".kicraft/state.json"
            if not witness_passed(row, state_path, brief):
                raise ValueError(f"milestone incomplete: {row['slug']}")
    return {r["brief_sha256"]: r for r in a["cases"]}


def _run(source, brief):
    with TemporaryDirectory() as tmp:
        row = {}
        result = probe_project(source, Path(tmp), row, brief=brief)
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
    parser.add_argument("--as-of", type=float, help="original Unix observation time of archived stock")
    parser.add_argument("saved", type=Path, nargs="+", help="saved project directories")
    args = parser.parse_args()
    isolate()
    from kicraft.design.models import IntentSlot

    os.environ["KICRAFT_JLCPARTS_DB"] = str(args.catalog.resolve(strict=True))
    os.environ["KICRAFT_LCSC_RETAIL_CACHE"] = str(args.retail.resolve(strict=True))
    if args.as_of is not None:
        os.environ[AS_OF_ENV] = str(args.as_of)
    stock = [sha(args.catalog), sha(args.retail)]
    pair = checked_pair(args.first, args.second, args.baseline, stock)
    frozen = {f["brief_sha256"]: (brief, req, shape) for f, brief, req, _, shape in inventory()}
    samples = []
    with frozen_observations(json.loads(args.retail.read_bytes())):
        for path in args.saved:
            source_path = path / ".kicraft/state.json"
            state = json.loads(source_path.read_bytes())
            brief_bytes = (path / "brief.txt").read_bytes()
            key = hashlib.sha256(brief_bytes).hexdigest()
            if key not in frozen or pair[key]["support"] != "reviewed_feasible":
                raise ValueError("saved input is not an exact supported brief")
            brief, req, shape = frozen[key]
            if brief_bytes != brief.encode():
                raise ValueError("saved brief differs from frozen bytes")
            saved = IntentSlot.model_validate(state["intent"])
            reference = IntentSlot(
                goal=brief,
                form_factor={"shape": shape} if shape else None,
                **{k: req[k] for k in ("constraints", "obligations", "named_parts")},
            )
            differences = score(reference, saved)
            reviewed = _run(reference, brief)
            if reviewed["graph"] != pair[key]["graph_sha256"]:
                raise ValueError("reviewed control no longer reproduces")
            # The historical interpretation is not an approved engineering
            # scenario. Never answer a decision or invent a proposal for it.
            from .electrical_differential import _replay
            replay = _replay(brief, state)
            observed = dict(status=replay['status'], boundary=replay.get('boundary'),
                            failure_kind=replay.get('failure'), graph=replay.get('graph'),
                            stages=[s for s, result in replay.get('stages', {}).items() if result['committed']])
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
                    saved_sha256=sha(source_path),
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
                inventory_as_of=observation_time() if AS_OF_ENV in os.environ else None,
                provider_attempts=0,
                reports=[sha(args.first), sha(args.second)],
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
