# Phase B — measuring compositional transfer

Scope: the [generalization plan](compositional-generalization-2026-12-18.md), Phase B. These are development measurements, not qualification for fabrication. No authorization for unseen data, models, supplier refreshes, spending or deployment is implied. Preserve the [Phase A baseline](phase-a-2026-12-18/README.md) and `electrical_v1` unchanged.

## Public result — 2026-12-18

Two fresh processes with independent homes and Python hash seeds 0 and 17 agreed on every measured disposition and normalized electrical graph. Detached base `2a3185c` plus the evaluation changes is identified by `source_sha256` in both reports. This is a **same-source repeatability test**, not a before/after improvement or a withheld result.

| Lane | Cases | Independently verified constructions | Other matched expectations | Unmatched |
|---|---:|---:|---:|---:|
| [Construction](phase-b-2026-12-18/construction.json) | 37 | 23 | 4 | 10 |
| [Reviewed session subset](phase-b-2026-12-18/sessions.json) | 6 | 2 | 1 | 3 |
| Original interpretation for that subset | 6 | 0 | 0 | 6 unavailable |

**Three of eight pairs passed:** equivalent wording, equivalent current units, and moving the same EEPROM between two AVR controllers. No transfer credit for changing MCU families, moving from one to four sensors, moving a sensor off-board, replacing 5 V with a 21.6–26.4 V range, or requiring a right-edge output bank. Neither member of the edge-bank pair established independent repeated regulator branches, so the comparison says nothing about placement. The four correct construction stops were G7, G8, I5 and P7. G4's default-attribution rejection was not a correct resource stop.

**First barrier depends on the lane.** The open constructor rejected P7's 1.00534 A aggregate against a 1 A ceiling. The reviewed session instead asked about output current, before checking the aggregate. Both single and off-board BME280 requests reached the proposal boundary without a verified solution; that did not count as asking the required cable question. D1 and D2 both committed Wiring with explicit reviewed supply profiles, not autonomously. No original user transcripts were supplied. Local response fixtures exercise the replay mechanism in tests only.

[Session manifest](phase-b-2026-12-18/session-manifest.json) · [Preflight receipt](phase-b-2026-12-18/inventory.json) · [Paired counts](phase-b-2026-12-18/paired-counts.json). The 64 orders previously witnessed in ten Phase A designs passed at the historical observation `1797523453.2309415`. That subset is not all orders needed by the 34-case corpus. No supplier was contacted. For exact subset replay, use the session command below plus `--manifest` pointing to the published session manifest and `--expected-sha256 315f5f29c7ab8e192b1f66b0634ca901c1f305513296550f3275bae235569c2f` on the pinned revision. Use a new freeze for a different revision.

**Next decision:** start Phase C with reusable target and bus ownership. Distinguish missing standalone BME280 support from missing distinct EEPROM address evidence. Require positive single-target and negative collision controls before expanding detection to switches and additional segments. Keep power-range and multi-branch cases in the baseline; do not weaken their electrical or physical predicates to claim a gain.

## Separation of evidence

1. **Known:** retain the 34 frozen cases in `kicraft.eval.electrical_candidate` with their existing support classes and all failures. Use the public controls in `kicraft.eval.composition_controls` for diagnosis and repeatability. Retired cases are known forever. Never combine the denominators of different lanes, or count these cases as novel.
2. **Withheld composition:** an independent curator records evidence that each primitive works separately. Hold out both exact combinations on familiar structures and previously unobserved structures. Match familiar controls for complexity and resource pressure. Compare against fixtures, examples, assemblies and prior evaluations, not just a recent test batch.
3. **Counterfactual:** one base and one intervention; keep both on the same side of the split. Declare the changed fact, required physical consequence and preserved facts before execution. Keep paraphrases, unit changes and variants from one ancestor together. Remove part identities for structural checks; retain exact required identities when evaluating the result. A known structure cannot be called a novel structure because its MCU was renamed.
4. **Fresh requests:** independent, consented, sanitized, one-shot briefs. Keep ambiguous or unsupported requests. No post-selection on solver success. Feasibility and expected stopping decisions are reviewed independently before seeing any results.

For private work, keep all data, permissions, manifests, generated outputs and logs outside developer checkouts. Freeze both revisions and the same cases, predicate inputs, settings, order evidence, family labels, sample sizes and stop policy before exposure. Curators own both runs and release only the paired aggregate. A hash binds bytes; it does not attest to independence, consent or the completeness of a reference index. Those are separate review responsibilities. Disclose overlaps; exclude contaminated cases from novelty claims, not accounting. After exposure, retire the entire related group. Replenish it with unseen cases, not edits to the same brief. Do not retry failures for first-attempt credit.

## Running public controls

Run from a **non-serving detached clone** with the evaluation sources present, no `.env`, a fresh empty home and a Python environment with KiCraft's design/server/eval dependencies. Use private output paths outside the clone. Run each command as a fresh process. For example, with `PY` an absolute interpreter path, `OUT` a new private directory and `seed` set per invocation:

```sh
offline() {
    env -i PATH=/usr/bin:/bin HOME="$(mktemp -d "$OUT/home.XXXXXXXX")" \
        OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED="$seed" "$PY" -B -m "$@"
}
seed=0
offline kicraft.eval.composition_benchmark --output "$OUT/first.json"
seed=17
offline kicraft.eval.composition_benchmark --output "$OUT/second.json" --compare "$OUT/first.json"
```

The default **construction** lane takes typed requirements through the product selection, solver, construction and separate contact witness. It never asks for stock or commits stages. `reviewed_assembly` is a closed match, `solver_assignment` the open search path, and `proposal` a frontier requiring a proposal. A route is not a success. A graph digest can remain on a failed witness for diagnosis. Each row has a wall-clock budget (`--timeout`, default 30 seconds); a timeout is not a correct refusal. Compare two runs of the same source with `--compare`; changing a revision is a different experiment. An exit of zero means the measurement completed, **not** that every expectation passed.

### One stock window, never one timestamp per board

Declare order evidence before the session runs. The JSON format is an object keyed by exact supplier code, each value containing `mpn` and an optional positive integer `quantity` (default 1). This is an evidence checklist, not a part assignment supplied to the compiler. For example, `{"C8404":{"mpn":"WJ126V-5.0-02P-14-00A","quantity":2}}` checks the direct terminal controls only. For the historical regression order subset:

```sh
jq '.orders | map_values({mpn:.assembly.model})' docs/plans/phase-a-2026-12-18/historical-orders.json > "$OUT/orders.json"
offline kicraft.eval.composition_inventory --orders "$OUT/orders.json" \
    --catalog "$CATALOG" --retail "$RETAIL" --as-of "$OBSERVED" --output "$OUT/inventory.json"
```

Use a read-only standalone catalog preserving its original mtime, a dated retail JSON cache, and one Unix observation time. Missing, future or expired observations, insufficient stock including minimum buy, or unproved identity fail preflight. Never repair timestamps. `manufacturer_reviewed` distinguishes orders with independent manufacturer aliases from code/MPN checks. Historical stock is not current purchasing authority. The preflight set must cover the orders for the intended comparison. A previously unseen selection outside that set is inconclusive even if the product succeeded. The session still runs all product sourcing checks.

```sh
offline kicraft.eval.composition_benchmark --lane reviewed --lane original \
    --inventory "$OUT/inventory.json" --catalog "$CATALOG" --retail "$RETAIL" \
    --output "$OUT/sessions.json"
```

**Reviewed** starts at typed Intent. Explicitly frozen operating-profile confirmations are assisted. **Original** requires independently retained, sanitized Intent responses via `--observations`. Without them the lane reports unavailable, not a model failure or an invented interpretation. Never turn the benchmark input into a purported provider response. A replay measures a saved interpretation and current question policy, not present-day model quality. Keep original assistance and missing, invented or contradictory obligations separate from compiler failures.

The observation file maps case IDs to `{"brief_sha256": "<raw UTF-8 SHA-256>", "stages": {"intent": "<retained JSON response text>"}}`. No later-stage responses, approved profile answers or generated circuits are accepted. Keep missing entries missing. Product sessions run without provider fallback. A permitted response is replayed through the existing Intent parser and question policy, not installed as a successful interpretation.

## Curator workflow

Use `python -B -m kicraft.eval.composition_cohorts` for `curate SPEC DRAFT`, `freeze DRAFT MANIFEST --baseline-revision HASH --candidate-revision HASH`, `compare MANIFEST BEFORE AFTER COUNTS --expected-sha256 DIGEST` and private `retire MANIFEST --expected-sha256 DIGEST`. Select `--public` explicitly for development fixtures. The expected digest is the frozen manifest's `manifest_sha256` independently recorded at freeze, not a hash recalculated from whatever input is found at run time. Each output must be new.

- A spec contains `visibility`, `cases`, `settings`, `stopping_rules`, `references` and `qualifications`. Copy `settings` from the intended public dry run, pinning the lanes, one attempt, case budget, offline guard and digests of any inventory/observation maps. For a different file use `electrical_baseline.digest` of its decoded JSON. Private comparisons use distinct, clean revisions.
- Each case has `id`, `family`, `ancestry`, typed `input`, `witness_inputs`, `expected` and any specific `stop` substring. Pair members share `pair` and `change`, with only that witness attribute changing. Keep `reviewed_profile` exclusively for a preapproved operating decision in the reviewed lane. Inspect `composition_controls.public_cases()` for concrete public inputs. The runner takes `--manifest MANIFEST --expected-sha256 DIGEST` with exactly the frozen lane and stock settings.
- For private cohorts record `set`, `feasibility` and an independently reviewed `structure`: nodes have local `id`, `role`, optional `part`, `count` and `kind` (function, resource or isolation). Resource nodes carry `demand` and `capacity` in the same unit. Directed edges have `source`, `target` and `service`. `references` are ancestry/structure records from the development and exposure index. A withheld case needs `novelty` (`pairing` or `structure`), a matched `familiar` ID, and separate evidence for its primitives. Document overlaps explicitly. Fresh cases require independent collection, consent and sanitization plus `--original-map` pointing to the external originals.
- Private execution additionally requires the curator's `--role`, `--permit` and `--permit-sha256` pinned independently of the manifest. The permit binds both revisions and the manifest. The authoritative custody directory records one exposure per role **before** evaluation. A failed run consumes the exposure. Keep the two outputs private until the joint comparison; only release aggregate counts. Never copy or reset the custody directory to rerun a case.

## Scoring rules

- For each lane, report total, route, outcome, verified constructions, matched expectations and paired results. Rates use all applicable frozen cases, not only cases reaching a later step. A specific required stop can match its expectation but is never a verified construction. A proposal request, generic rejection or missing evidence cannot stand in for a particular clarification or contradiction.
- Check actual components and contacts, independent load paths, addressing and resources in the supported witness domain. A correct alternative can pass without matching a particular generated netlist. Missing independent evidence stays unverified. Physical placement, cable performance and thermal measurements are not implied by an electrical witness.
- Score a pair once, within a lane, only with evidence for the changed requirement and preservation of its companions. Never infer edge access from an outline instruction or supply range from a single voltage. Score boundary controls and the five mutation controls separately from real yield.
- A real private pilot requires the independent cohort sizes, safety gates and confirmation in Phase E. Public examples, passing unit tests and two identical offline runs are not evidence of unseen transfer.
