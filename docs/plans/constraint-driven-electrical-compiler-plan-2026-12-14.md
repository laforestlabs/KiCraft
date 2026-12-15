# KiCraft execution plan: constraint-driven electrical design

**Date:** 2026-12-14 · **Compiler acceptance boundary revised:** 2026-12-15  
**Scope:** Reviewed requirements through validated Wiring. See the [PCB routing implementation plan](pcb-routing-implementation-plan-2026-12-15.md) for native and product acceptance.

## 1. Decision and success criteria

Make reviewed engineering requirements the input to a deterministic electrical compiler. Resolve compatible circuits, parts, pins, rails and connections **before committing Architecture**. Derive Architecture, BOM and Wiring from the same resolved design. The language model should interpret requests and explain choices, not independently reinvent a circuit at successive stages.

This is an incremental change to KiCraft, not a new CAD system or a replacement for independent validation. Reuse the existing recipe, lowering, allocation, sourcing and stage machinery. Do not implement another pipeline that works only in an evaluator.

**Compiler completion is all of the following, together:**

- All **18/18** frozen supported designs commit Intent, Functional Spec, Architecture, BOM and Wiring through production validators with complete independent electrical witnesses, no manual repairs and zero provider attempts. Retain and explain every one of the other 16 dispositions (18/34 overall).
- All 18 meet sourcing policy with exact identities and fresh dated assembly and retail evidence. Historical observations are not current order authorization.
- Two clean processes agree on every disposition and normalized electrical graph. All 18 persist and resume identically. Changed requirements, contracts, assets or stock invalidate stale work; interrupted or rejected writes preserve prior valid state.
- Compatible controls construct, incompatible and ambiguous controls stop at the intended boundary, and applicable regressions pass without losing previous witnesses. No reclassification, widened envelope or hidden retry to make the numbers pass.
- The user session can reach the compiler from committed typed intent. Benchmark [operating points](electrical-benchmark-operating-points.md) are explicit evaluation choices only. Real users must confirm material assumptions even with automatic defaults enabled.

Synthesis, ERC, layout, routing, DRC, fabrication, fulfilment, delivery and bench qualification are **separate gates**. Their failures do not undo electrical compilation; compiler success cannot authorize a board release, bypass a check, or establish general production yield. Deployment of the compiler requires its own authorization.

**Product objective:** improve first-attempt delivery of independently verified boards on unseen briefs. The original 34 are a development and diagnosis set, not a release test, a population estimate or a requirement to solve every possible board before generalizing. Do not revive the retired 34/34 live-canary target. See [general-brief yield plan](general-brief-90-percent-yield-plan-2026-09-22.md) and [board outcomes plan](../plan-surprise-yield-board-outcomes-2026-11-03.md) for historical measurement context, not execution authority.

## 2. Evidence and hypotheses

The December campaign used five fixed briefs, one baseline and four complete replays. All 25 attempts settled: 10 stopped at Architecture, 15 at BOM, none committed Wiring or reached a build. These are repeated observations on five briefs, not 25 independent samples. Production ended on `96c4e5439cd9c7d77b88a07be27fc8ca2daec536`; verify the current base before starting. Legacy migration test corrections remained; experimental runtime changes were reverted. Do not assume those changes are present or reapply them wholesale.

| Observation | Hypothesis to test | Falsifying or distinguishing check |
|---|---|---|
| The same temperature brief alternated between UART rejection and BOM sourcing failure. | Interpretation or ownership choices vary before feasibility is established. | Hold typed obligations fixed. Compare normalized plans across fresh processes, then compare different reviewed interpretations separately. |
| Display and relay BOMs repeatedly failed §9.26, including deterministic construction. | Some advertised recipes and the orderability policy disagree. | Expand the pinned recipe directly and run real sourcing checks against a dated snapshot. Distinguish missing exact codes, insufficient stock, stale evidence and identity loss. |
| A feedback-regulated converter was refused as a regulator; a jumper could also lack a valid enable target. | Physical classification, circuit ownership and actual connectivity are being conflated. | Test exact component evidence, selected expansion, and connected contacts independently. A regulator is not proof of a jumper. |
| A reviewed LED order containing a space lost its identity during normalization. | Electrical identity can change between stages. | Track a reviewed order through resolution, group normalization and canonical ownership. Mutate the order and a pin net separately. |

These observations justify testing the architecture, not assuming it is the only cause. If fixed requirements already compile reliably, prioritize extraction and runtime divergence. If valid electrical designs fail only downstream, investigate synthesis or routing instead. Do not assign a causal effect to a patch from an unpaired or unexercised path.

## 3. Operating constraints

- The documented checkout is a production server. Read the current repository instructions. Use a private **non-serving** worktree or development clone, isolated home, temporary projects, test databases and a clean environment with no production credentials or `.env`. Verify dependency paths and available disk before creating fixtures or running native tools. Never copy customer data or use a live ledger as a fixture.
- Default execution is offline and provider-free. Deny network and provider dispatch at the test boundary; any attempted call, including fallback, fails the run. Do not run `deploy/verify-design-canary.sh`, the live evaluation runner, a judge, Surprise me, or a paid replay. No historical budget, account, release or session authorizes new live work.
- No deployment, production configuration changes, publication, sealed evaluation access or spending under this document. Obtain separate authorization for those actions. Never relax a sourcing, electrical, safety, fabrication or fulfilment gate to meet a metric.
- Do not key product logic to brief text, benchmark slug, seed, project ID or a known answer. Reference fixtures may contain requirements and expected predicates, **not** a supplied solution graph, prior BOM, selected recipe or generated wiring. An exact part named by the user remains mandatory.
- Keep baseline and candidate artifacts separate and private. Commit only reviewable code, sanitized fixtures and tests. Preserve failed cases and unknowns; do not retry until green or count a later success as a first-attempt pass.

## 4. Target design

### 4.1 Single source of electrical truth

The following are logical contracts, not instructions to add duplicate models. Map them to existing types first. Record any missing fields and the consumer that requires each addition.

| Contract | Required content | Authority |
|---|---|---|
| Requirements | Original brief hash; stable obligation IDs; functions, quantities, exact parts, interface roles, electrical limits and units; explicit exclusions, assumptions, unresolved questions and source spans | User and reviewed interpretation |
| Qualified capability | Versioned recipe/lowerer; supported parameter envelope; required supply, protection, loads and returns; public ports, internal pins, resource demands, exact physical identities, evidence and exclusions | Reviewed library and independent qualification |
| Feasibility result | One complete eligible assignment or typed reasons identifying unsatisfied obligations, exhausted alternatives, missing evidence and affected owners | Deterministic solver |
| Resolved electrical graph | Stable instance/role/index keys; exact manufacturer and order identity; symbol, footprint, contact numbers, net endpoints, no-connects, rail bindings, sheet boundaries, ownership, calculations and requirement-to-witness links | Electrical compiler |
| Projections and receipts | Existing stage payloads, graph digest, source input hashes, selected versions, stock snapshot, policy, validation outcomes and invalidation dependencies | Stage runtime and independent validators |

A capability being electrically valid does not imply it is currently procurable. Keep versioned electrical qualification separate from inventory availability. Bind both to the plan. A routed leaf or an existing recipe is not by itself evidence of compatibility, availability or preservation in the parent board.

### 4.2 Resolution algorithm

1. Validate typed requirements and distinguish hard constraints from preferences. Never invent a missing battery voltage, return path, rail source, current rating or physical interface. A material ambiguity produces a targeted question, not a guessed design.
2. Enumerate candidates from reviewed contracts. Filter by exact identity, family, package, voltage/current envelope, interface direction, isolation and required support circuitry. Reject unavailable orders under the existing policy; missing or stale evidence is **unknown**, not zero stock or approval.
3. Resolve globally shared resources: MCU peripheral and physical pin allocation, mutually exclusive functions, connector contacts, rail and current budgets, enables, protection, net crossings, mechanical constraints and required accessories. Account for multiplicity. A locally valid block can make the whole design infeasible.
4. Start with deterministic constraint propagation and bounded backtracking over existing resolvers. Prefer the most constrained remaining requirement, then stable IDs. Use deterministic tie-breaks among eligible assignments. Document objective order and bound search by work units. A search limit is not a proof of impossibility. Add a solver dependency only if measured conflicts justify it.
5. Expand candidate blocks in memory using production code. Validate the **combined** graph, sourcing and completeness before committing Architecture. A rejected expansion can eliminate that candidate; it cannot silently drop an obligation. Publish a plan only if all mandatory requirements have witnesses and there are no unresolved owners.
6. Project the accepted graph into the existing stage formats. Validate each projection again through the normal commit boundary. If a projection changes a part, port or connection, stop as a compiler defect. Do not send the graph to an LLM for repair.

**Example:** for a battery-powered MCU board with a host 5 V header and UART, resolve whether the host supplies power, how sources are isolated, and which TX/RX/return contacts connect to the selected MCU. A generic header and net labels are not a UART witness. If the source relationship is unspecified and changes safety or topology, ask about it before choosing parts.

### 4.3 Failure ownership and retry policy

| Outcome | Required action |
|---|---|
| Invalid model output | Bounded schema repair at the interpretation boundary only, within existing policy. |
| Material ambiguity | Park with one actionable question and preserve resolved facts. |
| Unsupported capability | Name the missing reviewed contract and affected requirement. Offer alternatives only as explicit user choices. |
| Incompatible constraints | Report a concrete conflict and attempted alternatives. Never silently change the brief. |
| Unavailable part | Search only approved equivalents allowed by the requirement; otherwise identify the blocked order and stock condition. |
| Stale/missing evidence or search limit | Report inconclusive with the missing evidence or limit; do not call it infeasible. |
| Compiler or projection defect | Preserve a minimal reproducible case. No provider retry for identical deterministic inputs. |
| Native build or routing failure | Preserve the electrical result and first native error. Route to physical design, not back to intent extraction. |

A genuinely novel circuit may follow a separately identified experimental path in the future. It must not silently replace the qualified path or count toward deterministic coverage.

## 5. Implementation sequence

### Phase 0 — Establish the offline baseline before changing behavior

- [ ] Trace one current design through `kicraft/design/models.py`, `kicraft/design/architecture_intent.py`, `kicraft/design/supported_architecture.py`, `kicraft/server/stage_runtime.py`, `kicraft/server/stage_work_units.py` and `kicraft/design/cli_app.py`. Identify the real validators, when choices become binding, and every provider fallback. Record which stages already construct deterministically.
- [ ] Freeze the original 34 inputs from `kicraft/tuning/benchmark.py` using `ORIGINAL_BENCHMARK_CORPUS_VERSION`, slug, order and SHA-256 of exact UTF-8 brief bytes. Check membership and count against the original version; reconcile drift rather than slicing a growing list. Do not substitute the smaller canary cohort or the five campaign briefs.
- [ ] Build reviewed, versioned reference requirements for each original brief using existing intent/functional types and `kicraft/eval/acceptance_contracts.py`. Keep mandatory user facts distinct from engineering assumptions. Leave unresolved cases marked for review. Freeze the expected support matrix and independent acceptance predicates **before** measuring the candidate.
- [ ] Implement an offline runner under `kicraft/eval/` using production construction and validation in temporary projects. Begin with `rc-lowpass-bnc`, `r2r-dac` and `thermocouple-amp` to cover passives, repeated channels and a digital interface. Include an incompatible envelope and an ambiguous power-source control. Extend to all 34 without changing the frozen cases.
- [ ] Record the first unsupported or model-owned boundary instead of generating missing content. For each case retain stage outcomes, first failure, implicated requirement and owner, candidate eliminations, selected versions, elapsed time, graph digest if reached, and number of attempted provider calls. An intentional provider-boundary stop is a coverage gap, not an electrical failure.

**Exit:** a reproducible command, immutable manifest, and baseline report accounting for every case. Run it from a second clean process. Explain mismatches. If no trustworthy offline stock snapshot is available, report electrical results separately and block procurement qualification. Do not fabricate inventory. Do not expand compiler scope until this baseline exists.

### Phase 1 — Qualify the library independently

- [ ] Inventory selectable definitions in `kicraft/design/recipes/registry.py`, `kicraft/design/lowering.py` and `kicraft/design/part_identity.py`. Distinguish what the library advertises from what actually expands, validates and can be ordered. Reuse `kicraft/design/sourcing_policy.py` and the production §9.26 gate.
- [ ] For each pilot capability, exercise representative, boundary and out-of-envelope inputs. Verify exact manufacturer, MPN, supplier order, drawing revision, symbol, footprint, pad map, support network, accessories and operating limits. Check dated assembly stock and retail availability independently against unchanged thresholds.
- [ ] Classify capabilities as electrically qualified, procurable under a specific snapshot, and physically demonstrated under a specified fabrication profile. Maintain separate evidence for each. Require a real passing reference build for production-qualified status. Exclude invalid combinations from selection without erasing their coverage gaps.
- [ ] Invalidate affected receipts on recipe, asset, qualification rule, stock or fabrication changes. Test a lookalike part, missing capacitor, wrong contact, damaged connection, out-of-stock order and expired snapshot. Do not treat aliases, approximate values or carrier similarity as interchangeable parts.

**Exit:** a capability matrix with a concrete reason for every exclusion. The compiler cannot advertise a complete, orderable plan using a known rejected expansion. Coverage lost through exclusion remains visible in the denominator.

### Phase 2 — Build one end-to-end compiler slice

- [ ] Choose a pilot family from the baseline with a valid reviewed implementation and a demonstrated composition gap. Add a compatible neighbor and an incompatible control before coding. Use `kicraft/design/recipes/resolver.py`, `kicraft/design/recipes/pin_allocator.py` and existing lowerers rather than reproducing selection logic.
- [ ] Implement the resolution algorithm in §4.2 for this slice. Carry one immutable result through `plan_stage_work_units`, deterministic candidate generation, `aggregate_stage_work_units` and the real stage validators. Preserve canonical ownership; never accept model-supplied provenance as proof.
- [ ] Verify the actual source-to-load and return paths, interface directions, non-power signal crossings, no-connects and component counts using `kicraft/design/synthesis/validation.py` and independent acceptance predicates. Compare the projected graph to the accepted graph. Do not compare a serializer with itself.
- [ ] Normalize unordered collections by stable semantic keys; preserve order where it encodes pin or channel meaning. Exclude timestamps, generated references, UUIDs and paths from the electrical digest. Keep selected identities, multiplicity, endpoint sets and ownership. Prove equivalent renaming is stable and a changed pin, omitted channel or different package changes the result.

**Exit:** the pilot and neighbor commit Architecture, BOM and Wiring without provider calls, manual edits or weakened gates. Negative controls fail at the correct boundary. Demonstrate at least one previously blocked reference now succeeds, or document why this hypothesis failed before extending it.

### Phase 3 — Integrate persistence, recovery and user-facing failure handling

- [ ] Bind persisted plans to requirements, recipe versions, assets, policy, stock snapshot and graph digest. Recheck identity at resume and before consuming a projection. Do not partially commit a failed plan or overwrite a prior valid design.
- [ ] Reuse `kicraft/design/stage_state.py` and `kicraft/design/recipe_versions.py` for invalidation. Changed host rails, pins or control contracts require Architecture regeneration; a compatible BOM-only migration must not unnecessarily discard Architecture. Preserve original saved bytes on a rejected resume.
- [ ] Expose the typed outcomes in §4.3 through the existing runtime and UI. Show what was preserved, whether the user must act, and the smallest actionable next step. Avoid unconditional paid retry buttons for deterministic failures. Verify live-view and reopen behavior in an isolated development environment only.
- [ ] Add tests for interrupted writes, stale plan reuse, changed stock, duplicate requests, identical failure signatures, no-progress retries and manual user decisions. Ensure an unresolved material choice cannot be auto-defaulted.

**Exit:** a clean run and a resumed run produce equivalent accepted graphs; changed inputs invalidate the correct scope. A deterministic failure cannot trigger model regeneration. Existing projects retain a tested recovery path.

### Phase 4 — Close deterministic coverage

- [ ] Rank remaining failures by shared owning contract and number of affected families, not individual prompt wording. Extend one reusable capability at a time. Repeat the frozen offline comparison including prior successes after each coherent slice. Preserve every loss and unknown.
- Retain downstream observations and the first failed native attempts alongside their original evidence. Continue physical work under the [separate plan](pcb-routing-implementation-plan-2026-12-15.md), without reinterpreting the brief or changing the electrical denominator.
- [ ] After the deterministic milestone, evaluate language interpretation against the reviewed requirements using authorized, sanitized saved inputs first. Score missing, invented and contradictory obligations. Feed both interpretations through the **same** compiler and compare the first divergence. Any fresh provider experiment or rollout requires a new explicit decision, fixed budget and independent controls.

**Exit:** satisfy §1 and retain paired baseline/candidate reports covering all 34, with per-stage gains, losses, unsupported cases and unknowns. Interpretations are scored separately; do not infer unrestricted prompt-to-board coverage.

## 6. Verification and measurement contract

Start with the files exercising the changed boundary and its callers. Example commands below assume an isolated, provider-disabled development checkout and matching virtual environment. These are existing test entry points, not a substitute for implementing the Phase 0 runner.

```bash
# Identity, sourcing and bounded recipe expansion
.venv/bin/python -B -m pytest -q tests/test_part_identity.py tests/test_bom_mpn_sourcing_gate.py tests/test_sourcing_policy.py tests/test_power_converter_recipes.py
# Architecture, stage ownership, migration and commit behavior
.venv/bin/python -B -m pytest -q tests/test_architecture_intent.py tests/test_stage_semantics.py tests/test_stage_work_units.py tests/test_kicraft_stage_cli.py
```

The runner must emit a machine-readable case record and a compact summary. Include source revision, fixture and brief hashes, qualification and inventory versions, settings, case ID, frozen support classification, first failing boundary, typed outcome, violated obligation IDs, stage execution sources, provider attempts, graph hash, independent checks and elapsed time. Use `kicraft/eval/recipe_coverage.py` where applicable. Keep private paths, credentials, raw prompts and provider responses out of published evidence.

| Metric | Calculation or gate |
|---|---|
| Corpus accounting | Exactly one primary disposition for each of 34; no missing or replaced rows. |
| Engineering coverage | Validated Wiring / 34 and validated Wiring / frozen supported count. Show both counts and all exclusions. Zero supported cases cannot pass. |
| Procurement | Complete sourceable BOM / 34 under the same snapshot. Unknown or stale evidence never counts as a pass. |
| Reproducibility | Two independent clean runs agree on status and normalized graph for every supported case; report first differing field. |
| Provider independence | Zero attempted calls across the entire deterministic lane, including retries and fallbacks. |
| Regression rule | Compare by frozen case and predicate. Any lost proven witness blocks promotion; missing evidence is inconclusive. Preserve baseline failures even when later stages improve. |
| Physical and product outcomes | Report synthesis, ERC, route, DRC, verified package, delivery and independently verified fulfilment separately, each with the full denominator. |

Run `kicraft.eval.electrical_candidate` twice with separate output directories, different hash seeds, the frozen `--baseline`, the same fresh `--catalog` and `--retail` snapshot and `--previous` evidence. Compare with `kicraft.eval.electrical_interpretation` and run `kicraft.eval.electrical_qualification` on that snapshot. Require the §1 gates including persistence and regressions. A capability reclassification requires a new manifest version and a report against the original denominator. Never optimize elapsed time by failing earlier.

## 7. Handoff and stopping rules

Implement in small reviewable changes: baseline harness and fixtures, qualification, one compiler slice, persistence and failure routing, then coverage expansion. For each change retain the base and candidate revisions, actual commands and outcomes, counterexamples, evidence locations, open risks and next dependency. If blocked, finish independent offline work and report the exact missing input. Do not invent a passing reference or buy a live run to fill a gap.

**Evidence at handoff:** the archived engineering pair validated 18/18, with 14 clarifications, one incompatibility and one unavailable design outside support. A saved RP2040 interpretation omitted six obligations and two named parts and was rejected. Preserve those distinctions. The checklist above records the implementation sequence; the paired reports, controls and regression results, not checklist marks, establish completion.

**Next session:** start with the [routing handoff](pcb-routing-implementation-plan-2026-12-15.md). Do not restart the surprise campaign, contact providers, publish or deploy under this document.
