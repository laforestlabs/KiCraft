# KiCraft implementation plan: measure and build compositional generalization

**Date:** 2026-12-18 · **Status:** [Phase A audit](phase-a-2026-12-18/README.md), [Phase B public measurement baseline](composition-measurement-phase-b.md), [Phase C shared-bus slice](phase-c-2026-12-18/README.md), [Phase D proposal comparison](phase-d-2026-12-18/README.md), [Phase E public decision](phase-e-2026-12-18/README.md) and [Phase F public physical diagnostic](phase-f-2026-12-18/README.md) recorded. Level-3 transfer unproven. The independent pilot, blinded adaptation and hardware checks remain open.

**Engineering update:** [G: inventory](phase-g-2026-12-18/README.md) complete. [H: independent and shared power paths](phase-h-2026-12-18/README.md) includes heterogeneous allocation, cascades and an approved offline Wiring replay. [I: joint pad allocation](phase-i-2026-12-18/README.md) covers RP2040 SPI and I²C. [J: component provenance](phase-j-2026-12-18/README.md) binds approvals to relevant versions; the device-removal control still needs local circuits. [M: public custody rehearsal](phase-m-2026-12-18/README.md) is not independent custody. Whole-path qualification, joint cross-device allocation, facts-only device integration and hardware remain open.

**Decision:** Measure progress by what a reusable engineering capability enables *outside the design that motivated it*. Before expanding the board library, establish whether existing capabilities work together in combinations the developers have never seen. Keep complete boards as regression cases, useful assemblies and product demonstrations, not the unit of engineering progress.

This extends the [electrical compiler plan](constraint-driven-electrical-compiler-plan-2026-12-14.md) and hands physical work to the [PCB routing plan](pcb-routing-implementation-plan-2026-12-15.md). The archived 18 supported designs out of 34 were reviewed examples. Neither that electrical result nor the mixed-revision physical results are a baseline for this experiment. Measure the starting revision again. Do not change the original classifications.

## 1. What would count as progress?

| Level | Demonstration | What it does not establish |
|---|---|---|
| 1. Reproduction | Rebuild a known design with the same obligations. | Transfer to a different design. |
| 2. Parameterization | Vary count, value or geometry inside a known construction. | Combining independent functions. |
| 3. Composition — next milestone | Resolve new combinations and new resource-sharing arrangements of independently qualified functions without a new board implementation. | Support for unknown devices. |
| 4. Adaptation — design for now, measure next | Integrate a new device from its reviewed facts and local support circuit without changing unrelated consumers or the solver. | Inventing an unqualified circuit. |
| 5. Invention — research, not a release dependency | Propose a previously unsupported solution and independently qualify it before use. | Permission to manufacture. |

The falsifiable claim for level 3: **with the same component knowledge, assumptions, inventory and budgets, a change to a shared engineering rule improves first-attempt results on unseen structures in more than one family, without accepting invalid designs.** Report gains from new component knowledge separately. If only familiar designs improve, the claim failed.

## 2. Phase A — audit before changing generation

- [ ] Pin a non-serving checkout, dependencies, policy, catalog and retail snapshots, compiler settings and budgets. Use isolated projects, no production credentials or customer data. Start offline with provider dispatch denied, including fallback. Live runs, sealed data access, spending, fabrication and deployment require separate authorization.
- [ ] Inventory `kicraft/design/capability_index.py`, `recipes/registry.py`, `lowering.py`, `reviewed_*.py` and `kicraft/server/circuit_library.py` against the paths actually reachable through `server/electrical_session.py`, `composition.py` and `resolution.py` under `kicraft/`. Trace one successful and one rejected composition end to end. Do not infer support from registration or a module name.
- [ ] Produce a capability matrix: stable ID/version, function, owner, compatible interfaces, supply/load limits, resource demands, multiplicity, required companions, exact device evidence, physical constraints, supported alternatives, independent checks and known exclusions. Cite the implementation and a passing or failing case for each claim. Mark unknowns explicitly.
- [ ] For each candidate block, try it independently, with another controller or supply, repeated, and competing for a shared resource. Record dependencies on fixed neighbors, names, counts, sheet boundaries, routing assumptions or manual intervention. Classify as independently composable, parameterized assembly, fixed assembly, unsupported or unverified. Keep qualified assemblies intact unless a dependency demonstrably prevents reuse.
- [ ] Re-establish the 34-case regression report and a public development panel using the current product path. Preserve every disposition, independent witness and first failing boundary. Record unavailable evidence separately from design errors.

**Exit:** a versioned matrix, revision-pinned baseline and ranked list of barriers. If too few blocks qualify independently to form a meaningful composition experiment, report a coverage gap. Qualify the smallest missing primitives first; do not count their first demonstration as transfer.

## 3. Phase B — build the measurement system before optimizing

Extend `kicraft/eval/` using `electrical_candidate.py`, `electrical_qualification.py`, `electrical_differential.py`, `electrical_interpretation.py` and `electrical_offline.py` where applicable. Separate reusable execution/reporting from any frozen-corpus assumptions. Do not modify the historical suite to admit new cases or create a second design pipeline for evaluation.

### Four distinct evaluation sets

| Set | Construction | Permitted use |
|---|---|---|
| Known | Original 34 plus published development controls and retired failures. | Debugging and regression only. |
| Withheld composition | Independently demonstrated primitives; hold back both pairings and entire connection patterns, including shared-resource contention. | Primary level-3 test. Report new pairings separately from new structures. |
| Counterfactual | Matched base and one changed requirement, with expected consequences and preserved obligations specified in advance. | Test propagation, not just completion. Maintain public and withheld families. |
| Fresh requests | Consented, sanitized briefs from engineers, hobbyists and prospective users, collected independently of development. | One-shot product evaluation, including ambiguous and unsupported requests. Never filter by solver success. |

**Split by engineering structure, not wording.** An independent curator groups related requests by ancestry and a normalized functional graph: roles, multiplicities, service edges, shared resources and isolation boundaries. Ignore names, order and paraphrases. Keep variants and counterfactual pairs together. For structural holdouts also remove part identities when checking for near-duplicates. Check against development fixtures, demonstrations, known assemblies and prior evaluations. Keep familiar controls matched for complexity, number of functions and resource pressure. Document unavoidable overlap and exclude contaminated cases from novelty claims, not from accounting.

Before running, the curator freezes case hashes, expected outcomes, independent predicates, family labels, sample sizes, settings and stopping rules. Store unseen briefs and answers outside the development checkout. Developers get public controls, not the private generator seeds, prompts or case-level diagnostics. Freeze baseline and candidate before either sees a sealed cohort; evaluate both once under identical conditions with isolated caches. Release the paired report together. Retire exposed cases to regression and replenish before the next claim. Examples in this document are public controls, never holdouts.

### What each case must prove

- Supply requirements and explicitly reviewed operating decisions only, never a chosen implementation, wiring graph or known-good BOM unless a part or connection was explicitly required. Independently review feasibility; do not use solver success to define eligibility.
- Specify acceptable outcomes: construct, request a particular missing decision, reject a contradiction, or report missing capability/evidence. Distinguish exhausted search from proved infeasibility. A timeout, generic refusal or unnecessary question is not a correct stop.
- Check obligations against actual parts, contacts, nets, power paths and resource assignments, not the compiler's own success flags. Allow multiple valid solutions. Mutation controls must catch a missing load, swapped contact, duplicate address, overloaded rail and dropped user constraint. An uncheckable obligation stays unverified.
- Keep a reviewed-input lane to isolate the compiler and a separate original-brief lane through normal interpretation and question policy. Compare missing, invented and contradictory requirements at the first divergence. Never feed reviewed answers into the autonomous score. Record assisted completion separately.

### Public counterfactual controls

| Single change | Required consequence | Must remain true |
|---|---|---|
| One to four BME280 devices on I²C | Account for only two selectable addresses per bus. Prove legal segments, bus allocation or switching, or identify the blocking constraint. | Four independently reachable devices; no silent protocol or part substitution. |
| Replace a 5 V input with a specified 24 V range | Re-evaluate conversion, protection, ratings, dissipation and load margin. | Downstream rail and functional requirements. |
| Change controller family | Reallocate pins, peripherals, programming access and support components. | External interfaces and exact requested peripherals. |
| Move a sensor off-board | Reassess connector, return, cable loading and protection; ask if essential limits are absent. | Signal roles, supply compatibility and sensor count. |
| Change outline or require an edge bank | Re-evaluate placement, clearance and access on the final board. | Electrical connectivity and identity of the requested bank. |

Add boundary cases just below, at and beyond supported limits, plus paraphrase/unit-equivalence controls. Score the pair only when both outcomes, the required changes and the preserved facts pass. Do not require unrelated implementation choices to be byte-identical.

**Exit:** public controls distinguish a correct alternative from a plausible wrong design; repeat clean offline runs agree on normalized graphs and dispositions. Publish the split procedure and scoring rules before Phase C. Keep sealed cases untouched until both revisions are frozen.

## 4. Phase C — remove demonstrated barriers to composition

Choose the first slice by the number of independent development families blocked by the same cause, not by the popularity of a board. Start with shared bus/address allocation if the audit supports it; otherwise document the higher-impact blocker. Implement one slice through the real session, persistence and validation path before expanding it.

1. **Separate what is requested from how it is built.** Trace requirement IDs through `requirements.py`, `engineering_ir.py` and `interface_graph.py` in `kicraft/design/`. Preserve exact parts, quantities, units, exclusions, physical roles and unresolved questions. A required service is not a preselected board recipe.
2. **Represent knowledge at the lowest useful level.** Keep device facts and manufacturer limits local to the part; local support circuitry in qualified recipes; shared engineering rules in the resolver; assemblies as compositions with explicit ports. Extend existing contracts only where an audited consumer needs a missing fact. Version evidence and invalidate dependent work when it changes.
3. **Resolve shared constraints before commitment.** Extend `topology_solver.py`, `recipes/resolver.py` and `recipes/pin_allocator.py` as needed. Enumerate compatible candidates, reserve shared pins, buses, addresses, power and returns, aggregate repeated loads, propagate conflicts and try bounded alternatives in stable order. Include protection, thermal and layout obligations where applicable. Missing evidence is not approval. Return affected requirement IDs and a useful reason when no assignment is committed.
4. **Compile once and check independently.** Derive Architecture, BOM and Wiring from the same accepted assignment. Preserve sourcing, stage validation, receipts, resume and invalidation. Reopen only affected decisions and dependencies on repair; verify unaffected obligations survive. Reject stale or partial writes. No alternate path that skips normal gates for a familiar assembly.
5. **Prove transfer.** For a bus slice, test another peripheral family, multiple controllers, a legal shared bus, a collision, resource exhaustion and an impossible fixed pinout. For a switching slice, separate driver ratings, inductive protection, channel repetition and aggregate current; test different load families within their qualified envelopes. Do not assume a relay circuit is automatically suitable for a valve.

**Exit:** the motivating failure and a structurally different public case improve under the same rule, negative controls still stop correctly, and previous verified obligations survive. If a new part or recipe was necessary, compare knowledge-only and rule-only changes where separable; otherwise report the combined effect without claiming pure solver transfer.

## 5. Phase D — use AI for proposals, not approval

- [x] Audit `kicraft/server/proposal_runtime.py`, `stage_contracts.py`, `question_policy.py` and `composition.py` before adding mechanisms. Give the proposer the unresolved service, relevant constraints, eligible primitives and typed conflict, not an expected answer.
- [x] Allow bounded alternative arrangements of known primitives, such as separate buses or a multiplexer. Distinguish a permitted implementation choice from a change to a user requirement. A different mandated device or protocol requires explicit approval. An unknown circuit goes to qualification, not directly into a project.
- [x] Validate proposals against the same deterministic resolver and independent gates. The model cannot invent ratings, assert stock, relax verification, authorize manufacture or overwrite a valid committed design. Record proposal provenance, rejection reasons, attempts, time and cost.
- [x] Compare deterministic-only against proposal-assisted execution on matched public cases using sanitized saved proposals first. Test helpful, redundant, incompatible and fabricated suggestions. Keep the offline lane provider-free. Only run a fresh model comparison under explicit authorization and a frozen budget.

**Exit:** retain proposal assistance for a class of conflicts only if it adds verified solutions without lost obligations or invalid acceptances. Report its contribution separately from deterministic gains; never count an assisted retry as an autonomous first-attempt pass.

**Decision:** [Phase D evidence](phase-d-2026-12-18/README.md) supports deterministic switching for permitted onboard I²C address conflicts. The saved suggestions added no verified cases over that solver. Keep the scoped proposal path experimental and off by default.

## 6. Phase E — make the decision from evidence

One record per case and revision: cohort and family, novelty class, requirement and evidence hashes, policy, inventory date, assistance, attempts, elapsed time, first failing boundary, typed outcome, normalized graph digest, independent witnesses and artifact references. Retain unknowns, timeouts, skipped downstream stages and failures. Report counts as well as rates.

| Metric | Calculation or review rule |
|---|---|
| Unseen composition success | Independently validated Wiring / all predeclared feasible withheld cases, split by pairing and structure. Also show all-case yield. |
| Familiarity gap | Matched familiar success minus withheld success in percentage points, by complexity stratum. A shrinking gap caused by worse familiar performance is not progress. |
| Counterfactual correctness | Fully correct pairs / all pairs, split by changed constraint. |
| Cross-family transfer | Paired gains and losses outside the motivating family, grouped by shared rule. Show families with no change. |
| Safe stopping | Correct specific stops / required stops; also report false stops on feasible requests and every invalid acceptance. |
| Integration effort | Engineering hours, shared modules changed and new exceptions per comparable device integration; report qualification work separately. |
| Special-case growth | Reviewed additions/removals of board-specific production branches, their justification and consumers. Count fixed assemblies separately from dispatch exceptions. |
| Product fulfilment | First-attempt independently verified fulfilment / all fresh briefs. Break out clarifications, assisted success, export, authenticated delivery and bench evidence. |

**Proposed first pilot gate, not a production target:** before opening a cohort, freeze at least three independent families, with at least ten feasible withheld cases per family, ten withheld counterfactual pairs and ten required-stop controls. Include both pairing and structural novelty in each family. If coverage cannot sustain this, publish a smaller diagnostic study without claiming the milestone. Use paired gains/losses, family-level results and uncertainty intervals accounting for related cases. Do not treat variants as independent users.

Advance to a second, fresh confirmation cohort only if validated unseen structural results improve overall and in at least two non-motivating families, with no lost regression witnesses, no newly invalid acceptance, no incorrect acceptance of a required stop and no decline in paired counterfactual correctness. Investigate every loss. If results are inconclusive or the baseline is saturated, record that outcome and predeclare a harder next cohort rather than changing the current one. Require independent confirmation before claiming repeatable level-3 transfer. These gates do not certify commercial readiness.

**Choose the next investment by first divergence:**

| Evidence | Next work |
|---|---|
| Reviewed inputs pass; original briefs fail | Interpretation, clarification and preservation of obligations. |
| Individual functions lack evidence or cannot construct alone | Qualify components and reusable local circuits. |
| Functions work alone but fail together | Resource allocation, constraint propagation or ownership. |
| Only familiar structures improve | Inspect hidden assembly coupling and leakage; do not expand templates. |
| Electrical checks pass but physical fulfilment fails | Placement, routing or physical contracts, not prompt changes. |

**Decision: hold.** [Phase E evidence and next pilot](phase-e-2026-12-18/README.md) show gains on new public combinations within one related I²C cluster. Two of three new pairs passed; the third retains a direct-only EEPROM predicate. Reviewed Wiring remained at two assisted successes in six. Investigate the session barriers and qualify a switched-path predicate before a separate privately authorized pilot. No confirmation or product-readiness claim.

## 7. Phase F — verify physical transfer and adaptation

**Public diagnostic only — [results and custody limits](phase-f-2026-12-18/README.md).** The two assisted Wiring approvals share one direct-delivery topology. Both first builds stopped at the offline boundary; separate diagnostics verified both exports. The private pilot, blinded adaptation and hardware remain open. The checks below are complete only for the approved public subset.

- [x] Freeze the electrical results first. Carry the same cases and approved graphs through native synthesis, ERC, placement, routing, DRC, promotion and verified export. Report both conditional conversion and the original denominator. Do not replace difficult boards or count unattempted stages as passes.
- [x] Independently inspect the delivered geometry and electrical mapping: actual edge connectors, access, RF keepouts, pair routing, high-current paths and returns as applicable. Preserve existing fabrication holds. A DRC-clean board with the wrong headers at the edge fails fulfilment.
- [ ] With separate approval, select representative prototypes by risk and novelty before ordering. Define bench limits and procedures for power-up, load, communication, thermal behavior and relevant signal integrity. Record hardware revision, conditions, failures and retest separately from software outcomes.
- [ ] For level 4, freeze the resolver and existing consumers, then integrate a previously unsupported device using reviewed facts and local circuitry. Measure effort and test multiple surrounding designs without disclosing them to the integrator. A required solver change identifies a missing abstraction, not a successful facts-only integration.

## 8. Phase G — audit engineering knowledge before expanding the solver

Start from `ae4fb52d1decc2fa7d412b29487846560c4eab17`, not a live project. Preserve the earlier frozen revisions. Use public examples and offline, disposable projects throughout G–L. Phase M can proceed independently; no hidden material belongs here.

- Trace component facts, capabilities, local support, composition and verification from a requirement through selection, actual contacts, saved approval and physical realization. Separate declarations from checked evidence and measured outcomes.
- Quantify coverage and missing fields by kind and version. Identify repeated constants, implicit device lists, procedural decisions, fixed neighbors, ownership and information lost between stages. Keep independent witnesses independent.
- Rank barriers by safety, affected families and earliest failing boundary. For each integration record device-specific and shared modules touched, special branches, qualification versus integration effort and unchanged consumers exercised. Unknown effort is not zero.

**Exit:** reproducible inventory and [audit with ranked engineering changes](phase-g-2026-12-18/README.md), including an explicit contract for the first power change.

## 9. Phase H — generalized power architecture

- Model actual rail identities, sources, series protection, conversions and loads. Distinguish equal voltage from electrical connectivity. Bind every independent output and load to its owner; never implicitly parallel sources, split ambiguous demand or combine isolated returns.
- Propagate simultaneous demand from leaves to sources through cascades and fan-out. Account for local consumption, conversion losses and inclusive input reservations once. Check branch limits, upstream capacity, positive-margin policies, unknown consumers, cycles and conflicting producers. Distinguish planning allowances from guaranteed limits.
- Extend candidate selection to multiple independent outputs and reconsider infeasible allocations. Require operating envelopes at minimum, nominal and maximum input, qualified efficiency, thermal derating and dissipation before claiming continuous capability. Trace peak/inrush, sequencing, enable dependencies, startup/fallback, reverse polarity, transients and return domains separately. Preserve holds when evidence is missing.
- Exercise the real compiler, consent/replay and independent checks. Include mixed chains, reversed declaration order, shared and dedicated loads, overload at each level, missing data and negative mutations. Report electrical construction separately from Wiring, export and hardware.

**Exit:** multiple distinct power domains and hierarchical load propagation demonstrated on actual registered circuits, with explicit limits on the qualified operating envelope. No new board templates or release authority.

## 10. Phase I — joint resource allocation

- Represent pin direction, voltage and drive, reserved programming/boot pins, bus roles and loading, SPI modes and chip selects, UART lanes, ADC reference/range/impedance, timer/PWM sharing, clocks, connector contacts and power as coupled constraints. Preserve the existing specialized electrical checks.
- Let conflicts reconsider pin maps, peripherals, component choices and supply assignments under bounded search. Return the conflicting owners and separate infeasibility from exhaustion.

**Exit:** show two distinct consumers where a locally legal first choice must change, plus impossible and search-limit controls. Revalidate emitted contacts, not just resource counts.

## 11. Phase J — component qualification framework

- Bind manufacturer evidence and revisions to structured device facts, symbol, footprint, order, capabilities, local circuitry, physical obligations and operating limits. Extracted facts remain untrusted until independent review and negative tests.
- Track proposed, qualified and withdrawn versions. Invalidate dependent approvals on material change. Exercise the Phase F frozen-consumer protocol only in independent custody.

**Exit:** one new device usable in multiple surrounding circuits through facts and local support alone, or an explicit missing abstraction and measured integration cost. No level-4 claim without blind testing.

## 12. Phase K — electrical-to-physical contracts

- Trace decoupling, switching hot loops, analog separation, copper/current, continuous returns, pairs, RF exclusions, thermal paths, programming, connector access, mounting and enclosure requirements through placement, routing and export. Reuse existing contracts and fail closed on lost bindings.
- Verify the delivered board and archive independently, including DRC-clean mutations that violate a functional constraint. Return actionable local physical conflicts without silently changing the electrical graph.

**Exit:** prove applicable obligations on promoted power and controller designs; report failures against both approved and original denominators.

[Phase K diagnostic](phase-k-2026-12-18/README.md): measured two existing public reference boards, including independently regenerated archive plots. DRC-clean mutations failed access, local distance and filled-return checks. The reference boards do not replace approved cohort runs. No new physical transfer claim.

## 13. Phase L — engineering diagnosis and targeted repair

- Classify conflicts as allocation, incompatibility, missing qualification, ambiguity, stock, placement, routing, infeasibility or bounded-search exhaustion. Attach minimal offending owners, quantitative evidence and allowed remedies.
- Repair only affected assignments or physical regions. Preserve accepted siblings, named orders and user decisions. Recheck dependent approvals, stop repeated failures and account for every attempt and cost.

**Exit:** demonstrate local recovery and terminal stops with replayable evidence and no silent substitution or unrelated regeneration.

[Phase L diagnostic](phase-l-2026-12-18/README.md): local BOM and wiring repairs preserved unrelated units and named orders. A stock refusal through the session returned the BOM diagnostic without dispatch or a change to saved state. Physical failures still require local placement or routing work; they do not authorize an electrical rewrite.

## 14. Phase M — independently operated evaluation infrastructure

Build a separate evaluator against public disposable examples. Keep developer access out of the operating account, provider keys, transcripts, logs, corpus, expected solutions and individual results. Submit immutable revisions through a one-way interface; release aggregates only after both runs and a complete denominator audit.

- Separate curator, blinded feasibility reviewer, runner, judge and release authority. Freeze scope, qualification, provenance, scoring, exclusions, matched controls and budgets before exposure. Use the Phase E pilot gate: 30 novel feasible inputs across three families, 30 familiar matches, ten additional pairs and ten distinct stops (90 cases per revision).
- Require an external cumulative spending gateway with worst-case reservations before dispatch, concurrent and retry accounting, and unresolved charges held. Reject unbounded calls. No spending or hidden generation during infrastructure development.
- Use disposable isolated workers, append-only exposure receipts, deterministic artifact checks, explicit independent adjudication and retirement of every exposed cohort. Keep reviewed engineering transfer separate from raw-brief product fulfilment.

**Exit:** independently verify custody, denial, budget and failure preservation with public examples before handing execution to the custodian. Neither a public diagnostic nor a successful pilot substitutes for confirmation.

## 15. Standing rule for every subsequent change

A failed board is diagnostic evidence, not a request for a new board generator. Include in review: the missing engineering fact or violated invariant; where it belongs; the smallest failing example; a different beneficiary; a negative control; measured gains, losses and unknowns; and any new special case. For legitimate device-specific work, cite the device evidence and explain why it cannot be shared. Require explicit review of fixed assemblies and exceptions. Reject production dispatch on benchmark IDs, prompt fragments, expected output graphs or project identities. Never weaken a validator to raise yield.

**First handoff:** deliver the Phase A matrix and baseline, the Phase B public controls and split specification, and one ranked recommendation for Phase C. Do not start by adding another complete board. At each subsequent handoff retain the revision pair, reproducible commands, private evidence locations, decision and next unresolved dependency.
