# Phase E — public decision, 2026-12-18

**Hold the level-3 claim.** Keep deterministic I²C segmentation. It solved three additional combinations in the same engineering family, but we have no independent withheld Wiring cohort and no fresh briefs. These measurements do not authorize a confirmation run, release, fabrication, supplier refresh, model calls or deployment.

## Prespecified test beyond the development panel

[Manifest](transfer-manifest.json) · [All 16 trials](transfer.json). Before running either policy, the public manifest was frozen at byte SHA-256 `aeef4f91780adff16414f435e561cbe49f28992b18a9e3dcb76b437aeee70bb7`. The only intervention was whether to allow the compiler's deterministic switched-bus retry after direct assignment failed. Same component knowledge, source, 30-second limit per input and policy, independent contact checks, no inventory or provider. A trial is one compiler invocation, not one internal search step. These combinations were specified by developers, not independently withheld.

| Measure | Direct only | Segmentation allowed |
|---|---:|---:|
| Verified feasible constructions | 3/6 (50%) | 6/6 (100%) |
| Both sides and preserved obligations verified | 0/3 (0%) | 2/3 (67%) |
| Correct specific stops | 1/2 (50%) | 2/2 (100%) |
| Invalid acceptances | 0 | 0 |

The change was one to three BME280s. Both GPIO contexts passed: ATtiny412 with two buttons and a driven LED, and ATtiny1614 with two rail LEDs and a button. The remaining context added two writable memories to the ATtiny1614. All three larger designs gained a verified graph; no smaller design was lost.

**Why the memory pair stays failed:** the frozen pair scorer requires each EEPROM's SDA/SCL nets to be the controller's own nets. On the larger member, the independent witness instead traces controller pins 8/9 through U7 pins 23/22 to channel 1 (6/7) and channel 2 (8/9). Each EEPROM has WP grounded and address 0x50 on its own segment. This satisfies the construction witness, not the stricter direct-net pair predicate. No rescoring. Before a new study, qualify an end-to-end path predicate with crossed-channel, enabled-together, wrong-address and disconnected-controller mutations. Preserve direct-only constraints when specified.

The four-button ATtiny412 case stopped on pin exhaustion only with segmentation enabled. Direct-only stopped on address exhaustion first, the wrong diagnostic for that control. Both stopped the 17-sensor case on insufficient addresses. That diagnostic does not explain the exact nine-channel requirement. This is **one related cluster**, not three independent families; no interval or unseen rate can be inferred.

## Frozen public comparisons

[Construction manifest](manifest.json) · [Phase B baseline](../phase-b-2026-12-18/construction.json) · [Current evidence](construction.json) · [Decision](construction-decision.json)

| Measure | Phase B | Phase E replay |
|---|---:|---:|
| Verified constructions | 23/37 (62%) | 28/37 (76%) |
| Expected outcomes, including stops | 27/37 (73%) | 32/37 (86%) |
| Complete counterfactual pairs | 3/8 (38%) | 4/8 (50%) |
| Correct required stops | 4/5 (80%) | 4/5 (80%) |
| False stops on required constructions | 8/31 (26%) | 4/31 (13%) |
| Invalid acceptances | 0 | 0 |

Two EEPROM gains (I6/I7) and three environmental gains (E1/E2/E3); no change in GPIO, direct delivery, rail indicators or regulated delivery. The B→E comparison includes **both knowledge and rule changes**. Only the separate policy experiment above holds knowledge fixed. None of the 23 verified baseline graph digests changed. I1–I4 added segment evidence without changing the old witness values. All 37 outcomes and graphs match Phase D. G4 still rejects default attribution, P3 lacks range qualification, P4/P10 lack repeated regulator branches and E4 requires the session's cable question. These failures remain in the denominator.

`delta_95` is a conservative weighted Hoeffding interval for paired changes (−1 to +1). Groups connect family, ancestry, group IDs, paired variants and the frozen split's graph relations. Correlation inside each group is unrestricted; independence between groups is an assumption, not something labels prove. With six public clusters, even the +13.5 percentage-point construction change has a full −100 to +100 point bound. One cluster or no data gives null. No significance claim.

[Session manifest](../phase-b-2026-12-18/session-manifest.json) · [Historical inventory](../phase-b-2026-12-18/inventory.json) · [Phase B sessions](../phase-b-2026-12-18/sessions.json) · [Current sessions](sessions.json) · [Decision](session-decision.json)

The six reviewed cases matched 3/6 → 4/6 outcomes, but **verified Wiring stayed at 2/6**, both assisted by preapproved operating conditions. D1/D2 retained identical graphs and witnesses. G8 correctly rejected pin demand. E4 gained a specific cable clarification. P7 requested current even though construction detects the overload. E1 timed out; do not infer stock or wiring failure. The archived observation time was `1797523453.2309415`. Six original interpretations were unavailable, not six model failures. No fresh denominator, familiarity gap, physical delivery or bench result is available. The historical 34-design regression is a separate [Phase A artifact](../phase-a-2026-12-18/README.md), not part of this paired run.

## Engineering cost and special cases

The Phase C/D production scope spans 17 distinct modules: 2 device recipes and 15 shared design/server modules, including the shared I²C allocator, identity and recipe registries, validation, power-range rules, solver, policy and session path. This is the union of the work, not a per-device cost. Both integrations needed shared engineering changes. Qualification work included BME280 mode, straps and bypasses, and TCA9548A contact order, reset, pull-ups, switch resistance and firmware conditions. No trustworthy per-device engineering or qualification hours were recorded; both are unknown, not zero. No new fixed board assemblies or board-specific dispatch exceptions were identified in these slices. Device-specific selection checks, the switch safety gate and fabrication hold remain necessary for all consumers. Phase E changes evaluation only. Do not infer facts-only adaptation.

## Decision rules and next study

`composition_cohorts decision` uses the same pinned manifest, private path restrictions, double-exposure receipts and exclusive output rules as `compare`. Only a private freeze declaring `stopping_rules.pilot` can qualify. This object names `shared_rule`, `motivating_family` and `knowledge_review_sha256` (a curator's evidence digest for equal component knowledge and policy, not proof by itself). Declare one attempt, matching `timeout_s` in rules and settings, offline reviewed sessions, a common inventory receipt and development references. The freeze rejects undersized pilots before exposure. Never use the public manifest as the private cohort. Anonymous family/change indices are in first-appearance order for the curator; do not release the mapping. Individual records stay with the curator.

Predeclare the next **independent pilot**, not a confirmation, around shared resource assignment under competing obligations. Use three independently reviewed families: onboard shared-bus sensing (motivation), controller I/O contention, and independently loaded power distribution. Require at least ten feasible novel compositions per family (plan five new pairings and five new structures each), each with its own complexity- and pressure-matched familiar control, ten additional withheld intervention pairs and ten distinct specific-stop controls. Review numerical bounds and necessary independently qualified primitives first. If qualification or coverage is insufficient, stay diagnostic. Do not relabel the three contexts above as three families. Freeze independent references, both clean revisions, review evidence, the stock window, original responses where authorized, user consent and the stopping policy before either revision sees the cohort. Log hours for shared engineering and device qualification separately, plus exceptions, fixed assemblies and affected consumers per integration.

Advance **only to independent confirmation** after a net first-attempt structural Wiring gain overall and in two non-motivating families, no lost regression or familiar first-attempt evidence, no new invalid acceptance, no accepted required stop, no decline in complete pairs, and no unresolved reviewed evidence. Inspect all losses privately. Saturation requires a new, harder freeze. A positive pilot alone is never proof of repeatable transfer. Product fulfilment needs a distinct consented fresh-request set through original interpretation, not reviewed answers. Before spending on a private pilot, investigate the reviewed E1 timeout and P7 current attribution; they are earlier barriers than layout. No physical phase was run.

## Reproduction

Use the [Phase B isolated environment](../composition-measurement-phase-b.md) and set `PYTHONPATH` to the non-serving checkout. Both public revisions share base `2a3185c34f7c4f54c5b658caf28efb16892a3101`; use the recorded distinct source fingerprints, not HEAD alone. The candidate fingerprint is `8fad912629fc37343b7c4de98ba35a4b0674f82a475913fe92a496df7cd62982`. Reproduce the policy study with two separate processes and independently record the printed pin. A changed source requires a new freeze, not editing the old manifest.

```sh
python -B -m kicraft.eval.composition_transfer freeze "$OUT/transfer-manifest.json"
python -B -m kicraft.eval.composition_transfer run "$OUT/transfer-manifest.json" "$OUT/transfer.json" --expected-sha256 "$PIN"
python -B -m kicraft.eval.composition_cohorts decision --public "$MANIFEST" "$BEFORE" "$AFTER" "$OUT/decision.json" --expected-sha256 "$MANIFEST_PIN"
```

For the archived construction comparison the manifest pin is `c9083d5a3c965df36da241970ad09d33d4ea2db59707977b9a2d329d770fb2b2`; for sessions use `315f5f29c7ab8e192b1f66b0634ca901c1f305513296550f3275bae235569c2f`. Use the corresponding baseline and current reports linked above. Do not rerun private exposures.
