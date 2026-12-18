# Phase A — what actually composes?

**2026-12-18 · `2a3185c34f7c4f54c5b658caf28efb16892a3101` · public development evidence only.** [Parent plan](../compositional-generalization-2026-12-18.md). No generator changes, live requests, sealed inputs, native builds or release decisions.

**Finding:** there is a working open solver, but the original 34 do not measure its transfer. All 18 supported fixtures matched complete reviewed assemblies before open search. In a separate public panel, independent contact checks found reusable behavior in indicator branches, GPIO, a single EEPROM and regulated delivery. Those are bounded construction results, not four qualified families of finished boards. We have not demonstrated level 3 on unseen designs.

## Reading the capability matrix

[Versioned matrix](inventory.csv) · [47 reviewed dispatch probes](inventory-case-evidence.jsonl) · [17 open construction graphs](panel-evidence/)

The 527 rows are **not 527 capabilities**. Filter by `entry_type` and join `related_row_ids` before counting. The matrix distinguishes implementation identity, version, electrical envelope, required neighbors, exclusions, evidence and owner. Its `baseline.json` product references mean the `historical` member of the corresponding case. Test references labeled `not_run` are navigation, not evidence.

| Inventory layer | Observed scope |
|---|---|
| Construction | 81 recipe versions and 46 lowerers across 122 constructor identity groups. Registration alone does not establish selection. |
| Device evidence | 312 reviewed records, 308 identity groups. A matching order is not a circuit. |
| Reviewed assemblies | 16 fixed and 5 parameterized. Nine assembly identities account for ten historical Wiring successes because the ornaments share one. |
| Circuit library | 67 current references linked to recipes and 67 historical bundles. `kicraft/server/circuit_library.py` renders reference cards; manifest and hash checks do not establish new routing or open composition. |

The matrix conservatively assigns independent status only to the two exact blocks with the full bounded trial pattern: `led-current-resistor@1` and `switch-input@1`. A family can transfer for **one** device while its recipe remains unverified for repetition. The 501 unverified rows include assets, parts and untested versions, not 501 failures. The five-family panel is a purposive sample, not an exhaustive permutation of the registry.

All 18 supported reviewed graphs passed construction-only crossing, physical-realization and contract checks **without sourcing**. Nine of 13 additional dispatch controls also constructed. Examples: the 24 V ESP32-C3 relay assembly matched two and four outputs, not five; the S3 temperature assembly matched four buttons at 29 V, not 30 V. These are measured envelope boundaries, not proof of arbitrary assembly or physical impossibility. Do not substitute the 18 unsourced results for the committed results below.

## 1. What the frozen regression actually exercised

[34-case record](baseline.json) · [Historical orders, holds and versions](historical-orders.json) · [Dependency versions](dependencies.txt)

| Outcome, all 34 retained | At run time | At last recorded retail observation |
|---|---:|---:|
| Validated Wiring with sourcing and resume | 0 | 10 |
| Inconclusive electrical assessment: supplier evidence | 18 | 8 |
| Material clarification | 14 | 14 |
| Incompatible operating limits | 1 | 1 |
| No qualified composition established | 1 | 1 |

Both candidate runs returned nonzero: neither met the required 18/18. The first used the real clock (report completed 01:37 UTC). The second used the **same bytes**, at the latest recorded retail timestamp, **2026-12-17 16:04:13 UTC**, not a different time per design. The 900-second retail window (`kicraft/parts_library/lcsc_retail.py:59,168`) had expired for every cached observation at run time. At the historical cutoff 64 orders were inside the window. The first cited orders for the eight remaining stops were already 936–1,146 seconds old. No inferred stock-outs, no extension of freshness, no assertion that these were the only blockers. The badge's three orders were unknown, not evidence of the old below-floor verdict. Earlier 18/18 evidence used a different snapshot; this comparison cannot establish a compiler regression against it.

The frozen runner builds typed inputs from named parts, constraints and obligations, not interpreted service graphs. `kicraft/eval/electrical_candidate.py:307-375` preselects complete compositions before `probe_project`; unresolved cases do not get an unrestricted product-session attempt. Of 18 complete matches, 16 used reviewed modules (both ornaments share one) and two used passive builders. The other 16 did not match completely. `kicraft/server/resolution.py:645-653` returns a complete selection **before** calling the open solver. The ten successful receipts used 17 distinct versioned constructors, no topology proposals. Reuse inside a reviewed board is not evidence that the system chose the combination independently.

`baseline.json` retains the original support class, no-inventory baseline, composition entry probe, both first boundaries, reasons, eliminations, violated obligations, committed stages when observed, engineering checks and graph hashes. `independent_checks` is the run-time map; apply `historical_independent_delta` for the replay. All 419 downstream acceptance predicates remained unverified in both runs. The successful electrical checks are separate. The runner's zero losses are relative to its empty-catalog baseline, **not** the December 15 archive. Its compatible control constructed; the ambiguous and out-of-envelope controls declined without diagnostics, not proven targeted refusals.

### Paired transaction trace: `hex-env-sensor`

1. The reviewed fixture supplies BME280, Qwiic, power indicator and hexagonal outline. `kicraft/server/composition.py:431` selects `kicraft/design/reviewed_environment.py:32`. `kicraft/eval/electrical_pilot.py:20-108` starts from typed Intent, parks for operating consent and supplies the explicit benchmark confirmation, not an inferred answer.
2. `kicraft/server/session.py:434` enters `electrical_session.py:714-852`. With expired evidence, C1 (`C66501`) is the first retail refusal at Architecture. No new stages committed. The consent-pending state stayed byte-identical; all 18 at-run supplier stops preserved state.
3. At the historical observation the same assembly commits all five stages. `bme280-i2c-target@1` and `qwiic-i2c-connector@1` realize six parts. J1 pins 1–4 map to ground, 3.3 V, SDA and SCL; U1 pins 3/4 are SDA/SCL, U1.5 is grounded and U1.2 high. `reviewed_environment.py:223` checks the actual component and connection groups. The graph `ded25cb2…` matched the receipt; re-entry committed nothing and preserved state. Host pull-ups and operating limits were approved assumptions, not sensor-independent discoveries.
4. [Sensor controls](sensor-controls.json): removing only the outline still selects the assembly. Removing only the indicator leaves the sensor and port unresolved. The builder requires all three physical roles. Switching controllers, repeating the sensor or sharing with an EEPROM did not close the open graph. These probes stop before procurement. The missing LED dependency and the missing standalone sensor implementation are distinct from an address collision.

## 2. Public open-construction panel

[28 exact inputs, expectations, first boundaries, graph digests and witnesses](panel.json). These are intentionally diagnostic, not a random sample. The path was `resolve_composition` → `resolve_topology` without a project or provider → `reviewed_filter._construct` → independent checks of emitted parts and contacts. This tests construction before sourcing, not a committed session. All 17 constructed graphs matched on replay. The independent checks rejected a removed indicator, swapped EEPROM SDA/SCL and a rail overloaded by changing the required load.

| Candidate | Constructs | Expected resource stops | Gaps | Evidence and limits |
|---|---:|---:|---:|---|
| Rail indicator | 4 | 0 | 0 | L1–L4: voltage and inlet substitution, repeated independent limiters; P5/P7 exercise shared current. |
| GPIO | 5 | 2 | 1 | G1–G8: two AVR controllers, repeated inputs and combined channels. G4 exact CH32 fails functional-spec default attribution, not pin exhaustion. |
| I²C EEPROM | 4 | 1 | 2 | I1–I7: one 24LC256 transfers between supplies/controllers and shares pins with GPIO. Two targets lack distinct address proof on both controllers. |
| I²C environmental sensor | 0 | 0 | 2 | E1/E2: no eligible standalone BME280 path for these inputs. Four sensors never reach address allocation. |
| Regulated delivery | 4 | 1 | 2 | P1–P7: AP63203 nominal points and aggregate load below/at/above the 1 A ceiling. Input range and repeated regulation remain open. |

**21/28 matched the declared development expectation:** 17 constructions and four specific rejections. The raw five `reject` rows include G4, a gap. The other six gaps comprise two missing-address proofs and four open proposals. A safe stop can still reveal missing capability. No claim of general electrical impossibility follows from a bounded search.

### Actual session controls, not just construction

[14 typed session observations](sessions.json) used the historical supplier cutoff. Inputs are public and overlap the panel conceptually; **do not pool denominators**. The first ten use `tests/test_topology_solver.py:46`'s `intent(*devices, vin=…, out=…)` helper. The four additional inputs retain their explicit source. `intent` is the saved projection; submitted `source` or helper arguments take precedence for reproduction. All began without a complete reviewed match. From isolated `ConversationState(intent=…)` plus matching `brief.txt`, invoke `run_session` after Intent through Wiring with automatic defaults, zero retries and a client factory that refuses proposal work. No provider interpretation was tested.

- **Constructed and resumed:** direct terminal delivery at 5 V and 12 V had the same two-terminal connectivity but different assignment digests. With an explicit 3.3 V output, `topology_solver.py:361-367` derives regulation without a regulator request. `resolution.py:662-722` validates and pins the assignment. The realized MCP1700 input is U1.3 on VIN, output U1.2 on VOUT, ground U1.1, with separate input/output capacitors. USB-C substitution instead uses two 5.1 kΩ CC pull-downs and passes VBUS to the output. All four saved Wiring, matched graph and sourcing checks and resumed unchanged. This is evidence of actual open composition, not a thermal or USB compliance claim.
- **Rejected:** two EEPROMs reach `topology_solver.py:278-281` without proof of distinct addresses; 100 buttons exceed controller capacity. Both stop at Architecture without changing state. Four other sessions stop on retail evidence (three indicator cases and one EEPROM). The terminal bank needs a proposal; its quantity wording is not proof of three separate housings. No fallback was dispatched.
- **Input controls:** the helper's output-voltage field alone was not grounded in the brief. Two prose variants without the corresponding `constraints` were also rejected. The explicit counterparts above include both. All ten non-successes remain in the record; these are separate diagnostic controls, not an improved first-attempt score.

## 3. Ranked barriers and next decision

1. **Comparable supplier evidence is the measurement blocker.** Before comparing revisions, obtain a separately authorized, coherent observation window covering every required order, or report the affected rows as inconclusive. Preflight identity, timestamp, minimum order and stock before expensive execution. Keep the constructor-only lane independent. Never combine favorable observation times into one pass rate.
2. **The regression suite bypasses open search.** Add a separate public service-graph lane with actual session commits and route labels (complete assembly, solver assignment, proposal). Keep the original 34 unchanged. Match known and novel structures for resource pressure; keep holdouts private and untouched until both revisions are frozen.
3. **First engineering slice: qualify a standalone I²C target and make address/pull-up ownership explicit.** Separate BME280 support from the mandatory LED and host assembly without deleting the reviewed implementation. Prove one target on both controllers before testing two. Reuse the same bus rule for 24LC256 strap choices, checking emitted contacts, programming pins, aggregate pull-ups and supply limits. A repeated fixed address must reject; four BME280s require proved separate segments or a specific stop. Do not prescribe a multiplexer when it is not independently qualified. `topology_solver.py:408-415` currently requires fitted target pull-ups; the reviewed Qwiic profile relies on the host. This difference must not be erased by assuming missing resistors.
4. **Then separate the G4 semantic failure from power-domain limitations.** Preserve exact CH32 identity and inspect why an explicit obligation became a default. For power, distinguish a nominal input from the whole required range and one converter from independently owned branches (`topology_solver.py:69-96,348-375`). A nominal 24 V pass is not a range proof.

**Decision:** proceed to Phase B measurement work, not a new board family or a level-3 claim. The panel demonstrates useful composition below procurement. It does not establish three independently qualified end-to-end families for the sealed pilot. No correction to the generator or sourcing policy was made.

## Reproduction boundary

Detached non-serving clone; isolated empty homes and temporary projects; no `.env` or inherited provider credentials. Python 3.12.3, bytecode off, hash seed 0 for the two frozen runs, default compiler bounds (including 256 search steps), no retries or native stage, 180-second process ceiling for each frozen invocation. `electrical_offline.isolate()` denies network and provider calls. Both runs recorded zero attempts. SHA-256 inputs and manifest are in `baseline.json`; dependency versions are an environment inventory, not a portable lock. Supply matching private snapshots, not live projects or a ledger.

1. In a fresh isolated environment run `python -B -m kicraft.eval.electrical_baseline BASE.json` with empty inventory.
2. Run `python -B -m kicraft.eval.electrical_candidate --baseline BASE.json --catalog ASSEMBLY.sqlite3 --retail RETAIL.json --output RUN` once at run time. Use another output directory and `--as-of 1797523453.2309415` for the historical comparison. Do not refresh, edit timestamps, relax gates or use `--native`. Wall-clock freshness is not reproducible by replaying at a later date.
3. For the construction panel use the submitted `input` in each record as an `IntentSlot`, without authored topology. Set `autonomous=True` in `resolve_topology`, with no project root and empty proposals. Compare normalized parts, contacts and per-case witnesses rather than treating a nonexception as success. The panel hash covers the complete `panel-evidence/<id>.json` file, not the transaction's electrical graph digest. Replay and mutations are evidence for this public panel only. Full workspaces and raw supplier caches are private, not part of these artifacts.
