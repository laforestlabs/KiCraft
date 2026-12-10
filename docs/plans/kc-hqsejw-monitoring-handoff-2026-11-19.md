# KC-HQSEJW — historical monitoring and repair verification

The monitoring observations below are historical (2026-11-19). The terminal
failure was a naming-contract exception in native synthesis, not a measured
hardware failure.

The repair uses two isolated witnesses: the original topology for USB P0 and
BOM performance, and a reconstructed circuit for bounded electrical operation
and native four-layer routing. Changed parts, regulator selection, and stock
in the reconstructed circuit are not latency gains. This is engineering
review only: no production deploy, service restart, provider canary,
manufacture, or writes to project 1189.

**Verification outcome:** automatic replay still returned 6. Separately,
the actual hand-tuned four-layer board passed the native physical,
USB and bench-power checks. Its manual engineering-review ZIP is
identified below; it is not proof of automatic replay. Runtime changes
remain in the isolated candidate; only this handoff was changed in
the production checkout.

## Historical run

- Board: **KC-HQSEJW**, project **1189**, account directory **1**.
- Stem: `ESP32S3_DEV_BOARD`.
- Run ID: `p1189-a115b121373a466ebcb1f5a03c5f6be6`.
- Workspace: `/home/kicraft/.kicraft/projects/1/1189`.
- Started: `2026-11-19T21:54:51.445414+00:00`.
- Terminal event: `2026-11-19T21:57:39.786481+00:00`, status `failed`,
  stage `synthesize`, failure kind `unattributable`, retryable `false`.
- Build job: **380**, exit code **1**. Support report: **903**.
- Recorded project cost at termination: **$0.015833963**.
- Build log recorded code `876fc0a3b0dd`, branch
  `simplify/bom-wiring-pipeline`; these describe that run, not necessarily the
  checkout at the start of the next session.
- Intent, functional spec, architecture, BOM, and wiring committed. Electrical
  review completed with three warnings. Placement and routing were not reached;
  there is no evidence of a completed/fabrication-ready board.

Original brief:

> An ESP32-S3 module development board with a 24 V DC screw terminal, a
> Qwiic/STEMMA QT I2C connector, a 6-pin 0.1 inch header, a reset button, and a
> secondary status LED. Use a four-layer stack-up.

### Durable evidence

All paths below are relative to the workspace unless absolute:

- `provenance.jsonl`: stage transitions, warnings, traceback, terminal status.
- `.kicraft/state.json`: committed design, recipe ownership, electrical review,
  and per-stage timing. At the end of monitoring it held 38 BOM parts: 33
  recipe-owned and 5 lowerer-owned.
- `.kicraft/build.log`: full synthesis traceback.
- `.kicraft/synthesis_check.json`: failed `Native synthesis` check, exception
  message, empty offender list.
- `.kicraft/build_gate.json`, `.kicraft/build_meta.json`: build outcome metadata.
- `.kicraft/sourcing_validation.json`, `.kicraft/bom_prices.json`: retained
  sourcing evidence. The receipt flags catalog age and U1's unverified assembly
  stock; D2 has no selected LCSC ID. This is not evidence of general availability.
- `/home/kicraft/.kicraft/accounts.db`: read-only project/build-job records.
- `/home/kicraft/.kicraft/spend_ledger.db`: read-only `stage_attempts` and
  `stage_runs`, filtered by the exact run ID above.

The old schematics exist, but the failed attempt has no sidecar, project file,
or PCB. Old output is not evidence of emission by the failed attempt.

Browser limitation: opening `https://kicraft.io/p/1189` in the available isolated
browser redirected to login. The existing browser relay reported an incompatible
version. Owner UI behavior was not visually verified; findings came from live
processes, logs, persisted state, and read-only database queries. No authentication
bypass or session-state editing was attempted.

### Historical USB failure

```text
ValueError: mcu_esp32_usb: USB pair names require matching _DP/_DM suffixes
```

Observed call chain:

```text
kicraft/design/cli_app.py:_cmd_build_impl
  -> _run_synth_with_freshness
  -> kicraft/design/synthesize.py:run
  -> kicraft/design/synthesis/autoplacer.py:write_autoplacer_json
  -> usb_routing_contracts
  -> segment
```

At investigation time `autoplacer.py:240-241` required:

```python
pn.endswith("_DP") and nn == pn[:-3] + "_DM"
```

Both the MCU and connector selected identical public bindings:

```text
usb_dp = USB_D_PLUS
usb_dm = USB_D_MINUS
```

Selected constructions:

- `esp32-s3-mini-1-minimal@1`, instance `mcu`, native USB enabled.
- `usb-c-usb2-device@1`, instance `mcu_esp32_usb`, connector series resistors
  disabled because the MCU construction owns the series pair.

Persisted connectivity showed:

- `USB_D_PLUS`: R4 pin 2 and U3 pin 4 (in separate same-name connection records).
- `USB_D_MINUS`: R3 pin 2 and U3 pin 6 (likewise).
- MCU-side internal nets ended in `usb_raw_DP` / `usb_raw_DM`.
- Connector-side internal nets ended in `usb_conn_DP` / `usb_conn_DM`.

The captured architecture draft has typed `mcu.usb_dp` / `mcu.usb_dm` ports.
The exception proves a naming mismatch, not a polarity swap. The installed
routing frontend discovers pairs by name; the existing geometry solver and
final copper audit are two-layer-only. Deleting the suffix assertion or
renaming final copper would not fix the construction contract.

### Historical loss of failure ownership

`provenance.jsonl` ended with:

```text
[recover] none: the failing check has no owning stage mapping
run_finished: failure_kind=unattributable, retryable=false
```

The synthesis check used only the generic name `Native synthesis`; offenders
were empty. A specific USB routing invariant was lost behind a generic exception.

### Historical electrical findings

Electrical review reported three warnings (missing I²C bias, direct 24 V power
entry, and unprotected exposed I²C); none caused the synthesis failure.

#### Qwiic I²C pull-up ownership

Evidence: `I2C_SDA` / `I2C_SCL` connect MCU U1 directly to Qwiic connector J4;
there were no board-side pull-ups in the complete committed BOM/netlist.

Known implementation anchors in `kicraft/design/lowering.py`:

- `_qwiic_connector` (around line 1672) supplies the connector pinout only.
- `_i2c_pullups` (around line 2399) already computes a resistor pair from supply
  voltage, bus speed, and capacitance. Reuse it rather than introducing a second
  sizing convention.

#### Exposed 24 V power entry

Evidence: J3 feeds `VIN24` directly into U2 and the input capacitors, with no
reverse-polarity protection or transient clamp. U2 is TPS54331DDAR. The
[28 V IC operating maximum](https://www.ti.com/product/TPS54331) is not a board
or surge rating. No overstress was measured.

#### Qwiic ESD protection

There is no dedicated ESD protection at J4; USBLC6 U3 protects USB, not Qwiic.

### Historical latency and accounting

| Stage | Wall seconds | Completed-child CPU seconds | Recorded provider drafting calls |
| --- | ---: | ---: | ---: |
| intent | 5.003 | 0.547 | 1 |
| functional_spec | 11.807 | 0.557 | 2 |
| architecture | 17.241 | 5.768 | 1, plus a separate audit decision |
| BOM | 94.402 | 53.205 | 0 |
| wiring | 1.206 | 1.059 | 0 |

The 67.996 s between the last BOM work-unit event (`21:55:51.922623Z`) and
`stage_done` (`21:56:59.919037Z`) is a `provenance.jsonl` gap, not inactivity
or proof of a silent owner UI. `part_queries.jsonl` records 31 `retail_stock`
queries tagged project `1189` in that window, including zero-stock candidates.
A hit is an answer, not evidence of network transport. The recorded CPU metric
is `_child_cpu_s`: completed child processes, not the Python driver, and
potentially contaminated by concurrent jobs.

The read-only manifest microprofile found 735 active bundles, zero broken:
full verified load 2.492 s wall / 2.195 s process CPU; direct lookup of this
BOM's 15 prefixes found the same nine digests in 0.016 s wall/CPU. That was not
a full BOM baseline.

Architecture emitted `attempts=2`, `drafts=2`, `first_draft_accepted=false` with no
semantic repair and no defect codes. Its ledger instead showed:

- One `normal` architecture drafting call to `openai/gpt-6-luna`.
- One `draft_audit` decision call to `typesafe/jev-1.13`.

BOM and wiring succeeded deterministically with `attempts=0`, `drafts=0`,
`first_draft_accepted=false`; persisted status also had `provider_ok=false`.
Those false values should not imply a failed first draft/provider call when none
was made.

The draft and audit together cost $0.009098058; the architecture stage row
reported $0.009002550, omitting $0.000095508. The project total is a different
scope.

## Repair decisions and verification gates

1. **Preserve the evidence; baseline first.** Hash the listed source evidence
   into private scratch and verify it again at delivery. Profile the untouched
   deterministic `drive_stage(..., "bom", ...)` on the recovered draft with
   empty downstream slots. Profile the Python driver and real CLI children
   separately. Keep snapshot, cache age, retail transport and policy comparable;
   report controlled stock replay separately from real checks.
2. **USB identity and diagnostics.** Canonicalize typed receptacle/native-PHY
   bindings before BOM expansion and on direct architecture ingress, including
   inter-sheet nets. Preserve internal and bridge names; refuse ambiguity or
   collision. A saved expanded mismatch requires explicit reconstruction.
   Verify the original three ordered segments, both connector orientations,
   typed polarity, exact parser discovery and negative cases. Check the actual
   normalized native graph before writing schematics. Preserve current typed
   ownership in CLI, recovery, support, provenance and live/reopened owner view.
   Compiler invariants must not spend a recovery call or offer blind retry.
3. **Qwiic.** Derive bias ownership from bound contacts and actual fitted
   resistors per bus, not per connector. Default to 3.3 V Standard-mode, up to
   100 kHz and 400 pF total per line when the fitted resistance supports it.
   Verify worst-case rise/sink bounds and parallel bias; a weaker valid pair
   can reduce the load limit. External bias is an explicit assembled-bus
   dependency for both lines. No dedicated ESD protection; connect with power
   off under controlled handling. Verify endpoints, rail, sharing, sizing,
   and rejection of conflicting or incomplete bias.
4. **Power.** Target a restricted 24 V bench source (22.8–25.2 V steady,
   ≤27 V peak, correct polarity, 1 A source limit, power-off mating).
   For the unpinned design select `ylptec-k7803m-3v3-bench-1a@1` only when
   typed load, fabrication and assembly constraints fit. Its SIP and specified
   capacitors are catalog identities, not live stock promises. On 3V3 reserve
   600 mA MCU, 10 mA onboard and 300 mA combined accessories, ≤150 mA per port;
   90 mA headroom to 1 A, ≤100 µF added capacitance, 15–40 °C natural
   convection. Verify actual cap/feed/return paths and ratings; no reverse/surge
   rating or guaranteed board-level 1 A delivery. Bench acceptance remains
   start/stop at 22.8/24/25.2 V, load/radio steps, capacitive start and 40 °C
   full-load thermal run: scope VIN, ESP and port voltage (3.05–3.55 V target),
   and CHIP_PU ≥50 µs after stable power; no resets or hiccup. Share facts in
   owner assurance, root schematic notes and the engineering-review ZIP.
5. **Native four-layer review.** Use calculated nominal JLC04161H-3313
   (`jlc04161h-3313-usb-review-v1`), USB F.Cu-only with no USB vias and a common
   continuous, plated-GND-anchored In1.Cu reference. In1/In2 are GND;
   other routing uses F/B. Preserve native project/rule custody and antenna
   keepout, and audit the saved promoted PCB and separate native refill.
   Verify actual domains, copper, launches, anchors, impedance/continuity/skew,
   full DRC, physical gate, review ZIP and digests with the strict real router.
   Success is replay rc 9, `review_required`, no `fab_zip`, no fabrication
   approval. A scratch route or ERC is not a fresh provider electrical review
   or evidence of thermal, transient, EMI, ESD, or sourcing qualification.
6. **BOM work and provider metrics.** Remove measured repeat manifest
   verification with commit-scoped lookup; preserve fitted identities, ownership,
   stock/receipt semantics and failures. Emit actual concurrent local-work steps,
   stream allowlisted child progress on stderr, keep one stdout JSON object.
   Track logical drafts, corrective subset, audits and reconciliation per
   drive after admission; settle every POST once, apart from uncertain exposure.
   Keep provider completion and first-draft applicability nullable, and check
   the same result in state, journal, SQLite, reports and owner tabs. No legacy
   yield backfill.
7. **Private owner smoke and delivery.** Launch NiceGUI privately; log in as a
   fixture owner, observe live progress, typed failure, reopen and review-only
   success at `/?project=<private id>`. `/p/1189` was the community view, not
   this check. Retain review artifacts and evidence; recheck the original
   manifest and record actual commands, diffs, results and unresolved limits.

## Execution record

- Private work area: `/tmp/kc-hqsejw.qapDipMk` (0700). The baseline and
  candidate source snapshots include existing working-tree edits; no service
  state, credentials, account or spend database was copied. The shared catalog
  snapshot, `inputs/catalog.sqlite3`, is read-only and retains its source mtime
  (`2026-11-06 05:09:59.516197575 +0000`).
- `sha256sum -c /tmp/kc-hqsejw.qapDipMk/source-evidence.sha256` from the
  original workspace passed for all ten files at capture.
- Extracted 4,624 bytes using the run/sequence-filtered `jq` command. The
  untouched normalizer recovered `mcu.usb_dp=USB_D_PLUS` and
  `mcu.usb_dm=USB_D_MINUS`, matched by `mcu_esp32_usb`; the connector has no
  series resistors. `baseline-run/state.json` was seeded only with committed
  `project_stem`, `intent`, `functional_spec`, and `architecture`.
- `kicad-cli version`: 9.0.9. The local strict frontend's Git base is
  `f6fa93122db463ff3f3a1617605c69f7959d2cd9` with an existing working-tree
  overlay. Git HEAD alone does not identify the frontend's behavior.
- Untouched baseline command: `isolated baseline baseline-run measure.py bom`
  (absolute paths under scratch). This drove the real BOM stage, prep and
  commit subprocesses with retail enabled and a client refusing provider
  access. Committed 38 parts with zero provider attempts: 114.422 s wall,
  28.177 s driver CPU, 62.347 s completed child CPU. `baseline-run/measurement.json`,
  `progress.jsonl`, `part_queries.jsonl`, and three `*.prof` files preserve
  the trace. Manifest hash calls: 4,854 in the driver (21.964 s cumulative),
  809 in prep (4.030 s), and 3,236 in commit (14.518 s). Sourcing ran five
  times in the driver (29.561 s inclusive) and once in the commit (61.359 s);
  retail `_fetch` accounted for 4/26 calls and 1.995/10.339 s respectively.
  The catalog-age and U1 assembly-stock warnings persisted.
- USB-only witness: normalized the captured answer, then ran
  `stage-commit architecture .kicraft/state.json --slot-file architecture-slot.json
  --invalidate-downstream --no-archive`, `drive_stage` for BOM and wiring, and
  `synthesize .kicraft/state.json generated --no-archive` in `usb-witness`.
  The first scratch synthesis exposed a stale sidecar variable after changing
  the emission signature; the corrected run completed (ERC zero errors;
  netlist faithfulness 135 pins). The baseline and USB-only witness match on
  the normalized 38-part identity, SKU and owner projection (SHA-256
  `290240cdbe03434017c85b76a6d5832723acd566dd8b941a5ab91804967578f3`).
  `kicad-cli sch export netlist --format kicadsexpr` wrote `usb-witness/native.net`.
  It proves J1 A6/B6 → U3.3, A7/B7 → U3.1, U3.4/6 →
  R4.2/R3.2 on `USB_MCU_ESP32_USB_DP/DM`, then R4.1/R3.1 →
  U1.24/U1.23. Pinned `find_differential_pairs` on the native seed PCB
  returned exactly one ordered pair for each of the three segments, with
  exactly two halves for each discovered base/style. This seed is not routed.
  The focused USB identity, architecture, recipe and routing-adapter
  selection passed 111 tests in scratch.
- Strict frontend preflight with bounded-launch capability passed when called
  with the explicit scratch routing config; frontend 0.20.2, native router
  0.20.1, trace schema 1. `router-preflight/runtime.json` and
  `router-preflight/frontend.sha256` identify the tested implementation.
- Negative native `build --engineering-review --no-archive` checks ran on
  disposable circuits: locked-pin defect, editable typed binding, and
  expanded pre-cutover state each returned 5 with a distinct typed owner.
  An old schematic was preserved; no PCB was emitted. A later abort did
  not reuse the previous failure check. The focused native/driver selection
  passed six tests, including a nested compiler fault stopping after its
  first dispatch. The initial recovery policy selection passed 27 tests.
- Direct `synthesize` also returned 5 on an actual changed locked
  U3.4 net; `usb-failure/.kicraft/{synthesis_check,build_gate}.json` retain
  the compiler row and failed gate, with no native design files emitted.
  Owner reducer/reopen checks passed for typed and legacy failures. No
  authenticated browser verification has been made yet.
- Qwiic-only electrical witness (`qwiic-witness`): normalized and committed
  architecture, then ran deterministic BOM, wiring, and native synthesis
  with the original converter. The new `qwiic_bias_qwiic` owner fitted R15/R16,
  each 2.2 kΩ ±1%, 0603 `C4190`. Schematic export proves J4.3/SDA ↔ U1.6
  and J4.4/SCL ↔ U1.5, with the corresponding on-board pull-ups.
  The calculated resistance bounds, not bench readings, are 2,167–2,233 Ω
  including a 0.5 percentage-point temperature allowance; at 400 pF the
  worst-case rise calculates to 0.757 µs. The native gate proved one bus and
  ERC reported zero errors; the netlist check covered 139 wired pins.
  Qwiic architecture cases: 9 passed; focused lowerer, artifact and
  architecture cases: 26 passed. This circuit change is not a BOM speedup.
- Separate bounded electrical reconstruction (`reconstructed`): the
  preserved draft normalized to `ylptec-k7803m-3v3-bench-1a@1`; direct
  `stage-commit architecture`, deterministic BOM/wiring, `synthesize
  --no-archive`, and KiCad 9.0.9 schematic netlist export all completed.
  The native gates covered 101 wired pins, with zero ERC errors.
  `reconstructed/native.net` proves J3.1 → VIN24 → C4.1/U3.1, J3.2 →
  GND → U3.2/C4.2/C5.2, U3.3 → +3V3 → C5.1/U1.3/J2.6/J4.2,
  and VBUS only feeds the receptacle and its ESD component. J2.1–4 remain
  logic; J2.5 is return. SW1 bridges EN and return; the independent boot,
  indicator and Qwiic paths remain. The fitted SIP module and the 10 µF
  50 V and 22 µF 16 V capacitors resolve to C22749779, C89632 and C385906.
  D1 is still an unpinned LED; U1 (C2913206) passed the retail identity
  check, but its assembly stock is unverified. The final sourcing receipt
  is `reconstructed/.kicraft/sourcing_validation.json`: its catalog was
  13.76 days old, not a fresh assembly-availability promise. The
  root schematic contains the source/ambient/load limits and bench checks.
  Recipe/profile selections and review-only policy were separately tested.
  This is schematic evidence, not bench-load, surge, thermal or routed
  power-delivery evidence.
- Controlled original-circuit BOM comparison: both runs drove the real
  unsourced 38-part commit from the frozen architecture, with the same catalog,
  initial cache copies, frozen retail TTL clock, and exactly the same 30
  recorded retail requests (zero paid calls). Only the retail transport was
  replayed. The separately measured live baseline above is not used for the
  speedup. Wall time: 104.763 → 56.470 s. Driver CPU: 28.157 → 9.179 s.
  Completed-child CPU: 63.273 → 40.607 s. `compute_content_hash` calls fell
  from 4,854 → 812 in the driver and 3,236 → 9 in `stage-commit`; `stage-prep`
  stayed at 809. Construction and aggregation were 0.002 s and 0.043 s
  inclusive in the changed driver. The full normalized BOM comparison is
  empty, and sourcing validation differs only in receipt timestamp and
  reported catalog age. Profiles, transport IDs and receipts:
  `baseline-control/` and `optimized-control/`; one overlapping candidate
  sample timed out and was not used. The bench reconstruction was not timed
  as a performance improvement.
- Four-layer seed survived KiCad 9.0.9 load/save with the exact JLC04161H-3313
  material stack, inner power-layer types assigned to GND, 0.50/0.25 mm
  minimum fan-out via dimensions, and the ESP antenna rule area spanning all
  four copper layers. First actual `replay --quality good --seed 0
  --engineering-review --usb-bounded-launches --no-fab --no-archive`
  returned **6**, not review acceptance. The pinned router refused the
  connector's front-side coupled launch swath in all explored leaf rounds,
  and the MCU leaf's copper pads were 0.05 mm from the antenna datum
  against the placer’s 0.30 mm edge inset. The regulator leaf was produced.
  No promoted board, reviewed ZIP or routed DRC claim resulted from this
  attempt. See `reconstructed/replay-four-layer.log` and the retained
  hierarchical `round_0001/solve_execution.json` and leaf router logs.
- Narrow native follow-up: the regulator leaf proved all four via-free
  F.Cu converter/cap tracks at ≥0.50 mm; center distances 4.019–4.472 mm,
  paths 4.129–5.418 mm. No downstream or assembled-board claim. Moving the
  ESP antenna datum inboard by the measured pad-edge deficit preserved the
  normal pad inset; the real MCU leaf placement-only run completed.
  The connector leaf routed at the stock connector-to-clamp pose with
  25 µm pin-grid registration. Pinned F.Cu/In1 model: 0.225 mm width,
  0.250 mm gap, 86.098 Ω nominal; both bounded contacts <1.90 mm,
  minimum measured P/N edge gap 0.285311 mm, zero USB vias. Ordinary nets
  were intentionally not routed in that differential-only trial.
- Authenticated owner UI observed on a private NiceGUI loopback service
  with a temporary verified/consented account. The original private fixture
  exposed a missing CLI-only reopen link from the native failed check to the
  owner card. The current failed gate now binds both state and check SHA-256.
  Open and reload via `/login`, My Projects and `/?project=1` showed exactly
  one `usb_contract_compiler_invariant` at Synthesize, `owner=compiler`,
  `U3.4` and the canonical P/N names, with Contact support and no blind
  Rebuild action in the workspace. Screenshot:
  `owner-ui2/reopened-typed-synthesis.webp` (local scratch owner, not `/p/1189`).
- The private owner’s normal Continue action streamed real BOM work live:
  `Working locally: Checking catalog and retail sourcing` appeared at
  4/4 units before `stage_done`. Private provenance records sourcing start
  (seq 38) and done (seq 39); the terminal BOM row is deterministic,
  zero drafts, zero audit calls, $0 settled. The deliberately frozen
  pre-cutover circuit then stopped at wiring with
  `usb_contract_rebuild_required`, not another provider call. Separately,
  the real driver with a controlled HTTP transport settled a first draft
  plus audit to $0.009098058; the authenticated Architecture tab reopened
  with `1 draft · 0 repairs · 1 audit · 0 reconciliations`. A true repair
  measured `2 draft / 1 repair / 1 audit`, $0.018100608, and not first-draft
  acceptance. This is fixture-accounting verification, not new paid
  provider activity. Screenshots: `owner-ui3/live-bom-sourcing.webp` and
  `owner-ui3/reopened-audit-counts.webp`.
- Full replay attempt 2: eight routed leaves produced; parent promotion did
  not start. Its cohort guard correctly rejected a source fingerprint
  change while unrelated telemetry code was still being edited. A separate
  immutable routing source snapshot is used for the next complete replay.
  The independently inspected connector pose has signed skew about −1.198
  mm in orientation A and 0 mm in B. The P alias can take a physical shortcut
  at the B6 landing; the N alias crosses the length of B7. Six successful
  differential-only placements had 1.161–1.199 mm of orientation spread.
  One common downstream correction cannot bring both within ±0.5 mm.
  Router receipts alone are not evidence that the final audit will pass.
- Full replay attempt 3, from the frozen candidate snapshot, returned **6**
  in 582.74 s. All eight leaves were routed, accepted and pinned. All three
  parent rounds stopped because the connector pair was already routed in
  the stamped leaf copper. The pinned router correctly did no work and
  emitted no route receipt; the adapter could not treat that as proof.
  Evidence: `reconstructed/replay-round3.{log,rc}` and each round's
  `parent_execution.json`.
- The candidate now independently checks stamped bounded pad-local copper
  before deciding whether to reuse it. Passing that check does not supply
  a coupled-main, reference-plane, or whole-chain witness. Running the
  corrected adapter on the saved composed parent proved the connector
  link, then exposed the next refusal: `connector_mcu_series`
  (`USB_MCU_ESP32_USB_DP/DM`), `bounded-launch-unroutable`. The same strict
  main pair failed on that placement even without ordinary pre-routed
  copper. The saved MCU launch also failed the independent pair-gap check.
  Evidence: `reconstructed/parent-native-followup/certified-parent.log`,
  `composed.krt-usb-02.router.stdout.log`, and
  `main-pads-and-connector.router.stdout.log` in the same directory.
- Native DRC on the **diagnostic partial** PCB, using `kicad-cli pcb drc
  --format json --severity-all --all-track-errors`, reported 23 unconnected
  items and 54 other violations (46 dangling vias and eight silkscreen
  items). Its saved and independently refilled audits both rejected the
  missing filled In1 reference, open USB main, and MCU launch gap. The
  four local regulator links survived parent composition, but the VIN/3V3
  trunks and plated common return did not pass. Paths:
  `reconstructed/round3-partial-drc.json` and
  `reconstructed/generated-round3/ESP32S3_DEV_BOARD/ESP32S3_DEV_BOARD.usb-routing.receipt.json`.
  No `physical_ok`, review acceptance, review ZIP, or owner success view
  was observed. No fabrication approval or artifact was issued.
- The routed connector leaf does not imply that retrying the parent will
  satisfy the contract. A viable next geometry
  must balance the two receptacle orientations, preserve a constrained
  F.Cu escape from both ESD outputs to the full-width corridor, and prove
  the MCU launch and power/ground closure on the actual filled parent.
  Do not relax the 0.5 mm skew, gap, reference, or assembly checks.
- A separate geometry-only diagnostic tried the pin-compatible
  [ST USBLC6-2P6](https://www.st.com/resource/en/datasheet/usblc6-2.pdf)
  on KiCad's generic SOT-666 footprint. It retained the actual composed
  pad positions elsewhere but removed inherited copper; it was not a BOM
  substitution or assembly-qualified layout. The strict main route again
  returned `bounded-launch-unroutable`, now reporting the VBUS pad among
  the launch obstacles. The exact ST C15999 row also had zero assembly
  stock in the frozen catalog. No equivalent-package catalog row was
  substituted. Log: `reconstructed/parent-native-followup/compact-clamp-diagnostic.log`.
- A separate native fragment kept the stock USBLC6-2SC6 and tried
  mirrored F.Cu escapes from U2.4 and U2.6. Each has a 0.884 mm narrow
  lead, a 0.831 mm full-width transition, and a 4.000 mm paired straight
  at 0.225 mm width / 0.250 mm gap. The independent pair-span checker
  accepted that local geometry. The only KiCad DRC items on those tracks
  were the two intentional open continuation ends. This is evidence that
  the stock clamp's local escape can be laid out, not a strict-router or
  complete USB witness: the pinned bounded frontend starts from declared
  pads, and no coupled continuation, reference fill, connector skew
  closure, or complete board was demonstrated.
  Evidence: `reconstructed/parent-native-followup/stock-clamp-escape.native.json`
  and `stock-clamp-escape.drc.json` in the same directory.
- A second diagnostic added bounded, grid-aligned starts at the actual
  ESD and series-resistor contacts. The pinned strict full-width
  continuation connected both members on F.Cu, with zero USB vias,
  polarity swaps or fallback. KiCad DRC showed no items on that main
  pair. The independent USB audit correctly rejected it anyway: the
  starter copper met the 0.250 mm gap, but the router's added copper
  narrowed it to 0.220190 mm at the nearest points, with four failing
  track-pair comparisons. The board's ordinary DRC did not enforce that
  stronger USB spacing. This was an isolated continuation test, not
  acceptance by the bounded router or the full replay. It isolates a
  concrete next repair: preserve the proved launch geometry while routing
  the continuation at the required gap through bends and joins.
  Evidence: `reconstructed/parent-native-followup/coupled-anchor-diagnostic.log`,
  `dual-anchor-gap.json`, and `dual-anchor-result.drc.json`.
- On a disposable copy, replacing the crooked join at the first turn
  with the intersections of the original parallel straights restored
  the required 0.250 mm copper gap. That exposed a separate false
  rejection in the independent auditor: it treated neighboring entries
  in KiCad's track list as electrically adjacent. The four-layer
  checker now uses shared same-layer endpoints for that test and still
  rejects physically consecutive unpaired pieces. Fifty USB copper
  tests passed. The corrected diagnostic passed native main-pair
  width/gap and pad-to-pad continuity checks, with 15 coupled intervals
  and 57.354501 / 57.338981 mm P/N lengths. KiCad reported no DRC item on
  those conductors. This verifies only the clamp-to-series segment:
  the correction is not integrated into strict replay, and connector
  orientation skew, MCU launch, plane, power, and assembly checks for the
  complete board are unresolved. Evidence: `mitered-main-audit.json` and
  `mitered-main.drc.json` in `reconstructed/parent-native-followup`.
- A separate diagnostic moved the existing R3 by (+0.50, −0.125) mm
  and R4 by (0, −0.125) mm, leaving the ESP footprint fixed. It proved
  both F.Cu resistor-to-ESP links against the same 1.90 mm bound:
  1.824 mm positive and 1.625 mm negative in the local copper graph,
  with no KiCad DRC findings on the measured tracks or resistor pads.
  This placement has not been combined with a rerouted ESD-to-series
  pair and does not resolve the connector orientations or board power.
  Evidence: `mcu-launch-diagnostic.log` and `mcu-launch.drc.json` in
  `reconstructed/parent-native-followup`.
- A combined diagnostic joined all three USB segments on one native
  board. Each passed the local geometry and pad-continuity checks; no
  KiCad DRC findings named a USB track. The complete board still had 86
  unconnected items. Its two USB-C insertion orientations measured
  −0.951770 mm and +0.246233 mm signed skew, respectively; a common
  change cannot fit both inside ±0.50 mm. Native pour built four
  zones. Both saved and independently regenerated In1 fills failed
  the same reference-coverage check under the main pair; the region
  includes three positive-track spans near the converter VIN terminal.
  No board-level power proof passed. This is still a diagnostic, not
  a review artifact. Evidence: `combined-usb-diagnostic.log`,
  `combined-usb-refill.log`, `combined-usb.drc.json`, and
  `combined-usb-reference-gap.json` in `reconstructed/parent-native-followup`.
- Moving the main pair's turn 0.60 mm away from the measured void
  removed the reference failure on a scratch copy. Both the saved and
  independently regenerated pours now prove one continuous In1.Cu GND
  island under all three USB segments, physically anchored at J3.2.
  The same saved and refill proofs still rejected connector orientation
  skew; bench-power proof remained false and 36 items were unconnected
  overall. Evidence: `plane-reroute-diagnostic.log`,
  `plane-reroute.drc.json`, and `plane-reroute-diagnostic.usb-routing.receipt.json`
  in `reconstructed/parent-native-followup`.
- A connector-only geometry change lengthened the A6 route without
  changing either contact's net, the footprint, or any rule. Both the
  saved board and the independent KiCad refill passed the complete USB
  geometry audit, including both plug orientations and the common In1
  reference. Signed skew: −0.380435 mm and +0.246233 mm. No DRC items
  were reported on the changed connector tracks. This hand-tuned
  diagnostic still has 36 unconnected items and fails the bench-power
  test, so it is not a reviewed board or automatic-replay result.
  Evidence: `connector-skew-tune.log`, `connector-skew-tuned.drc.json`,
  and `connector-skew-tuned-diagnostic.usb-routing.receipt.json` in
  `reconstructed/parent-native-followup`.
- Restoring the actual ordinary-net leaf copper exposed one original
  2.700 mm F.Cu GND track that intersects the new pair near the clamp.
  KiCad reported four shorts, all against that same ground track, and
  21 unconnected items before refill. The joint routing diagnostic
  restarts from the combined geometry without that conflicting track;
  the reference/return and USB checks must be rerun after ordinary
  net routing. Evidence: `merged-native-leaves.drc.json` in
  `reconstructed/parent-native-followup`.
- The ordinary-net router then connected VIN24, 3V3, the four GPIOs,
  I2C, and LED, retaining the verified 0.50 mm bench-power paths.
  Filling this actual output exposed a KiCad 9 binding issue: detaching
  the old pour-only zones with `Remove` invalidated track iteration on
  a rule-only input. Deleting the obsolete zones with `Delete` fixed
  the real output; the focused repeated-pour regression passed.
  The saved result passed bench power but had one unconnected ground
  zone item. It introduced new 3V3 and GPIO vias within 0.576 mm of
  the USB main centerline, interrupting the In1 reference on the saved
  board and on refill. Evidence: `ordinary-diagnostic-route.log`,
  `ordinary-filled-audit.log`, `ordinary-filled-diagnostic.drc.json`,
  and `routed-reference-failure.json` in `reconstructed/parent-native-followup`.
- Rerouting ordinary nets with a temporary via-only reservation around
  the USB reference corridor produced a diagnostic that passed the
  complete USB and bench-power audits, including independent refill.
  KiCad still found one unconnected ground-zone item and two physical
  errors: an R3/R4 courtyard overlap and one pre-existing CC1 via in
  the temporary reservation. The reservation does not waive final
  DRC. Evidence: `drill-reserved-route.log` and
  `drill-reserved-filled-diagnostic.{drc.json,usb-routing.receipt.json}`
  in `reconstructed/parent-native-followup`.
- A further 0.20 mm R3 shift did not clear the courtyard overlap and
  introduced a 0.0968 mm GPIO-to-pad clearance versus 0.153 mm required.
  Guarded ground finishing did not converge and left a ground-zone
  connection unfinished. The full USB and power audits still passed
  on that variant, but it is not better than the previous diagnostic
  on total DRC and was not promoted. Evidence:
  `assembly-and-ground-diagnostic.log` and `assembly-and-ground.drc.json`
  in `reconstructed/parent-native-followup`.
- The final manual witness separated the resistor courtyards by moving
  R4 outward 0.325 mm and rerouted the conflicting GPIO1 segment. The
  isolated ground region contained the clamp's real U2.2 contact, so it
  could not be discarded. Opposite off-pad plated landings gave U2.2
  a ground connection and let the ordinary router move VBUS to a route
  that no longer crosses it. Removing the one redundant back-side
  ground trace cleared the local via collision; fresh fill and DRC
  still found zero opens. Removing ten DRC-identified unused vias and
  the 15 exposed unloaded track ends did not change connectivity.
- `physical-clean-verified.kicad_pcb` passed `_verify_routed_board` with
  `physical_ok=true`, zero shorts, unconnected items, courtyard overlaps,
  antenna keepout findings, or unproven dangling copper. Both saved and
  independent refill passed USB and bench power; full native DRC had
  zero errors and eight silkscreen warnings. USB orientation skew was
  −0.310831 and +0.315837 mm. Native connector-facing and antenna-edge
  checks passed; the board has exactly the 24 native BOM references.
  Independent native schematic export compared all 101 physical wired
  contacts and all 24 fitted footprint names against the PCB, with no
  differences. KiCad's optional raw parity mode reports 52 net and 24
  footprint spelling warnings from the schematic sheet paths and
  footprint-library prefixes. The comparison proved one-to-one net
  identities before stripping those namespaces; it did not rename
  the board or waive an electrically mismatched contact.
- `reconstructed/parent-native-followup/manual-review-witness/ESP32S3_DEV_BOARD/ESP32S3_DEV_BOARD_manual_review.zip`
  contains the exact verified board (SHA-256 `998726b440352999309c322849fb5a0afe595f55264b0bf3a22d8679d929215b`),
  schematics, verification receipts, the draft warning and
  `operating_interfaces.txt`. Verified ZIP integrity and PCB bytes;
  no Gerber, drill or fabrication archive is present. ZIP SHA-256:
  `ecb1d387945d15651f1594beb4c6e8ebbde2fcccc42705fccf7eb9cbe6300116`.
  This is a manual native witness, not a successful `replay`, a promoted
  owner artifact, or assembly/fabrication approval. The pending work is
  to make the compiler and router reproduce these constraints on a clean
  replay and observe the resulting review-only package in the owner UI.
- The isolated adapter now stages the proved temporary via-only
  reference reservation automatically between accepted USB passes and
  ordinary-net routing. All 11 pinned four-layer routing integration
  cases passed. A separate real ordinary-net reroute of the reconstructed
  target, using the new helper on the accepted USB copper, preserved the
  saved and refilled USB reference and passed bench power again. It does
  not prove automatic launch placement or a clean `replay`.
  Logs: `native-reference-reservation-tests.log` and
  `reconstructed/parent-native-followup/automatic-reference-reservation-witness.log`.
- `manual-to-auto-layout-contract.json` records the verified board's
  physical differences from the automatic parent stamp. Only R3 and
  R4 changed pose. The clamp's GND contact retained its offset plated
  return; the VBUS escape retained a front trace but the temporary
  VBUS via was unloaded and was removed. These measurements are
  layout evidence, not a production shortcut for certifying a replay.
- The isolated leaf placer also now derives the characterized stock
  ESP32-S3 and 22 Ω series-resistor pose from the declared physical
  terminals. A native stamp on the reconstructed board reached
  1.608 and 1.625 mm terminal spans and a measured 0.025 mm courtyard
  gap, with no resistor courtyard violation. This verifies the
  placement contribution, not yet the whole automated USB route.
  Evidence: `automatic-series-pose.log` and
  `automatic-series-pose.drc.json` in `reconstructed/parent-native-followup`.
- The exact fresh replay from the prior frozen candidate retained all
  eight routed leaves, but all three parent rounds failed at the strict
  ESD-to-resistors pair, returning 6. It did not include the subsequently
  tested series-resistor pose. In a separate test, the pinned router
  used that new pose and passed independent native proof for both links
  (1.731/1.762 mm bounded local copper). This advances the MCU end;
  the parent still needs to generate the proved clamp launch and
  connector orientation tuning automatically.
  Logs: `automatic-replay-witness/replay.log` and
  `reconstructed/parent-native-followup/automatic-series-route.log`.
- A second clean replay, now including the proven resistor placement,
  again returned 6: all three parent rounds failed to attach the strict
  coupled main route to its pads. Native logs report
  `bounded-launch-unroutable`, not a short or swapped pair. The parent
  used the intended resistor-relative-to-module placement; its overall
  clamp-to-module position differs from the hand-routed witness, so
  copying the witness copper would not be valid. See
  `automatic-pose-replay/replay.log` and
  `reconstructed/parent-native-followup/automatic-pose-parent-comparison.json`.
- On a copy of that **new automatic parent**, pad-relative starter
  geometry let the strict pinned router connect the main pair without
  a via or fallback. Its raw output pinched the spacing to 0.167310 mm
  and failed the independent check. Replacing the two launch turns
  with paired intersections of their existing straight portions
  recovered a 19-interval passing native main route, with no DRC
  finding on it. This is a diagnostic on the automatically placed
  board, not integration into replay; the other nets were deliberately
  removed for the test. The two corrected pad-to-pad lengths are
  40.188495 / 40.499953 mm, so this placement must be tuned as a whole
  USB chain rather than reusing the hand-routed witness's timing.
  Logs: `automatic-parent-launch-anchors.log` and
  `automatic-parent-miter.log` in `reconstructed/parent-native-followup`.
- A scratch-only prototype also recovered those two turns directly
  from the saved track graph: it followed each native starter's free
  end, found the first parallel continuations at the required pitch,
  and joined their supporting lines. No board coordinates were
  supplied. The output independently passed the same 19-interval main
  proof and had no KiCad DRC finding on that pair. This verifies the
  turn-selection strategy before it is wired into the automatic
  pipeline, not a passing automatic replay.
  Evidence: `automatic-turn-geometry-witness.log` and
  `auto-turn-geometry-witness.drc.json` in `reconstructed/parent-native-followup`.
- With the starter generator wired into the private adapter, the
  previously failing automatic parent ran the real strict pin-to-pin
  main route and the ordinary router. Its KiCad DRC had zero opens and
  zero errors. Eight inherited, compiler-owned vias were still reported
  as dangling warnings; the promotion cleanup must prove their removal.
  The In1 reference audit also found that the positive trace crossed
  the clearance void around the plated `J2.6` +3V3 header contact.
  This was not a signal short. A measured translation of the complete
  paired bend, including the approaching diagonal, cleared the void
  without changing pair spacing and passed the native USB audit after
  fresh fill. The partial translation of only the bend did not pass.
  Logs: `automatic-integrated-parent-r2.log`,
  `automatic-shift-missing-reference-shapes.log` and
  `automatic-entire-reference-bend-translation.log`.
- Independent paired-centerline verification now follows actual
  connected track centerlines on the reviewed front-only stack.
  The connectivity graph still accepts proved finite-width contact;
  the geometry proof no longer treats a corner-overlap shortcut as a
  replacement for the physical corner. The existing 50 native USB
  checks passed (`usb-native-centerline-regression.log`).
- The route-derived bend correction identified `J2.6` from native
  geometry. With the real compiler ownership receipt, cleanup removed
  20 unused copper objects; the independent physical gate then passed,
  including saved and refilled USB, both bench-power states, and zero
  unproven dangling copper. Plug-orientation worst skew was 0.478454 mm
  and the common In1 island bonded to U3.2. The production promotion
  checks on that diagnostic copy also placed all 20 legend items and
  cleared native antenna, connector facing, footprint and castellation
  checks. This is not yet a clean replay or an owner package.
- An intermediate clean run using the initial starter implementation
  pinned all eight leaves but returned 6 when alternate native
  placements lacked a recognized paired join. Their first valid
  continuation was rejected based on its full length, not the distance
  from its start to the launch. The fixed matcher now proves both
  saved arrangements: 20 and 9 coupled intervals, with worst
  orientation skew 0.478454 and 0.488331 mm. Evidence:
  `automatic-stock-replay/replay.log` and
  `automatic-multi-placement-corner-proof.log`.
- A later generation-bound fresh-synthesis replay still froze the first
  matcher and returned 6 at the same step. Its saved native route passes
  the corrected matcher without any reroute (19 coupled intervals,
  0.478158 mm worst orientation skew). A fresh replay from the exact
  frozen synthesis is using the corrected matcher with no cached leaves
  or prior routing. Its input PCB has 24 footprints and no copper.
  Logs: `automatic-reference-replay/replay-owner.log`,
  `automatic-ref-replay-fixed-main-readback.log`, and
  `automatic-frozen-owner-replay/seed-input.sha256`.

  The owner-bound replay used the normal CLI with generation `0`,
  `--quality good --seed 0 --engineering-review --usb-bounded-launches
  --no-fab --no-archive`, and the copied `.kicraft/state.json` plus
  `generated` output directory. It did not copy `.experiments`, leaf
  pins, route results, or promotion receipts. Scratch launch environment:
  `isolated` with the frozen source name and private workspace name;
  `KICRAFT_ATTEMPT_GENERATION=0` was set inside that allowlisted process.

- The owner archive checker had not admitted the new bench/Qwiic
  operating sheet or the native project rule file and expected only the
  USB warning line. The producer and owner verifier now share the exact
  warning bytes; the owner path conditionally requires the operating
  sheet and matches it and the rules to the current attempt’s source
  bytes rather than bypassing verification.
  The focused owner/release run passed all 24 selected cases
  (`owner-review-archive-regression.log`).
- The clean, generation-bound replay recomputed all eight leaves and
  accepted parent rounds 2 and 3. It promoted round 3, with 24/24 parts,
  all 20 legends, zero shorts, zero opens, zero courtyard collisions
  and zero antenna keepout findings. It returned **7**, not **9**,
  and produced no review archive. The final verifier failed to resolve
  the same pinned runtime used during route. The corrected verifier
  read the real saved and refilled copper and found two return-plane
  voids at J2, an inherited unused boot trace, and a +3V3 finite
  contact width failure. The other completed round also had a return
  void and did not meet the bench supply path requirements. A simple
  lateral pair shift cleared the return plane but infringed clearance
  to C4/C5, so none of the shifted boards was promoted.
  Evidence: `automatic-frozen-owner-replay/replay.log`,
  `automatic-candidate-delivery-recheck.log`, and
  `automatic-selected-parent-repair-witness.log`.
- Native verification now resolves the preflight's pinned-runtime
  defaults without altering submitted electrical rules. Full-width
  same-net track corners no longer create false short-cut necks in
  the width audit when native copper already proves a wide path.
  This exception does not apply to via annular contacts; the real
  remaining offset via is still rejected. All 30 selected native
  width/runtime controls passed (`native-current-and-review-regression.log`).
- Re-running the real compose driver with the characterized saved
  placement inputs produced a physically eligible parent without
  hand-editing copper. Normal compiler cleanup removed 20 items;
  the saved/refilled physical and local copper validators agreed.
  The parent search now tests a private copy after that same cleanup
  before ranking four-layer review candidates. The two previously
  accepted but physically invalid routes were rejected; the characterized
  route passed, and none of the input PCB bytes changed. This profile
  keeps native candidate selection independent of ordinary
  open-count-only seed growth. A new cold replay is the acceptance
  test for that integration, not the direct compose run. See
  `characterized-parent-probe/compose.log` and
  `automatic-native-selection-proof.log`.
  All 23 ordinary congestion, scheduler and parent copper-custody
  controls passed (`native-parent-selection-regression.log`).
- **Accepted clean replay:** `automatic-eligible-owner-replay/replay.log`
  returned **9** (`review_required`) in 647.10 s. It started with the
  hash-matched, unrouted 24-footprint synthesis, rebuilt all eight
  leaves, rejected round 1 for open connections and round 2 for
  0.522880 mm USB orientation skew, and promoted the native verified
  round 3. The final board has 24/24 footprints, 20/20 requested
  legends, zero opens, shorts, courtyard/antenna findings or dangling
  copper, and eight silkscreen warnings. The native schematic export
  matches all 101 connected pads across 23 one-to-one nets. Both saved
  and independently refilled PCB passed USB and bench power. The two
  USB orientations measured −0.478454 and +0.209093 mm P−N length
  difference against the unchanged 0.50 mm limit.
- The real owner workspace at `/?project=1` on the private loopback
  service showed **Draft ready — USB fabrication confirmation needed**.
  Signed in as the fixture owner, I clicked the editable-source button
  and received the exact replay ZIP (2,321,526 bytes); the action
  survived page reload.
  No fabrication download was offered, and the same source endpoint
  returned 404 without an owner session. The archive has the editable
  PCB and schematic, verification receipts, operating limits, and the
  draft notice, with no Gerber or drill export.
  ZIP SHA-256 `f81973ded8ff68fc2ab8b1bd5f5f99ac9be3d83b86cda8638b44374554bb418a`;
  PCB SHA-256 `3cf5cf5fd96cbd2e3d9a4bbfbb994fa3766a793771f60fadf0ab8b94d41b0629`.
  See `owner-adoption-proof.json`, `owner-browser-proof.json`,
  `owner-review-reopened.png`, and native netlist/DRC in the replay
  directory. No production deployment or paid provider work occurred;
  all ten original project hashes matched again.
- The isolated regression matrix (`final-regression.log`) ran 1,993
  cases: 1,977 passed and 16 failed. The new identity proof initially
  rejected the already reviewed STM32F103C8T6 USB peer; it now verifies
  the connector-owned series pair and the existing PA12/PA11 contacts
  (33/32). Four old RP2040 assertions expected BOM-only recovery where
  the frozen baseline already requires reconstruction from architecture;
  the tests now assert the existing route. The follow-up run from the
  scratch source CWD passed all 78 selected cases, including the KiCad
  library fixture that needs that CWD. The separate multi-ADC reference
  remains rejected by the unchanged TPS54331 gate: it requests 5 V on a
  recipe with a 7–28 V admitted range. All 11 related cases failed on
  the frozen baseline as well; no converter gate was relaxed. Logs:
  `usb-contract-followup.log` and `baseline-adc-regression.log`.
- The unpublished implementation is in `candidate/`; `candidate.patch`
  is a separate source diff against `baseline/`, not a PCB release package.
  `candidate-patch.files` lists the changed files. `retained-evidence.sha256`
  covers the patch, selected measurements, native diagnostics and owner
  screenshots. Check it from the scratch root. The private browser
  witness service and tab were closed. Temporary credentials and
  throwaway verification drivers were removed after sealing the evidence.
  This work did not restart production or use a paid provider.
