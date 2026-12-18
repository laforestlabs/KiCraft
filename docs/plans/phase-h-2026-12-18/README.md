# Phase H — independent branches and shared current planning

**First slice implemented. No change in release authority.** [Public construction report](public.json) compared with the [Phase F candidate](../phase-f-2026-12-18/candidate.json). Source is the development worktree based on `ae4fb52d1decc2fa7d412b29487846560c4eab17`, not that commit alone. Reported source fingerprint `d73b983c9d121d92fecb3d7d6b80a2839684b368cbbeed0ede07d573ee637093`. Not a frozen comparison or a private evaluation.

## Second slice — scoped power search and replay

[Integrated public run](integrated.json) on `22594f4cf18344a7761a5c9039abaeed1d506a75`: 29/37 verified constructions, 33/37 expected outcomes, 4/8 matched pairs. All 37 case, input and predicate hashes match the Phase F controls. P4 changed from unsupported to verified; no other witness or outcome changed. All four remaining misses are retained: G4 and P3 rejected, E4 and P10 unsupported. Additional capabilities beyond the first slice did not improve this frozen public score. This is a regression comparison, not an estimate of unseen performance.

On the same development base, explicit DC delivery services now bind separate original voltage, current and optional regulator IDs. Distinct terminals default to distinct regulated nets; a shared regulator is an explicit relationship, not a consequence of matching voltages. A typed input-current maximum constrains simultaneous demand. Search enumerates monotonic registered conversion paths in increasing stage count, propagates available static output endpoints forward and current demand backward, then reconsiders infeasible allocations. An exhausted budget is not a proof of infeasibility. A separate check reconstructs ownership and demands from the derived architecture. Input range and installed-operation evidence remain release gates, not defaults.

New public diagnostics (not additions to the frozen 37):

- Decoded a 12 V input, 2 A ceiling, 3300 mV/400 mA sensor outlet and 5 V/800 mA fan outlet. Both converter power pins, switch/inductor connections and separate physical terminal contacts were checked on the constructed BOM. Reordering claims, swapping equal-voltage outlets, breaking a return, joining competing supplies and contradicting a transfer direction have explicit controls.
- From 12 V, requesting an MCP1700T-3302E/TT at 3.3 V/40 mA inserts a 5 V intermediate rail. At 5 V, a 200 mA output under a 180 mA input ceiling prunes the linear solution. The AP63203, AP63205 and TPS54331 corners and the four-switch crossover are electrical screens, not installed thermal or transient results.
- In an empty workspace with the Phase B archived supplier snapshot and network disabled, the mixed-output and cascade attempts stopped at sourcing: `C3225X7R1H226M250AC` absent from that catalog. No substitution or qualification inferred. An earlier synthetic input missing the stated voltages asked for clarification; a later one missing its explicit constraints failed at projection. Those were not Wiring passes.
- The complete 5 V → 3.3 V test with an explicit MCP1700T-3302E/TT, shared 20 mA and 30 mA outlets, and retained constraints reached Wiring after test approval of the proposed operating conditions. Reopen returned the same graph digest. The receipt kept a fabrication hold. The same 75 mA local circuit refused 40 + 40 mA despite a higher device headline. This was an assisted, historical-stock regression, not live availability or independent review.

Run `pytest tests/test_power_search.py tests/test_power_budget.py tests/test_power_envelope.py tests/test_power_input_range.py tests/test_owned_delivery_intent.py` with KiCad and offline mode. Search does not infer unowned local loads, galvanic isolation, arbitrary source sharing, non-monotonic conversions or missing environmental evidence. No blind trial or hardware.

## First slice — baseline comparison

## What changed

- `topology_solver.py` can construct a bank with explicit independent branches, a common setpoint, shared return and one identified output terminal per regulator. Matching quantities alone are insufficient. The same assignment and validation path constructs the devices, local networks and net bindings. No new board template, part order, solver permission or witness rule. Unassigned current, extra local loads without a branch, isolation, paralleling and placement requirements are not silently satisfied.
- `stage_semantics.py` binds actual positive nets, registered input reservations, external strip allocations, pixels and owned delivery demand. `power_budget.py` propagates simultaneous demand upstream after settling every child, checks intermediate converter and series ratings, detects mixed cycles and competing producers, and feeds the existing PD source checks. Repeated disclosures of one delivery current are not additional loads. The implementation participates in the electrical approval fingerprint.
- A series device adds its local draw and forwards downstream demand. Linear recipes now declare their behavior at the shared factory. The 5% linear allowance, 80% switching efficiency and 95% protected-input voltage are planning assumptions only. An inclusive input reserve is a floor, not an added copy. Standalone converter inputs retain the conservative full-load estimate; an internal converter with missing consumption evidence retains at least its full-load estimate. Unknown consumers on a series path require repair. Positive headroom is still required for the paths, PD and LED contracts that specify it.

## Public results

Ran `python -B -m kicraft.eval.composition_benchmark --output <new-path>` from a non-serving checkout with empty home, hash seed 0, network denied, provider forbidden, one construction attempt per case. All 37 case IDs, input, case and predicate hashes and runner settings matched. No historical scores were rewritten.

| Construction measure | F | H |
|---|---:|---:|
| Verified by contact witness | 28/37 | 29/37 |
| Expected result including stops | 32/37 | 33/37 |
| Complete pairs | 4/8 | 4/8 |

Only P4 changed outcome. Two AP63203WU-7 circuits share VIN and GND but own distinct inductors, capacitors and outputs: U1→VOUT_1→J1 and U2→VOUT_2→J2. P10 changed route and reason, not outcome: the solver now identifies the physical placement hold. All other graph and witness hashes were unchanged. G4 still rejects the explicit/default classification; P3 lacks whole-path operating evidence; E4 lacks a resolved proposal. A known case improved, not a complete transfer pair.

## Verification and remaining evidence

682 tests passed across power budgeting, stage semantics, converter and entry recipes, capability discovery, input ranges, topology solving, reviewed transfer, bench power, mixed/approved sessions, benchmark, controls and witnesses. Reversing branch order, moving a 0.6 A load to the wrong equal-voltage sibling, and crossing a series switch with a converter exercised assignment and actual intermediate limits. Additional tests cover a three-branch construction, inclusive floors, unknown draws, competing and unrated sources, cycles, ambiguous counts and incompatible technology. These are regression controls, not a blinded sample.

The public construction run did not commit Wiring, source stock, place components, route copper, export a board or exercise hardware. The first slice lacked per-branch ownership and automatic cascade selection; see the second slice above. Next qualify the range and thermal envelope across the whole path, then peak/startup/fallback, inrush, sequencing and protection. Do not promote a planning pass into a continuous-output guarantee. The independent pilot remains separate.
