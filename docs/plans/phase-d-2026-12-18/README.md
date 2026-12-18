# Phase D — propose an arrangement, prove the circuit

**Decision: keep deterministic segmentation. Do not dispatch a model for this conflict.** A saved suggestion solved the four-sensor case that the direct bus could not handle. Once the deterministic solver had the same switch primitive, it solved the same case without help. This measures the value of the arrangement, not the probability that a particular model would propose it.

[Public construction](construction.json) · [Paired against Phase C](construction-paired.json) · [Saved suggestions and rejection reasons](arrangements.json) · [Plan](../compositional-generalization-2026-12-18.md)

| Frozen public panel | Phase C | Phase D (deterministic) |
|---|---:|---:|
| Verified constructions | 27/37 | 28/37 |
| Expected outcomes, including allowed stops | 32/37 | 32/37 |
| Pairs with both sides and the change verified | 3/8 | 4/8 |

E2 was the only changed disposition. Its earlier specific refusal already earned outcome credit, but could not prove the sensor-count pair. All 27 previously verified graph digests were unchanged. G4, P3, P4, E4 and P10 still miss their construction targets. No sealed inputs, new interpretation samples, supplier refreshes or fresh provider calls were used.

## Why the comparison matters

The same E2/E3 inputs, inventory-independent construction gates and physical witness ran under three policies. Direct assignment always runs first. With one sensor (E3), all three construct the direct circuit and the offered suggestion is never requested. With four (E2), direct-only stops on address exhaustion. Deterministic grouping and a single saved `[2, 2]` suggestion produce the same graph. An alternate `[1, 1, 1, 1]` yields a different valid graph, not an additional solved input. Both assisted runs are retries. **Incremental verified cases from assistance: zero.**

Five negative controls stopped at topology: three devices on a two-address branch, a dropped target, an unknown switch, a device/protocol substitution and fabricated ratings/stock/approval. The replay records policy, input and suggestion hashes, request context, attempt count, elapsed time, cost and rejection reason. These are hand-authored public fixtures, not saved outputs from a model. No paid comparison is authorized by this result.

## Authority and engineering limits

- `proposal_runtime.py` already meters stages, caps attempts and records dispatches. The scoped request excludes the raw brief and general topology references. It exposes the typed conflict, ordered demands, eligible primitive and operating bounds, never the answer. One proposal can choose only a versioned strategy and target counts.
- `stage_contracts.py` already checks the constructed graph. `composition.py` binds original owners and protected circuitry. A free-form topology cannot introduce the switch. The compiler allocates contacts, addresses, power and support components. Replay rederives the conflict and compares the saved choice, provenance, context and assignment fingerprint before accepting the graph.
- `question_policy.py` treats implementation permission separately from a requirement change. The original brief must permit segmentation; conflicting direct-bus, protocol, simultaneous access or exclusion requirements block it. Neither an autonomous default nor a proposal grants consent. A different requirement needs a revised brief; an unknown circuit needs qualification.
- The [TI TCA9548A](https://www.ti.com/lit/ds/symlink/tca9548a.pdf) uses address 0x70. Each of two physical branches reuses 0x76 and 0x77 with different SDO straps. Firmware must issue an all-off write with STOP, then a one-hot write with STOP. Unused pairs are [explicit no-connects](https://e2e.ti.com/support/interface-group/interface/f/interface-forum/1539559/tca9548a-unused-channels-state). One local 3.3 V domain only; at most 100 kHz and 100 pF per line over the entire selected path. On E2, the witness bounds sink current at 1.98 mA and rise time at 405 ns. These are calculations, not measurements.
- Independent checks reconstruct controller, switch, reset, straps, bypasses, pull-ups, disabled contacts and branch populations from the fitted graph. Tests also cover a second controller, mixed memories and sensors, 16 sensors and refusal of a ninth required channel. A synthetic-catalog transaction committed Wiring and reopened; a stale choice failed without changing the saved project. This does not demonstrate real supplier availability. Fabrication is held pending firmware and path verification. No layout or hardware qualification was performed.

## Replay

Use the [Phase B isolated checkout procedure](../composition-measurement-phase-b.md) with a fresh home, no `.env`, checkout on `PYTHONPATH`, and a new output path per run. Base `2a3185c34f7c4f54c5b658caf28efb16892a3101`; distinct source fingerprints are embedded in the evidence. Both runners agreed under hash seeds 0 and 17 (elapsed times excluded).

```sh
python -B -m kicraft.eval.composition_benchmark --output "$OUT/construction.json"
python -B -m kicraft.eval.composition_arrangements "$OUT/arrangements.json"
```

The second command takes only a fresh output path; it uses the frozen public sensor-count pair and a 30-second budget per trial. It cannot take private cases or contact providers. Keep Phase E release decisions separate from this public development result.
