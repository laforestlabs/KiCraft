# Phase C — shared I²C on a direct, onboard bus

[Plan](../compositional-generalization-2026-12-18.md) · [Phase B baseline and replay procedure](../composition-measurement-phase-b.md)

**Decision:** use the shared resource allocator for onboard targets. A second copy of the same memory and a mixed memory/sensor bus now work without a board definition. This is public development transfer, not a held-out result or a fabrication qualification.

## Paired results

| Public measure | Phase B | Phase C |
|---|---:|---:|
| Independently verified constructions | 23/37 | 27/37 |
| All matched outcomes, including specified stops | 27/37 | 32/37 |
| Both sides and change verified | 3/8 | 3/8 |
| Reviewed session outcomes matched | 3/6 | 4/6 |
| Reviewed Wiring transactions verified | 2/6 | 2/6 |

[Construction evidence](construction.json) · [Paired construction counts](construction-paired.json) · [Session evidence](sessions.json) · [Paired session counts](sessions-paired.json)

All 23 previously verified cases kept their normalized graph digests. I6 and I7 now fit two writable 24LC256s on the fixed hardware bus of the ATtiny412 and ATtiny1614, respectively. E1 and E3 now fit a BME280 on those same controllers. E2 earns only a specific stop: four devices cannot be independently addressed using two SDO positions on one segment. That is not a proof that all segmented designs are impossible. It does not pass the sensor-count pair. No newly invalid acceptance was recorded.

The six-case reviewed subset retained G8's pin refusal and the explicitly approved D1/D2 deliveries. E4 now asks for cable limits before proposing circuitry. P7 still asks for current at Intent even though the construction lane catches the aggregate overload. E1 exceeded the frozen 30-second case budget on both runs. Do not infer a sourcing result from a timeout. All six original interpretations remain unavailable. No fresh supplier observations or model calls were made.

## What made the difference?

[Controlled variants](ablation.json) use the same current contact witness and gates. In isolated copies, substitute only the pre-change `topology_solver.py` for the first column or the pre-change `recipes/__init__.py` (no standalone BME280 registration) for the second. These isolate allocation and recipe availability, **not** every change to knowledge: the updated strap facts and safety checks are present in both variants.

| Public input | Prior solver, new recipe | New solver, no new recipe | Combined |
|---|---|---|---|
| I3 single memory | Verified | Verified | Verified |
| I6/I7 two memories | Unsupported | Verified | Verified |
| E1/E3 single sensor | Verified | Unsupported | Verified |
| Two sensors, ATtiny1614 | Unsupported | Unsupported | Verified |
| Two memories plus one sensor, ATtiny1614 | Unsupported | Unsupported | Verified |
| I5 hardware bus plus four buttons, ATtiny412 | Rejected | Rejected | Rejected |
| E2 four sensors | Unsupported | Unsupported | Address limit |

The last two positive combinations are additional public probes, not additions to the frozen 37. The mixed case also passed on ATtiny412. A separate test drove the ATtiny1614 mixed design through real stage commits using a **synthetic catalog** including a fixture-only programming header. Reopening verified the saved assignment; a stale assignment was refused without modifying the project. This is not evidence of live availability. No new board-specific dispatcher was added.

The verified envelope is one onboard 100 kHz segment, total load at most 100 pF per line. Each target contributes physical pull-ups; the parallel sink budget can be exhausted before address space. The BME280 uses the [Bosch interface and application circuit](https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bme280-ds002.pdf), with CSB high, separate local bypasses, and SDO tied low or high. The [Microchip memory](https://ww1.microchip.com/downloads/en/DeviceDoc/24AA256-24LC256-24FC256-Data-Sheet-20001203V.pdf) uses A2:A0 and grounded WP. Mutations cover changed straps, wrong contacts, bias, and missing support. Fixed SPI and TWI cannot reuse the same ATtiny412 pads.

## Remaining limits

P3's 21.6–26.4 V envelope passes the converter's electrical screen at 0.252672 A including its indicator. It still exceeds the deterministic ±24 V scope and lacks whole-path thermal and protection evidence. A nominal rail cannot stand in for that interval. This stop is **not** scored as a successful design. Independent regulator branches and the output-edge bank (P4/P10), controller-family transfer (G4), and a protected off-board sensor path remain unverified.

Reproduction: use the Phase B public commands and the same session manifest and historical receipt. Set `PYTHONPATH` to the detached checkout for the stage-commit subprocesses. Base revision `2a3185c34f7c4f54c5b658caf28efb16892a3101`; compare the two distinct `source_sha256` fields, not just HEAD. Both candidate lanes agreed between fresh homes and hash seeds 0 and 17. Use `tests/test_shared_i2c.py`, `tests/test_bme280_recipe.py`, `tests/test_power_input_range.py` and `tests/test_composition_witness.py` for the additional positive and adversarial inputs. No private cases, routing, bench tests, release or deployment were involved.
