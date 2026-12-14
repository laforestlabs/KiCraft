# Fabrication margin study

**2,519 independent KiCad runs, 03:37:09–09:37:11 UTC on 14 December 2026.** All 67 fresh-fill baselines had zero errors and unchanged warning counts by type. Of 2,050 single-net widening trials across 197 nets on all 67 boards, 698 had zero DRC errors. The other 402 runs tested six clearance settings per board.

| Board clearance floor (mm) | Boards with zero errors out of 67 |
|---:|---:|
| 0.150 | 67 |
| 0.175 | 43 |
| 0.200 | 18 |
| 0.225 | 8 |
| 0.250 | 6 |
| 0.300 | 6 |

**Where rerouting is necessary.** On the A4988, only COIL_1A could independently reach 0.30 mm; COIL_1B, COIL_2A and COIL_2B each already failed at 0.25 mm. VMOTOR could grow to 0.60 mm in isolation, but 0.75 mm left 0.0998 mm clearance against a 0.153 mm rule. For both TPS552892 boards, `sw1`, `sw2` and `output_raw` could each reach only 0.20 mm among the tested floors. AL8860 `switch` and `led_cathode` and TLV62569 `switch` reached 0.25 mm, not 0.30 mm. In contrast the K7803 reverse-blocked board's `raw_output` could reach 0.90 mm in isolation. These results distinguish a potential local change from designs needing different part placement or routing.

## A4988: a width-only patch is not viable

In a separate [45-case simultaneous trial](motor-combinations.csv), I applied each of nine widths to **all four coil nets together** and each of five widths to VMOTOR, refilled zones and reran DRC. Only the original 0.20 mm coils / 0.50 mm VMOTOR combination had zero errors. At 0.25 mm coils with unchanged VMOTOR, KiCad reported 20 errors, including COIL_1B against COIL_2A. At unchanged coils with 0.75 mm VMOTOR it reported three errors, including the approach to C2.2 (GND). These are conflict reports, not counts of unique physical defects. The study used the published, mechanically incorrect J1 locations to test whether a width edit alone would work. Correct the socket first, move the terminal and capacitors, and route anew. Do not relax clearance to make the width change pass.

## Method

This is a **sensitivity test**, not a redesign. All calculations use a disposable copy of each reference's board and rules. The original examples and their published manifests were not modified. A single low-priority worker schedules the runs across six hours to limit load on the production host. Each case begins again with the original file, builds connectivity, refills zones with KiCad 9.0.9 and runs PCB DRC with all track errors. The tests do not re-place parts or move track centerlines.

- **Baseline:** unchanged design after a fresh zone fill, once per board. Compare with the saved-copper results in [warnings.csv](warnings.csv).
- **Spacing:** independently raise the board minimum copper clearance to at least 0.150 / 0.175 / 0.200 / 0.225 / 0.250 / 0.300 mm. A failure is a constraint on choosing that process or increasing the design margin, **not** proof the original rule was violated. Existing stronger rules are retained. Spacing here is not creepage certification or a complete fabrication profile.
- **Trace width:** select routed power rails, ground, motor phases, switch and other load paths. For one net at a time, raise every segment narrower than a candidate width to that floor, including short pad escapes. Candidates in mm: 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00, 1.20, 1.50 and 2.00. Skip floors that would change nothing. Do not change via diameters, pads, gap rules or other nets' track widths. Refill can change surrounding plane coverage and thermals.

[width-options.csv](width-options.csv) lists original widths, zero-error and failed candidates for each path, plus the first reported obstacle at the smallest failing candidate. [stress-cases.csv](stress-cases.csv) contains per-run counts, example conflicting objects and positions, and UTC case start. Blank net + blank floor + blank clearance is baseline. A zero-error candidate may still have warnings. Single-net passes are **not additive**: adjacent widened tracks may collide, or a plane/return path may be cut even without a DRC error. A failed whole-net floor does not rule out a short, justified local neck-down with broad copper elsewhere. No tested floor is a current rating. Recheck combined changes, signal integrity, component fit, actual stack and thermal behavior after rerouting.
