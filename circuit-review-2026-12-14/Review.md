# Circuit library review · 14 December 2026

**Do not sign off the library as a set.** The published designs consistently implement the chosen recipes, including several wrong pin assignments, a socket that will not mate, and power paths that undermine their own ratings. Correct the source definitions, symbols/footprints and routing constraints together, then regenerate the affected bundles. Editing only the displayed PCB would leave future generated designs vulnerable to the same defects.

[One action per circuit](Actions.md): **21 hold**, **28 revise**, **18 qualify**. Hold applies to the affected feature, rating or board, not necessarily every use of the IC. Qualify does not mean passed.

## What to stop first

| Affected reference | Decision and evidence | Details |
|---|---|---|
| A4988 carrier socket | **Do not fabricate.** J1 rows 15.24 mm instead of 12.70 mm. Two opposing resistor pairs leave EN and SLEEP near half supply. Four 0.20 mm motor paths, no VM pour, unsupported polarized bulk footprint. | [Motor review](MotorsSensors.md) |
| ATtiny402 SSN, ATtiny402 SSNR, ATtiny412 | **Programming miswire.** All route UPDI to physical pin 7 and leave the required pin 6 open. The SSNR symbol compounds the problem. ATtiny1604 also maps its optional TWI bus to unsupported pins. | [MCU review](Micro.md) |
| Both TPS552892 variants | **Do not claim 2 A on these layouts.** ISP samples shared current-carrying copper. Under the stated model, a nominal 22 mΩ shunt behaves like approximately 87 or 31 mΩ at the sense inputs. This is not fixed just by increasing switch trace width. | [Calculations](Copper.md), [switchers](Switchers.md) |
| Both TPS61088 boosts and dual-source battery | **Recalculate overload protection.** Non-Q1 TPS61088RHLR, forced PWM, 49.9 kΩ ILIM (R6 on boosts, R5 on dual-source). Extrapolated setting is outside the characterized range. Do not rely on downstream protection to limit switch/pack faults. Dual-source also has a slow-fail switchover gap. | [Switchers](Switchers.md), [battery](Supplies.md) |
| RP2040 minimal | **Rework before fabrication.** Missing regulator-input and core bypass capacitors, remote output cap, long clock routes and about 35 mm USB trace mismatch before the resistors. | [RP2040](Esp.md) |
| AL8860 power LED, TP4056 charger | **Do not release at nominal load without thermal redesign.** LED heat spreading and current-sense routing are inadequate. Charger RPROG corresponds to ~0.9 A for the specified vendor, not the advertised 1 A, and the pad lacks a local thermal-via path. | [LED](Switchers.md), [charger](Supplies.md) |
| AP63205, TLV62569, AMS1117, ME6211, MCP1700 | **Restrict operating ranges.** The two bucks accept inputs below their requested outputs. The three LDOs cannot be qualified at the combination of high input and full stated current from these layouts. | [Bucks](Switchers.md), [LDOs](Supplies.md) |
| LED matrix HUB75, CH32V003J4M6, STM32F103 | **Correct interface promises.** The generic matrix block lacks address line E for conventional 1/32 scan. The latter two programming headers lack ground and target-voltage reference; separate clips do not make the headers complete. | [Displays](Displays.md), [MCUs](Micro.md) |

Other significant issues include USB connector stubs and unsupported attachment/power states, RS-485 termination fitted by default, missing external antenna provisioning for the S3 MINI-1U variants, and hardware peripheral pin capabilities that don't match the devices. The family notes distinguish a confirmed error from an integration prerequisite or unmeasured risk. No “no obvious issue” entry is a certification.

## Per-entry review

Search by the versioned identifier from [coverage.csv](coverage.csv). Each family file addresses schematic function, BOM and PCB; read the shared family notes as well as the individual entry.

| File | Entries | Scope |
|---|---:|---|
| [MotorsSensors.md](MotorsSensors.md) | 7 | A4988, DRV8833, EEPROM, ADS1115, AH49E, MCP6001, TCA9555 |
| [Switchers.md](Switchers.md) | 13 | AP6320x, LM2577, TLV62569, TPS54331, TPS552892, TPS61088, AL8860 |
| [Supplies.md](Supplies.md) | 8 | LDOs, K7803 modules, PMOS, battery mux and charger |
| [Micro.md](Micro.md) | 11 | ATtiny, CH32V003 and STM32 |
| [Esp.md](Esp.md) | 10 | ESP32 modules and RP2040 |
| [Ports.md](Ports.md) | 10 | USB-C, PD, USB/UART, RS-485, CAN and TPS26631 |
| [Displays.md](Displays.md) | 8 | HUB75, MAX7219, WS2812, PAM8302A and PCA9685 |

## Schematic readability

KiCad PDF plots of all 67 BLOCK sheets were screened for overlapping text. [These 32 crops from 24 sheets](schematic-details.png) show where differing text boxes overlap by more than half the smaller box after duplicate/blank removal and vertical trimming. [Locations and text](schematic-details.csv) are in sheet millimeters. This is a triage screen, not an exhaustive count. The rendered plots show ground and supply labels obscuring pin numbers (e.g. ATtiny and RP2040), superimposed `A` and `C` diode-pin labels (AL8860, DRV8833 and dual-source), and a USB net name crossing pin numbers on S3 WROOM N16R8. Offset rail labels and suppress redundant pin names inside diode graphics; preserve polarity marks and pad numbering. These are readability issues, not evidence of an electrical short. Other renderers may position text differently.

## Shared manufacturing findings

- **Terminal footprint family:** [Kangnex WJ126V drawing](https://atta.szlcsc.com/upload/public/pdf/source/20260407/79FFCD5903E7D5D4D4E3E9BBE7B4312E.pdf) recommends Ø1.50 mm. Ø1.30 mm is fitted on A4988 J2, DRV8833 J1/J2 and WS2812 external strip screw-terminal J1. Nominal pins may enter; finished-hole tolerance, plating and multi-pin fit need qualification. Check annulus before changing drills.
- **Assembly process:** [via-review.csv](via-review.csv) covers 1,078 board vias. 78 use a 0.15 mm drill through 1.6 mm in 19 references (about 10.7:1); confirm fab capability. The hole/land screen found 48 via drills intersecting SMD lands: 43 in five ESP module center-ground patterns, one at CH340C U2.5 and four at CP2102N C1.2, C3.2, U1.29 and U2.2. Some are intentional heat spreading. Confirm paste openings and approved filled/capped or alternative process; do not assume a tenting setting alone prevents wicking. The screen uses KiCad pad polygons and via holes with a 1 µm boundary tolerance; it excludes holes encoded as footprint pads, which are separately discussed in the family reviews.
- **BOM quality:** 337 of 635 placements have an MPN, representing 130 distinct MPN strings. The other 298 comprise 180 resistors, 103 capacitors, 14 connector references and one solder jumper. Generic passives are not intrinsically errors; specify tolerance, power, voltage, dielectric, bias and aging limits where function depends on them. A solder jumper does not need an order code. Only five examples assign MPNs to every placement; this does not establish stock or assembly readiness. See [parts.csv](parts.csv) for actual line items, not inferred substitutions.
- **Power constraints:** 47 definitions lack a numerical voltage range on any power port. Some use a fixed parameter or textual constraint instead. Enforce actual component and load limits in composition, not just in descriptive text. A short 0.127 mm escape in parallel with a plane is not by itself a defect. See [Copper.md](Copper.md) and its three calculation tables for the measurement assumptions.

## Coverage and limits

The snapshot is the 67 production examples from `kicraft.server.circuit_catalog.circuit_catalog()`, matched one-to-one to `kicraft/server/circuit_projects/`. All example fingerprints and bundle checksums validated. [evidence.csv](evidence.csv) identifies the reviewed files and the recipes' own sources. The linked manufacturer references in the review take precedence over a catalog link where the catalog points to the wrong vendor. Reviewed published default expansions; optional settings were assessed selectively, not exhaustively composed or routed in every possible host.

KiCad 9.0.9 exported netlists and ran hierarchical ERC and PCB DRC with schematic parity and all track errors on isolated copies. **No error-severity findings and no unrouted items under the saved rules.** That does not mean clean warnings or correct electronics:

- Cross-check against the expansion found no unexpected component references, value changes, symbol substitutions, footprint-name changes after removing PCB library prefixes, or pin grouping differences. Checked 2,142 connected pin assignments against schematic net membership and PCB pad nets, and located all 614 explicit [NC markers](nc.csv) on the intended symbol pins with unassigned board pads. This confirms consistency, not the manufacturer's pinout or geometric interchangeability.
- [Footprint comparison](padcheck.csv): all 635 placements (626 front, 9 back) matched the 98 resolved library patterns across 2,965 pad records. Compared number, local center to 1 µm, size, drill dimensions, shape type, attribute and orientation modulo 180° after normalizing the side. This excludes arbitrary custom polygon detail, paste, courtyard, model and manufacturer dimensional checks. In particular, the A4988 matches its **incorrect** source pattern.
- [warnings.csv](warnings.csv): 2,655 ERC warnings, including 1,750 library-resolution and 123 footprint-link notices in the isolated environment, 749 pin-type warnings, 32 wire endpoints on the root wrapper, and one dangling LOGIC_VDD label. Numerous unspecified pin types reduce ERC's diagnostic value. The 1,815 parity warnings comprise 1,041 net-name conflicts, 636 footprint-name warnings and 138 missing boundary test footprints. The wrapper's synthetic probes are not components of the block. These files are not safe for unreviewed schematic-to-PCB updates just because normalized electrical connectivity matches.
- 53 board warnings: 40 silk/edge and 12 silk/mask events across 18 boards plus isolated copper on the reverse PMOS. Inspect actual artwork before fabrication. The separate [fabrication study](Margins.md) evaluates fresh zone fills and proposed width/spacing changes; its deliberately stressed cases are **not** additional failures of the as-published boards.

Review only. No production designs, routing rules, services or deployments were changed. No measured thermal rise, compliance test, impedance coupon, battery fault test, stock certification or prototype validation is implied. For release: fix confirmed physical and electrical blockers, regenerate from source, compare pinouts against exact ordering codes, rerun ERC/DRC and mechanical checks, then qualify startup, faults, signal integrity and thermal margins on representative hardware.
