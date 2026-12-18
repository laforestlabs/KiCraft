# Phase K — promoted-board and archive audit

**Decision: keep the physical transfer gate open.** The public fixtures exercise the delivered-board audit, not fresh Wiring-to-fabrication runs. No production boards, sources, orders, approved graphs, or historical evidence were modified.

The diagnostic freezes the existing compiler's physical bindings before the native build, then checks the resulting state and layout sidecar against that snapshot. It measures approved pad nets and local distances on the saved board, applies the existing width/length, filled-return and thermal-copper checks to native geometry, and measures the front-side WJ126V wire mouths against the required edge and approach corridor. The fabrication audit adds a fresh KiCad plot of the promoted board to the existing receipt and DRC checks: Gerbers, Gerber job/stack metadata, Excellon drills, and the position CSV must match the archive. Only generated timestamps are ignored; incomparable plot output is not certified.

## Public controls

The two checked-in reference boards were used as immutable inputs; copies were put through the promoted-board audit with disposable boundary metadata and freshly exported ZIPs. The metadata merely exercises the audit path and is not evidence of a new synthesis, ERC, stock check, native promotion, or reviewed build.

| Board | Observed independent checks |
|---|---|
| `ap63203-3v3@2` (`51e1e683…`) | Fresh DRC and archive geometry passed; eight bound local checks, including two filled-return bindings. At U1.4 the thermal check observed two connected vias and 14.703/36.000 mm² of local F.Cu/B.Cu ground within a 3 mm square half-width. This is CAD copper area, not temperature or current capacity. |
| `esp32-wroom-32e-minimal@2` (`e3895d37…`) | Fresh DRC and archive geometry passed; the three owned local distances were 2.082, 2.973 and 3.338 mm, and all three local return bindings passed. This does not establish RF or programmer access. |

Removing a compiled return binding blocked routing certification on both references even with passing DRC and archive checks. Separate disposable PCB controls remained DRC-clean when a filled local return was replaced with a connected trace, a bypass pad moved from 2.5 mm to 4.0 mm against a 3.0 mm limit, or the inlet mouth was rotated inward with its plated VIN/GND pinout intact. Each failed the corresponding physical check. The terminal fixture uses the frozen D1 roles and the actual land pattern; the baseline measured a 0.20 mm bottom-edge mouth gap. On a copy of `attiny412-updi-minimal@2` (`7f63c7ff…`), an altered outline Gerber and placement rotation with reissued member and archive hashes passed the old structural/receipt checks but failed the replot check on both members.

## Denominators and remaining evidence

The original six reviewed cases and two approved replays have **no new Phase K fulfillment results**. The [Phase F record](../phase-f-2026-12-18/README.md) remains 0/2 approved and 0/6 original reviewed for first-attempt exports, and 2/2 approved and 2/6 original reviewed in the separate direct-delivery diagnostic. The two reference-board positives and disposable negatives are not additional cases or replacements. No approved regulated-power or controller design from that cohort was available for new end-to-end proof. The replay now reports the frozen approved, actually replay-approved, and original reviewed denominators separately.

The independent scope is bounded to the geometry observed here; USB pairs, RF exclusions, analog separation, programmer clearance, mounting/enclosure fit, and operating or bench performance are not established. Explicit unsupported checks surfaced by this audit cannot earn fulfillment. The archive check is reproducibility with equivalent KiCad tooling, not an independent Gerber renderer, archive authentication or manufacturing process qualification.

## Scoped checks

KiCad 9.0.9, repository Python, disposable `HOME` and pytest base temp, `PYTHONPATH=$PWD`, `KICRAFT_LLM_MODE=offline`. No paid calls, new approvals, builds of the frozen cohort, or deployments.

```sh
python -B -m pytest -q -p no:cacheprovider --basetemp "$HOME/pytest" \
  tests/test_composition_physical.py tests/test_physical_contract_evidence.py -k 'not public_reference'
python -B -m pytest -q -p no:cacheprovider --basetemp "$HOME/pytest" \
  tests/test_physical_contract_evidence.py -k public_reference
```

Observed: 9 passed in the first slice, 2 passed in the second.
