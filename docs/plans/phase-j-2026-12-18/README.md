# Phase J — component qualification boundary

**Comparison:** base `ae4fb52d1decc2fa7d412b29487846560c4eab17` and the Phase J working-tree change. Public, offline diagnostic; no independent custody or new production qualification.

- Candidate facts bind a version lineage, manufacturer, exact order, symbol/footprint, bundle hash, revisioned sources and claim locations. A candidate cannot publish a status. Separately admitted reviews must bind the exact proposal digest and independently recorded negative checks. A withdrawal tombstones a version; even a changed payload or a new review cannot reactivate that version. A new version supersedes the old one without falling back to its approval.
- The only published candidate is TI **TPS54331DDAR**, DDA no-VIP land, transcribed from existing public records for SLVS839H. The vendored CAD bundle hash was checked. The PDF bytes are not pinned and no independent Phase J review or negative-test receipt exists, so the candidate remains **proposed**. Tests of the positive and withdrawn branches use explicitly test-only decision records; existing recipe and part eligibility are unchanged. In particular, the legacy research-cache and legacy reviewed-part selection paths do **not** gain independent review by being indexed.
- Electrical approval and replay now bind `component_qualification_digest` for the emitted orders and CAD pairs, in addition to rule, recipe and sourcing evidence. The digest tracks applicable version, review and withdrawal changes and ignores unrelated lineages. Old receipts without the field do not establish approval under this policy.

## Transfer diagnostic and integration cost

The same native device binding was selected and emitted through `tps54331-adjustable@5` for 12 V → 3.3 V and `tps54331-12v-1a@3` for 18 V → 12 V. Both bound VIN, the two ground contacts and BOOT–PH; the output feedback networks used different orders. Both produced the same component dependency digest; the local circuit/graph receipts remain distinct. These are two existing local circuits for one device, not independent withheld boards or a newly qualified device.

Removing only the **three** published registrations using that exact native binding from the resolver's candidate input (`tps54331-adjustable@5`, `tps54331-12v-1a@3`, `tps54331-3v3-shunt-controls@4`) reduced exact-device construction candidates from **2/2 to 0/2** over the same two requests. The reviewed-state fixture cannot restore any candidate. The initial audit also found that demanding TPS54331DDAR by order could not select the 12 V recipe. The resolver and topology search now recognize an otherwise selector-less circuit's unique active converter when its exact order, symbol and footprint match a reviewed binding. Both named-order screens pass. An inductor mandate cannot select a converter, and an out-of-range 12 V input still fails. `tests/test_power_search.py` verifies actual 18 V → 12 V construction using that order.

**Missing abstraction:** a local circuit contract that accepts a qualified device binding by role, with its own operating envelope and support requirements, and verifies the selected order at the emitted contact. Current recipes hard-code the package/order and part contacts in `recipes/wave_b_power.py`; `recipes/__init__.py` registers per-recipe expanders; `recipes/resolver.py` screens the registered circuit. The observed dependency is at least three recipe registrations across those three existing knowledge/selection sites, not an estimate of person-hours. No new production constructor or qualification was added. Effort to integrate a new device and its independent qualification time were not measured.

## Reproduce

From the worktree root with an empty disposable home:

```sh
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
HOME="$scratch" PYTHONPATH="$PWD" KICRAFT_OFFLINE=1 /home/kicraft/KiCraft/.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_component_qualification.py tests/test_capability_index.py
```

22 scoped tests passed. The separate [Phase H replay](../phase-h-2026-12-18/README.md) exercised the integrated receipt on a different order. No placement, fabrication, hardware or blind transfer was attempted in this diagnostic.
