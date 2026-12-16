# KiCraft

KiCad PCB automation toolkit — automated placement, routing, scoring, and
experiment management for KiCad projects via the pcbnew Python API.

## Layers

KiCraft is a multi-layer pipeline. Top-down:

1. **KiCraft** (portable Agent Skills + Python helpers) -- turns a natural-
   language project description into the hierarchical KiCad 9 file set
   (root + leaf `.kicad_sch`, `.kicad_pro`, `_autoplacer.json`). The five
   LLM-authored stages live in standards-compliant skills under
   `.agents/skills/`; deterministic validation, synthesis, placement, routing,
   and fab export are Python CLIs. See [KiCraft](#kicraft-chat--kicad-files).
2. **placement + routing + scoring** (Python, this repo) -- everything below.

## Web clarification policy

**Auto Default Questions** is an opt-in below the brief. The choice belongs to
the project: reopening and recovery retain it. New designs, revisions and
clones start unchecked. An older project's checkbox does not grant advance
authorization for engineering decisions.

Interactive questions offer ordered choices with the first labeled
**Recommended default**, plus a freeform answer field. Recommendations are not
preselected: every blocking question needs an answer before continuing. Older
saved questions without recorded choices remain answerable as freeform text.
Automatic handling does not waive electrical gates or invent missing physical
requirements; unresolved internal BOM repair fails rather than asking the user
to choose a fabricated recommendation.

Stage tabs reflect streamed native/current stage events while the run is active:
amber for active or parked, green for complete, red for failure, and yellow for
warning. Icons and accessible status names distinguish states independently of
color, including on mobile.

### Project links and account access

For signed-in users, `/?project=<id>` opens the owner's workspace. Administrators
following another owner's link go to `/admin/projects/view?project=<id>`, the
existing read-only inspector. Other accounts use `/p/<id>`, whose visibility gate
shows public results or a neutral unavailable page. Invalid or unresolved explicit
project links never silently open an unrelated default design or blank composer.
Opening a link does not change ownership or visibility, or create a clone;
editing another owner's design requires an explicit clone into your workspace.

### Reviewing an electrical plan

Leave **Auto Default Questions** off to review electrical choices before
continuing. Enabling it (CLI: `--auto-default-questions`) authorizes KiCraft to
select bounded operating conditions for design generation, including material
engineering defaults. It does not authorize substitutions of required parts,
purchases, publication or manufacturing. Conflicting requirements or an
unverified design can still stop generation.

Review the assumptions and operating limits in the project. They are design
targets, not measurements of your equipment. To override them, start a new
design with the corrected values in the brief. Verify the actual supply,
interfaces and loads before use.

If supply evidence is unavailable, reopen the project in **My projects** and
choose **Revalidate electrical plan**. This rechecks the saved requirements and
parts without requesting another model design. A changed decision requires
revalidation. A schematic alone is not a board download, and revalidation does not
remove fabrication holds.

### What the page claims: assurance and export labels

Every project carries one derived **assurance** reading, shown next to its status
and above any download. It is derived from that project's own persisted evidence
(committed stages, stage outcomes and diagnostics, review findings, the build
gate and synthesis-check summaries, and any independent verification recorded for
the run) — it is not a separate status database, so reopening a project derives
the same answer.
Completion headlines and badges describe generation, not independent product
acceptance; the assurance reading separately exposes recorded gaps and verification.

- **Software-verified complete export** — a *current*, artifact-hash-bound
  independent verification (an acceptance audit or filled acceptance evidence)
  matches this exact export. Hardware qualification is still the user's to get.
- **Generated package · independently unverified** — a clean,
  fabrication-gate-passing export with nothing recorded to review. Downloadable,
  but *not* independently verified as fulfilling the original brief. Parts
  coverage, a committed review stage, or the presence of a downloadable package
  never make an export "verified".
- **Generated with recorded gaps · review required** — the same export plus
  recorded limitations (compiler advisories, model-declared pin claims for
  unreviewed parts, unresolved requirements, review blockers, fabrication
  cautions, unapproved changes to a required part).
- **Recorded capability limitation** — an explicit reviewed-library or recipe
  resource diagnostic stopped a requirement. A compiler contract, malformed
  candidate or procurement rejection alone is an **Incomplete or failed preview**,
  not evidence that the user's requirement is unsupported. A failed search is
  not proof the circuit is impossible.
- **Incomplete or failed preview** / **Stale preview** — the build failed or
  exhausted its recovery, or the board on disk belongs to an earlier accepted
  design (an upstream edit invalidated it). The artifacts stay viewable as
  history; the page does not offer them as this design's export.
- **Waiting for your answer** — the run is parked on an unanswered blocking
  question.

Part changes are reported honestly. A substitution the BOM ledger records for a
part the **user required** is a change, not consent: unless a recorded answer
from the user approves it, the export is labelled review-required and the change
is listed as having no recorded approval. An automatic default recorded on a
cosmetic question, and a model-selected part's automatic alternative, are listed
as actions KiCraft took — never as the user's approval.

STEP exports additionally report their actual assembly-reference coverage.
Missing component bodies and unknown coverage are explicit; a model occurrence
does not qualify geometry, clearance or the rendered image. See
[`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) for the package receipt and coverage contract.

### Account admission and billing safety

Design creation reserves verification, rolling tier quota and visibility in one
SQLite transaction; a separate quota pre-check does not authorize an insert.
Invite redemption and single-use account tokens are likewise atomic. Login
attempts are limited per account and trusted ASGI peer, not caller-supplied
forwarding headers.

Stripe customer and Checkout creation use durable idempotency keys and
single-owner admission. Pre-cutover open sessions/subscriptions are reconciled
before creating another chargeable session; mismatched or uncertain state is
refused. Account deletion settles open Checkout and confirms subscription
cancellation before removing local billing linkage. Unresolved requests older
than the safe idempotency window require reconciliation, not a new key.

Build jobs and project updates carry attempt generations. A prior failed worker
cannot finalize or reap a newer attempt. Cloning preserves only the selected
generation and rebases its own artifact paths; a saved design without generated
artifacts can still be cloned, without advertising an old package.

## Installation

```bash
# Development install (editable). Synthesis imports KiCad 9's bundled
# `pcbnew`; system Python already has it. For an isolated venv, create it
# with `--system-site-packages` so `pcbnew` is visible (see pipx note below).
pip install -e .

# With KiCraft design helpers (Pydantic, kicad-skip, and easyeda2kicad).
# The ordinary skill uses the active agent's configured LLM; KiCraft itself
# needs provider credentials only for the provider-backed debug/server path.
pip install -e ".[design]"

# With all optional dependencies
pip install -e ".[scoring,experiment,design,tuning,server,loadtest,eval,dev]"
```

For the installed evaluation tools and offline load replay, run
`pip install ".[design,eval,loadtest]"` from the checkout. Run
`kicraft-stage-reliability --check` to validate the bundled corpus without
provider calls. The check does not start a reliability campaign.

### End-user install (pipx)

`kicraft build` imports KiCad's bundled `pcbnew`, and
`add-part --from-lcsc` imports `easyeda2kicad`. An isolated pipx venv sees
neither by default, so install with `--system-site-packages` and the
`[design]` extra:

```bash
pipx install --system-site-packages "kicraft[design]"
```

Already installed without them? Symptoms are `add-part --from-lcsc` printing
`easyeda2kicad not installed`, or `synthesize` raising
`ModuleNotFoundError: pcbnew`. Remediate with:

```bash
pipx reinstall --system-site-packages kicraft
pipx inject kicraft easyeda2kicad   # only if the [design] extra was omitted
```

## KiCraft (chat -> KiCad files)

A multi-turn agent workflow that takes a project description in plain English
and emits the hierarchical KiCad 9 file set consumed by placement and routing.
No prior schematic is required.

### Architecture

- The five design stages (`intent`, `functional_spec`, `architecture`, `bom`,
  and `wiring`) use the `ConversationState` Pydantic schema in
  `.kicraft/state.json`.
  Completion uses the shared `stage_done` rule, not merely nonempty connections:
  a BOM can already contain compiler-owned support wiring. A successful BOM commit
  sets `wiring_complete: false`; successful wiring acceptance sets it to `true`.
  Legacy states without the marker retain status/ownership-aware recovery.
- Portable Agent Skills live under `.agents/skills/`. The ordinary `kicraft`
  skill uses whichever LLM the active agent runtime provides.
- `.omp/config.yml` points OMP at that generic directory as a custom skill
  source, so the repository skills override stale user-level copies with the
  same names.
- The optional `kicraft-debug` skill calls the production provider-backed stage
  runtime. It runs in two modes: interactive, which pauses before each durable commit for
  explicit review, and loop, which drives every stage to a committed board unattended,
  defaults anything the design can absorb (recording and analysing each default), and stops
  only on a failure it cannot repair. Both modes keep the same audit trail under
  `.kicraft/debug/`.
- The optional [kicraft-surprise-improve](.agents/skills/kicraft-surprise-improve/SKILL.md)
  skill freezes and compares whole cohorts. `Use kicraft-surprise-improve` (or
  `Use kicraft-surprise-improve live for 5 briefs`) starts a bounded live
  campaign: one baseline and up to ten guarded replays. No settings file is
  required for the dedicated drive account; serving identity, credentials,
  quota and funding must still pass preflight.
  Use `Use kicraft-surprise-improve offline` for local review, or
  `Use kicraft-surprise-improve resume <campaign-directory>` to continue that
  exact campaign. A new live start can optionally add `with operator settings
  at <path>` to select a complete custom profile.
- The deterministic synthesis/build step is the `kicraft` CLI.

### Run it

Open this repository in any Agent Skills-compatible coding agent and ask it to
use the `kicraft` skill:

```text
Use the kicraft skill to design a USB-C powered 3.3 V status LED board.
```

For production-provider stage inspection:

```text
Use the kicraft-debug skill to walk through each KiCraft LLM stage.
```

Describe your project ("USB-C powered 3.3V regulator with status LED,
JLCPCB target, under $5 BOM"). The ordinary flow steps through all five
stages and commits each slot. The debug flow uses the production provider
and retains its prompt, raw response, tool trace, candidate, and diagnostics
under `.kicraft/debug/`. Interactive runs keep `.kicraft/state.json` unchanged
until explicit acceptance; loop runs commit each stage as soon as its own checks
pass, and write an end-of-run summary plus a machine-readable last line so a
wrapper can iterate. After wiring is committed, ask the ordinary skill to
run the deterministic build.

```bash
kicraft build .kicraft/state.json ./generated --quality good
```

### Placement and routing history

`build`, `replay`, and `manual-route` record effective placement moves, routed
copper changes, rejected board-changing attempts, restorations, and selection.
The Place/Route tab offers **Watch layout history** and a self-contained HTML
download on successful and failed builds. The file runs offline in a modern
browser with `DecompressionStream`; no video encoder or per-frame server work
is used. Manual routing starts from the saved layout, not earlier drag gestures.

Each invocation has its own capture directory under `layout-history/`; the
atomic `layout-history.json` pointer identifies the current capture and attempt.
The finalized `timelapse.html` and `manifest.json` bind the selected board hash.
Placement-model proxies are labelled separately from native pad/copper geometry.
History completeness is independent of fabrication approval. Interrupted captures
show usable complete gzip members and explicit gaps; the buffered tail can be
lost. Recording failures never change the build exit code.

Set `KICRAFT_LAYOUT_HISTORY=0` to disable capture. The pinned routing-tools bundle
must advertise trace stream schema 1. To check a finalized capture and compare
its selected final scene with a fresh native board extraction:

```bash
python -m kicraft.layout_history_export --project generated/MYPROJ --check
```

### Using the skills in another project

Copy the standards-compliant skill directories into the target project's
`.agents/skills/` discovery root:

```bash
mkdir -p your-project/.agents/skills
cp -r /path/to/KiCraft/.agents/skills/kicraft your-project/.agents/skills/
cp -r /path/to/KiCraft/.agents/skills/kicraft-debug your-project/.agents/skills/
cp -r /path/to/KiCraft/.agents/skills/kicraft-surprise-improve your-project/.agents/skills/
```

OMP users should also copy the small discovery bridge:

```bash
mkdir -p your-project/.omp
cp /path/to/KiCraft/.omp/config.yml your-project/.omp/
```

Clients that use a different Agent Skills discovery root can copy the same
skill directories there unchanged; each skill is self-contained around its
`SKILL.md`.

Install the ordinary design CLI with
`pip install -e "/path/to/KiCraft[design]"`. It uses the active agent's LLM
configuration and does not require a KiCraft provider key. The provider-backed
`kicraft-debug` skill additionally requires
`pip install -e "/path/to/KiCraft[server,design]"` and the OpenRouter
configuration used by the production web stage driver.

### Agent capabilities

The skills use generic capabilities rather than vendor-specific permission
syntax. Grant the active agent only the capabilities listed in each
`SKILL.md`: read project/skill files, write `/tmp/kicraft_*`, and run the named
`kicraft` commands. No slash commands, vendor-specific delegation API, or
vendor-specific settings file is required.

### CLI reference

```bash
kicraft stage-prep <stage> [STATE]
# Single-shot collector. Returns JSON: {state, extras} where extras carries
# the leaf-library output for architecture and BATCHED symbol pinouts for
# wiring (replacing N per-part lookup-symbol calls with one).

kicraft stage-commit <stage> --slot-file F.json \
  [--questions-file Q.json] [--history-message M] [--project-stem S] \
  [--invalidate-downstream] [STATE] [--no-archive] [--archive-root DIR]
# Atomic: validate the proposed slot, merge into state.json, append history,
# archive. Returns {"ok": true, ...} or {"ok": false, "errors": [...]} so the
# active agent can correct a rejected candidate.

kicraft-stage-debug run --workspace PATH --brief "PROJECT DESCRIPTION" \
  [--stages STAGE,...] [--no-build] [--auto-default-questions]
# The flag allows bounded design defaults during generation and build repair.
# Review the reported assumptions and operating decisions before manufacture.
# Missing electrical facts and stock exceptions still require explicit input.

kicraft-stage-debug replay --state STATE --stage STAGE [--auto-default-questions]
# Drives the stage against a private copy of the saved design.

kicraft-stage-debug debug-draft --workspace PATH --stage STAGE \
  --brief-file BRIEF [--instruction-file GUIDANCE] [--answers-file ANSWERS] \
  [--auto-default-questions]
# Runs the shared design session on an isolated copy and saves the result in
# .kicraft/debug/<stage>.json. The diagnostic cannot change or accept project state.

kicraft validate .kicraft/state.json
# prints {ok, project_stem, slots_filled, open_questions, blocking_questions}
# exit codes: 0 ok, 2 schema error, 3 library validation error

kicraft list-leaves
# prints the "Available leaves" markdown block. The architecture stage
# receives this via stage-prep's extras; this command is for ad-hoc inspection.

kicraft lookup-symbol Library:Name
# prints one symbol's pin inventory. The wiring stage receives all needed
# pinouts via stage-prep's batched extras; this command is for ad-hoc lookup.

kicraft synthesize .kicraft/state.json ./generated [--smoke]
# wraps kicraft.design.synthesize.run; --smoke adds the (slow)
# solve-subcircuits check
```

### What gets written

For project stem `MYPROJ`, synthesis writes:

```
MYPROJ/
  MYPROJ.kicad_sch                    # hierarchical root
  <SHEET>.kicad_sch ...               # one per leaf sheet
  MYPROJ.kicad_pro                    # design rules + Default/Power netclasses
  MYPROJ_autoplacer.json              # ic_groups, power_nets, signal_flow_order, ...
  MYPROJ.kicad_pcb                    # empty pcbnew stub
```

Managed web builds isolate each attempt under
`generated/attempt-<generation>/<STEM>/`; requeued work retains that attempt's
directory. `state.artifacts.project_dir` identifies the recorded output, but
previews and downloads must also belong to the current attempt. Older outputs
remain evidence, not current delivery.

Synthesis records hashes of the generated files it owns. An explicit CLI output
directory containing untracked or user-modified outputs is refused rather than
silently adopted or overwritten. Completed partial outputs are recorded so a
failed attempt can recover without claiming unrelated files.

Everything past that is the existing layout/routing pipeline:

```bash
cd MYPROJ
autoexperiment MYPROJ.kicad_pcb --schematic MYPROJ.kicad_sch --rounds 20
```

### Validation

Every synthesis run executes SS9.1-SS9.6 from
`docs/kicraft_schematic_prompt.md` against the written files
(schematic version, footprints non-empty, pin directions valid,
Sheetfile refs resolve, autoplacer JSON valid, every named ref in
the schematic). Synthesis raises `SynthesisValidationError` and prints
the failing check rather than shipping a broken file set.

### Notes

- Resolved curated bundles can provide project-local symbols, footprints and
  models. An unresolved or unqualified part remains blocking; a matching name
  or stock count alone does not establish electrical or physical suitability.
- `analog-conditioner@1` counts active measurements, not amplifier sections:
  `channel_count` supports `1`, `2`, `4`, and `8` (default `2`). For one 5 V
  low-side current measurement, wire `connector.pin1` to
  `sense.load_return_in_1` and `sense.analog_out_1` to `mcu.adc_0`. If
  `vminus=GND`, set the connector's `ties` to `{"pin2":"GND"}` instead of
  declaring a separate return signal.
- A generic header with numbered `pinN` contacts keeps its header geometry.
  Numbered rail and tie contacts count toward its width even when they have no
  named signal; for example, a ground tie on `pin6` still requires pad 6.
- State persists as `.kicraft/state.json` in the project directory —
  gitignore it (or commit it; it's plain JSON and reviewable).

## Leaf Library (reuse vetted designs across projects)

A *leaf* is a single hierarchical sheet — a pre-routed PCB fragment plus
its schematic, BOM, and autoplacer settings. Once you've solved one
("USB-C 1S LiPo charger") and pinned a round you trust, you can promote
it into the global Leaf Library. The KiCraft pipeline then reuses
it verbatim every time the LLM judges it a match for a new project,
collapsing leaf-level design surface to a vetted, pinned solution.

### Where leaves live

```
$KICRAFT_LEAF_LIB                # default: ~/.kicraft/leaves/
  usb-c-lipo-charger/
    manifest.json
    leaf_routed.kicad_pcb        # canonical name (matches .experiments/...)
    metadata.json
    solved_layout.json
    schematic.kicad_sch
    autoplacer_fragment.json
    bom.csv
    renders/
      front_all.png
      back_copper.png
      copper_both.png
      thumbnail.png
```

The pinned-PCB triad (`leaf_routed.kicad_pcb` + `metadata.json` +
`solved_layout.json`) is the same triad the existing pin manager (under
`.experiments/subcircuits/<leaf_key>/`) consumes, so an imported leaf
drops in as a pre-solved round and the parent composer treats it as
already-solved on the next `autoexperiment --parents-only`.

### Promote a leaf

> **Note:** the Experiment Manager GUI that hosted the "Leaf Library" promote flow was
> removed 2026-06-22 (recover from git history if needed). Leaf promotion is pending a
> re-home in the web app — see `docs/plans/refactor-roadmap.md`. The pinned-round import
> format described above still applies.

The wizard runs the renders, writes a manifest with the
content-addressed hash, and atomically writes the new directory into
`$KICRAFT_LEAF_LIB`. To replace an existing leaf, bump the version
(e.g. `0.1.0 -> 0.1.1` for a patch, `0.2.0` for additive interface
changes, `1.0.0` for breaking ones).

### Automatic reuse during KiCraft

When the skill enters the architecture stage it runs
`kicraft list-leaves` and reads the result so the model can
see the curated catalog. The active agent picks matches by setting
`Sheet.from_library = "<name>@<version>"` and `Sheet.library_instance = N`.
`kicraft validate` then verifies the leaf's hierarchical-
label interface matches the sheet's endpoints exactly. Synthesis then:

1. Skips the LLM-generated leaf schematic for that sheet.
2. Copies the leaf's `schematic.kicad_sch` to the project (with refdes
   renumbered to fit the host project's existing refs).
3. Writes the renumbered triad into
   `<project>/.experiments/subcircuits/<leaf_key>/round_lib0001_*`.
4. Pins the import via `pins.json` so `ensure_applied()` keeps it locked
   across solver runs.
5. Adds a `library_leaves` audit record to `<project>_autoplacer.json`.

### CLI

```bash
kicraft-leaf list             # rows: name@version, hash, tags, description
kicraft-leaf show <name>      # full manifest as JSON
kicraft-leaf path             # resolved library directory
```

Promotion and removal are GUI-only — there's no `kicraft-leaf promote`.
The intent is that curating the library is a deliberate, human-in-loop
step, not a scriptable one.

## Quick Start

KiCraft is project-agnostic. Create a `<project>_autoplacer.json` (or
`autoplacer.json`) in your KiCad project root to configure IC groups,
component zones, signal flow, and other project-specific settings.

See `examples/llups_autoplacer.json` for a full example.

### Solve subcircuits

```bash
cd /path/to/your/kicad-project
solve-subcircuits project.kicad_sch --pcb project.kicad_pcb --rounds 3 --route
```

### Run experiment loop

```bash
autoexperiment project.kicad_pcb project.kicad_sch --rounds 20 --workers 2
```

### Two-phase guided experiment (leaf pinning)

Explore leaf candidates first, lock the ones you like, then iterate on the
parent only:

```bash
# 1. Solve only leaves -- snapshots every round to .experiments/subcircuits/<leaf>/round_NNNN_*
autoexperiment project.kicad_pcb --schematic project.kicad_sch --rounds 30 --leaves-only

# 2. Pin chosen rounds via the GUI Analysis page (Hierarchical Progression -> Accepted
#    Leaf Gallery -> "Pin from prior experiment-round snapshots"), or write
#    .experiments/pins.json by hand.

# 3. Run only the parent compose phase against the pinned leaves
autoexperiment project.kicad_pcb --schematic project.kicad_sch --rounds 10 --parents-only
```

The composer calls `pins.ensure_applied()` before loading artifacts, so
pinned leaves stay locked even if a stray leaf-solve overwrites the
canonical files. The best parent of any run is also copied to
`.experiments/best/parent_routed.kicad_pcb` and `<projectname>_best.kicad_pcb`
at the project root for fab handoff.

### Score a layout

```bash
score-layout project.kicad_pcb
```

### Configuring Placement

Placement constraints live in `<project>_autoplacer.json` at the project
root. The autoplacer auto-discovers it; the file is project-agnostic --
it references components by ref designator (e.g. `J1`) or subcircuit
sheet name (e.g. `BATT`), nothing is hardcoded to a particular project.
See `examples/llups_autoplacer.json` for a full working file.

#### Pinning components to edges, corners, or zones

`component_zones` constrains where individual refs land on the board.
Three constraint types, all applied at solve time:

```json
{
  "component_zones": {
    "J1":  { "edge":   "left" },
    "J2":  { "edge":   "right" },
    "H4":  { "corner": "top-left" },
    "H86": { "corner": "bottom-right" },
    "BT1": { "zone":   "bottom" },
    "BT2": { "zone":   "bottom" }
  }
}
```

* `edge: left|right|top|bottom` — connector body flush with the named
  edge. Pads face inward, housing overhangs outward by
  `connector_edge_inset_mm`.
* `corner: top-left|top-right|bottom-left|bottom-right` — typically
  mounting holes. Locks at the corner with `mounting_holes.keepout.size_mm`
  reserved (see [Mounting holes](#mounting-holes) below).
* `zone: top|bottom|left|right|...` — soft confinement to a region.
  The component is locked inside the zone; the solver may place it
  anywhere within it.

When a ref is part of a child subcircuit (e.g. `BT1` inside the `BATT`
subcircuit), the constraint is propagated to the *block* during parent
composition, so the BATT block ends up zone-bottom-pinned at parent
solve time.

#### Backside THT components: enabling stacking

By default, the parent composer prevents two leaves from overlapping
when both have any same-layer copper -- a strict same-layer-outline
gate that catches CHARGER-style continuous-F.Cu shorts. PTH pads
register as copper on **both** F.Cu and B.Cu, so a leaf whose only
front-side copper is the shadow of through-hole pads (battery
holders, screw terminals, large barrel jacks) is treated as having
real F.Cu occupancy and rejects SMT-on-front stacking inside its
bbox -- even when the body centre is empty and stacking would be
physically fine.

To re-enable opposite-side stacking on top of such a leaf, open the
GUI's **Setup → Per-Component Placement Rules** tab, expand the leaf,
and toggle the sheet-level switch:

> ☐ → ☑ **Backside THT anchor (allow SMT-front leaves to stack on top)**

Click **Save to project JSON…**, review the diff modal, and confirm.
The toggle persists as a sheet-name entry under
`parent_placement.backside_through_hole_leaves`. For headless or CI
workflows the same key can be set by hand:

```json
{
  "parent_placement": {
    "backside_through_hole_leaves": ["BATT", "TERMINAL_BLOCK"]
  }
}
```

What the override does:

* Marks the leaf as having no F.Cu intent for the same-layer-outline
  gate, so SMT-on-front leaves may overlap inside its bbox.
* Tells the post-SA stack pass (`_stack_compatible_blocks`) to use
  it as a stacking anchor, actively row-packing front-only candidates
  inside its body.
* Leaves the per-pad sparse-rect overlap checks in place -- if a
  candidate's pads happen to land on the THT pads themselves
  (corner positions), the predicate still rejects that specific
  geometry.

The flag is keyed by `sheet_name` so any project can list its own
THT-back leaves; nothing is hardcoded to a single board. CHARGER-style
leaves with continuous F.Cu routing **must not** be enabled -- the
override there would let the original same-layer shorts return.

#### Candidate search

`parent_placement.candidate_search` controls the K-candidate search
loop. The picker stamps each candidate, runs DRC, scores by a
composite of opposite-side packing, courtyard overlap, ratsnest
length, and bbox density, and picks the highest-scoring candidate
whose stamped DRC reports `shorts == 0`:

```json
{
  "parent_placement": {
    "candidate_search": {
      "k": 4,
      "time_budget_s": 240.0
    }
  }
}
```

`shorts == 0` is the only hard gate. Geometry-validation results
(components/pads outside the auto-grown outline) are recorded on each
candidate for diagnosis but no longer reject -- letting routing run
on a violating layout produces a routed PNG showing exactly where the
problem is, which is more actionable than aborting the round.

#### Mounting holes

The `mounting_holes` config block parameterizes the corner-anchored
mechanical holes (H4, H86, etc.):

```json
{
  "mounting_holes": {
    "count": 2,
    "screw": "M3",
    "hole_diameter_mm": 3.2,
    "pad":     { "shape": "hexagon", "size_mm": 3.0 },
    "keepout": { "shape": "hexagon", "size_mm": 4.0 }
  }
}
```

| Field | Meaning |
|---|---|
| `count` | Target number of holes (informational; actual count is whatever the source PCB project ships). |
| `screw` | Free-form screw reference (`"M2.5"`, `"M3"`, `"#4-40"`). Documents intent; not parsed. |
| `hole_diameter_mm` | Drill clearance diameter for the screw. M3 default = 3.2 mm (clearance fit + fab tolerance). |
| `pad.shape` | `hexagon` (default), `circle`, or `square`. Reserved for the future footprint generator. |
| `pad.size_mm` | Outer extent of the exposed copper / annular ring around the hole, measured from hole center to the closest edge of the shape (radius for `circle`, half-width-across-flats for `hexagon` / `square`). Reserved for the future footprint generator. |
| `keepout.shape` | Same vocabulary as `pad.shape`. Reserved -- placer currently treats keepout as rectangular. |
| `keepout.size_mm` | Component-free zone radius (face-to-flat distance for `hexagon` / `square`). The placer reads this directly: a corner-anchored hole sits this far inboard from each board edge. Default 4 mm = M3 head 3 mm + 1 mm fab slack; bump to ~5 mm if you ship M3 + washer. |

Only `keepout.size_mm` currently affects geometry. The shape fields and
`pad.*` are plumbing for an upcoming change that lets KiCraft generate
or validate mounting-hole footprints directly from this block.

### Mutation Search Bounds

The GUI Setup tab exposes 39 searchable parameters that the evolutionary
optimizer mutates during `autoexperiment` runs. Users can narrow or widen
the search range (min/max) for each parameter to focus exploration.

Bounds persist across sessions automatically and flow to the optimizer via
`gui_param_ranges.json`. A shared `normalize_bounds()` helper validates all
bound inputs (rejects NaN/Infinity, clamps to spec domain, swaps inverted
ranges). The only enforced cross-parameter constraint is physical:
`via_drill_mm < via_size_mm` (annular ring requirement).

**Parameter groups:**

| Group | Params | Controls |
|-------|--------|----------|
| Placement Physics | 8 | Force strengths, cooling, iterations, convergence |
| Board Geometry | 6 | Dimensions, margins, grid snap, clearances |
| Edge & Connectors | 6 | Courtyard, connector gaps, insets, pad margins |
| SA Refinement | 6 | Temperature, cooling, move radius, swap/rotation |
| Routing | 7 | Trace widths, via dimensions, zone margin, KiCad Routing Tools |
| Thermal | 1 | Keep-away radius around hot components |
| Component Behavior | 1 | THT backside area threshold |
| Zone Pour | 4 | Clearance, fill thickness, thermal relief |

Run `autoexperiment` with `--param-ranges <file.json>` to override bounds
from the command line.

## CLI Commands

### KiCraft
- `kicraft validate STATE.json` — Validate a `.kicraft/state.json`
  against the `ConversationState` schema + library-pick rules.
- `kicraft list-leaves` — Print the "Available leaves" markdown
  block the architecture stage shows to the model.
- `kicraft synthesize STATE.json OUT_DIR [--smoke]` — Emit the
  KiCad file set from a complete state. The portable `kicraft` Agent Skill
  under `.agents/skills/kicraft/` owns the LLM-authored design stages.

### Core Pipeline
- `solve-subcircuits` — Hierarchical subcircuit placement and routing
- `compose-subcircuits` — Assemble solved subcircuits into parent boards
- `solve-hierarchy` — Full hierarchical solve (leaves → parents)

### Experiment Management
- `autoexperiment` — Automated experiment loop with parameter search
- `clean-experiments` — Clean up experiment artifacts (before/after/nuke)
- `watch-status` — Live terminal monitor for running experiments

### Scoring & Rendering
- `score-layout` — Score PCB layout quality
- `render-pcb` — Render PCB layers to PNG
- `render-drc-overlay` — DRC violation overlay on PCB render
- `render-failure-heatmap` — Routing failure heatmap

### Analysis
- `plot-results` — Plot experiment or scoring dashboards (auto-detects format)
- `diff-rounds` — Diff between experiment rounds
- `generate-report` — Generate scoring report
- `token-report`: Token usage + estimated cost from supported agent transcript JSONL files

### Board Manipulation
- `move-component` — Move a component to absolute position
- `align-components` — Align components along an axis
- `arrange-grid` — Arrange components in a grid
- `add-gnd-zone` — Add GND copper zone
- `cleanup-routing` — Clean up routing artifacts
- `split-schematic` — Split flat schematic into hierarchical sheets

### Inspection
- `list-footprints` — List all footprints with positions
- `check-trace-widths` — Check trace widths against minimum
- `run-drc` — Run design rule check
- `net-report` — Network connectivity report
- `inspect-subcircuits` — Inspect subcircuit hierarchy
- `inspect-solved-subcircuits` — Inspect solved subcircuit artifacts

## PD-powered display and speaker constructions

Native-USB ESP32-S3 boards retain a physical programming path and the exact
selected memory variant. A separate programming socket has a host-only 5 V VBUS
domain; it is not tied to the negotiated PD rail or the board's 5 V output.
The MCU owns its USB series pair when the socket's pair is disabled.

`hub75-sn74hct245-interface@3` buffers all thirteen HUB75 control channels and
defaults its outputs off through an MCU-controlled open-collector enable.
Panel OE is pulled high while disabled; MCU-facing channels have pulldowns.
Configure RGB, address, clock, latch and OE before asserting enable. The
compiler selects a reset-compatible GPIO, not an unqualified reset pull-up.
The panel's LED supply is external by default, separate from interface power.
Both HUB75 interfaces support A–D addressing only, not panels requiring E.
Configure all signals before enabling the drivers. Size the external pixel
supply, protection and power injection for the whole string; a logic-level
buffer does not supply the LEDs.

For an unspecified addressable-string header, the reviewed construction uses
WS2812-compatible buffered data and a three-pin header, not a screw terminal.
The maximum supported external-string allocation defaults to 0.25 A. Explicit
user loads are retained. Concurrent rail budgeting also includes these
conservative planning reserves, which are not measured consumption:

| Circuit | Supply | Reserve |
| --- | --- | --- |
| Passive-speaker amplifier | 5 V | 0.6 A |
| HUB75 control interface, excluding panel LEDs | 5 V | 0.1 A |
| External-string buffer, excluding the string | 5 V | 0.02 A |
| Fixed 9 V CH224K feed and sense | Raw VBUS | 0.01 A |
| Selectable CH224K feed and sense | Raw VBUS | 0.025 A |
| Controlled TPS26631 path and dividers | Path input | 0.003 A |

Downstream switching converters use an 80% planning efficiency; linear converters
reserve output current plus a 5% allowance. Behind a controlled series path,
bounded consumer allocations replace full rated converter output only when every
consumer is covered. Unknown loads and downstream series-path consumers retain
the full converter rating until their complete loads are accounted for. Source and
path allocations must both retain positive headroom, including a 5% input-voltage
allowance; a regulator's capacity is not an external load budget.
The 80% figure is an input-power planning allowance, not a guaranteed conversion
efficiency or a thermal qualification. Estimate device losses separately against
the actual copper, ambient temperature and manufacturer thermal reference.

The PD input uses `tps26631-pd-inrush-power-path@2` to keep downstream bulk and
regulators off the initial 5 V VBUS. Its reviewed 8–22 V operating circuit provides
hardware UVLO, controlled cold-start slew and PGOOD-controlled AP6320x enables.
The 9.09 kΩ limit setting allows a 1.65 A continuous path allocation, subject to
the negotiated contract and temperature. Recovery can bypass the cold-start
ramp; fault pulses can exceed that allocation. Raw USB capacitance must remain below
10 µF including tolerances, and downstream input-equivalent capacitance is limited
to 250 µF. No external blocking FET is fitted: never backfeed the protected rail.
These are calculated circuit constraints, not measured startup or thermal results.

PD assumptions state a numerical source contract, pre-negotiation availability
and fallback limits. A 5 V buck does not promise regulated 5 V from a 5 V fallback
input. Nominal and selectable/transient voltages propagate through a controlled
series path only when its complete actual support and pin graph are proven.

`pam8302a-pwm-speaker@2` provides filtered PWM audio and a bridge-driven header
for a default 8 ohm speaker rated at least 2 W. Neither speaker contact is ground.
The 2 W figure is the speaker's rating, not delivered audio power. Follow the
construction's PWM, lead-length, load and thermal constraints; CAD checks are
not powered-hardware measurements.
Module supply bypasses and the PAM8302A's local/bulk supply capacitors carry
canonical owned-pin placement contracts: supply terminals stay within 3 mm of
the actual supply pad. Capacitor grounds and the construction's actual ground
reference must share native filled copper or locally bonded vias within 3 mm;
a nearby same-net via is insufficient. This accommodates real package and RF
edge geometry without placing capacitors inside an IC footprint. These are
engineering locality bounds, not powered stability, audio or RF qualification.

An absent entry in the JLC assembly snapshot does not prove a library part is
fabricated. A fallback must match both its exact LCSC code and ordering code
against the live distributor. Assembly stock remains unverified, never copied
from retail inventory; unavailable or mismatched identity evidence still fails.
Known non-passive stockouts retain the existing explicit warning/substitution
policy. Assembled chip resistor/capacitor procurement remains strict.
The audit uses the same explicit procurement-code parser as BOM export; a C-number
embedded in a symbol or footprint name is not a selected part. Unpinned library
parts are checked against their owning manifest instead.

## ESP32 ROM-UART constructions

`esp32-s3-mini-1u-n4r2-uart-minimal@2` and
`esp32-c3-mini-1-h4x-uart-minimal@2` are production-eligible after independent
physical and fabrication audits of their four-layer 18 V sensor and two-layer
24 V relay references, respectively. Otherwise unconstrained matching module
requirements prefer these constructions; exact selected silicon is preserved.
Explicit recipe selections and native USB requirements retain their programming
contract rather than silently switching interfaces.

Both constructions expose a six-pin 3.3 V ROM-UART header with EN and BOOT
recovery; neither supplies native USB. The S3 1U module requires an external
antenna for radio use. Reference qualification does not establish RF performance,
firmware execution, an arbitrary supply/thermal domain, or fabrication readiness
of a different generated board; those require their own evidence. UART uses
compatible 3.3 V logic without competing power sources. Reference relay contact
ratings establish neither whole-board current ratings nor mains isolation.

For supported typed intents, the staged runtime can construct the functional
description and architecture without asking a model to rediscover the circuit:
24 V ESP32-C3 relay products with two to four outputs, or ESP32-S3 temperature
acquisition with one to four independent user buttons and a 6 V ≤ input < 30 V
DC supply. These are conservative planning domains, not whole-board operating
ratings. Existing schemas, source qualification, electrical/physical checks,
review and commit gates still apply. Unsupported facts retain the authored
path; incompatible already-committed descriptions are not rewritten.

Typed module, input-rail and copper-layer facts keep their original obligation
IDs. Copper-layer counts describe the board stack; contradictory counts are
refused. A generic named MCU can be owned by an explicitly selected reviewed
member instead of the default recipe. This does not make pinned variants
interchangeable or qualify an unavailable part.

The resulting compiler-owned BOM includes the actual support connections.
Accepting it preserves those verified ownership claims while clearing stale
authored wiring; final wiring acceptance still checks the complete graph.
Recovery BOOT/RESET controls do not replace requested user buttons. A generated
board still needs its own routing, manufacturing exports and independent audit.

Generic `STM32G0`/`STM32G030` requests use the reviewed
`stm32g030k6t6-minimal@4` LQFP-32 construction (C529331). Exact
`STM32G030F6P6` requests use `stm32g030f6p6-minimal@3` TSSOP-20 rather than
being relabelled K6. Both constructions own supply and NRST bypass placement:
each capacitor terminal must be within 3 mm of its corresponding MCU pad.
The reset limit is a conservative engineering bound implementing ST's
close-placement guidance, not a numerical manufacturer specification. The K6
symbol's no-connect contacts 19/21 remain unused. Earlier F6/K6 recipe versions
require real architecture/BOM regeneration; saved selections are not silently
relabelled. These are construction constraints, not independent acceptance
of a newly generated board.

Direct external ADC inputs on the reviewed STM32G030 F6/K6 constructions carry
source-owned connector/net/pin and supply/reference bindings into architecture
assumptions and the native root schematic. Signals must remain between VSSA and
the actual VREF+/VDD rail; they are not 5 V tolerant and must not be driven while
the MCU rail is unpowered or invalid. The conservative operating setup is total
Thevenin source impedance ≤1 kΩ, 12-bit conversion, actual ADC clock 0.14–16 MHz,
160.5 sampling cycles, and BOOSTEN selected at the 2.4 V VDDA threshold, with
DS12991 startup and calibration conditions. ADC-configuration firmware is not
provided; no sampling rate or accuracy is promised. Typed original signal-range,
power-off, impedance and performance obligations survive stage normalization;
incompatible obligations are refused, not replaced by the default. Absolute
source limits above 2 V are conservatively refused against the MCU operating
minimum, not because the regulated rail normally falls to 2 V. Original-prose
extraction is not guaranteed; independent original-requirements audit remains
necessary.

External-input contracts also require exclusive signal ownership. An onboard
sensor or other active output cannot share an externally driven ADC input net;
both architecture resolution and the composed wired graph check this.
An explicitly scoped onboard-sensor monitor output is different from an external
sensor input. Previously committed external-input contracts cannot be dropped
or relabelled as monitors to make a contradictory circuit pass.

An exact reviewed ordering code in a requirement's family field selects its
existing native construction and canonical family, rather than a model-owned
approximation of the internals. This does not recognize unreviewed prefixes,
override an exact user part, or bypass the construction's electrical envelope.

Product inventory qualification binds the selected catalog order to the
reviewed BOM/board symbol-and-footprint contract as well as its stock receipt.
Matching pin numbers alone do not prove that an ordered package lands.
Manufacturer-qualified records also retain their reviewed supplier order:
identical printed MPNs do not merge different manufacturers or land patterns.
Intentionally generic, null-MPN chip parts retain only the finite reviewed
standard-case exception, with an exact catalog package match; an explicit
unknown MPN cannot use that exception. Missing proof stays unverified.
This does not replace the independent audit of actual pad geometry and exports.
Recognized assembled chip-passive requests must resolve to an exact compatible
catalog package with verified sourcing, or report an actionable failure.
Zero-ohm values include `0Ω`, not numeric substrings in unrelated MPNs; an
unreachable or disabled retail check is unverified, not a successful selection.
An explicit catalog resistance (`22Ω`, for example) takes precedence over an
incidental `22R` substring in a manufacturer's order code; unequal physical
values remain incompatible regardless of the MPN text.
Header lowering owns generic SPI/I2C carriers. A misleading analog-header family
is normalized only for a committed generic-header physical class with an explicit
identity contact map; true analog-output classes keep their existing part-stage
owner. Exact carriers transfer only when their geometry is proven independently
of the unspecified-default list.
Reviewed three-, four- and six-contact BOOMELE/Ckmtw stock-pattern carriers and the
six-contact Amphenol C178289 carrier retain their exact declared pin maps.
Explicit gender, rows and contact counts are not silently changed, and a longer
strip is not a qualified cut-down substitute. Land-pattern qualification is
nominal dimensional evidence, not production-lot or fab-tolerance metrology.
Curated BOM normalization preserves an already selected equivalent order-code
spelling, so its reconstructed lowerer provenance and actual pin graph agree.
Sourcing annotations do not authorize changing the compiler-owned construction.
Native footprint readers scope their owning KiCad plugin and detach one native
copy before releasing its library cache. KiCad regenerates root and descendant
UUIDs; board insertion transfers ownership. Malformed files are rejected through
the native loader, not the unsafe direct-import error boundary.
The exact Samsung CL10A105KA8NNNC / C5673 record covers its nominal 1 µF,
25 V X5R 0603 pair; those ratings do not guarantee effective capacitance under bias.
Reopened run durations stop at the attempt's terminal timestamp, and a retained
uncommitted stage draft is not presented as an active writer after it stops.
Live elapsed time and last-event age refresh even when no new execution event
arrives; a quiet period never changes a run's status. Concept diagrams retain
their deterministic coordinates on finite hidden axes, avoiding singular graph
view transforms during tab transitions without stretching component symbols.
Each provider response attempt owns its own uncommitted draft, including transport
retries, successive tool-loop completions, and mixed reasoning/content deltas.
Earlier response history remains available in Technical details → Model transcript,
not mislabeled as reasoning-only text. Retained failed-candidate log lines do not
turn an active
automatic recovery or a successfully exported board into a current failure.
Current issue counts link to the affected stage, where concrete diagnostic leaves
and their evidence appear under Needs attention. Recovered retries remain in the
technical history rather than becoming outstanding warnings; historical guard
aborts without recorded detail do not imply a particular exceeded collection.

An `external_interface` obligation describes the board-side connection to a
named external protocol/load, not an onboard copy of that load. It requires a
reviewed construction and every required physical port binding. An external
strip connector cannot satisfy an onboard addressable-LED requirement.
Physical enable-jumper hardware and its control behavior remain separate
obligations. A fitted shunt is a qualified procured accessory, not merely an
assembly note; its separate procurement CSV ships in the fabrication package.

The A4988 carrier socket uses two 8-position rows on **12.70 mm** centers.
Fit the sockets and carrier separately. Match logic VDD to the controller,
set the current limit before use and keep the 8–24 V supply below 35 V during
connection and braking. The example uses 1.2 mm coil traces and a 1.5 mm
feed to the 100 µF/50 V bulk capacitor. The host must also provide a suitable
return and transient protection; the example is not a 2 A/phase rating.

Exact linear-regulator dissipation limits reject clearly excessive calculated
loss. Passing that absolute-limit check is not board thermal qualification.
The DRV8833 land no longer contains unspecified in-pad plated thermal holes;
ordinary-process assembly does not imply a guaranteed motor stall/current rating.
DRV8833 `@7` grounds AISEN/BISEN directly when current regulation is not requested;
it does not claim winding-current regulation or infer a winding limit from the
shared supply rating. Its externally low-biased control ports require MCU
reset-pull compatibility. Documented C3 pin facts qualify automatic allocations;
incompatible explicit GPIO choices and unknown required reset facts are refused.
Only explicitly MCU-bound control nets acquire those constraints; sheet
membership never invents a physical MCU connection. Unregistered MCU cores
cannot bypass a bound reset-control obligation through model-owned fallback.
This is a DC reset-bias contract, not a power-ramp or firmware guarantee.
Its motor-rail bulk capacitor is 100 µF/25 V, not a 6.3 V part below the
reviewed TVS clamp envelope. The `k7803m-3v3-reverse-blocked@3` composition
adds a qualified LTC4412/AO3401A reverse-blocking path and local controller
bypass. Its protected motor output must remain separate from the MCU supply.
The reviewed input is 6 V to below 30 V and the aggregate output limit is
0.5 A. Finite controller turn-off is not a zero-reverse-charge guarantee,
and neither the TVS nor the converter qualifies arbitrary motor regeneration.
Its protected VM rail also owns an exact 22 µF/16 V X7R ceramic
(EMK316BB7226ML-T), rather than counting the converter's upstream output
capacitor or the separate aluminum bulk as the local ceramic bypass.
VM ceramic, 100 nF, VINT and VCP capacitors have exact-pin constraints
within 3 mm; the charge-pump capacitor returns to VM, not GND.
This establishes the nominal bypass construction, not a guaranteed biased
capacitance or transient-performance result. Saved driver versions 1–6 require
architecture regeneration, not a relabel of the old BOM or wiring.
Board-wide counts already witnessed by distinct physical requirement owners
remain at board scope even when those owners share a sheet; they are not
multiplied into every local connector bank.

`ap63203-3v3@2` accepts 4.3–28 V at up to 1 A output; `ap63205-5v@3`
accepts 6–28 V at up to 1.5 A output. These limits include source variation.
`tlv62569-3v3@4` requires 4.5–5.5 V for its 0.5 A composition, not 2 A.
It uses the exact Cjiang FXL0630-2R2-M/C167218 2.2 µH land pattern,
one stocked Samsung CL21A106KAYNNNE/C15850 10 µF/25 V X5R 0805 input
capacitor pin-owned within 3 mm of VIN/GND, and two 10 µF/25 V output
capacitors. The smaller input package makes the declared native pin locality
physically attainable without relaxing clearance. Nominal capacitance and
typical inductor current figures are not guaranteed effective capacitance
or a board-level 2 A qualification.
`ah49entr-g1-analog-hall@2` owns the AH49ENTR-G1 VCC/OUT/GND pins
1/2/3, its manufacturer land pattern and a local 100 nF bypass. STM32G030K6
`@4` uses a six-contact SWD header; the older pin declaration
is not an alternative electrical implementation. Both STM32G030 F6/K6
constructions enforce the 100 nF local and 4.7 µF bulk capacitors against
their MCU's actual supply/ground pad centers, each within 3 mm. A local
100 nF capacitor does not discharge the bulk capacitor's separate obligation.

The `me6211-3v3@3`, `mcp1700-3v3@3` and `ams1117-3v3@3` constructions
compile both input and output capacitors into exact-pin owned-bypass constraints
within 3 mm. Their output budgets are 50 mA, 75 mA and 250 mA respectively.
Check effective capacitance, ESR, thermal rise and stability at the actual bias
and temperature. The TP4056 circuit targets 300 mA nominal with the specified
Top Power part; it does not provide cell protection or temperature cutoff.

Owned-bypass pin proof uses the canonical expanded recipe, including
instance-scoped internal nets, not just public port bindings. Saved ownership
labels or wiring alone cannot establish that proof.

An explicit all-connectors-on-one-edge requirement includes access-only
connectors such as SWD. Generated constraints preserve those owners and
the final native-board gate rejects missing, demoted or unmeasured owners;
ordinary placement hints cannot waive the original requirement.
Reviewed connector mating datums live in `kicraft.parts_library.footprint_opening`.
The reviewed XFCN PM254V-11 2/4/8-contact headers mate along Z; their edge
positions still require measurement, but an in-plane wire mouth is inapplicable.
An unknown or horizontal connector does not gain that exemption.
Enable-jumper ownership follows the committed functional block, not merely
the nearest reviewed header. Fitted-on/removed-off control uses actual
sourced rail voltage, an external bias and a qualified header/shunt pair.
Owned bypass groups reserve constrained geometry first and search compact
allowed owner orientations before locking soft poses. Pad locality,
courtyard clearance, keepouts and final-board margins remain hard constraints.
An owned-group capacity failure is recorded as a rejected, unrouted placement
round and reaches the existing bounded larger-canvas ladder. Placement-only
mode cannot accept it; malformed ownership, missing pads and mismatched nets
remain hard errors. No canvas-fill, round-count, time, clearance or final-board
requirement is relaxed.
Unexpected synthesis exceptions retain their concrete type and cause in a
native-failure report rather than fabricating an ERC result. The original
exception is re-raised and fresh-output invalidation is unchanged.

A lone edge header keeps its long axis parallel to the edge instead of
unnecessarily bisecting the leaf. Perpendicular bank packing applies when
at least two eligible single-row headers share that edge; explicit rotations
and measured connector mouths still take precedence.
Parent-outline repair includes full trace widths and via copper diameters,
including connector-defined edges; manual and standard outlines remain
authoritative rather than silently growing to fit.
Leaf progress uses planned hierarchy instances, including missing or failed
leaves during parent-only composition, rather than counting only saved successes.

Native document viewers own isolated same-origin frame lifetimes so refresh,
document switching and tab reparenting do not reconnect a vendor element
with an existing shadow root. Route progress distinguishes completed work
from search-budget usage; silkscreen counts complete logical labels rather
than individual rendered pieces. None of these UI states certifies a product.

## Saved recipe and spend safety

The reviewed library uses new versioned identities for all 67 circuits.
Existing projects retain their original evidence. Compatible selections are
migrated when read, but the BOM, wiring and layout must be regenerated.
Changes to supply limits, programming access, reset behavior or pin assignment
can require regenerating the architecture itself. Do not relabel old artifacts.
The explicitly pinned RP2040 `@4` remains available by exact ID only.

Reference boards are engineering examples, not fabrication approvals. Use the
current catalog version and its matching project rules. Check the specified
stackup, drill capability, via filling and capping, assembly side and paste
openings with the manufacturer. Verify thermal rise, startup, load steps and
interface behavior on hardware before relying on a rating.

Provider admission reserves conservative full-request exposure before dispatch.
Verified receipt cost is billed spend; failed, cancelled or missing-cost responses
retain uncertain exposure rather than being reported as free. Existing project,
daily and lifetime limits include outstanding reservations and uncertainty.
Project finalization reads the inclusive project-attributed priced ledger total
after post-design electrical-review and silkscreen calls. A failed ledger read
retains the known estimate without leaving the project permanently running;
uncertain provider exposure is still separate from priced spend.
Stage progress, successful synthesis and green checks do not establish a complete
fabrication-ready product.


## Package Structure

```
.omp/config.yml          # OMP bridge to the generic skill directory
.agents/skills/           # Portable Agent Skills (SKILL.md standard)
├── kicraft/              # Five-stage design interview + build handoff
├── kicraft-debug/        # Provider-backed stage review before commit
├── kicraft-investigate/  # Artifact-driven failure investigation
├── self-eval/            # Curated end-to-end regression batch
└── verify/               # Deterministic place/route replay verification
kicraft/
├── design/               # State schema, deterministic stage CLI, synthesis
│   ├── models.py         # Pydantic state slots
│   ├── library.py        # Leaf-library helpers
│   ├── synthesize.py     # Deterministic state -> file set step
│   ├── synthesis/        # KiCad emitters and deterministic checks
│   └── cli_app.py        # `kicraft` stage/build commands
├── autoplacer/          # Placement and routing engine
│   ├── config.py        # Default config + project config loader
│   ├── kicad_routing_tools.py  # pinned KRT adapter and copper custody
│   ├── routing_board.py        # pcbnew/DRC/copper helpers
│   ├── brain/           # Pure algorithms (no pcbnew dependency)
│   └── hardware/        # KiCad pcbnew API adapter
├── scoring/             # Layout quality scoring checks
├── cli/                 # CLI entry-point scripts
└── logging_config.py    # Structured logging setup
```

## Requirements

- Python 3.10+
- KiCad 9 with pcbnew Python bindings (on system PATH)
- KiCad Routing Tools source `0.20.2`, native router `0.20.1`. Upstream
  `3ceb773722bea67aa3685e7ee430c0c0d17ef38d` is only the bootstrap:
  use the [bundled runtime `f6fa9312` and strict frontend patch](docs/kicad-routing-tools-experiment.md).

## License

MIT
