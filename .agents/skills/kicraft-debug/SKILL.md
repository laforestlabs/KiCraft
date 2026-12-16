---
name: kicraft-debug
description: Inspect KiCraft design diagnostics without modifying the accepted design. Also supports the legacy live cohort when explicitly requested under kicraft-debug. An unqualified live Surprise me improvement uses kicraft-surprise-improve; ordinary PCB design requests use kicraft.
compatibility: Requires the KiCraft server and design extras, OpenRouter configuration, and an agent capable of reading files, writing temporary files, and running local commands. Cohort mode additionally needs the production box (its live accounts database, spend ledger and web log), a browser session that can sign in to https://kicraft.io, and permission to restart the production services and spend provider budget.
---

# KiCraft stage debugger

Use the shared KiCraft design session on an isolated snapshot. Guide the user through one stage at a time. Do not emulate a stage, draft slot JSON yourself, or substitute the active agent's own model for the configured production provider.

## Invariants

These invariants govern workspace diagnostics. Cohort mode has no local project workspace and
never drafts a stage itself; see *Running the live cohort* for its own rules.

- Never use `cd`. The current working directory is the project workspace for the entire session.
- Read `.kicraft/state.json` at the start of every turn. An absent file means no stage has been accepted yet.
- Never hand-edit `.kicraft/state.json` or accept a stage from a debug artifact. Use the ordinary design session for changes to the project.
- Inspect one milestone at a time: `intent`, `functional_spec`, `architecture`, `bom`, `wiring`.
- Reuse the sibling `../kicraft/stages/<stage>.md` files as the canonical electrical and schema contract. Read the relevant specification; never restate or maintain a second contract here.
- The diagnostic artifact `.kicraft/debug/<stage>.json` contains the result and forensic trace. A redraft replaces it atomically.
- The default hard provider budget is $0.25 per draft. State that before the first provider call. Change it only on an explicit user request.

## Say it plainly

The owner reads every report. The pipeline's internal vocabulary is not an explanation.

- **Never** explain with an internal word: "facet", "slot", "candidate", "obligation",
  "component class", "semantic repair", "diagnostic", "lowerer", "recipe", "payload". Name
  the concrete thing instead -- the sentence in the brief, the part, the voltage, the pin,
  the connector, the line of the answer.
- Quote the machine's own words in backticks when they are the evidence, then explain them
  in the same sentence: ``the checker refused it -- `intent_quantity_subject_unbound`, "the
  count never says what it is counting"``. A quoted code is evidence, never the explanation.
- Every claim about what the machine did carries the line that shows it; every claim about
  money or saved state carries the figure.
- A worked example beats a rule. "Your brief asks for two JST-XH connectors; the answer does
  count two of them, but the parts library has no such part, so nothing can be placed" is a
  report. "The demanded class has no reviewed carrier" is not.
- Before sending, delete every sentence that would need a second sentence to be understood.
- If a review step must be named, name it by its subject in plain words: "the goal and the
  must-haves", "the guesses it made", "the parts on the power sheet" -- never "facet 2".

## Modes

A live Surprise me improvement that does not explicitly request `kicraft-debug` belongs to
[kicraft-surprise-improve](../kicraft-surprise-improve/SKILL.md). Under an explicit
`kicraft-debug` request, naming a stage or workspace means inspect that workspace. Driving live
briefs means the legacy **cohort** mode below. Use the ordinary design session, not diagnostic
artifacts, for unattended generation.

## Keep the owner oriented

A run that works silently for an hour is a run the owner cannot trust. Say where things stand
often, in plain words, and never let a long stretch pass unaccounted for.

- **After every step change of state** -- a draft came back, a complaint was found, a repair was
  attempted, a step was saved, a build started or finished -- post one short note: what just
  happened, what it means, and what happens next.
- **Keep each note to a few lines**: the fact, the consequence, the next action. No walkthrough, no
  restatement of the plan, no internal vocabulary (see *Say it plainly*).
- **Say the direction, not just the event**: "the parts step refused the connector we invented, so I
  am adding a real reviewed part and will draft again" beats "draft failed".
- **In cohort mode**, write a note per step boundary and per repair into the running log;
  keep it current and finish with the end-of-run summary.
- **Flag trouble early**: the first sign of a failing step, an unexpected refusal, a cost that
  looks wrong, or a decision you had to guess gets its own note, before you work around it.

## Session change totals (all modes)

Every debug session MUST end with a summary containing
**`Session changes: +N lines added, -M lines removed.`**
This applies to workspace and cohort diagnostics, including failed, stopped,
and read-only sessions. Report `+0` and `-0` when no changes remain.

- Before the first edit, preserve the starting contents of each file you touch and
  record which files are new. Keep this baseline across commits and session resumes.
- Measure the final diff against that baseline using `git diff --numstat` or an
  equivalent content comparison. Sum additions and removals separately across the
  session's source, tests, documentation, and other maintained project files.
- Include both committed and uncommitted session changes, new text files, and
  deleted text files. Exclude pre-existing or unrelated edits by others, generated
  board/run artifacts, and temporary probes. Report binary changes separately.
- These are start-to-finish counts, not editing churn: reverted edits contribute
  zero. Do not substitute a diff against the current `HEAD` or estimate the totals.
- Include `"changes": {"lines_added": N, "lines_removed": M}` in every
  machine-readable end summary as well.

## Resume selection

At the start of a turn, read state and inspect `.kicraft/debug/<stage>.json` for the stage in question. If none was named, select the first incomplete milestone. Compiler-owned connections alone do not prove wiring acceptance.

## State machine

### 1. Input checkpoint

Before spending provider budget:

1. Run side-effect-free `kicraft stage-prep <stage>`.
2. Read `../kicraft/stages/<stage>.md` relative to this `SKILL.md`.
3. Explain concisely:
   - reviewed upstream facts;
   - relevant `extras` supplied by stage prep;
   - decisions this stage is allowed to make;
   - decisions forbidden as premature or owned by another stage.
4. Request one focused confirmation or correction, then wait. Treat an unambiguous request to proceed with diagnosis as confirmation; do not repeat an already confirmed checkpoint. Do not call `debug-draft` before that confirmation.

### 2. Draft

Only after the user confirms or corrects the input checkpoint:

1. Use the original `brief.txt` when available; otherwise write the user's project brief verbatim to `/tmp/kicraft_debug_brief.txt`.
2. When guidance exists, write it verbatim to `/tmp/kicraft_debug_instruction.txt`.
3. When answering model questions, write a JSON list of `{text, answer}` objects to `/tmp/kicraft_debug_answers.json`.
4. Run:

```text
kicraft-stage-debug debug-draft --workspace . --stage <stage> \
  --brief-file /tmp/kicraft_debug_brief.txt \
  [--instruction-file /tmp/kicraft_debug_instruction.txt] \
  [--answers-file /tmp/kicraft_debug_answers.json] \
  --budget 0.25
```

5. Read `.kicraft/debug/<stage>.json`. Never infer candidate details from compact stdout.

If the command reports a provider/config failure, report the actual prerequisite or error. Never fall back to another LLM.

### Progress discipline

- Advance the investigation through preparation, drafting, review, repair or redrafting.
- At each review boundary, state the inspected decision in plain language and describe the next action.
- Never accept a stage, answer a material design question for the user or spend provider budget before the input checkpoint is done.


### 3. Guided review, one piece at a time

Do not dump prompt, raw response, tool trace, or full answer JSON by default. Walk the answer
in the pieces listed below, **one piece per turn**: say that piece in plain words, with the
exact lines that matter and the machine's own complaint beside them, then stop and wait before
the next piece.

Pieces of the review, in order:

- `intent`
  1. the goal, the must-haves it wrote down, and the parts it named;
  2. the guesses it made on the owner's behalf, and the board outline.
- `functional_spec`
  1. the functional blocks and their counts;
  2. the flows between them and where the system boundary sits.
- `architecture`
  1. the topologies, the supply rails, the protocols;
  2. the physical sheets, the reusable library blocks, the repeated groups;
  3. the nets that cross sheets and how the board gets programmed.
- `bom`: one sheet at a time. For each sheet: the parts and their jobs, the ratings, where the
  stock and sourcing facts come from, the quantities, the support parts, the substitutions, and
  any repeated arrays.
- `wiring`: one sheet at a time. For each sheet: power, programming, feedback, decoupling, the
  series components, and the pins deliberately left unconnected; finish with a whole-board
  check that every pin and net is covered.

### 4. Pipeline gap repair loop

Treat unexpected omissions, invalid decisions, repeated questions, and misleading diagnostics as possible production-pipeline gaps, not merely candidate feedback.

1. Maintain `.kicraft/debug/findings.json` as the running list for the debug run. For each gap record the stage, the observed failure and evidence, suspected cause, proposed fix, status (`observed`, `patching`, `validated`, or `unresolved`), and validation evidence. Never copy findings into `.kicraft/state.json`.
2. Decide whether the gap is candidate-specific or generalizable. Inspect the pending artifact trace and the production prompt, schema, validator, and stage code as needed. Explain the gap in plain language.
3. For a generalizable gap, patch the production source on the fly and add or update the smallest focused regression test that reproduces it. Never patch the pending candidate JSON.
4. Re-run that test, then run a fresh `debug-draft` for the same stage with the same brief, answers, budget, and accepted upstream state. Do not add an instruction that merely tells the provider to avoid the failure; the unchanged input is required to validate the pipeline patch.
5. Compare the replacement artifact with the recorded failure. Mark the finding `validated` only when the focused test passes and the original failure is absent from the fresh candidate. Otherwise keep it open, record the evidence, and continue diagnosis.
6. Resume the review at the piece that exposed the gap, and call out every other piece of the answer the redraft changed.

Candidate-specific preferences still use the feedback flow below. A pipeline repair does not grant commit permission and must leave `.kicraft/state.json` byte-for-byte unchanged.

At the end of the debug run, present the findings list with each patch and its validation result before handing control back to the ordinary `kicraft` skill.


### 5. Questions and feedback

If artifact status is `needs_input`, explain the blocking question and wait for the user's answer.
Use their exact answer in `--answers-file` to run a new diagnostic. Do not use a default or select a
suggestion on their behalf. A reported BOM deficit is a repair problem, not a user answer; diagnose
it in the shared session and never edit the accepted BOM from this skill.

For corrections, run a new `debug-draft` with `--instruction-file`, then review the changed evidence.
Never patch an artifact to make the result look accepted.

## Running the live cohort: five briefs, then fix, then rerun all five

The owner's words for this mode are the product's own -- "run five `Surprise me` briefs live on
kicraft.io", "auto through the site", "run them, fix it, run them again". Use this mode only on an
explicit request for live execution.

**Why five, and why all five again.** One brief can only show that a fix helps the case it targets.
The other four are the guard: a change that repairs one brief and breaks another is an unintended
consequence, and the cheapest moment to see it is the pass that introduced it. A fix is therefore
never validated on its own brief -- it is validated on the whole cohort, in the same pass, and a fix
that trades one brief for another is not accepted.

**"Live" is not negotiable.** The five briefs go through the public product: a browser session on
`https://kicraft.io`, the composer’s `Design` handler, the running web process and build worker, the
real provider budget and the real per-run cap. Generate and diversity-check the briefs before
launching them, as described below; `Surprise me` starts spending immediately and cannot preflight
a cohort. Never substitute `kicraft-stage-debug`, `kicraft.server.stage_driver run`, or the self-eval
batch for a pass: those tools are for diagnosis *between* passes, never for the passes themselves.

### Cohort 1. Surfaces and account

- Site: `https://kicraft.io` (Caddy in front of NiceGUI on `127.0.0.1:8080`). Read and drive it in a
  browser tab. A frozen or closed tab does not stop a run -- reopen it from the project page.
- Account: the drive account `ui-drive@kicraft-test.dev` (id 44, Max tier, verified) is a real row in
  `~/.kicraft/accounts.db`, so the cohort spends and meters the way a user's does. Keep its credential
  in `~/.kicraft/debug/live-cred.json` (mode 600, never in the repo); a session that created it may have
  left a copy at `/tmp/ui-cred.json`, which is readable as `{"email": ..., "pw": ...}`. If neither
  exists, set a fresh password with `kicraft-accounts reset-password ui-drive@kicraft-test.dev --set`
  and store it. The shared site password, if a fresh browser profile asks for it, is
  `KICRAFT_ACCESS_PASSWORD` in `.env`.
- Quota: Max is 20 designs per trailing 7 days, and only `running`, `ok` and `awaiting_input` rows
  consume a slot -- a `failed` run frees its slot. Five live briefs per pass is therefore cheap in
  quota; check the account's quota before the first pass and before every rerun, and never start a
  pass that cannot finish inside the window.
- Where each run writes itself down: `~/.kicraft/projects/<user_id>/<project_id>/.kicraft/state.json`
  (`stage_status[].diagnostics` carries the gate sentence), `~/.kicraft/accounts.db` (`projects` for
  status and cost, `build_jobs` for the build), `~/.kicraft/spend_ledger.db` (`stage_runs`, keyed by
  `run_id` `p<project_id>-…`, for per-stage attempts, wall time and cost), and `logs/kicraft_web.log`
  (`[surprise] seed=N brief='…'` on every click, plus one line per stage).

### Cohort 2. A pass: five diverse briefs, started through the live composer

1. **Select before spending.** `generate_brief(seed)` in `kicraft.server.examples` chooses a family
   independently for each seed, with replacement. Different seeds guarantee neither different
   families nor different text. Five consecutive `Surprise me` clicks are NOT a diverse cohort.
   Generate candidates without starting designs, using the product's generator unchanged. Recover
   the family from the generator's current selection logic (currently the first
   `random.Random(seed).choice(BRIEF_TEMPLATES)`); do not infer it from keyword regexes.
   - Freeze five distinct families, at most one of each: controller, sensors, display_led, power,
     analog, actuator. Take the first eligible candidate for each new family in seed order.
   - Also inspect the actual functions: reject near-duplicates differing only in output count,
     supply, MCU, connector, size, or stack-up. Different family labels alone are not sufficient.
   - Reject text already used by this drive account or a previous/discarded cohort. Use a fresh
     recorded seed range; do not reset or edit the product's persistent seed counter.
   - Do not filter for expected success, supported parts, simplicity, or convenient debugging.
     Diversity is the selection criterion, not a way to remove difficult briefs.
   - Save every considered seed, family, verbatim brief and acceptance/rejection reason in
     `selection.json`, and show the five chosen functions before launching. Freeze the accepted
     seed/text/family list in `cohort.json`. A replacement cohort starts its pass count at one;
     retain the discarded cohort's results and costs separately.
2. Sign in at `https://kicraft.io/login`; wait for the composer to be live. For each frozen brief:
   - use `New design` to detach from the previous run without stopping it;
   - replace the composer text with the exact generated brief; assert the DOM value equals it
     before pressing `Design` (a fill that appends silently changes the experiment);
   - press `Design` and record its board code and project id. This is the same live start handler
     that `Surprise me` invokes after generating its text.
   Start all five without waiting for their designs to finish; the build queue owns concurrency.
3. Assert exactly five new project rows, each with the corresponding frozen brief verbatim.
   A lost click is not a smaller cohort: recover the missing frozen submission, never pad with a
   newly drawn brief. If text was corrupted, preserve the excluded run and its cost, then restart
   the full pass with the same frozen five.
4. Wait for all five to reach a terminal status (`ok` or `failed`), watching the database rather than
   the page -- one `projects.status` row per brief, plus `build_jobs` and `stage_runs` for the finished
   ones:

```bash
# Confirm the five frozen submissions and their live statuses.
.venv/bin/python -c "
import sqlite3; a=sqlite3.connect('/home/kicraft/.kicraft/accounts.db')
print(a.execute('select id,status,board_code,cost_usd from projects where id between ? and ?', (<first>, <last>)).fetchall())"
```

   Post one short note per status change (*Keep the owner oriented*). A long `running` row is not stuck
   until the orphan reaper says so (`[reap] project <id> …` in the web log).
5. For each finished brief, capture the **outcome triple**: the terminal status; the last stage reached
   with its `failure_kind`; and the gate sentence from `stage_status[].diagnostics` (the run panel
   shows the same words, and for a `contract_rejected` failure the sentence names the thing that
   refused it). A brief that built is not fab-ready until its build job exits 0 and the fab outputs are
   in the generated tree.

### Cohort 3. Write the pass down before touching the source

One directory per cohort, `~/.kicraft/debug/cohort-<date>/`, holding:

- `cohort.json` -- the frozen five: seed, generator family, brief text verbatim, board code, project
  id, and the pipeline each row used (`projects.pipeline`); `selection.json` records diversity
  preflight and rejected draws. Backend switches and brief substitutions cannot masquerade as fixes.
- `pass_<n>.json` -- each brief's outcome triple, attempts, wall time and cost, and whether it reached
  fab-ready;
- `findings.json` -- one entry per gap: the briefs that showed it, the stage, the observed failure and
  its gate sentence, the suspected root cause, the production patch, the focused regression test, the
  status (`observed`, `patching`, `validated`, `unresolved`), and the before/after evidence for **every**
  brief in the cohort;
- `run-log.md` -- the short notes, in order, as the passes happened.

Nothing about the cohort may exist only in the chat; the pass record is what the comparison reads.

### Cohort 4. Fix, restart, rerun all five

1. **Triage.** For each failing brief, separate the generalizable pipeline gap (a contract, prompt,
   resolver or validator defect a patch can fix) from the capability request (a brief asking for
   something the curated library has no reviewed representation for -- a topology, a part class, a
   stack-up). Patch the first; record and surface the second for the owner's call, and never widen the
   library silently to make a brief pass.
2. **Patch at the source, with the smallest focused test.** Change production code, and add or update
   the test that reproduces the failure. Never patch a run's saved state, and never "fix" a failure by
   telling the model in an instruction to avoid it -- the rerun must show the unchanged brief passing
   on its own.
3. **One root cause per pass.** A pass can only attribute what it changed. When several fixes must land
   together they must share one class, and the pass still reruns all five as a set.
4. **Restart the product, so the rerun exercises the patch.** Nothing in a running web process changes
   under it. With no cohort run in flight -- a restart kills the design stages mid-flight, while a
   queued build survives -- use the canonical path:

```bash
./deploy/deploy-production.sh      # restarts both services, verifies web 200 + [build-worker] ready
```

   Re-login afterwards, because a restart drops sessions, and record the working-tree state in the pass
   record: these are uncommitted-tree fixes, and the restart runs what the tree holds.
5. **Rerun all five, same briefs, same order.** A fresh `Surprise me` click would draw five *different*
   briefs and void the comparison -- so `Surprise me` is not used at all in a rerun. Instead, put each
   recorded brief back into the composer verbatim and press `Design`, with the same `New design` between
   briefs and the same five-row assertion as in cohort 2: the composer's own handler does exactly what a
   `Surprise me` click does after it sets the text (compose the brief, then `start()`), so the entry
   point, the auto-defaulted questions, the caps and the queues are identical. Do all five, then wait
   and capture as in cohort 2.
6. **Compare every brief, not just the target.** Order the outcomes
   `intent < functional_spec < architecture < bom < wiring < build < fab-ready`, and mark each brief
   `improved`, `unchanged` or `regressed` against the previous pass. Anything that moved backwards -- an
   earlier stage now failing, a new failure kind on a brief that was already failing, a built board that
   no longer builds -- is an unintended consequence of the fix. Revert or refine it and say so, with both
   briefs' evidence.
7. **Iterate.** Repeat from cohort 2 with the cohort unchanged until all five are fab-ready or a stop
   condition below fires. State the pass cap before pass 1: the product's per-run budget bounds each
   brief, and when the owner sets no number of passes, default to at most three fix passes and say so in
   the first note.

### Cohort 5. Cohort stop conditions

The loop's stop conditions above still hold, plus these for a cohort:

1. all five briefs reach fab-ready -- the loop is done;
2. a brief whose failure reproduces identically twice with no generalizable cause found -- record the
   evidence, mark the finding `unresolved`, and move on rather than guessing;
3. a brief that needs a capability the curated library cannot express -- the owner's call, not a silent
   change;
4. the cohort's spend cap (state it before pass 1) -- on reaching it, stop cleanly and report what is
   saved;
5. a fix that has caused a regression twice, after a revert -- stop and hand the owner both passes,
   rather than iterating on a change that cannot be made to hold.

Never raise a cap, never widen the cohort, never drop a brief from the rerun to make the pass look
better, and never change a brief's text between passes -- a cohort whose five briefs changed proves
nothing about the four that were supposed to guard the fix.

### Cohort 6. End of cohort

One screen, in plain words: the five briefs and what each produced, the passes run, every fix with what
it targeted and what the guard briefs did, the guesses and capability requests awaiting the owner, and
the first thing a human should check, and the session's lines added and removed
(see *Session change totals*). Then the machine-readable last line, so a wrapper
can iterate without parsing prose:

```text
{"cohort": "<dir>", "passes": <n>, "briefs": [{"seed": <n>, "board": "KC-XXXXXX", "stem": "...", "outcome": "..."}],
 "fab_ready": <n>/5, "regressions": <n>, "findings": {"validated": <n>, "open": <n>},
 "changes": {"lines_added": <n>, "lines_removed": <n>},
 "cost_usd": <n>, "stopped": "<reason, or null>"}
```

Exit status 0 only when all five are fab-ready. A cohort that stopped early is never reported as
finished.

## Forensic requests

Reveal only the requested pending-artifact field:

- `show raw input` → `result.debug_context.prompt_state` and `extras`;
- `show exact prompt` → `result.debug_context.base_messages`;
- `show raw response` → `result.debug_context.raw_response`;
- `show tool trace` → artifact `events` filtered to tool/retry/serialization/reasoning events;
- `show candidate JSON` → `result.slot`.

Showing forensic data never changes state.

## Completion boundary

Report the observed diagnostic outcome and the unchanged accepted state. Hand control back to the
ordinary `kicraft` skill for generation or building. In cohort mode, the live product owns design and
build; report its actual verdict.
