---
name: kicraft-surprise-improve
description: Run a bounded live Surprise me improvement campaign on KiCraft: freeze diverse briefs, compare whole passes and qualify general fixes. Explicit offline requests review local evidence only. Not for ordinary PCB design, or for requests that only discuss, edit or test this skill.
compatibility: Live runs need the verified serving checkout, a dedicated private credential, read-only server visibility and an isolated browser. An external operator profile is optional. Offline review needs only a KiCraft checkout, Python and local fixtures or redacted evidence.
---

# Surprise briefs → whole-pass PCB comparison

- **Use kicraft-surprise-improve live** requests a **new live campaign**. No operator settings path is needed for the dedicated first-party account; `for N briefs` overrides five with a positive integer. With no live request, use offline review. Discussing the skill, quoting an error, planning, editing or testing it is not execution.
- **Use kicraft-surprise-improve offline** (or review only) uses local fixtures or private redacted copies to join saved outcomes and investigate and test in a non-serving checkout. Never touch live configuration, open a browser (even against a fixture server), probe services, call providers, deploy or spend. A historical journal or helper recommendation never grants live authority. **Use kicraft-surprise-improve resume `<campaign-directory>`** continues that exact live campaign, never the newest directory or an offline copy. For a different dedicated account or origin, a new start may optionally specify **with operator settings at `<path>`**.
- A live request selects the mode, not a spending limit or permission to publish, deploy or recover. Require independently confirmed approval for the exact account/origins, count, time window, USD campaign ceiling, replay cap and actions. If spend is not bounded, quote the verified whole-baseline maximum **N × P** (N briefs at project cap P) for approval; do not ask for a settings file. Freeze one baseline and the lower of requested and funded whole-cohort replays, at most ten. The local reservation ceiling **(1 + funded replays) × N × P** is not a spending target or guarantee of shared headroom. Resume uses the frozen cap. Do not replenish funds, extend deadlines, reset reservations, retry an intent or buy extra runs. A failed-only follow-up cannot validate this cohort.
- A pass is all N in frozen order, in groups of at most five, with no diagnosis-driven changes between groups. Neither mode tests **Surprise me**, which starts a paid design immediately. No headless paid evaluation, judge, canary, Support submission, paid CLI replay, or changes to site concurrency.

## Operating cadence and continuation

Own the loop from the journal: freeze → admit → join every outcome → assess the replay → propose and test a general fix → land on main → guarded deploy → replay. Continue to the next eligible action without waiting for another prompt. Report settled/total, what the user saw, what is proven vs uncertain, and the next action at meaningful boundaries. Before editing show the whole-pass report and the proposal's predicted result. Keep raw evidence private. A report, failed test or completed pass is a checkpoint, not a handoff. Wait on the actual observer, PR checks, drain or other named dependency; resume from the journal on wake.

Keep the actual UTC start (`started_utc`), `stop_new_utc` (new-work cutoff), and `end_utc` (reporting deadline) frozen from launch. Recheck the clock and current authority on every wake and immediately before each live action. Before an improvement drain allow all 900 seconds, the longest complete observed pass (first intent through last delivery check) and ten minutes for reconciliation before cutoff. Without complete observed timing, do not deploy an improvement. For a long supervised run record monotonic observation intervals, excluding interruptions, with owned work, result, budget and next action at transitions and at least every 30 minutes. At cutoff switch to read-only reconciliation and observation: no new reservation, paid submission, improvement deployment or replay. Report at `end_utc`; keep observing outstanding owned work to terminal. Untouched slots remain **not started**; the clock alone is neither settlement, `pass_stopped` nor `no_supported_fix`. If slots settle early, continue useful offline work without spending to fill the window.

From the checkout, after each admission/settlement boundary, scoped check, deploy or observer wake, derive the next **advisory** action. Set `CAMPAIGN` to the local campaign directory and `LIVE_SHA` to the independently verified loaded release for live work, or the release recorded by the historical evidence for offline review. This reads local records only; it does not load operator settings, log in, reserve, or promote. Live use requires the lock below.

```bash
PYTHONPATH="$PWD" "$PY" -B .agents/skills/kicraft-surprise-improve/cohort.py "$CAMPAIGN" "$LIVE_SHA"
```

- `reconcile_click`, `verify_release`, `reconcile_evidence`: resolve the exact missing evidence before any new side effect; keep observing already admitted work. Use independent read-only watchers on confirmed owned activity. On watcher expiration while activity remains verified, reattach at durable cursors rather than re-clicking or stopping a worker.
- `preflight_baseline`, `preflight_slot`, `await_settlement`: use §§1–4. These are not click permissions. On a progress wake rerun current live guards; after cutoff only reconcile and observe. Hold custody while owned work remains. Review legacy serial records historically; never convert them or buy controls to make them comparable.
- `explain_changed_blocker`: inspect every outstanding reference pass/slot pair in `references`. Append `blocker_reviewed` with the current `pass`, `release`, `reference_pass`, `slot`, private `evidence` and `outcome`: `progress` for witnessed within-stage progress or `no_progress` when the change did not advance the run. No progress is not a pass: carry the failure into the worklist. Missing or contradictory evidence needs `reconcile_evidence`. A review cannot waive a lost witness or clear a regression.
- `assess_replay_prediction`: compare the exact landed proposal's prediction with the completed cohort. Append `replay_assessed` with `pass`, `release`, `proposal_utc`, `candidate_sha`, private `evidence` and `outcome`: `validated` only for witnessed predicted progress with controls intact, `not_met` when witnessed but unsuccessful, or `unwitnessed` when the target path was not exercised. Continue to findings in all three cases, without repeating the same release to turn a miss into success. This receipt cannot waive missing evidence or authorize a replay.
- `investigate_and_propose`, `test_candidate`, `open_main_pr`, `guarded_deploy`, `preflight_replay`: follow §§5–6. Offline mode can qualify a proposal but stops short of live side effects. Record failed candidate tests and disqualifying PR checks as rejections, then act on the next finding. An `open_main_pr` action is not a deploy receipt.
- `investigate_rejected_findings`: inspect the saved candidate or isolated reconstruction for a different testable cause. Reopen only with fresh causal evidence; otherwise record an evidenced disposition (§5). Do not keep proposing the rejected patch.
- `await_investigation_dependency`: watch only named, concrete transient dependencies at finite boundaries. If one cannot clear under current authority, report it as blocked, not exhausted. `close_no_supported_fix` requires a fully accounted recorded worklist; an old `no_supported_fix` note has no authority.
- `handle_regression`: stop new clicks, observe admitted work and use guarded recovery in §5. After a health-verified forward revert, append `regression_handled` to the rejected pass with `known_good`, `restored_release` and private health `evidence`. For a complete pass, retain the losses and investigate from the restored base. For a partial pass interrupted by regression, verify restoration and finish as `checkpoint_stopped`; never refill it or qualify a fix from that subset. `close_authorization` and `checkpoint_stopped` end dispatch.
- For cutoff or a campaign-wide funding/authority failure append `work_paused` with `reason` (`cutoff`, `funding` or `authority`), `utc`, private `evidence` and `resume_when`. Bind to the current pass/release, or to pass 0 and the frozen baseline before any pass starts. A `checkpoint_work` leaves untouched slots not started. For funding/authority only, once independently rechecked under the same immutable authorization, append `work_resumed` with `pause_utc` and new guard `evidence`. A cutoff cannot be cleared. Clock and authority checks apply even before a checkpoint can be recorded.

## 1. Live preflight and custody

### Default launch (live only)

As the service user, use one persistent Bash shell. A present managed checkout marker must be a single absolute path. Without it, run the block from the checkout containing this skill (the documented deployment candidate is `$HOME/KiCraft`); corroborate the checkout against **both** serving processes before proceeding. Do not ask the operator to locate files.

```bash
enter_surprise_live() {
    local marker="$HOME/.config/kicraft/user-service-checkout" repo="$PWD"
    local -a checkout_lines
    if [[ -e "$marker" || -L "$marker" ]]; then
        [[ -f "$marker" ]] && mapfile -t checkout_lines <"$marker" &&
            [[ ${#checkout_lines[@]} -eq 1 && ${checkout_lines[0]} == /* ]] ||
            { printf 'Invalid managed checkout marker: %s\n' "$marker" >&2; return 1; }
        repo=${checkout_lines[0]}
    fi
    cd -P -- "$repo" || return 1
    PY="$PWD/.venv/bin/python"
    SKILL="$PWD/.agents/skills/kicraft-surprise-improve"
    [[ -x "$PY" && -f "$SKILL/live_start.py" ]] || return 1
    export PYTHONPATH="$PWD"
    umask 077
    install -d -m 700 "$HOME/.kicraft/debug" &&
        exec {SURPRISE_LOCK}>>"$HOME/.kicraft/debug/kicraft-surprise-improve.lock" || return 1
    if ! flock -n "$SURPRISE_LOCK"; then
        exec {SURPRISE_LOCK}>&-
        printf '%s\n' 'Cannot acquire surprise-improve campaign lock' >&2
        return 1
    fi
}
enter_surprise_live
```

If this fails, stop. Keep the lock FD open in this shell throughout live work, including browser calls, passive observation, patch preparation and rollout. Never take it in a subshell that exits immediately.

Before launch, establish the actual serving environment and `LIVE_SHA` using the evidence below, including the effective `KICRAFT_WEB_PORT`. Set `APPROVED_BUDGET_USD` from the actual approval. Pass any approved `--count`, `--replay-limit`, `--operator-settings`, `--stop-new-utc` and `--end-utc` overrides in the Bash array `APPROVED_LIVE_OPTIONS`. Without `--action`, only `design` is recorded. For wider scopes, repeat `--action` for `design` and each separately approved `main_pr`, `guarded_deploy` or `forward_revert`.

```bash
CAMPAIGN=$("$PY" -B "$SKILL/live_start.py" prepare --campaign-budget-usd "$APPROVED_BUDGET_USD" \
    "${APPROVED_LIVE_OPTIONS[@]}") &&
    printf 'Private campaign: %s\nResume: Use kicraft-surprise-improve resume %s\n' "$CAMPAIGN" "$CAMPAIGN"
```

Corroborate the complete private `launch.json` against the actual approval and verified serving binding before taking its SHA-256. The hash binds the receipt; it is not approval. Retain `APPROVED_SHA256` with the independently checked authorization for this exact launch and use that same value on resume. Never derive approval by hashing an unchecked receipt or reading the digest back from the manifest.

```bash
# Only after the corroboration above, capture the original digest once:
read -r APPROVED_SHA256 _ < <(sha256sum <"$CAMPAIGN/launch.json") &&
    PREFLIGHT_JSON=$(mktemp "$CAMPAIGN/preflight-XXXXXXXX.json") &&
    "$PY" -B "$SKILL/live_start.py" preflight "$CAMPAIGN" "$LIVE_SHA" new \
        --approved-sha256 "$APPROVED_SHA256" >"$PREFLIGHT_JSON" &&
    "$PY" -B "$SKILL/live_start.py" freeze "$CAMPAIGN" "$PREFLIGHT_JSON" "$LIVE_SHA" \
        --approved-sha256 "$APPROVED_SHA256"
```

On success, verify all frozen bytes and hashes, show the ordered functions privately, then use **Private login** below and proceed to §2. On failure, keep the evidence and report the actual blocker; no login or admission. A successful `prepare` is not preflight approval.

### Paths, serving proof and launch authority

`"$PY" -B "$SKILL/live_start.py" paths` prints candidate paths only. Keep private paths out of public issues. Do not scan home, dump a process environment or `.env`, or pick a recent project.

| Source | Candidate → effective evidence |
|---|---|
| Service checkout and release | `$HOME/.config/kicraft/user-service-checkout`, or the checkout containing the skill. Match both registered modules (`kicraft.server.web`, `kicraft.server.build_worker`), CWDs, boot/PID/start identities and service user. Derive `LIVE_SHA` from activation evidence correlated to those identities. `deployment_idle check` can corroborate registered processes and heartbeat, not attest a loaded SHA. Neither current HEAD, default paths nor HTTP success are activation evidence. |
| Port and origins | Match the effective `KICRAFT_WEB_PORT` (default `8080`) to the verified web PID's loopback listener and the active proxy route for the public origin (`deploy/Caddyfile` documents `kicraft.io` → `127.0.0.1:8080`). Pass that port in the serving environment. Verify the selected origins actually serve that release; preflight checks both `/healthz` and public `/login`, without redirects. The password-reset URL is not a login origin. |
| Web and worker logs | User units default to `<checkout>/logs/kicraft_web.log` and `<checkout>/logs/kicraft_build_worker.log`. Detached launchers honor `KICRAFT_WEB_LOG` / `KICRAFT_BUILD_WORKER_LOG`. Use the registered PIDs' actual output destinations, or the matching unit journal for journal-backed units. Correlate the current `[build-worker] ready` line and a heartbeat aged 0–15 s to the registered worker. |
| Accounts DB, spend ledger, projects | Preflight resolves these through `Settings.from_env()` **in the verified serving environment and CWD only**. Honor `KICRAFT_USERS_DB`, `KICRAFT_SPEND_LEDGER`, `KICRAFT_PROJECTS_DIR` (defaults `~/.kicraft/accounts.db`, `~/.kicraft/spend_ledger.db`, `~/.kicraft/projects`). Use the bound owner row's `dir_path` or the verified `projects_dir/<uid>/<pid>`. |
| External profile / credential | A new run selects explicit `--operator-settings`, then `KICRAFT_SURPRISE_OPERATOR_SETTINGS`, then `~/.kicraft/debug/surprise-improve-operator.json`. Only absence of that implicit last file selects built-in settings. Otherwise use the complete selected profile, never merge or fall through on error. Built-ins use `ui-drive@kicraft-test.dev`, `~/.kicraft/debug/live-cred.json` (or absolute `KICRAFT_SURPRISE_CREDENTIAL_PATH` for that same account), `https://kicraft.io` and the verified literal loopback origin. |

Match unit or detached launcher inputs and effective service settings without emitting secret values; pass the verified environment to the helper, not an arbitrary shell's overrides. Stop on missing evidence, unexpected deployable changes, or release/config ambiguity. Never restart to discover a release. Keep project cap, daily and total ceilings, design/provider settings, per-stage output/reasoning/serialization budgets and retry limits unchanged across passes. Check effective routing and any runtime overrides against the frozen policy. Do not alter limits to admit an otherwise refused slot.

A full external profile supplies exactly `account_email`, absolute `credential_path`, HTTPS `public_origin`, HTTP(S) literal-loopback `loopback_origin` (origins only), private `authorization_ref`, and UTC-aware `stop_new_utc` and `end_utc`. Its dates and restrictions remain verbatim. Profiles and credentials must be regular non-symlink files owned by the service user, mode `0600`. `prepare` checks the credential descriptor, not the contents. If unavailable, report the checked private location and the one-time secure provisioning remedy; no password resets, tier changes, alternate accounts, temporary copies, or demand for a settings JSON.

The built-in maximum window is start +8 h for new work and +8 h 30 min for reporting. Supply any narrower approved UTC bounds. For an approved eight-hour campaign use start +7 h 30 min for new work and +8 h for reporting. The window is not a runtime target or standing approval. `launch.json` records the original scope; the actual approval and its current unrevoked status govern all live actions. No extra paid diagnostics or direct restarts.

### Private login

4. After matching preflight and current authority, use an isolated browser, not an existing logged-in or relay profile. Open only the verified `operator['public_origin'] + '/login'`; refuse a different origin, including redirects, before entry. In the private browser-driving process call `load_operator_credentials(operator)`. It reads only the supplied absolute file using `O_NOFOLLOW | O_NONBLOCK`, verifies the open descriptor is regular/UID-owned/mode `0600` and requires exactly `{email, pw}`, exact email match and nonempty password. Use the returned values directly to fill the visible **Email** and **Password** fields and sign in once; do not print/return them, embed them in tool arguments or code, or expose them via instrumentation/screenshots/traces. If no private in-process fill path is available, stop. Confirm the exact signed-in account and usable composer. No fallback account/file, signup, password reset, tier change, customer account or admin bypass. Leave capture off until login is complete; redact sensitive URLs and payloads thereafter.

### Live-only, read-only server preflight

Under the same lock, run `preflight` from the verified serving checkout and environment. `new` uses the launch count and takes no index. For a frozen campaign, `next` checks an unstarted pass (before and after promotion as applicable); `pass` checks the current one after `pass_started`. `next` never permits a click. Set `NUMBER` to the exact journal pass index (0 for baseline), and use a fresh private snapshot for every check:

```bash
PREFLIGHT_JSON=$(mktemp "$CAMPAIGN/preflight-XXXXXXXX.json") &&
    "$PY" -B "$SKILL/live_start.py" preflight "$CAMPAIGN" "$LIVE_SHA" next "$NUMBER" \
        --approved-sha256 "$APPROVED_SHA256" >"$PREFLIGHT_JSON"
# After pass_started, and before each new intent:
PREFLIGHT_JSON=$(mktemp "$CAMPAIGN/preflight-XXXXXXXX.json") &&
    "$PY" -B "$SKILL/live_start.py" preflight "$CAMPAIGN" "$LIVE_SHA" pass "$NUMBER" \
        --approved-sha256 "$APPROVED_SHA256" >"$PREFLIGHT_JSON"
```

Require success; diagnose a nonzero result privately before any new side effect. Check `df -B1` also on the candidate worktree filesystem before creation; require 8 GiB free, as on the projects and evidence filesystems. Do not delete projects or logs to reclaim space.

First require the campaign ceiling to cover every past full-cap intent and all as-yet-unsubmitted slots in the guarded pass. Refused and uncertain clicks still consume their full reservation; no reservation is recycled, refunded or raised. Separately, at pass start require quota and both shared monetary ceilings for all N. Before each intent require quota for all still-unsubmitted slots **U** and shared headroom for `U*P + sum(max(0, P - billed_i - exposed_i))` on top of global billed day/total and reserved+uncertain exposure. Bound run amounts are lifetime usage; only a bound run with no spend rows counts as zero billed. Previous-pass or unrelated active identity, unbound run, pending intent, missing accounting or withdrawn authority blocks. The allowlist is not the entire account. Keep the site's quota transaction and atomic `SpendGuard.reserve`; local full-P reservations are not holds on site funds. Recheck matching operator, time, release, owner and approval immediately before the one allowed click; do not rerun the no-pending-intent check against your own just-recorded intent. If prevented after intent, resolve the reservation from evidence without another click.

### Freeze and resume

Only after successful `new` preflight, under the same lock and before login, freeze into the original launch directory. The verified serving release's generator takes the first distinct texts in distinct families within each group, with unique text across the campaign. Never click **Surprise me**, mutate its counter, filter for ease or replace duplicates with a paid draw. A partial freeze or insufficient diversity cannot be admitted or overwritten; preserve its evidence.

`campaign.json` freezes the launch path and approval digest, operator, actual start, resolved owner ID, effective policy, approved campaign budget, funded replay limit and ordered slots. `timeline.jsonl` is append-only; the lock holder owns all appends. Each pass record includes UTC, `pass` (0 = baseline), `release` (the measured pass SHA) and `kind`; slot records additionally carry `slot` and `brief_sha256`. Pass-wide records that reference cohort membership carry ordered `slots`. Flush/fsync appends and fsync containing directories for new files. Keep redacted receipts and downloads next to immutable `brief-NN/brief.txt` inputs. Do not archive credentials, cookies, `.env`, tokenized URLs, raw provider replies or customer logs; never publish private evidence paths.

New freezes opt into `reuse_review: "paired-v1"` without changing `cohort-v1`. Collect §6's bound evidence on the baseline and every replay; every settled replay slot needs an explicit paired review before the pass can be reported as compared or used for further dispatch. Do not retrofit this marker into an older manifest or infer reviews from legacy settlements.

For `resume <campaign-directory>`, acquire the same lock, set `CAMPAIGN` to that exact directory and re-establish serving evidence and the independently corroborated original approval. Never run `prepare` again. For a bounded launch-only directory where freezing never started, run `new` preflight and `freeze` against that directory; otherwise use the journal and `next`/`pass`. Before every live action use `load_live_start` with the frozen manifest, `approved_sha256=APPROVED_SHA256` and the specific `action` (default `design`). It verifies the original receipt, approved action, frozen limit and current clock and re-reads a recorded external source, never a new default. For an older frozen `cohort-v1` without the approval digest, use only its original independently verified restrictions; omit the new hash argument, never infer budget or actions from a legacy receipt. Without a launch receipt or marker also require the exact original external profile. Missing, mismatched or expired authority blocks new work, not observation. Do not repair the manifest or regenerate briefs.

## 2. Admit and detach; observe every worker

- Append `pass_started` with ordered `slots` and the independently verified `release` only if all N still fit the initiating request, frozen policy and §1 headroom. No second approval file within scope; a lower requested bound, revocation or failed guard still blocks admission. Observe every admitted slot from dispatch even when its tab is not visible. Admit in order within each group (≤5), without waiting for a sibling's stage, build or result. For N > 5 join that group's work before the next group without making changes or treating a group as a whole pass.
- Use **New design** in the isolated signed-in browser; wait for the previous `?project=` bookmark to disappear and the blank composer to appear. Fill `.kc-brief textarea` from `brief-NN/brief.txt` decoded strictly as UTF-8 and set **Auto default questions?** to the frozen value. Read back both exactly (no trim or appended newline). Restore the fill before reserving if composer reset erased it. Verify account, origin, release and effective settings.
- Before one **Design** click, durably append `click_intent` with `user_id`, the owner-only existing ID list `owner_watermark`, log cursors (UTC/device/inode/offset), `expected_generation` for a fresh project, `auto_default_questions` and `reserved_usd` equal to full P. The full reservation counts even on refusal. Immediately before the click, recheck `load_live_start` against the frozen manifest and current clock, the initiating request, signed-in account and serving identity. Record compose UI and UTC first feedback; never repeat an intent's click.
- Match the new `/?project=<id>` and visible Board ID to exactly one new private owner row since the watermark. Verify exact brief bytes/hash, defaults, fresh generation and matching `run_started` at the click boundary. Before advancing append `admitted` with verified `settings_match: true`, `user_id`, `project_id`, `attempt_generation`, `board_code` and `run_id`. Build the owner allowlist only from these verified bindings. **New design** calls `web.py::start_fresh`: it detaches the view, not the worker.
- On refusal, timeout, invalid submission or disconnect, reconcile the intent against the bookmark (or **My projects** → **Open**), owner watermark and scoped run evidence **before any further slot**. A unique verified admission may be acknowledged; a definite refusal becomes `not_admitted` with private redacted evidence, not a settled row. An ambiguous or misbound click blocks new admissions; never click again to resolve it. Append `pass_stopped` only when the pass is invalidated; observe already admitted work and preserve reservations, missing rows and uncertainty. Never substitute a slot or mark a partial pass complete.

## 3. Observe both surfaces and settle the whole pass

**UI:** Record UTC accessibility snapshot or screenshot, visible words, available actions and observed effects at compose, acknowledgement, Architecture/repair, question/failure, queue/build, terminal and reopen. From the screen alone: what is being built, wait or act, what survived a stop, what can I do, where is the PCB and what was verified? Report contradictory labels, silent stalls, inert or duplicate buttons, raw errors, stale previews, hard-to-find downloads and console-only defects. Reopen via the exact bookmark or **My projects** → **Open**, compare to live and reselect **Follow live stage** after inspecting another tab. Never click a paid retry to test an affordance. Mark unwitnessed states; a later screenshot is not live proof.

**Server:** Join `user_id + project_id + attempt_generation` to `run_id` and each `build_start.job_id`, including recovery jobs. Resolve `RUN` from the owner row's `dir_path` or `Settings.projects_dir/<uid>/<pid>`. Follow matching `provenance.jsonl` events by `(run_id,seq)` (`stage_start`, `retry`, `stage_diagnostic`, `stage_done`, `queue`, `build_start`, `build_done`, `run_finished`); reconcile terminal `events.jsonl` by `event_id` and current `.kicraft/state.json`. Follow only attributable web/worker log bytes using UTC and rotation-aware inode/offset cursors. Read each job's append-only `.kicraft/build.log` from its `build_start.log_offset` to the next job's start offset where applicable; no build log before build start is expected. No latest-project lookup, site-wide seed attribution or unbound stage stdout.

Prove actual overlap by intersecting each matching `stage_start`–`stage_done` UTC interval across distinct run IDs; pair within a run by stage drive (or ordered stage boundaries when drive IDs are absent). Report design-stage overlap separately from admission times and build/queue timings. Concurrent clicks, queued builds and open-ended intervals do not prove overlap. Do not buy another run to fill a timing gap. Corroborate actual serving web/worker release through settlement (including jobs starting late); an attempt spanning releases or unverified restart continuity invalidates the pass.

For the first blocker record exact run/stage/`stage_drive_id`, attempt ladder and `call_mode`, `failure_kind`, gate/diagnostic IDs, offending entity, evidence and last committed stage. Separate recipe/contract coverage, parse failures, transport, caps, interruption and stale UI. Record `execution_source` (local/constructed is not a lost provider call) and compare repeated vs changing refusals. Continue through later reached stages and align UI and server timelines by run and UTC without hiding disagreements. Each finding needs expected vs observed, user impact, evidence from both surfaces where witnessed, and a falsifiable after-fix result. For builds split queue, synthesis, leaf/parent routing and export; read the native subprocess's first concrete error, not the wrapper exit. Count repeated deterministic errors apart from distinct layout trials. Compare the same phase and acceptance condition; fast failure is not a speedup.

### Copyable owner/run queries and triage (read-only)

Set `UID_ARG` to the verified dedicated UID, not a customer UID. With no `PID_ARG` the snippet returns the owner watermark; use before and after the click. For detailed rows use the bookmark's `PID_ARG`; supply `GENERATION` once verified and `RUN_ID` only after joining it to that generation in the run journal. Keep output private; missing match is not zero billed.

```bash
"$PY" -B - "$UID_ARG" "${PID_ARG:-}" "${GENERATION:-}" "${RUN_ID:-}" <<'PY'
import json
from pathlib import Path
import sqlite3
import sys
from kicraft.server.config import Settings

s = Settings.from_env()
def ro(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    return con

def read(con, sql, **params):
    return [dict(row) for row in con.execute(sql, params)]

uid, pid, generation, rid = sys.argv[1:]
a = ro(s.users_db_path)
if not pid:
    print(json.dumps(read(a, 'SELECT id FROM projects WHERE user_id=:uid ORDER BY id', uid=int(uid))))
    raise SystemExit(0)
params = dict(uid=int(uid), pid=int(pid))
a.execute('BEGIN')
projects = read(a, '''SELECT board_code,brief,auto_default_questions,is_public,
    attempt_generation,status,dir_path,zip_path FROM projects WHERE user_id=:uid AND id=:pid''', **params)
if len(projects) != 1 or projects[0]['is_public'] != 0:
    raise SystemExit('no unique private owner project match')
p = projects[0]
if generation and p['attempt_generation'] != int(generation):
    raise SystemExit('generation mismatch')
rows = dict(project=p, jobs=read(a, '''SELECT id,status,rc,started_at,finished_at,log_path FROM build_jobs
    WHERE user_id=:uid AND project_id=:pid AND attempt_generation=:generation ORDER BY id''',
    **params, generation=p['attempt_generation']))
if rid:
    if not generation:
        raise SystemExit('bind the matched generation and proven run before querying the ledger')
    l = ro(s.ledger_path)
    l.execute('BEGIN')
    rows['stages'] = read(l, '''SELECT stage,stage_drive_id,ok,failure_kind,wall_s,execution_source
        FROM stage_runs WHERE run_id=:rid ORDER BY id''', rid=rid)
    rows['architecture'] = read(l, '''SELECT stage_drive_id,attempt,call_mode,outcome,diagnostic_codes,
        commit_gate_codes,rejection_signature FROM stage_attempts
        WHERE run_id=:rid AND stage='architecture' ORDER BY id''', rid=rid)
    rows['billed'] = read(l, '''SELECT COUNT(*) AS calls, COALESCE(SUM(cost_usd),0) AS usd FROM spend
        WHERE json_valid(meta) AND json_extract(meta,'$.run_id')=:rid''', rid=rid)
    rows['exposure'] = read(l, '''SELECT state, SUM(ceiling_usd) AS usd FROM provider_exposure
        WHERE run_id=:rid AND state IN ('reserved','uncertain') GROUP BY state''', rid=rid)
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
"$PY" -B -m kicraft.cli.triage stages "$RUN" --json
# After finalization:
"$PY" -B -m kicraft.cli.triage run "$RUN" --json
"$PY" -B -m kicraft.cli.triage audits "$RUN" --json
# GEN = project directory from the matching current generation's artifacts.project_dir:
"$PY" -B -m kicraft.design.cli_app artifacts --project "$GEN" --kind all --json
```

- A headline like **Design stopped**, a single job exit or an orphan event does not establish settlement. Optional review can be followed by routing; orphan followed by driver writes is stale. Check the exact job and `run_finished`; all five committed design stages do not prove delivery. For a budget refusal order attempts by attempt number (an audit may be inserted first) and distinguish stage call limits from project dollar caps. For `routing_exception` inspect the matching leaf/parent subprocess and native board before changing rules; verify the affected parts and nets.
- For exact parts bind manufacturer, MPN and supplier order to the actual drawing/revision, land/pin mapping, envelope and support circuit used in BOM/schematic/footprint, or mark not reached. Separately show dated assembly stock and retail orderability versus unchanged minimums. Catalog presence, alternates and undated listings are not approval.
- Collect the per-slot electrical and native evidence in §6 while observing each bound attempt, starting on the baseline. In particular, record what qualified content was available when the replay actually looked up its requests; a library entry seen only at settlement cannot prove it was warm.
- Settle only when current attempt, terminal journal/transcript and owner status corroborate `ok`, `failed`, `interrupted`, `review_required` or parked `awaiting_input` with no active driver or generation-scoped queued/running recovery job. If liveness is unproven mark unknown. A park is not permission to answer. Count one settled typed async failure and keep observing its siblings. Do not patch, deploy, retry or drop cohort members while collecting. Missing admissions, unknown liveness, mixed release or a systemic stop prevent qualifying a candidate on the subset.
- Once settled verify any reached delivery steps and append exactly one `settled` row tied to the admission. Use project-scoped interpretation from [kicraft-investigate](../kicraft-investigate/SKILL.md), not latest/scan or replay. Keep structural/redacted receipts only. Billed cost is the run-bound spend sum, not spend plus stage metrics. A best-effort triage verdict or arbitrary `generated/` child is not release evidence.

## 4. Verify what was delivered

1. Require all five committed stages (`intent`, `functional_spec`, `architecture`, `bom`, `wiring`), a current terminal matching `build_jobs` row (`status='done'`, `rc=0`) and current artifact status `ok`, `routed_pcb` and `fab_zip`. Inspect **Place/Route**. In live observation, arm `waitForDownload` **before** clicking the authenticated **Download KiCad project (.zip)**; save the resulting bytes privately. A server file or HTTP probe is not a browser delivery witness. Offline review can verify recorded bytes and their provenance, not create a browser witness.
2. Match download SHA-256 to `RUN/kicraft_project.receipt.json:archive_sha256`. In `zipfile` check CRCs and unique names. Use the current artifact basename to read `<stem>/release_manifest.json`; verify member hashes and coverage of the promoted `.kicad_pcb`, same-stem `.kicad_pro` and schematic. Match manifest/receipt `board_sha256` to the current routed board and ZIP board member. Require the matching board-bound `*.verification.receipt.json` with `fab_acceptable: true`. Bind fabrication receipt and nested ZIP to the same board and current `fab_zip`; check nested hash, CRCs, receipt member hashes, Gerber headers (including Protel suffixes) and Excellon `M48` drill header. Do not extract unknown paths or choose a file by mtime. Missing/mismatched evidence is not delivery.
3. Check material functions, named parts/interfaces and explicit constraints against the frozen original brief. Keep **PCB package delivered**, **brief/UX issues resolved** and **independent fulfilment verified** separate. Only the product's current artifact- and original-brief-bound audit (`web.py::_verified_fulfillment`) establishes the last. Do not generate an audit or claim physically tested hardware. rc0, placed/partial previews, stale archives and **Download editable draft source (.zip)** are not full delivery. If gates pass and the full download is offered with a review banner, verify the download and preserve the warning independently; never use a confirmation action to turn a draft into a full package.

For electrical function, trace actual power source through protection, conversion and return to each required load in the current BOM/netlist. A voltage in Architecture, a `PWR_FLAG`, clean ERC or routed export does not prove a powered load. For a suspected missing or misplaced 3D component, inspect side and pad coordinates before changing parts. STEP references prove occurrences, not body/lead alignment; verify native model pose against pads when the brief depends on fit.

## 5. Propose from the whole pass, land on main, and guard any promotion

- Before source edits, use §6's report. Show all slots: frozen function/hash, measured SHA, committed stages, first blocker and diagnostic/gate with attempts, build/queue outcome, actual package evidence, brief/UX and independent fulfilment, elapsed, billed and remaining exposure. Group by causal contract, not brief or error string. Append `findings_recorded` with ordered `slots`, private report `evidence`, and ranked `findings: [{"id": "usb", "witnesses": {"1": ["blocker", "check:build_ok"]}, "summary": "...", "evidence": "..."}]`. Cover every `uncovered_witnesses` signal (`blocker`, `status` where non-`ok` has no blocker, `check:<name>` for each false check). Other witnessed concerns can use empty signal lists for the affected slot. An empty batch is an explicit completed review, not a substitute for evidence. Newly exposed findings get fresh IDs.
- Before applying, append `proposal` with a unique `utc`, open `finding` ID and visible `prediction`. Show the owning boundary, failing examples, valid/invalid neighbors and what must stay working. Prioritize unsafe delivery, first blockers, then progress/recovery/usability. Never hand-edit a run, key fixes to brief/seed/project, weaken a gate, hide errors, change model/caps to pass, or answer a genuine unresolved material question.
- Work from the verified production base in a private non-serving worktree, with isolated fixtures and the appropriate venv. Test the scoped regression, neighbor and affected consumers without production DBs/providers. Validate parts/leaf changes through their actual consumers and a negative control (lookalike/out-of-envelope order, changed fab contract or damaged private copper for reuse). A passing test that merely reveals a different failure does not prove the prediction. Append `candidate_tested` only for a tested-only commit with `parent`, `proposal_utc`, `candidate_sha`, `checks.pytest.exit: 0` and `checks.acceptance: {"prediction": true, "controls": true, "evidence": "<private receipt>"}`. Offline success is not live validation.
- For a proven missed reuse, trace the first diverging owner: reviewed selection/lowering and BOM/wiring ownership, request identity/eligibility, library discovery or install, or parent composition/promotion. Compare the stable circuit graph separately from the work that generated it, and the native install separately from its parent preservation. Use the scoped earlier/current evidence to reproduce the miss offline at that boundary, not a paid diagnostic replay. Prove the unchanged eligible contract or undamaged warm instance now works, a passing neighbor and its downstream consumer still work, and an ineligible or changed contract is not reused (or, for preservation, damaged copper is rejected). Record the exact commands, outcomes and evidence in the normal candidate receipt.
- Rejected or held candidate: retain a recoverable **private** receipt (exact base/head or patch, proposal/finding, commands and decisive negative or missing evidence, owner and qualification condition where applicable), and append `candidate_rejected` with the current `proposal_utc`, `reason` and private `evidence`. This invalidates its deployment path without taking a replay and sets the finding aside pending a new lead. Continue with other open findings. Investigate rejected leads when no open ones remain, and reopen one only with new causal evidence via `finding_disposition` of `open`. Use `blocked` with causal evidence and a concrete `resume_when` for a held finding, `exhausted` for an evidenced lack of viable repair and `out_of_scope` for a justified unsupported or unauthorized change. An outage, rejected patch or elapsed clock alone does not close a finding. Publish only sanitized issue/checklist references, never raw evidence, private URLs or paths. Close as `close_no_supported_fix` only when the worklist accounts for the entire pass and all findings are exhausted or out of scope.

### Main PR receipt (required even for a small fix)

- For `open_main_pr`, recheck `load_live_start` for `action="main_pr"` and current authority before publishing to canonical `main`. Use the qualified tested head from the current verified serving base, with a sanitized description and checks. Verify the **exact** PR head/base and its required green merge-ref checks; missing or skipped required checks do not qualify. A moved base invalidates qualification: rebase, rerun the offline prediction and controls, and qualify the actual head/base before landing. Do not ship unrelated deployable changes or publish private history/artifacts.
- After landing, independently verify the PR's public HTTPS URL, merged head and landing commit, successful required **push** checks on that exact `main` SHA, ancestry from the verified production base, and that the landing tree is identical to the tested candidate tree (and matches the validated merge tree). Verify against fetched canonical `main`, not a branch name, local HEAD, or a copied check badge. Recheck the current main/base before activation; if either moved, reconcile and requalify under the new evidence rather than promoting a stale receipt.
- Append `candidate_landed` to the pass that produced the proposal. Use `proposal_utc` (current proposal), `candidate_sha` (tested head), `parent` (verified production base), `landing_sha` (verified main descendant with the equivalent tree), `pr` (public HTTPS PR URL), and `evidence` (private checked PR/main/tree receipt). Retain the associated private check IDs and SHAs. A rejected, stale or superseded proposal/receipt cannot authorize deployment. Without a matching current receipt there is no `guarded_deploy` or `preflight_replay`. With one, their returned `candidate` is the **landing SHA**, not the tested head. Without live authorization or an unchanged, fully funded whole-cohort replay, keep the verified candidate/receipt and do not deploy.

### Guarded promotion and recovery (live-only)

- Before promotion, recheck `load_live_start` for `action="guarded_deploy"`, current authority and landing receipt, all-owner visibility with the held lock, current §1 `next` preflight on the verified serving base, and time/headroom for the entire replay. Revocation or a narrower request still wins; do not promote outside approval. Keep `BASE_SHA` at the verified deployment base and `LANDING_SHA` at the receipt's fetched `main` commit. Preserve `deployment_idle check`'s redacted result and require `observable: true`. A fully visible busy release can drain; unregistered services and unresolved visibility aren't busy. Do not infer idle from missing markers, stale registration, zero jobs alone or an empty process list. Never cancel work, attach a debugger or direct-restart to find out. First rollout to an uninstrumented release is separate infrastructure work, not a campaign bypass.

  ```bash
  "$PY" -B -m kicraft.server.deployment_idle check
  # Only after the guards above pass and the fixed drain timeout fits before the cutoff:
  "$PY" -B -m kicraft.server.deployment_idle drain --timeout-s 900 --base "$BASE_SHA" --candidate "$LANDING_SHA"
  ```

- The admission pause spans the all-owner drain, repeated idle checks, fast-forward and canonical restart. A timeout before promotion leaves the release unchanged; if promotion/restart evidence is incomplete inspect actual HEAD and both registered processes, not the presence/absence of a printed line alone. Require `promoted == LANDING_SHA`, successful restart, new web and worker PID/start identities, current worker-ready marker, heartbeat aged 0–15 s and exact HTTP 200/`ok\n` at both authorized `/healthz` endpoints. Confirm `/login` is reachable and actual loaded release matches on both services. Preserve the private activation receipt. Before replay, verify journal action and run §1 again on the loaded landing with unchanged settings and full funding. Only then reattach or sign in as the same account and start a replay.
- On a proven regression, stop new clicks; observe and safely drain admitted work. Recheck `load_live_start` for `action="forward_revert"` and actual authority before publishing or activating a recovery. Forward-revert only the offending change on current main, preserve unrelated work and production data, and qualify the revert through an exact green main PR, equivalent landed tree and green push receipt. Use that descendant through the same observable deployment guard and post-activation checks. Never reset to an old commit, restore the production DB, bypass the guard or restart directly. Recovery outside the frozen authority, including after cutoff, needs separate explicit approval and current target/base/receipt/health guards, with no extension of the frozen campaign and no new paid submissions. Record `regression_handled` only after verified restoration.

## 6. Replay and compare without trading regressions

- For an authorized replay follow §2 for every frozen slot in order, using fresh project IDs, Board IDs and run IDs, new-project generations and unchanged exact bytes, defaults and provider/profile/caps. One verified landing SHA per pass. Include prior successes, failures, reviews and parks as controls. No random draw, **Continue design**, stage retry, rebuild or failed-only replay. Join all outcomes, including the native queue, and repeat §§3–4.
- `settled` carries the admission identities and actual `release`, `settings_match: true` only on verification, `status`, `settled: true`, `checks`, `blocker` and private detailed evidence. Checks use the five canonical stage names, `build_ok`, `package_delivered`, `fulfillment_verified` and stable named brief/UX predicates (e.g. `brief:load_powered`, `ux:reopen_preserves_recovery`). Carry prior predicate names for each slot. Use true/false/null: false is witnessed failure or known non-delivery; null is unknown/unreached. `blocker` is null or `{stage, failure_kind, signature}`, with the first canonical design stage or `build`, `delivery`, `fulfillment` and stable diagnostic attribution rather than volatile wording. Keep private timing, attempts, artifacts and cost receipts.

### Paired reuse review (every settled replay slot in a new campaign)

Pair the current admission by frozen `slot` and `brief_sha256` with earlier settled evidence from the same slot and a different `project_id`/`run_id`. Bind both receipts to the actual owner, attempt generation, release, stage drive and selected solver job/round where reached. Use the earlier known-good witness for each track; they need not be from the same pass. If none exists, use the real earlier paired attempt with its absent/unreached scope recorded as such. No latest-project lookup, same-project substitute or unrelated library history.

#### Reviewed electrical circuit

Corroborate scoped `recipe_selected`, work-unit provenance and committed graph for `constructed` vs `provider`. An aggregate provider call does not establish who owned this graph, and a provider reauthoring a proven eligible reviewed scope is a miss even if its graph matches. Re-expanding the unchanged reviewed recipe is deterministic construction, not model regeneration, and proves nothing about native reuse. A changed contract is not a miss.

For the electrical receipt, read the attempt's `.kicraft/state.json` with committed Architecture/BOM and corroborated completed Wiring, not a partial draft. Build two structured records in the same normalization on both sides:

1. **Contract identity:** anchor the scope by the committed Architecture requirement, versioned `recipe_selections`/`recipe_resolution` or reviewed lowerer, and its checked obligations. Preserve parameters, exact-part and interface/rail contracts, bound function ports and allocated physical pin numbers. Use BOM `recipe_ownership` / `lowerer_ownership` to map the realized portions; a fallback claimed by the model does not establish reviewed eligibility.
2. **Graph fingerprint:** map BOM `parts` by stable owner/role and occurrence (recipe instance + role or lowering requirement + role/index) and use the verified same roles for provider-generated parts if they can be matched by contract and pin/port evidence. Keep exact part identity, value, symbol and footprint. For the scoped `connections`, join each endpoint `ref` to the mapped part and retain its exact `pin`; preserve the complete terminal sets per net, boundary roles and directions from `inter_sheet_nets` / `edge_interfaces`, power-rail bindings and `no_connect_pins`. For an internal net without a contract role, use its sorted terminal set rather than a generated label. Keep multiplicity; don't collapse repeated channels or swap externally distinct pins. At the boundary use proven contract roles, not sort order or similar names to guess correspondence.

Hash each record's UTF-8 compact JSON with sorted keys and SHA-256; sort unordered row collections by their canonical JSON and preserve semantically ordered values. Retain the scoped normalized records and mapping as private evidence, excluding timestamps, paths, generated refs/UUIDs, prose and execution source from the hash. If the commits, scope completeness or stable port/instance correspondence cannot be proven, leave the relevant value unknown instead of calling a hash difference a miss. Source/ownership evidence stays separate from the graph fingerprint.

#### Qualified native leaf

Pair the current generated project's `.kicraft/qualified-leaf-requests.json` and its checked request identity hash with the matched solver round's `qualified_reuse` instance decision. Corroborate exact `(identity, content_hash)` availability **at lookup** in the configured library, before this attempt's own solve/publication. Confirm earlier independent qualification with `"$PY" -B -m kicraft.cli.leaf --library "$LIB" show "$ENTRY"` and the bound `qualification.json` (checked electrical/fab contract, independent local solve, native DRC and payload hash); an entry name or a later directory listing is insufficient.

Require `reused`, `local_solve_performed: false`, the matching remapped native snapshot, and accepted `qualified_block_preservation` for those exact instances (identity, content hash, footprints and copper), hash-bound to the selected parent and rechecked against the promoted board. Count unique qualified `(entry, content_hash)` separately from installed instances. `published`, `already_published`, same-project replication, schematic equality and incomplete parent evidence are not warm reuse. False requires an independently qualified, compatible candidate proven available at lookup plus witnessed bypass/re-solving, failed install or rejected preservation. A cold, unqualified or incompatible instance is not a miss; an unobserved lookup or missing parent evidence is not a confirmed failure.

Use the identity produced by `kicraft/leaf_library/qualification.py::synthesis_requests` and checked by `read_requests`, not a hash of the request file or sheet UUID. Keep the accepted content hash from the qualification and lookup/install records separate from the contract identity.

#### Record the paired checks

Use two exact, private, structurally redacted input JSON files per comparison. Both objects carry `slot`, `brief_sha256`, `project_id`, `run_id`; keep the full admission/job join in the private receipt. The optional `circuit` object carries the scoped `identity`, `fingerprint`, `reviewed`, `eligible` and `source` (`constructed` / `provider`). Earlier `leaves` inventories independently qualified `identity` and `content_hash` pairs; replay `leaves` has one row per `instance` with the corresponding lookup-time `identity`, `content_hash`, `eligible`, `status`, `local_solve_performed`, `installed_verified` and `parent_preserved`. Do not assert eligibility or fill a candidate hash from hindsight. Omit or use null for unproved scope facts; provide explicit empty inventories when known empty.

```bash
# SKILL is the skill directory; EARLIER_JSON, REPLAY_JSON and REUSE_RESULT are private files for this slot.
"$PY" -B "$SKILL/reuse_evidence.py" "$EARLIER_JSON" "$REPLAY_JSON" >"$REUSE_RESULT"
```

Keep the inputs and successful output with the scoped derivation privately. With different earlier passes, run once for each pair and take only that track's result from its invocation. A nonzero exit needs evidence reconciliation, not a default result. For each track report **proven reuse** (`true`), **proven miss** (`false`), or explicit `null` with reason: **not applicable** (known cold/incompatible/ineligible, or stage not reached) versus **unknown** (eligibility, source, lookup, install or preservation unproved). Null is not success, failure, or fabrication clearance. Record the redacted reason and boundary, even when both tracks are null.

After `settled`, append one `reuse_reviewed` per replay slot with its slot/hash, UTC, pass/release, `user_id`, `project_id`, `attempt_generation`, `board_code` and `run_id` matching that settlement. Include the exact `checks` object with `reuse:reviewed_circuit` and `reuse:qualified_leaf`, `earlier_passes` mapping those same two keys to the verified earlier pass indices, and `evidence` referencing the private inputs, output(s) and reasons. The journal reader joins these two values into the settled row's named checks; writing them just into a settlement cannot substitute for the bound review. Reconcile an absent review by appending it from the existing attempt evidence, never by editing a settlement or buying another run. Report each track separately alongside delivery and fulfilment; each false check supplies its own `check:reuse:reviewed_circuit` or `check:reuse:qualified_leaf` worklist signal. With the stated authority, follow §5's ranked worklist autonomously, including moving to the next open finding if a candidate fails.

### Derive the comparison

Use the append-only journal after corroborating settlement and paired reuse review, with `NUMBER` as the pass index; hold the lock when reviewing an active campaign. This snippet also works on an offline evidence copy without operator settings.

```bash
"$PY" -B - "$CAMPAIGN" "$NUMBER" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path('.agents/skills/kicraft-surprise-improve').resolve()))
from cohort import assess_pass, replay_journal

root, number = Path(sys.argv[1]), int(sys.argv[2])
campaign = json.loads((root / 'campaign.json').read_text(encoding='utf-8'))
with (root / 'timeline.jsonl').open(encoding='utf-8') as journal:
    passes = replay_journal(campaign, map(json.loads, journal))
if not 0 <= number < len(passes):
    raise SystemExit('pass not started')
current = passes[number]
cohort, rows = campaign['slots'], current['settled']
report = assess_pass(cohort, rows.values(), release=current['release'])
if current['stopped'] or current['pending']:
    print(json.dumps(dict(pass_number=number, state='incomplete', evidence=report,
                          reason='stopped pass or unreconciled clicks',
                          missing_reuse_review=current['reuse_review_missing']), indent=2))
    raise SystemExit(1)
if current['reuse_review_missing']:
    print(json.dumps(dict(pass_number=number, state='inconclusive', evidence=report,
                          missing_reuse_review=current['reuse_review_missing']), indent=2))
    raise SystemExit(1)
if number and report['state'] == 'ready':
    references = {'baseline': passes[0]}
    if number > 1:
        references['preceding'] = passes[number - 1]
    report = {label: assess_pass(cohort, rows.values(), release=current['release'],
                                 previous=prior['settled'].values())
              for label, prior in references.items()}
print(json.dumps(dict(pass_number=number, release=current['release'], assessment=report,
                      evidence=[rows.get(member['slot']) for member in cohort]), indent=2))
PY
```

Pair by slot and frozen hash, not completion order. An unstarted/missing/unsettled slot is incomplete. Mismatched settings, hashes, release or identity invalidate the comparison. Compare baseline and preceding complete pass: a true becoming false or a witnessed first blocker moving to an earlier canonical stage vetoes the candidate even if more boards ship. Lost witnesses are inconclusive. A later blocker is progress, not delivery. An evidenced same-stage change can be progress or no progress; preserve both the raw comparison and the exact prediction outcome. `compared` means comparable, not fixed. Cost and latency deltas alone are not causal proof.

Reuse checks follow the same no-regression rule: a previously proven reuse becoming a witnessed miss vetoes, while an unavailable witness is inconclusive where the previous pass proved it. Evidence of reuse alone does not explain a disappeared blocker or changed terminal outcome, or establish package delivery.

Stop new submissions on a proven regression without interrupting active workers; finish comparable evidence when possible and use §5. A further candidate requires a fresh whole funded pass, never recycled attempts. If the patched view was not exercised, reopen the original failure only in authorized live mode without paid retry, and mark what remains unwitnessed. Offline native diagnosis on a private copy is not production delivery. Report the paired table with actual full download, verified fulfilment and not-started distinguished, elapsed and billed deltas, scoped offline results, open findings, billed/exposed/reserved amounts and attribution gaps. Give the operator the private directory and `Use kicraft-surprise-improve resume <campaign-directory>` with that exact path; resume does not renew authority. A cohort comparison is not a population yield estimate.
