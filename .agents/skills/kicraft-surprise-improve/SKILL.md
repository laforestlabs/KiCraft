---
name: kicraft-surprise-improve
description: Review a frozen cohort of diverse KiCraft briefs, compare whole-pass evidence and qualify general fixes. Defaults to offline review; an explicitly authorized live campaign can observe up to five overlapping designs and replay the same cohort on a verified main release.
compatibility: Offline review needs a KiCraft checkout, Python environment and local fixtures or redacted evidence. Live operation additionally needs a serving checkout, private operator settings, read-only server visibility, an isolated browser and explicit approval for the requested spend and release operations.
---

# Surprise briefs → whole-pass PCB comparison

- **Use kicraft-surprise-improve** means **offline**. Plan or review a five-brief cohort, use local fixtures or private redacted copies, join saved outcomes, and investigate and test in a non-serving checkout. No browser (even against a fixture server), clicks, service probes, provider calls, deployment, or spend. A historical journal or a helper recommendation never grants live authority. Offline copies are not resumable live campaigns.
- Explicit live start: **Use kicraft-surprise-improve live for N briefs with operator settings at `<path>`**. Omit the count for five; an explicit count must be a positive integer. Explicit live resume: **Use kicraft-surprise-improve live to resume `<campaign-directory>` with operator settings at `<path>`**. Verify the approval referenced by that file for the actual actions, account, host, count, caps and window. A file alone, an unattended window, or a request to discuss/edit the skill is not authorization. Refuse an invalid count or missing/mismatched settings before reserving, opening a browser, or deploying.
- A live campaign gets one baseline and at most **ten** whole-cohort improvement replays by default, only when explicitly funded and authorized. Use any lower approved cap from the start. At frozen project cap **P**, the default bounds are **11 × N** click intents and **11 × N × P** in local reservations (55 intents for five briefs). Resume uses the stored `replay_limit`, never the current default. Do not regenerate inputs, replenish funds, extend deadlines, reset reservations, retry an admitted slot or buy runs to reach the replay limit. An explicit post-closeout failed-only follow-up is separate and cannot validate this cohort.
- A pass is all N in frozen order, in groups of at most five, with no diagnosis-driven changes between groups. Neither mode tests **Surprise me**, which starts a paid design immediately. No headless paid evaluation, judge, canary, Support submission, paid CLI replay, or changes to site concurrency.

## Operating cadence and continuation

Own the loop from the journal: freeze → admit → join every outcome → explain paired changes → propose and test a general fix → get a green main PR landed → guarded deploy → replay. Report settled/total, what the user saw, what is proven vs uncertain, and the next action at meaningful boundaries. Before editing show the whole-pass report and the proposal's predicted result. Keep raw evidence private. A finished report, long native build or observably busy drain is not a reason to abandon admitted work.

Persist the actual UTC start (`started_utc`), `stop_new_utc` (new-work cutoff), and `end_utc` (reporting deadline), with the cutoff and deadline frozen in `campaign.json`'s `operator`. Recheck the clock on every wake, immediately before each intent and click and before a deploy. Before cutoff, allow enough time for guarded drain, whole-pass replay and closeout; estimate replay from the longest complete observed pass, first intent through last delivery check. Start no improvement drain whose timeout would reach the cutoff. At cutoff switch to read-only reconciliation and observation: no new campaign, reservation, paid submission, improvement deployment or replay. Report at `end_utc`; keep observing outstanding owned work to terminal. Untouched slots remain **not started**; the clock alone is neither settlement, `pass_stopped` nor `no_supported_fix`. If slots settle early, continue useful offline work without spending to fill the window.

From the checkout, after each admission/settlement boundary, scoped check, deploy or observer wake, derive the next **advisory** action. Set `CAMPAIGN` to the local campaign directory and `LIVE_SHA` to the independently verified loaded release for live work, or the release recorded by the historical evidence for offline review. This reads local records only; it does not load operator settings, log in, reserve, or promote. Live use requires the lock below.

```bash
PYTHONPATH="$PWD" "$PY" -B .agents/skills/kicraft-surprise-improve/cohort.py "$CAMPAIGN" "$LIVE_SHA"
```

- `reconcile_click`, `verify_release`, `reconcile_evidence`: resolve the exact missing evidence before any new side effect; keep observing already admitted work. Use independent read-only watchers on confirmed owned activity. On watcher expiration while activity remains verified, reattach at durable cursors rather than re-clicking or stopping a worker.
- `preflight_baseline`, `preflight_slot`, `await_settlement`: use §§1–4. These are not click permissions. On a progress wake rerun current live guards; after cutoff only reconcile and observe. Hold custody while owned work remains. Reconcile legacy serial records historically under their original authority; never convert them or buy controls to make them comparable. A historical manifest without exact frozen operator settings cannot authorize live resume.
- `explain_changed_blocker`: inspect each reference. If verified within-stage progress explains the only ambiguity, append `blocker_reviewed` with `pass`, `release` and `evidence: {"<slot>": "<private evidence reference>"}`. An introduced, earlier, unknown or disappeared blocker without witnessed progress requires `reconcile_evidence`; a review cannot waive a lost witness or clear a regression.
- `investigate_and_propose`, `test_candidate`, `open_main_pr`, `guarded_deploy`, `preflight_replay`: follow §§5–6. Offline mode can qualify a proposal but stops short of side effects. A rejected patch returns to the next finding without using a replay. An `open_main_pr` action is not a deploy receipt.
- `await_investigation_dependency`: watch only named, concrete transient dependencies at finite boundaries. If one cannot clear under current authority, report it as blocked, not exhausted. `close_no_supported_fix` requires a fully accounted recorded worklist; an old `no_supported_fix` note has no authority.
- `handle_regression`: stop new clicks, observe admitted work and use guarded recovery in §5. After a health-verified forward revert, append `regression_handled` to the rejected pass with `known_good`, `restored_release` and private health `evidence`. Keep the rejected pass and losses; investigate on the restored base, not by paying for another unchanged pass. `close_authorization` and `checkpoint_stopped` end dispatch.
- For cutoff or a campaign-wide funding/authority failure append `work_paused` with `reason` (`cutoff`, `funding` or `authority`), `utc`, private `evidence` and `resume_when`. Bind to the current pass/release, or to pass 0 and the frozen baseline before any pass starts. A `checkpoint_work` leaves untouched slots not started. For funding/authority only, once independently rechecked under the same immutable authorization, append `work_resumed` with `pause_utc` and new guard `evidence`. A cutoff cannot be cleared. Clock and authority checks apply even before a checkpoint can be recorded.

## 1. Live preflight and custody

**Everything in this section that touches a live system is opt-in.** The operator supplies a private JSON file outside the checkout; never create a live file from an example or discover one from defaults. `load_operator_settings(path)` accepts exactly these fields:

| Field | Required value |
|---|---|
| `account_email` | Exact email of the dedicated operator-controlled test account |
| `credential_path` | Absolute path to the separately supplied private credential JSON |
| `public_origin` | HTTPS origin only, without credentials, query, fragment or application path |
| `loopback_origin` | HTTP(S) origin only, with a literal loopback IP; no host-name fallback |
| `authorization_ref` | Private reference to explicit, current operator approval |
| `stop_new_utc` | UTC-aware cutoff for new work |
| `end_utc` | UTC-aware reporting deadline, at or after the cutoff |

The settings and credential files must be regular files owned by the effective UID with mode `0600`. Pass the selected settings file explicitly; do not read a live file in offline mode. Freeze the returned settings mapping verbatim as `campaign['operator']`. Use `live_dispatch_issues(operator, frozen=campaign['operator'], now=...)` and require an empty list on each live boundary. Only read-only **new** preflight uses the loaded settings as the proposed freeze. On resume or later action, missing settings, any mismatch or expiry blocks new work; never repair the manifest to match, substitute another file, or treat the reference string as proof the underlying approval still covers the action.

1. Hold the exclusive nonblocking campaign lock in a persistent Bash session throughout live work, including browser calls, passive observation, patch preparation and rollout; never in a subshell that exits immediately. If lock acquisition fails, stop. Check `df -B1` on the effective project and evidence filesystems before each admission and the candidate filesystem before worktree creation. Require at least 8 GiB free on each (an operator margin, not a web gate). Do not delete projects or logs to reclaim space.

   ```bash
   umask 077
   install -d -m 700 "$HOME/.kicraft/debug" &&
       exec {SURPRISE_LOCK}>>"$HOME/.kicraft/debug/kicraft-surprise-improve.lock" &&
       flock -n "$SURPRISE_LOCK"
   ```

2. Keep campaign files in a private directory with `umask 077`. `campaign.json` freezes the operator, actual start, resolved owner ID, effective policy, replay limit and ordered slots. `timeline.jsonl` is append-only; the lock holder owns all appends. Each pass record includes UTC, `pass` (0 = baseline), `release` (the measured pass SHA) and `kind`; slot records additionally carry `slot` and `brief_sha256`. Pass-wide records that reference cohort membership carry ordered `slots`. Flush/fsync appends and fsync containing directories for new files. Keep detailed redacted receipts and downloads next to immutable `brief-NN/brief.txt` inputs. Do not archive credentials, cookies, `.env`, tokenized URLs, raw provider replies or customer logs; never send evidence paths or private journal references to a public issue or PR.
3. Correlate registered web/worker processes by module, checkout and PID/start identity to the loaded release and effective settings. `git rev-parse HEAD` alone does not identify loaded code. Confirm the approved origins actually serve this release; HTTP success alone does not establish identity. Confirm current worker-ready log line from the effective launcher paths (`KICRAFT_WEB_LOG`, `KICRAFT_BUILD_WORKER_LOG` when set), and fresh heartbeat aged 0–15 s. Stop on missing visibility, unexpected deployable changes, or release/config ambiguity. Keep the project dollar cap, daily and total ceilings, design/provider settings, per-stage output/reasoning/serialization budgets and retry limits immutable across passes; verify other effective settings, including routing, against the private freeze without retaining secrets. Do not alter limits to admit an otherwise refused slot.
4. After matching preflight and current authority, use an isolated browser, not an existing logged-in or relay profile. Open only the verified `operator['public_origin'] + '/login'`; refuse a different origin, including redirects, before entry. In the private browser-driving process call `load_operator_credentials(operator)`. It reads only the supplied absolute file using `O_NOFOLLOW | O_NONBLOCK`, verifies the open descriptor is regular/UID-owned/mode `0600` and requires exactly `{email, pw}`, exact email match and nonempty password. Use the returned values directly to fill the visible **Email** and **Password** fields and sign in once; do not print/return them, embed them in tool arguments or code, or expose them via instrumentation/screenshots/traces. If no private in-process fill path is available, stop. Confirm the exact signed-in account and usable composer. No fallback account/file, signup, password reset, tier change, customer account or admin bypass. Leave capture off until login is complete; redact sensitive URLs and payloads thereafter.

### Live-only, read-only server preflight

Run from the serving repo with its verified effective environment and `PY="$PWD/.venv/bin/python"` under the held lock. Set `OPERATOR_SETTINGS` to the explicitly supplied file path and `LIVE_SHA` to the independently verified loaded release. Before a new campaign is frozen set `PREFLIGHT_MODE=new`, `NUMBER=N` (default `5`) and `CAMPAIGN` to the private evidence parent. For an existing campaign, set `CAMPAIGN` to its directory, `NUMBER` to the pass index and `PREFLIGHT_MODE=next` for an unstarted pass (before and after promotion as applicable), or `pass` after `pass_started` on the verified release. `next` never permits a click. Set `PREFLIGHT_JSON` to a fresh private snapshot path in the evidence filesystem. Run only after confirming the approval, registered processes, loaded release and worker-ready line; verify the exit status and keep the snapshot private. No live action may proceed on missing, failed or stale preflight; rerun immediately before every click, except that reconciliation of a pending click never involves another click.

```bash
umask 077
"$PY" -B - "$OPERATOR_SETTINGS" "$CAMPAIGN" "$PREFLIGHT_MODE" "$NUMBER" "$LIVE_SHA" >"$PREFLIGHT_JSON" <<'PY'
from contextlib import closing
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path('.agents/skills/kicraft-surprise-improve').resolve()))
from cohort import (SETTLED_STATUSES, admission_issues, assess_pass, live_dispatch_issues,
                    load_operator_settings, replay_journal)
from kicraft.server.accounts import TIERS
from kicraft.server.config import LEGAL_VERSION, Settings
from kicraft.server.spend_guard import _kill_switch_engaged, _today_start_iso

operator_file, root, mode, number, release = sys.argv[1:]
if (mode not in {'new', 'next', 'pass'} or not number.isascii() or not number.isdecimal()
        or (mode == 'new' and int(number) == 0) or not release):
    raise SystemExit('invalid preflight mode, count/pass or release')
root, number = Path(root), int(number)
operator = load_operator_settings(Path(operator_file))
campaign = None if mode == 'new' else json.loads((root / 'campaign.json').read_text(encoding='utf-8'))
now = dt.datetime.now(dt.timezone.utc)
frozen = operator if campaign is None else campaign.get('operator')
issues = live_dispatch_issues(operator, frozen=frozen, now=now)
if issues:
    raise SystemExit('live operator approval is missing, mismatched or expired')

for origin, path, loopback in ((operator['loopback_origin'], '/healthz', True),
                               (operator['public_origin'], '/healthz', False),
                               (operator['public_origin'], '/login', False)):
    args = ['curl', '-sS', '--max-time', '5', '--write-out', '%{http_code}']
    if loopback:
        args += ['--noproxy', '*']
    if path == '/login':
        args += ['--output', '/dev/null']
    probe = subprocess.run(args + ['--', origin + path], capture_output=True, check=False)
    expected = b'ok\n200' if path == '/healthz' else b'200'
    if probe.returncode or probe.stdout != expected:
        raise SystemExit('required service health or login check failed')

s = Settings.from_env()
keys = '''design_profile model backend provider_order provider_allow_fallbacks
          escalation_profile provider_fallback_profile max_price_prompt max_price_completion
          max_tokens_per_call design_reasoning_tokens reasoning_max_tokens design_temperature
          reasoning_repeat_window reasoning_repeat_threshold serialization_max_tokens
          serialization_retries serialization_escape_temperature stage_output_limits
          llm_max_retries review_model review_provider_order review_reasoning_tokens
          review_reasoning_effort review_max_tokens review_max_price_prompt review_max_price_completion
          review_reasoning_max_tokens review_wall_stall_s enable_draft_audit draft_audit_model
          enable_name_reconciliation enable_core_defaults stage_semantics contract_ladder
          project_llm_budget_usd daily_usd_ceiling total_usd_ceiling'''.split()
settings = json.loads(json.dumps({field: getattr(s, field) for field in keys}, allow_nan=False))
p, daily, total = s.project_llm_budget_usd, s.daily_usd_ceiling, s.total_usd_ceiling
current = None
if campaign is None:
    unsubmitted = number
else:
    with (root / 'timeline.jsonl').open(encoding='utf-8') as journal:
        passes = replay_journal(campaign, map(json.loads, journal))
    slots = campaign['slots']
    if len(slots) != campaign['count'] or not 0 <= number <= campaign['replay_limit']:
        raise SystemExit('campaign membership or funded pass missing')
    if settings != campaign['settings']:
        issues.append('effective settings differ from the frozen campaign')
    for slot in slots:
        data = (root / f'brief-{slot["slot"]:02d}' / 'brief.txt').read_bytes()
        if sha256(data).hexdigest() != slot['brief_sha256'] or type(slot['auto_default_questions']) is not bool:
            issues.append(f'corrupt frozen input or settings for slot {slot["slot"]}')
    if mode == 'next':
        if number != len(passes):
            raise SystemExit('pass already started or out of order')
        if passes:
            prior = passes[-1]
            if (prior['stopped'] or prior['pending']
                    or assess_pass(slots, prior['settled'].values(), release=prior['release'])['state'] != 'ready'):
                issues.append('preceding pass is not complete and coherent')
        elif release != campaign['baseline_release']:
            issues.append('wrong baseline release')
        unsubmitted = len(slots)
    else:
        if not passes or number != len(passes) - 1:
            raise SystemExit('requested pass is not the current pass')
        current = passes[-1]
        if current['release'] != release or current['stopped']:
            issues.append('wrong serving release or pass stopped')
        unsubmitted = len(slots) - len(current['intents'])

running, admitted, active_runs = set(), set(), []
pending = current['pending'] if current else set()
active_usage = []

def ro(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    return con

with closing(ro(s.users_db_path)) as a, closing(ro(s.ledger_path)) as l:
    a.execute('BEGIN')
    l.execute('BEGIN')
    matches = a.execute('''SELECT id,tier,role,email_verified,tier_expires_at,
                                  accepted_terms_version,billing_deleting
                           FROM users WHERE email = :email COLLATE BINARY''',
                        {'email': operator['account_email']}).fetchall()

    def setting(key):
        row = a.execute('SELECT value FROM app_settings WHERE key=?', (key,)).fetchone()
        return row[0] if row is not None else None

    beat = setting('build_worker_heartbeat')
    support = setting('support.auto_investigate_errors') == '1'
    uid = remaining = tier = None
    if campaign and (len(matches) != 1 or matches[0]['id'] != campaign['user_id']):
        issues.append('resolved owner differs from the frozen campaign')
    if len(matches) != 1:
        issues.append('dedicated account not uniquely resolved by exact email')
    else:
        u = matches[0]
        uid, tier = u['id'], u['tier']
        expiry = u['tier_expires_at']
        if (u['role'] != 'user' or not u['email_verified'] or u['billing_deleting']
                or tier not in ('pro', 'max') or (expiry and dt.datetime.fromisoformat(expiry) <= now)):
            issues.append('account is not an eligible verified private-project user')
        if u['accepted_terms_version'] != LEGAL_VERSION:
            issues.append('current account consent is missing')
        if tier in ('pro', 'max'):
            quota = TIERS[tier]
            cutoff = (now - dt.timedelta(days=quota['window_days'])).isoformat()
            used = a.execute('''SELECT COUNT(*) FROM projects WHERE user_id=:uid
                    AND status IN ('running','ok','review_required','awaiting_input')
                    AND created_at >= :cutoff''', {'uid': uid, 'cutoff': cutoff}).fetchone()[0]
            remaining = max(0, quota['limit'] - used)
        running = {tuple(row) for row in a.execute(
            '''SELECT user_id,id,attempt_generation FROM projects WHERE user_id=? AND status='running'
               UNION SELECT user_id,project_id,attempt_generation FROM build_jobs
               WHERE user_id=? AND status IN ('queued','running')''', (uid, uid)
        )}
        if current and uid == campaign['user_id']:
            for slot, binding in current['admitted'].items():
                pid, gen, rid = (binding[k] for k in ('project_id', 'attempt_generation', 'run_id'))
                key = (uid, pid, gen)
                row = a.execute('''SELECT attempt_generation,board_code,brief,is_public,
                                          auto_default_questions,status,dir_path
                                   FROM projects WHERE user_id=? AND id=?''', (uid, pid)).fetchone()
                if (row is None or row['attempt_generation'] != gen or row['is_public'] != 0
                        or row['board_code'] != binding['board_code']
                        or row['auto_default_questions'] != slots[slot - 1]['auto_default_questions']
                        or sha256(row['brief'].encode('utf-8')).hexdigest() != binding['brief_sha256']):
                    issues.append(f'admission identity no longer matches owner row for slot {slot}')
                    continue
                workspace = Path(row['dir_path'] or s.projects_dir / str(uid) / str(pid))
                with (workspace / 'provenance.jsonl').open(encoding='utf-8') as provenance:
                    start = json.loads(provenance.readline())
                if (start.get('kind') != 'run_started' or start.get('run_id') != rid
                        or start.get('mode') != 'design'):
                    issues.append(f'unbound run journal for slot {slot}')
                    continue
                settled = current['settled'].get(slot)
                if settled:
                    if (key in running or settled['settled'] is not True
                            or row['status'] not in SETTLED_STATUSES or row['status'] != settled['status']):
                        issues.append(f'settlement no longer corroborated for slot {slot}')
                    continue
                admitted.add(key)
                active_runs.append(rid)

    exposure_filter = "state IN ('reserved','uncertain')"
    invalid = "typeof({column}) NOT IN ('integer','real') OR {column}<0"
    if (l.execute('SELECT 1 FROM spend WHERE ' + invalid.format(column='cost_usd') + ' LIMIT 1').fetchone()
            or l.execute(f'SELECT 1 FROM provider_exposure WHERE {exposure_filter} AND ('
                         + invalid.format(column='ceiling_usd') + ') LIMIT 1').fetchone()):
        issues.append('invalid ledger amount')
    billed_total, billed_day = l.execute('''SELECT COALESCE(SUM(cost_usd),0),
         COALESCE(SUM(CASE WHEN ts>=? THEN cost_usd ELSE 0 END),0) FROM spend''',
         (_today_start_iso(),)).fetchone()
    exposure = dict(l.execute('SELECT state, SUM(ceiling_usd) FROM provider_exposure '
                              f'WHERE {exposure_filter} GROUP BY state'))
    for rid in active_runs:
        billed = l.execute('''SELECT COALESCE(SUM(cost_usd),0) FROM spend WHERE
            CASE WHEN json_valid(meta) THEN json_extract(meta,'$.run_id') END=?''', (rid,)).fetchone()[0]
        exposed = l.execute('SELECT COALESCE(SUM(ceiling_usd),0) FROM provider_exposure '
                            f'WHERE {exposure_filter} AND run_id=?', (rid,)).fetchone()[0]
        active_usage.append((billed, exposed))

now = dt.datetime.now(dt.timezone.utc)
beat_age = (now - dt.datetime.fromisoformat(beat)).total_seconds() if beat else None
kill = _kill_switch_engaged(s)
if kill:
    issues.append('live kill switch engaged')
if support:
    issues.append('support auto-investigation may separately bill headless agents')
if beat_age is None or not 0 <= beat_age <= 15:
    issues.append('missing or stale build worker heartbeat')
issues.extend(admission_issues(running=running, admitted=admitted, pending_intents=pending,
    remaining=remaining, unsubmitted=unsubmitted, cap=p, active_usage=active_usage,
    billed_day=billed_day, billed_total=billed_total, exposure=sum(exposure.values()),
    daily=daily, total=total))
free = {}
for name, path in [('projects', s.projects_dir), ('evidence', root)]:
    row = subprocess.check_output(['df', '-B1', '--output=avail', '--', str(path)], text=True)
    free[name] = int(row.splitlines()[-1].strip())
    if free[name] < 8 * 1024**3:
        issues.append(f'{name} filesystem below 8 GiB free')
issues.extend(live_dispatch_issues(operator, frozen=frozen))
print(json.dumps(dict(utc=now.isoformat(), release=release, mode=mode, number=number,
    operator=operator, uid=uid, tier=tier, remaining=remaining, unsubmitted=unsubmitted,
    running=sorted(running), admitted=sorted(admitted), pending_intents=sorted(pending),
    settings=settings, billed_day=billed_day, billed_total=billed_total, exposure=exposure,
    heartbeat=beat, heartbeat_age_s=beat_age, kill_switch=kill,
    support_auto_investigate=support, free_bytes=free, blockers=issues), indent=2))
raise SystemExit(bool(issues))
PY
```

At pass start require quota and both monetary ceilings for all N. Before each intent require quota for all still-unsubmitted slots **U** and shared headroom for `U*P + sum(max(0, P - billed_i - exposed_i))` on top of global billed day/total and reserved+uncertain exposure. Bound run amounts are lifetime usage; only a bound run with no spend rows counts as zero billed. Previous-pass or unrelated active identity, unbound run, pending intent, missing accounting or withdrawn authority blocks. The allowlist is not the entire account. Keep the site's quota transaction and atomic `SpendGuard.reserve`; local full-P reservations are not holds on site funds. Never recycle, refund or raise them. Recheck matching operator, time, release, owner and approval immediately before the one allowed click; do not rerun the no-pending-intent check against your own just-recorded intent. If prevented after intent, resolve the reservation from evidence without another click.

### Freeze a new live campaign (no submissions)

Only immediately after successful `new` preflight, under the same lock and before login, run the verified serving release's generator. Set `REPLAY_LIMIT` to the explicitly funded number of improvement passes (at most `DEFAULT_REPLAY_LIMIT`; zero permits baseline only). The generated first family choices are sampled with replacement; the helper takes the first distinct texts in distinct families within each group, with unique text across the campaign. Never click **Surprise me**, mutate its counter, filter for ease or replace duplicates with a paid draw.

```bash
CAMPAIGN=$(mktemp -d "$HOME/.kicraft/debug/surprise-improve-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX") &&
"$PY" -B - "$CAMPAIGN" "$PREFLIGHT_JSON" "$NUMBER" "$LIVE_SHA" "$OPERATOR_SETTINGS" "$REPLAY_LIMIT" <<'PY'
import json
import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path('.agents/skills/kicraft-surprise-improve').resolve()))
from cohort import DEFAULT_REPLAY_LIMIT, live_dispatch_issues, load_operator_settings, select_briefs
from kicraft.server.examples import BRIEF_SEED_MODULO

root, snapshot = map(Path, sys.argv[1:3])
number, release, operator_file, replays = sys.argv[3:]
if (not number.isascii() or not number.isdecimal() or int(number) < 1
        or not replays.isascii() or not replays.isdecimal() or int(replays) > DEFAULT_REPLAY_LIMIT):
    raise SystemExit('invalid count or funded replay limit')
count, replay_limit = int(number), int(replays)
pre = json.loads(snapshot.read_text(encoding='utf-8'))
operator = load_operator_settings(Path(operator_file))
if (pre['blockers'] or (pre['mode'], pre['number'], pre['release']) != ('new', count, release)
        or live_dispatch_issues(operator, frozen=pre.get('operator'))):
    raise SystemExit('matching successful new preflight and unexpired approval required')
os.umask(0o077)

def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def write_new(path, data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)

def encode(record):
    return (json.dumps(record, ensure_ascii=False, indent=2) + '\n').encode('utf-8')

sync_dir(root.parent)
if (root / 'selection-start.json').exists():
    raise SystemExit('already started freezing; retain the recorded seed and inputs')
first_seed = secrets.randbelow(BRIEF_SEED_MODULO)
write_new(root / 'selection-start.json', encode(dict(first_seed=first_seed)))
slots = select_briefs(first_seed, count)
for member in slots:
    folder = root / f'brief-{member["slot"]:02d}'
    folder.mkdir(mode=0o700)
    brief = member.pop('brief')
    write_new(folder / 'brief.txt', brief.encode('utf-8'))
    member['auto_default_questions'] = True
write_new(root / 'timeline.jsonl', b'')
write_new(root / 'campaign.json', encode(dict(protocol='cohort-v1', count=count, replay_limit=replay_limit,
    first_seed=first_seed, started_utc=pre['utc'], operator=operator, user_id=pre['uid'],
    settings=pre['settings'], baseline_release=release, slots=slots)))
PY
```

Show the ordered frozen functions privately. Require the complete manifest and verify all bytes and hashes before use. A partial freeze or insufficient diversity cannot be admitted. Resume only from persisted bytes and hashes, never another seed or regenerated input.

## 2. Admit and detach; observe every worker

- Append `pass_started` with ordered `slots` and the independently verified `release` only if all N still fit whole-pass authority and §1 headroom. Observe every admitted slot from dispatch even when its tab is not visible. Admit in order within each group (≤5), without waiting for a sibling's stage, build or result. For N > 5 join that group's work before the next group without making changes or treating a group as a whole pass.
- Use **New design** in the isolated signed-in browser; wait for the previous `?project=` bookmark to disappear and the blank composer to appear. Fill `.kc-brief textarea` from `brief-NN/brief.txt` decoded strictly as UTF-8 and set **Auto default questions?** to the frozen value. Read back both exactly (no trim or appended newline). Restore the fill before reserving if composer reset erased it. Verify account, origin, release and effective settings.
- Before one **Design** click, durably append `click_intent` with `user_id`, the owner-only existing ID list `owner_watermark`, log cursors (UTC/device/inode/offset), `expected_generation` for a fresh project, `auto_default_questions` and `reserved_usd` equal to full P. The full reservation counts even on refusal. Recheck live authority and time immediately before the click. Record compose UI and UTC first feedback; never repeat an intent's click.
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
- For qualified reuse follow the current generated project's `.kicraft/qualified-leaf-requests.json` and exact solver round's `qualified_reuse`: **locally solved → independently published → installed without solve in a different project → preserved in that parent**. Confirm publication with `"$PY" -B -m kicraft.cli.leaf --library "$LIB" show "$ENTRY"` and its `qualification.json` (payload hash, contract, independent local solve and native DRC). Count unique `(entry, content_hash)` and actual installs separately. Require `reused`, `local_solve_performed: false`, matching identity/hash and remapped native snapshot. `published`, `already_published` and in-project replication are not warm installs. Parent preservation requires the final board's hash-bound `qualified_block_preservation` for the matching instances and accepted copper/footprints.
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
- Rejected or held candidate: retain a recoverable **private** receipt (exact base/head or patch, proposal/finding, commands and decisive negative or missing evidence, owner and qualification condition where applicable), and append `candidate_rejected` with the current `proposal_utc`, `reason` and private `evidence`. This invalidates its deployment path without taking a replay; investigate the next open finding before revisiting the rejected lead. For a held finding record `finding_disposition` of `blocked` with causal `reason`, private `evidence` and concrete `resume_when`. Use `exhausted` only for an evidenced lack of viable repair, `out_of_scope` for a justified unsupported/unauthorized change and `open` with fresh evidence to resume. An outage, rejected patch or elapsed clock alone does not close a finding. Publish only sanitized issue/checklist references, never raw evidence, private URLs or paths. Close as `close_no_supported_fix` only when the worklist accounts for the entire pass and all findings are exhausted or out of scope.

### Main PR receipt (required even for a small fix)

- For `open_main_pr`, open the PR targeting the canonical `main` only with approval to publish. Use the qualified tested head from the current verified serving base, with a sanitized description and checks. Verify the **exact** PR head/base and its required green merge-ref checks; missing or skipped required checks do not qualify. A moved base invalidates qualification: rebase, rerun the offline prediction and controls, and qualify the actual head/base before landing. Do not ship unrelated deployable changes or publish private history/artifacts.
- After landing, independently verify the PR's public HTTPS URL, merged head and landing commit, successful required **push** checks on that exact `main` SHA, ancestry from the verified production base, and that the landing tree is identical to the tested candidate tree (and matches the validated merge tree). Verify against fetched canonical `main`, not a branch name, local HEAD, or a copied check badge. Recheck the current main/base before activation; if either moved, reconcile and requalify under the new evidence rather than promoting a stale receipt.
- Append `candidate_landed` to the pass that produced the proposal. Use `proposal_utc` (current proposal), `candidate_sha` (tested head), `parent` (verified production base), `landing_sha` (verified main descendant with the equivalent tree), `pr` (public HTTPS PR URL), and `evidence` (private checked PR/main/tree receipt). Retain the associated private check IDs and SHAs. A rejected, stale or superseded proposal/receipt cannot authorize deployment. Without a matching current receipt there is no `guarded_deploy` or `preflight_replay`. With one, their returned `candidate` is the **landing SHA**, not the tested head. Without live authorization or an unchanged, fully funded whole-cohort replay, keep the verified candidate/receipt and do not deploy.

### Guarded promotion and recovery (live-only)

- With explicit deployment approval, the held lock, matching operator settings, current §1 `next` preflight on the verified serving base and time/headroom for the entire replay, verify current receipt and all-owner visibility. Keep `BASE_SHA` at the verified deployment base and `LANDING_SHA` at the receipt's fetched `main` commit. Preserve `deployment_idle check`'s redacted result and require `observable: true`. A fully visible busy release can drain; unregistered services and unresolved visibility aren't busy. Do not infer idle from missing markers, stale registration, zero jobs alone or an empty process list. Never cancel work, attach a debugger or direct-restart to find out. First rollout to an uninstrumented release is separate infrastructure work, not a campaign bypass.

  ```bash
  "$PY" -B -m kicraft.server.deployment_idle check
  # Only after the guards above pass and the fixed drain timeout fits before the cutoff:
  "$PY" -B -m kicraft.server.deployment_idle drain --timeout-s 900 --base "$BASE_SHA" --candidate "$LANDING_SHA"
  ```

- The admission pause spans the all-owner drain, repeated idle checks, fast-forward and canonical restart. A timeout before promotion leaves the release unchanged; if promotion/restart evidence is incomplete inspect actual HEAD and both registered processes, not the presence/absence of a printed line alone. Require `promoted == LANDING_SHA`, successful restart, new web and worker PID/start identities, current worker-ready marker, heartbeat aged 0–15 s and exact HTTP 200/`ok\n` at both authorized `/healthz` endpoints. Confirm `/login` is reachable and actual loaded release matches on both services. Preserve the private activation receipt. Before replay, verify journal action and run §1 again on the loaded landing with unchanged settings and full funding. Only then reattach or sign in as the same account and start a replay.
- On a proven regression, stop new clicks; observe and safely drain admitted work. Forward-revert only the offending change on current main, preserve unrelated work and production data, and qualify the revert through an exact green main PR, equivalent landed tree and green push receipt. Use that descendant through the same observable deployment guard and post-activation checks. Never reset to an old commit, restore the production DB, bypass the guard or restart directly. An expired/cutoff campaign cannot authorize a new deploy; any necessary restoration outside that window needs separate explicit recovery approval and current target/base/receipt/health guards, with no extension of the frozen campaign and no new paid submissions. Record `regression_handled` only after verified restoration.

## 6. Replay and compare without trading regressions

- For an authorized replay follow §2 for every frozen slot in order, using fresh project IDs, Board IDs and run IDs, new-project generations and unchanged exact bytes, defaults and provider/profile/caps. One verified landing SHA per pass. Include prior successes, failures, reviews and parks as controls. No random draw, **Continue design**, stage retry, rebuild or failed-only replay. Join all outcomes, including the native queue, and repeat §§3–4.
- `settled` carries the admission identities and actual `release`, `settings_match: true` only on verification, `status`, `settled: true`, `checks`, `blocker` and private detailed evidence. Checks use the five canonical stage names, `build_ok`, `package_delivered`, `fulfillment_verified` and stable named brief/UX predicates (e.g. `brief:load_powered`, `ux:reopen_preserves_recovery`). Carry prior predicate names for each slot. Use true/false/null: false is witnessed failure or known non-delivery; null is unknown/unreached. `blocker` is null or `{stage, failure_kind, signature}`, with the first canonical design stage or `build`, `delivery`, `fulfillment` and stable diagnostic attribution rather than volatile wording. Keep private timing, attempts, artifacts and cost receipts.
- Derive the baseline/replay report from the append-only journal after corroborating settlement, using `NUMBER` as the pass index; hold the lock if reviewing an active campaign under live custody. The snippet is also usable on an offline evidence copy without operator settings.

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
                          reason='stopped pass or unreconciled clicks'), indent=2))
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

Pair by slot and frozen hash, not completion order. An unstarted/missing/unsettled slot is incomplete. Mismatched settings, hashes, release or identity invalidate the comparison. Compare baseline and preceding complete pass: a true becoming false vetoes the candidate even if more boards ship. A lost witness or unexplained different blocker is inconclusive. A later blocker is progress, not delivery. An evidenced change from one `build` blocker to another at the same canonical stage can justify investigation, but cannot clear a regression from a prior `delivery` frontier. `compared` means comparable, not fixed: the predicted result must be witnessed without traded regressions or unresolved loss, and the scoped offline checks must pass. Cost and latency deltas alone are not causal proof.

Stop new submissions on a proven regression without interrupting active workers; finish comparable evidence when possible and use §5. A further candidate requires a fresh whole funded pass, never recycled attempts. If the patched view was not exercised, reopen the original failure only in the authorized live mode without paid retry, and mark what remains unwitnessed. Offline native diagnosis on a private copy is not production delivery. Report the paired table with actual full download, verified fulfilment and not-started distinguished, elapsed and billed deltas, scoped offline results, open findings, billed/exposed/reserved amounts and attribution gaps. Give the private directory and exact authorized resume form only to the operator. A cohort comparison is not a population yield estimate.
