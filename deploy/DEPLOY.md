# Deploying KiCraft to kicraft.io (Hetzner + Porkbun)

A gated, spend-capped deployment on a single fixed-price box. The worst-case
monthly cost is the flat box rent + your prepaid OpenRouter balance, a demand
spike becomes a queue, never an invoice.

Topology: `Porkbun DNS -> Hetzner box -> Caddy (TLS) -> kicraft-web (127.0.0.1:8080) -> capped gateway`.

## 0. Prerequisites
- A Hetzner Cloud box, provisioned + hardened per the project's earlier runbook
  (non-root `kicraft` user, SSH-key-only, `ufw` allowing OpenSSH/80/443).
- The domain `kicraft.io` in your Porkbun account.
- Your OpenRouter API key (prepaid, auto top-up OFF).

## 1. Point Porkbun DNS at the box (do this first, TLS needs it)
In Porkbun -> Domain Management -> kicraft.io -> DNS:
- Delete Porkbun's default parking A/ALIAS records.
- Add `A` record: Host blank (`@`), Answer = your Hetzner IPv4, TTL 600.
- Add `AAAA` record: Host blank, Answer = your Hetzner IPv6 (optional but nice), TTL 600.
- Add `A` (or `CNAME`) record: Host `www`, Answer = the IPv4 (or `kicraft.io`).
Wait until `dig +short kicraft.io` returns your box IP before step 5 (DNS propagation, usually minutes).

## 2. System dependencies (on the box, as a sudo user)
```bash
sudo apt-get update
sudo apt-get install -y software-properties-common git python3-venv python3-pip
# KiCad 9 provides pcbnew (the Python module synthesis needs) + the stock symbol/footprint
# libraries. KiCraft emits and processes KiCad 9 files, and the Ubuntu 24.04 universe package
# is KiCad 8 (too old), so install KiCad 9 from the official KiCad PPA.
sudo add-apt-repository --yes ppa:kicad/kicad-9.0-releases
sudo apt-get update
sudo apt-get install -y kicad
# Caddy (automatic HTTPS reverse proxy)
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update && sudo apt-get install -y caddy
# Place/route also requires KiCad 9 plus the pinned KiCadRoutingTools checkout:
# source 0.20.2, commit f6fa93122db463ff3f3a1617605c69f7959d2cd9, native 0.20.1.
# Provision the bundled repair as described in docs/kicad-routing-tools-experiment.md.
```

## 3. Deploy the app (as the `kicraft` user)
```bash
cd ~
git clone <your KiCraft repo URL> KiCraft
cd KiCraft
# IMPORTANT: --system-site-packages so the venv can import the system KiCad's pcbnew
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[server,design]"
# sanity: pcbnew must import inside the venv AND be KiCad 9
.venv/bin/python -c "import pcbnew; v=pcbnew.GetBuildVersion(); print('KiCad', v); assert v.startswith('9.'), 'KiCraft needs KiCad 9'; import nicegui, kicraft.server.web, kicraft.server.accounts; print('deps OK')"
```

Create `~/KiCraft/.env` (mode 600). Use `.env.example` as the template and fill in:
```bash
umask 077
cat > .env <<'ENV'
OPENROUTER_API_KEY=sk-or-...your key...
KICRAFT_DESIGN_PROFILE=luna
KICRAFT_MODEL=openai/gpt-6-luna
KICRAFT_REVIEW_MODEL=openai/gpt-6-luna
KICRAFT_EVAL_JUDGE_MODEL=minimax/minimax-m3
KICRAFT_DAILY_USD_CEILING=5
KICRAFT_TOTAL_USD_CEILING=50
KICRAFT_MAX_TOKENS_PER_CALL=4096
KICRAFT_SIGNUP_CODE=pick-a-strong-invite-code   # bootstrap only; mint real codes at /admin/invites
KICRAFT_STORAGE_SECRET=long-random-string-for-session-cookies
ENV
chmod 600 .env
```

## 4. Run web and worker as persistent user services

Use the `kicraft` account's systemd user manager. Both services run from
`~/KiCraft`, read the existing `.env`, and share the same build-slot gate.
The web unit binds only `127.0.0.1:8080`. Systemd supervises crashes (at most
three starts in five minutes); **lingering and enabled units** are what also
bring the apps back after logout or reboot. Check `Linger=yes` with
`loginctl show-user "$(id -u)" --property=Linger`. If needed, have an
administrator run `sudo loginctl enable-linger kicraft`.
An explicit stop does not trigger crash restart. Systemd gives each app up to
30 seconds to shut down gracefully before killing any remaining processes.

On an **existing** installation, do not enable the user units over running
processes. The one-time cutover must hold the deployment admission and
restart locks, prove all owners' admitted work, leases and build slots are
drained, and identify the existing app processes and their supervisors
before transferring ownership. A read-only idle snapshot is not a lock.
If anything is busy or unobservable, do not replace the existing processes.

`deploy/install-user-availability.sh --stage` is the staging step of that
cutover. It copies the units into the persistent user systemd config
(`~/.config/systemd/user` by default), creates the default app log directory
if needed, and refuses to replace differing installed units. It does not
reload, enable or start any units, or write the ownership marker.

Only for a **cold install with no prior daemons or work**, run as `kicraft`:

```bash
(
    set -e
    cd "$HOME/KiCraft"
    ./deploy/install-user-availability.sh --stage
    umask 077
    mkdir -p "$HOME/.config/kicraft"
    set -o noclobber
    printf '%s\n' "$(pwd -P)" > "$HOME/.config/kicraft/user-service-checkout"
    systemctl --user daemon-reload
    systemctl --user enable --now kicraft-build-worker.service kicraft-web.service kicraft-watchdog.timer
)
# Once startup completes, verify local web health and observable worker registration.
curl -fsS http://127.0.0.1:8080/healthz
(cd "$HOME/KiCraft" && .venv/bin/python -B -m kicraft.server.deployment_idle check)
```

The marker contains one line: the canonical checkout path. Legacy system
app units that start from that same checkout defer when they see the marker;
the marker neither stops an already running instance nor affects another
checkout. Do not install the legacy system app units on a fresh managed host.

App output still appends to `~/KiCraft/logs/kicraft_web.log` and
`~/KiCraft/logs/kicraft_build_worker.log`. Inspect the recovery timer with
`systemctl --user list-timers kicraft-watchdog.timer` and its decisions with
`journalctl --user -u kicraft-watchdog.service`.

The timer checks about 45 seconds after boot and then about 20 seconds after
each check finishes. The watchdog uses local web health and the current worker's
heartbeat. The public probe can expose DNS, TLS or proxy problems, but a
public-only failure does not trigger an app restart. Recovery requires
repeated failure and proof under the locks that the affected processes are
still the same and all owners' work is idle. It won't interrupt admitted
work, override a stopped unit, repair Caddy, or call a model provider.
Stop the watchdog timer during planned maintenance that deliberately degrades
a running service; start it again afterward.

## 5. TLS + reverse proxy with Caddy
```bash
sudo cp deploy/Caddyfile /etc/caddy/Caddyfile
sudo systemctl enable --now caddy
sudo systemctl reload caddy
journalctl -u caddy -f                 # watch it obtain the kicraft.io certificate
```
On subsequent boots Caddy runs as a system service, independently of the
KiCraft user services. After TLS is ready, verify the public proxy path with
`curl -fsS https://kicraft.io/healthz`.
Caddy fetches a Let's Encrypt cert automatically once DNS resolves to the box and 80/443 are open.

## 6. Create your account and verify
- Browse to `https://kicraft.io` -> Sign in -> "Create an account".
- Register with your email, a password, and the `KICRAFT_SIGNUP_CODE` invite code.
- On the design page, try a brief, watch the stages stream, download the zip. It
  also appears under "Your projects" and is saved under `~/.kicraft/projects/`.
- Grant yourself a higher tier (Stripe is not wired yet, so tiers are manual):
  `~/KiCraft/.venv/bin/kicraft-accounts set-tier you@example.com max`
  (`kicraft-accounts list` shows everyone and their tier.)

## Cost-safety on the live box (recap)
- Spend is capped in code (`KICRAFT_DAILY_USD_CEILING` / `KICRAFT_TOTAL_USD_CEILING`) on top of your prepaid OpenRouter balance with auto top-up OFF. The worst case is bounded by the smaller of those.
- Kill switch: set `KICRAFT_KILL_SWITCH=1` in `.env` and use the guarded restart below to load it. Editing `.env` alone does not change a running process.
- Registration is invite-only by default: signups need either a code minted at `/admin/invites` (codes can grant a tier for N days or forever, carry a max-use cap, and can be disabled) or the legacy `KICRAFT_SIGNUP_CODE` env code (plain Free tier). The same page has the public-launch switch that lets the Free tier register with no code. Per-user tier quotas (free 1/week, pro 5/month, max 25/month) bound each account on top of the global ceilings.
- The box is fixed-price; load turns into a queue, not a bigger bill.

## Updating

On a managed host, do not `git pull` or reinstall packages in the serving
checkout while work is running. Fetch or otherwise make the tested commit
available first, without changing the serving worktree.

Run the drain and bounded cutover as one command from `~/KiCraft`:

```bash
.venv/bin/python -B -m kicraft.server.deployment_idle drain \
    --timeout-s 900 --base "$VERIFIED_SERVING_SHA" --candidate "$TESTED_SHA"
```

The drain pauses new Designs, retries, standalone builds, Support
investigations, Evaluate, and registered off-host load tests. Already admitted
work can still enqueue and complete its builds. Once the worker, all-owner work
counts, leases, and build slots are clear, the command rechecks the serving
base, fast-forwards, and runs the canonical health-checked restart under the
same pause. Omit both SHA flags to restart without promoting a release.
`deployment_idle check` is read-only; its output is not an admission pause.

The canonical `deploy/deploy-production.sh` restarts the managed web and
worker units and verifies their health. The real-provider design canary is
separate. Unit files are installed copies, not checkout links: if a release
changes them, arrange a separately guarded unit-file update rather than
overwriting them with the staging installer.

An expired drain or loss of visibility exits nonzero and reopens admissions
without interrupting work. If the command already printed `promoted`, verify
the checked-out and actually serving versions before retrying or reverting.
The drain refuses to act on a legacy process with no matching registration:
staging the units does not make that process observable.

Run production off-host load tests as foreground processes through
`bash scripts/run-remote-loadtest.sh SSH_HOST COMMAND [ARG ...]` from the
load generator. It registers on the serving host before sending traffic and
clears the lease after exit. If it is interrupted or loses access to the host,
the lease remains a blocker. After verifying that the load generator and its
traffic have stopped, clear that lease on the serving host with
`.venv/bin/python -B -m kicraft.server.deployment_idle finish-loadtest ID`.
Unregistered external load drivers are not covered by the idle check.
