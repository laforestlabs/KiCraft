"""Live startup boundaries, using only fixture accounts, ledger and observations."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kicraft.server.accounts import AccountStore
from kicraft.server.config import LEGAL_VERSION, Settings
from kicraft.server.spend_guard import SpendGuard

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / ".agents/skills/kicraft-surprise-improve"
EMAIL = "ui-drive@kicraft-test.dev"
PASSWORD = "fixture-password-must-not-escape"
PROFILE_ENV = "KICRAFT_SURPRISE_OPERATOR_SETTINGS"
CREDENTIAL_ENV = "KICRAFT_SURPRISE_CREDENTIAL_PATH"
RELEASE = "verified-release"


def _cli(script, *args, cwd=REPO):
    return subprocess.run([sys.executable, "-B", str(SKILL / script), *map(str, args)],
                          cwd=cwd, env=os.environ | {"PYTHONPATH": str(REPO)},
                          capture_output=True, text=True, check=False)


def _json(path):
    return json.loads(path.read_text())


def _private_json(path, data):
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    for var in (PROFILE_ENV, CREDENTIAL_ENV, "KICRAFT_WEB_PORT", "KICRAFT_KILL_SWITCH",
                "KICRAFT_WEB_LOG", "KICRAFT_BUILD_WORKER_LOG", "KICRAFT_USERS_DB",
                "KICRAFT_SPEND_LEDGER", "KICRAFT_PROJECTS_DIR"):
        monkeypatch.delenv(var, raising=False)
    return path


@pytest.fixture
def debug(home):
    root = home / ".kicraft/debug"
    root.mkdir(parents=True, mode=0o700)
    _private_json(root / "live-cred.json", {"email": EMAIL, "pw": PASSWORD})
    return root


@pytest.fixture
def live(monkeypatch):
    monkeypatch.syspath_prepend(str(SKILL))
    return importlib.import_module("live_start")


@pytest.fixture
def clock(live, monkeypatch):
    now = SimpleNamespace(utc=datetime(2030, 2, 3, 4, 5, 6, tzinfo=timezone.utc))
    monkeypatch.setattr(live, "_utc_now", lambda: now.utc)
    return now


def _profile(path, debug, start, **changes):
    return _private_json(path, dict(
        account_email=EMAIL, credential_path=str(debug / "live-cred.json"),
        public_origin="https://drive.example.test", loopback_origin="http://127.0.0.1:8100",
        authorization_ref=f"private-policy:{path.name}",
        stop_new_utc=(start + timedelta(hours=1)).isoformat(),
        end_utc=(start + timedelta(hours=1, minutes=5)).isoformat(),
    ) | changes)


def _authorization(launch):
    return {key: launch[key] for key in ("launch_path", "count", "replay_limit", "started_utc",
                                        "operator")} | {"protocol": "cohort-v1"}


def test_paths_only_is_read_only_with_defaults_and_serving_cwd_overrides(home, tmp_path, monkeypatch):
    serving = tmp_path / "serving"
    serving.mkdir()
    (serving / ".env").write_text(f"OPENROUTER_API_KEY={PASSWORD}\nKICRAFT_USERS_DB=dotenv.db\n")
    result = _cli("live_start.py", "paths", cwd=serving)
    assert result.returncode == 0, result.stderr
    data, debug = json.loads(result.stdout), home / ".kicraft/debug"
    assert data == dict(
        checkout=str(serving), python=str(serving / ".venv/bin/python"), debug_dir=str(debug),
        lock=str(debug / "kicraft-surprise-improve.lock"),
        operator_settings_candidate=str(debug / "surprise-improve-operator.json"),
        credential_candidate=str(debug / "live-cred.json"),
        web_log_candidate=str(serving / "logs/kicraft_web.log"),
        worker_log_candidate=str(serving / "logs/kicraft_build_worker.log"),
        users_db_candidate=str(home / ".kicraft/accounts.db"),
        ledger_candidate=str(home / ".kicraft/spend_ledger.db"),
        projects_candidate=str(home / ".kicraft/projects"),
    )
    for env, key, candidate in (
        ("KICRAFT_USERS_DB", "users_db_candidate", "state/accounts.db"),
        ("KICRAFT_SPEND_LEDGER", "ledger_candidate", "state/ledger.db"),
        ("KICRAFT_PROJECTS_DIR", "projects_candidate", "state/projects"),
        ("KICRAFT_WEB_LOG", "web_log_candidate", "state/web.log"),
        ("KICRAFT_BUILD_WORKER_LOG", "worker_log_candidate", "state/worker.log"),
    ):
        monkeypatch.setenv(env, candidate)
        data[key] = str(serving / candidate)
    result = _cli("live_start.py", "paths", cwd=serving)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == data
    assert PASSWORD not in result.stdout + result.stderr
    assert not list(home.iterdir())
    assert set(p.name for p in serving.iterdir()) == {".env"}


def test_bare_prepare_cli_uses_dedicated_drive_account_and_one_private_receipt(debug):
    paths = _cli("live_start.py", "paths")
    assert paths.returncode == 0, paths.stderr
    assert json.loads(paths.stdout)["credential_candidate"] == str(debug / "live-cred.json")
    result = _cli("live_start.py", "prepare")
    assert result.returncode == 0, result.stderr
    root = Path(result.stdout.strip())
    assert root.parent == debug and root.name.startswith("surprise-improve-")
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    path = root / "launch.json"
    assert list(root.iterdir()) == [path]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    launch = _json(path)
    start = datetime.fromisoformat(launch["started_utc"])
    assert start.utcoffset() == timedelta(0)
    assert launch["count"] == 5 and launch["replay_limit"] == 10
    assert launch["launch_path"] == str(path) and launch["operator_settings_path"] is None
    assert launch["operator"] == dict(
        account_email=EMAIL, credential_path=str(debug / "live-cred.json"),
        public_origin="https://kicraft.io", loopback_origin="http://127.0.0.1:8080",
        authorization_ref=f"{path}#invocation", stop_new_utc=(start + timedelta(hours=8)).isoformat(),
        end_utc=(start + timedelta(hours=8, minutes=30)).isoformat(),
    )
    assert not (debug / "surprise-improve-operator.json").exists()
    assert PASSWORD not in paths.stdout + result.stdout + result.stderr + path.read_text()


@pytest.fixture
def serving(live, clock, debug, tmp_path, monkeypatch):
    settings = Settings(api_key=PASSWORD, users_db_path=tmp_path / "accounts.db",
                        ledger_path=tmp_path / "spend.db", projects_dir=tmp_path / "projects",
                        project_llm_budget_usd=1, daily_usd_ceiling=20, total_usd_ceiling=40)
    store = AccountStore(settings.users_db_path, settings.projects_dir)
    owner = store.create_user(EMAIL, PASSWORD, "max", accepted_terms_version=LEGAL_VERSION)
    assert store.consume_verification_token(store.create_verification_token(owner.id)) is not None
    store.set_setting("build_worker_heartbeat", clock.utc.isoformat())
    guard = SpendGuard(settings)
    fixture = SimpleNamespace(settings=settings, owner=owner.id, guard=guard, store=store,
                              on_df=lambda: None, probes=[], login_status=b"200")
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: fixture.settings))

    def http(args, *, capture_output, check):
        assert args[:2] == ["curl", "--disable"] and capture_output and not check and args[-2] == "--"
        origin = args[-1]
        fixture.probes.append(origin)
        if origin.endswith("/login"):
            assert args[-4:-2] == ["--output", "/dev/null"]
            return SimpleNamespace(stdout=fixture.login_status, returncode=0)
        assert origin.endswith("/healthz")
        assert ("--noproxy" in args) == origin.startswith("http://127.0.0.1:")
        return SimpleNamespace(stdout=b"ok\n200", returncode=0)

    def df(args, *, text):
        assert args[:5] == ["df", "-B1", "--output=avail", "--", args[-1]] and text
        fixture.on_df()
        return "Avail\n8589934592\n"

    monkeypatch.setattr(live, "subprocess", SimpleNamespace(
        run=http, check_output=df, SubprocessError=subprocess.SubprocessError))
    return fixture


def _preflight(live, capsys, root, mode, *args, exit_code=0, snapshot=True):
    status = live.main(["preflight", str(root), RELEASE, mode, *args])
    output = capsys.readouterr()
    assert status == exit_code, output.err or output.out
    assert PASSWORD not in output.out + output.err
    if not snapshot:
        return output.err
    assert output.out, output.err
    report = json.loads(output.out)
    path = _private_json(root / f"preflight-{mode}.json", report)
    return path, report


def _freeze(live, root, snapshot, capsys, *, exit_code=0):
    # The CLI sets a private umask; direct main() invocation must not leak it to pytest.
    mask = os.umask(0o077)
    try:
        assert live.main(["freeze", str(root), str(snapshot), RELEASE]) == exit_code
    finally:
        os.umask(mask)
    output = capsys.readouterr()
    assert PASSWORD not in output.err + output.out
    return output.err


def test_no_profile_new_preflight_freeze_next_pass_and_offline_reader(
    live, serving, clock, capsys, tmp_path,
):
    result = _cli("live_start.py", "prepare")
    assert result.returncode == 0, result.stderr
    root = Path(result.stdout.strip())
    clock.utc = datetime.fromisoformat(_json(root / "launch.json")["started_utc"])
    serving.store.set_setting("build_worker_heartbeat", clock.utc.isoformat())
    snapshot, pre = _preflight(live, capsys, root, "new")
    assert serving.probes == ["http://127.0.0.1:8080/healthz", "https://kicraft.io/healthz",
                              "https://kicraft.io/login"]
    assert pre["blockers"] == [] and pre["uid"] == serving.owner and pre["number"] == 5
    assert pre["effective_paths"] == {"users_db": str(serving.settings.users_db_path),
                                      "ledger": str(serving.settings.ledger_path),
                                      "projects": str(serving.settings.projects_dir)}
    _freeze(live, root, snapshot, capsys)
    launch, campaign = _json(root / "launch.json"), _json(root / "campaign.json")
    assert _authorization(launch) == {field: campaign[field] for field in _authorization(launch)}
    assert campaign["user_id"] == serving.owner and campaign["baseline_release"] == RELEASE
    assert campaign["settings"] == pre["settings"]
    assert campaign["reuse_review"] == "paired-v1"
    hashes = [sha256((root / f'brief-{slot["slot"]:02d}' / "brief.txt").read_bytes()).hexdigest()
              for slot in campaign["slots"]]
    assert len(set(hashes)) == 5 and hashes == [s["brief_sha256"] for s in campaign["slots"]]
    assert (root / "timeline.jsonl").read_bytes() == b""
    _, baseline = _preflight(live, capsys, root, "next", "0")
    assert baseline["unsubmitted"] == 5 and baseline["uid"] == serving.owner
    assert baseline["launch_path"] == pre["launch_path"] == launch["launch_path"]
    assert baseline["billed_day"] == baseline["billed_total"] == serving.guard.spent_total() == 0
    assert baseline["exposure"] == {}
    with sqlite3.connect(serving.settings.users_db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0
    assert (root / "timeline.jsonl").read_bytes() == b""
    assert "already frozen" in _freeze(live, root, snapshot, capsys, exit_code=1)
    assert _json(root / "campaign.json") == campaign

    copy = tmp_path / "offline-copy"
    shutil.copytree(root, copy)
    (copy / "launch.json").unlink()

    (root / "timeline.jsonl").write_text(json.dumps(dict(
        kind="pass_started", utc=launch["started_utc"], release=RELEASE,
        slots=[slot["slot"] for slot in campaign["slots"]],
    ) | {"pass": 0}) + "\n")
    _, active = _preflight(live, capsys, root, "pass", "0")
    assert active["unsubmitted"] == 5 and active["pending_intents"] == []
    assert "already started" in _preflight(live, capsys, root, "next", "0", exit_code=1,
                                            snapshot=False)

    Path(launch["operator"]["credential_path"]).unlink()
    result = _cli("cohort.py", copy, RELEASE)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"action": "preflight_baseline", "pass": 0}


@pytest.mark.parametrize("guard", ["kill switch", "UTC-day headroom", "invalid ledger amount"])
def test_new_guards_block_freeze(live, serving, capsys, monkeypatch, guard):
    if guard == "kill switch":
        monkeypatch.setenv("KICRAFT_KILL_SWITCH", "1")
    elif guard == "UTC-day headroom":
        serving.settings = replace(serving.settings, daily_usd_ceiling=4)
    else:
        with sqlite3.connect(serving.settings.ledger_path) as db:
            db.execute("INSERT INTO provider_exposure (id,ts,run_id,ceiling_usd,state) "
                       "VALUES ('fixture','2030-02-03T04:05:06+00:00','run',-1,'reserved')")
    root = live.prepare()
    snapshot, report = _preflight(live, capsys, root, "new", exit_code=1)
    assert any(guard in issue for issue in report["blockers"])
    assert "successful new preflight" in _freeze(live, root, snapshot, capsys, exit_code=1)
    assert not (root / "selection-start.json").exists()


def test_new_preflight_refuses_a_redirected_public_login(live, serving, capsys):
    root = live.prepare()
    serving.login_status = b"302"
    message = _preflight(live, capsys, root, "new", exit_code=1, snapshot=False)
    assert "required service check failed: https://kicraft.io/login" in message
    assert not (root / "selection-start.json").exists()


def test_new_preflight_refuses_credential_removed_after_prepare(live, serving, debug, capsys):
    root = live.prepare()
    (debug / "live-cred.json").unlink()
    message = _preflight(live, capsys, root, "new", exit_code=1, snapshot=False)
    assert "credential at" in message and "regular, non-symlink file" in message
    assert serving.probes == []


def test_snapshot_cannot_be_reused_or_overwrite_partial_freeze(live, serving, capsys, debug, clock):
    # Both launches use exactly the same external policy; only launch identity distinguishes them.
    profile = _profile(debug / "policy.json", debug, clock.utc)
    first = live.prepare(settings_path=profile)
    second = live.prepare(settings_path=profile)
    snapshot, report = _preflight(live, capsys, first, "new")
    assert "this launch" in _freeze(live, second, snapshot, capsys, exit_code=1)
    stale = _private_json(first / "stale.json", report | {
        "utc": (clock.utc - timedelta(microseconds=1)).isoformat()})
    assert "window" in _freeze(live, first, stale, capsys, exit_code=1)
    snapshot.chmod(0o644)
    assert "mode 0600" in _freeze(live, first, snapshot, capsys, exit_code=1)
    snapshot.chmod(0o600)
    seed = _private_json(first / "selection-start.json", {"first_seed": 123})
    assert "already started freezing" in _freeze(live, first, snapshot, capsys, exit_code=1)
    assert _json(seed) == {"first_seed": 123} and not (first / "campaign.json").exists()
    assert not (second / "selection-start.json").exists()


@pytest.mark.parametrize("mode,args,reason", [
    ("new", ["0"], "takes no pass index"), ("next", [], "nonnegative pass index"),
    ("pass", [], "nonnegative pass index"),
])
def test_preflight_mode_cannot_change_scope(live, debug, capsys, mode, args, reason):
    assert reason in _preflight(live, capsys, live.prepare(), mode, *args, exit_code=1, snapshot=False)


def test_preflight_withdrawn_policy_cannot_report_success(live, serving, debug, clock, capsys):
    profile = _profile(debug / "policy.json", debug, clock.utc)
    root = live.prepare(settings_path=profile)
    serving.on_df = lambda: profile.unlink(missing_ok=True)
    _, snapshot = _preflight(live, capsys, root, "new", exit_code=1)
    assert str(profile) in snapshot["blockers"][0]


@pytest.mark.parametrize(("mode", "number"), [("next", "2"), ("pass", "1")])
def test_preflight_pauses_dispatch_while_a_settled_pair_needs_reuse_review(
    live, serving, capsys, monkeypatch, mode, number,
):
    root = live.prepare(count=1)
    snapshot, _ = _preflight(live, capsys, root, "new")
    _freeze(live, root, snapshot, capsys)
    prior = dict(release=RELEASE, stopped=False, pending=set(), settled={}, admitted={}, intents={})
    replay = {**prior, "reuse_review_missing": [1]}
    # The journal reader owns the identity joins. This checks that both
    # production admission modes enforce the same incomplete review result.
    monkeypatch.setattr(live, "replay_journal", lambda *_: [prior, replay])
    _, report = _preflight(live, capsys, root, mode, number, exit_code=1)
    assert "paired circuit reuse review missing for settled slots: 1" in report["blockers"]
    if mode == "pass":
        replay["reuse_review_missing"].clear()
        _, report = _preflight(live, capsys, root, mode, number)
        assert report["unsubmitted"] == 1


def test_frozen_preflight_rechecks_owner_and_effective_policy(live, serving, capsys):
    root = live.prepare()
    snapshot, _ = _preflight(live, capsys, root, "new")
    _freeze(live, root, snapshot, capsys)
    serving.settings = replace(serving.settings, project_llm_budget_usd=2)
    with sqlite3.connect(serving.settings.users_db_path) as db:
        db.execute("UPDATE users SET email=? WHERE id=?", ("different@example.test", serving.owner))
    _, report = _preflight(live, capsys, root, "next", "0", exit_code=1)
    assert "effective settings differ from the frozen campaign" in report["blockers"]
    assert "resolved owner differs from the frozen campaign" in report["blockers"]


def test_optional_profiles_resolve_in_order_and_keep_exact_dates(live, debug, clock, monkeypatch):
    conventional = _profile(debug / "surprise-improve-operator.json", debug, clock.utc)
    from_env = _profile(debug / "env.json", debug, clock.utc)
    explicit = _profile(debug / "explicit.json", debug, clock.utc)
    monkeypatch.setenv(PROFILE_ENV, "~/.kicraft/debug/env.json")
    for flags, source in (({"settings_path": "~/.kicraft/debug/explicit.json"}, explicit),
                          ({}, from_env), ({}, conventional)):
        if source == conventional:
            monkeypatch.delenv(PROFILE_ENV)
        root = live.prepare(count=2, replay_limit=0, **flags)
        launch = live.load_live_start(root)
        assert launch["operator_settings_path"] == str(source)
        assert launch["operator"] == _json(source)
        assert launch["count"] == 2 and launch["replay_limit"] == 0
    conventional.unlink()
    assert live.load_live_start(live.prepare())["operator_settings_path"] is None


@pytest.mark.parametrize("flag,value", [
    ("--count", "0"), ("--count", "-1"), ("--count", "1.5"),
    ("--replay-limit", "-1"), ("--replay-limit", "11"), ("--replay-limit", "1.5"),
])
def test_invalid_cli_limits_create_no_evidence(debug, flag, value):
    result = _cli("live_start.py", "prepare", flag, value)
    assert result.returncode and not result.stdout and result.stderr
    assert list(debug.glob("surprise-improve-*")) == []


@pytest.mark.parametrize("source,problem", [
    ("explicit", "missing"), ("env", "missing"), ("explicit", "expired"),
    ("env", "malformed"), ("explicit", "schema"), ("env", "mode"),
    ("conventional", "dangling"), ("conventional", "symlink"),
])
def test_invalid_selected_profile_never_falls_through(live, debug, clock, monkeypatch, source, problem):
    conventional = debug / "surprise-improve-operator.json"
    if source != "conventional":
        _profile(conventional, debug, clock.utc)
    selected = conventional if source == "conventional" else debug / "selected.json"
    if source == "explicit":
        monkeypatch.setenv(PROFILE_ENV, str(_profile(debug / "env.json", debug, clock.utc)))
    elif source == "env":
        monkeypatch.setenv(PROFILE_ENV, str(selected))
    if problem == "expired":
        _profile(selected, debug, clock.utc, stop_new_utc=clock.utc.isoformat(),
                 end_utc=clock.utc.isoformat())
    elif problem == "malformed":
        selected.write_text(f'{{"field":"{PASSWORD}"')
        selected.chmod(0o600)
    elif problem == "schema":
        _private_json(selected, {"pw": PASSWORD})
    elif problem == "mode":
        _profile(selected, debug, clock.utc).chmod(0o644)
    elif problem == "dangling":
        selected.symlink_to(debug / "absent.json")
    elif problem == "symlink":
        selected.symlink_to(_profile(debug / "valid.json", debug, clock.utc))
    with pytest.raises(ValueError) as caught:
        live.prepare(settings_path=selected if source == "explicit" else None)
    assert str(selected) in str(caught.value) and PASSWORD not in str(caught.value)
    assert ("expired" if problem == "expired" else "mode 0600") in str(caught.value)
    assert not any(path.is_dir() for path in debug.iterdir())


def test_valid_port_and_alternate_drive_credential_path_are_frozen(debug, monkeypatch):
    alternate = debug / "alternative.json"
    # Deliberately not JSON: prepare must check the descriptor, not read a password.
    alternate.write_text(PASSWORD)
    alternate.chmod(0o600)
    monkeypatch.setenv(CREDENTIAL_ENV, "~/.kicraft/debug/alternative.json")
    monkeypatch.setenv("KICRAFT_WEB_PORT", "65535")
    result = _cli("live_start.py", "prepare", "--count", "3", "--replay-limit", "1")
    assert result.returncode == 0, result.stderr
    path = Path(result.stdout.strip()) / "launch.json"
    launch = _json(path)
    assert launch["operator"]["loopback_origin"] == "http://127.0.0.1:65535"
    assert launch["operator"]["account_email"] == EMAIL
    assert launch["operator"]["credential_path"] == str(alternate)
    assert (launch["count"], launch["replay_limit"]) == (3, 1)
    assert PASSWORD not in path.read_text() + result.stdout + result.stderr


@pytest.mark.parametrize("port", ["0", "65536", "not-a-port", ""])
def test_invalid_port_does_not_launch(live, debug, monkeypatch, port):
    monkeypatch.setenv("KICRAFT_WEB_PORT", port)
    with pytest.raises(ValueError, match="KICRAFT_WEB_PORT.*1..65535"):
        live.prepare()
    assert not any(path.is_dir() for path in debug.iterdir())


@pytest.mark.parametrize("problem", ["missing", "mode", "symlink"])
def test_unsafe_credential_names_path_and_safe_remedy(debug, problem):
    path = debug / "live-cred.json"
    if problem == "mode":
        path.chmod(0o644)
    elif problem == "missing":
        path.unlink()
    else:
        target = path.rename(debug / "actual.json")
        path.symlink_to(target)
    result = _cli("live_start.py", "prepare")
    assert result.returncode and not result.stdout
    assert str(path) in result.stderr and "mode 0600" in result.stderr
    assert "provision" in result.stderr and PASSWORD not in result.stderr
    assert not any(child.is_dir() for child in debug.iterdir())


@pytest.mark.parametrize("source", ["profile", "credential"])
def test_relative_private_overrides_refused(live, debug, monkeypatch, source):
    flags = {"settings_path": "relative.json"} if source == "profile" else {}
    if source == "credential":
        monkeypatch.setenv(CREDENTIAL_ENV, "relative.json")
    with pytest.raises(ValueError, match="relative.json.*absolute"):
        live.prepare(**flags)
    assert not any(child.is_dir() for child in debug.iterdir())


def test_builtin_resume_ignores_new_profiles_and_stops_at_exact_cutoff(live, debug, clock):
    root = live.prepare()
    launch = live.load_live_start(root)
    frozen = _authorization(launch)
    profile = _profile(debug / "surprise-improve-operator.json", debug, clock.utc)
    clock.utc += timedelta(hours=3)
    assert live.load_live_start(root, manifest=frozen) == launch
    with pytest.raises(ValueError, match="recorded external source"):
        live.load_live_start(root, manifest=frozen, settings_path=profile)
    clock.utc = datetime.fromisoformat(launch["operator"]["stop_new_utc"])
    with pytest.raises(ValueError, match="cutoff"):
        live.load_live_start(root, manifest=frozen)


def test_external_resume_revalidates_only_the_selected_source(live, debug, clock, monkeypatch):
    profile = _profile(debug / "original.json", debug, clock.utc)
    root = live.prepare(settings_path=profile)
    launch = live.load_live_start(root)
    frozen = _authorization(launch)
    other = _private_json(debug / "alternative.json", launch["operator"])
    monkeypatch.setenv(PROFILE_ENV, str(other))
    assert live.load_live_start(root, manifest=frozen) == launch
    assert live.load_live_start(root, manifest=frozen, settings_path=profile) == launch
    with pytest.raises(ValueError, match="recorded external source"):
        live.load_live_start(root, manifest=frozen, settings_path=other)
    _private_json(profile, launch["operator"] | {"authorization_ref": "changed"})
    with pytest.raises(ValueError, match="do not match") as changed:
        live.load_live_start(root, manifest=frozen)
    assert str(profile) in str(changed.value)
    profile.unlink()
    with pytest.raises(ValueError, match="cannot open private operator settings") as missing:
        live.load_live_start(root, manifest=frozen)
    assert str(profile) in str(missing.value)


@pytest.mark.parametrize("field,update", [
    ("count", 6), ("replay_limit", 9), ("started_utc", "2030-01-01T00:00:00+00:00"),
    ("operator", None),
])
def test_frozen_launch_policy_cannot_be_rewritten(live, debug, field, update):
    root = live.prepare()
    launch = live.load_live_start(root)
    with pytest.raises(ValueError, match="frozen campaign authorization"):
        live.load_live_start(root, manifest=_authorization(launch) | {field: update})


def test_copies_and_incomplete_new_evidence_never_dispatch(live, debug, clock):
    profile = _profile(debug / "original.json", debug, clock.utc)
    root = live.prepare(settings_path=profile)
    launch = live.load_live_start(root)
    frozen = _authorization(launch)
    copy = shutil.copytree(root, debug / "copy")
    with pytest.raises(ValueError, match="wrong campaign directory"):
        live.load_live_start(copy)
    with pytest.raises(ValueError, match="frozen launch path"):
        live.load_live_start(copy, manifest=frozen)
    legacy_shape = {key: value for key, value in frozen.items() if key != "launch_path"}
    with pytest.raises(ValueError, match="frozen launch path"):
        live.load_live_start(root, manifest=legacy_shape, settings_path=profile)
    (root / "launch.json").unlink()
    with pytest.raises(ValueError, match="cannot open private launch receipt"):
        live.load_live_start(root, manifest=frozen, settings_path=profile)


def test_legacy_resume_requires_exact_external_policy_and_current_window(live, debug, clock, monkeypatch):
    root = debug / "legacy"
    root.mkdir()
    profile = _profile(debug / "original.json", debug, clock.utc)
    operator = _json(profile)
    frozen = dict(protocol="cohort-v1", count=2, replay_limit=3,
                  started_utc=clock.utc.isoformat(), operator=operator)
    expected = {field: frozen[field] for field in ("count", "replay_limit", "started_utc", "operator")}
    assert live.load_live_start(root, manifest=frozen, settings_path=profile) == expected | {
        "launch_path": None, "operator_settings_path": str(profile)}
    monkeypatch.setenv(PROFILE_ENV, str(profile))
    assert live.load_live_start(root, manifest=frozen)["operator_settings_path"] == str(profile)
    monkeypatch.delenv(PROFILE_ENV)
    with pytest.raises(ValueError, match="original external operator profile"):
        live.load_live_start(root, manifest=frozen)
    conventional = profile.rename(debug / "surprise-improve-operator.json")
    assert live.load_live_start(root, manifest=frozen)["operator_settings_path"] == str(conventional)
    with pytest.raises(ValueError, match="do not match"):
        live.load_live_start(root, manifest=frozen | {"operator": {}})
    clock.utc = datetime.fromisoformat(operator["stop_new_utc"])
    with pytest.raises(ValueError, match="cutoff"):
        live.load_live_start(root, manifest=frozen)
    assert not list(root.iterdir())
