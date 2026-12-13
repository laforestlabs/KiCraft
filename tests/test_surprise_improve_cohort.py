"""Exercise the skill's decisions without a site, database, or provider."""
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from random import Random

import pytest

from kicraft.design.stage_state import DESIGN_STAGES
from kicraft.server.examples import BRIEF_TEMPLATES, generate_brief

_spec = importlib.util.spec_from_file_location(
    "surprise_improve_cohort",
    Path(__file__).resolve().parents[1] / ".agents/skills/kicraft-surprise-improve/cohort.py",
)
cohort = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cohort)

START_SEED = 250


@pytest.mark.parametrize("args, count", [((), 5), ((2,), 2), ((7,), 7)])
def test_selection_is_reproducible_and_diverse(args, count):
    selected = cohort.select_briefs(START_SEED, *args)
    assert selected == cohort.select_briefs(START_SEED, *args)
    assert len(selected) == len({member["brief_sha256"] for member in selected}) == count
    assert [member["slot"] for member in selected] == list(range(1, count + 1))

    used_text, used_families = set(), set()
    seed = START_SEED
    for i, member in enumerate(selected):
        if i % 5 == 0:
            used_families.clear()
        while True:
            family = Random(seed).choice(BRIEF_TEMPLATES)[0]
            brief = generate_brief(seed)
            if brief not in used_text and family not in used_families:
                break
            seed += 1
        assert (member["seed"], member["family"], member["brief"]) == (seed, family, brief)
        assert member["brief_sha256"] == sha256(brief.encode("utf-8")).hexdigest()
        used_text.add(brief)
        used_families.add(family)
        seed += 1


@pytest.mark.parametrize("count", [0, -2, True, "5", 2.5, None])
def test_invalid_explicit_count_never_draws(count, monkeypatch):
    def unexpected_draw(_):
        pytest.fail("invalid count reached the generator")

    monkeypatch.setattr(cohort, "generate_brief", unexpected_draw)
    with pytest.raises(ValueError, match="positive integer"):
        cohort.select_briefs(START_SEED, count)


def test_cannot_fill_a_group_with_duplicate_generator_text(monkeypatch):
    monkeypatch.setattr(cohort, "generate_brief", lambda _: "same text")
    with pytest.raises(ValueError, match="unique briefs"):
        cohort.select_briefs(START_SEED, 2)


def test_pass_headroom_covers_unsubmitted_and_unspent_sibling_caps():
    siblings = {(7, 10, 0), (7, 12, 0)}
    snapshot = dict(running=siblings, admitted=siblings, pending_intents=set(), remaining=3,
                    unsubmitted=3, cap=1, active_usage=[(.25, .25), (.5, 0)],
                    billed_day=.75, billed_total=.75, exposure=.25, daily=5, total=5)
    assert cohort.admission_issues(**snapshot) == []
    for changes, reason in [
        (dict(daily=4.99), "UTC-day headroom"),
        (dict(total=4.99), "all-time headroom"),
        (dict(remaining=2), "rolling-window quota"),
        (dict(pending_intents={3}), "click intents"),
        (dict(running=siblings | {(7, 13, 0)}), "active owner projects"),
        (dict(running={(7, 10, 1), (7, 12, 0)}), "active owner projects"),
        (dict(active_usage=[None]), "run-bound spend"),
        (dict(active_usage=[(.25, float("nan"))]), "run-bound spend"),
        (dict(daily=0), "caps must be finite and positive"),
        (dict(total=0), "caps must be finite and positive"),
    ]:
        assert any(reason in issue for issue in cohort.admission_issues(**(snapshot | changes)))


def _private_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture
def operator_file(tmp_path):
    return _private_json(tmp_path / "operator.json", {
        "account_email": "operator@example.test",
        "credential_path": str(tmp_path / "credential.json"),
        "public_origin": "https://design.example.test:8443",
        "loopback_origin": "http://[::1]:8080",
        "authorization_ref": "approved-fixture-42",
        "stop_new_utc": "2026-01-01T10:00:00Z",
        "end_utc": "2026-01-01T11:00:00+00:00",
    })


def test_authority_requires_an_exact_frozen_match_and_no_credential_read(operator_file):
    operator = cohort.load_operator_settings(operator_file)
    frozen = json.loads(operator_file.read_text())
    now = datetime.fromisoformat("2026-01-01T09:59:59+00:00")
    assert cohort.live_dispatch_issues(None, frozen=frozen, now=now)
    assert cohort.live_dispatch_issues(operator, now=now)
    assert cohort.live_dispatch_issues(operator, frozen=frozen, now=now) == []
    for field, value in [
        ("account_email", "another@example.test"),
        ("credential_path", str(operator_file.parent / "another.json")),
        ("public_origin", "https://another.example.test"),
        ("loopback_origin", "https://127.0.0.1:8080"),
        ("authorization_ref", "different-approval"),
        ("stop_new_utc", "2026-01-01T09:59:59+00:00"),
        ("end_utc", "2026-01-01T12:00:00+00:00"),
    ]:
        assert "frozen" in cohort.live_dispatch_issues(
            operator | {field: value}, frozen=frozen, now=now,
        )[0]


@pytest.mark.parametrize("timestamp, reason", [
    ("2026-01-01T10:00:00+00:00", "cutoff"),
    ("2026-01-01T10:20:00+00:00", "cutoff"),
    ("2026-01-01T11:00:00+00:00", "expired"),
    ("2026-01-01T09:59:59", "timezone-aware"),
])
def test_live_dispatch_stops_at_authorized_boundaries(operator_file, timestamp, reason):
    operator = cohort.load_operator_settings(operator_file)
    issues = cohort.live_dispatch_issues(operator, frozen=operator, now=datetime.fromisoformat(timestamp))
    assert reason in issues[0]


@pytest.mark.parametrize("change, message", [
    ({"unexpected": "field"}, "exactly"),
    ({"account_email": "not-an-email"}, "email"),
    ({"authorization_ref": " "}, "non-empty"),
    ({"credential_path": "relative.json"}, "absolute"),
    ({"public_origin": "http://example.test"}, "HTTPS"),
    ({"public_origin": "https://user:pass@example.test"}, "HTTPS"),
    ({"public_origin": "https://example.test/login"}, "HTTPS"),
    ({"public_origin": "https://example.test#"}, "HTTPS"),
    ({"loopback_origin": "http://localhost"}, "literal loopback"),
    ({"loopback_origin": "http://192.0.2.1"}, "literal loopback"),
    ({"loopback_origin": "http://[::1]example.test"}, "literal loopback"),
    ({"stop_new_utc": "2026-01-01T10:00:00"}, "UTC-aware"),
    ({"stop_new_utc": "2026-01-01T10:00:00+01:00"}, "UTC-aware"),
    ({"stop_new_utc": "2026-01-01T11:00:01Z"}, "after the authorized end"),
])
def test_operator_settings_reject_unusable_authority(operator_file, change, message):
    _private_json(operator_file, json.loads(operator_file.read_text()) | change)
    with pytest.raises(ValueError, match=message):
        cohort.load_operator_settings(operator_file)


def test_operator_settings_reject_a_world_readable_file(operator_file):
    operator_file.chmod(0o644)
    with pytest.raises(ValueError, match="mode 0600"):
        cohort.load_operator_settings(operator_file)


def test_credentials_use_only_the_selected_private_file(operator_file, tmp_path):
    operator = cohort.load_operator_settings(operator_file)
    data = {"email": operator["account_email"], "pw": "fixture-password"}
    _private_json(tmp_path / "unselected.json", data)
    with pytest.raises(ValueError, match="cannot open private credential"):
        cohort.load_operator_credentials(operator)
    _private_json(Path(operator["credential_path"]), data)
    assert cohort.load_operator_credentials(operator) == data


@pytest.mark.parametrize("kind", ["mode", "owner", "symlink", "directory", "fifo"])
def test_credentials_refuse_unsafe_files(operator_file, tmp_path, monkeypatch, kind):
    operator = cohort.load_operator_settings(operator_file)
    path = Path(operator["credential_path"])
    data = {"email": operator["account_email"], "pw": "fixture-password"}
    if kind == "symlink":
        path.symlink_to(_private_json(tmp_path / "actual.json", data))
    elif kind == "fifo":
        os.mkfifo(path, mode=0o600)
    elif kind == "directory":
        path.mkdir(mode=0o700)
    else:
        _private_json(path, data)
        if kind == "mode":
            path.chmod(0o640)
        else:
            monkeypatch.setattr(cohort.os, "geteuid", lambda: path.stat().st_uid + 1)
    with pytest.raises(ValueError, match="private credential|regular file"):
        cohort.load_operator_credentials(operator)


@pytest.mark.parametrize("contents", [
    '{"email":"Operator@example.test","pw":"fixture-password"}',
    '{"email":"operator@example.test","pw":"fixture-password","extra":true}',
    '{"email":"operator@example.test","pw":"fixture-password","pw":"duplicate"}',
    '{"email":"operator@example.test","pw":" "}',
    '{"email":"operator@example.test","pw":"fixture-password"',
])
def test_invalid_credentials_do_not_expose_the_password(operator_file, contents):
    operator = cohort.load_operator_settings(operator_file)
    path = Path(operator["credential_path"])
    path.write_text(contents, encoding="utf-8")
    path.chmod(0o600)
    with pytest.raises(ValueError) as caught:
        cohort.load_operator_credentials(operator)
    assert "fixture-password" not in str(caught.value)


@pytest.fixture
def manifest():
    return cohort.select_briefs(START_SEED)


def _blocker(stage, kind="contract", signature="gate-a"):
    return dict(stage=stage, failure_kind=kind, signature=signature)


def _rows(manifest, release="base", *, offset=0):
    return [dict(slot=m["slot"], brief_sha256=m["brief_sha256"], release=release,
                 settings_match=True, project_id=offset + m["slot"],
                 board_code=f'board-{offset + m["slot"]}', run_id=f'p{offset + m["slot"]}-run',
                 status="ok", settled=True, blocker=None,
                 checks=dict.fromkeys((*DESIGN_STAGES, "build_ok", "package_delivered",
                                       "fulfillment_verified", "brief:load_powered",
                                       "ux:recovery"), True)) for m in manifest]


def _fail(row, stage, *, status="failed", kind="contract", signature="gate-a"):
    for check in DESIGN_STAGES[DESIGN_STAGES.index(stage):]:
        row["checks"][check] = False if check == stage else None
    row["checks"].update(build_ok=None, package_delivered=False, fulfillment_verified=None,
                         **{"brief:load_powered": None})
    row.update(status=status, blocker=_blocker(stage, kind, signature))


@pytest.mark.parametrize("waiting", ["queued", "running", "recovering", "refused"])
def test_whole_pass_waits_for_the_fifth_even_with_other_failures(manifest, waiting):
    rows = _rows(manifest)
    _fail(rows[1], "architecture", status="awaiting_input", kind="question")
    rows[2]["status"] = "review_required"
    _fail(rows[3], "intent", status="interrupted", kind="driver_restart")
    rows[4].update(status=waiting, settled=False)
    report = cohort.assess_pass(manifest, rows, release="base")
    assert report["state"] == "incomplete"
    assert report["rows"][4]["reasons"] == ["missing or unsettled member"]
    assert cohort.assess_pass(manifest, rows[:4], release="base")["state"] == "incomplete"

    rows[4]["settled"] = True
    assert cohort.assess_pass(manifest, rows, release="base")["state"] == "inconclusive"
    _fail(rows[4], "intent", kind="unexpected_error", signature="typed_async_error")
    report = cohort.assess_pass(manifest, rows, release="base")
    assert report["state"] == "ready"
    assert [item["slot"] for item in report["rows"]] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("field,value", [
    ("brief_sha256", "bad-hash"), ("slot", 2), ("slot", 8), ("release", "other"),
    ("settings_match", False), ("settings_match", None), ("project_id", None),
    ("board_code", ""), ("run_id", None),
])
def test_invalid_membership_or_identity_is_not_comparable(manifest, field, value):
    rows = _rows(manifest)
    rows[0][field] = value
    assert cohort.assess_pass(manifest, rows, release="base")["state"] == "inconclusive"


@pytest.mark.parametrize("field", ["project_id", "board_code", "run_id"])
def test_identity_must_be_unique_and_fresh_across_slots(manifest, field):
    before = _rows(manifest)
    after = _rows(manifest, "fix", offset=10)
    fresh = after[0][field]
    after[0][field] = after[1][field]
    assert cohort.assess_pass(manifest, after, release="fix")["state"] == "inconclusive"
    after[0][field] = before[1][field]  # Not just reuse on the corresponding slot.
    report = cohort.assess_pass(manifest, after, release="fix", previous=before)
    assert report["state"] == "inconclusive"
    assert f"reused {field} from previous pass" in report["rows"][0]["reasons"]
    after[0][field] = fresh
    before[0]["release"] = "mixed"
    assert cohort.assess_pass(manifest, after, release="fix", previous=before)["state"] == "inconclusive"


def test_net_delivery_gain_cannot_hide_a_control_regression(manifest):
    before = _rows(manifest)
    _fail(before[0], "architecture")
    _fail(before[1], "wiring")
    before[2]["checks"]["ux:recovery"] = False
    after = _rows(manifest, "fix", offset=10)
    good_control = deepcopy(after[2])
    _fail(after[2], "bom")  # Also gains the UX check above, but losing BOM takes precedence.
    assert sum(r["checks"]["package_delivered"] for r in after) == (
        sum(r["checks"]["package_delivered"] for r in before) + 1)
    report = cohort.assess_pass(manifest, after[::-1], release="fix", previous=before)
    assert report["state"] == "regressed"
    assert [r["verdict"] for r in report["rows"]] == [
        "improved", "improved", "regressed", "unchanged", "unchanged"]
    assert report["rows"][2]["changed_checks"]["bom"] == [True, False]
    assert report["rows"][2]["changed_checks"]["ux:recovery"] == [False, True]

    after[2] = good_control
    report = cohort.assess_pass(manifest, after[::-1], release="fix", previous=before)
    assert report["state"] == "compared"
    after[2]["checks"]["package_delivered"] = None
    report = cohort.assess_pass(manifest, after[::-1], release="fix", previous=before)
    assert report["state"] == "inconclusive"
    assert report["rows"][2]["verdict"] == "inconclusive"


def test_moving_the_blocker_is_progress_but_changing_it_at_the_same_stage_is_not(manifest):
    before = _rows(manifest)
    after = _rows(manifest, "fix", offset=10)
    _fail(before[0], "architecture")
    _fail(after[0], "bom")
    _fail(before[1], "architecture")
    _fail(after[1], "architecture", signature="gate-b")
    report = cohort.assess_pass(manifest, after, release="fix", previous=before)
    assert report["state"] == "inconclusive"
    assert report["rows"][0]["verdict"] == "improved"
    assert after[0]["checks"]["package_delivered"] is False
    assert report["rows"][1]["verdict"] == "inconclusive"


def test_journal_keeps_a_refused_intent_reserved_and_out_of_results(manifest):
    manifest = [dict(slot, auto_default_questions=True) for slot in manifest]
    campaign = dict(protocol="cohort-v1", slots=manifest, user_id=7, baseline_release="base",
                    replay_limit=3, settings=dict(project_llm_budget_usd=1))
    records = [dict(kind="pass_started", release="base", slots=[1, 2, 3, 4, 5], **{"pass": 0})]

    def record(kind, slot, **evidence):
        return dict(kind=kind, slot=slot, brief_sha256=manifest[slot - 1]["brief_sha256"],
                    release="base", **{"pass": 0}, **evidence)

    def intent(slot):
        return record("click_intent", slot, reserved_usd=1, user_id=7, expected_generation=0,
                      auto_default_questions=True, owner_watermark=list(range(1, slot)))

    records.append(intent(1))
    assert cohort.replay_journal(campaign, records)[0]["pending"] == {1}
    with pytest.raises(ValueError, match="click intent"):
        cohort.replay_journal(campaign, records + [intent(2)])

    first = dict(_rows(manifest)[0], user_id=7, attempt_generation=0)
    binding = {k: first[k] for k in ("user_id", "project_id", "attempt_generation",
                                     "board_code", "run_id", "settings_match")}
    records.append(record("admitted", 1, **binding))
    records.append(dict(first, kind="settled", **{"pass": 0}))
    records.extend([intent(2), record("not_admitted", 2)])
    state, = cohort.replay_journal(campaign, records)
    assert list(state["admitted"]) == list(state["settled"]) == [1]
    assert sum(r["reserved_usd"] for r in state["intents"].values()) == 2
    assert not state["pending"] and state["stopped"]
    assert cohort.assess_pass(manifest, state["settled"].values(), release="base")["state"] == "incomplete"
    with pytest.raises(ValueError, match="click intent"):
        cohort.replay_journal(campaign, records + [intent(3)])


def test_ten_loop_default_does_not_extend_a_frozen_campaign(manifest):
    manifest = [dict(slot, auto_default_questions=True) for slot in manifest]
    records = []
    for number in range(11):
        release = f"release-{number}"
        records.append(dict(kind="pass_started", release=release, slots=[1, 2, 3, 4, 5],
                            **{"pass": number}))
        for s in manifest:
            slot = s["slot"]
            pid = number * 5 + slot
            common = dict(slot=slot, brief_sha256=s["brief_sha256"], release=release,
                          user_id=7, **{"pass": number})
            records.append(dict(common, kind="click_intent", expected_generation=0,
                                reserved_usd=1, auto_default_questions=True,
                                owner_watermark=list(range(1, pid))))
            binding = dict(project_id=pid, board_code=f"KC-{pid}", run_id=f"p{pid}-test",
                           attempt_generation=0, settings_match=True)
            records.append(dict(common, kind="admitted", **binding))
            records.append(dict(common, kind="settled", **binding, settled=True, status="ok",
                                checks=dict.fromkeys(cohort.CHECKS, True), blocker=None))
    campaign = dict(protocol="cohort-v1", slots=manifest, user_id=7,
                    baseline_release="release-0", replay_limit=cohort.DEFAULT_REPLAY_LIMIT,
                    settings=dict(project_llm_budget_usd=1))
    passes = cohort.replay_journal(campaign, records)
    assert len(passes) == 11 and sum(len(p["intents"]) for p in passes) == 55
    over = dict(kind="pass_started", release="release-11", slots=[1, 2, 3, 4, 5], **{"pass": 11})
    with pytest.raises(ValueError, match="invalid pass"):
        cohort.replay_journal(campaign, [*records, over])
    legacy = dict(campaign, replay_limit=3)
    first_four_passes = records[:4 * (1 + 3 * len(manifest))]
    assert len(cohort.replay_journal(legacy, first_four_passes)) == 4
    with pytest.raises(ValueError, match="invalid pass"):
        cohort.replay_journal(legacy, [*first_four_passes, records[len(first_four_passes)]])


def _loop_journal(manifest, *, limit=3, passes=1, blockers=None):
    slots = [dict(m, auto_default_questions=True) for m in manifest]
    config = dict(protocol="cohort-v1", baseline_release="r0", replay_limit=limit,
                  user_id=7, slots=slots, settings=dict(project_llm_budget_usd=1))
    history = []
    for n in range(passes):
        header = {"pass": n, "release": f"r{n}"}
        history.append(dict(header, kind="pass_started", slots=list(range(1, len(slots) + 1))))
        for m, row in zip(slots, _rows(slots, release=f"r{n}", offset=n * len(slots))):
            slot = m["slot"]
            key = dict(header, slot=slot, brief_sha256=m["brief_sha256"], user_id=7)
            history.append(dict(key, kind="click_intent", expected_generation=0,
                                reserved_usd=1, auto_default_questions=True, owner_watermark=[]))
            row = dict(row, user_id=7, attempt_generation=0)
            history.append(dict(key, kind="admitted", **{
                field: row[field] for field in (
                    "project_id", "board_code", "run_id", "settings_match", "attempt_generation",
                )
            }))
            if blockers is not None and (n, slot) in blockers:
                stage = blockers[n, slot]
                row.update(status="failed", blocker=_blocker(stage, signature=f"gate-r{n}")
                           if stage is not None else None)
                # No check changes to independently explain the changed blocker.
                row["checks"].update(build_ok=None, package_delivered=False, fulfillment_verified=None,
                                     **{"brief:load_powered": None})
            history.append(dict(row, kind="settled", **{"pass": n}))
    return config, history


def _review_record(kind, *, number=0, **fields):
    return {"pass": number, "release": f"r{number}", "kind": kind, **fields}


def _reuse_review(row, *, circuit=None, leaf=None):
    return _review_record(
        "reuse_reviewed", number=row["pass"], utc="2026-09-17T05:00:00+00:00",
        **{key: row[key] for key in ("slot", "brief_sha256", "user_id", "project_id",
                                    "attempt_generation", "board_code", "run_id")},
        checks={"reuse:reviewed_circuit": circuit, "reuse:qualified_leaf": leaf},
        earlier_passes={"reuse:reviewed_circuit": 0, "reuse:qualified_leaf": 0},
        evidence="private-reuse-qualification.json",
    )


@pytest.fixture
def paired_replay(manifest):
    campaign, history = _loop_journal(manifest, passes=2)
    campaign["reuse_review"] = "paired-v1"
    replay = [row for row in history if row["pass"] == 1 and row["kind"] == "settled"]
    return campaign, history, replay


def _findings(*groups, number=0):
    return _review_record("findings_recorded", number=number, slots=[1, 2, 3, 4, 5],
                          evidence="pass-report.json", findings=[
                              dict(id=key, witnesses=witnesses, summary=key,
                                   evidence=f"{key}-diagnosis.json")
                              for key, witnesses in groups
                          ])


def _proposal(key, stamp, *, number=0):
    return _review_record("proposal", number=number, finding=key, utc=stamp,
                          prediction="The valid layout clears the native gate")


def _tested(stamp, *, number=0, base="r0", candidate="r1"):
    return _review_record(
        "candidate_tested", number=number, proposal_utc=stamp, parent=base,
        candidate_sha=candidate, checks={"pytest": {"exit": 0}, "acceptance": {
            "prediction": True, "controls": True, "evidence": "native-proof.json",
        }},
    )


def _landed(stamp, *, number=0, base="r0", candidate="r1", landing="main-r1"):
    return _review_record(
        "candidate_landed", number=number, proposal_utc=stamp, parent=base,
        candidate_sha=candidate, landing_sha=landing,
        pr="https://github.com/example/repo/pull/17", evidence="checked-pr-main-tree.json",
    )


def test_journal_repairs_only_the_shape_of_an_overspecified_blocker(manifest):
    c, history = _loop_journal(manifest, passes=2)
    canonical = {"stage": "build", "failure_kind": "route", "signature": "open-pair"}
    row = history[-1]
    row.update(blocker=dict(canonical, job_id=7), evidence="settlement.json")
    assert cohort.next_loop_action(c, history, live_release="r1")["action"] == "reconcile_evidence"
    normalize = {key: row[key] for key in ("pass", "release", "slot", "brief_sha256", "run_id", "evidence")}
    normalize["kind"] = "normalize_blocker"
    with pytest.raises(ValueError, match="same settlement"):
        cohort.replay_journal(c, [*history, dict(normalize, run_id="unowned")])
    corrected = cohort.replay_journal(c, [*history, normalize])[-1]["settled"][row["slot"]]
    assert corrected == dict(row, blocker=canonical)
    with pytest.raises(ValueError, match="same settlement"):
        cohort.replay_journal(c, [*history, normalize, normalize])


def test_frozen_two_passes_reuse_the_briefs_but_not_any_admission_identity(manifest):
    campaign, history = _loop_journal(manifest, limit=1, passes=2)
    baseline, replay = cohort.replay_journal(campaign, history)
    for slot in manifest:
        n = slot["slot"]
        earlier, later = baseline["admitted"][n], replay["admitted"][n]
        assert earlier["brief_sha256"] == later["brief_sha256"] == slot["brief_sha256"]
    for field in ("project_id", "board_code", "run_id"):
        assert {row[field] for row in baseline["admitted"].values()}.isdisjoint(
            row[field] for row in replay["admitted"].values()
        )

    start_of_replay = 1 + len(manifest) * 3
    replay_intent = history[start_of_replay + 1]
    with pytest.raises(ValueError, match="frozen settings"):
        cohort.replay_journal(campaign, [
            *history[:start_of_replay + 1], dict(replay_intent, reserved_usd=2),
        ])
    with pytest.raises(ValueError, match="reused admitted board_code"):
        cohort.replay_journal(campaign, [
            *history[:start_of_replay + 2],
            dict(history[start_of_replay + 2], board_code=baseline["admitted"][5]["board_code"]),
        ])


def test_loop_requires_main_landing_and_replays_the_landing_not_the_tested_head(manifest):
    c, history = _loop_journal(manifest)
    next_step = lambda release="r0": cohort.next_loop_action(c, history, live_release=release)
    assert next_step()["action"] == "investigate_and_propose"
    history.extend([_findings(("usb", {"1": []})), _proposal("usb", "proposal-time")])
    assert next_step()["action"] == "test_candidate"
    history.append(_tested("proposal-time"))
    assert next_step() == {
        "action": "open_main_pr", "pass": 0, "release": "r0", "next_pass": 1,
        "candidate": "r1", "base": "r0",
    }
    assert next_step("r1")["action"] == "verify_release"
    history.append(_landed("proposal-time"))
    deploy = next_step()
    assert (deploy["action"], deploy["candidate"]) == ("guarded_deploy", "main-r1")
    replay = next_step("main-r1")
    assert (replay["action"], replay["candidate"], replay["next_pass"]) == (
        "preflight_replay", "main-r1", 1,
    )
    assert next_step("r1")["action"] == "verify_release"
    assert next_step("unexpected")["action"] == "verify_release"
    history.append(_proposal("usb", "replacement-proposal"))
    assert next_step()["action"] == "test_candidate"
    history.append(_tested("replacement-proposal"))
    assert next_step()["action"] == "open_main_pr"


@pytest.mark.parametrize("change", [
    {"candidate_sha": "different-head"},
    {"parent": "old-production-base"},
    {"proposal_utc": "stale-proposal"},
    {"landing_sha": "r0"},
    {"landing_sha": None},
    {"evidence": ""},
    {"pr": "http://github.com/example/repo/pull/17"},
    {"pr": "https://github.com/example/repo"},
])
def test_invalid_main_receipt_cannot_recommend_deploy_or_replay(manifest, change):
    campaign, history = _loop_journal(manifest)
    history.extend([
        _findings(("usb", {"1": []})), _proposal("usb", "proposal-time"), _tested("proposal-time"),
        _landed("proposal-time") | change,
    ])
    assert cohort.next_loop_action(campaign, history, live_release="r0")["action"] == "open_main_pr"
    assert cohort.next_loop_action(campaign, history, live_release="main-r1")["action"] == "verify_release"


def test_landing_must_follow_qualification_and_conflicting_receipts_need_reconciliation(manifest):
    campaign, history = _loop_journal(manifest)
    tested, landed = _tested("proposal-time"), _landed("proposal-time")
    history.extend([_findings(("usb", {"1": []})), _proposal("usb", "proposal-time"), landed, tested])
    assert cohort.next_loop_action(campaign, history, live_release="r0")["action"] == "open_main_pr"
    history.extend([landed, dict(landed, landing_sha="other-landing")])
    assert cohort.next_loop_action(campaign, history, live_release="r0")["action"] == "reconcile_evidence"


def test_loop_reconciles_an_intent_and_drains_admitted_runs_before_stopping(manifest):
    c, history = _loop_journal(manifest)
    assert cohort.next_loop_action(c, history[:2], live_release="r0") == {
        "action": "reconcile_click", "pass": 0, "release": "r0", "slots": [1], "observe": [],
    }
    assert cohort.next_loop_action(c, history[:3], live_release="r0") == {
        "action": "preflight_slot", "pass": 0, "release": "r0", "slot": 2, "observe": [1],
    }
    rolling = history[:-1]  # all five admitted, the fifth is not settled
    assert cohort.next_loop_action(c, rolling, live_release="r0")["slots"] == [5]
    rolling.append({"kind": "pass_stopped", "pass": 0, "release": "r0"})
    assert cohort.next_loop_action(c, rolling, live_release="r0")["action"] == "await_settlement"
    rolling.append(history[-1])
    assert cohort.next_loop_action(c, rolling, live_release="r0")["action"] == "checkpoint_stopped"


def test_loop_requires_explanation_for_same_stage_change_without_waiving_a_loss(manifest):
    c, history = _loop_journal(manifest, passes=2)
    base = history[3]
    replay = history[3 + 1 + len(manifest) * 3]
    base.update(status="failed", blocker=_blocker("build", signature="synthesis_gate"))
    replay.update(status="failed", blocker=_blocker("build", signature="routing_timeout"))
    for row in (base, replay):
        row["checks"].update(build_ok=False, package_delivered=False)
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r1")
    assert next_step()["references"] == {0: [1]}
    history.append(_review_record("blocker_reviewed", number=1, reference_pass=0, slot=1,
                                  outcome="no_progress", evidence="owned-job-phase-comparison.json"))
    assert next_step()["action"] == "investigate_and_propose"
    replay["checks"]["functional_spec"] = None
    assert next_step()["action"] == "reconcile_evidence"
    replay["checks"]["functional_spec"] = False
    assert next_step()["action"] == "handle_regression"


@pytest.mark.parametrize(("before", "after"), [
    (None, "build"),
    ("unclassified", "build"),
    ("build", "unclassified"),
    ("unclassified", "unclassified"),
    ("build", None),
])
def test_review_cannot_clear_a_changed_blocker_outside_the_same_known_stage(manifest, before, after):
    c, history = _loop_journal(manifest, passes=2, blockers={(0, 1): before, (1, 1): after})
    history.append({"kind": "blocker_reviewed", "pass": 1, "release": "r1",
                    "evidence": {"1": "owned-job-phase-comparison.json"}})
    assert cohort.next_loop_action(c, history, live_release="r1") == {
        "action": "reconcile_evidence", "pass": 1, "release": "r1", "slot": 1,
    }


@pytest.mark.parametrize(("stages", "action"), [
    (("build", "delivery", "build"), "handle_regression"),
    (("delivery", "build", "build"), "handle_regression"),
    (("build", "delivery", "delivery"), "investigate_and_propose"),
    (("delivery", "build", "delivery"), "investigate_and_propose"),
])
def test_review_is_scoped_to_each_reference_pair(manifest, stages, action):
    c, history = _loop_journal(manifest, passes=3, blockers={(n, 3): stage for n, stage in enumerate(stages)})
    history.append({"kind": "blocker_reviewed", "pass": 2, "release": "r2",
                    "evidence": {"3": "owned-job-phase-comparison.json"}})
    assert cohort.next_loop_action(c, history, live_release="r2")["action"] == action


def test_new_blocker_reviews_are_bound_to_their_reference_pass(manifest):
    c, history = _loop_journal(manifest, passes=3, blockers={(n, 3): "build" for n in range(3)})
    review = _review_record("blocker_reviewed", number=2, reference_pass=0, slot=3,
                            outcome="no_progress", evidence="comparison-to-baseline.json")
    history.append(review)
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r2")
    assert next_step()["references"] == {1: [3]}
    history.append(dict(review, reference_pass=1, outcome="progress", evidence=""))
    assert next_step()["references"] == {1: [3]}
    history.append(dict(review, reference_pass=1, outcome="progress", evidence="owned-route-trace.json"))
    assert next_step()["action"] == "investigate_and_propose"


@pytest.mark.parametrize("outcome", ["validated", "not_met", "unwitnessed"])
def test_completed_replay_assesses_exact_prediction_then_qualifies_a_different_fix(manifest, outcome):
    after = "delivery" if outcome == "validated" else "build"
    c, history = _loop_journal(manifest, passes=2, blockers={(0, 1): "build", (1, 1): after})
    replay_start = 1 + len(manifest) * 3
    history[replay_start:replay_start] = [
        _findings(("usb", {"1": ["blocker", "check:package_delivered"]})),
        _proposal("usb", "usb-proposal"),
        _tested("usb-proposal", candidate="tested-usb"),
        _landed("usb-proposal", candidate="tested-usb", landing="r1"),
    ]
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r1")
    if after == "build":
        assert next_step()["action"] == "explain_changed_blocker"
        history.append(_review_record("blocker_reviewed", number=1, reference_pass=0, slot=1,
                                      outcome="no_progress", evidence="before-and-after.json"))
    assert next_step()["action"] == "assess_replay_prediction"
    assert next_step()["finding"] == "usb"
    review = _review_record("replay_assessed", number=1, proposal_utc="usb-proposal",
                            candidate_sha="tested-usb", outcome=outcome, evidence="live-prediction.json")
    history.append(dict(review, candidate_sha="other-head"))
    assert next_step()["action"] == "assess_replay_prediction"
    history.append(review)
    assert next_step()["action"] == "investigate_and_propose"
    history.extend([
        _findings(("native-gate", {"1": ["blocker", "check:package_delivered"]}), number=1),
        _proposal("native-gate", "next-proposal", number=1),
        _tested("next-proposal", number=1, base="r1", candidate="tested-next"),
    ])
    assert next_step()["action"] == "open_main_pr"
    history.append(_landed("next-proposal", number=1, base="r1", candidate="tested-next", landing="r2"))
    assert next_step()["action"] == "guarded_deploy"
    assert cohort.next_loop_action(c, history, live_release="r2")["next_pass"] == 2
    history[replay_start + 4 + 3]["checks"]["functional_spec"] = None
    assert next_step()["action"] == "reconcile_evidence"


def test_loop_stops_at_frozen_limit_even_with_open_work(manifest):
    c, history = _loop_journal(manifest, limit=1, passes=2)
    history.append(_findings(("catalog", {"3": []}), number=1))
    assert cohort.next_loop_action(c, history, live_release="r1")["action"] == "close_authorization"


def test_paired_replay_blocks_progress_without_a_bound_review(paired_replay):
    campaign, history, replay = paired_replay
    late = _reuse_review(replay[2])
    replay[2]["checks"].update(late["checks"])  # Bare nulls are not an explicit review.
    history.extend(_reuse_review(row) for row in replay if row is not replay[2])
    step = cohort.next_loop_action(campaign, history, live_release="r1")
    assert (step["action"], step["missing_reuse_review"]) == ("reconcile_evidence", [3])
    next_pass = _review_record("pass_started", number=2, slots=[1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="preceding replay lacks paired reuse review"):
        cohort.replay_journal(campaign, [*history, next_pass])
    history.append(late)
    history.append(_findings(number=1))
    assert cohort.next_loop_action(campaign, history, live_release="r1")["action"] == "close_no_supported_fix"


def test_stopped_replay_still_reviews_its_settled_attempts(paired_replay):
    campaign, history, replay = paired_replay
    history = history[:history.index(replay[0]) + 1]
    history.append(_review_record("pass_stopped", number=1))
    step = cohort.next_loop_action(campaign, history, live_release="r1")
    assert (step["action"], step["missing_reuse_review"]) == ("reconcile_evidence", [1])
    history.append(_reuse_review(replay[0]))
    assert cohort.next_loop_action(campaign, history, live_release="r1")["action"] == "checkpoint_stopped"


@pytest.mark.parametrize("change", [
    {"attempt_generation": False},
    {"run_id": "p8-different-attempt"},
    {"earlier_passes": {"reuse:reviewed_circuit": 0, "reuse:qualified_leaf": 1}},
    {"checks": {"reuse:reviewed_circuit": None}},
    {"evidence": ""},
])
def test_paired_replay_cannot_use_unbound_or_incomplete_review(paired_replay, change):
    campaign, history, replay = paired_replay
    with pytest.raises(ValueError, match="reuse review needs one bound settlement"):
        cohort.replay_journal(campaign, [*history, _reuse_review(replay[2]) | change])


def test_independent_reuse_misses_open_ranked_findings_without_another_pass(paired_replay):
    campaign, history, replay = paired_replay
    history.extend(_reuse_review(row, circuit=False if row["slot"] == 1 else None,
                                 leaf=False if row["slot"] == 2 else None) for row in replay)

    def next_step():
        return cohort.next_loop_action(campaign, history, live_release="r1")

    step = next_step()
    assert step["action"] == "investigate_and_propose"
    assert step["uncovered_witnesses"] == {
        "1": ["check:reuse:reviewed_circuit"],
        "2": ["check:reuse:qualified_leaf"],
    }
    history.extend([
        _findings(("construction", {"1": ["check:reuse:reviewed_circuit"]}),
                  ("installation", {"2": ["check:reuse:qualified_leaf"]}), number=1),
        _proposal("construction", "try-construction", number=1),
        _review_record("candidate_rejected", number=1, proposal_utc="try-construction",
                       reason="changed contract still incorrectly accepted", evidence="control.json"),
    ])
    step = next_step()
    assert (step["action"], step["findings"]) == ("investigate_and_propose", ["installation"])


def test_unknown_reuse_does_not_replace_package_evidence(paired_replay):
    campaign, history, replay = paired_replay
    for row in history:
        if row["kind"] == "settled" and row["slot"] == 3:
            row.update(status="failed", blocker=_blocker("build"))
            row["checks"].update(build_ok=False, package_delivered=False, fulfillment_verified=None)
    history.extend(_reuse_review(row) for row in replay)
    step = cohort.next_loop_action(campaign, history, live_release="r1")
    assert step["uncovered_witnesses"] == {
        "3": ["blocker", "check:build_ok", "check:package_delivered"],
    }
    settled = cohort.replay_journal(campaign, history)[1]["settled"][3]["checks"]
    assert settled["reuse:reviewed_circuit"] is settled["reuse:qualified_leaf"] is None
    assert settled["package_delivered"] is False


def test_reuse_gain_alone_cannot_explain_a_disappeared_build_blocker(paired_replay):
    campaign, history, replay = paired_replay
    for row in history:
        if row["kind"] == "settled" and row["slot"] == 3:
            row.update(status="failed", blocker=None if row["pass"] else _blocker("build"))
            row["checks"].update(build_ok=False, package_delivered=False, fulfillment_verified=None)
    history.extend(_reuse_review(row, circuit=True if row["slot"] == 3 else None) for row in replay)
    step = cohort.next_loop_action(campaign, history, live_release="r1")
    assert (step["action"], step["slot"]) == ("reconcile_evidence", 3)


def test_markerless_legacy_replay_can_still_complete_its_findings_review(manifest):
    campaign, history = _loop_journal(manifest, passes=2)
    history.append(_findings(number=1))
    step = cohort.next_loop_action(campaign, history, live_release="r1")
    assert step["action"] == "close_no_supported_fix"


def test_legacy_no_fix_note_does_not_end_the_pass_or_authorize_its_patch(manifest):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build", (0, 3): "bom"})
    history.extend([
        _review_record("proposal", utc="old-usb", target_slot=1),
        _review_record("candidate_tested", proposal_utc="old-usb", parent="r0", candidate_sha="r1",
                       checks={"pytest": {"exit": 0}}),
        _review_record("no_supported_fix", evidence="usb-main-gate.log"),
    ])
    step = cohort.next_loop_action(c, history, live_release="r0")
    assert step["action"] == "investigate_and_propose"
    assert step["uncovered_witnesses"] == {
        "1": ["blocker", "check:package_delivered"],
        "3": ["blocker", "check:package_delivered"],
    }
    assert cohort.next_loop_action(c, history, live_release="r1")["action"] == "verify_release"


def test_rejected_candidate_advances_to_the_next_finding_even_with_a_stale_result(manifest):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build", (0, 3): "bom"})
    history.extend([
        _findings(("usb", {"1": ["blocker", "check:package_delivered"]}),
                  ("catalog", {"3": ["blocker", "check:package_delivered"]})),
        _proposal("usb", "usb-patch"),
    ])
    history.append(_review_record("candidate_rejected", proposal_utc="usb-patch",
                                  reason="both main signals are still open", evidence="main.json"))
    history.extend([_tested("usb-patch"), _landed("usb-patch")])
    step = cohort.next_loop_action(c, history, live_release="r0")
    assert step["action"] == "investigate_and_propose"
    assert step["findings"] == ["catalog"]
    assert step["next_pass"] == 1
    assert cohort.next_loop_action(c, history, live_release="r1")["action"] == "verify_release"
    assert cohort.next_loop_action(c, history, live_release="main-r1")["action"] == "verify_release"

    history.extend([_proposal("catalog", "catalog-patch"), _tested("catalog-patch", candidate="r2")])
    step = cohort.next_loop_action(c, history, live_release="r0")
    assert (step["action"], step["candidate"], step["next_pass"]) == ("open_main_pr", "r2", 1)
    history.append(_landed("catalog-patch", candidate="r2", landing="main-r2"))
    step = cohort.next_loop_action(c, history, live_release="r0")
    assert (step["action"], step["candidate"], step["next_pass"]) == ("guarded_deploy", "main-r2", 1)


def test_rejected_last_lead_is_investigated_not_retried_or_marked_exhausted(manifest):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build"})
    history.extend([
        _findings(("usb", {"1": ["blocker", "check:package_delivered"]})),
        _proposal("usb", "failed-proposal"),
        _review_record("candidate_rejected", proposal_utc="failed-proposal",
                       reason="the native route still contains a short", evidence="rejection.json"),
    ])
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r0")
    assert next_step()["action"] == "investigate_rejected_findings"
    assert next_step()["findings"] == ["usb"]
    reopen = _review_record("finding_disposition", finding="usb", disposition="open",
                            reason="identified the connector pad that shorts to ground",
                            evidence="native-pad-trace.json")
    assert cohort.next_loop_action(c, [*history, dict(reopen, evidence="rejection.json")],
                                   live_release="r0")["action"] == "reconcile_evidence"
    history.append(reopen)
    assert next_step()["action"] == "investigate_and_propose"
    history.append(_proposal("usb", "repair-pad"))
    assert next_step()["action"] == "test_candidate"


@pytest.mark.parametrize("missing", ["prediction", "controls", "evidence"])
def test_green_pytest_alone_does_not_qualify_a_patch(manifest, missing):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build"})
    tested = _tested("usb-patch")
    tested["checks"]["acceptance"].pop(missing)
    history.extend([_findings(("usb", {"1": ["blocker", "check:package_delivered"]})),
                    _proposal("usb", "usb-patch"), tested])
    assert cohort.next_loop_action(c, history, live_release="r0")["action"] == "test_candidate"


def test_closeout_accounts_for_unlisted_blocked_and_new_findings(manifest):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build", (0, 3): "bom"})
    disposition = lambda key, how, **fields: _review_record(
        "finding_disposition", finding=key, disposition=how, reason="owning boundary checked",
        evidence=f"{key}-receipt.json", **fields,
    )
    history.extend([_findings(("usb", {"1": ["blocker"]})), disposition("usb", "exhausted")])
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r0")
    assert next_step()["uncovered_witnesses"] == {
        "1": ["check:package_delivered"], "3": ["blocker", "check:package_delivered"],
    }
    history.extend([_findings(("catalog", {"3": ["blocker", "check:package_delivered"]}),
                              ("delivery", {"1": ["check:package_delivered"]})),
                    disposition("delivery", "exhausted"),
                    disposition("catalog", "blocked", resume_when="exact inventory available")])
    step = next_step()
    assert step["action"] == "await_investigation_dependency"
    assert step["findings"] == {"catalog": "exact inventory available"}
    history.append(disposition("catalog", "open"))
    assert next_step()["findings"] == ["catalog"]
    history.append(disposition("catalog", "out_of_scope"))
    assert next_step()["action"] == "close_no_supported_fix"
    history.append(_findings(("usb-launch", {"1": []})))
    assert next_step()["findings"] == ["usb-launch"]


def test_invalid_rejection_cannot_be_used_to_keep_a_tested_candidate_ready(manifest):
    c, history = _loop_journal(manifest, blockers={(0, 1): "build"})
    history.extend([
        _findings(("usb", {"1": ["blocker", "check:package_delivered"]})),
        _proposal("usb", "real-proposal"), _tested("real-proposal"),
        _review_record("candidate_rejected", proposal_utc="another-proposal",
                       reason="gate failed", evidence="unmatched.json"),
    ])
    assert cohort.next_loop_action(c, history, live_release="r0")["action"] == "reconcile_evidence"


def test_cutoff_reconciles_pending_click_then_observes_owned_runs(manifest):
    c, history = _loop_journal(manifest)
    cutoff = _review_record("work_paused", utc="cutoff", reason="cutoff",
                            evidence="clock.json", resume_when="new campaign authorization")
    # Slot one is admitted and still running; slot two has an unresolved click.
    ongoing = [*history[:3], history[4], cutoff]
    next_step = lambda: cohort.next_loop_action(c, ongoing, live_release="r0")
    assert next_step()["action"] == "reconcile_click"
    assert next_step()["slots"] == [2]
    ongoing.append(history[5])
    assert next_step()["action"] == "await_settlement"
    assert next_step()["slots"] == [1, 2]
    ongoing.extend([history[3], history[6]])
    assert next_step()["action"] == "checkpoint_work"
    assert next_step()["reason"] == "cutoff"
    ongoing.append(_review_record("work_resumed", pause_utc="cutoff", evidence="new-note.json"))
    assert next_step()["action"] == "reconcile_evidence"


def test_funding_pause_needs_a_bound_guard_recheck_before_deployment(manifest):
    c, history = _loop_journal(manifest)
    history.extend([
        _findings(("usb", {"1": []})), _proposal("usb", "usb-patch"), _tested("usb-patch"),
        _landed("usb-patch"),
        _review_record("work_paused", utc="quota-check", reason="funding",
                       evidence="quota-short.json", resume_when="whole-pass headroom restored"),
    ])
    next_step = lambda: cohort.next_loop_action(c, history, live_release="r0")
    assert next_step()["action"] == "checkpoint_work"
    assert next_step()["reason"] == "funding"
    history.append(_review_record("work_resumed", pause_utc="quota-check", evidence="quota-ok.json"))
    assert next_step()["action"] == "guarded_deploy"


def test_early_regression_drains_existing_work_without_dispatching_more(manifest):
    c, history = _loop_journal(manifest, passes=2)
    replay = 1 + len(manifest) * 3
    slot1 = history[replay + 3]
    slot1["checks"]["package_delivered"] = False
    partial = history[:replay + 6]  # second slot admitted, not yet settled
    step = cohort.next_loop_action(c, partial, live_release="r1")
    assert step["action"] == "await_settlement" and step["slots"] == [2]
    assert step["regression"] == [1]
    step = cohort.next_loop_action(c, history[:replay + 7], live_release="r1")
    assert step["action"] == "handle_regression" and step["slots"] == [1]


@pytest.mark.parametrize("stopped", [False, True])
def test_early_stage_regression_drains_recovers_and_does_not_refill_the_pass(manifest, stopped):
    c, history = _loop_journal(manifest, passes=2, blockers={(0, 1): "delivery", (1, 1): "build"})
    replay = 1 + len(manifest) * 3
    partial = history[:replay + 6]
    if stopped:
        partial.append(_review_record("pass_stopped", number=1))
    next_step = lambda release="r1": cohort.next_loop_action(c, partial, live_release=release)
    assert next_step()["action"] == "await_settlement"
    assert next_step()["regression"] == [1]
    partial.append(history[replay + 6])
    assert next_step()["action"] == "handle_regression"
    partial.append(_review_record("regression_handled", number=1, restored_release="restore",
                                  known_good="r0", evidence="fresh-drain-and-health.json"))
    assert next_step()["action"] == "verify_release"
    assert next_step("restore")["action"] == "checkpoint_stopped"


def test_loop_leaves_regression_recovery_only_after_verified_forward_revert(manifest):
    c, history = _loop_journal(manifest, passes=2)
    history[-1]["checks"]["package_delivered"] = False
    scope = {"pass": 1, "release": "r1"}
    recovery = dict(scope, kind="regression_handled", restored_release="restore", known_good="r0")
    assert cohort.next_loop_action(c, [*history, recovery],
                                   live_release="restore")["action"] == "handle_regression"
    history.append(dict(recovery, evidence="fresh-drain-and-health.json"))
    assert cohort.next_loop_action(c, history, live_release="r1")["action"] == "verify_release"
    step = cohort.next_loop_action(c, history, live_release="restore")
    assert step["action"] == "investigate_and_propose" and step["base"] == "restore"
    history.extend([
        _findings(("delivery", {"5": ["check:package_delivered"]}), number=1),
        _proposal("delivery", "new-proposal", number=1),
        _tested("new-proposal", number=1, base="restore", candidate="r2"),
        _landed("new-proposal", number=1, base="restore", candidate="r2", landing="main-r2"),
    ])
    assert cohort.next_loop_action(c, history, live_release="restore")["action"] == "guarded_deploy"
    assert cohort.next_loop_action(c, history, live_release="r2")["action"] == "verify_release"
    step = cohort.next_loop_action(c, history, live_release="main-r2")
    assert (step["action"], step["candidate"]) == ("preflight_replay", "main-r2")
