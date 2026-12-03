import json
import sqlite3
from types import SimpleNamespace

import pytest

from kicraft.cli.web_cost_report import load_stage_attempts
from kicraft.server import client as gateway, decision_layer, draft_audit
from kicraft.server.config import DESIGN_PROFILES, Settings
from kicraft.server.spend_guard import BudgetExceeded
from kicraft.server.stage_driver import drive_stage
from kicraft.server.stage_meter import StageMeterSnapshot
from test_client_provider import _FakeResp, _usage_chunk
from test_stage_driver_retry import _header_board, _ok_intent_reply


@pytest.mark.parametrize('correction', [False, True])
def test_real_draft_and_audit_publish_same_settled_metrics(tmp_path, monkeypatch, correction):
    monkeypatch.setattr(decision_layer, '_api_key', lambda: 'decision-fixture')
    monkeypatch.setattr(draft_audit, 'architecture_questions', lambda _: [
        decision_layer.Question(key='q', prompt='Check the circuit?', kind='noul'),
    ])
    valid = _header_board({'VBUS': {'voltage': 5.0, 'from': None}})
    invalid = _header_board({'VBUS': {'voltage': 5.0, 'from': 'ghost.vbus'}})
    rows = iter([invalid, valid] if correction else [valid])
    events, requests_seen = [], []

    def post(_url, *, json=None, **_):
        assert events[-1]['kind'] == 'provider_dispatch'
        requests_seen.append(bool(json.get('stream')))
        if not json.get('stream'):
            return SimpleNamespace(status_code=200, json=lambda: {'answers': {}, 'usage': {'cost': 0.000095508}})
        slot = next(rows)
        return _FakeResp([
            {'choices': [{'delta': {'content': __import__('json').dumps(slot)}, 'finish_reason': 'stop'}]},
            _usage_chunk(cost=0.009002550),
        ])

    monkeypatch.setattr(gateway.requests, 'post', post)
    client = gateway.CappedOpenRouterClient(Settings(
        api_key='provider-fixture', ledger_path=tmp_path / 'ledger.db', enable_draft_audit=True,
        enable_name_reconciliation=False, stage_semantics='observe',
    ))
    path = tmp_path / '.kicraft/state.json'
    result = drive_stage(client, 'architecture', 'a header breakout', path, tmp_path,
                         progress=events.append, meta_ctx={'run_id': 'measurement'})
    assert requests_seen == [True] * (2 if correction else 1) + [False]
    assert result['commit_ok'] is True
    assert result['drafts'] == (2 if correction else 1)
    assert result['repair_attempts'] == int(correction)
    assert result['audit_calls'] == 1 and result['reconciliation_calls'] == 0
    assert result['provider_ok'] is True
    assert result['reader_contract_clean'] is not correction
    assert result['first_draft_accepted'] is not correction
    assert result['execution_source'] == 'provider'
    assert result['cost_usd'] == pytest.approx(result['drafts'] * 0.009002550 + 0.000095508, abs=1e-12)
    terminal = next(event for event in events if event['kind'] == 'stage_done')
    state = json.loads(path.read_text())['stage_status']['architecture']
    for key in StageMeterSnapshot.__annotations__:
        if key != 'cost_usd':
            assert terminal[key] == state[key] == result[key]
    assert terminal['cost'] == state['cost_usd'] == result['cost_usd']
    assert 'attempts' not in terminal and 'attempts' not in state and 'attempts' not in result
    with sqlite3.connect(client.guard.path) as conn:
        conn.row_factory = sqlite3.Row
        saved = conn.execute('SELECT * FROM stage_runs').fetchone()
        for key in StageMeterSnapshot.__annotations__:
            assert saved[key] == result[key]
        assert saved['attempts'] is None
        assert {row[0] for row in conn.execute('SELECT stage_drive_id FROM stage_attempts')} == {result['stage_drive_id']}
    assert client.guard.spent_for_run('measurement') == pytest.approx(result['cost_usd'])


def test_budget_refusal_does_not_publish_a_draft(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('provider was reached after refusal')

    monkeypatch.setattr(gateway.requests, 'post', forbidden)
    client = gateway.CappedOpenRouterClient(Settings(api_key='test', ledger_path=tmp_path / 'ledger.db'))

    def deny(*args, **kwargs):
        raise BudgetExceeded('stage refused')

    monkeypatch.setattr(client.guard, 'reserve', deny)
    events = []
    with pytest.raises(BudgetExceeded):
        drive_stage(client, 'intent', 'test brief', tmp_path / '.kicraft/state.json', tmp_path, progress=events.append)
    usage = [e for e in events if e['kind'] == 'stage_usage']
    assert len(usage) == 1 and usage[0]['status'] == 'budget_refused'
    assert not any(e['kind'] == 'provider_dispatch' for e in events)
    assert usage[0]['drafts'] == usage[0]['cost_usd'] == 0
    assert usage[0]['provider_ok'] is None and usage[0]['first_draft_accepted'] is None
    with sqlite3.connect(client.guard.path) as conn:
        assert conn.execute('SELECT stage_drive_id, ok, drafts, provider_ok FROM stage_runs').fetchall() == [
            (usage[0]['stage_drive_id'], None, 0, None)
        ]


@pytest.mark.parametrize("case", ["recovers", "unrelated", "repeat", "stage_budget"])
def test_luna_intent_stream_error_recovery(tmp_path, monkeypatch, case):
    run_id = "p92-stream-error"
    path = tmp_path / ".kicraft/state.json"
    calls, events = [], []
    reply = _ok_intent_reply()["text"]

    def post(_url, *, json=None, **_):
        calls.append(json)
        if len(calls) == 1 or case == "repeat":
            assert not path.exists()
            detail = "other invalid parameter" if case == "unrelated" else "reasoning unsupported"
            return _FakeResp([
                {"id": f"gen-partial-{len(calls)}", "choices": [{"delta": {"content": reply[:30]}}]},
                {"error": {"code": 400, "message": detail + " private provider detail"}},
            ])
        assert not path.exists()
        return _FakeResp([
            {"choices": [{"delta": {"content": reply}, "finish_reason": "stop"}]},
            _usage_chunk(cost=0.003),
        ])

    monkeypatch.setattr(gateway.requests, "post", post)
    client = gateway.CappedOpenRouterClient(Settings(
        api_key="luna-fixture", deepseek_api_key="deepseek-fixture",
        model=str(DESIGN_PROFILES["luna"]["model"]), design_profile="luna",
        provider_order=["openai"], provider_fallback_profile="deepseek",
        ledger_path=tmp_path / "ledger.db",
    ))
    r = drive_stage(
        client, "intent", "a USB-powered LED", path, tmp_path,
        max_retries=0 if case == "stage_budget" else 2,
        progress=events.append, meta_ctx={"run_id": run_id},
    )
    switched = case in {"recovers", "repeat"}
    committed = case == "recovers"
    assert r["commit_ok"] is committed
    assert r["drafts"] == len(calls) == 1 + switched
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[0]["provider"]["require_parameters"] is True
    assert "reasoning" not in calls[0]
    assert ("intent" in json.loads(path.read_text())) is committed
    if switched:
        assert calls[1]["messages"] == calls[0]["messages"]
        assert calls[1]["model"] == DESIGN_PROFILES["deepseek"]["model"]
        assert calls[1]["thinking"] == {"type": "disabled"}
    assert [ev["reason"] for ev in events if ev["kind"] == "provider_fallback"] == (
        ["unsupported_reasoning"] if switched else []
    )
    rows = load_stage_attempts(client.guard.path)
    assert rows[0]["http_status"] == 200 and rows[0]["stream_error_code"] == 400
    assert rows[0]["request_id"] == "gen-partial-1" and rows[0]["reasoning_mode"] == "omitted"
    assert rows[0]["error_code"] == (None if case == "unrelated" else "unsupported_reasoning")
    with sqlite3.connect(client.guard.path) as conn:
        assert conn.execute(
            "SELECT failure_detail FROM stage_attempts WHERE request_id = 'gen-partial-1'"
        ).fetchone() == (None,)
    if switched:
        assert rows[1]["fallback_reason"] == "unsupported_reasoning"
    assert r["uncertain_exposure_usd"] > 0 and rows[0]["cost_usd"] is None
    assert client.guard.spent_for_run(run_id) == pytest.approx(0.003 if committed else 0)
