"""Cost-safety + telemetry tests for the capped OpenRouter client and the spend
report. Network is mocked (a fake SSE stream), so nothing here spends tokens.

Covers the changes that cut web-KiCraft LLM cost:
- the OpenRouter `provider` routing block (allowlist + price cap) is built from
  settings and sent on every call,
- the prompt-cache breakpoint is applied to the system prompt (and gated by the
  setting),
- internal `_meta*` control keys never leak into the request body,
- the real billed cost + cached-token count + resolved provider are recorded as
  structured meta, which the web-cost-report then attributes per run/stage,
- normal and recovery calls honor explicit stage output ceilings without
  relaxing the project's monetary budget.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import requests

from kicraft.server import client as client_mod
from kicraft.server.client import CappedOpenRouterClient, _StreamingCollectionGuard
from kicraft.server.config import (
    CollectionBound,
    DESIGN_PROFILES,
    STAGE_COLLECTION_BOUNDS,
    Settings,
)
from kicraft.cli.model_preflight import preflight_role
from kicraft.server.session import run_session
from kicraft.server.spend_guard import SpendGuard
from kicraft.server.stage_meter import StageMeter
from kicraft.cli import web_cost_report


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (requests.exceptions.HTTPError("429 Too Many Requests"), "provider_rate_limited"),
        (requests.exceptions.HTTPError("500 Upstream"), "provider_upstream_5xx"),
        (requests.exceptions.HTTPError("401 Unauthorized"), "provider_auth"),
        (
            requests.exceptions.HTTPError("400 response_format unsupported"),
            "provider_response_format_rejected",
        ),
        (requests.exceptions.Timeout("timed out"), "transport_timeout"),
        (
            requests.exceptions.ChunkedEncodingError("stream interrupted"),
            "transport_stream_interrupted",
        ),
    ],
)
def test_provider_failures_have_stable_detailed_kinds(exc, kind):
    facts = client_mod.classify_provider_exception(exc)
    assert facts["failure_kind"] == kind
    assert not ({"messages", "payload", "response_body"} & facts.keys())


@pytest.mark.parametrize(("message", "kind"), [
    ("maximum context length exceeded", "provider_context_limit"),
    ("response_format unsupported", "provider_response_format_rejected"),
    ("reasoning parameter unsupported", "provider_capability_rejected"),
    ("other rejection", "provider_request_rejected"),
])
def test_provider_error_body_is_classified_but_never_returned(message, kind):
    response = requests.Response()
    response.status_code = 400
    response._content = json.dumps({"error": {"message": message, "code": "secret-key"}}).encode()
    response.headers["x-request-id"] = "req-123"
    facts = client_mod.classify_provider_exception(
        requests.exceptions.HTTPError("400 Bad Request", response=response)
    )
    assert facts["failure_kind"] == kind
    assert facts["request_id"] == "req-123"
    assert "secret-key" not in json.dumps(facts)
    assert message not in json.dumps(facts)


@pytest.mark.parametrize(("message", "kind", "code"), [
    ("Invalid schema: required must include every property; additionalProperties must be false",
     "provider_capability_rejected", "invalid_schema"),
    ("maximum context length exceeded", "provider_context_limit", "context_length_exceeded"),
    ("responseFormat unsupported", "provider_response_format_rejected", "unsupported_response_format"),
    ("tools unsupported", "provider_capability_rejected", "unsupported_tool"),
    ("reasoning unsupported", "provider_capability_rejected", "unsupported_reasoning"),
])
def test_rejection_reason_allowlist_does_not_expose_provider_content(message, kind, code):
    response = requests.Response()
    response.status_code = 400
    response.headers["x-request-id"] = "req-safe"
    response._content = json.dumps({"error": {"message": message + " SECRET", "code": "SECRET"}}).encode()
    facts = client_mod.classify_provider_exception(
        requests.HTTPError("400", response=response)
    )
    assert facts == {
        "failure_kind": kind, "http_status": 400, "error_code": code, "request_id": "req-safe"
    }
    assert "SECRET" not in json.dumps(facts)


# ---- fakes ----------------------------------------------------------------


class _FakeResp:
    """A minimal stand-in for requests' streaming Response (context manager)."""

    def __init__(self, chunks, status_code=200, reason="OK"):
        self._lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
        self.status_code = status_code
        self.reason = reason
        self.closed = False
        self.lines_read = 0
        self._kicraft_reservation = "synthetic-response"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} {self.reason}", response=self)

    def close(self):
        self.closed = True

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            self.lines_read += 1
            yield line

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


class _RecordingGuard:
    def __init__(self):
        self.records = []
        self.preflights = []
        self.uncertain = []

    def reserve(self, call_ceiling_usd=0.0, run_id=None):
        self.preflights.append((call_ceiling_usd, run_id))
        return f"reservation-{len(self.preflights)}"

    def mark_uncertain(self, reservation, minimum_usd=0.0):
        self.uncertain.append((reservation, minimum_usd))

    def settle_reservation(self, reservation, model, intok, outtok, cost, meta=""):
        self.record(model, intok, outtok, cost, meta=meta)

    def record(self, model, intok, outtok, cost, meta=""):
        self.records.append(
            {"model": model, "in": intok, "out": outtok, "cost": cost, "meta": meta}
        )

    def status(self):
        return {"spent_total_usd": 0.0}


def _usage_chunk(cached=0, cost=0.001, intok=1000, outtok=50):
    return {
        "provider": "DeepSeek",
        "usage": {
            "prompt_tokens": intok,
            "completion_tokens": outtok,
            "cost": cost,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


def test_guard_without_reservation_protocol_cannot_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: calls.append(1))
    guard = types.SimpleNamespace(preflight=lambda *a, **kw: None)
    with pytest.raises(TypeError, match="reservation guard protocol"):
        CappedOpenRouterClient(Settings(api_key="k"), guard=guard)
    assert calls == []

@pytest.mark.parametrize("headers,expected", [
    ({}, "gen-abc123"),
    ({"x-request-id": "req-header"}, "req-header"),
])
@pytest.mark.parametrize("bounded", [False, True])
def test_stream_preserves_generation_id_without_request_header(monkeypatch, headers, expected, bounded):
    content = '{"parts":[{},{}]}' if bounded else '{"ok":true}'
    response = _FakeResp([
        {"id": "gen-abc123", "choices": [{"delta": {"content": content}, "finish_reason": "stop"}]},
        _usage_chunk(),
    ])
    response.headers = headers
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    body = {"messages": [{"role": "user", "content": "hello"}]}
    if bounded:
        body["_collection_bounds"] = (CollectionBound(field="parts", total=1),)
    message, _ = client._stream(body)
    assert message["request_id"] == expected
    if bounded:
        assert message["finish_reason"] == "collection_limit"
        assert response.lines_read == 1


def test_interrupted_stream_preserves_generation_id(monkeypatch):
    response = _FakeResp([
        {"id": "gen-interrupted", "choices": [{"delta": {"content": "partial"}}]},
        {"error": {"code": 429, "message": "private body"}},
    ])
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    client = CappedOpenRouterClient(Settings(api_key="k", llm_max_retries=0), guard=_RecordingGuard())
    with pytest.raises(requests.exceptions.HTTPError) as error:
        client._stream({"messages": [{"role": "user", "content": "hello"}]})
    facts = client_mod.classify_provider_exception(error.value)
    assert facts["request_id"] == "gen-interrupted"
    assert facts["http_status"] == 200
    assert facts["stream_error_code"] == 429
    assert facts["failure_kind"] == "provider_rate_limited"
    assert "private body" not in str(facts)


def test_missing_usage_retains_uncertain_completion_exposure(monkeypatch):
    monkeypatch.setattr(
        client_mod.requests,
        "post",
        lambda *args, **kwargs: _FakeResp(
            [{"choices": [{"delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]}]
        ),
    )
    guard = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=guard)
    message, cost = client._stream({"messages": [{"role": "user", "content": "hello"}]})
    assert message["content"] == '{"ok":true}'
    assert cost > 0
    assert not guard.records
    assert len(guard.uncertain) == 1
    assert guard.uncertain[0][1] == cost


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_stream_retains_exposure_before_propagating(monkeypatch, cancel):
    chunks = [{"choices": [{"delta": {"content": "partial answer"}}]}]
    if not cancel:
        chunks.append({"error": {"code": 429, "message": "rate limited"}})
    monkeypatch.setattr(
        client_mod.requests, "post", lambda *args, **kwargs: _FakeResp(chunks)
    )
    guard = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=guard)

    def on_delta(_delta):
        if cancel:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError if cancel else requests.exceptions.HTTPError):
        client._stream({"messages": [{"role": "user", "content": "hello"}]}, on_delta)
    assert not guard.records
    assert len(guard.uncertain) == 1
    assert guard.uncertain[0][1] > 0


@pytest.mark.parametrize("interrupted", [False, True])
def test_missing_receipt_retains_real_budget_exposure(tmp_path, monkeypatch, interrupted):
    settings = Settings(
        api_key="k", ledger_path=tmp_path / "ledger.db", llm_max_retries=0,
        max_price_prompt=1.0, max_price_completion=1.0, max_tokens_per_call=100,
    )
    guard = SpendGuard(settings)
    chunks = [{"choices": [{"delta": {"content": '{"ok":true}'}}]}]
    if interrupted:
        chunks.append({"error": {"code": 429, "message": "rate limited"}})
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: _FakeResp(chunks))
    client = CappedOpenRouterClient(settings, guard=guard)
    if interrupted:
        with pytest.raises(requests.exceptions.HTTPError):
            client._stream({"messages": [{"role": "user", "content": "hello"}]})
    else:
        client._stream({"messages": [{"role": "user", "content": "hello"}]})
    assert guard.spent_total() == 0
    assert guard.status()["uncertain_exposure_usd"] > 0
    assert guard.status()["reserved_exposure_usd"] == 0


def test_callback_cancellation_retains_real_budget_exposure(tmp_path, monkeypatch):
    settings = Settings(api_key="k", ledger_path=tmp_path / "ledger.db", llm_max_retries=0)
    guard = SpendGuard(settings)
    monkeypatch.setattr(
        client_mod.requests, "post",
        lambda *a, **kw: _FakeResp([{"choices": [{"delta": {"content": "partial"}}]}]),
    )

    def cancel(_delta):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        CappedOpenRouterClient(settings, guard=guard)._stream(
            {"messages": [{"role": "user", "content": "hello"}]}, cancel
        )
    assert guard.spent_total() == 0
    assert guard.status()["uncertain_exposure_usd"] > 0
    assert guard.status()["reserved_exposure_usd"] == 0


def test_malformed_usage_is_retained_as_uncertain_not_free(tmp_path, monkeypatch):
    settings = Settings(api_key="k", ledger_path=tmp_path / "ledger.db", llm_max_retries=0)
    guard = SpendGuard(settings)
    monkeypatch.setattr(
        client_mod.requests,
        "post",
        lambda *a, **kw: _FakeResp([
            {"choices": [{"delta": {"content": "{}"}}]},
            {"usage": {"prompt_tokens": "bad", "completion_tokens": -1,
                       "prompt_tokens_details": [], "cost": "bad"}},
        ]),
    )
    message, _cost = CappedOpenRouterClient(settings, guard=guard)._stream(
        {"messages": [{"role": "user", "content": "hello"}]}
    )
    assert message["content"] == "{}"
    assert guard.spent_total() == 0
    assert guard.status()["uncertain_exposure_usd"] > 0


def test_call_ceiling_accounts_for_tool_schema():
    settings = Settings(api_key="k", max_price_prompt=1.0, max_price_completion=1.0)
    client = CappedOpenRouterClient(settings, guard=_RecordingGuard())
    base = {"model": settings.model, "messages": [], "max_tokens": 1}
    with_tool = {**base, "tools": [{"description": "x" * 10000}]}
    assert client._configured_call_ceiling_usd(with_tool, None) > (
        client._configured_call_ceiling_usd(base, None) + 0.009
    )


# ---- provider block + cache control (pure) --------------------------------


def test_design_profile_clone_reuses_guard_and_changes_only_route():
    guard = _RecordingGuard()
    settings = Settings(
        api_key="k",
        design_profile="deepseek",
        escalation_profile="luna",
        request_timeout_s=17,
    )
    original = CappedOpenRouterClient(settings, guard=guard)
    escalated = original.with_design_profile("luna")
    profile = DESIGN_PROFILES["luna"]
    assert escalated is not original
    assert escalated.guard is guard
    assert escalated.s.model == profile["model"]
    assert escalated.s.provider_order == profile["provider_order"]
    assert escalated.s.max_price_prompt == profile["max_price_prompt"]
    assert escalated.s.max_price_completion == profile["max_price_completion"]
    assert escalated.s.request_timeout_s == 17
    assert original.s.design_profile == "deepseek"


def test_provider_block_omits_zero_price_cap():
    s = Settings(api_key="k", max_price_prompt=0.0, max_price_completion=0.0)
    pb = CappedOpenRouterClient(s, guard=_RecordingGuard())._provider_block()
    assert "max_price" not in pb


def test_apply_cache_control_marks_system_and_is_idempotent():
    msgs = [{"role": "system", "content": "BIG STABLE PREFIX"}, {"role": "user", "content": "hi"}]
    CappedOpenRouterClient._apply_cache_control(msgs)
    blk = msgs[0]["content"]
    assert isinstance(blk, list) and blk[0]["cache_control"] == {"type": "ephemeral"}
    assert blk[0]["text"] == "BIG STABLE PREFIX"
    CappedOpenRouterClient._apply_cache_control(msgs)  # second pass
    assert len(msgs[0]["content"]) == 1  # not double-wrapped
    assert msgs[1]["content"] == "hi"  # user untouched


# ---- _stream: payload shape + structured recording ------------------------


def test_stream_sends_provider_block_and_records_structured_meta(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        captured["payload"] = json
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(cached=800),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    settings = Settings(
        api_key="k", provider_order=["test-provider"], provider_allow_fallbacks=False,
        max_price_prompt=0.17, max_price_completion=0.41, enable_prompt_cache=True,
    )
    c = CappedOpenRouterClient(settings, guard=_RecordingGuard())
    msg, cost = c._stream(
        {
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "hi"},
            ],
            "_meta": "tools",
            "_meta_ctx": {"run_id": "r1", "stage": "bom", "attempt": 0},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema_v1",
                    "strict": True,
                    "schema": {"type": "object"},
                },
            },
        }
    )
    p = captured["payload"]
    assert p["provider"]["order"] == ["test-provider"]
    assert p["provider"]["allow_fallbacks"] is False
    assert p["provider"]["max_price"] == {"prompt": 0.17, "completion": 0.41}
    assert p["provider"]["require_parameters"] is True
    assert "_meta" not in p and "_meta_ctx" not in p  # control keys stripped
    assert isinstance(p["messages"][0]["content"], list)  # cache breakpoint applied
    assert p["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    rec = c.guard.records[-1]
    assert cost == 0.001
    assert rec["meta"]["run_id"] == "r1" and rec["meta"]["stage"] == "bom"
    assert rec["meta"]["cached_tokens"] == 800
    assert rec["meta"]["provider"] == "DeepSeek"
    assert rec["meta"]["finish_reason"] == "stop"
    assert rec["meta"]["phase"] == "tools"
    assert rec["meta"]["response_policy_name"] == "test_schema_v1"


def test_stream_cache_control_gated_off(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        fake_post.payload = json
        return _FakeResp(
            [{"choices": [{"finish_reason": "stop", "delta": {"content": "{}"}}]}, _usage_chunk()]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    s = Settings(api_key="k", enable_prompt_cache=False)
    CappedOpenRouterClient(s, guard=_RecordingGuard())._stream(
        {"messages": [{"role": "system", "content": "SYS"}]}
    )
    assert fake_post.payload["messages"][0]["content"] == "SYS"  # left as a plain string


# ---- transient-failure retry (D5) -----------------------------------------


def _ok_chunks():
    return [
        {"choices": [{"delta": {"content": "{}"}}]},
        {"choices": [{"finish_reason": "stop", "delta": {}}]},
        _usage_chunk(),
    ]


def test_open_stream_retries_transient_5xx_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        calls["n"] += 1
        if calls["n"] <= 2:  # two 503s, then a good stream
            return _FakeResp([], status_code=503, reason="Service Unavailable")
        return _FakeResp(_ok_chunks())

    sleeps = []
    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))
    s = Settings(api_key="k", llm_max_retries=3, llm_retry_backoff_s=0.5)
    guard = _RecordingGuard()
    recorded = []
    guard.record_stage_attempt = lambda **row: recorded.append(row)
    c = CappedOpenRouterClient(s, guard=guard)
    msg, cost = c._stream({
        "messages": [{"role": "user", "content": "hi"}],
        "_meta_ctx": {"run_id": "run", "stage": "intent", "attempt": 1, "call_mode": "normal"},
    })
    assert calls["n"] == 3  # 2 failures + 1 success
    assert sleeps == [0.5, 1.0]  # exponential backoff between attempts
    assert cost == 0.001
    assert len(recorded) == 2
    assert all((row["stage"], row["attempt"], row["call_mode"], row["http_status"]) ==
               ("intent", 1, "normal", 503) for row in recorded)


def test_architecture_transport_does_not_make_hidden_retry(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return _FakeResp([], status_code=503, reason="Service Unavailable")

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    client = CappedOpenRouterClient(
        Settings(api_key="k", llm_max_retries=3), guard=_RecordingGuard()
    )
    with pytest.raises(requests.exceptions.HTTPError):
        client._stream({
            "messages": [{"role": "user", "content": "hi"}],
            "_meta_ctx": {"stage": "architecture"},
        })
    assert len(calls) == 1


def test_open_stream_retries_connection_error(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.ConnectionError("reset by peer")
        return _FakeResp(_ok_chunks())

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    s = Settings(api_key="k", llm_max_retries=2)
    c = CappedOpenRouterClient(s, guard=_RecordingGuard())
    c._stream({"messages": [{"role": "user", "content": "hi"}]})
    assert calls["n"] == 2


def test_open_stream_does_not_retry_4xx(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        calls["n"] += 1
        return _FakeResp([], status_code=400, reason="Bad Request")

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    s = Settings(api_key="k", llm_max_retries=3)
    c = CappedOpenRouterClient(s, guard=_RecordingGuard())
    with pytest.raises(requests.exceptions.HTTPError):
        c._stream({"messages": [{"role": "user", "content": "hi"}]})
    assert calls["n"] == 1  # client error: no retry


def test_open_stream_returns_429_to_top_level_without_retry(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        calls["n"] += 1
        return _FakeResp([], status_code=429, reason="Too Many Requests")

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: pytest.fail("unexpected sleep"))
    client = CappedOpenRouterClient(
        Settings(api_key="k", llm_max_retries=3),
        guard=_RecordingGuard(),
    )
    with pytest.raises(requests.exceptions.HTTPError):
        client._stream({"messages": [{"role": "user", "content": "hi"}]})
    assert calls["n"] == 1


def test_open_stream_raises_after_exhausting_retries(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        calls["n"] += 1
        return _FakeResp([], status_code=503, reason="Service Unavailable")

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    s = Settings(api_key="k", llm_max_retries=2)
    c = CappedOpenRouterClient(s, guard=_RecordingGuard())
    with pytest.raises(requests.exceptions.HTTPError):
        c._stream({"messages": [{"role": "user", "content": "hi"}]})
    assert calls["n"] == 3  # 1 initial + 2 retries, then give up


def test_stream_preflight_reserves_configured_call_ceiling_and_run(monkeypatch):
    monkeypatch.setattr(
        client_mod.requests,
        "post",
        lambda *a, **k: _FakeResp(
            [
                {"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
                _usage_chunk(cost=0.001),
            ]
        ),
    )
    settings = Settings(
        api_key="k",
        llm_max_retries=0,
        max_tokens_per_call=1_000,
        max_price_prompt=1.0,
        max_price_completion=2.0,
    )
    guard = _RecordingGuard()
    CappedOpenRouterClient(settings, guard=guard)._stream(
        {
            "messages": [{"role": "user", "content": "reserve this call"}],
            "_meta_ctx": {"run_id": "p7-run"},
        }
    )
    [(reserved, run_id)] = guard.preflights
    assert run_id == "p7-run"
    assert 0.002 < reserved < 0.003


# ---- design temperature (D3) ----------------------------------------------


def test_design_temperature_is_configurable():
    from kicraft.server.stage_runtime import _design_temperature

    c2 = CappedOpenRouterClient(
        Settings(api_key="k", design_temperature=0.3), guard=_RecordingGuard()
    )
    assert _design_temperature(c2) == 0.3



# ---- spend ledger: structured meta round-trips ----------------------------


def test_spend_guard_serializes_dict_meta(tmp_path):
    s = Settings(
        api_key="k",
        ledger_path=tmp_path / "ledger.db",
        daily_usd_ceiling=100,
        total_usd_ceiling=100,
    )
    g = SpendGuard(s)
    g.record(
        "deepseek/deepseek-v4-flash",
        1000,
        50,
        0.001,
        meta={"run_id": "r1", "stage": "bom", "cached_tokens": 800},
    )
    g.record("deepseek/deepseek-v4-flash", 10, 5, 0.0, meta="legacy-tag")  # bare string still ok
    import sqlite3

    rows = (
        sqlite3.connect(str(s.ledger_path)).execute("SELECT meta FROM spend ORDER BY id").fetchall()
    )
    assert json.loads(rows[0][0])["run_id"] == "r1"  # dict -> JSON
    assert rows[1][0] == "legacy-tag"  # str -> verbatim


# ---- web cost report: attribution + cache + spikes ------------------------


def test_web_cost_report_attributes_and_flags(tmp_path):
    s = Settings(
        api_key="k",
        ledger_path=tmp_path / "ledger.db",
        daily_usd_ceiling=100,
        total_usd_ceiling=100,
    )
    g = SpendGuard(s)
    # one normal cached call, one routing spike (huge $/Mtok, tiny output)
    g.record(
        "m",
        1000,
        50,
        0.0001,
        meta={"run_id": "r1", "stage": "bom", "cached_tokens": 900, "provider": "DeepSeek"},
    )
    g.record(
        "m",
        1000,
        20,
        0.002,
        meta={"run_id": "r1", "stage": "bom", "cached_tokens": 0, "provider": "Expensive"},
    )

    rows = web_cost_report.load_rows(str(s.ledger_path))
    summary = web_cost_report.summarize(rows, spike_threshold=0.50)
    assert summary["total"]["calls"] == 2
    assert summary["total"]["spikes"] == 1  # the $2/Mtok call
    assert "r1" in summary["runs"]
    # cache hit-rate = cached/input over the run = 900 / 2000 = 45%
    run = summary["runs"]["r1"]
    assert round(run["cached"] / run["input"] * 100) == 45
    assert "bom" in summary["run_stage"]["r1"]
    # report renders without error
    assert "cache hit-rate" in web_cost_report.format_report(summary, by="stage")


def test_web_cost_report_legacy_rows_cluster_by_time(tmp_path):
    s = Settings(
        api_key="k",
        ledger_path=tmp_path / "ledger.db",
        daily_usd_ceiling=100,
        total_usd_ceiling=100,
    )
    g = SpendGuard(s)
    g.record("m", 100, 10, 0.0001, meta="tools")  # legacy bare-string rows
    g.record("m", 100, 10, 0.0001, meta="tools")
    rows = web_cost_report.load_rows(str(s.ledger_path))
    summary = web_cost_report.summarize(rows)
    assert summary["total"]["calls"] == 2
    assert all(r.startswith("legacy#") for r in summary["runs"])  # no run_id -> legacy cluster


# ---- truncation-aware retry (stage driver) --------------------------------


class _TruncThenOkClient:
    """First reply is truncated at the output cap; second is a valid intent slot.
    Records the max_tokens and reasoning policy it was asked for on each call."""

    def __init__(self, ok_reply):
        self.max_tokens_seen = []
        self.reasoning_seen = []
        self._ok = ok_reply
        self._n = 0

        class _G:
            def status(self_inner):
                return {
                    "spent_total_usd": 0.0,
                    "daily_remaining_usd": 5.0,
                    "daily_ceiling_usd": 5.0,
                }

        self.guard = _G()

    def chat(
        self,
        messages,
        max_tokens=4096,
        temperature=0.2,
        progress=None,
        meta_ctx=None,
        reasoning=None,
        reasoning_guard=None,
        collection_bounds=(),
        response_format=None,
    ):
        self.max_tokens_seen.append(max_tokens)
        self.reasoning_seen.append(reasoning)
        self._n += 1
        if self._n == 1:
            return {
                "text": '{ "goal": "x", truncated',
                "cost_usd": 0.0,
                "reasoning": "",
                "finish_reason": "length",
            }
        return {"text": self._ok, "cost_usd": 0.0, "reasoning": "", "finish_reason": "stop"}


def test_truncated_reply_triggers_one_fixed_cap_serialization_call(tmp_path):
    ok = json.dumps(
        {
            "goal": "a USB-powered LED",
            "constraints": [],
            "named_parts": [],
            "inferred_expertise": "intermediate",
            "assumptions": [],
            "project_stem": "USB_LED",
        }
    )
    client = _TruncThenOkClient(ok)
    res = run_session(tmp_path, "a USB-powered LED", ["intent"], client=client)
    assert res["status"] == "ok"  # recovered, committed
    assert len(client.max_tokens_seen) == 2
    # the serialization retry uses the policy's FIXED cap (never the old
    # cap-doubling) and disables reasoning
    assert client.max_tokens_seen[1] == 8192
    assert client.max_tokens_seen[1] > client.max_tokens_seen[0]  # still more headroom
    assert client.reasoning_seen[1] == {"enabled": False}


# ---- completion metadata flows through chat / tool rounds / forced final ----


@pytest.mark.parametrize(("model", "requested", "sent"), [
    ("openai/gpt-6-luna", {"enabled": False}, None),
    ("openai/gpt-6-luna", {"effort": "low"}, {"effort": "low"}),
    ("other/model", {"enabled": False}, {"enabled": False}),
])
def test_stream_records_cap_and_reasoning_policy_in_ledger_meta(monkeypatch, model, requested, sent):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        captured["payload"] = json
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(cached=800),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k", model=model), guard=_RecordingGuard())
    c.chat([{"role": "user", "content": "hi"}], max_tokens=8192, reasoning=requested)
    rec = c.guard.records[-1]
    assert rec["meta"]["max_tokens"] == 8192
    assert rec["meta"]["reasoning_policy"] == sent
    if sent is None:
        assert "reasoning" not in captured["payload"]
    else:
        assert captured["payload"]["reasoning"] == sent
    assert rec["meta"]["content_chars"] == len('{"x":1}')
    # the payload carries the control keys only, never _meta/_meta_ctx
    assert "_meta" not in captured["payload"] and "_meta_ctx" not in captured["payload"]


@pytest.mark.parametrize("stage,expected", [
    ("intent", None), ("architecture", {"effort": "none"}),
    ("bom", {"effort": "none"}), ("wiring", {"effort": "none"}),
])
def test_luna_preserves_architecture_output_allowance(monkeypatch, stage, expected):
    captured = {}

    def endpoint(url, *, json, **kwargs):
        captured.update(json)
        return _FakeResp([
            {"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
            _usage_chunk(cost=0.001),
        ])

    monkeypatch.setattr(client_mod.requests, "post", endpoint)
    client = CappedOpenRouterClient(Settings(api_key="k", model="openai/gpt-6-luna"), guard=_RecordingGuard())
    client.chat([{"role": "user", "content": "design"}], max_tokens=4096,
                meta_ctx={"stage": stage}, reasoning={"enabled": False})
    assert captured.get("reasoning") == expected
    assert captured["max_tokens"] == 4096
    assert client.guard.records[-1]["meta"]["reasoning_policy"] == expected


def test_chat_returns_completion_telemetry(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(cached=800),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    r = c.chat([{"role": "user", "content": "hi"}], max_tokens=4096, reasoning={"max_tokens": 2048})
    assert r["provider"] == "DeepSeek"
    assert r["usage"]["prompt_tokens"] == 1000
    assert r["usage"]["completion_tokens"] == 50
    assert r["max_tokens"] == 4096
    assert r["reasoning_policy"] == {"max_tokens": 2048}
    assert r["content_chars"] == len('{"x":1}')
    assert r["finish_reason"] == "stop"


def test_chat_with_tools_rounds_carry_telemetry(monkeypatch):
    client = CappedOpenRouterClient(
        settings=types.SimpleNamespace(), guard=_RecordingGuard()
    )

    def fake_stream(body, on_delta=None):
        return (
            {
                "role": "assistant",
                "content": '{"ok": true}',
                "finish_reason": "stop",
                "provider": "DeepSeek",
                "usage": {"prompt_tokens": 5},
                "requested_max_tokens": body.get("max_tokens"),
                "reasoning_policy": body.get("reasoning"),
            },
            0.0,
        )

    monkeypatch.setattr(client, "_stream", fake_stream)
    r = client.chat_with_tools(
        [{"role": "user", "content": "go"}],
        tools=[],
        executor=lambda n, a: "ok",
        max_rounds=1,
        max_tokens=16384,
        reasoning={"enabled": False},
    )
    assert r["provider"] == "DeepSeek"
    assert r["usage"] == {"prompt_tokens": 5}
    assert r["max_tokens"] == 16384
    assert r["reasoning_policy"] == {"enabled": False}
    assert r["finish_reason"] == "stop"


def test_tool_capable_first_response_is_schema_bound_and_can_finish_directly(monkeypatch):
    client = CappedOpenRouterClient(
        settings=types.SimpleNamespace(), guard=_RecordingGuard()
    )
    calls = []

    def fake_stream(body, on_delta=None):
        calls.append(body)
        return (
            {
                "role": "assistant",
                "content": '{"groups": []}',
                "finish_reason": "stop",
            },
            0.0,
        )

    monkeypatch.setattr(client, "_stream", fake_stream)
    response_format = {"type": "json_schema", "json_schema": {"name": "bom"}}
    result = client.chat_with_tools(
        [{"role": "user", "content": "go"}],
        tools=[],
        executor=lambda n, a: "ok",
        max_rounds=2,
        response_format=response_format,
    )

    assert result["rounds"] == 1
    assert calls[0]["tool_choice"] == "auto"
    assert calls[0]["response_format"] is response_format


def test_chat_with_tools_forced_final_carries_telemetry(monkeypatch):
    client = CappedOpenRouterClient(
        settings=types.SimpleNamespace(), guard=_RecordingGuard()
    )

    def fake_stream(body, on_delta=None):
        return (
            {
                "role": "assistant",
                "content": None,
                "finish_reason": "tool_calls",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "list_parts", "arguments": "{}"},
                    }
                ],
                "requested_max_tokens": body.get("max_tokens"),
                "reasoning_policy": body.get("reasoning"),
            },
            0.0,
        )

    monkeypatch.setattr(client, "_stream", fake_stream)
    r = client.chat_with_tools(
        [{"role": "user", "content": "go"}],
        tools=[],
        executor=lambda n, a: "ok",
        max_rounds=1,
        max_tokens=16384,
        reasoning=None,
    )
    assert r.get("forced_final") is True  # budget exhausted -> cold final
    assert r["max_tokens"] == 16384  # the final round still carries the cap
    assert r["reasoning_policy"] is None
    assert r["finish_reason"] == "tool_calls"


# ---- ERC-recovery offender parsing (web) ----------------------------------


def _write_synth_check(tmp_path, checks):
    (tmp_path / ".kicraft").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".kicraft" / "synthesis_check.json").write_text(
        json.dumps({"status": "failed", "checks": checks}), encoding="utf-8"
    )


def test_erc_offenders_returns_failed_erc_errors(tmp_path):
    from kicraft.server.web import _erc_offenders

    _write_synth_check(
        tmp_path,
        [
            {"name": "9.2 footprints non-empty", "ok": True, "offenders": []},
            {
                "name": "9.12 ERC",
                "ok": False,
                "offenders": ["root: Pin U1.3 not connected", "MCU: conflicting outputs"],
            },
        ],
    )
    assert _erc_offenders(tmp_path) == ["root: Pin U1.3 not connected", "MCU: conflicting outputs"]


def test_erc_offenders_empty_when_erc_clean(tmp_path):
    from kicraft.server.web import _erc_offenders

    _write_synth_check(tmp_path, [{"name": "9.12 ERC", "ok": True, "offenders": []}])
    assert _erc_offenders(tmp_path) == []  # nothing to recover
    assert _erc_offenders(tmp_path / "nope") == []  # missing file -> []


# ---- UTF-8 SSE decoding regression (KC-U2VAA8 "12 ÂµF" mojibake) -----------


class _ByteStreamResp:
    """Fake streaming Response that decodes exactly like ``requests``:
    ``iter_lines(decode_unicode=True)`` uses ``self.encoding``, which requests
    defaults to ISO-8859-1 for a ``text/event-stream`` body with no charset --
    the bug that turned a UTF-8 ``µ`` (0xC2 0xB5) into ``Âµ``."""

    def __init__(self, chunks, status_code=200, reason="OK"):
        lines = [f"data: {json.dumps(c, ensure_ascii=False)}" for c in chunks]
        lines.append("data: [DONE]")
        self._raw = [ln.encode("utf-8") for ln in lines]
        self.status_code = status_code
        self.reason = reason
        self.headers = {"content-type": "text/event-stream"}
        self.encoding = "ISO-8859-1"  # requests' buggy default for text/* w/o charset

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} {self.reason}", response=self)

    def close(self):
        pass

    def iter_lines(self, decode_unicode=True):
        for b in self._raw:
            yield b.decode(self.encoding) if decode_unicode else b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_open_stream_pins_utf8_and_avoids_mojibake(monkeypatch):
    # The BOM value "12 µF" arrived over the SSE stream as bytes; without the
    # encoding pin, requests decoded them as Latin-1 -> "12 ÂµF" landed in
    # state.json. _open_stream must set resp.encoding = "utf-8".
    chunks = [
        {"choices": [{"delta": {"content": "value: 12 µF, 4.7 kΩ, 10 °C"}}]},
        {"choices": [{"finish_reason": "stop", "delta": {}}]},
        _usage_chunk(),
    ]
    holder = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        r = _ByteStreamResp(chunks)
        holder["resp"] = r
        return r

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, _cost = c._stream({"messages": [{"role": "user", "content": "hi"}]})

    assert holder["resp"].encoding == "utf-8"  # _open_stream pinned it
    assert "12 µF" in msg["content"]  # decoded on the wire bytes
    assert "4.7 kΩ" in msg["content"]
    assert "10 °C" in msg["content"]
    assert "Â" not in msg["content"]  # no double-encoding


# ---- _stream: mid-stream disconnect retry (2026-07-19 review §4.1) --------


class _BrokenMidStreamResp(_FakeResp):
    """Streams a couple of deltas, then dies like board 625's
    "Connection broken: InvalidChunkLength" ChunkedEncodingError."""

    def iter_lines(self, decode_unicode=True):
        yield self._lines[0]
        raise requests.exceptions.ChunkedEncodingError(
            "Connection broken: InvalidChunkLength(got length b'', 0 bytes read)"
        )


def test_stream_retries_mid_stream_disconnect(monkeypatch):
    s = Settings(api_key="k", llm_max_retries=2, llm_retry_backoff_s=0.0)
    guard = _RecordingGuard()
    c = CappedOpenRouterClient(s, guard=guard)
    good_chunks = [
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        _usage_chunk(),
    ]
    attempts = []

    def _fake_open(payload, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return _BrokenMidStreamResp([{"choices": [{"delta": {"content": "par"}}]}])
        return _FakeResp(good_chunks)

    monkeypatch.setattr(c, "_open_stream", _fake_open)
    draft = ""

    def progress(event):
        nonlocal draft
        if event["kind"] == "answer_start":
            draft = ""
        elif event["kind"] == "answer_delta":
            draft += event["text"]

    on_delta = c._delta_progress(progress)
    msg, cost = c._stream(
        {"messages": [{"role": "user", "content": "x"}]}, on_delta=on_delta
    )
    assert len(attempts) == 2
    # The partial "par" from the aborted attempt was discarded, not prepended.
    assert msg["content"] == "hello"
    assert msg["finish_reason"] == "stop"
    assert cost > 0.0
    assert draft == msg["content"]
    # Tool rounds reuse the same callback. A subsequent completion replaces the
    # prior response just as a transport retry replaces its discarded prefix.
    final, _ = c._stream(
        {"messages": [{"role": "user", "content": "final"}]}, on_delta=on_delta
    )
    assert draft == final["content"]


def test_stream_gives_up_after_max_retries(monkeypatch):
    s = Settings(api_key="k", llm_max_retries=1, llm_retry_backoff_s=0.0)
    c = CappedOpenRouterClient(s, guard=_RecordingGuard())
    monkeypatch.setattr(
        c,
        "_open_stream",
        lambda payload, **kwargs: _BrokenMidStreamResp(
            [{"choices": [{"delta": {"content": "par"}}]}]
        ),
    )
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        c._stream({"messages": [{"role": "user", "content": "x"}]})


def test_stream_returns_in_band_429_to_top_level_without_retry(monkeypatch):
    settings = Settings(api_key="k", llm_max_retries=1, llm_retry_backoff_s=0.0)
    guard = _RecordingGuard()
    client = CappedOpenRouterClient(settings, guard=guard)
    attempts = []

    def open_stream(payload, **kwargs):
        attempts.append(1)
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": "partial"}}]},
                {"error": {"code": 429, "message": "rate limited"}},
            ]
        )

    monkeypatch.setattr(client, "_open_stream", open_stream)
    with pytest.raises(requests.exceptions.HTTPError):
        client._stream({"messages": [{"role": "user", "content": "x"}]})
    assert len(attempts) == 1
    assert not guard.records
    assert len(guard.uncertain) == 1 and guard.uncertain[0][1] > 0


@pytest.mark.parametrize("status", [400, 401, 403])
def test_stream_does_not_retry_in_band_authenticated_or_other_4xx(monkeypatch, status):
    client = CappedOpenRouterClient(
        Settings(api_key="k", llm_max_retries=2, llm_retry_backoff_s=0.0),
        guard=_RecordingGuard(),
    )
    attempts = []

    def open_stream(payload, **kwargs):
        attempts.append(1)
        return _FakeResp([{"error": {"code": status, "message": "rejected"}}])

    monkeypatch.setattr(client, "_open_stream", open_stream)
    with pytest.raises(requests.exceptions.HTTPError):
        client._stream({"messages": [{"role": "user", "content": "x"}]})
    assert len(attempts) == 1


# ---- in-stream reasoning-loop breaker (KC-VWW5X7) --------------------------


def test_reasoning_guard_reports_distinct_abort_reasons():
    s = Settings(api_key="k", reasoning_repeat_window=256, reasoning_repeat_threshold=3)
    policy = s.design_reasoning_guard()
    now = client_mod.time.monotonic()
    block = "a" * 255 + "Z"

    assert (
        CappedOpenRouterClient._reasoning_abort_reason(policy, 20_000, 0, "x" * 4096, now)
        == "hard_ceiling"
    )
    assert (
        CappedOpenRouterClient._reasoning_abort_reason(policy, len(block) * 4, 0, block * 4, now)
        == "repetition"
    )
    assert (
        CappedOpenRouterClient._reasoning_abort_reason(policy, 100, 0, "x" * 100, now - 999)
        == "wall_stall"
    )
    assert (
        CappedOpenRouterClient._reasoning_abort_reason(policy, 99_999, 1, "y" * 4096, now - 999)
        is None
    )


def test_judge_policy_allows_documented_reasoning_range_without_repetition_abort():
    s = Settings(api_key="k")
    policy = s.judge_reasoning_guard()
    assert policy.repetition_enabled is False
    assert (
        CappedOpenRouterClient._reasoning_abort_reason(
            policy,
            23_000 * 4,
            0,
            "repeated judge analysis" * 200,
            client_mod.time.monotonic(),
        )
        is None
    )


def test_stream_aborts_reasoning_ceiling(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp([{"choices": [{"delta": {"reasoning": "x" * 20_000}}]}])

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, cost = c._stream(
        {
            "messages": [{"role": "user", "content": "x"}],
            "_reasoning_guard": c.s.design_reasoning_guard(),
        }
    )
    assert msg["loop_detected"] is True
    assert msg["finish_reason"] == "reasoning_loop"
    assert msg["loop_abort_reason"] == "hard_ceiling"
    assert msg["reasoning_policy_name"] == "design"
    assert msg["content"] is None
    assert cost > 0.0  # partial stream still recorded against the guard


def test_stream_aborts_reasoning_repetition(monkeypatch):
    block = "a" * 255 + "Z"

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp([{"choices": [{"delta": {"reasoning": block * 4}}]}])

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, _ = c._stream(
        {
            "messages": [{"role": "user", "content": "x"}],
            "_reasoning_guard": c.s.design_reasoning_guard(),
        }
    )
    assert msg["loop_detected"] is True
    assert msg["finish_reason"] == "reasoning_loop"
    assert msg["loop_abort_reason"] == "repetition"


def test_stream_content_stream_is_not_aborted(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp(
            [
                {"choices": [{"delta": {"reasoning": "thinking here"}}]},
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, _ = c._stream({"messages": [{"role": "user", "content": "x"}]})
    assert not msg.get("loop_detected")
    assert msg["finish_reason"] == "stop"
    assert msg["content"] == '{"x":1}'


# ---- incremental collection bounds ----------------------------------------


def test_collection_guard_counts_direct_members_across_chunks_and_nested_json():
    guard = _StreamingCollectionGuard((CollectionBound(field="parts", total=2),))
    chunks = [
        '{"pa',
        'rts":[{"ref":"R1","value":"escaped \\" [, }"},',
        '{"nested":{"items":[1,2,3]}},',
        '{"ref":"R3"}],"other":[]}',
    ]
    accepted = ""
    overflow = None
    for chunk in chunks:
        piece, overflow = guard.consume(chunk)
        accepted += piece
        if overflow:
            break
    assert overflow == {
        "field": "parts",
        "observed_count": 3,
        "configured_total": 2,
    }
    assert '"ref":"R3"' not in accepted


def test_collection_guard_accepts_empty_array_and_ignores_malformed_string_tail():
    empty = _StreamingCollectionGuard((CollectionBound(field="parts", total=1),))
    accepted, overflow = empty.consume('{"parts":[]}')
    assert accepted == '{"parts":[]}' and overflow is None

    malformed = _StreamingCollectionGuard((CollectionBound(field="parts", total=1),))
    text = '{"parts":[{"value":"unterminated }, [ ,'
    accepted, overflow = malformed.consume(text)
    assert accepted == text and overflow is None


def test_stream_collection_guard_ignores_tool_call_arguments(monkeypatch):
    arguments = '{"parts":[1,2,3]}'

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call-1",
                                        "function": {"name": "lookup", "arguments": arguments},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"finish_reason": "tool_calls", "delta": {}}]},
                _usage_chunk(),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, _ = c._stream(
        {
            "messages": [{"role": "user", "content": "x"}],
            "_collection_bounds": (CollectionBound(field="parts", total=2),),
        }
    )
    assert msg["finish_reason"] == "tool_calls"
    assert msg.get("collection_limit") is None
    assert msg["tool_calls"][0]["function"]["arguments"] == arguments


def test_collection_guard_enforces_per_group_bound_without_full_response_copy():
    guard = _StreamingCollectionGuard(
        (CollectionBound(field="parts", total=5, per_group=2, group_key="sheet"),)
    )
    text = (
        '{"parts":['
        '{"ref":"R1","sheet":"ARRAY"},'
        '{"ref":"R2","sheet":"ARRAY"},'
        '{"ref":"R3","sheet":"ARRAY"}'
        "]}"
    )
    accepted, overflow = guard.consume(text)
    assert overflow == {
        "field": "parts",
        "observed_count": 3,
        "configured_total": 2,
        "limit_scope": "group",
        "group_key": "sheet",
        "group_value": "ARRAY",
    }
    assert accepted.endswith('{"ref":"R3","sheet":"ARRAY"}')


def test_collection_guard_stops_on_duplicate_single_key():
    guard = _StreamingCollectionGuard(
        (CollectionBound(field="groups", total=500, unique_keys=("id",)),)
    )
    text = '{"groups":[{"id":"header"},{"id":"header"},{"id":"unreachable"}]}'

    accepted, overflow = guard.consume(text)

    assert overflow == {
        "field": "groups",
        "observed_count": 2,
        "configured_total": 500,
        "limit_scope": "duplicate",
        "unique_keys": ["id"],
        "duplicate_values": ["header"],
    }
    assert accepted.endswith('{"id":"header"}')


def test_collection_guard_without_identity_allows_repeated_members():
    text = '{"connections":[{"from_block":"A"},{"from_block":"A"}]}'
    guard = _StreamingCollectionGuard((CollectionBound(field="connections", total=2),))
    assert guard.consume(text) == (text, None)


@pytest.mark.parametrize("reply_index", [0, 1])
@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_collection_guard_stops_captured_functional_repetition(reply_index, chunk_size):
    fixture = json.loads(
        (
            Path(__file__).parent
            / "fixtures/stage_reliability/functional_spec_round3_20260911.json"
        ).read_text()
    )["replies"][reply_index]
    guard = _StreamingCollectionGuard(STAGE_COLLECTION_BOUNDS["functional_spec"])
    text = fixture["text"]
    pieces = []
    overflow = None
    for start in range(0, len(text), chunk_size):
        accepted, overflow = guard.consume(text[start : start + chunk_size])
        pieces.append(accepted)
        if overflow is not None:
            break

    assert overflow == {
        "field": "connections",
        "observed_count": fixture["first_duplicate_count"],
        "configured_total": 128,
        "limit_scope": "duplicate",
        "unique_keys": ["from_block", "to_block", "signal_type"],
        "duplicate_values": fixture["duplicate_values"],
    }
    assert "".join(pieces).rstrip() == text[: fixture["duplicate_end_chars"]]
    assert overflow["observed_count"] < 128


@pytest.mark.parametrize("chunk_size", [1, 11, 4096])
def test_compound_identity_preserves_fanout_direction_type_and_escaped_strings(chunk_size):
    text = (
        r'{"nested":{"connections":[{"from_block":"A","to_block":"B","signal_type":"digital"}]},'
        r'"connec\u0074ions":['
        r'{"from_block":"A","to_block":"B","signal_type":"digital","description":"escaped \" [, }"},'
        r'{"from_block":"A","to_block":"C","signal_type":"digital"},'
        r'{"from_block":"B","to_block":"A","signal_type":"digital"},'
        r'{"from_block":"A","to_block":"B","signal_type":"power"},'
        r'{"from_block":"A\\B","to_block":"C","signal_type":"bus"},'
        r'{"from_block":"A","to_block":"B\\C","signal_type":"bus"},'
        r'{"from_block":"A\"","to_block":"B","signal_type":"digital"}'
    )
    guard = _StreamingCollectionGuard(STAGE_COLLECTION_BOUNDS["functional_spec"])
    for start in range(0, len(text), chunk_size):
        chunk = text[start : start + chunk_size]
        accepted, overflow = guard.consume(chunk)
        assert accepted == chunk
        assert overflow is None
    # Key escapes, value escapes, reordered fields and a different description
    # must still identify the original A -> B digital flow.
    duplicate = (
        r',{"description":"second physical signal","to_block":"\u0042",'
        r'"signal_type":"dig\u0069tal","from_\u0062lock":"\u0041"}]}'
    )
    overflow = None
    for start in range(0, len(duplicate), chunk_size):
        _accepted, overflow = guard.consume(duplicate[start : start + chunk_size])
        if overflow is not None:
            break
    assert overflow["observed_count"] == 8
    assert overflow["limit_scope"] == "duplicate"
    assert overflow["duplicate_values"] == ["A", "B", "digital"]


def test_compound_identity_does_not_invent_missing_member_keys():
    text = (
        '{"connections":[{"from_block":"A"},{"from_block":"A"},'
        '{"from_block":"A","to_block":"B"},'
        '{"from_block":"A","to_block":"B","signal_type":"digital"}]}'
    )
    guard = _StreamingCollectionGuard(STAGE_COLLECTION_BOUNDS["functional_spec"])
    assert guard.consume(text) == (text, None)
    # Structural validation, not the lexer, owns these malformed members.
    from kicraft.server.stage_contracts import StageSchemaError, _normalize_stage_response

    payload = json.loads(text)
    payload["blocks"] = [
        {"name": name, "category": "process", "purpose": "Signal processing"} for name in ("A", "B")
    ]
    with pytest.raises(StageSchemaError):
        _normalize_stage_response("functional_spec", payload, {})


def test_stream_duplicate_abort_is_charged_and_never_completed_or_pruned(monkeypatch):
    text = (
        '{"connections":['
        '{"from_block":"A","to_block":"B","signal_type":"digital","description":"first"},'
        '{"from_block":"A","to_block":"B","signal_type":"digital","description":"second"}]}'
    )
    response = _FakeResp([{"choices": [{"delta": {"content": text}}]}])
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    spend = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=spend)
    msg, cost = client._stream(
        {
            "messages": [{"role": "user", "content": "Return functional flows"}],
            "_collection_bounds": STAGE_COLLECTION_BOUNDS["functional_spec"],
        }
    )

    assert msg["finish_reason"] == "collection_limit"
    assert msg["collection_limit"]["limit_scope"] == "duplicate"
    assert msg["collection_limit"]["unique_keys"] == ["from_block", "to_block", "signal_type"]
    assert msg["collection_limit"]["duplicate_values"] == ["A", "B", "digital"]
    assert '"description":"second"' in msg["content"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(msg["content"])
    assert not spend.records
    assert len(spend.uncertain) == 1
    assert spend.uncertain[0][1] == cost > 0


def _property_response_format():
    return {
        "type": "json_schema",
        "json_schema": {
            "schema": {
                "type": "object",
                "properties": {
                    "inter_sheet_net_ranges": {"type": "array", "items": {"$ref": "#/$defs/range"}},
                    "dictionary": {"type": "object", "additionalProperties": True},
                    "choice": {
                        "anyOf": [
                            {"properties": {"left": True}, "additionalProperties": False},
                            {"properties": {"right": True}, "additionalProperties": False},
                        ]
                    },
                },
                "additionalProperties": False,
                "$defs": {
                    "range": {
                        "properties": {"net_class": True, "sheet": True},
                        "additionalProperties": False,
                    }
                },
            }
        },
    }


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_property_guard_aborts_recorded_nested_unknown_key(chunk_size):
    text = '{"inter_sheet_net_ranges":[{"start_sheet":"root","end_sheet":"leds",'
    text += '"net_class_net_class":"x",' * 200
    guard = _StreamingCollectionGuard((), _property_response_format())
    accepted_parts = []
    violation = None
    for offset in range(0, len(text), chunk_size):
        accepted, violation = guard.consume(text[offset : offset + chunk_size])
        accepted_parts.append(accepted)
        if violation:
            break
    assert violation == {
        "limit_scope": "property",
        "field": "$.inter_sheet_net_ranges[0]",
        "property": "start_sheet",
    }
    assert "".join(accepted_parts) == '{"inter_sheet_net_ranges":[{"start_sheet'


@pytest.mark.parametrize("chunk_size", [1, 5, 4096])
def test_property_guard_preserves_refs_escapes_dictionaries_and_union_branches(chunk_size):
    text = (
        r'{"inter_sheet_net_ranges":[{"net_\u0063lass":"escaped \" } [","sheet":1}],'
        r'"dictionary":{"arbitrary":{"also\"arbitrary":true}},'
        r'"choice":{"right":{"unconstrained":null}}}'
    )
    guard = _StreamingCollectionGuard((), _property_response_format())
    for offset in range(0, len(text), chunk_size):
        chunk = text[offset : offset + chunk_size]
        assert guard.consume(chunk) == (chunk, None)


def test_property_guard_leaves_no_schema_calls_permissive():
    text = '{"unknown":[{"anything":true}]}'
    assert _StreamingCollectionGuard(()).consume(text) == (text, None)


@pytest.mark.parametrize("with_tools", [False, True])
def test_stream_property_abort_is_paid_and_never_completed(monkeypatch, with_tools):
    text = '{"inter_sheet_net_ranges":[{"start_sheet":"root","net_class_net_class":1}]}'
    response = _FakeResp([{"choices": [{"delta": {"content": text}}]}])
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    spend = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=spend)
    call = client.chat_with_tools if with_tools else client.chat
    kwargs = {"tools": [], "executor": lambda name, args: ""} if with_tools else {}
    result = call(
        [{"role": "user", "content": "Return ranges"}],
        response_format=_property_response_format(),
        **kwargs,
    )
    assert result["finish_reason"] == "collection_limit"
    assert result["collection_limit"]["property"] == "start_sheet"
    assert "net_class_net_class" not in result["text"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(result["text"])
    assert not spend.records
    assert len(spend.uncertain) == 1 and spend.uncertain[0][1] > 0


def _guarded_json_stream(monkeypatch, text, chunk_size, with_tools=False, **kwargs):
    chunks = [text[offset : offset + chunk_size] for offset in range(0, len(text), chunk_size)]
    response = _FakeResp(
        [{"choices": [{"delta": {"content": chunk}}]} for chunk in chunks]
        + [{"choices": [{"delta": {}, "finish_reason": "stop"}]}, _usage_chunk()]
    )
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    spend = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=spend)
    call = client.chat_with_tools if with_tools else client.chat
    if with_tools:
        kwargs.update(tools=[], executor=lambda name, args: "")
    deltas = []
    result = call(
        [{"role": "user", "content": "Return one JSON object"}],
        response_format=kwargs.pop("response_format", {"type": "json_object"}),
        progress=deltas.append,
        **kwargs,
    )
    assert response.closed
    assert len(spend.records) + len(spend.uncertain) == 1
    return result, spend, response, deltas


@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 17, 4096])
def test_stream_rejects_captured_can_syntax_at_first_irreparable_character(
    monkeypatch, with_tools, chunk_size
):
    fixture = json.loads(
        (
            Path(__file__).parent
            / "fixtures/stage_reliability/architecture_can_syntax_round8_20260911.json"
        ).read_text()
    )
    prefix = fixture["prefix"]
    text = prefix + "UNREACHABLE" * 500
    result, spend, response, deltas = _guarded_json_stream(
        monkeypatch, text, chunk_size, with_tools
    )
    offset = fixture["character_offset"]
    assert result["finish_reason"] == "collection_limit"
    limit = result["collection_limit"]
    assert limit["limit_scope"] == "syntax"
    assert limit["character_offset"] == offset == 3034
    assert limit["field"] == "$.inter_sheet_nets"
    assert limit["syntax_error"].startswith("Expected ','")
    assert result["text"] == prefix[:offset]
    assert "".join(
        delta["text"] for delta in deltas if delta["kind"] == "answer_delta"
    ) == prefix[:offset]
    assert response.lines_read == offset // chunk_size + 1
    assert not spend.records
    assert spend.uncertain[0][1] == result["cost_usd"] > 0


@pytest.mark.parametrize(
    ("prefix", "bad", "error"),
    [
        ('{"a":{}', "{", "Expected ','"),
        ('{"a":1 ', '"', "Expected ','"),
        ('{"a"', "1", "Expected ':'"),
        ('{"a":', "}", "Expected a JSON value"),
        ('{"a":1,', "}", "Expected a quoted object key"),
        ('{"a":[1,', "]", "Expected a JSON value"),
        ('{"a":[1 ', "2", "Expected ','"),
        ('{"a":[', "}", "Expected a JSON value"),
        ('{"a":tru', "x", "Invalid JSON literal"),
        ('{"a":fals', "}", "Invalid JSON literal"),
        ('{"a":nul', " ", "Invalid JSON literal"),
        ('{"a":0', "1", "Invalid JSON number"),
        ('{"a":-', "}", "Invalid JSON number"),
        ('{"a":1.', "}", "Invalid JSON number"),
        ('{"a":1e+', "]", "Invalid JSON number"),
        ('{"a":1', "x", "Invalid JSON number"),
        ('{"a":"\\', "x", "Invalid JSON string escape"),
        ('{"a":"\\u12', "x", "Expected a hexadecimal digit"),
        ('{"a":"', "\n", "Unescaped control character"),
        ('{"a":1}', "{", "Unexpected content"),
        ('{"a":true,"a', '"', "Duplicate object key"),
        (r'{"a":1,"\u0061', '"', "Duplicate object key"),
        (r'{"\u0061":1,"a', '"', "Duplicate object key"),
        (r'{"😀":1,"\ud83d\ude00', '"', "Duplicate object key"),
        ('{"dictionary":{"x":1,"x', '"', "Duplicate object key"),
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_stream_syntax_abort_preserves_only_repairable_prefix(
    monkeypatch, prefix, bad, error, chunk_size
):
    result, spend, response, _ = _guarded_json_stream(
        monkeypatch, prefix + bad + "unreachable" * 500, chunk_size
    )
    assert result["finish_reason"] == "collection_limit"
    assert result["text"] == prefix
    assert result["collection_limit"]["limit_scope"] == "syntax"
    assert result["collection_limit"]["syntax_error"].startswith(error)
    assert result["collection_limit"]["character_offset"] == len(prefix)
    assert response.lines_read == len(prefix) // chunk_size + 1
    assert not spend.records and spend.uncertain[0][1] > 0


def test_syntax_abort_does_not_execute_previously_streamed_tool_calls(monkeypatch):
    tool_call = {
        "index": 0,
        "id": "pending",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"query":"STM32"}'},
    }
    response = _FakeResp(
        [
            {"choices": [{"delta": {"tool_calls": [tool_call]}}]},
            {"choices": [{"delta": {"content": '{"a":1}{}'}}]},
            _usage_chunk(),
        ]
    )
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: response)
    spend = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=spend)
    result = client.chat_with_tools(
        [{"role": "user", "content": "Return JSON"}],
        tools=[],
        executor=lambda *a: pytest.fail("A syntax-stopped draft must not execute tools"),
        response_format={"type": "json_object"},
    )
    assert result["finish_reason"] == "collection_limit"
    assert result["collection_limit"]["limit_scope"] == "syntax"
    assert result["rounds"] == 1
    assert response.closed and response.lines_read == 2
    assert not spend.records
    assert len(spend.uncertain) == 1 and spend.uncertain[0][1] > 0


def test_tool_rounds_record_each_intermediate_post_at_its_own_cost(monkeypatch):
    tool_call = {"index": 0, "id": "t1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}
    responses = iter([
        _FakeResp([{"choices": [{"delta": {"tool_calls": [tool_call]}}]}, _usage_chunk()]),
        _FakeResp([{"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
                   _usage_chunk()]),
    ])
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: next(responses))
    guard = _RecordingGuard()
    rows = []
    guard.record_stage_attempt = lambda **row: rows.append(row)
    client = CappedOpenRouterClient(Settings(api_key="k"), guard=guard)
    result = client.chat_with_tools(
        [{"role": "user", "content": "draft"}], tools=[],
        executor=lambda *a: "found",
        meta_ctx={"run_id": "run", "stage": "bom", "attempt": 3, "call_mode": "normal"},
    )
    assert len(rows) == 1
    assert (rows[0]["stage"], rows[0]["attempt"], rows[0]["call_mode"], rows[0]["outcome"]) == (
        "bom", 3, "normal", "tool_round"
    )
    assert rows[0]["cost_usd"] == pytest.approx(0.001)
    assert result["last_call_cost_usd"] == pytest.approx(0.001)
    assert result["cost_usd"] == pytest.approx(0.002)


@pytest.mark.parametrize("chunk_size", [1, 5, 4096])
@pytest.mark.parametrize(
    "wrapper",
    [
        "{}",
        " \n{}\t",
        "```json\n{}\n```",
        "```{}\n```",
        "Here is the result:\n{}",
        "Here is the result:\n```json\n{}\n```\nEnd of result.",
    ],
)
def test_stream_accepts_chunked_nested_json_and_fences(monkeypatch, chunk_size, wrapper):
    value = (
        r'{"dictionary":{"arbitrary":[{},[],true,false,null,0,-0,123,-42,'
        r'0.25,-1.25e-10,1E+2,1e0,"quote\"slash\\solidus\/\b\f\n\r\t\u0041",'
        r'{"\u0061":1},{"a":2}]},"choice":{"right":{"unconstrained":null}}}'
    )
    text = wrapper.format(value)
    result, spend, response, _ = _guarded_json_stream(
        monkeypatch, text, chunk_size, response_format=_property_response_format()
    )
    assert result["finish_reason"] == "stop"
    assert result.get("collection_limit") is None
    assert result["text"] == text
    from kicraft.server.stage_contracts import _extract_json

    assert _extract_json(result["text"]) == json.loads(value)
    assert response.lines_read == (len(text) + chunk_size - 1) // chunk_size + 3
    assert spend.records[0]["cost"] == 0.001


@pytest.mark.parametrize(
    "text",
    [
        '{"a":tru',
        '{"a":fals',
        '{"a":nul',
        '{"a":-',
        '{"a":1.',
        '{"a":1e',
        '{"a":1e+',
        '{"a":"\\',
        '{"a":"\\u12',
        '{"a":[{"b":',
        '```j',
        '```json\n{"a":1}\n``',
    ],
)
def test_stream_does_not_abort_incomplete_but_repairable_json(monkeypatch, text):
    result, spend, _, _ = _guarded_json_stream(monkeypatch, text, 1)
    assert result["finish_reason"] == "stop"
    assert result.get("collection_limit") is None
    assert result["text"] == text
    assert spend.records[0]["cost"] == 0.001


def test_stream_oversized_keys_remain_syntax_checked_and_conservative(monkeypatch):
    key = "x" * 5000
    text = json.dumps({key: {key: [True, None, 1.2e-3]}})
    result, _, _, _ = _guarded_json_stream(
        monkeypatch, text, 7, response_format=_property_response_format()
    )
    assert result["finish_reason"] == "stop"
    assert result["text"] == text
    # Dropping the oversized key buffer must not disable string escape grammar.
    malformed = '{"' + key + "\\u12"
    result, spend, _, _ = _guarded_json_stream(monkeypatch, malformed + "X", 7)
    assert result["collection_limit"]["limit_scope"] == "syntax"
    assert result["text"] == malformed
    assert not spend.records and spend.uncertain[0][1] > 0


def test_syntax_abort_never_salvages_a_bounded_wiring_prefix(monkeypatch):
    text = '{"pins":[{"ref":"J1","pin":"1","net":"GND"}]{}'
    result, spend, _, _ = _guarded_json_stream(
        monkeypatch, text, 1, collection_bounds=(CollectionBound(field="pins", total=1),)
    )
    assert result["finish_reason"] == "collection_limit"
    assert result["collection_limit"]["limit_scope"] == "syntax"
    assert result["text"] == '{"pins":[{"ref":"J1","pin":"1","net":"GND"}]'
    assert not spend.records and spend.uncertain[0][1] > 0


def test_collection_guard_accepts_empty_and_large_in_bound_arrays():
    guard = _StreamingCollectionGuard((CollectionBound(field="parts", total=500),))
    text = '{"parts":[' + ",".join(f'{{"ref":"D{i}"}}' for i in range(400)) + "]}"
    accepted, overflow = guard.consume(text)
    assert overflow is None
    assert accepted == text


def test_stream_collection_limit_stops_before_overflow_object(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"parts":[{"ref":"R1"},'}}]},
                {"choices": [{"delta": {"content": '{"ref":"R2"},{"ref":"R3"}]}'}}]},
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())
    msg, cost = c._stream(
        {
            "messages": [{"role": "user", "content": "x"}],
            "_collection_bounds": (CollectionBound(field="parts", total=2),),
        }
    )
    assert msg["finish_reason"] == "collection_limit"
    assert msg["collection_limit"] == {
        "field": "parts",
        "observed_count": 3,
        "configured_total": 2,
        "emitted_content_chars": len('{"parts":[{"ref":"R1"},{"ref":"R2"},'),
    }
    assert '"ref":"R3"' not in msg["content"]
    assert cost > 0.0


def test_stream_closes_exact_wiring_unit_prefix_at_collection_bound(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        return _FakeResp(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": (
                                    '{"pins":[{"ref":"J1","pin":"1","net":"D0"},'
                                    '{"ref":"J1","pin":"2","net":"D1"},'
                                )
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {"content": '{"ref":"J1","pin":"1","net":"D0"}]}'}}]},
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(Settings(api_key="k"), guard=_RecordingGuard())

    msg, _cost = c._stream(
        {
            "messages": [{"role": "user", "content": "x"}],
            "_collection_bounds": (CollectionBound(field="pins", total=2),),
        }
    )

    assert msg["finish_reason"] == "stop"
    assert json.loads(msg["content"]) == {
        "pins": [
            {"ref": "J1", "pin": "1", "net": "D0"},
            {"ref": "J1", "pin": "2", "net": "D1"},
        ]
    }


def test_stream_cost_estimate_uses_selected_provider_prices():
    c = CappedOpenRouterClient(
        Settings(
            api_key="k",
            max_price_prompt=0.05,
            max_price_completion=0.16,
        ),
        guard=_RecordingGuard(),
    )

    assert c._estimated_cost("unknown", 10_000, 1_000) == pytest.approx(0.00066)


def _clear_profile_env(monkeypatch):
    for name in (
        "KICRAFT_DESIGN_PROFILE",
        "KICRAFT_ESCALATION_PROFILE",
        "KICRAFT_PROVIDER_FALLBACK_PROFILE",
        "KICRAFT_MODEL",
        "KICRAFT_PROVIDER_ORDER",
        "KICRAFT_MAX_PRICE_PROMPT",
        "KICRAFT_MAX_PRICE_COMPLETION",
        "KICRAFT_STAGE_OUTPUT_LIMITS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")


@pytest.mark.parametrize("recovery", [False, True])
def test_stage_output_ceiling_admits_bounded_call_without_raising_project_budget(
    tmp_path, monkeypatch, recovery
):
    from kicraft.server.spend_guard import BudgetExceeded
    from kicraft.server.stage_runtime import _response_policy

    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "luna")
    monkeypatch.setenv("KICRAFT_STAGE_OUTPUT_LIMITS", '{"architecture":8192}')
    settings = Settings.from_env(dotenv=False)
    settings.ledger_path = tmp_path / "ledger.db"
    # The remaining budget lies between conservative output ceilings. A bounded
    # call succeeds with a receipt; a larger output request is refused first.
    settings.project_llm_budget_usd = 0.0145
    guard = SpendGuard(settings)
    guard.record(settings.model, 100, 100, 0.007, meta={"run_id": "bounded", "stage": "intent"})
    client = CappedOpenRouterClient(settings, guard=guard)
    messages = [{"role": "user", "content": "x" * 20000}]
    monkeypatch.setattr(
        client_mod.requests,
        "post",
        lambda *a, **k: _FakeResp(
            [
                {"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
                _usage_chunk(cost=0.001),
            ]
        ),
    )
    with pytest.raises(BudgetExceeded):
        client.chat(messages, max_tokens=16384, meta_ctx={"run_id": "bounded"})
    policy = _response_policy(client, "architecture", 16384)
    output_cap = policy.serialization_max_tokens if recovery else policy.normal_max_tokens
    client.chat(messages, max_tokens=output_cap, meta_ctx={"run_id": "bounded"})

    assert guard.spent_for_run("bounded") == pytest.approx(0.008)
    assert guard.status()["reserved_exposure_usd"] == 0
    assert guard.status()["uncertain_exposure_usd"] == 0
    with pytest.raises(BudgetExceeded) as refused:
        guard.preflight(call_ceiling_usd=0.02, run_id="bounded")
    assert refused.value.limit_usd == 0.0145


@pytest.mark.parametrize(
    "limits",
    [
        {"architecture": True},
        {"unknown_stage": 8192},
        {"architecture": 0},
        {"architecture": 16385},
    ],
)
def test_stage_output_ceiling_rejects_nonbinding_configuration(monkeypatch, limits):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_STAGE_OUTPUT_LIMITS", json.dumps(limits))
    with pytest.raises(SystemExit, match="KICRAFT_STAGE_OUTPUT_LIMITS"):
        Settings.from_env(dotenv=False)


def test_contract_ladder_env_selects_validated_arms(monkeypatch):
    _clear_profile_env(monkeypatch)
    assert Settings.from_env(dotenv=False).contract_ladder == "stock"

    monkeypatch.setenv("KICRAFT_CONTRACT_LADDER", "preserving,dropped_gate")
    assert Settings.from_env(dotenv=False).contract_ladder == "dropped_gate,preserving"

    monkeypatch.setenv("KICRAFT_CONTRACT_LADDER", "stock,preserving")
    with pytest.raises(SystemExit, match="cannot be combined"):
        Settings.from_env(dotenv=False)

    monkeypatch.setenv("KICRAFT_CONTRACT_LADDER", "invented")
    with pytest.raises(SystemExit, match="KICRAFT_CONTRACT_LADDER"):
        Settings.from_env(dotenv=False)


def test_design_profiles_resolve_dated_models_and_finite_caps(monkeypatch):
    _clear_profile_env(monkeypatch)
    for name, expected in DESIGN_PROFILES.items():
        monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", name)
        settings = Settings.from_env(dotenv=False)
        assert settings.model == expected["model"]
        assert settings.provider_order == expected["provider_order"]
        assert settings.max_price_prompt > 0
        assert settings.max_price_completion > 0
        assert settings.provider_allow_fallbacks is False


def test_escalation_profile_defaults_disabled_and_can_be_enabled(monkeypatch):
    _clear_profile_env(monkeypatch)
    settings = Settings.from_env(dotenv=False)
    assert settings.design_profile == "luna"
    assert settings.escalation_profile == ""
    monkeypatch.setenv("KICRAFT_ESCALATION_PROFILE", "deepseek")
    assert Settings.from_env(dotenv=False).escalation_profile == "deepseek"


def test_provider_fallback_profile_defaults_disabled_and_can_be_enabled(monkeypatch):
    _clear_profile_env(monkeypatch)
    settings = Settings.from_env(dotenv=False)
    assert settings.provider_fallback_profile == ""
    monkeypatch.setenv("KICRAFT_PROVIDER_FALLBACK_PROFILE", "deepseek")
    assert Settings.from_env(dotenv=False).provider_fallback_profile == "deepseek"


def test_escalation_profile_same_route_disables_and_unknown_fails(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    assert Settings.from_env(dotenv=False).escalation_profile == ""
    monkeypatch.setenv("KICRAFT_ESCALATION_PROFILE", "unknown")
    with pytest.raises(SystemExit, match="KICRAFT_ESCALATION_PROFILE"):
        Settings.from_env(dotenv=False)


def test_provider_fallback_same_route_disables_and_unknown_fails(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    assert Settings.from_env(dotenv=False).provider_fallback_profile == ""
    monkeypatch.setenv("KICRAFT_PROVIDER_FALLBACK_PROFILE", "unknown")
    with pytest.raises(SystemExit, match="KICRAFT_PROVIDER_FALLBACK_PROFILE"):
        Settings.from_env(dotenv=False)


def test_known_profile_rejects_mixed_model_or_price_cap(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    monkeypatch.setenv("KICRAFT_MAX_PRICE_COMPLETION", "0.14")
    with pytest.raises(SystemExit, match="conflicts with design profile"):
        Settings.from_env(dotenv=False)


# ---- DeepSeek direct backend (deepseek profile) ---------------------------


def test_deepseek_profile_routes_designer_to_deepseek_backend(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    settings = Settings.from_env(dotenv=False)
    assert settings.design_profile == "deepseek"
    assert settings.backend == "deepseek"
    assert settings.base_url == "https://api.deepseek.com"
    assert settings.model == "deepseek-flash"
    assert settings.provider_order == []
    assert settings.deepseek_api_key == "ds-key"
    assert settings.api_key == "test"  # OpenRouter key still resolved for review/judge


def test_deepseek_profile_requires_deepseek_api_key(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY is not set"):
        Settings.from_env(dotenv=False)


def test_review_and_judge_routes_reset_to_openrouter(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("KICRAFT_DESIGN_PROFILE", "deepseek")
    settings = Settings.from_env(dotenv=False)  # deepseek -> DeepSeek API
    assert settings.backend == "deepseek"
    for routed in (settings.for_review(), settings.for_judge()):
        assert routed.backend == "openrouter"
        assert routed.base_url == "https://openrouter.ai/api/v1"


def test_with_design_profile_switches_backend():
    guard = _RecordingGuard()
    original = CappedOpenRouterClient(
        Settings(
            api_key="or-key",
            deepseek_api_key="ds-key",
            backend="deepseek",
            base_url="https://api.deepseek.com",
            design_profile="deepseek",
            escalation_profile="luna",
        ),
        guard=guard,
    )
    escalated = original.with_design_profile("luna")
    assert escalated.guard is guard
    assert escalated.s.backend == "openrouter"
    assert escalated.s.base_url == "https://openrouter.ai/api/v1"
    assert escalated.s.model == DESIGN_PROFILES["luna"]["model"]


def test_stream_deepseek_omits_openrouter_fields_and_disables_thinking(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                {
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 50,
                        "prompt_cache_hit_tokens": 800,
                    }
                },
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(
        Settings(
            api_key="or-key",
            backend="deepseek",
            deepseek_api_key="ds-key",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            provider_order=[],
            max_price_prompt=0.30,
            max_price_completion=1.20,
        ),
        guard=_RecordingGuard(),
    )
    msg, cost = c._stream(
        {
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "hi"},
            ],
            "_meta": "stream",
            "_meta_ctx": {"run_id": "r1"},
            "reasoning": {"enabled": False},
        }
    )
    p = captured["payload"]
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer ds-key"
    assert "X-Title" not in captured["headers"]
    assert "provider" not in p
    assert "usage" not in p  # OpenRouter's usage.include field is not sent
    assert "reasoning" not in p
    assert p["thinking"] == {"type": "disabled"}  # DeepSeek defaults to ON; must be explicit
    assert p["messages"][0]["content"] == "SYS"  # no cache_control breakpoint applied
    # A missing cost receipt retains at least the configured call ceiling.
    assert cost >= (1000 * 0.30 + 50 * 1.20) / 1_000_000
    assert msg["usage"]["prompt_cache_hit_tokens"] == 800
    assert not c.guard.records and len(c.guard.uncertain) == 1


def test_stream_deepseek_enables_thinking_when_reasoning_enabled(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        captured["payload"] = json
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"x":1}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(cost=0.0),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(
        Settings(api_key="k", backend="deepseek", deepseek_api_key="dk", model="deepseek-flash"),
        guard=_RecordingGuard(),
    )
    c._stream(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"max_tokens": 8000},
        }
    )
    p = captured["payload"]
    assert p["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in p  # no effort hint -> DeepSeek default high
    assert "reasoning" not in p


def test_deepseek_effort_mapping():
    assert CappedOpenRouterClient._deepseek_effort("low") == "low"
    assert CappedOpenRouterClient._deepseek_effort("medium") == "high"
    assert CappedOpenRouterClient._deepseek_effort("max") == "max"
    assert CappedOpenRouterClient._deepseek_effort("bogus") is None


@pytest.mark.parametrize("backend", ["deepseek", "openrouter"])
def test_json_schema_is_translated_only_for_the_deepseek_backend(monkeypatch, backend):
    # DeepSeek has no OpenAI structured-outputs mode: the request carries the
    # looser json_object form (the schema still rides verbatim in the prompt and
    # the in-stream guard). OpenRouter keeps the strict json_schema envelope.
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):
        captured["payload"] = json
        return _FakeResp(
            [
                {"choices": [{"delta": {"content": '{"ok": true}'}}]},
                {"choices": [{"finish_reason": "stop", "delta": {}}]},
                _usage_chunk(cost=0.0),
            ]
        )

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    c = CappedOpenRouterClient(
        Settings(
            api_key="or-key",
            backend=backend,
            deepseek_api_key="ds-key",
            base_url=(
                "https://api.deepseek.com"
                if backend == "deepseek"
                else "https://openrouter.ai/api/v1"
            ),
            model="deepseek-flash" if backend == "deepseek" else "openai/gpt-6-luna",
            max_price_prompt=0.30,
            max_price_completion=1.20,
        ),
        guard=_RecordingGuard(),
    )
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "kicraft_test",
            "strict": True,
            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        },
    }
    c._stream(
        {
            "messages": [{"role": "user", "content": "return json"}],
            "response_format": dict(schema),
        }
    )
    if backend == "deepseek":
        assert captured["payload"]["response_format"] == {"type": "json_object"}
        assert "provider" not in captured["payload"]
    else:
        assert captured["payload"]["response_format"] == schema
        assert captured["payload"]["provider"]["require_parameters"] is True
        c._stream({"messages": [{"role": "user", "content": "plain chat"}]})
        assert "require_parameters" not in captured["payload"].get("provider", {})


@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize(
    ("backend", "default_model", "requested_model", "omitted"),
    [
        ("openrouter", "openai/gpt-6-luna", None, True),
        ("openrouter", "other/model", "openai/gpt-6-luna", True),
        ("openrouter", "openai/gpt-6-luna", "other/model", False),
        ("deepseek", "deepseek-flash", None, False),
    ],
)
def test_schema_routes_respect_selected_model_optional_controls(
    monkeypatch, with_tools, backend, default_model, requested_model, omitted
):
    calls = []

    def endpoint(url, headers=None, json=None, **kwargs):
        calls.append(json)
        # Model the parameter filter that refused otherwise schema-capable Luna
        # endpoints. Do not recover by dropping the schema or changing routes.
        if backend == "openrouter":
            assert json["provider"]["require_parameters"] is True
            assert json["provider"]["order"] == ["openai"]
            assert json["provider"]["allow_fallbacks"] is False
            assert json["provider"]["max_price"] == {"prompt": 0.1, "completion": 0.5}
            assert json["response_format"]["type"] == "json_schema"
            if json["model"] == "openai/gpt-6-luna":
                if {"temperature", "parallel_tool_calls"} & json.keys():
                    return _FakeResp([], status_code=404, reason="Filter by Parameters")
        return _FakeResp([
            {"choices": [{"delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]},
            _usage_chunk(cost=0.001),
        ])

    monkeypatch.setattr(client_mod.requests, "post", endpoint)
    client = CappedOpenRouterClient(
        Settings(api_key="k", backend=backend, model=default_model,
                 provider_order=["openai"], provider_allow_fallbacks=False,
                 max_price_prompt=0.1, max_price_completion=0.5),
        guard=_RecordingGuard(),
    )
    kwargs = {
        "model": requested_model, "temperature": 0.4,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "optional_controls", "strict": True, "schema": {
                "type": "object", "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"], "additionalProperties": False,
            }},
        },
    }
    messages = [{"role": "user", "content": 'Return {"ok":true}.'}]
    if with_tools:
        result = client.chat_with_tools(
            messages, [], lambda *_: pytest.fail("Unexpected tool execution"),
            max_rounds=1, **kwargs,
        )
    else:
        result = client.chat(messages, **kwargs)
    assert json.loads(result["text"]) == {"ok": True}
    assert len(calls) == 1
    if omitted:
        assert not ({"temperature", "parallel_tool_calls"} & calls[0].keys())
    else:
        assert calls[0]["temperature"] == 0.4
        if with_tools:
            assert calls[0]["parallel_tool_calls"] is True


class _EndpointResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _EndpointHttp:
    def __init__(self, payload):
        self.payload = payload

    def get(self, *args, **kwargs):
        return _EndpointResponse(self.payload)


def test_model_preflight_rejects_missing_schema_capability_before_smoke():
    settings = Settings(api_key="k")
    endpoint = {
        "data": {
            "id": settings.model,
            "endpoints": [
                {
                    "model_id": settings.model,
                    "provider_name": "OpenInference",
                    "tag": "open-inference/fp8",
                    "pricing": {"prompt": "0.00000005", "completion": "0.00000016"},
                    "supported_parameters": ["reasoning", "tools", "tool_choice"],
                }
            ],
        }
    }
    result = preflight_role(
        settings,
        role="designer",
        model=settings.model,
        smoke=False,
        http=_EndpointHttp(endpoint),
    )
    assert result["ok"] is False
    assert result["endpoints"][0]["missing_parameters"] == ["response_format"]


def test_model_preflight_merges_campaign_metadata_into_fixed_role_context():
    settings = Settings(api_key="k")
    endpoint = {
        "data": {
            "id": settings.model,
            "endpoints": [
                {
                    "model_id": settings.model,
                    "provider_name": "OpenInference",
                    "tag": "open-inference/fp8",
                    "pricing": {"prompt": "0.00000005", "completion": "0.00000016"},
                    "supported_parameters": [
                        "reasoning",
                        "response_format",
                        "tools",
                        "tool_choice",
                    ],
                }
            ],
        }
    }
    seen = {}

    class Client:
        def __init__(self, _settings):
            pass

        def chat_with_tools(self, *args, **kwargs):
            seen.update(kwargs["meta_ctx"])
            return {
                "text": '{"ok": true}',
                "cost_usd": 0.001,
                "provider": "OpenInference",
                "model": settings.model,
                "finish_reason": "stop",
            }

    result = preflight_role(
        settings,
        role="designer",
        model=settings.model,
        http=_EndpointHttp(endpoint),
        client_factory=Client,
        meta_ctx={"campaign_id": "canary-1", "phase": "wrong", "role": "wrong"},
    )
    assert result["ok"] is True
    assert seen == {
        "campaign_id": "canary-1",
        "phase": "model_preflight",
        "role": "designer",
    }


@pytest.mark.parametrize("invalid_rail", [False, True])
def test_openai_architecture_maps_use_json_transport_without_weakening_circuit_gate(monkeypatch, invalid_rail):
    from kicraft.server.stage_contracts import (
        StageSchemaError, _normalize_stage_response, build_stage_response_contract,
    )
    from kicraft.server.stage_prompts import _WORKED_EXAMPLES

    slot = json.loads(_WORKED_EXAMPLES["architecture"])
    if invalid_rail:
        slot["power"]["rails"]["+3V3"]["voltage"] = 12.0
    wire_reply = json.dumps(slot)
    requests_seen = []

    def endpoint(url, headers=None, json=None, **kwargs):
        requests_seen.append(json)
        if json["response_format"]["type"] != "json_object":
            return _FakeResp([], status_code=400, reason="Strict object maps unsupported")
        return _FakeResp([
            {"choices": [{"delta": {"content": wire_reply}, "finish_reason": "stop"}]},
            _usage_chunk(cost=.001),
        ])

    monkeypatch.setattr(client_mod.requests, "post", endpoint)
    guard = _RecordingGuard()
    client = CappedOpenRouterClient(Settings(api_key="k", model="openai/gpt-6-luna"), guard=guard)
    contract = build_stage_response_contract("architecture", {}, allow_questions=False)
    result = client.chat(
        [{"role": "user", "content": "Return the complete architecture JSON."}],
        response_format=contract.response_format,
        meta_ctx={"stage": "architecture", "attempt": 1, "call_mode": "normal", "run_id": "map-test"},
    )
    assert len(requests_seen) == 1
    assert result["response_format_mode"] == guard.records[0]["meta"]["response_format_mode"] == "json_object"
    decoded = json.loads(result["text"])
    if invalid_rail:
        with pytest.raises(StageSchemaError):
            _normalize_stage_response("architecture", decoded, {})
    else:
        canonical, _ = _normalize_stage_response("architecture", decoded, {})
        assert canonical["rail_voltages"]["+3V3"] == 3.3


def test_meter_counts_tool_rounds_and_transport_retries_as_one_draft(tmp_path, monkeypatch):
    settings = Settings(api_key="k", ledger_path=tmp_path / "ledger.db",
                        llm_max_retries=1, llm_retry_backoff_s=0.0)
    client = CappedOpenRouterClient(settings)
    events = []
    meter = StageMeter(events.append)
    tool_call = {"index": 0, "id": "t1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}
    responses = iter([
        _FakeResp([], status_code=503),
        _FakeResp([{"choices": [{"delta": {"tool_calls": [tool_call]}}]}, _usage_chunk(cost=0.002)]),
        _FakeResp([{"error": {"code": 500}, "usage": {"cost": 0.003}}]),
        _FakeResp([{"choices": [{"delta": {"content": "not a schema-valid draft"},
                                "finish_reason": "stop"}]}, _usage_chunk(cost=0.004)]),
    ])
    posts = []

    def post(*args, **kwargs):
        assert len(events) == 1  # dispatched before entering HTTP, not on result
        assert events[0]["drafts"] == events[0]["repair_attempts"] == 1
        assert events[0]["provider_ok"] is False
        assert meter.snapshot()["provider_ok"] is False  # tool output did not complete the draft
        posts.append(1)
        return next(responses)

    monkeypatch.setattr(client_mod.requests, "post", post)
    with meter.draft_scope("corrective") as draft:
        result = client.chat_with_tools(
            [{"role": "user", "content": "initial"}], tools=[], executor=lambda *args: "found",
            meta_ctx={"stage": "bom", "attempt": 3, "call_mode": "targeted", "run_id": "p-run"},
        )
    assert len(posts) == 4
    assert draft.ordinal == 1 and draft.completed is True
    assert result["last_call_settled_cost_usd"] == pytest.approx(0.004)
    assert result["settled_cost_usd"] == pytest.approx(0.009)
    snapshot = meter.snapshot(first_draft_accepted=False, reader_contract_clean=False)
    assert snapshot["provider_ok"] is True and snapshot["drafts"] == snapshot["repair_attempts"] == 1
    assert snapshot["first_draft_accepted"] is False and snapshot["reader_contract_clean"] is False
    assert snapshot["cost_usd"] == pytest.approx(0.009)
    exposure = client.guard.status()["uncertain_exposure_usd"]
    assert snapshot["uncertain_exposure_usd"] == exposure > 0
    assert client.guard.spent_for_run("p-run") == pytest.approx(0.009)
    receipts = web_cost_report.load_rows(settings.ledger_path)
    assert len(receipts) == 3
    assert {row["meta"]["stage_drive_id"] for row in receipts} == {meter.stage_drive_id}
    with client.guard._conn() as conn:
        attempts = conn.execute(
            "SELECT stage_drive_id, attempt, outcome, cost_usd FROM stage_attempts ORDER BY rowid"
        ).fetchall()
    assert [tuple(row) for row in attempts] == [
        (meter.stage_drive_id, 3, "provider_upstream_5xx", None),
        (meter.stage_drive_id, 3, "tool_round", 0.002),
        (meter.stage_drive_id, 3, "provider_upstream_5xx", 0.003),
    ]


def test_meter_only_counts_fallback_after_guard_admission(tmp_path, monkeypatch):
    from kicraft.server.spend_guard import BudgetExceeded

    client = CappedOpenRouterClient(Settings(
        api_key="k", ledger_path=tmp_path / "denied.db", project_llm_budget_usd=1e-12,
    ))
    events = []
    meter = StageMeter(events.append)
    messages = [{"role": "user", "content": "draft"}]
    monkeypatch.setattr(client_mod.requests, "post", lambda *args, **kw: pytest.fail("denied POST"))
    with meter.draft_scope("normal") as denied:
        with pytest.raises(BudgetExceeded):
            client.chat(messages, meta_ctx={"stage": "architecture", "run_id": "p-run"})
    assert denied.dispatched is False and events == []
    assert meter.snapshot()["provider_ok"] is None
    assert meter.snapshot()["execution_source"] == "not_started"

    client = CappedOpenRouterClient(Settings(api_key="k", ledger_path=tmp_path / "admitted.db"))
    monkeypatch.setattr(
        client_mod.requests, "post", lambda *args, **kw: _FakeResp([], status_code=429)
    )
    with meter.draft_scope("fallback") as fallback:
        with pytest.raises(requests.HTTPError):
            client.chat(messages, meta_ctx={"stage": "architecture", "run_id": "p-run"})
    assert fallback.ordinal == 1 and not fallback.completed
    snapshot = meter.snapshot()
    assert snapshot["provider_ok"] is False
    assert snapshot["drafts"] == 1 and snapshot["repair_attempts"] == 0
    assert snapshot["cost_usd"] == 0.0 and snapshot["uncertain_exposure_usd"] > 0.0


def test_meter_retains_completed_tool_cost_after_failed_draft(tmp_path, monkeypatch):
    client = CappedOpenRouterClient(Settings(api_key="k", ledger_path=tmp_path / "ledger.db"))
    tool_call = {"index": 0, "id": "t1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}
    responses = iter([
        _FakeResp([{"choices": [{"delta": {"tool_calls": [tool_call]}, "finish_reason": "tool_calls"}]},
                   _usage_chunk(cost=0.002)]),
        _FakeResp([{"error": {"code": 429}, "usage": {"cost": 0.003}}]),
    ])
    monkeypatch.setattr(client_mod.requests, "post", lambda *args, **kw: next(responses))
    meter = StageMeter()
    with meter.draft_scope("normal") as draft:
        with pytest.raises(requests.HTTPError) as exc:
            client.chat_with_tools(
                [{"role": "user", "content": "initial"}], tools=[], executor=lambda *args: "found",
                meta_ctx={"stage": "bom", "attempt": 1, "run_id": "p-run"},
            )
    assert draft.dispatched and not draft.completed
    assert client_mod.classify_provider_exception(exc.value)["settled_cost_usd"] == pytest.approx(0.003)
    assert meter.snapshot()["provider_ok"] is False
    assert meter.snapshot()["cost_usd"] == pytest.approx(0.005)
    assert meter.snapshot()["uncertain_exposure_usd"] == 0.0


def test_meter_combines_first_draft_and_audit_without_counting_a_repair(tmp_path, monkeypatch):
    from kicraft.server import decision_layer

    client = CappedOpenRouterClient(Settings(api_key="k", ledger_path=tmp_path / "ledger.db"))
    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: _FakeResp(_ok_chunks()))
    monkeypatch.setattr(decision_layer, "_api_key", lambda: "k")
    audit_session = types.SimpleNamespace(post=lambda *a, **kw: types.SimpleNamespace(
        status_code=200,
        json=lambda: {"answers": {}, "usage": {"cost": 2e-6}},
    ))
    meter = StageMeter()
    with meter.bind():
        with meter.draft_scope("normal") as draft:
            client.chat([{"role": "user", "content": "draft"}],
                        meta_ctx={"stage": "architecture", "run_id": "p-run", "attempt": 1})
        decision_layer.decide(
            {}, [decision_layer.Question(key="audit", prompt="Approve?", kind="noul")],
            guard=client.guard, stage="architecture", run_id="p-run", call_mode="draft_audit",
            reserve_call=lambda: 2, session=audit_session,
        )
    assert draft.ordinal == 1 and draft.completed
    assert meter.snapshot(first_draft_accepted=True, reader_contract_clean=True) == {
        "stage_drive_id": meter.stage_drive_id, "drafts": 1, "repair_attempts": 0,
        "audit_calls": 1, "reconciliation_calls": 0, "provider_ok": True,
        "first_draft_accepted": True, "execution_source": "provider",
        "reader_contract_clean": True, "cost_usd": pytest.approx(0.001002),
        "uncertain_exposure_usd": 0.0,
    }
