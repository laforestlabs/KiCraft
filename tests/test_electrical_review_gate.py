"""Layer-4 fab gate: _maybe_electrical_review (cost-gated, fail-soft)."""
from __future__ import annotations

import json

import kicraft.server.client as _client_mod
import kicraft.server.config as _config_mod
from kicraft.design.cli_app import _maybe_electrical_review
from kicraft.design.models import (
    BOM,
    BomPart,
    ConversationState,
    NetConnection,
    PinEndpoint,
)
from kicraft.server.config import Settings


class _Fake:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, **kw):
        return {"text": self.reply, "cost_usd": 0.01}


def _state():
    return ConversationState.model_validate({
        "intent": {"goal": "Review a resistor circuit"},
        "functional_spec": {"blocks": []},
        "architecture": {"sheets": [{"name": "A", "stem": "A", "function": "circuit"}],
                         "power_nets": ["+3V3"], "inter_sheet_nets": []},
        "bom": {
            "parts": [{"ref": "U1", "value": "10k", "symbol": "Device:R",
                       "footprint": "Resistor_SMD:R_0603_1608Metric", "sheet": "A"}],
            "connections": [{"net_name": "+3V3", "sheet": "A",
                             "endpoints": [{"ref": "U1", "pin": "1"}]}],
            "no_connect_pins": [{"ref": "U1", "pin": "2"}],
        },
    })


def _enable(monkeypatch, reply):
    monkeypatch.setenv("KICRAFT_ELECTRICAL_REVIEW", "1")
    monkeypatch.setattr(_config_mod.Settings, "from_env",
                        classmethod(lambda cls, **k: Settings(api_key="x")))
    monkeypatch.setattr(_client_mod, "make_client", lambda s=None: _Fake(reply))


def test_gate_disabled_when_env_off(monkeypatch, tmp_path):
    # Explicit opt-out short-circuits before any client/Settings access.
    monkeypatch.setenv("KICRAFT_ELECTRICAL_REVIEW", "0")
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is False and r["blocked"] is False


def test_gate_on_by_default(monkeypatch, tmp_path):
    # No env var set -> the gate runs (on by default).
    monkeypatch.delenv("KICRAFT_ELECTRICAL_REVIEW", raising=False)
    monkeypatch.setattr(_config_mod.Settings, "from_env",
                        classmethod(lambda cls, **k: Settings(api_key="x")))
    monkeypatch.setattr(_client_mod, "make_client",
                        lambda s=None: _Fake(json.dumps({"findings": []})))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is True and r["blocked"] is False


def test_gate_skips_when_no_connections(monkeypatch, tmp_path):
    empty = ConversationState(bom=BOM(parts=[], connections=[]))
    r = _maybe_electrical_review(empty, tmp_path)
    assert r["ran"] is False


def test_gate_fail_soft_without_api_key(monkeypatch, tmp_path):
    # On by default, but no API key -> Settings.from_env raises SystemExit, which
    # MUST be caught so a keyless build never crashes.
    monkeypatch.delenv("KICRAFT_ELECTRICAL_REVIEW", raising=False)

    def _no_key(cls, **k):
        raise SystemExit("OPENROUTER_API_KEY is not set")

    monkeypatch.setattr(_config_mod.Settings, "from_env", classmethod(_no_key))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is False and r["blocked"] is False


def test_gate_blocks_on_blocker(monkeypatch, tmp_path):
    # Blocker-eligible category, corroborated (the _Fake returns the same reply on
    # both passes -> they agree) -> the gate blocks.
    _enable(monkeypatch, json.dumps({"findings": [
        {"severity": "blocker", "area": "current-limit",
         "issue": "U1 SENSE tied to GND, no current limit", "suggestion": "add Rsense"}]}))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is True and r["blocked"] is True
    assert r["findings"][0]["severity"] == "blocker"


def test_gate_terminals_intent_never_blocks(monkeypatch, tmp_path):
    # The gate's own never-a-blocker example: screw-vs-binding-post terminals. The
    # clamp demotes it to a warning BEFORE corroboration -> the board ships.
    _enable(monkeypatch, json.dumps({"findings": [
        {"severity": "blocker", "area": "intent-mismatch",
         "issue": "TB1 uses screw terminals instead of binding posts", "suggestion": "swap"}]}))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is True and r["blocked"] is False
    assert r["findings"][0]["severity"] == "warning"


def test_gate_passes_on_clean_or_warnings(monkeypatch, tmp_path):
    _enable(monkeypatch, json.dumps({"findings": [
        {"severity": "warning", "area": "esd", "issue": "no TVS", "suggestion": "add"}]}))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is True and r["blocked"] is False


def test_gate_fail_soft_on_infra_error(monkeypatch, tmp_path):
    # Enabled, but the client/settings blow up -> must NOT block (ran False).
    monkeypatch.setenv("KICRAFT_ELECTRICAL_REVIEW", "1")

    def _boom(cls, **k):
        raise RuntimeError("no API key")

    monkeypatch.setattr(_config_mod.Settings, "from_env", classmethod(_boom))
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is False and r["blocked"] is False


def test_gate_fail_soft_on_bad_model_output(monkeypatch, tmp_path):
    _enable(monkeypatch, "not json at all")   # review_design fails closed (ok=False)
    r = _maybe_electrical_review(_state(), tmp_path)
    assert r["ran"] is False and r["blocked"] is False


def test_incomplete_evidence_never_calls_provider(monkeypatch, tmp_path):
    _enable(monkeypatch, '{"findings":[]}')
    state = _state()
    state.architecture = None
    def forbidden(*args, **kwargs):
        raise AssertionError("Provider must not see incomplete evidence")
    monkeypatch.setattr(_client_mod, "make_client", forbidden)
    result = _maybe_electrical_review(state, tmp_path)
    assert result["ran"] is False
    assert result["semantic_clean"] is None
    assert state.review_coverage.complete is False
    assert "ARCHITECTURE" in " ".join(state.review_coverage.omitted_mandatory)


def test_schema_failure_is_not_a_clean_review(monkeypatch, tmp_path):
    _enable(monkeypatch, "not json")
    result = _maybe_electrical_review(_state(), tmp_path)
    assert result["provider_ok"] is True
    assert result["schema_ok"] is False
    assert result["semantic_clean"] is None


# --------------------------------------------------------------------------- #
# A3: surface >=WARNING findings into user-facing state
# --------------------------------------------------------------------------- #
from kicraft.design.cli_app import _persist_review_outcome


def _saved_review(state, path, findings):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state.model_dump_json())
    state = type(state).model_validate_json(path.read_bytes())
    _persist_review_outcome(state, path, {"ran": True, "findings": findings},
                            cost_usd=0.02, wall_s=1)
    return type(state).model_validate_json(path.read_bytes())


def test_surface_review_findings_copies_warnings_to_assumptions(tmp_path):
    st = _state()
    sp = tmp_path / ".kicraft" / "state.json"
    findings = [
        {"severity": "note", "area": "nitpick", "issue": "tiny", "category": "other"},
        {"severity": "warning", "area": "decoupling", "issue": "U1 bulk cap small",
         "suggestion": "use 22uF", "category": "other"},
    ]
    st = _saved_review(st, sp, findings)
    # note dropped; warning surfaced with its fix; persisted to disk.
    assert any("U1 bulk cap small" in a and "22uF" in a for a in st.bom.assumptions)
    assert not any("tiny" in a for a in st.bom.assumptions)
    assert sp.exists() and "U1 bulk cap small" in sp.read_text()


def test_surface_review_findings_escalates_programming_path_to_open_question(tmp_path):
    st = _state()
    sp = tmp_path / ".kicraft" / "state.json"
    findings = [{"severity": "warning", "area": "programming",
                 "issue": "U1 has no first-flash path", "category": "programming-path"}]
    st = _saved_review(st, sp, findings)
    assert any("first-flash" in a for a in st.bom.assumptions)
    qs = [q for q in st.open_questions if q.stage == "review"]
    assert qs and any("first-flash" in q.text for q in qs)


def test_surface_review_findings_is_idempotent(tmp_path):
    st = _state()
    sp = tmp_path / ".kicraft" / "state.json"
    findings = [{"severity": "blocker", "area": "current-limit",
                 "issue": "R5 missing", "category": "current-limit"}]
    st = _saved_review(st, sp, findings)
    st = _saved_review(st, sp, findings)  # rebuild: must not duplicate
    assert sum("R5 missing" in a for a in st.bom.assumptions) == 1
    assert sum("R5 missing" in q.text for q in st.open_questions) == 1
