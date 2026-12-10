"""Typed decisions from Jev (TypeSafe System One) through OpenRouter.

A language model asked to *write* a design produces prose that has to be parsed and repaired; a
decision model asked to *decide* among stated alternatives produces a value with a calibrated
probability, and a value can be checked. This module is the client for that second shape.

The transport is OpenRouter's decisions endpoint, because that is where the account already
authenticates, bills and rate-limits:

* ``POST {base}/api/alpha/decisions`` with ``{"model": "typesafe/jev-1.13", "state": ...,
  "questions": {<id>: <question>}}``;
* Jev refuses the ordinary ``/chat/completions`` route (it returns no free-form text at all), so
  a decision can never be smuggled in as a chat call.

Three primitives, and nothing else — ``noul`` (yes/no, answered as the probability of yes),
``choice`` (one of a closed set, answered with the full distribution) and ``score`` (an ordered
rubric, answered with a probability-weighted value). Every answer carries the probability
distribution it came from, and the confidence derived from it, so a caller can act on a decision
only when the model is sure and ask a human otherwise.

The call goes through the same spend guard and ledger as every other model call in KiCraft, and
the price is input-only ($0.042 / 1M tokens for Jev 1.13), so a draft audit over a 10 KB state
costs a fraction of a cent.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Sequence

import requests

from . import stage_meter

QuestionKind = Literal["noul", "choice", "score"]

#: Jev 1.13 through OpenRouter. Not listed in the public model catalogue (the account resolves it
#: directly), and rejected on /chat/completions, so the id is pinned here deliberately.
DEFAULT_MODEL = "typesafe/jev-1.13"
DEFAULT_TIMEOUT_S = 60.0
# The pinned Jev 1.13 endpoint is documented above as input-only at $0.042/M.
# An unrecognized model has no reviewed bounded-price contract.
_INPUT_PRICE_PER_MILLION = {DEFAULT_MODEL: 0.042}
DECISIONS_PATH = "/api/alpha/decisions"


class DecisionUnavailable(RuntimeError):
    """No decision could be taken: no key, no endpoint, or an unusable response."""


@dataclass(frozen=True)
class Question:
    """One typed question about the state.

    ``kind`` maps to the Jev primitive: ``noul`` (yes/no), ``choice`` (closed set),
    ``score`` (ordered rubric). ``options`` is the closed set for a choice and the ordered levels
    for a score; each may carry a short description, which Jev uses as the rubric.
    """

    key: str
    prompt: str
    kind: QuestionKind
    options: tuple[str, ...] = ()
    descriptions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind == "choice" and not self.options:
            raise ValueError(f"choice question {self.key!r} needs options")
        if self.kind == "score" and len(self.options) < 2:
            raise ValueError(f"score question {self.key!r} needs at least two levels")
        if self.kind == "score" and len(self.options) > 10:
            raise ValueError(f"score question {self.key!r} accepts at most ten levels")
        if self.kind == "noul" and self.options:
            raise ValueError(f"noul question {self.key!r} takes no options")

    def payload(self) -> dict:
        """The question as Jev states it: type, instructions, criteria."""
        if self.kind == "choice":
            criteria = {
                option: self.descriptions.get(option) for option in self.options
            }
        elif self.kind == "score":
            criteria = list(self.options)
        else:
            criteria = None
        body: dict[str, Any] = {"type": self.kind, "instructions": self.prompt}
        if criteria is not None:
            body["criteria"] = criteria
        return body


@dataclass(frozen=True)
class Answer:
    """One typed answer, with the distribution it came from and its confidence (0.0-1.0)."""

    key: str
    kind: QuestionKind
    value: Any
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    probability: float | None = None

    def is_confident(self, threshold: float) -> bool:
        return self.confidence >= threshold


def _normalized_confidence(probabilities: Mapping[str, float]) -> float:
    """TypeSafe's confidence rule: how far the peak stands above a uniform distribution.

    ``(n * peak - 1) / (n - 1)``, clamped to 0..1. A uniform distribution scores 0 (the answer
    is a coin toss among the options) and a single certain option scores 1. Jev reports
    ``confidence`` itself for choice/score answers; this reproduces it for a noul, whose answer
    carries only the probability of yes.
    """
    values = [float(value) for value in probabilities.values()]
    count = len(values)
    if count < 2:
        return 1.0 if count == 1 else 0.0
    peak = max(values)
    return max(0.0, min(1.0, (count * peak - 1) / (count - 1)))


def _base_url() -> str:
    explicit = os.environ.get("KICRAFT_JEV_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    try:
        from .config import Settings

        base = Settings.from_env().base_url or "https://openrouter.ai/api/v1"
    except Exception:  # pragma: no cover - configuration failure is reported below
        base = "https://openrouter.ai/api/v1"
    return base.rstrip("/")[: -len("/api/v1")].rstrip("/") if base.endswith("/api/v1") else base


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY") or ""
    if key:
        return key
    try:
        from .config import Settings

        return Settings.from_env().api_key or ""
    except Exception:  # pragma: no cover
        return ""


def endpoint() -> str:
    return f"{_base_url()}{DECISIONS_PATH}"


def parse_answers(payload: Mapping[str, Any], questions: Sequence[Question]) -> list[Answer]:
    """Typed answers from a decisions response; a malformed answer is dropped, never guessed.

    Dropping is deliberate: an unanswered question must read as "no decision", because callers
    auto-apply confident answers.
    """
    by_key = {question.key: question for question in questions}
    rows = payload.get("answers")
    if not isinstance(rows, Mapping):
        return []
    answers: list[Answer] = []
    for key, row in rows.items():
        question = by_key.get(str(key))
        if question is None or not isinstance(row, Mapping):
            continue
        kind = str(row.get("type") or "")
        if kind != question.kind:
            continue
        if question.kind == "noul":
            try:
                probability = float(row.get("noul"))
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(probability):
                continue
            probability = max(0.0, min(1.0, probability))
            distribution = {"yes": probability, "no": 1.0 - probability}
            answers.append(
                Answer(
                    key=str(key),
                    kind="noul",
                    value=probability >= 0.5,
                    confidence=_normalized_confidence(distribution),
                    probabilities=distribution,
                    probability=probability,
                )
            )
            continue
        raw_probabilities = row.get("probabilities")
        if raw_probabilities is not None and not isinstance(raw_probabilities, Mapping):
            continue
        raw_probabilities = raw_probabilities or {}
        try:
            if any(not isinstance(value, (int, float)) for value in raw_probabilities.values()):
                continue
            probabilities = {str(option): float(value) for option, value in raw_probabilities.items()}
        except (TypeError, ValueError, OverflowError):
            continue
        if any(not math.isfinite(value) for value in probabilities.values()):
            continue
        try:
            confidence = float(row.get("confidence"))
        except (TypeError, ValueError):
            confidence = _normalized_confidence(probabilities)
        except OverflowError:
            continue
        if not math.isfinite(confidence):
            continue
        confidence = max(0.0, min(1.0, confidence))
        if question.kind == "choice":
            choice = row.get("choice")
            if not isinstance(choice, str) or choice not in question.options:
                continue
            answers.append(
                Answer(
                    key=str(key),
                    kind="choice",
                    value=choice,
                    confidence=confidence,
                    probabilities=probabilities,
                )
            )
            continue
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(score):
            continue
        answers.append(
            Answer(
                key=str(key),
                kind="score",
                value=max(0.0, min(float(len(question.options) - 1), score)),
                confidence=confidence,
                probabilities=probabilities,
            )
        )
    return answers


def decide(
    state: Any,
    questions: Sequence[Question],
    *,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT_S,
    guard=None,
    run_id: str | None = None,
    stage: str | None = None,
    recorder=None,
    reserve_call=None,
    call_mode: str = "decision",
    session: requests.Session | None = None,
) -> list[Answer]:
    """Take one decision over ``state``: every question answered in a single pass.

    ``recorder`` observes raw response usage. The spend guard settles the reservation here;
    observers must not bill the call again.
    """
    questions = list(questions)
    if not questions:
        return []
    key = _api_key()
    if not key:
        raise DecisionUnavailable("no OpenRouter API key is configured")
    body = {
        "model": model,
        "state": state if isinstance(state, (str, list, dict)) else str(state),
        "questions": {question.key: question.payload() for question in questions},
    }
    if guard is None or not all(callable(getattr(guard, name, None)) for name in (
        "reserve", "settle_reservation", "mark_uncertain",
    )):
        raise DecisionUnavailable("a reservation-capable spend guard is required for decision calls")
    price = _INPUT_PRICE_PER_MILLION.get(model)
    if price is None:
        raise DecisionUnavailable(f"no bounded decision pricing is configured for {model!r}")
    # One UTF-8 byte per input token is a conservative tokenizer-independent
    # bound; this endpoint's documented Jev 1.13 pricing is input-only.
    input_bytes = len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    url = endpoint()
    ceiling_usd = max(1, input_bytes) * price / 1_000_000
    reservation = guard.reserve(ceiling_usd, run_id)
    attempt = 1
    if reserve_call is not None:
        try:
            admitted = reserve_call()
        except BaseException:
            guard.settle_reservation(
                reservation, model, 0, 0, 0.0,
                meta={"run_id": run_id, "stage": stage, "phase": "decision_not_dispatched"},
            )
            raise
        if not admitted:
            guard.settle_reservation(
                reservation, model, 0, 0, 0.0,
                meta={"run_id": run_id, "stage": stage, "phase": "decision_not_dispatched"},
            )
            raise DecisionUnavailable("decision call budget exhausted")
        if isinstance(admitted, int) and not isinstance(admitted, bool):
            attempt = admitted
    started = time.monotonic()
    drive_id = stage_meter.current_drive_id()

    def record(outcome, *, response=None, usage=None, cost=None, exc=None, generation_id=None):
        if not stage or not callable(getattr(guard, "record_stage_attempt", None)):
            return
        from .client import classify_provider_exception

        error = exc or requests.HTTPError(response=response)
        error._kicraft_request_id = generation_id
        facts = classify_provider_exception(error)
        usage = usage or {}
        try:
            guard.record_stage_attempt(
                run_id=run_id, stage=stage, attempt=attempt, call_mode=call_mode,
                model=model, provider="OpenRouter", outcome=outcome,
                http_status=getattr(response, "status_code", facts["http_status"]),
                error_code=facts["error_code"], request_id=facts["request_id"],
                wall_s=time.monotonic() - started,
                input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                cost_usd=cost,
                **({"stage_drive_id": drive_id} if drive_id is not None else {}),
            )
        except Exception:
            pass

    http = session or requests
    try:
        stage_meter.decision_dispatched(call_mode)
        response = http.post(
            url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=timeout,
        )
    except BaseException as exc:
        stage_meter.mark_post_uncertain(guard, reservation, ceiling_usd)
        record("transport_error", exc=exc)
        if isinstance(exc, requests.RequestException):
            raise DecisionUnavailable("the decisions endpoint could not be reached") from exc
        raise
    if response.status_code >= 400:
        stage_meter.mark_post_uncertain(guard, reservation, ceiling_usd)
        from .client import classify_provider_exception
        failure = classify_provider_exception(requests.HTTPError(response=response))
        record(failure["failure_kind"], response=response)
        raise DecisionUnavailable(f"the decisions endpoint refused the request ({response.status_code})")
    try:
        payload = response.json()
    except BaseException as exc:
        stage_meter.mark_post_uncertain(guard, reservation, ceiling_usd)
        if not isinstance(exc, ValueError):
            record("transport_error", response=response, exc=exc)
            raise
        record("invalid_json", response=response)
        raise DecisionUnavailable("the decisions endpoint returned no JSON") from exc
    if not isinstance(payload, Mapping):
        stage_meter.mark_post_uncertain(guard, reservation, ceiling_usd)
        record("invalid_response", response=response)
        raise DecisionUnavailable("the decisions payload is not an object")
    usage = payload.get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    cost = stage_meter.reported_cost(usage)
    if cost is not None:
        in_tok, out_tok = usage.get("input_tokens"), usage.get("output_tokens")
        in_tok = in_tok if isinstance(in_tok, int) and in_tok >= 0 else 0
        out_tok = out_tok if isinstance(out_tok, int) and out_tok >= 0 else 0
        stage_meter.settle_post(
            guard, reservation, model, in_tok, out_tok, cost,
            meta={"run_id": run_id, "stage": stage, "phase": "decision",
                  "attempt": attempt, "call_mode": call_mode, "model": model},
        )
    else:
        stage_meter.mark_post_uncertain(guard, reservation, ceiling_usd)
    record("decision", response=response, usage=usage, cost=cost,
           generation_id=payload.get("id"))
    if recorder is not None and usage:
        recorder(usage)
    return parse_answers(payload, questions)


def by_key(answers: Iterable[Answer]) -> dict[str, Answer]:
    return {answer.key: answer for answer in answers}
