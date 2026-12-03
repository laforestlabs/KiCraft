"""Drive-local measurements of actual provider dispatch and spend settlement."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, TypedDict

DraftPurpose = Literal["normal", "corrective", "serialization", "fallback"]
ExecutionSource = Literal["provider", "deterministic", "mixed", "reused", "manual", "not_started"]


class StageMeterSnapshot(TypedDict):
    stage_drive_id: str
    drafts: int
    repair_attempts: int
    audit_calls: int
    reconciliation_calls: int
    provider_ok: bool | None
    first_draft_accepted: bool | None
    execution_source: ExecutionSource
    reader_contract_clean: bool | None
    cost_usd: float
    uncertain_exposure_usd: float


@dataclass
class DraftScope:
    """One logical invocation, including all its POST retries and tool rounds."""

    purpose: DraftPurpose
    ordinal: int | None = None
    completed: bool = False

    @property
    def dispatched(self) -> bool:
        return self.ordinal is not None


_active_meter: ContextVar[StageMeter | None] = ContextVar("stage_meter", default=None)
_active_draft: ContextVar[tuple[StageMeter, DraftScope] | None] = ContextVar("stage_draft", default=None)
_log = logging.getLogger(__name__)


class StageMeter:
    """One drive, independent of the runtime's admission budget and other drives."""

    def __init__(self, on_dispatch: Callable[[StageMeterSnapshot], None] | None = None):
        self.stage_drive_id = uuid.uuid4().hex
        self._on_dispatch = on_dispatch
        self._drafts = 0
        self._repair_attempts = 0
        self._audit_calls = 0
        self._reconciliation_calls = 0
        self._completed_draft = False
        self._cost_usd = 0.0
        self._uncertain_exposure_usd = 0.0

    @contextmanager
    def bind(self) -> Iterator[StageMeter]:
        token = _active_meter.set(self)
        try:
            yield self
        finally:
            _active_meter.reset(token)

    @contextmanager
    def draft_scope(self, purpose: DraftPurpose) -> Iterator[DraftScope]:
        """Bind a runtime-chosen purpose; only the transport can mark it dispatched."""
        draft = DraftScope(purpose)
        with self.bind():
            token = _active_draft.set((self, draft))
            try:
                yield draft
            finally:
                _active_draft.reset(token)

    def snapshot(
        self,
        *,
        execution_source: ExecutionSource | None = None,
        first_draft_accepted: bool | None = None,
        reader_contract_clean: bool | None = None,
    ) -> StageMeterSnapshot:
        if execution_source is None:
            execution_source = (
                "provider" if self._drafts or self._audit_calls or self._reconciliation_calls else "not_started"
            )
        return {
            "stage_drive_id": self.stage_drive_id,
            "drafts": self._drafts,
            "repair_attempts": self._repair_attempts,
            "audit_calls": self._audit_calls,
            "reconciliation_calls": self._reconciliation_calls,
            "provider_ok": self._completed_draft if self._drafts else None,
            "first_draft_accepted": first_draft_accepted if self._drafts else None,
            "execution_source": execution_source,
            "reader_contract_clean": reader_contract_clean,
            "cost_usd": self._cost_usd,
            "uncertain_exposure_usd": self._uncertain_exposure_usd,
        }

    def _notify_dispatch(self) -> None:
        if self._on_dispatch is not None:
            try:
                self._on_dispatch(self.snapshot())
            except Exception:
                # Progress reporting cannot cancel an admitted POST before dispatch.
                _log.exception("Stage provider dispatch observer failed")


def current_stage_meter() -> StageMeter | None:
    return _active_meter.get()


def current_drive_id() -> str | None:
    meter = current_stage_meter()
    return meter.stage_drive_id if meter is not None else None


def chat_dispatched() -> None:
    scope = _active_draft.get()
    if scope is None:
        return
    meter, draft = scope
    if meter is _active_meter.get() and not draft.dispatched:
        meter._drafts += 1
        draft.ordinal = meter._drafts
        if draft.purpose in {"corrective", "serialization"}:
            meter._repair_attempts += 1
        meter._notify_dispatch()


def draft_completed() -> None:
    scope = _active_draft.get()
    if scope is not None:
        meter, draft = scope
        if meter is _active_meter.get() and draft.dispatched:
            draft.completed = True
            meter._completed_draft = True


def decision_dispatched(call_mode: str) -> None:
    meter = _active_meter.get()
    if meter is None:
        return
    if call_mode == "draft_audit":
        meter._audit_calls += 1
    elif call_mode == "name_reconciliation":
        meter._reconciliation_calls += 1
    else:
        return
    meter._notify_dispatch()


def reported_cost(usage: Mapping) -> float | None:
    """Return a positive receipt; absent, zero or malformed costs retain exposure."""
    raw = usage.get("cost")
    if isinstance(raw, bool):
        return None
    try:
        cost = float(raw or 0.0)
    except (TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost > 0.0 else None


def settle_post(guard, reservation: str, model: str, in_tok: int, out_tok: int, cost: float, *, meta: dict) -> None:
    meter = _active_meter.get()
    if meter is not None:
        meta = {**meta, "stage_drive_id": meter.stage_drive_id}
    guard.settle_reservation(reservation, model, in_tok, out_tok, cost, meta=meta)
    if meter is not None:
        meter._cost_usd += cost


def mark_post_uncertain(guard, reservation: str, ceiling_usd: float, minimum_usd: float = 0.0) -> None:
    guard.mark_uncertain(reservation, minimum_usd)
    meter = _active_meter.get()
    if meter is not None:
        meter._uncertain_exposure_usd += max(ceiling_usd, minimum_usd)
