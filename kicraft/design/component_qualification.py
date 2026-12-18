"""Versioned device evidence, separate from circuit eligibility and stock.

Candidates and decisions have separate custody. Only deployment-controlled
code should supply trusted decisions; parsed research/extraction data is a
candidate, never a decision. This module checks the binding of a decision,
not the identity of a reviewer or the truth of the cited evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Literal

from .part_identity import TPS54331_DDA_NATIVE_LAND, TPS54331_DDA_NATIVE_SYMBOL

_SCHEMA = 1


def _snapshot(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Qualification facts require string keys")
        return MappingProxyType({key: _snapshot(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_snapshot, value))
    if value is None or type(value) in (str, int, bool) or (type(value) is float and math.isfinite(value)):
        return value
    raise ValueError("Qualification facts require finite JSON values")


def _json_object(value):
    if isinstance(value, Mapping):
        return dict(value)
    return {field.name: getattr(value, field.name) for field in fields(value)}


def _digest(domain, value):
    body = json.dumps([domain, _SCHEMA, value], default=_json_object, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def _require_text(*values: str) -> None:
    if any(not value.strip() for value in values):
        raise ValueError("Qualification identifiers and evidence locators must be nonempty")


def _require_sha256(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Qualification evidence requires a lowercase SHA-256 digest")


@dataclass(frozen=True, order=True)
class ComponentBinding:
    """Exact order and CAD pair; do not infer aliases or interchangeability."""

    order: str
    symbol: str
    footprint: str

    def __post_init__(self):
        _require_text(self.order, self.symbol, self.footprint)
        object.__setattr__(self, "order", self.order.strip().casefold())


@dataclass(frozen=True)
class ManufacturerDocument:
    key: str
    publisher: str
    revision: str
    url: str
    sha256: str | None = None

    def __post_init__(self):
        _require_text(self.key, self.publisher, self.revision, self.url)
        if self.sha256 is not None:
            _require_sha256(self.sha256)


@dataclass(frozen=True, order=True)
class Citation:
    document: str
    locator: str

    def __post_init__(self):
        _require_text(self.document, self.locator)


@dataclass(frozen=True)
class FactSection:
    """Scoped structured claims and where to check them; not a circuit rating."""

    facts: Mapping[str, object]
    citations: tuple[Citation, ...]

    def __post_init__(self):
        if not self.facts or not self.citations:
            raise ValueError("Qualification sections require facts and citations")
        object.__setattr__(self, "facts", _snapshot(self.facts))
        object.__setattr__(self, "citations", tuple(sorted(set(self.citations))))


@dataclass(frozen=True)
class ComponentProposal:
    # The lineage survives CAD or order changes. Parallel, independently
    # reviewed package/CAD bindings may have distinct lineages.
    lineage: str
    version: int
    binding: ComponentBinding
    manufacturer: str
    package: str
    bundle_sha256: str
    extractor: str
    documents: tuple[ManufacturerDocument, ...]
    binding_citations: tuple[Citation, ...]
    device_facts: FactSection
    capabilities: FactSection
    local_circuitry: FactSection
    physical_obligations: FactSection
    operating_limits: FactSection

    def __post_init__(self):
        _require_text(self.lineage, self.manufacturer, self.package, self.extractor)
        _require_sha256(self.bundle_sha256)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("A qualification version must be a positive integer")
        documents = tuple(sorted(self.documents, key=lambda doc: doc.key))
        doc_keys = {doc.key for doc in documents}
        if len(doc_keys) != len(documents) or not self.binding_citations:
            raise ValueError("Qualification requires unique documents and binding citations")
        binding_citations = tuple(sorted(set(self.binding_citations)))
        sections = (self.device_facts, self.capabilities, self.local_circuitry,
                    self.physical_obligations, self.operating_limits)
        if any(citation.document not in doc_keys for citation in (
            *binding_citations, *(cite for section in sections for cite in section.citations)
        )):
            raise ValueError("Qualification citation names an absent document")
        binding_docs = {citation.document for citation in binding_citations}
        if not any(doc.publisher == self.manufacturer and doc.key in binding_docs for doc in documents):
            raise ValueError("The manufacturer must be cited for the exact order/package binding")
        object.__setattr__(self, "documents", documents)
        object.__setattr__(self, "binding_citations", binding_citations)

    def digest(self) -> str:
        return _digest("component-proposal", self)


@dataclass(frozen=True)
class QualificationReview:
    """Trusted release receipt for one exact proposal and recorded negative checks."""

    lineage: str
    version: int
    proposal_sha256: str
    reviewer: str
    review_sha256: str
    negative_tests_sha256: str

    def __post_init__(self):
        _require_text(self.reviewer)
        for digest in (self.proposal_sha256, self.review_sha256, self.negative_tests_sha256):
            _require_sha256(digest)


@dataclass(frozen=True)
class QualificationWithdrawal:
    """A trusted tombstone for a version, even if its proposal is later edited."""

    lineage: str
    version: int
    authority: str
    reason: str
    decision_sha256: str

    def __post_init__(self):
        _require_text(self.authority, self.reason)
        _require_sha256(self.decision_sha256)


QualificationStatus = Literal["proposed", "qualified", "withdrawn"]


@dataclass(frozen=True)
class QualificationEntry:
    proposal: ComponentProposal
    status: QualificationStatus
    review: QualificationReview | None
    withdrawal: QualificationWithdrawal | None


class ComponentQualifications:
    """An immutable snapshot of version history and independent release decisions."""

    def __init__(
        self,
        proposals: Iterable[ComponentProposal] = (),
        *,
        trusted_reviews: Iterable[QualificationReview] = (),
        trusted_withdrawals: Iterable[QualificationWithdrawal] = (),
    ) -> None:
        def versioned(rows):
            by_version = {}
            for row in rows:
                key = (row.lineage, row.version)
                if key in by_version:
                    raise ValueError(f"Duplicate component qualification version: {key!r}")
                by_version[key] = row
            return by_version

        candidates = versioned(proposals)
        reviews = versioned(trusted_reviews)
        withdrawals = versioned(trusted_withdrawals)
        if (reviews.keys() | withdrawals.keys()) - candidates.keys():
            raise ValueError("Qualification decision names an absent version")

        histories: dict[str, list[QualificationEntry]] = {}
        lineages: dict[ComponentBinding, str] = {}
        for key, proposal in sorted(candidates.items()):
            if lineages.setdefault(proposal.binding, proposal.lineage) != proposal.lineage:
                raise ValueError("An exact order and CAD pair cannot belong to multiple lineages")
            review = reviews.get(key)
            withdrawal = withdrawals.get(key)
            status: QualificationStatus = "proposed"
            if withdrawal is not None:
                status = "withdrawn"
            elif (
                review is not None
                and review.proposal_sha256 == proposal.digest()
                and review.reviewer.strip().casefold() != proposal.extractor.strip().casefold()
                and all(doc.sha256 is not None for doc in proposal.documents)
            ):
                status = "qualified"
            histories.setdefault(proposal.lineage, []).append(QualificationEntry(proposal, status, review, withdrawal))
        self._histories = MappingProxyType({key: tuple(rows) for key, rows in histories.items()})
        self._lineages = MappingProxyType(lineages)

    def history(self, lineage: str) -> tuple[QualificationEntry, ...]:
        return self._histories.get(lineage, ())

    def _latest(self, binding: ComponentBinding) -> QualificationEntry | None:
        lineage = self._lineages.get(binding)
        return self._histories[lineage][-1] if lineage is not None else None

    def qualified(self, binding: ComponentBinding) -> ComponentProposal | None:
        entry = self._latest(binding)
        if entry and entry.status == "qualified" and entry.proposal.binding == binding:
            return entry.proposal
        return None

    def dependency_digest(self, bindings: Iterable[ComponentBinding]) -> str:
        """Bind exact selections to current material decisions, including absence.

        A newer proposal supersedes its lineage even when it changes order or
        CAD: a receipt for the old binding must never silently retain approval.
        Unrelated lineages and ordering/quantity of equivalent bindings do not
        affect the receipt; the graph/inventory receipts cover those separately.
        """
        return _digest("component-dependencies", [(key, self._latest(key)) for key in sorted(set(bindings))])


# Deliberately a proposal: legacy recipe/package review did not pin the primary
# document bytes or issue the separate Phase J review and negative-test receipts.
_TI_DATASHEET = ManufacturerDocument(
    "ti-datasheet", "Texas Instruments", "SLVS839H", "https://www.ti.com/lit/ds/symlink/tps54331.pdf",
)


def _ti_section(facts: Mapping[str, object], locator: str) -> FactSection:
    return FactSection(facts, (Citation(_TI_DATASHEET.key, locator),))


COMPONENT_QUALIFICATIONS = ComponentQualifications((
    ComponentProposal(
        lineage="ti-tps54331ddar-dda-no-vip", version=1,
        binding=ComponentBinding("TPS54331DDAR", TPS54331_DDA_NATIVE_SYMBOL, TPS54331_DDA_NATIVE_LAND),
        manufacturer="Texas Instruments", package="SO PowerPAD, 8-pin DDA",
        bundle_sha256="1db70f24a28e264a8f56df0757b738e37f8baa672dadf813175a2d8fa2a5fb0a",
        extractor="Phase J transcription from existing public records",
        documents=(_TI_DATASHEET,),
        binding_citations=(Citation(_TI_DATASHEET.key, "Package Option Addendum; pp. 35–37 DDA drawings"),),
        device_facts=_ti_section({"pins": {
            "boot": "1", "vin": "2", "enable": "3", "soft_start": "4", "feedback": "5",
            "compensation": "6", "ground": "7", "switch": "8", "powerpad": "9",
        }}, "§5 Pin Configuration and Functions; PowerPAD land in 4208951-5/D"),
        capabilities=_ti_section({"topology": "asynchronous-step-down", "feedback_adjustable": True},
                                 "§7 and §8.2"),
        local_circuitry=_ti_section({
            "bootstrap": {"between": ("boot", "switch"), "capacitance_uf": 0.1},
            "catch_diode": {"anode": "ground", "cathode": "switch"},
        }, "§8.2 Typical Application"),
        physical_obligations=_ti_section({
            "ground_contacts": ("7", "9"), "adjacent_ground_vias": True,
            "keep_input_and_catch_diode_loop_local": True,
        }, "§8.4.1 Layout Guidelines and pp. 35–37 DDA drawings"),
        operating_limits=_ti_section({"vin_operating_v": (3.5, 28.0), "enable_absolute_max_v": 6.0},
                                     "§6.1 and §6.3; absolute maximum is not an operating setpoint"),
    ),
))
