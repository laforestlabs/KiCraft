"""A sourcing pass's dated assembly and retail observations."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import isfinite

CATALOG_MAX_AGE_DAYS = 8
DEFAULT_ASSEMBLY_FLOOR = 100
AS_OF_ENV = "KICRAFT_INVENTORY_AS_OF"


def observation_time() -> float:
    configured = os.environ.get(AS_OF_ENV)
    if configured is None:
        return time.time()
    value = float(configured)
    if not isfinite(value) or value <= 0 or value > time.time():
        raise ValueError(f"{AS_OF_ENV} must be a past Unix timestamp")
    return value


def assembly_floor() -> int:
    try:
        return int(os.environ.get("KICRAFT_BOM_STOCK_FLOOR", "") or DEFAULT_ASSEMBLY_FLOOR)
    except ValueError:
        return DEFAULT_ASSEMBLY_FLOOR


def identity_key(value: object) -> str:
    """Case and surrounding whitespace are not order-code distinctions."""
    return str(value or "").strip().casefold()


@dataclass(frozen=True)
class ExactObservation:
    assembly: dict | None
    retail: dict | None

    def identity_conflict(self, code: str, mpn: str | None) -> str | None:
        expected = identity_key(mpn)
        assembly_order = identity_key((self.assembly or {}).get("model"))
        retail_order = identity_key((self.retail or {}).get("product_model"))
        retail_code = identity_key((self.retail or {}).get("product_code"))
        if retail_code and retail_code != identity_key(code):
            return "retail product code differs from the selected code"
        if self.assembly is not None and expected and assembly_order != expected:
            return f"assembly MPN {(self.assembly or {}).get('model')!r} differs from {mpn!r}"
        if retail_order and (expected or assembly_order) and retail_order != (expected or assembly_order):
            return f"retail MPN {(self.retail or {}).get('product_model')!r} differs from the selected MPN"
        return None

    def proves_retail_order(self, code: str, mpn: str) -> bool:
        return bool(
            self.retail and identity_key(mpn)
            and identity_key(self.retail.get("product_code")) == identity_key(code)
            and identity_key(self.retail.get("product_model")) == identity_key(mpn)
        )


class InventoryContext:
    """Read-only assembly snapshot and one retail observation per exact code.

    Use ``session`` across candidate selection and all follow-on checks. The
    supplier observations are not part of a design graph and never mutate it.
    """

    def __init__(self, *, as_of: float | None = None, cached_retail=None,
                 catalog=None, storefront=None):
        from . import jlcparts, lcsc_retail

        self.catalog = jlcparts if catalog is None else catalog
        self.storefront = lcsc_retail if storefront is None else storefront
        self._fixed_as_of = as_of
        self.as_of = observation_time() if as_of is None else as_of
        self.assembly_floor = assembly_floor()
        self.retail_floor = self.storefront.retail_floor()
        self.retail_enabled = self.storefront.enabled() or cached_retail is not None
        self._provided_retail = cached_retail
        self._cached_retail = cached_retail
        self._shared_cache = self.storefront is lcsc_retail
        self._cache_only = self._shared_cache and (
            as_of is not None or lcsc_retail.configured_cache_only()
        )
        self._snapshot = None
        self._active = False
        self._assembly: dict[str, dict | None] = {}
        self._retail: dict[str, dict | None] = {}
        self._searched: dict[tuple[str, int, bool], list[dict]] = {}

    @contextmanager
    def session(self):
        if self._active:
            yield self
            return
        # Start a new observation pass rather than mix rows from replaced dumps.
        self._assembly.clear()
        self._retail.clear()
        self._searched.clear()
        if self._fixed_as_of is None:
            self.as_of = observation_time()
        if self._provided_retail is None and self._shared_cache and self.retail_enabled:
            self._cached_retail = self.storefront.read_cache()
        open_snapshot = getattr(self.catalog, "read_snapshot", None)
        with open_snapshot(as_of=self.as_of) if open_snapshot else nullcontext() as snapshot:
            self._snapshot = snapshot
            self._active = True
            try:
                yield self
            finally:
                self._active = False

    @property
    def catalog_provenance(self) -> dict:
        if self._snapshot is None:
            return {"age_days": self.catalog.dump_age_days()}
        return self._snapshot.provenance()

    @property
    def catalog_age_days(self) -> float | None:
        return self.catalog_provenance["age_days"]

    def available(self) -> bool:
        return self.catalog.available()

    def lookup(self, code: str) -> dict | None:
        if code not in self._assembly:
            self._assembly[code] = self.catalog.lookup(code)
        return self._assembly[code]

    def search(self, query: str, limit: int = 10, *, strict: bool = False) -> list[dict]:
        key = query, limit, strict
        if key not in self._searched:
            self._searched[key] = (
                self.catalog.search(query, limit=limit, strict=True) if strict
                else self.catalog.search(query, limit=limit)
            )
        return self._searched[key]

    def exact_models(self, query: str, limit: int = 10) -> list[dict]:
        """Use indexed lookup when available; don't treat family matches as orders."""
        lookup = getattr(self.catalog, "exact_models", None)
        if lookup is not None:
            return lookup(query, limit=limit)
        return [row for row in self.search(query, limit)
                if identity_key(row.get("model")) == identity_key(query)]

    def parameters(self, code: str) -> dict | None:
        return self.catalog.parameters(code)

    def retail(self, code: str) -> dict | None:
        if self.retail_enabled and code not in self._retail:
            try:
                if self._cached_retail is None and self._cache_only:
                    self._cached_retail = self.storefront.read_cache()
                reading = (
                    self.storefront.cached_observation(code, as_of=self.as_of, entries=self._cached_retail)
                    if self._cached_retail is not None else None
                )
                if reading is None and not (self._cache_only or self._provided_retail is not None):
                    reading = self.storefront.stock(code)
                self._retail[code] = reading
            except self.storefront.RetailUnavailable:
                self._retail[code] = None
        return self._retail.get(code)

    def retail_verdict(self, code: str, *, picky: bool) -> tuple[str, dict | None]:
        if not self.retail_enabled:
            return "off", None
        info = self.retail(code)
        if info is None:
            return "unverified", None
        need = max(info["min_buy"], self.retail_floor if picky else 1)
        return ("ok" if info["stock"] >= need else "dry"), info

    def exact(self, code: str) -> ExactObservation:
        return ExactObservation(self.lookup(code), self.retail(code))
