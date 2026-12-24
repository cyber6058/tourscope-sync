"""A paginated supplier catalog API with scripted faults.

Pages are numbered from 1. Each response carries the catalog snapshot it was cut
from. A scan is only complete when every page from 1 to the last was read from
the same snapshot and the last page reported no next page.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from .scenarios import PAGE_SIZE, SUPPLIERS, Scenario


def _snapshot_id(offers: list[dict[str, Any]]) -> str:
    raw = json.dumps(offers, sort_keys=True, ensure_ascii=True).encode()
    return "snap-" + hashlib.sha256(raw).hexdigest()[:8]


class SupplierTimeout(Exception):
    pass


class SupplierAPI:
    """In-memory stand-in for the scenario's wholesale catalog endpoints."""

    def __init__(self, scenario: Scenario):
        self.catalog = copy.deepcopy(scenario.catalog)
        self.faults = copy.deepcopy(scenario.faults)
        self._attempts: dict[tuple[str, int], int] = {}
        self._shifted: set[str] = set()
        self.calls = 0

    def page_count(self, supplier: str) -> int:
        n = len(self.catalog[supplier])
        return max(1, -(-n // PAGE_SIZE))

    def read_page(self, supplier: str, page: int) -> dict[str, Any]:
        if supplier not in self.catalog:
            raise KeyError(f"unknown supplier {supplier!r}")
        self.calls += 1
        fault = self.faults.get(supplier, {})

        key = (supplier, page)
        self._attempts[key] = self._attempts.get(key, 0) + 1
        fails = fault.get("timeouts", {}).get(page, 0)
        if self._attempts[key] <= fails:
            raise SupplierTimeout(f"{SUPPLIERS.get(supplier, supplier)} did not answer page {page} within 8 s")

        offers = self.catalog[supplier]
        last = self.page_count(supplier)
        if page < 1 or page > last:
            return {
                "supplier": supplier,
                "page": page,
                "offers": [],
                "next_page": None,
                "snapshot": _snapshot_id(offers),
                "error": f"page {page} is out of range",
            }
        chunk = copy.deepcopy(offers[(page - 1) * PAGE_SIZE : page * PAGE_SIZE])
        result = {
            "supplier": supplier,
            "page": page,
            "offers": chunk,
            "next_page": page + 1 if page < last else None,
            "snapshot": _snapshot_id(offers),
        }
        # A catalog published mid-scan: everything after the first page read
        # comes from the new snapshot.
        if "shift_after_first_page" in fault and supplier not in self._shifted:
            self._shifted.add(supplier)
            self.catalog[supplier] = copy.deepcopy(fault["shift_after_first_page"])
        return result
