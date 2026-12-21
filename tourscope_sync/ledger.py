"""Receipts: every tool result is stored once with an ID the report must cite."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Receipt:
    id: str
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    at: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "tool": self.tool, "args": self.args, "result": self.result}


class Ledger:
    def __init__(self) -> None:
        self.receipts: dict[str, Receipt] = {}
        self._n = 0

    def add(self, tool: str, args: dict[str, Any], result: dict[str, Any]) -> Receipt:
        self._n += 1
        rid = f"r{self._n:02d}"
        rec = Receipt(rid, tool, dict(args), result)
        self.receipts[rid] = rec
        return rec

    def get(self, rid: str) -> Receipt | None:
        return self.receipts.get(rid)

    def by_tool(self, tool: str) -> list[Receipt]:
        return [r for r in self.receipts.values() if r.tool == tool]

    def __len__(self) -> int:
        return len(self.receipts)
