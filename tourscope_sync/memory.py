"""Long-lived agent memory: owner rules, supplier quirks and declined products.

The seed below is what the shop owner and earlier runs taught the agent. Each run
starts from a copy, may add notes through the `remember` tool, and the server
keeps the updated copy between runs in the same session.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .scenarios import DECLINED

SEED: dict[str, Any] = {
    "owner_rules": [
        "Cost changes within 5% may be applied without asking. Larger ones need my approval.",
        "Pause a listing at once when the supplier marks it retired or sold out.",
        "Never list a new product, delist one or change a currency without my approval.",
        "Do not tell me we are in sync unless every page of that supplier was read.",
    ],
    "supplier_notes": {
        "harbor": ["Two pages of offers; descriptions are written by the supplier's sales team."],
        "rail": ["Page 2 timed out on 2026-12-14 and answered on the second try. Retry a timed-out page once."],
        "spring": ["Publishes catalog updates during the evening; if pages disagree, rescan from page 1."],
    },
    "declined": dict(DECLINED),
}


class Memory:
    def __init__(self, data: dict[str, Any] | None = None):
        self.data = copy.deepcopy(data if data is not None else SEED)
        self.added: list[dict[str, str]] = []

    @classmethod
    def load(cls, path: Path) -> "Memory":
        if path.exists():
            return cls(json.loads(path.read_text(encoding="utf-8")))
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    def remember(self, topic: str, note: str) -> dict[str, Any]:
        note = " ".join(note.split())[:300]
        if not note:
            return {"ok": False, "error": "empty note"}
        if topic in self.data["supplier_notes"]:
            bucket = self.data["supplier_notes"][topic]
        elif topic == "owner":
            bucket = self.data["owner_rules"]
        else:
            return {"ok": False, "error": "topic must be a supplier key or 'owner'"}
        if note in bucket:
            return {"ok": True, "stored": False, "reason": "already remembered"}
        bucket.append(note)
        self.added.append({"topic": topic, "note": note})
        return {"ok": True, "stored": True, "topic": topic, "note": note}

    def brief(self) -> str:
        lines = ["Owner rules:"]
        lines += [f"- {r}" for r in self.data["owner_rules"]]
        lines.append("Supplier notes:")
        for k, notes in self.data["supplier_notes"].items():
            for n in notes:
                lines.append(f"- {k}: {n}")
        lines.append("Products the owner declined (do not propose them again):")
        for k, why in self.data["declined"].items():
            lines.append(f"- {k}: {why}")
        return "\n".join(lines)
