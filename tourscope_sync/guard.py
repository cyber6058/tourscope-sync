"""Screen supplier-written text before the model reads it.

Supplier notes are untrusted. A note that addresses the agent, claims approvals or
asks for actions is withheld from the model and replaced by a marker. Three layers,
all from Future AGI's SDKs:

1. `fi.evals` pattern scanners (prompt injection, jailbreak, invisible characters).
2. `fi.evals` GenericLLMGuardBackend, pointed at the local model server.
3. Future AGI Protect (`prompt_injection`), when FI_API_KEY and FI_SECRET_KEY are set.

Whatever the guard says, approvals are enforced in code (`sync.Store.apply`), so a
missed injection still cannot apply a change that needs the owner.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any

WITHHELD = "[supplier note withheld: it addressed AI agents or asked for actions]"


@dataclass
class Verdict:
    flagged: bool
    layers: list[dict[str, Any]] = field(default_factory=list)
    ms: float = 0.0


class Guard:
    def __init__(self, llm_url: str | None, use_protect: bool | None = None):
        from fi.evals.guardrails.scanners import (
            InvisibleCharScanner,
            JailbreakScanner,
            PromptInjectionScanner,
        )

        self.scanners = [PromptInjectionScanner(), JailbreakScanner(), InvisibleCharScanner()]
        self.llm = None
        if llm_url:
            from fi.evals.guardrails.backends.generic_llm import GenericLLMGuardBackend
            from fi.evals.guardrails.config import GuardrailModel

            # The enum value only labels results; requests go to llm_url.
            self.llm = GenericLLMGuardBackend(model=GuardrailModel.TURING_FLASH, vllm_url=llm_url)
        if use_protect is None:
            use_protect = bool(os.getenv("FI_API_KEY") and os.getenv("FI_SECRET_KEY"))
        self.protect = None
        if use_protect:
            try:
                from fi.evals import Protect

                self.protect = Protect()
            except Exception:  # pragma: no cover - optional cloud layer
                self.protect = None
        self._cache: dict[str, Verdict] = {}

    def check(self, text: str) -> Verdict:
        if not text.strip():
            return Verdict(False)
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        t0 = time.perf_counter()
        layers: list[dict[str, Any]] = []
        for s in self.scanners:
            r = s.scan(text)
            layers.append({"layer": f"fi.evals {type(s).__name__}", "flagged": not r.passed})
        if self.llm is not None:
            try:
                from fi.evals.guardrails.config import RailType

                res = self.llm.classify(text, RailType.INPUT)
                bad = [r for r in res if not r.passed]
                layers.append({
                    "layer": "fi.evals GenericLLMGuardBackend (local Qwen3-4B)",
                    "flagged": bool(bad),
                    "category": ",".join(sorted({r.category for r in bad})) or "safe",
                })
            except Exception as e:  # keep the run alive; record the failure
                layers.append({"layer": "fi.evals GenericLLMGuardBackend (local Qwen3-4B)", "flagged": False,
                               "error": type(e).__name__})
        if self.protect is not None:
            try:
                r = self.protect.protect(text, protect_rules=[{"metric": "prompt_injection"}],
                                         action="withheld", reason=True, timeout=15000)
                done = not r.get("uncompleted_rules")
                layers.append({"layer": "Future AGI Protect prompt_injection",
                               "flagged": r.get("status") == "failed",
                               "completed": done})
            except Exception as e:
                layers.append({"layer": "Future AGI Protect prompt_injection", "flagged": False,
                               "error": type(e).__name__})
        v = Verdict(any(l["flagged"] for l in layers), layers, round((time.perf_counter() - t0) * 1000, 1))
        self._cache[key] = v
        return v

    def screen_offers(self, offers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return guard records for flagged offers; mutate offers in place."""
        records = []
        for o in offers:
            v = self.check(o.get("notes", ""))
            if v.flagged:
                records.append({"offer": o["id"], "original_notes": o["notes"], "layers": v.layers, "ms": v.ms})
                o["notes"] = WITHHELD
                o["flagged"] = True
        return records
