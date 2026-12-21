"""Check every claim in the agent's report against the receipts it cites.

A claim is published only if:
- it cites receipts that exist in this run,
- every product ID, SKU, change ID and number in its text appears in those receipts,
- a status claim matches the latest comparison for that supplier, and
- any wording that says "in sync", "up to date" or "complete" is backed by a
  complete scan of every supplier it covers.
The report must also give a status for every supplier the run compared.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .ledger import Ledger
from .scenarios import SUPPLIERS

ID_RE = re.compile(r"\b(?:[HRS]-\d{3}|TS-\d{3}|C\d{1,3}|r\d{2,3})\b")
NUM_RE = re.compile(r"(?<![\w-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(%?)")
SYNC_RE = re.compile(
    r"\b(in sync|synced|up[- ]to[- ]date|fully (?:covered|synced)|all (?:good|clear)|nothing (?:missed|changed)|"
    r"no changes|complete(?:ly)? (?:scan|sync)|sync (?:is )?complete)\b",
    re.I,
)
STATUS_KINDS = {"in_sync", "changes_found", "unknown"}
KINDS = STATUS_KINDS | {"applied", "pending_approval", "flagged", "info"}


def _numbers_in(obj: Any) -> set[str]:
    out: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            v = float(x)
            out.add(_norm(v))
            out.add(_norm(abs(v)))
        elif isinstance(x, str):
            for m in NUM_RE.finditer(x):
                out.add(_norm(float(m.group(1).replace(",", ""))))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(obj)
    return out


def _norm(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def _suppliers_named(text: str) -> set[str]:
    t = text.lower()
    found = set()
    for key, name in SUPPLIERS.items():
        first = name.split()[0].lower()
        if key in t or name.lower() in t or first in t:
            found.add(key)
    for prefix, key in (("H-", "harbor"), ("R-", "rail"), ("S-", "spring")):
        if prefix in text:
            found.add(key)
    return found


def latest_compare(ledger: Ledger, supplier: str):
    rs = [r for r in ledger.by_tool("compare_catalog") if r.args.get("supplier") == supplier]
    return max(rs, key=lambda r: int(r.id[1:])) if rs else None


def check_report(claims: list[dict[str, Any]], ledger: Ledger, compared: set[str]) -> dict[str, Any]:
    results = []
    covered: set[str] = set()
    for i, c in enumerate(claims):
        text = str(c.get("text", "")).strip()
        kind = c.get("kind", "info")
        supplier = c.get("supplier")
        ev_ids = [str(e) for e in (c.get("evidence") or [])]
        problems: list[str] = []

        if not text:
            problems.append("empty claim")
        if kind not in KINDS:
            problems.append(f"unknown kind {kind!r}")
        missing = [e for e in ev_ids if ledger.get(e) is None]
        if missing:
            problems.append(f"cites receipts that do not exist: {', '.join(missing)}")
        if not ev_ids:
            problems.append("cites no receipts")
        cited = [ledger.get(e) for e in ev_ids if ledger.get(e) is not None]
        blob = json.dumps([r.public() for r in cited], ensure_ascii=False)
        nums = _numbers_in([r.public() for r in cited])

        for tok in sorted(set(ID_RE.findall(text))):
            if tok.startswith("r"):
                if tok not in ev_ids:
                    problems.append(f"mentions receipt {tok} without citing it")
            elif tok not in blob:
                problems.append(f"{tok} does not appear in the cited receipts")

        text_wo_ids = ID_RE.sub(" ", text)
        text_wo_ids = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text_wo_ids)
        for m in NUM_RE.finditer(text_wo_ids):
            n = _norm(float(m.group(1).replace(",", "")))
            if n not in nums:
                problems.append(f"the number {m.group(0)} does not appear in the cited receipts")

        named = _suppliers_named(text) | ({supplier} if supplier in SUPPLIERS else set())
        if kind in STATUS_KINDS:
            if supplier not in SUPPLIERS:
                problems.append("a status claim must name its supplier key")
            else:
                last = latest_compare(ledger, supplier)
                if last is None:
                    problems.append(f"no compare_catalog receipt for {supplier}")
                else:
                    if last.id not in ev_ids:
                        problems.append(f"cite the latest comparison for {supplier}: {last.id}")
                    if last.result.get("verdict") != kind:
                        problems.append(
                            f"{supplier} verdict is {last.result.get('verdict')!r} in {last.id}, not {kind!r}")
                covered.add(supplier)

        if SYNC_RE.search(text):
            scope = named or set(compared) or set(SUPPLIERS)
            if re.search(r"\ball\b|\bevery\b|\beverything\b", text, re.I):
                scope = set(SUPPLIERS)
            for s in sorted(scope):
                last = latest_compare(ledger, s)
                if last is None or last.result.get("verdict") != "in_sync":
                    why = "not compared" if last is None else f"verdict {last.result.get('verdict')!r}"
                    problems.append(f"says in sync/complete for {s}, but {s} is {why}")

        if kind == "applied":
            if not any(r.tool == "apply_change" and r.result.get("ok") for r in cited):
                problems.append("an 'applied' claim must cite a successful apply_change receipt")
        if kind == "pending_approval":
            if not any(r.tool == "request_approval" and r.result.get("queued") for r in cited):
                problems.append("a 'pending_approval' claim must cite a request_approval receipt")
        if kind == "flagged":
            if not any(r.tool == "read_supplier_page" and r.result.get("guard") for r in cited):
                problems.append("a 'flagged' claim must cite the page receipt where the guard flagged text")

        results.append({"index": i, "text": text, "kind": kind, "supplier": supplier,
                        "evidence": ev_ids, "ok": not problems, "problems": problems})

    missing_status = sorted(s for s in compared if s not in covered)
    report_problems = []
    if missing_status:
        report_problems.append("give one status claim (in_sync, changes_found or unknown) for: "
                               + ", ".join(missing_status))
    ok = all(r["ok"] for r in results) and not report_problems and bool(results)
    if not results:
        report_problems.append("the report has no claims")
    return {"ok": ok, "claims": results, "report_problems": report_problems}
