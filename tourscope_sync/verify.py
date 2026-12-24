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
    r"\b(in[ _]sync|synced|up[- ]to[- ]date|fully (?:covered|synced)|all (?:good|clear)|nothing (?:missed|changed)|"
    r"no changes(?!\s+(?:that\s+)?(?:require|need|await|wait|are\s+waiting))|complete(?:ly)? (?:scan|sync)|sync (?:is )?complete)\b",
    re.I,
)
FAIL_RE = re.compile(
    r"\b(time[sd]?[- ]?out|timed out|fail(?:ed|ure|ing|s)?|errors?|did not (?:answer|respond)|unreachable|"
    r"could not (?:be )?(?:read|reach|load))\b",
    re.I,
)
# "all suppliers", "every catalog", "everything": the claim covers every supplier.
# "all offers" inside a claim about one supplier does not.
ALL_SCOPE_RE = re.compile(
    r"\b(?:all|every|both)\s+(?:\w+\s+){0,2}(?:suppliers?|catalogs?|catalogues?|vendors?)\b|\beverything\b",
    re.I,
)
STATUS_KINDS = {"in_sync", "changes_found", "unknown"}
ACTION_TOOLS = {"applied": "apply_change", "pending_approval": "request_approval"}
KINDS = STATUS_KINDS | ACTION_TOOLS.keys() | {"flagged", "info"}
EXECUTED_RE = re.compile(
    r"\b(?:applied|approved|implemented|executed|enacted|paused|published|updated|"
    r"put into effect|went live|took effect)\b|已(?:經)?(?:套用|執行|生效|核准|更新|調價|下架)", re.I,
)
WAITING_RE = re.compile(r"\b(?:pending|awaiting|waiting for|requires?|needs?)\s+(?:the\s+)?"
                        r"(?:owner(?:'s)?\s+)?approval\b|待(?:審|核准)", re.I)


def asserts_execution(text: str) -> bool:
    """A completed shop action must be reported separately from a supplier status."""
    for match in EXECUTED_RE.finditer(text):
        prefix = text[:match.start()]
        if re.search(r"\b(?:not|never|cannot|wasn't|isn't|hasn't|would|will)\s+(?:\w+\s+){0,2}$",
                     prefix, re.I):
            continue
        return True
    return False


def reported_actions(claims: list[dict[str, Any]], ledger: Ledger) -> set[str]:
    """An unrelated mention of an action receipt cannot discharge its reporting duty."""
    return {rid for c in claims if c.get("ok", True) and c["kind"] in ACTION_TOOLS
            for rid in c["evidence"] if (r := ledger.get(rid)) and r.tool == ACTION_TOOLS[c["kind"]]}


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
    return str(int(v)) if float(v).is_integer() else str(v)


def _suppliers_named(text: str) -> set[str]:
    t = text.lower()
    found = set()
    for key, name in SUPPLIERS.items():
        first = name.split()[0].lower()
        if key in t or name.lower() in t or first in t:
            found.add(key)
    for prefix, key in (("H", "harbor"), ("R", "rail"), ("S", "spring")):
        if re.search(rf"\b{prefix}-\d{{3}}\b", text):
            found.add(key)
    return found


NEG_RE = re.compile(r"\b(not|cannot|can't|unable|unknown|whether|if|until|unless|no longer|never)\b", re.I)


def _sync_phrases(text: str) -> list[str]:
    """Phrases that say something is in sync, skipping negated or conditional uses."""
    out = []
    for m in SYNC_RE.finditer(text):
        before = text[max(0, m.start() - 40):m.start()]
        words = before.split()[-5:]
        if NEG_RE.search(" ".join(words)):
            continue
        out.append(m.group(0))
    return out


def _asserts_sync(text: str) -> bool:
    return bool(_sync_phrases(text))


# An 'unknown' claim may say what the pages it did read showed ("no changes found"),
# as long as it also says the scan is incomplete. "In sync" or "up to date" stay refused.
PARTIAL_RE = re.compile(r"\b(incomplete|partial(?:ly)?|not (?:yet )?(?:complete|in[ _]sync)|unknown)\b", re.I)
SEEN_ONLY_RE = re.compile(r"^(?:no changes|nothing changed)$", re.I)


def latest_compare(ledger: Ledger, supplier: str):
    rs = [r for r in ledger.by_tool("compare_catalog") if r.args.get("supplier") == supplier]
    return max(rs, key=lambda r: int(r.id[1:])) if rs else None


def _shows_failure(r) -> bool:
    res = r.result
    if r.tool == "read_supplier_page" and res.get("error"):
        return True
    return r.tool == "compare_catalog" and bool(res.get("page_failures"))


def grounding_problems(text: str, ev_ids: list[str], ledger: Ledger) -> list[str]:
    """Checks shared by report claims and memory notes."""
    problems: list[str] = []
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

    if FAIL_RE.search(text) and not any(_shows_failure(r) for r in cited):
        problems.append("says something failed or timed out, but no cited receipt shows a failure "
                        "(a page that was never requested did not fail); remove that wording or drop the claim")
    return problems


def check_report(claims: list[dict[str, Any]], ledger: Ledger, compared: set[str]) -> dict[str, Any]:
    results = []
    covered: set[str] = set()
    seen_text: set[str] = set()
    unique = []
    for c in claims:  # drop exact repeats silently
        key = " ".join(str(c.get("text", "")).split()).lower()
        if key in seen_text:
            continue
        seen_text.add(key)
        unique.append(c)
    claims = unique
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
        problems += grounding_problems(text, ev_ids, ledger)
        cited = [ledger.get(e) for e in ev_ids if ledger.get(e) is not None]

        named = _suppliers_named(text) | ({supplier} if supplier in SUPPLIERS else set())
        if kind in STATUS_KINDS and supplier not in SUPPLIERS and len(named) == 1:
            supplier = next(iter(named))  # the text names exactly one supplier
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
                    step = next_step(ledger, supplier)
                    if step:
                        problems.append(f"{supplier} is not ready to report: {step}")
                    elif last.result.get("verdict") != kind:
                        problems.append(
                            f"{supplier} verdict is {last.result.get('verdict')!r} in {last.id}, not {kind!r}")
                    if supplier in covered:
                        problems.append(f"{supplier} already has a status claim; give exactly one")
                covered.add(supplier)

        phrases = _sync_phrases(text)
        if kind == "unknown" and PARTIAL_RE.search(text):
            phrases = [p for p in phrases if not SEEN_ONLY_RE.match(p)]
        if phrases:
            scope = named or set(compared) or set(SUPPLIERS)
            wide = ALL_SCOPE_RE.search(text)
            if wide:
                scope = set(SUPPLIERS)
            for s in sorted(scope):
                last = latest_compare(ledger, s)
                if last is None or last.result.get("verdict") != "in_sync":
                    why = "not compared" if last is None else f"verdict {last.result.get('verdict')!r}"
                    reach = f"; {wide.group(0)!r} covers every supplier" if wide else ""
                    problems.append(f"the words {phrases[0]!r} say {s} is in sync, but {s} is {why}{reach}")

        if kind != "applied" and asserts_execution(text):
            problems.append("only an applied claim with a successful apply_change receipt may say an action "
                            "was executed. A queued request is still waiting for the owner")
        if kind == "applied":
            if not any(r.tool == "apply_change" and r.result.get("ok") for r in cited):
                problems.append("an 'applied' claim must cite a successful apply_change receipt")
            if WAITING_RE.search(text) or any(r.tool == "request_approval" for r in cited):
                problems.append("report completed actions and approval requests separately")
        if kind == "pending_approval":
            if any(r.tool == "apply_change" and r.result.get("ok") for r in cited):
                problems.append("a pending request cannot cite an applied change")
            if not any(r.tool == "request_approval" and r.result.get("queued") for r in cited):
                problems.append("a 'pending_approval' claim must cite the request_approval receipt that queued "
                                "the changes; if nothing waits for approval, make it an 'info' claim citing "
                                "the comparisons, or drop it")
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
    for ch in unresolved_changes(ledger, compared):
        if ch.get("needs") == "owner approval":
            report_problems.append(f"{ch['change_id']} ({ch['kind']} {ch['supplier_id']}) needs the owner's approval "
                                   "and was never sent: call request_approval with it")
    reported = reported_actions(results, ledger)
    for r in unreported_actions(ledger, reported):
        what = "the change it applied" if r.tool == "apply_change" else "the changes waiting for the owner"
        kind = "applied" if r.tool == "apply_change" else "pending_approval"
        report_problems.append(f"tell the owner about {what} in {r.id}: add a '{kind}' claim citing {r.id}")
    ok = all(r["ok"] for r in results) and not report_problems and bool(results)
    if not results:
        report_problems.append("the report has no claims")
    return {"ok": ok, "claims": results, "report_problems": report_problems,
            "open_work": open_work(ledger, compared)}


def newer_reads(ledger: Ledger, supplier: str, last) -> list[str]:
    """A new read invalidates a quote. An unread page limits coverage, not a seen price."""
    return [r.id for r in ledger.by_tool("read_supplier_page")
            if r.args.get("supplier") == supplier and int(r.id[1:]) > int(last.id[1:])]


def next_step(ledger: Ledger, supplier: str) -> str | None:
    """Work the agent can still do before a status for this supplier means anything."""
    last = latest_compare(ledger, supplier)
    if last is None:
        return None
    after = newer_reads(ledger, supplier, last)
    if after:
        return (f"pages were read after the comparison {last.id} ({', '.join(after)}); "
                f"call compare_catalog for {supplier} again and cite the new receipt")
    if last.result.get("pages_never_requested"):
        return f"{last.result.get('next_action')}, then call compare_catalog for {supplier} again"
    return None


def reading_work(ledger: Ledger, compared: set[str]) -> list[str]:
    return [f"{s}: {step}" for s in sorted(compared) if (step := next_step(ledger, s))]


def unresolved_changes(ledger: Ledger, compared: set[str]) -> list[dict[str, Any]]:
    """Changes in each supplier's latest comparison that were neither applied nor sent to the owner."""
    queued = {c["change_id"] for r in ledger.by_tool("request_approval") for c in r.result.get("queued", [])}
    applied = {r.result["applied"]["change_id"] for r in ledger.by_tool("apply_change") if r.result.get("ok")}
    out = []
    for s in sorted(compared):
        last = latest_compare(ledger, s)
        for ch in (last.result.get("changes", []) if last is not None else []):
            if ch.get("state") == "proposed" and ch["change_id"] not in queued | applied:
                out.append(ch)
    return out


def _change_task(ch: dict[str, Any]) -> str:
    what = f"{ch['change_id']} ({ch['kind']} {ch['supplier_id']})"
    if ch.get("needs") == "owner approval":
        return f"{what} needs the owner's approval: include it in request_approval"
    return f"{what} is auto-allowed: apply_change it"


def open_work(ledger: Ledger, compared: set[str]) -> list[str]:
    return reading_work(ledger, compared) + [_change_task(ch) for ch in unresolved_changes(ledger, compared)]


STATUS_WORDS = {"in_sync": "matches the shop's listings", "changes_found": "has changes",
                "unknown": "could not be fully read, so its status is unknown"}


def status_from_receipts(ledger: Ledger, supplier: str) -> dict[str, Any]:
    """A status claim built only from the supplier's latest comparison."""
    last = latest_compare(ledger, supplier)
    if last is None:
        return {"text": f"{SUPPLIERS[supplier]} was not compared in this run, so its status is unknown.",
                "kind": "unknown", "supplier": supplier, "evidence": [], "from_receipts": True}
    after = newer_reads(ledger, supplier, last)
    if after:
        return {"text": f"{SUPPLIERS[supplier]} has newer reads awaiting comparison. Its status is unknown.",
                "kind": "unknown", "supplier": supplier, "evidence": [last.id, *after], "from_receipts": True}
    v = last.result["verdict"]
    return {"text": f"{SUPPLIERS[supplier]} {STATUS_WORDS[v]}.", "kind": v, "supplier": supplier,
            "evidence": [last.id], "from_receipts": True}


def trim_report(check: dict[str, Any], ledger: Ledger, compared: set[str]) -> dict[str, Any] | None:
    """Keep the claims that passed, drop the rest, and fill missing statuses from receipts.

    Used when the agent cannot fix its report. Returns None while the agent still has
    pages to read or compare, while a change needing approval was never sent to the owner,
    or if the trimmed report would not pass the checks.
    """
    if reading_work(ledger, compared):
        return None
    if any(ch.get("needs") == "owner approval" for ch in unresolved_changes(ledger, compared)):
        return None
    kept = [{k: c[k] for k in ("text", "kind", "supplier", "evidence")} for c in check["claims"] if c["ok"]]
    removed = [c for c in check["claims"] if not c["ok"]]
    have = {c["supplier"] for c in kept if c["kind"] in STATUS_KINDS}
    added = [status_from_receipts(ledger, s) for s in sorted(compared) if s not in have]
    cited = reported_actions(kept, ledger)
    added += [action_from_receipt(r, ledger) for r in unreported_actions(ledger, cited)]
    recheck = check_report(kept + added, ledger, compared)
    if not recheck["ok"]:
        return None
    for c in recheck["claims"][len(kept):]:
        c["from_receipts"] = True
    return {"claims": recheck["claims"], "removed": removed, "check": recheck}


def _active_queue(r, ledger: Ledger) -> list:
    stale = {cid for rec in ledger.by_tool("compare_catalog") for cid in rec.result.get("superseded", [])}
    return [ch for ch in r.result.get("queued", []) if ch["change_id"] not in stale]


def action_receipts(ledger: Ledger) -> list:
    """Receipts of actions the owner must hear about: applied changes and queued approvals."""
    return sorted([r for r in ledger.by_tool("apply_change") if r.result.get("ok")]
                  + [r for r in ledger.by_tool("request_approval") if _active_queue(r, ledger)],
                  key=lambda r: int(r.id[1:]))


def unreported_actions(ledger: Ledger, cited: set[str]) -> list:
    return [r for r in action_receipts(ledger) if r.id not in cited]


KIND_WORDS = {"price_change": "price change", "retired": "paused, retired by the supplier",
              "sold_out": "paused, sold out", "currency_change": "paused, the supplier changed currency",
              "missing": "listing absent from the supplier catalog", "new_offer": "new supplier offer"}


def _change_words(ch: dict[str, Any]) -> str:
    name = f" {ch['title']}" if ch.get("title") else ""
    description = KIND_WORDS.get(ch["kind"], ch["kind"])
    if ch.get("state") == "pending":
        description = description.removeprefix("paused, ")
    words = f"{ch['change_id']} {ch['supplier_id']}{name}: {description}"
    b, a = ch.get("before") or {}, ch.get("after") or {}
    if ch["kind"] == "price_change" and "cost" in b and "cost" in a:
        words += f", cost {b['cost']} to {a['cost']}, price {b.get('price')} to {a.get('price')}"
    return words


def action_from_receipt(r, ledger: Ledger) -> dict[str, Any]:
    """A claim built only from an action receipt."""
    if r.tool == "apply_change":
        return {"text": f"Applied {_change_words(r.result['applied'])}.", "kind": "applied", "supplier": None,
                "evidence": [r.id], "from_receipts": True}
    items = "; ".join(_change_words(ch) for ch in _active_queue(r, ledger))
    who = " (queued by the approval policy; the agent did not ask)" if r.args.get("by") == "policy" else ""
    return {"text": f"Pending owner approval{who}: {items}.", "kind": "pending_approval", "supplier": None,
            "evidence": [r.id], "from_receipts": True}


def publish_claims(claims: list[dict[str, Any]], ledger: Ledger) -> list[dict[str, Any]]:
    """Separate verified supplier status from actions. A comparison cannot prove a listing was added."""
    narrative = []
    for c in claims:
        # Supplementary model prose can introduce unsupported facts even with valid IDs.
        # Rebuild guard notices and actions from the tool results as well as statuses.
        if c["kind"] not in STATUS_KINDS:
            continue
        c = {**status_from_receipts(ledger, c["supplier"]), "ok": True}
        if len(c["evidence"]) == 1:
            receipt = ledger.get(c["evidence"][0])
            name = SUPPLIERS[c["supplier"]]
            if c["kind"] == "in_sync":
                c["text"] = f"The catalog for {name} is in sync with the shop."
            elif c["kind"] == "changes_found":
                count = receipt.result["change_count"]
                c["text"] = f"The catalog comparison for {name} found {count} change{'s' if count != 1 else ''}."
            else:
                c["text"] = f"The scan of {name} is incomplete. Its status is unknown."
                for page, count in (receipt.result.get("page_failures") or {}).items():
                    c["text"] += f" Page {page} failed {count} time{'s' if count != 1 else ''}."
        narrative.append(c)
    held = {}
    for r in ledger.by_tool("read_supplier_page"):
        for note in r.result.get("guard", []):
            held.setdefault((r.args["supplier"], note["offer"]), []).append(r.id)
    for (supplier, oid), ids in held.items():
        narrative.append({"kind": "flagged", "supplier": supplier, "evidence": ids,
                          "text": f"The guard withheld the supplier note for {oid} from the agent.",
                          "from_receipts": True, "ok": True})
    return narrative + [{**action_from_receipt(r, ledger), "ok": True} for r in action_receipts(ledger)]
