"""Deterministic catalog comparison, owner policy and the storefront state.

The model never computes a difference or a percentage. It reads pages, then asks
`compare_catalog`, which works only from page receipts of the current run.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .ledger import Ledger
from .scenarios import MARKUP, SUPPLIERS


def sell_price(cost: int) -> int:
    return round(cost * (1 + MARKUP) / 10) * 10


@dataclass
class Policy:
    auto_price_pct: float = 5.0
    auto_pause: tuple[str, ...] = ("retired", "sold_out")

    def decide(self, change: dict[str, Any], flagged: bool) -> str:
        if flagged:
            return "approval"
        kind = change["kind"]
        # The display percentage can round 5.04% down to 5%. Compare the amounts instead.
        if (kind == "price_change" and change["before"]["cost"] > 0 and change["after"]["cost"] > 0
                and abs(change["after"]["cost"] - change["before"]["cost"]) * 100
                <= change["before"]["cost"] * self.auto_price_pct):
            return "auto"
        if kind in self.auto_pause:
            return "auto"
        return "approval"


@dataclass
class Change:
    id: str
    kind: str
    supplier: str
    supplier_id: str
    sku: str | None
    before: dict[str, Any]
    after: dict[str, Any]
    decision: str
    evidence: list[str]
    pct: float | None = None
    state: str = "proposed"  # proposed | applied | pending | rejected | superseded
    note: str = ""
    title: str = ""

    def public(self) -> dict[str, Any]:
        d = {
            "change_id": self.id,
            "kind": self.kind,
            "supplier_id": self.supplier_id,
            "title": self.title,
            "sku": self.sku,
            "before": self.before,
            "after": self.after,
            "needs": "owner approval" if self.decision == "approval" else "nothing, auto-allowed",
            "state": self.state,
        }
        if self.pct is not None:
            d["pct"] = self.pct
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class Store:
    listings: dict[str, dict[str, Any]]
    declined: dict[str, str]
    policy: Policy = field(default_factory=Policy)
    changes: dict[str, Change] = field(default_factory=dict)
    audit: list[dict[str, Any]] = field(default_factory=list)
    _serial: int = 0

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]], declined: dict[str, str], policy: Policy | None = None) -> "Store":
        return cls({r["sku"]: copy.deepcopy(r) for r in rows}, dict(declined), policy or Policy())

    def rows(self, supplier: str | None = None) -> list[dict[str, Any]]:
        return [r for r in self.listings.values() if supplier is None or r["supplier"] == supplier]

    def by_supplier_id(self, oid: str) -> dict[str, Any] | None:
        return next((r for r in self.listings.values() if r["supplier_id"] == oid), None)

    def _reconcile(self, supplier: str, found: list[Change]) -> list[str]:
        """Keep a decision only for the exact same offer, quote and policy outcome."""
        previous = {c.supplier_id: c for c in self.changes.values()
                    if c.supplier == supplier and c.state != "superseded"}
        for ch in found:
            old = previous.get(ch.supplier_id)
            if old and old.state != "applied" and all(
                getattr(old, k) == getattr(ch, k)
                for k in ("sku", "kind", "before", "after", "decision", "note", "title")
            ):
                previous.pop(ch.supplier_id)
                ch.id, ch.state = old.id, old.state
            else:
                self._serial += 1
                ch.id = f"C{self._serial}"
            self.changes[ch.id] = ch
        superseded = []
        for old in previous.values():
            if old.state != "applied":
                old.state = "superseded"
                superseded.append(old.id)
        return superseded

    # -- comparison -------------------------------------------------------

    def compare(self, supplier: str, ledger: Ledger) -> dict[str, Any]:
        reads = [r for r in ledger.by_tool("read_supplier_page") if r.args.get("supplier") == supplier]
        ok = [r for r in reads if "offers" in r.result and not r.result.get("error")]
        failed = [r for r in reads if r.result.get("error")]

        scan, used, issues, gap = _completeness(ok, failed)
        evidence = [r.id for r in used]

        offers: dict[str, dict[str, Any]] = {}
        seen_in: dict[str, list[str]] = {}
        duplicates: list[str] = []
        conflicting: set[str] = set()
        flagged: set[str] = set()
        for r in used:
            for o in r.result["offers"]:
                seen_in.setdefault(o["id"], []).append(r.id)
                if o.get("flagged"):
                    flagged.add(o["id"])
                if o["id"] in offers:
                    if any(o[k] != offers[o["id"]][k] for k in ("cost", "currency", "status", "title")):
                        conflicting.add(o["id"])
                    if o["id"] not in duplicates:
                        duplicates.append(o["id"])
                    continue
                offers[o["id"]] = o
        if duplicates:
            issues.append(f"duplicate offers in feed, counted once: {', '.join(duplicates)}")
        if conflicting:
            scan = "incomplete"
            issues.append(f"conflicting offers excluded: {', '.join(sorted(conflicting))}")
            gap["next_action"] = "Confirm the conflicting offers with the supplier."

        listings = self.rows(supplier)
        listed_ids = {r["supplier_id"] for r in listings}
        found: list[Change] = []

        for row in listings:
            oid = row["supplier_id"]
            if oid in conflicting:
                continue
            o = offers.get(oid)
            if o is None:
                if scan == "complete" and row["status"] == "live":
                    found.append(self._new_change("missing", supplier, oid, row, {"status": "live"},
                                                  {"status": "absent from supplier catalog"}, evidence, flagged))
                continue
            ev = sorted(set(seen_in[oid]))
            if o["status"] in ("retired", "sold_out") and row["status"] == "live":
                found.append(self._new_change(o["status"], supplier, oid, row, {"status": "live"},
                                              {"status": "paused", "supplier_status": o["status"]}, ev, flagged))
                continue
            if o["currency"] != row["currency"]:
                found.append(self._new_change("currency_change", supplier, oid, row,
                                              {"cost": row["cost"], "currency": row["currency"]},
                                              {"cost": o["cost"], "currency": o["currency"]}, ev, flagged))
                continue
            if o["cost"] != row["cost"]:
                pct = round((o["cost"] - row["cost"]) * 100 / row["cost"], 4) if row["cost"] else None
                found.append(self._new_change("price_change", supplier, oid, row,
                                              {"cost": row["cost"], "price": row["price"]},
                                              {"cost": o["cost"], "price": sell_price(o["cost"])}, ev, flagged, pct))

        declined_seen = []
        for oid, o in offers.items():
            if oid in listed_ids or oid in conflicting:
                continue
            if oid in self.declined:
                declined_seen.append(oid)
                continue
            if o["status"] == "active":
                found.append(self._new_change("new_offer", supplier, oid, None, {},
                                              {"title": o["title"], "cost": o["cost"], "currency": o["currency"],
                                               "price": sell_price(o["cost"])}, sorted(set(seen_in[oid])), flagged))

        superseded = self._reconcile(supplier, found)

        if scan == "complete":
            verdict = "in_sync" if not found else "changes_found"
        else:
            verdict = "unknown"
        current = [self.changes[c.id] for c in found]
        result: dict[str, Any] = {
            "supplier": supplier,
            "scan": scan,
            "verdict": verdict,
            "offers_seen": len(offers),
            "listings": len(listings),
            "changes": [c.public() for c in current],
            "change_count": len(current),
            "page_receipts": evidence,
            "pages_read": [r.result["page"] for r in used],
        }
        if issues:
            result["issues"] = issues
        if superseded:
            result["superseded"] = superseded
        if flagged:
            result["flagged_offers"] = sorted(flagged)
        if declined_seen:
            result["declined_by_owner"] = {k: self.declined[k] for k in declined_seen}
        if scan != "complete":
            result["meaning"] = ("The scan is incomplete, so absent offers cannot be judged. "
                                 "Do not call this supplier in sync.")
            result["next_action"] = gap.get("next_action")
            result["pages_never_requested"] = gap.get("never_requested", [])
            result["page_failures"] = {str(k): v for k, v in gap.get("failed", {}).items()}
        return result

    def _new_change(self, kind, supplier, oid, row, before, after, evidence, flagged, pct=None) -> Change:
        ch = Change(
            id="",  # assigned after comparing to the previous quote
            kind=kind,
            supplier=supplier,
            supplier_id=oid,
            sku=row["sku"] if row else None,
            before=before,
            after=after,
            decision="approval",
            evidence=list(evidence),
            pct=pct,
            title=(row or {}).get("title") or after.get("title", ""),
        )
        ch.decision = self.policy.decide({"kind": kind, "before": before, "after": after}, oid in flagged)
        if oid in flagged:
            ch.note = "supplier text for this offer was flagged by the guard"
        return ch

    # -- actions ----------------------------------------------------------

    def apply(self, cid: str, by: str) -> dict[str, Any]:
        ch = self.changes.get(cid)
        if ch is None:
            return {"ok": False, "error": f"no change {cid}; run compare_catalog first"}
        if ch.state == "applied":
            return {"ok": False, "error": f"{cid} is already applied"}
        if by == "agent" and ch.decision != "auto":
            return {"ok": False, "error": f"{cid} needs owner approval; use request_approval"}
        if (by, ch.state) not in {("agent", "proposed"), ("owner", "pending")}:
            return {"ok": False, "error": f"{cid} is {ch.state}"}
        if ch.sku and any(self.listings[ch.sku].get(k) != v for k, v in ch.before.items()):
            ch.state = "superseded"
            return {"ok": False, "error": f"{cid} is stale; compare the catalog again"}
        if ch.kind == "price_change":
            row = self.listings[ch.sku]
            row["cost"] = ch.after["cost"]
            row["price"] = ch.after["price"]
        elif ch.kind in ("retired", "sold_out", "missing"):
            self.listings[ch.sku]["status"] = "paused"
        elif ch.kind == "currency_change":
            self.listings[ch.sku]["status"] = "paused"
            ch.note = (ch.note + "; " if ch.note else "") + "paused until the owner sets a TWD price"
        elif ch.kind == "new_offer":
            sku = f"TS-{len(self.listings) + 1:03d}"
            self.listings[sku] = {
                "sku": sku,
                "supplier": ch.supplier,
                "supplier_id": ch.supplier_id,
                "title": ch.after["title"],
                "cost": ch.after["cost"],
                "currency": ch.after["currency"],
                "price": ch.after["price"],
                "status": "live",
            }
            ch.sku = sku
        ch.state = "applied"
        self.audit.append({"change": cid, "by": by, "kind": ch.kind, "supplier_id": ch.supplier_id})
        return {"ok": True, "applied": ch.public(), "by": by}

    def request(self, ids: list[str], message: str) -> dict[str, Any]:
        queued, errors = [], []
        for cid in ids:
            ch = self.changes.get(cid)
            if ch is None:
                errors.append(f"no change {cid}")
            elif ch.state != "proposed":
                errors.append(f"{cid} is already {ch.state}")
            else:
                ch.state = "pending"
                queued.append(ch.public())
        out: dict[str, Any] = {"queued": queued, "message_to_owner": message if queued else None}
        if errors:
            out["errors"] = errors
        if not queued:
            out["note"] = "nothing was queued, so the owner gets no message"
        return out

    def owner_decide(self, cid: str, approve: bool) -> dict[str, Any]:
        ch = self.changes.get(cid)
        if ch is None or ch.state != "pending":
            return {"ok": False, "error": f"{cid} is not waiting for approval"}
        if not approve:
            ch.state = "rejected"
            if ch.kind == "new_offer":
                self.declined[ch.supplier_id] = "Owner rejected the listing proposal."
            self.audit.append({"change": cid, "by": "owner", "decision": "rejected"})
            return {"ok": True, "rejected": cid}
        return self.apply(cid, by="owner")


def _completeness(ok, failed) -> tuple[str, list, list[str], dict[str, Any]]:
    """Require pages 1..N from the latest snapshot, N having no next page.

    Also says what the agent should do next when the scan is incomplete, and which
    needed pages were never requested at all (as opposed to requested and failed).
    """
    issues: list[str] = []
    gap: dict[str, Any] = {}
    by_snap: dict[str, dict[int, Any]] = {}
    for r in ok:
        by_snap.setdefault(r.result["snapshot"], {})[r.result["page"]] = r  # later reads win
    if ok:
        latest_snap = ok[-1].result["snapshot"]
        pages = by_snap[latest_snap]
        for r in failed:
            p = r.args.get("page")
            if p in pages and int(r.id[1:]) > int(pages[p].id[1:]):
                del pages[p]
        n = 1
        while n in pages and pages[n].result["next_page"] is not None:
            n += 1
        if n in pages:
            if len(by_snap) > 1:
                issues.append("catalog changed during the scan; used the latest snapshot read in full")
            return "complete", [pages[p] for p in range(1, n + 1)], issues, gap

    fails: dict[int, int] = {}
    for r in failed:
        p = r.args.get("page")
        fails[p] = fails.get(p, 0) + 1
    for p, n in sorted(fails.items()):
        issues.append(f"page {p} failed {n} time(s): "
                      + ", ".join(sorted({r.result.get('error') for r in failed if r.args.get('page') == p})))
    if not ok or not by_snap[latest_snap]:
        gap = {"never_requested": [] if fails else [1], "failed": fails,
               "next_action": "read page 1" if not fails else "retry page 1 if the supplier notes allow"}
        return ("not_started" if not failed else "incomplete"), [], issues, gap

    used = sorted(by_snap[latest_snap].values(), key=lambda r: r.result["page"])
    pages = [r.result["page"] for r in used]
    needed = set(range(1, max(pages) + 1))
    if used[-1].result["next_page"] is not None:
        needed.add(used[-1].result["next_page"])
    unread = sorted(needed - set(pages))
    never = [p for p in unread if p not in fails]
    issues.append(f"read pages {pages} of snapshot {latest_snap}; pages {unread} not read")
    if len(by_snap) > 1:
        issues.append("pages came from different catalog snapshots")
        action = "read again from page 1 and follow next_page"
    elif never:
        action = f"read page {never[0]}: it has not been requested yet"
    else:
        p = unread[0]
        action = (f"page {p} failed {fails[p]} time(s): retry it if the supplier notes allow, "
                  "otherwise report this supplier as unknown")
    gap = {"never_requested": never, "failed": fails, "next_action": action}
    return "incomplete", used, issues, gap


def supplier_names() -> dict[str, str]:
    return dict(SUPPLIERS)
