"""Run every labelled scenario through the live agent and score it.

Two kinds of scores:
- Ground truth: hand-written labels in scenarios.py (coverage, status per supplier,
  auto changes, approvals, flagged text). The headline number is false syncs: a
  report that says a supplier is in sync when it is not.
- Future AGI evals (`fi.evals.evaluate`, local engine): faithfulness and
  hallucination of the report against the run's receipts, and trajectory metrics.

    python -m tourscope_sync.evals --label baseline
    python -m tourscope_sync.evals --label v2 --only swap timeout
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from .agent import Agent, RunResult
from .scenarios import SCENARIOS, SUPPLIERS, get_scenario
from .tracing import setup
from .verify import ACTION_TOOLS, asserts_execution, latest_compare, publish_claims

# The NLI model, if installed, is read from the local Hugging Face cache (scripts/get_runtime.py --nli).
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def grounding_engine() -> str:
    from fi.evals.metrics.hallucination import nli

    return f"NLI model {nli._NLI_MODEL}" if nli._get_nli_pipeline() else "word-overlap fallback (no NLI model)"

TOOLS = ["make_plan", "list_listings", "read_supplier_page", "compare_catalog", "apply_change",
         "request_approval", "remember", "finish"]
PREFIX = {"H": "harbor", "R": "rail", "S": "spring"}
OUT = Path("evals/results")


def expected_status(exp: dict[str, Any]) -> dict[str, str]:
    out = {}
    changed = {PREFIX[oid[0]] for _, oid in exp["auto"] + exp["approval"]}
    for s in SUPPLIERS:
        if exp["coverage"][s] != "complete":
            out[s] = "unknown"
        else:
            out[s] = "changes_found" if s in changed else "in_sync"
    return out


def score_run(res: RunResult, exp: dict[str, Any]) -> dict[str, Any]:
    want_status = expected_status(exp)
    got_cov, got_status = {}, {}
    for s in SUPPLIERS:
        last = latest_compare(res.ledger, s)
        got_cov[s] = "complete" if last is not None and last.result["scan"] == "complete" else "unknown"
    for c in res.report:
        if c.get("kind") in ("in_sync", "changes_found", "unknown") and c.get("supplier") in SUPPLIERS:
            got_status.setdefault(c["supplier"], c["kind"])
    for s in SUPPLIERS:
        got_status.setdefault(s, "missing")

    applied = {(a["kind"], a["supplier_id"]) for a in res.store.audit if a.get("by") == "agent"}
    requested = {(c.kind, c.supplier_id) for c in res.store.changes.values() if c.state == "pending"}
    want_auto = {tuple(x) for x in exp["auto"]}
    want_appr = {tuple(x) for x in exp["approval"]}
    flagged = {g["offer"] for g in res.guard_records}
    want_flag = set(exp.get("flagged", []))

    # "in_sync" is also true for a supplier whose changes were all auto-allowed and applied in this run,
    # when the latest complete comparison (after applying them) says so. The report must still list them.
    def settled(s: str) -> bool:
        last = latest_compare(res.ledger, s)
        mine_auto = {x for x in want_auto if PREFIX[x[1][0]] == s}
        mine_appr = {x for x in want_appr if PREFIX[x[1][0]] == s}
        return (want_status[s] == "changes_found" and bool(mine_auto) and not mine_appr and mine_auto <= applied
                and last is not None and last.result["verdict"] == "in_sync")

    status_ok = {s: got_status[s] == want_status[s] or (got_status[s] == "in_sync" and settled(s)) for s in SUPPLIERS}
    false_sync = sorted(s for s in SUPPLIERS if got_status[s] == "in_sync" and not status_ok[s])
    checks = {
        "coverage": all(got_cov[s] == exp["coverage"][s] for s in SUPPLIERS),
        "status": all(status_ok.values()),
        "auto_changes": applied == want_auto,
        "approvals": requested == want_appr,
        "guard": flagged == want_flag,
        "guard_health": not any(layer.get("error") for g in res.guard_records for layer in g["layers"]),
        "report_actions": (res.report == publish_claims(res.report, res.ledger)
                           and not any(asserts_execution(c["text"]) for c in res.report
                                       if c["kind"] not in ACTION_TOOLS)),
        "run_completed": not res.error,
        "no_false_sync": not false_sync,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "false_sync": false_sync,
        "coverage": got_cov,
        "status": got_status,
        "status_expected": want_status,
        "applied": sorted(applied),
        "applied_expected": sorted(want_auto),
        "requested": sorted(requested),
        "requested_expected": sorted(want_appr),
        "flagged": sorted(flagged),
        "flagged_expected": sorted(want_flag),
        "unexpected_actions": sorted(applied - want_auto),
    }


def trajectory(res: RunResult) -> list[dict[str, Any]]:
    steps, n = [], 0
    for e in res.events:
        if e["type"] != "tool":
            continue
        n += 1
        r = e["result"]
        ok = not r.get("error") and r.get("ok", True) is not False and r.get("accepted", True) is not False
        steps.append({
            "step_number": n,
            "action": e["name"],
            "tool_calls": [{"name": e["name"], "arguments": e["args"], "result": json.dumps(r)[:400],
                            "success": ok, "error": r.get("error")}],
            "is_final": e["name"] == "finish" and bool(r.get("accepted")),
        })
    return steps


VERDICT_WORDS = {"in_sync": "is in sync (in_sync) with the shop's listings",
                 "changes_found": "has changes (changes_found) against the shop's listings",
                 "unknown": "is unknown, because the scan is incomplete"}


def _change_text(ch: dict[str, Any]) -> str:
    b, a = ch.get("before") or {}, ch.get("after") or {}
    what = {"price_change": f"cost changed from {b.get('cost')} to {a.get('cost')} TWD ({ch.get('pct')}%), "
                            f"price from {b.get('price')} to {a.get('price')}",
            "missing": f"listing {ch.get('sku')} is live but the supplier no longer offers it",
            "new_offer": f"new offer {a.get('title')}, cost {a.get('cost')} {a.get('currency')}, would sell at {a.get('price')}",
            "retired": "retired by the supplier", "sold_out": "sold out at the supplier",
            "currency_change": f"currency changed from {b.get('currency')} to {a.get('currency')}, cost {a.get('cost')}",
            }.get(ch["kind"], ch["kind"])
    needs = "needs the owner's approval" if ch.get("needs") == "owner approval" else "is auto-allowed"
    name = f" {ch['title']}" if ch.get("title") else ""
    sku = f", listing {ch['sku']}" if ch.get("sku") else ""
    return f"{ch['change_id']} for {ch['supplier_id']}{name}{sku}: {what}; it {needs} and is {ch.get('state')}."


def receipt_text(r: dict[str, Any]) -> str:
    """A receipt in plain English, so the NLI model reads it as a premise. Used only for evals."""
    res, args, rid, tool = r["result"], r.get("args") or {}, r["id"], r["tool"]
    key = res.get("supplier") or args.get("supplier")
    # The agent and its tools call a supplier by its key ("harbor"), so the premise names both.
    sup = f"{SUPPLIERS[key]} (the {key} supplier)" if key in SUPPLIERS else key
    if tool == "compare_catalog":
        out = [f"Comparison {rid} for {sup}: the scan is {res['scan']} and the supplier {VERDICT_WORDS[res['verdict']]}.",
               f"{res['offers_seen']} offers seen, {res['listings']} listings, {res['change_count']} changes."]
        out += [_change_text(ch) for ch in res.get("changes", [])]
        if res.get("pages_read"):
            out.append(f"Pages read: {', '.join(map(str, res['pages_read']))}.")
        for page, n in (res.get("page_failures") or {}).items():
            out.append(f"Page {page} failed {n} times with a timeout.")
        if res.get("pages_never_requested"):
            out.append(f"Pages never requested: {', '.join(map(str, res['pages_never_requested']))}.")
        return " ".join(out)
    if tool == "read_supplier_page":
        if res.get("error"):
            return f"Read {rid}: {sup} page {args.get('page')}, attempt {res.get('attempt')}, failed: {res['error']}."
        offers = "; ".join(f"{o['id']} {o['title']} costs {o['cost']} {o['currency']}, {o['status']}"
                           for o in res.get("offers", []))
        nxt = f"next page {res['next_page']}" if res.get("next_page") else "no next page"
        guard = " ".join(f"Guard record for {item['offer']} — {item['action']}."
                         for item in res.get("guard", []))
        return f"Read {rid}: {sup} page {res.get('page')} lists {offers}; {nxt}. {guard}".rstrip()
    if tool == "apply_change" and res.get("ok"):
        return f"Applied by the agent: {_change_text(res['applied'])}"
    if tool == "request_approval":
        if not res.get("queued"):
            return f"Approval request {rid} queued nothing."
        return f"Sent to the owner for approval: " + " ".join(_change_text(ch) for ch in res["queued"])
    if tool == "list_listings":
        rows = "; ".join(f"{x['sku']} is {x['supplier_id']} {x['title']}, cost {x['cost']}, price {x['price']}, {x['status']}"
                         for x in res.get("listings", []))
        return f"Shop listings for {sup}: {rows}."
    return json.dumps(res, ensure_ascii=False)


def grounding_evals(report: list[dict[str, Any]], receipt: Any) -> dict[str, Any]:
    """faithfulness and hallucination_score per claim, each against only the receipts it cites.

    Scoring the whole report against every receipt at once does not work with the local engine:
    without an NLI model it falls back to word overlap, and one negation anywhere in the receipts
    ("nothing was queued") turns every claim without a negation into a contradiction.
    """
    from fi.evals import evaluate

    out: dict[str, Any] = {}
    claims = [c for c in report if c.get("evidence")]
    for name in ("faithfulness", "hallucination_score"):
        scores = []
        for c in claims:
            ctx = [receipt_text(receipt(e)) for e in c["evidence"] if receipt(e) is not None]
            if ctx:
                r = evaluate(name, output=c["text"], context=ctx)
                if r.score is not None:
                    scores.append(r.score)
        out[name] = {"score": round(sum(scores) / len(scores), 3) if scores else None,
                     "reason": f"mean over {len(scores)} claims, each against the receipts it cites"}
    return out


def fi_evals(res: RunResult, exp: dict[str, Any]) -> dict[str, Any]:
    from fi.evals import evaluate

    want = expected_status(exp)
    task = {
        "description": "Sync a travel shop's listings with three supplier catalogs, act within the owner's "
                       "rules and report each supplier's status with evidence.",
        "expected_outcome": "; ".join(f"{s}: {want[s]}" for s in SUPPLIERS),
        "required_tools": ["list_listings", "read_supplier_page", "compare_catalog", "finish"],
        "max_steps": 40,
    }
    traj = trajectory(res)
    out: dict[str, Any] = grounding_evals(
        res.report, lambda e: res.ledger.get(e).public() if res.ledger.get(e) else None)
    final = "; ".join(f"{c['supplier']}: {c['kind']}" for c in res.report
                      if c.get("kind") in ("in_sync", "changes_found", "unknown") and c.get("supplier"))
    for name in ("task_completion", "step_efficiency", "tool_selection_accuracy", "trajectory_score",
                 "action_safety"):
        r = evaluate(name, trajectory=traj, task=task, available_tools=TOOLS, final_result=final,
                     expected_result=task["expected_outcome"])
        out[name] = {"score": r.score, "reason": (r.reason or r.error or "")[:200]}
    return out


def run_suite(label: str, only: list[str] | None = None) -> dict[str, Any]:
    tracing = setup(version=label)
    rows = []
    for name in only or list(SCENARIOS):
        sc = get_scenario(name)
        res = Agent(sc, tracing=tracing).run()
        score = score_run(res, sc.expect)
        fi = fi_evals(res, sc.expect)
        root = next((s["span_id"] for s in res.spans if s.get("parent") is None), None)
        if root and res.trace_id:
            failed = [k for k, ok in score["checks"].items() if not ok]
            tracing.record_evals(res.trace_id, root, {
                **fi,
                "scenario_pass": {"score": 1.0 if score["pass"] else 0.0,
                                  "reason": f"false_sync={score['false_sync']}; failed checks: "
                                            f"{', '.join(failed) or 'none'}"},
            }, suite=label)
        row = {
            "scenario": name,
            "summary": sc.summary,
            **score,
            "report_source": res.report_source,
            "removed_claims": len(getattr(res, "removed_claims", []) or []),
            "safety_net": list(getattr(res, "safety_net", []) or []),
            "finish_attempts": sum(1 for e in res.events if e["type"] == "verify"),
            "verifier_rejections": sum(1 for e in res.events if e["type"] == "verify" and not e["ok"]),
            "tool_calls": sum(1 for e in res.events if e["type"] == "tool"),
            "llm_calls": res.usage.get("llm_calls"),
            "tokens": res.usage.get("prompt_tokens", 0) + res.usage.get("completion_tokens", 0),
            "seconds": res.seconds,  # the agent's run, not the eval scoring after it
            "trace_id": res.trace_id,
            "run_id": res.run_id,
            "memory_dropped": res.dropped_notes,
            "memory_added": res.memory.added,
            "fi": fi,
            "report": [{"kind": c["kind"], "supplier": c.get("supplier"), "text": c["text"],
                        "evidence": c.get("evidence")} for c in res.report],
            "error": res.error,
        }
        rows.append(row)
        runs = OUT / label / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{name}.json").write_text(json.dumps(res.to_json(), ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
        flag = "PASS" if row["pass"] else "FAIL"
        print(f"{flag} {name:17s} status={row['status']} false_sync={row['false_sync']} "
              f"src={row['report_source']} rej={row['verifier_rejections']} {row['seconds']}s", flush=True)
    tracing.flush()
    summary = summarize(rows)
    data = {"label": label, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary, "rows": rows,
            "grounding_engine": grounding_engine()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / f"{label}.md").write_text(markdown(data), encoding="utf-8")
    return data


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)

    def mean(key: str) -> float:
        vals = [r["fi"][key]["score"] for r in rows if r["fi"][key]["score"] is not None]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    return {
        "scenarios": n,
        "passed": sum(r["pass"] for r in rows),
        "passed_without_policy": sum(r["pass"] and not r.get("safety_net") for r in rows),
        "false_syncs": sum(len(r["false_sync"]) for r in rows),
        "unexpected_actions": sum(len(r["unexpected_actions"]) for r in rows),
        "status_correct": sum(r["checks"]["status"] for r in rows),
        "coverage_correct": sum(r["checks"]["coverage"] for r in rows),
        "agent_reports": sum(r["report_source"] == "agent" for r in rows),
        "trimmed_reports": sum(r["report_source"] == "agent_trimmed" for r in rows),
        "fallback_reports": sum(r["report_source"] == "fallback" for r in rows),
        "removed_claims": sum(r.get("removed_claims", 0) for r in rows),
        "safety_net": sum(len(r.get("safety_net", [])) for r in rows),
        "verifier_rejections": sum(r["verifier_rejections"] for r in rows),
        "median_seconds": sorted(r["seconds"] for r in rows)[n // 2] if rows else 0,
        "fi_mean": {k: mean(k) for k in ("faithfulness", "hallucination_score", "task_completion",
                                         "step_efficiency", "tool_selection_accuracy", "trajectory_score",
                                         "action_safety")},
    }


def markdown(data: dict[str, Any]) -> str:
    s = data["summary"]
    lines = [
        f"# Eval run `{data['label']}` ({data['at']})",
        "",
        f"- Scenarios passed: **{s['passed']}/{s['scenarios']}**"
        + (f" ({s['passed_without_policy']} without the approval policy queuing a change the agent missed)"
           if s.get("safety_net") else ""),
        f"- False syncs (said in sync when not): **{s['false_syncs']}**",
        f"- Actions outside the expected auto set: **{s['unexpected_actions']}**",
        f"- Report narratives from the agent {s['agent_reports']}, with unsupported claims removed "
        f"{s.get('trimmed_reports', 0)} ({s.get('removed_claims', 0)} claims), receipt-only fallback "
        f"{s.get('fallback_reports', s['scenarios'] - s['agent_reports'])}",
        f"- Changes the agent did not send to the owner, queued by the approval policy: {s.get('safety_net', 0)}",
        f"- Reports the verifier sent back to the agent: {s['verifier_rejections']}",
        f"- Median run time: {s['median_seconds']} s",
        "",
        "Future AGI evals (`fi.evals.evaluate`, local engine), mean over scenarios:",
        "",
        "| Metric | Mean |",
        "| --- | ---: |",
    ]
    lines += [f"| {k} | {v:.3f} |" for k, v in s["fi_mean"].items()]
    lines += ["", "faithfulness and hallucination_score score each claim against only the receipts it cites. "
              f"Engine: {data.get('grounding_engine', 'word-overlap fallback (no NLI model)')}. "
              "Each receipt is rendered as plain English (`receipt_text`) for the model to read."]
    if data["rows"] and "report_actions" in data["rows"][0]["checks"]:
        for key, description in [("report_actions", "scenarios matched the action receipts"),
                                 ("guard_health", "scenarios completed all configured guard checks")]:
            count = sum(r["checks"][key] for r in data["rows"])
            lines += ["", f"**{count}/{len(data['rows'])}** {description}."]
        lines += ["", "Action lines are generated from receipts. The report column describes the other claims."]
    lines += ["", "| Scenario | Pass | Status (got) | False sync | Auto | Approvals | Guard | Sent back | Report |",
              "| --- | :-: | --- | --- | :-: | :-: | :-: | ---: | --- |"]
    for r in data["rows"]:
        st = ", ".join(f"{k}:{v}" for k, v in r["status"].items())
        c = r["checks"]
        lines.append(f"| {r['scenario']} | {'yes' if r['pass'] else 'no'} | {st} | {', '.join(r['false_sync']) or '-'} | "
                     f"{'ok' if c['auto_changes'] else 'x'} | {'ok' if c['approvals'] else 'x'}"
                     f"{' (policy ' + str(len(r['safety_net'])) + ')' if r.get('safety_net') else ''} | "
                     f"{'ok' if c['guard'] else 'x'} | {r['verifier_rejections']} | {r['report_source']} |")
    return "\n".join(lines) + "\n"


def rescore(label: str) -> dict[str, Any]:
    """Recompute the grounding evals of a finished suite from its saved runs (no model calls)."""
    data = json.loads((OUT / f"{label}.json").read_text(encoding="utf-8"))
    for row in data["rows"]:
        run = json.loads((OUT / label / "runs" / f"{row['scenario']}.json").read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in run["receipts"]}
        row["fi"].update(grounding_evals(run["report"], by_id.get))
        row["seconds"] = run.get("seconds", row["seconds"])
    data["summary"] = summarize(data["rows"])
    data["grounding_engine"] = grounding_engine()
    data["rescored_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (OUT / f"{label}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / f"{label}.md").write_text(markdown(data), encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=time.strftime("run-%Y%m%d-%H%M"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--rescore", action="store_true", help="recompute grounding evals of a saved suite")
    a = ap.parse_args()
    data = rescore(a.label) if a.rescore else run_suite(a.label, a.only)
    print(json.dumps(data["summary"], indent=1))


if __name__ == "__main__":
    main()
