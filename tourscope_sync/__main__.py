"""Command line: python -m tourscope_sync --scenario swap"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import Agent
from .scenarios import SCENARIOS, get_scenario


def main() -> None:
    ap = argparse.ArgumentParser(prog="tourscope_sync")
    ap.add_argument("--scenario", default="busy_night", choices=list(SCENARIOS))
    ap.add_argument("--ask", default="Run tonight's catalog sync for all three suppliers.")
    ap.add_argument("--json", action="store_true", help="print the full run as JSON")
    args = ap.parse_args()

    def show(e):
        if args.json:
            return
        if e["type"] == "tool":
            r = e["result"]
            brief = {k: r[k] for k in ("receipt", "error", "verdict", "scan", "next_page", "accepted", "ok") if k in r}
            print(f"{e['t']:6.1f}s  {e['name']}({json.dumps(e['args'], ensure_ascii=False)[:90]}) -> {brief}")
        elif e["type"] in ("guard", "error", "say"):
            print(f"{e['t']:6.1f}s  [{e['type']}] {json.dumps({k: v for k, v in e.items() if k not in ('type', 't')}, ensure_ascii=False)[:300]}")
        elif e["type"] == "verify":
            print(f"{e['t']:6.1f}s  [verify #{e['attempt']}] ok={e['ok']}")
            for c in e["check"]["claims"]:
                if not c["ok"]:
                    print("           x", c["text"][:100], c["problems"])
            for p in e["check"]["report_problems"]:
                print("           x", p)

    res = Agent(get_scenario(args.scenario), on_event=show).run(args.ask)
    out = Path("runs") / f"{res.scenario}-{res.run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res.to_json(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if args.json:
        json.dump({"run_id": res.run_id, "events": res.events}, sys.stdout, ensure_ascii=False, indent=1, default=str)
        return
    print(f"\nReport ({res.report_source}), {res.seconds}s, {res.usage}")
    for c in res.report:
        print(f"  [{c['kind']}] {c['text']}  {c.get('evidence')}")
    if res.memory.added:
        print("Memory added:", res.memory.added)
    if res.error:
        print("ERROR", res.error)
    print("Saved", out)


if __name__ == "__main__":
    main()
