"""Local web app: run the agent live, watch each step, approve changes as the owner.

    python -m tourscope_sync.server            # http://127.0.0.1:8090
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from .agent import LLM_MODEL, LLM_URL, Agent, RunResult
from .guard import protect_enabled
from .memory import Memory
from .scenarios import SCENARIOS, SUPPLIERS, base_storefront, get_scenario
from .sync import Store
from .tracing import setup, trace_target

WEB = Path(__file__).parent / "web"
app = FastAPI(title="TourScope Sync")


class Shop:
    """One shop per server process: memory and listings carry over between runs."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.memory = Memory()
        self.store = Store.from_rows(base_storefront(), self.memory.data["declined"])
        self.runs: dict[str, dict[str, Any]] = {}
        self.results: dict[str, RunResult] = {}
        self.busy = False


SHOP = Shop()
LOCK = threading.Lock()


class RunIn(BaseModel):
    scenario: str
    request: str = "Run tonight's catalog sync for all three suppliers."


class DecideIn(BaseModel):
    change_id: str
    approve: bool


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/info")
def info() -> dict[str, Any]:
    return {
        "model": LLM_MODEL,
        "llm_url": LLM_URL,
        "future_agi": trace_target(),
        "protect_enabled": protect_enabled(),
        "suppliers": SUPPLIERS,
        "scenarios": [{"name": s.name, "summary": s.summary} for s in SCENARIOS.values()],
    }


@app.get("/api/state")
def state() -> dict[str, Any]:
    st = SHOP.store
    return {
        "listings": st.rows(),
        "changes": [{**c.public(), "supplier": c.supplier, "decision": c.decision, "evidence": c.evidence}
                    for c in st.changes.values()],
        "audit": st.audit,
        "memory": SHOP.memory.data,
        "memory_added": SHOP.memory.added,
        "busy": SHOP.busy,
    }


@app.post("/api/reset")
def reset() -> dict[str, Any]:
    if SHOP.busy:
        raise HTTPException(409, "a run is in progress")
    SHOP.reset()
    return {"ok": True}


@app.post("/api/run")
def run(body: RunIn) -> dict[str, Any]:
    if body.scenario not in SCENARIOS:
        raise HTTPException(400, "unknown scenario")
    with LOCK:
        if SHOP.busy:
            raise HTTPException(409, "a run is in progress")
        SHOP.busy = True
    q: queue.Queue = queue.Queue()
    rid = f"run{len(SHOP.runs) + 1}"
    SHOP.runs[rid] = {"queue": q, "events": [], "done": False}

    def on_event(e: dict[str, Any]) -> None:
        SHOP.runs[rid]["events"].append(e)
        q.put(e)

    def work() -> None:
        try:
            # Pending approvals from earlier runs stay pending; proposals are re-derived.
            agent = Agent(get_scenario(body.scenario), memory=SHOP.memory, store=SHOP.store,
                          tracing=setup(), on_event=on_event)
            res = agent.run(body.request[:400])
            SHOP.results[rid] = res
            q.put({"type": "result", "run": rid, "run_id": res.run_id, "trace_id": res.trace_id,
                   "spans": res.spans, "seconds": res.seconds, "usage": res.usage,
                   "dropped": res.dropped_notes})
        except Exception as e:  # pragma: no cover - surfaced to the UI
            q.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            SHOP.runs[rid]["done"] = True
            SHOP.busy = False
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    return {"run": rid}


@app.get("/api/runs/{rid}/events")
async def events(rid: str) -> StreamingResponse:
    r = SHOP.runs.get(rid)
    if r is None:
        raise HTTPException(404)

    async def gen():
        q: queue.Queue = r["queue"]
        while True:
            try:
                e = q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.1)
                continue
            if e is None:
                yield "event: end\ndata: {}\n\n"
                return
            yield f"data: {json.dumps(e, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/runs/{rid}/receipts/{receipt}")
def receipt(rid: str, receipt: str) -> JSONResponse:
    res = SHOP.results.get(rid)
    if res is None:
        raise HTTPException(404, "run not finished")
    r = res.ledger.get(receipt)
    if r is None:
        raise HTTPException(404, "no such receipt")
    return JSONResponse(r.public())


@app.get("/api/runs/{rid}/guard")
def guard(rid: str) -> list[dict[str, Any]]:
    res = SHOP.results.get(rid)
    return res.guard_records if res else []


@app.post("/api/decide")
def decide(body: DecideIn) -> dict[str, Any]:
    if SHOP.busy:
        raise HTTPException(409, "a run is in progress")
    out = SHOP.store.owner_decide(body.change_id, body.approve)
    if not out.get("ok"):
        raise HTTPException(400, out.get("error"))
    return out


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    print(f"TourScope Sync on http://127.0.0.1:{a.port}  model={LLM_MODEL} at {LLM_URL}  "
          f"Future AGI tracing={trace_target() or 'off'}  ({time.strftime('%H:%M')})")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
