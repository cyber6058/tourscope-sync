"""Future AGI traceAI setup, with a local copy of every span for the replay UI.

With FI_API_KEY and FI_SECRET_KEY set, spans go to Future AGI through traceAI's
`register()`. Without them the same spans are kept in memory only, so the agent
runs offline and the UI still shows the trace.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

PROJECT = os.getenv("FI_PROJECT_NAME", "tourscope-sync")
KIND = "gen_ai.span.kind"
# traceAI records every chat message as attributes; the default cap of 128 drops most of them.
LIMITS = SpanLimits(max_span_attributes=8192, max_attribute_length=32768)

_STATE: dict[str, Any] = {}


def cloud_enabled() -> bool:
    return bool(os.getenv("FI_API_KEY") and os.getenv("FI_SECRET_KEY"))


def setup(version: str | None = None) -> "Tracing":
    key = version or "observe"
    if key in _STATE:
        return _STATE[key]
    local = InMemorySpanExporter()
    if cloud_enabled():
        from fi_instrumentation import register
        from fi_instrumentation.fi_types import ProjectType

        provider = register(
            project_name=PROJECT if not version else f"{PROJECT}-evals",
            project_type=ProjectType.EXPERIMENT if version else ProjectType.OBSERVE,
            project_version_name=version,
            set_global_tracer_provider=False,
            verbose=False,
            span_limits=LIMITS,
        )
    else:
        provider = TracerProvider(span_limits=LIMITS)
    provider.add_span_processor(SimpleSpanProcessor(local))
    if "openai" not in _STATE:
        from traceai_openai import OpenAIInstrumentor

        OpenAIInstrumentor().instrument(tracer_provider=provider)
        _STATE["openai"] = provider
    t = Tracing(provider, local)
    _STATE[key] = t
    return t


class Tracing:
    def __init__(self, provider: TracerProvider, local: InMemorySpanExporter):
        self.provider = provider
        self.local = local
        self.tracer = provider.get_tracer("tourscope_sync")
        self.cloud = cloud_enabled()

    @contextmanager
    def span(self, name: str, kind: str, inputs: Any = None, **attrs: Any) -> Iterator[trace.Span]:
        with self.tracer.start_as_current_span(name) as sp:
            sp.set_attribute(KIND, kind)
            if inputs is not None:
                sp.set_attribute("input.value", _dump(inputs))
                sp.set_attribute("input.mime_type", "application/json")
            for k, v in attrs.items():
                if v is not None:
                    sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else _dump(v))
            yield sp

    @staticmethod
    def output(sp: trace.Span, value: Any) -> None:
        sp.set_attribute("output.value", _dump(value))
        sp.set_attribute("output.mime_type", "application/json")

    def flush(self) -> None:
        self.provider.force_flush()

    def spans_for(self, trace_id: int) -> list[dict[str, Any]]:
        rows = []
        for s in self.local.get_finished_spans():
            if s.context.trace_id != trace_id:
                continue
            rows.append({
                "name": s.name,
                "kind": s.attributes.get(KIND) or s.attributes.get("fi.span.kind"),
                "span_id": f"{s.context.span_id:016x}",
                "parent": f"{s.parent.span_id:016x}" if s.parent else None,
                "start_ms": s.start_time / 1e6,
                "end_ms": s.end_time / 1e6,
            })
        if rows:
            t0 = min(r["start_ms"] for r in rows)
            for r in rows:
                r["start_ms"] = round(r["start_ms"] - t0, 1)
                r["end_ms"] = round(r["end_ms"] - t0, 1)
        return sorted(rows, key=lambda r: r["start_ms"])


def _dump(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
