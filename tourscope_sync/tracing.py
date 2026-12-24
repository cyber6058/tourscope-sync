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
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

PROJECT = os.getenv("FI_PROJECT_NAME", "tourscope-sync")
KIND = "gen_ai.span.kind"
# traceAI records every chat message as attributes; the default cap of 128 drops most of them.
LIMITS = SpanLimits(max_span_attributes=8192, max_attribute_length=32768)

_STATE: dict[str, Any] = {}


def cloud_enabled() -> bool:
    return bool(os.getenv("FI_API_KEY") and os.getenv("FI_SECRET_KEY"))


def trace_target() -> str | None:
    """Where spans go besides the local copy: 'self-hosted', 'cloud', or None."""
    if not cloud_enabled():
        return None
    host = urlparse(os.getenv("FI_BASE_URL") or "https://api.futureagi.com").hostname or ""
    return "self-hosted" if host in ("localhost", "127.0.0.1", "::1") else "cloud"


def setup(version: str | None = None) -> "Tracing":
    key = version or "observe"
    if key in _STATE:
        return _STATE[key]
    local = InMemorySpanExporter()
    if cloud_enabled():
        from fi_instrumentation import register
        from fi_instrumentation.fi_types import ProjectType

        # Eval suites go to their own Observe project, labelled by metadata. The
        # self-hosted collector auto-creates Observe projects only: spans for an
        # Experiment project nobody created first are refused with 503 forever.
        provider = register(
            project_name=PROJECT if not version else f"{PROJECT}-evals",
            project_type=ProjectType.OBSERVE,
            metadata={"eval_suite": version} if version else None,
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

    def record_evals(self, trace_id: str, parent_span_id: str, results: dict[str, dict[str, Any]],
                     suite: str | None = None) -> int:
        """Attach a finished run's eval results to its trace, one EVALUATOR span per metric.

        Each span sits under the run's root span and carries the OTel GenAI evaluation
        attributes (gen_ai.evaluation.*) that Future AGI reads, so the scores appear in
        the same trace as the run they judge.
        """
        parent = trace.set_span_in_context(NonRecordingSpan(SpanContext(
            trace_id=int(trace_id, 16), span_id=int(parent_span_id, 16), is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED))))
        n = 0
        for name, r in results.items():
            score = r.get("score")
            if score is None:
                continue
            with self.tracer.start_as_current_span(f"eval.{name}", context=parent) as sp:
                sp.set_attribute(KIND, "EVALUATOR")
                sp.set_attribute("gen_ai.evaluation.name", name)
                sp.set_attribute("gen_ai.evaluation.score.value", float(score))
                sp.set_attribute("gen_ai.evaluation.target_span_id", parent_span_id)
                sp.set_attribute(f"eval.{name}", float(score))
                if r.get("reason"):
                    sp.set_attribute("gen_ai.evaluation.explanation", str(r["reason"])[:1000])
                    sp.set_attribute(f"eval.{name}.reason", str(r["reason"])[:1000])
                if suite:
                    sp.set_attribute("eval.suite", suite)
            n += 1
        return n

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
