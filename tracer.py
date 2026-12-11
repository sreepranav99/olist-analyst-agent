"""OpenTelemetry tracing for the Olist Data Agent (local JSONL + optional OTLP)."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Status, StatusCode

MAX_ATTR_CHARS = 8000
_ROWS_RE = re.compile(r"\((?:\d+ of )?([\d,]+) rows?")


def _clip(value: Any, limit: int = MAX_ATTR_CHARS) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated {len(text) - limit} chars]"


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(b["text"])
            for b in content
            if isinstance(b, dict) and b.get("type") in ("text", "output_text") and b.get("text")
        ]
        return "\n".join(parts) if parts else ""
    return str(content)


def _ns_to_iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def _parse_rows_returned(output: str) -> int | None:
    first_line = output.splitlines()[0] if output else ""
    match = _ROWS_RE.search(first_line)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


class JsonlSpanExporter(SpanExporter):
    """Exports each completed OpenTelemetry span to a per-trace JSONL file."""

    def __init__(self, traces_dir: Path):
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._trace_files: dict[str, Path] = {}

    def register_trace_file(self, trace_id_hex: str, file_path: Path) -> None:
        with self._lock:
            self._trace_files[trace_id_hex] = file_path

    def get_trace_file(self, trace_id_hex: str) -> Path:
        with self._lock:
            if trace_id_hex not in self._trace_files:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                self._trace_files[trace_id_hex] = (
                    self.traces_dir / f"trace_{ts}_{trace_id_hex[:8]}.jsonl"
                )
            return self._trace_files[trace_id_hex]

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            ctx = span.get_span_context()
            trace_id_hex = format(ctx.trace_id, "032x")
            span_id_hex = format(ctx.span_id, "016x")
            parent_id_hex = (
                format(span.parent.span_id, "016x") if span.parent else None
            )
            duration_ms = (
                round((span.end_time - span.start_time) / 1e6, 2)
                if span.start_time and span.end_time
                else None
            )

            attrs = {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in (span.attributes or {}).items()
            }

            record = {
                "trace_id": trace_id_hex,
                "span_id": span_id_hex,
                "parent_span_id": parent_id_hex,
                "name": span.name,
                "start_time": _ns_to_iso(span.start_time),
                "end_time": _ns_to_iso(span.end_time),
                "duration_ms": duration_ms,
                "status": span.status.status_code.name,
                "status_description": span.status.description,
                "attributes": attrs,
                "events": [
                    {
                        "name": ev.name,
                        "timestamp": _ns_to_iso(ev.timestamp),
                        "attributes": dict(ev.attributes) if ev.attributes else {},
                    }
                    for ev in span.events
                ],
            }

            target = self.get_trace_file(trace_id_hex)
            with self._lock:
                with open(target, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


_PROVIDER_LOCK = threading.Lock()
_JSONL_EXPORTER: JsonlSpanExporter | None = None
_INITIALIZED = False


def init_tracing(traces_dir: str | Path = "traces") -> JsonlSpanExporter:
    """Initialize the process-wide OpenTelemetry TracerProvider once."""
    global _JSONL_EXPORTER, _INITIALIZED
    with _PROVIDER_LOCK:
        if _INITIALIZED and _JSONL_EXPORTER is not None:
            return _JSONL_EXPORTER

        resource = Resource.create({"service.name": "olist-data-agent"})
        provider = TracerProvider(resource=resource)

        _JSONL_EXPORTER = JsonlSpanExporter(Path(traces_dir))   
        provider.add_span_processor(SimpleSpanProcessor(_JSONL_EXPORTER))

        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        if otlp_endpoint:
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )

        trace.set_tracer_provider(provider)
        _INITIALIZED = True
        return _JSONL_EXPORTER


def get_tracer() -> trace.Tracer:
    return trace.get_tracer("olist-data-agent")


class OtelLangChainCallback(BaseCallbackHandler):
    """Records nested OpenTelemetry spans for every LLM and tool call."""

    def __init__(self, parent_context: Any, tracer: trace.Tracer):
        self.parent_context = parent_context
        self.tracer = tracer
        self._spans: dict[UUID, tuple[Span, str]] = {}
        self._lock = threading.Lock()
        self._turn = 0

    def _pop_span(self, run_id: UUID) -> tuple[Span, str] | None:
        with self._lock:
            return self._spans.pop(run_id, None)

    def _put_span(self, run_id: UUID, span: Span, name: str) -> None:
        with self._lock:
            self._spans[run_id] = (span, name)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._turn += 1
            turn = self._turn

        inv_params = kwargs.get("invocation_params") or {}
        model = inv_params.get("model") or inv_params.get("model_name") or "unknown"
        span = self.tracer.start_span("llm.chat", context=self.parent_context)
        span.set_attribute("agent.turn", turn)
        span.set_attribute("gen_ai.request.model", str(model))
        flat_msgs = messages[0] if messages else []
        span.set_attribute("llm.message_count", len(flat_msgs))
        if flat_msgs:
            last = flat_msgs[-1]
            span.set_attribute(
                "llm.last_input",
                _clip(_extract_text(getattr(last, "content", last)), 2000),
            )
        self._put_span(run_id, span, "llm.chat")

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        entry = self._pop_span(run_id)
        if entry is None:
            return
        span, _ = entry

        tokens_logged = False
        if response.generations and response.generations[0]:
            gen = response.generations[0][0]
            msg = getattr(gen, "message", None)
            if msg is not None:
                usage_meta = getattr(msg, "usage_metadata", None)
                if isinstance(usage_meta, dict):
                    span.set_attribute(
                        "gen_ai.usage.input_tokens", usage_meta.get("input_tokens", 0)
                    )
                    span.set_attribute(
                        "gen_ai.usage.output_tokens", usage_meta.get("output_tokens", 0)
                    )
                    span.set_attribute(
                        "gen_ai.usage.total_tokens", usage_meta.get("total_tokens", 0)
                    )
                    tokens_logged = True

                resp_meta = getattr(msg, "response_metadata", None) or {}
                gen_info = getattr(gen, "generation_info", None) or {}
                finish_reason = resp_meta.get("finish_reason") or gen_info.get(
                    "finish_reason"
                )
                if finish_reason:
                    span.set_attribute("llm.finish_reason", str(finish_reason))

                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls:
                    span.set_attribute(
                        "llm.tool_calls",
                        [str(tc.get("name", "")) for tc in tool_calls],
                    )
                    if not finish_reason:
                        span.set_attribute("llm.finish_reason", "tool_calls")
                elif not finish_reason:
                    span.set_attribute("llm.finish_reason", "stop")

                if getattr(msg, "content", None):
                    if text_resp := _extract_text(msg.content):
                        span.set_attribute("llm.response", _clip(text_resp, 2000))

        if not tokens_logged and response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"] or {}
            span.set_attribute(
                "gen_ai.usage.input_tokens", usage.get("prompt_tokens", 0)
            )
            span.set_attribute(
                "gen_ai.usage.output_tokens", usage.get("completion_tokens", 0)
            )
            span.set_attribute(
                "gen_ai.usage.total_tokens", usage.get("total_tokens", 0)
            )

        span.set_status(Status(StatusCode.OK))
        span.end()

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        entry = self._pop_span(run_id)
        if entry is None:
            return
        span, _ = entry
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, str(error)))
        span.end()

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            turn = self._turn

        name = serialized.get("name", "tool")
        span = self.tracer.start_span(f"tool.{name}", context=self.parent_context)
        span.set_attribute("agent.turn", turn)
        span.set_attribute("tool.name", name)
        inputs = kwargs.get("inputs")
        span.set_attribute("tool.input", _clip(inputs if inputs is not None else input_str))
        self._put_span(run_id, span, name)

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        entry = self._pop_span(run_id)
        if entry is None:
            return
        span, tool_name = entry

        out_str = str(getattr(output, "content", output))
        span.set_attribute("tool.output", _clip(out_str))

        if tool_name == "run_sql":
            rows = _parse_rows_returned(out_str)
            if rows is not None:
                span.set_attribute("db.rows_returned", rows)

        if out_str.startswith("SQL Error:"):
            span.set_attribute("tool.status", "syntax_error")
            span.set_status(Status(StatusCode.ERROR, out_str.splitlines()[0]))
        elif out_str.startswith(("Python Error:", "Error:")):
            span.set_attribute("tool.status", "runtime_error")
            span.set_status(Status(StatusCode.ERROR, out_str.splitlines()[0]))
        elif "(0 rows returned)" in out_str:
            span.set_attribute("tool.status", "zero_rows")
            span.set_status(Status(StatusCode.OK))
        else:
            span.set_attribute("tool.status", "success")
            span.set_status(Status(StatusCode.OK))

        span.end()

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        entry = self._pop_span(run_id)
        if entry is None:
            return
        span, _ = entry
        span.set_attribute("tool.status", "runtime_error")
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, str(error)))
        span.end()


def load_trace_spans(trace_path: str | Path) -> list[dict[str, Any]]:
    """Read all span records from a JSONL trace file."""
    path = Path(trace_path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
