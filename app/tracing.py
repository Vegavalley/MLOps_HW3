import contextvars
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

from app import db

current_span = contextvars.ContextVar("current_span", default=None)

_tracer = None

SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"(tok|key|token)[-_][A-Za-z0-9]{8,}"),
]


def scrub(value):
    if isinstance(value, str):
        for p in SECRET_PATTERNS:
            value = p.sub("[REDACTED]", value)
        return value
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k.lower() in {"authorization", "token", "api_key"} else scrub(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def setup_tracing():
    global _tracer
    provider = TracerProvider(resource=Resource.create({"service.name": "nimbus-agent"}))
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint + "/v1/traces")))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("nimbus-agent")


def get_tracer():
    if _tracer is None:
        setup_tracing()
    return _tracer


class Span:
    def __init__(self, name, request_id=None, **attrs):
        self.name = name
        self.attrs = dict(attrs)
        parent = current_span.get()
        self.parent = parent
        self.request_id = request_id or (parent.request_id if parent else None)
        self.status = "ok"
        self.span_id = uuid.uuid4().hex[:16]
        self.trace_id = parent.trace_id if parent else uuid.uuid4().hex
        self.otel_span = None
        self.token = None

    def set(self, **attrs):
        self.attrs.update(attrs)

    async def __aenter__(self):
        self.start = time.time()
        self.start_perf = time.perf_counter()
        tracer = get_tracer()
        ctx = trace.set_span_in_context(self.parent.otel_span) if self.parent and self.parent.otel_span else None
        self.otel_span = tracer.start_span(self.name, context=ctx)
        if self.parent is None:
            self.trace_id = format(self.otel_span.get_span_context().trace_id, "032x")
        self.token = current_span.set(self)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        duration = (time.perf_counter() - self.start_perf) * 1000
        if exc_type is not None and self.status == "ok":
            self.status = "cancelled" if exc_type.__name__ == "CancelledError" else "error"
            self.attrs["error"] = f"{exc_type.__name__}: {exc}"
        current_span.reset(self.token)
        attrs = scrub(self.attrs)
        if self.request_id:
            attrs["request_id"] = self.request_id
        for key, value in attrs.items():
            if isinstance(value, (str, bool, int, float)):
                self.otel_span.set_attribute(key, value)
            elif value is not None:
                self.otel_span.set_attribute(key, json.dumps(value, ensure_ascii=False, default=str)[:20000])
        if self.status != "ok":
            self.otel_span.set_status(Status(StatusCode.ERROR, self.status))
        self.otel_span.end()
        try:
            await db.execute(
                """INSERT INTO app.spans (span_id, trace_id, parent_id, request_id, name, attributes, status,
                   start_time, end_time, duration_ms) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                self.span_id, self.trace_id, self.parent.span_id if self.parent else None, self.request_id,
                self.name, db.js(attrs), self.status,
                datetime.fromtimestamp(self.start, timezone.utc),
                datetime.fromtimestamp(self.start + duration / 1000, timezone.utc), duration,
            )
        except Exception:
            pass
        return False
