"""The tracing stack: the Appcues span processor and exporter. Imported only when an app calls
`span_processor()` or `start_tracing()`, so importing `appcues_agent` loads no OpenTelemetry SDK,
exporter, `requests` or protobuf, and reads none of their environment variables."""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import requests
from opentelemetry import context
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.sdk.trace import Span as SdkSpan
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from appcues_agent._http import untraced
from appcues_agent._sdk import (
    _EXIT_FLUSH,
    _FORK_SAFE,
    RequestFailure,
    ShouldExportSpan,
    _bounded,
    is_default_export_span,
)
from appcues_agent._turn import app_of

try:  # Only to size export batches; without it, batches are smaller instead.
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
except Exception:  # pragma: no cover - an OpenTelemetry that moved it
    encode_spans = None  # type: ignore[assignment]
_encode_spans: Callable[[Any], Any] | None = encode_spans


_EXPORT_TIMEOUT = 10.0

# Appcues' limit on one `/v1/traces` request body, as sent and once inflated.
_MAX_EXPORT_BYTES = 4_000_000
# The spans in one export when the host configures none (OTEL_BSP_MAX_EXPORT_BATCH_SIZE).
_BATCH_SIZE = 128 if _encode_spans is not None else 32
_DEFAULT_QUEUE = 2048  # OpenTelemetry's span queue when OTEL_BSP_MAX_QUEUE_SIZE is unset


def _positive_env(name: str) -> int | None:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return None
    return value if value > 0 else None


class _OwnHeaders(requests.Session):
    """The exporter's HTTP session. The stock exporter merges the OTLP header variables the app
    set (all-signal or trace, for Langfuse, say) into every export, so this sends each export with
    only the transport and content headers, and Appcues' key."""

    _KEPT = {
        "accept",
        "accept-encoding",
        "connection",
        "content-length",
        "user-agent",
    }
    # Set, never kept: the app's OTLP header variables could relabel the gzip protobuf body.
    _CONTENT = {"Content-Type": "application/x-protobuf", "Content-Encoding": "gzip"}

    def __init__(self, authorization: str) -> None:
        super().__init__()
        self._authorization = authorization
        # The last attempt's status, or its network error, for `TraceExporter` to report.
        self.last: tuple[int | None, Exception | None] = (None, None)

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        kept = {name: value for name, value in request.headers.items() if name.lower() in self._KEPT}
        request.headers = requests.structures.CaseInsensitiveDict(
            {**kept, **self._CONTENT, "Authorization": self._authorization}
        )
        kwargs["allow_redirects"] = False
        # Appcues' host takes the default CAs (or requests' own CA bundle variable) and no client
        # certificate, whatever the app's OTLP certificate variables gave the exporter.
        kwargs["verify"] = (
            (os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE") or True)
            if self.trust_env
            else True
        )
        kwargs["cert"] = None
        try:
            response = super().send(request, **kwargs)
        except Exception as error:
            # A fresh error with only the message: requests' own holds the request, key included.
            self.last = (None, ConnectionError(f"{type(error).__name__}: {error}"))
            raise
        self.last = (response.status_code, None)
        return response


class AppSpanProcessor(BatchSpanProcessor):
    """A `BatchSpanProcessor` for one app. A span that starts inside another Appcues client's turn
    (or MCP call) goes only to that client. Any other span is exported when `should_export_span`,
    asked once the span has ended, returns True: `is_default_export_span` unless given. A predicate
    that raises or returns anything but a bool counts as False, and `report` is told. Spans of
    another client's turn are held weakly, so one never ended is never leaked. A span of no app
    costs one context lookup at start and, when another client's spans are open, one lookup at
    end."""

    def __init__(
        self,
        app_id: str,
        exporter: SpanExporter,
        *,
        should_export_span: ShouldExportSpan | None = None,
        report: Callable[[Exception], None] | None = None,
        **options: Any,
    ) -> None:
        # Spans handed to the batch and not yet through an export: what shutdown reports unsent.
        self._pending = 0
        self._pending_lock = threading.Lock()
        super().__init__(_Counted(exporter, self._settled), **options)
        self._exporter = exporter
        self._app_id = app_id
        self._should_export = should_export_span or is_default_export_span
        self._report = report or (lambda error: None)
        # The spans of another client's turn: they go only to that client.
        self._marked: weakref.WeakValueDictionary[tuple[int, int], SdkSpan] = weakref.WeakValueDictionary()
        self._marked_lock = threading.Lock()
        _FORK_SAFE.add(self)

    @property
    def span_exporter(self) -> SpanExporter:
        return self._exporter

    def shutdown(self) -> None:
        """Waits at most `_EXIT_FLUSH` seconds, whoever owns the provider: OpenTelemetry's own would
        wait out the exporter's timeouts and retries on an endpoint that never answers."""
        _bounded(_EXIT_FLUSH, super().shutdown)

    def unsent(self) -> int:
        """Spans kept for export that no export has taken yet, sent or failed."""
        with self._pending_lock:
            return self._pending

    def _settled(self, count: int) -> None:
        with self._pending_lock:
            self._pending = max(0, self._pending - count)

    def _after_fork(self) -> None:
        # A lock another thread held at the fork stays held in the child.
        self._marked_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending = 0  # the parent's queue isn't the child's

    # OpenTelemetry calls the provider's processors in turn and catches nothing, so these never
    # raise: a raise would fail the app's span and keep it from the processors after this one.
    def on_start(self, span: SdkSpan, parent_context: context.Context | None = None) -> None:
        try:
            # `parent_context` None means the span started in the current context.
            app = app_of(parent_context)
            if app is not None and app != self._app_id:
                with self._marked_lock:
                    self._marked[_span_key(span)] = span
        except Exception:
            pass

    def on_end(self, span: ReadableSpan) -> None:
        try:
            if self._marked:
                with self._marked_lock:
                    if self._marked.pop(_span_key(span), None) is not None:
                        return
            if self._keeps(span):
                with self._pending_lock:
                    self._pending += 1
                super().on_end(span)
        except Exception:
            pass

    def _keeps(self, span: ReadableSpan) -> bool:
        try:
            verdict = self._should_export(span)
        except Exception as error:
            self._report(RuntimeError(f"should_export_span raised {type(error).__name__}; the span was not sent"))
            return False
        if type(verdict) is not bool:
            self._report(TypeError(f"should_export_span returned a {type(verdict).__name__}, not a bool"))
            return False
        return verdict


class _Counted(SpanExporter):
    """The processor's exporter, telling it how many spans each export took, sent or not."""

    def __init__(self, inner: SpanExporter, settled: Callable[[int], None]) -> None:
        self._inner = inner
        self._settled = settled

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            return self._inner.export(spans)
        finally:
            self._settled(len(spans))

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self._inner.shutdown()


def _span_key(span: ReadableSpan) -> tuple[int, int]:
    # `on_end` gets a copy of the span `on_start` got, so spans are matched by their ids.
    span_context = span.get_span_context()
    return (span_context.trace_id, span_context.span_id) if span_context is not None else (0, 0)


class TraceExporter(SpanExporter):
    """OpenTelemetry's OTLP exporter, sending each export with only Appcues' headers, in requests
    under Appcues' body limit, and telling `on_error` of each export it gives up on (after its own
    retries) and of a redirect, which it counts as a success but which delivers nothing.

    The headers and the status of each export come from a session the SDK hands the stock exporter.
    If a later OpenTelemetry refuses it, no spans are sent: the stock exporter on its own would add
    the app's OTLP header variables, another vendor's key say, to every export. That is reported
    when the exporter is made, and the app keeps running."""

    def __init__(self, endpoint: str, app_key: str, report: Callable[[RequestFailure], None]) -> None:
        self._report = report
        self._authorization = f"Bearer {app_key}"
        self._options: dict[str, Any] = {
            "endpoint": endpoint,
            "compression": Compression.Gzip,
            "timeout": _EXPORT_TIMEOUT,
        }
        self._session: _OwnHeaders | None = None
        self._inner: OTLPSpanExporter | None = None
        try:
            self._build()
        except Exception as error:
            self._inner = None
            report(
                RequestFailure(
                    "traces",
                    None,
                    RuntimeError(
                        "spans are not sent: this OpenTelemetry's OTLP exporter refused the SDK's HTTP session "
                        f"({type(error).__name__})"
                    ),
                )
            )

        _FORK_SAFE.add(self)

    def _build(self) -> None:
        session = _OwnHeaders(self._authorization)
        self._inner = OTLPSpanExporter(session=session, **self._options)
        self._session = session

    def _after_fork(self) -> None:
        # A new session in the child: the parent's pooled connection must not be shared with it.
        if self._inner is not None:
            try:
                self._build()
            except Exception:
                self._session, self._inner = None, None

    def export(self, spans: Any) -> SpanExportResult:
        if self._inner is None:
            return SpanExportResult.FAILURE
        delivered = True
        for batch in self._batches(list(spans)):
            delivered = self._send(batch) and delivered
        return SpanExportResult.SUCCESS if delivered else SpanExportResult.FAILURE

    def _batches(self, spans: list) -> list[list]:
        """The spans in batches whose request stays under Appcues' limit, halving as needed. A span
        over the limit alone can't be sent: it is dropped and reported."""
        size = _encoded_size(spans)
        if size is None or size <= _MAX_EXPORT_BYTES:
            return [spans] if spans else []
        if len(spans) == 1:
            self._report(
                RequestFailure(
                    "traces",
                    None,
                    ValueError(
                        f"span {spans[0].name!r} not sent: {size} bytes, over the {_MAX_EXPORT_BYTES}-byte limit"
                    ),
                )
            )
            return []
        half = len(spans) // 2
        return self._batches(spans[:half]) + self._batches(spans[half:])

    def _send(self, batch: list) -> bool:
        session, inner = self._session, self._inner
        if session is None or inner is None:
            return False
        session.last = (None, None)
        # OpenTelemetry's batch worker already exports with instrumentation suppressed; this keeps
        # it so on any path, so the app's HTTP instrumentation never records the export as a span
        # that this processor would then export, and so on.
        try:
            with untraced():
                result = inner.export(batch)
        except Exception:  # some exporters raise a network error instead of returning a failure
            result = SpanExportResult.FAILURE
        status, error = session.last
        if result is not SpanExportResult.SUCCESS or (status is not None and not 200 <= status < 300):
            if status is None and error is None:
                error = RuntimeError("the span export failed")
            self._report(RequestFailure("traces", status, error))
            return False
        return True

    def shutdown(self) -> None:
        if self._inner is not None:
            self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True if self._inner is None else self._inner.force_flush(timeout_millis)


def _encoded_size(spans: list) -> int | None:
    if _encode_spans is None:
        return None
    try:
        return _encode_spans(spans).ByteSize()
    except Exception:
        return None


# --- the client ------------------------------------------------------------------------------------


def processor_options() -> dict[str, int]:
    """Every `BatchSpanProcessor` setting, given explicitly so OpenTelemetry never parses its batch
    processor variables itself: one it can't use (`0`, `-1`, a batch above the queue) would
    raise. A usable positive value is honoured; anything else gets the default."""
    queue = _positive_env("OTEL_BSP_MAX_QUEUE_SIZE") or _DEFAULT_QUEUE
    return {
        "max_queue_size": queue,
        "max_export_batch_size": min(_positive_env("OTEL_BSP_MAX_EXPORT_BATCH_SIZE") or _BATCH_SIZE, queue),
        "schedule_delay_millis": _positive_env("OTEL_BSP_SCHEDULE_DELAY") or 5000,
        "export_timeout_millis": _positive_env("OTEL_BSP_EXPORT_TIMEOUT") or 30000,
    }


class NoopProcessor(SpanProcessor):
    """A disabled client's span processor: it starts no thread, keeps nothing and sends nothing,
    so the app's setup code runs unchanged."""

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        pass

    def on_end(self, span: Any) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True
