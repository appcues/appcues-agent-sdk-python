"""The SDK's own requests to Appcues run with OpenTelemetry's suppress-instrumentation key set, so
an app's HTTP instrumentor makes no span for them inside the turn; the app's own requests still get
theirs, and the turn's traceparent still goes to Appcues."""

import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import requests
from conftest import Answer, FakeHttp
from opentelemetry import context, trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider

from appcues_agent import init, init_async

KEY = "agent-app-1:test-secret"


def test_context_tool_and_write_requests_are_sent_with_instrumentation_suppressed_and_the_traceparent():
    seen = []

    def handler(call):
        seen.append(context.get_value(context._SUPPRESS_INSTRUMENTATION_KEY))
        return Answer(200, {"items": [], "state": None})

    http = FakeHttp(handler, writes=handler)
    c = init(KEY, endpoint="http://api.test", http=http.transport)
    http.client = c
    session = c.session("user-1", session_id="conv-1")
    with session.turn() as turn:
        session.context()
        session.handle_tool_call({"action": "load"})
    c.identify("user-1")
    c.flush(5)
    assert seen == [True, True, True]
    assert http.of("context")[0]["body"]["traceparent"].split("-")[1] == turn.trace_id
    assert context.get_value(context._SUPPRESS_INSTRUMENTATION_KEY) is None  # set only for the request

    async def main():
        ac = init_async(KEY, endpoint="http://api.test", http=http.transport)
        async with ac.session("user-1", session_id="conv-1").turn():
            await ac.session("user-1", session_id="conv-1").context()
        assert context.get_value(context._SUPPRESS_INSTRUMENTATION_KEY) is None

    asyncio.run(main())
    assert seen[-1] is True


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self._answer(json.dumps({"items": [], "state": None}).encode())

        def do_GET(self):
            self._answer(b"{}")

        def _answer(self, body):
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_with_the_httpx_instrumentor_on_only_the_apps_own_request_gets_a_span(spans, server):
    instrumentation = pytest.importorskip("opentelemetry.instrumentation.httpx")
    instrumentor = instrumentation.HTTPXClientInstrumentor()
    instrumentor.instrument(tracer_provider=trace.get_tracer_provider())
    try:
        c = init(KEY, endpoint=server)
        session = c.session("user-1", session_id="conv-1")
        with session.turn():
            session.context()
            httpx.get(f"{server}/app/own")

        async def main():
            ac = init_async(KEY, endpoint=server)
            async with ac.session("user-1", session_id="conv-1").turn():
                await ac.session("user-1", session_id="conv-1").context()
                async with httpx.AsyncClient() as http:
                    await http.get(f"{server}/app/own-async")

        asyncio.run(main())
        c.flush(5)
    finally:
        instrumentor.uninstrument()
    urls = [
        str(span.attributes.get("url.full") or span.attributes.get("http.url")) for span in spans.get_finished_spans()
    ]
    clients = [url for url in urls if url.startswith("http://127.0.0.1")]
    assert sorted(clients) == [f"{server}/app/own", f"{server}/app/own-async"], urls


# --- no export loop: the processor sends every span, so the SDK's own requests must make none ---


@pytest.fixture
def collector():
    """A server for both the SDK's calls and its span exports, keeping each export's span names."""
    yield from _collector()


@pytest.fixture
def second_collector():
    yield from _collector()


def _collector():
    exported, paths = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", 0)))
            paths.append(self.path)
            if self.path == "/v1/traces":
                body = gzip.decompress(raw) if self.headers.get("content-encoding") == "gzip" else raw
                request = ExportTraceServiceRequest()
                request.ParseFromString(body)
                exported.extend(
                    span.name for rs in request.resource_spans for ss in rs.scope_spans for span in ss.spans
                )
                answer, kind = b"", "application/x-protobuf"
            else:
                answer, kind = json.dumps({"items": [], "state": None, "ok": True}).encode(), "application/json"
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def do_GET(self):
            self.do_POST()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", exported, paths
    httpd.shutdown()
    httpd.server_close()


def everything(span):
    """A `should_export_span` that sends every span, the setting under which a loop could start."""
    return True


def test_the_sdks_own_requests_make_no_spans_so_exporting_every_span_never_loops(collector, monkeypatch):
    endpoint, exported, paths = collector
    provider = TracerProvider()
    # The SDK's own tracer comes from this provider; one passed explicitly (the instrumentors') wins.
    monkeypatch.setattr(trace, "get_tracer", _tracer_from(provider))
    # Only the flushes export: the batch timer mustn't split the export, whatever the machine's speed.
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "600000")
    client = init(KEY, endpoint=endpoint)
    provider.add_span_processor(client.span_processor(should_export_span=everything))  # every span

    # The app's HTTP instrumentation, the real instrumentors: httpx's (the SDK's agent calls and
    # writes) and requests' (the span exporter's client).
    httpx_instrumentation = pytest.importorskip("opentelemetry.instrumentation.httpx")
    requests_instrumentation = pytest.importorskip("opentelemetry.instrumentation.requests")
    instrumentors = [
        httpx_instrumentation.HTTPXClientInstrumentor(),
        requests_instrumentation.RequestsInstrumentor(),
    ]
    for instrumentor in instrumentors:
        instrumentor.instrument(tracer_provider=provider)
    try:
        session = client.session("user-1", session_id="conv-1")
        session.context()  # outside any turn: its HTTP span, if there were one, would be exported
        client.identify("user-1")
        httpx.get(f"{endpoint}/app/own")  # the app's own requests still get their spans
        requests.get(f"{endpoint}/app/own-requests", timeout=5)
        provider.get_tracer("the-app").start_span("app.work").end()
        for _ in range(3):  # each export would make a span, exported by the next flush, and so on
            client.flush(5)
    finally:
        for instrumentor in instrumentors:
            instrumentor.uninstrument()
    # Only the app's two requests ("GET", one by each instrumentor) and its own span: none for
    # context, the write or the export, and so one export, with nothing after it to send.
    assert sorted(exported) == ["GET", "GET", "app.work"]
    # Each request once; the identify write is on a background thread, so in any order.
    assert sorted(paths) == sorted(
        ["/v1/agent/context", "/v1/agent/identify", "/app/own", "/app/own-requests", "/v1/traces"]
    )
    client.shutdown()


def test_two_clients_on_different_endpoints_never_trace_each_others_exports(collector, second_collector, monkeypatch):
    # Both processors on one provider send every span, so if one client's export made a span, the
    # other would send it to its endpoint, whose export would make a span for the first, and so on.
    provider = TracerProvider()
    monkeypatch.setattr(trace, "get_tracer", _tracer_from(provider))
    (endpoint_a, exported_a, paths_a), (endpoint_b, exported_b, paths_b) = collector, second_collector
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "600000")  # only the flushes export
    a = init("app-a:secret", endpoint=endpoint_a)
    b = init("app-b:secret", endpoint=endpoint_b)
    provider.add_span_processor(a.span_processor(should_export_span=everything))
    provider.add_span_processor(b.span_processor(should_export_span=everything))
    httpx_instrumentation = pytest.importorskip("opentelemetry.instrumentation.httpx")
    requests_instrumentation = pytest.importorskip("opentelemetry.instrumentation.requests")
    instrumentors = [httpx_instrumentation.HTTPXClientInstrumentor(), requests_instrumentation.RequestsInstrumentor()]
    for instrumentor in instrumentors:
        instrumentor.instrument(tracer_provider=provider)
    try:
        a.identify("user-1")
        b.identify("user-1")
        provider.get_tracer("the-app").start_span("app.work").end()
        for _ in range(3):
            a.flush(5)
            b.flush(5)
    finally:
        for instrumentor in instrumentors:
            instrumentor.uninstrument()
    assert exported_a == ["app.work"] and exported_b == ["app.work"]
    assert paths_a.count("/v1/traces") == 1 and paths_b.count("/v1/traces") == 1
    a.shutdown()
    b.shutdown()


def _tracer_from(provider):
    """A stand-in for `trace.get_tracer` with `provider` as the global one. It honours an explicit
    `tracer_provider`: a module imported while it's patched (an instrumentation) keeps it."""

    def get_tracer(name, version=None, tracer_provider=None, *args, **kwargs):
        return (tracer_provider or provider).get_tracer(name, version)

    return get_tracer
