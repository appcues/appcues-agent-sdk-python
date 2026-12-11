"""Export to /v1/traces, and flush and shutdown, against an in-process HTTP server. `start_tracing`
sets the process's global provider, which the other tests already set, so its test runs in a
subprocess."""

import gzip
import logging
import os
import signal
import subprocess
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest
import requests
from conftest import Answer, FakeHttp
from opentelemetry import context, trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult

from appcues_agent import _tracing, init
from appcues_agent._turn import with_app

KEY = "agent-app-1:test-secret"
TRANSPORT = {"host", "accept", "accept-encoding", "connection", "content-length", "user-agent"}


def everything(span):
    """A `should_export_span` that sends every span: these tests are about the export, not the choice."""
    return True


@pytest.fixture(autouse=True)
def in_the_apps_turn():
    """These tests are about the export, so their spans start where a turn would put them: in a
    context carrying the app. Which spans are kept is tested in test_routing.py."""
    token = context.attach(with_app("agent-app-1"))
    yield
    context.detach(token)


@pytest.fixture
def server():
    """A server that answers 200 to every request and keeps each one's path, headers and decoded
    export."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["content-length"]))
            body = gzip.decompress(raw) if self.headers.get("content-encoding") == "gzip" else raw
            export = ExportTraceServiceRequest()
            export.ParseFromString(body)
            received.append(
                {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "export": export}
            )
            self.send_response(200)
            self.send_header("content-type", "application/x-protobuf")
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", received
    httpd.shutdown()
    httpd.server_close()


def span_names(request):
    return [
        span.name
        for resource in request["export"].resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]


def resource_keys(request):
    return {attr.key for resource in request["export"].resource_spans for attr in resource.resource.attributes}


def test_span_processor_exports_protobuf_with_the_key_and_gzip_in_batches_of_128_adding_no_resource_attributes(
    server,
):
    endpoint, received = server
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
    processor = client.span_processor(should_export_span=everything)
    assert client.span_processor() is processor
    provider = TracerProvider()
    provider.add_span_processor(processor)
    provider.get_tracer("the-app").start_span("app.work").end()
    client.flush()
    for _ in range(300):
        provider.get_tracer("the-app").start_span("app.more").end()
    client.flush()

    request, *batches = received
    assert sum(len(span_names(batch)) for batch in batches) == 300
    assert max(len(span_names(batch)) for batch in batches) == 128
    assert request["path"] == "/v1/traces"
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["headers"]["content-type"] == "application/x-protobuf"
    assert request["headers"]["content-encoding"] == "gzip"
    assert span_names(request) == ["app.work"]
    assert "appcues.sdk.name" not in resource_keys(request)
    client.shutdown()


def test_the_exporter_ignores_all_18_otlp_variables_the_app_may_have_set(server, tmp_path):
    endpoint, received = server
    env = {}
    for prefix in ["OTEL_EXPORTER_OTLP_", "OTEL_EXPORTER_OTLP_TRACES_"]:
        env.update(
            {
                f"{prefix}ENDPOINT": "http://127.0.0.1:9/elsewhere/v1/traces",
                f"{prefix}HEADERS": "authorization=Bearer langfuse-key,x-appcues-key=another-app:secret,"
                "content-encoding=deflate,content-type=text/plain",
                f"{prefix}COMPRESSION": "none",
                f"{prefix}TIMEOUT": "1",
                f"{prefix}PROTOCOL": "grpc",
                f"{prefix}CERTIFICATE": str(tmp_path / "private-ca.pem"),
                f"{prefix}CLIENT_KEY": str(tmp_path / "client.key"),
                f"{prefix}CLIENT_CERTIFICATE": str(tmp_path / "client.pem"),
                f"{prefix}INSECURE": "true",
            }
        )
    assert len(env) == 18
    sent = []
    send = requests.adapters.HTTPAdapter.send

    def recording(adapter, request, **kwargs):
        sent.append({key: kwargs[key] for key in ["verify", "cert", "timeout"]})
        return send(adapter, request, **kwargs)

    with mock.patch.dict(os.environ, env), mock.patch.object(requests.adapters.HTTPAdapter, "send", recording):
        for bundle in ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"]:
            os.environ.pop(bundle, None)
        client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
        provider = TracerProvider()
        provider.add_span_processor(client.span_processor(should_export_span=everything))
        provider.get_tracer("the-app").start_span("app.work").end()
        client.flush()

    [request] = received
    assert request["path"] == "/v1/traces"
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["headers"]["content-encoding"] == "gzip"
    assert request["headers"]["content-type"] == "application/x-protobuf"
    assert span_names(request) == ["app.work"]
    assert sorted(set(request["headers"]) - TRANSPORT) == ["authorization", "content-encoding", "content-type"]
    assert "langfuse" not in repr(request["headers"])
    # The exporter passes what is left of its timeout: 10 s, not the variable's 1 s.
    [settings] = sent
    assert (settings["verify"], settings["cert"]) == (True, None)
    assert 9 < settings["timeout"] <= 10
    client.shutdown()


def test_the_exporter_follows_no_redirect_so_the_key_goes_nowhere_else(server):
    elsewhere, received = server

    redirected = []

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            redirected.append(self.path)
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(307)
            self.send_header("location", f"{elsewhere}/v1/traces")
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    # OpenTelemetry 1.45's transport asks for no redirects itself; earlier ones asked to follow
    # them, as this does, and the session must refuse anyway.
    request = requests.Session.request

    def following(session, *args, **kwargs):
        return request(session, *args, **{**kwargs, "allow_redirects": True})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    errors = []
    try:
        patch = mock.patch.object(requests.Session, "request", following)
        patch.start()
        client = init(
            KEY,
            endpoint=f"http://127.0.0.1:{httpd.server_address[1]}",
            http=FakeHttp().transport,
            on_error=errors.append,
        )
        provider = TracerProvider()
        provider.add_span_processor(client.span_processor(should_export_span=everything))
        provider.get_tracer("the-app").start_span("app.work").end()
        client.flush()
        client.shutdown()
    finally:
        patch.stop()
        httpd.shutdown()
        httpd.server_close()
    assert redirected == ["/v1/traces"]
    assert received == []
    # OpenTelemetry counts a 3xx as delivered; the spans are lost, so on_error hears it.
    assert [(e.endpoint, e.status) for e in errors] == [("traces", 307)]


def test_without_the_variables_too_only_the_key_and_content_headers(server):
    endpoint, received = server
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    provider.get_tracer("the-app").start_span("app.work").end()
    client.flush()
    assert sorted(set(received[0]["headers"]) - TRANSPORT) == ["authorization", "content-encoding", "content-type"]
    client.shutdown()


def test_flush_waits_for_writes_in_flight_and_exports_the_spans_the_processor_holds(server):
    endpoint, received = server
    blocked, release = threading.Event(), threading.Event()
    written = []

    def writes(call):
        blocked.set()
        release.wait(5)
        written.append(call["url"])
        return Answer(200, {"ok": True})

    client = init(KEY, endpoint=endpoint, http=FakeHttp(writes=writes).transport)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    client.identify("user-1")
    provider.get_tracer("the-app").start_span("pending.span").end()
    try:
        assert blocked.wait(5)
        flushing = threading.Thread(target=client.flush)
        flushing.start()
        flushing.join(0.2)
        assert flushing.is_alive()  # still waiting on the write, which can't finish until released
    finally:
        release.set()
    flushing.join(5)
    assert not flushing.is_alive()
    assert len(written) == 1
    assert any("pending.span" in span_names(request) for request in received)
    client.shutdown()


def test_shutdown_flushes_then_shuts_the_processor_down(server):
    endpoint, received = server
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    provider.get_tracer("the-app").start_span("before.shutdown").end()
    client.shutdown()
    provider.get_tracer("the-app").start_span("after.shutdown").end()
    client.flush()
    assert [span_names(request) for request in received] == [["before.shutdown"]]


E2_SCRIPT = """
import sys
from opentelemetry import trace
import httpx
from appcues_agent import _sdk, init

errors = []
http = httpx.MockTransport(lambda request: httpx.Response(202, json={}))
client = init("agent-app-1:test-secret", endpoint=sys.argv[1], http=http, on_error=errors.append)
assert client.start_tracing(service_name="support-bot") is True
provider = trace.get_tracer_provider()
assert client.start_tracing() is True
assert trace.get_tracer_provider() is provider
assert errors == []
with client.session("user-1", session_id="s1").turn() as turn:
    turn.start_tool_call("lookup").end()
client.shutdown()
"""


def test_start_tracing_registers_a_provider_whose_turn_spans_reach_v1_traces_and_a_second_call_does_nothing(server):
    endpoint, received = server
    subprocess.run([sys.executable, "-c", E2_SCRIPT, endpoint], check=True, timeout=60)
    [request] = received
    assert span_names(request) == ["execute_tool lookup", "invoke_agent"]
    [resource] = request["export"].resource_spans
    attrs = {attr.key: attr.value.string_value for attr in resource.resource.attributes}
    assert attrs["service.name"] == "support-bot"
    assert attrs["appcues.sdk.name"] == "appcues-sdk-python"
    assert [scope.scope.name for scope in resource.scope_spans] == ["appcues-agent"]


def test_start_tracing_with_another_provider_registered_registers_nothing_and_tells_on_error(server):
    # The e2e repro: the app (Phoenix, Logfire, an APM) registered a provider first. The test
    # process has one too (conftest), so this runs in-process.
    endpoint, received = server
    registered = trace.get_tracer_provider()
    errors = []
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport, on_error=errors.append)
    assert client.start_tracing() is False
    assert trace.get_tracer_provider() is registered
    [failure] = errors
    assert (failure.endpoint, failure.status) == ("traces", None)
    assert "span_processor()" in str(failure.error)
    client.shutdown()
    assert received == []


@pytest.fixture
def answering():
    """A /v1/traces server that answers each export with the next status of a list (then 200), and
    `Retry-After: 0`, so the exporter's retries don't sleep."""
    servers = []

    def start(statuses):
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                status = statuses.pop(0) if statuses else 200
                hits.append(status)
                self.send_response(status)
                self.send_header("retry-after", "0")
                self.send_header("content-length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", hits

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def export_one(endpoint, errors):
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport, on_error=errors.append)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    provider.get_tracer("the-app").start_span("app.work").end()
    client.flush()
    client.shutdown()


def test_an_export_the_exporter_gives_up_on_tells_on_error_once_with_the_status_and_no_key(answering):
    endpoint, hits = answering([401])
    errors = []
    export_one(endpoint, errors)
    assert hits == [401]
    assert [(e.endpoint, e.status, e.error) for e in errors] == [("traces", 401, None)]

    endpoint, hits = answering([503] * 20)
    errors = []
    export_one(endpoint, errors)
    assert len(hits) > 1 and set(hits) == {503}  # retried, then given up on
    assert [(e.endpoint, e.status) for e in errors] == [("traces", 503)]
    assert "test-secret" not in repr(errors)


def test_a_retry_that_succeeds_reports_nothing(answering):
    endpoint, hits = answering([503])
    errors = []
    export_one(endpoint, errors)
    assert hits == [503, 200]
    assert errors == []


def test_a_network_failure_reports_an_error_that_holds_no_key():
    errors = []
    client = init(KEY, endpoint="http://127.0.0.1:9", http=FakeHttp().transport, on_error=errors.append)
    # The exporter's backoff is 2**retry times a random jitter: a jitter of 0 makes the retries immediate.
    with mock.patch("random.uniform", return_value=0.0):
        provider = TracerProvider()
        provider.add_span_processor(client.span_processor(should_export_span=everything))
        provider.get_tracer("the-app").start_span("app.work").end()
        client.flush()
    client.shutdown()
    [failure] = errors
    assert (failure.endpoint, failure.status, type(failure.error)) == ("traces", None, ConnectionError)
    assert "test-secret" not in repr(failure.error) and not hasattr(failure.error, "request")


def test_a_provider_registered_between_the_check_and_the_set_still_gives_false(server):
    # The race: another library registers a provider after start_tracing() checked. OpenTelemetry
    # keeps that one, so start_tracing() must not report True.
    endpoint, received = server
    errors = []
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport, on_error=errors.append)
    with mock.patch.object(trace, "get_tracer_provider", side_effect=[trace.ProxyTracerProvider(), TracerProvider()]):
        assert client.start_tracing() is False
    assert [(e.endpoint, e.status) for e in errors] == [("traces", None)]
    assert client.start_tracing() is False  # nothing kept: it checks again, and the conftest provider is there
    client.shutdown()


def test_an_export_is_split_so_each_request_stays_under_the_limit_and_a_span_over_it_alone_is_reported(server):
    endpoint, received = server
    errors = []
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport, on_error=errors.append)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    with mock.patch.object(_tracing, "_MAX_EXPORT_BYTES", 20_000):
        for i in range(60):
            provider.get_tracer("the-app").start_span(f"span.{i}", attributes={"text": "x" * 1_000}).end()
        provider.get_tracer("the-app").start_span("huge", attributes={"text": "x" * 30_000}).end()
        client.flush()
    assert len(received) > 3
    assert sorted(name for request in received for name in span_names(request)) == sorted(
        f"span.{i}" for i in range(60)
    )
    for request in received:
        assert request["export"].ByteSize() <= 20_000
    [failure] = errors
    assert (failure.endpoint, failure.status, type(failure.error)) == ("traces", None, ValueError)
    assert "'huge'" in str(failure.error) and "20000-byte limit" in str(failure.error)
    client.shutdown()


def test_the_limit_is_appcues_4000000_bytes_and_a_full_batch_of_large_model_spans_is_split(server):
    endpoint, received = server
    assert _tracing._MAX_EXPORT_BYTES == 4_000_000
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    for i in range(128):  # 128 model calls of 64KB input: about 8MB inflated in one batch
        provider.get_tracer("the-app").start_span(f"chat.{i}", attributes={"gen_ai.input.messages": "x" * 65_536}).end()
    client.flush()
    assert sum(len(span_names(request)) for request in received) == 128
    assert all(request["export"].ByteSize() <= 4_000_000 for request in received)
    assert len(received) >= 3
    client.shutdown()


class RefusesTheSession(_tracing.OTLPSpanExporter):
    """An OpenTelemetry whose exporter no longer takes a session."""

    def __init__(self, *args, **kwargs):
        if "session" in kwargs:
            raise TypeError("unexpected keyword argument 'session'")
        super().__init__(*args, **kwargs)


def test_an_exporter_that_refuses_the_session_sends_no_spans_so_the_apps_otlp_headers_never_reach_appcues(
    server, caplog
):
    endpoint, received = server
    env = {
        "OTEL_EXPORTER_OTLP_HEADERS": "authorization=Bearer langfuse-key,x-langfuse=secret",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "x-other-vendor=secret",
    }
    with mock.patch.dict(os.environ, env), mock.patch.object(_tracing, "OTLPSpanExporter", RefusesTheSession):
        client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
        provider = TracerProvider()
        with caplog.at_level(logging.WARNING, logger="appcues_agent"):
            provider.add_span_processor(client.span_processor(should_export_span=everything))
            for _ in range(3):
                provider.get_tracer("the-app").start_span("app.work").end()
                client.flush()
    assert received == []
    # Other tests' background threads may log too: count only this warning.
    assert sum("spans are not sent" in record.getMessage() for record in caplog.records) == 1
    assert "langfuse" not in caplog.text
    client.shutdown()


def test_a_refused_session_is_reported_once_to_on_error_and_the_app_keeps_running(server):
    endpoint, received = server
    errors = []
    with mock.patch.object(_tracing, "OTLPSpanExporter", RefusesTheSession):
        client = init(KEY, endpoint=endpoint, http=FakeHttp().transport, on_error=errors.append)
        provider = TracerProvider()
        provider.add_span_processor(client.span_processor(should_export_span=everything))
        for _ in range(3):
            provider.get_tracer("the-app").start_span("app.work").end()
        client.flush()
        client.shutdown()
    assert received == []
    [failure] = errors
    assert (failure.endpoint, failure.status, type(failure.error)) == ("traces", None, RuntimeError)


def test_the_stock_exporter_is_wrapped_not_subclassed_and_its_result_reaches_the_processor():
    exporter = _tracing.TraceExporter("http://127.0.0.1:9/v1/traces", KEY, lambda failure: None)
    assert not isinstance(exporter, _tracing.OTLPSpanExporter)
    with mock.patch.object(exporter._inner, "export", return_value=SpanExportResult.FAILURE):
        assert exporter.export([mock.Mock(name="span")]) is SpanExportResult.FAILURE
    exporter.shutdown()


def test_the_session_forces_verify_and_cert_even_when_the_exporter_passes_them_per_request():
    # Older OTLP exporters pass their certificate variables with each request, not on the session.
    sent = []

    def recording(adapter, request, **kwargs):
        sent.append((kwargs["verify"], kwargs["cert"]))
        raise requests.ConnectionError("not sent")

    session = _tracing._OwnHeaders(f"Bearer {KEY}")
    with mock.patch.object(requests.adapters.HTTPAdapter, "send", recording), mock.patch.dict(os.environ):
        for bundle in ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"]:
            os.environ.pop(bundle, None)
        for call in range(2):
            if call:
                os.environ["REQUESTS_CA_BUNDLE"] = "/etc/company-ca.pem"  # requests' own variable is kept
            with pytest.raises(requests.ConnectionError):
                session.post("http://127.0.0.1:9/v1/traces", data=b"", verify="/private-ca.pem", cert="client.pem")
    assert sent == [(True, None), ("/etc/company-ca.pem", None)]


@pytest.mark.parametrize(
    ("env", "batch"),
    [
        ({}, 128),
        ({"OTEL_BSP_MAX_QUEUE_SIZE": "64", "OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "32"}, 32),
        ({"OTEL_BSP_MAX_QUEUE_SIZE": "64"}, 64),
        ({"OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "500"}, 500),
        ({"OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "lots"}, 128),
        # Values OpenTelemetry would raise on: the defaults instead, so no config value raises.
        ({"OTEL_BSP_MAX_QUEUE_SIZE": "0", "OTEL_BSP_SCHEDULE_DELAY": "0", "OTEL_BSP_EXPORT_TIMEOUT": "-1"}, 128),
        ({"OTEL_BSP_MAX_QUEUE_SIZE": "-1", "OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "99999"}, 2048),
    ],
)
def test_the_processor_takes_the_hosts_batch_size_capped_at_its_queue(env, batch):
    made = []
    real = _tracing.BatchSpanProcessor.__init__

    def recording(self, exporter, **options):
        made.append(options.get("max_export_batch_size"))
        real(self, exporter, **options)

    with mock.patch.dict(os.environ), mock.patch.object(_tracing.BatchSpanProcessor, "__init__", recording):
        for name in [
            "OTEL_BSP_MAX_QUEUE_SIZE",
            "OTEL_BSP_MAX_EXPORT_BATCH_SIZE",
            "OTEL_BSP_SCHEDULE_DELAY",
            "OTEL_BSP_EXPORT_TIMEOUT",
        ]:
            os.environ.pop(name, None)
        os.environ.update(env)
        client = init(KEY, endpoint="http://127.0.0.1:9", http=FakeHttp().transport)
        client.span_processor()  # a batch above the queue would raise here
    assert made == [batch]
    client.shutdown(1)


def test_a_forked_child_exports_on_its_own_connection_not_the_parents(server):
    endpoint, received = server
    client = init(KEY, endpoint=endpoint, http=FakeHttp().transport)
    provider = TracerProvider()
    provider.add_span_processor(client.span_processor(should_export_span=everything))
    provider.get_tracer("the-app").start_span("parent.work").end()
    client.flush()  # the parent's session now holds a pooled connection
    exporter = client._processor.span_exporter
    parents = exporter._session
    read, write = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # forking a process that has threads
        child = os.fork()
    if child == 0:
        signal.alarm(10)  # a hang is killed and fails the test, instead of hanging it
        # requests looks up proxies; macOS's system lookup crashes in a forked child, this one doesn't.
        os.environ["NO_PROXY"] = "*"
        try:
            provider.get_tracer("the-app").start_span("child.work").end()
            client.flush()
            # The child's export went out on a session of its own.
            own = exporter._session is not parents and exporter._session.last == (200, None)
            os.write(write, b"own" if own else b"shared")
        finally:
            os._exit(0)
    os.close(write)
    _, status = os.waitpid(child, 0)
    answer = os.read(read, 10)
    os.close(read)
    client.shutdown(5)
    assert os.waitstatus_to_exitcode(status) == 0
    assert answer == b"own"
    assert sorted(name for request in received for name in span_names(request)) == ["child.work", "parent.work"]


def test_an_exporter_that_raises_is_reported_not_left_to_the_batch_worker():
    errors = []
    client = init(KEY, endpoint="http://127.0.0.1:9", http=FakeHttp().transport, on_error=errors.append)
    processor = client.span_processor(should_export_span=everything)
    exporter = processor.span_exporter
    with mock.patch.object(exporter._inner, "export", side_effect=requests.ConnectionError("refused")):
        assert exporter.export([]) is SpanExportResult.SUCCESS  # nothing to send, nothing tried
        provider = TracerProvider()
        provider.add_span_processor(processor)
        provider.get_tracer("the-app").start_span("app.work").end()
        client.flush()
    client.shutdown(1)
    assert [(failure.endpoint, failure.status) for failure in errors] == [("traces", None)]
