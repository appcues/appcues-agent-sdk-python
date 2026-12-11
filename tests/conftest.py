"""One global tracer provider for the tests, exporting to memory, as an app's own provider would.
Registered once: OpenTelemetry lets a process set its global provider only once."""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)


@pytest.fixture
def spans():
    """The in-memory exporter, emptied: `spans.get_finished_spans()` after the test's calls."""
    EXPORTER.clear()
    return EXPORTER


import json  # noqa: E402

import httpx  # noqa: E402


class Answer:
    """A scripted answer: a status and a JSON body (or text, when `body` is a str)."""

    def __init__(self, status, body=None):
        self.status = status
        self.body = body


def ok(body):
    return Answer(200, body)


class FakeHttp:
    """An httpx transport for tests (`http=fake.transport`). Records every request as a dict of
    `url`, lowercased `headers`, JSON `body` and the read `timeout`. The writes (identify, group,
    track, score) are answered by `writes`, by default `200 {"ok": true}`; the agent calls by
    `handler`, by default a 200 with no context. Either returns an `Answer` or raises.
    `of(endpoint)` flushes `client` first when one is set, so the background writes so far are in;
    `of("writes")` gives all four kinds in the order sent."""

    def __init__(self, handler=None, writes=None):
        self.calls = []
        self.handler = handler or (lambda call: ok({"items": [], "state": None}))
        self.writes = writes or (lambda call: ok({"ok": True}))
        self.client = None
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request):
        call = {
            "url": str(request.url),
            "headers": {name.lower(): value for name, value in request.headers.items()},
            "body": json.loads(request.content),
            "timeout": request.extensions.get("timeout", {}).get("read"),
        }
        self.calls.append(call)
        answer = (self.writes if _write_of(call["url"]) else self.handler)(call)
        if isinstance(answer.body, str):
            return httpx.Response(answer.status, text=answer.body)
        return httpx.Response(answer.status, json=answer.body)

    def of(self, endpoint):
        if self.client is not None:
            self.client.flush(5)
        if endpoint == "writes":
            return [call for call in self.calls if _write_of(call["url"])]
        suffix = {"context": "/v1/agent/context", "tool": "/v1/agent/tools/appcues_agent_context"}
        return [call for call in self.calls if call["url"].endswith(suffix.get(endpoint, f"/v1/agent/{endpoint}"))]


WRITES = ("identify", "group", "track", "score")


def _write_of(url):
    """The write a URL is for, or None for the agent calls and traces."""
    return next((name for name in WRITES if url.endswith(f"/v1/agent/{name}")), None)


# --- no test client may point at a real host ---------------------------------------------------

import urllib.parse  # noqa: E402

from appcues_agent import _aio, _sdk  # noqa: E402

# A closed local port, or the reserved `.test` names (RFC 2606, never resolved) that the
# `MockTransport` tests answer themselves.
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _local(host):
    name = urllib.parse.urlsplit(host).hostname or ""
    return name in LOCAL_HOSTS or name.endswith(".test")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_host_config: the test checks the default host itself, over a mock transport"
    )


@pytest.fixture(autouse=True)
def only_local_endpoints(monkeypatch, request):
    """Fail any test that builds a client without an explicit local endpoint: a client of the
    default host would send to Appcues if anything in the SDK or the test went wrong."""
    real = _sdk._config

    def checked(*args, **kwargs):
        config = real(*args, **kwargs)
        # No host at all (a bad endpoint) is safe: there is nothing to send to.
        if config.host and not _local(config.host) and "real_host_config" not in request.keywords:
            pytest.fail(f"a test client was built for {config.host}: pass endpoint= a local URL", pytrace=False)
        return config

    monkeypatch.setattr(_sdk, "_config", checked)
    monkeypatch.setattr(_aio, "_config", checked)
