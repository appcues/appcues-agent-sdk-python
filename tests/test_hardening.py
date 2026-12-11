"""Fixes from the pre-release review: no credential in an error, a streamed turn closed from another
task, one async HTTP client per event loop, a bad `metadata` or `tools` left out instead of
raising, own-shape usage checked, and the processor's locks reset after a fork."""

import asyncio
import gc
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import httpx
import pytest
from conftest import Answer, FakeHttp
from opentelemetry import context, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from appcues_agent import _aio, _sdk, _tracing, init, init_async

KEY = "agent-app-1:test-secret"
SID = "conv-1"


def client(http=None, **options):
    failures = []
    http = http or FakeHttp()
    c = init(KEY, endpoint="http://api.test", http=http.transport, on_error=failures.append, **options)
    http.client = c
    return c, http, failures


# --- 1: no credential in an error ---


def test_a_write_over_a_real_connection_carries_the_key_and_reads_a_200():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            received.append((self.path, self.headers["authorization"], json.loads(body)))
            payload = b'{"ok": true}'
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        failures = []
        c = init(KEY, endpoint=f"http://127.0.0.1:{httpd.server_address[1]}", on_error=failures.append)
        c.identify("user-1")
        c.flush(5)
        c.shutdown(5)
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert (received, failures) == (
        [("/v1/agent/identify", f"Bearer {KEY}", {"user_id": "user-1", "properties": {}})],
        [],
    )


def test_a_4xx_from_a_write_reaches_on_error_with_appcues_message_cut_and_without_the_key():
    answers = {
        "identify": Answer(400, {"message": "properties names can't start with _"}),
        "group": Answer(422, {"message": f"bad key {KEY} " + "x" * 400}),
        "track": Answer(400, {"other": "no message"}),
        "score": Answer(503, {"message": "unavailable"}),
    }
    c, _, failures = client(FakeHttp(writes=lambda call: answers[call["url"].rsplit("/", 1)[-1]]))
    c.identify("user-1", {"_x": 1})
    c.group("user-1", "acme")
    session = c.session("user-1", session_id=SID)
    session.track("Viewed")
    session.score("helpful", value=1)
    c.flush(5)
    got = {failure.endpoint: failure for failure in failures}
    assert (got["identify"].status, str(got["identify"].error)) == (400, "properties names can't start with _")
    group = str(got["group"].error)
    assert got["group"].status == 422 and len(group) == 300
    assert "test-secret" not in group and group.startswith("bad key <redacted> x")
    assert (got["track"].status, got["track"].error) == (400, None)
    assert (got["score"].status, got["score"].error) == (503, None)


def test_with_no_on_error_the_warning_carries_appcues_message_without_the_key(caplog):
    answers = {
        "identify": Answer(400, {"message": f"properties names can't start with _ (key {KEY})"}),
        "group": Answer(400, {}),
    }
    http = FakeHttp(writes=lambda call: answers[call["url"].rsplit("/", 1)[-1]])
    c = init(KEY, endpoint="http://api.test", http=http.transport)
    with caplog.at_level(logging.WARNING, logger="appcues_agent"):
        c.identify("user-1", {"_x": 1})
        c.flush(5)
        c.group("user-1", "acme")
        c.flush(5)
    assert [record.getMessage() for record in caplog.records] == [
        "Appcues identify request failed: status 400: properties names can't start with _ (key <redacted>)",
        "Appcues group request failed: status 400",
    ]
    assert "test-secret" not in caplog.text


def test_a_4xx_whose_body_cant_be_parsed_keeps_its_status_with_no_error():
    def deep(request):
        return httpx.Response(400, content=b"[" * 200_000, headers={"content-type": "application/json"})

    failures = []
    c = init(KEY, endpoint="http://api.test", http=httpx.MockTransport(deep), on_error=failures.append)
    c.identify("user-1")
    c.flush(5)
    assert [(failure.endpoint, failure.status, failure.error) for failure in failures] == [("identify", 400, None)]


def test_control_characters_in_appcues_message_become_spaces_before_the_cut(caplog):
    hostile = f"a\r\nfake line\u001b[31m\t\x00\x7f\x85\u2028\u2029\u202a\u202e\u2066\u2069 {KEY} " + "z" * 400
    http = FakeHttp(writes=lambda call: Answer(400, {"message": hostile}))
    failures = []
    c = init(KEY, endpoint="http://api.test", http=http.transport, on_error=failures.append)
    quiet = init(KEY, endpoint="http://api.test", http=http.transport)
    c.identify("user-1")
    c.flush(5)
    with caplog.at_level(logging.WARNING, logger="appcues_agent"):
        quiet.identify("user-1")
        quiet.flush(5)
    [failure] = failures
    text = str(failure.error)
    assert text.startswith("a  fake line [31m" + " " * 11 + "<redacted> z") and len(text) == 300
    stripped = {*range(32), *range(0x7F, 0xA0), 0x2028, 0x2029, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}
    assert not any(ord(char) in stripped for char in text)
    [record] = caplog.records
    assert "\n" not in record.getMessage() and "\x1b" not in record.getMessage()
    assert "test-secret" not in caplog.text


@pytest.mark.parametrize("use_async", [False, True], ids=["init", "init_async"])
def test_a_context_or_tool_answer_that_cant_be_parsed_keeps_its_status(use_async):
    def deep(request):
        status = 400 if request.url.path.endswith("/context") else 200
        return httpx.Response(status, content=b"[" * 200_000, headers={"content-type": "application/json"})

    failures = []
    options = {"endpoint": "http://api.test", "http": httpx.MockTransport(deep), "on_error": failures.append}

    async def calls():
        c = init_async(KEY, **options)
        session = c.session("user-1", session_id=SID)
        return await session.context(state="s1"), await session.handle_tool_call({"action": "load"})

    if use_async:
        context, result = asyncio.run(calls())
    else:
        session = init(KEY, **options).session("user-1", session_id=SID)
        context, result = session.context(state="s1"), session.handle_tool_call({"action": "load"})
    assert (context.state, context.text, result.is_error) == ("s1", "", True)
    assert [(failure.endpoint, failure.status) for failure in failures] == [("context", 400), ("tool", 200)]


@pytest.mark.parametrize(
    "message",
    ["refused: test-secret is not valid", "x" * 290 + "test-secret", "x" * 295 + "test-secret"],
    ids=["inside", "before-the-cut", "across-the-cut"],
)
def test_the_bare_secret_in_appcues_message_is_redacted_even_at_the_cut(message):
    failures = []
    http = FakeHttp(writes=lambda call: Answer(400, {"message": message}))
    c = init(KEY, endpoint="http://api.test", http=http.transport, on_error=failures.append)
    c.identify("user-1")
    c.flush(5)
    [failure] = failures
    text = str(failure.error)
    assert text == message.replace("test-secret", "<redacted>")[:300]
    for size in range(4, len("test-secret") + 1):  # no piece of the secret survives the cut either
        assert "test-secret"[:size] not in text


def test_a_4xx_from_a_write_reaches_on_error_with_its_status():
    def writes(call):
        return Answer(422, {"message": "user_id is required"})

    c, _, failures = client(FakeHttp(writes=writes))
    c.identify("user-1")
    c.session("user-1", session_id=SID).score("helpful", value=1)
    c.flush(5)
    assert sorted((failure.endpoint, failure.status, str(failure.error)) for failure in failures) == [
        ("identify", 422, "user_id is required"),
        ("score", 422, "user_id is required"),
    ]


def refused(call):
    # As h11 refuses a header it can't send, quoting it.
    raise httpx.LocalProtocolError(f"Illegal header value b'Bearer {KEY}\\n'")


def test_an_error_quoting_the_auth_header_reaches_on_error_and_the_log_without_the_key(caplog):
    c, _, failures = client(FakeHttp(refused, writes=refused))
    session = c.session("user-1", session_id=SID)
    session.context()
    session.handle_tool_call({"action": "load"})
    c.identify("user-1")
    c.flush(5)
    texts = [str(failure.error) for failure in failures]
    assert len(texts) == 3 and all("Bearer <redacted>" in text for text in texts)
    assert not any("test-secret" in text for text in texts)
    quiet = init(KEY, endpoint="http://api.test", http=FakeHttp(refused).transport)
    with caplog.at_level(logging.WARNING, logger="appcues_agent"):
        quiet.session("user-1", session_id=SID).context()
    assert "Bearer <redacted>" in caplog.text and "test-secret" not in caplog.text


def test_the_async_client_redacts_the_key_too():
    failures = []
    c = init_async(KEY, endpoint="http://api.test", http=FakeHttp(refused).transport, on_error=failures.append)
    asyncio.run(c.session("user-1", session_id=SID).context())
    assert "test-secret" not in str(failures[0].error)


# --- 2: a streamed turn closed from another task ---


@pytest.fixture
def routed(monkeypatch):
    """A provider of the test's own as the global one, with the client's Appcues processor."""
    provider = TracerProvider()
    everything, kept = InMemorySpanExporter(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(everything))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    c = init_async(KEY, endpoint="http://api.test", http=FakeHttp().transport)
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: kept):
        processor = c.span_processor()
    provider.add_span_processor(processor)

    def finished():
        processor.force_flush()
        return everything.get_finished_spans(), [span.name for span in kept.get_finished_spans()]

    yield c, finished
    provider.shutdown()


def test_a_stream_abandoned_at_a_yield_and_closed_from_another_task_logs_nothing_and_sends_nothing_after(
    routed, caplog
):
    c, finished = routed
    session = c.session("user-1", session_id=SID)

    async def reply():
        async with session.turn(input="hi"):
            for chunk in ["a", "b", "c"]:
                yield chunk

    async def main():
        body = reply()
        assert await body.__anext__() == "a"  # the consumer stops at a yield and lives on
        await asyncio.create_task(body.aclose())  # closed elsewhere, as asyncio's finalizer does
        with trace.get_tracer("app").start_as_current_span("later.work"):
            with trace.get_tracer("app").start_as_current_span("later.query"):
                pass
        # An MCP tool call started in that leftover context isn't part of the ended turn.
        session.start_mcp_tool_call("search").end()

    with caplog.at_level(logging.ERROR):
        asyncio.run(main())
    spans, kept = finished()
    turn = next(span for span in spans if span.name == "invoke_agent")
    assert turn.status.status_code == StatusCode.UNSET
    assert "Failed to detach context" not in caplog.text
    assert kept == ["invoke_agent", "tools/call search"]  # neither later plain span: the default drops them
    assert {"later.work", "later.query"} <= {span.name for span in spans}  # other processors see them


def test_a_stream_garbage_collected_mid_reply_ends_its_turn(routed, caplog):
    c, finished = routed
    session = c.session("user-1", session_id=SID)

    async def reply():
        async with session.turn(input="hi"):
            for chunk in ["a", "b"]:
                yield chunk

    async def main():
        body = reply()
        await body.__anext__()
        del body
        gc.collect()
        await asyncio.sleep(0.05)  # asyncio's finalizer closes it in a task of its own

    with caplog.at_level(logging.ERROR):
        asyncio.run(main())
    turn = next(span for span in finished()[0] if span.name == "invoke_agent")
    assert turn.end_time is not None and turn.status.status_code == StatusCode.UNSET
    assert "Failed to detach context" not in caplog.text


def test_a_tool_call_started_after_its_model_call_ended_is_still_sent(routed):
    c, finished = routed

    async def main():
        async with c.session("user-1", session_id=SID).turn() as turn:
            model = turn.start_model_call(model="m")
            model.end(output="call search")  # the model asks for a tool, then the tool runs
            turn.start_tool_call("search", parent=model).end(result="ok")
            with trace.get_tracer("app").start_as_current_span("tool.http"):
                pass

    asyncio.run(main())
    # The plain HTTP span has no GenAI or identity attribute: the default doesn't send it.
    assert sorted(finished()[1]) == ["chat m", "execute_tool search", "invoke_agent"]


def test_a_turn_still_restores_the_context_in_the_same_task():
    c, _, _ = client()
    before = context.get_current()
    with c.session("user-1", session_id=SID).turn():
        assert context.get_current() is not before
    assert context.get_current() is before


# --- 4: one async HTTP client per event loop ---


def test_two_event_loops_taking_turns_make_one_http_client_each():
    made = []

    class Counted(httpx.AsyncClient):
        def __init__(self, **options):
            made.append(self)
            super().__init__(**options)

    c = init_async(KEY, endpoint="http://api.test", http=FakeHttp().transport)
    loops = [asyncio.new_event_loop(), asyncio.new_event_loop()]
    try:
        with mock.patch.object(_aio.httpx, "AsyncClient", Counted):
            for index in range(20):
                loops[index % 2].run_until_complete(c.session("user-1", session_id=SID).context())
        assert len(made) == 2
    finally:
        for loop in loops:
            loop.run_until_complete(made[loops.index(loop)].aclose())
            loop.close()


def test_asyncio_run_per_job_keeps_no_client_or_socket_of_a_closed_loop():
    import json
    import select
    import warnings

    opened = []

    class KeepAlive(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            opened.append(self.connection)

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            body = json.dumps({"items": [], "state": None}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    def still_held(conn):
        # Readable means the client closed its end (EOF). The server thread may close the socket
        # at any moment, which also means it was let go: a closed fd raises, or reads as -1.
        try:
            return conn.fileno() != -1 and not select.select([conn], [], [], 0)[0]
        except (OSError, ValueError):
            return False

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), KeepAlive)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = init_async(KEY, endpoint=f"http://127.0.0.1:{httpd.server_address[1]}")

        async def job():
            await c.session("user-1", session_id=SID).context()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)  # a dead loop's client can't be closed, only freed
            for _ in range(20):
                asyncio.run(job())
            gc.collect()
        assert (len(opened), len(c._clients)) == (20, 1)
        deadline = time.monotonic() + 2
        while True:  # the client has let go of every connection but the last loop's
            held = [conn for conn in opened if still_held(conn)]
            if len(held) <= 1 or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert len(held) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- 5: a bad metadata or tools is left out, not raised ---


def test_a_bad_metadata_or_tools_is_left_out_reported_each_time_and_never_marks_the_turn_error(spans):
    c, _, failures = client()
    session = c.session("user-1", session_id=SID)
    with session.turn(input="hi", metadata="tier=pro") as turn:
        turn.record(metadata=["a"], tools=5)
        turn.record(tools=[["a"]], output="done")
        turn.start_model_call(model="m", metadata=3).end(metadata="x")
        turn.start_tool_call("lookup", metadata=("a",)).end()
    session.start_mcp_tool_call("search", metadata="x").end()
    root = next(span for span in spans.get_finished_spans() if span.name == "invoke_agent")
    assert root.status.status_code == StatusCode.OK
    assert "done" in root.attributes["gen_ai.output.messages"]
    every = [key for span in spans.get_finished_spans() for key in span.attributes]
    assert not any(key.startswith("metadata.") or key == "toolsUsed" for key in every)
    assert sorted(str(failure.error).split(" ")[0] for failure in failures) == ["metadata"] * 6 + ["tools"] * 2
    assert {failure.endpoint for failure in failures} == {"traces"}


def test_a_tools_list_with_non_string_items_keeps_its_names_and_is_reported_each_time(spans):
    c, _, failures = client()
    with c.session("user-1", session_id=SID).turn() as turn:
        turn.record(tools=["a", 1, "b", None, "a"])
    with c.session("user-1", session_id=SID).turn() as second:
        second.record(tools=("c", 2.5))
    first, last = [span for span in spans.get_finished_spans() if span.name == "invoke_agent"]
    assert list(first.attributes["toolsUsed"]) == ["a", "b"]
    assert list(last.attributes["toolsUsed"]) == ["c"]
    assert [(failure.endpoint, str(failure.error).split(" ")[0]) for failure in failures] == [("traces", "tools")] * 2


def test_good_metadata_and_tools_are_unchanged(spans):
    c, _, failures = client()
    with c.session("user-1", session_id=SID).turn(metadata={"plan": "pro"}) as turn:
        turn.record(tools=["a", "b", "a"])
    root = spans.get_finished_spans()[-1]
    assert (root.attributes["metadata.plan"], list(root.attributes["toolsUsed"])) == ("pro", ["a", "b"])
    assert failures == []


def test_a_metadata_key_with_a_lone_surrogate_is_sanitized_not_raised(spans):
    c, _, failures = client()
    with c.session("user-1", session_id=SID).turn(metadata={"\ud800x": "a", "b": "c"}):
        pass
    root = spans.get_finished_spans()[-1]
    assert (root.attributes["metadata._x"], root.attributes["metadata.b"]) == ("a", "c")
    assert failures == []


# --- nits ---


def test_own_shape_usage_with_a_count_that_isnt_a_whole_number_is_left_out_and_reported(spans):
    c, _, failures = client()
    with c.session("user-1", session_id=SID).turn() as turn:
        turn.record(usage={"input": "12", "output": -5, "reasoning": 2.5})
    assert not any(key.startswith("gen_ai.usage") for key in spans.get_finished_spans()[-1].attributes)
    assert [str(failure.error).split(",")[0] for failure in failures] == ["invalid usage"]


def test_the_processor_and_client_locks_are_fresh_after_a_fork():
    c, _, _ = client()
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: InMemorySpanExporter()):
        processor = c.span_processor()
    client_lock, kept_lock = c._processor_lock, processor._marked_lock
    # Registered with the fork hook, then reset as it resets them. Only these two: running the hook
    # in this process would also reset other tests' writers under their live threads.
    assert c in _sdk._FORK_SAFE and processor in _sdk._FORK_SAFE
    c._after_fork()
    processor._after_fork()
    assert c._processor_lock is not client_lock and processor._marked_lock is not kept_lock
    processor.shutdown()


def test_answers_still_flow_after_the_redaction_change():
    c, http, failures = client(FakeHttp(lambda call: Answer(200, {"items": [], "state": "s1"})))
    assert c.session("user-1", session_id=SID).context().state == "s1"
    assert failures == []


def test_a_new_turn_and_an_mcp_call_after_an_abandoned_stream_are_sent(routed):
    c, finished = routed
    session = c.session("user-1", session_id=SID)

    async def reply():
        async with session.turn(input="hi"):
            yield "a"
            yield "b"

    async def main():
        body = reply()
        await body.__anext__()
        await asyncio.create_task(body.aclose())  # the consumer's context keeps the ended turn
        async with session.turn(input="again") as turn:
            turn.start_model_call(model="m").end()
        session.start_mcp_tool_call("search").end()

    asyncio.run(main())
    assert sorted(finished()[1]) == ["chat m", "invoke_agent", "invoke_agent", "tools/call search"]


def test_values_that_cant_be_sent_are_left_out_and_reported_each_time_never_raised(spans):
    class Unprintable:
        def __repr__(self):
            raise RuntimeError("no repr")

        __str__ = __repr__

    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    c, _, failures = client()
    with c.session("user-1", session_id=SID).turn() as turn:
        turn.record(input=Unprintable(), output=deep, metadata={"n": 10**400, "kept": 1}, usage={"input": 10**400})
        model = turn.start_model_call(model="m", input=Unprintable(), metadata={"n": -(10**400)})
        model.end(output=deep)
        tool_call = turn.start_tool_call("lookup", arguments=Unprintable())
        tool_call.end(result=Unprintable())
    tool_span, model_span, turn_span = spans.get_finished_spans()
    assert turn_span.attributes["metadata.kept"] == 1
    for span in (tool_span, model_span, turn_span):
        assert not {"metadata.n", "gen_ai.input.messages", "gen_ai.output.messages"} & set(span.attributes)
        assert not any(key.startswith(("gen_ai.tool.call.", "gen_ai.usage.")) for key in span.attributes)
        assert span.status.status_code == StatusCode.OK
    # One report for each value left out, where it happened: no dedup.
    assert [str(failure.error).split(" left out")[0] for failure in failures] == [
        "user",
        "assistant",
        "invalid usage,",
        "metadata 'n'",
        "gen_ai.input.messages",
        "metadata 'n'",
        "gen_ai.output.messages",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
    ]


@pytest.mark.parametrize("name", [None, "", 7])
def test_a_tool_call_with_a_bad_name_is_reported_each_time_and_named_execute_tool(name):
    provider = TracerProvider()
    spans = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    errors = []
    client = init(KEY, endpoint="http://api.test", http=FakeHttp().transport, on_error=errors.append)
    with mock.patch.object(trace, "get_tracer", provider.get_tracer):
        with client.session("user-1", session_id=SID).turn() as turn:
            turn.start_tool_call(name).end(result="ok")
            turn.start_tool_call(name).end(result="ok")
            turn.start_tool_call("lookup").end(result="ok")
    tools = [span for span in spans.get_finished_spans() if span.name.startswith("execute_tool")]
    assert [span.name for span in tools] == ["execute_tool", "execute_tool", "execute_tool lookup"]
    assert "gen_ai.tool.name" not in tools[0].attributes
    assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
    assert len(errors) == 2  # each bad call: no dedup
    assert all(error.endpoint == "traces" and "execute_tool" in str(error.error) for error in errors)
    client.shutdown(1)


def test_shutdown_reports_the_spans_its_time_ran_out_on():
    release = threading.Event()

    class Stuck(InMemorySpanExporter):
        def export(self, spans):
            release.wait(5)
            return super().export(spans)

    errors = []
    client = init(KEY, endpoint="http://api.test", http=FakeHttp().transport, on_error=errors.append)
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: Stuck()):
        processor = client.span_processor(should_export_span=lambda span: True)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    for index in range(3):
        provider.get_tracer("app").start_span(f"work {index}").end()
    try:
        started = time.monotonic()
        client.shutdown(0.3)
        assert time.monotonic() - started < 1
        [error] = errors
        assert error.endpoint == "traces" and "3 span(s) not sent" in str(error.error)
    finally:
        release.set()


def test_shutdown_in_time_reports_no_spans():
    errors = []
    client = init(KEY, endpoint="http://api.test", http=FakeHttp().transport, on_error=errors.append)
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: InMemorySpanExporter()):
        processor = client.span_processor(should_export_span=lambda span: True)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    provider.get_tracer("app").start_span("work").end()
    client.shutdown(5)
    assert errors == []
    assert processor.unsent() == 0
