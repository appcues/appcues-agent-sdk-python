"""Unit tests. The conformance cases cover the request and span shapes; these cover the rest."""

import asyncio
import collections
import contextvars
import gzip
import json
import logging
import os
import pathlib
import re
import signal
import threading
import time
import tomllib
import types
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import httpx
import pytest
from conftest import Answer, FakeHttp, ok
from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode

import appcues_agent
from appcues_agent import ConditionalItem, Context, ImmediateItem, ToolCallResult, _turn, init, init_async, tool
from appcues_agent import _sdk as sdk

ROOT = pathlib.Path(__file__).parent.parent
KEY = "agent-app-1:test-secret"
SID = "3f2a6c1e-5b7d-4e8f-9a0b-1c2d3e4f5a6b"
UNAVAILABLE = ToolCallResult("Appcues context is unavailable right now. Continue without it.", True)
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
CASES = [json.loads(path.read_text()) for path in sorted((ROOT / "conformance" / "cases").glob("*.json"))]


def fixture(name):
    return json.loads((ROOT / "tests" / "fixtures" / name).read_text())


def client(**options):
    http = options.pop("http", None) or FakeHttp()
    c = init(KEY, endpoint="http://api.test", http=http.transport, **options)
    http.client = c
    return http, c


def session_of(c, user_id="user-1", **options):
    return c.session(user_id, session_id=options.pop("session_id", SID), **options)


def raises(error):
    def handler(call):
        raise error

    return handler


# --- A: configuration ---


def test_init_takes_the_key_and_nothing_else_positionally():
    with pytest.raises(TypeError):
        init(KEY, "us")
    for removed in ["account_id", "signer"]:
        with pytest.raises(TypeError):
            init(KEY, **{removed: "x"})
        with pytest.raises(TypeError):
            init_async(KEY, **{removed: "x"})
    assert init("app-1:se:cret", endpoint="http://api.test").app_id == "app-1"


def test_the_package_exports_only_its_api_and_its_modules_are_private():
    assert sorted(appcues_agent.__all__) == sorted(
        [
            "AsyncClient",
            "AsyncSession",
            "Client",
            "ConditionalItem",
            "Context",
            "Endpoint",
            "ImmediateItem",
            "RequestFailure",
            "Session",
            "ShouldExportSpan",
            "Span",
            "ToolCallResult",
            "Turn",
            "TurnScope",
            "Usage",
            "UsageLike",
            "__version__",
            "init",
            "init_async",
            "is_default_export_span",
            "tool",
        ]
    )
    assert appcues_agent.__version__ == VERSION
    assert not hasattr(appcues_agent, "UNSET")
    modules = {path.stem for path in (ROOT / "src" / "appcues_agent").glob("*.py")}
    assert modules == {"__init__", "_aio", "_http", "_sdk", "_tool", "_tracing", "_turn", "_version"}


def test_the_tool_result_is_a_frozen_dataclass():
    result = ToolCallResult("text", False)
    with pytest.raises(AttributeError):
        result.text = "other"
    with pytest.raises(TypeError):
        text, is_error = result


@pytest.mark.real_host_config  # the default host itself, over a mock transport
def test_the_us_host_by_default_and_endpoint_overrides_it():
    hosts = [
        ({}, "https://otlp.appcues.net"),
        ({"endpoint": "https://otlp.eu.appcues.net"}, "https://otlp.eu.appcues.net"),
    ]
    for options, host in hosts:
        http = FakeHttp(lambda call: ok({"items": []}) if call["url"].endswith("context") else ok({"text": ""}))
        c = init(KEY, http=http.transport, **options)
        c.identify("user-1")
        c.flush(5)
        session = session_of(c)
        session.context()
        session.handle_tool_call({"action": "load"})
        assert [call["url"] for call in http.calls] == [
            f"{host}/v1/agent/identify",
            f"{host}/v1/agent/context",
            f"{host}/v1/agent/tools/appcues_agent_context",
        ]


def test_the_default_http_does_not_follow_redirects():
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(302 if self.path == "/v1/agent/context" else 200)
            self.send_header("location", "/elsewhere")
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        errors = []
        c = init(KEY, endpoint=f"http://127.0.0.1:{server.server_address[1]}", on_error=errors.append)
        c.identify("user-1")
        c.flush(5)
        assert session_of(c).context().text == ""
        c.shutdown(5)
    finally:
        server.shutdown()
        server.server_close()
    assert hits == ["/v1/agent/identify", "/v1/agent/context"]
    assert [(e.endpoint, e.status) for e in errors] == [("context", 302)]


def test_the_timeout_given_is_honoured_and_the_writes_keep_15():
    for timeout, expected in [(None, 3.0), (1, 1.0), (0.25, 0.25), (5, 5.0)]:
        http, c = client(**({} if timeout is None else {"timeout": timeout}))
        c.identify("user-1")
        session = session_of(c)
        session.context()
        session.handle_tool_call({})
        assert http.of("context")[0]["timeout"] == expected
        assert http.of("tool")[0]["timeout"] == expected
        assert http.of("identify")[0]["timeout"] == 15.0


def test_every_call_carries_the_app_key_and_json_headers():
    http, c = client()
    c.identify("user-1")
    c.group("user-1", "acme")
    session = session_of(c)
    session.track("Viewed")
    session.score("helpful", value=True)
    session.context()
    session.handle_tool_call({})
    c.flush(5)
    assert len(http.calls) == 6
    for call in http.calls:
        assert call["headers"]["authorization"] == f"Bearer {KEY}"
        assert call["headers"]["content-type"] == "application/json"


def test_on_error_hears_each_endpoints_failure_once_and_a_raising_on_error_breaks_nothing():
    def handler(call):
        if call["url"].endswith("/context"):
            return Answer(503, {})
        raise httpx.ConnectError("socket hang up")

    failures = []
    http, c = client(http=FakeHttp(handler, lambda call: Answer(500, {})), on_error=failures.append)
    c.identify("user-1")
    c.flush(5)
    session = session_of(c)
    session.context()
    session.handle_tool_call({})
    assert [(f.endpoint, f.status, str(f.error) if f.error else None) for f in failures] == [
        ("identify", 500, None),
        ("context", 503, None),
        ("tool", None, "socket hang up"),
    ]

    def hook(failure):
        raise RuntimeError("hook failed")

    _, throwing = client(http=FakeHttp(handler), on_error=hook)
    other = session_of(throwing)
    assert other.context().text == ""
    assert other.handle_tool_call({}) == UNAVAILABLE


def test_with_no_on_error_each_failure_is_one_warning_on_the_appcues_agent_logger(caplog):
    _, c = client(http=FakeHttp(raises(httpx.ConnectError("refused")), lambda call: Answer(500, {})))
    with caplog.at_level(logging.WARNING, logger="appcues_agent"):
        session = session_of(c)
        session.context()
        session.track("Viewed")
        c.flush(5)
    records = [(r.name, r.levelno, r.getMessage()) for r in caplog.records]
    assert records == [
        ("appcues_agent", logging.WARNING, "Appcues context request failed: ConnectError: refused"),
        ("appcues_agent", logging.WARNING, "Appcues track request failed: status 500"),
    ]
    assert "test-secret" not in caplog.text


def test_every_request_carries_the_user_agent():
    http, c = client()
    c.identify("user-1")
    session = session_of(c)
    session.track("Viewed")
    session.context()
    session.handle_tool_call({})
    c.flush(5)
    assert len(http.calls) == 4
    for call in http.calls:
        assert call["headers"]["user-agent"] == f"appcues-agent-python/{VERSION}"


def test_the_key_goes_only_in_the_authorization_header_never_in_a_body_or_a_span():
    keyed = [case for case in CASES if "app_key" in case["client"]]
    assert keyed
    for case in keyed:
        secret = case["client"]["app_key"].split(":")[1]
        for request in case["expected"]["requests"]:
            assert secret not in json.dumps(request["body"]), case["name"]
        assert secret not in json.dumps(case["expected"]["spans"]), case["name"]


def test_a_failed_calls_on_error_holds_no_key():
    failures = []
    _, c = client(http=FakeHttp(raises(httpx.ConnectError("refused"))), on_error=failures.append)
    session = session_of(c)
    session.context()
    session.handle_tool_call({})
    assert len(failures) == 2
    for failure in failures:
        assert "test-secret" not in f"{failure!r} {failure.error!r}"
        assert failure.error.__cause__ is None and failure.error.__context__ is None
        with pytest.raises(RuntimeError):
            failure.error.request  # httpx's own error holds the request, key included


# --- identity and the writes ---


def test_session_sends_nothing_and_needs_a_session_id_argument():
    http, c = client()
    session = c.session("user-1", session_id=SID, group_id="acme")
    assert (session.user_id, session.session_id, session.group_id) == ("user-1", SID, "acme")
    assert c.session("user-1", session_id=SID).group_id is None
    c.flush(5)
    assert http.calls == []
    with pytest.raises(TypeError):
        c.session("user-1")
    assert not hasattr(session, "group") and not hasattr(session, "update_profile")


def test_identify_sends_the_user_and_only_the_callers_properties_and_returns_nothing():
    http, c = client()
    assert c.identify("user-1", {"plan": "pro", 5: "five"}) is None
    c.identify("user-1")
    # Writes go on several threads, so match them by payload, not by arrival.
    first, second = sorted(http.of("identify"), key=lambda call: not call["body"]["properties"])
    assert first["url"] == "http://api.test/v1/agent/identify"
    assert first["body"] == {"user_id": "user-1", "properties": {"plan": "pro", "5": "five"}}
    assert second["body"] == {"user_id": "user-1", "properties": {}}


def test_group_sends_the_user_the_group_and_its_properties():
    http, c = client()
    assert c.group("user-1", "acme", {"tier": "gold"}) is None
    c.group("user-1", "acme")
    first, second = sorted(http.of("group"), key=lambda call: not call["body"]["properties"])
    assert first["url"] == "http://api.test/v1/agent/group"
    assert first["body"] == {"user_id": "user-1", "group_id": "acme", "properties": {"tier": "gold"}}
    assert second["body"] == {"user_id": "user-1", "group_id": "acme", "properties": {}}
    with pytest.raises(TypeError):
        c.group("user-1", "acme", "not a dict")  # fixed in code: still raises


def test_track_sends_the_session_its_group_the_attributes_and_a_millisecond_timestamp():
    before = int(time.time() * 1000)
    http, c = client()
    session_of(c, group_id="acme").track("Viewed", {"page": "home", 1: "one"})
    session_of(c).track("Opened")
    after = int(time.time() * 1000)
    first, second = sorted(http.of("track"), key=lambda call: call["body"]["name"] != "Viewed")
    assert first["url"] == "http://api.test/v1/agent/track"
    stamp = first["body"].pop("timestamp")
    assert type(stamp) is int and before <= stamp <= after
    assert first["body"] == {
        "user_id": "user-1",
        "name": "Viewed",
        "session_id": SID,
        "group_id": "acme",
        "attributes": {"page": "home", "1": "one"},
    }
    assert set(second["body"]) == {"user_id", "name", "session_id", "attributes", "timestamp"}
    assert second["body"]["attributes"] == {}


def test_no_write_carries_what_appcues_now_stamps_itself():
    http, c = client()
    c.identify("user-1", {"plan": "pro"})
    c.group("user-1", "acme", {"tier": "gold"})
    session = session_of(c, group_id="acme")
    session.track("Viewed", {"page": "home"})
    session.score("helpful", value=1)
    stamped = ["_appId", "_sdkName", "_sdkVersion", "_lastSeenAt", "_updatedAt", "_identity", "sessionId", "context"]
    calls = http.of("writes")
    assert len(calls) == 4
    for call in calls:
        text = json.dumps(call["body"])
        for key in stamped:
            assert f'"{key}"' not in text, (call["url"], key)
        assert not {"request_id", "events", "profile_update", "group_update"} & set(call["body"])


def test_identify_and_track_catch_bad_arguments():
    _, c = client()
    with pytest.raises(TypeError):
        c.identify("user-1", "not a dict")
    with pytest.raises(ValueError):
        session_of(c).track("")
    with pytest.raises(TypeError):
        session_of(c).track("Viewed", ["not", "a", "dict"])


def test_track_inside_this_sessions_turn_carries_the_turns_trace_id_and_outside_it_none():
    http, c = client()
    session = session_of(c)
    other = session_of(c, session_id="another-session")
    session.track("Before")
    with session.turn() as turn:
        session.track("During")
        other.track("Other session")
        session_of(c, "user-2").track("Other user")
    session.track("After")
    sent = {call["body"]["name"]: call["body"].get("trace_id") for call in http.of("track")}
    assert re.fullmatch(r"[0-9a-f]{32}", turn.trace_id)
    assert sent == {"Before": None, "During": turn.trace_id, "Other session": None, "Other user": None, "After": None}


def test_track_in_a_turn_with_tracing_off_sends_no_trace_id():
    http, c = client()
    session = session_of(c)
    with mock.patch.object(trace, "get_tracer", lambda *args, **kwargs: trace.NoOpTracer()):
        with session.turn() as turn:
            session.track("During")
    assert turn.trace_id is None
    [call] = http.of("track")
    assert "trace_id" not in call["body"]


def test_track_inside_an_async_turn_carries_its_trace_id():
    http = FakeHttp()
    c = init_async(KEY, endpoint="http://api.test", http=http.transport)
    session = c.session("user-1", session_id=SID)

    async def run():
        async with session.turn() as turn:
            session.track("During")
        await c.flush(5)
        return turn.trace_id

    trace_id = asyncio.run(run())
    [call] = [call for call in http.calls if call["url"].endswith("/v1/agent/track")]
    assert call["body"]["trace_id"] == trace_id


# --- the background writer ---


def test_writes_are_fire_and_forget_on_a_fixed_pool_and_flush_waits_for_them():
    release = threading.Event()
    threads = set()

    def writes(call):
        release.wait(5)
        threads.add((threading.current_thread().name, threading.current_thread().ident))
        return ok({"ok": True})

    http, c = client(http=FakeHttp(writes=writes))
    http.client = None
    for i in range(20):
        c.identify(f"user-{i}")
    assert len(http.calls) <= sdk._WORKERS  # those may be in the transport, waiting
    release.set()
    c.flush(5)
    assert sorted(call["body"]["user_id"] for call in http.calls) == sorted(f"user-{i}" for i in range(20))
    assert {name for name, _ in threads} == {"appcues-agent-writer"}
    assert 1 <= len(threads) <= sdk._WORKERS
    c.shutdown(5)


def test_more_writes_never_start_more_threads_than_the_pool():
    release = threading.Event()
    threads = set()
    blocked = threading.Condition()

    def writes(call):
        with blocked:
            threads.add(threading.current_thread().ident)
            blocked.notify_all()
        release.wait(5)
        return ok({"ok": True})

    http, c = client(http=FakeHttp(writes=writes))
    http.client = None
    started = []
    with mock.patch.object(sdk.threading, "Thread", wraps=threading.Thread) as thread:
        for i in range(200):
            c.identify(f"user-{i}")
        started = [call for call in thread.call_args_list if call.kwargs.get("name") == "appcues-agent-writer"]
    with blocked:  # every worker holds a write before any is let go, so none drains the rest alone
        assert blocked.wait_for(lambda: len(threads) == sdk._WORKERS, timeout=5)
    release.set()
    c.flush(5)
    assert len(started) == sdk._WORKERS
    assert len(threads) == sdk._WORKERS
    assert len(http.calls) == 200
    c.shutdown(5)


def test_a_writer_thread_that_cannot_start_loses_no_accounting():
    errors = []
    http, c = client(on_error=errors.append)
    http.client = None
    with mock.patch.object(sdk.threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
        c.identify("user-0")
    c.flush(1)  # returns: the refused write isn't waiting
    assert [(e.endpoint, type(e.error)) for e in errors] == [("identify", RuntimeError)]
    c.identify("user-1")
    c.flush(5)
    assert [call["body"]["user_id"] for call in http.calls] == ["user-1"]
    c.shutdown(5)


def test_some_writer_threads_starting_is_enough():
    http, c = client()
    http.client = None
    start, started = threading.Thread.start, []

    def second_fails(thread):
        if len(started) == 1:
            raise RuntimeError("can't start new thread")
        started.append(thread)
        start(thread)

    with mock.patch.object(sdk.threading.Thread, "start", second_fails):
        for i in range(10):
            c.identify(f"user-{i}")
    c.flush(5)
    assert len(http.calls) == 10
    c.shutdown(5)


def test_concurrent_first_calls_get_the_same_span_processor():
    _, c = client()
    barrier, got = threading.Barrier(8), []

    def first():
        barrier.wait(5)
        got.append(c.span_processor())

    threads = [threading.Thread(target=first) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert len(got) == 8 and all(processor is c.span_processor() for processor in got)
    c.shutdown(5)


def test_flush_and_shutdown_wait_at_most_15_seconds_unless_told():
    import inspect

    from appcues_agent import AsyncClient, Client

    for cls in (Client, AsyncClient):
        for name in ("flush", "shutdown"):
            assert inspect.signature(getattr(cls, name)).parameters["timeout"].default == 15.0


def test_the_client_has_no_account_id_only_its_app_id():
    _, c = client()
    assert not hasattr(c, "account_id")
    assert not hasattr(init_async(KEY, endpoint="http://api.test", http=FakeHttp().transport), "account_id")
    assert c.app_id == "agent-app-1"
    c.shutdown(5)


def test_a_full_queue_drops_the_write_and_reports_it():
    release = threading.Event()
    errors = []
    http, c = client(http=FakeHttp(writes=lambda call: (release.wait(5), ok({"ok": True}))[1]), on_error=errors.append)
    http.client = None
    for i in range(sdk._WORKERS):
        c.identify(f"user-{i}")
    deadline = time.monotonic() + 5
    while len(http.calls) < sdk._WORKERS and time.monotonic() < deadline:  # each worker takes one
        time.sleep(0.01)
    with mock.patch.object(sdk, "_QUEUE_SIZE", 3):
        for i in range(sdk._WORKERS, sdk._WORKERS + 5):
            c.identify(f"user-{i}")
    release.set()
    c.flush(5)
    sent = sorted(call["body"]["user_id"] for call in http.calls)
    assert sent == sorted(f"user-{i}" for i in range(sdk._WORKERS + 3))
    assert [(e.endpoint, e.status, type(e.error)) for e in errors] == [("identify", None, RuntimeError)] * 2
    assert "dropped" in str(errors[0].error)
    c.shutdown(5)


def test_flush_waits_at_most_its_timeout_in_all():
    release = threading.Event()
    http, c = client(http=FakeHttp(writes=lambda call: (release.wait(5), ok({"ok": True}))[1]))
    hung = threading.Event()
    with mock.patch.object(c.span_processor(), "force_flush", lambda *args: hung.wait(5)):
        c.identify("user-1")
        started = time.monotonic()
        c.flush(0.2)
        elapsed = time.monotonic() - started
    release.set()
    hung.set()
    assert elapsed < 0.6, elapsed
    c.shutdown(5)


def test_repeated_flushes_past_their_timeout_run_one_export_at_a_time():
    _, c = client()
    hung, calls = threading.Event(), []
    with mock.patch.object(c.span_processor(), "force_flush", lambda *args: (calls.append(1), hung.wait(5))):
        for _ in range(5):
            c.flush(0.05)
        flushing = [thread for thread in threading.enumerate() if thread.name == "appcues-agent-flush"]
        assert (len(calls), len(flushing)) == (1, 1)
        hung.set()
        flushing[0].join(5)
        c.flush(1)  # the earlier one is done, so this one exports again
    assert len(calls) == 2
    c.shutdown(5)


def test_shutdown_then_write_starts_the_thread_again():
    http, c = client()
    c.identify("user-1")
    c.shutdown(5)
    c.identify("user-2")
    assert len(http.of("identify")) == 2
    assert not hasattr(c, "close")


def test_a_write_still_running_after_a_timed_out_shutdown_is_still_flushed():
    started, release = threading.Event(), threading.Event()
    finished = []

    def writes(call):
        slow = call["body"]["properties"].get("slow", False)
        if slow:
            started.set()
            release.wait(5)
        finished.append(slow)
        return ok({"ok": True})

    http, c = client(http=FakeHttp(writes=writes))
    c.identify("user-1", {"slow": True})
    assert started.wait(5)
    c.shutdown(timeout=0)  # returns with the slow write still running
    c.identify("user-1", {"plan": "pro"})
    flushed = threading.Thread(target=c.flush)
    flushed.start()
    flushed.join(0.2)
    assert flushed.is_alive(), "flush returned before the old write finished"
    release.set()
    flushed.join(5)
    assert sorted(finished) == [False, True]  # writes may finish in any order
    c.shutdown(5)


def test_a_forked_child_writes_on_a_thread_of_its_own_and_its_flush_skips_the_parents_writes():
    release = threading.Event()
    parent = os.getpid()

    def writes(call):
        if os.getpid() == parent:
            release.wait(5)
        return ok({"ok": True})

    http, c = client(http=FakeHttp(writes=writes))
    http.client = None
    for _ in range(3):
        c.identify("user-1")  # the writer busy in the parent while it forks
    read, write = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # forking a process that has threads
        child = os.fork()
    if child == 0:
        # A hang here is killed by the alarm and fails the test, instead of hanging it.
        signal.alarm(5)
        c.flush()
        c.identify("user-2")
        c.flush()
        sent = [call["body"]["user_id"] for call in http.calls]
        os.write(write, json.dumps(sent).encode())
        os._exit(0)
    os.close(write)
    _, status = os.waitpid(child, 0)
    sent = os.read(read, 1000)
    os.close(read)
    release.set()
    c.shutdown(5)
    assert os.waitstatus_to_exitcode(status) == 0
    assert json.loads(sent)[-1] == "user-2"


def test_a_fork_while_another_thread_holds_the_writer_lock_leaves_the_child_working():
    http, c = client()
    c.identify("user-1")
    c.flush(5)
    http.client = None
    held, release = threading.Event(), threading.Event()

    def hold():
        with c._config.writer._lock:  # as a submit or the writer thread would, mid-fork
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    read, write = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # forking a process that has threads
        child = os.fork()
    if child == 0:
        signal.alarm(5)  # a hang is killed and fails the test, instead of hanging it
        c.identify("user-2")
        c.flush()
        os.write(write, http.calls[-1]["body"]["user_id"].encode())
        os._exit(0)
    os.close(write)
    _, status = os.waitpid(child, 0)
    sent = os.read(read, 100).decode()
    os.close(read)
    release.set()
    holder.join(5)
    c.shutdown(5)
    assert os.waitstatus_to_exitcode(status) == 0
    assert sent == "user-2"


def test_the_fork_hook_is_registered_once_for_the_process_not_per_client():
    with mock.patch.object(os, "register_at_fork") as register:
        for _ in range(3):
            init(KEY, endpoint="http://api.test")
    register.assert_not_called()


def test_a_write_that_cant_be_queued_fails_open():
    errors = []
    _, c = client(on_error=errors.append)
    shutdown = RuntimeError("can't create new thread at interpreter shutdown")
    with mock.patch.object(threading.Thread, "start", side_effect=shutdown):
        c.identify("user-1")
    assert [(e.endpoint, e.error) for e in errors] == [("identify", shutdown)]


def test_a_slow_write_never_holds_up_the_caller_or_the_event_loop():
    sending, release = threading.Event(), threading.Event()
    expired = []

    def writes(call):
        sending.set()
        if not release.wait(5):  # an inline write would block the loop until this ran out
            expired.append(call)
        return ok({"ok": True})

    async def main():
        http = FakeHttp(writes=writes)
        c = init_async(KEY, endpoint="http://api.test", http=http.transport)
        c.identify("user-1")  # returns while the write is still waiting
        c.session("user-1", session_id=SID).track("Viewed")
        assert await asyncio.to_thread(sending.wait, 5)
        await asyncio.sleep(0)  # the loop still runs
        release.set()
        await c.flush()
        await c.shutdown()
        return http

    http = asyncio.run(main())
    assert expired == []  # the caller released the write: it never ran on the loop
    assert [call["url"].rsplit("/", 1)[-1] for call in http.calls] in (["identify", "track"], ["track", "identify"])


def test_a_write_carries_the_callers_values_as_they_were_at_the_call():
    started, release = threading.Event(), threading.Event()

    def writes(call):  # every write waits until the caller has changed its values
        started.set()
        release.wait(5)
        return ok({"ok": True})

    http, c = client(http=FakeHttp(writes=writes))
    c.identify("user-1")
    assert started.wait(5)
    labels, profile = ["a"], {"tags": ["x"]}
    session_of(c).track("Viewed", {"labels": labels})
    c.identify("user-1", profile)
    labels.append("b")
    profile["tags"].append("y")
    release.set()
    [tracked] = http.of("track")
    profiled = [call["body"] for call in http.of("identify") if call["body"]["properties"]]
    assert tracked["body"]["attributes"]["labels"] == ["a"]
    assert [body["properties"]["tags"] for body in profiled] == [["x"]]
    c.shutdown(5)


def test_a_value_that_cant_be_copied_drops_the_write_and_reports_it():
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise TypeError("no copies")

    errors = []
    http, c = client(on_error=errors.append)
    session_of(c).track("Viewed", {"x": Uncopyable()})
    assert http.of("track") == []
    assert [(e.endpoint, type(e.error)) for e in errors] == [("track", TypeError)]


# --- C: context ---


def test_context_posts_the_session_with_the_key_and_json_headers_and_no_message_field():
    http, c = client()
    session = session_of(c, group_id="acme")
    session.context(url="https://app.example.com", properties={"plan": "pro"})
    [call] = http.of("context")
    request_id = call["body"]["request_id"]
    assert str(uuid.UUID(request_id, version=4)) == request_id
    assert call["body"] == {
        "user_id": "user-1",
        "session_id": SID,
        "request_id": request_id,
        "url": "https://app.example.com",
        "group_id": "acme",
        "properties": {"plan": "pro"},
    }
    assert call["headers"]["authorization"] == f"Bearer {KEY}"
    assert call["headers"]["content-type"] == "application/json"


def test_traceparent_is_the_one_given_else_the_active_spans_else_left_out(spans):
    http, c = client()
    session = session_of(c)
    session.context()
    session.context(traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
    with session.turn() as turn:
        session.context()
        session.handle_tool_call({})
    flags = trace.get_tracer("t").start_span("s").get_span_context().trace_flags
    expected = f"00-{turn.trace_id}-{turn.span_id}-{flags:02x}"
    none, given, in_turn = [call["body"].get("traceparent") for call in http.of("context")]
    assert none is None
    assert given == "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    assert in_turn == expected
    assert http.of("tool")[0]["body"]["traceparent"] == expected


def test_each_context_call_returns_the_items_text_and_trace_id_of_its_own_answer():
    answers = [
        ok(
            {
                "items": [
                    {"id": "A", "type": "immediate", "body": "Body A"},
                    {"id": "L", "type": "conditional", "condition": "asks"},
                ],
                "trace_id": "0af7651916cd43dd8448eb211c80319c",
            }
        ),
        ok({"items": [{"id": "B", "type": "immediate", "body": "Body B"}]}),
    ]
    _, c = client(http=FakeHttp(lambda call: answers.pop(0)))
    session = session_of(c)
    first = session.context()
    assert (first.immediate, first.conditional) == ([ImmediateItem("A", "Body A")], [ConditionalItem("L", "asks")])
    assert first.trace_id == "0af7651916cd43dd8448eb211c80319c"
    second = session.context()
    assert second == Context([ImmediateItem("B", "Body B")], [], "<instruction>\nBody B\n</instruction>", None)


def test_trace_id_falls_back_to_the_active_span():
    _, c = client()
    session = session_of(c)
    with session.turn() as turn:
        assert session.context().trace_id == turn.trace_id


def test_trace_id_falls_back_to_the_traceparent_passed_before_the_active_span():
    other = "0af7651916cd43dd8448eb211c80319c"
    passed = f"00-{other}-b7ad6b7169203331-01"
    _, c = client()
    session = session_of(c)
    with session.turn() as turn:  # an unrelated active span
        assert session.context(traceparent=passed).trace_id == other
        assert session.context(traceparent="not-a-traceparent").trace_id is None  # malformed: none
        assert session.context(traceparent=f"00-{'0' * 32}-b7ad6b7169203331-01").trace_id is None
        assert session.context().trace_id == turn.trace_id  # none passed: the active span's
    failing, c = client(http=FakeHttp(lambda call: Answer(500, {})))
    assert session_of(c).context(traceparent=passed).trace_id == other  # a failure names it too
    given = "4bf92f3577b34da6a3ce929d0e0e4736"
    _, c = client(http=FakeHttp(lambda call: ok({"items": [], "trace_id": given})))
    assert session_of(c).context(traceparent=passed).trace_id == given  # Appcues' answer wins


@pytest.mark.parametrize("case", fixture("context-text.json")["cases"], ids=lambda case: case["name"])
def test_text_matches_the_shared_fixture_byte_for_byte(case):
    items = [{"type": "immediate", **item} for item in case["immediate"]]
    items += [{"type": "conditional", **item} for item in case["conditional"]]
    _, c = client(http=FakeHttp(lambda call: ok({"items": items})))
    assert session_of(c).context().text == case["text"]


def test_act_with_nothing_published_changes_nothing():
    """Nothing qualifies: no items, empty text; the tool passes Appcues' answer on."""

    def answer(call):
        if call["url"].endswith("/agent/context"):
            return ok({"items": []})
        return ok({"text": "No context with that id.", "is_error": True})

    http, c = client(http=FakeHttp(answer))
    session = session_of(c)
    context = session.context()
    assert (context.immediate, context.conditional, context.text) == ([], [], "")
    result = session.handle_tool_call({"action": "load", "experience_id": "x"})
    assert result == ToolCallResult("No context with that id.", True)
    c.flush()
    assert (len(http.of("context")), len(http.of("tool")), len(http.calls)) == (1, 1, 2)


def test_items_of_an_unknown_type_and_unknown_fields_are_skipped():
    body = {
        "items": [
            {"id": "X", "type": "carousel", "slides": []},
            {"id": "A", "type": "immediate", "body": "Hi", "extra": 1},
        ],
        "future": True,
    }
    _, c = client(http=FakeHttp(lambda call: ok(body)))
    context = session_of(c).context()
    assert context.immediate == [ImmediateItem("A", "Hi")]
    assert context.conditional == []


@pytest.mark.parametrize(
    "fail",
    [
        lambda call: Answer(500, {"message": "boom"}),
        lambda call: Answer(429, {}),
        raises(httpx.ConnectError("refused")),
        raises(httpx.ReadTimeout("timed out")),
        lambda call: ok("<html>"),
        lambda call: ok({}),
    ],
    ids=["500", "429", "connection", "timeout", "unreadable", "no items"],
)
def test_every_failure_returns_no_items_and_is_told_once_and_never_raises(fail):
    errors = []
    _, c = client(http=FakeHttp(fail), on_error=errors.append)
    after = session_of(c).context()
    assert (after.immediate, after.conditional, after.text) == ([], [], "")
    assert [error.endpoint for error in errors] == ["context"]


def test_properties_that_arent_json_fail_open():
    errors = []
    http, c = client(on_error=errors.append)
    session = session_of(c)
    assert session.context(properties={"at": object()}).text == ""
    assert http.calls == []
    assert [(e.endpoint, type(e.error)) for e in errors] == [("context", TypeError)]


def contexts(http, use_async, calls=1, **options):
    """What `calls` context calls in a row return, with `init` or `init_async`."""
    if not use_async:
        session = session_of(client(http=http, **options)[1])
        return [session.context(properties={"plan": "pro"}) for _ in range(calls)]

    async def main():
        session = async_client(http, **options).session("user-1", session_id=SID)
        return [await session.context(properties={"plan": "pro"}) for _ in range(calls)]

    return asyncio.run(main())


both = pytest.mark.parametrize("use_async", [False, True], ids=["init", "init_async"])


@both
@pytest.mark.parametrize(
    "fail",
    [
        lambda call: Answer(500, {}),
        lambda call: Answer(503, {}),
        raises(httpx.ConnectError("refused")),
        raises(httpx.RemoteProtocolError("disconnected")),
        raises(ConnectionResetError("reset")),
    ],
    ids=["500", "503", "connection", "disconnect", "reset"],
)
def test_context_retries_once_with_the_same_request_id_after_a_connection_error_or_a_5xx(use_async, fail):
    errors = []
    given = {"items": [{"id": "A", "type": "immediate", "body": "Body A"}]}
    answers = [fail, lambda call: ok(given), lambda call: ok({"items": []})]
    http = FakeHttp(lambda call: answers.pop(0)(call))
    first, _ = contexts(http, use_async, calls=2, on_error=errors.append)
    assert first.immediate == [ImmediateItem("A", "Body A")]
    lost, retry, following = [call["body"] for call in http.calls]
    assert retry == lost
    assert following["request_id"] != lost["request_id"]
    assert errors == []


@both
def test_a_context_retry_that_fails_too_is_told_once_and_the_next_call_has_a_new_request_id(use_async):
    errors = []
    statuses = [500, 401, 502, 503]
    http = FakeHttp(lambda call: Answer(statuses.pop(0), {}))
    assert [context.text for context in contexts(http, use_async, calls=2, on_error=errors.append)] == ["", ""]
    assert [(error.endpoint, error.status) for error in errors] == [("context", 401), ("context", 503)]
    ids = [call["body"]["request_id"] for call in http.calls]
    assert ids == [ids[0], ids[0], ids[2], ids[2]] and ids[0] != ids[2]


@both
@pytest.mark.parametrize(
    "answer",
    [
        raises(httpx.ReadTimeout("t")),
        raises(TimeoutError("t")),
        lambda call: Answer(400, {}),
        lambda call: Answer(401, {}),
        lambda call: Answer(429, {}),
        lambda call: ok("<html>"),
        lambda call: ok({}),
    ],
    ids=["timeout", "builtin timeout", "400", "401", "429", "unreadable", "no items"],
)
def test_context_isnt_retried_after_a_timeout_a_4xx_or_a_200_it_cant_read(use_async, answer):
    http = FakeHttp(answer)
    contexts(http, use_async)
    assert len(http.calls) == 1


@both
def test_a_slow_failure_and_the_retry_after_it_share_the_timeout(use_async):
    # A real socket: a 500 after 0.2 s, then an answer that never comes.
    calls = []

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            calls.append(self.path)
            time.sleep(0.2 if len(calls) == 1 else 2)
            try:
                self.send_error(500)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors = []
    options = {"endpoint": f"http://127.0.0.1:{server.server_address[1]}", "timeout": 0.3, "on_error": errors.append}
    try:
        started = time.monotonic()
        if use_async:
            asyncio.run(init_async(KEY, **options).session("user-1", session_id=SID).context())
        else:
            init(KEY, **options).session("user-1", session_id=SID).context()
        took = time.monotonic() - started
    finally:
        server.shutdown()
        server.server_close()
    assert 0.28 < took < 0.45, took
    assert len(calls) == 2
    assert [(error.endpoint, str(error.error)) for error in errors] == [("context", "no answer in 0.3 s")]


def test_a_context_retry_through_the_apps_own_transport_gets_only_the_time_left():
    def slow(call):
        time.sleep(0.2)
        return Answer(500, {})

    http, c = client(http=FakeHttp(slow), timeout=1.0)
    session_of(c).context()
    first, retry = [call["timeout"] for call in http.calls]
    assert first == 1.0 and 0 < retry <= 0.8


@pytest.mark.parametrize(
    "answer",
    [
        lambda call: Answer(500, {}),
        lambda call: Answer(503, {}),
        lambda call: Answer(429, {}),
        raises(httpx.ConnectError("refused")),
        raises(httpx.ReadTimeout("t")),
    ],
    ids=["500", "503", "429", "connection", "timeout"],
)
def test_a_tool_call_is_never_retried(answer):
    http, c = client(http=FakeHttp(answer))
    assert session_of(c).handle_tool_call({"action": "track"}) == UNAVAILABLE
    assert len(http.calls) == 1


def test_a_sync_call_runs_on_the_callers_thread():
    threads = []

    def handler(call):
        threads.append(threading.current_thread())
        return ok({"items": []})

    _, c = client(http=FakeHttp(handler))
    session = session_of(c)
    session.context()
    session.handle_tool_call({})
    assert threads == [threading.current_thread()] * 2


def test_a_sync_call_gives_each_read_only_the_time_left():
    # A real socket: the answer's headers come after 0.2 s, then its body stalls. A read given the
    # full timeout would wait 0.3 s more; given the time left, about 0.1 s.
    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            time.sleep(0.2)
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", "100")
            self.end_headers()
            self.wfile.flush()
            time.sleep(2)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors = []
    try:
        c = init(KEY, endpoint=f"http://127.0.0.1:{server.server_address[1]}", timeout=0.3, on_error=errors.append)
        started = time.monotonic()
        answer = c.session("user-1", session_id=SID).context()
        took = time.monotonic() - started
    finally:
        server.shutdown()
        server.server_close()
    assert 0.25 < took < 0.45, took
    assert answer.text == ""
    assert [type(error.error).__name__ for error in errors] == ["TimeoutError"]


def gzipped(payload):
    def handle(request):
        body = gzip.compress(json.dumps(payload).encode())
        return httpx.Response(
            200, headers={"content-type": "application/json", "content-encoding": "gzip"}, content=body
        )

    return httpx.MockTransport(handle)


ANSWER = {"items": [{"id": "A", "type": "immediate", "body": "Body A"}]}


def test_a_gzipped_answer_is_read_by_a_sync_call():
    errors = []
    c = init(KEY, endpoint="http://api.test", http=gzipped(ANSWER), on_error=errors.append)
    session = session_of(c)
    answer = session.context()
    assert answer.immediate == [ImmediateItem("A", "Body A")]
    assert errors == []


def test_a_gzipped_answer_is_read_by_an_async_call():
    errors = []

    async def handle(request):
        return gzipped(ANSWER).handle_request(request)

    c = init_async(KEY, endpoint="http://api.test", http=httpx.MockTransport(handle), on_error=errors.append)
    answer = asyncio.run(c.session("user-1", session_id=SID).context())
    assert answer.immediate == [ImmediateItem("A", "Body A")]
    assert errors == []


def test_the_sdks_own_transport_bounds_every_socket_step_by_the_deadline():
    # The S3 bound reaches into httpx/httpcore internals (see `bound_by_deadline`) and falls back
    # quietly if they change. This fails instead, on whichever httpx CI installs.
    from appcues_agent._http import _DeadlineBackend

    c = init(KEY, endpoint="http://127.0.0.1:9")
    http = c._config.http.get()
    pools = [transport._pool for transport in [http._transport, *http._mounts.values()] if transport is not None]
    assert pools and all(isinstance(pool._network_backend, _DeadlineBackend) for pool in pools)
    c.shutdown(1)


def test_a_sync_call_stops_at_the_deadline_when_the_headers_trickle():
    # A real socket: the headers come one line every 0.05 s for 1 s. Each read is quick, so only a
    # bound on the whole header wait stops it near the 0.2 s timeout.
    class Trickle(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                for n in range(20):
                    self.wfile.flush()
                    time.sleep(0.05)
                    self.wfile.write(b"x-slow-%d: 1\r\n" % n)
                self.wfile.write(b"content-type: application/json\r\ncontent-length: 2\r\n\r\n{}")
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors = []
    try:
        c = init(KEY, endpoint=f"http://127.0.0.1:{server.server_address[1]}", timeout=0.2, on_error=errors.append)
        started = time.monotonic()
        answer = c.session("user-1", session_id=SID).context()
        took = time.monotonic() - started
    finally:
        server.shutdown()
        server.server_close()
    assert took < 0.35, took
    assert answer.text == ""
    assert [type(error.error).__name__ for error in errors] == ["TimeoutError"]


def test_a_sync_call_runs_in_the_callers_context():
    seen = []
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker")

    def handler(call):
        seen.append(marker.get(None))
        return ok({"items": []})

    _, c = client(http=FakeHttp(handler))
    session = session_of(c)
    token = marker.set("the caller's")
    try:
        session.context()
        session.handle_tool_call({})
    finally:
        marker.reset(token)
    assert seen == ["the caller's"] * 2


def test_a_sync_call_waits_at_most_its_timeout_in_all_for_a_slowly_trickling_answer():
    class Trickle(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(20):
                time.sleep(0.05)  # each read well inside the timeout, the whole answer not
                yield b" "
            yield b'{"items": []}'

    errors = []
    http = FakeHttp()
    http.transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Trickle()))
    _, c = client(http=http, timeout=0.2, on_error=errors.append)
    started = time.monotonic()
    answer = session_of(c).context()
    assert time.monotonic() - started < 0.45
    assert answer.text == ""
    assert [type(error.error).__name__ for error in errors] == ["TimeoutError"]


# --- the async deadline ---


def async_client(http, **options):
    c = init_async(KEY, endpoint="http://api.test", http=http.transport, **options)
    return c


def test_async_calls_are_native_and_a_hung_host_starts_no_thread_and_fails_open_at_the_timeout():
    async def main():
        hang = asyncio.Event()

        async def handler(request):
            await hang.wait()
            return httpx.Response(200, json={})

        errors = []
        c = init_async(
            KEY,
            endpoint="http://api.test",
            http=httpx.MockTransport(handler),
            timeout=0.05,
            on_error=errors.append,
        )
        sessions = [c.session(f"user-{i}", session_id=SID) for i in range(50)]
        before = threading.active_count()
        calls = [s.context() for s in sessions[:25]] + [s.handle_tool_call({}) for s in sessions[25:]]
        started = time.monotonic()
        results = await asyncio.gather(*calls)
        elapsed = time.monotonic() - started
        assert threading.active_count() == before
        await c.shutdown(1)
        return results, errors, elapsed

    results, errors, elapsed = asyncio.run(main())
    assert elapsed < 1, elapsed
    assert [r.text for r in results[:25]] == [""] * 25
    assert results[25:] == [UNAVAILABLE] * 25
    assert (
        sorted((e.endpoint, type(e.error), str(e.error)) for e in errors)
        == [("context", TimeoutError, "no answer in 0.05 s")] * 25
        + [("tool", TimeoutError, "no answer in 0.05 s")] * 25
    )


def test_the_async_deadline_is_counted_from_the_await():
    async def main():
        c = async_client(FakeHttp())
        return await c.session("user-1", session_id=SID).handle_tool_call({})

    with mock.patch("appcues_agent._aio.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for:
        asyncio.run(main())
    assert wait_for.call_args.args[1] == 3.0


def test_a_cancelled_async_context_raises_cancelled_and_reports_nothing():
    async def main():
        reached = asyncio.Event()

        async def handler(request):
            reached.set()
            await asyncio.sleep(10)
            return httpx.Response(200, json={})

        errors = []
        c = init_async(
            KEY,
            endpoint="http://api.test",
            http=httpx.MockTransport(handler),
            on_error=errors.append,
        )
        task = asyncio.create_task(c.session("user-1", session_id=SID).context())
        try:
            await asyncio.wait_for(reached.wait(), 5)  # bounded: fails instead of hanging
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return errors

    assert asyncio.run(main()) == []


def test_the_async_client_works_on_a_second_event_loop():
    http = FakeHttp()
    c = async_client(http)

    async def call():
        return await c.session("user-1", session_id=SID).context()

    asyncio.run(call())
    asyncio.run(call())
    assert len(http.of("context")) == 2


def test_init_async_takes_named_options_like_init():
    with pytest.raises(TypeError):
        init_async("12345", KEY)
    assert init_async(KEY, endpoint="http://api.test").app_id == "agent-app-1"


# --- T: the tool ---


def test_the_bundled_definition_is_appcues_get_and_takes_no_format():
    api = fixture("tool-definition.json")
    assert tool() == api
    tool()["inputSchema"]["required"].append("mutated")
    assert tool() == api
    with pytest.raises(TypeError):
        tool("openai")


def test_the_arguments_go_as_the_model_gave_them_and_the_result_comes_back():
    http, c = client(http=FakeHttp(lambda call: ok({"text": "Loaded.", "is_error": False, "extra": 1})))
    session = session_of(c)
    text = '{"action":"load","experience_id":"e1"}'
    assert session.handle_tool_call(text, attributes={"assistantSessionId": "as-1"}) == ToolCallResult("Loaded.", False)
    assert http.of("tool")[0]["body"] == {
        "user_id": "user-1",
        "session_id": SID,
        "arguments": text,
        "attributes": {"assistantSessionId": "as-1"},
    }


@pytest.mark.parametrize("is_error", ["yes", 1, "true", None])
def test_is_error_is_true_only_for_the_boolean_true(is_error):
    _, c = client(http=FakeHttp(lambda call: ok({"text": "Loaded.", "is_error": is_error})))
    assert session_of(c).handle_tool_call({}) == ToolCallResult("Loaded.", False)
    _, c = client(http=FakeHttp(lambda call: ok({"text": "No.", "is_error": True})))
    assert session_of(c).handle_tool_call({}) == ToolCallResult("No.", True)


@pytest.mark.parametrize("body", ["<html>", {"is_error": False}, None])
def test_an_unreadable_200_is_the_unavailable_result(body):
    errors = []
    _, c = client(http=FakeHttp(lambda call: ok(body)), on_error=errors.append)
    assert session_of(c).handle_tool_call({}) == UNAVAILABLE
    assert [(e.endpoint, e.status) for e in errors] == [("tool", 200)]


# --- R: turns and spans ---


def test_the_turn_span_is_active_in_the_block_and_a_raise_marks_it_error_and_goes_on(spans):
    _, c = client()
    session = session_of(c)
    with session.turn():
        trace.get_tracer("some-framework").start_span("framework.call").end()
    child, turn = spans.get_finished_spans()
    assert child.parent.span_id == turn.context.span_id
    assert turn.kind == SpanKind.SERVER
    assert turn.status.status_code == StatusCode.OK

    spans.clear()
    boom = ArithmeticError("model failed")
    with pytest.raises(ArithmeticError) as raised:
        with session.turn():
            raise boom
    assert raised.value is boom
    [failed] = spans.get_finished_spans()
    assert (failed.status.status_code, failed.status.description) == (StatusCode.ERROR, "model failed")
    assert failed.attributes["error.type"] == "ArithmeticError"


async def _async_turn():
    http = FakeHttp()
    c = async_client(http)
    session = c.session("user-1", session_id=SID)
    async with session.turn(input="hi") as turn:
        await asyncio.sleep(0)
        await session.context()
        turn.start_tool_call("lookup").end()
    return http, turn


def test_async_with_runs_a_turn_across_awaits(spans):
    http, turn = asyncio.run(_async_turn())
    tool_span, turn_span = spans.get_finished_spans()
    assert tool_span.parent.span_id == turn_span.context.span_id
    assert http.of("context")[0]["body"]["traceparent"].split("-")[1:3] == [turn.trace_id, turn.span_id]


def test_turn_and_span_ids_are_the_exported_ids_and_spans_carry_the_sdks_scope_and_version(spans):
    _, c = client()
    with session_of(c).turn() as turn:
        model = turn.start_model_call(model="m")
        tool_call = turn.start_tool_call("t", parent=model)
        tool_call.end()
        model.end()
    exported = spans.get_finished_spans()
    assert [f"{span.context.span_id:016x}" for span in exported] == [tool_call.span_id, model.span_id, turn.span_id]
    for span in exported:
        assert f"{span.context.trace_id:032x}" == turn.trace_id
        assert (span.instrumentation_scope.name, span.instrumentation_scope.version) == ("appcues-agent", VERSION)


def test_traceparent_is_the_w3c_header_of_the_real_span_and_parent_accepts_the_turn(spans):
    _, c = client()
    with session_of(c).turn() as turn:
        model = turn.start_model_call(model="m")
        tool_call = turn.start_tool_call("t", parent=turn)  # a sibling of the model call
        tool_call.end()
        model.end()
    mcp = session_of(c).start_mcp_tool_call("t")
    mcp.end()
    exported = {span.name: span for span in spans.get_finished_spans()}
    for ours, name in [(turn, "invoke_agent"), (model, "chat m"), (tool_call, "execute_tool t"), (mcp, "tools/call t")]:
        context = exported[name].context
        assert ours.traceparent == f"00-{context.trace_id:032x}-{context.span_id:016x}-{context.trace_flags:02x}"
    assert exported["execute_tool t"].parent.span_id == exported["invoke_agent"].context.span_id


def test_with_no_tracer_provider_the_ids_are_none_and_a_score_with_them_sends_nothing_and_reports(spans):
    errors = []
    http, c = client(on_error=errors.append)
    session = session_of(c)
    with mock.patch.object(trace, "get_tracer", lambda *args, **kwargs: trace.NoOpTracer()):
        with session.turn() as turn:
            span = turn.start_tool_call("t")
            span.end()
        mcp = session_of(c).start_mcp_tool_call("t")
    assert (turn.trace_id, turn.span_id, span.trace_id, span.span_id, mcp.span_id) == (None,) * 5
    assert (turn.traceparent, span.traceparent, mcp.traceparent) == (None,) * 3
    session.score("helpful", trace_id=turn.trace_id, span_id=span.span_id, value=1)
    session.score("helpful", trace_id="0" * 32, span_id="0" * 16, value=1)
    assert http.of("score") == []
    assert [(e.endpoint, e.status, type(e.error)) for e in errors] == [("score", None, ValueError)] * 2


def test_a_turn_whose_setup_raises_still_ends_its_span(spans):
    _, c = client()
    with mock.patch.object(_turn.Turn, "record", side_effect=RuntimeError("setup failed")), pytest.raises(RuntimeError):
        with session_of(c).turn(input="hi"):
            pass
    [span] = spans.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert trace.get_current_span() is trace.INVALID_SPAN


def test_every_metadata_key_is_kept_and_keys_are_sanitized_and_cut_at_64(spans):
    _, c = client()
    with session_of(c).turn(metadata={f"a{i:02d}": i for i in range(30)}) as turn:
        turn.record(metadata={f"b{i:02d}": i for i in range(30)})
        turn.record(metadata={"a00": "again", "with space/é": 1, "k" * 100: "long key"})
        tool_call = turn.start_tool_call("t", metadata={f"c{i:02d}": i for i in range(40)})
        tool_call.end(metadata={f"d{i:02d}": i for i in range(40)})
    tool_span, turn_span = spans.get_finished_spans()
    turn_keys = sorted(key for key in turn_span.attributes if key.startswith("metadata."))
    assert len(turn_keys) == 62
    assert turn_span.attributes["metadata.a00"] == "again"
    assert turn_span.attributes["metadata.with_space__"] == 1
    assert turn_span.attributes["metadata." + "k" * 64] == "long key"
    assert len([key for key in tool_span.attributes if key.startswith("metadata.")]) == 80


def test_metadata_keys_that_clean_to_the_same_keep_the_later_one_in_sorted_order_whatever_the_order_given(spans):
    _, c = client()
    for metadata in [{"a b": "space", "a-b": "dash"}, {"a-b": "dash", "a b": "space"}]:
        with session_of(c).turn(metadata=metadata):
            pass
    first, second = spans.get_finished_spans()
    # "a b" < "a-b" in sorted order, so "a-b" is applied last and wins, as in JS.
    assert first.attributes["metadata.a_b"] == second.attributes["metadata.a_b"] == "dash"


def test_span_text_and_attributes_go_as_given_with_no_cut_and_no_truncated_flag(spans):
    long = "é" * 100_000
    history = [{"role": "user", "content": long}] * 3
    _, c = client()
    with session_of(c).turn(input=long, metadata={"k": long}) as turn:
        turn.record(output=long)
        model = turn.start_model_call(model="m", input=history)
        model.end(output=long)
        tool_call = turn.start_tool_call("t", arguments={"q": long})
        tool_call.end(result=long)
        failed = turn.start_tool_call("f")
        failed.fail(long)
    by_name = {span.name: span for span in spans.get_finished_spans()}
    root = by_name["invoke_agent"]
    assert json.loads(root.attributes["gen_ai.input.messages"])[0]["parts"][0]["content"] == long
    assert json.loads(root.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == long
    assert root.attributes["metadata.k"] == long
    assert json.loads(by_name["chat m"].attributes["gen_ai.input.messages"]) == history
    assert by_name["chat m"].attributes["gen_ai.output.messages"] == long
    assert json.loads(by_name["execute_tool t"].attributes["gen_ai.tool.call.arguments"]) == {"q": long}
    assert by_name["execute_tool t"].attributes["gen_ai.tool.call.result"] == long
    assert by_name["execute_tool f"].status.description == long
    for span in by_name.values():
        assert "truncated" not in span.attributes


def test_a_value_referenced_twice_is_written_twice_and_a_cycle_never_raises(spans):
    address = {"city": "Paris"}
    cycle = {"name": "loop"}
    cycle["self"] = cycle
    _, c = client()
    with session_of(c).turn() as turn:
        turn.start_tool_call("repeat", arguments={"from": address, "to": address}).end()
        turn.start_tool_call("cycle", arguments=cycle).end()
    by_name = {span.name: span for span in spans.get_finished_spans()}
    repeated = json.loads(by_name["execute_tool repeat"].attributes["gen_ai.tool.call.arguments"])
    assert repeated == {"from": {"city": "Paris"}, "to": {"city": "Paris"}}
    assert by_name["execute_tool cycle"].attributes["gen_ai.tool.call.arguments"] == "{'name': 'loop', 'self': {...}}"


def test_an_mcp_tool_call_carries_what_appcues_mcp_pages_read(spans):
    _, c = client()
    session = c.session("user-1", session_id="mcp-1", group_id="acme")
    span = session.start_mcp_tool_call("search", client_name="claude-ai", arguments={"q": "x"}, metadata={"k": 1})
    span.end(result="found")
    [exported] = spans.get_finished_spans()
    assert (exported.name, exported.kind) == ("tools/call search", SpanKind.SERVER)
    assert dict(exported.attributes) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "search",
        "gen_ai.tool.call.arguments": '{"q":"x"}',
        "gen_ai.tool.call.result": "found",
        "user.id": "user-1",
        "session.id": "mcp-1",
        "appcues.group_id": "acme",
        "channel": "mcp",
        "clientName": "claude-ai",
        "metadata.k": 1,
    }
    assert not hasattr(c, "start_mcp_tool_call")


def test_an_mcp_tool_call_is_a_child_of_the_active_span_else_its_own_trace(spans):
    _, c = client()
    session = session_of(c)
    session.start_mcp_tool_call("t").end()
    with session.turn():
        session.start_mcp_tool_call("t").end()
    alone, child, turn = spans.get_finished_spans()
    assert alone.parent is None
    assert child.parent.span_id == turn.context.span_id
    assert child.kind == SpanKind.SERVER


@pytest.mark.parametrize("tool", [None, "", 7])
def test_an_mcp_tool_call_with_a_bad_tool_is_reported_each_time_and_named_tools_call(spans, tool):
    errors = []
    _, c = client(on_error=errors.append)
    session = session_of(c)
    session.start_mcp_tool_call(tool).end(result="ok")
    session.start_mcp_tool_call(tool).end(result="ok")
    session.start_mcp_tool_call("search").end(result="ok")
    named = spans.get_finished_spans()
    assert [span.name for span in named] == ["tools/call", "tools/call", "tools/call search"]
    assert "gen_ai.tool.name" not in named[0].attributes
    assert named[0].attributes["channel"] == "mcp"
    assert len(errors) == 2  # each bad call: no dedup
    assert all(error.endpoint == "traces" and "tools/call" in str(error.error) for error in errors)


def test_a_span_ended_twice_is_ended_once_and_ending_never_raises(spans):
    _, c = client()
    span = session_of(c).start_mcp_tool_call("t")
    span.end(result="first")
    span.fail(RuntimeError("late"))
    span.end(result="second")
    [exported] = spans.get_finished_spans()
    assert exported.attributes["gen_ai.tool.call.result"] == "first"
    assert exported.status.status_code == StatusCode.OK


def test_a_span_whose_attributes_fail_is_still_ended_and_exported(spans):
    _, c = client()
    span = session_of(c).start_mcp_tool_call("t")
    with mock.patch("appcues_agent._turn._put_metadata", side_effect=ValueError("odd value")):
        span.end(result="done")
    assert [exported.name for exported in spans.get_finished_spans()] == ["tools/call t"]


def test_usage_that_is_none_or_not_a_dict_is_left_out(spans):
    _, c = client()
    with session_of(c).turn() as turn:
        turn.record(usage=None)
        turn.record(usage="x", cost=0.5)
        span = turn.start_model_call(model="m")
        span.end(usage="x")
    [model, root] = spans.get_finished_spans()
    assert not any(key.startswith("gen_ai.usage") for key in {**root.attributes, **model.attributes})
    assert root.attributes["appcues.usage.cost_usd"] == 0.5


# --- no all-signal OTLP variables ---


def test_the_sdk_never_reads_or_sets_otel_variables_and_the_readme_names_only_the_trace_ones():
    # Only the batch processor's settings are read (by the SDK, so a bad one can't raise), to keep
    # the host's sizing.
    read = {
        "OTEL_BSP_MAX_QUEUE_SIZE",
        "OTEL_BSP_MAX_EXPORT_BATCH_SIZE",
        "OTEL_BSP_SCHEDULE_DELAY",
        "OTEL_BSP_EXPORT_TIMEOUT",
    }
    for path in (ROOT / "src" / "appcues_agent").glob("*.py"):
        assert set(re.findall(r"OTEL_\w+", path.read_text())) <= read, path
        assert not re.search(r"environ\[[^]]*\]\s*=|environ\.(setdefault|update)|putenv", path.read_text()), path
    readme = (ROOT / "README.md").read_text()
    assert not re.search(r"OTEL_EXPORTER_OTLP_(HEADERS|ENDPOINT|PROTOCOL)\b", readme)


def test_readme_shows_flush_for_serverless_and_that_the_key_is_for_servers_only():
    readme = (ROOT / "README.md").read_text()
    assert "client.flush()" in readme
    assert "server" in readme


# --- scores ---


def test_a_score_value_must_be_finite_and_a_retraction_has_no_value_or_label():
    _, c = client()
    session = session_of(c)
    for value in [float("nan"), float("inf"), float("-inf"), 10**400, -(10**400)]:
        with pytest.raises(ValueError):
            session.score("quality", value=value)
    with pytest.raises(ValueError):
        session.score("quality", value=3, retract=True)
    with pytest.raises(ValueError):
        session.score("quality", label="good", retract=True)
    session.score("quality", retract=True)


def test_score_sends_plain_fields_with_a_millisecond_timestamp():
    before = int(time.time() * 1000)
    http, c = client()
    session = session_of(c, group_id="acme")
    session.score("helpful", trace_id=TRACE, span_id="00f067aa0ba902b7", value=True, source="user", comment="nice")
    session.score("tone", label="formal", scorer="judge-1", source="llm_judge")
    session.score("helpful", source="user", retract=True)
    after = int(time.time() * 1000)
    bodies = [call["body"] for call in http.of("score")]
    assert {call["url"] for call in http.of("score")} == {"http://api.test/v1/agent/score"}
    for body in bodies:
        stamp = body.pop("timestamp")
        assert type(stamp) is int and before <= stamp <= after
    common = {"user_id": "user-1", "session_id": SID, "group_id": "acme"}
    expected = [
        {
            **common,
            "name": "helpful",
            "trace_id": TRACE,
            "span_id": "00f067aa0ba902b7",
            "value": True,
            "data_type": "boolean",
            "source": "user",
            "scorer": "user-1",
            "comment": "nice",
        },
        {
            **common,
            "name": "tone",
            "label": "formal",
            "data_type": "categorical",
            "source": "llm_judge",
            "scorer": "judge-1",
        },
        {
            **common,
            "name": "helpful",
            "data_type": "categorical",
            "source": "user",
            "scorer": "user-1",
            "retract": True,
        },
    ]
    assert sorted(bodies, key=json.dumps) == sorted(expected, key=json.dumps)  # any arrival order


def test_track_with_the_score_events_name_is_still_a_track():
    http, c = client()
    session_of(c).track("appcues:agent_score", {"x": 1})
    [call] = http.of("writes")
    assert call["url"].endswith("/v1/agent/track")
    assert call["body"]["name"] == "appcues:agent_score"


TRACE = "0af7651916cd43dd8448eb211c80319c"


@pytest.mark.parametrize(
    "value, label, data_type",
    [
        (1, None, "boolean"),
        (0.5, None, "boolean"),
        (None, "up", "boolean"),
        (True, None, "numeric"),
        (None, "good", "numeric"),
        (2, "good", "categorical"),
        (False, "good", "categorical"),
    ],
    ids=[
        "boolean-int",
        "boolean-float",
        "boolean-label",
        "numeric-bool",
        "numeric-label",
        "categorical-value",
        "categorical-bool",
    ],
)
def test_an_explicit_data_type_that_doesnt_fit_the_value_raises_and_sends_nothing(value, label, data_type):
    http, c = client()
    with pytest.raises(ValueError, match=f"a {data_type} score needs"):
        session_of(c).score("helpful", value=value, label=label, data_type=data_type)
    ac = async_client(http)
    with pytest.raises(ValueError, match=f"a {data_type} score needs"):
        ac.session("user-1", session_id=SID).score("helpful", value=value, label=label, data_type=data_type)
    assert http.of("score") == []


def test_an_explicit_data_type_that_fits_is_sent_and_a_retraction_takes_any():
    http, c = client()
    session = session_of(c)
    session.score("a", value=False, data_type="boolean")
    session.score("b", value=True, label="up", data_type="boolean")
    session.score("c", value=3, data_type="numeric")
    session.score("d", value=0.5, label="ok", data_type="numeric")
    session.score("e", label="formal", data_type="categorical")
    session.score("f", retract=True, data_type="boolean")
    sent = {call["body"]["name"]: (call["body"].get("value"), call["body"]["data_type"]) for call in http.of("score")}
    assert sent == {
        "a": (False, "boolean"),
        "b": (True, "boolean"),
        "c": (3, "numeric"),
        "d": (0.5, "numeric"),
        "e": (None, "categorical"),
        "f": (None, "boolean"),
    }
    assert type(sent["a"][0]) is bool


def test_a_boolean_value_goes_as_a_json_boolean():
    http, c = client()
    session_of(c).score("helpful", value=True)
    session_of(c).score("helpful", value=False)
    values = [call["body"]["value"] for call in http.of("score")]
    assert sorted(values) == [False, True] and all(type(value) is bool for value in values)
    assert sorted(json.dumps(call["body"]["value"]) for call in http.of("score")) == ["false", "true"]


@pytest.mark.parametrize(
    "ids",
    [
        {"trace_id": None},
        {"trace_id": None, "span_id": "00f067aa0ba902b7"},
        {"trace_id": "0af7651916cd43dd8448eb211c80319"},
        {"trace_id": TRACE.upper()},
        {"trace_id": "0" * 32},
        {"trace_id": 5},
        {"trace_id": TRACE, "span_id": "00f067aa0ba902b"},
        {"trace_id": TRACE, "span_id": "0" * 16},
        {"span_id": "00f067aa0ba902b7"},
        {"trace_id": TRACE, "span_id": None},
        {"span_id": None},
    ],
    ids=[
        "none",
        "none-with-span",
        "short",
        "upper",
        "zeros",
        "not-str",
        "short-span",
        "zero-span",
        "span-alone",
        "span-none",
        "span-none-alone",
    ],
)
def test_a_missing_or_malformed_id_sends_no_score_reports_once_and_never_raises(ids):
    errors = []
    http = FakeHttp()

    async def via_async():
        c = async_client(http, on_error=errors.append)
        c.session("user-1", session_id=SID).score("helpful", value=1, **ids)
        await c.flush(5)

    c = init(KEY, endpoint="http://api.test", http=http.transport, on_error=errors.append)
    c.session("user-1", session_id=SID).score("helpful", value=1, **ids)
    c.flush(5)
    asyncio.run(via_async())
    assert http.calls == []
    assert [(e.endpoint, e.status, type(e.error)) for e in errors] == [("score", None, ValueError)] * 2
    assert "score" in str(errors[0].error)


def test_no_id_at_all_is_a_session_score_and_valid_ids_are_sent():
    http, c = client()
    session = session_of(c)
    session.score("tone", label="formal")
    session.score("helpful", trace_id=TRACE, value=1)
    session.score("helpful", trace_id=TRACE, span_id="00f067aa0ba902b7", value=1)
    bodies = [call["body"] for call in http.of("score")]
    assert sorted(((b.get("trace_id") or ""), (b.get("span_id") or "")) for b in bodies) == [
        ("", ""),
        (TRACE, ""),
        (TRACE, "00f067aa0ba902b7"),
    ]


def test_a_missing_name_or_a_bad_value_still_raises():
    _, c = client()
    session = session_of(c)
    with pytest.raises(TypeError):
        session.score(None, trace_id=TRACE, value=1)
    with pytest.raises(ValueError):
        session.score("", trace_id=TRACE, value=1)
    with pytest.raises(ValueError):
        session.score("helpful", trace_id=TRACE)
    with pytest.raises(TypeError):
        session.score("helpful", trace_id=TRACE, value="good")
    with pytest.raises(ValueError):
        session.score("helpful", trace_id=None, value=float("nan"))


@pytest.mark.parametrize("properties", ["plan=pro", ["plan"], 5, ("plan", "pro")])
def test_context_properties_that_arent_a_dict_raise_at_the_call_and_send_nothing(properties):
    http, c = client()
    with pytest.raises(TypeError, match="properties must be a dict"):
        session_of(c).context(properties=properties)
    assert http.of("context") == []
    ac = async_client(http)
    with pytest.raises(TypeError, match="properties must be a dict"):
        asyncio.run(ac.session("user-1", session_id=SID).context(properties=properties))
    assert http.of("context") == []
    session_of(c).context(properties={"plan": "pro"}, url="https://app.test")  # a dict still goes
    assert http.of("context")[-1]["body"]["properties"] == {"plan": "pro"}


class Model:
    """Stands in for a pydantic model: not a Mapping."""

    def model_dump(self):
        return {"plan": "pro"}


@pytest.mark.parametrize(
    "properties",
    [types.MappingProxyType({"plan": "pro"}), collections.UserDict({"plan": "pro"}), {"plan": "pro"}],
    ids=["mapping-proxy", "user-dict", "dict"],
)
def test_properties_take_any_mapping_and_send_it_as_a_plain_dict(properties):
    http, c = client()
    session = session_of(c)
    session.context(properties=properties)
    c.identify("user-1", properties)
    c.group("user-1", "acct-1", properties)
    session.track("opened", properties)
    assert http.of("context")[0]["body"]["properties"] == {"plan": "pro"}
    assert http.of("identify")[0]["body"]["properties"] == {"plan": "pro"}
    assert http.of("group")[0]["body"]["properties"] == {"plan": "pro"}
    assert http.of("track")[0]["body"]["attributes"] == {"plan": "pro"}


def test_a_pydantic_model_as_properties_raises_everywhere():
    http, c = client()
    session = session_of(c)
    for call in [
        lambda: session.context(properties=Model()),
        lambda: c.identify("user-1", Model()),
        lambda: c.group("user-1", "acct-1", Model()),
        lambda: session.track("opened", Model()),
    ]:
        with pytest.raises(TypeError, match="properties must be a dict or another Mapping"):
            call()
    assert http.of("context") == [] and http.of("writes") == []


# --- detached turns, track(turn=), MCP versions ---


def test_start_turn_starts_the_same_span_as_turn_without_making_it_active(spans):
    _, c = client()
    session = session_of(c, group_id="acme")
    with session.turn(input="hi", metadata={"k": 1}):
        pass
    [scoped] = spans.get_finished_spans()
    spans.clear()
    before = trace.get_current_span()
    turn = session.start_turn(input="hi", metadata={"k": 1})
    assert trace.get_current_span() is before
    trace.get_tracer("some-framework").start_span("framework.call").end()
    model = turn.start_model_call(model="m")
    model.end()
    turn.end()
    framework, child, detached = spans.get_finished_spans()
    assert framework.parent is None or framework.parent.span_id != detached.context.span_id
    assert child.parent.span_id == detached.context.span_id
    assert (detached.name, detached.kind, detached.status.status_code) == (
        "invoke_agent",
        SpanKind.SERVER,
        StatusCode.OK,
    )
    assert dict(detached.attributes) == dict(scoped.attributes)


def test_turn_end_sets_what_it_is_given_and_a_second_end_or_fail_does_nothing(spans, caplog):
    caplog.set_level(logging.WARNING, logger="opentelemetry")
    _, c = client()
    turn = session_of(c).start_turn()
    turn.end(output="bye", model="m", provider="openai", usage={"input": 3, "output": 4})
    turn.end(output="again")
    turn.fail(RuntimeError("late"))
    [ended] = spans.get_finished_spans()
    assert ended.status.status_code == StatusCode.OK
    assert ended.attributes["gen_ai.request.model"] == "m"
    assert ended.attributes["gen_ai.provider.name"] == "openai"
    assert ended.attributes["gen_ai.usage.input_tokens"] == 3
    assert ended.attributes["gen_ai.usage.output_tokens"] == 4
    assert "bye" in ended.attributes["gen_ai.output.messages"]
    assert "again" not in ended.attributes["gen_ai.output.messages"]

    spans.clear()
    failed = session_of(c).start_turn()
    failed.fail(ValueError("model failed"))
    failed.fail("twice")
    failed.end()
    [span] = spans.get_finished_spans()
    assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "model failed")
    assert span.attributes["error.type"] == "ValueError"
    assert caplog.records == []  # not even touched again: OpenTelemetry warns about an ended span


def test_a_detached_turn_ends_from_another_thread(spans):
    _, c = client()
    turn = session_of(c).start_turn()
    thread = threading.Thread(target=lambda: turn.end(output="done"))
    thread.start()
    thread.join(5)
    [span] = spans.get_finished_spans()
    assert f"{span.context.span_id:016x}" == turn.span_id


def test_inside_a_with_turn_ending_or_failing_it_first_wins(spans, caplog):
    caplog.set_level(logging.WARNING, logger="opentelemetry")
    _, c = client()
    session = session_of(c)
    with session.turn() as turn:
        turn.fail("tool broke")
    with pytest.raises(KeyError):
        with session.turn() as turn:
            turn.end(output="fine")
            raise KeyError("after the end")
    failed, ended = spans.get_finished_spans()
    assert (failed.status.status_code, failed.status.description) == (StatusCode.ERROR, "tool broke")
    assert ended.status.status_code == StatusCode.OK
    assert caplog.records == []


def test_a_detached_turns_traceparent_goes_to_context_and_its_trace_id_to_score(spans):
    http, c = client()
    session = session_of(c)
    turn = session.start_turn()
    session.context(traceparent=turn.traceparent)
    session.handle_tool_call({}, traceparent=turn.traceparent)
    turn.end()
    session.score("helpful", trace_id=turn.trace_id, span_id=turn.span_id, value=1)
    c.flush(5)
    assert http.of("context")[0]["body"]["traceparent"] == turn.traceparent
    [score] = http.of("score")
    assert (score["body"]["trace_id"], score["body"]["span_id"]) == (turn.trace_id, turn.span_id)


def test_the_async_client_starts_a_detached_turn(spans):
    http = FakeHttp()
    c = async_client(http)
    session = c.session("user-1", session_id=SID)

    async def run():
        turn = session.start_turn(input="hi")
        await session.context(traceparent=turn.traceparent)
        session.track("Asked", turn=turn)
        turn.end(output="bye")
        await c.flush(5)
        return turn

    turn = asyncio.run(run())
    [span] = spans.get_finished_spans()
    assert f"{span.context.span_id:016x}" == turn.span_id
    assert http.of("track")[0]["body"]["trace_id"] == turn.trace_id


def test_track_with_a_turn_sends_that_turns_trace_id_wherever_it_is_called(spans):
    http, c = client()
    session = session_of(c)
    detached = session.start_turn()
    session.track("No turn given")  # a detached turn isn't in the context
    session.track("Detached", turn=detached)
    with session.turn() as scoped:
        session.track("Explicit wins", turn=detached)
        session.track("From the context")
    detached.end()
    session.track("After its end", turn=detached)
    sent = {call["body"]["name"]: call["body"].get("trace_id") for call in http.of("track")}
    assert sent == {
        "No turn given": None,
        "Detached": detached.trace_id,
        "Explicit wins": detached.trace_id,
        "From the context": scoped.trace_id,
        "After its end": detached.trace_id,
    }
    with pytest.raises(TypeError):
        session.track("Viewed", turn=detached.trace_id)


def test_track_with_a_turn_and_tracing_off_sends_no_trace_id():
    http, c = client()
    with mock.patch.object(trace, "get_tracer", lambda *args, **kwargs: trace.NoOpTracer()):
        turn = session_of(c).start_turn()
        with session_of(c).turn() as scoped:
            session_of(c).track("In a block", turn=scoped)
    session_of(c).track("Viewed", turn=turn)
    turn.end()
    calls = http.of("track")
    assert len(calls) == 2 and all("trace_id" not in call["body"] for call in calls)


def test_an_mcp_tool_call_sends_the_client_and_protocol_versions_and_leaves_out_empty_ones(spans):
    _, c = client()
    session = c.session("user-1", session_id="mcp-1")
    session.start_mcp_tool_call(
        "search", client_name="claude-ai", client_version="1.2.0", protocol_version="2025-06-18"
    ).end()
    session.start_mcp_tool_call("search", client_version="", protocol_version=None).end()
    given, empty = spans.get_finished_spans()
    assert given.attributes["mcp.client.version"] == "1.2.0"
    assert given.attributes["mcp.protocol.version"] == "2025-06-18"
    assert "mcp.client.version" not in empty.attributes
    assert "mcp.protocol.version" not in empty.attributes

    spans.clear()
    asession = async_client(FakeHttp()).session("user-1", session_id="mcp-1")
    asession.start_mcp_tool_call("search", client_version="1.2.0", protocol_version="2025-06-18").end()
    [span] = spans.get_finished_spans()
    assert (span.attributes["mcp.client.version"], span.attributes["mcp.protocol.version"]) == ("1.2.0", "2025-06-18")


def test_shutdown_tells_on_error_how_many_writes_its_time_left_unfinished_and_a_finished_one_is_silent():
    release = threading.Event()

    def writes(call):
        release.wait(5)
        return ok({"ok": True})

    errors = []
    c = init(KEY, endpoint="http://api.test", http=FakeHttp(writes=writes).transport, on_error=errors.append)
    session = c.session("user-1", session_id=SID)
    for _ in range(6):  # more than the writer threads, so some stay queued
        session.track("Viewed")
    c.identify("user-1")
    c.shutdown(0.2)
    release.set()
    reported = {e.endpoint: str(e.error) for e in errors}
    assert set(reported) == {"track", "identify"}
    assert reported["track"].startswith("6 track write(s) not finished")
    assert all(type(e.error) is TimeoutError and e.status is None for e in errors)

    quiet_errors = []
    http, quiet = client(on_error=quiet_errors.append)
    quiet.identify("user-1")
    quiet.shutdown(5)
    assert [call["url"] for call in http.calls] == ["http://api.test/v1/agent/identify"]
    assert quiet_errors == []


def test_async_shutdown_returns_within_its_time_and_a_slow_close_still_finishes_on_the_loop():
    class SlowClose(httpx.AsyncBaseTransport):
        closed = False

        async def handle_async_request(self, request):
            return httpx.Response(200, json={"items": []})

        async def aclose(self):
            await asyncio.sleep(0.3)
            SlowClose.closed = True

    async def main():
        c = init_async(KEY, endpoint="http://api.test", http=SlowClose())
        await c.session("user-1", session_id=SID).context()  # makes this loop's client
        started = time.monotonic()
        await c.shutdown(0.05)
        took = time.monotonic() - started
        closed_at_return = SlowClose.closed
        await asyncio.sleep(0.6)  # the loop keeps running: the close goes on, not cancelled
        return took, closed_at_return, SlowClose.closed, len(c._closing)

    took, closed_at_return, closed_later, still_held = asyncio.run(main())
    assert took < 0.25 and closed_at_return is False
    assert closed_later is True and still_held == 0


def test_client_track_sends_a_user_event_outside_any_conversation():
    before = int(time.time() * 1000)
    http, c = client()
    with session_of(c).turn():  # even inside a turn: no session and no trace id
        assert c.track("user-1", "Invoice paid", {"amount": 30, 1: "one"}, group_id="acme") is None
    c.track("user-1", "Job finished")
    c.track("user-1", "Blank group", group_id="")
    after = int(time.time() * 1000)
    sent = {call["body"]["name"]: call for call in http.of("track")}
    paid = sent["Invoice paid"]
    assert paid["url"] == "http://api.test/v1/agent/track"
    timestamp = paid["body"].pop("timestamp")
    assert before <= timestamp <= after
    assert paid["body"] == {
        "user_id": "user-1",
        "name": "Invoice paid",
        "attributes": {"amount": 30, "1": "one"},
        "group_id": "acme",
    }
    assert set(sent["Job finished"]["body"]) == {"user_id", "name", "attributes", "timestamp"}
    assert "group_id" not in sent["Blank group"]["body"]


def test_client_track_with_a_bad_id_reports_track_and_sends_nothing_and_fixed_values_still_raise():
    errors = []
    http, c = client(on_error=errors.append)
    for user_id, group_id in [("", None), (None, None), (7, None), ("user-1", 5)]:
        assert c.track(user_id, "Invoice paid", group_id=group_id) is None
    c.flush(5)
    assert [error.endpoint for error in errors] == ["track"] * 4
    assert http.calls == []
    with pytest.raises(ValueError):
        c.track("user-1", "")
    with pytest.raises(TypeError):
        c.track("user-1", "Invoice paid", "not a dict")


def test_client_track_on_the_async_client_and_a_disabled_one():
    http = FakeHttp()
    aio = init_async(KEY, endpoint="http://api.test", http=http.transport)
    aio.track("user-1", "Invoice paid", group_id="acme")
    asyncio.run(aio.flush(5))
    [call] = http.of("track")
    assert (call["body"]["user_id"], call["body"]["group_id"]) == ("user-1", "acme")
    quiet = FakeHttp()
    disabled = init(endpoint="http://api.test", http=quiet.transport, enabled=False)
    disabled.track("user-1", "Invoice paid")
    disabled.flush(5)
    assert quiet.calls == []


def test_the_types_in_public_signatures_are_exported_so_apps_can_annotate():
    def opened(session: appcues_agent.Session) -> appcues_agent.TurnScope:
        return session.turn()

    enabled = init(KEY, endpoint="http://api.test", http=FakeHttp().transport)
    disabled = init(endpoint="http://api.test", enabled=False)
    for client in (enabled, disabled):
        assert isinstance(opened(client.session("user-1", session_id=SID)), appcues_agent.TurnScope)
    usage: appcues_agent.UsageLike = {"input": 1}
    keep: appcues_agent.ShouldExportSpan = appcues_agent.is_default_export_span
    endpoint: appcues_agent.Endpoint = "traces"
    assert callable(keep) and usage and endpoint
