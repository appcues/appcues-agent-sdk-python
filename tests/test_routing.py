"""Which spans each Appcues processor exports: a span in another Appcues client's turn goes only to
that client, routed by the app the SDK puts in the OpenTelemetry context; any other span goes when
`should_export_span` (by default `is_default_export_span`) keeps it. Other processors on the
provider get every span."""

import asyncio
import dataclasses
import gc
import threading
import time
import weakref
from unittest import mock

import pytest
from conftest import FakeHttp
from opentelemetry import context, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from appcues_agent import _aio, _tracing, init, init_async, is_default_export_span
from appcues_agent._turn import with_app

SID = "conv-1"


@pytest.fixture
def provider(monkeypatch):
    """A provider of the test's own, as the global one the SDK's spans start on, with a plain
    processor (Langfuse, an APM) that keeps every span."""
    provider = TracerProvider()
    plain = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(plain))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    provider.plain = plain
    yield provider
    provider.shutdown()


def appcues(provider, app_id, **options):
    """A client of `app_id` whose processor is on `provider`, exporting to memory."""
    exported = InMemorySpanExporter()
    client = init(f"{app_id}:secret", endpoint="http://api.test", http=FakeHttp().transport)
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: exported):
        processor = client.span_processor(**options)
    provider.add_span_processor(processor)

    def names():
        processor.force_flush()
        return sorted(span.name for span in exported.get_finished_spans())

    client.exported = names
    client.memory = exported
    client.processor = processor
    return client


def everything(span):
    return True


def turns_only(span):
    """The README's recipe: only the SDK's own turn, model, tool and MCP spans."""
    attributes = span.attributes or {}
    return "session.id" in attributes and "gen_ai.operation.name" in attributes


def own(provider, name, **attributes):
    provider.get_tracer("the-app").start_span(name, attributes=attributes).end()


def test_the_default_sends_genai_and_identity_spans_and_drops_plain_ones(provider):
    a = appcues(provider, "app-a")
    own(provider, "GET /orders", **{"http.request.method": "GET"})
    own(provider, "llm.call", **{"gen_ai.request.model": "m"})  # a framework's GenAI span
    own(provider, "identified", **{"user.id": "u1"})
    own(provider, "in.conversation", **{"session.id": SID})
    with a.session("u1", session_id=SID).turn() as turn:
        own(provider, "SELECT orders", **{"db.system.name": "postgresql"})
        turn.start_model_call(model="m").end()
        turn.start_tool_call("lookup").end()
    a.session("u1", session_id="mcp-1").start_mcp_tool_call("search").end()
    assert a.exported() == [
        "chat m",
        "execute_tool lookup",
        "identified",
        "in.conversation",
        "invoke_agent",
        "llm.call",
        "tools/call search",
    ]


def test_is_default_export_span_is_exported_and_looks_only_at_attribute_names():
    span = mock.Mock(attributes={"gen_ai.operation.name": "chat"})
    assert is_default_export_span(span) is True
    assert is_default_export_span(mock.Mock(attributes={"user.id": "u"})) is True
    assert is_default_export_span(mock.Mock(attributes={"session.id": "s"})) is True
    assert is_default_export_span(mock.Mock(attributes={"genai.x": 1, "http.method": "GET"})) is False
    assert is_default_export_span(mock.Mock(attributes=None)) is False


def test_a_predicate_that_sends_everything_sends_every_span_inside_a_turn_or_not(provider):
    a = appcues(provider, "app-a", should_export_span=everything)
    own(provider, "web.request")
    with a.session("u1", session_id=SID).turn():
        own(provider, "inside")
    own(provider, "db.query")
    assert a.exported() == ["db.query", "inside", "invoke_agent", "web.request"]


def test_a_turns_only_predicate_sends_each_apps_own_turns_and_mcp_calls_and_drops_framework_spans(provider):
    a = appcues(provider, "app-a", should_export_span=turns_only)
    b = appcues(provider, "app-b", should_export_span=turns_only)
    own(provider, "web.request")
    with a.session("u1", session_id=SID).turn() as turn:
        own(provider, "a.framework")
        model = turn.start_model_call(model="m")
        turn.start_tool_call("lookup", parent=model).end()
        model.end()
    with b.session("u2", session_id=SID).turn():
        own(provider, "b.framework")
    b.session("u2", session_id="mcp-1").start_mcp_tool_call("search").end()
    assert a.exported() == ["chat m", "execute_tool lookup", "invoke_agent"]
    assert b.exported() == ["invoke_agent", "tools/call search"]


def test_a_span_in_another_clients_turn_goes_only_to_that_client(provider):
    a, b = (
        appcues(provider, "app-a", should_export_span=everything),
        appcues(provider, "app-b", should_export_span=everything),
    )
    own(provider, "web.request")
    with a.session("u1", session_id=SID).turn():
        own(provider, "a.inside")
    with b.session("u2", session_id=SID).turn():
        own(provider, "b.inside")
    b.session("u2", session_id="mcp-1").start_mcp_tool_call("search").end()
    assert a.exported() == ["a.inside", "invoke_agent", "web.request"]
    assert b.exported() == ["b.inside", "invoke_agent", "tools/call search", "web.request"]


@pytest.mark.parametrize(
    "predicate",
    [lambda span: 1 / 0, lambda span: "yes", lambda span: None, lambda span: 1],
    ids=["raises", "a string", "None", "an int"],
)
def test_a_predicate_that_raises_or_gives_no_bool_sends_nothing_reports_each_time_and_never_crashes(
    provider, predicate
):
    errors = []
    a = appcues(provider, "app-a", should_export_span=predicate)
    a._config = dataclasses.replace(a._config, on_error=errors.append)
    a._processor._report = a._report_predicate
    with a.session("u1", session_id=SID).turn() as turn:
        own(provider, "inside")
        turn.start_model_call(model="m").end()
    own(provider, "outside")
    assert a.exported() == []
    assert len(errors) == 4  # one for each span it was asked about (all four): no dedup
    assert all(error.endpoint == "traces" and "should_export_span" in str(error.error) for error in errors)
    assert sorted(span.name for span in provider.plain.get_finished_spans()) == [
        "chat m",
        "inside",
        "invoke_agent",
        "outside",
    ]


def test_other_processors_still_get_every_span(provider):
    a = appcues(provider, "app-a")
    own(provider, "web.request")
    with a.session("u1", session_id=SID).turn():
        own(provider, "inside")
    assert a.exported() == ["invoke_agent"]
    assert sorted(span.name for span in provider.plain.get_finished_spans()) == [
        "inside",
        "invoke_agent",
        "web.request",
    ]


def test_a_processor_after_ours_sees_every_span_even_when_ours_fails():
    provider = TracerProvider()
    exported, after = InMemorySpanExporter(), InMemorySpanExporter()
    provider.add_span_processor(_tracing.AppSpanProcessor("app-a", exported, should_export_span=everything))
    provider.add_span_processor(SimpleSpanProcessor(after))
    tracer = provider.get_tracer("t")
    tracer.start_span("outside").end()
    token = context.attach(with_app("app-b"))  # another client's turn: marked at start
    try:
        tracer.start_span("theirs").end()
        with mock.patch.object(_tracing, "app_of", side_effect=RuntimeError("boom")):
            tracer.start_span("ours failed").end()
        mark = tracer.start_span("ours failed again")
        with mock.patch.object(_tracing, "_span_key", side_effect=RuntimeError("boom")):
            mark.end()
    finally:
        context.detach(token)
    assert [span.name for span in after.get_finished_spans()] == [
        "outside",
        "theirs",
        "ours failed",
        "ours failed again",
    ]
    provider.force_flush()
    assert [span.name for span in exported.get_finished_spans()] == ["outside", "ours failed"]
    provider.shutdown()


def test_a_thread_given_the_turns_context_goes_only_to_that_app_and_one_without_it_to_both(provider):
    a, b = (
        appcues(provider, "app-a", should_export_span=everything),
        appcues(provider, "app-b", should_export_span=everything),
    )

    def given(ctx):
        token = context.attach(ctx)
        try:
            own(provider, "thread.given")
        finally:
            context.detach(token)

    with a.session("u1", session_id=SID).turn():
        with_context = threading.Thread(target=given, args=(context.get_current(),))
        without = threading.Thread(target=own, args=(provider, "thread.bare"))
        for thread in (with_context, without):
            thread.start()
            thread.join()
    assert a.exported() == ["invoke_agent", "thread.bare", "thread.given"]
    assert b.exported() == ["thread.bare"]


def test_an_asyncio_task_started_in_the_turn_goes_only_to_that_app(provider):
    a, b = (
        appcues(provider, "app-a", should_export_span=everything),
        appcues(provider, "app-b", should_export_span=everything),
    )

    async def main():
        async with a.session("u1", session_id=SID).turn():
            await asyncio.create_task(asyncio.to_thread(own, provider, "task.work"))

    asyncio.run(main())
    assert a.exported() == ["invoke_agent", "task.work"]
    assert b.exported() == []


def test_another_apps_span_that_never_ends_is_not_held():
    exported = InMemorySpanExporter()
    processor = _tracing.AppSpanProcessor("app-a", exported, should_export_span=everything)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    token = context.attach(with_app("app-b"))
    try:
        abandoned = [provider.get_tracer("t").start_span(f"lost {n}") for n in range(50)]
        provider.get_tracer("t").start_span("ended").end()
    finally:
        context.detach(token)
    assert len(processor._marked) == 50
    del abandoned
    gc.collect()
    assert len(processor._marked) == 0
    processor.force_flush()
    assert exported.get_finished_spans() == ()
    provider.shutdown()


# --- detached turns: session.start_turn() ---


def test_a_detached_turn_and_its_children_are_sent_from_any_thread_and_ambient_spans_are_not(provider):
    a = appcues(provider, "app-a", should_export_span=turns_only)
    turn = a.session("u1", session_id=SID).start_turn(input="hi")
    own(provider, "not.in.the.turn")  # the turn isn't the active span, so this has no app

    def worker():
        model = turn.start_model_call(model="m")
        turn.start_tool_call("lookup", parent=model).end()
        model.end()
        turn.end(output="bye")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(5)
    assert a.exported() == ["chat m", "execute_tool lookup", "invoke_agent"]


def test_a_child_started_after_the_detached_turn_ended_is_still_sent_when_the_predicate_keeps_it(provider):
    a = appcues(provider, "app-a")
    turn = a.session("u1", session_id=SID).start_turn()
    turn.end()
    turn.start_tool_call("late").end()
    assert a.exported() == ["execute_tool late", "invoke_agent"]


def test_flush_sends_an_open_detached_turns_ended_children_and_leaves_it_open(provider):
    a = appcues(provider, "app-a")
    turn = a.session("u1", session_id=SID).start_turn()
    turn.start_tool_call("done").end()
    a.flush(5)
    assert a.exported() == ["execute_tool done"]
    turn.end()
    assert a.exported() == ["execute_tool done", "invoke_agent"]  # ended after a flush: sent too


def test_the_predicate_applies_on_the_first_call_and_a_later_one_is_ignored_silently(monkeypatch):
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", trace.Once())
    errors = []
    client = init("app-a:secret", endpoint="http://api.test", http=FakeHttp().transport, on_error=errors.append)
    processor = client.span_processor(should_export_span=turns_only)
    assert client.span_processor(should_export_span=everything) is processor
    assert client.span_processor() is processor
    assert client.start_tracing(should_export_span=everything) is True
    assert client.start_tracing(should_export_span=is_default_export_span) is True
    assert processor._should_export is turns_only
    assert errors == []
    client._provider.shutdown()


def test_no_predicate_on_the_first_call_is_the_default():
    client = init("app-a:secret", endpoint="http://api.test", http=FakeHttp().transport)
    processor = client.span_processor()
    assert processor._should_export is is_default_export_span
    processor.shutdown()


@pytest.mark.parametrize("value", ["yes", True, 0, [], object()])
def test_a_predicate_that_isnt_callable_raises_in_both_clients(value, monkeypatch):
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", trace.Once())
    sync = init("app-a:secret", endpoint="http://api.test", http=FakeHttp().transport)
    aio = init_async("app-a:secret", endpoint="http://api.test", http=FakeHttp().transport)
    for client in (sync, aio):
        with pytest.raises(TypeError, match="should_export_span"):
            client.span_processor(should_export_span=value)
        with pytest.raises(TypeError, match="should_export_span"):
            client.start_tracing(should_export_span=value)
    assert sync._processor is None and sync._provider is None


def test_a_detached_turn_never_ended_is_not_sent_nor_held_and_shutdown_leaves_it(provider):
    errors = []
    a = appcues(provider, "app-a")
    a._config = dataclasses.replace(a._config, on_error=errors.append)
    session = a.session("u1", session_id=SID)
    abandoned = session.start_turn()
    gone = weakref.ref(abandoned)
    del abandoned
    gc.collect()
    assert gone() is None  # the SDK holds no strong reference to an open turn

    still_open = session.start_turn()
    still_open.start_tool_call("before").end()
    a.shutdown(5)
    still_open.end()  # after shutdown: not sent, and nothing raises
    still_open.fail("again")
    assert sorted(span.name for span in a.memory.get_finished_spans()) == ["execute_tool before"]
    assert errors == []


def test_shutdown_waits_for_a_turn_block_still_running_then_exports_it(provider):
    a = appcues(provider, "app-a")
    session = a.session("u1", session_id=SID)
    inside, release = threading.Event(), threading.Event()

    def handler():  # a request whose model call is still in flight at shutdown
        with session.turn(input="hi") as turn:
            inside.set()
            release.wait(5)
            turn.record(output="done")

    worker = threading.Thread(target=handler)
    worker.start()
    assert inside.wait(5)
    threading.Timer(0.2, release.set).start()
    a.shutdown(5)
    worker.join(5)
    spans = [span for span in a.memory.get_finished_spans() if span.name == "invoke_agent"]
    assert len(spans) == 1 and spans[0].status.status_code == StatusCode.OK


def test_shutdown_waits_for_a_running_turn_block_only_within_its_time_and_skips_its_own_thread(provider):
    a = appcues(provider, "app-a")
    session = a.session("u1", session_id=SID)
    inside, release = threading.Event(), threading.Event()

    def stuck():
        with session.turn():
            inside.set()
            release.wait(5)

    worker = threading.Thread(target=stuck)
    worker.start()
    assert inside.wait(5)
    started = time.monotonic()
    a.shutdown(0.3)  # the stuck block isn't waited for past the time limit
    assert time.monotonic() - started < 2
    release.set()
    worker.join(5)

    b = appcues(provider, "app-b")
    started = time.monotonic()
    with b.session("u1", session_id=SID).turn():
        b.shutdown(5)  # called inside its own turn block: doesn't wait for itself
    assert time.monotonic() - started < 2


def test_async_shutdown_awaited_inside_its_own_turn_doesnt_wait_for_it(provider):
    a = appcues(provider, "app-a")

    async def main():
        aio = _aio.AsyncClient(a)
        started = time.monotonic()
        async with aio.session("u1", session_id=SID).turn():
            await aio.shutdown(5)  # its own loop's turn can't end while this is awaited
        return time.monotonic() - started

    assert asyncio.run(main()) < 2


def test_async_shutdown_waits_for_another_tasks_running_turn_and_exports_it(provider):
    a = appcues(provider, "app-a")

    async def main():
        aio = _aio.AsyncClient(a)
        inside = asyncio.Event()

        async def request():  # another request in flight on the same loop
            async with aio.session("u2", session_id=SID).turn() as turn:
                inside.set()
                await asyncio.sleep(0.3)  # its model call
                turn.record(output="done")

        other = asyncio.create_task(request())
        await inside.wait()
        started = time.monotonic()
        await aio.shutdown(5)
        took = time.monotonic() - started
        await other
        return took

    took = asyncio.run(main())
    assert 0.15 < took < 2  # waited for the other task's turn, not the full timeout
    spans = [span for span in a.memory.get_finished_spans() if span.name == "invoke_agent"]
    assert len(spans) == 1 and spans[0].status.status_code == StatusCode.OK
