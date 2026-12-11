"""A disabled client (no app key, or `enabled=False`) and a session made with a bad id: the app's
code runs as it is, and nothing is sent, no request and no span."""

import asyncio
import logging
import time

import pytest
from conftest import FakeHttp
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from appcues_agent import ToolCallResult, init, init_async
from appcues_agent._tool import UNAVAILABLE

SID = "conv-1"
# Every client here goes to a closed local port: if disabling ever broke, nothing reaches a real host.
LOCAL = "http://127.0.0.1:9"


def exercise(session, client, provider):
    """Every call of a session and its client, as an app makes them."""
    client.identify("user-1", {"plan": "pro"})
    client.group("user-1", "acme", {"seats": 3})
    session.track("Checked out", {"total": 3})
    session.score("quality", value=1)
    context = session.context(state="s1", properties={"plan": "pro"})
    result = session.handle_tool_call({"action": "load", "experience_id": "x"})
    with session.turn(input="hi") as turn:
        turn.record(output="hello", usage={"input": 1, "output": 2})
        model = turn.start_model_call(model="m")
        turn.start_tool_call("lookup", parent=model).end(result="ok")
        model.end(output="done")
        provider.get_tracer("the-app").start_span("framework", attributes={"gen_ai.system": "x"}).end()
        inside = trace.get_current_span()
    detached = session.start_turn(input="hi")
    detached.start_model_call(model="m").end()
    detached.end(output="bye")
    detached.fail("ignored")
    session.start_mcp_tool_call("search").end(result="ok")
    return context, result, turn, inside


def test_a_disabled_client_makes_no_request_and_no_span(spans):
    http = FakeHttp()
    client = init(http=http.transport, endpoint=LOCAL)
    provider = TracerProvider()
    processor = client.span_processor()
    provider.add_span_processor(processor)
    context, result, turn, inside = exercise(client.session("user-1", session_id=SID), client, provider)
    assert (context.immediate, context.conditional, context.text, context.state, context.trace_id) == (
        [],
        [],
        "",
        "s1",
        None,
    )
    assert result == ToolCallResult(UNAVAILABLE, True)
    assert (turn.trace_id, turn.span_id, turn.traceparent) == (None, None, None)
    assert inside is trace.INVALID_SPAN  # the turn left the active context alone
    started = time.monotonic()
    client.flush(5)
    client.shutdown(5)
    assert time.monotonic() - started < 0.5
    processor.force_flush()
    assert http.calls == []
    assert spans.get_finished_spans() == ()
    assert type(processor).__name__ == "NoopProcessor"  # a no-op: no thread, nothing kept


def test_a_disabled_turn_runs_the_function_and_returns_its_value_and_its_errors_go_on(spans):
    session = init(enabled=False, endpoint=LOCAL).session("user-1", session_id=SID)

    def reply():
        with session.turn(input="hi"):
            return "the answer"

    assert reply() == "the answer"
    with pytest.raises(KeyError):
        with session.turn():
            raise KeyError("the app's own")

    async def streamed():
        async with session.turn(input="hi") as turn:
            for chunk in ["a", "b"]:
                yield chunk
            turn.record(output="ab")

    async def collect():
        return [chunk async for chunk in streamed()]

    assert asyncio.run(collect()) == ["a", "b"]
    assert spans.get_finished_spans() == ()


def test_a_disabled_client_registers_no_tracer_provider(monkeypatch):
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", trace.Once())
    client = init(enabled=False, endpoint=LOCAL)
    assert client.start_tracing() is False
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)


def test_a_disabled_async_client_answers_at_once_and_sends_nothing(spans):
    http = FakeHttp()
    client = init_async(http=http.transport, endpoint=LOCAL)
    session = client.session("user-1", session_id=SID)

    async def main():
        async with session.turn(input="hi") as turn:
            context = await session.context(state="s1")
            result = await session.handle_tool_call('{"action": "load"}')
            turn.record(output="hello")
        session.track("Checked out")
        client.identify("user-1")
        await client.flush(5)
        await client.shutdown(5)
        return context, result

    started = time.monotonic()
    context, result = asyncio.run(main())
    assert time.monotonic() - started < 0.5
    assert (context.text, context.state) == ("", "s1")
    assert result == ToolCallResult(UNAVAILABLE, True)
    assert http.calls == []
    assert spans.get_finished_spans() == ()


@pytest.mark.parametrize(
    ("user_id", "session_id"),
    [("", SID), (None, SID), (5, SID), ("user-1", ""), ("user-1", None), ("user-1", ["conv"])],
)
def test_a_session_with_a_bad_id_is_reported_once_and_sends_nothing(spans, user_id, session_id):
    errors = []
    http = FakeHttp()
    client = init("app-1:secret", http=http.transport, on_error=errors.append, endpoint=LOCAL)
    session = client.session(user_id, session_id=session_id)
    [error] = errors
    assert error.endpoint == "session" and "sends nothing" in str(error.error)
    session.track("Checked out")
    session.score("quality", value=1)
    context = session.context(state="s1")
    with session.turn(input="hi") as turn:
        turn.start_model_call(model="m").end()
    client.flush(5)
    assert (context.text, context.state) == ("", "s1")
    assert turn.trace_id is None
    assert http.calls == []
    assert spans.get_finished_spans() == ()
    assert len(errors) == 1  # once, at session(): its calls report nothing more
    client.shutdown(1)


@pytest.mark.parametrize(
    ("call", "args", "endpoint"),
    [
        ("identify", ("",), "identify"),
        ("identify", (None,), "identify"),
        ("identify", (42,), "identify"),
        ("group", ("", "acme"), "group"),
        ("group", ("user-1", ""), "group"),
        ("group", ("user-1", None), "group"),
        ("group", (["user"], "acme"), "group"),
    ],
)
def test_identify_and_group_with_a_bad_id_report_it_and_send_nothing(call, args, endpoint):
    errors = []
    http = FakeHttp()
    client = init("app-1:secret", http=http.transport, on_error=errors.append, endpoint=LOCAL)
    assert getattr(client, call)(*args, {"plan": "pro"}) is None
    client.flush(5)
    [error] = errors
    assert error.endpoint == endpoint and "nothing was sent" in str(error.error)
    assert http.calls == []
    with pytest.raises(TypeError):  # a value fixed in code still raises
        getattr(client, call)(*args, "not a dict")
    client.shutdown(1)


def test_a_group_id_that_isnt_a_string_is_dropped_and_reported_each_time_and_the_session_still_works():
    errors = []
    http = FakeHttp()
    client = init("app-1:secret", http=http.transport, on_error=errors.append, endpoint=LOCAL)
    session = client.session("user-1", session_id=SID, group_id=5)
    assert session.group_id is None
    session.track("Checked out")
    client.session("user-2", session_id=SID, group_id=["acme"]).track("Checked out")
    client.flush(5)
    first, second = errors  # each time: no dedup
    assert first.endpoint == second.endpoint == "session"
    assert "group_id" in str(first.error) and "int" in str(first.error) and "list" in str(second.error)
    sent = [call["body"] for call in http.of("track")]
    assert [body["user_id"] for body in sent] == ["user-1", "user-2"]
    assert all("group_id" not in body for body in sent)
    client.shutdown(1)


def bad_values(client, session):
    """Runtime values an enabled client would report (or that would be left out and told)."""
    session.score("quality", trace_id=None, value=1)
    session.score("quality", trace_id="not-a-trace-id", value=1)
    session.score("quality", value=float("nan"))
    session.track("", ["not", "a", "dict"])
    client.track(None, "Invoice paid", group_id=5)
    client.identify("", "not a dict")
    client.group(None, 5)
    session.context(state=7, properties="not a mapping")
    session.handle_tool_call("{not json")
    session.start_mcp_tool_call(None, metadata="no").end(usage={"input": -1}, metadata=[1])
    with session.turn(input=object(), metadata="not a dict") as turn:
        turn.record(usage={"input": "many"}, tools="search", metadata=[1], output=object())
        model = turn.start_model_call(model="m", metadata="no")
        model.end(usage="lots", metadata=7)
        tool_call = turn.start_tool_call("lookup", metadata="no")
        tool_call.fail(object())
    detached = session.start_turn(metadata="no")
    detached.end(usage={"output": 2.5}, tools=[1, 2])


def test_a_disabled_client_given_bad_runtime_values_reports_nothing_and_raises_nothing(caplog, spans):
    caplog.set_level(logging.WARNING, logger="appcues_agent")
    errors = []
    client = init(endpoint=LOCAL, on_error=errors.append, enabled=False)
    bad_values(client, client.session("user-1", session_id=SID))
    assert errors == []
    assert [record for record in caplog.records if record.name == "appcues_agent"] == []
    assert spans.get_finished_spans() == ()


def test_a_no_op_session_given_bad_runtime_values_reports_only_its_one_session_report(spans):
    errors = []
    http = FakeHttp()
    client = init("app-1:secret", http=http.transport, on_error=errors.append, endpoint=LOCAL)
    session = client.session("", session_id=SID)
    session.score("quality", trace_id=None, value=1)
    session.track("", ["not", "a", "dict"])
    session.context(state=7, properties="not a mapping")
    with session.turn(metadata="not a dict") as turn:
        turn.record(usage={"input": "many"}, tools="search")
        turn.start_model_call(model="m", metadata="no").end(usage="lots")
    session.start_mcp_tool_call(None).end(metadata=[1])
    client.flush(5)
    assert [error.endpoint for error in errors] == ["session"]
    assert http.calls == []
    assert spans.get_finished_spans() == ()
    client.shutdown(1)


@pytest.mark.parametrize(
    "bad",
    [
        {"user_id": "", "session_id": SID},
        {"user_id": "user-1", "session_id": None},
        {"user_id": "u", "session_id": SID, "group_id": 5},
    ],
)
@pytest.mark.parametrize("options", [{"enabled": False}, {}], ids=["enabled_false", "no_key"])
def test_a_disabled_client_given_a_bad_session_id_reports_nothing(caplog, spans, bad, options):
    caplog.set_level(logging.WARNING, logger="appcues_agent")
    errors = []
    client = init(endpoint=LOCAL, on_error=errors.append, **options)
    async_client = init_async(endpoint=LOCAL, on_error=errors.append, **options)
    user_id, session_id = bad["user_id"], bad["session_id"]
    for session in (
        client.session(user_id, session_id=session_id, group_id=bad.get("group_id")),
        async_client.session(user_id, session_id=session_id, group_id=bad.get("group_id")),
    ):
        session.track("Checked out")
    assert errors == []
    assert [record for record in caplog.records if record.name == "appcues_agent"] == []
    assert spans.get_finished_spans() == ()
