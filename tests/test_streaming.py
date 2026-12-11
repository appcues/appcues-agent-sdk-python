"""Streamed replies: the turn opened inside the async generator a response streams from, as
FastAPI's `StreamingResponse` consumes it (in a task of its own). The turn lasts until the stream
ends, records output and usage after the loop, and keeps the spans started while streaming. A
client that goes away ends it with status UNSET; a real error still marks it ERROR."""

import asyncio
import time
from unittest import mock

import pytest
from conftest import FakeHttp
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from appcues_agent import _tracing, init_async

CHUNKS = ["Hel", "lo ", "the", "re", "!"]
DELAY = 0.02


@pytest.fixture
def setup(monkeypatch):
    """A provider of the test's own as the global one, with a catch-all processor and the client's
    own Appcues processor (exporting to memory)."""
    provider = TracerProvider()
    everything, kept = InMemorySpanExporter(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(everything))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    client = init_async("app-1:secret", endpoint="http://api.test", http=FakeHttp().transport)
    with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: kept):
        # Every span: these tests are about the turn's life, not which spans are sent.
        processor = client.span_processor(should_export_span=lambda span: True)
    provider.add_span_processor(processor)

    def finished():
        processor.force_flush()
        return everything.get_finished_spans(), [span.name for span in kept.get_finished_spans()]

    yield client, finished
    provider.shutdown()


async def model_stream(fail_at=None):
    """A model's streamed reply: text chunks, then the usage."""
    for index, text in enumerate(CHUNKS):
        await asyncio.sleep(DELAY)
        if index == fail_at:
            raise RuntimeError("model failed")
        yield {"text": text}
    yield {"usage": {"input": 12, "output": 5}}


def reply(client, fail_at=None):
    """The README's pattern: the turn inside the async generator the response streams from."""
    session = client.session("user-1", session_id="conv-1")

    async def stream():
        async with session.turn(input="hi") as turn:
            text, usage = "", None
            async for chunk in model_stream(fail_at):
                with trace.get_tracer("app").start_as_current_span("app.chunk"):
                    pass
                if "text" in chunk:
                    text += chunk["text"]
                    yield chunk["text"]
                else:
                    usage = chunk["usage"]
            turn.record(output=text, model="m", provider="openai", usage=usage)

    return stream()


async def respond(body, take=None):
    """As StreamingResponse does: iterate the body in a task of its own; `take` stops early, as a
    client that goes away, and closes the body."""
    received = []

    async def send():
        async for chunk in body:
            received.append(chunk)
            if take is not None and len(received) == take:
                break
        await body.aclose()

    await asyncio.create_task(send())
    return received


def the_turn(spans):
    return next(span for span in spans if span.name == "invoke_agent")


def test_a_streamed_turn_lasts_until_the_stream_ends_with_output_usage_and_its_spans(setup):
    client, finished = setup
    started = time.monotonic()
    assert asyncio.run(respond(reply(client))) == CHUNKS
    elapsed = time.monotonic() - started
    spans, kept = finished()
    turn = the_turn(spans)
    assert (turn.end_time - turn.start_time) / 1e9 >= len(CHUNKS) * DELAY
    assert (turn.end_time - turn.start_time) / 1e9 <= elapsed
    assert turn.status.status_code == StatusCode.OK
    assert "Hello there!" in turn.attributes["gen_ai.output.messages"]
    assert (turn.attributes["gen_ai.usage.input_tokens"], turn.attributes["gen_ai.usage.output_tokens"]) == (12, 5)
    chunks = [span for span in spans if span.name == "app.chunk"]
    assert len(chunks) == len(CHUNKS) + 1
    assert all(span.parent.span_id == turn.context.span_id and span.end_time <= turn.end_time for span in chunks)
    assert sorted(kept) == ["app.chunk"] * (len(CHUNKS) + 1) + ["invoke_agent"]


def test_a_client_that_goes_away_mid_stream_ends_the_turn_unset(setup):
    client, finished = setup
    assert asyncio.run(respond(reply(client), take=2)) == CHUNKS[:2]
    spans, kept = finished()
    turn = the_turn(spans)
    assert turn.status.status_code == StatusCode.UNSET
    assert "error.type" not in turn.attributes
    assert "invoke_agent" in kept


def test_a_cancelled_stream_ends_the_turn_unset_and_the_cancellation_goes_on(setup):
    client, finished = setup

    async def main():
        body = reply(client)
        task = asyncio.create_task(respond(body))
        await asyncio.sleep(DELAY * 2.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    turn = the_turn(finished()[0])
    assert turn.status.status_code == StatusCode.UNSET
    assert "error.type" not in turn.attributes


def test_a_sync_generator_closed_early_ends_the_turn_unset(setup):
    client, finished = setup
    session = client.session("user-1", session_id="conv-1")

    def stream():
        with session.turn(input="hi"):
            yield from CHUNKS

    body = stream()
    assert next(body) == CHUNKS[0]
    body.close()
    assert the_turn(finished()[0]).status.status_code == StatusCode.UNSET


def test_a_real_error_while_streaming_still_marks_the_turn_error(setup):
    client, finished = setup
    with pytest.raises(RuntimeError, match="model failed"):
        asyncio.run(respond(reply(client, fail_at=2)))
    turn = the_turn(finished()[0])
    assert (turn.status.status_code, turn.status.description) == (StatusCode.ERROR, "model failed")
    assert turn.attributes["error.type"] == "RuntimeError"
