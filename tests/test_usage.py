"""`usage` takes the usage a model SDK returned, as it came: OpenAI Chat Completions, OpenAI
Responses, Anthropic Messages and LangChain's `usage_metadata`, as dicts or as the SDKs' pydantic
objects, mapped to the GenAI usage attributes. Our `input` includes the cache reads and writes and
`output` the reasoning tokens. Our own shape is unchanged; an unknown one is left out, never
raises, and is reported once."""

import pytest
from conftest import FakeHttp

from appcues_agent import init

INPUT, OUTPUT = "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"
READ, WRITE = "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_creation.input_tokens"
REASONING = "gen_ai.usage.reasoning.output_tokens"
# The same numbers as every Appcues SDK sends: input is every input token, cached included.
OPENAI = {INPUT: 100, OUTPUT: 20, READ: 60, REASONING: 5}
WITH_WRITES = {INPUT: 100, OUTPUT: 20, READ: 60, WRITE: 10}
LANGCHAIN_COUNTS = {**WITH_WRITES, REASONING: 5}


class Model:
    """Stands in for a pydantic model (`openai`, `anthropic`): fields through `model_dump()`."""

    def __init__(self, fields):
        self._fields = fields

    def model_dump(self):
        return self._fields


def client():
    failures = []
    c = init("app-1:secret", endpoint="http://api.test", http=FakeHttp().transport, on_error=failures.append)
    return c, failures


def usage_of(span):
    return {key: value for key, value in span.attributes.items() if key.startswith("gen_ai.usage")}


def recorded(spans, usage):
    c, failures = client()
    with c.session("user-1", session_id="conv-1").turn() as turn:
        turn.record(usage=usage)
    return usage_of(spans.get_finished_spans()[-1]), failures


CHAT = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
    "completion_tokens_details": {"reasoning_tokens": 5},
}
RESPONSES = {
    "input_tokens": 100,
    "output_tokens": 20,
    "total_tokens": 120,
    "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
    "output_tokens_details": {"reasoning_tokens": 5},
}
# Anthropic's input_tokens leaves out the cache reads and writes: 30 + 60 + 10 = 100.
ANTHROPIC = {
    "input_tokens": 30,
    "output_tokens": 20,
    "cache_read_input_tokens": 60,
    "cache_creation_input_tokens": 10,
    "output_tokens_details": {"thinking_tokens": 5},
}
LANGCHAIN = {
    "input_tokens": 100,
    "output_tokens": 20,
    "total_tokens": 120,
    "input_token_details": {"cache_read": 60, "cache_creation": 10},
    "output_token_details": {"reasoning": 5},
}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (CHAT, OPENAI),
        (RESPONSES, OPENAI),
        (ANTHROPIC, WITH_WRITES),
        (LANGCHAIN, LANGCHAIN_COUNTS),
        (Model(CHAT), OPENAI),
        (Model(RESPONSES), OPENAI),
        (Model(ANTHROPIC), WITH_WRITES),
    ],
    ids=["chat", "responses", "anthropic", "langchain", "chat-object", "responses-object", "anthropic-object"],
)
def test_each_sdks_usage_maps_to_the_usage_attributes_with_its_cached_tokens(spans, usage, expected):
    assert recorded(spans, usage) == (expected, [])


def test_the_counts_a_usage_leaves_out_are_left_out(spans):
    assert recorded(spans, {"prompt_tokens": 9, "completion_tokens": 2})[0] == {INPUT: 9, OUTPUT: 2}
    assert recorded(spans, {"input_tokens": 9, "output_tokens": 2})[0] == {INPUT: 9, OUTPUT: 2}
    anthropic = {
        "input_tokens": 9,
        "output_tokens": 2,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": 0,
    }
    assert recorded(spans, anthropic)[0] == {INPUT: 9, OUTPUT: 2, WRITE: 0}


def test_our_own_shape_is_unchanged_and_wins_over_any_other_key(spans):
    ours = {"input": 1200, "output": 80, "cache_read": 3, "cache_write": 4, "reasoning": 5}
    assert recorded(spans, ours) == ({INPUT: 1200, OUTPUT: 80, READ: 3, WRITE: 4, REASONING: 5}, [])
    assert recorded(spans, {"input": 7, "prompt_tokens": 100})[0] == {INPUT: 7}


def test_a_span_takes_an_sdks_usage_too(spans):
    c, failures = client()
    session = c.session("user-1", session_id="conv-1")
    with session.turn() as turn:
        turn.start_model_call(model="m").end(usage=Model(ANTHROPIC))
    session.start_mcp_tool_call("search").end(usage=CHAT)
    assert usage_of(spans.get_finished_spans()[0]) == WITH_WRITES
    assert usage_of(spans.get_finished_spans()[-1]) == OPENAI
    assert failures == []


class Broken:
    def model_dump(self):
        raise RuntimeError("no")


@pytest.mark.parametrize(
    "usage",
    [
        {"nope": 1},
        "1200",
        42,
        object(),
        Broken(),
        Model(["not", "a", "dict"]),
        {"prompt_tokens": "100", "completion_tokens": 20},
        {"input_tokens": 100, "output_tokens": -1},
        {"input_tokens": True, "output_tokens": 2},
        {"prompt_tokens_details": {"cached_tokens": 1}},
    ],
    ids=[
        "unknown",
        "string",
        "int",
        "object",
        "dump-raises",
        "dump-not-dict",
        "str-count",
        "negative",
        "bool",
        "no-totals",
    ],
)
def test_an_unknown_or_malformed_usage_is_left_out_never_raises_and_is_reported(spans, usage):
    attributes, failures = recorded(spans, usage)
    assert attributes == {}
    assert [(failure.endpoint, failure.status, type(failure.error)) for failure in failures] == [
        ("traces", None, ValueError)
    ]
    assert str(failures[0].error).startswith("invalid usage")


def test_the_report_names_the_keys_and_never_the_values(spans):
    _, failures = recorded(spans, {"prompt_tokens": "secret-123", "completion_tokens": 2})
    assert str(failures[0].error).startswith("invalid usage, left out: keys completion_tokens, prompt_tokens")
    assert "secret-123" not in str(failures[0].error)


def test_it_is_reported_each_time_and_none_or_empty_is_not_reported(spans):
    c, failures = client()
    session = c.session("user-1", session_id="conv-1")
    for _ in range(3):
        with session.turn() as turn:
            turn.record(usage={"nope": 1})
            turn.record(usage=None)
            turn.record(usage={})
        turn.start_model_call().end(usage="x")
    assert len(failures) == 6  # each unknown usage, three turns of two: no dedup
