"""Shared conformance cases (conformance/cases/*.json): the same calls must send the same
requests, return the same results and end the same spans in every Appcues agent SDK. See
conformance/README.md for the format. Every case runs with `init` and with `init_async`."""

import asyncio
import hashlib
import json
import pathlib
import re
from unittest import mock

import httpx
import pytest
from conftest import EXPORTER, _provider
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from appcues_agent import _tracing, init, init_async
from appcues_agent._version import SCOPE_NAME, SDK_NAME, SDK_VERSION

HOST = "http://api.test"
CASES = pathlib.Path(__file__).parent.parent / "conformance" / "cases"

VOLATILE = {
    "timestamp": "<time>",
    "user-agent": "<sdk>",
}
# A changing value becomes its placeholder only when it is well formed, so a wrong one still fails.
VALID = {
    # Integer Unix milliseconds, never a float.
    "timestamp": lambda v: type(v) is int and v > 1_000_000_000_000,
    "user-agent": lambda v: v == f"{SDK_NAME}/{SDK_VERSION}",
}
# A context call's id: a version 4 UUID, in lowercase.
REQUEST_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
ID_KEYS = {
    "trace_id",
    "span_id",
    "parent_span_id",
    "traceId",
    "spanId",
    "sessionId",
    "session.id",
    "gen_ai.conversation.id",
    "mcp.session.id",
}
LONG_BYTES = 1024
# The headers the SDK sets; httpx adds its transport ones (host, accept, content-length).
RECORDED_HEADERS = {"authorization", "content-type", "user-agent"}
DEFAULT_RESPONSES = {
    "context": {"status": 200, "body": {"items": []}},
    "tool": {"status": 200, "body": {"text": "ok", "is_error": False}},
    **{write: {"status": 200, "body": {"ok": True}} for write in ("identify", "group", "track", "score")},
}


class TurnError(Exception):
    pass


def expand(value):
    """Expand the input macros: `$repeat`, `$keys`, `$messages`."""
    if isinstance(value, list):
        return [expand(inner) for inner in value]
    if isinstance(value, dict):
        if "$repeat" in value:
            text, count = value["$repeat"]
            return text * count
        if "$keys" in value:
            n = value["$keys"]
            return {f"k{n - 1 - i:02d}": n - 1 - i for i in range(n)}
        if "$messages" in value:
            n, content = value["$messages"]
            text = expand(content)
            return [{"role": "assistant" if i % 2 else "user", "content": f"{i}: {text}"} for i in range(n)]
        return {key: expand(inner) for key, inner in value.items()}
    return value


def known_ids(steps, responses):
    """The ids the case gives, which stay as they are: a step's ids and traceparent, and a scripted
    response's trace id."""
    keys = ("trace_id", "session_id", "span_id", "call_id", "traceparent")
    ids = {step[key] for step in steps for key in keys if isinstance(step.get(key), str)}
    for script in responses.values():
        for response in script:
            body = response.get("body")
            if isinstance(body, dict) and isinstance(body.get("trace_id"), str):
                ids.add(body["trace_id"])
    return ids


def normalizer(known):
    """Keys are walked in sorted order so generated ids get the same `<id:N>` in every language."""
    symbols = {}
    request_ids = {}

    def symbol(value):
        if value in known:
            return value
        return symbols.setdefault(value, f"<id:{len(symbols) + 1}>")

    def walk(value, key):
        if key in VOLATILE and value is not None:
            # An invalid value is marked, so even a literal "<sdk>" can't match its placeholder.
            return VOLATILE[key] if VALID[key](value) else {"$invalid": value}
        if key == "request_id" and REQUEST_ID.fullmatch(value):
            return request_ids.setdefault(value, f"<request_id:{len(request_ids) + 1}>")
        if key in ID_KEYS and isinstance(value, str):
            return symbol(value)
        if key == "traceparent" and isinstance(value, str) and value not in known:
            # The flags byte of a traceparent the SDK makes comes from each language's OpenTelemetry
            # SDK (Python's sets the random trace id flag), not from the Appcues SDK.
            version, trace_id, span_id, _flags = value.split("-")
            return "-".join([version, symbol(trace_id), symbol(span_id), "<flags>"])
        if key == "arguments" and isinstance(value, str):
            # A tool call's string arguments go to Appcues as the model gave them: compared
            # verbatim, so an SDK that re-encodes them fails.
            return value
        if isinstance(value, (list, tuple)):
            return [walk(inner, None) for inner in value]
        if isinstance(value, dict):
            return {inner: walk(value[inner], inner) for inner in sorted(value)}
        if isinstance(value, str):
            if value.startswith(("{", "[")):
                try:
                    return {"$json": walk(json.loads(value), None)}
                except ValueError:
                    pass
            data = value.encode("utf-8")
            if len(data) > LONG_BYTES:
                return {"$bytes": len(data), "$sha256": hashlib.sha256(data).hexdigest()}
        return value

    return lambda value: walk(value, None)


def span_record(span):
    status = {"code": span.status.status_code.name}
    if span.status.description:
        status["message"] = span.status.description
    scope = span.instrumentation_scope.name
    return {
        "name": span.name,
        "kind": span.kind.name,
        "scope": "<sdk>" if scope == SCOPE_NAME else scope,
        "trace_id": f"{span.context.trace_id:032x}",
        "span_id": f"{span.context.span_id:016x}",
        "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
        "status": status,
        "attributes": dict(span.attributes),
    }


def first_difference(actual, expected, path=()):
    """The path (a tuple of keys and indexes) of the first difference, telling booleans from
    numbers. None when equal."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return None if type(actual) is type(expected) and actual == expected else path
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return None if actual == expected else path
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in actual or key not in expected:
                return (*path, key)
            found = first_difference(actual[key], expected[key], (*path, key))
            if found is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for index, (a, e) in enumerate(zip(actual, expected)):
            found = first_difference(a, e, (*path, index))
            if found is not None:
                return found
        return None if len(actual) == len(expected) else (*path, f"length {len(actual)} != {len(expected)}")
    return None if actual == expected else path


def at(value, path):
    for part in path:
        if isinstance(value, list) and isinstance(part, int) and part < len(value):
            value = value[part]
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return "<missing>"
    return value


class FakeHttp:
    """The injected transport: records every request and answers from the case's script."""

    def __init__(self, responses):
        self.scripts = {name: list(responses.get(name, [])) for name in DEFAULT_RESPONSES}
        self.sent = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        path = str(request.url)[len(HOST) :]
        endpoint = "tool" if path == "/v1/agent/tools/appcues_agent_context" else path.rsplit("/", 1)[-1]
        kept = {name.lower(): value for name, value in request.headers.items() if name.lower() in RECORDED_HEADERS}
        self.sent.append({"endpoint": endpoint, "path": path, "headers": kept, "body": json.loads(request.content)})
        script = self.scripts[endpoint]
        response = script.pop(0) if script else DEFAULT_RESPONSES[endpoint]
        if response.get("timeout"):
            raise httpx.ReadTimeout("timed out", request=request)
        if response.get("connection_error"):
            raise httpx.ConnectError("refused", request=request)
        if "raw" in response:
            return httpx.Response(response["status"], text=response["raw"])
        return httpx.Response(response["status"], json=response["body"])


class CaseProcessor(SpanProcessor):
    """On the global provider for the whole run: passes spans to the case's Appcues processor in a
    case with `export: true`, and to nothing otherwise. A provider can't drop a processor, so the
    client's processor is swapped in here instead of added."""

    def __init__(self):
        self.target = None

    def on_start(self, span, parent_context=None):
        if self.target is not None:
            self.target.on_start(span, parent_context)

    def on_end(self, span):
        if self.target is not None:
            self.target.on_end(span)


CASE_PROCESSOR = CaseProcessor()
_provider.add_span_processor(CASE_PROCESSOR)


def provider_usage(step):
    """A provider's usage object, passed as `usage` with its keys untouched."""
    return {"usage": step["provider_usage"]} if "provider_usage" in step else {}


def export_filter(name):
    """The case's `export_filter`, as the processor's `should_export_span` option."""
    if name is None:
        return {}

    def only_turns(span):
        attributes = span.attributes or {}
        return "session.id" in attributes and "gen_ai.operation.name" in attributes

    def throws(span):
        raise RuntimeError("export filter failed")

    filters = {"only_turns": only_turns, "throws": throws}
    if name not in filters:
        raise ValueError(f"unknown export_filter {name}")
    return {"should_export_span": filters[name]}


async def run(case, use_async):
    EXPORTER.clear()
    steps = expand(case["steps"])
    responses = expand(case.get("responses", {}))
    http = FakeHttp(responses)
    errors = []
    options = {
        "endpoint": HOST,
        "http": http.transport,
        "on_error": lambda failure: errors.append({"endpoint": failure.endpoint, "status": failure.status}),
    }
    if "app_key" in case["client"]:
        options["app_key"] = case["client"]["app_key"]
    if "enabled" in case["client"]:
        options["enabled"] = case["client"]["enabled"]
    client = (init_async if use_async else init)(**options)
    exported = InMemorySpanExporter()
    if case.get("export"):
        # The client's own processor, exporting to memory instead of /v1/traces.
        with mock.patch.object(_tracing, "TraceExporter", lambda url, key, report: exported):
            CASE_PROCESSOR.target = client.span_processor(**export_filter(case.get("export_filter")))

    async def flushed():
        # Writes go in the background: wait for each, so requests are recorded in call order.
        if use_async:
            await client.flush()
        else:
            client.flush()

    session = None
    named = {}

    async def run_step(step):
        nonlocal session
        call = step["call"]
        if call == "session":
            session = client.session(step["user_id"], session_id=step["session_id"], group_id=step.get("group_id"))
        elif call == "identify":
            client.identify(step["user_id"], step.get("properties", {}))
            await flushed()
        elif call == "client_track":
            client.track(step["user_id"], step["name"], step.get("properties", {}), group_id=step.get("group_id"))
            await flushed()
        elif call == "group":
            client.group(step["user_id"], step["group_id"], step.get("properties", {}))
            await flushed()
        elif call == "track":
            session.track(step["name"], step.get("properties", {}))
            await flushed()
        elif call == "score":
            keys = ("trace_id", "span_id", "value", "label", "data_type", "source", "scorer", "comment", "retract")
            session.score(step["name"], **{key: step[key] for key in keys if key in step})
            await flushed()
        elif call == "context":
            out = session.context(
                url=step.get("url"),
                properties=step.get("properties"),
                traceparent=step.get("traceparent"),
            )
            out = await out if use_async else out
            return {
                "immediate": [{"id": item.id, "body": item.body} for item in out.immediate],
                "conditional": [{"id": item.id, "condition": item.condition} for item in out.conditional],
                "text": out.text,
                "trace_id": out.trace_id,
            }
        elif call == "handle_tool_call":
            out = session.handle_tool_call(
                step.get("arguments"), attributes=step.get("attributes"), traceparent=step.get("traceparent")
            )
            out = await out if use_async else out
            return {"text": out.text, "is_error": out.is_error}
        elif call == "record":
            named[step["turn"]].record(
                **{
                    key: step[key]
                    for key in ("input", "output", "model", "provider", "usage", "cost", "tools", "metadata")
                    if key in step
                },
                **provider_usage(step),
            )
        elif call == "start_model_call":
            named[step["as"]] = named[step["turn"]].start_model_call(
                model=step.get("model"),
                provider=step.get("provider"),
                input=step.get("input"),
                metadata=step.get("metadata"),
                parent=named.get(step.get("parent")),
            )
        elif call == "start_tool_call":
            named[step["as"]] = named[step["turn"]].start_tool_call(
                step["name"],
                call_id=step.get("call_id"),
                arguments=step.get("arguments"),
                metadata=step.get("metadata"),
                parent=named.get(step.get("parent")),
            )
        elif call == "end_span":
            named[step["span"]].end(
                **{key: step[key] for key in ("result", "output", "usage", "cost", "metadata") if key in step},
                **provider_usage(step),
            )
        elif call == "fail_span":
            named[step["span"]].fail(step["error"])
        elif call == "start_mcp_tool_call":
            keys = ("client_name", "client_version", "protocol_version", "arguments", "metadata")
            named[step["as"]] = session.start_mcp_tool_call(
                step.get("tool"), **{key: step[key] for key in keys if key in step}
            )
        elif call == "start_app_span":
            named[step["as"]] = trace.get_tracer("app").start_span(step["name"], attributes=step.get("attributes"))
        elif call == "fail_turn":
            raise TurnError(step["error"])
        else:
            raise ValueError(f"unknown call {call}")
        return None

    results = []
    index = 0
    while index < len(steps):
        step = steps[index]
        index += 1
        if step["call"] != "with_turn":
            results.append(await run_step(step))
            continue
        # The steps that follow with `turn` set to this turn's name run inside it.
        inner = []
        while index < len(steps) and steps[index].get("turn") == step["as"]:
            inner.append(steps[index])
            index += 1
        results.append(None)
        scope = session.turn(input=step.get("input"), metadata=step.get("metadata"))
        try:
            if use_async:
                async with scope as turn:
                    named[step["as"]] = turn
                    for inner_step in inner:
                        results.append(await run_step(inner_step))
            else:
                with scope as turn:
                    named[step["as"]] = turn
                    for inner_step in inner:
                        results.append(await run_step(inner_step))
        except TurnError:
            results.append(None)

    await flushed()
    CASE_PROCESSOR.target = None
    spans = [span_record(span) for span in EXPORTER.get_finished_spans()]
    normalize = normalizer(known_ids(steps, responses))
    actual = {"errors": errors, "requests": http.sent, "results": results, "spans": spans}
    if case.get("export"):
        actual["exported"] = [span.name for span in exported.get_finished_spans()]
    return normalize(actual)


@pytest.mark.parametrize("use_async", [False, True], ids=["init", "init_async"])
@pytest.mark.parametrize("path", sorted(CASES.glob("*.json")), ids=lambda path: path.stem)
def test_case(path, use_async):
    case = json.loads(path.read_text())
    actual = asyncio.run(run(case, use_async))
    difference = first_difference(actual, case["expected"])
    if difference is not None:
        pytest.fail(
            f"{path.name}: first difference at {difference}\n"
            f"  actual:   {json.dumps(at(actual, difference), ensure_ascii=False)[:600]}\n"
            f"  expected: {json.dumps(at(case['expected'], difference), ensure_ascii=False)[:600]}"
        )


def test_the_normalizer_never_lets_an_invalid_changing_value_match_its_placeholder():
    normalize = normalizer(set())
    for key, placeholder in VOLATILE.items():
        assert normalize({key: placeholder}) == {key: {"$invalid": placeholder}}
    assert normalize({"user-agent": f"{SDK_NAME}/{SDK_VERSION}", "timestamp": 1764800000000}) == {
        "user-agent": "<sdk>",
        "timestamp": "<time>",
    }
