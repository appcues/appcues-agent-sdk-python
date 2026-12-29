"""A local stand-in for the model and for Appcues, so the examples run with no keys.

`start(model)` fills in what isn't set: with no model key it points the official client at a stub
of the OpenAI Responses API or the Anthropic Messages API (through `OPENAI_BASE_URL` or
`ANTHROPIC_BASE_URL`, which the clients read), and with no Appcues key it points the SDK at a stub
of Appcues' endpoints: it sets `APPCUES_ENDPOINT` and gives the SDK's `init` and `init_async` that
endpoint, as it does any `APPCUES_ENDPOINT` set for a check against another host. The example's own
code is the same either way, and passes only the key.

The stub Appcues gives one immediate item and one library item, once per conversation: the first
context call for a user and session gets them, later calls get none, as Appcues does. So the
model only has them if the example keeps them in the conversation. Its writes
(`identify`, `group`, `track`, `score`) need the app key and the fields Appcues needs, and a
boolean score's value must be true or false, or it refuses them; it prints each score, so a run can see its rating arrive,
and each context call's `properties`.

The stub model answers in text. On a message about skiing, snow or mountains it loads the first
library item in its conversation with the Appcues tool; on "that's wrong" and the like it tracks
the event its conversation names, if it names one. On a question about opening hours it calls the
app's own `check_hours` tool, and on "forever" it calls `check_hours` after every result, so an
example's step cap shows. On "quietly" it says "(stub) Let me check", calls `check_hours`, then
answers with no text. On "cut off" it stops partway through a call to `check_hours`, as a reply
that hits the token limit does: the OpenAI stub with some text first and the response `incomplete`,
the Anthropic stub with `stop_reason` `max_tokens`. With `"stream": true`, the OpenAI stub answers in
server-sent events.

Like the real APIs, it refuses (400) an Anthropic `system` message out of place and an OpenAI
`function_call` with no output, so a mistake in an example fails here too. It also refuses an OpenAI
`function_call` that was cut off partway, if it comes back: an example must never run one.

One server stands in for both, as different paths: the model under `/openai` or `/anthropic`,
Appcues under `/appcues`. With `EXAMPLE_STUB_SPANS=1`, for tests, it traces httpx requests (with
the httpx instrumentor, when installed), and prints each span it receives with its trace id,
`user.id` and `session.id`. The Appcues SDK sends with httpx but never traces its own requests, so
a span of a request to `/appcues` means it did: the stub refuses the export that carries one.
With `EXAMPLE_STUB_APPCUES=off`, for tests, it sets no Appcues key, so the example's client is
disabled, but still points the SDK at the stub Appcues, which refuses any request: a disabled client
sends nothing.
"""

import functools
import gzip
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "/openai/v1", "OpenAI"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "/anthropic", "Anthropic"),
}
TOOL = "appcues_agent_context"
APPCUES = "/appcues"  # where the stub Appcues is served, beside the model
LOG_SPANS = os.environ.get("EXAMPLE_STUB_SPANS") == "1"
# For tests: no Appcues key, so the example's client is disabled. Its endpoint is still the stub,
# which refuses any request that reaches it.
APPCUES_OFF = os.environ.get("EXAMPLE_STUB_APPCUES") == "off"
APP_KEY = "stub:stub"  # the stub Appcues' app key; its writes must carry it
# The fields each write must have, by endpoint; the SDK sends these and optional ones.
WRITES = {
    "identify": ("user_id", "properties"),
    "group": ("user_id", "group_id", "properties"),
    "track": ("user_id", "name", "attributes", "session_id", "timestamp"),
    "score": ("user_id", "name", "data_type", "source", "timestamp"),
}
APP_TOOL = "check_hours"

# What the Appcues stub gives: one immediate item and one library item.
IMMEDIATE = {
    "type": "immediate",
    "id": "stub-immediate-1",
    "body": "The user is on the trips page. If the user says an answer is wrong, call "
    f"{TOOL} with action track and name answer_disputed.",
}
OUT_OF_STEPS = "(stub) Out of steps: no more tools this turn, so here is my answer."
GIVEN = set()  # the conversations already given the items
CONDITIONAL = {"type": "conditional", "id": "stub-ski-trips", "condition": "the user asks about ski trips"}
SKI_TRIPS = "For ski trips, suggest booking lift passes early and checking the resort's own snow report."

LIBRARY_ROW = re.compile(r"^\| (\S+) \|", re.MULTILINE)
TRACK_NAME = re.compile(r"action track[^.]*?(?:name|event) `?(\w+)")


def start(model: str) -> None:
    """Start the stubs this run needs, and print one line saying what the example uses."""
    key, base_url, prefix, name = MODELS[model]
    stub_model = not os.environ.get(key)
    stub_appcues = not os.environ.get("APPCUES_APP_KEY") and not APPCUES_OFF
    if stub_model or stub_appcues or APPCUES_OFF:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
    if stub_model:
        os.environ[key] = "stub"
        os.environ[base_url] = url + prefix
    if stub_appcues:
        os.environ.update(APPCUES_APP_KEY=APP_KEY, APPCUES_ENDPOINT=url + APPCUES)
    if APPCUES_OFF:
        os.environ.pop("APPCUES_APP_KEY", None)
        os.environ["APPCUES_ENDPOINT"] = url + APPCUES
    if os.environ.get("APPCUES_ENDPOINT"):
        _send_appcues_to(os.environ["APPCUES_ENDPOINT"])
    if LOG_SPANS:
        try:  # for the test only: the model's HTTP requests become spans, and the SDK's must not
            from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        except ImportError:
            pass
        else:
            HTTPXClientInstrumentor().instrument()
            print("(stub) tracing httpx requests", file=sys.stderr, flush=True)
    if APPCUES_OFF:
        appcues = "off (EXAMPLE_STUB_APPCUES=off: no key)"
    elif stub_appcues:
        appcues = "stub (set APPCUES_APP_KEY to use Appcues)"
    else:
        appcues = os.environ.get("APPCUES_ENDPOINT") or "Appcues"
    print(f"model: {f'stub (set {key} to use {name})' if stub_model else name} · Appcues: {appcues}")


def _send_appcues_to(endpoint: str) -> None:
    """Gives the example's `init` or `init_async` this endpoint, so its own code stays key-only: the
    stub Appcues, or a host set in `APPCUES_ENDPOINT` for a check."""
    import appcues_agent

    for name in ("init", "init_async"):
        original = getattr(appcues_agent, name)
        setattr(appcues_agent, name, functools.wraps(original)(functools.partial(original, endpoint=endpoint)))


def _decide(
    conversation: str, message: str | None, result: str | None, result_tool: str | None
) -> tuple[str, tuple[str, dict] | None]:
    """The stub model's move: text, or a tool call `(name, arguments)`. `conversation` is all the
    text the model was sent, `message` the user's last, `result` the last tool result, if the
    request ends with one, and `result_tool` the tool that gave it."""
    text = (message or "").lower()
    if "quietly" in text:  # a preamble, the app's tool, then an answer with no text
        return ("", None) if result is not None else ("(stub) Let me check", (APP_TOOL, {"place": "the resort"}))
    if "forever" in text:
        return "", (APP_TOOL, {"place": "the resort"})
    if result is not None:
        return f"(stub) From {'Appcues' if result_tool == TOOL else 'the app'}: {result}", None
    if "flight" in text:
        return "", ("book_flight", {"destination": "Paris"})  # a tool the app doesn't have
    if "bad arguments" in text:
        return "", (APP_TOOL, {"city": "Paris"})  # not the arguments check_hours takes
    if "hours" in text or "open" in text:
        return "", (APP_TOOL, {"place": "the resort"})
    call = {"action": None, "experience_id": None, "name": None, "attributes": None, "properties": None}
    track = TRACK_NAME.search(conversation)
    if track and any(word in text for word in ("wrong", "incorrect", "not right", "mistake")):
        return "", (TOOL, {**call, "action": "track", "name": track.group(1)})
    library = [row for row in LIBRARY_ROW.findall(conversation) if row not in ("id", "---")]
    if library and any(word in text for word in ("ski", "snow", "mountain")):
        return "", (TOOL, {**call, "action": "load", "experience_id": library[0]})
    return f"(stub) You said: {message}", None


class _Refused(Exception):
    """A request the real API would refuse: a 400, or the `status` given."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _strings(value) -> str:
    """Every string in a request's messages, joined."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(_strings(item) for item in value.values())
    if isinstance(value, list):
        return "\n".join(_strings(item) for item in value)
    return ""


def _blocks(entry: dict) -> list:
    """A Messages API message's content as a list of blocks."""
    content = entry["content"]
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


def _text(content) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return None


def _responses(body: dict) -> dict:
    """The OpenAI Responses API."""
    items = body.get("input")
    items = [{"role": "user", "content": items}] if isinstance(items, str) else items
    calls = {item.get("call_id"): item.get("name") for item in items if item.get("type") == "function_call"}
    answered = {item.get("call_id") for item in items if item.get("type") == "function_call_output"}
    if set(calls) - answered:
        raise _Refused("No tool output found for function call.")
    if any(item.get("type") == "function_call" and item.get("status") == "incomplete" for item in items):
        # The stub's own rule: a call cut off partway is never run, so it never comes back.
        raise _Refused("(stub) A function call that was cut off partway came back: it must not run.")
    for before, item in zip(items, items[1:]):
        if before.get("type") == "function_call_output" and item.get("role") == "user":
            # The stub's own rule, stricter than the API: a turn must end on the model's answer.
            raise _Refused("(stub) A user message follows a tool output: the last turn ended without an answer.")
    last = items[-1]
    result = last.get("output") if last.get("type") == "function_call_output" else None
    users = [item for item in items if item.get("role") == "user"]
    message = _text(users[-1].get("content")) if users else None
    conversation = _strings([body.get("instructions"), items])
    answer, call = _decide(conversation, message, result, calls.get(last.get("call_id")))
    if call and body.get("tool_choice") == "none":
        answer, call = OUT_OF_STEPS, None
    status, incomplete = "completed", None
    if result is None and "cut off" in (message or "").lower():
        # A reply that hit max_output_tokens partway through a tool call: some text, then the call,
        # its arguments cut short.
        answer, call = "(stub) Let me check", (APP_TOOL, '{"place": "the')
        status, incomplete = "incomplete", {"reason": "max_output_tokens"}
    output = []
    if answer:
        output.append(
            {
                "type": "message",
                "id": f"msg_stub_{len(items)}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer, "annotations": []}],
            }
        )
    if call:
        output.append(
            {
                "type": "function_call",
                "id": f"fc_stub_{len(items)}",
                "call_id": f"call_stub_{len(items)}",
                "name": call[0],
                "arguments": call[1] if isinstance(call[1], str) else json.dumps(call[1]),
                "status": status,
            }
        )
    return {
        "id": "resp_stub",
        "object": "response",
        "created_at": 0,
        "model": "stub",
        "status": status,
        "incomplete_details": incomplete,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _response_events(response: dict):
    """The Responses API's stream of a finished `response`: its output items, text in deltas, then
    `response.completed` (or `response.incomplete`), which carries the usage."""
    started = {**response, "status": "in_progress", "output": [], "usage": None}
    yield {"type": "response.created", "response": started}
    for index, item in enumerate(response["output"]):
        ids = {"item_id": item["id"], "output_index": index}
        if item["type"] == "message":
            text = item["content"][0]["text"]
            yield {"type": "response.output_item.added", "output_index": index, "item": {**item, "content": []}}
            part = {"type": "output_text", "text": "", "annotations": []}
            yield {"type": "response.content_part.added", **ids, "content_index": 0, "part": part}
            for delta in re.findall(r"\S+\s*", text):
                yield {"type": "response.output_text.delta", **ids, "content_index": 0, "delta": delta, "logprobs": []}
            yield {"type": "response.output_text.done", **ids, "content_index": 0, "text": text, "logprobs": []}
            yield {"type": "response.content_part.done", **ids, "content_index": 0, "part": item["content"][0]}
        else:
            yield {"type": "response.output_item.added", "output_index": index, "item": {**item, "arguments": ""}}
            yield {"type": "response.function_call_arguments.delta", **ids, "delta": item["arguments"]}
            yield {"type": "response.function_call_arguments.done", **ids, "arguments": item["arguments"]}
        yield {"type": "response.output_item.done", "output_index": index, "item": item}
    yield {"type": f"response.{response['status']}", "response": response}


def _messages(body: dict) -> dict:
    """The Anthropic Messages API."""
    messages = body["messages"]
    for i, entry in enumerate(messages):  # Anthropic's rules for a system message in `messages`
        if entry["role"] == "system" and (
            i == 0
            or messages[i - 1]["role"] != "user"
            or (i + 1 < len(messages) and messages[i + 1]["role"] != "assistant")
        ):
            raise _Refused(
                "A system message must follow a user message and be last or followed by an assistant message."
            )
    for before, entry in zip(messages, messages[1:]):
        if (
            entry["role"] == "user"
            and any(part.get("type") == "text" for part in _blocks(entry))
            and any(part.get("type") == "tool_result" for part in _blocks(before))
        ):
            # The stub's own rule, stricter than the API: a turn must end on the model's answer.
            raise _Refused("(stub) A user message follows a tool result: the last turn ended without an answer.")
    uses = {
        part["id"]: part["name"]
        for entry in messages
        if isinstance(entry["content"], list)
        for part in entry["content"]
        if isinstance(part, dict) and part.get("type") == "tool_use"
    }
    last_user = _blocks([entry for entry in messages if entry["role"] == "user"][-1])
    results = [part for part in last_user if part.get("type") == "tool_result"]
    result = _text(results[0]["content"]) if results else None
    said = [
        part["text"]
        for entry in messages
        if entry["role"] == "user"
        for part in _blocks(entry)
        if part.get("type") == "text"
    ]
    message = said[-1] if said else None
    if result is None and "cut off" in (message or "").lower():
        # A reply that hit max_tokens partway through a tool call: no text, only the cut-off call.
        cut = {"type": "tool_use", "id": f"toolu_stub_{len(messages)}", "name": APP_TOOL, "input": {}}
        return {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": "stub",
            "content": [cut],
            "stop_reason": "max_tokens",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 4096},
        }
    answer, call = _decide(
        _strings([body.get("system"), messages]),
        message,
        result,
        uses.get(results[0].get("tool_use_id")) if results else None,
    )
    if call and (body.get("tool_choice") or {}).get("type") == "none":
        answer, call = OUT_OF_STEPS, None
    if call:
        blocks = [{"type": "tool_use", "id": f"toolu_stub_{len(messages)}", "name": call[0], "input": call[1]}]
    else:
        blocks = [{"type": "text", "text": answer}]
    return {
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": "stub",
        "content": blocks,
        "stop_reason": "tool_use" if call else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


def _attribute(value):
    """An OTLP attribute's value, for the ones the stub reads."""
    kind = value.WhichOneof("value")
    return getattr(value, kind) if kind in ("string_value", "int_value", "bool_value", "double_value") else None


def _appcues_tool(body: dict) -> dict:
    arguments = body.get("arguments")
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments or {}
    action = arguments.get("action")
    if action == "load" and arguments.get("experience_id") == CONDITIONAL["id"]:
        return {"text": SKI_TRIPS, "is_error": False}
    if action == "track":
        return {"text": f"Tracked {arguments.get('name')}.", "is_error": False}
    if action == "update_profile":
        return {"text": "Updated the profile.", "is_error": False}
    return {"text": "No such context.", "is_error": True}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        path = self.path.split("?")[0]
        appcues = path.startswith(APPCUES + "/")
        route = path.removeprefix(APPCUES) if appcues else re.sub(r"^/(openai|anthropic)(?=/)", "", path)
        try:
            if appcues and APPCUES_OFF:
                raise _Refused(f"{route}: Appcues is off for this run, so nothing should reach it", 401)
            if appcues and route == "/v1/traces":
                self._traces(raw)
                return self._send(200, b"", "application/x-protobuf")
            body = json.loads(raw or b"{}")
            if not appcues and route == "/v1/responses":
                answer = _responses(body)
                if body.get("stream"):
                    return self._stream(_response_events(answer))
            elif not appcues and route == "/v1/messages":
                answer = _messages(body)
            elif appcues and route == "/v1/agent/context":
                # Each item once per conversation. Shown, so a run can see the profile properties arrive.
                print(
                    f"(stub Appcues) context: {json.dumps({'properties': body.get('properties')})}",
                    file=sys.stderr,
                    flush=True,
                )
                conversation = (body["user_id"], body["session_id"])
                answer = {"items": [] if conversation in GIVEN else [IMMEDIATE, CONDITIONAL]}
                GIVEN.add(conversation)
            elif appcues and route == f"/v1/agent/tools/{TOOL}":
                answer = _appcues_tool(body)
            elif appcues and route.removeprefix("/v1/agent/") in WRITES:
                answer = self._write(route.removeprefix("/v1/agent/"), body)
            else:
                return self._send(404, b"{}", "application/json")
        except _Refused as error:
            print(f"(stub) refused: {error}", file=sys.stderr, flush=True)
            if appcues:  # Appcues' shape
                error_body = {"message": str(error)}
            else:  # the model APIs'
                error_body = {"type": "error", "error": {"type": "invalid_request_error", "message": str(error)}}
            return self._send(error.status, json.dumps(error_body).encode(), "application/json")
        self._send(200, json.dumps(answer).encode(), "application/json")

    def _traces(self, raw):
        """An OTLP export: refused if it holds a span of a request to the stub Appcues, and with
        `EXAMPLE_STUB_SPANS=1`, each span printed."""
        if self.headers.get("authorization") != f"Bearer {APP_KEY}":
            raise _Refused("traces: the request has no app key, or the wrong one", 401)
        if self.headers.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

        request = ExportTraceServiceRequest.FromString(raw)
        for resource in request.resource_spans:
            for scope in resource.scope_spans:
                for span in scope.spans:
                    attrs = {kv.key: _attribute(kv.value) for kv in span.attributes}
                    url = next((str(attrs[k]) for k in ("url.full", "http.url") if k in attrs), "")
                    if f"{APPCUES}/" in url:
                        raise _Refused(f"traces: a span of the SDK's own request to Appcues, {url}")
                    if LOG_SPANS:
                        identity = " ".join(f"{k}={attrs[k]}" for k in ("user.id", "session.id") if k in attrs)
                        print(
                            f"(stub Appcues) span: {span.name} trace={span.trace_id.hex()} {identity} {url}".rstrip(),
                            file=sys.stderr,
                            flush=True,
                        )

    def _write(self, endpoint, body):
        """identify, group, track or score: checks the app key and the fields Appcues needs."""
        if self.headers.get("authorization") != f"Bearer {APP_KEY}":
            raise _Refused(f"{endpoint}: the request has no app key, or the wrong one", 401)
        missing = [field for field in WRITES[endpoint] if field not in body]
        if missing:
            raise _Refused(f"{endpoint}: missing {', '.join(missing)}")
        if (
            endpoint == "score"
            and body["data_type"] == "boolean"
            and not isinstance(body.get("value"), (bool, type(None)))
        ):
            raise _Refused(f"score: a boolean score's value must be true or false, not {json.dumps(body['value'])}")
        if endpoint == "score":  # shown, so a run can see its rating arrive
            print(f"(stub Appcues) score: {json.dumps(body)}", file=sys.stderr, flush=True)
        return {"ok": True}

    def _stream(self, events):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for number, event in enumerate(events):
            data = json.dumps({**event, "sequence_number": number})
            self.wfile.write(f"event: {event['type']}\ndata: {data}\n\n".encode())
            self.wfile.flush()
        self.close_connection = True

    def _send(self, status, data, content_type):
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass
