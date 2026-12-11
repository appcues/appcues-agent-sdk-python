from __future__ import annotations

import asyncio
import collections
import functools
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypedDict, TypeVar

from opentelemetry import context, trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from appcues_agent._version import SCOPE_NAME, SDK_VERSION


class Usage(TypedDict, total=False):
    """Token counts: `input` includes the cache tokens and `output` the reasoning tokens."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    reasoning: int


class _ModelDump(Protocol):
    """A pydantic model, as the `openai` and `anthropic` SDKs return."""

    def model_dump(self) -> dict[str, Any]: ...


# What `usage` takes: the SDK's own shape (`Usage`), or the usage a model SDK returned, as a dict
# or as the SDK's object: OpenAI Chat Completions (`prompt_tokens`, `completion_tokens`), OpenAI
# Responses and LangChain's `usage_metadata` (`input_tokens`, `output_tokens`), and Anthropic
# Messages (`input_tokens`, `output_tokens` and its `cache_*_input_tokens`).
UsageLike = Usage | Mapping[str, object] | _ModelDump
# Tells `on_error` of a part the SDK left out, each time, naming its kind ("usage", "metadata",
# "tools").
Report = Callable[[str, Exception], None]

_T = TypeVar("_T")

# The widest integer an OTLP attribute holds; a bigger one would fail its whole export.
_MAX_INT = 2**63 - 1


def _safely(report: Report, part: str, convert: Callable[[], _T]) -> _T | None:
    """`convert()`, or None when it raises (a value nested too deep, a number too big, a raising
    `__repr__` or `__str__`): the value is left out and reported, never raised into the turn."""
    try:
        return convert()
    except Exception as error:
        report("value", ValueError(f"{part} left out: {type(error).__name__}"))
        return None


# The app a span belongs to, as a value in the OpenTelemetry context (never a span attribute or
# tracestate). A turn puts it in the context it makes active, so every span started inside the
# turn inherits it; each Appcues processor keeps only the spans of its own app.
_APP = context.create_key("appcues_agent.app")


# The turn a span belongs to, beside its app: marked ended when the turn ends, so a context left
# holding a turn after it ended (a streamed reply abandoned at a `yield`) sends nothing more as
# part of it, however deep the spans started in it. A model call's tool spans, started after the
# model call ended but inside the turn, still belong to it.
_TURN = context.create_key("appcues_agent.turn")


class TurnState:
    """Whether a turn has ended, shared by every context that carries the turn, with the session it
    belongs to (`owner`) and its trace id (None when it isn't recording), for `session.track`."""

    __slots__ = ("ended", "lock", "owner", "trace_id")

    def __init__(self, owner: tuple[str, str, str] | None = None) -> None:
        self.ended = False
        self.lock = threading.Lock()
        self.owner = owner
        self.trace_id: str | None = None


def with_app(app_id: str, ctx: context.Context | None = None, turn: TurnState | None = None) -> context.Context:
    """`ctx` (the current context when None) with `app_id` as the app its spans belong to, and
    `turn` as their turn (None outside a turn, as for an MCP tool call)."""
    return context.set_value(_TURN, turn, context.set_value(_APP, app_id, ctx))


def app_of(ctx: context.Context | None) -> object:
    """The app id `ctx` (the current context when None) carries, or None outside any turn."""
    return context.get_value(_APP, ctx)


def turn_trace_id(owner: tuple[str, str, str]) -> str | None:
    """The trace id of the turn active in the current context, when it is `owner`'s (app, user and
    session) and hasn't ended; None otherwise, and with tracing off."""
    turn = context.get_value(_TURN)
    if isinstance(turn, TurnState) and not turn.ended and turn.owner == owner:
        return turn.trace_id
    return None


def start_span(
    name: str,
    kind: SpanKind,
    attrs: dict,
    app_id: str,
    parent: trace.Span | None = None,
    turn: TurnState | None = None,
) -> trace.Span:
    """Start a span of app `app_id` with the SDK's tracer, from the global provider (the app's, or
    the one `start_tracing` registered), as a child of `parent`, else of the active span. None and
    empty values are left out."""
    tracer = trace.get_tracer(SCOPE_NAME, SDK_VERSION)
    ctx = trace.set_span_in_context(parent) if parent is not None else None
    return tracer.start_span(name, with_app(app_id, ctx, turn), kind=kind, attributes=_attributes(attrs))


def fail_span(span: trace.Span, error: object) -> None:
    """Mark `span` failed: status `ERROR` with the error's message, and `error.type`."""
    is_error = isinstance(error, BaseException)
    message = str(error) if is_error else error
    span.set_attribute("error.type", type(error).__name__ if is_error else "_OTHER")
    text = message if message is None or isinstance(message, str) else _to_text(message)
    span.set_status(Status(StatusCode.ERROR, text))


def identity_attrs(user_id: str, session_id: str) -> dict:
    return {"user.id": user_id, "session.id": session_id}


def tool_call_attrs(name: str | None, arguments: object, metadata: dict | None, report: Report) -> dict:
    attrs: dict = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}
    _put_payload(attrs, "gen_ai.tool.call.arguments", arguments, report)
    _put_metadata(attrs, metadata, report)
    return attrs


def _ids(span: trace.Span) -> tuple[str | None, str | None, str | None]:
    """The span's trace and span ids in hex and its W3C traceparent (with its real flags), or None
    when it isn't recording (no provider), so a score never attaches to an all-zero id."""
    if not span.is_recording():
        return None, None, None
    span_context = span.get_span_context()
    trace_id, span_id = trace.format_trace_id(span_context.trace_id), trace.format_span_id(span_context.span_id)
    return trace_id, span_id, f"00-{trace_id}-{span_id}-{span_context.trace_flags:02x}"


class Turn:
    """One chat turn: an `invoke_agent` span. `session.turn()` starts it and ends it around a
    block, where model calls, tool calls and framework spans started inside are its children.
    `session.start_turn()` starts it without touching the active context: start its children with
    `start_model_call` and `start_tool_call`, and end it with `end()` or `fail()`, from any
    function, thread or task. The first `end()` or `fail()` ends it; a later one does nothing.

    `trace_id` (32 hex characters) and `span_id` (16) are the turn span's, for `session.score`,
    and `traceparent` its W3C header, to pass on where the active span doesn't reach; None when it
    isn't recording (no tracer provider)."""

    def __init__(self, span: trace.Span, identity: dict, app_id: str, report: Report, state: TurnState) -> None:
        self._span = span
        self._state = state
        self._identity = identity
        self._app_id = app_id
        self._report = report
        self._disabled = False  # a disabled client's turn: no span at all
        self.trace_id, self.span_id, self.traceparent = _ids(span)

    def record(
        self,
        *,
        input: object = None,
        output: object = None,
        model: str | None = None,
        provider: str | None = None,
        usage: UsageLike | None = None,
        cost: float | None = None,
        tools: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        """Set the turn's messages and totals. Any part may be left out; a later call overrides the
        keys it sets. `usage` is the usage your model SDK returned (OpenAI, Anthropic, LangChain), as
        it came, or `{"input": n, "output": n}` with optional `cache_read`, `cache_write` and
        `reasoning`; `cost` (USD) is for the whole turn, `tools` the names of the tools it used.
        Values are sent as given."""
        if self._disabled:
            return  # a disabled client's turn looks at nothing, so reports nothing
        attrs: dict = {}
        for role, text in (("user", input), ("assistant", output)):
            if text is not None:
                attrs[_MESSAGE_KEYS[role]] = _safely(self._report, role, functools.partial(_message, role, text))
        attrs["gen_ai.request.model"] = model
        attrs["gen_ai.provider.name"] = provider
        _put_usage(attrs, usage, cost, self._report)
        attrs["toolsUsed"] = _tools(tools, self._report)
        _put_metadata(attrs, metadata, self._report)
        self._span.set_attributes(_attributes(attrs))

    def end(
        self,
        *,
        output: object = None,
        model: str | None = None,
        provider: str | None = None,
        usage: UsageLike | None = None,
        cost: float | None = None,
        tools: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        """End the turn, status OK, setting what is given as `record` does. Ending or failing it
        again does nothing. Never raises."""

        def finish() -> None:
            self.record(
                output=output, model=model, provider=provider, usage=usage, cost=cost, tools=tools, metadata=metadata
            )
            self._span.set_status(Status(StatusCode.OK))

        self._close(finish)

    def fail(self, error: object) -> None:
        """End the turn as failed (status `ERROR`). `error` is an exception or a message string.
        Ending or failing it again does nothing. Never raises."""
        self._close(lambda: fail_span(self._span, error))

    def _close(self, set_status: Callable[[], None] | None) -> None:
        """End the span once: mark the turn ended (`track` stops picking up its trace id), set its
        status, end it."""
        with self._state.lock:  # check and claim at once: a turn may be ended from any thread
            if self._state.ended:
                return
            self._state.ended = True
        try:
            if set_status is not None:
                set_status()
        except Exception:
            pass
        try:
            self._span.end()  # even when an attribute failed, so the span is exported
        except Exception:
            pass

    def start_model_call(
        self,
        *,
        model: str | None = None,
        provider: str | None = None,
        input: object = None,
        metadata: dict | None = None,
        parent: Span | Turn | None = None,
    ) -> Span:
        """Start a model call span (`chat`, kind `CLIENT`). `input` is what the model was sent."""
        if self._disabled:
            return disabled_span(self._report)
        attrs: dict = {"gen_ai.operation.name": "chat", "gen_ai.request.model": model, "gen_ai.provider.name": provider}
        _put_payload(attrs, "gen_ai.input.messages", input, self._report)
        _put_metadata(attrs, metadata, self._report)
        name = f"chat {model}" if model else "chat"
        return Span(
            start_span(
                name, SpanKind.CLIENT, {**attrs, **self._identity}, self._app_id, self._parent(parent), self._state
            ),
            attrs,
            self._report,
        )

    def start_tool_call(
        self,
        name: str,
        *,
        call_id: str | None = None,
        arguments: object = None,
        metadata: dict | None = None,
        parent: Span | Turn | None = None,
    ) -> Span:
        """Start a tool call span (`execute_tool <name>`). A name that isn't a non-empty string
        (the model's output, so not raised) is reported and the span is named `execute_tool`."""
        if self._disabled:
            return disabled_span(self._report)
        tool: str | None = name if isinstance(name, str) and name else None
        if tool is None:
            self._report(
                "tool_name",
                ValueError(
                    f"a tool call's name must be a non-empty string (got {type(name).__name__}); "
                    "the span is named execute_tool"
                ),
            )
        attrs = {
            **tool_call_attrs(tool, arguments, metadata, self._report),
            "gen_ai.tool.call.id": call_id,
            **self._identity,
        }
        return Span(
            start_span(
                f"execute_tool {tool}" if tool else "execute_tool",
                SpanKind.INTERNAL,
                attrs,
                self._app_id,
                self._parent(parent),
                self._state,
            ),
            attrs,
            self._report,
        )

    def _parent(self, parent: Span | Turn | None) -> trace.Span:
        """The given span or turn, else this turn."""
        return parent._span if parent is not None else self._span


# What a turn's block sees when the client goes away mid-stream: the generator it runs in is
# closed (GeneratorExit), or its task is cancelled (asyncio's, and anyio's on asyncio).
_GONE = (GeneratorExit, asyncio.CancelledError)


def start_turn(attrs: dict, identity: dict, input: object, metadata: dict | None, app_id: str, report: Report) -> Turn:
    """Start a turn's `invoke_agent` span (kind `SERVER`), a child of the active span when there
    is one, without making it active. `session.start_turn()` returns it as it is; `session.turn()`
    makes it active for its block."""
    state = TurnState((app_id, identity["user.id"], identity["session.id"]))
    span = start_span("invoke_agent", SpanKind.SERVER, attrs, app_id, None, state)
    state.trace_id = _ids(span)[0]
    try:
        turn = Turn(span, identity, app_id, report, state)
        turn.record(input=input, metadata=metadata)
    except BaseException as error:
        state.ended = True
        fail_span(span, error)
        span.end()
        raise
    return turn


def disabled_span(report: Report) -> Span:
    """A disabled client's span: already ended, so `end` and `fail` look at nothing."""
    span = Span(trace.INVALID_SPAN, {}, report)
    span._ended = True
    return span


def disabled_turn(identity: dict, app_id: str, report: Report) -> Turn:
    """A disabled client's turn: no span, and its calls, `end` and `fail` do nothing."""
    owner = (app_id, identity["user.id"], identity["session.id"])
    turn = Turn(trace.INVALID_SPAN, identity, app_id, report, TurnState(owner))
    turn._disabled = True
    return turn


# Where a turn block runs: its thread, and its asyncio task when it runs in one (else None).
Runner = tuple[int, "int | None"]


def current_runner() -> Runner:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # no event loop running on this thread
        task = None
    return threading.get_ident(), None if task is None else id(task)


class RunningTurns:
    """The `with session.turn()` blocks of one client still running, by thread and asyncio task,
    so `shutdown()` can wait for them to end their turns before it exports."""

    def __init__(self) -> None:
        self._after_fork()

    def _after_fork(self) -> None:
        self._changed = threading.Condition(threading.Lock())
        self._running: collections.Counter[Runner] = collections.Counter()

    def enter(self) -> Runner:
        """Count a block entered here; returns where, for `exit`."""
        runner = current_runner()
        with self._changed:
            self._running[runner] += 1
        return runner

    def exit(self, runner: Runner) -> None:
        with self._changed:
            self._running[runner] -= 1
            if self._running[runner] <= 0:
                del self._running[runner]
            self._changed.notify_all()

    def wait(self, deadline: float | None, caller: Runner) -> None:
        """Wait until every block the caller isn't blocking has left, at most until `deadline`
        (`time.monotonic()`). Skipped, since they can't leave while it waits: with no task (a sync
        `shutdown()`), every block on its thread, an event loop's included; with a task (an async
        `shutdown()`), only that task's own blocks. Other tasks' turns are waited for."""
        thread, task = caller

        def blocked(runner: Runner) -> bool:
            return runner[0] == thread and (task is None or runner[1] == task)

        with self._changed:
            while any(n > 0 for runner, n in self._running.items() if not blocked(runner)):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return
                self._changed.wait(remaining)


class TurnScope:
    """What `session.turn()` returns: `with` it, or `async with` it, to run one turn in its span.

    Entering starts the turn (as `session.start_turn()` does) and makes its span active, so
    framework spans and the SDK's calls nest under it. Leaving ends it (`turn.end()`); when the
    block raises, it fails (`turn.fail(error)`) and the exception goes on. Ending or failing the
    turn inside the block is fine: leaving then does nothing more. To stream a reply, open the
    turn inside the async generator the response streams from; when the client goes away
    mid-stream (`GeneratorExit`, a cancellation) the turn ends with status UNSET instead."""

    def __init__(
        self,
        attrs: dict,
        identity: dict,
        input: object,
        metadata: dict | None,
        app_id: str,
        report: Report,
        running: RunningTurns | None = None,
    ) -> None:
        self._args = (attrs, identity, input, metadata, app_id, report)
        self._app_id = app_id
        self._running = running

    def __enter__(self) -> Turn:
        turn = start_turn(*self._args)
        self._entered = self._running.enter() if self._running is not None else None
        self._turn = turn
        # The turn's span and its app are both in the context made active, so spans started inside
        # the turn (the app's, a framework's, a Task or thread given the context) belong to it.
        self._previous = context.get_current()
        self._active = trace.set_span_in_context(turn._span, with_app(self._app_id, None, turn._state))
        context.attach(self._active)
        return turn

    def __exit__(self, exc_type: object, exc: BaseException | None, traceback: object) -> None:
        # The context goes back to what it was only where the turn's is still the current one. A
        # streamed reply's generator abandoned at a `yield` is closed later from another task
        # (asyncio's finalizer), where a token detach would fail and log an error. The consumer's
        # context may then still hold the turn; it is marked ended. Spans started there later still
        # go to this app's processor, under the ended turn's span, if `should_export_span` keeps them.
        if context.get_current() is self._active:
            context.attach(self._previous)
        try:
            if exc is None:
                self._turn.end()
            elif isinstance(exc, _GONE):
                # A client that went away (the response's generator closed or cancelled mid-stream)
                # isn't an error: the turn ends with status UNSET, and the exception goes on.
                self._turn._close(None)
            else:
                self._turn.fail(exc)
        finally:
            if self._running is not None and self._entered is not None:
                self._running.exit(self._entered)
                self._entered = None

    async def __aenter__(self) -> Turn:
        return self.__enter__()

    async def __aexit__(self, exc_type: object, exc: BaseException | None, traceback: object) -> None:
        self.__exit__(exc_type, exc, traceback)


class Span:
    """One model call, tool call or MCP tool call: an OpenTelemetry span the SDK started.

    `trace_id` and `span_id` are its ids in hex, for `session.score`, and `traceparent` its W3C
    header; None when it isn't recording (no tracer provider). Ending it twice ends it once, and ending never raises."""

    def __init__(self, span: trace.Span, attrs: dict, report: Report) -> None:
        self._span = span
        self._report = report
        self._ended = False
        self.trace_id, self.span_id, self.traceparent = _ids(span)

    def end(
        self,
        *,
        result: object = None,
        output: object = None,
        usage: UsageLike | None = None,
        cost: float | None = None,
        metadata: dict | None = None,
    ) -> None:
        """End it. `result` (tool calls) and `output` (model calls) are sent when given. `usage` and
        `cost` are as for `Turn.record`."""

        def finish() -> None:
            attrs: dict = {}
            _put_usage(attrs, usage, cost, self._report)
            _put_payload(attrs, "gen_ai.tool.call.result", result, self._report)
            _put_payload(attrs, "gen_ai.output.messages", output, self._report)
            _put_metadata(attrs, metadata, self._report)
            self._span.set_attributes(_attributes(attrs))
            self._span.set_status(Status(StatusCode.OK))

        self._finish(finish)

    def fail(self, error: object) -> None:
        """End it as failed. `error` is an exception or a message string."""
        self._finish(lambda: fail_span(self._span, error))

    def _finish(self, set_status) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            set_status()
        except Exception:
            pass
        try:
            self._span.end()  # even when an attribute failed, so the span is exported
        except Exception:
            pass


def _attributes(attrs: dict) -> dict:
    """Span attributes, without None and empty values."""
    return {key: value for key, value in attrs.items() if value is not None and value != ""}


_USAGE_ATTRIBUTES = {
    "input": "gen_ai.usage.input_tokens",
    "output": "gen_ai.usage.output_tokens",
    "cache_read": "gen_ai.usage.cache_read.input_tokens",
    "cache_write": "gen_ai.usage.cache_creation.input_tokens",
    "reasoning": "gen_ai.usage.reasoning.output_tokens",
}


def _put_usage(attrs: dict, usage: UsageLike | None, cost: float | None, report: Report) -> None:
    """Token counts and cost as the OpenTelemetry GenAI usage attributes. Only what is given is
    sent. `input` includes the cache tokens and `output` the reasoning tokens. A usage of a shape
    the SDK doesn't know, or with a count that isn't a whole number, is left out and reported."""
    if usage is not None and usage != {}:
        try:
            given = _usage(usage)
        except Exception:
            given = None
        if given is None:
            report("usage", ValueError(f"invalid usage, left out: {_described(usage)}"))
            given = {}
        for key, attribute in _USAGE_ATTRIBUTES.items():
            if given.get(key) is not None:
                attrs[attribute] = given[key]
    if cost is not None:
        attrs["appcues.usage.cost_usd"] = cost


def _usage(usage: object) -> dict | None:
    """Our usage fields from `usage`, or None when it isn't a shape the SDK knows. Our `input`
    includes the cache reads and writes, and `output` the reasoning tokens."""
    fields = _fields(usage)
    if fields is None:
        return None
    if any(key in fields for key in _USAGE_ATTRIBUTES):
        return _counts(**{key: fields.get(key) for key in _USAGE_ATTRIBUTES})  # our own shape
    if "prompt_tokens" in fields or "completion_tokens" in fields:
        # OpenAI Chat Completions: `prompt_tokens` already counts the cached tokens and
        # `completion_tokens` the reasoning ones, as our `input` and `output` do.
        return _counts(
            input=fields.get("prompt_tokens"),
            output=fields.get("completion_tokens"),
            cache_read=_nested(fields, "prompt_tokens_details", "cached_tokens"),
            reasoning=_nested(fields, "completion_tokens_details", "reasoning_tokens"),
        )
    if "input_tokens" not in fields and "output_tokens" not in fields:
        return None
    if "cache_read_input_tokens" in fields or "cache_creation_input_tokens" in fields:
        # Anthropic Messages: `input_tokens` leaves out the cache reads and writes, which our
        # `input` counts, so they are added to it.
        read, write = fields.get("cache_read_input_tokens"), fields.get("cache_creation_input_tokens")
        counts = _counts(
            input=fields.get("input_tokens"), output=fields.get("output_tokens"), cache_read=read, cache_write=write
        )
        if counts is not None and counts["input"] is not None:
            counts["input"] += (counts["cache_read"] or 0) + (counts["cache_write"] or 0)
        return counts
    # OpenAI Responses, and LangChain's `usage_metadata`: `input_tokens` already counts the cached
    # tokens and `output_tokens` the reasoning ones.
    return _counts(
        input=fields.get("input_tokens"),
        output=fields.get("output_tokens"),
        cache_read=_first(
            _nested(fields, "input_tokens_details", "cached_tokens"),
            _nested(fields, "input_token_details", "cache_read"),
        ),
        cache_write=_nested(fields, "input_token_details", "cache_creation"),
        reasoning=_first(
            _nested(fields, "output_tokens_details", "reasoning_tokens"),
            _nested(fields, "output_token_details", "reasoning"),
        ),
    )


def _fields(value: object) -> Mapping | None:
    """A dict, or a pydantic model's fields (the `openai` and `anthropic` SDKs' objects)."""
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump()
        return dumped if isinstance(dumped, Mapping) else None
    return None


def _nested(fields: Mapping, key: str, inner: str) -> object:
    details = _fields(fields.get(key))
    return details.get(inner) if details is not None else None


def _described(usage: object) -> str:
    """The usage's keys, or its type: never its values."""
    try:
        fields = _fields(usage)
    except Exception:
        fields = None
    if fields is None:
        return f"a {type(usage).__name__}, not a usage the SDK knows"
    keys = ", ".join(sorted(str(key) for key in fields))
    return f"keys {keys}: not a usage shape the SDK knows, or a count that isn't a whole number"


def _first(*values: object) -> object:
    return next((value for value in values if value is not None), None)


def _counts(**counts: object) -> dict | None:
    """The counts, or None when input and output are both missing or one is not a whole number."""
    if counts.get("input") is None and counts.get("output") is None:
        return None
    for value in counts.values():
        if value is not None and (type(value) is not int or not 0 <= value <= _MAX_INT):
            return None
    return {key: counts.get(key) for key in _USAGE_ATTRIBUTES}


_MESSAGE_KEYS = {"user": "gen_ai.input.messages", "assistant": "gen_ai.output.messages"}


def _message(role: str, text: object) -> str:
    return json.dumps(
        [{"role": role, "parts": [{"type": "text", "content": str(text)}]}], separators=(",", ":"), ensure_ascii=False
    )


_MAX_METADATA_KEY = 64


def _put_metadata(attrs: dict, metadata: dict | None, report: Report) -> None:
    """Customer metadata, sent as `metadata.<key>` so it can never replace a `gen_ai.*` or status
    attribute. Anything outside [a-zA-Z0-9_] in a key is replaced by `_` and the key is cut at 64
    characters, the keys Appcues' metadata filter takes. A value is a string, a number or a
    boolean, as given. Anything else is sent as its JSON text. Two keys that become the same keep
    the value of the later one in sorted order (by UTF-16 code unit, as JS sorts), the same in
    every SDK."""
    if metadata is None:
        return
    if not isinstance(metadata, Mapping):
        report("metadata", TypeError(f"metadata left out: a {type(metadata).__name__}, not a dict"))
        return
    entries: list[tuple[str, object]] | None = _safely(
        report,
        "metadata",
        lambda: sorted(
            ((str(key), value) for key, value in metadata.items()),
            key=lambda entry: entry[0].encode("utf-16-be", "surrogatepass"),
        ),
    )
    for raw_key, value in entries or []:
        key = re.sub(r"[^a-zA-Z0-9_]", "_", raw_key)[:_MAX_METADATA_KEY]
        if key and value is not None:
            attrs[f"metadata.{key}"] = _safely(report, f"metadata {key!r}", functools.partial(_metadata_value, value))


def _tools(tools: object, report: Report) -> list[str] | None:
    """The tool names, each once, or None. A value that isn't a list is left out; a list keeps its
    string items and leaves out the rest. Either is reported."""
    if tools is None:
        return None
    if not isinstance(tools, (list, tuple)):
        report("tools", TypeError(f"tools left out: a {type(tools).__name__}, not a list of tool names"))
        return None
    names = [name for name in tools if isinstance(name, str)]
    if len(names) < len(tools):
        dropped = sorted({type(item).__name__ for item in tools if not isinstance(item, str)})
        report("tools", TypeError(f"tools items left out: {', '.join(dropped)}, not tool names"))
    return list(dict.fromkeys(names)) or None


def _metadata_value(value: object) -> object:
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > _MAX_INT:
        raise OverflowError("an integer over 64 bits")
    if isinstance(value, bool) or (isinstance(value, (int, float)) and math.isfinite(value)):
        return value
    return value if isinstance(value, str) else _to_text(value)


def _put_payload(attrs: dict, key: str, value: object, report: Report) -> None:
    """Tool arguments and results, and a model's input and output: a string as given, anything
    else as its JSON text."""
    if value is not None:
        attrs[key] = value if isinstance(value, str) else _safely(report, key, lambda: _to_text(value))


def _to_text(value: object) -> str:
    """JSON text. A value JSON can't hold (a cycle, a set, an object) is sent as its `repr`, which
    shows a cycle as `{...}` or `[...]`; an object referenced twice is written twice."""
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


class DisabledTurnScope(TurnScope):
    """What a disabled client's `session.turn()` returns: the block runs as it is, with a turn
    that records nothing, and the active context is left alone."""

    def __init__(self, turn: Turn) -> None:  # starts no turn, so not TurnScope's
        self._turn = turn

    def __enter__(self) -> Turn:
        return self._turn

    def __exit__(self, exc_type: object, exc: BaseException | None, traceback: object) -> None:
        return None

    async def __aenter__(self) -> Turn:
        return self._turn

    async def __aexit__(self, exc_type: object, exc: BaseException | None, traceback: object) -> None:
        return None
