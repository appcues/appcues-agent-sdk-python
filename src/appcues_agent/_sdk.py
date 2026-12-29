from __future__ import annotations

import atexit
import collections
import copy
import logging
import math
import os
import re
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import httpx
from opentelemetry import trace
from opentelemetry.trace import SpanKind

from appcues_agent._http import bound_by_deadline, call_deadline, encode, read_or_none, scrubbed, untraced
from appcues_agent._tool import (
    UNAVAILABLE,
    ConditionalItem,
    ImmediateItem,
    context_text,
)
from appcues_agent._turn import (
    DisabledTurnScope,
    Report,
    Runner,
    RunningTurns,
    Span,
    Turn,
    TurnScope,
    disabled_span,
    disabled_turn,
    identity_attrs,
    start_span,
    start_turn,
    tool_call_attrs,
    turn_trace_id,
)
from appcues_agent._version import RESOURCE_SDK_NAME, SDK_NAME, SDK_VERSION

if TYPE_CHECKING:  # the tracing stack is imported only when an app starts tracing
    from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider

# Appcues' US host. EU accounts pass `endpoint="https://otlp.eu.appcues.net"`.
_DEFAULT_ENDPOINT = "https://otlp.appcues.net"
_SCORE_SOURCES = ("user", "api", "llm_judge", "human_review")
_DATA_TYPES = ("boolean", "numeric", "categorical")
_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")
_DEFAULT_TIMEOUT = 3.0
_WRITE_TIMEOUT = 15.0
# What `flush` and `shutdown` wait at most when not told, as in the JS and Elixir SDKs.
_FLUSH_TIMEOUT = 15.0
# What the SDK's exit hook (registered only by `start_tracing()`) waits for spans still held.
_EXIT_FLUSH = 2.0
_CONTEXT_PATH = "/v1/agent/context"
_TOOL_PATH = "/v1/agent/tools/appcues_agent_context"
# Where each write goes: identify, group, track and score.
_WRITE_PATH = "/v1/agent/{}"
_USER_AGENT = f"{SDK_NAME}/{SDK_VERSION}"
# Writes waiting to be sent; past this, a write is dropped and reported.
_QUEUE_SIZE = 1000
# Threads sending writes. One sustained about 6.5 writes a second against an endpoint answering
# in 150 ms; four, about 26.
_WORKERS = 4
_logger = logging.getLogger("appcues_agent")

Endpoint = Literal["context", "tool", "identify", "group", "track", "score", "traces", "session", "init"]
# Not requests: what the app gave (no key, a bad id).
_NOT_REQUESTS = ("session", "init")
Write = Literal["identify", "group", "track", "score"]


class _Unset:
    """The default of `score`'s ids: no id given at all, which makes a session score. `None`
    passed on purpose (a turn's id with tracing off) is a missing id instead."""

    def __repr__(self) -> str:
        return "UNSET"


_UNSET: Any = _Unset()


@dataclass(frozen=True)
class ToolCallResult:
    """The `appcues_agent_context` tool's answer: `text` for the model, and whether it is an error."""

    text: str
    is_error: bool


@dataclass(frozen=True)
class Context:
    """Appcues' context for a turn: the items this call gave, in response order, and `text` to add to
    the conversation as a message on this turn. `trace_id` is the trace the call was
    recorded in (Appcues' when it gives one, else the trace of the traceparent sent: the one passed
    to `context()`, else the active span's), to keep with the turn for `score`."""

    immediate: list[ImmediateItem]
    conditional: list[ConditionalItem]
    text: str
    trace_id: str | None


@dataclass(frozen=True)
class RequestFailure:
    """A request that did not succeed: a non-2xx response (`status` set) or a raised exception
    (`error` set)."""

    endpoint: Endpoint
    status: int | None
    error: Exception | None


# --- process-wide: what a fork must reset --------------------------------------------------------

_FORK_SAFE: weakref.WeakSet = weakref.WeakSet()


def _after_fork_in_child() -> None:
    # Threads don't survive a fork, and a lock another thread held stays held in the child: give
    # each writer and HTTP client fresh ones. Registered once for the process, never per client.
    for item in list(_FORK_SAFE):
        item._after_fork()


_fork_hook_lock = threading.Lock()
_fork_hook = False


def _watch_forks() -> None:
    """Register the at-fork reset, once per process, when the first enabled client is made: never
    at import, and never for a disabled client, which starts nothing."""
    global _fork_hook
    with _fork_hook_lock:
        if _fork_hook or not hasattr(os, "register_at_fork"):
            return
        _fork_hook = True
    os.register_at_fork(after_in_child=_after_fork_in_child)


class _SyncHttp:
    """The client's `httpx.Client`, made on first use, and again in a forked child, which must not
    share the parent's connections."""

    def __init__(self, transport: httpx.BaseTransport | None) -> None:
        self._transport = transport
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None
        _FORK_SAFE.add(self)

    def _after_fork(self) -> None:
        self._lock = threading.Lock()
        self._client = None

    def get(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(transport=self._transport, follow_redirects=False)
                if self._transport is None:
                    bound_by_deadline(self._client)
            return self._client

    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


class _Writer:
    """Sends writes on `_WORKERS` background threads, so the caller never waits on the
    network. At most `_QUEUE_SIZE` writes wait; past that a write is dropped, and `submit` says so.
    Writes may arrive out of order. The threads start on the first write, and again after `stop` or
    a fork; there are never more than `_WORKERS`."""

    def __init__(self) -> None:
        self._after_fork()
        _FORK_SAFE.add(self)

    def _after_fork(self) -> None:
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._queue: collections.deque[tuple[Write, Callable[[], object]]] = collections.deque()
        self._unfinished = 0
        self._by_endpoint: collections.Counter[Write] = collections.Counter()
        self._workers = 0
        self._stopping = False

    def submit(self, send: Callable[[], object], endpoint: Write) -> bool:
        with self._lock:
            if len(self._queue) >= _QUEUE_SIZE:
                return False
            self._queue.append((endpoint, send))
            self._unfinished += 1
            self._by_endpoint[endpoint] += 1
            self._stopping = False
            while self._workers < _WORKERS:
                try:
                    threading.Thread(target=self._run, name="appcues-agent-writer", daemon=True).start()
                except RuntimeError:
                    if self._workers:  # keep the workers that did start
                        break
                    # None at all, so nothing would send this write: take it back and say why.
                    self._queue.pop()
                    self._unfinished -= 1
                    self._by_endpoint[endpoint] -= 1
                    raise
                self._workers += 1
            self._changed.notify_all()
        return True

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._changed.wait()
                if not self._queue:
                    self._workers -= 1
                    return
                endpoint, send = self._queue.popleft()
            try:
                send()
            except BaseException:
                pass
            finally:
                with self._lock:
                    self._unfinished -= 1
                    self._by_endpoint[endpoint] -= 1
                    self._changed.notify_all()

    def wait(self, timeout: float | None = None) -> dict[Write, int]:
        """Wait until every write so far is sent (or failed), at most `timeout` seconds. Returns
        how many are still unfinished (queued or being sent) by endpoint: empty when all are."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while self._unfinished:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return {endpoint: n for endpoint, n in self._by_endpoint.items() if n > 0}
                self._changed.wait(remaining)
            return {}

    def stop(self) -> None:
        """Let the threads end once the queue is empty. A later write starts them again."""
        with self._lock:
            self._stopping = True
            self._changed.notify_all()


@dataclass(frozen=True)
class _Config:
    app_key: str
    app_id: str
    host: str
    timeout: float
    on_error: Callable[[RequestFailure], None] | None
    transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None
    http: _SyncHttp
    writer: _Writer
    # The `with session.turn()` blocks still running, which `shutdown()` waits for.
    running: RunningTurns
    # No key, or `enabled=False`: the client sends nothing and records no span.
    disabled: bool = False


def is_default_export_span(span: ReadableSpan) -> bool:
    """The span processor's default `should_export_span`: True for a span with an attribute in the
    OpenTelemetry GenAI conventions (a key starting `gen_ai.`), or with `user.id` or `session.id`.
    The SDK's own turn, model and tool spans carry `gen_ai.*` attributes."""
    attributes = span.attributes or {}
    return (
        "user.id" in attributes
        or "session.id" in attributes
        or any(str(key).startswith("gen_ai.") for key in attributes)
    )


ShouldExportSpan = Callable[["ReadableSpan"], bool]


def _finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # an int too big for a float
        return False


def _check_should_export_span(should_export_span: object) -> None:
    if should_export_span is not None and not callable(should_export_span):
        raise TypeError(f"should_export_span must be a function, not {type(should_export_span).__name__}")


class Client:
    def __init__(self, config: _Config) -> None:
        self._config = config
        self._processor: SpanProcessor | None = None
        self._processor_lock = threading.Lock()
        self._provider: TracerProvider | None = None
        self._flushing: threading.Thread | None = None  # a span flush that outlived its caller's timeout
        _FORK_SAFE.add(self)

    def _after_fork(self) -> None:
        # A lock another thread held at the fork stays held in the child, and no thread survives it.
        self._processor_lock = threading.Lock()
        self._flushing = None

    @property
    def app_id(self) -> str:
        """The app id: the part of the app key before the first `:`."""
        return self._config.app_id

    def session(self, user_id: str, *, session_id: str, group_id: str | None = None) -> Session:
        """The handle for one conversation of one user. Sends nothing: make one per request.
        `session_id` is your conversation's id, the same on every turn of it. An empty or
        non-string `user_id` or `session_id` doesn't raise: it is reported to `on_error`
        (`endpoint="session"`), and the session's calls do nothing, as a disabled client's do. A
        `group_id` that isn't a string is dropped and reported, and the session
        works without a group. A disabled client reports neither."""
        problem = _id_problem(user_id, "user_id") or _id_problem(session_id, "session_id")
        if problem is not None:
            if not self._config.disabled:
                _report(
                    self._config, RequestFailure("session", None, ValueError(f"{problem}; this session sends nothing"))
                )
            return Session(self._config, user_id, session_id, group_id, disabled=True)
        if group_id is not None and not isinstance(group_id, str):
            # The group is dropped and reported: the session itself still works.
            if not self._config.disabled:
                kind = type(group_id).__name__
                _report(
                    self._config,
                    RequestFailure(
                        "session",
                        None,
                        TypeError(f"session() was given a group_id that is a {kind}, not a string, so it has no group"),
                    ),
                )
            group_id = None
        return Session(self._config, user_id, session_id, group_id)

    def identify(self, user_id: str, properties: Mapping[str, Any] | None = None) -> None:
        """Write the user's profile properties, when your app decides to (a login, a new chat).
        Sent in the background; returns at once. Properties that should shape this turn's context
        go on `context(properties=...)` instead, which Appcues writes before it answers."""
        if self._config.disabled:
            return
        properties = _require_properties(properties)
        if self._bad_ids("identify", _id_problem(user_id, "user_id")):
            return
        _write(self._config, "identify", {"user_id": user_id, "properties": _stringify_keys(properties)})

    def group(self, user_id: str, group_id: str, properties: Mapping[str, Any] | None = None) -> None:
        """Write a group's properties, and put the user in it. Sent in the background; returns at
        once. Pass `group_id` to `session()` for the turns that belong to the group."""
        if self._config.disabled:
            return
        properties = _require_properties(properties)
        if self._bad_ids("group", _id_problem(user_id, "user_id") or _id_problem(group_id, "group_id")):
            return
        _write(
            self._config, "group", {"user_id": user_id, "group_id": group_id, "properties": _stringify_keys(properties)}
        )

    def track(
        self, user_id: str, name: str, properties: Mapping[str, Any] | None = None, *, group_id: str | None = None
    ) -> None:
        """Record a user's event outside a conversation (a billing webhook, a job). Sent in the
        background; returns at once. It carries the user, the group when given, and the time, but
        no session or trace: for an event in a conversation, use `session.track`."""
        if self._config.disabled:
            return
        name = _require_string(name, "name")
        properties = _require_properties(properties)
        group_problem = None if group_id is None or isinstance(group_id, str) else "group_id must be a string"
        if self._bad_ids("track", _id_problem(user_id, "user_id") or group_problem):
            return
        body = {"user_id": user_id, "name": name, "attributes": _stringify_keys(properties)}
        body = _maybe_put(body, "group_id", _present(group_id))
        _write(self._config, "track", {**body, "timestamp": int(time.time() * 1000)})

    def _bad_ids(self, endpoint: Endpoint, problem: str | None) -> bool:
        """An empty or non-string id is the app's data, not a bug: told to `on_error`, never raised."""
        if problem is None:
            return False
        _report(self._config, RequestFailure(endpoint, None, ValueError(f"{problem}; nothing was sent")))
        return True

    def span_processor(self, *, should_export_span: ShouldExportSpan | None = None) -> SpanProcessor:
        """A span processor exporting to Appcues' `/v1/traces` with the app key. Add it to your own
        tracer provider. A span inside another Appcues client's turn goes only to that client. Any
        other span is sent when `should_export_span(span)`, asked on the ended span, returns True;
        by default `is_default_export_span`: a span with a `gen_ai.*` attribute, or `user.id` or
        `session.id`. A predicate that raises or returns anything but a bool counts as False and is
        reported to `on_error` each time. Other processors on the provider still get every span. A
        disabled client's is a no-op that starts nothing.

        The same processor every call: `should_export_span` applies on the first call, and a later
        call's is ignored. One that isn't callable raises `TypeError`."""
        _check_should_export_span(should_export_span)
        from appcues_agent import _tracing

        with self._processor_lock:
            if self._config.disabled:
                if self._processor is None:
                    self._processor = _tracing.NoopProcessor()
                return self._processor
            if self._processor is None:
                exporter = _tracing.TraceExporter(
                    f"{self._config.host}/v1/traces",
                    self._config.app_key,
                    lambda failure: _report(self._config, failure),
                )
                self._processor = _tracing.AppSpanProcessor(
                    self._config.app_id,
                    exporter,
                    should_export_span=should_export_span,
                    report=self._report_predicate,
                    **_tracing.processor_options(),
                )
            return self._processor

    def _report_predicate(self, error: Exception) -> None:
        """A `should_export_span` that raised or gave no bool: told to `on_error` each time, as a `traces` problem like any other."""
        _report(self._config, RequestFailure("traces", None, error))

    def start_tracing(self, *, service_name: str = "agent", should_export_span: ShouldExportSpan | None = None) -> bool:
        """For an app with no tracing of its own: register a global tracer provider that exports to
        Appcues, and return True (also when this client already started one). It must be the only
        tracing setup in the process. If another provider is registered, OpenTelemetry would keep
        it and drop this one, so register nothing, tell `on_error` (endpoint `"traces"`) and return
        False: add `span_processor()` to that provider instead. `should_export_span` is as for
        `span_processor()`: a later call's is ignored.
        Raises only `TypeError`, for a `should_export_span` that isn't callable. A disabled client
        registers nothing and returns False."""
        _check_should_export_span(should_export_span)
        if self._config.disabled:
            return False
        if self._provider is not None:
            self.span_processor(should_export_span=should_export_span)
            return True
        try:
            if not isinstance(trace.get_tracer_provider(), (trace.ProxyTracerProvider, trace.NoOpTracerProvider)):
                raise RuntimeError(
                    "another tracer provider is registered: add client.span_processor() to it instead of "
                    "calling start_tracing()"
                )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider

            resource = Resource.create({"service.name": service_name, "appcues.sdk.name": RESOURCE_SDK_NAME})
            # OpenTelemetry's own exit hook would wait out the exporter's timeouts on an endpoint
            # that never answers; the SDK's own, registered below, waits at most `_EXIT_FLUSH`.
            provider = TracerProvider(resource=resource, shutdown_on_exit=False)
            provider.add_span_processor(self.span_processor(should_export_span=should_export_span))
            trace.set_tracer_provider(provider)
            if trace.get_tracer_provider() is not provider:  # another was registered since the check
                raise RuntimeError(
                    "another tracer provider is registered: add client.span_processor() to it instead of "
                    "calling start_tracing()"
                )
        except Exception as error:
            _report(self._config, RequestFailure("traces", None, error))
            return False
        self._provider = provider
        atexit.register(self._flush_at_exit)
        return True

    def _flush_at_exit(self) -> None:
        """At exit, give the spans still held `_EXIT_FLUSH` seconds to go, then let the process end.
        OpenTelemetry's `force_flush` ignores its timeout, so it runs on a daemon thread."""
        processor = self._processor
        if processor is not None:
            _bounded(_EXIT_FLUSH, processor.force_flush)

    def flush(self, timeout: float | None = _FLUSH_TIMEOUT) -> None:
        """Wait for the writes so far (`identify`, `group`, `track`, `score`), then export the spans
        the client's processor holds: at most `timeout` seconds in all (15 by default; `None` waits
        as long as it takes). Call it before a serverless function returns or a script exits.
        Never raises."""
        if self._config.disabled:
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        self._config.writer.wait(timeout)
        processor = self._processor
        if processor is None:
            return
        if deadline is None:
            _bounded(None, processor.force_flush)
            return
        with self._processor_lock:
            # A flush still running past an earlier timeout is waited on, not joined by another.
            thread = self._flushing
            if thread is None or not thread.is_alive():
                thread = self._flushing = _started(processor.force_flush)
        thread.join(_remaining(deadline))

    def shutdown(self, timeout: float | None = _FLUSH_TIMEOUT) -> None:
        """Wait for `with session.turn()` blocks still running in other threads or asyncio tasks to end their turns,
        then flush, then stop the background threads and shut the client's processor (and provider)
        down: at most `timeout` seconds in all (15 by default). A later write starts the threads again. If the
        timeout runs out, a write still queued or being sent may be lost, and `on_error` is told
        how many, by endpoint."""
        self._shutdown(timeout, (threading.get_ident(), None))

    def _shutdown(self, timeout: float | None, caller: Runner) -> None:
        if self._config.disabled:
            return
        atexit.unregister(self._flush_at_exit)  # shut down now: nothing left for exit, and it lets go of the client
        deadline = None if timeout is None else time.monotonic() + timeout
        self._config.running.wait(deadline, caller)  # a turn block still running ends its turn first
        self.flush(_remaining(deadline))
        unfinished = self._config.writer.wait(0)
        self._config.writer.stop()
        for endpoint, count in sorted(unfinished.items()):
            _report(
                self._config,
                RequestFailure(
                    endpoint,
                    None,
                    TimeoutError(f"{count} {endpoint} write(s) not finished when shutdown's time ran out; may be lost"),
                ),
            )
        self._config.http.close()
        target = self._provider if self._provider is not None else self._processor
        if target is not None:
            _bounded(_remaining(deadline), target.shutdown)
        unsent = getattr(self._processor, "unsent", lambda: 0)()
        if unsent:
            error = TimeoutError(f"{unsent} span(s) not sent when shutdown's time ran out; may be lost")
            _report(self._config, RequestFailure("traces", None, error))


# --- the session -----------------------------------------------------------------------------------


class _AgentCall(NamedTuple):
    """One request to an agent endpoint: what to send, how to read the answer, and the result to
    give when it fails or times out."""

    endpoint: Endpoint
    url: str
    body: dict
    read: Callable[[int, Any], tuple[Any, RequestFailure | None]]
    failed: Callable[[Exception], tuple[Any, RequestFailure]]


class Session:
    """One conversation of one user. `client.session(...)` makes it, with no I/O."""

    def __init__(
        self, config: _Config, user_id: str, session_id: str, group_id: str | None, *, disabled: bool = False
    ) -> None:
        self._config = config
        # A disabled client's session, or one made with a bad id: every call does nothing.
        self._disabled = disabled or config.disabled
        if self._disabled:
            self._user_id = user_id if isinstance(user_id, str) else ""
            self._session_id = session_id if isinstance(session_id, str) else ""
        else:
            self._user_id = _require_string(user_id, "user_id")
            self._session_id = _require_string(session_id, "session_id")
        self._group_id = _present(group_id) if isinstance(group_id, str) else None

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def group_id(self) -> str | None:
        return self._group_id

    def track(self, name: str, properties: Mapping[str, Any] | None = None, *, turn: Turn | None = None) -> None:
        """Record an event of this conversation. Sent in the background; returns at once. With
        `turn`, the event carries that turn's trace id (none with tracing off); without it, inside
        this session's turn (`with session.turn()`), it carries that turn's."""
        if self._disabled:
            return
        name = _require_string(name, "name")
        properties = _require_properties(properties)
        if turn is not None and not isinstance(turn, Turn):
            raise TypeError("turn must be a Turn")
        if turn is not None:
            trace_id = turn.trace_id
        else:
            trace_id = turn_trace_id((self._config.app_id, self._user_id, self._session_id))
        body = self._write_body(name)
        body = {**body, "attributes": _stringify_keys(properties)}
        body = _maybe_put(body, "trace_id", trace_id)
        _write(self._config, "track", body)

    def score(
        self,
        name: str,
        *,
        trace_id: str | None = _UNSET,
        span_id: str | None = _UNSET,
        value: float | bool | None = None,
        label: str | None = None,
        data_type: Literal["boolean", "numeric", "categorical"] | None = None,
        source: Literal["user", "api", "llm_judge", "human_review"] = "api",
        scorer: str | None = None,
        comment: str | None = None,
        retract: bool = False,
    ) -> None:
        """Pass along a rating your app collected, as one score on this session. Keep
        `turn.trace_id` (or your own tracing's trace id) with the assistant message, and pass it
        when the user rates that message; add `span_id` to score one span. With no `trace_id` at
        all, the score is for the whole session. Sent in the background; returns at once.

        A `trace_id` given as `None` (a turn's id with tracing off) or malformed (not 32 lowercase
        hex), a `span_id` given as `None` or malformed (not 16 lowercase hex), an all-zero id or a
        `span_id` without a `trace_id` sends nothing and tells `on_error` (`endpoint="score"`);
        it never raises.

        Give `value` (a number or a boolean), `label`, or both. `data_type` is inferred
        (`boolean`, `numeric`, or `categorical` for a label alone) unless you set it; one you set
        must fit: `boolean` needs a boolean value, `numeric` a number that isn't a boolean, and
        `categorical` a label and no value.
        A later score with the same target, `name`, `source` and `scorer` replaces the earlier
        one, so a user changing their vote counts once. `retract=True` withdraws an earlier score
        (a user clearing their rating): pass the same target, `name`, `source` and `scorer`, and no
        `value` or `label`. It replaces the earlier score too, and readers skip it.
        """
        if self._disabled:
            return
        metric = _require_string(name, "name")
        label = _present(label)
        if value is not None and not isinstance(value, (int, float)):
            raise TypeError("value must be a number or a boolean")
        if value is not None and not _finite(value):
            raise ValueError("value must be finite")
        if retract is True and (value is not None or label is not None):
            raise ValueError("a retraction has no value or label")
        if value is None and label is None and retract is not True:
            raise ValueError("a score needs a value or a label")
        if source not in _SCORE_SOURCES:
            raise ValueError(f"source must be one of {', '.join(_SCORE_SOURCES)}")
        if data_type is not None and data_type not in _DATA_TYPES:
            raise ValueError(f"data_type must be one of {', '.join(_DATA_TYPES)}")
        if data_type is not None and retract is not True:
            problem = _data_type_problem(data_type, value, label)
            if problem is not None:
                raise ValueError(problem)
        if data_type is None:
            data_type = "categorical" if value is None else "boolean" if isinstance(value, bool) else "numeric"

        problem = _score_target_problem(trace_id, span_id)
        if problem is not None:
            _report(self._config, RequestFailure("score", None, ValueError(problem)))
            return
        body = self._write_body(metric)
        body = _maybe_put(body, "trace_id", None if trace_id is _UNSET else trace_id)
        body = _maybe_put(body, "span_id", None if span_id is _UNSET else span_id)
        body = _maybe_put(body, "value", value)  # a boolean goes as JSON true or false
        body = _maybe_put(body, "label", label)
        body = {**body, "data_type": data_type, "source": source}
        body = _maybe_put(body, "scorer", _present(scorer) or (self._user_id if source == "user" else None))
        body = _maybe_put(body, "comment", _present(comment))
        body = _maybe_put(body, "retract", True if retract is True else None)
        _write(self._config, "score", body)

    def context(
        self,
        *,
        url: str | None = None,
        properties: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> Context:
        """Appcues' context for this turn. Call it at the start of each turn, inside `turn()`, and
        add `text` to the conversation as a message on this turn: Appcues gives each item once per
        session. `properties` are written to the user's profile before Appcues picks the context. The
        SDK keeps nothing between calls.
        `properties` that aren't a dict or another `Mapping` raise a `TypeError`; nothing else raises: when Appcues
        can't be reached, after one retry of a connection error or a 5xx, it returns no items. It
        waits at most the client's `timeout` in all."""
        if self._disabled:
            return Context([], [], "", None)
        return _send(self._config, self._context_call(url, properties, traceparent))

    def handle_tool_call(
        self,
        arguments: object,
        *,
        attributes: dict | None = None,
        traceparent: str | None = None,
    ) -> ToolCallResult:
        """Run the model's call to the `appcues_agent_context` tool. Pass `arguments` as the model
        gave them, a dict or a JSON string. Returns the text for the model. Never raises."""
        if self._disabled:
            return ToolCallResult(UNAVAILABLE, True)
        return _send(self._config, self._tool_call(arguments, attributes, traceparent))

    def turn(self, *, input: object = None, metadata: dict | None = None) -> TurnScope:
        """One chat turn, in an `invoke_agent` span (kind `SERVER`) carrying `user.id`,
        `session.id`, `gen_ai.conversation.id`, `gen_ai.agent.id` and the group:

            with session.turn(input=message) as turn:
                ...

        (`async with` works too.) The span is active inside the block, so framework spans and
        `context()` nest under it. When the block raises, the span is marked `ERROR` and the
        exception goes on; when the client goes away mid-stream (`GeneratorExit`, a cancellation),
        it ends with status UNSET. Ending or failing the turn inside the block is fine: leaving
        then does nothing more. For a turn that starts in one place and ends in another, use
        `start_turn()`."""
        if self._disabled:
            return DisabledTurnScope(self._disabled_turn())
        return TurnScope(*self._turn_args(input, metadata), running=self._config.running)

    def start_turn(self, *, input: object = None, metadata: dict | None = None) -> Turn:
        """Start a turn that isn't tied to a block, for work that starts in one place and ends in
        another (a long-lived server, a queue worker). Its `invoke_agent` span carries what
        `turn()`'s does and is a child of the active span when there is one, but it doesn't
        become the active span: start its children with `turn.start_model_call` and
        `turn.start_tool_call`, pass `turn.traceparent` to `context()` and `handle_tool_call()`,
        and `turn` to `track()`. End it with `turn.end(...)` or `turn.fail(error)`, from any
        function, thread or task; the first wins and a later one does nothing.

        A turn never ended is never sent, and the SDK keeps no reference to it: it goes when your
        app lets go of it. `flush()` sends the spans that have ended, its children included, and
        leaves it open. End it before `shutdown()`: one ended after is not sent."""
        if self._disabled:
            return self._disabled_turn()
        return start_turn(*self._turn_args(input, metadata))

    def _disabled_turn(self) -> Turn:
        return disabled_turn(identity_attrs(self._user_id, self._session_id), self._config.app_id, self._report_part)

    def _turn_args(self, input: object, metadata: dict | None) -> tuple[dict, dict, object, dict | None, str, Report]:
        identity = identity_attrs(self._user_id, self._session_id)
        attrs = {
            **identity,
            "gen_ai.conversation.id": self._session_id,
            "gen_ai.agent.id": self._config.app_id,
            "gen_ai.operation.name": "invoke_agent",
            "appcues.group_id": self._group_id,
        }
        return attrs, identity, input, metadata, self._config.app_id, self._report_part

    def start_mcp_tool_call(
        self,
        tool: str,
        *,
        client_name: str | None = None,
        client_version: str | None = None,
        protocol_version: str | None = None,
        arguments: object = None,
        metadata: dict | None = None,
    ) -> Span:
        """Start the span of one MCP tool call your MCP server serves: `tools/call <tool>`, kind
        `SERVER`, a child of the active span when there is one, else its own trace. Make the
        session with the MCP session id as `session_id`. End the span with `span.end(result=...)`
        or `span.fail(error)`. Appcues shows these calls on its MCP pages, apart from agent
        conversations. Sends no write.

        `client_name` and `client_version` are the MCP client's `clientInfo.name` and
        `clientInfo.version`, and `protocol_version` the MCP protocol version the session agreed
        on (sent as `mcp.client.version` and `mcp.protocol.version`, left out when empty).
        `arguments` and `metadata` are as for `Turn.start_tool_call`. A `tool` that isn't a
        non-empty string is reported and the span is named `tools/call`."""
        if self._disabled:
            return disabled_span(self._report_part)
        name: str | None = tool if isinstance(tool, str) and tool else None
        if name is None:
            # The tool comes from the MCP request, so it is the client's data: reported, not raised.
            self._report_part(
                "tool_name",
                ValueError(
                    f"an MCP tool call's tool must be a non-empty string (got {type(tool).__name__}); "
                    "the span is named tools/call"
                ),
            )
        attrs = {
            **tool_call_attrs(name, arguments, metadata, self._report_part),
            **identity_attrs(self._user_id, self._session_id),
            "channel": "mcp",
            "clientName": _present(client_name),
            "mcp.client.version": _present(client_version),
            "mcp.protocol.version": _present(protocol_version),
            "appcues.group_id": self._group_id,
        }
        return Span(
            start_span(f"tools/call {name}" if name else "tools/call", SpanKind.SERVER, attrs, self._config.app_id),
            attrs,
            self._report_part,
        )

    def _report_part(self, kind: str, error: Exception) -> None:
        """A part of a span the SDK left out (a `usage`, `metadata`, `tools` or other value it couldn't read):
        told to `on_error` (`"traces"`) each time. `kind` names the part."""
        _report(self._config, RequestFailure("traces", None, error))

    def _context_call(
        self, url: str | None, properties: Mapping[str, Any] | None, traceparent: str | None
    ) -> _AgentCall:
        body = {"user_id": self._user_id, "session_id": self._session_id, "request_id": str(uuid.uuid4())}
        body = _maybe_put(body, "url", _present(url))
        body = _maybe_put(body, "group_id", self._group_id)
        body = _maybe_put(body, "properties", None if properties is None else _require_properties(properties))
        sent = _present(traceparent) or _active_traceparent()
        body = _maybe_put(body, "traceparent", sent)
        # With no trace id in the answer, the context names the trace this request told Appcues about.
        fallback = _traceparent_trace_id(sent)

        def read(status: int, payload: Any) -> tuple[Context, RequestFailure | None]:
            if status != 200:
                return _context_result([], [], fallback), RequestFailure("context", status, None)
            given = _read_context(payload)
            if given is None:
                return _context_result([], [], fallback), RequestFailure(
                    "context", 200, ValueError("unreadable response")
                )
            immediate, conditional, trace_id = given
            return _context_result(immediate, conditional, trace_id or fallback), None

        def failed(error: Exception) -> tuple[Context, RequestFailure]:
            return _context_result([], [], fallback), RequestFailure("context", None, error)

        return _AgentCall("context", f"{self._config.host}{_CONTEXT_PATH}", body, read, failed)

    def _tool_call(self, arguments: object, attributes: dict | None, traceparent: str | None) -> _AgentCall:
        body = {
            "user_id": self._user_id,
            "session_id": self._session_id,
            "arguments": arguments,
        }
        body = _maybe_put(body, "attributes", attributes)
        body = _maybe_put(body, "traceparent", _present(traceparent) or _active_traceparent())
        unavailable = ToolCallResult(UNAVAILABLE, True)

        def read(status: int, payload: Any) -> tuple[ToolCallResult, RequestFailure | None]:
            if status != 200:
                return unavailable, RequestFailure("tool", status, None)
            if isinstance(payload, dict) and isinstance(payload.get("text"), str):
                return ToolCallResult(payload["text"], payload.get("is_error") is True), None
            return unavailable, RequestFailure("tool", 200, ValueError("unreadable response"))

        return _AgentCall(
            "tool",
            f"{self._config.host}{_TOOL_PATH}",
            body,
            read,
            lambda error: (unavailable, RequestFailure("tool", None, error)),
        )

    def _write_body(self, name: str) -> dict:
        """What every `track` and `score` sends: the user, the name, the session and its group, and
        the time of the call in integer Unix milliseconds."""
        body = {"user_id": self._user_id, "name": name, "session_id": self._session_id}
        return {**_maybe_put(body, "group_id", self._group_id), "timestamp": int(time.time() * 1000)}


def _agent_headers(config: _Config) -> dict[str, str]:
    return {
        "authorization": f"Bearer {config.app_key}",
        "content-type": "application/json",
        "user-agent": _USER_AGENT,
    }


def _send(config: _Config, call: _AgentCall) -> Any:
    """One call, on the caller's thread: its result, telling `on_error` of a failure. The timeout
    bounds the whole call, a retry included (see `_again`): on the SDK's own transport every socket
    read and write gets at most the time left, slowly arriving headers included; through an `http`
    transport the app passed, it waits by that transport's own timeouts. Not bounded: the DNS
    lookup, and a little over when headers arrive in many small pieces."""
    deadline = time.monotonic() + config.timeout
    try:
        status, body = _tried(config, call, deadline)
    except (httpx.TimeoutException, TimeoutError):
        return _settled(config, call.failed(TimeoutError(f"no answer in {config.timeout:g} s")))
    except Exception as error:
        return _settled(config, call.failed(scrubbed(error, config.app_key)))
    return _settled(config, call.read(status, body))


def _tried(config: _Config, call: _AgentCall, deadline: float) -> tuple[int, Any]:
    try:
        status, body = _post(config, call, deadline, config.timeout)
        if not _again(call, status, deadline):
            return status, body
    except Exception as error:
        if not _again(call, error, deadline):
            raise
    return _post(config, call, deadline, max(0.001, deadline - time.monotonic()))


def _again(call: _AgentCall, outcome: int | Exception, deadline: float) -> bool:
    """Whether to send the request once more, at once: a `context` call that got a connection error
    or a 5xx, with time left. The body is the same, so the `request_id` is too, and Appcues gives
    what the first try was given and counts it once. A timeout isn't retried."""
    if isinstance(outcome, int):
        lost = outcome >= 500
    else:
        timed_out = isinstance(outcome, (httpx.TimeoutException, TimeoutError))
        lost = isinstance(outcome, (httpx.TransportError, OSError)) and not timed_out
    return call.endpoint == "context" and lost and time.monotonic() < deadline


def _post(config: _Config, call: _AgentCall, deadline: float, timeout: float) -> tuple[int, Any]:
    """The answer's status and body, read until `deadline` at most. An `http` transport the app
    passed gets `timeout`."""
    client = config.http.get()
    request = client.build_request(
        "POST", call.url, content=encode(call.body), headers=_agent_headers(config), timeout=timeout
    )
    timeouts = request.extensions["timeout"]

    def time_left(event: str, info: dict) -> None:
        # httpcore's trace hook, called as each step starts, before it reads its timeout.
        if event.endswith(".started"):
            left = max(0.001, deadline - time.monotonic())
            for step in ("connect", "read", "write", "pool"):
                timeouts[step] = left

    request.extensions["trace"] = time_left
    with untraced(), call_deadline(deadline):
        response = client.send(request, stream=True)
        try:
            chunks = []
            for chunk in response.iter_bytes():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no answer in {config.timeout:g} s")
                chunks.append(chunk)
        finally:
            response.close()
    # The chunks are already decoded (gzip, say): the rebuilt answer mustn't claim an encoding.
    headers = [(name, value) for name, value in response.headers.items() if name.lower() != "content-encoding"]
    whole = httpx.Response(response.status_code, headers=headers, content=b"".join(chunks))
    return response.status_code, read_or_none(whole)


def _settled(config: _Config, outcome: tuple[Any, RequestFailure | None]) -> Any:
    result, failure = outcome
    if failure is not None:
        _report(config, failure)
    return result


def _write(config: _Config, endpoint: Write, body: dict) -> None:
    """Queue a write. The body is copied now, so it holds the caller's values as they are at the
    call (nested lists and dicts changed later). A full queue drops the write and reports it."""
    url = config.host + _WRITE_PATH.format(endpoint)
    try:
        body = copy.deepcopy(body)
        queued = config.writer.submit(lambda: _post_write(config, endpoint, url, body), endpoint)
    except Exception as error:  # a value that can't be copied, or a write at interpreter shutdown
        _report(config, RequestFailure(endpoint, None, error))
        return
    if not queued:
        _report(
            config,
            RequestFailure(endpoint, None, RuntimeError(f"write dropped: {_QUEUE_SIZE} writes are already waiting")),
        )


def _post_write(config: _Config, endpoint: Write, url: str, body: dict) -> None:
    """Send one write, never retried. A 4xx records nothing, so it is reported like any failure."""
    try:
        with untraced():
            response = config.http.get().post(
                url, content=encode(body), headers=_agent_headers(config), timeout=_WRITE_TIMEOUT
            )
        status = response.status_code
    except Exception as error:
        _report(config, RequestFailure(endpoint, None, scrubbed(error, config.app_key)))
        return
    if not 200 <= status < 300:
        _report(config, RequestFailure(endpoint, status, _refusal(response, config.app_key)))


# How much of Appcues' message about a refused write goes to `on_error`.
_MAX_MESSAGE = 300
# Control characters (C0, DEL, C1), the Unicode line and paragraph separators, and the bidi
# controls: in a message that reaches log lines, a line break, an escape sequence or reordered text
# could forge or hide one, so each becomes a space.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]")


def _refusal(response: httpx.Response, app_key: str) -> Exception | None:
    """Appcues' reason for refusing a write (a 4xx's `{"message": ...}`): the key and its secret
    scrubbed, each
    control character made a space, then cut to `_MAX_MESSAGE` characters. None when it gave none,
    or a body that can't be read (the status is still reported)."""
    if not 400 <= response.status_code < 500:
        return None
    payload = read_or_none(response)
    message = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(message, str) or not message:
        return None
    secret = app_key.partition(":")[2]  # the full key first, then the secret on its own
    text = _CONTROL.sub(" ", str(scrubbed(RuntimeError(message), app_key, secret)))
    return RuntimeError(text[:_MAX_MESSAGE])


def init(
    app_key: str | None = None,
    *,
    endpoint: str | None = None,
    timeout: float | None = None,
    on_error: Callable[[RequestFailure], None] | None = None,
    http: httpx.BaseTransport | None = None,
    enabled: bool | None = True,
) -> Client:
    """Create a client for one agent app. Nothing runs until it is used.

    `app_key` is the app's key, `<app_id>:<secret>`: keep it on your server. Unset, None or blank,
    the client is off, silently: turns run your code with no span, `context` returns no items,
    `handle_tool_call` its unavailable result, and nothing is sent.
    `endpoint` is Appcues' host, `https://otlp.appcues.net` unless given (EU:
    `https://otlp.eu.appcues.net`). `timeout` is the most `context` (its retry included) and
    `handle_tool_call` wait in all, in seconds (default 3, at most 60). One set too low can lose
    items: Appcues may have answered, and counted them, after the SDK stopped waiting.
    `enabled=False` is a kill switch: the client is off, silently, with the key left in place.
    `on_error` hears each failure; with none, it is a warning on the `appcues_agent` logger. `http` is an httpx transport for `context`, the tool and the writes (a
    proxy, or a test fake); span exports go over `requests` and honour `HTTPS_PROXY`.

    No option value raises. A key that isn't `<app_id>:<secret>` in printable ASCII with no
    whitespace, an endpoint that isn't an `http://` or `https://` base URL (with no
    `user:password@`, query or fragment), or an `enabled` that isn't a bool turns the client off; a bad
    `timeout` gets the default. Each is told at that `init` (`endpoint="init"`), never with the key; nothing
    is told without a key. Only code mistakes raise: an `on_error` that can't be called, or an
    `http` that isn't a sync httpx transport."""
    if http is not None and not isinstance(http, httpx.BaseTransport):
        raise TypeError(f"http must be an httpx.BaseTransport, not {type(http).__name__}")
    return Client(_config(app_key, endpoint, timeout, on_error, http, enabled))


def _config(
    app_key: object,
    endpoint: object,
    timeout: object,
    on_error: Callable[[RequestFailure], None] | None,
    transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None,
    enabled: object = True,
) -> _Config:
    """The one check of the options, at init. No value raises: a bad one turns the client off (the
    key, `endpoint`, `enabled`) or gets the default (`timeout`), and is told at this init. Without a key,
    or with `enabled=False`, nothing is told. Only code mistakes raise: a hook that can't be called."""
    if on_error is not None and not callable(on_error):
        raise TypeError(f"on_error must be a function, not {type(on_error).__name__}")
    key = app_key.strip() if isinstance(app_key, str) else app_key
    missing = key is None or key == ""
    key_ok = isinstance(key, str) and _KEY.fullmatch(key) is not None
    host = _endpoint(endpoint)
    timeout_ok = timeout is None or (
        isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < timeout <= _MAX_TIMEOUT
    )
    enabled_ok = enabled is None or isinstance(enabled, bool)
    on = enabled is not False and enabled_ok and not missing and key_ok and host is not None
    config = _Config(
        app_key=key if on else "",  # type: ignore[arg-type]
        app_id=str(key).partition(":")[0] if on else "",
        host=host or "",
        timeout=float(timeout) if timeout_ok and timeout is not None else _DEFAULT_TIMEOUT,  # type: ignore[arg-type]
        on_error=on_error,
        transport=transport,
        http=_SyncHttp(transport if isinstance(transport, httpx.BaseTransport) else None),
        writer=_Writer(),
        running=_fork_safe(RunningTurns()),
        disabled=not on,
    )
    if on:
        _watch_forks()
    if missing or enabled is False:
        return config  # off, silently
    problems = [
        (enabled_ok, "enabled must be True or False, so Appcues is off"),
        (key_ok, "app_key must be <app_id>:<secret> in printable ASCII with no whitespace, so Appcues is off"),
        (
            host is not None,
            "endpoint must be an http:// or https:// base URL with no user:password@, query or fragment, so Appcues is off",
        ),
        (
            timeout_ok,
            f"timeout must be a number of seconds above 0 and at most {_MAX_TIMEOUT:g}, so {_DEFAULT_TIMEOUT:g} is used",
        ),
    ]
    for ok, problem in problems:
        if not ok:
            _report(config, RequestFailure("init", None, ValueError(problem)))
    return config


# `<app_id>:<secret>`, both non-empty, in printable ASCII with no whitespace: an HTTP library's
# error about a header it refused could otherwise quote the key.
_KEY = re.compile(r"[!-9;-~]+:[!-~]+")
# The longest `timeout` taken, in seconds: a longer one is a mistake (minutes, or milliseconds).
_MAX_TIMEOUT = 60.0


def _endpoint(endpoint: object) -> str | None:
    """The host requests go to: the US host when no endpoint is given (unset, None or blank, checked
    before anything is trimmed off, so `"/"` is not blank), else the endpoint without a trailing
    `/`. None for one that isn't a base URL: `http://` or `https://`, a host and an optional path,
    with no whitespace, `user:password@` (an error report could quote it), query or fragment (the
    SDK appends its paths). The client is then off, with no host at all. Nothing deeper is checked:
    a stranger URL fails at its first request, reported like any network error."""
    if endpoint is None or (isinstance(endpoint, str) and not endpoint.strip()):
        return _DEFAULT_ENDPOINT
    if not isinstance(endpoint, str) or not _BASE_URL.fullmatch(endpoint.strip()):
        return None
    return endpoint.strip().rstrip("/")


# A base URL: the scheme, a host (no `user:password@`) and an optional path, no query or fragment.
_BASE_URL = re.compile(r"https?://[^/?#@\s]+(/[^?#\s]*)?", re.IGNORECASE)


def _fork_safe(item: RunningTurns) -> RunningTurns:
    _FORK_SAFE.add(item)
    return item


def _report(config: _Config, failure: RequestFailure) -> None:
    """Tell `on_error`, and never let it break the caller. With none, log a warning."""
    if config.on_error is None:
        if failure.endpoint in _NOT_REQUESTS:
            _logger.warning("Appcues %s: %s", failure.endpoint, failure.error)
            return
        if failure.status is None:
            detail = f"{type(failure.error).__name__}: {failure.error}"
        else:  # Appcues' reason for a refused write, already free of the key, follows the status
            detail = f"status {failure.status}" + (f": {failure.error}" if failure.error is not None else "")
        _logger.warning("Appcues %s request failed: %s", failure.endpoint, detail)
        return
    try:
        config.on_error(failure)
    except Exception:
        pass


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


def _bounded(timeout: float | None, call: Callable[[], object]) -> None:
    """`call()`, waiting at most `timeout` seconds (OpenTelemetry's `force_flush` ignores its own),
    and never raising. Past the timeout it goes on on its own thread."""
    if timeout is None:
        _quietly(call)
        return
    _started(call).join(timeout)


def _started(call: Callable[[], object]) -> threading.Thread:
    """`call()` on a thread of its own, started, never raising."""
    thread = threading.Thread(target=_quietly, args=(call,), name="appcues-agent-flush", daemon=True)
    thread.start()
    return thread


def _quietly(call: Callable[[], object]) -> None:
    try:
        call()
    except Exception:
        pass


def _read_context(
    body: object,
) -> tuple[list[dict], list[dict], str | None] | None:
    """A context response's items and trace id, or None when it can't be read. Items of a
    type this SDK doesn't know are skipped."""
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        return None
    items = [item for item in body["items"] if isinstance(item, dict)]
    immediate = _items([item for item in items if item.get("type") == "immediate"], _immediate_item)
    conditional = _items([item for item in items if item.get("type") == "conditional"], _conditional_item)
    return immediate, conditional, _present(body.get("trace_id"))


def _items(items: list, read: Callable[[object], dict | None]) -> list[dict]:
    return [item for item in map(read, items) if item is not None]


def _immediate_item(item: object) -> dict | None:
    if isinstance(item, dict) and _present(item.get("id")) and isinstance(item.get("body"), str):
        return {"id": item["id"], "body": item["body"]}
    return None


def _conditional_item(item: object) -> dict | None:
    if not isinstance(item, dict) or not _present(item.get("id")):
        return None
    condition = item.get("condition")
    return {
        "id": item["id"],
        "condition": condition if isinstance(condition, str) else None,
    }


def _id_problem(value: object, name: str) -> str | None:
    if not isinstance(value, str):
        return f"{name} must be a string, not {type(value).__name__}"
    return None if value else f"{name} must not be empty"


def _context_result(immediate_items: list[dict], conditional_items: list[dict], trace_id: str | None) -> Context:
    immediate = [ImmediateItem(item["id"], item["body"]) for item in immediate_items]
    conditional = [ConditionalItem(item["id"], item["condition"]) for item in conditional_items]
    return Context(immediate, conditional, context_text(immediate, conditional), trace_id)


def _active_span_context() -> trace.SpanContext | None:
    span_context = trace.get_current_span().get_span_context()
    return span_context if span_context.is_valid else None


_TRACE_ID = re.compile(r"[0-9a-f]{32}")


def _traceparent_trace_id(traceparent: str | None) -> str | None:
    """The trace id of a W3C traceparent, or None when there is none or it is malformed."""
    parts = traceparent.split("-") if isinstance(traceparent, str) else []
    if len(parts) == 4 and _TRACE_ID.fullmatch(parts[1]) and parts[1] != "0" * 32:
        return parts[1]
    return None


def _active_traceparent() -> str | None:
    """The active span as a W3C traceparent, or None when there is none."""
    span_context = _active_span_context()
    if span_context is None:
        return None
    trace_id = trace.format_trace_id(span_context.trace_id)
    span_id = trace.format_span_id(span_context.span_id)
    return f"00-{trace_id}-{span_id}-{span_context.trace_flags:02x}"


def _require_string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _require_properties(value: object) -> dict:
    """The properties as a plain dict: any `Mapping` (a dict, `MappingProxyType`, `UserDict`) is
    taken and copied. Anything else, a pydantic model included, raises."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("properties must be a dict or another Mapping")
    return dict(value)


def _stringify_keys(mapping: Mapping | None) -> dict:
    return {str(key): value for key, value in (mapping or {}).items()}


def _maybe_put(mapping: dict, key: str, value: object) -> dict:
    if value is None or value == "":
        return mapping
    return {**mapping, key: value}


def _score_target_problem(trace_id: object, span_id: object) -> str | None:
    """Why `score`'s ids can't be sent, or None when they can. Absent ids make a session score."""
    if trace_id is _UNSET:
        return None if span_id is _UNSET else "a score's span_id needs a trace_id"
    if trace_id is None:
        return "the score's trace_id is None (is tracing on?)"
    if not isinstance(trace_id, str) or not _TRACE_ID.fullmatch(trace_id) or not trace_id.strip("0"):
        return "the score's trace_id is not 32 lowercase hex characters, not all zeros"
    if span_id is _UNSET:
        return None
    if span_id is None:
        return "the score's span_id is None (is tracing on?)"
    if not isinstance(span_id, str) or not _SPAN_ID.fullmatch(span_id) or not span_id.strip("0"):
        return "the score's span_id is not 16 lowercase hex characters, not all zeros"
    return None


def _data_type_problem(data_type: str, value: object, label: str | None) -> str | None:
    """Why an explicit `data_type` doesn't fit the score, as Appcues would refuse it, or None."""
    if data_type == "boolean" and not isinstance(value, bool):
        return "a boolean score needs a boolean value"
    if data_type == "numeric" and (value is None or isinstance(value, bool)):
        return "a numeric score needs a numeric value that isn't a boolean"
    if data_type == "categorical" and (value is not None or label is None):
        return "a categorical score needs a label and no value"
    return None


def _present(value: object) -> str | None:
    return value if isinstance(value, str) and value != "" else None
