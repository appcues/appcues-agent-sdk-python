"""The asyncio client: the same calls as `Client`, for apps that run on an event loop (FastAPI,
LangGraph, the OpenAI Agents SDK).

Await the calls that wait for something (`context`, `handle_tool_call`, `flush`, `shutdown`).
The calls that only send (`identify`, `group`, `track`, `score`) queue in the background and
return at once, as in Segment or PostHog.

`context` and `handle_tool_call` are natively async on `httpx.AsyncClient`, with a deadline of
`timeout` on the whole call. `async with session.turn()` runs a turn."""

from __future__ import annotations

import asyncio
import time
import weakref
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import httpx

from appcues_agent._http import encode, read_or_none, scrubbed, untraced
from appcues_agent._sdk import (
    _FLUSH_TIMEOUT,
    _UNSET,
    Client,
    Context,
    RequestFailure,
    Session,
    ShouldExportSpan,
    ToolCallResult,
    _again,
    _agent_headers,
    _AgentCall,
    _config,
    _settled,
)
from appcues_agent._turn import Span, Turn, TurnScope, current_runner

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor


class AsyncClient:
    def __init__(self, client: Client) -> None:
        self._client = client
        # One `httpx.AsyncClient` per event loop: its connections belong to the loop that made them.
        # Held weakly by loop, so a loop that goes away takes its client with it.
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
            weakref.WeakKeyDictionary()
        )
        # Closes still running past a shutdown's time limit: held so they finish on their loop
        # rather than being cancelled or collected half-done.
        self._closing: set[asyncio.Task] = set()

    @property
    def app_id(self) -> str:
        return self._client.app_id

    def session(self, user_id: str, *, session_id: str, group_id: str | None = None) -> AsyncSession:
        """As `Client.session`: the handle for one conversation, with no I/O."""
        return AsyncSession(self._client.session(user_id, session_id=session_id, group_id=group_id), self)

    def identify(self, user_id: str, properties: Mapping[str, Any] | None = None) -> None:
        """As `Client.identify`. Not awaited: it only sends, so it queues in the background and returns at once."""
        self._client.identify(user_id, properties)

    def group(self, user_id: str, group_id: str, properties: Mapping[str, Any] | None = None) -> None:
        """As `Client.group`. Not awaited: it only sends, so it queues in the background and returns at once."""
        self._client.group(user_id, group_id, properties)

    def track(
        self, user_id: str, name: str, properties: Mapping[str, Any] | None = None, *, group_id: str | None = None
    ) -> None:
        """As `Client.track`. Not awaited: it only sends, so it queues in the background and returns at once."""
        self._client.track(user_id, name, properties, group_id=group_id)

    def span_processor(self, *, should_export_span: ShouldExportSpan | None = None) -> SpanProcessor:
        """As `Client.span_processor`."""
        return self._client.span_processor(should_export_span=should_export_span)

    def start_tracing(self, *, service_name: str = "agent", should_export_span: ShouldExportSpan | None = None) -> bool:
        """As `Client.start_tracing`."""
        return self._client.start_tracing(service_name=service_name, should_export_span=should_export_span)

    async def flush(self, timeout: float | None = _FLUSH_TIMEOUT) -> None:
        """As `Client.flush`. Await it: it waits for something. A disabled client's returns at once,
        starting no thread."""
        if self._client._config.disabled:
            return
        await asyncio.to_thread(self._client.flush, timeout)

    async def shutdown(self, timeout: float | None = _FLUSH_TIMEOUT) -> None:
        """As `Client.shutdown`. Await it: it waits for something."""
        if self._client._config.disabled:
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        # Run on a worker thread. Other tasks' turn blocks are waited for; this task's own aren't,
        # since one may be awaiting this.
        await asyncio.to_thread(self._client._shutdown, timeout, current_runner())
        # This loop's client is closed; another loop's can't be awaited from here, so it is let go.
        http = self._clients.pop(asyncio.get_running_loop(), None)
        self._clients.clear()
        if http is not None:
            # Waited for within the same time limit. A close still running when it runs out isn't
            # cancelled: it goes on in the background on this loop, held until it finishes.
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            closing = asyncio.ensure_future(_quietly_close(http))
            self._closing.add(closing)
            closing.add_done_callback(self._closing.discard)
            await asyncio.wait({closing}, timeout=remaining)

    def _async_http(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        http = self._clients.get(loop)
        if http is None:
            # A pooled client holds its loop (through its connections), so an entry wouldn't die
            # with the loop on its own: let go of the clients of loops that have closed (with
            # `asyncio.run` per job, every earlier one), so they and their sockets are freed.
            for old in [old for old in self._clients if old.is_closed()]:
                del self._clients[old]
            transport = self._client._config.transport
            http = httpx.AsyncClient(
                transport=transport if isinstance(transport, httpx.AsyncBaseTransport) else None,
                follow_redirects=False,
            )
            self._clients[loop] = http
        return http


class AsyncSession:
    """One conversation of one user. Await the calls that wait for something (`context`,
    `handle_tool_call`). The calls that only send (`track`, `score`) queue in the background and
    return at once, as in Segment or PostHog."""

    def __init__(self, session: Session, client: AsyncClient) -> None:
        self._session = session
        self._client = client

    @property
    def user_id(self) -> str:
        return self._session.user_id

    @property
    def session_id(self) -> str:
        return self._session.session_id

    @property
    def group_id(self) -> str | None:
        return self._session.group_id

    def track(self, name: str, properties: Mapping[str, Any] | None = None, *, turn: Turn | None = None) -> None:
        """As `Session.track`. Not awaited: it only sends, so it queues in the background and returns at once."""
        self._session.track(name, properties, turn=turn)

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
        """As `Session.score`. Not awaited: it only sends, so it queues in the background and returns at once."""
        self._session.score(
            name,
            trace_id=trace_id,
            span_id=span_id,
            value=value,
            label=label,
            data_type=data_type,
            source=source,
            scorer=scorer,
            comment=comment,
            retract=retract,
        )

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
        """As `Session.start_mcp_tool_call`."""
        return self._session.start_mcp_tool_call(
            tool,
            client_name=client_name,
            client_version=client_version,
            protocol_version=protocol_version,
            arguments=arguments,
            metadata=metadata,
        )

    def turn(self, *, input: object = None, metadata: dict | None = None) -> TurnScope:
        """As `Session.turn`: `async with session.turn(input=message) as turn:`."""
        return self._session.turn(input=input, metadata=metadata)

    def start_turn(self, *, input: object = None, metadata: dict | None = None) -> Turn:
        """As `Session.start_turn`: not awaited, and `turn.end()` and `turn.fail()` aren't either."""
        return self._session.start_turn(input=input, metadata=metadata)

    async def context(
        self,
        *,
        url: str | None = None,
        properties: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> Context:
        """As `Session.context`. Await it: it waits for Appcues' answer, at most the timeout."""
        if self._session._disabled:
            return self._session.context()
        return await self._send(self._session._context_call(url, properties, traceparent))

    async def handle_tool_call(
        self, arguments: object, *, attributes: dict | None = None, traceparent: str | None = None
    ) -> ToolCallResult:
        """As `Session.handle_tool_call`. Await it: it waits for Appcues' answer, at most the
        timeout."""
        if self._session._disabled:
            return self._session.handle_tool_call(arguments)
        return await self._send(self._session._tool_call(arguments, attributes, traceparent))

    async def _send(self, call: _AgentCall) -> Any:
        config = self._session._config
        try:
            with untraced():  # set before wait_for: its task copies the context as it is now
                response = await asyncio.wait_for(self._tried(call), config.timeout)
        except TimeoutError:
            return _settled(config, call.failed(TimeoutError(f"no answer in {config.timeout:g} s")))
        except Exception as error:
            return _settled(config, call.failed(scrubbed(error, config.app_key)))
        return _settled(config, call.read(response.status_code, read_or_none(response)))

    async def _tried(self, call: _AgentCall) -> httpx.Response:
        deadline = time.monotonic() + self._session._config.timeout
        try:
            response = await self._post(call)
            if not _again(call, response.status_code, deadline):
                return response
        except Exception as error:
            if not _again(call, error, deadline):
                raise
        return await self._post(call)

    async def _post(self, call: _AgentCall) -> httpx.Response:
        config = self._session._config
        return await self._client._async_http().post(
            call.url, content=encode(call.body), headers=_agent_headers(config), timeout=config.timeout
        )


def init_async(
    app_key: str | None = None,
    *,
    endpoint: str | None = None,
    timeout: float | None = None,
    on_error: Callable[[RequestFailure], None] | None = None,
    http: httpx.AsyncBaseTransport | None = None,
    enabled: bool | None = True,
) -> AsyncClient:
    """Create an asyncio client. The options are those of `init`. `http` is an httpx transport
    for `context` and the tool. The writes are sent from background threads, so they use it only
    when it also serves blocking requests, as `httpx.MockTransport` does: an async-only
    transport such as `httpx.AsyncHTTPTransport(proxy=...)` doesn't carry them, and they go
    direct (or through `HTTPS_PROXY`). For a proxy, set `HTTPS_PROXY`, which covers the calls,
    the writes and the span exports. Span exports never use `http`. An `http` transport passed
    here serves one event loop: an `httpx.AsyncHTTPTransport` keeps its connections on the loop
    that first used it and fails on another (a second `asyncio.run()`), so a process that runs
    several loops should leave `http` out and use `HTTPS_PROXY` for a proxy."""
    if http is not None and not isinstance(http, httpx.AsyncBaseTransport):
        raise TypeError(f"http must be an httpx.AsyncBaseTransport, not {type(http).__name__}")
    return AsyncClient(Client(_config(app_key, endpoint, timeout, on_error, http, enabled)))


async def _quietly_close(http: httpx.AsyncClient) -> None:
    try:
        await http.aclose()
    except Exception:
        pass
