from __future__ import annotations

import contextlib
import contextvars
import json
import re
import time
from collections.abc import Iterator
from typing import Any

import httpcore
import httpx
from opentelemetry import context


def encode(body: dict) -> bytes:
    return json.dumps(body).encode()


def read(response: httpx.Response) -> Any:
    """The response's JSON, `{}` for an empty body, or its text when it isn't JSON."""
    text = response.text
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def read_or_none(response: httpx.Response) -> Any:
    """As `read`, but None for a body that can't be read at all (JSON nested too deep), so the
    status is still reported."""
    try:
        return read(response)
    except Exception:
        return None


# OpenTelemetry's standard "suppress instrumentation" key: HTTP instrumentations (httpx, requests)
# make no span for a request sent under it. Private in the API, so it is read defensively.
_SUPPRESS = getattr(context, "_SUPPRESS_INSTRUMENTATION_KEY", None)


# The monotonic time a sync call must be done by, while it runs; None elsewhere (the writes).
_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("appcues_agent_deadline", default=None)


@contextlib.contextmanager
def call_deadline(at: float) -> Iterator[None]:
    """Every socket step of the SDK's own transport, on this thread, gets at most the time left."""
    token = _DEADLINE.set(at)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _time_left(timeout: float | None) -> float | None:
    at = _DEADLINE.get()
    if at is None:
        return timeout
    left = max(0.001, at - time.monotonic())
    return left if timeout is None else min(timeout, left)


class _DeadlineStream(httpcore.NetworkStream):
    """A socket whose every read and write waits at most the time left. httpcore gives each read
    of a response's headers the timeout it had when the headers started, so headers sent a line
    at a time could run on well past it; this bounds the whole wait."""

    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, _time_left(timeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, _time_left(timeout))

    def close(self) -> None:
        self._inner.close()

    def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None) -> Any:
        return _DeadlineStream(self._inner.start_tls(ssl_context, server_hostname, _time_left(timeout)))

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _DeadlineBackend(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend) -> None:
        self._inner = inner

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        return _DeadlineStream(self._inner.connect_tcp(host, port, _time_left(timeout), local_address, socket_options))

    def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Any = None
    ) -> httpcore.NetworkStream:
        return _DeadlineStream(self._inner.connect_unix_socket(path, _time_left(timeout), socket_options))

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


def bound_by_deadline(client: httpx.Client) -> None:
    """Give the sockets of the client's own transports (the default one and any proxy's) the
    deadline of the call they serve. It reaches into internals of httpx and httpcore:
    `httpx.Client._transport` and `httpx.Client._mounts` (the transports), each
    `httpx.HTTPTransport._pool` (an `httpcore.ConnectionPool` or proxy pool), and that pool's
    `_network_backend`, which it wraps. If those ever change shape the client is left as it is,
    each step still bounded by the time left when it starts; the test
    `test_the_sdks_own_transport_bounds_every_socket_step_by_the_deadline` fails then, so CI (the
    current and floor jobs) catches it instead of the timeout loosening unnoticed."""
    try:
        transports = [client._transport, *client._mounts.values()]
        for transport in transports:
            pool = getattr(transport, "_pool", None)
            backend = getattr(pool, "_network_backend", None)
            if isinstance(backend, httpcore.NetworkBackend) and not isinstance(backend, _DeadlineBackend):
                pool._network_backend = _DeadlineBackend(backend)  # type: ignore[union-attr]
    except Exception:
        pass


@contextlib.contextmanager
def untraced() -> Iterator[None]:
    """Run the SDK's own requests to Appcues with HTTP instrumentation off, so an app's httpx or
    requests instrumentor doesn't record them as spans inside the turn (and send them on). The
    turn's traceparent still goes in the body: only the local client span is skipped."""
    if _SUPPRESS is None:
        yield
        return
    token = context.attach(context.set_value(_SUPPRESS, True))
    try:
        yield
    finally:
        context.detach(token)


# A credential after an auth scheme, as an HTTP library may quote a header it refused (h11's
# "Illegal header value b'Bearer <token>\\n'").
_CREDENTIAL = re.compile(r"\b(Bearer|Basic)\s+[^\s'\"]+", re.IGNORECASE)


def scrubbed(error: Exception, *secrets: str | None) -> Exception:
    """The error with its message only, and with no credential in it. httpx's errors hold the
    request, key included, and a refused header's text may quote the key, so
    any `secrets` given and anything after `Bearer ` or `Basic ` is redacted. The chain is dropped
    too: an exception raised from another may quote a credential in its cause."""
    message = _redacted(str(error), secrets)
    chained = error.__cause__ is not None or error.__context__ is not None
    if not isinstance(error, httpx.HTTPError) and message == str(error) and not chained:
        return error
    fresh: Exception
    try:
        fresh = type(error)(message)
        if str(fresh) != message:
            raise TypeError
    except Exception:
        fresh = ConnectionError(f"{type(error).__name__}: {message}")
    fresh.__cause__ = None
    fresh.__context__ = None
    fresh.__suppress_context__ = True
    return fresh


def _redacted(text: str, secrets: tuple[str | None, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "<redacted>")
    return _CREDENTIAL.sub(lambda match: f"{match.group(1)} <redacted>", text)
