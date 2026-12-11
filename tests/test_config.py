"""The options and their one check at init: no key is off and silent, a bad value is
reported once and never raises, and nothing runs until the app uses the SDK."""

import logging
import os
import pathlib
import socket
import subprocess
import sys
import textwrap
import time

import httpx
import pytest
from conftest import FakeHttp

from appcues_agent import init, init_async

KEY = "app-1:secret"
LOCAL = "http://127.0.0.1:9"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def config_of(client):
    return client._config if hasattr(client, "_config") else client._client._config


def made(make, **options):
    errors = []
    client = make(on_error=errors.append, **options)
    return config_of(client), [str(error.error) for error in errors if error.endpoint == "init"], errors


MAKERS = pytest.mark.parametrize("make", [init, init_async])


@MAKERS
def test_no_key_is_off_and_silent_whatever_else_is_wrong(make, caplog):
    caplog.set_level(logging.WARNING, logger="appcues_agent")
    for key in (None, "", "   "):
        config, reports, errors = made(make, app_key=key, endpoint="ftp://x", timeout=-1, enabled="false")
        assert config.disabled and errors == []
    assert caplog.records == []


@MAKERS
def test_a_key_is_trimmed_and_must_be_printable_ascii_app_id_colon_secret_with_no_whitespace(make):
    config, reports, _ = made(make, app_key="  app-1:se:cret\n", endpoint=LOCAL)
    assert (config.disabled, config.app_key, config.app_id, reports) == (False, "app-1:se:cret", "app-1", [])
    for key in ("nocolon", ":hunter2", "zqx:", "zqx:hun ter2", "zqx:hünter2", "zqx:hun\x00ter2", 42):
        config, reports, _ = made(make, app_key=key, endpoint=LOCAL)
        assert config.disabled and (config.app_key, config.app_id) == ("", "")
        assert reports == ["app_key must be <app_id>:<secret> in printable ASCII with no whitespace, so Appcues is off"]


@pytest.mark.real_host_config  # the default host itself, never sent to
@MAKERS
def test_an_endpoint_must_be_an_http_base_url_with_no_credentials_query_or_fragment(make):
    for endpoint, host in [
        (None, "https://otlp.appcues.net"),
        ("  ", "https://otlp.appcues.net"),
        (" https://otlp.eu.appcues.net/ ", "https://otlp.eu.appcues.net"),
        ("http://h.test:8080/base/", "http://h.test:8080/base"),
        ("https://h.test/a@b", "https://h.test/a@b"),  # an @ in the path is no credential
    ]:
        config, reports, _ = made(make, app_key=KEY, endpoint=endpoint, http=FakeHttp().transport)
        assert (config.disabled, config.host, reports) == (False, host, [])
    bad = ["otlp.example.test", "ftp://h.test", 5, "https://user:s3cr3t@h.test", "http://@h.test/x", "https://"]
    bad += [
        "https://ho st",
        "https://h.test/a b",
        "/",
        " / ",
        "https://h.test?region=eu",
        "https://h.test/base?x=1",
        "https://h.test#eu",
        "https://h.test/#",
    ]
    for endpoint in bad:  # "/" is not blank: blank is checked before anything is trimmed
        config, reports, _ = made(make, app_key=KEY, endpoint=endpoint)
        assert config.disabled and config.host == ""  # off, with no host at all
        assert reports == [
            "endpoint must be an http:// or https:// base URL with no user:password@, query or fragment, so Appcues is off"
        ]
        assert not any("s3cr3t" in report for report in reports)


@MAKERS
def test_a_timeout_is_seconds_above_0_and_at_most_60_else_the_default_is_used(make):
    for timeout, seconds in [(None, 3.0), (0.25, 0.25), (60, 60.0)]:
        config, reports, _ = made(make, app_key=KEY, endpoint=LOCAL, timeout=timeout)
        assert (config.disabled, config.timeout, reports) == (False, seconds, [])
    for timeout in (0, -1, 60.5, 10**400, float("nan"), float("inf"), "3", True):
        config, reports, _ = made(make, app_key=KEY, endpoint=LOCAL, timeout=timeout)
        assert (config.disabled, config.timeout) == (False, 3.0)
        assert reports == ["timeout must be a number of seconds above 0 and at most 60, so 3 is used"]


@MAKERS
def test_enabled_is_a_kill_switch_that_fails_closed(make):
    for enabled, off in [(True, False), (None, False), (False, True)]:
        config, reports, _ = made(make, app_key=KEY, endpoint=LOCAL, enabled=enabled)
        assert (config.disabled, reports) == (off, [])
    assert config.app_key == ""  # off: the key is never used
    for enabled in ("false", "true", 0, 1):
        config, reports, _ = made(make, app_key=KEY, endpoint=LOCAL, enabled=enabled)
        assert config.disabled and reports == ["enabled must be True or False, so Appcues is off"]


def test_each_problem_is_told_once_to_the_hook_or_else_one_log_line(caplog):
    caplog.set_level(logging.WARNING, logger="appcues_agent")
    _, reports, errors = made(init, app_key="bad key", endpoint="ftp://x", timeout=0)
    assert len(reports) == len(errors) == 3
    client = init("bad key", endpoint=LOCAL)
    [record] = [record for record in caplog.records if record.name == "appcues_agent"]
    assert "app_key must be" in record.getMessage() and "bad key" not in record.getMessage()
    client.session("user-1", session_id="s").context()  # nothing more, ever, from an off client
    assert len([record for record in caplog.records if record.name == "appcues_agent"]) == 1


def test_only_code_mistakes_raise():
    with pytest.raises(TypeError, match="on_error"):
        init(KEY, on_error="log")
    with pytest.raises(TypeError, match="http"):
        init(KEY, http=httpx.AsyncHTTPTransport())
    with pytest.raises(TypeError, match="http"):
        init_async(KEY, http=httpx.HTTPTransport())
    with pytest.raises(TypeError, match="http"):
        init(KEY, http="nope")
    mock = httpx.MockTransport(lambda request: httpx.Response(200))  # serves both
    init(KEY, endpoint=LOCAL, http=mock)
    init_async(KEY, endpoint=LOCAL, http=mock)


def run_python(code, timeout=30, env=None):
    clean = {key: value for key, value in os.environ.items() if not key.startswith(("APPCUES_", "OTEL_"))}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=ROOT,
        env={**clean, **(env or {})},
    )


def test_a_plain_import_runs_nothing():
    # No env reads of its own, no threads, no exit or fork hooks, no tracing stack. The one read
    # left is OpenTelemetry's API choosing its context (OTEL_PYTHON_CONTEXT), which the turns use.
    result = run_python(
        """
        import atexit, os, sys, threading
        reads, hooks, forks = [], [], []
        environ = type(os.environ)
        get, has = environ.__getitem__, environ.__contains__
        environ.__getitem__ = lambda self, key: (reads.append(key), get(self, key))[1]
        environ.__contains__ = lambda self, key: (reads.append(key), has(self, key))[1]
        import asyncio, httpx, logging, subprocess  # the stdlib and httpx's own, before measuring
        import opentelemetry.trace
        reads.clear()
        register, at_fork = atexit.register, os.register_at_fork
        atexit.register = lambda f, *a, **k: (hooks.append(f), register(f, *a, **k))[1]
        os.register_at_fork = lambda **k: (forks.append(k), at_fork(**k))[1]
        import appcues_agent
        loaded = [m for m in sys.modules if m.startswith(("opentelemetry.sdk", "opentelemetry.exporter", "requests", "google"))]
        print(sorted(set(reads)), hooks, forks, threading.active_count(), loaded)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[] [] [] 1 []"


def test_a_disabled_client_starts_nothing():
    # A fresh process: no thread, no fork hook, no tracer provider, from any of its calls.
    result = run_python(
        f"""
        import asyncio, threading
        from opentelemetry import trace
        import appcues_agent
        from appcues_agent import _sdk
        for client in (appcues_agent.init(None), appcues_agent.init("{KEY}", enabled=False)):
            assert type(client.span_processor()).__name__ == "NoopProcessor"
            assert client.start_tracing() is False
            session = client.session("user-1", session_id="s")
            with session.turn(input="hi"):
                session.track("Checked out")
            client.flush(1)
            client.shutdown(1)
        async_client = appcues_agent.init_async(None)
        asyncio.run(async_client.session("user-1", session_id="s").context())
        print(threading.active_count(), _sdk._fork_hook, type(trace.get_tracer_provider()).__name__)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1 False ProxyTracerProvider"


def test_exit_is_bounded_when_the_endpoint_never_answers():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)  # accepts, never answers
    try:
        started = time.monotonic()
        result = run_python(
            f"""
            import appcues_agent
            client = appcues_agent.init("{KEY}", endpoint="http://127.0.0.1:{listener.getsockname()[1]}")
            assert client.start_tracing() is True
            from opentelemetry import trace
            trace.get_tracer("app").start_span("gen_ai.call", attributes={{"gen_ai.operation.name": "chat"}}).end()
            """
        )
        took = time.monotonic() - started
    finally:
        listener.close()
    assert result.returncode == 0, result.stderr
    assert took < 5, took  # the SDK's own exit flush waits at most 2 s, not the exporter's 10 s and retries


def test_a_disabled_async_clients_flush_and_shutdown_start_no_thread(monkeypatch):
    import asyncio

    started = []
    monkeypatch.setattr(asyncio, "to_thread", lambda *args, **kwargs: started.append(args))

    async def main():
        for client in (init_async(None, endpoint=LOCAL), init_async(KEY, endpoint=LOCAL, enabled=False)):
            await client.flush()
            await client.shutdown()

    asyncio.run(main())
    assert started == []


def test_shutdown_lets_go_of_the_exit_flush_that_start_tracing_registered():
    result = run_python(
        f"""
        import atexit, gc, weakref
        registered = []
        register, unregister = atexit.register, atexit.unregister
        atexit.register = lambda f, *a, **k: (registered.append(f), register(f, *a, **k))[1]
        atexit.unregister = lambda f: (registered.remove(f) if f in registered else None, unregister(f))[1]
        import appcues_agent
        client = appcues_agent.init("{KEY}", endpoint="http://127.0.0.1:9")
        assert client.start_tracing() is True
        assert any(getattr(f, "__self__", None) is client for f in registered)
        client.shutdown(1)
        print(any(getattr(f, "__self__", None) is client for f in registered))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_exit_is_bounded_too_when_the_app_owns_the_provider():
    # The app's provider shuts its processors down at exit (OpenTelemetry's default): the SDK's
    # processor waits at most 2 s there too, not the exporter's 10 s and retries.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)  # accepts, never answers
    try:
        started = time.monotonic()
        result = run_python(
            f"""
            from opentelemetry.sdk.trace import TracerProvider
            import appcues_agent
            client = appcues_agent.init("{KEY}", endpoint="http://127.0.0.1:{listener.getsockname()[1]}")
            provider = TracerProvider()
            provider.add_span_processor(client.span_processor())
            provider.get_tracer("app").start_span("gen_ai.call", attributes={{"gen_ai.operation.name": "chat"}}).end()
            """
        )
        took = time.monotonic() - started
    finally:
        listener.close()
    assert result.returncode == 0, result.stderr
    assert took < 5, took
