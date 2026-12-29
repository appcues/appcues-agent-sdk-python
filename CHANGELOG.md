# Changelog

All notable changes to this project are documented here. The project follows [Semantic Versioning](https://semver.org). Until 1.0, a minor version may include breaking changes, and each one is called out below.

Changes to event names or attribute names are breaking changes for Appcues analytics and are always listed.

## Unreleased

- **Needs Appcues' API with `request_id` support live** (the change that makes it remember what each conversation was given). Before that, every turn is given the items again.
- **Breaking: `session.context()` no longer takes or returns `state`.** Delete it from your calls, and delete anything you stored: Appcues remembers what each conversation was given. Code that still uses it raises in your app, with a disabled client too: `context(state=...)` a `TypeError`, and `context.state` an `AttributeError`.
- `session.context()` sends a new `request_id` with each call and retries once, with the same one, after a connection error or a 5xx, so a lost answer's items still arrive and are counted once. `timeout` is still the most a call waits, the retry included; a timeout isn't retried. `on_error` hears once, only if the retry fails too.

## 0.1.0

- First public release: identify, group, track, score, session context and the context tool, and Listen tracing. See the README.
- `init` and `init_async`, for sync code and asyncio, with the options `app_key`, `endpoint`, `timeout`, `enabled`, `on_error` and `http`. No key turns the client off, silently; a bad option value is reported to `on_error` and never raises.
- Listen: `client.span_processor()` for your own tracer provider, or `client.start_tracing()` for an app with none, with `should_export_span` and `is_default_export_span` to choose which spans are sent.
- Turns: `session.turn()` (a block, streamed replies included) and `session.start_turn()` (a turn that starts and ends in different places), with model and tool calls, usage in the common model SDKs' shapes, and metadata.
- `session.start_mcp_tool_call()` records an MCP server's tool calls.
- Act: `session.context()` and the `appcues_agent_context` tool, with `appcues_agent.tool()` and `session.handle_tool_call()`.
- Writes: `client.identify()`, `client.group()`, `client.track()`, `session.track()` and `session.score()`, sent in the background.
- `client.flush()` and `client.shutdown()`, for serverless functions, workers and scripts.
- Needs Python 3.11 or later, `httpx`, and the OpenTelemetry API, SDK and OTLP/HTTP exporter 1.35 or later.
