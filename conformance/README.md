# Conformance cases

The Appcues agent SDKs for [JavaScript](https://github.com/appcues/appcues-agent-sdk-js), [Python](https://github.com/appcues/appcues-agent-sdk-python) and [Elixir](https://github.com/appcues/appcues-agent-sdk-elixir) must behave the same for the same calls. Each case in `cases/` scripts a run of SDK calls and the answers the Appcues API gives, and records the requests the SDK sends, what each call returns, and the spans it ends. Every SDK's test suite replays every case and fails on any difference.

The `conformance/` folder is identical in all three repositories. The JavaScript SDK records it; the others replay it unchanged.

## A case

```json
{
  "name": "02-context-across-turns",
  "description": "What the case shows.",
  "client": { "app_key": "agent-app-1:test-secret" },
  "responses": {
    "context": [{ "status": 200, "body": { "items": [] } }],
    "tool": [{ "status": 500, "body": { "message": "boom" } }],
    "identify": [{ "status": 400, "body": { "message": "invalid properties" } }]
  },
  "steps": [{ "call": "session", "user_id": "user-1", "session_id": "..." }],
  "expected": { "errors": [], "requests": [], "results": [], "spans": [] }
}
```

### `client`

Create the client with `app_key`, the host `http://api.test` (`endpoint` in JS, the same option in each SDK), an injected transport (below; JS injects `fetch`) and an `onError` that records each failure (below).

- `app_key` absent: pass no key at all, which gives a disabled client that reports nothing.
- `enabled`: when present, pass it as the client's `enabled` option (`enabled: false` gives a disabled client with no report).

### `export`

A case with `"export": true` also gives every span to the client's Appcues span processor (JS `spanProcessor(client)`, Python `client.span_processor()`, Elixir the client's processor), beside the in-memory exporter, and records which spans it exported in `expected.exported`. Span exports are not API requests: they never appear in `expected.requests`.

With no `export_filter`, the processor is made with no export predicate, so the SDK's default rule decides. `export_filter` names a predicate to make it with instead (JS `shouldExportSpan`, Python `should_export_span`, Elixir the same option), given the ended span:

| `export_filter` | The predicate |
|---|---|
| `only_turns` | True when the span has both a `session.id` and a `gen_ai.operation.name` attribute, whatever their values; else false |
| `throws` | Raises an error, of any type, on every call |

Any other value fails the case.

### `responses`

The answers of the injected transport, per endpoint, used in order. A request's endpoint comes from its path:

| Path | Endpoint | Default answer |
|---|---|---|
| `/v1/agent/context` | `context` | `200 {"items": []}` |
| `/v1/agent/tools/appcues_agent_context` | `tool` | `200 {"text": "ok", "is_error": false}` |
| `/v1/agent/identify` | `identify` | `200 {"ok": true}` |
| `/v1/agent/group` | `group` | `200 {"ok": true}` |
| `/v1/agent/track` | `track` | `200 {"ok": true}` |
| `/v1/agent/score` | `score` | `200 {"ok": true}` |

The default answer is used once a list runs out. A request to any other path fails the case.

An answer is one of:

- `{"status": n, "body": value}`: that status, with `body` as the parsed JSON body.
- `{"status": n, "raw": "text"}`: that status, with a body that is not JSON.
- `{"timeout": true}`: the transport fails with a timeout, at once (the runner does not wait). Raise whatever your transport raises on a timeout.
- `{"connection_error": true}`: the transport fails to connect, at once. Raise whatever your transport raises then.

### `steps`

The calls, in order. Names and options use snake_case; each SDK maps them to its own API (`handle_tool_call` is `handleToolCall` in JavaScript; Elixir takes options as keyword lists). A field that is absent is not passed.

`session` makes the case's session; the session calls that follow use the latest one. A `session` step may give a `user_id` or `session_id` that the SDK rejects (an empty string): the SDK reports it and returns a session that does nothing, which the steps that follow use. `as` names the turn or span a call returns; `turn`, `span` and `parent` refer to that name.

**Turns.** `with_turn` opens a turn named by its `as`. The steps that follow it whose `turn` is that name run **inside** the turn's function (JS `withTurn(async (turn) => …)`, Python `with session.turn(...) as turn:`, Elixir `with_turn(session, opts, fn turn -> … end)`), in order, with the turn's span active. The turn ends when the first step without that `turn` comes, or the case ends. Every step inside a turn carries `turn`, including `end_span`, `context` and `start_mcp_tool_call`. `fail_turn` is always the last step of its turn: the turn's function raises there, the turn ends with that error, and the runner catches the error after `with_turn` returns.

| Call | Fields | SDK call |
|---|---|---|
| `session` | `user_id`, `session_id`, `group_id` | `client.session(user_id, session_id:, group_id:)`; sends nothing, and becomes the case's session |
| `identify` | `user_id`, `properties` | `client.identify(user_id, properties)` |
| `client_track` | `user_id`, `name`, `properties`, `group_id` | `client.track(user_id, name, properties, group_id:)`, the client-level track; inside a turn when the step has `turn` |
| `group` | `user_id`, `group_id`, `properties` | `client.group(user_id, group_id, properties)` |
| `track` | `name`, `properties` | `session.track` |
| `score` | `name`, `trace_id`, `span_id`, `value`, `label`, `data_type`, `source`, `scorer`, `comment`, `retract` | `session.score` |
| `context` | `url`, `properties`, `traceparent` | `session.context` |
| `handle_tool_call` | `arguments` (an object, or a string sent as is), `attributes`, `traceparent` | `session.handle_tool_call(arguments, attributes:, traceparent:)` |
| `with_turn` | `as`, `input`, `metadata` | `session.with_turn(input:, metadata:, fn)`, see Turns |
| `record` | `turn`, `input`, `output`, `model`, `provider`, `usage` (`input`, `output`, `cache_read`, `cache_write`, `reasoning`), `provider_usage`, `cost`, `tools`, `metadata` | `turn.record` |
| `start_model_call` | `turn`, `as`, `model`, `provider`, `input`, `metadata`, `parent` | `turn.start_model_call` |
| `start_tool_call` | `turn`, `as`, `name`, `call_id`, `arguments`, `metadata`, `parent` | `turn.start_tool_call(name, …)` |
| `end_span` | `span`, `result`, `output`, `usage`, `provider_usage`, `cost`, `metadata` | `span.end` |
| `fail_span` | `span`, `error` (a message string, passed as the string) | `span.fail(error)` |
| `start_mcp_tool_call` | `as`, `tool`, `client_name`, `client_version`, `protocol_version`, `arguments`, `metadata` | `session.start_mcp_tool_call(tool, client_name:, client_version:, protocol_version:, arguments:, metadata:)` |
| `start_app_span` | `as`, `name`, `attributes` | A span of the app's own, not the SDK's: started with the app's tracer, scope name `app`, in the active context (inside a turn when the step has `turn`), with `attributes` (string values) set as it starts. `end_span` ends it and sets nothing more |
| `fail_turn` | `turn`, `error` (a message) | Raise an error of a type named `TurnError` with that message inside the turn's function (JS: an `Error` with `name = "TurnError"`; Python: `class TurnError(Exception)`; Elixir: `defexception` module `TurnError`), so the span's `error.type` is `TurnError` in every language |

`usage` is the SDK's own shape, its keys written in each language's naming (JS `cacheRead`). `provider_usage` is a model provider's usage object, passed as `usage` exactly as given, with its keys untouched (Elixir: the string-keyed map).

### Input macros

Big inputs are written as macros, which the runner expands before the run:

- `{"$repeat": [text, n]}`: `text` repeated `n` times.
- `{"$keys": n}`: an object with `n` keys, `k{n-1}` down to `k00` (two digits), each set to its number. The keys are deliberately not in sorted order.
- `{"$messages": [n, content]}`: `n` chat messages, alternating `user` and `assistant`, each with content `"{index}: {content}"`.

## `expected`

Normalized as described below, so the three SDKs compare equal.

### `expected.requests`

Every request the transport received, in the order it was called, as `{endpoint, path, headers, body}`. `headers` is every header the SDK passed to the transport, with lowercase names (`authorization`, `content-type`, `user-agent`). The SDK passes `content-type: application/json` itself, as a header, on every request.

The writes (`identify`, `group`, `track`, `score`) are fire-and-forget: they are recorded when the transport is called, which is during the step that makes them. Wait for them all (the SDK's flush) before comparing.

### `expected.errors`

Every call of the client's `onError`, in order, as `{"endpoint", "status"}`: `endpoint` is `context`, `tool`, `identify`, `group`, `track`, `score`, `traces`, `init` (a malformed config value given with a key) or `session` (a bad user or session id at `session`); `status` is the HTTP status of a response the SDK couldn't use (a non-200 on context and tool, a non-2xx on a write, or `200` for a body it couldn't read), else `null` (a timeout or a transport error). An SDK whose `onError` carries a reason instead of a status (Elixir) maps it to the same two fields.

### `expected.results`

One entry per step, in order; for a `with_turn` the entry for the `with_turn` itself comes first, then those of the steps inside it.

| Call | Result |
|---|---|
| `context` | `{"immediate": [{"id", "body"}], "conditional": [{"id", "condition"}], "text": …, "trace_id": … or null}` |
| `handle_tool_call` | `{"text": …, "is_error": …}` |
| every other call, `fail_turn` included | `null` |

### `expected.exported`

Only in a case with `export: true`: the names of the spans the client's Appcues processor exported, in the order they ended, after the SDK's flush; a span exported twice is listed twice. A runner reads them however suits it (JS finds each ended span's id in the export requests' protobuf).

### `expected.spans`

Every span ended during the case, in the order they ended, read from an in-memory exporter on a tracer provider the runner registers globally before the case (JS `InMemorySpanExporter` with a `SimpleSpanProcessor`; Python `InMemorySpanExporter` with `SimpleSpanProcessor`; Elixir `:otel_exporter_pid` or an equivalent test exporter). A runner may register one provider for the whole run and clear its exporter before each case (JS and Python do), since most OpenTelemetry SDKs allow only one global provider. Each span is:

```json
{
  "name": "chat gpt-6.2",
  "kind": "CLIENT",
  "scope": "<sdk>",
  "trace_id": "<id:3>",
  "span_id": "<id:1>",
  "parent_span_id": "<id:5>",
  "status": { "code": "OK" },
  "attributes": { "gen_ai.operation.name": "chat" }
}
```

- `kind`: `INTERNAL`, `SERVER`, `CLIENT`, `PRODUCER` or `CONSUMER`.
- `scope`: the instrumentation scope's name, written `<sdk>` when it is the SDK's own scope (`@appcues/agent-sdk`, `appcues-agent`, `appcues_agent`). Any other scope is kept as it is (`app` for a `start_app_span` span), so a wrong scope fails the comparison. The scope version and the span's times are not recorded.
- `parent_span_id`: the parent's span id, or `null` for a root span.
- `status`: `{"code": "UNSET" | "OK" | "ERROR"}`, plus `"message"` when the status has a description.
- `attributes`: every attribute, as its value: a string, a number, a boolean, or a list of them.

## Normalization

Each runner normalizes `{"errors": …, "requests": …, "results": …, "spans": …}` as one value before comparing (and JS before recording). Objects are walked with their keys in sorted order, so the top level goes `errors`, `exported` (when present), `requests`, `results`, `spans`, and inside a span `attributes`, `kind`, `name`, `parent_span_id`, `scope`, `span_id`, `status`, `trace_id`.

- **Changing values** become placeholders, by key: the `user-agent` header → `<sdk>`; a `timestamp` that is integer Unix milliseconds → `<time>`. Any other `timestamp` (seconds, a float, a string) is kept, so it fails the comparison.
- **Request ids**: the `request_id` of a context request becomes `<request_id:1>`, `<request_id:2>`, … in order of first appearance, the same id getting the same placeholder. So a retry must carry its call's id, and another call a new one. One that isn't a lowercase version 4 UUID is kept, so it fails the comparison.
- **Generated ids** become `<id:1>`, `<id:2>`, … in order of first appearance in the walk, the same id getting the same placeholder everywhere. They are the string values under `trace_id`, `span_id`, `parent_span_id`, `traceId`, `spanId`, `sessionId`, `session.id`, `gen_ai.conversation.id` and `mcp.session.id`, and the trace id and the span id inside a `traceparent` the SDK makes, whose flags field becomes `<flags>`: `00-<id:1>-<id:2>-<flags>`. The flags come from each language's OpenTelemetry SDK (Python's sets the random trace id flag, so its traceparents end `-03` where JS's end `-01`).
- **Ids the case gives stay as given**: the values of a step's `trace_id`, `session_id`, `span_id` and `call_id`, a step's whole `traceparent` (flags included), and a scripted response body's `trace_id`. A value equal to one of them is kept wherever it appears, so an SDK that changes a given id, or rewrites a given traceparent, fails.
- **JSON text**: a string that starts with `{` or `[` and parses as JSON becomes `{"$json": parsed}`, walked in turn, so JSON text the SDK writes (such as a span's `gen_ai.tool.call.arguments`) compares by value, not by key order or spacing. The exception is a string under the key `arguments` (a tool request's arguments given as a string): it is kept verbatim, because the SDK must send it as the model gave it, so an SDK that re-encodes it fails. Object `arguments` show as the object.
- **Long text**: any other string over 1024 UTF-8 bytes becomes `{"$bytes": n, "$sha256": hex}`.

Booleans and numbers are never equal (`true` is not `1`). Integers and floats of the same value are equal.

## The cases

| Case | Shows |
|---|---|
| `01-identify-and-group` | `session` sends nothing; `identify` writes the profile and `group` the group, one request each, with only the caller's properties; `track` carries the session's id and group and its own timestamp, and inside the session's turn the turn's trace id; the app key on every write; the user id in the body as given |
| `02-context-across-turns` | each call sends its own `request_id` and gets only its own items; `text`; `url`, `properties`, `group_id`; the turn's traceparent, a given one, none outside a turn; unknown item types and fields skipped |
| `03-tool` | object and string arguments sent as given; caller attributes; each action's result passed through; the traceparent |
| `04-spans` | turn, model and tool spans: kinds, names, nesting, input and output, usage and cost, metadata, `record` overriding, a span ended twice, a failed span, a turn whose function raises |
| `05-scores` | scores on a turn, a span and the session, and a retraction, each with the session's id and group and its own timestamp; a boolean value as the JSON boolean, never 1 or 0 |
| `07-mcp-tool-call` | MCP tool call spans on the session (`channel`, `clientName`, user, session, group) on their own trace and inside a turn; no request sent |
| `08-fail-open` | a 500 twice on context (retried once), a 429, a timeout and a non-JSON body (not retried): no items and one `context` error per call; failed tool calls, and a write that gets a 400, one request each |
| `09-large-values` | large text sent whole (the turn's messages, model input and output, tool payloads, metadata strings), and every metadata key |
| `10-trace-routing` | the default export rule: a span with any `gen_ai.*` attribute, or a `user.id` or `session.id`, is exported (the SDK's turn, model and MCP spans, the app's request span naming the user, a framework's AI span); a plain HTTP or database span is not, in a turn or out of one; the in-memory exporter still sees every span |
| `11-usage-shapes` | `usage` as the providers return it: OpenAI Chat Completions and Responses, Anthropic (cache tokens added to `input`, and null cache keys), LangChain `usage_metadata`; the SDK's own keys winning; an unknown shape, a fractional count and a negative one sending no usage, each with a `traces` error |
| `12-disabled-no-key` | no key: a disabled client. The turn's function runs, `context` returns no items, the tool says unavailable, the writes and scores send nothing, no span starts; and no report at all, even for an empty user id, an all-zero trace id or unknown usage |
| `13-disabled-enabled-false` | `enabled: false` with a key: the same calls as `12`, the same results, and no report at all |
| `14-session-bad-user-id` | `session` with an empty user id: one `session` report; then the session's calls send nothing, start no span and report nothing |
| `15-client-track` | `client_track`: `user_id`, `name`, `attributes`, `group_id` when given and a timestamp; no `session_id` or `trace_id`, even inside a turn; the session's `track` beside it keeps both |
| `16-export-filter-throws` | an export predicate that raises: nothing exported, a `traces` report for each span, nothing raised in the app |
| `17-export-only-turns` | the only-turns predicate: the SDK's turn, model, tool and MCP spans exported; the app's request span, a framework's AI span inside the turn and a plain span dropped |
| `18-context-retry` | the context retry: after a 500, a 503 or a connection error, the same body and `request_id` once more, then the retry's items and no error; a retry that gets a 401 told once, with that status; a 400 not retried; a new `request_id` for each call |

## Updating the cases

The JavaScript SDK records them. In `appcues-agent-sdk-js`:

```bash
npm run build
RECORD=1 node --test test/conformance.test.js
```

Read the change to `expected` in each case before accepting it. Then copy `conformance/` to the Python and Elixir repositories and run their suites (`pytest`, `mix test`). They must pass without changes to the cases.
