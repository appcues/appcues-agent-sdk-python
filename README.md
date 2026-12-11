# appcues-agent

Appcues agent SDK for a chat agent you already own. It has two parts:

- **Listen**: send your agent's conversations to Appcues, for agent analytics and insights.
- **Act**: let Appcues change what the agent does, with context targeted by the segments, events, properties and pages you already use for Flows and Banners, and a tool the model calls for more.

Start with Listen, and add Act when you're ready. A full install has both, and is what we recommend. You keep the model, the chat UI and the conversation store.

**Python 3.11+**, with sync code (`init`) or asyncio (`init_async`). It depends on `httpx` and on the OpenTelemetry API, SDK and OTLP/HTTP exporter (1.35 or later).

**Server only.** The SDK authenticates with your agent app's key, `<app_id>:<secret>`. Run it on the server that calls your model. Never ship the key to a browser or a mobile app: nothing but the secret protects your account's data.

[`examples/`](examples/) has three runnable terminal chats (OpenAI, Anthropic and the OpenAI Agents SDK) and a FastAPI server that streams its replies, each a full install, Listen then Act. They run with no keys, on local stubs.

## Install

```bash
pip install appcues-agent
```

## Prerequisites

1. An **Agent** app in Appcues (Settings → Apps → Agent → Add app). Note the app's **key**: it names your account and the app, so the SDK needs nothing else.
2. For Act, published agent experiences. Drafts do not qualify.

## Step 1: Listen

Listen works out of the box on your app's existing OpenTelemetry tracing: install the SDK, call `init`, and add one processor line to your tracer provider. An app with no tracing lets the SDK register one.

```python
import os
import appcues_agent
from opentelemetry import trace

client = appcues_agent.init(app_key=os.environ.get("APPCUES_APP_KEY"))
trace.get_tracer_provider().add_span_processor(client.span_processor())  # your existing tracing
# or, with no tracing in the app: client.start_tracing(service_name="support-agent")
```

With no key (the variable unset in development, say), `init` gives a client that is off, silently: your turns run with no span, `context` returns no items and the `state` you passed, the tool answers that Appcues is unavailable, and nothing is sent. To turn it off on purpose with the key in place, in tests or previews, pass `enabled=False`.

Your existing AI tracing (from your framework, your model client's instrumentation or an LLM observability tool) then reaches Appcues as it is, with no other code, and your agent's conversations, users, sessions, messages and token usage show in Appcues' agent analytics. The processor sends a span when it has an OpenTelemetry GenAI attribute (a key starting `gen_ai.`), `user.id` or `session.id`; web requests, database queries and other spans stay out (see [What is sent](#what-is-sent)).

### Name the user and the conversation

Put `user.id` and `session.id` on any span of the trace, usually your request span, at the start of the handler. When your web framework is instrumented, its request span is the current span, and it's one line:

```python
trace.get_current_span().set_attributes({"user.id": user_id, "session.id": conversation.id})
```

That span goes to Appcues with all its attributes, so a request span brings its HTTP ones too: the URL with its query string, the route, and any headers your instrumentation records. If those can carry tokens or other secrets, put the ids on a span you start yourself around the work (below) or use a turn, or choose what is sent with `should_export_span` (see [What is sent](#what-is-sent)).

With `start_tracing()` and nothing instrumenting your requests, there is no current span (`trace.get_current_span()` is a non-recording span, and setting attributes on it does nothing). Start the request span yourself, around the work, so your AI spans nest under it:

```python
tracer = trace.get_tracer("support-agent")
with tracer.start_as_current_span("chat", attributes={"user.id": user_id, "session.id": conversation.id}):
    answer = run_agent(conversation.messages)
```

`session.id` is your conversation's id, the same on every request of that conversation. LLM observability tools such as Langfuse already set their own identity keys, and Appcues reads those too. Without any ids, conversations still arrive, but with no user, and each trace counts as its own session.

### More control, with turns

Turns are optional. A turn records one chat request yourself: it gives the exact reply as your app sees it, a failure status, and a trace id to [score](#scores) the answer by, and it covers an app with no AI tracing. A turn names the user and the conversation for you. Where a block can't wrap the reply, use [`start_turn()`](#turns-that-start-and-end-in-different-places).

```python
session = client.session(user_id, session_id=conversation.id)  # no I/O: make one per request
with session.turn(input=user_message) as turn:
    answer = run_model(conversation.messages)
    turn.record(output=answer.text, model="gpt-6-luna", provider="openai", usage=answer.usage)
```

Your agent's conversations now show in Appcues' agent analytics.

**When a framework already traces your model calls, don't also start SDK model-call spans (`turn.start_model_call`) for them, or the model calls are counted twice.**

- **`client.session(user_id, *, session_id, group_id=None)`** is the handle for one conversation of one user. It sends nothing, so make one per request. `session_id` is your conversation's id, the same on every turn: it is required, since a new id each request would split one chat into many. `group_id` puts the turns in a group (an account, a workspace).
- **`turn(*, input=None, metadata=None)`** runs the block inside an `invoke_agent` span (kind `SERVER`) carrying `user.id`, `session.id`, `gen_ai.conversation.id`, `gen_ai.agent.id` and the group. The span is active inside the block, so your framework's spans and the SDK's calls nest under it. If the block raises, the span is marked `ERROR` and the exception goes on.
- **`turn.record(*, input, output, model, provider, usage, cost, tools, metadata)`** sets the turn's messages and totals. Any part may be left out; a later call overrides what it sets. Usage on the turn replaces the sum of its model-call spans; it is never added to them. When a framework, the model SDK or an instrumentor traces the model calls, still record `output`, `model` and `provider` (the reply belongs on the turn), but not `usage`: Appcues sums those spans. Otherwise pass the turn's complete usage (every model call in it), or give each call its own `start_model_call` span with that call's usage and leave the turn's out. Don't mix the two: one call's usage on the turn counts only that call.
- `turn.trace_id` and `turn.span_id` are the turn span's ids, and `turn.traceparent` its W3C header; all `None` when no tracer provider records it.
- `turn.end(...)` and `turn.fail(error)` end the turn early inside the block; leaving the block then does nothing more.

### Turns that start and end in different places

When a turn starts in one function and ends in another, with no block around the work (a long-lived server, a queue worker), start it with `start_turn()`:

```python
turn = session.start_turn(input=user_message)  # nothing about the active context changes
# ... later, anywhere: another function, thread or task
model = turn.start_model_call(model="gpt-6-luna", provider="openai")
model.end(output=answer.text, usage=answer.usage)
appcues_context = session.context(state=stored_state, traceparent=turn.traceparent)
session.track("Answered", turn=turn)
turn.end(output=answer.text, model="gpt-6-luna", provider="openai")  # or turn.fail(error)
```

- **`session.start_turn(*, input=None, metadata=None)`** starts the same `invoke_agent` span as `turn()`, a child of the active span when there is one, but doesn't make it active: spans your framework starts aren't its children. Start them with `turn.start_model_call` and `turn.start_tool_call`, pass `turn.traceparent` to `context()` and `handle_tool_call()`, `turn` to `track()` (with tracing off, the turn has no trace id and `track()` sends none), and `turn.trace_id` to `score()`.
- **`turn.end(*, output, model, provider, usage, cost, tools, metadata)`** sets what it is given, as `turn.record` does, and ends the turn with status OK. **`turn.fail(error)`** ends it as failed. The first `end()` or `fail()` wins; a later one does nothing. Neither raises.
- **End every turn you start: a turn never ended is never sent.** A second `end()` or `fail()` does nothing and never raises. The SDK keeps no reference to an open turn. `flush()` sends the spans that have ended, its children included, and doesn't wait for a turn still open; `shutdown()` doesn't end it either.
- With `init_async`, `start_turn()`, `end()` and `fail()` are not awaited.

### Streamed replies

Open the turn inside the async generator the response streams from, and record after the loop:

```python
@app.post("/chat")
async def chat(request: ChatRequest):
    session = client.session(request.user_id, session_id=request.conversation_id)

    async def reply():
        async with session.turn(input=request.message) as turn:
            text, usage = "", None
            stream = await openai.chat.completions.create(
                model="gpt-6-luna", messages=messages, stream=True, stream_options={"include_usage": True}
            )
            async for chunk in stream:
                if chunk.usage:  # the last chunk, with no choices
                    usage = chunk.usage
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    text += delta
                    yield delta
            turn.record(output=text, model="gpt-6-luna", provider="openai", usage=usage)

    return StreamingResponse(reply())
```

The turn lasts until the last chunk, and spans started while streaming belong to it. If the client goes away mid-stream, the turn ends without an error. Use an async generator: Starlette and FastAPI run each step of a sync one in a fresh copy of the context, so a sync generator isn't supported. `stream_options={"include_usage": True}` makes Chat Completions send the usage on the last chunk; the Responses API puts it on `response.completed`. A full app that streams with the turn, the context and the tool: [examples/fastapi](examples/fastapi).

### Tracing

Send your agent's traces to Appcues' agent analytics. Pick one:

- **No tracing in the app yet** → `client.start_tracing()`.
- **Anything else** (Langfuse, LangSmith, Logfire, Phoenix, an APM, a framework's own setup, your own provider) → `client.span_processor()`, added to that provider.

**What goes to Appcues:** the spans `should_export_span` keeps, by default those with a GenAI attribute, `user.id` or `session.id` ([What is sent](#what-is-sent)). A span in another client's turn goes only to that client. Your other exporters (Langfuse, your APM) are unaffected and still get every span. Options are set by the first `span_processor()` or `start_tracing()` call for a client.

- **A thread joins the turn only if you pass it the context:** `executor.submit(contextvars.copy_context().run, work)` in the turn. The copy ends with the job, so a pooled thread doesn't keep the turn for its next one. An asyncio task or `asyncio.to_thread` started in the turn inherits it.
- **The SDK's own requests to Appcues** (context, the tool, the writes, the export) run with OpenTelemetry's suppress-instrumentation flag, so an httpx or requests instrumentor doesn't record them as spans in your traces.
- **Two agent apps in one service:** one client per app, each with its processor on the provider. What keeps the apps apart is the turn: a span started in one app's turn or MCP tool call goes only to that app. A span outside any turn goes to every processor on the provider that keeps it: `should_export_span` is a filter, not an app boundary. Even the [only-turns](#what-is-sent) predicate keeps any span with both `session.id` and `gen_ai.operation.name`, so a span your framework records outside a turn with both reaches both apps. To keep each app to its own spans, start each app's AI work inside that app's turns (or MCP tool calls): every span started there is routed to that app alone. That leaves the spans outside any turn (your web request span with `user.id`, say). Either give both processors the only-turns predicate, which sends none of them (and also drops a framework's spans inside a turn, keeping the SDK's turn, model, tool and MCP spans), or keep the default and make sure no span outside a turn carries a GenAI attribute, `user.id` or `session.id`:

  ```python
  def only_turns(span):
      attributes = span.attributes or {}
      return "session.id" in attributes and "gen_ai.operation.name" in attributes

  provider = trace.get_tracer_provider()
  provider.add_span_processor(chat.span_processor(should_export_span=only_turns))
  provider.add_span_processor(support.span_processor(should_export_span=only_turns))

  with chat.session(user_id, session_id=conversation_id).turn(input=message) as turn:
      reply = run_chat_agent(message)  # spans started here never reach support
  ```

  A separate tracer provider doesn't separate them on its own: the SDK's turn, model, tool and MCP spans always use the global provider, and a client has one processor with one predicate.

**No tracing yet**: let the SDK register a provider.

```python
client.start_tracing(service_name="support-agent")  # service_name defaults to "agent"; returns True
```

It registers one global, OpenTelemetry's tracer provider, which exports to Appcues. It must be the only tracing setup in the process: OpenTelemetry keeps the first provider a process registers, so a provider registered after it (by an APM or a framework's setup) is refused. If another one is already registered, `start_tracing()` registers nothing, tells `on_error` (`endpoint="traces"`) and returns `False`: use `span_processor()` instead. Call it before your instrumentors' `instrument()`, or after: they pick the provider up either way.

**The app already traces**: add the SDK's processor to the registered provider, beside the others:

```python
from opentelemetry import trace

trace.get_tracer_provider().add_span_processor(client.span_processor())
```

Or where you build the provider, before registering it: `provider.add_span_processor(client.span_processor())`.

#### What is sent

By default a span goes to Appcues when it has an attribute in the OpenTelemetry GenAI conventions (a key starting `gen_ai.`), or `user.id` or `session.id`; `appcues_agent.is_default_export_span(span)` is that rule. The SDK's turn, model and tool spans always pass it. To choose otherwise, pass `should_export_span`, a function of the ended span returning a bool, to `span_processor()` or `start_tracing()`. One that raises or returns anything but a bool sends nothing for that span, and `on_error` is told each time (`endpoint="traces"`, its message naming `should_export_span`).

```python
from appcues_agent import is_default_export_span

# A framework that doesn't use the GenAI conventions (OpenInference here)
client.span_processor(
    should_export_span=lambda span: is_default_export_span(span) or "openinference.span.kind" in (span.attributes or {})
)

# Everything, web requests and queries included (possible, not recommended)
client.span_processor(should_export_span=lambda span: True)

# Only turns, if you wrap replies in turns: the SDK's turn, model, tool and MCP spans, the only ones
# with both attributes. Framework spans inside a turn are dropped too.
client.span_processor(
    should_export_span=lambda span: "session.id" in (span.attributes or {})
    and "gen_ai.operation.name" in (span.attributes or {})
)
```

Two other ways to send less:

- give your AI library its own tracer provider with the Appcues processor on it, if the library accepts one (for example an instrumentor's `instrument(tracer_provider=...)`, as OpenInference's take), and put `user.id` and `session.id` on a span from that provider, because spans there don't see the app's request span;
- or, if you run an OpenTelemetry Collector, filter there.

<details><summary>How the processor exports</summary>

**The raw OTLP endpoint, for reference.** The processor is a preconfigured OTLP export, and Appcues' endpoint takes standard OTLP from anything. For a platform that configures exporters only through settings, use the trace-only variables, which leave your app's metrics and logs alone:

```sh
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://otlp.appcues.net/v1/traces   # EU: https://otlp.eu.appcues.net/v1/traces
OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Bearer%20<app_id>:<secret>"
OTEL_BSP_MAX_EXPORT_BATCH_SIZE=128
```

The endpoint is the full URL, `/v1/traces` included, since the trace-only variable adds no path; the protocol is set because some SDKs default to gRPC; the header's space is URL-encoded (`%20`); batches of at most 128 spans lower the chance of a 413, but the setting counts spans, not bytes: for very large spans, lower it further. Appcues takes OTLP/HTTP with protobuf or JSON, uncompressed or with gzip or zstd.

`span_processor()` is a plain OpenTelemetry span processor (an off client's does nothing) exporting OTLP/HTTP protobuf to `/v1/traces`, gzipped, with the key. It exports up to 128 spans a request (or `OTEL_BSP_MAX_EXPORT_BATCH_SIZE`, never more than the queue holds) and holds at most 2,048 spans waiting to export (or `OTEL_BSP_MAX_QUEUE_SIZE`), counted by span, not by size, so while Appcues is unreachable, large prompts and replies cost memory up to that. Each request stays under Appcues' 4,000,000-byte limit: a batch over it is split, and a single span over it alone is dropped and reported to `on_error`. It sends only its own URL and the key, with `requests`' default certificate authorities (or `REQUESTS_CA_BUNDLE`) and a 10-second timeout, and follows no redirect, whatever `OTEL_EXPORTER_OTLP_*` variables your app sets for its other exporters (headers, endpoint, certificates, timeout). If a later OpenTelemetry changes the exporter internals this relies on, no spans are sent, rather than risk sending those headers to Appcues, and `on_error` is told when the processor is made (`endpoint="traces"`).

An export the exporter gives up on (after its retries), or that is redirected, goes to `on_error` with `endpoint="traces"` and the status. A retry that succeeds reports nothing.

</details>

### Identify and groups

Write profile and group properties when your app decides to, such as at login or when a chat starts, not on every turn:

```python
client.identify(user_id, {"plan": "pro", "role": "admin"})
client.group(user_id, company_id, {"tier": "enterprise"})
```

- **`client.identify(user_id, properties=None)`** writes the user's profile properties.
- **`client.group(user_id, group_id, properties=None)`** writes the group's properties and puts the user in it. Pass the same `group_id` to `session()` for that group's turns.
- **`client.track(user_id, name, properties=None, *, group_id=None)`** records a user's event outside a chat (a billing webhook, a job), with no session or trace.
- **`session.track(name, properties=None, *, turn=None)`** records an event in the conversation. With `turn`, the event carries that turn's trace id; without it, inside this session's `turn()` block, it carries that turn's.

All four send in the background and return `None` at once. Send only your own properties: Appcues adds the app, the SDK's name and version, the times and the session itself. A write is a fire-and-forget request: it doesn't wait for Appcues, so it may not be written yet when the next `context()` call qualifies. For targeting on this turn, use `context(properties=...)`.

### Scores

Pass along the feedback your app already collects. Keep `turn.trace_id` (or `context.trace_id`, or your own tracing's trace id) with the assistant message, and when a user rates that message, send the rating with it:

```python
message.appcues_trace_id = turn.trace_id  # stored with the assistant message

# later, when the user rates it
session = client.session(user_id, session_id=conversation.id)
session.score("user_feedback", trace_id=message.appcues_trace_id, source="user", value=True, label="up")
session.score("user_feedback", trace_id=message.appcues_trace_id, source="user", retract=True)  # rating cleared
session.score("tool_quality", trace_id=trace_id, span_id=span.span_id, value=0.25, source="llm_judge", scorer="judge-v2")
session.score("tone", label="formal")  # no trace_id at all: the whole session
```

- Give a `value` (a number or a boolean), a `label`, or both. `data_type` is inferred unless you set it, and one you set must fit or the call raises a `ValueError`: `boolean` needs a boolean value, `numeric` a number that isn't a boolean, `categorical` a label and no value. `source` is `user`, `api` (default), `llm_judge` or `human_review`. A later score with the same target, `name`, `source` and `scorer` replaces the earlier one.
- **No trace id** (tracing off, so `turn.trace_id` and `span.span_id` are `None`), or one that isn't a 32-character hex id (a span id: 16): nothing is sent, and `on_error` hears it (`endpoint="score"`). It never raises; only a missing name or a bad value does.

### Metadata

Pass `metadata` to `turn()`, `turn.record`, a span's start or its `end`, to slice analytics by your own values (plan, app version, variant). Values are sent as `metadata.<key>` attributes: a string, a number or a boolean; anything else as its JSON text. Keys keep letters, digits and `_` (anything else becomes `_`) and are cut at 64 characters; two keys that become the same keep the value of the later one in sorted order, as in every Appcues SDK. Values go as given. No personal data or secrets.

### Your own spans

Where no framework or instrumentation traces the model and tools for you, record them on the turn:

```python
with session.turn(input=user_message) as turn:
    model = turn.start_model_call(model="gpt-6-luna", provider="openai", input=messages)
    tool = turn.start_tool_call("get_order", call_id="call_1", arguments={"id": 7}, parent=model)
    try:
        tool.end(result=get_order(7))
    except Exception as error:
        tool.fail(error)
    model.end(output=reply, usage=response.usage, cost=0.001)
```

- `start_model_call` makes a `chat` span (kind `CLIENT`), `start_tool_call` an `execute_tool <name>` span (a name that isn't a non-empty string is reported and the span is named `execute_tool`). Their parent is `parent` (a span or the turn), else the turn. Each carries `user.id` and `session.id`.
- These spans aren't made active (the turn stays the active span), so a `handle_tool_call` inside your tool span passes that span's header to join it: `session.handle_tool_call(arguments, traceparent=tool.traceparent)`.
- `span.end(*, output, result, usage, cost, metadata)` or `span.fail(error)`. A span ended twice is ended once; ending never raises.
- `usage` is the usage your model SDK returned, as it came (see [Usage shapes](#usage-shapes)), or `{"input": n, "output": n}` with optional `cache_read`, `cache_write` and `reasoning` (the `Usage` type); `cost` is in USD.
- Values are sent as given: a string as is, anything else as its JSON text. Appcues handles oversized values.

### MCP tool calls

If you run an MCP server, record each tool call it serves. Appcues shows them on its MCP pages, apart from agent conversations. Make the session with the MCP session id:

```python
session = client.session(user_id, session_id=mcp_session_id, group_id=group_id)
span = session.start_mcp_tool_call(
    name,
    client_name=client_info.name,
    client_version=client_info.version,
    protocol_version=negotiated_protocol_version,
    arguments=arguments,
)
try:
    span.end(result=call_tool(name, arguments))
except Exception as error:
    span.fail(error)
```

`session.start_mcp_tool_call(tool, *, client_name=None, client_version=None, protocol_version=None, arguments=None, metadata=None)` starts a `tools/call <tool>` span of kind `SERVER` (a `tool` that isn't a non-empty string is reported and the span is named `tools/call`) with the session's user, session and group, a child of the active span when there is one, else its own trace. `client_name` and `client_version` are the MCP client's `clientInfo.name` and `clientInfo.version`, and `protocol_version` the MCP protocol version the session agreed on; the versions are sent as `mcp.client.version` and `mcp.protocol.version`, and left out when empty. `metadata` is as for the turn.

### With your framework

The processor sends the spans with GenAI attributes, `user.id` or `session.id` ([What is sent](#what-is-sent)), so a framework that traces with OpenTelemetry's GenAI conventions reaches Appcues with no `turn()` (one that uses other names needs the recipe there): add `client.span_processor()` to the tracer provider it uses, and name the user and the conversation as [above](#name-the-user-and-the-conversation). `turn()` is optional, for more control (the exact reply, a failure status, a trace id to score); if the framework already traces the model calls, don't also record them on the turn, or they are counted twice.

- **LangChain / LangGraph** with OpenInference: the spans go as they are; `using_attributes(user_id=..., session_id=...)` names the user and the conversation.
- **LangSmith**: turn on hybrid mode (`LANGSMITH_TRACING_MODE=hybrid`) so its spans go to your tracer provider too, and put `metadata={"user_id": ..., "session_id": ...}` on the call.
- **Langfuse**: add `client.span_processor()` to the provider beside Langfuse's. Langfuse's own user and session keys are read.
- **OpenAI Agents, Anthropic and other instrumented SDKs**: the spans go as they are; put `user.id` and `session.id` on your request span.

## Step 2: Act

Let Appcues change what the agent does: `context` picks what this user should get this turn, as text to add to the conversation, and the tool lets the model load more, track events and update profile properties. Act is safe to add right away. Until an agent experience is published, nothing qualifies, so `context` returns quickly with no text and the tool has nothing to load: the agent behaves as before. Once you publish content, it takes effect with no deploy.

### Context

```python
context = session.context(state=conversation.appcues_state, url=page_url, properties={"plan": "pro"})
conversation.appcues_state = context.state  # store it with the conversation
if context.text:
    conversation.messages.append({"role": "developer", "content": context.text})  # stays in the history
```

With Anthropic, add it as a system message right after the user message:

```python
conversation.messages.append({"role": "user", "content": user_message})
if context.text:
    conversation.messages.append({"role": "system", "content": context.text})  # only your app can write it
```

A system message in `messages` must follow a user message, be the last message or come before an assistant message, and can't be first. Some models, Claude Sonnet 5 among them, return a 400 for it; `claude-haiku-5-5` and the other current models take it. On those that don't, put the text in the user message instead.

**Keep `text` in the history, not in your instructions.** Add it as a message on the turn it arrives (a developer message for OpenAI, a system message for Anthropic), as above, and keep `state`. Appcues gives each item once per session, so a system prompt or instructions rebuilt from `context.text` each turn lose the items after turn 1 (OpenAI Responses `instructions` don't carry over between turns either). `conversation.messages` is the model's history, not what the chat UI shows: keep the messages you display separately, or skip system and developer messages when rendering.

`session.context(*, state=None, url=None, properties=None, traceparent=None)` asks Appcues what this user should get this turn. It returns a `Context`:

```python
Context(
    immediate=[ImmediateItem(id, body)],              # the immediate items this call gave
    conditional=[ConditionalItem(id, condition)],     # the library items this call offered
    text="…",                                         # each body in <instruction> tags, then the library table; "" when there are none
    state="…",                                        # pass it to the next call for this conversation
    trace_id="…",                                     # the trace this call is in, for scores
)
```

`text` reads as your app's own instructions, the same in every Appcues SDK: each immediate body as given, in order, then the items the model can load:

```text
<instruction>
Mention the webinar on Thursday.
</instruction>

<loadable_context>
More instructions for this chat, loaded when their criteria match: call `appcues_agent_context` with action `load` and the id as `experience_id`. Do not invent ids.

| id | criteria |
| --- | --- |
| exp-cond-1 | User asks about invoices |
</loadable_context>
```

The SDK keeps nothing between calls. Appcues gives each item once per session, and `state` is how it knows what it gave:

- **Store `state` with the conversation** and pass it to the next `context()` call (`None` for a new conversation).
- If `state` is dropped, Appcues gives the items again every turn and records each as started again.

- `properties` are written to the user profile before targeting. `url` is the page the user is on.
- `trace_id` is the trace the call was recorded in: the one Appcues gives, else the trace of the traceparent the call sent (the `traceparent` you passed, else the active span's: the turn's, inside `turn()`). Keep it with the assistant message if you collect ratings: `score()` takes it.
- Inside `turn()` the call carries the turn's `traceparent`, so Appcues' own spans (what it qualified, gave and loaded) land on the turn's trace.
- **It fails open.** A non-200, a timeout, a connection error, or an unreadable answer returns no items and the `state` you passed, so you keep it, and `on_error` hears of it. It never raises and never retries: a retry would record Appcues' events twice.

### The tool

The model loads library items, tracks events and updates profile properties through one tool, `appcues_agent_context`. `appcues_agent.tool()` is its definition, `{"name", "description", "inputSchema"}`, a copy of Appcues' bundled in the SDK. Most frameworks take that shape as it is (below); for a raw model API, wrap it in two or three lines, and pass the model's calls to the SDK:

```python
definition = appcues_agent.tool()
```

```python
# OpenAI Responses API
tools = [{"type": "function", "name": definition["name"], "description": definition["description"],
          "parameters": definition["inputSchema"], "strict": True}]

for item in response.output:
    if item.type == "function_call" and item.name == "appcues_agent_context":
        result = session.handle_tool_call(item.arguments)  # the JSON string, as given
        input.append({"type": "function_call_output", "call_id": item.call_id, "output": result.text})
```

```python
# OpenAI Chat Completions
tools = [{"type": "function", "function": {"name": definition["name"], "description": definition["description"],
          "parameters": definition["inputSchema"], "strict": True}}]

for call in message.tool_calls or []:
    if call.function.name == "appcues_agent_context":
        result = session.handle_tool_call(call.function.arguments)  # the JSON string, as given
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result.text})
```

```python
# Anthropic Messages API
tools = [{"name": definition["name"], "description": definition["description"], "input_schema": definition["inputSchema"]}]

for block in message.content:
    if block.type == "tool_use" and block.name == "appcues_agent_context":
        result = session.handle_tool_call(block.input)
        results.append({"type": "tool_result", "tool_use_id": block.id, "content": result.text, "is_error": result.is_error})
```

`handle_tool_call(arguments, *, attributes=None, traceparent=None)` sends the arguments as the model gave them (a dict or a JSON string) and returns a `ToolCallResult` with `text` for the model and `is_error`. Give the model `text` in both cases: on an error it says what went wrong. `attributes` are set on a tracked event over the model's. When Appcues can't be reached it returns `ToolCallResult(text="Appcues context is unavailable right now. Continue without it.", is_error=True)`.

**The handler needs this request's session.** Sessions are per request, so a tool defined once at startup can't close over one. Either build the tool (or the agent) per request, as in the LangChain snippet, or register it once and pass the session through the framework's per-request context, as in the OpenAI Agents snippet. The schema from `tool()` is the same either way.

**LangChain** (built per request):

```python
from langchain_core.tools import StructuredTool

definition = appcues_agent.tool()

def appcues_tool_for(session):
    return StructuredTool.from_function(
        func=lambda **arguments: session.handle_tool_call(arguments).text,
        name=definition["name"],
        description=definition["description"],
        args_schema=definition["inputSchema"],
    )

# in the request handler
tools = [appcues_tool_for(session), *your_tools]
```

**OpenAI Agents SDK** (registered once, the session in the run context):

```python
from agents import FunctionTool, Runner

definition = appcues_agent.tool()

async def run_appcues_tool(ctx, arguments: str) -> str:
    return (await ctx.context.handle_tool_call(arguments)).text  # with init_async

appcues_tool = FunctionTool(
    name=definition["name"],
    description=definition["description"],
    params_json_schema=definition["inputSchema"],
    on_invoke_tool=run_appcues_tool,
)

# in the request handler
result = await Runner.run(agent, input_items, context=session)
```

**Allowing only load.** The tool has three actions, `load`, `track` and `update_profile`. To let the model only load, take the other two out of the schema before giving it the tool, and answer any other action yourself, without calling `handle_tool_call`:

```python
definition = appcues_agent.tool()
definition["inputSchema"]["properties"]["action"]["enum"] = ["load", None]

def run_appcues_tool(session, arguments):
    given = json.loads(arguments) if isinstance(arguments, str) else arguments
    if given.get("action") != "load":
        return "Only the load action is available."
    return session.handle_tool_call(arguments).text
```

## Full install: one request, end to end

The recommended setup, with Listen and Act. A chat server is usually stateless: any process may serve any turn. Build the session from the request each time, and keep `state` with your conversation:

```python
client = appcues_agent.init(app_key=APP_KEY)  # once, at startup
client.start_tracing()

def chat(request):
    conversation = load_conversation(request.conversation_id)  # your own storage
    session = client.session(request.user_id, session_id=conversation.id, group_id=request.company_id)
    with session.turn(input=request.message) as turn:  # Listen: traces the turn
        context = session.context(state=conversation.appcues_state, url=request.page_url)  # Act
        conversation.appcues_state = context.state
        if context.text:
            conversation.messages.append({"role": "developer", "content": context.text})
        conversation.messages.append({"role": "user", "content": request.message})
        answer = run_model(conversation.messages, tools=[appcues_tool_for(session)])  # Act: the tool
        turn.record(output=answer.text, model="gpt-6-luna", provider="openai", usage=answer.usage)  # Listen
        conversation.messages.append({"role": "assistant", "content": answer.text})
        conversation.answers.append({"text": answer.text, "trace_id": turn.trace_id})  # for ratings (Scores)
    save_conversation(conversation)
    return answer.text
```

### Async apps

On an event loop (FastAPI, LangGraph, the OpenAI Agents SDK), use `init_async`. It takes the same options.

Await the calls that wait for something (`context`, `handle_tool_call`, `flush`, `shutdown`). The calls that only send (`identify`, `group`, `track`, `score`) queue in the background and return at once, as in Segment or PostHog. `context` and `handle_tool_call` are natively async (`httpx.AsyncClient`, no thread per call) and return by the deadline, counted from the `await`. `session.turn()` is used with `async with`.

Create the client once, at module level, as with `init`: it keeps one connection pool per event loop.

```python
client = appcues_agent.init_async(app_key=APP_KEY)  # at module level

@app.post("/chat")
async def chat(request: ChatRequest):
    conversation = await load_conversation(request.conversation_id)
    session = client.session(request.user_id, session_id=conversation.id)
    async with session.turn(input=request.message) as turn:
        context = await session.context(state=conversation.appcues_state, url=request.page_url)
        conversation.appcues_state = context.state
        ...
```

## Reference

### Serverless, workers and shutdown

**Flush before returning.** Writes and spans are sent in the background. Before a serverless function returns, or a script exits:

```python
client.flush(timeout=2)  # waits for the writes, then exports the spans the client's processor holds
```

Pass a timeout: with Appcues unreachable, each write can wait out its own 15-second timeout, and the function would wait with it.

- `flush(timeout=15)` waits at most `timeout` seconds in all (`None` waits as long as it takes), and never raises. With `init_async`, `await client.flush()`.
- A turn from `start_turn()` that is still open isn't sent by `flush()` or `shutdown()`: end every turn you start. A turn ended after `shutdown()` is not sent.
- `client.shutdown(timeout=15)` first waits for `with session.turn()` blocks still running in other threads or asyncio tasks to end their turns, then flushes, then stops the SDK's background threads and shuts the processor down. A later write starts them again. If the timeout runs out, a write or span still queued or being sent may be lost, and `on_error` is told how many: writes by endpoint, spans under `"traces"` (`TimeoutError`).
- Writes go out on 4 background threads, not necessarily in order. At most 1,000 wait: if Appcues is slow or down, a write past that is dropped and reported to `on_error`, so your process never grows threads or memory for it.
- A forked worker (gunicorn, Celery) starts its own threads and connections.

The SDK keeps no state between calls, so turns of one chat can land on any process: the `state` you store with the conversation is all Appcues needs.

### Errors

- **Programmer errors raise** a `TypeError` or `ValueError` at the call: an option `init` doesn't take, an `on_error` that can't be called, an `http` that isn't an httpx transport of the right kind, properties that aren't a dict or another `Mapping` (a pydantic model raises: pass `model.model_dump()`), a `score` without a name or with a bad value. The checks on a call's arguments run only on an enabled client: with no key or `enabled=False`, `identify`, `group`, `track`, `score` and `context` return without looking at them, so a mistake there shows up only once a key is set. To catch it in tests, give the client a key and a fake `http` (see [Testing](#testing)). A score whose trace id is `None` or malformed is sent nowhere and reported instead. No option value raises (see [Options](#options)). An empty or non-string user, session or group id doesn't raise: `session()` with a bad user or session id reports it (`endpoint="session"`) and returns a session whose calls do nothing, as a disabled client's do; a `group_id` that isn't a string is dropped and reported (`endpoint="session"`), and the session works without a group; a disabled client reports neither. `identify` or `group` with a bad id reports it and sends nothing.
- **Nothing else raises.** Network failures and bad answers fail open. `on_error(RequestFailure(endpoint, status, error))` hears each one: `endpoint` is `"identify"`, `"group"`, `"track"`, `"score"`, `"context"`, `"tool"` or `"traces"` for a request, and `"init"` (a bad option) or `"session"` (a bad id) for what the app gave; a `should_export_span` that fails is a `"traces"` problem (an export given up on, `start_tracing()` finding another provider, or a span's `usage`, `metadata` or `tools` the SDK couldn't read and left out, each time); `status` is the HTTP status, or `None` with `error` set. A write answered with a 4xx records nothing; it is reported with its status, and `error` is Appcues' reason, from the response's `message` (at most 300 characters, with the key removed), or `None` when it gave none. The key is never in a failure the SDK builds. If your hook raises, the SDK ignores it.
- **`on_error` may be called from the SDK's background threads** (writes and span exports), so keep the hook thread-safe and don't rely on request-local state.
- **With no `on_error`**, each failure is logged as one warning on the `appcues_agent` logger, so a wrong key shows up in your logs: `Appcues <endpoint> request failed: status <status>`, followed by `: <reason>` when Appcues gave one, or the error's type and text when there is no status.

### Options

| Option | Default | |
|---|---|---|
| `app_key` | none | The app's key, `<app_id>:<secret>`, the first argument. Keep it on your server. Unset, `None` or blank: off. Otherwise it must be `<app_id>:<secret>` in printable ASCII with no whitespace (spaces at the ends are trimmed), or the client is off |
| `endpoint` | `https://otlp.appcues.net` (US) | Appcues' host. EU accounts set `endpoint="https://otlp.eu.appcues.net"`. Unset, `None` or blank means the US host. It must be a base URL, `http://` or `https://`, a host and an optional path, with no `user:password@`, query or fragment, or the client is off |
| `timeout` | `3.0` | How long `context` and the tool call wait, in seconds. Above 0 and at most 60; another value gets the default |
| `enabled` | `True` | A kill switch: `False` turns the client off, with the key in place. `None` means on. Anything that isn't a bool (the string `"false"` from an environment variable, say) turns it off |
| `on_error` | a warning log | Hears each failure. See [Errors](#errors) |
| `http` | none | Code-only: a test fake (`httpx.MockTransport`) or a proxy transport. See below |

- **No key is off and silent.** An off client's turns run your code with no span, `context` returns no items and your `state`, nothing is sent, and `flush` and `shutdown` return at once.
- **A bad value is reported and never crashes.** It is checked once, at `init`: a bad key, `endpoint` or `enabled` turns the client off, a bad `timeout` gets the default, and each is told to `on_error` (`endpoint="init"`) at that `init`, never quoting the key. Every problem is reported each time it happens; the SDK keeps no record of what it has told, so deduplicate in your logging if you want to. Nothing is told without a key.
- **Nothing runs until used.** Importing the SDK starts nothing, and an off client starts no thread. Tracing starts with `span_processor()` or `start_tracing()`. At exit, spans still held get at most 2 seconds, whether the provider is the one `start_tracing()` made or your own with `span_processor()` on it; `shutdown()` drops `start_tracing()`'s exit hook.

**Behind an outbound proxy**, set `HTTPS_PROXY`: httpx reads it for `context`, the tool and the writes, and `requests`, which sends the span exports, reads it too. That covers everything, with `init` and `init_async`. Passing the proxy as `http`, as in `init(app_key, http=httpx.HTTPTransport(proxy="http://proxy.example.com:3128"))`, covers `context`, the tool and the writes only; span exports still need `HTTPS_PROXY`. With `init_async`, an async-only transport such as `httpx.AsyncHTTPTransport(proxy=...)` covers `context` and the tool but not the writes, which run on background threads (a transport that serves both, as `httpx.MockTransport` does, carries all three). It also serves only the event loop that first uses it: it fails on a second `asyncio.run()`, so with several loops leave `http` out and use `HTTPS_PROXY`. A transport you pass waits by its own timeouts, not `timeout`. Span exports never use `http`; writes give up after 15 seconds.

### API reference

| Call | Returns |
|---|---|
| `appcues_agent.init(app_key, **options)` / `init_async(...)` | `Client` / `AsyncClient` |
| `appcues_agent.tool()` | the tool definition, `{name, description, inputSchema}` |
| `appcues_agent.is_default_export_span(span)` | `bool`: the default `should_export_span` |
| `client.session(user_id, *, session_id, group_id=None)` | `Session` (`AsyncSession`) |
| `client.identify(user_id, properties=None)` / `client.group(user_id, group_id, properties=None)` | `None` |
| `client.track(user_id, name, properties=None, *, group_id=None)` | `None` |
| `client.span_processor(*, should_export_span=None)` | `SpanProcessor` |
| `client.start_tracing(*, service_name="agent", should_export_span=None)` | `True`, or `False` when another provider is registered |
| `client.flush(timeout=15)` / `client.shutdown(timeout=15)` | `None` (coroutines with `init_async`) |
| `session.context(*, state=None, url=None, properties=None, traceparent=None)` | `Context` (awaitable with `init_async`) |
| `session.handle_tool_call(arguments, *, attributes=None, traceparent=None)` | `ToolCallResult(text, is_error)` (awaitable with `init_async`) |
| `session.track(name, properties=None, *, turn=None)` | `None` |
| `session.start_mcp_tool_call(tool, *, client_name=None, client_version=None, protocol_version=None, arguments=None, metadata=None)` | `Span` |
| `session.score(name, *, trace_id, span_id, value, label, data_type, source, scorer, comment, retract)` | `None` |
| `session.turn(*, input=None, metadata=None)` | a context manager, `with` or `async with`, giving a `Turn` |
| `session.start_turn(*, input=None, metadata=None)` | `Turn`, started and not active (not awaited with `init_async`) |
| `turn.record(*, input, output, model, provider, usage, cost, tools, metadata)` | `None` |
| `turn.end(*, output, model, provider, usage, cost, tools, metadata)` / `turn.fail(error)` | `None`; the first one ends the turn |
| `turn.start_model_call(*, model, provider, input, metadata, parent)` / `turn.start_tool_call(name, *, call_id, arguments, metadata, parent)` | `Span` |
| `TurnScope`, `UsageLike`, `ShouldExportSpan`, `Endpoint` | Types for annotations: what `session.turn()` returns, what `usage` takes, the export predicate, `RequestFailure.endpoint` |
| `span.end(*, result, output, usage, cost, metadata)` / `span.fail(error)` | `None` |

Fields: `client.app_id`; `session.user_id`, `session.session_id`, `session.group_id`; `turn.trace_id`, `turn.span_id`, `turn.traceparent`; `span.trace_id`, `span.span_id`, `span.traceparent`. `appcues_agent.__version__` is the package version.

### Usage shapes

`usage` on `turn.record` and `span.end` takes any of these, as a dict or as the SDK's object (`response.usage`, `message.usage_metadata`). The SDK reads the shape from its keys:

| Shape | Keys read | `input` sent |
|---|---|---|
| The SDK's own (`Usage`) | `input`, `output`, `cache_read`, `cache_write`, `reasoning` | as given |
| OpenAI Chat Completions | `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens` | `prompt_tokens` |
| OpenAI Responses, LangChain `usage_metadata` | `input_tokens`, `output_tokens`, `input_tokens_details.cached_tokens` or `input_token_details.cache_read` and `.cache_creation`, `output_tokens_details.reasoning_tokens` or `output_token_details.reasoning` | `input_tokens` |
| Anthropic Messages | `input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens` | `input_tokens` plus both cache counts |

`input` is every input token, cached included, so `input` plus `output` is the total. On the turn, it is the turn's total and replaces the sum of its model-call spans (see `turn.record`). A usage of any other shape, or with a count that isn't a whole number, is left out and reported to `on_error` each time (`endpoint="traces"`, naming its keys, never its values); it never raises.

### What the SDK writes

<details><summary>The request bodies</summary>

Each write is a `POST` of JSON to the same host as the context call, with `Authorization: Bearer <app key>`. Appcues answers `200 {"ok": true}`; on a `4xx {"message": ...}` nothing is recorded, and `on_error` hears the status, with that message as its `error` (cut to 300 characters, never holding the key). Appcues refuses, and the SDK doesn't check:

- a `track` name starting with `appcues:` or `appcues_synthetic:` (in any case), or `NPS Score`, which are reserved;
- in `identify` and `group`, a property name that is empty or starts with `_`; in `track`, only an empty attribute name (one starting with `_` is accepted, and `sessionId`, `userId` and `_identity` are dropped, not refused);
- a blank (whitespace-only) `track` or score name;
- more than 50 properties or attributes, names over 255 bytes, a property value over 2,048 bytes as JSON, or values nested over 32 levels;
- a `track` name over 500 bytes or with control characters; control characters in a score's `name`, `label` or `scorer`; a score's `name` or `label` over 255 bytes, its `scorer` over 1,000 bytes or its `comment` over 2,048 bytes; an id over 1,000 bytes.

| Call | Endpoint | Body |
|---|---|---|
| `identify` | `/v1/agent/identify` | `user_id`, `properties` |
| `group` | `/v1/agent/group` | `user_id`, `group_id`, `properties` |
| `track` | `/v1/agent/track` | `user_id`, `name`, `attributes` (your properties), `session_id`, `group_id`, `trace_id` (inside this session's turn), `timestamp` |
| `score` | `/v1/agent/score` | `user_id`, `name`, `session_id`, `group_id`, `trace_id`, `span_id`, `value`, `label`, `data_type`, `source`, `scorer`, `comment`, `retract`, `timestamp` |

`timestamp` is the time of the call in integer Unix milliseconds. Appcues adds the app, the times on profiles and groups, and each event's session, trace and identity, so the SDK doesn't send them; it takes the SDK's name and version from the `User-Agent: appcues-agent-python/<version>` every request carries. Appcues records sessions, experience starts and its own spans from the context and tool calls.

</details>

### Testing

Pass an httpx transport as `http` to see what the SDK sends without a network. `httpx.MockTransport` serves both `init` and `init_async`:

```python
import httpx
from appcues_agent import init

requests = []

def handle(request):
    requests.append(request)
    return httpx.Response(200, json={"items": [], "state": None})

client = init(app_key="app-1:secret", http=httpx.MockTransport(handle))
...
client.flush()  # writes are sent in the background: flush before you look
```

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
pytest
```

## License

MIT. See [LICENSE](LICENSE).