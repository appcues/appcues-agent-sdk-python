# Examples

Three terminal chats, one message per line, all in one session, and a FastAPI server that streams its replies. Each shows a full install in one file: **Listen** (the agent's conversations in Appcues' agent analytics), then **Act** (Appcues changes what the agent does). Comments mark each `Listen:` and `Act:` block, so you can see which lines are the minimum install. Copy the one closest to your stack.

| Folder | Model | Client |
|---|---|---|
| [`openai/`](openai/main.py) | OpenAI Responses API (`openai`), no framework | `init` |
| [`anthropic/`](anthropic/main.py) | Anthropic Messages API (`anthropic`), no framework | `init` |
| [`openai-agents/`](openai-agents/main.py) | OpenAI Agents SDK (`openai-agents`), streamed with `Runner.run_streamed`, traced by OpenInference's instrumentor. Listen out of the box: no turn code | `init_async` |
| [`fastapi/`](fastapi/README.md) | OpenAI Responses API, streamed from a FastAPI endpoint | `init_async` |

Each has the app's own tool beside Appcues' (`check_hours`, a mock), traced as a tool-call span with `turn.start_tool_call` in the examples without a framework (the Agents SDK's instrumentor traces it in `openai-agents/`), calls routed by tool name (an unknown name, arguments that don't fit or a tool that raises go back to the model as an error result, with the tool span failed, and the turn goes on; in `openai-agents/` the Agents SDK does this, with `tool_not_found_behavior="return_error_to_model"` for an unknown name), and a cap of 5 model calls per turn, so a model that keeps calling tools stops. In the examples without a framework the last call allows no tools (`tool_choice` none), so the turn still ends on the model's answer and the history stays valid for the next turn; the Agents example stops with "(No answer within 5 steps.)", fails the turn and keeps that reply out of its history.

Each one has these parts, in the order of the SDK's README:

**Listen, out of the box**

1. `init` with the agent app's key from the environment, and nothing else. For the other options, such as `endpoint` (another host) and `on_error` (hear each failure; with none, each is logged as one warning), see the SDK README's [Options](../README.md#options) and [Errors](../README.md#errors).
2. `start_tracing()`, so the app's AI spans reach Appcues' agent analytics: by default those with a GenAI attribute (`gen_ai.*`), `user.id` or `session.id`, so the turns, model calls and tool calls go and an HTTP request's span doesn't. That's for an app with no tracing of its own: if the app already has a tracer provider, `start_tracing()` registers nothing and returns `False`, so add `span_processor()` to that provider instead. In `openai-agents/` that's all Listen takes: the Agents SDK's own tracing (through OpenInference's instrumentor) is what Appcues gets, with no turn code. OpenInference marks its spans with `openinference.span.kind`, not `gen_ai.*`, so that example passes a `should_export_span` that sends those too.

In your app, with no `APPCUES_APP_KEY`, `init` gives a client that is off, silently: the chat runs with nothing sent. Here the stub Appcues stands in instead; `EXAMPLE_STUB_APPCUES=off` runs an example with no key, as a test of that.
3. The two profile properties targeting needs, passed to the first turn's `context(properties=...)` (and again until Appcues answers with a state), which Appcues writes before it picks. A background `identify` might arrive after the first turn's context is picked. The FastAPI example passes them every turn.

**Name the user and the conversation**

4. `user.id` and `session.id` on a span around each reply. A web app sets them on its request span; a terminal chat has none, so `openai-agents/` starts a plain OpenTelemetry `chat` span per reply, carrying them, and the agent's spans nest under it. In the other examples the turn (next) names them.

**More control, with turns** (the examples without a framework)

5. `session()` for the conversation, with its id, and for each message a `turn()`, closed by `turn.record` with the reply and the model. The token usage goes where the model calls are traced: in the OpenAI and FastAPI examples, a span per model call ended with the `usage` the OpenAI SDK returned, as it came (streamed, on `response.completed`); the Anthropic SDK traces its model calls itself, with the usage, and so does the Agents example's instrumentor.

**Then, in every example**

6. Each answer kept with its trace id: the turn's `trace_id`, or in `openai-agents/` the `chat` span's, read from its span context. Only a finished answer is kept and numbered: a reply cut off partway (the token limit, a content filter), with no text, or stopped at the step cap stays on screen, isn't kept in the history, fails its turn or span, and can't be rated. No tool call from a cut-off reply runs. At the end you rate one answer by its number (`2 y`), sent as a `score` on that trace. (FastAPI: `POST /rate` rates one answer by the id its `/chat` response gave, for the conversation's own user.)
7. `shutdown()` before exit, so the last spans and writes are sent.

**Act**

8. For each reply, a `context()` call with the conversation's `state`, keeping the `state` it returns. Its `text` goes into the conversation as a message on that turn (a developer message for OpenAI, before the user's; for Anthropic, a system message right after the user's, which only the app can write. Claude Sonnet 5 and older models refuse that system message: put the text in the user's message there). Appcues gives each item once per conversation, so the examples keep the `state` and the `text` as soon as `context()` returns, apart from the answer: a turn that doesn't finish doesn't lose them. A system message must be followed by an assistant message, so the Anthropic example adds its text to the history with the turn's answer, and a turn with no answer carries it to the next turn. `openai-agents/` makes a `session()` for these Act calls and the rating.
9. The `appcues_agent_context` tool, from `appcues_agent.tool()` wrapped for that API, with the model's calls passed to `handle_tool_call`.

The conversation, its `state` and the replies' trace ids are what a server app saves with its conversation record, as the FastAPI example does per conversation id. The conversation's messages are the model's history, context included, not what your chat UI shows: keep the displayed messages apart.

## Run one

You need Python 3.11 or later. On macOS and many Linux systems the command is `python3`; `python3 --version` shows yours. Each example installs the SDK from this checkout (`../..` in its `requirements.txt`). If you copy an example into your own app, depend on the published package instead (`pip install appcues-agent`).

```bash
cd examples/openai        # or anthropic, openai-agents
python3 -m venv .venv     # once: create the example's virtual environment
. .venv/bin/activate      # each new terminal: use it
pip install -r requirements.txt   # once
python main.py
```

The FastAPI example runs a server instead: see [its README](fastapi/README.md) to start it and chat with `curl -N`.

A virtual environment is a private Python install in `.venv/` (gitignored), so the example's packages don't touch your system Python. Once it is active, `python` and `pip` are its own, whichever command created it. `deactivate` leaves it; deleting `.venv/` removes it. To run again later, only `. .venv/bin/activate` and `python main.py`: no re-create, no re-install.

It runs as it is, with no keys, on a local stub of the model and of Appcues ([`stub/`](stub/example_stub.py), started by the example's `example_stub.start(...)` line). The first line it prints says what it is using. It chats as the user `example-user` (set `APPCUES_USER_ID` to change it), and its first context call writes `plan` and `role` to that user's profile. The stub Appcues gives one immediate item and one library item about ski trips on the first turn only, as Appcues does for a `state` that already has them. The stub model stops partway through a tool call when you say "cut off", loads that item when you mention skiing, snow or mountains, tracks `answer_disputed` when you say an answer is wrong, calls `check_hours` when you ask when something is open, and keeps calling it when you say "forever", to show the step cap. When you say "quietly" it says "Let me check", calls `check_hours`, then answers with no text. It also refuses what the real APIs would, such as an Anthropic system message out of place or an OpenAI tool call with no output, and two things the real APIs allow but an example mustn't do: send back an OpenAI tool call that was cut off partway, or a user message right after a tool result, which means the turn before ended without an answer. The stub Appcues refuses a write (`identify`, `group`, `track`, `score`) without the app key or a field Appcues needs, and prints each score and each context call's `state` and `properties` it gets. One server serves both stubs, the model under `/openai` or `/anthropic` and Appcues under `/appcues`. For tests, `EXAMPLE_STUB_SPANS=1` makes it trace httpx requests and print each span it receives, with its trace id, `user.id` and `session.id`; it refuses a span of the SDK's own request to Appcues, which the SDK never traces.

To use the real services, `cp .env.example .env` and fill in either part (`.env` is gitignored, so your keys stay out of git):

- **The model:** set `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY` for `anthropic/`). The model is `gpt-6-luna` (`claude-haiku-5-5` for `anthropic/`) unless you set `OPENAI_MODEL` (or `ANTHROPIC_MODEL`).
- **Appcues:** set `APPCUES_APP_KEY`, the key of your Agent app. Publish an agent experience to that app to see context arrive; with a conditional item in its library, ask about its topic to see the model load it.

The stub sets the model clients' usual variables (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`) and gives the Appcues SDK's `init` the stub's endpoint (or the host in `APPCUES_ENDPOINT`, if you set it to check against another host), so the example's own code is the same either way and passes only the key. Leave the `example_stub` line out of your app.
