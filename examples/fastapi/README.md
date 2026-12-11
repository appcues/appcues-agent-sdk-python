# FastAPI: a streamed chat endpoint

A FastAPI server whose `POST /chat` streams the reply from the OpenAI Responses API as the model writes it, with the same Appcues install as the terminal examples: **Listen** (each reply in Appcues' agent analytics, recorded as a turn for more control), then **Act** (Appcues' context and tool).

What it shows that the terminal examples don't:

- `init_async` once, at module level, and `await appcues.shutdown()` when the server stops (FastAPI's `lifespan`).
- A `session()` per request, with the conversation's id. It sends nothing, so making one per request costs nothing.
- The turn opened inside the async generator the response streams from, so it lasts until the last chunk. If the client goes away mid-stream, the turn ends without an error.
- A model-call span per streamed call, ended with the usage from the stream's last event (`response.completed`). The OpenAI SDK doesn't trace its calls, so the example does.
- The conversation (its user, the model's input items, Appcues' `state`, each answer's trace id by answer id) kept per conversation id. Here it lives in memory; your app saves it with its conversation records. Appcues' `state` and context text are saved as soon as `context()` returns; the answer only once it's done, so a turn that fails or that the client left doesn't leave half a tool exchange in the history.
- One turn at a time per conversation: a message sent while a reply streams waits for it, then answers with it in the history. The lock here is in memory; an app with more than one process takes one its database or cache holds.
- The user's profile properties passed to `context(properties=...)`, so Appcues has them before it picks this turn's context. A background `identify` might arrive after.
- Only a finished answer is kept and rateable. A reply cut off partway streams what it had, ends with `(Cut off: ...)`, runs none of its tool calls, and fails its turn. Only the last response's text is the answer: text streamed before a tool call is a preamble, so a reply whose last response has no text ends with `(No answer.)` and fails its turn too.

## Run it

You need Python 3.11 or later. See [the examples' README](../README.md#run-one) for what the virtual environment is.

```bash
cd examples/fastapi
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app
```

With no keys it runs on the local stub of the model and of Appcues, as the terminal examples do. To use the real services, `cp .env.example .env` and fill in either part (`.env` is gitignored).

## Chat with it

In another terminal. `-N` shows the reply as it streams:

```bash
curl -N localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id": "example-user", "conversation_id": "c1", "message": "Any tips for a ski trip?"}'
curl -N localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id": "example-user", "conversation_id": "c1", "message": "When is it open?"}'
```

Leave out `conversation_id` to start a new conversation; its id comes back in the `x-conversation-id` header (`curl -i` shows it). Each answer's id comes back in the `x-answer-id` header. In your app, the user id comes from your login, not from the request.

Rate an answer by its id (a 404 for one that didn't finish, or another user's):

```bash
curl -i localhost:8000/rate -H 'content-type: application/json' \
  -d '{"user_id": "example-user", "conversation_id": "c1", "answer_id": "<x-answer-id>", "up": true}'
```

Stop the server with Ctrl-C, so the last spans and writes are sent.

## What reaches Appcues

- The user's `plan` and `role`, with each `context()` call.
- Each message, a turn: the message, the reply and the model, with a `chat` span for each model call and its token usage.
- The `context()` call and each call the model makes to Appcues' tool (through `handle_tool_call`), such as loading a library item or tracking `answer_disputed`. Appcues records these itself.
- Each call to the app's own tool, `check_hours`: a tool-call span in the turn, from `turn.start_tool_call`, with its arguments and result.
- A rating, as a `user_feedback` score on the rated answer's turn.

FastAPI traces its own requests when a tracer provider is set, as `start_tracing()` does. Those spans have no GenAI attribute, `user.id` or `session.id`, so they don't go to Appcues; your other exporters still get them.
