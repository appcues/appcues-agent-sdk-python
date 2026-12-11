"""A chat endpoint on FastAPI that streams its reply from the OpenAI Responses API, with Appcues
context, analytics and a rating.

Run it from this folder:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env  # then fill it in
    uvicorn main:app

Then chat with it with curl: see README.md.
"""

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager

import appcues_agent
import example_stub
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()
# Only for this example: with no keys set, a local stand-in for the model and for Appcues. Leave it out of your app.
example_stub.start("openai")

MODEL = os.environ.get("OPENAI_MODEL") or "gpt-6-luna"
SYSTEM = "You are the assistant in a travel app. Answer in a sentence or two."


# Listen: init, once per process. The agent app's key is "<app_id>:<secret>". Keep it on the server.
# With no key the client is off, silently: the chat runs and nothing is sent.
appcues = appcues_agent.init_async(os.environ.get("APPCUES_APP_KEY"))
# Listen: sends the app's AI spans to Appcues' agent analytics (a gen_ai.* attribute, user.id or
# session.id: the turns, model and tool calls here; not HTTP requests). If your app already
# traces, add appcues.span_processor() to its tracer provider instead.
appcues.start_tracing(service_name="fastapi-example")

MAX_STEPS = 5  # model calls per turn; the last one allows no tools, so the turn ends with an answer


def check_hours(place):
    """Your app's own tool. A mock: a real one would look the hours up."""
    return f"{place} is open 9am to 5pm today."


APP_TOOLS = {"check_hours": check_hours}  # the app's own tools, by the name the model calls


def run_app_tool(turn, name, call_id, arguments):
    """One of the app's own tools, by name, traced as a tool call in the turn. Returns the text for
    the model and whether it is an error. An unknown name, arguments that don't fit or a tool that
    raises becomes an error the model sees, with the span failed, and the turn goes on."""
    # Listen: the app's own tool, traced as a tool call in the turn.
    tool_call = turn.start_tool_call(name, call_id=call_id, arguments=arguments)
    try:
        if name not in APP_TOOLS:
            raise LookupError(f"No tool named {name}.")
        output = APP_TOOLS[name](**json.loads(arguments))
    except Exception as error:
        tool_call.fail(error)
        return f"Error: {error}", True
    tool_call.end(result=output)
    return output, False


# Act: Appcues' tool, wrapped for the Responses API. The model loads Appcues' library items with it.
definition = appcues_agent.tool()
TOOLS = [
    {
        "type": "function",
        "name": definition["name"],
        "description": definition["description"],
        "parameters": definition["inputSchema"],
        "strict": True,
    },
    {
        "type": "function",
        "name": "check_hours",
        "description": "Today's opening hours of a place the user asks about, such as a resort or a museum.",
        "parameters": {
            "type": "object",
            "properties": {"place": {"type": "string", "description": "The place's name."}},
            "required": ["place"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

openai = AsyncOpenAI()  # reads OPENAI_API_KEY

# The conversations, by id. In memory for this example: your app saves them with its conversation
# records. Each keeps its user, the model's input items, Appcues' state and its answers' trace ids,
# by answer id, so the user can rate one. Its lock lets one turn run at a time; an app with more
# than one process takes a lock its database or cache holds.
conversations = {}


@asynccontextmanager
async def lifespan(app):
    yield
    # Listen: sends the spans and writes still queued before the server exits.
    await appcues.shutdown()


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str  # your app takes it from its login, not from the request
    message: str
    # None: a new conversation, its id in the x-conversation-id header. A header holds only ASCII,
    # so the id is limited to letters, digits, "-", "_" and ".".
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,128}$")


class RateRequest(BaseModel):
    user_id: str  # your app takes it from its login, not from the request
    conversation_id: str
    answer_id: str  # from the x-answer-id header of the answer's /chat response
    up: bool


@app.post("/chat")
async def chat(request: ChatRequest):
    conversation_id = request.conversation_id or str(uuid.uuid4())
    conversation = conversations.get(conversation_id)
    if conversation is None:
        conversation = {"user_id": request.user_id, "input": [], "state": None, "answers": {}, "lock": asyncio.Lock()}
        conversations[conversation_id] = conversation
    elif conversation["user_id"] != request.user_id:
        raise HTTPException(404, "No such conversation.")
    # Listen: the handle for this conversation, made per request with its id. It sends nothing.
    session = appcues.session(request.user_id, session_id=conversation_id)
    answer_id = str(uuid.uuid4())  # the id to rate this answer by, once it has finished
    return StreamingResponse(
        reply(session, conversation, request.message, answer_id),
        media_type="text/plain",
        headers={"x-conversation-id": conversation_id, "x-answer-id": answer_id},
    )


async def reply(session, conversation, message, answer_id):
    """The reply, streamed as the model writes it."""
    # One turn at a time in a conversation: a message sent while a reply streams waits here, then
    # answers with that reply in its history.
    async with conversation["lock"]:
        # Listen (more control): one turn per reply. It names the user and the conversation, and records
        # the reply. It opens in the generator the response streams from, so it lasts until the last
        # chunk. If the client goes away mid-stream, the turn ends without an error.
        async with session.turn(input=message) as turn:
            # Act: every turn, what Appcues gives the model this turn. The user's profile properties
            # that it targets on go with it, from your app's own records: Appcues writes them first.
            context = await session.context(state=conversation["state"], properties={"plan": "pro", "role": "admin"})
            # Act: kept as soon as it returns, apart from the answer: Appcues gives each item once per
            # conversation, so a model call that fails mustn't take it with it.
            conversation["state"] = context.state
            if context.text:
                conversation["input"].append({"role": "developer", "content": context.text})
            items = conversation["input"] + [{"role": "user", "content": message}]

            text, cut_off = "", None  # text: the last response's, the answer
            for step in range(1, MAX_STEPS + 1):
                # Listen: nothing else traces the model here, so each call gets a span, with the usage
                # the OpenAI SDK returned, as it came. A streamed response brings it on its last event.
                model_call = turn.start_model_call(model=MODEL, provider="openai")
                response, streamed = None, ""
                try:
                    stream = await openai.responses.create(
                        model=MODEL,
                        instructions=SYSTEM,
                        input=items,
                        tools=TOOLS,
                        # The last step allows no tools: the model answers, and the history ends on it.
                        tool_choice="none" if step == MAX_STEPS else "auto",
                        stream=True,
                    )
                    async with stream:
                        async for event in stream:
                            if event.type == "response.output_text.delta":
                                streamed += event.delta
                                yield event.delta
                            elif event.type in ("response.completed", "response.incomplete", "response.failed"):
                                response = event.response
                    if response is None or response.status == "failed":
                        raise RuntimeError(response.error.message if response and response.error else "No response.")
                except Exception as error:  # a rate limit, a timeout, a 5xx: the span fails, the turn too
                    model_call.fail(error)
                    raise
                finally:
                    # Ends it once: after a failure, as failed; after a disconnect, with what streamed.
                    model_call.end(output=streamed, usage=response.usage if response else None)
                # Only the last response's text is the answer: text before a tool call streams, but
                # it's a preamble, never saved or rated on its own.
                text = streamed
                if response.status != "completed":
                    # Cut off (the token limit, a content filter): a tool call in it may be partial, so
                    # none of it runs.
                    cut_off = response.incomplete_details.reason if response.incomplete_details else response.status
                    break
                items += response.output
                calls = [item for item in response.output if item.type == "function_call"]
                if not calls:
                    break
                for call in calls:  # each call by its tool's name
                    if call.name == definition["name"]:
                        # Act: Appcues' tool goes to the SDK, with the JSON string as given.
                        output = (await session.handle_tool_call(call.arguments)).text
                    else:
                        # An error goes back as the output's text: function_call_output has no error flag.
                        output, _is_error = run_app_tool(turn, call.name, call.call_id, call.arguments)
                    items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})
            if cut_off or not text:
                # Not an answer: what streamed stays on the user's screen, but it isn't kept in the
                # history and can't be rated. Listen: the turn records it and fails.
                problem = f"Cut off: {cut_off}" if cut_off else "No answer"
                yield f" ({problem}.)\n"
                turn.record(output=text or None, model=response.model, provider="openai")
                turn.fail(problem)
                return
            # Listen: the reply and the model; the model-call spans already count the tokens.
            turn.record(output=text, model=response.model, provider="openai")
        # Saved once the answer is done, so a turn the client left doesn't leave half a tool exchange in
        # the history. Listen: its trace id, by its answer id, so the user can rate it.
        conversation["input"] = items
        conversation["answers"][answer_id] = turn.trace_id
        yield "\n"


@app.post("/rate", status_code=204)
async def rate(request: RateRequest):
    """A thumbs up or down on one of the user's answers, by its id, scored on the turn that
    produced it. An answer that didn't finish has none to rate."""
    conversation = conversations.get(request.conversation_id)
    trace_id = None
    if conversation is not None and conversation["user_id"] == request.user_id:
        trace_id = conversation["answers"].get(request.answer_id)
    if trace_id is None:
        raise HTTPException(404, "No such answer.")
    session = appcues.session(request.user_id, session_id=request.conversation_id)
    # Listen: a rating, sent as a score on the answer's turn.
    session.score(
        "user_feedback",
        trace_id=trace_id,
        source="user",
        value=request.up,
        label="up" if request.up else "down",
    )
