"""A terminal chat on the OpenAI Agents SDK, with Appcues context, analytics and a rating.

Listen needs no turn code here: the Agents SDK's own tracing is what Appcues gets. The example only
names the user and the conversation on a span around each reply.

Run it from this folder:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env  # then fill it in
    python main.py
"""

import asyncio
import os
import uuid

import appcues_agent
import example_stub
from agents import (
    Agent,
    FunctionTool,
    MaxTurnsExceeded,
    ModelBehaviorError,
    RunConfig,
    RunContextWrapper,
    Runner,
    function_tool,
)
from dotenv import load_dotenv
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

load_dotenv()
# Only for this example: with no keys set, a local stand-in for the model and for Appcues. Leave it out of your app.
example_stub.start("openai")

MODEL = os.environ.get("OPENAI_MODEL") or "gpt-6-luna"
SYSTEM = "You are the assistant in a travel app. Answer in a sentence or two."


# Listen: init. The Agents SDK runs on asyncio, so this is the async client. The agent app's key is
# "<app_id>:<secret>". Keep it on the server.
# With no key the client is off, silently: the chat runs and nothing is sent.
appcues = appcues_agent.init_async(os.environ.get("APPCUES_APP_KEY"))
# Listen: sends the app's AI spans to Appcues' agent analytics. If your app already traces, add
# appcues.span_processor() to its tracer provider instead. By default Appcues gets the spans with a
# GenAI attribute (gen_ai.*), user.id or session.id. OpenInference, below, marks its spans with
# openinference.span.kind instead, so those go too.
appcues.start_tracing(
    service_name="openai-agents-example",
    should_export_span=lambda span: (
        appcues_agent.is_default_export_span(span) or "openinference.span.kind" in (span.attributes or {})
    ),
)
# Listen: the Agents SDK's own traces go to OpenAI. The instrumentor sends them to the provider above
# instead: the agent run, its model calls with their token usage, and its tool calls.
OpenAIAgentsInstrumentor().instrument()
tracer = trace.get_tracer("openai-agents-example")

MAX_STEPS = 5  # model calls per reply, so a model that keeps calling tools stops


async def run_appcues_tool(ctx: RunContextWrapper, arguments: str) -> str:
    # Act: the run's context is this request's Appcues session (Runner.run_streamed(context=session)).
    return (await ctx.context.handle_tool_call(arguments)).text  # the JSON string, as given


# Act: Appcues' tool, as an Agents SDK tool. The model loads Appcues' library items with it.
definition = appcues_agent.tool()
appcues_tool = FunctionTool(
    name=definition["name"],
    description=definition["description"],
    params_json_schema=definition["inputSchema"],
    on_invoke_tool=run_appcues_tool,
)


@function_tool
def check_hours(place: str) -> str:
    """Today's opening hours of a place the user asks about, such as a resort or a museum.

    Args:
        place: The place's name.
    """
    return f"{place} is open 9am to 5pm today."  # your app's own tool; a mock


# One agent for every user: each run gets its user's session as its context.
agent = Agent(name="Travel assistant", instructions=SYSTEM, model=MODEL, tools=[appcues_tool, check_hours])


async def read(prompt):
    try:
        return (await asyncio.to_thread(input, prompt)).strip()
    except EOFError:
        return ""


async def main():
    # session and score aren't awaited; context, handle_tool_call and shutdown are.
    # Use the user id your Appcues web or mobile SDK uses, so targeting matches.
    user_id = os.environ.get("APPCUES_USER_ID") or "example-user"
    # Act: the user's profile properties that targeting needs, from your app's own records. They go
    # with the first turn's context call, which Appcues writes before it picks, so the first turn's
    # context already targets on them. Sent until Appcues answers with a state.
    profile = {"plan": "pro", "role": "admin"}
    conversation_id = str(uuid.uuid4())
    # Act: the handle for this conversation, for context, Appcues' tool and the rating. It sends
    # nothing; a server app makes one per request with its conversation's id.
    session = appcues.session(user_id, session_id=conversation_id)
    # The conversation. A server app saves all three with its conversation record.
    history = []  # the agent's input items
    state = None  # Act: Appcues' state, passed to each context() call
    replies = []  # Listen: each reply with its trace id, so a user can rate it

    try:
        print("Chat with the assistant. An empty line ends the chat.")
        while message := await read("> "):
            # Listen: name the user and the conversation. A web app sets these on its request span; a
            # terminal chat has none, so each reply runs in a span of its own that the agent's spans
            # nest under.
            with tracer.start_as_current_span(
                "chat", attributes={"user.id": user_id, "session.id": conversation_id}
            ) as span:
                # Act: every turn, what Appcues gives the model this turn. It stays in the history, so later
                # turns still have it; Appcues gives each item once per conversation. Kept as soon as it
                # returns, apart from the answer, so a model call that fails doesn't take it with it.
                context = await session.context(state=state, properties=profile if state is None else None)
                state = context.state
                if context.text:
                    history.append({"role": "developer", "content": context.text})
                result = Runner.run_streamed(
                    agent,
                    history + [{"role": "user", "content": message}],
                    context=session,
                    max_turns=MAX_STEPS,
                    # A tool the agent doesn't have goes back to the model as an error, as in the other
                    # examples, instead of ending the run.
                    run_config=RunConfig(tool_not_found_behavior="return_error_to_model"),
                )
                problem = None
                try:
                    async for event in result.stream_events():  # the reply's text as it arrives
                        if event.type == "raw_response_event" and event.data.type == "response.output_text.delta":
                            print(event.data.delta, end="", flush=True)
                except MaxTurnsExceeded:
                    problem = f"No answer within {MAX_STEPS} steps"
                except ModelBehaviorError:
                    # Cut off (the token limit, a content filter): the Agents SDK runs no tool call from it.
                    problem = "Cut off"
                if problem is None and not result.final_output:
                    problem = "No answer"
                if problem:
                    # Not an answer: shown, but not kept in the history or numbered for a rating.
                    # Listen: the reply's span fails.
                    print(f" ({problem}.)")
                    span.set_status(Status(StatusCode.ERROR, problem))
                    continue
            reply = result.final_output
            history = result.to_input_list()  # the answer is done: the run joins the history
            print(f" [{len(replies) + 1}]")
            # Listen: the reply's trace id, read from that span, to score the reply by. None when
            # nothing records the span.
            span_context = span.get_span_context()
            trace_id = trace.format_trace_id(span_context.trace_id) if span_context.is_valid else None
            replies.append({"text": reply, "trace_id": trace_id})

        # Listen: a rating of one reply, sent as a score on its trace.

        await rate(session, replies)
    finally:
        # Listen: sends the spans and writes still queued before the process exits, even after Ctrl-C.
        await appcues.shutdown()


async def rate(session, replies):
    """A thumbs up or down on one reply, scored on the trace that produced it."""
    rating = (await read("Rate a reply: its number and y or n (2 y), or Enter to skip: ")).split()
    if len(rating) == 2 and rating[0].isdigit() and 1 <= int(rating[0]) <= len(replies) and rating[1] in ("y", "n"):
        up = rating[1] == "y"
        trace_id = replies[int(rating[0]) - 1]["trace_id"]
        session.score("user_feedback", trace_id=trace_id, source="user", value=up, label="up" if up else "down")


if __name__ == "__main__":
    asyncio.run(main())
