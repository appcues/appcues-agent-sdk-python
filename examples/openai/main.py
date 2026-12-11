"""A terminal chat on the OpenAI Responses API, with Appcues context, analytics and a rating.

Run it from this folder:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env  # then fill it in
    python main.py
"""

import json
import os
import uuid

import appcues_agent
import example_stub
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
# Only for this example: with no keys set, a local stand-in for the model and for Appcues. Leave it out of your app.
example_stub.start("openai")

MODEL = os.environ.get("OPENAI_MODEL") or "gpt-6-luna"
SYSTEM = "You are the assistant in a travel app. Answer in a sentence or two."


# Listen: init. The agent app's key is "<app_id>:<secret>". Keep it on the server.
# With no key the client is off, silently: the chat runs and nothing is sent.
appcues = appcues_agent.init(os.environ.get("APPCUES_APP_KEY"))
# Listen: sends the app's AI spans to Appcues' agent analytics (a gen_ai.* attribute, user.id or
# session.id: the turns, model and tool calls here; not HTTP requests). If your app already
# traces, add appcues.span_processor() to its tracer provider instead.
appcues.start_tracing(service_name="openai-example")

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

openai = OpenAI()  # reads OPENAI_API_KEY


def read(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def main():
    # Use the user id your Appcues web or mobile SDK uses, so targeting matches.
    user_id = os.environ.get("APPCUES_USER_ID") or "example-user"
    # Act: the user's profile properties that targeting needs, from your app's own records. They go
    # with the first turn's context call, which Appcues writes before it picks, so the first turn's
    # context already targets on them. Sent until Appcues answers with a state.
    profile = {"plan": "pro", "role": "admin"}
    # Listen: the handle for this conversation. It sends nothing; a server app makes one per request
    # with its conversation's id.
    session = appcues.session(user_id, session_id=str(uuid.uuid4()))
    # The conversation. A server app saves all three with its conversation record.
    conversation = []  # the model's input items
    state = None  # Act: Appcues' state, passed to each context() call
    replies = []  # Listen: each reply with its turn's trace id, so a user can rate it

    try:
        print("Chat with the assistant. An empty line ends the chat.")
        while message := read("> "):
            with session.turn(input=message) as turn:  # Listen (more control): one turn per reply
                # Act: every turn, what Appcues gives the model this turn. It stays in the conversation, so
                # later turns still have it; Appcues gives each item once per conversation.
                context = session.context(state=state, properties=profile if state is None else None)
                # Act: kept as soon as it returns, apart from the answer: Appcues gives each item once
                # per conversation, so a model call that fails mustn't take it with it.
                state = context.state
                if context.text:
                    conversation.append({"role": "developer", "content": context.text})
                items = conversation + [{"role": "user", "content": message}]

                cut_off = None
                for step in range(1, MAX_STEPS + 1):
                    # Listen: nothing else traces the model here, so each call gets a span, with the usage
                    # the OpenAI SDK returned, as it came.
                    model_call = turn.start_model_call(model=MODEL, provider="openai")
                    try:
                        response = openai.responses.create(
                            model=MODEL,
                            instructions=SYSTEM,
                            input=items,
                            tools=TOOLS,
                            # The last step allows no tools: the model answers, and the history ends on it.
                            tool_choice="none" if step == MAX_STEPS else "auto",
                        )
                    except BaseException as error:  # a rate limit, a 5xx, Ctrl-C: the span fails, the turn too
                        model_call.fail(error)
                        raise
                    model_call.end(output=response.output_text, usage=response.usage)
                    if response.status != "completed":
                        # Cut off (the token limit, a content filter): a tool call in it may be partial,
                        # so none of it runs.
                        cut_off = response.incomplete_details.reason if response.incomplete_details else response.status
                        break
                    items += response.output
                    calls = [item for item in response.output if item.type == "function_call"]
                    if not calls:
                        break
                    for call in calls:  # each call by its tool's name
                        if call.name == definition["name"]:
                            # Act: Appcues' tool goes to the SDK, with the JSON string as given.
                            output = session.handle_tool_call(call.arguments).text
                        else:
                            # An error goes back as the output's text: function_call_output has no error flag.
                            output, _is_error = run_app_tool(turn, call.name, call.call_id, call.arguments)
                        items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})

                reply = response.output_text
                if cut_off or not reply:
                    # Not an answer: shown, but not kept in the history or numbered for a rating.
                    # Listen: the turn records it and fails.
                    problem = f"Cut off: {cut_off}" if cut_off else "No answer"
                    turn.record(output=reply or None, model=response.model, provider="openai")
                    turn.fail(problem)
                    print(f"{reply} ({problem}.)".strip())
                    continue
                # Listen: the reply and the model; the model-call spans already count the tokens.
                turn.record(output=reply, model=response.model, provider="openai")
            conversation = items  # the answer is done: its tool calls and its reply join the history
            replies.append({"text": reply, "trace_id": turn.trace_id})
            print(f"[{len(replies)}] {reply}")

        # Listen: a rating of one reply, sent as a score on its turn.

        rate(session, replies)
    finally:
        # Listen: sends the spans and writes still queued before the process exits, even after Ctrl-C.
        appcues.shutdown()


def rate(session, replies):
    """A thumbs up or down on one reply, scored on the turn that produced it."""
    rating = read("Rate a reply: its number and y or n (2 y), or Enter to skip: ").split()
    if len(rating) == 2 and rating[0].isdigit() and 1 <= int(rating[0]) <= len(replies) and rating[1] in ("y", "n"):
        up = rating[1] == "y"
        trace_id = replies[int(rating[0]) - 1]["trace_id"]
        session.score("user_feedback", trace_id=trace_id, source="user", value=up, label="up" if up else "down")


if __name__ == "__main__":
    main()
