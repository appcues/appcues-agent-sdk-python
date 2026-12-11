"""A terminal chat on the Anthropic Messages API, with Appcues context, analytics and a rating.

Run it from this folder:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env  # then fill it in
    python main.py
"""

import os
import uuid

import appcues_agent
import example_stub
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
# Only for this example: with no keys set, a local stand-in for the model and for Appcues. Leave it out of your app.
example_stub.start("anthropic")

MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
SYSTEM = "You are the assistant in a travel app. Answer in a sentence or two."


# Listen: init. The agent app's key is "<app_id>:<secret>". Keep it on the server.
# With no key the client is off, silently: the chat runs and nothing is sent.
appcues = appcues_agent.init(os.environ.get("APPCUES_APP_KEY"))
# Listen: sends the app's AI spans to Appcues' agent analytics (a gen_ai.* attribute, user.id or
# session.id: the turns, model and tool calls here; not HTTP requests). If your app already
# traces, add appcues.span_processor() to its tracer provider instead.
appcues.start_tracing(service_name="anthropic-example")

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
        output = APP_TOOLS[name](**arguments)
    except Exception as error:
        tool_call.fail(error)
        return f"Error: {error}", True
    tool_call.end(result=output)
    return output, False


# Act: Appcues' tool, wrapped for the Messages API. The model loads Appcues' library items with it.
definition = appcues_agent.tool()
TOOLS = [
    {"name": definition["name"], "description": definition["description"], "input_schema": definition["inputSchema"]},
    {
        "name": "check_hours",
        "description": "Today's opening hours of a place the user asks about, such as a resort or a museum.",
        "input_schema": {
            "type": "object",
            "properties": {"place": {"type": "string", "description": "The place's name."}},
            "required": ["place"],
        },
    },
]

anthropic = Anthropic()  # reads ANTHROPIC_API_KEY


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
    messages = []  # the model's messages
    state = None  # Act: Appcues' state, passed to each context() call
    unseen = ""  # Act: context text from a turn that didn't finish, for the next one
    replies = []  # Listen: each reply with its turn's trace id, so a user can rate it

    try:
        print("Chat with the assistant. An empty line ends the chat.")
        while message := read("> "):
            with session.turn(input=message) as turn:  # Listen (more control): one turn per reply
                # Act: every turn, what Appcues gives the model this turn, as a system message right after
                # the user's: only the app can write one, unlike the user's text. It stays in the
                # conversation, so later turns still have it; Appcues gives each item once per
                # conversation. Claude Sonnet 5 and older models refuse it: put the text in the user's
                # message there.
                context = session.context(state=state, properties=profile if state is None else None)
                # Act: kept as soon as it returns, apart from the answer. A system message must be
                # followed by an assistant message, so it joins the history with the turn's answer;
                # until then it waits in `unseen`, and a turn that doesn't finish leaves it for the next.
                state = context.state
                unseen = "\n\n".join(text for text in (unseen, context.text) if text)
                items = messages + [{"role": "user", "content": message}]
                if unseen:
                    items.append({"role": "system", "content": unseen})
                response = answer(session, turn, items)

                reply = "".join(block.text for block in response.content if block.type == "text")
                finished = response.stop_reason in ("end_turn", "stop_sequence")
                if not finished or not reply:
                    # Not an answer (cut off at max_tokens, a refusal, no text): shown, but not kept in
                    # the history or numbered for a rating. Listen: the turn records it and fails.
                    problem = "No answer" if finished else f"Cut off: {response.stop_reason}"
                    turn.record(output=reply or None, model=response.model, provider="anthropic")
                    turn.fail(problem)
                    print(f"{reply} ({problem}.)".strip())
                    continue
                # Listen: the reply and the model; the Anthropic SDK's spans already count the tokens.
                turn.record(output=reply, model=response.model, provider="anthropic")
            messages, unseen = items, ""  # the answer is done: the turn joins the history
            replies.append({"text": reply, "trace_id": turn.trace_id})
            print(f"[{len(replies)}] {reply}")

        # Listen: a rating of one reply, sent as a score on its turn.

        rate(session, replies)
    finally:
        # Listen: sends the spans and writes still queued before the process exits, even after Ctrl-C.
        appcues.shutdown()


def answer(session, turn, messages):
    """The model's answer to the conversation so far, calling tools as it asks, in at most
    MAX_STEPS calls, the last with no tools. Adds its messages to `messages` and returns the last
    response."""
    for step in range(1, MAX_STEPS + 1):
        # Listen: the Anthropic SDK traces each call itself, with its token usage, inside the turn.
        response = anthropic.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            # The last step allows no tools: the model answers, and the history ends on it.
            tool_choice={"type": "none"} if step == MAX_STEPS else {"type": "auto"},
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            break  # an answer, or cut off: a tool call cut off at max_tokens may be partial, so none runs
        results = []
        for block in response.content:  # each call by its tool's name
            if block.type != "tool_use":
                continue
            if block.name == definition["name"]:
                # Act: Appcues' tool goes to the SDK.
                result = session.handle_tool_call(block.input)
                output, is_error = result.text, result.is_error
            else:
                output, is_error = run_app_tool(turn, block.name, block.id, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return response


def rate(session, replies):
    """A thumbs up or down on one reply, scored on the turn that produced it."""
    rating = read("Rate a reply: its number and y or n (2 y), or Enter to skip: ").split()
    if len(rating) == 2 and rating[0].isdigit() and 1 <= int(rating[0]) <= len(replies) and rating[1] in ("y", "n"):
        up = rating[1] == "y"
        trace_id = replies[int(rating[0]) - 1]["trace_id"]
        session.score("user_feedback", trace_id=trace_id, source="user", value=up, label="up" if up else "down")


if __name__ == "__main__":
    main()
