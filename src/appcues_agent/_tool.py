from __future__ import annotations

import copy
import re
from dataclasses import dataclass

NAME = "appcues_agent_context"

# What the model gets back from a failed tool call.
UNAVAILABLE = "Appcues context is unavailable right now. Continue without it."


@dataclass(frozen=True)
class ImmediateItem:
    """Context to add to the conversation."""

    id: str
    body: str


@dataclass(frozen=True)
class ConditionalItem:
    """A library item the model loads by id with the tool, when `condition` holds."""

    id: str
    condition: str | None


def _pairs(description: str) -> dict:
    return {
        "type": ["array", "null"],
        "description": description,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["key", "value"],
            "properties": {
                "key": {"type": "string"},
                "value": {"type": ["string", "number", "boolean", "null"]},
            },
        },
    }


# A copy of Appcues' `GET /v1/agent/tools/appcues_agent_context`. tests/fixtures/tool-definition.json
# is its answer, and a test keeps the two equal.
_DEFINITION = {
    "name": NAME,
    "description": """Read and update Appcues' context for this chat's user. Events and properties you record shape what context is available later.

- load: fetch context by experience_id. Only ids from the library. Do not invent ids.
- track: event name exactly as given. Only a name the user or loaded context explicitly requested. Do not invent names.
- update_profile: property keys exactly as given. Only keys the user or loaded context explicitly requested. Do not invent keys.
""",
    "inputSchema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["action", "experience_id", "name", "attributes", "properties"],
        "properties": {
            "action": {
                "type": ["string", "null"],
                "enum": ["load", "track", "update_profile", None],
                "description": "load extra context, track an event, or update properties",
            },
            "experience_id": {"type": ["string", "null"], "description": "Context id for action load"},
            "name": {
                "type": ["string", "null"],
                "description": "Event name for action track, exactly as requested. Do not invent names.",
            },
            "attributes": _pairs("Optional scalar attributes for action track"),
            "properties": _pairs(
                "User properties for action update_profile. Keys exactly as requested. Do not invent keys."
            ),
        },
    },
}


def tool() -> dict:
    """The `appcues_agent_context` tool definition, `{name, description, inputSchema}`, as Appcues
    gives it. A fresh copy every call. The README shows the wrap for each model API."""
    return copy.deepcopy(_DEFINITION)


def context_text(immediate: list[ImmediateItem], conditional: list[ConditionalItem]) -> str:
    """The context as text to add to the conversation, the same in every Appcues SDK: each
    immediate body in `<instruction>` tags, in order and as given, then the library in
    `<loadable_context>`, joined by blank lines. Empty when there are no items."""
    parts = [f"<instruction>\n{_unclosable(item.body)}\n</instruction>" for item in immediate]
    if conditional:
        parts.append(_library_text(conditional))
    return "\n\n".join(parts)


def _library_text(items: list[ConditionalItem]) -> str:
    rows = "\n".join(f"| {item.id} | {_cell(item.condition)} |" for item in items)
    return (
        "<loadable_context>\n"
        f"More instructions for this chat, loaded when their criteria match: call `{NAME}` with action "
        "`load` and the id as `experience_id`. Do not invent ids.\n\n"
        "| id | criteria |\n| --- | --- |\n"
        f"{rows}\n"
        "</loadable_context>"
    )


# A closing tag inside a body or criteria gets a space after `</`, so it can't end the block.
_CLOSING = re.compile(
    r"</(?=instruction|loadable_context)", re.IGNORECASE | re.ASCII
)  # ASCII case only, as JS and Elixir


def _unclosable(text: str) -> str:
    return _CLOSING.sub("</ ", text)


def _cell(value: str | None) -> str:
    return _unclosable(re.sub(r"\r\n|\r|\n", " ", value or "").replace("|", "\\|"))
