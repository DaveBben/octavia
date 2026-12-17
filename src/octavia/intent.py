"""What a transcript asks for, as decided by the language model."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Literal

import httpx

# Re-exported: callers that know the error as intent.py's still find it here.
from octavia.exceptions import ModelUnavailableError as ModelUnavailableError

# Past this, from sending the request to the complete answer, the caller is told (AC-21).
TIMEOUT_S = 2.0


@dataclass(frozen=True)
class SwitchAreas:
    areas: tuple[str, ...]  # as said, or "ALL" or "HERE"
    state: Literal["on", "off"]


@dataclass(frozen=True)
class NotAddressed:
    """Talk about Octavia, not a request to it (AC-7)."""


@dataclass(frozen=True)
class Unsupported:
    """A request Octavia can't do: dim, toggle, no on or off (AC-8)."""


@dataclass(frozen=True)
class NoRequest:
    """Octavia was named but no request can be made out (AC-6)."""


Intent = SwitchAreas | NotAddressed | Unsupported | NoRequest

# Fixed text, so llama-server's prompt cache reuses it; what varies goes in the user message.
_SYSTEM = """\
You are the understanding part of Octavia, a voice assistant that switches the lights \
of a home on and off. You get a transcript of what was just said, from speech to text, \
and the names of the home's areas. The transcript contains the name Octavia, which may \
be anywhere in the sentence.

When the speaker tells Octavia to switch lights on or off, call set_area_lights, once \
for each of the two states.
- areas: the area names exactly as the speaker said them, even when a name is not in the \
list; never swap one name for another. "ALL" for all the lights or everything. "HERE" \
for "the lights" or "in here" when no area is named.
- state: "on" or "off", and the speaker must have said it. Never guess it: an area \
with no "on" or "off" is not a switch request.

Otherwise call no tool and answer with exactly one word:
- IGNORE: only a remark or question about Octavia said to someone else, such as about \
what Octavia did, even when it names an area and says on or off. A command or request \
to Octavia is never IGNORE.
- UNSUPPORTED: Octavia is asked for something it can't do: dim, brighten, colour, toggle, \
scenes, weather, any other question, or an area with no on or off.
- GARBLED: a request that can't be made out, such as a switch of something that is not \
a word ("turn off the uh hmm"). A word for a room or place that is not in the list is \
still an area: call the tool."""

# Worked examples, sent as earlier turns of the conversation so the model answers in kind:
# a real tool call, or one word. Each is (said, what the model does).
_SHOT_AREAS = ["den", "porch", "study", "hall", "guest room"]
_SHOTS: list[tuple[str, list[tuple[list[str], str]] | str]] = [
    ("octavia turn on the study", [(["study"], "on")]),
    ("hall lights off octavia", [(["hall"], "off")]),
    ("turn off the den and the porch octavia", [(["den", "porch"], "off")]),
    ("octavia den on and porch off", [(["den"], "on"), (["porch"], "off")]),
    ("turn on the garage octavia", [(["garage"], "on")]),
    ("octavia turn off the cellar lights", [(["cellar"], "off")]),
    ("octavia everything off", [(["ALL"], "off")]),
    ("octavia can you turn the lights on", [(["HERE"], "on")]),
    ("could you turn the lights off octavia", [(["HERE"], "off")]),
    ("octavia lights off in here", [(["HERE"], "off")]),
    ("I asked octavia to turn on the lights", "IGNORE"),
    ("was that octavia", "IGNORE"),
    ("did octavia switch the porch lights on", "IGNORE"),
    ("honey did you tell octavia about the den", "IGNORE"),
    ("octavia is acting weird again", "IGNORE"),
    # A remark on what Octavia did, with an area and a state in it, is still talk (AC-7).
    ("octavia turned the hall lights off again", "IGNORE"),
    ("octavia brighten the study", "UNSUPPORTED"),
    ("octavia study", "UNSUPPORTED"),
    ("octavia guest room", "UNSUPPORTED"),
    ("octavia flip the den", "UNSUPPORTED"),
    ("could you toggle the porch octavia", "UNSUPPORTED"),
    ("octavia turn on the pantry", [(["pantry"], "on")]),
    ("octavia turn off the uh hmm", "GARBLED"),
    ("octavia what time is it", "UNSUPPORTED"),
]

_TOOL = {
    "type": "function",
    "function": {
        "name": "set_area_lights",
        "description": "Switch all the lights in the areas on or off.",
        "parameters": {
            "type": "object",
            "properties": {
                "areas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Area names as said, or ALL, or HERE.",
                },
                "state": {"type": "string", "enum": ["on", "off"]},
            },
            "required": ["areas", "state"],
        },
    },
}

_WORDS: dict[str, Intent] = {
    "IGNORE": NotAddressed(),
    "UNSUPPORTED": Unsupported(),
    "GARBLED": NoRequest(),
}


def _user(transcript: str, areas: list[str]) -> dict[str, str]:
    return {
        "role": "user",
        "content": f"Areas: {', '.join(areas)}\nTranscript: {transcript}",
    }


def _shots() -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM}]
    for n, (said, does) in enumerate(_SHOTS):
        messages.append(_user(said, _SHOT_AREAS))
        if isinstance(does, str):
            messages.append({"role": "assistant", "content": does})
            continue
        calls = [
            {
                "id": f"shot{n}_{i}",
                "type": "function",
                "function": {
                    "name": "set_area_lights",
                    "arguments": json.dumps({"areas": areas, "state": state}),
                },
            }
            for i, (areas, state) in enumerate(does)
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages += [
            {"role": "tool", "tool_call_id": c["id"], "content": "done"} for c in calls
        ]
    return messages


_PREFIX = _shots()


class Interpreter:
    """Asks the model what a transcript wants, over one long-lived connection."""

    def __init__(
        self,
        llm_url: str,
        model: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = TIMEOUT_S,
    ) -> None:
        self._url = f"{llm_url}/chat/completions"
        self._model = model
        self._timeout_s = timeout_s
        # No proxy: the transcript goes to the AI server directly, never via one (AC-16).
        self._client = httpx.AsyncClient(trust_env=False, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def interpret(self, transcript: str, areas: list[str]) -> list[Intent]:
        """What `transcript` asks for: one SwitchAreas per tool call, else one intent.

        Raises ModelUnavailableError when the server fails, answers badly, or
        takes over `timeout_s`.
        """
        body = {
            "model": self._model,
            "stream": False,
            "temperature": 0,
            "cache_prompt": True,
            "tools": [_TOOL],
            "messages": [*_PREFIX, _user(transcript, areas)],
        }
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._client.post(self._url, json=body)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            if message.get("tool_calls"):
                return [_switch(call) for call in message["tool_calls"]]
            word = (message.get("content") or "").strip().strip(".").upper()
            return [_WORDS[word]]
        except ModelUnavailableError:
            raise
        except Exception as error:
            raise ModelUnavailableError(
                f"the model failed or ran out of time: {error!r}"
            ) from error


def _switch(call: dict[str, Any]) -> SwitchAreas:
    function = call["function"]
    if function["name"] != "set_area_lights":
        raise ModelUnavailableError(f"unknown tool {function['name']!r}")
    arguments = json.loads(function["arguments"])
    areas, state = arguments["areas"], arguments["state"]
    if not (
        isinstance(areas, list)
        and areas
        and all(isinstance(area, str) for area in areas)
        and state in ("on", "off")
    ):
        raise ModelUnavailableError(f"bad arguments {arguments!r}")
    return SwitchAreas(tuple(areas), state)
