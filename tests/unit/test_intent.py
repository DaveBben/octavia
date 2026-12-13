"""The model call, against a fake of llama-swap's OpenAI-compatible endpoint."""

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import pytest

from octavia.exceptions import ModelUnavailableError, OctaviaError
from octavia.intent import (
    Intent,
    Interpreter,
    NoRequest,
    NotAddressed,
    SwitchAreas,
    Unsupported,
)

LLM_URL = "http://ai.test:8080/v1"
MODEL = "qwen3-4b-2507"
AREAS = ["living room", "kitchen", "bedroom"]


def call(name: str, arguments: object) -> dict[str, object]:
    """One tool call as the server sends it: the arguments are a JSON string."""
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def lights(areas: object, state: object) -> dict[str, object]:
    return call("set_area_lights", {"areas": areas, "state": state})


def reply(
    *, calls: list[dict[str, object]] | None = None, text: str | None = None
) -> httpx.Response:
    message: dict[str, object] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(200, json={"choices": [{"message": message}]})


@dataclass
class Fake:
    """Records what the client sends; `answer` is what the server sends back."""

    response: httpx.Response = field(default_factory=lambda: reply(text="IGNORE"))
    # When set, answers in place of `response`.
    answer: Callable[[httpx.Request], Awaitable[httpx.Response]] | None = None
    requests: list[httpx.Request] = field(default_factory=list)

    def respond(self, response: httpx.Response) -> None:
        self.response = response
        self.answer = None

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answer is not None:
            return await self.answer(request)
        return self.response


def sent(server: Fake) -> dict[str, Any]:
    """The JSON body of the last request the fake was sent."""
    assert server.requests, "nothing was sent"
    parsed = json.loads(server.requests[-1].content)
    assert isinstance(parsed, dict)
    return parsed


@pytest.fixture
async def fake() -> AsyncIterator[tuple[Fake, Interpreter]]:
    server = Fake()
    interpreter = Interpreter(
        LLM_URL, MODEL, transport=httpx.MockTransport(server.handle)
    )
    yield server, interpreter
    await interpreter.aclose()


async def ask(
    interpreter: Interpreter,
    transcript: str = "octavia turn on the living room",
    areas: list[str] | None = None,
) -> list[Intent]:
    return await interpreter.interpret(transcript, AREAS if areas is None else areas)


# --- what is sent ---


@pytest.mark.anyio
async def test_it_posts_to_chat_completions_under_the_llm_url(
    fake: tuple[Fake, Interpreter],
) -> None:
    server, client = fake

    await ask(client)

    assert [(r.method, str(r.url)) for r in server.requests] == [
        ("POST", "http://ai.test:8080/v1/chat/completions")
    ]


@pytest.mark.anyio
async def test_it_names_the_configured_model_and_asks_for_the_prompt_cache(
    fake: tuple[Fake, Interpreter],
) -> None:
    server, client = fake

    await ask(client)

    assert sent(server)["model"] == "qwen3-4b-2507"
    assert sent(server)["cache_prompt"] is True
    assert sent(server)["stream"] is False


@pytest.mark.anyio
async def test_it_offers_one_tool_set_area_lights_with_areas_and_state(
    fake: tuple[Fake, Interpreter],
) -> None:
    server, client = fake

    await ask(client)

    tools = sent(server)["tools"]
    assert isinstance(tools, list)
    assert len(tools) == 1
    function = tools[0]["function"]
    assert function["name"] == "set_area_lights"
    properties = function["parameters"]["properties"]
    assert properties["areas"]["type"] == "array"
    assert properties["areas"]["items"] == {"type": "string"}
    assert properties["state"]["enum"] == ["on", "off"]
    assert sorted(function["parameters"]["required"]) == ["areas", "state"]


@pytest.mark.anyio
async def test_the_transcript_and_every_area_name_reach_the_model(
    fake: tuple[Fake, Interpreter],
) -> None:
    server, client = fake

    await ask(client, "kitchen lights off octavia", ["kitchen", "garden shed"])

    last = sent(server)["messages"][-1]  # the request itself comes after any examples
    assert last["role"] == "user"
    assert "kitchen lights off octavia" in last["content"]
    assert "garden shed" in last["content"]
    assert "kitchen, garden shed" in last["content"]


@pytest.mark.anyio
async def test_the_system_prompt_is_the_same_for_every_request(
    fake: tuple[Fake, Interpreter],
) -> None:  # it is what llama-server's prompt cache reuses
    server, client = fake

    await ask(client, "octavia turn on the living room", ["living room", "kitchen"])
    first = sent(server)["messages"][0]
    await ask(client, "turn off the office octavia", ["office"])
    second = sent(server)["messages"][0]

    assert first["role"] == "system"
    assert first == second


# --- AC-7, AC-8, AC-18: what comes back ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("areas", "state"),
    [
        (["living room"], "on"),
        (["kitchen", "bedroom"], "off"),
        (["ALL"], "off"),
        (["HERE"], "on"),
    ],
)
async def test_a_set_area_lights_call_becomes_a_switch(
    fake: tuple[Fake, Interpreter],
    areas: list[str],
    state: Literal["on", "off"],
) -> None:
    server, client = fake
    server.respond(reply(calls=[lights(areas, state)]))

    assert await ask(client) == [SwitchAreas(tuple(areas), state)]


@pytest.mark.anyio
async def test_two_calls_become_two_switches_in_the_order_given(
    fake: tuple[Fake, Interpreter],
) -> None:  # AC-18: "living room on and kitchen off"
    server, client = fake
    server.respond(
        reply(calls=[lights(["living room"], "on"), lights(["kitchen"], "off")])
    )

    assert await ask(client, "octavia living room on and kitchen off") == [
        SwitchAreas(("living room",), "on"),
        SwitchAreas(("kitchen",), "off"),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("IGNORE", NotAddressed()),  # AC-7 "Did Octavia turn the lights off?"
        ("UNSUPPORTED", Unsupported()),  # AC-8 dim, toggle, no state
        ("GARBLED", NoRequest()),  # AC-6 "turn on the mmhm"
        ("  Ignore.\n", NotAddressed()),
        ("unsupported.", Unsupported()),
    ],
)
async def test_a_word_instead_of_a_call_says_why_nothing_is_switched(
    fake: tuple[Fake, Interpreter], text: str, expected: Intent
) -> None:
    server, client = fake
    server.respond(reply(text=text))

    assert await ask(client, "octavia is great") == [expected]


# --- AC-21: the model fails ---


# already passing: guards the error's place in the hierarchy (the stub defines it).
def test_a_model_failure_is_an_octavia_error() -> None:
    assert issubclass(ModelUnavailableError, OctaviaError)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(503, text="loading model"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"unexpected": True}),
        reply(text="I am not sure what you mean."),
        reply(text=""),
        reply(text=None),
        reply(calls=[call("get_weather", {"when": "now"})]),
        reply(calls=[lights(["living room"], "toggle")]),
        reply(calls=[lights(["living room"], None)]),
        reply(calls=[lights("living room", "on")]),
        reply(calls=[lights([], "on")]),
        reply(calls=[lights([7], "on")]),
        reply(calls=[{"function": {"name": "set_area_lights", "arguments": "{oops"}}]),
        reply(calls=[lights(["kitchen"], "on"), lights(["x"], "dim")]),
    ],
    ids=[
        "http 500",
        "http 503",
        "body is not json",
        "no choices",
        "no choices key",
        "unrecognised words",
        "empty words",
        "no content",
        "another tool",
        "state toggle",
        "no state",
        "areas as a string",
        "no areas",
        "area not a string",
        "arguments not json",
        "one good call, one bad",
    ],
)
async def test_a_failed_or_unreadable_answer_raises_model_unavailable(
    fake: tuple[Fake, Interpreter], response: httpx.Response
) -> None:
    server, client = fake
    server.respond(response)

    with pytest.raises(ModelUnavailableError):
        await ask(client)


@pytest.mark.anyio
async def test_an_unreachable_server_raises_model_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    interpreter = Interpreter(LLM_URL, MODEL, transport=httpx.MockTransport(refuse))
    try:
        with pytest.raises(ModelUnavailableError):
            await ask(interpreter)
    finally:
        await interpreter.aclose()


@pytest.mark.anyio
async def test_a_closed_interpreter_raises_model_unavailable(
    fake: tuple[Fake, Interpreter],
) -> None:
    server, interpreter = fake
    await interpreter.aclose()

    with pytest.raises(ModelUnavailableError):
        await ask(interpreter)

    assert server.requests == []


@pytest.mark.anyio
async def test_it_does_not_go_through_a_proxy_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # the transcript stays in the home (AC-16)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    body = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "IGNORE"}}]}
    ).encode()

    async def serve_once(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"Content-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body)
        )
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(serve_once, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        interpreter = Interpreter(f"http://127.0.0.1:{port}/v1", MODEL)
        try:
            assert await ask(interpreter) == [NotAddressed()]
        finally:
            await interpreter.aclose()


SHORT_LIMIT_S = 0.2  # for the test that runs the limit out


@pytest.mark.anyio
async def test_no_answer_within_the_limit_raises_model_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # already passing: a client that ignores timeout_s now fails it, not only the 1 s budget.
    # The module's own limit is longer than the answer takes: only timeout_s can fail it.
    monkeypatch.setattr("octavia.intent.TIMEOUT_S", 4 * SHORT_LIMIT_S)
    server = Fake()

    async def too_slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(2 * SHORT_LIMIT_S)
        return reply(calls=[lights(["living room"], "on")])

    server.answer = too_slow
    client = Interpreter(
        LLM_URL,
        MODEL,
        transport=httpx.MockTransport(server.handle),
        timeout_s=SHORT_LIMIT_S,
    )
    started = time.monotonic()
    try:
        with pytest.raises(ModelUnavailableError):
            await ask(client)
    finally:
        await client.aclose()

    assert time.monotonic() - started >= SHORT_LIMIT_S


def test_the_limit_is_2_seconds_unless_given() -> None:  # AC-21
    assert inspect.signature(Interpreter).parameters["timeout_s"].default == 2.0
