"""Speech to text against a fake of the AI server's realtime endpoint, on localhost."""

import asyncio
import inspect
import json
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np
import pytest
from websockets.asyncio.server import ServerConnection, serve

from octavia.exceptions import OctaviaError, TranscriptionError
from octavia.stt import Transcriber

SESSION_UPDATE = {
    "type": "session.update",
    "session": {"sample_rate": 16000, "language": "en"},
}
COMMIT = {"type": "input_audio_buffer.commit"}
COMPLETED = "conversation.item.input_audio_transcription.completed"
DELTA = "conversation.item.input_audio_transcription.delta"

SHORT_LIMIT_S = 0.2  # for the tests that run the limit out

AUDIO = np.array([-32768, -16384, 0, 8192, 32767], dtype=np.int16)
AUDIO_BYTES = b"\x00\x80\x00\xc0\x00\x00\x00\x20\xff\x7f"  # int16, little-endian
# 3 s of unsorted samples: many frames, and the bytes must stay in order.
LONG_AUDIO = ((np.arange(48_000, dtype=np.int64) * 7919) % 65_536 - 32_768).astype(
    np.int16
)
LONG_AUDIO_BYTES = b"".join(
    int(sample).to_bytes(2, "little", signed=True) for sample in LONG_AUDIO
)


async def final_text(
    ws: ServerConnection, text: str, completed: str = COMPLETED
) -> None:
    """What the server sends after a commit: partial results, then the final one."""
    for partial in ("octa", "octavia turn"):
        await ws.send(json.dumps({"type": DELTA, "delta": partial}))
    await ws.send(json.dumps({"type": completed, "transcript": text}))


@dataclass
class FakeServer:
    """Records what a client sends; `answer` is what it sends back after a commit."""

    url: str = ""
    frames: list[bytes] = field(default_factory=list)  # the binary messages
    events: list[object] = field(default_factory=list)  # the JSON messages
    order: list[str] = field(default_factory=list)  # "audio", or an event's type
    first_frame_at: float = 0.0
    commit_at: float = 0.0
    answer: Callable[[ServerConnection], Awaitable[None]] = field(init=False)

    def __post_init__(self) -> None:
        async def answer(ws: ServerConnection) -> None:
            await final_text(ws, "octavia turn on the living room")

        self.answer = answer

    async def handle(self, ws: ServerConnection) -> None:
        await ws.send(json.dumps({"type": "session.created"}))
        async for message in ws:
            if isinstance(message, bytes):
                self.first_frame_at = self.first_frame_at or time.monotonic()
                self.frames.append(message)
                self.order.append("audio")
                continue
            event = json.loads(message)
            self.events.append(event)
            kind = event["type"]
            self.order.append(kind)
            if kind == "session.update":
                await ws.send(json.dumps({"type": "session.updated"}))
            if kind == "input_audio_buffer.commit":
                self.commit_at = time.monotonic()
                await self.answer(ws)


@pytest.fixture
async def server() -> AsyncIterator[FakeServer]:
    fake = FakeServer()
    async with serve(fake.handle, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        fake.url = f"ws://127.0.0.1:{port}/v1/audio/transcriptions/realtime"
        yield fake


@pytest.mark.anyio
async def test_it_sends_the_session_then_the_samples_then_the_commit(
    server: FakeServer,
) -> None:
    await Transcriber(server.url).transcribe(AUDIO)

    assert server.events == [SESSION_UPDATE, COMMIT]
    assert server.order == [
        "session.update",
        *["audio"] * len(server.frames),
        "input_audio_buffer.commit",
    ]
    assert b"".join(server.frames) == AUDIO_BYTES


@pytest.mark.anyio
async def test_a_long_utterance_arrives_complete_and_in_order(
    server: FakeServer,
) -> None:
    await Transcriber(server.url).transcribe(LONG_AUDIO)

    assert len(server.frames) > 1
    assert b"".join(server.frames) == LONG_AUDIO_BYTES


@pytest.mark.anyio
async def test_the_samples_are_sent_at_once_not_at_the_speed_of_speech(
    server: FakeServer,
) -> None:
    await Transcriber(server.url).transcribe(LONG_AUDIO)  # 3 s of speech

    assert server.commit_at - server.first_frame_at < 0.5


@pytest.mark.anyio
@pytest.mark.parametrize(
    "text", ["octavia turn on the living room", "turn off the kitchen, octavia"]
)
async def test_it_returns_the_final_transcript_not_a_partial_one(
    server: FakeServer, text: str
) -> None:
    async def answer(ws: ServerConnection) -> None:
        await final_text(ws, text)

    server.answer = answer

    assert await Transcriber(server.url).transcribe(AUDIO) == text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "completed", [COMPLETED, "transcription.completed", "anything.else.completed"]
)
async def test_any_event_type_ending_in_completed_carries_the_final_text(
    server: FakeServer, completed: str
) -> None:
    async def answer(ws: ServerConnection) -> None:
        await final_text(ws, "octavia turn off the kitchen", completed)

    server.answer = answer

    assert await Transcriber(server.url).transcribe(AUDIO) == (
        "octavia turn off the kitchen"
    )


@pytest.mark.anyio
async def test_events_that_are_not_completed_are_ignored(server: FakeServer) -> None:
    async def answer(ws: ServerConnection) -> None:
        await ws.send(json.dumps({"type": "session.updated"}))
        await ws.send(json.dumps({"type": "something.new", "transcript": "wrong"}))
        await ws.send(json.dumps({"type": DELTA, "transcript": "wrong too"}))
        await ws.send(json.dumps({"type": COMPLETED, "transcript": "right"}))

    server.answer = answer

    assert await Transcriber(server.url).transcribe(AUDIO) == "right"


async def error_event(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": "error", "error": {"message": "no GPU"}}))


async def not_json(ws: ServerConnection) -> None:
    await ws.send("this is not json")


async def not_an_object(ws: ServerConnection) -> None:
    await ws.send(json.dumps(["completed"]))


async def type_is_a_number(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": 42}))


async def completed_without_text(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": COMPLETED}))


async def completed_with_null_text(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": COMPLETED, "transcript": None}))


async def completed_with_a_number(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": COMPLETED, "transcript": 42}))


async def closes_without_an_answer(ws: ServerConnection) -> None:
    await ws.close()


async def crashes(ws: ServerConnection) -> None:
    await ws.close(code=1011)


async def only_partial_results(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": DELTA, "delta": "octa"}))
    await ws.close()


FAILURES = [
    error_event,
    not_json,
    not_an_object,
    type_is_a_number,
    completed_without_text,
    completed_with_null_text,
    completed_with_a_number,
    closes_without_an_answer,
    crashes,
    only_partial_results,
]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", FAILURES, ids=lambda f: f.__name__)
async def test_a_bad_answer_raises_transcription_error_at_once(
    server: FakeServer, failure: Callable[[ServerConnection], Awaitable[None]]
) -> None:
    server.answer = failure

    with pytest.raises(TranscriptionError) as raised:
        await Transcriber(server.url).transcribe(AUDIO)

    assert isinstance(raised.value, OctaviaError)
    # Not by running out the 2 s: the answer itself was seen to be wrong.
    assert not isinstance(raised.value.__cause__, TimeoutError)


@pytest.mark.anyio
async def test_a_server_that_is_not_there_raises_transcription_error() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        port = taken.getsockname()[1]
    # The port is free again, so nothing is listening on it.

    with pytest.raises(TranscriptionError) as raised:
        await Transcriber(f"ws://127.0.0.1:{port}/x").transcribe(AUDIO)

    assert isinstance(raised.value.__cause__, OSError)


@pytest.mark.anyio
async def test_after_a_failure_the_next_call_is_transcribed(server: FakeServer) -> None:
    transcriber = Transcriber(server.url)
    good = server.answer
    server.answer = error_event
    with pytest.raises(TranscriptionError):
        await transcriber.transcribe(AUDIO)

    server.answer = good

    assert await transcriber.transcribe(AUDIO) == "octavia turn on the living room"


@pytest.mark.anyio
async def test_an_answer_later_than_the_limit_raises_transcription_error(
    server: FakeServer,
) -> None:
    async def slow(ws: ServerConnection) -> None:
        await asyncio.sleep(2 * SHORT_LIMIT_S)
        await final_text(ws, "too late")

    server.answer = slow
    started = time.monotonic()

    with pytest.raises(TranscriptionError) as raised:
        await Transcriber(server.url, timeout_s=SHORT_LIMIT_S).transcribe(AUDIO)

    assert time.monotonic() - started >= SHORT_LIMIT_S
    assert isinstance(raised.value.__cause__, TimeoutError)


def test_the_default_limit_is_2_seconds() -> None:
    assert inspect.signature(Transcriber).parameters["timeout_s"].default == 2.0


@pytest.mark.anyio
async def test_an_answer_after_0_6_seconds_is_within_the_default_limit(
    server: FakeServer,
) -> None:
    async def slowish(ws: ServerConnection) -> None:
        await asyncio.sleep(0.6)
        await final_text(ws, "in time")

    server.answer = slowish

    assert await Transcriber(server.url).transcribe(AUDIO) == "in time"


# already passing: guards that the limit is for the whole call, not for each message
@pytest.mark.anyio
async def test_partial_results_arriving_all_the_time_do_not_extend_the_limit(
    server: FakeServer,
) -> None:
    async def keeps_talking(ws: ServerConnection) -> None:
        for _ in range(8):  # one every quarter of the limit, for twice the limit
            await ws.send(json.dumps({"type": DELTA, "delta": "octa"}))
            await asyncio.sleep(SHORT_LIMIT_S / 4)
        await final_text(ws, "after twice the limit")

    server.answer = keeps_talking
    started = time.monotonic()

    # Had the partial results extended the limit, the final text would be returned.
    with pytest.raises(TranscriptionError):
        await Transcriber(server.url, timeout_s=SHORT_LIMIT_S).transcribe(AUDIO)

    assert time.monotonic() - started >= SHORT_LIMIT_S


@pytest.mark.anyio
async def test_the_text_is_returned_even_if_the_server_never_finishes_closing(
    server: FakeServer,
) -> None:
    has_the_text = asyncio.Event()

    async def goes_deaf_after_the_answer(ws: ServerConnection) -> None:
        await final_text(ws, "octavia turn on the living room")
        ws.transport.pause_reading()  # the client's close frame is not read...
        await has_the_text.wait()  # ...for as long as transcribe is running
        ws.transport.resume_reading()  # so the server can shut down

    server.answer = goes_deaf_after_the_answer

    # A client that waited for the close to finish would run out the limit and raise.
    try:
        text = await Transcriber(server.url).transcribe(AUDIO)
    finally:
        has_the_text.set()

    assert text == "octavia turn on the living room"


@pytest.mark.anyio
async def test_the_server_is_reached_directly_even_when_a_proxy_is_configured(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("http_proxy", "https_proxy", "ws_proxy", "wss_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    assert await Transcriber(server.url).transcribe(AUDIO) == (
        "octavia turn on the living room"
    )


@pytest.mark.anyio
async def test_connecting_counts_towards_the_limit() -> None:
    async def never_answers(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await (
            reader.read()
        )  # takes the opening request, then waits for the client to give up
        writer.close()

    async with await asyncio.start_server(never_answers, "127.0.0.1", 0) as stuck:
        port = stuck.sockets[0].getsockname()[1]
        started = time.monotonic()

        with pytest.raises(TranscriptionError):
            await Transcriber(
                f"ws://127.0.0.1:{port}/x", timeout_s=SHORT_LIMIT_S
            ).transcribe(AUDIO)

    assert time.monotonic() - started >= SHORT_LIMIT_S
