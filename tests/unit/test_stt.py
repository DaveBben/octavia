"""Speech to text against a fake of the AI server's realtime endpoint, on localhost."""

import asyncio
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

AUDIO = np.array([-32768, -16384, 0, 8192, 32767], dtype=np.int16)
AUDIO_BYTES = b"\x00\x80\x00\xc0\x00\x00\x00\x20\xff\x7f"  # int16, little-endian
# 3 s of unsorted samples: many frames, and the bytes must stay in order.
LONG_AUDIO = ((np.arange(48_000, dtype=np.int64) * 7919) % 65_536 - 32_768).astype(
    np.int16
)
LONG_AUDIO_BYTES = b"".join(
    int(sample).to_bytes(2, "little", signed=True) for sample in LONG_AUDIO
)


async def final_text(ws: ServerConnection, text: str) -> None:
    """What the server sends after a commit: partial results, then the final one."""
    for partial in ("octa", "octavia turn"):
        await ws.send(json.dumps({"type": DELTA, "delta": partial}))
    await ws.send(json.dumps({"type": COMPLETED, "transcript": text}))


@dataclass
class FakeServer:
    """Records what a client sends; `answer` is what it sends back after a commit."""

    url: str = ""
    frames: list[bytes] = field(default_factory=list)  # the binary messages
    events: list[object] = field(default_factory=list)  # the JSON messages
    order: list[str] = field(default_factory=list)  # "audio", or an event's type
    answer: Callable[[ServerConnection], Awaitable[None]] = field(init=False)

    def __post_init__(self) -> None:
        async def answer(ws: ServerConnection) -> None:
            await final_text(ws, "octavia turn on the living room")

        self.answer = answer

    async def handle(self, ws: ServerConnection) -> None:
        await ws.send(json.dumps({"type": "session.created"}))
        async for message in ws:
            if isinstance(message, bytes):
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


async def completed_without_text(ws: ServerConnection) -> None:
    await ws.send(json.dumps({"type": COMPLETED}))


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
    completed_without_text,
    closes_without_an_answer,
    crashes,
    only_partial_results,
]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", FAILURES, ids=lambda f: f.__name__)
async def test_a_bad_answer_raises_transcription_error_with_the_cause(
    server: FakeServer, failure: Callable[[ServerConnection], Awaitable[None]]
) -> None:
    server.answer = failure

    with pytest.raises(TranscriptionError) as raised:
        await Transcriber(server.url).transcribe(AUDIO)

    assert isinstance(raised.value, OctaviaError)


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
async def test_an_answer_later_than_2_seconds_raises_transcription_error(
    server: FakeServer,
) -> None:
    async def slow(ws: ServerConnection) -> None:
        await asyncio.sleep(2.2)
        await final_text(ws, "too late")

    server.answer = slow
    started = time.monotonic()

    with pytest.raises(TranscriptionError) as raised:
        await Transcriber(server.url).transcribe(AUDIO)

    assert time.monotonic() - started >= 2.0
    assert isinstance(raised.value.__cause__, TimeoutError)


@pytest.mark.anyio
async def test_an_answer_after_1_2_seconds_is_within_the_limit(
    server: FakeServer,
) -> None:
    async def slowish(ws: ServerConnection) -> None:
        await asyncio.sleep(1.2)
        await final_text(ws, "in time")

    server.answer = slowish

    assert await Transcriber(server.url).transcribe(AUDIO) == "in time"


@pytest.mark.anyio
async def test_connecting_counts_towards_the_2_seconds() -> None:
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
            await Transcriber(f"ws://127.0.0.1:{port}/x").transcribe(AUDIO)

    assert 2.0 <= time.monotonic() - started < 3.5
