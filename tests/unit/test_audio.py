import asyncio
import logging
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import anyio.lowlevel
import numpy as np
import pytest
import sounddevice as sd

from octavia.audio import FRAME_SAMPLES, AudioIn, Frame, Player


class FakeInputStream:
    """Stands in for sounddevice.InputStream: no device is opened."""

    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.active = True  # False once PortAudio has stopped the stream

    def __enter__(self) -> "FakeInputStream":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.closed = True

    def deliver(self, block: Frame) -> None:
        """What PortAudio does: call back with a (samples, channels) block."""
        self.kwargs["callback"](block, len(block), None, None)
        block[:] = 0  # PortAudio reuses its buffer as soon as the callback returns


@pytest.fixture
def input_streams(monkeypatch: pytest.MonkeyPatch) -> list[FakeInputStream]:
    made: list[FakeInputStream] = []

    def open_stream(**kwargs: Any) -> FakeInputStream:
        made.append(FakeInputStream(kwargs))
        return made[-1]

    monkeypatch.setattr("octavia.audio.sd.InputStream", open_stream)
    return made


def block_of(first: int) -> Frame:
    """One 80 ms mono block as PortAudio hands it over: shape (1280, 1)."""
    return (np.arange(FRAME_SAMPLES, dtype=np.int16) + first).reshape(-1, 1)


async def pull(
    frames: AsyncIterator[Frame], streams: list[FakeInputStream], block: Frame
) -> Frame:
    """Ask for the next frame, then deliver `block` from another thread."""
    pending = asyncio.ensure_future(anext(frames))
    await anyio.lowlevel.checkpoint()
    assert streams, "the source was never opened"
    await anyio.to_thread.run_sync(streams[0].deliver, block)
    return await pending


@pytest.mark.anyio
async def test_frames_open_the_source_as_16khz_mono_int16_in_80ms_blocks(
    input_streams: list[FakeInputStream],
) -> None:
    frames = AudioIn("octavia-mic").frames()
    await pull(frames, input_streams, block_of(0))

    assert len(input_streams) == 1
    kwargs = input_streams[0].kwargs
    assert kwargs["device"] == "octavia-mic"
    assert kwargs["samplerate"] == 16000
    assert kwargs["channels"] == 1
    assert kwargs["dtype"] == "int16"
    assert kwargs["blocksize"] == 1280


@pytest.mark.anyio
async def test_each_block_comes_out_as_one_flat_int16_frame_in_order(
    input_streams: list[FakeInputStream],
) -> None:
    frames = AudioIn("octavia-mic").frames()

    first = await pull(frames, input_streams, block_of(100))
    second = await pull(frames, input_streams, block_of(7000))

    assert first.shape == (1280,)
    assert first.dtype == np.int16
    assert first.tolist() == list(range(100, 1380))
    assert second.tolist() == list(range(7000, 8280))


@pytest.mark.anyio
async def test_a_frame_is_not_changed_when_portaudio_reuses_its_buffer(
    input_streams: list[FakeInputStream],
) -> None:
    frames = AudioIn("octavia-mic").frames()
    block = block_of(100)

    frame = await pull(frames, input_streams, block)

    assert frame.tolist() == list(range(100, 1380))


@pytest.mark.anyio
async def test_closing_the_frames_closes_the_stream(
    input_streams: list[FakeInputStream],
) -> None:
    frames = AudioIn("octavia-mic").frames()
    await pull(frames, input_streams, block_of(0))
    assert not input_streams[0].closed

    assert isinstance(frames, AsyncGenerator)
    await frames.aclose()

    assert input_streams[0].closed


class FakeSoundDevice:
    """Stands in for sounddevice's play and wait; remembers what it was given."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        self.finished = 0
        self.fail: Exception | None = None
        self.on_play: Any = None
        monkeypatch.setattr("octavia.audio.sd.play", self.play)
        monkeypatch.setattr("octavia.audio.sd.wait", self.wait)

    def play(
        self, data: Frame, samplerate: int, device: str, *, blocking: bool = False
    ) -> None:
        self.calls.append(
            {"data": np.array(data), "samplerate": samplerate, "device": device}
        )
        if self.on_play:
            self.on_play()
        if self.fail:
            raise self.fail
        if blocking:
            self.finished += 1

    def wait(self) -> None:
        self.finished += 1


@pytest.fixture
def sound(monkeypatch: pytest.MonkeyPatch) -> FakeSoundDevice:
    return FakeSoundDevice(monkeypatch)


def write_wav(path: Path, samples: list[int], rate: int) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.array(samples, dtype=np.int16).tobytes())
    return path


@pytest.mark.anyio
async def test_play_sends_the_wav_samples_to_the_sink_at_the_wavs_own_rate(
    sound: FakeSoundDevice, tmp_path: Path
) -> None:
    samples = [100, -200, 300, -400, 500, -32768, 32767]
    wav = write_wav(tmp_path / "phrase.wav", samples, 22050)

    await Player("octavia-speaker").play(wav)

    assert len(sound.calls) == 1
    assert sound.calls[0]["device"] == "octavia-speaker"
    assert sound.calls[0]["samplerate"] == 22050
    assert sound.calls[0]["data"].ravel().tolist() == samples


@pytest.mark.anyio
async def test_play_does_not_return_before_the_sound_has_finished(
    sound: FakeSoundDevice, tmp_path: Path
) -> None:
    wav = write_wav(tmp_path / "phrase.wav", [1, 2, 3], 16000)

    await Player("octavia-speaker").play(wav)

    assert sound.finished == 1


# The listener drops what the mic hears while this is set (AC-20).
@pytest.mark.anyio
async def test_the_player_says_it_is_playing_only_while_the_sound_plays(
    sound: FakeSoundDevice, tmp_path: Path
) -> None:
    wav = write_wav(tmp_path / "phrase.wav", [1, 2, 3], 16000)
    player = Player("octavia-speaker")
    seen: list[bool] = []
    sound.on_play = lambda: seen.append(player.playing)
    assert not player.playing

    await player.play(wav)

    assert seen == [True]
    assert not player.playing


@pytest.mark.anyio
async def test_the_player_stops_saying_it_is_playing_when_the_device_fails(
    sound: FakeSoundDevice, tmp_path: Path
) -> None:
    wav = write_wav(tmp_path / "phrase.wav", [1, 2, 3], 16000)
    player = Player("octavia-speaker")
    sound.fail = RuntimeError("sink gone")

    with pytest.raises(RuntimeError, match="sink gone"):
        await player.play(wav)

    assert not player.playing


# already passing: written after the code; fails if the player forgets when it ended.
@pytest.mark.anyio
@pytest.mark.parametrize("fails", [False, True], ids=["played", "device_failed"])
async def test_the_player_records_when_its_sound_ended(
    sound: FakeSoundDevice,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fails: bool,
) -> None:
    # The sound plays from 40.0 to 41.5 s on a clock the test controls.
    clock = [40.0]

    def play_for_1_5_s() -> None:
        clock[0] += 1.5

    monkeypatch.setattr("octavia.audio.monotonic", lambda: clock[0])
    sound.on_play = play_for_1_5_s
    sound.fail = RuntimeError("sink gone") if fails else None
    player = Player("octavia-speaker")
    assert player.ended_at == float("-inf")

    wav = write_wav(tmp_path / "phrase.wav", [1, 2, 3], 16000)
    if fails:
        with pytest.raises(RuntimeError, match="sink gone"):
            await player.play(wav)
    else:
        await player.play(wav)

    assert player.ended_at == 41.5


# --- The room's audio: watched for silence, or for no frames at all ------------
# The clock is the test's; the stream opens at 0 s. A stream giving no frames is
# looked at every POLL_S of real time, which only bounds how soon it is seen.

POLL_S = 0.01
ROOM_AUDIO_ALERT = "Octavia can't hear the room: no audio from it for 5 minutes."


@dataclass
class Room:
    """The mic as the room watch sees it: a test clock, the log, and the alerts sent."""

    frames: AsyncGenerator[Frame]
    streams: list[FakeInputStream]
    clock: list[float]
    caplog: pytest.LogCaptureFixture
    alerts: list[str]
    news: asyncio.Event  # set on each log line and alert
    waiting: "asyncio.Future[Frame] | None" = None

    def no_frames_until(self, t: float) -> "asyncio.Future[Frame]":
        """Ask for the next frame in `waiting`, none comes, and the clock reads `t`."""
        waiting = self.waiting = asyncio.ensure_future(anext(self.frames))
        self.clock[0] = t
        return waiting

    async def silence_at(self, t: float) -> Frame:
        self.clock[0] = t
        return await pull(self.frames, self.streams, silent_block())

    async def sound_at(self, t: float) -> Frame:
        self.clock[0] = t
        return await pull(self.frames, self.streams, quiet_block())

    def said(self, message: str) -> int:
        return [r.getMessage() for r in self.caplog.records].count(message)

    def warnings(self) -> list[str]:
        return [
            r.getMessage()
            for r in self.caplog.records
            if r.levelno >= logging.WARNING and r.name == "octavia.audio"
        ]


def silent_block() -> Frame:
    """What a ROC source with no sender gives: every sample zero."""
    return np.zeros((FRAME_SAMPLES, 1), dtype=np.int16)


def quiet_block() -> Frame:
    """A quiet room through a working mic: never all zero, but barely above it."""
    block = np.zeros((FRAME_SAMPLES, 1), dtype=np.int16)
    block[[3, 640, 1100], 0] = [1, -1, 2]
    return block


@pytest.fixture
async def room(
    input_streams: list[FakeInputStream],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> AsyncIterator[Room]:
    clock = [0.0]
    monkeypatch.setattr("octavia.audio.monotonic", lambda: clock[0])
    caplog.set_level(logging.INFO, logger="octavia.audio")
    news = asyncio.Event()
    alerts: list[str] = []

    def alert(message: str) -> None:
        alerts.append(message)
        news.set()

    class Tell(logging.Handler):
        def emit(self, _record: logging.LogRecord) -> None:
            news.set()

    tell = Tell()
    logging.getLogger("octavia.audio").addHandler(tell)
    audio = AudioIn("octavia-mic", alert=alert)
    audio.poll_s = POLL_S
    frames = audio.frames()
    assert isinstance(frames, AsyncGenerator)
    r = Room(frames, input_streams, clock, caplog, alerts, news)
    try:
        await r.sound_at(0.0)  # the stream is open, and the room was heard at 0 s
        yield r
    finally:
        if r.waiting is not None:
            r.waiting.cancel()
            await asyncio.gather(r.waiting, return_exceptions=True)
        await frames.aclose()
        logging.getLogger("octavia.audio").removeHandler(tell)


async def wait_for(room: Room, check: Callable[[], bool], within: float = 0.5) -> None:
    """Until `check` holds, looked at after each log line or alert; fails after `within` s."""
    async with asyncio.timeout(within):
        while True:
            room.news.clear()
            if check():
                return
            await room.news.wait()


@pytest.mark.anyio
async def test_silence_for_10_s_logs_a_warning_and_9_9_s_does_not(room: Room) -> None:
    await room.silence_at(9.9)
    assert room.warnings() == []

    await room.silence_at(10.0)

    assert len(room.warnings()) == 1
    assert room.said("room_audio_lost") == 0


@pytest.mark.anyio
async def test_silence_for_30_s_logs_room_audio_lost_once_and_29_9_s_does_not(
    room: Room,
) -> None:
    await room.silence_at(29.9)
    assert room.said("room_audio_lost") == 0

    await room.silence_at(30.0)
    await room.silence_at(31.5)
    await room.silence_at(250.0)

    assert room.said("room_audio_lost") == 1
    assert len(room.warnings()) == 2  # the 10 s warning, then room_audio_lost


@pytest.mark.anyio
async def test_silence_keeps_coming_through_as_frames(room: Room) -> None:
    # The listener reads the room live: a quiet room is still frames to it.
    frame = await room.silence_at(45.0)

    assert frame.tolist() == [0] * FRAME_SAMPLES


@pytest.mark.anyio
async def test_no_frames_at_all_for_10_s_logs_a_warning_but_not_room_audio_lost(
    room: Room,
) -> None:
    waiting = room.no_frames_until(10.0)

    await wait_for(room, lambda: len(room.warnings()) == 1)
    assert room.said("room_audio_lost") == 0
    assert not waiting.done()


@pytest.mark.anyio
async def test_no_frames_for_30_s_logs_room_audio_lost_and_keeps_waiting_for_the_room(
    room: Room,
) -> None:
    waiting = room.no_frames_until(30.0)

    await wait_for(room, lambda: room.said("room_audio_lost") == 1)
    # It does not end the stream, and so does not restart the server.
    assert not waiting.done()
    frame = await pull_pending(waiting, room.streams, quiet_block())
    assert frame.tolist() == quiet_block().ravel().tolist()


async def pull_pending(
    pending: "asyncio.Future[Frame]", streams: list[FakeInputStream], block: Frame
) -> Frame:
    await anyio.to_thread.run_sync(streams[0].deliver, block)
    return await pending


@pytest.mark.anyio
async def test_sound_after_room_audio_lost_logs_it_back_and_a_new_loss_is_logged_again(
    room: Room,
) -> None:
    await room.silence_at(30.0)
    assert room.said("room_audio_back") == 0

    await room.sound_at(31.0)

    assert room.said("room_audio_back") == 1
    # Counted again from 31 s: quiet until 40.9 s is not 10 s.
    await room.silence_at(40.9)
    assert room.said("room_audio_lost") == 1
    await room.silence_at(61.0)
    assert room.said("room_audio_lost") == 2


@pytest.mark.anyio
# Passes on the stub: fails a build that logs room_audio_back with no warning before it.
async def test_sound_before_any_warning_logs_nothing(room: Room) -> None:
    await room.silence_at(9.0)

    await room.sound_at(9.5)
    await room.silence_at(19.4)

    assert room.caplog.records == []


@pytest.mark.anyio
async def test_decided_myself_a_quiet_room_that_is_not_all_zero_is_room_audio(
    room: Room,
) -> None:
    # Passes on the stub: fails a build that calls a low level silence.
    # Silence means every sample zero, as a ROC source with no sender gives; a
    # working mic in a still room is never that.
    for t in (8.0, 16.0, 24.0, 32.0, 40.0):
        await room.sound_at(t)

    assert room.warnings() == []


@pytest.mark.anyio
async def test_room_audio_lost_for_5_minutes_sends_one_alert(room: Room) -> None:
    await room.silence_at(299.9)
    assert room.alerts == []

    await room.silence_at(300.0)
    await room.silence_at(301.0)
    await room.silence_at(1200.0)

    assert room.alerts == [ROOM_AUDIO_ALERT]


@pytest.mark.anyio
async def test_no_frames_for_5_minutes_sends_the_alert(room: Room) -> None:
    waiting = room.no_frames_until(300.0)

    await wait_for(room, lambda: room.alerts == [ROOM_AUDIO_ALERT])
    assert not waiting.done()


@pytest.mark.anyio
async def test_room_audio_back_then_lost_5_minutes_again_alerts_again(
    room: Room,
) -> None:
    await room.silence_at(300.0)
    await room.sound_at(310.0)
    await room.silence_at(609.9)
    assert room.alerts == [ROOM_AUDIO_ALERT]

    await room.silence_at(610.0)

    assert room.alerts == [ROOM_AUDIO_ALERT, ROOM_AUDIO_ALERT]


@pytest.mark.anyio
async def test_quiet_is_timed_from_when_the_stream_opens_not_from_the_clocks_zero(
    input_streams: list[FakeInputStream],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The host's clock reads 1000 s at start-up, and the room is silent from the first frame.
    clock = [1000.0]
    monkeypatch.setattr("octavia.audio.monotonic", lambda: clock[0])
    caplog.set_level(logging.INFO, logger="octavia.audio")
    frames = AudioIn("octavia-mic").frames()
    assert isinstance(frames, AsyncGenerator)
    try:
        await pull(frames, input_streams, silent_block())
        clock[0] = 1009.9
        await pull(frames, input_streams, silent_block())
        assert [r.getMessage() for r in caplog.records] == []

        clock[0] = 1010.0
        await pull(frames, input_streams, silent_block())

        assert [r.levelno for r in caplog.records] == [logging.WARNING]
    finally:
        await frames.aclose()


@pytest.mark.anyio
async def test_a_stream_that_opens_and_never_gives_a_frame_is_room_audio_lost(
    input_streams: list[FakeInputStream],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("octavia.audio.monotonic", lambda: clock[0])
    lines: list[str] = []
    logged = asyncio.Event()

    class Lines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())
            logged.set()

    handler = Lines()
    logging.getLogger("octavia.audio").addHandler(handler)
    audio = AudioIn("octavia-mic")
    audio.poll_s = POLL_S
    waiting = asyncio.ensure_future(anext(audio.frames()))
    try:
        await anyio.lowlevel.checkpoint()
        assert input_streams, "the source was never opened"
        clock[0] = 1030.0
        async with asyncio.timeout(0.5):
            while "room_audio_lost" not in lines:
                logged.clear()
                await logged.wait()
        assert lines.count("room_audio_lost") == 1
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        logging.getLogger("octavia.audio").removeHandler(handler)


# --- Octavia's own sound server failing: the process ends, Docker restarts it --


@pytest.mark.anyio
async def test_a_mic_stream_that_portaudio_stops_raises_rather_than_waiting(
    input_streams: list[FakeInputStream],
) -> None:
    audio = AudioIn("octavia-mic")
    audio.poll_s = POLL_S
    frames = audio.frames()
    await pull(frames, input_streams, block_of(0))

    input_streams[0].active = False  # PipeWire went away under the stream

    with pytest.raises(sd.PortAudioError):
        async with asyncio.timeout(0.5):
            await anext(frames)


# already passing: today's code lets the error out; catching it to retry fails this.
@pytest.mark.anyio
async def test_a_mic_that_cannot_be_opened_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_sound_server(**_kwargs: Any) -> FakeInputStream:
        raise sd.PortAudioError("Error querying device -1")

    monkeypatch.setattr("octavia.audio.sd.InputStream", no_sound_server)

    with pytest.raises(sd.PortAudioError):
        await anext(AudioIn("octavia-mic").frames())


def test_by_default_a_warning_at_10_s_room_audio_lost_at_30_s_and_the_alert_at_5_minutes() -> (
    None
):
    audio = AudioIn("octavia-mic")

    assert (audio.quiet_s, audio.lost_s, audio.alert_s) == (10.0, 30.0, 300.0)
