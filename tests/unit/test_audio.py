import asyncio
import wave
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

import anyio
import anyio.lowlevel
import numpy as np
import pytest

from octavia.audio import FRAME_SAMPLES, AudioIn, Frame, Player


class FakeInputStream:
    """Stands in for sounddevice.InputStream: no device is opened."""

    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.closed = False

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
