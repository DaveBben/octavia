"""Mic in and sound out, over PipeWire's PulseAudio socket."""

import asyncio
import logging
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from time import monotonic

import numpy as np
import numpy.typing as npt
import sounddevice as sd

RATE = 16_000
FRAME_MS = 80
FRAME_SAMPLES = RATE * FRAME_MS // 1000

Frame = npt.NDArray[np.int16]


logger = logging.getLogger(__name__)

ROOM_AUDIO_ALERT = "Octavia can't hear the room: no audio from it for 5 minutes."


def _no_alert(_message: str) -> None:
    """Sends nothing."""


class _RoomWatch:
    """Says when the room has been silent, or sent no frames, too long, once a step.

    Silence is every sample zero, as a ROC source with no sender gives: a working
    mic in a still room is never that.
    """

    def __init__(self, audio: "AudioIn") -> None:
        self._audio = audio
        self._heard_at = monotonic()
        self._steps = 0  # how many of the steps below this quiet spell has taken

    def saw(self, frame: Frame | None) -> None:
        """Called with each frame, and with None when none came in `poll_s`."""
        if frame is not None and frame.any():
            if self._steps:
                logger.info("room_audio_back")
            self._heard_at, self._steps = monotonic(), 0
            return
        quiet = monotonic() - self._heard_at
        audio = self._audio
        steps = (
            (audio.quiet_s, lambda: logger.warning("no room audio for %.0f s", quiet)),
            (audio.lost_s, lambda: logger.error("room_audio_lost")),
            (audio.alert_s, lambda: audio.alert(ROOM_AUDIO_ALERT)),
        )
        while self._steps < len(steps) and quiet >= steps[self._steps][0]:
            steps[self._steps][1]()
            self._steps += 1


class AudioIn:
    # Seconds of silence, or of no frames, before each step; set on an instance
    # before frames() to change them, as HomeAssistant's timeouts are.
    quiet_s = 10.0  # a warning
    lost_s = 30.0  # room_audio_lost; neither step restarts anything
    alert_s = 300.0  # one alert to the owner
    poll_s = 1.0  # how often a stream that gives no frames is looked at

    def __init__(
        self, source: str, *, alert: Callable[[str], None] = _no_alert
    ) -> None:
        self._source = source
        self.alert = alert

    async def frames(self) -> AsyncIterator[Frame]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Frame] = asyncio.Queue()

        def on_block(
            block: Frame, _frames: int, _time: object, _status: object
        ) -> None:
            # PortAudio calls this on its own thread and reuses `block` afterwards.
            loop.call_soon_threadsafe(queue.put_nowait, block[:, 0].copy())

        with sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=self._source,
            callback=on_block,
        ) as stream:
            watch = _RoomWatch(self)
            while True:
                try:
                    frame = await asyncio.wait_for(queue.get(), self.poll_s)
                except TimeoutError:
                    if not stream.active:
                        # Octavia's own sound server is gone: end, and Docker restarts it.
                        raise sd.PortAudioError("the mic stream stopped") from None
                    watch.saw(None)
                    continue
                watch.saw(frame)
                yield frame


class Player:
    def __init__(self, sink: str) -> None:
        self._sink = sink
        self.playing = False  # the listener drops what the mic hears meanwhile
        self.ended_at = float("-inf")  # the listener counts echo_tail_ms from it

    async def play(self, wav: Path) -> None:
        with wave.open(str(wav), "rb") as file:
            rate = file.getframerate()
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
            data = samples.reshape(-1, file.getnchannels())
        self.playing = True
        try:
            await asyncio.to_thread(
                sd.play, data, rate, device=self._sink, blocking=True
            )
        finally:
            self.playing = False
            self.ended_at = monotonic()
