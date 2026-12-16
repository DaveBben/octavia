"""Mic in and sound out, over PipeWire's PulseAudio socket."""

import asyncio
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


def _no_alert(_message: str) -> None:
    """Sends nothing."""


class AudioIn:
    quiet_s = 0.0
    lost_s = 0.0
    alert_s = 0.0
    poll_s = 1.0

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
            _ = stream.active, self.poll_s  # stub
            while True:
                yield await queue.get()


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
