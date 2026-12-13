"""Mic in and sound out, over PipeWire's PulseAudio socket."""

from collections.abc import AsyncIterator
from pathlib import Path
from time import monotonic  # noqa: F401

import numpy as np
import numpy.typing as npt
import sounddevice as sd  # type: ignore[import-untyped]  # noqa: F401

RATE = 16_000
FRAME_MS = 80
FRAME_SAMPLES = RATE * FRAME_MS // 1000

Frame = npt.NDArray[np.int16]


class AudioIn:
    def __init__(self, source: str) -> None:
        self._source = source

    async def frames(self) -> AsyncIterator[Frame]:
        return
        yield


class Player:
    def __init__(self, sink: str) -> None:
        self._sink = sink
        self.playing = False
        self.ended_at = float("-inf")

    async def play(self, wav: Path) -> None:
        return
