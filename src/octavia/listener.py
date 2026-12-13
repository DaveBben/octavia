"""Cuts one utterance out of the mic stream each time the wake word is heard."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

from silero_vad import load_silero_vad  # type: ignore[import-untyped]  # noqa: F401
from time import monotonic  # noqa: F401

from octavia.audio import AudioIn, Frame
from octavia.wake import WakeDetector

Vad = Callable[[Frame], bool]


@dataclass(frozen=True)
class Utterance:
    audio: Frame
    detected_at: float
    ended_at: float


def default_vad() -> Vad:
    return lambda _frame: False


class Utterances:
    def __init__(self, audio: AudioIn, wake: WakeDetector, vad: Vad) -> None:
        self._audio = audio

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Utterance:
        raise StopAsyncIteration

    async def follow_up(self, utterance: Utterance) -> Utterance | None:
        return None


def utterances(
    audio: AudioIn, wake: WakeDetector, vad: Vad | None = None
) -> Utterances:
    return Utterances(audio, wake, vad or default_vad())
