"""One request at a time: transcript, intents, lights, one reply, one log line."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from octavia import phrases
from octavia.ha import SwitchResult
from octavia.intent import Intent
from octavia.listener import Utterance
from octavia.log import RequestLog
from octavia.phrases import Phrase
from octavia.registry import Registry

# The phrase played, or None when Octavia stays silent.
Outcome = Phrase | None


class Transcriber(Protocol):
    async def transcribe(self, audio: npt.NDArray[np.int16]) -> str: ...


class Interpreter(Protocol):
    async def interpret(self, transcript: str, areas: list[str]) -> list[Intent]: ...


class Lights(Protocol):
    @property
    def registry(self) -> Registry: ...

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult: ...


class Player(Protocol):
    async def play(self, wav: Path) -> None: ...


class Log(Protocol):
    def record(self, entry: RequestLog) -> None: ...


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Handler:
    transcriber: Transcriber
    interpreter: Interpreter
    lights: Lights
    player: Player
    log: Log
    # The request after a bare "Octavia": Utterances.follow_up.
    follow_up: Callable[[Utterance], Awaitable[Utterance | None]]
    speaker_area_id: str
    phrases_dir: Path = phrases.DIR
    clock: Callable[[], float] = field(default=time.monotonic)  # the listener's clock
    wall: Callable[[], datetime] = field(default=_now)

    async def run(self, queue: asyncio.Queue[Utterance]) -> None:
        """Handle the utterances in the queue, one at a time, for ever (AC-20)."""
        del queue
        await asyncio.sleep(0)

    async def handle(self, utt: Utterance) -> Outcome:
        """Act on one utterance, play its one reply, and log it."""
        del utt
        await asyncio.sleep(0)
        return None
