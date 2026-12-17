"""One request at a time: transcript, intents, lights, one reply, one log line."""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from octavia import areas, phrases, rules
from octavia.exceptions import (
    HAUnreachableError,
    ModelUnavailableError,
    TranscriptionError,
)
from octavia.gate import addressed
from octavia.ha import SwitchResult
from octavia.intent import (
    Intent,
    NoRequest,
    NotAddressed,
    SwitchAreas,
    Unsupported,
)
from octavia.listener import Utterance
from octavia.log import RequestLog
from octavia.phrases import Phrase
from octavia.registry import Registry

logger = logging.getLogger(__name__)

# The phrase played, or None when Octavia stays silent.
Outcome = Phrase | None

# Only the name was heard: wait for the request (AC-6).
_BARE_NAME = re.compile(r"(?:\W*octavia)+\W*", re.IGNORECASE)
_STEPS = ("endpoint", "stt", "model", "ha", "total")


class Transcriber(Protocol):
    async def transcribe(self, audio: npt.NDArray[np.int16]) -> str: ...


class Interpreter(Protocol):
    async def interpret(self, transcript: str, areas: list[str]) -> list[Intent]: ...


class Lights(Protocol):
    @property
    def registry(self) -> Registry: ...

    @property
    def registry_read(self) -> bool: ...

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult: ...


class Player(Protocol):
    async def play(self, wav: Path) -> None: ...


class Log(Protocol):
    def record(self, entry: RequestLog) -> None: ...


def _now() -> datetime:
    return datetime.now(UTC)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


# The model answers one of these, or switches: never both.
_NOT_A_SWITCH: dict[type[Intent], Outcome] = {
    NotAddressed: None,  # talk about Octavia (AC-7)
    NoRequest: Phrase.DIDNT_CATCH,  # garbled (AC-6)
    Unsupported: Phrase.COULDNT,  # dim, toggle, no state (AC-8)
}


def _worst(
    switches: list[SwitchAreas],
    results: list[SwitchResult],
    *,
    unknown: bool,
    unreachable: bool,
) -> Phrase:
    """The one reply for all the areas: the worst outcome among them (AC-18)."""
    if unknown:
        return Phrase.COULDNT
    if unreachable:
        return Phrase.CANT_REACH_HA
    if any(result.unresponsive for result in results):
        return Phrase.SOME_LIGHTS
    one_target = sum(len(switch.areas) for switch in switches) == 1
    if one_target and not any(result.changed for result in results):
        # Already in the asked state (AC-12); several areas count as success (AC-18).
        return Phrase.ALREADY_ON if switches[0].state == "on" else Phrase.ALREADY_OFF
    return Phrase.SUCCESS


class Alerts:
    """Sends each alert in the background: no reply waits on Home Assistant."""

    def __init__(self, send: Callable[[str], Awaitable[None]]) -> None:
        self._send = send
        self._sending: set[asyncio.Task[None]] = set()  # held, or the loop may drop one

    def __call__(self, message: str) -> None:
        task = asyncio.get_running_loop().create_task(self._deliver(message))
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _deliver(self, message: str) -> None:
        try:
            await self._send(message)
        except HAUnreachableError:
            logger.warning("could not send the alert %r", message, exc_info=True)


def _no_alert(_message: str) -> None:
    """Sends nothing."""


# An alert when Home Assistant, the model or speech-to-text fails this many requests in a row.
_IN_A_ROW = 3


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
    alert: Callable[[str], None] = field(default=_no_alert)
    _ended_at: float = field(init=False, default=0.0)  # the last word of this request
    # The last word a follow-up took: an utterance woken or ended by then is in it.
    _taken_until: float = field(init=False, default=float("-inf"))
    # Requests failed in a row, by "Home Assistant", "the model" and "speech-to-text".
    _failed: dict[str, int] = field(init=False, default_factory=dict)

    def _count(self, step: str, *, failed: bool) -> None:
        """One alert when `step` fails _IN_A_ROW requests; one it does ends the incident."""
        self._failed[step] = self._failed.get(step, 0) + 1 if failed else 0
        if self._failed[step] == _IN_A_ROW:
            self.alert(f"Octavia: {step} failed {_IN_A_ROW} requests in a row.")

    async def run(self, queue: asyncio.Queue[Utterance]) -> None:
        """Handle the utterances in the queue, one at a time, for ever (AC-20)."""
        while True:
            utt = await queue.get()
            try:
                if min(utt.detected_at, utt.ended_at) > self._taken_until:
                    await self.handle(utt)
            except Exception:
                # Only the request in flight is lost, never the ones after it.
                logger.exception("the request failed")
            finally:
                queue.task_done()

    async def handle(self, utt: Utterance) -> Outcome:
        """Act on one utterance, play its one reply, and log it."""
        entry = RequestLog(ts=self.wall(), addressed=None, ms=dict.fromkeys(_STEPS))
        try:
            self._heard(utt, entry)
            phrase = await self._decide(utt, entry)
            entry.outcome = phrase.name if phrase else None
            if phrase is not None:
                await self.player.play(phrases.wav(phrase, self.phrases_dir))
        finally:
            self.log.record(entry)
        return phrase

    def _heard(self, utt: Utterance, entry: RequestLog) -> None:
        """Times the request from the last word of `utt`."""
        since = self.clock() - utt.ended_at
        entry.ts = self.wall() - timedelta(seconds=since)
        entry.ms["endpoint"] = _ms(since)
        entry.ms["stt"] = None  # after a bare name, only the request's own counts
        self._ended_at = utt.ended_at

    async def _timed[T](self, entry: RequestLog, step: str, call: Awaitable[T]) -> T:
        start = self.clock()
        try:
            return await call
        finally:
            entry.ms[step] = (entry.ms[step] or 0) + _ms(self.clock() - start)
            entry.ms["total"] = _ms(self.clock() - self._ended_at)

    async def _decide(self, utt: Utterance, entry: RequestLog) -> Outcome:
        if not len(utt.audio):
            entry.addressed = False  # all of it was Octavia's own reply (AC-20)
            return None
        try:
            transcript = await self._timed(
                entry, "stt", self.transcriber.transcribe(utt.audio)
            )
            entry.addressed = addressed(transcript)
            # A bare name's request is still to come: counted once it is transcribed,
            # or once none comes.
            if not (entry.addressed and _BARE_NAME.fullmatch(transcript)):
                self._count("speech-to-text", failed=False)
            if not entry.addressed:
                return None  # a sound like the name, not the name (AC-5, AC-6)
            entry.transcript = transcript
            if _BARE_NAME.fullmatch(transcript):
                more = await self.follow_up(utt)
                if more is None:
                    self._count("speech-to-text", failed=False)
                    return Phrase.DIDNT_CATCH
                self._heard(more, entry)
                transcript = await self._timed(
                    entry, "stt", self.transcriber.transcribe(more.audio)
                )
                self._count("speech-to-text", failed=False)
                entry.transcript = transcript
                if _BARE_NAME.fullmatch(transcript):
                    return Phrase.DIDNT_CATCH
                # Taken only once it holds a request: else its copy is still done.
                self._taken_until = more.ended_at
            # Taken together: the registry may be read while the model thinks.
            registry, read = self.lights.registry, self.lights.registry_read
            intents = rules.parse(transcript, registry)
            if intents is None:
                names = [area.name for area in registry.areas]
                intents = await self._timed(
                    entry, "model", self.interpreter.interpret(transcript, names)
                )
                self._count("the model", failed=False)
        except (TranscriptionError, ModelUnavailableError) as error:
            logger.warning("could not understand the request", exc_info=True)
            model = isinstance(error, ModelUnavailableError)
            self._count("the model" if model else "speech-to-text", failed=True)
            return Phrase.COULDNT
        return await self._act(intents, registry, entry, registry_read=read)

    async def _act(
        self,
        intents: list[Intent],
        registry: Registry,
        entry: RequestLog,
        *,
        registry_read: bool,
    ) -> Outcome:
        switches = [intent for intent in intents if isinstance(intent, SwitchAreas)]
        other = next((i for i in intents if not isinstance(i, SwitchAreas)), None)
        # Down since start: no area is known yet, so a request the model couldn't
        # place may only lack the area names (AC-11). Talk and garble keep theirs.
        if not registry_read and not isinstance(other, NotAddressed | NoRequest):
            self._count("Home Assistant", failed=True)
            return Phrase.CANT_REACH_HA
        if other is not None:
            return _NOT_A_SWITCH[type(other)]
        unknown = unreachable = False
        results: list[SwitchResult] = []
        for switch in switches:
            entity_ids, all_known = self._lights_of(switch, registry, entry)
            unknown = unknown or not all_known
            if not entity_ids:
                continue
            try:
                results.append(
                    await self._timed(
                        entry, "ha", self.lights.switch(entity_ids, switch.state)
                    )
                )
            except HAUnreachableError:
                logger.warning("could not reach Home Assistant", exc_info=True)
                unreachable = True
        if unreachable or results:  # a request that never reached it counts neither way
            self._count("Home Assistant", failed=unreachable)
        entry.unresponsive = [e for result in results for e in result.unresponsive]
        return _worst(switches, results, unknown=unknown, unreachable=unreachable)

    def _lights_of(
        self, switch: SwitchAreas, registry: Registry, entry: RequestLog
    ) -> tuple[list[str], bool]:
        """The lights of the areas in `switch`, and whether every area was found."""
        names, entity_ids, all_known = [], [], True
        for spoken in switch.areas:
            target = self._target(spoken, registry)
            all_known = all_known and target is not None
            names.append(target[0] if target else spoken)
            entity_ids += target[1] if target else []
        entry.intents.append({"areas": names, "state": switch.state})
        return entity_ids, all_known

    def _target(self, spoken: str, registry: Registry) -> tuple[str, list[str]] | None:
        """(the name to log, its lights) for an area as spoken; None if it has no lights."""
        if spoken == "ALL":
            name, entity_ids = "ALL", [light.entity_id for light in registry.lights]
        else:
            area = (
                next(
                    (a for a in registry.areas if a.area_id == self.speaker_area_id),
                    None,
                )
                if spoken == "HERE"
                else areas.resolve(spoken, registry)
            )
            if area is None:
                return None
            name = area.area_id
            entity_ids = [
                light.entity_id
                for light in registry.lights
                if light.area_id == area.area_id
            ]
        return (name, entity_ids) if entity_ids else None
