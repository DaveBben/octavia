"""Cuts one utterance out of the mic stream each time the wake word is heard."""

import asyncio
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Self

import numpy as np
import torch
from silero_vad import load_silero_vad

from octavia.audio import FRAME_MS, RATE, AudioIn, Frame, Player
from octavia.wake import WakeDetector

Vad = Callable[[Frame], bool]

_RING_FRAMES = 8_000 // FRAME_MS
_SILENCE_FRAMES = math.ceil(500 / FRAME_MS)
_FOLLOW_UP_FRAMES = math.ceil(5_000 / FRAME_MS)
# Utterances whose following frames are kept for a follow-up: the handler asks
# about one it has just transcribed, while the loop may have found more since.
_TAILS = 4
# An utterance is cut this long after the wake hit, so talk that never stops
# (a TV after a false wake) cannot grow it without bound.
MAX_UTTERANCE_S = 15
_MAX_FRAMES = MAX_UTTERANCE_S * 1_000 // FRAME_MS
_SILERO_CHUNK = 512
_SPEECH_SCORE = 0.5


@dataclass(frozen=True)
class Utterance:
    audio: Frame
    detected_at: float  # when the wake word was heard (monotonic)
    ended_at: float  # when the last speech frame arrived (monotonic)


@dataclass(frozen=True)
class _Slot:
    frame: Frame
    speech: bool  # never while a reply plays or within echo_tail_ms after it
    at: float
    echo: bool = False  # read while a reply played or within echo_tail_ms after: never kept (AC-20)


def default_vad() -> Vad:
    """Silero VAD, which scores exactly 512 samples at a time, on 80 ms frames."""
    model = load_silero_vad(onnx=True)
    pending = np.empty(0, dtype=np.int16)

    def is_speech(frame: Frame) -> bool:
        nonlocal pending
        pending = np.concatenate([pending, frame])
        scores = []
        while len(pending) >= _SILERO_CHUNK:
            chunk, pending = pending[:_SILERO_CHUNK], pending[_SILERO_CHUNK:]
            scores.append(
                model(torch.from_numpy(chunk.astype(np.float32) / 32768), RATE).item()
            )
        return bool(max(scores) >= _SPEECH_SCORE)

    return is_speech


class Utterances:
    def __init__(
        self,
        audio: AudioIn,
        wake: WakeDetector,
        vad: Vad,
        player: Player | None = None,
        echo_tail_ms: int = 0,
    ) -> None:
        self._player = player
        self._echo_tail_s = echo_tail_ms / 1000
        self._frames = audio.frames()
        self._wake = wake
        self._vad = vad
        self._ring: deque[_Slot] = deque(maxlen=_RING_FRAMES)
        self._quiet = _SILENCE_FRAMES  # frames since the detector last fired
        self._count = 0  # frames read so far
        self._cut_at = 0  # the frame count at which the current utterance is cut
        self._tails: deque[_Tail] = deque(maxlen=_TAILS)
        self._read_more = asyncio.Condition()
        self._ended = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Utterance:
        """The next utterance. Iterating is the one loop that reads the audio."""
        while (read := await self._read()) is not None:
            slot, woke = read
            self._ring.append(slot)
            if woke:
                heard = _from_speech_start(list(self._ring))
                self._ring.clear()
                self._cut_at = self._count + _MAX_FRAMES
                utterance = await self._until_silence(heard, detected_at=slot.at)
                self._keep_tail(utterance)
                return utterance
        raise StopAsyncIteration

    async def follow_up(self, utterance: Utterance) -> Utterance | None:
        """The request after a bare name: waits up to 5 s for speech to begin.

        Returns the name and the request as one utterance, or None if no one spoke or
        the 15 s cap is already used up. It never reads the audio: it takes the
        frames the iterating loop reads after `utterance`, which must be one of the
        last few it returned; the cap counts from its wake hit.
        """
        tail = next((t for t in self._tails if t.utterance is utterance), None)
        if tail is None:
            return None
        start = 0
        while (slot := await self._after(tail, start)) is not None and not slot.speech:
            start += 1
            if start == _FOLLOW_UP_FRAMES:
                return None
        if slot is None:
            return None
        heard = [slot]
        quiet = 0
        while quiet < _SILENCE_FRAMES and (
            slot := await self._after(tail, start + len(heard))
        ):
            heard.append(slot)
            quiet = 0 if slot.speech else quiet + 1
        more = _cut(heard, utterance.detected_at)
        # A reply between the name and the request: the name is lost with it.
        replied = any(s.echo for s in tail.slots[:start])
        audio = more.audio if replied else np.concatenate([utterance.audio, more.audio])
        return Utterance(audio, utterance.detected_at, more.ended_at)

    def _keep_tail(self, utterance: Utterance) -> None:
        if len(self._tails) == _TAILS:
            self._tails[0].left = 0  # let go: a follow-up waiting on it gets None
        self._tails.append(_Tail(utterance, left=self._cut_at - self._count))

    async def _after(self, tail: "_Tail", index: int) -> _Slot | None:
        """The frame at `index` after the tail's utterance, once read; None past its cap."""
        async with self._read_more:
            await self._read_more.wait_for(
                lambda: len(tail.slots) > index or tail.left == 0 or self._ended
            )
        return tail.slots[index] if len(tail.slots) > index else None

    async def _read(self) -> tuple[_Slot, bool] | None:
        frame = await anext(self._frames, None)
        async with self._read_more:
            self._read_more.notify_all()
            if frame is None:
                self._ended = True
                return None
            self._count += 1
            # The score stays high, or dips and rises, for frames after a name: one name.
            hot = self._wake.feed(frame)
            woke = hot and self._quiet >= _SILENCE_FRAMES
            self._quiet = 0 if hot else self._quiet + 1
            # The mic has no echo cancellation: what it hears over a reply, and its late tail, is dropped.
            now = monotonic()
            player = self._player
            echo = player is not None and (
                player.playing or now - player.ended_at <= self._echo_tail_s
            )
            slot = _Slot(frame, self._vad(frame) and not echo, now, echo)
            for tail in self._tails:
                if tail.left > 0:
                    tail.slots.append(slot)
                    tail.left -= 1
        return slot, woke

    async def _until_silence(self, heard: list[_Slot], detected_at: float) -> Utterance:
        woke = len(heard) - 1
        quiet = _trailing_quiet(heard)
        while (
            quiet < _SILENCE_FRAMES
            and self._count < self._cut_at
            and (read := await self._read()) is not None
        ):
            heard.append(read[0])
            quiet = 0 if read[0].speech else quiet + 1
        return _cut(heard, detected_at, woke)


@dataclass(eq=False)
class _Tail:
    """The frames read after an utterance, up to its cap, for its follow-up."""

    utterance: Utterance
    left: int  # frames still to keep before the cap
    slots: list[_Slot] = field(default_factory=list)


def _cut(heard: list[_Slot], detected_at: float, woke: int = -1) -> Utterance:
    """The audio runs to the end of the quiet waited through; ended_at is the last
    speech frame. With no speech: the first frame, or no audio when a reply came
    before it.

    It starts after the last reply heard up to the wake hit at `woke`, and any reply
    heard after the hit is left out; with nothing left, its audio is empty.
    """
    replied = max((i for i, s in enumerate(heard[: woke + 1]) if s.echo), default=-1)
    kept = [s for s in heard[replied + 1 :] if not s.echo]
    # After a reply, quiet alone is nothing said: the hit was on the reply.
    if not kept or (replied >= 0 and not any(s.speech for s in kept)):
        return Utterance(np.empty(0, dtype=np.int16), detected_at, detected_at)
    speech = [i for i, s in enumerate(kept) if s.speech]
    last = max(speech, default=0)
    # The quiet waited through after the last word stays in: streaming speech to
    # text needs audio after a word to finish it (cut at the word, "Octavia." came
    # back "Octav" in the room; owner, 2026-12-17). It still ends at that word.
    audio = np.concatenate([s.frame for s in (kept if speech else kept[:1])])
    return Utterance(audio, detected_at, kept[last].at)


def _trailing_quiet(slots: list[_Slot]) -> int:
    return next((i for i, s in enumerate(reversed(slots)) if s.speech), len(slots))


def _from_speech_start(ring: list[_Slot]) -> list[_Slot]:
    """The slots from where speech began before the wake word, to the wake word.

    Speech counts as one run until it stops for 500 ms.
    """
    start = len(ring) - 1
    quiet = 0
    for i in reversed(range(len(ring))):
        if ring[i].speech:
            start, quiet = i, 0
        else:
            quiet += 1
            if quiet >= _SILENCE_FRAMES:
                break
    return ring[start:]


def utterances(
    audio: AudioIn,
    wake: WakeDetector,
    vad: Vad | None = None,
    player: Player | None = None,
    echo_tail_ms: int = 0,
) -> Utterances:
    return Utterances(audio, wake, vad or default_vad(), player, echo_tail_ms)
