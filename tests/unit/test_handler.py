"""The handler: one request from utterance to one reply and one log line, with fakes."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from octavia.exceptions import HAUnreachableError, TranscriptionError
from octavia.ha import SwitchResult
from octavia.handler import Handler
from octavia.intent import (
    Intent,
    ModelUnavailableError,
    NoRequest,
    NotAddressed,
    SwitchAreas,
    Unsupported,
)
from octavia.listener import Utterance
from octavia.log import RequestLog
from octavia.registry import Area, Light, Registry

LIVING_ROOM = ("light.lr_shelf", "light.lr_ceiling", "light.lr_lamp", "light.lr_floor")
KITCHEN = ("light.k_pendant", "light.k_lamp")
BEDROOM = ("light.b_bedside", "light.b_ceiling", "light.b_wardrobe")
PORCH = "light.porch"  # an outdoor light in no area

# Unsorted, areas interleaved, and a room with no lights (AC-9).
REGISTRY = Registry(
    areas=(
        Area("kitchen", "Kitchen"),
        Area("living_room", "Living Room"),
        Area("bathroom", "Bathroom"),
        Area("bedroom", "Bedroom"),
    ),
    lights=(
        Light(LIVING_ROOM[0], "living_room"),
        Light(KITCHEN[0], "kitchen"),
        Light(PORCH, None),
        Light(LIVING_ROOM[1], "living_room"),
        Light(BEDROOM[0], "bedroom"),
        Light(LIVING_ROOM[2], "living_room"),
        Light(KITCHEN[1], "kitchen"),
        Light(BEDROOM[1], "bedroom"),
        Light(LIVING_ROOM[3], "living_room"),
        Light(BEDROOM[2], "bedroom"),
    ),
)
AREA_NAMES = ["Kitchen", "Living Room", "Bathroom", "Bedroom"]
EVERY_LIGHT = (*LIVING_ROOM, *KITCHEN, *BEDROOM, PORCH)
# The wall-clock time when the fake monotonic clock reads 0.
WALL_AT_ZERO = datetime(2026, 12, 20, 19, 0, 31, 981_000, tzinfo=UTC)


def utterance(n: int = 1) -> Utterance:
    """Audio that says which utterance it is, so the fakes can tell them apart."""
    return Utterance(np.full(1_600, n, dtype=np.int16), detected_at=10.0, ended_at=12.0)


@dataclass
class FakeClock:
    t: float = 0.0

    def __call__(self) -> float:
        return self.t


@dataclass
class FakeTranscriber:
    """Answers each call with the next item: text, or an error to raise."""

    answers: list[str | Exception]
    clock: FakeClock
    takes_s: float = 0.0
    heard: list[npt.NDArray[np.int16]] = field(default_factory=list)

    async def transcribe(self, audio: npt.NDArray[np.int16]) -> str:
        self.heard.append(audio)
        self.clock.t += self.takes_s
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@dataclass
class FakeInterpreter:
    """What the model makes of each transcript it is given; an error to raise."""

    answers: dict[str, list[Intent] | Exception]
    clock: FakeClock
    takes_s: float = 0.0
    asked: list[tuple[str, list[str]]] = field(default_factory=list)
    meanwhile: Callable[[], None] | None = None  # what happens while the model thinks

    async def interpret(self, transcript: str, areas: list[str]) -> list[Intent]:
        self.asked.append((transcript, areas))
        self.clock.t += self.takes_s
        if self.meanwhile is not None:
            self.meanwhile()
        answer = self.answers[transcript]
        if isinstance(answer, Exception):
            raise answer
        return answer


@dataclass
class FakeLights:
    """Home Assistant: the lights' states, which of them don't respond, and if it is up."""

    states: dict[str, str]
    clock: FakeClock
    unresponsive: set[str] = field(default_factory=set)
    reachable: bool = True
    down_from_call: int | None = None  # this call and the ones after it fail
    failing_calls: set[int] = field(default_factory=set)  # these calls fail, by number
    takes_s: float = 0.0
    registry: Registry = REGISTRY
    registry_read: bool = True  # False: down since Octavia started
    calls: list[tuple[list[str], str]] = field(default_factory=list)
    # When set, the first switch waits for it; `switching` is set when it starts.
    hold: asyncio.Event | None = None
    switching: asyncio.Event = field(default_factory=asyncio.Event)

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        self.calls.append((list(entity_ids), state))
        self.switching.set()
        if self.hold is not None:
            await self.hold.wait()
            self.hold = None
        self.clock.t += self.takes_s
        down = len(self.calls) >= (self.down_from_call or 1e9)
        if not self.reachable or down or len(self.calls) in self.failing_calls:
            raise HAUnreachableError("Home Assistant is down")
        already = [e for e in entity_ids if self.states[e] == state]
        dead = [e for e in entity_ids if e in self.unresponsive and e not in already]
        changed = [e for e in entity_ids if e not in already and e not in dead]
        for e in changed:
            self.states[e] = state
        return SwitchResult(tuple(changed), tuple(already), tuple(dead))


@dataclass
class FakePlayer:
    clock: FakeClock
    played: list[Path] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    expected: int = 1
    fails: int = 0  # this many plays, the first ones, raise as a lost sink would

    async def play(self, wav: Path) -> None:
        self.played.append(wav)
        self.clock.t += 0.4  # a reply takes time: it is not part of the timings
        if len(self.played) >= self.expected:
            self.done.set()
        if len(self.played) <= self.fails:
            raise OSError("the speaker sink is gone")


@dataclass
class FakeLog:
    entries: list[RequestLog] = field(default_factory=list)

    def record(self, entry: RequestLog) -> None:
        self.entries.append(entry)


@dataclass
class FakeFollowUp:
    """The listener's wait after a bare name: the next utterance, or None for silence."""

    then: Utterance | None
    asked: list[Utterance] = field(default_factory=list)
    clock: FakeClock | None = None  # when set, moved on to `returns_at`
    returns_at: float = 0.0

    async def __call__(self, utt: Utterance) -> Utterance | None:
        self.asked.append(utt)
        if self.clock is not None:
            self.clock.t = self.returns_at
        return self.then


@dataclass
class World:
    handler: Handler
    transcriber: FakeTranscriber
    interpreter: FakeInterpreter
    lights: FakeLights
    player: FakePlayer
    log: FakeLog
    follow_up: FakeFollowUp

    def said(self) -> list[str]:
        return [path.name for path in self.player.played]


def all_off() -> dict[str, str]:
    return dict.fromkeys(EVERY_LIGHT, "off")


def world(
    transcripts: list[str | Exception],
    *,
    model: dict[str, list[Intent] | Exception] | None = None,
    states: dict[str, str] | None = None,
    speaker_area_id: str = "living_room",
    follow_up: Utterance | None = None,
    **lights: Any,
) -> World:
    clock = FakeClock(100.0)
    transcriber = FakeTranscriber(transcripts, clock)
    interpreter = FakeInterpreter(model or {}, clock)
    fake_lights = FakeLights(states or all_off(), clock, **lights)
    player = FakePlayer(clock)
    log = FakeLog()
    wait = FakeFollowUp(follow_up)
    handler = Handler(
        transcriber=transcriber,
        interpreter=interpreter,
        lights=fake_lights,
        player=player,
        log=log,
        follow_up=wait,
        speaker_area_id=speaker_area_id,
        phrases_dir=Path("/phrases"),
        clock=clock,
        wall=lambda: WALL_AT_ZERO + timedelta(seconds=clock.t),
    )
    return World(handler, transcriber, interpreter, fake_lights, player, log, wait)


def states_of(w: World, entity_ids: tuple[str, ...] | list[str]) -> list[str]:
    return [w.lights.states[e] for e in entity_ids]


def with_on(*entity_ids: str) -> dict[str, str]:
    return all_off() | dict.fromkeys(entity_ids, "on")


def on(*areas: str) -> SwitchAreas:
    return SwitchAreas(tuple(areas), "on")


def off(*areas: str) -> SwitchAreas:
    return SwitchAreas(tuple(areas), "off")


# --- AC-1 and the plain path: rules first, the model only when they can't ---


@pytest.mark.anyio
async def test_a_plain_request_switches_its_area_and_plays_the_success_sound() -> None:
    w = world(["Octavia, turn on the living room"])

    await w.handler.handle(utterance())

    assert w.lights.calls == [(list(LIVING_ROOM), "on")]
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert states_of(w, KITCHEN) == ["off"] * 2
    assert w.said() == ["success.wav"]
    assert w.player.played[0].parent == Path("/phrases")
    # A plain request never waits on the model.
    assert w.interpreter.asked == []


@pytest.mark.anyio
async def test_a_request_the_rules_cant_read_goes_to_the_model_with_the_area_names() -> (
    None
):
    said = "Octavia, could you get the bedroom going, lights off"
    w = world([said], model={said: [off("bedroom")]}, states=with_on(*BEDROOM))

    await w.handler.handle(utterance())

    assert w.interpreter.asked == [(said, AREA_NAMES)]
    assert states_of(w, BEDROOM) == ["off"] * 3
    assert w.said() == ["success.wav"]


@pytest.mark.anyio
async def test_the_utterances_own_audio_is_transcribed() -> None:
    w = world(["Octavia, turn on the kitchen"])
    utt = utterance(7)

    await w.handler.handle(utt)

    assert len(w.transcriber.heard) == 1
    assert w.transcriber.heard[0] is utt.audio


# --- AC-6: woke but heard no request ---


@pytest.mark.anyio
async def test_a_hit_with_no_octavia_in_the_transcript_is_silent_and_logged_without_it() -> (
    None
):
    w = world(["Olivia, turn on the living room"])

    outcome = await w.handler.handle(utterance())

    assert outcome is None
    assert w.said() == []
    assert w.lights.calls == []
    assert w.interpreter.asked == []
    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.addressed is False
    assert entry.transcript is None
    assert entry.outcome is None


@pytest.mark.anyio
@pytest.mark.parametrize("bare", ["Octavia…", "octavia?", "Octavia, Octavia…"])
async def test_a_bare_name_then_5_seconds_of_silence_says_didnt_catch(
    bare: str,
) -> None:
    w = world([bare], follow_up=None)
    utt = utterance()

    outcome = await w.handler.handle(utt)

    assert w.follow_up.asked == [utt]
    assert outcome == "didnt_catch"
    assert w.said() == ["didnt_catch.wav"]
    assert w.lights.calls == []
    assert w.log.entries[0].outcome == "DIDNT_CATCH"


@pytest.mark.anyio
async def test_a_bare_name_then_the_request_within_5_seconds_works_as_ac1() -> None:
    first, second = utterance(1), utterance(2)
    w = world(["Octavia…", "Octavia… turn on the living room"], follow_up=second)

    await w.handler.handle(first)

    assert w.follow_up.asked == [first]
    assert w.transcriber.heard[1] is second.audio
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert w.said() == ["success.wav"]
    assert w.log.entries[0].transcript == "Octavia… turn on the living room"


@pytest.mark.anyio
async def test_a_bare_name_twice_says_didnt_catch_without_waiting_again() -> None:
    w = world(["Octavia", "Octavia."], follow_up=utterance(2))

    await w.handler.handle(utterance(1))

    assert len(w.follow_up.asked) == 1
    assert w.said() == ["didnt_catch.wav"]
    assert w.lights.calls == []


@pytest.mark.anyio
async def test_a_request_said_without_the_name_after_a_bare_name_is_still_heard() -> (
    None
):
    """Decided myself: the follow-up's transcript need not repeat "Octavia"."""
    w = world(["Octavia", "turn on the kitchen"], follow_up=utterance(2))

    await w.handler.handle(utterance(1))

    assert states_of(w, KITCHEN) == ["on"] * 2
    assert w.said() == ["success.wav"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said", ["Octavia, turn on the mmhm", "Octavia, turn off the uh hmm bedroom thing"]
)
async def test_a_garbled_request_says_didnt_catch_and_changes_nothing(
    said: str,
) -> None:
    w = world([said], model={said: [NoRequest()]}, states=with_on(*BEDROOM))

    outcome = await w.handler.handle(utterance())

    assert outcome == "didnt_catch"
    assert w.said() == ["didnt_catch.wav"]
    assert w.lights.calls == []
    assert w.follow_up.asked == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said", ["did Octavia turn the lights off?", "Octavia is great"]
)
async def test_talk_about_octavia_is_silent_and_changes_nothing(said: str) -> None:
    w = world([said], model={said: [NotAddressed()]})

    outcome = await w.handler.handle(utterance())

    assert outcome is None
    assert w.said() == []
    assert w.lights.calls == []
    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.addressed is True
    assert entry.transcript == said
    assert entry.outcome is None


# --- The other replies in the state diagram ---


@pytest.mark.anyio
async def test_an_unsupported_request_says_couldnt() -> None:
    said = "Octavia, dim the living room"
    w = world([said], model={said: [Unsupported()]}, states=with_on(*LIVING_ROOM))

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.said() == ["couldnt.wav"]
    assert w.lights.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("area", ["attic", "bathroom"])
async def test_an_unknown_area_or_one_with_no_lights_says_couldnt(area: str) -> None:
    said = f"Octavia, put the {area} on"
    w = world([said], model={said: [on(area)]})

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.lights.calls == []


@pytest.mark.anyio
async def test_home_assistant_unreachable_says_cant_reach_it() -> None:
    w = world(["Octavia, turn on the living room"], reachable=False)

    assert await w.handler.handle(utterance()) == "cant_reach_ha"
    assert w.said() == ["cant_reach_ha.wav"]
    assert states_of(w, LIVING_ROOM) == ["off"] * 4


@pytest.mark.anyio
async def test_a_light_that_does_not_respond_says_some_lights_and_no_success() -> None:
    w = world(["Octavia, turn on the living room"], unresponsive={LIVING_ROOM[3]})

    assert await w.handler.handle(utterance()) == "some_lights"
    assert w.said() == ["some_lights.wav"]
    assert states_of(w, LIVING_ROOM) == ["on", "on", "on", "off"]
    assert w.log.entries[0].unresponsive == [LIVING_ROOM[3]]


# --- AC-12: already in the asked state ---


@pytest.mark.anyio
async def test_all_four_already_on_says_already_on() -> None:
    w = world(["Octavia, turn on the living room"], states=with_on(*LIVING_ROOM))

    assert await w.handler.handle(utterance()) == "already_on"
    assert w.said() == ["already_on.wav"]
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


@pytest.mark.anyio
async def test_two_of_four_on_turns_the_other_two_on_with_the_success_sound() -> None:
    w = world(
        ["Octavia, turn on the living room"],
        states=with_on(LIVING_ROOM[0], LIVING_ROOM[2]),
    )

    assert await w.handler.handle(utterance()) == "success"
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


@pytest.mark.anyio
async def test_all_four_already_off_says_already_off() -> None:
    w = world(["Octavia, turn off the living room"], states=with_on(*KITCHEN))

    assert await w.handler.handle(utterance()) == "already_off"
    assert w.said() == ["already_off.wav"]
    assert states_of(w, KITCHEN) == ["on"] * 2


@pytest.mark.anyio
async def test_the_kitchen_already_on_says_already_on() -> None:
    w = world(["Octavia, kitchen lights on"], states=with_on(*KITCHEN, *BEDROOM))

    assert await w.handler.handle(utterance()) == "already_on"


@pytest.mark.anyio
async def test_some_already_on_and_one_unresponsive_says_some_lights() -> None:
    w = world(
        ["Octavia, turn on the living room"],
        states=with_on(*LIVING_ROOM[:3]),
        unresponsive={LIVING_ROOM[3]},
    )

    assert await w.handler.handle(utterance()) == "some_lights"


# --- AC-13: all the lights in the house ---


@pytest.mark.anyio
async def test_all_the_lights_off_turns_off_every_light_even_in_no_area() -> None:
    w = world(
        ["Octavia, turn off all the lights"],
        states=with_on(*LIVING_ROOM, *KITCHEN, PORCH),
    )

    assert await w.handler.handle(utterance()) == "success"
    assert sorted(w.lights.calls[0][0]) == sorted(EVERY_LIGHT)
    assert set(w.lights.states.values()) == {"off"}
    assert w.log.entries[0].intents == [{"areas": ["ALL"], "state": "off"}]


@pytest.mark.anyio
async def test_everything_on_turns_on_every_light() -> None:
    w = world(["Octavia, everything on"], states=with_on(KITCHEN[1]))

    assert await w.handler.handle(utterance()) == "success"
    assert set(w.lights.states.values()) == {"on"}


@pytest.mark.anyio
async def test_all_the_lights_already_off_says_already_off() -> None:
    """Decided myself: "all the lights" is one target, so AC-12's reply holds for it."""
    w = world(["Octavia, turn off all the lights"])

    assert await w.handler.handle(utterance()) == "already_off"


# --- AC-14: no room named means the speaker's room ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said", ["Octavia, lights off in here", "Octavia, turn off the lights"]
)
async def test_no_room_named_switches_only_the_speakers_room(said: str) -> None:
    w = world([said], states=with_on(*LIVING_ROOM, *KITCHEN))

    assert await w.handler.handle(utterance()) == "success"
    assert states_of(w, LIVING_ROOM) == ["off"] * 4
    assert states_of(w, KITCHEN) == ["on"] * 2
    assert w.log.entries[0].intents == [{"areas": ["living_room"], "state": "off"}]


@pytest.mark.anyio
async def test_the_speakers_room_is_whichever_area_the_owner_set() -> None:
    w = world(
        ["Octavia, turn off the lights"],
        states=with_on(*LIVING_ROOM, *BEDROOM),
        speaker_area_id="bedroom",
    )

    assert await w.handler.handle(utterance()) == "success"
    assert states_of(w, BEDROOM) == ["off"] * 3
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


@pytest.mark.anyio
@pytest.mark.parametrize(
    "speaker_area_id",
    [
        "",  # not set
        "study",  # no longer in Home Assistant
        "bathroom",  # decided myself: an area with no lights, as AC-9
    ],
)
async def test_no_usable_speakers_room_says_couldnt_and_changes_nothing(
    speaker_area_id: str,
) -> None:
    w = world(
        ["Octavia, turn off the lights"],
        states=with_on(*LIVING_ROOM, *KITCHEN),
        speaker_area_id=speaker_area_id,
    )

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.lights.calls == []
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


# --- AC-18: several areas in one request, one reply, the worst outcome ---


@pytest.mark.anyio
async def test_two_areas_on_in_one_request_switch_both_with_one_success_sound() -> None:
    w = world(["Octavia, turn on the living room and the kitchen"])

    assert await w.handler.handle(utterance()) == "success"
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert states_of(w, KITCHEN) == ["on"] * 2
    assert states_of(w, BEDROOM) == ["off"] * 3
    assert w.said() == ["success.wav"]


@pytest.mark.anyio
async def test_one_area_on_and_another_off_in_one_request_with_one_success_sound() -> (
    None
):
    w = world(["Octavia, living room on and kitchen off"], states=with_on(*KITCHEN))

    assert await w.handler.handle(utterance()) == "success"
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert states_of(w, KITCHEN) == ["off"] * 2
    assert w.said() == ["success.wav"]
    assert w.log.entries[0].intents == [
        {"areas": ["living_room"], "state": "on"},
        {"areas": ["kitchen"], "state": "off"},
    ]


@pytest.mark.anyio
async def test_an_unknown_area_says_couldnt_but_the_known_one_is_switched() -> None:
    said = "Octavia, turn on the living room and the attic"
    w = world([said], model={said: [on("living room", "attic")]})

    assert await w.handler.handle(utterance()) == "couldnt"
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert w.said() == ["couldnt.wav"]
    assert w.log.entries[0].intents == [
        {"areas": ["living_room", "attic"], "state": "on"}
    ]


@pytest.mark.anyio
async def test_an_unknown_area_outranks_an_unresponsive_light() -> None:
    said = "Octavia, turn on the attic and the kitchen"
    w = world([said], model={said: [on("attic", "kitchen")]}, unresponsive={KITCHEN[0]})

    assert await w.handler.handle(utterance()) == "couldnt"
    assert states_of(w, KITCHEN) == ["off", "on"]


@pytest.mark.anyio
async def test_an_unresponsive_light_in_one_of_two_areas_says_some_lights() -> None:
    w = world(
        ["Octavia, living room on and kitchen off"],
        states=with_on(*KITCHEN),
        unresponsive={KITCHEN[1]},
    )

    assert await w.handler.handle(utterance()) == "some_lights"
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert states_of(w, KITCHEN) == ["off", "on"]


@pytest.mark.anyio
async def test_an_area_already_in_state_beside_one_switched_counts_as_success() -> None:
    w = world(
        ["Octavia, turn on the living room and the kitchen"],
        states=with_on(*KITCHEN),
    )

    assert await w.handler.handle(utterance()) == "success"


@pytest.mark.anyio
async def test_open_question_every_named_area_already_on_plays_success() -> None:
    """Open: AC-18 counts an area already in state as success; AC-12 has no row for several."""
    w = world(
        ["Octavia, turn on the living room and the kitchen"],
        states=with_on(*LIVING_ROOM, *KITCHEN),
    )

    assert await w.handler.handle(utterance()) == "success"


@pytest.mark.anyio
async def test_open_question_an_unknown_area_outranks_home_assistant_unreachable() -> (
    None
):
    """Open: AC-18 ranks no CANT_REACH_HA; "any unknown area gives" COULDNT, read literally."""
    said = "Octavia, turn on the living room and the attic"
    w = world([said], model={said: [on("living room", "attic")]}, reachable=False)

    assert await w.handler.handle(utterance()) == "couldnt"


@pytest.mark.anyio
async def test_home_assistant_unreachable_outranks_an_unresponsive_light() -> None:
    """Decided myself: CANT_REACH_HA ranks between an unknown area and SOME_LIGHTS."""

    w = world(
        ["Octavia, living room on and kitchen off"],
        states=with_on(*KITCHEN),
        unresponsive={LIVING_ROOM[1]},
        down_from_call=2,
    )

    assert await w.handler.handle(utterance()) == "cant_reach_ha"
    assert len(w.lights.calls) == 2
    assert states_of(w, LIVING_ROOM) == ["on", "off", "on", "on"]


# Areas whose names the resolver can't mix up; the unknown names resolve to none.
_KNOWN = {"living room": LIVING_ROOM, "kitchen": KITCHEN, "bedroom": BEDROOM}
_UNKNOWN = ["attic", "cellar"]


@given(
    statuses=st.dictionaries(
        st.sampled_from([*_KNOWN, *_UNKNOWN]),
        st.sampled_from(["off", "already", "unresponsive"]),
        min_size=2,
        max_size=5,
    )
)
def test_several_areas_reply_with_the_worst_outcome_and_switch_all_they_can(
    statuses: dict[str, str],
) -> None:
    names = list(statuses)
    said = "Octavia, " + " and ".join(names) + " up please"
    states = all_off()
    dead: set[str] = set()
    for name, status in statuses.items():
        lights = _KNOWN.get(name, ())
        if status == "already":
            states |= dict.fromkeys(lights, "on")
        if status == "unresponsive" and lights:
            dead.add(lights[-1])
    w = world([said], model={said: [on(*names)]}, states=states, unresponsive=dead)

    outcome = asyncio.run(w.handler.handle(utterance()))

    if any(name in _UNKNOWN for name in names):
        assert outcome == "couldnt"
    elif dead:
        assert outcome == "some_lights"
    else:
        assert outcome == "success"
    assert len(w.player.played) == 1
    for name in names:
        for light in _KNOWN.get(name, ()):
            assert w.lights.states[light] == ("off" if light in dead else "on")


# --- AC-20: a second request while busy ---


async def happened(event: asyncio.Event, within_s: float = 1.0) -> bool:
    try:
        await asyncio.wait_for(event.wait(), within_s)
    except TimeoutError:
        return False
    return True


@pytest.mark.anyio
async def test_a_second_request_waits_for_the_first_and_each_gets_its_own_reply() -> (
    None
):
    hold = asyncio.Event()
    w = world(
        ["Octavia, turn on the living room", "Octavia, turn off the kitchen"],
        states=with_on(*KITCHEN),
        hold=hold,
    )
    w.player.expected = 2
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    queue.put_nowait(utterance(1))
    queue.put_nowait(utterance(2))
    runner = asyncio.create_task(w.handler.run(queue))
    try:
        assert await happened(w.lights.switching)
        for _ in range(20):  # every chance for a second request to start
            await asyncio.sleep(0)
        assert len(w.transcriber.heard) == 1
        assert w.said() == []

        hold.set()
        assert await happened(w.player.done)
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    assert w.lights.calls == [(list(LIVING_ROOM), "on"), (list(KITCHEN), "off")]
    assert w.said() == ["success.wav", "success.wav"]
    assert [e.transcript for e in w.log.entries] == [
        "Octavia, turn on the living room",
        "Octavia, turn off the kitchen",
    ]


# --- AC-21: Octavia's own thinking fails ---


@pytest.mark.anyio
async def test_speech_to_text_failing_says_couldnt_and_changes_nothing() -> None:
    w = world([TranscriptionError("crashed, or over 2 s")])

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.said() == ["couldnt.wav"]
    assert w.interpreter.asked == []
    assert w.lights.calls == []
    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.addressed is None
    assert entry.outcome == "COULDNT"


@pytest.mark.anyio
async def test_the_model_failing_says_couldnt_and_changes_nothing() -> None:
    said = "Octavia, could you get the living room going"
    w = world([said], model={said: ModelUnavailableError("crashed, or over 2 s")})

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.said() == ["couldnt.wav"]
    assert w.lights.calls == []


# --- The request log line (Design, "Request log") ---


@pytest.mark.anyio
async def test_a_request_through_the_model_is_logged_with_its_timings() -> None:
    said = "octavia could you get the living room on"
    w = world([said], model={said: [on("living room")]})
    w.transcriber.takes_s = 0.212
    w.interpreter.takes_s = 0.281
    w.lights.takes_s = 0.160
    # The handler starts 500 ms after the last word.
    utt = Utterance(np.ones(1_600, dtype=np.int16), detected_at=98.0, ended_at=99.5)

    await w.handler.handle(utt)

    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.ts == datetime(2026, 12, 20, 19, 2, 11, 481_000, tzinfo=UTC)
    assert entry.addressed is True
    assert entry.transcript == said
    assert entry.intents == [{"areas": ["living_room"], "state": "on"}]
    assert entry.outcome == "SUCCESS"
    assert entry.unresponsive == []
    assert entry.ms == {
        "endpoint": 500,
        "stt": 212,
        "model": 281,
        "ha": 160,
        "total": 1153,
    }


@pytest.mark.anyio
async def test_a_request_the_rules_read_logs_no_model_time() -> None:
    """Decided myself: a step that did not run is null in `ms`."""
    w = world(["Octavia, turn on the kitchen"])
    w.transcriber.takes_s = 0.3
    w.lights.takes_s = 0.25
    utt = Utterance(np.ones(1_600, dtype=np.int16), detected_at=98.0, ended_at=99.4)

    await w.handler.handle(utt)

    assert len(w.log.entries) == 1
    assert w.log.entries[0].ms == {
        "endpoint": 600,
        "stt": 300,
        "model": None,
        "ha": 250,
        "total": 1150,
    }


# --- From review ---


@pytest.mark.anyio
async def test_a_request_after_a_bare_name_is_timed_from_its_own_last_word() -> None:
    w = world(["Octavia…", "Octavia… turn on the living room"])
    w.transcriber.takes_s = 0.212
    w.lights.takes_s = 0.160
    request = Utterance(np.full(3_200, 2, dtype=np.int16), 98.0, ended_at=104.0)
    w.follow_up.then = request
    w.follow_up.clock = w.lights.clock
    w.follow_up.returns_at = 104.6  # 600 ms after it: not the bare name's 500
    bare = Utterance(np.full(1_600, 1, dtype=np.int16), 98.0, ended_at=99.5)

    await w.handler.handle(bare)

    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.ts == datetime(2026, 12, 20, 19, 2, 15, 981_000, tzinfo=UTC)
    assert entry.ms == {
        "endpoint": 600,
        "stt": 212,  # the request's own transcription, not the bare name's too
        "model": None,
        "ha": 160,
        "total": 972,
    }


@pytest.mark.anyio
async def test_speech_to_text_failing_on_the_request_after_a_bare_name_says_couldnt() -> (
    None
):
    # already passing: a failed follow-up transcription mapped to DIDNT_CATCH fails it.
    w = world(["Octavia", TranscriptionError("over 2 s")], follow_up=utterance(2))

    assert await w.handler.handle(utterance(1)) == "couldnt"
    assert w.lights.calls == []
    assert w.log.entries[0].outcome == "COULDNT"


@pytest.mark.anyio
async def test_the_speakers_room_is_found_by_its_id_not_its_name() -> None:
    # already passing: finding the speaker's room by name or by sound fails it.
    renamed = Registry(
        areas=(Area("office", "Study"), Area("study_nook", "Office")),
        lights=(
            Light("light.desk", "study_nook"),
            Light("light.shelf", "office"),
            Light("light.reading", "office"),
        ),
    )
    states = dict.fromkeys(["light.desk", "light.shelf", "light.reading"], "on")
    w = world(
        ["Octavia, turn off the lights"],
        states=states,
        speaker_area_id="office",
        registry=renamed,
    )

    assert await w.handler.handle(utterance()) == "success"
    assert w.lights.calls == [(["light.shelf", "light.reading"], "off")]


@pytest.mark.anyio
async def test_unresponsive_lights_of_every_area_are_logged() -> None:
    # already passing: logging only the last switch's unresponsive lights fails it.
    w = world(
        ["Octavia, living room on and kitchen off"],
        states=with_on(*KITCHEN),
        unresponsive={LIVING_ROOM[1], KITCHEN[1]},
    )

    assert await w.handler.handle(utterance()) == "some_lights"
    assert w.log.entries[0].unresponsive == [LIVING_ROOM[1], KITCHEN[1]]


@pytest.mark.anyio
async def test_an_unknown_area_in_the_first_part_does_not_stop_the_second() -> None:
    # already passing: kills the mutant that stops at the first part with no lights.
    said = "Octavia, attic on and kitchen off"
    w = world(
        [said],
        model={said: [on("attic"), off("kitchen")]},
        states=with_on(*KITCHEN),
    )

    assert await w.handler.handle(utterance()) == "couldnt"
    assert w.lights.calls == [(list(KITCHEN), "off")]
    assert states_of(w, KITCHEN) == ["off"] * 2


@pytest.mark.anyio
async def test_a_reply_that_fails_to_play_is_logged_and_the_next_request_is_handled() -> (
    None
):
    """Design: only the request in flight may be lost."""
    w = world(["Octavia, turn on the living room", "Octavia, turn off the kitchen"])
    w.player.fails = 1
    w.player.expected = 2
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    queue.put_nowait(utterance(1))
    queue.put_nowait(utterance(2))
    runner = asyncio.create_task(w.handler.run(queue))
    try:
        assert await happened(w.player.done)
        for _ in range(20):  # let the second request write its log line
            await asyncio.sleep(0)
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    assert [e.transcript for e in w.log.entries] == [
        "Octavia, turn on the living room",
        "Octavia, turn off the kitchen",
    ]
    assert [e.outcome for e in w.log.entries] == ["SUCCESS", "ALREADY_OFF"]


def heard_at(n: int, detected_at: float, ended_at: float) -> Utterance:
    return Utterance(np.full(1_600, n, dtype=np.int16), detected_at, ended_at)


@pytest.mark.anyio
async def test_a_queued_utterance_whose_audio_a_follow_up_took_is_skipped() -> None:
    # "Octavia." (to 10.6 s), a pause, then "Octavia, turn on the living room"
    # (to 13.0 s): the bare name's follow-up takes the request, and the loop also
    # queued it as its own utterance, ending at the same frame. Then, later, a
    # second request of its own.
    name = heard_at(1, 10.0, 10.6)
    joined = heard_at(2, 10.0, 13.0)
    its_own = heard_at(3, 11.8, 13.0)
    later = heard_at(4, 15.0, 16.2)
    w = world(
        [
            "Octavia.",
            "Octavia. Octavia, turn on the living room",
            "Octavia, turn off the kitchen",
        ],
        follow_up=joined,
        states=with_on(*KITCHEN),
    )
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    for utt in (name, its_own, later):
        queue.put_nowait(utt)
    runner = asyncio.create_task(w.handler.run(queue))
    drained = asyncio.create_task(queue.join())
    try:
        done, _ = await asyncio.wait({drained}, timeout=2)
        assert drained in done, "queue.join() never returned"
    finally:
        drained.cancel()
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    # Its own copy is never transcribed: one request, one reply.
    assert [id(audio) for audio in w.transcriber.heard] == [
        id(name.audio),
        id(joined.audio),
        id(later.audio),
    ]
    assert w.said() == ["success.wav", "success.wav"]
    assert [e.transcript for e in w.log.entries] == [
        "Octavia. Octavia, turn on the living room",
        "Octavia, turn off the kitchen",
    ]


async def run_queue(w: World, *utterances: Utterance) -> None:
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    for utt in utterances:
        queue.put_nowait(utt)
    runner = asyncio.create_task(w.handler.run(queue))
    drained = asyncio.create_task(queue.join())
    try:
        done_tasks, _ = await asyncio.wait({drained}, timeout=2)
        assert drained in done_tasks, "queue.join() never returned"
    finally:
        drained.cancel()
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("detected_at", "ended_at", "done"),
    [
        (13.08, 13.0, False),
        (13.0, 13.5, False),
        (12.5, 13.5, False),
        (13.08, 13.08, True),
    ],
    ids=[
        "name_after_the_last_word_ends_on_it",
        "woken_on_the_last_word_runs_past_it",
        "woken_inside_runs_past_the_cap",
        "woken_and_ending_a_frame_after",
    ],
)
async def test_decided_myself_a_copy_whose_wake_or_end_falls_in_the_taken_audio_is_skipped(
    detected_at: float, ended_at: float, *, done: bool
) -> None:
    # The follow-up took audio up to 13.0 s. "Turn on the living room, Octavia."
    # has its name heard on the frame after the last word, yet the loop's copy
    # ends where the follow-up's did. A copy woken inside the taken audio can run
    # on past it when the follow-up is cut at its 15 s cap, the copy later.
    joined = heard_at(2, 10.0, 13.0)
    w = world(
        [
            "Octavia.",
            "Octavia. Turn on the living room, Octavia.",
            "Octavia, turn off the kitchen",
        ],
        follow_up=joined,
        states=with_on(*KITCHEN),
    )

    await run_queue(w, heard_at(1, 10.0, 10.6), heard_at(3, detected_at, ended_at))

    assert len(w.transcriber.heard) == (3 if done else 2)
    assert states_of(w, KITCHEN) == (["off"] * 2 if done else ["on"] * 2)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("second", "reply"),
    [("Octavia.", "didnt_catch.wav"), (TranscriptionError("over 2 s"), "couldnt.wav")],
    ids=["the_name_again", "speech_to_text_failed"],
)
async def test_a_follow_up_that_held_no_request_leaves_its_copy_to_be_done(
    second: str | Exception, reply: str
) -> None:
    # "Octavia.", "Octavia.", "Turn on the living room.": the follow-up holds only
    # the name again, so the second name is still done on its own (owner,
    # 2026-12-13). A follow-up STT fails on holds no request either: decided
    # myself, as then the request is kept rather than lost.
    copy = heard_at(3, 11.5, 12.0)
    w = world(
        ["Octavia.", second, "Octavia, turn on the living room"],
        follow_up=heard_at(2, 10.0, 12.0),
    )

    await run_queue(w, heard_at(1, 10.0, 10.6), copy)

    assert len(w.transcriber.heard) == 3
    assert w.transcriber.heard[2] is copy.audio
    assert w.said() == [reply, "success.wav"]
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


@pytest.mark.anyio
async def test_a_follow_up_that_held_a_request_the_model_failed_on_is_still_taken() -> (
    None
):
    # already passing: written after the code; fails if taken only once the model answers.
    # It held a request; only acting on it failed. Its copy is not done again.
    request = "Octavia. Octavia, switch on the living room"
    w = world(
        ["Octavia.", request, "Octavia, switch on the living room"],
        follow_up=heard_at(2, 10.0, 12.0),
        model={request: ModelUnavailableError("crashed, or over 2 s")},
    )

    await run_queue(w, heard_at(1, 10.0, 10.6), heard_at(3, 11.5, 12.0))

    assert len(w.transcriber.heard) == 2
    assert w.said() == ["couldnt.wav"]
    assert states_of(w, LIVING_ROOM) == ["off"] * 4


@pytest.mark.anyio
async def test_a_hit_whose_audio_was_all_a_reply_is_logged_as_rejected_without_stt() -> (
    None
):
    # The listener dropped every frame of it: Octavia's own voice.
    w = world([])
    empty = Utterance(np.empty(0, dtype=np.int16), 10.0, 10.0)

    outcome = await w.handler.handle(empty)

    assert outcome is None
    assert w.transcriber.heard == []
    assert w.said() == []
    assert [(e.addressed, e.transcript, e.outcome) for e in w.log.entries] == [
        (False, None, None)
    ]


@pytest.mark.anyio
async def test_the_queue_counts_each_request_done_once_handled_even_a_failed_one() -> (
    None
):
    """The wiring waits on queue.join() to stop once the mic's audio has ended."""
    w = world(["Octavia, turn on the living room", "Octavia, turn off the kitchen"])
    w.player.fails = 1
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    queue.put_nowait(utterance(1))
    queue.put_nowait(utterance(2))
    runner = asyncio.create_task(w.handler.run(queue))
    joined = asyncio.create_task(queue.join())
    try:
        done, _ = await asyncio.wait({joined}, timeout=2)
        assert joined in done, "queue.join() never returned"
        assert len(w.log.entries) == 2
    finally:
        joined.cancel()
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.anyio
async def test_a_request_that_fails_before_its_reply_is_still_logged() -> None:
    """Design: one log line per request after the gate, even one lost to a fault."""
    w = world(["Octavia"])

    async def broken(utt: Utterance) -> Utterance | None:
        await asyncio.sleep(0)
        raise RuntimeError("the listener is already reading")

    w.handler.follow_up = broken

    with pytest.raises(RuntimeError):
        await w.handler.handle(utterance())

    assert len(w.log.entries) == 1
    entry = w.log.entries[0]
    assert entry.transcript == "Octavia"
    assert entry.outcome is None


# --- AC-11 at boot: Home Assistant down since Octavia started, so no registry ---


@pytest.mark.anyio
async def test_a_request_with_home_assistant_down_since_boot_says_cant_reach_it() -> (
    None
):
    said = "Octavia, turn on the living room"
    w = world(
        [said],
        model={said: [on("living room")]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    assert await w.handler.handle(utterance()) == "cant_reach_ha"
    assert w.said() == ["cant_reach_ha.wav"]
    assert w.lights.calls == []


@pytest.mark.anyio
async def test_all_the_lights_with_home_assistant_down_since_boot_says_cant_reach_it() -> (
    None
):
    w = world(
        ["Octavia, turn off all the lights"],
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    assert await w.handler.handle(utterance()) == "cant_reach_ha"
    assert w.lights.calls == []


@pytest.mark.anyio
async def test_talk_about_octavia_with_home_assistant_down_since_boot_stays_silent() -> (
    None
):
    said = "did Octavia turn the lights off?"
    w = world(
        [said],
        model={said: [NotAddressed()]},
        registry=Registry(),
        registry_read=False,
    )

    assert await w.handler.handle(utterance()) is None
    assert w.said() == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said", ["Octavia, turn on the kitchen.", "Octavia, switch the garden off please"]
)
async def test_a_request_the_model_cant_place_with_home_assistant_down_since_boot_says_cant_reach_it(
    said: str,
) -> None:
    # The room test (owner, 2026-12-17): with no areas read, the rules know none and
    # the model, given no area names, answered UNSUPPORTED; Octavia said "couldn't".
    w = world(
        [said],
        model={said: [Unsupported()]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    assert await w.handler.handle(utterance()) == "cant_reach_ha"
    assert w.said() == ["cant_reach_ha.wav"]
    assert w.lights.calls == []
    assert w.log.entries[0].outcome == "CANT_REACH_HA"


# already passing: guards that a garbled request keeps its AC-6 reply with Home
# Assistant down (a build that answers every unread-registry request CANT_REACH_HA fails it).
@pytest.mark.anyio
async def test_a_garbled_request_with_home_assistant_down_since_boot_says_didnt_catch() -> (
    None
):
    said = "Octavia, turn on the mmhm"
    w = world(
        [said],
        model={said: [NoRequest()]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    assert await w.handler.handle(utterance()) == "didnt_catch"


@pytest.mark.anyio
async def test_an_unknown_area_once_the_registry_is_read_still_says_couldnt() -> None:
    # already passing: guards that only an unread registry turns unknown into CANT_REACH_HA.
    said = "Octavia, turn on the attic"
    w = world([said], model={said: [on("attic")]}, registry_read=True)

    assert await w.handler.handle(utterance()) == "couldnt"


@pytest.mark.anyio
async def test_a_registry_read_but_empty_says_couldnt_not_cant_reach() -> None:
    # already passing: checking for an empty registry instead of registry_read fails it.
    said = "Octavia, turn on the living room"
    w = world(
        [said],
        model={said: [on("living room")]},
        registry=Registry(),
        registry_read=True,
    )

    assert await w.handler.handle(utterance()) == "couldnt"


@pytest.mark.anyio
async def test_a_registry_read_while_the_model_thinks_is_not_used_for_that_request() -> (
    None
):
    said = "Octavia, could you get the living room going"
    w = world(
        [said],
        model={said: [on("living room")]},
        registry=Registry(),
        registry_read=False,
    )

    def home_assistant_answers() -> None:
        w.lights.registry = REGISTRY
        w.lights.registry_read = True

    w.interpreter.meanwhile = home_assistant_answers

    outcome = await w.handler.handle(utterance())

    # Decided myself: the registry and whether it was read are taken at one moment, before
    # the model; an unknown area from the old empty registry would say "couldnt".
    assert w.interpreter.asked == [(said, [])]
    assert outcome == "cant_reach_ha"
    assert w.lights.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "again", ["Octavia. Octavia.", "octavia… Octavia?", "Octavia. Octavia, octavia?"]
)
async def test_the_name_said_again_after_a_bare_name_says_didnt_catch(
    again: str,
) -> None:
    # The follow-up holds the first name's audio too, so a repeated name reads twice.
    w = world(["Octavia", again], model={again: [NoRequest()]}, follow_up=utterance(2))

    assert await w.handler.handle(utterance(1)) == "didnt_catch"
    assert w.interpreter.asked == []
    assert w.lights.calls == []


# --- Alerting (Observability): HA, the model or speech-to-text failing 3 in a row ---

HA_ALERT = "Octavia: Home Assistant failed 3 requests in a row."
MODEL_ALERT = "Octavia: the model failed 3 requests in a row."
PLAIN = "Octavia, turn on the living room"  # the rules read it: no model
FANCY = "Octavia, could you get the living room going"  # only the model reads it
NOT_FOR_US = "Olivia, turn on the living room"  # rejected by the gate


def alerting(
    transcripts: list[str | Exception], **kwargs: Any
) -> tuple[World, list[str]]:
    w = world(transcripts, **kwargs)
    sent: list[str] = []
    w.handler.alert = sent.append
    return w, sent


async def handle_all(w: World, n: int) -> list[Any]:
    return [await w.handler.handle(utterance(i)) for i in range(n)]


@pytest.mark.anyio
async def test_home_assistant_failing_3_requests_in_a_row_sends_one_alert() -> None:
    w, sent = alerting([PLAIN] * 5, reachable=False)

    await handle_all(w, 2)
    assert sent == []
    await w.handler.handle(utterance())
    assert sent == [HA_ALERT]

    await handle_all(w, 2)
    assert sent == [HA_ALERT]  # one per incident, not one per failure
    assert w.said() == ["cant_reach_ha.wav"] * 5


# Passes on the stub: fails a build that counts failures in total, not in a row.
@pytest.mark.anyio
async def test_home_assistant_working_between_failures_starts_the_count_again() -> None:
    w, sent = alerting([PLAIN] * 5, down_from_call=1)

    await handle_all(w, 2)
    w.lights.down_from_call = None  # back
    await w.handler.handle(utterance())
    w.lights.down_from_call = 1  # down again
    await handle_all(w, 2)

    assert sent == []


@pytest.mark.anyio
async def test_home_assistant_back_then_down_for_3_more_requests_alerts_again() -> None:
    w, sent = alerting([PLAIN] * 7, down_from_call=1)

    await handle_all(w, 3)
    w.lights.down_from_call = None
    await w.handler.handle(utterance())
    assert sent == [HA_ALERT]
    w.lights.down_from_call = 1
    await handle_all(w, 3)

    assert sent == [HA_ALERT, HA_ALERT]


@pytest.mark.anyio
async def test_home_assistant_down_since_boot_counts_as_failing_each_request() -> None:
    w, sent = alerting(
        [PLAIN] * 3,
        # With no registry read, the rules know no area: the model reads it.
        model={PLAIN: [on("living room")]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    await handle_all(w, 3)

    assert sent == [HA_ALERT]


@pytest.mark.anyio
async def test_requests_the_model_cant_place_with_home_assistant_down_since_boot_count_too() -> (
    None
):
    # already passing: counting only boot requests the model switches fails it.
    # The room case: given no area names, the model answers UNSUPPORTED each time.
    w, sent = alerting(
        [PLAIN] * 3,
        model={PLAIN: [Unsupported()]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    await handle_all(w, 3)

    assert sent == [HA_ALERT]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "intent", [NotAddressed(), NoRequest()], ids=["talk", "garble"]
)
async def test_talk_or_garble_with_home_assistant_down_since_boot_is_not_counted(
    intent: Intent,
) -> None:
    # already passing: guards that only requests count; counting before the talk
    # and garble exclusion fails it.
    w, sent = alerting(
        [PLAIN] * 3,
        model={PLAIN: [intent]},
        registry=Registry(),
        registry_read=False,
        reachable=False,
    )

    await handle_all(w, 3)

    assert sent == []


@pytest.mark.anyio
async def test_requests_that_never_reach_home_assistant_neither_end_nor_add_to_its_count() -> (
    None
):
    w, sent = alerting(
        [PLAIN, PLAIN, NOT_FOR_US, "Octavia, turn on the garage", PLAIN, PLAIN],
        model={"Octavia, turn on the garage": [on("garage")]},
        reachable=False,
    )

    await handle_all(w, 4)  # 2 failures, then a rejected hit and an unknown area
    assert sent == []
    await w.handler.handle(utterance())

    assert sent == [HA_ALERT]


@pytest.mark.anyio
async def test_the_model_failing_3_requests_in_a_row_sends_one_alert() -> None:
    w, sent = alerting([FANCY] * 5, model={FANCY: ModelUnavailableError("down")})

    await handle_all(w, 2)
    assert sent == []
    await w.handler.handle(utterance())
    assert sent == [MODEL_ALERT]

    await handle_all(w, 2)
    assert sent == [MODEL_ALERT]
    assert w.said() == ["couldnt.wav"] * 5


# Passes on the stub: fails a build that never resets the model's count.
@pytest.mark.anyio
async def test_the_model_answering_between_failures_starts_its_count_again() -> None:
    w, sent = alerting(
        [FANCY, FANCY, FANCY, FANCY, FANCY],
        model={FANCY: ModelUnavailableError("down")},
    )

    await handle_all(w, 2)
    w.interpreter.answers[FANCY] = [on("living room")]
    await w.handler.handle(utterance())
    w.interpreter.answers[FANCY] = ModelUnavailableError("down again")
    await handle_all(w, 2)

    assert sent == []


@pytest.mark.anyio
async def test_a_plain_request_the_model_never_sees_does_not_end_its_count() -> None:
    w, sent = alerting(
        [FANCY, FANCY, PLAIN, FANCY], model={FANCY: ModelUnavailableError("down")}
    )

    await handle_all(w, 4)

    assert sent == [MODEL_ALERT]
    assert w.said() == ["couldnt.wav", "couldnt.wav", "success.wav", "couldnt.wav"]


# Passes on the stub: fails a build with one count for both.
@pytest.mark.anyio
async def test_decided_myself_home_assistant_and_the_model_are_counted_apart() -> None:
    # "Home Assistant or the model fails 3 requests in a row": either one, 3 times.
    w, sent = alerting(
        [PLAIN, PLAIN, FANCY, FANCY],
        model={FANCY: ModelUnavailableError("down")},
        reachable=False,
    )

    await handle_all(w, 4)  # Home Assistant twice, then the model twice

    assert sent == []


STT_ALERT = "Octavia: speech-to-text failed 3 requests in a row."


@pytest.mark.anyio
async def test_speech_to_text_failing_3_requests_in_a_row_sends_one_alert() -> None:
    # An AI server that is down fails here first, before the model is asked.
    w, sent = alerting([TranscriptionError("down")] * 5)

    await handle_all(w, 2)
    assert sent == []
    await w.handler.handle(utterance())
    assert sent == [STT_ALERT]

    await handle_all(w, 2)
    assert sent == [STT_ALERT]
    assert w.said() == ["couldnt.wav"] * 5


# Passes before the change: fails a build that counts speech-to-text failures in total.
@pytest.mark.anyio
async def test_speech_to_text_working_between_failures_starts_its_count_again() -> None:
    down = TranscriptionError("down")
    w, sent = alerting([down, down, PLAIN, down, down])

    await handle_all(w, 5)

    assert sent == []


@pytest.mark.anyio
async def test_speech_to_text_back_then_down_for_3_more_requests_alerts_again() -> None:
    down = TranscriptionError("down")
    w, sent = alerting([down, down, down, NOT_FOR_US, down, down, down])

    await handle_all(w, 7)

    assert sent == [STT_ALERT, STT_ALERT]


# Passes before the change: fails a build that counts speech-to-text as the model.
@pytest.mark.anyio
async def test_speech_to_text_and_the_model_are_counted_apart() -> None:
    down = TranscriptionError("down")
    w, sent = alerting(
        [FANCY, FANCY, down, down], model={FANCY: ModelUnavailableError("down")}
    )

    await handle_all(w, 4)  # the model twice, then speech-to-text twice

    assert sent == []


@pytest.mark.anyio
async def test_a_bare_name_whose_request_speech_to_text_fails_counts_as_a_failed_request() -> (
    None
):
    # Each time: "Octavia" is transcribed, the request after it is not.
    w, sent = alerting(
        ["Octavia", TranscriptionError("over 2 s")] * 3, follow_up=utterance(9)
    )

    await handle_all(w, 2)
    assert sent == []
    await w.handler.handle(utterance())

    assert sent == [STT_ALERT]
    assert w.said() == ["couldnt.wav"] * 3


# already passing: guards the count when no request follows a bare name.
@pytest.mark.anyio
async def test_a_bare_name_then_silence_is_speech_to_text_working_and_ends_its_count() -> (
    None
):
    down = TranscriptionError("down")
    w, sent = alerting([down, down, "Octavia", down], follow_up=None)

    await handle_all(w, 4)

    assert sent == []
    assert w.said() == ["couldnt.wav", "couldnt.wav", "didnt_catch.wav", "couldnt.wav"]


# already passing: guards the count after a bare name's request is transcribed.
@pytest.mark.anyio
async def test_a_bare_name_whose_request_is_transcribed_ends_the_speech_to_text_count() -> (
    None
):
    down = TranscriptionError("down")
    w, sent = alerting(
        [down, down, "Octavia", "turn on the living room", down],
        follow_up=utterance(9),
    )

    await handle_all(w, 4)

    assert sent == []
    assert states_of(w, LIVING_ROOM) == ["on"] * 4


@pytest.mark.anyio
async def test_a_transcript_of_the_name_run_together_ends_the_speech_to_text_count() -> (
    None
):
    # Speech-to-text worked; the gate just doesn't read "Octaviaoctavia" as the name.
    down = TranscriptionError("down")
    w, sent = alerting([down, down, "Octaviaoctavia", down])

    await handle_all(w, 4)

    assert sent == []


# Passes before the change: fails a build that counts a hit on Octavia's own reply,
# which never reaches speech-to-text, as speech-to-text working.
@pytest.mark.anyio
async def test_an_utterance_that_never_reaches_speech_to_text_does_not_end_its_count() -> (
    None
):
    down = TranscriptionError("down")
    w, sent = alerting([down, down, down])
    echo = Utterance(np.empty(0, dtype=np.int16), detected_at=10.0, ended_at=10.0)

    await handle_all(w, 2)
    await w.handler.handle(echo)
    await w.handler.handle(utterance())

    assert sent == [STT_ALERT]


# Passes on the stub: fails a build that counts each failed call, not each request.
@pytest.mark.anyio
async def test_home_assistant_failing_one_area_of_a_request_counts_the_request_once() -> (
    None
):
    # Each request switches two areas; Home Assistant drops from its second call on.
    said = "Octavia, could you get the living room and the kitchen going"
    w, sent = alerting(
        [said] * 2,
        model={said: [on("living room"), on("kitchen")]},
        down_from_call=2,
    )

    await handle_all(w, 2)  # 1 good call, then 3 failed: 2 failed requests
    assert len(w.lights.calls) == 4

    assert sent == []


@pytest.mark.anyio
async def test_three_requests_in_a_row_that_home_assistant_failed_in_part_send_the_alert() -> (
    None
):
    # Home Assistant takes the first area of each request and fails the second.
    said = "Octavia, could you get the living room and the kitchen going"
    w, sent = alerting(
        [said] * 3,
        model={said: [on("living room"), on("kitchen")]},
        failing_calls={2, 4, 6},
    )

    await handle_all(w, 2)
    assert sent == []
    await w.handler.handle(utterance())

    assert len(w.lights.calls) == 6
    assert states_of(w, LIVING_ROOM) == ["on"] * 4
    assert sent == [HA_ALERT]
