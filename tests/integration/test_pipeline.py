"""Recorded clips through the whole pipeline (spec §6 Testing: AC-1, 2, 6, 21).

Each clip, rendered with Piper by scripts/render_clips.sh, drives the real wake
model and Silero VAD through `python -m octavia`'s own wiring. Speech to text is
a fake realtime server on localhost that returns the text of each spoken part the
audio holds whole; the model is a fake behind httpx; Home Assistant is a fake
Lights; the speaker is a fake Player that records which phrase it played.
"""

import asyncio
import copy
import dataclasses
import json
import os
import signal
import warnings
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import numpy as np
import pytest
import sounddevice as sd
import torch
from openwakeword.model import Model
from silero_vad import load_silero_vad
from websockets.asyncio.server import ServerConnection, serve

from octavia.__main__ import WAKE_MODEL, Outside, run
from octavia.audio import FRAME_SAMPLES, AudioIn, Frame, Player
from octavia.config import Config, load
from octavia.exceptions import HAUnreachableError
from octavia.ha import SwitchResult
from octavia.handler import Handler
from octavia.intent import Interpreter
from octavia.registry import Area, Light, Registry
from octavia.stt import Transcriber
from octavia.wake import WakeDetector

pytestmark = [
    pytest.mark.integration,
    pytest.mark.anyio,
    # openWakeWord asks onnxruntime for CUDA first; no machine that runs these has it.
    pytest.mark.filterwarnings(
        "ignore:Specified provider 'CUDAExecutionProvider' is not in available provider names"
    ),
]


# Loading the wake model takes most of a second on a busy machine, so each is
# loaded once per session and every test runs only inference. Each test still gets
# them as if fresh: the wake model's buffers go back to how they were when it was
# loaded, and the VAD's state is reset.

Snapshot = tuple[dict[str, Any], set[str]]


def snapshot(obj: object) -> Snapshot:
    """Copies of `obj`'s state; its ONNX sessions, which hold none and can't be
    copied, are kept as they are."""
    saved: dict[str, Any] = {}
    kept: set[str] = set()
    for name, value in vars(obj).items():
        try:
            saved[name] = copy.deepcopy(value)
        except TypeError:
            kept.add(name)
    return saved, kept


def restore(obj: object, snap: Snapshot) -> None:
    saved, kept = snap
    state = {name: vars(obj)[name] for name in kept} | copy.deepcopy(saved)
    vars(obj).clear()
    vars(obj).update(state)


class Vad(Protocol):
    def __call__(self, chunk: torch.Tensor, _rate: int, /) -> torch.Tensor: ...
    def reset_states(self) -> None: ...


@dataclass
class Loaded:
    wake: Model
    wake_state: list[tuple[object, Snapshot]]
    vad: Vad  # Silero's


@pytest.fixture(scope="session")
def loaded() -> Loaded:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Specified provider 'CUDAExecutionProvider'")
        wake = Model(wakeword_model_paths=[str(WAKE_MODEL)])
    state = [(obj, snapshot(obj)) for obj in (wake, wake.preprocessor)]
    return Loaded(wake, state, load_silero_vad(onnx=True))


@pytest.fixture(autouse=True)
def shared_models(
    loaded: Loaded, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Vad]:
    """Returns the VAD loader the listener now calls."""

    def wake_model(wakeword_model_paths: list[str], **kwargs: Any) -> Model:
        if wakeword_model_paths != [str(WAKE_MODEL)]:
            return Model(wakeword_model_paths=wakeword_model_paths, **kwargs)
        for obj, snap in loaded.wake_state:
            restore(obj, snap)
        return loaded.wake

    def vad_model(**_kwargs: object) -> Vad:
        loaded.vad.reset_states()
        return loaded.vad

    monkeypatch.setattr("octavia.wake.Model", wake_model)
    monkeypatch.setattr("octavia.listener.load_silero_vad", vad_model)
    return vad_model


def wake_scores(model: Model, clip: Frame) -> list[float]:
    whole = len(clip) // FRAME_SAMPLES * FRAME_SAMPLES
    return [
        max(model.predict(clip[i : i + FRAME_SAMPLES]).values())
        for i in range(0, whole, FRAME_SAMPLES)
    ]


@pytest.fixture
def freshly_loaded_scores() -> list[float]:
    """turn_on's wake scores from a model loaded for this test alone, in setup."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Specified provider 'CUDAExecutionProvider'")
        fresh = Model(wakeword_model_paths=[str(WAKE_MODEL)])
    return wake_scores(fresh, read_clip("turn_on"))


def test_a_shared_wake_model_hears_a_clip_as_a_freshly_loaded_one_does(
    loaded: Loaded, freshly_loaded_scores: list[float]
) -> None:
    # Every test after the first would otherwise hear with what the last one left.
    WakeDetector(WAKE_MODEL, 0.5)
    wake_scores(loaded.wake, read_clip("turn_off")[: 20 * FRAME_SAMPLES])

    WakeDetector(WAKE_MODEL, 0.5)  # as the next test does

    assert wake_scores(loaded.wake, read_clip("turn_on")) == freshly_loaded_scores


def vad_scores(vad: Vad, clip: Frame) -> list[float]:
    chunk = 512  # Silero scores exactly this many samples at 16 kHz
    return [
        vad(
            torch.from_numpy(clip[i : i + chunk].astype(np.float32) / 32768), 16_000
        ).item()
        for i in range(0, len(clip) - chunk + 1, chunk)
    ]


@pytest.fixture
def freshly_loaded_vad_scores() -> list[float]:
    """turn_on's speech scores from a VAD loaded for this test alone, in setup."""
    return vad_scores(load_silero_vad(onnx=True), read_clip("turn_on"))


def test_a_shared_vad_hears_a_clip_as_a_freshly_loaded_one_does(
    shared_models: Callable[..., Vad], freshly_loaded_vad_scores: list[float]
) -> None:
    vad = shared_models(onnx=True)
    vad_scores(vad, read_clip("turn_off")[: 20 * FRAME_SAMPLES])

    vad = shared_models(onnx=True)  # as the next test does

    assert vad_scores(vad, read_clip("turn_on")) == freshly_loaded_vad_scores


ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "tests" / "fixtures" / "clips"
PARTS: dict[str, list[dict[str, Any]]] = json.loads((CLIPS / "clips.json").read_text())
# A part counts as heard when the audio holds all of it but this much at each
# end, where the VAD may call a soft sound silence: 0.2 s at 16 kHz.
EDGE = 3_200

LIVING_ROOM = ("light.lr_sofa", "light.lr_ceiling", "light.lr_floor", "light.lr_shelf")
KITCHEN = ("light.k_counter", "light.k_pendant")
PORCH = "light.porch"  # outdoor, in no area
REGISTRY = Registry(
    areas=(
        Area("kitchen", "Kitchen"),
        Area("living_room", "Living Room", ("lounge",)),
        Area("bathroom", "Bathroom"),  # sensors only, no lights
    ),
    lights=(
        Light(LIVING_ROOM[0], "living_room"),
        Light(KITCHEN[0], "kitchen"),
        Light(LIVING_ROOM[1], "living_room"),
        Light(PORCH, None),
        Light(LIVING_ROOM[2], "living_room"),
        Light(KITCHEN[1], "kitchen"),
        Light(LIVING_ROOM[3], "living_room"),
    ),
)
LLM_URL = "http://ai-server.test:8080/v1"


def states(living_room: str, kitchen: str, porch: str = "off") -> dict[str, str]:
    return (
        dict.fromkeys(LIVING_ROOM, living_room)
        | dict.fromkeys(KITCHEN, kitchen)
        | {PORCH: porch}
    )


def read_clip(name: str) -> Frame:
    with wave.open(str(CLIPS / f"{name}.wav"), "rb") as file:
        assert (file.getframerate(), file.getnchannels()) == (16_000, 1)
        return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")


class ClipAudio(AudioIn):
    """The mic, playing a clip in 80 ms frames; then the room goes quiet for good
    when `endless`, else the stream ends."""

    def __init__(self, clip: str, *, endless: bool = False) -> None:
        super().__init__("octavia-mic")
        self.samples = read_clip(clip)
        self.endless = endless
        self.started = asyncio.Event()

    async def frames(self) -> AsyncIterator[Frame]:
        self.started.set()
        whole = len(self.samples) // FRAME_SAMPLES * FRAME_SAMPLES
        for start in range(0, whole, FRAME_SAMPLES):
            await asyncio.sleep(0)  # a frame is a wait on the sound server
            yield self.samples[start : start + FRAME_SAMPLES].copy()
        if self.endless:
            await asyncio.Event().wait()


class FakePlayer(Player):
    """The speaker: records the name of each phrase WAV it is given."""

    def __init__(self) -> None:
        super().__init__("octavia-speaker")
        self.played: list[str] = []
        self.replied = asyncio.Event()

    async def play(self, wav: Path) -> None:
        self.played.append(wav.stem)
        self.replied.set()


@dataclass
class FakeLights:
    """Home Assistant: switches lights in `states`; refuses until connected, like the client."""

    states: dict[str, str]
    connected: bool = False
    closed: bool = False

    @property
    def registry(self) -> Registry:
        return REGISTRY if self.connected else Registry()

    @property
    def registry_read(self) -> bool:
        return self.connected

    async def connect(self) -> None:
        self.connected = True

    async def aclose(self) -> None:
        self.connected, self.closed = False, True

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        if not self.connected:
            raise HAUnreachableError("not connected to Home Assistant")
        already = tuple(e for e in entity_ids if self.states[e] == state)
        changed = tuple(e for e in entity_ids if e not in already)
        for entity_id in changed:
            self.states[entity_id] = state
        return SwitchResult(changed=changed, already=already, unresponsive=())


# down: nothing listening, as when the server has crashed.
SttMode = Literal["ok", "error", "stall", "down"]


class FakeSpeechToText:
    """The AI server's realtime endpoint: the text of each part of `clip` the audio holds whole."""

    def __init__(
        self, clip: str, mode: SttMode, *, said: dict[int, str] | None = None
    ) -> None:
        self.clip = read_clip(clip).tobytes()
        # `said` gives other words for some parts, by their place in the clip.
        self.parts = [
            part | {"text": (said or {}).get(n, part["text"])}
            for n, part in enumerate(PARTS[clip])
        ]
        self.mode = mode
        self.sent: list[str] = []
        self.audio: list[bytes] = []  # what each request sent, as it came

    def text_of(self, audio: bytes) -> str:
        heard = [
            part["text"]
            for part in self.parts
            if self.clip[2 * (part["start"] + EDGE) : 2 * (part["end"] - EDGE)] in audio
        ]
        return " ".join(heard)

    async def handle(self, ws: ServerConnection) -> None:
        await ws.recv()  # session.update
        audio = bytearray()
        async for message in ws:
            if isinstance(message, bytes):
                audio += message
            elif json.loads(message)["type"] == "input_audio_buffer.commit":
                break
        if self.mode == "stall":
            await ws.wait_closed()
            return
        if self.mode == "error":
            await ws.send(json.dumps({"type": "error", "error": {"message": "boom"}}))
            return
        self.audio.append(bytes(audio))
        text = self.text_of(bytes(audio))
        self.sent.append(text)
        event = "conversation.item.input_audio_transcription.completed"
        await ws.send(json.dumps({"type": event, "transcript": text}))


ModelMode = Literal["ok", "error", "stall"]


def tool_call(areas: list[str], state: str) -> dict[str, Any]:
    arguments = json.dumps({"areas": areas, "state": state})
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "set_area_lights", "arguments": arguments},
    }


# What the model makes of the transcripts the rules pass on.
MODEL_ANSWERS: dict[str, dict[str, Any]] = {
    "Octavia, turn on the mmhm.": {"content": "GARBLED"},
    "Did Octavia turn the lights off?": {"content": "IGNORE"},
    "Octavia, switch on the living room.": {
        "content": "",
        "tool_calls": [tool_call(["living room"], "on")],
    },
}


@dataclass
class FakeModel:
    """llama-swap's chat completions: answers the transcripts it knows, 500 to the rest."""

    mode: ModelMode
    asked: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)["messages"][-1]["content"]
        transcript = content.split("Transcript: ", 1)[1]
        self.asked.append(transcript)
        if self.mode == "stall":
            await asyncio.Event().wait()
        answer = MODEL_ANSWERS.get(transcript)
        if self.mode == "error" or answer is None:
            return httpx.Response(500, json={"error": "model crashed"})
        message = {"role": "assistant", **answer}
        return httpx.Response(200, json={"choices": [{"message": message}]})


@dataclass
class Heard:
    played: list[str]
    states: dict[str, str]
    log: list[dict[str, Any]]
    stt: FakeSpeechToText
    model: FakeModel
    ha_closed: bool


Hear = Callable[..., Awaitable[Heard]]


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """The repository's octavia.toml, so the wake threshold is production's."""
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "a-token")
    monkeypatch.setenv("no_proxy", "*")
    return dataclasses.replace(load(ROOT / "octavia.toml"), log_dir=tmp_path / "log")


def read_log(log_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in sorted(log_dir.glob("requests-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


@pytest.fixture
def hear(config: Config) -> Hear:
    async def play_clip(
        clip: str,
        before: dict[str, str],
        *,
        stt: SttMode = "ok",
        model: ModelMode = "ok",
    ) -> Heard:
        # A short limit only for the side that stalls: the other must not run out
        # of time on a busy machine.
        short, normal = 0.1, 2.0
        speech = FakeSpeechToText(clip, stt)
        fake_model = FakeModel(model)
        lights = FakeLights(dict(before))
        player = FakePlayer()
        interpreter = Interpreter(
            LLM_URL,
            config.model,
            transport=httpx.MockTransport(fake_model.handle),
            timeout_s=short if model == "stall" else normal,
        )
        async with serve(speech.handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            if stt == "down":
                server.close()
                await server.wait_closed()
            transcriber = Transcriber(
                f"ws://127.0.0.1:{port}/",
                timeout_s=short if stt == "stall" else normal,
            )
            outside = Outside(ClipAudio(clip), player, transcriber, interpreter, lights)
            try:
                async with asyncio.timeout(10):  # a hang fails here, not in 60 s
                    await run(config, outside)
            finally:
                await interpreter.aclose()
        return Heard(
            player.played,
            lights.states,
            read_log(config.log_dir),
            speech,
            fake_model,
            lights.closed,
        )

    return play_clip


# AC-1


async def test_turn_on_the_living_room_turns_its_4_lights_on_and_plays_success(
    hear: Hear,
) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]


async def test_turn_off_the_living_room_turns_its_4_lights_off_and_plays_success(
    hear: Hear,
) -> None:
    heard = await hear("turn_off", states(living_room="on", kitchen="on", porch="on"))

    assert heard.states == states(living_room="off", kitchen="on", porch="on")
    assert heard.played == ["success"]


async def test_one_request_writes_one_log_line_with_its_transcript_and_outcome(
    hear: Hear,
) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"))

    assert [
        (line["addressed"], line["transcript"], line["outcome"], line["intents"])
        for line in heard.log
    ] == [
        (
            True,
            "Octavia, turn on the living room.",
            "SUCCESS",
            [{"areas": ["living_room"], "state": "on"}],
        )
    ]


async def test_when_the_clip_ends_home_assistant_is_closed(hear: Hear) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"))

    assert heard.ha_closed


# AC-2: the wake word anywhere; words before it count.


@pytest.mark.parametrize(
    "clip",
    [
        "name_first",  # "Octavia turn on the living room"
        "name_then_pause",  # "Octavia… turn on the living room"
        "name_last",  # "Turn on the living room, Octavia"
        "name_middle",  # "Could you, Octavia, turn on the living room lights"
    ],
)
async def test_the_wake_word_in_any_position_turns_the_living_room_on(
    hear: Hear, clip: str
) -> None:
    heard = await hear(clip, states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]


async def test_words_said_before_the_wake_word_reach_speech_to_text(
    hear: Hear,
) -> None:
    heard = await hear("name_last", states(living_room="off", kitchen="off"))

    assert heard.stt.sent == ["Turn on the living room, Octavia."]


# AC-6


async def test_a_name_then_4_seconds_quiet_then_the_request_works_as_ac1(
    hear: Hear,
) -> None:
    heard = await hear("name_then_long_pause", states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]


async def test_a_bare_name_then_silence_says_didnt_catch_and_a_request_after_the_wait_does_nothing(
    hear: Hear,
) -> None:
    # "Octavia." then 7 s of silence, then "Turn on the living room." with no name.
    heard = await hear("name_then_silence", states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["didnt_catch"]


async def test_a_name_then_a_request_that_says_the_name_again_is_done_once(
    hear: Hear,
) -> None:
    # "Octavia." then 1 s quiet, then "Octavia, turn on the living room.": the
    # second name wakes the detector too, but the request gets one reply.
    heard = await hear(
        "name_then_named_request", states(living_room="off", kitchen="off")
    )

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]
    assert [line["transcript"] for line in heard.log] == [
        "Octavia. Octavia, turn on the living room."
    ]
    # The bare name, then it with the request; the request alone never.
    assert heard.stt.sent == ["Octavia.", "Octavia. Octavia, turn on the living room."]


async def test_a_name_then_a_request_with_the_name_last_is_done_once(
    hear: Hear,
) -> None:
    # "Octavia." then about 2 s quiet, then "Turn on the living room, Octavia.":
    # the detector hears that name while it is spoken. Heard on a quiet frame
    # after the last word instead, see test_a_name_heard_after_the_last_word_*
    # and the handler's name_after_the_last_word_ends_on_it.
    heard = await hear(
        "name_then_request_named_last", states(living_room="off", kitchen="off")
    )

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]
    assert heard.stt.sent == ["Octavia.", "Octavia. Turn on the living room, Octavia."]


async def test_a_name_then_the_name_again_then_a_request_says_didnt_catch_then_does_it(
    hear: Hear,
) -> None:
    # "Octavia.", 1 s, "Octavia.", 1 s, "Turn on the living room." (owner, 2026-12-13)
    heard = await hear(
        "name_twice_then_request", states(living_room="off", kitchen="off")
    )

    assert heard.played == ["didnt_catch", "success"]
    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.stt.sent == [
        "Octavia.",
        "Octavia. Octavia.",
        "Octavia.",
        "Octavia. Turn on the living room.",
    ]


async def test_a_garbled_request_says_didnt_catch_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear("garbled", states(living_room="off", kitchen="on"))

    assert heard.states == states(living_room="off", kitchen="on")
    assert heard.played == ["didnt_catch"]
    assert heard.model.asked == ["Octavia, turn on the mmhm."]


async def test_talk_about_octavia_gets_no_reply_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear("talk_about", states(living_room="on", kitchen="off"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == []
    # It woke, was addressed by name, and the model called it talk.
    assert [
        (line["addressed"], line["transcript"], line["outcome"]) for line in heard.log
    ] == [(True, "Did Octavia turn the lights off?", None)]


async def test_a_name_that_only_sounds_like_octavia_gets_no_reply_and_is_logged_as_rejected(
    hear: Hear,
) -> None:
    heard = await hear("sounds_like", states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == []
    assert [(line["addressed"], line["transcript"]) for line in heard.log] == [
        (False, None)
    ]


# AC-21: speech to text or the model fails, or takes too long.


async def test_speech_to_text_reporting_an_error_says_couldnt_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"), stt="error")

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["couldnt"]


async def test_speech_to_text_crashed_says_couldnt_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"), stt="down")

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["couldnt"]


async def test_speech_to_text_too_slow_says_couldnt_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear("turn_on", states(living_room="off", kitchen="off"), stt="stall")

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["couldnt"]


async def test_a_request_only_the_model_understands_switches_when_the_model_answers(
    hear: Hear,
) -> None:
    heard = await hear("switch_on", states(living_room="off", kitchen="off"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success"]
    assert heard.model.asked == ["Octavia, switch on the living room."]


async def test_the_model_crashing_says_couldnt_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear(
        "switch_on", states(living_room="off", kitchen="off"), model="error"
    )

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["couldnt"]
    assert heard.model.asked == ["Octavia, switch on the living room."]


async def test_the_model_too_slow_says_couldnt_and_changes_nothing(
    hear: Hear,
) -> None:
    heard = await hear(
        "switch_on",
        states(living_room="off", kitchen="off"),
        model="stall",
    )

    assert heard.states == states(living_room="off", kitchen="off")
    assert heard.played == ["couldnt"]
    assert heard.model.asked == ["Octavia, switch on the living room."]


# AC-20: a second request while the first is handled.


async def test_a_second_request_said_while_the_first_is_handled_is_done_after_it(
    hear: Hear,
) -> None:
    heard = await hear("two_requests", states(living_room="off", kitchen="on"))

    assert heard.states == states(living_room="on", kitchen="off")
    assert heard.played == ["success", "success"]
    assert [line["intents"] for line in heard.log] == [
        [{"areas": ["living_room"], "state": "on"}],
        [{"areas": ["kitchen"], "state": "off"}],
    ]


class PacedClip(ClipAudio):
    """A clip whose clock is its own time, 80 ms a frame: what is said while
    Octavia switches or replies arrives as she does it, as in the room."""

    def __init__(
        self, clip: str, reply_at: float | None = None, echo_late_frames: int = 0
    ) -> None:
        super().__init__(clip)
        # The reply reaches the mic this many frames after the speaker plays it,
        # as through ROC both ways: its tail is heard after the player is done.
        self.late = echo_late_frames * FRAME_SAMPLES
        self.now = 0.0
        self.ended = False
        self._tick = asyncio.Condition()
        # When set, the room's audio reaches `reply_at` s only once a reply plays.
        self.reply_at = reply_at
        self.replying = asyncio.Event()
        # The speaker's sound still to reach the mic, which has no echo cancellation.
        self.echo = np.empty(0, dtype=np.int16)
        # Set once the player has finished a reply: the room waits on it, as the
        # player takes no time at all in the room's own time.
        self.reply_over = asyncio.Event()
        self.awaiting_end = False
        self.under_reply: list[bytes] = []  # each frame the mic heard a reply in

    def __call__(self) -> float:
        return self.now

    async def frames(self) -> AsyncIterator[Frame]:
        async for room in super().frames():
            if self.reply_at is not None and self.now >= self.reply_at:
                await self.replying.wait()
            if self.awaiting_end and len(self.echo) <= self.late:
                await self.reply_over.wait()
                self.reply_over.clear()
                self.awaiting_end = False
            heard = room
            if len(self.echo):
                part, self.echo = self.echo[:FRAME_SAMPLES], self.echo[FRAME_SAMPLES:]
                mixed = room.astype(np.int32)
                mixed[: len(part)] += part
                heard = np.clip(mixed, -32768, 32767).astype(np.int16)
                if part.any():
                    self.under_reply.append(heard.tobytes())
            async with self._tick:
                self.now += 0.08
                self._tick.notify_all()
            yield heard
        async with self._tick:
            self.ended = True
            self._tick.notify_all()

    async def until(self, at: float) -> None:
        """Wait until the clip reaches `at` seconds, or ends."""
        async with self._tick:
            await self._tick.wait_for(lambda: self.now >= at or self.ended)

    async def speaker_done(self) -> None:
        """Wait until the speaker has played the whole reply, or the clip ends: all
        but its late part has reached the mic."""
        async with self._tick:
            await self._tick.wait_for(lambda: len(self.echo) <= self.late or self.ended)


class PacedPlayer(FakePlayer):
    """The real Player, its sound device playing each phrase for as long as its
    WAV lasts, in the clip's time: anything that watches the player sees a reply."""

    def __init__(self, audio: PacedClip, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        self.audio = audio
        self.replies: list[tuple[float, float]] = []  # clip seconds each played
        self._loop = asyncio.get_running_loop()  # made in the test, on its loop
        monkeypatch.setattr("octavia.audio.sd.play", self._device_play)
        # The player and the listener tell the time by the room's own clock.
        monkeypatch.setattr("octavia.audio.monotonic", audio)
        monkeypatch.setattr("octavia.listener.monotonic", audio)

    def _device_play(self, data: Frame, samplerate: int, **_kwargs: object) -> None:
        # sounddevice blocks its thread until the sound ends.
        sound = data[:, 0].astype(np.float64)
        at = np.arange(0, len(sound), samplerate / 16_000)
        echo = np.interp(at, np.arange(len(sound)), sound).astype(np.int16)
        asyncio.run_coroutine_threadsafe(self._sound(echo), self._loop).result(5)

    async def _sound(self, echo: Frame) -> None:
        if self.audio.reply_at is not None:
            await self.audio.until(self.audio.reply_at)  # a fast handler waits for it
        start = self.audio.now
        self.audio.echo = np.concatenate([np.zeros(self.audio.late, np.int16), echo])
        self.audio.awaiting_end = True
        self.audio.replying.set()
        await self.audio.speaker_done()
        self.replies.append((start, self.audio.now))

    async def play(self, wav: Path) -> None:
        await Player.play(self, wav)
        self.audio.reply_over.set()
        await super().play(wav)


@dataclass
class SlowLights(FakeLights):
    """The first switch takes until `done_at` seconds into the clip."""

    audio: PacedClip | None = None
    done_at: float = 0.0

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        if self.audio is not None:
            await self.audio.until(self.done_at)
            self.audio = None
        return await super().switch(entity_ids, state)


async def test_a_name_said_while_the_first_request_is_still_switching_is_not_dropped(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "Octavia, turn on the living room." ends at 3.0 s; "Octavia, turn off the
    # kitchen." is said at 4.2-5.9 s, while the first is still switching (to
    # 6.0 s).
    audio = PacedClip("two_requests")
    player = PacedPlayer(audio, monkeypatch)
    lights = SlowLights(
        states(living_room="off", kitchen="on"), audio=audio, done_at=6.0
    )
    model = FakeModel("ok")
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(model.handle)
    )
    speech = FakeSpeechToText("two_requests", "ok")
    async with serve(speech.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        outside = Outside(
            audio, player, Transcriber(f"ws://127.0.0.1:{port}/"), interpreter, lights
        )
        try:
            async with asyncio.timeout(
                5
            ):  # a listener that stops while switching hangs
                await run(config, outside)
        finally:
            await interpreter.aclose()

    assert lights.states == states(living_room="on", kitchen="off")
    assert player.played == ["success", "success"]
    assert speech.sent == [
        "Octavia, turn on the living room.",
        "Octavia, turn off the kitchen.",
    ]
    assert audio.under_reply, "the mic heard no reply: the next line proves nothing"
    assert reply_heard_by_stt(audio, speech) == []


# Shutting down


@pytest.mark.parametrize(
    ("sig", "default"),
    [
        (signal.SIGTERM, signal.SIG_DFL),
        (signal.SIGINT, signal.default_int_handler),
    ],
)
async def test_a_stop_signal_ends_it_cleanly_and_closes_home_assistant(
    config: Config, sig: signal.Signals, default: object
) -> None:
    audio = ClipAudio("turn_on", endless=True)
    player = FakePlayer()
    lights = FakeLights(states(living_room="off", kitchen="off"))
    model = FakeModel("ok")
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(model.handle)
    )
    speech = FakeSpeechToText("turn_on", "ok")
    async with serve(speech.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        outside = Outside(
            audio, player, Transcriber(f"ws://127.0.0.1:{port}/"), interpreter, lights
        )
        running = asyncio.create_task(run(config, outside))
        try:
            replied = asyncio.create_task(player.replied.wait())
            await asyncio.wait(
                {replied, running}, timeout=5, return_when="FIRST_COMPLETED"
            )
            replied.cancel()
            assert not running.done(), "it stopped before it was told to"
            assert player.played == ["success"]
            # Only once it is caught: the default would end the test run itself.
            assert signal.getsignal(sig) is not default
            os.kill(os.getpid(), sig)
            async with asyncio.timeout(5):
                await running
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            await interpreter.aclose()

    assert lights.closed
    assert signal.getsignal(sig) is default


async def test_cancelled_from_outside_it_passes_the_cancel_on_and_closes_home_assistant(
    config: Config,
) -> None:
    audio = ClipAudio("turn_on", endless=True)
    lights = FakeLights(states(living_room="off", kitchen="off"))
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    outside = Outside(
        audio, FakePlayer(), Transcriber("ws://127.0.0.1:9/"), interpreter, lights
    )
    running = asyncio.create_task(run(config, outside))
    try:
        await asyncio.wait_for(audio.started.wait(), 5)
        running.cancel()
        results = await asyncio.gather(running, return_exceptions=True)
    finally:
        await interpreter.aclose()

    assert isinstance(results[0], asyncio.CancelledError)
    assert lights.closed


@dataclass
class StuckLights(FakeLights):
    """Home Assistant that never answers the first connection attempt."""

    connecting: asyncio.Event = field(default_factory=asyncio.Event)

    async def connect(self) -> None:
        self.connecting.set()
        await asyncio.Event().wait()


@pytest.mark.parametrize(
    ("sig", "default"),
    [
        (signal.SIGTERM, signal.SIG_DFL),
        (signal.SIGINT, signal.default_int_handler),
    ],
)
async def test_a_stop_signal_while_connecting_to_home_assistant_ends_it_cleanly(
    config: Config, sig: signal.Signals, default: object
) -> None:
    lights = StuckLights(states(living_room="off", kitchen="off"))
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    outside = Outside(
        ClipAudio("turn_on", endless=True),
        FakePlayer(),
        Transcriber("ws://127.0.0.1:9/"),
        interpreter,
        lights,
    )
    running = asyncio.create_task(run(config, outside))
    try:
        await asyncio.wait_for(lights.connecting.wait(), 5)
        # Only once it is caught: the default would end the test run itself.
        assert signal.getsignal(sig) is not default
        os.kill(os.getpid(), sig)
        async with asyncio.timeout(5):
            await running
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await interpreter.aclose()

    assert lights.closed
    assert signal.getsignal(sig) is default


async def test_cancelled_while_connecting_to_home_assistant_it_still_closes_it(
    config: Config,
) -> None:
    lights = StuckLights(states(living_room="off", kitchen="off"))
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    outside = Outside(
        ClipAudio("turn_on", endless=True),
        FakePlayer(),
        Transcriber("ws://127.0.0.1:9/"),
        interpreter,
        lights,
    )
    running = asyncio.create_task(run(config, outside))
    try:
        await asyncio.wait_for(lights.connecting.wait(), 5)
        running.cancel()
        results = await asyncio.gather(running, return_exceptions=True)
    finally:
        await interpreter.aclose()

    assert isinstance(results[0], asyncio.CancelledError)
    assert lights.closed


class SlowToStopPlayer(FakePlayer):
    """A reply that, once stopped, takes until `release` to let go of the speaker."""

    def __init__(self, done: list[str]) -> None:
        super().__init__()
        self.done = done
        self.stopping = asyncio.Event()
        self.release = asyncio.Event()

    async def play(self, wav: Path) -> None:
        await super().play(wav)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.stopping.set()
            await self.release.wait()
            self.done.append("speaker let go")
            raise


@dataclass
class ClosingLights(FakeLights):
    done: list[str] = field(default_factory=list)

    async def aclose(self) -> None:
        await super().aclose()
        self.done.append("Home Assistant closed")


async def test_a_second_stop_signal_still_lets_the_reply_stop_before_home_assistant_closes(
    config: Config,
) -> None:
    lights = ClosingLights(states(living_room="off", kitchen="off"))
    player = SlowToStopPlayer(lights.done)
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    speech = FakeSpeechToText("turn_on", "ok")
    async with serve(speech.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        outside = Outside(
            ClipAudio("turn_on", endless=True),
            player,
            Transcriber(f"ws://127.0.0.1:{port}/"),
            interpreter,
            lights,
        )
        running = asyncio.create_task(run(config, outside))
        try:
            await asyncio.wait_for(player.replied.wait(), 5)
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(player.stopping.wait(), 5)
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(20):  # loop turns, not time: the second signal is handled
                await asyncio.sleep(0)
            player.release.set()
            async with asyncio.timeout(5):
                await running
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            await interpreter.aclose()

    assert lights.done == ["speaker let go", "Home Assistant closed"]


async def run_once(
    config: Config, audio: ClipAudio, speech: FakeSpeechToText, outside: "FakeOutside"
) -> None:
    """`run` over `audio` to its end, with speech to text on localhost."""
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    async with serve(speech.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        try:
            async with asyncio.timeout(5):
                await run(
                    config,
                    Outside(
                        audio,
                        outside.player,
                        Transcriber(f"ws://127.0.0.1:{port}/"),
                        interpreter,
                        outside.lights,
                    ),
                )
        finally:
            await interpreter.aclose()


@dataclass
class FakeOutside:
    player: FakePlayer
    lights: FakeLights


async def test_the_lights_with_no_room_named_are_the_speakers_room_from_the_config(
    config: Config,
) -> None:
    # The speaker is in the kitchen in this config, not the repository's living room.
    kitchen = dataclasses.replace(config, speaker_area_id="kitchen")
    speech = FakeSpeechToText(
        "turn_off", "ok", said={0: "Octavia, turn off the lights in here."}
    )
    outside = FakeOutside(
        FakePlayer(), FakeLights(states(living_room="on", kitchen="on"))
    )

    await run_once(kitchen, ClipAudio("turn_off"), speech, outside)

    assert outside.lights.states == states(living_room="on", kitchen="off")
    assert outside.player.played == ["success"]


@pytest.mark.parametrize(
    ("threshold", "woken"), [(0.97, True), (0.99, False)], ids=["below", "above"]
)
async def test_the_wake_threshold_comes_from_the_config(
    config: Config, threshold: float, *, woken: bool
) -> None:
    # The clip's "Octavia" scores 0.980 at most: it wakes at 0.97, not at 0.99,
    # so no one fixed threshold passes both.
    speech = FakeSpeechToText("name_then_pause", "ok")
    outside = FakeOutside(
        FakePlayer(), FakeLights(states(living_room="off", kitchen="off"))
    )

    await run_once(
        dataclasses.replace(config, wake_threshold=threshold),
        ClipAudio("name_then_pause"),
        speech,
        outside,
    )

    lit = "on" if woken else "off"
    assert outside.lights.states == states(living_room=lit, kitchen="off")
    assert speech.sent == (
        ["Octavia.", "Octavia. Turn on the living room."] if woken else []
    )


def reply_heard_by_stt(audio: PacedClip, speech: FakeSpeechToText) -> list[int]:
    """Which requests sent speech to text any frame the mic heard a reply in."""
    return [
        n
        for n, sent in enumerate(speech.audio)
        if any(frame in sent for frame in audio.under_reply)
    ]


async def test_a_name_said_over_a_reply_is_dropped_and_logged_as_rejected(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first reply (success.wav, 0.32 s) plays from about 4.5 s, over the second
    # "Octavia" (detector hits on frames read from 4.72 to 5.2 s, each within 6
    # frames of the last, so one name): that audio, the reply and its 300 ms tail
    # are dropped (AC-20; owner, 2026-12-13), and what follows has no name in it.
    audio = PacedClip("two_requests", reply_at=4.5)
    speech = FakeSpeechToText("two_requests", "ok")
    player = PacedPlayer(audio, monkeypatch)
    outside = FakeOutside(player, FakeLights(states(living_room="off", kitchen="on")))

    await run_once(config, audio, speech, outside)

    assert outside.lights.states == states(living_room="on", kitchen="on")
    assert outside.player.played == ["success"]
    assert speech.sent[0] == "Octavia, turn on the living room."
    assert audio.under_reply, "the mic heard no reply: the next line proves nothing"
    assert reply_heard_by_stt(audio, speech) == []
    # Nor any frame said before the reply: the second request from 4.16 s to it.
    first, last = -(-66_619 // FRAME_SAMPLES), round(player.replies[0][0] / 0.08)
    before_reply = [
        audio.samples[n * FRAME_SAMPLES : (n + 1) * FRAME_SAMPLES].tobytes()
        for n in range(first, last)
    ]
    assert len(before_reply) >= 3
    assert [f for f in before_reply if any(f in sent for sent in speech.audio)] == []
    assert [
        (line["addressed"], line["transcript"], line["outcome"])
        for line in read_log(config.log_dir)
    ] == [
        (True, "Octavia, turn on the living room.", "SUCCESS"),
        (False, None, None),
    ]


async def test_a_name_said_after_a_reply_ends_is_done_without_the_reply(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The living room is already on, so the first reply is spoken: "already on",
    # 1.6 s. The room's audio waits at 4.2 s for it, so it ends just before
    # the second "Octavia" at 5.88 s: the pre-roll would reach back into it.
    audio = PacedClip("two_requests_apart", reply_at=4.2)
    speech = FakeSpeechToText("two_requests_apart", "ok")
    player = PacedPlayer(audio, monkeypatch)
    outside = FakeOutside(player, FakeLights(states(living_room="on", kitchen="on")))

    # No echo tail: the reply ends too near the name for one (see the next test).
    await run_once(dataclasses.replace(config, echo_tail_ms=0), audio, speech, outside)

    assert 5.88 - 0.56 < player.replies[0][1] < 5.88  # what this test needs
    assert outside.lights.states == states(living_room="on", kitchen="off")
    assert outside.player.played == ["already_on", "success"]
    assert speech.sent == [
        "Octavia, turn on the living room.",
        "Octavia, turn off the kitchen.",
    ]
    assert audio.under_reply, "the mic heard no reply: the next line proves nothing"
    assert reply_heard_by_stt(audio, speech) == []


async def test_a_reply_whose_tail_reaches_the_mic_late_does_not_reach_stt(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As above, with octavia.toml's echo_tail_ms (300) and the reply reaching the
    # mic 2 frames (160 ms) late: its last 2 frames are heard after the player is
    # done. The room waits at 3.9 s, so the reply ends over 300 ms before 5.88 s.
    assert config.echo_tail_ms == 300
    audio = PacedClip("two_requests_apart", reply_at=3.9, echo_late_frames=2)
    speech = FakeSpeechToText("two_requests_apart", "ok")
    player = PacedPlayer(audio, monkeypatch)
    outside = FakeOutside(player, FakeLights(states(living_room="on", kitchen="on")))

    await run_once(config, audio, speech, outside)

    assert player.replies[0][1] + 0.3 < 5.88  # what this test needs
    assert outside.lights.states == states(living_room="on", kitchen="off")
    assert outside.player.played == ["already_on", "success"]
    assert speech.sent == [
        "Octavia, turn on the living room.",
        "Octavia, turn off the kitchen.",
    ]
    assert audio.under_reply, "the mic heard no reply: the next line proves nothing"
    assert reply_heard_by_stt(audio, speech) == []


# --- Octavia's own sound server failing ends it, so Docker restarts it ---------


# already passing: run() lets the error out; catching it to wait or retry fails this.
async def test_a_mic_that_cannot_be_opened_ends_run_with_the_error_and_closes_home_assistant(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_sound_server(**_kwargs: object) -> None:
        raise sd.PortAudioError("Error querying device -1")

    monkeypatch.setattr("octavia.audio.sd.InputStream", no_sound_server)
    lights = FakeLights(states(living_room="off", kitchen="off"))
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    outside = Outside(
        AudioIn("octavia-mic"),
        FakePlayer(),
        Transcriber("ws://127.0.0.1:9/"),
        interpreter,
        lights,
    )
    try:
        with pytest.raises(sd.PortAudioError):
            async with asyncio.timeout(5):
                await run(config, outside)
    finally:
        await interpreter.aclose()

    assert lights.closed


# --- Alerting: the handler is given the alert main() built ---------------------


async def test_run_hands_the_outsides_alert_to_the_handler(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Handler] = []

    def handler(*args: Any, **kwargs: Any) -> Handler:
        made.append(Handler(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr("octavia.__main__.Handler", handler)
    sent: list[str] = []
    alert = sent.append
    interpreter = Interpreter(
        LLM_URL, config.model, transport=httpx.MockTransport(FakeModel("ok").handle)
    )
    outside = Outside(
        ClipAudio("turn_on"),
        FakePlayer(),
        Transcriber("ws://127.0.0.1:9/"),
        interpreter,
        FakeLights(states(living_room="off", kitchen="off")),
        alert=alert,
    )
    try:
        async with asyncio.timeout(5):
            await run(config, outside)
    finally:
        await interpreter.aclose()

    [built] = made
    assert built.alert is alert
