import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openwakeword
import pytest

from octavia.audio import FRAME_SAMPLES, Frame, Player
from octavia.wake import WakeDetector

MODEL_PATH = Path("/models/octavia.onnx")


def a_frame() -> Frame:
    return (np.arange(FRAME_SAMPLES, dtype=np.int16) * 3) - 2000


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr("octavia.audio.monotonic", fake)
    monkeypatch.setattr("octavia.wake.monotonic", fake)
    return fake


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A stand-in for openWakeWord's Model: no octavia.onnx is needed."""
    seen = SimpleNamespace(score=0.0, loaded=[], frames=[])

    class FakeModel:
        def __init__(self, wakeword_model_paths: list[str], **_kwargs: object) -> None:
            seen.loaded.append(wakeword_model_paths)

        def predict(self, frame: Frame) -> dict[str, float]:
            seen.frames.append(frame)
            return {"octavia": seen.score}

    monkeypatch.setattr("octavia.wake.Model", FakeModel)
    return seen


def test_it_loads_the_custom_model_from_the_given_path(
    model: SimpleNamespace, clock: FakeClock
) -> None:
    WakeDetector(MODEL_PATH, 0.5)

    assert model.loaded == [[str(MODEL_PATH)]]


def test_each_frame_goes_to_the_model_unchanged(
    model: SimpleNamespace, clock: FakeClock
) -> None:
    detector = WakeDetector(MODEL_PATH, 0.5)
    frame = a_frame()

    detector.feed(frame)

    assert len(model.frames) == 1
    assert model.frames[0].dtype == np.int16
    assert model.frames[0].tolist() == frame.tolist()


@pytest.mark.parametrize(
    ("score", "threshold", "heard"),
    [
        (0.65, 0.6, True),
        (0.55, 0.6, False),
        (0.45, 0.4, True),
        (0.35, 0.4, False),
        (0.99, 0.5, True),
        (0.01, 0.5, False),
    ],
)
def test_it_hears_the_name_when_the_score_is_above_the_threshold(
    model: SimpleNamespace,
    clock: FakeClock,
    score: float,
    threshold: float,
    *,
    heard: bool,
) -> None:
    detector = WakeDetector(MODEL_PATH, threshold)
    model.score = score

    assert detector.feed(a_frame()) is heard


# already passing: it guards the call into the real openWakeWord (the fake above
# accepts any keyword); it runs the pretrained hey_jarvis model on silence.
# openWakeWord 0.4.0 always asks onnxruntime for CUDA first and warns on a CPU-only box.
@pytest.mark.filterwarnings("ignore:Specified provider:UserWarning")
def test_the_real_openwakeword_model_loads_and_hears_nothing_in_silence() -> None:
    model = Path(openwakeword.__file__).parent / "resources/models/hey_jarvis_v0.1.onnx"
    detector = WakeDetector(model, 0.5)

    silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)

    assert [detector.feed(silence) for _ in range(4)] == [False] * 4


def test_a_player_that_has_never_played_does_not_hold_it_back(
    model: SimpleNamespace, clock: FakeClock
) -> None:
    clock.now = 0.1
    detector = WakeDetector(MODEL_PATH, 0.5, player=Player("octavia-speaker"))
    model.score = 0.9

    assert detector.feed(a_frame()) is True


@pytest.fixture
def phrase(tmp_path: Path) -> Path:
    path = tmp_path / "phrase.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.array([1, 2, 3], dtype=np.int16).tobytes())
    return path


@pytest.mark.anyio
async def test_it_ignores_frames_while_the_player_is_playing(
    model: SimpleNamespace,
    clock: FakeClock,
    phrase: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    player = Player("octavia-speaker")
    detector = WakeDetector(MODEL_PATH, 0.5, player=player)
    model.score = 0.9
    heard_during: list[bool] = []
    monkeypatch.setattr(
        "octavia.audio.sd.play",
        lambda *_a, **_k: heard_during.append(detector.feed(a_frame())),
    )

    await player.play(phrase)

    assert heard_during == [False]


@pytest.mark.anyio
async def test_it_keeps_ignoring_for_300_ms_after_the_player_stops_then_hears_again(
    model: SimpleNamespace,
    clock: FakeClock,
    phrase: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    player = Player("octavia-speaker")
    detector = WakeDetector(MODEL_PATH, 0.5, player=player)
    model.score = 0.9

    def play_for_two_seconds(*_args: object, **_kwargs: object) -> None:
        clock.now += 2.0

    monkeypatch.setattr("octavia.audio.sd.play", play_for_two_seconds)
    clock.now = 500.0
    await player.play(phrase)  # the sound ends at 502.0

    clock.now = 502.0
    just_after = detector.feed(a_frame())
    clock.now = 502.0 + 0.29
    almost_300_ms = detector.feed(a_frame())
    clock.now = 502.0 + 0.31
    after_300_ms = detector.feed(a_frame())

    assert (just_after, almost_300_ms, after_300_ms) == (False, False, True)
