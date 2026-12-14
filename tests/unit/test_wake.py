from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openwakeword
import pytest

from octavia.audio import FRAME_SAMPLES, Frame
from octavia.wake import WakeDetector

MODEL_PATH = Path("/models/octavia.onnx")


def a_frame() -> Frame:
    return (np.arange(FRAME_SAMPLES, dtype=np.int16) * 3) - 2000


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
    model: SimpleNamespace,
) -> None:
    WakeDetector(MODEL_PATH, 0.5)

    assert model.loaded == [[str(MODEL_PATH)]]


def test_each_frame_goes_to_the_model_unchanged(
    model: SimpleNamespace,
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
