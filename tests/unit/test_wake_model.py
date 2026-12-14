"""The committed octavia.onnx, run through the real WakeDetector at 0.5.

The clips are copies of P7's tests/fixtures/clips/, rendered with Piper's
en_US-lessac-medium voice, which the wake model was not trained on.
"""

import wave
from pathlib import Path

import numpy as np
import pytest

from octavia.audio import FRAME_SAMPLES
from octavia.wake import WakeDetector

ROOT = Path(__file__).parents[2]
MODEL = ROOT / "assets" / "wake" / "octavia.onnx"
CLIPS = ROOT / "tests" / "fixtures" / "clips"


def samples_where_it_wakes(clip: str) -> list[int]:
    detector = WakeDetector(MODEL, 0.5)
    with wave.open(str(CLIPS / f"{clip}.wav")) as wav:
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return [
        start
        for start in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES)
        if detector.feed(audio[start : start + FRAME_SAMPLES])
    ]


# openWakeWord 0.4.0 always asks onnxruntime for CUDA first and warns on a CPU-only box.
@pytest.mark.filterwarnings("ignore:Specified provider:UserWarning")
@pytest.mark.parametrize(
    # The speech's first and last sample, from P7's tests/fixtures/clips/clips.json.
    ("clip", "speech_starts", "speech_ends"),
    [
        # "Could you, Octavia, turn on the living room lights?"
        ("name_middle", 16023, 60130),
        # "Did Octavia turn the lights off?"
        ("talk_about", 16924, 44559),
    ],
)
def test_it_wakes_on_the_name_mid_sentence_while_it_is_spoken(
    clip: str, speech_starts: int, speech_ends: int
) -> None:
    wakes = samples_where_it_wakes(clip)

    assert wakes, f"no wake in {clip}"
    assert speech_starts <= wakes[0] <= speech_ends


# already passing: the old model passes it too; it guards against a detector that
# wakes on any speech, which fails it.
@pytest.mark.filterwarnings("ignore:Specified provider:UserWarning")
def test_speech_without_the_name_does_not_wake_it() -> None:
    # "Octavia." from sample 17127, then from 48814 "Turn on the living room."
    # (P7's clips.json).
    wakes = samples_where_it_wakes("name_then_pause")

    assert wakes, "no wake on the name"
    assert wakes[0] >= 17127
    assert [start for start in wakes if start >= 48814] == []
