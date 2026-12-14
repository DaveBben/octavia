"""The committed octavia.onnx, run through the real WakeDetector at 0.5.

The clips are tests/fixtures/clips/, rendered with Piper's en_US-lessac-medium
voice, which the wake model was not trained on.
"""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from octavia.__main__ import WAKE_MODEL
from octavia.audio import FRAME_SAMPLES
from octavia.wake import WakeDetector

CLIPS = Path(__file__).parents[1] / "fixtures" / "clips"
# Each clip's parts: what is said, and its first and last sample.
SAID = json.loads((CLIPS / "clips.json").read_text())


def samples_where_it_wakes(clip: str) -> list[int]:
    detector = WakeDetector(WAKE_MODEL, 0.5)
    with wave.open(str(CLIPS / f"{clip}.wav")) as wav:
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return [
        start
        for start in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES)
        if detector.feed(audio[start : start + FRAME_SAMPLES])
    ]


# openWakeWord 0.4.0 always asks onnxruntime for CUDA first and warns on a CPU-only box.
@pytest.mark.filterwarnings("ignore:Specified provider:UserWarning")
# "Could you, Octavia, turn on the living room lights?"; "Did Octavia turn the lights off?"
@pytest.mark.parametrize("clip", ["name_middle", "talk_about"])
def test_it_wakes_on_the_name_mid_sentence_before_the_sentence_ends(
    clip: str,
) -> None:
    # clips.json gives each sentence's span, not the name's: a wake on a later
    # word would pass too.
    [sentence] = SAID[clip]
    wakes = samples_where_it_wakes(clip)

    assert wakes, f"no wake in {clip}"
    assert sentence["start"] <= wakes[0] <= sentence["end"]


# already passing: the old model passes it too; it guards against a detector that
# wakes on any speech, which fails it.
@pytest.mark.filterwarnings("ignore:Specified provider:UserWarning")
def test_speech_without_the_name_does_not_wake_it() -> None:
    # "Octavia.", then "Turn on the living room."
    name, request = SAID["name_then_pause"]
    wakes = samples_where_it_wakes("name_then_pause")

    assert wakes, "no wake on the name"
    assert wakes[0] >= name["start"]
    assert [start for start in wakes if start >= request["start"]] == []
