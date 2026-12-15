#!/usr/bin/env bash
# Renders the spoken WAV clips in tests/fixtures/clips/ that drive the real wake
# model and VAD through the full pipeline (spec §6 Testing: AC-1, 2, 6, 21).
# 16 kHz mono 16-bit PCM, the mic's format. Each clip is a list of spoken parts
# and pauses; clips.json records each part's text and where its speech lies, in
# samples, for the tests' fake speech to text.
#
# Piper adds random noise to its voice, so every render differs a little, and
# whether the wake model hears a mid-sentence "Octavia" can change with it. After
# rendering again, run the pipeline tests: a clip the wake model misses fails them.
#
# The voice is downloaded into a temporary folder, and Piper runs through uvx:
# neither is added to the project.
#   scripts/render_clips.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")/.."

voice=en_US-lessac-medium
url=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium
out=${1:-tests/fixtures/clips}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -fsSL -o "$tmp/$voice.onnx" "$url/$voice.onnx"
curl -fsSL -o "$tmp/$voice.onnx.json" "$url/$voice.onnx.json"
mkdir -p "$out"

uv run python - "$tmp/$voice.onnx" "$out" <<'EOF'
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

voice, out = sys.argv[1], Path(sys.argv[2])
RATE = 16_000
LEAD_S, TAIL_S = 1.0, 1.5  # room quiet before and after
QUIET = 300  # below this |sample| is not speech, for where a part's speech lies

# name: spoken parts (str) and pauses (seconds), in order.
CLIPS: dict[str, list[str | float]] = {
    "turn_on": ["Octavia, turn on the living room."],
    "turn_off": ["Octavia, turn off the living room."],
    "name_first": ["Octavia turn on the living room."],
    "name_then_pause": ["Octavia.", 1.0, "Turn on the living room."],
    "name_last": ["Turn on the living room, Octavia."],
    "name_middle": ["Could you, Octavia, turn on the living room lights?"],
    "name_then_long_pause": ["Octavia.", 4.0, "Turn on the living room."],
    "name_then_silence": ["Octavia.", 7.0, "Turn on the living room."],
    # The request after the bare name says the name again: done once, one reply.
    "name_then_named_request": ["Octavia.", 1.0, "Octavia, turn on the living room."],
    # The bare name's follow-up holds only the name again: its request is still done.
    "name_twice_then_request": ["Octavia.", 1.0, "Octavia.", 1.0, "Turn on the living room."],
    "garbled": ["Octavia, turn on the mmhm."],
    "talk_about": ["Did Octavia turn the lights off?"],
    # A name like Octavia but not it, as from a TV: wakes the detector, fails the gate.
    "sounds_like": ["Ottavia, turn on the living room."],
    # Not a plain request, so the model is asked (AC-21).
    "switch_on": ["Octavia, switch on the living room."],
    # The second said while the first is still being handled (AC-20).
    # Far enough apart for a spoken reply to the first to end before the second.
    "two_requests_apart": [
        "Octavia, turn on the living room.",
        2.5,
        "Octavia, turn off the kitchen.",
    ],
    "two_requests": [
        "Octavia, turn on the living room.",
        1.0,
        "Octavia, turn off the kitchen.",
    ],
}


def speak(text: str) -> tuple[np.ndarray, int, int]:
    """Piper's audio for `text`, with its own quiet lead and tail, and where speech lies in it."""
    path = out / "_part.wav"
    subprocess.run(
        ["uvx", "--from", "piper-tts==1.9.1", "piper", "-m", voice, "-f", str(path), "--", text],
        check=True,
        capture_output=True,
    )
    with wave.open(str(path), "rb") as file:
        rate = file.getframerate()
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    path.unlink()
    audio = resample_poly(samples.astype(np.float64), RATE, rate)
    loud = np.flatnonzero(np.abs(audio) > QUIET)
    return audio, int(loud[0]), int(loud[-1]) + 1


manifest = {}
for name, plan in CLIPS.items():
    pieces, parts, at = [np.zeros(int(LEAD_S * RATE))], [], int(LEAD_S * RATE)
    for step in plan:
        if isinstance(step, float):
            piece = np.zeros(int(step * RATE))
        else:
            piece, start, end = speak(step)
            parts.append({"text": step, "start": at + start, "end": at + end})
        pieces.append(piece)
        at += len(piece)
    pieces.append(np.zeros(int(TAIL_S * RATE)))
    audio = np.clip(np.concatenate(pieces), -32768, 32767).astype("<i2")
    with wave.open(str(out / f"{name}.wav"), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(audio.tobytes())
    manifest[name] = parts

# "Octavia.", then "Turn on the living room, Octavia." spliced from two rendered
# clips: in this render of name_last the wake model hears the name on a quiet frame
# after the last word, which a fresh render of the whole may not do.
CUT = 44_000  # the bare name and 1 s of quiet after it
named, last = (out / "name_then_named_request.wav", out / "name_last.wav")
with wave.open(str(named), "rb") as a, wave.open(str(last), "rb") as b:
    spliced = a.readframes(CUT) + b.readframes(b.getnframes())
with wave.open(str(out / "name_then_request_named_last.wav"), "wb") as file:
    file.setnchannels(1)
    file.setsampwidth(2)
    file.setframerate(RATE)
    file.writeframes(spliced)
manifest["name_then_request_named_last"] = manifest["name_then_named_request"][:1] + [
    part | {"start": part["start"] + CUT, "end": part["end"] + CUT}
    for part in manifest["name_last"]
]

(out / "clips.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"rendered {len(manifest)} clips into {out}/")
EOF
