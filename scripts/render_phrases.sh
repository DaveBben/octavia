#!/usr/bin/env bash
# Renders the reply WAVs in assets/phrases/ (rollout step 2): the spoken phrases
# with Piper, and the success chime with numpy. 22.05 kHz mono 16-bit PCM, which
# audio.Player plays as it is.
#
# The voice is downloaded into a temporary folder, and Piper runs through uvx:
# neither is added to the project.
#   scripts/render_phrases.sh
set -euo pipefail
cd "$(dirname "$0")/.."

voice=en_US-lessac-medium
url=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium
out=assets/phrases
tmp=$(mktemp -d)

curl -fsSL -o "$tmp/$voice.onnx" "$url/$voice.onnx"
curl -fsSL -o "$tmp/$voice.onnx.json" "$url/$voice.onnx.json"
mkdir -p "$out"

say() {
  uvx --from piper-tts==1.9.1 piper -m "$tmp/$voice.onnx" -f "$out/$1.wav" -- "$2"
}

# The story's texts, word for word.
say didnt_catch "Sorry, I didn't catch that"
say couldnt "Sorry, I couldn't do that"
say some_lights "Some lights didn't respond"
say cant_reach_ha "I can't seem to reach Home Assistant right now"
say already_on "Already on, babe"
say already_off "Already off, babe"

# A short rising two-note chime, not speech.
uv run python - "$out/success.wav" <<'EOF'
import sys
import wave

import numpy as np

rate = 22_050


def note(hz: float, seconds: float) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return np.sin(2 * np.pi * hz * t) * np.exp(-t * 9)


chime = np.concatenate([note(880.0, 0.12), note(1318.5, 0.2)])
samples = (chime * 0.4 * 32767).astype("<i2")
with wave.open(sys.argv[1], "wb") as file:
    file.setnchannels(1)
    file.setsampwidth(2)
    file.setframerate(rate)
    file.writeframes(samples.tobytes())
EOF

echo "rendered $(ls "$out" | wc -l | tr -d ' ') phrases into $out/"
