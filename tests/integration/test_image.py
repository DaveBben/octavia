"""The Docker image (spec §6 Deployment, D6): built from the repository's Dockerfile.

Opt-in, since a build fetches several GB of wheels: OCTAVIA_IMAGE_TEST=1 uv run
pytest tests/integration/test_image.py. Needs a running Docker daemon.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TAG = "octavia:test"

# What the running process loads, asked of the image with no network, so a model
# that is fetched on first use fails here instead of in the home (AC-16).
PROBE = """
import json
from octavia.__main__ import WAKE_MODEL
from octavia.phrases import Phrase, wav
from octavia.wake import WakeDetector
from silero_vad import load_silero_vad
import sounddevice

WakeDetector(WAKE_MODEL, 0.5)
load_silero_vad(onnx=True)
print(json.dumps({
    "wake_model": WAKE_MODEL.is_file(),
    "phrases": sorted(p.value for p in Phrase if wav(p).is_file()),
}))
"""

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        os.getenv("OCTAVIA_IMAGE_TEST") != "1",
        reason="builds the image; set OCTAVIA_IMAGE_TEST=1 to run",
    ),
]


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("docker")
    assert exe, "docker is not on PATH"
    return subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [exe, *args], capture_output=True, text=True, check=False
    )


def test_the_image_finds_its_assets_and_models_with_no_network() -> None:
    built = docker("build", "-t", TAG, str(ROOT))
    assert built.returncode == 0, built.stderr[-3000:]

    ran = docker("run", "--rm", "--network", "none", TAG, "python", "-c", PROBE)

    assert ran.returncode == 0, ran.stderr[-3000:]
    assert json.loads(ran.stdout.strip().splitlines()[-1]) == {
        "wake_model": True,
        "phrases": [
            "already_off",
            "already_on",
            "cant_reach_ha",
            "couldnt",
            "didnt_catch",
            "some_lights",
            "success",
        ],
    }
