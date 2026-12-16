"""The Docker image (spec §6 Deployment, D6): built from the repository's Dockerfile.

Opt-in, since a build fetches several GB of wheels: OCTAVIA_IMAGE_TEST=1 uv run
pytest tests/integration/test_image.py. Needs a running Docker daemon.

Each command is a literal list run by /usr/bin/env, so nothing in it is input.
"""

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PULSE = ROOT / "tests" / "fixtures" / "pulse"

# What the running process loads, asked of the image with no network, so a model
# that is fetched on first use fails here instead of in the home (AC-16).
OFFLINE_PROBE = """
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

# Octavia's own AudioIn and Player, by octavia.toml's device names: plays the
# success phrase to octavia-speaker while reading octavia-mic, and prints the
# loudest sample heard and the loudest in the WAV.
DEVICE_PROBE = """
import asyncio, json, wave
import numpy as np
from octavia.audio import AudioIn, Player
from octavia.phrases import Phrase, wav

async def main():
    heard, listening, after = [], asyncio.Event(), []
    async def hear():
        async for frame in AudioIn("octavia-mic").frames():
            heard.append(int(np.abs(frame.astype(np.int32)).max()))
            listening.set()
            if after and len(heard) >= after[0]:
                return
    hearing = asyncio.create_task(hear())
    # A mic that will not open ends `hearing` with its error, not a wait forever.
    await asyncio.wait({hearing, asyncio.create_task(listening.wait())}, return_when=asyncio.FIRST_COMPLETED)
    if hearing.done():
        hearing.result()
    await Player("octavia-speaker").play(wav(Phrase.SUCCESS))
    after.append(len(heard) + 12)  # about a second more of the mic's own audio
    await hearing
    with wave.open(str(wav(Phrase.SUCCESS))) as w:
        played = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    print(json.dumps({"heard": max(heard), "played": int(np.abs(played.astype(np.int32)).max())}))

asyncio.run(main())
"""

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        os.getenv("OCTAVIA_IMAGE_TEST") != "1",
        reason="builds the image; set OCTAVIA_IMAGE_TEST=1 to run",
    ),
]


def last_json(ran: subprocess.CompletedProcess[str]) -> object:
    assert ran.returncode == 0, ran.stderr[-3000:]
    return json.loads(ran.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def image() -> None:
    built = subprocess.run(
        ["/usr/bin/env", "docker", "build", "-t", "octavia:test", "."],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr[-3000:]


@pytest.fixture
def pulse_server() -> Iterator[None]:
    """A PulseAudio server on a unix socket in the volume octavia-test-pulse."""
    # The last line waits on the socket itself, inside the server's container.
    started = subprocess.run(
        [
            "/usr/bin/env",
            "sh",
            "-ec",
            """
            docker build -t octavia-test-pulse .
            docker rm -f octavia-test-pulse
            docker volume rm -f octavia-test-pulse
            docker run -d --rm --name octavia-test-pulse \
                --mount type=volume,src=octavia-test-pulse,dst=/shared octavia-test-pulse
            docker exec octavia-test-pulse sh -c 'until [ -S /shared/native ]; do sleep 0.1; done'
            """,
        ],
        cwd=PULSE,
        capture_output=True,
        text=True,
        check=False,
    )
    assert started.returncode == 0, started.stderr[-3000:]
    yield
    subprocess.run(
        ["/usr/bin/env", "docker", "rm", "-f", "octavia-test-pulse"],
        capture_output=True,
        check=False,
    )


@pytest.mark.usefixtures("image")
def test_the_image_finds_its_assets_and_models_with_no_network() -> None:
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "octavia:test",
            "python",
            "-",
        ],
        input=OFFLINE_PROBE,
        capture_output=True,
        text=True,
        check=False,
    )

    assert last_json(ran) == {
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


@pytest.mark.usefixtures("image", "pulse_server")
def test_the_named_mic_and_speaker_reach_pulseaudio_through_its_socket() -> None:
    # As compose.yaml runs it: the host user, and the socket at /run/pulse/native.
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "docker",
            "run",
            "--rm",
            "-i",
            "--user",
            "1000:1000",
            "--env",
            "PULSE_SERVER=unix:/run/pulse/native",
            "--mount",
            "type=volume,src=octavia-test-pulse,dst=/run/pulse",
            "octavia:test",
            "python",
            "-",
        ],
        input=DEVICE_PROBE,
        capture_output=True,
        text=True,
        check=False,
    )

    levels = last_json(ran)
    assert isinstance(levels, dict)
    # The defaults are silent, so only the named pair carries the phrase back.
    assert levels["heard"] >= levels["played"] // 2, levels
