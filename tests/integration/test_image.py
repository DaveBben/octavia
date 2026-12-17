"""The Docker image and compose.yaml (spec §6 Deployment, D6).

Opt-in, since a build fetches several GB of wheels: OCTAVIA_IMAGE_TEST=1 uv run
pytest tests/integration/test_image.py. Needs a running Docker daemon.

Each command is a literal shell script, with its values in the environment, so
nothing in a command is input. Names carry a per-run suffix, so two runs at once
do not share an image, container or volume.
"""

import json
import os
import subprocess
import tomllib
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PULSE = ROOT / "tests" / "fixtures" / "pulse"

# What the running process loads, asked of the image with no network, so a model
# that is fetched on first use fails here instead of in the home (AC-16).
OFFLINE_PROBE = """
import json, os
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
    # onnxruntime's own switch for its telemetry uploader.
    "ort_telemetry_off": os.environ.get("ORT_DISABLE_TELEMETRY") == "1",
}))
"""

# Octavia's own AudioIn and Player, by octavia.toml's device names. Prints the
# loudest sample octavia-mic heard before anything was played, the loudest from
# the start of the success phrase on octavia-speaker to about a second after it,
# and the loudest in the phrase's WAV.
DEVICE_PROBE = """
import asyncio, json, tomllib, wave
import numpy as np
from octavia.audio import AudioIn, Player
from octavia.phrases import Phrase, wav

config = tomllib.loads(open("/app/octavia.toml").read())
BEFORE, AFTER = 6, 12  # frames of the mic's own audio

def peak(samples):
    return int(np.abs(samples.astype(np.int32)).max())

async def main():
    heard, enough = [], asyncio.Event()
    stop_at = []
    async def hear():
        async for frame in AudioIn(config["audio_source"]).frames():
            heard.append(peak(frame))
            if len(heard) == BEFORE or (stop_at and len(heard) >= stop_at[0]):
                enough.set()
            if stop_at and len(heard) >= stop_at[0]:
                return
    hearing = asyncio.create_task(hear())
    async def until_enough():
        # A mic that will not open ends `hearing` with its error, not a wait forever.
        waiting = asyncio.create_task(enough.wait())
        await asyncio.wait({hearing, waiting}, return_when=asyncio.FIRST_COMPLETED)
        if hearing.done() and not enough.is_set():
            hearing.result()
        enough.clear()
    await until_enough()
    room = max(heard)
    started = len(heard)
    await Player(config["audio_sink"]).play(wav(Phrase.SUCCESS))
    stop_at.append(len(heard) + AFTER)
    await hearing
    with wave.open(str(wav(Phrase.SUCCESS))) as w:
        played = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    print(json.dumps({"room": room, "heard": max(heard[started:]), "played": peak(played)}))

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


def last_json(ran: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert ran.returncode == 0, ran.stderr[-3000:]
    result: dict[str, Any] = json.loads(ran.stdout.strip().splitlines()[-1])
    return result


def mount(service: dict[str, Any], source: str) -> dict[str, Any]:
    """How compose.yaml mounts the host path `source` in the container."""
    mounts = [v for v in service["volumes"] if v["source"] == source]
    assert len(mounts) == 1, service["volumes"]
    found: dict[str, Any] = mounts[0]
    return found


def target(service: dict[str, Any], source: str) -> str:
    return str(mount(service, source)["target"])


@pytest.fixture(scope="module")
def service() -> dict[str, Any]:
    """compose.yaml's octavia service, as docker compose reads it.

    --no-env-resolution: it names env_file without reading /opt/octavia/.env,
    which is only on the box.
    """
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "sh",
            "-ec",
            "docker compose config --no-interpolate --no-env-resolution --format json",
        ],
        cwd=ROOT,
        # compose resolves ./octavia.toml from PWD, which may be a symlinked path.
        env={**os.environ, "PWD": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-3000:]
    octavia: dict[str, Any] = json.loads(ran.stdout)["services"]["octavia"]
    return octavia


@pytest.fixture(scope="module")
def env(service: dict[str, Any]) -> Iterator[dict[str, str]]:
    """The values each command reads, with the image built as IMAGE."""
    run = uuid.uuid4().hex[:8]
    values = {
        **os.environ,
        "IMAGE": f"octavia-test-{run}",
        "PULSE": f"octavia-test-pulse-{run}",
        "AS_USER": service["user"],
        "PULSE_SERVER": service["environment"]["PULSE_SERVER"],
        "SOCKET_DIR": target(service, "/run/user/1000/pulse"),
        "TOML": str(ROOT / "octavia.toml"),
        "TOML_TARGET": target(service, str(ROOT / "octavia.toml")),
    }
    built = subprocess.run(
        ["/usr/bin/env", "sh", "-ec", 'docker build -t "$IMAGE" .'],
        cwd=ROOT,
        env=values,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr[-3000:]
    yield values
    subprocess.run(
        ["/usr/bin/env", "sh", "-c", 'docker image rm -f "$IMAGE"'],
        env=values,
        capture_output=True,
        check=False,
    )


@pytest.fixture
def pulse_server(env: dict[str, str]) -> Iterator[None]:
    """A PulseAudio server on a unix socket in the volume named PULSE."""
    # The last line waits on the socket itself, inside the server's container,
    # and gives up after 300 looks, so a server that never makes it fails.
    try:
        started = subprocess.run(
            [
                "/usr/bin/env",
                "sh",
                "-ec",
                """
                docker build -t "$PULSE" .
                docker run -d --rm --name "$PULSE" \
                    --mount "type=volume,src=$PULSE,dst=/shared" "$PULSE"
                docker exec "$PULSE" sh -c 'for _ in $(seq 300); do
                    [ -S /shared/native ] && exit 0; sleep 0.1; done; exit 1'
                """,
            ],
            cwd=PULSE,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert started.returncode == 0, started.stderr[-3000:]
        yield
    finally:  # also when the server failed to start
        subprocess.run(
            [
                "/usr/bin/env",
                "sh",
                "-c",
                """
                docker rm -f "$PULSE"
                docker volume rm -f "$PULSE"
                docker image rm -f "$PULSE"
                """,
            ],
            env=env,
            capture_output=True,
            check=False,
        )


def test_compose_restarts_octavia_without_a_gpu_and_mounts_what_it_reads(
    service: dict[str, Any],
) -> None:
    config = tomllib.loads((ROOT / "octavia.toml").read_text())

    assert service["restart"] == "unless-stopped"
    # already passing: the host's PipeWire user, not root, so the log files are theirs.
    assert service["user"] == "1000:1000"
    # Where compose would ask for a GPU, or change what the image runs.
    assert not {"deploy", "gpus", "runtime", "devices"} & service.keys()
    assert not {"command", "entrypoint", "working_dir"} & service.keys()
    assert service["env_file"] == [{"path": "/opt/octavia/.env", "required": True}]
    assert service["logging"] == {
        "driver": "json-file",
        "options": {"max-size": "10m", "max-file": "3"},
    }

    log = mount(service, config["log_dir"])
    assert log["target"] == config["log_dir"]
    assert not log.get("read_only", False)  # Octavia writes the request log
    assert log["bind"]["create_host_path"] is False

    pulse = mount(service, "/run/user/1000/pulse")
    socket = service["environment"]["PULSE_SERVER"].removeprefix("unix:")
    assert socket == pulse["target"] + "/native"
    # Octavia only connects; it must not remove or replace the host's socket.
    assert pulse.get("read_only") is True, pulse
    assert pulse["bind"]["create_host_path"] is False


def test_the_image_reads_octavia_toml_where_compose_mounts_it(
    env: dict[str, str],
) -> None:
    # Its own command, with no token: it gets as far as the token, so it found the file.
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "sh",
            "-c",
            """
            docker run --rm --network none --user "$AS_USER" \
                -v "$TOML:$TOML_TARGET:ro" "$IMAGE"
            """,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert ran.returncode != 0
    assert "KeyError: 'OCTAVIA_HA_TOKEN'" in ran.stderr, ran.stderr[-3000:]


def test_the_image_finds_its_assets_and_models_with_no_network(
    env: dict[str, str],
) -> None:
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "sh",
            "-ec",
            'docker run --rm -i --network none --user "$AS_USER" "$IMAGE" python -',
        ],
        env=env,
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
        "ort_telemetry_off": True,
    }


@pytest.mark.usefixtures("pulse_server")
def test_the_mic_hears_the_room_and_the_speaker_plays_into_it(
    env: dict[str, str],
) -> None:
    # As compose.yaml runs it: its user, PULSE_SERVER, socket folder and octavia.toml.
    ran = subprocess.run(
        [
            "/usr/bin/env",
            "sh",
            "-ec",
            """
            docker run --rm -i --user "$AS_USER" --env "PULSE_SERVER=$PULSE_SERVER" \
                --mount "type=volume,src=$PULSE,dst=$SOCKET_DIR,readonly" \
                -v "$TOML:$TOML_TARGET:ro" "$IMAGE" python -
            """,
        ],
        env=env,
        input=DEVICE_PROBE,
        capture_output=True,
        text=True,
        check=False,
    )

    levels = last_json(ran)
    # The room's tone reaches only octavia-mic; the defaults hear nothing.
    assert levels["room"] > 0, levels
    # The phrase reaches the room only through octavia-speaker.
    assert levels["heard"] - levels["room"] >= levels["played"] // 2, levels
