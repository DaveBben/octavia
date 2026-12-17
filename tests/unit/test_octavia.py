"""Tests for octavia."""

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import sounddevice as sd
from hypothesis import given
from hypothesis import strategies as st

from octavia.__main__ import Outside, main
from octavia.config import Config
from octavia.exceptions import (
    ConfigurationError,
    OctaviaError,
)


class TestExceptionHierarchy:
    """Tests for exception inheritance."""

    def test_configuration_error_inherits_from_base(self) -> None:
        assert issubclass(ConfigurationError, OctaviaError)

    def test_base_error_inherits_from_exception(self) -> None:
        assert issubclass(OctaviaError, Exception)


@given(message=st.text())
def test_error_carries_message_for_any_input(message: str) -> None:
    """A raised error round-trips its message and keeps the base type.

    Property-based (hypothesis) example: instead of one hand-picked string, this
    asserts the invariant across many generated inputs — empty strings, unicode,
    control characters — the edge cases a single literal example would miss.
    """
    error = ConfigurationError(message)

    assert str(error) == message
    assert isinstance(error, OctaviaError)


EXAMPLE = Path(__file__).parents[2] / "octavia.toml"


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[Config]:
    """Stands in for run(): records the config main() hands it, and returns."""
    configs: list[Config] = []

    async def fake_run(config: Config, outside: Outside) -> None:
        configs.append(config)
        await asyncio.sleep(0)  # the real one runs in the loop main() starts

    monkeypatch.setattr("octavia.__main__.run", fake_run)
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "a-token")
    monkeypatch.setenv("LOG_JSON", "false")
    return configs


def a_config_file(folder: Path, ha_url: str) -> Path:
    path = folder / "octavia.toml"
    path.write_text(
        re.sub(
            r"^ha_url = .*$",
            f'ha_url = "{ha_url}"',
            EXAMPLE.read_text(),
            flags=re.MULTILINE,
        )
    )
    return path


@pytest.mark.usefixtures("restore_root_logging")
def test_main_runs_with_the_config_file_it_is_given_and_exits_zero(
    seen: list[Config], tmp_path: Path
) -> None:
    path = a_config_file(tmp_path, "ws://ha.test:8123/api/websocket")

    assert main([str(path)]) == 0
    assert [config.ha_url for config in seen] == ["ws://ha.test:8123/api/websocket"]


@pytest.mark.usefixtures("restore_root_logging")
def test_main_with_no_argument_reads_octavia_toml_in_the_working_folder(
    seen: list[Config], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_config_file(tmp_path, "ws://other.test:8123/api/websocket")
    monkeypatch.chdir(tmp_path)

    assert main([]) == 0
    assert [config.ha_url for config in seen] == ["ws://other.test:8123/api/websocket"]


@pytest.mark.usefixtures("restore_root_logging")
def test_main_reads_the_config_path_from_the_command_line(
    seen: list[Config], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = a_config_file(tmp_path, "ws://argv.test:8123/api/websocket")
    monkeypatch.setattr("sys.argv", ["octavia", str(path)])

    assert main() == 0
    assert [config.ha_url for config in seen] == ["ws://argv.test:8123/api/websocket"]


@dataclass
class Built:
    """One part main() built: what it was built from, and whether it was closed."""

    kind: str
    args: tuple[object, ...]
    kwargs: dict[str, object]
    closed: bool = False
    notified: list[tuple[str, str]] = field(default_factory=list)
    notified_once: asyncio.Event = field(default_factory=asyncio.Event)

    async def aclose(self) -> None:
        self.closed = True
        await asyncio.sleep(0)

    async def notify(self, service: str, message: str) -> None:
        """As the Home Assistant client's: sends `message` through `service`."""
        await asyncio.sleep(0)
        self.notified.append((service, message))
        self.notified_once.set()


@pytest.mark.usefixtures("restore_root_logging")
def test_main_builds_each_part_from_the_config_and_closes_the_model_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Built] = []
    handed: list[Outside] = []
    for kind in ("AudioIn", "Player", "SpeechClient", "ModelClient", "HAClient"):

        def build(*args: object, _kind: str = kind, **kwargs: object) -> Built:
            built.append(Built(_kind, args, kwargs))
            return built[-1]

        monkeypatch.setattr(f"octavia.__main__.{kind}", build)

    async def fake_run(config: Config, outside: Outside) -> None:
        handed.append(outside)
        outside.alert("Octavia: a test alert.")
        ha = next(b for b in built if b.kind == "HAClient")
        async with asyncio.timeout(0.5):
            await ha.notified_once.wait()

    monkeypatch.setattr("octavia.__main__.run", fake_run)
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "a-token")
    monkeypatch.setenv("LOG_JSON", "false")

    # Every value differs from the repository's octavia.toml and the defaults.
    path = tmp_path / "other.toml"
    path.write_text(
        'ha_url = "ws://ha.test:8123/api/websocket"\n'
        'notify_service = "notify.test"\n'
        'speaker_area_id = "kitchen"\n'
        'llm_url = "http://llm.test:9000/v1"\n'
        'model = "qwen3-8b"\n'
        'stt_url = "ws://stt.test:9001/realtime"\n'
        'audio_source = "mic-b"\n'
        'audio_sink = "speaker-b"\n'
        "wake_threshold = 0.7\n"
        "switch_timeout_s = 1.5\n"
        "echo_tail_ms = 120\n"
        'log_dir = "log"\n'
    )

    assert main([str(path)]) == 0

    parts = {b.kind: b for b in built}
    [outside] = handed
    # The mic watch alerts through the same alert the handler is given.
    assert (parts["AudioIn"].args, parts["AudioIn"].kwargs) == (
        ("mic-b",),
        {"alert": outside.alert},
    )
    assert (parts["Player"].args, parts["Player"].kwargs) == (("speaker-b",), {})
    assert (parts["SpeechClient"].args, parts["SpeechClient"].kwargs) == (
        ("ws://stt.test:9001/realtime",),
        {},
    )
    assert (parts["ModelClient"].args, parts["ModelClient"].kwargs) == (
        ("http://llm.test:9000/v1", "qwen3-8b"),
        {},
    )
    assert (parts["HAClient"].args, parts["HAClient"].kwargs) == (
        ("ws://ha.test:8123/api/websocket", "a-token"),
        {"switch_timeout_s": 1.5},
    )
    handed_parts: list[object] = [
        outside.audio,
        outside.player,
        outside.transcriber,
        outside.interpreter,
        outside.ha,
    ]
    assert handed_parts == [
        parts["AudioIn"],
        parts["Player"],
        parts["SpeechClient"],
        parts["ModelClient"],
        parts["HAClient"],
    ]
    assert parts["ModelClient"].closed
    # The alert fake_run raised went to the notify service in the config.
    assert parts["HAClient"].notified == [("notify.test", "Octavia: a test alert.")]


# already passing: main() lets run()'s error out, so Python exits with status 1
# and Docker restarts the container; catching it to return 0 fails this.
@pytest.mark.usefixtures("restore_root_logging")
def test_main_ends_with_the_error_when_the_sound_server_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_run(config: Config, outside: Outside) -> None:
        await asyncio.sleep(0)
        raise sd.PortAudioError("Error querying device -1")

    monkeypatch.setattr("octavia.__main__.run", failing_run)
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "a-token")
    monkeypatch.setenv("LOG_JSON", "false")
    path = a_config_file(tmp_path, "ws://ha.test:8123/api/websocket")

    with pytest.raises(sd.PortAudioError):
        main([str(path)])
