"""Tests for octavia."""

import asyncio
from pathlib import Path

import pytest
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
        EXAMPLE.read_text().replace(
            'ha_url = "ws://homeassistant.local:8123/api/websocket"',
            f'ha_url = "{ha_url}"',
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
