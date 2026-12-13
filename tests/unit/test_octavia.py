"""Tests for octavia."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from octavia.__main__ import main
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


@pytest.mark.property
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


@pytest.mark.usefixtures("restore_root_logging")
def test_main_prints_banner_and_exits_zero(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOG_JSON", "false")

    assert main() == 0
    assert "octavia" in capsys.readouterr().out
