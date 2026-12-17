"""Alerts go to Home Assistant in the background: no reply waits on them."""

import asyncio
import logging
from collections.abc import Iterator

import pytest

from octavia.exceptions import HAUnreachableError
from octavia.handler import Alerts


@pytest.mark.anyio
async def test_an_alert_returns_before_home_assistant_has_answered() -> None:
    answer = asyncio.Event()
    sent: list[str] = []
    done = asyncio.Event()

    async def send(message: str) -> None:
        sent.append(message)
        await answer.wait()
        done.set()

    alerts = Alerts(send)

    alerts("Octavia: the model failed 3 requests in a row.")  # returns at once
    assert not done.is_set()

    answer.set()
    async with asyncio.timeout(0.5):
        await done.wait()
    assert sent == ["Octavia: the model failed 3 requests in a row."]


class Records(logging.Handler):
    """The handler module's log lines, with an event set on each."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self.logged = asyncio.Event()

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.logged.set()


@pytest.fixture
def handler_log() -> Iterator[Records]:
    records = Records()
    logger = logging.getLogger("octavia.handler")
    logger.addHandler(records)
    yield records
    logger.removeHandler(records)


@pytest.mark.anyio
async def test_an_alert_home_assistant_cannot_take_is_logged_and_goes_no_further(
    handler_log: Records,
) -> None:
    async def send(_message: str) -> None:
        await asyncio.sleep(0)
        raise HAUnreachableError("not connected to Home Assistant")

    alerts = Alerts(send)

    alerts("Octavia: Home Assistant failed 3 requests in a row.")
    async with asyncio.timeout(0.5):
        await handler_log.logged.wait()

    [record] = handler_log.records
    assert record.levelno == logging.WARNING
    assert "Octavia: Home Assistant failed 3 requests in a row." in record.getMessage()
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], HAUnreachableError)
