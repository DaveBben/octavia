"""Home Assistant client: the area registry, and switching lights."""

from dataclasses import dataclass
from typing import Literal

from octavia.exceptions import OctaviaError
from octavia.registry import Registry


class HAUnreachable(OctaviaError):  # noqa: N818  (the spec's name)
    """Raised when Home Assistant is down, restarting, or does not answer."""


@dataclass(frozen=True)
class SwitchResult:
    changed: list[str]
    already: list[str]
    unresponsive: list[str]


class HomeAssistant:
    def __init__(
        self,
        url: str,
        token: str,
        *,
        switch_timeout_s: float = 3.0,
        refresh_interval_s: float = 60.0,
        reconnect_delay_s: float = 1.0,
    ) -> None:
        pass

    async def connect(self) -> None:
        pass

    async def aclose(self) -> None:
        pass

    @property
    def registry(self) -> Registry:
        return Registry()

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        del entity_ids, state  # stub
        return SwitchResult([], [], [])
