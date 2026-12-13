"""What a transcript asks for, as decided by the language model."""

from dataclasses import dataclass
from typing import Literal

import httpx

from octavia.exceptions import OctaviaError

# Past this, from sending the request to the complete answer, the caller is told (AC-21).
TIMEOUT_S = 2.0


class ModelUnavailable(OctaviaError):  # noqa: N818 (the spec's name)
    """Raised when the model fails, answers badly, or takes longer than it may."""


@dataclass(frozen=True)
class SwitchAreas:
    areas: list[str]  # as said, or "ALL" or "HERE"
    state: Literal["on", "off"]


@dataclass(frozen=True)
class NotAddressed:
    """Talk about Octavia, not a request to it."""


@dataclass(frozen=True)
class Unsupported:
    """A request Octavia can't do: dim, toggle, no on or off."""


@dataclass(frozen=True)
class NoRequest:
    """Octavia was named but no request can be made out."""


Intent = SwitchAreas | NotAddressed | Unsupported | NoRequest


async def interpret(
    transcript: str,
    areas: list[str],
    *,
    llm_url: str,
    model: str,
    client: httpx.AsyncClient,
) -> list[Intent]:
    del transcript, areas, llm_url, model, client  # stub
    return []
