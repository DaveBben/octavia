"""`python -m octavia [octavia.toml]`: hear, understand and act, until stopped."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from octavia.audio import AudioIn, Player
from octavia.config import Config
from octavia.handler import Interpreter, Lights, Transcriber
from octavia.logger import setup_logging

# Values of LOG_JSON that turn structured output off.
_FALSEY = {"false", "0", "no", "off"}

WAKE_MODEL = Path(__file__).resolve().parents[2] / "assets" / "wake" / "octavia.onnx"


class HomeAssistant(Lights, Protocol):
    async def connect(self) -> None: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class Outside:
    """What Octavia talks to: the room, the AI server and Home Assistant."""

    audio: AudioIn
    player: Player
    transcriber: Transcriber
    interpreter: Interpreter
    ha: HomeAssistant


async def run(config: Config, outside: Outside) -> None:
    """Hear, understand and act until the audio ends, or SIGINT or SIGTERM."""


def main(argv: list[str] | None = None) -> int:
    """Run octavia with the config file named in `argv`, else ./octavia.toml."""
    setup_logging(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        json_format=os.environ.get("LOG_JSON", "true").lower() not in _FALSEY,
    )
    del argv
    return 0


if __name__ == "__main__":
    sys.exit(main())
