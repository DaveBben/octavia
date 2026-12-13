"""The wake word detector."""

from pathlib import Path
from time import monotonic  # noqa: F401

from openwakeword.model import Model  # type: ignore[import-untyped]  # noqa: F401

from octavia.audio import Frame, Player


class WakeDetector:
    def __init__(
        self, model_path: Path, threshold: float, player: Player | None = None
    ) -> None:
        self._threshold = threshold

    def feed(self, frame: Frame) -> bool:
        return False
