"""The wake word detector."""

from pathlib import Path
from time import monotonic

from openwakeword.model import Model

from octavia.audio import Frame, Player

# Octavia's own reply is still dying away in the room this long after it ends.
_TAIL_S = 0.3


class WakeDetector:
    def __init__(
        self, model_path: Path, threshold: float, player: Player | None = None
    ) -> None:
        self._model = Model(wakeword_model_paths=[str(model_path)])
        self._threshold = threshold
        self._player = player

    def feed(self, frame: Frame) -> bool:
        player = self._player
        if player and (player.playing or monotonic() - player.ended_at < _TAIL_S):
            return False
        scores = self._model.predict(frame)
        return bool(max(scores.values()) >= self._threshold)
