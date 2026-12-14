"""The wake word detector."""

from pathlib import Path

from openwakeword.model import Model

from octavia.audio import Frame


class WakeDetector:
    """Listens even while Octavia replies (AC-20): no reply phrase says "octavia",
    so a reply that trips it is turned away by the gate."""

    def __init__(self, model_path: Path, threshold: float) -> None:
        self._model = Model(wakeword_model_paths=[str(model_path)])
        self._threshold = threshold

    def feed(self, frame: Frame) -> bool:
        scores = self._model.predict(frame)
        return bool(max(scores.values()) >= self._threshold)
