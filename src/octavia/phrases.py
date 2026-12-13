"""What Octavia says back, as WAV files rendered once with Piper (scripts/render_phrases.sh)."""

from enum import StrEnum
from pathlib import Path

# assets/phrases/ in the repository.
DIR = Path(__file__).resolve().parents[2] / "assets" / "phrases"


class Phrase(StrEnum):
    """Each value is its WAV file's name in DIR, without the .wav."""

    SUCCESS = "success"
    DIDNT_CATCH = "didnt_catch"
    COULDNT = "couldnt"
    SOME_LIGHTS = "some_lights"
    CANT_REACH_HA = "cant_reach_ha"
    ALREADY_ON = "already_on"
    ALREADY_OFF = "already_off"


def wav(phrase: Phrase, directory: Path = DIR) -> Path:
    return directory / f"{phrase.value}.wav"
