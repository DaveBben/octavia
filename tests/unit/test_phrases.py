"""The reply phrases: one WAV each in assets/phrases, in a format audio.Player plays."""

import wave
from pathlib import Path

import pytest

from octavia.phrases import DIR, Phrase, wav

FILES = {
    Phrase.SUCCESS: "success.wav",
    Phrase.DIDNT_CATCH: "didnt_catch.wav",
    Phrase.COULDNT: "couldnt.wav",
    Phrase.SOME_LIGHTS: "some_lights.wav",
    Phrase.CANT_REACH_HA: "cant_reach_ha.wav",
    Phrase.ALREADY_ON: "already_on.wav",
    Phrase.ALREADY_OFF: "already_off.wav",
}


def recorded(phrase: Phrase) -> Path:
    path = DIR / FILES[phrase]
    assert path.is_file(), f"no recording at {path}"
    return path


# already passing: the stub holds the enum; deleting a member fails it.
def test_there_are_the_seven_phrases_of_the_design() -> None:
    assert set(Phrase) == set(FILES)


@pytest.mark.parametrize(("phrase", "name"), FILES.items())
def test_each_phrase_is_its_own_wav_file(phrase: Phrase, name: str) -> None:
    assert wav(phrase, Path("/somewhere")) == Path("/somewhere") / name
    assert wav(phrase) == DIR / name
    assert (DIR / name).is_file()


@pytest.mark.parametrize("phrase", list(Phrase))
def test_each_wav_is_16_bit_pcm_that_the_player_reads(phrase: Phrase) -> None:
    with wave.open(str(recorded(phrase)), "rb") as file:
        assert file.getsampwidth() == 2  # Player reads int16 samples
        assert file.getcomptype() == "NONE"
        assert file.getnchannels() == 1
        assert file.getnframes() > 0


def test_no_two_phrases_share_a_recording() -> None:
    recordings = {recorded(phrase).read_bytes() for phrase in Phrase}
    assert len(recordings) == len(Phrase)


def test_the_success_sound_is_brief_and_the_spoken_ones_are_longer() -> None:
    def seconds(phrase: Phrase) -> float:
        with wave.open(str(recorded(phrase)), "rb") as file:
            return file.getnframes() / file.getframerate()

    assert seconds(Phrase.SUCCESS) <= 0.6
    for phrase in set(Phrase) - {Phrase.SUCCESS}:
        assert seconds(phrase) > 0.6
