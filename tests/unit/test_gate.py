import pytest

from octavia.gate import addressed


@pytest.mark.parametrize(
    "said",
    [
        "Octavia turn on the living room",
        "Octavia… turn on the living room",
        "Turn on the living room, Octavia",
        "Could you, Octavia, turn on the living room lights",
        "OCTAVIA",
        "did octavia turn the lights off?",
    ],
)
def test_octavia_anywhere_in_the_sentence_addresses_it(said: str) -> None:
    assert addressed(said)


@pytest.mark.parametrize(
    "said",
    [
        "Olivia turn on the kitchen",
        "Octavio turn on the kitchen",
        "Octavian turn on the kitchen",
        "turn on the living room",
        "",
    ],
)
# already passing: guards the exact-word rule; mutated in the code step
def test_anything_but_the_exact_word_does_not(said: str) -> None:
    assert not addressed(said)
