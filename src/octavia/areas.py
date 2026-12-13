import re

import jellyfish
from rapidfuzz import fuzz

from octavia.registry import Area, Registry

# jellyfish has no Double Metaphone, so this uses its single metaphone (enough for
# English room names). Between the weakest spec case that must match ("kitchen" ->
# "kitchen island", 50) and the strongest spec case that must not ("attic" -> "kitchen", 33).
# Not tuned on the household's real area names yet. Metaphone drops digits, so numbers are
# spelled out first ("bedroom 1" and "bedroom 2" must differ).
THRESHOLD = 45.0


_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


def _spell(digits: str) -> str:
    n = int(digits)
    if n < len(_ONES):
        return _ONES[n]
    if n < 10 * len(_TENS):
        return " ".join(
            w for w in (_TENS[n // 10], _ONES[n % 10] if n % 10 else "") if w
        )
    # shortcut: 100 and over are read digit by digit; no area is numbered that high.
    return " ".join(_ONES[int(d)] for d in digits)


def _sound(text: str) -> str:
    """Metaphone codes of the words, numbers spelled out first (metaphone drops digits)."""
    spelled = re.sub(r"\d+", lambda m: f" {_spell(m[0])} ", text)
    return " ".join(jellyfish.metaphone(word) for word in spelled.split())


def resolve(spoken: str, registry: Registry) -> Area | None:
    """The area meant by `spoken`: exact name or alias, else the nearest-sounding.

    None when nothing sounds close or the area has no lights, so an area that
    cannot be switched is never returned.
    """
    heard = spoken.lower().strip()
    names = [(n.lower(), a) for a in registry.areas for n in (a.name, *a.aliases)]
    area = next((a for n, a in names if n == heard), None)
    if area is None:
        best = 0.0
        for n, a in names:
            score = fuzz.ratio(_sound(heard), _sound(n))
            if score > best:
                best, area = score, a
        if best < THRESHOLD:
            return None
    if area is None or not any(
        light.area_id == area.area_id for light in registry.lights
    ):
        return None
    return area
