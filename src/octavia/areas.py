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


_ONES: list[str] = re.findall(
    r"\w+",
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen",
)

_WORDED_DIGITS = 2  # int() of a longer run is slow and can raise


def _spell(digits: str) -> str:
    # shortcut: 20 and over are read digit by digit, so a spoken "twenty one" reads as "one"
    # and finds no "Bedroom 21"; spell the tens out if areas are numbered that high.
    if len(digits) <= _WORDED_DIGITS and int(digits) < len(_ONES):
        return _ONES[int(digits)]
    return " ".join(_ONES[int(d)] for d in digits)


def _words(text: str) -> list[str]:
    """The words, with numbers spelled out (metaphone drops digits)."""
    return re.findall(r"[^\W\d_]+", re.sub(r"\d+", lambda m: f" {_spell(m[0])} ", text))


def _sound(text: str, *, skip_numbers: bool = False) -> str:
    return " ".join(
        jellyfish.metaphone(w)
        for w in _words(text)
        if not (skip_numbers and w in _ONES)
    )


def _numbers(text: str) -> list[str]:
    return [word for word in _words(text) if word in _ONES]


def resolve(spoken: str, registry: Registry) -> Area | None:
    """The area meant by `spoken`: exact name or alias, else the nearest-sounding.

    None when nothing sounds close or the area has no lights, so an area that
    cannot be switched is never returned.
    """
    heard = spoken.lower().strip()
    names = [(n.lower(), a) for a in registry.areas for n in (a.name, *a.aliases)]
    area = next((a for n, a in names if n == heard), None)
    if area is None:
        said = _numbers(heard)
        best, sound = 0.0, _sound(heard, skip_numbers=bool(said))
        for n, a in names:
            # A number said filters first ("bedroom 3" is not "bedroom 2", nor "guest
            # bedroom"), then drops out of the comparison, or it would carry unrelated names.
            if said and _numbers(n) != said:
                continue
            score = fuzz.ratio(sound, _sound(n, skip_numbers=bool(said)))
            if score > best:
                best, area = score, a
        if best < THRESHOLD:
            return None
    if area is None or not any(
        light.area_id == area.area_id for light in registry.lights
    ):
        return None
    return area
