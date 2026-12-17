"""The fast path: plain requests understood without the model.

It takes only a sentence that is, whole, one of a few plain shapes with every area
named in the registry. Anything else is None, and the model decides: a request
the rules misread is a wrong switch, one they pass on only costs the model's time.
The exception is AC-8's "toggle" and a bare area name, which they refuse themselves.
"""

import re
from typing import Literal

from octavia.intent import Intent, SwitchAreas, Unsupported
from octavia.registry import Registry

# Said before the request. "please" is also dropped at the end.
_FILLER = re.compile(
    r"^(?:(?:could|can|would|will) you |please |hey |okay |ok |um+ |uhm? )+"
)
_ALL = {"all the lights", "everything"}
_HERE = {"lights", "the lights", "lights in here", "the lights in here", "in here"}
_State = Literal["on", "off"]


def _words(text: str) -> str:
    """Lower case, single spaces, no punctuation."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _clean(text: str) -> str:
    """`_words`, with the wake word and the fillers gone."""
    words = " ".join(w for w in _words(text).split() if w != "octavia")
    words = _FILLER.sub("", words + " ").strip()
    # "lights off in here" reads as "lights in here off".
    words = re.sub(r"\b(lights?) (on|off) in here$", r"\1 in here \2", words)
    return re.sub(r" please$", "", words)


def _target(text: str, names: set[str]) -> str | None:
    """An area name as spoken, "ALL" or "HERE"; None when `text` is none of them."""
    if text in _ALL:
        return "ALL"
    if text in _HERE:
        return "HERE"
    area = re.sub(r"( lights?)$", "", re.sub(r"^the ", "", text))
    return area if area in names else None


def _state(word: str) -> _State:
    return "on" if word == "on" else "off"


def _clause(text: str, names: set[str]) -> tuple[_State, str, bool] | None:
    """(state, target, whether the state came first) for "turn on X", "turn X on", "X on"."""
    for pattern, first in (
        (r"turn (on|off) (.+)", True),
        (r"turn (.+) (on|off)", False),
        (r"(.+) (on|off)", False),
    ):
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        word, said = (match[1], match[2]) if first else (match[2], match[1])
        if (target := _target(said, names)) is not None:
            return _state(word), target, first
    return None


def parse(transcript: str, registry: Registry) -> list[Intent] | None:
    """The request in `transcript` when it is a plain one, else None.

    [Unsupported()] for "toggle" and for a bare known area name (AC-8).

    Areas come back as spoken, lower case, and only when the registry has them;
    resolving them to areas is areas.resolve's job.
    """
    names = {
        _words(name) for area in registry.areas for name in (area.name, *area.aliases)
    }
    text = _clean(transcript)
    # AC-8, where the model alone went wrong: it switched on "toggle", and stayed
    # silent on a bare area name (owner, 2026-12-16).
    if re.match(r"toggle\b", text) or _target(text, names) not in (None, "ALL", "HERE"):
        return [Unsupported()]
    if (one := _clause(text, names)) is not None:
        return [SwitchAreas((one[1],), one[0])]
    # An area named with "and" makes a list of areas ambiguous: the model decides.
    if " and " not in text or any(" and " in name for name in names):
        return None
    return _several(text.split(" and "), names)


def _several(pieces: list[str], names: set[str]) -> list[Intent] | None:
    """Each piece is "turn on X", "X on", or a bare "X" after a "turn on X" piece."""
    switches: list[tuple[str, _State]] = []
    carried: _State | None = None
    for piece in pieces:
        target: str | None
        if (clause := _clause(piece, names)) is not None:
            state, target, state_first = clause
            carried = state if state_first else None
        else:
            target = _target(piece, names)
            if target is None or carried is None:
                return None
            state = carried
        if target in ("ALL", "HERE"):
            return None  # nothing sensible follows "all the lights" or "the lights" in a list
        switches.append((target, state))
    intents: list[Intent] = []
    for target, state in switches:
        last = intents[-1] if intents else None
        if isinstance(last, SwitchAreas) and last.state == state:
            intents[-1] = SwitchAreas((*last.areas, target), state)
        else:
            intents.append(SwitchAreas((target,), state))
    return intents
