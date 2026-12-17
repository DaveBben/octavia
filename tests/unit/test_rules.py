"""The rules fast path: plain requests parsed without the model."""

import string
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from octavia.intent import Intent, SwitchAreas, Unsupported
from octavia.registry import Area, Light, Registry
from octavia.rules import parse

REGISTRY = Registry(
    areas=(
        Area("lr", "Living Room"),
        Area("k", "Kitchen"),
        Area("ki", "Kitchen Island"),
        Area("b", "Bedroom"),
        Area("o", "Office", ("study",)),
        Area("g", "Garden"),
    ),
    lights=tuple(Light(f"light.{i}", i) for i in ("lr", "k", "ki", "b", "o", "g")),
)


def on(*areas: str) -> SwitchAreas:
    return SwitchAreas(tuple(areas), "on")


def off(*areas: str) -> SwitchAreas:
    return SwitchAreas(tuple(areas), "off")


# --- the requests it takes: AC-1, 2, 13, 14, 18 ---


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Octavia, turn on the living room", [on("living room")]),  # AC-1
        ("Octavia, turn off the kitchen", [off("kitchen")]),
        ("Octavia turn on the living room", [on("living room")]),  # AC-2
        ("Octavia… turn on the living room", [on("living room")]),
        ("Turn on the living room, Octavia", [on("living room")]),
        ("Could you, Octavia, turn on the living room lights", [on("living room")]),
        ("Turn off the bedroom octavia", [off("bedroom")]),
        ("octavia bedroom lights off", [off("bedroom")]),
        ("octavia, living room lights on", [on("living room")]),
        ("Octavia, turn the office lights on", [on("office")]),
        ("octavia turn the kitchen off", [off("kitchen")]),
        ("octavia turn the office light on", [on("office")]),
        ("octavia, turn off the study", [off("study")]),  # an alias
        ("octavia turn on the kitchen island", [on("kitchen island")]),
        ("octavia turn on the kitchen", [on("kitchen")]),
        ("Okay, um, Octavia, could you please turn on the garden", [on("garden")]),
        ("Octavia, can you turn off the bedroom lights please?", [off("bedroom")]),
    ],
)
def test_a_plain_request_for_one_area_is_understood(
    said: str, expected: list[Intent]
) -> None:
    assert parse(said, REGISTRY) == expected


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Octavia, turn off all the lights", [off("ALL")]),  # AC-13
        ("turn on all the lights octavia", [on("ALL")]),
        ("octavia, turn everything off", [off("ALL")]),  # AC-14
        ("Octavia, lights off in here", [off("HERE")]),  # AC-14
        ("Octavia, turn off the lights", [off("HERE")]),  # AC-14
        ("turn on the lights octavia", [on("HERE")]),
        ("octavia turn on the lights in here", [on("HERE")]),
        ("octavia, turn the lights on", [on("HERE")]),
        ("octavia lights on", [on("HERE")]),
        ("octavia turn off in here", [off("HERE")]),
        ("turn off lights in here octavia", [off("HERE")]),
        ("octavia turn all the lights off", [off("ALL")]),
        ("could you octavia turn the lights off", [off("HERE")]),
    ],
)
def test_all_the_lights_is_all_and_the_lights_or_in_here_is_here(
    said: str, expected: list[Intent]
) -> None:
    assert parse(said, REGISTRY) == expected


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (  # AC-18 row 1
            "Octavia, turn on the living room and the kitchen",
            [on("living room", "kitchen")],
        ),
        (  # AC-18 row 2
            "Octavia, living room on and kitchen off",
            [on("living room"), off("kitchen")],
        ),
        (
            "turn off the bedroom and the office and the garden octavia",
            [off("bedroom", "office", "garden")],
        ),
        (
            "octavia kitchen off and bedroom on",
            [off("kitchen"), on("bedroom")],
        ),
        (
            "octavia turn off the kitchen and turn on the garden",
            [off("kitchen"), on("garden")],
        ),
    ],
)
def test_several_areas_in_one_request(said: str, expected: list[Intent]) -> None:
    assert parse(said, REGISTRY) == expected


def test_an_area_whose_own_name_has_and_in_it_is_one_area() -> None:
    registry = Registry(
        areas=(Area("kd", "Kitchen and Dining"), Area("k", "Kitchen")),
        lights=(Light("light.kd", "kd"), Light("light.k", "k")),
    )

    assert parse("octavia turn on the kitchen and dining", registry) == [
        on("kitchen and dining")
    ]


def test_with_an_area_named_with_and_in_it_a_list_of_areas_is_left_to_the_model() -> (
    None
):  # "kitchen and dining and the bedroom" could be 3 areas or 2
    registry = Registry(
        areas=(
            Area("k", "Kitchen"),
            Area("d", "Dining"),
            Area("kd", "Kitchen and Dining"),
            Area("b", "Bedroom"),
        ),
        lights=tuple(Light(f"light.{i}", i) for i in ("k", "d", "kd", "b")),
    )

    assert (
        parse("octavia turn on the kitchen and dining and the bedroom", registry)
        is None
    )


# --- when unsure it says None, so the model decides ---


# already passing: guards that the rules never take talk, a request they can't do,
# garble or an unknown area for a switch (the stub returns None for everything).
@pytest.mark.parametrize(
    "said",
    [
        "Did Octavia turn the lights off?",  # AC-7
        "Octavia is great",  # AC-7
        "Octavia, turn off the lights is what I said",
        "turn on the living room is what I told octavia",
        "Octavia, dim the living room",  # AC-8
        "Octavia, turn on the mmhm",  # AC-6
        "Octavia, turn on the attic",  # AC-9: not an area, so the model's read
        "Octavia, turn on the room",  # part of a name is not the name
        "Octavia, turn on the island",
        "Octavia, turn on the living room and the attic",  # never half a request
        "Octavia, turn on",
        "Octavia, turn the kitchen",
        "Octavia, turn on the kitchen off",
        "octavia turn on the living room octavia kitchen",
        "octavia living room on and the kitchen",  # which state is the kitchen's?
        "octavia turn on the living room and",
        "octavia",
        "",
    ],
)
def test_talk_unsupported_garbled_and_unknown_areas_go_to_the_model(
    said: str,
) -> None:
    assert parse(said, REGISTRY) is None


# --- AC-8: what the model got wrong live, the rules refuse (owner, 2026-12-16) ---


@pytest.mark.parametrize(
    "said",
    [
        "Octavia, toggle the kitchen",  # AC-8
        "could you toggle the garden octavia",
        "Octavia, toggle the bedroom lights please",
        "Octavia, toggle the attic",  # any toggle, not only of a known area
        "Octavia, toggle.",
        "octavia toggle kitchen",
        "Octavia, living room.",  # AC-8
        "octavia kitchen island",
        "Octavia, the garden lights",
        "Study, Octavia.",  # an alias
    ],
)
def test_toggle_or_a_bare_known_area_is_unsupported(said: str) -> None:
    assert parse(said, REGISTRY) == [Unsupported()]


# already passing: guards that the rule stays narrow (each fails a build that refuses
# any "toggle", any "flip", or any sentence holding an area name).
# Narrow: each of these is a request, talk, or not an area, so the rules don't refuse it.
@pytest.mark.parametrize(
    "said",
    [
        "octavia flip on the kitchen",  # flip is a real request
        "did octavia toggle the kitchen",  # talk about a toggle
        "octavia toggled the kitchen",  # a remark, not "toggle"
        "octavia all the lights",  # not an area name
        "octavia everything",
        "octavia the living room is cold",  # more than the area
        "octavia attic",  # not an area: the model and the resolver decide
        "octavia lights",  # no area named
        "octavia kitchen and bedroom",
    ],
)
def test_toggle_said_in_talk_and_more_than_a_bare_area_are_left_to_the_model(
    said: str,
) -> None:
    assert parse(said, REGISTRY) is None


# already passing: guards that "lights" or "all" with a room named is not widened.
@pytest.mark.parametrize(
    "said",
    [
        "octavia turn the lights on in the kitchen",  # not HERE
        "octavia turn off the lights in the living room",  # not HERE
        "octavia turn off all the lights in the kitchen",  # not ALL
        "octavia turn off everything in the bedroom",
        "octavia lights off in the garden",
        "octavia turn off the lights and the kitchen",
        "octavia turn on all the lights and the kitchen",
    ],
)
def test_lights_or_all_with_a_room_named_is_never_taken_as_here_or_all(
    said: str,
) -> None:
    assert parse(said, REGISTRY) is None


def test_an_area_the_registry_lacks_is_not_taken_from_another_registry() -> None:
    only_kitchen = Registry(areas=(Area("k", "Kitchen"),), lights=(Light("l", "k"),))

    assert parse("octavia turn on the living room", only_kitchen) is None
    assert parse("octavia turn on the kitchen", only_kitchen) == [on("kitchen")]


# --- property: any area name, the wake word anywhere ---

_RESERVED = {
    "on", "off", "and", "all", "the", "lights", "light", "turn", "in", "here",
    "everything", "octavia", "could", "can", "you", "would", "will", "please",
    "um", "uh", "okay", "ok", "hey", "of", "is", "a",
}  # fmt: skip
_word = st.text(string.ascii_lowercase, min_size=2, max_size=9).filter(
    lambda w: w not in _RESERVED
)
_names = st.lists(_word, min_size=1, max_size=3).map(" ".join)
_REQUESTS = [
    ("octavia turn {state} the {name}", "{state}"),
    ("turn {state} the {name} octavia", "{state}"),
    ("could you octavia turn {state} the {name} lights", "{state}"),
    ("octavia, the {name} lights {state}", "{state}"),
]


@given(
    name=_names,
    state=st.sampled_from(["on", "off"]),
    template=st.sampled_from([t for t, _ in _REQUESTS]),
)
def test_any_area_name_with_the_wake_word_first_middle_or_last(
    name: str, state: Literal["on", "off"], template: str
) -> None:
    registry = Registry(
        areas=(Area("x", name.title()), Area("y", "Other Place")),
        lights=(Light("light.x", "x"),),
    )

    said = template.format(state=state, name=name)

    assert parse(said, registry) == [SwitchAreas((name,), state)]
