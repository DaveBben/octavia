import pytest

from octavia.areas import resolve
from octavia.registry import Area, Light, Registry


def reg(
    areas: list[tuple[str, str]], lit: list[str], aliases: dict[str, str] | None = None
) -> Registry:
    """areas: (area_id, name); lit: ids of areas that have a light; aliases: alias -> area_id."""
    by_id = {
        i: tuple(a for a, t in (aliases or {}).items() if t == i) for i, _ in areas
    }
    return Registry(
        areas=tuple(Area(i, n, by_id[i]) for i, n in areas),
        lights=tuple(Light(f"light.{i}_lamp", i) for i in lit),
    )


def test_exact_name_wins_over_longer_name_listed_first() -> None:  # AC-19 row 1
    r = reg(
        [("ki", "kitchen island"), ("k", "kitchen"), ("lr", "living room")],
        ["ki", "k", "lr"],
    )
    assert resolve("kitchen", r) == Area("k", "kitchen")


def test_nearest_sounding_picks_kitchen_island_when_only_it_exists() -> (
    None
):  # AC-19 row 2
    r = reg([("lr", "living room"), ("ki", "kitchen island")], ["lr", "ki"])
    assert resolve("kitchen", r) == Area("ki", "kitchen island")


def test_garage_goes_to_garden_when_there_is_no_garage() -> None:  # AC-19 row 3
    r = reg(
        [("lr", "living room"), ("g", "garden"), ("k", "kitchen")], ["lr", "g", "k"]
    )
    assert resolve("garage", r) == Area("g", "garden")


def test_nearest_sounding_hallway_for_hall() -> None:  # AC-19, other values
    r = reg([("k", "kitchen"), ("hw", "hallway"), ("b", "bedroom")], ["k", "hw", "b"])
    assert resolve("hall", r) == Area("hw", "hallway")


def test_exact_match_ignores_case() -> None:  # AC-19 row 1
    r = reg([("lr", "Living Room"), ("k", "Kitchen")], ["lr", "k"])
    assert resolve("living room", r) == Area("lr", "Living Room")


def test_alias_matches_exactly_though_it_sounds_nothing_like_the_name() -> (
    None
):  # AC-19 row 1
    r = reg([("k", "kitchen"), ("lr", "living room")], ["k", "lr"], {"lounge": "lr"})
    assert resolve("lounge", r) == Area("lr", "living room", ("lounge",))


# already passing: guards the stub-equal None; mutated in the code step
def test_attic_matches_nothing_among_living_room_and_kitchen() -> None:  # AC-9 row 1
    r = reg([("lr", "living room"), ("k", "kitchen")], ["lr", "k"])
    assert resolve("attic", r) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_other_unknown_name_matches_nothing() -> None:  # AC-9 row 1, other values
    r = reg([("b", "bedroom"), ("o", "office")], ["b", "o"])
    assert resolve("loft", r) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_empty_registry_matches_nothing() -> None:  # AC-9
    assert resolve("kitchen", Registry()) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_area_with_no_lights_does_not_resolve() -> None:  # AC-9 row 2
    r = reg([("lr", "living room"), ("bath", "bathroom")], ["lr"])
    assert resolve("bathroom", r) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_exact_area_with_no_lights_does_not_fall_to_a_similar_sounding_one() -> (
    None
):  # AC-9 row 2
    r = reg([("bed", "bedroom"), ("bath", "bathroom")], ["bed"])
    assert resolve("bathroom", r) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_nearest_sounding_area_with_no_lights_gives_none() -> None:  # AC-9 + AC-19
    r = reg([("lr", "living room"), ("g", "garden")], ["lr"])
    assert resolve("garage", r) is None


# already passing: guards the stub-equal None; mutated in the code step
def test_lights_of_other_areas_do_not_make_an_area_switchable() -> None:  # AC-9 row 2
    r = Registry(
        areas=(Area("bath", "bathroom"), Area("lr", "living room")),
        lights=(Light("light.hall", None), Light("light.lr1", "lr")),
    )
    assert resolve("bathroom", r) is None


def test_exact_name_wins_over_a_same_sounding_name_listed_first() -> (
    None
):  # AC-19 row 1
    r = reg([("haul", "haul"), ("hall", "hall")], ["haul", "hall"])
    assert resolve("hall", r) == Area("hall", "hall")


def test_nearest_is_by_sound_not_spelling() -> None:  # AC-19
    r = reg([("lr", "living room"), ("p", "patio")], ["lr", "p"])
    assert resolve("porch", r) == Area("p", "patio")


def test_exact_name_wins_over_a_same_sounding_name_listed_after() -> (
    None
):  # AC-19 row 1
    r = reg([("hall", "hall"), ("haul", "haul")], ["hall", "haul"])
    assert resolve("hall", r) == Area("hall", "hall")


def test_exact_match_ignores_case_against_a_same_sounding_name() -> None:  # AC-19 row 1
    r = reg([("haul", "Haul"), ("hall", "Hall")], ["haul", "hall"])
    assert resolve("hall", r) == Area("hall", "Hall")


def test_exact_alias_wins_over_a_same_sounding_name_listed_first() -> (
    None
):  # AC-19 row 1
    r = reg([("haul", "haul"), ("hw", "hallway")], ["haul", "hw"], {"hall": "hw"})
    assert resolve("hall", r) == Area("hw", "hallway", ("hall",))


def test_spoken_case_is_ignored_against_a_same_sounding_name() -> None:  # AC-19 row 1
    r = reg([("haul", "haul"), ("hall", "hall")], ["haul", "hall"])
    assert resolve("Hall", r) == Area("hall", "hall")


def test_alias_case_is_ignored_against_a_same_sounding_name() -> None:  # AC-19 row 1
    r = reg([("haul", "haul"), ("hw", "hallway")], ["haul", "hw"], {"Hall": "hw"})
    assert resolve("hall", r) == Area("hw", "hallway", ("Hall",))


@pytest.mark.parametrize("order", [("b1", "b2"), ("b2", "b1")])
def test_near_miss_of_a_numbered_area_picks_that_number(
    order: tuple[str, str],
) -> None:  # AC-19
    names = {"b1": "Bedroom 1", "b2": "Bedroom 2"}
    r = reg([(i, names[i]) for i in order], ["b1", "b2"])
    assert resolve("bed room 2", r) == Area("b2", "Bedroom 2")


@pytest.mark.parametrize("order", [("b11", "b12"), ("b12", "b11")])
def test_near_miss_of_a_two_digit_number_picks_that_number(
    order: tuple[str, str],
) -> None:  # AC-19
    names = {"b11": "Bedroom 11", "b12": "Bedroom 12"}
    r = reg([(i, names[i]) for i in order], ["b11", "b12"])
    assert resolve("bed room 12", r) == Area("b12", "Bedroom 12")


def test_number_word_said_matches_the_digit_in_the_name() -> None:  # AC-19
    r = reg([("b1", "Bedroom 1"), ("b2", "Bedroom 2")], ["b1", "b2"])
    assert resolve("bed room two", r) == Area("b2", "Bedroom 2")


def test_digit_in_an_alias_counts_too() -> None:  # AC-19
    r = reg(
        [("g1", "guest suite"), ("g2", "spare")],
        ["g1", "g2"],
        {"Room 2": "g2", "Room 1": "g1"},
    )
    assert resolve("rum 2", r) == Area("g2", "spare", ("Room 2",))


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("bed room 21", "b21"),
        ("bed room 105", "b105"),
        ("bed room 20", "b20"),
        ("bed room 19", "b19"),
    ],
)
def test_larger_numbers_tell_areas_apart(heard: str, want: str) -> None:  # AC-19
    names = {
        "b12": "Bedroom 12",
        "b31": "Bedroom 31",
        "b21": "Bedroom 21",
        "b20": "Bedroom 20",
        "b19": "Bedroom 19",
        "b150": "Bedroom 150",
        "b105": "Bedroom 105",
    }
    r = reg(list(names.items()), list(names))
    assert resolve(heard, r) == Area(want, names[want])


@pytest.mark.parametrize("order", [("f1", "f2"), ("f2", "f1")])
def test_every_number_in_a_name_counts(order: tuple[str, str]) -> None:  # AC-19
    names = {"f1": "Floor 2 Bedroom 1", "f2": "Floor 2 Bedroom 2"}
    r = reg([(i, names[i]) for i in order], ["f1", "f2"])
    assert resolve("floor 2 bed room 2", r) == Area("f2", names["f2"])


@pytest.mark.parametrize("order", [("b1", "b2"), ("b2", "b1")])
@pytest.mark.parametrize("heard", ["bedroom 3", "bedroom three"])
def test_a_number_that_no_area_has_matches_nothing(
    heard: str, order: tuple[str, str]
) -> None:
    names = {"b1": "Bedroom 1", "b2": "Bedroom 2"}  # AC-19 row 4
    r = reg([(i, names[i]) for i in order], ["b1", "b2"])
    assert resolve(heard, r) is None


def test_a_number_said_does_not_match_an_area_without_one() -> None:  # AC-19 row 4
    r = reg([("g", "Guest Bedroom"), ("k", "Kitchen")], ["g", "k"])
    assert resolve("bedroom 2", r) is None


# already passing: guards that a number not said never blocks a match
def test_no_number_said_still_matches_a_numbered_area() -> None:  # AC-19
    r = reg([("b2", "Bedroom 2"), ("k", "Kitchen")], ["b2", "k"])
    assert resolve("bed room", r) == Area("b2", "Bedroom 2")


def test_a_number_that_differs_from_the_matched_alias_matches_nothing() -> (
    None
):  # AC-19 row 4
    r = reg([("s", "spare"), ("k", "kitchen")], ["s", "k"], {"Room 2": "s"})
    assert resolve("rum 3", r) is None


# already passing: closes review gaps on the number comparison
@pytest.mark.parametrize("order", [("f1", "f2"), ("f2", "f1")])
def test_a_wrong_second_number_matches_nothing(
    order: tuple[str, str],
) -> None:  # AC-19 row 4
    names = {"f1": "Floor 2 Bedroom 1", "f2": "Floor 2 Bedroom 2"}
    r = reg([(i, names[i]) for i in order], ["f1", "f2"])
    assert resolve("floor 2 bedroom 3", r) is None


# already passing: closes review gaps on the number comparison
@pytest.mark.parametrize("heard", ["floor 3 bedroom 1", "floor 1 bedroom 2"])
def test_wrong_or_swapped_numbers_match_nothing(heard: str) -> None:  # AC-19 row 4
    r = reg([("f1", "Floor 2 Bedroom 1"), ("k", "Kitchen")], ["f1", "k"])
    assert resolve(heard, r) is None


# already passing: closes review gaps on the number comparison
def test_the_matched_alias_number_counts_not_the_names() -> None:  # AC-19 row 4
    r = reg([("s", "Bedroom 3"), ("k", "Kitchen")], ["s", "k"], {"Room 2": "s"})
    assert resolve("rum 2", r) == Area("s", "Bedroom 3", ("Room 2",))


# punctuation after a number word, as speech-to-text writes it
def test_a_number_word_with_punctuation_still_counts() -> None:  # AC-19 row 4
    r = reg([("b1", "Bedroom 1"), ("b2", "Bedroom 2")], ["b1", "b2"])
    assert resolve("bedroom three.", r) is None


def test_said_number_filters_candidates_before_scoring() -> None:  # AC-19 row 4
    r = reg(
        [("s", "Bedroom Suite"), ("r2", "Room 2"), ("k", "Kitchen")], ["s", "r2", "k"]
    )
    assert resolve("bedroom 2", r) == Area("r2", "Room 2")


# already passing: whole number list must be equal, not just contained
def test_a_name_with_more_numbers_than_said_matches_nothing() -> None:  # AC-19 row 4
    r = reg([("f2", "Floor 2 Bedroom 2"), ("k", "Kitchen")], ["f2", "k"])
    assert resolve("bedroom 2", r) is None


# already passing: the filter works per label (name or alias), not per area
def test_a_labels_own_number_counts_not_the_areas_other_labels() -> None:  # AC-19 row 4
    r = reg([("s", "Bedroom Suite"), ("r2", "Room 2")], ["s", "r2"], {"Den 2": "s"})
    assert resolve("bedroom 2", r) == Area("r2", "Room 2")


def test_a_shared_number_does_not_carry_an_unrelated_name() -> (
    None
):  # AC-19 row 4, AC-9
    r = reg([("b", "Bedroom"), ("o3", "Office 3")], ["b", "o3"])
    assert resolve("bedroom 3", r) is None


def test_a_shared_number_does_not_match_another_unrelated_pair() -> (
    None
):  # AC-19 row 4, AC-9
    r = reg([("a2", "Attic 2"), ("k", "Kitchen")], ["a2", "k"])
    assert resolve("garage 2", r) is None


# already passing: a number said in words drops out of the comparison too
def test_a_shared_number_word_does_not_carry_an_unrelated_name() -> None:  # AC-19 row 4
    r = reg([("l2", "Loft 2"), ("k", "Kitchen")], ["l2", "k"])
    assert resolve("hall two", r) is None


# already passing: with no number said, numbers in names still count in the comparison
def test_numbers_in_names_still_count_when_none_is_said() -> None:  # AC-19
    r = reg([("o", "Offices"), ("o3", "Office 3")], ["o", "o3"])
    assert resolve("office", r) == Area("o", "Offices")
