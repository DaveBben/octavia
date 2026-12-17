import asyncio
from collections.abc import AsyncIterator, Iterable

import numpy as np
import pytest
import torch

from octavia.audio import FRAME_SAMPLES, AudioIn, Frame, Player
from octavia.listener import Utterance, Utterances, Vad, default_vad, utterances
from octavia.wake import WakeDetector

START = 100.0
FRAME_S = 0.08


def frame(number: int) -> Frame:
    """An 80 ms frame whose every sample is its number, so it can be told apart."""
    return np.full(FRAME_SAMPLES, number, dtype=np.int16)


def numbers(audio: Frame) -> list[int]:
    """Which frames, by number, make up this audio."""
    return [int(n) for n in audio.reshape(-1, FRAME_SAMPLES)[:, 0]]


def spans(*parts: range) -> set[int]:
    return {n for part in parts for n in part}


def quiet_after(last: int) -> list[int]:
    """The 7 quiet frames (560 ms) after the last word that end an utterance, kept
    in it so streaming speech to text can finish that word (owner, 2026-12-17)."""
    return list(range(last + 1, last + 8))


class FakeClock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        return self.now


class FakeAudio(AudioIn):
    """`count` frames numbered from 0, each arriving 80 ms after the last."""

    def __init__(self, count: int, clock: FakeClock) -> None:
        self.count = count
        self.clock = clock

    async def frames(self) -> AsyncIterator[Frame]:
        for number in range(self.count):
            self.clock.now = START + number * FRAME_S
            yield frame(number)


class FakeWake(WakeDetector):
    def __init__(self, hits: Iterable[int]) -> None:
        self.hits = set(hits)
        self.fed: list[int] = []

    def feed(self, audio: Frame) -> bool:
        self.fed.append(int(audio[0]))
        return int(audio[0]) in self.hits


def vad_for(speech: set[int]) -> Vad:
    return lambda audio: int(audio[0]) in speech


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr("octavia.listener.monotonic", fake)
    return fake


def stream(
    count: int, speech: set[int], hits: Iterable[int], clock: FakeClock
) -> tuple[Utterances, FakeWake]:
    wake = FakeWake(hits)
    heard = utterances(FakeAudio(count, clock), wake, vad=vad_for(speech))
    return heard, wake


async def collect(heard: Utterances) -> list[Utterance]:
    return [utterance async for utterance in heard]


@pytest.mark.anyio
async def test_a_wake_word_said_last_keeps_the_words_before_it(
    clock: FakeClock,
) -> None:
    # "Turn on the living room, Octavia": speech from frame 20, the name ends at 39.
    heard, _ = stream(60, spans(range(20, 40)), [39], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(20, 40), *quiet_after(39)]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "speech",
    [
        pytest.param(spans(range(10, 41)), id="no pause after the name"),
        pytest.param(spans(range(10, 13), range(17, 41)), id="a pause after the name"),
    ],
)
async def test_a_wake_word_said_first_runs_on_to_the_end_of_the_request(
    clock: FakeClock, speech: set[int]
) -> None:
    # "Octavia (…) turn on the living room": the name ends at 12, the request at 40.
    heard, _ = stream(70, speech, [12, 13], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(10, 41), *quiet_after(40)]]


@pytest.mark.anyio
async def test_a_wake_word_said_in_the_middle_keeps_both_halves(
    clock: FakeClock,
) -> None:
    # "Could you, Octavia, turn on the living room lights"
    speech = spans(range(5, 10), range(11, 14), range(16, 36))
    heard, _ = stream(60, speech, [13], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(5, 36), *quiet_after(35)]]


@pytest.mark.anyio
async def test_talk_before_a_pause_of_500_ms_or_more_is_left_out(
    clock: FakeClock,
) -> None:
    # Earlier talk at 0-5, then 7 silent frames (560 ms), then the request.
    heard, _ = stream(60, spans(range(6), range(13, 26)), [20], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(13, 26), *quiet_after(25)]]


@pytest.mark.anyio
async def test_talk_before_a_pause_under_500_ms_is_kept(clock: FakeClock) -> None:
    # Same, but only 6 silent frames (480 ms) between the talk and the request.
    heard, _ = stream(60, spans(range(6), range(12, 26)), [20], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(26), *quiet_after(25)]]


@pytest.mark.anyio
async def test_it_goes_back_no_further_than_8_seconds(clock: FakeClock) -> None:
    heard, _ = stream(170, spans(range(150)), [149], clock)

    found = await collect(heard)

    assert numbers(found[0].audio) == [*range(50, 150), *quiet_after(149)]


@pytest.mark.anyio
async def test_an_utterance_is_cut_at_15_seconds_from_the_wake_hit(
    clock: FakeClock,
) -> None:
    # Talk that never stops: the name at 20, 15 s is 187.5 frames, so about 207.
    heard, _ = stream(400, spans(range(400)), [20], clock)

    found = await collect(heard)

    assert len(found) == 1
    ids = numbers(found[0].audio)
    assert ids[0] == 0
    assert ids[-1] in (20 + 187, 20 + 188)
    assert found[0].ended_at == pytest.approx(START + ids[-1] * FRAME_S)


# already passing: guards that the kept quiet stops at the 15 s cut; reading on
# through the quiet past the cut fails it.
@pytest.mark.anyio
async def test_the_quiet_after_the_last_word_is_cut_at_15_seconds_too(
    clock: FakeClock,
) -> None:
    # The name at 20, talk to 204, then quiet: the cap (207 or 208) comes before
    # the 7 quiet frames end, and nothing after the cap is kept.
    heard, _ = stream(400, spans(range(205)), [20], clock)

    found = await collect(heard)

    assert numbers(found[0].audio)[-1] in (20 + 187, 20 + 188)
    assert found[0].ended_at == pytest.approx(START + 204 * FRAME_S)


@pytest.mark.anyio
async def test_a_request_after_the_name_is_cut_at_15_seconds_too(
    clock: FakeClock,
) -> None:
    speech = spans(range(10, 13), range(43, 400))
    heard, _ = stream(400, speech, [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    joined = await heard.follow_up(first)

    assert joined is not None
    ids = numbers(joined.audio)
    assert ids[:11] == [10, 11, 12, *quiet_after(12), 43]
    # Cut 15 s after the name at 12, not 15 s after the request began at 43.
    assert ids[-1] in (12 + 187, 12 + 188)


@pytest.mark.anyio
async def test_a_second_request_does_not_reach_back_into_the_first(
    clock: FakeClock,
) -> None:
    # The first ends at 20 (its 7 silent frames are 21-27); the second is said
    # straight after, name last, and is not heard until 55.
    speech = spans(range(10, 21), range(28, 56))
    heard, _ = stream(100, speech, [20, 55], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [*range(10, 21), *quiet_after(20)],
        [*range(28, 56), *quiet_after(55)],
    ]


@pytest.mark.anyio
async def test_a_late_wake_hit_does_not_wait_another_500_ms(clock: FakeClock) -> None:
    # The name ends at 39 but the detector fires at 45, 6 silent frames later.
    # One more silent frame ends it, so the talk at 47-50 is not part of it.
    heard, _ = stream(80, spans(range(20, 40), range(47, 51)), [45], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(20, 40), *quiet_after(39)]]


@pytest.mark.anyio
async def test_one_wake_word_gives_one_utterance_when_the_detector_keeps_firing(
    clock: FakeClock,
) -> None:
    # openWakeWord's score stays above the threshold for several frames after
    # the name, here to frame 50, past the end of the utterance at 46. That is
    # one name. A name after the score has dropped (110) is a new utterance.
    speech = spans(range(20, 40), range(100, 111))
    heard, _ = stream(130, speech, [*range(39, 51), 110], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [*range(20, 40), *quiet_after(39)],
        [*range(100, 111), *quiet_after(110)],
    ]


@pytest.mark.anyio
async def test_a_score_that_dips_for_a_moment_and_rises_again_is_still_one_name(
    clock: FakeClock,
) -> None:
    # Hits to 45, nothing at 46 (where the utterance ends), hits again at 47-48.
    hits = [*range(39, 46), 47, 48]
    heard, _ = stream(80, spans(range(20, 40)), hits, clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(20, 40), *quiet_after(39)]]


@pytest.mark.anyio
async def test_no_request_is_waited_for_after_an_utterance_that_was_cut(
    clock: FakeClock,
) -> None:
    heard, _ = stream(400, spans(range(10, 400)), [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    assert await heard.follow_up(first) is None


# already passing: it guards the cap running out during the 5 s wait.
@pytest.mark.anyio
async def test_no_request_is_taken_when_the_cap_runs_out_during_the_wait(
    clock: FakeClock,
) -> None:
    # The name at 12, talk on to 149; the cap is at 199, and the next speech
    # (210) comes after it, though inside 5 s of the end of the first utterance.
    heard, _ = stream(400, spans(range(10, 150), range(210, 260)), [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    assert await heard.follow_up(first) is None


# already passing: it guards the cap's count being per utterance, not from the
# first wake hit ever.
@pytest.mark.anyio
async def test_a_later_utterance_gets_its_own_15_seconds(clock: FakeClock) -> None:
    speech = spans(range(10, 13), range(300, 331))
    heard, _ = stream(345, speech, [12, 300], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [10, 11, 12, *quiet_after(12)],
        [*range(300, 331), *quiet_after(330)],
    ]


@pytest.mark.anyio
async def test_a_hit_6_frames_after_the_last_one_is_still_the_same_name(
    clock: FakeClock,
) -> None:
    # Hits to 45, then 6 quiet frames (46-51), then a hit at 52.
    hits = [*range(39, 46), 52]
    heard, _ = stream(80, spans(range(20, 40)), hits, clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(20, 40), *quiet_after(39)]]


@pytest.mark.anyio
async def test_a_hit_7_frames_after_the_last_one_is_a_new_name(
    clock: FakeClock,
) -> None:
    # Hits to 45, then 7 quiet frames (46-52), then a hit at 53 with speech.
    hits = [*range(39, 46), 53]
    speech = spans(range(20, 40), range(53, 61))
    heard, _ = stream(90, speech, hits, clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [*range(20, 40), *quiet_after(39)],
        [*range(53, 61), *quiet_after(60)],
    ]


@pytest.mark.anyio
async def test_a_name_in_the_first_second_after_starting_is_heard(
    clock: FakeClock,
) -> None:
    heard, _ = stream(40, spans(range(11)), [3], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(11), *quiet_after(10)]]


@pytest.mark.anyio
async def test_a_name_said_while_the_first_request_is_still_being_handled_is_heard(
    clock: FakeClock,
) -> None:
    # The first ends at 27; the second adult says the name again at 38.
    speech = spans(range(10, 21), range(32, 51))
    heard, _ = stream(80, speech, [12, 38], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [*range(10, 21), *quiet_after(20)],
        [*range(32, 51), *quiet_after(50)],
    ]


@pytest.mark.anyio
async def test_the_utterance_ends_after_500_ms_of_silence(clock: FakeClock) -> None:
    # Speech 10-30, then 7 silent frames (560 ms): the late talk at 38 is not part of it.
    speech = spans(range(10, 31), range(38, 46))
    heard, _ = stream(70, speech, [10], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(10, 31), *quiet_after(30)]]


@pytest.mark.anyio
async def test_a_pause_under_500_ms_does_not_end_the_utterance(
    clock: FakeClock,
) -> None:
    # Speech 10-30, then 6 silent frames (480 ms), then more talk to 45.
    speech = spans(range(10, 31), range(37, 46))
    heard, _ = stream(70, speech, [10], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(10, 46), *quiet_after(45)]]


@pytest.mark.anyio
async def test_an_utterance_holds_the_quiet_after_its_last_word_but_ends_at_that_word(
    clock: FakeClock,
) -> None:
    # A bare "Octavia." at 25-31: cut at its last speech frame, the server's
    # streaming speech to text gave "Octav" (room test, owner 2026-12-17).
    heard, _ = stream(50, spans(range(25, 32)), [31], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(25, 39)]]
    assert found[0].ended_at == pytest.approx(START + 31 * FRAME_S)


@pytest.mark.anyio
async def test_a_request_after_a_bare_name_holds_the_quiet_after_its_last_word_too(
    clock: FakeClock,
) -> None:
    # The name at 25-31, the request at 60-75, then quiet to the end at 100.
    heard, _ = stream(100, spans(range(25, 32), range(60, 76)), [31], clock)
    first = await anext(heard)
    await collect(heard)

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [*range(25, 39), *range(60, 83)]
    assert joined.ended_at == pytest.approx(START + 75 * FRAME_S)


@pytest.mark.anyio
async def test_it_says_when_the_name_was_heard_and_when_the_speech_ended(
    clock: FakeClock,
) -> None:
    heard, _ = stream(70, spans(range(10, 31)), [12], clock)

    found = await collect(heard)

    assert found[0].detected_at == pytest.approx(START + 12 * FRAME_S)
    assert found[0].ended_at == pytest.approx(START + 30 * FRAME_S)


# already passing: replaces a clip guard the retrained model broke; an ended_at
# stretched to the hit fails it.
@pytest.mark.anyio
async def test_a_name_heard_after_the_last_word_ends_the_utterance_before_it_was_heard(
    clock: FakeClock,
) -> None:
    # "Turn on the living room, Octavia." with the name heard on frame 31, the
    # quiet frame after the last word, 30.
    heard, _ = stream(70, spans(range(10, 31)), [31], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(10, 31), *quiet_after(30)]]
    assert found[0].detected_at == pytest.approx(START + 31 * FRAME_S)
    assert found[0].ended_at == pytest.approx(START + 30 * FRAME_S)


@pytest.mark.anyio
async def test_speech_without_the_wake_word_gives_nothing(clock: FakeClock) -> None:
    heard, _ = stream(60, spans(range(5, 50)), [], clock)

    assert await collect(heard) == []


@pytest.mark.anyio
async def test_each_time_the_name_is_heard_gives_its_own_utterance(
    clock: FakeClock,
) -> None:
    speech = spans(range(10, 21), range(40, 51))
    heard, _ = stream(80, speech, [20, 50], clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [
        [*range(10, 21), *quiet_after(20)],
        [*range(40, 51), *quiet_after(50)],
    ]


@pytest.mark.anyio
async def test_the_wake_detector_sees_every_frame_once_in_order(
    clock: FakeClock,
) -> None:
    heard, wake = stream(80, spans(range(10, 31)), [12], clock)

    await collect(heard)

    assert wake.fed == list(range(80))


# After a bare "Octavia" (frames 10-12), the 7 silent frames 13-19 end the first
# utterance, so the 5 s of waiting for the request starts at frame 20.


@pytest.mark.anyio
async def test_a_request_after_a_pause_is_joined_to_the_name(clock: FakeClock) -> None:
    # The request has a short pause of its own, 51-53, which stays in.
    speech = spans(range(10, 13), range(43, 51), range(54, 61))
    heard, _ = stream(100, speech, [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(43, 61),
        *quiet_after(60),
    ]
    assert joined.detected_at == pytest.approx(first.detected_at)
    assert joined.ended_at == pytest.approx(START + 60 * FRAME_S)


@pytest.mark.anyio
async def test_the_request_after_a_name_ends_after_500_ms_of_silence(
    clock: FakeClock,
) -> None:
    # The request at 43-50, then 7 quiet frames (51-57), then talk at 58-61.
    speech = spans(range(10, 13), range(43, 51), range(58, 62))
    heard, _ = stream(100, speech, [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(43, 51),
        *quiet_after(50),
    ]


@pytest.mark.anyio
async def test_a_request_just_inside_5_seconds_after_the_name_is_accepted(
    clock: FakeClock,
) -> None:
    # 62 silent frames (4.96 s) after frame 19, then the request at 82-90.
    heard, _ = stream(120, spans(range(10, 13), range(82, 91)), [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(82, 91),
        *quiet_after(90),
    ]


@pytest.mark.anyio
async def test_a_request_after_5_seconds_is_not_waited_for(clock: FakeClock) -> None:
    # 63 silent frames (5.04 s) after frame 19, then speech at 83.
    heard, _ = stream(120, spans(range(10, 13), range(83, 91)), [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    assert await heard.follow_up(first) is None


@pytest.mark.anyio
async def test_no_request_is_taken_for_an_utterance_this_listener_did_not_hear(
    clock: FakeClock,
) -> None:
    speech = spans(range(10, 13), range(43, 51))
    heard, _ = stream(100, speech, [12], clock)
    first = await anext(heard)
    await collect(heard)
    stranger = Utterance(first.audio.copy(), first.detected_at, first.ended_at)

    assert await heard.follow_up(stranger) is None


@pytest.mark.anyio
async def test_no_request_before_the_stream_ends_gives_none(clock: FakeClock) -> None:
    heard, _ = stream(40, spans(range(10, 13)), [12], clock)
    first = await anext(heard)
    await collect(heard)  # the one loop that reads the audio

    assert await heard.follow_up(first) is None


@pytest.mark.anyio
async def test_listening_goes_on_after_a_request_that_never_came(
    clock: FakeClock,
) -> None:
    speech = spans(range(10, 13), range(100, 111))
    heard, _ = stream(130, speech, [12, 110], clock)
    first = await anext(heard)
    later = await anext(heard)  # the one loop reads on, past the 5 s wait

    assert await heard.follow_up(first) is None
    assert numbers(later.audio) == [*range(100, 111), *quiet_after(110)]


@pytest.mark.anyio
async def test_the_wake_detector_still_sees_every_frame_while_it_waits(
    clock: FakeClock,
) -> None:
    speech = spans(range(10, 13), range(43, 51))
    heard, wake = stream(80, speech, [12], clock)
    first = await anext(heard)

    await collect(heard)
    await heard.follow_up(first)

    assert wake.fed == list(range(80))


class LiveAudio(FakeAudio):
    """FakeAudio that waits for each frame, as the real mic does, so two
    readers of it would overlap."""

    async def frames(self) -> AsyncIterator[Frame]:
        async for audio in super().frames():
            await asyncio.sleep(0)
            yield audio


class QuietRoom(LiveAudio):
    """LiveAudio whose mic then stays open with nothing more to hear, as a live one does."""

    async def frames(self) -> AsyncIterator[Frame]:
        async for audio in super().frames():
            yield audio
        await asyncio.Event().wait()
        yield frame(-1)  # never reached: makes this an async generator


class ReplyingAudio(FakeAudio):
    """As FakeAudio, with Octavia's speaker playing a reply over the frames in `replying`."""

    def __init__(
        self,
        count: int,
        clock: FakeClock,
        player: Player,
        replying: set[int],
        ended_at: float | None = None,
    ) -> None:
        super().__init__(count, clock)
        self.player = player
        self.replying = replying
        self.ended_at = ended_at

    async def frames(self) -> AsyncIterator[Frame]:
        async for audio in super().frames():
            playing = int(audio[0]) in self.replying
            if self.player.playing and not playing:
                # Unless told, it ended halfway between the reply's last frame and this.
                halfway = self.clock.now - FRAME_S / 2
                self.player.ended_at = (
                    halfway if self.ended_at is None else self.ended_at
                )
            self.player.playing = playing
            yield audio


def replying_stream(
    count: int,
    speech: set[int],
    hits: Iterable[int],
    replying: set[int],
    clock: FakeClock,
) -> Utterances:
    # The VAD hears the reply as speech too, as a mic with no echo cancellation does.
    player = Player("octavia-speaker")
    audio = ReplyingAudio(count, clock, player, replying)
    return utterances(
        audio,
        FakeWake(hits),
        vad=vad_for(speech | replying),
        player=player,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("echo_tail_ms", "kept"),
    [(300, range(19, 40)), (250, range(18, 40))],
    ids=["tail_300_ms", "tail_250_ms"],
)
async def test_frames_within_the_echo_tail_after_a_reply_are_echo_and_after_it_speech(
    clock: FakeClock, echo_tail_ms: int, kept: range
) -> None:
    # A reply plays over frames 10-14 and ends 40 ms before frame 15 is read, so
    # frames 15-19 come 0.04, 0.12, 0.20, 0.28 and 0.36 s after it. Talk runs on
    # from 10 to the name at 39: the late tail of the reply is never kept.
    player = Player("octavia-speaker")
    replying = set(range(10, 15))
    heard = utterances(
        ReplyingAudio(60, clock, player, replying),
        FakeWake([39]),
        vad=vad_for(spans(range(10, 40)) | replying),
        player=player,
        echo_tail_ms=echo_tail_ms,
    )

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*kept, *quiet_after(39)]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("replying", "kept"),
    [
        (spans(range(15, 21)), range(21, 40)),
        (spans(range(25, 29)), range(29, 40)),
        (spans(range(15, 18), range(25, 28)), range(28, 40)),
    ],
    ids=["reply_at_15_to_20", "reply_at_25_to_28", "two_replies"],
)
async def test_the_pre_roll_never_reaches_back_before_the_end_of_the_last_reply(
    clock: FakeClock, replying: set[int], kept: range
) -> None:
    # Talk from frame 10 with the name last (39); replies play over part of it.
    heard = replying_stream(60, spans(range(10, 40)), [39], replying, clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*kept, *quiet_after(39)]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("replying", "kept"),
    [(range(12, 17), [*range(17, 31), *quiet_after(30)]), (range(12, 21), [])],
    ids=["reply_ends_just_after_the_name", "reply_runs_on_over_560_ms"],
)
async def test_a_name_said_over_a_reply_is_dropped_with_it(
    clock: FakeClock, replying: range, kept: list[int]
) -> None:
    # "Octavia, turn off the kitchen" at 10-30, the name heard at 15, while a reply
    # plays from 12: only what follows the reply is kept, and it has no name. A
    # reply counts as quiet, so one still playing 7 frames after the name ends the
    # utterance with nothing (decided myself: the words after hold no name anyway).
    heard = replying_stream(60, spans(range(10, 31)), [15], set(replying), clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [kept]


@pytest.mark.anyio
async def test_a_hit_on_a_reply_with_nothing_said_after_it_gives_empty_audio(
    clock: FakeClock,
) -> None:
    # The detector fires on the reply itself (13); the room is quiet after it.
    heard = replying_stream(60, set(), [13], set(range(8, 21)), clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[]]
    assert found[0].detected_at == found[0].ended_at == START + 13 * FRAME_S


@pytest.mark.anyio
@pytest.mark.parametrize(
    "talk", [set(), spans(range(2, 10))], ids=["silence_before", "talk_before"]
)
async def test_a_hit_on_a_short_reply_with_quiet_after_it_gives_empty_audio(
    clock: FakeClock, talk: set[int]
) -> None:
    # The detector fires on the reply's last frame (13); the 7 quiet frames that
    # end it are the room's, not the reply's: still nothing was said after it.
    heard = replying_stream(60, talk, [13], set(range(10, 14)), clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[]]
    assert found[0].detected_at == found[0].ended_at == START + 13 * FRAME_S


# already passing: guards that only a reply makes a speechless hit empty; with no
# reply it still goes to speech to text, as before the echo rule.
@pytest.mark.anyio
async def test_a_hit_with_no_speech_and_no_reply_still_sends_a_frame(
    clock: FakeClock,
) -> None:
    heard = replying_stream(60, set(), [13], set(), clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[13]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("replying", "kept"),
    [
        # The quiet after the last word keeps no reply: 31, then 35-37.
        (range(32, 35), [*range(10, 32), 35, 36, 37]),
        (range(20, 25), [*range(10, 20), *range(25, 41), *quiet_after(40)]),
        (range(13, 18), [*range(10, 13), *range(18, 41), *quiet_after(40)]),
    ],
    ids=["after_the_last_word", "in_the_middle", "on_the_frame_after_the_name"],
)
async def test_a_reply_after_the_name_is_left_out_and_what_came_before_it_kept(
    clock: FakeClock, replying: range, kept: list[int]
) -> None:
    # "Octavia, turn on the living room" from 10, the name heard at 12; a reply
    # (the last request's, after its switching) plays later in the utterance.
    speech = spans(range(10, 31)) if replying.start > 30 else spans(range(10, 41))
    heard = replying_stream(70, speech, [12], set(replying), clock)

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [kept]


@pytest.mark.anyio
async def test_a_follow_up_takes_no_reply_and_nothing_from_before_it(
    clock: FakeClock,
) -> None:
    # A bare name (10-12), then a reply plays (20-35), then the request (40-50):
    # the follow-up takes only the request, not the reply nor the name before it.
    heard = replying_stream(
        100, spans(range(10, 13), range(40, 51)), [12], set(range(20, 36)), clock
    )
    first = await anext(heard)
    await collect(heard)

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [*range(40, 51), *quiet_after(50)]


@pytest.mark.anyio
async def test_the_request_after_a_name_is_taken_while_the_loop_keeps_listening(
    clock: FakeClock,
) -> None:
    # The name at 10-12, the request at 43-50, a second name at 70-80. The
    # request is asked for while the loop is still reading, before it has
    # reached the request (AC-20: the loop reads on while a request is handled).
    speech = spans(range(10, 13), range(43, 51), range(70, 81))
    wake = FakeWake([12, 80])
    heard = utterances(LiveAudio(100, clock), wake, vad=vad_for(speech))
    first = await anext(heard)
    reading = asyncio.create_task(collect(heard))

    joined = await heard.follow_up(first)
    rest = await reading

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(43, 51),
        *quiet_after(50),
    ]
    assert [numbers(u.audio) for u in rest] == [[*range(70, 81), *quiet_after(80)]]
    assert wake.fed == list(range(100))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("speech", "hits"),
    [
        # "Octavia, turn on the living room" at 43-61, with the name in it (hit
        # at 47): the loop also gives it as its own utterance, which the handler
        # skips because this follow-up took its audio.
        (spans(range(10, 13), range(43, 62)), [12, 47]),
        # As above, then two more names, all heard before the handler asks.
        (
            spans(range(10, 13), range(43, 62), range(85, 93), range(105, 113)),
            [12, 47, 90, 110],
        ),
        # A false wake on a sound that is no speech comes between the two.
        (spans(range(10, 13), range(43, 62)), [12, 25, 47]),
        # No name in the request, but the detector fires on it (hit at 50).
        (spans(range(10, 13), range(43, 62)), [12, 50]),
    ],
    ids=[
        "name_in_request",
        "two_names_after",
        "false_wake_between",
        "false_hit_in_request",
    ],
)
async def test_the_request_after_a_bare_name_is_taken_whatever_the_loop_also_heard(
    clock: FakeClock, speech: set[int], hits: list[int]
) -> None:
    heard, _ = stream(140, speech, hits, clock)
    first = await anext(heard)
    rest = await collect(heard)

    joined = await heard.follow_up(first)

    assert len(rest) == len(hits) - 1
    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(43, 62),
        *quiet_after(61),
    ]


@pytest.mark.anyio
async def test_a_follow_up_still_waiting_when_its_frames_are_no_longer_kept_gives_none(
    clock: FakeClock,
) -> None:
    # A bare name, then 4 more detector hits on sounds the VAD calls no speech:
    # the bare name's frames are let go while its follow-up waits for speech.
    heard = utterances(
        QuietRoom(100, clock),
        FakeWake([12, 22, 30, 38, 46]),
        vad=vad_for(spans(range(10, 13))),
    )
    first = await anext(heard)
    reading = asyncio.create_task(collect(heard))
    waiting = asyncio.create_task(heard.follow_up(first))

    done, _ = await asyncio.wait({waiting}, timeout=2)
    waiting.cancel()
    reading.cancel()
    await asyncio.gather(waiting, reading, return_exceptions=True)

    assert waiting in done, "follow_up never returned"
    assert waiting.result() is None


@pytest.mark.anyio
async def test_a_bare_name_gets_its_request_though_the_loop_has_heard_another_name_since(
    clock: FakeClock,
) -> None:
    # The name at 10-12, its request at 30-35, then a sound the detector takes
    # for a name at 60, all before the handler asks for the request.
    heard, _ = stream(100, spans(range(10, 13), range(30, 36)), [12, 60], clock)
    first = await anext(heard)
    await anext(heard)

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(30, 36),
        *quiet_after(35),
    ]


@pytest.mark.anyio
async def test_a_pause_of_6_frames_inside_the_request_after_a_name_keeps_it_going(
    clock: FakeClock,
) -> None:
    # The request at 43-50, 6 quiet frames (51-56), more of it at 57-60.
    speech = spans(range(10, 13), range(43, 51), range(57, 61))
    heard, _ = stream(100, speech, [12], clock)
    first = await anext(heard)
    await collect(heard)

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(43, 61),
        *quiet_after(60),
    ]


@pytest.mark.anyio
async def test_a_request_that_begins_on_the_first_frame_after_the_name_ends_is_kept_whole(
    clock: FakeClock,
) -> None:
    # The name's utterance ends with its 7 quiet frames, 13-19; the request
    # begins straight after, at 20.
    heard, _ = stream(60, spans(range(10, 13), range(20, 28)), [12], clock)
    first = await anext(heard)
    await collect(heard)

    joined = await heard.follow_up(first)

    assert joined is not None
    assert numbers(joined.audio) == [
        *range(10, 13),
        *quiet_after(12),
        *range(20, 28),
        *quiet_after(27),
    ]


class FakeSilero:
    """Stands in for the Silero model: records each chunk, answers a fixed score."""

    def __init__(self, score: float) -> None:
        self.score = score
        self.chunks: list[list[float]] = []
        self.rates: list[int] = []

    def __call__(self, chunk: torch.Tensor, rate: int) -> "FakeSilero":
        self.chunks.append([float(v) for v in chunk])
        self.rates.append(rate)
        return self

    def item(self) -> float:
        return self.score


@pytest.mark.parametrize(("score", "speech"), [(0.95, True), (0.05, False)])
def test_the_default_vad_calls_a_frame_speech_when_silero_scores_it_high(
    monkeypatch: pytest.MonkeyPatch, score: float, *, speech: bool
) -> None:
    monkeypatch.setattr(
        "octavia.listener.load_silero_vad", lambda **_: FakeSilero(score)
    )
    vad = default_vad()

    assert vad(frame(5)) is speech


class ScriptedSilero:
    """Answers one score per chunk, in order."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = list(scores)
        self.last = 0.0

    def __call__(self, _chunk: torch.Tensor, _rate: int) -> "ScriptedSilero":
        self.last = self.scores.pop(0)
        return self

    def item(self) -> float:
        return self.last


def test_a_frame_is_speech_when_any_part_of_it_scores_high(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An 80 ms frame is 2 chunks, then 3 (the leftover 256 samples carry over).
    model = ScriptedSilero([0.8, 0.1, 0.1, 0.8, 0.1])
    monkeypatch.setattr("octavia.listener.load_silero_vad", lambda **_: model)
    vad = default_vad()

    assert [vad(frame(1)), vad(frame(2))] == [True, True]


def test_the_default_vad_feeds_silero_16khz_chunks_of_512_samples_as_floats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeSilero(0.5)
    monkeypatch.setattr("octavia.listener.load_silero_vad", lambda **_: model)
    vad = default_vad()
    ramp = np.arange(5 * FRAME_SAMPLES, dtype=np.int16) * 4 - 12000
    for i in range(5):
        vad(ramp[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES])

    assert set(model.rates) == {16000}
    assert [len(chunk) for chunk in model.chunks] == [512] * 12
    fed = np.concatenate([np.array(chunk) for chunk in model.chunks])
    np.testing.assert_allclose(fed, ramp[: 12 * 512] / 32768, atol=1e-6)


# already passing: with no speech in it, silence stays "not speech"; it guards that
# the real bundled Silero model loads and runs on 80 ms frames without a download.
def test_the_real_silero_model_hears_silence_as_not_speech() -> None:
    vad = default_vad()

    assert [vad(np.zeros(FRAME_SAMPLES, dtype=np.int16)) for _ in range(6)] == [
        False
    ] * 6


# already passing: written after the code; a strict < at the echo tail fails it.
@pytest.mark.anyio
async def test_a_frame_read_exactly_echo_tail_ms_after_a_reply_is_echo(
    clock: FakeClock,
) -> None:
    # A reply over frames 10-11 ends exactly 250 ms before frame 15 is read (the
    # owner, 2026-12-14: "within" includes the edge). Talk runs from 12 to the
    # name at 39: frame 15 is the last kept out.
    player = Player("octavia-speaker")
    replying = {10, 11}
    ended_at = START + 15 * FRAME_S - 0.25
    heard = utterances(
        ReplyingAudio(60, clock, player, replying, ended_at),
        FakeWake([39]),
        vad=vad_for(spans(range(12, 40)) | replying),
        player=player,
        echo_tail_ms=250,
    )

    found = await collect(heard)

    assert (START + 15 * FRAME_S) - ended_at == 0.25  # what this test needs
    assert [numbers(u.audio) for u in found] == [[*range(16, 40), *quiet_after(39)]]


@pytest.mark.anyio
async def test_the_pre_roll_reaching_back_over_a_short_reply_keeps_none_of_its_tail(
    clock: FakeClock,
) -> None:
    # Talk on 3-9, a short reply over 10-11, its tail on 12-15 (0.04-0.28 s after
    # it, inside 300 ms) and talk again from 16 (0.36 s) to the name at 39. The
    # tail is quiet and too short to end the talk: only marking it echo cuts it.
    player = Player("octavia-speaker")
    replying = {10, 11}
    heard = utterances(
        ReplyingAudio(60, clock, player, replying),
        FakeWake([39]),
        vad=vad_for(spans(range(3, 10)) | spans(range(16, 40)) | replying),
        player=player,
        echo_tail_ms=300,
    )

    found = await collect(heard)

    assert [numbers(u.audio) for u in found] == [[*range(16, 40), *quiet_after(39)]]
