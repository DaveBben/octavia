import time


def test_gives_up_within_a_window() -> None:
    started = time.monotonic()
    # ruleid: no-wall-clock-upper-bound
    assert 2.0 <= time.monotonic() - started < 2.5


def test_is_fast() -> None:
    started = time.perf_counter()
    # ruleid: no-wall-clock-upper-bound
    assert time.perf_counter() - started < 0.5


def test_waited_at_least() -> None:
    started = time.monotonic()
    # ok: no-wall-clock-upper-bound
    assert time.monotonic() - started >= 0.0
