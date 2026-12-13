import contextlib
from collections.abc import Iterator

import pytest


@pytest.fixture
def connected() -> Iterator[None]:
    # ruleid: no-suppress-in-tests
    with contextlib.suppress(OSError):
        pass
    yield


def test_swallows() -> None:
    # ruleid: no-suppress-in-tests
    with contextlib.suppress(ValueError):
        int("x")
    assert True


class FakeServer:
    def stop(self) -> None:
        # ok: no-suppress-in-tests
        with contextlib.suppress(OSError):
            pass
