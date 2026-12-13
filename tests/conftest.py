"""Shared pytest configuration.

Hypothesis profiles. Without a registered profile the suite runs Hypothesis's
default (100 examples, a 200ms per-example deadline), which is slow enough to
discourage property tests locally and shallow enough to miss things in CI. Two
profiles split that: a fast one for the edit-test-edit loop, a thorough one for
the gate.

Selected with the HYPOTHESIS_PROFILE environment variable; the CI workflow sets
it to "ci". A property test that fails only under the ci profile is still a real
failure: reproduce it locally with

    HYPOTHESIS_PROFILE=ci uv run pytest path/to/test.py

Two checks on every test. A passing test that takes over a second fails, unless
it is marked slow: a slow suite is run less often, and nearly always the test is
sitting out a real timeout it could have been handed a short one for. And an
anyio test that leaves a task running when it ends fails.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Generator, Iterator

import pytest
from hypothesis import HealthCheck, settings

# Enough examples to catch the obvious edge cases without slowing the loop.
settings.register_profile("dev", max_examples=20)

# deadline=None: CI runners are noisy neighbours, and a per-example timeout
# turns that noise into a flaky failure that says nothing about the code.
# The example count, not the clock, is what makes this profile thorough.
settings.register_profile(
    "ci",
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "dev"))

SLOW_TEST_S = 1.0


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Fail a passing test that took over SLOW_TEST_S, unless it is marked slow."""
    report = yield
    # Not timed: Hypothesis tests, whose time is the example count; mutmut's
    # runs, which are slower by design; and ./check --full's runs under load.
    untimed = (
        item.get_closest_marker("slow")
        or item.get_closest_marker("hypothesis")
        or "MUTANT_UNDER_TEST" in os.environ
        or os.getenv("TEST_BUDGET") == "off"
    )
    if (
        call.when == "call"
        and report.passed
        and call.duration > SLOW_TEST_S
        and not untimed
    ):
        report.outcome = "failed"
        report.longrepr = (
            f"passed, but took {call.duration:.1f} s; the budget is {SLOW_TEST_S:.0f} s. "
            "Pass the code a shorter timeout or a clock the test controls. Mark it "
            "@pytest.mark.slow only when the wait itself is what is tested."
        )
    return report


@pytest.fixture
async def _leak_check() -> AsyncIterator[None]:
    before = asyncio.all_tasks()
    yield
    await asyncio.sleep(0.05)  # let cancellations land
    left = [
        task
        for task in asyncio.all_tasks() - before
        # anyio's own runner task outlives the test.
        if not task.done() and "TestRunner" not in repr(task.get_coro())
    ]
    assert not left, (
        f"tasks still running after the test: {left}. Cancel and await each "
        "task the test or its fake started."
    )


@pytest.fixture(autouse=True)
def _no_leaked_tasks(request: pytest.FixtureRequest) -> None:
    """Fail an anyio test that leaves a task running.

    Only for anyio tests: the check must run on the test's own event loop, and
    a project with no async code never requests the async fixture.
    """
    if "anyio_backend" in request.fixturenames:
        request.getfixturevalue("_leak_check")


@pytest.fixture
def restore_root_logging() -> Iterator[None]:
    """Snapshot and restore the root logger so setup_logging can't leak state."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    try:
        yield
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
