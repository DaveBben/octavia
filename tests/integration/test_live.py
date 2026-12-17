"""The real model through llama-swap (spec §6 Testing: AC-3 text part, 7, 8, 18, 19).

Opt-in, since CI cannot reach the AI server; run by hand before merge:
OCTAVIA_LIVE_TEST=1 uv run pytest tests/integration/test_live.py -s

Each request goes through the real Handler as the household meets it: the rules
first, the real model when they can't read it, then the area resolver, against a
registry holding the row's areas. Each test runs again with the rules off, so the
model decides every row, the rows the rules read too, except the rows marked
`rules_decide`, which the rules answer by design. Only speech to text, Home Assistant and the
speaker are fakes. The requests and their expected results are in
tests/fixtures/live_requests.toml; llm_url and model are octavia.toml's.
"""

import os
import sys
import time
import tomllib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import numpy as np
import numpy.typing as npt
import pytest

from octavia.ha import SwitchResult
from octavia.handler import Handler
from octavia.intent import Intent, Interpreter, ModelUnavailableError
from octavia.listener import Utterance
from octavia.log import RequestLog
from octavia.registry import Area, Light, Registry

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / "octavia.toml").read_text())
REQUESTS = tomllib.loads(
    (ROOT / "tests" / "fixtures" / "live_requests.toml").read_text()
)
HOUSEHOLD: list[str] = REQUESTS["household"]["areas"]
SPEAKER_ROOM: str = REQUESTS["household"]["speaker_room"]
AC3_BAR = 38  # of 40 (AC-3)
TRIES = 3  # each row of the story's tables, every one must pass

pytestmark = [
    pytest.mark.skipif(
        os.getenv("OCTAVIA_LIVE_TEST") != "1",
        reason="needs the AI server: OCTAVIA_LIVE_TEST=1 to run",
    ),
    pytest.mark.allow_hosts([urlsplit(CONFIG["llm_url"]).hostname]),
    pytest.mark.live,
    pytest.mark.integration,
    pytest.mark.anyio,
    pytest.mark.slow,  # each request waits on the real model
]


def area_id(name: str) -> str:
    return name.lower().replace(" ", "_")


def lights_of(name: str) -> list[str]:
    return [f"light.{area_id(name)}_{n}" for n in (1, 2)]


def registry(names: list[str]) -> Registry:
    return Registry(
        areas=tuple(Area(area_id(n), n) for n in names),
        lights=tuple(Light(e, area_id(n)) for n in names for e in lights_of(n)),
    )


def utterance() -> Utterance:
    now = time.monotonic()  # the handler's clock, so the logged timings read true
    return Utterance(np.ones(1_600, dtype=np.int16), detected_at=now, ended_at=now)


@dataclass
class House:
    """Speech to text, Home Assistant, the speaker and the log, all fakes."""

    registry: Registry
    transcripts: list[str]  # what speech to text hears, utterance by utterance
    registry_read: bool = True
    # Every (entity_id, state) sent, so a light sent twice, or both ways, shows.
    switched: list[tuple[str, str]] = field(default_factory=list)
    logged: list[RequestLog] = field(default_factory=list)

    async def transcribe(self, _audio: npt.NDArray[np.int16]) -> str:
        return self.transcripts.pop(0)

    async def switch(
        self, entity_ids: list[str], state: Literal["on", "off"]
    ) -> SwitchResult:
        self.switched += [(e, state) for e in entity_ids]
        return SwitchResult(tuple(entity_ids), (), ())

    async def play(self, wav: Path) -> None:
        pass

    def record(self, entry: RequestLog) -> None:
        self.logged.append(entry)

    async def follow_up(self, _utt: Utterance) -> Utterance | None:
        """The request after a bare name, when the row has one."""
        return utterance() if self.transcripts else None


@dataclass
class Watched:
    """The real model, noting when it failed: a failure also says "couldn't"."""

    model: Interpreter
    failed: bool = False

    async def interpret(self, transcript: str, areas: list[str]) -> list[Intent]:
        try:
            return await self.model.interpret(transcript, areas)
        except ModelUnavailableError:
            self.failed = True
            raise


@dataclass(frozen=True)
class Heard:
    switched: list[tuple[str, str]]  # sorted
    reply: str  # a Phrase name, or "nothing"
    via_model: bool
    model_failed: bool
    log: RequestLog


async def hear(row: dict[str, Any], interpreter: Interpreter) -> Heard:
    said = row["said"]
    house = House(
        registry(row.get("areas", HOUSEHOLD)),
        [said] if isinstance(said, str) else list(said),
    )
    watched = Watched(interpreter)
    handler = Handler(
        transcriber=house,
        interpreter=watched,
        lights=house,
        player=house,
        log=house,
        follow_up=house.follow_up,
        speaker_area_id=area_id(SPEAKER_ROOM),
    )
    phrase = await handler.handle(utterance())
    (entry,) = house.logged
    return Heard(
        sorted(house.switched),
        phrase.name if phrase else "nothing",
        entry.ms["model"] is not None,
        watched.failed,
        entry,
    )


def expected(row: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    """Every light of each named area once, in its state, nothing else; and the reply."""
    switched = sorted(
        (e, state)
        for state in ("on", "off")
        for name in row.get(state, [])
        for e in lights_of(name)
    )
    return switched, row.get("reply", "SUCCESS")


@pytest.fixture
async def interpreter() -> AsyncIterator[Interpreter]:
    # One untimed call first, so a model llama-swap must load first costs no row.
    warm = Interpreter(CONFIG["llm_url"], CONFIG["model"], timeout_s=120)
    try:
        await warm.interpret("octavia turn on the kitchen", HOUSEHOLD)
    finally:
        await warm.aclose()
    model = Interpreter(CONFIG["llm_url"], CONFIG["model"])
    try:
        yield model
    finally:
        await model.aclose()


# "handler": as the household meets it, the rules first. "model": the rules read
# nothing, so the real model decides every row, as on any wording the rules miss.
@pytest.fixture(params=["handler", "model"])
def path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "model":
        monkeypatch.setattr("octavia.rules.parse", lambda *_: None)
    return str(request.param)


@pytest.mark.timeout(300, func_only=True)  # the warm-up has its own bound
async def test_ac3_at_least_38_of_40_requests_switch_exactly_the_area_asked(
    path: str, interpreter: Interpreter, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = REQUESTS["ac3"]
    assert len(rows) == 40
    misses, via_model = [], 0
    for row in rows:
        assert row.get("on") or row.get("off"), row  # AC-3 counts only switches
        heard = await hear(row, interpreter)
        via_model += heard.via_model
        if (heard.switched, heard.reply) != expected(row):
            misses.append(
                f"{row['said']!r}: switched {heard.switched}, said {heard.reply}, "
                f"intents {heard.log.intents}"
            )
    score = len(rows) - len(misses)
    with capsys.disabled():
        sys.stdout.write(
            f"\nAC-3, {path}: {score}/40 right, {via_model} through the model\n"
            + "".join(f"  miss: {m}\n" for m in misses)
        )
    assert score >= AC3_BAR, misses
    assert path == "handler" or via_model == len(rows)


@pytest.mark.timeout(30, func_only=True)
@pytest.mark.parametrize(
    ("path", "row"),
    [
        (path, row)
        for path in ("handler", "model")
        for row in REQUESTS["fresh"]
        # The rules decide these by design, as the model alone gets them wrong.
        if not (path == "model" and row.get("rules_decide"))
    ],
    ids=lambda v: (
        v if isinstance(v, str) else f"{v['ac']}: {v['said']} {v.get('areas', '')}"
    ),
    indirect=["path"],
)
async def test_each_row_of_the_storys_tables_gets_its_result(
    path: str, row: dict[str, Any], interpreter: Interpreter
) -> None:
    # The model's answers vary run to run even at temperature 0: one pass is luck.
    for _ in range(TRIES):
        heard = await hear(row, interpreter)
        assert (heard.switched, heard.reply) == expected(row), (
            heard.via_model,
            heard.log,
        )
        assert heard.via_model or path == "handler"
        assert not heard.model_failed, heard.log  # a failure says "couldn't" too
