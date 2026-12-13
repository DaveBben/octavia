"""The request log: JSONL, one file per day, files over 30 days old deleted."""

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from octavia.log import Log, RequestLog

# The Design's example line ("Request log").
EXAMPLE = RequestLog(
    ts=datetime(2026, 12, 20, 19, 2, 11, 481_000, tzinfo=UTC),
    addressed=True,
    transcript="octavia turn on the living room",
    intents=[{"areas": ["living_room"], "state": "on"}],
    outcome="SUCCESS",
    unresponsive=[],
    ms={"endpoint": 500, "stt": 212, "model": 281, "ha": 160, "total": 1153},
)
EXAMPLE_LINE = (
    '{"ts":"2026-12-20T19:02:11.481Z","addressed":true,'
    '"transcript":"octavia turn on the living room",'
    '"intents":[{"areas":["living_room"],"state":"on"}],"outcome":"SUCCESS",'
    '"unresponsive":[],"ms":{"endpoint":500,"stt":212,"model":281,"ha":160,"total":1153}}'
)


def lines(path: Path) -> list[dict[str, object]]:
    assert path.is_file(), f"nothing was written to {path.name}"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_request_is_one_line_in_the_days_file_in_the_designs_shape(
    tmp_path: Path,
) -> None:
    Log(tmp_path).record(EXAMPLE)

    path = tmp_path / "requests-2026-12-20.jsonl"
    assert path.is_file()
    text = path.read_text()
    assert text.endswith("\n")
    assert text.count("\n") == 1
    assert json.loads(text) == json.loads(EXAMPLE_LINE)


def test_a_second_request_the_same_day_is_appended_after_the_first(
    tmp_path: Path,
) -> None:
    later = RequestLog(
        ts=datetime(2026, 12, 20, 23, 59, 59, 999_000, tzinfo=UTC),
        addressed=True,
        transcript="octavia kitchen off",
        intents=[{"areas": ["kitchen"], "state": "off"}],
        outcome="SOME_LIGHTS",
        unresponsive=["light.k_lamp", "light.k_pendant"],
        ms={"endpoint": 560, "stt": 190, "model": None, "ha": 3004, "total": 3754},
    )
    log = Log(tmp_path)

    log.record(EXAMPLE)
    log.record(later)

    assert lines(tmp_path / "requests-2026-12-20.jsonl") == [
        json.loads(EXAMPLE_LINE),
        {
            "ts": "2026-12-20T23:59:59.999Z",
            "addressed": True,
            "transcript": "octavia kitchen off",
            "intents": [{"areas": ["kitchen"], "state": "off"}],
            "outcome": "SOME_LIGHTS",
            "unresponsive": ["light.k_lamp", "light.k_pendant"],
            "ms": {
                "endpoint": 560,
                "stt": 190,
                "model": None,
                "ha": 3004,
                "total": 3754,
            },
        },
    ]


def test_the_next_day_goes_to_its_own_file(tmp_path: Path) -> None:
    next_day = RequestLog(
        ts=datetime(2026, 12, 21, 0, 0, 0, 7_000, tzinfo=UTC), addressed=False
    )
    log = Log(tmp_path)

    log.record(EXAMPLE)
    log.record(next_day)

    assert len(lines(tmp_path / "requests-2026-12-20.jsonl")) == 1
    assert lines(tmp_path / "requests-2026-12-21.jsonl")[0]["ts"] == (
        "2026-12-21T00:00:00.007Z"
    )


def test_a_time_in_another_zone_is_written_and_filed_in_utc(tmp_path: Path) -> None:
    """Decided myself: the day of a file is the UTC day, like the Z in ts."""
    plus_two = timezone(timedelta(hours=2))
    entry = RequestLog(
        ts=datetime(2026, 12, 21, 1, 30, 0, 250_000, tzinfo=plus_two), addressed=True
    )

    Log(tmp_path).record(entry)

    assert lines(tmp_path / "requests-2026-12-20.jsonl")[0]["ts"] == (
        "2026-12-20T23:30:00.250Z"
    )


def test_a_rejected_hit_is_logged_unaddressed_with_no_transcript(
    tmp_path: Path,
) -> None:
    entry = RequestLog(
        ts=datetime(2026, 12, 20, 8, 15, 42, 120_000, tzinfo=UTC),
        addressed=False,
        ms={"endpoint": 560, "stt": 140, "model": None, "ha": None, "total": None},
    )

    Log(tmp_path).record(entry)

    [line] = lines(tmp_path / "requests-2026-12-20.jsonl")
    assert line["addressed"] is False
    assert line["transcript"] is None
    assert line["outcome"] is None


def test_the_log_folder_is_made_when_it_does_not_exist(tmp_path: Path) -> None:
    folder = tmp_path / "var" / "lib" / "octavia" / "log"

    Log(folder).record(EXAMPLE)

    assert (folder / "requests-2026-12-20.jsonl").exists()


def test_files_over_30_days_old_are_deleted_and_others_kept(tmp_path: Path) -> None:
    for day in ("2026-10-02", "2026-11-19", "2026-11-20", "2026-12-19"):
        (tmp_path / f"requests-{day}.jsonl").write_text("{}\n")
    (tmp_path / "notes.txt").write_text("the owner's\n")
    (tmp_path / "requests-old.jsonl").write_text("not a day\n")

    Log(tmp_path).record(EXAMPLE)  # on 2026-12-20

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "notes.txt",
        "requests-2026-11-20.jsonl",  # 30 days old: kept
        "requests-2026-12-19.jsonl",
        "requests-2026-12-20.jsonl",
        "requests-old.jsonl",
    ]
