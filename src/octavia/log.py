"""The request log: one JSON line per request, one file per day, kept 30 days."""

import dataclasses
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

KEEP = timedelta(days=30)
_FILE = re.compile(r"requests-(\d{4}-\d{2}-\d{2})\.jsonl")


@dataclass
class RequestLog:
    ts: datetime  # when the last word was spoken
    addressed: bool | None  # None: speech to text failed, so the gate never ran
    transcript: str | None = None  # None for a hit the gate rejected
    intents: list[dict[str, object]] = field(default_factory=list)
    outcome: str | None = (
        None  # the phrase chosen; None when silent or the request failed
    )
    unresponsive: list[str] = field(default_factory=list)
    ms: dict[str, int | None] = field(default_factory=dict)


class Log:
    def __init__(self, log_dir: Path) -> None:
        self._dir = log_dir

    def record(self, entry: RequestLog) -> None:
        """Append `entry` to its UTC day's file, and delete files over 30 days old."""
        ts = entry.ts.astimezone(UTC)
        line = dataclasses.asdict(entry) | {
            "ts": ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"
        }
        self._dir.mkdir(parents=True, exist_ok=True)
        with (self._dir / f"requests-{ts.date()}.jsonl").open("a") as file:
            file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._prune(ts.date())

    def _prune(self, today: date) -> None:
        for path in self._dir.iterdir():
            day = _FILE.fullmatch(path.name)
            if day and today - date.fromisoformat(day[1]) > KEEP:
                path.unlink()
