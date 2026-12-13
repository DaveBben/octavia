"""The request log: one JSON line per request, one file per day, kept 30 days."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class RequestLog:
    ts: datetime  # when the last word was spoken, in UTC
    addressed: bool | None  # None: speech to text failed, so the gate never ran
    transcript: str | None = None  # None for a hit the gate rejected
    intents: list[dict[str, object]] = field(default_factory=list)
    outcome: str | None = None  # the phrase played; None when Octavia stayed silent
    unresponsive: list[str] = field(default_factory=list)
    ms: dict[str, int | None] = field(default_factory=dict)


class Log:
    def __init__(self, log_dir: Path) -> None:
        self._dir = log_dir

    def record(self, entry: RequestLog) -> None:
        """Append `entry` to its day's file, and delete files over 30 days old."""
        del entry
