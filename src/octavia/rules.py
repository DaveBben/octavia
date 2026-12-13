"""The fast path: plain requests understood without the model."""

from octavia.intent import Intent
from octavia.registry import Registry


def parse(transcript: str, registry: Registry) -> list[Intent] | None:
    del transcript, registry  # stub
    return None
