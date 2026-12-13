import re


def addressed(transcript: str) -> bool:
    return re.search(r"\boctavia\b", transcript, re.IGNORECASE) is not None
