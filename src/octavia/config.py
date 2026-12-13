from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    ha_url: str
    notify_service: str
    speaker_area_id: str
    llm_url: str
    model: str
    audio_source: str
    audio_sink: str
    wake_threshold: float
    switch_timeout_s: float
    log_dir: Path
    ha_token: str


def load(path: Path) -> Config:
    raise NotImplementedError
