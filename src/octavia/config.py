import os
import tomllib
from dataclasses import dataclass, field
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
    ha_token: str = field(repr=False)
    stt_url: str = ""


def load(path: Path) -> Config:
    """Read octavia.toml; the Home Assistant token comes from OCTAVIA_HA_TOKEN."""
    values = tomllib.loads(path.read_text())
    values["log_dir"] = Path(values["log_dir"])
    return Config(**values, ha_token=os.environ["OCTAVIA_HA_TOKEN"])
