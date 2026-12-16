from pathlib import Path

import pytest

from octavia.config import Config, load

EXAMPLE = Path(__file__).parents[2] / "octavia.toml"


def test_example_file_loads_with_the_specs_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "tok-1")
    c = load(EXAMPLE)
    assert c.ha_url == "ws://homeassistant.local:8123/api/websocket"
    assert c.notify_service == "notify.mobile_app_daves_phone"
    assert c.speaker_area_id == "living_room"
    # The AI server by IP: the container has no mDNS (owner, 2026-12-15).
    assert c.llm_url == "http://192.168.1.16:8080/v1"
    assert c.model == "qwen3-4b"
    assert c.stt_url == "ws://192.168.1.16:8090/v1/audio/transcriptions/realtime"
    assert c.audio_source == "octavia-mic"
    assert c.audio_sink == "octavia-speaker"
    assert c.wake_threshold == 0.5
    assert c.switch_timeout_s == 3.0
    assert c.echo_tail_ms == 300
    assert c.log_dir == Path("/var/lib/octavia/log")
    assert c.ha_token == "tok-1"


# already passing: guards that stt_url is read from the file like the other keys
def test_values_come_from_the_file_and_token_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OCTAVIA_HA_TOKEN", "s3cret")
    f = tmp_path / "o.toml"
    f.write_text(
        'ha_url = "ws://h:1/ws"\nnotify_service = "notify.x"\nspeaker_area_id = "den"\n'
        'llm_url = "http://l/v1"\nmodel = "m"\nstt_url = "ws://s:2/stt"\naudio_source = "src"\naudio_sink = "snk"\n'
        'wake_threshold = 0.7\nswitch_timeout_s = 2.5\nlog_dir = "/var/l"\n'
        "echo_tail_ms = 450\n"
    )
    c = load(f)
    assert c == Config(
        ha_url="ws://h:1/ws",
        notify_service="notify.x",
        speaker_area_id="den",
        llm_url="http://l/v1",
        model="m",
        stt_url="ws://s:2/stt",
        audio_source="src",
        audio_sink="snk",
        wake_threshold=0.7,
        switch_timeout_s=2.5,
        echo_tail_ms=450,
        log_dir=Path("/var/l"),
        ha_token="s3cret",
    )
    assert "s3cret" not in repr(c)
