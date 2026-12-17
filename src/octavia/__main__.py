"""`python -m octavia [octavia.toml]`: hear, understand and act, until stopped."""

import asyncio
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol

from octavia.audio import AudioIn, Player
from octavia.config import Config, load
from octavia.ha import HomeAssistant as HAClient
from octavia.handler import Alerts, Handler, Interpreter, Lights, Transcriber
from octavia.intent import Interpreter as ModelClient
from octavia.listener import Utterance, Utterances, utterances
from octavia.log import Log
from octavia.logger import setup_logging
from octavia.stt import Transcriber as SpeechClient
from octavia.wake import WakeDetector

# Values of LOG_JSON that turn structured output off.
_FALSEY = {"false", "0", "no", "off"}
_STOP = (signal.SIGINT, signal.SIGTERM)

WAKE_MODEL = Path(__file__).resolve().parents[2] / "assets" / "wake" / "octavia.onnx"


class HomeAssistant(Lights, Protocol):
    async def connect(self) -> None: ...

    async def aclose(self) -> None: ...


def _no_alert(_message: str) -> None:
    """Sends nothing."""


@dataclass(frozen=True)
class Outside:
    """What Octavia talks to: the room, the AI server and Home Assistant."""

    audio: AudioIn
    player: Player
    transcriber: Transcriber
    interpreter: Interpreter
    ha: HomeAssistant
    alert: Callable[[str], None] = _no_alert


async def _serve(heard: Utterances, handler: Handler) -> None:
    """The one loop reads the mic live and queues each utterance for the handler (AC-20)."""
    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    worker = asyncio.create_task(handler.run(queue))
    try:
        async for utterance in heard:
            queue.put_nowait(utterance)
        await queue.join()  # the audio has ended: finish what was heard
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def run(config: Config, outside: Outside) -> None:
    """Hear, understand and act until the audio ends, or SIGINT or SIGTERM."""
    heard = utterances(
        outside.audio,
        WakeDetector(WAKE_MODEL, config.wake_threshold),
        player=outside.player,
        echo_tail_ms=config.echo_tail_ms,
    )
    handler = Handler(
        outside.transcriber,
        outside.interpreter,
        outside.ha,
        outside.player,
        Log(config.log_dir),
        heard.follow_up,
        config.speaker_area_id,
        alert=outside.alert,
    )

    async def connect_and_serve() -> None:
        await outside.ha.connect()
        await _serve(heard, handler)

    serving = asyncio.ensure_future(connect_and_serve())

    def stop() -> None:
        if not serving.cancelling():  # a second signal must not cut the stop short
            serving.cancel()

    loop = asyncio.get_running_loop()
    for sig in _STOP:
        loop.add_signal_handler(sig, stop)
    try:
        await serving
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise  # cancelled from outside, not stopped by a signal
    finally:
        for sig in _STOP:
            loop.remove_signal_handler(sig)
        await outside.ha.aclose()


async def _start(config: Config) -> None:
    player = Player(config.audio_sink)
    interpreter = ModelClient(config.llm_url, config.model)
    ha = HAClient(
        config.ha_url, config.ha_token, switch_timeout_s=config.switch_timeout_s
    )
    alert = Alerts(partial(ha.notify, config.notify_service))
    try:
        await run(
            config,
            Outside(
                audio=AudioIn(config.audio_source, alert=alert),
                player=player,
                transcriber=SpeechClient(config.stt_url),
                interpreter=interpreter,
                ha=ha,
                alert=alert,
            ),
        )
    finally:
        await interpreter.aclose()


def main(argv: list[str] | None = None) -> int:
    """Run octavia with the config file named in `argv`, else ./octavia.toml."""
    setup_logging(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        json_format=os.environ.get("LOG_JSON", "true").lower() not in _FALSEY,
    )
    args = sys.argv[1:] if argv is None else argv
    config = load(Path(args[0] if args else "octavia.toml"))
    asyncio.run(_start(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
