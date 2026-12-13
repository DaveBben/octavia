"""Speech to text, through the AI server's realtime transcription endpoint."""

import asyncio
import json

import numpy as np
import numpy.typing as npt
import websockets

from octavia.exceptions import TranscriptionError

# Past this, from connecting to the final text, the caller is told (AC-21).
TIMEOUT_S = 2.0
_FRAME_BYTES = 1280 * 2  # 80 ms of 16 kHz int16
_SESSION = {
    "type": "session.update",
    "session": {"sample_rate": 16000, "language": "en"},
}
_COMMIT = {"type": "input_audio_buffer.commit"}


class Transcriber:
    def __init__(self, url: str, *, timeout_s: float = TIMEOUT_S) -> None:
        self._url = url
        self._timeout_s = timeout_s

    async def transcribe(self, audio: npt.NDArray[np.int16]) -> str:
        """The words in 16 kHz mono int16 audio.

        Raises TranscriptionError when the server fails, answers badly, or takes
        over `timeout_s` from connecting to the final text.
        """
        try:
            async with asyncio.timeout(self._timeout_s):
                return await self._exchange(audio.astype("<i2").tobytes())
        # The network and the time limit, the websocket, text that is not JSON,
        # and JSON of the wrong shape. _exchange's own errors pass through.
        except (
            OSError,
            websockets.WebSocketException,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as error:
            raise TranscriptionError(
                "speech to text failed or ran out of time"
            ) from error

    async def _exchange(self, pcm: bytes) -> str:
        # No proxy: room audio goes to the AI server directly, never via one. A
        # short close_timeout: the text is in hand, the 2 s must not wait on a
        # server that does not answer the close.
        async with websockets.connect(self._url, proxy=None, close_timeout=0.1) as ws:
            await ws.send(json.dumps(_SESSION))
            # All at once, not paced: the server takes it faster than real time.
            for start in range(0, len(pcm), _FRAME_BYTES):
                await ws.send(pcm[start : start + _FRAME_BYTES])
            await ws.send(json.dumps(_COMMIT))
            async for message in ws:
                event = json.loads(message)
                if event["type"] == "error":
                    raise TranscriptionError(f"the server reported an error: {event}")
                if event["type"].endswith(".completed"):
                    text = event["transcript"]
                    if not isinstance(text, str):
                        raise TranscriptionError(f"no text in the final event: {event}")
                    return text
        raise TranscriptionError("the server closed before the final text")
