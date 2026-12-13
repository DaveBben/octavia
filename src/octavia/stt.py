"""Speech to text, through the AI server's realtime transcription endpoint."""

import numpy as np
import numpy.typing as npt

# Past this, from connecting to the final text, the caller is told (AC-21).
TIMEOUT_S = 2.0


class Transcriber:
    def __init__(self, url: str) -> None:
        self._url = url

    async def transcribe(self, audio: npt.NDArray[np.int16]) -> str:
        del audio
        return ""
