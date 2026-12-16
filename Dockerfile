FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv

# libportaudio2: sounddevice will not import without it. libasound2-plugins:
# ALSA's pulse plugin, PortAudio's way to the host PipeWire's PulseAudio socket.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libportaudio2=19.6.0-1.2 libasound2-plugins=1.2.7.1-1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Dependencies first, from uv.lock, so a code change does not fetch them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY docker/asound.conf /etc/asound.conf

# Installed editable from this tree: phrases.DIR and __main__.WAKE_MODEL find
# assets/ beside src/, and openWakeWord's and Silero's models ship in their wheels.
COPY README.md LICENSE ./
COPY assets assets
COPY src src
RUN uv sync --locked --no-dev

# onnxruntime carries a telemetry client; nothing leaves the home (AC-16).
ENV PATH=/app/.venv/bin:$PATH ORT_DISABLE_TELEMETRY=1
CMD ["python", "-m", "octavia"]
