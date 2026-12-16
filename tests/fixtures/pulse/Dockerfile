# A stand-in for the host's PipeWire: a PulseAudio server whose octavia-mic
# hears what is played to octavia-speaker. The defaults are a silent other pair,
# so a stream that misses the named device records silence.
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends pulseaudio=16.1+dfsg1-2+b1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /shared && chown 1000:1000 /shared
COPY server.pa /server.pa
USER 1000:1000
ENV HOME=/tmp
CMD ["pulseaudio", "-n", "--daemonize=no", "--exit-idle-time=-1", "-F", "/server.pa"]
