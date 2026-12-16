# A stand-in for the host's PipeWire: a PulseAudio server with the host's
# octavia-mic and octavia-speaker, laid out in server.pa. Its socket folder is
# user 1000's and mode 700, as /run/user/1000/pulse is on the box.
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends pulseaudio=16.1+dfsg1-2+b1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /shared && chown 1000:1000 /shared && chmod 700 /shared
COPY server.pa /server.pa
USER 1000:1000
ENV HOME=/tmp
CMD ["pulseaudio", "-n", "--daemonize=no", "--exit-idle-time=-1", "-F", "/server.pa"]
