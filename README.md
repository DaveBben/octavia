# octavia

Local voice assistant that switches Home Assistant lights by area

## Set up once

You need uv 0.9.17 or later, because `pyproject.toml` sets `exclude-newer = "7 days"`, a relative span that older uv rejects.
Check with `uv --version`, and update with `uv self update` or your package manager.

```bash
uv sync
uv run pre-commit install
```

`./check --full` also needs [gitleaks](https://github.com/gitleaks/gitleaks) on the `PATH`, such as from `brew install gitleaks`.

## Run it

```bash
OCTAVIA_HA_TOKEN=<long-lived token> uv run octavia [path/to/octavia.toml]
```

With no path it reads `octavia.toml` in the working folder. On a development machine, set `log_dir` in it to a folder you can write, such as `log`; the default, `/var/lib/octavia/log`, is the server's.
SIGINT or SIGTERM stops it cleanly.

## Deploy on the Linux box

`compose.yaml` runs Octavia as user 1000, the host user whose PipeWire serves `/run/user/1000/pulse/native` and the `octavia-mic` and `octavia-speaker` nodes. Once:

```bash
sudo loginctl enable-linger 1000  # PipeWire runs with no one logged in
sudo install -d -o 1000 -g 1000 /var/lib/octavia/log
sudo install -d -o "$USER" /opt/octavia  # docker compose reads .env as you
(umask 077; echo 'OCTAVIA_HA_TOKEN=<long-lived token>' > /opt/octavia/.env)
docker compose up -d
```

To update: `git pull`, then `docker compose up -d --build`. It reads `octavia.toml` from this folder; restart it after editing that file.
`OCTAVIA_IMAGE_TEST=1 uv run pytest tests/integration/test_image.py` builds the image and checks it, against a stand-in PulseAudio server.

## Test against the real model

Before merging a change to how requests are understood, run the live test by hand from a machine on the home network; CI cannot reach the AI server, so it is skipped everywhere else:

```bash
OCTAVIA_LIVE_TEST=1 uv run pytest tests/integration/test_live.py -s
```

It sends the requests in `tests/fixtures/live_requests.toml` to the real model at `octavia.toml`'s `llm_url` twice: once as Octavia does, the rules first, and once with the rules off, so the model decides every one.
Each way it prints the AC-3 score out of 40 and its misses, and fails below 38 or when any row of the story's own tables (AC-7, 8, 18, 19) fails in any of 3 tries.
Edit that file to change the requests or their expected results.

## Run the checks

```bash
./check         # format, lint, types, import contracts, semgrep, dead code, deptry, zizmor, tests with the coverage floor
./check --full  # ./check, then pip-audit (reported, not gated), gitleaks over the branch, the changed test files 20 times under CPU load, and mutmut over the modules changed since main (survivors listed, not gated)
./check --scheduled  # mutmut over all of src/, for CI's schedule; fails only when mutmut cannot run
```

They also run on their own:

* **Claude Code turn end:** `.claude/hooks/gate.py` runs `./check` when the tree changed.
* **When a subagent finishes:** the same, in each repository holding a file the subagent edited, so a subagent working in its own worktree is checked there.
* **Before a pull request opens:** `.claude/hooks/gate.py` runs `./check --full`, comparing with the branch the request merges into.
  By hand, for a branch that merges into a branch other than main: `CHECK_BASE=feature/x ./check --full`.
* **A second model's review, when `agy` is installed:** after `./check --full` passes, `gate.py` has `agy` (Gemini 4 Neon, high) review the branch's diff, once for a branch. Its findings refuse the pull request once, so Claude checks each and fixes the ones that hold before opening it again.
  This sends the diff, and any file `agy` reads, to that tool's service. To skip it, set `GATE_REVIEW` to `off` under `env` in `.claude/settings.json`.
* **On commit and push:** pre-commit runs the fast checks, typos, and gitleaks on commit, and mypy, semgrep, and the tests on push.
* **In CI:** `.github/workflows/ci.yml` runs the lint and test jobs on each pull request into `feature/v1.0.0` and each push to main.
