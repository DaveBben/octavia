# AGENTS.md

Boundaries: the PipeWire mic source and speaker sink (`audio.py`, via sounddevice).
The mic carries room audio the Raspberry Pi writes; the sink plays WAVs to the Pi.
The AI server's realtime transcription websocket (`stt.py`, `stt_url`): utterance audio goes out, the transcript comes back; the owner runs it.
Home Assistant's WebSocket API (`ha.py`, `ha_url`, token in `OCTAVIA_HA_TOKEN`): it reads the area, entity and device registries and light states, and calls only `light.turn_on`, `light.turn_off` and the owner's alert service `notify_service`; the owner runs it.
The AI server's llama-swap chat endpoint (`intent.py`, `llm_url`, `model`): the transcript and area names go out, a tool call comes back; the owner runs it.
The request log (`log.py`, `log_dir`): Octavia writes one JSONL file a day and deletes files over 30 days old; the owner reads it.
The package reads no other store and calls no other service yet.
Name each one here as you add it, with who writes the data it reads.

## Commands

Setup: `uv sync && uv run pre-commit install`
Check: `./check`
Full check: `./check --full`
Scheduled check: `./check --scheduled`
Live test against the real model, by hand before merge: `OCTAVIA_LIVE_TEST=1 uv run pytest tests/integration/test_live.py -s`
One test: `uv run pytest tests/unit/test_logger.py::TestSetupLogging::test_installs_json_formatter_by_default`
Run Python and tools through `uv run`, and add a dependency with `uv add`; never `pip install`, which bypasses `uv.lock`.
Mutation testing by hand: `./check --scheduled`, then `uv run mutmut results`.

## Constraints

* **Never lower `fail_under` to pass coverage:** it hides the next real fault too.
  Add the test, or ask the user.

## Traps

* uv must be 0.9.17 or later, because `exclude-newer = "7 days"` in `pyproject.toml` is a relative span.
  That setting also makes `uv add` resolve a release from the last 7 days to the one before it.
* Tests run in random order (pytest-randomly).
  Rerun a failure in the same order with `uv run pytest --randomly-seed=last`.
* `mutants/` is mutmut's copy of the tree: edit `src/`, never `mutants/`.
  It holds only `src/` and `tests/`, so a test that reads another file fails there and `./check --full` fails with it.
  Name that file in `also_copy` under `[tool.mutmut]`.
* A test that passes but takes over 1 second fails (`tests/conftest.py`).
  Hand the code a short timeout, or a clock the test controls.
  `@pytest.mark.slow` is for a test whose wait is the thing tested.
* `./check --full` compares with main. On a branch that merges into another branch, run `CHECK_BASE=<that branch> ./check --full`.
* `./check --full` runs each changed test file 20 times under CPU load.
  A failure there is a test that waits on real time or races the code.
* On macOS, a mutant mutmut reports as "segfault" is usually the system proxy lookup crashing after fork(), not the test.
  httpx, requests and urllib make that lookup; set `no_proxy` in the tests (an autouse `monkeypatch.setenv("no_proxy", "*")`) and it is skipped.

## Pointers

* `[tool.importlinter]` in `pyproject.toml` records what each module owns and which way imports may run.
  Read it before adding a module.
