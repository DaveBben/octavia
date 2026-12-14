# Confirmed vulture false positives. Regenerate after a real change with:
#     uv run vulture --make-whitelist src tests > vulture_whitelist.py
# Read the diff before committing it: a genuinely dead symbol whitelisted here
# is dead code the gate will never mention again.

# pytest calls the hook by name, and reads both attributes off the report.
_.pytest_runtest_makereport  # unused function (tests/conftest.py)
_.outcome  # unused attribute (tests/conftest.py)
_.longrepr  # unused attribute (tests/conftest.py)

entity_id  # Light.entity_id is read by rules.py and the handler (later parts)
unresponsive  # SwitchResult.unresponsive is read by the handler (a later part)
pytestmark  # pytest reads it from the test module
_.__call__  # the Vad protocol's call: Silero's model is called (tests/integration/test_pipeline.py)
