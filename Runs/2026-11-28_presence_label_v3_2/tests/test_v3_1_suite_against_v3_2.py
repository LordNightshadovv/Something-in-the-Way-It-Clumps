"""Run the unmodified frozen v3.1 test file against the v3.2 code.

With no class-conflict entity in the inputs, v3.2 must reduce to v3.1. The v3.1 file is read from its frozen
location and executed as-is; only its `SCRIPT = ...` assignment is substituted at run time so that it loads
`presence_label_v3_2.py` instead of the v3.1 script. Nothing under the frozen run is written.
"""
import hashlib
import types
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
V32_SCRIPT = RUN / "scripts/presence_label_v3_2.py"
V31_TEST = RUN.parent / "2026-11-21_presence_label_v3_1/tests/test_presence_label.py"
V31_TEST_SHA256 = "afa3f5a07ef0596cd6c35d3f8fdde4c8c157bb07efa218a6c4dd853f2a0782e0"
NEEDLE = 'SCRIPT = Path(__file__).resolve().parents[1] / "scripts/presence_label.py"'

_source = V31_TEST.read_text()
assert hashlib.sha256(V31_TEST.read_bytes()).hexdigest() == V31_TEST_SHA256, "frozen v3.1 test file changed"
assert _source.count(NEEDLE) == 1, "unexpected v3.1 test layout"
_source = _source.replace(NEEDLE, f"SCRIPT = Path({str(V32_SCRIPT)!r})")
_module = types.ModuleType("frozen_v3_1_tests_against_v3_2")
_module.__file__ = str(V31_TEST)
exec(compile(_source, str(V31_TEST), "exec"), _module.__dict__)

# pytest collects these unittest classes from this module's namespace.
PresenceTests = _module.PresenceTests
AssociationTests = _module.AssociationTests
