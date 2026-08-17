# test_alternates is deliberately, deterministically flaky: it persists a counter to
# disk (state survives across the separate pytest subprocess invocations
# detect_flaky_tests makes) and alternates pass/fail based on it, so the flaky
# detector has something unambiguous to catch — no reliance on real timing/network
# non-determinism, which would make this fixture itself flaky to test against.
#
# test_stable exists as a negative control: the detector must NOT flag it.
import pathlib

COUNTER_FILE = pathlib.Path(__file__).parent / ".flaky_counter"


def test_stable():
    assert True


def test_alternates():
    count = int(COUNTER_FILE.read_text()) if COUNTER_FILE.exists() else 0
    COUNTER_FILE.write_text(str(count + 1))
    assert count % 2 == 0
