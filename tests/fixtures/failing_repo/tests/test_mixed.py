# One of each outcome (passed/failed/skipped), deliberately, so runner tests can
# verify all three are parsed and persisted correctly — not just the happy path.
import pytest


def test_passes():
    assert True


def test_fails():
    assert 1 == 2  # noqa: PLR0133 - deliberately false; this test exists to fail


@pytest.mark.skip(reason="demonstrates skipped outcome")
def test_skipped():
    assert True
