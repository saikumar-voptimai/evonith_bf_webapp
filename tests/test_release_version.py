"""Weekly Evonith BF2 release version calculation."""

from __future__ import annotations

from datetime import date

import pytest

from scripts.ci.release_version import next_version


def test_first_release_of_week() -> None:
    assert next_version([], date(2026, 12, 4)) == "26.49.01"


def test_increments_highest_release_in_same_week() -> None:
    tags = ["v26.48.12", "v26.49.01", "v26.49.07", "v26.49.02", "not-a-release"]
    assert next_version(tags, date(2026, 12, 4)) == "26.49.08"


def test_uses_iso_year_at_calendar_year_boundary() -> None:
    assert next_version(["v26.53.01"], date(2027, 1, 1)) == "26.53.02"


def test_rejects_more_than_99_releases_in_a_week() -> None:
    with pytest.raises(ValueError, match="sequence exhausted"):
        next_version(["v26.49.99"], date(2026, 12, 4))
