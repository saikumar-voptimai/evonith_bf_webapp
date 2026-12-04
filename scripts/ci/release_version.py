#!/usr/bin/env python3
"""Calculate the next Evonith BF2 release version.

Versions use ``YY.ISO_WEEK.SEQUENCE`` in Indian Standard Time. Git tags add
the conventional ``v`` prefix, for example version ``26.49.01`` is stored as
tag ``v26.49.01``.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Iterable

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
TAG = re.compile(r"^v(?P<year>\d{2})\.(?P<week>\d{2})\.(?P<sequence>\d{2})$")


def next_version(tags: Iterable[str], release_date: date) -> str:
    """Return the next version for ``release_date`` from existing Git tags."""
    iso_year, iso_week, _ = release_date.isocalendar()
    prefix = f"{iso_year % 100:02d}.{iso_week:02d}"
    sequences = []

    for raw_tag in tags:
        match = TAG.fullmatch(raw_tag.strip())
        if match and f"{match['year']}.{match['week']}" == prefix:
            sequences.append(int(match["sequence"]))

    sequence = max(sequences, default=0) + 1
    if sequence > 99:
        raise ValueError(f"release sequence exhausted for ISO week {prefix}")
    return f"{prefix}.{sequence:02d}"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        help="release date as YYYY-MM-DD; defaults to today's date in IST",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    release_date = args.date or datetime.now(IST).date()
    try:
        print(next_version(sys.stdin, release_date))
    except ValueError as error:
        print(f"release_version.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
