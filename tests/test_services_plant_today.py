"""Today's slag and charging beside a plan (``services.plant_today``, user decision 9 Dec 2026): the 24 h ending at the
newest record, means of the samples (ratios per sample), the charging rate and the non-coke burden per charge."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from services import plant_today as pt


def _taps() -> pd.DataFrame:
    t = pd.date_range("2026-12-08 00:00", periods=40, freq="h")  # IST, newest 2026-12-09 15:00
    return pd.DataFrame(
        {
            "t": t,
            "slag_pct_cao": 36.0,
            "slag_pct_sio2": 32.0,
            "slag_pct_mgo": 8.0,
            "slag_pct_al2o3": 20.0,
            "chem_pct_si": 0.5,
        }
    )


def test_slag_is_the_mean_of_the_24_h_ending_at_the_newest_complete_sample() -> None:
    hm = _taps()
    hm.loc[hm.index[-1], "slag_pct_al2o3"] = 0.0  # newest sample incomplete: left out
    hm.loc[hm.index[-2], ["slag_pct_cao", "slag_pct_sio2"]] = [40.0, 32.0]  # one sample with B2 1.25
    s = pt.slag_today(hm)
    assert s is not None and s.samples == 24
    assert s.end == datetime(2026, 12, 9, 14, 0, tzinfo=UTC) - pd.Timedelta(hours=5, minutes=30)
    assert s.start == s.end - pd.Timedelta(hours=23)
    assert s.al2o3_pct == pytest.approx(20.0) and s.mgo_pct == pytest.approx(8.0)
    assert s.cao_sio2 == pytest.approx((23 * 36 / 32 + 40 / 32) / 24)  # mean of the samples' ratios
    assert s.t_basicity == pytest.approx((23 * 44 / 32 + 48 / 32) / 24)
    assert s.ib4 == pytest.approx((23 * 44 / 52 + 48 / 52) / 24)
    assert s.mgo_al2o3 == pytest.approx(0.4)
    assert pt.slag_today(pd.DataFrame(columns=["t"])) is None
    assert pt.slag_today(hm.assign(slag_pct_mgo=float("nan"))) is None


def test_charging_counts_the_charges_of_the_24_h_ending_at_the_newest() -> None:
    t = pd.date_range("2026-12-08 00:00", periods=300, freq="10min")  # 6 per hour, newest 2026-12-10 01:50
    charges = pd.DataFrame(
        {"coke_t": 4.0, "nut_coke_t": 1.0, "ferrous_t": 24.0, "flux_t": 0.5, "received": pd.NaT}, index=t
    )
    c = pt.charging_today(charges)
    assert c is not None and c.charges == 144 and c.charges_per_h == pytest.approx(6.0)
    assert c.non_coke_t_per_charge == pytest.approx(25.5)  # ferrous + flux + nut coke, the run's charge size
    assert pt.charging_today(charges.iloc[:0]) is None


def test_a_part_that_cannot_be_read_is_left_out_with_its_reason() -> None:
    def broken(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        raise ConnectionError("Neon")

    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def taps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        seen.append((start, end))
        return _taps()

    out = pt.build_today(datetime(2026, 12, 9, 10, 0, tzinfo=UTC), taps, broken)
    assert out.slag is not None and out.charging is None
    assert out.errors == ["Charge record not read (ConnectionError)."]
    start, end = seen[0]
    assert end == pd.Timestamp("2026-12-09 15:31") and end - start == pt.LOOKBACK  # IST, tz-naive
    empty = pt.build_today(datetime(2026, 12, 9, 10, 0, tzinfo=UTC), broken, lambda s, e: pd.DataFrame())
    assert empty.slag is None and empty.charging is None and len(empty.errors) == 2
