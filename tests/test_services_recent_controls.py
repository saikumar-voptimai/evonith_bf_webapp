"""Recent controls of a plan (user decision 1 Dec 2026): the median of the 10-min means of the last 1 h when the
furnace ran steadily inside the bands, else of the last 3 h, else the running bins of the last 8 h, else the 14-day
median of the calibration's regime; steam read in kg/h and held in t/h; a stale or failed read falls back to the
regime with the reason. Synthetic 10-min frames only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from services import recent_controls as rc

NOW = datetime(2026, 12, 1, 15, 40, tzinfo=UTC)
REGIME = {"HBT": 1175.0, "O2_per_air": 0.050, "Pt": 1.40, "pci_kgthm_dry": 185.0, "Pb": 2.75,
          "hot_blast_nm3h": 106000.0, "O2_nm3h": 5100.0, "period": ["2026-11-17", "2026-11-30"]}  # fmt: skip
ST = rc.RecentSettings.from_config(
    {
        "recent_controls": {
            "levels_h": [1, 3, 8],
            "bin_minutes": 10,
            "min_coverage": 0.8,
            "min_coverage_8h": 0.5,
            "max_age_minutes": 30,
            "running_min_nm3h": 60000,
            "tags": {
                "hbt": ["hot_blast_temp", 1000, 1300, 15],
                "hot_blast": ["hot_blast_vol_nm3h", 60000, 140000, 5000],
                "o2_flow": ["oxygen_flow", 0, 9000, 500],
                "pb": ["hot_blast_press", 1.5, 3.5, 0.10],
                "pt": ["top_press_avg", 0.8, 2.0, 0.08],
                "steam": ["steam_injection", 0, 20, 0.5, 0.001],
                "pci": ["coal_rate_actual_value", 80, 320, 30],
            },
        }
    }
)


def frame(hours: float = 8.0, **over) -> pd.DataFrame:
    """Steady 10-min means ending at NOW; ``over`` maps a column to a function of the bin's age in hours."""
    idx = pd.date_range(end=NOW, periods=int(hours * 6), freq="10min")
    age = np.asarray((NOW - idx.to_pydatetime()) / timedelta(hours=1), dtype=float)
    f = pd.DataFrame(
        {
            "hbt": 1182.0,
            "hot_blast": 107000.0,
            "o2_flow": 5200.0,
            "pb": 2.78,
            "pt": 1.42,
            "steam": 0.0,
            "pci": 190.0,
        },  # fmt: skip
        index=idx,
    )
    for col, fn in over.items():
        f[col] = fn(age)
    return f


def test_steady_hour_gives_the_one_hour_median() -> None:
    out = rc.evaluate(frame(), REGIME, ST, NOW)
    hbt = out.controls["hbt_c"]
    assert hbt.value == 1182.0 and hbt.source == "last 1 h"
    assert hbt.window_end == NOW and hbt.window_start == NOW - timedelta(hours=1)
    assert out.controls["o2_per_air"].value == pytest.approx(5200 / (107000 - 5200))
    assert out.controls["steam_t_h"].value == 0.0 and out.steam_g_nm3() == 0.0
    assert [c.key for c in out.controls.values() if c.held] == list(rc.held_names(out))
    assert not out.controls["hot_blast_pressure_bar_g"].held


def test_unsteady_hour_falls_to_three_hours_then_eight() -> None:
    # PCI swings by 40 kg/tHM in the last hour only: 1 h and 3 h not steady, 8 h takes the median of the running bins
    out = rc.evaluate(frame(pci=lambda a: np.where(a < 1, 170 + 40 * (a * 6 % 2), 190.0)), REGIME, ST, NOW)
    pci = out.controls["pci_kg_thm"]
    assert pci.source == "last 8 h" and pci.value == pytest.approx(190.0)
    reasons = [lv.reason for lv in pci.levels]
    assert "not steady" in reasons[0] and "not steady" in reasons[1] and reasons[2] is None
    # the other controls are steady: still the last hour
    assert out.controls["hbt_c"].source == "last 1 h"


def test_a_stop_in_the_hour_is_not_running_state() -> None:
    out = rc.evaluate(frame(hot_blast=lambda a: np.where(a < 0.4, 20000.0, 107000.0)), REGIME, ST, NOW)
    hbt = out.controls["hbt_c"]
    assert "not at production" in hbt.levels[0].reason and "not at production" in hbt.levels[1].reason
    assert hbt.source == "last 8 h"  # 45 of 48 bins running: the 8 h takes them


def test_a_value_outside_its_band_is_refused() -> None:
    out = rc.evaluate(frame(pt=lambda a: np.where(a < 0.2, 2.6, 1.42)), REGIME, ST, NOW)
    assert "top_press_avg outside its band" in out.controls["top_pressure_bar_g"].levels[0].reason


def test_steam_is_read_in_kg_per_h_and_held_per_nm3_of_blast() -> None:
    # the tag reads kg/h; the scale 0.001 of the rule makes the frame t/h (fetch_recent applies it)
    out = rc.evaluate(frame(steam=lambda a: np.full_like(a, 1.5)), REGIME, ST, NOW)
    assert out.controls["steam_t_h"].value == 1.5
    assert out.steam_g_nm3() == pytest.approx(1.5e6 / 107000.0)
    assert ST.tags["steam"].scale == 0.001 and ST.tags["hbt"].scale == 1.0


def test_stale_or_failed_reads_fall_back_to_the_regime() -> None:
    old = frame()
    old.index = old.index - pd.Timedelta(hours=2)
    out = rc.evaluate(old, REGIME, ST, NOW)
    hbt = out.controls["hbt_c"]
    assert hbt.source == "14-day median" and hbt.value == 1175.0
    assert all("min old" in lv.reason for lv in hbt.levels[:3])
    assert out.controls["steam_t_h"].source == "default" and out.controls["steam_t_h"].value == 0.0
    failed = rc.read(
        {"recent_controls": {}}, REGIME, fetch=lambda st: (_ for _ in ()).throw(TimeoutError("x")), now=NOW
    )
    assert failed.error == "InfluxDB read failed (TimeoutError)" and failed.value("top_pressure_bar_g") == 1.40
    assert failed.regime_period == ["2026-11-17", "2026-11-30"]


def test_switch_off_for_tests(monkeypatch) -> None:
    monkeypatch.setenv("BF_RECENT_CONTROLS", "0")
    out = rc.read({}, REGIME, now=NOW)
    assert out.controls["hbt_c"].source == "14-day median" and "BF_RECENT_CONTROLS=0" in out.error
