"""Fuel delivered by the charges as an input of the tap filters (``utils.coke_energy.fuel_input``, user decision
30 Nov 2026): the deviation of a past tap, of a forecast with the charges published by its origin, the guards, and
the filter with a known effect (``hmt_filter``)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from utils.coke_energy import fuel_input as fi
from utils.coke_energy import hmt_filter as hf

S = fi.Settings(gain=0.5, lo_h=4.0, hi_h=8.0, ref_h=24.0)
FACTOR = 1.6
STEP = pd.Timestamp("2026-11-10 06:00")  # from here every charge carries 5.0 t coke instead of 4.5 t


def _charges(step: pd.Timestamp | None = STEP, coke_after: float = 5.0, received: bool = True) -> pd.DataFrame:
    """A charge every 10 min on 25 t ferrous burden: 4.5 t coke + 0.5 t nut coke (0.20 t/t), ``coke_after`` from
    ``step`` (0.22 t/t at 5.0 t: +32 kg/tHM at the factor 1.6); published 30 min after the charge."""
    idx = pd.date_range("2026-11-06 00:00", "2026-11-12 00:00", freq="10min")
    out = pd.DataFrame({"coke_t": 4.5, "nut_coke_t": 0.5, "ferrous_t": 25.0}, index=idx)
    if step is not None:
        out.loc[out.index >= step, "coke_t"] = coke_after
    out["received"] = idx + pd.Timedelta(minutes=30) if received else pd.NaT
    return out


def test_the_deviation_of_a_past_tap_is_the_band_against_the_reference_before_it() -> None:
    d = fi.Delivered(_charges(), FACTOR, S)
    # the band [t - 8 h, t - 4 h) lies wholly after the step and the 24 h before it wholly before: +32 kg/tHM
    full = d.deviation(STEP + pd.Timedelta(hours=8))
    assert full.valid and full.kg_thm == pytest.approx(32.0) and full.known_share == 1.0 and full.charges == 24
    # half the band after the step
    assert d.deviation(STEP + pd.Timedelta(hours=6)).kg_thm == pytest.approx(16.0)
    # band before the step, and band and reference both after it: no deviation
    assert d.deviation(STEP + pd.Timedelta(hours=4)).kg_thm == pytest.approx(0.0)
    assert d.deviation(STEP + pd.Timedelta(hours=40)).kg_thm == pytest.approx(0.0)
    # the reference takes up the step as it passes through it: 8 h of 24 at the new ratio
    assert d.deviation(STEP + pd.Timedelta(hours=16)).kg_thm == pytest.approx(32.0 * 16 / 24)
    # the effect on the tap is the gain times the deviation; without a gain there is none
    assert d.effect(STEP + pd.Timedelta(hours=8)) == pytest.approx(16.0)
    off = fi.Delivered(_charges(), FACTOR, fi.Settings())
    assert not off.s.active and off.effect(STEP + pd.Timedelta(hours=8)) == 0.0


def test_a_forecast_uses_the_charges_published_by_its_origin() -> None:
    d = fi.Delivered(_charges(), FACTOR, S)
    origin = STEP + pd.Timedelta(hours=10)
    # the newest charge published by the origin was dumped 30 min before it
    assert d.known_until(origin) == pytest.approx(d._hour(origin) - 0.5)
    # 2 h ahead the band [o - 6 h, o - 2 h) is charged and published: the past tap's value
    near = d.deviation(origin + pd.Timedelta(hours=2), origin)
    assert near.known_share == 1.0 and near.kg_thm == pytest.approx(d.deviation(origin + pd.Timedelta(hours=2)).kg_thm)
    # 6 h ahead the band is [o - 2 h, o + 2 h): 1.5 h of 4 are known; the rest takes the deviation of the newest 2 h
    # of published charges, reduced by 0.85 per hour from the origin's newest charge to the centre of that rest
    far = d.deviation(origin + pd.Timedelta(hours=6), origin)
    dev = FACTOR * 1000.0 * (0.22 - (16 * 0.20 + 8 * 0.22) / 24)  # reference [o - 26 h, o - 2 h): 8 h after the step
    assert far.known_share == pytest.approx(0.375) and far.charges == 10  # the charges of o - 2:00 to o - 0:30
    assert far.kg_thm == pytest.approx(0.375 * dev + 0.625 * dev * 0.85**1.25)
    # charges dumped after the origin do not enter: the same forecast from a table that ends at the origin
    cut = fi.Delivered(_charges()[: origin - pd.Timedelta(minutes=30)], FACTOR, S)
    assert cut.deviation(origin + pd.Timedelta(hours=6), origin).kg_thm == pytest.approx(far.kg_thm)
    # a lead beyond the band: nothing of the band is charged, and the reference ends at the newest published charge
    beyond = d.deviation(origin + pd.Timedelta(hours=12), origin)
    assert beyond.known_share == 0.0 and beyond.charges == 0 and beyond.valid
    assert beyond.kg_thm == pytest.approx(cut.deviation(origin + pd.Timedelta(hours=12), origin).kg_thm)
    # before the first charge is published there is no input
    assert d.deviation(pd.Timestamp("2026-11-06 06:00"), pd.Timestamp("2026-11-06 00:10")) == fi.NO_INPUT


def test_the_guards_leave_the_input_out_or_bound_it() -> None:
    table = _charges()
    # fewer charges in the reference than the 60 needed (the table begins 9 h, 54 charges, before the band): no input
    early = fi.Delivered(table, FACTOR, S).deviation(pd.Timestamp("2026-11-06 17:00"))
    assert early == fi.NO_INPUT and not early.valid and early.kg_thm == 0.0
    assert fi.Delivered(table, FACTOR, S).deviation(pd.Timestamp("2026-11-06 18:00")).valid  # 60 charges
    assert fi.Delivered(None, FACTOR, S).deviation(STEP) == fi.NO_INPUT
    assert fi.Delivered(table.iloc[:0], FACTOR, S).effect(STEP) == 0.0
    # a band with fewer charges than one per hour counts as the reference (a stop of charging)
    gap = table[(table.index < STEP) | (table.index >= STEP + pd.Timedelta(hours=3, minutes=40))]
    sparse = fi.Delivered(gap, FACTOR, S).deviation(STEP + pd.Timedelta(hours=8))
    assert sparse.valid and sparse.charges == 2 and sparse.kg_thm == 0.0
    # the deviation is clipped
    big = fi.Delivered(_charges(coke_after=9.0), FACTOR, S).deviation(STEP + pd.Timedelta(hours=8))
    assert big.kg_thm == S.clip_kg_thm
    low = fi.Delivered(_charges(coke_after=0.5), FACTOR, S).deviation(STEP + pd.Timedelta(hours=8))
    assert low.kg_thm == -S.clip_kg_thm
    # a charge without ferrous burden is left out; a charge without publication time counts 0.6 h later
    blank = table.copy()
    blank.loc[STEP + pd.Timedelta(hours=1), "ferrous_t"] = 0.0
    assert fi.Delivered(blank, FACTOR, S).n == len(table) - 1
    unstamped = fi.Delivered(_charges(received=False), FACTOR, S)
    origin = STEP + pd.Timedelta(hours=10)
    assert unstamped.known_until(origin) == pytest.approx(unstamped._hour(origin) - 2 / 3)  # the charge 40 min before


def test_the_settings_read_the_config_over_the_given_defaults() -> None:
    s = fi.Settings.from_config({"gain": 0.004, "hi_h": 9}, ref_h=168.0)
    assert (s.gain, s.lo_h, s.hi_h, s.ref_h, s.fill_h, s.rho_per_h) == (0.004, 4.0, 9.0, 168.0, 2.0, 0.85)
    assert fi.Settings.from_config(None, gain=0.125, ref_h=24.0) == fi.Settings(gain=0.125, ref_h=24.0)
    assert not fi.Settings.from_config({"gain": 0}, gain=0.125).active


# ------------------------------------------------------------------------------------------- the filter with an input
P = hf.Params()
GAIN = 0.4


def _taps_with_input(n: int = 3000, seed: int = 3) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Taps of the filter's model plus ``GAIN`` times a known input (a slow square wave of +-20), every 2 h, with
    their publication times (40 min later). Returns the taps, the input per tap and the publication times."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="2h")
    a = math.exp(-2.0 / P.tau_h)
    level, dev, y = 1480.0, 0.0, np.empty(n)
    u = np.where((np.arange(n) // 6) % 2 == 0, 20.0, -20.0)
    for i in range(n):
        level += rng.normal(0.0, math.sqrt(P.q_l_c2_per_h * 2.0))
        dev = a * dev + rng.normal(0.0, P.s_d_c * math.sqrt(1 - a * a))
        y[i] = level + dev + GAIN * u[i] + rng.normal(0.0, P.r_c)
    return pd.Series(y, index=idx), pd.Series(u, index=idx), pd.Series(idx + pd.Timedelta(minutes=40), index=idx)


def test_the_filter_runs_on_the_taps_less_their_effects() -> None:
    taps, u, _ = _taps_with_input()

    def effect(target: pd.Timestamp, origin: pd.Timestamp | None) -> float:
        return GAIN * float(u.get(target, 0.0))

    with_input, without = hf.filter_taps(taps, P, effect), hf.filter_taps(taps, P)
    z = np.array([s.z for s in with_input.steps[50:]])
    assert abs(z.mean()) < 0.06 and 0.95 < z.std() < 1.05  # the innovations are standard with the input
    assert np.std([s.z for s in without.steps[50:]]) > 1.08  # and too wide without it
    assert with_input.effect_at(0) == pytest.approx(GAIN * 20.0) and without.effect_at(0) == 0.0
    # each step expects the state plus the tap's effect; the state itself excludes it
    i = 100
    step, before = with_input.steps[i], with_input.steps[i - 1].state
    a = math.exp(-2.0 / P.tau_h)
    assert step.expected == pytest.approx(before.level + a * before.dev + GAIN * u.iloc[i])
    # a forecast adds the effect expected at its target
    state = with_input.steps[-1].state
    plain = hf.predict(state, state.t_h + 2.0, P)
    assert hf.predict(state, state.t_h + 2.0, P, 8.0).mean == pytest.approx(plain.mean + 8.0)
    assert hf.predict(state, state.t_h + 2.0, P, 8.0).sd_tap == plain.sd_tap
    when = taps.index[-1] + pd.Timedelta(hours=2)
    assert with_input.at(when, 8.0).mean == pytest.approx(plain.mean + 8.0)


def test_the_backtest_scores_the_forecast_with_the_input_known_at_its_origin() -> None:
    taps, u, received = _taps_with_input(1500)
    seen: list[tuple[pd.Timestamp, pd.Timestamp | None]] = []

    def effect(target: pd.Timestamp, origin: pd.Timestamp | None) -> float:
        seen.append((target, origin))
        return GAIN * float(u.get(target, 0.0))

    since = taps.index[200]
    rows = hf.backtest(taps, received, P, (2.0, 6.0), since=since, effect=effect)
    plain = hf.backtest(taps, received, P, (2.0, 6.0), since=since)
    assert len(rows) == len(plain) and list(rows.columns) == list(plain.columns)
    for h in (2.0, 6.0):
        a, b = hf.score(rows[rows["horizon_h"] == h]), hf.score(plain[plain["horizon_h"] == h])
        assert a["rmse_model_c"] < 0.95 * b["rmse_model_c"] and a["rmse_persistence_c"] == b["rmse_persistence_c"]
        assert 0.6 < a["within_1sd"] < 0.76
    # the taps' own effects are asked without an origin, each forecast's with the instant it is made at
    assert sum(1 for _, o in seen if o is None) == len(taps)
    forecasts = [(t, o) for t, o in seen if o is not None]
    assert len(forecasts) == len(rows) and all(o < t for t, o in forecasts)
    assert {round((t - o) / pd.Timedelta(hours=1), 6) for t, o in forecasts} == {2.0, 6.0}
