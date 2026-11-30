"""Live model view of the Blend & Fuel Optimiser (user decisions 12 Nov 2026): the data clock, fuel and blast now, the
coke balance with the charged coke of the last charges, the HMT filter with its band, score and check, the twin's
hourly windows with the PCI guard, page 11's model check on the FORGE view, the hot-metal Si filter and the fuel
delivered by the charges as an input of both forecasts (user decision 30 Nov 2026), and the route."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data.twin.engine import build_engine, session_factory
from data.twin.models import TwinBase
from data.twin.repositories import TwinStore
from services import forge, live_model
from services import store as store_service
from tests.test_api_auth import PASSWORDS, build
from tests.test_api_live import session_cookie
from utils.coke_energy import fuel_input
from utils.coke_energy.charge_record import charge_table

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)  # 14:30 IST


@pytest.fixture()
def twin(tmp_path):
    engine = build_engine(f"sqlite:///{tmp_path / 'twin.db'}")
    TwinBase.metadata.create_all(engine)
    store = TwinStore(session_factory(engine), engine)
    store_service.use(store)
    yield store
    store_service.reset()
    store.dispose()


def _windows(store: TwinStore, hours: int = 60, stuck: tuple[int, ...] = ()) -> None:
    for h in range(hours, 0, -1):
        end = NOW - timedelta(hours=h)
        store.snapshots.upsert(
            {
                "window_start": end - timedelta(hours=8),
                "window_end": end,
                "evaluated_at": end,
                "status": "complete",
                "k_trace": 300.0 + h % 5,
                "k_forge": 302.0 + h % 3,
                "k_strata": 301.0,
                "k_charged": 320.0,
                "quantities": {
                    "hmt_c": 1480.0,
                    "pci_kg_thm": 30.0 if h in stuck else 195.0,
                    "tau_cz_h": 2.1,
                    "tau_raceway_h": 6.0,
                    "eta_co_pct": 46.0,
                    "eta_co_forge_pct": 46.5,
                    "top_gas_c": 150.0,
                    "top_gas_forge_c": 155.0,
                },
                "flags": {"hmt_forecast_gate": "pending"},
            }
        )


def _taps() -> pd.DataFrame:
    """Taps every 2 h (naive IST) around 1,480 °C, published 40 min after the tap."""
    idx = pd.date_range("2026-10-18 06:00", "2026-11-12 14:00", freq="2h")
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"hmt": 1480.0 + rng.normal(0.0, 12.0, len(idx)), "received": idx + pd.Timedelta(minutes=40)}, index=idx
    )


def _charges() -> pd.DataFrame:
    """A charge every 10 min, 4.5 t coke on 25 t ferrous burden (180 kg/t), published 30 min later."""
    times = pd.date_range("2026-11-08 14:00", "2026-11-12 14:20", freq="10min")  # naive IST
    raw = pd.DataFrame({"coke_1_mt": 4.5, "nut_coke_1_mt": 1.1, "sinter_1_mt": 19.0, "ore_1_mt": 6.0}, index=times)
    return charge_table(raw, times, times + pd.Timedelta(minutes=30))


def _analyses() -> pd.DataFrame:
    """The hot-metal frame of the source: the taps of ``_taps`` with their Si (0.45 ± 0.08 %), one analysis missing
    and one outside the valid range."""
    t = _taps()
    si = 0.45 + np.random.default_rng(2).normal(0.0, 0.08, len(t))
    si[5], si[9] = np.nan, 2.4
    return pd.DataFrame(
        {"t": t.index, "hmt_gt_1480c": t["hmt"].to_numpy(), "chem_pct_si": si, "received": t["received"].to_numpy()}
    )


#: From here every charge carries 5.0 t coke instead of 4.5 t on 25 t ferrous burden (IST, 6.5 h before ``NOW``).
FUEL_STEP = pd.Timestamp("2026-11-12 08:00")


def _long_charges() -> pd.DataFrame:
    """The charge record over the fuel inputs' read (33 days), with the step of ``FUEL_STEP``."""
    times = pd.date_range("2026-10-09 00:00", "2026-11-12 14:20", freq="10min")
    raw = pd.DataFrame({"coke_1_mt": 4.5, "nut_coke_1_mt": 1.1, "sinter_1_mt": 19.0, "ore_1_mt": 6.0}, index=times)
    raw.loc[raw.index >= FUEL_STEP, "coke_1_mt"] = 5.0
    return charge_table(raw, times, times + pd.Timedelta(minutes=30))


def _status() -> SimpleNamespace:
    at = NOW - timedelta(seconds=20)

    def tag(key: str, value: float, setpoint: float | None = None) -> SimpleNamespace:
        return SimpleNamespace(key=key, value=value, at=at, setpoint=setpoint)

    return SimpleNamespace(
        parameters=[
            tag("pci_rate", 200.0, 204.0), tag("production_rate", 90.0), tag("hbt", 1193.0),
            tag("hot_blast_volume", 109800.0), tag("oxygen_flow", 5690.0), tag("raft", 2217.0),
            tag("co_utilization", 42.3), tag("uptake_avg", 212.0),
        ],
        freshness=SimpleNamespace(data_at=at, telemetry="live"),
    )  # fmt: skip


def _view(store: TwinStore, **overrides) -> live_model.LiveModelView:
    args = {
        "now": NOW, "taps": lambda a, b: _taps(), "charges": lambda a, b: _charges(), "process": _status,
        "shifts": _shifts(), "built_at": NOW, "cfg": {"model_check": {}}, "settings": live_model.Settings(),
    } | overrides  # fmt: skip
    return live_model.LiveModelView.model_validate(live_model.view(store, **args))


def _shifts() -> pd.DataFrame:
    keys = [f"2026-11-1{d}_{s}" for d, s in zip("0001112", "ABCABCA", strict=True)]
    return pd.DataFrame(
        {
            "sdate": pd.to_datetime(["2026-11-10"] * 3 + ["2026-11-11"] * 3 + ["2026-11-12"]),
            "shift": list("ABCABCA"),
            "t_mid": pd.to_datetime(
                [
                    "2026-11-10 10:00",
                    "2026-11-10 18:00",
                    "2026-11-11 02:00",
                    "2026-11-11 10:00",
                    "2026-11-11 18:00",
                    "2026-11-12 02:00",
                    "2026-11-12 10:00",
                ]
            ),  # fmt: skip
            "stable": [True, True, True, True, True, False, True],
            "K_burnt": [300.0, 305.0, 298.0, 301.0, 303.0, 299.0, 302.0],
            "K_energy": [302.0, 303.0, 300.0, 299.0, 305.0, 330.0, 300.0],
            "K_obal": [301.0, 304.0, 299.0, 300.0, 304.0, 298.0, 301.0],
            "K_charged": [320.0] * 7,
        },
        index=keys,
    )


def test_the_view_composes_clock_process_coke_hmt_windows_and_the_shift_check(twin) -> None:
    _windows(twin)
    v = _view(twin)
    assert v.hours == 48 and len(v.hourly) == 48 and v.latest is not None and v.notes == []
    assert v.latest.end == NOW - timedelta(hours=1) and v.latest.k_burnt == 301.0 and v.latest.k_forge == 303.0
    assert v.latest.eta_co_pct == 46.0 and v.latest.top_gas_forge_c == 155.0 and v.latest.tau_cz_h == 2.1
    # the data clock: process tags 20 s old, the newest charge 14:20 IST published 14:50, the newest tap 14:00
    clock = {s.key: s for s in v.clock.sources}
    assert list(clock) == ["process", "charges", "taps"] and clock["process"].age_min == pytest.approx(1 / 3)
    assert clock["charges"].newest == NOW - timedelta(minutes=10) and clock["charges"].delay_min == 30
    assert clock["charges"].received == NOW + timedelta(minutes=20) and clock["charges"].age_min == pytest.approx(10)
    assert clock["taps"].newest == NOW - timedelta(minutes=30) and clock["taps"].delay_min == 40
    assert "published once an hour (median age of a charge at publication 30 min)" in v.clock.notice
    # fuel and blast now: the status tags and PCI in t/h = rate x production; a tag the snapshot lacks has no value
    tags = {r.key: r for r in v.process.readings}
    assert v.process.telemetry == "live" and v.process.at == NOW - timedelta(seconds=20)
    assert tags["pci_rate"].value == 200.0 and tags["pci_rate"].setpoint == 204.0 and tags["pci_rate"].unit == "kg/tHM"
    assert tags["pci_t_h"].value == pytest.approx(18.0) and tags["o2_injection"].value is None
    # the coke balance: K_charged 320 for 180 kg coke per t ferrous -> factor 320 / 180; the last 6 charges the same
    c = v.coke
    assert c.charged_basis == "windows" and c.charged_factor == pytest.approx(320.0 / 180.0) and c.charged_charges == 6
    assert c.charged_now == pytest.approx(320.0) and c.charged_last == NOW - timedelta(minutes=10)
    assert c.charged_first == NOW - timedelta(minutes=60) and c.charged_received == NOW + timedelta(minutes=20)
    assert c.window_end == v.latest.end and (c.burnt, c.model, c.charged_window) == (301.0, 303.0, 320.0)
    assert c.gap == pytest.approx(2.0) and c.limit == 8.0 and c.state == "ok" and "+2.0 kg/tHM" in c.text
    # the taps shown are those of the hours; the HMT filter ran over all of them
    assert len(v.taps) == 24 and all(NOW - timedelta(hours=48) <= t.at <= NOW for t in v.taps)
    assert v.taps[-1].received == v.taps[-1].at + timedelta(minutes=40)
    h = v.hmt
    assert h.available and not h.stale and h.taps_used == len(_taps()) and h.last_tap == v.taps[-1]
    assert h.tap_interval_h == pytest.approx(2.0) and h.tap_age_h == pytest.approx(0.5)
    assert h.now is not None and h.now.at == NOW and 1465 < h.now.value < 1495
    assert h.next_tap is not None and h.next_tap.at == NOW + timedelta(minutes=90) and h.next_tap.sd > h.now.sd
    assert h.ahead is not None and h.ahead.at == NOW + timedelta(hours=6) and h.ahead.sd > h.next_tap.sd
    # a cold tap is one below the lower edge of BAND-02 unless the config names a temperature
    assert h.p_cold_next is not None and 0 < h.p_cold_next < 0.1 and h.cold_tap_c == 1440.0 and h.horizon_h == 6.0
    set_c = _view(twin, settings=live_model.Settings(cold_tap_c=1470.0)).hmt
    assert set_c.cold_tap_c == 1470.0 and set_c.p_cold_next is not None and set_c.p_cold_next > h.p_cold_next
    # the band runs from the newest tap to the horizon and widens with the lead; the estimate has a point per tap shown
    assert h.band[0].at == h.last_tap.at and h.band[-1].at == NOW + timedelta(hours=6)
    widths = [b.hi - b.lo for b in h.band]
    assert widths == sorted(widths) and any(b.at == NOW for b in h.band) and len(h.estimate) == 24
    assert h.plant_band is not None and (h.plant_band.lo, h.plant_band.hi, h.plant_band.fact) == (1440, 1520, "BAND-02")
    # the score: every tap of the last 14 days against the forecast made 2 h and 6 h before it; white-noise taps are
    # forecast better by the level than by the last tap held
    assert [s.horizon_h for s in h.scores] == [2.0, 6.0] and all(s.days == 14 and s.n > 150 for s in h.scores)
    assert all(s.verdict == "better" and s.ratio is not None and s.ratio < 0.9 for s in h.scores)
    assert "for the last tap held" in h.scores[0].text and h.check.state in ("ok", "watch") and h.check.text
    # page 11's model check: stable shifts only (the unstable 330 is not scored), on track, its thresholds
    k = v.shifts
    assert k is not None and k.days == 14 and k.state == "ok" and k.energy.n == 6 and k.oxygen.n == 6
    assert k.energy.bias is not None and abs(k.energy.bias) < 8 and k.latest_shift == "2026-11-12_A"
    assert k.age_days == 0 and k.thresholds["bias_kgthm"] == 8.0 and len(k.rows) == 7
    assert [r.stable for r in k.rows].count(False) == 1 and k.built_at == NOW


def test_a_window_with_a_stuck_pci_tag_shows_no_coke_rates(twin) -> None:
    _windows(twin, hours=30, stuck=(1, 2, 3))
    v = _view(twin, hours=24)
    assert [w.valid for w in v.hourly[-4:]] == [True, False, False, False]
    assert v.latest is not None and not v.latest.valid and v.latest.k_burnt is None and v.latest.k_forge is None
    assert v.latest.pci_kg_thm == 30.0 and v.latest.eta_co_pct == 46.0  # the measured quantities stay
    assert v.coke.state == "unknown" and "PCI is outside the valid range" in v.coke.text and v.coke.gap is None
    assert v.coke.charged_now == pytest.approx(320.0)  # from the valid windows' factor
    assert any("3 of the 24 windows have a PCI outside 80–320 kg/tHM" in n for n in v.notes)
    # model − burnt beyond the limit is a watch
    biased = live_model.coke_balance({"end": NOW, "k_burnt": 300.0, "k_forge": 290.5, "valid": True}, {}, 8.0)
    assert biased["state"] == "watch" and "−9.5 kg/tHM" in biased["text"] and biased["charged_basis"] == "none"


def test_the_hmt_view_checks_the_newest_tap_and_flags_stale_taps(twin) -> None:
    _windows(twin, hours=10)
    taps = _taps()
    hot = taps.copy()
    hot.iloc[-1, hot.columns.get_loc("hmt")] = 1560.0  # far above the band
    v = _view(twin, taps=lambda a, b: hot)
    assert v.hmt.check.state == "watch" and v.hmt.check.rule == "single" and "σ above the expected" in v.hmt.check.text
    assert v.hmt.check.value == 1560.0 and v.hmt.check.z is not None and v.hmt.check.z > 2
    # no tap for a day: the estimate is the level with the full band, and the view says so
    old = taps[taps.index <= pd.Timestamp("2026-11-11 12:00")]
    v = _view(twin, taps=lambda a, b: old)
    assert v.hmt.stale and v.hmt.tap_age_h == pytest.approx(26.5) and v.hmt.now is not None and v.hmt.now.sd > 14
    assert any("No tap published for 26 h" in n for n in v.notes)
    # a series without publication times (the status service's form) and too few taps
    few = _view(twin, taps=lambda a, b: taps["hmt"].iloc[-5:])
    assert not few.hmt.available and few.hmt.now is None and few.hmt.band == [] and few.hmt.check.state == "unknown"
    assert len(few.taps) == 5 and few.taps[0].received is None and any("needs 8" in n for n in few.notes)


def test_the_si_filter_runs_on_the_analyses_of_the_taps(twin) -> None:
    _windows(twin)
    v = _view(twin, taps=lambda a, b: _analyses())
    frame = _analyses()
    valid = frame["chem_pct_si"].between(0.05, 1.5)
    si, h = v.si, v.hmt
    assert si is not None and si.available and si.taps_used == int(valid.sum()) == len(frame) - 2
    assert h.available and h.taps_used == len(frame)  # the HMT of the same frame
    assert len(si.taps) == 24 and si.last_tap == si.taps[-1] and si.last_tap.at == NOW - timedelta(minutes=30)
    assert si.last_tap.value == pytest.approx(frame["chem_pct_si"].iloc[-1]) and si.last_tap.received is not None
    assert si.now is not None and si.now.at == NOW and 0.38 < si.now.value < 0.52 and 0 < si.now.sd < 0.15
    assert si.next_tap is not None and si.next_tap.at == NOW + timedelta(minutes=90) and si.next_tap.sd > si.now.sd
    # the Si forecast reaches 4 h and is scored at 2 h and 4 h; a low analysis is one below the lower edge of BAND-03
    assert si.horizon_h == 4.0 and si.ahead is not None and si.ahead.at == NOW + timedelta(hours=4)
    assert si.band[0].at == si.last_tap.at and si.band[-1].at == NOW + timedelta(hours=4) and len(si.estimate) == 24
    assert [s.horizon_h for s in si.scores] == [2.0, 4.0] and all(
        s.n > 150 and s.verdict == "better" for s in si.scores
    )
    assert "% against ±" in si.scores[0].text and si.scores[0].rmse_model_pct == pytest.approx(0.08, abs=0.015)
    assert si.plant_band is not None and (si.plant_band.lo, si.plant_band.hi, si.plant_band.fact) == (
        0.2,
        0.8,
        "BAND-03",
    )
    assert si.low_pct == 0.2 and si.p_low_next is not None and 0 < si.p_low_next < 0.15
    assert si.check.state in ("ok", "watch") and "%" in si.check.text and si.tap_interval_h == pytest.approx(2.0)
    # a configured limit overrides the band's edge; switched off, or on taps without Si, the view carries none
    high = _view(
        twin, taps=lambda a, b: _analyses(), settings=live_model.Settings(si=live_model.SiSettings(low_pct=0.4))
    )
    assert high.si is not None and high.si.low_pct == 0.4 and high.si.p_low_next > si.p_low_next
    off = live_model.Settings(si=live_model.SiSettings(enabled=False))
    assert _view(twin, taps=lambda a, b: _analyses(), settings=off).si is None and _view(twin).si is None
    # fewer analyses than the filter needs: the taps are shown, no estimate
    few = _view(twin, taps=lambda a, b: _analyses().iloc[-5:])
    assert few.si is not None and not few.si.available and len(few.si.taps) == 5 and few.si.now is None
    assert few.si.check.state == "unknown" and few.si.low_pct == 0.2 and few.si.scores == []


def test_the_fuel_delivered_enters_the_hmt_and_si_forecasts(twin) -> None:
    _windows(twin)
    args = {"taps": lambda a, b: _analyses(), "charges": lambda a, b: _long_charges()}
    v = _view(twin, **args)
    # the next tap is expected at 16:00 IST: its band 08:00-12:00 lies after the step, the references before it;
    # 0.02 t coke per t ferrous more at the factor of the stored windows (320 / 180)
    factor = v.coke.charged_factor
    dev = factor * 1000.0 * 0.5 / 25.0
    assert factor == pytest.approx(320.0 / 180.0) and dev == pytest.approx(35.56, abs=0.01)
    for part, gain, effect in ((v.hmt, 0.125, v.hmt.fuel_effect_c), (v.si, 0.004, v.si.fuel_effect_pct)):
        f = part.fuel
        assert f is not None and f.deviation_kg_thm == pytest.approx(dev) and f.known_share == 1.0 and f.charges == 24
        assert (f.lo_h, f.hi_h) == (4.0, 8.0) and effect == pytest.approx(gain * dev)
        assert "+35.6 kg/tHM" in f.text and "100 % of the band charged" in f.text
    assert v.hmt.fuel.ref_h == 24.0 and v.si.fuel.ref_h == 168.0
    assert v.hmt.fuel_gain_c_per_kg_thm == 0.125 and v.si.fuel_gain_pct_per_kg_thm == 0.004
    assert "+4.4 °C on the next tap" in v.hmt.fuel.text and "+0.142 % on the next tap" in v.si.fuel.text
    # each score also gives the forecast without the input
    for s in v.hmt.scores:
        assert s.rmse_no_input_c is not None and "Without the fuel input: ±" in s.text
    assert all(s.rmse_no_input_pct is not None for s in v.si.scores)
    # without the inputs: no fuel block, and a lower next tap (the step raises the forecast)
    none = fuel_input.Settings()
    plain = _view(twin, **args, settings=live_model.Settings(fuel=none, si=live_model.SiSettings(fuel=none)))
    assert plain.hmt.fuel is None and plain.si.fuel is None and plain.hmt.fuel_effect_c is None
    assert plain.hmt.fuel_gain_c_per_kg_thm == 0.0 and plain.hmt.scores[0].rmse_no_input_c is None
    assert "Without the fuel input" not in plain.hmt.scores[0].text
    assert 2.0 < v.hmt.next_tap.value - plain.hmt.next_tap.value < 4.5
    assert 0.07 < v.si.next_tap.value - plain.si.next_tap.value < 0.143
    assert v.hmt.next_tap.sd == pytest.approx(plain.hmt.next_tap.sd)
    # 6 h ahead (20:30 IST) the band 12:30-16:30 is charged to 14:00: the published part and the newest charges
    # held with their persistence, less than the full deviation
    assert 0.0 < v.hmt.ahead.value - plain.hmt.ahead.value < 0.125 * dev
    # steady charging: no deviation; a reference with fewer than 60 charges: the input is left out and the view says so
    steady = _view(twin, taps=lambda a, b: _analyses())
    assert steady.si.fuel.deviation_kg_thm == pytest.approx(0.0, abs=1e-9) and "+0.0 kg/tHM" in steady.si.fuel.text
    assert "+0.000 % on the next tap" in steady.si.fuel.text and steady.hmt.fuel_effect_c == pytest.approx(
        0.0, abs=1e-9
    )
    short = _view(twin, taps=lambda a, b: _analyses(), charges=lambda a, b: _long_charges()["2026-11-12 02:00":])
    for part in (short.hmt, short.si):
        assert part.fuel is not None and part.fuel.deviation_kg_thm is None and part.fuel.known_share is None
        assert "Fewer than 60 charges" in part.fuel.text and "no fuel input" in part.fuel.text
    assert (
        short.hmt.fuel_effect_c is None and short.si.fuel_effect_pct is None and short.coke.charged_basis == "default"
    )
    # the charge record is read over the scored days, the settling days and the longest reference
    reads: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    _view(twin, taps=args["taps"], charges=lambda a, b: reads.append((a, b)) or _long_charges())
    assert live_model.Settings().fuel_days == 33 and reads[0][0] == pd.Timestamp("2026-10-10 14:30")
    assert live_model.Settings(fuel=none, si=live_model.SiSettings(fuel=none)).fuel_days == 4
    # the data clock still takes the delay of the newest days' charges
    assert {s.key: s for s in v.clock.sources}["charges"].delay_min == 30


def test_the_settings_read_the_shipped_config() -> None:
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load((Path(live_model.__file__).parents[1] / "config" / "coke_energy.yml").read_text("utf-8"))
    s = live_model.Settings.from_config(cfg)
    assert s == live_model.Settings()  # the shipped values are the defaults of the code
    assert (s.fuel.gain, s.fuel.ref_h, s.si.fuel.gain, s.si.fuel.ref_h) == (0.125, 24.0, 0.004, 168.0)
    assert (s.si.filter.tau_h, s.si.filter.s_d_c, s.si.filter.r_c) == (3.45, 0.174, 0.117)
    off = live_model.Settings.from_config(
        {"twin": {"live_model": {"hmt": {"fuel_input": {"gain": 0}}, "si": {"enabled": False}}}}
    )
    assert not off.fuel.active and not off.si.enabled and off.si.fuel.active


def test_the_check_watches_a_biased_model_and_says_when_shifts_are_too_few() -> None:
    from utils.burden_engine.model_check import Thresholds

    shifts = _shifts()
    shifts["K_energy"] = shifts["K_burnt"] + 15.0
    today = pd.Timestamp("2026-11-12")
    c = live_model.shift_check(shifts, 14, thresholds=Thresholds(), today=today)
    assert c["state"] == "watch" and "bias +15.0" in c["reason"]
    few = live_model.shift_check(shifts.iloc[:3], 14, thresholds=Thresholds(), today=today)
    assert few["state"] == "insufficient" and few["energy"]["n"] == 3 and few["age_days"] == 2
    nothing = live_model.shift_check(None, 7, thresholds=Thresholds(), today=today)
    assert nothing["state"] == "insufficient" and nothing["rows"] == [] and nothing["latest_shift"] is None


def test_without_its_sources_the_view_stands_with_notes(twin, monkeypatch) -> None:
    _windows(twin, hours=10)

    def down(*args):
        raise ConnectionError("unreachable")

    def no_view():
        raise forge.ViewUnavailable("The FORGE view has not been built yet: the twin.forge job writes it hourly.")

    monkeypatch.setattr(forge, "load", no_view)
    v = _view(twin, taps=down, charges=down, process=down, shifts="load")
    assert len(v.hourly) == 10 and v.taps == [] and v.shifts is None and not v.hmt.available
    assert v.process.readings == [] and v.process.telemetry == "offline" and v.coke.charged_now is None
    assert v.coke.burnt == v.latest.k_burnt and v.coke.state == "ok"  # the stored window still stands
    assert all(s.newest is None for s in v.clock.sources) and "published once an hour." in v.clock.notice
    for part in ("tap temperatures", "charge record", "process tags", "FORGE view"):
        assert any(part in n for n in v.notes), part
    empty = _view(twin, now=NOW - timedelta(days=30), shifts=None)
    assert empty.hourly == [] and empty.latest is None and empty.coke.state == "unknown"
    assert any("No twin window" in n for n in empty.notes)


def test_the_route_serves_the_view_to_users(twin, monkeypatch) -> None:
    _windows(twin, hours=20)
    monkeypatch.setattr(live_model, "_taps", lambda a, b: _taps())
    monkeypatch.setattr(live_model, "_charges", lambda a, b: _charges())
    monkeypatch.setattr(live_model, "_status_view", _status)
    monkeypatch.setattr(forge, "load", lambda: forge.StoredView(meta={"built_at": NOW.isoformat()}, shifts=_shifts()))
    app = build()
    with TestClient(app, base_url="https://testserver") as client:
        cookies = {u: session_cookie(app, u) for u in PASSWORDS}
        assert client.get("/api/optimiser/live-model").status_code == 401
        r = client.get("/api/optimiser/live-model?hours=12&days=7", headers={"Cookie": cookies["op"]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["hours"] == 12 and body["shifts"]["days"] == 7 and body["process"]["telemetry"] == "live"
        assert [s["key"] for s in body["clock"]["sources"]] == ["process", "charges", "taps"]
        assert body["hmt"]["cold_tap_c"] == 1440.0 and body["coke"]["limit"] == 8.0
        assert body["si"] is None and body["hmt"]["fuel"]["ref_h"] == 24.0  # these taps carry no Si
        assert client.get("/api/optimiser/live-model?hours=4", headers={"Cookie": cookies["op"]}).status_code == 422
        schemas = client.get("/api/openapi.json").json()["components"]["schemas"]
        for name, keys in {
            "LiveModelWindow": ("k_burnt", "valid", "top_gas_forge_c"),
            "CokeBalance": ("charged_now", "gap", "limit"),
            "HmtView": ("now", "next_tap", "p_cold_next", "band", "fuel", "fuel_effect_c"),
            "SiView": ("now", "next_tap", "p_low_next", "band", "taps", "fuel_gain_pct_per_kg_thm"),
            "FuelInput": ("deviation_kg_thm", "known_share", "ref_h"),
            "SiScore": ("rmse_model_pct", "rmse_no_input_pct"),
        }.items():
            assert all(schemas[name]["properties"][k].get("description") for k in keys), name
