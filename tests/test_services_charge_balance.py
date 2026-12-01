"""Hourly charge balance (user decision 1 Dec 2026): each hour of the charge record through the Blend Mix Optimiser's
ledger. Fe charged is the dry ferrous burden x its Fe, hot metal closes on page 9's held C / Si / S less the dust's Fe,
per-charge figures are the hour's divided by its charges, the running 3 h compares with the production tag, hours
without charges or laboratory Fe are reported and not closed; the route answers the view to any signed-in user.
Synthetic rows only; no plant source is reached.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from services import charge_balance as cb
from utils.bmo.slag_balance import calculate_full_slag_balance
from utils.bmo.types import OreChemistry, OreInput

BMO_CFG = yaml.safe_load(open("src/config/setting_bmo.yml", encoding="utf-8"))["bmo"]


def hour(t: str = "2026-12-01 20:00:00", **over: Any) -> dict[str, Any]:
    row = {
        "time": pd.Timestamp(t),
        "CHARGES/HRS.": 6.5,
        "PRODUCTIONTONNESPERHR": 95.0,
        "SINTER_CALC_MT": 95.0,
        "SINTER_FE(T)%": 54.3, "SINTER_SIO2%": 5.6, "SINTER_AL2O3%": 3.3, "SINTER_CAO%": 10.6, "SINTER_MGO%": 2.4,
        "SINTER_MNO%": 0.15, "SINTER_TIO2%": 0.2, "SINTER_P%": 0.06, "SINTER_NA2O%": 0.05, "SINTER_K2O%": 0.06,
        "ORE_CALC_MT": 40.0, "ORE_TM%": 3.7,
        "ORE_FE(T)%": 59.2, "ORE_SIO2%": 3.9, "ORE_AL2O3%": 4.6, "ORE_CAO%": 0.1, "ORE_MGO%": 0.1, "ORE_MNO%": 0.1,
        "ORE_TIO2%": 0.25, "ORE_P%": 0.07,
        "TOTAL_PELLET_CALC_MT": 21.0, "PELLET_PCT_TM": 0.7,
        "PELLET_PCT_FE2O3": 63.7, "PELLET_PCT_SIO2": 3.0, "PELLET_PCT_AL2O3": 2.3, "PELLET_PCT_CAO": 0.9,
        "PELLET_PCT_MGO": 0.4,
        "FLUX_CALC_MT": 0.4, "FLUX_TM%": 0.2, "FLUX_SIO2%": 1.0, "FLUX_CAO%": 52.0, "FLUX_MGO%": 1.0,
        "COKE_CALC_MT": 27.8, "COKE_TM%": 4.0, "COKE_ASH%": 12.5,
        "NUTCOKE_CALC_MT": 6.9, "NUTCOKE_TM%": 7.0, "NUTCOKE_ASH%": 12.9,
        "PCI_CALC_MT": 17.9, "PCI_ASH%": 9.1, "PCI_IM%": 1.4,
        "CHEM_PCT_FE": 95.0, "SLAG_BASICITY": 1.08, "SLAG_PCT_AL2O3": 19.9, "SLAG_PCT_MGO": 7.5,
    }  # fmt: skip
    row.update(over)
    return row


@pytest.fixture(scope="module")
def basis() -> cb.Basis:
    return cb.Basis.from_config(BMO_CFG, None)


def test_basis_is_page_9s_held_chemistry_and_dust(basis) -> None:
    sb = BMO_CFG["slag_balance"]
    assert basis.settings.carbon_pct == sb["carbon_pct"] and basis.settings.silicon_pct == sb["silicon_pct"]
    assert basis.settings.fe_to_pig_iron_fraction == sb["fe_to_pig_iron_fraction"]
    assert basis.settings.tio2_to_slag is bool(sb["tio2_to_slag"])
    on = [d for d in BMO_CFG["dust_inputs"] if d.get("enabled", True)]
    assert [d["id"] for d in basis.dust] == [d["dust_id"] for d in on]
    # the operator's hot-metal chemistry is laid over the configuration, as on page 9 and in the optimiser
    held = cb.Basis.from_config(BMO_CFG, {"hot_metal_chemistry": {"silicon_pct": 0.45}})
    assert held.settings.silicon_pct == 0.45


def test_hour_closes_on_the_fe_charged(basis) -> None:
    r = cb.hour_balance(hour(), basis)
    assert r["valid"] and r["reason"] is None
    dry = 95.0 + 40.0 * (1 - 0.037) + 21.0 * (1 - 0.007)
    fe = 95.0 * 0.543 + 40.0 * (1 - 0.037) * 0.592 + 21.0 * (1 - 0.007) * 0.637  # pellet column read as Fe(T)
    assert r["ferrous_wet_t"] == pytest.approx(156.0)
    assert r["ferrous_dry_t"] == pytest.approx(dry)
    assert r["fe_charged_t"] == pytest.approx(fe, rel=1e-9)
    assert r["burden_fe_pct"] == pytest.approx(100 * fe / dry)
    # dust: the streams' kg per charge x the hour's charges, its Fe deducted before the hot metal closes
    dust_fe = sum(d["kg_per_charge"] * 6.5 / 1000 * d["Fe_pct"] / 100 for d in basis.dust)
    assert r["fe_dust_t"] == pytest.approx(dust_fe, rel=1e-9)
    st = basis.settings
    metal = 100 - st.carbon_pct - st.silicon_pct - st.sulphur_pct - st.other_pct
    fe_hm = (fe - dust_fe) * st.fe_to_pig_iron_fraction
    # Fe alone (Mn, P, Ti add a few tenths of a per cent of metal)
    lower = fe_hm * 100 / metal * (1 - st.pi_loss_pct / 100)
    assert lower < r["hm_model_t"] < lower * 1.01
    assert r["per_charge"]["hm_t"] == pytest.approx(r["hm_model_t"] / 6.5)
    assert r["per_charge"]["fe_t"] == pytest.approx(fe / 6.5)
    assert r["per_charge"]["slag_t"] == pytest.approx(r["slag_t"] / 6.5)
    assert r["slag_kg_thm"] == pytest.approx(1000 * r["slag_t"] / r["hm_model_t"])
    assert r["gap_pct"] == pytest.approx(100 * (r["hm_model_t"] / 95.0 - 1))
    assert 250 < r["slag_kg_thm"] < 420 and 0.9 < r["slag_cao_sio2"] < 1.4
    assert r["lab_cao_sio2"] == 1.08 and r["hm_fe_lab_pct"] == 95.0


def test_hour_equals_the_ledger_called_directly(basis) -> None:
    """Burden as page 9's ores with the hour's wet tonnes, the same ledger: one hot metal for one charge."""
    row = hour(FLUX_CALC_MT=0.0, COKE_CALC_MT=0.0, NUTCOKE_CALC_MT=0.0, PCI_CALC_MT=0.0)
    ores, qty, missing = cb.ores_of(row)
    assert not missing and set(qty) == {"sinter", "ore", "pellet"}
    direct = calculate_full_slag_balance(
        ores=[OreInput(o.ore_id, o.ore_id, 1e9, 0, 0, 100, OreChemistry(**vars(o.chemistry))) for o in ores],
        quantities_mt=qty,
        hot_metal_mt=1.0,
        settings=basis.settings,
        dust_inputs=cb.dust_of(6.5, basis),
    )
    r = cb.hour_balance(row, basis)
    assert r["hm_model_t"] == pytest.approx(direct.actual_pig_iron_mt, rel=1e-12)
    assert r["slag_t"] == pytest.approx(direct.total_slag_mt, rel=1e-12)


def test_fuel_ash_adds_slag_not_hot_metal(basis) -> None:
    bare = cb.hour_balance(hour(COKE_CALC_MT=0.0, NUTCOKE_CALC_MT=0.0, PCI_CALC_MT=0.0), basis)
    full = cb.hour_balance(hour(), basis)
    ash = 27.8 * 0.96 * 0.125 + 6.9 * 0.93 * 0.129 + 17.9 * 0.091  # dry fuel x ash, t
    assert full["slag_t"] - bare["slag_t"] == pytest.approx(ash, rel=0.15)  # less the ash's S, P, Fe, plus alkali
    assert abs(full["hm_model_t"] / bare["hm_model_t"] - 1) < 0.01


def test_hours_not_closed_say_why(basis) -> None:
    assert cb.hour_balance(hour(**{"CHARGES/HRS.": 0.0}), basis)["reason"] == "no charges in the hour"
    r = cb.hour_balance(hour(PELLET_PCT_FE2O3=None), basis)
    assert not r["valid"] and r["reason"] == "no laboratory pellet Fe"
    r = cb.hour_balance(hour(SINTER_CALC_MT=0.0, ORE_CALC_MT=0.0, TOTAL_PELLET_CALC_MT=0.0), basis)
    assert r["reason"] == "no ferrous burden charged"
    # pellet not charged: its missing analysis does not matter
    assert cb.hour_balance(hour(TOTAL_PELLET_CALC_MT=0.0, PELLET_PCT_FE2O3=None), basis)["valid"]


def test_running_three_hours_and_window(basis) -> None:
    times = pd.date_range("2026-12-01 14:00", periods=8, freq="h")
    rows = [hour(str(t), SINTER_CALC_MT=95.0 + (12.0 if i % 2 else 0.0)) for i, t in enumerate(times)]
    rows[5]["CHARGES/HRS."] = 0.0  # one hour without charges
    fd = pd.DataFrame(rows)
    out = cb.balance_rows(fd, basis, hours=4)
    assert [r["t"] for r in out] == [t.isoformat() for t in times[-4:]]
    last = out[-1]
    run = [r for r in cb.balance_rows(fd, basis, hours=8)[-3:] if r["valid"]]
    assert last["run_hours"] == len(run) == 2
    assert last["hm_model_run_t_h"] == pytest.approx(sum(r["hm_model_t"] for r in run) / 2)
    assert last["gap_run_pct"] == pytest.approx(100 * (sum(r["hm_model_t"] for r in run) / (2 * 95.0) - 1))
    view = cb.view_of(out, basis.note)
    assert view.latest is not None and view.latest.t == times[-1].isoformat()
    assert view.data_end == (times[-1] + pd.Timedelta(hours=1)).isoformat()
    w = view.window
    ok = [r for r in out if r["valid"]]
    assert w.hours == len(ok) == 3
    assert w.hm_model_t == pytest.approx(sum(r["hm_model_t"] for r in ok))
    assert w.gap_pct == pytest.approx(100 * (w.hm_model_t / (3 * 95.0) - 1))


def test_route_answers_the_view(monkeypatch) -> None:
    from tests.test_api_auth import PASSWORDS, build
    from tests.test_api_live import session_cookie

    basis = cb.Basis.from_config(BMO_CFG, None)
    view = cb.view_of(cb.balance_rows(pd.DataFrame([hour()]), basis, 24), basis.note)
    asked: list[int] = []
    monkeypatch.setattr(cb, "read_view", lambda hours=24: asked.append(hours) or view)
    app = build(redis_url=None)
    with TestClient(app, base_url="https://testserver") as c:
        assert c.get("/api/status/charge-balance").status_code == 401
        cookie = session_cookie(app, next(iter(PASSWORDS)))
        r = c.get("/api/status/charge-balance?hours=48", headers={"Cookie": cookie})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["latest"]["per_charge"]["hm_t"] == pytest.approx(view.latest.per_charge.hm_t)
        assert asked == [48]
        assert c.get("/api/status/charge-balance?hours=500", headers={"Cookie": cookie}).status_code == 422
