"""Oxygen as one setting and the charges as a result (user decision 8 Dec 2026), on the case report's calibration and the
reference yard.

With the controls held: O2 per air is the one oxygen setting. No entry holds the given value; an entry is the most the
plant may use, and a fixed production raises O2 per air from the given value only when a blast row binds or breaks,
never above the entry (the entry itself when it is below the given value). There is no oxygen-flow row (the flow is
the ratio times the air) and no charging row (the charges per hour are reported, not limited). Without held controls
the case report's oxygen-flow and charging rows apply as before. An optional charges ceiling (user decision 9 Dec 2026)
brings the charging row back with held controls, at the ceiling.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from utils.burden_engine import Engine, load_register
from utils.burden_engine.scenarios import (attainable_production, limits_from, needs_more_oxygen, oxygen_record,
                                           relax_steps, run_fixed, run_max, settings_from_regime)

THERMAL = dict(HMT=1470.0, hm_Si=0.3836, pci_kg_thm=190.0, nut_kg_thm=70.0)
CASE_CAL = os.path.join(os.path.dirname(__file__), "fixtures", "cal_2z_jul_oct_2026_case_report_15g.json")


@pytest.fixture(scope="module")
def eng():
    return Engine(cal=CASE_CAL)


@pytest.fixture(scope="module")
def s(eng):
    return settings_from_regime(None, THERMAL, eng.cal, pci_plant=190.0, nut_plant=70.0,
                                humidity_g=eng.cal["case"]["humidity_g"])


@pytest.fixture(scope="module")
def held():
    return replace(limits_from(load_register()), blast_limits=True, hold_controls=True)


def test_oxygen_range(eng, s, held):
    r = s.O2_per_air
    assert eng.oxygen_range(held, s) == (r, r)                                     # no entry: held
    assert eng.oxygen_range(replace(held, hold_controls=False, o2_per_air_max=0.07), s) == (r, r)
    lo, hi = eng.oxygen_range(replace(held, o2_per_air_max=r + 0.01), s)
    assert lo == r and hi == pytest.approx(r + 0.01)
    assert eng.oxygen_range(replace(held, o2_per_air_max=r - 0.01), s) == pytest.approx((r - 0.01, r - 0.01))
    # trimmed to RAFT max at the held hot-blast temperature
    lo, hi = eng.oxygen_range(replace(held, o2_per_air_max=0.12, RAFT_max=2300.0), s)
    assert lo == r and hi < 0.12 and eng.raft(replace(s, O2_per_air=hi)) == pytest.approx(2300.0, abs=0.5)
    assert eng.oxygen_grid(held, s) == [r]
    assert len(eng.oxygen_grid(replace(held, o2_per_air_max=r + 0.01), s, 5)) == 5


def test_no_charging_or_oxygen_flow_row_with_held_controls(eng, s, held):
    tight = replace(held, charges_per_h=3.0, O2_flow_max=100.0)                   # both would bind at once
    plan = run_fixed(eng, 2270.0, s, tight)["with_fuel"]
    assert plan["feasible"]
    assert "charging" not in plan["viol"] and "oxygen flow" not in plan["viol"]
    assert not {"charging", "oxygen flow"} & set(plan["binding"])
    assert plan["charging_cap_th"] is None
    assert plan["charges_per_h"] == pytest.approx(plan["charging_th"] / tight.charge_t)  # reported as a result
    # the case report's search keeps both rows
    limits = replace(tight, hold_controls=False)
    plan = eng.min_cost(prod_t_day=2270.0, s=eng.held_settings(limits, None, s), L=limits, fuel=True)
    assert plan["viol"]["charging"] > 0 and plan["viol"]["oxygen flow"] > 0


def test_fixed_production_raises_oxygen_only_when_the_blast_needs_it(eng, s, held):
    r = s.O2_per_air
    base = run_fixed(eng, 2270.0, s, held)
    assert base["oxygen"]["used"] == pytest.approx(r) and not base["oxygen"]["raised"]
    # an entry the plan does not need: the recent value stands
    easy = run_fixed(eng, 2270.0, s, replace(held, o2_per_air_max=r + 0.012))
    if not needs_more_oxygen(base["with_fuel"]):
        assert easy["oxygen"]["used"] == pytest.approx(r) and len(easy["oxygen"]["trace"]) == 1
        assert easy["with_fuel"]["cost"]["total"] == pytest.approx(base["with_fuel"]["cost"]["total"])
    # a target beyond the blast at the recent value: oxygen is raised up to the entry, never above it
    top = attainable_production(eng, eng.held_settings(held, None, s), held)["P_tday"]
    target = top + 40.0
    held_only = run_fixed(eng, target, s, held)
    assert not held_only["with_fuel"]["feasible"] and held_only["attainable"]["P_tday"] == pytest.approx(top, abs=1)
    raised = run_fixed(eng, target, s, replace(held, o2_per_air_max=r + 0.012))
    used = raised["oxygen"]["used"]
    assert raised["with_fuel"]["feasible"] and r < used <= r + 0.012 + 1e-9 and raised["oxygen"]["raised"]
    assert raised["with_fuel"]["settings"]["O2_per_air"] == pytest.approx(used)
    assert raised["ore_only"]["settings"]["O2_per_air"] == pytest.approx(used)
    # the cheapest level: no evaluated feasible level is cheaper
    costs = [c for _, ok, c in raised["oxygen"]["trace"] if ok]
    assert raised["with_fuel"]["cost"]["total"] == pytest.approx(min(costs))
    # an entry below the recent value: the plan uses the entry
    low = run_fixed(eng, 2200.0, s, replace(held, o2_per_air_max=r - 0.004))
    assert low["oxygen"]["used"] == pytest.approx(r - 0.004) and low["oxygen"]["lo"] == pytest.approx(r - 0.004)


def test_maximum_production_and_attainable_use_the_oxygen_range(eng, s, held):
    r = s.O2_per_air
    Lp = replace(held, blast_limits=False, process=True)
    at_r = run_max(eng, s, Lp)["result"]
    more = run_max(eng, s, replace(Lp, o2_per_air_max=r + 0.012))["result"]
    assert at_r["settings"]["O2_per_air"] == pytest.approx(r)
    assert r <= more["settings"]["O2_per_air"] <= r + 0.012 + 1e-9
    assert more["P_tday"] >= at_r["P_tday"] - 1.0


def test_charges_ceiling_with_held_controls(eng, s, held):
    """A ceiling on the charges per hour (user decision 9 Dec 2026, advanced settings): none by default; above the
    plan's rate it changes nothing; below it the charging row returns, at a fixed production on the blend and at
    maximum production on the production, and the value of limits prices it."""
    assert held.charging_rate is None and replace(held, hold_controls=False).charging_rate == held.charges_per_h
    base = run_fixed(eng, 2270.0, s, held)["with_fuel"]
    cph = base["charges_per_h"]
    high = run_fixed(eng, 2270.0, s, replace(held, charges_ceiling=cph + 0.5))["with_fuel"]
    assert high["feasible"] and high["cost"]["total"] == pytest.approx(base["cost"]["total"])
    assert high["charging_cap_th"] == pytest.approx(held.charge_t * (cph + 0.5))
    assert high["viol"]["charging"] == 0.0 and "charging" not in high["binding"]
    tight = replace(held, charges_ceiling=cph - 0.1)
    low = run_fixed(eng, 2270.0, s, tight)
    p = low["with_fuel"]
    if p["feasible"]:   # a richer blend: fewer non-coke tonnes per tHM, never cheaper
        assert p["charges_per_h"] <= cph - 0.1 + 1e-4 and "charging" in p["binding"]
        assert p["cost"]["total"] >= base["cost"]["total"] - 1e-6
    else:               # no blend charges that little: the attainable production names the row
        assert "charging" in low["attainable"]["breaks"]
    labels = [label for label, _ in relax_steps(eng, tight, s)]
    assert "Charges ceiling +0.1 per hour" in labels and "Charges per hour +0.1" not in labels
    Lp = replace(held, blast_limits=False, process=True)
    top = run_max(eng, s, Lp)["result"]
    capped = run_max(eng, s, replace(Lp, charges_ceiling=top["charges_per_h"] - 0.3))["result"]
    assert capped["P_tday"] < top["P_tday"] - 1.0
    assert capped["charges_per_h"] <= top["charges_per_h"] - 0.3 + 1e-3


def test_configured_ceiling():
    """``burden_optimiser.yml → charging.ceiling_per_h`` is the ceiling of every held-controls run (user decision
    9 Dec 2026), above the normal rate, and the reference view gives the form the same charging."""
    from config.config_loader import load_config
    from services.optimiser_reference import charging_reference

    charging = load_config("burden_optimiser.yml")["burden_optimiser"]["charging"]
    ref = charging_reference()
    assert ref.ceiling_per_h == charging["ceiling_per_h"] and ref.charge_t == charging["charge_t"]
    assert ref.ceiling_per_h > ref.normal_per_h == charging["charges_per_h"]
    L = limits_from(load_register(), None, charging)
    assert L.charges_ceiling == ref.ceiling_per_h
    assert replace(L, hold_controls=True).charging_rate == ref.ceiling_per_h   # held controls: the ceiling
    assert L.charging_rate == charging["charges_per_h"]                        # the case report's search: as before
    assert limits_from(load_register(), None, charging, charges_ceiling=6.9).charges_ceiling == 6.9   # a request


def test_limits_view_reports_the_ceiling():
    from services.optimiser_results import limits_view

    held = dict(hold_controls=True, charges_per_h=6.5, charges_ceiling=7.0, O2_flow_max=6500.0)
    v = limits_view(held)
    assert v.charges_per_h == 7.0 and v.charges_ceiling_per_h == 7.0 and v.o2_flow_max_nm3h is None
    v = limits_view(dict(held, charges_ceiling=None))
    assert v.charges_per_h is None and v.charges_ceiling_per_h is None
    v = limits_view(dict(held, hold_controls=False))
    assert v.charges_per_h == 6.5 and v.charges_ceiling_per_h is None


def test_oxygen_record_and_relaxations(eng, s, held):
    assert oxygen_record(eng, replace(held, hold_controls=False), s, s.O2_per_air) is None
    rec = oxygen_record(eng, replace(held, o2_per_air_max=s.O2_per_air + 0.01), s, s.O2_per_air + 0.004)
    assert rec["entered"] == pytest.approx(s.O2_per_air + 0.01) and rec["raised"] and rec["recent"] == s.O2_per_air
    labels = [label for label, _ in relax_steps(eng, held, s)]
    assert "Charges per hour +0.1" not in labels and "Oxygen-flow limit +200 Nm³/h" not in labels
    assert "Oxygen per air +0.002" in labels
    labels = [label for label, _ in relax_steps(eng, replace(held, hold_controls=False), s)]
    assert "Charges per hour +0.1" in labels and "Oxygen-flow limit +200 Nm³/h" in labels
