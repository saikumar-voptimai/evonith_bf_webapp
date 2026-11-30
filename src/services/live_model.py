"""Live model view of the Blend & Fuel Optimiser (user decisions 12 Nov 2026): the energy model against the furnace.

The operator wants to see, before trusting a plan, how the optimiser's model is doing on the furnace right now and
over the last days, and what the hot-metal temperature will do next. This module composes that view from what the
worker stores and from three reads (the status snapshot, the per-charge record, the taps); a request never runs the
pipeline, a balance or the network.

* ``clock``: how old each data stream is. Process tags arrive every 10 s; the charge record is published once an
  hour and the taps after each cast, so every per-tonne figure follows the charge record. The notice states it.
* ``process``: fuel and blast now from the status snapshot (PCI in kg/tHM and t/h, hot blast, oxygen, RAFT, ηCO,
  top-gas temperature).
* ``coke``: charged coke of the last charges (``utils.coke_energy.charge_record``), the coke the blast burnt and the
  energy balance over the newest 8-hour window, model − burnt against the model check's bias limit.
* ``hmt``: the tap filter (``utils.coke_energy.hmt_filter``): estimate now, the next tap with the chance of a cold
  tap, the temperature ``horizon_h`` ahead, a band that widens with the lead, its score against the last tap held
  over the last ``SCORE_DAYS`` (every tap against the forecast made h hours before it with the taps published by
  then) and a check of the newest tap against the band.
* ``hourly``: the twin's stored windows of the last ``hours`` (8 h ending at each full hour, ``twin.evaluate``):
  burnt coke (TRACE), the energy balance (FORGE, Fixed-ω), STRATA-ω, charged coke, ηCO and top-gas temperature
  measured and of the balance. A window whose PCI lies outside the valid range carries no coke rates.
* ``shifts``: the model check of page 11 on the FORGE view (``services.forge``): burnt coke next to the energy- and
  oxygen-balance predictions per shift over the last ``days``, the verdict (``utils.burden_engine.model_check``)
  and both models' statistics.

Times are UTC in the payload (the SPA formats IST). Pure composition; the loaders are arguments for the tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from services import forge, twin_views
from utils.burden_engine import model_check as mc
from utils.coke_energy import charge_record, fuel_input, hmt_filter, hmt_forecast
from utils.memo import memo

PLANT_TZ = twin_views.PLANT_TZ
DEFAULT_HOURS = 48
MAX_HOURS = 24 * 14
PERIOD_DAYS = (7, 14, 30)
SCORE_DAYS = 14
#: Window quantities of the view (snapshot ``quantities`` key -> view key).
QUANTITIES = {
    "hmt_c": "hmt_c",
    "tau_cz_h": "tau_cz_h",
    "tau_raceway_h": "tau_raceway_h",
    "eta_co_pct": "eta_co_pct",
    "eta_co_forge_pct": "eta_co_forge_pct",
    "top_gas_c": "top_gas_c",
    "top_gas_forge_c": "top_gas_forge_c",
    "hm_si_pct": "hm_si_pct",
    "production_t_h": "production_t_h",
    "pci_kg_thm": "pci_kg_thm",
    "hot_blast_c": "hot_blast_c",
    "oxygen_nm3_thm": "oxygen_nm3_thm",
}
#: Status-catalogue parameters of "fuel and blast now" (``config/furnace_status.yml`` key -> label, unit, decimals).
PROCESS_TAGS = {
    "pci_rate": ("PCI rate", "kg/tHM", 0),
    "production_rate": ("Production", "t/h", 1),
    "hbt": ("Hot blast temperature", "°C", 0),
    "hot_blast_volume": ("Hot blast volume", "Nm³/h", 0),
    "oxygen_flow": ("Oxygen flow", "Nm³/h", 0),
    "o2_injection": ("Oxygen enrichment", "%", 2),
    "raft": ("RAFT", "°C", 0),
    "co_utilization": ("ηCO", "%", 1),
    "uptake_avg": ("Top-gas temperature", "°C", 0),
}
COKE_COLUMNS = ("k_burnt", "k_forge", "k_strata", "k_charged")
#: Cold-tap limit when neither the config nor the fact register gives one, °C (BAND-02 of register v1.8).
COLD_TAP_FALLBACK_C = 1440.0


#: Fuel delivered as an input of the HMT filter (fit of 30 Nov 2026: ``utils.coke_energy.fuel_input``).
HMT_FUEL: dict[str, Any] = {"gain": 0.125, "ref_h": 24.0}
#: The Si filter (maximum likelihood on the taps of Sep 2025 - Nov 2026) and its fuel input.
SI_FILTER: dict[str, Any] = {"tau_h": 3.45, "s_d_c": 0.174, "q_l_c2_per_h": 7.6e-5, "r_c": 0.117, "level_var0_c2": 0.04}
SI_FUEL: dict[str, Any] = {"gain": 0.0040, "ref_h": 168.0}
#: Low-Si limit when neither the config nor the fact register gives one, % (BAND-03 of register v1.10).
LOW_SI_FALLBACK_PCT = 0.20


@dataclass(frozen=True)
class SiSettings:
    """``twin.live_model.si``: hot-metal Si from the taps, the HMT filter with its own parameters."""

    enabled: bool = True
    horizon_h: float = 4.0
    score_horizons_h: tuple[float, ...] = (2.0, 4.0)
    low_pct: float | None = None  # a tap below it is low; None: the lower edge of BAND-03 (fact register)
    valid_pct: tuple[float, float] = (0.05, 1.5)  # analyses outside it are left out
    filter: hmt_filter.Params = field(default_factory=lambda: hmt_filter.Params(**SI_FILTER))
    fuel: fuel_input.Settings = field(default_factory=lambda: fuel_input.Settings(**SI_FUEL))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> SiSettings:
        c, base = dict(cfg or {}), cls()
        lo, hi = c.get("valid_pct", base.valid_pct)
        return cls(
            enabled=bool(c.get("enabled", base.enabled)),
            horizon_h=float(c.get("horizon_h", base.horizon_h)),
            score_horizons_h=tuple(float(h) for h in c.get("score_horizons_h", base.score_horizons_h)),
            low_pct=None if c.get("low_pct") is None else float(c["low_pct"]),
            valid_pct=(float(lo), float(hi)),
            filter=hmt_filter.Params.from_config(c.get("filter"), **SI_FILTER),
            fuel=fuel_input.Settings.from_config(c.get("fuel_input"), **SI_FUEL),
        )


@dataclass(frozen=True)
class Settings:
    """``config/coke_energy.yml -> twin.live_model``."""

    horizon_h: float = 6.0  # the forecast band reaches this far
    band_step_min: int = 30
    cold_tap_c: float | None = None  # a tap below it is cold; None: the lower edge of BAND-02 (fact register)
    score_horizons_h: tuple[float, ...] = (2.0, 6.0)
    score_min_taps: int = 10
    burn_in_days: int = 10  # taps before the scored period, for the filter to settle
    default_tap_delay_h: float = 1.0  # a tap without publication time counts as published this much later
    z_single: float = 2.0
    z_pair: float = 1.0
    stale_after_h: float = 12.0  # without a tap for this long the estimate is the level alone (three time constants)
    pci_valid_kg_thm: tuple[float, float] = (80.0, 320.0)
    charge_days: int = 4  # per-charge record read (72 hourly windows and their charges)
    filter: hmt_filter.Params = field(default_factory=hmt_filter.Params)
    charged: charge_record.Settings = field(default_factory=charge_record.Settings)
    fuel: fuel_input.Settings = field(default_factory=lambda: fuel_input.Settings(**HMT_FUEL))
    si: SiSettings = field(default_factory=lambda: SiSettings())

    @property
    def fuel_days(self) -> int:
        """Days of the per-charge record the fuel inputs need: the scored days, the filter's settling time and the
        longest reference before a band; ``charge_days`` when no input is active."""
        refs = [f.ref_h + f.hi_h for f in (self.fuel, self.si.fuel) if f.active]
        if not refs:
            return self.charge_days
        return max(self.charge_days, SCORE_DAYS + self.burn_in_days + math.ceil(max(refs) / 24.0) + 1)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> Settings:
        block = dict((((cfg or {}).get("twin") or {}).get("live_model")) or {})
        hmt, charged, base = dict(block.get("hmt") or {}), dict(block.get("charged_now") or {}), cls()
        lo, hi = block.get("pci_valid_kg_thm", base.pci_valid_kg_thm)
        return cls(
            horizon_h=float(hmt.get("horizon_h", base.horizon_h)),
            band_step_min=int(hmt.get("band_step_min", base.band_step_min)),
            cold_tap_c=None if hmt.get("cold_tap_c") is None else float(hmt["cold_tap_c"]),
            score_horizons_h=tuple(float(h) for h in hmt.get("score_horizons_h", base.score_horizons_h)),
            score_min_taps=int(hmt.get("score_min_taps", base.score_min_taps)),
            burn_in_days=int(hmt.get("burn_in_days", base.burn_in_days)),
            default_tap_delay_h=float(hmt.get("default_tap_delay_h", base.default_tap_delay_h)),
            z_single=float(hmt.get("z_single", base.z_single)),
            z_pair=float(hmt.get("z_pair", base.z_pair)),
            stale_after_h=float(hmt.get("stale_after_h", base.stale_after_h)),
            pci_valid_kg_thm=(float(lo), float(hi)),
            charge_days=int(charged.get("read_days", base.charge_days)),
            filter=hmt_filter.Params.from_config(hmt.get("filter")),
            charged=charge_record.Settings.from_config(charged),
            fuel=fuel_input.Settings.from_config(hmt.get("fuel_input"), **HMT_FUEL),
            si=SiSettings.from_config(block.get("si")),
        )


# ------------------------------------------------------------------------------------------------ schemas
class LiveModelWindow(BaseModel):
    """One stored twin window (8 h ending at ``end``)."""

    end: datetime = Field(..., description="Window end, UTC")
    status: str = Field(..., description="complete | partial | failed")
    valid: bool = Field(True, description="False when the window's PCI is outside the valid range: no coke rates")
    k_burnt: float | None = Field(None, description="Coke the blast burnt, TRACE, dry kg/tHM")
    k_forge: float | None = Field(None, description="Energy balance at fixed ω (FORGE), dry kg/tHM")
    k_strata: float | None = Field(None, description="Energy balance at ω_STRATA, dry kg/tHM")
    k_charged: float | None = Field(None, description="Coke charged, dry kg/tHM")
    hmt_c: float | None = Field(None, description="Hot-metal temperature of the window, °C")
    tau_cz_h: float | None = Field(None, description="Descent time stockline to cohesive zone, h")
    tau_raceway_h: float | None = Field(None, description="Descent time stockline to raceway, h")
    eta_co_pct: float | None = Field(None, description="ηCO, analyser, %")
    eta_co_forge_pct: float | None = Field(None, description="ηCO of the energy balance, %")
    top_gas_c: float | None = Field(None, description="Top-gas temperature, measured, °C")
    top_gas_forge_c: float | None = Field(None, description="Top-gas temperature of the energy balance, °C")
    hm_si_pct: float | None = Field(None, description="Hot-metal Si, %")
    production_t_h: float | None = Field(None, description="Production, t/h")
    pci_kg_thm: float | None = Field(None, description="PCI of the window, dry kg/tHM")
    hot_blast_c: float | None = Field(None, description="Hot blast temperature of the window, °C")
    oxygen_nm3_thm: float | None = Field(None, description="Oxygen of the window, Nm³/tHM")


class HmtTap(BaseModel):
    at: datetime = Field(..., description="Tap time, UTC")
    value: float = Field(..., description="Hot-metal temperature, °C")
    received: datetime | None = Field(None, description="When the tap was published, UTC")


class ClockSource(BaseModel):
    """One data stream of the model with the age of its newest record."""

    key: Literal["process", "charges", "taps"]
    label: str
    cadence: str = Field(..., description="How often the stream is published")
    newest: datetime | None = Field(None, description="Time of the newest record, UTC")
    received: datetime | None = Field(None, description="When the newest record was published, UTC")
    age_min: float | None = Field(None, description="Now minus the newest record, min")
    delay_min: float | None = Field(None, description="Median publication delay of the stream's recent records, min")


class DataClock(BaseModel):
    sources: list[ClockSource]
    notice: str = Field(..., description="What the delay of the charge record means for the per-tonne figures")


class LiveReading(BaseModel):
    key: str
    label: str
    value: float | None = Field(None, description="Latest reading, in unit")
    unit: str
    digits: int = Field(..., description="Decimals shown, count")
    at: datetime | None = Field(None, description="Time of the reading, UTC")
    setpoint: float | None = Field(None, description="Setpoint, in unit, when the tag has one")


class ProcessNow(BaseModel):
    """Fuel and blast now, from the furnace-status snapshot (process tags, every 10 s)."""

    at: datetime | None = Field(None, description="Newest reading of the snapshot, UTC")
    telemetry: str = Field("offline", description="live | partial | offline (furnace-status telemetry)")
    readings: list[LiveReading] = Field(default_factory=list)


class CokeBalance(BaseModel):
    """Coke per tonne of hot metal, dry kg/tHM: charged now, burnt and modelled over the newest 8-hour window."""

    charged_now: float | None = Field(None, description="Coke of the last charges on the pipeline's basis, kg/tHM")
    charged_charges: int = Field(0, description="Charges of the ratio, count")
    charged_first: datetime | None = Field(None, description="First charge of the ratio, UTC")
    charged_last: datetime | None = Field(None, description="Last charge of the ratio, UTC")
    charged_received: datetime | None = Field(None, description="Publication of the newest charge, UTC")
    charged_basis: Literal["windows", "default", "none"] = Field(
        "none", description="windows: factor from the stored windows; default: the configured factor"
    )
    charged_factor: float | None = Field(None, description="K_charged per kg of coke per t of ferrous burden")
    window_end: datetime | None = Field(None, description="End of the 8-hour window of burnt and model, UTC")
    charged_window: float | None = Field(None, description="Charged coke of that window, kg/tHM")
    burnt: float | None = Field(None, description="Coke the blast burnt over the window, kg/tHM")
    model: float | None = Field(None, description="Energy balance over the window, kg/tHM")
    gap: float | None = Field(None, description="Model minus burnt, kg/tHM")
    limit: float = Field(..., description="Limit of |model − burnt| (the model check's bias limit), kg/tHM")
    state: Literal["ok", "watch", "unknown"]
    text: str


class HmtEstimate(BaseModel):
    at: datetime = Field(..., description="Instant of the estimate, UTC")
    value: float = Field(..., description="Hot-metal temperature, °C")
    sd: float | None = Field(None, description="1σ of the estimate, °C")


class HmtBandPoint(BaseModel):
    at: datetime = Field(..., description="Instant, UTC")
    value: float = Field(..., description="Forecast mean, °C")
    lo: float = Field(..., description="Mean − 1σ of a tap, °C")
    hi: float = Field(..., description="Mean + 1σ of a tap, °C")


class FuelInput(BaseModel):
    """Fuel delivered by the charges as an input of a tap forecast (``utils.coke_energy.fuel_input``)."""

    deviation_kg_thm: float | None = Field(
        None, description="Fuel of the charges lo_h to hi_h before the next tap against the ref_h before, dry kg/tHM"
    )
    known_share: float | None = Field(None, description="Share of that band charged and published, fraction")
    charges: int = Field(0, description="Charges of that share, count")
    lo_h: float = Field(..., description="The band begins this long before the tap, h")
    hi_h: float = Field(..., description="The band ends this long before the tap, h")
    ref_h: float = Field(..., description="Hours of the reference before the band, h")
    text: str


class HmtScore(BaseModel):
    """The filter's forecast against the taps, next to the last tap held, over ``days``."""

    horizon_h: float = Field(..., description="Lead of the forecast, h")
    days: int
    n: int = Field(..., description="Taps scored")
    rmse_model_c: float | None = Field(None, description="RMSE of the forecast, °C")
    rmse_persistence_c: float | None = Field(None, description="RMSE of the last published tap held, °C")
    rmse_no_input_c: float | None = Field(None, description="RMSE of the forecast without the fuel input, °C")
    bias_model_c: float | None = Field(None, description="Mean forecast − measured, °C")
    ratio: float | None = Field(None, description="RMSE forecast / RMSE last tap held")
    within_1sd: float | None = Field(None, description="Share of the taps inside ±1σ, fraction")
    within_2sd: float | None = Field(None, description="Share of the taps inside ±2σ, fraction")
    verdict: Literal["better", "worse", "insufficient"]
    text: str


class HmtCheck(BaseModel):
    """The newest tap against what the filter expected before it."""

    state: Literal["ok", "watch", "unknown"]
    rule: Literal["single", "pair"] | None = Field(None, description="single: beyond 2σ; pair: two beyond 1σ")
    z: float | None = Field(None, description="(tap − expected) / σ")
    expected: float | None = Field(None, description="Expected tap temperature, °C")
    sd: float | None = Field(None, description="1σ of the expectation, °C")
    value: float | None = Field(None, description="The tap, °C")
    text: str


class HmtBand(BaseModel):
    lo: float = Field(..., description="Lower edge, °C")
    hi: float = Field(..., description="Upper edge, °C")
    fact: str = Field(..., description="Fact of the process fact register")


class HmtView(BaseModel):
    """Hot-metal temperature: taps, the filter's estimate and its forecast band."""

    available: bool = Field(..., description="False with fewer taps than the filter needs")
    taps_used: int = Field(0, description="Taps the filter ran over, count")
    last_tap: HmtTap | None = None
    now: HmtEstimate | None = Field(None, description="Thermal state now (σ of the state)")
    next_tap: HmtEstimate | None = Field(None, description="The next tap, at its expected time (σ of a tap)")
    cold_tap_c: float = Field(
        ..., description="A tap below it is cold, °C: the lower edge of BAND-02 unless configured"
    )
    p_cold_next: float | None = Field(None, description="Probability of the next tap below cold_tap_c, fraction")
    ahead: HmtEstimate | None = Field(None, description="A tap horizon_h from now (σ of a tap)")
    horizon_h: float
    tap_interval_h: float | None = Field(None, description="Median interval of the recent taps, h")
    tap_age_h: float | None = Field(None, description="Now minus the newest tap, h")
    stale: bool = Field(False, description="No tap within stale_after_h: the estimate is the level alone")
    estimate: list[HmtEstimate] = Field(default_factory=list, description="Estimate after each tap of the hours")
    band: list[HmtBandPoint] = Field(default_factory=list, description="Forecast from the newest tap to the horizon")
    scores: list[HmtScore] = Field(default_factory=list)
    check: HmtCheck
    plant_band: HmtBand | None = Field(None, description="Plausibility band of the HMT (BAND-02)")
    fuel: FuelInput | None = Field(None, description="The fuel input of the next tap; None when the input is off")
    fuel_gain_c_per_kg_thm: float = Field(0.0, description="Effect of the fuel input, °C per kg/tHM")
    fuel_effect_c: float | None = Field(None, description="What the fuel input adds to the next tap, °C")


class SiTap(BaseModel):
    at: datetime = Field(..., description="Tap time, UTC")
    value: float = Field(..., description="Hot-metal Si, %")
    received: datetime | None = Field(None, description="When the analysis was published, UTC")


class SiEstimate(BaseModel):
    at: datetime = Field(..., description="Instant of the estimate, UTC")
    value: float = Field(..., description="Hot-metal Si, %")
    sd: float | None = Field(None, description="1σ of the estimate, % Si")


class SiBandPoint(BaseModel):
    at: datetime = Field(..., description="Instant, UTC")
    value: float = Field(..., description="Forecast mean, % Si")
    lo: float = Field(..., description="Mean − 1σ of a tap, % Si")
    hi: float = Field(..., description="Mean + 1σ of a tap, % Si")


class SiScore(BaseModel):
    """The Si forecast against the taps, next to the last tap held and to the forecast without the fuel input."""

    horizon_h: float = Field(..., description="Lead of the forecast, h")
    days: int
    n: int = Field(..., description="Taps scored")
    rmse_model_pct: float | None = Field(None, description="RMSE of the forecast, % Si")
    rmse_persistence_pct: float | None = Field(None, description="RMSE of the last published tap held, % Si")
    rmse_no_input_pct: float | None = Field(None, description="RMSE of the forecast without the fuel input, % Si")
    bias_model_pct: float | None = Field(None, description="Mean forecast − measured, % Si")
    ratio: float | None = Field(None, description="RMSE forecast / RMSE last tap held")
    within_1sd: float | None = Field(None, description="Share of the taps inside ±1σ, fraction")
    within_2sd: float | None = Field(None, description="Share of the taps inside ±2σ, fraction")
    verdict: Literal["better", "worse", "insufficient"]
    text: str


class SiCheck(BaseModel):
    """The newest Si analysis against what the filter expected before it."""

    state: Literal["ok", "watch", "unknown"]
    rule: Literal["single", "pair"] | None = Field(None, description="single: beyond 2σ; pair: two beyond 1σ")
    z: float | None = Field(None, description="(tap − expected) / σ")
    expected: float | None = Field(None, description="Expected Si of the tap, %")
    sd: float | None = Field(None, description="1σ of the expectation, % Si")
    value: float | None = Field(None, description="The tap, % Si")
    text: str


class SiBand(BaseModel):
    lo: float = Field(..., description="Lower edge, % Si")
    hi: float = Field(..., description="Upper edge, % Si")
    fact: str = Field(..., description="Fact of the process fact register")


class SiView(BaseModel):
    """Hot-metal Si: taps, the filter's estimate and its forecast band with the fuel delivered as an input."""

    available: bool = Field(..., description="False with fewer taps than the filter needs, or when switched off")
    taps_used: int = Field(0, description="Taps the filter ran over, count")
    last_tap: SiTap | None = None
    now: SiEstimate | None = Field(None, description="Si of the thermal state now (σ of the state)")
    next_tap: SiEstimate | None = Field(None, description="The next tap, at its expected time (σ of a tap)")
    low_pct: float = Field(..., description="A tap below it is low, % Si: the lower edge of BAND-03 unless configured")
    p_low_next: float | None = Field(None, description="Probability of the next tap below low_pct, fraction")
    ahead: SiEstimate | None = Field(None, description="A tap horizon_h from now (σ of a tap)")
    horizon_h: float
    tap_interval_h: float | None = Field(None, description="Median interval of the recent taps, h")
    tap_age_h: float | None = Field(None, description="Now minus the newest tap, h")
    stale: bool = Field(False, description="No tap within stale_after_h: the estimate is the level alone")
    estimate: list[SiEstimate] = Field(default_factory=list, description="Estimate after each tap of the hours")
    band: list[SiBandPoint] = Field(default_factory=list, description="Forecast from the newest tap to the horizon")
    taps: list[SiTap] = Field(default_factory=list, description="Measured Si per tap over the hours")
    scores: list[SiScore] = Field(default_factory=list)
    check: SiCheck
    plant_band: SiBand | None = Field(None, description="Plausibility band of the Si (BAND-03)")
    fuel: FuelInput | None = Field(None, description="The fuel input of the next tap; None when the input is off")
    fuel_gain_pct_per_kg_thm: float = Field(0.0, description="Effect of the fuel input, % Si per kg/tHM")
    fuel_effect_pct: float | None = Field(None, description="What the fuel input adds to the next tap, % Si")


class ShiftCheckRow(BaseModel):
    shift_key: str = Field(..., description="YYYY-MM-DD_A|B|C")
    t_mid: datetime = Field(..., description="Shift middle, UTC")
    stable: bool
    k_burnt: float | None = Field(None, description="Burnt coke, dry kg/tHM")
    k_energy: float | None = Field(None, description="Energy balance, dry kg/tHM")
    k_obal: float | None = Field(None, description="Oxygen balance at the analyser's ηCO, dry kg/tHM")
    k_charged: float | None = Field(None, description="Charged coke, dry kg/tHM")


class ModelStats(BaseModel):
    n: int = Field(..., description="Stable shifts scored")
    bias: float | None = Field(None, description="Mean model − burnt, kg/tHM")
    sd: float | None = Field(None, description="SD of model − burnt, kg/tHM")
    mae: float | None = Field(None, description="Mean absolute error, kg/tHM")


class ShiftCheck(BaseModel):
    """Page 11's model check: the record of the energy model over the period."""

    days: int = Field(..., description="Period, days")
    state: Literal["ok", "watch", "insufficient"] = Field(..., description="On track, check, or too few shifts")
    reason: str
    energy: ModelStats
    oxygen: ModelStats
    thresholds: dict[str, float] = Field(default_factory=dict, description="bias_kgthm, sd_kgthm, min_shifts")
    latest_shift: str | None = Field(None, description="Latest scored shift")
    age_days: int | None = Field(None, description="Days since the latest scored shift")
    rows: list[ShiftCheckRow]
    built_at: datetime | None = Field(None, description="When the FORGE view was built, UTC")


class LiveModelView(BaseModel):
    now: datetime = Field(..., description="Time of the request, UTC")
    hours: int = Field(..., description="Hours of hourly windows shown")
    clock: DataClock
    process: ProcessNow
    coke: CokeBalance
    hmt: HmtView
    si: SiView | None = Field(None, description="Hot-metal Si from the taps; None when the taps carry no Si")
    latest: LiveModelWindow | None = Field(None, description="The newest stored window")
    hourly: list[LiveModelWindow]
    taps: list[HmtTap] = Field(default_factory=list, description="Measured HMT per tap over the hours")
    shifts: ShiftCheck | None = Field(None, description="None until the FORGE view is built")
    notes: list[str] = Field(default_factory=list, description="What is missing and why")


# ------------------------------------------------------------------------------------------------ builders
def _num(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ist_naive(t: Any) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return (t.tz_convert(PLANT_TZ) if t.tzinfo else t.tz_localize("UTC").tz_convert(PLANT_TZ)).tz_localize(None)


def _utc(t: Any) -> datetime | None:
    """A tz-naive IST instant as UTC; None for NaT."""
    if t is None or pd.isna(t):
        return None
    return pd.Timestamp(t).floor("ms").tz_localize(PLANT_TZ).tz_convert("UTC").to_pydatetime()


def _signed(value: float, digits: int = 1) -> str:
    """A signed number with a true minus sign, for the texts of the view (a value that rounds to zero is +0)."""
    return f"{round(value, digits) + 0.0:+.{digits}f}".replace("-", "−")


def _minutes(later: Any, earlier: Any) -> float | None:
    if later is None or earlier is None or pd.isna(later) or pd.isna(earlier):
        return None
    return float((pd.Timestamp(later) - pd.Timestamp(earlier)) / pd.Timedelta(minutes=1))


def window_rows(snapshots: Sequence[Any], pci_valid: tuple[float, float] | None = None) -> list[dict[str, Any]]:
    """The stored windows as view rows, oldest first. A window whose PCI lies outside ``pci_valid`` (a stuck or
    missing PCI tag) is marked not valid and carries no coke rates: its balances were solved at a wrong fuel input."""
    out = []
    for r in twin_views.series_rows(snapshots, resolution="hour", quantities=list(QUANTITIES)):
        q = r["quantities"]
        row = {
            "end": r["window_end"],
            "status": r["status"],
            "valid": True,
            "k_burnt": r["k_trace"],
            "k_forge": r["k_forge"],
            "k_strata": r["k_strata"],
            "k_charged": r["k_charged"],
            **{view: q.get(key) for key, view in QUANTITIES.items()},
        }
        pci = _num(row.get("pci_kg_thm"))
        if pci_valid is not None and pci is not None and not pci_valid[0] <= pci <= pci_valid[1]:
            row.update({"valid": False, **dict.fromkeys(COKE_COLUMNS)})
        out.append(row)
    return out


def tap_table(taps: Any) -> pd.DataFrame:
    """The taps as a table indexed by tap time (IST, tz-naive) with ``hmt`` (°C) and ``received`` (publication time,
    NaT when unknown). Accepts the hot-metal frame of ``data.coke_energy.sources.fetch_hm_slag(received=True)``, a
    series of temperatures by tap time, or a table already in this form."""
    empty = pd.DataFrame(
        {"hmt": pd.Series(dtype=float), "received": pd.Series(dtype="datetime64[ns]")}, index=pd.DatetimeIndex([])
    )
    if taps is None or len(taps) == 0:
        return empty
    if isinstance(taps, pd.Series):
        temps, received = taps, None
    elif "hmt" in taps.columns:
        temps, received = taps["hmt"], taps.get("received")
    else:
        temps = hmt_forecast.taps(taps)
        received = None
        if "received" in taps.columns:
            received = pd.Series(taps["received"].to_numpy(), index=pd.to_datetime(taps["t"]))
    idx = pd.DatetimeIndex(temps.index)
    if idx.tz is not None:
        idx = idx.tz_convert(PLANT_TZ).tz_localize(None)
    out = pd.DataFrame({"hmt": temps.to_numpy(dtype=float)}, index=idx)
    out = out[~out.index.duplicated(keep="last")].sort_index().dropna(subset=["hmt"])
    if received is None:
        out["received"] = pd.NaT
    else:
        received = received[~received.index.duplicated(keep="last")]
        out["received"] = pd.to_datetime(received.reindex(out.index).to_numpy())
    return out


def process_now(status: Any) -> dict[str, Any]:
    """Fuel and blast now from a furnace-status snapshot view (``services.status.StatusSnapshotView``): the tags of
    ``PROCESS_TAGS`` and PCI in t/h (PCI rate x production, the plant's own derivation)."""
    if status is None:
        return {"at": None, "telemetry": "offline", "readings": []}
    by_key = {p.key: p for p in status.parameters}
    readings = []
    for key, (label, unit, digits) in PROCESS_TAGS.items():
        p = by_key.get(key)
        readings.append(
            {
                "key": key,
                "label": label,
                "value": _num(getattr(p, "value", None)),
                "unit": unit,
                "digits": digits,
                "at": getattr(p, "at", None),
                "setpoint": _num(getattr(p, "setpoint", None)),
            }
        )
    values = {r["key"]: r for r in readings}
    pci, prod = values["pci_rate"], values["production_rate"]
    injected = pci["value"] * prod["value"] / 1000.0 if pci["value"] is not None and prod["value"] is not None else None
    readings.append(
        {
            "key": "pci_t_h",
            "label": "PCI injected",
            "value": injected,
            "unit": "t/h",
            "digits": 1,
            "at": pci["at"],
            "setpoint": None,
        }  # fmt: skip
    )
    fresh = status.freshness
    return {"at": fresh.data_at, "telemetry": fresh.telemetry, "readings": readings}


def data_clock(now: datetime, process: Mapping[str, Any], charges: pd.DataFrame, taps: pd.DataFrame) -> dict[str, Any]:
    """Age of the newest record of each stream and the notice on the charge record's delay."""
    now_ist = _ist_naive(now)

    def delay(frame: pd.DataFrame) -> float | None:
        if frame.empty or frame["received"].isna().all():
            return None
        d = (frame["received"] - frame.index.to_series()) / pd.Timedelta(minutes=1)
        d = d[np.isfinite(d) & (d >= 0)]
        return float(d.median()) if len(d) else None

    def stream(key: str, label: str, cadence: str, frame: pd.DataFrame) -> dict[str, Any]:
        newest = frame.index[-1] if len(frame) else None
        return {
            "key": key,
            "label": label,
            "cadence": cadence,
            "newest": _utc(newest),
            "received": _utc(frame["received"].iloc[-1]) if len(frame) else None,
            "age_min": _minutes(now_ist, newest),
            "delay_min": delay(frame),
        }

    at = process.get("at")
    charge_delay = delay(charges)
    recent_taps = taps[taps.index >= now_ist - pd.Timedelta(days=SCORE_DAYS)]
    age = f" (median age of a charge at publication {charge_delay:.0f} min)" if charge_delay is not None else ""
    return {
        "sources": [
            {
                "key": "process",
                "label": "Process tags",
                "cadence": "every 10 s",
                "newest": at,
                "received": None,
                "age_min": None if at is None else max(0.0, (now - at).total_seconds() / 60.0),
                "delay_min": None,
            },
            stream("charges", "Charge record", "published once an hour", charges),
            stream("taps", "Hot-metal taps", "published after each cast", recent_taps),
        ],
        "notice": (
            f"Coke per tonne and the model check follow the charge record, which is published once an hour{age}. "
            "Published per charge, they would follow the furnace within 10 min."
        ),
    }


def coke_balance(
    latest: Mapping[str, Any] | None, charged: Mapping[str, Any], limit: float, window_h: float = 8.0
) -> dict[str, Any]:
    """Charged now next to burnt and modelled coke of the newest window; model − burnt against ``limit``."""
    burnt = _num((latest or {}).get("k_burnt"))
    model = _num((latest or {}).get("k_forge"))
    gap = model - burnt if burnt is not None and model is not None else None
    if gap is None:
        state = "unknown"
        text = (
            "No stored window with burnt and modelled coke."
            if latest is None or latest.get("valid", True)
            else "The newest window's PCI is outside the valid range: its coke rates are not shown."
        )
    else:
        state = "ok" if abs(gap) <= limit else "watch"
        text = (
            f"Model − burnt {_signed(gap)} kg/tHM over the last {window_h:g} h, "
            f"{'within' if state == 'ok' else 'outside'} ±{limit:g} kg/tHM."
        )
    return {
        "charged_now": _num(charged.get("value")),
        "charged_charges": int(charged.get("charges") or 0),
        "charged_first": _utc(charged.get("first")),
        "charged_last": _utc(charged.get("last")),
        "charged_received": _utc(charged.get("received")),
        "charged_basis": charged.get("basis", "none") if charged.get("value") is not None else "none",
        "charged_factor": _num(charged.get("factor")),
        "window_end": None if latest is None else latest["end"],
        "charged_window": _num((latest or {}).get("k_charged")),
        "burnt": burnt,
        "model": model,
        "gap": gap,
        "limit": limit,
        "state": state,
        "text": text,
    }


@dataclass(frozen=True)
class _Quantity:
    """How one tap quantity is written: HMT in °C, Si in %."""

    unit: str
    digits: int  # decimals of a value
    err_digits: int  # decimals of an error or a spread
    suffix: str  # suffix of the score fields of the API


HMT_Q = _Quantity("°C", 0, 1, "c")
SI_Q = _Quantity("%", 2, 3, "pct")


def _score_view(
    rows: pd.DataFrame,
    horizon: float,
    days: int,
    min_taps: int,
    q: _Quantity = HMT_Q,
    no_input: pd.DataFrame | None = None,
) -> dict[str, Any]:
    stats = hmt_filter.score(rows)
    n = stats["n"]
    out = {
        "horizon_h": horizon,
        "days": days,
        "n": n,
        f"rmse_model_{q.suffix}": stats["rmse_model_c"],
        f"rmse_persistence_{q.suffix}": stats["rmse_persistence_c"],
        f"rmse_no_input_{q.suffix}": None,
        f"bias_model_{q.suffix}": stats["bias_model_c"],
        "ratio": stats["ratio"],
        "within_1sd": stats["within_1sd"],
        "within_2sd": stats["within_2sd"],
    }
    if n < min_taps:
        text = f"{horizon:g} h ahead: {n} taps scored in the last {days} days; at least {min_taps} are needed."
        return {**out, "verdict": "insufficient", "text": text}
    better = stats["ratio"] is not None and stats["ratio"] < 1.0
    d = q.err_digits
    text = (
        f"{horizon:g} h ahead: ±{stats['rmse_model_c']:.{d}f} {q.unit} against ±{stats['rmse_persistence_c']:.{d}f} "
        f"{q.unit} for the last tap held, over {n} taps of the last {days} days (bias "
        f"{_signed(stats['bias_model_c'], d)} {q.unit}; {100 * stats['within_1sd']:.0f} % of the taps inside ±1σ)."
    )
    if no_input is not None and len(no_input):
        plain = hmt_filter.score(no_input)["rmse_model_c"]
        out[f"rmse_no_input_{q.suffix}"] = plain
        text += f" Without the fuel input: ±{plain:.{d}f} {q.unit}."
    return {**out, "verdict": "better" if better else "worse", "text": text}


def _check_view(check: Mapping[str, Any], q: _Quantity = HMT_Q) -> dict[str, Any]:
    if check["state"] == "unknown":
        return {**check, "text": "No tap to check."}
    side = "above" if check["z"] > 0 else "below"
    sd_digits = q.digits if q is HMT_Q else q.err_digits
    expected = f"the expected {check['expected']:,.{q.digits}f} ± {check['sd']:.{sd_digits}f} {q.unit}"
    if check["rule"] == "single":
        text = (
            f"The newest tap, {check['value']:,.{q.digits}f} {q.unit}, lies {abs(check['z']):.1f}σ {side} {expected}."
        )
    elif check["rule"] == "pair":
        text = f"The last two taps both lie more than 1σ {side} their expected values (newest {_signed(check['z'])}σ)."
    else:
        text = f"The newest tap, {check['value']:,.{q.digits}f} {q.unit}, lies within ±2σ of {expected}."
    return {**check, "text": text}


def _fuel_view(d: fuel_input.Deviation, effect: float, f: fuel_input.Settings, q: _Quantity) -> dict[str, Any]:
    base = {"charges": d.charges, "lo_h": f.lo_h, "hi_h": f.hi_h, "ref_h": f.ref_h}
    if not d.valid:
        text = f"Fewer than {f.min_ref_charges} charges in the {f.ref_h:g} h before the band: no fuel input."
        return {**base, "deviation_kg_thm": None, "known_share": None, "text": text}
    text = (
        f"Fuel of the charges {f.lo_h:g}–{f.hi_h:g} h before the next tap: {_signed(d.kg_thm)} kg/tHM against the "
        f"{f.ref_h:g} h before ({100 * d.known_share:.0f} % of the band charged), "
        f"{_signed(effect, q.err_digits)} {q.unit} on the next tap."
    )
    return {**base, "deviation_kg_thm": d.kg_thm, "known_share": d.known_share, "text": text}


def _tap_view(
    values: pd.Series,
    received: pd.Series,
    now: datetime,
    hours: int,
    p: hmt_filter.Params,
    s: Settings,
    q: _Quantity,
    *,
    horizon_h: float,
    score_horizons_h: Sequence[float],
    delivered: fuel_input.Delivered | None = None,
) -> dict[str, Any]:
    """The filter over one tap quantity: state now, next tap, ``horizon_h`` ahead, the band, the scores and the
    newest tap's check. ``delivered``: the fuel input (None or inactive: the taps alone)."""
    now_ist = _ist_naive(now)
    known = values[values.index <= now_ist]
    received = received.reindex(known.index) if len(received) else pd.Series(pd.NaT, index=known.index)
    effect = delivered.effect if delivered is not None and delivered.s.active else None
    f = hmt_filter.filter_taps(known, p, effect)
    base = {
        "available": f.ready,
        "taps_used": len(f.steps),
        "horizon_h": horizon_h,
        "check": _check_view(hmt_filter.tap_check(f.steps if f.ready else [], z_single=s.z_single, z_pair=s.z_pair), q),
    }
    if not f.ready:
        return base

    def stamp(t_h: float) -> pd.Timestamp:
        return f.origin + pd.Timedelta(hours=t_h)

    def at(t_h: float) -> datetime:
        return _utc(stamp(t_h))  # type: ignore[return-value]

    def ahead(t_h: float) -> hmt_filter.Estimate:
        return hmt_filter.predict(state, t_h, p, effect(stamp(t_h), now_ist) if effect else 0.0)

    state = f.steps[-1].state
    t_now = max(float(hmt_filter.hours([now_ist], f.origin)[0]), state.t_h)
    interval = f.tap_interval_h()
    t_next = max(t_now, state.t_h + (interval or 2.0))
    est_now, est_next = ahead(t_now), ahead(t_next)
    t_end = t_now + horizon_h
    est_end = ahead(t_end)
    step = s.band_step_min / 60.0
    grid = sorted({state.t_h, t_now, t_end, *np.arange(math.ceil(state.t_h / step) * step, t_end, step).tolist()})
    band = []
    for t in grid:
        e = ahead(t)
        band.append({"at": at(t), "value": e.mean, "lo": e.mean - e.sd_tap, "hi": e.mean + e.sd_tap})
    shown_from = now_ist - pd.Timedelta(hours=hours)
    estimate = [
        {
            "at": _utc(t),
            "value": st.state.level + st.state.dev + f.effect_at(i),
            "sd": math.sqrt(max(st.state.p_ll + 2.0 * st.state.p_ld + st.state.p_dd, 0.0)),
        }
        for i, (t, st) in enumerate(zip(f.times, f.steps, strict=True))
        if t >= shown_from
    ]
    since = now_ist - pd.Timedelta(days=SCORE_DAYS)
    rows = hmt_filter.backtest(
        known, received, p, score_horizons_h, since=since, default_delay_h=s.default_tap_delay_h, effect=effect
    )
    plain = None
    if effect:
        plain = hmt_filter.backtest(
            known, received, p, score_horizons_h, since=since, default_delay_h=s.default_tap_delay_h
        )
    fuel, fuel_effect = None, None
    if effect and delivered is not None:
        d = delivered.deviation(stamp(t_next), now_ist)
        fuel_effect = delivered.s.gain * d.kg_thm if d.valid else None
        fuel = _fuel_view(d, fuel_effect or 0.0, delivered.s, q)
    return {
        **base,
        "last_tap": {"at": _utc(known.index[-1]), "value": float(known.iloc[-1]), "received": _utc(received.iloc[-1])},
        "now": {"at": at(t_now), "value": est_now.mean, "sd": est_now.sd_state},
        "next_tap": {"at": at(t_next), "value": est_next.mean, "sd": est_next.sd_tap},
        "ahead": {"at": at(t_end), "value": est_end.mean, "sd": est_end.sd_tap},
        "tap_interval_h": interval,
        "tap_age_h": t_now - state.t_h,
        "stale": t_now - state.t_h > s.stale_after_h,
        "estimate": estimate,
        "band": band,
        "scores": [
            _score_view(
                rows[rows["horizon_h"] == h],
                h,
                SCORE_DAYS,
                s.score_min_taps,
                q,
                None if plain is None else plain[plain["horizon_h"] == h],
            )
            for h in score_horizons_h
        ],  # fmt: skip
        "fuel": fuel,
        "fuel_effect": fuel_effect,
    }


def hmt_view(
    taps: pd.DataFrame,
    now: datetime,
    hours: int,
    s: Settings,
    plant_band: Mapping[str, Any] | None = None,
    delivered: fuel_input.Delivered | None = None,
) -> dict[str, Any]:
    """The fields of ``HmtView`` from the tap table (``tap_table``). ``delivered``: the fuel input of the filter."""
    cold = s.cold_tap_c
    if cold is None:  # user decision 12 Nov 2026: the plausibility band's lower edge, 1,440 °C
        cold = float(plant_band["lo"]) if plant_band else COLD_TAP_FALLBACK_C
    out = _tap_view(
        taps["hmt"], taps["received"], now, hours, s.filter, s, HMT_Q,
        horizon_h=s.horizon_h, score_horizons_h=s.score_horizons_h, delivered=delivered,
    )  # fmt: skip
    out |= {"cold_tap_c": cold, "plant_band": plant_band, "fuel_gain_c_per_kg_thm": s.fuel.gain if delivered else 0.0}
    if not out["available"]:
        return out
    nxt = out["next_tap"]
    out["p_cold_next"] = hmt_filter.p_below(nxt["value"], nxt["sd"], cold)
    out["fuel_effect_c"] = out.pop("fuel_effect")
    return out


def si_table(taps: Any, valid: tuple[float, float] = (0.05, 1.5)) -> pd.DataFrame:
    """The Si analyses as a table indexed by tap time (IST, tz-naive) with ``si`` (%) and ``received``. Accepts the
    hot-metal frame of ``fetch_hm_slag(received=True)`` or a table with a ``si`` column; empty otherwise."""
    empty = pd.DataFrame(
        {"si": pd.Series(dtype=float), "received": pd.Series(dtype="datetime64[ns]")}, index=pd.DatetimeIndex([])
    )
    if taps is None or isinstance(taps, pd.Series) or len(taps) == 0:
        return empty
    if "si" in taps.columns:
        idx, values, received = pd.DatetimeIndex(taps.index), taps["si"], taps.get("received")
    elif "chem_pct_si" in taps.columns and "t" in taps.columns:
        idx, values, received = pd.DatetimeIndex(pd.to_datetime(taps["t"])), taps["chem_pct_si"], taps.get("received")
    else:
        return empty
    if idx.tz is not None:
        idx = idx.tz_convert(PLANT_TZ).tz_localize(None)
    out = pd.DataFrame({"si": pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)}, index=idx)
    out["received"] = pd.NaT if received is None else pd.to_datetime(np.asarray(received))
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[out["si"].between(*valid)]


def si_view(
    taps: pd.DataFrame,
    now: datetime,
    hours: int,
    s: Settings,
    plant_band: Mapping[str, Any] | None = None,
    delivered: fuel_input.Delivered | None = None,
) -> dict[str, Any]:
    """The fields of ``SiView`` from the Si table (``si_table``): the tap filter with the Si parameters."""
    low = s.si.low_pct
    if low is None:
        low = float(plant_band["lo"]) if plant_band else LOW_SI_FALLBACK_PCT
    out = _tap_view(
        taps["si"], taps["received"], now, hours, s.si.filter, s, SI_Q,
        horizon_h=s.si.horizon_h, score_horizons_h=s.si.score_horizons_h, delivered=delivered,
    )  # fmt: skip
    out |= {"low_pct": low, "plant_band": plant_band, "fuel_gain_pct_per_kg_thm": s.si.fuel.gain if delivered else 0.0}
    now_ist = _ist_naive(now)
    shown = taps[(taps.index >= now_ist - pd.Timedelta(hours=hours)) & (taps.index <= now_ist)]
    out["taps"] = [
        {"at": _utc(t), "value": float(r["si"]), "received": _utc(r["received"])} for t, r in shown.iterrows()
    ]
    if not out["available"]:
        return out
    nxt = out["next_tap"]
    out["p_low_next"] = hmt_filter.p_below(nxt["value"], nxt["sd"], low)
    out["fuel_effect_pct"] = out.pop("fuel_effect")
    return out


def shift_check(
    shifts: pd.DataFrame | None, days: int, *, thresholds: mc.Thresholds, today: pd.Timestamp
) -> dict[str, Any]:
    """Page 11's model check over the last ``days`` of the FORGE view's shifts."""
    scored = mc.scored_shifts(shifts)
    latest = mc.latest(scored)
    frame = mc.window(scored, days)
    e = mc.summary(frame, "K_energy")
    o = mc.summary(frame, "K_obal")
    state, reason = mc.verdict(e, thresholds)

    def stats(a: Mapping[str, float]) -> dict[str, Any]:
        return {
            "n": int(a.get("n") or 0),
            "bias": _num(a.get("bias")),
            "sd": _num(a.get("sd")),
            "mae": _num(a.get("mae")),
        }

    rows = []
    for skey, r in frame.iterrows():
        rows.append(
            {
                "shift_key": str(skey),
                "t_mid": pd.Timestamp(r["t_mid"]).tz_localize(PLANT_TZ).tz_convert("UTC").to_pydatetime(),
                "stable": bool(r.get("stable", False)),
                "k_burnt": _num(r.get("K_burnt")),
                "k_energy": _num(r.get("K_energy")),
                "k_obal": _num(r.get("K_obal")),
                "k_charged": _num(r.get("K_charged")),
            }
        )
    return {
        "days": days,
        "state": state,
        "reason": reason,
        "energy": stats(e),
        "oxygen": stats(o),
        "thresholds": {
            "bias_kgthm": thresholds.bias_kgthm,
            "sd_kgthm": thresholds.sd_kgthm,
            "min_shifts": float(thresholds.min_shifts),
        },
        "latest_shift": None if latest is None else str(latest.name),
        "age_days": mc.age_days(latest, today=today),
        "rows": rows,
    }


# ------------------------------------------------------------------------------------------------ loaders
@memo(ttl_seconds=300, max_entries=8)
def _taps(start_key: str, end_key: str) -> pd.DataFrame:
    """The tap analyses (hot-metal frame) with their publication times between two IST instants (one Neon read per
    5 min per range)."""
    from data.coke_energy.sources import fetch_hm_slag

    return fetch_hm_slag(pd.Timestamp(start_key), pd.Timestamp(end_key), received=True)


@memo(ttl_seconds=300, max_entries=8)
def _charges(start_key: str, end_key: str) -> pd.DataFrame:
    """The per-charge record between two IST instants (one Neon read per 5 min per range)."""
    from data.coke_energy.sources import fetch_charges

    return fetch_charges(pd.Timestamp(start_key), pd.Timestamp(end_key))


def _status_view() -> Any:
    """The furnace-status snapshot of the current 10-s slot (``services.status``)."""
    from services import status as status_service

    return status_service.current_snapshot_view()


def _settings() -> Settings:
    try:
        from services import twin_reads

        return Settings.from_config(twin_reads.config())
    except Exception:  # noqa: BLE001 - the defaults stand without the config
        return Settings()


def _plant_band(fact: str = "BAND-02") -> dict[str, Any] | None:
    """A plausibility band of the process fact register: BAND-02 for the HMT, BAND-03 for the Si."""
    try:
        from utils.burden_engine.facts import load_register

        lo, hi = load_register().band(fact)
        return {"lo": float(lo), "hi": float(hi), "fact": fact}
    except Exception:  # noqa: BLE001 - the chart stands without the band
        return None


def _range_keys(start: pd.Timestamp, end: pd.Timestamp) -> tuple[str, str]:
    """A read range on a 5-min grid, so that requests within 5 min share one read."""
    return start.floor("h").isoformat(), end.ceil("5min").isoformat()


def view(
    store: Any,
    *,
    hours: int = DEFAULT_HOURS,
    days: int = SCORE_DAYS,
    now: datetime | None = None,
    cfg: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
    taps: Callable[[pd.Timestamp, pd.Timestamp], Any] | None = None,
    charges: Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame] | None = None,
    process: Callable[[], Any] | None = None,
    shifts: pd.DataFrame | None | Literal["load"] = "load",
    built_at: datetime | None = None,
) -> dict[str, Any]:
    """The fields of ``LiveModelView``. ``taps(start_ist, end_ist)``, ``charges(start_ist, end_ist)``, ``process()``
    (a furnace-status snapshot view) and ``shifts`` are the loaders (tests)."""
    now = now or datetime.now(UTC)
    s = settings or _settings()
    notes: list[str] = []
    now_ist = _ist_naive(now)
    hourly = window_rows(store.snapshots.series(now - timedelta(hours=hours), now), s.pci_valid_kg_thm)
    recent = hourly
    if hours < SCORE_DAYS * 24:
        recent = window_rows(store.snapshots.series(now - timedelta(days=SCORE_DAYS), now), s.pci_valid_kg_thm)
    latest = hourly[-1] if hourly else None
    if not hourly:
        notes.append("No twin window is stored for these hours: the worker's twin.evaluate job writes one per hour.")
    withheld = sum(1 for r in hourly if not r["valid"])
    if withheld:
        lo, hi = s.pci_valid_kg_thm
        notes.append(
            f"{withheld} of the {len(hourly)} windows have a PCI outside {lo:g}–{hi:g} kg/tHM (PCI tag stuck or "
            "injection off): their coke rates are not shown."
        )

    # The taps: the hours shown, and the scored days with the filter's settling time before them.
    tap_hours = max(hours, (SCORE_DAYS + s.burn_in_days) * 24)
    table, si_taps = tap_table(None), si_table(None)
    try:
        start, end = now_ist - pd.Timedelta(hours=tap_hours), now_ist + pd.Timedelta(minutes=1)
        analyses = (taps or (lambda a, b: _taps(*_range_keys(a, b))))(start, end)
        table, si_taps = tap_table(analyses), si_table(analyses, s.si.valid_pct)
    except Exception as exc:  # noqa: BLE001 - Neon unreachable: the view stands without the taps
        notes.append(f"The tap temperatures are not available ({type(exc).__name__}): no measured HMT and no forecast.")

    # The per-charge record: charged coke of the last charges on the basis of the stored windows, and the fuel
    # delivered by the charges as an input of the tap filters.
    record = charge_record.charge_table(pd.DataFrame(), pd.DatetimeIndex([]))
    try:
        start, end = now_ist - pd.Timedelta(days=s.fuel_days), now_ist + pd.Timedelta(minutes=1)
        record = (charges or (lambda a, b: _charges(*_range_keys(a, b))))(start, end)
    except Exception as exc:  # noqa: BLE001 - Neon unreachable: the view stands without the charge record
        notes.append(f"The charge record is not available ({type(exc).__name__}): no charged coke of the last charges.")
    windows = [(_ist_naive(r["end"]), _num(r.get("k_charged"))) for r in recent]
    charged = charge_record.charged_now(record, windows, s.charged, at=now_ist)
    published = record[record.index <= now_ist] if len(record) else record

    def delivered(f: fuel_input.Settings) -> fuel_input.Delivered | None:
        return fuel_input.Delivered(published, charged["factor"], f) if f.active and len(published) else None

    hmt = hmt_view(table, now, hours, s, _plant_band(), delivered(s.fuel))
    si = None
    if s.si.enabled and len(si_taps):
        si = si_view(si_taps, now, hours, s, _plant_band("BAND-03"), delivered(s.si.fuel))
    if not hmt["available"] and len(table):
        notes.append(
            f"{len(table)} taps in the last {tap_hours // 24} days: the HMT estimate needs {s.filter.min_taps}."
        )
    if hmt.get("stale"):
        notes.append(
            f"No tap published for {hmt['tap_age_h']:.0f} h: the HMT estimate is the long-run level with its full band."
        )
    shown = table[(table.index >= now_ist - pd.Timedelta(hours=hours)) & (table.index <= now_ist)]
    tap_rows = [{"at": _utc(t), "value": float(r["hmt"]), "received": _utc(r["received"])} for t, r in shown.iterrows()]

    # Fuel and blast now: the furnace-status snapshot.
    status = None
    try:
        status = (process or _status_view)()
    except Exception as exc:  # noqa: BLE001 - InfluxDB unreachable: the view stands without the process tags
        notes.append(f"The process tags are not available ({type(exc).__name__}).")
    tags = process_now(status)

    # Page 11's model check on the FORGE view.
    th = mc.Thresholds.from_config(_model_check_config(cfg))
    check = None
    if isinstance(shifts, str):
        try:
            stored = forge.load()
            shifts, built_at = stored.shifts, stored.built_at
        except forge.ViewUnavailable as exc:
            shifts = None
            notes.append(str(exc))
    if shifts is not None:
        today = pd.Timestamp(now).tz_convert(PLANT_TZ).tz_localize(None).normalize()
        check = shift_check(shifts, days, thresholds=th, today=today) | {"built_at": built_at}
    return {
        "now": now,
        "hours": hours,
        "clock": data_clock(now, tags, record[record.index >= now_ist - pd.Timedelta(days=s.charge_days)], table),
        "process": tags,
        "coke": coke_balance(latest, charged, th.bias_kgthm, s.charged.window_h),
        "hmt": hmt,
        "si": si,
        "latest": latest,
        "hourly": hourly,
        "taps": tap_rows,
        "shifts": check,
        "notes": notes,
    }


def _model_check_config(cfg: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if cfg is not None and "model_check" in cfg:
        return dict(cfg["model_check"] or {})
    try:
        from services.optimiser import config_mtime, page_config

        return dict((page_config(config_mtime("burden_optimiser.yml")) or {}).get("model_check") or {})
    except Exception:  # noqa: BLE001 - the defaults stand without the page config
        return {}
