"""Today's furnace beside a plan (user decision 9 Dec 2026): the slag analyses and the charges of the last 24 h.

The Blend & Fuel Optimiser shows each slag quantity of a plan with today's measured value to the right of its plant
band, and the run form's charging ceiling with today's charging rate. Both come from Neon:

- slag: ``offline_feed.hot_metal_slag_analysis`` (``data.coke_energy.sources.fetch_hm_slag``), the samples of the 24 h
  ending at the newest one that carries CaO, SiO₂, MgO and Al₂O₃ (each above zero): the mean of Al₂O₃ and MgO and the
  mean of the per-sample ratios B2 = CaO/SiO₂, T-basicity = (CaO + MgO)/SiO₂, IB4 = (CaO + MgO)/(SiO₂ + Al₂O₃) and
  MgO/Al₂O₃ (the plant bands of ``utils.slag_bands`` are percentiles of the same per-sample quantities);
- charging: ``offline_feed.charge_data`` (one row per charge, ``data.coke_energy.sources.fetch_charges``), the charges
  of the 24 h ending at the newest: their number over 24 h and the mean non-coke burden per charge (ferrous + flux +
  nut coke, as ``burden_optimiser.yml → charging.charge_t``).

Both windows end at the newest record, not at the clock: the charge record and the slag analyses are published once
an hour, so a window ending now would count an hour short. Neon is read at most once per 5 min; a part that cannot be
read is None with its reason in ``errors``. No Streamlit or ``ui`` import.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from utils.memo import memo

log = logging.getLogger(__name__)

PLANT_TZ = "Asia/Kolkata"
#: Hours averaged, ending at the newest record.
WINDOW_HOURS = 24
#: How far back the newest record is looked for.
LOOKBACK = pd.Timedelta(hours=72)

Fetch = Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame]


class SlagToday(BaseModel):
    """Mean of the slag analyses of the 24 h ending at the newest complete one."""

    start: datetime = Field(..., description="First sample of the window (UTC)")
    end: datetime = Field(..., description="Newest sample of the window (UTC)")
    samples: int = Field(..., description="Samples with CaO, SiO₂, MgO and Al₂O₃ in the window, count")
    al2o3_pct: float = Field(..., description="Al₂O₃ of the slag, mean, %")
    mgo_pct: float = Field(..., description="MgO of the slag, mean, %")
    cao_sio2: float = Field(..., description="B2 = CaO/SiO₂, mean of the samples' ratios, dimensionless")
    t_basicity: float = Field(..., description="(CaO + MgO)/SiO₂, mean of the samples' ratios, dimensionless")
    ib4: float = Field(..., description="(CaO + MgO)/(SiO₂ + Al₂O₃), mean of the samples' ratios, dimensionless")
    mgo_al2o3: float = Field(..., description="MgO/Al₂O₃, mean of the samples' ratios, dimensionless")


class ChargingToday(BaseModel):
    """The charges of the 24 h ending at the newest charge."""

    start: datetime = Field(..., description="First charge of the window (UTC)")
    end: datetime = Field(..., description="Newest charge of the window (UTC)")
    charges: int = Field(..., description="Charges in the window, count")
    charges_per_h: float = Field(..., description="Charges in the window over its 24 h, charges/h")
    non_coke_t_per_charge: float | None = Field(
        None, description="Non-coke burden per charge (ferrous + flux + nut coke), mean, t"
    )


class PlantToday(BaseModel):
    hours: int = Field(WINDOW_HOURS, description="Hours averaged, ending at the newest record, h")
    slag: SlagToday | None = Field(None, description="Slag analyses; None when none could be read")
    charging: ChargingToday | None = Field(None, description="Charge record; None when none could be read")
    errors: list[str] = Field(default_factory=list, description="Why a part is missing")


def _utc(stamp: Any) -> datetime:
    t = pd.Timestamp(stamp)
    t = t.tz_localize(PLANT_TZ) if t.tzinfo is None else t
    return t.tz_convert("UTC").to_pydatetime(warn=False)


def _last_window(index: pd.DatetimeIndex) -> np.ndarray:
    """Mask of the entries in the ``WINDOW_HOURS`` ending at the newest (end inclusive, start exclusive)."""
    newest = index.max()
    return np.asarray((index > newest - pd.Timedelta(hours=WINDOW_HOURS)) & (index <= newest))


def slag_today(hm: pd.DataFrame | None) -> SlagToday | None:
    """The slag of a hot-metal frame (``fetch_hm_slag``: ``t`` = IST sample time, ``slag_pct_*``); None without a
    complete sample."""
    cols = ("slag_pct_cao", "slag_pct_sio2", "slag_pct_mgo", "slag_pct_al2o3")
    if hm is None or hm.empty or "t" not in hm or any(c not in hm for c in cols):
        return None
    frame = pd.DataFrame({c: pd.to_numeric(hm[c], errors="coerce").to_numpy() for c in cols},
                         index=pd.DatetimeIndex(pd.to_datetime(hm["t"])))  # fmt: skip
    frame = frame[np.isfinite(frame).all(axis=1) & (frame > 0).all(axis=1)].sort_index()
    if frame.empty:
        return None
    part = frame[_last_window(frame.index)]
    cao, sio2, mgo, al2o3 = (part[c] for c in cols)
    return SlagToday(
        start=_utc(part.index.min()),
        end=_utc(part.index.max()),
        samples=len(part),
        al2o3_pct=float(al2o3.mean()),
        mgo_pct=float(mgo.mean()),
        cao_sio2=float((cao / sio2).mean()),
        t_basicity=float(((cao + mgo) / sio2).mean()),
        ib4=float(((cao + mgo) / (sio2 + al2o3)).mean()),
        mgo_al2o3=float((mgo / al2o3).mean()),
    )


def charging_today(charges: pd.DataFrame | None) -> ChargingToday | None:
    """The charging rate of a charge table (``fetch_charges``: indexed by IST charge time, tonnes per group); None
    without a charge."""
    if charges is None or charges.empty:
        return None
    ordered = charges.sort_index()
    part = ordered[_last_window(pd.DatetimeIndex(ordered.index))]
    groups = [c for c in ("ferrous_t", "flux_t", "nut_coke_t") if c in part]
    per_charge = float(part[groups].apply(pd.to_numeric, errors="coerce").sum(axis=1).mean()) if groups else None
    return ChargingToday(
        start=_utc(part.index.min()),
        end=_utc(part.index.max()),
        charges=len(part),
        charges_per_h=len(part) / WINDOW_HOURS,
        non_coke_t_per_charge=per_charge if per_charge is not None and np.isfinite(per_charge) else None,
    )


def build_today(now: datetime, fetch_slag: Fetch, fetch_charges: Fetch) -> PlantToday:
    """Today's slag and charging as of ``now`` (aware), each part read through its fetcher (IST, tz-naive range)."""
    end = pd.Timestamp(now).tz_convert(PLANT_TZ).tz_localize(None) + pd.Timedelta(minutes=1)
    start = end - LOOKBACK
    out = PlantToday()
    try:
        out.slag = slag_today(fetch_slag(start, end))
        if out.slag is None:
            out.errors.append(f"No complete slag analysis in the last {int(LOOKBACK.total_seconds() // 3600)} h.")
    except Exception as exc:  # noqa: BLE001 - Neon unreachable: the part is left out
        log.warning("plant today: slag analyses not read (%s)", type(exc).__name__)
        out.errors.append(f"Slag analyses not read ({type(exc).__name__}).")
    try:
        out.charging = charging_today(fetch_charges(start, end))
        if out.charging is None:
            out.errors.append(f"No charge recorded in the last {int(LOOKBACK.total_seconds() // 3600)} h.")
    except Exception as exc:  # noqa: BLE001 - Neon unreachable: the part is left out
        log.warning("plant today: charge record not read (%s)", type(exc).__name__)
        out.errors.append(f"Charge record not read ({type(exc).__name__}).")
    return out


def _fetch_slag(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    from data.coke_energy.sources import fetch_hm_slag

    return fetch_hm_slag(start, end)


def _fetch_charges(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    from data.coke_energy.sources import fetch_charges

    return fetch_charges(start, end)


@memo(ttl_seconds=300, max_entries=2)
def _today_cached(slot: int) -> PlantToday:
    return build_today(datetime.fromtimestamp(slot * 300, UTC), _fetch_slag, _fetch_charges)


def plant_today() -> PlantToday:
    """Today's slag and charging, read from Neon at most once per 5-min slot."""
    return _today_cached(int(datetime.now(UTC).timestamp() // 300))
