"""Fuel delivered by the charges as an input of the tap filters (user decision 30 Nov 2026).

The tap filter (``hmt_filter``) estimates the thermal state from the taps alone. The charges already in the furnace
carry information the taps have not shown yet: charges richer in fuel than the recent mean raise the hot-metal Si and,
slightly, its temperature when they reach the lower furnace. The input for a tap at ``t`` is the deviation

    u(t) = f x 1000 x [ fuel / ferrous of the charges dumped in [t - hi, t - lo)  -  the same over the ref_h before ]

in dry kg/tHM: fuel = coke + nut coke, tonnes as weighed; ferrous = sinter + ores + pellet; ``f`` is the factor of
``charge_record`` (the 8-hour windows' dry charged coke over the same ratio of their charges, about 1.66). The filter
adds ``gain x u`` to the tap it expects.

For a forecast, the band of a tap ``h`` hours ahead reaches past the charges published at the origin once
``h > lo``. That part of the band takes the deviation of the newest ``fill_h`` hours of published charges, reduced by
``rho_per_h`` per hour from the origin to its centre (charging persists from hour to hour; lag-1 autocorrelation of
the hourly deviation 0.57).

Fit and test with this module and ``hmt_filter.backtest`` (60,065 charges and 4,929 taps, 5 Sep 2025 - 30 Nov 2026;
band 4-8 h; taps published 65 min and charges 35 min after their time; each period scored with the gain and the
filter parameters fitted on the other; RMSE with the input over RMSE without, 95 % interval by block bootstrap):

    Si,  reference 168 h, gain 0.0040 % per kg/tHM (0.0035 / 0.00475 on the two periods)
         Jun-Nov 2026       0.936 (0.916-0.956) at 2 h   0.929 (0.904-0.952) at 4 h   0.952 (0.925-0.979) at 6 h
         Sep 2025-May 2026  0.979 (0.961-0.994)          0.982 (0.961-1.002)          1.006 (0.980-1.033)
    HMT, reference 24 h, gain 0.125 degC per kg/tHM (0.125 / 0.125)
         Jun-Nov 2026       0.993 (0.986-1.003)          0.994 (0.985-1.006)          0.998 (0.989-1.009)
         Sep 2025-May 2026  0.996 (0.990-1.001)          0.998 (0.991-1.005)          1.000 (0.993-1.007)

The shipped values (fitted on the record to 12 Nov 2026) on the taps after it, 13-30 Nov 2026 (230 taps, taps and
charges with their recorded publication times): Si 0.963 (0.928-0.984) at 2 h and 0.958 (0.922-0.978) at 4 h;
HMT 0.994 (0.979-1.001) and 0.992 (0.975-1.001).

The Si forecast gains 2-7 % at 2 h and 4 h; the HMT forecast gains less than 1 % and its intervals include 1. The
gate of 13 Nov 2026 (5 % at 2 h and 4 h on two periods) is met by the Si forecast on Jun-Nov 2026 only; the input
is in the model by the user's decision of 30 Nov 2026, and the view scores each forecast with and without it. The
Si gain comes from the level of the fuel charged against the week: with a 24-h reference it is below 1 %.

The deviation has an SD of 15 kg/tHM (24 h reference) to 20 kg/tHM (168 h): blank and extra coke charges and
ore-batch changes. It is clipped at ``clip_kg_thm``.

Pure numerics on the charge table of ``charge_record.charge_table`` (index: charge time; ``coke_t``, ``nut_coke_t``,
``ferrous_t``, ``received``): no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Settings:
    gain: float = 0.0  # effect on a tap per kg/tHM of deviation, in the tap's unit (degC or % Si); 0: no input
    lo_h: float = 4.0  # the band: charges dumped lo_h to hi_h before the tap
    hi_h: float = 8.0
    ref_h: float = 72.0  # the reference: the charges of this many hours before the band
    fill_h: float = 2.0  # newest published charges that stand for the part of the band not charged yet
    rho_per_h: float = 0.85  # persistence of that deviation per hour of lead
    min_ref_charges: int = 60  # fewer charges in the reference: no input
    min_band_charges_per_h: float = 1.0  # fewer charges per hour of the known band: that part counts as the reference
    clip_kg_thm: float = 60.0
    default_delay_h: float = 0.6  # a charge without publication time counts as published this much later

    @property
    def active(self) -> bool:
        return self.gain != 0.0

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None, **defaults: Any) -> Settings:
        c, d = dict(cfg or {}), cls(**defaults)
        return cls(
            gain=float(c.get("gain", d.gain)),
            lo_h=float(c.get("lo_h", d.lo_h)),
            hi_h=float(c.get("hi_h", d.hi_h)),
            ref_h=float(c.get("ref_h", d.ref_h)),
            fill_h=float(c.get("fill_h", d.fill_h)),
            rho_per_h=float(c.get("rho_per_h", d.rho_per_h)),
            min_ref_charges=int(c.get("min_ref_charges", d.min_ref_charges)),
            min_band_charges_per_h=float(c.get("min_band_charges_per_h", d.min_band_charges_per_h)),
            clip_kg_thm=float(c.get("clip_kg_thm", d.clip_kg_thm)),
            default_delay_h=float(c.get("default_delay_h", d.default_delay_h)),
        )


class Deviation(NamedTuple):
    """The input for one tap: deviation in dry kg/tHM, the share of the band charged and published, the charges of
    that share and whether the reference held enough charges (False: the deviation is 0)."""

    kg_thm: float
    known_share: float
    charges: int
    valid: bool


NO_INPUT = Deviation(0.0, 0.0, 0, False)


class Delivered:
    """The charge table prepared for band means. ``factor``: dry kg/tHM per kg of coke per tonne of ferrous burden."""

    def __init__(self, charges: pd.DataFrame | None, factor: float, s: Settings) -> None:
        self.s = s
        self.factor = float(factor)
        table = charges if charges is not None else pd.DataFrame()
        if len(table):
            table = table[table["ferrous_t"] > 0].sort_index()
            table = table[~table.index.duplicated(keep="last")]
        self.n = len(table)
        self.origin = pd.Timestamp(table.index[0]) if self.n else pd.Timestamp(0)
        self.t = self._hours(table.index) if self.n else np.zeros(0)
        fuel = (table["coke_t"] + table.get("nut_coke_t", 0.0)).to_numpy(dtype=float) if self.n else np.zeros(0)
        ferrous = table["ferrous_t"].to_numpy(dtype=float) if self.n else np.zeros(0)
        self._fuel = np.concatenate([[0.0], np.cumsum(fuel)])
        self._ferrous = np.concatenate([[0.0], np.cumsum(ferrous)])
        rec = np.full(self.n, np.nan)
        if self.n and "received" in table:
            rec = self._hours(pd.DatetimeIndex(pd.to_datetime(table["received"].to_numpy())))
        rec = np.where(np.isfinite(rec), np.maximum(rec, self.t), self.t + s.default_delay_h)
        self._published = (
            np.maximum.accumulate(rec) if self.n else rec
        )  # hour by which charge i and all before are known

    def _hours(self, index: Any) -> np.ndarray:
        return np.asarray((pd.DatetimeIndex(index) - self.origin) / pd.Timedelta(hours=1), dtype=float)

    def _hour(self, when: Any) -> float:
        return float((pd.Timestamp(when) - self.origin) / pd.Timedelta(hours=1))

    def _sums(self, a: float, b: float) -> tuple[float, float, int]:
        i0, i1 = int(np.searchsorted(self.t, a)), int(np.searchsorted(self.t, b))
        return self._fuel[i1] - self._fuel[i0], self._ferrous[i1] - self._ferrous[i0], i1 - i0

    def known_until(self, origin: Any) -> float | None:
        """Hour (own time base) just after the newest charge published by ``origin``; None when none is."""
        i = int(np.searchsorted(self._published, self._hour(origin), side="right")) - 1
        return None if i < 0 else float(self.t[i]) + 1e-9

    def deviation(self, target: Any, origin: Any = None) -> Deviation:
        """The input for a tap at ``target``. ``origin``: the instant of a forecast (charges published by then are
        known); None: every charge of the table is known (a tap of the past)."""
        s = self.s
        if not self.n:
            return NO_INPUT
        t = self._hour(target)
        a, b = t - s.hi_h, t - s.lo_h
        known = None if origin is None else self.known_until(origin)
        if origin is not None and known is None:
            return NO_INPUT
        # a forecast knows the charges published by its origin: the reference ends there at the latest
        fuel_ref, ferrous_ref, n_ref = self._sums(a - s.ref_h, a if known is None else min(a, known))
        if n_ref < s.min_ref_charges or ferrous_ref <= 0:
            return NO_INPUT
        ref = fuel_ref / ferrous_ref

        def dev(x0: float, x1: float) -> tuple[float, int]:
            fuel, ferrous, n = self._sums(x0, x1)
            if ferrous <= 0 or n < s.min_band_charges_per_h * (x1 - x0):
                return 0.0, n
            return self.factor * 1000.0 * (fuel / ferrous - ref), n

        end = b if known is None else min(b, known)
        share = min(1.0, max(0.0, (end - a) / (b - a)))
        value, n = dev(a, end) if end > a else (0.0, 0)
        value *= share
        if share < 1.0 and known is not None:
            recent, _ = dev(known - s.fill_h, known)
            gap = max(0.0, (max(a, end) + b) / 2.0 - known)
            value += (1.0 - share) * recent * s.rho_per_h**gap
        return Deviation(float(np.clip(value, -s.clip_kg_thm, s.clip_kg_thm)), share, n, True)

    def effect(self, target: Any, origin: Any = None) -> float:
        """``gain x deviation``: what the input adds to the tap expected at ``target``, in the tap's unit."""
        return self.s.gain * self.deviation(target, origin).kg_thm if self.s.active else 0.0
