"""Recent controls of the furnace, the values a plan of the Blend & Fuel Optimiser holds (user decision 1 Dec 2026).

The client asked for plans at the furnace's present operation instead of the 14-day median. Each control is the median
of the 10-min means of the ``process_params`` tags over the first usable span of a cascade:

    last 1 h  ->  last 3 h  ->  last 8 h  ->  14-day median of the stable shifts (the calibration's regime)

A 1-h or 3-h span is usable when the furnace ran in every 10-min bin (hot blast at or above ``running_min_nm3h``),
every value lies inside its band, the span is steady (max - min of the 10-min means within the tag's ``steady``) and
``min_coverage`` of the bins are present. The 8-h span takes the running bins inside the band when they cover
``min_coverage_8h`` of it. When the newest bin is older than ``max_age_minutes`` (the InfluxDB read stopped), the
three InfluxDB spans are skipped. Settings in ``burden_optimiser.yml -> recent_controls``.

Controls held by a plan: hot-blast temperature, O2 per air (oxygen flow / (hot blast - oxygen flow), the hot-blast
meter includes the oxygen, DATA-01), top pressure, PCI (the plant's coal rate, dry) and steam (t/h, held in the plan as
g/Nm3 of hot blast at the same span's hot blast). Hot-blast pressure, hot blast and oxygen flow are reported with them:
the plan computes the blast and pressure it needs and holds them within their limits.

``evaluate`` is pure (a frame of 10-min means, the regime, the settings); ``read`` fetches the last 8 h from InfluxDB
(memoised 60 s) and never raises: a failed read falls back to the 14-day median with the error recorded.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from utils.memo import memo

log = logging.getLogger(__name__)

LEVEL_REGIME = "14-day median"
LEVEL_DEFAULT = "default"


@dataclass(frozen=True)
class TagRule:
    field: str
    lo: float
    hi: float
    steady: float
    scale: float = 1.0  # tag unit -> control unit (steam: kg/h in the tag, t/h here)


@dataclass(frozen=True)
class RecentSettings:
    levels_h: tuple[float, ...] = (1.0, 3.0, 8.0)
    bin_minutes: float = 10.0
    min_coverage: float = 0.8
    min_coverage_8h: float = 0.5
    max_age_minutes: float = 30.0
    running_min_nm3h: float = 60000.0
    tags: Mapping[str, TagRule] | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> RecentSettings:
        block = dict((cfg or {}).get("recent_controls") or {})
        tags = {
            k: TagRule(str(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]) if len(v) > 4 else 1.0)
            for k, v in dict(block.get("tags") or {}).items()
        }
        return cls(
            levels_h=tuple(float(x) for x in block.get("levels_h", (1, 3, 8))),
            bin_minutes=float(block.get("bin_minutes", 10)),
            min_coverage=float(block.get("min_coverage", 0.8)),
            min_coverage_8h=float(block.get("min_coverage_8h", 0.5)),
            max_age_minutes=float(block.get("max_age_minutes", 30)),
            running_min_nm3h=float(block.get("running_min_nm3h", 60000)),
            tags=tags or DEFAULT_TAGS,
        )


DEFAULT_TAGS: dict[str, TagRule] = {
    "hbt": TagRule("hot_blast_temp", 1000.0, 1300.0, 15.0),
    "hot_blast": TagRule("hot_blast_vol_nm3h", 60000.0, 140000.0, 5000.0),
    "o2_flow": TagRule("oxygen_flow", 0.0, 9000.0, 500.0),
    "pb": TagRule("hot_blast_press", 1.5, 3.5, 0.10),
    "pt": TagRule("top_press_avg", 0.8, 2.0, 0.08),
    "steam": TagRule("steam_injection", 0.0, 20.0, 0.5, 0.001),
    "pci": TagRule("coal_rate_actual_value", 80.0, 320.0, 30.0),
}


def _o2_per_air(f: pd.DataFrame) -> pd.Series:
    o2, hb = f["o2_flow"], f["hot_blast"]
    return (o2 / (hb - o2)).replace([np.inf, -np.inf], np.nan)


@dataclass(frozen=True)
class ControlSpec:
    key: str  # API name (``services.optimiser.SETTINGS_FIELDS`` where held)
    label: str
    unit: str
    tags: tuple[str, ...]  # the tag rules the value needs
    regime: str | None  # key of the 14-day regime (``utils.burden_engine.calibration.operating_regime``)
    value: Callable[[pd.DataFrame], pd.Series]
    held: bool  # held by the plan (else reported only)
    default: float | None = None  # used when neither the spans nor the regime give a value


CONTROLS: tuple[ControlSpec, ...] = (
    ControlSpec("hbt_c", "Hot-blast temperature", "°C", ("hbt",), "HBT", lambda f: f["hbt"], True),
    ControlSpec(
        "o2_per_air", "O₂ per air", "Nm³ O₂/Nm³ air", ("o2_flow", "hot_blast"), "O2_per_air", _o2_per_air, True
    ),
    ControlSpec("top_pressure_bar_g", "Top pressure", "bar g", ("pt",), "Pt", lambda f: f["pt"], True),
    ControlSpec("pci_kg_thm", "PCI (coal rate, dry)", "kg/tHM", ("pci",), "pci_kgthm_dry", lambda f: f["pci"], True),
    ControlSpec("steam_t_h", "Steam injection", "t/h", ("steam",), None, lambda f: f["steam"], True, 0.0),
    ControlSpec("hot_blast_pressure_bar_g", "Hot-blast pressure", "bar g", ("pb",), "Pb", lambda f: f["pb"], False),
    ControlSpec(
        "hot_blast_nm3h", "Hot blast", "Nm³/h", ("hot_blast",), "hot_blast_nm3h", lambda f: f["hot_blast"], False
    ),
    ControlSpec("o2_nm3h", "Oxygen flow", "Nm³/h", ("o2_flow",), "O2_nm3h", lambda f: f["o2_flow"], False),
)
CONTROLS_BY_KEY = {c.key: c for c in CONTROLS}


class ControlLevel(BaseModel):
    """One span of the cascade for one control: its median and why it was not used."""

    level: str = Field(..., description="last 1 h, last 3 h, last 8 h, 14-day median or default")
    value: float | None = Field(None, description="Median of the span, in the control's unit")
    n: int = Field(0, description="10-min bins of the span that count, count")
    expected: int = Field(0, description="10-min bins of the span, count")
    hot_blast: float | None = Field(None, description="Median hot blast of the span (the steam's conversion), Nm³/h")
    reason: str | None = Field(None, description="Why the span was not used (None: used or usable)")


class RecentControl(BaseModel):
    key: str = Field(..., description="API name of the control (OptimiserSettings where held)")
    label: str
    unit: str
    held: bool = Field(..., description="Held by the plan (else reported only: the plan computes it)")
    value: float | None = Field(None, description="Value of the first usable span, in the control's unit")
    source: str = Field(..., description="Span the value came from")
    window_start: datetime | None = Field(None, description="Start of that span, UTC")
    window_end: datetime | None = Field(None, description="End of that span, UTC")
    levels: list[ControlLevel] = Field(default_factory=list, description="Every span of the cascade, in order")


class RecentControls(BaseModel):
    """The controls of a plan with the span each came from."""

    read_at: datetime = Field(..., description="When the cascade was evaluated, UTC")
    newest: datetime | None = Field(None, description="Newest 10-min bin read from InfluxDB, UTC")
    error: str | None = Field(None, description="Why InfluxDB was not read or the read failed")
    regime_period: list[str] = Field(default_factory=list, description="Period of the 14-day regime (IST dates)")
    controls: dict[str, RecentControl]

    def value(self, key: str) -> float | None:
        c = self.controls.get(key)
        return None if c is None else c.value

    def steam_g_nm3(self) -> float:
        """Steam as g per Nm3 of hot blast at the hot blast of the steam's own span (0 without steam)."""
        steam = self.value("steam_t_h") or 0.0
        if steam <= 0:
            return 0.0
        blast = self.blast_for("steam_t_h")
        return float(steam * 1e6 / blast) if blast else 0.0

    def blast_for(self, key: str) -> float | None:
        """Hot blast, Nm3/h, of the span that gave ``key`` (the reported hot blast when that span has none)."""
        c = self.controls.get(key)
        if c is not None:
            for lv in c.levels:
                if lv.level == c.source and lv.reason is None and lv.hot_blast:
                    return float(lv.hot_blast)
        return self.value("hot_blast_nm3h")


def _fmt(x: float) -> str:
    return f"{x:,.2f}" if abs(x) < 10 else f"{x:,.0f}"


def _span(
    frame: pd.DataFrame, end: pd.Timestamp, hours: float, spec: ControlSpec, st: RecentSettings, strict: bool
) -> ControlLevel:
    """The median of ``spec`` over the ``hours`` ending at ``end`` (bins in (end - hours, end]) and the check."""
    label = f"last {hours:g} h"
    expected = int(round(hours * 60 / st.bin_minutes))
    sub = frame[(frame.index > end - pd.Timedelta(hours=hours)) & (frame.index <= end)]
    tags = st.tags or DEFAULT_TAGS
    need = [t for t in spec.tags if t in sub.columns]
    if len(need) < len(spec.tags) or "hot_blast" not in sub.columns:
        missing = sorted(set(spec.tags) - set(need)) or ["hot_blast"]
        return ControlLevel(level=label, expected=expected, reason=f"no data for {', '.join(missing)}")
    present = sub[need].notna().all(axis=1) & sub["hot_blast"].notna()
    running = sub["hot_blast"] >= st.running_min_nm3h
    in_band = pd.Series(True, index=sub.index)
    for t in need:
        r = tags[t]
        in_band &= sub[t].between(r.lo, r.hi)
    if strict:
        rows = sub[present]
        n = len(rows)
        if n < st.min_coverage * expected:
            return ControlLevel(level=label, n=n, expected=expected, reason=f"{n} of {expected} 10-min values")
        if not running[present].all():
            k = int((~running[present]).sum())
            return ControlLevel(
                level=label,
                n=n,
                expected=expected,
                reason=f"furnace not at production in {k} of {n} bins (hot blast < {st.running_min_nm3h:,.0f} Nm³/h)",
            )
        if not in_band[present].all():
            bad = [t for t in need if not rows[t].between(tags[t].lo, tags[t].hi).all()]
            r = tags[bad[0]]
            return ControlLevel(
                level=label, n=n, expected=expected, reason=f"{r.field} outside its band {_fmt(r.lo)}–{_fmt(r.hi)}"
            )
        for t in need:
            spread = float(rows[t].max() - rows[t].min())
            if spread > tags[t].steady:
                return ControlLevel(
                    level=label,
                    n=n,
                    expected=expected,
                    reason=f"{tags[t].field} not steady: varies by {_fmt(spread)} (allowed {_fmt(tags[t].steady)})",
                )
    else:
        rows = sub[present & running & in_band]
        n = len(rows)
        if n < st.min_coverage_8h * expected:
            return ControlLevel(
                level=label,
                n=n,
                expected=expected,
                reason=f"{n} of {expected} 10-min values with the furnace at production and inside the band",
            )
    vals = pd.to_numeric(spec.value(rows), errors="coerce").dropna()
    if vals.empty:
        return ControlLevel(level=label, n=n, expected=expected, reason="no value")
    return ControlLevel(
        level=label, value=float(vals.median()), n=n, expected=expected, hot_blast=float(rows["hot_blast"].median())
    )


def evaluate(
    frame: pd.DataFrame | None,
    regime: Mapping[str, Any] | None,
    settings: RecentSettings,
    now: datetime,
    error: str | None = None,
) -> RecentControls:
    """The cascade on a frame of 10-min means (index: bin time, aware or UTC-naive; columns: the tag keys of
    ``settings.tags``) and the 14-day regime."""
    reg = dict(regime or {})
    now = now if now.tzinfo else now.replace(tzinfo=UTC)
    f = None if frame is None else frame.copy()
    newest = None
    skip = error
    if f is not None and not f.empty:
        idx = pd.DatetimeIndex(f.index)
        f.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        f = f.sort_index()
        newest = f.index[-1].to_pydatetime()
        age = (now - newest).total_seconds() / 60
        if age > settings.max_age_minutes and skip is None:
            skip = f"newest 10-min value is {age:.0f} min old (limit {settings.max_age_minutes:.0f} min)"
    elif skip is None:
        skip = "no InfluxDB data in the last 8 h"
    out: dict[str, RecentControl] = {}
    for spec in CONTROLS:
        levels: list[ControlLevel] = []
        value = source = None
        start = end = None
        for i, h in enumerate(settings.levels_h):
            label = f"last {h:g} h"
            if skip is not None:
                levels.append(ControlLevel(level=label, reason=skip))
                continue
            strict = i < len(settings.levels_h) - 1
            lv = _span(f, pd.Timestamp(newest), h, spec, settings, strict)
            levels.append(lv)
            if value is None and lv.reason is None:
                value, source = lv.value, label
                end = newest
                start = newest - timedelta(hours=h)
        r = reg.get(spec.regime) if spec.regime else None
        r = float(r) if r is not None and np.isfinite(float(r)) else None
        levels.append(
            ControlLevel(level=LEVEL_REGIME, value=r, reason=None if r is not None else "not in the 14-day record")
        )
        if value is None and r is not None:
            value, source = r, LEVEL_REGIME
        if value is None and spec.default is not None:
            value, source = spec.default, LEVEL_DEFAULT
        out[spec.key] = RecentControl(
            key=spec.key,
            label=spec.label,
            unit=spec.unit,
            held=spec.held,
            value=value,
            source=source or "none",
            window_start=start,
            window_end=end,
            levels=levels,
        )
    period = [str(x) for x in (reg.get("period") or [])]
    return RecentControls(read_at=now, newest=newest, error=error, regime_period=period, controls=out)


def fetch_recent(st: RecentSettings, now: datetime | None = None) -> pd.DataFrame:
    """The last 8 h of 10-min means of the tags of ``st`` from InfluxDB (``process_params``), columns = tag keys, in
    the controls' units (``TagRule.scale``)."""
    from furnace_data.influx.online import fetch_online_df

    tags = st.tags or DEFAULT_TAGS
    end = now or datetime.now(UTC)
    hours = max(st.levels_h)
    df = fetch_online_df(
        selected_measurements=["process_params"],
        time_range="last 8 hours",
        window_by=f"{st.bin_minutes:g} minutes",
        column_naming="field",
        start_time_override=end - timedelta(hours=hours),
        end_time_override=end,
        fields_by_measurement={"process_params": [r.field for r in tags.values()]},
    )
    if df is None or df.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=df.index)
    for key, r in tags.items():
        if r.field in df.columns:
            out[key] = pd.to_numeric(df[r.field], errors="coerce") * r.scale
    return out


@memo(ttl_seconds=60, max_entries=2, copy=True)
def _cached_frame(
    levels: tuple[float, ...], bin_minutes: float, fields: tuple[str, ...]
) -> tuple[pd.DataFrame, str | None]:
    st = RecentSettings(levels_h=levels, bin_minutes=bin_minutes, tags=_TAGS_IN_USE[fields])
    try:
        return fetch_recent(st), None
    except Exception as exc:  # noqa: BLE001 - the plan falls back to the 14-day median
        log.warning("recent controls: InfluxDB read failed: %s", exc)
        return pd.DataFrame(), f"InfluxDB read failed ({type(exc).__name__})"


_TAGS_IN_USE: dict[tuple[str, ...], Mapping[str, TagRule]] = {}


def read(
    cfg: Mapping[str, Any] | None,
    regime: Mapping[str, Any] | None,
    *,
    fetch: Callable[[RecentSettings], pd.DataFrame] | None = None,
    now: datetime | None = None,
) -> RecentControls:
    """The cascade on the last 8 h from InfluxDB (``fetch`` replaces the read in tests; ``BF_RECENT_CONTROLS=0``
    skips the read, the 14-day median then). Never raises."""
    st = RecentSettings.from_config(cfg)
    now = now or datetime.now(UTC)
    if fetch is None and os.environ.get("BF_RECENT_CONTROLS", "1") == "0":
        return evaluate(None, regime, st, now, error="InfluxDB not read (BF_RECENT_CONTROLS=0)")
    if fetch is not None:
        try:
            frame, error = fetch(st), None
        except Exception as exc:  # noqa: BLE001
            frame, error = pd.DataFrame(), f"InfluxDB read failed ({type(exc).__name__})"
    else:
        key = tuple(f"{k}={r.field}*{r.scale:g}" for k, r in sorted((st.tags or DEFAULT_TAGS).items()))
        _TAGS_IN_USE[key] = st.tags or DEFAULT_TAGS
        frame, error = _cached_frame(st.levels_h, st.bin_minutes, key)
    return evaluate(frame, regime, st, now, error)


def from_regime(regime: Mapping[str, Any] | None, reason: str, cfg: Mapping[str, Any] | None = None) -> RecentControls:
    """Every control from the 14-day regime (a plan of another day, or the reference yard): the InfluxDB spans are
    not read and carry ``reason``."""
    return evaluate(None, regime, RecentSettings.from_config(cfg), datetime.now(UTC), error=reason)


def held_names(controls: RecentControls) -> Sequence[str]:
    return [k for k, c in controls.controls.items() if c.held]


class RecentControlsNow(RecentControls):
    """The controls a plan started now would hold (``GET /api/optimiser/recent-controls``)."""

    steam_g_per_nm3: float = Field(0.0, description="Steam per Nm³ of hot blast at the steam span's hot blast, g/Nm³")
    calibration: str | None = Field(None, description="Calibration whose regime is the 14-day level: day or live")
