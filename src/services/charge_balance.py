"""Hourly charge balance from the charge record (user decision 1 Dec 2026): burden Fe, model hot metal and slag per
charge and per hour, beside the production tag, for the Furnace Status page.

The charge record (``offline_feed.charge_data``) is published once an hour with the 6-7 charges of the hour; the
hourly dataset carries each hour's charged tonnes (``SINTER_CALC_MT``, ``ORE_CALC_MT``, ``TOTAL_PELLET_CALC_MT``,
``FLUX_CALC_MT``, ``COKE_CALC_MT``, ``NUTCOKE_CALC_MT``, ``PCI_CALC_MT``), the number of charges (``CHARGES/HRS.``) and
the latest laboratory analysis of every material before the charge (``DatasetService``). No DPR enters.

Each hour goes through the Blend Mix Optimiser's ledger (``utils.bmo.slag_balance.calculate_full_slag_balance``, page
9; the plant's conventions, user decision 11 Nov 2026):

* burden: sinter (dry as charged), lump ore (wet, ``ORE_TM%``) and pellet (wet, ``PELLET_PCT_TM``; the column
  ``PELLET_PCT_FE2O3`` holds the pellet's Fe(T), about 63.7 %, and is read as Fe);
* flux: one flux with the hour's weighted analysis (``FLUX_*``);
* fuel ash: the hour's coke and nut coke (wet, total moisture ``COKE_TM%`` / ``NUTCOKE_TM%`` from the laboratory,
  else the dataset's moisture) and PCI (``PCI_CALC_MT``, the plant's coal rate, dry) with the hour's ash and ash
  analysis where the dataset has it, else ``setting_bmo.yml -> fuel_ash_inputs``;
* top-gas dust: the streams in force (``setting_bmo.yml -> dust_inputs`` with the operator inputs' ``dust_editor``),
  kg per charge x the hour's charges;
* hot metal closed on page 9's held C / Si / S (``slag_balance`` with the operator inputs' hot-metal chemistry):
  Fe to hot metal = (Fe charged - Fe in dust) x ``fe_to_pig_iron_fraction``; hot metal = metal / (100 - C - Si - S),
  less the pig-iron loss.

Outputs per hour: charges, ferrous wet and dry, burden Fe % (dry), Fe charged, model hot metal, slag and its CaO/SiO2,
Al2O3 and MgO; per charge the same divided by the hour's charges; the production tag of the hour
(``PRODUCTIONTONNESPERHR``) and the gap of the model to it; the tap analyses interpolated onto the hour
(``CHEM_PCT_FE``, ``SLAG_BASICITY``, ``SLAG_PCT_AL2O3``, ``SLAG_PCT_MGO``) for comparison.

``hour_balance`` and ``balance_rows`` are pure; ``read_view`` loads the hourly dataset through the Coke Energy
service's memoised loaders (the frame the twin balances) and is memoised on the dataset's modification time.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from utils.bmo.slag_balance import calculate_full_slag_balance
from utils.bmo.types import DustInput, FluxInput, FuelAshInput, OreChemistry, OreInput, SlagBalanceSettings
from utils.memo import memo

log = logging.getLogger(__name__)

MN_IN_MNO = 0.774461846
TI_IN_TIO2 = 0.599341397
DEFAULT_HOURS = 24
MAX_HOURS = 168
#: Charges in an hour below this: the hour is not balanced (furnace off, charging stopped).
MIN_CHARGES = 1.0
#: Model hot metal of the last 3 h outside this band of the tag's: flagged (a missing or late analysis, a stuck tag).
#: Apr 2025 - Dec 2026, 8,371 closed hours: the single hour's gap p5 / p50 / p95 -15.6 / -2.0 / +13.4 % (the record
#: lumps the hour's charges, whose ferrous mass alternates), the running 3 h -8.5 / -0.7 / +6.1 %.
GAP_FLAG_PCT = 8.0
#: Hours of the running sum beside each hour.
RUN_HOURS = 3

# group, mass column, moisture column (None: dry as charged), Fe column, oxide columns (ledger key -> dataset column)
_ORE_COLUMNS: dict[str, str] = {
    "sio2_pct": "SIO2", "al2o3_pct": "AL2O3", "cao_pct": "CAO", "mgo_pct": "MGO", "mno_pct": "MNO", "tio2_pct": "TIO2",
    "p_pct": "P", "na2o_pct": "NA2O", "k2o_pct": "K2O",
}  # fmt: skip
FERROUS: tuple[tuple[str, str, str | None, str, str], ...] = (
    ("sinter", "SINTER_CALC_MT", None, "SINTER_FE(T)%", "SINTER_{}%"),
    ("ore", "ORE_CALC_MT", "ORE_TM%", "ORE_FE(T)%", "ORE_{}%"),
    ("pellet", "TOTAL_PELLET_CALC_MT", "PELLET_PCT_TM", "PELLET_PCT_FE2O3", "PELLET_PCT_{}"),
)
FUELS: tuple[tuple[str, str, str, str], ...] = (  # fuel id, mass column, dataset prefix, basis of the mass
    ("coke", "COKE_CALC_MT", "COKE", "wet"),
    ("nut_coke", "NUTCOKE_CALC_MT", "NUTCOKE", "wet"),
    ("pci", "PCI_CALC_MT", "PCI", "dry"),
)
_ASH_ANALYSIS = {"sio2_pct": "SIO2", "al2o3_pct": "AL2O3", "cao_pct": "CAO", "mgo_pct": "MGO", "fe2o3_pct": "FE2O3",
                 "tio2_pct": "TIO2"}  # fmt: skip


def _num(row: Mapping[str, Any], key: str | None, default: float | None = None) -> float | None:
    if key is None:
        return default
    v = row.get(key)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if np.isfinite(x) else default


def _allowed(cls: type, values: Mapping[str, Any]) -> dict[str, Any]:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in values.items() if k in names}


@dataclasses.dataclass(frozen=True)
class Basis:
    """Page 9's slag conventions in force: the ledger's settings, the fuel-ash defaults and the dust streams."""

    settings: SlagBalanceSettings
    fuels: Mapping[str, Mapping[str, Any]]
    dust: tuple[Mapping[str, Any], ...]
    note: str

    @classmethod
    def from_config(cls, bmo_cfg: Mapping[str, Any], prefs: Mapping[str, Any] | None = None) -> Basis:
        """``bmo_cfg``: the ``bmo`` block of ``setting_bmo.yml``; ``prefs``: the operator inputs in force (hot-metal
        chemistry and dust rows laid over the configuration, as page 9 and the optimiser do)."""
        from data.burden_engine.inputs import describe_slag_basis, slag_basis

        b = slag_basis(bmo_cfg, prefs)
        r = dict(b["rules"])
        st = SlagBalanceSettings(
            enabled=True,
            carbon_pct=float(r["C_pct"]),
            silicon_pct=float(r["Si_pct"]),
            sulphur_pct=float(r["S_pct"]),
            other_pct=float(r.get("other_pct", 0.0) or 0.0),
            **{k: r[k] for k in ("pi_loss_pct", "fe_to_pig_iron_fraction", "mn_recovery_pct", "sulphur_gas_loss_pct",
                                 "alkali_to_slag_fraction", "si_to_sio2_factor", "fe_to_feo_factor",
                                 "mn_to_mno_factor", "slag_correction_factor", "tio2_to_slag") if k in r},
        )  # fmt: skip
        fuels: dict[str, dict[str, Any]] = {}
        for item in bmo_cfg.get("fuel_ash_inputs", []) or []:
            it = copy.deepcopy(dict(item))
            for element, factor, oxide in (("mn", MN_IN_MNO, "mno_pct"), ("ti", TI_IN_TIO2, "tio2_pct")):
                if str(it.get(f"{element}_basis", "")).lower() == element:
                    it[oxide] = float(it.get(f"{element}_pct", 0.0) or 0.0) / factor
            fuels[str(it.get("fuel_id", ""))] = it
        dust = tuple(d for d in b["dust"] if d.get("enabled", True) and d.get("kg_per_charge") is not None)
        return cls(settings=st, fuels=fuels, dust=dust, note=describe_slag_basis(b))


def ores_of(row: Mapping[str, Any]) -> tuple[list[OreInput], dict[str, float], list[str]]:
    """The hour's three ferrous groups as page 9's ores, their wet tonnes and what is missing."""
    ores, qty, missing = [], {}, []
    for group, mass_col, moist_col, fe_col, fmt in FERROUS:
        mass = _num(row, mass_col, 0.0) or 0.0
        if mass <= 0.01:
            continue
        fe = _num(row, fe_col)
        if fe is None or fe < 10.0:
            missing.append(f"{group} Fe")
            continue
        chem: dict[str, float] = {"fe_t_pct": fe, "moisture_pct": _num(row, moist_col, 0.0) or 0.0}
        for key, col in _ORE_COLUMNS.items():
            chem[key] = _num(row, fmt.format(col), 0.0) or 0.0
        ores.append(OreInput(group, group, 1e9, 0.0, 0.0, 100.0, OreChemistry(**chem)))
        qty[group] = mass
    return ores, qty, missing


def flux_of(row: Mapping[str, Any]) -> FluxInput | None:
    mass = _num(row, "FLUX_CALC_MT", 0.0) or 0.0
    if mass <= 0:
        return None
    vals = {f"{k}_pct": _num(row, f"FLUX_{k.upper()}%", 0.0) or 0.0 for k in ("sio2", "al2o3", "cao", "mgo", "fe2o3")}
    return FluxInput("flux", "Flux", True, wet_qty_mt=mass, moisture_pct=_num(row, "FLUX_TM%", 0.0) or 0.0, **vals)


def fuels_of(row: Mapping[str, Any], basis: Basis) -> list[FuelAshInput]:
    """The hour's fuels as page 9's fuel-ash rows, each at its charged tonnes (rate per 1 t of hot metal, the ledger
    is called with ``hot_metal_mt`` 1)."""
    out = []
    for fuel_id, mass_col, prefix, rate_basis in FUELS:
        mass = _num(row, mass_col, 0.0) or 0.0
        if mass <= 0:
            continue
        item = dict(basis.fuels.get(fuel_id) or {"fuel_id": fuel_id, "display_name": fuel_id})
        moist = _num(row, f"{prefix}_TM%") if prefix != "PCI" else None
        if moist is None:
            moist = _num(row, f"{prefix}_MOIST%" if prefix != "PCI" else "PCI_IM%", float(item.get("moisture_pct", 0)))
        item.update(
            enabled=True,
            rate_kg_per_thm=1000.0 * mass,
            rate_basis=rate_basis,
            add_moisture_to_rate=False,
            moisture_pct=0.0 if rate_basis == "dry" else moist,
            ash_pct=_num(row, f"{prefix}_ASH%", float(item.get("ash_pct", 0.0) or 0.0)),
        )
        for key, col in _ASH_ANALYSIS.items():
            v = _num(row, f"{prefix}_ASH_ANALYSIS_{col}_PCT")
            if v is not None and v > 0:
                item[key] = v
        out.append(FuelAshInput(**_allowed(FuelAshInput, item)))
    return out


def dust_of(charges: float, basis: Basis) -> list[DustInput]:
    out = []
    for d in basis.dust:
        vals = {k.lower(): v for k, v in d.items() if k.endswith("_pct")}
        out.append(
            DustInput(
                dust_id=str(d.get("id", "dust")),
                display_name=str(d.get("name", "dust")),
                enabled=True,
                wet_qty_mt=float(d["kg_per_charge"]) * charges / 1000.0,
                rate_basis="mt_per_day",
                moisture_pct=float(d.get("moist_pct", 0.0) or 0.0),
                **_allowed(DustInput, {k: float(v or 0.0) for k, v in vals.items()}),
            )
        )
    return out


def hour_balance(row: Mapping[str, Any], basis: Basis) -> dict[str, Any]:
    """Page 9's ledger on one hour of the charge record; ``valid`` False with the reason when it cannot be closed."""
    t = pd.Timestamp(row["time"])
    out: dict[str, Any] = dict(t=t.isoformat(), valid=False, reason=None)
    charges = _num(row, "CHARGES/HRS.", 0.0) or 0.0
    out["charges"] = charges
    out["production_tag_t"] = _num(row, "PRODUCTIONTONNESPERHR")
    out["hm_fe_lab_pct"] = _num(row, "CHEM_PCT_FE")
    out["lab_cao_sio2"] = _num(row, "SLAG_BASICITY")
    out["lab_al2o3_pct"] = _num(row, "SLAG_PCT_AL2O3")
    out["lab_mgo_pct"] = _num(row, "SLAG_PCT_MGO")
    if charges < MIN_CHARGES:
        out["reason"] = "no charges in the hour"
        return out
    ores, qty, missing = ores_of(row)
    if missing:
        out["reason"] = "no laboratory " + ", ".join(missing)
        return out
    if not qty:
        out["reason"] = "no ferrous burden charged"
        return out
    flux = flux_of(row)
    res = calculate_full_slag_balance(
        ores=ores,
        quantities_mt=qty,
        hot_metal_mt=1.0,
        settings=basis.settings,
        fuel_ash_inputs=fuels_of(row, basis),
        flux_inputs=[flux] if flux else [],
        dust_inputs=dust_of(charges, basis),
    )
    wet = sum(qty.values())
    dry = sum(q * (100.0 - o.chemistry.moisture_pct) / 100.0 for o in ores for k, q in qty.items() if k == o.ore_id)
    fe = float(res.ore_components_mt["fe"])
    hm = float(res.actual_pig_iron_mt)
    slag = float(res.total_slag_mt)
    sc = res.slag_components_mt
    sio2 = float(sc.get("sio2", 0.0))
    out.update(
        valid=hm > 0,
        reason=None if hm > 0 else "no hot metal closed",
        ferrous_wet_t=wet,
        ferrous_dry_t=dry,
        shares_pct={k: 100.0 * v / wet for k, v in qty.items()},
        flux_t=float(flux.wet_qty_mt) if flux else 0.0,
        burden_fe_pct=100.0 * fe / dry if dry > 0 else None,
        fe_charged_t=fe,
        fe_dust_t=float(res.dust_components_mt.get("fe", 0.0)),
        hm_model_t=hm,
        slag_t=slag,
        slag_kg_thm=1000.0 * slag / hm if hm > 0 else None,
        slag_cao_sio2=float(sc.get("cao", 0.0)) / sio2 if sio2 > 0 else None,
        slag_al2o3_pct=100.0 * float(sc.get("al2o3", 0.0)) / slag if slag > 0 else None,
        slag_mgo_pct=100.0 * float(sc.get("mgo", 0.0)) / slag if slag > 0 else None,
        per_charge=dict(
            ferrous_wet_t=wet / charges,
            fe_t=fe / charges,
            hm_t=hm / charges,
            slag_t=slag / charges,
        ),
    )
    tag = out["production_tag_t"]
    out["gap_pct"] = 100.0 * (hm / tag - 1.0) if tag and tag > 0 and hm > 0 else None
    return out


def balance_rows(fd: pd.DataFrame, basis: Basis, hours: int = DEFAULT_HOURS) -> list[dict[str, Any]]:
    """The last ``hours`` hours of the hourly dataset that carry a charge record, oldest first."""
    if fd is None or fd.empty or "time" not in fd:
        return []
    f = fd[fd["COKE_CALC_MT"].notna()] if "COKE_CALC_MT" in fd else fd
    f = f.sort_values("time").tail(int(hours) + RUN_HOURS - 1)
    rows = [hour_balance(r, basis) for r in f.to_dict("records")]
    for i, r in enumerate(rows):  # the running 3 h: the hours closed among this one and the two before
        run = [x for x in rows[max(0, i - RUN_HOURS + 1) : i + 1] if x.get("valid") and x.get("production_tag_t")]
        hm = sum(x["hm_model_t"] for x in run)
        tag = sum(x["production_tag_t"] for x in run)
        r["run_hours"] = len(run)
        r["hm_model_run_t_h"] = hm / len(run) if run else None
        r["production_tag_run_t_h"] = tag / len(run) if run else None
        r["gap_run_pct"] = 100.0 * (hm / tag - 1.0) if run and tag > 0 else None
    return rows[-int(hours) :]


# ------------------------------------------------------------------------------------------------------- views


class PerCharge(BaseModel):
    ferrous_wet_t: float = Field(..., description="Ferrous burden per charge, wet, t")
    fe_t: float = Field(..., description="Fe charged per charge, t")
    hm_t: float = Field(..., description="Model hot metal per charge, t")
    slag_t: float = Field(..., description="Model slag per charge, t")


class ChargeHour(BaseModel):
    t: str = Field(..., description="Start of the hour, IST (ISO, no offset)")
    valid: bool = Field(..., description="The hour was closed by the ledger")
    reason: str | None = Field(None, description="Why the hour was not closed")
    charges: float = Field(..., description="Charges in the hour, count")
    production_tag_t: float | None = Field(None, description="Production tag of the hour, t")
    hm_model_t: float | None = Field(None, description="Model hot metal of the hour (Fe balance), t")
    gap_pct: float | None = Field(None, description="Model hot metal against the production tag, %")
    run_hours: int = Field(0, description="Hours closed in the running window (this hour and the two before)")
    hm_model_run_t_h: float | None = Field(None, description="Model hot metal, mean of the running 3 h, t/h")
    production_tag_run_t_h: float | None = Field(None, description="Production tag, mean of the same hours, t/h")
    gap_run_pct: float | None = Field(None, description="Model against tag over the running 3 h, %")
    ferrous_wet_t: float | None = Field(None, description="Ferrous burden charged, wet, t")
    ferrous_dry_t: float | None = Field(None, description="Ferrous burden charged, dry, t")
    shares_pct: dict[str, float] = Field(default_factory=dict, description="Sinter, ore, pellet, % of wet ferrous")
    flux_t: float | None = Field(None, description="Flux charged, wet, t")
    burden_fe_pct: float | None = Field(None, description="Fe of the ferrous burden, dry, %")
    fe_charged_t: float | None = Field(None, description="Fe charged with the ferrous burden, t")
    fe_dust_t: float | None = Field(None, description="Fe leaving with the top-gas dust, t")
    slag_t: float | None = Field(None, description="Model slag, t")
    slag_kg_thm: float | None = Field(None, description="Model slag rate on the model hot metal, kg/tHM")
    slag_cao_sio2: float | None = Field(None, description="Model slag CaO/SiO₂")
    slag_al2o3_pct: float | None = Field(None, description="Model slag Al₂O₃, %")
    slag_mgo_pct: float | None = Field(None, description="Model slag MgO, %")
    hm_fe_lab_pct: float | None = Field(None, description="Fe of the hot metal, tap analysis on the hour, %")
    lab_cao_sio2: float | None = Field(None, description="Slag CaO/SiO₂, tap analysis on the hour")
    lab_al2o3_pct: float | None = Field(None, description="Slag Al₂O₃, tap analysis on the hour, %")
    lab_mgo_pct: float | None = Field(None, description="Slag MgO, tap analysis on the hour, %")
    per_charge: PerCharge | None = None


class ChargeWindowSum(BaseModel):
    hours: int = Field(..., description="Hours closed in the window, count")
    charges: float = Field(..., description="Charges, count")
    hm_model_t: float = Field(..., description="Model hot metal, t")
    production_tag_t: float = Field(..., description="Production tag, t (the same hours)")
    gap_pct: float | None = Field(None, description="Model against tag, %")
    slag_kg_thm: float | None = Field(None, description="Slag rate on the model hot metal, kg/tHM")
    burden_fe_pct: float | None = Field(None, description="Fe of the ferrous burden, dry, %")


class ChargeBalanceView(BaseModel):
    """``GET /api/status/charge-balance``."""

    hours: list[ChargeHour] = Field(default_factory=list, description="Oldest first")
    latest: ChargeHour | None = Field(None, description="The newest closed hour")
    window: ChargeWindowSum | None = Field(None, description="Sums over the closed hours of the window")
    gap_flag_pct: float = Field(GAP_FLAG_PCT, description="Running 3-h model beyond this of the tag is flagged, %")
    basis: str = Field("", description="Slag conventions in force (page 9's)")
    data_end: str | None = Field(None, description="End of the newest hour of the charge record, IST")
    dataset_updated: datetime | None = Field(None, description="When the hourly dataset was written, UTC")
    read_at: datetime
    error: str | None = Field(None, description="Why the charge record could not be read")


def window_sum(rows: Sequence[Mapping[str, Any]]) -> ChargeWindowSum | None:
    ok = [r for r in rows if r.get("valid") and r.get("production_tag_t")]
    if not ok:
        return None
    hm = sum(r["hm_model_t"] for r in ok)
    tag = sum(r["production_tag_t"] for r in ok)
    slag = sum(r["slag_t"] for r in ok)
    fe = sum(r["fe_charged_t"] for r in ok)
    dry = sum(r["ferrous_dry_t"] for r in ok)
    return ChargeWindowSum(
        hours=len(ok),
        charges=sum(r["charges"] for r in ok),
        hm_model_t=hm,
        production_tag_t=tag,
        gap_pct=100.0 * (hm / tag - 1.0) if tag > 0 else None,
        slag_kg_thm=1000.0 * slag / hm if hm > 0 else None,
        burden_fe_pct=100.0 * fe / dry if dry > 0 else None,
    )


def view_of(rows: Sequence[Mapping[str, Any]], basis_note: str, **extra: Any) -> ChargeBalanceView:
    hours = [ChargeHour.model_validate(r) for r in rows]
    latest = next((h for h in reversed(hours) if h.valid), None)
    end = (pd.Timestamp(hours[-1].t) + pd.Timedelta(hours=1)).isoformat() if hours else None
    return ChargeBalanceView(
        hours=hours, latest=latest, window=window_sum(rows), basis=basis_note, data_end=end,
        read_at=datetime.now(UTC), **extra,
    )  # fmt: skip


def load_basis() -> Basis:
    import yaml

    from data.burden_engine.inputs import repo_path
    from services import operator_inputs

    bmo_cfg = (yaml.safe_load(Path(repo_path("src/config/setting_bmo.yml")).read_text(encoding="utf-8")) or {}).get(
        "bmo", {}
    )
    try:
        prefs = operator_inputs.load_current().inputs
    except Exception as exc:  # noqa: BLE001 - the configuration alone
        log.warning("charge balance: operator inputs not read (%s); setting_bmo.yml alone", exc)
        prefs = None
    return Basis.from_config(bmo_cfg, prefs)


@memo(ttl_seconds=300, max_entries=4)
def _view(hours: int, hourly_mtime_ns: int, inputs_token: str) -> ChargeBalanceView:
    from services import coke_energy as ce

    cfg = ce.config()
    keys = ce.data_keys(cfg, 0)
    try:
        fd = ce.CACHED_LOADERS.hourly(keys.hourly_path, keys.hourly_mtime_ns)
    except Exception as exc:  # noqa: BLE001
        return ChargeBalanceView(read_at=datetime.now(UTC), error=f"hourly dataset not read ({exc})")
    try:  # the laboratory's total moisture of coke and nut coke (the twin's frame); the dataset's moisture without
        fd = ce.hourly_frame(keys, ce.CACHED_LOADERS, fd)
    except Exception as exc:  # noqa: BLE001
        log.warning("charge balance: total moisture not read (%s); the dataset's moisture used", exc)
    basis = load_basis()
    updated = datetime.fromtimestamp(keys.hourly_mtime_ns / 1e9, tz=UTC) if keys.hourly_mtime_ns else None
    return view_of(balance_rows(fd, basis, hours), basis.note, dataset_updated=updated)


def read_view(hours: int = DEFAULT_HOURS) -> ChargeBalanceView:
    """The charge balance of the last ``hours`` hours (memoised on the dataset's write time and the operator
    inputs' version, 5 min at most)."""
    from services import coke_energy as ce
    from services import operator_inputs

    hours = max(1, min(int(hours), MAX_HOURS))
    try:
        mtime = ce.data_keys(ce.config(), 0).hourly_mtime_ns
    except Exception:  # noqa: BLE001
        mtime = 0
    try:
        token = operator_inputs.token()
    except Exception:  # noqa: BLE001
        token = ""
    return _view(hours, mtime, token)
