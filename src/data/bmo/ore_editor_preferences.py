"""Persistence helpers for BMO operator defaults.

The ``build_*`` functions turn the page's editors into the document of ``bmo_operator_inputs.yml``, the ``merge_*``
functions apply one section's save to a document (pure), the ``apply_*`` functions put saved values on fresh editors.
Since SV-3.1 the document is versioned in Neon (``services.operator_inputs``; page 9 saves through
``ui.bmo.operator_inputs`` with these merges); the ``save_*`` functions here write the YAML file itself, which stays
the seed of the first version and the fallback without the twin store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PERSISTED_NUMERIC_COLUMNS = (
    "price_rs_per_mt",
    "min_share_pct",
    "max_share_pct",
)

# An administrator's composition, saved through the API (services.operator_inputs.ORE_CHEMISTRY_FIELDS): page 9 shows
# it in its editor and keeps it when it saves its own rows, but never writes it from the editor (the editor shows the
# laboratory's values, which must not be frozen by a save).
ORE_CHEMISTRY_COLUMNS = (
    "fe_t_pct", "sio2_pct", "al2o3_pct", "cao_pct", "mgo_pct", "loi_pct", "moisture_pct", "p_pct", "tio2_pct",
    "mno_pct", "na2o_pct", "k2o_pct", "feo_pct",
)  # fmt: skip

PERSISTED_MODEL_INPUT_COLUMNS = (
    "target_slag_basicity_min",
    "target_slag_basicity_max",
    "target_slag_t_basicity_min",
    "target_slag_t_basicity_max",
    "target_slag_rate_kg_per_thm",
    "target_slag_al2o3_max_pct",
    "target_slag_mgo_min_pct",
    "target_slag_mgo_al2o3_ratio_min",
    # Charging plant. These move with skip-car condition and burden bulk density,
    # so the operator sets them rather than editing yml. Charging hours are always
    # 24 and nut-coke tonnage is derived from its rate, so neither is stored.
    "max_charges_per_hour",
    "charge_mass_mt",
)

# Flux price/stock/bounds are operator inputs (like ore price/bounds), so they persist
# across sessions. Chemistry and the optimizable flag stay driven by config.
PERSISTED_FLUX_COLUMNS = (
    "price_rs_per_mt",
    "stock_mt",
    "min_qty_mt",
    "max_qty_mt",
)

# Every editable Fuel Ash value is an operator input. Persist the complete row
# by stable fuel id so saved values remain aligned when config or recent-rate
# defaults are refreshed.
PERSISTED_FUEL_ASH_NUMERIC_COLUMNS = (
    "rate_kg_per_thm",
    "price_rs_per_mt",
    "moisture_pct",
    "vm_pct",
    "ash_pct",
    "sio2_pct",
    "al2o3_pct",
    "cao_pct",
    "mgo_pct",
    "fe2o3_pct",
    "mno_pct",
    "tio2_pct",
    "alkali_pct",
    "na2o_pct",
    "k2o_pct",
    "s_pct",
    "p_pct",
)

PERSISTED_FUEL_ASH_TEXT_COLUMNS = ("rate_basis", "mn_basis", "ti_basis")

FUEL_PRICE_IDS = ("coke", "nut_coke", "pci")

PERSISTED_DUST_NUMERIC_COLUMNS = (
    "wet_qty_mt",
    "quantity_kg_per_charge",
    "moisture_pct",
    "sio2_pct",
    "al2o3_pct",
    "cao_pct",
    "mgo_pct",
    "fe_pct",
    "mn_pct",
    "p_pct",
    "s_pct",
    "ti_pct",
    "zn_pct",
    "na2o_pct",
    "k2o_pct",
    "caf2_pct",
)

PERSISTED_DUST_TEXT_COLUMNS = ("rate_basis",)


def _float_or_none(value: Any) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_ore_editor_preferences(editor_df: pd.DataFrame) -> dict[str, Any]:
    """Build a compact, disk-safe preference payload from the ore editor."""

    if editor_df.empty or "ore_id" not in editor_df.columns:
        return {"ore_editor": {"selected_ore_ids": [], "rows": {}}}

    selected_ids: list[str] = []
    rows: dict[str, dict[str, float]] = {}
    for _, row in editor_df.iterrows():
        ore_id = str(row.get("ore_id", "")).strip()
        if not ore_id:
            continue
        if bool(row.get("selected", False)):
            selected_ids.append(ore_id)
        saved_row: dict[str, float] = {}
        for column in PERSISTED_NUMERIC_COLUMNS:
            if column not in row:
                continue
            value = _float_or_none(row.get(column))
            if value is not None:
                saved_row[column] = value
        rows[ore_id] = saved_row

    return {"ore_editor": {"selected_ore_ids": selected_ids, "rows": rows}}


# Slag-side pig-iron chemistry. Held at the operating point rather than tracking
# the latest cast, so it is an operator setting that must survive a session.
PERSISTED_HM_CHEMISTRY_COLUMNS = (
    "carbon_pct",
    "silicon_pct",
    "sulphur_pct",
    "other_pct",
)


def build_hm_chemistry_preferences(values: dict[str, Any]) -> dict[str, Any]:
    """Build a preference payload for the held slag-side HM chemistry."""

    saved: dict[str, float] = {}
    for key in PERSISTED_HM_CHEMISTRY_COLUMNS:
        value = _float_or_none(values.get(key))
        if value is not None:
            saved[key] = value
    return {"hot_metal_chemistry": saved}


def apply_hm_chemistry_preferences(
    defaults: dict[str, Any], preferences: dict[str, Any]
) -> dict[str, Any]:
    """Overlay saved slag-side HM chemistry onto the yml ``slag_balance`` block.

    Only the four PI-chemistry keys are overlaid; every other slag_balance
    setting (recovery, gas loss, conversion factors) stays config-driven.
    """

    out = dict(defaults)
    saved = preferences.get("hot_metal_chemistry", {}) if preferences else {}
    for key in PERSISTED_HM_CHEMISTRY_COLUMNS:
        if key in saved:
            value = _float_or_none(saved.get(key))
            if value is not None:
                out[key] = value
    return out


def save_hm_chemistry_preferences(path: str | Path, values: dict[str, Any]) -> Path:
    """Persist the held slag-side HM chemistry and return the written path."""

    return write_preferences_yaml(path, merge_hm_chemistry(load_ore_editor_preferences(Path(path)), values))


def build_model_input_preferences(values: dict[str, Any]) -> dict[str, Any]:
    """Build a compact preference payload for BMO model inputs."""

    saved: dict[str, float] = {}
    for key in PERSISTED_MODEL_INPUT_COLUMNS:
        value = _float_or_none(values.get(key))
        if value is not None:
            saved[key] = value
    return {"model_inputs": saved}


def apply_model_input_preferences(
    defaults: dict[str, float], preferences: dict[str, Any]
) -> dict[str, float]:
    """Apply saved model input preferences over computed/default values."""

    out = dict(defaults)
    saved = preferences.get("model_inputs", {}) if preferences else {}
    for key in PERSISTED_MODEL_INPUT_COLUMNS:
        if key in saved:
            value = _float_or_none(saved.get(key))
            if value is not None:
                out[key] = value
    return out


def apply_ore_editor_preferences(
    editor_df: pd.DataFrame, preferences: dict[str, Any]
) -> pd.DataFrame:
    """Apply saved ore editor preferences to a freshly built editor frame."""

    if editor_df.empty or "ore_id" not in editor_df.columns:
        return editor_df

    ore_editor = preferences.get("ore_editor", {}) if preferences else {}
    saved_rows = ore_editor.get("rows", {}) or {}
    selected_ids = {str(ore_id) for ore_id in ore_editor.get("selected_ore_ids", [])}
    out = editor_df.copy()

    if selected_ids and "selected" in out.columns:
        out["selected"] = out["ore_id"].astype(str).isin(selected_ids)

    for index, row in out.iterrows():
        ore_id = str(row.get("ore_id", "")).strip()
        saved = saved_rows.get(ore_id, {}) or {}
        for column in (*PERSISTED_NUMERIC_COLUMNS, *ORE_CHEMISTRY_COLUMNS):
            if column in out.columns and column in saved:
                value = _float_or_none(saved[column])
                if value is not None:
                    out.at[index, column] = value
    return out


def build_flux_preferences(flux_df: pd.DataFrame) -> dict[str, Any]:
    """Build a compact preference payload of flux price/stock keyed by flux id."""

    if flux_df.empty or "flux_id" not in flux_df.columns:
        return {"flux_editor": {"rows": {}}}

    rows: dict[str, dict[str, float]] = {}
    for _, row in flux_df.iterrows():
        flux_id = str(row.get("flux_id", "")).strip()
        if not flux_id:
            continue
        saved_row: dict[str, float] = {}
        for column in PERSISTED_FLUX_COLUMNS:
            if column not in row:
                continue
            value = _float_or_none(row.get(column))
            if value is not None:
                saved_row[column] = value
        rows[flux_id] = saved_row
    return {"flux_editor": {"rows": rows}}


def apply_flux_preferences(
    flux_df: pd.DataFrame, preferences: dict[str, Any]
) -> pd.DataFrame:
    """Apply saved flux price/stock over a freshly built flux editor frame."""

    if flux_df.empty or "flux_id" not in flux_df.columns:
        return flux_df

    saved_rows = (preferences.get("flux_editor", {}) if preferences else {}).get(
        "rows", {}
    ) or {}
    out = flux_df.copy()
    for index, row in out.iterrows():
        flux_id = str(row.get("flux_id", "")).strip()
        saved = saved_rows.get(flux_id, {}) or {}
        for column in PERSISTED_FLUX_COLUMNS:
            if column in out.columns and column in saved:
                value = _float_or_none(saved[column])
                if value is not None:
                    out.at[index, column] = value
    return out


def build_fuel_ash_preferences(editor_df: pd.DataFrame) -> dict[str, Any]:
    """Build persisted Fuel Ash rows keyed by stable fuel id."""

    if editor_df.empty or "fuel_id" not in editor_df.columns:
        return {"fuel_ash_editor": {"rows": {}}}

    rows: dict[str, dict[str, Any]] = {}
    for _, row in editor_df.iterrows():
        fuel_id = str(row.get("fuel_id", "")).strip()
        if not fuel_id:
            continue
        saved_row: dict[str, Any] = {"enabled": bool(row.get("enabled", True))}
        for column in PERSISTED_FUEL_ASH_NUMERIC_COLUMNS:
            if column not in row:
                continue
            value = _float_or_none(row.get(column))
            if value is not None:
                saved_row[column] = value
        for column in PERSISTED_FUEL_ASH_TEXT_COLUMNS:
            if column in row and str(row.get(column, "")).strip():
                saved_row[column] = str(row[column]).strip().lower()
        saved_row["chemistry_source"] = "manual"
        rows[fuel_id] = saved_row
    return {"fuel_ash_editor": {"rows": rows}}


def apply_fuel_ash_preferences(
    fuel_ash_df: pd.DataFrame, preferences: dict[str, Any]
) -> pd.DataFrame:
    """Apply saved Fuel Ash inputs over freshly built configuration rows."""

    if fuel_ash_df.empty or "fuel_id" not in fuel_ash_df.columns:
        return fuel_ash_df

    saved_rows = (preferences.get("fuel_ash_editor", {}) if preferences else {}).get(
        "rows", {}
    ) or {}
    out = fuel_ash_df.copy()
    for index, row in out.iterrows():
        fuel_id = str(row.get("fuel_id", "")).strip()
        saved = saved_rows.get(fuel_id, {}) or {}
        if "enabled" in saved and "enabled" in out.columns:
            out.at[index, "enabled"] = bool(saved["enabled"])
        for column in PERSISTED_FUEL_ASH_NUMERIC_COLUMNS:
            if column in out.columns and column in saved:
                value = _float_or_none(saved[column])
                if value is not None:
                    out.at[index, column] = value
        for column in PERSISTED_FUEL_ASH_TEXT_COLUMNS:
            if column in out.columns and column in saved:
                out.at[index, column] = str(saved[column])
        if "chemistry_source" in out.columns and "chemistry_source" in saved:
            out.at[index, "chemistry_source"] = str(saved["chemistry_source"])
    return out


def build_fuel_price_preferences(editor_df: pd.DataFrame) -> dict[str, Any]:
    """Build a price-only Fuel Ash preference payload."""

    if editor_df.empty or "fuel_id" not in editor_df.columns:
        return {"fuel_ash_editor": {"rows": {}}}

    rows: dict[str, dict[str, float]] = {}
    for _, row in editor_df.iterrows():
        fuel_id = str(row.get("fuel_id", "")).strip().lower()
        if fuel_id not in FUEL_PRICE_IDS:
            continue
        price = _float_or_none(row.get("price_rs_per_mt"))
        if price is not None:
            rows[fuel_id] = {"price_rs_per_mt": max(0.0, price)}
    return {"fuel_ash_editor": {"rows": rows}}


def build_dust_preferences(editor_df: pd.DataFrame) -> dict[str, Any]:
    """Build persisted BF Gas Dust rows keyed by stable dust id."""

    if editor_df.empty or "dust_id" not in editor_df.columns:
        return {"dust_editor": {"rows": {}}}

    rows: dict[str, dict[str, Any]] = {}
    for _, row in editor_df.iterrows():
        dust_id = str(row.get("dust_id", "")).strip()
        if not dust_id:
            continue
        saved_row: dict[str, Any] = {"enabled": bool(row.get("enabled", True))}
        for column in PERSISTED_DUST_NUMERIC_COLUMNS:
            if column not in row:
                continue
            value = _float_or_none(row.get(column))
            if value is not None:
                saved_row[column] = value
        for column in PERSISTED_DUST_TEXT_COLUMNS:
            if column in row and str(row.get(column, "")).strip():
                saved_row[column] = str(row[column]).strip().lower()
        saved_row["source"] = "manual"
        rows[dust_id] = saved_row
    return {"dust_editor": {"rows": rows}}


def apply_dust_preferences(
    dust_df: pd.DataFrame, preferences: dict[str, Any]
) -> pd.DataFrame:
    """Apply saved BF Gas Dust inputs over fresh configuration rows."""

    if dust_df.empty or "dust_id" not in dust_df.columns:
        return dust_df

    saved_rows = (preferences.get("dust_editor", {}) if preferences else {}).get(
        "rows", {}
    ) or {}
    out = dust_df.copy()
    for index, row in out.iterrows():
        dust_id = str(row.get("dust_id", "")).strip()
        saved = saved_rows.get(dust_id, {}) or {}
        if "enabled" in saved and "enabled" in out.columns:
            out.at[index, "enabled"] = bool(saved["enabled"])
        for column in PERSISTED_DUST_NUMERIC_COLUMNS:
            if column in out.columns and column in saved:
                value = _float_or_none(saved[column])
                if value is not None:
                    out.at[index, column] = value
        for column in PERSISTED_DUST_TEXT_COLUMNS:
            if column in out.columns and column in saved:
                out.at[index, column] = str(saved[column])
        if "source" in out.columns and "source" in saved:
            out.at[index, "source"] = str(saved["source"])
    return out


def merge_ore_editor(payload: dict[str, Any], editor_df: pd.DataFrame) -> dict[str, Any]:
    """``payload`` with the ore editor's selection, prices and share bounds (the section is replaced); an
    administrator's saved composition of a row and a stock entered on the optimiser page are kept."""

    out = dict(payload)
    before = dict((dict(out.get("ore_editor") or {})).get("rows") or {})
    section = build_ore_editor_preferences(editor_df)
    for ore_id, row in section["ore_editor"]["rows"].items():
        old = dict(before.get(ore_id) or {})
        kept = {k: old[k] for k in (*ORE_CHEMISTRY_COLUMNS, "chemistry_source", "stock_mt", "stock_at") if k in old}
        if kept:
            row.update(kept)
    out.update(section)
    return out


def merge_flux(payload: dict[str, Any], flux_df: pd.DataFrame) -> dict[str, Any]:
    """``payload`` with the flux prices, stock and quantity bounds (the section is replaced)."""

    out = dict(payload)
    out.update(build_flux_preferences(flux_df))
    return out


def merge_fuel_ash(payload: dict[str, Any], fuel_ash_df: pd.DataFrame) -> dict[str, Any]:
    """``payload`` with every editable Fuel Ash value (the section is replaced)."""

    out = dict(payload)
    out.update(build_fuel_ash_preferences(fuel_ash_df))
    return out


def merge_fuel_prices(payload: dict[str, Any], fuel_ash_df: pd.DataFrame) -> dict[str, Any]:
    """``payload`` with the fuel prices only; saved rates and chemistry are kept."""

    out = dict(payload)
    fuel_section = dict(out.get("fuel_ash_editor") or {})
    saved_rows = {k: dict(v or {}) for k, v in (fuel_section.get("rows") or {}).items()}
    price_rows = build_fuel_price_preferences(fuel_ash_df)["fuel_ash_editor"]["rows"]
    for fuel_id, price_values in price_rows.items():
        saved_rows.setdefault(fuel_id, {}).update(price_values)
    fuel_section["rows"] = saved_rows
    out["fuel_ash_editor"] = fuel_section
    return out


def merge_dust(payload: dict[str, Any], dust_df: pd.DataFrame) -> dict[str, Any]:
    """``payload`` with every editable BF Gas Dust value (the section is replaced)."""

    out = dict(payload)
    out.update(build_dust_preferences(dust_df))
    return out


def drop_dust(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` without saved dust rows: the page goes back to the DPR and the dust analyses."""

    return {k: v for k, v in payload.items() if k != "dust_editor"}


def merge_model_inputs(payload: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the slag targets and charging limits (the section is replaced)."""

    out = dict(payload)
    out.update(build_model_input_preferences(values))
    return out


def merge_hm_chemistry(payload: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the held slag-side hot-metal chemistry (the section is replaced)."""

    out = dict(payload)
    out.update(build_hm_chemistry_preferences(values))
    return out


def write_preferences_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write the operator-inputs document to the YAML file and return its path."""

    pref_path = Path(path)
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pref_path, "w", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(payload, file, sort_keys=False)
    return pref_path


def load_ore_editor_preferences(path: str | Path) -> dict[str, Any]:
    """Load saved BMO ore editor preferences, returning empty prefs if absent."""

    pref_path = Path(path)
    if not pref_path.exists():
        return {}
    with open(pref_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def save_ore_editor_preferences(path: str | Path, editor_df: pd.DataFrame) -> Path:
    """Persist BMO ore editor preferences and return the written path."""

    return write_preferences_yaml(path, merge_ore_editor(load_ore_editor_preferences(Path(path)), editor_df))


def save_flux_preferences(path: str | Path, flux_df: pd.DataFrame) -> Path:
    """Persist flux price/stock preferences and return the written path."""

    return write_preferences_yaml(path, merge_flux(load_ore_editor_preferences(Path(path)), flux_df))


def save_fuel_ash_preferences(path: str | Path, fuel_ash_df: pd.DataFrame) -> Path:
    """Persist all editable Fuel Ash inputs and return the written path."""

    return write_preferences_yaml(path, merge_fuel_ash(load_ore_editor_preferences(Path(path)), fuel_ash_df))


def save_fuel_price_preferences(path: str | Path, fuel_ash_df: pd.DataFrame) -> Path:
    """Persist only fuel prices, preserving saved rates and chemistry."""

    return write_preferences_yaml(path, merge_fuel_prices(load_ore_editor_preferences(Path(path)), fuel_ash_df))


def save_dust_preferences(path: str | Path, dust_df: pd.DataFrame) -> Path:
    """Persist all editable BF Gas Dust inputs and return the written path."""

    return write_preferences_yaml(path, merge_dust(load_ore_editor_preferences(Path(path)), dust_df))


def clear_dust_preferences(path: str | Path) -> Path:
    """Drop the saved dust rows so the page goes back to the DPR and the dust analyses."""

    pref_path = Path(path)
    payload = load_ore_editor_preferences(pref_path)
    if "dust_editor" in payload:
        write_preferences_yaml(pref_path, drop_dust(payload))
    return pref_path


def saved_dust_ids(preferences: dict[str, Any] | None) -> list[str]:
    """Dust ids with saved operator values (these override the DPR on the page)."""

    rows = ((preferences or {}).get("dust_editor", {}) or {}).get("rows", {}) or {}
    return [str(k) for k in rows]


def save_model_input_preferences(path: str | Path, values: dict[str, Any]) -> Path:
    """Persist BMO model input preferences and return the written path."""

    return write_preferences_yaml(path, merge_model_inputs(load_ore_editor_preferences(Path(path)), values))
