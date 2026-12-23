"""Ore stock entered by an administrator, laid over the plant's stock table.

An entry is an ore row of the operator inputs (``ore_editor.rows[ore id]``): ``stock_mt`` (wet t) and ``stock_at``
(UTC, ISO 8601, stamped by ``services.operator_inputs.write`` when the stock changes). It stands for the yard's stock
until ``offline_feed.raw_material_stock`` has a reading of the material newer than the entry (user decision
22 Dec 2026: the stock feed can stop for days, and the optimisers would then see no stock at all; 23 Dec 2026: an
administrator's entry only, refused for other roles by ``services.operator_inputs.write``). An entry without a time is
used only for a material without a reading in the look-back.

``lay_over`` is applied wherever the stock is read: ``EvonithBmoContextProvider.get_stock_snapshot`` (page 9, the
optimiser yard) and ``services.live_inputs.stock_read`` (the live-inputs panel and the shared provider), so every
reader sees one stock.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

#: ``source`` of a material row whose stock is an operator's entry.
OPERATOR_SOURCE = "operator_entry"
#: Sources that are a reading of the stock table (with its time).
TABLE_SOURCES = ("offline_db", "offline_db_null_as_zero")


def _aware(value: Any) -> datetime | None:
    """``value`` (ISO text or datetime) as an aware UTC time; None when empty or not a time."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        when = value
    else:
        try:
            when = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)


def entries(doc: Mapping[str, Any] | None) -> dict[str, tuple[float, datetime | None]]:
    """The stock entries of the operator inputs: ``{ore id: (wet t, entry time or None)}``."""
    rows = ((doc or {}).get("ore_editor") or {}).get("rows") or {}
    out: dict[str, tuple[float, datetime | None]] = {}
    for ore_id, row in dict(rows).items():
        if not isinstance(row, Mapping) or row.get("stock_mt") is None:
            continue
        try:
            value = max(0.0, float(row["stock_mt"]))
        except (TypeError, ValueError):
            continue
        out[str(ore_id)] = (value, _aware(row.get("stock_at")))
    return out


def _entry_wins(row: Mapping[str, Any], entered_at: datetime | None) -> bool:
    reading_at = _aware(row.get("timestamp")) if row.get("source") in TABLE_SOURCES else None
    if reading_at is None:
        return True  # no reading of the material in the look-back
    return entered_at is not None and entered_at > reading_at


def lay_over(
    stock_map: Mapping[str, float],
    warnings: list[str] | tuple[str, ...],
    diagnostics: Mapping[str, Any],
    doc: Mapping[str, Any] | None,
) -> tuple[dict[str, float], list[str], dict[str, Any]]:
    """The stock read (``stock_map``, ``warnings``, the provider's ``diagnostics`` with ``material_rows``) with the
    operator's entries in place of the table's values where the entry is newer. Inputs are not changed."""
    found = entries(doc)
    out_map = {str(k): float(v) for k, v in dict(stock_map).items()}
    out_warnings = list(warnings)
    out_diag = copy.deepcopy(dict(diagnostics or {}))
    if not found:
        return out_map, out_warnings, out_diag
    used = 0
    rows = []
    for row in out_diag.get("material_rows") or []:
        row = dict(row)
        ore_id = str(row.get("ore_id", ""))
        if ore_id in found and _entry_wins(row, found[ore_id][1]):
            value, entered_at = found[ore_id]
            row.update(
                stock_mt=value,
                source=OPERATOR_SOURCE,
                timestamp=entered_at.isoformat() if entered_at else "",
            )
            out_map[ore_id] = value
            used += 1
        rows.append(row)
    out_diag["material_rows"] = rows
    out_diag["operator_entry_count"] = used
    if used:
        out_warnings.append(
            f"Stock entered on the optimiser page is used for {used} material(s) (no newer reading in the stock table)."
        )
    out_diag["warnings"] = list(out_warnings)
    return out_map, out_warnings, out_diag
