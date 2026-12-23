"""Ore stock entered on the optimiser page (user decision 22 Dec 2026; an administrator's entry only, 23 Dec 2026):
the save stamps the time of the entry, the entry stands for the yard's stock until the stock table has a newer
reading, and every reader (page 9's provider, the live-inputs panel, the optimiser yard) sees it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from data.bmo import context_provider as context_module
from data.bmo import operator_stock
from data.bmo.context_provider import EvonithBmoContextProvider
from data.twin.repositories import Actor
from services import live_inputs as li
from services import operator_inputs as svc
from tests.test_bmo_context_provider import _write_bmo_files
from tests.test_services_live_inputs import FakeProvider, install_fakes, reset_caches
from tests.test_services_operator_inputs import SV1, sqlite_store

T0 = datetime(2026, 12, 22, 10, 30, tzinfo=UTC)  # 16:00 IST
ADM = Actor("adm1", "admin", "10.0.0.8")


def doc_with(**rows: dict) -> dict:
    return {"ore_editor": {"selected_ore_ids": [], "rows": rows}}


def table_rows() -> list[dict]:
    return [
        {"ore_id": "geomin_clo", "stock_mt": 0.0, "source": "offline_db_missing_as_zero", "timestamp": ""},
        {"ore_id": "lloyds_clo", "stock_mt": 640.0, "source": "offline_db", "timestamp": "2026-12-13T03:00:00+00:00"},
        {"ore_id": "nmdc_rom", "stock_mt": 900.0, "source": "offline_db", "timestamp": "2026-12-23T03:00:00+00:00"},
        {"ore_id": "sinter_sp_02", "stock_mt": 3800.0, "source": "sinter_fallback", "timestamp": ""},
    ]


def test_an_entry_stands_until_the_table_has_a_newer_reading() -> None:
    entered = "2026-12-22T10:30:00+00:00"
    doc = doc_with(
        geomin_clo={"stock_mt": 4200.0, "stock_at": entered},  # no reading: the entry
        lloyds_clo={"stock_mt": 6700.0, "stock_at": entered},  # reading of 13 Dec: the entry is newer
        nmdc_rom={"stock_mt": 8300.0, "stock_at": entered},  # reading of 23 Dec: the table is newer
        sinter_sp_02={"stock_mt": 9000.0},  # no time and no reading: the entry
    )
    rows = table_rows()
    stock_map = {r["ore_id"]: r["stock_mt"] for r in rows}
    out_map, warnings, diag = operator_stock.lay_over(stock_map, ["read"], {"material_rows": rows}, doc)

    assert out_map == {"geomin_clo": 4200.0, "lloyds_clo": 6700.0, "nmdc_rom": 900.0, "sinter_sp_02": 9000.0}
    sources = {r["ore_id"]: (r["source"], r["timestamp"]) for r in diag["material_rows"]}
    assert sources["lloyds_clo"] == ("operator_entry", entered)
    assert sources["nmdc_rom"] == ("offline_db", "2026-12-23T03:00:00+00:00")
    assert sources["sinter_sp_02"] == ("operator_entry", "")
    assert diag["operator_entry_count"] == 3
    assert warnings[0] == "read" and "3 material(s)" in warnings[1]
    assert rows[1]["stock_mt"] == 640.0  # the inputs are not changed


def test_an_entry_without_a_time_does_not_replace_a_reading() -> None:
    rows = table_rows()
    out_map, warnings, diag = operator_stock.lay_over(
        {"lloyds_clo": 640.0}, [], {"material_rows": rows}, doc_with(lloyds_clo={"stock_mt": 6700.0})
    )
    assert out_map["lloyds_clo"] == 640.0 and not warnings and diag["operator_entry_count"] == 0


def test_without_entries_the_read_is_returned_as_it_is() -> None:
    rows = table_rows()
    out_map, warnings, diag = operator_stock.lay_over({"a": 1.0}, ["w"], {"material_rows": rows}, {})
    assert (out_map, warnings, diag["material_rows"]) == ({"a": 1.0}, ["w"], rows)
    assert "operator_entry_count" not in diag


# ------------------------------------------------------------------------------------------------------ the save
@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "_modified", lambda _path: T0 - timedelta(days=3))
    svc.invalidate()
    twin = sqlite_store(tmp_path / "twin.db")
    yield twin
    svc.invalidate()
    twin.dispose()


def set_row(ore: str, **values):
    def change(doc: dict) -> dict:
        row = doc.setdefault("ore_editor", {}).setdefault("rows", {}).setdefault(ore, {})
        for key, value in values.items():
            if value is None:
                row.pop(key, None)
            else:
                row[key] = value
        return doc

    return change


def row_of(store, ore: str = "lloyds_clo") -> dict:
    return svc.load_current(store).inputs["ore_editor"]["rows"][ore]


def test_the_save_stamps_the_time_of_a_new_or_changed_stock(store) -> None:
    svc.write(set_row("lloyds_clo", stock_mt=6700.0), actor=ADM, store=store, at=T0)
    assert row_of(store)["stock_at"] == "2026-12-22T10:30:00+00:00"

    later = T0 + timedelta(hours=2)
    svc.write(set_row("lloyds_clo", price_rs_per_mt=9100.0), actor=SV1, store=store, at=later)
    assert row_of(store)["stock_at"] == "2026-12-22T10:30:00+00:00"  # same stock: the entry keeps its time

    svc.write(set_row("lloyds_clo", stock_mt=6500.0, stock_at="2020-01-01T00:00:00+00:00"), actor=ADM, store=store,
              at=later)  # fmt: skip
    assert (row_of(store)["stock_mt"], row_of(store)["stock_at"]) == (6500.0, "2026-12-22T12:30:00+00:00")

    svc.write(set_row("lloyds_clo", stock_mt=None), actor=ADM, store=store, at=later)
    assert "stock_mt" not in row_of(store) and "stock_at" not in row_of(store)


def test_only_an_administrator_changes_an_ore_stock_or_composition(store) -> None:
    """User decisions 12 Nov and 23 Dec 2026, against the version in force: a supervisor's save that sends an
    entered stock or a composition back unchanged (the SPA sends the whole ore section) is a price change."""
    svc.write(set_row("lloyds_clo", stock_mt=6700.0, fe_t_pct=63.1), actor=ADM, store=store, at=T0)
    version = svc.load_current(store).version
    for change, refused in [
        (set_row("lloyds_clo", stock_mt=7000.0), "an ore's stock (lloyds_clo)"),
        (set_row("lloyds_clo", stock_mt=None), "an ore's stock (lloyds_clo)"),  # removing the entry is a change
        (set_row("geomin_clo", stock_mt=4200.0), "an ore's stock (geomin_clo)"),
        (set_row("geomin_clo", sio2_pct=4.0), "an ore's composition (geomin_clo)"),
    ]:
        with pytest.raises(svc.AdminOnly, match=refused.replace("(", r"\(").replace(")", r"\)")):
            svc.write(change, actor=SV1, store=store, at=T0)
    assert svc.load_current(store).version == version  # nothing of the refused saves was stored

    svc.write(set_row("lloyds_clo", price_rs_per_mt=9100.0, stock_mt=6700.0, fe_t_pct=63.1), actor=SV1, store=store,
              at=T0 + timedelta(hours=1))  # fmt: skip
    row = row_of(store)
    assert (row["price_rs_per_mt"], row["stock_mt"], row["fe_t_pct"]) == (9100.0, 6700.0, 63.1)
    assert svc.admin_only_changes({}, {}) == ([], [])
    assert svc.admin_only_changes(doc_with(a={"stock_mt": 5.0}), doc_with(a={"stock_mt": 5})) == ([], [])


def test_a_negative_stock_is_refused() -> None:
    with pytest.raises(svc.InvalidInputs, match="stock_mt"):
        svc.check({"ore_editor": {"rows": {"lloyds_clo": {"stock_mt": -5.0}}}})


# ------------------------------------------------------------------------------------------------------ readers
def test_the_provider_lays_the_entry_over_the_table(tmp_path, monkeypatch) -> None:
    settings_path, mapping_path = _write_bmo_files(tmp_path)
    monkeypatch.setattr(
        context_module,
        "_fetch_offline_data",
        lambda **_kwargs: pd.DataFrame(
            {"date_time": pd.to_datetime(["2026-12-13T03:00:00Z"]), "material_code": ["ore_1"], "stock_mt": [456.0]}
        ).set_index("date_time"),
    )
    provider = EvonithBmoContextProvider(setting_path=str(settings_path), mapping_path=str(mapping_path))
    entered = doc_with(ore1={"stock_mt": 5000.0, "stock_at": "2026-12-22T10:30:00+00:00"})
    monkeypatch.setattr(provider, "get_operator_inputs", lambda at=None: SimpleNamespace(inputs=entered))

    stock_map, warnings = provider.get_stock_snapshot()

    assert stock_map["ore1"] == 5000.0
    assert any("entered on the optimiser page" in w for w in warnings)
    rows = {r["ore_id"]: r for r in provider.get_data_diagnostics()["stock"]["material_rows"]}
    assert rows["ore1"]["source"] == "operator_entry"
    assert provider.read_stock_table()[0]["ore1"] == 456.0  # the table's own read is unchanged


@pytest.fixture()
def shared_reads(monkeypatch):
    install_fakes(monkeypatch)  # the stock table's readings are of Oct 2026
    yield
    reset_caches()
    li._shared_provider_class.cache_clear()  # built here on the real provider: not for the next file's stand-ins


def test_the_live_inputs_panel_shows_the_entry(shared_reads, monkeypatch) -> None:
    entered = doc_with(
        lloyds_clo={"stock_mt": 6700.0, "stock_at": "2026-12-22T10:30:00+00:00"},
        geomin_clo={"stock_mt": 4200.0, "stock_at": "2026-12-22T10:30:00+00:00"},
    )
    monkeypatch.setattr(
        li, "operator_inputs_read", lambda *a, **k: SimpleNamespace(record=SimpleNamespace(inputs=entered))
    )

    group = li.stock()

    materials = {m.id: m for m in group.materials}
    assert (materials["lloyds_clo"].stock_t, materials["lloyds_clo"].source) == (6700.0, "operator_entry")
    assert materials["geomin_clo"].stock_t == 4200.0
    assert materials["nmdc_donimalai"].source == "offline_db"  # no entry: the table
    assert group.total_t == 1250.0 + 6700.0 + 4200.0
    assert li.provider().get_stock_snapshot()[0]["lloyds_clo"] == 6700.0  # page 9's rows and the yard
    assert FakeProvider.calls["stock"] == 1  # one table read for every reader
