"""Cache refusals (042 FR-002, FR-004, FR-032; US1 acceptance 2 and 3)."""
from __future__ import annotations

import pandas as pd
import pytest

from research.rules_sandbox import cache as C
from research.rules_sandbox import manifest as M


def _table(end="2023-01-03"):
    d = pd.date_range("2023-01-01", end, freq="1D", tz="UTC")
    return pd.DataFrame({"pair": "A/USDT", "date": d, "p_buy": 0.5})


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """A table on disk with its manifest entry, served by id."""
    monkeypatch.setattr(C, "_checked", {})

    def put(df, key="k1", name="t.parquet"):
        p = tmp_path / name
        df.to_parquet(p)
        m = {str(p): M.entry_for(df, model_key=key, note=None if key else "no key")}
        monkeypatch.setattr(M, "load", lambda: m)
        return p, m
    return put


def test_serves_a_table_with_utc_dates(stored):
    p, _ = stored(_table())
    t = C.load_table("ARO", "f00", 1, path=p)
    assert str(t["date"].dt.tz) == "UTC"


def test_changed_table_refused(stored):
    p, m = stored(_table())
    _table().assign(p_buy=0.6).to_parquet(p)
    with pytest.raises(C.CacheRefused, match="content differs"):
        C.load_table("ARO", "f00", 1, path=p)


def test_no_manifest_entry_refused(stored, tmp_path):
    p, _ = stored(_table())
    other = tmp_path / "other.parquet"
    _table().to_parquet(other)
    with pytest.raises(C.CacheRefused, match="no manifest entry"):
        C.load_table("ARO", "f00", 1, path=other)


def test_differing_model_key_refused(stored):
    p, _ = stored(_table(), key="k1")
    with pytest.raises(C.CacheRefused, match="differs from the book"):
        C.load_table("ARO", "f00", 1, expected_key="k2", path=p)


def test_null_model_key_refused(stored):
    p, _ = stored(_table(), key=None)
    with pytest.raises(C.CacheRefused, match="null model key"):
        C.load_table("ARO", "f00", 1, path=p)


def test_window_past_the_last_fold_refused(stored):
    p, _ = stored(_table(end="2026-09-08").iloc[-3:])
    with pytest.raises(C.CacheRefused, match="forward window"):
        C.load_table("ARO", "f14", 1, path=p)


def test_missing_fold_is_refused_never_substituted(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "path_for", lambda *a, **k: tmp_path / "absent.parquet")
    with pytest.raises(C.CacheRefused, match="never substituted"):
        C.load_table("ARO", "f07", 1)


def test_table_paths_are_per_fold_and_seed():
    assert C.path_for("ARO", "f03", 1).name == "ARO_f03.parquet"
    assert C.path_for("ARO", "f03", 2).name == "ARO_s2_f03.parquet"
    assert C.path_for("MT2B", "f03", 2).name == "wf_s2_f03_model.parquet"
    assert C.path_for("Y22B", "f01", 1).name == "2022_f01_model.parquet"
    assert C.path_for("MT2B", "f03", 1, "startup").name == "MT2B_s1_f03_startup.parquet"


@pytest.mark.skipif(not C.path_for("ARO", "f00", 1, "tail").is_file(), reason="validation tail not generated on this machine")
def test_validation_tail_ends_before_the_test_window():
    t = pd.read_parquet(C.path_for("ARO", "f00", 1, "tail"))
    assert pd.to_datetime(t["date"], utc=True).max() < pd.Timestamp("2023-01-01", tz="UTC")
    assert M.load()[M.table_id(C.path_for("ARO", "f00", 1, "tail"))]["window"] == "tail"
