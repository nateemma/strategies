"""The table manifest (042 FR-027, US1 acceptance 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.rules_sandbox import manifest as M


def _df():
    return pd.DataFrame({"pair": ["B/USDT", "A/USDT", "A/USDT"], "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02"], utc=True),
                         "p_buy": [0.1, 0.2, np.nan], "enter_long": [0, 1, 0], "enter_tag": ["", "x", ""]})


def test_hash_ignores_row_order_and_the_parquet_writer(tmp_path):
    df = _df()
    a = tmp_path / "a.parquet"
    df.to_parquet(a, compression="snappy")
    b = tmp_path / "b.parquet"
    df.sample(frac=1, random_state=1).to_parquet(b, compression="gzip")
    assert a.read_bytes() != b.read_bytes()
    assert M.content_hash(pd.read_parquet(a)) == M.content_hash(pd.read_parquet(b))


def test_hash_sees_a_changed_value():
    d = _df()
    d.loc[0, "p_buy"] = 0.1000001
    assert M.content_hash(d) != M.content_hash(_df())


def test_changed_table_refused_naming_the_table_and_difference():
    e = M.entry_for(_df())
    d = _df()
    d.loc[0, "p_buy"] = 0.9
    with pytest.raises(M.TableMismatch, match=r"t\.parquet.*p_buy"):
        M.check_table("t.parquet", d, e)


def test_row_count_change_refused():
    with pytest.raises(M.TableMismatch, match="rows"):
        M.check_table("t.parquet", _df().iloc[:2], M.entry_for(_df()))


def test_missing_entry_refused(monkeypatch):
    monkeypatch.setattr(M, "load", dict)
    with pytest.raises(M.TableMismatch, match="no manifest entry"):
        M.check_table("t.parquet", _df())


def test_summaries_detect_drift_in_a_regenerated_table():
    e = M.entry_for(_df())
    assert M.check_summary("t", _df(), e) == []
    d = _df()
    d.loc[1, "p_buy"] = 0.3
    assert M.check_summary("t", d, e) == ["p_buy"]


def test_entry_records_provenance():
    e = M.entry_for(_df(), cls="NNNC_ARO_f00", seed=2, model_key="abc", timerange="x")
    assert (e["class"], e["seed"], e["model_key"], e["timerange"], e["rows"]) == ("NNNC_ARO_f00", 2, "abc", "x", 3)


def test_bear_names_map_to_classes():
    assert M._bear_class("wf_s2_f03_model") == ("MT2B_f03_s2", 2)
    assert M._bear_class("wf_f03_model") == ("MT2B_f03", 1)
    assert M._bear_class("2022_s3_f01_model") == ("Y22B_f00_s3", 3)
    assert M._bear_class("wf_e12_f03_model")[0] is None


def test_committed_manifest_covers_the_sources():
    m = M.load()
    assert m, "manifest.json is committed"
    assert m["research/nnnc_framework/signals/ARO_f00.parquet"]["model_key"]
    assert m["research/nnnc_framework/signals/MT2B_f00.parquet"]["model_key"]
