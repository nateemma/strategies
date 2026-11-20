"""059 T030 (SC-007): a toy input set and a toy label kind registered from outside the core run through propose and
skill on synthetic pairs without core edits; a past-reading label kind is refused by the label leak check."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.fld import design as DZ
from research.fld import future as FU
from research.fld import labels as L
from research.fld import propose as P
from research.fld import registry as G
from research.fld import runner as R
from research.fld import skill as S
from research.fld.tests.test_future import _frame

PAIRS = tuple(f"T{i}/USDT" for i in range(7))


@pytest.fixture
def toy(monkeypatch, tmp_path):
    frames = {p: _frame(10 + i, 9000) for i, p in enumerate(PAIRS)}
    d = frames[PAIRS[0]]["date"]
    folds = [{"fold_id": "a", "era": "early", "train_start": d.iloc[0], "test_start": d.iloc[4000], "test_end": d.iloc[5500]},
             {"fold_id": "b", "era": "late", "train_start": d.iloc[0], "test_start": d.iloc[7000], "test_end": d.iloc[8800]}]
    monkeypatch.setattr(R, "pairs", lambda: PAIRS)
    monkeypatch.setattr(R, "ohlcv", lambda pair: frames[pair])
    monkeypatch.setattr(R, "folds", lambda ids=None: folds)
    monkeypatch.setattr(R, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(R, "RESULTS", tmp_path / "results")
    tabs = FU.cross_sectional({p: pd.concat([FU.per_pair(f), FU.states(f).drop(columns="date")], axis=1)
                               for p, f in frames.items()})
    monkeypatch.setattr(DZ, "future", lambda pairs=None: tabs)
    G.register_input_set("toy_mom", builder=lambda pair, px: pd.DataFrame(
        {"date": px["date"], "mom4": np.log(px["close"]).diff(4), "mom16": np.log(px["close"]).diff(16)}),
        summary={"windows": (16, 64)})
    G.register_label_kind("toy_up", lambda F, h, **_: L._three(F[f"ret_{h}"].to_numpy() > 0, F[f"ret_{h}"].to_numpy() < 0,
                                                              np.isfinite(F[f"ret_{h}"].to_numpy())), "direction")
    G.register_label_kind("toy_past", lambda F, h, **_: L._three(F["bb_width"].to_numpy() > np.nanmedian(F["bb_width"]),
                                                                F["bb_width"].to_numpy() <= np.nanmedian(F["bb_width"]),
                                                                np.isfinite(F["bb_width"].to_numpy())), "direction")
    yield frames
    G.INPUT_SETS.pop("toy_mom", None)
    G.LABEL_KINDS.pop("toy_up", None)
    G.LABEL_KINDS.pop("toy_past", None)


def test_toy_set_and_label_run_end_to_end(toy):
    res, w = P.propose("toy_mom", partial=False)
    assert len(res["pairs"]) == 4 and set(res["pairs"][0]["eras"]) == {"early", "late"}
    lab = L.Label("toy_up_h8_all", "toy_up", 8)
    S.run("toy_mom", [lab], "early")
    out = R.RESULTS / "skill" / "early" / "toy_mom" / "toy_up_h8_all.json"
    import json

    r = json.loads(out.read_text())
    assert r["status"] == "ok" and set(r["learners"]) == {"linear", "tree"}
    assert np.isfinite(r["learners"]["tree"]["own_auc"]["value"])


def test_a_past_reading_label_kind_is_refused(toy):
    ok = L.leak_check(L.Label("toy_up_h8_all", "toy_up", 8), toy, PAIRS[0])
    bad = L.leak_check(L.Label("toy_past_h8_all", "toy_past", 8), toy, PAIRS[0])
    assert ok["pass"] and ok["changed"] > 0
    assert not bad["pass"]
