"""058 T017: a synthetic harness cell end to end — train (tiny MLP, 2 folds), predict, and the 057 card through the
`flh` adapter (replay from saved weights, windowed baselines, eras from default_eras). No freqtrade, no real data.
The planted label is learnable from the inputs, so own-AUC must be high and the null at chance."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

PAIRS = ["P0/USDT", "P1/USDT", "P2/USDT"]


def _frame(pair: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(pair[1]) + 5)
    d = pd.date_range("2022-12-01", "2025-03-25", freq="15min", tz="UTC")
    n = len(d)
    s = rng.normal(size=n)
    r = 0.002 * np.r_[0, s[:-1]] + rng.normal(0, 0.002, n)                # the input at t moves the next bar
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    f = pd.DataFrame({"date": d, "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
                      "volume": 1.0, "a": s, "b": rng.normal(size=n)})
    y = np.where(s > 0, 2, 0)                                               # BUY iff the input says up
    y[-1] = -1
    return f, pd.DataFrame({"date": d, "y": y, "rf": True})


@pytest.mark.slow
def test_synthetic_cell_card(tmp_path, monkeypatch):
    from research.flh import cells as C
    from research.flh import inputs as I
    from research.flh import recipe as R
    from research.flh import runner as RU
    from research.model_check import pipeline as P

    frames = {p: _frame(p) for p in PAIRS}
    monkeypatch.setattr(I, "load_inputs", lambda name, pair: (frames[pair][0], ["a", "b"]))
    monkeypatch.setattr(I, "load_labels", lambda name, pair: frames[pair][1])
    monkeypatch.setattr(C, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(C.Cell, "hash", lambda self: "synthcell001")
    monkeypatch.setattr(P, "require_heavy_ok", lambda path: None)
    R.RECIPES["test"] = replace(R.PRODUCTION, name="test", max_epochs=2, patience=2, lr=3e-3, batch_size=4096,
                                train_stride=4)
    cell = C.Cell(label="synthetic", inputs="synthetic", window=4, arch="MLP", recipe="test", folds="f02,f08")
    rec = {"hash": "synthcell001", "cell": cell.__dict__, "horizon": 1, "input_columns": ["a", "b"], "pairs": PAIRS,
           "recipe": R.RECIPES["test"].as_dict(), "selftest": None, "row_filter": []}
    d = C.run_dir("synthcell001")
    d.mkdir(parents=True)
    (d / "cell.json").write_text(json.dumps(rec))
    summ = RU.train_cell(cell, rec)
    assert all(summ["folds"][f]["status"] == "ok" for f in ("f02", "f08"))
    rep = RU.card(cell, rec, "t", out=tmp_path / "mc")
    h = rep["heads"]["buy"]
    for era in ("early", "late"):
        own = h["skill"]["eras"][era]["own_target"]["model"]
        assert (own.get("auc", own))["value"] > 0.75
    assert h["instrument"]["null_at_chance"] == {"early": True, "late": True}
    assert all(v["pass"] for v in h["instrument"]["replay_agreement"].values())
    assert any(c.endswith("__l2") for c in rep["spec"]["input_columns"])        # windowed baselines (R2)
    assert (tmp_path / "mc" / "flh__synthcell001__t" / "card.md").exists()
