"""068: the combined sizer mixin (NNNC/_combo_sizer.py) on a stub width book, and the arm's model key."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STRAT = Path(__file__).resolve().parents[3]
for p in (STRAT, STRAT / "NNNC"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _combo_sizer import ComboSizerMixin  # noqa: E402

from research.wsizer.tests.test_score_sizer import DATES, N, _Book, _frame, _stake  # noqa: E402


def _arm(tmp_path, a, b):
    paths = []
    for k, s in (("a", a), ("b", b)):
        paths.append(str(tmp_path / f"{k}.feather"))
        pd.DataFrame({"pair": "AAA/USDT", "date": DATES, "fold_id": "f00", "score": s}).to_feather(paths[-1])
    cls = type("Arm", (ComboSizerMixin, _Book), {"SCORE_SOURCE": "table", "SCORE_TABLE": paths[0],
                                                  "SCORE_THRESHOLDS": {"k": 0.5}, "SCORE2_TABLE": paths[1],
                                                  "SCORE2_THRESHOLDS": {"k": 0.5}})
    x = cls()
    x.MODEL_TRAIN_TIMERANGE, x.curr_pair = "k", "AAA/USDT"
    return x


def test_tags_and_entries(tmp_path):
    a, b = np.linspace(0, 1, N), np.linspace(1, 0, N)
    b[6] = np.nan
    x = _arm(tmp_path, a, b)
    df = _frame()
    assert (x.get_entry_conditions(df) == _Book().get_entry_conditions(df)).all()
    assert x._st_tags[0] == "reversion:gbb:lo|g_hi"
    assert x._st_tags[6] == "reversion:gbb:lo|g_na"
    assert x._st_tags[399] == "reversion:gbb:hi|g_lo"
    assert x._st_tags[1] == ""


def test_product_weights_capital_neutral(tmp_path):
    x = _arm(tmp_path, np.zeros(N), np.zeros(N))
    w = {c: _stake(x, f"reversion:gbb:{a}|g_{b}") / 150.0 for c, (a, b) in
         {"hh": ("hi", "hi"), "hl": ("hi", "lo"), "lh": ("lo", "hi"), "ll": ("lo", "lo"), "nh": ("na", "hi"),
          "nn": ("na", "na")}.items()}
    assert w["hh"] == pytest.approx(16 / 9) and w["ll"] == pytest.approx(4 / 9)
    assert w["hl"] == w["lh"] == pytest.approx(8 / 9)
    assert w["nh"] == pytest.approx(4 / 3) and w["nn"] == pytest.approx(1.0)
    assert np.mean([w["hh"], w["hl"], w["lh"], w["ll"]]) == pytest.approx(1.0)
    assert _stake(x, "reversion:gbb:hi") == pytest.approx(200.0)        # untagged B: A's weight alone


@pytest.mark.skipif(not (STRAT / "NNNC" / "NNNC_RS_COMBO.py").exists(), reason="arm class not built yet")
def test_combo_shares_w_frees_model_key():
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    cfg = load_config(STRAT / "config" / "config_wf_b150w.json")

    def key(name):
        c = load_strategy_class(name)
        f = type(f"{name}_f06", (c,), {"MODEL_TRAIN_TIMERANGE": "20210101-20240624", "MODEL_SEED": 1,
                                       "__module__": c.__module__})
        return MK.key_hash(MK.resolve(f, cfg))

    assert key("NNNC_RS_COMBO") == key("NNNC_W_FREE")
