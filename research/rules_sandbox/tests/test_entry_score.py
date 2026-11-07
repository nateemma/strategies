"""The entry-score declaration (042 FR-006, US4 acceptance 2 and 3)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.rules_sandbox import rules as RU

STRAT = Path(__file__).resolve().parents[3]


def _attr(path: str, cls: str, name: str):
    tree = ast.parse((STRAT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    for s in node.body:
        target = (s.target if isinstance(s, ast.AnnAssign) else s.targets[0]) if isinstance(s, (ast.AnnAssign, ast.Assign)) else None
        if isinstance(target, ast.Name) and target.id == name:
            return ast.literal_eval(s.value)
    raise KeyError(name)


def test_default_is_undeclared_and_ignored_by_the_model_key():
    assert _attr("utils/EntryFramework.py", "EntryFrameworkMixin", "ENTRY_SCORE") is None
    assert "ENTRY_SCORE" in _attr("utils/EntryFramework.py", "EntryFrameworkMixin", "MODEL_KEY_IGNORED")


def test_each_model_declares_its_own_column():
    assert _attr("NNNC/NNNCStrategy.py", "NNNCStrategy", "ENTRY_SCORE") == "p_buy"
    assert _attr("NNMT/NNMT2Strategy.py", "NNMT2Strategy", "ENTRY_SCORE") == "p_trading_trade"


def _ctx(entry_score, col):
    n = 800
    d = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    s = np.random.default_rng(1).random(n)
    t = pd.DataFrame({"pair": "A/USDT", "date": d, col: s, "volume": 1.0})
    st = pd.DataFrame({"pair": "A/USDT", "date": d[:1] - pd.Timedelta("15min"), "score": [0.5]})
    book = {"book": "b", "entry_score": entry_score, "folds": {"f00": {"train_timerange": "x"}}}
    return RU.Context(book, "f00", 1, t, s > 0.5, np.ones(n), t[col].to_numpy() if entry_score else None, st)


def test_score_rule_refused_when_undeclared():
    with pytest.raises(RU.RuleRefused, match="ENTRY_SCORE"):
        RU.get("rate_cap", rate=0.1).run(_ctx(None, "p_buy"))


def test_one_rule_definition_runs_on_each_models_column():
    a = RU.get("rate_cap", rate=0.1).run(_ctx("p_buy", "p_buy"))
    b = RU.get("rate_cap", rate=0.1).run(_ctx("p_trading_trade", "p_trading_trade"))
    assert np.array_equal(a.mask, b.mask) and (~a.mask).any()


def test_seed_average_reads_the_declared_column():
    c = _ctx("p_trading_trade", "p_trading_trade")
    c.others = {2: (c.table, None)}
    e = RU.get("seed_average", seeds=(1, 2), threshold=0.5).run(c)
    assert np.allclose(e.score, c.table["p_trading_trade"].to_numpy())
