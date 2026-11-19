"""057 T014: a synthetic adapter through the CLI's four steps -> report.json + card.md; reruns byte-identical; a missing
fold model refuses with exit 2; the card carries the eligibility sentence (FR-019)."""
import json

import numpy as np
import pandas as pd
import pytest
from research.model_check import __main__ as CLI
from research.model_check import pipeline as P
from research.model_check.core import spec as SP
from research.model_check.core.spec import ModelSpec, Refused
from research.model_check.tests.conftest import ERAS, H, PREREG, plan

PAIRS = ["P0", "P1", "P2"]


def _prices(pair: str) -> pd.DataFrame:
    rng = np.random.default_rng(int(pair[1:]) + 11)
    start, days = pd.Timestamp("2023-01-01", tz="UTC"), 210
    d = pd.date_range(start, periods=days * 96, freq="15min")
    r = rng.normal(0, 0.003, len(d))
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    fwd = np.full(len(d), np.nan)
    fwd[:-H] = np.log(close[H:] / close[:-H])
    target = 1000 * fwd
    a = target + rng.normal(0, 3, len(d))                    # weakly informative input
    b = rng.normal(size=len(d))
    pred = target + rng.normal(0, 0.5, len(d))               # the "model" knows most of the target
    return pd.DataFrame({"date": d, "open": open_, "high": close, "low": close, "close": close, "volume": 1.0,
                         "a": a, "b": b, "__label": target, "__pred": pred})


class Synth:
    name, version = "synthetic_e2e", "1"
    missing: set = set()

    def spec(self, p):
        return ModelSpec(family=self.name, model_class="Synth", plan=p["run_id"], task="regression", horizon=H,
                         heads=("y",), input_columns=("a", "b"))

    def ensure_fold_classes(self, p): ...
    def pairs(self, p): return PAIRS
    def model_key(self, p, f): return f"synth__{f['fold_id']}"

    def fold_predictions(self, p, f, n=None):
        if f["fold_id"] in self.missing:
            raise Refused(f"model for {f['fold_id']} missing (strict model key)")
        out = []
        for pair in PAIRS:
            df = _prices(pair)
            m = (df.date >= pd.Timestamp(f["test_start"], tz="UTC")) & (df.date < pd.Timestamp(f["test_end"], tz="UTC"))
            g = df[m]
            out.append(pd.DataFrame({"date": g.date, "pair": pair, "pred__y": g["__pred"], "candidate": False}))
        t = pd.concat(out, ignore_index=True)
        return t if n is None else t.sort_values("date").groupby("pair").head(n // len(PAIRS) + 50)

    def fold_replay(self, p, f, n): return self.fold_predictions(p, f, n)
    def frame(self, pair): return _prices(pair)
    def label(self, df, head): return df["__label"].to_numpy(float)
    def trained_label_agreement(self, p, folds): return 1.0
    def training_records(self, p, f): return None
    def warmup(self, p, f): return {"inference_startup": 64, "normaliser_window": None}

    def scaler_provenance(self, p, f):
        return [{"kind": "fixed_input_scaler", "file": "s.pkl", "hash": "x", "hash_matches_current": True,
                 "shared": True, "fit_span": {"fit_start": "2023-01-01", "fit_end": "2023-07-30"}, "columns": ["a"],
                 "center": [0.0], "scale": [1.0], "fold_center": [0.0], "fold_scale": [1.0]}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    if "synthetic_e2e" not in SP._REGISTRY:
        SP.register("synthetic_e2e")(Synth)
    Synth.missing = set()
    pre = tmp_path / "prereg.json"
    pre.write_text(json.dumps({**PREREG, "draws": 300, "seed": 1,
                               "eras": {"synthetic_e2e__Synth__synthetic": ERAS}}))
    monkeypatch.setattr(P, "load_plan", lambda name, folds_dir=None: plan())
    monkeypatch.setattr(P, "require_heavy_ok", lambda path: None)
    return pre, tmp_path / "runs"


def _cli(pre, out, cmd="all"):
    return CLI.main([cmd, "--adapter", "synthetic_e2e", "--plan", "synthetic", "--prereg", str(pre), "--out", str(out)])


def test_all_writes_report_and_card(env):
    pre, out = env
    assert _cli(pre, out) == 0
    d = out / "synthetic_e2e__Synth__synthetic"
    rep = json.loads((d / "report.json").read_text())
    for k in ("spec", "heads", "provenance", "void_folds", "artefacts", "short_history_folds", "n_bars"):
        assert k in rep
    assert rep["heads"]["y"]["verdict"]["verdict"] == "MODEL_PASS"
    card = (d / "card.md").read_text()
    assert "eligible for backtested arms" in card and "Constitution III" in card
    assert json.loads((d / "timing.json").read_text())["rescore_seconds"] > 0


def test_rescore_is_byte_identical(env):
    pre, out = env
    assert _cli(pre, out) == 0
    d = out / "synthetic_e2e__Synth__synthetic"
    a, c = (d / "report.json").read_bytes(), (d / "card.md").read_bytes()
    assert _cli(pre, out, "score") == 0 and _cli(pre, out, "card") == 0
    assert (d / "report.json").read_bytes() == a and (d / "card.md").read_bytes() == c


def test_missing_fold_model_refuses(env, capsys):
    pre, out = env
    Synth.missing = {"f03"}
    assert _cli(pre, out) == 2
    assert "f03" in capsys.readouterr().out


def test_score_before_predict_refuses(env):
    pre, out = env
    assert _cli(pre, out, "score") == 2


def test_default_eras_fallback(env, tmp_path):
    """058 analyze G1: a prereg with `default_eras` covers model ids it does not list; without it, refuse."""
    pre, out = env
    base = json.loads(pre.read_text())
    no_ids = {k: v for k, v in base.items() if k != "eras"}
    p1 = tmp_path / "prereg_default.json"
    p1.write_text(json.dumps({**no_ids, "default_eras": ERAS}))
    assert _cli(p1, out) == 0
    p2 = tmp_path / "prereg_none.json"
    p2.write_text(json.dumps(no_ids))
    with pytest.raises(Refused):
        P.Context("synthetic_e2e", "synthetic", [], None, prereg=p2)
