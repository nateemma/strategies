"""057 T010b: warm-up parity (FR-016b): bars whose causal inputs lacked full history are tagged and scored apart."""
import numpy as np
from research.model_check.core.evaluate import evaluate
from research.model_check.tests.conftest import permitted_scaler, replay_ok, spec, world


def test_short_warmup_share_and_separate_skill(prereg):
    table, train, folds = world("skilled")
    first = table.groupby("fold_key")["date"].transform("min")
    table["short_warmup"] = (table["date"] - first).dt.days < 10          # first 10 of 30 days
    # on short-warm-up bars the model is noise: the separate view must show it
    m = table["short_warmup"].to_numpy()
    table.loc[m, "pred__y"] = np.random.default_rng(5).normal(size=int(m.sum()))
    r = evaluate(table, train, folds, spec(), prereg, provenance=permitted_scaler(folds), replay=replay_ok(folds),
                 label_agreement=1.0, draws=300)["heads"]["y"]
    shares = [v["short_warmup_share"] for v in r["instrument"]["warmup"].values()]
    assert all(0.3 < s < 0.37 for s in shares)
    early = r["views"]["short_warmup"]["early"]
    assert early["short_warmup=True"]["ci"][0] < 0 < early["short_warmup=True"]["ci"][1]
    assert early["short_warmup=False"]["ci"][0] > 0
