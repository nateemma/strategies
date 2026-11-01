"""040 addendum: per-head 'not neutral' screen (preregistration_notneutral.json).

For each auxiliary head of MT_LR_RI_AH, score = 1 - p(middle class) at each early width-book trade's signal
bar (nothing fitted). The 040 relevance metrics (research.nnpredict.screen.score), plus the partial
Spearman given bb_width AND atr_pct_roll: does the head carry move information beyond volatility?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt.notneutral_screen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]

HERE = Path(__file__).resolve().parent
SIG = STRAT / "research" / "nnnc_framework" / "signals"
MODEL = "MT_LR_RI_AH"
MIDDLE = {"regime": "p_regime_side", "risk": "p_risk_normal", "momentum": "p_momentum_stable",
          "flow": "p_flow_neutral", "profit": "p_profit_neutral"}


def beyond_vol(a: pd.DataFrame) -> dict:
    from research.new_inputs.screen import partial_spearman

    s = a[np.isfinite(a["score"].to_numpy(float)) & np.isfinite(a["atr"].to_numpy(float))]
    ctrl = lambda g: [g["bb_width"], g["atr"]]  # noqa: E731
    pooled = partial_spearman(s["score"], s["pp"], ctrl(s))
    per = {f: partial_spearman(g["score"], g["pp"], ctrl(g)) for f, g in s.groupby("fold")}
    sign = np.sign(pooled or 0.0)
    folds = int(sum(1 for v in per.values() if v is not None and np.sign(v) == sign and sign != 0))
    return {"partial_vol": pooled, "per_fold_vol": per, "sign_folds_vol": folds,
            "rho_atr": float(s["score"].corr(s["atr"], method="spearman"))}


def main(argv=None) -> int:
    from research.new_inputs import trades as TR
    from research.nnmt import judge as J
    from research.nnpredict.screen import decide, score

    path, pr = J._prereg("notneutral")
    bad = J._refused(path, {**pr, "folds": [], "arms": {}})
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    t = TR.trades()
    chk = t.attrs.get("check") or {}
    if len(t) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    folds = sorted(t["fold"].unique())
    tabs = pd.concat([pd.read_parquet(SIG / f"{MODEL}_{f}.parquet").assign(fold=f) for f in folds], ignore_index=True)
    tabs["date"] = pd.to_datetime(tabs["date"], utc=True)
    base = t.assign(signal_date=pd.to_datetime(t["signal_date"], utc=True))
    m = base.merge(tabs.rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left",
                   suffixes=("", "_tab"))
    m.index = t.index
    m["atr"] = m["atr_pct_roll"].astype(float)
    rule = {"screen_rule": {k: pr_v for k, pr_v in (("min_gap_share50", 0.05), ("min_sign_folds", 5))}}

    def run(score_col: pd.Series) -> dict:
        a = m.assign(score=score_col.astype(float))
        return decide(score(a), rule) | beyond_vol(a)

    out = {"instrument": chk, "reference_aro": run(m["p_ctl"]), "heads": {}}
    for head, col in MIDDLE.items():
        r = run(1.0 - m[col])
        r["relevance_pass"] = r.pop("pass")
        r["vol_pass"] = bool((r["partial_vol"] or 0) > 0 and r["sign_folds_vol"] >= 5)
        r["pass"] = bool(r["relevance_pass"] and r["vol_pass"])
        out["heads"][head] = r
    (HERE / "screens_notneutral.json").write_text(json.dumps(out, indent=1, default=str))
    keys = ("covered", "gap_share50", "partial", "sign_folds", "partial_vol", "sign_folds_vol", "rho_atr", "rho_pctl")
    show = lambda r: {k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys + ("pass",)}  # noqa: E731
    print(json.dumps({"aro": show(out["reference_aro"]), **{h: show(r) for h, r in out["heads"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
