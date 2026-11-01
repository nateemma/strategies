"""Vol-expansion heads, stage 2 (preregistration.json): the trained vx heads (MT_VX_fNN tables) on the 412 early
width-book trades. Score = 1 - p(middle) of each slot ('move'), signed by the stage-0 DIRECTION; the
not-neutral screen's rule (research/nnmt/notneutral_screen.py), with ARO's p_buy and MT_LR_RI_AH's profit
not-neutral reported beside it. Only horizons that passed stage 0 can pass.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.vx_heads.stage2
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
SLOTS = {8: "p_regime_side", 16: "p_risk_normal", 48: "p_momentum_stable", 96: "p_flow_neutral", 192: "p_profit_neutral"}


def merged(t: pd.DataFrame, model: str, cols: list[str]) -> pd.DataFrame:
    folds = sorted(t["fold"].unique())
    tabs = pd.concat([pd.read_parquet(SIG / f"{model}_{f}.parquet", columns=["date", "pair", *cols]).assign(fold=f)
                      for f in folds], ignore_index=True)
    tabs["date"] = pd.to_datetime(tabs["date"], utc=True)
    m = t.assign(signal_date=pd.to_datetime(t["signal_date"], utc=True)).merge(
        tabs.rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left")
    m.index = t.index
    return m


def main(argv=None) -> int:
    from research.new_inputs import trades as TR
    from research.nnmt import judge as J
    from research.nnmt.notneutral_screen import beyond_vol
    from research.nnpredict.screen import decide, score

    path = HERE / "preregistration.json"
    pr = json.loads(path.read_text())
    bad = J._refused(path, {**pr, "folds": [], "arms": {}})
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    s0 = json.loads((HERE / "stage0.json").read_text())["horizons"]
    t = TR.trades()
    chk = t.attrs.get("check") or {}
    if len(t) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    m = merged(t, "MT_VX", list(SLOTS.values()) + ["atr_pct_roll"])
    m["atr"] = m["atr_pct_roll"].astype(float)
    ah = merged(t, "MT_LR_RI_AH", ["p_profit_neutral"])
    rule = {"screen_rule": {"min_gap_share50": 0.05, "min_sign_folds": 5}}

    def run(col: pd.Series) -> dict:
        a = m.assign(score=col.astype(float))
        return decide(score(a), rule) | beyond_vol(a)

    out = {"instrument": chk, "references": {"aro": run(m["p_ctl"]), "ah_profit": run(1.0 - ah["p_profit_neutral"])},
           "horizons": {}}
    for h, col in SLOTS.items():
        d = s0[str(h)]["direction"]
        r = run((1.0 - m[col]) * (1.0 if d == "+" else -1.0))
        r["direction"], r["stage0_pass"] = d, s0[str(h)]["pass"]
        r["relevance_pass"] = r.pop("pass")
        r["vol_pass"] = bool((r["partial_vol"] or 0) > 0 and r["sign_folds_vol"] >= 5)
        r["pass"] = bool(r["stage0_pass"] and r["relevance_pass"] and r["vol_pass"])
        out["horizons"][h] = r
    passed = [h for h, r in out["horizons"].items() if r["pass"]]
    out["stage3_horizon"] = max(passed, key=lambda h: (out["horizons"][h]["gap_share50"],
                                                       out["horizons"][h]["partial_vol"])) if passed else None
    (HERE / "stage2.json").write_text(json.dumps(out, indent=1, default=str))
    keys = ("covered", "gap_share50", "partial", "sign_folds", "partial_vol", "sign_folds_vol", "rho_atr", "rho_pctl")
    show = lambda r: {k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys + ("pass",)}  # noqa: E731
    print(json.dumps({"refs": {k: show(v) for k, v in out["references"].items()},
                      **{f"vx{h}": show(r) | {"dir": r["direction"]} for h, r in out["horizons"].items()},
                      "stage3_horizon": out["stage3_horizon"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
