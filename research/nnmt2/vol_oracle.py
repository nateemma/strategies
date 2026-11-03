"""041 follow-up screen (research/nnmt2/vol_oracle/preregistration.json): would a volatility head help NNMT's own
trades? Realised (lookahead) future volatility at mt2b's early standalone trades vs their per-trade return. No training.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.vol_oracle
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent / "vol_oracle"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
VX = [f"p_vx{h}_move" for h in (8, 16, 48, 96, 192)]


def vol_frame(pair: str) -> pd.DataFrame:
    import _vx_labels as V
    from research.indicator_screen import harvest as H

    c = H.read_cache(pair, ["high", "low", "close"])
    r = pd.Series(np.log(c["close"].astype(float))).diff()
    out = pd.DataFrame({"pair": pair, "signal_date": pd.to_datetime(c["date"], utc=True),
                        "atr_pct": V.atr_pct(c["high"], c["low"], c["close"])})
    for h in (48, 192):
        past = r.rolling(h, min_periods=h).std()
        fut = r.shift(-h).rolling(h, min_periods=h).std()  # bars t+1 .. t+h
        out[f"pvol{h}"] = past.to_numpy()
        out[f"fvol{h}"] = fut.to_numpy()
        out[f"fratio{h}"] = (fut / past).to_numpy()
    return out


def main(argv=None) -> int:
    from evaluation.pool import pool
    from research.new_inputs.screen import _sp, partial_spearman
    from research.nnmt.own_trade_screen import gap_bottom20, gap_share50, perm_p

    pr_path = HERE / "preregistration.json"
    rel = pr_path.relative_to(STRAT)
    git = lambda *a: subprocess.run(["git", "-C", str(STRAT), *a], capture_output=True, text=True).stdout.strip()
    if git("status", "--porcelain", "--", str(rel)) or not git("log", "-1", "--format=%h", "--", str(rel)):
        print("REFUSED: pre-registration not committed")
        return 2
    pr = json.loads(pr_path.read_text())
    t = pd.DataFrame(pool(json.loads((STRAT / "evaluation" / "folds" / "plan_mt2b.json").read_text()))["trades"])
    t = t[t["fold_id"].isin(pr["early"])].rename(columns={"fold_id": "fold"}).reset_index(drop=True)
    t["signal_date"] = pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min")
    t["pp"] = 100.0 * t["profit_ratio"].astype(float)
    t = t.merge(pd.concat([vol_frame(p) for p in sorted(t["pair"].unique())]), on=["pair", "signal_date"], how="left")
    sig = []
    for f in pr["early"]:
        s = pd.read_parquet(SIG / f"MT2B_{f}.parquet", columns=["pair", "date", *VX])
        sig.append(s.assign(fold=f, signal_date=pd.to_datetime(s["date"], utc=True)).drop(columns="date"))
    t = t.merge(pd.concat(sig), on=["fold", "pair", "signal_date"], how="left")
    oracles = list(pr["oracles"])
    t = t[np.isfinite(t[oracles + ["atr_pct", "pvol48"]]).all(axis=1)].reset_index(drop=True)
    res = {"trades": len(t), "mean_pp": round(float(t["pp"].mean()), 4), "sd_pp": round(float(t["pp"].std()), 4),
           "tests": {}}
    ctrl = lambda g: [g["atr_pct"], g["pvol48"]]  # noqa: E731
    for o in oracles:
        for sign in ("+", "-"):
            s = t[o].to_numpy(float) * (1.0 if sign == "+" else -1.0)
            d = t.assign(score=s)
            sc, pp, fd = s, t["pp"].to_numpy(float), t["fold"].to_numpy()
            g20 = gap_bottom20(sc, pp, fd)
            part = partial_spearman(d["score"], d["pp"], ctrl(d))
            per = {f: partial_spearman(g["score"], g["pp"], ctrl(g)) for f, g in d.groupby("fold")}
            sg = np.sign(part or 0.0)
            nf = int(sum(1 for v in per.values() if v is not None and sg != 0 and np.sign(v) == sg))
            p = perm_p(sc, pp, fd, g20, 10_000, np.random.default_rng(0)) if g20 > 0 else 1.0
            ok = g20 > 0 and p <= 0.00625 and (part or 0) > 0 and nf >= 5
            res["tests"][f"{o}{sign}"] = {"gap_bottom20": round(g20, 4), "p_value": round(p, 5), "partial": part,
                                         "sign_folds": nf, "gap_share50": round(gap_share50(sc, pp, fd), 4),
                                         "pass": bool(ok)}
            print(o, sign, json.dumps({k: v for k, v in res["tests"][f"{o}{sign}"].items()}, default=str), flush=True)
    passed = [k for k, v in res["tests"].items() if v["pass"]]
    res["passed"] = passed
    if passed:
        st2 = {}
        for k in passed:
            o, sign = k[:-1], k[-1]
            d = t.assign(score=t[o] * (1.0 if sign == "+" else -1.0))
            st2[k] = {"partial_given_controls_and_vx": partial_spearman(d["score"], d["pp"], [*ctrl(d), *[d[c] for c in VX]]),
                      "rho_with": {c: _sp(t[o], t[c]) for c in [*VX, "pvol48", "atr_pct"]}}
            print("stage2", k, json.dumps(st2[k], default=str))
        res["stage2"] = st2
    (HERE / "screen.json").write_text(json.dumps(res, indent=1, default=str))
    print("trades", res["trades"], "passed:", passed or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
