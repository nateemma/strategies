"""041 MT2T standalone arm instrument (research/nnmt2/mt2t/preregistration.json): does mt2tr do what it claims?

Per fold: the generated MT2TR_fNN.json carries the picked threshold (4 dp) and the loaded strategy uses it; every trade's signal bar (open_date - one
15m candle) has p(hit) x p(up) >= that threshold in the committed MT2T_fNN table (entry violations); no zero-trade
fold. Writes research/nnmt2/mt2t/instrument.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.instrument_mt2t
"""
from __future__ import annotations

import json

import pandas as pd

from research.nnmt2.pick_mt2t import HERE, PLAN, STRAT, loaded_threshold

SIG = STRAT / "research" / "nnnc_framework" / "signals"
USER = STRAT.parent


def main(argv=None) -> int:
    from freqtrade.data.btanalysis import load_backtest_data

    plan = json.loads(PLAN.read_text())
    res, ok = {"folds": {}}, True
    for f in plan["folds"]:
        fid = f["fold_id"]
        thr = float(plan["thresholds"][fid])
        loaded = json.loads((STRAT / "NNMT" / f"{f['strategy_class']}.json").read_text())["params"]["buy"]
        rec = json.loads((STRAT / "regime" / "arms" / f"{f['arm_tag']}_{fid.upper()}.json").read_text())
        t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
        t = t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"))
        s = pd.read_parquet(SIG / f"MT2T_{fid}.parquet")
        s = s.assign(date=pd.to_datetime(s["date"], utc=True), score=s["p_hit_hit"] * s["p_signal_up"])
        m = t[["pair", "date"]].merge(s[["pair", "date", "score"]], on=["pair", "date"], how="left")
        rt = loaded_threshold(f["strategy_class"])
        r = {"n_trades": len(t), "threshold": thr, "runtime_threshold": rt,
             "threshold_loaded_ok": round(float(loaded.get("prediction_threshold", -1)), 4) == round(thr, 4)
             and round(rt, 4) == round(thr, 4),
             "entries_without_score": int(m["score"].isna().sum()),
             "entry_violations": int((m["score"] < thr - 1e-9).sum()),
             "entry_score_min": round(float(m["score"].min()), 4) if len(m) else None}
        r["pass"] = r["threshold_loaded_ok"] and r["n_trades"] > 0 and not r["entry_violations"] \
            and not r["entries_without_score"]
        ok &= r["pass"]
        res["folds"][fid] = r
        print(fid, json.dumps(r), flush=True)
    res["pass"] = bool(ok)
    (HERE / "instrument.json").write_text(json.dumps(res, indent=1))
    print("instrument pass:", res["pass"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
