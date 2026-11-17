"""057f verdict (preregistration_keepstop.json): q90 entry + hold-16-or-stop vs the q90 entry with strategy exits
(057e A) and ten placebos with the same exit, per era; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.entry_q90.judge_keepstop
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research.atr_sizer import judge_f15 as F
from research.atr_sizer.judge import trades
from research.entry_q90 import judge as J
from research.entry_q90.arms import CUTS, RUNS_K

HERE = Path(__file__).resolve().parent
OUT = HERE / "verdict_keepstop.json"
PLK = [r for r in RUNS_K if r.startswith("plk")]
STOPS = {"stop_loss", "trailing_stop_loss", "stoploss_on_exchange"}


def main() -> int:
    sys.path.append(str(Path(__file__).resolve().parents[2] / "NNNC"))
    from _burst_sizer import placebo_u

    arms = {r: trades(r) for r in ["q90_b150", *RUNS_K]}
    sig = J.signal_frame()
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((J.FOLDS / "plan_q90k_b150.json").read_text())["folds"]}
    x = J.with_signal(arms["q90k_b150"], sig)
    rule = float((x.gbb.fillna(False).astype(bool) & (x.pred__predict_gain >= x.fold_id.map(lambda f: CUTS[tr_of[f]]) - 1e-9)).mean())
    pl, ex_ok, hold_ok = [], [], []
    for r in ["q90k_b150", *PLK]:
        y = arms[r]
        end = y.groupby("fold_id").close_date.transform("max")
        ok = y.exit_reason.isin({"hold16", *STOPS}) | ((y.exit_reason == "force_exit") & (y.close_date == end))
        ex_ok.append(float(ok.mean()))
        h = y[y.exit_reason == "hold16"]
        hold_ok.append(float(((pd.to_datetime(h.close_date, utc=True) - pd.to_datetime(h.open_date, utc=True)) / J.BAR == 16).mean()))
        if r in PLK:
            z = J.with_signal(y, sig)
            seed = 830 + int(r[3:5])
            ts = ((z.date - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
            u = np.array([placebo_u(p, np.array([t]), seed)[0] for p, t in zip(z.pair, ts, strict=True)])
            pl.append(float((z.gbb.fillna(False).astype(bool) & (u < J.SHARE)).mean()))
    au = {"q90k_entry_rule_share": round(rule, 4), "placebo_entry_rule_share_min": round(min(pl), 4),
          "exit_reason_ok_share_min": round(min(ex_ok), 4), "hold16_exact_share_min": round(min(hold_ok), 4),
          "exit_mix_q90k": arms["q90k_b150"].exit_reason.value_counts(normalize=True).round(3).to_dict()}
    refused = rule < 0.99 or min(pl) < 0.99 or min(ex_ok) < 0.999 or min(hold_ok) < 0.99
    doc = {"audit": au, "eras": {e: J.era_test(arms, e, "q90k_b150", "q90_b150", PLK) for e in ("early", "late")}}
    doc["verdict"] = "REFUSED_AUDIT" if refused else (
        "PASS" if all(doc["eras"][e]["a"] and doc["eras"][e]["b"] for e in ("early", "late")) else "FAIL")
    f = {r: F.trades(r) for r in ("q9015", "q90h15", "q90k15")}
    doc["f15_reported"] = {r: {"n": len(t), "net5": round(float(t.net5.sum()), 2)} for r, t in f.items()}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for e in ("early", "late"):
        print(e, json.dumps({k: v for k, v in doc["eras"][e].items() if k != "placebo_net5"}))
    print("f15", doc["f15_reported"]); print("audit", json.dumps(au)); print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
