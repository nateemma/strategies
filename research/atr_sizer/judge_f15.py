"""056p verdict (preregistration_f15.json): blind forward fold f15, bb_width filter (A) and bb_width+ATR filter (B).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.judge_f15
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.bbw import bb_width
from research.atr_sizer.forward import ARMS, CTL900
from research.atr_sizer.build import HERE
from research.atr_sizer.judge_b150 import with_w
from research.atr_sizer.judge_filter import cap_time
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

OUT = HERE / "verdict_f15.json"
PL = {"bwf15": [r for r in ARMS if r.startswith("plw")], "bwa15": [r for r in ARMS if r.startswith("plb")]}


def trades(rid: str) -> pd.DataFrame:
    t = zo._trades(json.loads((FOLDS / f"plan_{rid}.json").read_text()))
    t = t[t.fold_id == "f15"].reset_index(drop=True)
    st = t.stake_amount.astype(float)
    t["net5"] = t.profit_abs.astype(float) - st * 2 * 5 / 1e4
    t["net15"] = t.profit_abs.astype(float) - st * 2 * 15 / 1e4
    t["day"] = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    return t


def offline(x: pd.DataFrame, fn) -> np.ndarray:
    sig = x.current_time - pd.Timedelta(minutes=15)
    out = np.full(len(x), np.nan)
    for pair, idx in x.groupby("pair").indices.items():
        out[idx] = fn(pair).reindex(pd.DatetimeIndex(sig.iloc[idx])).to_numpy()
    return out


def audit(arms: dict) -> dict:
    c = json.loads((HERE / "cuts_f15.json").read_text())
    atr = lambda p: P.pair_frame(p.replace("/", "_")).set_index("date")["atr_pct_roll"]  # noqa: E731
    xa, xb = with_w(arms["bwf15"], "bwf15"), with_w(arms["bwa15"], "bwa15")
    want_a = np.where(offline(xa, bb_width) > c["bw_cut"], 1.0, 0.0)
    want_b = np.where((offline(xb, bb_width) > c["bw_cut"]) & (offline(xb, atr) > c["atr_cut"]), 1.0, 0.0)
    zero = sum(int((with_w(arms[r], r).w == 0).sum()) for r in arms if r not in ("ctl15", CTL900))
    return {"executed_with_zero_weight": zero, "unlogged": int(xa.w.isna().sum() + xb.w.isna().sum()),
            "flag_agreement_A": round(float((xa.w.to_numpy() == want_a).mean()), 4),
            "flag_agreement_B": round(float((xb.w.to_numpy() == want_b).mean()), 4)}


def main() -> int:
    arms = {r: trades(r) for r in [CTL900, *ARMS]}
    au = audit(arms)
    refused = au["executed_with_zero_weight"] > 0 or min(au["flag_agreement_A"], au["flag_agreement_B"]) < 0.99
    b150 = {k: v for k, v in arms.items() if k != CTL900}
    days = sorted(set().union(*[set(v.day) for v in b150.values()]))
    daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in b150.items()}
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    net = {k: round(float(v.net5.sum()), 2) for k, v in arms.items()}
    per_cap = {k: round(net[k] / cap_time(v) * 1e4, 4) for k, v in arms.items() if len(v)}
    n = {k: int(len(v)) for k, v in arms.items()}
    doc = {"audit": au, "days": len(days), "n": n, "net5": net,
           "net15": {k: round(float(v.net15.sum()), 2) for k, v in arms.items()},
           "net5_per_10k_stake_hours": per_cap, "candidates": {}}
    verdict = {}
    for cand, pls in PL.items():
        diff = daily[cand] - np.mean([daily[p] for p in pls], axis=0)
        ci = I.ci(diff[pick].sum(axis=1))
        pn = np.array([net[p] for p in pls])
        a, b = net[cand] > net["ctl15"], ci[0] > 0
        doc["candidates"][cand] = {"kept_share_vs_ctl": round(n[cand] / n["ctl15"], 4), "net5": net[cand],
                                   "ctl15_net5": net["ctl15"], "placebo_net5_mean": round(float(pn.mean()), 2),
                                   "placebo_net5_sd": round(float(pn.std(ddof=1)), 2),
                                   "placebo_kept_share_mean": round(float(np.mean([n[p] for p in pls])) / n["ctl15"], 4),
                                   "rank_among_placebos": int((pn >= net[cand]).sum()) + 1,
                                   "minus_placebo_mean": round(float(diff.sum()), 2), "minus_placebo_mean_ci": ci,
                                   "a_beats_ctl": bool(a), "b_ci_above_0": bool(b)}
        verdict[cand] = "PASS" if a and b else ("FAIL (direction holds, not significant)" if a else "FAIL")
    h = daily["bwa15"] - daily["bwf15"]
    doc["B_minus_A"] = round(float(h.sum()), 2)
    doc["B_minus_A_ci"] = I.ci(h[pick].sum(axis=1))
    doc["per_pair_net5"] = {k: arms[k].groupby("pair").net5.sum().round(2).to_dict() for k in ("ctl15", "bwf15", "bwa15")}
    doc["verdict"] = "REFUSED_AUDIT" if refused else verdict
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: doc[k] for k in ("audit", "days", "candidates", "B_minus_A", "B_minus_A_ci")}, indent=1))
    print("n", n)
    print("net5", net)
    print("per_cap", per_cap)
    print("per_pair", json.dumps(doc["per_pair_net5"]))
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
