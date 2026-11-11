"""054: per-fold depth share and joint depth x burst normaliser from earlier folds' w_free_b150w trades (no P&L).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.shares [--headroom]

flag d = D3_mkt(T = open_date) < log(0.7) (053 historical feature); b = 046 burst flag.
DEPTH_SHARES[key] = s_d; DEPTH_JOINT[key] = (s_d, s_b, s_bd); the mixin normalises its weights with them
s from the trades of folds < f (expanding); f00 uses s_d = 0.25 and s_bd = s_b * 0.25.
--headroom: the largest summed intended stake of simultaneously open trades (control trades, base 150).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.depth_sizer import common as C


def flags(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    from research.burst_sizer.shares import flags as burst
    from research.depth_gate import screen as S

    x = S.attach(t, pd.read_feather(C.FEATURE))["D3_mkt_depth_rel"].to_numpy(float)
    return np.nan_to_num(x, nan=np.inf) < np.log(0.7), burst(t)


def control() -> pd.DataFrame:
    from research.burst_sizer.instrument import trades

    t = trades("w_free_b150w")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t["close_date"] = pd.to_datetime(t["close_date"], utc=True)
    return t.reset_index(drop=True)


def compute() -> dict:
    t = control()
    d, b = flags(t)
    keys = {f["fold_id"]: f["train_timerange"] for f in C.plan("w_free_b150w")["folds"]}
    bs = {k: v for k, v in __import__("NNNC_BS_FREE").NNNC_BS_FREE.BURST_SHARES.items()}
    dn, jn, per = {}, {}, {}
    for i, f in enumerate(C.FOLDS):
        prev = t.fold_id.isin(C.FOLDS[:i]).to_numpy()
        if i == 0:
            sd, sb = C.F00_SHARE, bs[keys[f]]
            sbd = sb * sd
        else:
            sd, sb, sbd = float(d[prev].mean()), float(b[prev].mean()), float((d & b)[prev].mean())
        dn[keys[f]] = round(sd, 6)
        jn[keys[f]] = [round(sd, 6), round(sb, 6), round(sbd, 6)]
        m = (t.fold_id == f).to_numpy()
        per[f] = {"n": int(m.sum()), "thin": int(d[m].sum()), "burst": int(b[m].sum()), "both": int((d & b)[m].sum()),
                  "s_d": round(sd, 4), "s_b": round(sb, 4), "s_bd": round(sbd, 4)}
    return {"feature_sha256": C.sha256(C.FEATURE), "DEPTH_SHARES": dn, "DEPTH_JOINT": jn, "per_fold": per,
            "pooled": {"s_d": round(float(d.mean()), 4), "s_b": round(float(b.mean()), 4),
                       "s_bd": round(float((d & b).mean()), 4)}}


def headroom(sh: dict) -> dict:
    t = control()
    d, b = flags(t)
    keys = {f["fold_id"]: f["train_timerange"] for f in C.plan("w_free_b150w")["folds"]}
    k = t.fold_id.map(keys)
    sd = k.map(sh["DEPTH_SHARES"]).to_numpy(float)
    j = np.array([sh["DEPTH_JOINT"][x] for x in k])
    wd = np.where(d, 2.0, 1.0) / (1 + sd)
    wj = np.where(d, 2.0, 1.0) * np.where(b, 2.0, 1.0) / (1 + j[:, 0] + j[:, 1] + j[:, 2])
    ev = pd.concat([pd.DataFrame({"t": t.open_date, "i": t.index, "s": 1}),
                    pd.DataFrame({"t": t.close_date, "i": t.index, "s": -1})]).sort_values(["t", "s"])
    out = {}
    for name, w in (("control", np.ones(len(t))), ("d3_free", wd), ("d3bs_free", wj)):
        cur, best = 0.0, 0.0
        for i, s in zip(ev.i, ev.s):
            cur += s * 150 * w[i]
            best = max(best, cur)
        out[name] = round(best, 1)
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sh = compute()
    C.write_json(C.SHARES, sh)
    print(sh["pooled"], {f: (v["s_d"], v["s_b"], v["s_bd"]) for f, v in sh["per_fold"].items()})
    if "--headroom" in argv:
        print("max summed open stake:", headroom(sh))
    return 0


if __name__ == "__main__":
    sys.exit(main())
