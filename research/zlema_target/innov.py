"""056c (innov_prereg.json): learnability screen of the not-yet-known part of a ZLEMA move, on nnp candidate bars.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.innov
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target.build import HERE
from utils.TrendOracleSignals import zlema

PREREG = HERE / "innov_prereg.json"
OUT = HERE / "innov_verdict.json"
H = 16
TARGETS = ("inn12_h16", "inn24_h16", "mpath_h16", "raw_h16")
NULL_SEEDS = 20


def registered() -> None:
    ts = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT,
                        capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT,
                           capture_output=True, text=True).stdout.strip()
    if not ts or dirty:
        raise SystemExit("REFUSED: innov_prereg.json is not committed and clean")


def weights(name: str) -> np.ndarray:
    """w[k-1] multiplies d_k = c(t+k)/c(t) - 1, k = 1..H."""
    if name == "raw_h16":
        w = np.zeros(H)
        w[-1] = 1.0
        return w
    if name == "mpath_h16":
        return np.full(H, 1.0 / H)
    n = int(name[3:].split("_")[0])
    a, L = 2.0 / (n + 1), (n - 1) // 2
    w = np.zeros(H)
    for k in range(1, H + 1):
        g = a * (1 - a) ** (H - k)
        w[k - 1] += 2 * g
        if k > L:
            w[k - L - 1] -= g
    return w


def weighted(c: pd.Series, w: np.ndarray, anchor_shift: int) -> pd.Series:
    """sum_k w_k (c[s+k]/c[s] - 1) with s = t + anchor_shift (0: target; -H: the same construction ending at t)."""
    base = c.shift(-anchor_shift)
    out = pd.Series(0.0, index=c.index)
    for k in range(1, H + 1):
        out = out + w[k - 1] * (c.shift(-(anchor_shift + k)) / base - 1)
    return out


def check_innovation(c: pd.Series, n: int, rng) -> float:
    """Brute force: z(t+H) - zhat(t+H) (closes after t set to c_t), relative to c_t, vs the weighted sum."""
    w = weights(f"inn{n}_h16")
    worst = 0.0
    for t in rng.integers(200, len(c) - H - 1, size=300):
        seg = c.iloc[: t + H + 1].copy()
        z = zlema(seg, n).iloc[-1]
        seg2 = seg.copy()
        seg2.iloc[t + 1:] = c.iloc[t]
        zh = zlema(seg2, n).iloc[-1]
        ws = float(sum(w[k - 1] * (c.iloc[t + k] / c.iloc[t] - 1) for k in range(1, H + 1)))
        worst = max(worst, abs((z - zh) / c.iloc[t] - ws))
    return worst


def frame(pf: dict, prices: dict) -> pd.DataFrame:
    d = P.candidates("nnp", "raw_h16")
    parts = []
    for pair, g in d.groupby("pair"):
        f = pf[pair].copy()
        c = prices[pair]
        for name in TARGETS:
            w = weights(name)
            f[f"T_{name}"] = weighted(c, w, 0).to_numpy()
            f[f"P_{name}"] = weighted(c, w, -H).to_numpy()
        f["ret16"] = np.log(c.shift(-H) / c).to_numpy()
        parts.append(g.merge(f, on="date", how="left"))
    d = pd.concat(parts, ignore_index=True).sort_values(["date", "pair"]).reset_index(drop=True)
    d = d[d["fold"] != "f00"]
    return d[np.isfinite(d["ret16"])].reset_index(drop=True)


def walk(d: pd.DataFrame, wins: dict, name: str, null_seed=None) -> pd.Series:
    pred = pd.Series(np.nan, index=d.index)
    purge = pd.Timedelta(minutes=15 * H)
    X = d[P.FEATS[1:]].assign(persist=d[f"P_{name}"])[P.FEATS]
    y_all = (d[f"T_{name}"] > 0).astype(int).to_numpy()
    for i, (fid, (a, _)) in enumerate(wins.items()):
        te = (d["fold"] == fid).to_numpy()
        tr = (d["date"] < a - purge).to_numpy()
        if not te.any() or len(np.unique(y_all[tr])) < 2:
            continue
        y = y_all[tr]
        if null_seed is not None:
            y = P.day_permute(y, d.loc[tr, "date"], np.random.default_rng(1000 * null_seed + i))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = P.model().fit(X[tr], y)
        pred[te] = (m.predict_proba(X[te])[:, 1] > 0.5).astype(float)
    return pred


def boot_index(dd: pd.DataFrame, rng):
    days, inv = np.unique(dd["date"].dt.floor("D").to_numpy(), return_inverse=True)
    return inv, len(days), rng.integers(0, len(days), size=(P.BOOT, len(days)))


def ba_boot(t, p, inv, nd, pick):
    agg = np.zeros((nd, 4))
    np.add.at(agg, inv, np.c_[t & p, t & ~p, ~t & ~p, ~t & p].astype(float))
    s = agg[pick].sum(axis=1)
    return 0.5 * (s[:, 0] / (s[:, 0] + s[:, 1]) + s[:, 2] / (s[:, 2] + s[:, 3]))


def spread_boot(r, up, inv, nd, pick):
    agg = np.zeros((nd, 4))
    np.add.at(agg, inv, np.c_[r * up, up, r * ~up, ~up].astype(float))
    s = agg[pick].sum(axis=1)
    return s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]


def ci(x):
    return [round(float(np.percentile(x, q)), 5) for q in (2.5, 97.5)]


def main() -> int:
    registered()
    pairs = sorted({p.stem.split("__")[0] for p in P.SINK.glob("NNP_ZL_raw_h16_f*/*.feather")})
    pf = {p: P.pair_frame(p) for p in pairs}
    prices = {}
    for p in pairs:
        raw = pd.read_feather(P.DATA / f"{p}-15m.feather").sort_values("date").reset_index(drop=True)
        prices[p] = raw["close"].astype(float)
    rng = np.random.default_rng(1)
    chk = {n: check_innovation(prices[pairs[0]], n, rng) for n in (12, 24)}
    if max(chk.values()) > 1e-6:
        raise SystemExit(f"REFUSED: innovation weights disagree with the recursion: {chk}")
    wins = P.windows("nnp")
    d = frame(pf, prices)
    preds = {name: walk(d, wins, name) for name in TARGETS}
    doc = {"instrument": {"innovation_check_max_abs": chk, "n": int(len(d))}, "targets": {}}
    nulls = {}
    for name in TARGETS:
        nulls[name] = [walk(d, wins, name, null_seed=s) for s in range(NULL_SEEDS)]
    refused = []
    for name in TARGETS:
        res = {}
        for era in ("early", "late"):
            m = ((d["era"] == era) & preds[name].notna() & preds["raw_h16"].notna()).to_numpy()
            dd = d[m]
            inv, nd, pick = boot_index(dd, np.random.default_rng(P.SEED))
            t = (dd[f"T_{name}"] > 0).to_numpy()
            pl = preds[name][m].astype(bool).to_numpy()
            pp = (dd[f"P_{name}"] > 0).to_numpy()
            pr = preds["raw_h16"][m].astype(bool).to_numpy()
            traw = (dd["T_raw_h16"] > 0).to_numpy()
            r = dd["ret16"].to_numpy()
            b_l, b_p = ba_boot(t, pl, inv, nd, pick), ba_boot(t, pp, inv, nd, pick)
            b_r = ba_boot(traw, pr, inv, nd, pick)
            sp, sp_raw = spread_boot(r, pl, inv, nd, pick), spread_boot(r, pr, inv, nd, pick)
            nb = [P.ba(t, nl[m].astype(bool).to_numpy()) for nl in nulls[name]]
            if abs(np.mean(nb) - 0.5) > 0.01:
                refused.append(f"{name}:{era}")
            res[era] = {"n": int(len(dd)), "base_rate": round(float(t.mean()), 4),
                        "logistic": round(P.ba(t, pl), 4), "persistence": round(P.ba(t, pp), 4),
                        "raw_logistic": round(P.ba(traw, pr), 4),
                        "minus_raw_ci": ci(b_l - b_r), "minus_persistence_ci": ci(b_l - b_p),
                        "carry_spread": round(float(r[pl].mean() - r[~pl].mean()), 5) if pl.any() and (~pl).any() else None,
                        "carry_spread_ci": ci(sp), "raw_logistic_spread": round(float(r[pr].mean() - r[~pr].mean()), 5),
                        "raw_logistic_spread_ci": ci(sp_raw),
                        "perfect_spread": round(float(r[t].mean() - r[~t].mean()), 5),
                        "null_mean": round(float(np.mean(nb)), 4), "null_sd": round(float(np.std(nb)), 4),
                        "pred_up_share": round(float(pl.mean()), 4)}
        if name != "raw_h16":
            res["verdict"] = "PASS" if all(res[e]["minus_raw_ci"][0] > 0 and res[e]["minus_persistence_ci"][0] > 0
                                          and res[e]["carry_spread_ci"][0] > 0 for e in ("early", "late")) else "FAIL"
        doc["targets"][name] = res
        print(name, json.dumps({e: {k: res[e][k] for k in ("base_rate", "logistic", "persistence", "raw_logistic",
                                                            "minus_raw_ci", "carry_spread", "carry_spread_ci",
                                                            "perfect_spread", "null_mean")}
                                for e in ("early", "late")}), res.get("verdict"), flush=True)
    doc["null_refused"] = refused
    if refused:
        doc["verdict"] = "REFUSED_NULL"
    else:
        doc["verdict"] = {k: v["verdict"] for k, v in doc["targets"].items() if "verdict" in v}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
