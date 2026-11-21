"""064 Coinbase -> binance.us lead-lag screen (preregistration_coinbase.json). Entry at the NEXT binance.us open.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.screen_coinbase

CPU-only, no freqtrade. Writes results/screen_coinbase.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.xvenue.screen import (COST, DATA, EARLY, END, H, OUT, PAIRS, PURGE, _boot_ic, _boot_mean, _holm,
                                    load_global, load_us)

CB = DATA / "external" / "coinbase"
THIN = ("ZEC", "AAVE", "NEAR")          # 063: |gap| > 30 bp on > 40% of bars


def _cb(pid: str) -> pd.DataFrame:
    t = pd.read_feather(CB / f"{pid}.feather")
    return t.set_index(pd.DatetimeIndex(t.time))


def pair_frame(sym: str, usdt: pd.Series) -> pd.DataFrame:
    u = load_us(sym)
    u = u[u.index <= END]
    f = pd.read_feather(DATA / "binanceus" / f"{sym}_USDT-15m.feather")
    f = f.set_index(pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)))
    uo = f.open.reindex(u.index)
    c = _cb(f"{sym}-USD").reindex(u.index)
    cb = (c.close / usdt.reindex(u.index)).where(c.volume > 0)
    g = load_global(sym).reindex(u.index)
    lu = np.log(u.close)
    d = pd.DataFrame({"gap": np.log(cb) - lu, "gap_g": np.log(g) - lu, "trades": u.trades}, index=u.index)
    for h in H:
        d[f"ro_{h}"] = lu.shift(-h) - np.log(uo).shift(-1)
    d["ru"] = lu.diff()
    for L_ in range(5):
        d[f"rc_lag{L_}"] = np.log(cb).diff().shift(L_)
    d["pair"] = sym
    return d


def _tradable(T: pd.DataFrame, top: str, rng) -> dict:
    out = {}
    for name, m in (("all", T[top]), ("non_stale", T[top] & T.stale_ok), ("ex_thin", T[top] & ~T.pair.isin(THIN))):
        e, r = T[m], {}
        for h in H:
            k = e[f"ro_{h}"].notna()
            x = e[f"ro_{h}"][k].to_numpy() - COST
            mu, ci, p = _boot_mean(x, e.day[k].to_numpy(), rng)
            r[f"h{h}"] = {"n": int(k.sum()), "gross_bp": round((mu + COST) * 1e4, 2), "net_bp": round(mu * 1e4, 2),
                          "ci_bp": [round(v * 1e4, 2) for v in ci], "p": round(p, 4)}
        adj = _holm([r[f"h{h}"]["p"] for h in H])
        for h, a in zip(H, adj):
            r[f"h{h}"]["p_holm"] = round(a, 4)
            r[f"h{h}"]["pass"] = bool(a < 0.05 and r[f"h{h}"]["ci_bp"][0] > 0)
        out[name] = r
    return out


def main(argv=None) -> int:
    """--h 16,32 --tag horizon: 067 (preregistration_horizon.json); default = 064"""
    import argparse

    from research.wfilter.scores import plan_folds

    global H
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", default="")
    ap.add_argument("--tag", default="coinbase")
    a = ap.parse_args(argv)
    if a.h:
        H = tuple(int(x) for x in a.h.split(","))

    rng = np.random.default_rng(1)
    usdt = _cb("USDT-USD").close
    usdt = usdt.reindex(pd.date_range(usdt.index.min(), END, freq="15min")).ffill(limit=4)
    frames = {s: pair_frame(s, usdt) for s in PAIRS}
    folds = plan_folds("w_free_b150w")
    rows, cov = [], {}
    for f in folds:
        tr_end = f["test_start"] - pd.Timedelta(minutes=15 * PURGE)
        tr = pd.concat([d[(d.index >= f["train_start"]) & (d.index < tr_end)] for d in frames.values()])
        cut, cut_g = float(np.nanquantile(tr.gap, 0.9)), float(np.nanquantile(tr.gap_g, 0.9))
        for s, d in frames.items():
            te = d[(d.index >= f["test_start"]) & (d.index < f["test_end"])]
            cov.setdefault(s, {})[f["fold_id"]] = round(float(te.gap.notna().mean()), 4)
            rows.append(te.assign(era="early" if f["fold_id"] in EARLY else "late", fold_id=f["fold_id"],
                                  top=te.gap >= cut, top_g=te.gap_g >= cut_g, stale_ok=te.trades >= d.trades.median()))
    T = pd.concat(rows)
    T["day"] = T.index.floor("D")
    out = {"coverage_gap_known": cov, "eras": {}}
    for era in ("early", "late"):
        E = T[T.era == era]
        r = {"bars": int(len(E)), "gap_known": round(float(E.gap.notna().mean()), 4)}
        r["C1_ic"] = {}
        for h in H:
            k = E[["gap", f"ro_{h}"]].notna().all(axis=1)
            ic, ci = _boot_ic(E.gap[k].to_numpy(), E[f"ro_{h}"][k].to_numpy(), E.day[k].to_numpy(), rng)
            r["C1_ic"][f"h{h}"] = {"ic": round(ic, 4), "ci": [round(v, 4) for v in ci]}
        r["C1_present"] = bool(r["C1_ic"][f"h{2 if 2 in H else H[0]}"]["ci"][0] > 0)
        r["C2"] = _tradable(E, "top", rng)
        h_ok = [h for h in H if all(r["C2"][g][f"h{h}"]["pass"] for g in ("all", "non_stale", "ex_thin"))]
        r["C2_pass_h"] = h_ok
        # C3: both gaps known, same bars
        B = E[E.gap.notna() & E.gap_g.notna()]
        r["C3"] = {"bars_both": int(len(B)), "gap_corr": round(float(B.gap.corr(B.gap_g)), 4),
                   "top_decile_gross_bp": {f"h{h}": {"coinbase": round(float(B[B.top][f"ro_{h}"].mean() * 1e4), 2),
                                                    "global": round(float(B[B.top_g][f"ro_{h}"].mean() * 1e4), 2)}
                                           for h in H},
                   "top_overlap_share": round(float((B.top & B.top_g).sum() / max(B.top_g.sum(), 1)), 4)}
        r["per_pair"] = {s: {f"ic_h{H[0]}": round(float(E[E.pair == s][["gap", f"ro_{H[0]}"]].corr(method="spearman").iloc[0, 1]), 4),
                             f"top_gross_h{H[-1]}_bp": round(float(E[(E.pair == s) & E.top][f"ro_{H[-1]}"].mean() * 1e4), 1),
                             "top_n": int((E[(E.pair == s)].top).sum())} for s in PAIRS}
        q = E[E.top].trades.rank(pct=True)
        r[f"C2_h{H[0]}_gross_by_trades_tercile_bp"] = {
            n: round(float(E[E.top][f"ro_{H[0]}"][(q > a) & (q <= b)].mean() * 1e4), 2)
            for n, a, b in (("low", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("high", 2 / 3, 1))}
        r["xcorr_us_on_lagged_coinbase"] = {f"lag{L_}": round(float(E[["ru", f"rc_lag{L_}"]].dropna().corr().iloc[0, 1]), 4)
                                            for L_ in range(5)}
        out["eras"][era] = r
    out["C1_present_both"] = all(out["eras"][e]["C1_present"] for e in ("early", "late"))
    both = sorted(set(out["eras"]["early"]["C2_pass_h"]) & set(out["eras"]["late"]["C2_pass_h"]))
    out["C2_pass_h_both"] = both
    out["verdict"] = "PASS" if both else "FAIL"
    OUT.mkdir(exist_ok=True)
    (OUT / f"screen_{a.tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("C1_present_both", "C2_pass_h_both", "verdict")}))
    for era in ("early", "late"):
        r = out["eras"][era]
        print(era, "IC", r["C1_ic"], "| net", {h: r["C2"]["all"][h]["net_bp"] for h in r["C2"]["all"]},
              "| ex_thin", {h: r["C2"]["ex_thin"][h]["net_bp"] for h in r["C2"]["ex_thin"]}, "| C3", r["C3"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
