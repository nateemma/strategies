"""063 post-hoc audit (run: PYTHONPATH=.:evaluation python -m research.xvenue.audit_fill) (not pre-registered): is the top-decile gap return a real fill or the us last print catching up?"""
import json, numpy as np, pandas as pd
from research.xvenue import screen as S
from research.wfilter.scores import plan_folds
folds = plan_folds("w_free_b150w")
rows, lev = [], {}
for s in S.PAIRS:
    u = S.load_us(s); u = u[u.index <= S.END]
    f = pd.read_feather(S.DATA / "binanceus" / f"{s}_USDT-15m.feather"); f["date"] = pd.to_datetime(f["date"], utc=True)
    u = u.assign(open=f.set_index("date").open.reindex(u.index))
    g = S.load_global(s).reindex(u.index)
    lu, lg, lo = np.log(u.close), np.log(g), np.log(u.open)
    d = pd.DataFrame({"gap": lg - lu, "trades": u.trades}, index=u.index)
    for h in S.H:
        d[f"r_{h}"] = lu.shift(-h) - lu                    # screen's: from the us close at t
        d[f"ro_{h}"] = lu.shift(-h) - lo.shift(-1)         # from the us OPEN of t+1 (first trade after the signal)
        d[f"rg_{h}"] = lg.shift(-h) - lg                   # global venue's own forward return
    d["jump"] = lo.shift(-1) - lu                          # us close t -> us open t+1
    d["pair"] = s
    lev[s] = {"median_gap_bp": round(float(d.gap.median() * 1e4), 1), "share_abs_gt30": round(float((d.gap.abs() > .003).mean()), 3)}
    for f in folds:
        tr_end = f["test_start"] - pd.Timedelta(minutes=15 * S.PURGE)
        te = d[(d.index >= f["test_start"]) & (d.index < f["test_end"])]
        rows.append(te.assign(era="early" if f["fold_id"] in S.EARLY else "late", fold=f["fold_id"], tr_end=tr_end))
T = pd.concat(rows)
# fold cut from the pooled training span, as in the screen
cutd = {}
frames = {}
for s in S.PAIRS:
    frames[s] = S.pair_frame(s)
for f in folds:
    tr_end = f["test_start"] - pd.Timedelta(minutes=15 * S.PURGE)
    tr = pd.concat([d[(d.index >= f["train_start"]) & (d.index < tr_end)] for d in frames.values()])
    cutd[f["fold_id"]] = float(np.nanquantile(tr.gap, 0.9))
T["top"] = T.gap >= T.fold.map(cutd)
out = {"per_pair_level": lev}
for era in ("early", "late"):
    e = T[(T.era == era) & T.top]
    r = {"n": int(len(e)), "mean_gap_bp": round(float(e.gap.mean() * 1e4), 1),
         "jump_close_to_next_open_bp": round(float(e.jump.mean() * 1e4), 1)}
    for h in S.H:
        r[f"h{h}"] = {k: round(float(e[f"{k}_{h}"].mean() * 1e4), 1) for k in ("r", "ro", "rg")}
    # by trade tercile, from the next open, h4
    q = e.trades.rank(pct=True)
    r["ro_h4_by_trades_tercile"] = {n: round(float(e[f"ro_4"][(q > a) & (q <= b)].mean() * 1e4), 1)
                                    for n, a, b in (("low", 0, 1/3), ("mid", 1/3, 2/3), ("high", 2/3, 1))}
    out[era] = r
(S.OUT / "audit_fill.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("early", "late")}))
