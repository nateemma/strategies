"""088 exit post-or-take screen (specs/088-exit-post-or-take, research/exit_pot/preregistration.json).

At each MX exit post (086), would selling now as a taker have beaten posting? Kraken signed trade flow (buyer- vs
seller-initiated volume from the public trade history) in the minutes before the decision is the new information.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_pot.pot decisions|fetch|verify|features|check|screen

Windows of trades are fetched around every decision ([time - 30 min, time + 16 min)) into
user_data/data/external/kraken/pot_windows (not committed; hashes in out/manifest.json). A decision is made when its
1-minute candle closes (time + 60 s); features use only trades printed before that.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

from research.kraken_mx import mx
from research.kraken_mx import rest
from research.venue_kraken import tiers as TI

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
OUT = HERE / "out"
WIN = DATA / "external" / "kraken" / "pot_windows"
BEFORE, AFTER = pd.Timedelta(minutes=30), pd.Timedelta(minutes=16)
F15_END = pd.Timestamp(mx.F.F15["test_end"], tz="UTC") + pd.Timedelta(days=1)
PERIODS = ("wf", "y22", "f15")
TIME_REASONS = {"unclog_12h", "unclog_1d", "max_hold"}
FEATS = ["bal_1", "bal_5", "bal_15", "lcount_5", "vol_15", "ret_1", "dist_bp", "is_tp", "is_time"]
CANDLE = ["c_ret_1", "c_range_1", "c_ret_5", "dist_bp", "is_tp", "is_time"]
WALLET = 10000.0


def _rel(p: Path) -> str:
    return str(p.relative_to(STRAT.parents[1]))


# ---- decisions and labels -----------------------------------------------------------------------------------------
def _decisions_book(p: str, s: int) -> tuple[list, int]:
    b = mx.BOOK[p].format(s=s)
    t, ev = mx.M1.trades(b), mx._events(b)
    w = TI.with_tiers(t)
    rows, replaced = [], 0
    for i, r in t.iterrows():
        es = ev.get((r.pair, r.open_date.isoformat()), [])
        if r.exit_reason in mx.NOT_CUSTOM:
            replaced += int(any(e["event"] == "post" for e in es))
            continue
        fi = [e for e in es if e["event"] == "fill"]
        fb = [e for e in es if e["event"] == "fallback_fill"]
        if not fi and not fb:
            raise SystemExit(f"REFUSED: custom exit without fill or fallback fill: {b} {r.pair} {r.open_date}")
        pt = fi[-1]["order_time"] if fi else next(e["post_time"] for e in reversed(es) if e["event"] == "fallback")
        post = next(e for e in es if e["event"] == "post" and e["time"] == pt)
        if fi:
            out = "same_price_taker" if rest._late(fi[-1], 15) and rest._same_price(es, fi[-1]) else "maker"  # MX rest 15
            fill = fi[-1]
        else:
            out, fill = "fallback", fb[-1]
        fm, ft, sp = float(w.at[i, "f_maker"]), float(w.at[i, "f_taker"]), TI.SPREAD
        c, px = float(post["close"]), float(fill["price"])
        post_net = 1e4 * (px / c - 1) - 1e4 * (fm if out == "maker" else ft + sp)
        take_net = -1e4 * (ft + sp)
        amount = float(r.stake_amount) / float(r.open_rate)
        era = r.era if p == "wf" else ("2022" if p == "y22" else "f15")
        rows.append({"id": f"{p}_{s}_{r.pair.replace('/', '')}_{pd.Timestamp(pt):%Y%m%dT%H%M}", "period": p, "era": era,
                     "seed": s, "fold_id": r.fold_id, "pair": r.pair, "open_date": r.open_date.isoformat(), "time": pt,
                     "reason": r.exit_reason, "close": c, "post": float(post["price"]), "tick": float(post["tick"]),
                     "outcome": out, "fill_price": px, "fill_at": fill["at"], "amount": amount, "f_maker": fm,
                     "f_taker": ft, "post_net_bp": post_net, "take_net_bp": take_net, "saving_bp": take_net - post_net,
                     "saving_usd": (take_net - post_net) / 1e4 * amount * c})
    n_custom = int((~t.exit_reason.isin(mx.NOT_CUSTOM)).sum())
    assert len(rows) == n_custom, (b, len(rows), n_custom)
    return rows, replaced


def decisions() -> int:
    rows, info, bound = [], {}, json.loads((mx.OUT / "bound.json").read_text())
    ok = True
    for p in PERIODS:
        for s in mx.SEEDS:
            r, rep = _decisions_book(p, s)
            rows += r
            d = pd.DataFrame(r)
            fb = d[d.outcome == "fallback"]
            usd = float((fb.amount * (fb.close - fb.fill_price)).sum())
            ref = bound["seeds"][str(s)][p]["fallback_cost_usd"]
            rec_ok = abs(usd - ref) <= 0.01 * max(abs(ref), 1.0)
            ok &= rec_ok
            info[f"{p}_s{s}"] = {"decisions": len(r), "replaced_by_stop_or_roi": rep,
                                 "outcomes": d.outcome.value_counts().to_dict(),
                                 "fallback_usd": round(usd, 1), "bound_fallback_usd": ref, "reconciles": bool(rec_ok)}
            print(p, s, info[f"{p}_s{s}"])
    df = pd.DataFrame(rows)
    assert df.id.is_unique, "decision ids not unique"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "decisions.csv", index=False)
    (OUT / "decisions_info.json").write_text(json.dumps({"books": info, "reconciles": bool(ok)}, indent=1) + "\n")
    print("decisions", len(df), "reconcile", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _dec() -> pd.DataFrame:
    d = pd.read_csv(OUT / "decisions.csv")
    d["time"] = pd.to_datetime(d.time, utc=True)
    d["sym"] = d.pair.str.split("/").str[0]
    d["wid"] = d.sym + "_" + d.time.dt.strftime("%Y%m%dT%H%M")
    return d


# ---- trade windows ------------------------------------------------------------------------------------------------
def _wpath(sym: str, wid: str) -> Path:
    return WIN / f"{sym}USD" / f"{wid}.parquet"


def _fetch_window(ex, mid: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
    since, rows, end_s = int(start.timestamp() * 1e9), [], end.timestamp()
    for _ in range(200):
        for k in range(8):
            try:
                res = ex.publicGetTrades({"pair": mid, "since": str(since), "count": 1000})["result"]
                break
            except Exception as e:                      # noqa: BLE001 -- transient network / rate limit
                print("  retry", type(e).__name__, str(e)[:100], flush=True)
                _time.sleep(5 * (k + 1))
        else:
            return None
        tr = next((v for kk, v in res.items() if kk != "last"), [])
        rows += [(float(x[2]), float(x[0]), float(x[1]), x[3], x[4], int(x[6])) for x in tr]
        nxt = int(res["last"])
        if not tr or float(tr[-1][2]) >= end_s or nxt <= since:
            done = bool(tr) and float(tr[-1][2]) >= end_s
            if not done and not tr:          # nothing after the cursor: the window is complete only if it is in the past
                done = end < pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)
            if not done:
                return None
            break
        since = nxt
    else:
        return None
    w = pd.DataFrame(rows, columns=["ts", "price", "volume", "side", "otype", "trade_id"]).drop_duplicates("trade_id")
    return w[(w.ts >= start.timestamp()) & (w.ts < end_s)].sort_values(["ts", "trade_id"]).reset_index(drop=True)


def fetch(syms: list | None = None) -> int:
    import ccxt

    d = _dec()
    if (d.time + AFTER).max() > F15_END:
        raise SystemExit("REFUSED: a window would read past the f15 test end (f16 is blind until 2027-02-15)")
    u = d.drop_duplicates("wid")[["sym", "wid", "time"]]
    if syms:
        u = u[u.sym.isin(syms)]
    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 30000})
    ex.rateLimit = 1100
    ex.load_markets()
    todo = [r for r in u.itertuples() if not _wpath(r.sym, r.wid).exists()]
    print(f"windows: {len(u)}, to fetch: {len(todo)}", flush=True)
    bad = []
    for n, r in enumerate(todo, 1):
        w = _fetch_window(ex, ex.market(f"{r.sym}/USD")["id"], r.time - BEFORE, r.time + AFTER)
        if w is None:
            bad.append(r.wid)
        else:
            f = _wpath(r.sym, r.wid)
            f.parent.mkdir(parents=True, exist_ok=True)
            w.to_parquet(f, index=False)
        if n % 50 == 0:
            print(f"  {n}/{len(todo)} {r.wid} incomplete {len(bad)}", flush=True)
    _manifest(u, bad)
    print("fetch done; incomplete", len(bad))
    return 0


def _manifest(u: pd.DataFrame, bad: list) -> None:
    m = {"source": "Kraken public Trades (/0/public/Trades, no keys): price, volume, time, side (taker), order type, id",
         "window": "[decision minute - 30 min, decision minute + 16 min)", "dir": _rel(WIN), "windows": {},
         "incomplete": sorted(bad)}
    for r in u.itertuples():
        f = _wpath(r.sym, r.wid)
        if f.exists():
            w = pd.read_parquet(f)
            m["windows"][r.wid] = {"rows": int(len(w)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                   "fetched": pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").isoformat()}
    (OUT / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


def _win(sym: str, wid: str) -> pd.DataFrame | None:
    f = _wpath(sym, wid)
    return pd.read_parquet(f) if f.exists() else None


# ---- verification against the 1-minute bars ------------------------------------------------------------------------
def _bars(sym: str, period: str) -> pd.DataFrame:
    d = DATA / ("kraken_f15" if period == "f15" else "kraken_priced") / f"{sym}_USDT-1m.feather"
    return pd.read_feather(d).set_index("date")


def _agg1m(w: pd.DataFrame) -> pd.DataFrame:
    if w.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    t = pd.to_datetime(w.ts, unit="s", utc=True).dt.floor("1min")
    g = w.groupby(t.values)
    a = pd.DataFrame({"open": g.price.first(), "high": g.price.max(), "low": g.price.min(), "close": g.price.last(),
                      "volume": g.volume.sum()})
    a.index = pd.DatetimeIndex(a.index, tz="UTC") if a.index.tz is None else a.index
    return a


def verify() -> int:
    d = _dec().drop_duplicates("wid")
    res, bars = {}, {}
    worst = []
    for r in d.itertuples():
        w = _win(r.sym, r.wid)
        if w is None:
            continue
        key = (r.sym, "f15" if r.period == "f15" else "arc")
        if key not in bars:
            bars[key] = _bars(r.sym, r.period)
        b = bars[key]
        b = b[(b.index >= r.time - BEFORE) & (b.index < r.time + AFTER) & (b.volume > 0)]
        a = _agg1m(w).reindex(b.index)
        ok = ((a[["open", "high", "low", "close"]].sub(b[["open", "high", "low", "close"]]).abs()
               .div(b[["open", "high", "low", "close"]]) <= 1e-6).all(axis=1)
              & ((a.volume - b.volume).abs() <= 0.01 * b.volume))
        e = res.setdefault(r.era, {"minutes": 0, "agree": 0})
        e["minutes"] += int(len(b))
        e["agree"] += int(ok.sum())
        if (~ok).any() and len(worst) < 10:
            m = ok[~ok].index[0]
            worst.append({"wid": r.wid, "minute": m.isoformat(), "prints": a.loc[m].to_dict(), "bar": b.loc[m].to_dict()})
    for e in res.values():
        e["share"] = round(e["agree"] / max(1, e["minutes"]), 5)
    tot = sum(e["agree"] for e in res.values()) / max(1, sum(e["minutes"] for e in res.values()))
    out = {"by_era": res, "share": round(tot, 5), "pass": bool(tot >= 0.99 and all(e["share"] >= 0.99 for e in res.values())),
           "examples": worst}
    (OUT / "verify.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("by_era", "share", "pass")}))
    return 0 if out["pass"] else 1


# ---- features -----------------------------------------------------------------------------------------------------
def _bal(x: pd.DataFrame) -> float:
    b, s = x.volume[x.side == "b"].sum(), x.volume[x.side == "s"].sum()
    return float((b - s) / (b + s)) if b + s > 0 else 0.0


def feature_row(w: pd.DataFrame, t: pd.Timestamp, close: float, post: float, reason: str) -> dict:
    """features for a decision whose 1-minute candle opens at t: only trades printed before t + 60 s"""
    end = t.timestamp() + 60
    w = w[w.ts < end]
    win = {k: w[w.ts >= end - 60 * k] for k in (1, 5, 15)}
    a = _agg1m(w[w.ts >= end - 60 * 30])
    idx = pd.date_range(t - pd.Timedelta(minutes=29), t, freq="1min", tz="UTC")
    cl = a.close.reindex(idx).ffill()
    lr = np.log(cl).diff().iloc[-14:]
    m = win[1]
    return {"bal_1": _bal(win[1]), "bal_5": _bal(win[5]), "bal_15": _bal(win[15]),
            "lcount_5": float(np.log1p(len(win[5]))), "vol_15": float(lr.std()) if lr.notna().sum() >= 2 else 0.0,
            "ret_1": float(m.price.iloc[-1] / m.price.iloc[0] - 1) if len(m) else 0.0,
            "dist_bp": 1e4 * (post - close) / close, "is_tp": float(reason == "take_profit"),
            "is_time": float(reason in TIME_REASONS), "n_trades_15": int(len(win[15])), "empty_1": int(len(m) == 0)}


def _candle(b: pd.DataFrame, t: pd.Timestamp) -> dict:
    r = b.loc[t] if t in b.index else None
    p5 = b.close.asof(t - pd.Timedelta(minutes=5)) if len(b) else np.nan
    if r is None:
        return {"c_ret_1": 0.0, "c_range_1": 0.0, "c_ret_5": 0.0}
    return {"c_ret_1": float(r.close / r.open - 1), "c_range_1": float(r.high / r.low - 1),
            "c_ret_5": float(r.close / p5 - 1) if p5 == p5 and p5 else 0.0}


def features() -> int:
    d = _dec()
    rows, miss, bars, trunc_bad = [], [], {}, 0
    for r in d.itertuples():
        w = _win(r.sym, r.wid)
        if w is None:
            miss.append({"id": r.id, "why": "no window"})
            continue
        f = feature_row(w, r.time, r.close, r.post, r.reason)
        g = feature_row(w[w.ts < r.time.timestamp() + 60], r.time, r.close, r.post, r.reason)   # truncation test
        trunc_bad += int(any(not (f[k] == g[k] or (f[k] != f[k] and g[k] != g[k])) for k in f))
        key = (r.sym, "f15" if r.period == "f15" else "arc")
        if key not in bars:
            bars[key] = _bars(r.sym, r.period)
        rows.append({"id": r.id, **f, **_candle(bars[key], r.time)})
    pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)
    (OUT / "features_info.json").write_text(json.dumps({"rows": len(rows), "missing": miss, "truncation_changes": trunc_bad},
                                                       indent=1) + "\n")
    print("features", len(rows), "missing", len(miss), "truncation changes", trunc_bad)
    return 0


# ---- instrument ---------------------------------------------------------------------------------------------------
def check() -> int:
    d = _dec()
    fi = json.loads((OUT / "features_info.json").read_text())
    ver = json.loads((OUT / "verify.json").read_text())
    dec = json.loads((OUT / "decisions_info.json").read_text())
    have = set(pd.read_csv(OUT / "features.csv").id)
    present = {e: round(float(g.id.isin(have).mean()), 4) for e, g in d.groupby("era")}
    out = {"windows_present_by_era": present, "present_ok": all(v >= 0.98 for v in present.values()),
           "verify_pass": ver["pass"], "verify_share": ver["share"], "truncation_changes": fi["truncation_changes"],
           "decisions_reconcile": dec["reconciles"],
           "decisions": {k: v["decisions"] for k, v in dec["books"].items()}}
    out["pass"] = bool(out["present_ok"] and out["verify_pass"] and out["truncation_changes"] == 0
                       and out["decisions_reconcile"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    print("instrument", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


# ---- screen -------------------------------------------------------------------------------------------------------
def _prereg_committed() -> bool:
    f = "research/exit_pot/preregistration.json"
    log = subprocess.run(["git", "log", "--oneline", "--", f], cwd=STRAT, capture_output=True, text=True).stdout.strip()
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=STRAT).returncode == 0
    return bool(log) and clean


def _fit(kind: str, X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    m = (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)) if kind != "tree3"
         else DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=0))
    return m.fit(X, y)


def _u(k: int, i: str) -> float:
    return int(hashlib.sha256(f"088|{k}|{i}".encode()).hexdigest()[:12], 16) / 16 ** 12


def _score(test: pd.DataFrame, take: np.ndarray, era: str, bound: dict) -> dict:
    n = len(test)
    usd = float(test.saving_usd[take].sum())
    yrs = TI.YEARS.get(era)
    pts = 100 * usd / WALLET / yrs if yrs else 100 * usd / WALLET
    return {"n": n, "take_share": round(float(take.mean()), 4) if n else 0.0, "usd_saved": round(usd, 1),
            "bp_per_exit": round(float(test.saving_bp[take].sum()) / max(1, n), 2), "pts": round(pts, 3),
            "bound_share": round(pts / bound[era], 3) if era in bound else None,
            "acc": round(float(((take) == (test.outcome != "maker").to_numpy()).mean()), 4) if n else None}


SPLITS = {"fit_a": (("2022",), "early"), "fit_b": (("2022", "early"), "late"), "fit_c": (("2022", "early", "late"), "f15")}


def screen() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no savings read")
        return 1
    if not _prereg_committed():
        print("REFUSED: research/exit_pot/preregistration.json is not committed (or has uncommitted changes)")
        return 1
    bound = json.loads((mx.OUT / "bound.json").read_text())["seeds"]["1"]["wf"]["bound_pts"]
    d = _dec().merge(pd.read_csv(OUT / "features.csv"), on="id", how="left")
    d["y"] = (d.outcome != "maker").astype(int)
    res = {"basis": "dollars saved by taking at the decision close instead of posting, Kraken net (086 fees, 2 bp taker "
                    "spread), summed over the test period's custom exits; points/yr = $ / 10,000 / period years x 100 "
                    "(f15: % of the wallet over 90 days). Missing features -> post (saving 0).", "splits": {}}
    for sp, (tr_eras, te) in SPLITS.items():
        for s in mx.SEEDS:
            train = d[(d.seed == 1) & d.era.isin(tr_eras) & d.bal_1.notna()]
            test = d[(d.seed == s) & (d.era == te)].reset_index(drop=True)
            cut = test.time.min() - pd.Timedelta(days=1)
            train = train[train.time < cut]
            ok = test.bal_1.notna().to_numpy()
            ms = {}
            for name, cols, kind in (("logit", FEATS, "logit"), ("tree3", FEATS, "tree3"), ("candle", CANDLE, "logit")):
                m = _fit(kind, train[cols].to_numpy(), train.y.to_numpy())
                mf, mm = train.saving_bp[train.y == 1].mean(), train.saving_bp[train.y == 0].mean()
                p = np.zeros(len(test))
                p[ok] = m.predict_proba(test.loc[ok, cols].to_numpy())[:, 1]
                take = ok & (p * mf + (1 - p) * mm > 0)
                ms[name] = _score(test, take, te, bound)
                if name == "logit":
                    q = float(take.mean())
                    ms["logit"]["coef"] = dict(zip(cols, np.round(m[-1].coef_[0], 3).tolist()))
                    ms["logit"]["train_n"], ms["logit"]["train_fallbacks"] = int(len(train)), int(train.y.sum())
            ms["random"] = [_score(test, np.array([_u(k, i) < q for i in test.id]), te, bound)["usd_saved"]
                            for k in range(10)]
            ms["oracle_usd"] = round(float(test.saving_usd.clip(lower=0).sum()), 1)
            res["splits"][f"{sp}_s{s}"] = {"train": list(tr_eras), "test": te, **ms}
    cond = {}
    for sp in ("fit_a", "fit_b"):
        r = res["splits"][f"{sp}_s1"]
        thr = 0.14 if r["test"] == "early" else 0.38
        cond[sp] = {"pts_ge_threshold": r["logit"]["pts"] >= thr, "beats_candle": r["logit"]["usd_saved"] > r["candle"]["usd_saved"],
                    "beats_all_random": all(r["logit"]["usd_saved"] > x for x in r["random"])}
    res["conditions"] = cond
    res["verdict"] = "PASS" if all(all(v.values()) for v in cond.values()) else "STOP"
    (OUT / "screen.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, r in res["splits"].items():
        print(k, r["test"], "logit", {x: r["logit"][x] for x in ("n", "take_share", "usd_saved", "pts", "bound_share")},
              "tree3", r["tree3"]["pts"], "candle", r["candle"]["pts"], "random max $", max(r["random"]), "oracle $", r["oracle_usd"])
    print("conditions", cond)
    print("verdict", res["verdict"])
    return 0


if __name__ == "__main__":
    a = sys.argv[1]
    fn = {"decisions": decisions, "fetch": lambda: fetch(sys.argv[2:] or None), "verify": verify, "features": features,
          "check": check, "screen": screen}[a]
    raise SystemExit(fn())
