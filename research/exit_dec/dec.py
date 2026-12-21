"""090 exit-decision models, phase A screen (specs/090-exit-decision-models; research/exit_dec/preregistration.json).

For three exit rules of HE2+S25+MX -- take-profit (TP), the 12 h / 24 h time exits (TIME), the post-grace -5 % cut
(CUT) -- a simple model chooses "hold" vs "exit as the rule says" at the decision minute. Labels come from study 089's
committed runs (book vs rule-off, matched trade by trade, pair-consistent); no backtest is run here.

    labels    decisions + labels from 089; must reproduce 089's pair-consistent bound
    features  facts known at the decision minute (1-minute pair bars, 15-minute BTC bars, the trade's own history)
    check     instrument (labels reproduce, rows complete, truncation 0, embargo) -> out/instrument.json
    screen    expanding per-fold forward fits, placebos, PASS / STOP per decision point -> out/screen.json

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_dec.dec labels|features|check|screen
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
OUT = HERE / "out"
PREREG = "research/exit_dec/preregistration.json"
POINTS = {"TP": "TPX", "TIME": "TMX", "CUT": "HAX"}
PERIODS = ("y22", "wf", "f15")
SEEDS = (1, 2)
EMBARGO = pd.Timedelta(days=10)
MIN_EACH = 30
M1 = timedelta(minutes=1)
CANDLE = ["p_ret_1", "p_ret_5", "p_ret_15", "p_ret_60", "p_ret_240", "p_rng_15", "p_rng_60", "b_ret_15", "b_ret_60",
          "b_ret_240"]
STATE = ["ret_now", "age_h", "peak_ret", "from_peak", "is_1d", "crash", "bear"]
FEATS = CANDLE + STATE
WALLET = 10000.0


# ---- pure helpers (tested in test_dec.py) ---------------------------------------------------------------------------
def last_bar(point: str, t, close_date) -> pd.Timestamp:
    """the last 1-minute bar (by open time) whose close is known at the decision.
    TP / TIME: the MX post's own bar (opens at t, decided at its close). CUT: the stop triggers inside the bar that
    opens at the trade's close time, so only bars before it are known."""
    return pd.Timestamp(close_date) - M1 if point == "CUT" else pd.Timestamp(t)


def facts(bars: pd.DataFrame, btc: pd.DataFrame, r: dict) -> dict:
    """facts at the decision from data with bar open <= L (pair, 1 m) and bar close <= L + 1 min (BTC, 15 m)"""
    L = last_bar(r["point"], r["t"], r["close_date"])
    b = bars[bars.index <= L]
    c = b.close
    cl = float(c.iloc[-1])

    def ret(k: int) -> float:
        x = c.asof(L - timedelta(minutes=k)) if len(c) and c.index[0] <= L - timedelta(minutes=k) else np.nan
        return float(cl / x - 1) if x == x and x else np.nan

    def rng(k: int) -> float:
        w = b[b.index > L - timedelta(minutes=k)]
        return float(w.high.max() / w.low.min() - 1) if len(w) else np.nan

    bb = btc[btc.index + timedelta(minutes=15) <= L + M1].close
    bret = {k: float(bb.iloc[-1] / bb.iloc[-1 - k // 15] - 1) if len(bb) > k // 15 else np.nan for k in (15, 60, 240)}
    o = pd.Timestamp(r["open_date"])
    seg = c[c.index >= o.floor("1min")]
    ret_now = cl / float(r["open_rate"]) - 1
    peak = (float(seg.max()) if len(seg) else cl) / float(r["open_rate"]) - 1
    return {"p_ret_1": ret(1), "p_ret_5": ret(5), "p_ret_15": ret(15), "p_ret_60": ret(60), "p_ret_240": ret(240),
            "p_rng_15": rng(15), "p_rng_60": rng(60), "b_ret_15": bret[15], "b_ret_60": bret[60], "b_ret_240": bret[240],
            "ret_now": ret_now, "age_h": (L + M1 - o).total_seconds() / 3600.0, "peak_ret": peak,
            "from_peak": (1 + ret_now) / (1 + peak) - 1, "is_1d": float(r["reason"] == "unclog_1d"),
            "crash": float(r["crash"]), "bear": float(r["bear"])}


def chooser_gain(d: pd.DataFrame, hold: np.ndarray) -> np.ndarray:
    """per-decision gain of a chooser, pair-consistent: decisions in open order per key (period|fold|pair); a decision
    opening while an earlier held trade on that key is still open is skipped (its base net is inside that label)"""
    g = np.zeros(len(d))
    hold = np.asarray(hold, dtype=bool)
    for _, idx in d.groupby("key", sort=False).indices.items():
        until = None
        for i in idx[np.argsort(d.open_date.to_numpy()[idx], kind="stable")]:
            if until is not None and d.open_date.iat[i] < until:
                continue
            if hold[i]:
                g[i] = d.label.iat[i]
                until = d.hold_close.iat[i]
    return g


def train_mask(known_at: pd.Series, start: pd.Timestamp) -> pd.Series:
    """a decision may train a model for a fold starting at `start` only if its whole outcome was known 10 days before"""
    return known_at < start - EMBARGO


def pts(usd: float, era: str) -> float:
    from research.venue_kraken.tiers import YEARS

    return 100.0 * usd / WALLET / (YEARS[era] if era in YEARS else 1.0)


# ---- labels ---------------------------------------------------------------------------------------------------------
def _ts(x) -> pd.Series:
    return pd.to_datetime(x, utc=True)


def _post_minute(es: list) -> str:
    fi = [e for e in es if e["event"] == "fill"]
    if fi:
        return fi[-1]["order_time"]
    return next(e["post_time"] for e in reversed(es) if e["event"] == "fallback")


def _book_labels(point: str, p: str, s: int) -> pd.DataFrame:
    from research.exit_bound import xb
    from research.kraken_mx import mx

    v = POINTS[point]
    _, reasons = xb.POINT[v]
    b0 = xb.MX0["BOOK"][p].format(s=s)
    with xb.use(None):
        bw, ev = xb._net(b0), mx._events(b0)
    with xb.use(v):
        w = xb._net(mx.BOOK[p].format(s=s))
    m = xb._match(bw, w)
    m["o"], m["c"], m["cv"] = _ts(m.open_date), _ts(m.close_date), _ts(m.close_date_v)
    m["key"] = p + "|" + m.fold_id + "|" + m.pair
    rows = []
    for r in m[m.exit_reason.isin(reasons)].itertuples():
        matched = r.net_v == r.net_v
        g = m[m.key == r.key]
        bl = g[(g.o >= r.c) & (g.o < r.cv)] if matched else g.iloc[:0]
        t = None if point == "CUT" else _post_minute(ev[(r.pair, r.o.isoformat())])
        era = r.era if p == "wf" else ("2022" if p == "y22" else "f15")
        rows.append({"id": f"{point}_{p}_{s}_{r.pair.replace('/', '')}_{r.o:%Y%m%dT%H%M}", "point": point, "period": p,
                     "era": era, "seed": s, "fold_id": r.fold_id, "pair": r.pair, "key": r.key, "open_date": r.o,
                     "open_rate": float(r.open_rate), "reason": r.exit_reason, "t": t, "close_date": r.c,
                     "exit_net": float(r.net), "hold_net": float(r.net_v) if matched else np.nan,
                     "hold_close": r.cv if matched else pd.NaT, "blocked_n": int(len(bl)),
                     "blocked_net": float(bl.net.sum()), "stake": float(r.stake_amount), "matched": bool(matched),
                     "known_at": max([r.c] + ([r.cv] if matched else []) + bl.c.tolist())})
    d = pd.DataFrame(rows)
    d["label"] = d.hold_net - d.exit_net - d.blocked_net
    return d


def labels() -> int:
    bound = json.loads((STRAT / "research/exit_bound/out/bound.json").read_text())["points"]
    parts, info, ok = [], {}, True
    for point in POINTS:
        for p in PERIODS:
            for s in SEEDS:
                d = _book_labels(point, p, s)
                parts.append(d)
                mm = d[d.matched].reset_index(drop=True)
                g = chooser_gain(mm, (mm.label > 0).to_numpy())
                ref = bound[point]["seeds"][str(s)][p]["bound_pts"]
                if p == "wf":
                    got = {e: round(pts(float(g[(mm.era == e).to_numpy()].sum()), e), 2) for e in ("early", "late")}
                    good = all(abs(got[e] - ref[e]) <= 0.01 + 1e-9 for e in got)
                else:
                    got = round(pts(float(g.sum()), "x"), 2)
                    good = abs(got - ref) <= 0.01 + 1e-9                 # 089 = difference of two 2-dp figures
                ok &= good
                info[f"{point}_{p}_s{s}"] = {"decisions": int(len(d)), "matched": int(d.matched.sum()),
                                             "reproduced_bound_pts": got, "bound_089": ref, "reproduces": bool(good)}
                print(point, p, s, info[f"{point}_{p}_s{s}"])
    df = pd.concat(parts, ignore_index=True)
    assert df.id.is_unique, "decision ids not unique"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "labels.csv", index=False)
    (OUT / "labels_info.json").write_text(json.dumps({"books": info, "reproduces": bool(ok)}, indent=1) + "\n")
    print("labels", len(df), "reproduce 089", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _labels() -> pd.DataFrame:
    d = pd.read_csv(OUT / "labels.csv")
    for k in ("open_date", "t", "close_date", "hold_close", "known_at"):
        d[k] = _ts(d[k])
    return d


# ---- features -------------------------------------------------------------------------------------------------------
def _flags(p: str) -> set:
    f = STRAT / "research/kraken_crash" / ("flags_A1_f15.json" if p == "f15" else "flags_A1.json")
    return set(_ts(json.loads(f.read_text())["flagged"]))


def _btc(p: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / ("kraken_f15" if p == "f15" else "kraken_priced") / "BTC_USDT-15m.feather")
    d["date"] = _ts(d["date"])
    return d.set_index("date").sort_index()


def _bear_days(btc: pd.DataFrame) -> set:
    """UTC days whose previous daily close is below the 200-day average of daily closes up to it (as _crash_hold)"""
    c = btc.close.resample("1D").last().dropna()
    prev = (c < c.rolling(200).mean()).shift(1, fill_value=False)
    return {t.date() for t, b in prev.items() if b}


def _pair_bars(sym: str, p: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / ("kraken_f15" if p == "f15" else "kraken_priced") / f"{sym}_USDT-1m.feather")
    d["date"] = _ts(d["date"])
    return d.set_index("date").sort_index()


def features() -> int:
    d = _labels()
    d = d.drop_duplicates(["point", "period", "pair", "open_date"])        # seed 2 shares most trades: one row per trade
    src = {g: (_flags(g), _btc(g)) for g in ("y22", "f15")}
    src["wf"] = src["y22"]
    bear = {g: _bear_days(src[g][1]) for g in src}
    bars, rows, trunc_n, trunc_bad = {}, [], {k: 0 for k in POINTS}, 0
    for r in d.itertuples():
        g = "f15" if r.period == "f15" else "arc"
        sym = r.pair.split("/")[0]
        if (sym, g) not in bars:
            bars[(sym, g)] = _pair_bars(sym, r.period)
        L = last_bar(r.point, r.t, r.close_date)
        sig = r.open_date.floor("15min") - timedelta(minutes=15)
        rec = {"point": r.point, "t": r.t, "close_date": r.close_date, "open_date": r.open_date, "open_rate": r.open_rate,
               "reason": r.reason, "crash": sig in src[r.period][0], "bear": L.date() in bear[r.period]}
        f = facts(bars[(sym, g)], src[r.period][1], rec)
        b, bt = bars[(sym, g)], src[r.period][1]                        # truncation test on every decision
        f2 = facts(b[b.index <= L], bt[bt.index + timedelta(minutes=15) <= L + M1], rec)
        trunc_bad += int(any(not (f[k] == f2[k] or (f[k] != f[k] and f2[k] != f2[k])) for k in f))
        trunc_n[r.point] += 1
        rows.append({"point": r.point, "period": r.period, "pair": r.pair, "open_date": r.open_date, **f})
    x = pd.DataFrame(rows)
    nan = {k: int(x[k].isna().sum()) for k in FEATS if x[k].isna().any()}
    x.to_csv(OUT / "features.csv", index=False)
    info = {"rows": int(len(x)), "truncation_tested": trunc_n, "truncation_changes": trunc_bad, "nan_counts": nan,
            "note": "NaN facts (history shorter than the window) are set to 0 when fitting and scoring"}
    (OUT / "features_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
    return 0 if trunc_bad == 0 and sum(trunc_n.values()) == len(x) else 1


def _data() -> pd.DataFrame:
    d = _labels()
    x = pd.read_csv(OUT / "features.csv")
    x["open_date"] = _ts(x.open_date)
    d = d.merge(x, on=["point", "period", "pair", "open_date"], how="left", validate="many_to_one")
    d[FEATS] = d[FEATS].fillna(0.0)
    return d


# ---- folds and instrument -------------------------------------------------------------------------------------------
def _starts() -> dict:
    ev = STRAT / "evaluation/folds"
    st = {f["fold_id"]: _ts(f["test_start"]) for f in json.loads((ev / "plan_kn_he2s25mx_1m.json").read_text())["folds"]}
    st["f15"] = _ts(json.loads((ev / "plan_f15m_he2s25mx_1.json").read_text())["folds"][0]["test_start"])
    return st


def _test_folds() -> list:
    return [(f, "early" if int(f[1:]) <= 7 else "late") for f in sorted(k for k in _starts() if k != "f15")] + [("f15", "f15")]


def _test_rows(d: pd.DataFrame, point: str, fold: str, s: int) -> pd.DataFrame:
    q = (d.point == point) & (d.seed == s) & d.matched
    q &= (d.period == "f15") if fold == "f15" else ((d.period == "wf") & (d.fold_id == fold))
    return d[q].reset_index(drop=True)


def check() -> int:
    li = json.loads((OUT / "labels_info.json").read_text())
    fi = json.loads((OUT / "features_info.json").read_text())
    d = _data()
    st = _starts()
    leak = 0
    for f, _ in _test_folds():
        tr = d[(d.seed == 1) & d.matched & train_mask(d.known_at, st[f])]
        leak += int((tr.known_at >= st[f] - EMBARGO).sum() + (tr.open_date >= st[f]).sum())
    missing = int(d[FEATS].isna().any(axis=1).sum())
    out = {"labels_reproduce_089": li["reproduces"], "feature_rows": fi["rows"], "rows_without_features": missing,
           "truncation_tested": fi["truncation_tested"], "truncation_changes": fi["truncation_changes"],
           "embargo_violations": leak, "unmatched_decisions": {k: int((~g.matched).sum()) for k, g in d.groupby("point")}}
    out["pass"] = bool(li["reproduces"] and missing == 0 and fi["truncation_changes"] == 0 and leak == 0
                       and sum(fi["truncation_tested"].values()) == fi["rows"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0 if out["pass"] else 1


# ---- screen ---------------------------------------------------------------------------------------------------------
def _prereg_committed() -> bool:
    log = subprocess.run(["git", "log", "--oneline", "--", PREREG], cwd=STRAT, capture_output=True, text=True).stdout.strip()
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PREREG], cwd=STRAT).returncode == 0
    return bool(log) and clean


def _fit_hold(kind: str, tr: pd.DataFrame, te: pd.DataFrame, cols: list) -> tuple[np.ndarray, dict]:
    """hold mask for the test rows, or None (fold follows the rule) when training has < 30 of either outcome"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor

    y = tr.label.to_numpy() / tr.stake.to_numpy()
    pos = int((y > 0).sum())
    info = {"train_n": int(len(tr)), "train_pos": pos, "train_hold_share": round(pos / max(1, len(tr)), 4)}
    if pos < MIN_EACH or len(tr) - pos < MIN_EACH:
        return None, {**info, "fitted": False}
    if kind.startswith("tree"):
        m = DecisionTreeRegressor(max_depth=int(kind[-1]), min_samples_leaf=30, random_state=0).fit(tr[cols].to_numpy(), y)
        return m.predict(te[cols].to_numpy()) > 0 if len(te) else np.zeros(0, bool), {**info, "fitted": True}
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(tr[cols].to_numpy(), y > 0)
    mp, mn = float(y[y > 0].mean()), float(y[y <= 0].mean())
    p = m.predict_proba(te[cols].to_numpy())[:, 1] if len(te) else np.zeros(0)
    return p * mp + (1 - p) * mn > 0, {**info, "fitted": True}


def _u(point: str, k: int, i: str) -> float:
    return int(hashlib.sha256(f"090|{point}|{k}|{i}".encode()).hexdigest(), 16) / 2 ** 256


MODELS = {"logit": ("logit", FEATS), "tree3": ("tree3", FEATS), "tree2": ("tree2", FEATS),
          "candle": ("logit", CANDLE), "state": ("logit", STATE), "logit_2fit": ("logit", FEATS)}


def screen() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no gains read")
        return 1
    if not _prereg_committed():
        print(f"REFUSED: {PREREG} is not committed (or has uncommitted changes)")
        return 1
    d, st = _data(), _starts()
    era_start = {"early": st["f00"], "late": st["f08"], "f15": st["f15"]}
    bound = json.loads((STRAT / "research/exit_bound/out/bound.json").read_text())["points"]
    res = {"basis": "points/yr gained over the rule = 100 x $ gained / 10,000 / the half's years (f15: % over the fold); "
                    "$ = pair-consistent label summed over held decisions (089 Kraken net)", "points": {}}
    for point in POINTS:
        pr = res["points"].setdefault(point, {"models": {}})
        for name, (kind, cols) in MODELS.items():
            mr = pr["models"].setdefault(name, {})
            for s in SEEDS:
                folds, halves = {}, {}
                for f, era in _test_folds():
                    te = _test_rows(d, point, f, s)
                    start = era_start[era] if name == "logit_2fit" else st[f]
                    tr = d[(d.point == point) & (d.seed == 1) & d.matched & train_mask(d.known_at, start)]
                    hold, info = _fit_hold(kind, tr, te, cols)
                    hold = np.zeros(len(te), bool) if hold is None else hold
                    g = chooser_gain(te, hold)
                    fr = {**info, "n": int(len(te)), "hold_share": round(float(hold.mean()), 4) if len(te) else 0.0,
                          "gain_usd": round(float(g.sum()), 2)}
                    if name == "logit":
                        q = float(hold.mean()) if len(te) else 0.0
                        fr["placebo_usd"] = [round(float(chooser_gain(te, np.array([_u(point, k, i) < q for i in te.id])).sum()), 2)
                                             for k in range(10)]
                    folds[f] = fr
                for era in ("early", "late", "f15"):
                    fs = [folds[f] for f, e in _test_folds() if e == era]
                    usd = sum(x["gain_usd"] for x in fs)
                    n = sum(x["n"] for x in fs)
                    h = {"gain_pts": round(pts(usd, era), 3), "gain_usd": round(usd, 2), "n": n,
                         "hold_share": round(sum(x["hold_share"] * x["n"] for x in fs) / max(1, n), 4),
                         "folds_fitted": sum(x["fitted"] for x in fs), "folds": len(fs)}
                    ceil = bound[point]["seeds"][str(s)]["wf" if era != "f15" else "f15"]["bound_pts"]
                    ceil = ceil[era] if era != "f15" else ceil
                    h["ceiling_pts"], h["ceiling_share"] = ceil, round(h["gain_pts"] / ceil, 3) if ceil else None
                    if name == "logit":
                        pl = [round(pts(sum(x["placebo_usd"][k] for x in fs), era), 3) for k in range(10)]
                        h["placebo_pts"], h["beats_placebos"] = sorted(pl), int(sum(h["gain_pts"] > x for x in pl))
                    halves[era] = h
                mr[f"s{s}"] = {"halves": halves, "folds": folds}
        lg = pr["models"]["logit"]["s1"]["halves"]
        cond = {e: {"gain_positive": lg[e]["gain_pts"] > 0, "beats_6_of_10": lg[e]["beats_placebos"] >= 6,
                    "acting_1_99": 0.01 <= lg[e]["hold_share"] <= 0.99} for e in ("early", "late")}
        pr["conditions"] = cond
        pr["verdict"] = "PASS" if all(all(c.values()) for c in cond.values()) else "STOP"
        print(f"== {point} {pr['verdict']}")
        for name in MODELS:
            for s in SEEDS:
                h = pr["models"][name][f"s{s}"]["halves"]
                print(f"  {name:10s} s{s}", {e: (h[e]["gain_pts"], h[e]["hold_share"], h[e].get("beats_placebos")) for e in h})
    (OUT / "screen.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return 0


F16_START = pd.Timestamp("2026-12-07", tz="UTC")
CUT_MODEL = HERE / "models" / "cut_f16.json"


def freeze_cut() -> int:
    """f16 amendment 10: the primary form for CUT, minimum 15 per outcome, fitted ONCE on every seed-1 CUT decision
    whose outcome was known 10 days before f16; judged only on f16 decisions after 2027-02-15. Gains not computed."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    d = _data()
    tr = d[(d.point == "CUT") & (d.seed == 1) & d.matched & train_mask(d.known_at, F16_START)]
    y = tr.label.to_numpy() / tr.stake.to_numpy()
    assert (y > 0).sum() >= 15 and (y <= 0).sum() >= 15
    X = tr[FEATS].to_numpy()
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y > 0)
    m = {"point": "CUT", "features": FEATS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
         "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "mean_pos": float(y[y > 0].mean()),
         "mean_neg": float(y[y <= 0].mean()), "train_n": int(len(tr)), "train_pos": int((y > 0).sum()),
         "train_last_known": tr.known_at.max().isoformat(), "rule": "hold iff P x mean_pos + (1 - P) x mean_neg > 0",
         "note": "090 primary form (standardised logistic, C = 1, 17 facts), fitted once before f16; in-sample gains not computed"}
    CUT_MODEL.parent.mkdir(exist_ok=True)
    CUT_MODEL.write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({k: m[k] for k in ("train_n", "train_pos", "train_last_known")}))
    print("sha256", hashlib.sha256(CUT_MODEL.read_bytes()).hexdigest())
    return 0


ARM_MODELS = HERE / "models" / "arm"


def _logit_params(tr: pd.DataFrame) -> dict:
    """the screen's primary model as plain numbers (refit; deterministic), or fitted False below the minimum"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y = tr.label.to_numpy() / tr.stake.to_numpy()
    pos = int((y > 0).sum())
    info = {"train_n": int(len(tr)), "train_pos": pos}
    if pos < MIN_EACH or len(tr) - pos < MIN_EACH:
        return {"fitted": False, **info}
    X = tr[FEATS].to_numpy()
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y > 0)
    return {"fitted": True, **info, "features": FEATS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "mean_pos": float(y[y > 0].mean()),
            "mean_neg": float(y[y <= 0].mean()), "train_last_known": tr.known_at.max().isoformat()}


def hold_from(m: dict, x: np.ndarray) -> np.ndarray:
    if not m.get("fitted"):
        return np.zeros(len(x), bool)
    z = m["intercept"] + ((x - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"])
    p = 1 / (1 + np.exp(-z))
    return p * m["mean_pos"] + (1 - p) * m["mean_neg"] > 0


def freeze_arm() -> int:
    """per point (TP, TIME) and test fold (f00-f14, f15): the screen's primary model, frozen for the arm; check that the
    frozen numbers give exactly the screen's hold decisions (same gain per fold as out/screen.json)"""
    d, st = _data(), _starts()
    scr = json.loads((OUT / "screen.json").read_text())["points"]
    ARM_MODELS.mkdir(parents=True, exist_ok=True)
    ok, hashes = True, {}
    for point in ("TP", "TIME"):
        for f, _ in _test_folds():
            tr = d[(d.point == point) & (d.seed == 1) & d.matched & train_mask(d.known_at, st[f])]
            m = _logit_params(tr)
            p = ARM_MODELS / f"{point}_{f}.json"
            p.write_text(json.dumps(m, indent=1) + "\n")
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            for s in SEEDS:
                te = _test_rows(d, point, f, s)
                g = float(chooser_gain(te, hold_from(m, te[FEATS].to_numpy())).sum())
                ref = scr[point]["models"]["logit"][f"s{s}"]["folds"][f]["gain_usd"]
                ok &= abs(round(g, 2) - ref) <= 0.01
    (ARM_MODELS / "hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")
    print("frozen", len(hashes), "models; reproduce the screen per fold:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def freeze_f16() -> int:
    """f16 amendment 11: the KEPT arms' (TPD, TMD) models for f16 -- the screen's primary form, fitted ONCE on every
    seed-1 decision of the point whose outcome was known 10 days before f16. In-sample gains not computed."""
    d = _data()
    out = {}
    for point in ("TP", "TIME"):
        tr = d[(d.point == point) & (d.seed == 1) & d.matched & train_mask(d.known_at, F16_START)]
        m = _logit_params(tr)
        assert m["fitted"]
        p = ARM_MODELS / f"{point}_f16.json"
        p.write_text(json.dumps(m, indent=1) + "\n")
        out[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "train_n": m["train_n"],
                       "train_pos": m["train_pos"], "train_last_known": m["train_last_known"]}
    (ARM_MODELS / "hashes_f16.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"labels": labels, "features": features, "check": check, "screen": screen,
                      "freeze_cut": freeze_cut, "freeze_arm": freeze_arm, "freeze_f16": freeze_f16}[sys.argv[1]]())
