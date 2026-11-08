"""Rolling poles: is the market inside or outside the unit circle right now? (nnnc_first_uses.json round_4)

Two poles, both from the 30 days before the bar only:
  price     AR(1) with intercept on log close of bars with volume in (t - 30 days, t], by OLS, on every bar: phi and the
            Dickey-Fuller statistic df = (phi - 1) / se. |phi| < 1 mean-reverting, 1 a random walk, > 1 explosive.
  variance  GJR-GARCH(1,1) (garch.fit_one) per UTC day D on bars with volume in [D - 30 days, D), divided by a
            time-of-day scale from all bars with volume before D: alpha + gamma / 2 + beta, for the bars of day D.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.garch_pole fit [--workers 4]
    ... garch_pole test     tests A (blow-ups, crashes) and B (cs_aro's trades), written to garch_pole.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.rules_sandbox import garch as G
from research.rules_sandbox import manifest as M

HERE = Path(__file__).resolve().parent
OUT = M.DATA / "garch_pole"
RESULT = HERE / "garch_pole.json"
WINDOW = np.timedelta64(30, "D")
MIN_BARS = 1000
H = 96
DF_BUCKETS = (-np.inf, -2.86, -1.0, 0.0, np.inf)
POLE_BUCKETS = (-np.inf, 0.95, 0.99, 1.0, np.inf)


def price_pole(close: np.ndarray, volume: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    """phi and df on each bar with volume, from the (x = p[k-1], y = p[k]) pairs whose k is in (t - 30 days, t]."""
    keep = np.flatnonzero((volume > 0) & (close > 0))
    d = dates[keep]
    p = np.log(close[keep])
    p = p - p.mean()  # centred, so the running sums keep their precision
    x, y = np.r_[np.nan, p[:-1]], p
    cs = {k: np.r_[0.0, np.cumsum(np.nan_to_num(v))] for k, v in (("x", x), ("y", y), ("xx", x * x), ("xy", x * y), ("yy", y * y))}
    t = np.arange(len(p))
    lo = np.maximum(np.searchsorted(d, d - WINDOW, side="right"), 1)  # first k in the window; k >= 1 has an x
    n = (t + 1 - lo).astype(float)
    s = {k: v[t + 1] - v[lo] for k, v in cs.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        cxx = s["xx"] - s["x"] ** 2 / n
        cxy = s["xy"] - s["x"] * s["y"] / n
        cyy = s["yy"] - s["y"] ** 2 / n
        phi = cxy / cxx
        rss = np.maximum(cyy - phi * cxy, 0.0)
        se = np.sqrt(rss / (n - 2) / cxx)
        df = (phi - 1.0) / se
    bad = (n < MIN_BARS) | ~(cxx > 0)
    phi[bad], df[bad] = np.nan, np.nan
    return pd.DataFrame({"date": d, "phi": phi, "df": df})


def variance_pole(close: np.ndarray, volume: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    """One GJR fit per UTC day, from the 30 days before it; the pole is for that day's bars."""
    keep, r = G.returns(close, volume, dates)
    d, sl = dates[keep], G.slots(dates[keep])
    days = np.unique(d.astype("datetime64[D]"))
    ss, cnt, done, rows = np.zeros(96), np.zeros(96), 0, []
    for D in days[days >= days[0] + WINDOW]:
        hi = int(np.searchsorted(d, D.astype("datetime64[ns]")))
        np.add.at(ss, sl[done:hi], r[done:hi] ** 2)  # the scale grows with the bars before D only
        np.add.at(cnt, sl[done:hi], 1.0)
        done = hi
        lo = int(np.searchsorted(d, (D - WINDOW).astype("datetime64[ns]")))
        row = {"day": D, "n": hi - lo, "pole": np.nan, "converged": False}
        if hi - lo >= MIN_BARS:
            scale = np.where(cnt > 0, np.sqrt(ss / np.maximum(cnt, 1.0)), np.sqrt(ss.sum() / cnt.sum()))
            scale[~(scale > 0)] = np.sqrt(ss.sum() / cnt.sum())
            try:
                f = G.fit_one(r[lo:hi] / scale[sl[lo:hi]], 1)
                row.update(converged=f["converged"], alpha=f["alpha"], gamma=f["gamma"], beta=f["beta"], nu=f["nu"])
                if f["converged"]:
                    row["pole"] = f["alpha"] + f["gamma"] / 2.0 + f["beta"]
            except (ValueError, np.linalg.LinAlgError):
                pass
        rows.append(row)
    return pd.DataFrame(rows)


def _fit_job(pair: str) -> str:
    from research.rules_sandbox import cache as C

    b, vol, dates = C.load_bars(pair)
    stem = pair.replace("/", "_")
    price_pole(b.close, vol, dates).to_parquet(OUT / f"{stem}_price.parquet")
    v = variance_pole(b.close, vol, dates)
    v.to_parquet(OUT / f"{stem}_variance.parquet")
    return f"{pair}: {len(v)} days, variance pole on {v['pole'].notna().mean():.1%}, median {v['pole'].median():.4f}, >= 1 on {(v['pole'] >= 1).mean():.1%}"


def fit(workers: int) -> int:
    from research.rules_sandbox import cache as C

    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for line in ex.map(_fit_job, C.whitelist()):
            print(line, flush=True)
    return 0


def bar_frame(pair: str) -> pd.DataFrame:
    """Bars with volume: both poles, the targets, and the comparators (rolling, reversion), all as of the bar's close."""
    from research.rules_sandbox import cache as C

    b, vol, dates = C.load_bars(pair)
    stem = pair.replace("/", "_")
    keep, r = G.returns(b.close, vol, dates)
    d = dates[keep]
    lp = np.log(b.close[keep])
    c = np.r_[0.0, np.cumsum(r * r)]
    n, t = len(r), np.arange(len(r))
    last = np.full(n, np.nan)
    last[H - 1:] = c[H:] - c[:n - H + 1]  # bars t-95..t
    nxt = np.full(n, np.nan)
    nxt[:n - H] = c[H + 1:] - c[1:n - H + 1]  # bars t+1..t+96
    ret = np.full(n, np.nan)
    ret[:n - H] = lp[H:] - lp[:n - H]
    lo = np.searchsorted(d, d - WINDOW, side="right")
    month = (c[t + 1] - c[lo]) / (t + 1 - lo)
    f = pd.DataFrame({"date": d, "rolling": last / H, "z": np.log(nxt / last), "crash": ret <= -2.0 * np.sqrt(last),
                      "reversion": np.log(month / (last / H)), "has_next": ~np.isnan(ret)})
    pr = pd.read_parquet(OUT / f"{stem}_price.parquet")
    f = f.merge(pr, on="date", how="left")
    v = pd.read_parquet(OUT / f"{stem}_variance.parquet")[["day", "pole"]]
    f["day"] = f["date"].to_numpy().astype("datetime64[D]")
    f = f.merge(v, on="day", how="left").drop(columns="day")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    return f.assign(pair=pair)


def _rank_corr(sub: pd.DataFrame, a: str, b: str, partial_on: str | None = None) -> float:
    """Each pair's own percentile ranks, pooled; with partial_on, both are first residualised on that rank."""
    s = sub[[a, b, "pair"] + ([partial_on] if partial_on else [])].replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 50:
        return float("nan")
    ra, rb = (s.groupby("pair")[k].rank(pct=True).to_numpy() for k in (a, b))
    if partial_on:
        rc = s.groupby("pair")[partial_on].rank(pct=True).to_numpy()
        ra, rb = (v - np.polyval(np.polyfit(rc, v, 1), rc) for v in (ra, rb))
    return float(np.corrcoef(ra, rb)[0, 1])


def _buckets(sub: pd.DataFrame, col: str, edges, target: str) -> dict:
    s = sub[[col, target]].dropna()
    cut = pd.cut(s[col], edges, right=False)
    g = s.groupby(cut, observed=False)[target]
    return {str(k): {"rate": float(m) if n else None, "n": int(n)} for (k, m), n in zip(g.mean().items(), g.size(), strict=True)}


def _halves() -> dict:
    rule = json.loads((HERE / "screen_rule.json").read_text())
    return {"early": rule["early"], "late": rule["late"]}


def test() -> int:
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book = B.load("cs_aro")
    bars = pd.concat([bar_frame(p) for p in C.whitelist()], ignore_index=True)
    bars["blowup"] = bars["z"] >= np.log(2.0)
    out: dict = {"coverage": {"price_df": float(bars["df"].notna().mean()), "variance_pole": float(bars["pole"].notna().mean()),
                              "variance_pole_ge_1": float((bars["pole"] >= 1).mean()), "phi_median": float(bars["phi"].median()),
                              "df_median": float(bars["df"].median()), "pole_median": float(bars["pole"].median())}}
    trades, per_fold = [], {}
    bar_dates = {p: C.load_bars(p)[2] for p in C.whitelist()}
    for fold, cfg in book["folds"].items():
        a, z = pd.Timestamp(cfg["test_start"], tz="UTC"), pd.Timestamp(cfg["test_end"], tz="UTC")
        sub = bars[(bars["date"] >= a) & (bars["date"] < z) & bars["has_next"]]
        per_fold[fold] = {f"{m}|z": _rank_corr(sub, m, "z") for m in ("df", "pole", "reversion")}
        per_fold[fold].update({f"{m}|z|partial": _rank_corr(sub, m, "z", "reversion") for m in ("df", "pole")})
        res, _ = B.replay_fold(book, fold, [], seed=1)
        tab = C.load_table("ARO", fold, 1)[["pair", "date", "atr_pct_roll"]]
        tt = pd.DataFrame([{"fold": fold, "pair": tr.pair, "date": pd.Timestamp(bar_dates[tr.pair][tr.entry_bar - 1], tz="UTC"),
                            "profit_ratio": tr.profit_ratio} for tr in res.trades])
        trades.append(tt.merge(tab, on=["pair", "date"], how="left"))  # the signal row's atr_pct_roll, as the strategy saw it
    tdf = pd.concat(trades, ignore_index=True).sort_values("date")
    tdf = pd.merge_asof(tdf, bars.sort_values("date")[["date", "pair", "df", "phi", "pole", "rolling"]], on="date", by="pair")
    tdf["loss"] = tdf["profit_ratio"] < 0
    for half, folds in _halves().items():
        ff = [per_fold[f] for f in folds]
        A = {k: float(np.nanmedian([x[k] for x in ff])) for k in ff[0]}
        sub = bars[bars["date"].between(pd.Timestamp(book["folds"][folds[0]]["test_start"], tz="UTC"),
                                        pd.Timestamp(book["folds"][folds[-1]]["test_end"], tz="UTC"), inclusive="left") & bars["has_next"]]
        A["blowup_by_df"] = _buckets(sub, "df", DF_BUCKETS, "blowup")
        A["crash_by_df"] = _buckets(sub, "df", DF_BUCKETS, "crash")
        A["blowup_by_pole"] = _buckets(sub, "pole", POLE_BUCKETS, "blowup")
        A["base_rates"] = {"blowup": float(sub["blowup"].mean()), "crash": float(sub["crash"].mean())}
        t = tdf[tdf["fold"].isin(folds)]
        Bt = {"trades": len(t), "loss_rate": float(t["loss"].mean())}
        for m in ("df", "pole", "atr_pct_roll", "rolling"):
            s = t[[m, "profit_ratio", "loss"]].dropna()
            top = s[m] >= s[m].quantile(0.8)
            Bt[m] = {"spearman": float(s[m].corr(s["profit_ratio"], method="spearman")), "n": len(s),
                     "loss_top5th": float(s.loc[top, "loss"].mean()), "loss_rest": float(s.loc[~top, "loss"].mean())}
        out[half] = {"A": A, "B": Bt}
    out["per_fold_A"] = per_fold
    verdict = {}
    for m in ("df", "pole"):
        a_ok = all(out[h]["A"][f"{m}|z|partial"] >= 0.05 for h in ("early", "late"))
        sp = [out[h]["B"][m]["spearman"] for h in ("early", "late")]
        b_ok = np.sign(sp[0]) == np.sign(sp[1]) and all(abs(out[h]["B"][m]["spearman"]) > max(abs(out[h]["B"][c]["spearman"]) for c in ("atr_pct_roll", "rolling"))
                                                       for h in ("early", "late"))
        verdict[m] = {"A_pass": bool(a_ok), "B_pass": bool(b_ok), "build_rule": bool(a_ok or b_ok)}
    out["pass_to_rules"] = verdict
    RESULT.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("coverage", "pass_to_rules")}, indent=1))
    for h in ("early", "late"):
        print(h, json.dumps({k: v for k, v in out[h]["A"].items() if "|" in k}), json.dumps(out[h]["B"]))
    return 0


CUTS = HERE / "garch_pole_cuts.json"
ROLLING_REFS = HERE / "rolling_refs.json"


@lru_cache(maxsize=16)
def rolling_series(pair: str) -> pd.DataFrame:
    """Every bar of the pair: rolling vol (root mean squared return of the last 96 bars with volume, as of the last bar
    with volume at or before it) and the bars' atr_pct_roll."""
    from research.rules_sandbox import cache as C

    b, vol, dates = C.load_bars(pair)
    keep, r = G.returns(b.close, vol, dates)
    c = np.r_[0.0, np.cumsum(r * r)]
    v = np.full(len(r), np.nan)
    v[H - 1:] = np.sqrt((c[H:] - c[:len(r) - H + 1]) / H)
    lp = np.log(b.close[keep])
    ret = np.full(len(r), np.nan)
    ret[H:] = lp[H:] - lp[:-H]  # over the same 96 returns as rolling vol
    at = np.searchsorted(keep, np.arange(len(dates)), side="right") - 1  # the last bar with volume at or before each bar
    ok, a0 = at >= 0, np.maximum(at, 0)
    return pd.DataFrame({"date": pd.to_datetime(dates, utc=True), "rolling_vol": np.where(ok, v[a0], np.nan),
                         "ret96": np.where(ok, ret[a0], np.nan), "atr": b.atr})


def _rows(t: pd.DataFrame, col: str) -> np.ndarray:
    s = pd.concat([rolling_series(p).assign(pair=p) for p in t["pair"].unique()], ignore_index=True)
    return t[["pair", "date"]].merge(s[["pair", "date", col]], on=["pair", "date"], how="left")[col].to_numpy(float)


def rolling_vol(t: pd.DataFrame) -> np.ndarray:
    return _rows(t, "rolling_vol")


@lru_cache(maxsize=1)
def btc_trend() -> pd.Series:
    """utils/RegimeState.btctrend on BTC/USDT 15m closes: close / EMA(768) - 1, causal."""
    from research.clfstudy.data import load_pair
    from utils import RegimeState as RS

    btc = load_pair("BTC/USDT")
    s = RS.btctrend(btc)
    s.index = pd.to_datetime(btc["date"], utc=True)
    return s


def guard_on(t: pd.DataFrame, guard: str | None) -> np.ndarray:
    """round_6: rows where the up-weight is withheld. None: never."""
    if guard is None:
        return np.zeros(len(t), dtype=bool)
    if guard == "btc":
        v = btc_trend().reindex(pd.DatetimeIndex(t["date"]), method="ffill").to_numpy(float)
        return v < 0
    if guard == "down":
        return _rows(t, "ret96") < 0
    if guard == "breadth":
        v = breadth().reindex(pd.DatetimeIndex(t["date"]), method="ffill").to_numpy(float)
        return v > 0.5
    if guard == "recovery":
        b, at = breadth(), pd.DatetimeIndex(t["date"])
        v = b.reindex(at, method="ffill").to_numpy(float)
        prev = b.reindex(at - pd.Timedelta(hours=24), method="ffill").to_numpy(float)
        return (v > 0.5) & ~(np.isfinite(prev) & (v < prev))  # round_8: breadth guard, released while it recovers
    if guard in ("recovery72", "recovery_btc"):  # round_9
        b, at = breadth(), pd.DatetimeIndex(t["date"])
        v = b.reindex(at, method="ffill").to_numpy(float)

        def below(hours):
            prev = b.reindex(at - pd.Timedelta(hours=hours), method="ffill").to_numpy(float)
            return np.isfinite(prev) & (v < prev)

        if guard == "recovery72":
            release = below(24) & below(72)
        else:
            bt = btc_trend().reindex(at, method="ffill").to_numpy(float)
            release = below(24) & (bt >= 0)
        return (v > 0.5) & ~release
    raise ValueError(f"guard {guard!r}")


BREADTH_MIN_PAIRS = 6


@lru_cache(maxsize=1)
def breadth() -> pd.Series:
    """round_7: the share of whitelist pairs whose ret96 (as of their last bar with volume) is < 0; NaN under 6 pairs."""
    from research.rules_sandbox import cache as C

    wide = pd.concat({p: rolling_series(p).set_index("date")["ret96"] for p in C.whitelist()}, axis=1).sort_index().ffill()
    n = wide.notna().sum(axis=1)
    share = (wide < 0).sum(axis=1) / n
    return share.where(n >= BREADTH_MIN_PAIRS)


@lru_cache(maxsize=1)
def _ret96_wide() -> pd.DataFrame:
    from research.rules_sandbox import cache as C

    return pd.concat({p: rolling_series(p).set_index("date")["ret96"] for p in C.whitelist()}, axis=1).sort_index().ffill()


def rel96(t: pd.DataFrame) -> np.ndarray:
    """round_11: each row's ret96 minus the mean ret96 of the OTHER whitelist pairs with a value at that bar (the wide
    frame breadth() reads, forward-filled); NaN under BREADTH_MIN_PAIRS with a value or without the row's own."""
    wide = _ret96_wide()
    at = wide.reindex(pd.DatetimeIndex(t["date"]), method="ffill")
    vals = at.to_numpy(float)
    col = {p: i for i, p in enumerate(wide.columns)}
    own = np.array([vals[k, col[p]] if p in col else np.nan for k, p in enumerate(t["pair"].to_numpy())])
    fin = np.isfinite(vals)
    n, tot = fin.sum(axis=1), np.where(fin, vals, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = own - (tot - own) / (n - 1)
    return np.where(np.isfinite(own) & (n >= BREADTH_MIN_PAIRS), rel, np.nan)


#: (guard, clip) variants with a norm in rolling_refs.json
VARIANTS = (("btc", None), ("down", None), ("breadth", None), ("down", (0.8, 1.25)), ("recovery", None), ("recovery72", None), ("recovery_btc", None))


#: round_10: breadth de-risk levels with a norm in rolling_refs.json
DERISK = (0.5,)


def derisk_norms(v: np.ndarray, mid: float, on: np.ndarray) -> dict:
    """round_10 norms on the book's entries (v, on already restricted to rows with a rolling measure): the de-risk factor
    alone, and the breadth-guarded rolling sizer times it."""
    out = {}
    for d in DERISK:
        dr = np.where(on, d, 1.0)
        out[f"norm_derisk{d}"] = float(np.mean(dr))
        out[f"norm_breadth_derisk{d}"] = float(np.mean(factor(v, mid, on) * dr))
    return out


def norm_key(guard: str | None, clip=None) -> str:
    base = "norm" if guard is None else f"norm_{guard}"
    return base if clip is None or tuple(clip) == G.SIZER_CLIP else f"{base}_clip{clip[0]}-{clip[1]}"


def factor(v: np.ndarray, median: float, on: np.ndarray, clip=None) -> np.ndarray:
    """clip(v / median, lo, hi) (default 0.5-1.5), capped at 1 where the guard is on; NaN where v is missing."""
    f = np.clip(v / median, *(G.SIZER_CLIP if clip is None else clip))
    return np.where(on, np.minimum(f, 1.0), f)


def rolling_refs(book_name: str = "cs_aro") -> int:
    """Per cutoff: the sizer's median and mean on the book's validation-tail entries, and each pair's atr / rolling level
    over bars before the cutoff (the exit's scale)."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book, out = B.load(book_name), {}
    for fold, cfg in book["folds"].items():
        cutoff = cfg["train_timerange"].split("-")[1]
        day = pd.Timestamp(f"{cutoff[:4]}-{cutoff[4:6]}-{cutoff[6:]}", tz="UTC")
        t = C.load_table("ARO", fold, 1, "tail").sort_values(["pair", "date"]).reset_index(drop=True)
        ent = t.loc[B.base_mask(book, fold, t), ["pair", "date"]].reset_index(drop=True)
        v = rolling_vol(ent)
        good = np.isfinite(v) & (v > 0)
        mid = float(np.median(v[good]))
        norms = {norm_key(g, c): float(np.mean(factor(v[good], mid, guard_on(ent, g)[good], c))) for g, c in VARIANTS}
        norms |= derisk_norms(v[good], mid, guard_on(ent, "breadth")[good])
        v = v[good]
        scale = {}
        for p in C.whitelist():
            s = rolling_series(p)
            s = s[(s["date"] < day) & np.isfinite(s["rolling_vol"]) & (s["rolling_vol"] > 0)]
            if len(s):
                scale[p] = float(s["atr"].mean() / s["rolling_vol"].mean())
        out[cutoff] = {"fold": fold, "entry_rows": int(len(v)), "median": mid, "norm": float(np.mean(np.clip(v / mid, *G.SIZER_CLIP))), "scale": scale, **norms}
        print(fold, {k: out[cutoff][k] for k in ("entry_rows", "median", "norm")}, flush=True)
    keep = json.loads(ROLLING_REFS.read_text()) if ROLLING_REFS.is_file() else {}
    ROLLING_REFS.write_text(json.dumps({**keep, **out}, indent=1, sort_keys=True) + "\n")  # y22's cutoff stays
    return 0


def y22() -> int:
    """The 2022 arm's rolling references (round_5 confirmation, y22) for cutoff 20260907: the width book's entries
    (cs_aro's rule, f14's buy and cut) in Y22ARO's validation tail (nnnc_rates.Y22_TAIL), as rolling_refs reads cs_aro's."""
    import copy

    from research.rules_sandbox import books as B
    from research.rules_sandbox import nnnc_rates as NR

    book = copy.deepcopy(B.load("cs_aro"))
    tr = "20230102-20260907"
    book["entry"]["cuts"][tr] = book["entry"]["cuts"]["20210101-20260614"]
    book["folds"]["y22"] = {**book["folds"]["f14"], "train_timerange": tr}
    t = pd.read_parquet(NR.Y22_TAIL).sort_values(["pair", "date"]).reset_index(drop=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    m = B.base_mask(book, "y22", t)
    ent = t.loc[m, ["pair", "date"]].reset_index(drop=True)
    v = rolling_vol(ent)
    good = np.isfinite(v) & (v > 0)
    mid = float(np.median(v[good]))
    norms = {norm_key(g, c): float(np.mean(factor(v[good], mid, guard_on(ent, g)[good], c))) for g, c in VARIANTS}
    norms |= derisk_norms(v[good], mid, guard_on(ent, "breadth")[good])
    v = v[good]
    refs = json.loads(ROLLING_REFS.read_text())
    refs["20260907"] = {"fold": "y22", "entry_rows": int(len(v)), "median": mid, "norm": float(np.mean(np.clip(v / mid, *G.SIZER_CLIP))), **norms}
    ROLLING_REFS.write_text(json.dumps(refs, indent=1, sort_keys=True) + "\n")
    print("refs", refs["20260907"], "width entries", int(m.sum()), flush=True)
    return 0


def rolling_ref(cutoff: str) -> dict:
    return json.loads(ROLLING_REFS.read_text())[cutoff]


def load_price(pair: str) -> pd.DataFrame:
    f = pd.read_parquet(OUT / f"{pair.replace('/', '_')}_price.parquet")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    return f.assign(pair=pair)


def cuts(book_name: str = "cs_aro") -> int:
    """20% and 80% of df over the book's entry rows in each fold's validation tail, pooled across pairs."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book = B.load(book_name)
    price = pd.concat([load_price(p) for p in C.whitelist()], ignore_index=True)
    out = {}
    for fold, cfg in book["folds"].items():
        t = C.load_table("ARO", fold, 1, "tail").sort_values(["pair", "date"]).reset_index(drop=True)
        m = t.loc[B.base_mask(book, fold, t), ["pair", "date"]].merge(price, on=["pair", "date"], how="left")
        out[cfg["train_timerange"].split("-")[1]] = {"fold": fold, "entry_rows": len(m), "with_df": int(m["df"].notna().sum()),
                                                     "0.2": float(m["df"].quantile(0.2)), "0.8": float(m["df"].quantile(0.8))}
        print(fold, out[cfg["train_timerange"].split("-")[1]], flush=True)
    CUTS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


def cut(cutoff: str, level: str) -> float:
    return float(json.loads(CUTS.read_text())[cutoff][level])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "test", "cuts", "rolling-refs", "y22"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raise SystemExit({"fit": lambda: fit(a.workers), "test": test, "cuts": cuts, "rolling-refs": rolling_refs, "y22": y22}[a.cmd]())
