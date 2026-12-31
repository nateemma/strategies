"""126 can short squeezes be seen coming from open interest and long/short ratios? (research/squeeze/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.squeeze.sq fetch|check|verdict
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from research.rv_unseen import rv
from research.short_model import sm
from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
DIR = ss.D.EXT / "um_metrics"
MAN, CACHE = DIR / "manifest_126.json", DIR / "cache_126"
FIRST, LAST, BACK = pd.Timestamp("2021-12-01"), pd.Timestamp("2026-11-30"), 40
LAG, TOL, STEP = pd.Timedelta("10min"), pd.Timedelta("2h"), pd.Timedelta("15min")
WORST = {"DAILY": .02, "RALLY": .05}
RISKY, H, N_PL = .2, ("early", "late"), 200
SEEDS = range(100, 120)                                         # amendment 1
COLS = {"sum_open_interest": "oi", "sum_open_interest_value": "oiv", "count_long_short_ratio": "all",
        "count_toptrader_long_short_ratio": "top", "sum_toptrader_long_short_ratio": "pos", "sum_taker_long_short_vol_ratio": "taker"}
NEW = ["oi1", "oi3", "oi7", "oi30", "oi_size", "ls_all", "ls_top", "ls_pos", "ls_gap", "ls_all7", "ls_top7", "taker24"]


# ---------------------------------------------------------------------------------------------------- data

def _need() -> dict:
    """days wanted per coin: its listed months and the 40 days before them; the ten rally coins throughout"""
    need = {s: set(pd.date_range(FIRST, LAST)) for s in ss.SYMS}
    for m, v in json.loads(rv.UNI.read_text()).items():
        a = pd.Timestamp(m)
        for s in v:
            need.setdefault(s, set()).update(pd.date_range(max(FIRST, a - BACK * rv.DAY), min(LAST, a + pd.offsets.MonthEnd(0))))
    return need


def _one(j: tuple) -> tuple:
    s, n = j
    return n, rv._file(f"{rv.GET}data/futures/um/daily/metrics/{s}USDT/{n}", DIR / f"{s}USDT" / n)


def fetch() -> int:
    need = _need()
    with ThreadPoolExecutor(16) as ex:
        have = dict(zip(need, ex.map(lambda s: set(rv._ls(f"data/futures/um/daily/metrics/{s}USDT/")), need)))
        jobs, absent = [], {}
        for s, days in need.items():
            for d in sorted(days):
                n = f"{s}USDT-metrics-{d:%Y-%m-%d}.zip"
                if n in have[s]:
                    jobs.append((s, n))
                else:
                    absent[s] = absent.get(s, 0) + 1
        print("files", len(jobs), "absent", sum(absent.values()), flush=True)
        files = {}
        for i, (n, h) in enumerate(ex.map(_one, jobs), 1):
            files[n] = h
            if i % 5000 == 0:
                print(i, flush=True)
    MAN.write_text(json.dumps({"files": files, "absent": absent}, indent=0) + "\n")
    out = {"source": rv.GET + "data/futures/um/daily/metrics/", "files": len(files), "absent_days_by_coin": absent, "manifest_sha256": hashlib.sha256(MAN.read_bytes()).hexdigest()}
    (OUT / "download.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


@lru_cache(maxsize=None)
def _names() -> dict:
    by: dict = {}
    for n in sorted(json.loads(MAN.read_text())["files"]):
        by.setdefault(n.split("USDT-metrics-")[0], []).append(n)
    return by


@lru_cache(maxsize=None)
def metrics(s: str) -> pd.DataFrame:
    """a coin's 5-minute readings; zero and missing readings are blank"""
    f = CACHE / f"{s}.feather"
    if not f.exists():
        d = pd.concat([pd.read_csv(DIR / f"{s}USDT" / n, compression="zip", usecols=["create_time", *COLS]) for n in _names()[s]])
        d["t"] = pd.to_datetime(d.create_time, format="mixed")
        d = d.rename(columns=COLS).drop(columns="create_time").drop_duplicates("t").sort_values("t", ignore_index=True)
        CACHE.mkdir(exist_ok=True)
        d.to_feather(f)
    d = pd.read_feather(f).set_index("t").astype(float)
    return d.where(d > 0)


def facts(s: str, at: pd.DatetimeIndex, cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """the new facts at each time in `at`, from readings at least 10 minutes old; cut: pretend the data stop there"""
    m = np.log(metrics(s))
    if cut is not None:
        m = m[m.index <= cut]
    m.index = m.index + LAG                                     # when a reading may be used
    g = m.reindex(pd.date_range(m.index[0].ceil(STEP), at.max(), freq=STEP), method="ffill", tolerance=TOL)
    d = lambda c, n: g[c].diff(96 * n)  # noqa: E731
    x = pd.DataFrame({"oi1": d("oi", 1), "oi3": d("oi", 3), "oi7": d("oi", 7), "oi30": g.oi - g.oi.rolling(2880, min_periods=1920).mean(),
                      "oi_size": g.oiv, "ls_all": g["all"], "ls_top": g.top, "ls_pos": g.pos, "ls_gap": g.pos - g["all"],
                      "ls_all7": d("all", 7), "ls_top7": d("top", 7), "taker24": g.taker.rolling(96, min_periods=72).mean()}).reindex(at)
    q = rv.days()[1][s].rolling(30, min_periods=20).mean()      # average daily dollar volume to yesterday
    x["oi_size"] = x.oi_size.to_numpy() - np.log(q.reindex(at.normalize() - rv.DAY).to_numpy())
    return x


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    """115's table with the new facts; both kinds of entry are decided one bar before the trade opens or at its open"""
    x = sm.table(name).reset_index(drop=True)
    parts = [facts(s, pd.DatetimeIndex(sorted(g.t.unique()))).reindex(pd.DatetimeIndex(g.t)).set_axis(g.index) for s, g in x.groupby("coin")]
    x = x.join(pd.concat(parts))
    c = sm._cols(x)
    x[c] = x[c].replace([np.inf, -np.inf], np.nan)              # days without trading, amendment 2
    return x


# ---------------------------------------------------------------------------------------------------- model

def _risk(A: np.ndarray, bad: np.ndarray, leaf: int):
    """squeeze score: ridge and small boosted trees on 'was this one of the worst losses'"""
    has = np.isfinite(A).sum(axis=0) >= 100
    A = A[:, has]
    mu, sd = np.nanmean(A, axis=0), np.nanstd(A, axis=0) + 1e-9
    z = lambda B: np.nan_to_num(np.clip((B - mu) / sd, -4, 4))  # noqa: E731
    r = Ridge(alpha=len(A) / 50).fit(z(A), bad.astype(float))
    g = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_depth=3, min_samples_leaf=leaf, l2_regularization=10, early_stopping=False, random_state=0).fit(A, bad)
    s1, s2 = r.predict(z(A)).std() + 1e-12, g.decision_function(A).std() + 1e-12
    return lambda B: r.predict(z(B[:, has])) / s1 + g.decision_function(B[:, has]) / s2


def score(name: str, x: pd.DataFrame, new: bool = True) -> pd.DataFrame:
    """115's quarterly refits; a short is picked when it is not among the riskiest fifth and has a top-fifth return score"""
    c = [k for k in sm._cols(x) if new or k not in NEW]
    X, y, out, leaf = x[c].to_numpy(float), x.y.to_numpy(), [], 200 if name == "DAILY" else 50
    for q in pd.date_range(pd.Timestamp(sm.CUT[sm.SETS[name][0]][0]), "2026-10-01", freq="QS"):
        te = np.flatnonzero((x.t >= q) & (x.t < q + pd.DateOffset(months=3)))
        past = np.flatnonzero(x.end < q)
        cut = x.t.iloc[past].quantile(1 - sm.HELD)
        fit, held = past[(x.end.iloc[past] < cut).to_numpy()], past[(x.t.iloc[past] >= cut).to_numpy()]
        worst = np.quantile(y[fit], WORST[name])
        f, k = sm._fit(X[fit], y[fit], leaf), _risk(X[fit], y[fit] <= worst, leaf)
        line_r = np.quantile(k(X[held]), 1 - RISKY)
        safe = k(X[held]) <= line_r
        line_s = np.quantile(f(X[held])[safe], 1 - sm.TOP)
        s, r = f(X[te]), k(X[te])
        out.append(pd.DataFrame({"plain": s, "risk": r, "flag": r > line_r, "pick": (r <= line_r) & (s > line_s), "sqz": y[te] <= worst, "worst": worst, "q": q}, index=te))
    z = x.join(pd.concat(out), how="inner").reset_index(drop=True)
    return z.assign(score=z.plain - 1e3 * z.flag)               # flagged shorts rank last


# ---------------------------------------------------------------------------------------------------- are squeezes foreseen?

def _auc(g: pd.DataFrame, c: str = "risk") -> float:
    """mean over quarters, so that a drifting level of the score does not count"""
    v = [roc_auc_score(k.sqz, k[c]) for _, k in g.groupby("q") if 0 < k.sqz.sum() < len(k)]
    return float(np.mean(v)) if v else np.nan


def foresight(name: str, z: pd.DataFrame, old: pd.DataFrame) -> dict:
    out = {}
    for e in sm.SETS[name]:
        w = (z.era == e).to_numpy()
        g, o = z[w].reset_index(drop=True), old[w].reset_index(drop=True)
        rng = np.random.default_rng([126, len(out)])
        week = ((g.t - g.t.min()).dt.days // 7).to_numpy()
        by = [np.flatnonzero(week == k) for k in np.unique(week)]
        gain = []
        for _ in range(N_PL):                                   # whole weeks drawn again
            i = np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])
            gain.append(_auc(g.iloc[i]) - _auc(o.iloc[i]))
        k, sqz = g.flag.to_numpy(), g.sqz.to_numpy()
        out[e] = {"squeezes": int(sqz.sum()), "squeeze_share_pct": round(100 * float(sqz.mean()), 2), "auc": round(_auc(g), 3), "auc_without_new_facts": round(_auc(o), 3),
                  "new_facts_help_pct_of_draws": round(100 * float((np.array(gain) > 0).mean()), 1), "flagged_share": round(float(k.mean()), 3),
                  "squeezes_flagged_share": round(float(k[sqz].mean()), 3) if sqz.any() else None,
                  "mean_pct_flagged": round(100 * float(g.y[k].mean()), 3), "mean_pct_not_flagged": round(100 * float(g.y[~k].mean()), 3)}
    return out


# ---------------------------------------------------------------------------------------------------- checks and verdict

def _fake(x: pd.DataFrame, plant: bool, seed: int) -> pd.DataFrame:
    """outcomes from random other rows; planted: 115's 1 % edge on two old facts, and 30 % losses on 15 % of the shorts where two new facts are high"""
    y = x.y.to_numpy()[np.random.default_rng([seed, 0]).permutation(len(x))]
    y = y - np.median(y)
    if plant:
        good = ((x.r7.rank(pct=True) > .6) & (x.fund7.rank(pct=True) > .5)).to_numpy()
        hot = ((x.oi7.rank(pct=True) > .7) & (x.ls_all.rank(pct=True) < .4)).to_numpy()
        y = y + .01 * good - .3 * (hot & (np.random.default_rng([seed, 1]).random(len(x)) < .15))
    return x.assign(y=y)


def check() -> int:
    out: dict = {"115_instrument": json.loads((sm.OUT / "instrument.json").read_text())["pass"], "sets": {}}
    bad = n = 0
    for s in ("ZEC", *json.loads(rv.UNI.read_text())["2024-08"][:12]):
        T = pd.DatetimeIndex(["2024-08-15"])
        a, b = facts(s, T), facts(s, T, T[0] - LAG)
        n += int(a.notna().sum().sum())
        bad += int((~np.isclose(a, b, equal_nan=True)).sum())
    out["facts_compared_with_cut_data"], out["facts_using_later_data"] = n, bad
    ok = bad == 0 and n > 100
    for name in sm.SETS:
        x, base = table(name), sm.table(name).reset_index(drop=True)
        by = x[x.t >= "2022-01-15"].groupby("era")[NEW].apply(lambda g: g.isna().mean())
        r: dict = {"rows": len(x), "same_rows_and_outcomes_as_115": bool(np.array_equal(x.y, base.y) and (x.coin == base.coin).all()),
                   "worst_missing_new_fact_pct_by_era": (100 * by.max(axis=1)).round(1).to_dict()}
        good = r["same_rows_and_outcomes_as_115"] and by.drop(index="y22", errors="ignore").max().max() <= .05
        for k, plant in (("planted", True), ("nothing_planted", False)):
            runs: dict = {e: [] for e in H}
            for seed in SEEDS:
                z = score(name, _fake(x, plant, seed))
                j = sm.judge(name, z)
                for e in H:
                    runs[e].append((_auc(z[z.era == e]), j[e]["rank_corr"], j[e]["random_beaten_pct"] >= 90))
            r[k] = {}
            for e, v in runs.items():
                auc, corr, won = np.array(v, float).T
                r[k][e] = {"mean_auc": round(float(auc.mean()), 3), "auc_range": [round(float(auc.min()), 3), round(float(auc.max()), 3)],
                           "mean_rank_corr": round(float(corr.mean()), 4), "shuffles_beating_90_pct_of_random": int(won.sum())}
                good &= bool((auc.mean() >= .6 and won.sum() >= 16) if plant else (abs(auc.mean() - .5) <= .02 and abs(corr.mean()) <= .02 and won.sum() <= 5))
        r["ok"] = bool(good)
        ok &= r["ok"]
        out["sets"][name] = r
    out["pass"] = bool(ok and out["115_instrument"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


def _rule_117(z: pd.DataFrame) -> dict:
    """117's shorts on the same coin lists (118), split by the flag their coin had at 00:00 of the day they opened"""
    from research.short_unseen import su
    d = pd.concat([su.table(su.grid(c)).assign(clock=c) for c in su.CLOCKS], ignore_index=True)
    k = z.set_index(["coin", "t"]).flag
    d["flag"] = k.reindex(pd.MultiIndex.from_arrays([d.coin, d.open.dt.normalize()])).to_numpy()
    d = d[d.flag.notna()]
    d["flag"] = d.flag.astype(bool)
    f = lambda g: {"trades": len(g) // 4, "mean_pct": round(100 * float(g.y.mean()), 3), "stopped_share": round(float((g.why == 1).mean()), 3)}  # noqa: E731
    return {e: {"flagged": f(g[g.flag]), "not_flagged": f(g[~g.flag])} for e, g in d.groupby("era") if e in ("early", "late", "f15")}


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    res: dict = {"basis": "mean % per short after costs (taker 0.05 % and 3 bp per side, funding), Binance USD-M", "sets": {}}
    for name in sm.SETS:
        x = table(name)
        z, old = score(name, x), score(name, x, new=False)
        j = sm.judge(name, z)
        v, c = sm.verdict_of(j)
        f = foresight(name, z, old)
        seen = all(f[e]["auc"] >= .6 for e in H)
        adds = all(f[e]["new_facts_help_pct_of_draws"] >= 90 for e in H)
        keep = ("picked", "picked_mean_pct", "random_beaten_pct", "rank_corr")
        only = lambda d: {e: {a: d[e][a] for a in keep} for e in d}  # noqa: E731
        res["sets"][name] = {"verdict": v, "conditions": c, "squeezes_foreseen": seen, "new_facts_add": adds, "eras": j, "foresight": f,
                             "worst_loss_line_pct": {str(q.date()): round(100 * float(g.worst.iloc[0]), 1) for q, g in z.groupby("q")},
                             "single_facts_squeeze_auc": {k: {e: round(_auc(z[(z.era == e) & z[k].notna()], k), 3) for e in sm.SETS[name]} for k in sm._cols(x)},
                             "same_rule_without_new_facts": only(sm.judge(name, old)),
                             "115_model_given_new_facts": only(sm.judge(name, sm.score(name, x))),
                             "115_rerun_with_volume_fix": only(sm.judge(name, sm.score(name, x.drop(columns=NEW))))}
        if name == "DAILY":
            res["117_rule_by_flag"] = _rule_117(z)
        print(name, json.dumps(res["sets"][name], default=str), flush=True)
    vs = {k: r["verdict"] for k, r in res["sets"].items()}
    res["verdict"] = "GO" if "LEARNABLE" in vs.values() else "NO_GO"
    res["squeezes"] = {k: "FORESEEN" + (", new facts add" if r["new_facts_add"] else ", new facts add nothing sure") if r["squeezes_foreseen"] else "NOT_FORESEEN" for k, r in res["sets"].items()}
    print(res["verdict"], vs, res["squeezes"], json.dumps(res["117_rule_by_flag"]))
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "verdict": verdict}[sys.argv[1]]())
