"""102 taker costs from free historical Kraken order books (research/book_history/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.book_history.bh fetch|check|run
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from research.live_pnl.depth import walk_cost_bps

HERE = Path(__file__).resolve().parent
OUT, DATA = HERE / "out", HERE.parents[2] / "data"
RAW = DATA / "external" / "tardis_free"
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
MONTHS = pd.date_range("2022-01-01", "2026-12-01", freq="MS")
PART1 = pd.Timestamp("2025-01-01", tz="UTC")      # amendment 1: months before this are not downloaded yet
STAKES = (150, 600, 1200, 1800)
URL = "https://datasets.tardis.dev/v1/kraken/book_snapshot_25/{d:%Y/%m/%d}/{p}-USD.csv.gz"


def costs(bids, asks) -> dict:
    mid = (bids[0][0] + asks[0][0]) / 2
    r = {"mid": mid, "spread_bp": 1e4 * (asks[0][0] - bids[0][0]) / mid}
    for s in STAKES:
        r[f"buy_{s}"], r[f"sell_{s}"] = walk_cost_bps(asks, mid, s, "buy")[0], walk_cost_bps(bids, mid, s, "sell")[0]
    return r


def _row(line: bytes) -> dict | None:
    v = line.decode().rstrip("\n").split(",")
    f = [float(x) if x else np.nan for x in v[4:104]]
    a = [[f[i], f[i + 1]] for i in range(0, 100, 4) if f[i] == f[i]]
    b = [[f[i + 2], f[i + 3]] for i in range(0, 100, 4) if f[i + 2] == f[i + 2]]
    return {"ts": int(v[2]), **costs(b, a)} if a and b else None


def one(job) -> str:
    """stream one day; keep the last book at or before each minute + 5 s"""
    p, d = job
    f = RAW / f"{p}-{d:%Y%m%d}.feather"
    if f.exists() or f.with_suffix(".none").exists():
        return "have"
    c = subprocess.Popen(["curl", "-sSfL", "--retry", "3", "--max-time", "1800", URL.format(d=d, p=p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    z = subprocess.Popen(["gunzip", "-c"], stdin=c.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    c.stdout.close()
    start = int(d.timestamp() * 1e6)
    grid = start + (np.arange(1440) * 60 + 5) * 1_000_000
    k, nxt, prev, rows = 0, int(grid[0]), None, []
    z.stdout.readline()
    for line in z.stdout:
        if int(line.split(b",", 3)[2]) > nxt:
            t = int(line.split(b",", 3)[2])
            r = _row(prev) if prev else None
            while k < 1440 and grid[k] < t:
                if r:
                    rows.append({"date": d.tz_localize("UTC") + pd.Timedelta(minutes=k), **r, "age_s": (int(grid[k]) - r["ts"]) / 1e6})
                k += 1
            nxt = int(grid[k]) if k < 1440 else 1 << 62
        prev = line
    r = _row(prev) if prev else None
    while r and k < 1440:
        rows.append({"date": d.tz_localize("UTC") + pd.Timedelta(minutes=k), **r, "age_s": (int(grid[k]) - r["ts"]) / 1e6})
        k += 1
    z.wait()
    err = c.stderr.read().decode()
    if c.wait():
        if "400" in err or "404" in err:
            f.with_suffix(".none").write_text(err)
            return "none"
        return f"ERROR {p} {d:%Y-%m-%d} {err.strip()[:120]}"
    if z.returncode or not rows:
        return f"ERROR {p} {d:%Y-%m-%d} gunzip {z.returncode} rows {len(rows)}"
    pd.DataFrame(rows).to_feather(f)
    return "ok"


def fetch() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(p, d) for d in MONTHS[::-1] for p in PAIRS]
    n: dict = {}
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            n[r.split()[0]] = n.get(r.split()[0], 0) + 1
            if r.startswith("ERROR") or i % 25 == 24:
                print(i + 1, len(jobs), n, r if r.startswith("ERROR") else "", flush=True)
    print("done", n)
    return 1 if n.get("ERROR") else 0


def candles(p: str) -> pd.DataFrame:
    a = pd.read_feather(DATA / "kraken_priced" / f"{p}_USDT-15m.feather")
    b = pd.read_feather(DATA / "kraken_f15" / f"{p}_USDT-15m.feather")
    d = pd.concat([a, b[b.date > a.date.iloc[-1]]], ignore_index=True)
    lr = np.log(d.close).diff()
    # state known at time T = the bars that closed at or before T
    return pd.DataFrame({"T": d.date + pd.Timedelta(minutes=15), "close": d.close, "V": lr.rolling(64).std(),
                         "qv24": (d.close * d.volume).rolling(96).sum()})


def bars() -> pd.DataFrame:
    out = []
    for p in PAIRS:
        fs = sorted(RAW.glob(f"{p}-*.feather"))
        x = pd.concat([pd.read_feather(f) for f in fs], ignore_index=True)
        x = x[(x.date.dt.minute % 15 == 0) & (x.age_s <= 600) & (x.date >= PART1)]
        x["date"] = x.date.astype("datetime64[ns, UTC]")
        c = candles(p)
        c["T"] = c["T"].astype("datetime64[ns, UTC]")
        out.append(x.merge(c, left_on="date", right_on="T", how="left").assign(pair=p))
    return pd.concat(out, ignore_index=True)


def long(b: pd.DataFrame, side: str) -> pd.DataFrame:
    return pd.concat([b[["pair", "date", "V", "qv24"]].assign(stake=float(s), y=b[f"{side}_{s}"]) for s in STAKES], ignore_index=True)


def _X(d: pd.DataFrame) -> np.ndarray:
    t = pd.to_datetime(d.date, utc=True).dt.year
    cols = [(d.pair == p).astype(float) for p in PAIRS] + [(t == y).astype(float) for y in range(2023, 2027)]
    lv = np.log(d.V.clip(lower=1e-4) / 0.004)
    cols += [lv, lv ** 2, np.log(d.qv24.clip(lower=1e3)), np.log(d.stake.clip(lower=25))]
    return np.column_stack(cols)


def fit(d: pd.DataFrame):
    d = d[np.isfinite(d.V) & np.isfinite(d.qv24)]
    X, y = _X(d), d.y.clip(lower=0).to_numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = PoissonRegressor(alpha=1e-6, max_iter=2000, tol=1e-8).fit((X - mu) / sd, y)
    b = m.coef_ / sd
    return b, float(np.exp(m.intercept_ - mu @ b))


def predict(m, d: pd.DataFrame) -> np.ndarray:
    return np.exp(_X(d) @ m[0]) * m[1]


def loo(b: pd.DataFrame) -> dict:
    out = {}
    for side in ("buy", "sell"):
        d = long(b, side).dropna()
        mo = d.date.dt.strftime("%Y-%m")
        d["yhat"] = np.nan
        for m in mo.unique():
            d.loc[mo == m, "yhat"] = predict(fit(d[mo != m]), d[mo == m])
        era = d.date.dt.year.map(lambda y: "2022" if y == 2022 else "2023-24" if y < 2025 else "2025-26")
        top = d.V >= d.groupby(era).V.transform(lambda v: v.quantile(0.9))
        for e in sorted(era.unique()):
            for n, q in (("all", era == e), ("high_V", (era == e) & top)):
                out[f"{side} {e} {n}"] = round(float(d.yhat[q].mean() / d.y[q].mean()), 3)
    return out


def recorder(d: str, run: str) -> pd.DataFrame:
    rows = []
    with gzip.open(DATA / "depth_recorder" / run / f"depth-{d}.jsonl.gz", "rt") as fh:
        for r in map(json.loads, fh):
            if r["bids"] and r["asks"]:
                rows.append({"pair": r["pair"].split("/")[0], "date": pd.Timestamp(r["time"]), "at": pd.Timestamp(r["fetched_at"]), **costs(r["bids"], r["asks"])})
    return pd.DataFrame(rows)


def check() -> int:
    b, r = bars(), {}
    rec = recorder("2026-12-01", "kraken1")
    j = rec[rec.pair.isin(["SOL", "XRP"])].merge(b, on=["pair", "date"], suffixes=("_r", ""))
    for p, g in j.groupby("pair"):
        m = pd.read_feather(RAW / f"{p}-20261201.feather")
        sec = lambda t: (t - pd.Timestamp("2026-12-01", tz="UTC")).dt.total_seconds()
        j.loc[g.index, "mid"] = np.interp(sec(g["at"]), sec(m.date) + 5, m.mid)       # amendment 2: the recorder's real fetch time
    r["recorder"] = {p: {"n": len(g), "mid_bp": round(float((1e4 * (g.mid / g.mid_r - 1)).abs().median()), 2),
                         "cost_ratio": {s: round(float(g[f"{s}_600"].median() / g[f"{s}_600_r"].median()), 3) for s in ("buy", "sell")}}
                     for p, g in j.groupby("pair")}
    mk = (1e4 * (b.mid / b.close - 1)).abs().groupby([b.pair, b.date.dt.year]).median()
    r["mid_vs_candle_worst_bp"], r["mid_vs_candle_worst"] = round(float(mk.max()), 2), str(mk.idxmax())
    n = b.groupby(["pair", b.date.dt.date]).size()
    days = sum(f.stem[-8:] >= "20250101" for f in RAW.glob("*.feather"))
    r["pair_days"], r["not_listed"], r["full_days_share"] = days, sum(f.stem[-8:] >= "20250101" for f in RAW.glob("*.none")), round(float((n >= 90).sum() / days), 4)
    r["loo"] = loo(b)
    ok = {"recorder": len(r["recorder"]) == 2 and all(v["n"] >= 80 and v["mid_bp"] <= 3 and all(0.8 <= c <= 1.25 for c in v["cost_ratio"].values()) for v in r["recorder"].values()),
          "market": r["mid_vs_candle_worst_bp"] <= 15, "coverage": r["full_days_share"] >= 0.9 and days + r["not_listed"] == len(PAIRS) * int((MONTHS >= "2025-01-01").sum()),
          "loo": all(0.8 <= v <= 1.25 for v in r["loo"].values())}
    r["ok"], r["PASS"] = ok, bool(all(ok.values()))
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


def run() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["PASS"]:
        print("REFUSED: instrument")
        return 1
    from research.exit_bound import xb
    from research.kraken_mx import mx
    from research.venue_kraken.tiers import SPREAD
    from research.vol_sizer import vs

    b = bars()
    M = {s: fit(long(b, s).dropna()) for s in ("buy", "sell")}
    C = {p: candles(p) for p in PAIRS}
    yr = b.date.dt.year
    tab = {c: {f"{p} {y}": round(float(v), 1) for (p, y), v in b.groupby(["pair", yr])[c].median().items()} for c in ("spread_bp", "sell_600", "sell_1800")}
    print(b.groupby(["pair", yr]).sell_600.median().unstack().round(1).to_string())

    def leg(t, col, side):
        d = pd.DataFrame({"pair": t.pair.str.split("/").str[0], "date": pd.to_datetime(t[col], utc=True), "stake": t.stake.astype(float)}, index=t.index)
        d["V"], d["qv24"] = np.nan, np.nan
        for p, g in d.groupby("pair"):
            i = C[p]["T"].searchsorted(g.date, side="right") - 1
            d.loc[g.index, "V"], d.loc[g.index, "qv24"] = C[p].V.to_numpy()[i], C[p].qv24.to_numpy()[i]
        return predict(M[side], d)

    rd = {"wf": lambda t: {"late": mx._pct(t)["late"]}, "f15": mx._f15}
    res: dict = {}
    for v, name in ((None, "MX"), ("VS", "MXVS")):
        for s in (1, 2):
            r = {}
            for p in rd:
                with vs.use(v):
                    t = xb._net(mx.BOOK[p].format(s=s))
                t = t[t.era == "late"] if p == "wf" else t
                te, tx = ~t.entry_first_bar.astype(bool), ~t.exit_maker.astype(bool)
                ce, cx = leg(t, "open_date", "buy"), leg(t, "close_date", "sell")
                q = t.assign(net=t.net + t.stake * SPREAD * (te.astype(int) + tx.astype(int)) - t.stake * 1e-4 * (ce * te + cx * tx))
                w = np.r_[t.stake[te], t.stake[tx]]
                r[p] = {"before": rd[p](t), "after": rd[p](q), "taker_leg_bp": round(float(np.average(np.r_[ce[te], cx[tx]], weights=w)), 2),
                        "taker_legs": int(len(w)), "finite": bool(np.isfinite(q.net).all())}
            res[f"{name} s{s}"] = r
            print(name, s, json.dumps(r))
    mean = {n: {k: round(float(np.mean([res[f"{n} s{s}"]["wf"][k]["late"] for s in (1, 2)])), 2) for k in ("before", "after")} for n in ("MX", "MXVS")}
    d = {n: round(m["after"] - m["before"], 2) for n, m in mean.items()}
    word = "ASSUMPTION_HOLDS_LATE" if all(abs(x) <= 0.5 for x in d.values()) else "COSTS_HIGHER_LATE" if d["MX"] < 0 else "COSTS_LOWER_LATE"
    rec = pd.concat([recorder(f"2026-12-{k}", "kraken2") for k in (22, 23)])
    y26 = b[yr == 2026]
    typ = {p: round(float(rec[rec.pair == p].sell_600.median() / y26[y26.pair == p].sell_600.median()), 2) for p in PAIRS}
    doc = {"verdict": word, "late_seed_mean": mean, "change": d, "late_floor_needs": 6.90,
           "MXVS_above_MX_after": {f"s{s}": round(res[f"MXVS s{s}"]["wf"]["after"]["late"] - res[f"MX s{s}"]["wf"]["after"]["late"], 2) for s in (1, 2)},
           "books": res, "cost_table": tab, "model": {s: [round(float(x), 4) for x in m[0]] + [round(m[1], 4)] for s, m in M.items()}, "recorder_vs_2026_ratio": typ}
    (OUT / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(word, json.dumps(mean), "\nchange", d, "\nMXVS-MX", doc["MXVS_above_MX_after"], "\nrecorder ratio", typ)
    return 0


if __name__ == "__main__":
    sys.exit({"fetch": fetch, "check": check, "run": run}[sys.argv[1]]())
