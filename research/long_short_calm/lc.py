"""129: NNNC_LongShort with and without volatile coins on its short side, full freqtrade backtests (preregistration.json).

    export PYTHONPATH=.:evaluation:NNNC:utils:LongShort
    ../../.venv/bin/python -m research.long_short_calm.lc data|run <plan> [workers]|check|verdict

122's runner, readout and existing runs are used as they are; only the class differs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.long_short import data as D
from research.long_short import lists as L
from research.long_short import run as R
from research.long_short import verdict as V

OUT = Path(__file__).resolve().parent / "out"
H, N_PL, DAY = V.H, 200, pd.Timedelta("1D")
NEW = {"calm": "both", "calm_d": "both_d", "calm_shorts": "shorts"}            # new runs -> 122's runs without the filter
R.PLANS |= {n: [{**R.PLANS[old][0], "name": n}] for n, old in NEW.items()}
R.PLANS["again"] = [{**R.PLANS["both"][0], "name": "again", "clocks": (0,), "seeds": (1,), "periods": ("y22_f01", "f11")}]


# ---------------------------------------------------------------------------------------------------- data and runs

def data() -> int:
    """daily candles of every coin that is ever on a short list, from the archive files 109 checked (Bitcoin has its file already)"""
    from research.rv_unseen import rv

    names, files = {s for p in L.periods() for s in L.short_list(p)} - {"BTC"}, {}
    for n in json.loads(rv.META.read_text())["files"]:
        files.setdefault(n.split("USDT-1d-")[0], []).append(n)
    for s in sorted(names):
        d = pd.concat([D._read(rv.K1D / s / n) for n in files[s]]).drop_duplicates("date").sort_values("date")
        D._save(d, D.path(s, "1d", "futures"))
    print(len(names), "coins")
    return 0


def one(j: dict) -> int:
    """122's run of one period, with the new class in the old one's place"""
    if j["name"] in NEW:
        import NNNC_LongShort as old
        from NNNC_LongShort_Calm import NNNC_LongShort_Calm

        old.NNNC_LongShort = NNNC_LongShort_Calm
    return R.one(j)


def run(name: str, workers: int) -> int:
    env = os.environ | {"FT_MLX_DEVICE": "cpu", "FT_MODEL_EVAL_STRICT": "1"}

    def go(j: dict) -> int:
        stem = f"{j['period']}_s{j['seed']}_c{j['clock']}"
        out = R.RUNS / j["name"]
        if (out / f"{stem}.json").is_file():
            return 0
        (out / "src" / stem).mkdir(parents=True, exist_ok=True)
        with (out / "src" / stem / "log.txt").open("w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "research.long_short_calm.lc", "one", json.dumps(j)], cwd=R.STRAT, stdout=f,
                                stderr=subprocess.STDOUT, env=env | {"FT_MODEL_KEY_SINK": str(out / "src" / stem / "modelkey")}).returncode
        print(name, stem, "rc", rc, flush=True)
        return rc

    with ThreadPoolExecutor(workers) as ex:
        bad = sum(rc != 0 for rc in ex.map(go, R.plan(name)))
    print(name, "failed", bad, flush=True)
    return int(bad > 0)


# ---------------------------------------------------------------------------------------------------- the rule by replay

@lru_cache(maxsize=None)
def skips(p: str) -> pd.DataFrame:
    """by day and coin of the period's list: does the class skip it"""
    from NNNC_LongShort_Calm import NNNC_LongShort_Calm, calm_days

    c = pd.DataFrame({s: pd.read_feather(D.path(s, "1d", "futures")).set_index("date").close for s in L.short_list(p)})
    f = ~calm_days(c, NNNC_LongShort_Calm.SHORT_SKIP)
    return f.set_axis(f.index.tz_localize(None))


def _times(p: str, c: int) -> pd.DatetimeIndex:
    a, z, _, _ = L.periods()[p]
    return pd.date_range(pd.Timestamp(a), pd.Timestamp(z), freq="4h", inclusive="left") + pd.Timedelta(hours=c)


def _taken(p: str, c: int, skip: np.ndarray | None) -> np.ndarray:
    sig, y, busy = V._arrays(p, c)
    q = sig & np.isfinite(y)
    return L.su._take(q if skip is None else q & ~skip, busy)


def _era(p: str) -> str:
    a = L.periods()[p][0]
    return "y22" if p.startswith("y22") else "f15" if p == "f15" else "early" if a < "20241221" else "late"


def replay(kind: str = "real", i: int = 0) -> dict:
    """%/yr of the short side: kind off (no filter), real, moved (skips moved by whole days inside each period) or handed (skips given to
    other coins of the list, drawn anew each month)"""
    g, tot = np.random.default_rng([129, i, kind == "moved"]), dict.fromkeys(V.ERA, 0.0)
    for p in L.periods():
        f = skips(p)
        days = _times(p, 0).normalize().unique()
        S = f.reindex(days, fill_value=True).to_numpy(bool)
        if kind == "moved":
            S = np.roll(S, int(g.integers(5, len(days) - 5)), axis=0)
        elif kind == "handed":
            m = days.year * 12 + days.month
            S = np.concatenate([S[m == k][:, g.permutation(S.shape[1])] for k in m.unique()])
        for c in L.su.CLOCKS:
            s = None if kind == "off" else S[days.get_indexer(_times(p, c).normalize())]
            tot[_era(p)] += 3 * float(np.where(_taken(p, c, s), V._arrays(p, c)[1], 0).sum())
    return {e: v / V.ERA[e] / 4 for e, v in tot.items()}


def both_halves(x: dict) -> float:
    return sum(x[e] * V.ERA[e] for e in H) / sum(V.ERA[e] for e in H)


# ---------------------------------------------------------------------------------------------------- checks

def check() -> int:
    import hashlib

    from research.long_short.shorts import WHY, price
    from research.short_calm import sc

    r: dict = {}
    froz = json.loads((R.STRAT / "research/long_short_forward/preregistration.json").read_text())["code_sha256_16"]
    r["frozen_files_changed"] = [k for k, v in froz.items() if hashlib.sha256((R.STRAT / k).read_bytes()).hexdigest()[:16] != v]
    r["missing"] = [f"{n} {j['period']}_s{j['seed']}_c{j['clock']}" for n in (*NEW, "again") for j in R.plan(n)
                    if not (R.RUNS / n / f"{j['period']}_s{j['seed']}_c{j['clock']}.feather").is_file()]
    if r["missing"]:
        print(r)
        return 1
    col = ["pair", "open_date", "close_date", "open_rate", "close_rate", "stake_amount", "exit_reason"]
    r["same_as_122_when_run_again"] = all(
        pd.read_feather(R.RUNS / "again" / f)[col].equals(pd.read_feather(R.RUNS / "both" / f)[col]) for f in ("y22_f01_s1_c0.feather", "f11_s1_c0.feather"))
    # the class's skips against 128's own code, on the same lists
    n = diff = 0
    C = sc.closes("new")
    for p, (a, z, _, _) in L.periods().items():
        ms = [str(m) for m in pd.period_range(pd.Timestamp(a), pd.Timestamp(z) - DAY, freq="M")]
        f, v = sc.flags(C, {m: L.short_list(p) for m in ms})
        t = pd.date_range(a, z, inclusive="left")
        x, y = f.reindex(t)[L.short_list(p)].to_numpy(bool), skips(p).reindex(t)[L.short_list(p)].to_numpy(bool)
        n += x.size
        diff += int((x != y).sum())
    r["coin_days"], r["coin_days_unlike_128"] = n, diff
    r["wrong_shorts"] = {}
    for name in NEW:
        d = V.book(name)
        s = d[d.is_short]
        day = s.open_date.dt.tz_localize(None).dt.normalize()
        r["wrong_shorts"][name] = int(sum(skips(p).at[t, c] for p, t, c in zip(s.period, day, s.coin)))
        g = d.groupby(["period", "seed", "clock", "is_short"]).size().unstack(fill_value=0)
        r[name] = {"trades": len(d), "shorts": len(s), "periods_without_a_side": int((g == 0).any(axis=1).sum()), "runs": len(g), "late_or_big": int((d.open_date >= "2026-11-25").sum() + (s.stake_amount > 300.01).sum())}
    # shorts-only backtests against the replay: only differences are shown
    rows = []
    for p in L.periods():
        f = skips(p)
        for c in L.su.CLOCKS:
            t = _times(p, c)
            x = _taken(p, c, f.reindex(t.normalize(), fill_value=True).to_numpy(bool))
            i, k = np.nonzero(x)
            for a, s in zip(t[i], np.array(L.short_list(p))[k]):
                q = L.su.coin(s, c).loc[a]
                rows.append((p, c, s, a.tz_localize("UTC"), int(q.why), float(q.y)))
    q = pd.DataFrame(rows, columns=["period", "clock", "coin", "open_date", "why", "y"])
    q["open_date"] = q.open_date.dt.as_unit("ms")
    d = V.book("calm_shorts")
    m = d.assign(open_date=d.open_date.dt.as_unit("ms")).merge(q, on=["period", "clock", "coin", "open_date"], how="outer", indicator=True)
    b = m[m._merge == "both"]
    ends = b.exit_reason == "force_exit"
    gap = (price(b) - 300 * b.y)[~ends].groupby(b.era[~ends]).sum() / 400
    r["gate"] = {"share_same_entry": round(len(b) / len(m), 4), "share_same_exit": round(float((b.exit_reason[~ends].map(WHY) == b.why[~ends].replace(3, 2)).mean()), 4),
                 "points_a_year_apart": {e: round(float(v) / V.ERA[e], 2) for e, v in gap.items()}}
    G = r["gate"]
    r["pass"] = bool(not r["frozen_files_changed"] and r["same_as_122_when_run_again"] and diff / n <= .01 and not any(r["wrong_shorts"].values())
                     and all(r[k]["runs"] == len(R.plan(k)) and not r[k]["late_or_big"] for k in NEW) and not any(r[k]["periods_without_a_side"] for k in ("calm", "calm_d"))
                     and G["share_same_entry"] >= .99 and G["share_same_exit"] >= .95 and max(map(abs, G["points_a_year_apart"].values())) <= 1)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor

    r: dict = {"basis": json.loads((V.OUT / "verdict.json").read_text())["basis"], "books": {}}
    for n in ("calm", "both", "calm_d", "both_d", "calm_shorts", "shorts", "long"):
        d, k = V.book(n), V.n_books(n)
        oct25 = d.close_date.dt.strftime("%Y-%m") == "2025-10"
        r["books"][n] = {"net": V.yr(d, k), "largest_fall": V.fall(d), "largest_fall_by_period": {e: V.fall(g) for e, g in d.groupby("era")}, "trades_per_book": round(len(d) / k),
                         "longs": V.yr(d[~d.is_short], k), "shorts": V.yr(d[d.is_short], k), "without_october_2025": V.yr(d[~oct25], k)["late"],
                         "by_clock": {int(c): V.yr(g, g.seed.nunique()) for c, g in d.groupby("clock")}, "by_seed": {int(s): V.yr(g, g.clock.nunique()) for s, g in d.groupby("seed")}}
    B = {n: x["net"] for n, x in r["books"].items()}
    r["gain"] = {n: {e: round(B[n][e] - B[old][e], 2) for e in V.ERA} for n, old in NEW.items()}
    r["cash_floor"] = {n: add_floor({e: B[n][e] for e in H}, basis=n) for n in ("calm", "calm_d")}
    off, real = replay("off"), replay()
    gain = {e: real[e] - off[e] for e in off}
    r["replay"] = {"gain": {e: round(v, 2) for e, v in gain.items()}, "copies_beaten_pct": {}, "median_gain_of_copies": {}}
    for k in ("handed", "moved"):
        c = pd.DataFrame([replay(k, i) for i in range(N_PL)]) - pd.Series(off)
        r["replay"]["copies_beaten_pct"][k] = {**{e: round(100 * float((c[e] < gain[e]).mean()), 1) for e in V.ERA}, "both_halves": round(100 * float((c.apply(both_halves, axis=1) < both_halves(gain)).mean()), 1)}
        r["replay"]["median_gain_of_copies"][k] = c.median().round(2).to_dict()
    b, lo = B["calm"], B["long"]
    r["rules"] = {"better in both halves": min(r["gain"]["calm"][e] for e in H) > 0, "cash floor": r["cash_floor"]["calm"]["met"],
                  "risk": b["y22"] >= -15 and r["books"]["calm"]["largest_fall"] <= 25,
                  "better than longs alone": b["y22"] > lo["y22"] and max(b[e] - lo[e] for e in H) > 0 and min(b[e] - lo[e] for e in H) >= -1,
                  "copies": min(v["both_halves"] for v in r["replay"]["copies_beaten_pct"].values()) >= 90}
    r["verdict"] = "KEPT (provisional)" if all(r["rules"].values()) else "DROPPED: " + ", ".join(k for k, v in r["rules"].items() if not v)
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    A = sys.argv[1:]
    raise SystemExit(one(json.loads(A[1])) if A[0] == "one" else run(A[1], int((A[2:] or [4])[0])) if A[0] == "run" else {"data": data, "check": check, "verdict": verdict}[A[0]]())
