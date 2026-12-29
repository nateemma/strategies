"""119 117's short rule, unchanged, on 2020 and 2021, dates it has not seen (research/short_old_years/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_old_years.soy fetch|check|verdict|audit
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.rv_unseen import rv
from research.short_old_years import lists as L
from research.short_side import ss
from research.short_unseen import su

HERE = L.HERE
OUT, MAN = HERE / "out", HERE / "manifest.json"
ERA = {"2020": ("2020-06-01", "2021-01-01", 214 / 365.25), "2021": ("2021-01-01", "2022-01-01", 365 / 365.25)}
ALL = sum(n for _, _, n in ERA.values())
CLOCKS, N_PL, TEN = su.CLOCKS, 200, list(ss.SYMS)
UNI = json.loads(L.UNI.read_text())


def ten() -> dict:
    """the original ten coins, each from the month it passes the lists' own age test"""
    first = json.loads(L.META.read_text())["spot_from"]
    days = {s: sum(((d := ss._zip_csv(rv.K1D / s / n, usecols=range(8), names=ss.D.COLS)).open_time.tolist() for n in sorted(day_files(s))), []) for s in TEN}
    return {m: [s for s in TEN if days[s] and pd.to_datetime(days[s][0], unit="ms") <= pd.Timestamp(m) - pd.Timedelta(days=rv.AGE) and first.get(s, "9") < m] for m in UNI}


def day_files(s: str) -> list:
    return [n for n in json.loads(L.META.read_text())["files"] if n.startswith(f"{s}USDT-1d-")]


def fetch() -> int:
    """each listed month, the next one (open trades) and the four before it (the guard's 97 days)"""
    want = {(s, m) for u in (UNI, ten()) for m, v in u.items() for s in v}
    need = {(s, str(pd.Period(m) + k)) for s, m in want for k in range(-4, 2)}
    rv.download(need, set(), MAN)
    return 0


def use_own_files() -> None:
    """118's code reads this study's files: every coin from the archive, none from 106's ready-made candles"""
    su.MAN, su.ss = MAN, type("ss", (), {**vars(ss), "SYMS": ()})
    for f in (su._names, su.raw, su.coin):
        f.cache_clear()


# ---------------------------------------------------------------------------------------------------- trades

def grid(clock: int, uni: dict, era: dict, side: float = su.SIDE, slip: float = su.SLIP) -> dict:
    """118's grid for lists of any length; an empty place points at a coin that never trades"""
    a, z = min(x for x, _, _ in era.values()), max(x for _, x, _ in era.values())
    t = pd.date_range(a, z, freq="4h", inclusive="left") + pd.Timedelta(hours=clock)
    names = sorted({s for v in uni.values() for s in v})
    K = {s: su.coin(s, clock, side, slip).reindex(t) for s in names}
    A = {c: np.column_stack([*(K[s][c].to_numpy() for s in names), np.full(len(t), np.nan)]).astype(float) for c in ("sig", "ok", "y", "fund", "why", "busy")}
    A["close"] = np.column_stack([*(K[s].close.to_numpy() for s in names), np.full(len(t), np.datetime64("NaT"), "datetime64[ns]")])
    at, wide = {s: j for j, s in enumerate(names)}, max(map(len, uni.values()))
    place = {m: [at[s] for s in v] + [len(names)] * (wide - len(v)) for m, v in uni.items()}
    mon, e = t.strftime("%Y-%m"), np.full(len(t), "", object)
    for k, (x, y, _) in era.items():
        e[(t >= x) & (t < y)] = k
    live = np.isfinite(A["y"])
    return {"t": t, "names": [*names, "-"], "slot": np.array([place[m] for m in mon]), "era": e, "live": live, "sig": A["sig"] == 1, "ok": A["ok"] == 1, "y": np.nan_to_num(A["y"]),
            "fund": A["fund"], "why": A["why"], "close": A["close"], "busy": np.nan_to_num(A["busy"]).astype(np.int64), "books": np.array([max(1, len(uni[m]) // 10) for m in mon])}


def table(G: dict) -> pd.DataFrame:
    """118's trades; pct: points of a 10,000 wallet, 900 a short, mean over the ten-coin panels of that month"""
    d = su.table(G)
    d["books"] = G["books"][G["t"].get_indexer(d.open)]
    return d.assign(pct=9 * d.y / d.books)


def yr(d: pd.DataFrame, clocks: int = 4, col: str = "pct") -> dict:
    r = {e: float(d[col][d.era == e].sum()) / clocks for e in ERA}
    return {**{e: round(v / ERA[e][2], 2) for e, v in r.items()}, "both": round(sum(r.values()) / ALL, 2)}


def everything(uni: dict = UNI, **k) -> pd.DataFrame:
    return pd.concat([table(grid(c, uni, ERA, **k)).assign(clock=c) for c in CLOCKS], ignore_index=True)


def placebos(uni: dict) -> pd.DataFrame:
    G, out = [grid(c, uni, ERA) for c in CLOCKS], []
    for i in range(N_PL):
        g, mv = np.random.default_rng([119, i]), {}
        for e in ERA:
            days = int((G[0]["era"] == e).sum()) // 6
            mv[e] = int(g.integers(max(5, days // 20), days - max(5, days // 20)))
        s = {e: 0.0 for e in ERA}
        for q in G:
            v = 9 * np.where(su.trades(q, mv)[0], q["y"], 0).sum(axis=1) / q["books"]
            for e in ERA:
                s[e] += float(v[q["era"] == e].sum()) / 4
        out.append({**{e: s[e] / ERA[e][2] for e in ERA}, "both": sum(s.values()) / ALL})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------- checks

def check() -> int:
    out: dict = {}
    want = json.loads((su.OUT / "verdict.json").read_text())["by_clock"]           # 118's published figures, from its own files
    gap = 0.0
    for c in CLOCKS:
        d = table(grid(c, {m: v for m, v in su.UNI.items()}, {**su.ERA}))
        gap = max(gap, *(abs(float(d.pct[d.era == e].sum()) / su.ERA[e][2] - want[str(c)][e]) for e in su.ERA))
    out["largest_difference_from_118"] = round(gap, 3)
    use_own_files()
    m = json.loads(MAN.read_text())
    out["files"], out["absent"], out["coins"] = len(m["files"]), m["absent"], len({s for v in UNI.values() for s in v})
    out["old_coins_in_lists"] = sum(s in TEN for v in UNI.values() for s in v)
    first, wrong = json.loads(L.META.read_text())["spot_from"], 0
    for k in ("2020-06", "2020-12", "2021-09"):                                   # the list again, from files of earlier months only
        q = {}
        for n in json.loads(L.META.read_text())["files"]:
            if str(pd.Period(k) - 4) <= n[-11:-4] < k:
                q.setdefault(n.split("USDT-1d-")[0], []).append(ss._zip_csv(rv.K1D / n.split("USDT-1d-")[0] / n, usecols=range(8), names=ss.D.COLS).qv.astype(float))
        q = {s: np.concatenate(v)[-90:] for s, v in q.items() if s not in TEN and first.get(s, "9") < k}
        end = {s: json.loads(L.META.read_text())["files"].get(f"{s}USDT-1d-{pd.Period(k) - 1}.zip") for s in q}
        el = sorted((s for s, v in q.items() if len(v) == 90 and (v > 0).all() and end[s]), key=lambda s: (-np.median(q[s][-30:]), s))
        wrong += el[:min(30, len(el) // 10 * 10)] != UNI[k]
    out["lists_different_from_earlier_files_only"] = wrong
    bad, n, gone = {}, 0, set()
    for c in CLOCKS:
        G = grid(c, UNI, ERA)
        row = np.arange(len(G["t"]))[:, None]
        used = G["slot"] < len(G["names"]) - 1
        for i, p in zip(*np.nonzero(used & ~(G["live"] & G["ok"])[row, G["slot"]])):
            s = G["names"][G["slot"][i, p]]
            if G["t"][i] > su.raw(s)[0].index[-1]:
                gone.add(s)
            else:
                bad[s] = bad.get(s, 0) + 1
        n += int(used.sum())
    out["listed_times_not_usable_pct"], out["by_coin"], out["stopped_while_listed"] = round(100 * sum(bad.values()) / n, 2), bad, sorted(gone)
    listed = {(s, k) for k, v in UNI.items() for s in v}
    nf = sorted((s, k) for s, k in listed if f"{s}USDT-fundingRate-{k}.zip" not in m["files"])
    out["listed_months_without_funding"], out["same_pct"] = nf, round(100 * len(nf) / len(listed), 2)
    later = tested = 0
    for day in ("2020-07-10", "2020-12-15", "2021-05-20", "2021-10-10"):
        for s in UNI[day[:7]]:
            for c in CLOCKS:
                cut = pd.Timestamp(day) + pd.Timedelta(hours=c)
                g = [p for p in su.pieces(su.raw(s)[0][lambda x: x.index <= cut]) if p.index[-1] == cut]
                if g:
                    sig = su.signal(g[0], c)[1]
                    tested += 1
                    later += bool(sig[-1]) != bool(su.coin(s, c).sig.loc[cut])
    out["signals_tested_from_cut_data"], out["signals_using_later_data"] = tested, later
    out["cuts_inside_history"] = {s: [str(p.index[0])[:16] for p in q[1:]] for s in sorted({s for s, _ in listed}) if len(q := su.pieces(su.raw(s)[0])) > 1}
    out["pass"] = bool(gap <= .02 and out["old_coins_in_lists"] == 0 and wrong == 0 and out["listed_times_not_usable_pct"] <= 1 and out["same_pct"] <= 2 and later == 0 and tested > 300)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor

    use_own_files()
    d = everything()
    n = yr(d)
    pan = d.assign(pct=9 * d.y)
    r: dict = {"basis": "%/yr of a 10,000 wallet, 900 a short; mean of the month's 10-coin panels and four clocks; Binance USD-M, taker 0.05 % + 3 bp per side, stops 10 bp worse, funding; 2020 is June to December",
               "net": n, "by_clock": {c: yr(d[d.clock == c], 1) for c in CLOCKS}, "by_panel_while_it_exists": {p: yr(pan[pan.panel == p]) for p in range(3)}}
    tot = d.groupby("coin").pct.sum()
    best = str(tot.idxmax())
    r["best_coin"], r["without_best_coin"] = best, yr(d[d.coin != best])
    P = placebos(UNI)
    r["placebos_beaten_pct"] = {e: round(100 * float((P[e] < n[e]).mean()), 1) for e in P}
    r["placebo_10_50_90"] = {e: P[e].quantile([.1, .5, .9]).round(2).tolist() for e in P}
    c = {"a_random_timing": r["placebos_beaten_pct"]["both"] >= 90, "b_each_year_better_than_median_random": min(r["placebos_beaten_pct"][e] for e in ERA) > 50, "c_earns": n["both"] > 0,
         "d_without_best_coin": r["without_best_coin"]["both"] > 0, "e_clocks": sum(v["both"] > 0 for v in r["by_clock"].values()) >= 3, "f_loss_limit": min(n[e] * ERA[e][2] for e in ERA) >= -15}
    r["conditions"] = {k: bool(v) for k, v in c.items()}
    r["verdict"] = "CONFIRMED" if all(c.values()) else "TIMING_HOLDS" if c["a_random_timing"] and c["b_each_year_better_than_median_random"] else "NOT_CONFIRMED"
    r["cash_floor"] = add_floor({"2021": n["2021"]}, periods={"2021": ("2021-01-04", "2022-01-01")}, basis=r["basis"])  # no cash rates on file before that day
    why = d.why.map({0: "target", 1: "stop", 2: "time", 3: "trading stopped"})
    r["trades_per_clock"], r["win_share"] = (d.groupby("era").size() / 4).round(0).to_dict(), d.groupby("era").y.apply(lambda v: round(float((v > 0).mean()), 3)).to_dict()
    r["mean_trade_pct"] = (100 * d.groupby("era").y.mean()).round(3).to_dict()
    r["exits_share"] = {e: why[d.era == e].value_counts(normalize=True).round(3).to_dict() for e in ERA}
    r["funding"] = yr(d.assign(f=9 * d.fund / d.books), col="f")
    r["worst_trade_pct"] = round(100 * float(d.y.min()), 1)
    q = d.assign(pct=d.pct / 4)
    r["by_month"] = q.groupby(q.open.dt.to_period("M").astype(str)).pct.sum().round(1).to_dict()
    r["coins_positive"] = f"{int((tot > 0).sum())} of {len(tot)}"
    r["coins"] = {"best": (tot / 4).nlargest(5).round(1).to_dict(), "worst": (tot / 4).nsmallest(5).round(1).to_dict()}
    q = q.sort_values("close")
    eq = np.r_[0, q.pct.cumsum()]
    r["risk"] = {"drawdown_pts": round(float((np.maximum.accumulate(eq) - eq).max()), 1), "total": round(float(q.pct.sum()), 1),
                 "without_5_best_days": round(float(q.pct.sum() - q.groupby(q.close.dt.normalize()).pct.sum().nlargest(5).sum()), 1)}
    r["cost_15bp"], r["cost_25bp"], r["stops_1pct_worse"] = (yr(everything(**k)) for k in ({"side": .0015}, {"side": .0025}, {"slip": .01}))
    T = ten()
    o = everything(T)
    r["original_ten_not_judged"] = {"net": yr(o.assign(pct=9 * o.y)), "coins_by_month": {m: len(v) for m, v in T.items()}}
    btc = su.raw("BTC")[0].close.resample("1W").last().pct_change()
    r["weekly_corr_BTC"] = round(float(q.set_index("close").pct.resample("1W").sum().corr(btc)), 3)
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


def audit() -> int:
    """after the verdict, as in 118: average short of the period + how good its moment was for all listed coins + how it beat them"""
    use_own_files()
    out = []
    for c in CLOCKS:
        G = grid(c, UNI, ERA)
        y = pd.DataFrame(np.where(G["live"], G["y"], np.nan)[np.arange(len(G["t"]))[:, None], G["slot"]], G["t"])
        d, now, st = table(G), y.mean(axis=1), y.stack()
        d["drift"] = d.era.map(st.groupby(G["era"][G["t"].get_indexer(st.index.get_level_values(0))]).mean())
        d["moment"] = now.reindex(d.open).to_numpy() - d.drift
        d["coin_pick"] = d.y - d.drift - d.moment
        out.append(d)
    d, r = pd.concat(out), {}
    for e, (_, _, n) in ERA.items():
        q = d[d.era == e]
        W = 9 * q[["y", "drift", "moment", "coin_pick"]].div(q.books, axis=0).groupby(q.open.dt.to_period("W")).sum() / n / 4
        g = np.random.default_rng(1)
        b = np.array([W.to_numpy()[g.integers(0, len(W), len(W))].sum(axis=0) for _ in range(2000)])
        r[e] = {k: {"yr_pct": round(float(W[k].sum()), 1), "weeks_resampled_5_95": np.quantile(b[:, i], [.05, .95]).round(1).tolist()} for i, k in enumerate(W)}
    (OUT / "audit.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "verdict": verdict, "audit": audit}[sys.argv[1]]())
