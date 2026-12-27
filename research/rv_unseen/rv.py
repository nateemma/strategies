"""109 relative value (108's RV30, unchanged) on Binance futures coins it has not seen (research/rv_unseen/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.rv_unseen.rv daily|universe|fetch|check|verdict
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.short_ideas import si
from research.short_side import ss

HERE = Path(__file__).resolve().parent
OUT, UNI, MAN = HERE / "out", HERE / "universe.json", HERE / "manifest.json"
K1D, META = ss.D.EXT / "um_klines_1d", ss.D.EXT / "um_klines_1d" / "listing.json"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix="
GET = "https://data.binance.vision/"
OLD, PANELS, SIZE, AGE, DAY = list(ss.SYMS), 3, 10, 90, pd.Timedelta("1D")
NOT_COINS = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "USDE", "USD1", "DAI", "EUR", "GBP", "AUD", "PAXG", "XAUT", "WBTC", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}
MONTHS = [m.strftime("%Y-%m") for m in pd.date_range("2022-01-01", "2026-11-01", freq="MS")]
N_PL, W = 200, ss.WALLET
HOLES = ["2022-02-26", "2022-02-27", "2022-02-28", "2022-04-01", "2022-04-02"]   # missing from the monthly files of about 50 coins


# ------------------------------------------------------------------------------------------------ data

def _ls(prefix: str) -> list:
    out, mk = [], ""
    while True:
        x = ss.D._get(S3 + prefix + (f"&marker={mk}" if mk else "")).decode()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)/</Prefix>", x) or re.findall(r"<Key>([^<]+\.zip)</Key>", x)
        if "<IsTruncated>true" not in x:
            return [p.split("/")[-1] for p in out]
        mk = re.search(r"<NextMarker>([^<]+)", x)[1]


def _file(url: str, f: Path) -> str:
    want = ss.D._get(url + ".CHECKSUM").decode().split()[0]
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != want:
        body = ss.D._get(url)
        if hashlib.sha256(body).hexdigest() != want:
            raise SystemExit(f"REFUSED: checksum mismatch {f.name}")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body)
    return want


def _holes(s: str, tf: str, folder: Path) -> list:
    """the archive's one-day files for the days its monthly files miss"""
    out = []
    for d in HOLES:
        n = f"{s}USDT-{tf}-{d}.zip"
        url = f"{GET}data/futures/um/daily/klines/{s}USDT/{tf}/{n}"
        if ss.D._get(url + ".CHECKSUM"):
            out.append((n, _file(url, folder / n)))
    return out


def _base(s: str) -> str:
    return re.sub(r"^(1000000|1000|1M)(?=[A-Z])", "", s)


def daily() -> int:
    """daily candles of every USDT perpetual whose coin has, or had, a Binance spot market"""
    spot = {x[:-4] for x in _ls("data/spot/monthly/klines/") if x.endswith("USDT")}
    fut = [x[:-4] for x in _ls("data/futures/um/monthly/klines/") if x.endswith("USDT") and x.isascii()]
    keep = [s for s in fut if (s in spot or _base(s) in spot) and s not in NOT_COINS]
    with ThreadPoolExecutor(16) as ex:
        f1 = dict(zip(keep, ex.map(lambda s: _ls(f"data/futures/um/monthly/klines/{s}USDT/1d/"), keep)))
        sp = dict(zip(keep, ex.map(lambda s: _ls(f"data/spot/monthly/klines/{s if s in spot else _base(s)}USDT/1d/"), keep)))
        jobs = [(s, n) for s in keep for n in f1[s] if "2021-08" <= n[-11:-4] <= MONTHS[-1]]
        got = list(ex.map(lambda j: _file(f"{GET}data/futures/um/monthly/klines/{j[0]}USDT/1d/{j[1]}", K1D / j[0] / j[1]), jobs))
        files = {n: h for (_, n), h in zip(jobs, got)}
        files |= dict(x for y in ex.map(lambda s: _holes(s, "1d", K1D / s), [s for s in keep if f"{s}USDT-1d-2022-02.zip" in f1[s]]) for x in y)
    META.write_text(json.dumps({"files": files, "spot_from": {s: sp[s][0][-11:-4] for s in keep if sp[s]}}, indent=0))
    print("usdt perpetuals", len(fut), "with a spot market", len(keep), "daily files", len(jobs))
    return 0


@lru_cache(maxsize=None)
def days() -> tuple[pd.DataFrame, pd.DataFrame]:
    """closes and dollar volumes, indexed by the day the candle opens"""
    c, q = {}, {}
    for n in json.loads(META.read_text())["files"]:
        s = n.split("USDT-1d-")[0]
        d = ss._zip_csv(K1D / s / n, usecols=range(8), names=ss.D.COLS)
        t = pd.to_datetime(d.open_time.astype("int64"), unit="ms")
        c.setdefault(s, []).append(pd.Series(d.close.astype(float).to_numpy(), t))
        q.setdefault(s, []).append(pd.Series(d.qv.astype(float).to_numpy(), t))
    f = [pd.DataFrame({s: (y := pd.concat(v))[~y.index.duplicated()].sort_index() for s, v in x.items()}).sort_index() for x in (c, q)]
    idx = pd.date_range(f[0].index[0], f[0].index[-1])
    return f[0].reindex(idx), f[1].reindex(idx)


def members(m: str, drop: tuple = (), skip: int = 0) -> list:
    """the 30 unseen coins with the highest median dollar volume over the 30 days before the month; 90 days of unbroken trading"""
    C, Q = days()
    spot = json.loads(META.read_text())["spot_from"]
    q = Q[Q.index < m].iloc[-AGE:]
    ok = (q.fillna(0) > 0).all() & C[C.index < m].iloc[-AGE:].notna().all()
    med = q.iloc[-30:].median()
    el = [s for s in q if ok[s] and s not in OLD and s not in drop and spot.get(s, "9") < m]
    return sorted(el, key=lambda s: (-med[s], s))[skip:skip + PANELS * SIZE]


def universe() -> int:
    u = {m: members(m) for m in MONTHS}
    short = [m for m, v in u.items() if len(v) < PANELS * SIZE]
    if short:
        raise SystemExit(f"REFUSED: too few coins in {short}")
    UNI.write_text(json.dumps(u, indent=0) + "\n")
    allc = sorted({s for v in u.values() for s in v})
    C, _ = days()
    dead = [s for s in allc if C[s].last_valid_index() < C.index[-1] - 5 * DAY]
    print(len(allc), "coins used;", len(dead), "no longer trade:", dead)
    for m in (MONTHS[0], MONTHS[24], MONTHS[-1]):
        print(m, u[m])
    return 0


def _extra() -> dict:
    """the next coins in line, needed when the best coin is left out"""
    return {m: members(m, tuple(v))[:1] for m, v in json.loads(UNI.read_text()).items()}


def download(need: set, funding_only: set, man: Path) -> None:
    coins = sorted({s for s, _ in need | funding_only})
    with ThreadPoolExecutor(16) as ex:
        have = dict(zip(coins, ex.map(lambda s: set(_ls(f"data/futures/um/monthly/klines/{s}USDT/15m/")), coins)))
        fh = dict(zip(coins, ex.map(lambda s: _ls(f"data/futures/um/monthly/fundingRate/{s}USDT/"), coins)))
        jobs, absent = [], []
        for s, m in sorted(need | funding_only):
            n = f"{s}USDT-15m-{m}.zip"
            if (s, m) in need:
                jobs.append((f"{GET}data/futures/um/monthly/klines/{s}USDT/15m/{n}", ss.KL / f"{s}USDT" / n)) if n in have[s] else absent.append(n)
            n = f"{s}USDT-fundingRate-{m}.zip"
            jobs.append((f"{GET}data/futures/um/monthly/fundingRate/{s}USDT/{n}", ss.FU / f"{s}USDT" / n)) if n in fh[s] else absent.append(n)
        got = list(ex.map(lambda j: _file(*j), jobs))
        files = {f.name: h for (_, f), h in zip(jobs, got)}
        early = sorted({s for s, m in need if m in ("2022-02", "2022-04")})
        files |= dict(x for y in ex.map(lambda s: _holes(s, "15m", K1D.parent / "um_klines_15m_days" / s), early) for x in y)
    man.write_text(json.dumps({"files": files, "absent": absent}, indent=0) + "\n")
    print("files", len(jobs), "absent (coin gone)", len(absent), absent)


def fetch() -> int:
    u, x = json.loads(UNI.read_text()), _extra()
    need = set()
    for i, m in enumerate(MONTHS):
        for s in [*u[m], *x[m]]:
            need |= {(s, m)} | ({(s, MONTHS[i + 1])} if i + 1 < len(MONTHS) else set())
    download(need, set(), MAN)
    return 0


@lru_cache(maxsize=None)
def market(old: bool = False, man: Path = MAN) -> dict:
    """execution prices at 00:15, funding per unit and day, for each coin while it is needed"""
    if old:
        D = si.data()
        return {"ex": D["ex"], "fund": D["fund"], "last": {}, "raw": D["ex"].notna()}
    by: dict = {}
    for n, h in json.loads(man.read_text())["files"].items():
        by.setdefault(n.split("USDT-")[0], []).append(n)
    idx = pd.date_range("2022-01-01", "2026-11-30")
    ex, fund, last, stop = {}, {}, {}, {}
    for s, names in by.items():
        k = [ss._zip_csv(K1D.parent / "um_klines_15m_days" / s / n if n[-14:-4] in HOLES else ss.KL / f"{s}USDT" / n, usecols=range(6), names=ss.D.COLS) for n in sorted(names) if "-15m-" in n]
        d = pd.concat(k)
        d.index = pd.to_datetime(d.open_time.astype("int64"), unit="ms")
        d = d[~d.index.duplicated()].sort_index()
        o = d.open.astype(float)
        e = o[o.index.time == pd.Timestamp("00:15").time()]
        e.index = e.index.normalize()
        ex[s], last[s] = e.reindex(idx), (d.index[-1], float(d.close.iloc[-1]))
        stop[s] = pd.Series(d.close.astype(float).reindex(idx + pd.Timedelta("14min"), method="ffill").to_numpy(), idx)
        fn = [n for n in sorted(names) if "fundingRate" in n]
        if not fn:                                              # none in the archive: zero, and counted as missing by the checks
            fund[s] = pd.Series(0.0, idx)
            continue
        f = pd.concat([ss._zip_csv(ss.FU / f"{s}USDT" / n, header=0, skiprows=0) for n in fn])
        t = pd.to_datetime(f.calc_time, unit="ms").dt.floor("1min")
        p = o.reindex(pd.DatetimeIndex(t), method="ffill", tolerance=pd.Timedelta("1h")).fillna(0).to_numpy()
        day = pd.DatetimeIndex(t - pd.Timedelta("15min")).normalize()
        fund[s] = pd.Series(f.last_funding_rate.to_numpy(float) * p, day).groupby(level=0).sum()
    raw = pd.DataFrame(ex)
    px = raw.fillna(pd.DataFrame(stop))                         # a coin that stopped trading keeps its last traded price
    return {"ex": px, "fund": pd.DataFrame(fund).reindex(idx).fillna(0.0), "last": last, "raw": raw.notna()}


# ------------------------------------------------------------------------------------------------ book

def _weights(panel: list, r: pd.Series, seed: int | None) -> pd.Series:
    """108's rule: +1/6 for the 3 strongest, -1/6 for the 3 weakest"""
    k = r[panel].rank(method="first")
    w = ((k > len(panel) - si.TOP).astype(float) - (k <= si.TOP).astype(float)) * 0.5 / si.TOP
    if seed is not None:                                        # each coin gets another member's signal, steady over time
        a, b = (sorted(panel, key=lambda s: hashlib.sha256(f"{seed}|{x}|{s}".encode()).digest()) for x in "ab")
        w = pd.Series(w[b].to_numpy(), a)
    return w


@lru_cache(maxsize=None)
def _mom(old: bool) -> pd.DataFrame:
    if old:
        c = si.data()["close"]
        return c / c.shift(30) - 1
    C, _ = days()
    r = C.ffill() / C.ffill().shift(30) - 1
    r.index = r.index + DAY                                     # known once the candle has closed
    return r


def signals(p: int, era: str, seed: int | None = None, drop: tuple = (), old: bool = False) -> pd.DataFrame:
    a, z = si.eras()[era]
    z = min(z, pd.Timestamp("2026-11-30"))
    idx = pd.date_range(a, z)[:-1]
    M, r = market(old)["ex"].columns, _mom(old)
    u = {} if old else _uni(drop)
    out = {}
    for d in idx:
        panel = OLD if old else u[d.strftime("%Y-%m")][p * SIZE:(p + 1) * SIZE]
        out[d] = _weights(panel, r.loc[d], seed)
    return pd.DataFrame.from_dict(out, orient="index").reindex(index=idx, columns=M).fillna(0.0)


@lru_cache(maxsize=None)
def _uni(drop: tuple) -> dict:
    u = json.loads(UNI.read_text())
    return {m: ([s for s in [*v, *x] if s not in drop])[:PANELS * SIZE] for (m, v), x in zip(u.items(), _extra().values())} if drop else u


def run(p: int, era: str, old: bool = False, sig: pd.DataFrame | None = None, man: Path = MAN, hold=7, **k) -> pd.DataFrame:
    D = market(old, man)
    w = signals(p, era, old=old, **k) if sig is None else sig
    di = w.index.append(pd.DatetimeIndex([w.index[-1] + DAY]))
    px = D["ex"].reindex(di)
    use = (w != 0).any()
    w, px, fund = w.loc[:, use], px.loc[:, use], D["fund"].reindex(w.index).loc[:, use]
    if (px.iloc[:-1].isna() & (w != 0)).any().any():
        raise SystemExit(f"REFUSED: no price for a held coin in {era}")
    px = px.fillna(1.0).to_numpy()                              # before a coin is needed; nothing is held then
    u = hold(w, px) if callable(hold) else si.units("RV30", w.to_numpy(), px) if hold == 7 else w.to_numpy() * W / px[:-1]
    r = si.simulate(u, px, fund.to_numpy())
    d = pd.DataFrame({x: v.sum(axis=1) for x, v in r.items()}, index=w.index)
    d["net1"], d["net"] = d.gross + d.funding - d.cost, d.gross + d.funding - d.cost3
    d["net10"] = d.gross + d.funding - d.turnover * (ss.TAKER + .001)
    d["long_leg"], d["short_leg"] = (np.where(s * u > 0, r["gross"] + r["funding"], 0).sum(axis=1) for s in (1, -1))
    d["era"], d["open_date"], d["close_date"] = era, di[:-1], di[1:]
    d.attrs["coin"] = pd.Series((r["gross"] + r["funding"] - r["cost3"]).sum(axis=0), w.columns)
    d.attrs["u"] = pd.DataFrame(u, w.index, w.columns)
    return d


def book(**k) -> tuple[pd.DataFrame, dict, dict]:
    """the three panels, a third of the wallet each"""
    num, parts, coin, pan = ["gross", "funding", "cost", "cost3", "turnover", "net", "net1", "net10", "long_leg", "short_leg"], [], {}, {}
    for e in si.eras():
        P = [run(p, e, **k) for p in range(PANELS)]
        d = P[0].copy()
        d[num] = sum(x[num] for x in P) / PANELS
        parts.append(d)
        coin[e] = pd.concat([x.attrs["coin"] for x in P]).groupby(level=0).sum() / PANELS
        pan[e] = [ss._pct(x)[e] for x in P]
    for d in parts:
        d.attrs = {}
    return pd.concat(parts, ignore_index=True), coin, pan


def check() -> int:
    out: dict = {}
    man = json.loads(MAN.read_text())
    u = json.loads(UNI.read_text())
    out["files"], out["absent_files"] = len(man["files"]), len(man["absent"])
    out["coins"] = len({s for v in u.values() for s in v})
    out["old_coins_in_universe"] = sum(s in OLD for v in u.values() for s in v)
    err = 0.0
    for e in ("y22", "early", "late"):
        err = max(err, float((run(0, e, old=True).net1.to_numpy() - si.run("RV30", e).net.to_numpy()).__abs__().max()))
    out["old_coins_same_daily_result_as_108_usd"] = err
    D, C = market(), days()[0]
    ex, raw = D["ex"], D["raw"]
    bad, gone, nofund = [], set(), []
    for e in si.eras():
        for p in range(PANELS):
            U = run(p, e).attrs["u"]
            held = U.abs() > 0
            for s in U:
                h = held.index[held[s]]
                miss = h[~raw[s].reindex(h).to_numpy()]
                late = miss[~C[s].reindex(miss).notna().to_numpy()]   # no daily candle either: it had stopped trading
                gone |= {s} if len(late) else set()
                bad += [(s, str(x.date())) for x in miss.difference(late)]
                live = h[h <= D["last"][s][0].normalize()]
                nofund.append((s, len(live), int((D["fund"][s].reindex(live) == 0).sum())))
    out["held_days_without_price"], out["coins_gone_while_held"] = bad[:20], sorted(gone)
    nf = pd.DataFrame(nofund, columns=["s", "n", "z"]).groupby("s").sum()
    out["held_days_without_funding_pct"] = round(100 * float(nf.z.sum() / nf.n.sum()), 2)
    x = C.reindex(columns=ex.columns)
    x.index = x.index + DAY
    r = (ex.where(raw) / x.reindex(ex.index) - 1).abs()
    out["open_0015_vs_last_close_median_pct"], out["same_over_30pct"] = round(100 * float(np.nanmedian(r.to_numpy())), 3), [
        (s, str(d.date()), round(float(r.loc[d, s]), 2)) for d, s in r.stack()[lambda v: v > .3].index][:20]
    j = C[[s for s in ex]].pct_change(fill_method=None)
    mem = {(s, m) for m, v in u.items() for s in v}
    out["daily_moves_over_150pct_or_under_-70pct"] = [(s, str(d.date()), round(float(j.loc[d, s]), 2)) for d, s in j.stack()[lambda v: (v > 1.5) | (v < -.7)].index
                                                       if (s, d.strftime("%Y-%m")) in mem]
    look = 0
    for m in ("2022-06", "2024-05", "2026-02"):
        full, fq = days()
        cut = pd.Timestamp(m + "-01")
        spot = json.loads(META.read_text())["spot_from"]
        q, c = fq[:cut - DAY].iloc[-AGE:], full[:cut - DAY].iloc[-AGE:]
        el = [s for s in q if (q[s].fillna(0) > 0).all() and c[s].notna().all() and s not in OLD and spot.get(s, "9") < m]
        look += sorted(el, key=lambda s: (-q[s].iloc[-30:].median(), s))[:30] != u[m]
        look += int(not np.isclose(full.ffill()[:cut - DAY].iloc[-1] / full.ffill()[:cut - DAY].iloc[-31] - 1, _mom(False).loc[cut], equal_nan=True).all())
    out["universe_or_signal_uses_later_data"] = look
    out["pass"] = bool(not out["old_coins_in_universe"] and err < 1e-6 and not bad and out["held_days_without_funding_pct"] <= 2 and look == 0
                       and out["open_0015_vs_last_close_median_pct"] < 1)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    H = ["early", "late"]
    d, coin, pan = book()
    n = ss._pct(d)
    yr = {**ss.YEARS, "y22": 1.0, "f15": 1.0}
    r: dict = {"basis": "%/yr of a 10,000 wallet in the halves, totals for 2022 and f15; Binance USD-M, taker 0.05 %, 3 bp spread, funding; mean of three 10-coin panels",
               "net": n, "panels_by_volume": pan, **{k: ss._pct(d, k) for k in ("net1", "net10", "gross", "funding", "cost3", "long_leg", "short_leg")},
               "drawdown": {"y22": ss._dd(d[d.era == "y22"]), "2023_26": ss._dd(d[d.era.isin(H)])},
               "worst_day_pct": {e: round(float(g.net.min()) / 100, 1) for e, g in d.groupby("era")},
               "by_quarter_pct": (100 * d.groupby(d.open_date.dt.to_period("Q").astype(str)).net.sum() / W).round(1).to_dict()}
    tot = (coin["early"] / yr["early"]).add(coin["late"] / yr["late"], fill_value=0)
    srt = {e: (v / 100).round(1).sort_values(ascending=False) for e, v in coin.items()}
    r["top_and_bottom_coins"] = {e: {"top": v.head(5).to_dict(), "bottom": v.tail(5).to_dict()} for e, v in srt.items()}
    r["best_coin"] = str(tot.idxmax())
    r["net_without_best_coin"] = ss._pct(book(drop=(r["best_coin"],))[0])
    m = d[d.era.isin(H)].groupby(d.open_date.dt.to_period("M")).net.sum()
    r["months_2023_26"] = {"n": len(m), "positive": int((m > 0).sum()), "best3_share_of_profit": round(float(m.nlargest(3).sum() / m.sum()), 2)}
    pl = pd.DataFrame([ss._pct(book(seed=k)[0]) for k in range(N_PL)])
    r["placebos_beaten_pct"] = {e: round(100 * float((pl[e] < n[e]).mean()), 1) for e in pl}
    r["placebo_10_50_90"] = {e: [round(float(q), 2) for q in pl[e].quantile([.1, .5, .9])] for e in pl}
    old = pd.concat([si.run("RV30", e) for e in si.eras()], ignore_index=True)
    r["together"] = {}
    for name, x, f in (("unseen_half", d, .5), ("unseen_full", d, 1.), ("old_ten_half", old, .5)):
        for s in (1, 2):
            L = ss._long(s)
            y = x[x.era != "f15"][["era", "net", "close_date"]]
            T = pd.concat([L, y.assign(net=y.net * f)], ignore_index=True)
            r["together"][f"{name}_s{s}"] = {"long": ss._pct(L), "both": ss._pct(T), "dd22": [ss._dd(L[L.era == "y22"]), ss._dd(T[T.era == "y22"])],
                                             "dd2326": [ss._dd(L[L.era.isin(H)]), ss._dd(T[T.era.isin(H)])]}
    c = {"a_halves": all(n[e] > 0 for e in H), "a_2022": n["y22"] > 0, "b_placebos": min(r["placebos_beaten_pct"][e] for e in H) >= 90,
         "c_half_size_together": all(x["both"]["y22"] > x["long"]["y22"] and x["dd22"][1] <= x["dd22"][0] and x["dd2326"][1] <= x["dd2326"][0] + 2
                                     for x in (r["together"][f"unseen_half_s{s}"] for s in (1, 2))),
         "d_without_best_coin": all(r["net_without_best_coin"][e] > 0 for e in H), "e_panels": all(sum(v > 0 for v in pan[e]) >= 2 for e in H)}
    r["conditions"], r["cash_floor"] = c, add_floor({e: n[e] for e in H}, basis=r["basis"])
    r["verdict"] = "CONFIRMED" if all(c.values()) else "LEANS" if c["a_halves"] else "NOT_CONFIRMED"
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({f.__name__: f for f in (daily, universe, fetch, check, verdict)}[sys.argv[1]]())
