"""122 data: Binance archive futures candles and funding -> freqtrade's futures format in user_data/data/binance_um/futures.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.long_short.data fetch1m|convert|spot|check

15-minute candles for every coin that is ever on a short list, the ten long coins and BTC; 1-minute candles for the ten long
coins; funding rounded down to its hour (freqtrade joins it to the hourly mark price by exact time); mark price = the traded
price at that hour. Nothing is sent to Binance's API: all files come from the public archive already used by 106-119.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
DIR = DATA / "binance_um"
K1M, MAN = DATA / "external" / "um_klines_1m", HERE / "manifest_1m.json"
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}USDT/1m/{n}"
MONTHS = [str(m) for m in pd.period_range("2021-12", "2026-11", freq="M")]
OHLCV = ["open", "high", "low", "close", "volume"]


def pair(s: str) -> str:
    return f"{s}/USDT:USDT"


def path(s: str, tf: str, kind: str) -> Path:
    return DIR / "futures" / f"{s}_USDT_USDT-{tf}-{kind}.feather"


def coins() -> tuple[list, list]:
    from research.long_short import lists  # noqa: F401  (118's loader then reads this study's longer file list)
    from research.rv_unseen import rv
    from research.short_side import ss

    return list(ss.SYMS), sorted({s for v in json.loads(rv.UNI.read_text()).values() for s in v})


def fetch1m() -> int:
    from research.venue_global import data as D

    def one(a):
        s, m = a
        n = f"{s}USDT-1m-{m}.zip"
        u, f = URL.format(s=s, n=n), K1M / f"{s}USDT" / n
        want = D._get(u + ".CHECKSUM")
        if want is None:
            return n, None
        want = want.decode().split()[0]
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != want:
            b = D._get(u)
            if b is None or hashlib.sha256(b).hexdigest() != want:
                raise SystemExit(f"REFUSED: checksum mismatch {n}")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b)
        return n, want

    with ThreadPoolExecutor(8) as ex:
        man = dict(ex.map(one, [(s, m) for s in coins()[0] for m in MONTHS]))
    MAN.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print("files", len(man), "absent", [k for k, v in man.items() if v is None])
    return 0


def _read(f: Path) -> pd.DataFrame:
    with zipfile.ZipFile(f) as z:
        t = z.read(z.namelist()[0])
    d = pd.read_csv(io.BytesIO(t), header=None, skiprows=0 if t[:1].isdigit() else 1, usecols=range(6), names=["t", *OHLCV])
    d["date"] = pd.to_datetime(d.pop("t").astype("int64"), unit="ms", utc=True)
    return d[["date", *OHLCV]].astype({c: float for c in OHLCV})


def _save(d: pd.DataFrame, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    d.reset_index(drop=True).to_feather(f, compression="lz4", compression_level=9)


def _filled(d: pd.DataFrame) -> pd.DataFrame:
    """holes in the 15-minute candles filled with the last close, as freqtrade's loader and 118's do"""
    x = d.set_index("date").reindex(pd.date_range(d.date.iloc[0], d.date.iloc[-1], freq="15min"))
    c = x.close.ffill()
    x = x.assign(close=c, volume=x.volume.fillna(0.0)).apply(lambda v: v.fillna(c))
    return x.rename_axis("date").reset_index()


def _coin(s: str) -> dict:
    """15-minute, hourly mark and hourly funding files of one coin; the files are the ones 118's rules read"""
    from research.rv_unseen import rv
    from research.short_side import ss
    from research.short_unseen import su

    if s in ss.SYMS:
        files, fund = sorted((ss.KL / f"{s}USDT").glob("*-15m-*.zip")), ss.funding(s)
    else:
        files = [rv.K1D.parent / "um_klines_15m_days" / s / n if n[-14:-4] in rv.HOLES else ss.KL / f"{s}USDT" / n
                 for n in sorted(su._names()[s]) if "-15m-" in n]
        fund = su.raw(s)[1]
    d = pd.concat([_read(f) for f in files]).drop_duplicates("date").sort_values("date")
    _save(d, path(s, "15m", "futures"))
    h = _filled(d)                       # a funding payment inside a hole still needs a price
    h = h[h.date.dt.minute == 0]
    _save(h, path(s, "1h", "mark"))
    q = pd.DataFrame({"date": fund.index.tz_localize("UTC").floor("1h"), "funding_rate": fund.to_numpy(float)}).drop_duplicates("date")
    _save(q, path(s, "1h", "funding_rate"))
    n = int(q.date.isin(h.date).sum())
    return {"bars": len(d), "first": str(d.date.iloc[0]), "last": str(d.date.iloc[-1]), "funding": len(q), "funding_joined": n,
            "tick": _tick(d)}


def _tick(d: pd.DataFrame) -> float:
    """price step in the coin's latest month: the most decimals its candles use"""
    v = d[d.date >= d.date.iloc[-1] - pd.Timedelta("30D")][["open", "close"]].to_numpy().ravel()
    return next((10.0 ** -k for k in range(9) if np.allclose(v, v.round(k), rtol=0, atol=1e-10)), 1e-9)


def _btc_daily() -> None:
    """Bitcoin's daily candles back to 2020 (the 200-day average of January 2022 needs mid-2021)"""
    from research.rv_unseen import rv
    from research.short_side import ss

    f = [*(ss.KL / "BTCUSDT").glob("*-15m-*.zip"), *(rv.K1D.parent / "um_klines_15m_days" / "BTC").glob("*-15m-*.zip")]
    d = pd.concat([_read(x) for x in f]).drop_duplicates("date").sort_values("date").set_index("date")
    x = d.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    assert (x.index.to_series().diff().dropna() == pd.Timedelta("1D")).all(), "BTC daily candles have a gap"
    _save(x.reset_index(), path("BTC", "1d", "futures"))


def convert() -> int:
    L, S = coins()
    out = {s: _coin(s) for s in [*L, *S]}
    _btc_daily()
    for s in L:
        f = sorted((K1M / f"{s}USDT").glob("*.zip"))
        if f:
            d = pd.concat([_read(x) for x in f]).drop_duplicates("date").sort_values("date")
            _save(d, path(s, "1m", "futures"))
            out[s]["bars_1m"] = len(d)
    (HERE / "out" / "data.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out), "coins")
    return 0


def spot() -> int:
    """the spot candles of 085 under futures names, without funding: for comparing the new class with the research one"""
    src, out = DATA / "binance_global_priced", DATA / "binance_um_spotcopy"
    for s in [*coins()[0], "BTC"]:
        d = pd.read_feather(src / f"{s}_USDT-15m.feather")
        w = {"15m-futures": d, "1h-mark": d[d.date.dt.minute == 0]}
        w["1h-funding_rate"] = w["1h-mark"][["date"]].assign(funding_rate=0.0)
        if s == "BTC":
            w["1d-futures"] = d.set_index("date").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()
        else:
            w["1m-futures"] = pd.read_feather(src / f"{s}_USDT-1m.feather")
        for k, x in w.items():
            _save(x, out / "futures" / f"{s}_USDT_USDT-{k}.feather")
    return 0


def check() -> int:
    from research.short_unseen import su

    d = json.loads((HERE / "out" / "data.json").read_text())
    L, S = coins()
    bad = []
    for s in [*L, *S]:
        x = _filled(pd.read_feather(path(s, "15m", "futures"))).set_index("date")
        r = su.raw(s)[0]
        j = r.index.tz_localize("UTC").intersection(x.index)
        if len(j) != len(r) or not np.allclose(x.loc[j, ["open", "high", "low", "close"]].to_numpy(), r.set_axis(r.index.tz_localize("UTC")).loc[j].to_numpy()):
            bad.append(s)
    lost = {s: v["funding"] - v["funding_joined"] for s, v in d.items() if v["funding"] - v["funding_joined"] > 0}
    one = {}
    for s in L:                          # 1-minute candles add up to the 15-minute ones
        m = pd.read_feather(path(s, "1m", "futures")).set_index("date")
        q = pd.read_feather(path(s, "15m", "futures")).set_index("date")
        a = m.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        j = a.index.intersection(q.index)
        one[s] = round(100 * float((~np.isclose(a.loc[j], q.loc[j, a.columns], rtol=1e-9).all(axis=1)).mean()), 4)
    r = {"coins": len(d), "candles_differ_from_118": bad, "funding_not_joined": lost, "1m_vs_15m_bars_differing_pct": one,
         "pass": not bad and max(one.values()) < .1}
    (HERE / "out" / "data_check.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit({"fetch1m": fetch1m, "convert": convert, "spot": spot, "check": check}[sys.argv[1]]())
