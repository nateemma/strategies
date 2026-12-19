"""085 data: Binance global spot klines from Binance's public archive (checksum-verified), freqtrade feathers, switches.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.venue_global.data fetch [--until YYYY-MM-DD]
    ... convert          # 15m + 1m feathers into user_data/data/binance_global_priced, acceptance -> out/data.json
    ... flags            # 079 A1 crash flags + 200-day BEAR days on Binance prices -> out/flags_A1_global.json, out/flags.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
EXT = DATA / "external"
SRC = {"15m": EXT / "global_spot", "1m": EXT / "global_spot_1m"}
OUT_DIR = DATA / "binance_global_priced"
OUT = HERE / "out"
MANIFEST = HERE / "manifest.json"
BASE = "https://data.binance.vision/data/spot"
SYMS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")
TRADED = SYMS[:10]
START = dt.date(2021, 1, 1)
UA = {"User-Agent": "research-script"}
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tbb", "tbq", "ig"]


def _get(url: str) -> bytes | None:
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (k + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (k + 1))
    raise SystemExit(f"REFUSED: cannot fetch {url}")


def _files(sym: str, tf: str, until: dt.date) -> list[tuple[str, str]]:
    """(archive path, local file) for every month from 2021-01 to the last complete month, then daily files"""
    out, m = [], START
    first_open = until.replace(day=1)
    while m < first_open:
        name = f"{sym}USDT-{tf}-{m:%Y-%m}.zip"
        out.append((f"monthly/klines/{sym}USDT/{tf}/{name}", name))
        m = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    d = first_open
    while d <= until:
        name = f"{sym}USDT-{tf}-{d:%Y-%m-%d}.zip"
        out.append((f"daily/klines/{sym}USDT/{tf}/{name}", name))
        d += dt.timedelta(days=1)
    return out


def fetch(until: dt.date) -> int:
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    bad, new = [], 0
    for tf in ("15m", "1m"):
        for s in SYMS:
            d = SRC[tf] / f"{s}USDT"
            d.mkdir(parents=True, exist_ok=True)
            for path, name in _files(s, tf, until):
                e = man.get(path)
                f = d / name
                if e and e["status"] == "verified" and f.exists() and not path.startswith("daily/"):
                    if hashlib.sha256(f.read_bytes()).hexdigest() == e["sha256"]:
                        continue
                    bad.append(path)     # changed on disk since it was verified: refuse (delete it and fetch again to restore)
                    continue
                if e and e["status"] == "missing" and not path.startswith("daily/"):
                    continue
                ck = _get(f"{BASE}/{path}.CHECKSUM")
                if ck is None:
                    man[path] = {"url": f"{BASE}/{path}", "status": "missing", "fetched_at": _now()}
                    continue
                want = ck.decode().split()[0]
                body = f.read_bytes() if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == want else _get(f"{BASE}/{path}")
                got = hashlib.sha256(body).hexdigest() if body else None
                if got != want:
                    man[path] = {"url": f"{BASE}/{path}", "status": "mismatch", "sha256": got, "expected": want, "fetched_at": _now()}
                    bad.append(path)
                    continue
                if not f.exists() or f.read_bytes() != body:
                    f.write_bytes(body)
                    new += 1
                man[path] = {"url": f"{BASE}/{path}", "status": "verified", "sha256": want, "bytes": len(body), "fetched_at": _now()}
            MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
            print(tf, s, "files", sum(1 for k, v in man.items() if f"/{s}USDT/{tf}/" in k and v["status"] == "verified"), flush=True)
    print("new files", new, "mismatches", len(bad))
    for b in bad:
        print("MISMATCH", b)
    return 1 if bad else 0


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(sym: str, tf: str) -> pd.DataFrame:
    man = json.loads(MANIFEST.read_text())
    rows = []
    for path, e in sorted(man.items()):
        if e["status"] != "verified" or f"/{sym}USDT/{tf}/" not in path:
            continue
        zp = SRC[tf] / f"{sym}USDT" / Path(path).name
        if hashlib.sha256(zp.read_bytes()).hexdigest() != e["sha256"]:
            raise SystemExit(f"REFUSED: {path} differs from its verified checksum (run data fetch)")
        with zipfile.ZipFile(zp) as z:
            txt = z.read(z.namelist()[0]).decode()
        rows.append(pd.read_csv(io.StringIO(txt), header=None, names=COLS, skiprows=0 if txt[:1].isdigit() else 1,
                                usecols=range(6)))
    d = pd.concat(rows, ignore_index=True)
    ot = d.open_time.astype("int64")
    d["date"] = pd.to_datetime(np.where(ot > 10**14, ot // 1000, ot), unit="ms", utc=True)   # microseconds from 2025
    d = d.drop_duplicates("date").sort_values("date")
    return d[["date", "open", "high", "low", "close", "volume"]].astype({c: float for c in ("open", "high", "low", "close", "volume")})


def _fill(d: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, int]:
    idx = pd.date_range(d.date.min(), d.date.max(), freq=freq, tz="UTC")
    f = d.set_index("date").reindex(idx)
    missing = int(f.close.isna().sum())
    f["close"] = f["close"].ffill()
    for c in ("open", "high", "low"):
        f[c] = f[c].fillna(f["close"])
    f["volume"] = f["volume"].fillna(0.0)
    f = f.rename_axis("date").reset_index()
    f["date"] = f["date"].astype("datetime64[s, UTC]")
    return f, missing


def _inputs(man: dict, sym: str) -> str:
    """one hash over the symbol's verified archive files (path + checksum): unchanged inputs -> same feathers"""
    keys = sorted(k for k, v in man.items() if f"/{sym}USDT/" in k and v["status"] == "verified")
    return hashlib.sha256("".join(f"{k}={man[k]['sha256']}\n" for k in keys).encode()).hexdigest()


def convert() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep, ok = {}, True
    man = json.loads(MANIFEST.read_text())
    prev = json.loads((OUT / "data.json").read_text())["pairs"] if (OUT / "data.json").exists() else {}
    for s in SYMS:
        h, old = _inputs(man, s), prev.get(s, {})
        if old.get("inputs_sha256") == h and old.get("accepted") and all(
                (OUT_DIR / f"{s}_USDT-{tf}.feather").exists() and hashlib.sha256((OUT_DIR / f"{s}_USDT-{tf}.feather").read_bytes()).hexdigest()
                == old.get(f"sha256_{tf}") for tf in ("15m", "1m")):
            rep[s] = old
            print(s, "unchanged inputs: kept", flush=True)
            continue
        q, m = _read(s, "15m"), _read(s, "1m")
        r = m[m.volume > 0].set_index("date").resample("15min").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        j = q.set_index("date").join(r, rsuffix="_m", how="inner")
        good = np.all([np.isclose(j[c], j[f"{c}_m"], rtol=1e-9) for c in ("open", "high", "low", "close")], axis=0) \
            & np.isclose(j.volume, j.volume_m, rtol=1e-6)
        q15, miss15 = _fill(q, "15min")
        m1, miss1 = _fill(m, "1min")
        cont = bool((q15.date.diff().dropna() == pd.Timedelta(minutes=15)).all() and (m1.date.diff().dropna() == pd.Timedelta(minutes=1)).all())
        r_ = {"first": str(q15.date.min()), "last": str(q15.date.max()), "bars_15m": int(len(q15)), "filled_15m_share": round(miss15 / len(q15), 5),
              "bars_1m": int(len(m1)), "filled_1m_share": round(miss1 / len(m1), 5), "rebuild_15m_match": round(float(good.mean()), 5),
              "rebuild_bars": int(len(j)), "continuous": cont, "inputs_sha256": h}
        r_["accepted"] = bool(cont and r_["rebuild_15m_match"] >= 0.99)
        ok &= r_["accepted"]
        if r_["accepted"]:
            for tf, f in (("15m", q15), ("1m", m1)):
                p = OUT_DIR / f"{s}_USDT-{tf}.feather"
                f.to_feather(p)
                r_[f"sha256_{tf}"] = hashlib.sha256(p.read_bytes()).hexdigest()
        rep[s] = r_
        print(s, json.dumps(r_), flush=True)
    doc = {"accepted": bool(ok), "data_through": min(v["last"] for v in rep.values()),
           "source_files_verified": sum(1 for v in man.values() if v["status"] == "verified"),
           "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), "pairs": rep}
    OUT.mkdir(exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("data accepted" if ok else "REFUSED: data not accepted")
    return 0 if ok else 1


def flags() -> int:
    from research.kraken_crash import crash as C

    sys.path[:0] = [str(STRAT / "NNNC")]
    old = json.loads((C.HERE / "flags_A1.json").read_text())
    C.KRK = OUT_DIR
    f = C.flag_series(C.DEFS["A1"])
    f = f[f.index >= "2022-01-01"]
    on = [t.strftime("%Y-%m-%dT%H:%M") for t in f[f].index]
    doc = {**{k: v for k, v in old.items() if k not in ("flagged", "share_of_bars")}, "source": "binance_global_priced", "flagged": on}
    (OUT / "flags_A1_global.json").write_text(json.dumps(doc) + "\n")
    import _crash_hold as CH

    CH._BEAR.clear()
    CH.BTC = OUT_DIR / "BTC_USDT-15m.feather"
    bear = CH.bear_sets()["sma200"]
    per = {"y2022": ("2022-01-01", "2022-12-31"), "early": ("2023-01-02", "2024-12-31"), "late": ("2025-01-01", "2026-09-07"),
           "f15": ("2026-09-07", "2026-12-06")}
    kr = set(json.loads((C.HERE / "flags_A1.json").read_text())["flagged"])
    r = {"flagged_bars": len(on), "flag_overlap_with_kraken_A1": round(len(kr & set(on)) / max(1, len(kr | set(on))), 3),
         "sma200_bear_share": {k: round(float(np.mean([d.date() in bear for d in pd.date_range(a, b)])), 3) for k, (a, b) in per.items()}}
    (OUT / "flags.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        u = (dt.date.fromisoformat(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv
             else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=2))     # the archive lags about a day
        raise SystemExit(fetch(u))
    raise SystemExit({"convert": convert, "flags": flags}[cmd]())
