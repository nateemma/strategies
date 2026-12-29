"""Rebuild the short side's coin list for NNNC_LongShort and write it into its settings file.

    python scripts/longshort_short_list.py [--month 2027-01] [--config config/config_longshort.json] [--write]

The rule (fixed beforehand, the same for every month): the 30 USDT perpetuals with the highest median daily dollar volume over the 30 days before the
month, among coins that traded on each of the last 90 days and had a Binance spot market before the month; stablecoins, indices and the coins
of the long side are left out. It reads Binance's public archive (data.binance.vision) and needs no account. Without --write it only prints.
Change the list between test periods, never because of how a coin did.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

S3, GET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=", "https://data.binance.vision/"
NOT_COINS = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "USDE", "USD1", "DAI", "EUR", "GBP", "AUD", "PAXG", "XAUT", "WBTC", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}
SIZE, AGE, VOLUME_DAYS = 30, 90, 30


def get(url: str) -> bytes:
    for wait in (2, 10, 30, None):                 # dropped connections; an answer such as "not found" is not retried
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def names(prefix: str) -> list[str]:
    out, marker = [], ""
    while True:
        x = get(S3 + prefix + (f"&marker={marker}" if marker else "")).decode()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)/</Prefix>", x) or re.findall(r"<Key>([^<]+\.zip)</Key>", x)
        if "<IsTruncated>true" not in x:
            return [n.split("/")[-1] for n in out]
        marker = re.search(r"<NextMarker>([^<]+)", x)[1]


def daily(coin: str, month: str) -> pd.Series:
    """dollar volume by day of one month"""
    n = f"{coin}USDT-1d-{month}"
    with zipfile.ZipFile(io.BytesIO(get(f"{GET}data/futures/um/monthly/klines/{coin}USDT/1d/{n}.zip"))) as z:
        d = pd.read_csv(z.open(f"{n}.csv"), header=None, usecols=[0, 7])
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    return pd.Series(d[7].to_numpy(), pd.to_datetime(d[0], unit="ms"))


def spot_name(coin: str) -> str:
    return re.sub(r"^(1000000|1000|1M)(?=[A-Z])", "", coin)


def short_list(month: str, longs: set[str]) -> list[str]:
    first = pd.Timestamp(month)
    need = pd.date_range(first - pd.Timedelta(days=AGE), first - pd.Timedelta(days=1))
    months = sorted({d.strftime("%Y-%m") for d in need})
    spot = {n[:-4] for n in names("data/spot/monthly/klines/") if n.endswith("USDT")}
    coins = [n[:-4] for n in names("data/futures/um/monthly/klines/") if n.endswith("USDT") and n.isascii()]
    coins = [c for c in coins if (c in spot or spot_name(c) in spot) and c not in NOT_COINS and c not in longs]

    def volume(c: str) -> float | None:
        have = set(names(f"data/futures/um/monthly/klines/{c}USDT/1d/"))
        if any(f"{c}USDT-1d-{m}.zip" not in have for m in months):
            return None
        v = pd.concat([daily(c, m) for m in months]).reindex(need)
        if not (v.fillna(0) > 0).all():
            return None
        s = c if c in spot else spot_name(c)
        if min((n[-11:-4] for n in names(f"data/spot/monthly/klines/{s}USDT/1d/")), default="9") >= month:
            return None
        return float(v.iloc[-VOLUME_DAYS:].median())

    with ThreadPoolExecutor(8) as ex:
        v = {c: x for c, x in zip(coins, ex.map(volume, coins)) if x is not None}
    if len(v) < SIZE:
        raise SystemExit(f"Only {len(v)} coins qualify for {month}. The archive publishes a month's files a few days after it ends; try an earlier --month.")
    return sorted(v, key=lambda c: (-v[c], c))[:SIZE]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--month", default=pd.Timestamp.now().strftime("%Y-%m"))
    a.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "config_longshort.json")
    a.add_argument("--write", action="store_true")
    x = a.parse_args()
    c = json.loads(x.config.read_text())
    longs = c["longshort"]["long_pairs"]
    new = [f"{s}/USDT:USDT" for s in short_list(x.month, {p.split("/")[0] for p in longs})]
    old = c["longshort"]["short_pairs"]
    print(f"short list for {x.month}:", " ".join(p.split("/")[0] for p in new))
    print("new:", sorted(set(new) - set(old)), "\nleaving:", sorted(set(old) - set(new)))
    if x.write:
        c["longshort"] |= {"short_pairs": new, "short_list_month": x.month}
        c["exchange"]["pair_whitelist"] = [*longs, *new]
        x.config.write_text(json.dumps(c, indent=4) + "\n")
        print("written to", x.config)


if __name__ == "__main__":
    main()
