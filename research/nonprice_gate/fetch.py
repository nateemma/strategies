"""051 T00x: fetch the free sources 035 lacks, into `user_data/data/external/` (uncommitted, FR-009).

    PYTHONPATH=. ../../.venv/bin/python -m research.nonprice_gate.fetch [--only binance|funding|daily]

  binance  BTC, ETH: global-spot 15m klines, UM premium-index 15m klines, UM 5-min metrics (035's fetcher)
  funding  UM monthly fundingRate archives 2021-01..2026-08 for the 10 alts + BTC + ETH (checksummed)
  daily    Fear & Greed (alternative.me), total stablecoin supply (DefiLlama), ^VIX / ^GSPC / DX-Y.NYB daily
           closes (Yahoo chart API; FRED times out from here). No published checksums: the sha256 of the
           stored body and fetched_at are recorded in manifest_051.json (histories can be restated).

Downloads are untrusted data: stored as fetched and parsed later with json / zipfile; nothing is executed.
Only the module's own https constants are fetched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

from research.new_inputs import fetch as F035
from research.nonprice_gate import common as C

FUNDING_PAIRS = tuple(f"{a}/USDT" for a in C.ALTS + C.MAJORS)
DAILY_URLS = {
    "fng.json": "https://api.alternative.me/fng/?limit=0&format=json",
    "stablecoins.json": "https://stablecoins.llama.fi/stablecoincharts/all",
}
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=1577836800&period2=1789000000&interval=1d"
YAHOO_SYMS = {"vix.json": "%5EVIX", "spx.json": "%5EGSPC", "dxy.json": "DX-Y.NYB"}


def funding_urls(sym: str) -> list[str]:
    return [f"{F035.DV}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{d:%Y-%m}.zip"
            for d in F035._months(F035.FIRST_MONTH, F035.LAST_MONTH)]


def fetch_funding() -> dict:
    man = F035.load_manifest()
    counts: dict = {}
    for p in FUNDING_PAIRS:
        sym = p.replace("/", "")
        for url in funding_urls(sym):
            dest = C.EXTERNAL / "um_funding" / sym / url.rsplit("/", 1)[1]
            e = man.get(str(dest))
            if e and (e["status"] == "absent" or (e["status"] == "verified" and dest.is_file())):
                continue
            e = F035.fetch_one(url, dest)
            man[str(dest)] = e
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        F035.save_manifest(man)
        print(sym, counts, flush=True)
    return counts


def _get_browser_ua(url: str) -> tuple[int, bytes]:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=90) as r:  # noqa: S310
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def fetch_daily() -> dict:
    C.DAILY.mkdir(parents=True, exist_ok=True)
    man = json.loads(C.MANIFEST_051.read_text()) if C.MANIFEST_051.is_file() else {}
    jobs = dict(DAILY_URLS) | {k: YAHOO.format(sym=s) for k, s in YAHOO_SYMS.items()}
    out = {}
    for name, url in jobs.items():
        st, body = _get_browser_ua(url)
        if st != 200 or not body:
            out[name] = f"http_{st}"
            continue
        json.loads(body)                       # must parse as JSON; never executed
        (C.DAILY / name).write_bytes(body)
        man[name] = {"url": url, "status": "fetched", "sha256": hashlib.sha256(body).hexdigest(),
                     "bytes": len(body), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "checksum": "none published (sha of stored body)"}
        out[name] = "ok"
        time.sleep(1.0)
    C.MANIFEST_051.write_text(json.dumps(man, indent=1, sort_keys=True))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("binance", "funding", "daily"))
    a = ap.parse_args(argv)
    if C.busy():
        print("REFUSED: a freqtrade job is running:", C.busy())
        return 2
    if a.only in (None, "daily"):
        print("daily", fetch_daily(), flush=True)
    if a.only in (None, "funding"):
        print("funding", fetch_funding(), flush=True)
    if a.only in (None, "binance"):
        pairs = tuple(f"{m}/USDT" for m in C.MAJORS)
        for src in ("global_spot", "um_premium", "um_metrics"):
            print(src, F035.fetch_archives(src, pairs), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
