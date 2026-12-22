"""B09: download the point-in-time-safe on-chain inputs (public, no key) to user_data/data/external/onchain/ with a
manifest. Re-runnable; each run also keeps a dated snapshot so later revisions can be detected.
  python -m research.onchain.fetch
"""
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2].parent / "data" / "external" / "onchain"
UA = {"User-Agent": "research-client"}
CM = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_ASSETS = ["btc", "eth", "xrp", "link", "aave", "ltc", "bch", "dot", "zec"]
CM_METRICS = ["AdrActCnt", "TxTfrCnt", "SplyCur", "HashRate", "IssTotNtv", "FeeTotNtv"]   # USD versions are not in the free tier


def _get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def stablecoins() -> pd.DataFrame:
    rows = _get("https://stablecoins.llama.fi/stablecoincharts/all")
    d = pd.DataFrame({"date": pd.to_datetime([int(r["date"]) for r in rows], unit="s", utc=True),
                      "stable_usd": [float(r.get("totalCirculatingUSD", {}).get("peggedUSD", float("nan"))) for r in rows]})
    today = pd.Timestamp(datetime.now(timezone.utc).date(), tz="UTC")
    return d[d.date < today].reset_index(drop=True)          # today's row is partial


def coinmetrics() -> pd.DataFrame:
    out, url = [], (f"{CM}?assets={','.join(CM_ASSETS)}&metrics={','.join(CM_METRICS)}&frequency=1d"
                    f"&start_time=2021-01-01&page_size=10000&ignore_unsupported_errors=true")
    while url:
        doc = _get(url)
        out += doc.get("data", [])
        url = doc.get("next_page_url")
    d = pd.DataFrame(out)
    d["time"] = pd.to_datetime(d["time"], utc=True)
    for m in CM_METRICS:
        if m in d:
            d[m] = pd.to_numeric(d[m], errors="coerce")
    return d.rename(columns={"time": "date"})


def flows() -> pd.DataFrame:
    """BTC / ETH exchange flows. History is restated when exchange addresses are relabelled, so only the dated
    snapshots (one per run) are point-in-time; never backtest on the latest file alone."""
    out, url = [], (f"{CM}?assets=btc,eth&metrics=FlowInExNtv,FlowOutExNtv,SplyExNtv&frequency=1d"
                    f"&start_time=2021-01-01&page_size=10000")
    while url:
        doc = _get(url)
        out += doc.get("data", [])
        url = doc.get("next_page_url")
    d = pd.DataFrame(out)
    d["time"] = pd.to_datetime(d["time"], utc=True)
    for m in ("FlowInExNtv", "FlowOutExNtv", "SplyExNtv"):
        d[m] = pd.to_numeric(d[m], errors="coerce")
    return d.rename(columns={"time": "date"})


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    man = {"fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": {}}
    for name, fn in (("stablecoins", stablecoins), ("coinmetrics_activity", coinmetrics), ("coinmetrics_flows", flows)):
        d = fn()
        for p in (OUT / f"{name}.feather", OUT / "snapshots" / f"{name}_{stamp}.feather"):
            p.parent.mkdir(exist_ok=True)
            d.to_feather(p)
        man["files"][name] = {"rows": len(d), "first": str(d.date.min().date()), "last": str(d.date.max().date()),
                              "sha256": hashlib.sha256((OUT / f"{name}.feather").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
