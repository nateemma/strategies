"""073 T010 + T023 (research R7 e): the Kraken-listed subset of the 070 candidates and 070 stage 1 on Kraken volume.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.universe fetch     # T010 range-read members
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.universe convert   # -> kraken_universe feathers
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.universe stage1    # T023 -> universe_stage1.json

* Subset: candidates (research/pair_universe/candidates.json, 199 binance.us USDT pairs) with a <KR>USD_15.csv member in
  Kraken's official OHLCVT archive (Kraken names: BTC=XBT, DOGE=XDG). Members are range-read (remote_zip.py) into
  user_data/data/external/kraken/universe15/; the archive itself is never stored. Data ends 2026-09-30 (archive).
* Feathers: user_data/data/kraken_universe/<SYM>_USD-15m.feather, missing intervals filled as zero-volume bars at the
  previous close (as convert.py / freqtrade's binance.us fill), + manifest.json.
* Stage 1: research/pair_universe/stage1.py's rule UNCHANGED (amendment 1: at each w_free_b150w fold start, the top 20 by
  trailing-90-day median daily quote volume among pairs with >= 365 days of history; absolute floors reported only),
  run on Kraken USD volume. Compared with the binance.us stage1.json per fold.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parents[1] / "user_data" / "data"
SRC = DATA / "external" / "kraken" / "universe15"
OUT = DATA / "kraken_universe"
CANDIDATES = STRAT / "research" / "pair_universe" / "candidates.json"
KRAKEN_NAME = {"BTC": "XBT", "DOGE": "XDG"}


def _member(sym: str) -> str:
    return f"{KRAKEN_NAME.get(sym, sym)}USD_15.csv"


def _zip():
    from research.venue_kraken.remote_zip import RangeFile

    f = RangeFile()
    return f, zipfile.ZipFile(io.BufferedReader(f, 1 << 20))


def subset() -> list[str]:
    _, z = _zip()
    names = set(z.namelist())
    return sorted(s for s in (p.split("/")[0] for p in json.loads(CANDIDATES.read_text())) if _member(s) in names)


def fetch() -> int:
    f, z = _zip()
    names = set(z.namelist())
    syms = sorted(s for s in (p.split("/")[0] for p in json.loads(CANDIDATES.read_text())) if _member(s) in names)
    SRC.mkdir(parents=True, exist_ok=True)
    for s in syms:
        p = SRC / _member(s)
        if p.exists() and p.stat().st_size == z.getinfo(_member(s)).file_size:
            continue
        p.write_bytes(z.read(_member(s)))                # CRC32 checked by zipfile
        print(s, z.getinfo(_member(s)).file_size, f"{f.got / 1e6:.0f} MB so far", flush=True)
    (SRC / "subset.json").write_text(json.dumps(syms) + "\n")
    print(f"{len(syms)} members; downloaded {f.got / 1e6:.1f} MB of {f.total / 1e9:.2f} GB", flush=True)
    return 0


def convert() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    for s in json.loads((SRC / "subset.json").read_text()):
        t = pd.read_csv(SRC / _member(s), header=None, names=["ts", "open", "high", "low", "close", "volume", "trades"])
        t["date"] = pd.to_datetime(t.ts, unit="s", utc=True)
        t = t.drop_duplicates("date").set_index("date").sort_index()
        present = t.index
        t = t.reindex(pd.date_range(t.index[0], t.index[-1], freq="15min", tz="UTC"))
        t["close"] = t["close"].ffill()
        for c in ("open", "high", "low"):
            t[c] = t[c].fillna(t["close"])
        t["volume"] = t["volume"].fillna(0.0)
        t = t.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        p = OUT / f"{s}_USD-15m.feather"
        t.to_feather(p)
        man[s] = {"bars": int(len(t)), "filled": int(len(t) - len(present)), "first": str(t.date.min()),
                  "last": str(t.date.max()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"{len(man)} feathers -> {OUT}")
    return 0


class _Alias:
    """stage1.stats reads DATA / '<SYM>_USDT-15m.feather'; serve the Kraken '<SYM>_USD-15m.feather' instead."""

    def __truediv__(self, name: str) -> Path:
        return OUT / name.replace("_USDT-15m", "_USD-15m")


def stage1() -> int:
    import research.pair_universe.stage1 as S1
    from research.wfilter.scores import plan_folds

    S1.DATA = _Alias()
    folds = plan_folds("w_free_b150w")
    starts = [f["test_start"] for f in folds]
    syms = sorted(json.loads((SRC / "subset.json").read_text()))
    per = {s: S1.stats(s, starts) for s in syms}
    bus = json.loads((STRAT / "research" / "pair_universe" / "stage1.json").read_text())["folds"]
    doc = {"rule": "research/pair_universe/stage1.py amendment 1 (top 20 by trailing-90-day median daily quote volume, "
                   ">= 365 days history), unchanged; Kraken USD volume", "kraken_subset": len(syms),
           "archive_end": "2026-09-30", "folds": {}}
    for f, s in zip(folds, map(str, starts)):
        hist = [k for k in syms if per[k][s].get("median_daily_quote_volume") is not None]
        el = sorted(sorted(hist, key=lambda k: -per[k][s]["median_daily_quote_volume"])[:S1.TOP_N])
        b = bus.get(f["fold_id"], {}).get("eligible", [])
        doc["folds"][f["fold_id"]] = {
            "test_start": s, "eligible_n": len(el), "eligible": el, "new_eligible": [k for k in el if k not in S1.CURRENT],
            "current_in_top": sorted(k for k in S1.CURRENT if k in el), "binanceus_eligible": b,
            "overlap_with_binanceus": sorted(set(el) & set(b)),
            "median_daily_qv_20th": min((per[k][s]["median_daily_quote_volume"] for k in el), default=None)}
        print(f"{f['fold_id']} {s[:10]}: {len(el)} eligible, current in top 20: {len(doc['folds'][f['fold_id']]['current_in_top'])}/10, "
              f"overlap with binance.us top 20: {len(doc['folds'][f['fold_id']]['overlap_with_binanceus'])}", flush=True)
    doc["per_pair"] = per
    (HERE / "universe_stage1.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    sys.exit({"fetch": fetch, "convert": convert, "stage1": stage1}[sys.argv[1]]())
