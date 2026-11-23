"""073 T022 (research R7 c/d): volume-based entry guards and the liquidity cap, Kraken vs binance.us (descriptive).

Frozen-model book arms already run on both venues (regime/arms/{bus,krk}_<book>_fNN_FNN.json + their result zips):
  * guard pass rates: each arm's `entry_condition_counts` (volume > 0 gate, rvol guard, all conditions), summed per half;
  * rvol guard counterfactual: the reference books run with entry_rvol_threshold = -1 (off); the share of their entry
    signal bars, and of all bars, with rvol > 2.0 (the old NNNC default, DataframePopulator's rvol =
    volume / ewm(volume, span 10)) is what the guard WOULD pass on each venue;
  * liquidity-cap binding share: an entry's first order cost >= 0.98 x quote_volume(signal bar) / QUOTE_VOLUME_HEADROOM_MULT
    (10; custom_stake_amount caps the stake there), signal bar = open_date - 15 min; also the median stake / cap.
Candles: user_data/data/binanceus (bus_) and kraken_priced (krk_). Halves: early f00-f07, late f08-f14.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.guards
"""
from __future__ import annotations

import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
ARMS = STRAT / "regime" / "arms"
RESULTS = ROOT / "user_data" / "backtest_results"
BOOKS = ("cs_aro", "cs_aro_all3k", "w_free_b150w", "cs_aro_50k", "cs_aro_all3k_50k")
VENUES = ("bus", "krk")
EARLY = {f"f{i:02d}" for i in range(8)}
HEADROOM, RVOL_OLD, BIND = 10.0, 2.0, 0.98
TF = pd.Timedelta(minutes=15)
# freqtrade takes the datadir only from --datadir (a config "datadir" is ignored); the krk_ arms' fold logs were
# verified to read kraken_priced when they ran (verdict_books.json datadir_verified), bus_ arms read binanceus.
DATADIR = {"bus": ROOT / "user_data" / "data" / "binanceus", "krk": ROOT / "user_data" / "data" / "kraken_priced"}


@lru_cache(maxsize=None)
def candles(datadir: str, pair: str) -> pd.DataFrame:
    d = pd.read_feather(Path(datadir) / f"{pair.replace('/', '_')}-15m.feather").set_index("date").sort_index()
    d["qv"] = d.volume * d.close
    d["rvol"] = d.volume / d.volume.ewm(span=10, adjust=False).mean()
    return d


def _result(arm: dict) -> tuple[list[dict], str]:
    z = zipfile.ZipFile(RESULTS / arm["result_file"])
    names = z.namelist()
    main = Path(arm["result_file"]).with_suffix(".json").name
    trades = list(json.loads(z.read(main))["strategy"].values())[0]["trades"]
    return trades, str(DATADIR[arm["tag"].split("_")[0]])


def book(venue: str, name: str) -> dict:
    out = {h: {"cond": {}, "trades": 0, "bind": 0, "ratio": [], "rvol_pass_entry": 0, "no_bar": 0}
           for h in ("early", "late")}
    for p in sorted(ARMS.glob(f"{venue}_{name}_f[0-9][0-9]_F[0-9][0-9].json")):
        arm = json.loads(p.read_text())
        h = "early" if p.name.split("_f")[-1][:2] in {f[1:] for f in EARLY} else "late"
        for k, v in (arm.get("entry_condition_counts") or {}).items():
            c = out[h]["cond"].setdefault(k, [0, 0])
            c[0] += v["pass"]
            c[1] += v["total"]
        trades, dd = _result(arm)
        for t in trades:
            sig = pd.Timestamp(t["open_date"]) - TF
            d = candles(dd, t["pair"])
            if sig not in d.index:
                out[h]["no_bar"] += 1
                continue
            bar = d.loc[sig]
            first = next(o for o in t["orders"] if o.get("ft_is_entry"))
            cap = bar.qv / HEADROOM
            out[h]["trades"] += 1
            out[h]["bind"] += int(cap > 0 and first["cost"] >= BIND * cap)
            out[h]["ratio"].append(first["cost"] / cap if cap > 0 else np.inf)
            out[h]["rvol_pass_entry"] += int(bar.rvol > RVOL_OLD)
    res = {}
    for h, o in out.items():
        n = max(o["trades"], 1)
        res[h] = {"trades": o["trades"], "no_signal_bar": o["no_bar"],
                  "cond_pass_share": {k: round(a / b, 4) if b else None for k, (a, b) in o["cond"].items()},
                  "cap_binding_share": round(o["bind"] / n, 4),
                  "median_stake_over_cap": round(float(np.median(o["ratio"])), 4) if o["ratio"] else None,
                  "rvol_gt2_share_of_entries": round(o["rvol_pass_entry"] / n, 4)}
    return res


def all_bars(datadir: str, pairs: list[str]) -> dict:
    """Share of ALL bars (common span of the 15 folds' tests) with volume > 0 and with rvol > 2.0, per pair."""
    out = {}
    for pr in pairs:
        d = candles(datadir, pr).loc["2023-01-01":"2026-09-07"]
        out[pr] = {"volume_gt0": round(float((d.volume > 0).mean()), 4), "rvol_gt2": round(float((d.rvol > RVOL_OLD).mean()), 4)}
    return out


def main() -> dict:
    doc = {"rule": __doc__.split("\n\n")[0], "books": {}}
    dds = {}
    for v in VENUES:
        for b in BOOKS:
            doc["books"].setdefault(b, {})[v] = book(v, b)
        arm = json.loads(next(ARMS.glob(f"{v}_cs_aro_f00_F00.json")).read_text())
        dds[v] = _result(arm)[1]
    pairs = sorted({p.name.split("-15m")[0].replace("_", "/") for p in Path(dds["krk"]).glob("*_USDT-15m.feather")}
                   & {p.name.split("-15m")[0].replace("_", "/") for p in Path(dds["bus"]).glob("*_USDT-15m.feather")})
    arm_pairs = sorted({t["pair"] for t in _result(json.loads(next(ARMS.glob("krk_cs_aro_f00_F00.json")).read_text()))[0]})
    use = [p for p in pairs if p in arm_pairs] or pairs
    doc["all_bars_2023_2026"] = {v: all_bars(dds[v], use) for v in VENUES}
    (HERE / "guards.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    return doc


if __name__ == "__main__":
    d = main()
    for b, vv in d["books"].items():
        for v, hh in vv.items():
            for h, r in hh.items():
                c = r["cond_pass_share"]
                print(f"{b:18} {v} {h:5} n={r['trades']:4} bind={r['cap_binding_share']:.3f} stake/cap={r['median_stake_over_cap']} "
                      f"rvol>2@entry={r['rvol_gt2_share_of_entries']:.3f} vol_gate={c.get('volume')} all={c.get('all')} nobar={r['no_signal_bar']}")
    for v, pp in d["all_bars_2023_2026"].items():
        print(v, "median over pairs: volume>0", np.median([x["volume_gt0"] for x in pp.values()]),
              "rvol>2", np.median([x["rvol_gt2"] for x in pp.values()]))
