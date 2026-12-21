"""091 parity (specs/091-kraken-live-path, SC-001 / SC-002). Read-only on recorded data; writes out/parity.json.
  SC-001  crash flags from the producer on the recorded Kraken /USD forward bars (2026-09-01 on) vs the research rule
          (crash.flag_series) on the same bars: must agree on every bar. Also, descriptively, /USD flags vs the
          committed /USDT flags (research/kraken_crash/flags_A1.json) where both exist.
  SC-002  bear days from the BTC/USD daily file vs the research regime (_crash_hold.bear_sets, BTC/USDT 15-minute) on
          every day both define: >= 99 % agree and every disagreement within 0.5 % of the 200-day average.
"""
import json
import sys
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.kraken_crash import crash  # noqa: E402
from research.live_path.producers import SMA_DAYS, bear_days, crash_flags, live_bars  # noqa: E402

FWD = STRAT.parent / "data" / "external" / "kraken" / "fwd15"
DAILY = STRAT.parent / "data" / "kraken_live" / "BTC_USD-1d.feather"
OUT = Path(__file__).resolve().parent / "out"


def _fwd(sym: str) -> pd.Series:
    d = pd.read_feather(FWD / f"{sym}USD_15.feather")
    d = live_bars(d.set_index(pd.to_datetime(d["date"], utc=True)))
    return d["close"]


def sc001() -> dict:
    cl = {s: _fwd(s) for s in crash.TRADED}
    got = crash_flags(cl)
    orig = crash._close
    try:
        crash._close = lambda s: cl[s]
        ref = crash.flag_series(crash.DEFS["A1"])
    finally:
        crash._close = orig
    same = bool(got.equals(ref))
    committed = pd.DatetimeIndex(pd.to_datetime(json.loads((STRAT / "research" / "kraken_crash" / "flags_A1.json")
                                                           .read_text())["flagged"], utc=True))
    lo, hi = got.index.min() + pd.Timedelta(hours=4), pd.Timestamp("2026-09-30 23:45", tz="UTC")
    w = got[(got.index >= lo) & (got.index <= hi)]
    usdt = w.index.isin(committed)
    return {"bars": int(len(got)), "from": str(got.index.min()), "to": str(got.index.max()),
            "flagged_bars": int(got.sum()), "producer_equals_research_rule": same,
            "usd_vs_committed_usdt_overlap": {"bars": int(len(w)), "flag_usd": int(w.sum()), "flag_usdt": int(usdt.sum()),
                                              "disagree": int((w.to_numpy() != usdt).sum()),
                                              "disagree_bars": [str(t) for t in w.index[w.to_numpy() != usdt]][:40]}}


def sc002() -> dict:
    import _crash_hold as ch
    d = pd.read_feather(DAILY)
    daily = d.set_index(pd.to_datetime(d["date"], utc=True))["close"]
    live = bear_days(daily)
    ref = ch.bear_sets()["sma200"]
    btc = pd.read_feather(ch.BTC)
    btc = btc.set_index(pd.to_datetime(btc["date"], utc=True))["close"].resample("1D").last().dropna()
    days_live = set((daily.index[SMA_DAYS:] + pd.Timedelta(days=1)).date)       # days with a full live average
    days_ref = set((btc.index[SMA_DAYS:] + pd.Timedelta(days=1)).date)
    common = sorted(days_live & days_ref)
    sma = daily.rolling(SMA_DAYS).mean()
    dis = []
    for day in common:
        if (day in live) != (day in ref):
            prev = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
            dis.append({"day": str(day), "live_bear": day in live, "research_bear": day in ref,
                        "gap_to_sma_pct": round(100 * (daily[prev] / sma[prev] - 1), 3)})
    agree = 1 - len(dis) / max(1, len(common))
    ok = agree >= 0.99 and all(abs(x["gap_to_sma_pct"]) <= 0.5 for x in dis)
    return {"common_days": len(common), "from": str(common[0]) if common else None,
            "to": str(common[-1]) if common else None, "agree_share": round(agree, 4), "disagreements": dis,
            "pass": ok, "live_bear_days_after_research_end": sum(1 for x in live if x > max(days_ref, default=x))}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    doc = {"SC-001": sc001(), "SC-002": sc002()}
    doc["SC-001"]["pass"] = doc["SC-001"]["producer_equals_research_rule"]
    (OUT / "parity.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: {kk: v for kk, v in d.items() if kk not in ("disagree_bars", "disagreements")}
                      for k, d in doc.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
