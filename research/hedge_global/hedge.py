"""093 BTC-perpetual hedge on the Binance global HE2+S25 book (research/hedge_global/preregistration.json).
Estimate only: 085's trades and readout unchanged, plus a short BTCUSDT perpetual of h x stake held over each
BEAR-day entry's life. PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.hedge_global.hedge
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.venue_global import readout as R  # noqa: E402  (sets the venue's crash / BEAR files, registers books)

DATA = STRAT.parent / "data"
TAKER = 0.0005
ARMS = {"H50": (0.5, True), "H100": (1.0, True), "H100_all": (1.0, False)}
FUND_END = pd.Timestamp("2026-12-01", tz="UTC")       # first month without a published funding file


def _btc() -> pd.Series:
    d = pd.read_feather(DATA / "binance_global_priced" / "BTC_USDT-1m.feather")
    return d.set_index(pd.to_datetime(d["date"], utc=True))["close"].sort_index()


def _funding() -> pd.Series:
    parts = []
    for z in sorted((DATA / "external" / "um_funding" / "BTCUSDT").glob("*.zip")):
        with zipfile.ZipFile(z) as f:
            parts.append(pd.read_csv(io.BytesIO(f.read(f.namelist()[0]))))
    d = pd.concat(parts)
    return pd.Series(d.last_funding_rate.to_numpy(float), index=pd.to_datetime(d.calc_time, unit="ms", utc=True)).sort_index()


def hedge_pnl(t: pd.DataFrame, h: float, bear_only: bool, btc: pd.Series, fund: pd.Series, bear: set) -> tuple[pd.Series, dict]:
    o, c = t.open_date.dt.floor("1min"), t.close_date.dt.floor("1min")
    on = t.open_date.dt.date.isin(bear) if bear_only else pd.Series(True, index=t.index)
    p0 = btc.reindex(o).to_numpy()
    p1 = btc.reindex(c).to_numpy()
    p0 = np.where(np.isnan(p0), btc.asof(o).to_numpy() if len(o) else p0, p0)
    p1 = np.where(np.isnan(p1), btc.asof(c).to_numpy() if len(c) else p1, p1)
    cf = fund.cumsum()
    f = np.array([float(cf.asof(b)) - float(cf.asof(a)) if b > fund.index[0] else 0.0
                  for a, b in zip(t.open_date, t.close_date)])
    f = np.nan_to_num(f)
    notional = h * t.stake_amount.astype(float).to_numpy() * on.to_numpy()
    pnl = notional * ((1 - p1 / p0) + f - 2 * TAKER)
    unfunded_h = float(((t.close_date.clip(lower=FUND_END) - t.open_date.clip(lower=FUND_END)).dt.total_seconds()
                        .clip(lower=0) / 3600 * on).sum())
    info = {"hedged_trades": int(on.sum()), "hedge_pnl_usd": round(float(pnl.sum()), 2),
            "price_part_usd": round(float((notional * (1 - p1 / p0)).sum()), 2),
            "funding_part_usd": round(float((notional * f).sum()), 2), "fees_usd": round(float((notional * 2 * TAKER).sum()), 2),
            "hedge_hours_without_funding_data": round(unfunded_h, 1), "missing_prices": int(np.isnan(p0).sum() + np.isnan(p1).sum())}
    return pd.Series(np.nan_to_num(pnl), index=t.index), info


def main() -> int:
    import _crash_hold as CH

    bear = CH.bear_sets()["sma200"]
    btc, fund = _btc(), _funding()
    doc = {"basis": "085 readout (Binance global, 0.10 %/side, 1 bp spread, 10k wallet) + hedge P&L on each trade's net",
           "seeds": {}}
    for s in R.B.SEEDS:
        rows = {"book": {}, **{a: {} for a in ARMS}}
        for period in R.B.PERIODS:
            t = R.M1.trades(R.B.rid("he2s25", period, s))
            n = R.net_global(t, True)
            rows["book"][period] = R._metrics(t, n, period)
            for a, (h, bo) in ARMS.items():
                hp, info = hedge_pnl(t, h, bo, btc, fund, bear)
                rows[a][period] = {**R._metrics(t, n + hp, period), "hedge": info}
        for a in ("H50", "H100"):
            b, x = rows["book"], rows[a]
            rows[a]["conditions"] = {
                "a_2022": x["y22"]["y2022"] > b["y22"]["y2022"] and x["y22"]["dd2022"] <= b["y22"]["dd2022"],
                "b_early": x["wf"]["early"] >= b["wf"]["early"] - 0.25, "c_late": x["wf"]["late"] >= b["wf"]["late"] - 0.25}
            rows[a]["KEPT_screen"] = all(rows[a]["conditions"].values())
        doc["seeds"][s] = rows
    doc["KEPT_screen"] = [a for a in ("H50", "H100") if all(doc["seeds"][s][a]["KEPT_screen"] for s in R.B.SEEDS)]
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "hedge.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for s, rows in doc["seeds"].items():
        for a, r in rows.items():
            print(s, a, {p: {k: v for k, v in r[p].items() if k in ("early", "late", "y2022", "dd2022", "f15_total")} for p in R.B.PERIODS},
                  r.get("KEPT_screen", ""))
    print("KEPT_screen (both seeds):", doc["KEPT_screen"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
