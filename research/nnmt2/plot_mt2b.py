"""041 follow-up: freqtrade plot of NNMT2_LR_RI_TBA_BT (MT2B) on one fold's test window, from the committed tables
(no model load, no MLX): candles + cs_nnmt2b's trades; subplots = the sizer score vs the fold threshold, the
signal head (p_buy / p_sell), the binary trading head p(trade), and the vx48 / vx192 move heads.

Writes user_data/plot/mt2b_<fold>_<pair>.html.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.plot_mt2b --fold f08 --pair SOL/USDT [--days 14]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
USER = STRAT.parent

PLOT_CONFIG = {
    "main_plot": {},
    "subplots": {
        "sizer score (cs_nnmt2b)": {"score": {"color": "black"}, "threshold": {"color": "red"}},
        "signal head": {"p_signal_buy": {"color": "green"}, "p_signal_sell": {"color": "crimson"}},
        "trading head": {"p_trade": {"color": "royalblue"}},
        "vx heads": {"p_vx48_move": {"color": "orange"}, "p_vx192_move": {"color": "purple"}},
    },
}


def main(argv=None) -> int:
    from freqtrade.configuration import TimeRange
    from freqtrade.data.btanalysis import load_backtest_data
    from freqtrade.data.history import load_pair_history
    from freqtrade.plot.plotting import generate_candlestick_graph, store_plot_file

    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="f08")
    ap.add_argument("--pair", default="SOL/USDT")
    ap.add_argument("--days", type=int, default=None, help="first N days of the test window (default: all)")
    a = ap.parse_args(argv)

    rec = json.loads((STRAT / "regime" / "arms" / f"cs_nnmt2b_{a.fold}_{a.fold.upper()}.json").read_text())
    start, end = rec["timerange"].split("-")
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = t0 + pd.Timedelta(days=a.days) if a.days else pd.Timestamp(end, tz="UTC")
    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_cs_nnmt2b.json").read_text())
    thr = float(plan["thresholds"][a.fold])

    ohlcv = load_pair_history(pair=a.pair, timeframe="15m", datadir=USER / "data" / "binanceus",
                              timerange=TimeRange.parse_timerange(rec["timerange"]))
    sig = pd.read_parquet(STRAT / "research" / "nnnc_framework" / "signals" / f"MT2B_{a.fold}.parquet")
    if a.pair not in set(sig["pair"]):
        raise SystemExit(f"{a.pair} not in MT2B's pairs: {sorted(set(sig['pair']))}")
    sig = sig[sig["pair"] == a.pair].assign(date=lambda d: pd.to_datetime(d["date"], utc=True))
    sig = sig.rename(columns={"p_trading_trade": "p_trade"})
    sig["score"] = 0.5 * (sig["p_signal_buy"] - sig["p_signal_sell"] + 1.0)   # the sizer readout (signals.py)
    cols = ["date", "score", "p_signal_buy", "p_signal_sell", "p_trade", "p_vx48_move", "p_vx192_move"]
    df = ohlcv.merge(sig[cols], on="date", how="left")
    df["threshold"] = thr
    df = df[(df["date"] >= t0) & (df["date"] < t1)].reset_index(drop=True)

    trades = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
    trades = trades[(trades["pair"] == a.pair) & (trades["open_date"] >= t0) & (trades["open_date"] < t1)]

    fig = generate_candlestick_graph(a.pair, df, trades, plot_config=PLOT_CONFIG)
    fig.update_layout(title=f"MT2B {a.fold} {a.pair}: cs_nnmt2b trades, threshold {thr} "
                            f"(stake 1.333x where score >= threshold at entry, else 0.667x)")
    name = f"mt2b_{a.fold}_{a.pair.replace('/', '_')}.html"
    store_plot_file(fig, name, USER / "plot")
    print(USER / "plot" / name, f"rows {len(df)}, trades {len(trades)}, score rows {int(df['score'].notna().sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
