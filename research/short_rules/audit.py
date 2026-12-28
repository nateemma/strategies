"""117, after the verdict: the chosen rule rebuilt from raw candles without sr.py, then stressed. Reported, not judged.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_rules.audit
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
ERA = {"y22": ("2022-01-01", "2023-01-01", 1.0), "early": ("2023-01-01", "2024-12-21", ss.YEARS["early"]), "late": ("2024-12-21", "2026-09-07", ss.YEARS["late"]),
       "f15": ("2026-09-07", "2026-11-25", 1.0)}
C = {s: ss.candles(s)[0].assign(date=lambda d: pd.to_datetime(d.date, utc=True).dt.tz_localize(None)).set_index("date") for s in ss.SYMS}


def trades(shift: int = 0, delay: int = 0, tgt: float = .08, stp: float = .04, side: float = .0008, slip: float = .001, low: float = .1) -> pd.DataFrame:
    """shift: bars the four-hour clock is moved; delay: bars between signal and entry; side: cost per side"""
    rows = []
    for s, c in C.items():
        o, h, l, t = c.open.to_numpy(), c.high.to_numpy(), c.low.to_numpy(), c.index  # noqa: E741
        lc = np.log(c.close)
        height, fall = lc - lc.rolling(672).min(), lc.diff(96)
        at = np.arange(15 + shift, len(c) - 500, 16)                # signal bars
        rank = height.iloc[at].rolling(540, min_periods=360).rank(pct=True)
        sig = at[((rank <= low) & (fall.iloc[at] < 0)).to_numpy()]
        F = ss.funding(s)
        ft, fr = F.index.floor("1min"), F.to_numpy()
        free = 0
        for i in sig[sig > 9000]:
            e = i + 1 + delay
            if e < free or t[e] < pd.Timestamp("2022-01-01"):
                continue
            up, dn, x = o[e] * (1 + stp), o[e] * (1 - tgt), None
            hit_up, hit_dn = h[e:e + 480] >= up, l[e:e + 480] <= dn
            ku = int(hit_up.argmax()) if hit_up.any() else 999
            kd = int(hit_dn.argmax()) if hit_dn.any() else 999
            if ku <= kd and ku < 999:
                k, x, why = e + ku, max(up, o[e + ku]) * (1 + slip), "stop"
            elif kd < 999:
                k, x, why = e + kd, dn, "target"
            else:
                k, x, why = e + 480, o[e + 480], "time"
            m = (ft > t[e]) & (ft <= t[k])
            fund = sum(r * o[t.searchsorted(u, "right") - 1] for u, r in zip(ft[m], fr[m])) / o[e]
            rows.append((s, t[e], t[k], why, 1 - x / o[e] - side * (1 + x / o[e]) + fund, fund))
            free = k + 1
    return pd.DataFrame(rows, columns=["coin", "open", "close", "why", "y", "fund"])


def yr(d: pd.DataFrame) -> dict:
    return {e: round(9 * float(d.y[(d.open >= a) & (d.open < z)].sum()) / n, 2) for e, (a, z, n) in ERA.items()}


def main() -> None:
    b = trades()
    out: dict = {"rebuilt": yr(b), "sr": json.loads((OUT / "verdict.json").read_text())["late"]["yr_pct"]}
    out["clock_moved_hours"] = {h: yr(trades(shift=4 * h)) for h in (1, 2, 3)}
    out["entry_delayed_bars"] = {k: yr(trades(delay=k)) for k in (1, 4)}
    out["cost_per_side_bp"] = {k: yr(trades(side=k / 1e4)) for k in (15, 25)}
    out["stop_slip_1pct"] = yr(trades(slip=.01))
    out["nearby"] = {f"t{t}s{s}low{q}": yr(trades(tgt=t, stp=s, low=q)) for t, s, q in ((.06, .04, .1), (.10, .04, .1), (.08, .03, .1), (.08, .06, .1), (.08, .04, .05), (.08, .04, .2))}
    b["pct"] = 9 * b.y
    out["by_quarter"] = b.groupby(b.open.dt.to_period("Q").astype(str)).pct.sum().round(1).to_dict()
    out["by_reason"] = b.groupby("why").y.agg(["size", "mean"]).round(4).T.to_dict()
    out["funding_pct_yr"] = {e: round(9 * float(b.fund[(b.open >= a) & (b.open < z)].sum()) / n, 2) for e, (a, z, n) in ERA.items()}
    out["worst_trade_pct"], out["win_share"] = round(100 * b.y.min(), 1), round(float((b.y > 0).mean()), 3)
    for e, (a, z, _) in ERA.items():
        d = b[(b.open >= a) & (b.open < z)]
        eq = np.r_[0, d.sort_values("close").pct.cumsum()]
        m = d.groupby(d.close.dt.to_period("M")).pct.sum()
        w = d.sort_values("close").groupby(d.close.dt.normalize()).pct.sum()
        out[f"risk_{e}"] = {"drawdown_pts": round(float((np.maximum.accumulate(eq) - eq).max()), 1), "months_up": f"{int((m > 0).sum())} of {len(m)}",
                            "without_5_best_days": round(float(d.pct.sum() - w.nlargest(5).sum()), 1), "total": round(float(d.pct.sum()), 1)}
    k = pd.concat([pd.Series(1, b.open), pd.Series(-1, b.close)]).groupby(level=0).sum().sort_index().cumsum()
    out["most_open_at_once"] = int(k.max())
    btc = pd.read_feather(ss.D.OUT_DIR / "BTC_USDT-15m.feather")
    btc = pd.Series(btc.close.to_numpy(float), pd.to_datetime(btc.date, utc=True).dt.tz_localize(None)).resample("1W").last().pct_change()
    L = pd.concat([ss._long(1)]).set_index("close_date").net.resample("1W").sum() / 100
    W = b.set_index("close").pct.resample("1W").sum()
    out["weekly_corr"] = {"BTC": round(float(W.corr(btc)), 3), "long_book_seed1": round(float(W.corr(L)), 3)}
    T = pd.concat([ss._long(1).assign(pct=lambda d: d.net / 100)[["open_date", "close_date", "pct"]], b.rename(columns={"open": "open_date", "close": "close_date"})[["open_date", "close_date", "pct"]].query("open_date < '2026-09-07'")])
    for nm, d in (("long_alone", T.iloc[:len(ss._long(1))]), ("long_plus_short", T)):
        eq = np.r_[0, d.sort_values("close_date").pct.cumsum()]
        out[nm] = {"by_year": d.groupby(d.close_date.dt.year).pct.sum().round(1).to_dict(), "drawdown_pts": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}
    (OUT / "audit.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
