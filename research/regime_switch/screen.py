"""084 market-wide regime switch screen (research/regime_switch/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.regime_switch.screen
"""
from __future__ import annotations

import datetime as dt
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

from research.kraken_hold import f15h  # noqa: E402,F401  (f15 books; BTC bars to 2026-12-06 for the BEAR days)
from research.kraken_hold import opt3 as P  # noqa: E402  (HE2 books, 2022 / walk-forward readouts)
from research.kraken_maker import m1 as M1  # noqa: E402

EXT = STRAT.parent / "data" / "external"
D84 = EXT / "daily_084"
OUT = HERE / "out"
FEATS = ("H1_spx", "H2_vix", "H3_dxy", "H4_funding", "H5_stablecoins", "H6_fng")
PERPS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")


def _yahoo(k: str) -> pd.Series:
    r = json.loads((D84 / f"{k}.json").read_text())["chart"]["result"][0]
    s = pd.Series(r["indicators"]["quote"][0]["close"], index=[dt.datetime.utcfromtimestamp(x).date() for x in r["timestamp"]])
    return s.dropna().astype(float).groupby(level=0).last().sort_index()


def _funding() -> pd.Series:
    rows = []
    for p in PERPS:
        for f in sorted((EXT / "um_funding" / f"{p}USDT").glob("*.zip")):
            with zipfile.ZipFile(f) as z:
                txt = z.read(z.namelist()[0]).decode()
            d = pd.read_csv(io.StringIO(txt), header=None, names=["t", "h", "r"], skiprows=0 if txt[:1].isdigit() else 1)
            rows.append(d)
    d = pd.concat(rows)
    return pd.Series(d.r.astype(float).to_numpy(), index=pd.to_datetime(d.t.astype("int64"), unit="ms", utc=True)).sort_index()


def hostile(days) -> pd.DataFrame:
    """per UTC day D: each feature from data strictly before D"""
    spx, vix, dxy = _yahoo("spx"), _yahoo("vix"), _yahoo("dxy")
    spx_ma = spx.rolling(200).mean()
    fund = _funding()
    st = json.loads((D84 / "stablecoins.json").read_text())
    sc = pd.Series([x["totalCirculatingUSD"].get("peggedUSD", np.nan) for x in st],
                   index=[dt.datetime.utcfromtimestamp(int(x["date"])).date() for x in st]).sort_index()
    fg = json.loads((D84 / "fng.json").read_text())["data"]
    fng = pd.Series([float(x["value"]) for x in fg], index=[dt.datetime.utcfromtimestamp(int(x["timestamp"])).date() for x in fg]).sort_index()
    out = []
    for D in days:
        r = {"day": D}
        i = spx.index.searchsorted(D) - 1
        r["H1_spx"] = bool(spx.iloc[i] < spx_ma.iloc[i]) if i >= 199 else None
        i = vix.index.searchsorted(D) - 1
        r["H2_vix"] = bool(vix.iloc[i - 9: i + 1].mean() > 25) if i >= 9 else None
        i = dxy.index.searchsorted(D) - 1
        r["H3_dxy"] = bool(dxy.iloc[i] / dxy.iloc[i - 63] - 1 > 0.03) if i >= 63 else None
        t = pd.Timestamp(D, tz="UTC")
        w = fund[(fund.index >= t - pd.Timedelta(days=7)) & (fund.index < t)]
        r["H4_funding"] = bool(w.mean() < 0) if len(w) >= 12 * 3 * 5 else None      # >= ~5 days of the 12 perps' 8-hour rates
        a, b = sc.get(D - dt.timedelta(days=1)), sc.get(D - dt.timedelta(days=31))
        r["H5_stablecoins"] = bool(a / b - 1 < 0) if a and b else None
        w = fng[(fng.index >= D - dt.timedelta(days=7)) & (fng.index < D)]
        r["H6_fng"] = bool(w.mean() < 25) if len(w) >= 5 else None
        out.append(r)
    return pd.DataFrame(out).set_index("day")


def _books(s: int) -> dict:
    return {"y2022": M1.trades(f"HE2y22m_s{s}"), "wf": M1.trades(f"HE21m_s{s}"), "f15": M1.trades(f"HE2_f15m_s{s}")}


def _scaled(t: pd.DataFrame, m: pd.Series) -> pd.DataFrame:
    x = np.where(m.to_numpy(bool), 0.25, 1.0)
    return t.assign(profit_abs=t.profit_abs * x, stake_amount=t.stake_amount * x)


def _f15_total(t: pd.DataFrame) -> float:
    return round(100 * float(P.net(t).net.sum()) / P.GC.WALLET, 2)


def _est(b: dict, mask: dict) -> dict:
    y = P._y22(_scaled(b["y2022"], mask["y2022"]))
    wf = P._pct(_scaled(b["wf"], mask["wf"]))
    return {"y2022": y["y2022"], "dd2022": y["chained_dd"], "early": wf["early"], "late": wf["late"],
            "f15_total": _f15_total(_scaled(b["f15"], mask["f15"]))}


def main() -> int:
    import _crash_hold as CH

    bear = CH.bear_sets()["sma200"]
    books = {s: _books(s) for s in (1, 2)}
    days = sorted({d for s in (1, 2) for t in books[s].values() for d in t.open_date.dt.date})
    H = hostile(days)
    OUT.mkdir(exist_ok=True)
    doc = {"coverage_missing": {f: int(H[f].isna().sum()) for f in FEATS}, "hostile_share_of_bear_entry_days": {}, "seeds": {},
           "s25_calibration": {}}
    per = lambda t, k: (t.era if k == "wf" else pd.Series(k, index=t.index))
    for f in FEATS:
        sh = {}
        for k, t in books[1].items():
            d = t.open_date.dt.date
            bd = d[d.isin(bear)]
            for p in sorted(set(per(t, k))):
                dd = pd.Index(bd[per(t, k)[bd.index] == p].unique())
                sh[p] = round(float(H.loc[dd, f].astype(float).mean()), 3) if len(dd) else None
        doc["hostile_share_of_bear_entry_days"][f] = sh
    act = json.loads((STRAT / "research/kraken_hold/out_opt3/verdict.json").read_text())["rows"]["S25"]
    actf = json.loads((STRAT / "research/kraken_hold/out_f15/verdict.json").read_text())["books"]
    for s in (1, 2):
        b = books[s]
        isbear = {k: t.open_date.dt.date.isin(bear) for k, t in b.items()}
        s25 = _est(b, isbear)
        doc["s25_calibration"][s] = {"estimate": s25, "actual": {"y2022": act["y2022"][str(s)]["y2022"],
                                                                 "dd2022": act["y2022"][str(s)]["chained_dd"],
                                                                 **act["walk_forward"][str(s)],
                                                                 "f15_total": actf[f"HE2S25_f15m_s{s}"]["total_pct"]}}
        rows = {}
        for f in FEATS:
            hz = {k: t.open_date.dt.date.map(lambda d, f=f: H.at[d, f]) for k, t in b.items()}
            # a missing feature value counts as HOSTILE (keeps S25's sizing: the conservative default)
            mask = {k: isbear[k] & hz[k].map(lambda v: v is None or v is True or (isinstance(v, float) and np.isnan(v))).astype(bool)
                    for k in b}
            e = _est(b, mask)
            r = {"estimate": e, "a_risk": e["y2022"] >= -15 and e["dd2022"] <= 25,
                 "b_late": e["late"] >= s25["late"] + 1.0, "c_early": e["early"] >= s25["early"] - 0.25,
                 "d_f15": e["f15_total"] >= s25["f15_total"] - 0.25,
                 "full_size_bear_entries": {k: int((isbear[k] & ~mask[k]).sum()) for k in b}}
            r["PASS"] = bool(r["a_risk"] and r["b_late"] and r["c_early"] and r["d_f15"])
            rows[f] = r
        doc["seeds"][s] = rows
    doc["PASS"] = [f for f in FEATS if all(doc["seeds"][s][f]["PASS"] for s in (1, 2))]
    (OUT / "screen.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("missing", doc["coverage_missing"])
    print("hostile share of BEAR entry days", json.dumps(doc["hostile_share_of_bear_entry_days"]))
    for s in (1, 2):
        print("S25 calibration", s, doc["s25_calibration"][s])
        for f, r in doc["seeds"][s].items():
            print(s, f, r["estimate"], "risk", r["a_risk"], "late", r["b_late"], "early", r["c_early"], "f15", r["d_f15"], "PASS", r["PASS"])
    print("PASS (both seeds):", doc["PASS"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
