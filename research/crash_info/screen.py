"""083 crash-hold information screen (research/crash_info/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.crash_info.screen
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_hold import opt1 as O  # noqa: E402
from research.kraken_maker import m1 as M1  # noqa: E402

EXT = STRAT.parent / "data" / "external"
OUT = HERE / "out"
FEATS = ("F1_funding", "F2_oi_24h", "F3_taker_buy", "F4_premium", "F5_toptrader_24h")
RNG = np.random.default_rng(83)


def _zips(d: Path):
    for f in sorted(d.glob("*.zip")):
        with zipfile.ZipFile(f) as z:
            yield z.read(z.namelist()[0]).decode()


def _csv(txt: str, names: list[str]) -> pd.DataFrame:
    """positional columns; a header row (any file may or may not have one) is skipped"""
    skip = 0 if txt[:1].isdigit() else 1
    return pd.read_csv(io.StringIO(txt), header=None, names=names, skiprows=skip)


@cache
def funding(sym: str) -> pd.Series:
    d = pd.concat([_csv(t, ["calc_time", "funding_interval_hours", "last_funding_rate"]) for t in _zips(EXT / "um_funding" / sym)])
    s = pd.Series(d.last_funding_rate.astype(float).to_numpy(), index=pd.to_datetime(d.calc_time.astype("int64"), unit="ms", utc=True))
    return s.sort_index()


@cache
def metrics(sym: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(io.StringIO(t)) for t in _zips(EXT / "um_metrics" / sym)])
    d.index = pd.to_datetime(d.create_time, utc=True)
    return d[["sum_open_interest", "sum_toptrader_long_short_ratio"]].astype(float).sort_index()


@cache
def premium(sym: str) -> pd.Series:
    cols = ["open_time", "open", "high", "low", "close", "v", "close_time", "qv", "n", "tb", "tq", "ig"]
    d = pd.concat([_csv(t, cols) for t in _zips(EXT / "um_premium" / sym)])
    s = pd.Series(d["close"].astype(float).to_numpy(), index=pd.to_datetime(d.open_time.astype("int64"), unit="ms", utc=True))
    return s[~s.index.duplicated()].sort_index()


@cache
def us_spot(sym: str) -> pd.DataFrame:
    rows = []
    for line in (EXT / "us_spot" / sym / "klines.jsonl").read_text().splitlines():
        if line.strip():
            rows += json.loads(line)
    d = pd.DataFrame(rows).iloc[:, [0, 7, 10]]
    d.columns = ["t", "qv", "tq"]
    d.index = pd.to_datetime(d.t.astype("int64"), unit="ms", utc=True)
    d = d[~d.index.duplicated()].sort_index()
    return d[["qv", "tq"]].astype(float)


def _asof(s, when: pd.Timestamp):
    i = s.index.searchsorted(when, side="right") - 1
    return None if i < 0 else (s.iloc[i], s.index[i])


def features(pair: str, opened: pd.Timestamp) -> dict:
    sym = pair.split("/")[0] + "USDT"
    sig = opened.floor("15min") - pd.Timedelta(minutes=15)
    f = dict.fromkeys(FEATS)
    try:
        r = _asof(funding(sym), opened)
        f["F1_funding"] = None if r is None or opened - r[1] > pd.Timedelta(hours=9) else r[0]
    except (FileNotFoundError, ValueError):
        pass
    try:
        m = metrics(sym)
        i = m.index.searchsorted(opened, side="right") - 1
        j = m.index.searchsorted(m.index[i] - pd.Timedelta(hours=24), side="right") - 1 if i >= 0 else -1
        if i >= 0 and j >= 0 and opened - m.index[i] <= pd.Timedelta(minutes=30) \
                and (m.index[i] - m.index[j]) >= pd.Timedelta(hours=23):
            f["F2_oi_24h"] = m.sum_open_interest.iloc[i] / m.sum_open_interest.iloc[j] - 1
            f["F5_toptrader_24h"] = m.sum_toptrader_long_short_ratio.iloc[i] - m.sum_toptrader_long_short_ratio.iloc[j]
    except (FileNotFoundError, ValueError):
        pass
    try:
        u = us_spot(sym)
        w = u.loc[sig - pd.Timedelta(minutes=45): sig]
        if len(w) == 4 and w.qv.sum() > 0:
            f["F3_taker_buy"] = w.tq.sum() / w.qv.sum()
    except (FileNotFoundError, ValueError):
        pass
    try:
        p = premium(sym)
        f["F4_premium"] = float(p.loc[sig]) if sig in p.index else None
    except (FileNotFoundError, ValueError):
        pass
    return f


def units(s: int) -> pd.DataFrame:
    out = []
    for hb, eb, period in ((f"HE21m_s{s}", f"E2_1m_s{s}", None), (f"HE2y22m_s{s}", f"E2y22m_s{s}", "y2022")):
        h, e = M1.trades(hb), M1.trades(eb)
        held = O._held(hb, h)
        nh, ne = O.net(hb, h), O.net("E2y22m_s1", e)          # both maker books
        h = h.assign(v=nh.net / nh.stake)[held]
        e = e.assign(v=ne.net / ne.stake)
        m = h.merge(e[["pair", "open_date", "v"]], on=["pair", "open_date"], suffixes=("_h", "_e"))
        m["value"] = m.v_h - m.v_e
        m["period"] = period or m.era
        out.append(m[["pair", "open_date", "period", "value"]])
    u = pd.concat(out, ignore_index=True)
    fx = pd.DataFrame([features(p, o) for p, o in zip(u.pair, u.open_date)], index=u.index)
    return pd.concat([u, fx], axis=1)


def _rho(x, y) -> float:
    return float(spearmanr(x, y).correlation) if len(x) > 2 else float("nan")


def screen(u: pd.DataFrame) -> dict:
    res = {}
    for f in FEATS:
        d = u.dropna(subset=[f])
        g = {p: d[d.period == p] for p in ("early", "late", "y2022")}
        if min(len(x) for x in g.values()) < 30:
            res[f] = {"n": {p: len(x) for p, x in g.items()}, "PASS": False, "note": "coverage"}
            continue
        rho = {p: _rho(x[f], x.value) for p, x in g.items()}
        sign = np.sign(rho["early"])
        cuts = np.quantile(g["early"][f], [1 / 3, 2 / 3])
        terc = {p: np.digitize(x[f], cuts) for p, x in g.items()}
        tm = {p: {int(k): {"n": int((terc[p] == k).sum()), "mean": round(float(x.value[terc[p] == k].mean()), 4),
                           "sum": round(float(x.value[terc[p] == k].sum()), 3)} for k in range(3)} for p, x in g.items()}
        worst = min(range(3), key=lambda k: tm["early"][k]["mean"])
        lv = g["late"]
        null = np.array([_rho(RNG.permutation(lv[f].to_numpy()), lv.value) for _ in range(2000)])
        p_late = float(((null * sign) >= rho["late"] * sign).mean())
        ok = (abs(rho["early"]) >= 0.10 and np.sign(rho["late"]) == sign and abs(rho["late"]) >= 0.10 and p_late < 0.05
              and tm["late"][worst]["sum"] < 0 and np.sign(rho["y2022"]) == sign and tm["y2022"][worst]["sum"] < 0)
        res[f] = {"n": {p: len(x) for p, x in g.items()}, "rho": {p: round(r, 4) for p, r in rho.items()},
                  "sign": int(sign), "tercile_cuts": [float(c) for c in cuts], "worst_tercile": worst, "terciles": tm,
                  "p_late": round(p_late, 4), "PASS": bool(ok)}
    return res


def main() -> int:
    OUT.mkdir(exist_ok=True)
    doc = {"overall_value_of_holding": {}, "seeds": {}}
    for s in (1, 2):
        u = units(s)
        u.to_csv(OUT / f"units_s{s}.csv", index=False)
        doc["overall_value_of_holding"][s] = {p: {"n": int((u.period == p).sum()), "mean": round(float(u.value[u.period == p].mean()), 4)}
                                              for p in ("early", "late", "y2022")}
        doc["seeds"][s] = screen(u)
    doc["PASS_seed1"] = [f for f, r in doc["seeds"][1].items() if r["PASS"]]
    doc["PASS_seed2"] = [f for f, r in doc["seeds"][2].items() if r["PASS"]]
    (OUT / "screen.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    print(json.dumps(doc["overall_value_of_holding"]))
    for s in (1, 2):
        for f, r in doc["seeds"][s].items():
            print(s, f, r["n"], r.get("rho"), "worst", r.get("worst_tercile"), "p_late", r.get("p_late"), "PASS", r["PASS"])
    print("PASS seed 1:", doc["PASS_seed1"], " seed 2:", doc["PASS_seed2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
