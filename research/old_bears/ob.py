"""099 existing regime switches on earlier bear markets (research/old_bears/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.old_bears.ob build|feasibility|judge
"""
from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.kraken_hold import y22 as Y

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RID, CLS = "krk_w_free_old", "NNNC_W_FREE_OLD"
CFG = "user_data/strategies/config/config_wf_b150w_krk.json"
KRK_DIR = "user_data/data/kraken_priced"
BEARS = {"A": ("2018-03-11", "2019-04-02"), "B": ("2019-09-27", "2020-01-28"), "C": ("2020-02-27", "2020-04-29"),
         "D": ("2021-05-20", "2021-08-19"), "E": ("2021-12-14", "2023-01-13")}


def build() -> int:
    (Y.NNNC / f"{CLS}.py").write_text(
        f'"""{CLS}: the width book of the 2022 test on earlier quarters (research/old_bears/ob.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402\n\n\nclass {CLS}(NNNC_W_FREE_Y22):\n    pass\n")
    p = copy.deepcopy(Y._plan("w_free_y22_b150w"))
    f0, thr = p["folds"][0], p["thresholds"]["f00"]
    q = pd.date_range("2018-01-01", "2023-01-01", freq="QS")
    p["folds"] = [{**f0, "fold_id": f"f{i:02d}", "test_start": str(a.date()), "test_end": str(b.date()),
                   "test_timerange": f"{a:%Y%m%d}-{b:%Y%m%d}", "test_days": (b - a).days, "strategy_class": f"{CLS}_f{i:02d}",
                   "model_dir": f"user_data/strategies/saved_data/{CLS}_f{i:02d}", "arm_tag": f"{RID}_f{i:02d}",
                   "status": "planned"} for i, (a, b) in enumerate(zip(q[:-1], q[1:]))]
    p.update(run_id=RID, base_strategy=CLS, config=CFG, derived_from="w_free_y22_b150w", note="099 width book, 2018-2022, Kraken candles",
             thresholds={f["fold_id"]: thr for f in p["folds"]}, data_start="2018-01-01")
    p.pop("threshold_picks", None)
    Y._write(RID, p)
    from run_folds import fold_has_model

    print("folds", len(p["folds"]), "model found", all(fold_has_model(f, CLS, CFG, 1) for f in p["folds"][:1]))
    return 0


def trades(profit: bool = False) -> pd.DataFrame:
    """entries only: pair, open date, stake (the profit is loaded in step 2 only)"""
    rows = []
    for f in Y._plan(RID)["folds"]:
        arm = json.loads((Y.STRAT / "regime/arms" / f"{f['arm_tag']}_{f['fold_id'].upper()}.json").read_text())
        z = zipfile.ZipFile(Y.mk.RESULTS / arm["result_file"])
        for t in list(json.loads(z.read(Path(arm["result_file"]).with_suffix(".json").name))["strategy"].values())[0]["trades"]:
            rows.append({"fold_id": f["fold_id"], "pair": t["pair"], "open_date": pd.Timestamp(t["open_date"]), "stake": t["stake_amount"],
                         **({"profit": t["profit_abs"]} if profit else {})})
    return pd.DataFrame(rows)


def feasibility() -> int:
    from _crash_hold import bear_sets

    t, folds = trades(), Y._plan(RID)["folds"]
    d = t.open_date.dt.date
    bear = d.isin(bear_sets()["sma200"])
    bad = [f["fold_id"] for f in folds if f"Using data directory: {KRK_DIR}" not in Path(f"/tmp/wf_arm_{f['arm_tag']}.log").read_text(errors="ignore")]
    sig = [f["fold_id"] for f in folds if json.loads((Y.NNNC / f"{f['strategy_class']}.json").read_text())["params"]["sell"]["enable_exit_signal"]]
    r = {"trades": len(t), "per_quarter": {f["test_start"]: int((t.fold_id == f["fold_id"]).sum()) for f in folds},
         "instrument": {"wrong_datadir": bad, "exit_signal_on": sig, "trades_2022": int((t.open_date.dt.year == 2022).sum())}, "bears": {}}
    for k, (a, b) in BEARS.items():
        x = t[bear & (d >= pd.Timestamp(a).date()) & (d <= pd.Timestamp(b).date())]
        m = {"trades": len(x), "pairs": x.pair.value_counts().to_dict(), "days": int(x.open_date.dt.date.nunique()),
             "median_stake": round(float(x.stake.median()), 1) if len(x) else None}
        m["usable"] = bool(len(x) >= 30 and len(m["pairs"]) >= 2 and m["days"] >= 10 and m["median_stake"] >= 75)
        r["bears"][k] = m
        print(k, m)
    ok = not bad and not sig and r["instrument"]["trades_2022"] > 0
    r["result"] = "INSTRUMENT_FAILED" if not ok else "GO" if r["bears"]["A"]["usable"] and any(r["bears"][k]["usable"] for k in "BCD") else "NO_GO"
    print(r["instrument"], r["per_quarter"], "non-bear trades", int((~bear).sum()), r["result"])
    OUT.mkdir(exist_ok=True)
    (OUT / "feasibility.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0


def _hostile(days) -> pd.DataFrame:
    """084 / 092's own features, with older history added in front of their files"""
    import datetime as dt

    from research.onchain import screen as O
    from research.regime_switch import screen as S

    ext = S.EXT / "daily_099"
    new = S._yahoo("dxy")
    S.D84, keep = ext, S.D84
    old = S._yahoo("dxy")
    S.D84 = keep
    dxy = pd.concat([old[old.index < new.index[0]], new])
    e = json.loads((ext / "eth_addr.json").read_text())["data"]
    eo = pd.Series([float(x["AdrActCnt"]) for x in e], index=[pd.Timestamp(x["time"]).date() for x in e])
    en = O._series(pd.read_feather(O.DATA), "eth", "AdrActCnt")
    j = eo.index.intersection(en.index)
    print("ETH addresses: old and new files differ on", int((eo[j] != en[j]).sum()), "of", len(j), "common days, max",
          round(float((eo[j] / en[j] - 1).abs().max()), 5))
    eth = pd.concat([eo[eo.index < en.index[0]], en])
    st = json.loads((keep / "stablecoins.json").read_text())
    sc = pd.Series([x["totalCirculatingUSD"].get("peggedUSD", np.nan) for x in st],
                   index=[pd.Timestamp(int(x["date"]), unit="s").date() for x in st]).sort_index()
    out = {}
    for D in days:
        i = dxy.index.searchsorted(D) - 1
        a, b = sc.get(D - dt.timedelta(days=1)), sc.get(D - dt.timedelta(days=31))
        out[D] = {"H3_dxy": bool(dxy.iloc[i] / dxy.iloc[i - 63] - 1 > 0.03) if i >= 63 else None,
                  "O3_eth_addr": O._below(eth, D - dt.timedelta(days=O.LAG_DAYS), 30, 365),
                  "H5_stablecoins": bool(a / b - 1 < 0) if a and b else None}
    return pd.DataFrame.from_dict(out, orient="index", dtype=object)


def _sum(x: pd.DataFrame, c: str = "net") -> dict:
    d = (x[c] * x.stake).groupby(x.day).sum().sort_values() / 25
    return {"trades": len(x), "mean_bp": round(float(1e4 * x[c].mean()), 1) if len(x) else None, "points": round(float(d.sum()), 2),
            "points_without_3_worst_days": round(float(d.iloc[3:].sum()), 2), "points_without_3_best_days": round(float(d.iloc[:-3].sum()), 2)}


def _boot(x: pd.DataFrame, n: int = 10000) -> list:
    """freed mean - kept mean (bp), whole days resampled within the pool"""
    g = x.groupby("day").agg(sf=("net", lambda v: v[x.loc[v.index, "free"]].sum()), nf=("free", "sum"),
                             sk=("net", lambda v: v[~x.loc[v.index, "free"]].sum()), nk=("free", lambda v: (~v).sum())).to_numpy(float)
    z = g[np.random.default_rng(0).integers(0, len(g), (n, len(g)))].sum(axis=1)
    z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]
    d = 1e4 * (z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3])
    return [round(float(q), 1) for q in np.quantile(d, [0.1, 0.5, 0.9])]


def judge() -> int:
    if json.loads((OUT / "feasibility.json").read_text())["result"] != "GO":
        print("REFUSED: step 1 is not GO")
        return 1
    from _crash_hold import bear_sets

    t = trades(profit=True)
    t["day"] = t.open_date.dt.date
    for c, bp in (("gross", 0), ("net", 48), ("net80", 80)):
        t[c] = t.profit / t.stake + (20 - bp) / 1e4          # the backtest charged 10 bp a side
    isb, bear = t.day.isin(bear_sets()["sma200"]), pd.Series("", index=t.index)
    for k, (a, b) in BEARS.items():
        bear[isb & (t.day >= pd.Timestamp(a).date()) & (t.day <= pd.Timestamp(b).date())] = k
    t["bear"] = bear
    H = _hostile(sorted(t.day[t.bear != ""].unique()))
    r: dict = {"bears": {k: {c: _sum(t[t.bear == k], c) for c in ("gross", "net", "net80")} for k in BEARS}}
    r["non_bear_days"] = {str(y): _sum(x) for y, x in t[~isb].groupby(t.open_date.dt.year)}
    pool = _sum(t[t.bear.isin(list("ABCD"))])
    host = [k for k in "ABCD" if r["bears"][k]["net"]["points"] < 0]
    r["S25"] = {"pooled_A_to_D": pool, "hostile": host, "result": "S25_SUPPORTED" if pool["points"] < 0 and len(host) >= 2
                else "S25_COSTLY" if pool["points"] > 0 and len(host) <= 1 else "MIXED"}
    for k in BEARS:
        print(k, r["bears"][k])
    print("non-bear", r["non_bear_days"], "\nS25", r["S25"])
    r["switches"] = {}
    for f, js in (("H3_dxy", "ABCD"), ("O3_eth_addr", "ABCD"), ("H5_stablecoins", "CD")):
        t["free"] = t.day.map(lambda d, f=f: d in H.index and H.at[d, f] is False)
        x = t[t.bear.isin(list(js))]
        fr, kp = x[x.free], x[~x.free]
        m = {"judged_on": js, "freed": _sum(fr), "kept_small": _sum(kp), "missing_days": int(H.loc[sorted(x.day.unique()), f].isna().sum()),
             "per_bear": {k: {"freed": _sum(t[(t.bear == k) & t.free]), "kept_small": _sum(t[(t.bear == k) & ~t.free])} for k in js + "E"}}
        if min(len(fr), len(kp)) < 20:
            m["result"] = "UNTESTABLE"
        else:
            m["diff_bp_10_50_90"] = _boot(x)
            sign = fr.net.mean() > kp.net.mean() and m["freed"]["points"] > 0
            m["result"] = "FAILS" if not sign else "HOLDS" if m["diff_bp_10_50_90"][0] > 0 else "LEANS"
        r["switches"][f] = m
        print(f, m)
    (OUT / "result.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit({"build": build, "feasibility": feasibility, "judge": judge}[sys.argv[1]]())
