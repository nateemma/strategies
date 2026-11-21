"""062 verdict (preregistration.json): dir_mkt_h8 same-bar selector and threshold sizer vs w_free_b150w and placebos.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xsel.judge
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.judge import CONTROL, _key, cap_time, ci, trades
from research.xsel.build import HERE, OUT, PLACEBOS

ARMS = {"xs_bar": PLACEBOS, "xs_size": tuple(f"rsp{k:02d}" for k in range(1, 11))}   # arm -> its placebos
VERDICT = HERE / "verdict.json"


def neutral_equal() -> bool:
    n, c = trades("xs_neutral"), trades(CONTROL)
    c = c[c.fold_id.isin(sorted(set(n.fold_id)))]
    return bool(_key(n).equals(_key(c)))


def audit(arms: dict) -> dict:
    ctl = arms[CONTROL]
    ck = set(zip(ctl.pair, ctl.open_date))
    out = {"neutral_equals_control": neutral_equal()}
    for rid in (*ARMS, *PLACEBOS):
        t = arms[rid]
        m = t.merge(ctl[["pair", "open_date", "stake_amount"]].rename(columns={"stake_amount": "ctl_stake"}),
                    on=["pair", "open_date"])
        mult = m.stake_amount.astype(float) / m.ctl_stake.astype(float)
        r = {"trades": int(len(t)), "entries_matched_share": round(len(set(zip(t.pair, t.open_date)) & ck) / len(ck), 4),
             "mean_stake_vs_ctl": {era: round(float(t[t.era == era].stake_amount.astype(float).mean()
                                                    / ctl[ctl.era == era].stake_amount.astype(float).mean()), 4)
                                   for era in ("early", "late")}}
        w = pd.read_feather(OUT / f"weights_{rid}.feather")
        w["date"] = pd.to_datetime(w["date"], utc=True)
        x = m.merge(w, left_on=["pair", "signal"], right_on=["pair", "date"], how="left")
        want = x.weight.fillna(1.0).to_numpy(float)
        # amendment_1.json: the weight scales the proposed 150 before the liquidity cap
        cs, s = x.ctl_stake.astype(float).to_numpy(), x.stake_amount.astype(float).to_numpy()
        exp = np.where(cs < 148.5, np.minimum(want * 150.0, cs), want * cs)
        clip = (want > 1) & (s < exp) & (s >= np.minimum(cs, 150.0) * 0.99)
        r["weight_applied_share"] = round(float(((np.abs(s / exp - 1) <= 0.01) | clip).mean()), 5)
        r["strict_weight_applied_share"] = round(float((np.abs(mult.to_numpy() / want - 1) <= 0.01).mean()), 5)
        r["upweight_clipped_by_cap"] = int((clip & (np.abs(s / exp - 1) > 0.01)).sum())
        r["moved_share"] = round(float((np.abs(want - 1) > 1e-9).mean()), 4)
        out[rid] = r
    return out


def refused(au: dict) -> list[str]:
    why = [] if au["neutral_equals_control"] else ["neutral differs from control"]
    for rid in (*ARMS, *PLACEBOS):
        r = au[rid]
        if r["entries_matched_share"] < 0.98:
            why.append(f"{rid}: entries matched {r['entries_matched_share']} < 0.98")
        if any(abs(v - 1) > 0.10 for v in r["mean_stake_vs_ctl"].values()):
            why.append(f"{rid}: mean stake vs control {r['mean_stake_vs_ctl']} outside +-10%")
        if r.get("weight_applied_share", 1.0) < 0.99:
            why.append(f"{rid}: weight applied on {r['weight_applied_share']} < 0.99")
    ns = float((np.abs(pd.read_feather(OUT / "weights_xs_size.feather").weight - 1) < 1e-9).mean())   # no score -> 1
    if ns > 0.01:
        why.append(f"xs_size: no-score share {ns:.4f} > 0.01")
    return why


def judge(arms: dict, arm: str) -> dict:
    pls = ARMS[arm]
    doc, conds = {}, []
    w = pd.read_feather(OUT / f"weights_{arm}.feather")
    w["date"] = pd.to_datetime(w["date"], utc=True)
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items() if k in (CONTROL, arm, *pls)}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily[arm] - np.mean([daily[p] for p in pls], axis=0)
        dctl = daily[arm] - daily[CONTROL]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pn = np.array([net[p] for p in pls])
        ct = {k: cap_time(v) for k, v in e.items()}
        folds = sorted(set(e[CONTROL].fold_id))
        years = len(folds) * 90 / 365.25
        c = e[CONTROL].merge(w, left_on=["pair", "signal"], right_on=["pair", "date"], how="left")
        c["weight"] = c.weight.fillna(1.0)
        multi = c.groupby("signal").pair.transform("size") > 1
        res = {"folds": folds, "n": {k: int(len(e[k])) for k in (CONTROL, arm)},
               "net5": {k: net[k] for k in (CONTROL, arm)}, "net15": round(float(e[arm].net15.sum()), 2),
               "pp_of_2500": round(100 * (net[arm] - net[CONTROL]) / 2500, 2),
               "pct_per_year_vs_ctl": round(100 * (net[arm] - net[CONTROL]) / 2500 / years, 2),
               "net5_per_10k_stake_hours": {k: round(net[k] / ct[k] * 1e4, 4) for k in (CONTROL, arm)},
               "placebo_net5_mean": round(float(pn.mean()), 2), "placebo_net5_sd": round(float(pn.std(ddof=1)), 2),
               "rank_among_placebos": int((pn >= net[arm]).sum()) + 1,
               "minus_placebo_mean": round(float(diff.sum()), 2), "minus_placebo_mean_ci": ci(diff[pick].sum(axis=1)),
               "minus_control": round(float(dctl.sum()), 2), "minus_control_ci": ci(dctl[pick].sum(axis=1)),
               "offline_tilt_net5": round(float(((c.weight - 1) * c.net5).sum()), 2),
               "offline_tilt_net5_multi_entry_bars": round(float(((c.weight - 1) * c.net5)[multi].sum()), 2),
               "multi_entry_bars": int(c[multi].signal.nunique()), "multi_entry_trades": int(multi.sum()),
               "per_fold_net5": {f: {k: round(float(e[k][e[k].fold_id == f].net5.sum()), 2) for k in (CONTROL, arm)}
                                 for f in folds}}
        conds += [net[arm] > net[CONTROL], res["minus_placebo_mean_ci"][0] > 0]
        doc[era] = res
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(x) for x in conds]))
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    return doc


def main() -> int:
    names = {CONTROL, "xs_neutral", *ARMS, *PLACEBOS, *ARMS["xs_size"]}
    arms = {r: trades(r) for r in names}
    au = audit(arms)
    why = refused(au)
    doc = {"audit": au, "refused": why, "leadlag": json.loads((OUT / "leadlag.json").read_text())}
    for a in ARMS:
        doc[a] = {"verdict": "INSTRUMENT_FAILED"} if why else judge(arms, a)
        print(a, doc[a]["verdict"], doc[a].get("conditions"))
    VERDICT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("refused", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
