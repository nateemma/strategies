"""061 verdict (preregistration.json): range-hit score sizers vs w_free_b150w and ten day-block placebo sizers.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wsizer.judge
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.judge import CONTROL, FOLDS, _key, cap_time, ci, trades
from research.wsizer.build import HERE, TABLE, WF

ARMS = ("rs_xa", "rs_har", "rs_harxa", "rs_cbgap")   # rs_harxa / rs_cbgap: preregistration_<tag>.json (same rule)
PLACEBOS = tuple(f"rsp{k:02d}" for k in range(1, 11))
VERDICT = HERE / "verdict.json"


def neutral_equal() -> bool:
    n, c = trades("rs_neutral"), trades(CONTROL)
    c = c[c.fold_id.isin(sorted(set(n.fold_id)))]
    return bool(_key(n).equals(_key(c)))


def _matched(arm: pd.DataFrame, ctl: pd.DataFrame) -> pd.DataFrame:
    return arm.merge(ctl[["pair", "open_date", "stake_amount"]].rename(columns={"stake_amount": "ctl_stake"}),
                     on=["pair", "open_date"], how="inner")


def audit(arms: dict) -> dict:
    ctl = arms[CONTROL]
    out = {"neutral_equals_control": neutral_equal()}
    plan_tr = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_rs_xa.json").read_text())["folds"]}
    ck = set(zip(ctl.pair, ctl.open_date))
    for rid in (*ARMS, *PLACEBOS):
        t = arms[rid]
        k = set(zip(t.pair, t.open_date))
        m = _matched(t, ctl)
        m["mult"] = m.stake_amount.astype(float) / m.ctl_stake.astype(float)
        hi, lo = m[m.enter_tag.str.endswith(":hi")], m[m.enter_tag.str.endswith(":lo")]
        cap = {}
        for era in ("early", "late"):
            a, c = t[t.era == era], ctl[ctl.era == era]
            cap[era] = round(float(a.stake_amount.astype(float).mean() / c.stake_amount.astype(float).mean()), 4)
        r = {"trades": int(len(t)), "entries_matched_share": round(len(k & ck) / len(ck), 4),
             "hi_share": round(float(t.enter_tag.str.endswith(":hi").mean()), 4),
             "na_share": round(float(t.enter_tag.str.endswith(":na").mean()), 4),
             "untagged": int((~t.enter_tag.str.contains(r":(hi|lo|na)$")).sum()),
             "dose_hi_over_lo": round(float(hi.mult.mean() / lo.mult.mean()), 4) if len(hi) and len(lo) else None,
             "capped_hi": int((hi.mult < 0.99 * 4 / 3).sum()), "mean_stake_vs_ctl": cap}
        if rid in ARMS:
            tab = pd.read_feather(WF / f"scores_{TABLE[rid[3:]]}.feather")
            tab["date"] = pd.to_datetime(tab["date"], utc=True)
            thr = json.loads((WF / f"thresholds_{TABLE[rid[3:]]}.json").read_text())
            x = t.merge(tab[["pair", "date", "score"]], left_on=["pair", "signal"], right_on=["pair", "date"],
                        how="left")
            th = x.fold_id.map(plan_tr).map(thr).astype(float)
            want = np.where(x.score.isna(), ":na", np.where(x.score >= th, ":hi", ":lo"))
            r["tag_matches_score"] = round(float((x.enter_tag.str[-3:] == want).mean()), 5)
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
        if r["untagged"]:
            why.append(f"{rid}: {r['untagged']} untagged trades")
        if r["dose_hi_over_lo"] is None or r["dose_hi_over_lo"] < 1.5:
            why.append(f"{rid}: dose {r['dose_hi_over_lo']} < 1.5")
    for rid in ARMS:
        if au[rid]["tag_matches_score"] < 0.99:
            why.append(f"{rid}: tag matches score on {au[rid]['tag_matches_score']} < 0.99")
        if au[rid]["na_share"] > 0.01:
            why.append(f"{rid}: no-score share {au[rid]['na_share']} > 0.01")
    return why


def judge(arms: dict, arm: str) -> dict:
    doc, conds = {}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items() if k != "rs_neutral"}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily[arm] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        dctl = daily[arm] - daily[CONTROL]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        ct = {k: cap_time(v) for k, v in e.items()}
        folds = sorted(set(e[CONTROL].fold_id))
        years = len(folds) * 90 / 365.25
        a = e[arm]
        res = {"folds": folds, "n": {k: int(len(e[k])) for k in (CONTROL, arm)},
               "net5": {k: net[k] for k in (CONTROL, arm)}, "net15": round(float(a.net15.sum()), 2),
               "pp_of_2500": round(100 * (net[arm] - net[CONTROL]) / 2500, 2),
               "pct_per_year_vs_ctl": round(100 * (net[arm] - net[CONTROL]) / 2500 / years, 2),
               "net5_per_10k_stake_hours": {k: round(net[k] / ct[k] * 1e4, 4) for k in (CONTROL, arm)},
               "hi_vs_lo_net5_per_trade": {s: round(float(a[a.enter_tag.str.endswith(s)].net5.mean()), 3)
                                           for s in (":hi", ":lo")},
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "rank_among_placebos": int((pls >= net[arm]).sum()) + 1,
               "minus_placebo_mean": round(float(diff.sum()), 2), "minus_placebo_mean_ci": ci(diff[pick].sum(axis=1)),
               "minus_control": round(float(dctl.sum()), 2), "minus_control_ci": ci(dctl[pick].sum(axis=1)),
               "per_fold_net5": {f: {k: round(float(e[k][e[k].fold_id == f].net5.sum()), 2) for k in (CONTROL, arm)}
                                 for f in folds}}
        rn = 0.0                                   # reported: each fold's arm net5 rescaled to the control's mean stake
        for f in folds:
            af, cf = a[a.fold_id == f], e[CONTROL][e[CONTROL].fold_id == f]
            if len(af):
                rn += float(af.net5.sum()) * cf.stake_amount.astype(float).mean() / af.stake_amount.astype(float).mean()
        res["fold_capital_normalised_net5"] = round(rn, 2)
        res["per_fold_mean_stake_vs_ctl"] = {
            f: round(float(a[a.fold_id == f].stake_amount.astype(float).mean()
                           / e[CONTROL][e[CONTROL].fold_id == f].stake_amount.astype(float).mean()), 3) for f in folds}
        conds += [net[arm] > net[CONTROL], res["minus_placebo_mean_ci"][0] > 0]
        doc[era] = res
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    return doc


def main() -> int:
    arms = {r: trades(r) for r in (CONTROL, "rs_neutral", *ARMS, *PLACEBOS)}
    au = audit(arms)
    why = refused(au)
    doc = {"audit": au, "refused": why}
    for a in ARMS:
        doc[a] = {"verdict": "INSTRUMENT_FAILED"} if why else judge(arms, a)
        print(a, doc[a]["verdict"], doc[a].get("conditions"))
    VERDICT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("refused", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
