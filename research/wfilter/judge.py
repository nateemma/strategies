"""060 verdict (preregistration.json): range-hit score filters vs w_free_b150w and ten hash placebo filters.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wfilter.judge
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.build import TABLE
from research.wfilter.scores import HERE, OUT, STRAT

FOLDS = STRAT / "evaluation" / "folds"
CONTROL = "w_free_b150w"
EARLY = tuple(f"f{i:02d}" for i in range(8))
ARMS = ("wf_xa", "wf_har")
PLACEBOS = tuple(f"wfp{k:02d}" for k in range(1, 11))
VERDICT = HERE / "verdict.json"


def trades(rid: str) -> pd.DataFrame:
    from evaluation.pool import pool

    plan = json.loads((FOLDS / f"plan_{rid}.json").read_text())
    p = pool(plan)
    if p["folds_missing"]:
        raise SystemExit(f"REFUSED: {rid} missing {p['folds_missing']}")
    t = pd.DataFrame(p["trades"])
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    st = t.stake_amount.astype(float)
    t["net5"] = t.profit_abs.astype(float) - st * 2 * 5 / 1e4
    t["net15"] = t.profit_abs.astype(float) - st * 2 * 15 / 1e4
    t["day"] = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    t["signal"] = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
    return t


def _key(t: pd.DataFrame) -> pd.DataFrame:
    return t[["fold_id", "pair", "open_date", "close_date", "profit_abs"]].astype(str).sort_values(
        ["fold_id", "pair", "open_date"]).reset_index(drop=True)


def audit(arms: dict) -> dict:
    ctl = arms[CONTROL]
    neu = arms["wf_neutral"]
    c2 = ctl[ctl.fold_id.isin(sorted(set(neu.fold_id)))]
    out = {"neutral_equals_control": bool(_key(neu).equals(_key(c2))), "neutral_trades": int(len(neu))}
    plan_tr = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_wf_xa.json").read_text())["folds"]}
    for rid, s in (("wf_xa", TABLE["xa"]), ("wf_har", TABLE["har"])):
        tab = pd.read_feather(OUT / f"scores_{s}.feather")
        tab["date"] = pd.to_datetime(tab["date"], utc=True)
        thr = json.loads((OUT / f"thresholds_{s}.json").read_text())
        x = arms[rid].merge(tab[["pair", "date", "score"]], left_on=["pair", "signal"], right_on=["pair", "date"],
                            how="left")
        th = x.fold_id.map(plan_tr).map(thr).astype(float)
        out[rid] = {"trades": int(len(x)), "no_score_share": round(float(x.score.isna().mean()), 5),
                    "executed_below_threshold": int((x.score < th).sum())}
    return out


def cap_time(t: pd.DataFrame) -> float:
    h = (pd.to_datetime(t.close_date, utc=True) - pd.to_datetime(t.open_date, utc=True)).dt.total_seconds() / 3600
    return float((t.stake_amount.astype(float) * h).sum())


def ci(x) -> list[float]:
    return [round(float(np.percentile(x, q)), 3) for q in (2.5, 97.5)]


def judge(arms: dict, arm: str) -> dict:
    doc, conds = {}, []
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items() if k != "wf_neutral"}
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
        n = {k: int(len(v)) for k, v in e.items()}
        res = {"folds": folds, "n": {k: n[k] for k in (CONTROL, arm)}, "kept_share_vs_ctl": round(n[arm] / n[CONTROL], 4),
               "net5": {k: net[k] for k in (CONTROL, arm)}, "net15": round(float(e[arm].net15.sum()), 2),
               "pp_of_2500": round(100 * (net[arm] - net[CONTROL]) / 2500, 2),
               "pct_per_year_vs_ctl": round(100 * (net[arm] - net[CONTROL]) / 2500 / years, 2),
               "net5_per_10k_stake_hours": {k: round(net[k] / ct[k] * 1e4, 4) for k in (CONTROL, arm)},
               "placebo_net5_mean": round(float(pls.mean()), 2), "placebo_net5_sd": round(float(pls.std(ddof=1)), 2),
               "placebo_kept_share_mean": round(float(np.mean([n[p] / n[CONTROL] for p in PLACEBOS])), 4),
               "rank_among_placebos": int((pls >= net[arm]).sum()) + 1,
               "minus_placebo_mean": round(float(diff.sum()), 2), "minus_placebo_mean_ci": ci(diff[pick].sum(axis=1)),
               "minus_control": round(float(dctl.sum()), 2), "minus_control_ci": ci(dctl[pick].sum(axis=1)),
               "per_fold_net5": {f: {k: round(float(e[k][e[k].fold_id == f].net5.sum()), 2) for k in (CONTROL, arm)}
                                 for f in folds}}
        conds += [net[arm] > net[CONTROL], res["minus_placebo_mean_ci"][0] > 0]
        doc[era] = res
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    return doc


def main() -> int:
    arms = {r: trades(r) for r in (CONTROL, "wf_neutral", *ARMS, *PLACEBOS)}
    au = audit(arms)
    refused = (not au["neutral_equals_control"]
               or any(au[a]["executed_below_threshold"] > 0 or au[a]["no_score_share"] > 0.01 for a in ARMS))
    doc = {"audit": au}
    for a in ARMS:
        doc[a] = {"verdict": "REFUSED_AUDIT"} if refused else judge(arms, a)
        print(a, doc[a]["verdict"], doc[a].get("conditions"))
    VERDICT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("audit", json.dumps(au))
    return 0


if __name__ == "__main__":
    sys.exit(main())
