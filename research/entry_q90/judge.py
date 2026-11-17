"""057e verdict (preregistration.json + amendment 1): A = q90 previous-fold-cut entry vs the current entry and ten
random gbb subsets; B = A + hold-16 exit vs A and ten random gbb subsets with the same exit. Per era; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.entry_q90.judge
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research.atr_sizer import judge_f15 as F
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_filter import cap_time
from research.entry_q90.arms import CUTS, RUNS
from research.model_check.diag_entries import gbb_flags
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS

HERE = Path(__file__).resolve().parent
OUT = HERE / "verdict.json"
CARD = HERE.parent / "model_check" / "runs" / "nnpredict__NNP_TGT_RAW16__tgt_raw16" / "table.parquet"
PLQ = [r for r in RUNS if r.startswith("plq")]
PLH = [r for r in RUNS if r.startswith("plh")]
KEY = ["pair", "open_date", "close_date", "profit_abs"]
SHARE, BAR = 0.25, pd.Timedelta(minutes=15)


def signal_frame() -> pd.DataFrame:
    t = pd.read_parquet(CARD, columns=["date", "pair", "fold_key", "pred__predict_gain"])
    t["date"] = pd.to_datetime(t["date"], utc=True)
    t["fold_id"] = t["fold_key"].str.split("/").str[1]
    g = gbb_flags(sorted(t["pair"].unique()))
    return t.merge(g, on=["date", "pair"], how="left")


def with_signal(tr: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    x = tr.assign(date=pd.to_datetime(tr.open_date, utc=True) - BAR)
    return x.merge(sig[["date", "pair", "pred__predict_gain", "gbb"]], on=["date", "pair"], how="left")


def audit(arms: dict, sig: pd.DataFrame) -> dict:
    from _burst_sizer import placebo_u

    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_q90_b150.json").read_text())["folds"]}
    out = {}
    a = arms["nuq_b150"][KEY].reset_index(drop=True)
    b = arms["ctl_b150"][arms["ctl_b150"].fold_id == "f08"][KEY].reset_index(drop=True)
    out["null_identical_f08"] = bool(len(a) == len(b) and (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all())
    out["null_n"], out["ctl_f08_n"] = len(a), len(b)
    for r in ("q90_b150", "q90h_b150"):
        x = with_signal(arms[r], sig)
        cut = x.fold_id.map(lambda f: CUTS[tr_of[f]])
        ok = x.gbb.fillna(False).astype(bool) & (x.pred__predict_gain >= cut - 1e-9)
        out[f"{r}_entry_rule_share"] = round(float(ok.mean()), 4)
    sh = []
    for r in PLQ + PLH:
        x = with_signal(arms[r], sig)
        seed = int(open(Path(__file__).resolve().parents[2] / "NNPredict" / f"{RUNS[r][0]}.py").read()
                   .split("Q90_PLACEBO_SEED = ")[1].split("\n")[0])
        ts = ((x.date - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
        u = np.array([placebo_u(p, np.array([t]), seed)[0] for p, t in zip(x.pair, ts, strict=True)])
        sh.append(float((x.gbb.fillna(False).astype(bool) & (u < SHARE)).mean()))
    out["placebo_entry_rule_share_min"] = round(min(sh), 4)
    hold = []
    for r in ["q90h_b150", *PLH]:
        x = arms[r]
        end = x.groupby("fold_id").close_date.transform("max")
        dur = (pd.to_datetime(x.close_date, utc=True) - pd.to_datetime(x.open_date, utc=True)) / BAR
        open_at_end = (x.close_date == end) & (x.exit_reason == "force_exit")
        hold.append(float(((x.exit_reason == "hold16") & (dur == 16))[~open_at_end].mean()))
    out["hold16_exact_share_min"] = round(min(hold), 4)
    return out


def era_test(arms: dict, era: str, arm: str, base: str, pls: list[str]) -> dict:
    e = {k: v[v.era == era] for k, v in arms.items() if k in (arm, base, *pls)}
    days = sorted(set().union(*[set(v.day) for v in e.values()]))
    daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    diff = daily[arm] - np.mean([daily[p] for p in pls], axis=0)
    h2h = daily[arm] - daily[base]
    net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
    pls_net = np.array([net[p] for p in pls])
    ci = I.ci(diff[pick].sum(axis=1))
    return {"n": {k: int(len(e[k])) for k in (arm, base)}, "net5": {k: net[k] for k in (arm, base)},
            "net15": {k: round(float(e[k].net15.sum()), 2) for k in (arm, base)},
            "net5_per_10k_stake_hours": {k: round(net[k] / cap_time(e[k]) * 1e4, 4) for k in (arm, base)}
            | {"placebo_mean": round(float(np.mean([net[p] / cap_time(e[p]) * 1e4 for p in pls])), 4)},
            "placebo_net5": [net[p] for p in pls], "placebo_net5_mean": round(float(pls_net.mean()), 2),
            "placebo_n_mean": round(float(np.mean([len(e[p]) for p in pls])), 1),
            "rank_among_placebos": int((pls_net >= net[arm]).sum()) + 1,
            "arm_minus_placebo_mean": round(float(diff.sum()), 2), "arm_minus_placebo_mean_ci": ci,
            "arm_minus_base": round(float(h2h.sum()), 2), "arm_minus_base_ci": I.ci(h2h[pick].sum(axis=1)),
            "a": bool(net[arm] > net[base]), "b": bool(ci[0] > 0)}


def main() -> int:
    sys.path.append(str(Path(__file__).resolve().parents[2] / "NNNC"))
    arms = {r: trades(r) for r in ["ctl_b150", *RUNS]}
    sig = signal_frame()
    au = audit(arms, sig)
    refused = (not au["null_identical_f08"]) or au["q90_b150_entry_rule_share"] < 0.99 or \
        au["q90h_b150_entry_rule_share"] < 0.99 or au["placebo_entry_rule_share_min"] < 0.99 or \
        au["hold16_exact_share_min"] < 0.99
    doc = {"audit": au, "A": {}, "B": {}}
    for era in ("early", "late"):
        doc["A"][era] = era_test(arms, era, "q90_b150", "ctl_b150", PLQ)
        doc["B"][era] = era_test(arms, era, "q90h_b150", "q90_b150", PLH)
    for k in ("A", "B"):
        doc[f"verdict_{k}"] = "REFUSED_AUDIT" if refused else (
            "PASS" if all(doc[k][e]["a"] and doc[k][e]["b"] for e in ("early", "late")) else "FAIL")
    f = {r: F.trades(r) for r in ("ctl15", "q9015", "q90h15")}
    doc["f15_reported"] = {r: {"n": len(t), "net5": round(float(t.net5.sum()), 2)} for r, t in f.items()}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for k in ("A", "B"):
        for era in ("early", "late"):
            print(k, era, json.dumps({x: y for x, y in doc[k][era].items() if x != "placebo_net5"}))
    print("f15", doc["f15_reported"])
    print("audit", json.dumps(au))
    print("verdicts", doc["verdict_A"], doc["verdict_B"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
