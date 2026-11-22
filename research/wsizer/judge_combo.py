"""068 verdict (preregistration_combo.json): the combined range-hit x Coinbase-gap sizer vs w_free_b150w and the
ten 061 day-block placebo sizers, with 061's rule; paired differences vs rs_xa and rs_cbgap reported only.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wsizer.judge_combo
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.wfilter.judge import CONTROL, FOLDS, ci, trades
from research.wsizer.build import HERE, WF
from research.wsizer.judge import PLACEBOS, _matched, judge

ARM = "rs_combo"
SINGLES = ("rs_xa", "rs_cbgap")
VERDICT = HERE / "verdict_combo.json"
W = {"hi": 4 / 3, "lo": 2 / 3, "na": 1.0}


def _flags(t: pd.DataFrame) -> pd.DataFrame:
    tag = t.enter_tag.astype(str)
    b = tag.str.extract(r"\|g_(hi|lo|na)$")[0]
    a = tag.str.replace(r"\|g_(hi|lo|na)$", "", regex=True).str.extract(r":(hi|lo|na)$")[0]
    return t.assign(fa=a, fb=b, cell=a.fillna("?").str[0] + b.fillna("?").str[0])


def _want(t: pd.DataFrame, table: str, arm: str = ARM) -> pd.Series:
    plan_tr = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / f"plan_{arm}.json").read_text())["folds"]}
    tab = pd.read_feather(WF / f"scores_{table}.feather")
    tab["date"] = pd.to_datetime(tab["date"], utc=True)
    thr = json.loads((WF / f"thresholds_{table}.json").read_text())
    x = t[["pair", "signal", "fold_id"]].merge(tab[["pair", "date", "score"]], left_on=["pair", "signal"],
                                               right_on=["pair", "date"], how="left")
    th = x.fold_id.map(plan_tr).map(thr).astype(float).to_numpy()
    s = x.score.to_numpy(float)
    return pd.Series(np.where(np.isnan(s), "na", np.where(s >= th, "hi", "lo")), index=t.index)


def audit(arms: dict, arm: str = ARM, control: str = CONTROL, tables=("raw8_xa", "cbgap")) -> dict:
    """arm / control / tables: 068's 2022 window (judge_combo_y22.py) reuses this audit"""
    t, ctl = _flags(arms[arm]), arms[control]
    ck, k = set(zip(ctl.pair, ctl.open_date)), set(zip(t.pair, t.open_date))
    m = _matched(t, ctl)
    cs, s = m.ctl_stake.astype(float).to_numpy(), m.stake_amount.astype(float).to_numpy()
    want = (m.fa.map(W) * m.fb.map(W)).to_numpy(float)
    exp = np.where(cs < 148.5, np.minimum(want * 150.0, cs), want * cs)
    clip = (want > 1) & (s < exp) & (s >= np.minimum(cs, 150.0) * 0.99)
    mult = pd.Series(s / cs, index=m.index)
    r = {"trades": int(len(t)), "entries_matched_share": round(len(k & ck) / len(ck), 4),
         "untagged": int((t.fa.isna() | t.fb.isna()).sum()),
         "cell_share": {c: round(float((t.cell == c).mean()), 4) for c in ("hh", "hl", "lh", "ll")},
         "na_share_either": round(float(((t.fa == "na") | (t.fb == "na")).mean()), 4),
         "flag_a_matches_table": round(float((t.fa == _want(t, tables[0], arm)).mean()), 5),
         "flag_b_matches_table": round(float((t.fb == _want(t, tables[1], arm)).mean()), 5),
         "weight_applied_share": round(float(((np.abs(s / exp - 1) <= 0.01) | clip).mean()), 5),
         "capped_hh": int(((m.cell == "hh") & (mult < 0.99 * 16 / 9)).sum()),
         "dose_hh_over_ll": round(float(mult[m.cell == "hh"].mean() / mult[m.cell == "ll"].mean()), 4),
         "mean_stake_vs_ctl": {era: round(float(t[t.era == era].stake_amount.astype(float).mean()
                                                / ctl[ctl.era == era].stake_amount.astype(float).mean()), 4)
                               for era in ("early", "late")}}
    return r


def refused(r: dict) -> list[str]:
    why = []
    if r["entries_matched_share"] < 0.98:
        why.append(f"entries matched {r['entries_matched_share']} < 0.98")
    if any(abs(v - 1) > 0.10 for v in r["mean_stake_vs_ctl"].values()):
        why.append(f"mean stake vs control {r['mean_stake_vs_ctl']} outside +-10%")
    if r["untagged"]:
        why.append(f"{r['untagged']} untagged trades")
    for f in ("flag_a_matches_table", "flag_b_matches_table", "weight_applied_share"):
        if r[f] < 0.99:
            why.append(f"{f} {r[f]} < 0.99")
    if r["na_share_either"] > 0.01:
        why.append(f"no-score share {r['na_share_either']} > 0.01")
    if not r["dose_hh_over_ll"] >= 2.5:
        why.append(f"dose hh/ll {r['dose_hh_over_ll']} < 2.5")
    return why


def reported(arms: dict) -> dict:
    out = {}
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        a = _flags(e[ARM])
        r = {"net5_per_trade_by_cell": {c: {"n": int((a.cell == c).sum()), "net5": round(float(a[a.cell == c].net5.mean()), 3)}
                                        for c in ("hh", "hl", "lh", "ll")}}
        for s in SINGLES:
            d = daily[ARM] - daily[s]
            r[f"minus_{s}"] = round(float(d.sum()), 2)
            r[f"minus_{s}_ci"] = ci(d[pick].sum(axis=1))
        out[era] = r
    return out


def main() -> int:
    arms = {r: trades(r) for r in (CONTROL, ARM, *SINGLES, *PLACEBOS)}
    au = audit(arms)
    why = refused(au)
    doc = {"audit": au, "refused": why}
    if why:
        doc["verdict"] = "INSTRUMENT_FAILED"
    else:
        doc[ARM] = judge({k: v for k, v in arms.items() if k not in SINGLES}, ARM)
        doc["verdict"] = doc[ARM]["verdict"]
        doc["reported"] = reported(arms)
    VERDICT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(ARM, doc["verdict"], doc.get(ARM, {}).get("conditions"), "refused", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
