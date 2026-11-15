"""054 follow-up: is the t90 depth-sizer gain broad or concentrated? Offline, from the recorded fold trades. No runs.

    PYTHONPATH=.:evaluation D3_VARIANT=t90 ../../.venv/bin/python -m research.depth_sizer.robustness

Gain = sum of arm trade pp - sum of control trade pp (pp = profit_abs * scale_pp_per_abs), arm d3_free_t90_b150w vs
w_free_b150w; the placebo arm is run through the same tables for reference.

Criteria, fixed before the first run (committed with this file); "BROAD" needs all of:
  B1 leave-one-pair-out: total gain > 0 with every pair removed, and > the placebo's full total
  B2 leave-one-pair-out per half: early and late gain > 0 with every pair removed
  B3 quarters: no single calendar quarter carries > 50% of the total gain
  B4 concentration: the gain stays > 0 after dropping the 10 trades with the largest arm - control difference
      (matched on pair + open date; unmatched trades count whole)
otherwise "CONCENTRATED" with the failing checks named. Descriptive: nothing adopted, verdict.json unchanged.
-> results/robustness_t90.json
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from research.depth_sizer import common as C

TOP_K = (5, 10, 20)


def trades(run_id: str) -> pd.DataFrame:
    from evaluation.pool import pool
    from research.nnnc_switches.judge import _plan

    p = pool(_plan(run_id))
    if p["folds_missing"]:
        raise SystemExit(f"REFUSED: {run_id} missing {p['folds_missing']}")
    t = pd.DataFrame(p["trades"])
    t["pp"] = t["profit_abs"] * t["scale_pp_per_abs"]
    t["half"] = t["fold_id"].map(lambda f: "early" if f in C.EARLY else "late" if f in C.LATE else None)
    t["q"] = pd.to_datetime(t["open_date"]).dt.tz_convert(None).dt.to_period("Q").astype(str)
    return t[t["half"].notna()]


def gain(a: pd.DataFrame, c: pd.DataFrame) -> float:
    return round(float(a["pp"].sum() - c["pp"].sum()), 2)


def matched(a: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    k = ["pair", "open_date"]
    m = a.groupby(k)["pp"].sum().to_frame("a").join(c.groupby(k)["pp"].sum().to_frame("c"), how="outer").fillna(0)
    m["d"] = m["a"] - m["c"]
    tag = a.groupby(k)["enter_tag"].first().str.rsplit(":", n=1).str[-1]
    m["tag"] = tag.reindex(m.index).fillna("ctl_only")
    return m


def tables(a: pd.DataFrame, c: pd.DataFrame) -> dict:
    pairs = sorted(set(a["pair"]) | set(c["pair"]))
    qs = sorted(set(a["q"]) | set(c["q"]))
    m = matched(a, c)
    tot = gain(a, c)
    top = {}
    for k in TOP_K:
        top[k] = round(float(m["d"].drop(m["d"].nlargest(k).index).sum()), 2)
    return {
        "total": tot,
        "halves": {h: gain(a[a.half == h], c[c.half == h]) for h in ("early", "late")},
        "trades": {"arm": len(a), "ctl": len(c), "matched": int(((m.a != 0) & (m.c != 0)).sum()),
                   "arm_only": int(((m.a != 0) & (m.c == 0)).sum()), "ctl_only": int(((m.a == 0) & (m.c != 0)).sum())},
        "by_pair": {p: gain(a[a.pair == p], c[c.pair == p]) for p in pairs},
        "lopo": {p: {"total": gain(a[a.pair != p], c[c.pair != p]),
                     "early": gain(a[(a.pair != p) & (a.half == "early")], c[(c.pair != p) & (c.half == "early")]),
                     "late": gain(a[(a.pair != p) & (a.half == "late")], c[(c.pair != p) & (c.half == "late")])}
                 for p in pairs},
        "by_quarter": {q: gain(a[a.q == q], c[c.q == q]) for q in qs},
        "drop_top_k_gain": top,
        "top10_share_of_total": round(float(m["d"].nlargest(10).sum()) / tot, 3) if tot else None,
        "by_tag": {tag: round(float(m.loc[m["tag"] == tag, "d"].sum()), 2) for tag in ("thin", "deep", "ctl_only")},
    }


def verdict(t: dict, placebo_total: float) -> dict:
    why = []
    if not all(v["total"] > 0 and v["total"] > placebo_total for v in t["lopo"].values()):
        why.append("B1 lopo total")
    if not all(v["early"] > 0 and v["late"] > 0 for v in t["lopo"].values()):
        why.append("B2 lopo half")
    if t["total"] <= 0 or max(t["by_quarter"].values()) > 0.5 * t["total"]:
        why.append("B3 quarter share")
    if t["drop_top_k_gain"][10] <= 0:
        why.append("B4 top-10")
    return {"verdict": "CONCENTRATED" if why else "BROAD", "failed": why}


def main() -> int:
    if C.VARIANT != "t90":
        print("REFUSED: set D3_VARIANT=t90")
        return 2
    c = trades("w_free_b150w")
    arm, plc = tables(trades(C.R("d3_free_b150w")), c), tables(trades(C.R("d3_placebo_b150w")), c)
    out = {"arm": C.R("d3_free_b150w"), "control": "w_free_b150w", "d3": arm, "placebo": plc,
           **verdict(arm, plc["total"])}
    (C.HERE / "results" / "robustness_t90.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("verdict", "failed")}), json.dumps({k: arm[k] for k in (
        "total", "halves", "trades", "drop_top_k_gain", "top10_share_of_total", "by_tag")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
