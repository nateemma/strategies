"""056u verdict (preregistration_cascade_up15.json): post-cascade x1.5 up-size on the bb_width + volreg book vs
bwv_b150 and ten random x1.5 up-sizes of the same share, per era; cap-parity audit; f15 reported.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.judge_cascade15
"""
from __future__ import annotations

import json
import sys

import numpy as np

from research.atr_sizer import judge_f15 as F
from research.atr_sizer.judge import trades
from research.atr_sizer.judge_filter import cap_time
from research.book_gates.arms_cascade15 import RUNS, W
from research.book_gates.judge_cascade import with_log
from research.book_gates.screen_cascade import prior_losers
from research.book_gates.screen_volreg import HERE
from research.zlema_target import innov as I

OUT = HERE / "verdict_cascade_up15.json"
ARM = "cu15_b150"
PLACEBOS = [r for r in RUNS if r.startswith("pld")]


def capped_share(t, rid: str) -> tuple[float, int, int]:
    y = with_log(t, rid)
    s, hit = y.stake_amount.astype(float), (y.cw == W)
    c = int((s[hit] < 0.99 * W * s[~hit].median()).sum())
    return c / max(int(hit.sum()), 1), c, int(hit.sum())


def audit(arms: dict) -> dict:
    x = with_log(arms[ARM], ARM)
    k_off = np.zeros(len(x), dtype=int)
    for _, idx in x.groupby("fold_id").indices.items():
        k_off[idx] = prior_losers(x.iloc[idx].reset_index(drop=True))
    zero = sum(int((with_log(arms[r], r).w == 0).sum()) for r in [ARM, *PLACEBOS])
    cap = {r: capped_share(arms[r], r) for r in [ARM, *PLACEBOS]}
    pl = float(np.mean([cap[p][0] for p in PLACEBOS]))
    return {"executed_with_zero_weight": zero, "unlogged_arm": int(x.w.isna().sum()),
            "hit_flag_agreement_vs_offline_recount": round(float(((x.cascade.to_numpy() >= 3) == (k_off >= 3)).mean()), 4),
            "arm_hit_share": round(float((x.cw == W).mean()), 4),
            "placebo_hit_share_mean": round(float(np.mean([(with_log(arms[p], p).cw == W).mean() for p in PLACEBOS])), 4),
            "arm_capped_share": round(cap[ARM][0], 4), "arm_up_entries": cap[ARM][2],
            "placebo_capped_share_mean": round(pl, 4),
            "placebo_capped_share_range": [round(min(cap[p][0] for p in PLACEBOS), 4), round(max(cap[p][0] for p in PLACEBOS), 4)],
            "cap_parity_gap": round(abs(cap[ARM][0] - pl), 4),
            "null": "nuc_b150 (056t, same code commit 1ea85650) reproduced bwv_b150 f08 288/288"}


def main() -> int:
    arms = {r: trades(r) for r in ["bwv_b150", "cup_b150", *RUNS]}
    au = audit(arms)
    refused = au["executed_with_zero_weight"] > 0 or au["hit_flag_agreement_vs_offline_recount"] < 0.99 or \
        au["cap_parity_gap"] > 0.05
    doc, conds = {"audit": au, "eras": {}}, []
    show = ("bwv_b150", ARM, "cup_b150")
    for era in ("early", "late"):
        e = {k: v[v.era == era] for k, v in arms.items()}
        days = sorted(set().union(*[set(v.day) for v in e.values()]))
        daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in e.items()}
        pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
        diff = daily[ARM] - np.mean([daily[p] for p in PLACEBOS], axis=0)
        ci = I.ci(diff[pick].sum(axis=1))
        h2h = daily[ARM] - daily["bwv_b150"]
        net = {k: round(float(v.net5.sum()), 2) for k, v in e.items()}
        pc = {k: round(net[k] / cap_time(v) * 1e4, 4) for k, v in e.items()}
        pls = np.array([net[p] for p in PLACEBOS])
        res = {"n": {k: int(len(e[k])) for k in show}, "net5": {k: net[k] for k in show},
               "net15": {k: round(float(e[k].net15.sum()), 2) for k in show},
               "net5_per_10k_stake_hours": {**{k: pc[k] for k in show},
                                            "placebo_mean": round(float(np.mean([pc[p] for p in PLACEBOS])), 4)},
               "placebo_net5": [net[p] for p in PLACEBOS], "placebo_net5_mean": round(float(pls.mean()), 2),
               "rank_among_placebos": int((pls >= net[ARM]).sum()) + 1,
               "arm_minus_placebo_mean": round(float(diff.sum()), 2), "arm_minus_placebo_mean_ci": ci,
               "arm_minus_bwv": round(float(h2h.sum()), 2), "arm_minus_bwv_ci": I.ci(h2h[pick].sum(axis=1))}
        conds += [net[ARM] > net["bwv_b150"], ci[0] > 0]
        doc["eras"][era] = res
        print(era, json.dumps({k: v for k, v in res.items() if k != "placebo_net5"}))
    f = {r: F.trades(r) for r in ("bwv15", "cup15", "cu1515")}
    doc["f15_reported"] = {r: {"n": len(t), "net5": round(float(t.net5.sum()), 2)} for r, t in f.items()}
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if all(conds) else "FAIL")
    doc["conditions"] = dict(zip(["early_a", "early_b", "late_a", "late_b"], [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print("f15", doc["f15_reported"])
    print("audit", json.dumps(au))
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
