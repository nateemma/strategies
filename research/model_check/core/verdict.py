"""057 model check: the pass bar (FR-017 to FR-020), read from the committed pre-registration.

MODEL_PASS iff, against the realised forward return and in BOTH judged eras: (a) the model's primary-metric CI lower
bound is above chance; AND (b) the model's point value exceeds persistence's and the linear baseline's. The paired CI
vs the linear baseline is reported, not judged. REFUSED_INSTRUMENT if any instrument check fails. MODEL_PASS makes a
model eligible for backtested arms; it is not evidence of a tradeable edge (Constitution III).
"""
from __future__ import annotations

import numpy as np
from research.model_check.core.folds import JUDGED
from research.model_check.core.stats import CHANCE


ELIGIBILITY = ("MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model "
               "before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and "
               "stop-aware backtest P&L (Constitution III).")


def instrument_failures(inst: dict) -> list[str]:
    bad = []
    for name in ("null_at_chance", "positive_control_above_chance"):
        for era, ok in inst.get(name, {}).items():
            if ok is None:                   # era not scored (e.g. a one-fold dry run): INCOMPLETE, not a failure
                continue
            if ok is not True and not (name == "null_at_chance" and ok == "unavailable"):
                bad.append(f"{name}[{era}]")
    for fold, r in inst.get("replay_agreement", {}).items():
        if not r.get("pass"):
            bad.append(f"replay_agreement[{fold}]")
    la = inst.get("label_agreement")
    if la is None or not np.isfinite(la) or la < inst.get("label_agreement_min", 0.995):
        bad.append("label_agreement")
    return bad


def judge(skill_eras: dict, inst: dict, task: str, pass_bar: dict) -> dict:
    if pass_bar.get("version") != "057-v1":
        raise ValueError(f"unknown pass bar {pass_bar.get('version')!r}")
    m = "rank_ic" if task == "regression" else "auc"
    chance = CHANCE[m]
    bad = instrument_failures(inst)
    conds = {}
    for era in JUDGED:
        b = skill_eras.get(era, {}).get("fwd_ret")
        if b is None:
            conds[f"{era}_present"] = False
            continue
        v, lo = b["model"][m]["value"], b["model"][m]["ci"][0]
        conds[f"{era}_ci_above_chance"] = bool(np.isfinite(lo) and lo > chance)
        for base in pass_bar.get("beat", ("persistence", "linear")):
            bv = b[base][m]["value"]
            conds[f"{era}_beats_{base}"] = bool(np.isfinite(v) and (not np.isfinite(bv) or v > bv))
    missing = [k for k, v in conds.items() if k.endswith("_present") and not v]
    if bad:
        verdict = "REFUSED_INSTRUMENT"
    elif missing:
        verdict = "INCOMPLETE"
    else:
        verdict = "MODEL_PASS" if all(conds.values()) else "MODEL_FAIL"
    return {"verdict": verdict, "conditions": conds, "instrument_failures": bad, "missing_eras": missing,
            "pass_bar": pass_bar["version"],
            "meaning": ELIGIBILITY}
