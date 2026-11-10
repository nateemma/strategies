"""048 T005: the four forward plans (f14 frozen -> fwd1 on the window); model keys and weights checked."""
from __future__ import annotations

import json
import sys

import pandas as pd

from research.burst_forward import common as C


def forward_plan(run_id: str, src: str, base: str) -> dict:
    sp = C.plan(src)
    f14 = next(f for f in sp["folds"] if f["fold_id"] == C.SRC_FOLD)
    cls = base
    fold = dict(f14, fold_id=C.FOLD, test_start=C.TEST_START, test_end=C.TEST_END, test_timerange=C.TIMERANGE,
                test_days=(pd.Timestamp(C.TEST_END) - pd.Timestamp(C.TEST_START)).days,
                strategy_class=f"{cls}_{C.FOLD}", arm_tag=f"{run_id}_{C.FOLD}", status="planned")
    p = {k: v for k, v in sp.items() if k not in ("folds", "thresholds")}
    p.update(run_id=run_id, base_strategy=base, config=C.CONFIG, model_source=f"plan_{src}.json", folds=[fold],
             fwd_note=f"048 forward check (research/burst_forward/preregistration.json): {src}'s fold f14 frozen "
                      f"(train {f14['train_timerange']}) evaluated on {C.TIMERANGE}; never trains")
    if "thresholds" in sp:
        p["thresholds"] = {C.FOLD: sp["thresholds"][C.SRC_FOLD]}
    return p


def key_info(fold: dict, base: str) -> dict:
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK
    from run_folds import _load_strategy_class

    cls = _load_strategy_class(base)
    pinned = type(fold["strategy_class"], (cls,), {"MODEL_TRAIN_TIMERANGE": fold["train_timerange"],
                                                   "MODEL_SEED": 1, "__module__": cls.__module__})
    loc = MK.locate_for(pinned, load_config(C.ROOT / C.CONFIG), fold["strategy_class"])
    return {"kind": loc.kind, "loc": str(getattr(loc, "path", "") or getattr(loc, "key", "") or loc)}


def main() -> int:
    out, bad = {}, []
    for run_id, (src, base) in C.ARMS.items():
        p = forward_plan(run_id, src, base)
        f14 = next(f for f in C.plan(src)["folds"] if f["fold_id"] == C.SRC_FOLD)
        kf, k14 = key_info(p["folds"][0], p["base_strategy"]), key_info(f14, p["base_strategy"])
        if kf["kind"] == "absent" or kf != k14:
            bad.append(f"{run_id}: forward {kf} != f14 {k14}")
        (C.FOLDS_DIR / f"plan_{run_id}.json").write_text(json.dumps(p, indent=1) + "\n")
        out[run_id] = {"class": p["folds"][0]["strategy_class"], "model": kf}
    print(json.dumps(out, indent=1))
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
