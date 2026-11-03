"""041 follow-up: NNMT2_LR_RI_TBA's labels on one fold's training frames (no training). On all 10 config_wf pairs:
the signal label equals the 037 cache's label:tbatr_buy (2 where 1, 0 where 0, 1 where NaN) on every shared bar past
the ATR warm-up with a full horizon; every other head equals NNMT2_LR_RI's labels row for row (--cls
NNMT2_LR_RI_TBA_BT: the trading head equals NNMT2_LR_RI's trading label != hold; --cls NNMT2_LR_RI_TBA_BT_DIR:
the same, and the signal label is 1 / 0 / -1 (masked) where the cache has 1 / 0 / NaN; --cls NNMT2_LR_RI_TBA_DIR:
that signal label, every other head as NNMT2_LR_RI; --cls NNMT2_LR_RI_TBE: the _BT_DIR checks, and the hit head is 1
exactly where the cache label is not NaN); model key distinct.
Writes research/nnmt2/instrument_<tba|tba_bt|tba_bt_dir>_<fold>.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.instrument_tba --fold f00 [--cls NNMT2_LR_RI_TBA_BT]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from research.nnmt2.instrument import HERE, STRAT, _frames

WARMUP = 200  # bars: the frame's ATR (Wilder EWM from the frame start) has converged to the cache's


def main(argv=None) -> int:
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK
    from NNMT2_LR_RI import NNMT2_LR_RI
    from NNMT2_LR_RI_TBA import NNMT2_LR_RI_TBA
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT
    from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR
    from NNMT2_LR_RI_TBA_DIR import NNMT2_LR_RI_TBA_DIR
    from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE
    from research.indicator_screen import harvest as H

    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="f00")
    ap.add_argument("--cls", default="NNMT2_LR_RI_TBA", choices=["NNMT2_LR_RI_TBA", "NNMT2_LR_RI_TBA_BT",
                                                                     "NNMT2_LR_RI_TBA_BT_DIR", "NNMT2_LR_RI_TBA_DIR",
                                                                     "NNMT2_LR_RI_TBE"])
    a = ap.parse_args(argv)
    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_mt_lr_ri.json").read_text())
    fold = next(f for f in plan["folds"] if f["fold_id"] == a.fold)
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    strat, frames = _frames(fold["strategy_class"], fold["train_timerange"], pairs)
    hz = int(NNMT2_LR_RI_TBA.SIGNAL_TBATR["horizon"])
    res, ok = {"fold": a.fold, "per_pair": {}}, True
    for p, df in frames.items():
        out = {}
        for cls in (NNMT2_LR_RI, {"NNMT2_LR_RI_TBA": NNMT2_LR_RI_TBA, "NNMT2_LR_RI_TBA_BT": NNMT2_LR_RI_TBA_BT,
                                    "NNMT2_LR_RI_TBA_BT_DIR": NNMT2_LR_RI_TBA_BT_DIR,
                                    "NNMT2_LR_RI_TBA_DIR": NNMT2_LR_RI_TBA_DIR,
                                    "NNMT2_LR_RI_TBE": NNMT2_LR_RI_TBE}[a.cls]):
            s = cls.__new__(cls)
            s.__dict__.update(strat.__dict__)
            s.dbg_curr_df = df.copy()
            out[cls.__name__] = s.get_training_labels(df.copy())
        new, old = out[a.cls], dict(out["NNMT2_LR_RI"])
        if "_BT" in a.cls or a.cls.endswith("_TBE"):
            old["trading"] = (np.asarray(old["trading"]) != 1).astype(int)
        n = len(new["signal"])
        frame = df.iloc[len(df) - n:].reset_index(drop=True)
        dates = pd.to_datetime(frame["date"], utc=True)
        c = H.read_cache(p, ["label:tbatr_buy"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        ref = c.set_index("date")["label:tbatr_buy"].reindex(dates).to_numpy(float)
        idx = np.arange(n)
        m = (idx >= WARMUP) & (idx < n - hz) & dates.isin(c["date"]).to_numpy()
        if a.cls.endswith(("_DIR", "_TBE")):
            exp = np.where(np.isnan(ref), -1, np.where(ref > 0.5, 1, 0))
            classes = (("down", 0), ("up", 1), ("masked", -1))
        else:
            exp = np.where(np.isnan(ref), 1, np.where(ref > 0.5, 2, 0))
            classes = (("sell", 0), ("hold", 1), ("buy", 2))
        sig = np.asarray(new["signal"])
        r = {"rows": n, "signal_compared": int(m.sum()), "signal_mismatches": int(np.sum(sig[m] != exp[m])),
             "signal_shares": {k: round(float(np.mean(sig == v)), 4) for k, v in classes},
             "other_head_mismatches": {h: int(np.sum(np.asarray(new[h]) != np.asarray(old[h])))
                                       for h in new if h not in ("signal", "hit")}}
        if "hit" in new:  # a barrier is reached <=> the cache label is not NaN
            hit = np.asarray(new["hit"])
            r["hit_mismatches"] = int(np.sum(hit[m] != (~np.isnan(ref[m])).astype(int)))
            r["hit_share"] = round(float(np.mean(hit)), 4)
        r["pass"] = r["signal_mismatches"] == 0 and not any(r["other_head_mismatches"].values()) \
            and not r.get("hit_mismatches", 0)
        ok &= r["pass"]
        res["per_pair"][p] = r
        print(p, json.dumps(r), flush=True)
    cfg = load_config(STRAT / "config" / "config_wf.json")
    strict = os.environ.pop("FT_MODEL_EVAL_STRICT", None)  # no weights yet
    hashes = {}
    for nm in ("NNMT2_LR_RI_TBE", "NNMT2_LR_RI_TBA_DIR", "NNMT2_LR_RI_TBA_BT_DIR", "NNMT2_LR_RI_TBA_BT", "NNMT2_LR_RI_TBA", "NNMT2_LR_RI", "NNMT_LR_RI"):
        k0 = load_strategy_class(nm)
        k = type(f"{nm}_k", (k0,), {"MODEL_TRAIN_TIMERANGE": "20210101-20230101", "MODEL_SEED": 1,
                                    "__module__": k0.__module__})
        hashes[nm] = MK.locate_for(k, cfg, k.__name__).hash
    if strict is not None:
        os.environ["FT_MODEL_EVAL_STRICT"] = strict
    res["keys"] = {"hashes": hashes, "pass": len(set(hashes.values())) == len(hashes)}
    res["pass"] = bool(ok and res["keys"]["pass"])
    (HERE / f"instrument_{a.cls.replace('NNMT2_LR_RI_', '').lower()}_{a.fold}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"pass": res["pass"], "keys": res["keys"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
