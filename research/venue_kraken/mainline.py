"""073 B4 (preregistration_phaseB.json B4_mainline; specs/073-move-to-kraken T030): mainline Kraken model for a future
dry-run. Engineering, no P&L reading. User 2026-12-04: g03 (the B2-selected label threshold 0.03), queued last.

The model is NNNC_CS_ARO_KN_G03 itself (a mainline class: no MODEL_TRAIN_TIMERANGE), trained by a backtest over
20210101-20260907 on Kraken candles (config_wf_krk.json; scripts/test_strat.sh -f, MLX_SEED=1) -> its weights land at
saved_data/mainline/<shape>/, which config_kraken_dryrun.json (/USD names) resolves to as well (checked 2026-12-04:
both -> lstmraw_gbbpath_g0.03_h48__940917cbb50e835b).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.mainline check   # after training
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.mainline pick    # agree threshold, share 0.5

`pick` applies the B1/B2 rule (research/venue_kraken/retune.pick_for: first bar of each width-book candidate run in the
validation tail of the training window, Kraken candles, threshold at share 0.5) and writes b4_mainline.json. The
class's params file is NOT changed: setting the threshold for a dry-run is part of the dry-run decision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
CLS = "NNNC_CS_ARO_KN_G03"
TRAIN = "20210101-20260907"
CONFIGS = {"train": "user_data/strategies/config/config_wf_krk.json",
           "dryrun": "user_data/strategies/config/config_kraken_dryrun.json"}
OUT = HERE / "b4_mainline.json"
LOG = Path(f"/tmp/b4_train_{CLS}.log")


class _Loc:
    def __init__(self, kind: str, path: str):
        self.kind, self.path = kind, path


def _where(cfg: str) -> _Loc:
    """`python -m Framework.ModelKey where` run from the repo root (freqtrade resolves user_data from the cwd):
    '<class>: <kind> <prefix>__<hash> -> <path>'"""
    import os
    import subprocess

    r = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "Framework.ModelKey", "where", "--strategy", CLS,
                        "--config", cfg], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "user_data/strategies"})
    line = [x for x in r.stdout.splitlines() if x.startswith(f"{CLS}:")]
    if not line:
        return _Loc("unresolved", r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")
    head, path = line[-1].split(" -> ", 1)
    return _Loc(head.split()[1], path.strip())


def check() -> int:
    fails = []
    if not (LOG.is_file() and "Using data directory: user_data/data/kraken_priced" in LOG.read_text(errors="ignore")):
        fails.append(f"training log {LOG} does not show the Kraken data directory")
    loc = {k: _where(c) for k, c in CONFIGS.items()}
    for k, l in loc.items():
        if l.kind != "mainline":
            fails.append(f"{k} config resolves to {l.kind} ({l.path}), not trained mainline weights")
    if len({l.path for l in loc.values()}) != 1:
        fails.append(f"training and dry-run configs resolve to different weights: { {k: l.path for k, l in loc.items()} }")
    man = Path(loc["train"].path).parent / "manifest.json"
    rec = {"pass": not fails, "failures": fails, "class": CLS, "weights": loc["train"].path,
           "manifest": json.loads(man.read_text()) if man.is_file() else None}
    doc = json.loads(OUT.read_text()) if OUT.is_file() else {}
    doc["check"] = rec
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "manifest"}, indent=1))
    return 0 if not fails else 1


def pick() -> int:
    from research.label_screen.pick import p_buy
    from research.venue_kraken.retune import KRK, _kraken_context
    from research.width_relative import pick as WP

    _kraken_context()
    a, b = TRAIN.split("-")
    fold = {"fold_id": "main", "train_start": f"{a[:4]}-{a[4:6]}-{a[6:]}", "train_end": f"{b[:4]}-{b[4:6]}-{b[6:]}",
            "train_timerange": TRAIN, "strategy_class": CLS,
            "test_timerange": f"{b}-20261001"}  # nominal: pick_threshold's leak assertion only; nothing is evaluated
    plan = {"family": "NNNC", "config": CONFIGS["train"], "folds": [fold]}
    frames, _ = WP._frames(plan, "main", 0.0)
    pair, s = next(iter(frames.items()))
    k = pd.read_feather(KRK / f"{pair.replace('/', '_')}-15m.feather")
    k["date"] = pd.to_datetime(k["date"], utc=True)
    d = pd.to_datetime(s["date"].iloc[-1], utc=True)
    if not np.isclose(float(k.loc[k.date == d, "close"].iloc[0]), float(s["close"].iloc[-1]), rtol=1e-9):
        raise RuntimeError(f"frames are not Kraken candles ({pair} {d})")
    score = np.concatenate([p_buy(x[list(WP.PROB)].to_numpy())[WP.run_starts(x["enter_long"].fillna(0).to_numpy() == 1)]
                            for x in frames.values()])
    t, achieved = WP.threshold_for_share(score, 0.5)
    doc = json.loads(OUT.read_text()) if OUT.is_file() else {}
    doc["pick"] = {"threshold": round(float(t), 4), "share": 0.5, "achieved": round(float(achieved), 4),
                   "run_starts": int(len(score)), "tail_start": str(min(x["date"].iloc[0] for x in frames.values())),
                   "tail_end": str(d), "rule": "retune.pick_for (B1/B2), validation tail of the training window",
                   "applied": "not applied to NNNC_CS_ARO_KN_G03.json (dry-run decision)"}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc["pick"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "pick": pick}[sys.argv[1]]())
