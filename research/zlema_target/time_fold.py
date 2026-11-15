"""056: time one fold's TRAINING only (no evaluation, so no P&L is seen before registration).

    zsh -ic 'cd user_data/strategies && PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.time_fold tgt_zl24_16 f00'
"""
import json
import sys
import time

from research.zlema_target.build import FOLDS

sys.path.insert(0, str(FOLDS.parent))
import run_folds as R  # noqa: E402


def main(rid: str, fid: str) -> int:
    p = json.loads((FOLDS / f"plan_{rid}.json").read_text())
    f = next(x for x in p["folds"] if x["fold_id"] == fid)
    R.generate_fold(f, p["base_strategy"], p["family"], None, seed=1)
    if R.fold_has_model(f, p["base_strategy"], p["config"], 1):
        print("model already present; nothing to time")
        return 1
    t = time.time()
    R.train_fold(f, p["family"], 1, p["config"])
    ok = R.fold_has_model(f, p["base_strategy"], p["config"], 1)
    print(json.dumps({"rid": rid, "fold": fid, "train_timerange": f["train_timerange"], "model_ok": ok,
                      "train_minutes": round((time.time() - t) / 60, 1)}))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
