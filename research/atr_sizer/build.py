"""056i: per-fold ATR cuts, the three arm classes and their fold plans (preregistration.json). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.build [--b150 | --filter | --rtilt | --brk | --bwf]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from research.zlema_oracle import predict as P
from research.zlema_target import innov as I
from research.zlema_target import sizer as S
from research.zlema_target.build import FOLDS, STRAT

HERE = Path(__file__).resolve().parent
SRC = "plan_tgt_raw16.json"
CONFIG = "user_data/strategies/config/config_wf_w15.json"
SOURCE = "NNP_TGT_RAW16"
#: run id -> (class, folds, extra class body)
RUNS = {
    "atr_neutral_w15": ("NNP_TGT_RAW16_ATR_NEUTRAL", ("f00", "f08"), "    ATR_WEIGHTS = (1.0, 1.0)\n"),
    "atr_w15": ("NNP_TGT_RAW16_ATR", tuple(f"f{i:02d}" for i in range(2, 15)), ""),
    "atr_placebo_w15": ("NNP_TGT_RAW16_ATR_PLACEBO", tuple(f"f{i:02d}" for i in range(2, 15)),
                        '    ATR_SOURCE = "placebo"\n'),
}


B150 = "user_data/strategies/config/config_wf_b150w.json"
FOLDS_J = tuple(f"f{i:02d}" for i in range(2, 15))
#: 056j (preregistration_b150.json): run id -> (class, folds, extra class body), all on B150
RUNS_B150 = {
    "ctl_b150": ("NNP_TGT_RAW16_ATR_CTL_B150", FOLDS_J, "    ATR_WEIGHTS = (1.0, 1.0)\n"),
    "atr_b150": ("NNP_TGT_RAW16_ATR_B150", FOLDS_J, ""),
    **{f"pl{k:02d}_b150": (f"NNP_TGT_RAW16_ATR_PL{k:02d}_B150", FOLDS_J,
                           f'    ATR_SOURCE = "placebo"\n    ATR_PLACEBO_SEED = {100 + k}\n') for k in range(1, 11)},
}

#: 056k (preregistration_filter.json): ATR% as a filter, all on B150; control = 056j ctl_b150
RUNS_F150 = {
    "atrf_b150": ("NNP_TGT_RAW16_ATRF_B150", FOLDS_J, "    ATR_WEIGHTS = (1.0, 0.0)\n"),
    **{f"plf{k:02d}_b150": (f"NNP_TGT_RAW16_ATRF_PL{k:02d}_B150", FOLDS_J,
                            f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "placebo"\n    ATR_PLACEBO_SEED = {100 + k}\n')
       for k in range(1, 11)},
}

RT = 'str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "results" / "r_table.feather")'
#: 056l (preregistration_rtilt.json): ATR filter x R' tilt vs ATR filter x hash tilt, all on B150
RUNS_R150 = {
    "rt_b150": ("NNP_TGT_RAW16_RT_B150", FOLDS_J,
                f'    ATR_WEIGHTS = (1.0, 0.0)\n    R_SOURCE = "table"\n    R_TABLE = {RT}\n'),
    **{f"rtp{k:02d}_b150": (f"NNP_TGT_RAW16_RT_PL{k:02d}_B150", FOLDS_J,
                            f'    ATR_WEIGHTS = (1.0, 0.0)\n    R_SOURCE = "placebo"\n    R_PLACEBO_SEED = {200 + k}\n')
       for k in range(1, 11)},
}

#: 056o (preregistration_bwf.json): bb_width median filter vs ten 0.37-share hash filters, on B150; cuts = bw_cuts.json
RUNS_W150 = {
    "bwf_b150": ("NNP_TGT_RAW16_BWF_B150", FOLDS_J, '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw"\n'),
    **{f"plw{k:02d}_b150": (f"NNP_TGT_RAW16_BWF_PL{k:02d}_B150", FOLDS_J,
                            f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "placebo"\n    ATR_PLACEBO_SHARE = 0.37\n'
                            f'    ATR_PLACEBO_SEED = {300 + k}\n') for k in range(1, 11)},
}

#: 056n (preregistration_brk.json): breakout_gbb arms (hand-written classes, no mixin), on B150
RUNS_BRK = {"brk_b150": ("NNP_TGT_RAW16_BRK", FOLDS_J, None), "brkt_b150": ("NNP_TGT_RAW16_BRKT", FOLDS_J, None)}


def cuts() -> dict:
    """MODEL_TRAIN_TIMERANGE -> median atr_pct_roll over 055 nnp candidates dated < test_start - 16 bars."""
    d, _ = S.frame()
    src = json.loads((FOLDS / SRC).read_text())
    win = P.windows("nnp")
    purge = pd.Timedelta(minutes=15 * I.H)
    out = {}
    for f in src["folds"]:
        a = win[f["fold_id"]][0]
        v = d.loc[d["date"] < a - purge, "atr_pct_roll"].dropna()
        out[f["train_timerange"]] = round(float(v.median()), 8) if len(v) else None
    return out


def write_class(cls: str, body: str, cut: dict, rid: str) -> None:
    log = f'str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "{rid}.jsonl")'
    cd = "{\n" + "".join(f"        {k!r}: {v!r},\n" for k, v in cut.items()) + "    }"
    (STRAT / "NNPredict" / f"{cls}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""056i arm {rid}: tgt_raw16 with the ATR% stake tilt (research/atr_sizer/build.py; GENERATED)."""\n\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        "from _atr_sizer import AtrSizerMixin  # noqa: E402\nfrom NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402\n\n\n"
        f"class {cls}(AtrSizerMixin, NNP_TGT_RAW16):\n    ATR_CUTS = {cd}\n    ATR_LOG = {log}\n{body}")


def plan(rid: str, cls: str, folds: tuple, config: str = CONFIG) -> dict:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / SRC).read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors")}
    p.update(run_id=rid, base_strategy=cls, derived_from=SRC, config=config, model_source=SOURCE,
             note=f"056i ATR sizer arm {rid} on tgt_raw16's own weights (research/atr_sizer/preregistration.json)")
    p["folds"] = [{**{k: f[k] for k in ("fold_id", "train_start", "train_end", "test_start", "test_end",
                                         "test_timerange", "test_days", "train_timerange")},
                   "strategy_class": f"{cls}_{f['fold_id']}",
                   "model_dir": f"user_data/strategies/saved_data/{SOURCE}_{f['fold_id']}",
                   "arm_tag": f"{rid}_{f['fold_id']}", "status": "planned"}
                  for f in sp["folds"] if f["fold_id"] in folds]
    err = validate_plan(p)
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    p["validated"], p["validation_errors"] = True, []
    return p


def bw_cuts() -> dict:
    """056o: 056m's per-fold bb_width cuts (verdict_bbw.json), keyed by MODEL_TRAIN_TIMERANGE."""
    bw = json.loads((HERE / "verdict_bbw.json").read_text())["bw_cuts"]
    src = json.loads((FOLDS / SRC).read_text())
    return {f["train_timerange"]: bw.get(f["fold_id"]) for f in src["folds"]}


def main_b150(runs: dict, cut: dict | None = None) -> int:
    cut = cut or json.loads((HERE / "cuts.json").read_text())     # 056i's cuts, unchanged
    for rid, (cls, folds, body) in runs.items():
        write_class(cls, body, cut, rid)
        p = plan(rid, cls, folds, B150)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print(rid, cls, len(p["folds"]))
    return 0


def main() -> int:
    if "--b150" in sys.argv:
        return main_b150(RUNS_B150)
    if "--filter" in sys.argv:
        return main_b150(RUNS_F150)
    if "--rtilt" in sys.argv:
        return main_b150(RUNS_R150)
    if "--bwf" in sys.argv:
        cut = bw_cuts()
        (HERE / "bw_cuts.json").write_text(json.dumps(cut, indent=1) + "\n")
        return main_b150(RUNS_W150, cut)
    if "--brk" in sys.argv:
        for rid, (cls, folds, _) in RUNS_BRK.items():
            (FOLDS / f"plan_{rid}.json").write_text(json.dumps(plan(rid, cls, folds, B150), indent=1) + "\n")
            print(rid, cls)
        return 0
    cut = cuts()
    (HERE / "cuts.json").write_text(json.dumps(cut, indent=1) + "\n")
    (HERE / "logs").mkdir(exist_ok=True)
    for rid, (cls, folds, body) in RUNS.items():
        write_class(cls, body, cut, rid)
        p = plan(rid, cls, folds)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print(rid, cls, [f["fold_id"] for f in p["folds"]])
    print(json.dumps(cut, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
