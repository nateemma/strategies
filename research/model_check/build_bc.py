"""057 groups B / B+ / C (user request 2026-11-18): classes and fold plans for model cards beyond group A.

  B   the 034 label-screen and 035 new-input models, trained on f00-f07 only: their existing plans, late folds
      f08-f14 trained for the card (nothing to build here; the chain passes --folds).
  B+  price-path (non-indicator) labels never trained: NNNC_LB_<TAG> = 034's recipe (LabelParamsMixin on
      NNNC_A_Raw_Open, family pinned to reversion) with another LabelMethod; all 15 folds.
  C   architecture screen: NNNC_AT_<ARCH> = cs_tba's model (ATR triple barrier, volume > 0 rows, ARO's inputs)
      with another ClassifierTypeMLX encoder, model only (no sizer); 3 early + 3 late folds. The LSTM_RAW twin
      NNNC_AT_LSTMRAW must reproduce cs_tba's model keys (the instrument check: only the encoder differs).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.build_bc [--check]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # user_data/strategies
FOLDS = ROOT / "evaluation" / "folds"
NNNC = ROOT / "NNNC"

# B+: tag -> LabelMethod (Framework/TrainingSignals.LabelMethod); defaults of each label function
NEW_LABELS = {"RAF": 5, "MHV": 6, "OPT": 9, "FSH": 10, "LEX": 13}
# C: tag -> ClassifierTypeMLX member (memory-safe at seq_len 16 on 64 GB; ROCKET / Mamba / TSMamba excluded by 018)
ARCHS = {"LSTMRAW": "LSTM_RAW", "TRANSFORMER": "Transformer", "WAVENET": "Wavenet", "TCN": "TCN_FAM",
         "MLP": "MLP", "XLSTM": "XLSTM"}
C_FOLDS = ("f02", "f04", "f06", "f08", "f11", "f14")
B_PLANS = ["ls_bog_es", "ls_fexp_es", "ls_fmae_es", "ls_lmf_es", "ls_mmr_es", "ls_qf_es", "ls_tb_es",
           "ni_ms_bv", "ni_ms_vr", "ni_of_trg", "ni_b32", "ni_null",
           "ni_gbr_ms_bv", "ni_gbr_ms_vr", "ni_gbr_of_trg", "ni_gbr_null"]

HDR = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"

LB = HDR + '''"""057 group B+ (research/model_check/build_bc.py; GENERATED): {tag}, LabelMethod {m}, the label function's
defaults. Everything else is 034's recipe: `NNNC_A_Raw_Open` (ARO) with the family pinned to reversion."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from freqtrade.strategy import DecimalParameter
from LabelParamsMixin import LabelParamsMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open


class NNNC_LB_{tag}(LabelParamsMixin, NNNC_A_Raw_Open):
    MODEL_ENTRY_FAMILY = "reversion"
    TRAINING_TYPE = {m}
    LABEL_PARAMS = {{}}
    LABEL_PARAMS_SELL = None
    prediction_threshold = DecimalParameter(0.0, 1.0, default=0.5, decimals=4, space="buy",
                                            load=True, optimize=False)
'''

AT = HDR + '''"""057 group C (research/model_check/build_bc.py; GENERATED): cs_tba's model (ATR-scaled triple barrier,
rows with volume > 0, ARO's 24 inputs and seq_len) with the {arch} encoder. Model only: ARO's entries, no sizer."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_barrier_label import AtrBarrierLabelMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open
from NNNClassifierMLX import ClassifierTypeMLX


class NNNC_AT_{tag}(AtrBarrierLabelMixin, NNNC_A_Raw_Open):
    TRAIN_ROW_FILTER = (("volume", "gt", 0.0),)
    MODEL_KEY_ATTRIBUTES = ("TRAIN_ROW_FILTER",)
    classifier_type = ClassifierTypeMLX.{arch}
'''


def _derive(template: str, base: str, run_id: str, prefix: str, folds=None) -> dict:
    p = copy.deepcopy(json.loads((FOLDS / f"plan_{template}.json").read_text()))
    p.update(run_id=run_id, base_strategy=base, note=f"057 build_bc.py, derived from plan_{template}.json")
    p.pop("thresholds", None)
    out = []
    for f in p["folds"]:
        if folds and f["fold_id"] not in folds:
            continue
        cls = f"{prefix}_{f['fold_id']}"
        f.update(strategy_class=cls, model_dir=f"user_data/strategies/saved_data/{cls}",
                 arm_tag=f"{run_id}_{f['fold_id']}", status="planned")
        out.append(f)
    p["folds"] = out
    return p


def build() -> list[str]:
    from evaluation.foldplan import validate_plan

    made = []
    for tag, m in NEW_LABELS.items():
        (NNNC / f"NNNC_LB_{tag}.py").write_text(LB.format(tag=tag, m=m))
        made.append(("lb_" + tag.lower(), _derive("ls_qf_es", f"NNNC_LB_{tag}", "lb_" + tag.lower(), f"NNNC_LB_{tag}")))
    for tag, arch in ARCHS.items():
        (NNNC / f"NNNC_AT_{tag}.py").write_text(AT.format(tag=tag, arch=arch))
        made.append(("at_" + tag.lower(),
                     _derive("cs_tba", f"NNNC_AT_{tag}", "at_" + tag.lower(), f"NNNC_AT_{tag}", C_FOLDS)))
    names = []
    for name, p in made:
        errs = validate_plan(p)
        p["validated"], p["validation_errors"] = not errs, errs
        (FOLDS / f"plan_{name}.json").write_text(json.dumps(p, indent=2) + "\n")
        names.append(f"plan_{name}.json{' INVALID ' + str(errs) if errs else ''}")
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    for n in build():
        print(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
