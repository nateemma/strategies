"""057e arms (preregistration.json): build classes + plans; --run runs them one process at a time (strict).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.entry_q90.arms          # build
    zsh -ic '... -m research.entry_q90.arms --run'                                     # backtest
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from research.atr_sizer import forward as FW
from research.atr_sizer.build import B150, FOLDS_J, SOURCE, plan
from research.model_check.core.busy import require_heavy_ok
from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS, STRAT

HERE = Path(__file__).resolve().parent
PREREG = HERE / "preregistration.json"
CUTS = json.loads((HERE / "cuts.json").read_text())["cuts"]
CUT = '    Q90_SOURCE = "cut"\n'
HOLD = "    HOLD_BARS = 16\n"
RUNS = {
    "nuq_b150": ("NNP_TGT_RAW16_NUQ_B150", ("f08",), ""),
    "q90_b150": ("NNP_TGT_RAW16_Q90_B150", FOLDS_J, CUT),
    **{f"plq{k:02d}_b150": (f"NNP_TGT_RAW16_PLQ{k:02d}_B150", FOLDS_J,
                            f'    Q90_SOURCE = "placebo"\n    Q90_PLACEBO_SEED = {800 + k}\n') for k in range(1, 11)},
    "q90h_b150": ("NNP_TGT_RAW16_Q90H_B150", FOLDS_J, CUT + HOLD),
    **{f"plh{k:02d}_b150": (f"NNP_TGT_RAW16_PLH{k:02d}_B150", FOLDS_J,
                            f'    Q90_SOURCE = "placebo"\n    Q90_PLACEBO_SEED = {810 + k}\n' + HOLD) for k in range(1, 11)},
}
F15 = {"q9015": ("NNP_TGT_RAW16_F15_Q90", CUT), "q90h15": ("NNP_TGT_RAW16_F15_Q90H", CUT + HOLD)}
#: 057f (preregistration_keepstop.json): hold-16 that keeps the strategy's stop; `--keepstop` builds / runs only these
KEEP = HOLD + "    HOLD_KEEP_STOP = True\n"
RUNS_K = {
    "q90k_b150": ("NNP_TGT_RAW16_Q90K_B150", FOLDS_J, CUT + KEEP),
    **{f"plk{k:02d}_b150": (f"NNP_TGT_RAW16_PLK{k:02d}_B150", FOLDS_J,
                            f'    Q90_SOURCE = "placebo"\n    Q90_PLACEBO_SEED = {830 + k}\n' + KEEP) for k in range(1, 11)},
}
F15_K = {"q90k15": ("NNP_TGT_RAW16_F15_Q90K", CUT + KEEP)}
#: 057g (preregistration_confirm.json): 2nd-consecutive-bar confirmation on the q90 entry; strategy exits
CONF = "    Q90_CONFIRM = 2\n"
RUNS_C = {
    "q90c_b150": ("NNP_TGT_RAW16_Q90C_B150", FOLDS_J, CUT + CONF),
    **{f"pcc{k:02d}_b150": (f"NNP_TGT_RAW16_PCC{k:02d}_B150", FOLDS_J,
                            f'    Q90_SOURCE = "placebo"\n    Q90_PLACEBO_SHARE = 0.2134\n    Q90_PLACEBO_SEED = {840 + k}\n'
                            + CONF) for k in range(1, 11)},
}
F15_C = {"q90c15": ("NNP_TGT_RAW16_F15_Q90C", CUT + CONF)}
if "--confirm" in sys.argv:
    RUNS, F15, PREREG = RUNS_C, F15_C, HERE / "preregistration_confirm.json"
if "--keepstop" in sys.argv:
    RUNS, F15, PREREG = RUNS_K, F15_K, HERE / "preregistration_keepstop.json"


def write_class(cls: str, body: str, rid: str) -> None:
    log = f'str(Path(__file__).resolve().parents[1] / "research" / "entry_q90" / "logs" / "{rid}.jsonl")'
    (STRAT / "NNPredict" / f"{cls}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""057e arm {rid} (research/entry_q90/arms.py; GENERATED)."""\n\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        "from _atr_sizer import AtrSizerMixin  # noqa: E402\nfrom _q90_entry import Q90EntryMixin  # noqa: E402\n"
        "from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402\n\n\n"
        f"class {cls}(Q90EntryMixin, AtrSizerMixin, NNP_TGT_RAW16):\n    ATR_WEIGHTS = (1.0, 1.0)\n    ATR_LOG = {log}\n"
        f"    Q90_CUTS = {CUTS!r}\n{body}")


def build() -> int:
    (HERE / "logs").mkdir(exist_ok=True)
    for rid, (cls, folds, body) in RUNS.items():
        write_class(cls, body, rid)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(plan(rid, cls, folds, B150), indent=1) + "\n")
        print(rid, cls, len(folds))
    for rid, (cls, body) in F15.items():
        write_class(cls, body, rid)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(FW.plan(rid, cls, B150, SOURCE), indent=1) + "\n")
        print(rid, cls)
    return 0


def keys_match() -> list[str]:
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    cfg = load_config(zo.ROOT / B150)
    want = MK.locate_for(load_strategy_class(SOURCE), cfg).hash
    bad = []
    for cls in [c for c, _, _ in RUNS.values()] + [c for c, _ in F15.values()]:
        if MK.locate_for(load_strategy_class(cls), cfg).hash != want:
            bad.append(cls)
    return bad


def run() -> int:
    require_heavy_ok(PREREG)
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        print("REFUSED: FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic`")
        return 2
    bad = keys_match()
    if bad:
        print(f"REFUSED: model key differs from {SOURCE} for {bad}")
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    for rid in [*RUNS, *F15]:
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(zo.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(zo.ROOT))], cwd=zo.ROOT, env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(run() if "--run" in sys.argv else build())
