# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The NNPredict band-width filter book (`NNP_TGT_RAW16_BWF_B150`) with its cut learned in training instead of set by hand for each period
(specs/125-learned-width-numbers). Settings file: config/config_wf_b150w.json (its ten coins). See NNPredict/README.md."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from _learned_cut import LearnedCutMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNPredict_Width(LearnedCutMixin, AtrSizerMixin, NNP_TGT_RAW16):
    ATR_WEIGHTS = (1.0, 0.0)              # wide bars at the full stake, the rest not at all
    ATR_SOURCE = "bbw"
