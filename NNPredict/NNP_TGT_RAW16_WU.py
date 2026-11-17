# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 M3: tgt_raw16 inference with a 4,096-bar warm-up on the SAME weights (research/model_check/preregistration_warmup.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_WU(NNP_TGT_RAW16):
    startup_candle_count = 4096
    MODEL_TRAINED_WITH = {"startup_candle_count": 64}  # the weights were trained with the base warm-up
