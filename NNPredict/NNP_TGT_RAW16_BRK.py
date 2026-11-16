# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056n arm: tgt_raw16 on the momentum trigger breakout_gbb (trigger_and_model) with the 024 momentum exits (research/atr_sizer/preregistration_brk.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_BRK(NNP_TGT_RAW16):
    ENTRY_MODE = "trigger_and_model"
    TRIGGER_NAME = "breakout_gbb"
    MODEL_ENTRY_FAMILY = "momentum"     # amendment 1: trigger_and_model tags entries by this family
    FAMILY_EXIT_OVERRIDES = {"momentum": {"take_profit": 10.0, "unclog_12h_hours": 24.0}}
