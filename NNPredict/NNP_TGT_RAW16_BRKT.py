# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056n arm: tgt_raw16 on the momentum trigger breakout_gbb (triggers) with the 024 momentum exits (research/atr_sizer/preregistration_brk.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_BRKT(NNP_TGT_RAW16):
    ENTRY_MODE = "triggers"
    TRIGGER_NAME = "breakout_gbb"
    FAMILY_EXIT_OVERRIDES = {"momentum": {"take_profit": 10.0, "unclog_12h_hours": 24.0}}
