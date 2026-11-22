# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""068 third window: the combined sizer on the 2022 quarters (research/wsizer/combo_y22.py; GENERATED, preregistration_combo_y22.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _combo_sizer import ComboSizerMixin  # noqa: E402
from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402


class NNNC_RS_COMBO_Y22(ComboSizerMixin, NNNC_W_FREE_Y22):
    SCORE_SOURCE = "table"
    SCORE_TABLE = "research/wfilter/results/scores_raw8_xa_y22.feather"
    SCORE_THRESHOLDS = {'20230102-20260907': 0.2319128419732982}
    SCORE2_TABLE = "research/wfilter/results/scores_cbgap_y22.feather"
    SCORE2_THRESHOLDS = {'20230102-20260907': 0.00034099548410715386}
