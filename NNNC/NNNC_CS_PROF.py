# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Head sizer study (research/head_sizer/prof/): `NNNC_CS_HGB`'s score lookup pointed at the heads-trained NNMT's profit-head 'not neutral' probability (1 - p_profit_neutral)
(user_data/data/head_sizer_prof/HGB_fNN.parquet, research/head_sizer/signals.py).
Entries, weights (model key = cs_aro's), stakes and the 0.5-share threshold rule are cs_aro's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_HGB import NNNC_CS_HGB


class NNNC_CS_PROF(NNNC_CS_HGB):
    HGB_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "head_sizer_prof"
