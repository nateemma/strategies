# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Head sizer study (research/head_sizer/nnmt2/): `NNNC_CS_HGB`'s score lookup pointed at NNMT2's stacked signal head p_buy (p_signal_buy of MT2_fNN; specs/041)
(user_data/data/head_sizer_nnmt2/HGB_fNN.parquet, research/head_sizer/signals.py).
Entries, weights (model key = cs_aro's), stakes and the 0.5-share threshold rule are cs_aro's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_HGB import NNNC_CS_HGB


class NNNC_CS_NNMT2(NNNC_CS_HGB):
    HGB_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "head_sizer_nnmt2"
