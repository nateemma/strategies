# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Head sizer study (research/head_sizer/flmix/): `NNNC_CS_HGB`'s score lookup pointed at an equal-weight ECDF mix of ARO's p_buy and the heads-trained NNMT's flow-head 'not neutral' probability
(user_data/data/head_sizer_flmix/HGB_fNN.parquet, research/head_sizer/signals.py).
Entries, weights (model key = cs_aro's), stakes and the 0.5-share threshold rule are cs_aro's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_HGB import NNNC_CS_HGB


class NNNC_CS_FLMIX(NNNC_CS_HGB):
    HGB_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "head_sizer_flmix"
