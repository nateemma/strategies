# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_Y22 with the rolling-vol stake (NNNC/_rolling_sizer.py)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from _rolling_sizer import RollingVolSizerMixin
from NNNC_CS_ARO_Y22 import NNNC_CS_ARO_Y22


class NNNC_CS_ARO_RV_Y22(RollingVolSizerMixin, NNNC_CS_ARO_Y22):
    pass
