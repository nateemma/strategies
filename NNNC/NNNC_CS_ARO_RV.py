# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""cs_aro with the rolling-vol stake (NNNC/_rolling_sizer.py; research/rules_sandbox/nnnc_first_uses.json round_5)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from _rolling_sizer import RollingVolSizerMixin
from NNNC_CS_ARO import NNNC_CS_ARO


class NNNC_CS_ARO_RV(RollingVolSizerMixin, NNNC_CS_ARO):
    pass
