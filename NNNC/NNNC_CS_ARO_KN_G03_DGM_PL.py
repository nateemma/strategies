# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""placebo base for arm 'market': random downgrade at the arm's realised share (research/kraken_dg/dg.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _dg_sizer import DowngradeMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_DGM_PL(DowngradeMixin, NNNC_CS_ARO_KN_G03):
    DG_RULE = 'placebo'
    DG_SHARE_MODULE = 'NNNC_CS_ARO_KN_G03_DGM_PL_SHARE'
