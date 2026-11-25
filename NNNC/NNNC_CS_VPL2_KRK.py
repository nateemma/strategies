# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""calib_sizer veto arm placebo 2 (research/calib_sizer/preregistration_veto_arm.json): random veto at the real veto's share."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_VETO_KRK import NNNC_CS_VETO_KRK  # noqa: E402


class NNNC_CS_VPL2_KRK(NNNC_CS_VETO_KRK):
    VETO_SEED = 2
