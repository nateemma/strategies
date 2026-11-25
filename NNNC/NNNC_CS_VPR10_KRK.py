# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""calib_sizer veto arm run-level placebo 10 (preregistration_veto_arm.json amendment_1): whole signal runs vetoed at random at the real veto's share."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_VETO_KRK import NNNC_CS_VETO_KRK  # noqa: E402


class NNNC_CS_VPR10_KRK(NNNC_CS_VETO_KRK):
    VETO_SEED = 10
    VETO_RUNS = True
