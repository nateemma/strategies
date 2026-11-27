# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""calib_sizer veto arm, run level (preregistration_veto_arm.json amendment_2): a whole signal run is vetoed iff the
Kraken tree p_buy at its first bar is below the fold's cut."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_VETO_KRK import NNNC_CS_VETO_KRK  # noqa: E402


class NNNC_CS_VETOR_KRK(NNNC_CS_VETO_KRK):
    VETO_RUNS = True
