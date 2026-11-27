# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken candidate stack (research/calib_sizer/preregistration_stack.json): the run-level tree veto
(NNNC_CS_VETOR_KRK) on the all3k stake (NNNC_CS_ARO_ALL3K_KRK)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_ALL3K_KRK import NNNC_CS_ARO_ALL3K_KRK  # noqa: E402
from NNNC_CS_VETOR_KRK import NNNC_CS_VETOR_KRK  # noqa: E402


class NNNC_CS_VETOR_ALL3K_KRK(NNNC_CS_VETOR_KRK, NNNC_CS_ARO_ALL3K_KRK):
    pass
