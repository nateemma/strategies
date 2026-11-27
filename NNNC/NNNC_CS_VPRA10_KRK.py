# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken candidate stack placebo 10 (preregistration_stack.json): all3k book, whole signal runs vetoed at random at the real veto's share."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_VETOR_ALL3K_KRK import NNNC_CS_VETOR_ALL3K_KRK  # noqa: E402


class NNNC_CS_VPRA10_KRK(NNNC_CS_VETOR_ALL3K_KRK):
    VETO_SEED = 10
