# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_Y22: 082 2022 check (research/kraken_hold/y22.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_Y22(NNNC_CS_ARO_KN_G03):
    WIDTH_CUTS = {**NNNC_CS_ARO_KN_G03.WIDTH_CUTS, '20230102-20260907': 0.09443291685409393}  # g03's cut for a model trained to 2026-09-07
