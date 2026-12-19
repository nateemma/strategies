# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_DRA: NNNC_CS_ARO_KN_G03 with the width cut the Kraken dry-run bot used before 2026-12-16 (research/kraken_dryrun/compare.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402
from NNNC_CS_ARO_KN import NNNC_CS_ARO_KN  # noqa: E402


class NNNC_CS_ARO_KN_G03_DRA(NNNC_CS_ARO_KN_G03):
    WIDTH_CUTS = {**NNNC_CS_ARO_KN_G03.WIDTH_CUTS, None: NNNC_CS_ARO_KN.WIDTH_CUTS["20210101-20260614"]}
