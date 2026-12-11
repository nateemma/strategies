# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03 for the f15 blind fold (research/forward_f15/f15.py; GENERATED): WIDTH_CUTS gains the f15 training
window's cut (f14's matched cut, causal); nothing else differs (model key = NNNC_CS_ARO_KN_G03's)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_F15(NNNC_CS_ARO_KN_G03):
    WIDTH_CUTS = {**NNNC_CS_ARO_KN_G03.WIDTH_CUTS, '20210101-20260907': 0.09443291685409393}
