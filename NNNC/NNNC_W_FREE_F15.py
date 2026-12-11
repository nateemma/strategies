# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_W_FREE for the f15 blind fold (research/forward_f15/f15.py; GENERATED): WIDTH_CUTS gains the f15 training
window's cut (w_free rule); nothing else differs (model key = NNNC_W_FREE's)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_W_FREE_F15(NNNC_W_FREE):
    WIDTH_CUTS = {**NNNC_W_FREE.WIDTH_CUTS, '20210101-20260907': 0.0846835797965541}
