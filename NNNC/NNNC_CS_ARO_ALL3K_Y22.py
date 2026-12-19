# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_ALL3K_Y22: all3k (stake up to 3,000 / the fillable cap) in 2022, with NNNC_CS_ARO_Y22's width cut for the
2023-26-trained model (085, research/venue_global/books.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_ALL3K import NNNC_CS_ARO_ALL3K  # noqa: E402
from NNNC_CS_ARO_Y22 import NNNC_CS_ARO_Y22  # noqa: E402


class NNNC_CS_ARO_ALL3K_Y22(NNNC_CS_ARO_ALL3K):
    WIDTH_CUTS = NNNC_CS_ARO_Y22.WIDTH_CUTS
