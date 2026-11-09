# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The width book in 2022 (feature 044, DESCRIPTIVE): Y22ARO's model (trained 2023-01-02 to 2026-09-07,
after the test era) with the width book's latest walk-forward cut (f14's) for all four quarters, as
NNNC_CS_ARO_Y22 did. The model feeds exit-side columns only."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_W_FREE_Y22(NNNC_W_FREE):
    WIDTH_CUTS = {**NNNC_W_FREE.WIDTH_CUTS, "20230102-20260907": NNNC_W_FREE.WIDTH_CUTS["20210101-20260614"]}
