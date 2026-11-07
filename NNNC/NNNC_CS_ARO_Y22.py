# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""cs_aro in 2022 (research/rules_sandbox/nnnc_first_uses.json round_5 confirmation, descriptive): Y22ARO's model
(trained 2023-01-02 to 2026-09-07) as the width book's sizer, width cut = f14's (the latest walk-forward cut)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO


class NNNC_CS_ARO_Y22(NNNC_CS_ARO):
    WIDTH_CUTS = {**NNNC_CS_ARO.WIDTH_CUTS, "20230102-20260907": NNNC_CS_ARO.WIDTH_CUTS["20210101-20260614"]}
