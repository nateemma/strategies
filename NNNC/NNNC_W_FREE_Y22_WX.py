# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Width-expansion oracle (feature 044) on the 2022 width book (NNNC_W_FREE_Y22). See NNNC_W_FREE_WX."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from utils.LeakOracle import LeakOracleMixin  # noqa: E402
from NNNC_W_FREE_WX import SIGNAL  # noqa: E402  (registers the signal)
from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402


class NNNC_W_FREE_Y22_WX(LeakOracleMixin, NNNC_W_FREE_Y22):
    LEAK_SIGNAL = SIGNAL
    WIDTH_EXPANSION_K = 1.0
    MODEL_KEY_IGNORED = ("WIDTH_EXPANSION_K",)
