"""072 Kraken price test (research/venue_kraken/preregistration.json): NNNC_MLX unchanged, under its own name so the
binance.us control re-run (config_wf.json) has its own fold classes and records. Model key = NNNC_MLX's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_MLX import NNNC_MLX  # noqa: E402


class NNNC_MLX_BUS(NNNC_MLX):
    pass
