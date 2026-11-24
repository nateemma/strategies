# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 B1-T arm 2 (research/venue_kraken/preregistration_tree.json): `NNNC_CS_HGB`'s score-file sizer on the Kraken
cs_aro book, reading the KRAKEN-native tree (ARO's 24 inputs and label on Kraken candles; research/venue_kraken/tree.py)
from user_data/data/kraken_tree/HGB_fNN.parquet. Entries, ARO's weights (model key = cs_aro's), stakes and the 0.5-share
threshold rule are krk_cs_aro's; only the sizer score differs."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_HGB import NNNC_CS_HGB  # noqa: E402


class NNNC_CS_TREE_KRK(NNNC_CS_HGB):
    HGB_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "kraken_tree"
