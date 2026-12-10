# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 g03 + tree study, TREE-ONLY comparator (research/venue_kraken/preregistration_g03_tree.json): g03's book with the
agree score = the Kraken-native tree's p_buy alone (user_data/data/kraken_tree/HGB_fNN.parquet); threshold at share
0.5 on the fold's Kraken validation-tail run starts. g03's model is loaded but does not set the stake."""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))

from _mix_sizer import DATA, MixSizerMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03TO(MixSizerMixin, NNNC_CS_ARO_KN_G03):
    CMP_TABLES = DATA / "kraken_tree"

    def sizer_score(self, dataframe):
        p = self._composite(dataframe)
        dataframe["sizer_score"] = p
        return np.nan_to_num(p, nan=0.0)
