# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 g03 + Kraken tree combined sizer (research/venue_kraken/preregistration_g03_tree.json): NNNC_CS_ARO_KN_G03's
book (width-book entries, g03's weights: model key = g03's) with the agree score = mean of g03's p_buy percentile and
the Kraken-native tree's p_buy percentile (user_data/data/kraken_tree/HGB_fNN.parquet, research/venue_kraken/tree.py),
both ranked against the fold's Kraken validation-tail width-book run starts of the same model seed
(user_data/data/kraken_g03tree_s<seed>/MIX_fNN.json, research/venue_kraken/g03_tree.py knots). Threshold at share 0.5
as g03. A bar missing either score reads 0 (disagree)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _mix_sizer import DATA, MixSizerMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03T(MixSizerMixin, NNNC_CS_ARO_KN_G03):
    CMP_TABLES = DATA / "kraken_tree"

    @property
    def MIX_KNOTS(self) -> Path:  # per model seed: the knots rank this seed's p_buy
        return DATA / f"kraken_g03tree_s{int(getattr(self, 'MODEL_SEED', 1))}"
