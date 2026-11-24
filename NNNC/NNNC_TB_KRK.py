# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 B1-T arm 1 (research/venue_kraken/preregistration_tree.json): the Kraken w_free book with the bb_width sort
replaced by the KRAKEN-native tree's P(BUY) (research/venue_kraken/tree.py):

  entry = the gbb rule's eligibility (guard_metric < 0.3 AND bb_width > 0.035)
          AND tree p_buy >= TREE_CUTS[fold]      (NNNC_TB_KRK_CUTS.py: width_free's share-S rule on the tree score)
  (then BaseStrategy's own volume / rvol / guard gates, as for the width book)

Everything else is NNNC_W_FREE_KRK's (exits, stop, stakes, held-pair add off); ARO's net still loads and predicts for
the exit-side columns (model key = NNNC_W_FREE's). A bar without a tree score does not enter."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import Series

sys.path.append(str(Path(__file__).parent))

from _width_book import WidthBookMixin  # noqa: E402
from NNNC_W_FREE_KRK import NNNC_W_FREE_KRK  # noqa: E402


class NNNC_TB_KRK(NNNC_W_FREE_KRK):
    MODEL_KEY_IGNORED = ("TREE_SIGNALS",)
    TREE_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "kraken_tree"
    _tree_table = None

    def _fold_id(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _tree(self) -> pd.Series:
        if self._tree_table is None:
            t = pd.read_parquet(self.TREE_SIGNALS / f"HGB_{self._fold_id()}.parquet")
            t["date"] = pd.to_datetime(t["date"], utc=True)
            type(self)._tree_table = t.set_index(["pair", "date"])["p_buy"].sort_index()
        return self._tree_table

    def get_entry_conditions(self, dataframe):
        super(WidthBookMixin, self).get_entry_conditions(dataframe)  # predictions (exit side) + model tags; discarded
        from NNNC_TB_KRK_CUTS import TREE_CUTS

        t = self._tree()
        s = t.loc[self.curr_pair] if self.curr_pair in t.index.get_level_values(0) else pd.Series(dtype=float)
        p = np.nan_to_num(pd.to_datetime(dataframe["date"], utc=True).map(s).to_numpy(float), nan=-1.0)
        gm = dataframe["guard_metric"].to_numpy(float)
        bw = dataframe["bb_width"].to_numpy(float)
        m = (gm < self.GBB_GUARD) & (bw > self.GBB_BB_WIDTH) & (p >= TREE_CUTS[self._fold_id()])
        self._st_tags = self._model_tags(m, len(dataframe))
        return Series(m, index=dataframe.index)
