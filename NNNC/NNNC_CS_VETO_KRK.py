# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""calib_sizer veto arm (research/calib_sizer/preregistration_veto_arm.json): krk_cs_aro's book (two-level agree sizer,
ARO weights, model key = cs_aro's) with entries VETOED where the Kraken-native tree's p_buy at the signal bar is below
the fold's cut (NNNC_CS_VETO_KRK_CUTS.py: isotonic fit of trade return on the tree score over the prior folds' trades,
cut = its zero crossing). A bar without a tree score is not vetoed. VETO_SEED set -> the random-veto placebo: veto
iff sha256('seed|pair|date') as a uniform < the fold's real veto share instead."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KRK import NNNC_CS_ARO_KRK  # noqa: E402


class NNNC_CS_VETO_KRK(NNNC_CS_ARO_KRK):
    MODEL_KEY_IGNORED = ("TREE_SIGNALS", "VETO_SEED", "VETO_RUNS")
    TREE_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "kraken_tree"
    VETO_SEED = None
    VETO_RUNS = False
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
            type(self)._tree_table = t.drop_duplicates(["pair", "date"]).set_index(["pair", "date"])["p_buy"].sort_index()
        return self._tree_table

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        from NNNC_CS_VETO_KRK_CUTS import VETO_CUTS, VETO_SHARE

        fid = self._fold_id()
        m = np.asarray(mask, dtype=bool).copy()
        dates = pd.to_datetime(dataframe["date"], utc=True)
        if self.VETO_SEED is None and self.VETO_RUNS:   # amendment 2: whole run vetoed on its first bar's score
            cut = VETO_CUTS[fid]
            if cut is None:
                return mask
            t = self._tree()
            s = t.loc[self.curr_pair] if self.curr_pair in t.index.get_level_values(0) else pd.Series(dtype=float)
            p = dates.map(s).to_numpy(float)
            start = m & ~np.r_[False, m[:-1]]
            run_id = np.cumsum(start)
            bad = start & ~np.isnan(p) & (p < cut)
            veto = m & np.isin(run_id, run_id[bad])
        elif self.VETO_SEED is None:
            cut = VETO_CUTS[fid]
            if cut is None:
                return mask
            t = self._tree()
            s = t.loc[self.curr_pair] if self.curr_pair in t.index.get_level_values(0) else pd.Series(dtype=float)
            p = dates.map(s).to_numpy(float)
            veto = ~np.isnan(p) & (p < cut)
        elif self.VETO_RUNS:                     # amendment 1: veto whole signal runs (share-matched placebo)
            q = VETO_SHARE[fid]
            start = m & ~np.r_[False, m[:-1]]
            veto = np.zeros(len(m), dtype=bool)
            run_id = np.cumsum(start)
            for i in np.flatnonzero(start):
                h = hashlib.sha256(f"run|{self.VETO_SEED}|{self.curr_pair}|{dates.iloc[i].isoformat()}".encode()).digest()
                if int.from_bytes(h[:8], "big") / 2.0 ** 64 < q:
                    veto |= m & (run_id == run_id[i])
        else:
            q = VETO_SHARE[fid]
            veto = np.zeros(len(m), dtype=bool)
            for i in np.flatnonzero(m):
                h = hashlib.sha256(f"{self.VETO_SEED}|{self.curr_pair}|{dates.iloc[i].isoformat()}".encode()).digest()
                veto[i] = int.from_bytes(h[:8], "big") / 2.0 ** 64 < q
        m &= ~veto
        if self._st_tags is not None:
            self._st_tags = self._st_tags.copy()
            self._st_tags[veto] = ""
        return pd.Series(m, index=dataframe.index)
