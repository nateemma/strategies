# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 g03 confirmation placebo (research/venue_kraken/preregistration_g03_confirm.json): NNNC_CS_ARO_KN_G03's book
(same width-book entries, same model, model key = g03's) with the agree/disagree SIZING TAG replaced by a seeded random
draw: agree iff sha256('agree|seed|pair|ISO date') as a uniform < the arm's realised agree share in that fold
(NNNC_CS_ARO_KN_G03_PL_SHARE.py, keyed by model seed then fold id). Entries are untouched; only the stake changes."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_PL(NNNC_CS_ARO_KN_G03):
    MODEL_KEY_IGNORED = ("AGREE_SEED", "SHARE_MODULE")
    AGREE_SEED = None
    SHARE_MODULE = "NNNC_CS_ARO_KN_G03_PL_SHARE"  # the arm whose realised share the draw matches

    def _fold_id(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)  # width book + model agree tags
        if self.AGREE_SEED is None:
            raise ValueError(f"{type(self).__name__}: AGREE_SEED not set")
        import importlib

        shares = importlib.import_module(self.SHARE_MODULE).AGREE_SHARE_REALISED
        q = shares[int(getattr(self, "MODEL_SEED", 1))][self._fold_id()]
        m = np.asarray(mask, dtype=bool)
        dates = pd.to_datetime(dataframe["date"], utc=True)
        tags = self._st_tags.copy()
        for i in np.flatnonzero(m):
            h = hashlib.sha256(f"agree|{self.AGREE_SEED}|{self.curr_pair}|{dates.iloc[i].isoformat()}".encode()).digest()
            base = tags[i].rsplit(":", 1)[0]
            tags[i] = f"{base}:agree" if int.from_bytes(h[:8], "big") / 2.0 ** 64 < q else f"{base}:disagree"
        self._st_tags = tags
        return mask
