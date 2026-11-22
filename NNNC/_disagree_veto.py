"""073 A5a (research/venue_kraken/preregistration_phaseA.json): VETO the width-sizer's ':disagree' entries.

Placed FIRST in the bases (before the width sizer): the sizer tags each width-book signal row ':agree' (p_buy > the
fold's threshold, picked at AGREE_SHARE) or ':disagree'; this mixin drops the disagree rows from the entry mask and clears
their tags, so only the top AGREE_SHARE of width-book candidates (by p_buy) enter. With STAKE_WEIGHTS (1, 1) the kept
entries stake the base amount. Not a model-key input (entries only)."""

import numpy as np
from pandas import Series


class DisagreeVetoMixin:
    MODEL_KEY_METHODS_IGNORED = ()

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the veto needs the width sizer's tagged mask")
        m = np.asarray(mask, dtype=bool)
        veto = m & np.array([str(t).endswith(":disagree") for t in tags], dtype=bool)
        if veto.any():
            tags = tags.copy()
            tags[veto] = ""
            self._st_tags = tags
        return Series(m & ~veto, index=dataframe.index)
