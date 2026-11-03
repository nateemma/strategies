# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (research/nnmt2/vx_veto/preregistration.json): NNMT2 entry veto on the strategy's OWN vx head.

No entry where P(move) of VETO_HEAD is in the fold's top 20%: HeadVetoMixin with score = 1 - p(move) (it vetoes
score < threshold), read from the model's own predictions (_head_probs; aligned to the frame's end, NaN before
the first predicted row, and NaN vetoes). Post-model: the base model's weights are reused.
"""

import numpy as np

from _head_veto import HeadVetoMixin


class VxVetoMixin(HeadVetoMixin):
    MODEL_KEY_IGNORED = ("VETO_HEAD",)
    VETO_HEAD = "vx48"
    VETO_COLUMN = "p_vx48_move"  # the signal-table column the score is 1 minus

    def _veto_score(self, dataframe) -> np.ndarray:
        p = np.asarray(self._head_probs[self.VETO_HEAD])[:, 1]
        n = len(dataframe)
        s = np.full(n, np.nan)
        m = min(n, len(p))
        s[n - m:] = 1.0 - p[len(p) - m:]
        return s
