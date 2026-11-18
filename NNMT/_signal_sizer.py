# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 follow-up (research/nnmt2/sig_arms/preregistration.json): NNMT2's OWN direction head p(up) on its OWN entries.

The entries are the base strategy's (mt2d: p_trading_trade >= 0.80); the signal head's p(up) (the model's own
_head_probs["signal"][:, 1], aligned to the frame's end, NaN before the first predicted row) either

  SignalSizerMixin   sets the stake: entries with p(up) >= the fold's SIZER_THRESHOLDS value are tagged ":agree"
                     (1.333x), the rest ":disagree" (0.667x; NaN disagrees), normalised so the mean stake equals
                     the base's at AGREE_SHARE (cs_aro's capital-neutral rule, NNNC/_width_sizer.py), or
  SignalVetoMixin    skips entries with p(up) below the fold's VETO_THRESHOLDS value (HeadVetoMixin; NaN vetoes).

Post-model: the base's weights are reused (model key unchanged). Thresholds are keyed by MODEL_TRAIN_TIMERANGE
(seed 1) or "<train_timerange>_s<seed>"; None, or FT_SIZER_OFF=1 (pick only), switches the sizer off.
"""

import os

import numpy as np

from _vx_veto import VxVetoMixin


def _signal_up(strat, dataframe) -> np.ndarray:
    p = np.asarray(strat._head_probs["signal"])[:, 1]
    n = len(dataframe)
    s = np.full(n, np.nan)
    m = min(n, len(p))
    s[n - m:] = p[len(p) - m:]
    return s


class SignalVetoMixin(VxVetoMixin):
    VETO_HEAD = "signal"
    VETO_COLUMN = "p_signal_up"

    def _veto_score(self, dataframe) -> np.ndarray:
        return _signal_up(self, dataframe)


class SignalSizerMixin:
    MODEL_KEY_IGNORED = ("SIZER_THRESHOLDS", "AGREE_SHARE", "STAKE_WEIGHTS")
    MODEL_KEY_METHODS_IGNORED = ("get_entry_conditions", "stake_weight", "sizer_threshold")
    SIZER_THRESHOLDS: dict = None
    AGREE_SHARE = 0.5
    STAKE_WEIGHTS = (1.0, 0.5)   # agree / disagree before normalisation: 1.333x / 0.667x at share 0.5
    _AGREE, _DISAGREE = ":agree", ":disagree"

    def sizer_threshold(self):
        if self.SIZER_THRESHOLDS is None or os.environ.get("FT_SIZER_OFF") == "1":
            return None
        tr, seed = getattr(self, "MODEL_TRAIN_TIMERANGE", None), int(getattr(self, "MODEL_SEED", 1) or 1)
        key = "mainline" if not tr else tr if seed == 1 else f"{tr}_s{seed}"
        return self.SIZER_THRESHOLDS[key]  # KeyError: a fold with no picked threshold

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        score = _signal_up(self, dataframe)
        dataframe["sizer_score"] = score
        t = self.sizer_threshold()
        tags = getattr(self, "_st_tags", None)
        if mask is None or t is None:
            return mask
        if tags is None or len(tags) != len(dataframe):
            raise ValueError(f"{type(self).__name__}: the sizer needs the entry framework's tags")
        m = np.asarray(mask, dtype=bool)
        agree = score >= t                       # NaN -> False (disagree)
        tags = tags.copy()
        tags[m & agree] = [f"{x}{self._AGREE}" for x in tags[m & agree]]
        tags[m & ~agree] = [f"{x}{self._DISAGREE}" for x in tags[m & ~agree]]
        self._st_tags = tags
        return mask

    def stake_weight(self, entry_tag) -> float:
        tag = str(entry_tag or "")
        for suf, i in ((self._AGREE, 0), (self._DISAGREE, 1)):
            if tag.endswith(suf):
                s, (wa, wd) = float(self.AGREE_SHARE), self.STAKE_WEIGHTS
                return super().stake_weight(tag[: -len(suf)]) * self.STAKE_WEIGHTS[i] / (s * wa + (1.0 - s) * wd)
        return super().stake_weight(entry_tag)
