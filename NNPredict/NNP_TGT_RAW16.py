# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056 arm: NNPredict_LSTM_RawInd trained on the 16-bar target of the raw close (the control) (NNPredict/_zlema_target.py)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _zlema_target import ZlemaTargetMixin  # noqa: E402
from NNPredict_LSTM_RawInd import NNPredict_LSTM_RawInd  # noqa: E402


class NNP_TGT_RAW16(ZlemaTargetMixin, NNPredict_LSTM_RawInd):
    TARGET_ZLEMA_SPAN = 0
    TARGET_H = 16
