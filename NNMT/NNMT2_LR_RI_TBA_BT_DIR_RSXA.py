# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""058 follow-up (user choice 2026-12-07, research/nnmt2/rsxa/preregistration.json): mt2d's direction-only signal head
trained on the 48-bar return sign (mt2drs) AND reading the 26 cross-asset inputs (mt2dxa) -- the m1 lead combination
(ret_sign_h48 x raw8_xa, research/flh/matrices/m1_table.md), never run together on NNMT2.

Label = NNMT2_LR_RI_TBA_BT_DIR_RS.signal_labels (up = log(close[t+48] / open[t+1]) > 0; last 48 bars / exact zeros
UNKNOWN, masked). Inputs = NNMT2_LR_RI_TBA_BT_DIR_XA's: the signal head sees mt2d's 32 columns + XA_COLUMNS, every
other head declares drop_tail = 26 so it sees exactly mt2d's 32. Everything else is mt2d's.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _xasset_inputs import XA_COLUMNS, XAssetInputMixin
from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR
from NNMT2_LR_RI_TBA_BT_DIR_RS import NNMT2_LR_RI_TBA_BT_DIR_RS


class NNMT2_LR_RI_TBA_BT_DIR_RSXA(XAssetInputMixin, NNMT2_LR_RI_TBA_BT_DIR_RS):
    HEAD_SPECS = {h: (dict(s) if h in XAssetInputMixin.XA_HEADS else {**s, "drop_tail": len(XA_COLUMNS)})
                  for h, s in NNMT2_LR_RI_TBA_BT_DIR.HEAD_SPECS.items()}
