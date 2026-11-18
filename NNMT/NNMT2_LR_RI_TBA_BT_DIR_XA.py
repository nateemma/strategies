# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 follow-up option 2 (user choice 2026-11-18, research/nnmt2/xa/preregistration.json): mt2d
(NNMT2_LR_RI_TBA_BT_DIR) whose direction-only signal head ALSO reads 26 cross-asset / market-wide inputs
(NNMT/_xasset_inputs.py: BTC / ETH / market returns, breadth, dispersion, relative return).

The 057 card found mt2d's signal head ranks the 48-bar return above chance in both eras but no better than a linear
model or a small tree on the same 32 inputs (it learned mean reversion). This variant gives that head information
the pair's own bars do not carry. Every other head (trading, vx8..vx192) declares drop_tail = 26, so its LSTM sees
exactly mt2d's 32 columns at mt2d's width; labels, task weights, seq_len, threshold, guards and exits are mt2d's.
The other heads are retrained too (one network), so the entries can move a little (early stopping monitors
val_signal_mcc).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _xasset_inputs import XA_COLUMNS, XAssetInputMixin
from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR


class NNMT2_LR_RI_TBA_BT_DIR_XA(XAssetInputMixin, NNMT2_LR_RI_TBA_BT_DIR):
    HEAD_SPECS = {h: (dict(s) if h in XAssetInputMixin.XA_HEADS else {**s, "drop_tail": len(XA_COLUMNS)})
                  for h, s in NNMT2_LR_RI_TBA_BT_DIR.HEAD_SPECS.items()}
