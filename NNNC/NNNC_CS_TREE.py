"""069 model-type check (research/model_type/tree/preregistration.json): `NNNC_CS_HGB`'s score-file
sizer reading a tree fitted on ARO's OWN inputs and label (research/model_type/tree/signals.py)
instead of 037's indicator library. Model key = cs_aro's; only the sizer score differs."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_HGB import NNNC_CS_HGB


class NNNC_CS_TREE(NNNC_CS_HGB):
    HGB_SIGNALS = Path(__file__).resolve().parents[2] / "data" / "model_type_tree"
