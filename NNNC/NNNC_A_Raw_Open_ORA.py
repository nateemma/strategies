"""Label oracle on ARO (lookahead CEILING; research/bear2022): NNNC_A_Raw_Open's setup with entries where its
gbb_path training label is a genuine BUY (utils/LabelOracle.py)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from NNNC_A_Raw_Open import NNNC_A_Raw_Open
from utils.LabelOracle import LabelOracleMixin


class NNNC_A_Raw_Open_ORA(LabelOracleMixin, NNNC_A_Raw_Open):
    pass
