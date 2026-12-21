# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_CHE2S25MXTPDP1_f08 — walk-forward fold f08 (feature 007). GENERATED, do not edit.

Train 2021-01-01..2024-12-20   Test 2024-12-21..2025-03-21 (90d, OUT OF SAMPLE)

Its own class identity gives it its own saved_data/ directory. Two folds sharing a class would
overwrite each other's weights, and a class with no model of its own would train inside its own
backtest. Its .json is generated from the run's params SNAPSHOT, never re-read from the live
working file, so a mid-run edit cannot hand later folds a different entry gate.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03_CHE2S25MXTPDP1 import NNNC_CS_ARO_KN_G03_CHE2S25MXTPDP1


class NNNC_CS_ARO_KN_G03_CHE2S25MXTPDP1_f08(NNNC_CS_ARO_KN_G03_CHE2S25MXTPDP1):
    MODEL_TRAIN_TIMERANGE = "20210101-20241221"
    MODEL_SEED = 1
