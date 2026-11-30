# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_W_FREE_fwd2 — walk-forward fold fwd2 (feature 007). GENERATED, do not edit.

Train 2021-01-01..2026-06-13   Test 2026-11-10..2026-11-30 (20d, OUT OF SAMPLE)

Its own class identity gives it its own saved_data/ directory. Two folds sharing a class would
overwrite each other's weights, and a class with no model of its own would train inside its own
backtest. Its .json is generated from the run's params SNAPSHOT, never re-read from the live
working file, so a mid-run edit cannot hand later folds a different entry gate.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_W_FREE import NNNC_W_FREE


class NNNC_W_FREE_fwd2(NNNC_W_FREE):
    MODEL_TRAIN_TIMERANGE = "20210101-20260614"
    MODEL_SEED = 1
