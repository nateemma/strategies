# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""instrument arm: raw8_xa tags, weights (1, 1); must equal w_free (feature 061, research/wsizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_sizer import ScoreSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_RS_NEUTRAL(ScoreSizerMixin, NNNC_W_FREE):
    SCORE_SOURCE = "table"
    SCORE_TABLE = "research/wfilter/results/scores_raw8_xa.feather"
    SCORE_THRESHOLDS = {
        '20210101-20230101': 0.27421073367403664,
        '20210101-20230401': 0.21705228075983674,
        '20210101-20230630': 0.2639108273906854,
        '20210101-20230928': 0.23503023417498792,
        '20210101-20231227': 0.23007900015269667,
        '20210101-20240326': 0.22929554545745867,
        '20210101-20240624': 0.2922856716857105,
        '20210101-20240922': 0.421767273224566,
        '20210101-20241221': 0.2559475267724859,
        '20210101-20250321': 0.2863355002650667,
        '20210101-20250619': 0.29261932628260856,
        '20210101-20250917': 0.21059298554701097,
        '20210101-20251216': 0.20222077208941558,
        '20210101-20260316': 0.2789186666184463,
        '20210101-20260614': 0.21543430889749862,
    }
    SCORE_WEIGHTS = (1.0, 1.0)
