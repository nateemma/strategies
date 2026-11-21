# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""range_hit_h8 score filter on har scores (feature 060, research/wfilter/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_filter import ScoreFilterMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_WF_HAR(ScoreFilterMixin, NNNC_W_FREE):
    SCORE_SOURCE = "table"
    SCORE_TABLE = "research/wfilter/results/scores_har.feather"
    SCORE_THRESHOLDS = {
        '20210101-20230101': 0.2660057035181581,
        '20210101-20230401': 0.2567968911581204,
        '20210101-20230630': 0.27238694050036283,
        '20210101-20230928': 0.21876784385512332,
        '20210101-20231227': 0.20842253856606377,
        '20210101-20240326': 0.22961954629388465,
        '20210101-20240624': 0.25824748046183515,
        '20210101-20240922': 0.3367263304767219,
        '20210101-20241221': 0.23779194412525417,
        '20210101-20250321': 0.304344155446133,
        '20210101-20250619': 0.27280518828412864,
        '20210101-20250917': 0.16659993341289683,
        '20210101-20251216': 0.18478164156810908,
        '20210101-20260316': 0.3235037722085544,
        '20210101-20260614': 0.22274683039220136,
    }
