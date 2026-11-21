# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""range_hit_h8 score sizer on har_xa scores (feature 061, research/wsizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_sizer import ScoreSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_RS_HARXA(ScoreSizerMixin, NNNC_W_FREE):
    SCORE_SOURCE = "table"
    SCORE_TABLE = "research/wfilter/results/scores_har_xa.feather"
    SCORE_THRESHOLDS = {
        '20210101-20230101': 0.2782660389075081,
        '20210101-20230401': 0.24021678100715818,
        '20210101-20230630': 0.20693149051514276,
        '20210101-20230928': 0.21213925817177873,
        '20210101-20231227': 0.19718545568343393,
        '20210101-20240326': 0.2278352535108437,
        '20210101-20240624': 0.23974187969710103,
        '20210101-20240922': 0.32451059116885517,
        '20210101-20241221': 0.2352564440062169,
        '20210101-20250321': 0.26727936912958133,
        '20210101-20250619': 0.20897408841652332,
        '20210101-20250917': 0.11818604024068059,
        '20210101-20251216': 0.1679396588902399,
        '20210101-20260316': 0.22828891931485826,
        '20210101-20260614': 0.1912131912934342,
    }
