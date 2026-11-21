# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""065 Coinbase-gap score sizer, preregistration_cbgap.json (feature 061, research/wsizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_sizer import ScoreSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_RS_CBGAP(ScoreSizerMixin, NNNC_W_FREE):
    SCORE_SOURCE = "table"
    SCORE_TABLE = "research/wfilter/results/scores_cbgap.feather"
    SCORE_THRESHOLDS = {
        '20210101-20230101': -0.0001048056506751105,
        '20210101-20230401': -4.2596213116308235e-05,
        '20210101-20230630': 0.0007585520907155141,
        '20210101-20230928': 0.00048428043147730193,
        '20210101-20231227': 0.00016375970601290035,
        '20210101-20240326': 6.0655602251769025e-05,
        '20210101-20240624': -0.0009803258771055035,
        '20210101-20240922': 0.00037722887015512185,
        '20210101-20241221': 0.000312116031127907,
        '20210101-20250321': 0.0004327967229076357,
        '20210101-20250619': 0.00042790294567085496,
        '20210101-20250917': 0.0012025996878153311,
        '20210101-20251216': 0.0006172587926132067,
        '20210101-20260316': -0.0006041147969143568,
        '20210101-20260614': 0.0006107713203800103,
    }
