"""Ichimoku_LO with Ichimoku's 1 h trend filter OFF (feature 043, exploratory variant "nohtf").

Ichimoku as shipped only enters while the 1 h close is above the 1 h EMA200. This variant drops that
gate, so the leak-oracle sweep measures the Chikou confirmation on the strategy's own Ichimoku
conditions alone. One parameter changes (merged, so every other buy_param is kept). Oracle off: this is
the variant's no-confirmation baseline. See research/leak_oracle/preregistration_nohtf.json.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from Ichimoku_LO import Ichimoku_LO  # noqa: E402


class Ichimoku_LO_nohtf(Ichimoku_LO):
    buy_params = {**Ichimoku_LO.buy_params, "entry_use_htf_filter": False}
