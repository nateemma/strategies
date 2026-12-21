"""092 on-chain regime switch screen (research/onchain/preregistration.json). Reuses 084's estimator, comparator and
PASS rule unchanged (research/regime_switch/screen.py): only the feature list and the per-day WEAK test differ.
  python -m research.onchain.screen     -> research/onchain/out/screen.json
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.regime_switch import screen as RS  # noqa: E402

DATA = STRAT.parent / "data" / "external" / "onchain" / "coinmetrics_activity.feather"
FEATS = ("O1_btc_addr", "O2_hash_ribbon", "O3_eth_addr", "O4_alt_breadth", "O5_btc_transfers")
ALTS = ("xrp", "link", "aave", "ltc", "bch", "dot", "zec")
LAG_DAYS = 2


def _series(cm: pd.DataFrame, asset: str, metric: str) -> pd.Series:
    s = cm[cm.asset == asset].set_index("date")[metric].dropna()
    s.index = s.index.date
    return s.sort_index()


def _below(s: pd.Series, end: dt.date, short: int, long: int):
    """mean of the `short` days ending at `end` < mean of the `long` days ending at `end`; None if < 90 % present"""
    w = s[(s.index > end - dt.timedelta(days=long)) & (s.index <= end)]
    ws = w[w.index > end - dt.timedelta(days=short)]
    if len(w) < 0.9 * long or len(ws) < 0.9 * short:
        return None
    return bool(ws.mean() < w.mean())


def hostile(days) -> pd.DataFrame:
    cm = pd.read_feather(DATA)
    btc_a, btc_h, btc_t = (_series(cm, "btc", m) for m in ("AdrActCnt", "HashRate", "TxTfrCnt"))
    eth_a = _series(cm, "eth", "AdrActCnt")
    alts = {a: _series(cm, a, "AdrActCnt") for a in ALTS}
    out = []
    for D in days:
        e = D - dt.timedelta(days=LAG_DAYS)
        r = {"day": D, "O1_btc_addr": _below(btc_a, e, 30, 365), "O2_hash_ribbon": _below(btc_h, e, 30, 60),
             "O3_eth_addr": _below(eth_a, e, 30, 365), "O5_btc_transfers": _below(btc_t, e, 30, 365)}
        v = [_below(s, e, 30, 365) for s in alts.values()]
        r["O4_alt_breadth"] = None if any(x is None for x in v) else sum(v) >= 4
        out.append(r)
    return pd.DataFrame(out).set_index("day")


def main() -> int:
    RS.FEATS, RS.hostile, RS.OUT = FEATS, hostile, HERE / "out"
    return RS.main()


if __name__ == "__main__":
    raise SystemExit(main())
