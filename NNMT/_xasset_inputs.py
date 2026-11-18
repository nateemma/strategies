# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 follow-up option 2 (research/nnmt2/xa/preregistration.json): cross-asset / market-wide inputs for ONE head.

Columns (056d's set, research/zlema_target/xasset.py ADDED, 26): market log returns over 1/4/16/48 bars (mean over
BTC, ETH and the whitelist pairs that have both bars), 16-bar breadth and dispersion, BTC ZLEMA(12/24/48) slopes over
1/4/16 bars, BTC log returns 1/4/16/48, BTC RSI14, BTC ATR14 %, ETH log returns 4/16, and the pair's own log return
minus the market's over 4/16/48 bars. Every column is causal (bar t uses bars <= t) and goes through NNPredict's
trailing z-score (causal_norm: window 2880, clipped, / 5; registered in pre_normalized_columns, so no fitted
scaler sees it -- constitution XI). A bar a symbol lacks is excluded from the market mean (raw feathers, no gap
fill: freqtrade's fill would turn XRP's 2021-01..2023-07 delisting into flat bars).

The columns are appended LAST to the model inputs, and every head NOT in XA_HEADS declares drop_tail = 26 in
HEAD_SPECS (NNMT/NNMTClassifierMLX._NNMTHeadsLSTMModel), so only XA_HEADS' LSTMs read them; the other heads see
exactly the base columns, at the base width.

Research only: the symbols' candles are read from the config's datadir (backtests, training and the offline tools
see the same data); dry / live would need them from the DataProvider instead.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import talib.abstract as ta

from NNPredict._inputs import causal_norm
from utils.TrendOracleSignals import zlema

XA_COLUMNS = (["mkt_ret_1", "mkt_ret_4", "mkt_ret_16", "mkt_ret_48", "breadth16", "disp16"]
              + [f"btc_zl{n}_s{k}" for n in (12, 24, 48) for k in (1, 4, 16)]
              + [f"btc_ret_{k}" for k in (1, 4, 16, 48)] + ["btc_rsi14", "btc_atr_pct", "eth_ret_4", "eth_ret_16"]
              + ["rel_ret_4", "rel_ret_16", "rel_ret_48"])


def _load(datadir: str, sym: str) -> pd.DataFrame:
    d = pd.read_feather(Path(datadir) / f"{sym}-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.sort_values("date").drop_duplicates("date").reset_index(drop=True)


@lru_cache(maxsize=4)
def market_frame(datadir: str, book: tuple) -> pd.DataFrame:
    """Raw (un-normalised) market / BTC / ETH columns by date (the pair-specific rel_ret_k are added per pair)."""
    syms = ("BTC_USDT", "ETH_USDT", *book)
    lc = pd.concat({s: _load(datadir, s).set_index("date")["close"].astype(float).pipe(np.log) for s in syms},
                   axis=1).sort_index()
    m = pd.DataFrame(index=lc.index)
    for k in (1, 4, 16, 48):
        r = lc - lc.shift(k)  # NaN where a symbol lacks either bar: excluded from the mean
        m[f"mkt_ret_{k}"] = r.mean(axis=1)
        if k == 16:
            m["breadth16"] = (r > 0).sum(axis=1) / r.notna().sum(axis=1)
            m["disp16"] = r.std(axis=1)
    b = _load(datadir, "BTC_USDT")
    bc = b["close"].astype(float)
    bt = pd.DataFrame({"date": b["date"]})
    for n in (12, 24, 48):
        lz = np.log(zlema(bc, n))
        for k in (1, 4, 16):
            bt[f"btc_zl{n}_s{k}"] = lz - lz.shift(k)
    for k in (1, 4, 16, 48):
        bt[f"btc_ret_{k}"] = np.log(bc) - np.log(bc.shift(k))
    bt["btc_rsi14"] = ta.RSI(b, timeperiod=14)
    bt["btc_atr_pct"] = ta.ATR(b, timeperiod=14) / bc
    e = _load(datadir, "ETH_USDT")
    et = pd.DataFrame({"date": e["date"]})
    for k in (4, 16):
        et[f"eth_ret_{k}"] = np.log(e["close"].astype(float)).diff(k)
    out = m.reset_index().rename(columns={"index": "date"})
    return out.merge(bt, on="date", how="left").merge(et, on="date", how="left")


def xasset_columns(dataframe: pd.DataFrame, datadir: str, book: tuple) -> dict[str, pd.Series]:
    mk = market_frame(datadir, book)
    d = pd.DataFrame({"date": pd.to_datetime(dataframe["date"], utc=True)}).merge(mk, on="date", how="left")
    lc = np.log(dataframe["close"].astype(float).to_numpy())
    for k in (4, 16, 48):
        own = pd.Series(lc).diff(k).to_numpy()
        d[f"rel_ret_{k}"] = own - d[f"mkt_ret_{k}"].to_numpy()
    return {c: pd.Series(causal_norm(d[c].astype(float)).to_numpy(), index=dataframe.index) for c in XA_COLUMNS}


class XAssetInputMixin:
    """Mixed in FIRST (its add_additional_indicators runs after the input-set mixin's, so the columns are last)."""
    XA_HEADS = ("signal",)
    XA_COLUMNS = tuple(XA_COLUMNS)
    MODEL_KEY_ATTRIBUTES = ("XA_HEADS", "XA_COLUMNS")
    MODEL_KEY_METHODS = ("add_additional_indicators", "model_inputs")

    def _xa_book(self) -> tuple:
        return tuple(sorted(p.replace("/", "_") for p in self.config["exchange"]["pair_whitelist"]))

    def add_additional_indicators(self, dataframe):
        dataframe = super().add_additional_indicators(dataframe)
        new = xasset_columns(dataframe, str(self.config["datadir"]), self._xa_book())
        for c, v in new.items():
            dataframe[c] = v.to_numpy()
        self.include_list = [c for c in self.include_list if c not in new] + list(new)
        self.pre_normalized_columns = list(self.pre_normalized_columns) + [
            c for c in new if c not in self.pre_normalized_columns]
        return dataframe

    def model_inputs(self) -> list[str]:
        cols = [c for c in super().model_inputs() if c not in self.XA_COLUMNS] + list(self.XA_COLUMNS)
        return cols
