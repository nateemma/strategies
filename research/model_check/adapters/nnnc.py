"""057 adapters: NNNC classifiers (e.g. the cs_aro / ARO weights) and NNMT multi-task classifiers (e.g. NNMT_LR_RI).

Both run on the same BaseNNStrategy pipeline as NNPredict, so they reuse its adapter (frames, model key, scaler
provenance, label agreement, fold classes) and change only what differs:

  NNNC  task classification, one head `trading`, traded class buy; prediction = p_buy (the softmax BUY column the
        strategy writes); target = get_training_labels == BUY (the class's own tri-state label, conflict resolution
        included); horizon HORIZON. No causal input normaliser (inputs go through the fixed main scaler only), so
        warm-up parity has no window.
  NNMT  one multi-task network, scored head by head (contracts/adapter.md: one model per head): `trading` (p_buy,
        label == BUY) and each auxiliary head with its positive class (HEAD_CLASSES order, index 2: profit, bull,
        up, up, high) as p_<head>_<class>. fwd_ret is over HORIZON for every head; the auxiliary labels look
        PROFIT_HORIZON / lookahead_window bars ahead (recorded in spec.extra), so their own-target skill is the
        cleaner read. raw_ind carries raw8, so the causal normaliser window applies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.model_check.adapters.nnpredict import NNPredictAdapter
from research.model_check.core.spec import ModelSpec, register

BUY = 2          # Framework.BaseStrategy.TradingAction.BUY; every NNMT head's positive class is index 2 too


@register("nnnc")
class NNNCAdapter(NNPredictAdapter):
    name = "nnnc"
    version = "1"
    family = "NNNC"

    def _heads(self, strat) -> dict[str, str]:
        """{head: prediction column in the signal table}"""
        return {"trading": "p_buy"}

    def spec(self, plan: dict) -> ModelSpec:
        strat, _ = self._context(self._any_fold_class(plan), self._config(plan))
        cols = tuple(self._input_columns(plan))
        return ModelSpec(family=self.name, model_class=plan["base_strategy"], plan=plan["run_id"],
                         task="classification", traded_class="buy", horizon=self._horizon(strat),
                         heads=tuple(self._heads(strat)), input_columns=cols, extra=self._extra(strat))

    def _extra(self, strat) -> dict:
        return {"startup_candle_count": int(strat.startup_candle_count),
                "classifier_type": str(getattr(strat, "classifier_type", None)),
                "positive_class_index": BUY}

    def _horizon(self, strat) -> int:
        return int(strat.HORIZON)

    def _label_trim(self, strat) -> int:
        return self._horizon(strat)

    def _labels(self, strat, df: pd.DataFrame) -> dict[str, np.ndarray]:
        lab = np.asarray(strat.get_training_labels(df.copy()))
        return {"trading": (lab == BUY).astype(float)}

    def fold_predictions(self, plan: dict, fold: dict, timerange: str | None = None) -> pd.DataFrame:
        from research.nnnc_framework.signals import fold_table

        strat, _ = self._context(fold["strategy_class"], self._config(plan))
        t = fold_table(fold["strategy_class"], timerange or fold["test_timerange"], family=self.family)
        out = pd.DataFrame({"date": pd.to_datetime(t["date"], utc=True), "pair": t["pair"],
                            "candidate": t["enter_long"].astype(bool).to_numpy()})
        for head, col in self._heads(strat).items():
            out[f"pred__{head}"] = t[col].to_numpy(float)
        return out

    def warmup(self, plan: dict, fold: dict) -> dict:
        strat, _ = self._context(self._any_fold_class(plan), self._config(plan))
        return {"inference_startup": int(strat.startup_candle_count), "normaliser_window": None}


@register("nnmt")
class NNMTAdapter(NNNCAdapter):
    name = "nnmt"
    version = "1"
    family = "NNMT"
    # NNMT's populate_indicators computes training class weights even at inference, and get_class_weights fails when a
    # short window lacks a class (IndexError at f03, where XRP has no data until 2023-07, with 3 and 14 days)
    replay_min_days = 14

    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame:
        """the short replay; if NNMT's class-weight bug trips on it, the whole test window (same load start, every bar
        compared: a stronger check, at the cost of a second full pass)."""
        try:
            return super().fold_replay(plan, fold, n_bars)
        except IndexError:
            print(f"   replay: short window lacks a class (NNMT get_class_weights); full window for {fold['fold_id']}",
                  flush=True)
            return self.fold_predictions(plan, fold)

    def _heads(self, strat) -> dict[str, str]:
        return {"trading": "p_buy", **{h: f"p_{h}_{cl[BUY]}" for h, cl in strat.HEAD_CLASSES.items()}}

    def _extra(self, strat) -> dict:
        return {**super()._extra(strat), "input_set": getattr(strat, "INPUT_SET", None),
                "aux_label_horizon": {"profit": int(strat.PROFIT_HORIZON),
                                      **{h: int(strat.lookahead_window) for h in strat.HEAD_CLASSES if h != "profit"}},
                "head_positive_class": {h: cl[BUY] for h, cl in strat.HEAD_CLASSES.items()} | {"trading": "buy"}}

    def _labels(self, strat, df: pd.DataFrame) -> dict[str, np.ndarray]:
        lab = strat.get_training_labels(df.copy())
        return {h: (np.asarray(lab[h]) == BUY).astype(float) for h in self._heads(strat)}

    def warmup(self, plan: dict, fold: dict) -> dict:
        from _inputs import NORM_WINDOW

        strat, _ = self._context(self._any_fold_class(plan), self._config(plan))
        raw = getattr(strat, "INPUT_SET", None) in ("raw", "raw_ind")
        return {"inference_startup": int(strat.startup_candle_count), "normaliser_window": NORM_WINDOW if raw else None}
