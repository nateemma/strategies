# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301, C0302, C0303, C0325, C0411, C0413
# pragma pylint: disable=W0105, W1203, W1309, W1514, W0613, W0621,
# type: ignore
# pylint: disable=import-error
# flake8: noqa: F401, E402, F541, W0718, W0719

"""
BaseNNMTStrategy - shared scaffolding for Neural Network Multi-Task strategies.

Sits between BaseNNStrategy (single-task defaults + shared pipeline) and the
concrete NNMTStrategy. Multi-task class attributes, target calculators, and
overridden pipeline methods belong here so a second multi-task strategy can
inherit them without duplicating NNMTStrategy.
"""

import sys
from pathlib import Path
from enum import IntEnum
from typing import Dict, List, Optional, Tuple
from pandas import DataFrame
import numpy as np
import pandas as pd
import traceback
import logging

log = logging.getLogger(__name__)

# Match NNMTStrategy's sys.path setup so sibling-module imports resolve
group_dir = str(Path(__file__).parent)
sys.path.append(group_dir)

from Framework.BaseNNStrategy import BaseNNStrategy
from Framework.BaseStrategy import MarketRegime, TradingAction, FlowDirection, MomentumDirection, RiskLevel
from Predictors.KerasBasePredictor import KerasBasePredictor
import NNMTClassifier
from utils import ForwardPeakRegressor as _FPR
from utils.EntryFramework import EntryFrameworkMixin
sys.path.append(str(Path(__file__).parent.parent / "NNNC"))  # the transition scaler (shared with NNNC)
from _stake_weight import StakeWeightMixin
from _transition_signal import TrScaleMixin
from freqtrade.strategy import DecimalParameter, IntParameter, BooleanParameter
from GANs.GANType import GANType
from GANs.mt_label_wrappers import _UnflattenedGenerateWrapper


class ProfitDirection(IntEnum):
    LOSS = 0
    NEUTRAL = 1
    PROFIT = 2


class NNMTStrategy(TrScaleMixin, StakeWeightMixin, EntryFrameworkMixin, BaseNNStrategy):
    # 040 (research R1): NNMT shares NNNC's entry framework (utils.EntryFramework, feature 029) with the
    # MODEL as its entry source -- per-family exits, the trigger gate, the held-pair add, the regime gate
    # and the stop invariants become declarable. Everything is OFF here: the entry is exactly
    # BaseNNStrategy's (the trading head's predict_buy), entries keep BaseStrategy's tag (no label
    # family), and no held-pair add. Must be trade-identical to the pre-port `mt` record on 15/15 folds
    # before any framework arm is read (research/nnmt/preregistration_models.json "identity").
    ENTRY_MODE = "model"
    HELD_PAIR_ADD = None
    # 040 adoption 2 (2026-10-24, user decision): the regime-transition exposure scaler is a default -- stake
    # x1.333 when the stand-in's P(UP, up_pair_96) >= its tail p80, x0.667 when P(DOWN, down_pair_672) >= p80
    # (both: unchanged), scored INSIDE the strategy (NNNC/_transition_standin.py, live-capable). Evidence:
    # tr_scale_mt PASS both seeds vs mt_lr_ri_g24 (44.91 / 49.47 vs 40.86; research/nnmt/verdicts_trscale_ext.json,
    # one capital-limited f08 entry recorded). The scaler reads the book's tagged mask, so model entries are
    # tagged reversion:model (enter_tag only: FAMILY_EXITS is empty); StakeWeightMixin is the unit stake it
    # scales. Untested on guard-on NNMT_MLX_Conv. The 040 records pin it off (_pre_g24.py).
    MODEL_ENTRY_FAMILY = "reversion"
    TR_UP_CELL = "up_pair_96"
    TR_DOWN_CELL = "down_pair_672"
    TR_SOURCE = "standin"
    TR_STANDIN_ROOT = "transition_v2"  # v2 inputs (history store OHLCV): tr_scale_mt_v2 = tr_scale_mt exactly

    """
    Neural Network Multi-Task (NNMT) base strategy that predicts:
    - Trading action (Sell/Hold/Buy) for trading decisions
    - Market regime (Bull/Bear/Sideways) for trading decisions
    - Risk level (High/Medium/Low) for risk management
    - Flow (down/neutral/up) for risk management
    - Momentum (-ve/stable/+ve) for risk management
    - Profit direction (loss/neutral/profit) for risk management

    The model is trained to predict these targets using a multi-task learning approach.
    The idea is that the model has to learn to predict all of the above features, which makes the model more
    general and the trading action decisions more usable than if we only trained for trading action.
    When I train on trading action only, the model tends to overfit the data rapidly so the predictions are
    only good for that particular training set.

    This is a base class for different multi-task model variants (LSTM, Transformer, etc.)
    Inherits from NNBase for clean(-ish) architecture
    """

    # buy_params = { **BaseNNStrategy.buy_params,
    #     "prediction_threshold": 0.6,
    #     "profit_prediction_threshold": 0.3
    #     }
    
    # Inherit the shared entry controls and override only what differs.
    # The three keys below are MULTI-TASK ONLY -- their Parameters are declared
    # in this class, so they belong here rather than in the shared base.
    #
    #   entry_rvol_threshold 0.25  Swept 2026-09-02 on the repaired exit stack
    #       (native trailing stop off) across three windows. Was 0.5, which was
    #       never swept -- it was a base-class hyperopt leftover mirrored in here
    #       verbatim. Summed return by rvol:
    #           0.0    0.25   0.5    1.0    1.5    2.0
    #          15.60  20.20  19.48  15.79  11.73  11.85
    #       0.25 wins W1 (headline) and W3 (persistence), summed return and
    #       worst-window Calmar; 0.5 wins only W2. The return gain is modest
    #       (+0.72pp) -- the case is W3, which goes 0.05% -> 1.04% and its Calmar
    #       0.04 -> 1.11, on this family's weakest window.
    #
    #       rvol 0.0 (guard fully off) is WORSE than 0.25, so a light volume
    #       filter does earn its place; the optimum is just very loose.
    #
    #       DO NOT copy this to another family. NNNC's optimum is 2.0, an 8x
    #       difference -- rvol paces capital and each family has a different
    #       trade profile. See regime/nnmt_entry_README.md.
    #
    #   entry_guard_threshold 0.3  Dominant in all three windows on both return
    #       and Calmar, with 0.6 byte-identical to 0.3 by trade hash. Same
    #       saturating plateau measured on NNNC, so this one IS structural and is
    #       already the BaseStrategy default -- kept here only for readability.
    buy_params = { **BaseNNStrategy.buy_params,
        "entry_adx_threshold": 38.0,
        "entry_atr_pct": 0.006,
        "entry_bb_width_threshold": 0.06,
        "entry_close_norm_threshold": -0.1,
        "entry_enable_guards": True,
        "entry_guard_threshold": 0.3,
        # 0.2, NOT 0.25: entry_rvol_threshold rounds to the parameter's
        # resolution, so the 2026-09-02 sweep that recorded an optimum of
        # "0.25" in fact evaluated 0.2 -- the arm records (regime/arms/
        # mtrv0p25_*.json) name 0.25 but the backtests ran 0.2. This states
        # the value that was actually measured and that actually executes.
        "entry_rvol_threshold": 0.2,
        "prediction_threshold": 0.5,
        # multi-task only
        "profit_prediction_threshold": 0.3,
        "forward_peak_regressor_threshold": 0.5,
        "min_consecutive_buys": 1,
    }

    # ------------------------------------------------------------------ #
    # Exit-side overrides — NNMT ONLY.                                     #
    #                                                                      #
    # MERGED from the parent: a fresh literal silently drops every         #
    # inherited key (recorded failure — a strategy ran with its stoploss    #
    # grace disabled, undetected).                                         #
    #                                                                      #
    # Promoted 2026-09-06/07 from the feature-005 exit sweep. These two are #
    # WORTHLESS APART and must move together:                              #
    #   * enable_exit_signal alone, at the shipped gate of 2.0, is -0.12pp  #
    #     on W1 — which is why it was filed as a null for the life of the   #
    #     family.                                                          #
    #   * exit_rvol_threshold alone is DEAD CODE: populate_exit_trend       #
    #     returns early when the signal is off, so sweeping it gives        #
    #     byte-identical trades at every value.                            #
    # Together: +0.78pp on W1 (the acceptance window), positive on all      #
    # three windows, across TWO GENUINE seed replicates agreeing to 0.08pp  #
    # (verified: all 12 exit arms differ by trade hash between seeds,       #
    # because exits run off the multi-task sell head).                      #
    #                                                                      #
    # 1.0 is an INTERIOR optimum. Matching the entry rvol (0.2) is worth    #
    # only +0.09pp and fully open is -0.02pp; the gate needs enough volume  #
    # confirmation to reject noise without silencing every exit.           #
    #                                                                      #
    # NOT resolved by the single-arm paired bootstrap (+0.78pp sits inside  #
    # a 1.43pp W1 band); it rests on cross-seed and cross-window            #
    # consistency. And it does NOT SCALE: the advantage decays to +0.22pp   #
    # at a 4x book. Re-measure before any book increase — see              #
    # regime/NNMT_OPERATING_POINT.md and specs/005-*/capacity.md.          #
    #                                                                      #
    # CAVEAT, measured on production (take-profit 0.022) rather than the    #
    # control (0.032): W1 +1.28pp and W2 +0.60pp, but W3 flips to -0.75pp.  #
    # W3 is in-sample, near-flat and single-seed, and acceptance is W1 only,#
    # so the promotion stands — but there is a real, UNSWEPT interaction    #
    # with cexit_take_profit. A tighter take-profit pre-empts more sell     #
    # labels (11.4% at 2.2% vs 5.7% at 3.2%, regime/SELL_LABEL_PATH.md), so #
    # the exit signal has less to add. Do NOT joint-fit the two on this     #
    # sample (Constitution VIII); see specs/005-*/exit_side.md.             #
    # ------------------------------------------------------------------ #
    sell_params = {
        **BaseNNStrategy.sell_params,
        "enable_exit_signal": True,
        "exit_rvol_threshold": 1.0,
        # 040 (2026-10-24, user decision): stop-loss grace 2.6 h -> 24 h, as NNNC (ed6049b). Walk-forward
        # on NNMT_LR_RI at the operating point: PASS both seeds (+15.6/+15.8 and +15.5/+13.0 pp per half,
        # Sharpe IMPROVED; research/nnmt/report.md section 8). Untested on guard-on NNMT_MLX_Conv. The 040
        # records ran 2.6 h: their <Class>_PreG24 twins (_pre_g24.py) pin it.
        "stoploss_grace_hours": 24.0,
    }

    profit_conflict_to_neutral = True
    # EMA span used to smooth the close before measuring forward gain. Short
    # span (≤2) preserves the moves we want the label to capture; longer
    # spans hide them by averaging across the lookahead window.
    PROFIT_EMA_SPAN = 2
    # Scale factor on ATR% when computing the volatility-adjusted threshold.
    # The effective threshold is max(MIN_GAIN, PROFIT_ATR_SCALE * atr_pct),
    # so a smaller scale lets the fixed floor win more often and keeps
    # volatile periods from ratcheting the threshold out of reach.
    PROFIT_ATR_SCALE = 0.5
    # Forward window the profit label looks at. Independent of HORIZON so
    # tightening trading-peak detection doesn't also shorten the profit
    # horizon; defaults to a multiple of the trading horizon so PROFIT/LOSS
    # have a realistic chance of exceeding the threshold.
    PROFIT_HORIZON = 8

    # When True, ``get_profit_target`` returns path-independent peak-based
    # labels (PROFIT = window max forward gain ≥ threshold regardless of
    # whether downside hit first, LOSS = only downside, NEUTRAL = neither).
    # Validated via DebugSignalLearnability as ~1.5× more learnable than the
    # first-touch triple-barrier label. Default False preserves existing
    # comparison runs; opt in per-subclass.
    use_forward_peak_profit_label = True

                                                                                                                       
    use_forward_peak_regressor_filter = False 

    stoploss = -0.05

    # First-hour stop-loss grace (BaseStrategy): hold a wide stop for the
    # first 3h, then tighten to the -5% stop. Restores the "don't stop out on
    # entry noise" behaviour the confirm_trade_exit min-hold used to provide.
    # Sweep best (NNMT_MLX_Conv, no-retrain): 3h/-0.15 -> +3.4% vs -17% at 0h.
    # Default 24h since 040 (2026-10-24; sell_params above, range now 0-48h).
    stoploss_grace_hours = DecimalParameter(
        0.0, 48.0, default=24.0, decimals=1, space="sell", load=True, optimize=True
    )
    stoploss_grace_level = DecimalParameter(
        -0.30, -0.05, default=-0.15, decimals=2, space="sell", load=True, optimize=True
    )

    # ATR-adaptive stoploss now lives in BaseStrategy (flag + attrs) and
    # is enabled by default in BaseNNStrategy. Override the multiplier /
    # floor / cap here if NNMT-specific tuning diverges.

    # -----------
    # Hyperopt parameters
    # -----------

    # Consecutive signal filter (Note: increasing causes delay in real-time detection)
    min_consecutive_buys = IntParameter(
        1, 2, default=1, space="buy", optimize=True, load=True
    )

    # prediction

    optimize_bias = False

    bias_trading_sell = DecimalParameter(
        0.01,
        0.06,
        default=0.03,
        decimals=2,
        space="buy",
        optimize=optimize_bias,
        load=True,
    )
    bias_trading_buy = DecimalParameter(
        0.01,
        0.06,
        default=0.05,
        decimals=2,
        space="buy",
        optimize=optimize_bias,
        load=True,
    )
    bias_profit_low = DecimalParameter(
        0.05,
        0.18,
        default=0.09,
        decimals=2,
        space="buy",
        optimize=optimize_bias,
        load=True,
    )
    bias_profit_high = DecimalParameter(
        0.05,
        0.18,
        default=0.08,
        decimals=2,
        space="buy",
        optimize=optimize_bias,
        load=True,
    )

    # Confidence floor applied to the profit-head argmax. The shared
    # ``prediction_threshold`` (default 0.5) is too high for the profit head
    # because the profit task has a much lower learnability ceiling (MCC ~0.10
    # vs trading's 0.6+), so the model's max-class probability rarely clears
    # 0.5 and every bar falls back to NEUTRAL.  Default 0.4 is the value that
    # produced usable profit signals in manual testing.
    profit_prediction_threshold = DecimalParameter(
        0.2,
        0.5,
        default=0.4,
        decimals=2,
        space="buy",
        optimize=True,
        load=True,
    )

    apply_task_filters = BooleanParameter(
        default=False,
        space="buy",
        optimize=True,
        load=True,
    )

    # External forward-peak-gain regressor filter — opt-in.  When True,
    # ``process_predictions`` loads a per-pair RandomForestRegressor from
    # saved_data/ForwardPeakRegressor/<pair>.joblib (trained offline via
    # Debug/TrainForwardPeakRegressor.py) and zeros out trading BUY
    # predictions whose predicted vol-adjusted forward peak gain falls
    # below ``forward_peak_regressor_threshold``.  Stacks on top of
    # apply_task_filters — both can be enabled simultaneously.
    use_forward_peak_regressor_filter = False
    # Per-pair percentile cutoff applied to the regressor predictions.
    # 0.0 = never reject; 0.5 = reject bars below this pair's median
    # predicted forward peak; 0.9 = keep only the top 10%.  The percentile
    # mapping is calibrated at training time against each pair's own
    # score distribution, so the threshold has the same meaning across
    # pairs with very different vol-adjusted score scales.
    forward_peak_regressor_threshold = DecimalParameter(
        0.0,
        0.9,
        default=0.5,
        decimals=2,
        space="buy",
        optimize=True,
        load=True,
    )

    # Per-pair regressor cache.  Models load lazily on first prediction;
    # value ``False`` is sentinel for "tried and missing on disk" so we
    # don't hit the filesystem on every call.
    _forward_peak_regressor_cache: Dict[str, object] = {}
    # -----------
    # Class level parameters
    # -----------

    apply_label_conflict_resolution = True  # buy/sell label conflict resolution; GAN augmentation is separate (gan_augment)

    filter_signals = False  # don't double filter

    regime_lookback = 20  # Periods for regime detection
    volatility_lookback = 10  # Periods to calculate volatility
    risk_threshold = 0.02  # Risk threshold for binary classification

    PROFIT_TAKE_THRESHOLD = 0.02
    PROFIT_STOP_LOSS_THRESHOLD = 0.015

    task_thresholds = {
        "momentum": {"low": -0.5, "high": 0.6},
        "flow": {"low": -5.0, "high": 5.0},
        "profit": {"low": -0.006, "high": 0.006},
    }

    # -----------
    # Utility functions
    # -----------

    # Feature 030: the model key (Framework/ModelKey.py). This class declares the names it
    # owns; the lists merge along the MRO. ATTRIBUTES/METHODS shape trained weights;
    # IGNORED act only after the model. The audit test keeps every name classified.
    MODEL_KEY_ATTRIBUTES = (
        "PROFIT_HORIZON", "PROFIT_EMA_SPAN", "PROFIT_ATR_SCALE", "PROFIT_RANGE",
        "PROFIT_STOP_LOSS_THRESHOLD", "PROFIT_TAKE_THRESHOLD", "PROFIT_HEAD_GAIN_THRESHOLD",
        "_CLASSIFIER_ENTROPY_PENALTY", "_CLASSIFIER_MAX_EPOCHS", "_CLASSIFIER_TASK_WEIGHTS",
        "_FILTER_TASKS", "class_weights", "regime_lookback", "risk_threshold",
        "volatility_lookback", "profit_conflict_to_neutral", "learning_rate",
    )
    # 040 R2: use_forward_peak_regressor_filter is read only in process_predictions (after the
    # model), so it was re-keying identical weights; the rest act on the predictions or the exits.
    MODEL_KEY_IGNORED = (
        "bailout_min_bars", "bailout_min_loss", "bailout_require_consensus", "optimize_bias",
        "_forward_peak_regressor_cache", "use_forward_peak_regressor_filter",
        "prediction_threshold", "profit_prediction_threshold", "min_consecutive_buys",
        "apply_task_filters", "forward_peak_regressor_threshold", "enable_exit_signal",
        "exit_rvol_threshold", "stoploss_grace_hours", "stoploss_grace_level", "HEAD_CLASSES",
    )
    MODEL_KEY_METHODS = (
        "get_profit_target", "_get_profit_target_peak", "get_market_target", "get_risk_target",
        "get_flow_target", "get_momentum_target", "get_trading_classes", "get_class_weights",
        "_apply_classifier_overrides", "_balance_iteratively", "_apply_post_gan_scaler",
    )

    def get_class_weights(self, category_array, n_classes: int = 3):
        """Balanced class weights (total / (n_present * count)) over the classes PRESENT, indexed by class id over
        n_classes and normalised to sum to 1; an absent class gets weight 0.

        Identical to the previous version whenever every class is present (always on a training window). The
        previous version sized its array by the number of classes present, so a frame missing a class raised
        IndexError -- and populate_indicators calls get_training_labels at inference too, so a short window (a
        replay, a dry/live run on little history) crashed (found by 057, NNMT_LR_RI f03/f11). The model key
        records where this method is defined, not its source, so no model is re-keyed."""
        y = np.asarray(category_array, dtype=int)
        counts = np.bincount(y, minlength=n_classes).astype(float)
        present = counts > 0
        w = np.zeros(len(counts))
        w[present] = counts.sum() / (present.sum() * counts[present])
        return w / w.sum()

    def get_cumulative_distribution(self, probabilities: np.ndarray) -> np.ndarray:
        """Utility function to get cumulative distribution of probabilities"""
        bins = np.bincount(
            (probabilities * 10).astype(int), minlength=11
        )  # 0.0 to 1.0 in 0.1 steps
        percentages = bins / len(probabilities)
        cumulative = np.cumsum(percentages)
        return cumulative

    # -----------
    # Task-specific functions
    # -----------

    # Market Regime

    def get_market_target(self, dataframe: DataFrame) -> np.ndarray:
        """Classify market regimes using ADX and SMA alignment for better accuracy"""

        if "regime" not in dataframe.columns:
            raise ValueError("Regime column not found in dataframe")

        # save (non-lookahead) regime to dataframe
        regime = dataframe["regime"]

        # shift so that we get the future values for training
        regime = pd.Series(regime).shift(-self.lookahead_window + 1)
        regime = np.nan_to_num(
            regime,
            nan=MarketRegime.SIDEWAYS,
            posinf=MarketRegime.SIDEWAYS,
            neginf=MarketRegime.SIDEWAYS,
        ).astype(int)

        return regime

    # -----------

    # Risk Level

    def get_risk_target(self, dataframe: DataFrame) -> np.ndarray:
        """Calculate tri-state risk classification: LOW=0, NORMAL=1, HIGH=2"""

        if "risk" not in dataframe.columns:
            raise ValueError("Risk column not found in dataframe")

        risk_class = dataframe["risk"]

        # shift so that we get the future values for training
        risk_class = pd.Series(risk_class).shift(-self.lookahead_window + 1)
        risk_class = np.nan_to_num(
            risk_class,
            nan=RiskLevel.NORMAL,
            posinf=RiskLevel.NORMAL,
            neginf=RiskLevel.NORMAL,
        ).astype(int)

        return risk_class

    # -----------

    # Flow

    def get_flow_target(self, dataframe: DataFrame) -> np.ndarray:

        if "flow" not in dataframe.columns:
            raise ValueError("Flow column not found in dataframe")

        flow_classes = dataframe["flow"]

        # shift so that we get the future values for training
        flow_classes = pd.Series(flow_classes).shift(-self.lookahead_window + 1)
        flow_classes = flow_classes.fillna(FlowDirection.NEUTRAL)
        flow_classes = flow_classes.astype(int)

        # Optional: You may want to analyze the distribution of adx_change_target to set robust thresholds.
        # self.analyze_distribution("Flow_ADX_Change", adx_change_target)

        return flow_classes

    # -----------

    # Momentum

    def get_momentum_target(self, dataframe: DataFrame) -> np.ndarray:
        """Calculate momentum using indicators from dataframe"""

        if "momentum" not in dataframe.columns:
            raise ValueError("Momentum column not found in dataframe")

        momentum_classes = dataframe["momentum"]

        # shift so that we get the future values for training
        momentum_classes = pd.Series(momentum_classes).shift(-self.lookahead_window + 1)
        momentum_classes = momentum_classes.fillna(MomentumDirection.STABLE)
        momentum_classes = momentum_classes.astype(int)

        return momentum_classes

    # -----------

    # Profit

    PROFIT_RANGE = 0.15  # Use this to cap the max expected profit magnitude

    def get_profit_target(self, dataframe: DataFrame) -> np.ndarray:
        """Triple-barrier profit label.

        Scan the next ``PROFIT_HORIZON`` bars; label by which barrier the
        smoothed close hits FIRST:
          - PROFIT if forward gain reaches +pt_eff before forward loss reaches -sl_eff
          - LOSS   if forward loss reaches -sl_eff first
          - NEUTRAL if neither barrier is hit anywhere in the window

        Compared to the previous endpoint-at-t+H comparison: adjacent bars
        scan windows that overlap by ~96%, so labels cluster into runs
        instead of flipping bar-to-bar on a noisy endpoint sample. This is
        the standard "triple-barrier" labeling from Lopez de Prado.

        Set ``use_forward_peak_profit_label = True`` to use the
        path-independent peak-based labeling instead.
        """
        if getattr(self, "use_forward_peak_profit_label", False):
            return self._get_profit_target_peak(dataframe)

        # Note: "close", "high", "low" are raw columns, not normalized, so not checked
        df = dataframe
        n = len(df)
        classes = np.ones(n, dtype=int) * ProfitDirection.NEUTRAL

        horizon = int(self.PROFIT_HORIZON)
        pt = float(self.MIN_BUY_GAIN_THRESHOLD)
        sl = float(self.MIN_SELL_LOSS_THRESHOLD)

        close_raw = np.asarray(df["close"], dtype=float)
        close = (
            pd.Series(close_raw)
            .ewm(span=int(self.PROFIT_EMA_SPAN), adjust=False)
            .mean()
            .to_numpy()
        )

        # Volatility-adjusted thresholds using ATR percentage
        high = np.asarray(df["high"], dtype=float)
        low = np.asarray(df["low"], dtype=float)
        prev_close = np.roll(close_raw, 1)
        prev_close[0] = close_raw[0]
        tr1 = high - low
        tr2 = np.abs(high - prev_close)
        tr3 = np.abs(low - prev_close)
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = pd.Series(tr).ewm(alpha=1.0 / 14, adjust=False).mean().to_numpy()
        atr_pct = atr / np.maximum(close_raw, 1e-12)

        atr_scale = float(self.PROFIT_ATR_SCALE)
        for t in range(n - 1):
            end_idx = min(t + horizon + 1, n)
            window = close[t + 1 : end_idx]
            if window.size == 0:
                continue

            entry = close[t]
            gains = (window - entry) / entry

            vol_adj = atr_pct[t] * atr_scale
            pt_eff = max(pt, vol_adj)
            sl_eff = max(sl, vol_adj)

            profit_hits = np.flatnonzero(gains >= pt_eff)
            loss_hits = np.flatnonzero(gains <= -sl_eff)
            first_profit = profit_hits[0] if profit_hits.size else np.iinfo(np.int64).max
            first_loss = loss_hits[0] if loss_hits.size else np.iinfo(np.int64).max

            if first_profit == first_loss:  # neither hit (both sentinel)
                classes[t] = ProfitDirection.NEUTRAL
            elif first_profit < first_loss:
                classes[t] = ProfitDirection.PROFIT
            else:
                classes[t] = ProfitDirection.LOSS

        # Note that we cannot add this to the main dataframe
        # because it is inherently looking ahead in time
        return classes

    def _get_profit_target_peak(self, dataframe: DataFrame) -> np.ndarray:
        """Path-independent peak-based profit label.

        For each bar t, look at the next ``PROFIT_HORIZON`` bars:
          - PROFIT  if max forward gain ≥ +pt_eff (window had upside,
                    regardless of whether downside also occurred)
          - LOSS    if max forward gain < +pt_eff AND min forward gain
                    ≤ -sl_eff (window had ONLY downside)
          - NEUTRAL otherwise (neither barrier reached)

        Both-hit bars are labeled PROFIT — the upside was capturable, so a
        buy-side filter should let those through; the strategy's stop-loss
        handles the downside.
        """
        df = dataframe
        n = len(df)
        classes = np.ones(n, dtype=int) * ProfitDirection.NEUTRAL

        horizon = int(self.PROFIT_HORIZON)
        pt = float(self.MIN_BUY_GAIN_THRESHOLD)
        sl = float(self.MIN_SELL_LOSS_THRESHOLD)

        close_raw = np.asarray(df["close"], dtype=float)
        close = (
            pd.Series(close_raw)
            .ewm(span=int(self.PROFIT_EMA_SPAN), adjust=False)
            .mean()
            .to_numpy()
        )

        high = np.asarray(df["high"], dtype=float)
        low = np.asarray(df["low"], dtype=float)
        prev_close = np.roll(close_raw, 1)
        prev_close[0] = close_raw[0]
        tr = np.maximum(
            high - low,
            np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
        )
        atr = pd.Series(tr).ewm(alpha=1.0 / 14, adjust=False).mean().to_numpy()
        atr_pct = atr / np.maximum(close_raw, 1e-12)

        atr_scale = float(self.PROFIT_ATR_SCALE)
        for t in range(n - 1):
            end_idx = min(t + horizon + 1, n)
            window = close[t + 1 : end_idx]
            if window.size == 0:
                continue

            entry = close[t]
            gains = (window - entry) / entry

            vol_adj = atr_pct[t] * atr_scale
            pt_eff = max(pt, vol_adj)
            sl_eff = max(sl, vol_adj)

            max_gain = float(gains.max())
            max_loss = float(gains.min())

            if max_gain >= pt_eff:
                classes[t] = ProfitDirection.PROFIT
            elif max_loss <= -sl_eff:
                classes[t] = ProfitDirection.LOSS

        return classes

    # -----------

    def add_additional_indicators(self, dataframe: DataFrame):
        """Add any additional indicators to the dataframe"""

        # we also want the parent class to add its indicators
        dataframe = super().add_additional_indicators(dataframe)

        # Initialize training indicators
        dataframe["%train_buy"] = 0
        dataframe["%train_sell"] = 0

        # Add missing indicators that lookahead analysis expects (with default values)
        dataframe["%train_trading"] = 1
        dataframe["%train_risk"] = 1
        dataframe["%train_momentum"] = 1
        dataframe["%train_regime"] = 1
        dataframe["%train_flow"] = 1
        dataframe["%train_profit"] = 1
        dataframe["%trading"] = 1
        dataframe["%risk"] = 1
        dataframe["%momentum"] = 1
        dataframe["%regime"] = 1
        dataframe["%flow"] = 1
        dataframe["%profit"] = 1
        dataframe["enter_tag"] = ""
        dataframe["enter_long"] = 0
        dataframe["exit_tag"] = ""
        dataframe["exit_long"] = 0
        dataframe["predict_buy"] = 0
        dataframe["predict_sell"] = 0
        self.dbg_curr_df = dataframe

        # if "profit" not in self.include_list:
        #     self.include_list.append("profit")

        # print(f"DEBUG: dataframe columns: {dataframe.columns}")
        return dataframe

    # -----------

    class_weights = {}

    def get_training_labels(self, dataframe: DataFrame):

        # Point the debug frame at the CURRENT dataframe before computing any
        # labels. get_trading_classes() writes its %train_buy / %train_sell
        # columns into self.dbg_curr_df, and it runs BELOW -- so without this
        # the attribute still holds whatever frame was processed last.
        #
        # At training time that was harmless: one call, one frame. Called per
        # PAIR at inference (as an oracle arm does) it raised
        #   ValueError: Length of values (16269) does not match length (35009)
        # as soon as two pairs differed in length. It only ever survived where
        # every pair happened to have identical history.
        self.dbg_curr_df = dataframe

        profit_targets = self.get_profit_target(dataframe)
        regime_targets = self.get_market_target(dataframe)
        momentum_targets = self.get_momentum_target(dataframe)
        risk_targets = self.get_risk_target(dataframe)
        flow_targets = self.get_flow_target(dataframe)
        trading_targets = self.get_trading_classes(
            dataframe,
            profit_targets,
            regime_targets,
            momentum_targets,
            risk_targets,
            flow_targets,
        )

        # DEBUG: check that all tasks have the same length:
        if (
            len(profit_targets) != len(regime_targets)
            or len(profit_targets) != len(momentum_targets)
            or len(profit_targets) != len(risk_targets)
            or len(profit_targets) != len(flow_targets)
            or len(profit_targets) != len(trading_targets)
        ):
            self.debug_print("All tasks must have the same length")
            self.debug_print(f"profit_targets length: {len(profit_targets)}")
            self.debug_print(f"regime_targets length: {len(regime_targets)}")
            self.debug_print(f"momentum_targets length: {len(momentum_targets)}")
            self.debug_print(f"risk_targets length: {len(risk_targets)}")
            self.debug_print(f"flow_targets length: {len(flow_targets)}")
            self.debug_print(f"trading_targets length: {len(trading_targets)}")

        labels = {}
        labels["profit"] = profit_targets
        labels["regime"] = regime_targets
        labels["momentum"] = momentum_targets
        labels["risk"] = risk_targets
        labels["flow"] = flow_targets
        labels["trading"] = trading_targets

        # save class weights for later
        self.class_weights = {}
        self.class_weights["profit"] = self.get_class_weights(profit_targets)
        self.class_weights["regime"] = self.get_class_weights(regime_targets)
        self.class_weights["momentum"] = self.get_class_weights(momentum_targets)
        self.class_weights["risk"] = self.get_class_weights(risk_targets)
        self.class_weights["flow"] = self.get_class_weights(flow_targets)
        self.class_weights["trading"] = self.get_class_weights(trading_targets)

        # DEBUG: copy training data into debug columns of the main dataframe
        self.dbg_curr_df = dataframe
        offset = np.shape(self.dbg_curr_df)[0] - len(profit_targets)
        self.dbg_curr_df.loc[offset:, "%train_profit"] = profit_targets
        self.dbg_curr_df.loc[offset:, "%train_regime"] = regime_targets
        self.dbg_curr_df.loc[offset:, "%train_momentum"] = momentum_targets
        self.dbg_curr_df.loc[offset:, "%train_risk"] = risk_targets
        self.dbg_curr_df.loc[offset:, "%train_flow"] = flow_targets
        self.dbg_curr_df.loc[offset:, "%train_trading"] = trading_targets

        return labels

    # -----------

    def _task_num_classes(self, task: str) -> int:
        """041: the class count of a task's label (the one-hot width). Every NNMT task has 3; NNMT2 overrides."""
        return 3

    def get_training_class_weights(self, train_labels=None, validation_labels=None):
        """Get the class weights for the training data

        Args:
            train_labels: Augmented training labels (balanced distribution) - used for weight calculation
            validation_labels: Validation/test labels (real-world imbalanced distribution) - NOT used for weight calculation

        Note: We calculate weights from train_labels (after augmentation) because they represent the
        actual distribution the model will see during training. This ensures Focal Loss is
        calibrated for the data it's actually processing.
        """
        labels_to_use = train_labels

        if labels_to_use is None:
            # Fall back to train_labels if validation_labels not provided (backward compatibility)
            labels_to_use = train_labels

        if labels_to_use is None:
            # Fall back to stored labels if available
            if (
                hasattr(self, "_augmented_labels")
                and self._augmented_labels is not None
            ):
                labels_to_use = self._augmented_labels

        # If we have labels (either from parameter or stored), recalculate weights from them
        if labels_to_use is not None and isinstance(labels_to_use, dict):
            # Determine which labels we're using for clear logging
            print(f"    Calculating class weights from augmented training data...")
            # Recalculate weights based on labels
            calculated_weights = {}
            for task_name, task_labels in labels_to_use.items():
                # Convert one-hot to class indices
                class_indices = task_labels.argmax(axis=1)
                counts = np.bincount(class_indices, minlength=3)
                print(
                    f"      {task_name} distribution: {counts} [{counts[0]/len(class_indices)*100:.1f}%, {counts[1]/len(class_indices)*100:.1f}%, {counts[2]/len(class_indices)*100:.1f}%]"
                )
                calculated_weights[task_name] = self.get_class_weights(class_indices)
            self.class_weights = calculated_weights

        return self.class_weights

    # -----------

    def prepare_training_data(
        self,
        dataframes: List[DataFrame],
        labels_list,
        norm: bool = True,
        pair_names: Optional[List[str]] = None,
    ):
        """Prepare the training data"""

        if not isinstance(dataframes, (list, tuple)):
            dataframes = [dataframes]
        if not isinstance(labels_list, (list, tuple)):
            labels_list = [labels_list]

        if len(dataframes) == 0:
            raise ValueError("No dataframes supplied to prepare_training_data")

        if len(dataframes) != len(labels_list):
            raise ValueError(
                "Mismatched dataframe/label counts in prepare_training_data"
            )

        aggr_tsr_train = None
        aggr_tsr_test = None
        aggr_train_labels: Optional[Dict[str, np.ndarray]] = None
        aggr_test_labels: Optional[Dict[str, np.ndarray]] = None

        for pair_idx, dataframe in enumerate(dataframes):
            labels = labels_list[pair_idx]
            if not isinstance(labels, dict):
                raise ValueError("Multi-task labels must be a dictionary per pair")

            pair_labels = {task: np.asarray(values) for task, values in labels.items()}
            if norm:
                if getattr(self, "use_post_gan_scaling", False):
                    # v2 path A: feed the GAN raw (clean_for_tensor), matching
                    # CreateMTGANBase. The column-aware main_tensor_scaler is
                    # applied AFTER augmentation in preprocess_training_data.
                    df_norm = self.clean_for_tensor(dataframe)
                else:
                    df_norm = self.scale_dataframe(dataframe)
            else:
                df_norm = dataframe.copy()

            min_length = min(
                [len(df_norm)] + [len(values) for values in pair_labels.values()]
            )
            if min_length <= self.seq_len:
                self.debug_print(
                    f"    Skipping pair {pair_idx} due to insufficient data ({min_length} rows)"
                )
                continue

            df_norm = df_norm.iloc[:min_length].reset_index(drop=True)
            for task in pair_labels:
                pair_labels[task] = pair_labels[task][:min_length]

            split_idx = int(self.TRAIN_DATA_SPLIT * len(df_norm))
            buffer_size = self.seq_len - 1
            train_end = max(split_idx - buffer_size, self.seq_len)
            test_start = train_end

            train_df = df_norm.iloc[:train_end].reset_index(drop=True)
            test_df = df_norm.iloc[test_start:].reset_index(drop=True)

            train_label_segment = {
                task: values[:train_end] for task, values in pair_labels.items()
            }
            test_label_segment = {
                task: values[test_start:] for task, values in pair_labels.items()
            }

            train_df, train_label_segment = self.enhance_training_data(
                train_df, train_label_segment
            )

            train_one_hot = {
                task: self.dataframeUtils.one_hot_encode(
                    np.asarray(vals).astype(int), self._task_num_classes(task)
                )
                for task, vals in train_label_segment.items()
            }
            test_one_hot = {
                task: self.dataframeUtils.one_hot_encode(
                    np.asarray(vals).astype(int), self._task_num_classes(task)
                )
                for task, vals in test_label_segment.items()
            }

            tsr_train = self.dataframeUtils.df_to_tensor(
                train_df, self.seq_len, method=0
            )
            tsr_test = self.dataframeUtils.df_to_tensor(test_df, self.seq_len, method=0)

            offset = self.seq_len - 1
            for task in train_one_hot:
                train_one_hot[task] = train_one_hot[task][offset:]
                test_one_hot[task] = test_one_hot[task][offset:]

            if len(tsr_train) == 0 or len(tsr_test) == 0:
                self.debug_print(
                    f"    Skipping pair {pair_idx} due to zero-length tensors after windowing"
                )
                continue

            if aggr_tsr_train is None:
                aggr_tsr_train = tsr_train
                aggr_tsr_test = tsr_test
                aggr_train_labels = {
                    task: train_one_hot[task] for task in train_one_hot
                }
                aggr_test_labels = {task: test_one_hot[task] for task in test_one_hot}
            else:
                aggr_tsr_train = np.concatenate([aggr_tsr_train, tsr_train], axis=0)
                aggr_tsr_test = np.concatenate([aggr_tsr_test, tsr_test], axis=0)
                for task in train_one_hot:
                    aggr_train_labels[task] = np.concatenate(
                        [aggr_train_labels[task], train_one_hot[task]], axis=0
                    )
                    aggr_test_labels[task] = np.concatenate(
                        [aggr_test_labels[task], test_one_hot[task]], axis=0
                    )

        if (
            aggr_tsr_train is None
            or aggr_tsr_test is None
            or aggr_train_labels is None
            or aggr_test_labels is None
        ):
            raise ValueError("No valid training data produced in prepare_training_data")

        self._augmented_labels = aggr_train_labels

        # 5th value = per-sample P&L weights (base train_model unpacks 5); the
        # multi-task path does not use P&L-magnitude weighting, so None.
        return aggr_tsr_train, aggr_tsr_test, aggr_train_labels, aggr_test_labels, None

    # -----------

    def preprocess_training_data(
        self, dataframe, train_data, test_data, train_labels, test_labels
    ):
        """Multi-task GAN augmentation against the windowed 3-D tensor.

        Single-task strategies augment in BaseNNStrategy.enhance_training_data
        (operating on the pre-windowed 2-D DataFrame). Multi-task strategies
        cannot do that because the GAN backends (e.g. MT_CTAB_GAN) are
        trained on flattened 16-step windows: each generated row is a
        whole sequence, shape ``(n, T*F)``. The natural pairing is the
        post-windowing 3-D tensor produced by prepare_training_data,
        which is what arrives here.

        Flow:
          1. Bail out unless gan_augment is on, gan_type is multi-task,
             labels look like a multi-task dict, and train_data is a 3-D
             tensor.
          2. Load the GAN with strict metadata validation (same checks
             BaseNNStrategy.enhance_training_data uses).
          3. Wrap the interface so generate() returns (n, T, F) ndarrays
             instead of the (n, T*F) DataFrames the backend natively
             produces. The reshape interprets the flat columns as
             ``[t=0 features..., t=1 features..., ..., t=T-1 features]``,
             matching how the GAN was trained on flattened windows.
          4. Resolve passthrough column names to integer indices into
             the F axis -- the 3-D path of swap_passthrough_columns
             swaps whole (T,) sequences per index, preserving temporal
             structure of deterministic features (calendar sin/cos).
          5. Hand the 3-D real tensor + dict-of-one-hot labels to
             balance_multi_task. It iterates, calling the wrapped
             interface, swapping passthrough columns, and concatenating
             along the leading axis so the augmented output stays in
             (N_total, T, F) form.

        Returns the augmented (train_data, test_data, train_labels,
        test_labels) -- only train_data and train_labels change; test
        data passes through untouched.
        """
        # Pass-through if augmentation is disabled or this isn't the
        # multi-task path. Anything we don't handle here keeps the
        # parent's no-op behavior.
        if self.gan_type == GANType.NONE or not getattr(self, "gan_augment", False):
            return super().preprocess_training_data(
                dataframe, train_data, test_data, train_labels, test_labels
            )
        if self.gan_type not in self._MULTI_TASK_GAN_TYPES:
            return super().preprocess_training_data(
                dataframe, train_data, test_data, train_labels, test_labels
            )
        if not isinstance(train_labels, dict) or not train_labels:
            return super().preprocess_training_data(
                dataframe, train_data, test_data, train_labels, test_labels
            )
        if not isinstance(train_data, np.ndarray) or train_data.ndim != 3:
            self.debug_print(
                f"    preprocess_training_data: expected 3-D ndarray train_data, "
                f"got {type(train_data).__name__} "
                f"shape={getattr(train_data, 'shape', None)} -- skipping multi-task GAN balance"
            )
            return super().preprocess_training_data(
                dataframe, train_data, test_data, train_labels, test_labels
            )
        if train_data.shape[0] == 0:
            return super().preprocess_training_data(
                dataframe, train_data, test_data, train_labels, test_labels
            )

        # Lazy imports -- the GAN stack pulls in TF / MLX which we don't
        # want to import for strategies that never enable augmentation.
        from GANs.GANInterface import GANInterface, GANMetadataMismatchError  # noqa: E402
        from GANs.paths import gan_save_path  # noqa: E402

        save_path = gan_save_path(
            self.get_storage_location(),
            self.gan_type,
            use_pca=bool(getattr(self, "use_pca_reduction", False)),
            post_gan_scaling=bool(getattr(self, "use_post_gan_scaling", False)),
        )
        interface = GANInterface(self.gan_type, save_path=save_path)
        expected = self._gan_expected_metadata(dataframe)
        try:
            interface.load(expected=expected)
        except GANMetadataMismatchError:
            raise
        except FileNotFoundError as load_err:
            raise RuntimeError(
                f"GAN model not found at {save_path}. "
                f"Train it first via the corresponding Create* strategy "
                f"(gan_type={self.gan_type.name}). "
                f"Underlying error: {load_err}"
            ) from load_err
        except Exception as load_err:
            raise RuntimeError(
                f"Failed to load GAN model at {save_path}: {load_err}"
            ) from load_err

        T, F = int(train_data.shape[1]), int(train_data.shape[2])
        wrapped_interface = _UnflattenedGenerateWrapper(interface, T=T, F=F)

        aug_train_data, aug_train_labels = self._invoke_balance_multi_task(
            wrapped_interface,
            train_data,
            train_labels,
            dataframe=dataframe,
        )

        return aug_train_data, test_data, aug_train_labels, test_labels

    # -----------

    def get_predictions(self, dataframe: DataFrame, classifier: KerasBasePredictor):
        """Get the predictions from the model"""

        # empty dictionary for use in error cases
        dlen = np.shape(dataframe)[0]
        predictions_dict = {}
        predictions_dict["trading"] = np.ones(dlen, dtype=int)
        predictions_dict["regime"] = np.ones(dlen, dtype=int)
        predictions_dict["risk"] = np.ones(dlen, dtype=int)
        predictions_dict["momentum"] = np.ones(dlen, dtype=float)
        predictions_dict["flow"] = np.ones(dlen, dtype=float)
        predictions_dict["profit"] = np.ones(dlen, dtype=float)

        if classifier is None:
            # print("    no classifier for predictions")
            raise Exception("No classifier for predictions")

        # Get multi-task predictions
        try:
            # # Debug: print data shape before prediction
            # self.debug_print(f"    DEBUG: Input data shape: {data.shape}")
            # self.debug_print(f"    DEBUG: Actual features: {data.shape[-1]}")
            df_norm = self.scale_dataframe(dataframe)
            df_tensor = self.dataframeUtils.df_to_tensor(
                df_norm, self.seq_len, method=0
            )
            multi_predictions = classifier.predict(df_tensor)

        except Exception as e:
            log.error(f"    Prediction failed: {e}")
            self.debug_print(f"    ERROR: Prediction failed: {e}")
            self.debug_print(f"    Exception type: {type(e)}")
            self.debug_print(f"    Traceback: {traceback.format_exc()}")
            return predictions_dict

        # Debug: print what we're getting

        self.debug_print(
            f"    DEBUG: multi_predictions keys: {list(multi_predictions.keys())}"
        )

        # extract arrays from dictionary
        try:
            trading_predictions = multi_predictions["trading"]
            regime_predictions = multi_predictions["regime"]
            risk_predictions = multi_predictions["risk"]
            momentum_predictions = multi_predictions["momentum"]
            flow_predictions = multi_predictions["flow"]
            profit_predictions = multi_predictions["profit"]

        except (KeyError, IndexError, TypeError) as e:
            log.error(f"    Failed to extract predictions: {e}")
            self.debug_print(f"    ERROR: Failed to extract predictions: {e}")
            self.debug_print(f"    multi_predictions: {multi_predictions}")
            return predictions_dict

        # Ensure predictions are numpy arrays and properly shaped
        trading_predictions = np.array(trading_predictions)
        regime_predictions = np.array(regime_predictions)
        risk_predictions = np.array(risk_predictions)
        momentum_predictions = np.array(momentum_predictions)
        flow_predictions = np.array(flow_predictions)
        profit_predictions = np.array(profit_predictions)

        # Clean predictions (handle NaN/Inf only)
        trading_predictions = np.nan_to_num(
            trading_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )
        regime_predictions = np.nan_to_num(
            regime_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )
        risk_predictions = np.nan_to_num(
            risk_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )
        profit_predictions = np.nan_to_num(
            profit_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )
        momentum_predictions = np.nan_to_num(
            momentum_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )
        flow_predictions = np.nan_to_num(
            flow_predictions, nan=0.0, posinf=0.0, neginf=0.0
        )

        # 040 R8: keep every head's class probabilities (rows aligned with the predictions) so
        # process_predictions can expose them as %-columns -- for screens and table-reading arms,
        # never as model inputs (every ^% column is dropped from the features).
        self._head_probs = {
            "trading": trading_predictions, "regime": regime_predictions,
            "risk": risk_predictions, "momentum": momentum_predictions,
            "flow": flow_predictions, "profit": profit_predictions,
        }

        # convert the probability matrices into classes
        # Note the use of hyperparameters for the tasks that use bias

        trading_threshold = self.prediction_threshold.value
        pred_threshold = min(trading_threshold, self.profit_prediction_threshold.value)
        # print(f"    prediction threshold: {pred_threshold}")

        predictions_dict["trading"] = self.argmax_with_threshold(
            trading_predictions,
            threshold=trading_threshold,
            default_class=TradingAction.HOLD,
        )
        # predictions_dict["trading"] = self.argmax_with_bias(
        #     trading_predictions,
        #     bias_map={0: self.bias_trading_sell.value, 2: self.bias_trading_buy.value},
        #     threshold=pred_threshold,
        #     default_class=TradingAction.HOLD,
        # )
        predictions_dict["regime"] = self.argmax_with_threshold(
            regime_predictions,
            threshold=pred_threshold,
            default_class=MarketRegime.SIDEWAYS,
        )
        predictions_dict["risk"] = self.argmax_with_threshold(
            risk_predictions, threshold=pred_threshold, default_class=RiskLevel.NORMAL
        )
        predictions_dict["momentum"] = self.argmax_with_threshold(
            momentum_predictions,
            threshold=pred_threshold,
            default_class=MomentumDirection.STABLE,
        )
        predictions_dict["flow"] = self.argmax_with_threshold(
            flow_predictions,
            threshold=pred_threshold,
            default_class=FlowDirection.NEUTRAL,
        )
        predictions_dict["profit"] = self.argmax_with_threshold(
            profit_predictions,
            threshold=pred_threshold,
            default_class=ProfitDirection.NEUTRAL,
        )
        # predictions_dict["profit"] = self.argmax_with_bias(
        #     profit_predictions,
        #     bias_map={0: self.bias_profit_low.value, 2: self.bias_profit_high.value},
        #     threshold=pred_threshold,
        #     default_class=ProfitDirection.NEUTRAL,
        # )

        # DEBUG:
        self.print_probability_stats(
            "Trading", "Sell", trading_predictions[:, TradingAction.SELL], trading_threshold
        )
        self.print_probability_stats(
            "Trading", "Hold", trading_predictions[:, TradingAction.HOLD], trading_threshold
        )
        self.print_probability_stats(
            "Trading", "Buy", trading_predictions[:, TradingAction.BUY], trading_threshold
        )
        return predictions_dict

    # -----------

    def process_predictions(self, dataframe: DataFrame, predictions):
        """Process the predictions. Ideally, set up dataframe["predict_buy"] and dataframe["predict_sell"]"""

        trading_predictions = predictions["trading"]
        regime_predictions = predictions["regime"]
        risk_predictions = predictions["risk"]
        momentum_predictions = predictions["momentum"]
        flow_predictions = predictions["flow"]
        profit_predictions = predictions["profit"]

        apply_task_filters = self.apply_task_filters.value
        if apply_task_filters:
            active = self._active_filter_tasks()
            skipped = [t for t in self._FILTER_TASKS if t not in active]
            if skipped:
                self.debug_print(
                    f"    task filter: ignoring {skipped} — loss weight 0, so "
                    f"those heads are untrained and their predictions are noise"
                )
            trading_predictions = self._filter_trading_by_tasks(
                trading_predictions,
                profit_predictions,
                regime_predictions,
                momentum_predictions,
                flow_predictions,
                active_tasks=active,
            )

        if getattr(self, "use_forward_peak_regressor_filter", False):
            trading_predictions = self._filter_trading_by_forward_peak(
                trading_predictions, dataframe,
            )

        # Filter for consecutive buy predictions to reduce noise (VECTORIZED)
        buy_signals = trading_predictions == TradingAction.BUY
        min_consecutive = self.min_consecutive_buys.value

        if min_consecutive > 0:
            # Find the start and end of each consecutive sequence
            # Pad with False to handle edge cases
            padded_signals = np.concatenate([[False], buy_signals, [False]])

            # Find transitions: True->False and False->True
            transitions = np.diff(padded_signals.astype(int))
            starts = np.where(transitions == 1)[0]  # False->True
            ends = np.where(transitions == -1)[0]  # True->False

            # Create mask for valid sequences (length >= min_consecutive)
            valid_buy_mask = np.zeros_like(buy_signals, dtype=bool)

            for start, end in zip(starts, ends):
                seq_length = end - start
                if seq_length >= min_consecutive:
                    # Mark all positions in this sequence as valid
                    valid_buy_mask[start:end] = True

            # Convert isolated single buy signals back to hold
            trading_predictions[buy_signals & ~valid_buy_mask] = TradingAction.HOLD

        # DEBUG: this is a bit naughty, but add results to the current dataframe (not supposed to know this)
        offset = len(dataframe) - len(trading_predictions)
        dataframe["%trading"] = 0.0
        dataframe["%regime"] = 0.0
        dataframe["%momentum"] = 0.0
        dataframe["%risk"] = 0.0
        dataframe["%flow"] = 0.0
        dataframe["%profit"] = 0.0
        # Use the FINAL predictions (after all filtering and conversions), not raw argmax
        dataframe.loc[offset:, "%trading"] = trading_predictions
        dataframe.loc[offset:, "%regime"] = regime_predictions
        dataframe.loc[offset:, "%risk"] = risk_predictions

        dataframe.loc[offset:, "%momentum"] = momentum_predictions
        dataframe.loc[offset:, "%flow"] = flow_predictions
        dataframe.loc[offset:, "%profit"] = profit_predictions

        self.debug_print("    Model predictions, after filtering:")
        self.print_distribution_compact("  Trading", trading_predictions)
        self.print_distribution_compact("  Risk", risk_predictions)
        self.print_distribution_compact("  Market Regime", regime_predictions)
        self.print_distribution_compact("  Momentum", momentum_predictions)
        self.print_distribution_compact("  Flow", flow_predictions)
        self.print_distribution_compact("  Profit", profit_predictions)

        self._write_head_probabilities(dataframe)

        # add results to the main dataframe
        dataframe.loc[offset:, "predict_buy"] = np.where(
            trading_predictions == TradingAction.BUY, 1, 0
        )
        dataframe.loc[offset:, "predict_sell"] = np.where(
            trading_predictions == TradingAction.SELL, 1, 0
        )
        return dataframe

    #: 040 R8: head -> class names, in class-index order (the column suffixes of %p_<head>_<class>)
    HEAD_CLASSES = {
        "regime": ("bear", "side", "bull"), "risk": ("low", "normal", "high"),
        "momentum": ("down", "stable", "up"), "flow": ("down", "neutral", "up"),
        "profit": ("loss", "neutral", "profit"),
    }

    def _write_head_probabilities(self, dataframe: DataFrame) -> None:
        """040 R8: the trading head as %predict_prob_sell/hold/buy (the NNNC columns the signal
        tables and the width sizer read) and every auxiliary head as %p_<head>_<class>. NaN outside
        the predicted rows (0.0 would read as "confidently not this class"). Display/research
        columns only: entries still come from predict_buy."""
        probs = getattr(self, "_head_probs", None) or {}
        n = len(dataframe)
        cols = {}
        for head, names in (("trading", ("%predict_prob_sell", "%predict_prob_hold", "%predict_prob_buy")),
                            *((h, tuple(f"%p_{h}_{c}" for c in cl)) for h, cl in self.HEAD_CLASSES.items())):
            p = probs.get(head)
            ok = p is not None and np.ndim(p) == 2 and np.shape(p)[1] == len(names) and len(p) <= n
            for k, name in enumerate(names):
                col = np.full(n, np.nan, dtype=float)
                if ok:
                    col[n - len(p):] = p[:, k]
                cols[name] = col
        for name, col in cols.items():
            dataframe[name] = col

    # -----------
    # Forward-peak-gain regressor filter
    # -----------

    def _get_forward_peak_regressor(self, pair: str):
        """Lazy-load the per-pair regressor; cache the result.

        Caches ``False`` for pairs whose model file is missing so we don't
        hit the filesystem on every call. Returns the sklearn model or
        ``None`` if unavailable.
        """
        cached = self._forward_peak_regressor_cache.get(pair, None)
        if cached is False:
            return None
        if cached is not None:
            return cached

        storage_root = Path(self.get_storage_location())
        model = _FPR.load(_FPR.model_path(storage_root, pair))
        if model is None:
            log.warning(
                f"ForwardPeakRegressor: no model on disk for {pair} at "
                f"{_FPR.model_path(storage_root, pair)} — filter disabled "
                f"for this pair. Run TrainForwardPeakRegressor.py first."
            )
            self._forward_peak_regressor_cache[pair] = False
            return None
        self._forward_peak_regressor_cache[pair] = model
        return model

    def _filter_trading_by_forward_peak(
        self, trading_predictions: np.ndarray, dataframe: DataFrame,
    ) -> np.ndarray:
        """Zero out BUY predictions whose regressor score is below threshold.

        Sells are not filtered — the regressor is trained on upside peaks
        only (path-independent forward-max gain), so it has no view on the
        downside that would justify a sell.
        """
        pair = getattr(self, "curr_pair", None)
        if pair is None:
            return trading_predictions
        model = self._get_forward_peak_regressor(pair)
        if model is None:
            return trading_predictions

        # Use percentile ranks so the threshold has the same meaning across
        # pairs with very different vol-adjusted score scales.
        ranks = _FPR.predict_percentile(model, dataframe)
        # Predictions are bar-aligned to the tail of the dataframe (see
        # offset handling in process_predictions). Align here too.
        offset = len(ranks) - len(trading_predictions)
        if offset > 0:
            ranks = ranks[offset:]
        elif offset < 0:
            # Shouldn't happen — predictions vector is longer than dataframe.
            return trading_predictions

        threshold = float(self.forward_peak_regressor_threshold.value)
        weak_buy = (trading_predictions == TradingAction.BUY) & (ranks < threshold)
        out = trading_predictions.copy()
        out[weak_buy] = TradingAction.HOLD

        if int(weak_buy.sum()) > 0:
            self.debug_print(
                f"    ForwardPeakRegressor: rejected {int(weak_buy.sum())}/"
                f"{int((trading_predictions == TradingAction.BUY).sum())} BUY "
                f"signals on {pair} (percentile threshold={threshold:.2f})"
            )
        return out

    # ------------------------------------------------------------------ #
    # Model-prediction bailout                                            #
    # ------------------------------------------------------------------ #
    # When a trade is underwater, the model's per-bar predictions can flag
    # that the setup has turned bad before the trailing-stop triggers.
    # The hook below reads the latest %profit and %regime predictions
    # (written into the dataframe by process_predictions) and exits when
    # either flips to its adverse class. Catches falling-knife buys that
    # the entry-side filters can't pre-screen — the leverage is on the
    # exit side, where the model gets fresh evidence after entry.

    # Only consider bailout when the trade is at least this deep underwater.
    # Above this, normal profit-based exits handle things. Too tight and
    # bailouts fire on tick noise; too loose and the trailing-stop fires
    # first anyway. -1.5% is a starting point — trailing-stop bleeds at
    # -5.23%, so saving even -3% per stopped trade is a meaningful lever.
    bailout_min_loss: float = -1.0

    # Minimum bars in trade before bailout is allowed. Prevents bailing
    # on tick-zero noise where the model briefly disagrees with itself
    # immediately after entry. 4 bars on 15m = 1 hour.
    bailout_min_bars: int = 2

    # When True, require BOTH profit==LOSS AND regime==BEAR before
    # bailing (consensus mode). When False, either signal triggers exit
    # (more permissive — fires earlier but with more false positives
    # given the profit head's MCC ceiling of ~0.20).
    bailout_require_consensus: bool = False

    def strategy_custom_exit(
        self,
        pair: str,
        trade,
        current_time,
        current_rate: float,
        current_profit: float,
        dataframe,
        last_candle,
        **kwargs,
    ) -> Optional[str]:
        """Model-prediction bailout for underwater trades.

        Reads ``%profit`` and ``%regime`` from the latest candle (written
        by process_predictions). Returns an exit-reason string when the
        model's view of the setup has turned adverse; otherwise None to
        let the static stoploss / trailing-stop handle it.
        """
        if current_profit > self.bailout_min_loss:
            return None

        # Bars-in-trade gate — 15m candles assumed.
        time_delta = current_time - trade.open_date_utc
        minutes_in_trade = time_delta.total_seconds() / 60.0
        if minutes_in_trade < self.bailout_min_bars * 15:
            return None

        try:
            profit_pred = int(last_candle.get("%profit", ProfitDirection.NEUTRAL))
            regime_pred = int(last_candle.get("%regime", MarketRegime.SIDEWAYS))
        except (TypeError, ValueError):
            return None

        profit_says_loss = profit_pred == int(ProfitDirection.LOSS)
        regime_says_bear = regime_pred == int(MarketRegime.BEAR)

        if self.bailout_require_consensus:
            should_bail = profit_says_loss and regime_says_bear
        else:
            should_bail = profit_says_loss or regime_says_bear

        if should_bail:
            tag = "bailout_consensus" if (profit_says_loss and regime_says_bear) else (
                "bailout_profit" if profit_says_loss else "bailout_regime"
            )
            return tag
        return None

    # Tasks the filter can consult, in the order their conditions are built.
    # NOTE ``risk`` is deliberately absent: it was accepted as an argument for a
    # long time and never referenced, which made it look load-bearing.
    _FILTER_TASKS = ("profit", "regime", "momentum", "flow")

    def _active_filter_tasks(self) -> tuple:
        """Filter tasks whose heads actually receive gradient.

        A task with loss weight 0 is never trained (``MLXClassifierMultiTask``
        multiplies each task loss by its normalised weight), so its predictions
        are whatever the initialisation produced.  Gating entries on that is
        gating on noise — and worse, an untrained head settles on an arbitrary
        near-constant class, so its condition is either a permanent free pass or
        permanently false, at random per training run.

        This matters even while ``apply_task_filters`` defaults to False,
        because it is a hyperopt ``BooleanParameter(optimize=True)`` and can be
        switched on by a search.
        """
        weights = getattr(self, "_CLASSIFIER_TASK_WEIGHTS", None)
        if not weights:
            return self._FILTER_TASKS
        return tuple(t for t in self._FILTER_TASKS if float(weights.get(t, 1.0)) > 0.0)

    def _filter_trading_by_tasks(
        self,
        trading_predictions: np.ndarray,
        profit_predictions: np.ndarray,
        regime_predictions: np.ndarray,
        momentum_predictions: np.ndarray,
        flow_predictions: np.ndarray,
        active_tasks: tuple | None = None,
    ) -> np.ndarray:
        """Gate BUY signals on agreement from the auxiliary task heads.

        ``active_tasks`` selects which conditions participate.  ``None`` uses
        every task in ``_FILTER_TASKS`` — which is what LABEL construction wants,
        since ``get_trading_classes`` passes GROUND-TRUTH task values and those
        are valid whether or not the corresponding head is trained.  Inference
        passes only the trained subset, because there it is the model's
        PREDICTIONS being consulted.

        The threshold keeps the original "tolerate one dissenting task"
        semantics: with the full four tasks this is the historical 3-of-4.
        """
        tasks = tuple(active_tasks) if active_tasks is not None else self._FILTER_TASKS

        by_task = {
            "profit": profit_predictions != ProfitDirection.LOSS,
            "regime": regime_predictions != MarketRegime.BEAR,
            "momentum": momentum_predictions != MomentumDirection.NEGATIVE,
            "flow": flow_predictions != FlowDirection.DECREASE,
        }
        conds = [by_task[t] for t in tasks if t in by_task]

        filtered = np.full_like(trading_predictions, TradingAction.HOLD)
        if not conds:
            # No usable task heads — pass trading through unchanged rather than
            # silently blocking every entry.
            filtered[trading_predictions == TradingAction.BUY] = TradingAction.BUY
        else:
            required = max(1, len(conds) - 1)
            agree = np.stack(conds, axis=0).sum(axis=0)
            filtered[
                (trading_predictions == TradingAction.BUY) & (agree >= required)
            ] = TradingAction.BUY

        # Sell side is intentionally unfiltered.
        filtered[trading_predictions == TradingAction.SELL] = TradingAction.SELL
        return filtered

    def get_trading_classes(
        self,
        dataframe: DataFrame,
        profit_targets: np.ndarray,
        regime_targets: np.ndarray,
        momentum_targets: np.ndarray,
        risk_targets: np.ndarray,
        flow_targets: np.ndarray,
    ) -> np.ndarray:

        # Calculate profit potential (similar to original NNNC)
        future_df = dataframe.copy()

        profit_series = profit_targets

        # Initialize profit class array (HOLD by default)
        trading_classes = np.ones(len(profit_series), dtype=int) * TradingAction.HOLD

        buy_signals = self.get_train_buy_signals(future_df)
        sell_signals = self.get_train_sell_signals(future_df)

        # augment, if needed
        buy_signals, sell_signals = self.augment_training_signals(
            buy_signals, sell_signals
        )

        # set initially basd on training signals
        trading_classes[buy_signals.astype(bool)] = TradingAction.BUY
        trading_classes[sell_signals.astype(bool)] = TradingAction.SELL

        # apply any filters based on the other tasks
        # Ground-truth task values -> every task is usable here, trained or
        # not, so no active_tasks restriction. This keeps the label definition
        # byte-identical to before.
        filtered_trading_classes = self._filter_trading_by_tasks(
            trading_classes,
            np.asarray(profit_targets),
            np.asarray(regime_targets),
            np.asarray(momentum_targets),
            np.asarray(flow_targets),
        )

        buy_signals = filtered_trading_classes == TradingAction.BUY
        sell_signals = filtered_trading_classes == TradingAction.SELL

        self.dbg_curr_df["%train_buy"] = buy_signals.astype(int)
        self.dbg_curr_df["%train_sell"] = sell_signals.astype(int)

        # TODO: use other tasks to filter trading decisions (?!)

        # Note that we cannot add this to the main dataframe
        # because it is inherently looking ahead in time
        return trading_classes

    # -----------
    # Shared GAN-augmentation helpers (hoisted from the identical copies in
    # the GAN-augmented strategy bases). Subclasses with richer classifier
    # wiring override _apply_classifier_overrides; the 3-D preprocess hooks
    # call these.
    # -----------

    def _apply_classifier_overrides(self, clf) -> None:
        """Push strategy-level classifier overrides onto a freshly-built
        classifier. Each knob reads a ``_CLASSIFIER_*`` class attribute (or
        ``learning_rate``) off the strategy and is skipped when unset, so
        subclasses tune by setting attributes rather than re-implementing this.
        ``_CLASSIFIER_ENTROPY_PENALTY`` is only used by the MLX multi-task
        classifier; strategies that don't set it are unaffected.
        """
        if clf is None:
            return
        lr = getattr(self, "learning_rate", None)
        if lr is not None:
            clf.learning_rate = lr
        weights = getattr(self, "_CLASSIFIER_TASK_WEIGHTS", None)
        if weights:
            clf.task_weights_override = weights
        max_epochs = getattr(self, "_CLASSIFIER_MAX_EPOCHS", None)
        if max_epochs is not None:
            clf.max_epochs = int(max_epochs)
        entropy_penalty = getattr(self, "_CLASSIFIER_ENTROPY_PENALTY", None)
        if entropy_penalty is not None:
            # Pass dict through unchanged so the classifier can route
            # per-task; coerce scalars to float for the uniform form.
            if isinstance(entropy_penalty, dict):
                clf.entropy_penalty_weight = dict(entropy_penalty)
            else:
                clf.entropy_penalty_weight = float(entropy_penalty)

    def _balance_iteratively(
        self,
        interface,
        train_minmax: np.ndarray,
        train_labels: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Delegate to ``BaseNNStrategy._invoke_balance_multi_task``.

        Thin wrapper kept so subclasses can override scheduling without
        touching the augmentation policy itself.
        """
        return self._invoke_balance_multi_task(
            interface,
            train_minmax,
            train_labels,
        )

    def _apply_post_gan_scaler(self, train_data, test_data):
        """Normalise raw post-GAN tensors with the column-aware tensor scaler.

        v2 path A: under use_post_gan_scaling the MT tensors are built + augmented
        in raw (clean_for_tensor) space. This applies the column-aware
        main_tensor_scaler (RobustScale needs_norm, pass pre_normalized through,
        clip ±10), yielding the same space scale_dataframe produces at inference —
        so the classifier trains and predicts in one consistent space.
        """
        from utils.Scalers import load_scaler  # noqa: E402

        tensor_scaler = load_scaler(self.get_storage_location(), "main_tensor_scaler")
        train_data = tensor_scaler.transform(train_data)
        if test_data is not None and len(test_data) > 0:
            test_data = tensor_scaler.transform(test_data)
        return train_data, test_data

    def _format_for_gan_scaler(self, array_2d: np.ndarray):
        if isinstance(array_2d, pd.DataFrame):
            return array_2d
        if hasattr(self.gan_scaler_a, "feature_names_in_"):
            feature_names = list(self.gan_scaler_a.feature_names_in_)
            try:
                return pd.DataFrame(array_2d, columns=feature_names)
            except ValueError:
                pass
        return array_2d

    plot_config = {
        "main_plot": {
            "close": {"color": "lightsteelblue"},
        },
        "subplots": {
            "Diff": {
                # "predict_buy": {"color": "blue"},
                "%train_profit": {"color": "darkgreen"},
                "%train_trading": {"color": "green"},
                "%train_risk": {"color": "purple"},
                "%train_flow": {"color": "orange"},
                "%train_regime": {"color": "brown"},
                "%trading": {"color": "cyan"},
                "%regime": {"color": "magenta"},
                "%flow": {"color": "yellow"},
                "%risk": {"color": "pink"},
                "%profit": {"color": "lightseagreen"},
                "%momentum": {"color": "gray"},
                "%train_momentum": {"color": "purple"},
            },
        },
    }


    gan_run_diagnostics = True

    # Model architecture is selected declaratively: subclasses set
    # ``classifier_type`` to a ``NNMTClassifier.ClassifierType`` (Keras) or a
    # ``ClassifierTypeMLX`` (MLX, via MLXMultiTaskClassifierMixin) value
    # instead of overriding ``get_classifier_type()``.
    classifier_type = NNMTClassifier.ClassifierType.Multi_LSTM

    # -----------
    # Utility functions
    # -----------

    def analyze_distribution(self, name: str, distribution: np.ndarray) -> None:
        """
        Calculates and prints key statistics for a distribution
        """

        self.debug_print("")

        # raw_min = np.min(distribution)
        # raw_max = np.max(distribution)
        # raw_mean = np.mean(distribution)
        # raw_std = np.std(distribution)
        # raw_5th = np.percentile(distribution, 5)
        # raw_95th = np.percentile(distribution, 95)

        self.debug_print(f"\n    {name} distribution:")
        self.debug_print(
            f"      Range (Min/Max): {np.min(distribution):.6f} to {np.max(distribution):.6f}"
        )
        self.debug_print(
            f"      Mean / Std Dev:  {np.mean(distribution):.6f} / {np.std(distribution):.6f}"
        )
        self.debug_print(
            f"      5th / 95th Pctl: {np.percentile(distribution, 5):.6f} / {np.percentile(distribution, 95):.6f}"
        )
        self.debug_print(
            f"      10th / 90th Pctl: {np.percentile(distribution, 10):.6f} / {np.percentile(distribution, 90):.6f}"
        )
        self.debug_print(
            f"      25th / 75th Pctl: {np.percentile(distribution, 25):.6f} / {np.percentile(distribution, 75):.6f}"
        )
        self.debug_print(
            f"      3rd / 2/3rd Pctl: {np.percentile(distribution, 33):.6f} / {np.percentile(distribution, 66):.6f}"
        )

    # -----------
    # Task-specific functions
    # -----------

    def analyze_flow_distribution(
        self,
        atr_change_target: np.ndarray,
        flow_scaled: np.ndarray,
        max_atr_range: float,
    ) -> None:
        """
        Calculates and prints key statistics for raw and scaled ATR change target.
        Focuses on percentiles to check if MAX_ATR_RANGE is appropriate.
        """

        print("\n--- Flow Target Distribution Analysis ---")

        # 1. Analyze Raw ATR Change Target
        raw_min = np.min(atr_change_target)
        raw_max = np.max(atr_change_target)
        raw_mean = np.mean(atr_change_target)
        raw_std = np.std(atr_change_target)
        raw_5th = np.percentile(atr_change_target, 5)
        raw_95th = np.percentile(atr_change_target, 95)

        print("\n[RAW ATR Change Target]")
        print(f"  Range (Min/Max): {raw_min:.6f} to {raw_max:.6f}")
        print(f"  Mean / Std Dev:  {raw_mean:.6f} / {raw_std:.6f}")
        print(f"  5th / 95th Pctl: {raw_5th:.6f} / {raw_95th:.6f}")

        # Check if the 95th percentile exceeds the max_atr_range
        if raw_95th > max_atr_range or raw_5th < -max_atr_range:
            print(
                f"\n[SCALING WARNING]: The 95th percentile magnitude ({max(abs(raw_5th), abs(raw_95th)):.4f})"
            )
            print(f"  EXCEEDS the current MAX_ATR_RANGE ({max_atr_range:.4f}).")
            print(
                f"  Your scaling factor is too small and is clipping most of the signal."
            )

        else:
            print(
                f"\n[SCALING CHECK]: 95th percentile magnitude is within MAX_ATR_RANGE."
            )

        # 2. Analyze Scaled Flow Target
        scaled_min = np.min(flow_scaled)
        scaled_max = np.max(flow_scaled)
        scaled_mean = np.mean(flow_scaled)
        scaled_std = np.std(flow_scaled)
        scaled_5th = np.percentile(flow_scaled, 5)
        scaled_95th = np.percentile(flow_scaled, 95)

        self.debug_print(f"\n[SCALED Flow Target (Range [-1, 1])]")
        self.debug_print(f"  Range (Min/Max): {scaled_min:.6f} to {scaled_max:.6f}")
        self.debug_print(f"  Mean / Std Dev:  {scaled_mean:.6f} / {scaled_std:.6f}")
        self.debug_print(f"  5th / 95th Pctl: {scaled_5th:.6f} to {scaled_95th:.6f}")

        # Check if the scaled data is being squashed near zero
        if scaled_std < 0.20:
            self.debug_print(
                f"\n[RANGE WARNING]: Scaled Standard Deviation ({scaled_std:.4f}) is very low."
            )
            self.debug_print(
                f"  The vast majority of your training data is clustered near zero."
            )
            self.debug_print(
                f"  Consider decreasing MAX_ATR_RANGE to increase scaled variance."
            )

        self.debug_print("---------------------------------------")

    # Profit scaling helpers (kept in NNMTStrategy - not part of the multi-task scaffold)

    def scale_profit(self, profit: np.ndarray) -> np.ndarray:
        """Scale profit to [-1,1] range linearly based on PROFIT_RANGE."""
        # # Clip to the maximum expected range first
        # scaled_profit = np.clip(profit, -self.PROFIT_RANGE, self.PROFIT_RANGE)
        # # Scale linearly to [-1, 1]
        # scaled_profit = scaled_profit / self.PROFIT_RANGE
        scaled_profit = profit
        return scaled_profit

    def descale_profit(self, scaled_profit: np.ndarray) -> np.ndarray:
        """Descale profit from [-1,1] range back to original."""
        # Scale back linearly
        # profit = scaled_profit * self.PROFIT_RANGE
        profit = scaled_profit
        return profit

    # -----------
    # Override functions
    # -----------

    def get_classifier_type(self):
        """Return the type of classifier used for training/predicting"""
        return self.classifier_type

    # -----------

    def get_classifier(
        self, classifier_type, pair, seq_len, num_features
    ) -> KerasBasePredictor:
        """Return the classifier used for training/predicting"""

        classifier, _ = NNMTClassifier.create_classifier(
            classifier_type, pair, num_features, seq_len
        )
        return classifier
