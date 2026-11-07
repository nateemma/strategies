"""Sandbox replay (feature 042, contract C3): entries from a per-bar mask, freqtrade's walk order, no freqtrade.

Walk (research R1, from freqtrade's Backtesting): bars in time order; within a bar, pairs holding an open trade come first
(_time_pair_generator_det), then the rest in whitelist order; for one pair the entry comes before that pair's exit. So
every exit of an already-open trade frees its slot and stake before any new entry on that bar, whatever the whitelist
order, while a trade opened and closed on the same bar frees them only for later pairs. A signal on bar i enters at
open[i + 1].

Stake (research R2, from Wallets and BaseStrategy.custom_stake_amount / confirm_trade_entry):
  available = min((wallet + closed profit) * tradable_ratio - open stakes, wallet + closed profit - open stakes)
  refused when available < the proposed stake (freqtrade's stake check), when the signal candle's quote volume is under
  the floor, or when the final stake is under the minimum; else stake = min(proposed * weight, quote volume / headroom,
  available).

Exits are research/exit_coupling/paths.py (utils/ExitPolicy rules, freqtrade's per-bar order). Pure numpy.
"""

from __future__ import annotations

import dataclasses
import heapq
from dataclasses import dataclass, field

import numpy as np

from research.exit_coupling import paths as P
from utils.ExitPolicy import ExitParams, custom_exit_decision, discretionary_exit_allowed, net_from_price_ratio


@dataclass
class PairInput:
    """One pair's arrays over its full history, plus this fold's signal bars."""

    bars: P.Bars
    volume: np.ndarray
    dates: np.ndarray  # datetime64[ns], ascending
    signal: np.ndarray  # sorted bar indices with an entry signal (the candle whose close made it)
    weight: dict = field(default_factory=dict)  # signal bar -> stake weight (absent = 1.0)
    tag: dict = field(default_factory=dict)  # signal bar -> enter_tag (absent = "")
    ticks: np.ndarray | None = None  # freqtrade's price tick per bar; a trade keeps the one at its open


@dataclass(frozen=True)
class Execution:
    """Config values; defaults are config_wf.json and BaseStrategy's."""

    max_open: int = 10
    stake: float = 900.0
    wallet: float = 10000.0
    tradable_ratio: float = 0.99
    min_quote_volume: float = 1000.0
    headroom: float = 10.0
    min_stake: float = 10.0


@dataclass(frozen=True)
class HeldAdd:
    max_adds: int = 1
    min_age_hours: float = 1.0
    in_profit_only: bool = True
    under_water_only: bool = False
    add_fraction: float = 1.0


@dataclass
class Trade:
    pair: str
    entry_bar: int  # filled at open[entry_bar]
    exit_bar: int
    open_date: np.datetime64
    close_date: np.datetime64
    open_rate: float
    close_rate: float
    stake: float
    profit_ratio: float
    profit_abs: float
    exit_reason: str
    enter_tag: str = ""
    add_bar: int | None = None
    add_stake: float | None = None


@dataclass
class Result:
    trades: list
    wallet_profit_pct: float | None  # None for a zero-trade fold: never a zero return
    counts: dict


def _exit_due(b: P.Bars, k: int, open_rate: float, clock: int, params: ExitParams, roi, blocked, age_h: float) -> bool:
    """EntryFramework._hp_exit_due: the strategy's own custom exit or an un-suppressed ROI at open[k]."""
    profit = net_from_price_ratio(float(b.open[k]) / open_rate, params.fee_per_side)
    if custom_exit_decision(profit, age_h, float(b.gm[k - 1]), params) is not None:
        return True
    if roi is not None and not blocked and profit >= roi:
        return True
    return False


def _with_add(pi: PairInput, e: int, end: int, first: P.Exit, stake: float, params, roi, suppressed, rules, tick,
              add: HeldAdd, ex: Execution, weight_of, fee: float):
    """Research R7: the first eligible add inside the hold re-anchors the trade (averaged rate, clocks and stop restart
    at the add, as TRADE_CLOCK_FROM_LAST_FILL and freqtrade's after_fill do). Checks follow adjust_trade_position."""
    b = pi.bars
    signal = set(int(i) for i in pi.signal)
    open_rate = float(b.open[e])
    exit_ = first
    tf_h = params.timeframe_minutes / 60.0
    last = min(first.idx, end)
    for a in range(e + 1, last + 1):
        if a - 1 not in signal or a >= exit_.idx:
            continue
        age_h = (a - e) * tf_h
        if age_h < add.min_age_hours:
            continue
        o = float(b.open[a])
        profit = net_from_price_ratio(o / open_rate, fee)
        if add.in_profit_only and not profit > 0:
            continue
        if add.under_water_only and not profit < 0:
            continue
        if _exit_due(b, a, open_rate, e, params, roi, a in suppressed, age_h):
            continue
        qv = float(b.close[a - 1]) * float(pi.volume[a - 1])
        if qv < ex.min_quote_volume:
            continue
        add_stake = min(ex.stake * add.add_fraction, qv / ex.headroom)
        if add_stake < ex.min_stake:
            continue
        amount = stake / open_rate + add_stake / o
        avg = (stake + add_stake) / amount
        x = P.replay(b, a, avg, params, roi=roi, roi_suppressed=suppressed, end=end, rules=rules, tick=tick)
        return x, avg, a, add_stake
    return exit_, open_rate, None, None


def run(pairs: dict, whitelist: list, starts: dict, ends: dict, params: ExitParams, roi, ex: Execution = Execution(),
        rules: P.Rules | None = None, add: HeldAdd | None = None, use_suppression: bool = True,
        memo: dict | None = None) -> Result:
    """Replay one fold. `starts` / `ends`: per pair, the first and last bar index of the test window."""
    order = {p: i for i, p in enumerate(whitelist)}
    fee = params.fee_per_side
    memo = {} if memo is None else memo
    cands = []
    suppressed = {}
    for p in whitelist:
        pi = pairs.get(p)
        if pi is None:
            continue
        sig = np.asarray(pi.signal, dtype=int)
        suppressed[p] = frozenset((sig + 1).tolist()) if use_suppression else frozenset()
        for i in sig:
            e = int(i) + 1
            if starts[p] <= e <= ends[p]:
                cands.append((e, order[p], p))
    # freqtrade orders by time, not bar index: a pair's bars can start later, so sort on the entry date
    cands.sort(key=lambda c: (pairs[c[2]].dates[c[0]], c[1]))
    counts = {"signals": len(cands), "entries": 0, "busy": 0, "no_slot": 0, "no_stake": 0, "thin": 0, "below_min": 0,
              "adds": 0}
    closed, tied = 0.0, 0.0
    n_open = 0
    # (date, phase, whitelist order, tied change, closed profit, open trades change), in processing order. Phase 0: a pair
    # already holding a trade when the bar began; phase 1: the pairs in whitelist order, which is where new entries sit.
    events: list = []
    busy: dict = {}
    trades = []
    ticks: dict = {}
    for e, ord_, p in cands:
        pi = pairs[p]
        date = pi.dates[e]
        while events and events[0][:3] < (date, 1, ord_):
            _, _, _, dt, pa, dn = heapq.heappop(events)
            tied += dt
            closed += pa
            n_open += dn
        if busy.get(p, -1) >= e:
            counts["busy"] += 1
            continue
        if n_open >= ex.max_open:
            counts["no_slot"] += 1
            continue
        balance = ex.wallet + closed
        available = min(balance * ex.tradable_ratio - tied, balance - tied)
        if available < ex.stake:
            counts["no_stake"] += 1
            continue
        b = pi.bars
        qv = float(b.close[e - 1]) * float(pi.volume[e - 1])
        if qv < ex.min_quote_volume:
            counts["thin"] += 1
            continue
        stake = min(ex.stake * float(pi.weight.get(e - 1, 1.0)), qv / ex.headroom, available)
        if stake < ex.min_stake:
            counts["below_min"] += 1
            continue
        end = ends[p]
        if pi.ticks is not None:
            tick = float(pi.ticks[e])
        else:
            if p not in ticks:
                w = slice(max(starts[p], 0), end + 1)
                ticks[p] = P.tick_size(np.concatenate([b.open[w], b.high[w], b.low[w], b.close[w]]))
            tick = ticks[p]
        key = (p, e)
        open_rate = float(b.open[e])
        x = memo.get(key)
        if x is None:
            x = P.replay(b, e, open_rate, params, roi=roi, roi_suppressed=suppressed[p], end=end, rules=rules,
                         tick=tick)
            memo[key] = x
        add_bar, add_stake, final_rate = None, None, open_rate
        if add is not None:
            x, final_rate, add_bar, add_stake = _with_add(pi, e, end, x, stake, params, roi, suppressed[p], rules,
                                                          tick, add, ex, None, fee)
            if add_bar is not None:
                counts["adds"] += 1
        total = stake + (add_stake or 0.0)
        ratio = net_from_price_ratio(x.price / final_rate, fee)
        profit_abs = total * (1.0 + fee) * ratio
        busy[p] = x.idx
        n = len(pi.dates)
        close_date = pi.dates[x.idx] if x.idx < n else pi.dates[-1] + (pi.dates[1] - pi.dates[0])
        heapq.heappush(events, (close_date, 1 if x.idx == e else 0, order[p], -total, profit_abs, -1))
        if add_bar is not None:  # an add ties up its stake from its own fill, not from the trade's entry
            heapq.heappush(events, (pi.dates[add_bar], 0, order[p], add_stake, 0.0, 0))
        tied += stake
        n_open += 1
        counts["entries"] += 1
        trades.append(Trade(p, e, x.idx, date, close_date, final_rate, x.price, total, ratio, profit_abs, x.reason,
                            pi.tag.get(e - 1, ""), add_bar, add_stake))
    if not trades:
        return Result([], None, counts)
    pct = sum(t.profit_abs for t in trades) / ex.wallet * 100.0
    return Result(trades, pct, counts)


def with_take_profit_rules(params: ExitParams, rules: P.Rules | None) -> tuple[ExitParams, P.Rules]:
    """`paths.replay` applies the ATR take-profit through Rules: move a declared ExitParams switch there."""
    rules = rules or P.Rules()
    k = getattr(params, "take_profit_atr_mult", None)
    if k is not None and rules.take_profit_atr_mult is None:
        rules = dataclasses.replace(rules, take_profit_atr_mult=k)
    return params, rules
