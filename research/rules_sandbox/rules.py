"""Rule library (feature 042, contract C2, FR-025). A rule is pure: it reads a Context and returns an Effect.

Rules take no pair-specific parameter and read only the columns they declare in `needs`; anything else is refused
(FR-015). `check_lookahead` measures end to end that a rule's output on earlier bars does not change when later bars are
removed (FR-033, Constitution V).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
RATES = STRAT / "research" / "bear2022" / "fix_rates.json"
#: NNMT/_bear_fixes.py RateCapMixin
RC_WINDOW, RC_MIN_PERIODS = 2880, 672
VOLREG_CUT = 1.3658023280926226


class RuleRefused(ValueError):
    pass


class LookaheadRefused(RuleRefused):
    pass


@dataclass
class Context:
    """One (book, fold, seed). `table` is sorted by (pair, date); `mask`, `weights` and `score` align with it."""

    book: dict
    fold: str
    seed: int
    table: pd.DataFrame
    mask: np.ndarray
    weights: np.ndarray
    score: np.ndarray | None = None
    startup: pd.DataFrame | None = None  # rows before the test window, with a `score` column
    others: dict = field(default_factory=dict)  # seed -> (test table, startup table) for a seed average
    regime: pd.Series | None = None

    @property
    def fold_cfg(self) -> dict:
        return self.book["folds"][self.fold]

    def truncated(self, cut: pd.Timestamp) -> "Context":
        keep = (self.table["date"] < cut).to_numpy()
        others = {s: (t[t["date"] < cut], st) for s, (t, st) in self.others.items()}
        return dataclasses.replace(
            self, table=self.table[keep].reset_index(drop=True), mask=self.mask[keep], weights=self.weights[keep],
            score=None if self.score is None else self.score[keep], others=others,
            regime=None if self.regime is None else self.regime[self.regime.index < cut])


@dataclass
class Effect:
    mask: np.ndarray
    weights: np.ndarray
    score: np.ndarray | None = None
    exit_rules: dict = field(default_factory=dict)  # paths.Rules overrides


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str  # gate | cap | sizer | exit | null (cap = any score-based rule)
    params: dict
    needs: tuple
    apply: object

    def run(self, ctx: Context) -> Effect:
        missing = [c for c in self.needs if not _has(ctx, c)]
        if missing:
            raise RuleRefused(f"{self.name}: {ctx.book['book']} {ctx.fold} lacks {missing}")
        return self.apply(ctx, **self.params)


def _has(ctx: Context, need: str) -> bool:
    if need == "entry_score":
        if not ctx.book.get("entry_score"):
            raise RuleRefused(f"{ctx.book['book']}: no declared ENTRY_SCORE; a score rule cannot run on it")
        return ctx.score is not None
    if need == "startup":
        return ctx.startup is not None
    if need == "regime":
        return ctx.regime is not None
    if need == "others":
        return bool(ctx.others)
    return need in ctx.table.columns


def _null(ctx: Context) -> Effect:
    return Effect(ctx.mask, ctx.weights, ctx.score)


def _volreg_gate(ctx: Context, threshold: float = VOLREG_CUT, off_when: str = "lt") -> Effect:
    """026's gate: entries dropped in the instrument's off state; NaN state = on (EntryFramework._apply_regime_gate)."""
    v = ctx.regime.reindex(pd.DatetimeIndex(ctx.table["date"]), method="ffill").to_numpy(float)
    off = (v >= threshold) if off_when == "ge" else (v < threshold)
    return Effect(ctx.mask & ~(off & ~np.isnan(v)), ctx.weights, ctx.score)


def rolling_cap(p: np.ndarray, rate: float, window: int = RC_WINDOW, min_periods: int = RC_MIN_PERIODS) -> np.ndarray:
    """NNMT/_bear_fixes.py rolling_cap: the (1 - rate) quantile of p over the previous `window` values."""
    return pd.Series(p).rolling(window, min_periods=min_periods).quantile(1.0 - rate).shift(1).to_numpy()


def _rate(ctx: Context, rates_key: str | None, rate: float | None, scale: float) -> float:
    if rate is not None:
        return float(rate) * scale
    allr = json.loads(RATES.read_text())
    key = rates_key or ("rates" if ctx.seed == 1 else f"rates_s{ctx.seed}")
    tr = ctx.fold_cfg["train_timerange"]
    if tr not in allr.get(key, {}):
        raise RuleRefused(f"rate_cap: no rate for {tr} in {key}; pass rate= (taken from a validation tail, never the test window)")
    return float(allr[key][tr]["rate"]) * scale


def _rate_cap(ctx: Context, rates_key: str | None = None, rate: float | None = None, scale: float = 1.0) -> Effect:
    r = _rate(ctx, rates_key, rate, scale)
    keep = np.ones(len(ctx.table), dtype=bool)
    pairs = ctx.table["pair"].to_numpy()
    for pair in pd.unique(pairs):
        rows = np.flatnonzero(pairs == pair)
        st = ctx.startup.loc[ctx.startup["pair"] == pair, "score"].to_numpy(float)
        p = np.r_[st, ctx.score[rows]]
        cap = rolling_cap(p, r)[len(st):]
        keep[rows] = ~(np.isfinite(cap) & ~(ctx.score[rows] >= cap))
    return Effect(ctx.mask & keep, ctx.weights, ctx.score)


def _seed_average(ctx: Context, seeds=(1, 2), threshold: float = 0.8) -> Effect:
    """Entry = the averaged score against the threshold (SeedEnsembleMixin). A bar needs every seed's score: otherwise
    no entry, and it stays out of the score (NaN), which the liveness count shows."""
    scores = []
    col = ctx.book["entry_score"]
    t = ctx.table[["pair", "date"]]
    for s in seeds:
        other = ctx.table if s == ctx.seed else ctx.others[s][0]
        scores.append(t.merge(other[["pair", "date", col]], on=["pair", "date"], how="left")[col].to_numpy(float))
    avg = np.mean(np.vstack(scores), axis=0)  # NaN if any seed has no score
    vol = ctx.table["volume"].to_numpy(float) > 0
    return Effect((np.nan_to_num(avg, nan=-np.inf) >= threshold) & vol, ctx.weights, avg)


def _width_sizer(ctx: Context, threshold: float | None = None, share: float = 0.5, weights=(1.0, 0.5)) -> Effect:
    """NNNC/_width_sizer.py, AGREE_RULE "p_buy": capital-neutral weights by agreement with the score."""
    thr = float(ctx.fold_cfg["threshold"] if threshold is None else threshold)
    agree = np.nan_to_num(ctx.score, nan=0.0) > thr
    wa, wd = float(weights[0]), float(weights[1])
    w = np.where(agree, wa, wd) / (share * wa + (1.0 - share) * wd)
    return Effect(ctx.mask, ctx.weights * w, ctx.score)


def _atr_take_profit(ctx: Context, k: float) -> Effect:
    return Effect(ctx.mask, ctx.weights, ctx.score, {"take_profit_atr_mult": float(k)})


def _grace(ctx: Context, hours: float, level: float | None = None) -> Effect:
    over = {"grace_hours": float(hours)}
    if level is not None:
        over["grace_level"] = float(level)
    return Effect(ctx.mask, ctx.weights, ctx.score, over)


_LIBRARY = {
    "null": ("null", (), _null),
    "volreg_gate": ("gate", ("regime",), _volreg_gate),
    "rate_cap": ("cap", ("entry_score", "startup"), _rate_cap),
    "seed_average": ("cap", ("entry_score", "others", "volume"), _seed_average),
    "width_sizer": ("sizer", ("entry_score",), _width_sizer),
    "atr_take_profit": ("exit", (), _atr_take_profit),
    "grace": ("exit", (), _grace),
}


def register(name: str, kind: str, needs: tuple, fn) -> None:
    """A new rule for a screen. Its lookahead check runs before it can screen (FR-033)."""
    if kind not in ("gate", "cap", "sizer", "exit", "null"):
        raise RuleRefused(f"{name}: unknown kind {kind!r}")
    _LIBRARY[name] = (kind, tuple(needs), fn)


def get(name: str, **params) -> Rule:
    if name not in _LIBRARY:
        raise RuleRefused(f"unknown rule {name!r}; library: {sorted(_LIBRARY)}")
    kind, needs, fn = _LIBRARY[name]
    return Rule(name, kind, params, needs, fn)


def check_lookahead(rule: Rule, ctx: Context, cuts=(0.25, 0.5, 0.75)) -> None:
    """Entries and weights on a table cut at several bars must equal the full table's over the overlap (FR-033)."""
    full = rule.run(ctx)
    dates = np.sort(pd.unique(ctx.table["date"]))
    for frac in cuts:
        cut = pd.Timestamp(dates[int(len(dates) * frac)])
        if cut.tzinfo is None:
            cut = cut.tz_localize("UTC")
        part = rule.run(ctx.truncated(cut))
        keep = (ctx.table["date"] < cut).to_numpy()
        same_m = np.array_equal(part.mask, full.mask[keep])
        same_w = np.allclose(part.weights, full.weights[keep])
        if not (same_m and same_w):
            bad = np.flatnonzero((part.mask != full.mask[keep]) | ~np.isclose(part.weights, full.weights[keep]))[0]
            row = ctx.table[keep].iloc[bad]
            raise LookaheadRefused(f"{rule.name}: its output at {row['pair']} {row['date']} changes when bars from {cut} on "
                                   f"are removed: it reads the future")
