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
    atr: np.ndarray | None = None  # replaces the table's atr_pct_roll for the exits' stop and take-profit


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
    # NNNC's rates are per threshold: the entry threshold on a model-entry book, the agree threshold on a sizer book
    prefix = "rates" if ctx.book.get("source") != "ARO" else ("rates_cs_aro" if ctx.book.get("sizer") else "rates_aro")
    key = rates_key or (prefix if ctx.seed == 1 else f"{prefix}_s{ctx.seed}")
    tr = ctx.fold_cfg["train_timerange"]
    if tr not in allr.get(key, {}):
        raise RuleRefused(f"rate_cap: no rate for {tr} in {key}; pass rate= (taken from a validation tail, never the test window)")
    return float(allr[key][tr]["rate"]) * scale


def _under_cap(ctx: Context, r: float) -> np.ndarray:
    """True where the score is below its pair's rolling cap (past bars only; no cap until min periods)."""
    under = np.zeros(len(ctx.table), dtype=bool)
    pairs = ctx.table["pair"].to_numpy()
    for pair in pd.unique(pairs):
        rows = np.flatnonzero(pairs == pair)
        st = ctx.startup.loc[ctx.startup["pair"] == pair, "score"].to_numpy(float)
        p = np.r_[st, ctx.score[rows]]
        cap = rolling_cap(p, r)[len(st):]
        under[rows] = np.isfinite(cap) & ~(ctx.score[rows] >= cap)
    return under


def _rate_cap(ctx: Context, rates_key: str | None = None, rate: float | None = None, scale: float = 1.0) -> Effect:
    return Effect(ctx.mask & ~_under_cap(ctx, _rate(ctx, rates_key, rate, scale)), ctx.weights, ctx.score)


def _sizer_factor(agree: np.ndarray, share: float, weights) -> np.ndarray:
    wa, wd = float(weights[0]), float(weights[1])
    return np.where(agree, wa, wd) / (share * wa + (1.0 - share) * wd)


def _rate_cap_agree(ctx: Context, rates_key: str | None = None, rate: float | None = None, scale: float = 1.0) -> Effect:
    """The rate cap where a sizer book's model acts: entries stay; `agree` also needs the score at or above the cap."""
    sizer = ctx.book.get("sizer")
    if not sizer:
        raise RuleRefused(f"rate_cap_agree: {ctx.book['book']} has no sizer")
    thr = float(ctx.fold_cfg["threshold"])
    agree = np.nan_to_num(ctx.score, nan=0.0) > thr
    capped = agree & ~_under_cap(ctx, _rate(ctx, rates_key, rate, scale))
    w = _sizer_factor(capped, sizer["share"], sizer["weights"]) / _sizer_factor(agree, sizer["share"], sizer["weights"])
    return Effect(ctx.mask, ctx.weights * w, ctx.score)


def _garch_gate(ctx: Context, feature: str, tail: str, q: float = 0.2, cuts: str = "pair") -> Effect:
    """No entry in a tail of a GARCH feature, cut at the pair's own training quantile (research.rules_sandbox.garch), or with
    cuts="book" at the book's entry rows in the validation tail (round 2). A bar with no feature is not vetoed. `persistence` has one value per pair and fold: its tail is the half of pairs above or
    below that fold's median."""
    from research.rules_sandbox import garch as G

    cutoff = ctx.fold_cfg["train_timerange"].split("-")[1]
    fits = G.fits()[cutoff]
    pair = ctx.table["pair"]
    if feature == "persistence":
        vals = {p: f["persistence"] for p, f in fits.items()}
        mid = float(np.median(list(vals.values())))
        v = pair.map(vals).to_numpy(float)
        off = (v > mid) if tail == "high" else (v < mid)
        return Effect(ctx.mask & ~(off & np.isfinite(v)), ctx.weights, ctx.score)
    if feature not in G.FEATURES or tail not in ("high", "low") or q != 0.2:
        raise RuleRefused(f"garch_gate: no cut for {feature!r} {tail!r} q={q}")
    v = ctx.table[["pair", "date"]].merge(G.load(cutoff)[["pair", "date", feature]], on=["pair", "date"], how="left")[feature].to_numpy(float)
    level = {"high": "0.8", "low": "0.2"}[tail]
    if cuts == "book":
        cut = np.full(len(v), G.tail_cut(cutoff, feature, level))
    else:
        cut = pair.map({p: f["cuts"][feature][level] for p, f in fits.items()}).to_numpy(float)
    off = (v > cut) if tail == "high" else (v < cut)
    return Effect(ctx.mask & ~(off & np.isfinite(v) & np.isfinite(cut)), ctx.weights, ctx.score)


def _price_pole_gate(ctx: Context, tail: str) -> Effect:
    """No entry when the rolling price pole's Dickey-Fuller statistic (research.rules_sandbox.garch_pole) is beyond the
    fold's 80% (tail high) or 20% (tail low) cut from the book's validation-tail entries. A bar with no pole is not vetoed."""
    from research.rules_sandbox import garch_pole as GP

    if tail not in ("high", "low"):
        raise RuleRefused(f"price_pole_gate: tail {tail!r}")
    cutoff = ctx.fold_cfg["train_timerange"].split("-")[1]
    t = ctx.table[["pair", "date"]]
    price = pd.concat([GP.load_price(p) for p in t["pair"].unique()], ignore_index=True)
    v = t.merge(price[["pair", "date", "df"]], on=["pair", "date"], how="left")["df"].to_numpy(float)
    c = GP.cut(cutoff, "0.8" if tail == "high" else "0.2")
    off = (v > c) if tail == "high" else (v < c)
    return Effect(ctx.mask & ~(off & np.isfinite(v)), ctx.weights, ctx.score)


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


def _forecast_col(ctx: Context, col: str) -> np.ndarray:
    from research.rules_sandbox import garch as G

    f = G.load_forecast(ctx.fold_cfg["train_timerange"].split("-")[1])
    return ctx.table[["pair", "date"]].merge(f[["pair", "date", col]], on=["pair", "date"], how="left")[col].to_numpy(float)


def _vol_sizer(ctx: Context, source: str = "garch") -> Effect:
    """Stake against forecast volatility: median / forecast, clipped, divided by its mean on the book's entries in the
    validation tail, so expected capital is unchanged. source "atr" (atr_pct_roll) is the bar GARCH has to beat. No forecast = 1."""
    from research.rules_sandbox import garch as G

    ref = G.sizer_ref(ctx.fold_cfg["train_timerange"].split("-")[1], source)
    v = _forecast_col(ctx, "sig_24") if source == "garch" else ctx.table["atr_pct_roll"].to_numpy(float)
    ok = np.isfinite(v) & (v > 0)
    w = np.ones(len(v))
    w[ok] = np.clip(ref["median"] / v[ok], *G.SIZER_CLIP) / ref["norm"]
    return Effect(ctx.mask, ctx.weights * w, ctx.score)


def _garch_exit(ctx: Context, k: float | None = None) -> Effect:
    """The exits read the GARCH one-bar forecast, at atr_pct_roll's training level, instead of atr_pct_roll. With k, also the
    ATR take-profit at k x that value. No forecast = the table's own value."""
    a = ctx.table["atr_pct_roll"].to_numpy(float)
    g = _forecast_col(ctx, "atr_eq")
    return Effect(ctx.mask, ctx.weights, ctx.score, {} if k is None else {"take_profit_atr_mult": float(k)}, np.where(np.isfinite(g), g, a))


def _rolling_sizer(ctx: Context, guard: str | None = None, clip=None, derisk: float | None = None) -> Effect:
    """Stake WITH rolling vol (garch_pole.rolling_vol): vol / median, clipped, divided by its mean on the book's
    validation-tail entries, so expected capital is unchanged. With a guard (round 6: "btc", "down"; round 7:
    "breadth"; round 8: "recovery"; round 9: "recovery72", "recovery_btc"), no up-weight where the guard is on; `clip` (round 7) narrows 0.5-1.5. The norm is that variant's.
    `derisk` (round 10, breadth guard only): also x derisk where the guard is on. No measure = 1."""
    from research.rules_sandbox import garch_pole as GP

    if guard not in (None, "btc", "down", "breadth", "recovery", "recovery72", "recovery_btc"):
        raise RuleRefused(f"rolling_sizer: guard {guard!r}")
    if derisk is not None and (guard != "breadth" or clip is not None):
        raise RuleRefused("rolling_sizer: derisk is registered with the breadth guard and the default clip only")
    ref = GP.rolling_ref(ctx.fold_cfg["train_timerange"].split("-")[1])
    key = GP.norm_key(guard, clip) if derisk is None else f"norm_breadth_derisk{float(derisk)}"
    if key not in ref:
        raise RuleRefused(f"rolling_sizer: no {key} in rolling_refs.json (registered variants: garch_pole.VARIANTS, DERISK)")
    v = GP.rolling_vol(ctx.table)
    ok = np.isfinite(v) & (v > 0)
    on = GP.guard_on(ctx.table, guard)[ok]
    w = np.ones(len(v))
    w[ok] = GP.factor(v[ok], ref["median"], on, clip) * (1.0 if derisk is None else np.where(on, float(derisk), 1.0)) / ref[key]
    return Effect(ctx.mask, ctx.weights * w, ctx.score)


def _breadth_derisk(ctx: Context, d: float = 0.5) -> Effect:
    """round_10: stake x d where round 7's breadth share is > 0.5, else 1, divided by that factor's mean on the book's
    validation-tail entries (rolling_refs.json norm_derisk<d>), so expected capital is unchanged. No rolling vol."""
    from research.rules_sandbox import garch_pole as GP

    ref = GP.rolling_ref(ctx.fold_cfg["train_timerange"].split("-")[1])
    key = f"norm_derisk{float(d)}"
    if key not in ref:
        raise RuleRefused(f"breadth_derisk: no {key} in rolling_refs.json (registered levels: garch_pole.DERISK)")
    w = np.where(GP.guard_on(ctx.table, "breadth"), float(d), 1.0) / ref[key]
    return Effect(ctx.mask, ctx.weights * w, ctx.score)


def _round_11(ctx: Context, key: str, f: np.ndarray) -> Effect:
    from research.rules_sandbox import trend as T

    ref = T.ref(ctx.fold_cfg["train_timerange"].split("-")[1])
    return Effect(ctx.mask, ctx.weights * f / ref[key], ctx.score)


def _trend_sizer(ctx: Context, direction: str) -> Effect:
    """round_11: 1.0 where 038 vote C's mean 48-bar Holt forecast favours `direction` ("with": > 0; "against": <= 0),
    0.5 where not, 1 without a state; / its mean on the book's validation-tail entries (trend_refs.json)."""
    from research.rules_sandbox import trend as T

    if direction not in ("with", "against"):
        raise RuleRefused(f"trend_sizer: direction {direction!r}")
    return _round_11(ctx, f"norm_trend_{direction}", T.trend_factor(T.trend_at(ctx.table), direction))


def _relweak_sizer(ctx: Context, favour: str) -> Effect:
    """round_11: 1.0 where the pair's ret96 minus the other pairs' mean favours `favour` ("idio": < 0; "sys": >= 0),
    0.5 where not, 1 without a value; / its mean on the book's validation-tail entries (trend_refs.json)."""
    from research.rules_sandbox import garch_pole as GP
    from research.rules_sandbox import trend as T

    if favour not in ("idio", "sys"):
        raise RuleRefused(f"relweak_sizer: favour {favour!r}")
    return _round_11(ctx, f"norm_rel_{favour}", T.rel_factor(GP.rel96(ctx.table), favour))


def _rolling_exit(ctx: Context, k: float | None = None) -> Effect:
    """The exits read rolling vol at atr_pct_roll's training level (per pair) instead of atr_pct_roll; with k, also the ATR
    take-profit at k x that value. No measure = the table's own value."""
    from research.rules_sandbox import garch_pole as GP

    scale = GP.rolling_ref(ctx.fold_cfg["train_timerange"].split("-")[1])["scale"]
    a = ctx.table["atr_pct_roll"].to_numpy(float)
    r = GP.rolling_vol(ctx.table) * ctx.table["pair"].map(scale).to_numpy(float)
    return Effect(ctx.mask, ctx.weights, ctx.score, {} if k is None else {"take_profit_atr_mult": float(k)}, np.where(np.isfinite(r), r, a))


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
    "rate_cap_agree": ("sizer", ("entry_score", "startup"), _rate_cap_agree),
    "garch_gate": ("gate", (), _garch_gate),
    "price_pole_gate": ("gate", (), _price_pole_gate),
    "vol_sizer": ("sizer", (), _vol_sizer),
    "garch_exit": ("exit", (), _garch_exit),
    "rolling_sizer": ("sizer", (), _rolling_sizer),
    "breadth_derisk": ("sizer", (), _breadth_derisk),
    "trend_sizer": ("sizer", (), _trend_sizer),
    "relweak_sizer": ("sizer", (), _relweak_sizer),
    "rolling_exit": ("exit", (), _rolling_exit),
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
        if full.atr is not None and not np.allclose(part.atr, full.atr[keep], equal_nan=True):
            raise LookaheadRefused(f"{rule.name}: its exit input changes when bars from {cut} on are removed: it reads the future")
        if not (same_m and same_w):
            bad = np.flatnonzero((part.mask != full.mask[keep]) | ~np.isclose(part.weights, full.weights[keep]))[0]
            row = ctx.table[keep].iloc[bad]
            raise LookaheadRefused(f"{rule.name}: its output at {row['pair']} {row['date']} changes when bars from {cut} on "
                                   f"are removed: it reads the future")
