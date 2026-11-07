"""Books (feature 042): a committed snapshot of what an arm ran -> this fold's entries, stakes and exit settings.

Base mask, as BaseStrategy.populate_entry_trend builds it:
  recorded  the table's `enter_long` (the strategy's own chain, already run when the table was scored)
  width     WidthBookMixin's rule (gbb eligibility and bb_width >= the fold's cut), then volume, rvol and the guards
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_coupling import paths as P
from research.rules_sandbox import cache as C
from research.rules_sandbox import replay as R
from research.rules_sandbox import rules as RU
from utils.ExitPolicy import ExitParams

HERE = Path(__file__).resolve().parent
_BOOKS: dict = {}
#: guard name -> (table column, comparison, the buy parameter); entries.py's GUARDS_ON / GUARD_PARAM
GUARDS = {"atr": ("atr_pct_roll", "gt", "entry_atr_pct"), "guard": ("guard_metric", "lt", "entry_guard_threshold"),
          "close_norm": ("close_norm", "lt", "entry_close_norm_threshold"), "adx": ("adx", "gt", "entry_adx_threshold"),
          "bb_width": ("bb_width", "gt", "entry_bb_width_threshold")}


def load(book: str, path: Path | None = None) -> dict:
    if path is not None:
        return json.loads(Path(path).read_text())
    if book not in _BOOKS:
        f = HERE / "books" / f"{book}.json"
        if not f.is_file():
            raise C.CacheRefused(f"no book snapshot {f}; run research.rules_sandbox.snapshot")
        _BOOKS[book] = json.loads(f.read_text())
    return _BOOKS[book]


def guard_chain(t: pd.DataFrame, buy: dict) -> np.ndarray:
    """BaseStrategy's volume and rvol gates, then the guards when `entry_enable_guards`. NaN fails, as in pandas."""
    m = t["volume"].to_numpy(float) > 0
    m &= t["rvol"].to_numpy(float) > float(buy.get("entry_rvol_threshold", -1.0))
    if buy.get("entry_enable_guards"):
        for col, op, name in GUARDS.values():
            if name not in buy:
                continue
            x, v = t[col].to_numpy(float), float(buy[name])
            m &= (x > v) if op == "gt" else (x < v)
    return m


def base_mask(book: dict, fold: str, t: pd.DataFrame) -> np.ndarray:
    cfg = book["folds"][fold]
    e = book["entry"]
    if e["kind"] == "recorded":
        return t["enter_long"].to_numpy() == 1
    if e["kind"] != "width":
        raise RU.RuleRefused(f"{book['book']}: unknown entry kind {e['kind']!r}")
    cut = e["cuts"][cfg["train_timerange"]]
    gm, bw = t["guard_metric"].to_numpy(float), t["bb_width"].to_numpy(float)
    return (gm < e["guard"]) & (bw > e["bb_width"]) & (bw >= cut) & guard_chain(t, cfg["buy"])


def _tr_weights(book: dict, fold: str, t: pd.DataFrame) -> np.ndarray:
    """TrScaleMixin's stake weight per row; 1 where the stand-in has no prediction."""
    tr = book.get("tr")
    if not tr or tr["source"] != "standin":
        return np.ones(len(t))
    w = C.load_tr_weights(tr["root"], book["folds"][fold]["train_timerange"].split("-")[1])
    return t[["pair", "date"]].merge(w, on=["pair", "date"], how="left")["weight"].fillna(1.0).to_numpy(float)


def _startup(book: dict, fold: str, seed: int, col: str | None) -> pd.DataFrame | None:
    if not col or not C.path_for(book["source"], fold, seed, "startup").is_file():
        return None
    st = C.load_table(book["source"], fold, seed, "startup")
    return st.rename(columns={col: "score"}).sort_values(["pair", "date"])[["pair", "date", "score"]]


def context(book: dict, fold: str, seed: int | None = None, seeds_for_average=()) -> RU.Context:
    seed = book["seed"] if seed is None else seed
    t = C.load_table(book["source"], fold, seed).sort_values(["pair", "date"], kind="mergesort").reset_index(drop=True)
    col = book.get("entry_score")
    score = t[col].to_numpy(float) if col and col in t.columns else None
    mask = base_mask(book, fold, t)
    weights = _tr_weights(book, fold, t)
    if book.get("sizer"):
        s = book["sizer"]
        weights = RU.get("width_sizer", share=s["share"], weights=tuple(s["weights"])).run(
            RU.Context(book, fold, seed, t, mask, weights, score)).weights
    others = {}
    for s in seeds_for_average:
        if s != seed:
            others[s] = (C.load_table(book["source"], fold, s), _startup(book, fold, s, col))
    regime = C.load_volreg() if (C.BARS / "volreg.parquet").is_file() else None
    return RU.Context(book, fold, seed, t, mask, weights, score, _startup(book, fold, seed, col), others, regime)


def _average_startup(ctx: RU.Context, seeds) -> pd.DataFrame | None:
    frames = [ctx.startup if s == ctx.seed else ctx.others[s][1] for s in seeds]
    if any(f is None for f in frames):
        return None
    m = pd.concat([f.assign(_s=i) for i, f in enumerate(frames)]).groupby(["pair", "date"], as_index=False)["score"].mean()
    return m.sort_values(["pair", "date"])


def apply_rules(ctx: RU.Context, specs) -> tuple:
    """Apply rules in order; each sees the previous one's mask, weights and score. Returns (ctx, exit overrides)."""
    over: dict = {}
    for spec in specs or []:
        rule = RU.get(spec["name"], **spec.get("params", {}))
        eff = rule.run(ctx)
        ctx = dataclasses.replace(ctx, mask=eff.mask, weights=eff.weights, score=eff.score)
        if eff.atr is not None:
            ctx = dataclasses.replace(ctx, table=ctx.table.assign(atr_pct_roll=eff.atr))
        if spec["name"] == "seed_average":
            ctx = dataclasses.replace(ctx, startup=_average_startup(ctx, tuple(spec.get("params", {}).get("seeds", (1, 2)))))
        over |= eff.exit_rules
    return ctx, over


def _average_seeds(specs) -> tuple:
    """The seeds a rule list averages over: the only time another seed's table is read."""
    return tuple(x for s in specs if s["name"] == "seed_average" for x in s.get("params", {}).get("seeds", (1, 2)))


def _book_rules(book: dict) -> list:
    r = book.get("rule")
    return [] if not r else ([r] if isinstance(r, dict) else list(r))


def _overlay(b: P.Bars, dates: np.ndarray, row_dates: np.ndarray, rows: pd.DataFrame) -> P.Bars:
    """The exit inputs the strategy itself saw on this fold's bars: the bars' atr and guard metric come from the whole
    history, so their warm-up differs from a backtest's (about 5% and 1% of rows)."""
    idx = np.searchsorted(dates, row_dates)
    ok = (idx < len(dates)) & (dates[np.minimum(idx, len(dates) - 1)] == row_dates)
    atr, gm = b.atr.copy(), b.gm.copy()
    a, g = rows["atr_pct_roll"].to_numpy(float), rows["guard_metric"].to_numpy(float)
    atr[idx[ok]] = np.nan_to_num(a[ok], nan=0.0)
    gm[idx[ok]] = np.nan_to_num(g[ok], nan=0.0)
    return dataclasses.replace(b, atr=atr, gm=gm)


def replay_fold(book: dict, fold: str, rule_specs=None, seed: int | None = None, add_book_rule: bool = True) -> tuple:
    """(Result, liveness) for this book's fold, with its own rule and then `rule_specs`."""
    cfg = book["folds"][fold]
    specs = (_book_rules(book) if add_book_rule else []) + list(rule_specs or [])
    ctx0 = context(book, fold, seed, _average_seeds(specs))
    ctx, over = apply_rules(ctx0, specs)
    params = ExitParams(**cfg["exit_params"])
    params, rules = R.with_take_profit_rules(params, P.Rules(**over) if over else None)
    a, z = pd.Timestamp(cfg["test_start"], tz="UTC"), pd.Timestamp(cfg["test_end"], tz="UTC")
    t = ctx.table
    pairs, starts, ends = {}, {}, {}
    dnp = t["date"].dt.tz_localize(None).to_numpy("datetime64[ns]")
    pair_col = t["pair"].to_numpy()
    for p in book["whitelist"]:
        rows = np.flatnonzero(pair_col == p)
        if not len(rows):
            continue
        b, vol, dates = C.load_bars(p)
        b = _overlay(b, dates, dnp[rows], t.iloc[rows])
        sel = rows[ctx.mask[rows]]
        idx = np.searchsorted(dates, dnp[sel])
        ok = (idx < len(dates)) & (dates[np.minimum(idx, len(dates) - 1)] == dnp[sel])
        idx, sel = idx[ok], sel[ok]
        weight = {int(i): float(w) for i, w in zip(idx, ctx.weights[sel], strict=True) if w != 1.0}
        pairs[p] = R.PairInput(b, vol, dates, idx, weight, ticks=C.load_ticks(p))
        starts[p] = int(np.searchsorted(dates, np.datetime64(a.tz_localize(None))))
        ends[p] = int(np.searchsorted(dates, np.datetime64(z.tz_localize(None)))) - 1
    h = book.get("held_add")
    add = None
    if h:
        add = R.HeldAdd(max_adds=h["max_adds"], min_age_hours=h["min_age_hours"], in_profit_only=bool(h.get("in_profit_only")),
                        under_water_only=bool(h.get("under_water_only")), add_fraction=float(h.get("add_fraction", 1.0)))
    ex = R.Execution(**book["execution"])
    res = R.run(pairs, book["whitelist"], starts, ends, params, cfg["roi"], ex, rules, add,
                bool(book.get("ignore_roi_if_entry_signal", True)))
    base = ctx0.mask
    live = {"signals_base": int(base.sum()), "signals_rule": int(ctx.mask.sum()), "signals_removed": int((base & ~ctx.mask).sum()),
            "signals_added": int((ctx.mask & ~base).sum()), "stakes_resized": int((ctx.mask & base & (ctx.weights != ctx0.weights)).sum()),
            "exit_overrides": over, **res.counts}
    return res, live
