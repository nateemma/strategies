"""073 B1-T: a Kraken-NATIVE tree on ARO's own inputs and label, two CPU-only arms (preregistration_tree.json).

    PYTHONPATH=.:evaluation FT_MLX_DEVICE=cpu ../../.venv/bin/python -m research.venue_kraken.tree <step> [--fold fNN]

Steps (heavy ones take ONE fold per process):
  table          ARO's 24 inputs (after ARO's main scaler) and ARO's label (get_training_labels == BUY) on the KRAKEN
                 candles, every bar, the 10 pairs -> user_data/data/kraken_tree/train.parquet (model_check's NNNC
                 adapter with the fold context's datadir overridden, as retune.pick_for; closes checked vs Kraken)
  fit --fold     HistGradientBoosting (069's settings) fitted from train_start to 48 bars before each pair's validation
                 tail start; P(BUY) on every bar from the tail start to the fold's test end -> HGB_fNN.parquet / .json
  plans          plan_krk_cs_tree.json (from plan_krk_cs_aro) and plan_krk_tb.json (from plan_krk_w_free_b150w)
  pick --fold    one pass over the fold's Kraken validation-tail frames (NNNC_CS_TREE_KRK fold class) gives BOTH
                 arm 2's agree threshold (research/hgb_sizer/pick.py's rule) and arm 1's cut (research/train_window/
                 width_free.py's rule with the tree score in place of bb_width) -> tree_picks.json
  verify --fold  arm 2: every width-book entry tag == (tree score > threshold) (research/hgb_sizer/pick.verify)
  build          NNNC/NNNC_TB_KRK_CUTS.py (arm 1's cuts, GENERATED) and both plans' thresholds; model keys asserted
  check          instrument checks after the backtests (no P&L)           -> tree_instrument.json
  verdict        the pre-registered reading (only if check passed)         -> verdict_tree.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
FOLDS = STRAT / "evaluation" / "folds"
KRK = ROOT / "user_data" / "data" / "kraken_priced"
OUT = ROOT / "user_data" / "data" / "kraken_tree"
PREREG = HERE / "preregistration_tree.json"
PICKS = HERE / "tree_picks.json"
BAR = pd.Timedelta(minutes=15)
HORIZON = 48                                  # ARO's label horizon
TREE = {"max_iter": 200, "max_depth": 3, "learning_rate": 0.05, "random_state": 1}   # = 069 / model_check baselines
TARGET = "target__trading"
TRAIL_DAYS = 90                               # width_free.py
ARM2, ARM2_SRC, ARM2_CLS = "krk_cs_tree", "krk_cs_aro", "NNNC_CS_TREE_KRK"
ARM1, ARM1_SRC, ARM1_CLS = "krk_tb", "krk_w_free_b150w", "NNNC_TB_KRK"
WALLET = {ARM2: 10000, ARM2_SRC: 10000, ARM1: 2500, ARM1_SRC: 2500}
EARLY = [f"f{i:02d}" for i in range(8)]
BW, SUFFIX = False, ""                        # amendment 1 (--bw): the 10M-wallet arm-2 pair


def _plan(tag: str) -> dict:
    return json.loads((FOLDS / f"plan_{tag}.json").read_text())


def _kraken_check(frames_or_df, label: str) -> None:
    """the last close of the first pair must equal the Kraken file's close at that date"""
    pair, s = next(iter(frames_or_df.items()))
    k = pd.read_feather(KRK / f"{pair.replace('/', '_')}-15m.feather", columns=["date", "close"])
    k["date"] = pd.to_datetime(k["date"], utc=True)
    d = pd.to_datetime(s["date"].iloc[-1], utc=True)
    kc = float(k.loc[k.date == d, "close"].iloc[0])
    if not np.isclose(kc, float(s["close"].iloc[-1]), rtol=1e-9):
        raise RuntimeError(f"{label}: not Kraken candles ({pair} {d}: {s['close'].iloc[-1]} vs {kc})")


# ------------------------------------------------------------------------------------------------------------ table
def table() -> int:
    from research.model_check.adapters.nnnc import NNNCAdapter
    from research.model_check.core import frames as FR
    from research.venue_kraken.retune import _kraken_context

    _kraken_context()
    plan = _plan(ARM2_SRC)
    ad = NNNCAdapter()
    spec = ad.spec(plan)
    pairs = ad.pairs(plan)
    train = FR.training_frame(ad, spec, pairs, {})
    raw = {p: ad.frame(p) for p in pairs[:1]}
    _kraken_check(raw, "table")
    cols = [c for c in train.columns if c.startswith("in__")]
    if len(cols) != 24:
        raise RuntimeError(f"expected ARO's 24 inputs, got {len(cols)}")
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT / "train.parquet", index=False)
    doc = {"rows": int(len(train)), "pairs": pairs, "inputs": cols, "horizon": spec.horizon,
           "positive_rate": round(float(np.nanmean(train[TARGET])), 4),
           "from": str(train.date.min()), "to": str(train.date.max()),
           "sha256": hashlib.sha256((OUT / "train.parquet").read_bytes()).hexdigest()}
    (OUT / "train.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "inputs"}))
    return 0


# -------------------------------------------------------------------------------------------------------------- fit
def _raw_dates(pairs) -> dict[str, pd.DatetimeIndex]:
    """the pair's real (unfilled) Kraken candles, as research/hgb_sizer/signals.raw_dates reads binance.us"""
    out = {}
    for p in pairs:
        d = pd.read_feather(KRK / f"{p.replace('/', '_')}-15m.feather", columns=["date"])
        out[p] = pd.DatetimeIndex(pd.to_datetime(d["date"], utc=True))
    return out


def fit(fid: str) -> int:
    from sklearn.ensemble import HistGradientBoostingClassifier

    from research.model_type.tree.signals import tail_starts

    t = time.perf_counter()
    f = next(x for x in _plan(ARM2_SRC)["folds"] if x["fold_id"] == fid)
    t0, t1, t2 = (pd.Timestamp(f[k], tz="UTC") for k in ("train_start", "test_start", "test_end"))
    card = pd.read_parquet(OUT / "train.parquet")
    card["date"] = pd.to_datetime(card["date"], utc=True)
    cols = [c for c in card.columns if c.startswith("in__")]
    tails = tail_starts(_raw_dates(sorted(card.pair.unique())), t0, t1)
    cut = pd.DatetimeIndex(card.pair.map(tails))
    fin = np.isfinite(card[cols].to_numpy(float)).all(axis=1)
    fit_m = fin & card[TARGET].notna().to_numpy() & (card.date >= t0).to_numpy() \
        & (card.date < cut - HORIZON * BAR).to_numpy()
    sc_m = fin & (card.date >= cut).to_numpy() & (card.date < t2).to_numpy()
    tr, te = card[fit_m], card[sc_m]
    m = HistGradientBoostingClassifier(**TREE).fit(tr[cols].to_numpy(float), tr[TARGET].to_numpy(float) > 0.5)
    tab = pd.DataFrame({"date": te.date, "pair": te.pair.astype(str),
                        "p_buy": m.predict_proba(te[cols].to_numpy(float))[:, 1]})
    tab.to_parquet(OUT / f"HGB_{fid}.parquet", index=False)
    res = {"fold": fid, "n_fit": int(len(tr)), "n_scored": int(len(te)), "inputs": cols,
           "fit_positive_rate": round(float(np.mean(tr[TARGET] > 0.5)), 4),
           "tail_starts": {p: str(v) for p, v in sorted(tails.items())},
           "fit_last": {p: str(g.date.max()) for p, g in tr.groupby("pair")},
           "sha256": hashlib.sha256((OUT / f"HGB_{fid}.parquet").read_bytes()).hexdigest(),
           "seconds": round(time.perf_counter() - t, 1)}
    (OUT / f"HGB_{fid}.json").write_text(json.dumps(res, indent=1))
    print(f"{fid}: fit {res['n_fit']} rows (pos {res['fit_positive_rate']}), scored {res['n_scored']} "
          f"({res['seconds']:.0f}s)")
    return 0


# ------------------------------------------------------------------------------------------------------------ plans
def plans() -> int:
    from evaluation.foldplan import derive

    for tag, src, cls, ms in ((ARM2, ARM2_SRC, ARM2_CLS, "NNNC_CS_ARO"), (ARM1, ARM1_SRC, ARM1_CLS, "NNNC_ARO")):
        sp = _plan(src)
        p = derive(sp, "NNNC", cls, tag, model_source=ms, class_prefix=cls,
                   params_file=ROOT / sp["params_snapshot"], run_id=tag)
        assert not p["validation_errors"], p["validation_errors"]
        p["config"] = sp["config"]
        p["thresholds"] = dict(sp["thresholds"])          # arm 1 keeps w_free's (unused by its entry); arm 2 overwritten
        (FOLDS / f"plan_{tag}.json").write_text(json.dumps(p, indent=2) + "\n")
        print(tag, cls, sp["config"])
    return 0


# ------------------------------------------------------------------------------------------------------------- pick
def _tree_scores(fid: str) -> pd.Series:
    t = pd.read_parquet(OUT / f"HGB_{fid}.parquet")
    t["date"] = pd.to_datetime(t["date"], utc=True)
    return t.set_index(["pair", "date"])["p_buy"]


def pick(fid: str) -> int:
    from research.control_sizer import pick as CP
    from research.hgb_sizer import pick as HP
    from research.model_calibration.width_twin import _gates
    from research.nnnc_framework import entries as E
    from research.venue_kraken.retune import _kraken_context
    from research.width_relative import pick as WP

    _kraken_context()
    HP.OUT = OUT
    plan_path = FOLDS / f"plan_{ARM2}.json"
    # arm 2: hgb_sizer's rule (it builds the frames itself; the Kraken check is repeated on a second load below)
    thr, extra = HP.pick(fid, plan_path)
    frames, _ = WP._frames(_plan(ARM2), fid, 0.0)
    _kraken_check(frames, fid)
    # arm 1: width_free's rule with the tree score: k-th largest score, k = ceil(S n), over the n candidate bars of
    # the 90 days before test_start, all pairs pooled
    f = next(x for x in _plan(ARM2)["folds"] if x["fold_id"] == fid)
    ts = pd.Timestamp(f["test_start"], tz="UTC")
    s_share = json.loads(PREREG.read_text())["arm1"]["S"]
    sc = _tree_scores(fid)
    buy = E.fold_params("NNNC_ARO", fid)
    vals, n_missing = [], 0
    first, last = None, None
    for pair, t in frames.items():
        t = t.assign(date=pd.to_datetime(t["date"], utc=True))
        g = _gates(t, buy) & (t["date"] >= ts - pd.Timedelta(days=TRAIL_DAYS)).to_numpy() & (t["date"] < ts).to_numpy()
        idx = pd.MultiIndex.from_arrays([np.full(int(g.sum()), pair), t["date"][g]])
        v = sc.reindex(idx).to_numpy(float)
        n_missing += int(np.isnan(v).sum())
        vals.append(np.nan_to_num(v, nan=0.0))
        if g.any():
            d0, d1 = t["date"][g].min(), t["date"][g].max()
            first = d0 if first is None else min(first, d0)
            last = d1 if last is None else max(last, d1)
    v = np.sort(np.concatenate(vals))[::-1]
    k = math.ceil(s_share * len(v))
    cut1 = float(v[k - 1])
    doc = json.loads(PICKS.read_text()) if PICKS.exists() else {}
    doc[fid] = {"arm2": {"threshold": CP.store(plan_path, fid, thr, extra), **extra},
                "arm1": {"cut": cut1, "S": s_share, "k": k, "candidates": int(len(v)),
                         "candidates_without_score": n_missing, "window": [str(first), str(last)]}}
    PICKS.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"{fid}: arm2 threshold {doc[fid]['arm2']['threshold']} (leak {extra['tail_leak_pairs']}), "
          f"arm1 cut {cut1:.4f} (k {k} of {len(v)}, missing {n_missing})")
    return 0 if not extra["tail_leak_pairs"] else 1


def verify(fid: str) -> int:
    from research.hgb_sizer import pick as HP
    from research.venue_kraken.retune import _kraken_context

    _kraken_context()
    HP.OUT = OUT
    return 0 if HP.verify(fid, FOLDS / f"plan_{ARM2}.json") else 1


# ------------------------------------------------------------------------------------------------------------ build
def build() -> int:
    from research.model_check.adapters.nnnc import NNNCAdapter

    picks = json.loads(PICKS.read_text())
    folds = [f["fold_id"] for f in _plan(ARM1)["folds"]]
    missing = [f for f in folds if f not in picks]
    if missing:
        raise SystemExit(f"REFUSED: no picks for {missing}")
    body = "{\n" + "".join(f"    {f!r}: {picks[f]['arm1']['cut']!r},\n" for f in folds) + "}"
    (STRAT / "NNNC" / "NNNC_TB_KRK_CUTS.py").write_text(
        '"""073 B1-T arm 1 cuts (research/venue_kraken/tree.py build; GENERATED from tree_picks.json): fold id -> the\n'
        "tree-score cut = width_free's rule (k-th largest, k = ceil(S n), over the 90 days of candidates before the\n"
        'fold\'s test_start) on the Kraken tree score."""\n'
        f"TREE_CUTS = {body}\n")
    ad = NNNCAdapter()
    for tag, src in ((ARM1, ARM1_SRC), (ARM2, ARM2_SRC)):
        a, s = _plan(tag), _plan(src)
        ad.ensure_fold_classes(a)
        ad.ensure_fold_classes(s)
        for fa, fs in zip(a["folds"], s["folds"], strict=True):
            ka, ks = ad.model_key(a, fa), ad.model_key(s, fs)
            if ka != ks:
                raise SystemExit(f"REFUSED: {tag} {fa['fold_id']} model key {ka} != {src} {ks}")
    print("model keys equal to the comparators' on every fold; cuts written")
    return 0


# ------------------------------------------------------------------------------------------------------------ check
def _trades(tag: str) -> pd.DataFrame:
    from research.wfilter.judge import trades

    t = trades(tag).reset_index(drop=True)
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    return t


def check() -> int:
    from research.venue_kraken.books import _datadir_ok

    from NNNC_TB_KRK_CUTS import TREE_CUTS

    pre = json.loads(PREREG.read_text())["instrument"]
    picks = json.loads(PICKS.read_text())
    out = {}
    for tag, src in ((ARM2, ARM2_SRC),) + (() if BW else ((ARM1, ARM1_SRC),)):
        a, c = _trades(tag), _trades(src)
        folds = sorted(c.fold_id.unique())
        r = {"datadir_verified": _datadir_ok(tag, folds),
             "zero_trade_folds": sorted(set(folds) - set(a.fold_id.unique())),
             "trades": int(len(a)), "comparator_trades": int(len(c))}
        a_sig = pd.to_datetime(a.open_date, utc=True) - BAR
        score = np.full(len(a), np.nan)
        for fid, g in a.groupby("fold_id"):
            s = _tree_scores(fid)
            score[g.index] = s.reindex(pd.MultiIndex.from_arrays([g.pair, a_sig[g.index]])).to_numpy(float)
        r["entries_without_tree_score"] = round(float(np.isnan(score).mean()), 4)
        if tag == ARM2:
            key = lambda t: set(zip(t.fold_id, t.pair, t.open_date.astype(str)))
            diff = [f for f in folds if key(a[a.fold_id == f]) != key(c[c.fold_id == f])]
            r["folds_trade_set_differs"] = diff
            r["capital_vs_comparator"] = round(float(a.stake_amount.astype(float).mean()
                                                     / c.stake_amount.astype(float).mean()), 4)
            r["thresholds_match_picks"] = all(abs(float(_plan(tag)["thresholds"][f]) - picks[f]["arm2"]["threshold"])
                                              < 1e-9 for f in folds)
            r["pass"] = bool(r["datadir_verified"] and not r["zero_trade_folds"]
                             and len(diff) <= pre["arm2_max_folds_trade_set_differs"]
                             and abs(r["capital_vs_comparator"] - 1) <= pre["arm2_capital_tolerance"]
                             and r["entries_without_tree_score"] <= pre["max_entries_without_score"]
                             and r["thresholds_match_picks"])
        else:
            cut = a.fold_id.map(TREE_CUTS).to_numpy(float)
            ok = np.nan_to_num(score, nan=-1.0) >= cut - 1e-12
            r["entries_at_or_above_cut"] = round(float(ok.mean()), 4)
            r["cuts_match_picks"] = all(TREE_CUTS[f] == picks[f]["arm1"]["cut"] for f in folds)
            r["pass"] = bool(r["datadir_verified"] and not r["zero_trade_folds"]
                             and r["entries_at_or_above_cut"] >= pre["arm1_min_entries_at_or_above_cut"]
                             and r["entries_without_tree_score"] <= pre["max_entries_without_score"]
                             and r["cuts_match_picks"])
        out[tag] = r
        print(tag, json.dumps(r))
    (HERE / f"tree_instrument{SUFFIX}.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if all(r["pass"] for r in out.values()) else 1


# ---------------------------------------------------------------------------------------------------------- verdict
def _peak_capital(t: pd.DataFrame) -> float:
    """largest total stake open at once (entry +, exit -)"""
    ev = pd.concat([pd.Series(t.stake_amount.astype(float).to_numpy(), index=pd.to_datetime(t.open_date, utc=True)),
                    pd.Series(-t.stake_amount.astype(float).to_numpy(), index=pd.to_datetime(t.close_date, utc=True))])
    return round(float(ev.sort_index(kind="stable").cumsum().max()), 0)


def verdict() -> int:
    from research.venue_kraken.tiers import read_book

    ins = json.loads((HERE / f"tree_instrument{SUFFIX}.json").read_text())
    out = {}
    for tag, src in (() if BW else ((ARM1, ARM1_SRC),)) + ((ARM2, ARM2_SRC),):
        if not ins[tag]["pass"]:
            out[tag] = {"decision": "INCONCLUSIVE", "why": "instrument failed; no P&L read"}
            continue
        a, c = read_book(_trades(tag), WALLET[tag]), read_book(_trades(src), WALLET[src])
        k = "pct_per_year_taker"
        ok = a["early"][k] > c["early"][k] and a["late"][k] > c["late"][k] and a["late"][k] > 0
        if BW:
            for b, t in ((tag, _trades(tag)), (src, _trades(src))):
                a.setdefault("peak_deployed_capital", {})[b] = _peak_capital(t)
        out[tag] = {"decision": "PASS (PROVISIONAL)" if ok else "FAIL", "comparator": src,
                    "arm": a, "comparator_book": c,
                    "gain_pp_per_year": {e: round(a[e][k] - c[e][k], 2) for e in ("early", "late")},
                    "worthwhile_both_halves": bool(a["early"][k] > 10 and a["late"][k] > 10)}
        print(tag, out[tag]["decision"], {e: a[e][k] for e in ("early", "late")}, "vs", src,
              {e: c[e][k] for e in ("early", "late")})
    (HERE / f"verdict_tree{SUFFIX}.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("table", "fit", "plans", "pick", "verify", "build", "check", "verdict"))
    ap.add_argument("--fold")
    ap.add_argument("--bw", action="store_true", help="amendment 1: arm 2 only, the 10M-wallet pair (*_bw)")
    a = ap.parse_args(argv)
    if a.bw:
        global ARM2, ARM2_SRC, BW, SUFFIX
        ARM2, ARM2_SRC, BW, SUFFIX = f"{ARM2}_bw", f"{ARM2_SRC}_bw", True, "_bw"
        WALLET.update({ARM2: 10000, ARM2_SRC: 10000})   # normalised to the original 10000 (amendment 1)
    if a.step in ("fit", "pick", "verify"):
        if not a.fold:
            raise SystemExit(f"{a.step} takes --fold")
        return {"fit": fit, "pick": pick, "verify": verify}[a.step](a.fold)
    return {"table": table, "plans": plans, "build": build, "check": check, "verdict": verdict}[a.step]()


if __name__ == "__main__":
    raise SystemExit(main())
