"""Offline calibrated-sizing replay (research/calib_sizer/preregistration.json). No backtests.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.calib_sizer.replay
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parents[1] / "user_data" / "data"
BAR = pd.Timedelta(minutes=15)
FOLDS = [f"f{i:02d}" for i in range(15)]
EARLY = FOLDS[:8]
YEARS = {"early": 8 * 90 / 365.25, "late": 7 * 90 / 365.25}
STAKE, WALLET, N_PLACEBO = 900.0, 10000.0, 200
HEADROOM = 10.0                                  # Framework BaseStrategy.QUOTE_VOLUME_HEADROOM_MULT


def _table(path: Path, col: str = "p_buy") -> pd.Series:
    t = pd.read_parquet(path, columns=["date", "pair", col])
    t["date"] = pd.to_datetime(t["date"], utc=True)
    return t.drop_duplicates(["pair", "date"]).set_index(["pair", "date"])[col]


def book(name: str) -> pd.DataFrame:
    from research.wfilter.judge import trades

    rid = {"bus": "cs_aro", "krk": "krk_cs_aro_bw"}[name]
    t = trades(rid).reset_index(drop=True)
    t["stake"] = t.stake_amount.astype(float)
    if name == "bus":
        t["r"] = t.profit_abs.astype(float) / t.stake
    else:
        from research.venue_kraken.tiers import with_tiers
        t["r"] = with_tiers(t)["net_taker"].to_numpy() / t.stake

    sig = pd.to_datetime(t.open_date, utc=True) - BAR
    for fid, g in t.groupby("fold_id"):
        idx = pd.MultiIndex.from_arrays([g.pair, sig[g.index]])
        if name == "bus":
            aro = pd.read_parquet(STRAT / f"research/nnnc_framework/signals/ARO_{fid}.parquet")
            aro["date"] = pd.to_datetime(aro["date"], utc=True)
            aro = aro.drop_duplicates(["pair", "date"]).set_index(["pair", "date"])
            for k, c in (("aro", "p_buy"), ("atr", "atr_pct_roll"), ("bbw", "bb_width")):
                t.loc[g.index, k] = aro[c].reindex(idx).to_numpy(float)
            q = (aro["volume"] * aro["close"]).reindex(idx).to_numpy(float)
            t.loc[g.index, "cap"] = q / HEADROOM
            t.loc[g.index, "hgb"] = _table(DATA / f"hgb_sizer/HGB_{fid}.parquet").reindex(idx).to_numpy(float)
            t.loc[g.index, "cmp"] = _table(DATA / f"cmp_sizer/HGB_{fid}.parquet").reindex(idx).to_numpy(float)
        else:
            t.loc[g.index, "tree"] = _table(DATA / f"kraken_tree/HGB_{fid}.parquet").reindex(idx).to_numpy(float)
    if name == "krk":
        caps = []
        for pair, g in t.groupby("pair"):
            k = pd.read_feather(DATA / f"kraken_priced/{pair.replace('/', '_')}-15m.feather", columns=["date", "close", "volume"])
            k["date"] = pd.to_datetime(k["date"], utc=True)
            q = (k.volume * k.close).set_axis(k.date)
            caps.append(pd.Series(q.reindex(sig[g.index]).to_numpy(float) / HEADROOM, index=g.index))
        t["cap"] = pd.concat(caps)
    # instrument: the booked stake must equal min(nominal two-level stake, fillable cap)
    nominal = np.where(t.enter_tag.astype(str).str.endswith("disagree"), STAKE * 2 / 3, STAKE * 4 / 3)
    t["cap_check"] = np.abs(t.stake - np.minimum(nominal, t.cap)) <= np.maximum(1.0, 0.01 * t.stake)
    return t


def _cal_weights(fit_s, fit_r, s, veto=False):
    ok = ~np.isnan(fit_s)
    w = np.ones(len(s))
    if ok.sum() < 20:
        return w
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(fit_s[ok], fit_r[ok])
    have = ~np.isnan(s)
    m = iso.predict(s[have])
    if veto:
        w[have] = np.where(m < 0, 0.0, 1.0)
        return w
    mf = iso.predict(fit_s[ok])
    mu, sd = mf.mean(), mf.std()
    if sd > 0:
        w[have] = np.clip(1 + (m - mu) / sd / 3, 1 / 3, 5 / 3)
    return w


def _combo(prior: pd.DataFrame, cur: pd.DataFrame, cols):
    """ridge on z-scored scores fitted on the prior trades -> predictions for (prior, cur); NaN score -> 0 (mean)"""
    mu, sd = prior[cols].mean(), prior[cols].std().replace(0, 1)
    z = lambda d: ((d[cols] - mu) / sd).fillna(0.0).to_numpy()
    m = Ridge(alpha=1.0).fit(z(prior), prior.r.to_numpy())
    return m.predict(z(prior)), m.predict(z(cur))


def weights(t: pd.DataFrame, rule: str, score: str, perm_rng=None) -> np.ndarray:
    w = np.ones(len(t))
    for i, fid in enumerate(FOLDS):
        cur = t.fold_id == fid
        if not cur.any():
            continue
        prior = t.fold_id.isin(FOLDS[:i])
        if rule == "bound":
            prior = cur
        elif i == 0:
            continue
        P, C = t[prior], t[cur]
        if score == "combo":
            fs, s = _combo(P, C, ["aro", "hgb", "cmp", "atr", "bbw"])
        else:
            fs, s = P[score].to_numpy(float), C[score].to_numpy(float)
        if perm_rng is not None:
            s = perm_rng.permutation(s)
        w[cur.to_numpy()] = _cal_weights(fs, P.r.to_numpy(), s, veto=(rule == "veto"))
    return w


def pct(t: pd.DataFrame, w: np.ndarray) -> dict:
    out = {}
    for era in ("early", "late"):
        m = (t.fold_id.isin(EARLY) if era == "early" else ~t.fold_id.isin(EARLY)).to_numpy()
        st = np.minimum(w[m] * STAKE, t.cap.to_numpy()[m])          # the fill cap binds every rule as it binds the book
        flat_st = np.minimum(STAKE, t.cap.to_numpy()[m]).sum()
        pnl = flat_st * (st * t.r.to_numpy()[m]).sum() / st.sum()   # equal capital to flat
        out[era] = round(100 * pnl / WALLET / YEARS[era], 2)
    return out


def run(name: str) -> dict:
    t = book(name)
    scores = ["aro", "hgb", "cmp", "atr", "bbw", "combo"] if name == "bus" else ["tree"]
    flat = pct(t, np.ones(len(t)))
    two = pct(t, np.where(t.enter_tag.astype(str).str.endswith("disagree"), 2 / 3, 4 / 3))
    res = {"trades": int(len(t)), "cap_check": round(float(t.cap_check.mean()), 4),
           "capped_below_900": round(float((t.cap < STAKE).mean()), 3), "missing_score_share": {s: round(float(t[s].isna().mean()), 4)
                                                          for s in scores if s != "combo"},
           "flat": flat, "two_level": two, "rules": {}}
    for s in scores:
        for rule in ("cal", "veto", "bound"):
            w = weights(t, rule, s)
            p = pct(t, w)
            r = {"pct_per_year": p, "vs_two_level": {e: round(p[e] - two[e], 2) for e in p},
                 "vs_flat": {e: round(p[e] - flat[e], 2) for e in p}, "mean_w": round(float(w.mean()), 3)}
            if rule != "bound":
                rng = np.random.default_rng(1)
                pl = [pct(t, weights(t, rule, s, rng)) for _ in range(N_PLACEBO)]
                r["placebo_share_ge"] = {e: round(float(np.mean([q[e] - flat[e] >= r["vs_flat"][e] for q in pl])), 3)
                                         for e in p}
                r["worth_a_backtest"] = bool(all(r["vs_two_level"][e] >= 1.0 and r["placebo_share_ge"][e] <= 0.05
                                                 for e in p))
            res["rules"][f"{rule}_{s}"] = r
            print(name, f"{rule}_{s}", r, flush=True)
    return res


def main() -> int:
    out = {n: run(n) for n in ("bus", "krk")}
    (HERE / "replay.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    raise SystemExit(main())
