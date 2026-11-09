"""045 T007: each column's 24-bar change at every width-book trade, the controls, and eligibility.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.extract

Writes results/trades.feather (with fwd_ret), results/deltas.feather (tid x column, float32, NaN =
unmatched) and results/columns.json. Reads no P&L beyond carrying net5 in trades.feather.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.indicator_screen import harvest as H
from research.indicator_screen import panel as P
from research.indicator_voi import common as C
from research.indicator_voi import stats as S
from research.indicator_voi import trades as TR

TAGS = H.HERE / "tags.json"
CHUNK = 80
BAR = pd.Timedelta(minutes=15)


def value_columns() -> list[str]:
    m = json.loads(H.MANIFEST.read_text())
    return [c["name"] for c in m["columns"] if c["kind"] == "value" and c["causality"] != "FAIL"]


def tags() -> dict[str, str]:
    return json.loads(TAGS.read_text())["tags"]


def positions(dates: pd.DatetimeIndex, ok: np.ndarray, t: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Row of t and of t+24 on this pair; -1 where unmatched (missing, not 24 bars apart, not data_ok)."""
    p0 = dates.get_indexer(pd.DatetimeIndex(t))
    p1 = p0 + C.HORIZON
    good = (p0 >= 0) & (p1 < len(dates))
    g = np.where(good)[0]
    good[g] &= (dates[p1[g]] - dates[p0[g]]) == C.HORIZON * BAR
    g = np.where(good)[0]
    good[g] &= ok[p0[g]] & ok[p1[g]]
    return np.where(good, p0, -1), np.where(good, p1, -1)


def placebo(pair: str, n: int) -> np.ndarray:
    return np.random.default_rng(C.PLACEBO_SEED + P.screen_pairs().index(pair)).standard_normal(n)


def extract() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = TR.load()
    cols = value_columns()
    out = {c: np.full(len(tr), np.nan, np.float32) for c in [*cols, *C.CONTROLS]}
    fwd = np.full(len(tr), np.nan)
    for pair, g in tr.groupby("pair"):
        base = H.read_cache(pair, ["meta:data_ok", "close"], C.CACHE)
        dates = pd.DatetimeIndex(base["date"])
        p0, p1 = positions(dates, base["meta:data_ok"].to_numpy() > 0, g["t"])
        m = p0 >= 0
        rows = g.index.to_numpy()[m]
        a, b = p0[m], p1[m]
        lc = np.log(base["close"].to_numpy(np.float64))
        fwd[rows] = lc[b] - lc[a]
        out["ctl:fwd_ret"][rows] = lc[b] - lc[a]
        pl = placebo(pair, len(dates))
        out["ctl:placebo"][rows] = pl[b] - pl[a]
        for i in range(0, len(cols), CHUNK):
            f = H.read_cache(pair, cols[i:i + CHUNK], C.CACHE)
            for c in cols[i:i + CHUNK]:
                if c in f:
                    v = f[c].to_numpy(np.float64)
                    out[c][rows] = (v[b] - v[a]).astype(np.float32)
    out = {c: np.where(np.isfinite(v), v, np.nan).astype(np.float32) for c, v in out.items()}
    tr = tr.assign(fwd_ret=fwd)
    return tr, pd.DataFrame({"tid": tr["tid"].to_numpy(), **out})


def describe(tr: pd.DataFrame, deltas: pd.DataFrame) -> dict:
    tg = tags()
    era = tr["era"].to_numpy()
    out = {}
    for c in deltas.columns[1:]:
        d = deltas[c].to_numpy(np.float64)
        thr = S.threshold(d)
        b = S.bits(d, thr)
        tag = "control" if c in C.CONTROLS else tg.get(c, "untagged")
        ok, reason, shares, minority = S.eligibility(b, era, tag)
        out[c] = {"tag": tag, "eligible": ok, "reason": reason, "threshold": thr,
                  "matched_share": {e: round(v, 4) for e, v in shares.items()}, "minority_share": round(minority, 4)}
    return out


def main() -> int:
    tr, deltas = extract()
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    tr.to_feather(C.RESULTS / "trades.feather")
    deltas.to_feather(C.RESULTS / "deltas.feather")
    cols = describe(tr, deltas)
    C.write_json(C.RESULTS / "columns.json", cols)
    n = pd.Series([v["reason"] or "eligible" for v in cols.values()]).value_counts()
    print(f"{len(tr)} trades, fwd_ret matched {np.isfinite(tr['fwd_ret']).mean():.4f}; columns: {n.to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
