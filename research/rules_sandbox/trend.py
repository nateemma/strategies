"""Round 11 (nnnc_first_uses.json round_11): 038 vote C's Holt trend state at the width book's rows, and the norms.

trend_f48 = the mean of the 48-bar log-return forecasts of damped Holt on the last 32, 64, 128 and 256 log closes
(research/forecast/stat_tier._path, its frames and its gap rule) up to and including the bar; NaN unless all four are
finite. Computed once at the union of the book's signal rows (test windows, seeds 1 and 2) and validation-tail entries,
because a fit costs ~30 ms. Writes trend_f48.parquet; `refs` writes trend_refs.json (per cutoff: each round 11 factor's
mean on the book's validation-tail entries).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.trend rows|refs [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "trend_f48.parquet"
REFS = HERE / "trend_refs.json"
MEMBERS = ("holt_w32", "holt", "holt_w128", "holt_w256")
HORIZON = 48
WEIGHTS = (1.0, 0.5)  # favoured, not favoured


def _book_rows(book_name: str = "cs_aro") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signal rows of every fold's test table on seeds 1 and 2; validation-tail entries with their cutoff)."""
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C

    book = B.load(book_name)
    test, tail = [], []
    for fold, cfg in book["folds"].items():
        for seed in (1, 2):
            t = C.load_table("ARO", fold, seed)
            test.append(t.loc[B.base_mask(book, fold, t), ["pair", "date"]])
        t = C.load_table("ARO", fold, 1, "tail")
        tail.append(t.loc[B.base_mask(book, fold, t), ["pair", "date"]].assign(cutoff=cfg["train_timerange"].split("-")[1]))
    return pd.concat(test).drop_duplicates(), pd.concat(tail, ignore_index=True)


def forecast_pair(args) -> pd.DataFrame:
    pair, dates = args
    from research.forecast import frames as F
    from research.forecast import stat_tier as S

    d = F.read(pair, ["date", "lc", "has_data"])
    pos = pd.Series(np.arange(len(d)), index=pd.DatetimeIndex(d["date"]))
    lc, hd = d["lc"].to_numpy(float), d["has_data"].to_numpy(bool)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ts in dates:
            i = pos.get(ts)
            f = []
            for m in MEMBERS:
                w = S.window_of(m)
                if i is None or i < w or not hd[i] or hd[i - w + 1: i + 1].mean() < 0.5:
                    f.append(np.nan)
                    continue
                try:
                    f.append(float(S._path(m, lc[i - w: i + 1])[HORIZON - 1]))
                except Exception:  # a failed fit is no state, never zero
                    f.append(np.nan)
            out.append(float(np.mean(f)) if np.all(np.isfinite(f)) else np.nan)
    return pd.DataFrame({"pair": pair, "date": list(dates), "trend_f48": out})


def rows(workers: int = 4) -> int:
    test, tail = _book_rows()
    need = pd.concat([test, tail[["pair", "date"]]]).drop_duplicates()
    done = pd.read_parquet(CACHE) if CACHE.is_file() else pd.DataFrame(columns=["pair", "date", "trend_f48"])
    if len(done):
        done["date"] = pd.to_datetime(done["date"], utc=True)
        need = need.merge(done[["pair", "date"]], on=["pair", "date"], how="left", indicator=True)
        need = need[need["_merge"] == "left_only"].drop(columns="_merge")
    print("rows to forecast", len(need), "cached", len(done), flush=True)
    jobs = []
    for p, g in need.groupby("pair"):
        ds = sorted(g["date"])
        jobs += [(p, ds[i: i + 2000]) for i in range(0, len(ds), 2000)]
    parts = [done] if len(done) else []
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(forecast_pair, jobs)):
            parts.append(r)
            print(f"{k + 1}/{len(jobs)} {r['pair'].iloc[0]} {len(r)} finite {r['trend_f48'].notna().mean():.3f}", flush=True)
            pd.concat(parts, ignore_index=True).to_parquet(CACHE)
    return 0


def trend_at(t: pd.DataFrame) -> np.ndarray:
    c = pd.read_parquet(CACHE)
    c["date"] = pd.to_datetime(c["date"], utc=True)
    return t[["pair", "date"]].merge(c, on=["pair", "date"], how="left")["trend_f48"].to_numpy(float)


def factor(state: np.ndarray, favoured: np.ndarray) -> np.ndarray:
    """WEIGHTS[0] where favoured, WEIGHTS[1] where not, 1 where there is no state (state NaN)."""
    return np.where(np.isfinite(state), np.where(favoured, WEIGHTS[0], WEIGHTS[1]), 1.0)


def trend_factor(s: np.ndarray, direction: str) -> np.ndarray:
    if direction not in ("with", "against"):
        raise ValueError(f"direction {direction!r}")
    with np.errstate(invalid="ignore"):
        up = s > 0
    return factor(s, up if direction == "with" else ~up)


def rel_factor(r: np.ndarray, favour: str) -> np.ndarray:
    if favour not in ("idio", "sys"):
        raise ValueError(f"favour {favour!r}")
    with np.errstate(invalid="ignore"):
        idio = r < 0
    return factor(r, idio if favour == "idio" else ~idio)


def refs() -> int:
    from research.rules_sandbox import garch_pole as GP

    _, tail = _book_rows()
    s, r = trend_at(tail), GP.rel96(tail)
    out = {}
    for cut, g in tail.groupby("cutoff"):
        i = g.index.to_numpy()
        out[cut] = {"entries": int(len(i)), "trend_finite": float(np.isfinite(s[i]).mean()), "rel_finite": float(np.isfinite(r[i]).mean()),
                    **{f"norm_trend_{d}": float(trend_factor(s[i], d).mean()) for d in ("with", "against")},
                    **{f"norm_rel_{f}": float(rel_factor(r[i], f).mean()) for f in ("idio", "sys")}}
        print(cut, {k: round(v, 4) for k, v in out[cut].items()}, flush=True)
    REFS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


def ref(cutoff: str) -> dict:
    return json.loads(REFS.read_text())[cutoff]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rows", "refs"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raise SystemExit(rows(a.workers) if a.cmd == "rows" else refs())
