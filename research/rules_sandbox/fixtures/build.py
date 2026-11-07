"""Build the committed fixture (042 FR-028): one fold of one strategy, so tests run from a clean checkout with no tables or
weights. ARO f00 for the four pairs with the most signals: its table, bars trimmed to the window, and two book snapshots
(wf_aro_g24 model entries, w_aro width entries) cut to those pairs.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.fixtures.build
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.rules_sandbox import books as B
from research.rules_sandbox import cache as C

HERE = Path(__file__).resolve().parent
FOLD = "f00"


def main() -> int:
    t = C.load_table("ARO", FOLD, 1)
    pairs = t[t["enter_long"] == 1].groupby("pair").size().sort_values(ascending=False).index[:4].tolist()
    t = t[t["pair"].isin(pairs)].reset_index(drop=True)
    t.to_parquet(HERE / "ARO_f00.parquet")
    a = t["date"].min().tz_localize(None).to_datetime64()
    z = t["date"].max().tz_localize(None).to_datetime64()
    arrays = {}
    for p in pairs:
        b, vol, dates = C.load_bars(p)
        i, j = np.searchsorted(dates, a) - 200, np.searchsorted(dates, z) + 10
        key = p.replace("/", "_")
        for name in ("open", "high", "low", "close", "atr", "rvol", "gm"):
            arrays[f"{key}__{name}"] = getattr(b, name)[i:j]
        arrays[f"{key}__volume"] = vol[i:j]
        arrays[f"{key}__dates"] = dates[i:j]
    np.savez_compressed(HERE / "bars.npz", **arrays)
    for name in ("wf_aro_g24", "w_aro"):
        book = dict(B.load(name))
        book["whitelist"] = [p for p in book["whitelist"] if p in pairs]
        book["folds"] = {FOLD: book["folds"][FOLD]}
        (HERE / f"{name}.json").write_text(json.dumps(book, indent=1, sort_keys=True) + "\n")
    v = C.load_volreg()
    v = v[(v.index >= pd.Timestamp(a, tz="UTC")) & (v.index <= pd.Timestamp(z, tz="UTC"))]
    v.to_frame("volreg").to_parquet(HERE / "volreg.parquet")
    size = sum(f.stat().st_size for f in HERE.iterdir() if f.is_file() and f.suffix != ".py")
    print(pairs, f"{size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
