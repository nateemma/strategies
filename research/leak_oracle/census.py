"""043 T018: the candidate census -- every Ichimoku entry candidate 2021-03 .. 2026-09, from the one
long Ichimoku_LO_perfect backtest's sink (candidates do not depend on the oracle mode, research R1).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.census
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from research.leak_oracle import common as C

CENSUS_LAST = "202609070000"  # the census timerange ends 2026-09-07 (inclusive last candle)


def census_files() -> list:
    """Per pair, the LONGEST sink file ending at the census end. Pairs list on different dates
    (XRP's data starts 2023-07), so the first date cannot identify the census; the perfect arm's
    f14 fold file ends on the same day but starts much later."""
    best = {}
    for p in (C.SINK / C.CENSUS_CLASS).glob("*.feather"):
        pair, first, last = p.stem.split("__")
        if last == CENSUS_LAST and (pair not in best or first < best[pair][0]):
            best[pair] = (first, p)
    return sorted(v[1] for v in best.values())


def sha() -> str:
    h = hashlib.sha256()
    for p in census_files():
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def pair_of(stem: str) -> str:
    return stem.split("__")[0].replace("_", "/")


def assign_windows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["window"] = ""
    for w, (a, b) in C.windows().items():
        df.loc[(df["date"] >= a) & (df["date"] < b), "window"] = w
    df["era"] = df["window"].map(C.era_of).fillna("")
    return df


def load() -> pd.DataFrame:
    files = census_files()
    if not files:
        raise SystemExit(f"no census sink under {C.SINK / C.CENSUS_CLASS} (run the T018 census backtest)")
    parts = []
    for p in files:
        d = pd.read_feather(p)
        d["pair"] = pair_of(p.stem)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return assign_windows(df.sort_values(["date", "pair"]).reset_index(drop=True))


def summary(df: pd.DataFrame) -> dict:
    out = {}
    for era in ("all",) + C.ERAS:
        d = df if era == "all" else df[df["era"] == era]
        fin = d[np.isfinite(d["r"])]
        out[era] = {"n_candidates": int(len(d)), "n_nan_horizon": int(len(d) - len(fin)),
                    "pos_rate": round(float(fin["bit"].mean()), 4) if len(fin) else None,
                    "tie_share": round(float((fin["r"] == 0).mean()), 4) if len(fin) else None,
                    "pairs": int(d["pair"].nunique())}
    return out


def main(argv=None) -> int:
    df = load()
    s = {"census_sha": sha(), "files": len(census_files()), "per_era": summary(df)}
    C.write_json(C.RESULTS / "census.json", s)
    for era, v in s["per_era"].items():
        print(f"{era:6s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
