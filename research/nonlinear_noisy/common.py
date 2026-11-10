"""049 non-linear-noisy: paths, pairs, constants, eras (045's), gates."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.indicator_voi import common as VC
from research.leak_oracle import common as LC

STRAT = LC.STRAT
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FILTERS = RESULTS / "filters"
PREREG = HERE / "preregistration.json"
PARAMS = RESULTS / "params.json"
DATA = STRAT.parents[0] / "data" / "binanceus"
TRADES = VC.RESULTS / "trades.feather"
sys.path[:0] = [str(STRAT)]

ALTS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
PAIRS = ALTS + ("BTC",)
FIT_END = pd.Timestamp("2022-01-01", tz="UTC")
FIT_MIN_DAYS = 90
WARMUP = 960
GAP_FLAG_BARS = 16
GAP_WARMUP = 96
ERAS, CONFIRM, SELECT_ERA = VC.ERAS, VC.CONFIRM, VC.SELECT_ERA
SEED = 49
N_SHIFTS = 1000
write_json = LC.write_json


def load(pair: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / f"{pair}_USDT-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def era_of_date(d: pd.Series) -> np.ndarray:
    d = pd.to_datetime(d, utc=True)
    return np.where(d < pd.Timestamp("2023-01-01", tz="UTC"), "E0",
                    np.where(d < pd.Timestamp("2024-12-21", tz="UTC"), "early", "late"))


def busy() -> list[str]:
    from research.crossing_voi.common import busy as b
    return b()


def refusals(result_paths=()) -> list[str]:
    bad = LC.refusals(result_paths, prereg=PREREG)
    if busy():
        bad.append(f"a freqtrade job is running (one heavy job at a time): {busy()}")
    return bad


def refuse(result_paths=()) -> int | None:
    bad = refusals(result_paths)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return None


def read(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}
