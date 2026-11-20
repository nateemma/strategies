"""059 shared plumbing: light-mode guards, cache keys, folds / eras, price data (research R1, R8)."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
CACHE = HERE / "cache"
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
FOLD_PLAN = STRAT / "evaluation" / "folds" / "plan_cs_tba.json"
BAR = pd.Timedelta(minutes=15)
MEM_FLOOR_GB = 8.0


def light_mode() -> None:
    """CPU-only, 2 threads, low priority (FR-021). Call before importing numpy-heavy libraries where possible."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "2")
    try:
        os.nice(10)
    except OSError:
        pass


def free_memory_gb() -> float:
    """available memory on macOS (vm_stat free + inactive + speculative pages), else +inf."""
    try:
        import subprocess

        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
        page = int(out.split("page size of ")[1].split(" ")[0])
        get = lambda k: int(next(l for l in out.splitlines() if l.startswith(k)).split(":")[1].strip(" ."))
        return (get("Pages free") + get("Pages inactive") + get("Pages speculative")) * page / 2 ** 30
    except Exception:
        return float("inf")


def memory_ok() -> bool:
    return free_memory_gb() >= MEM_FLOOR_GB


def code_hash(*parts, files: tuple[str, ...] | None = None) -> str:
    """hash of the source files that produce a cache (default: the whole package) plus the declared parts, so a code
    change re-keys only the caches it can affect (FR-022)."""
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")) if files is None else [HERE / x for x in files]:
        h.update(f.read_bytes())
    h.update(json.dumps(parts, sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(p)


def prereg() -> dict:
    return json.loads(PREREG.read_text())


# ------------------------------------------------------------------ folds and eras
def folds(ids: list[str] | None = None) -> list[dict]:
    """screen folds (pre-registration) with timestamps and era."""
    pre = prereg()
    ids = ids or pre["folds"]
    eras = pre["eras"]
    plan = json.loads(FOLD_PLAN.read_text())
    out = []
    for f in plan["folds"]:
        if f["fold_id"] in ids:
            out.append({"fold_id": f["fold_id"], "era": eras[f["fold_id"]],
                        "train_start": pd.Timestamp(f["train_start"], tz="UTC"),
                        "test_start": pd.Timestamp(f["test_start"], tz="UTC"),
                        "test_end": pd.Timestamp(f["test_end"], tz="UTC") + pd.Timedelta(days=1)})
    return out


# ------------------------------------------------------------------ prices
@lru_cache(maxsize=1)
def pairs() -> tuple[str, ...]:
    from research.flh.inputs import Provider

    return tuple(Provider("NNNC_A_Raw_Open").pairs())


def ohlcv(pair: str) -> pd.DataFrame:
    """full-history 15m OHLCV with missing candles filled, cached. `filled` marks candles absent from the data file
    (inserted by the loader); a real zero-volume candle is NOT a gap (thin binanceus pairs have many)."""
    p = CACHE / "ohlcv" / f"{pair.replace('/', '_')}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    from freqtrade.data.history import load_pair_history
    from research.flh.inputs import Provider

    prov = Provider("NNNC_A_Raw_Open")
    df = prov.raw(pair)[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    c = prov.cfg
    real = load_pair_history(pair, c["timeframe"], Path(c["datadir"]), fill_up_missing=False,
                             data_format=c.get("dataformat_ohlcv", "feather"))
    df["filled"] = ~df["date"].isin(pd.to_datetime(real["date"], utc=True))
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return df


def gap_bar(df: pd.DataFrame) -> np.ndarray:
    """a candle missing from the data file (the `filled` column); frames without it fall back to zero volume and
    flat (synthetic test frames)."""
    if "filled" in df.columns:
        return df["filled"].to_numpy(bool)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    return (df["volume"].to_numpy(float) <= 0) & (o == h) & (h == l) & (l == c)
