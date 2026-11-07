"""Committed manifest of the score tables (feature 042, FR-027, contract C9).

The tables are ignored by git; this file is what lets anyone detect a changed table, and test a regenerated one.
`content_hash` covers values, not the file: the table sorted by (pair, date), column names, then each column's values,
so a rewrite of identical values by another parquet writer keeps its hash (research R10).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.manifest build|check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
PATH = Path(__file__).resolve().parent / "manifest.json"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
BEAR = STRAT / "research" / "bear2022" / "tables"
DATA = STRAT.parents[1] / "user_data" / "data" / "rules_sandbox"
TABLES = DATA / "tables"
ROUND = 12


def table_id(path: Path) -> str:
    path = Path(path).resolve()
    if path.is_relative_to(DATA):
        return "data:" + str(path.relative_to(DATA))
    return str(path.relative_to(STRAT))


def table_path(tid: str) -> Path:
    return DATA / tid[5:] if tid.startswith("data:") else STRAT / tid


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["pair", "date"], kind="mergesort").reset_index(drop=True) if {"pair", "date"} <= set(df.columns) else df


def _column_bytes(s: pd.Series) -> bytes:
    if pd.api.types.is_datetime64_any_dtype(s):
        d = pd.to_datetime(s, utc=True)
        return d.astype("datetime64[ns, UTC]").astype("int64").to_numpy().tobytes()
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_integer_dtype(s):
        return s.to_numpy().astype("int64").tobytes()
    if pd.api.types.is_float_dtype(s):
        return np.nan_to_num(s.to_numpy(float), nan=np.inf).tobytes() + s.isna().to_numpy().tobytes()
    return "\0".join(s.fillna("").astype(str)).encode()


def content_hash(df: pd.DataFrame) -> str:
    df = _sorted(df)
    h = hashlib.sha256()
    for c in sorted(df.columns):
        h.update(c.encode())
        h.update(_column_bytes(df[c]))
    return h.hexdigest()


def summary(df: pd.DataFrame) -> dict:
    out = {}
    for c in sorted(df.columns):
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            continue
        v = s.to_numpy(float)
        ok = v[np.isfinite(v)]
        out[c] = {"n": int(len(v)), "nan": int(np.isnan(v).sum()),
                  "min": round(float(ok.min()), ROUND) if len(ok) else None,
                  "max": round(float(ok.max()), ROUND) if len(ok) else None,
                  "mean": round(float(ok.mean()), ROUND) if len(ok) else None}
    return out


def entry_for(df: pd.DataFrame, *, cls=None, seed=None, model_key=None, note=None, timerange=None, window="test") -> dict:
    return {"class": cls, "seed": seed, "model_key": model_key, "model_key_note": note, "timerange": timerange,
            "window": window, "rows": int(len(df)), "content_hash": content_hash(df), "columns": summary(df)}


def load() -> dict:
    return json.loads(PATH.read_text()) if PATH.is_file() else {}


def save(m: dict) -> None:
    PATH.write_text(json.dumps(dict(sorted(m.items())), indent=0, separators=(",", ":")) + "\n")


class TableMismatch(ValueError):
    pass


def check_table(tid: str, df: pd.DataFrame, entry: dict | None = None) -> None:
    """Raises TableMismatch naming the table and what differs (acceptance US1-4)."""
    entry = entry if entry is not None else load().get(tid)
    if entry is None:
        raise TableMismatch(f"{tid}: no manifest entry")
    if len(df) != entry["rows"]:
        raise TableMismatch(f"{tid}: {len(df)} rows, manifest has {entry['rows']}")
    if content_hash(df) != entry["content_hash"]:
        now = summary(df)
        diff = [c for c in sorted(set(now) | set(entry["columns"])) if now.get(c) != entry["columns"].get(c)]
        raise TableMismatch(f"{tid}: content differs from the manifest (hash); summary columns differing: {diff or 'none'}")


def check_summary(tid: str, df: pd.DataFrame, entry: dict, tol: float = 1e-6) -> list:
    """A regenerated table with no original to compare: columns whose summary moved beyond `tol`."""
    now, bad = summary(df), []
    for c, s in entry["columns"].items():
        n = now.get(c)
        if n is None or n["nan"] != s["nan"] or n["n"] != s["n"]:
            bad.append(c)
        elif any(s[k] is not None and n[k] is not None and abs(s[k] - n[k]) > tol for k in ("min", "max", "mean")):
            bad.append(c)
    return bad


# ---------------------------------------------------------------------------- provenance (research R11)

def _bear_class(name: str) -> tuple:
    """A bear2022 table name -> (class, seed, or None if not a single model's table)."""
    parts = name.split("_")
    fid = next(p for p in parts if p.startswith("f") and p[1:].isdigit())
    sfx = next((p for p in parts if p in ("s2", "s3", "e12")), None)
    seed = {"s2": 2, "s3": 3, "e12": None, None: 1}[sfx]
    if parts[0] == "wf":
        cls = f"MT2B_{fid}" + (f"_{sfx}" if sfx in ("s2", "s3") else "")
    else:
        cls = "Y22B_f00" + (f"_{sfx}" if sfx in ("s2", "s3") else "")
    return (None if sfx == "e12" else cls), seed


def _record_keys() -> dict:
    """class -> model key hash, from every arm record that holds one (no freqtrade needed)."""
    keys: dict = {}
    for p in (STRAT / "regime" / "arms").glob("*.json"):
        try:
            k = json.loads(p.read_text()).get("model_key")
        except Exception:  # noqa: BLE001 -- a corrupt old record holds no key
            continue
        if isinstance(k, dict) and k.get("class") and k.get("hash"):
            keys.setdefault(k["class"], k["hash"])
    return keys


def provenance(path: Path, meta: dict, keys: dict) -> dict:
    name = path.stem
    if path.parent == BEAR:
        cls, seed = _bear_class(name)
        if cls is None:
            return {"cls": None, "seed": None, "model_key": None, "note": "ensemble table: scores averaged over seeds 1 and 2"}
        key = keys.get(cls) or keys.get(cls.split("_f")[0] + "RC" + "_f" + cls.split("_f")[1])
        return {"cls": cls, "seed": seed, "model_key": key, "note": None if key else "no arm record holds this class's key"}
    m = meta.get(name)
    cls = m.get("class") if m else None
    key = keys.get(cls) if cls else None
    note = None if key else ("not in signals/meta.json" if not cls else "no arm record holds this class's key")
    return {"cls": cls, "seed": 1, "model_key": key, "note": note}


def build(paths=None) -> dict:
    meta = json.loads((SIG / "meta.json").read_text())  # read only: the user's working copy
    keys = _record_keys()
    m = load()
    paths = sorted(paths) if paths else sorted(SIG.glob("*.parquet")) + sorted(BEAR.glob("*.parquet"))
    for p in paths:
        tid = table_id(p)
        pr = provenance(Path(p), meta, keys)
        m[tid] = entry_for(pd.read_parquet(p), cls=pr["cls"], seed=pr["seed"], model_key=pr["model_key"], note=pr["note"])
    save(m)
    return m


def check() -> list:
    m, bad = load(), []
    disk = {table_id(p) for p in list(SIG.glob("*.parquet")) + list(BEAR.glob("*.parquet")) + list(TABLES.glob("*.parquet"))}
    bad += [f"{t}: no manifest entry" for t in sorted(disk - set(m))]
    for t in sorted(disk & set(m)):
        try:
            check_table(t, pd.read_parquet(table_path(t)), m[t])
        except TableMismatch as e:
            bad.append(str(e))
    bad += [f"{t}: listed but not on disk" for t in sorted(set(m) - disk)]
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        m = build()
        print(f"{len(m)} tables, {sum(1 for e in m.values() if not e['model_key'])} with no model key, "
              f"{PATH.stat().st_size / 1e6:.1f} MB")
        return 0
    bad = check()
    print("\n".join(bad) if bad else "manifest OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
