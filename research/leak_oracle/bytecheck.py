"""SC-001 byte check: two backtest exports hold the same trades (pair, open/close date, profit_abs).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.bytecheck A B
A and B are export files or directories (freqtrade's own loader resolves the latest result in a dir).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

KEY = ["pair", "open_date", "close_date"]


def load(path: str | Path) -> pd.DataFrame:
    from freqtrade.data.btanalysis import load_backtest_data

    t = load_backtest_data(Path(path))
    return t[KEY + ["profit_abs"]].sort_values(KEY).reset_index(drop=True)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    if len(a) != len(b):
        return False, f"DIFFER n_trades {len(a)} vs {len(b)}"
    a2, b2 = a.reset_index(drop=True), b.reset_index(drop=True)
    neq = ~((a2[KEY] == b2[KEY]).all(axis=1) & (a2["profit_abs"] == b2["profit_abs"]))
    if neq.any():
        i = int(neq.idxmax())
        return False, f"DIFFER at row {i} ({int(neq.sum())} rows): {a2.iloc[i].to_dict()} vs {b2.iloc[i].to_dict()}"
    return True, f"IDENTICAL n_trades={len(a)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args(argv)
    ok, msg = compare(load(args.a), load(args.b))
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
