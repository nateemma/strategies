"""Sandbox records (feature 042, contract C4): freqtrade-shaped output in a tree of its own, so the evaluators run with
unchanged logic and nothing can be pooled as a freqtrade arm by accident (FR-011, FR-012).

  <run_root>/evaluation/folds/plan_<tag>.json
  <run_root>/regime/arms/<tag>_<fold>_<FOLD>.json     "sandbox": true
  <run_root>/backtest_results/<tag>_<fold>.zip
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from research.rules_sandbox.manifest import DATA, STRAT

RUNS = DATA / "runs"
PREFIX = "sbx_"


class RecordRefused(ValueError):
    pass


def _check_root(root: Path) -> Path:
    root = Path(root).resolve()
    if root.is_relative_to(STRAT.resolve()):
        raise RecordRefused(f"{root} is inside the strategies repository: sandbox records stay out of it (FR-012)")
    return root


def _iso(d) -> str:
    return str(pd.Timestamp(d, tz="UTC"))


def _trade_dict(t, fold: str) -> dict:
    orders = [{"ft_is_entry": True, "order_filled_timestamp": int(pd.Timestamp(t.open_date, tz="UTC").timestamp() * 1000),
               "amount": (t.stake - (t.add_stake or 0.0)) / t.open_rate, "safe_price": t.open_rate}]
    if t.add_bar is not None:
        orders.append({"ft_is_entry": True, "order_filled_timestamp": None, "amount": t.add_stake / t.open_rate,
                       "safe_price": t.open_rate})
    return {"pair": t.pair, "open_date": _iso(t.open_date), "close_date": _iso(t.close_date), "open_rate": t.open_rate,
            "close_rate": t.close_rate, "stake_amount": t.stake, "profit_ratio": t.profit_ratio, "profit_abs": t.profit_abs,
            "exit_reason": t.exit_reason, "enter_tag": t.enter_tag, "orders": orders}


def trades_hash(trades: list) -> str | None:
    """regime/run_arm.py's definition, over the same four columns."""
    if not trades:
        return None
    df = pd.DataFrame({"pair": [t.pair for t in trades],
                       "open_date": pd.to_datetime([t.open_date for t in trades], utc=True),
                       "close_date": pd.to_datetime([t.close_date for t in trades], utc=True),
                       "profit_ratio": [t.profit_ratio for t in trades]})
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]


def stakes_hash(trades: list) -> str | None:
    """Pair, open, close and stake: lets a stake-only change count as a change (screen_rule.json amendments)."""
    if not trades:
        return None
    df = pd.DataFrame({"pair": [t.pair for t in trades],
                       "open_date": pd.to_datetime([t.open_date for t in trades], utc=True),
                       "close_date": pd.to_datetime([t.close_date for t in trades], utc=True),
                       "stake": [round(float(t.stake), 6) for t in trades]})
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]


def write(run_root: Path, tag: str, fold: str, result, *, seed=None, rule=None, liveness=None) -> Path:
    """One fold's record and archive. A zero-trade fold has no return value, never a zero return."""
    root = _check_root(run_root)
    if not tag.startswith(PREFIX):
        raise RecordRefused(f"{tag}: sandbox tags start with {PREFIX}")
    arms, zips = root / "regime" / "arms", root / "backtest_results"
    arms.mkdir(parents=True, exist_ok=True)
    zips.mkdir(parents=True, exist_ok=True)
    strat = f"{tag}_{fold}"
    trades = [_trade_dict(t, fold) for t in result.trades]
    name = f"{strat}.zip"
    with zipfile.ZipFile(zips / name, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{strat}.json", json.dumps({"strategy": {strat: {"trades": trades}}}))
    rec = {"tag": strat, "window": fold.upper(), "strategy": strat, "returncode": 0, "sandbox": True,
           "result_file": name if trades else None, "n_trades": len(trades), "trades_hash": trades_hash(result.trades),
           "stakes_hash": stakes_hash(result.trades),
           "wallet_profit_pct": result.wallet_profit_pct, "exit_reason_counts": dict(Counter(t["exit_reason"] for t in trades)),
           "rule": rule, "seed": seed, "liveness": liveness}
    p = arms / f"{strat}_{fold.upper()}.json"
    p.write_text(json.dumps(rec, indent=1, default=str))
    return p


def write_plan(run_root: Path, tag: str, folds: dict, family: str = "sandbox") -> Path:
    root = _check_root(run_root)
    d = root / "evaluation" / "folds"
    d.mkdir(parents=True, exist_ok=True)
    plan = {"run_id": tag, "family": family, "sandbox": True, "params_sha": None,
            "folds": [{"fold_id": f, "arm_tag": f"{tag}_{f}", "test_days": cfg["test_days"],
                       "test_start": cfg["test_start"], "test_end": cfg["test_end"]} for f, cfg in folds.items()]}
    p = d / f"plan_{tag}.json"
    p.write_text(json.dumps(plan, indent=1))
    return p
