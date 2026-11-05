"""Why does mt2b miss 2022's setups? (user request 2026-11-04; DESCRIPTIVE, no rule.) research/bear2022/summary.json:
trained on 2023-26, mt2b loses 52% over 2022 while its gbb_path label oracle makes +269%.

Per window -- the four 2022 quarters (Y22B / Y22BORA, one model trained on 2023-01-02..2026-09-07) and the 15
walk-forward test folds (MT2B / MT2BORA, each trained before its fold) -- on every bar with volume > 0:
  setup S   the oracle's enter_long (label BUY and the raw buy signal, through the same guards and gates)
  signal M  mt2b's enter_long
  setup rate, signal rate, precision P(S | M), recall P(M | S), lift = precision / setup rate, AUC of p(trade) for
  S vs not S, mean p(trade) on S and off S
and per trade (backtest records): trades, mean net return, win rate, exit reasons; mt2b's trades split by whether
the signal bar was a setup. Walk-forward down-market folds (equal-weight buy-and-hold < 0) are summarised apart, to
tell "bear markets" from "2022 with a model trained after it".

  tables   fold_table for Y22B_f00 / Y22BORA_f00 per 2022 quarter and MT2BORA_fNN per walk-forward fold (MLX
           inference; cached under research/bear2022/tables/, not committed); mt2b's walk-forward tables are the
           committed research/nnnc_framework/signals/MT2B_fNN.parquet
  report   -> research/bear2022/miss.json

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.miss tables|report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
USER = STRAT.parent
FOLDS = STRAT / "evaluation" / "folds"


def _windows() -> list[dict]:
    out = []
    for plan, model, ora, era in (("plan_y22b.json", "Y22B_f00", "Y22BORA_f00", "2022"),
                                  ("plan_mt2b.json", None, None, "wf")):
        p = json.loads((FOLDS / plan).read_text())
        for f in p["folds"]:
            fid = f["fold_id"]
            out.append({"era": era, "fold": fid, "range": f["test_timerange"],
                        "model": model or f"MT2B_{fid}", "ora": ora or f"MT2BORA_{fid}",
                        "tag": "y22b" if era == "2022" else "mt2b", "ora_tag": "y22b_ora" if era == "2022" else "mt2b_ora"})
    return out


def _tab_path(w: dict, which: str) -> Path:
    if w["era"] == "wf" and which == "model":
        return SIG / f"MT2B_{w['fold']}.parquet"
    return TAB / f"{w['era']}_{w['fold']}_{which}.parquet"


def tables() -> int:
    from research.head_sizer import signals as HSS
    from research.nnnc_framework.signals import fold_table

    HSS._no_transition()
    TAB.mkdir(exist_ok=True)
    for w in _windows():
        for which in ("model", "ora"):
            p = _tab_path(w, which)
            if p.is_file():
                continue
            t = fold_table(w[which], w["range"], "NNMT")
            t.to_parquet(p)
            print(w["era"], w["fold"], which, len(t), int(t["enter_long"].sum()))
    return 0


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(score)
    s, y = score[ok], y[ok].astype(bool)
    if not y.any() or y.all():
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def _trades(tag: str, fid: str) -> pd.DataFrame:
    from freqtrade.data.btanalysis import load_backtest_data

    rec = json.loads((STRAT / "regime" / "arms" / f"{tag}_{fid}_{fid.upper()}.json").read_text())
    t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
    return t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"))


def _window_stats(w: dict) -> dict:
    m = pd.read_parquet(_tab_path(w, "model"))
    o = pd.read_parquet(_tab_path(w, "ora"))
    for t in (m, o):
        t["date"] = pd.to_datetime(t["date"], utc=True)
    a, b = w["range"].split("-")
    lo, hi = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
    j = m[["pair", "date", "volume", "enter_long", "p_trading_trade"]].merge(
        o[["pair", "date", "enter_long"]].rename(columns={"enter_long": "setup"}), on=["pair", "date"], how="inner")
    j = j[(j["date"] >= lo) & (j["date"] < hi) & (j["volume"] > 0)]
    S, M, p = j["setup"].to_numpy() > 0, j["enter_long"].to_numpy() > 0, j["p_trading_trade"].to_numpy(float)
    r = {"era": w["era"], "fold": w["fold"], "bars": int(len(j)), "setup_rate": float(S.mean()), "signal_rate": float(M.mean()),
         "precision": float(S[M].mean()) if M.any() else np.nan, "recall": float(M[S].mean()) if S.any() else np.nan,
         "auc_p_trade_setup": _auc(p, S), "p_trade_on_setup": float(np.nanmean(p[S])) if S.any() else np.nan,
         "p_trade_off_setup": float(np.nanmean(p[~S]))}
    r["lift"] = r["precision"] / r["setup_rate"] if r["setup_rate"] else np.nan
    setups = j.loc[S, ["pair", "date"]].assign(on_setup=True)
    for name, tag in (("mt2b", w["tag"]), ("ora", w["ora_tag"])):
        t = _trades(tag, w["fold"])
        r[f"{name}_trades"] = int(len(t))
        r[f"{name}_ret_mean_pct"] = float(100 * t["profit_ratio"].mean()) if len(t) else np.nan
        r[f"{name}_win"] = float((t["profit_ratio"] > 0).mean()) if len(t) else np.nan
        r[f"{name}_exits"] = t["exit_reason"].value_counts().to_dict()
        if len(t):  # instrument: every oracle trade's signal bar must be a setup (ora_on_setup_share = 1)
            k = t[["pair", "date", "profit_ratio"]].merge(setups, on=["pair", "date"], how="left")
            on = k["on_setup"].fillna(False).astype(bool).to_numpy()
            r[f"{name}_on_setup_share"] = float(on.mean())
        if name == "mt2b" and len(t):
            r["mt2b_ret_on_setup_pct"] = float(100 * k["profit_ratio"][on].mean()) if on.any() else np.nan
            r["mt2b_ret_off_setup_pct"] = float(100 * k["profit_ratio"][~on].mean()) if (~on).any() else np.nan
    return r


def report() -> int:
    ab = json.loads((HERE / "ab_verdicts.json").read_text())
    down = set(ab["descriptive"]["down_folds"])
    rows = [_window_stats(w) for w in _windows()]
    df = pd.DataFrame(rows)
    df["group"] = np.where(df["era"] == "2022", "2022 (trained after)",
                           np.where(df["fold"].isin(down), "wf down-market", "wf up-market"))
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in ("bars",)]
    groups = df.groupby("group")[num].mean().round(4)
    out = {"note": __doc__.split("\n\n")[0], "down_wf_folds": sorted(down),
           "groups_mean": groups.reset_index().to_dict("records"),
           "per_window": df.round(5).to_dict("records")}
    (HERE / "miss.json").write_text(json.dumps(out, indent=1, default=str))
    pd.set_option("display.width", 250)
    cols = ["setup_rate", "signal_rate", "precision", "recall", "lift", "auc_p_trade_setup", "p_trade_on_setup",
            "p_trade_off_setup", "mt2b_on_setup_share", "mt2b_ret_on_setup_pct", "mt2b_ret_off_setup_pct",
            "mt2b_ret_mean_pct", "ora_ret_mean_pct", "mt2b_trades", "ora_trades", "ora_on_setup_share"]
    print(groups[cols].T.to_string())
    print(df[["group", "fold", *cols]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit({"tables": tables, "report": report}[sys.argv[1]]())
