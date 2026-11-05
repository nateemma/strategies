"""bear2022 fixes (research/bear2022/fixes_preregistration.json): mt2b + rolling rate cap (rc), BTC bear gate (bg),
high-vol grace stop (hv), and the stacks rc+bg, rc+bg+hv, on mt2b's walk-forward weights and (2022 readout) Y22B's.

  check  per arm and fold: record present and newer than the pre-registration, veto counts from the backtest logs,
         entries re-checked against each rule (rc: p(trade) >= cap from the signal tables, tolerant at fold starts
         because the backtest frame has 64 more leading bars; bg: no entry signal bar in BTC bear state; hv: flagged
         trades exist and every flagged grace-window stop has freqtrade's recorded stop at the -7.5% level; fills
         below it are gaps through the stop, counted apart)                  -> fixes_check.json
  judge  the pre-registered comparisons (judge_one); descriptive %/yr, down-market folds, 2022 per quarter, max
         drawdown, exit mix                                                                    -> fixes_verdicts.json

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.fixes check|judge
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent
PR = HERE / "fixes_preregistration.json"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
FOLDS = STRAT / "evaluation" / "folds"
YEARS = {"all": 1345 / 365.25, "early": 720 / 365.25, "late": 625 / 365.25}
Q22 = [f"f0{i}" for i in range(4)]


def _rec_file(tag: str, fid: str) -> Path:
    return STRAT / "regime" / "arms" / f"{tag}_{fid}_{fid.upper()}.json"


def _rec(tag: str, fid: str) -> dict:
    return json.loads(_rec_file(tag, fid).read_text())


def _trades(tag: str, fid: str) -> pd.DataFrame:
    from research.bear2022.miss import _trades as T

    return T(tag, fid)


def _git_ts(path: Path) -> float | None:
    out = subprocess.run(["git", "-C", str(STRAT), "log", "-1", "--format=%ct", "--", str(path.relative_to(STRAT))],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else None


def _store():
    from research.indicator_screen import harvest as H
    from utils.CloseHistoryStore import CloseHistoryStore

    cfg = H.base_config()
    return CloseHistoryStore(Path(cfg["datadir"]), "15m", cfg.get("dataformat_ohlcv", "feather"))


def _model_table(era: str, fid: str) -> pd.DataFrame | None:
    p = SIG / f"MT2B_{fid}.parquet" if era == "wf" else HERE / "tables" / f"2022_{fid}_model.parquet"
    if not p.is_file():
        return None
    t = pd.read_parquet(p)
    return t.assign(date=pd.to_datetime(t["date"], utc=True))


def check() -> int:
    from _bear_fixes import BtcBearGateMixin as BG, HighVolStopMixin as HV, RateCapMixin as RC, bear_state, high_vol, rolling_cap

    pr = json.loads(PR.read_text())
    ts = _git_ts(PR)
    rates = json.loads((HERE / "fix_rates.json").read_text())["rates"]
    store = _store()
    btc = store.series("BTC/USDT", pd.Timestamp("2021-01-01", tz="UTC"))
    bear = pd.Series(bear_state(btc["close"].astype(float).reset_index(drop=True), BG.BG_SPAN),
                     index=pd.to_datetime(btc["date"], utc=True))
    hv_cache = {}

    def hv_flag(pair, d):
        if pair not in hv_cache:  # first_needed far ahead: the whole history, however late it starts (XRP)
            h = store.series(pair, pd.Timestamp("2100-01-01", tz="UTC")).reset_index(drop=True)
            hv_cache[pair] = pd.Series(high_vol(h, HV.HV_WINDOW, HV.HV_Q, HV.HV_MIN_PERIODS),
                                       index=pd.to_datetime(h["date"], utc=True))
        return bool(hv_cache[pair].get(d, False))

    out, ok_all = {}, True
    for arm, fixes in pr["arms"].items():
        fx = fixes.split("+")
        for era, tag, plan in (("wf", arm, f"plan_{arm}.json"), ("2022", arm.replace("mt2b", "y22b"), f"plan_{arm.replace('mt2b', 'y22b')}.json")):
            p = json.loads((FOLDS / plan).read_text())
            res = {}
            for f in p["folds"]:
                fid = f["fold_id"]
                r = {"record": _rec_file(tag, fid).is_file()}
                if not r["record"]:
                    res[fid] = {**r, "pass": False}
                    continue
                r["newer_than_prereg"] = bool(ts and _rec_file(tag, fid).stat().st_mtime > ts)
                r["n_trades"] = _rec(tag, fid)["n_trades"]
                log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
                txt = log.read_text(errors="ignore") if log.is_file() else ""
                for name, pat in (("rc", r"rate cap .*?: vetoed (\d+) of (\d+)"), ("bg", r"bear gate .*?: vetoed (\d+) of (\d+)")):
                    if name in fx:
                        m = re.findall(pat, txt)
                        r[f"{name}_vetoed"] = sum(int(a) for a, _ in m)
                        r[f"{name}_log_lines"] = len(m)
                t = _trades(tag, fid)
                good = r["newer_than_prereg"] and r["n_trades"] > 0
                if "rc" in fx:
                    tab = _model_table(era, fid)
                    if tab is not None:
                        rate = rates[f["train_timerange"]]["rate"]
                        caps = []
                        for pair, g in tab.sort_values("date").groupby("pair"):
                            caps.append(g[["pair", "date", "p_trading_trade"]].assign(
                                cap=rolling_cap(g["p_trading_trade"].to_numpy(float), rate, RC.RC_WINDOW, RC.RC_MIN_PERIODS),
                            n=np.arange(len(g))))
                        m = t[["pair", "date"]].merge(pd.concat(caps), on=["pair", "date"], how="left")
                        late = m["n"] >= RC.RC_WINDOW + 64  # the backtest window no longer holds the 64 startup bars
                        okc = (m["p_trading_trade"] >= m["cap"]) | m["cap"].isna()
                        r["rc_entries_ok_share"] = float(okc.mean())
                        r["rc_entries_ok_share_full_window"] = float(okc[late].mean()) if late.any() else None
                        good &= r["rc_entries_ok_share_full_window"] in (None, 1.0) or r["rc_entries_ok_share_full_window"] >= 0.999
                    good &= r.get("rc_log_lines", 0) > 0
                if "bg" in fx:
                    b = bear.reindex(t["date"]).fillna(False).to_numpy(bool)
                    r["bg_entries_in_bear"] = int(b.sum())
                    good &= r["bg_entries_in_bear"] == 0 and r.get("bg_log_lines", 0) > 0
                if "hv" in fx:
                    fl = np.array([hv_flag(pa, d) for pa, d in zip(t["pair"], t["date"])], dtype=bool)
                    dur_h = t["trade_duration"].to_numpy(float) / 60
                    sl = (t["exit_reason"] == "stop_loss").to_numpy() & (dur_h < 24)
                    pr_ = t["profit_ratio"].to_numpy(float)
                    r["hv_flagged"] = int(fl.sum())
                    r["hv_flagged_grace_stops"] = int((fl & sl).sum())
                    r["hv_flagged_grace_stop_min_pct"] = float(100 * pr_[fl & sl].min()) if (fl & sl).any() else None
                    # the claim is the stop LEVEL: freqtrade's recorded stop on a flagged grace-window stop must be the
                    # -7.5% one; a fill below it is a gap through the stop (filled at the open), counted apart
                    lvl = t["stop_loss_ratio"].to_numpy(float)
                    r["hv_flagged_wide_stops"] = int((fl & sl & (lvl < -0.10)).sum())
                    r["hv_flagged_gap_fills"] = int((fl & sl & (lvl >= -0.10) & (pr_ < -0.12)).sum())
                    good &= r["hv_flagged_wide_stops"] == 0
                r["pass"] = bool(good)
                res[fid] = r
            run_ok = all(v["pass"] for v in res.values())
            if "rc" in fx:
                run_ok &= sum(v.get("rc_vetoed", 0) for v in res.values()) > 0
            if "bg" in fx:
                run_ok &= sum(v.get("bg_vetoed", 0) for v in res.values()) > 0
            if "hv" in fx:
                run_ok &= sum(v.get("hv_flagged", 0) for v in res.values()) > 0
            out[tag] = {"pass": bool(run_ok), "folds": res}
            ok_all &= run_ok
            print(tag, "PASS" if run_ok else "FAIL", {k: {kk: vv for kk, vv in v.items() if kk != "record"} for k, v in res.items() if not v["pass"]} or "")
    out["pass"] = bool(ok_all)
    (HERE / "fixes_check.json").write_text(json.dumps(out, indent=1, default=str))
    print("instrument pass:", ok_all)
    return 0


def _down_folds() -> list[str]:
    return json.loads((HERE / "ab_verdicts.json").read_text())["descriptive"]["down_folds"]


def _desc(tag: str, folds: list[str], pr: dict, down: list[str]) -> dict:
    v = {f: _rec(tag, f)["wallet_profit_pct"] for f in folds}
    ex = pd.concat([_trades(tag, f)["exit_reason"] for f in folds]).value_counts(normalize=True).round(3).to_dict()
    return {"pp": round(sum(v.values()), 2),
            "pct_per_yr": {h: round(sum(v[f] for f in (folds if h == "all" else pr[h])) / y, 2) for h, y in YEARS.items()},
            "down_folds_pp": round(sum(v[f] for f in down), 2), "worst_fold_pp": round(min(v.values()), 2),
            "max_dd_worst": round(max(_rec(tag, f)["max_drawdown_pct"] for f in folds), 2),
            "trades": int(sum(_rec(tag, f)["n_trades"] for f in folds)), "exits": ex, "per_fold": v}


def _desc22(tag: str) -> dict:
    v = {f: _rec(tag, f) for f in Q22}
    return {"year_2022_pct": round(sum(r["wallet_profit_pct"] for r in v.values()), 2),
            "quarters": {f: round(r["wallet_profit_pct"], 2) for f, r in v.items()},
            "max_dd_worst": round(max(r["max_drawdown_pct"] for r in v.values()), 2),
            "trades": int(sum(r["n_trades"] for r in v.values()))}


def judge() -> int:
    from research.nnnc_switches.judge import judge_one

    pr = json.loads(PR.read_text())
    chk = json.loads((HERE / "fixes_check.json").read_text()) if (HERE / "fixes_check.json").is_file() else {}
    git = subprocess.run(["git", "-C", str(STRAT), "status", "--porcelain", "--", str(PR.relative_to(STRAT))],
                         capture_output=True, text=True).stdout.strip()
    bad = (["pre-registration uncommitted"] if git or not _git_ts(PR) else []) + \
          ([] if chk.get("pass") else ["instrument did not pass (INCONCLUSIVE, no P&L read)"])
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    m = pr["small_margin_pp"]
    down = _down_folds()
    steps = []
    for c in pr["comparisons"]:
        r = judge_one(pr, c["arm"], c["control"])
        clear = r["verdict"] == "PASS" and min(r["early_gain_pp"], r["late_gain_pp"]) >= m
        steps.append({**c, "decision": "PASS" if clear else "FAIL", "judge_one": r})
        print(f"step {c['step']} {c['arm']} vs {c['control']}: {'PASS' if clear else 'FAIL'} ({r['verdict']}) "
              f"arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} late {r['late_gain_pp']:+.2f} "
              f"paired {r['paired']['verdict']} p {r['paired']['p']}")
    tags = ["mt2b", *pr["arms"]]
    desc = {t: {"walk_forward": _desc(t, pr["folds"], pr, down), "y2022": _desc22(t.replace("mt2b", "y22b"))} for t in tags}
    out = {"label": pr["label"], "steps": steps, "descriptive": {"down_folds": down, **desc}}
    (HERE / "fixes_verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    rows = {t: {"pp": d["walk_forward"]["pp"], **{f"%/yr {h}": v for h, v in d["walk_forward"]["pct_per_yr"].items()},
                "down pp": d["walk_forward"]["down_folds_pp"], "worst fold": d["walk_forward"]["worst_fold_pp"],
                "wf max DD": d["walk_forward"]["max_dd_worst"], "trades": d["walk_forward"]["trades"],
                "2022 %": d["y2022"]["year_2022_pct"], "2022 DD": d["y2022"]["max_dd_worst"], **{f"22{k}": v for k, v in d["y2022"]["quarters"].items()}}
            for t, d in desc.items()}
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).T.to_string())
    print({t: d["walk_forward"]["exits"] for t, d in desc.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "judge": judge}[sys.argv[1]]())
