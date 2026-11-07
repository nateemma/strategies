"""bear2022 fixes (research/bear2022/fixes_preregistration.json): mt2b + rolling rate cap (rc), BTC bear gate (bg),
high-vol grace stop (hv), and the stacks rc+bg, rc+bg+hv, on mt2b's walk-forward weights and (2022 readout) Y22B's.

  check  per arm and fold: record present and newer than the pre-registration, veto counts from the backtest logs,
         entries re-checked against each rule (rc: p(trade) >= cap from the signal tables, tolerant at fold starts
         because the backtest frame has 64 more leading bars; bg: no entry signal bar in BTC bear state; hv: flagged
         trades exist and every flagged grace-window stop has freqtrade's recorded stop at the -7.5% level; fills
         below it are gaps through the stop, counted apart)                  -> fixes_check.json
  judge  the pre-registered comparisons (judge_one); descriptive %/yr, down-market folds, 2022 per quarter, max
         drawdown, exit mix                                                                    -> fixes_verdicts.json

  Round 2 and seed 2 run the same two commands on their own pre-registration (fixes2_preregistration.json,
  fixes_s2_preregistration.json; outputs <stem>_check.json / <stem>_verdicts.json). Fix tokens: rc, rch (rc at
  RC_RATE_SCALE 0.5), bg, cg (BTC crash gate), hv; an arm with no token is a control (record checks only). A tag
  ending _s2 is the seed-2 run: records / logs by its plan's arm_tag (plan_<tag>.json), seed-2 rates ("rates_s2")
  and model tables (research/bear2022/tables/*_s2_*, written by research.bear2022.rates_s2). A tag ending _e12 is the
  seed-1 + seed-2 average (fixes_e12_preregistration.json): rates "rates_e12", tables *_e12_* (rates_e12); its token
  ens checks the "seed ensemble" log line and that every entry's averaged p(trade) >= the 0.80 threshold.
  Option 3 (fixes_xr_preregistration.json): token xrK = the cross-sectional rank cap at K (NNMT/_bear_fixes.py
  RankCapMixin): every fold log's "rank cap" lines name K, every pair scored before any entry and its own scores
  reproduced at entry; each entry has fewer than K other pairs with a higher p(trade) on its bar in the model tables.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.fixes check|judge [<prereg>.json]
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
PR = HERE / "fixes_preregistration.json"  # round 1; main() takes another as argv[2]
SIG = STRAT / "research" / "nnnc_framework" / "signals"
FOLDS = STRAT / "evaluation" / "folds"
YEARS = {"all": 1345 / 365.25, "early": 720 / 365.25, "late": 625 / 365.25}
Q22 = [f"f0{i}" for i in range(4)]


def _arm_tag(tag: str, fid: str) -> str:
    """the record name's tag: the plan's arm_tag (a seed-2 judge plan's is `<x>_fNN_s2`)."""
    p = FOLDS / f"plan_{tag}.json"
    if p.is_file():
        for f in json.loads(p.read_text())["folds"]:
            if f["fold_id"] == fid:
                return f["arm_tag"]
    return f"{tag}_{fid}"


def _rec_file(tag: str, fid: str) -> Path:
    return STRAT / "regime" / "arms" / f"{_arm_tag(tag, fid)}_{fid.upper()}.json"


def _rec(tag: str, fid: str) -> dict:
    return json.loads(_rec_file(tag, fid).read_text())


def _trades(tag: str, fid: str) -> pd.DataFrame:
    from freqtrade.data.btanalysis import load_backtest_data

    rec = _rec(tag, fid)
    t = load_backtest_data(STRAT.parent / "backtest_results" / rec["result_file"], rec["strategy"])
    return t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"))


def _git_ts(path: Path) -> float | None:
    out = subprocess.run(["git", "-C", str(STRAT), "log", "-1", "--format=%ct", "--", str(path.relative_to(STRAT))],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else None


def _store():
    from research.indicator_screen import harvest as H
    from utils.CloseHistoryStore import CloseHistoryStore

    cfg = H.base_config()
    return CloseHistoryStore(Path(cfg["datadir"]), "15m", cfg.get("dataformat_ohlcv", "feather"))


def _seed(tag: str) -> int:
    return int(tag.rsplit("_s", 1)[1]) if re.search(r"_s\d+$", tag) else 1


def _model_table(era: str, fid: str, seed: int | str = 1) -> pd.DataFrame | None:
    if seed != 1:  # an int seed N -> tables *_sN_*; a string (e12) -> tables *_e12_*
        p = HERE / "tables" / f"{era}_{seed if isinstance(seed, str) else f's{seed}'}_{fid}_model.parquet"
    else:
        p = SIG / f"MT2B_{fid}.parquet" if era == "wf" else HERE / "tables" / f"2022_{fid}_model.parquet"
    if not p.is_file():
        return None
    t = pd.read_parquet(p)
    return t.assign(date=pd.to_datetime(t["date"], utc=True))


def _stem(pr_path: Path) -> str:
    return pr_path.name.replace("_preregistration.json", "")


def check(pr_path: Path = PR) -> int:
    from _bear_fixes import (BtcBearGateMixin as BG, BtcCrashGateMixin as CG, HighVolStopMixin as HV,
                             RateCapMixin as RC, bear_state, crash_state, high_vol, rolling_cap)
    from NNMT2_LR_RI_TBA_BT_RCH import NNMT2_LR_RI_TBA_BT_RCH as RCH

    pr = json.loads(pr_path.read_text())
    ts = _git_ts(pr_path)
    all_rates = json.loads((HERE / "fix_rates.json").read_text())
    store = _store()
    btc = store.series("BTC/USDT", pd.Timestamp("2021-01-01", tz="UTC"))
    bear = pd.Series(bear_state(btc["close"].astype(float).reset_index(drop=True), BG.BG_SPAN),
                     index=pd.to_datetime(btc["date"], utc=True))
    crash = pd.Series(crash_state(btc["close"], CG.CG_EMA_LEN, CG.CG_LOOKBACK, CG.CG_DROP),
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
        fx = [x for x in fixes.split("+") if x]
        scale = RCH.RC_RATE_SCALE if "rch" in fx else 1.0  # rch = rc at the half-rate arm's scale
        fx = ["rc" if x == "rch" else x for x in fx]
        seed = "e12" if arm.endswith("_e12") else _seed(arm)
        rates = all_rates["rates_e12" if seed == "e12" else "rates" if seed == 1 else f"rates_s{seed}"]
        for era, tag in (("wf", arm), ("2022", arm.replace("mt2b", "y22b"))):
            p = json.loads((FOLDS / f"plan_{tag}.json").read_text())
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
                for name, pat in (("rc", r"rate cap .*?: vetoed (\d+) of (\d+)"), ("bg", r"bear gate .*?: vetoed (\d+) of (\d+)"),
                                  ("cg", r"crash gate .*?: vetoed (\d+) of (\d+)")):
                    if name in fx:
                        m = re.findall(pat, txt)
                        r[f"{name}_vetoed"] = sum(int(a) for a, _ in m)
                        r[f"{name}_log_lines"] = len(m)
                t = _trades(tag, fid)
                good = r["newer_than_prereg"] and r["n_trades"] > 0
                if "ens" in fx:
                    r["ens_log_lines"] = len(re.findall(r"seed ensemble .*?: seeds \(1, 2\)", txt))
                    tab = _model_table(era, fid, "e12")
                    m = t[["pair", "date"]].merge(tab, on=["pair", "date"], how="left") if tab is not None else None
                    r["ens_entries_ok_share"] = None if m is None else float((m["p_trading_trade"] >= 0.80).mean())
                    singles = ["mt2b", "mt2b_s2"] if era == "wf" else ["y22b", "y22b_s2"]
                    r["ens_n_trades_singles"] = [_rec(x, fid)["n_trades"] for x in singles]
                    good &= r["ens_log_lines"] > 0 and r["ens_entries_ok_share"] is not None and r["ens_entries_ok_share"] >= 0.999
                xr = next((int(x[2:]) for x in fx if re.fullmatch(r"xr\d+", x)), None)
                if xr is not None:  # rank cap at K = xr: log lines, then each entry's rank re-checked on the tables
                    m = re.findall(r"rank cap \S+: vetoed (\d+) of \d+ buy bars \(K (\d+), (\d+) pairs scored, "
                                   r"own scores reproduced (\w+)\)", txt)
                    r["xr_vetoed"] = sum(int(v) for v, _, _, _ in m)
                    r["xr_log_lines"] = len(m)
                    r["xr_log_ok"] = bool(m) and all(int(k) == xr and int(n) == len(m) and ok == "True" for _, k, n, ok in m)
                    tab = _model_table(era, fid, seed)
                    r["xr_table"] = tab is not None
                    if tab is not None:
                        w = tab.pivot_table(index="date", columns="pair", values="p_trading_trade")
                        e = t[["pair", "date"]].merge(tab[["pair", "date", "p_trading_trade"]], on=["pair", "date"], how="left")
                        higher = [int((w.loc[d].dropna() > p).sum()) if d in w.index and np.isfinite(p) else -1
                                  for d, p in zip(e["date"], e["p_trading_trade"])]
                        r["xr_entries_ok_share"] = float(np.mean([0 <= h < xr for h in higher])) if higher else None
                    good &= r["xr_log_ok"] and r.get("xr_entries_ok_share") is not None and r["xr_entries_ok_share"] >= 0.999
                if "rc" in fx:
                    tab = _model_table(era, fid, seed)
                    r["rc_table"] = tab is not None
                    if tab is not None:
                        rate = rates[f["train_timerange"]]["rate"] * scale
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
                if "cg" in fx:
                    b = crash.reindex(t["date"]).fillna(False).to_numpy(bool)
                    r["cg_entries_in_crash"] = int(b.sum())
                    good &= r["cg_entries_in_crash"] == 0 and r.get("cg_log_lines", 0) > 0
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
            if "cg" in fx:
                run_ok &= sum(v.get("cg_vetoed", 0) for v in res.values()) > 0
            if "ens" in fx:  # the average is neither seed: its trades differ from both on some fold
                run_ok &= any(v.get("n_trades") not in v.get("ens_n_trades_singles", []) for v in res.values())
            if any(re.fullmatch(r"xr\d+", x) for x in fx):
                run_ok &= sum(v.get("xr_vetoed", 0) for v in res.values()) > 0 and all(v.get("xr_table") for v in res.values())
            if "rc" in fx and seed != 1:  # seed 2 / e12 have no committed tables: their own must exist (rates_s2 / rates_e12 write them)
                run_ok &= all(v.get("rc_table") for v in res.values())
            if "hv" in fx:
                run_ok &= sum(v.get("hv_flagged", 0) for v in res.values()) > 0
            out[tag] = {"pass": bool(run_ok), "folds": res}
            ok_all &= run_ok
            print(tag, "PASS" if run_ok else "FAIL", {k: {kk: vv for kk, vv in v.items() if kk != "record"} for k, v in res.items() if not v["pass"]} or "")
    out["pass"] = bool(ok_all)
    (HERE / f"{_stem(pr_path)}_check.json").write_text(json.dumps(out, indent=1, default=str))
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


def judge(pr_path: Path = PR) -> int:
    from research.nnmt.judge import _by_plan_arm_tag
    from research.nnnc_switches import judge as J
    from research.nnnc_switches.judge import judge_one

    _by_plan_arm_tag(J)  # seed-2 records by their judge plan's arm_tag; seed-1 paths unchanged
    pr = json.loads(pr_path.read_text())
    stem = _stem(pr_path)
    cf = HERE / f"{stem}_check.json"
    chk = json.loads(cf.read_text()) if cf.is_file() else {}
    git = subprocess.run(["git", "-C", str(STRAT), "status", "--porcelain", "--", str(pr_path.relative_to(STRAT))],
                         capture_output=True, text=True).stdout.strip()
    bad = (["pre-registration uncommitted"] if git or not _git_ts(pr_path) else []) + \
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
    tags = list(dict.fromkeys([*pr.get("controls", ["mt2b"]), *pr["arms"]]))
    desc = {t: {"walk_forward": _desc(t, pr["folds"], pr, down), "y2022": _desc22(t.replace("mt2b", "y22b"))} for t in tags}
    extra = []
    for c in pr.get("descriptive_comparisons", []):  # reported, never a verdict
        r = judge_one(pr, c["arm"], c["control"])
        extra.append({**c, "judge_one": r})
        print(f"descriptive {c['arm']} vs {c['control']}: ({r['verdict']}) early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']}")
    for s_ in steps:  # pr["replication"]: the seed-2 readout of seed 1's pattern (descriptive)
        if pr.get("replication"):
            r = s_["judge_one"]
            a22 = desc[s_["arm"]]["y2022"]["year_2022_pct"]
            c22 = desc[s_["control"]]["y2022"]["year_2022_pct"]
            s_["replication"] = {"wf_neutral": r["paired"]["verdict"] != "WORSENED" and min(r["early_gain_pp"], r["late_gain_pp"]) >= -m,
                                 "y2022_better": a22 > c22, "y2022_arm": a22, "y2022_ctl": c22}
            print(f"replication {s_['arm']}: {s_['replication']}")
    out = {"label": pr["label"], "steps": steps, "descriptive_comparisons": extra, "descriptive": {"down_folds": down, **desc}}
    (HERE / f"{stem}_verdicts.json").write_text(json.dumps(out, indent=1, default=str))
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
    _pr = HERE / sys.argv[2] if len(sys.argv) > 2 else PR
    raise SystemExit({"check": check, "judge": judge}[sys.argv[1]](_pr))
